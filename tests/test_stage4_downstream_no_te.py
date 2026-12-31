"""TDD tests for TV2 v4_downstream_no_te feature toggle, fingerprints, and cache lifecycle."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.dataset import load_stage2_raw_tables, validate_locked_folds_frame
from m5_forecasting.temporal_integrity import DatasetFingerprintCache
from m5_forecasting.train import (
    CACHE_ARTIFACT_CONTRACT_VERSION,
    CONTEXT_FINGERPRINT_VERSION,
    ENSEMBLE_SELECTION_VERSION,
    L9_WEIGHT_WINDOW_VERSION,
    RECONCILIATION_VERSION,
    STRUCTURAL_ZERO_RULE_VERSION,
    TEMPORAL_CV_PROTOCOL_VERSION,
    WRMSSE_METRIC_VERSION,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    build_price_matrix,
    compute_experiment_ram_breakdown,
    compute_experiment_runtime_breakdown,
    compute_file_sha256,
    run_stage4_suite,
)
from tests.test_audit_02_fixes import (
    _setup_minimal_stage4_workspace,
    _stamp_v4_mock_context_fingerprints,
)

# Independent oracle: exact 41-column and 37-column feature lists in original order.
# Intentionally hardcoded without importing Stage4FeatureSpec or refactored helpers.
ORACLE_41_COLS: tuple[str, ...] = (
    # E01 (17)
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "wday",
    "month",
    "year",
    "mday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "sell_price",
    # E03 (13)
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_56",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_std_28",
    "roll_mean_56",
    "roll_max_28",
    "zero_rate_28",
    "days_since_last_sale",
    # E04 LOO TE (4)
    "te_item_store",
    "te_dept_store_wday",
    "te_item_wday",
    "te_item_event",
    # E05 Price/SNAP interactions (7)
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
    "snap_active",
    "snap_x_foods",
    "days_to_next_event",
)

ORACLE_TE_COLS: tuple[str, ...] = (
    "te_item_store",
    "te_dept_store_wday",
    "te_item_wday",
    "te_item_event",
)

ORACLE_37_COLS: tuple[str, ...] = tuple(c for c in ORACLE_41_COLS if c not in ORACLE_TE_COLS)


def _build_synthetic_full_cache(
    tmp_path: Path,
    *,
    include_e11: bool = True,
    e08_fill: float = 1.8,
) -> dict[str, Any]:
    """Create a synthetic Stage 3 + Stage 4 workspace with valid v4 context fingerprints."""
    paths, raw_cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path, with_e01=True, e01_score=0.90
    )
    cfg = train_mod._resolve_stage4_config(raw_cfg, paths)
    cfg["paths"] = {
        "raw_data_dir": str(paths.raw_data_dir),
        "interim_dir": str(paths.interim_data_dir),
        "processed_dir": str(paths.processed_data_dir),
        "models_dir": str(paths.models_dir),
        "reports_dir": str(paths.reports_dir),
        "figures_dir": str(paths.figures_dir),
    }
    cfg["stage4"]["e06_variants"] = [
        {"exp_id": "E06a", "objective": "tweedie", "tweedie_variance_power": 1.2, "label": "T12"},
        {"exp_id": "E06b", "objective": "poisson", "tweedie_variance_power": None, "label": "P"},
    ]
    cfg["stage4"]["ensemble"] = {
        "candidate_exp_ids": ["E09", "E06a", "E06b", "E05", "E07", "E08"],
        "n_random_starts": 2,
        "max_opt_iter": 5,
        "check_reconciliation": False,
        "calibration_bounds": [0.9, 1.1],
    }

    cal_df, prices_df, sales_df = load_stage2_raw_tables(
        paths.raw_data_dir, valid_end_day=int(cfg["data"]["valid_end_day"])
    )
    day_cols, d_nums = train_mod._extract_sorted_day_columns(
        sales_df, valid_end_day=int(cfg["data"]["valid_end_day"])
    )
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    weight_window_days = int(cfg["cv"]["weight_window_days"])
    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])

    train_mod.run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        log_to_csv=True,
    )

    def _score_oof(
        oof_arr: np.ndarray,
    ) -> tuple[list[float], dict[int, dict[int, float]], float, float]:
        fs: list[float] = []
        fl: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev_res = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=oof_arr[f_pos].astype(np.float64),
                weight_window_days=weight_window_days,
            )
            fs.append(float(ev_res["wrmsse"]))
            fl[int(sp["fold"])] = {int(k): float(v) for k, v in ev_res["level_wrmsse"].items()}
        return fs, fl, float(np.mean(fs)), float(np.std(fs))

    def _write_exp(
        exp_id: str,
        model_name: str,
        fill_val: float,
        *,
        save_models: bool = True,
        meta_filename: str | None = None,
        extra: dict[str, Any] | None = None,
        ref_exp_id: str | None = None,
        ref_wrmsse: float | None = None,
        train_time_sec: float = 10.0,
        peak_ram_mb: float = 512.0,
    ) -> dict[str, Any]:
        slug = train_mod._exp_id_slug(exp_id)
        oof_p = paths.models_dir / f"oof_{slug}_{model_name}.npy"
        oof_arr = np.full((n_folds, n_series, horizon), fill_val, dtype=np.float32)
        np.save(oof_p, oof_arr)
        fs, fl, mean_v, std_v = _score_oof(oof_arr)
        delta_v = (mean_v - ref_wrmsse) if ref_wrmsse is not None else None
        payload: dict[str, Any] = {
            "exp_id": exp_id,
            "model_name": model_name,
            "hypothesis": f"syn {exp_id}",
            "val_wrmsse_mean": mean_v,
            "val_wrmsse_std": std_v,
            "fold_wrmsse": fs,
            "fold_level_wrmsse": fl,
            "train_time_sec": train_time_sec,
            "peak_ram_mb": peak_ram_mb,
            "runtime_status": "measured",
            "ram_status": "measured",
            "runtime_breakdown": {
                "measured_step_wall_clock_sec": train_time_sec,
                "observed_step_wall_clock_sec": train_time_sec,
                "shared_prep_time_sec": 1.0,
                "shared_prep_warm": False,
                "prep_valid": True,
                "required_oof_io_runtime_sec": 0.0,
            },
            "ram_breakdown": {
                "step_peak_ram_mb": peak_ram_mb,
                "observed_step_peak_ram_mb": peak_ram_mb,
                "shared_prep_peak_ram_mb": 128.0,
                "shared_prep_ram_status": "measured",
                "required_oof_io_peak_ram_mb": 0.0,
                "required_oof_io_ram_status": "measured",
                "ram_unit": "MiB",
                "ram_measurement_scope": "shared_process_tree_rss",
            },
            "reference_exp_id": ref_exp_id,
            "reference_wrmsse": ref_wrmsse,
            "delta_wrmsse": delta_v,
            "decision": "keep" if (delta_v is None or delta_v < 0.0) else "discard",
            "notes": f"folds={[round(v, 4) for v in fs]}",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
            "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
            "oof_path": oof_p.name,
            "oof_sha256": compute_file_sha256(oof_p),
            "save_models": save_models,
        }
        if save_models:
            ext = (
                ".cbm"
                if exp_id == "E07"
                else (
                    ".ubj"
                    if exp_id in {"E08", "E11", "E11-DIR"}
                    else (".pt" if exp_id == "E13" else ".txt")
                )
            )
            mfiles, mshas = [], []
            for sp in fold_splits:
                fid = int(sp["fold"])
                mf = paths.models_dir / f"{slug}_{model_name}_fold_{fid}{ext}"
                mf.write_text(f"model_{slug}_{fid}", encoding="utf-8")
                mfiles.append(mf.name)
                mshas.append(compute_file_sha256(mf))
            payload["model_files"] = mfiles
            payload["model_files_sha256"] = mshas
        elif exp_id == "E12":
            payload["model_files"] = []
        if extra:
            payload.update(extra)
        meta_p = paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
        meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    e02 = _write_exp("E02", "lightgbm_tweedie", 2.0, train_time_sec=11.0, peak_ram_mb=500.0)
    e03 = _write_exp("E03", "lightgbm_tweedie", 2.1, train_time_sec=12.0, peak_ram_mb=520.0)
    e04 = _write_exp("E04", "lightgbm_tweedie", 2.2, train_time_sec=13.0, peak_ram_mb=540.0)
    e05 = _write_exp("E05", "lightgbm_tweedie", 1.9, train_time_sec=14.0, peak_ram_mb=560.0)
    e06a = _write_exp("E06a", "lightgbm_tweedie_12", 2.0, train_time_sec=15.0, peak_ram_mb=580.0)
    e06b = _write_exp("E06b", "lightgbm_poisson", 2.05, train_time_sec=16.0, peak_ram_mb=600.0)
    e07 = _write_exp("E07", "catboost", 2.3, train_time_sec=17.0, peak_ram_mb=620.0)
    e08 = _write_exp("E08", "xgboost", e08_fill, train_time_sec=18.0, peak_ram_mb=640.0)

    study_p = paths.models_dir / "e09_optuna_study.json"
    study_p.write_text(
        json.dumps({"exp_id": "E09", "n_trials": 2, "best_params": {}}),
        encoding="utf-8",
    )
    e09 = _write_exp(
        "E09",
        "lightgbm_tuned",
        1.85,
        train_time_sec=19.0,
        peak_ram_mb=660.0,
        extra={
            "optuna_study_path": study_p.name,
            "optuna_study_sha256": compute_file_sha256(study_p),
        },
    )

    cand_fps = {
        "E09_lightgbm_tuned": compute_file_sha256(paths.models_dir / e09["oof_path"]),
        "E06a_lightgbm_tweedie_12": compute_file_sha256(paths.models_dir / e06a["oof_path"]),
        "E06b_lightgbm_poisson": compute_file_sha256(paths.models_dir / e06b["oof_path"]),
        "E05_lightgbm_tweedie": compute_file_sha256(paths.models_dir / e05["oof_path"]),
        "E07_catboost": compute_file_sha256(paths.models_dir / e07["oof_path"]),
        "E08_xgboost": compute_file_sha256(paths.models_dir / e08["oof_path"]),
    }
    _write_exp(
        "E10",
        "oof_ensemble",
        1.85,
        save_models=False,
        extra={
            "ensemble_selection_version": ENSEMBLE_SELECTION_VERSION,
            "reconciliation_version": RECONCILIATION_VERSION,
            "candidate_names": list(cand_fps.keys()),
            "lofo_weights_per_fold": [[1.0 / 6.0] * 6] * n_folds,
            "lofo_cat_scales_per_fold": [{}] * n_folds,
            "reconciliation_applied": False,
            "input_oof_fingerprints": cand_fps,
        },
    )

    e11_meta = None
    if include_e11:
        e11_meta = _write_exp(
            "E11",
            "xgboost_trend",
            1.6,
            train_time_sec=20.0,
            peak_ram_mb=700.0,
            ref_exp_id="E08",
            ref_wrmsse=float(e08["val_wrmsse_mean"]),
        )
        _write_exp(
            "E11-DIR",
            "xgboost_mono",
            1.7,
            train_time_sec=21.0,
            peak_ram_mb=710.0,
            ref_exp_id="E11",
            ref_wrmsse=float(e11_meta["val_wrmsse_mean"]),
            extra={"dir_diagnostics": {"status": "ok", "prediction_contract": {"device": "cpu"}}},
        )

    l9_pairs, _ = train_mod._build_l9_metadata(sales_df)
    n_l9 = len(l9_pairs)
    e08_sha = compute_file_sha256(paths.models_dir / e08["oof_path"])
    for eid, mname, save_m, mfname in [
        ("E12", "l9_lightgbm_reconciled", False, "e12_l9_reconciled_meta.json"),
        ("E13", "mlp_l9_entity_embeddings", True, "e13_mlp_l9_meta.json"),
    ]:
        raw_p = paths.models_dir / f"oof_{eid.lower()}_l9_raw.npy"
        np.save(raw_p, np.full((n_folds, n_l9, horizon), 4.0, dtype=np.float32))
        _write_exp(
            eid,
            mname,
            1.8,
            save_models=save_m,
            meta_filename=mfname,
            extra={
                "reconciliation_version": RECONCILIATION_VERSION,
                "ensemble_selection_version": ENSEMBLE_SELECTION_VERSION,
                "l9_weight_window_version": L9_WEIGHT_WINDOW_VERSION,
                "raw_oof_path": raw_p.name,
                "raw_oof_sha256": compute_file_sha256(raw_p),
                "input_oof_fingerprints": {"base_e08": e08_sha},
            },
        )

    _stamp_v4_mock_context_fingerprints(paths, cfg, sync_e01_scores=True)
    # Also stamp E11 / E11-DIR context fingerprints when present.
    if include_e11:
        folds_df = validate_locked_folds_frame(
            pd.read_csv(paths.processed_data_dir / str(cfg["cv"]["folds_filename"])),
            valid_end_day=int(cfg["data"]["valid_end_day"]),
        )
        day_to_col = {int(d): i for i, d in enumerate(d_nums)}
        fs_list = train_mod._extract_fold_splits(folds_df, day_to_col)
        fp_cache = DatasetFingerprintCache(
            sales_df,
            sales_mat,
            price_mat,
            fs_list,
            d_nums=d_nums,
            calendar_df=cal_df,
            day_cols=day_cols,
        )
        feat_cfg = cfg["stage4"].get("features") or {}
        store_feat_cfg = {
            "lags": list(int(x) for x in feat_cfg.get("lags", train_mod.DEFAULT_LAGS)),
            "min_lag": int(feat_cfg.get("min_lag", train_mod.M5_FORECAST_HORIZON)),
            "rolling_windows": list(
                int(w) for w in feat_cfg.get("rolling_windows", train_mod.DEFAULT_ROLLING_WINDOWS)
            ),
            "te_smoothing": float(feat_cfg.get("te_smoothing", 10.0)),
            "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
        }
        e11_fnames = train_mod.E11_SPEC.feature_names(
            lags=store_feat_cfg["lags"], rolling_windows=store_feat_cfg["rolling_windows"]
        )
        sel_mono = tuple(cfg["stage4"]["e11_e13"]["selective_monotone_cols"])
        mono_vec = tuple(-1 if name in sel_mono else 0 for name in e11_fnames)
        for mfile, eid, mname, extra_xgb in [
            ("e11_xgboost_trend_meta.json", "E11", "xgboost_trend", {}),
            (
                "e11dir_xgboost_mono_meta.json",
                "E11-DIR",
                "xgboost_mono",
                {"monotone_constraints": mono_vec},
            ),
        ]:
            mp = paths.models_dir / mfile
            d = json.loads(mp.read_text(encoding="utf-8"))
            xgb_cfg = {**dict(cfg["stage4"]["xgboost"]), **extra_xgb}
            ctx = fp_cache.experiment_context_fingerprints(
                exp_id=eid,
                model_name=mname,
                protocol_versions={
                    "metric_version": WRMSSE_METRIC_VERSION,
                    "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
                    "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
                    "stage4_selection_protocol_version": (
                        train_mod.STAGE4_SELECTION_PROTOCOL_VERSION
                    ),
                    **train_mod._feature_impl_versions_for_spec(train_mod.E11_SPEC),
                },
                feature_spec=train_mod.E11_SPEC,
                feature_config=store_feat_cfg,
                model_config={
                    "xgboost_cfg": xgb_cfg,
                    "objective_name": str(cfg["stage4"]["downstream_loss"]["objective"]),
                    "tweedie_power": float(
                        cfg["stage4"]["downstream_loss"]["tweedie_variance_power"]
                    ),
                },
                seed=int(cfg["project"]["seed"]),
                weight_window_days=weight_window_days,
                embargo_days=int(cfg["cv"].get("embargo_days", 0)),
            )
            d.update(ctx)
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    return {
        "paths": paths,
        "cfg": cfg,
        "sales_df": sales_df,
        "cal_df": cal_df,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "day_cols": day_cols,
        "d_nums": d_nums,
        "fold_splits": fold_splits,
        "evaluator": evaluator,
        "metas": {
            "E02": e02,
            "E03": e03,
            "E04": e04,
            "E05": e05,
            "E06a": e06a,
            "E06b": e06b,
            "E07": e07,
            "E08": e08,
            "E09": e09,
        },
    }


def test_independent_oracle_41_vs_37_columns() -> None:
    assert len(ORACLE_41_COLS) == 41
    assert len(ORACLE_37_COLS) == 37
    assert set(ORACLE_41_COLS) - set(ORACLE_37_COLS) == set(ORACLE_TE_COLS)

    spec_on = Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_loo_te=True,
        use_price_snap_interactions=True,
    )
    spec_off = Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_loo_te=False,
        use_price_snap_interactions=True,
    )
    assert tuple(spec_on.feature_names()) == ORACLE_41_COLS
    assert tuple(spec_off.feature_names()) == ORACLE_37_COLS
    assert len(train_mod.E11_SPEC.feature_names()) == 41
    assert train_mod.E11_SPEC.use_loo_te is False


def test_normalize_downstream_features_hybrid_and_typos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_cfg: dict[str, Any] = {"project": {"seed": 42}, "cv": {"embargo_days": 0}, "stage4": {}}
    assert train_mod._normalize_stage4_config(copy.deepcopy(base_cfg))["stage4"] == {}

    cfg_none = copy.deepcopy(base_cfg)
    cfg_none["stage4"]["downstream_features"] = None
    assert train_mod._normalize_stage4_config(cfg_none)["stage4"]["downstream_features"] == {}

    cfg_empty = copy.deepcopy(base_cfg)
    cfg_empty["stage4"]["downstream_features"] = {}
    assert train_mod._normalize_stage4_config(cfg_empty)["stage4"]["downstream_features"] == {}

    for valid_bool in (True, False):
        cfg_ok = copy.deepcopy(base_cfg)
        cfg_ok["stage4"]["downstream_features"] = {"use_loo_te": valid_bool}
        norm = train_mod._normalize_stage4_config(cfg_ok)
        assert norm["stage4"]["downstream_features"]["use_loo_te"] is valid_bool

    for bad_mapping in (False, 0, 1, "false", []):
        cfg_bad_map = copy.deepcopy(base_cfg)
        cfg_bad_map["stage4"]["downstream_features"] = bad_mapping
        with pytest.raises(ValueError, match="downstream_features"):
            train_mod._normalize_stage4_config(cfg_bad_map)

    for bad_leaf in (None, 0, 1, "false", "true", [], {}):
        cfg_bad_leaf = copy.deepcopy(base_cfg)
        cfg_bad_leaf["stage4"]["downstream_features"] = {"use_loo_te": bad_leaf}
        with pytest.raises(ValueError, match="use_loo_te"):
            train_mod._normalize_stage4_config(cfg_bad_leaf)

    for typo_key in ("use_te", "use_loo_target_encoding"):
        cfg_typo = copy.deepcopy(base_cfg)
        cfg_typo["stage4"]["downstream_features"] = {typo_key: False}
        with pytest.raises(ValueError, match="downstream_features"):
            train_mod._normalize_stage4_config(cfg_typo)

    # Typo must fail BEFORE touching cache.
    env = _build_synthetic_full_cache(tmp_path / "ws_typo")
    monkeypatch.setattr(
        train_mod,
        "_try_load_cached_meta",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Cache must not be consulted")),
    )
    bad_cfg = copy.deepcopy(env["cfg"])
    bad_cfg["stage4"]["downstream_features"] = {"use_te": False}
    with pytest.raises(ValueError, match="downstream_features"):
        run_stage4_suite(config=bad_cfg, paths=env["paths"], experiments=["E05"])


def test_real_yaml_overlay_merge_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    overlay_path = repo_root / "configs" / "stage4_downstream_no_te.yaml"
    assert overlay_path.is_file(), f"Missing overlay YAML: {overlay_path}"
    overlay_cfg = train_mod._read_yaml_dict(overlay_path)
    assert overlay_cfg == {"stage4": {"downstream_features": {"use_loo_te": False}}}

    default_cfg = train_mod._normalize_stage4_config(
        train_mod._resolve_stage4_config(None, M5Paths.from_root(repo_root))
    )
    merged_cfg = train_mod._normalize_stage4_config(
        train_mod._resolve_stage4_config(overlay_cfg, M5Paths.from_root(repo_root))
    )
    assert default_cfg["stage4"].get("downstream_features", {}).get("use_loo_te", True) is True
    assert merged_cfg["stage4"]["downstream_features"]["use_loo_te"] is False
    # Check non-overlay settings remain identical.
    d_s4 = {k: v for k, v in default_cfg["stage4"].items() if k != "downstream_features"}
    m_s4 = {k: v for k, v in merged_cfg["stage4"].items() if k != "downstream_features"}
    assert d_s4 == m_s4


def test_shared_helpers_match_suite_fingerprints_and_hit_miss_6_of_6(tmp_path: Path) -> None:
    env = _build_synthetic_full_cache(tmp_path / "ws_fp", include_e11=True)
    paths = env["paths"]
    cfg_v4 = copy.deepcopy(env["cfg"])
    cfg_note = copy.deepcopy(env["cfg"])
    cfg_note["stage4"]["downstream_features"] = {"use_loo_te": False}

    norm_v4 = train_mod._normalize_stage4_config(cfg_v4)
    norm_note = train_mod._normalize_stage4_config(cfg_note)
    seed = int(norm_v4["project"]["seed"])
    ww = int(norm_v4["cv"]["weight_window_days"])
    emb = int(norm_v4["cv"].get("embargo_days", 0))
    fp_cache = DatasetFingerprintCache(
        env["sales_df"],
        env["sales_mat"],
        env["price_mat"],
        env["fold_splits"],
        d_nums=env["d_nums"],
        calendar_df=env["cal_df"],
        day_cols=env["day_cols"],
    )

    bundle_v4 = train_mod.build_stage4_experiment_specs(norm_v4, seed)
    bundle_note = train_mod.build_stage4_experiment_specs(norm_note, seed)
    assert bundle_v4["e04_spec"].use_loo_te is True
    assert bundle_note["e04_spec"].use_loo_te is True
    assert tuple(bundle_v4["e05_spec"].feature_names()) == ORACLE_41_COLS
    assert tuple(bundle_note["e05_spec"].feature_names()) == ORACLE_37_COLS
    assert bundle_note["downstream_spec"] == bundle_note["e05_spec"]

    # Check shared helper matches stamped suite fingerprints on all IDs (E01..E13).
    e01_ctx_helper = train_mod.build_experiment_context_fingerprints(
        "E01",
        fp_cache=fp_cache,
        cfg=norm_v4,
        seed=seed,
        weight_window_days=ww,
        embargo_days=emb,
        store_feat_cfg=bundle_v4["store_feat_cfg"],
        specs_bundle=bundle_v4,
    )
    e01_meta = json.loads((paths.models_dir / "e01_lightgbm_tweedie_meta.json").read_text("utf-8"))
    assert e01_ctx_helper["fit_context_sha256"] == e01_meta["fit_context_sha256"]
    assert e01_ctx_helper["eval_context_sha256"] == e01_meta["eval_context_sha256"]

    target_6 = [
        ("E05", "e05_lightgbm_tweedie_meta.json"),
        ("E06a", "e06a_lightgbm_tweedie_12_meta.json"),
        ("E06b", "e06b_lightgbm_poisson_meta.json"),
        ("E07", "e07_catboost_meta.json"),
        ("E08", "e08_xgboost_meta.json"),
        ("E09", "e09_lightgbm_tuned_meta.json"),
    ]
    for eid, mfile in target_6:
        mp = paths.models_dir / mfile
        d = json.loads(mp.read_text("utf-8"))
        ctx_v4 = train_mod.build_experiment_context_fingerprints(
            eid,
            fp_cache=fp_cache,
            cfg=norm_v4,
            seed=seed,
            weight_window_days=ww,
            embargo_days=emb,
            store_feat_cfg=bundle_v4["store_feat_cfg"],
            specs_bundle=bundle_v4,
        )
        ctx_note = train_mod.build_experiment_context_fingerprints(
            eid,
            fp_cache=fp_cache,
            cfg=norm_note,
            seed=seed,
            weight_window_days=ww,
            embargo_days=emb,
            store_feat_cfg=bundle_note["store_feat_cfg"],
            specs_bundle=bundle_note,
        )
        assert ctx_v4["fit_context_sha256"] == d["fit_context_sha256"], eid
        assert ctx_note["fit_context_sha256"] != d["fit_context_sha256"], eid
        assert ctx_note["eval_context_sha256"] == d["eval_context_sha256"], eid

        # Same artifact: HIT under v4 default, MISS under NoTE due to fit_context_sha256.
        hit = train_mod._try_load_cached_meta(
            mp,
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
            require_optuna_study=(eid == "E09"),
            expected_save_models=True,
            require_artifact_contract=True,
            expected_exp_id=eid,
            expected_model_name=str(d["model_name"]),
            expected_fit_context_sha256=ctx_v4["fit_context_sha256"],
            expected_selection_context_sha256=ctx_v4["selection_context_sha256"],
            expected_eval_context_sha256=ctx_v4["eval_context_sha256"],
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            weight_window_days=ww,
        )
        assert hit is not None, f"{eid} expected HIT under v4 default"

        miss = train_mod._try_load_cached_meta(
            mp,
            price_mat=env["price_mat"],
            fold_splits=env["fold_splits"],
            require_release_zero_compliance=True,
            require_cv_protocol_version=True,
            require_oof_fingerprint=True,
            require_optuna_study=(eid == "E09"),
            expected_save_models=True,
            require_artifact_contract=True,
            expected_exp_id=eid,
            expected_model_name=str(d["model_name"]),
            expected_fit_context_sha256=ctx_note["fit_context_sha256"],
            expected_selection_context_sha256=ctx_note["selection_context_sha256"],
            expected_eval_context_sha256=ctx_note["eval_context_sha256"],
            evaluator=env["evaluator"],
            sales_mat=env["sales_mat"],
            weight_window_days=ww,
        )
        assert miss is None, f"{eid} expected MISS under NoTE"

    # Seeded immutable IDs (E02, E03, E04, E11, E11-DIR) must match identically under NoTE.
    e11_fnames = train_mod.E11_SPEC.feature_names(
        lags=bundle_note["store_feat_cfg"]["lags"],
        rolling_windows=bundle_note["store_feat_cfg"]["rolling_windows"],
    )
    for eid, mfile in [
        ("E02", "e02_lightgbm_tweedie_meta.json"),
        ("E03", "e03_lightgbm_tweedie_meta.json"),
        ("E04", "e04_lightgbm_tweedie_meta.json"),
        ("E11", "e11_xgboost_trend_meta.json"),
        ("E11-DIR", "e11dir_xgboost_mono_meta.json"),
    ]:
        d = json.loads((paths.models_dir / mfile).read_text("utf-8"))
        ctx_note = train_mod.build_experiment_context_fingerprints(
            eid,
            fp_cache=fp_cache,
            cfg=norm_note,
            seed=seed,
            weight_window_days=ww,
            embargo_days=emb,
            store_feat_cfg=bundle_note["store_feat_cfg"],
            specs_bundle=bundle_note,
            e11_feature_names=e11_fnames,
        )
        assert ctx_note["fit_context_sha256"] == d["fit_context_sha256"], eid
        assert ctx_note["eval_context_sha256"] == d["eval_context_sha256"], eid

    # Check E10 / E12 / E13 helper matches suite metadata too.
    e10_d = json.loads((paths.models_dir / "e10_oof_ensemble_meta.json").read_text("utf-8"))
    e10_ctx = train_mod.build_experiment_context_fingerprints(
        "E10",
        fp_cache=fp_cache,
        cfg=norm_v4,
        seed=seed,
        weight_window_days=ww,
        embargo_days=emb,
        store_feat_cfg=bundle_v4["store_feat_cfg"],
        specs_bundle=bundle_v4,
        dependency_fingerprints=e10_d["input_oof_fingerprints"],
        candidate_names=e10_d["candidate_names"],
        candidate_exp_ids=norm_v4["stage4"]["ensemble"]["candidate_exp_ids"],
    )
    assert e10_ctx["fit_context_sha256"] == e10_d["fit_context_sha256"]
    for eid, mfile in [
        ("E12", "e12_l9_reconciled_meta.json"),
        ("E13", "e13_mlp_l9_meta.json"),
    ]:
        d = json.loads((paths.models_dir / mfile).read_text("utf-8"))
        ctx = train_mod.build_experiment_context_fingerprints(
            eid,
            fp_cache=fp_cache,
            cfg=norm_v4,
            seed=seed,
            weight_window_days=ww,
            embargo_days=emb,
            store_feat_cfg=bundle_v4["store_feat_cfg"],
            specs_bundle=bundle_v4,
            dependency_fingerprints=d["input_oof_fingerprints"],
        )
        assert ctx["fit_context_sha256"] == d["fit_context_sha256"], eid


def test_scoped_te_spy_e04_calls_te_while_e05_to_e09_skip_te(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_synthetic_full_cache(tmp_path / "ws_spy", include_e11=True)
    store = Stage4FeatureStore(
        sales_val_df=env["sales_df"],
        calendar_df=env["cal_df"],
        sales_mat=env["sales_mat"],
        price_mat=env["price_mat"],
        day_cols=env["day_cols"],
    )
    orig_te = train_mod.compute_in_fold_loo_te
    te_calls: list[str] = []
    active_exp = {"eid": ""}

    def _spy_te(*args: Any, **kwargs: Any) -> Any:
        te_calls.append(active_exp["eid"])
        return orig_te(*args, **kwargs)

    monkeypatch.setattr(train_mod, "compute_in_fold_loo_te", _spy_te)

    # E04 must still invoke TE.
    active_exp["eid"] = "E04"
    e04_spec = Stage4FeatureSpec(
        filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
    )
    sp = env["fold_splits"][0]
    res_e04 = store.build_fold_matrices(sp["train_idx"], sp["val_idx"], e04_spec)
    assert len(res_e04["feature_names"]) == 34
    assert te_calls.count("E04") == 4

    # Under NoTE, E05..E09 must make 0 calls to compute_in_fold_loo_te.
    cfg_note = copy.deepcopy(env["cfg"])
    cfg_note["stage4"]["downstream_features"] = {"use_loo_te": False}
    bundle = train_mod.build_stage4_experiment_specs(
        train_mod._normalize_stage4_config(cfg_note), int(cfg_note["project"]["seed"])
    )
    te_calls.clear()
    for eid in ("E05", "E06a", "E06b", "E07", "E08", "E09"):
        active_exp["eid"] = eid
        spec_for_eid = bundle["e05_spec"] if eid == "E05" else bundle["downstream_spec"]
        res_f = store.build_fold_matrices(sp["train_idx"], sp["val_idx"], spec_for_eid)
        assert tuple(res_f["feature_names"]) == ORACLE_37_COLS
        assert te_calls == [], f"{eid} must not invoke compute_in_fold_loo_te"

    # E11 / E11-DIR remain 41 columns with use_loo_te=False.
    active_exp["eid"] = "E11"
    res_e11 = store.build_fold_matrices(sp["train_idx"], sp["val_idx"], train_mod.E11_SPEC)
    assert len(res_e11["feature_names"]) == 41
    assert not any(c.startswith("te_") for c in res_e11["feature_names"])
    assert te_calls == []


def test_e11_refresh_inside_e08_worker_and_full_suite_candidates_breakdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_synthetic_full_cache(tmp_path / "ws_e08_refresh", include_e11=True, e08_fill=1.8)
    paths = env["paths"]
    cfg_note = copy.deepcopy(env["cfg"])
    cfg_note["stage4"]["downstream_features"] = {"use_loo_te": False}

    # Record byte hashes of seeded E11/E11-DIR model & OOF files before running E08.
    e11_model_paths = sorted(paths.models_dir.glob("e11_xgboost_trend_fold_*.ubj"))
    e11d_model_paths = sorted(paths.models_dir.glob("e11dir_xgboost_mono_fold_*.ubj"))
    e11_oof_p = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11d_oof_p = paths.models_dir / "oof_e11dir_xgboost_mono.npy"
    before_bytes_sha = {
        p.name: compute_file_sha256(p)
        for p in [*e11_model_paths, *e11d_model_paths, e11_oof_p, e11d_oof_p]
    }
    e11_meta_p = paths.models_dir / "e11_xgboost_trend_meta.json"
    e11_before_meta = json.loads(e11_meta_p.read_text("utf-8"))

    # Replace run_xgboost_experiment so E08 returns new OOF (fill=1.5); E11/E11-DIR must not refit.
    def _fake_xgb(**kwargs: Any) -> dict[str, Any]:
        eid = kwargs["exp_id"]
        if eid != "E08":
            raise AssertionError(f"Unexpected XGBoost refit for {eid}")
        n_folds = len(kwargs["fold_splits"])
        n_series = env["sales_mat"].shape[0]
        horizon = len(kwargs["fold_splits"][0]["val_idx"])
        oof_p = paths.models_dir / "oof_e08_xgboost.npy"
        oof_arr = np.full((n_folds, n_series, horizon), 1.5, dtype=np.float32)
        np.save(oof_p, oof_arr)
        fs: list[float] = []
        fl: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(kwargs["fold_splits"]):
            ev_res = kwargs["evaluator"].evaluate_fold(
                train_sales_2d=env["sales_mat"][:, sp["train_idx"]],
                train_prices_2d=env["price_mat"][:, sp["train_idx"]],
                val_true_2d=env["sales_mat"][:, sp["val_idx"]],
                val_pred_2d=oof_arr[f_pos].astype(np.float64),
                weight_window_days=int(cfg_note["cv"]["weight_window_days"]),
            )
            fs.append(float(ev_res["wrmsse"]))
            fl[int(sp["fold"])] = {int(k): float(v) for k, v in ev_res["level_wrmsse"].items()}
        mean_v = float(np.mean(fs))
        std_v = float(np.std(fs))
        mfiles, mshas = [], []
        for sp in kwargs["fold_splits"]:
            mf = paths.models_dir / f"e08_xgboost_fold_{int(sp['fold'])}.ubj"
            mf.write_text("new_e08_model", encoding="utf-8")
            mfiles.append(mf.name)
            mshas.append(compute_file_sha256(mf))
        meta = {
            "exp_id": "E08",
            "model_name": "xgboost",
            "hypothesis": "new NoTE E08",
            "val_wrmsse_mean": mean_v,
            "val_wrmsse_std": std_v,
            "fold_wrmsse": fs,
            "fold_level_wrmsse": fl,
            "train_time_sec": 33.0,
            "peak_ram_mb": 999.0,
            "runtime_status": "measured",
            "ram_status": "measured",
            "reference_exp_id": kwargs["reference_exp_id"],
            "reference_wrmsse": kwargs["reference_wrmsse"],
            "delta_wrmsse": mean_v - kwargs["reference_wrmsse"],
            "decision": "keep" if mean_v < kwargs["reference_wrmsse"] else "discard",
            "notes": f"folds={[round(v, 4) for v in fs]}",
            "metric_version": WRMSSE_METRIC_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
            "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
            "oof_path": oof_p.name,
            "oof_sha256": compute_file_sha256(oof_p),
            "save_models": True,
            "model_files": mfiles,
            "model_files_sha256": mshas,
            **kwargs["context_fingerprints"],
        }
        mp = paths.models_dir / "e08_xgboost_meta.json"
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        meta["meta_path"] = str(mp)
        return meta

    monkeypatch.setattr(train_mod, "run_xgboost_experiment", _fake_xgb)

    # Ensure E05..E07, E09 prerequisites are present under NoTE context so worker E08 hits prereqs.
    fp_cache = DatasetFingerprintCache(
        env["sales_df"],
        env["sales_mat"],
        env["price_mat"],
        env["fold_splits"],
        d_nums=env["d_nums"],
        calendar_df=env["cal_df"],
        day_cols=env["day_cols"],
    )
    norm_note = train_mod._normalize_stage4_config(cfg_note)
    bundle_note = train_mod.build_stage4_experiment_specs(
        norm_note, int(norm_note["project"]["seed"])
    )
    for eid, mfile in [
        ("E05", "e05_lightgbm_tweedie_meta.json"),
        ("E06a", "e06a_lightgbm_tweedie_12_meta.json"),
        ("E06b", "e06b_lightgbm_poisson_meta.json"),
        ("E07", "e07_catboost_meta.json"),
        ("E09", "e09_lightgbm_tuned_meta.json"),
    ]:
        mp = paths.models_dir / mfile
        d = json.loads(mp.read_text("utf-8"))
        ctx_n = train_mod.build_experiment_context_fingerprints(
            eid,
            fp_cache=fp_cache,
            cfg=norm_note,
            seed=int(norm_note["project"]["seed"]),
            weight_window_days=int(norm_note["cv"]["weight_window_days"]),
            embargo_days=int(norm_note["cv"].get("embargo_days", 0)),
            store_feat_cfg=bundle_note["store_feat_cfg"],
            specs_bundle=bundle_note,
        )
        d.update(ctx_n)
        mp.write_text(json.dumps(d, indent=2), encoding="utf-8")

    summary = run_stage4_suite(config=cfg_note, paths=paths, experiments=["E08"], force=False)
    new_e08_score = float(summary["experiments"]["E08"]["val_wrmsse_mean"])

    # E11/E11-DIR model & OOF bytes must be untouched.
    for name, old_sha in before_bytes_sha.items():
        assert compute_file_sha256(paths.models_dir / name) == old_sha, name

    # E11 meta must have refreshed reference/delta/decision/notes against new E08.
    e11_after = json.loads(e11_meta_p.read_text("utf-8"))
    assert e11_after["reference_exp_id"] == "E08"
    assert e11_after["reference_wrmsse"] == pytest.approx(new_e08_score)
    assert e11_after["reference_wrmsse"] != pytest.approx(e11_before_meta["reference_wrmsse"])
    expected_delta = float(e11_after["val_wrmsse_mean"]) - new_e08_score
    assert e11_after["delta_wrmsse"] == pytest.approx(expected_delta)
    assert e11_after["decision"] == ("keep" if expected_delta < 0.0 else "discard")
    assert (
        f"delta_vs_ref={expected_delta:+.4f}" in e11_after["notes"]
        or "folds=" in e11_after["notes"]
    )

    # Immutable E11 fields stay identical; full_suite_candidates_* match production recomputation.
    for k in (
        "exp_id",
        "model_name",
        "val_wrmsse_mean",
        "val_wrmsse_std",
        "fold_wrmsse",
        "oof_sha256",
        "model_files_sha256",
        "fit_context_sha256",
        "eval_context_sha256",
        "train_time_sec",
        "peak_ram_mb",
    ):
        assert e11_after[k] == e11_before_meta[k], k

    all_metas = {eid: dict(m) for eid, m in summary["experiments"].items()}
    cand_ids = list(norm_note["stage4"]["ensemble"]["candidate_exp_ids"])
    recomp_rb = compute_experiment_runtime_breakdown(
        "E11",
        e11_after,
        all_metas,
        shared_prep_time_sec=e11_after["runtime_breakdown"]["shared_prep_time_sec"],
        shared_prep_warm=e11_after["runtime_breakdown"]["shared_prep_warm"],
        configured_candidate_exp_ids=cand_ids,
        resource_metrics_origin="preserved_from_original_fit",
        expected_n_folds=len(env["fold_splits"]),
    )
    recomp_ram = compute_experiment_ram_breakdown(
        "E11",
        e11_after,
        all_metas,
        shared_prep_peak_ram_mb=e11_after["ram_breakdown"]["shared_prep_peak_ram_mb"],
        shared_prep_ram_status=e11_after["ram_breakdown"]["shared_prep_ram_status"],
        configured_candidate_exp_ids=cand_ids,
        resource_metrics_origin="preserved_from_original_fit",
        expected_n_folds=len(env["fold_splits"]),
    )
    assert e11_after["runtime_breakdown"]["full_suite_candidates_runtime_sec"] == pytest.approx(
        recomp_rb["full_suite_candidates_runtime_sec"]
    )
    assert e11_after["ram_breakdown"]["full_suite_candidates_peak_ram_mb"] == pytest.approx(
        recomp_ram["full_suite_candidates_peak_ram_mb"]
    )

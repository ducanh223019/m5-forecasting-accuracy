"""Official regression tests for Post-Stage-A remediation (STA-R1-01 & STA-R1-02)."""

from __future__ import annotations

import copy
import csv
import errno
import json
import os
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.evaluate import CheckStatus
from m5_forecasting.train import (
    EXPERIMENT_RECORD_COLUMNS,
    CsvCorruptionError,
    ExperimentRecord,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _atomic_write_csv,
    _build_e00_experiment_record,
    _build_lgb_train_params,
    _compute_model_eligibility,
    _csv_row_matches_record,
    _reconcile_experiments_csv,
    _validate_exp_id,
    build_price_matrix,
    compute_experiment_runtime_breakdown,
    compute_file_sha256,
    log_experiment,
    run_stage4_suite,
    run_training,
)
from tests.test_audit_04_fixes import _write_custom_folds_workspace
from tests.test_audit_04_lan1_fixes import _build_full_valid_stage4_cache

# ---------------------------------------------------------------------------
# Local Synthetic Helpers (kept independent of test_audit_05_fixes.py)
# ---------------------------------------------------------------------------


def _build_optuna_workspace(
    tmp_path: Path,
    *,
    n_trials: int = 4,
    train_ends: list[int] | None = None,
) -> dict[str, Any]:
    """Create a fast synthetic Optuna workspace without touching test_audit_05_fixes.py."""
    ends = train_ends or [65]
    n_days = max(ends) + 10
    paths, cfg, sales_mat, fold_splits = _write_custom_folds_workspace(
        tmp_path,
        n_days=n_days,
        train_ends=ends,
        horizon=5,
        embargo_days=0,
    )
    cfg["stage4"]["lgbm_ablation"] = {"n_estimators": 2, "early_stopping_rounds": 1}
    cfg["stage4"]["optuna"] = {
        "n_trials": n_trials,
        "search_n_estimators": 2,
        "search_early_stopping_rounds": 1,
        "final_n_estimators": 2,
        "final_early_stopping_rounds": 1,
        "space": {
            "learning_rate": [0.05, 0.15],
            "num_leaves": [4, 7],
            "min_child_samples": [2, 4],
            "colsample_bytree": [0.7, 1.0],
            "subsample": [0.7, 1.0],
            "subsample_freq": [1],
            "reg_alpha": [0.001, 1.0],
            "reg_lambda": [0.001, 1.0],
        },
    }
    cal_df = pd.read_csv(paths.raw_data_dir / "calendar.csv")
    prices_df = pd.read_csv(paths.raw_data_dir / "sell_prices.csv")
    sales_df = pd.read_csv(paths.raw_data_dir / "sales_train_validation.csv")
    day_cols = [f"d_{i + 1}" for i in range(sales_mat.shape[1])]
    price_mat = build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols, lags=(28, 35))
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    base_lgb_params, _, _ = _build_lgb_train_params(cfg["stage4"]["lgbm_ablation"])
    return {
        "paths": paths,
        "cfg": cfg,
        "sales_mat": sales_mat,
        "price_mat": price_mat,
        "fold_splits": fold_splits,
        "store": store,
        "ev": ev,
        "spec": spec,
        "base_lgb_params": base_lgb_params,
    }


def _build_e09_e10_stage4_env(
    tmp_path: Path,
    *,
    n_trials: int = 4,
    keep_e10_cache: bool = False,
) -> dict[str, Any]:
    """Create a 2-fold Stage 4 cache where E00..E08 pass all gates and E09/E10 run live."""
    env = _build_full_valid_stage4_cache(tmp_path)
    paths: M5Paths = env["paths"]
    cfg = copy.deepcopy(env["cfg"])
    cfg["satisficing_thresholds"] = {
        "max_train_time_sec": 2700.0,
        "max_ram_mb": 24576.0,
        "min_pred": 0.0,
        "cold_start_recent_weeks": 15,
        "cold_start_max_ratio": 10.0,
    }
    cfg["stage4"]["optuna"] = {
        "n_trials": n_trials,
        "search_n_estimators": 2,
        "search_early_stopping_rounds": 1,
        "final_n_estimators": 2,
        "final_early_stopping_rounds": 1,
        "space": {
            "learning_rate": [0.05, 0.15],
            "num_leaves": [4, 7],
            "min_child_samples": [2, 4],
            "colsample_bytree": [0.7, 1.0],
            "subsample": [0.7, 1.0],
            "subsample_freq": [1],
            "reg_alpha": [0.001, 1.0],
            "reg_lambda": [0.001, 1.0],
        },
    }
    cfg["stage4"]["ensemble"] = {
        "candidate_exp_ids": ["E05", "E08", "E09"],
        "n_random_starts": 2,
        "max_opt_iter": 10,
        "check_reconciliation": False,
    }

    for pattern in (
        "e09_lightgbm_tuned_meta.json",
        "oof_e09_lightgbm_tuned.npy",
        "e09_optuna_study.json",
        "e09_lightgbm_tuned_fold_*.txt",
    ):
        for p in paths.models_dir.glob(pattern):
            p.unlink(missing_ok=True)
    if not keep_e10_cache:
        for pattern in ("e10_oof_ensemble_meta.json", "oof_e10_oof_ensemble.npy"):
            for p in paths.models_dir.glob(pattern):
                p.unlink(missing_ok=True)

    # Ensure cached E02..E08 have valid measured resource telemetry so E09->E10
    # propagation tests isolate E09's partial_resumed state cleanly.
    for meta_p in sorted(paths.models_dir.glob("e0[2-8]*_meta.json")):
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        d["train_time_sec"] = 10.0
        d["observed_step_runtime_sec"] = 10.0
        d["peak_ram_mb"] = 400.0
        d["observed_step_peak_ram_mb"] = 400.0
        d["runtime_status"] = "measured"
        d["ram_status"] = "measured"
        d["runtime_breakdown"] = {
            "measured_step_wall_clock_sec": 10.0,
            "observed_step_wall_clock_sec": 10.0,
            "shared_prep_time_sec": 1.0,
            "cv_reproduction_runtime_sec": 11.0,
            "observed_cv_runtime_sec": 11.0,
            "runtime_status": "measured",
            "participating_cv_ancestors": [],
        }
        d["ram_breakdown"] = {
            "step_peak_ram_mb": 400.0,
            "observed_step_peak_ram_mb": 400.0,
            "shared_prep_peak_ram_mb": 200.0,
            "cv_reproduction_peak_ram_mb": 400.0,
            "observed_cv_peak_ram_mb": 400.0,
            "ram_status": "measured",
            "participating_cv_ancestors": [],
        }
        meta_p.write_text(json.dumps(d, indent=2), encoding="utf-8")

    env["cfg"] = cfg
    return env


def _interrupt_e09_suite_on_fold(
    cfg: dict[str, Any],
    paths: M5Paths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    target_fold_sub: str = "fold_0",
    completed_trials_limit: int = 2,
) -> list[Path]:
    """Run suite E09 and raise KeyboardInterrupt after N completed trials on target fold."""
    seen_urls: list[str] = []
    orig_create = optuna.create_study
    orig_set_attr = optuna.Study.set_user_attr

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_urls.append(st_url)
        return orig_create(*args, **kwargs)

    def _interrupt_cb(self: optuna.Study, key: str, value: Any) -> None:
        orig_set_attr(self, key, value)
        if (
            target_fold_sub in self.study_name
            and key == "tpe_sampler_state"
            and isinstance(value, dict)
            and int(value.get("completed_trial_count", 0)) >= completed_trials_limit
        ):
            raise KeyboardInterrupt(
                f"simulated interrupt on {target_fold_sub} after {completed_trials_limit} trials"
            )

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "create_study", _spy_create)
        mp.setattr(optuna.Study, "set_user_attr", _interrupt_cb)
        with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
            run_stage4_suite(config=cfg, paths=paths, experiments=["E09"], force=False)

    return [Path(u.replace("sqlite:///", "")) for u in seen_urls]


def _make_record(
    exp_id: str,
    *,
    hypothesis: str = "hyp",
    model_name: str = "lightgbm_tweedie",
    val_wrmsse_mean: float = 0.85,
    val_wrmsse_std: float = 0.02,
    train_time_sec: float | None = 12.5,
    peak_ram_mb: float | None = 512.0,
    decision: str = "keep",
    notes: str = "ok",
    reference_exp_id: str | None = "E01",
    reference_wrmsse: float | None = 0.90,
    delta_wrmsse: float | None = -0.05,
) -> ExperimentRecord:
    return ExperimentRecord(
        exp_id=exp_id,
        hypothesis=hypothesis,
        model_name=model_name,
        val_wrmsse_mean=val_wrmsse_mean,
        val_wrmsse_std=val_wrmsse_std,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,  # type: ignore[arg-type]
        notes=notes,
        reference_exp_id=reference_exp_id,
        reference_wrmsse=reference_wrmsse,
        delta_wrmsse=delta_wrmsse,
    )


def _read_raw_csv_rows(csv_path: Path) -> list[list[str]]:
    text = csv_path.read_bytes().decode("utf-8", errors="strict")
    return list(csv.reader(text.splitlines(), dialect="excel", strict=True))


# ---------------------------------------------------------------------------
# Group A — STA-R1-01 / C2: E09 & E10 Resource Provenance and Eligibility
# ---------------------------------------------------------------------------


def test_e09_mid_study_sqlite_resume_marks_partial_resumed_and_provisional(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-study SQLite resume marks E09 partial_resumed & PROVISIONAL_UNMEASURED with 0 diff."""
    env_ref = _build_e09_e10_stage4_env(tmp_path / "ws_ref", n_trials=4)
    out_ref = run_stage4_suite(
        config=env_ref["cfg"], paths=env_ref["paths"], experiments=["E09"], force=False
    )
    oof_ref = np.load(env_ref["paths"].models_dir / "oof_e09_lightgbm_tuned.npy")

    env_res = _build_e09_e10_stage4_env(tmp_path / "ws_res", n_trials=4)
    db_paths = _interrupt_e09_suite_on_fold(
        env_res["cfg"],
        env_res["paths"],
        monkeypatch,
        target_fold_sub="fold_0",
        completed_trials_limit=2,
    )
    assert len(db_paths) == 1 and db_paths[0].is_file()

    delete_study_calls = 0
    orig_delete = optuna.delete_study

    def _spy_delete(*args: Any, **kwargs: Any) -> Any:
        nonlocal delete_study_calls
        delete_study_calls += 1
        return orig_delete(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "delete_study", _spy_delete)
        out_res = run_stage4_suite(
            config=env_res["cfg"], paths=env_res["paths"], experiments=["E09"], force=False
        )

    assert delete_study_calls == 0
    assert out_ref["experiments"]["E09"]["val_wrmsse_mean"] == pytest.approx(
        out_res["experiments"]["E09"]["val_wrmsse_mean"], abs=1e-12
    )
    oof_res = np.load(env_res["paths"].models_dir / "oof_e09_lightgbm_tuned.npy")
    assert float(np.max(np.abs(oof_res - oof_ref))) == 0.0

    e09 = out_res["experiments"]["E09"]
    assert e09["runtime_status"] == "partial_resumed"
    assert e09["train_time_sec"] is None
    assert e09["ram_status"] == "partial_resumed"
    assert e09["peak_ram_mb"] is None
    assert e09["fold_times_sec"] is None
    assert e09["observed_step_runtime_sec"] > 0.0
    assert e09["observed_step_peak_ram_mb"] > 0.0

    statuses = out_res["eligibility_summary"]["E09"]["statuses"]
    assert statuses["pred_validity"] == CheckStatus.PASS.value
    assert statuses["structural_zero"] == CheckStatus.PASS.value
    assert statuses["cold_start"] == CheckStatus.PASS.value
    assert statuses["artifact_contract"] == CheckStatus.PASS.value
    assert statuses["runtime"] == CheckStatus.NOT_MEASURED.value
    assert statuses["ram"] == CheckStatus.NOT_MEASURED.value
    assert e09["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    csv_df = pd.read_csv(env_res["paths"].reports_dir / "experiments.csv")
    e09_row = csv_df.loc[csv_df["exp_id"] == "E09"].iloc[0]
    assert pd.isna(e09_row["train_time_sec"])
    assert pd.isna(e09_row["peak_ram_mb"])


def test_e09_sqlite_all_trials_complete_pre_checkpoint_is_still_partial_resumed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """done_trials == n_trials interrupted before fold_0.json is still partial_resumed."""
    env = _build_e09_e10_stage4_env(tmp_path / "ws_all_done_pre_ckpt", n_trials=2)
    orig_save_ckpt = train_mod._save_fold_checkpoint

    def _interrupt_before_fold0_ckpt(
        ckpt_dir: Path, fold_id: int, *args: Any, **kwargs: Any
    ) -> Any:
        if fold_id == 0:
            raise KeyboardInterrupt("simulated interrupt right before fold_0.json write")
        return orig_save_ckpt(ckpt_dir, fold_id, *args, **kwargs)

    seen_urls: list[str] = []
    orig_create = optuna.create_study

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        st = kwargs.get("storage")
        st_url = st if isinstance(st, str) else getattr(st, "url", None)
        if isinstance(st_url, str):
            seen_urls.append(st_url)
        return orig_create(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "create_study", _spy_create)
        mp.setattr(train_mod, "_save_fold_checkpoint", _interrupt_before_fold0_ckpt)
        with pytest.raises(KeyboardInterrupt, match="before fold_0.json"):
            run_stage4_suite(
                config=env["cfg"], paths=env["paths"], experiments=["E09"], force=False
            )

    ckpt_dir = train_mod._fold_checkpoint_dir(env["paths"], "E09", "lightgbm_tuned")
    assert not (ckpt_dir / "fold_0.json").exists()
    assert len(seen_urls) == 1
    db_path = Path(seen_urls[0].replace("sqlite:///", ""))
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        done_count = conn.execute(
            "SELECT COUNT(*) FROM trials WHERE state = 'COMPLETE'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert int(done_count) == 2

    delete_study_calls = 0
    orig_delete = optuna.delete_study

    def _spy_delete(*args: Any, **kwargs: Any) -> Any:
        nonlocal delete_study_calls
        delete_study_calls += 1
        return orig_delete(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "delete_study", _spy_delete)
        out = run_stage4_suite(
            config=env["cfg"], paths=env["paths"], experiments=["E09"], force=False
        )

    assert delete_study_calls == 0
    e09 = out["experiments"]["E09"]
    assert e09["runtime_status"] == "partial_resumed"
    assert e09["train_time_sec"] is None
    assert e09["ram_status"] == "partial_resumed"
    assert e09["peak_ram_mb"] is None
    assert e09["fold_times_sec"] is None
    assert e09["observed_step_runtime_sec"] > 0.0
    assert e09["observed_step_peak_ram_mb"] > 0.0
    assert e09["model_eligibility"] == "PROVISIONAL_UNMEASURED"


def test_e09_multi_interruption_p1_p2_p3_preserves_partial_fold_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 interrupts Fold 0 -> P2 finishes Fold 0 & interrupts Fold 1 -> P3 preserves provenance."""
    env = _build_e09_e10_stage4_env(tmp_path / "ws_p1_p2_p3", n_trials=4)
    paths: M5Paths = env["paths"]
    cfg = env["cfg"]

    # P1: interrupt Fold 0 after 2 completed trials
    _interrupt_e09_suite_on_fold(
        cfg, paths, monkeypatch, target_fold_sub="fold_0", completed_trials_limit=2
    )

    # P2: finish Fold 0 cleanly, then interrupt Fold 1 after 2 completed trials
    _interrupt_e09_suite_on_fold(
        cfg, paths, monkeypatch, target_fold_sub="fold_1", completed_trials_limit=2
    )

    ckpt_dir = train_mod._fold_checkpoint_dir(paths, "E09", "lightgbm_tuned")
    fold0_ckpt_p = ckpt_dir / "fold_0.json"
    assert fold0_ckpt_p.is_file()
    fold0_meta = json.loads(fold0_ckpt_p.read_text(encoding="utf-8"))
    assert fold0_meta["partial_sql_resumed"] is True
    assert fold0_meta["fold_dt"] is None
    assert fold0_meta["peak_ram_mb"] is None
    assert fold0_meta["observed_fold_dt"] > 0.0
    assert fold0_meta["observed_peak_ram_mb"] > 0.0

    # P3: resume Fold 0 checkpoint + Fold 1 SQLite study to completion
    out_p3 = run_stage4_suite(config=cfg, paths=paths, experiments=["E09"], force=False)
    e09 = out_p3["experiments"]["E09"]
    assert e09["runtime_status"] == "partial_resumed"
    assert e09["train_time_sec"] is None
    assert e09["ram_status"] == "partial_resumed"
    assert e09["peak_ram_mb"] is None
    assert e09["fold_times_sec"] is None
    assert e09["observed_step_runtime_sec"] >= fold0_meta["observed_fold_dt"]
    assert e09["observed_step_peak_ram_mb"] > 0.0
    assert e09["model_eligibility"] != "ELIGIBLE"
    assert e09["model_eligibility"] == "PROVISIONAL_UNMEASURED"


@pytest.mark.parametrize("bad_state", ["FAIL", "RUNNING"])
def test_e09_recreate_after_fail_or_running_clean_restores_measured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_state: str,
) -> None:
    """TrialState.FAIL / RUNNING triggers delete_study and clean full-fold run -> ELIGIBLE."""
    env = _build_e09_e10_stage4_env(tmp_path / f"ws_{bad_state.lower()}", n_trials=4)
    db_paths = _interrupt_e09_suite_on_fold(
        env["cfg"],
        env["paths"],
        monkeypatch,
        target_fold_sub="fold_0",
        completed_trials_limit=2,
    )
    db_path = db_paths[0]
    url = f"sqlite:///{db_path.resolve().as_posix()}"

    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        study_name = str(conn.execute("SELECT study_name FROM studies").fetchone()[0])
    finally:
        conn.close()

    st = optuna.load_study(study_name=study_name, storage=url)
    st.enqueue_trial({"learning_rate": 0.08})
    t_ask = st.ask()
    if bad_state == "FAIL":
        st.tell(t_ask, state=optuna.trial.TrialState.FAIL)
    train_mod._dispose_optuna_study_storage(st)

    delete_study_calls = 0
    orig_delete = optuna.delete_study

    def _spy_delete(*args: Any, **kwargs: Any) -> Any:
        nonlocal delete_study_calls
        delete_study_calls += 1
        return orig_delete(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(optuna, "delete_study", _spy_delete)
        out = run_stage4_suite(
            config=env["cfg"], paths=env["paths"], experiments=["E09"], force=False
        )

    assert delete_study_calls == 1
    e09 = out["experiments"]["E09"]
    assert e09["runtime_status"] == "measured"
    assert isinstance(e09["train_time_sec"], float) and e09["train_time_sec"] > 0.0
    assert e09["ram_status"] == "measured"
    assert isinstance(e09["peak_ram_mb"], float) and e09["peak_ram_mb"] > 0.0
    assert isinstance(e09["fold_times_sec"], list) and len(e09["fold_times_sec"]) == 2
    assert e09["model_eligibility"] == "ELIGIBLE"


def test_e09_to_e10_propagation_in_memory_cache_reload_and_observed_over_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify E09->E10 NOT_MEASURED propagation, observed over-budget FAIL, and 0-wt control."""
    # (a) Real E09 partial_resumed -> E10 propagation + no double-counted shared_prep
    env = _build_e09_e10_stage4_env(tmp_path / "ws_e09_e10", n_trials=4)
    _interrupt_e09_suite_on_fold(
        env["cfg"],
        env["paths"],
        monkeypatch,
        target_fold_sub="fold_0",
        completed_trials_limit=2,
    )
    out = run_stage4_suite(
        config=env["cfg"],
        paths=env["paths"],
        experiments=["E09", "E10"],
        force=False,
    )
    e09 = out["experiments"]["E09"]
    e10 = out["experiments"]["E10"]
    rb = e10["runtime_breakdown"]
    ram_b = e10["ram_breakdown"]

    assert "E09" in rb["participating_cv_ancestors"]
    assert rb["runtime_status"] == CheckStatus.NOT_MEASURED.value
    assert rb["cv_reproduction_runtime_sec"] is None
    assert ram_b["ram_status"] == CheckStatus.NOT_MEASURED.value
    assert ram_b["cv_reproduction_peak_ram_mb"] is None
    assert e10["satisficing"]["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
    assert e10["satisficing"]["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
    assert e10["model_eligibility"] == "PROVISIONAL_UNMEASURED"

    shared_prep = float(out["shared_prep_time_sec"])
    e10_step = float(rb["measured_step_wall_clock_sec"])
    e10_io = float(rb["required_oof_io_runtime_sec"] or 0.0)
    anc_sum = 0.0
    for aid in rb["participating_cv_ancestors"]:
        am = out["experiments"][aid]
        anc_sum += (
            float(am["observed_step_runtime_sec"])
            if am["train_time_sec"] is None
            else float(am["train_time_sec"])
        )
    expected_obs_cv_rt = e10_step + shared_prep + e10_io + anc_sum
    assert rb["shared_prep_time_sec"] == pytest.approx(shared_prep, abs=1e-9)
    assert rb["observed_cv_runtime_sec"] == pytest.approx(expected_obs_cv_rt, abs=1e-9)

    # Cache reload with refits forbidden
    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Refit must not occur on E09/E10 cache reload")

    with monkeypatch.context() as mp:
        for fn_name in (
            "run_lgbm_experiment",
            "run_xgboost_experiment",
            "run_optuna_lgbm_experiment",
            "run_e10_oof_blend_and_reconciliation",
        ):
            mp.setattr(train_mod, fn_name, _forbid)

        out_reload = run_stage4_suite(
            config=env["cfg"],
            paths=env["paths"],
            experiments=["E09", "E10"],
            force=False,
        )
        e10_rel = out_reload["experiments"]["E10"]
        assert e10_rel["resource_metrics_origin"] == "preserved_from_original_fit"
        assert e10_rel["satisficing"]["statuses"]["runtime"] == CheckStatus.NOT_MEASURED.value
        assert e10_rel["satisficing"]["statuses"]["ram"] == CheckStatus.NOT_MEASURED.value
        assert e10_rel["model_eligibility"] == "PROVISIONAL_UNMEASURED"

        # (b) Observed lower bound > budget -> FAIL -> INELIGIBLE (in-memory & cache reload)
        e09_obs_rt = float(e09["observed_step_runtime_sec"])
        e09_obs_ram = float(e09["observed_step_peak_ram_mb"])

        # Case b1: E09 observed runtime > max_train_time_sec
        cfg_rt_e09 = copy.deepcopy(env["cfg"])
        cfg_rt_e09["satisficing_thresholds"]["max_train_time_sec"] = max(1e-6, e09_obs_rt * 0.5)
        out_rt_e09 = run_stage4_suite(
            config=cfg_rt_e09, paths=env["paths"], experiments=["E09", "E10"], force=False
        )
        assert (
            out_rt_e09["experiments"]["E09"]["satisficing"]["statuses"]["runtime"]
            == CheckStatus.FAIL.value
        )
        assert out_rt_e09["experiments"]["E09"]["model_eligibility"] == "INELIGIBLE"
        assert (
            out_rt_e09["experiments"]["E10"]["satisficing"]["statuses"]["runtime"]
            == CheckStatus.FAIL.value
        )
        assert out_rt_e09["experiments"]["E10"]["model_eligibility"] == "INELIGIBLE"

        # Case b2: E09 alone under budget, E09 + E10 + shared_prep > budget
        e10_obs_cv_rt = float(rb["observed_cv_runtime_sec"])
        e09_cv_obs_rt = float(e09["runtime_breakdown"]["observed_cv_runtime_sec"])
        assert e10_obs_cv_rt > e09_cv_obs_rt
        mid_rt_budget = 0.5 * (e09_cv_obs_rt + e10_obs_cv_rt)
        cfg_rt_mid = copy.deepcopy(env["cfg"])
        cfg_rt_mid["satisficing_thresholds"]["max_train_time_sec"] = mid_rt_budget
        out_rt_mid = run_stage4_suite(
            config=cfg_rt_mid, paths=env["paths"], experiments=["E09", "E10"], force=False
        )
        assert out_rt_mid["experiments"]["E09"]["model_eligibility"] == "PROVISIONAL_UNMEASURED"
        assert (
            out_rt_mid["experiments"]["E10"]["satisficing"]["statuses"]["runtime"]
            == CheckStatus.FAIL.value
        )
        assert out_rt_mid["experiments"]["E10"]["model_eligibility"] == "INELIGIBLE"

        # Standalone in-memory _compute_model_eligibility check on E10
        cs_pass = {"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True}
        e10_standalone_fail = _compute_model_eligibility(
            "E10",
            out_rt_mid["experiments"]["E10"],
            cfg_rt_mid["satisficing_thresholds"],
            cold_start_eval=cs_pass,
        )
        assert e10_standalone_fail["statuses"]["runtime"] == CheckStatus.FAIL.value
        assert e10_standalone_fail["model_eligibility"] == "INELIGIBLE"

        # Case b3: Observed peak RAM > max_ram_mb
        cfg_ram_tight = copy.deepcopy(env["cfg"])
        cfg_ram_tight["satisficing_thresholds"]["max_ram_mb"] = max(1.0, e09_obs_ram * 0.5)
        out_ram_tight = run_stage4_suite(
            config=cfg_ram_tight, paths=env["paths"], experiments=["E09", "E10"], force=False
        )
        assert (
            out_ram_tight["experiments"]["E09"]["satisficing"]["statuses"]["ram"]
            == CheckStatus.FAIL.value
        )
        assert out_ram_tight["experiments"]["E09"]["model_eligibility"] == "INELIGIBLE"
        assert (
            out_ram_tight["experiments"]["E10"]["satisficing"]["statuses"]["ram"]
            == CheckStatus.FAIL.value
        )
        assert out_ram_tight["experiments"]["E10"]["model_eligibility"] == "INELIGIBLE"

    # (c) Negative control: E09 with zero weight in E10 -> E10 stays ELIGIBLE
    ancestors_zero_wt = {
        "E05": {
            "train_time_sec": 20.0,
            "peak_ram_mb": 400.0,
            "runtime_status": "measured",
            "ram_status": "measured",
        },
        "E08": {
            "train_time_sec": 30.0,
            "peak_ram_mb": 500.0,
            "runtime_status": "measured",
            "ram_status": "measured",
        },
        "E09": {
            "train_time_sec": None,
            "observed_step_runtime_sec": 200.0,
            "peak_ram_mb": None,
            "observed_step_peak_ram_mb": 1200.0,
            "runtime_status": "partial_resumed",
            "ram_status": "partial_resumed",
        },
    }
    e10_zero_wt_meta = {
        "exp_id": "E10",
        "model_name": "oof_ensemble",
        "train_time_sec": 5.0,
        "peak_ram_mb": 350.0,
        "min_pred": 0.0,
        "all_preds_finite": True,
        "runtime_status": "measured",
        "ram_status": "measured",
        "required_oof_io_runtime_sec": 0.2,
        "required_oof_io_peak_ram_mb": 128.0,
        "required_oof_io_ram_status": "measured",
        "oof_release_zero_audit": {"compliant": True},
        "candidate_names": [
            "E05_lightgbm_tweedie",
            "E08_xgboost",
            "E09_lightgbm_tuned",
        ],
        "lofo_weights_per_fold": [
            [0.5, 0.5, 0.0],
            [0.4, 0.6, 0.0],
        ],
        "consensus_weights": {
            "E05_lightgbm_tweedie": 0.45,
            "E08_xgboost": 0.55,
            "E09_lightgbm_tuned": 0.0,
        },
        "oof_path": "oof_e10_oof_ensemble.npy",
    }
    thresholds_ok = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    elig_zero_wt = _compute_model_eligibility(
        "E10",
        e10_zero_wt_meta,
        thresholds_ok,
        cold_start_eval={"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True},
        ancestor_metas=ancestors_zero_wt,
        shared_prep_time_sec=2.0,
        shared_prep_peak_ram_mb=200.0,
        shared_prep_ram_status="measured",
    )
    rb_zero_wt = compute_experiment_runtime_breakdown(
        "E10", e10_zero_wt_meta, ancestors_zero_wt, shared_prep_time_sec=2.0
    )
    assert "E09" not in rb_zero_wt["participating_cv_ancestors"]
    assert elig_zero_wt["statuses"]["runtime"] == CheckStatus.PASS.value
    assert elig_zero_wt["statuses"]["ram"] == CheckStatus.PASS.value
    assert elig_zero_wt["model_eligibility"] == "ELIGIBLE"


def test_eligibility_precedence_boundaries_zero_runtime_and_chal_m3() -> None:
    """Verify eligibility precedence, standalone else: branch, stale rb eff_step, 0.0, NaN."""
    thresholds = {"max_train_time_sec": 2700.0, "max_ram_mb": 24576.0, "min_pred": 0.0}
    cs_pass = {"cold_start_status": CheckStatus.PASS.value, "cold_start_ok": True}
    cs_fail = {"cold_start_status": CheckStatus.FAIL.value, "cold_start_ok": False}

    base_meta: dict[str, Any] = {
        "exp_id": "E09",
        "model_name": "lightgbm_tuned",
        "train_time_sec": None,
        "observed_step_runtime_sec": 45.0,
        "peak_ram_mb": None,
        "observed_step_peak_ram_mb": 800.0,
        "min_pred": 0.0,
        "all_preds_finite": True,
        "runtime_status": "partial_resumed",
        "ram_status": "partial_resumed",
        "oof_release_zero_audit": {"compliant": True},
        "save_models": True,
        "model_files": ["e09_lgbm_fold_0.txt", "e09_lgbm_fold_1.txt"],
        "oof_path": "oof_e09.npy",
    }

    # 1. partial_resumed + cold_start=FAIL -> INELIGIBLE
    elig_cs_fail = _compute_model_eligibility(
        "E09", base_meta, thresholds, cold_start_eval=cs_fail
    )
    assert elig_cs_fail["statuses"]["cold_start"] == CheckStatus.FAIL.value
    assert elig_cs_fail["model_eligibility"] == "INELIGIBLE"

    # 2. Standalone else: branch (no runtime_breakdown / ram_breakdown)
    elig_rt_over = _compute_model_eligibility(
        "E09",
        {**base_meta, "observed_step_runtime_sec": 3000.0},
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert elig_rt_over["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert elig_rt_over["model_eligibility"] == "INELIGIBLE"

    for bad_rt in (float("nan"), -1.0, True):
        elig_rt_bad = _compute_model_eligibility(
            "E09",
            {**base_meta, "observed_step_runtime_sec": bad_rt},
            thresholds,
            cold_start_eval=cs_pass,
        )
        assert elig_rt_bad["statuses"]["runtime"] == CheckStatus.INVALID.value
        assert elig_rt_bad["model_eligibility"] == "INELIGIBLE"

    elig_ram_over = _compute_model_eligibility(
        "E09",
        {**base_meta, "observed_step_peak_ram_mb": 26000.0},
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert elig_ram_over["statuses"]["ram"] == CheckStatus.FAIL.value
    assert elig_ram_over["model_eligibility"] == "INELIGIBLE"

    for bad_ram in (0.0, float("nan")):
        elig_ram_bad = _compute_model_eligibility(
            "E09",
            {**base_meta, "observed_step_peak_ram_mb": bad_ram},
            thresholds,
            cold_start_eval=cs_pass,
        )
        assert elig_ram_bad["statuses"]["ram"] == CheckStatus.INVALID.value
        assert elig_ram_bad["model_eligibility"] == "INELIGIBLE"

    # 3. stale_or_incomplete=True rb: observed_step_runtime_sec=2690 + shared_prep=20 = 2710 > 2700
    stale_rb_meta = {
        **base_meta,
        "observed_step_runtime_sec": 2690.0,
        "runtime_breakdown": {
            "measured_step_wall_clock_sec": None,
            "observed_step_wall_clock_sec": 2690.0,
            "shared_prep_time_sec": 20.0,
            "cv_reproduction_runtime_sec": None,
            "observed_cv_runtime_sec": None,
            "runtime_status": "not_measured",
            "participating_cv_ancestors": [],
        },
        "ram_breakdown": {
            "step_peak_ram_mb": None,
            "observed_step_peak_ram_mb": 800.0,
            "shared_prep_peak_ram_mb": 200.0,
            "cv_reproduction_peak_ram_mb": None,
            "observed_cv_peak_ram_mb": 800.0,
            "ram_status": "not_measured",
            "participating_cv_ancestors": [],
        },
    }
    elig_stale_over = _compute_model_eligibility(
        "E09", stale_rb_meta, thresholds, cold_start_eval=cs_pass
    )
    assert elig_stale_over["statuses"]["runtime"] == CheckStatus.FAIL.value
    assert elig_stale_over["model_eligibility"] == "INELIGIBLE"

    # 4. observed_step_runtime_sec = NaN even when runtime_status == "measured" (CHAL-S2) -> INVALID
    measured_base = {
        **base_meta,
        "train_time_sec": 10.0,
        "peak_ram_mb": 500.0,
        "runtime_status": "measured",
        "ram_status": "measured",
        "runtime_breakdown": {
            "measured_step_wall_clock_sec": 10.0,
            "shared_prep_time_sec": 2.0,
            "cv_reproduction_runtime_sec": 12.0,
            "observed_cv_runtime_sec": 12.0,
            "runtime_status": "measured",
            "participating_cv_ancestors": [],
        },
        "ram_breakdown": {
            "step_peak_ram_mb": 500.0,
            "shared_prep_peak_ram_mb": 200.0,
            "cv_reproduction_peak_ram_mb": 500.0,
            "observed_cv_peak_ram_mb": 500.0,
            "ram_status": "measured",
            "participating_cv_ancestors": [],
        },
    }
    elig_nan_obs = _compute_model_eligibility(
        "E09",
        {**measured_base, "observed_step_runtime_sec": float("nan")},
        thresholds,
        cold_start_eval=cs_pass,
    )
    assert elig_nan_obs["statuses"]["runtime"] == CheckStatus.INVALID.value
    assert elig_nan_obs["model_eligibility"] == "INELIGIBLE"

    # 5. train_time_sec = 0.0 with runtime_status == "measured" -> PASS -> ELIGIBLE
    zero_rt_meta = {
        **measured_base,
        "train_time_sec": 0.0,
        "observed_step_runtime_sec": 0.0,
        "runtime_breakdown": {
            "measured_step_wall_clock_sec": 0.0,
            "observed_step_wall_clock_sec": 0.0,
            "shared_prep_time_sec": 1.0,
            "cv_reproduction_runtime_sec": 1.0,
            "observed_cv_runtime_sec": 1.0,
            "runtime_status": "measured",
            "participating_cv_ancestors": [],
        },
    }
    elig_zero_rt = _compute_model_eligibility(
        "E09", zero_rt_meta, thresholds, cold_start_eval=cs_pass
    )
    assert elig_zero_rt["statuses"]["runtime"] == CheckStatus.PASS.value
    assert elig_zero_rt["model_eligibility"] == "ELIGIBLE"


def test_controlled_model_selection_excludes_provisional_e09(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Controlled suite with ELIGIBLE E08 & PROVISIONAL E09 excludes E09 and selects E08."""
    env = _build_e09_e10_stage4_env(tmp_path / "ws_select", n_trials=4)
    paths: M5Paths = env["paths"]
    cfg = env["cfg"]

    # Make E08's cached OOF match ground truth cleanly so E08 genuinely achieves the
    # lowest WRMSSE (< E07) while remaining ELIGIBLE, and E09 is PROVISIONAL_UNMEASURED.
    e08_oof_p = paths.models_dir / "oof_e08_xgboost.npy"
    e08_oof = np.stack(
        [
            np.where(
                np.isfinite(env["price_mat"][:, sp["val_idx"]])
                & (env["price_mat"][:, sp["val_idx"]] > 0.0),
                env["sales_mat"][:, sp["val_idx"]],
                0.0,
            )
            for sp in env["fold_splits"]
        ],
        axis=0,
    ).astype(np.float32)
    np.save(e08_oof_p, e08_oof)
    e08_mp = paths.models_dir / "e08_xgboost_meta.json"
    e08_d = json.loads(e08_mp.read_text(encoding="utf-8"))
    e08_d["oof_sha256"] = compute_file_sha256(e08_oof_p)
    e08_d["fold_wrmsse"] = [0.0] * len(env["fold_splits"])
    e08_d["val_wrmsse_mean"] = 0.0
    e08_d["val_wrmsse_std"] = 0.0
    e08_mp.write_text(json.dumps(e08_d, indent=2), encoding="utf-8")

    # Interrupt E09 mid-study on Fold 0; resuming alongside ELIGIBLE E08 yields
    # PROVISIONAL_UNMEASURED for E09 and selects E08 as best_eligible_exp_id.
    _interrupt_e09_suite_on_fold(
        cfg, paths, monkeypatch, target_fold_sub="fold_0", completed_trials_limit=2
    )
    out = run_stage4_suite(config=cfg, paths=paths, experiments=["E08", "E09"], force=False)
    assert out["eligibility_summary"]["E08"]["model_eligibility"] == "ELIGIBLE"
    assert out["eligibility_summary"]["E09"]["model_eligibility"] == "PROVISIONAL_UNMEASURED"
    assert (
        out["eligibility_summary"]["E08"]["val_wrmsse_mean"]
        < out["eligibility_summary"]["E07"]["val_wrmsse_mean"]
    )
    assert "E08" in out["eligible_exp_ids"]
    assert "E09" not in out["eligible_exp_ids"]
    assert out["best_eligible_exp_id"] == "E08"


# ---------------------------------------------------------------------------
# Group B — STA-R1-02 / C1: 15 CSV Corruption Scenarios & Safe Mutation Rules
# ---------------------------------------------------------------------------


def test_log_experiment_append_replace_and_refuses_corrupt_overwrite(
    tmp_path: Path,
) -> None:
    """log_experiment appends/replaces on clean CSVs and refuses corrupt overwrite."""
    rec_e00 = _make_record(
        "E00",
        model_name="seasonal_naive",
        val_wrmsse_mean=1.0,
        decision="baseline",
        reference_exp_id=None,
        reference_wrmsse=None,
        delta_wrmsse=None,
    )
    rec_e01 = _make_record("E01", val_wrmsse_mean=0.90, decision="baseline")
    rec_e02 = _make_record("E02", val_wrmsse_mean=0.84, decision="keep")
    rec_e02_v2 = _make_record("E02", val_wrmsse_mean=0.81, decision="keep", notes="updated")

    # 1. replace_existing=False on missing / empty / ok CSV
    csv_append = tmp_path / "append_experiments.csv"
    log_experiment(rec_e00, csv_append, replace_existing=False)
    assert _csv_row_matches_record(csv_append, rec_e00)

    csv_empty = tmp_path / "empty_experiments.csv"
    csv_empty.write_bytes(b"")
    log_experiment(rec_e01, csv_empty, replace_existing=False)
    assert _csv_row_matches_record(csv_empty, rec_e01)

    log_experiment(rec_e01, csv_append, replace_existing=False)
    log_experiment(rec_e02, csv_append, replace_existing=False)
    rows = _read_raw_csv_rows(csv_append)
    assert [r[0] for r in rows[1:]] == ["E00", "E01", "E02"]

    # 2. replace_existing=True updates in place & preserves order on ok CSV
    log_experiment(rec_e02_v2, csv_append, replace_existing=True)
    rows_after = _read_raw_csv_rows(csv_append)
    assert [r[0] for r in rows_after[1:]] == ["E00", "E01", "E02"]
    assert _csv_row_matches_record(csv_append, rec_e02_v2)

    # 3. Both replace_existing=False and replace_existing=True refuse corrupt CSV
    for replace_flag in (False, True):
        corrupt_csv = tmp_path / f"corrupt_replace_{replace_flag}.csv"
        corrupt_bytes = (
            b"exp_id,hypothesis,model_name\n"
            b"E00,h,m\n"
            b"E01,h,\"unclosed_quote\n"
        )
        corrupt_csv.write_bytes(corrupt_bytes)
        sha_before = compute_file_sha256(corrupt_csv)
        with pytest.raises(CsvCorruptionError) as exc_info:
            log_experiment(rec_e02_v2, corrupt_csv, replace_existing=replace_flag)
        assert isinstance(exc_info.value, ValueError)
        assert compute_file_sha256(corrupt_csv) == sha_before


@pytest.mark.parametrize(
    "scenario",
    [
        "missing",
        "empty_0b_and_whitespace",
        "header_only",
        "missing_required_cols",
        "unexpected_cols",
        "duplicated_headers",
        "duplicated_exp_ids",
        "empty_or_invalid_exp_ids",
        "parseable_garbage_rows",
        "truncated_or_unclosed_quote",
        "invalid_encoding_and_binary",
        "stale_valid_records",
        "partial_suite",
        "unavailable_or_invalid_metadata",
        "interrupted_write_and_permission_error",
    ],
)
def test_experiments_csv_recovery_all_15_c1_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Cover all 15 C1 CSV scenarios cleanly without refits or destructive data loss."""
    rec_e00 = _make_record(
        "E00",
        model_name="seasonal_naive",
        val_wrmsse_mean=1.00,
        decision="baseline",
        notes="Tier-1 Non-ML Proxy (s=7); ref s=28; folds=[1.0]",
        reference_exp_id=None,
        reference_wrmsse=None,
        delta_wrmsse=None,
    )
    rec_e01 = _make_record("E01", val_wrmsse_mean=0.90, decision="baseline")
    rec_e05 = _make_record("E05", val_wrmsse_mean=0.82, decision="keep")
    rec_e06b = _make_record(
        "E06b",
        model_name="lightgbm_poisson",
        val_wrmsse_mean=0.86,
        decision="discard",
        notes="p=N/A",
        reference_exp_id="E05",
        reference_wrmsse=0.82,
        delta_wrmsse=-0.05,
    )
    rec_e08 = _make_record("E08", model_name="xgboost", val_wrmsse_mean=0.80, decision="keep")
    rec_e09_partial = _make_record(
        "E09",
        model_name="lightgbm_tuned",
        val_wrmsse_mean=0.79,
        train_time_sec=None,
        peak_ram_mb=None,
        decision="keep",
    )
    rec_e11_dir = _make_record(
        "E11-DIR",
        model_name="xgboost_monotone",
        val_wrmsse_mean=0.78,
        decision="keep",
    )
    header_line = ",".join(EXPERIMENT_RECORD_COLUMNS)

    def _assert_clean_csv(
        csv_p: Path, expected_records: list[ExperimentRecord]
    ) -> list[list[str]]:
        rows = _read_raw_csv_rows(csv_p)
        assert tuple(rows[0]) == EXPERIMENT_RECORD_COLUMNS
        assert len(rows) == 1 + len(expected_records)
        for rec in expected_records:
            assert _csv_row_matches_record(csv_p, rec)
        return rows

    if scenario == "missing":
        csv_p = tmp_path / "missing.csv"
        assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True) is True
        _assert_clean_csv(csv_p, [rec_e00, rec_e01])

    elif scenario == "empty_0b_and_whitespace":
        for tag, payload in [("0b", b""), ("ws", b"\n   \r\n\t \n")]:
            csv_p = tmp_path / f"empty_{tag}.csv"
            csv_p.write_bytes(payload)
            assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True) is True
            _assert_clean_csv(csv_p, [rec_e00, rec_e01])

    elif scenario == "header_only":
        csv_good_hdr = tmp_path / "good_hdr_only.csv"
        csv_good_hdr.write_text(header_line + "\n", encoding="utf-8")
        assert (
            _reconcile_experiments_csv(csv_good_hdr, [rec_e00, rec_e01], full_suite=True) is True
        )
        _assert_clean_csv(csv_good_hdr, [rec_e00, rec_e01])

        wrong_cols = list(reversed(EXPERIMENT_RECORD_COLUMNS))
        csv_bad_hdr = tmp_path / "bad_hdr_only.csv"
        csv_bad_hdr.write_text(",".join(wrong_cols) + "\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert (
                _reconcile_experiments_csv(csv_bad_hdr, [rec_e00, rec_e01], full_suite=True)
                is True
            )
        _assert_clean_csv(csv_bad_hdr, [rec_e00, rec_e01])

    elif scenario == "missing_required_cols":
        for drop_col in ("exp_id", "delta_wrmsse"):
            cols = [c for c in EXPERIMENT_RECORD_COLUMNS if c != drop_col]
            csv_p = tmp_path / f"missing_{drop_col}.csv"
            csv_p.write_text(",".join(cols) + "\n" + ",".join(["1"] * len(cols)) + "\n")
            with pytest.warns(UserWarning):
                assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True)
            _assert_clean_csv(csv_p, [rec_e00, rec_e01])

    elif scenario == "unexpected_cols":
        csv_bad = tmp_path / "bad_cols.csv"
        csv_bad.write_text("bad_col1,bad_col2\nfoo,bar\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_bad, [rec_e00, rec_e01], full_suite=True)
        _assert_clean_csv(csv_bad, [rec_e00, rec_e01])

        csv_unnamed = tmp_path / "unnamed_col.csv"
        csv_unnamed.write_text(f"Unnamed: 0,{header_line}\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_unnamed, [rec_e00, rec_e01], full_suite=True)
        _assert_clean_csv(csv_unnamed, [rec_e00, rec_e01])

    elif scenario == "duplicated_headers":
        dup_hdr = "exp_id,exp_id," + ",".join(EXPERIMENT_RECORD_COLUMNS[2:])
        csv_p = tmp_path / "dup_hdr.csv"
        csv_p.write_text(dup_hdr + "\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True)
        _assert_clean_csv(csv_p, [rec_e00, rec_e01])

    elif scenario == "duplicated_exp_ids":
        csv_p = tmp_path / "dup_ids.csv"
        pd.DataFrame(
            [
                {**rec_e05.__dict__, "val_wrmsse_mean": 0.99},
                rec_e05.__dict__,
            ],
            columns=list(EXPERIMENT_RECORD_COLUMNS),
        ).to_csv(csv_p, index=False)
        assert _csv_row_matches_record(csv_p, rec_e05) is False
        assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e05], full_suite=True) is True
        _assert_clean_csv(csv_p, [rec_e00, rec_e05])

    elif scenario == "empty_or_invalid_exp_ids":
        with pytest.raises(CsvCorruptionError):
            _validate_exp_id(" E05 ")
        csv_p = tmp_path / "bad_ids.csv"
        bad_rows = [
            header_line,
            ",h,m,0.8,0.01,10,100,keep,ok,,,",
            "  ,h,m,0.8,0.01,10,100,keep,ok,,,",
            "nan,h,m,0.8,0.01,10,100,keep,ok,,,",
            "None,h,m,0.8,0.01,10,100,keep,ok,,,",
            "null,h,m,0.8,0.01,10,100,keep,ok,,,",
            " E05 ,h,m,0.8,0.01,10,100,keep,ok,,,",
            "E05\tbad,h,m,0.8,0.01,10,100,keep,ok,,,",
            "E11-DIR,hyp,xgboost_monotone,0.78,0.02,12.5,512.0,keep,ok,E01,0.9,-0.05",
        ]
        csv_p.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e11_dir], full_suite=True)
        _assert_clean_csv(csv_p, [rec_e00, rec_e11_dir])

    elif scenario == "parseable_garbage_rows":
        csv_p = tmp_path / "garbage_rows.csv"
        rows_txt = [
            header_line,
            "E02,only,three,cols",
            "E02,h,m,abc,0.01,10,100,keep,ok,,,",
            "E02,h,m,NaN,0.01,10,100,keep,ok,,,",
            "E02,h,m,-0.1,0.01,10,100,keep,ok,,,",
            "E02,h,m,0.8,0.01,10,0,keep,ok,,,",
            "E02,h,m,0.8,0.01,10,100,bogus,ok,,,",
            "E06b,hyp,lightgbm_poisson,0.86,0.02,12.5,512.0,discard,p=N/A,E05,0.82,-0.05",
        ]
        csv_p.write_text("\n".join(rows_txt) + "\n", encoding="utf-8")
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e06b], full_suite=True)
        raw_rows = _assert_clean_csv(csv_p, [rec_e00, rec_e06b])
        e06b_row = next(r for r in raw_rows[1:] if r[0] == "E06b")
        assert e06b_row[8] == "p=N/A"
        assert float(e06b_row[11]) == pytest.approx(-0.05, abs=1e-9)

    elif scenario == "truncated_or_unclosed_quote":
        for tag, body in [
            ("mid_col", f'{header_line}\nE02,"unclosed,m,0.8,0.01,10,100,keep,ok,,,\n'),
            ("last_col", f'{header_line}\nE02,h,m,0.8,0.01,10,100,keep,ok,E01,0.9,"unclosed\n'),
        ]:
            csv_p = tmp_path / f"quote_{tag}.csv"
            csv_p.write_text(body, encoding="utf-8")
            with pytest.warns(UserWarning):
                assert _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True)
            _assert_clean_csv(csv_p, [rec_e00, rec_e01])

    elif scenario == "invalid_encoding_and_binary":
        env = _build_full_valid_stage4_cache(tmp_path / "ws_bin")
        paths: M5Paths = env["paths"]
        # Seed all full-suite experiments (including E11 & E11-DIR) on disk first so
        # recovery runs with 0 refits under _forbid when experiments=None.
        run_stage4_suite(config=env["cfg"], paths=paths, experiments=None, force=False)

        e05_oof = paths.models_dir / "oof_e05_lightgbm_tweedie.npy"
        e05_model = paths.models_dir / "e05_lightgbm_tweedie_fold_0.txt"
        oof_sha = compute_file_sha256(e05_oof)
        model_sha = compute_file_sha256(e05_model)

        csv_p = paths.reports_dir / "experiments.csv"
        csv_p.write_bytes(b'\xff\xfe\x00corrupt_unparseable_csv\n"unclosed')

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Refit must not occur during binary CSV recovery")

        with monkeypatch.context() as mp:
            for fn_name in (
                "run_lgbm_experiment",
                "run_xgboost_experiment",
                "run_optuna_lgbm_experiment",
                "run_catboost_experiment",
                "run_e10_oof_blend_and_reconciliation",
                "run_e12_l9_reconciliation",
                "run_e13_mlp_l9_reconciliation",
            ):
                mp.setattr(train_mod, fn_name, _forbid)
            with pytest.warns(UserWarning):
                run_stage4_suite(config=env["cfg"], paths=paths, experiments=None, force=False)

        raw_bytes = csv_p.read_bytes()
        assert b"\x00" not in raw_bytes
        raw_bytes.decode("utf-8", errors="strict")
        rows = _read_raw_csv_rows(csv_p)
        assert tuple(rows[0]) == EXPERIMENT_RECORD_COLUMNS
        assert compute_file_sha256(e05_oof) == oof_sha
        assert compute_file_sha256(e05_model) == model_sha

        # Also verify mid-row NUL byte in valid UTF-8 CSV is caught and healed
        csv_nul = tmp_path / "nul_mid.csv"
        nul_line = header_line + "\nE02,h\x00bad,m,0.8,0.01,10,100,keep,ok,,,\n"
        csv_nul.write_bytes(nul_line.encode("utf-8"))
        with pytest.warns(UserWarning):
            assert _reconcile_experiments_csv(csv_nul, [rec_e00, rec_e01], full_suite=True)
        _assert_clean_csv(csv_nul, [rec_e00, rec_e01])

    elif scenario == "stale_valid_records":
        csv_p = tmp_path / "stale.csv"
        stale_e05 = _make_record("E05", val_wrmsse_mean=0.95)
        stale_e09 = _make_record(
            "E09", model_name="lightgbm_tuned", val_wrmsse_mean=0.79, train_time_sec=99.0
        )
        stale_extra = _make_record("E99", val_wrmsse_mean=0.88)
        _reconcile_experiments_csv(
            csv_p, [rec_e00, stale_e05, stale_e09, stale_extra], full_suite=True
        )
        assert (
            _reconcile_experiments_csv(
                csv_p, [rec_e00, rec_e05, rec_e09_partial], full_suite=True
            )
            is True
        )
        raw_rows = _assert_clean_csv(csv_p, [rec_e00, rec_e05, rec_e09_partial])
        e09_row = next(r for r in raw_rows[1:] if r[0] == "E09")
        assert e09_row[5] == "" and e09_row[6] == ""
        e00_row = next(r for r in raw_rows[1:] if r[0] == "E00")
        assert e00_row[9] == ""

        # Idempotence: matching CSV is a strict no-op (mtime & SHA unchanged)
        sha_before = compute_file_sha256(csv_p)
        mtime_before = csv_p.stat().st_mtime_ns
        assert (
            _reconcile_experiments_csv(
                csv_p, [rec_e00, rec_e05, rec_e09_partial], full_suite=True
            )
            is False
        )
        assert compute_file_sha256(csv_p) == sha_before
        assert csv_p.stat().st_mtime_ns == mtime_before

        # CHAL-M2: run_training() & full-suite reconcile preserve E00.notes & decision='baseline'
        env_s3 = _build_optuna_workspace(tmp_path / "ws_stage3_e00", n_trials=1, train_ends=[65])
        out_s3 = run_training(config=env_s3["cfg"], paths=env_s3["paths"])
        s3_csv = env_s3["paths"].reports_dir / "experiments.csv"
        s3_rows = _read_raw_csv_rows(s3_csv)
        s3_e00 = next(r for r in s3_rows[1:] if r[0] == "E00")
        assert s3_e00[7] == "baseline"
        assert s3_e00[8].startswith("Tier-1 Non-ML Proxy (s=7);")
        assert s3_e00[9] == ""

        e00_meta_stripped = {
            k: v for k, v in out_s3["e00"].items() if k not in {"notes", "decision"}
        }
        rebuilt_e00 = _build_e00_experiment_record(e00_meta_stripped)
        assert rebuilt_e00.decision == "baseline"
        assert rebuilt_e00.notes.startswith("Tier-1 Non-ML Proxy (s=7);")
        assert rebuilt_e00.reference_exp_id is None

    elif scenario == "partial_suite":
        csv_p = tmp_path / "partial.csv"
        _reconcile_experiments_csv(csv_p, [rec_e00, rec_e05, rec_e08], full_suite=True)
        rec_e05_new = _make_record("E05", val_wrmsse_mean=0.77, notes="recomputed")
        assert _reconcile_experiments_csv(csv_p, [rec_e05_new], full_suite=False) is True
        _assert_clean_csv(csv_p, [rec_e00, rec_e05_new, rec_e08])

        # Refuses overwrite of corrupt unknown-scope CSV on partial suite
        corrupt_p = tmp_path / "partial_corrupt.csv"
        corrupt_p.write_bytes(b'exp_id,hypothesis\nE00,"unclosed\n')
        sha_corrupt = compute_file_sha256(corrupt_p)
        with pytest.raises(CsvCorruptionError):
            _reconcile_experiments_csv(corrupt_p, [rec_e05_new], full_suite=False)
        assert compute_file_sha256(corrupt_p) == sha_corrupt

        # Interrupted partial suite keeps original CSV bytes intact
        env_part = _build_full_valid_stage4_cache(tmp_path / "ws_partial_abort")
        part_csv = env_part["paths"].reports_dir / "experiments.csv"
        part_csv.write_bytes(b"bad_col1,bad_col2\nfoo,bar\n")
        part_sha = compute_file_sha256(part_csv)
        with pytest.raises(CsvCorruptionError):
            run_stage4_suite(
                config=env_part["cfg"], paths=env_part["paths"], experiments=["E05"], force=False
            )
        assert compute_file_sha256(part_csv) == part_sha

    elif scenario == "unavailable_or_invalid_metadata":
        csv_p = tmp_path / "keep_old.csv"
        _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True)
        sha_old = compute_file_sha256(csv_p)

        with pytest.raises(ValueError, match="empty"):
            _reconcile_experiments_csv(csv_p, [], full_suite=True)
        assert compute_file_sha256(csv_p) == sha_old

        env_bad = _build_full_valid_stage4_cache(tmp_path / "ws_bad_meta")
        bad_csv = env_bad["paths"].reports_dir / "experiments.csv"
        _reconcile_experiments_csv(bad_csv, [rec_e00, rec_e01], full_suite=True)
        bad_sha = compute_file_sha256(bad_csv)

        # Missing E01 meta -> FileNotFoundError & CSV preserved
        e01_mp = env_bad["paths"].models_dir / "e01_lightgbm_tweedie_meta.json"
        e01_backup = e01_mp.read_text(encoding="utf-8")
        e01_mp.unlink()
        with pytest.raises(FileNotFoundError):
            run_stage4_suite(
                config=env_bad["cfg"], paths=env_bad["paths"], experiments=None, force=False
            )
        assert compute_file_sha256(bad_csv) == bad_sha

        # Restore E01 meta and corrupt E05 oof_sha256 -> ValueError & CSV preserved
        e01_mp.write_text(e01_backup, encoding="utf-8")
        e05_mp = env_bad["paths"].models_dir / "e05_lightgbm_tweedie_meta.json"
        e05_d = json.loads(e05_mp.read_text(encoding="utf-8"))
        e05_d["oof_sha256"] = "0" * 64
        e05_mp.write_text(json.dumps(e05_d, indent=2), encoding="utf-8")
        with pytest.raises(ValueError):
            run_stage4_suite(
                config=env_bad["cfg"], paths=env_bad["paths"], experiments=["E10"], force=False
            )
        assert compute_file_sha256(bad_csv) == bad_sha

    elif scenario == "interrupted_write_and_permission_error":
        csv_p = tmp_path / "atomic_fault.csv"
        _reconcile_experiments_csv(csv_p, [rec_e00, rec_e01], full_suite=True)
        sha_orig = compute_file_sha256(csv_p)
        df_new = pd.DataFrame([rec_e00.__dict__, rec_e05.__dict__])

        # Faults during atomic write stages (to_csv, fsync, replace)
        with monkeypatch.context() as mp:
            mp.setattr(
                pd.DataFrame,
                "to_csv",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    OSError(errno.ENOSPC, "No space left on device")
                ),
            )
            with pytest.raises(OSError):
                _atomic_write_csv(csv_p, df_new)
        assert compute_file_sha256(csv_p) == sha_orig
        assert not list(tmp_path.glob("*.tmp.*"))

        with monkeypatch.context() as mp:
            mp.setattr(
                os,
                "fsync",
                lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("fsync denied")),
            )
            with pytest.raises(PermissionError):
                _atomic_write_csv(csv_p, df_new)
        assert compute_file_sha256(csv_p) == sha_orig
        assert not list(tmp_path.glob("*.tmp.*"))

        with monkeypatch.context() as mp:
            mp.setattr(
                os,
                "replace",
                lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")),
            )
            with pytest.raises(KeyboardInterrupt):
                _atomic_write_csv(csv_p, df_new)
        assert compute_file_sha256(csv_p) == sha_orig
        assert not list(tmp_path.glob("*.tmp.*"))

        # Read lock PermissionError must fail loud and preserve CSV
        orig_read_bytes = Path.read_bytes

        def _deny_read(self: Path) -> bytes:
            if self.resolve() == csv_p.resolve():
                raise PermissionError("locked for reading")
            return orig_read_bytes(self)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "read_bytes", _deny_read)
            with pytest.raises(PermissionError, match="locked for reading"):
                _reconcile_experiments_csv(csv_p, [rec_e00, rec_e05], full_suite=True)
        assert compute_file_sha256(csv_p) == sha_orig
        assert not list(tmp_path.glob("*.tmp.*"))

    else:
        raise AssertionError(f"Unhandled scenario: {scenario}")


# ---------------------------------------------------------------------------
# Group C — STA-R1-02 / STA-R1-03: E00 Full-Suite Authority & CSV Preservation
# ---------------------------------------------------------------------------

_E00_FAULT_CASES: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5")
_CSV_STATE_CASES: tuple[str, ...] = ("F1", "F2", "F3")

_R2_FIT_FN_NAMES: tuple[str, ...] = (
    "run_e00_seasonal_naive",
    "run_e01_lightgbm_baseline",
    "run_lgbm_experiment",
    "run_catboost_experiment",
    "run_xgboost_experiment",
    "run_optuna_lgbm_experiment",
    "run_e10_oof_blend_and_reconciliation",
    "run_e12_l9_reconciliation",
    "run_e13_mlp_l9_reconciliation",
)


def _snapshot_models_dir_hashes(models_dir: Path) -> dict[str, str]:
    snaps: dict[str, str] = {}
    for p in sorted(models_dir.iterdir()):
        if not p.is_file():
            continue
        if (
            p.name.endswith("_meta.json")
            or (p.name.startswith("oof_") and p.suffix == ".npy")
            or p.suffix in {".txt", ".cbm", ".ubj", ".pt"}
        ):
            snaps[p.name] = compute_file_sha256(p)
    return snaps


def _clone_r2_stage4_env(
    seed_root: Path,
    seed_cfg: dict[str, Any],
    configs_dir: Path,
    dst_root: Path,
) -> dict[str, Any]:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(seed_root, dst_root)
    dst_paths = replace(M5Paths.from_root(dst_root), configs_dir=configs_dir)
    dst_cfg = copy.deepcopy(seed_cfg)
    dst_cfg["paths"] = {
        "models_dir": str(dst_paths.models_dir),
        "reports_dir": str(dst_paths.reports_dir),
        "figures_dir": str(dst_paths.figures_dir),
    }
    return {"paths": dst_paths, "cfg": dst_cfg}


def _inject_e00_fault(models_dir: Path, fault: str) -> tuple[type[Exception], str]:
    e00_meta_p = models_dir / "e00_seasonal_naive_meta.json"
    if fault == "M1":
        e00_meta_p.unlink()
        return FileNotFoundError, "e00_meta_missing"
    if fault == "M2":
        e00_meta_p.write_text("{corrupt_json", encoding="utf-8")
        return ValueError, "e00_meta_unreadable"
    d = json.loads(e00_meta_p.read_text(encoding="utf-8"))
    if fault == "M3":
        d["fit_context_sha256"] = "0" * 64
        e00_meta_p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return ValueError, "e00_fit_context_mismatch"
    if fault == "M4":
        d["oof_sha256"] = "0" * 64
        e00_meta_p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return ValueError, "e00_oof_sha_mismatch"
    if fault == "M5":
        d.pop("fallback_oof_sha256", None)
        e00_meta_p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        return ValueError, "e00_fallback_oof_path_or_sha_invalid"
    raise ValueError(f"Unknown E00 fault code: {fault}")


def _inject_csv_state(csv_p: Path, state: str) -> bytes:
    if state == "F1":
        assert csv_p.is_file()
    elif state == "F2":
        csv_p.write_bytes(b"bad_col1,bad_col2\nfoo,bar\n")
    elif state == "F3":
        csv_p.write_bytes(b'\xff\xfe\x00corrupt_unparseable_csv\n"unclosed')
    else:
        raise ValueError(f"Unknown CSV state code: {state}")
    return csv_p.read_bytes()


def _install_csv_io_spies(
    monkeypatch: pytest.MonkeyPatch,
    csv_p: Path,
) -> dict[str, int]:
    csv_norm = os.path.normcase(str(csv_p.resolve(strict=False)))
    counts: dict[str, int] = {
        "reconcile_csv": 0,
        "atomic_write_csv": 0,
        "os_replace_csv": 0,
        "os_remove_csv": 0,
        "os_unlink_csv": 0,
        "path_unlink_csv": 0,
        "refits": 0,
    }

    def _targets_csv(raw: Any) -> bool:
        try:
            p_res = Path(os.fspath(raw)).resolve(strict=False)
        except Exception:
            return False
        p_norm = os.path.normcase(str(p_res))
        return p_norm == csv_norm or (
            p_res.parent == csv_p.parent and p_res.name.startswith(f"{csv_p.name}.tmp.")
        )

    orig_reconcile = train_mod._reconcile_experiments_csv
    orig_atomic_csv = train_mod._atomic_write_csv
    orig_os_replace = os.replace
    orig_os_remove = os.remove
    orig_os_unlink = os.unlink
    orig_path_unlink = Path.unlink

    def _spy_reconcile(csv_path: Path, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(str(Path(csv_path).resolve(strict=False))) == csv_norm:
            counts["reconcile_csv"] += 1
        return orig_reconcile(csv_path, *args, **kwargs)

    def _spy_atomic_csv(path: Path, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(str(Path(path).resolve(strict=False))) == csv_norm:
            counts["atomic_write_csv"] += 1
        return orig_atomic_csv(path, *args, **kwargs)

    def _spy_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if _targets_csv(src) or _targets_csv(dst):
            counts["os_replace_csv"] += 1
        return orig_os_replace(src, dst, *args, **kwargs)

    def _spy_remove(path: Any, *args: Any, **kwargs: Any) -> Any:
        if _targets_csv(path):
            counts["os_remove_csv"] += 1
        return orig_os_remove(path, *args, **kwargs)

    def _spy_unlink(path: Any, *args: Any, **kwargs: Any) -> Any:
        if _targets_csv(path):
            counts["os_unlink_csv"] += 1
        return orig_os_unlink(path, *args, **kwargs)

    def _spy_path_unlink(self: Path, *args: Any, **kwargs: Any) -> Any:
        if _targets_csv(self):
            counts["path_unlink_csv"] += 1
        return orig_path_unlink(self, *args, **kwargs)

    monkeypatch.setattr(train_mod, "_reconcile_experiments_csv", _spy_reconcile)
    monkeypatch.setattr(train_mod, "_atomic_write_csv", _spy_atomic_csv)
    monkeypatch.setattr(os, "replace", _spy_replace)
    monkeypatch.setattr(os, "remove", _spy_remove)
    monkeypatch.setattr(os, "unlink", _spy_unlink)
    monkeypatch.setattr(Path, "unlink", _spy_path_unlink)

    for fn_name in _R2_FIT_FN_NAMES:
        orig_fn = getattr(train_mod, fn_name, None)
        if orig_fn is None:
            continue

        def _make_fit_spy(real_fn: Any) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                counts["refits"] += 1
                return real_fn(*args, **kwargs)

            return _wrapped

        monkeypatch.setattr(train_mod, fn_name, _make_fit_spy(orig_fn))

    return counts


@pytest.fixture(scope="module")
def _e00_r2_seed_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    seed_dir = tmp_path_factory.mktemp("r2_e00_full_seed")
    env = _build_full_valid_stage4_cache(seed_dir)
    env["cfg"]["stage4"]["e06_variants"] = [
        {
            "exp_id": "E06a",
            "objective": "tweedie",
            "tweedie_variance_power": 1.2,
            "label": "Tweedie p=1.2",
        },
        {
            "exp_id": "E06b",
            "objective": "poisson",
            "tweedie_variance_power": None,
            "label": "Poisson",
        },
    ]
    run_stage4_suite(config=env["cfg"], paths=env["paths"], experiments=None, force=False)
    assert (env["paths"].models_dir / "e00_seasonal_naive_meta.json").is_file()
    csv_p = env["paths"].reports_dir / "experiments.csv"
    assert csv_p.is_file()
    assert len(_read_raw_csv_rows(csv_p)) == 17
    return {
        "root": env["paths"].root,
        "cfg": copy.deepcopy(env["cfg"]),
        "configs_dir": env["paths"].configs_dir,
    }


@pytest.mark.parametrize("e00_fault", _E00_FAULT_CASES)
@pytest.mark.parametrize("csv_state", _CSV_STATE_CASES)
def test_full_suite_e00_fault_matrix_preserves_csv_and_artifacts(
    e00_fault: str,
    csv_state: str,
    _e00_r2_seed_env: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5x3 (M1..M5 x F1..F3) full-suite E00 faults fail naming E00 and preserve every byte."""
    ws = _clone_r2_stage4_env(
        _e00_r2_seed_env["root"],
        _e00_r2_seed_env["cfg"],
        _e00_r2_seed_env["configs_dir"],
        tmp_path / f"ws_{e00_fault}_{csv_state}",
    )
    paths: M5Paths = ws["paths"]
    csv_p = paths.reports_dir / "experiments.csv"

    expected_exc, expected_reason = _inject_e00_fault(paths.models_dir, e00_fault)
    before_bytes = _inject_csv_state(csv_p, csv_state)
    before_sha = compute_file_sha256(csv_p)
    before_model_hashes = _snapshot_models_dir_hashes(paths.models_dir)

    with monkeypatch.context() as mp:
        counts = _install_csv_io_spies(mp, csv_p)
        with pytest.raises(expected_exc) as exc_info:
            run_stage4_suite(config=ws["cfg"], paths=paths, experiments=None, force=False)

    err_msg = str(exc_info.value)
    assert "E00" in err_msg
    assert expected_reason in err_msg or e00_fault == "M1"
    assert csv_p.is_file()
    after_bytes = csv_p.read_bytes()
    assert after_bytes == before_bytes
    assert len(after_bytes) == len(before_bytes)
    assert compute_file_sha256(csv_p) == before_sha
    assert counts["reconcile_csv"] == 0
    assert counts["atomic_write_csv"] == 0
    assert counts["os_replace_csv"] == 0
    assert counts["os_remove_csv"] == 0
    assert counts["os_unlink_csv"] == 0
    assert counts["path_unlink_csv"] == 0
    assert counts["refits"] == 0
    assert _snapshot_models_dir_hashes(paths.models_dir) == before_model_hashes
    assert not list(csv_p.parent.glob("*.tmp.*"))


@pytest.mark.parametrize("e00_fault", ("M1", "M2", "M3"))
def test_cold_start_full_suite_e00_fault_fails_before_e01_mutation_or_e02_fit(
    e00_fault: str,
    _e00_r2_seed_env: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncached E02..E13 full-suite run fails early on E00 fault without mutating E01 or fitting."""
    ws = _clone_r2_stage4_env(
        _e00_r2_seed_env["root"],
        _e00_r2_seed_env["cfg"],
        _e00_r2_seed_env["configs_dir"],
        tmp_path / f"ws_cold_{e00_fault}",
    )
    paths: M5Paths = ws["paths"]
    for p in list(paths.models_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith(("e00_", "e01_", "oof_e00_", "oof_e01_")):
            continue
        p.unlink()

    csv_p = paths.reports_dir / "experiments.csv"
    before_bytes = csv_p.read_bytes()
    before_model_hashes = _snapshot_models_dir_hashes(paths.models_dir)
    expected_exc, _ = _inject_e00_fault(paths.models_dir, e00_fault)
    if e00_fault == "M1":
        before_model_hashes.pop("e00_seasonal_naive_meta.json", None)
    else:
        before_model_hashes["e00_seasonal_naive_meta.json"] = compute_file_sha256(
            paths.models_dir / "e00_seasonal_naive_meta.json"
        )

    with monkeypatch.context() as mp:
        counts = _install_csv_io_spies(mp, csv_p)
        with pytest.raises(expected_exc) as exc_info:
            run_stage4_suite(config=ws["cfg"], paths=paths, experiments=None, force=False)

    assert "E00" in str(exc_info.value)
    assert counts["refits"] == 0
    assert counts["reconcile_csv"] == 0
    assert counts["atomic_write_csv"] == 0
    assert csv_p.read_bytes() == before_bytes
    assert _snapshot_models_dir_hashes(paths.models_dir) == before_model_hashes


def test_full_suite_valid_e00_positive_controls_and_idempotence(
    _e00_r2_seed_env: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid E00 restores missing/F2/F3 CSVs, respects exclusions/variants, and blocks outside."""
    expected_16 = {
        "E00",
        "E01",
        "E02",
        "E03",
        "E04",
        "E05",
        "E06a",
        "E06b",
        "E07",
        "E08",
        "E09",
        "E10",
        "E11",
        "E11-DIR",
        "E12",
        "E13",
    }

    # 1. Restore missing, F2 invalid-schema, F3 binary-corrupt CSV + idempotent 2nd run
    for mode in ("missing", "F2", "F3"):
        ws = _clone_r2_stage4_env(
            _e00_r2_seed_env["root"],
            _e00_r2_seed_env["cfg"],
            _e00_r2_seed_env["configs_dir"],
            tmp_path / f"ws_pos_{mode}",
        )
        paths: M5Paths = ws["paths"]
        csv_p = paths.reports_dir / "experiments.csv"
        if mode == "missing":
            csv_p.unlink()
        else:
            _inject_csv_state(csv_p, mode)

        if mode == "missing":
            run_stage4_suite(config=ws["cfg"], paths=paths, experiments=None, force=False)
        else:
            with pytest.warns(UserWarning):
                run_stage4_suite(config=ws["cfg"], paths=paths, experiments=None, force=False)

        rows = _read_raw_csv_rows(csv_p)
        assert tuple(rows[0]) == EXPERIMENT_RECORD_COLUMNS
        assert len(rows[0]) == 12
        row_ids = [r[0] for r in rows[1:]]
        assert len(row_ids) == 16
        assert len(set(row_ids)) == 16
        assert set(row_ids) == expected_16
        e00_row = next(r for r in rows[1:] if r[0] == "E00")
        assert e00_row[7] == "baseline"
        assert "Tier-1 Non-ML Proxy" in e00_row[8]
        e06b_row = next(r for r in rows[1:] if r[0] == "E06b")
        assert "p=N/A" in e06b_row[8]

        sha_after_restore = compute_file_sha256(csv_p)
        mtime_after_restore = csv_p.stat().st_mtime_ns
        with monkeypatch.context() as mp:
            counts = _install_csv_io_spies(mp, csv_p)
            run_stage4_suite(config=ws["cfg"], paths=paths, experiments=None, force=False)
        assert counts["atomic_write_csv"] == 0
        assert counts["refits"] == 0
        assert compute_file_sha256(csv_p) == sha_after_restore
        assert csv_p.stat().st_mtime_ns == mtime_after_restore

    # 2. E06 variant count (3) != E10 candidate list count (2) -> 17 rows
    ws_var = _clone_r2_stage4_env(
        _e00_r2_seed_env["root"],
        _e00_r2_seed_env["cfg"],
        _e00_r2_seed_env["configs_dir"],
        tmp_path / "ws_var_diff",
    )
    ws_var["cfg"]["stage4"]["e06_variants"] = [
        {
            "exp_id": "E06a",
            "objective": "tweedie",
            "tweedie_variance_power": 1.2,
            "label": "Tweedie p=1.2",
        },
        {
            "exp_id": "E06b",
            "objective": "poisson",
            "tweedie_variance_power": None,
            "label": "Poisson",
        },
        {
            "exp_id": "E06c",
            "objective": "tweedie",
            "tweedie_variance_power": 1.3,
            "label": "Tweedie p=1.3",
        },
    ]
    ws_var["cfg"]["stage4"].setdefault("ensemble", {})["candidate_exp_ids"] = ["E05", "E08"]
    var_csv = ws_var["paths"].reports_dir / "experiments.csv"
    var_csv.unlink()
    run_stage4_suite(config=ws_var["cfg"], paths=ws_var["paths"], experiments=None, force=False)
    var_rows = _read_raw_csv_rows(var_csv)
    var_ids = [r[0] for r in var_rows[1:]]
    assert len(var_ids) == 17
    assert set(var_ids) == (expected_16 | {"E06c"})

    # 3. Valid log_to_csv=False exclusion on E03 -> 15 rows restored cleanly from F2
    ws_excl = _clone_r2_stage4_env(
        _e00_r2_seed_env["root"],
        _e00_r2_seed_env["cfg"],
        _e00_r2_seed_env["configs_dir"],
        tmp_path / "ws_excl",
    )
    e03_mp = ws_excl["paths"].models_dir / "e03_lightgbm_tweedie_meta.json"
    e03_d = json.loads(e03_mp.read_text(encoding="utf-8"))
    e03_d["log_to_csv"] = False
    e03_mp.write_text(json.dumps(e03_d, indent=2), encoding="utf-8")
    excl_csv = ws_excl["paths"].reports_dir / "experiments.csv"
    _inject_csv_state(excl_csv, "F2")
    with pytest.warns(UserWarning):
        run_stage4_suite(
            config=ws_excl["cfg"], paths=ws_excl["paths"], experiments=None, force=False
        )
    excl_ids = [r[0] for r in _read_raw_csv_rows(excl_csv)[1:]]
    assert len(excl_ids) == 15
    assert set(excl_ids) == (expected_16 - {"E03"})

    # 4. meta_path outside models_dir blocks full-CSV replacement on corrupt CSV
    ws_out = _clone_r2_stage4_env(
        _e00_r2_seed_env["root"],
        _e00_r2_seed_env["cfg"],
        _e00_r2_seed_env["configs_dir"],
        tmp_path / "ws_meta_outside",
    )
    out_paths: M5Paths = ws_out["paths"]
    for p in list(out_paths.models_dir.glob("e03_*")) + list(
        out_paths.models_dir.glob("oof_e03_*")
    ):
        p.unlink()
    outside_meta_p = tmp_path / "outside_models_dir" / "e03_lightgbm_tweedie_meta.json"
    outside_meta_p.parent.mkdir(parents=True, exist_ok=True)
    orig_lgb_fn = train_mod.run_lgbm_experiment

    def _redirect_e03_outside(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_lgb_fn(*args, **kwargs)
        if str(kwargs.get("exp_id") or (args[0] if args else "")) == "E03":
            res_copy = dict(res)
            res_copy["meta_path"] = str(outside_meta_p)
            res_copy["log_to_csv"] = False
            return res_copy
        return res

    out_csv = out_paths.reports_dir / "experiments.csv"
    before_out_bytes = _inject_csv_state(out_csv, "F2")
    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "run_lgbm_experiment", _redirect_e03_outside)
        with pytest.raises(CsvCorruptionError) as exc_out:
            run_stage4_suite(config=ws_out["cfg"], paths=out_paths, experiments=None, force=False)
    assert "E03" in str(exc_out.value)
    assert out_csv.read_bytes() == before_out_bytes


def test_partial_suite_preserves_contract_when_e00_missing_or_invalid(
    _e00_r2_seed_env: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Partial-suite (E02 / E08) continues on missing/invalid E00 and protects corrupt CSV."""
    for fault, exp_sel, expected_cs in (
        ("M1", ["E08"], CheckStatus.NOT_MEASURED.value),
        ("M3", ["E08"], CheckStatus.INVALID.value),
    ):
        ws = _clone_r2_stage4_env(
            _e00_r2_seed_env["root"],
            _e00_r2_seed_env["cfg"],
            _e00_r2_seed_env["configs_dir"],
            tmp_path / f"ws_part_{fault}",
        )
        paths: M5Paths = ws["paths"]
        csv_p = paths.reports_dir / "experiments.csv"
        rows = _read_raw_csv_rows(csv_p)
        custom_row = [
            "E99_CUSTOM",
            "custom_hyp",
            "custom_model",
            "1.5",
            "0.05",
            "3.0",
            "200.0",
            "discard",
            "preserved_unrelated",
            "E01",
            "1.1",
            "0.4",
        ]
        with csv_p.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows(rows + [custom_row])

        _inject_e00_fault(paths.models_dir, fault)
        out = run_stage4_suite(
            config=ws["cfg"], paths=paths, experiments=exp_sel, force=False
        )
        assert out["eligibility_summary"][exp_sel[0]]["statuses"]["cold_start"] == expected_cs
        e01_meta = json.loads(
            (paths.models_dir / "e01_lightgbm_tweedie_meta.json").read_text(encoding="utf-8")
        )
        assert e01_meta["reference_exp_id"] is None
        assert e01_meta["decision"] == "baseline"
        ids_after = [r[0] for r in _read_raw_csv_rows(csv_p)[1:]]
        assert "E99_CUSTOM" in ids_after

        # Corrupt CSV under partial-suite must fail byte-for-byte with CsvCorruptionError
        before_bad = _inject_csv_state(csv_p, "F2")
        with pytest.raises(CsvCorruptionError):
            run_stage4_suite(
                config=ws["cfg"], paths=paths, experiments=["E02"], force=False
            )
        assert csv_p.read_bytes() == before_bad


def test_reconcile_experiments_csv_expected_exp_ids_contract(tmp_path: Path) -> None:
    """_reconcile_experiments_csv enforces E00 + exact expected_exp_ids without fallback."""
    rec_e00 = _make_record(
        "E00",
        model_name="seasonal_naive",
        val_wrmsse_mean=1.0,
        decision="baseline",
        reference_exp_id=None,
        reference_wrmsse=None,
        delta_wrmsse=None,
    )
    rec_e01 = _make_record("E01", val_wrmsse_mean=0.90, decision="baseline")
    rec_e02 = _make_record("E02", val_wrmsse_mean=0.85, decision="keep")
    rec_e03 = _make_record("E03", val_wrmsse_mean=0.84, decision="keep")

    csv_multi = tmp_path / "multi.csv"
    _reconcile_experiments_csv(csv_multi, [rec_e00, rec_e01, rec_e02], full_suite=True)
    sha_multi = compute_file_sha256(csv_multi)
    with pytest.raises(ValueError, match="E00"):
        _reconcile_experiments_csv(csv_multi, [rec_e01, rec_e02], full_suite=True)
    assert compute_file_sha256(csv_multi) == sha_multi

    csv_corrupt = tmp_path / "corrupt.csv"
    csv_corrupt.write_bytes(b"bad_col1,bad_col2\nfoo,bar\n")
    sha_corrupt = compute_file_sha256(csv_corrupt)
    with pytest.raises(CsvCorruptionError):
        _reconcile_experiments_csv(csv_corrupt, [rec_e01, rec_e02], full_suite=True)
    assert compute_file_sha256(csv_corrupt) == sha_corrupt

    with pytest.raises(ValueError, match="E02"):
        _reconcile_experiments_csv(
            csv_multi,
            [rec_e00, rec_e01],
            full_suite=True,
            expected_exp_ids=["E00", "E01", "E02"],
        )
    assert compute_file_sha256(csv_multi) == sha_multi

    with pytest.raises(ValueError, match="E03"):
        _reconcile_experiments_csv(
            csv_multi,
            [rec_e00, rec_e01, rec_e02, rec_e03],
            full_suite=True,
            expected_exp_ids=["E00", "E01", "E02"],
        )
    assert compute_file_sha256(csv_multi) == sha_multi

"""Giai đoạn C — Tối ưu Peak RAM và chuỗi thí nghiệm 1-biến sửa điểm yếu mô hình `E08`.

Mọi thí nghiệm chạy trên 5-fold CV cố định (`data/processed/folds.csv`, `d_1..d_1913`),
`seed = 42`, mọi đặc trưng lịch sử bán đều `lag >= 28`, tuyệt đối không mở tập Test
(`d_1914..d_1941`) và giữ nguyên các dòng `E00..E10` trong `reports/experiments.csv`.

Chuỗi thí nghiệm 1-biến (so với mốc `E08`, `WRMSSE = 0.6683`):
- `E11` (C.1): Thêm 3 tỷ số xu hướng nhân quả (`trend_ratio_{7,14,28}_56`, `lag >= 28`).
- `E12` (C.2): Thêm 5 đặc trưng nghi hết hàng nhân quả (`max_zero_run_{28,56}`,
  `suspected_stockout_flag`, `roll_mean_active_{28,56}`, `lag >= 28`).
- `E13` (C.3): Thêm 5 đặc trưng tương tác `sự kiện × ngành hàng` nhân quả (`<= t - 28`).
- `E14` (C.4): Ràng buộc đơn điệu `-1` chỉ trên 3 biến giảm giá tương đối
  (`price_rel_to_hist`, `price_rel_to_max`, `price_momentum_7d`), không ép `sell_price`.
- `E15` (C.5, có điều kiện): Tổ hợp sạch các cải tiến cá nhân đạt `keep` (nếu có `>= 2`).
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from m5_forecasting.config import DEFAULT_SEED, M5Paths
from m5_forecasting.report_e08 import (
    EVENT_FEATURES,
    N_SHAP_SERIES,
    build_percentage_tables,
    build_trend_table,
    moving_average_forecast,
)
from m5_forecasting.stage5 import (
    E08_SPEC,
    PRICE_CHECK,
    PRICE_FEATURES,
    SHAP_ROWS_PER_FOLD,
    Stage5Context,
    _ValOnlyFeatureStore,
    compare_models,
    compute_shap_values,
    load_oof_artifact,
    load_stage5_context,
    predict_e08_fold,
    score_oof,
)
from m5_forecasting.train import (
    E11_TREND_RATIO_NAMES,
    E13_EVENT_CAT_NAMES,
    RELATIVE_PRICE_FEATURES,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _resolve_stage4_config,
    get_process_peak_wset_mb,
    run_xgboost_experiment,
)

PROTECTED_EXP_IDS: tuple[str, ...] = (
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
)

STAGE_C_EXP_IDS: tuple[str, ...] = ("E11", "E12", "E13", "E14", "E15")

RELATIVE_PRICE_CHECK = "Giảm giá tương đối 20% (3 biến promo) thì dự báo không giảm"


@dataclass(frozen=True)
class StageCExperimentDef:
    """Định nghĩa một thí nghiệm 1-biến thuộc Giai đoạn C trên nền `E08`."""

    exp_id: str
    hypothesis: str
    spec: Stage4FeatureSpec
    monotone_constraints: dict[str, int] | None = None
    priority_tag: str = ""


STAGE_C_EXPERIMENTS: dict[str, StageCExperimentDef] = {
    "E11": StageCExperimentDef(
        exp_id="E11",
        hypothesis=(
            "C.1 — Them 3 ty so xu huong nhan qua lag>=28 "
            "(trend_ratio_7_56, trend_ratio_14_56, trend_ratio_28_56) tren nen E08"
        ),
        spec=replace(E08_SPEC, use_trend_ratios=True),
        monotone_constraints=None,
        priority_tag="C.1_trend_ratios",
    ),
    "E12": StageCExperimentDef(
        exp_id="E12",
        hypothesis=(
            "C.2 — Them 5 dac trung co nghi het hang nhan qua lag>=28 "
            "(max_zero_run_28/56, suspected_stockout_flag, roll_mean_active_28/56) tren nen E08"
        ),
        spec=replace(E08_SPEC, use_stockout_features=True),
        monotone_constraints=None,
        priority_tag="C.2_stockout_flags",
    ),
    "E13": StageCExperimentDef(
        exp_id="E13",
        hypothesis=(
            "C.3 — Them 5 dac trung tuong tac su kien x nganh hang nhan qua (<=t-28) "
            "tren nen E08"
        ),
        spec=replace(E08_SPEC, use_event_cat_interactions=True),
        monotone_constraints=None,
        priority_tag="C.3_event_cat",
    ),
    "E14": StageCExperimentDef(
        exp_id="E14",
        hypothesis=(
            "C.4 — Rang buoc don dieu -1 chi tren 3 bien giam gia tuong doi "
            "(price_rel_to_hist, price_rel_to_max, price_momentum_7d), "
            "khong ep sell_price tuyet doi"
        ),
        spec=E08_SPEC,
        monotone_constraints={col: -1 for col in RELATIVE_PRICE_FEATURES},
        priority_tag="C.4_relative_price_monotone",
    ),
}


def build_feature_store_for_stage_c(ctx: Stage5Context) -> _ValOnlyFeatureStore:
    """Tạo kho đặc trưng hỗ trợ mọi `Stage4FeatureSpec` của Giai đoạn C."""
    return _ValOnlyFeatureStore(
        ctx.sales_val_df, ctx.calendar_df, ctx.sales_mat, ctx.price_mat, ctx.day_cols
    )


def build_validation_features_for_spec(
    store: _ValOnlyFeatureStore,
    ctx: Stage5Context,
    fold_pos: int,
    spec: Stage4FeatureSpec,
) -> pd.DataFrame:
    """Dựng đặc trưng Validation của 1 fold cho bất kỳ `spec` nào (không cấp phát `X_tr`)."""
    split = ctx.fold_splits[fold_pos]
    store.vocab_train_idx = split["train_idx"]
    try:
        stream_ctx = store.prepare_streaming_fold(split["train_idx"][-1:], split["val_idx"], spec)
    finally:
        store.vocab_train_idx = None
    return pd.DataFrame(stream_ctx["X_va"], columns=stream_ctx["feature_names"])


def load_experiment_booster(
    exp_id: str, fold_id: int, paths: M5Paths | None = None
) -> xgb.Booster:
    """Nạp booster XGBoost của thí nghiệm `exp_id` ở fold `fold_id` (chế độ CPU suy luận)."""
    models_dir = (paths if paths is not None else M5Paths.from_root()).models_dir
    booster = xgb.Booster()
    booster.load_model(models_dir / f"{exp_id.lower()}_xgboost_fold_{fold_id}.ubj")
    booster.set_param({"device": "cpu"})
    return booster


def _load_e08_reference_wrmsse(paths: M5Paths) -> float:
    """Đọc mốc WRMSSE `E08` từ `reports/experiments.csv` mà không chỉnh sửa bảng gốc."""
    log = pd.read_csv(paths.reports_dir / "experiments.csv")
    e08_rows = log[log["exp_id"] == "E08"]
    if len(e08_rows) != 1:
        raise RuntimeError(f"Expected exactly 1 E08 row in experiments.csv, found {len(e08_rows)}")
    return float(e08_rows.iloc[0]["val_wrmsse_mean"])


def _assert_protected_experiments_intact(
    before_df: pd.DataFrame, after_df: pd.DataFrame
) -> None:
    """Bảo vệ tuyệt đối 12 dòng `E00..E10` gốc trong `reports/experiments.csv`."""
    b_prot = before_df[before_df["exp_id"].isin(PROTECTED_EXP_IDS)].reset_index(drop=True)
    a_prot = after_df[after_df["exp_id"].isin(PROTECTED_EXP_IDS)].reset_index(drop=True)
    if list(b_prot["exp_id"]) != list(a_prot["exp_id"]) or len(a_prot) != len(PROTECTED_EXP_IDS):
        raise RuntimeError("Protected E00..E10 rows in experiments.csv were altered!")
    for col in ("val_wrmsse_mean", "val_wrmsse_std", "train_time_sec", "peak_ram_mb"):
        if not np.allclose(
            b_prot[col].to_numpy(dtype=np.float64),
            a_prot[col].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise RuntimeError(f"Protected E00..E10 column {col!r} changed!")
    for col in ("model_name", "decision", "hypothesis", "notes"):
        if col in b_prot.columns and col in a_prot.columns:
            b_vals = b_prot[col].fillna("").astype(str).tolist()
            a_vals = a_prot[col].fillna("").astype(str).tolist()
            if b_vals != a_vals:
                raise RuntimeError(f"Protected E00..E10 column {col!r} changed!")


def run_single_experiment(
    exp_def: StageCExperimentDef,
    paths: M5Paths | None = None,
    stream_chunk_days: int = 96,
) -> dict[str, Any]:
    """Chạy đầy đủ 5-fold CV cho 1 thí nghiệm Giai đoạn C và lưu OOF/metadata/models."""
    if exp_def.exp_id in PROTECTED_EXP_IDS:
        raise ValueError(f"Refusing to overwrite protected experiment {exp_def.exp_id!r}")
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    exp_csv = resolved_paths.reports_dir / "experiments.csv"
    before_df = pd.read_csv(exp_csv)
    ref_wrmsse = _load_e08_reference_wrmsse(resolved_paths)

    cfg = _resolve_stage4_config(None, resolved_paths)
    ctx = load_stage5_context(resolved_paths)
    store = Stage4FeatureStore(
        sales_val_df=ctx.sales_val_df,
        calendar_df=ctx.calendar_df,
        sales_mat=ctx.sales_mat,
        price_mat=ctx.price_mat,
        day_cols=ctx.day_cols,
    )
    res = run_xgboost_experiment(
        exp_id=exp_def.exp_id,
        hypothesis=exp_def.hypothesis,
        spec=exp_def.spec,
        objective_name="tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=ctx.evaluator,
        fold_splits=ctx.fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        reference_wrmsse=ref_wrmsse,
        save_models=True,
        log_to_csv=True,
        monotone_constraints=exp_def.monotone_constraints,
        stream_train_chunks=True,
        stream_chunk_days=stream_chunk_days,
        save_artifacts=True,
    )
    os_peak = get_process_peak_wset_mb()
    meta_path = Path(res["meta_path"])
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["os_peak_wset_mb"] = float(os_peak) if os_peak is not None else None
        meta["priority_tag"] = exp_def.priority_tag
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    after_df = pd.read_csv(exp_csv)
    _assert_protected_experiments_intact(before_df, after_df)
    store.release_caches()
    gc.collect()
    return res


def run_ram_probe(
    mode: str,
    paths: M5Paths | None = None,
    stream_chunk_days: int = 96,
) -> dict[str, Any]:
    """Đo Peak RAM thực tế cho `E08_SPEC` (monolithic/streaming Fold 0 và streaming 5-fold)."""
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage4_config(None, resolved_paths)
    ctx = load_stage5_context(resolved_paths)
    store = Stage4FeatureStore(
        sales_val_df=ctx.sales_val_df,
        calendar_df=ctx.calendar_df,
        sales_mat=ctx.sales_mat,
        price_mat=ctx.price_mat,
        day_cols=ctx.day_cols,
    )
    if mode == "monolithic_fold0":
        splits = ctx.fold_splits[:1]
        streaming = False
    elif mode == "streaming_fold0":
        splits = ctx.fold_splits[:1]
        streaming = True
    elif mode == "streaming_5fold":
        splits = ctx.fold_splits
        streaming = True
    else:
        raise ValueError(f"Unknown RAM probe mode: {mode!r}")

    t0 = time.perf_counter()
    res = run_xgboost_experiment(
        exp_id=f"RAM_{mode}",
        hypothesis=f"RAM benchmark probe ({mode}) on E08_SPEC",
        spec=E08_SPEC,
        objective_name="tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=ctx.evaluator,
        fold_splits=splits,
        cfg=cfg,
        paths=resolved_paths,
        reference_wrmsse=_load_e08_reference_wrmsse(resolved_paths),
        save_models=False,
        log_to_csv=False,
        stream_train_chunks=streaming,
        stream_chunk_days=stream_chunk_days,
        save_artifacts=False,
    )
    os_peak = get_process_peak_wset_mb()
    store.release_caches()
    gc.collect()
    return {
        "mode": mode,
        "streaming": streaming,
        "n_folds": len(splits),
        "stream_chunk_days": stream_chunk_days if streaming else None,
        "peak_ram_rss_mb": float(res["peak_ram_mb"]),
        "os_peak_wset_mb": float(os_peak) if os_peak is not None else None,
        "train_time_sec": float(res["train_time_sec"]),
        "wall_time_sec": float(time.perf_counter() - t0),
        "val_wrmsse_mean": float(res["val_wrmsse_mean"]),
        "fold_wrmsse": [float(v) for v in res["fold_wrmsse"]],
        "fold_best_iterations": [int(v) for v in res["fold_best_iterations"]],
        "device": str(res["xgboost_params"]["device"]),
    }


def run_ram_benchmark_suite(paths: M5Paths | None = None) -> dict[str, Any]:
    """Chạy đo Peak RAM Trước/Sau trong các tiến trình con độc lập để tránh nhiễu mảnh bộ nhớ."""
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    e08_meta = json.loads(
        (resolved_paths.models_dir / "e08_xgboost_meta.json").read_text(encoding="utf-8")
    )

    probe_results: list[dict[str, Any]] = [
        {
            "mode": "e08_logged_monolithic_5fold",
            "streaming": False,
            "n_folds": 5,
            "stream_chunk_days": None,
            "peak_ram_rss_mb": float(e08_meta["peak_ram_mb"]),
            "os_peak_wset_mb": None,
            "train_time_sec": float(e08_meta["train_time_sec"]),
            "wall_time_sec": float(e08_meta["train_time_sec"]),
            "val_wrmsse_mean": float(e08_meta["val_wrmsse_mean"]),
            "fold_wrmsse": [float(v) for v in e08_meta["fold_wrmsse"]],
            "fold_best_iterations": [int(v) for v in e08_meta["fold_best_iterations"]],
            "device": str(e08_meta["xgboost_params"]["device"]),
        }
    ]

    for mode in ("monolithic_fold0", "streaming_fold0", "streaming_5fold"):
        cmd = [
            sys.executable,
            "-m",
            "m5_forecasting.stage_c",
            "--ram-probe",
            mode,
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(resolved_paths.root),
            capture_output=True,
            text=True,
            check=True,
        )
        marker = "RAM_PROBE_JSON:"
        payload_line = next(
            (ln[len(marker) :] for ln in proc.stdout.splitlines() if ln.startswith(marker)),
            None,
        )
        if payload_line is None:
            raise RuntimeError(
                f"RAM probe {mode} produced no JSON payload:\n{proc.stdout}\n{proc.stderr}"
            )
        row = json.loads(payload_line)
        probe_results.append(row)
        print(
            f"[RAM {mode}] rss_peak={row['peak_ram_rss_mb']:.1f} MB, "
            f"os_peak={row['os_peak_wset_mb']:.1f} MB, "
            f"wrmsse={row['val_wrmsse_mean']:.6f}, dt={row['train_time_sec']:.1f}s",
            flush=True,
        )

    by_mode = {r["mode"]: r for r in probe_results}
    f0_before_rss = by_mode["monolithic_fold0"]["peak_ram_rss_mb"]
    f0_after_rss = by_mode["streaming_fold0"]["peak_ram_rss_mb"]
    f0_before_os = by_mode["monolithic_fold0"]["os_peak_wset_mb"]
    f0_after_os = by_mode["streaming_fold0"]["os_peak_wset_mb"]
    f5_before_rss = by_mode["e08_logged_monolithic_5fold"]["peak_ram_rss_mb"]
    f5_after_rss = by_mode["streaming_5fold"]["peak_ram_rss_mb"]
    f5_after_os = by_mode["streaming_5fold"]["os_peak_wset_mb"]
    f0_os_red_mb = float(f0_before_os - f0_after_os)
    f0_os_red_pct = float(100.0 * f0_os_red_mb / f0_before_os)
    f0_rss_red_mb = float(f0_before_rss - f0_after_rss)
    f0_rss_red_pct = float(100.0 * f0_rss_red_mb / f0_before_rss)
    summary = {
        "colab_ram_limit_mb": 12288.0,
        "local_ram_limit_mb": 24576.0,
        "fold0_os_peak_reduction_mb": f0_os_red_mb,
        "fold0_os_peak_reduction_pct": f0_os_red_pct,
        "fold0_rss_sampled_delta_mb": f0_rss_red_mb,
        "fold0_rss_sampled_reduction_pct": f0_rss_red_pct,
        "five_fold_rss_sampled_delta_mb": float(f5_before_rss - f5_after_rss),
        "five_fold_streaming_os_peak_mb": float(f5_after_os),
        "five_fold_fits_colab_12gb": bool(f5_after_os <= 12288.0),
        "five_fold_fits_local_24gb": bool(f5_after_os <= 24576.0),
        "five_fold_wrmsse_diff_vs_e08": float(
            by_mode["streaming_5fold"]["val_wrmsse_mean"]
            - by_mode["e08_logged_monolithic_5fold"]["val_wrmsse_mean"]
        ),
        "measurement_note": (
            f"Symmetric in-DataIter RSS sampling + OS peak_wset on identical Fold 0 (E08_SPEC): "
            f"monolithic peaked at {f0_before_os:,.1f} MB OS working set "
            f"({f0_before_rss:,.1f} MB sampled RSS), while day-chunk streaming cut OS peak by "
            f"{f0_os_red_mb:,.1f} MB ({-f0_os_red_pct:+.1f}%) to {f0_after_os:,.1f} MB "
            f"and sampled RSS by {f0_rss_red_mb:,.1f} MB ({-f0_rss_red_pct:+.1f}%) to "
            f"{f0_after_rss:,.1f} MB. Full 5-fold streaming peaked at {f5_after_os:,.1f} MB "
            f"OS working set ({f5_after_rss:,.1f} MB sampled RSS). Legacy E08 logged RSS "
            f"({f5_before_rss:,.1f} MB) did not sample inside QuantileDMatrix.DataIter.next()."
        ),
        "probes": probe_results,
    }
    json_path = resolved_paths.reports_dir / "stage_c_ram_benchmark.json"
    csv_path = resolved_paths.reports_dir / "stage_c_ram_benchmark.csv"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "mode": r["mode"],
                "streaming": r["streaming"],
                "n_folds": r["n_folds"],
                "peak_ram_rss_mb": round(r["peak_ram_rss_mb"], 2),
                "os_peak_wset_mb": (
                    round(r["os_peak_wset_mb"], 2) if r["os_peak_wset_mb"] is not None else np.nan
                ),
                "train_time_sec": round(r["train_time_sec"], 2),
                "val_wrmsse_mean": round(r["val_wrmsse_mean"], 6),
                "device": r["device"],
            }
            for r in probe_results
        ]
    ).to_csv(csv_path, index=False)
    return summary


def run_behavioral_checks_extended(
    booster: xgb.Booster,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Chạy CheckList đầy đủ (`MFT`, `INV`, `DIR` lịch sử bán, giá -20% & giá tương đối -20%)."""
    def predict(frame: pd.DataFrame) -> np.ndarray:
        return booster.predict(xgb.DMatrix(frame.to_numpy()))

    base = predict(features)
    history = [c for c in features if c.startswith(("lag_", "roll_"))]

    no_sales = features.copy()
    no_sales[history] = 0.0
    if "zero_rate_28" in no_sales.columns:
        no_sales["zero_rate_28"] = 1.0
    if "days_since_last_sale" in no_sales.columns:
        no_sales["days_since_last_sale"] = np.maximum(no_sales["days_since_last_sale"], 90.0)
    for col in E11_TREND_RATIO_NAMES:
        if col in no_sales.columns:
            no_sales[col] = 0.0
    if "max_zero_run_28" in no_sales.columns:
        no_sales["max_zero_run_28"] = 28.0
    if "max_zero_run_56" in no_sales.columns:
        no_sales["max_zero_run_56"] = 56.0
    if "suspected_stockout_flag" in no_sales.columns:
        no_sales["suspected_stockout_flag"] = 0.0
    no_sales_pred = predict(no_sales)

    order = np.random.default_rng(DEFAULT_SEED).permutation(len(features))
    shuffled = predict(features.iloc[order])

    more_sales = features.copy()
    more_sales[history] *= 1.5
    if "roll_mean_56" in more_sales.columns:
        trend_pairs = (
            (7, "trend_ratio_7_56"),
            (14, "trend_ratio_14_56"),
            (28, "trend_ratio_28_56"),
        )
        for w, col in trend_pairs:
            if col in more_sales.columns and f"roll_mean_{w}" in more_sales.columns:
                more_sales[col] = more_sales[f"roll_mean_{w}"] / (more_sales["roll_mean_56"] + 0.1)
    more_pred = predict(more_sales)

    cheaper_all5 = features.copy()
    cheaper_all5["sell_price"] *= 0.8
    for col in PRICE_FEATURES[1:]:
        cheaper_all5[col] = (1.0 + cheaper_all5[col]) * 0.8 - 1.0
    cheaper_all5_pred = predict(cheaper_all5)

    cheaper_rel3 = features.copy()
    for col in RELATIVE_PRICE_FEATURES:
        cheaper_rel3[col] = (1.0 + cheaper_rel3[col]) * 0.8 - 1.0
    cheaper_rel3_pred = predict(cheaper_rel3)

    checks = [
        ("Lịch sử toàn 0 thì dự báo < 0,5", "MFT", no_sales_pred < 0.5, no_sales_pred, base),
        ("Đảo dòng, dự báo giữ nguyên", "INV", shuffled == base[order], shuffled, base[order]),
        ("Lịch sử bán x1,5 thì dự báo tăng", "DIR", more_pred > base, more_pred, base),
        (PRICE_CHECK, "DIR", cheaper_all5_pred >= base, cheaper_all5_pred, base),
        (RELATIVE_PRICE_CHECK, "DIR", cheaper_rel3_pred >= base, cheaper_rel3_pred, base),
    ]
    return pd.DataFrame(
        [
            {
                "check": name,
                "kind": kind,
                "pass_rate": float(np.mean(ok)),
                "median_ratio": float(np.median(new / old)),
                "total_ratio": float(new.sum(dtype=np.float64) / old.sum(dtype=np.float64)),
            }
            for name, kind, ok, new, old in checks
        ]
    )


def diagnose_price_dir_subsets(
    exp_id: str,
    spec: Stage4FeatureSpec,
    ctx: Stage5Context,
    store: _ValOnlyFeatureStore,
    paths: M5Paths,
) -> pd.DataFrame:
    """Phân tách tác động giảm giá -20% theo từng nhóm biến giá (chẩn đoán C.4)."""
    subsets: dict[str, list[str]] = {
        "all_5_price": list(PRICE_FEATURES),
        "sell_price_only": ["sell_price"],
        "price_rel_to_dept_only": ["price_rel_to_dept"],
        "relative_3_only": list(RELATIVE_PRICE_FEATURES),
        "price_rel_to_hist_only": ["price_rel_to_hist"],
        "price_rel_to_max_only": ["price_rel_to_max"],
        "price_momentum_7d_only": ["price_momentum_7d"],
        "rel4_excl_sell_price": [*RELATIVE_PRICE_FEATURES, "price_rel_to_dept"],
    }
    rng = np.random.default_rng(DEFAULT_SEED)
    fold_rows: list[dict[str, Any]] = []
    for f_pos, split in enumerate(ctx.fold_splits):
        feats = build_validation_features_for_spec(store, ctx, f_pos, spec)
        on_sale = np.isfinite(ctx.price_mat[:, split["val_idx"]]).T.ravel()
        idx = rng.choice(np.flatnonzero(on_sale), size=SHAP_ROWS_PER_FOLD, replace=False)
        sample = feats.iloc[np.sort(idx)].reset_index(drop=True)
        bst = load_experiment_booster(exp_id, int(split["fold"]), paths)
        base = bst.predict(xgb.DMatrix(sample.to_numpy()))
        base_sum = float(base.sum(dtype=np.float64))
        for name, cols in subsets.items():
            mod = sample.copy()
            for col in cols:
                if col == "sell_price":
                    mod[col] *= 0.8
                else:
                    mod[col] = (1.0 + mod[col]) * 0.8 - 1.0
            pred = bst.predict(xgb.DMatrix(mod.to_numpy()))
            fold_rows.append(
                {
                    "model": exp_id,
                    "subset": name,
                    "pass_rate": float(np.mean(pred >= base)),
                    "median_ratio": float(np.median(pred / base)),
                    "total_ratio": float(pred.sum(dtype=np.float64) / base_sum),
                }
            )

    return (
        pd.DataFrame(fold_rows)
        .groupby(["model", "subset"], sort=False, as_index=False)
        .mean(numeric_only=True)
    )


def build_event_table_for_model(
    exp_id: str,
    spec: Stage4FeatureSpec,
    truth: np.ndarray,
    pred: np.ndarray,
    ctx: Stage5Context,
    store: _ValOnlyFeatureStore,
    paths: M5Paths,
) -> pd.DataFrame:
    """Tạo bảng 13 sự kiện trong CV (thực tế, dự báo, hệ số SHAP nhóm sự kiện) cho `exp_id`."""
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    rng = np.random.default_rng(42)
    series = np.sort(rng.choice(truth.shape[1], N_SHAP_SERIES, replace=False))
    event_cols = list(EVENT_FEATURES)
    if spec.use_event_cat_interactions:
        event_cols.extend(E13_EVENT_CAT_NAMES)

    rows = []
    for fold, split in enumerate(ctx.fold_splits):
        cal = calendar.iloc[split["val_idx"]]
        is_event = cal["event_name_1"].notna().to_numpy()
        weekday = cal["wday"].to_numpy()
        features = build_validation_features_for_spec(store, ctx, fold, spec)
        booster = load_experiment_booster(exp_id, int(split["fold"]), paths)
        col_idxs = [
            features.columns.get_loc(name) for name in event_cols if name in features.columns
        ]
        actual_daily = truth[fold].sum(axis=0)
        predicted_daily = pred[fold].sum(axis=0)
        for day in np.flatnonzero(is_event):
            base = (weekday == weekday[day]) & ~is_event
            released = np.isfinite(ctx.price_mat[series, split["val_idx"][day]])
            picked = series[released]
            sample = features.iloc[day * truth.shape[1] + picked]
            phi, _ = compute_shap_values(booster, sample)
            weight = pred[fold][picked, day]
            factor = np.exp(phi[:, col_idxs].sum(axis=1))
            if float(np.sum(weight)) > 0.0:
                shap_factor = float(np.average(factor, weights=weight))
            elif len(factor) > 0:
                shap_factor = float(np.mean(factor))
            else:
                shap_factor = float("nan")
            rows.append(
                {
                    "model": exp_id,
                    "event": cal["event_name_1"].iloc[day],
                    "date": str(cal["date"].iloc[day])[:10],
                    "fold": fold,
                    "n_base_days": int(base.sum()),
                    "actual_ratio": float(actual_daily[day] / actual_daily[base].mean()),
                    "predicted_ratio": float(predicted_daily[day] / predicted_daily[base].mean()),
                    "shap_event_factor": shap_factor,
                }
            )
    return pd.DataFrame(rows)


def _spec_from_meta(meta: dict[str, Any]) -> Stage4FeatureSpec:
    """Khôi phục `Stage4FeatureSpec` từ file metadata JSON của thí nghiệm."""
    raw = meta.get("feature_spec", {})
    return Stage4FeatureSpec(
        filter_structural_zeros=bool(raw.get("filter_structural_zeros", False)),
        use_lag_rolling=bool(raw.get("use_lag_rolling", False)),
        use_loo_te=bool(raw.get("use_loo_te", False)),
        use_price_snap_interactions=bool(raw.get("use_price_snap_interactions", False)),
        use_trend_ratios=bool(raw.get("use_trend_ratios", False)),
        use_stockout_features=bool(raw.get("use_stockout_features", False)),
        use_event_cat_interactions=bool(raw.get("use_event_cat_interactions", False)),
    )


def run_diagnostics_suite(
    exp_ids: Sequence[str] | None = None,
    paths: M5Paths | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ kiểm định thống kê và bảng chẩn đoán Giai đoạn C so với `E08`."""
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    reports_dir = resolved_paths.reports_dir
    ctx = load_stage5_context(resolved_paths)
    truth = np.stack([ctx.sales_mat[:, s["val_idx"]] for s in ctx.fold_splits]).astype(np.float64)

    log_df = pd.read_csv(resolved_paths.reports_dir / "experiments.csv")
    logged_ids = set(log_df["exp_id"].tolist())
    if exp_ids is None:
        available = [e for e in STAGE_C_EXP_IDS if e in logged_ids]
    else:
        available = [e for e in exp_ids if e in logged_ids]

    e08_art = load_oof_artifact("E08", ctx.oof_shape, resolved_paths)
    oofs: dict[str, np.ndarray] = {"E08": e08_art.oof}
    metas: dict[str, dict[str, Any]] = {"E08": e08_art.meta}
    specs: dict[str, Stage4FeatureSpec] = {"E08": E08_SPEC}
    for eid in available:
        art = load_oof_artifact(eid, ctx.oof_shape, resolved_paths)
        oofs[eid] = art.oof
        metas[eid] = art.meta
        specs[eid] = _spec_from_meta(art.meta)

    # 1. So sánh thống kê từng thí nghiệm với E08 (5-fold t-CI 95%, Wilcoxon, Bootstrap L12, DM).
    pairs = [(eid, "E08") for eid in available]
    comp_df = compare_models(oofs, pairs, ctx) if pairs else pd.DataFrame()
    comp_df.to_csv(reports_dir / "stage_c_model_comparison.csv", index=False)

    # 2. Bảng 5 nhóm xu hướng (C.1: E08 vs E11 + tổ hợp nếu có).
    trend_models = [m for m in ("E08", "E11", "E15") if m in oofs]
    trend_frames = []
    for mid in trend_models:
        tbl = build_trend_table(truth, oofs[mid].astype(np.float64), ctx)
        rename_map = {
            "bias_e08": "bias_model",
            "wape_e08": "wape_model",
            **{f"bias_e08_fold_{f}": f"bias_model_fold_{f}" for f in range(len(ctx.fold_splits))},
        }
        tbl = tbl.rename(columns=rename_map)
        tbl.insert(0, "model", mid)
        trend_frames.append(tbl)
    trend_df = pd.concat(trend_frames, ignore_index=True)
    trend_df.to_csv(reports_dir / "stage_c_e11_trend_bias.csv", index=False)

    # 3. Bảng 10 cửa hàng FOODS & 4 nhóm tốc độ bán (C.2: E08 vs E12 + tổ hợp nếu có).
    pct_models = {m: oofs[m].astype(np.float64) for m in ("E08", "E12", "E15") if m in oofs}
    pct_models["MA28"] = moving_average_forecast(ctx)
    pct_tables = build_percentage_tables(truth, pct_models, ctx)
    foods_cells = pct_tables["sai_so_cua_hang_nganh"]
    foods_cells = foods_cells[foods_cells["cat_id"] == "FOODS"].reset_index(drop=True)
    foods_cells.to_csv(reports_dir / "stage_c_e12_foods_store_bias.csv", index=False)
    pct_tables["sai_so_theo_toc_do_ban"].to_csv(
        reports_dir / "stage_c_e12_speed_bias.csv", index=False
    )

    # 4. Bảng 13 sự kiện CV (C.3: E08 vs E13 + tổ hợp nếu có).
    store = build_feature_store_for_stage_c(ctx)
    event_models = [m for m in ("E08", "E13", "E15") if m in oofs]
    event_frames = [
        build_event_table_for_model(
            mid, specs[mid], truth, oofs[mid].astype(np.float64), ctx, store, resolved_paths
        )
        for mid in event_models
    ]
    events_df = pd.concat(event_frames, ignore_index=True)
    events_df.to_csv(reports_dir / "stage_c_e13_events.csv", index=False)

    # 5. Chẩn đoán phân rã giá -20% (C.4: E08 vs E14).
    diag_models = [m for m in ("E08", "E14", "E15") if m in oofs]
    price_diag_df = pd.concat(
        [
            diagnose_price_dir_subsets(mid, specs[mid], ctx, store, resolved_paths)
            for mid in diag_models
        ],
        ignore_index=True,
    )
    price_diag_df.to_csv(reports_dir / "stage_c_price_dir_diagnosis.csv", index=False)

    # 6. CheckList mở rộng đầy đủ trên tất cả các mô hình (E08 + E11..E15), 20.000 dòng / 5 fold.
    checklist_rows = []
    for mid in ["E08", *available]:
        rng = np.random.default_rng(DEFAULT_SEED)
        fold_checks = []
        for f_pos, split in enumerate(ctx.fold_splits):
            feats = build_validation_features_for_spec(store, ctx, f_pos, specs[mid])
            bst = load_experiment_booster(mid, int(split["fold"]), resolved_paths)
            on_sale_2d = np.isfinite(ctx.price_mat[:, split["val_idx"]])
            pred_check = predict_e08_fold(bst, feats, ctx, f_pos)
            gap = float(np.abs(pred_check - oofs[mid][f_pos])[on_sale_2d].max())
            if gap > 1e-3:
                raise ValueError(
                    f"{mid} fold {split['fold']}: booster does not reproduce OOF (gap {gap:.2e})"
                )
            on_sale = on_sale_2d.T.ravel()
            idx = rng.choice(np.flatnonzero(on_sale), size=SHAP_ROWS_PER_FOLD, replace=False)
            sample = feats.iloc[np.sort(idx)].reset_index(drop=True)
            fold_checks.append(run_behavioral_checks_extended(bst, sample))
        agg_chk = (
            pd.concat(fold_checks, ignore_index=True)
            .groupby(["check", "kind"], sort=False, as_index=False)
            .mean(numeric_only=True)
        )
        agg_chk.insert(0, "model", mid)
        checklist_rows.append(agg_chk)
    checklist_df = pd.concat(checklist_rows, ignore_index=True)
    checklist_df.to_csv(reports_dir / "stage_c_checklist_comparison.csv", index=False)

    # 7. Tổng hợp kết quả Giai đoạn C.
    summary_rows = []
    e08_folds = score_oof(oofs["E08"], ctx)[0]
    for mid in ["E08", *available]:
        folds_arr = score_oof(oofs[mid], ctx)[0]
        m_meta = metas[mid]
        comp_row = (
            comp_df[comp_df["model_a"] == mid].iloc[0].to_dict()
            if (not comp_df.empty and (comp_df["model_a"] == mid).any())
            else {}
        )
        chk_sub = checklist_df[checklist_df["model"] == mid].set_index("check")
        summary_rows.append(
            {
                "exp_id": mid,
                "n_features": len(m_meta.get("feature_names", [])),
                "val_wrmsse_mean": float(folds_arr.mean()),
                "val_wrmsse_std": float(folds_arr.std()),
                "delta_vs_e08": float(folds_arr.mean() - e08_folds.mean()),
                "ci_low": float(comp_row["ci_low"]) if "ci_low" in comp_row else None,
                "ci_high": float(comp_row["ci_high"]) if "ci_high" in comp_row else None,
                "wins_vs_e08": int(comp_row["wins_a"]) if "wins_a" in comp_row else None,
                "wilcoxon_p": float(comp_row["wilcoxon_p"]) if "wilcoxon_p" in comp_row else None,
                "level12_diff": (
                    float(comp_row["level12_diff"]) if "level12_diff" in comp_row else None
                ),
                "level12_ci_low": (
                    float(comp_row["level12_ci_low"]) if "level12_ci_low" in comp_row else None
                ),
                "level12_ci_high": (
                    float(comp_row["level12_ci_high"]) if "level12_ci_high" in comp_row else None
                ),
                "dm_p": float(comp_row["dm_p"]) if "dm_p" in comp_row else None,
                "peak_ram_mb": float(m_meta["peak_ram_mb"]) if "peak_ram_mb" in m_meta else None,
                "os_peak_wset_mb": (
                    float(m_meta["os_peak_wset_mb"])
                    if m_meta.get("os_peak_wset_mb") is not None
                    else None
                ),
                "train_time_sec": (
                    float(m_meta["train_time_sec"]) if "train_time_sec" in m_meta else None
                ),
                "decision": str(m_meta.get("decision", "")),
                "dir_price_all5_pass": float(chk_sub.loc[PRICE_CHECK, "pass_rate"]),
                "dir_price_all5_total_ratio": float(chk_sub.loc[PRICE_CHECK, "total_ratio"]),
                "dir_price_rel3_pass": float(chk_sub.loc[RELATIVE_PRICE_CHECK, "pass_rate"]),
                "dir_price_rel3_total_ratio": float(
                    chk_sub.loc[RELATIVE_PRICE_CHECK, "total_ratio"]
                ),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "stage_c_summary.csv", index=False)

    payload = {
        "experiments_evaluated": available,
        "summary": summary_rows,
        "e11_trend_highlights": {
            m: {
                str(r["trend"]): {
                    "bias_pct": float(r["bias_model"]),
                    "wape": float(r["wape_model"]),
                }
                for _, r in trend_df[trend_df["model"] == m].iterrows()
            }
            for m in trend_models
        },
        "e12_foods_negative_stores": {
            m: {
                "n_negative_stores": int(
                    (foods_cells[foods_cells["model"] == m]["bias_pct"] < 0).sum()
                ),
                "mean_bias_pct": float(foods_cells[foods_cells["model"] == m]["bias_pct"].mean()),
                "min_bias_pct": float(foods_cells[foods_cells["model"] == m]["bias_pct"].min()),
            }
            for m in ("E08", "E12", "E15")
            if m in oofs
        },
        "e13_event_ratio_mae": {
            m: float(
                np.mean(
                    np.abs(
                        events_df[events_df["model"] == m]["predicted_ratio"]
                        - events_df[events_df["model"] == m]["actual_ratio"]
                    )
                )
            )
            for m in event_models
        },
    }
    (reports_dir / "stage_c_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    store.release_caches()
    gc.collect()
    return payload


def build_combo_experiment_if_eligible(paths: M5Paths) -> StageCExperimentDef | None:
    """Tạo định nghĩa `E15` nếu có >= 2 thí nghiệm cá nhân `E11..E14` đạt `keep`."""
    log = pd.read_csv(paths.reports_dir / "experiments.csv")
    kept = [
        eid
        for eid in ("E11", "E12", "E13", "E14")
        if ((log["exp_id"] == eid) & (log["decision"] == "keep")).any()
    ]
    if len(kept) < 2:
        return None
    spec = E08_SPEC
    mono: dict[str, int] | None = None
    if "E11" in kept:
        spec = replace(spec, use_trend_ratios=True)
    if "E12" in kept:
        spec = replace(spec, use_stockout_features=True)
    if "E13" in kept:
        spec = replace(spec, use_event_cat_interactions=True)
    if "E14" in kept:
        mono = {col: -1 for col in RELATIVE_PRICE_FEATURES}
    return StageCExperimentDef(
        exp_id="E15",
        hypothesis=f"C.5 — To hop sach cac cai tien dat keep ({' + '.join(kept)}) tren nen E08",
        spec=spec,
        monotone_constraints=mono,
        priority_tag=f"C.5_combo_{'_'.join(kept)}",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho Giai đoạn C."""
    parser = argparse.ArgumentParser(
        description="Chạy tối ưu RAM và thí nghiệm 1-biến Giai đoạn C."
    )
    parser.add_argument(
        "--steps",
        default="diagnostics",
        help="Danh sách bước phân tách dấu phẩy: ram,e11,e12,e13,e14,e15,diagnostics",
    )
    parser.add_argument(
        "--ram-probe",
        default=None,
        choices=["monolithic_fold0", "streaming_fold0", "streaming_5fold"],
        help="Chế độ nội bộ chạy đơn lẻ 1 lượt đo Peak RAM trong tiến trình con sạch.",
    )
    parser.add_argument(
        "--stream-chunk-days",
        type=int,
        default=96,
        help="Số ngày mỗi khối khi truyền vào QuantileDMatrix (mặc định 96).",
    )
    args = parser.parse_args(argv)
    paths = M5Paths.from_root()

    if args.ram_probe is not None:
        probe = run_ram_probe(args.ram_probe, paths=paths, stream_chunk_days=args.stream_chunk_days)
        print("RAM_PROBE_JSON:" + json.dumps(probe, ensure_ascii=False), flush=True)
        return 0

    steps = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    for step in steps:
        if step == "ram":
            run_ram_benchmark_suite(paths)
        elif step.upper() in STAGE_C_EXPERIMENTS:
            exp_def = STAGE_C_EXPERIMENTS[step.upper()]
            res = run_single_experiment(
                exp_def, paths=paths, stream_chunk_days=args.stream_chunk_days
            )
            print(
                f"[{exp_def.exp_id}] DONE: WRMSSE={res['val_wrmsse_mean']:.6f} "
                f"(std={res['val_wrmsse_std']:.6f}), peak_ram={res['peak_ram_mb']:.1f}MB, "
                f"decision={res['decision']}",
                flush=True,
            )
        elif step == "e15":
            combo = build_combo_experiment_if_eligible(paths)
            if combo is None:
                print("[E15] Skipped: fewer than 2 individual Stage C experiments achieved 'keep'.")
            else:
                res = run_single_experiment(
                    combo, paths=paths, stream_chunk_days=args.stream_chunk_days
                )
                print(
                    f"[E15] DONE: WRMSSE={res['val_wrmsse_mean']:.6f} "
                    f"(std={res['val_wrmsse_std']:.6f}), peak_ram={res['peak_ram_mb']:.1f}MB, "
                    f"decision={res['decision']}",
                    flush=True,
                )
        elif step == "diagnostics":
            summary = run_diagnostics_suite(paths=paths)
            print(json.dumps(summary["summary"], indent=2, ensure_ascii=False), flush=True)
        else:
            raise ValueError(f"Unknown Stage C step: {step!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Đo thời gian huấn luyện và suy luận của các mô hình chính trên cùng một máy, chỉ dùng CPU.

Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`). Số trong `experiments.csv` đo trên máy khác và trộn
GPU với CPU, nên không so tốc độ giữa các mô hình được. Module này gọi lại đúng các hàm huấn luyện
GĐ 3–4 với `device="cpu"`, ghi mô hình và OOF tạm ra ngoài dự án, nên không đổi `models/` hay
`experiments.csv`; kết quả nằm riêng ở `reports/benchmark_local/`. Dữ liệu chỉ nạp tới `d_1913`.

Mỗi mô hình phải chạy trong một tiến trình riêng để RAM đỉnh không cộng dồn:

    python -m m5_forecasting.benchmark --train E08
    python -m m5_forecasting.benchmark --inference
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import platform
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb

from m5_forecasting.config import M5Paths
from m5_forecasting.stage4 import (
    _resolve_stage4_config,
    apply_causal_release_zero_mask,
    run_e10_oof_blend_and_reconciliation,
    run_lgbm_experiment,
    run_xgboost_experiment,
)
from m5_forecasting.stage5 import (
    E08_SPEC,
    Stage5Context,
    build_feature_store,
    build_validation_features,
    load_e08_booster,
    load_oof_artifact,
    load_stage5_context,
)
from m5_forecasting.train import (
    E01FeatureBuilder,
    get_process_peak_wset_mb,
    run_e00_seasonal_naive,
    run_e01_lightgbm_baseline,
)

RESULTS_DIR_NAME = "benchmark_local"
TRAIN_REPORT_NAME = "benchmark_train.csv"
INFERENCE_REPORT_NAME = "benchmark_inference.csv"
PREPARATION_REPORT_NAME = "benchmark_preparation.csv"
TRAINABLE: tuple[str, ...] = ("E00", "E01", "E08", "E09", "E10")
BLEND_CANDIDATES: tuple[str, ...] = ("E09", "E06a", "E06b", "E05", "E07", "E08")
BENCHMARK_FOLD = 4


def describe_machine() -> dict[str, Any]:
    """Trả về CPU, số luồng và RAM tương thích Windows + Linux để mỗi dòng tự ghi phần cứng."""
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        names = [ln for ln in cpuinfo.read_text().splitlines() if ln.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    elif os.name == "nt":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(val).strip():
                    cpu = str(val).strip()
        except OSError:
            pass
    ram_gb = psutil.virtual_memory().total / 1024**3
    return {"cpu": cpu, "threads": os.cpu_count(), "ram_gb": round(ram_gb, 1), "device": "cpu"}


def peak_ram_mb() -> float:
    """RAM đỉnh của tiến trình theo hệ điều hành (Windows + Linux, dự phòng RSS)."""
    os_peak = get_process_peak_wset_mb()
    if os_peak is not None and os_peak > 0.0:
        return float(os_peak)
    return float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))


def run_training_benchmark(exp_id: str, work_dir: Path) -> dict[str, Any]:
    """Huấn luyện lại một thí nghiệm trên đủ 5 fold bằng CPU rồi trả về thời gian và RAM đỉnh.

    Thời gian lấy từ chính hàm huấn luyện: dựng đặc trưng, huấn luyện, dự báo và chấm điểm 5 fold,
    không gồm nạp CSV. `E10` chỉ đo bước blend; `E09` không gồm bước tìm siêu tham số Optuna.
    """
    paths = M5Paths.from_root()
    out_paths = replace(paths, models_dir=work_dir / "models", reports_dir=work_dir / "reports")
    cpu_only = {"stage4": {"xgboost": {"prefer_gpu": False}}}
    cfg = _resolve_stage4_config(cpu_only, paths)
    ctx = load_stage5_context(paths)
    shared: dict[str, Any] = {
        "evaluator": ctx.evaluator,
        "fold_splits": ctx.fold_splits,
        "cfg": cfg,
        "paths": out_paths,
        "log_to_csv": False,
    }
    matrices = {"sales_mat": ctx.sales_mat, "price_mat": ctx.price_mat}
    out_paths.models_dir.mkdir(parents=True, exist_ok=True)

    if exp_id == "E00":
        result = run_e00_seasonal_naive(**matrices, **shared)
    elif exp_id == "E01":
        builder = E01FeatureBuilder(
            ctx.sales_val_df, ctx.calendar_df, ctx.price_mat, ctx.day_cols
        )
        result = run_e01_lightgbm_baseline(**matrices, feature_builder=builder, **shared)
    elif exp_id == "E08":
        result = run_xgboost_experiment(
            exp_id="E08",
            hypothesis="benchmark",
            spec=E08_SPEC,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=build_feature_store(ctx),
            reference_wrmsse=float("inf"),
            **shared,
        )
    elif exp_id == "E09":
        meta = json.loads((paths.models_dir / "e09_lightgbm_tuned_meta.json").read_text("utf-8"))
        optuna_cfg = cfg["stage4"]["optuna"]
        result = run_lgbm_experiment(
            exp_id="E09",
            hypothesis="benchmark",
            model_name="lightgbm_tuned",
            spec=E08_SPEC,
            lgb_params=meta["lgb_params"],
            n_estimators=int(optuna_cfg["final_n_estimators"]),
            early_stopping_rounds=int(optuna_cfg["final_early_stopping_rounds"]),
            store=build_feature_store(ctx),
            reference_wrmsse=float("inf"),
            **shared,
        )
    elif exp_id == "E10":
        artifacts = [load_oof_artifact(e, ctx.oof_shape, paths) for e in BLEND_CANDIDATES]
        result = run_e10_oof_blend_and_reconciliation(
            candidate_oofs={f"{a.exp_id}_{a.model_name}": a.oof for a in artifacts},
            sales_val_df=ctx.sales_val_df,
            best_single_wrmsse=float("inf"),
            day_wm_yr_wk=build_feature_store(ctx).day_wm_yr_wk,
            baseline_oof=load_oof_artifact("E00", ctx.oof_shape, paths).oof,
            **matrices,
            **shared,
        )
    else:
        raise ValueError(f"Unsupported experiment: {exp_id}")

    gc.collect()
    logged = pd.read_csv(paths.reports_dir / "experiments.csv").set_index("exp_id").loc[exp_id]
    return {
        "exp_id": exp_id,
        "train_time_sec": round(float(result["train_time_sec"]), 1),
        "peak_ram_mb": round(peak_ram_mb(), 0),
        "wrmsse_retrained": round(float(result["val_wrmsse_mean"]), 6),
        "wrmsse_logged": round(float(logged["val_wrmsse_mean"]), 6),
        "fold_times_sec": json.dumps([round(t, 1) for t in result.get("fold_times_sec", [])]),
        "best_iterations": json.dumps(result.get("fold_best_iterations", [])),
        **describe_machine(),
        "measured_on": datetime.date.today().isoformat(),
    }


def time_calls(call: Callable[[], Any], repeats: int, warmup: int = 5) -> tuple[float, float]:
    """Gọi lặp lại và trả về `(p50, p95)` tính bằng mili-giây, bỏ các lần khởi động."""
    for _ in range(warmup):
        call()
    elapsed = np.empty(repeats)
    for i in range(repeats):
        start = time.perf_counter_ns()
        call()
        elapsed[i] = (time.perf_counter_ns() - start) / 1e6
    return float(np.percentile(elapsed, 50)), float(np.percentile(elapsed, 95))


def _build_predictors(
    ctx: Stage5Context, paths: M5Paths
) -> dict[str, tuple[np.ndarray, Callable[[np.ndarray, int], np.ndarray]]]:
    """Trả về `exp_id -> (ma trận đầu vào, hàm dự báo(rows, số luồng))` cho fold đo."""
    split = ctx.fold_splits[BENCHMARK_FOLD]
    e01_builder = E01FeatureBuilder(
        ctx.sales_val_df, ctx.calendar_df, ctx.price_mat, ctx.day_cols
    )
    e01_builder.fit_fold_vocab(split["train_idx"])
    x_e01 = np.asarray(e01_builder.build_matrix(split["val_idx"]))
    x_full = build_validation_features(build_feature_store(ctx), ctx, BENCHMARK_FOLD).to_numpy()

    e01 = lgb.Booster(model_file=str(paths.models_dir / f"e01_lgbm_fold_{BENCHMARK_FOLD}.txt"))
    e09 = lgb.Booster(model_file=str(paths.models_dir / f"e09_lgbm_fold_{BENCHMARK_FOLD}.txt"))
    e08 = load_e08_booster(BENCHMARK_FOLD, paths)
    weights = load_oof_artifact("E10", ctx.oof_shape, paths).meta["consensus_weights"]
    w08, w09 = float(weights["E08_xgboost"]), float(weights["E09_lightgbm_tuned"])

    def predict_e08(rows: np.ndarray, threads: int) -> np.ndarray:
        e08.set_param({"nthread": threads})
        return np.maximum(e08.predict(xgb.DMatrix(rows, nthread=threads)), 0.0)

    def predict_e09(rows: np.ndarray, threads: int) -> np.ndarray:
        return np.maximum(e09.predict(rows, num_threads=threads), 0.0)

    return {
        "E01": (x_e01, lambda r, t: np.maximum(e01.predict(r, num_threads=t), 0.0)),
        "E08": (x_full, predict_e08),
        "E09": (x_full, predict_e09),
        # Hệ số ngành hàng của `E10` chỉ là một phép nhân nên không đáng kể về thời gian.
        "E10": (x_full, lambda r, t: w08 * predict_e08(r, t) + w09 * predict_e09(r, t)),
    }


def run_inference_benchmark(
    repeats: int = 300, prep_repeats: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đo dự báo 1 SKU × 28 ngày (1 luồng), toàn bộ SKU (mọi luồng) và bước chuẩn bị khi mở app."""
    paths = M5Paths.from_root()
    machine = {**describe_machine(), "measured_on": datetime.date.today().isoformat()}

    prep: dict[str, list[float]] = {"load_data": [], "build_features": [], "load_model_e08": []}
    for _ in range(prep_repeats):
        start = time.perf_counter()
        ctx = load_stage5_context(paths)
        loaded = time.perf_counter()
        build_validation_features(build_feature_store(ctx), ctx, BENCHMARK_FOLD)
        built = time.perf_counter()
        load_e08_booster(BENCHMARK_FOLD, paths)
        prep["load_data"].append(loaded - start)
        prep["build_features"].append(built - loaded)
        prep["load_model_e08"].append(time.perf_counter() - built)
        gc.collect()
    prep_rows = [
        {
            "step": step,
            "median_sec": round(float(np.median(v)), 3),
            "min_sec": round(min(v), 3),
            "max_sec": round(max(v), 3),
            "repeats": len(v),
            **machine,
        }
        for step, v in prep.items()
    ]

    _, n_series, horizon = ctx.oof_shape
    val_idx = ctx.fold_splits[BENCHMARK_FOLD]["val_idx"]
    meta = ctx.sales_val_df
    sku = int(np.flatnonzero((meta["store_id"] == "CA_1") & (meta["item_id"] == "FOODS_3_090"))[0])
    rows_of_sku = np.arange(horizon) * n_series + sku

    history = ctx.sales_mat[:, : val_idx[0]]
    naive_one = time_calls(lambda: np.tile(history[sku, -7:], horizon // 7), repeats)
    naive_all = time_calls(lambda: np.tile(history[:, -7:], (1, horizon // 7)), 10)
    rows = [{"exp_id": "E00", "one": naive_one, "all": naive_all, "diff": np.nan}]

    all_threads = os.cpu_count() or 1
    for exp_id, (features, predict) in _build_predictors(ctx, paths).items():
        one_sku = features[rows_of_sku]
        one = time_calls(lambda p=predict, x=one_sku: p(x, 1), repeats)
        full = time_calls(lambda p=predict, x=features: p(x, all_threads), 10, warmup=1)
        diff = np.nan
        if exp_id != "E10":
            # Đối chiếu với OOF đã lưu để chắc chắn đang đo đúng mô hình và đúng đặc trưng.
            pred = predict(features, all_threads).reshape(horizon, n_series).T
            saved = load_oof_artifact(exp_id, ctx.oof_shape, paths).oof[BENCHMARK_FOLD]
            if exp_id != "E01":
                pred = apply_causal_release_zero_mask(pred, ctx.price_mat[:, val_idx])
                saved = apply_causal_release_zero_mask(saved, ctx.price_mat[:, val_idx])
            diff = float(np.abs(pred - saved).max())
        rows.append({"exp_id": exp_id, "one": one, "all": full, "diff": diff})

    table = [
        {
            "exp_id": r["exp_id"],
            "one_sku_28d_p50_ms": round(r["one"][0], 4),
            "one_sku_28d_p95_ms": round(r["one"][1], 4),
            "one_sku_threads": 1,
            "all_sku_28d_p50_ms": round(r["all"][0], 1),
            "all_sku_28d_p95_ms": round(r["all"][1], 1),
            "n_sku": n_series,
            "max_abs_diff_vs_saved_oof": r["diff"],
            "repeats": repeats,
            **machine,
        }
        for r in rows
    ]
    return pd.DataFrame(table), pd.DataFrame(prep_rows)


def upsert_row(path: Path, row: dict[str, Any]) -> None:
    """Ghi hoặc thay dòng cùng `exp_id` trong bảng CSV."""
    frame = pd.DataFrame([row])
    if path.is_file():
        old = pd.read_csv(path)
        frame = pd.concat([old[old["exp_id"] != row["exp_id"]], frame], ignore_index=True)
    frame.sort_values("exp_id").to_csv(path, index=False)


def main(argv: Sequence[str] | None = None) -> int:
    """Chạy một phép đo huấn luyện hoặc toàn bộ phép đo suy luận."""
    parser = argparse.ArgumentParser(prog="python -m m5_forecasting.benchmark")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", choices=TRAINABLE, help="Retrain one experiment on CPU.")
    group.add_argument("--inference", action="store_true", help="Measure inference latency.")
    parser.add_argument("--work-dir", type=Path, help="Keep temporary models and checkpoints here.")
    args = parser.parse_args(argv)

    results_dir = M5Paths.from_root().reports_dir / RESULTS_DIR_NAME
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.inference:
        inference, preparation = run_inference_benchmark()
        inference.to_csv(results_dir / INFERENCE_REPORT_NAME, index=False)
        preparation.to_csv(results_dir / PREPARATION_REPORT_NAME, index=False)
        print(inference.iloc[:, :8].to_string(index=False))
        print(preparation.iloc[:, :5].to_string(index=False))
        return 0

    with tempfile.TemporaryDirectory(prefix="m5_benchmark_") as tmp:
        row = run_training_benchmark(args.train, args.work_dir or Path(tmp))
    upsert_row(results_dir / TRAIN_REPORT_NAME, row)
    print(json.dumps(row, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

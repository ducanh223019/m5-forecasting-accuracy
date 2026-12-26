"""`E08-W`: E08 với một mô hình riêng cho từng tuần dự báo.

Tuần `k` (ngày `7k-6..7k` của kỳ dự báo) dùng lịch sử bán trễ `7k` ngày thay vì 28 ngày. Tuần 4
trùng cấu hình `E08` nên lấy luôn dự báo `E08` đã lưu. Đặc trưng, tham số và số cây ở mỗi fold giữ
nguyên như `E08`, nên khác biệt chỉ đến từ độ trễ.

Chạy: ``python -m m5_forecasting.weekly`` (tự dùng GPU nếu có, không thì CPU). Kết quả nằm ở
``reports/weekly_E08/``.
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from m5_forecasting.config import M5Paths
from m5_forecasting.report_e08 import build_percentage_tables, build_trend_table
from m5_forecasting.stage5 import (
    Stage5Context,
    load_oof_artifact,
    load_stage5_context,
    score_oof,
)
from m5_forecasting.train import (
    Stage4FeatureSpec,
    Stage4FeatureStore,
    apply_causal_release_zero_mask,
    compute_causal_lag_rolling_2d,
)

OUTPUT_DIR_NAME = "weekly_E08"
ROLLING_WINDOWS = (7, 14, 28, 56)
SPEC = Stage4FeatureSpec(
    filter_structural_zeros=True, use_lag_rolling=True, use_price_snap_interactions=True
)
# Trùng `stage4.xgboost` trong `configs/stage4.yaml` và `run_xgboost_experiment`; `device` được chọn
# lúc chạy bằng `resolve_xgb_device()`.
XGB_PARAMS: dict[str, Any] = {
    "objective": "reg:tweedie",
    "tweedie_variance_power": 1.1,
    "eval_metric": "rmse",
    "tree_method": "hist",
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 50.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "max_bin": 256,
    "seed": 42,
}
CHUNK_ROWS = 5_000_000


def resolve_xgb_device() -> str:
    """Trả về `"cuda"` nếu XGBoost thật sự chạy được trên GPU, ngược lại `"cpu"`.

    Huấn luyện thử một cây rồi đọc thiết bị XGBoost đã dùng: bản build có CUDA trên máy không có GPU
    tự lùi về CPU, còn bản build khác có thể báo lỗi. Cả hai trường hợp đều trả `"cpu"`.
    """
    data = np.arange(32, dtype=np.float32).reshape(16, 2)
    params = {"device": "cuda", "tree_method": "hist", "verbosity": 0}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe = xgb.train(params, xgb.QuantileDMatrix(data, data[:, 0]), num_boost_round=1)
        used = json.loads(probe.save_config())["learner"]["generic_param"]["device"]
    except xgb.core.XGBoostError:
        return "cpu"
    return "cuda" if str(used).startswith("cuda") else "cpu"


class _Chunks(xgb.DataIter):
    """Đưa dữ liệu vào `QuantileDMatrix` theo khối, giống `E08`."""

    def __init__(self, features: np.ndarray, target: np.ndarray) -> None:
        self._features, self._target, self._pos = features, target, 0
        super().__init__()

    def next(self, input_data: Any) -> int:
        if self._pos >= len(self._features):
            return 0
        end = self._pos + CHUNK_ROWS
        input_data(data=self._features[self._pos : end], label=self._target[self._pos : end])
        self._pos = end
        return 1

    def reset(self) -> None:
        self._pos = 0


def shifted_lags(shift: int) -> tuple[int, ...]:
    """Bốn lag cách nhau như `E08` (28, 35, 42, 56) nhưng bắt đầu từ `shift`."""
    return (shift, shift + 7, shift + 14, shift + 28)


def build_store(ctx: Stage5Context, shift: int) -> Stage4FeatureStore:
    return Stage4FeatureStore(
        ctx.sales_val_df,
        ctx.calendar_df,
        ctx.sales_mat,
        ctx.price_mat,
        ctx.day_cols,
        lags=shifted_lags(shift),
        min_lag=shift,
        rolling_windows=ROLLING_WINDOWS,
    )


def check_no_leakage(ctx: Stage5Context, shift: int) -> None:
    """Đổi toàn bộ doanh số trong kỳ dự báo, đặc trưng của tuần đó phải giữ nguyên."""
    rng = np.random.default_rng(0)
    sales = ctx.sales_mat[::10]
    week = shift // 7
    for split in ctx.fold_splits:
        start = split["val_idx"][0]
        target_days = split["val_idx"][7 * (week - 1) : 7 * week]
        changed = sales.copy()
        changed[:, start:] = rng.integers(0, 500, changed[:, start:].shape)
        kwargs = {
            "lags": shifted_lags(shift),
            "min_lag": shift,
            "rolling_windows": ROLLING_WINDOWS,
        }
        before = compute_causal_lag_rolling_2d(sales, **kwargs)
        after = compute_causal_lag_rolling_2d(changed, **kwargs)
        for name in before:
            np.testing.assert_array_equal(
                before[name][:, target_days], after[name][:, target_days], err_msg=name
            )


def train_predict(
    ctx: Stage5Context,
    store: Stage4FeatureStore,
    fold_pos: int,
    days: slice,
    rounds: int,
    device: str,
) -> np.ndarray:
    """Train trên quá khứ của fold và dự báo các ngày `days` của kỳ kiểm định."""
    split = ctx.fold_splits[fold_pos]
    target_idx = split["val_idx"][days]
    mats = store.build_fold_matrices(split["train_idx"], target_idx, SPEC)
    features_va = mats.pop("X_va")
    dtrain = xgb.QuantileDMatrix(
        _Chunks(mats.pop("X_tr"), mats.pop("y_tr")), max_bin=XGB_PARAMS["max_bin"]
    )
    gc.collect()
    booster = xgb.train({**XGB_PARAMS, "device": device}, dtrain, num_boost_round=rounds)
    raw = booster.predict(xgb.DMatrix(features_va))
    pred = np.clip(raw, 0.0, None).reshape(len(target_idx), store.n_series).T
    return apply_causal_release_zero_mask(pred, ctx.price_mat[:, target_idx]).astype(np.float32)


def compare(ctx: Stage5Context, base: np.ndarray, weekly: np.ndarray) -> dict[str, pd.DataFrame]:
    """Bảng so sánh `E08` và `E08-W` trên cùng 5 fold."""
    truth = np.stack([ctx.sales_mat[:, s["val_idx"]] for s in ctx.fold_splits]).astype(np.float64)
    preds = {"E08": base.astype(np.float64), "E08-W": weekly.astype(np.float64)}
    scores = []
    for model, pred in preds.items():
        folds, levels = score_oof(pred, ctx)
        scores.append(
            {"model": model, "wrmsse_mean": folds.mean(), "wrmsse_std": folds.std()}
            | {f"fold_{i}": v for i, v in enumerate(folds)}
            | {f"level_{i}": v for i, v in enumerate(levels.mean(axis=0), start=1)}
        )
    tables = build_percentage_tables(truth, preds, ctx)
    trend = []
    for model, pred in preds.items():
        table = build_trend_table(truth, pred, ctx).drop(columns=["bias_ma28", "wape_ma28"])
        table.columns = [c.replace("_e08", "") for c in table.columns]
        trend.append(table.assign(model=model))
    return {
        "wrmsse": pd.DataFrame(scores),
        "do_lech_theo_xu_huong": pd.concat(trend, ignore_index=True),
        **tables,
    }


def main() -> int:
    paths = M5Paths.from_root()
    out_dir = paths.reports_dir / OUTPUT_DIR_NAME
    part_dir = out_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_xgb_device()
    print(f"xgboost device: {device}", flush=True)

    ctx = load_stage5_context(paths)
    base = load_oof_artifact("E08", ctx.oof_shape, paths)
    rounds = [int(v) for v in base.meta["fold_best_iterations"]]
    weekly = base.oof.astype(np.float32).copy()

    for shift in (7, 14, 21, 28):
        check_no_leakage(ctx, shift)
    print("leakage check passed for shifts 7, 14, 21, 28", flush=True)

    # Dựng lại E08 ở fold 4, tuần 4 để biết pipeline và máy này lệch bao nhiêu so với bản đã lưu.
    check_path = out_dir / "kiem_tra_tai_lap.json"
    if not check_path.is_file():
        again = train_predict(ctx, build_store(ctx, 28), 4, slice(21, 28), rounds[4], device)
        saved = base.oof[4][:, 21:28]
        result = {
            "mean_abs_diff": float(np.abs(again - saved).mean()),
            "max_abs_diff": float(np.abs(again - saved).max()),
            "mean_saved": float(saved.mean()),
            "total_ratio": float(again.sum() / saved.sum()),
        }
        check_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("reproduction check:", check_path.read_text(encoding="utf-8"), flush=True)

    for week in (1, 2, 3):
        store = None
        days = slice(7 * (week - 1), 7 * week)
        for fold in range(len(ctx.fold_splits)):
            part = part_dir / f"week{week}_fold{fold}.npy"
            if not part.is_file():
                started = time.perf_counter()
                store = store or build_store(ctx, 7 * week)
                np.save(part, train_predict(ctx, store, fold, days, rounds[fold], device))
                print(
                    f"week {week} fold {fold}: {rounds[fold]} trees, "
                    f"{time.perf_counter() - started:.0f}s",
                    flush=True,
                )
            weekly[fold][:, days] = np.load(part)
        del store
        gc.collect()

    np.save(out_dir / "e08w_oof_preds.npy", weekly)
    tables = compare(ctx, base.oof, weekly)
    for name, table in tables.items():
        table.round(5).to_csv(out_dir / f"{name}.csv", index=False)
    print(tables["wrmsse"][["model", "wrmsse_mean", "wrmsse_std"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

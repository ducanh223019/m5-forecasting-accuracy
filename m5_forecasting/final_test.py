"""Bước S6: khóa cấu hình `E08`, huấn luyện đến `d_1913` và mở tập Test đúng một lần.

Ba lệnh, chạy theo thứ tự (``python -m m5_forecasting.final_test <lệnh>``):

- ``rehearse``: dựng lại dự báo và điểm fold 4 của `E08` bằng đúng đường chạy sẽ dùng cho Test.
- ``lock``: huấn luyện mô hình cuối, dự báo `d_1914..d_1941` và ghi mã băm. Không đọc nhãn Test.
- ``open``: kiểm mã băm, đọc nhãn Test và chấm. Đã có kết quả thì từ chối chạy lại.

Mọi kết quả nằm ở ``reports/final_E08/``. `run_evaluation()` trong `evaluate.py` chỉ chấm
OOF; đây là đường duy nhất đọc nhãn Test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from m5_forecasting.benchmark import peak_ram_mb, time_calls
from m5_forecasting.config import M5Paths
from m5_forecasting.evaluate import cluster_bootstrap_weighted_diff
from m5_forecasting.report_e08 import build_percentage_tables, build_trend_table
from m5_forecasting.stage5 import (
    Stage5Context,
    _precompute_fold_wrmsse_context,
    bottom_level_scores,
    load_oof_artifact,
    score_oof,
)
from m5_forecasting.train import (
    M5HierarchyMatrixEvaluator,
    Stage4FeatureStore,
    apply_causal_release_zero_mask,
    build_price_matrix,
)
from m5_forecasting.weekly import SPEC, XGB_PARAMS, _Chunks

OUTPUT_DIR_NAME = "final_E08"
HORIZON = 28
TRAIN_END = 1913
TEST_END = TRAIN_END + HORIZON
FINAL_PARAMS = {**XGB_PARAMS, "device": "cpu"}


def output_dir(paths: M5Paths):
    directory = paths.reports_dir / OUTPUT_DIR_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(paths: M5Paths, end: int) -> dict[str, Any]:
    """Doanh số đến `end`, lịch và giá đến `end + 28`. 28 cột doanh số sau `end` là số 0 giả."""
    raw = paths.raw_data_dir
    calendar = pd.read_csv(raw / "calendar.csv")
    prices = pd.read_csv(raw / "sell_prices.csv")
    sales = pd.read_csv(raw / "sales_train_validation.csv")
    day_cols = [f"d_{day}" for day in range(1, end + HORIZON + 1)]
    known = sales[day_cols[:end]].to_numpy(dtype=np.float32)
    ids = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]]
    return {
        "ids": ids,
        "calendar": calendar,
        "day_cols": day_cols,
        "sales": np.concatenate([known, np.zeros((len(ids), HORIZON), np.float32)], axis=1),
        "prices": build_price_matrix(ids, calendar, prices, day_cols),
    }


def feature_matrices(data: dict[str, Any], end: int) -> dict[str, Any]:
    """Ma trận train (`d_1..d_end`) và dự báo (28 ngày kế tiếp) bằng bộ dựng đặc trưng của `E08`."""
    store = Stage4FeatureStore(
        data["ids"],
        data["calendar"],
        data["sales"],
        data["prices"],
        data["day_cols"],
        rolling_windows=(7, 14, 28, 56),
    )
    return store.build_fold_matrices(np.arange(end), np.arange(end, end + HORIZON), SPEC)


def predict_window(
    booster: xgb.Booster, features: np.ndarray, data: dict[str, Any], end: int, rounds: int
) -> np.ndarray:
    raw = booster.predict(xgb.DMatrix(features), iteration_range=(0, rounds))
    pred = np.clip(raw, 0.0, None).reshape(HORIZON, -1).T
    mask_prices = data["prices"][:, end : end + HORIZON]
    return apply_causal_release_zero_mask(pred, mask_prices).astype(np.float32)


def baselines(sales: np.ndarray, end: int) -> dict[str, np.ndarray]:
    last_week = sales[:, end - 7 : end]
    mean_28 = sales[:, end - HORIZON : end].mean(axis=1, dtype=np.float64)
    return {
        "E00": np.tile(last_week, 4).astype(np.float32),
        "MA28": np.repeat(mean_28[:, None], HORIZON, axis=1).astype(np.float32),
    }


def window_context(data: dict[str, Any], end: int, sales: np.ndarray) -> Stage5Context:
    """Ngữ cảnh chấm điểm cho một cửa sổ `end+1..end+28`; `sales` phải chứa doanh số thật."""
    split = {
        "fold": 0,
        "train_idx": np.arange(end),
        "val_idx": np.arange(end, end + HORIZON),
        "val_days": list(range(end + 1, end + HORIZON + 1)),
    }
    evaluator = M5HierarchyMatrixEvaluator(data["ids"])
    price_mat = data["prices"][:, : end + HORIZON]
    contexts = _precompute_fold_wrmsse_context(evaluator, sales, price_mat, [split], HORIZON)
    return Stage5Context(
        sales_val_df=data["ids"],
        calendar_df=data["calendar"],
        sales_mat=sales,
        price_mat=price_mat,
        day_cols=data["day_cols"][: end + HORIZON],
        fold_splits=[split],
        evaluator=evaluator,
        fold_contexts=contexts,
    )


def score_window(ctx: Stage5Context, preds: dict[str, np.ndarray]) -> dict[str, Any]:
    """WRMSSE 12 cấp, sai số phần trăm và so cặp `E08` với từng mốc trên một cửa sổ 28 ngày."""
    end = int(ctx.fold_splits[0]["val_idx"][0])
    truth = ctx.sales_mat[:, end : end + HORIZON][None].astype(np.float64)
    stacked = {name: pred[None].astype(np.float64) for name, pred in preds.items()}
    scores, bottom = [], {}
    for name, pred in stacked.items():
        total, levels = score_oof(pred, ctx)
        scores.append(
            {"model": name, "wrmsse": total[0]}
            | {f"level_{i}": v for i, v in enumerate(levels[0], start=1)}
        )
        bottom[name], weights = bottom_level_scores(pred, ctx)

    items = ctx.sales_val_df["item_id"].astype(str).to_numpy()
    zeros = np.zeros_like(bottom["E08"]).ravel()
    point, low, high = cluster_bootstrap_weighted_diff(
        bottom["E08"].ravel(), zeros, weights.ravel(), items
    )
    comparisons = [{"so_sanh": "E08 cấp 12", "hieu": point, "ci_low": low, "ci_high": high}]
    for other in (name for name in preds if name != "E08"):
        point, low, high = cluster_bootstrap_weighted_diff(
            bottom["E08"].ravel(), bottom[other].ravel(), weights.ravel(), items
        )
        comparisons.append(
            {"so_sanh": f"E08 - {other} cấp 12", "hieu": point, "ci_low": low, "ci_high": high}
        )
    trend = build_trend_table(truth, stacked["E08"], ctx)
    return {
        "wrmsse": pd.DataFrame(scores),
        "khoang_tin_cay": pd.DataFrame(comparisons),
        "do_lech_theo_xu_huong": trend.drop(columns=["bias_e08_fold_0"]),
        **build_percentage_tables(truth, stacked, ctx),
    }


def rehearse(paths: M5Paths) -> None:
    """Fold 4 đi qua đúng đường dựng đặc trưng, dự báo và chấm điểm của bước `open`."""
    end = TRAIN_END - HORIZON
    data = load_inputs(paths, end)
    matrices = feature_matrices(data, end)
    features = matrices["X_va"]
    del matrices
    gc.collect()

    shape = (5, len(data["ids"]), HORIZON)
    saved = load_oof_artifact("E08", shape, paths)
    booster = xgb.Booster()
    booster.load_model(paths.models_dir / "e08_xgboost_fold_4.ubj")
    rounds = int(saved.meta["fold_best_iterations"][4])
    pred = predict_window(booster, features, data, end, rounds)
    difference = float(np.abs(pred - saved.oof[4]).max())

    sales = load_inputs(paths, TRAIN_END)["sales"][:, : end + HORIZON]
    ctx = window_context(data, end, sales)
    tables = score_window(ctx, {"E08": pred, **baselines(data["sales"], end)})
    score = float(tables["wrmsse"].set_index("model").loc["E08", "wrmsse"])
    expected = float(saved.meta["fold_wrmsse"][4])
    print(f"max |pred - saved OOF| = {difference:.2e}")
    print(f"WRMSSE fold 4 = {score:.6f} (saved: {expected:.6f})")
    if difference > 1e-3 or abs(score - expected) > 1e-4:
        raise SystemExit("REHEARSAL FAILED: do not open the Test set.")
    print("rehearsal passed")


def lock(paths: M5Paths) -> None:
    """Huấn luyện mô hình cuối và đóng băng dự báo Test trước khi đọc nhãn."""
    out = output_dir(paths)
    lock_path = out / "khoa_cau_hinh.json"
    if lock_path.exists():
        raise SystemExit(f"{lock_path} already exists; the configuration is locked.")

    meta = json.loads((paths.models_dir / "e08_xgboost_meta.json").read_text(encoding="utf-8"))
    rounds = int(np.median(meta["fold_best_iterations"]))

    started = time.perf_counter()
    data = load_inputs(paths, TRAIN_END)
    matrices = feature_matrices(data, TRAIN_END)
    feature_names = matrices["feature_names"]
    if list(feature_names) != list(meta["feature_names"]):
        raise SystemExit("Feature list differs from the cross-validated E08.")
    features = matrices.pop("X_va")
    n_train = matrices["n_train_rows"]
    dtrain = xgb.QuantileDMatrix(
        _Chunks(matrices.pop("X_tr"), matrices.pop("y_tr")), max_bin=FINAL_PARAMS["max_bin"]
    )
    del matrices
    gc.collect()
    booster = xgb.train(FINAL_PARAMS, dtrain, num_boost_round=rounds)
    train_seconds = time.perf_counter() - started
    del dtrain
    gc.collect()

    model_path = out / "e08_final.ubj"
    booster.save_model(model_path)
    np.save(out / "features_test.npy", features)
    preds = {
        "E08": predict_window(booster, features, data, TRAIN_END, rounds),
        **baselines(data["sales"], TRAIN_END),
    }
    pred_path = out / "du_bao_test.npz"
    np.savez_compressed(pred_path, **preds)

    one_series = features[:: len(data["ids"])]
    p50, p95 = time_calls(lambda: booster.predict(xgb.DMatrix(one_series)), repeats=200)

    last = data["sales"][:, TRAIN_END - HORIZON : TRAIN_END]
    sanity = {
        "predicted_units": float(preds["E08"].sum()),
        "units_last_28_days": float(last.sum()),
        "min": float(preds["E08"].min()),
        "max": float(preds["E08"].max()),
        "finite": bool(np.isfinite(preds["E08"]).all()),
    }
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=paths.root, capture_output=True, text=True, check=True
    ).stdout.strip()
    record = {
        "locked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "exp_id": "E08",
        "params": FINAL_PARAMS,
        "num_boost_round": rounds,
        "rounds_rule": "median of the 5 fold best iterations",
        "train_days": f"d_1..d_{TRAIN_END}",
        "test_days": f"d_{TRAIN_END + 1}..d_{TEST_END}",
        "n_train_rows": int(n_train),
        "feature_names": list(feature_names),
        "git_head": commit,
        "sha256": {
            "model": sha256(model_path),
            "predictions": sha256(pred_path),
            "final_test.py": sha256(paths.root / "m5_forecasting" / "final_test.py"),
            "train.py": sha256(paths.root / "m5_forecasting" / "train.py"),
        },
        "satisficing": {
            "train_time_sec": round(train_seconds, 1),
            "peak_ram_mb": round(peak_ram_mb(), 1),
            "latency_one_series_28d_ms_p50": round(p50, 3),
            "latency_one_series_28d_ms_p95": round(p95, 3),
        },
        "prediction_sanity": sanity,
    }
    lock_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("num_boost_round", "satisficing")}, indent=2))
    print(json.dumps(sanity, indent=2))


def open_test(paths: M5Paths) -> None:
    """Đọc nhãn `d_1914..d_1941` và chấm dự báo đã khóa. Chỉ chạy được một lần."""
    out = output_dir(paths)
    lock_path, result_path = out / "khoa_cau_hinh.json", out / "ket_qua_test.json"
    if result_path.exists():
        raise SystemExit(f"Test was already opened; see {result_path}. Refusing to run again.")
    record = json.loads(lock_path.read_text(encoding="utf-8"))
    pred_path = out / "du_bao_test.npz"
    if sha256(pred_path) != record["sha256"]["predictions"]:
        raise SystemExit("Predictions changed after locking.")
    if sha256(out / "e08_final.ubj") != record["sha256"]["model"]:
        raise SystemExit("Model changed after locking.")
    preds = dict(np.load(pred_path))
    data = load_inputs(paths, TRAIN_END)

    # Ghi dấu trước khi đọc nhãn để lần mở này không thể bị phủ nhận.
    marker = out / "test_da_mo.txt"
    with marker.open("a", encoding="utf-8") as handle:
        handle.write(f"{dt.datetime.now().astimezone().isoformat(timespec='seconds')}\n")

    test_cols = [f"d_{day}" for day in range(TRAIN_END + 1, TEST_END + 1)]
    labels = pd.read_csv(paths.raw_data_dir / "sales_train_evaluation.csv")
    keys = ["item_id", "store_id"]
    aligned = data["ids"][keys].merge(labels, on=keys, how="left", validate="one_to_one")
    check = aligned[data["day_cols"][:TRAIN_END]].to_numpy(dtype=np.float32)
    if not np.array_equal(check, data["sales"][:, :TRAIN_END]):
        raise SystemExit("History in the evaluation file does not match the training data.")
    sales = data["sales"].copy()
    sales[:, TRAIN_END:] = aligned[test_cols].to_numpy(dtype=np.float32)

    ctx = window_context(data, TRAIN_END, sales)
    tables = score_window(ctx, preds)
    for name, table in tables.items():
        table.round(5).to_csv(out / f"test_{name}.csv", index=False)
    summary = tables["wrmsse"].set_index("model")["wrmsse"].round(6).to_dict()
    result = {
        "opened_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "wrmsse": summary,
        "sha256_predictions": record["sha256"]["predictions"],
        "satisficing": record["satisficing"],
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lock E08 and open the sealed Test set once.")
    parser.add_argument("command", choices=("rehearse", "lock", "open"))
    command = parser.parse_args(argv).command
    paths = M5Paths.from_root()
    {"rehearse": rehearse, "lock": lock, "open": open_test}[command](paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

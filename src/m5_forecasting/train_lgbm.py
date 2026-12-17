"""Bộ máy huấn luyện LightGBM 4.x theo kiến trúc PA 3 cho 10 cửa hàng với checkpoint theo từng cửa hàng và cô lập tiến trình con."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from m5_forecasting.config import (
    MemoryMonitor,
    get_memory_stats,
    get_repo_root,
    load_configs,
    resolve_work_paths,
)
from m5_forecasting.features import build_store_features
from m5_forecasting.metrics import WRMSSEEvaluator, make_store_wrmsse_feval
from m5_forecasting.prep import get_store_parquet_path, load_category_maps
from m5_forecasting.splits import (
    HORIZON_DAYS,
    SplitSpec,
    assert_temporal_boundaries,
    get_split,
)

NON_LGBM_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "tweedie_p_sweep",
        "early_stopping_rounds",
        "num_boost_round",
        "fold_only",
        "valid_sets",
        "use_frozen_iterations",
        "frozen_iterations_path",
    }
)


def _current_peak_rss_gb(monitor_peak_gb: float = 0.0) -> float:
    """Trả về mức đỉnh RSS (GB) của tiến trình trên Linux (VmHWM) và Windows (peak_wset)."""
    stats = get_memory_stats()
    peak_gb = max(float(stats.get("peak_rss_gb") or 0.0), float(monitor_peak_gb))
    try:
        import psutil

        mem_info = psutil.Process().memory_info()
        peak_wset = getattr(mem_info, "peak_wset", None)
        if peak_wset is not None:
            peak_gb = max(peak_gb, float(peak_wset) / (1024.0**3))
    except ImportError:
        pass
    return peak_gb


def _rel_posix(path: Path, root: Path) -> str:
    """Định dạng đường dẫn tương đối theo thư mục gốc repo dưới dạng chuỗi POSIX khả chuyển khi nằm trong root."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return Path(path).name


def validate_lgbm_feature_dtypes(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> None:
    """Kiểm tra kiểu dữ liệu đầu vào Arrow cho LightGBM 4.x để chặn pl.Categorical, pl.Float16 và lag_365."""
    if not feature_cols:
        raise ValueError("feature_cols không được để trống.")
    if "lag_365" in feature_cols:
        raise ValueError(
            "Đặc trưng bị cấm 'lag_365' xuất hiện trong feature_cols; hãy dùng 'lag_364'."
        )

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame thiếu các cột đặc trưng: {missing}")

    cat_set = set(cat_cols)
    feat_set = set(feature_cols)
    unknown_cats = [col for col in cat_cols if col not in feat_set]
    if unknown_cats:
        raise ValueError(f"cat_cols phải là tập con của feature_cols; cột thừa: {unknown_cats}")

    enum_dtype = getattr(pl, "Enum", None)
    allowed_dtypes = {pl.Int8, pl.Int16, pl.Int32, pl.Float32}

    for col in feature_cols:
        dtype = df.schema[col]
        if dtype == pl.Categorical or isinstance(dtype, pl.Categorical):
            raise TypeError(
                f"Cột pl.Categorical bị cấm {col!r} được truyền vào LightGBM; "
                "hãy mã hóa các cột phân loại sang pl.Int16/pl.Int8 qua category_maps.json trước."
            )
        if enum_dtype is not None and (dtype == enum_dtype or isinstance(dtype, enum_dtype)):
            raise TypeError(
                f"Cột pl.Enum bị cấm {col!r} được truyền vào LightGBM; hãy dùng pl.Int16/pl.Int8."
            )
        if dtype == pl.Float16:
            raise TypeError(f"Cột pl.Float16 bị cấm {col!r}; hãy dùng pl.Float32.")
        if dtype not in allowed_dtypes:
            raise TypeError(
                f"Cột đặc trưng {col!r} có kiểu dữ liệu không được phép {dtype!r}; "
                f"cần một trong các kiểu {allowed_dtypes}."
            )
        if col in cat_set and dtype not in (pl.Int8, pl.Int16):
            raise TypeError(
                f"Cột Categorical {col!r} phải có kiểu Int8 hoặc Int16, nhận được {dtype!r}."
            )


def make_lgbm_dataset(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    *,
    label_col: str | None = "sales",
    reference: lgb.Dataset | None = None,
    free_raw_data: bool = True,
) -> lgb.Dataset:
    """Kiểm tra schema Polars và tạo LightGBM 4.x Dataset qua đường nạp Arrow không chứa Categorical."""
    validate_lgbm_feature_dtypes(df, feature_cols, cat_cols)
    x_arrow = df.select(list(feature_cols)).to_arrow()
    label = df[label_col].to_numpy() if label_col is not None else None
    return lgb.Dataset(
        x_arrow,
        label=label,
        reference=reference,
        categorical_feature=list(cat_cols),
        free_raw_data=bool(free_raw_data),
    )


def build_lgbm_params(
    *,
    objective: str = "tweedie",
    tweedie_variance_power: float | None = 1.1,
    learning_rate: float | None = None,
    seed: int = 42,
    base_params: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Khởi tạo bộ tham số booster LightGBM 4.x sạch cho M2 (L2) hoặc M3 (Tweedie).

    Loại bỏ các khóa cấu hình không thuộc LightGBM (ví dụ: tweedie_p_sweep) và áp đặt
    các bất biến bắt buộc của PA 3: num_threads=-1, boost_from_average=True, seed,
    deterministic=True, metric='None'.
    """
    if base_params is None:
        lgbm_cfg = load_configs(repo_root=repo_root)["lgbm_params"]
        params = dict(lgbm_cfg.get("shared_invariants", {}))
        default_lr = float(lgbm_cfg.get("cv_sweep_tier", {}).get("learning_rate", 0.08))
    else:
        params = dict(base_params)
        default_lr = float(params.get("learning_rate", 0.08))

    if overrides:
        params.update(dict(overrides))

    for non_lgbm_key in NON_LGBM_CONFIG_KEYS:
        params.pop(non_lgbm_key, None)

    obj_norm = objective.strip().lower()
    if obj_norm in {"regression", "regression_l2", "l2", "mse", "m2"}:
        params["objective"] = "regression"
        params.pop("tweedie_variance_power", None)
    elif obj_norm in {"tweedie", "m3"}:
        params["objective"] = "tweedie"
        p_val = 1.1 if tweedie_variance_power is None else float(tweedie_variance_power)
        if not (1.0 < p_val < 2.0):
            raise ValueError(
                f"tweedie_variance_power phải thỏa mãn 1.0 < p < 2.0, nhận được {p_val}"
            )
        params["tweedie_variance_power"] = p_val
    else:
        raise ValueError(
            f"Không hỗ trợ objective {objective!r}; chỉ chấp nhận 'regression' (M2) hoặc 'tweedie' (M3)."
        )

    params["learning_rate"] = float(learning_rate) if learning_rate is not None else default_lr
    params["num_threads"] = -1
    params["boost_from_average"] = True
    params["seed"] = int(seed)
    params["deterministic"] = True
    params["metric"] = "None"
    params["verbose"] = -1
    return params


def validate_locked_test_policy(
    split: SplitSpec,
    *,
    store_id: str,
    use_early_stopping: bool | None = None,
    early_stopping_rounds: int | None = None,
    valid_sets: Sequence[Any] | None = None,
    num_boost_round: int | None = None,
    frozen_iterations: Mapping[str, int] | int | None = None,
) -> int | None:
    """Áp đặt quy tắc không rò rỉ dữ liệu cho Locked Test (không early stopping, valid_sets=None, số vòng lặp tường minh).

    Trả về số nguyên num_boost_round đã xác định khi split.is_locked_test là True,
    hoặc None đối với các split CV thông thường.
    """
    if not split.is_locked_test:
        return None

    if use_early_stopping is True:
        raise ValueError(
            f"Bảo vệ Locked Test ({split.name}): nghiêm cấm use_early_stopping=True "
            "khi split.is_locked_test là True."
        )
    if early_stopping_rounds is not None and int(early_stopping_rounds) > 0:
        raise ValueError(
            f"Bảo vệ Locked Test ({split.name}): nghiêm cấm early_stopping_rounds={early_stopping_rounds} "
            "khi split.is_locked_test là True."
        )
    if valid_sets is not None:
        raise ValueError(
            f"Bảo vệ Locked Test ({split.name}): nghiêm cấm truyền valid_sets "
            "khi split.is_locked_test là True; bắt buộc huấn luyện với valid_sets=None."
        )

    resolved_rounds: int | None = None
    if isinstance(frozen_iterations, Mapping):
        if store_id not in frozen_iterations:
            raise ValueError(
                f"Bảo vệ Locked Test ({split.name}): thiếu cửa hàng {store_id!r} trong "
                f"các khóa frozen_iterations {sorted(frozen_iterations.keys())}."
            )
        resolved_rounds = int(frozen_iterations[store_id])
    elif isinstance(frozen_iterations, int):
        resolved_rounds = int(frozen_iterations)
    elif num_boost_round is not None:
        resolved_rounds = int(num_boost_round)

    if resolved_rounds is None or resolved_rounds < 1:
        raise ValueError(
            f"Bảo vệ Locked Test ({split.name}): bắt buộc cung cấp num_boost_round hoặc "
            f"frozen_iterations nguyên dương tường minh cho cửa hàng {store_id!r}, nhận được {resolved_rounds!r}."
        )
    return resolved_rounds


def _matrix_to_prediction_df(ids: Sequence[str], preds: np.ndarray) -> pl.DataFrame:
    """Xây dựng DataFrame dự báo chuẩn (id, F1..FH) kiểu Float32 >= 0.0 và không có NaN/Inf."""
    arr = np.asarray(preds, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Yêu cầu ma trận dự báo 2D, nhận được shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Ma trận dự báo chứa giá trị NaN hoặc Inf.")
    arr = np.clip(arr, 0.0, None).astype(np.float32, copy=False)
    if len(ids) != arr.shape[0]:
        raise ValueError(f"Số lượng ID ({len(ids)}) != số dòng dự báo ({arr.shape[0]})")

    data: dict[str, Any] = {
        "id": pl.Series(name="id", values=[str(v) for v in ids], dtype=pl.String)
    }
    for h in range(arr.shape[1]):
        col = f"F{h + 1}"
        data[col] = pl.Series(name=col, values=arr[:, h], dtype=pl.Float32)
    return pl.DataFrame(data)


def validate_stitched_predictions(
    pred_df: pl.DataFrame,
    canonical_ids: Sequence[str] | None = None,
    horizon: int = HORIZON_DAYS,
) -> None:
    """Kiểm tra schema bảng dự báo, đúng thứ tự ID chuẩn, kiểu Float32, giá trị >= 0.0 và 0 NaN/Inf."""
    expected_cols = ["id", *[f"F{h + 1}" for h in range(horizon)]]
    if pred_df.columns != expected_cols:
        raise ValueError(
            f"Không khớp danh sách cột dự báo: nhận được {pred_df.columns[:5]}..., kỳ vọng {expected_cols[:5]}..."
        )
    if pred_df.schema["id"] != pl.String:
        raise TypeError(f"Cột 'id' phải có kiểu pl.String, nhận được {pred_df.schema['id']!r}")

    if canonical_ids is not None:
        expected_ids = [str(v) for v in canonical_ids]
        if pred_df.height != len(expected_ids):
            raise ValueError(
                f"Không khớp số dòng: pred_df có {pred_df.height}, kỳ vọng {len(expected_ids)}"
            )
        if pred_df["id"].to_list() != expected_ids:
            raise ValueError(
                "Thứ tự (order) cột 'id' dự báo không khớp với thứ tự chuẩn của sales_train_evaluation.csv."
            )

    for h in range(horizon):
        col = f"F{h + 1}"
        if pred_df.schema[col] != pl.Float32:
            raise TypeError(
                f"Cột dự báo {col!r} phải có kiểu pl.Float32, nhận được {pred_df.schema[col]!r}"
            )
        arr = pred_df[col].to_numpy()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Cột dự báo {col!r} chứa giá trị NaN hoặc Inf.")
        if np.any(arr < 0.0):
            raise ValueError(f"Cột dự báo {col!r} chứa giá trị âm (negative).")


def _derive_store_feval_inputs_from_feat_df(
    store_id: str,
    feat_df: pl.DataFrame,
    split: SplitSpec,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Tự suy xuất dự phòng store_meta_df, y_train_store, prices_weight_window và store_item_codes từ feat_df."""
    state_prefix = store_id.split("_")[0] if "_" in store_id else store_id
    items_df = feat_df.select(["id", "item_id_code", "dept_id_code", "cat_id_code"]).unique(
        subset=["id"], maintain_order=True
    )
    n_items = items_df.height
    store_item_codes = items_df["item_id_code"].to_numpy().astype(np.int16, copy=False)
    store_meta_df = pl.DataFrame(
        {
            "id": items_df["id"].cast(pl.String),
            "item_id": [f"ITEM_{int(c)}" for c in store_item_codes],
            "dept_id": [f"DEPT_{int(c)}" for c in items_df["dept_id_code"].to_list()],
            "cat_id": [f"CAT_{int(c)}" for c in items_df["cat_id_code"].to_list()],
            "store_id": [store_id] * n_items,
            "state_id": [state_prefix] * n_items,
            "item_id_code": items_df["item_id_code"].cast(pl.Int16),
        }
    )

    code_to_idx = {int(c): idx for idx, c in enumerate(store_item_codes)}
    t_train = split.train_end_d - split.train_start_d + 1
    y_train_store = np.zeros((n_items, t_train), dtype=np.float64)

    tr_sub = feat_df.filter(
        (pl.col("d") >= split.train_start_d) & (pl.col("d") <= split.train_end_d)
    ).select(["item_id_code", "d", "sales"])
    if tr_sub.height > 0:
        tr_codes = tr_sub["item_id_code"].to_numpy()
        tr_d = tr_sub["d"].to_numpy().astype(np.int64, copy=False) - int(split.train_start_d)
        tr_y = tr_sub["sales"].to_numpy().astype(np.float64, copy=False)
        tr_rows = np.array([code_to_idx[int(c)] for c in tr_codes], dtype=np.int64)
        y_train_store[tr_rows, tr_d] = tr_y

    w_len = split.weight_end_d - split.weight_start_d + 1
    prices_w = np.ones((n_items, w_len), dtype=np.float64)
    if "sell_price" in feat_df.columns:
        prices_w.fill(0.0)
        w_sub = feat_df.filter(
            (pl.col("d") >= split.weight_start_d) & (pl.col("d") <= split.weight_end_d)
        ).select(["item_id_code", "d", "sell_price"])
        if w_sub.height > 0:
            w_codes = w_sub["item_id_code"].to_numpy()
            w_d = w_sub["d"].to_numpy().astype(np.int64, copy=False) - int(split.weight_start_d)
            w_p = np.nan_to_num(
                w_sub["sell_price"].to_numpy().astype(np.float64, copy=False),
                nan=0.0,
            )
            w_rows = np.array([code_to_idx[int(c)] for c in w_codes], dtype=np.int64)
            prices_w[w_rows, w_d] = w_p

    return store_meta_df, y_train_store, prices_w, store_item_codes


def train_store_lgbm(
    store_id: str,
    feat_df: pl.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    split: SplitSpec,
    *,
    store_meta_df: pl.DataFrame | None = None,
    y_train_store: np.ndarray | None = None,
    prices_weight_window: np.ndarray | None = None,
    store_item_codes: Sequence[int] | np.ndarray | None = None,
    objective: str = "tweedie",
    tweedie_variance_power: float = 1.1,
    learning_rate: float | None = None,
    num_boost_round: int | None = None,
    frozen_iterations: Mapping[str, int] | int | None = None,
    use_early_stopping: bool | None = None,
    early_stopping_rounds: int | None = None,
    valid_sets: Sequence[Any] | None = None,
    log_evaluation_period: int = 100,
    seed: int = 42,
    lgbm_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Huấn luyện mô hình LightGBM 4.x cho một cửa hàng (M2 L2 hoặc M3 Tweedie) và dự báo F1..F28.

    Áp đặt Locked Test Guard (ném ValueError nếu truyền valid_sets hoặc early stopping khi
    split.is_locked_test là True), sử dụng hàm đánh giá Store WRMSSE 4 cấp (L3+L8+L9+L12)
    trên các split CV, dùng callbacks=[...] của LightGBM 4.x, bật free_raw_data=True trên
    dtrain và xuất dự báo Float32 >= 0.
    """
    t0 = time.perf_counter()
    monitor = MemoryMonitor().start()

    locked_rounds = validate_locked_test_policy(
        split,
        store_id=store_id,
        use_early_stopping=use_early_stopping,
        early_stopping_rounds=early_stopping_rounds,
        valid_sets=valid_sets,
        num_boost_round=num_boost_round,
        frozen_iterations=frozen_iterations,
    )

    validate_lgbm_feature_dtypes(feat_df, feature_cols, cat_cols)

    repo_root = get_repo_root()
    lgbm_cfg = load_configs(repo_root=repo_root)["lgbm_params"]
    cv_tier = lgbm_cfg.get("cv_sweep_tier", {})

    params = build_lgbm_params(
        objective=objective,
        tweedie_variance_power=tweedie_variance_power,
        learning_rate=learning_rate,
        seed=seed,
        base_params=lgbm_params,
        repo_root=repo_root,
    )

    if store_meta_df is None or y_train_store is None or prices_weight_window is None:
        d_meta, d_ytr, d_pw, d_codes = _derive_store_feval_inputs_from_feat_df(
            store_id=store_id,
            feat_df=feat_df,
            split=split,
        )
        if store_meta_df is None:
            store_meta_df = d_meta
        if y_train_store is None:
            y_train_store = d_ytr
        if prices_weight_window is None:
            prices_weight_window = d_pw
        if store_item_codes is None:
            store_item_codes = d_codes

    canonical_store_ids = store_meta_df["id"].cast(pl.String).to_list()
    if store_item_codes is None:
        if "item_id_code" in store_meta_df.columns:
            store_item_codes_arr = store_meta_df["item_id_code"].to_numpy().astype(np.int16)
        else:
            raise ValueError("Bắt buộc có store_item_codes hoặc cột store_meta_df['item_id_code'].")
    else:
        store_item_codes_arr = np.asarray(store_item_codes, dtype=np.int16)

    train_mask = (pl.col("d") >= split.train_start_d) & (pl.col("d") <= split.train_end_d)
    eval_mask = (pl.col("d") >= split.eval_start_d) & (pl.col("d") <= split.eval_end_d)

    train_d_stats = feat_df.filter(train_mask).select(
        [
            pl.len().alias("n_rows"),
            pl.col("d").min().alias("min_d"),
            pl.col("d").max().alias("max_d"),
        ]
    )
    n_train_rows = int(train_d_stats["n_rows"][0])
    if n_train_rows < 1:
        raise ValueError(f"Cửa hàng {store_id!r} có 0 dòng huấn luyện cho split {split.name!r}")

    eval_cols_needed = list(dict.fromkeys(["id", "item_id_code", "d", "sales", *feature_cols]))
    eval_df = feat_df.filter(eval_mask).select(eval_cols_needed)
    if eval_df.height < 1:
        raise ValueError(f"Cửa hàng {store_id!r} có 0 dòng đánh giá cho split {split.name!r}")

    assert_temporal_boundaries(
        split=split,
        train_d=[int(train_d_stats["min_d"][0]), int(train_d_stats["max_d"][0])],
        eval_d=[int(eval_df["d"].min()), int(eval_df["d"].max())],
    )

    n_eval_rows = int(eval_df.height)
    horizon = split.eval_end_d - split.eval_start_d + 1

    eval_item_codes = eval_df["item_id_code"].to_numpy()
    eval_days = eval_df["d"].to_numpy()
    eval_ids = eval_df["id"].cast(pl.String).to_list()
    x_eval_arrow = eval_df.select(list(feature_cols)).to_arrow()
    y_eval_labels = (
        None if split.is_locked_test else eval_df["sales"].to_numpy().astype(np.float32, copy=False)
    )
    del eval_df

    y_train_labels = (
        feat_df.filter(train_mask)
        .select("sales")["sales"]
        .to_numpy()
        .astype(np.float32, copy=False)
    )
    x_train_arrow = feat_df.filter(train_mask).select(list(feature_cols)).to_arrow()
    gc.collect()
    monitor.snapshot("before_lgb_dataset")

    dtrain = lgb.Dataset(
        x_train_arrow,
        label=y_train_labels,
        categorical_feature=list(cat_cols),
        free_raw_data=True,
    )

    evals_result: dict[str, dict[str, list[float]]] = {}
    t_train_start = time.perf_counter()

    if split.is_locked_test:
        assert locked_rounds is not None
        callbacks: list[Any] = []
        if log_evaluation_period and log_evaluation_period > 0:
            callbacks.append(lgb.log_evaluation(int(log_evaluation_period)))
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=int(locked_rounds),
            valid_sets=None,
            callbacks=callbacks,
        )
        best_iteration = int(locked_rounds)
        store_wrmsse: float | None = None
        dval = None
    else:
        resolved_rounds = (
            int(num_boost_round)
            if num_boost_round is not None
            else int(cv_tier.get("num_boost_round", 1500))
        )
        if resolved_rounds < 1:
            raise ValueError(f"num_boost_round phải >= 1, nhận được {resolved_rounds}")

        effective_use_es = True if use_early_stopping is None else bool(use_early_stopping)
        effective_es_rounds = (
            int(cv_tier.get("early_stopping_rounds", 50))
            if early_stopping_rounds is None
            else int(early_stopping_rounds)
        )

        feval = make_store_wrmsse_feval(
            store_meta_df=store_meta_df,
            y_train_store=y_train_store,
            prices_weight_window=prices_weight_window,
            y_val_true=y_eval_labels,
            horizon=horizon,
            val_days=eval_days,
            eval_start_d=split.eval_start_d,
            store_item_codes=store_item_codes_arr,
            val_item_codes=eval_item_codes,
        )
        dval = lgb.Dataset(
            x_eval_arrow,
            label=y_eval_labels,
            reference=dtrain,
            categorical_feature=list(cat_cols),
            free_raw_data=True,
        )
        active_valid_sets = list(valid_sets) if valid_sets is not None else [dval]
        active_valid_names = (
            [f"val_{i}" for i in range(len(active_valid_sets))]
            if len(active_valid_sets) != 1
            else ["val"]
        )

        callbacks = []
        if effective_use_es and effective_es_rounds > 0:
            callbacks.append(lgb.early_stopping(int(effective_es_rounds), verbose=False))
        callbacks.append(lgb.log_evaluation(int(log_evaluation_period)))
        callbacks.append(lgb.record_evaluation(evals_result))

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=resolved_rounds,
            valid_sets=active_valid_sets,
            valid_names=active_valid_names,
            feval=feval,
            callbacks=callbacks,
        )
        best_iteration = (
            int(booster.best_iteration)
            if booster.best_iteration and booster.best_iteration > 0
            else int(booster.current_iteration() or resolved_rounds)
        )

    train_sec = round(time.perf_counter() - t_train_start, 4)
    monitor.snapshot("after_lgb_train")

    del x_train_arrow, y_train_labels, dtrain
    if dval is not None:
        del dval
    gc.collect()

    raw_preds = np.asarray(
        booster.predict(x_eval_arrow, num_iteration=best_iteration),
        dtype=np.float64,
    ).ravel()
    del x_eval_arrow

    if not np.all(np.isfinite(raw_preds)):
        raise ValueError(f"LightGBM sinh ra dự báo thô không hữu hạn ở cửa hàng {store_id!r}")

    raw_neg_pred_rate = float(np.mean(raw_preds < 0.0)) if raw_preds.size > 0 else 0.0
    clipped_preds_f64 = np.clip(raw_preds, 0.0, None)

    if not split.is_locked_test:
        _, score_val, _ = feval(clipped_preds_f64, None)
        store_wrmsse = float(score_val)

    id_to_row = {item_id: idx for idx, item_id in enumerate(canonical_store_ids)}
    day_offsets = eval_days.astype(np.int64, copy=False) - int(split.eval_start_d)
    mapped_rows = np.array([id_to_row.get(item_id, -1) for item_id in eval_ids], dtype=np.int64)
    valid_off = (mapped_rows >= 0) & (day_offsets >= 0) & (day_offsets < horizon)

    pred_mat = np.zeros((len(canonical_store_ids), horizon), dtype=np.float32)
    pred_mat[mapped_rows[valid_off], day_offsets[valid_off]] = clipped_preds_f64[valid_off].astype(
        np.float32
    )
    pred_df = _matrix_to_prediction_df(canonical_store_ids, pred_mat)
    validate_stitched_predictions(pred_df, canonical_ids=canonical_store_ids, horizon=horizon)

    monitor.snapshot("end_train_store")
    total_sec = round(time.perf_counter() - t0, 4)

    return {
        "store_id": store_id,
        "split": split.name,
        "pred_df": pred_df,
        "booster": booster,
        "best_iteration": int(best_iteration),
        "store_wrmsse": store_wrmsse,
        "evals_result": evals_result,
        "params": params,
        "raw_neg_pred_rate": round(raw_neg_pred_rate, 6),
        "n_train_rows": n_train_rows,
        "n_eval_rows": n_eval_rows,
        "peak_rss_gb": round(_current_peak_rss_gb(monitor.peak_rss_gb), 4),
        "timings_sec": {
            "lgbm_train": train_sec,
            "total": total_sec,
        },
    }


def _build_prices_weight_window(
    meta_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    sell_prices_df: pl.DataFrame,
    weight_start_d: int,
    weight_end_d: int,
) -> np.ndarray:
    """Xây dựng ma trận sell_price cỡ (N_bottom, 28) căn chỉnh đúng thứ tự dòng của meta_df."""
    n_items = meta_df.height
    horizon = weight_end_d - weight_start_d + 1
    cal_w = (
        calendar_df.with_columns(
            pl.col("d").cast(pl.String).str.strip_prefix("d_").cast(pl.Int32).alias("d_int"),
            pl.col("wm_yr_wk").cast(pl.Int32),
        )
        .filter((pl.col("d_int") >= weight_start_d) & (pl.col("d_int") <= weight_end_d))
        .select(["d_int", "wm_yr_wk"])
        .sort("d_int")
    )
    items_idx = meta_df.with_row_index("_row_idx").select(["_row_idx", "store_id", "item_id"])
    joined = (
        items_idx.join(cal_w, how="cross")
        .join(
            sell_prices_df.with_columns(
                pl.col("wm_yr_wk").cast(pl.Int32),
                pl.col("sell_price").cast(pl.Float64),
            ),
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )
        .with_columns(pl.col("sell_price").fill_null(0.0))
        .sort(["_row_idx", "d_int"])
    )
    return joined["sell_price"].to_numpy().reshape(n_items, horizon)


def get_store_checkpoint_paths(
    outputs_dir: Path,
    exp_id: str,
    fold_name: str,
    store_id: str,
) -> tuple[Path, Path, Path]:
    """Trả về bộ đường dẫn checkpoint (store_pred_parquet, store_model_txt, store_meta_json)."""
    out = Path(outputs_dir)
    pred_pq = out / "predictions" / "stores" / f"{exp_id}_{fold_name}_{store_id}.parquet"
    model_txt = out / "models" / f"{exp_id}_{fold_name}_{store_id}.txt"
    meta_json = out / "models" / f"{exp_id}_{fold_name}_{store_id}_meta.json"
    return pred_pq, model_txt, meta_json


def stitch_store_predictions(
    outputs_dir: Path,
    exp_id: str,
    fold_name: str,
    stores: Sequence[str],
    canonical_ids: Sequence[str],
    horizon: int = HORIZON_DAYS,
) -> tuple[Path, pl.DataFrame]:
    """Ghép các checkpoint Parquet dự báo theo từng cửa hàng theo đúng thứ tự id chuẩn của sales_train_evaluation."""
    store_frames: list[pl.DataFrame] = []
    for store_id in stores:
        pred_pq, _, _ = get_store_checkpoint_paths(outputs_dir, exp_id, fold_name, store_id)
        if not pred_pq.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint dự báo của cửa hàng để ghép: {pred_pq}")
        store_frames.append(pl.read_parquet(pred_pq))

    combined = pl.concat(store_frames, how="vertical")
    canonical_list = [str(v) for v in canonical_ids]
    if combined.height != len(canonical_list):
        raise ValueError(
            f"Dự báo ghép theo cửa hàng có {combined.height} dòng, kỳ vọng {len(canonical_list)}"
        )

    order_df = pl.DataFrame(
        {"id": pl.Series(name="id", values=canonical_list, dtype=pl.String)}
    ).with_row_index("_row_order")
    stitched = order_df.join(combined, on="id", how="left").sort("_row_order").drop("_row_order")
    validate_stitched_predictions(stitched, canonical_ids=canonical_list, horizon=horizon)

    out_path = Path(outputs_dir) / "predictions" / f"{exp_id}_{fold_name}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stitched.write_parquet(out_path)
    return out_path, stitched


def _load_frozen_iterations(
    frozen_iterations: Mapping[str, int] | int | Path | None,
) -> dict[str, int] | int | None:
    if frozen_iterations is None or isinstance(frozen_iterations, int):
        return frozen_iterations
    if isinstance(frozen_iterations, Mapping):
        return {str(k): int(v) for k, v in frozen_iterations.items()}
    path = Path(frozen_iterations)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "stores" in payload and isinstance(payload["stores"], dict):
            return {str(k): int(v) for k, v in payload["stores"].items()}
        return {str(k): int(v) for k, v in payload.items() if isinstance(v, (int, float))}
    raise ValueError(f"Cấu trúc JSON của frozen_iterations không hợp lệ trong {path}")


def _normalize_store_list(
    stores: Sequence[str] | None,
    project_cfg: Mapping[str, Any],
) -> list[str]:
    if not stores:
        return [str(s) for s in project_cfg.get("stores", [])]
    normalized: list[str] = []
    seen: set[str] = set()
    for token in stores:
        for part in str(token).split(","):
            s_id = part.strip()
            if s_id and s_id not in seen:
                seen.add(s_id)
                normalized.append(s_id)
    return normalized


def run_pa3_lgbm(
    *,
    exp_id: str = "m3_tweedie",
    fold: str = "fold_2",
    split: SplitSpec | None = None,
    stores: Sequence[str] | None = None,
    objective: str = "tweedie",
    tweedie_variance_power: float = 1.1,
    learning_rate: float | None = None,
    num_boost_round: int | None = None,
    frozen_iterations: Mapping[str, int] | int | Path | None = None,
    use_early_stopping: bool | None = None,
    early_stopping_rounds: int | None = None,
    valid_sets: Sequence[Any] | None = None,
    log_evaluation_period: int = 100,
    feature_set: str = "full",
    horizon_shift: int = 28,
    ablation_flags: Mapping[str, bool] | None = None,
    seed: int = 42,
    resume: bool = True,
    isolate_stores: bool = False,
    single_store: str | None = None,
    stitch: bool | None = None,
    data_raw_dir: Path | None = None,
    data_processed_dir: Path | None = None,
    base_by_store_dir: Path | None = None,
    outputs_dir: Path | None = None,
    work_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy vòng lặp LightGBM 4.x phân vùng theo cửa hàng (PA 3) với checkpoint Drive/cache và ghép dự báo."""
    t_start = time.perf_counter()
    monitor = MemoryMonitor().start()

    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    project_cfg = configs["project"]
    work_paths = resolve_work_paths(
        project_cfg=project_cfg,
        repo_root=repo_root,
        work_dir=work_dir,
    )

    eff_raw_dir = Path(data_raw_dir) if data_raw_dir is not None else work_paths.data_raw_dir
    eff_proc_dir = (
        Path(data_processed_dir)
        if data_processed_dir is not None
        else work_paths.data_processed_dir
    )
    eff_store_dir = (
        Path(base_by_store_dir)
        if base_by_store_dir is not None
        else (
            eff_proc_dir / "base_by_store"
            if data_processed_dir is not None
            else work_paths.base_by_store_dir
        )
    )
    eff_out_dir = Path(outputs_dir) if outputs_dir is not None else work_paths.outputs_dir
    (eff_out_dir / "predictions" / "stores").mkdir(parents=True, exist_ok=True)
    (eff_out_dir / "models").mkdir(parents=True, exist_ok=True)

    active_split = split if split is not None else get_split(fold, project_cfg=project_cfg)
    resolved_frozen = _load_frozen_iterations(frozen_iterations)

    if single_store is not None:
        store_list = [str(single_store).strip()]
    else:
        store_list = _normalize_store_list(stores, project_cfg)
    if not store_list:
        raise ValueError("Không xác định được cửa hàng mục tiêu nào cho run_pa3_lgbm.")

    # Kiểm tra Locked Test Guard sớm (fail-fast) trên toàn bộ cửa hàng mục tiêu trước khi thực hiện I/O hoặc chạy tiến trình con.
    for s_id in store_list:
        validate_locked_test_policy(
            active_split,
            store_id=s_id,
            use_early_stopping=use_early_stopping,
            early_stopping_rounds=early_stopping_rounds,
            valid_sets=valid_sets,
            num_boost_round=num_boost_round,
            frozen_iterations=resolved_frozen,
        )

    should_stitch = (single_store is None) if stitch is None else bool(stitch)
    horizon = active_split.eval_end_d - active_split.eval_start_d + 1

    store_wrmsse: dict[str, float | None] = {}
    best_iterations: dict[str, int] = {}
    store_peak_rss_gb: dict[str, float] = {}
    store_timings_sec: dict[str, float] = {}
    raw_neg_rates: dict[str, float] = {}
    resumed_stores: list[str] = []
    oom_count = 0

    t_stores_start = time.perf_counter()

    if isolate_stores and single_store is None:
        child_env = os.environ.copy()
        child_env.setdefault("POLARS_MAX_THREADS", "4")
        src_dir_str = str(repo_root / "src")
        existing_py_path = child_env.get("PYTHONPATH", "")
        if src_dir_str not in existing_py_path.split(os.pathsep):
            child_env["PYTHONPATH"] = (
                f"{src_dir_str}{os.pathsep}{existing_py_path}" if existing_py_path else src_dir_str
            )

        frozen_tmp_path: Path | None = None
        if isinstance(resolved_frozen, dict):
            frozen_tmp_path = eff_out_dir / "models" / f"_{exp_id}_{active_split.name}_frozen.json"
            frozen_tmp_path.write_text(json.dumps(resolved_frozen), encoding="utf-8")

        for s_id in store_list:
            pred_pq, model_txt, meta_json = get_store_checkpoint_paths(
                eff_out_dir, exp_id, active_split.name, s_id
            )
            if resume and pred_pq.is_file() and model_txt.is_file():
                resumed_stores.append(s_id)
                if meta_json.is_file():
                    meta_payload = json.loads(meta_json.read_text(encoding="utf-8"))
                    store_wrmsse[s_id] = meta_payload.get("store_wrmsse")
                    best_iterations[s_id] = int(meta_payload.get("best_iteration", 0))
                    store_peak_rss_gb[s_id] = float(meta_payload.get("peak_rss_gb", 0.0))
                    store_timings_sec[s_id] = float(meta_payload.get("total_sec", 0.0))
                    raw_neg_rates[s_id] = float(meta_payload.get("raw_neg_pred_rate", 0.0))
                continue

            cmd = [
                sys.executable,
                "-m",
                "m5_forecasting.train_lgbm",
                "--exp-id",
                exp_id,
                "--fold",
                active_split.name,
                "--single-store",
                s_id,
                "--objective",
                objective,
                "--tweedie-p",
                str(tweedie_variance_power),
                "--feature-set",
                feature_set,
                "--horizon-shift",
                str(horizon_shift),
                "--seed",
                str(seed),
                "--log-eval-period",
                str(log_evaluation_period),
                "--data-raw-dir",
                str(eff_raw_dir),
                "--data-processed-dir",
                str(eff_proc_dir),
                "--base-by-store-dir",
                str(eff_store_dir),
                "--outputs-dir",
                str(eff_out_dir),
            ]
            if not resume:
                cmd.append("--no-resume")
            if learning_rate is not None:
                cmd.extend(["--learning-rate", str(learning_rate)])
            if num_boost_round is not None:
                cmd.extend(["--num-boost-round", str(num_boost_round)])
            elif isinstance(resolved_frozen, int):
                cmd.extend(["--num-boost-round", str(resolved_frozen)])
            if frozen_tmp_path is not None:
                cmd.extend(["--frozen-iterations-path", str(frozen_tmp_path)])
            if use_early_stopping is False:
                cmd.append("--no-early-stopping")
            if early_stopping_rounds is not None:
                cmd.extend(["--early-stopping-rounds", str(early_stopping_rounds)])

            s_t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=child_env, capture_output=True, text=True, check=False)
            s_elapsed = round(time.perf_counter() - s_t0, 4)

            if proc.returncode != 0:
                if proc.returncode in (-9, 137) or "MemoryError" in proc.stderr:
                    oom_count += 1
                raise RuntimeError(
                    f"Tiến trình con cô lập theo cửa hàng thất bại cho {s_id} (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
                )

            if meta_json.is_file():
                meta_payload = json.loads(meta_json.read_text(encoding="utf-8"))
                store_wrmsse[s_id] = meta_payload.get("store_wrmsse")
                best_iterations[s_id] = int(meta_payload.get("best_iteration", 0))
                store_peak_rss_gb[s_id] = float(meta_payload.get("peak_rss_gb", 0.0))
                store_timings_sec[s_id] = float(meta_payload.get("total_sec", s_elapsed))
                raw_neg_rates[s_id] = float(meta_payload.get("raw_neg_pred_rate", 0.0))
            else:
                store_timings_sec[s_id] = s_elapsed
    else:
        maps_path = eff_proc_dir / "category_maps.json"
        if not maps_path.is_file():
            raise FileNotFoundError(f"Thiếu tệp category_maps.json tại {maps_path}")
        category_maps = load_category_maps(maps_path)
        item_to_code = {str(k): int(v) for k, v in category_maps["item_id"].items()}

        calendar_df = pl.read_csv(eff_raw_dir / "calendar.csv", null_values=["NA", ""])
        weight_weeks = (
            calendar_df.with_columns(
                pl.col("d").cast(pl.String).str.strip_prefix("d_").cast(pl.Int32).alias("d_int"),
                pl.col("wm_yr_wk").cast(pl.Int32),
            )
            .filter(
                (pl.col("d_int") >= active_split.weight_start_d)
                & (pl.col("d_int") <= active_split.weight_end_d)
            )
            .get_column("wm_yr_wk")
            .unique()
            .to_list()
        )
        meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        train_d_cols = [
            f"d_{d}" for d in range(active_split.train_start_d, active_split.train_end_d + 1)
        ]

        for s_id in store_list:
            pred_pq, model_txt, meta_json = get_store_checkpoint_paths(
                eff_out_dir, exp_id, active_split.name, s_id
            )
            if resume and pred_pq.is_file() and model_txt.is_file():
                resumed_stores.append(s_id)
                if meta_json.is_file():
                    meta_payload = json.loads(meta_json.read_text(encoding="utf-8"))
                    store_wrmsse[s_id] = meta_payload.get("store_wrmsse")
                    best_iterations[s_id] = int(meta_payload.get("best_iteration", 0))
                    store_peak_rss_gb[s_id] = float(meta_payload.get("peak_rss_gb", 0.0))
                    store_timings_sec[s_id] = float(meta_payload.get("total_sec", 0.0))
                    raw_neg_rates[s_id] = float(meta_payload.get("raw_neg_pred_rate", 0.0))
                continue

            s_t0 = time.perf_counter()
            pq_path = get_store_parquet_path(eff_store_dir, s_id)
            if not pq_path.is_file():
                raise FileNotFoundError(f"Thiếu phân vùng Parquet của cửa hàng: {pq_path}")

            base_df = pl.read_parquet(pq_path)
            t_fe0 = time.perf_counter()
            feat_df, feature_cols, cat_cols = build_store_features(
                base_df=base_df,
                cutoff_d=active_split.train_end_d,
                horizon_shift=horizon_shift,
                ablation_flags=dict(ablation_flags) if ablation_flags is not None else None,
                feature_set=feature_set,
            )
            fe_sec = round(time.perf_counter() - t_fe0, 4)
            del base_df
            keep_cols = list(dict.fromkeys(["id", "item_id_code", "d", "sales", *feature_cols]))
            feat_df = feat_df.select(keep_cols)
            gc.collect()

            store_sales_df = (
                pl.scan_csv(eff_raw_dir / "sales_train_evaluation.csv")
                .filter(pl.col("store_id") == s_id)
                .select(
                    [
                        *[pl.col(c) for c in meta_cols],
                        *[pl.col(c).cast(pl.Float64) for c in train_d_cols],
                    ]
                )
                .collect()
            )
            store_meta_df = store_sales_df.select(meta_cols)
            y_train_store = store_sales_df.select(train_d_cols).to_numpy()
            del store_sales_df

            store_prices_df = (
                pl.scan_csv(eff_raw_dir / "sell_prices.csv")
                .filter(
                    (pl.col("store_id") == s_id)
                    & pl.col("wm_yr_wk").cast(pl.Int32).is_in(weight_weeks)
                )
                .collect()
            )
            prices_w_store = _build_prices_weight_window(
                meta_df=store_meta_df,
                calendar_df=calendar_df,
                sell_prices_df=store_prices_df,
                weight_start_d=active_split.weight_start_d,
                weight_end_d=active_split.weight_end_d,
            )
            del store_prices_df
            store_item_codes = np.array(
                [item_to_code[str(it)] for it in store_meta_df["item_id"].to_list()],
                dtype=np.int16,
            )

            res = train_store_lgbm(
                store_id=s_id,
                feat_df=feat_df,
                feature_cols=feature_cols,
                cat_cols=cat_cols,
                split=active_split,
                store_meta_df=store_meta_df,
                y_train_store=y_train_store,
                prices_weight_window=prices_w_store,
                store_item_codes=store_item_codes,
                objective=objective,
                tweedie_variance_power=tweedie_variance_power,
                learning_rate=learning_rate,
                num_boost_round=num_boost_round,
                frozen_iterations=resolved_frozen,
                use_early_stopping=use_early_stopping,
                early_stopping_rounds=early_stopping_rounds,
                valid_sets=valid_sets,
                log_evaluation_period=log_evaluation_period,
                seed=seed,
            )

            pred_pq.parent.mkdir(parents=True, exist_ok=True)
            model_txt.parent.mkdir(parents=True, exist_ok=True)
            res["pred_df"].write_parquet(pred_pq)
            res["booster"].save_model(str(model_txt), num_iteration=res["best_iteration"])

            s_total_sec = round(time.perf_counter() - s_t0, 4)
            s_peak_gb = round(
                max(float(res["peak_rss_gb"]), _current_peak_rss_gb(monitor.peak_rss_gb)),
                4,
            )
            meta_payload = {
                "store_id": s_id,
                "exp_id": exp_id,
                "fold": active_split.name,
                "best_iteration": res["best_iteration"],
                "store_wrmsse": res["store_wrmsse"],
                "raw_neg_pred_rate": res["raw_neg_pred_rate"],
                "n_train_rows": res["n_train_rows"],
                "n_eval_rows": res["n_eval_rows"],
                "fe_sec": fe_sec,
                "lgbm_train_sec": res["timings_sec"]["lgbm_train"],
                "total_sec": s_total_sec,
                "peak_rss_gb": s_peak_gb,
            }
            meta_json.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

            store_wrmsse[s_id] = res["store_wrmsse"]
            best_iterations[s_id] = int(res["best_iteration"])
            store_peak_rss_gb[s_id] = s_peak_gb
            store_timings_sec[s_id] = s_total_sec
            raw_neg_rates[s_id] = float(res["raw_neg_pred_rate"])

            del feat_df, store_meta_df, y_train_store, prices_w_store, res
            gc.collect()
            monitor.snapshot(f"after_store_{s_id}")

        del calendar_df
        gc.collect()

    stores_total_sec = round(time.perf_counter() - t_stores_start, 4)

    stitched_rel_path: str | None = None
    stitched_shape: list[int] | None = None
    eval_metrics: dict[str, Any] = {}
    t_stitch0 = time.perf_counter()

    if should_stitch:
        meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        sales_meta = (
            pl.scan_csv(eff_raw_dir / "sales_train_evaluation.csv")
            .filter(pl.col("store_id").is_in(store_list))
            .select(meta_cols)
            .collect()
        )
        canonical_ids = sales_meta["id"].cast(pl.String).to_list()
        stitched_path, stitched_df = stitch_store_predictions(
            outputs_dir=eff_out_dir,
            exp_id=exp_id,
            fold_name=active_split.name,
            stores=store_list,
            canonical_ids=canonical_ids,
            horizon=horizon,
        )
        stitched_rel_path = _rel_posix(stitched_path, repo_root)
        stitched_shape = [int(stitched_df.height), int(stitched_df.width)]

        pred_cols = [f"F{h + 1}" for h in range(horizon)]
        pred_arr = stitched_df.select(pred_cols).to_numpy()
        del stitched_df
        gc.collect()
        eval_metrics["min_prediction"] = round(float(np.min(pred_arr)), 6)
        eval_metrics["max_prediction"] = round(float(np.max(pred_arr)), 6)
        eval_metrics["id_alignment_exact"] = True
        eval_metrics["zero_nan_inf"] = True

        # Chỉ chấm điểm WRMSSE 12 cấp trên các fold CV (tuyệt đối không đọc các cột mục tiêu của locked_test).
        if not active_split.is_locked_test:
            sales_header = pl.read_csv(eff_raw_dir / "sales_train_evaluation.csv", n_rows=0).columns
            eval_d_cols = [
                f"d_{d}" for d in range(active_split.eval_start_d, active_split.eval_end_d + 1)
            ]
            if all(col in sales_header for col in eval_d_cols):
                cal_df = pl.read_csv(eff_raw_dir / "calendar.csv", null_values=["NA", ""])
                weight_weeks = (
                    cal_df.with_columns(
                        pl.col("d")
                        .cast(pl.String)
                        .str.strip_prefix("d_")
                        .cast(pl.Int32)
                        .alias("d_int"),
                        pl.col("wm_yr_wk").cast(pl.Int32),
                    )
                    .filter(
                        (pl.col("d_int") >= active_split.weight_start_d)
                        & (pl.col("d_int") <= active_split.weight_end_d)
                    )
                    .get_column("wm_yr_wk")
                    .unique()
                    .to_list()
                )
                prices_df = (
                    pl.scan_csv(eff_raw_dir / "sell_prices.csv")
                    .filter(
                        pl.col("store_id").is_in(store_list)
                        & pl.col("wm_yr_wk").cast(pl.Int32).is_in(weight_weeks)
                    )
                    .collect()
                )
                pw_all = _build_prices_weight_window(
                    meta_df=sales_meta,
                    calendar_df=cal_df,
                    sell_prices_df=prices_df,
                    weight_start_d=active_split.weight_start_d,
                    weight_end_d=active_split.weight_end_d,
                )
                del cal_df, prices_df
                gc.collect()

                train_d_cols = [
                    f"d_{d}"
                    for d in range(active_split.train_start_d, active_split.train_end_d + 1)
                ]
                y_ev_all = (
                    pl.scan_csv(eff_raw_dir / "sales_train_evaluation.csv")
                    .filter(pl.col("store_id").is_in(store_list))
                    .select([pl.col(c).cast(pl.Float64) for c in eval_d_cols])
                    .collect()
                    .to_numpy()
                )
                y_tr_all = (
                    pl.scan_csv(eff_raw_dir / "sales_train_evaluation.csv")
                    .filter(pl.col("store_id").is_in(store_list))
                    .select([pl.col(c).cast(pl.Float64) for c in train_d_cols])
                    .collect()
                    .to_numpy()
                )
                gc.collect()

                evaluator = WRMSSEEvaluator.from_raw(
                    meta_df=sales_meta,
                    y_train=y_tr_all,
                    prices_weight_window=pw_all,
                )
                del y_tr_all, pw_all
                gc.collect()

                detailed = evaluator.evaluate_detailed(
                    y_ev_all,
                    pred_arr.astype(np.float64, copy=False),
                )
                eval_metrics["wrmsse_12lv"] = round(float(detailed["wrmsse"]), 6)
                eval_metrics["rmse"] = round(float(detailed["rmse"]), 6)
                eval_metrics["wape"] = round(float(detailed["wape"]), 6)
                eval_metrics["bias_pct"] = round(float(detailed["bias_pct"]), 6)
                eval_metrics["n_edge"] = int(detailed["n_edge"])
                eval_metrics["level_wrmsse"] = {
                    str(lvl): round(float(val), 6)
                    for lvl, val in sorted(detailed["level_wrmsse"].items())
                }
                del y_ev_all, evaluator

        del sales_meta, pred_arr
        gc.collect()

    stitch_eval_sec = round(time.perf_counter() - t_stitch0, 4)
    total_sec = round(time.perf_counter() - t_start, 4)
    parent_peak_gb = _current_peak_rss_gb(monitor.peak_rss_gb)
    max_child_peak_gb = max(store_peak_rss_gb.values(), default=0.0)
    overall_peak_rss_gb = round(max(parent_peak_gb, max_child_peak_gb), 4)

    report: dict[str, Any] = {
        "exp_id": exp_id,
        "fold": active_split.name,
        "is_locked_test": active_split.is_locked_test,
        "objective": "regression"
        if objective.strip().lower() in {"regression", "l2", "m2"}
        else "tweedie",
        "tweedie_variance_power": (
            None
            if objective.strip().lower() in {"regression", "l2", "m2"}
            else float(tweedie_variance_power)
        ),
        "num_boost_round": num_boost_round,
        "seed": int(seed),
        "feature_set": feature_set,
        "horizon_shift": int(horizon_shift),
        "isolate_stores": bool(isolate_stores),
        "stores": store_list,
        "n_stores": len(store_list),
        "resumed_stores": resumed_stores,
        "oom_count": int(oom_count),
        "zero_oom": oom_count == 0,
        "stitched_prediction_path": stitched_rel_path,
        "stitched_shape": stitched_shape,
        **eval_metrics,
        "store_wrmsse": store_wrmsse,
        "best_iterations": best_iterations,
        "raw_neg_pred_rates": raw_neg_rates,
        "store_peak_rss_gb": store_peak_rss_gb,
        "store_timings_sec": store_timings_sec,
        "peak_rss_gb": overall_peak_rss_gb,
        "rss_within_3_5_gb_budget": overall_peak_rss_gb <= 3.5,
        "timings_sec": {
            "stores_total": stores_total_sec,
            "stitch_and_eval": stitch_eval_sec,
            "total": total_sec,
        },
    }

    if report_path is not None:
        out_rep = Path(report_path)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_rep.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")

    return report


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.train_lgbm",
        description="Bộ máy huấn luyện LightGBM 4.x theo kiến trúc PA 3 cho 10 cửa hàng với checkpoint theo từng cửa hàng.",
    )
    parser.add_argument("--exp-id", type=str, default="m3_tweedie", help="Mã thí nghiệm.")
    parser.add_argument(
        "--fold", type=str, default="fold_2", help="Tên fold CV hoặc split cần chạy."
    )
    parser.add_argument(
        "--stores", nargs="+", default=None, help="Danh sách mã cửa hàng cần huấn luyện."
    )
    parser.add_argument(
        "--single-store",
        type=str,
        default=None,
        help="Huấn luyện duy nhất một cửa hàng (dùng cho chế độ cô lập tiến trình con).",
    )
    parser.add_argument(
        "--isolate-stores",
        action="store_true",
        help="Chạy mỗi cửa hàng trong một tiến trình con độc lập để kiểm soát RSS.",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="tweedie",
        help="Hàm mục tiêu LightGBM ('regression'/L2 cho M2 hoặc 'tweedie' cho M3).",
    )
    parser.add_argument(
        "--tweedie-p",
        type=float,
        default=1.1,
        help="Tham số phương sai tweedie_variance_power (1.0 < p < 2.0).",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=None, help="Tốc độ học learning_rate (tùy chọn)."
    )
    parser.add_argument(
        "--num-boost-round",
        type=int,
        default=None,
        help="Số vòng boosting tối đa hoặc cố định.",
    )
    parser.add_argument(
        "--frozen-iterations-path",
        type=Path,
        default=None,
        help="Đường dẫn tệp JSON chứa số vòng lặp đóng băng (frozen_iterations) cho từng cửa hàng.",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=None,
        help="Số vòng chờ dừng sớm (early stopping) trên tập CV.",
    )
    parser.add_argument(
        "--no-early-stopping", action="store_true", help="Tắt cơ chế dừng sớm (early stopping)."
    )
    parser.add_argument(
        "--log-eval-period",
        type=int,
        default=100,
        help="Chu kỳ ghi log đánh giá của LightGBM theo số vòng lặp.",
    )
    parser.add_argument(
        "--feature-set",
        choices=["full", "minimal"],
        default="full",
        help="Tập đặc trưng sử dụng ('full' hoặc 'minimal').",
    )
    parser.add_argument(
        "--horizon-shift",
        type=int,
        default=28,
        help="Độ dịch chân trời dự báo cho các đặc trưng trễ (mặc định 28 ngày).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên (random seed).")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Huấn luyện lại từ đầu, bỏ qua checkpoint đã lưu theo cửa hàng.",
    )
    parser.add_argument(
        "--data-raw-dir", type=Path, default=None, help="Thư mục chứa dữ liệu thô M5."
    )
    parser.add_argument(
        "--data-processed-dir", type=Path, default=None, help="Thư mục chứa dữ liệu đã tiền xử lý."
    )
    parser.add_argument(
        "--base-by-store-dir",
        type=Path,
        default=None,
        help="Thư mục chứa các phân vùng Parquet gốc theo từng cửa hàng.",
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=None, help="Thư mục lưu mô hình và dự báo đầu ra."
    )
    parser.add_argument(
        "--work-dir", type=Path, default=None, help="Thư mục làm việc gốc (tùy chọn)."
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Đường dẫn tệp JSON để ghi báo cáo tổng kết thí nghiệm.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_pa3_lgbm(
        exp_id=args.exp_id,
        fold=args.fold,
        stores=args.stores,
        single_store=args.single_store,
        isolate_stores=args.isolate_stores,
        objective=args.objective,
        tweedie_variance_power=args.tweedie_p,
        learning_rate=args.learning_rate,
        num_boost_round=args.num_boost_round,
        frozen_iterations=args.frozen_iterations_path,
        use_early_stopping=False if args.no_early_stopping else None,
        early_stopping_rounds=args.early_stopping_rounds,
        log_evaluation_period=args.log_eval_period,
        feature_set=args.feature_set,
        horizon_shift=args.horizon_shift,
        seed=args.seed,
        resume=not args.no_resume,
        data_raw_dir=args.data_raw_dir,
        data_processed_dir=args.data_processed_dir,
        base_by_store_dir=args.base_by_store_dir,
        outputs_dir=args.outputs_dir,
        work_dir=args.work_dir,
        report_path=args.report_path,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Đánh giá `WRMSSE` 12 cấp chính xác, kiểm định thống kê và phân tích lỗi cho M5.

Nằm ở bước `evaluate` (Giai đoạn 5) của luồng `data -> train -> evaluate` (kế hoạch 8 giai đoạn).
Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`, theo `docs/RUBRIC_AND_TEAM_PLAN.md`).
Ràng buộc chống rò rỉ chính: trọng số đô-la và mẫu số `RMSSE` chỉ tính từ tập `train` (`L2`),
không đụng tới tập kiểm thử niêm phong `d_1914..d_1941` (`L1.1`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from m5_forecasting.config import DEFAULT_SEED, M5_FORECAST_HORIZON, M5Paths

# 5 nhóm nguyên nhân lỗi của kế hoạch §5.1; thứ tự này cũng là thứ tự cột trong bảng 100 mẫu.
ERROR_TAXONOMY: tuple[str, ...] = (
    "stockout_zero_inflation",
    "promo_price_spike",
    "holiday_event_shift",
    "cold_start_new_item",
    "outlier_bulk_order",
)

# 12 cấp phân cấp chuẩn của cuộc thi M5: từ tổng toàn bộ (cấp 1) đến item|store (cấp 12).
M5_HIERARCHY_LEVEL_COLS: tuple[tuple[str, ...], ...] = (
    (),
    ("state_id",),
    ("store_id",),
    ("cat_id",),
    ("dept_id",),
    ("state_id", "cat_id"),
    ("state_id", "dept_id"),
    ("store_id", "cat_id"),
    ("store_id", "dept_id"),
    ("item_id",),
    ("item_id", "state_id"),
    ("item_id", "store_id"),
)


def _format_series_id(key: Any, group_cols: tuple[str, ...]) -> str:
    """Định dạng khóa nhóm thành chuỗi `series_id` chuẩn hóa cho từng cấp phân cấp."""
    if not group_cols:
        return "TOTAL"
    if len(group_cols) == 1:
        return str(key)
    return "|".join(str(part) for part in key)


def aggregate_hierarchy_levels(
    bottom_df: pd.DataFrame,
    value_cols: Sequence[str],
    metadata_cols: tuple[str, ...] = ("item_id", "dept_id", "cat_id", "store_id", "state_id"),
) -> pd.DataFrame:
    """Cộng gộp các chuỗi cấp đáy lên đầy đủ 12 cấp phân cấp M5.

    Tham số:
        bottom_df: DataFrame cấp đáy chứa các cột `metadata_cols` và `value_cols`.
        value_cols: Danh sách cột số cần tính tổng trong từng cấp phân cấp.
        metadata_cols: Bộ tên cột định danh phân cấp bắt buộc phải có.

    Trả về:
        DataFrame dạng chồng gồm `["level_id", "series_id", *value_cols]` cho các cấp `1..12`.

    Ngoại lệ:
        ValueError: Nếu `value_cols` rỗng hoặc thiếu cột metadata/cột giá trị.
    """
    val_cols = list(value_cols)
    if not val_cols:
        raise ValueError("value_cols must not be empty")
    missing_meta = [col for col in metadata_cols if col not in bottom_df.columns]
    if missing_meta:
        raise ValueError(f"Missing hierarchy metadata column(s): {missing_meta}")
    missing_vals = [col for col in val_cols if col not in bottom_df.columns]
    if missing_vals:
        raise ValueError(f"Missing value column(s): {missing_vals}")

    frames: list[pd.DataFrame] = []
    for level_id, group_cols in enumerate(M5_HIERARCHY_LEVEL_COLS, start=1):
        if not group_cols:
            summed = bottom_df[val_cols].sum(axis=0).to_frame().T
            summed.insert(0, "series_id", "TOTAL")
            summed.insert(0, "level_id", level_id)
        else:
            # Dùng `sort=True` để thứ tự chuỗi tất định giữa các lần chạy;
            # `observed=True` bỏ qua tổ hợp category không tồn tại nhằm tiết kiệm RAM.
            grouped = (
                bottom_df.groupby(list(group_cols), sort=True, observed=True)[val_cols]
                .sum()
                .reset_index()
            )
            if len(group_cols) == 1:
                series_ids = grouped[group_cols[0]].astype(str)
            else:
                # Ghép khóa đa cột bằng `"|"` để tạo `series_id` duy nhất trong mỗi cấp.
                series_ids = grouped[list(group_cols)].apply(
                    lambda row: "|".join(str(v) for v in row), axis=1
                )
            summed = grouped[val_cols].copy()
            summed.insert(0, "series_id", series_ids)
            summed.insert(0, "level_id", level_id)
        frames.append(summed)

    return pd.concat(frames, ignore_index=True)


def compute_m5_hierarchy_weights(
    train_sales_dollar_df: pd.DataFrame,
    price_col: str = "sell_price",
    sales_col: str = "sales",
    window_days: int = M5_FORECAST_HORIZON,
) -> pd.DataFrame:
    """Tính trọng số doanh thu đô-la cho 12 cấp M5 chỉ từ dữ liệu huấn luyện.

    Mỗi cấp có tổng trọng số bằng `1/12` để tổng trên cả 12 cấp đúng bằng `1.0`.
    Việc chỉ sử dụng dữ liệu `train` giúp tuân thủ chống rò rỉ `L2`.

    Tham số:
        train_sales_dollar_df: DataFrame huấn luyện chứa cột giá bán và doanh số.
        price_col: Tên cột giá bán đơn vị.
        sales_col: Tên cột sản lượng bán.
        window_days: Số ngày cuối của tập huấn luyện dùng để tính trọng số doanh thu.

    Trả về:
        DataFrame gồm các cột `["level_id", "series_id", "weight"]`.

    Ngoại lệ:
        ValueError: Nếu `window_days < 1`, thiếu cột bắt buộc, hoặc doanh thu âm.
    """
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")
    for required in (price_col, sales_col):
        if required not in train_sales_dollar_df.columns:
            raise ValueError(f"Missing required column: {required}")

    work = train_sales_dollar_df.copy()
    dollar_sales = (
        work[sales_col].to_numpy(dtype=np.float64) * work[price_col].to_numpy(dtype=np.float64)
    )
    if np.any(dollar_sales < 0):
        raise ValueError("Dollar sales must be non-negative")

    # Chống rò rỉ L2: chỉ lấy doanh thu `window_days` (mặc định 28) ngày cuối của tập train.
    if "d_num" in work.columns:
        unique_days = np.sort(work["d_num"].unique())
        selected_days = unique_days[-window_days:]
        in_window = work["d_num"].isin(selected_days).to_numpy()
        dollar_sales = np.where(in_window, dollar_sales, 0.0)

    work["__dollar_sales__"] = dollar_sales

    agg = aggregate_hierarchy_levels(work, value_cols=["__dollar_sales__"])
    n_levels = len(M5_HIERARCHY_LEVEL_COLS)
    level_target = 1.0 / n_levels

    weights = np.empty(len(agg), dtype=np.float64)
    for _, idx in agg.groupby("level_id", sort=False).groups.items():
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        lvl_dollars = agg.loc[idx_arr, "__dollar_sales__"].to_numpy(dtype=np.float64)
        total_dollar = float(np.sum(lvl_dollars))
        if total_dollar > 0.0:
            weights[idx_arr] = (lvl_dollars / total_dollar) * level_target
        else:
            # Nếu cả cấp không có doanh thu trong cửa sổ, chia đều `1/12` để tránh chia cho 0.
            weights[idx_arr] = level_target / len(idx_arr)

    agg["weight"] = weights
    return agg[["level_id", "series_id", "weight"]].reset_index(drop=True)


def compute_rmsse(
    y_train: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Tính chỉ số `RMSSE` chuẩn M5 cho một chuỗi thời gian đơn lẻ.

    Tham số:
        y_train: Lịch sử doanh số huấn luyện 1D (cần ít nhất 2 điểm để lấy sai phân bậc 1).
        y_true: Giá trị thực tế 1D trên kỳ đánh giá.
        y_pred: Giá trị dự báo 1D tương ứng với `y_true`.

    Trả về:
        Giá trị `RMSSE` không âm.

    Ngoại lệ:
        ValueError: Nếu sai kích thước mảng, có giá trị không hữu hạn, hoặc `y_train`/`y_true` âm.
    """
    train_arr = np.asarray(y_train, dtype=np.float64)
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if train_arr.ndim != 1 or len(train_arr) < 2:
        raise ValueError("y_train must be a 1D array with at least 2 observations")
    if (
        true_arr.ndim != 1
        or pred_arr.ndim != 1
        or len(true_arr) != len(pred_arr)
        or len(true_arr) < 1
    ):
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")
    if not (
        np.isfinite(train_arr).all()
        and np.isfinite(true_arr).all()
        and np.isfinite(pred_arr).all()
    ):
        raise ValueError("Inputs to compute_rmsse must be finite")
    if np.any(train_arr < 0.0) or np.any(true_arr < 0.0):
        raise ValueError("y_train and y_true must be non-negative")

    # Công thức M5: RMSSE = sqrt(MSE(y_true, y_pred) / mean((y_train[t] - y_train[t-1])^2)).
    numerator = float(np.mean((true_arr - pred_arr) ** 2))
    denominator = float(np.mean(np.diff(train_arr) ** 2))
    if denominator == 0.0:
        # Chuỗi train phẳng hoàn toàn: sai số 0 trả về 0, còn lại kẹp mẫu số `1e-12` để ổn định.
        if numerator == 0.0:
            return 0.0
        denominator = 1e-12
    return float(np.sqrt(numerator / denominator))


def compute_wrmsse(series_rmsse: np.ndarray, weights: np.ndarray) -> float:
    """Tính `WRMSSE` có trọng số trên nhiều chuỗi với trọng số không âm có tổng bằng `1.0`.

    Tham số:
        series_rmsse: Mảng 1D chứa `RMSSE` của từng chuỗi.
        weights: Mảng 1D trọng số tương ứng, không âm và tổng xấp xỉ `1.0`.

    Trả về:
        Tổng có trọng số `WRMSSE`.

    Ngoại lệ:
        ValueError: Nếu hai mảng lệch shape, rỗng, không hữu hạn, có số âm hoặc tổng khác `1.0`.
    """
    rmsse_arr = np.asarray(series_rmsse, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)

    if rmsse_arr.ndim != 1 or weight_arr.ndim != 1 or rmsse_arr.shape != weight_arr.shape:
        raise ValueError("series_rmsse and weights must be 1D arrays of identical shape")
    if rmsse_arr.size == 0:
        raise ValueError("series_rmsse and weights must not be empty")
    if not (np.isfinite(rmsse_arr).all() and np.isfinite(weight_arr).all()):
        raise ValueError("series_rmsse and weights must be finite")
    if np.any(weight_arr < 0.0):
        raise ValueError("weights must be non-negative")
    if not np.isclose(weight_arr.sum(), 1.0, atol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {weight_arr.sum():.8f}")

    return float(np.sum(rmsse_arr * weight_arr))


def _pivot_long_to_wide(
    df: pd.DataFrame,
    value_col: str,
    metadata_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, list[str]]:
    """Xoay DataFrame dạng dài sang dạng rộng theo `d_num` để bảo toàn thứ tự thời gian."""
    required = [*metadata_cols, "d_num", value_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    pivoted = df.pivot_table(
        index=list(metadata_cols),
        columns="d_num",
        values=value_col,
        aggfunc="sum",
        fill_value=0.0,
    )
    # Sắp xếp cột `d_num` tăng dần để sai phân bậc 1 `np.diff` trong `RMSSE` luôn đúng trình tự.
    pivoted = pivoted.sort_index(axis=1)
    day_cols = [f"d_{int(c)}" for c in pivoted.columns]
    pivoted.columns = day_cols
    return pivoted.reset_index(), day_cols


def evaluate_m5_hierarchy(
    train_df: pd.DataFrame,
    val_true_df: pd.DataFrame,
    val_pred_df: pd.DataFrame,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Chạy đánh giá `WRMSSE` 12 cấp đầy đủ trên các DataFrame dạng dài.

    Tham số:
        train_df: Dữ liệu huấn luyện dài chứa `sales`, `sell_price`, `d_num` và cột phân cấp.
        val_true_df: Dữ liệu thực tế kỳ đánh giá.
        val_pred_df: Dữ liệu dự báo (dùng cột `pred` nếu có, ngược lại dùng cột `sales`).
        weight_window_days: Số ngày cuối tập train dùng tính trọng số đô-la (`L2`).

    Trả về:
        Từ điển gồm `wrmsse` tổng, `level_wrmsse` cho từng cấp `1..12` và `n_series`.

    Ngoại lệ:
        ValueError: Nếu cột ngày lệch nhau hoặc không khớp danh sách chuỗi giữa 3 tập.
    """
    metadata_cols = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
    weights_df = compute_m5_hierarchy_weights(
        train_df,
        price_col="sell_price",
        sales_col="sales",
        window_days=weight_window_days,
    )

    train_wide, train_days = _pivot_long_to_wide(train_df, "sales", metadata_cols)
    true_wide, true_days = _pivot_long_to_wide(val_true_df, "sales", metadata_cols)
    pred_col = "pred" if "pred" in val_pred_df.columns else "sales"
    pred_wide, pred_days = _pivot_long_to_wide(val_pred_df, pred_col, metadata_cols)

    if true_days != pred_days:
        raise ValueError("Validation true and prediction DataFrames have mismatched day columns")

    train_agg = aggregate_hierarchy_levels(train_wide, train_days, metadata_cols)
    true_agg = aggregate_hierarchy_levels(true_wide, true_days, metadata_cols)
    pred_agg = aggregate_hierarchy_levels(pred_wide, pred_days, metadata_cols)

    train_prefixed = train_agg.rename(columns={c: f"train_{c}" for c in train_days})
    true_prefixed = true_agg.rename(columns={c: f"true_{c}" for c in true_days})
    pred_prefixed = pred_agg.rename(columns={c: f"pred_{c}" for c in pred_days})

    # Gộp `inner` và kiểm tra độ dài để bắt sớm trường hợp thiếu/lệch chuỗi giữa 3 bảng.
    merged = (
        weights_df.merge(train_prefixed, on=["level_id", "series_id"], how="inner")
        .merge(true_prefixed, on=["level_id", "series_id"], how="inner")
        .merge(pred_prefixed, on=["level_id", "series_id"], how="inner")
    )
    if len(merged) != len(weights_df):
        raise ValueError("Hierarchy series mismatch between train, val_true, and val_pred")

    train_mat = merged[[f"train_{c}" for c in train_days]].to_numpy(dtype=np.float64)
    true_mat = merged[[f"true_{c}" for c in true_days]].to_numpy(dtype=np.float64)
    pred_mat = merged[[f"pred_{c}" for c in pred_days]].to_numpy(dtype=np.float64)

    rmsse_vals = np.array(
        [
            compute_rmsse(train_mat[i], true_mat[i], pred_mat[i])
            for i in range(len(merged))
        ],
        dtype=np.float64,
    )
    weight_vals = merged["weight"].to_numpy(dtype=np.float64)
    total_wrmsse = compute_wrmsse(rmsse_vals, weight_vals)

    level_wrmsse: dict[int, float] = {}
    n_levels = len(M5_HIERARCHY_LEVEL_COLS)
    for level_id in range(1, n_levels + 1):
        mask = merged["level_id"].to_numpy() == level_id
        # Nhân lại với `n_levels` (12) vì trọng số mỗi cấp vốn chỉ cộng thành `1/12`.
        level_wrmsse[level_id] = float(np.sum(rmsse_vals[mask] * weight_vals[mask]) * n_levels)

    return {
        "wrmsse": total_wrmsse,
        "level_wrmsse": level_wrmsse,
        "n_series": int(len(merged)),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train_hist: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Tính `WRMSSE`, trung bình/độ lệch chuẩn `RMSSE`, `MAE` và `RMSE` trên mảng 2D.

    Tham số:
        y_true: Mảng 2D giá trị thực tế `(n_series, horizon)`.
        y_pred: Mảng 2D giá trị dự báo cùng kích thước với `y_true`.
        y_train_hist: Mảng 2D lịch sử huấn luyện có cùng số hàng `n_series`.
        weights: Mảng 1D trọng số từng chuỗi.

    Trả về:
        Từ điển gồm `wrmsse`, `rmsse_mean`, `rmsse_std`, `mae` và `rmse`.

    Ngoại lệ:
        ValueError: Nếu kích thước mảng đầu vào không hợp lệ.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    hist_arr = np.asarray(y_train_hist, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)

    if true_arr.ndim != 2 or pred_arr.ndim != 2 or true_arr.shape != pred_arr.shape:
        raise ValueError("y_true and y_pred must be 2D arrays of identical shape")
    if hist_arr.ndim != 2 or hist_arr.shape[0] != true_arr.shape[0]:
        raise ValueError("y_train_hist must be 2D with same row count as y_true")

    series_rmsse = np.array(
        [
            compute_rmsse(hist_arr[i], true_arr[i], pred_arr[i])
            for i in range(true_arr.shape[0])
        ],
        dtype=np.float64,
    )
    return {
        "wrmsse": compute_wrmsse(series_rmsse, weight_arr),
        "rmsse_mean": float(np.mean(series_rmsse)),
        "rmsse_std": float(np.std(series_rmsse)),
        "mae": float(np.mean(np.abs(true_arr - pred_arr))),
        "rmse": float(np.sqrt(np.mean((true_arr - pred_arr) ** 2))),
    }


def bootstrap_confidence_interval(
    scores_a: np.ndarray,
    scores_b: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Tính khoảng tin cậy percentile bootstrap tất định cho trung bình hoặc hiệu cặp điểm.

    Tham số:
        scores_a: Mảng 1D điểm số của mô hình A.
        scores_b: Mảng 1D tùy chọn của mô hình B; nếu có sẽ bootstrap trên hiệu `A - B`.
        n_boot: Số lần lấy mẫu lặp lại có hoàn lại.
        alpha: Mức ý nghĩa (ví dụ `0.05` tương ứng khoảng tin cậy 95%).
        seed: Hạt giống ngẫu nhiên để đảm bảo kết quả tái lập.

    Trả về:
        Bộ ba `(point_est, ci_low, ci_high)`.

    Ngoại lệ:
        ValueError: Nếu tham số `n_boot`/`alpha` sai miền hoặc dữ liệu không hữu hạn/lệch shape.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    arr_a = np.asarray(scores_a, dtype=np.float64)
    if arr_a.ndim != 1 or arr_a.size == 0 or not np.isfinite(arr_a).all():
        raise ValueError("scores_a must be a non-empty finite 1D array")

    if scores_b is not None:
        arr_b = np.asarray(scores_b, dtype=np.float64)
        if arr_b.shape != arr_a.shape or not np.isfinite(arr_b).all():
            raise ValueError("scores_b must be a finite 1D array matching scores_a shape")
        values = arr_a - arr_b
    else:
        values = arr_a

    # Dùng `default_rng(seed)` riêng để kết quả bootstrap không phụ thuộc RNG toàn cục.
    rng = np.random.default_rng(seed)
    n = len(values)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[boot_indices].mean(axis=1)

    point_est = float(np.mean(values))
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return point_est, ci_low, ci_high


def alpaydin_5x2cv_f_test(diff_matrix: np.ndarray) -> tuple[float, float]:
    """Chạy kiểm định F kết hợp 5×2cv của Alpaydin trên ma trận chênh lệch `(5, 2)`.

    Tham số:
        diff_matrix: Mảng 2D shape `(5, 2)` chứa hiệu điểm số giữa hai mô hình qua 5 lần chia 2.

    Trả về:
        Bộ đôi `(f_stat, p_value)` với bậc tự do `(10, 5)`.

    Ngoại lệ:
        ValueError: Nếu ma trận không có shape `(5, 2)` hoặc chứa giá trị không hữu hạn.
    """
    mat = np.asarray(diff_matrix, dtype=np.float64)
    if mat.shape != (5, 2):
        raise ValueError(f"diff_matrix must have shape (5, 2), got {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("diff_matrix must contain only finite values")

    # Công thức Alpaydin (1999): F = sum(p_ij^2) / (2 * sum(s_i^2)), phân phối F(10, 5).
    p_bar = mat.mean(axis=1, keepdims=True)
    variances = np.sum((mat - p_bar) ** 2, axis=1)
    denom = 2.0 * float(np.sum(variances))
    numer = float(np.sum(mat**2))

    if denom == 0.0:
        if numer == 0.0:
            return 0.0, 1.0
        return float("inf"), 0.0

    f_stat = numer / denom
    p_value = float(stats.f.sf(f_stat, dfn=10, dfd=5))
    return float(f_stat), p_value


def paired_wilcoxon_or_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    method: Literal["wilcoxon", "ttest"] = "wilcoxon",
) -> tuple[float, float]:
    """Chạy kiểm định cặp Wilcoxon signed-rank hoặc paired t-test an toàn.

    Tham số:
        scores_a: Mảng 1D điểm số của mô hình A.
        scores_b: Mảng 1D điểm số của mô hình B cùng độ dài.
        method: Phương pháp kiểm định (`"wilcoxon"` hoặc `"ttest"`).

    Trả về:
        Bộ đôi `(statistic, p_value)`.

    Ngoại lệ:
        ValueError: Nếu dữ liệu không phải mảng 1D cùng shape, ít hơn 2 cặp, hoặc sai `method`.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)

    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError("scores_a and scores_b must be 1D arrays of equal shape")
    if arr_a.size < 2:
        raise ValueError("At least 2 paired observations are required")
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        raise ValueError("scores_a and scores_b must be finite")
    if method not in ("wilcoxon", "ttest"):
        raise ValueError(f"method must be 'wilcoxon' or 'ttest', got {method!r}")

    # Ngắt sớm khi mọi cặp hiệu bằng 0 (hoặc hằng số với t-test) để tránh lỗi suy biến/NaN.
    diff = arr_a - arr_b
    if np.allclose(diff, 0.0):
        return 0.0, 1.0

    if method == "wilcoxon":
        res = stats.wilcoxon(arr_a, arr_b)
    else:
        if np.ptp(diff) == 0.0:
            if diff[0] == 0.0:
                return 0.0, 1.0
            return float(np.copysign(np.inf, diff[0])), 0.0
        res = stats.ttest_rel(arr_a, arr_b)
    return float(res.statistic), float(res.pvalue)


def compare_paired_folds(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """So sánh điểm từng fold của hai mô hình (điểm càng thấp càng tốt).

    `wilcoxon_min_p` là p-value hai phía nhỏ nhất mà cỡ mẫu này có thể đạt (`2 / 2**n`). Với 5 fold
    giá trị đó là `0.0625`, nên Wilcoxon không bao giờ cho `p < 0.05` dù thắng cả 5 fold.

    Tham số:
        scores_a: Mảng 1D điểm từng fold của mô hình A.
        scores_b: Mảng 1D điểm từng fold của mô hình B, cùng thứ tự fold.
        alpha: Mức ý nghĩa của khoảng tin cậy t hai phía.

    Trả về:
        Từ điển gồm `n_folds`, `wins_a`, `mean_diff` (`A - B`), `ci_low`, `ci_high`,
        `wilcoxon_p` và `wilcoxon_min_p`.

    Ngoại lệ:
        ValueError: Nếu `alpha` sai miền hoặc hai mảng không hợp lệ.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    _, wilcoxon_p = paired_wilcoxon_or_ttest(scores_a, scores_b, method="wilcoxon")
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n = diff.size
    mean_diff = float(diff.mean())
    half_width = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1) * diff.std(ddof=1) / np.sqrt(n))
    return {
        "n_folds": int(n),
        "wins_a": int(np.sum(diff < 0.0)),
        "mean_diff": mean_diff,
        "ci_low": mean_diff - half_width,
        "ci_high": mean_diff + half_width,
        "wilcoxon_p": wilcoxon_p,
        "wilcoxon_min_p": float(2.0 / 2.0**n),
    }


def cluster_bootstrap_weighted_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Bootstrap theo cụm cho hiệu trung bình có trọng số `sum(w * (A - B)) / sum(w)`.

    Lấy mẫu lại nguyên cụm (ví dụ `item_id`) thay vì từng chuỗi, vì cùng một sản phẩm ở nhiều cửa
    hàng có sai số tương quan; coi các chuỗi là độc lập sẽ cho khoảng tin cậy quá hẹp.

    Tham số:
        scores_a: Mảng 1D `RMSSE` từng chuỗi của mô hình A.
        scores_b: Mảng 1D `RMSSE` từng chuỗi của mô hình B.
        weights: Mảng 1D trọng số doanh thu không âm, tổng dương.
        clusters: Mảng 1D nhãn cụm của từng chuỗi (cần ít nhất 2 cụm).
        n_boot: Số lần lấy mẫu lặp lại.
        alpha: Mức ý nghĩa.
        seed: Hạt giống ngẫu nhiên.

    Trả về:
        Bộ ba `(point_est, ci_low, ci_high)`.

    Ngoại lệ:
        ValueError: Nếu tham số sai miền hoặc các mảng không hợp lệ.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    labels = np.asarray(clusters)
    if arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError("scores_a must be a non-empty 1D array")
    if not (arr_a.shape == arr_b.shape == w.shape == labels.shape):
        raise ValueError("scores_a, scores_b, weights and clusters must share the same 1D shape")
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all() and np.isfinite(w).all()):
        raise ValueError("scores and weights must be finite")
    if np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("weights must be non-negative with a positive sum")

    # Cộng dồn tử và mẫu theo cụm một lần, sau đó mỗi vòng chỉ lấy mẫu lại trên số cụm.
    codes, uniques = pd.factorize(labels)
    n_clusters = len(uniques)
    if np.any(codes < 0) or n_clusters < 2:
        raise ValueError("clusters must be non-null with at least 2 distinct labels")
    numer = np.bincount(codes, weights=w * (arr_a - arr_b), minlength=n_clusters)
    denom = np.bincount(codes, weights=w, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        # Mẫu chỉ gồm cụm trọng số 0 không xác định được tỷ số nên phải rút lại.
        while True:
            idx = rng.integers(0, n_clusters, size=n_clusters)
            total = denom[idx].sum()
            if total > 0.0:
                break
        boot[b] = numer[idx].sum() / total

    ci_low, ci_high = np.percentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(numer.sum() / denom.sum()), float(ci_low), float(ci_high)


def diebold_mariano_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int = M5_FORECAST_HORIZON,
) -> tuple[float, float]:
    """Kiểm định Diebold–Mariano hai phía trên hai chuỗi tổn thất theo ngày.

    Phương sai dài hạn dùng trọng số Bartlett (Newey–West) với `horizon - 1` độ trễ để luôn không
    âm, kèm hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold và phân phối `t(n - 1)`.

    Tham số:
        loss_a: Mảng 1D tổn thất từng ngày của mô hình A theo thứ tự thời gian.
        loss_b: Mảng 1D tổn thất từng ngày của mô hình B cùng độ dài.
        horizon: Chân trời dự báo, quyết định số độ trễ tự tương quan.

    Trả về:
        Bộ đôi `(dm_stat, p_value)`; `dm_stat < 0` nghĩa là mô hình A có tổn thất thấp hơn.

    Ngoại lệ:
        ValueError: Nếu dữ liệu không hợp lệ hoặc có ít hơn `2 * horizon` ngày.
    """
    arr_a = np.asarray(loss_a, dtype=np.float64)
    arr_b = np.asarray(loss_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError("loss_a and loss_b must be 1D arrays of equal length")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    n = arr_a.size
    if n < max(2, 2 * horizon):
        raise ValueError(f"At least {max(2, 2 * horizon)} days are required, got {n}")
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        raise ValueError("loss_a and loss_b must be finite")

    diff = arr_a - arr_b
    if np.ptp(diff) == 0.0:
        # Hiệu hằng số có phương sai 0: hoặc giống hệt nhau, hoặc lệch tuyệt đối một chiều.
        return (0.0, 1.0) if diff[0] == 0.0 else (float(np.copysign(np.inf, diff[0])), 0.0)

    mean_diff = float(diff.mean())
    centered = diff - mean_diff
    long_run_var = float(centered @ centered) / n
    for lag in range(1, horizon):
        gamma = float(centered[lag:] @ centered[:-lag]) / n
        long_run_var += 2.0 * (1.0 - lag / horizon) * gamma

    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    dm_stat = float(hln * mean_diff / np.sqrt(long_run_var / n))
    return dm_stat, float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))


def check_satisficing_metrics(
    metrics: dict[str, float],
    thresholds: dict[str, float],
) -> dict[str, bool]:
    """Đánh giá các chỉ số thỏa mãn (Satisficing Metrics) theo ngưỡng trên/dưới.

    Theo khung Andrew Ng: ngoài chỉ số tối ưu `WRMSSE`, mô hình phải vượt qua 3 ràng buộc
    cốt lõi về thời gian huấn luyện, bộ nhớ RAM đỉnh và tính không âm của dự báo (hỗ trợ
    thêm khóa độ trễ tùy chọn nếu được truyền vào).

    Tham số:
        metrics: Từ điển các giá trị đo được từ lần chạy.
        thresholds: Từ điển ngưỡng cho phép tương ứng.

    Trả về:
        Từ điển kết quả boolean cho từng ràng buộc và khóa tổng hợp `all_passed`.
    """
    results: dict[str, bool] = {}
    if "train_time_sec" in metrics and "max_train_time_sec" in thresholds:
        results["train_time_ok"] = (
            float(metrics["train_time_sec"]) <= float(thresholds["max_train_time_sec"])
        )
    if "peak_ram_mb" in metrics and "max_ram_mb" in thresholds:
        results["ram_ok"] = float(metrics["peak_ram_mb"]) <= float(thresholds["max_ram_mb"])
    if "p95_latency_ms" in metrics and "max_latency_ms" in thresholds:
        results["latency_ok"] = (
            float(metrics["p95_latency_ms"]) <= float(thresholds["max_latency_ms"])
        )
    if "min_pred" in metrics:
        min_allowed = float(thresholds.get("min_pred", 0.0))
        results["non_negative_ok"] = float(metrics["min_pred"]) >= min_allowed

    results["all_passed"] = bool(results) and all(results.values())
    return results


def generate_error_analysis_template(
    error_df: pd.DataFrame,
    n_samples: int = 100,
    seed: int = DEFAULT_SEED,
    rank_by: str | None = None,
    stratify_by: str | None = None,
) -> pd.DataFrame:
    """Lấy mẫu lỗi tất định và gắn 5 cột phân loại nguyên nhân lỗi chuẩn M5.

    Tham số:
        error_df: DataFrame chứa các dòng dự báo kèm sai số để rà soát thủ công.
        n_samples: Số mẫu lỗi tối đa cần lấy (mặc định `100` mẫu cho phân tích lỗi Giai đoạn 5).
        seed: Hạt giống ngẫu nhiên đảm bảo tái lập bộ mẫu (chỉ dùng khi không có `rank_by`).
        rank_by: Nếu có, chọn các dòng có giá trị cột này lớn nhất thay vì lấy ngẫu nhiên.
        stratify_by: Dùng cùng `rank_by`: chia đều số mẫu cho từng giá trị của cột này (ví dụ
            `fold`), để một giai đoạn khó không chiếm hết bộ mẫu.

    Trả về:
        Bản sao DataFrame đã lấy mẫu, kèm 5 cột boolean phân loại lỗi và cột `notes`.

    Ngoại lệ:
        ValueError: Nếu `n_samples < 1`, dùng `stratify_by` mà thiếu `rank_by`, hoặc `n_samples`
            không chia hết cho số tầng.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if stratify_by is not None and rank_by is None:
        raise ValueError("stratify_by requires rank_by")

    sample_size = min(n_samples, len(error_df))
    if rank_by is not None:
        ranked = error_df.sort_values(rank_by, ascending=False, kind="mergesort")
        if stratify_by is None:
            sampled = ranked.head(sample_size).copy()
        else:
            n_strata = error_df[stratify_by].nunique()
            if n_samples % n_strata:
                raise ValueError(f"n_samples={n_samples} is not divisible by {n_strata} strata")
            sampled = ranked.groupby(stratify_by, sort=False).head(n_samples // n_strata).copy()
    elif sample_size > 0:
        sampled = error_df.sample(n=sample_size, random_state=seed).copy()
    else:
        sampled = error_df.copy()
    for col in ERROR_TAXONOMY:
        sampled[col] = False
    sampled["notes"] = ""
    return sampled


def _longest_true_run(mask: np.ndarray) -> np.ndarray:
    """Độ dài chuỗi `True` liên tiếp dài nhất trên từng hàng của mảng 2D."""
    longest = np.zeros(mask.shape[0], dtype=np.int64)
    current = np.zeros(mask.shape[0], dtype=np.int64)
    for col in range(mask.shape[1]):
        current = np.where(mask[:, col], current + 1, 0)
        longest = np.maximum(longest, current)
    return longest


def suggest_error_causes(
    history: np.ndarray,
    history_prices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prices: np.ndarray,
    event_days: np.ndarray,
    snap_days: np.ndarray,
) -> pd.DataFrame:
    """Gợi ý nguyên nhân lỗi cho từng chuỗi bằng luật cố định; một chuỗi có thể có nhiều nhãn.

    Nhãn chỉ là **gợi ý** cho người rà soát: luật nhìn thấy dấu hiệu, không chứng minh quan hệ nhân
    quả. Ngưỡng đặt theo dấu hiệu ở kế hoạch §5.1. Riêng `holiday_event_shift` dễ dính ngẫu nhiên ở
    chuỗi bán thưa; xem `measure_holiday_placebo()` trong `stage5.py` để biết mức nền.

    - `stockout_zero_inflation`: chuỗi đang bán đều (trung bình 56 ngày `>= 1`, ít nhất 70% số ngày
      có bán) nhưng có `>= 7` ngày 0 liên tiếp trong kỳ dự báo hoặc trong 28 ngày ngay trước đó.
    - `promo_price_spike`: giá trong kỳ dự báo thấp hơn giá cuối Train từ 10% trở lên, và doanh số
      thật những ngày đó cao hơn dự báo.
    - `holiday_event_shift`: ngày sự kiện ±1 hoặc ngày SNAP chiếm ít nhất nửa tổng sai số bình
      phương và gấp `>= 1.5` lần tỷ lệ số ngày của chúng.
    - `cold_start_new_item`: dưới 56 ngày có giá bán trong Train.
    - `outlier_bulk_order`: có ngày bán từ 10 cái trở lên, vượt trung bình 56 ngày cộng 5 độ lệch
      chuẩn, không sát sự kiện, không giảm giá, và riêng ngày đó chiếm `>= 30%` tổng sai số bình
      phương. Thiếu mức 10 cái thì chuỗi gần như không bán sẽ bị gắn nhãn chỉ vì bán được 1 cái.

    Tham số:
        history: Doanh số Train `(n, n_train)`, cần ít nhất 56 ngày.
        history_prices: Giá Train cùng kích thước, `NaN` khi chưa mở bán.
        y_true: Doanh số thật kỳ dự báo `(n, horizon)`.
        y_pred: Dự báo cùng kích thước với `y_true`.
        prices: Giá niêm yết kỳ dự báo cùng kích thước với `y_true`.
        event_days: Mặt nạ boolean `(horizon,)` của ngày có sự kiện.
        snap_days: Mặt nạ boolean `(n, horizon)` của ngày SNAP theo bang của chuỗi.

    Trả về:
        DataFrame boolean `n` dòng với các cột `ERROR_TAXONOMY`.

    Ngoại lệ:
        ValueError: Nếu kích thước các mảng không khớp hoặc lịch sử ngắn hơn 56 ngày.
    """
    if not (y_true.shape == y_pred.shape == prices.shape == snap_days.shape):
        raise ValueError("y_true, y_pred, prices and snap_days must share the same shape")
    if history.shape != history_prices.shape or history.shape[0] != y_true.shape[0]:
        raise ValueError("history and history_prices must match y_true rows")
    if history.shape[1] < 56:
        raise ValueError(f"history must cover at least 56 days, got {history.shape[1]}")
    if event_days.shape != (y_true.shape[1],):
        raise ValueError(f"event_days must have shape ({y_true.shape[1]},)")

    recent = history[:, -56:].astype(np.float64)
    recent_mean, recent_std = recent.mean(axis=1), recent.std(axis=1)
    sq_err = (y_true.astype(np.float64) - y_pred) ** 2
    total = sq_err.sum(axis=1)
    safe_total = np.where(total > 0.0, total, 1.0)

    steady = (recent_mean >= 1.0) & ((recent > 0.0).mean(axis=1) >= 0.7)
    zero_run = np.maximum(_longest_true_run(y_true == 0), _longest_true_run(recent[:, -28:] == 0))

    last_price = history_prices[:, -1][:, None]
    discounted = prices <= 0.9 * last_price  # `NaN` so sánh cho `False`.
    promo_gap = np.where(discounted, y_true - y_pred, 0.0).sum(axis=1)

    near_event = event_days.copy()
    near_event[1:] |= event_days[:-1]
    near_event[:-1] |= event_days[1:]

    def dominates(mask: np.ndarray) -> np.ndarray:
        share = np.where(mask, sq_err, 0.0).sum(axis=1) / safe_total
        return (share >= 0.5) & (share >= 1.5 * mask.mean(axis=1))

    near_event_2d = np.broadcast_to(near_event, y_true.shape)
    bulk = (
        (y_true >= 10.0)
        & (y_true > (recent_mean + 5.0 * recent_std)[:, None])
        & ~near_event_2d
        & ~discounted
        & (sq_err >= 0.3 * safe_total[:, None])
    )
    return pd.DataFrame(
        {
            "stockout_zero_inflation": steady & (zero_run >= 7),
            "promo_price_spike": discounted.any(axis=1) & (promo_gap > 0.0),
            "holiday_event_shift": dominates(near_event_2d) | dominates(snap_days),
            "cold_start_new_item": np.isfinite(history_prices).sum(axis=1) < 56,
            "outlier_bulk_order": bulk.any(axis=1),
        }
    )[list(ERROR_TAXONOMY)]


def run_evaluation(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
    steps: Sequence[str] | None = None,
) -> None:
    """Chạy đánh giá Giai đoạn 5 trên OOF (`d_1..d_1913`) qua `stage5.run_stage5()`.

    Không bao giờ đọc nhãn Test: tập Test chỉ đi qua `final_test.py`, nơi từ chối mở lần hai.

    Tham số:
        config: Cấu hình ghi đè; `data.valid_end_day` không được vượt `1913`.
        paths: Đường dẫn thư mục dự án; mặc định suy ra từ vị trí module.
        steps: Các bước của `stage5`; mặc định `stage5.DEFAULT_STEPS`.

    Ngoại lệ:
        ValueError: Nếu cấu hình đòi dữ liệu thuộc tập Test (`L1.1`).
        RuntimeError: Nếu điểm OOF tính lại không khớp `reports/experiments.csv`.
    """
    # `stage5` import ngược lại module này nên chỉ nạp khi chạy.
    from m5_forecasting.dataset import STAGE2_MAX_VALID_DAY
    from m5_forecasting.stage5 import DEFAULT_STEPS, run_stage5

    data_cfg = (config or {}).get("data") or {}
    valid_end_day = int(data_cfg.get("valid_end_day", STAGE2_MAX_VALID_DAY))
    if valid_end_day > STAGE2_MAX_VALID_DAY:
        raise ValueError(
            f"valid_end_day={valid_end_day} reaches the sealed Test window; "
            f"run_evaluation() only scores OOF up to d_{STAGE2_MAX_VALID_DAY}."
        )
    if run_stage5(steps if steps is not None else DEFAULT_STEPS, paths, config) != 0:
        raise RuntimeError("Rescored OOF does not match reports/experiments.csv.")


if __name__ == "__main__":
    run_evaluation()

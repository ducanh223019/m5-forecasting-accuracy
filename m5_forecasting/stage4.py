"""Vòng lặp thực nghiệm khoa học 1-biến Giai đoạn 4 (`T05`: `E02..E10` — Quality Gate 4).

Thuộc nhánh `train` mở rộng cho Giai đoạn 4 do TV2 (Modeling, Experimentation & Tuning Lead)
phụ trách theo `docs/IMPLEMENTATION_PLAN.md` (§4) và `docs/RUBRIC_AND_TEAM_PLAN.md` (`T05`).

Các nguyên tắc chống rò rỉ và tái lập bắt buộc (`L1.1`–`L3.3`):
- Tuyệt đối không mở `sales_train_evaluation.csv` hay bất kỳ ngày nào trong `d_1914..d_1941`.
- Khóa cứng `data/processed/folds.csv` (5-fold Chronological Expanding Origin).
- Lọc số 0 cấu trúc (`E02`): chỉ tính tuần mở bán đầu `first_wm_yr_wk` trên tập Train từng fold.
- Đặc trưng trễ/trượt (`E03`): bắt buộc `min_lag >= 28` và tính độc lập từng chuỗi (`L3.1`/`L3.2`).
- Mã hóa mục tiêu Leave-One-Out (`E04`): fit nội bộ trên tập Train từng fold (`L1.2`).
- Đặc trưng giá & SNAP × `cat_id` (`E05`): nhân quả hoàn toàn, không chạm `sales` (`L2`).
- Đánh giá OOF Blending & Reconciliation (`E10`): tối ưu trọng số bằng Nested Leave-One-Fold-Out
  (LOFO) để loại trừ meta-overfitting trên chính các fold đánh giá.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _load_layered_config,
    _read_yaml_dict,
    _resolve_override_path,
    get_reproducibility_metadata,
    seed_everything,
)
from m5_forecasting.dataset import (
    STAGE2_MAX_VALID_DAY,
    _extract_sorted_day_columns,
    _validate_valid_end_day,
    load_stage2_raw_tables,
    validate_locked_folds_frame,
)
from m5_forecasting.evaluate import check_satisficing_metrics
from m5_forecasting.train import (
    E01_CATEGORICAL_INDICES,
    E01_EVENT_CATEGORICAL_COLS,
    E01_FEATURE_NAMES,
    E01_STATIC_CATEGORICAL_COLS,
    ExperimentRecord,
    M5HierarchyMatrixEvaluator,
    PeakRamTracker,
    _extract_fold_splits,
    build_price_matrix,
    log_experiment,
)

DEFAULT_LAGS: tuple[int, ...] = (28, 35, 42, 56)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28, 56)
DEFAULT_ROLLING_STD_WINDOWS: tuple[int, ...] = (7, 28)


def build_e03_lag_rolling_names(
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: Sequence[int] = DEFAULT_ROLLING_STD_WINDOWS,
) -> tuple[str, ...]:
    """Sinh danh sách tên đặc trưng `E03` nhất quán theo cấu hình `lags` và `rolling_windows`."""
    std_set = {int(w) for w in rolling_std_windows}
    names: list[str] = [f"lag_{int(lag)}" for lag in lags]
    for window in rolling_windows:
        w_int = int(window)
        names.append(f"roll_mean_{w_int}")
        if w_int in std_set:
            names.append(f"roll_std_{w_int}")
    names.extend(("roll_max_28", "zero_rate_28", "days_since_last_sale"))
    return tuple(names)


# Danh sách tên đặc trưng mở rộng cho từng đòn bẩy Giai đoạn 4 (E03, E04, E05).
E03_LAG_ROLLING_NAMES: tuple[str, ...] = build_e03_lag_rolling_names()

E04_LOO_TE_NAMES: tuple[str, ...] = (
    "te_item_store",
    "te_dept_store_wday",
    "te_item_wday",
    "te_item_event",
)

E05_PRICE_SNAP_NAMES: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
    "snap_active",
    "snap_x_foods",
    "days_to_next_event",
)


@dataclass(frozen=True)
class Stage4FeatureSpec:
    """Cấu hình bật/tắt từng nhóm đặc trưng 1-biến cho các thí nghiệm `E02..E09`."""

    filter_structural_zeros: bool = False
    use_lag_rolling: bool = False
    use_loo_te: bool = False
    use_price_snap_interactions: bool = False

    def feature_names(
        self,
        lags: Sequence[int] = DEFAULT_LAGS,
        rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    ) -> list[str]:
        """Trả về danh sách tên đặc trưng đầy đủ theo thứ tự cố định."""
        names = list(E01_FEATURE_NAMES)
        if self.use_lag_rolling:
            names.extend(build_e03_lag_rolling_names(lags=lags, rolling_windows=rolling_windows))
        if self.use_loo_te:
            names.extend(E04_LOO_TE_NAMES)
        if self.use_price_snap_interactions:
            names.extend(E05_PRICE_SNAP_NAMES)
        return names

    def categorical_indices(self) -> list[int]:
        """Chỉ số các cột danh mục (giữ nhất quán tuyệt đối với `E01_CATEGORICAL_INDICES`)."""
        return list(E01_CATEGORICAL_INDICES)


def apply_causal_release_zero_mask(
    pred_2d: np.ndarray,
    val_prices_2d: np.ndarray,
) -> np.ndarray:
    """Áp ràng buộc nhân quả `L2`: SKU chưa mở bán (`sell_price` `NaN`/`<=0`) có dự báo `0.0`.

    Không đọc `sales`, chỉ dùng giá bán niêm yết đã biết tại thời điểm suy luận.
    """
    clipped = np.clip(np.asarray(pred_2d, dtype=np.float64), 0.0, None)
    prices = np.asarray(val_prices_2d, dtype=np.float64)
    unreleased = np.isnan(prices) | (prices <= 0.0)
    return np.where(unreleased, 0.0, clipped)


def compute_train_release_mask(
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    train_col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mặt nạ hoạt động nhân quả `tr_active_2d` chỉ từ giá bán của Train fold (`L1.2`/`L2`).

    Khớp hoàn toàn định nghĩa của `StructuralZeroTransformer`: một ô `(series, day)` thuộc tập
    Train được giữ lại khi và chỉ khi `wm_yr_wk[day] >= first_wm_yr_wk_in_train[series]`.
    Bất biến với thứ tự chỉ số trong `train_col_indices`.

    Tham số:
        price_mat: Ma trận giá `(n_series, n_days)` (`NaN` ở tuần chưa mở bán).
        day_wm_yr_wk: Vector tuần `wm_yr_wk` độ dài `n_days`.
        train_col_indices: Mảng chỉ số cột ngày thuộc Train fold.

    Trả về:
        Bộ `(tr_active_2d, first_wk_train)` với `tr_active_2d` có shape `(n_series, len(tr_idx))`
        và `first_wk_train` shape `(n_series,)` (`-1` nếu SKU chưa từng có giá trong Train fold).
    """
    tr_idx = np.asarray(train_col_indices, dtype=np.int64)
    if tr_idx.size == 0:
        raise ValueError("train_col_indices must not be empty")

    tr_prices = price_mat[:, tr_idx]
    tr_has_price = (~np.isnan(tr_prices)) & (tr_prices > 0.0)
    any_priced = tr_has_price.any(axis=1)

    tr_weeks = np.asarray(day_wm_yr_wk[tr_idx], dtype=np.int64)
    sentinel = np.iinfo(np.int64).max
    min_wk = np.where(tr_has_price, tr_weeks[None, :], sentinel).min(axis=1)
    first_wk_train = np.where(any_priced, min_wk, -1)
    tr_active_2d = (first_wk_train[:, None] >= 0) & (tr_weeks[None, :] >= first_wk_train[:, None])
    return tr_active_2d, first_wk_train


def _shift_2d_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    """Dịch ma trận 2D `(n_series, n_days)` sang phải đúng `lag` ngày theo từng chuỗi."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if lag < arr.shape[1]:
        out[:, lag:] = arr[:, :-lag]
    return out


def _causal_rolling_mean_std(
    shifted_2d: np.ndarray,
    window: int,
    compute_std: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Tính `roll_mean` (và tùy chọn `roll_std` với `ddof=0`) nhân quả trên ma trận đã dịch.

    Khớp hoàn toàn `CausalLagRollingTransformer`: `min_periods=1`, `ddof=0`, và `roll_std` điền
    `0.0` tại các ô chỉ có 0–1 điểm hợp lệ (giống `.std(ddof=0).fillna(0.0)`).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    _, n_days = shifted_2d.shape
    valid = (~np.isnan(shifted_2d)).astype(np.float64)
    zeroed = np.where(np.isnan(shifted_2d), 0.0, shifted_2d).astype(np.float64)

    cs_sum = np.cumsum(zeroed, axis=1)
    cs_cnt = np.cumsum(valid, axis=1)
    if window < n_days:
        w_sum = cs_sum.copy()
        w_sum[:, window:] -= cs_sum[:, :-window]
        w_cnt = cs_cnt.copy()
        w_cnt[:, window:] -= cs_cnt[:, :-window]
    else:
        w_sum = cs_sum
        w_cnt = cs_cnt

    safe_cnt = np.where(w_cnt > 0.0, w_cnt, 1.0)
    mean_f64 = np.where(w_cnt > 0.0, w_sum / safe_cnt, np.nan)
    mean_f32 = mean_f64.astype(np.float32)

    if not compute_std:
        return mean_f32, None

    cs_sq = np.cumsum(zeroed * zeroed, axis=1)
    if window < n_days:
        w_sq = cs_sq.copy()
        w_sq[:, window:] -= cs_sq[:, :-window]
    else:
        w_sq = cs_sq

    # Dùng ddof=0 và kẹp phương sai >= 0.0 tránh nhiễu làm tròn âm nhỏ (~ -1e-12).
    var_f64 = np.where(w_cnt > 0.0, np.maximum(w_sq / safe_cnt - mean_f64 * mean_f64, 0.0), 0.0)
    std_f32 = np.sqrt(var_f64).astype(np.float32)
    return mean_f32, std_f32


def _causal_rolling_max(shifted_2d: np.ndarray, window: int, chunk_days: int = 256) -> np.ndarray:
    """Tính `roll_max` nhân quả theo từng chuỗi trên ma trận đã dịch mà không tốn nhiều RAM."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    n_series, n_days = shifted_2d.shape
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    if n_days == 0:
        return out

    padded = np.full((n_series, n_days + window - 1), -np.inf, dtype=np.float32)
    padded[:, window - 1 :] = np.where(np.isnan(shifted_2d), -np.inf, shifted_2d)

    step = max(1, int(chunk_days))
    for start in range(0, n_days, step):
        end = min(start + step, n_days)
        # Cửa sổ trượt độ dài `window` cho đoạn ngày `[start, end)`.
        seg = padded[:, start : end + window - 1]
        win_view = sliding_window_view(seg, window_shape=window, axis=1)
        seg_max = np.max(win_view, axis=-1)
        out[:, start:end] = np.where(np.isneginf(seg_max), np.nan, seg_max)
    return out


def compute_causal_lag_rolling_2d(
    sales_mat: np.ndarray,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    min_lag: int = M5_FORECAST_HORIZON,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: tuple[int, ...] = DEFAULT_ROLLING_STD_WINDOWS,
) -> dict[str, np.ndarray]:
    """Tính các đặc trưng trễ, thống kê trượt và gián đoạn nhân quả 2D (`L3.1` & `L3.2`).

    Cưỡng chế `min_lag >= 1`, `min(lags) >= min_lag` (mặc định `28` cho dự báo trực tiếp M5) và
    `rolling_windows` dương. Mọi phép dịch đều thực hiện độc lập trên từng hàng chuỗi `axis=1`,
    bảo đảm không rò rỉ giữa các SKU (`L3.2`) và không nhìn dữ liệu sau `t - min_lag` (`L3.1`).
    """
    if min_lag < 1:
        raise ValueError(f"min_lag must be >= 1, got {min_lag}")
    if not lags or min(lags) < min_lag:
        raise ValueError(
            f"Causal violation (L3.1): lags={lags} must be non-empty with min(lags) >= {min_lag}"
        )
    if any(int(w) < 1 for w in rolling_windows):
        raise ValueError(f"All rolling_windows must be >= 1, got {rolling_windows}")

    sales_f32 = np.asarray(sales_mat, dtype=np.float32)
    if sales_f32.ndim != 2 or sales_f32.shape[0] == 0 or sales_f32.shape[1] == 0:
        raise ValueError(f"sales_mat must be a non-empty 2D array; got {sales_f32.shape}")

    _, n_days = sales_f32.shape
    base_shifted = _shift_2d_causal(sales_f32, min_lag)

    feats: dict[str, np.ndarray] = {}
    for lag in lags:
        lag_i = int(lag)
        feats[f"lag_{lag_i}"] = (
            base_shifted if lag_i == min_lag else _shift_2d_causal(sales_f32, lag_i)
        )

    std_set = {int(w) for w in rolling_std_windows}
    for window in rolling_windows:
        w_int = int(window)
        need_std = w_int in std_set
        rm, rs = _causal_rolling_mean_std(base_shifted, window=w_int, compute_std=need_std)
        feats[f"roll_mean_{w_int}"] = rm
        if need_std:
            feats[f"roll_std_{w_int}"] = rs if rs is not None else np.zeros_like(rm)

    feats["roll_max_28"] = _causal_rolling_max(base_shifted, window=28)

    # Tỷ lệ ngày bán bằng 0 trong cửa sổ 28 ngày đã dịch `min_lag` (đặc trưng độ thưa/stockout).
    is_zero_shifted = np.where(
        np.isnan(base_shifted),
        np.nan,
        (base_shifted == 0.0).astype(np.float32),
    ).astype(np.float32)
    zero_rate_28, _ = _causal_rolling_mean_std(is_zero_shifted, window=28, compute_std=False)
    feats["zero_rate_28"] = zero_rate_28

    # Số ngày kể từ lần bán dương gần nhất tính tại mốc nhân quả `t - min_lag`.
    day_grid = np.arange(n_days, dtype=np.int32)[None, :]
    pos_day = np.where(sales_f32 > 0.0, day_grid, -1)
    last_pos = np.maximum.accumulate(pos_day, axis=1)
    gap_days = np.where(last_pos >= 0, day_grid - last_pos, np.nan).astype(np.float32)
    feats["days_since_last_sale"] = _shift_2d_causal(gap_days, min_lag)
    return feats


def compute_price_calendar_snap_2d(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    event_dist_cap: float = 30.0,
    include_daily_momentum: bool = True,
) -> dict[str, Any]:
    """Tính các đặc trưng lịch chu kỳ, động lượng giá nhân quả và tương tác `SNAP × cat_id` (`L2`).

    Tuyệt đối không sử dụng cột `sales`: mọi thống kê giá (`price_rel_to_hist`, `price_rel_to_max`,
    `price_momentum*`, `price_rel_to_dept`) đều chỉ nhìn giá từ `d_1` đến đúng ngày hiện tại `t`.
    """
    n_series, n_days = price_mat.shape
    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    cal_sub = cal_indexed.loc[list(day_cols)]

    wday = cal_sub["wday"].to_numpy(dtype=np.float64)
    month = cal_sub["month"].to_numpy(dtype=np.float64)
    wday_angle = 2.0 * np.pi * (wday - 1.0) / 7.0
    month_angle = 2.0 * np.pi * (month - 1.0) / 12.0

    # Trong lịch M5, wday=1 là Thứ Bảy và wday=2 là Chủ Nhật (đã xác nhận ở EDA GĐ 2).
    is_weekend = np.isin(wday.astype(np.int32), (1, 2)).astype(np.float32)

    # Khoảng cách xác định đến/từ sự kiện `event_name_1` nằm trong phạm vi `day_cols` (chống L1.1).
    if "event_name_1" in cal_sub.columns:
        has_event = cal_sub["event_name_1"].notna().to_numpy(dtype=bool)
    else:
        has_event = np.zeros(n_days, dtype=bool)
    cap = float(event_dist_cap)
    day_idx = np.arange(n_days, dtype=np.int32)
    prev_ev = np.maximum.accumulate(np.where(has_event, day_idx, -1))
    days_since_prev = np.where(prev_ev >= 0, np.minimum(day_idx - prev_ev, cap), cap).astype(
        np.float32
    )
    next_ev_rev = np.minimum.accumulate(np.where(has_event[::-1], day_idx[::-1], n_days + int(cap)))
    next_ev = next_ev_rev[::-1]
    days_to_next = np.where(next_ev < n_days, np.minimum(next_ev - day_idx, cap), cap).astype(
        np.float32
    )

    # Động lượng & chuẩn hóa giá nhân quả 2D trên `price_mat` (chỉ nhìn <= t, không dùng sales).
    p_f64 = np.asarray(price_mat, dtype=np.float64)
    valid_p = (~np.isnan(p_f64)) & (p_f64 > 0.0)
    safe_p = np.where(valid_p, p_f64, 0.0)
    cum_sum = np.cumsum(safe_p, axis=1)
    cum_cnt = np.cumsum(valid_p.astype(np.float64), axis=1)
    exp_mean = np.where(cum_cnt > 0.0, cum_sum / np.where(cum_cnt > 0.0, cum_cnt, 1.0), np.nan)
    price_rel_to_hist = np.where(
        valid_p & (exp_mean > 0.0),
        (p_f64 / np.where(exp_mean > 0.0, exp_mean, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Giá đỉnh tích lũy nhân quả: < 0 khi đang giảm giá / khuyến mãi (promo proxy).
    exp_max = np.maximum.accumulate(np.where(valid_p, p_f64, 0.0), axis=1)
    price_rel_to_max = np.where(
        valid_p & (exp_max > 0.0),
        (p_f64 / np.where(exp_max > 0.0, exp_max, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Động lượng giá theo ngày (`shift(1)`, tùy chọn tiết kiệm RAM) và tuần (`shift(7)`).
    price_momentum: np.ndarray | None = None
    if include_daily_momentum:
        prev_1d = np.full_like(p_f64, np.nan)
        if n_days > 1:
            prev_1d[:, 1:] = p_f64[:, :-1]
        valid_p1 = valid_p & (~np.isnan(prev_1d)) & (prev_1d > 0.0)
        price_momentum = np.where(
            valid_p1,
            (p_f64 - prev_1d) / np.where(valid_p1, prev_1d, 1.0),
            0.0,
        ).astype(np.float32)

    prev_7d = np.full_like(p_f64, np.nan)
    if n_days > 7:
        prev_7d[:, 7:] = p_f64[:, :-7]
    valid_p7 = valid_p & (~np.isnan(prev_7d)) & (prev_7d > 0.0)
    price_momentum_7d = np.where(
        valid_p7,
        (p_f64 - prev_7d) / np.where(valid_p7, prev_7d, 1.0),
        0.0,
    ).astype(np.float32)

    # Tỷ số giá tương đối so với trung bình cùng `dept_id` tại đúng ngày `t` (không dùng `sales`).
    dept_vals = sales_val_df["dept_id"].astype(str).to_numpy()
    dept_cats = sorted(set(dept_vals.tolist()))
    dept_codes = pd.Categorical(dept_vals, categories=dept_cats).codes
    price_rel_to_dept = np.zeros((n_series, n_days), dtype=np.float32)
    for d_code in range(len(dept_cats)):
        d_mask = dept_codes == d_code
        if not d_mask.any():
            continue
        sub_p = p_f64[d_mask]
        sub_v = valid_p[d_mask]
        cnt_t = np.sum(sub_v, axis=0)
        sum_t = np.sum(np.where(sub_v, sub_p, 0.0), axis=0)
        mean_t = np.where(cnt_t > 0, sum_t / np.where(cnt_t > 0, cnt_t, 1.0), np.nan)
        ok = sub_v & (mean_t[None, :] > 0.0)
        rel = np.where(ok, (sub_p / np.where(ok, mean_t[None, :], 1.0)) - 1.0, 0.0)
        price_rel_to_dept[d_mask] = rel.astype(np.float32)

    # Mảng tĩnh phục vụ tính nhanh `snap_active` và `snap × cat_id` theo bang & ngành hàng của SKU.
    state_arr = sales_val_df["state_id"].astype(str).to_numpy()
    cat_arr = sales_val_df["cat_id"].astype(str).to_numpy()
    state_idx = np.where(state_arr == "CA", 0, np.where(state_arr == "TX", 1, 2)).astype(np.int8)
    # Bảo vệ trường hợp bảng tổng hợp có tên bang khác ngoài CA/TX/WI: quy về CA=0.
    state_known = np.isin(state_arr, ("CA", "TX", "WI"))
    state_idx = np.where(state_known, state_idx, -1).astype(np.int8)

    snap_by_state = np.vstack(
        [
            cal_sub["snap_CA"].to_numpy(dtype=np.float32),
            cal_sub["snap_TX"].to_numpy(dtype=np.float32),
            cal_sub["snap_WI"].to_numpy(dtype=np.float32),
        ]
    )  # shape (3, n_days)

    mat_2d: dict[str, np.ndarray] = {
        "price_rel_to_hist": price_rel_to_hist,
        "price_momentum_7d": price_momentum_7d,
        "price_rel_to_max": price_rel_to_max,
        "price_rel_to_dept": price_rel_to_dept,
    }
    if price_momentum is not None:
        mat_2d["price_momentum"] = price_momentum

    return {
        "day_1d": {
            "wday_sin": np.sin(wday_angle).astype(np.float32),
            "wday_cos": np.cos(wday_angle).astype(np.float32),
            "month_sin": np.sin(month_angle).astype(np.float32),
            "month_cos": np.cos(month_angle).astype(np.float32),
            "is_weekend": is_weekend,
            "days_since_prev_event": days_since_prev,
            "days_to_next_event": days_to_next,
        },
        "mat_2d": mat_2d,
        "snap_by_state": snap_by_state,
        "state_snap_idx": state_idx,
        "is_foods": (cat_arr == "FOODS").astype(np.float32),
        "is_hobbies": (cat_arr == "HOBBIES").astype(np.float32),
        "is_household": (cat_arr == "HOUSEHOLD").astype(np.float32),
    }


def compute_in_fold_loo_te(
    train_groups: np.ndarray,
    train_y: np.ndarray,
    val_groups: np.ndarray,
    n_groups: int,
    smoothing: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mã hóa mục tiêu Leave-One-Out (`L1.2`) vector hóa bằng `np.bincount`.

    Khớp công thức toán học của `InFoldTargetEncoder.fit_transform()` trên Train và
    `InFoldTargetEncoder.transform()` trên Val (nhóm chưa thấy hoặc `g < 0` về `global_mean`).

    Tham số:
        train_groups: Mảng chỉ số nhóm nguyên `0..n_groups-1` của tập Train fold.
        train_y: Mảng nhãn doanh số `y` tương ứng của tập Train fold.
        val_groups: Mảng chỉ số nhóm nguyên của tập Val fold (`-1` nếu khóa chưa thấy ở Train).
        n_groups: Tổng số mã nhóm hợp lệ ở Train fold.
        smoothing: Hệ số làm mượt m-estimate (`>= 0.0`).

    Trả về:
        Bộ `(te_train_f32, te_val_f32)` kiểu `float32`.
    """
    if smoothing < 0.0:
        raise ValueError(f"smoothing must be >= 0.0, got {smoothing}")
    if len(train_groups) == 0 or len(train_groups) != len(train_y):
        raise ValueError("train_groups and train_y must be non-empty and of equal length")

    g_tr = np.asarray(train_groups, dtype=np.int64)
    if int(g_tr.min()) < 0:
        raise ValueError(f"train_groups must be non-negative; got min={int(g_tr.min())}")
    y_tr = np.asarray(train_y, dtype=np.float64)
    g_va = np.asarray(val_groups, dtype=np.int64)
    n_g = max(int(n_groups), int(g_tr.max()) + 1)

    global_mean = float(np.mean(y_tr))
    g_sums = np.bincount(g_tr, weights=y_tr, minlength=n_g).astype(np.float64)
    g_cnts = np.bincount(g_tr, minlength=n_g).astype(np.float64)

    # Train: Leave-One-Out trừ đúng y_i của dòng hiện tại để chặn tự rò rỉ (L1.2).
    row_sums = g_sums[g_tr]
    row_cnts = g_cnts[g_tr]
    loo_denom = (row_cnts - 1.0) + smoothing
    safe_loo_denom = np.where(loo_denom > 0.0, loo_denom, 1.0)
    te_tr = np.where(
        (row_cnts <= 1.0) | (loo_denom <= 0.0),
        global_mean,
        ((row_sums - y_tr) + smoothing * global_mean) / safe_loo_denom,
    ).astype(np.float32)

    # Val: dùng thống kê đầy đủ của Train fold; nhóm chưa thấy (cnt==0 hoặc g<0) -> global_mean.
    val_denom = g_cnts + smoothing
    safe_val_denom = np.where(val_denom > 0.0, val_denom, 1.0)
    val_lookup = np.where(
        (g_cnts > 0.0) & (val_denom > 0.0),
        (g_sums + smoothing * global_mean) / safe_val_denom,
        global_mean,
    )
    in_bounds = (g_va >= 0) & (g_va < n_g)
    safe_g_va = np.where(in_bounds, g_va, 0)
    te_va = np.where(in_bounds, val_lookup[safe_g_va], global_mean).astype(np.float32)
    return te_tr, te_va


class Stage4FeatureStore:
    """Kho dựng đặc trưng Giai đoạn 4 tiết kiệm RAM, không rò rỉ (`L1.1`–`L3.2`).

    Mở rộng trực tiếp nền 17 đặc trưng tĩnh + lịch + giá của `E01FeatureBuilder` với 4 công tắc
    độc lập phục vụ chuỗi thí nghiệm 1-biến `E02..E09`:
    - `filter_structural_zeros` (`E02`)
    - `use_lag_rolling` (`E03`)
    - `use_loo_te` (`E04`)
    - `use_price_snap_interactions` (`E05`)
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        sales_mat: np.ndarray,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
        lags: tuple[int, ...] = DEFAULT_LAGS,
        min_lag: int = M5_FORECAST_HORIZON,
        rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
        te_smoothing: float = 10.0,
        event_dist_cap: float = 30.0,
    ) -> None:
        """Khởi tạo bộ mã hóa tĩnh, vector lịch và cache lười cho các đặc trưng 2D."""
        self.sales_val_df = sales_val_df
        self.calendar_df = calendar_df
        self.sales_mat = np.asarray(sales_mat, dtype=np.float32)
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        self.day_cols = list(day_cols)
        self.n_series, self.n_days = self.sales_mat.shape
        self.lags = tuple(int(v) for v in lags)
        self.min_lag = int(min_lag)
        self.rolling_windows = tuple(int(w) for w in rolling_windows)
        self.e03_feature_names = build_e03_lag_rolling_names(
            lags=self.lags,
            rolling_windows=self.rolling_windows,
        )
        self.te_smoothing = float(te_smoothing)
        self.event_dist_cap = float(event_dist_cap)

        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != sales_mat shape {self.sales_mat.shape}"
            )

        # Mã hóa 5 cột danh mục tĩnh theo thứ tự từ điển tăng dần khớp tuyệt đối E01FeatureBuilder.
        self.static_codes_f32: list[np.ndarray] = []
        self.static_codes_i32: dict[str, np.ndarray] = {}
        self.static_cardinalities: dict[str, int] = {}
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.int32)
            self.static_codes_i32[col] = codes
            self.static_codes_f32.append(codes.astype(np.float32))
            self.static_cardinalities[col] = len(cats)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        cal_sub = cal_indexed.loc[self.day_cols]
        parsed_dates = pd.to_datetime(cal_sub["date"])

        self.day_wm_yr_wk = cal_sub["wm_yr_wk"].to_numpy(dtype=np.int32)
        self.wday_i32 = cal_sub["wday"].to_numpy(dtype=np.int32)
        self.wday = self.wday_i32.astype(np.float32)
        self.month = cal_sub["month"].to_numpy(dtype=np.float32)
        self.year = cal_sub["year"].to_numpy(dtype=np.float32)
        self.mday = parsed_dates.dt.day.to_numpy(dtype=np.float32)
        self.snap_ca = cal_sub["snap_CA"].to_numpy(dtype=np.float32)
        self.snap_tx = cal_sub["snap_TX"].to_numpy(dtype=np.float32)
        self.snap_wi = cal_sub["snap_WI"].to_numpy(dtype=np.float32)

        self.raw_events: dict[str, np.ndarray] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            if ev_col in cal_sub.columns:
                raw_series = cal_sub[ev_col]
                filled = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        # Cache lười để chỉ cấp phát RAM cho E03/E05 khi thí nghiệm thực sự bật nhóm đó.
        self._lag_rolling_cache: dict[str, np.ndarray] | None = None
        self._price_snap_cache: dict[str, Any] | None = None

    def feature_names_for_spec(self, spec: Stage4FeatureSpec) -> list[str]:
        """Trả về danh sách tên đặc trưng tương ứng `spec` và cấu hình `lags`/`rolling_windows`."""
        return spec.feature_names(lags=self.lags, rolling_windows=self.rolling_windows)

    def _ensure_lag_rolling_cache(self) -> dict[str, np.ndarray]:
        """Khởi tạo lười các ma trận đặc trưng trễ/trượt nhân quả 2D (`E03`)."""
        if self._lag_rolling_cache is None:
            self._lag_rolling_cache = compute_causal_lag_rolling_2d(
                self.sales_mat,
                lags=self.lags,
                min_lag=self.min_lag,
                rolling_windows=self.rolling_windows,
            )
        return self._lag_rolling_cache

    def _ensure_price_snap_cache(self) -> dict[str, Any]:
        """Khởi tạo lười nhóm đặc trưng giá, lịch chu kỳ và SNAP × `cat_id` (`E05`)."""
        if self._price_snap_cache is None:
            self._price_snap_cache = compute_price_calendar_snap_2d(
                sales_val_df=self.sales_val_df,
                calendar_df=self.calendar_df,
                price_mat=self.price_mat,
                day_cols=self.day_cols,
                event_dist_cap=self.event_dist_cap,
                include_daily_momentum=False,
            )
        return self._price_snap_cache

    def _fit_event_vocabs(self, train_col_indices: np.ndarray) -> dict[str, dict[str, int]]:
        """Học từ điển mã hóa sự kiện chỉ trên tập Train của fold hiện tại (`L1.2`)."""
        vocabs: dict[str, dict[str, int]] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            tr_vals = self.raw_events[ev_col][train_col_indices]
            uniq = sorted(set(tr_vals.tolist()) | {"NONE"})
            ordered = ["NONE"] + [v for v in uniq if v != "NONE"]
            vocabs[ev_col] = {val: idx for idx, val in enumerate(ordered)}
        return vocabs

    def build_fold_matrices(
        self,
        train_col_indices: np.ndarray,
        val_col_indices: np.ndarray,
        spec: Stage4FeatureSpec,
    ) -> dict[str, Any]:
        """Dựng trực tiếp `(X_tr, y_tr, X_va, y_va)` gọn RAM cho 1 fold theo `spec`.

        Bố cục thứ tự dòng khớp hoàn toàn `E01FeatureBuilder`: ngày-ngoài / chuỗi-trong.
        """
        tr_idx = np.asarray(train_col_indices, dtype=np.int64)
        va_idx = np.asarray(val_col_indices, dtype=np.int64)
        n_s = self.n_series
        n_tr_days = len(tr_idx)
        n_va_days = len(va_idx)

        feature_names = self.feature_names_for_spec(spec)
        n_features = len(feature_names)
        vocabs = self._fit_event_vocabs(tr_idx)

        # 1. Xác định các cặp (vị trí ngày trong tr_idx, chỉ số chuỗi) được giữ lại ở Train.
        if spec.filter_structural_zeros:
            tr_active_2d, _ = compute_train_release_mask(
                self.price_mat,
                self.day_wm_yr_wk,
                tr_idx,
            )
            tr_active_T = np.ascontiguousarray(tr_active_2d.T)
            act_d_pos, act_s_pos = np.nonzero(tr_active_T)
            act_d_pos = act_d_pos.astype(np.int32)
            act_s_pos = act_s_pos.astype(np.int32)
            n_tr_rows = int(len(act_d_pos))
            y_tr = self.sales_mat[:, tr_idx].T[tr_active_T].astype(np.float32, copy=False)
        else:
            tr_active_T = None
            n_tr_rows = n_tr_days * n_s
            act_d_pos = np.repeat(np.arange(n_tr_days, dtype=np.int32), n_s)
            act_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_tr_days)
            y_tr = self.sales_mat[:, tr_idx].T.reshape(-1).astype(np.float32, copy=False)

        n_va_rows = n_va_days * n_s
        va_d_pos = np.repeat(np.arange(n_va_days, dtype=np.int32), n_s)
        va_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_va_days)
        y_va = self.sales_mat[:, va_idx].T.reshape(-1).astype(np.float32, copy=False)

        X_tr = np.empty((n_tr_rows, n_features), dtype=np.float32)
        X_va = np.empty((n_va_rows, n_features), dtype=np.float32)

        # 2. Điền 17 đặc trưng nền E01 (cột 0..16).
        for j, static_arr in enumerate(self.static_codes_f32):
            X_tr[:, j] = static_arr[act_s_pos]
            X_va[:, j] = static_arr[va_s_pos]

        def _encode_ev(ev_col: str, col_idx: np.ndarray, unknown_val: int = 0) -> np.ndarray:
            vmap = vocabs[ev_col]
            vals = self.raw_events[ev_col][col_idx]
            return np.array([vmap.get(str(v), unknown_val) for v in vals], dtype=np.int32)

        ev1_tr_codes = _encode_ev("event_name_1", tr_idx, unknown_val=0)
        ev1_va_codes_feat = _encode_ev("event_name_1", va_idx, unknown_val=0)
        # Dùng -1 cho sự kiện Val chưa từng xuất hiện ở Train khi tính LOO TE `te_item_event`.
        ev1_va_codes_te = _encode_ev("event_name_1", va_idx, unknown_val=-1)

        cal_tr_list = (
            self.wday[tr_idx],
            self.month[tr_idx],
            self.year[tr_idx],
            self.mday[tr_idx],
            ev1_tr_codes.astype(np.float32),
            _encode_ev("event_type_1", tr_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", tr_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", tr_idx, 0).astype(np.float32),
            self.snap_ca[tr_idx],
            self.snap_tx[tr_idx],
            self.snap_wi[tr_idx],
        )
        cal_va_list = (
            self.wday[va_idx],
            self.month[va_idx],
            self.year[va_idx],
            self.mday[va_idx],
            ev1_va_codes_feat.astype(np.float32),
            _encode_ev("event_type_1", va_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", va_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", va_idx, 0).astype(np.float32),
            self.snap_ca[va_idx],
            self.snap_tx[va_idx],
            self.snap_wi[va_idx],
        )
        for j, (c_tr, c_va) in enumerate(zip(cal_tr_list, cal_va_list), start=5):
            X_tr[:, j] = c_tr[act_d_pos]
            X_va[:, j] = c_va[va_d_pos]

        def _extract_2d(mat_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tr_slice = mat_2d[:, tr_idx].T
            tr_vec = tr_slice[tr_active_T] if tr_active_T is not None else tr_slice.reshape(-1)
            va_vec = mat_2d[:, va_idx].T.reshape(-1)
            return tr_vec, va_vec

        X_tr[:, 16], X_va[:, 16] = _extract_2d(self.price_mat)
        col_ptr = 17

        # 3. Nhóm E03: các đặc trưng trễ & trượt nhân quả (lag >= min_lag).
        if spec.use_lag_rolling:
            lag_cache = self._ensure_lag_rolling_cache()
            for fname in self.e03_feature_names:
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(lag_cache[fname])
                col_ptr += 1

        # 4. Nhóm E04: 4 đặc trưng mã hóa mục tiêu LOO nội fold (L1.2).
        if spec.use_loo_te:
            item_codes = self.static_codes_i32["item_id"]
            dept_codes = self.static_codes_i32["dept_id"]
            store_codes = self.static_codes_i32["store_id"]
            n_items = self.static_cardinalities["item_id"]
            n_depts = self.static_cardinalities["dept_id"]
            n_stores = self.static_cardinalities["store_id"]

            wday_tr_0 = self.wday_i32[tr_idx] - 1
            wday_va_0 = self.wday_i32[va_idx] - 1

            # (a) te_item_store: mỗi hàng trong sales_mat là một cặp (item_id, store_id) duy nhất.
            te_tr_0, te_va_0 = compute_in_fold_loo_te(
                train_groups=act_s_pos,
                train_y=y_tr,
                val_groups=va_s_pos,
                n_groups=n_s,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_0
            X_va[:, col_ptr] = te_va_0
            col_ptr += 1

            # (b) te_dept_store_wday: (dept_id, store_id, wday).
            ds_codes = dept_codes * n_stores + store_codes
            g_dsw_tr = ds_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_dsw_va = ds_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_1, te_va_1 = compute_in_fold_loo_te(
                train_groups=g_dsw_tr,
                train_y=y_tr,
                val_groups=g_dsw_va,
                n_groups=n_depts * n_stores * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_1
            X_va[:, col_ptr] = te_va_1
            col_ptr += 1

            # (c) te_item_wday: (item_id, wday).
            g_iw_tr = item_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_iw_va = item_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_2, te_va_2 = compute_in_fold_loo_te(
                train_groups=g_iw_tr,
                train_y=y_tr,
                val_groups=g_iw_va,
                n_groups=n_items * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_2
            X_va[:, col_ptr] = te_va_2
            col_ptr += 1

            # (d) te_item_event: (item_id, event_name_1) với sự kiện lạ ở Val -> -1 (global_mean).
            n_ev1 = len(vocabs["event_name_1"])
            g_ie_tr = item_codes[act_s_pos] * n_ev1 + ev1_tr_codes[act_d_pos]
            ev1_va_expanded = ev1_va_codes_te[va_d_pos]
            g_ie_va = np.where(
                ev1_va_expanded >= 0,
                item_codes[va_s_pos] * n_ev1 + ev1_va_expanded,
                -1,
            )
            te_tr_3, te_va_3 = compute_in_fold_loo_te(
                train_groups=g_ie_tr,
                train_y=y_tr,
                val_groups=g_ie_va,
                n_groups=n_items * n_ev1,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_3
            X_va[:, col_ptr] = te_va_3
            col_ptr += 1

        # 5. Nhóm E05: 7 đặc trưng giá nhân quả, SNAP × cat_id & khoảng cách sự kiện (L2 sạch).
        if spec.use_price_snap_interactions:
            ps_cache = self._ensure_price_snap_cache()
            day_1d = ps_cache["day_1d"]
            mat_2d = ps_cache["mat_2d"]

            for name_2d in (
                "price_rel_to_hist",
                "price_momentum_7d",
                "price_rel_to_max",
                "price_rel_to_dept",
            ):
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(mat_2d[name_2d])
                col_ptr += 1

            # Tương tác SNAP theo đúng bang của chuỗi và ngành hàng chính `FOODS`.
            snap_by_state = ps_cache["snap_by_state"]  # (3, n_days)
            st_idx = ps_cache["state_snap_idx"]  # (n_series,)
            snap_tr_s = snap_by_state[:, tr_idx]
            snap_va_s = snap_by_state[:, va_idx]

            tr_st = st_idx[act_s_pos]
            va_st = st_idx[va_s_pos]
            snap_act_tr = np.where(
                tr_st >= 0,
                snap_tr_s[np.maximum(tr_st, 0), act_d_pos],
                0.0,
            ).astype(np.float32)
            snap_act_va = np.where(
                va_st >= 0,
                snap_va_s[np.maximum(va_st, 0), va_d_pos],
                0.0,
            ).astype(np.float32)

            X_tr[:, col_ptr] = snap_act_tr
            X_va[:, col_ptr] = snap_act_va
            col_ptr += 1

            foods_vec = ps_cache["is_foods"]
            X_tr[:, col_ptr] = snap_act_tr * foods_vec[act_s_pos]
            X_va[:, col_ptr] = snap_act_va * foods_vec[va_s_pos]
            col_ptr += 1

            ev_dist_arr = day_1d["days_to_next_event"]
            X_tr[:, col_ptr] = ev_dist_arr[tr_idx][act_d_pos]
            X_va[:, col_ptr] = ev_dist_arr[va_idx][va_d_pos]
            col_ptr += 1

        if col_ptr != n_features:
            raise RuntimeError(f"Feature column pointer mismatch: filled {col_ptr} != {n_features}")

        return {
            "X_tr": X_tr,
            "y_tr": y_tr,
            "X_va": X_va,
            "y_va": y_va,
            "feature_names": feature_names,
            "categorical_indices": spec.categorical_indices(),
            "n_train_rows": n_tr_rows,
            "n_val_rows": n_va_rows,
        }


def _resolve_stage4_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình `base` + `cv_temporal` + `baseline` + `local` + `stage4` + `config`."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml", "local.yaml", "stage4.yaml"),
        override=config,
    )


def _save_experiment_artifacts(
    exp_id: str,
    model_name: str,
    hypothesis: str,
    oof_preds: np.ndarray,
    fold_wrmsse: list[float],
    fold_level_wrmsse: dict[int, dict[int, float]],
    train_time_sec: float,
    peak_ram_mb: float,
    decision: Literal["keep", "discard", "baseline"],
    notes: str,
    extra_meta: dict[str, Any],
    paths: M5Paths,
    thresholds: dict[str, Any],
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Lưu mảng OOF `.npy`, metadata `.json`, kiểm tra Satisficing và ghi `experiments.csv`."""
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    oof_path = paths.models_dir / f"oof_{slug}_{model_name}.npy"
    meta_path = paths.models_dir / f"{slug}_{model_name}_meta.json"
    np.save(oof_path, oof_preds.astype(np.float32))

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    min_pred = float(np.min(oof_preds))
    sat = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(train_time_sec),
            "peak_ram_mb": float(peak_ram_mb),
            "min_pred": min_pred,
        },
        thresholds=thresholds,
    )

    result: dict[str, Any] = {
        "exp_id": exp_id,
        "hypothesis": hypothesis,
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": [float(v) for v in fold_wrmsse],
        "fold_level_wrmsse": fold_level_wrmsse,
        "train_time_sec": float(train_time_sec),
        "peak_ram_mb": float(peak_ram_mb),
        "min_pred": min_pred,
        "oof_mean": float(np.mean(oof_preds)),
        "all_preds_finite": bool(np.isfinite(oof_preds).all()),
        "decision": decision,
        "notes": notes,
        "satisficing": sat,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
        **extra_meta,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    if log_to_csv:
        record = ExperimentRecord(
            exp_id=exp_id,
            hypothesis=hypothesis,
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=float(train_time_sec),
            peak_ram_mb=float(peak_ram_mb),
            decision=decision,
            notes=notes,
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )
    return result


def _fold_checkpoint_dir(paths: M5Paths, exp_id: str, model_tag: str) -> Path:
    """Trả về thư mục checkpoint theo từng fold để phục hồi an toàn nếu tiến trình bị gián đoạn."""
    return paths.models_dir / ".checkpoints" / f"{exp_id.lower()}_{model_tag}"


def _load_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    expected_shape: tuple[int, int],
) -> tuple[dict[str, Any], np.ndarray] | None:
    """Đọc lại kết quả 1 fold đã hoàn tất nếu file metadata và dự báo `.npy` đều khớp kích thước."""
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    if not (meta_p.is_file() and pred_p.is_file()):
        return None
    try:
        with meta_p.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        pred = np.load(pred_p)
        if tuple(pred.shape) != expected_shape or not np.isfinite(pred).all():
            return None
        return meta, pred.astype(np.float32, copy=False)
    except Exception:
        return None


def _save_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    meta: dict[str, Any],
    pred_2d: np.ndarray,
) -> None:
    """Lưu checkpoint nguyên tử cho 1 fold vừa hoàn tất."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    np.save(pred_p, pred_2d.astype(np.float32))
    with meta_p.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)


def _cleanup_checkpoint_dir(ckpt_dir: Path) -> None:
    """Dọn thư mục checkpoint sau khi thí nghiệm đã ghi xong OOF và metadata đầy đủ."""
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)


def run_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    model_name: str,
    spec: Stage4FeatureSpec,
    lgb_params: dict[str, Any],
    n_estimators: int,
    early_stopping_rounds: int,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    extra_note: str = "",
) -> dict[str, Any]:
    """Chạy 1 thí nghiệm LightGBM 5-fold CV đầy đủ với kiểm soát RAM và tính tất định."""
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    params = dict(lgb_params)
    params.setdefault("metric", "rmse")
    params.setdefault("random_state", seed)
    params.setdefault("data_random_seed", seed)
    params.setdefault("feature_fraction_seed", seed)
    params.setdefault("bagging_seed", seed)
    params.setdefault("deterministic", True)
    params.setdefault("force_col_wise", True)
    params.setdefault("n_jobs", -1)
    params["verbose"] = -1
    if params.get("objective") != "tweedie":
        params.pop("tweedie_variance_power", None)

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    fold_train_rows: list[int] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, model_name)
    resumed_any = False

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(ckpt_dir, fold_id, (n_series, n_va))
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            fold_wrmsse.append(float(ck_meta["wrmsse"]))
            fold_level_wrmsse[fold_id] = {
                int(k): float(v) for k, v in ck_meta["level_wrmsse"].items()
            }
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            fold_train_rows.append(int(ck_meta["n_train_rows"]))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} (resumed): WRMSSE={fold_wrmsse[-1]:.4f}, "
                f"best_iter={fold_best_iters[-1]}, dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        y_va = mats["y_va"]
        fnames = mats["feature_names"]
        cats = mats["categorical_indices"]
        fold_train_rows.append(int(mats["n_train_rows"]))
        ram_tracker.sample()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            params=params,
            feature_name=fnames,
            categorical_feature=cats,
            free_raw_data=True,
        ).construct()
        del X_tr, y_tr
        mats["X_tr"] = None
        mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        dval = lgb.Dataset(
            X_va,
            label=y_va,
            reference=dtrain,
            params=params,
            feature_name=fnames,
            categorical_feature=cats,
            free_raw_data=False,
        ).construct()
        ram_tracker.sample()

        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=int(n_estimators),
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
        )
        ram_tracker.sample()

        best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else int(n_estimators)
        fold_best_iters.append(best_iter)
        raw_pred = booster.predict(X_va, num_iteration=best_iter)
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if spec.filter_structural_zeros:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_lgbm_fold_{fold_id}.txt"
            booster.save_model(str(mf), num_iteration=best_iter)
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "n_train_rows": int(fold_train_rows[-1]),
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
        )
        print(
            f"[{exp_id}] Fold {fold_id}: WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, rows={fold_train_rows[-1]:,}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del dtrain, dval, X_va, y_va, booster, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    note_parts = [
        f"obj={params['objective']}",
        f"p={params.get('tweedie_variance_power', 'N/A')}",
        f"n_feats={len(spec_fnames)}",
        f"n_est={n_estimators}",
        f"best_iters={fold_best_iters}",
        f"delta_vs_ref={delta:+.4f}",
        f"folds={[round(v, 4) for v in fold_wrmsse]}",
    ]
    if extra_note:
        note_parts.append(extra_note)

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name=model_name,
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes="; ".join(note_parts),
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "lgb_params": params,
            "n_estimators_budget": int(n_estimators),
            "early_stopping_rounds": int(early_stopping_rounds),
            "fold_best_iterations": fold_best_iters,
            "fold_times_sec": fold_times,
            "fold_train_rows": fold_train_rows,
            "reference_wrmsse": float(reference_wrmsse),
            "model_files": model_files,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_catboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Chạy thí nghiệm `E07` với họ mô hình CatBoost (Oblivious Trees, ưu tiên GPU / CPU)."""
    import catboost as cb

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    cb_cfg = cfg.get("stage4", {}).get("catboost", {})

    iterations = int(cb_cfg.get("iterations", 600))
    early_stopping = int(cb_cfg.get("early_stopping_rounds", 50))
    learning_rate = float(cb_cfg.get("learning_rate", 0.06))
    depth = int(cb_cfg.get("depth", 6))
    l2_leaf_reg = float(cb_cfg.get("l2_leaf_reg", 5.0))
    border_count = int(cb_cfg.get("border_count", 128))
    gpu_ram_part = float(cb_cfg.get("gpu_ram_part", 0.80))
    prefer_gpu = bool(cb_cfg.get("prefer_gpu", True))

    explicit_loss = cb_cfg.get("loss_function")
    if explicit_loss:
        loss_fn = str(explicit_loss)
    elif objective_name == "poisson":
        loss_fn = "Poisson"
    else:
        p_val = float(tweedie_power if tweedie_power is not None else 1.1)
        loss_fn = f"Tweedie:variance_power={p_val}"

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []
    used_task_type = "GPU" if prefer_gpu else "CPU"

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "catboost")
    resumed_any = False

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(ckpt_dir, fold_id, (n_series, n_va))
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            fold_wrmsse.append(float(ck_meta["wrmsse"]))
            fold_level_wrmsse[fold_id] = {
                int(k): float(v) for k, v in ck_meta["level_wrmsse"].items()
            }
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            used_task_type = str(ck_meta.get("task_type", used_task_type))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} ({used_task_type}, resumed): "
                f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                f"dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        y_va = mats["y_va"]
        ram_tracker.sample()

        def _fit_cb(
            task_type: str,
            b_cnt: int,
            x_train: np.ndarray,
            y_train: np.ndarray,
            x_val: np.ndarray,
            y_val: np.ndarray,
        ) -> cb.CatBoostRegressor:
            cb_kwargs: dict[str, Any] = {
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "loss_function": loss_fn,
                # Dùng chính hàm mất mát Tweedie/Poisson làm eval_metric vì CatBoost đánh giá
                # RMSE trên không gian log-margin thô (chưa qua exp()), làm dừng sớm ở cây 0.
                "eval_metric": loss_fn,
                "border_count": b_cnt,
                "random_seed": seed,
                "task_type": task_type,
                "early_stopping_rounds": early_stopping,
                "allow_writing_files": False,
                "verbose": 0,
            }
            if task_type == "GPU":
                cb_kwargs["gpu_ram_part"] = gpu_ram_part
            else:
                cb_kwargs["thread_count"] = -1
            model = cb.CatBoostRegressor(**cb_kwargs)
            model.fit(x_train, y_train, eval_set=(x_val, y_val), use_best_model=True)
            return model

        try:
            model = _fit_cb(used_task_type, border_count, X_tr, y_tr, X_va, y_va)
        except Exception:
            if used_task_type == "GPU":
                used_task_type = "CPU"
                model = _fit_cb("CPU", min(border_count, 128), X_tr, y_tr, X_va, y_va)
            else:
                raise
        ram_tracker.sample()

        raw_best = model.get_best_iteration()
        best_iter = int(raw_best) + 1 if raw_best is not None and raw_best >= 0 else int(
            model.tree_count_
        )
        fold_best_iters.append(best_iter)

        raw_pred = model.predict(X_va)
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if spec.filter_structural_zeros:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_catboost_fold_{fold_id}.cbm"
            model.save_model(str(mf))
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "task_type": used_task_type,
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
        )
        print(
            f"[{exp_id}] Fold {fold_id} ({used_task_type}): WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del X_tr, y_tr, X_va, y_va, model, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"CatBoost {used_task_type} ({loss_fn}, depth={depth}, lr={learning_rate}, "
        f"iters={iterations}, best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
        f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="catboost",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "catboost_params": {
                "loss_function": loss_fn,
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "border_count": border_count,
                "task_type": used_task_type,
            },
            "fold_best_iterations": fold_best_iters,
            "fold_times_sec": fold_times,
            "reference_wrmsse": float(reference_wrmsse),
            "model_files": model_files,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_xgboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Chạy thí nghiệm `E08` với họ mô hình XGBoost (`QuantileDMatrix`, CUDA + CPU dự phòng)."""
    import xgboost as xgb

    class _ChunkArrayIter(xgb.DataIter):
        """Bộ lặp cấp dữ liệu theo khối cho `QuantileDMatrix` nhằm hạn chế đỉnh VRAM."""

        def __init__(self, X_arr: np.ndarray, y_arr: np.ndarray, chunk_size: int) -> None:
            super().__init__()
            self._X = X_arr
            self._y = y_arr
            self._chunk = max(1, int(chunk_size))
            self._pos = 0

        def next(self, input_data: Any) -> int:
            if self._pos >= len(self._X):
                return 0
            end = min(self._pos + self._chunk, len(self._X))
            input_data(data=self._X[self._pos : end], label=self._y[self._pos : end])
            self._pos = end
            return 1

        def reset(self) -> None:
            self._pos = 0

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    xgb_cfg = cfg.get("stage4", {}).get("xgboost", {})

    n_estimators = int(xgb_cfg.get("n_estimators", 500))
    early_stopping = int(xgb_cfg.get("early_stopping_rounds", 50))
    max_bin = int(xgb_cfg.get("max_bin", 256))
    chunk_rows = int(xgb_cfg.get("chunk_rows", 5_000_000))
    prefer_gpu = bool(xgb_cfg.get("prefer_gpu", True))
    device = "cuda" if prefer_gpu else "cpu"

    xgb_obj = "count:poisson" if objective_name == "poisson" else "reg:tweedie"
    params: dict[str, Any] = {
        "objective": xgb_obj,
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": device,
        "learning_rate": float(xgb_cfg.get("learning_rate", 0.05)),
        "max_depth": int(xgb_cfg.get("max_depth", 8)),
        "min_child_weight": float(xgb_cfg.get("min_child_weight", 50.0)),
        "subsample": float(xgb_cfg.get("subsample", 0.8)),
        "colsample_bytree": float(xgb_cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(xgb_cfg.get("reg_alpha", 0.1)),
        "reg_lambda": float(xgb_cfg.get("reg_lambda", 1.0)),
        "max_bin": max_bin,
        "seed": seed,
    }
    if xgb_obj == "reg:tweedie":
        params["tweedie_variance_power"] = float(
            tweedie_power if tweedie_power is not None else 1.1
        )

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "xgboost")
    resumed_any = False

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        loaded = _load_fold_checkpoint(ckpt_dir, fold_id, (n_series, n_va))
        if loaded is not None:
            ck_meta, ck_pred = loaded
            resumed_any = True
            oof_preds[f_pos] = ck_pred
            fold_wrmsse.append(float(ck_meta["wrmsse"]))
            fold_level_wrmsse[fold_id] = {
                int(k): float(v) for k, v in ck_meta["level_wrmsse"].items()
            }
            fold_best_iters.append(int(ck_meta["best_iter"]))
            fold_times.append(float(ck_meta["fold_dt"]))
            params["device"] = str(ck_meta.get("device", params["device"]))
            ram_tracker.peak_mb = max(
                float(ram_tracker.peak_mb), float(ck_meta.get("peak_ram_mb", 0.0))
            )
            if save_models and ck_meta.get("model_file"):
                model_files.append(str(ck_meta["model_file"]))
            print(
                f"[{exp_id}] Fold {fold_id} ({params['device']}, resumed): "
                f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                f"dt={fold_times[-1]:.1f}s",
                flush=True,
            )
            continue

        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_tr = mats["X_tr"]
        y_tr = mats["y_tr"]
        X_va = mats["X_va"]
        y_va = mats["y_va"]
        ram_tracker.sample()

        dtrain = xgb.QuantileDMatrix(_ChunkArrayIter(X_tr, y_tr, chunk_rows), max_bin=max_bin)
        del X_tr, y_tr
        mats["X_tr"] = None
        mats["y_tr"] = None
        gc.collect()
        ram_tracker.sample()

        dval = xgb.QuantileDMatrix(X_va, label=y_va, ref=dtrain, max_bin=max_bin)
        try:
            bst = xgb.train(
                params=params,
                dtrain=dtrain,
                num_boost_round=n_estimators,
                evals=[(dval, "val")],
                early_stopping_rounds=early_stopping,
                verbose_eval=False,
            )
        except Exception:
            if params["device"] == "cuda":
                params["device"] = "cpu"
                bst = xgb.train(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=n_estimators,
                    evals=[(dval, "val")],
                    early_stopping_rounds=early_stopping,
                    verbose_eval=False,
                )
            else:
                raise
        ram_tracker.sample()

        best_iter = int(getattr(bst, "best_iteration", n_estimators - 1)) + 1
        fold_best_iters.append(best_iter)
        raw_pred = bst.predict(dval, iteration_range=(0, best_iter))
        pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
        if spec.filter_structural_zeros:
            pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=store.sales_mat[:, tr_idx],
            train_prices_2d=store.price_mat[:, tr_idx],
            val_true_2d=store.sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(ev["wrmsse"]))
        fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

        mf_str = ""
        if save_models:
            mf = paths.models_dir / f"{slug}_xgboost_fold_{fold_id}.ubj"
            # Cắt đúng `best_iter` cây trước khi lưu để chặn Training-Serving Skew ở GĐ 5–6.
            trimmed_bst = bst[:best_iter]
            trimmed_bst.set_attr(best_iteration=str(best_iter - 1))
            trimmed_bst.save_model(str(mf))
            mf_str = str(mf)
            model_files.append(mf_str)

        fold_dt = float(time.perf_counter() - t_fold)
        fold_times.append(fold_dt)
        _save_fold_checkpoint(
            ckpt_dir,
            fold_id,
            {
                "wrmsse": float(ev["wrmsse"]),
                "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                "best_iter": best_iter,
                "fold_dt": fold_dt,
                "device": params["device"],
                "peak_ram_mb": float(ram_tracker.peak_mb),
                "model_file": mf_str,
            },
            pred_2d,
        )
        print(
            f"[{exp_id}] Fold {fold_id} ({params['device']}): WRMSSE={ev['wrmsse']:.4f}, "
            f"best_iter={best_iter}, dt={fold_dt:.1f}s",
            flush=True,
        )
        del dtrain, dval, X_va, y_va, bst, mats
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(sum(fold_times)) if resumed_any else float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"XGBoost {params['device']} ({xgb_obj}, p={params.get('tweedie_variance_power', 'N/A')}, "
        f"depth={params['max_depth']}, lr={params['learning_rate']}, n_est={n_estimators}, "
        f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
        f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="xgboost",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta={
            "feature_spec": asdict(spec),
            "feature_names": spec_fnames,
            "xgboost_params": params,
            "n_estimators_budget": n_estimators,
            "fold_best_iterations": fold_best_iters,
            "fold_times_sec": fold_times,
            "reference_wrmsse": float(reference_wrmsse),
            "model_files": model_files,
            "reproducibility": get_reproducibility_metadata(seed),
        },
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_optuna_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    base_lgb_params: dict[str, Any],
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Chạy `E09`: tinh chỉnh LightGBM bằng Optuna `TPESampler(seed=42)` trực tiếp trên WRMSSE."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))

    opt_cfg = cfg.get("stage4", {}).get("optuna", {})
    n_trials = int(opt_cfg.get("n_trials", 10))
    req_search_folds = [int(f) for f in opt_cfg.get("search_folds", [2, 4])]
    avail_fold_ids = {int(sp["fold"]): sp for sp in fold_splits}
    search_splits = [avail_fold_ids[f] for f in req_search_folds if f in avail_fold_ids]
    if not search_splits:
        search_splits = [fold_splits[-1]]

    search_n_est = int(opt_cfg.get("search_n_estimators", 120))
    search_es = int(opt_cfg.get("search_early_stopping_rounds", 30))
    final_n_est = int(opt_cfg.get("final_n_estimators", 280))
    final_es = int(opt_cfg.get("final_early_stopping_rounds", 50))
    space = opt_cfg.get("space", {})

    def _bounds(key: str, default: tuple[float, float]) -> tuple[float, float]:
        vals = space.get(key, default)
        return float(vals[0]), float(vals[1])

    lr_lo, lr_hi = _bounds("learning_rate", (0.04, 0.12))
    nl_lo, nl_hi = _bounds("num_leaves", (31, 127))
    mcs_lo, mcs_hi = _bounds("min_child_samples", (40, 250))
    cs_lo, cs_hi = _bounds("colsample_bytree", (0.6, 0.95))
    ss_lo, ss_hi = _bounds("subsample", (0.65, 0.95))
    ra_lo, ra_hi = _bounds("reg_alpha", (1e-3, 10.0))
    rl_lo, rl_hi = _bounds("reg_lambda", (1e-3, 20.0))
    sf_choices = [int(v) for v in space.get("subsample_freq", [0, 1])]

    ckpt_root = paths.models_dir / ".checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    db_path = ckpt_root / f"{exp_id.lower()}_optuna.db"
    storage_url = f"sqlite:///{db_path.resolve().as_posix()}"

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0)
    study = optuna.create_study(
        study_name=f"{exp_id.lower()}_study",
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    # Khởi tạo Trial 0 bằng đúng siêu tham số nền khi study mới tạo.
    if len(study.trials) == 0:
        study.enqueue_trial(
            {
                "learning_rate": float(
                    np.clip(base_lgb_params.get("learning_rate", 0.05), lr_lo, lr_hi)
                ),
                "num_leaves": int(np.clip(base_lgb_params.get("num_leaves", 63), nl_lo, nl_hi)),
                "min_child_samples": int(
                    np.clip(base_lgb_params.get("min_child_samples", 50), mcs_lo, mcs_hi)
                ),
                "colsample_bytree": float(
                    np.clip(base_lgb_params.get("colsample_bytree", 0.8), cs_lo, cs_hi)
                ),
                "subsample": float(np.clip(base_lgb_params.get("subsample", 0.8), ss_lo, ss_hi)),
                "subsample_freq": int(sf_choices[0]),
                "reg_alpha": float(np.clip(1e-3, ra_lo, ra_hi)),
                "reg_lambda": float(np.clip(1e-3, rl_lo, rl_hi)),
            }
        )

    def _objective(trial: optuna.Trial) -> float:
        t_trial = time.perf_counter()
        trial_params = dict(base_lgb_params)
        trial_params.update(
            {
                "learning_rate": trial.suggest_float("learning_rate", lr_lo, lr_hi, log=True),
                "num_leaves": trial.suggest_int("num_leaves", int(nl_lo), int(nl_hi)),
                "min_child_samples": trial.suggest_int(
                    "min_child_samples", int(mcs_lo), int(mcs_hi)
                ),
                "colsample_bytree": trial.suggest_float("colsample_bytree", cs_lo, cs_hi),
                "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                "subsample_freq": trial.suggest_categorical("subsample_freq", sf_choices),
                "reg_alpha": trial.suggest_float("reg_alpha", ra_lo, ra_hi, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", rl_lo, rl_hi, log=True),
                "random_state": seed,
                "data_random_seed": seed,
                "feature_fraction_seed": seed,
                "bagging_seed": seed,
                "deterministic": True,
                "force_col_wise": True,
                "verbose": -1,
            }
        )
        if trial_params.get("objective") != "tweedie":
            trial_params.pop("tweedie_variance_power", None)

        scores: list[float] = []
        for step_idx, sp in enumerate(search_splits):
            tr_idx = sp["train_idx"]
            va_idx = sp["val_idx"]
            n_va = len(va_idx)
            mats = store.build_fold_matrices(tr_idx, va_idx, spec)
            X_tr = mats["X_tr"]
            y_tr = mats["y_tr"]
            X_va = mats["X_va"]
            y_va = mats["y_va"]
            fnames = mats["feature_names"]
            cats = mats["categorical_indices"]

            dtrain = lgb.Dataset(
                X_tr,
                label=y_tr,
                params=trial_params,
                feature_name=fnames,
                categorical_feature=cats,
                free_raw_data=True,
            ).construct()
            del X_tr, y_tr
            mats["X_tr"] = None
            mats["y_tr"] = None
            gc.collect()

            dval = lgb.Dataset(
                X_va,
                label=y_va,
                reference=dtrain,
                params=trial_params,
                feature_name=fnames,
                categorical_feature=cats,
                free_raw_data=False,
            ).construct()

            bst = lgb.train(
                params=trial_params,
                train_set=dtrain,
                num_boost_round=search_n_est,
                valid_sets=[dval],
                valid_names=["val"],
                callbacks=[lgb.early_stopping(search_es, verbose=False)],
            )
            best_it = int(bst.best_iteration) if bst.best_iteration > 0 else search_n_est
            pred_2d = np.clip(bst.predict(X_va, num_iteration=best_it), 0.0, None).reshape(
                n_va, store.n_series
            ).T
            if spec.filter_structural_zeros:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            scores.append(float(ev["wrmsse"]))
            del dtrain, dval, X_va, y_va, bst, mats
            gc.collect()

            trial.report(float(np.mean(scores)), step=step_idx)
            if step_idx + 1 < len(search_splits) and trial.should_prune():
                trial.set_user_attr("fold_scores", list(scores))
                trial.set_user_attr("time_sec", float(time.perf_counter() - t_trial))
                print(
                    f"[{exp_id} Optuna] Trial {trial.number}/{n_trials - 1} PRUNED: "
                    f"partial_WRMSSE={float(np.mean(scores)):.4f}",
                    flush=True,
                )
                raise optuna.TrialPruned()

        mean_score = float(np.mean(scores))
        trial.set_user_attr("fold_scores", list(scores))
        trial.set_user_attr("time_sec", float(time.perf_counter() - t_trial))
        print(
            f"[{exp_id} Optuna] Trial {trial.number}/{n_trials - 1}: "
            f"search_WRMSSE={mean_score:.4f} ({[round(s, 4) for s in scores]}), "
            f"lr={trial.params['learning_rate']:.4f}, leaves={trial.params['num_leaves']}, "
            f"mcs={trial.params['min_child_samples']}",
            flush=True,
        )
        return mean_score

    done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    done_trials = sum(1 for t in study.trials if t.state in done_states)
    remaining_trials = max(0, n_trials - done_trials)
    if done_trials > 0:
        print(
            f"[{exp_id} Optuna] Resuming SQLite study: {done_trials}/{n_trials} trials done, "
            f"{remaining_trials} remaining",
            flush=True,
        )
    if remaining_trials > 0:
        study.optimize(_objective, n_trials=remaining_trials, show_progress_bar=False)

    trial_logs: list[dict[str, Any]] = []
    search_time_sec = 0.0
    for t in study.trials:
        if t.state not in done_states:
            continue
        t_sec = float(t.user_attrs.get("time_sec", 0.0))
        search_time_sec += t_sec
        if t.state == optuna.trial.TrialState.PRUNED:
            f_sc = list(t.user_attrs.get("fold_scores", []))
            trial_logs.append(
                {
                    "trial": int(t.number),
                    "status": "pruned",
                    "partial_wrmsse": float(np.mean(f_sc)) if f_sc else None,
                    "params": dict(t.params),
                    "time_sec": t_sec,
                }
            )
        else:
            trial_logs.append(
                {
                    "trial": int(t.number),
                    "status": "complete",
                    "wrmsse": float(t.value) if t.value is not None else None,
                    "fold_scores": list(t.user_attrs.get("fold_scores", [])),
                    "params": dict(t.params),
                    "time_sec": t_sec,
                }
            )

    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if complete_trials:
        best_trial_params = dict(study.best_params)
        best_trial_num = int(study.best_trial.number)
        best_search_val = float(study.best_value)
    else:
        best_trial_params = {}
        best_trial_num = -1
        best_search_val = float("nan")
    tuned_params = dict(base_lgb_params)
    tuned_params.update(best_trial_params)

    # Lưu toàn bộ lịch sử Optuna study để kiểm toán tính minh bạch của GĐ 4.
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    study_path = paths.models_dir / f"{exp_id.lower()}_optuna_study.json"
    with study_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "exp_id": exp_id,
                "sampler": f"TPESampler(seed={seed})",
                "search_folds": [int(sp["fold"]) for sp in search_splits],
                "search_n_estimators": search_n_est,
                "n_trials": n_trials,
                "search_time_sec": search_time_sec,
                "best_trial_number": best_trial_num,
                "best_search_wrmsse": best_search_val,
                "best_params": best_trial_params,
                "trials": trial_logs,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    # Bước 2: Đánh giá bộ siêu tham số tốt nhất trên đủ 5 folds cố định của folds.csv.
    extra_note = (
        f"Optuna TPESampler(seed={seed}, trials={n_trials}, "
        f"search_folds={[int(sp['fold']) for sp in search_splits]}, "
        f"search_sec={search_time_sec:.1f}, best_trial={best_trial_num}, "
        f"lr={tuned_params['learning_rate']:.4f}, leaves={tuned_params['num_leaves']}, "
        f"mcs={tuned_params['min_child_samples']})"
    )
    res = run_lgbm_experiment(
        exp_id=exp_id,
        hypothesis=hypothesis,
        model_name="lightgbm_tuned",
        spec=spec,
        lgb_params=tuned_params,
        n_estimators=final_n_est,
        early_stopping_rounds=final_es,
        store=store,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=reference_wrmsse,
        save_models=save_models,
        log_to_csv=log_to_csv,
        extra_note=extra_note,
    )
    res["optuna_study_path"] = str(study_path)
    res["optuna_search_time_sec"] = search_time_sec
    res["optuna_best_params"] = best_trial_params
    with Path(res["meta_path"]).open("w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    try:
        storage_obj = getattr(study, "_storage", None)
        engine = getattr(storage_obj, "engine", None)
        if engine is not None:
            engine.dispose()
    except Exception:
        pass
    if db_path.exists():
        try:
            db_path.unlink()
        except OSError:
            pass
    return res


def _precompute_fold_wrmsse_context(
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: list[dict[str, Any]],
    weight_window_days: int,
) -> list[dict[str, Any]]:
    """Tính sẵn mẫu số RMSSE, trọng số `L2` và `agg_true` từng fold để tối ưu blend siêu nhanh."""
    contexts: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        tr_sales = np.asarray(sales_mat[:, tr_idx], dtype=np.float64)
        tr_prices = np.asarray(price_mat[:, tr_idx], dtype=np.float64)
        va_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)

        weights = evaluator.compute_weights(tr_sales, tr_prices, window_days=weight_window_days)
        n_diffs = tr_sales.shape[1] - 1
        sum_sq_diff = np.zeros(evaluator.n_agg_series, dtype=np.float64)
        for start in range(0, n_diffs, 256):
            end = min(start + 256, n_diffs)
            diff_chunk = tr_sales[:, start + 1 : end + 1] - tr_sales[:, start:end]
            agg_diff = np.asarray(evaluator.agg_matrix @ diff_chunk, dtype=np.float64)
            sum_sq_diff += np.sum(agg_diff * agg_diff, axis=1)
        denom = sum_sq_diff / float(n_diffs)
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        agg_true = np.asarray(evaluator.agg_matrix @ va_true, dtype=np.float64)

        contexts.append(
            {
                "fold": int(sp["fold"]),
                "weights": weights,
                "denom": denom,
                "safe_denom": safe_denom,
                "agg_true": agg_true,
            }
        )
    return contexts


def _eval_agg_pred_wrmsse(agg_pred: np.ndarray, ctx: dict[str, Any]) -> float:
    """Đánh giá nhanh WRMSSE từ ma trận dự báo đã cộng gộp 12 cấp `(n_agg_series, horizon)`."""
    numer = np.mean((ctx["agg_true"] - agg_pred) ** 2, axis=1)
    rmsse = np.where(
        (ctx["denom"] == 0.0) & (numer == 0.0),
        0.0,
        np.sqrt(numer / ctx["safe_denom"]),
    )
    return float(np.sum(rmsse * ctx["weights"]))


def optimize_wrmsse_blend_weights(
    agg_candidates_per_fold: list[list[np.ndarray]],
    fold_contexts: list[dict[str, Any]],
    train_fold_positions: Sequence[int],
    seed: int = DEFAULT_SEED,
    n_random_starts: int = 40,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Tối ưu trọng số simplex (`w >= 0, sum(w) == 1`) giảm thiểu WRMSSE trên tập fold chọn.

    Khai thác tính tuyến tính tổng hợp phân cấp: `S @ (sum_k w_k * P_k) == sum_k w_k * (S @ P_k)`.
    """
    n_models = len(agg_candidates_per_fold[0])
    if n_models == 1:
        w = np.array([1.0], dtype=np.float64)
        score = float(
            np.mean(
                [
                    _eval_agg_pred_wrmsse(agg_candidates_per_fold[fp][0], fold_contexts[fp])
                    for fp in train_fold_positions
                ]
            )
        )
        return w, score

    def _loss_from_weights(w: np.ndarray) -> float:
        total = 0.0
        for fp in train_fold_positions:
            blend_agg = np.zeros_like(agg_candidates_per_fold[fp][0])
            for k in range(n_models):
                if w[k] != 0.0:
                    blend_agg += w[k] * agg_candidates_per_fold[fp][k]
            total += _eval_agg_pred_wrmsse(blend_agg, fold_contexts[fp])
        return total / float(len(train_fold_positions))

    # Khởi tạo có hệ thống: từng mô hình đơn, trung bình đều và điểm Dirichlet cố định seed.
    rng = np.random.default_rng(seed)
    init_points: list[np.ndarray] = [np.full(n_models, 1.0 / n_models, dtype=np.float64)]
    for k in range(n_models):
        ek = np.zeros(n_models, dtype=np.float64)
        ek[k] = 1.0
        init_points.append(ek)
    for _ in range(int(n_random_starts)):
        init_points.append(rng.dirichlet(np.ones(n_models, dtype=np.float64)))

    best_w = init_points[0]
    best_val = float("inf")
    for w0 in init_points:
        val = _loss_from_weights(w0)
        if val < best_val:
            best_val = val
            best_w = w0.copy()

    # Tinh chỉnh trên miền simplex bằng SLSQP từ điểm khởi đầu tốt nhất và trung bình đều.
    bounds = [(0.0, 1.0)] * n_models
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    for start_w in (best_w, np.full(n_models, 1.0 / n_models, dtype=np.float64)):
        res = minimize(
            _loss_from_weights,
            start_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": int(max_iter), "ftol": 1e-9},
        )
        cand_w = np.clip(res.x, 0.0, 1.0)
        s = float(np.sum(cand_w))
        if s > 0.0:
            cand_w /= s
            cand_val = _loss_from_weights(cand_w)
            if cand_val < best_val:
                best_val = cand_val
                best_w = cand_w

    return best_w, float(best_val)


def evaluate_cold_start_bound(
    oof_preds: np.ndarray,
    baseline_oof: np.ndarray,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    fold_splits: list[dict[str, Any]],
    recent_weeks: int = 8,
    max_ratio: float = 1.25,
) -> dict[str, Any]:
    """Kiểm định Cold-Start (Satisficing #4: RMSE SKU mới <= `max_ratio` × Seasonal Naive).

    Ánh xạ `wm_yr_wk` sang chỉ số tuần liên tục (tránh lỗi bước nhảy năm `11552 -> 11601`).
    """
    wk_arr = np.asarray(day_wm_yr_wk, dtype=np.int64)
    uniq_wks = np.unique(wk_arr)
    day_wk_ord = np.searchsorted(uniq_wks, wk_arr).astype(np.int64)

    recent_ratios: dict[int, float] = {}
    unseen_ratios: dict[int, float] = {}
    for f_pos, sp in enumerate(fold_splits):
        fold_id = int(sp["fold"])
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        _, first_wk = compute_train_release_mask(price_mat, wk_arr, tr_idx)
        tr_max_ord = int(np.max(day_wk_ord[tr_idx]))
        unseen_mask = first_wk < 0
        first_wk_ord = np.where(
            unseen_mask,
            -1,
            np.searchsorted(uniq_wks, np.maximum(first_wk, int(uniq_wks[0]))),
        )
        cold_mask = unseen_mask | ((tr_max_ord - first_wk_ord) <= int(recent_weeks))

        y_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)
        p_mod = np.asarray(oof_preds[f_pos], dtype=np.float64)
        p_ref = np.asarray(baseline_oof[f_pos], dtype=np.float64)

        if cold_mask.any():
            rmse_m = float(np.sqrt(np.mean((y_true[cold_mask] - p_mod[cold_mask]) ** 2)))
            rmse_r = float(np.sqrt(np.mean((y_true[cold_mask] - p_ref[cold_mask]) ** 2)))
            recent_ratios[fold_id] = 0.0 if rmse_r == 0.0 and rmse_m == 0.0 else rmse_m / max(
                rmse_r, 1e-12
            )
        if unseen_mask.any():
            rmse_mu = float(np.sqrt(np.mean((y_true[unseen_mask] - p_mod[unseen_mask]) ** 2)))
            rmse_ru = float(np.sqrt(np.mean((y_true[unseen_mask] - p_ref[unseen_mask]) ** 2)))
            unseen_ratios[fold_id] = (
                0.0 if rmse_ru == 0.0 and rmse_mu == 0.0 else rmse_mu / max(rmse_ru, 1e-12)
            )

    max_recent = max(recent_ratios.values()) if recent_ratios else 0.0
    max_unseen = max(unseen_ratios.values()) if unseen_ratios else 0.0
    passed = (max_recent <= float(max_ratio)) and (max_unseen <= float(max_ratio))
    return {
        "recent_weeks_threshold": int(recent_weeks),
        "max_allowed_ratio": float(max_ratio),
        "cold_recent_ratio_per_fold": recent_ratios,
        "unseen_in_train_ratio_per_fold": unseen_ratios,
        "max_cold_recent_ratio": float(max_recent),
        "max_unseen_in_train_ratio": float(max_unseen),
        "cold_start_ok": bool(passed),
    }


def run_e10_oof_blend_and_reconciliation(
    candidate_oofs: dict[str, np.ndarray],
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    best_single_wrmsse: float,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
) -> dict[str, Any]:
    """Chạy `E10`: OOF Blending bằng Nested Leave-One-Fold-Out (LOFO) + kiểm định Reconciliation.

    Đánh giá hoàn toàn trung thực trên OOF không rò rỉ chéo giữa các fold:
    - Với mỗi fold giữ lại `f`, trọng số blend `w_f` VÀ hệ số hiệu chỉnh theo ngành hàng `scales_f`
      đều chỉ học trên các fold `j != f` (tuyệt đối không chạm `y_true` hay trọng số phụ thuộc `f`).
    - Áp mặt nạ nhân quả `sell_price is NaN / <= 0 -> pred = 0.0` (`L2`) trước khi tổng hợp.
    """
    if not candidate_oofs:
        raise ValueError("candidate_oofs must contain at least one candidate OOF array")

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    ens_cfg = cfg.get("stage4", {}).get("ensemble", {})
    n_random_starts = int(ens_cfg.get("n_random_starts", 40))
    max_opt_iter = int(ens_cfg.get("max_opt_iter", 200))
    check_rec = bool(ens_cfg.get("check_reconciliation", True))
    cal_lo, cal_hi = (
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[0]),
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[1]),
    )

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    cand_names = list(candidate_oofs.keys())
    n_models = len(cand_names)
    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = len(fold_splits[0]["val_days"])

    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator, sales_mat, price_mat, fold_splits, weight_window_days
    )

    # Chuẩn hóa từng ứng viên (không âm + mặt nạ SKU chưa mở bán theo `sell_price` nhân quả)
    # và cộng gộp sẵn lên 12 cấp cho mỗi fold để tối ưu nhanh và chính xác.
    masked_cands_per_fold: list[list[np.ndarray]] = []
    agg_cands_per_fold: list[list[np.ndarray]] = []
    for f_pos, sp in enumerate(fold_splits):
        va_prices = price_mat[:, sp["val_idx"]]
        fold_masked: list[np.ndarray] = []
        fold_aggs: list[np.ndarray] = []
        for name in cand_names:
            pred_2d = apply_causal_release_zero_mask(candidate_oofs[name][f_pos], va_prices)
            fold_masked.append(pred_2d)
            fold_aggs.append(np.asarray(evaluator.agg_matrix @ pred_2d, dtype=np.float64))
        masked_cands_per_fold.append(fold_masked)
        agg_cands_per_fold.append(fold_aggs)
    ram_tracker.sample()

    # 1. Nested Leave-One-Fold-Out (LOFO) OOF Blending (Bottom-Up thuần).
    oof_blend_bu = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    lofo_weights: list[list[float]] = []
    bu_fold_wrmsse: list[float] = []
    bu_level_wrmsse: dict[int, dict[int, float]] = {}

    for f_pos, sp in enumerate(fold_splits):
        other_folds = [i for i in range(n_folds) if i != f_pos] if n_folds > 1 else [0]
        w_fold, _ = optimize_wrmsse_blend_weights(
            agg_cands_per_fold,
            fold_contexts,
            train_fold_positions=other_folds,
            seed=seed + f_pos,
            n_random_starts=n_random_starts,
            max_iter=max_opt_iter,
        )
        lofo_weights.append([float(v) for v in w_fold])

        pred_2d = np.zeros((n_series, horizon), dtype=np.float64)
        for k in range(n_models):
            if w_fold[k] != 0.0:
                pred_2d += w_fold[k] * masked_cands_per_fold[f_pos][k]
        pred_2d = apply_causal_release_zero_mask(pred_2d, price_mat[:, sp["val_idx"]])
        oof_blend_bu[f_pos] = pred_2d.astype(np.float32)

        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        bu_fold_wrmsse.append(float(ev["wrmsse"]))
        bu_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    bu_mean = float(np.mean(bu_fold_wrmsse))
    bu_std = float(np.std(bu_fold_wrmsse))

    # 2. Trọng số đồng thuận trên toàn bộ 5 OOF folds (lưu phục vụ suy luận GĐ 5).
    consensus_w, in_sample_blend_wrmsse = optimize_wrmsse_blend_weights(
        agg_cands_per_fold,
        fold_contexts,
        train_fold_positions=list(range(n_folds)),
        seed=seed,
        n_random_starts=n_random_starts,
        max_iter=max_opt_iter,
    )

    # 3. Kiểm chứng Reconciliation (hiệu chỉnh tỷ lệ theo `cat_id` bảo toàn cộng tính 12 cấp)
    # sạch rò rỉ trong Nested LOFO: với fold `f`, tổng hợp ngành hàng trên `other_folds`
    # bằng chính trọng số `w_f` (không chạm fold `f`), tuyệt đối không dùng `oof_blend_bu[other]`.
    rec_used = False
    rec_mean = bu_mean
    rec_fold_wrmsse = list(bu_fold_wrmsse)
    rec_level_wrmsse = dict(bu_level_wrmsse)
    oof_final = oof_blend_bu
    final_fold_wrmsse = bu_fold_wrmsse
    final_level_wrmsse = bu_level_wrmsse
    cat_labels = sorted(sales_val_df["cat_id"].astype(str).unique().tolist())
    cat_masks = [(sales_val_df["cat_id"].astype(str).to_numpy() == c) for c in cat_labels]
    consensus_cat_scales = {c: 1.0 for c in cat_labels}
    lofo_cat_scales_per_fold: list[dict[str, float]] = []

    if check_rec and n_folds > 1 and len(cat_labels) >= 1:
        # Tính tuyến tính: S @ (mask_c * sum_k w_k P_k) == sum_k w_k * (S @ (mask_c * P_k)).
        cand_cat_agg: list[list[list[np.ndarray]]] = []
        for f_pos in range(n_folds):
            fold_cands: list[list[np.ndarray]] = []
            for k in range(n_models):
                p_k = masked_cands_per_fold[f_pos][k]
                c_parts = [
                    np.asarray(
                        evaluator.agg_matrix @ np.where(cmask[:, None], p_k, 0.0),
                        dtype=np.float64,
                    )
                    for cmask in cat_masks
                ]
                fold_cands.append(c_parts)
            cand_cat_agg.append(fold_cands)

        def _fit_cat_scales_for_weights(
            weights_vec: Sequence[float] | np.ndarray,
            train_fps: Sequence[int],
        ) -> np.ndarray:
            blended_parts: dict[int, list[np.ndarray]] = {}
            for fp in train_fps:
                parts_fp: list[np.ndarray] = []
                for c_i in range(len(cat_labels)):
                    acc = np.zeros_like(cand_cat_agg[fp][0][c_i])
                    for k in range(n_models):
                        wk = float(weights_vec[k])
                        if wk != 0.0:
                            acc += wk * cand_cat_agg[fp][k][c_i]
                    parts_fp.append(acc)
                blended_parts[fp] = parts_fp

            def _obj(scales: np.ndarray) -> float:
                tot = 0.0
                for fp in train_fps:
                    agg_s = np.zeros_like(blended_parts[fp][0])
                    for c_i in range(len(cat_labels)):
                        agg_s += scales[c_i] * blended_parts[fp][c_i]
                    tot += _eval_agg_pred_wrmsse(agg_s, fold_contexts[fp])
                return tot / float(len(train_fps))

            res = minimize(
                _obj,
                np.ones(len(cat_labels), dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(cal_lo, cal_hi)] * len(cat_labels),
            )
            return np.clip(res.x, cal_lo, cal_hi)

        oof_rec = np.empty_like(oof_blend_bu)
        rec_fold_wrmsse = []
        rec_level_wrmsse = {}
        for f_pos, sp in enumerate(fold_splits):
            other_folds = [i for i in range(n_folds) if i != f_pos]
            scales_f = _fit_cat_scales_for_weights(lofo_weights[f_pos], other_folds)
            lofo_cat_scales_per_fold.append(
                {c: float(scales_f[i]) for i, c in enumerate(cat_labels)}
            )
            pred_rec = oof_blend_bu[f_pos].astype(np.float64).copy()
            for c_i, cmask in enumerate(cat_masks):
                pred_rec[cmask, :] *= scales_f[c_i]
            pred_rec = apply_causal_release_zero_mask(pred_rec, price_mat[:, sp["val_idx"]])
            oof_rec[f_pos] = pred_rec.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=pred_rec,
                weight_window_days=weight_window_days,
            )
            rec_fold_wrmsse.append(float(ev["wrmsse"]))
            rec_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

        rec_mean = float(np.mean(rec_fold_wrmsse))
        # Fit hệ số đồng thuận khớp trực tiếp với `consensus_w` (phục vụ GĐ 5 nhất quán).
        full_scales = _fit_cat_scales_for_weights(consensus_w, list(range(n_folds)))
        consensus_cat_scales = {c: float(full_scales[i]) for i, c in enumerate(cat_labels)}

        if rec_mean < bu_mean:
            rec_used = True
            oof_final = oof_rec
            final_fold_wrmsse = rec_fold_wrmsse
            final_level_wrmsse = rec_level_wrmsse

    # 4. Kiểm định Cold-Start Bound (Satisficing #4) khi có `day_wm_yr_wk` và OOF E00.
    cold_start_diag: dict[str, Any] | None = None
    if day_wm_yr_wk is not None:
        ref_oof = baseline_oof
        if ref_oof is None:
            e00_p = paths.models_dir / "oof_e00_seasonal_naive_7.npy"
            if e00_p.is_file():
                loaded_e00 = np.load(e00_p)
                if loaded_e00.shape == oof_final.shape:
                    ref_oof = loaded_e00
        if ref_oof is not None and ref_oof.shape == oof_final.shape:
            cold_start_diag = evaluate_cold_start_bound(
                oof_preds=oof_final,
                baseline_oof=ref_oof,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_wm_yr_wk=day_wm_yr_wk,
                fold_splits=fold_splits,
            )

    train_time_sec = float(time.perf_counter() - t_start)
    final_mean = float(np.mean(final_fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if final_mean < best_single_wrmsse else "discard"
    delta = final_mean - best_single_wrmsse

    weights_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(cand_names, consensus_w))
    rec_tag = (
        f"Cat-Scale Reconciliation KEPT (strict LOFO {bu_mean:.4f}->{rec_mean:.4f})"
        if rec_used
        else f"Pure Bottom-Up KEPT (strict Cat-Scale Rec LOFO {rec_mean:.4f} vs BU {bu_mean:.4f})"
    )
    cs_tag = (
        f"; cold_start_max_ratio={cold_start_diag['max_cold_recent_ratio']:.4f}/"
        f"{cold_start_diag['max_unseen_in_train_ratio']:.4f} "
        f"({'PASS' if cold_start_diag['cold_start_ok'] else 'FAIL'}<=1.25x)"
        if cold_start_diag is not None
        else ""
    )
    notes = (
        f"Nested LOFO OOF Blend ({weights_str}); {rec_tag}{cs_tag}; "
        f"in_sample_wrmsse={in_sample_blend_wrmsse:.4f}; delta_vs_best_single={delta:+.4f}; "
        f"folds={[round(v, 4) for v in final_fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "candidate_names": cand_names,
        "consensus_weights": {n: float(w) for n, w in zip(cand_names, consensus_w)},
        "lofo_weights_per_fold": lofo_weights,
        "in_sample_blend_wrmsse": float(in_sample_blend_wrmsse),
        "bottom_up_lofo_wrmsse_mean": bu_mean,
        "bottom_up_lofo_wrmsse_std": bu_std,
        "bottom_up_fold_wrmsse": bu_fold_wrmsse,
        "reconciliation_applied": rec_used,
        "reconciliation_lofo_wrmsse_mean": float(rec_mean),
        "reconciliation_fold_wrmsse": rec_fold_wrmsse,
        "lofo_cat_scales_per_fold": lofo_cat_scales_per_fold,
        "consensus_cat_scales": consensus_cat_scales,
        "causal_unreleased_zero_mask": True,
        "best_single_wrmsse": float(best_single_wrmsse),
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag

    return _save_experiment_artifacts(
        exp_id="E10",
        model_name="oof_ensemble",
        hypothesis=(
            "OOF Blending da ho mo hinh (LGBM + CatBoost + XGBoost) bang Nested LOFO "
            "toi uu truc tiep WRMSSE 12 cap + kiem dinh Reconciliation"
        ),
        oof_preds=oof_final,
        fold_wrmsse=final_fold_wrmsse,
        fold_level_wrmsse=final_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=float(ram_tracker.peak_mb),
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
    )


def _resolve_artifact_path(stored_path: str | Path | None, fallback_dir: Path) -> Path | None:
    """Tìm tệp artifact ở đường dẫn lưu sẵn hoặc dự phòng theo tên tệp trong `fallback_dir`."""
    if not stored_path:
        return None
    raw_p = Path(str(stored_path))
    if raw_p.is_file():
        return raw_p
    sibling = fallback_dir / raw_p.name
    if sibling.is_file():
        return sibling
    return None


def _try_load_cached_meta(meta_path: Path) -> dict[str, Any] | None:
    """Đọc lại kết quả thí nghiệm đã lưu trên đĩa nếu OOF `.npy` đi kèm còn nguyên vẹn."""
    if not meta_path.is_file():
        return None
    with meta_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    oof_p = _resolve_artifact_path(data.get("oof_path"), meta_path.parent)
    if oof_p is None:
        return None
    data["oof_path"] = str(oof_p)
    data["meta_path"] = str(meta_path)
    return data


def _normalize_selected_experiments(
    experiments: Sequence[str] | None,
    e06_variant_ids: Sequence[str],
) -> set[str]:
    """Chuẩn hóa mã thí nghiệm (không phân biệt hoa/thường, mở rộng `E06`, báo lỗi mã lạ)."""
    all_ids = ("E02", "E03", "E04", "E05", *e06_variant_ids, "E07", "E08", "E09", "E10")
    if experiments is None:
        return set(all_ids)
    canon_map = {eid.upper(): eid for eid in all_ids}
    selected: set[str] = set()
    invalid: list[str] = []
    for raw in experiments:
        token = str(raw).strip()
        if not token:
            continue
        upper = token.upper()
        if upper == "E06" and "E06" not in canon_map:
            selected.update(e06_variant_ids)
        elif upper in canon_map:
            selected.add(canon_map[upper])
        else:
            invalid.append(token)
    if invalid:
        raise ValueError(
            f"Unknown Stage 4 experiment ID(s): {invalid}. "
            f"Valid IDs: {list(all_ids)} (or alias 'E06')."
        )
    return selected


def run_stage4_suite(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
    experiments: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Điều phối chuỗi vòng lặp 1-biến Giai đoạn 4 (`E02..E10`) có lưu checkpoint theo thí nghiệm.

    Tuân thủ nghiêm ngặt quy tắc đổi 1 biến mỗi bước: các đặc trưng hoặc hàm mất mát bị
    `discard` sẽ không được mang sang thí nghiệm tiếp theo; OOF của mọi ứng viên đa họ mô hình
    (`E06..E09`) đều được lưu trong `models/` để phục vụ `E10`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage4_config(config, resolved_paths)

    seed = int((cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    valid_end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=resolved_paths.raw_data_dir,
        valid_end_day=valid_end_day,
    )

    folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
    folds_path = resolved_paths.processed_data_dir / folds_filename
    if not folds_path.is_file():
        raise FileNotFoundError(
            f"Locked folds file not found at {folds_path}. Run Stage 3 data preparation first."
        )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    folds_df = validate_locked_folds_frame(
        pd.read_csv(folds_path),
        valid_end_day=valid_end_day,
        embargo_days=embargo_days,
    )

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
    day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col)

    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df)

    s4_cfg = cfg.get("stage4", {})
    feat_cfg = s4_cfg.get("features", {})
    store = Stage4FeatureStore(
        sales_val_df=sales_val_df,
        calendar_df=calendar_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=tuple(int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS)),
        min_lag=int(feat_cfg.get("min_lag", M5_FORECAST_HORIZON)),
        rolling_windows=tuple(
            int(w) for w in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS)
        ),
        te_smoothing=float(feat_cfg.get("te_smoothing", 10.0)),
        event_dist_cap=float(feat_cfg.get("event_dist_cap", 30.0)),
    )

    # Đọc mốc WRMSSE của E01 làm điểm neo so sánh cho E02.
    e01_meta_path = resolved_paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    if e01_meta_path.is_file():
        with e01_meta_path.open("r", encoding="utf-8") as fh:
            e01_wrmsse = float(json.load(fh)["val_wrmsse_mean"])
    else:
        e01_wrmsse = float("inf")

    lgb_ab = dict(s4_cfg.get("lgbm_ablation", {}))
    base_lgb_params: dict[str, Any] = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": float(lgb_ab.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_ab.get("num_leaves", 63)),
        "min_child_samples": int(lgb_ab.get("min_child_samples", 50)),
        "subsample": float(lgb_ab.get("subsample", 0.8)),
        "colsample_bytree": float(lgb_ab.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": bool(lgb_ab.get("deterministic", True)),
        "force_col_wise": bool(lgb_ab.get("force_col_wise", True)),
        "n_jobs": int(lgb_ab.get("n_jobs", -1)),
    }
    ab_n_est = int(lgb_ab.get("n_estimators", 200))
    ab_es = int(lgb_ab.get("early_stopping_rounds", 50))

    e06_variants = s4_cfg.get(
        "e06_variants",
        [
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
        ],
    )
    e06_variant_ids = [str(v["exp_id"]) for v in e06_variants]
    selected = _normalize_selected_experiments(experiments, e06_variant_ids)

    results: dict[str, Any] = {}
    current_spec = Stage4FeatureSpec()
    best_lgbm_wrmsse = e01_wrmsse
    best_single_wrmsse = e01_wrmsse
    best_objective = "tweedie"
    best_tweedie_power: float | None = 1.1
    best_lgbm_exp_id = "E01"

    def _run_or_load(
        exp_id: str,
        model_name: str,
        runner: Any,
    ) -> dict[str, Any] | None:
        meta_p = resolved_paths.models_dir / f"{exp_id.lower()}_{model_name}_meta.json"
        cached = None if (force and exp_id in selected) else _try_load_cached_meta(meta_p)
        if cached is not None:
            print(
                f"[{exp_id}] Loaded cached result: WRMSSE={cached['val_wrmsse_mean']:.4f} "
                f"({cached['decision']})",
                flush=True,
            )
            return cached
        if exp_id not in selected:
            return None
        if force:
            _cleanup_checkpoint_dir(_fold_checkpoint_dir(resolved_paths, exp_id, model_name))
            db_p = resolved_paths.models_dir / ".checkpoints" / f"{exp_id.lower()}_optuna.db"
            if db_p.exists():
                try:
                    db_p.unlink()
                except OSError:
                    pass
        return runner()

    # --- E02: Lọc số 0 cấu trúc (SKU chưa mở bán) ---
    e02_spec = Stage4FeatureSpec(filter_structural_zeros=True)
    e02_res = _run_or_load(
        "E02",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E02",
            hypothesis="Loc so 0 cau truc (chi giu dong SKU da mo ban trong Train fold)",
            model_name="lightgbm_tweedie",
            spec=e02_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_lgbm_wrmsse,
        ),
    )
    if e02_res is not None:
        results["E02"] = e02_res
        if float(e02_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
            best_lgbm_wrmsse = float(e02_res["val_wrmsse_mean"])
            best_single_wrmsse = min(best_single_wrmsse, best_lgbm_wrmsse)
            best_lgbm_exp_id = "E02"
            current_spec = e02_spec

    # --- E03: Bổ sung đặc trưng trễ & trượt nhân quả (lag >= 28) ---
    e03_spec = Stage4FeatureSpec(
        filter_structural_zeros=current_spec.filter_structural_zeros,
        use_lag_rolling=True,
    )
    e03_res = _run_or_load(
        "E03",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E03",
            hypothesis=(
                "Them CausalLagRolling "
                "(lag>=28, roll_mean/std/max, zero_rate, days_since_sale)"
            ),
            model_name="lightgbm_tweedie",
            spec=e03_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_lgbm_wrmsse,
        ),
    )
    if e03_res is not None:
        results["E03"] = e03_res
        if float(e03_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
            best_lgbm_wrmsse = float(e03_res["val_wrmsse_mean"])
            best_single_wrmsse = min(best_single_wrmsse, best_lgbm_wrmsse)
            best_lgbm_exp_id = "E03"
            current_spec = e03_spec

    # --- E04: Bổ sung InFoldTargetEncoder (LOO nội fold, L1.2) ---
    e04_spec = Stage4FeatureSpec(
        filter_structural_zeros=current_spec.filter_structural_zeros,
        use_lag_rolling=current_spec.use_lag_rolling,
        use_loo_te=True,
    )
    e04_res = _run_or_load(
        "E04",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E04",
            hypothesis=(
                "Them InFoldTargetEncoder LOO noi fold "
                "(item x store, dept x store x wday, item x wday, item x event)"
            ),
            model_name="lightgbm_tweedie",
            spec=e04_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_lgbm_wrmsse,
        ),
    )
    if e04_res is not None:
        results["E04"] = e04_res
        if float(e04_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
            best_lgbm_wrmsse = float(e04_res["val_wrmsse_mean"])
            best_single_wrmsse = min(best_single_wrmsse, best_lgbm_wrmsse)
            best_lgbm_exp_id = "E04"
            current_spec = e04_spec

    # --- E05: Bổ sung tương tác giá nhân quả, lịch chu kỳ & SNAP × cat_id ---
    e05_spec = Stage4FeatureSpec(
        filter_structural_zeros=current_spec.filter_structural_zeros,
        use_lag_rolling=current_spec.use_lag_rolling,
        use_loo_te=current_spec.use_loo_te,
        use_price_snap_interactions=True,
    )
    e05_res = _run_or_load(
        "E05",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E05",
            hypothesis=(
                "Them dac trung gia nhan qua (rel_to_hist/max/dept, momentum_7d), "
                "tuong tac SNAP x cat_id va khoang cach su kien"
            ),
            model_name="lightgbm_tweedie",
            spec=e05_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_lgbm_wrmsse,
        ),
    )
    if e05_res is not None:
        results["E05"] = e05_res
        if float(e05_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
            best_lgbm_wrmsse = float(e05_res["val_wrmsse_mean"])
            best_single_wrmsse = min(best_single_wrmsse, best_lgbm_wrmsse)
            best_lgbm_exp_id = "E05"
            current_spec = e05_spec

    # --- E06: Thử nghiệm hàm mất mát (Tweedie p=1.1 vs p=1.2 vs Poisson) ---
    for var in e06_variants:
        vid = str(var["exp_id"])
        vobj = str(var["objective"])
        vpwr = var.get("tweedie_variance_power", None)
        vlabel = str(var.get("label", vobj))
        m_name = (
            f"lightgbm_{vobj}"
            if vpwr is None
            else f"lightgbm_tweedie_{str(vpwr).replace('.', '')}"
        )
        v_params = dict(base_lgb_params)
        v_params["objective"] = vobj
        if vpwr is not None:
            v_params["tweedie_variance_power"] = float(vpwr)
        else:
            v_params.pop("tweedie_variance_power", None)

        ref_before = best_lgbm_wrmsse
        v_res = _run_or_load(
            vid,
            m_name,
            lambda _vid=vid,
            _m_name=m_name,
            _v_params=v_params,
            _vlabel=vlabel,
            _ref=ref_before: run_lgbm_experiment(
                exp_id=_vid,
                hypothesis=(
                    f"Thu nghiem ham mat mat {_vlabel} so voi moc tot nhat "
                    "tren cung bo dac trung"
                ),
                model_name=_m_name,
                spec=current_spec,
                lgb_params=_v_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=_ref,
                extra_note="OOF retained for E10 loss diversity",
            ),
        )
        if v_res is not None:
            results[vid] = v_res
            if float(v_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
                best_lgbm_wrmsse = float(v_res["val_wrmsse_mean"])
                best_single_wrmsse = min(best_single_wrmsse, best_lgbm_wrmsse)
                best_lgbm_exp_id = vid
                best_objective = vobj
                best_tweedie_power = float(vpwr) if vpwr is not None else None

    # Cập nhật tham số nền với hàm mất mát tốt nhất sau E06.
    best_lgb_base_params = dict(base_lgb_params)
    best_lgb_base_params["objective"] = best_objective
    if best_tweedie_power is not None:
        best_lgb_base_params["tweedie_variance_power"] = best_tweedie_power
    else:
        best_lgb_base_params.pop("tweedie_variance_power", None)

    # --- E07: Đổi họ mô hình sang CatBoost trên cùng bộ đặc trưng tốt nhất ---
    e07_res = _run_or_load(
        "E07",
        "catboost",
        lambda: run_catboost_experiment(
            exp_id="E07",
            hypothesis="Doi ho mo hinh sang CatBoost (Oblivious Trees) tren cung bo dac trung",
            spec=current_spec,
            objective_name=best_objective,
            tweedie_power=best_tweedie_power,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_single_wrmsse,
        ),
    )
    if e07_res is not None:
        results["E07"] = e07_res
        best_single_wrmsse = min(best_single_wrmsse, float(e07_res["val_wrmsse_mean"]))

    # --- E08: Đổi họ mô hình sang XGBoost trên cùng bộ đặc trưng tốt nhất ---
    e08_res = _run_or_load(
        "E08",
        "xgboost",
        lambda: run_xgboost_experiment(
            exp_id="E08",
            hypothesis="Doi ho mo hinh sang XGBoost (Depth-wise Hist) tren cung bo dac trung",
            spec=current_spec,
            objective_name=best_objective,
            tweedie_power=best_tweedie_power,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_single_wrmsse,
        ),
    )
    if e08_res is not None:
        results["E08"] = e08_res
        best_single_wrmsse = min(best_single_wrmsse, float(e08_res["val_wrmsse_mean"]))

    # --- E09: Tinh chỉnh siêu tham số Optuna (LightGBM, TPESampler(seed=42)) ---
    e09_res = _run_or_load(
        "E09",
        "lightgbm_tuned",
        lambda: run_optuna_lgbm_experiment(
            exp_id="E09",
            hypothesis=(
                "Tinh chinh sieu tham so LightGBM bang Optuna TPESampler(seed=42) "
                "toi uu truc tiep WRMSSE tren OOF CV"
            ),
            spec=current_spec,
            base_lgb_params=best_lgb_base_params,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=best_lgbm_wrmsse,
        ),
    )
    if e09_res is not None:
        results["E09"] = e09_res
        if float(e09_res["val_wrmsse_mean"]) < best_lgbm_wrmsse:
            best_lgbm_wrmsse = float(e09_res["val_wrmsse_mean"])
            best_lgbm_exp_id = "E09"
        best_single_wrmsse = min(best_single_wrmsse, float(e09_res["val_wrmsse_mean"]))

    # --- E10: OOF Blending (Nested LOFO) + Kiểm chứng Reconciliation ---
    if "E10" in selected:
        # Chọn ứng viên đa dạng có OOF hợp lệ (LGBM tuned/best + alt loss + CatBoost + XGBoost).
        cand_ids_cfg = list(
            s4_cfg.get("ensemble", {}).get(
                "candidate_exp_ids", ["E09", "E06a", "E06b", "E05", "E07", "E08"]
            )
        )
        if best_lgbm_exp_id not in cand_ids_cfg and best_lgbm_exp_id in results:
            cand_ids_cfg.insert(0, best_lgbm_exp_id)

        candidate_oofs: dict[str, np.ndarray] = {}
        for cid in cand_ids_cfg:
            if cid in results:
                oof_p = _resolve_artifact_path(
                    results[cid].get("oof_path"),
                    resolved_paths.models_dir,
                )
                if oof_p is not None:
                    oof_arr = np.load(oof_p)
                    candidate_oofs[f"{cid}_{results[cid]['model_name']}"] = oof_arr

        if not candidate_oofs:
            raise FileNotFoundError(
                f"Cannot run E10 OOF blend: no candidate OOF files found for {cand_ids_cfg} "
                f"in {resolved_paths.models_dir}."
            )
        e10_res = _run_or_load(
            "E10",
            "oof_ensemble",
            lambda: run_e10_oof_blend_and_reconciliation(
                candidate_oofs=candidate_oofs,
                sales_val_df=sales_val_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                best_single_wrmsse=best_single_wrmsse,
                day_wm_yr_wk=store.day_wm_yr_wk,
            ),
        )
        if e10_res is not None:
            results["E10"] = e10_res

    return {
        "experiments": results,
        "final_feature_spec": asdict(current_spec),
        "best_lgbm_exp_id": best_lgbm_exp_id,
        "best_lgbm_wrmsse": float(best_lgbm_wrmsse),
        "best_single_wrmsse": float(best_single_wrmsse),
        "best_objective": best_objective,
        "best_tweedie_power": best_tweedie_power,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho vòng lặp thực nghiệm Giai đoạn 4 (`python -m m5_forecasting.stage4`)."""
    parser = argparse.ArgumentParser(
        prog="python -m m5_forecasting.stage4",
        description="Run Stage 4 1-variable experiment loop (E02..E10) on locked folds.csv.",
    )
    parser.add_argument(
        "--config",
        default="configs/stage4.yaml",
        help="Optional YAML override config path (default: configs/stage4.yaml).",
    )
    parser.add_argument(
        "--experiments",
        default=None,
        help="Comma-separated experiment IDs to run (e.g., E02,E03,E04). Default: all E02..E10.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun selected experiments even if cached meta/OOF exist.",
    )
    args = parser.parse_args(argv)

    paths = M5Paths.from_root()
    override_cfg: dict[str, Any] = {}
    if args.config is not None:
        resolved_override = _resolve_override_path(args.config, project_root=paths.root)
        override_cfg = _read_yaml_dict(resolved_override)

    exp_list = (
        [e.strip() for e in str(args.experiments).split(",") if e.strip()]
        if args.experiments
        else None
    )
    summary = run_stage4_suite(
        config=override_cfg,
        paths=paths,
        experiments=exp_list,
        force=bool(args.force),
    )
    print("\n=== Stage 4 Summary ===", flush=True)
    for eid, res in summary["experiments"].items():
        print(
            f"  {eid:5s} | {res['model_name']:22s} | WRMSSE={res['val_wrmsse_mean']:.4f} "
            f"+/- {res['val_wrmsse_std']:.4f} | time={res['train_time_sec']:.1f}s | "
            f"RAM={res['peak_ram_mb']:.1f}MB | {res['decision']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

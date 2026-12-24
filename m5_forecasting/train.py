"""Mô hình nền (baseline), đánh giá WRMSSE 2D vector hóa, Sanity Checks và điều phối huấn luyện.

Đóng vai trò nút `train` trong DAG `data -> train -> evaluate` (GĐ 3–4).
Do TV2 (Modeling, Experimentation & Tuning Lead) phụ trách chính theo phân công nhóm.
Dùng `mergesort` xác định, cắt dự báo `>= 0`, đánh giá WRMSSE 12 cấp vector hóa trên ma trận 2D,
khóa cứng `data/processed/folds.csv` (`d_1..d_1913`, chống `L1.1`–`L3.2`) và hỗ trợ tách profile
RAM linh hoạt giữa Google Colab (`12288 MB`) và máy cục bộ (`configs/local.yaml`).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _load_layered_config,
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
from m5_forecasting.evaluate import (
    M5_HIERARCHY_LEVEL_COLS,
    check_satisficing_metrics,
    compute_rmsse,
    compute_wrmsse,
)

# Danh sách 17 đặc trưng cơ bản nhân quả đúng ranh giới E01 (IMPLEMENTATION_PLAN.md §4.3):
# Chỉ dùng định danh phân cấp tĩnh + lịch cơ bản + giá bán tuần gốc (`sell_price`).
# Tuyệt đối KHÔNG làm sớm E02 (lọc số 0 cấu trúc), E03 (lag/rolling), E04 (LOO TE)
# hay E05 (tương tác SNAP × cat_id).
E01_STATIC_CATEGORICAL_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)
E01_EVENT_CATEGORICAL_COLS: tuple[str, ...] = (
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
)
E01_FEATURE_NAMES: tuple[str, ...] = (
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
)
E01_CATEGORICAL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 9, 10, 11, 12)
HIERARCHY_METADATA_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)


@dataclass(frozen=True)
class ExperimentRecord:
    """Bản ghi có cấu trúc cho từng thí nghiệm đổi đúng một biến (`E00..En`).

    Giữ lại cả các thử nghiệm `"discard"` để đảm bảo tính minh bạch và truy vết khoa học.
    """

    exp_id: str
    hypothesis: str
    model_name: str
    val_wrmsse_mean: float
    val_wrmsse_std: float
    train_time_sec: float
    peak_ram_mb: float
    decision: Literal["keep", "discard", "baseline"]
    notes: str = ""


class SeasonalNaiveBaseline(BaseEstimator, RegressorMixin):
    """Mô hình nền phi-ML Tầng 1 theo quy luật mùa vụ ngây thơ (Seasonal Naive).

    Với mỗi dòng `(nhóm, t)`, tra cứu doanh số tại `t - seasonality` (hoặc quay vòng trên
    `seasonality` quan sát gần nhất của nhóm đó) và cắt ngưỡng dự báo ở `>= 0.0`.
    """

    def __init__(
        self,
        seasonality: int = 7,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo tham số chu kỳ mùa vụ và tên cột nhóm/thời gian/mục tiêu."""
        self.seasonality = seasonality
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _extract_group_keys(self, X: pd.DataFrame) -> list[Any]:
        """Tạo danh sách khóa nhóm (đơn hoặc tuple) từ `group_cols` của `X`.

        Tham số:
            X: Bảng dữ liệu đầu vào cần trích xuất khóa nhóm.

        Trả về:
            Danh sách khóa định danh cho từng dòng trong `X`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `group_cols`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].tolist()
        return list(zip(*(X[col].tolist() for col in self.group_cols)))

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> SeasonalNaiveBaseline:
        """Lưu lịch sử doanh số đã sắp xếp xác định theo từng nhóm.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa cột nhóm, thời gian (và tùy chọn `target_col`).
            y: Chuỗi nhãn doanh số; nếu `None` sẽ đọc từ `X[self.target_col]`.

        Trả về:
            Chính đối tượng đã fit (`self`).

        Ngoại lệ:
            ValueError: Nếu tham số không hợp lệ, thiếu cột, lệch độ dài hoặc dữ liệu rỗng.
        """
        if self.seasonality < 1:
            raise ValueError(f"seasonality must be >= 1, got {self.seasonality}")
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        if y is not None:
            target = np.asarray(y, dtype=np.float64)
            if len(target) != len(X):
                raise ValueError(f"y length ({len(target)}) != X length ({len(X)})")
        elif self.target_col in X.columns:
            target = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            raise ValueError(
                f"Target must be supplied via `y` or column `{self.target_col}` in X"
            )

        if len(X) == 0:
            raise ValueError("Cannot fit SeasonalNaiveBaseline on empty data")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)

        work = pd.DataFrame({"__key__": keys, "__t__": times, "__y__": target})
        # Dùng mergesort để bảo toàn thứ tự ổn định khi có bản ghi trùng khóa thời gian.
        work = work.sort_values(["__key__", "__t__"], kind="mergesort")

        self.group_history_: dict[Any, tuple[int, dict[int, float], np.ndarray]] = {}
        for key, grp in work.groupby("__key__", sort=False):
            t_arr = grp["__t__"].to_numpy(dtype=np.int64)
            # Cắt âm ở >= 0.0 vì doanh số thực tế không thể nhận giá trị âm.
            y_arr = np.clip(grp["__y__"].to_numpy(dtype=np.float64), 0.0, None)
            day_map = {int(t_val): float(y_val) for t_val, y_val in zip(t_arr, y_arr)}
            self.group_history_[key] = (int(t_arr[-1]), day_map, y_arr)

        self.global_fallback_: float = float(np.clip(np.mean(target), 0.0, None))
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Dự báo doanh số không âm bằng phép tra cứu lag mùa vụ cho từng dòng.

        Tham số:
            X: Bảng dữ liệu cần dự báo, bắt buộc có `group_cols` và `time_col`.

        Trả về:
            Mảng NumPy 1D chứa giá trị dự báo đã cắt ngưỡng `>= 0.0`.

        Ngoại lệ:
            NotFittedError: Nếu mô hình chưa được gọi `fit`.
            ValueError: Nếu thiếu cột thời gian hoặc cột nhóm bắt buộc.
        """
        check_is_fitted(self, ["group_history_", "global_fallback_"])
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)
        preds = np.empty(len(X), dtype=np.float64)

        for idx, (key, t_val) in enumerate(zip(keys, times)):
            t_int = int(t_val)
            # Ưu tiên tra cứu chính xác t - seasonality; nhóm chưa từng thấy dùng trung bình.
            if key not in self.group_history_:
                preds[idx] = self.global_fallback_
                continue

            last_day, day_map, y_arr = self.group_history_[key]
            lag_day = t_int - self.seasonality
            if lag_day in day_map:
                preds[idx] = day_map[lag_day]
            # Khi vượt quá ngày cuối lịch sử, lặp vòng trên cửa sổ `seasonality` ngày gần nhất.
            elif t_int > last_day:
                tail = y_arr[-self.seasonality :]
                pos = (t_int - last_day - 1) % len(tail)
                preds[idx] = float(tail[pos])
            else:
                preds[idx] = float(y_arr[-1])

        return np.clip(preds, 0.0, None)


def get_process_rss_mb() -> float:
    """Đo bộ nhớ RSS hiện tại của tiến trình tính bằng MB (dùng `psutil` nếu có)."""
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0**2))
    except ImportError:
        if tracemalloc.is_tracing():
            current, _ = tracemalloc.get_traced_memory()
            return float(current / (1024.0**2))
        return 0.0


def get_process_peak_wset_mb() -> float | None:
    """Trả về đỉnh RAM mức hệ điều hành (MB: Windows `peak_wset`, POSIX `ru_maxrss`)."""
    try:
        import psutil

        mem = psutil.Process(os.getpid()).memory_info()
        peak_wset = getattr(mem, "peak_wset", None)
        if peak_wset is not None:
            return float(peak_wset / (1024.0**2))
    except ImportError:
        pass
    # Dự phòng đa nền tảng (Google Colab/Linux trả KB, macOS trả byte).
    try:
        import resource

        ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if ru_maxrss > 0.0:
            divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
            return float(ru_maxrss / divisor)
    except (ImportError, AttributeError, ValueError):
        pass
    return None


class PeakRamTracker:
    """Theo dõi mức sử dụng RAM đỉnh (MB) một cách trung thực trong một phiên thí nghiệm."""

    def __init__(self, include_os_peak: bool = False) -> None:
        """Khởi tạo bộ đo RAM với tùy chọn cộng gộp `peak_wset` mức hệ điều hành."""
        self.include_os_peak = include_os_peak
        self.peak_mb: float = 0.0
        self.sample()

    def sample(self) -> float:
        """Lấy mẫu RSS hiện tại và cập nhật ngưỡng đỉnh `peak_mb`."""
        current = get_process_rss_mb()
        if current > self.peak_mb:
            self.peak_mb = current
        if self.include_os_peak:
            os_peak = get_process_peak_wset_mb()
            if os_peak is not None and os_peak > self.peak_mb:
                self.peak_mb = os_peak
        return current


class M5HierarchyMatrixEvaluator:
    """Bộ đánh giá WRMSSE 12 cấp vector hóa trên ma trận 2D `(n_series, n_days)`.

    Xây dựng sẵn ma trận tổng hợp thưa CSR `S` kích thước `(n_agg_series, n_bottom)` một lần
    duy nhất (ví dụ `42.840 × 30.490` chỉ chiếm `< 5 MB`), giúp tính chính xác WRMSSE 12 cấp
    khớp tuyệt đối `evaluate_m5_hierarchy()` (sai số `<= 1e-9`) mà không cần pivot bảng dài
    58,3 triệu dòng.
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        metadata_cols: tuple[str, ...] = HIERARCHY_METADATA_COLS,
    ) -> None:
        """Khởi tạo ma trận tổng hợp 12 cấp CSR từ các cột siêu dữ liệu cấp đáy."""
        missing = [col for col in metadata_cols if col not in metadata_df.columns]
        if missing:
            raise ValueError(f"Missing hierarchy metadata column(s): {missing}")
        if metadata_df.empty:
            raise ValueError("metadata_df must not be empty")
        if metadata_df[list(metadata_cols)].isna().any().any():
            raise ValueError("metadata_df contains null values in hierarchy metadata columns")

        self.metadata_cols = metadata_cols
        self.n_bottom = int(len(metadata_df))
        meta_str = pd.DataFrame(
            {col: metadata_df[col].astype(str).to_numpy() for col in metadata_cols}
        )

        row_indices: list[np.ndarray] = []
        col_indices: list[np.ndarray] = []
        level_id_parts: list[np.ndarray] = []
        series_id_parts: list[str] = []
        bottom_arange = np.arange(self.n_bottom, dtype=np.int32)
        row_offset = 0

        for level_id, group_cols in enumerate(M5_HIERARCHY_LEVEL_COLS, start=1):
            if not group_cols:
                row_indices.append(np.full(self.n_bottom, row_offset, dtype=np.int32))
                col_indices.append(bottom_arange)
                level_id_parts.append(np.array([level_id], dtype=np.int32))
                series_id_parts.append("TOTAL")
                row_offset += 1
            else:
                # Khớp thứ tự nhóm sort=True, observed=True với `aggregate_hierarchy_levels()`.
                group_by: str | list[str] = (
                    group_cols[0] if len(group_cols) == 1 else list(group_cols)
                )
                grouped = meta_str.groupby(group_by, sort=True, observed=True)
                group_codes = grouped.ngroup().to_numpy(dtype=np.int32)
                n_groups = int(group_codes.max()) + 1
                row_indices.append(group_codes + row_offset)
                col_indices.append(bottom_arange)
                level_id_parts.append(np.full(n_groups, level_id, dtype=np.int32))
                for key in grouped.groups.keys():
                    if len(group_cols) == 1:
                        series_id_parts.append(str(key))
                    else:
                        series_id_parts.append("|".join(str(part) for part in key))
                row_offset += n_groups

        all_rows = np.concatenate(row_indices)
        all_cols = np.concatenate(col_indices)
        ones = np.ones(len(all_rows), dtype=np.float64)
        self.agg_matrix = sparse.csr_matrix(
            (ones, (all_rows, all_cols)),
            shape=(row_offset, self.n_bottom),
        )
        self.level_ids = np.concatenate(level_id_parts)
        self.series_ids = series_id_parts
        self.n_agg_series = int(row_offset)
        self.n_levels = len(M5_HIERARCHY_LEVEL_COLS)
        self.level_masks: dict[int, np.ndarray] = {
            lvl: (self.level_ids == lvl) for lvl in range(1, self.n_levels + 1)
        }

    def compute_weights(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        window_days: int = M5_FORECAST_HORIZON,
    ) -> np.ndarray:
        """Tính vector trọng số 12 cấp chỉ từ `window_days` ngày cuối tập Train (`L2`).

        Tham số:
            train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
            train_prices_2d: Ma trận giá bán huấn luyện `(n_bottom, n_train)` (có thể chứa `NaN`
                ở ô chưa mở bán với `sales == 0`).
            window_days: Số ngày cuối tập Train dùng tính trọng số doanh thu đô-la.

        Trả về:
            Mảng trọng số 1D kích thước `(n_agg_series,)` có tổng bằng `1.0`.
        """
        if window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {window_days}")
        sales_arr = np.asarray(train_sales_2d)
        prices_arr = np.asarray(train_prices_2d)
        if sales_arr.ndim != 2 or prices_arr.ndim != 2:
            raise ValueError(
                "train_sales_2d and train_prices_2d must be 2D arrays; "
                f"got ndim={sales_arr.ndim} and {prices_arr.ndim}"
            )
        if sales_arr.shape != prices_arr.shape:
            raise ValueError(
                "train_sales_2d and train_prices_2d must have identical shape; "
                f"got {sales_arr.shape} vs {prices_arr.shape}"
            )
        if sales_arr.shape[0] != self.n_bottom or sales_arr.shape[1] < 1:
            raise ValueError(
                f"Expected shape ({self.n_bottom}, >=1), got {sales_arr.shape}"
            )

        w_days = min(int(window_days), int(sales_arr.shape[1]))
        sales_win = np.asarray(sales_arr[:, -w_days:], dtype=np.float64)
        prices_win = np.asarray(prices_arr[:, -w_days:], dtype=np.float64)

        if not np.isfinite(sales_win).all():
            raise ValueError("Train sales must be finite")
        if np.any(sales_win < 0.0):
            raise ValueError("Train sales must be non-negative")
        nan_price_mask = np.isnan(prices_win)
        if np.any(nan_price_mask & (sales_win > 0.0)):
            raise ValueError(
                "Positive train sales encountered with NaN sell_price in weight window"
            )
        safe_prices = np.where(nan_price_mask, 0.0, prices_win)
        if np.any(safe_prices < 0.0) or not np.isfinite(safe_prices).all():
            raise ValueError("Train prices must be finite and non-negative")

        bottom_dollars = np.sum(sales_win * safe_prices, axis=1, dtype=np.float64)
        agg_dollars = np.asarray(self.agg_matrix @ bottom_dollars, dtype=np.float64)

        level_target = 1.0 / float(self.n_levels)
        weights = np.empty(self.n_agg_series, dtype=np.float64)
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            lvl_dollars = agg_dollars[mask]
            total_dollar = float(np.sum(lvl_dollars))
            if total_dollar > 0.0:
                weights[mask] = (lvl_dollars / total_dollar) * level_target
            else:
                weights[mask] = level_target / float(len(lvl_dollars))
        return weights

    def evaluate_fold(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        val_true_2d: np.ndarray,
        val_pred_2d: np.ndarray,
        weight_window_days: int = M5_FORECAST_HORIZON,
        diff_chunk_size: int = 256,
    ) -> dict[str, Any]:
        """Đánh giá WRMSSE 12 cấp vector hóa cho 1 fold với mức RAM tối thiểu.

        Khớp công thức toán học của `evaluate_m5_hierarchy()` (sai số `<= 1e-9`), sử dụng
        tính chất tuyến tính `diff(S @ Y) == S @ diff(Y)` và chia khối theo cột thời gian để
        tránh cấp phát ma trận `(42.840 × 1.885)` dày đặc trong RAM.

        Tham số:
            train_sales_2d: Ma trận doanh số Train `(n_bottom, n_train)` (`n_train >= 2`).
            train_prices_2d: Ma trận giá Train `(n_bottom, n_train)`.
            val_true_2d: Ma trận doanh số thực tế Val `(n_bottom, horizon)`.
            val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
            weight_window_days: Số ngày cuối Train dùng tính trọng số doanh thu (`L2`).
            diff_chunk_size: Kích thước khối cột ngày khi tính mẫu số sai phân RMSSE.

        Trả về:
            Từ điển gồm `wrmsse`, `level_wrmsse` (`1..12`), `n_series`, `rmsse_mean`.
        """
        tr_sales = np.asarray(train_sales_2d, dtype=np.float64)
        va_true = np.asarray(val_true_2d, dtype=np.float64)
        va_pred = np.asarray(val_pred_2d, dtype=np.float64)

        if tr_sales.ndim != 2 or tr_sales.shape[0] != self.n_bottom or tr_sales.shape[1] < 2:
            raise ValueError(
                f"train_sales_2d must have shape ({self.n_bottom}, >=2); got {tr_sales.shape}"
            )
        if va_true.ndim != 2 or va_pred.ndim != 2 or va_true.shape != va_pred.shape:
            raise ValueError("val_true_2d and val_pred_2d must be 2D arrays of identical shape")
        if va_true.shape[0] != self.n_bottom or va_true.shape[1] < 1:
            raise ValueError(
                f"val_true_2d must have shape ({self.n_bottom}, >=1); got {va_true.shape}"
            )
        if not (
            np.isfinite(tr_sales).all()
            and np.isfinite(va_true).all()
            and np.isfinite(va_pred).all()
        ):
            raise ValueError("Inputs to evaluate_fold must be finite")
        if np.any(tr_sales < 0.0) or np.any(va_true < 0.0):
            raise ValueError("train_sales_2d and val_true_2d must be non-negative")

        weights = self.compute_weights(
            train_sales_2d=tr_sales,
            train_prices_2d=train_prices_2d,
            window_days=weight_window_days,
        )

        # Tính mẫu số RMSSE theo khối cột ngày: diff(S @ Y) == S @ diff(Y) giữ đỉnh RAM < 200 MB.
        n_diffs = tr_sales.shape[1] - 1
        sum_sq_diff = np.zeros(self.n_agg_series, dtype=np.float64)
        step = max(1, int(diff_chunk_size))
        for start in range(0, n_diffs, step):
            end = min(start + step, n_diffs)
            diff_chunk = tr_sales[:, start + 1 : end + 1] - tr_sales[:, start:end]
            agg_diff = np.asarray(self.agg_matrix @ diff_chunk, dtype=np.float64)
            sum_sq_diff += np.sum(agg_diff * agg_diff, axis=1)
        denom = sum_sq_diff / float(n_diffs)

        agg_true = np.asarray(self.agg_matrix @ va_true, dtype=np.float64)
        agg_pred = np.asarray(self.agg_matrix @ va_pred, dtype=np.float64)
        numer = np.mean((agg_true - agg_pred) ** 2, axis=1)

        # Áp dụng chính xác quy tắc mẫu số 0 giống `compute_rmsse()` trong `evaluate.py`.
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        rmsse_vals = np.where(
            (denom == 0.0) & (numer == 0.0),
            0.0,
            np.sqrt(numer / safe_denom),
        )

        total_wrmsse = compute_wrmsse(rmsse_vals, weights)
        level_wrmsse: dict[int, float] = {}
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            level_wrmsse[lvl] = float(np.sum(rmsse_vals[mask] * weights[mask]) * self.n_levels)

        return {
            "wrmsse": float(total_wrmsse),
            "level_wrmsse": level_wrmsse,
            "n_series": self.n_agg_series,
            "rmsse_mean": float(np.mean(rmsse_vals)),
        }


def evaluate_m5_hierarchy_matrix(
    metadata_df: pd.DataFrame,
    train_sales_2d: np.ndarray,
    train_prices_2d: np.ndarray,
    val_true_2d: np.ndarray,
    val_pred_2d: np.ndarray,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Hàm tiện ích đánh giá WRMSSE 12 cấp vector hóa trực tiếp từ ma trận 2D.

    Tham số:
        metadata_df: Bảng chứa 5 cột định danh phân cấp (`item_id..state_id`) khớp hàng ma trận.
        train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
        train_prices_2d: Ma trận giá huấn luyện `(n_bottom, n_train)`.
        val_true_2d: Ma trận giá trị thực tế Val `(n_bottom, horizon)`.
        val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
        weight_window_days: Số ngày cuối tập Train dùng tính trọng số (`L2`).

    Trả về:
        Từ điển kết quả gồm `wrmsse`, `level_wrmsse`, `n_series`, `rmsse_mean`.
    """
    evaluator = M5HierarchyMatrixEvaluator(metadata_df)
    return evaluator.evaluate_fold(
        train_sales_2d=train_sales_2d,
        train_prices_2d=train_prices_2d,
        val_true_2d=val_true_2d,
        val_pred_2d=val_pred_2d,
        weight_window_days=weight_window_days,
    )


def predict_seasonal_naive_matrix(
    train_sales_2d: np.ndarray,
    train_days: Sequence[int],
    val_days: Sequence[int],
    seasonality: int = 7,
    clip_min: float = 0.0,
) -> np.ndarray:
    """Dự báo Seasonal Naive vector hóa trên ma trận 2D `(n_series, n_train)`.

    Khớp hoàn toàn logic tra cứu `t - seasonality` và quay vòng cửa sổ cuối của
    `SeasonalNaiveBaseline` nhưng không dùng vòng lặp Python trên từng chuỗi SKU.

    Tham số:
        train_sales_2d: Ma trận doanh số Train `(n_series, n_train)` theo thứ tự `train_days`.
        train_days: Dãy chỉ số ngày `d_num` tăng dần tương ứng các cột của `train_sales_2d`.
        val_days: Dãy chỉ số ngày `d_num` cần dự báo.
        seasonality: Chu kỳ mùa vụ (mặc định `7`, hoặc `28` để tham chiếu).
        clip_min: Cận dưới cắt dự báo không âm (mặc định `0.0`).

    Trả về:
        Ma trận dự báo `float64` có shape `(n_series, len(val_days))`.
    """
    if seasonality < 1:
        raise ValueError(f"seasonality must be >= 1, got {seasonality}")
    sales_arr = np.asarray(train_sales_2d, dtype=np.float64)
    if sales_arr.ndim != 2 or sales_arr.shape[1] == 0:
        raise ValueError("train_sales_2d must be a non-empty 2D array")
    if not np.isfinite(sales_arr).all():
        raise ValueError("train_sales_2d must contain only finite values")

    tr_days = np.asarray(list(train_days), dtype=np.int64)
    va_days = np.asarray(list(val_days), dtype=np.int64)
    if len(tr_days) != sales_arr.shape[1]:
        raise ValueError(
            f"train_days length ({len(tr_days)}) != train_sales_2d columns ({sales_arr.shape[1]})"
        )
    if len(np.unique(tr_days)) != len(tr_days):
        raise ValueError("train_days must not contain duplicate day indices")
    if len(va_days) == 0:
        raise ValueError("val_days must not be empty")

    # Đảm bảo thứ tự thời gian ổn định bằng mergesort khi tính tra cứu ngày.
    order = np.argsort(tr_days, kind="mergesort")
    sorted_days = tr_days[order]
    sorted_sales = np.clip(sales_arr[:, order], clip_min, None)

    last_day = int(sorted_days[-1])
    day_to_col = {int(d): idx for idx, d in enumerate(sorted_days)}
    tail = sorted_sales[:, -seasonality:]
    tail_len = tail.shape[1]

    preds = np.empty((sorted_sales.shape[0], len(va_days)), dtype=np.float64)
    for col_out, t_val in enumerate(va_days):
        t_int = int(t_val)
        lag_day = t_int - seasonality
        if lag_day in day_to_col:
            preds[:, col_out] = sorted_sales[:, day_to_col[lag_day]]
        elif t_int > last_day:
            pos = (t_int - last_day - 1) % tail_len
            preds[:, col_out] = tail[:, pos]
        else:
            preds[:, col_out] = sorted_sales[:, -1]

    return np.clip(preds, clip_min, None)


def build_price_matrix(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    day_cols: Sequence[str],
) -> np.ndarray:
    """Dựng ma trận giá bán 2D `float32` kích thước `(n_series, n_days)` theo `(store, item, wk)`.

    Các ô trước tuần mở bán đầu tiên (chưa xuất hiện trong `sell_prices.csv`) giữ nguyên `NaN`
    để LightGBM xử lý tự nhiên mà không rò rỉ tương lai.

    Tham số:
        sales_val_df: Bảng doanh số rộng chứa `store_id` và `item_id`.
        calendar_df: Bảng lịch ánh xạ `d -> wm_yr_wk`.
        prices_df: Bảng giá bán lẻ đã cắt tại `valid_end_day <= 1913`.
        day_cols: Danh sách tên cột ngày `d_1..d_end` đã sắp tăng dần.

    Trả về:
        Ma trận `np.ndarray` kiểu `float32` có shape `(len(sales_val_df), len(day_cols))`.
    """
    n_series = len(sales_val_df)
    n_days = len(day_cols)
    if n_series == 0 or n_days == 0:
        raise ValueError("sales_val_df and day_cols must not be empty")

    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    missing_days = [col for col in day_cols if col not in cal_indexed.index]
    if missing_days:
        raise ValueError(f"Day column(s) missing from calendar_df['d']: {missing_days[:5]}")

    day_weeks = cal_indexed.loc[list(day_cols), "wm_yr_wk"].to_numpy(dtype=np.int32)
    uniq_weeks, week_inv = np.unique(day_weeks, return_inverse=True)

    wk_price = np.full((n_series, len(uniq_weeks)), np.nan, dtype=np.float32)
    if not prices_df.empty:
        # Sắp xếp tất định bằng mergesort trước khi điền ma trận tuần × chuỗi.
        prices_sorted = prices_df.sort_values(
            ["store_id", "item_id", "wm_yr_wk"],
            kind="mergesort",
        )
        key_index = pd.MultiIndex.from_arrays(
            [sales_val_df["store_id"].astype(str), sales_val_df["item_id"].astype(str)]
        )
        key_to_row = pd.Series(np.arange(n_series, dtype=np.int32), index=key_index)
        wk_to_col = pd.Series(np.arange(len(uniq_weeks), dtype=np.int32), index=uniq_weeks)

        p_keys = pd.MultiIndex.from_arrays(
            [prices_sorted["store_id"].astype(str), prices_sorted["item_id"].astype(str)]
        )
        p_rows = key_to_row.reindex(p_keys).to_numpy()
        p_cols = wk_to_col.reindex(prices_sorted["wm_yr_wk"].to_numpy(dtype=np.int32)).to_numpy()
        valid_mask = pd.notna(p_rows) & pd.notna(p_cols)
        if valid_mask.any():
            wk_price[
                p_rows[valid_mask].astype(np.int32),
                p_cols[valid_mask].astype(np.int32),
            ] = prices_sorted["sell_price"].to_numpy(dtype=np.float32)[valid_mask]

    return wk_price[:, week_inv]


class E01FeatureBuilder:
    """Bộ dựng ma trận đặc trưng `float32` gọn nhẹ cho Baseline Tầng 2 (`E01`).

    Tuân thủ nghiêm ngặt ranh giới `E01` của `docs/IMPLEMENTATION_PLAN.md` §4.3:
    chỉ gồm 5 định danh phân cấp tĩnh + 11 biến lịch cơ bản + 1 giá tuần gốc `sell_price`.
    Từ điển mã hóa chuỗi sự kiện (`event_*`) được `fit` nội bộ trên `train_days` của từng fold
    để chặn hoàn toàn rò rỉ `L1.2`.
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
    ) -> None:
        """Chuẩn bị trước các vector tĩnh và vector lịch đã căn khớp `day_cols`."""
        self.n_series = int(len(sales_val_df))
        self.n_days = int(len(day_cols))
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != "
                f"expected ({self.n_series}, {self.n_days})"
            )
        missing_static = [c for c in E01_STATIC_CATEGORICAL_COLS if c not in sales_val_df.columns]
        if missing_static:
            raise ValueError(f"Missing static categorical column(s): {missing_static}")
        if sales_val_df[list(E01_STATIC_CATEGORICAL_COLS)].isna().any().any():
            raise ValueError("sales_val_df contains null values in static categorical columns")

        # Mã hóa danh mục tĩnh theo thứ tự từ điển tăng dần để tất định tuyệt đối.
        self.static_codes: list[np.ndarray] = []
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.float32)
            self.static_codes.append(codes)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        missing_cal_days = [col for col in day_cols if col not in cal_indexed.index]
        if missing_cal_days:
            raise ValueError(
                f"Day column(s) missing from calendar_df['d']: {missing_cal_days[:5]}"
            )
        cal_sub = cal_indexed.loc[list(day_cols)]
        parsed_dates = pd.to_datetime(cal_sub["date"])
        self.wday = cal_sub["wday"].to_numpy(dtype=np.float32)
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
                filled_events = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled_events.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        self.event_vocabs_: dict[str, dict[str, float]] = {}

    def fit_fold_vocab(self, train_col_indices: np.ndarray) -> E01FeatureBuilder:
        """Học từ điển mã hóa cột sự kiện chỉ trên các ngày huấn luyện của fold (`L1.2`)."""
        self.event_vocabs_ = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            train_vals = self.raw_events[ev_col][train_col_indices]
            unique_events = sorted(set(train_vals.tolist()) | {"NONE"})
            # Quy ước "NONE" luôn mang mã 0.0; sự kiện chưa từng gặp ở Val cũng về 0.0.
            ordered = ["NONE"] + [v for v in unique_events if v != "NONE"]
            self.event_vocabs_[ev_col] = {val: float(idx) for idx, val in enumerate(ordered)}
        return self

    def _encode_event_col(self, ev_col: str, col_indices: np.ndarray) -> np.ndarray:
        """Ánh xạ chuỗi sự kiện trên `col_indices` sang mã số `float32` từ từ điển đã fit."""
        vocab = self.event_vocabs_[ev_col]
        vals = self.raw_events[ev_col][col_indices]
        return np.array([vocab.get(str(v), 0.0) for v in vals], dtype=np.float32)

    def build_matrix(
        self,
        day_col_indices: np.ndarray,
        series_indices: np.ndarray | None = None,
        zero_features: bool = False,
    ) -> np.ndarray:
        """Tạo ma trận đặc trưng 2D `float32` theo thứ tự ngày-ngoài / chuỗi-trong.

        Tham số:
            day_col_indices: Chỉ số cột ngày (0-based tương ứng `day_cols`).
            series_indices: Chỉ số hàng chuỗi tùy chọn (mặc định dùng toàn bộ chuỗi).
            zero_features: Nếu `True`, trả về ma trận toàn `0.0` cho Sanity Check #2.

        Trả về:
            Ma trận `float32` shape `(len(day_col_indices) * n_sel_series, 17)`.
        """
        day_idx = np.asarray(day_col_indices, dtype=np.int64)
        sel_series = (
            np.arange(self.n_series, dtype=np.int64)
            if series_indices is None
            else np.asarray(series_indices, dtype=np.int64)
        )
        n_d = len(day_idx)
        n_s = len(sel_series)
        n_features = len(E01_FEATURE_NAMES)

        if zero_features:
            return np.zeros((n_d * n_s, n_features), dtype=np.float32)

        if not self.event_vocabs_:
            raise RuntimeError("Call fit_fold_vocab() on train days before build_matrix()")

        X = np.empty((n_d * n_s, n_features), dtype=np.float32)
        for j, static_arr in enumerate(self.static_codes):
            X[:, j] = np.tile(static_arr[sel_series], n_d)

        cal_arrays = (
            self.wday[day_idx],
            self.month[day_idx],
            self.year[day_idx],
            self.mday[day_idx],
            self._encode_event_col("event_name_1", day_idx),
            self._encode_event_col("event_type_1", day_idx),
            self._encode_event_col("event_name_2", day_idx),
            self._encode_event_col("event_type_2", day_idx),
            self.snap_ca[day_idx],
            self.snap_tx[day_idx],
            self.snap_wi[day_idx],
        )
        for j, cal_arr in enumerate(cal_arrays, start=5):
            X[:, j] = np.repeat(cal_arr, n_s)

        # Lấy lát giá 2D rồi chuyển vị sang thứ tự ngày-ngoài / chuỗi-trong khớp với nhãn y.
        price_slice = self.price_mat[np.ix_(sel_series, day_idx)]
        X[:, 16] = price_slice.T.reshape(-1)
        return X


def log_experiment(
    record: ExperimentRecord,
    log_csv_path: Path,
    use_mlflow: bool = False,
    replace_existing: bool = False,
) -> Path:
    """Ghi một `ExperimentRecord` vào file CSV (nối thêm hoặc cập nhật theo `exp_id`).

    Tham số:
        record: Bản ghi kết quả thí nghiệm cần lưu.
        log_csv_path: Đường dẫn file nhật ký CSV (ví dụ `reports/experiments.csv`).
        use_mlflow: Nếu `True`, gửi thêm tham số và chỉ số đánh giá lên MLflow.
        replace_existing: Nếu `True`, thay thế bản ghi có cùng `exp_id` tại chỗ để đảm bảo
            tính lũy đẳng (idempotent) khi chạy lại pipeline mà vẫn giữ nguyên thứ tự các
            thí nghiệm khác. Mặc định `False` để tương thích ngược chế độ ghi nối.

    Trả về:
        Đường dẫn `Path` tới file CSV đã ghi.

    Ngoại lệ:
        ImportError: Khi `use_mlflow=True` nhưng môi trường chưa cài `mlflow`.
    """
    csv_path = Path(log_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([asdict(record)])
    if replace_existing and csv_path.is_file() and csv_path.stat().st_size > 0:
        existing_df = pd.read_csv(csv_path)
        if "exp_id" in existing_df.columns:
            match_mask = existing_df["exp_id"].astype(str) == str(record.exp_id)
            if match_mask.any():
                # Thay thế tại vị trí xuất hiện đầu tiên và loại bỏ mọi dòng trùng `exp_id`.
                first_pos = int(np.flatnonzero(match_mask.to_numpy())[0])
                kept_before = existing_df.iloc[:first_pos]
                kept_after = existing_df.iloc[first_pos + 1 :]
                kept_after = kept_after.loc[
                    kept_after["exp_id"].astype(str) != str(record.exp_id)
                ]
                combined = pd.concat([kept_before, row_df, kept_after], ignore_index=True)
            else:
                combined = pd.concat([existing_df, row_df], ignore_index=True)
        else:
            combined = pd.concat([existing_df, row_df], ignore_index=True)
        combined.to_csv(csv_path, index=False)
    else:
        # Chỉ ghi dòng tiêu đề khi file CSV chưa tồn tại hoặc rỗng 0 byte để tránh mất header.
        write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
        row_df.to_csv(csv_path, mode="a", header=write_header, index=False)

    if use_mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "mlflow is required when use_mlflow=True; install mlflow or pass use_mlflow=False."
            ) from exc

        with mlflow.start_run(run_name=record.exp_id):
            mlflow.log_params(
                {
                    "exp_id": record.exp_id,
                    "model_name": record.model_name,
                    "hypothesis": record.hypothesis,
                    "decision": record.decision,
                }
            )
            mlflow.log_metrics(
                {
                    "val_wrmsse_mean": record.val_wrmsse_mean,
                    "val_wrmsse_std": record.val_wrmsse_std,
                    "train_time_sec": record.train_time_sec,
                    "peak_ram_mb": record.peak_ram_mb,
                }
            )
    return csv_path


def _resolve_stage3_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình nền `base` + `cv_temporal` + `baseline` rồi ghi đè `config` truyền vào."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml"),
        override=config,
    )


def _build_lgb_train_params(lgb_cfg: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
    """Chuẩn hóa từ điển tham số LightGBM tất định từ `configs/baseline.yaml`."""
    n_estimators = int(lgb_cfg.get("n_estimators", 1000))
    early_stopping_rounds = int(lgb_cfg.get("early_stopping_rounds", 50))
    params: dict[str, Any] = {
        "objective": str(lgb_cfg.get("objective", "tweedie")),
        "tweedie_variance_power": float(lgb_cfg.get("tweedie_variance_power", 1.1)),
        "metric": str(lgb_cfg.get("metric", "rmse")),
        "learning_rate": float(lgb_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_cfg.get("num_leaves", 63)),
        "min_child_samples": int(lgb_cfg.get("min_child_samples", 50)),
        "subsample": float(lgb_cfg.get("subsample", 0.8)),
        "colsample_bytree": float(lgb_cfg.get("colsample_bytree", 0.8)),
        "random_state": int(lgb_cfg.get("random_state", DEFAULT_SEED)),
        "data_random_seed": int(lgb_cfg.get("data_random_seed", DEFAULT_SEED)),
        "feature_fraction_seed": int(lgb_cfg.get("feature_fraction_seed", DEFAULT_SEED)),
        "bagging_seed": int(lgb_cfg.get("bagging_seed", DEFAULT_SEED)),
        "deterministic": bool(lgb_cfg.get("deterministic", True)),
        "force_col_wise": bool(lgb_cfg.get("force_col_wise", True)),
        "n_jobs": int(lgb_cfg.get("n_jobs", -1)),
        "verbose": -1,
    }
    return params, n_estimators, early_stopping_rounds


def _extract_fold_splits(
    folds_df: pd.DataFrame,
    day_to_col_idx: dict[int, int],
) -> list[dict[str, Any]]:
    """Tách danh sách chỉ số ngày train/val đã sắp xếp tăng dần cho từng fold."""
    splits: list[dict[str, Any]] = []
    for fold_id, sub in folds_df.groupby("fold", sort=True):
        train_days = np.sort(
            sub.loc[sub["split"] == "train", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        val_days = np.sort(
            sub.loc[sub["split"] == "val", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        missing_days = [
            int(d)
            for d in np.concatenate([train_days, val_days])
            if int(d) not in day_to_col_idx
        ]
        if missing_days:
            raise ValueError(
                f"Fold {int(fold_id)} references day index(es) missing from sales table: "
                f"{missing_days[:5]}"
            )
        tr_idx = np.array([day_to_col_idx[int(d)] for d in train_days], dtype=np.int64)
        va_idx = np.array([day_to_col_idx[int(d)] for d in val_days], dtype=np.int64)
        splits.append(
            {
                "fold": int(fold_id),
                "train_days": train_days,
                "val_days": val_days,
                "train_idx": tr_idx,
                "val_idx": va_idx,
            }
        )
    return splits


def run_e00_seasonal_naive(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 1 (`E00` — `SeasonalNaiveBaseline`) trên đủ 5 folds.

    Chạy phiên bản chính `seasonality=7` và phiên bản tham chiếu `fallback_seasonality=28`,
    lưu mảng dự đoán OOF + metadata vào `models/` và ghi log `E00` (`decision="baseline"`).
    """
    t1_cfg = cfg.get("baseline", {}).get("tier1_seasonal_naive", {})
    seasonality = int(t1_cfg.get("seasonality", 7))
    fallback_seasonality = int(t1_cfg.get("fallback_seasonality", 28))
    clip_min = float(t1_cfg.get("clip_min", 0.0))
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_primary = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_train_means: list[float] = []

    for f_pos, split in enumerate(fold_splits):
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        tr_sales = sales_mat[:, tr_idx]
        tr_prices = price_mat[:, tr_idx]
        va_true = sales_mat[:, va_idx]

        pred_mat = predict_seasonal_naive_matrix(
            train_sales_2d=tr_sales,
            train_days=split["train_days"],
            val_days=split["val_days"],
            seasonality=seasonality,
            clip_min=clip_min,
        )
        oof_primary[f_pos] = pred_mat.astype(np.float32)
        eval_res = evaluator.evaluate_fold(
            train_sales_2d=tr_sales,
            train_prices_2d=tr_prices,
            val_true_2d=va_true,
            val_pred_2d=pred_mat,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(eval_res["wrmsse"]))
        fold_level_wrmsse[int(split["fold"])] = eval_res["level_wrmsse"]
        fold_train_means.append(float(np.mean(tr_sales)))
        ram_tracker.sample()

    train_time_sec = float(time.perf_counter() - t_start)

    # Chạy thêm tham chiếu seasonality=28 (không tính vào thời gian chạy chính của s=7).
    oof_fallback = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fallback_fold_wrmsse: list[float] = []
    for f_pos, split in enumerate(fold_splits):
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        pred_fb = predict_seasonal_naive_matrix(
            train_sales_2d=sales_mat[:, tr_idx],
            train_days=split["train_days"],
            val_days=split["val_days"],
            seasonality=fallback_seasonality,
            clip_min=clip_min,
        )
        oof_fallback[f_pos] = pred_fb.astype(np.float32)
        fb_eval = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_fb,
            weight_window_days=weight_window_days,
        )
        fallback_fold_wrmsse.append(float(fb_eval["wrmsse"]))
        ram_tracker.sample()

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    fb_mean = float(np.mean(fallback_fold_wrmsse))
    fb_std = float(np.std(fallback_fold_wrmsse))
    min_pred = float(np.min(oof_primary))
    oof_mean = float(np.mean(oof_primary))

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{seasonality}.npy"
    fb_oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{fallback_seasonality}.npy"
    meta_path = paths.models_dir / "e00_seasonal_naive_meta.json"
    np.save(oof_path, oof_primary)
    np.save(fb_oof_path, oof_fallback)

    result: dict[str, Any] = {
        "exp_id": "E00",
        "model_name": f"seasonal_naive_{seasonality}",
        "seasonality": seasonality,
        "fallback_seasonality": fallback_seasonality,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fallback_val_wrmsse_mean": fb_mean,
        "fallback_val_wrmsse_std": fb_std,
        "fallback_fold_wrmsse": fallback_fold_wrmsse,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": float(ram_tracker.peak_mb),
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": bool(np.isfinite(oof_primary).all()),
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "oof_path": str(oof_path),
        "fallback_oof_path": str(fb_oof_path),
        "meta_path": str(meta_path),
    }

    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    if log_to_csv:
        notes = (
            f"Tier-1 Non-ML Proxy (s={seasonality}); ref s={fallback_seasonality} "
            f"WRMSSE={fb_mean:.6f}+/-{fb_std:.6f}; folds={[round(v, 4) for v in fold_wrmsse]}"
        )
        record = ExperimentRecord(
            exp_id="E00",
            hypothesis=(
                f"San toi thieu Tier-1: lap chu ky {seasonality} ngay gan nhat "
                "(SeasonalNaiveBaseline tren 5 folds co dinh)"
            ),
            model_name=f"seasonal_naive_{seasonality}",
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=train_time_sec,
            peak_ram_mb=float(ram_tracker.peak_mb),
            decision="baseline",
            notes=notes,
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )

    return result


def run_e01_lightgbm_baseline(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    e00_val_wrmsse_mean: float | None = None,
    log_to_csv: bool = True,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 2 (`E01` — Global `LightGBM Tweedie`) trên 5 folds cố định.

    Dùng đúng tham số tất định từ `configs/baseline.yaml` (có thể ghi đè qua `configs/local.yaml`),
    chỉ dùng 17 đặc trưng cơ bản tĩnh + lịch + giá bán gốc (`IMPLEMENTATION_PLAN.md` §4.3),
    cắt dự báo `>= 0.0`, lưu OOF + mô hình từng fold + metadata vào `models/` và ghi log `E01`.
    """
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    model_name = str(lgb_cfg.get("model_name", "lightgbm_tweedie"))
    runtime_profile = str(cfg.get("runtime", {}).get("profile", "colab_default"))
    max_ram_mb_cfg = float(cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 12288.0))

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=True)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iterations: list[int] = []
    fold_val_rmse: list[float] = []
    fold_times_sec: list[float] = []
    fold_train_means: list[float] = []
    fold0_init_pred_mean: float = 0.0
    fold0_train_mean: float = 0.0
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    cat_indices = list(E01_CATEGORICAL_INDICES)

    for f_pos, split in enumerate(fold_splits):
        t_fold = time.perf_counter()
        fold_id = int(split["fold"])
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        # Fit từ điển sự kiện nội bộ chỉ trên tập Train của fold (chống rò rỉ L1.2).
        feature_builder.fit_fold_vocab(tr_idx)

        X_tr = feature_builder.build_matrix(tr_idx)
        y_tr = sales_mat[:, tr_idx].T.reshape(-1)
        fold_train_mean = float(np.mean(y_tr))
        fold_train_means.append(fold_train_mean)
        ram_tracker.sample()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            params=params,
            feature_name=list(E01_FEATURE_NAMES),
            categorical_feature=cat_indices,
            free_raw_data=True,
        ).construct()
        # Giải phóng ngay mảng raw float32 sau khi LightGBM hoàn tất binning để giảm đỉnh RAM.
        del X_tr, y_tr
        gc.collect()
        ram_tracker.sample()

        X_va = feature_builder.build_matrix(va_idx)
        y_va = sales_mat[:, va_idx].T.reshape(-1)
        dval = lgb.Dataset(
            X_va,
            label=y_va,
            reference=dtrain,
            params=params,
            feature_name=list(E01_FEATURE_NAMES),
            categorical_feature=cat_indices,
            free_raw_data=False,
        ).construct()
        ram_tracker.sample()

        callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=callbacks,
        )
        ram_tracker.sample()

        best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else n_estimators
        fold_best_iterations.append(best_iter)
        val_metric_dict = booster.best_score.get("val", {})
        metric_name = str(params["metric"])
        fold_val_rmse.append(float(val_metric_dict.get(metric_name, np.nan)))

        if f_pos == 0:
            # Lưu trung bình dự đoán vòng cây đầu tiên để kiểm định Sanity Check #1.
            init_pred = np.clip(booster.predict(X_va, num_iteration=1), 0.0, None)
            fold0_init_pred_mean = float(np.mean(init_pred))
            fold0_train_mean = fold_train_mean

        raw_pred = booster.predict(X_va, num_iteration=best_iter)
        clipped_pred = np.clip(raw_pred, 0.0, None)
        pred_2d = clipped_pred.reshape(n_va, n_series).T
        oof_preds[f_pos] = pred_2d.astype(np.float32)

        eval_res = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        fold_wrmsse.append(float(eval_res["wrmsse"]))
        fold_level_wrmsse[fold_id] = eval_res["level_wrmsse"]

        model_file = paths.models_dir / f"e01_lgbm_fold_{fold_id}.txt"
        booster.save_model(str(model_file), num_iteration=best_iter)
        model_files.append(str(model_file))

        fold_times_sec.append(float(time.perf_counter() - t_fold))
        del dtrain, dval, X_va, y_va, booster
        gc.collect()
        ram_tracker.sample()

    train_time_sec = float(time.perf_counter() - t_start)
    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    min_pred = float(np.min(oof_preds))
    oof_mean = float(np.mean(oof_preds))

    oof_path = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    meta_path = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    np.save(oof_path, oof_preds)

    decision: Literal["keep", "discard"] = (
        "keep"
        if (e00_val_wrmsse_mean is None or val_mean < e00_val_wrmsse_mean)
        else "discard"
    )

    result: dict[str, Any] = {
        "exp_id": "E01",
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fold_best_iterations": fold_best_iterations,
        "fold_val_rmse": fold_val_rmse,
        "fold_times_sec": fold_times_sec,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": float(ram_tracker.peak_mb),
        "runtime_profile": runtime_profile,
        "configured_max_ram_mb": max_ram_mb_cfg,
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": bool(np.isfinite(oof_preds).all()),
        "fold0_init_pred_mean": fold0_init_pred_mean,
        "fold0_train_mean": fold0_train_mean,
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "feature_names": list(E01_FEATURE_NAMES),
        "n_estimators_budget": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "lgb_params": params,
        "decision": decision,
        "oof_path": str(oof_path),
        "model_files": model_files,
        "meta_path": str(meta_path),
    }

    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    if log_to_csv:
        notes = (
            f"Tier-2 End-to-End Baseline (Tweedie p={params['tweedie_variance_power']}, "
            f"17 static+cal+price features, n_est={n_estimators}, "
            f"best_iters={fold_best_iterations}, profile={runtime_profile}, "
            f"max_ram_cfg={max_ram_mb_cfg:.0f}MB, "
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )
        record = ExperimentRecord(
            exp_id="E01",
            hypothesis=(
                "Baseline ML Tier-2 dau tien (LightGBM Tweedie p=1.1, dac trung tinh + lich + "
                "gia co ban nhan qua tren 5 folds co dinh)"
            ),
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=train_time_sec,
            peak_ram_mb=float(ram_tracker.peak_mb),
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


def run_stage3_sanity_checks(
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    e00_result: dict[str, Any],
    e01_result: dict[str, Any],
    cfg: dict[str, Any],
    paths: M5Paths,
) -> dict[str, Any]:
    """Thực thi đủ 3 bài kiểm tra chẩn đoán Karpathy-adapted (điều kiện bắt buộc qua Gate 3).

    1. **Check #1 — Initial Loss & Metric Sanity:** Kiểm tra bậc độ lớn trung bình dự đoán
       khởi tạo/OOF so với trung bình Train, WRMSSE hữu hạn trên mọi fold và `min(pred) >= 0`.
    2. **Check #2 — Zero-Input (Input-Independent) Baseline:** Thay toàn bộ `X` bằng `0` và
       huấn luyện LightGBM trên cùng thiết lập 5 folds để chứng minh `E01` thật thắng rõ rệt.
    3. **Check #3 — Single-Subset Overfit Check:** Lấy lát cắt cố định (ưu tiên cửa hàng `CA_1`,
       tối đa `100` SKU hoạt động × `90` ngày), tắt regularization (`min_child_samples=1`,
       `reg_alpha=0`, `reg_lambda=0`, `num_leaves=127`) và chứng minh Train RMSSE giảm sâu về ~`0`.
    """
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    weight_window_days = int(cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON))
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    base_params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)

    # ------------------------------------------------------------------
    # Sanity Check #1: Initial Loss & Metric Sanity
    # ------------------------------------------------------------------
    e00_folds = np.asarray(e00_result["fold_wrmsse"], dtype=np.float64)
    e01_folds = np.asarray(e01_result["fold_wrmsse"], dtype=np.float64)
    wrmsse_finite_ok = bool(
        np.isfinite(e00_folds).all()
        and np.isfinite(e01_folds).all()
        and (e00_folds >= 0.0).all()
        and (e01_folds >= 0.0).all()
    )
    non_negative_ok = bool(
        e00_result["all_preds_finite"]
        and e01_result["all_preds_finite"]
        and float(e00_result["min_pred"]) >= 0.0
        and float(e01_result["min_pred"]) >= 0.0
    )

    f0_train_mean = float(e01_result["fold0_train_mean"])
    f0_init_mean = float(e01_result["fold0_init_pred_mean"])
    train_mean_5f = float(e01_result["train_mean_5fold"])
    e01_oof_mean = float(e01_result["oof_mean"])
    e00_oof_mean = float(e00_result["oof_mean"])

    def _safe_ratio(num: float, den: float) -> float:
        if den <= 0.0:
            return 1.0 if num == 0.0 else float("inf")
        return float(num / den)

    init_to_train_ratio = _safe_ratio(f0_init_mean, f0_train_mean)
    e01_oof_to_train_ratio = _safe_ratio(e01_oof_mean, train_mean_5f)
    e00_oof_to_train_ratio = _safe_ratio(e00_oof_mean, train_mean_5f)

    scale_ok = bool(
        (0.25 <= init_to_train_ratio <= 4.0)
        and (0.25 <= e01_oof_to_train_ratio <= 4.0)
        and (0.25 <= e00_oof_to_train_ratio <= 4.0)
    )
    check1_passed = bool(wrmsse_finite_ok and non_negative_ok and scale_ok)
    check1 = {
        "name": "Check #1 — Initial Loss & Metric Sanity",
        "passed": check1_passed,
        "wrmsse_finite_ok": wrmsse_finite_ok,
        "non_negative_ok": non_negative_ok,
        "scale_order_of_magnitude_ok": scale_ok,
        "e00_min_pred": float(e00_result["min_pred"]),
        "e01_min_pred": float(e01_result["min_pred"]),
        "fold0_train_mean": f0_train_mean,
        "fold0_init_pred_mean": f0_init_mean,
        "init_to_train_ratio": init_to_train_ratio,
        "train_mean_5fold": train_mean_5f,
        "e00_oof_mean": e00_oof_mean,
        "e01_oof_mean": e01_oof_mean,
        "e00_oof_to_train_ratio": e00_oof_to_train_ratio,
        "e01_oof_to_train_ratio": e01_oof_to_train_ratio,
        "e00_val_wrmsse_mean": float(e00_result["val_wrmsse_mean"]),
        "e01_val_wrmsse_mean": float(e01_result["val_wrmsse_mean"]),
    }

    # ------------------------------------------------------------------
    # Sanity Check #2: Input-Independent (Zero-Input) Baseline
    # ------------------------------------------------------------------
    t_c2 = time.perf_counter()
    n_series = int(sales_mat.shape[0])
    zero_fold_wrmsse: list[float] = []
    zero_pred_means: list[float] = []
    # Với X toàn 0, mọi phép chia đều vô ích nên chỉ cần số vòng nhỏ + early stopping.
    zero_rounds = min(n_estimators, max(early_stopping_rounds + 5, 60))

    for split in fold_splits:
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        X_tr_zero = feature_builder.build_matrix(tr_idx, zero_features=True)
        y_tr = sales_mat[:, tr_idx].T.reshape(-1)
        # Toàn bộ cột X đều là hằng 0 nên bỏ qua `categorical_feature` để LightGBM nhận
        # diện cột hằng tức thì trên 55M dòng (tương đương toán học tuyệt đối, sai số 0.0).
        dtrain_z = lgb.Dataset(
            X_tr_zero,
            label=y_tr,
            params=base_params,
            feature_name=list(E01_FEATURE_NAMES),
            free_raw_data=True,
        ).construct()
        del X_tr_zero, y_tr
        gc.collect()

        X_va_zero = feature_builder.build_matrix(va_idx, zero_features=True)
        y_va = sales_mat[:, va_idx].T.reshape(-1)
        dval_z = lgb.Dataset(
            X_va_zero,
            label=y_va,
            reference=dtrain_z,
            params=base_params,
            feature_name=list(E01_FEATURE_NAMES),
            free_raw_data=False,
        ).construct()

        bst_z = lgb.train(
            params=base_params,
            train_set=dtrain_z,
            num_boost_round=zero_rounds,
            valid_sets=[dval_z],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        best_z = int(bst_z.best_iteration) if bst_z.best_iteration > 0 else zero_rounds
        pred_z = np.clip(bst_z.predict(X_va_zero, num_iteration=best_z), 0.0, None)
        zero_pred_means.append(float(np.mean(pred_z)))
        pred_z_2d = pred_z.reshape(n_va, n_series).T

        z_eval = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_z_2d,
            weight_window_days=weight_window_days,
        )
        zero_fold_wrmsse.append(float(z_eval["wrmsse"]))
        del dtrain_z, dval_z, X_va_zero, y_va, bst_z
        gc.collect()

    zero_mean = float(np.mean(zero_fold_wrmsse))
    zero_std = float(np.std(zero_fold_wrmsse))
    e01_mean = float(e01_result["val_wrmsse_mean"])
    improvement_abs = float(zero_mean - e01_mean)
    improvement_pct = float((improvement_abs / zero_mean) * 100.0) if zero_mean > 0.0 else 0.0
    folds_won = int(sum(e1 < z for e1, z in zip(e01_result["fold_wrmsse"], zero_fold_wrmsse)))
    check2_passed = bool(
        np.isfinite(zero_mean)
        and (e01_mean < zero_mean)
        and (folds_won == len(fold_splits))
    )
    check2 = {
        "name": "Check #2 — Input-Independent (Zero-Input) Baseline",
        "passed": check2_passed,
        "e01_val_wrmsse_mean": e01_mean,
        "zero_input_val_wrmsse_mean": zero_mean,
        "zero_input_val_wrmsse_std": zero_std,
        "zero_input_fold_wrmsse": zero_fold_wrmsse,
        "e01_fold_wrmsse": [float(v) for v in e01_result["fold_wrmsse"]],
        "wrmsse_improvement_abs": improvement_abs,
        "wrmsse_improvement_pct": improvement_pct,
        "folds_won": folds_won,
        "n_folds": len(fold_splits),
        "zero_input_pred_mean": float(np.mean(zero_pred_means)),
        "runtime_sec": float(time.perf_counter() - t_c2),
    }

    # ------------------------------------------------------------------
    # Sanity Check #3: Single-Subset Overfit Check
    # ------------------------------------------------------------------
    t_c3 = time.perf_counter()
    stores_available = sorted(sales_val_df["store_id"].astype(str).unique().tolist())
    target_store = "CA_1" if "CA_1" in stores_available else stores_available[0]
    store_mask = sales_val_df["store_id"].astype(str).to_numpy() == target_store
    store_indices = np.flatnonzero(store_mask)

    f0_train_idx = fold_splits[0]["train_idx"]
    n_overfit_days = min(90, len(f0_train_idx))
    overfit_day_idx = f0_train_idx[-n_overfit_days:]

    # Chọn tối đa 100 SKU có biến thiên doanh số dương trong lát cắt (sắp theo id xác định).
    store_sales_slice = sales_mat[np.ix_(store_indices, overfit_day_idx)].astype(np.float64)
    has_variation = np.mean(np.diff(store_sales_slice, axis=1) ** 2, axis=1) > 0.0
    active_store_indices = store_indices[has_variation] if has_variation.any() else store_indices
    if "id" in sales_val_df.columns:
        id_order = np.argsort(
            sales_val_df["id"].astype(str).to_numpy()[active_store_indices],
            kind="mergesort",
        )
        active_store_indices = active_store_indices[id_order]
    sel_series_idx = active_store_indices[: min(100, len(active_store_indices))]

    feature_builder.fit_fold_vocab(overfit_day_idx)
    X_sub = feature_builder.build_matrix(overfit_day_idx, series_indices=sel_series_idx)
    y_sub_2d = sales_mat[np.ix_(sel_series_idx, overfit_day_idx)].astype(np.float64)
    y_sub = y_sub_2d.T.reshape(-1)

    # Tắt regularization đúng yêu cầu Check #3 để kiểm chứng khả năng ghi nhớ lát cắt nhỏ.
    overfit_params: dict[str, Any] = {
        "objective": str(base_params["objective"]),
        "tweedie_variance_power": float(base_params["tweedie_variance_power"]),
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-6,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": int(base_params["n_jobs"]),
        "verbose": -1,
    }
    overfit_rounds = int(cfg.get("sanity_checks", {}).get("overfit_rounds", 800))

    d_overfit = lgb.Dataset(
        X_sub,
        label=y_sub,
        params=overfit_params,
        feature_name=list(E01_FEATURE_NAMES),
        categorical_feature=list(E01_CATEGORICAL_INDICES),
        free_raw_data=False,
    ).construct()
    bst_overfit = lgb.train(
        params=overfit_params,
        train_set=d_overfit,
        num_boost_round=overfit_rounds,
    )
    pred_sub = np.clip(bst_overfit.predict(X_sub), 0.0, None)
    pred_sub_2d = pred_sub.reshape(n_overfit_days, len(sel_series_idx)).T

    const_mean_pred_2d = np.full_like(y_sub_2d, float(np.mean(y_sub_2d)))
    initial_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], const_mean_pred_2d[i])
        for i in range(len(sel_series_idx))
    ]
    final_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], pred_sub_2d[i])
        for i in range(len(sel_series_idx))
    ]
    initial_train_rmsse = float(np.mean(initial_rmsse_list))
    final_train_rmsse = float(np.mean(final_rmsse_list))
    initial_train_rmse = float(np.sqrt(np.mean((y_sub - float(np.mean(y_sub))) ** 2)))
    final_train_rmse = float(np.sqrt(np.mean((y_sub - pred_sub) ** 2)))
    rmsse_reduction_pct = (
        float(((initial_train_rmsse - final_train_rmsse) / initial_train_rmsse) * 100.0)
        if initial_train_rmsse > 0.0
        else 0.0
    )

    check3_passed = bool(
        np.isfinite(final_train_rmsse)
        and (final_train_rmsse < 0.20)
        and (initial_train_rmsse == 0.0 or final_train_rmsse < 0.25 * initial_train_rmsse)
    )
    check3 = {
        "name": "Check #3 — Single-Subset Overfit Check",
        "passed": check3_passed,
        "subset_store_id": target_store,
        "n_subset_skus": int(len(sel_series_idx)),
        "n_subset_days": int(n_overfit_days),
        "n_subset_rows": int(len(y_sub)),
        "overfit_rounds": overfit_rounds,
        "overfit_hyperparams": {
            "min_child_samples": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "num_leaves": 127,
            "learning_rate": 0.1,
        },
        "initial_train_rmsse_mean": initial_train_rmsse,
        "final_train_rmsse_mean": final_train_rmsse,
        "rmsse_reduction_pct": rmsse_reduction_pct,
        "initial_train_rmse": initial_train_rmse,
        "final_train_rmse": final_train_rmse,
        "runtime_sec": float(time.perf_counter() - t_c3),
    }

    report: dict[str, Any] = {
        "stage": "Stage 3 (T04 — Quality Gate 3)",
        "all_passed": bool(check1_passed and check2_passed and check3_passed),
        "checks": {
            "check_1_initial_loss_and_metric": check1,
            "check_2_zero_input_baseline": check2,
            "check_3_single_subset_overfit": check3,
        },
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "configured_max_ram_mb": float(
            cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 12288.0)
        ),
        "reproducibility": get_reproducibility_metadata(seed),
    }

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = paths.reports_dir / "stage3_sanity_checks.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    report["report_path"] = str(report_path)
    return report


def run_training(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> dict[str, Any]:
    """Điểm vào điều phối huấn luyện Giai đoạn 3 (`T04`: `E00`, `E01` & 3 Sanity Checks).

    Nạp dữ liệu hợp lệ qua `load_stage2_raw_tables(..., valid_end_day <= 1913)`, khóa cứng
    `data/processed/folds.csv` (không ghi đè, không đọc `sales_train_evaluation.csv`), chạy
    Baseline Tầng 1 (`E00`), Baseline Tầng 2 (`E01`), 3 Sanity Checks và kiểm tra 4 chỉ số
    Satisficing theo ngưỡng cấu hình (hỗ trợ profile Colab `12288 MB` và local `24576 MB`).

    Tham số:
        config: Từ điển cấu hình ghi đè tùy chọn (được gộp sâu lên `base`+`cv`+`baseline`).
        paths: Bộ đường dẫn dự án `M5Paths` tùy chọn.

    Trả về:
        Từ điển tổng hợp kết quả `e00`, `e01`, `sanity_checks`, `satisficing_e00`,
        `satisficing_e01`, `runtime_profile` và `thresholds`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage3_config(config, resolved_paths)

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
            f"Locked folds file not found at {folds_path}. "
            "Run `python -m m5_forecasting --stage data` first to prepare folds.csv."
        )
    embargo_days = int(cfg.get("cv", {}).get("embargo_days", 0))
    folds_df = validate_locked_folds_frame(
        pd.read_csv(folds_path),
        valid_end_day=valid_end_day,
        embargo_days=embargo_days,
    )

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
    day_to_col_idx = {int(d): idx for idx, d in enumerate(d_nums)}
    fold_splits = _extract_fold_splits(folds_df, day_to_col_idx)

    # Trích ma trận 2D `float32` gọn nhẹ để tránh mở rộng 58,3 triệu dòng khi không cần thiết.
    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df)
    feature_builder = E01FeatureBuilder(sales_val_df, calendar_df, price_mat, day_cols)

    e00_result = run_e00_seasonal_naive(
        sales_mat=sales_mat,
        price_mat=price_mat,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        log_to_csv=True,
    )

    e01_result = run_e01_lightgbm_baseline(
        sales_mat=sales_mat,
        price_mat=price_mat,
        feature_builder=feature_builder,
        evaluator=evaluator,
        fold_splits=fold_splits,
        cfg=cfg,
        paths=resolved_paths,
        e00_val_wrmsse_mean=float(e00_result["val_wrmsse_mean"]),
        log_to_csv=True,
    )

    sanity_report = run_stage3_sanity_checks(
        sales_val_df=sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        feature_builder=feature_builder,
        evaluator=evaluator,
        fold_splits=fold_splits,
        e00_result=e00_result,
        e01_result=e01_result,
        cfg=cfg,
        paths=resolved_paths,
    )

    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    sat_e00 = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(e00_result["train_time_sec"]),
            "peak_ram_mb": float(e00_result["peak_ram_mb"]),
            "min_pred": float(e00_result["min_pred"]),
        },
        thresholds=thresholds,
    )
    sat_e01 = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(e01_result["train_time_sec"]),
            "peak_ram_mb": float(e01_result["peak_ram_mb"]),
            "min_pred": float(e01_result["min_pred"]),
        },
        thresholds=thresholds,
    )

    return {
        "e00": e00_result,
        "e01": e01_result,
        "sanity_checks": sanity_report,
        "satisficing_e00": sat_e00,
        "satisficing_e01": sat_e01,
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "thresholds": thresholds,
    }


if __name__ == "__main__":
    run_training()

"""Các bộ biến đổi đặc trưng scikit-learn không rò rỉ dùng chung cho huấn luyện và serving.

Nằm giữa nút `data` và `train`/`evaluate` trong DAG `data -> train -> evaluate` (GĐ 2–4).
Do TV1 (Data Engineering, EDA & Anti-Leakage Lead) phụ trách theo kế hoạch nhóm.
Thực thi chống rò rỉ `L1.2` (LOO trong fold), `L2` (không dùng `sales` tạo `is_released`),
`L3.1` (`lag >= 28` cho dự báo trực tiếp 28 ngày) và `L3.2` (`groupby("id")` trước `shift`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import M5_FORECAST_HORIZON


class CausalLagRollingTransformer(BaseEstimator, TransformerMixin):
    """Tính đặc trưng `lag` và thống kê cuộn nhân quả dịch chặt tối thiểu `min_lag`.

    Chống rò rỉ tương lai `L3.1` cho dự báo trực tiếp 28 ngày bằng cách từ chối mọi
    `lag < min_lag` và dịch mục tiêu trước khi tính trung bình/độ lệch chuẩn cuộn.
    Đồng thời nhóm theo `group_cols` (`L3.2`) để tránh lan truyền chéo giữa các chuỗi SKU.
    """

    def __init__(
        self,
        lags: tuple[int, ...] = (28, 35, 42, 56),
        rolling_windows: tuple[int, ...] = (7, 28),
        min_lag: int = M5_FORECAST_HORIZON,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo cấu hình `lag`, cửa sổ cuộn và ràng buộc nhân quả `min_lag`."""
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.min_lag = min_lag
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _validate_params(self) -> None:
        """Kiểm tra tính hợp lệ của `min_lag`, danh sách `lags` và `rolling_windows`.

        Ngoại lệ:
            ValueError: Nếu `min_lag < 1`, `lags` rỗng, có `lag < min_lag` (vi phạm `L3.1`),
                hoặc có cửa sổ cuộn `< 1`.
        """
        if self.min_lag < 1:
            raise ValueError(f"min_lag must be >= 1, got {self.min_lag}")
        if not self.lags:
            raise ValueError("lags must not be empty")
        if min(self.lags) < self.min_lag:
            raise ValueError(
                f"Causal violation: min(lags)={min(self.lags)} < min_lag={self.min_lag}"
            )
        if any(w < 1 for w in self.rolling_windows):
            raise ValueError("All rolling_windows must be >= 1")

    def fit(self, X: pd.DataFrame, y: Any = None) -> CausalLagRollingTransformer:
        """Kiểm tra ràng buộc `lag` nhân quả và các cột đầu vào bắt buộc.

        Tham số:
            X: Bảng dữ liệu huấn luyện cần kiểm tra schema.
            y: Tham số tương thích chuẩn scikit-learn (không sử dụng).

        Trả về:
            Chính đối tượng đã đánh dấu `is_fitted_ = True`.

        Ngoại lệ:
            ValueError: Nếu vi phạm tham số nhân quả hoặc thiếu cột bắt buộc.
        """
        _ = y
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Bổ sung cột `lag` và `roll_mean`/`roll_std` nhân quả, giữ nguyên thứ tự dòng gốc.

        Tham số:
            X: Bảng dữ liệu đầu vào chứa `group_cols`, `time_col` và `target_col`.

        Trả về:
            Bản sao `DataFrame` đã thêm đặc trưng `lag_*`, `roll_mean_*`, `roll_std_*`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
            ValueError: Nếu tham số không hợp lệ hoặc thiếu cột bắt buộc.
        """
        check_is_fitted(self)
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

        out = X.copy()
        # Lưu vị trí gốc và sắp xếp ổn định bằng mergesort để bảo đảm xác định và khớp nhãn y.
        out["__orig_pos__"] = np.arange(len(out), dtype=np.int64)
        sort_cols = [*self.group_cols, self.time_col]
        sorted_df = out.sort_values(sort_cols, kind="mergesort")

        # Bắt buộc groupby theo định danh chuỗi trước khi shift để chống rò rỉ chéo (L3.2).
        group_keys = [sorted_df[col] for col in self.group_cols]
        grouped_target = sorted_df[self.target_col].groupby(group_keys, sort=False)

        for lag in self.lags:
            sorted_df[f"lag_{lag}"] = grouped_target.shift(lag)

        # Dịch trước min_lag rồi mới rolling để thống kê chỉ nhìn từ t - min_lag về trước (L3.1).
        base_shifted = grouped_target.shift(self.min_lag)
        shifted_grouped = base_shifted.groupby(group_keys, sort=False)
        for window in self.rolling_windows:
            rolled = shifted_grouped.rolling(window=window, min_periods=1)
            sorted_df[f"roll_mean_{window}"] = rolled.mean().reset_index(
                level=list(range(len(self.group_cols))), drop=True
            )
            # Dùng ddof=0 và fillna(0.0) vì cửa sổ 1 phần tử có std không xác định.
            sorted_df[f"roll_std_{window}"] = (
                rolled.std(ddof=0)
                .reset_index(level=list(range(len(self.group_cols))), drop=True)
                .fillna(0.0)
            )

        # Khôi phục đúng thứ tự dòng và index gốc để không lệch hàng ở bước sau của Pipeline.
        restored = sorted_df.sort_values("__orig_pos__", kind="mergesort").drop(
            columns=["__orig_pos__"]
        )
        restored.index = X.index
        return restored


class InFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Bộ mã hóa mục tiêu có làm mượt không rò rỉ với Leave-One-Out (LOO) khi `fit_transform`.

    Chỉ fit thống kê nhóm trên phần huấn luyện của từng `fold`. Ở `fit_transform`, áp dụng
    LOO để dòng train không tự rò rỉ nhãn của chính nó (`L1.2`). Ở `transform`, ánh xạ an toàn
    ngay cả khi không có cột `target_col` (tập Val/Test/Serving).
    """

    def __init__(
        self,
        group_cols: tuple[str, ...] = ("item_id", "store_id"),
        target_col: str = "sales",
        smoothing: float = 10.0,
        output_col: str = "te_sales",
    ) -> None:
        """Khởi tạo cột nhóm, cột mục tiêu, hệ số làm mượt và tên cột đầu ra."""
        self.group_cols = group_cols
        self.target_col = target_col
        self.smoothing = smoothing
        self.output_col = output_col

    def _resolve_target(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None,
    ) -> np.ndarray:
        """Trích xuất mảng mục tiêu `float64` từ `y` hoặc từ cột `target_col` của `X`.

        Tham số:
            X: Bảng đặc trưng đầu vào.
            y: Nhãn mục tiêu tùy chọn; ưu tiên dùng `y` nếu được truyền vào.

        Trả về:
            Mảng NumPy 1D kiểu `float64` có cùng độ dài với `X`.

        Ngoại lệ:
            ValueError: Nếu lệch độ dài `y`/`X` hoặc không tìm thấy cột mục tiêu.
        """
        if y is not None:
            arr = np.asarray(y, dtype=np.float64)
            if len(arr) != len(X):
                raise ValueError(f"y length ({len(arr)}) != X length ({len(X)})")
            return arr
        if self.target_col in X.columns:
            return X[self.target_col].to_numpy(dtype=np.float64)
        raise ValueError(
            f"Target must be supplied via `y` or column `{self.target_col}` in X"
        )

    def _group_key_series(self, X: pd.DataFrame) -> pd.Series:
        """Tạo `Series` khóa nhóm dạng chuỗi đơn hoặc tuple chuỗi từ `group_cols`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nhóm bắt buộc nào trong `X`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].astype(str)
        return pd.Series(
            list(zip(*(X[col].astype(str) for col in self.group_cols))),
            index=X.index,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> InFoldTargetEncoder:
        """Fit trung bình toàn cục và thống kê nhóm làm mượt chỉ trên dữ liệu huấn luyện.

        Tham số:
            X: Bảng đặc trưng của fold huấn luyện.
            y: Nhãn doanh số của fold huấn luyện (tùy chọn nếu đã có `target_col` trong `X`).

        Trả về:
            Chính đối tượng đã học `global_mean_` và `encoding_map_`.

        Ngoại lệ:
            ValueError: Nếu `smoothing < 0` hoặc `X` rỗng.
        """
        if self.smoothing < 0:
            raise ValueError(f"smoothing must be >= 0, got {self.smoothing}")
        if len(X) == 0:
            raise ValueError("Cannot fit InFoldTargetEncoder on an empty DataFrame")

        target = self._resolve_target(X, y)
        keys = self._group_key_series(X)

        self.global_mean_: float = float(np.mean(target))
        stats_df = pd.DataFrame({"__key__": keys.to_numpy(), "__y__": target})
        grouped = stats_df.groupby("__key__", sort=False)["__y__"].agg(["sum", "count"])

        self.group_sums_: dict[Any, float] = grouped["sum"].to_dict()
        self.group_counts_: dict[Any, int] = grouped["count"].astype(int).to_dict()
        # Làm mượt m-estimate kéo các nhóm ít mẫu về trung bình toàn cục để giảm phương sai.
        denom = grouped["count"] + self.smoothing
        encoded = np.where(
            denom > 0,
            (grouped["sum"] + self.smoothing * self.global_mean_) / denom,
            self.global_mean_,
        )
        self.encoding_map_: dict[Any, float] = dict(zip(grouped.index, encoded))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mã hóa nhóm bằng thống kê train đã fit; nhóm mới nhận giá trị `global_mean_`.

        Tham số:
            X: Bảng dữ liệu cần mã hóa (Val/Test/Serving).

        Trả về:
            Bản sao `DataFrame` đã bổ sung cột `output_col`.

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
        """
        check_is_fitted(self, ["global_mean_", "encoding_map_"])
        keys = self._group_key_series(X)
        out = X.copy()
        # Nhóm chưa xuất hiện ở Train được gán global_mean_ để tránh NaN khi suy luận.
        out[self.output_col] = keys.map(self.encoding_map_).fillna(self.global_mean_).astype(float)
        return out

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Fit thống kê đầy đủ cho Val/Serving nhưng trả về đặc trưng LOO cho tập Train.

        Tham số:
            X: Bảng đặc trưng của fold huấn luyện.
            y: Nhãn doanh số tương ứng (tùy chọn nếu đã có `target_col` trong `X`).

        Trả về:
            Bản sao `DataFrame` có cột `output_col` tính theo công thức Leave-One-Out.
        """
        self.fit(X, y)
        target = self._resolve_target(X, y)
        keys = self._group_key_series(X)

        sums = keys.map(self.group_sums_).to_numpy(dtype=np.float64)
        counts = keys.map(self.group_counts_).to_numpy(dtype=np.float64)

        # Trừ chính y_i (Leave-One-Out) để chống rò rỉ tự mục tiêu trên tập train (L1.2).
        loo_counts = counts - 1.0
        loo_sums = sums - target
        denom = loo_counts + self.smoothing

        # Nhóm chỉ có 1 mẫu sau khi trừ chính nó không còn dữ liệu nền nên quay về
        # global_mean_ (đồng thời tránh chia 0 / RuntimeWarning khi smoothing == 0).
        invalid_mask = (counts <= 1.0) | (denom <= 0.0)
        safe_denom = np.where(invalid_mask, 1.0, denom)
        loo_values = np.where(
            invalid_mask,
            self.global_mean_,
            (loo_sums + self.smoothing * self.global_mean_) / safe_denom,
        )

        out = X.copy()
        out[self.output_col] = loo_values.astype(float)
        return out


class PriceCalendarTransformer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng lịch chu kỳ xác định và động lượng giá nhân quả (không chạm `sales`).

    Hoàn toàn phi trạng thái (stateless) nên dùng an toàn giữa Training và Serving (`L2`).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> PriceCalendarTransformer:
        """Đánh dấu transformer sẵn sàng mà không học tham số từ dữ liệu."""
        _ = X, y
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Tính mã hóa chu kỳ cho `wday`/`month` và động lượng giá không dùng `sales`.

        Tham số:
            X: Bảng dữ liệu có thể chứa các cột `wday`, `month`, `sell_price`.

        Trả về:
            Bản sao `DataFrame` đã thêm các cột `*_sin`, `*_cos`, `price_rel_to_hist`,
            `price_momentum` (giữ nguyên thứ tự dòng gốc).

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
        """
        check_is_fitted(self)
        out = X.copy()

        # Mã hóa sin/cos giữ tính liên tục vòng tròn (Chủ nhật sát thứ Hai, tháng 12 sát tháng 1).
        if "wday" in out.columns:
            angle = 2.0 * np.pi * (out["wday"].to_numpy(dtype=np.float64) - 1.0) / 7.0
            out["wday_sin"] = np.sin(angle)
            out["wday_cos"] = np.cos(angle)

        if "month" in out.columns:
            angle = 2.0 * np.pi * (out["month"].to_numpy(dtype=np.float64) - 1.0) / 12.0
            out["month_sin"] = np.sin(angle)
            out["month_cos"] = np.cos(angle)

        if "sell_price" in out.columns:
            out["__orig_pos__"] = np.arange(len(out), dtype=np.int64)
            group_cols: list[str] = []
            if "store_id" in out.columns and "item_id" in out.columns:
                group_cols = ["store_id", "item_id"]
            elif "id" in out.columns:
                group_cols = ["id"]

            time_cols = [c for c in ("d_num", "wm_yr_wk") if c in out.columns]
            sort_cols = [*group_cols, *time_cols]
            # Dùng mergesort + expanding/shift(1) để động lượng giá nhân quả và xác định.
            sorted_df = out.sort_values(sort_cols, kind="mergesort") if sort_cols else out.copy()

            prices = sorted_df["sell_price"].astype(np.float64)
            if group_cols:
                group_keys = [sorted_df[c] for c in group_cols]
                grouped = prices.groupby(group_keys, sort=False)
                hist_mean = grouped.expanding(min_periods=1).mean().reset_index(
                    level=list(range(len(group_cols))), drop=True
                )
                prev_price = grouped.shift(1)
            else:
                hist_mean = prices.expanding(min_periods=1).mean()
                prev_price = prices.shift(1)

            # Thay giá 0 bằng NaN rồi fillna(0.0) để tránh chia cho 0 hoặc lỗi dòng đầu tiên.
            sorted_df["price_rel_to_hist"] = (
                prices / hist_mean.replace(0.0, np.nan) - 1.0
            ).fillna(0.0)
            sorted_df["price_momentum"] = (
                (prices - prev_price) / prev_price.replace(0.0, np.nan)
            ).fillna(0.0)

            out = sorted_df.sort_values("__orig_pos__", kind="mergesort").drop(
                columns=["__orig_pos__"]
            )
            out.index = X.index

        return out


class StructuralZeroTransformer(BaseEstimator, TransformerMixin):
    """Tạo cờ mở bán nhân quả `is_released` và cột chẩn đoán tùy chọn `is_structural_zero`.

    Học tuần mở bán đầu tiên `first_wm_yr_wk` của từng cặp `(store_id, item_id)` từ
    `release_df` hoặc các dòng train có `sell_price > 0`. Khi `transform()`, cờ
    `is_released` chỉ phụ thuộc `wm_yr_wk >= first_wm_yr_wk` (cặp mới gán `0`), hoàn toàn
    không chạm vào `sales` nên an toàn trước rò rỉ `L2`.
    """

    def __init__(
        self,
        release_df: pd.DataFrame | None = None,
        include_diagnostic_col: bool = False,
        store_col: str = "store_id",
        item_col: str = "item_id",
        week_col: str = "wm_yr_wk",
        price_col: str = "sell_price",
        sales_col: str = "sales",
    ) -> None:
        """Khởi tạo nguồn bảng tuần mở bán, chế độ cột chẩn đoán và tên các cột."""
        self.release_df = release_df
        self.include_diagnostic_col = include_diagnostic_col
        self.store_col = store_col
        self.item_col = item_col
        self.week_col = week_col
        self.price_col = price_col
        self.sales_col = sales_col

    def _validate_input_columns(self, X: pd.DataFrame) -> None:
        """Kiểm tra `X` có đủ cột cửa hàng, sản phẩm và tuần bắt buộc hay không.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `store_col`, `item_col`, `week_col`.
        """
        required = (self.store_col, self.item_col, self.week_col)
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
        release_df: pd.DataFrame | None = None,
    ) -> StructuralZeroTransformer:
        """Học `first_wm_yr_wk` cho từng cặp `(store_id, item_id)` mà không đọc `sales`.

        Tham số:
            X: Bảng dữ liệu huấn luyện (dùng khi không truyền `release_df`).
            y: Tham số tương thích chuẩn scikit-learn (không sử dụng).
            release_df: Bảng tuần mở bán tham chiếu tùy chọn (ưu tiên hơn `self.release_df`).

        Trả về:
            Chính đối tượng đã lưu ánh xạ `release_week_map_`.

        Ngoại lệ:
            ValueError: Nếu thiếu cột bắt buộc hoặc không có cả `release_df` lẫn `sell_price`.
        """
        _ = y
        self._validate_input_columns(X)

        # Ưu tiên release_df (học từ Train/sell_prices); dự phòng dùng sell_price > 0 (chống L2).
        source_df = release_df if release_df is not None else self.release_df
        if source_df is not None:
            for col in (self.store_col, self.item_col):
                if col not in source_df.columns:
                    raise ValueError(f"release_df missing required column: {col!r}")
            wk_col = "first_wm_yr_wk" if "first_wm_yr_wk" in source_df.columns else self.week_col
            if wk_col not in source_df.columns:
                raise ValueError(
                    f"release_df must contain 'first_wm_yr_wk' or {self.week_col!r}"
                )
            valid_rel = source_df[[self.store_col, self.item_col, wk_col]].dropna(subset=[wk_col])
            grouped = valid_rel.groupby(
                [valid_rel[self.store_col].astype(str), valid_rel[self.item_col].astype(str)],
                sort=False,
            )[wk_col].min()
        elif self.price_col in X.columns:
            priced_mask = X[self.price_col].notna() & (
                X[self.price_col].astype(np.float64) > 0.0
            )
            valid_rows = X.loc[priced_mask, [self.store_col, self.item_col, self.week_col]]
            grouped = valid_rows.groupby(
                [valid_rows[self.store_col].astype(str), valid_rows[self.item_col].astype(str)],
                sort=False,
            )[self.week_col].min()
        else:
            raise ValueError(
                "StructuralZeroTransformer.fit requires either `release_df` or a positive "
                f"`{self.price_col}` column in X"
            )

        self.release_week_map_: dict[tuple[str, str], int] = {
            (str(k[0]), str(k[1])): int(v) for k, v in grouped.items()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Gắn cờ `is_released` nhân quả (và `is_structural_zero` nếu bật chẩn đoán).

        Tham số:
            X: Bảng dữ liệu cần gán cờ mở bán.

        Trả về:
            Bản sao `DataFrame` có cột `is_released` (và `is_structural_zero` khi được bật).

        Ngoại lệ:
            NotFittedError: Nếu transformer chưa được gọi `fit`.
            ValueError: Nếu thiếu cột cửa hàng, sản phẩm hoặc tuần.
        """
        check_is_fitted(self, ["release_week_map_"])
        self._validate_input_columns(X)

        out = X.copy()
        keys = zip(out[self.store_col].astype(str), out[self.item_col].astype(str))
        # Cặp (store, item) chưa từng xuất hiện mang mã -1 nên is_released = 0 (an toàn OOD).
        first_weeks = np.array(
            [self.release_week_map_.get(key, -1) for key in keys],
            dtype=np.int64,
        )
        obs_weeks = out[self.week_col].to_numpy(dtype=np.int64)
        is_released = ((first_weeks >= 0) & (obs_weeks >= first_weeks)).astype(np.int8)
        out["is_released"] = is_released

        # Chỉ tạo is_structural_zero để phân tích/lọc train; tuyệt đối không dùng làm feature.
        if self.include_diagnostic_col and self.sales_col in out.columns:
            sales_vals = out[self.sales_col].to_numpy(dtype=np.float64)
            out["is_structural_zero"] = ((is_released == 0) & (sales_vals == 0.0)).astype(np.int8)

        return out


def build_feature_pipeline(config: dict[str, Any] | None = None) -> Pipeline:
    """Xây dựng scikit-learn `Pipeline` đặc trưng dùng chung cho huấn luyện và serving.

    Giúp ngăn chặn Training-Serving Skew bằng cách tái sử dụng cùng thứ tự biến đổi.

    Tham số:
        config: Từ điển cấu hình YAML (đọc mục `features` và `data`). Nếu `None` dùng mặc định.

    Trả về:
        Đối tượng `sklearn.pipeline.Pipeline` gồm các bước lịch/giá, lag nhân quả,
        target encoding trong fold và (tùy chọn) cờ số 0 cấu trúc.
    """
    feat_cfg = (config or {}).get("features", {})
    te_cfg = feat_cfg.get("target_encoding", {})

    lags = tuple(feat_cfg.get("lags", (28, 35, 42, 56)))
    rolling_windows = tuple(feat_cfg.get("rolling_windows", (7, 28)))
    min_lag = int(feat_cfg.get("min_lag", M5_FORECAST_HORIZON))
    group_cols = tuple((config or {}).get("data", {}).get("group_cols", ("id",)))
    time_col = str((config or {}).get("data", {}).get("time_col", "d_num"))
    target_col = str((config or {}).get("data", {}).get("target_col", "sales"))

    te_groups = tuple(te_cfg.get("group_cols", ("item_id", "store_id")))
    te_smoothing = float(te_cfg.get("smoothing", 10.0))
    te_output = str(te_cfg.get("output_col", "te_sales"))

    # Thứ tự bước: lịch/giá phi trạng thái -> lag/rolling nhân quả -> TE LOO trong fold.
    steps: list[tuple[str, Any]] = [
        ("price_calendar", PriceCalendarTransformer()),
        (
            "causal_lag_rolling",
            CausalLagRollingTransformer(
                lags=lags,
                rolling_windows=rolling_windows,
                min_lag=min_lag,
                group_cols=group_cols,
                time_col=time_col,
                target_col=target_col,
            ),
        ),
        (
            "in_fold_target_encoder",
            InFoldTargetEncoder(
                group_cols=te_groups,
                target_col=target_col,
                smoothing=te_smoothing,
                output_col=te_output,
            ),
        ),
    ]
    # Chỉ bật cờ `is_released` qua config để phục vụ thử nghiệm đối chứng E02.
    if bool(feat_cfg.get("include_structural_zero_flag", False)):
        steps.append(("structural_zero", StructuralZeroTransformer()))

    return Pipeline(steps=steps)

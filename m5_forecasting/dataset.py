"""Kiểm tra bố cục dữ liệu thô, nén kiểu nhớ, chia CV thời gian, EDA và hợp đồng Pandera.

Thuộc nhánh `data` trong DAG `data -> train -> evaluate` (Giai đoạn 2–3, hạng mục `T02`–`T03`),
do TV1 (Data Engineering, EDA & Anti-Leakage Lead) phụ trách.
Quy tắc chống rò rỉ chính: niêm phong `d_1914..d_1941` (`L1.1`), chia CV nhân quả có
`embargo_days` (`L3.1`), và chỉ kiểm toán mùa vụ bằng metadata `calendar.csv` (`L3.3`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _load_layered_config,
    load_config,
)
from m5_forecasting.evaluate import aggregate_hierarchy_levels

RAW_DATA_FILES: tuple[str, ...] = (
    "calendar.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sell_prices.csv",
    "sample_submission.csv",
)

# Mốc ngày tối đa hợp lệ cho Giai đoạn 2; niêm phong d_1914..d_1941 chống rò rỉ L1.1
STAGE2_MAX_VALID_DAY: int = 1913
ID_COLUMNS: tuple[str, ...] = (
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)
SBC_CLASSES: tuple[str, ...] = ("Smooth", "Erratic", "Intermittent", "Lumpy")
# Ngưỡng phân loại Syntetos-Boylan (SBC): ADI=1.32, CV²=0.49
SBC_ADI_THRESHOLD: float = 1.32
SBC_CV2_THRESHOLD: float = 0.49
_DAY_COL_PATTERN = re.compile(r"^d_(\d+)$")


def validate_raw_data_layout(raw_dir: Path) -> dict[str, Path]:
    """Kiểm tra sự tồn tại của 5 tệp CSV thô M5 mà không đọc nội dung tệp.

    Tham số:
        raw_dir: Thư mục dự kiến chứa 5 tệp CSV thô của M5.

    Trả về:
        Từ điển ánh xạ tên tệp chuẩn sang đường dẫn `Path` đã phân giải.

    Ngoại lệ:
        FileNotFoundError: Nếu `raw_dir` không tồn tại hoặc thiếu bất kỳ tệp nào trong
            `RAW_DATA_FILES`.
    """
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_path}")

    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for filename in RAW_DATA_FILES:
        candidate = raw_path / filename
        if not candidate.is_file():
            missing.append(filename)
        else:
            resolved[filename] = candidate

    if missing:
        raise FileNotFoundError(
            f"Missing required M5 raw file(s) in {raw_path}: {', '.join(missing)}"
        )
    return resolved


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Trả về bản sao của `df` với các cột số được nén an toàn sang kiểu nhỏ hơn.

    Chuyển `float64 -> float32` và các kiểu số nguyên có dấu rộng sang `int8`/`int16`/`int32`
    khi giá trị min/max nằm gọn trong miền biểu diễn để giảm RAM (`Peak RAM < 12 GB`).

    Tham số:
        df: `DataFrame` đầu vào cần tối ưu bộ nhớ.

    Trả về:
        Bản sao `DataFrame` đã được hạ cấp kiểu dữ liệu số không gây tràn số.
    """
    out = df.copy()
    if out.empty:
        return out

    f32_info = np.finfo(np.float32)
    int_targets = (np.int8, np.int16, np.int32)

    for col in out.columns:
        series = out[col]
        dtype = series.dtype

        if dtype == np.float64:
            # Kiểm tra miền giá trị hữu hạn trước khi ép về float32 để tránh tràn số thành ±inf
            values = series.to_numpy()
            finite_mask = np.isfinite(values)
            if not finite_mask.any():
                out[col] = series.astype(np.float32)
            else:
                finite_vals = values[finite_mask]
                if (
                    float(finite_vals.min()) >= float(f32_info.min)
                    and float(finite_vals.max()) <= float(f32_info.max)
                ):
                    out[col] = series.astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            # Bỏ qua cột nguyên có NaN vì int8/int16/int32 chuẩn NumPy không hỗ trợ giá trị thiếu
            if series.isna().any():
                continue
            col_min = int(series.min())
            col_max = int(series.max())
            for target_dtype in int_targets:
                info = np.iinfo(target_dtype)
                if col_min >= info.min and col_max <= info.max:
                    out[col] = series.astype(target_dtype)
                    break
    return out


def build_temporal_folds(
    day_indices: Sequence[int],
    n_splits: int = 5,
    horizon: int = M5_FORECAST_HORIZON,
    embargo_days: int = 0,
    mode: Literal["expanding", "rolling"] = "expanding",
    rolling_window_days: int | None = None,
) -> pd.DataFrame:
    """Tạo các `fold` train/val theo thứ tự thời gian, không rò rỉ cho dự báo M5.

    Dùng Expanding Origin hoặc Rolling Window với khoảng đệm `embargo_days` để đảm bảo
    `max(train_d) + embargo_days < min(val_d)` (chống rò rỉ `L3.1`).

    Tham số:
        day_indices: Dãy chỉ số ngày nguyên (vd `1..1913`); tự loại trùng và sắp tăng dần.
        n_splits: Số lượng `fold` kiểm định liên tiếp, mỗi `fold` dài `horizon` ngày.
        horizon: Độ dài chân trời dự báo (số ngày) của mỗi cửa sổ validation.
        embargo_days: Khoảng đệm tối thiểu giữa ngày train lớn nhất và ngày val nhỏ nhất.
        mode: `"expanding"` dùng toàn bộ lịch sử hợp lệ; `"rolling"` giới hạn theo
            `rolling_window_days`.
        rolling_window_days: Số ngày nguyên dương bắt buộc khi `mode == "rolling"`.

    Trả về:
        `DataFrame` gồm các cột `["fold", "d_num", "split"]` (`split` là `"train"`/`"val"`).

    Ngoại lệ:
        ValueError: Nếu tham số không hợp lệ, `day_indices` rỗng/không phải số nguyên, hoặc
            không đủ ngày cho `n_splits`, `horizon` và `embargo_days`.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if embargo_days < 0:
        raise ValueError(f"embargo_days must be >= 0, got {embargo_days}")
    if mode not in ("expanding", "rolling"):
        raise ValueError(f"mode must be 'expanding' or 'rolling', got {mode!r}")
    if mode == "rolling" and (rolling_window_days is None or rolling_window_days < 1):
        raise ValueError(
            "rolling_window_days must be a positive integer when mode == 'rolling'"
        )

    raw_arr = np.asarray(list(day_indices))
    if raw_arr.size == 0:
        raise ValueError("day_indices must not be empty")
    if not np.issubdtype(raw_arr.dtype, np.integer):
        raise ValueError("day_indices must contain integer day numbers")

    unique_days = np.unique(raw_arr.astype(np.int64))
    if unique_days[0] < 1:
        raise ValueError(f"day_indices must all be >= 1, got min={int(unique_days[0])}")
    if len(unique_days) <= n_splits * horizon + embargo_days:
        raise ValueError(
            "Insufficient unique days "
            f"({len(unique_days)}) for n_splits={n_splits}, horizon={horizon}, "
            f"embargo_days={embargo_days}; requires strictly > "
            f"{n_splits * horizon + embargo_days}."
        )

    # Neo n_splits cửa sổ validation sát cuối chuỗi ngày (không chồng lấn)
    first_val_start = len(unique_days) - n_splits * horizon
    records: list[dict[str, Any]] = []

    for fold in range(n_splits):
        val_start = first_val_start + fold * horizon
        val_end = val_start + horizon
        val_days = unique_days[val_start:val_end]
        min_val_day = int(val_days[0])

        # Chỉ giữ ngày train nghiêm ngặt trước (min_val_day - embargo_days) để chặn rò rỉ L3.1
        train_days = unique_days[unique_days < (min_val_day - embargo_days)]
        if len(train_days) == 0:
            raise ValueError(
                f"Fold {fold} has zero training days under embargo_days={embargo_days}"
            )
        if mode == "rolling" and rolling_window_days is not None:
            train_days = train_days[-rolling_window_days:]

        for d_val in train_days:
            records.append({"fold": fold, "d_num": int(d_val), "split": "train"})
        for d_val in val_days:
            records.append({"fold": fold, "d_num": int(d_val), "split": "val"})

    return pd.DataFrame.from_records(records, columns=["fold", "d_num", "split"])


def get_calendar_schema() -> pa.DataFrameSchema:
    """Trả về schema Pandera `DataFrameSchema` cho bảng `calendar.csv`."""
    return pa.DataFrameSchema(
        {
            "date": pa.Column(nullable=False),
            "wm_yr_wk": pa.Column(
                int,
                checks=[pa.Check.ge(10000)],
                coerce=True,
                nullable=False,
            ),
            "d": pa.Column(
                str,
                checks=[pa.Check.str_matches(r"^d_\d+$")],
                nullable=False,
            ),
            "wday": pa.Column(
                int,
                checks=[pa.Check.in_range(1, 7)],
                coerce=True,
                nullable=False,
            ),
            "month": pa.Column(
                int,
                checks=[pa.Check.in_range(1, 12)],
                coerce=True,
                nullable=False,
            ),
            "year": pa.Column(
                int,
                checks=[pa.Check.ge(2011)],
                coerce=True,
                nullable=False,
            ),
            "snap_CA": pa.Column(
                int,
                checks=[pa.Check.isin([0, 1])],
                coerce=True,
                nullable=False,
            ),
            "snap_TX": pa.Column(
                int,
                checks=[pa.Check.isin([0, 1])],
                coerce=True,
                nullable=False,
            ),
            "snap_WI": pa.Column(
                int,
                checks=[pa.Check.isin([0, 1])],
                coerce=True,
                nullable=False,
            ),
        },
        strict=False,
    )


def get_sales_long_schema() -> pa.DataFrameSchema:
    """Trả về schema Pandera `DataFrameSchema` cho dữ liệu doanh số M5 dạng dài."""
    non_empty_str = [pa.Check.str_length(min_value=1)]
    return pa.DataFrameSchema(
        {
            "id": pa.Column(str, checks=non_empty_str, nullable=False),
            "item_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "dept_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "cat_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "store_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "state_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "d_num": pa.Column(
                int,
                checks=[pa.Check.ge(1)],
                coerce=True,
                nullable=False,
            ),
            "sales": pa.Column(
                float,
                checks=[
                    pa.Check.ge(0.0),
                    pa.Check(lambda s: bool(np.isfinite(s).all()), error="sales must be finite"),
                ],
                coerce=True,
                nullable=False,
            ),
        },
        strict=False,
    )


def get_prices_schema() -> pa.DataFrameSchema:
    """Trả về schema Pandera `DataFrameSchema` cho bảng giá `sell_prices.csv`."""
    non_empty_str = [pa.Check.str_length(min_value=1)]
    return pa.DataFrameSchema(
        {
            "store_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "item_id": pa.Column(str, checks=non_empty_str, nullable=False),
            "wm_yr_wk": pa.Column(
                int,
                checks=[pa.Check.ge(10000)],
                coerce=True,
                nullable=False,
            ),
            "sell_price": pa.Column(
                float,
                checks=[
                    pa.Check.gt(0.0),
                    pa.Check(
                        lambda s: bool(np.isfinite(s).all()),
                        error="sell_price must be finite",
                    ),
                ],
                coerce=True,
                nullable=False,
            ),
        },
        strict=False,
    )


def get_folds_schema() -> pa.DataFrameSchema:
    """Trả về schema Pandera `DataFrameSchema` cho tệp chia `fold` `folds.csv`."""
    return pa.DataFrameSchema(
        {
            "fold": pa.Column(
                int,
                checks=[pa.Check.ge(0)],
                coerce=True,
                nullable=False,
            ),
            "d_num": pa.Column(
                int,
                checks=[pa.Check.ge(1)],
                coerce=True,
                nullable=False,
            ),
            "split": pa.Column(
                str,
                checks=[pa.Check.isin(["train", "val"])],
                nullable=False,
            ),
        },
        strict=False,
    )


def save_folds(folds_df: pd.DataFrame, output_path: Path) -> Path:
    """Kiểm định schema và lưu bảng chia CV thời gian ra tệp CSV.

    Tham số:
        folds_df: `DataFrame` chứa các cột `fold`, `d_num`, `split`.
        output_path: Đường dẫn tệp CSV đầu ra (tự tạo thư mục cha nếu chưa có).

    Trả về:
        Đường dẫn `Path` tới tệp CSV đã lưu.
    """
    validated = get_folds_schema().validate(folds_df)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(target_path, index=False)
    return target_path


def _validate_valid_end_day(valid_end_day: int) -> int:
    """Đảm bảo `valid_end_day` không vượt biên niêm phong `d_1914..d_1941` (`L1.1`)."""
    day = int(valid_end_day)
    if day < 1 or day > STAGE2_MAX_VALID_DAY:
        raise ValueError(
            f"valid_end_day must be in [1, {STAGE2_MAX_VALID_DAY}] to prevent L1.1 leakage; "
            f"got {valid_end_day}"
        )
    return day


def _extract_sorted_day_columns(
    df: pd.DataFrame,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
) -> tuple[list[str], np.ndarray]:
    """Tách cột `d_<int>` sắp tăng theo số và từ chối mọi ngày vượt `valid_end_day`.

    Tham số:
        df: `DataFrame` doanh số chứa các cột ngày dạng `d_<int>`.
        valid_end_day: Ngày tối đa hợp lệ (mặc định `STAGE2_MAX_VALID_DAY` = 1913).

    Trả về:
        Bộ `(sorted_cols, sorted_d_nums)` theo thứ tự thời gian tăng dần.

    Ngoại lệ:
        ValueError: Nếu thiếu cột ngày, có ngày `< 1`, trùng chỉ số, hoặc vượt biên `L1.1`.
    """
    max_day = _validate_valid_end_day(valid_end_day)
    parsed: list[tuple[int, str]] = []
    for col in df.columns:
        match = _DAY_COL_PATTERN.match(str(col))
        if match is not None:
            d_num = int(match.group(1))
            if d_num < 1:
                raise ValueError(f"Day column index must be >= 1, found {col!r}")
            if d_num > max_day:
                raise ValueError(
                    f"L1.1 anti-leakage violation: column {col!r} exceeds valid_end_day={max_day}"
                )
            parsed.append((d_num, str(col)))

    if not parsed:
        raise ValueError("No valid 'd_<int>' day columns found in sales DataFrame")

    parsed.sort(key=lambda pair: pair[0])
    sorted_cols = [col for _, col in parsed]
    sorted_d_nums = np.array([d_num for d_num, _ in parsed], dtype=np.int64)
    if len(np.unique(sorted_d_nums)) != len(sorted_d_nums):
        raise ValueError("Duplicate day column indices detected in sales DataFrame")
    return sorted_cols, sorted_d_nums


def _resolve_max_valid_wm_yr_wk(
    calendar_df: pd.DataFrame,
    valid_end_day: int,
    fallback_day: int | None = None,
) -> int:
    """Tra cứu tuần `wm_yr_wk` đúng tại `d_{valid_end_day}` hoặc `d_{fallback_day}`."""
    if "d" not in calendar_df.columns or "wm_yr_wk" not in calendar_df.columns:
        raise ValueError("calendar_df must contain 'd' and 'wm_yr_wk' columns")

    cal_d_str = calendar_df["d"].astype(str)
    target_d = f"d_{valid_end_day}"
    matched = calendar_df.loc[cal_d_str == target_d, "wm_yr_wk"]
    if not matched.empty:
        return int(matched.iloc[0])

    if fallback_day is not None:
        fallback_matched = calendar_df.loc[cal_d_str == f"d_{fallback_day}", "wm_yr_wk"]
        if not fallback_matched.empty:
            return int(fallback_matched.iloc[0])

    raise ValueError(f"Day {target_d!r} not found in calendar_df['d']")


def _filter_prices_to_valid_window(
    prices_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    valid_end_day: int,
    fallback_day: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Lọc `sell_prices` giữ `wm_yr_wk <= max_valid_wm_yr_wk` chống rò rỉ sau `valid_end_day`."""
    max_wk = _resolve_max_valid_wm_yr_wk(
        calendar_df, valid_end_day=valid_end_day, fallback_day=fallback_day
    )
    filtered = prices_df.loc[prices_df["wm_yr_wk"] <= max_wk].copy()
    return filtered, max_wk


def load_stage2_raw_tables(
    raw_dir: Path | None = None,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc, nén bộ nhớ và kiểm định các bảng thô Giai đoạn 2 tới đúng `valid_end_day`.

    Chỉ đọc `calendar.csv`, `sell_prices.csv` và `sales_train_validation.csv`.
    Tuyệt đối không mở `sales_train_evaluation.csv` để bảo vệ tập test niêm phong (`L1.1`).

    Tham số:
        raw_dir: Thư mục chứa CSV thô M5; mặc định lấy từ `M5Paths.from_root().raw_data_dir`.
        valid_end_day: Chỉ số ngày validation lớn nhất được phép (thuộc `1..1913`).

    Trả về:
        Bộ `(calendar_df, prices_df, sales_val_df)` đã nén kiểu số, kiểm định schema, lọc
        `prices_df` theo `wm_yr_wk <= max_valid_wm_yr_wk` và sắp cột ngày `d_1..d_{end}`.
    """
    end_day = _validate_valid_end_day(valid_end_day)
    resolved_raw_dir = Path(raw_dir) if raw_dir is not None else M5Paths.from_root().raw_data_dir
    resolved_files = validate_raw_data_layout(resolved_raw_dir)

    # Đọc 3 bảng hợp lệ và nén dtype ngay để giữ Peak RAM < 12 GB (không mở evaluation.csv)
    calendar_df = downcast_dtypes(pd.read_csv(resolved_files["calendar.csv"]))
    prices_df = downcast_dtypes(pd.read_csv(resolved_files["sell_prices.csv"]))
    sales_val_df = downcast_dtypes(pd.read_csv(resolved_files["sales_train_validation.csv"]))

    get_calendar_schema().validate(calendar_df, lazy=True)
    get_prices_schema().validate(prices_df, lazy=True)

    # Cắt giá về đúng tuần tối đa của valid_end_day để tránh thông tin tương lai (L1.1)
    prices_df, _ = _filter_prices_to_valid_window(
        prices_df, calendar_df, valid_end_day=end_day
    )

    missing_ids = [col for col in ID_COLUMNS if col not in sales_val_df.columns]
    if missing_ids:
        raise ValueError(f"sales_train_validation missing required ID column(s): {missing_ids}")
    if sales_val_df[list(ID_COLUMNS)].isna().any().any():
        raise ValueError("sales_train_validation contains null values in ID columns")

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=end_day)
    expected_days = np.arange(1, end_day + 1, dtype=np.int64)
    if not np.array_equal(d_nums, expected_days):
        raise ValueError(
            f"sales_train_validation must contain exact contiguous days d_1..d_{end_day}; "
            f"got {len(d_nums)} columns spanning d_{int(d_nums.min())}..d_{int(d_nums.max())}"
        )

    sales_val_df = sales_val_df[[*ID_COLUMNS, *day_cols]].copy()
    sales_matrix = sales_val_df[day_cols].to_numpy()
    if not np.isfinite(sales_matrix).all():
        raise ValueError("sales_train_validation contains non-finite sales values")
    if (sales_matrix < 0).any():
        raise ValueError("sales_train_validation contains negative sales values")

    return calendar_df, prices_df, sales_val_df


def inspect_raw_tables(
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    sales_val_df: pd.DataFrame,
    n_rows: int = 50,
) -> dict[str, dict[str, Any]]:
    """Khảo sát tối đa `n_rows` dòng và thống kê schema/chất lượng 3 bảng thô.

    Trả lời câu hỏi EDA 1 của Giai đoạn 2.

    Tham số:
        calendar_df: Bảng lịch `calendar.csv` đã kiểm định.
        prices_df: Bảng giá `sell_prices.csv` đã lọc hợp lệ.
        sales_val_df: Bảng doanh số `sales_train_validation.csv`.
        n_rows: Số dòng mẫu tối đa cần trích ra kiểm tra (`>= 1`, bị chặn bởi số dòng bảng).

    Trả về:
        Từ điển báo cáo thống kê cho `calendar`, `sell_prices` và `sales_train_validation`.
    """
    if int(n_rows) < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    rows_to_inspect = int(n_rows)

    cal_d_nums = (
        calendar_df["d"].astype(str).str.extract(r"^d_(\d+)$", expand=False).dropna().astype(int)
    )
    if cal_d_nums.empty:
        raise ValueError("calendar_df['d'] contains no valid 'd_<int>' entries")

    event_candidates: list[str] = []
    for ev_col in ("event_name_1", "event_name_2"):
        if ev_col in calendar_df.columns:
            event_candidates.extend(calendar_df[ev_col].dropna().astype(str).unique().tolist())
    special_examples = sorted(
        {name for name in event_candidates if re.search(r"[^A-Za-z0-9]", name) is not None}
    )[:20]

    day_cols, _ = _extract_sorted_day_columns(sales_val_df, valid_end_day=STAGE2_MAX_VALID_DAY)
    sales_mat = sales_val_df[day_cols].to_numpy()

    return {
        "calendar": {
            "shape": tuple(calendar_df.shape),
            "inspected_rows": int(min(rows_to_inspect, len(calendar_df))),
            "head_sample": calendar_df.head(rows_to_inspect).copy(),
            "null_counts": {str(k): int(v) for k, v in calendar_df.isna().sum().items()},
            "d_min": f"d_{int(cal_d_nums.min())}",
            "d_max": f"d_{int(cal_d_nums.max())}",
            "date_min": str(calendar_df["date"].min()),
            "date_max": str(calendar_df["date"].max()),
            "event_name_1_non_null": (
                int(calendar_df["event_name_1"].notna().sum())
                if "event_name_1" in calendar_df.columns
                else 0
            ),
            "event_name_2_non_null": (
                int(calendar_df["event_name_2"].notna().sum())
                if "event_name_2" in calendar_df.columns
                else 0
            ),
            "event_special_char_examples": special_examples,
        },
        "sell_prices": {
            "shape": tuple(prices_df.shape),
            "inspected_rows": int(min(rows_to_inspect, len(prices_df))),
            "head_sample": prices_df.head(rows_to_inspect).copy(),
            "null_counts": {str(k): int(v) for k, v in prices_df.isna().sum().items()},
            "sell_price_min": float(prices_df["sell_price"].min()),
            "sell_price_median": float(prices_df["sell_price"].median()),
            "sell_price_max": float(prices_df["sell_price"].max()),
            "n_unique_store_item": int(
                prices_df[["store_id", "item_id"]].drop_duplicates().shape[0]
            ),
        },
        "sales_train_validation": {
            "shape": tuple(sales_val_df.shape),
            "inspected_rows": int(min(rows_to_inspect, len(sales_val_df))),
            "head_sample": sales_val_df.head(rows_to_inspect).copy(),
            "null_counts": {str(k): int(v) for k, v in sales_val_df.isna().sum().items()},
            "n_day_cols": int(len(day_cols)),
            "first_day_col": day_cols[0],
            "last_day_col": day_cols[-1],
            "min_sales": float(sales_mat.min()),
            "max_sales": float(sales_mat.max()),
            "n_unique_items": int(sales_val_df["item_id"].nunique()),
            "n_unique_stores": int(sales_val_df["store_id"].nunique()),
            "n_unique_cats": int(sales_val_df["cat_id"].nunique()),
            "n_unique_depts": int(sales_val_df["dept_id"].nunique()),
            "n_unique_states": int(sales_val_df["state_id"].nunique()),
        },
    }


def compute_structural_zero_mask(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
) -> dict[str, Any]:
    """Tách số 0 cấu trúc (chưa mở bán) và số 0 nhu cầu thực mà không melt bảng rộng.

    Trả lời câu hỏi EDA 4 và cung cấp `active_mask` cho phân loại SBC (câu hỏi EDA 2).
    Dùng ma trận boolean 2D thay vì `wide-to-long melt` để giữ mức RAM thấp.

    Tham số:
        sales_val_df: Bảng doanh số dạng rộng (`id`, các cột `d_1..d_end`).
        calendar_df: Bảng lịch ánh xạ `d -> wm_yr_wk`.
        prices_df: Bảng giá dùng xác định tuần mở bán đầu tiên của từng SKU.
        valid_end_day: Ngày cuối cùng hợp lệ (chống rò rỉ `L1.1`).

    Trả về:
        Từ điển thống kê số lượng trùng khóa, tỷ lệ số 0 cấu trúc/nhu cầu, bảng theo
        `cat_id`/`state_id`, `release_df` và ma trận boolean `active_mask`.
    """
    end_day = _validate_valid_end_day(valid_end_day)
    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=end_day)
    filtered_prices, _ = _filter_prices_to_valid_window(
        prices_df,
        calendar_df,
        valid_end_day=end_day,
        fallback_day=int(d_nums.max()),
    )

    dup_id_count = int(sales_val_df.duplicated(subset=["id"]).sum()) if "id" in sales_val_df else 0
    dup_item_store_count = int(sales_val_df.duplicated(subset=["item_id", "store_id"]).sum())
    dup_price_key_count = int(
        filtered_prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum()
    )

    cal_wk_map = dict(
        zip(
            calendar_df["d"].astype(str),
            calendar_df["wm_yr_wk"].to_numpy(dtype=np.int64),
        )
    )
    missing_cal_days = [col for col in day_cols if col not in cal_wk_map]
    if missing_cal_days:
        raise ValueError(
            f"Day column(s) missing from calendar_df['d']: {missing_cal_days[:5]}"
        )
    day_wm_yr_wk = np.array([cal_wk_map[col] for col in day_cols], dtype=np.int64)

    # Xác định tuần mở bán đầu tiên (min wm_yr_wk có giá) của từng cặp (store_id, item_id)
    first_wk_series = (
        filtered_prices.groupby(["store_id", "item_id"], sort=False, observed=True)["wm_yr_wk"]
        .min()
        .rename("first_wm_yr_wk")
        .reset_index()
    )
    key_df = sales_val_df[["store_id", "item_id"]].copy()
    key_df["store_id"] = key_df["store_id"].astype(str)
    key_df["item_id"] = key_df["item_id"].astype(str)
    first_wk_series["store_id"] = first_wk_series["store_id"].astype(str)
    first_wk_series["item_id"] = first_wk_series["item_id"].astype(str)
    merged_keys = key_df.merge(first_wk_series, on=["store_id", "item_id"], how="left")

    first_wk_float = merged_keys["first_wm_yr_wk"].to_numpy(dtype=np.float64)
    unpriced_mask = np.isnan(first_wk_float)

    n_series = len(sales_val_df)
    n_days = len(day_cols)
    # Đánh dấu ô đang mở bán bằng broadcasting 2D để tránh tốn RAM do melt sang dạng dài
    active_mask = np.zeros((n_series, n_days), dtype=bool)
    priced_rows = ~unpriced_mask
    if priced_rows.any():
        priced_first_wk = first_wk_float[priced_rows].astype(np.int64)[:, None]
        active_mask[priced_rows, :] = day_wm_yr_wk[None, :] >= priced_first_wk
    active_mask[unpriced_mask, :] = False

    sales_mat = sales_val_df[day_cols].to_numpy()
    series_active_days = active_mask.sum(axis=1, dtype=np.int64)
    series_struct_zero = (~active_mask & (sales_mat == 0)).sum(axis=1, dtype=np.int64)
    series_unrel_nz = (~active_mask & (sales_mat > 0)).sum(axis=1, dtype=np.int64)
    series_demand_zero = (active_mask & (sales_mat == 0)).sum(axis=1, dtype=np.int64)
    series_nonzero = (sales_mat > 0).sum(axis=1, dtype=np.int64)
    series_total_zero = (sales_mat == 0).sum(axis=1, dtype=np.int64)

    total_cells = int(sales_mat.size)
    active_cells = int(series_active_days.sum())
    structural_zero_cells = int(series_struct_zero.sum())
    unreleased_nonzero_cells = int(series_unrel_nz.sum())
    demand_zero_cells = int(series_demand_zero.sum())
    nonzero_cells = int(series_nonzero.sum())
    total_zero_cells = int(series_total_zero.sum())

    def _safe_ratio(num: int | float, denom: int | float) -> float:
        """Chia an toàn, trả về `0.0` khi mẫu số không dương."""
        return float(num / denom) if denom > 0 else 0.0

    series_stats = pd.DataFrame(
        {
            "cat_id": (
                sales_val_df["cat_id"].astype(str)
                if "cat_id" in sales_val_df.columns
                else "ALL"
            ),
            "state_id": (
                sales_val_df["state_id"].astype(str)
                if "state_id" in sales_val_df.columns
                else "ALL"
            ),
            "total_cells": np.full(n_series, n_days, dtype=np.int64),
            "active_cells": series_active_days,
            "structural_zero_cells": series_struct_zero,
            "unreleased_nonzero_cells": series_unrel_nz,
            "demand_zero_cells": series_demand_zero,
            "nonzero_cells": series_nonzero,
            "total_zero_cells": series_total_zero,
        }
    )

    def _aggregate_group(group_col: str) -> pd.DataFrame:
        """Tổng hợp chỉ số số 0 cấu trúc và nhu cầu thực theo cột nhóm `group_col`."""
        agg = (
            series_stats.groupby(group_col, sort=True, observed=True)[
                [
                    "total_cells",
                    "active_cells",
                    "structural_zero_cells",
                    "unreleased_nonzero_cells",
                    "demand_zero_cells",
                    "nonzero_cells",
                    "total_zero_cells",
                ]
            ]
            .sum()
            .reset_index()
        )
        agg["overall_zero_rate"] = np.where(
            agg["total_cells"] > 0, agg["total_zero_cells"] / agg["total_cells"], 0.0
        )
        agg["structural_zero_rate"] = np.where(
            agg["total_cells"] > 0, agg["structural_zero_cells"] / agg["total_cells"], 0.0
        )
        agg["structural_zero_share_of_zeros"] = np.where(
            agg["total_zero_cells"] > 0,
            agg["structural_zero_cells"] / agg["total_zero_cells"],
            0.0,
        )
        agg["active_demand_zero_rate"] = np.where(
            agg["active_cells"] > 0, agg["demand_zero_cells"] / agg["active_cells"], 0.0
        )
        return agg

    per_category = _aggregate_group("cat_id")
    per_state = _aggregate_group("state_id")

    id_series = (
        sales_val_df["id"].astype(str)
        if "id" in sales_val_df.columns
        else key_df["item_id"] + "_" + key_df["store_id"]
    )
    release_df = pd.DataFrame(
        {
            "id": id_series,
            "item_id": key_df["item_id"],
            "store_id": key_df["store_id"],
            "cat_id": series_stats["cat_id"],
            "state_id": series_stats["state_id"],
            "first_wm_yr_wk": merged_keys["first_wm_yr_wk"],
            "active_days": series_active_days,
            "structural_zero_days": series_struct_zero,
            "demand_zero_days": series_demand_zero,
        }
    )

    return {
        "dup_id_count": dup_id_count,
        "dup_item_store_count": dup_item_store_count,
        "dup_price_key_count": dup_price_key_count,
        "total_cells": total_cells,
        "active_cells": active_cells,
        "structural_zero_cells": structural_zero_cells,
        "unreleased_nonzero_cells": unreleased_nonzero_cells,
        "demand_zero_cells": demand_zero_cells,
        "nonzero_cells": nonzero_cells,
        "total_zero_cells": total_zero_cells,
        "overall_zero_rate": _safe_ratio(total_zero_cells, total_cells),
        "structural_zero_rate": _safe_ratio(structural_zero_cells, total_cells),
        "structural_zero_share_of_zeros": _safe_ratio(structural_zero_cells, total_zero_cells),
        "active_demand_zero_rate": _safe_ratio(demand_zero_cells, active_cells),
        "per_category": per_category,
        "per_state": per_state,
        "release_df": release_df,
        "active_mask": active_mask,
    }


def _compute_sbc_metrics(
    sales_mat: np.ndarray,
    window_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tính vector hóa `(n_periods, n_nonzero, adi, cv2, sbc_class)` theo từng lô nhỏ.

    Duyệt theo lô 5.000 chuỗi để tránh cấp phát bản sao `float64` toàn ma trận gây tăng RAM.
    Áp dụng ngưỡng Syntetos–Boylan chuẩn `ADI = 1.32` và `CV² = 0.49`.
    """
    n_series, n_days = sales_mat.shape
    n_periods = np.empty(n_series, dtype=np.int64)
    n_nonzero = np.empty(n_series, dtype=np.int64)
    adi = np.empty(n_series, dtype=np.float64)
    cv2 = np.empty(n_series, dtype=np.float64)

    # Xử lý theo lô 5.000 dòng để giữ Peak RAM < 12 GB khi ép kiểu float64 tính phương sai
    chunk_size = 5000
    for start in range(0, n_series, chunk_size):
        end = min(start + chunk_size, n_series)
        chunk = sales_mat[start:end].astype(np.float64, copy=False)
        if window_mask is None:
            periods = np.full(end - start, n_days, dtype=np.int64)
            valid_pos = chunk > 0.0
        else:
            mask_chunk = window_mask[start:end]
            periods = mask_chunk.sum(axis=1, dtype=np.int64)
            valid_pos = mask_chunk & (chunk > 0.0)

        nz_cnt = valid_pos.sum(axis=1, dtype=np.int64)
        masked_vals = np.where(valid_pos, chunk, 0.0)
        sum_nz = masked_vals.sum(axis=1)
        mean_nz = np.divide(sum_nz, nz_cnt, out=np.zeros(end - start), where=nz_cnt > 0)

        centered = np.where(valid_pos, chunk - mean_nz[:, None], 0.0)
        var_nz = np.divide(
            (centered**2).sum(axis=1),
            nz_cnt,
            out=np.zeros(end - start),
            where=nz_cnt > 0,
        )

        # ADI = tổng kỳ quan sát / số kỳ có bán (> 0); CV² = Var / Mean² của các kỳ bán dương
        chunk_adi = np.where(nz_cnt > 0, periods / np.maximum(nz_cnt, 1), np.inf)
        chunk_cv2 = np.where(
            (nz_cnt > 1) & (mean_nz > 0.0),
            var_nz / np.where(mean_nz > 0.0, mean_nz**2, 1.0),
            0.0,
        )

        zero_edge = (nz_cnt == 0) | (periods == 0)
        chunk_adi[zero_edge] = np.inf
        chunk_cv2[zero_edge] = 0.0

        n_periods[start:end] = periods
        n_nonzero[start:end] = nz_cnt
        adi[start:end] = chunk_adi
        cv2[start:end] = chunk_cv2

    # Phân 4 nhóm SBC theo cặp ngưỡng cố định ADI=1.32 và CV²=0.49
    sbc_class = np.full(n_series, "Intermittent", dtype=object)
    smooth_mask = (adi < SBC_ADI_THRESHOLD) & (cv2 < SBC_CV2_THRESHOLD)
    erratic_mask = (adi < SBC_ADI_THRESHOLD) & (cv2 >= SBC_CV2_THRESHOLD)
    interm_mask = (adi >= SBC_ADI_THRESHOLD) & (cv2 < SBC_CV2_THRESHOLD)
    lumpy_mask = (adi >= SBC_ADI_THRESHOLD) & (cv2 >= SBC_CV2_THRESHOLD)

    sbc_class[smooth_mask] = "Smooth"
    sbc_class[erratic_mask] = "Erratic"
    sbc_class[interm_mask] = "Intermittent"
    sbc_class[lumpy_mask] = "Lumpy"

    return n_periods, n_nonzero, adi, cv2, sbc_class


def _summarize_sbc_classes(series_classes: np.ndarray) -> tuple[dict[str, int], dict[str, float]]:
    """Tổng hợp số lượng và tỷ lệ phần trăm chuỗi cho 4 nhóm nhu cầu SBC."""
    total = len(series_classes)
    counts = {cls: int(np.sum(series_classes == cls)) for cls in SBC_CLASSES}
    pct = {
        cls: (float(counts[cls] / total * 100.0) if total > 0 else 0.0) for cls in SBC_CLASSES
    }
    return counts, pct


def _sbc_by_category(cat_series: pd.Series, sbc_classes: np.ndarray) -> pd.DataFrame:
    """Lập bảng chéo phân bố 4 nhóm SBC theo từng ngành hàng `cat_id`."""
    tab = pd.crosstab(cat_series.astype(str), pd.Series(sbc_classes, index=cat_series.index))
    for cls in SBC_CLASSES:
        if cls not in tab.columns:
            tab[cls] = 0
    return tab[list(SBC_CLASSES)].sort_index()


def classify_syntetos_boylan(
    sales_val_df: pd.DataFrame,
    active_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Phân loại chuỗi M5 theo Syntetos–Boylan (SBC) trên toàn kỳ và kỳ đang mở bán.

    Trả lời câu hỏi EDA 2 của Giai đoạn 2, đồng thời tính các mô-men phân phối theo từng lô
    5.000 chuỗi và tính phân vị trên mảng doanh số làm phẳng.

    Tham số:
        sales_val_df: Bảng doanh số dạng rộng (`id`, các cột `d_1..d_end`).
        active_mask: Mặt nạ boolean `(n_series, n_days)` loại trừ số 0 cấu trúc (tùy chọn).

    Trả về:
        Từ điển chứa `series_sbc_df`, thống kê số lượng/tỷ lệ theo lớp và ngành hàng, số chuỗi
        không có nhu cầu và `sales_quantiles`.
    """
    day_cols, _ = _extract_sorted_day_columns(sales_val_df, valid_end_day=STAGE2_MAX_VALID_DAY)
    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    n_series, n_days = sales_mat.shape

    if active_mask is not None:
        mask_arr = np.asarray(active_mask, dtype=bool)
        if mask_arr.shape != (n_series, n_days):
            raise ValueError(
                f"active_mask shape {mask_arr.shape} != sales matrix {(n_series, n_days)}"
            )
    else:
        mask_arr = None

    _, ov_nz, ov_adi, ov_cv2, ov_cls = _compute_sbc_metrics(sales_mat, window_mask=None)
    if mask_arr is not None:
        act_days, act_nz, act_adi, act_cv2, act_cls = _compute_sbc_metrics(
            sales_mat, window_mask=mask_arr
        )
    else:
        act_days = np.full(n_series, n_days, dtype=np.int64)
        act_nz, act_adi, act_cv2, act_cls = ov_nz, ov_adi, ov_cv2, ov_cls

    overall_counts, overall_pct = _summarize_sbc_classes(ov_cls)
    active_counts, active_pct = _summarize_sbc_classes(act_cls)

    cat_col = (
        sales_val_df["cat_id"].astype(str)
        if "cat_id" in sales_val_df.columns
        else pd.Series(["ALL"] * n_series, index=sales_val_df.index)
    )
    by_category_overall = _sbc_by_category(cat_col, ov_cls)
    by_category_active = _sbc_by_category(cat_col, act_cls)

    # Tính mô-men float64 chính xác theo lô dòng để giữ mức RAM thấp trong giới hạn ngân sách
    total_elems = int(sales_mat.size)
    sum_x = 0.0
    sum_x2 = 0.0
    max_val = 0.0
    chunk_size = 5000
    for start in range(0, n_series, chunk_size):
        chunk = sales_mat[start : min(start + chunk_size, n_series)].astype(np.float64)
        sum_x += float(chunk.sum())
        sum_x2 += float((chunk**2).sum())
        chunk_max = float(chunk.max())
        if chunk_max > max_val:
            max_val = chunk_max

    mean_val = sum_x / total_elems if total_elems > 0 else 0.0
    var_val = max(0.0, (sum_x2 / total_elems) - mean_val**2) if total_elems > 0 else 0.0
    std_val = float(np.sqrt(var_val))

    sum_cubed_diff = 0.0
    for start in range(0, n_series, chunk_size):
        chunk = sales_mat[start : min(start + chunk_size, n_series)].astype(np.float64)
        sum_cubed_diff += float(((chunk - mean_val) ** 3).sum())
    skewness = (
        float((sum_cubed_diff / total_elems) / (std_val**3))
        if (total_elems > 0 and std_val > 0.0)
        else 0.0
    )

    quantiles = np.quantile(sales_mat.ravel(), [0.50, 0.75, 0.90, 0.95, 0.99])
    sales_quantiles = {
        "p50": float(quantiles[0]),
        "p75": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(max_val),
        "mean": float(mean_val),
        "std": float(std_val),
        "skewness": float(skewness),
    }

    series_sbc_df = pd.DataFrame(
        {
            "id": (
                sales_val_df["id"].astype(str)
                if "id" in sales_val_df.columns
                else sales_val_df["item_id"].astype(str)
                + "_"
                + sales_val_df["store_id"].astype(str)
            ),
            "item_id": sales_val_df["item_id"].astype(str),
            "dept_id": sales_val_df["dept_id"].astype(str),
            "cat_id": cat_col,
            "store_id": sales_val_df["store_id"].astype(str),
            "state_id": sales_val_df["state_id"].astype(str),
            "overall_nonzero_days": ov_nz,
            "overall_adi": ov_adi,
            "overall_cv2": ov_cv2,
            "overall_sbc_class": ov_cls,
            "active_days": act_days,
            "active_nonzero_days": act_nz,
            "active_adi": act_adi,
            "active_cv2": act_cv2,
            "active_sbc_class": act_cls,
        }
    )

    return {
        "series_sbc_df": series_sbc_df,
        "overall_counts": overall_counts,
        "overall_pct": overall_pct,
        "active_counts": active_counts,
        "active_pct": active_pct,
        "by_category_active": by_category_active,
        "by_category_overall": by_category_overall,
        "zero_demand_series_count": int(np.sum(ov_nz == 0)),
        "zero_active_days_series_count": int(np.sum(act_days == 0)),
        "sales_quantiles": sales_quantiles,
    }


def analyze_hierarchy_and_calendar_patterns(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
) -> dict[str, Any]:
    """Kiểm chứng tính cộng gộp 12 cấp phân cấp và phân tích lịch, SNAP, biến động giá.

    Trả lời câu hỏi EDA 3 của Giai đoạn 2. Tổng doanh số của mọi cấp trong 12 cấp độ M5
    (gồm 42.840 chuỗi) phải khớp với tổng tầng đáy trong sai số `1e-3`.

    Tham số:
        sales_val_df: Bảng doanh số dạng rộng.
        calendar_df: Bảng lịch gồm thứ, tháng, sự kiện và cờ trợ cấp `SNAP`.
        prices_df: Bảng giá `sell_prices.csv`.
        valid_end_day: Ngày tối đa hợp lệ (chống rò rỉ `L1.1`).

    Trả về:
        Từ điển gồm `hierarchy_totals_df`, `level_series_counts`, sai số cộng gộp tối đa,
        hồ sơ theo thứ/tháng, `event_lift_df`, `snap_lift_df` và `price_summary_df`.

    Ngoại lệ:
        ValueError: Nếu sai số cộng gộp giữa bất kỳ cấp nào và tầng đáy vượt `1e-3`.
    """
    end_day = _validate_valid_end_day(valid_end_day)
    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=end_day)
    filtered_prices, _ = _filter_prices_to_valid_window(
        prices_df,
        calendar_df,
        valid_end_day=end_day,
        fallback_day=int(d_nums.max()),
    )

    bottom_totals_df = sales_val_df[
        ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ].copy()
    bottom_totals_df["total_sales"] = sales_val_df[day_cols].to_numpy(dtype=np.float64).sum(axis=1)

    hierarchy_totals_df = aggregate_hierarchy_levels(bottom_totals_df, value_cols=["total_sales"])
    level_series_counts = {
        int(lvl): int(cnt)
        for lvl, cnt in hierarchy_totals_df.groupby("level_id", sort=True).size().items()
    }
    bottom_sum = float(bottom_totals_df["total_sales"].sum())
    level_sums = hierarchy_totals_df.groupby("level_id", sort=True)["total_sales"].sum()
    # Xác minh bất biến cộng gộp: tổng cả 12 cấp (42.840 chuỗi) phải bằng tổng tầng đáy
    max_level_sum_abs_diff = float((level_sums - bottom_sum).abs().max())
    if max_level_sum_abs_diff > 1e-3:
        raise ValueError(
            f"12-level hierarchy additivity violation: max_abs_diff={max_level_sum_abs_diff:.6f}"
        )

    state_daily = sales_val_df.groupby("state_id", observed=True)[day_cols].sum().T
    state_daily.index.name = "d"
    cat_daily = sales_val_df.groupby("cat_id", observed=True)[day_cols].sum().T
    cat_daily.index.name = "d"

    daily_df = pd.DataFrame({"d": day_cols})
    daily_df["total_sales"] = state_daily.sum(axis=1).to_numpy(dtype=np.float64)
    for col in state_daily.columns:
        daily_df[f"state_{col}"] = state_daily[col].to_numpy(dtype=np.float64)
    for col in cat_daily.columns:
        daily_df[f"cat_{col}"] = cat_daily[col].to_numpy(dtype=np.float64)

    cal_cols = [
        c
        for c in (
            "d",
            "date",
            "wday",
            "weekday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        )
        if c in calendar_df.columns
    ]
    merged_daily = daily_df.merge(calendar_df[cal_cols], on="d", how="left")

    cat_sales_cols = [f"cat_{c}" for c in sorted(cat_daily.columns)]
    wday_agg_cols = ["total_sales", *cat_sales_cols]
    wday_profile = (
        merged_daily.groupby("wday", sort=True, observed=True)[wday_agg_cols]
        .agg(["mean", "sum"])
    )
    wday_profile.columns = [f"{col}_{stat}" for col, stat in wday_profile.columns]
    wday_profile = wday_profile.reset_index()
    if "weekday" in merged_daily.columns:
        # Dùng mergesort để bảo đảm thứ tự ổn định (tất định) khi có khóa trùng
        wday_names = (
            merged_daily[["wday", "weekday"]]
            .drop_duplicates(subset=["wday"])
            .sort_values("wday", kind="mergesort")
        )
        wday_profile = wday_profile.merge(wday_names, on="wday", how="left")

    month_profile = (
        merged_daily.groupby("month", sort=True, observed=True)[wday_agg_cols]
        .agg(["mean", "sum"])
    )
    month_profile.columns = [f"{col}_{stat}" for col, stat in month_profile.columns]
    month_profile = month_profile.reset_index()

    event_series = (
        merged_daily["event_type_1"].fillna("No Event").astype(str)
        if "event_type_1" in merged_daily.columns
        else pd.Series(["No Event"] * len(merged_daily), index=merged_daily.index)
    )
    ev_df = (
        merged_daily.assign(event_type=event_series)
        .groupby("event_type", sort=True, observed=True)["total_sales"]
        .agg(days="count", mean_daily_sales="mean", total_sales="sum")
        .reset_index()
    )
    no_event_mean = float(
        ev_df.loc[ev_df["event_type"] == "No Event", "mean_daily_sales"].iloc[0]
        if (ev_df["event_type"] == "No Event").any()
        else merged_daily["total_sales"].mean()
    )
    ev_df["lift_pct"] = (
        (ev_df["mean_daily_sales"] / no_event_mean - 1.0) * 100.0
        if no_event_mean > 0.0
        else 0.0
    )

    snap_records: list[dict[str, Any]] = []
    for st in ("CA", "TX", "WI"):
        snap_col = f"snap_{st}"
        sales_col = f"state_{st}"
        if snap_col in merged_daily.columns and sales_col in merged_daily.columns:
            off_mask = merged_daily[snap_col] == 0
            on_mask = merged_daily[snap_col] == 1
            off_mean = (
                float(merged_daily.loc[off_mask, sales_col].mean()) if off_mask.any() else 0.0
            )
            on_mean = float(merged_daily.loc[on_mask, sales_col].mean()) if on_mask.any() else 0.0
            lift_pct = ((on_mean / off_mean - 1.0) * 100.0) if off_mean > 0.0 else 0.0
            snap_records.append(
                {
                    "state_id": st,
                    "snap_off_days": int(off_mask.sum()),
                    "snap_on_days": int(on_mask.sum()),
                    "snap_off_mean": off_mean,
                    "snap_on_mean": on_mean,
                    "lift_abs": on_mean - off_mean,
                    "lift_pct": lift_pct,
                }
            )
    snap_lift_df = pd.DataFrame(snap_records)

    # Tóm tắt giá và tần suất đổi giá tuần-qua-tuần theo ngành hàng (chỉ <= valid_end_day)
    item_cat_map = dict(
        zip(
            sales_val_df["item_id"].astype(str),
            sales_val_df["cat_id"].astype(str),
        )
    )
    price_work = filtered_prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].copy()
    price_work["cat_id"] = (
        price_work["item_id"]
        .astype(str)
        .map(item_cat_map)
        .fillna(price_work["item_id"].astype(str).str.split("_").str[0])
    )
    # Sắp xếp ổn định bằng mergesort để tính chênh lệch giá tuần-qua-tuần tái lập được
    price_work = price_work.sort_values(
        ["store_id", "item_id", "wm_yr_wk"], kind="mergesort"
    ).reset_index(drop=True)

    store_codes = pd.factorize(price_work["store_id"].astype(str), sort=False)[0]
    item_codes = pd.factorize(price_work["item_id"].astype(str), sort=False)[0]
    prices_arr = price_work["sell_price"].to_numpy(dtype=np.float64)
    same_pair = np.zeros(len(price_work), dtype=bool)
    if len(price_work) > 1:
        same_pair[1:] = (store_codes[1:] == store_codes[:-1]) & (item_codes[1:] == item_codes[:-1])
    price_changed = np.zeros(len(price_work), dtype=np.int64)
    if len(price_work) > 1:
        price_changed[1:] = (
            same_pair[1:] & ~np.isclose(prices_arr[1:], prices_arr[:-1], rtol=0.0, atol=1e-6)
        ).astype(np.int64)
    price_work["_same_pair"] = same_pair.astype(np.int64)
    price_work["_price_changed"] = price_changed

    price_summary_df = (
        price_work.groupby("cat_id", sort=True, observed=True)
        .agg(
            n_price_rows=("sell_price", "count"),
            mean_price=("sell_price", "mean"),
            median_price=("sell_price", "median"),
            min_price=("sell_price", "min"),
            max_price=("sell_price", "max"),
            std_price=("sell_price", "std"),
            wow_transitions=("_same_pair", "sum"),
            wow_changes=("_price_changed", "sum"),
        )
        .reset_index()
    )
    price_summary_df["std_price"] = price_summary_df["std_price"].fillna(0.0)
    price_summary_df["wow_change_rate"] = np.where(
        price_summary_df["wow_transitions"] > 0,
        price_summary_df["wow_changes"] / price_summary_df["wow_transitions"],
        0.0,
    )
    unique_pairs_by_cat = (
        price_work[["cat_id", "store_id", "item_id"]]
        .drop_duplicates()
        .groupby("cat_id", sort=True, observed=True)
        .size()
        .rename("n_unique_store_item")
        .reset_index()
    )
    price_summary_df = price_summary_df.merge(unique_pairs_by_cat, on="cat_id", how="left")

    return {
        "hierarchy_totals_df": hierarchy_totals_df,
        "level_series_counts": level_series_counts,
        "n_series": int(len(hierarchy_totals_df)),
        "total_hierarchy_series": int(len(hierarchy_totals_df)),
        "max_level_sum_abs_diff": max_level_sum_abs_diff,
        "wday_profile": wday_profile,
        "month_profile": month_profile,
        "event_lift_df": ev_df,
        "snap_lift_df": snap_lift_df,
        "price_summary_df": price_summary_df,
    }


def run_adversarial_validation(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    recent_window: tuple[int, int] = (1886, 1913),
    prior_window: tuple[int, int] = (1830, 1885),
    sample_series: int | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Chạy `LightGBM` Adversarial Validation 5-fold tất định để đo covariate shift.

    So sánh `recent_window` (nhãn `1`) với `prior_window` (nhãn `0`), loại bỏ nghiêm ngặt
    các cột gây rò rỉ nhãn/chỉ số thời gian. Đánh giá cả bản có `month` và bỏ `month` để
    phân biệt dịch chuyển mùa vụ với dịch chuyển phân phối thực (câu hỏi EDA 5).

    Tham số:
        sales_val_df: Bảng doanh số chứa định danh chuỗi và các cột ngày.
        calendar_df: Bảng lịch cung cấp thuộc tính thời gian, sự kiện và `SNAP`.
        prices_df: Bảng giá `sell_prices.csv`.
        recent_window: Cửa sổ ngày gần (mặc định `(1886, 1913)`).
        prior_window: Cửa sổ ngày trước đó (mặc định `(1830, 1885)`).
        sample_series: Số lượng chuỗi lấy mẫu ngẫu nhiên có kiểm soát `seed` (tùy chọn).
        seed: Hạt giống ngẫu nhiên đảm bảo kết quả tái lập.

    Trả về:
        Từ điển chứa `roc_auc`, `fold_aucs`, `top_features` (cả bản có và bỏ `month`),
        số dòng/chuỗi, tỷ lệ nhãn dương và danh sách cột bị loại trừ `excluded_cols`.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    p_start, p_end = int(prior_window[0]), int(prior_window[1])
    r_start, r_end = int(recent_window[0]), int(recent_window[1])
    if not (1 <= p_start <= p_end < r_start <= r_end <= STAGE2_MAX_VALID_DAY):
        raise ValueError(
            f"Invalid adversarial windows: prior={prior_window}, recent={recent_window}. "
            f"Expected 1 <= prior[0] <= prior[1] < recent[0] <= recent[1] <= {STAGE2_MAX_VALID_DAY}"
        )

    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=STAGE2_MAX_VALID_DAY)
    available_days = set(int(d) for d in d_nums.tolist())
    prior_days = [d for d in range(p_start, p_end + 1) if d in available_days]
    recent_days = [d for d in range(r_start, r_end + 1) if d in available_days]
    if not prior_days or not recent_days:
        raise ValueError(
            "Both prior_window and recent_window must overlap available days in sales_val_df"
        )

    if sample_series is not None:
        if int(sample_series) < 1:
            raise ValueError(f"sample_series must be >= 1, got {sample_series}")
        n_sample = min(int(sample_series), len(sales_val_df))
        sub_sales = (
            sales_val_df.sample(n=n_sample, random_state=seed)
            .sort_index(kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        sub_sales = sales_val_df.reset_index(drop=True)

    # Cắt giá đúng tới r_end để ngăn thông tin giá tương lai rò rỉ vào tập so sánh (L1.1)
    filtered_prices, _ = _filter_prices_to_valid_window(
        prices_df,
        calendar_df,
        valid_end_day=r_end,
        fallback_day=int(d_nums.max()),
    )

    window_days = prior_days + recent_days
    window_labels = np.array(
        [0] * len(prior_days) + [1] * len(recent_days),
        dtype=np.int8,
    )
    window_d_strs = [f"d_{d}" for d in window_days]

    cal_lookup = calendar_df.copy()
    cal_lookup["d_str"] = cal_lookup["d"].astype(str)
    cal_win = (
        pd.DataFrame({"d_str": window_d_strs})
        .merge(cal_lookup, on="d_str", how="left")
    )
    if cal_win["wm_yr_wk"].isna().any():
        raise ValueError("Some days in adversarial windows are missing from calendar_df")

    # Tính đặc trưng giá tuần nhân quả chỉ từ filtered_prices <= max_valid_wm_yr_wk
    sub_pairs = sub_sales[["store_id", "item_id"]].copy()
    sub_pairs["store_id"] = sub_pairs["store_id"].astype(str)
    sub_pairs["item_id"] = sub_pairs["item_id"].astype(str)
    sub_pairs["_series_idx"] = np.arange(len(sub_pairs), dtype=np.int32)

    pw = filtered_prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].copy()
    pw["store_id"] = pw["store_id"].astype(str)
    pw["item_id"] = pw["item_id"].astype(str)
    pw = pw.merge(sub_pairs, on=["store_id", "item_id"], how="inner")
    pw = pw.sort_values(["_series_idx", "wm_yr_wk"], kind="mergesort").reset_index(drop=True)

    n_series = len(sub_sales)
    first_wk_by_series = np.full(n_series, np.iinfo(np.int64).max, dtype=np.int64)
    if not pw.empty:
        min_wks = pw.groupby("_series_idx", sort=False)["wm_yr_wk"].min()
        first_wk_by_series[min_wks.index.to_numpy(dtype=np.int32)] = min_wks.to_numpy(
            dtype=np.int64
        )

        # Dùng expanding mean và shift(1) theo từng _series_idx để không rò rỉ giá chéo/tương lai
        grouped_p = pw["sell_price"].astype(np.float64).groupby(pw["_series_idx"], sort=False)
        hist_mean = grouped_p.expanding(min_periods=1).mean().reset_index(level=0, drop=True)
        prev_price = grouped_p.shift(1)
        pw["price_rel_to_hist"] = (
            pw["sell_price"].astype(np.float64) / hist_mean.replace(0.0, np.nan) - 1.0
        ).fillna(0.0)
        pw["price_momentum"] = (
            (pw["sell_price"].astype(np.float64) - prev_price)
            / prev_price.replace(0.0, np.nan)
        ).fillna(0.0)

    win_weeks = np.unique(cal_win["wm_yr_wk"].to_numpy(dtype=np.int64))
    week_to_idx = {int(wk): idx for idx, wk in enumerate(win_weeks)}
    n_win_weeks = len(win_weeks)

    price_mat = np.full((n_series, n_win_weeks), -1.0, dtype=np.float32)
    rel_mat = np.zeros((n_series, n_win_weeks), dtype=np.float32)
    mom_mat = np.zeros((n_series, n_win_weeks), dtype=np.float32)

    if not pw.empty:
        pw_win = pw[pw["wm_yr_wk"].isin(week_to_idx)]
        if not pw_win.empty:
            s_idx = pw_win["_series_idx"].to_numpy(dtype=np.int32)
            w_idx = pw_win["wm_yr_wk"].map(week_to_idx).to_numpy(dtype=np.int32)
            price_mat[s_idx, w_idx] = pw_win["sell_price"].to_numpy(dtype=np.float32)
            rel_mat[s_idx, w_idx] = pw_win["price_rel_to_hist"].to_numpy(dtype=np.float32)
            mom_mat[s_idx, w_idx] = pw_win["price_momentum"].to_numpy(dtype=np.float32)

    n_win_days = len(window_days)
    series_rep = np.repeat(np.arange(n_series, dtype=np.int32), n_win_days)
    day_tile = np.tile(np.arange(n_win_days, dtype=np.int32), n_series)
    day_wk_arr = cal_win["wm_yr_wk"].to_numpy(dtype=np.int64)
    day_wk_idx = np.array([week_to_idx[int(wk)] for wk in day_wk_arr], dtype=np.int32)

    wk_idx_expanded = day_wk_idx[day_tile]
    wk_val_expanded = day_wk_arr[day_tile]
    is_released = (wk_val_expanded >= first_wk_by_series[series_rep]).astype(np.int8)

    def _cat_from_series(col: str) -> pd.Categorical:
        """Nhân bản cột phân loại cấp chuỗi theo chỉ số `series_rep` để tiết kiệm RAM."""
        raw_cat = pd.Categorical(sub_sales[col].astype(str))
        return pd.Categorical.from_codes(raw_cat.codes[series_rep], categories=raw_cat.categories)

    def _cat_from_calendar(col: str) -> pd.Categorical:
        """Nhân bản cột phân loại cấp ngày theo chỉ số `day_tile` để tiết kiệm RAM."""
        if col in cal_win.columns:
            vals = cal_win[col].fillna("None").astype(str)
        else:
            vals = pd.Series(["None"] * n_win_days)
        raw_cat = pd.Categorical(vals)
        return pd.Categorical.from_codes(raw_cat.codes[day_tile], categories=raw_cat.categories)

    has_ev1 = (
        cal_win["event_name_1"].notna().to_numpy(dtype=np.int8)
        if "event_name_1" in cal_win.columns
        else np.zeros(n_win_days, dtype=np.int8)
    )
    has_ev2 = (
        cal_win["event_name_2"].notna().to_numpy(dtype=np.int8)
        if "event_name_2" in cal_win.columns
        else np.zeros(n_win_days, dtype=np.int8)
    )

    X = pd.DataFrame(
        {
            "wday": cal_win["wday"].to_numpy(dtype=np.int8)[day_tile],
            "month": cal_win["month"].to_numpy(dtype=np.int8)[day_tile],
            "snap_CA": cal_win["snap_CA"].to_numpy(dtype=np.int8)[day_tile],
            "snap_TX": cal_win["snap_TX"].to_numpy(dtype=np.int8)[day_tile],
            "snap_WI": cal_win["snap_WI"].to_numpy(dtype=np.int8)[day_tile],
            "has_event_1": has_ev1[day_tile],
            "has_event_2": has_ev2[day_tile],
            "event_name_1": _cat_from_calendar("event_name_1"),
            "event_type_1": _cat_from_calendar("event_type_1"),
            "event_name_2": _cat_from_calendar("event_name_2"),
            "event_type_2": _cat_from_calendar("event_type_2"),
            "item_id": _cat_from_series("item_id"),
            "dept_id": _cat_from_series("dept_id"),
            "cat_id": _cat_from_series("cat_id"),
            "store_id": _cat_from_series("store_id"),
            "state_id": _cat_from_series("state_id"),
            "sell_price": price_mat[series_rep, wk_idx_expanded],
            "is_released": is_released,
            "price_rel_to_hist": rel_mat[series_rep, wk_idx_expanded],
            "price_momentum": mom_mat[series_rep, wk_idx_expanded],
        }
    )
    y = window_labels[day_tile].astype(np.int8)

    # Chặn các cột mục tiêu và định danh thời gian để tránh mô hình gian lận tách 2 cửa sổ
    excluded_cols = [
        "sales",
        "d_num",
        "d",
        "date",
        "id",
        "wm_yr_wk",
        "year",
        "weeks_since_release",
        "is_recent_val",
    ]
    for excl in excluded_cols:
        assert excl not in X.columns

    def _fit_cv_auc(X_frame: pd.DataFrame) -> tuple[float, list[float], pd.DataFrame]:
        """Huấn luyện `LGBMClassifier` tất định qua `StratifiedKFold`, trả về OOF AUC."""
        min_class_count = int(np.bincount(y).min())
        n_splits = min(5, min_class_count)
        if n_splits < 2:
            raise ValueError("Insufficient samples per class for StratifiedKFold")

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(y), dtype=np.float64)
        fold_aucs: list[float] = []
        importances = np.zeros(X_frame.shape[1], dtype=np.float64)
        min_child = min(20, max(1, len(X_frame) // 10))

        for tr_idx, va_idx in skf.split(X_frame, y):
            # Cố định toàn bộ seed, force_col_wise và n_jobs=1 để tái lập đúng bit khi chấm điểm
            clf = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=31,
                max_bin=255,
                min_child_samples=min_child,
                random_state=seed,
                data_random_seed=seed,
                feature_fraction_seed=seed,
                bagging_seed=seed,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(X_frame.iloc[tr_idx], y[tr_idx])
            preds = clf.predict_proba(X_frame.iloc[va_idx])[:, 1]
            oof[va_idx] = preds
            fold_aucs.append(float(roc_auc_score(y[va_idx], preds)))
            importances += clf.feature_importances_.astype(np.float64) / n_splits

        overall_auc = float(roc_auc_score(y, oof))
        feat_df = (
            pd.DataFrame({"feature": list(X_frame.columns), "importance": importances})
            .sort_values("importance", ascending=False, kind="mergesort")
            .reset_index(drop=True)
        )
        return overall_auc, fold_aucs, feat_df

    roc_auc, fold_aucs, top_features = _fit_cv_auc(X)
    X_no_month = X.drop(columns=["month"])
    roc_auc_no_month, fold_aucs_no_month, top_features_no_month = _fit_cv_auc(X_no_month)

    return {
        "roc_auc": roc_auc,
        "fold_aucs": fold_aucs,
        "top_features": top_features,
        "roc_auc_no_month": roc_auc_no_month,
        "fold_aucs_no_month": fold_aucs_no_month,
        "top_features_no_month": top_features_no_month,
        "n_rows": int(len(X)),
        "n_series": int(n_series),
        "pos_rate": float(y.mean()),
        "excluded_cols": excluded_cols,
    }


def analyze_cv_seasonal_coverage(
    calendar_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    test_start_day: int = 1914,
    test_end_day: int = 1941,
) -> dict[str, Any]:
    """So sánh độ phủ biến lịch giữa `val` fold của CV và cửa sổ test `d_1914..d_1941`.

    Thực thi kiểm toán rò rỉ `L3.3` chỉ từ metadata `calendar.csv` và `folds.csv`
    (tuyệt đối không truy cập giá trị doanh số `sales`).

    Tham số:
        calendar_df: Bảng lịch chứa `d`, `month`, `wday`, `snap_*`, `event_type_1`.
        folds_df: Bảng chia CV thời gian đạt chuẩn `get_folds_schema()`.
        test_start_day: Ngày bắt đầu cửa sổ test (mặc định `1914`).
        test_end_day: Ngày kết thúc cửa sổ test (mặc định `1941`).

    Trả về:
        Từ điển gồm biên ngày, bảng độ phủ theo tháng/thứ/`SNAP`/sự kiện và danh sách
        tháng test được/chưa được phủ bởi các `fold` validation.
    """
    if test_start_day > test_end_day or test_start_day < 1:
        raise ValueError(
            f"Invalid test window ({test_start_day}, {test_end_day})"
        )
    get_folds_schema().validate(folds_df, lazy=True)

    cal = calendar_df.copy()
    cal["d_num"] = (
        cal["d"].astype(str).str.extract(r"^d_(\d+)$", expand=False).astype(float)
    )
    cal = cal.dropna(subset=["d_num"]).copy()
    cal["d_num"] = cal["d_num"].astype(int)

    # Chỉ dùng tập val fold (không chạm sales) để đánh giá độ phủ mùa vụ so với test (L3.3)
    val_folds = folds_df.loc[folds_df["split"] == "val", ["fold", "d_num"]].copy()
    if val_folds.empty:
        raise ValueError("folds_df contains no 'val' split rows")

    cv_cal = val_folds.merge(cal, on="d_num", how="inner")
    test_cal = cal.loc[
        (cal["d_num"] >= int(test_start_day)) & (cal["d_num"] <= int(test_end_day))
    ].copy()
    if test_cal.empty:
        raise ValueError(
            f"No calendar rows found for test window d_{test_start_day}..d_{test_end_day}"
        )

    cv_months = sorted(int(m) for m in cv_cal["month"].unique())
    test_months = sorted(int(m) for m in test_cal["month"].unique())
    covered_test_months = [m for m in test_months if m in cv_months]
    uncovered_test_months = [m for m in test_months if m not in cv_months]

    all_months = sorted(set(cv_months) | set(test_months))
    cv_month_cnt = cv_cal["month"].value_counts()
    test_month_cnt = test_cal["month"].value_counts()
    month_coverage_df = pd.DataFrame(
        {
            "month": all_months,
            "cv_val_days": [int(cv_month_cnt.get(m, 0)) for m in all_months],
            "cv_val_share": [float(cv_month_cnt.get(m, 0) / len(cv_cal)) for m in all_months],
            "test_days": [int(test_month_cnt.get(m, 0)) for m in all_months],
            "test_share": [float(test_month_cnt.get(m, 0) / len(test_cal)) for m in all_months],
        }
    )

    all_wdays = list(range(1, 8))
    cv_wday_cnt = cv_cal["wday"].value_counts()
    test_wday_cnt = test_cal["wday"].value_counts()
    wday_coverage_df = pd.DataFrame(
        {
            "wday": all_wdays,
            "cv_val_days": [int(cv_wday_cnt.get(w, 0)) for w in all_wdays],
            "cv_val_share": [float(cv_wday_cnt.get(w, 0) / len(cv_cal)) for w in all_wdays],
            "test_days": [int(test_wday_cnt.get(w, 0)) for w in all_wdays],
            "test_share": [float(test_wday_cnt.get(w, 0) / len(test_cal)) for w in all_wdays],
        }
    )

    snap_rows: list[dict[str, Any]] = []
    for col in ("snap_CA", "snap_TX", "snap_WI"):
        if col in cv_cal.columns and col in test_cal.columns:
            snap_rows.append(
                {
                    "covariate": col,
                    "cv_val_rate": float(cv_cal[col].mean()),
                    "test_rate": float(test_cal[col].mean()),
                    "abs_diff": float(abs(cv_cal[col].mean() - test_cal[col].mean())),
                }
            )
    snap_coverage_df = pd.DataFrame(snap_rows)

    cv_ev = (
        cv_cal["event_type_1"].fillna("No Event").astype(str)
        if "event_type_1" in cv_cal.columns
        else pd.Series(["No Event"] * len(cv_cal))
    )
    test_ev = (
        test_cal["event_type_1"].fillna("No Event").astype(str)
        if "event_type_1" in test_cal.columns
        else pd.Series(["No Event"] * len(test_cal))
    )
    all_ev = sorted(set(cv_ev.unique()) | set(test_ev.unique()))
    cv_ev_cnt = cv_ev.value_counts()
    test_ev_cnt = test_ev.value_counts()
    event_coverage_df = pd.DataFrame(
        {
            "event_type_1": all_ev,
            "cv_val_days": [int(cv_ev_cnt.get(ev, 0)) for ev in all_ev],
            "cv_val_share": [float(cv_ev_cnt.get(ev, 0) / len(cv_cal)) for ev in all_ev],
            "test_days": [int(test_ev_cnt.get(ev, 0)) for ev in all_ev],
            "test_share": [float(test_ev_cnt.get(ev, 0) / len(test_cal)) for ev in all_ev],
        }
    )

    return {
        "cv_val_day_range": (int(cv_cal["d_num"].min()), int(cv_cal["d_num"].max())),
        "test_day_range": (int(test_start_day), int(test_end_day)),
        "month_coverage_df": month_coverage_df,
        "wday_coverage_df": wday_coverage_df,
        "snap_coverage_df": snap_coverage_df,
        "event_coverage_df": event_coverage_df,
        "covered_test_months": covered_test_months,
        "uncovered_test_months": uncovered_test_months,
    }


def generate_stage2_eda_figures(
    eda_results: dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
) -> list[Path]:
    """Sinh 4 biểu đồ EDA tiếng Việt chuẩn 300 DPI lưu vào thư mục `figures_dir`.

    Tham số:
        eda_results: Từ điển chứa đủ 4 khóa `structural_zeros`, `sbc`, `hierarchy_calendar`
            và `adversarial`.
        figures_dir: Thư mục đầu ra cho các tệp PNG (tự tạo nếu chưa tồn tại).
        dpi: Độ phân giải ảnh xuất ra (mặc định `300`).

    Trả về:
        Danh sách đường dẫn `Path` tới 4 tệp ảnh PNG đã sinh.

    Ngoại lệ:
        ValueError: Nếu `eda_results` thiếu một trong 4 khóa bắt buộc.
    """
    required_keys = {"structural_zeros", "sbc", "hierarchy_calendar", "adversarial"}
    missing = sorted(required_keys - set(eda_results.keys()))
    if missing:
        raise ValueError(f"eda_results missing required top-level key(s): {missing}")

    import matplotlib

    # Bắt buộc backend Agg để vẽ biểu đồ ổn định trong môi trường không có giao diện đồ họa
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.titlesize": 13,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    sz = eda_results["structural_zeros"]
    sbc = eda_results["sbc"]
    hc = eda_results["hierarchy_calendar"]
    adv = eda_results["adversarial"]

    generated_paths: list[Path] = []

    # 1. Độ thưa dữ liệu (Zero-Inflation) & phân loại nhu cầu Syntetos-Boylan (SBC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    per_cat = sz["per_category"].sort_values("cat_id", kind="mergesort")
    cats = per_cat["cat_id"].astype(str).tolist()
    x = np.arange(len(cats))
    width = 0.25

    axes[0].bar(
        x - width,
        per_cat["overall_zero_rate"] * 100.0,
        width=width,
        label="Tổng tỷ lệ sales == 0 (%)",
        color="#4C72B0",
    )
    axes[0].bar(
        x,
        per_cat["structural_zero_rate"] * 100.0,
        width=width,
        label="Số 0 cấu trúc (chưa mở bán, %)",
        color="#DD8452",
    )
    axes[0].bar(
        x + width,
        per_cat["active_demand_zero_rate"] * 100.0,
        width=width,
        label="Số 0 nhu cầu thực (đang bán, %)",
        color="#55A868",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Tỷ lệ (%)")
    axes[0].set_xlabel("Ngành hàng (cat_id)")
    axes[0].set_title(
        "Phân rã tỷ lệ số 0 theo ngành hàng\n(Xanh lá: tỷ lệ có điều kiện trên ngày đã mở bán)",
        fontsize=10.5,
    )
    axes[0].set_ylim(0, 100)
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        fontsize=8.5,
        frameon=False,
    )

    by_cat_sbc = sbc["by_category_active"]
    row_sums = by_cat_sbc.sum(axis=1).replace(0, 1)
    by_cat_pct = by_cat_sbc.div(row_sums, axis=0) * 100.0
    sbc_colors = {
        "Smooth": "#4C72B0",
        "Erratic": "#8172B3",
        "Intermittent": "#55A868",
        "Lumpy": "#C44E52",
    }
    bottom = np.zeros(len(by_cat_pct))
    sbc_cats = by_cat_pct.index.astype(str).tolist()
    for cls in SBC_CLASSES:
        vals = by_cat_pct[cls].to_numpy(dtype=float)
        axes[1].bar(
            sbc_cats,
            vals,
            bottom=bottom,
            label=cls,
            color=sbc_colors[cls],
        )
        bottom += vals
    axes[1].set_ylabel("Tỷ trọng chuỗi (%)")
    axes[1].set_xlabel("Ngành hàng (cat_id)")
    axes[1].set_title("Phân loại Syntetos–Boylan\n(trên giai đoạn đã mở bán)", fontsize=10.5)
    axes[1].set_ylim(0, 102)
    axes[1].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
        fontsize=8.5,
        frameon=False,
    )

    fig.suptitle("Độ Thưa Dữ Liệu (Zero-Inflation) & Phân Loại Nhu Cầu SBC (d_1..d_1913)", y=0.98)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.94))
    p1 = out_dir / "eda_zero_inflation_sbc.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(p1)

    # 2. Cấu trúc phân cấp, mùa vụ theo lịch & hiệu ứng SNAP/sự kiện
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4))
    wday_df = hc["wday_profile"].sort_values("wday", kind="mergesort")
    wday_labels = (
        wday_df["weekday"].astype(str).tolist()
        if "weekday" in wday_df.columns
        else [f"T{int(w)}" for w in wday_df["wday"]]
    )
    wday_vals = wday_df["total_sales_mean"].to_numpy(dtype=float)
    axes[0, 0].plot(
        wday_labels,
        wday_vals,
        marker="o",
        linewidth=2,
        color="#4C72B0",
    )
    w_span = max(float(np.ptp(wday_vals)) if len(wday_vals) else 0.0, 1.0)
    axes[0, 0].set_ylim(
        float(np.min(wday_vals)) - 0.14 * w_span,
        float(np.max(wday_vals)) + 0.14 * w_span,
    )
    axes[0, 0].set_title("Doanh số trung bình theo ngày trong tuần (wday)")
    axes[0, 0].set_ylabel("Tổng đơn vị bán / ngày")
    axes[0, 0].tick_params(axis="x", rotation=22)

    month_df = hc["month_profile"].sort_values("month", kind="mergesort")
    m_nums = month_df["month"].astype(int).to_numpy()
    m_vals = month_df["total_sales_mean"].to_numpy(dtype=float)
    axes[0, 1].plot(
        m_nums,
        m_vals,
        marker="s",
        linewidth=2,
        color="#55A868",
    )
    m_min, m_max = float(np.min(m_vals)), float(np.max(m_vals))
    m_span = max(m_max - m_min, 1.0)
    axes[0, 1].set_ylim(m_min - 0.22 * m_span, m_max + 0.18 * m_span)
    axes[0, 1].set_xticks(m_nums)
    axes[0, 1].set_title(
        "Doanh số TB/ngày theo tháng (T1–T4 gồm 2016; từ T5 chỉ 2011–2015)",
        fontsize=10.5,
    )
    axes[0, 1].set_xlabel("Tháng")
    axes[0, 1].set_ylabel("Tổng đơn vị bán / ngày")
    if 5 in m_nums:
        m5_val = float(m_vals[np.where(m_nums == 5)[0][0]])
        axes[0, 1].annotate(
            "T5 thiếu 2016\n(cắt 24/04/2016)",
            xy=(5, m5_val),
            xytext=(5.45, m5_val + 0.10 * m_span),
            fontsize=8,
            color="#B22222",
            arrowprops={"arrowstyle": "->", "color": "#B22222", "lw": 1.0},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF5F5", "ec": "#C44E52", "lw": 0.8},
        )

    snap_df = hc["snap_lift_df"]
    if not snap_df.empty:
        sx = np.arange(len(snap_df))
        axes[1, 0].bar(
            sx - 0.18, snap_df["snap_off_mean"], width=0.36, label="Không SNAP", color="#8C8C8C"
        )
        axes[1, 0].bar(
            sx + 0.18, snap_df["snap_on_mean"], width=0.36, label="Có SNAP", color="#DD8452"
        )
        max_snap = float(
            max(snap_df["snap_off_mean"].max(), snap_df["snap_on_mean"].max(), 1.0)
        )
        axes[1, 0].set_ylim(0, max_snap * 1.18)
        for i, row in snap_df.reset_index(drop=True).iterrows():
            axes[1, 0].text(
                i + 0.18,
                row["snap_on_mean"] + max_snap * 0.02,
                f"+{row['lift_pct']:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        axes[1, 0].set_xticks(sx)
        axes[1, 0].set_xticklabels(snap_df["state_id"].astype(str))
        axes[1, 0].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[1, 0].set_title("Hiệu ứng ngày phát trợ cấp SNAP theo bang")
    axes[1, 0].set_ylabel("Doanh số trung bình / ngày")

    ev_df = hc["event_lift_df"].sort_values("lift_pct", ascending=True, kind="mergesort")
    ev_vals = ev_df["lift_pct"].to_numpy(dtype=float)
    colors_ev = ["#C44E52" if v < 0 else "#4C72B0" for v in ev_vals]
    axes[1, 1].barh(ev_df["event_type"].astype(str), ev_vals, color=colors_ev)
    axes[1, 1].axvline(0.0, color="black", linestyle="--", linewidth=1)
    ev_min, ev_max = float(min(ev_vals.min(), 0.0)), float(max(ev_vals.max(), 0.0))
    ev_span = max(ev_max - ev_min, 1.0)
    axes[1, 1].set_xlim(ev_min - 0.18 * ev_span, ev_max + 0.18 * ev_span)
    for idx_ev, val in enumerate(ev_vals):
        if val == 0.0:
            axes[1, 1].text(0.015 * ev_span, idx_ev, "0.0%", va="center", ha="left", fontsize=8)
        elif val > 0:
            axes[1, 1].text(
                val + 0.015 * ev_span, idx_ev, f"+{val:.1f}%", va="center", ha="left", fontsize=8
            )
        else:
            axes[1, 1].text(
                val - 0.015 * ev_span, idx_ev, f"{val:.1f}%", va="center", ha="right", fontsize=8
            )
    axes[1, 1].set_title("Mức thay đổi doanh số theo nhóm sự kiện (%)")
    axes[1, 1].set_xlabel("Chênh lệch so với ngày thường (%)")

    fig.suptitle(
        "Đặc Trưng Thời Gian, Trợ Cấp SNAP & Sự Kiện (Tổng 30.490 Chuỗi Đáy, d_1..d_1913)",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    p2 = out_dir / "eda_hierarchy_calendar_snap.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(p2)

    # 3. Số 0 cấu trúc theo bang & tóm tắt giá bán theo ngành hàng
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    per_state = sz["per_state"].sort_values("state_id", kind="mergesort")
    states = per_state["state_id"].astype(str).tolist()
    tot_s = per_state["total_cells"].replace(0, 1)
    struct_pct = per_state["structural_zero_cells"] / tot_s * 100.0
    demand_pct = per_state["demand_zero_cells"] / tot_s * 100.0
    nz_pct = per_state["nonzero_cells"] / tot_s * 100.0

    axes[0].bar(states, struct_pct, label="Số 0 cấu trúc (chưa mở bán)", color="#DD8452")
    axes[0].bar(
        states, demand_pct, bottom=struct_pct, label="Số 0 nhu cầu (đang mở bán)", color="#4C72B0"
    )
    axes[0].bar(
        states,
        nz_pct,
        bottom=struct_pct + demand_pct,
        label="Ngày có bán (> 0)",
        color="#55A868",
    )
    axes[0].set_ylim(0, 102)
    axes[0].set_ylabel("Tỷ trọng quan sát (%)")
    axes[0].set_xlabel("Bang (state_id)")
    axes[0].set_title("Tách số 0 cấu trúc vs số 0 nhu cầu theo bang")
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    price_df = hc["price_summary_df"].sort_values("cat_id", kind="mergesort")
    px = np.arange(len(price_df))
    ax_p = axes[1]
    ax_p.bar(
        px - 0.18,
        price_df["mean_price"],
        width=0.36,
        label="Giá TB ($)",
        color="#4C72B0",
    )
    ax_p.bar(
        px + 0.18,
        price_df["median_price"],
        width=0.36,
        label="Giá trung vị ($)",
        color="#8172B3",
    )
    max_price = float(max(price_df["mean_price"].max(), price_df["median_price"].max(), 1.0))
    ax_p.set_ylim(0, max_price * 1.18)
    ax_p.set_xticks(px)
    ax_p.set_xticklabels(price_df["cat_id"].astype(str))
    ax_p.set_ylabel("Giá bán lẻ ($ USD)")
    ax_p.set_xlabel("Ngành hàng (cat_id)")
    ax_p.set_title("Giá bán lẻ & tần suất đổi giá hàng tuần theo ngành hàng")

    ax_p2 = ax_p.twinx()
    wow_pct = (price_df["wow_change_rate"] * 100.0).to_numpy(dtype=float)
    max_rate = float(max(wow_pct.max() if len(wow_pct) else 0.0, 0.5))
    ax_p2.plot(
        px,
        wow_pct,
        color="#C44E52",
        marker="D",
        markersize=8,
        linestyle="none",
        label="Tỷ lệ đổi giá tuần (%)",
        zorder=5,
    )
    for i_p, rate_val in enumerate(wow_pct):
        ax_p2.text(
            i_p,
            rate_val + max_rate * 0.055,
            f"{rate_val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#B22222",
        )
    ax_p2.set_ylim(0, max_rate * 1.25)
    ax_p2.set_ylabel("Tỷ lệ đổi giá giữa 2 tuần (%)")
    ax_p2.grid(False)

    h1, l1 = ax_p.get_legend_handles_labels()
    h2, l2 = ax_p2.get_legend_handles_labels()
    ax_p.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        fontsize=8.5,
        frameon=False,
    )

    fig.suptitle("Phân Tích Số 0 Cấu Trúc (Structural Zeros) & Biến Động Giá Bán", y=0.98)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))
    p3 = out_dir / "eda_structural_zeros_and_prices.png"
    fig.savefig(p3, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(p3)

    # 4. ROC-AUC của Adversarial Validation & top đặc trưng dịch chuyển phân phối
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    folds_x = np.arange(1, len(adv["fold_aucs"]) + 1)
    axes[0].plot(
        folds_x,
        adv["fold_aucs"],
        marker="o",
        linewidth=2,
        color="#C44E52",
        label=f"Có month (OOF AUC = {adv['roc_auc']:.4f})",
    )
    axes[0].plot(
        folds_x,
        adv["fold_aucs_no_month"],
        marker="s",
        linewidth=2,
        color="#4C72B0",
        label=f"Bỏ month (OOF AUC = {adv['roc_auc_no_month']:.4f})",
    )
    axes[0].axhline(0.50, color="black", linestyle="--", linewidth=1, label="Ngẫu nhiên (0.50)")
    axes[0].set_xticks(folds_x)
    axes[0].set_ylim(0.45, 1.04)
    axes[0].set_xlabel("Fold StratifiedKFold")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("ROC-AUC đối kháng theo từng Fold")
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=8.5,
        frameon=False,
    )

    top_feat_df = adv["top_features_no_month"].head(10).iloc[::-1]
    imp_vals = top_feat_df["importance"].to_numpy(dtype=float)
    axes[1].barh(
        top_feat_df["feature"].astype(str),
        imp_vals,
        color="#4C72B0",
    )
    max_imp = float(max(imp_vals.max() if len(imp_vals) else 0.0, 1.0))
    axes[1].set_xlim(0, max_imp * 1.15)
    for idx_f, imp_val in enumerate(imp_vals):
        axes[1].text(
            imp_val + max_imp * 0.015,
            idx_f,
            f"{imp_val:.0f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    axes[1].set_xlabel("Số lần tách nhánh trung bình (Split Count)")
    axes[1].set_title("Top 10 đặc trưng dịch chuyển (phiên bản bỏ month)")

    fig.suptitle("Adversarial Validation: d_1886..d_1913 vs d_1830..d_1885", y=0.98)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))
    p4 = out_dir / "eda_adversarial_validation.png"
    fig.savefig(p4, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(p4)

    return generated_paths


def generate_temporal_folds_artifact(
    configs_dir: Path | None = None,
    output_path: Path | None = None,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
) -> Path:
    """Sinh và kiểm định tệp chia CV thời gian cố định `folds.csv` (hạng mục `T03`).

    Tiện ích độc lập sinh trực tiếp `data/processed/folds.csv` theo cấu hình `cv_temporal.yaml`
    trước hoặc song song với nút `prepare_dataset()` đã mở khóa ở Giai đoạn 3 (`T04`).

    Tham số:
        configs_dir: Thư mục chứa `cv_temporal.yaml` và `base.yaml` (tùy chọn).
        output_path: Đường dẫn ghi tệp `folds.csv` đầu ra (tùy chọn).
        valid_end_day: Ngày kết thúc hợp lệ (mặc định `STAGE2_MAX_VALID_DAY` = 1913).

    Trả về:
        Đường dẫn `Path` tới tệp `folds.csv` đã kiểm định và lưu.
    """
    end_day = _validate_valid_end_day(valid_end_day)
    paths = M5Paths.from_root()
    resolved_configs = Path(configs_dir) if configs_dir is not None else paths.configs_dir

    cv_yaml = resolved_configs / "cv_temporal.yaml"
    base_yaml = resolved_configs / "base.yaml"
    cfg = load_config(cv_yaml, base_path=base_yaml if base_yaml.is_file() else None)

    cv_cfg = cfg["cv"]
    folds_df = build_temporal_folds(
        day_indices=list(range(1, end_day + 1)),
        n_splits=int(cv_cfg["n_splits"]),
        horizon=int(cv_cfg["horizon"]),
        embargo_days=int(cv_cfg["embargo_days"]),
        mode=cv_cfg["mode"],
        rolling_window_days=cv_cfg.get("rolling_window_days"),
    )
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else paths.processed_data_dir / str(cv_cfg.get("folds_filename", "folds.csv"))
    )
    return save_folds(folds_df, resolved_output)


def validate_locked_folds_frame(
    folds_df: pd.DataFrame,
    valid_end_day: int = STAGE2_MAX_VALID_DAY,
    embargo_days: int = 0,
) -> pd.DataFrame:
    """Kiểm định tính hợp lệ schema và bất biến chống rò rỉ trên bảng `folds.csv` đã khóa.

    Kiểm tra đầy đủ hợp đồng Pandera, biên niêm phong `L1.1` (`max(d_num) <= valid_end_day`),
    không trùng lặp cặp `(fold, d_num)` (`L1.4`), thứ tự nhân quả `L3.1`
    (`max(train_d) + embargo_days < min(val_d)`), các khối validation không giao nhau (`L3.2`)
    và có độ dài chân trời đồng nhất giữa mọi fold.

    Tham số:
        folds_df: Bảng chia `fold` đọc từ `data/processed/folds.csv`.
        valid_end_day: Ngày cuối hợp lệ tối đa (`<= 1913`).
        embargo_days: Khoảng đệm tối thiểu giữa ngày cuối Train và ngày đầu Val (`>= 0`).

    Trả về:
        Bảng `folds_df` đã kiểm định hợp lệ theo schema `Pandera`.

    Ngoại lệ:
        ValueError: Nếu phát hiện vi phạm `L1.1`, `L1.4`, `L3.1`, `L3.2`, lệch chân trời
            validation hoặc `fold` thiếu train/val.
    """
    end_day = _validate_valid_end_day(valid_end_day)
    if int(embargo_days) < 0:
        raise ValueError(f"embargo_days must be >= 0, got {embargo_days}")
    embargo = int(embargo_days)

    validated = get_folds_schema().validate(folds_df)
    if validated.empty:
        raise ValueError("folds.csv must not be empty")

    # Chống rò rỉ L1.4: mỗi ngày `d_num` không được lặp lại trong cùng `(fold, split)`.
    # (Trùng ngày giữa `train` và `val` trong cùng fold sẽ bị chặn bởi kiểm tra `L3.1` bên dưới.)
    if validated.duplicated(subset=["fold", "split", "d_num"]).any():
        raise ValueError(
            "L1.4 duplicate (fold, split, d_num) entries detected in folds.csv"
        )

    max_d = int(validated["d_num"].max())
    if max_d > end_day:
        raise ValueError(
            f"L1.1 anti-leakage violation in folds.csv: max d_num={max_d} > "
            f"valid_end_day={end_day}"
        )

    seen_val_days: set[int] = set()
    expected_val_len: int | None = None
    for fold_id, sub in validated.groupby("fold", sort=True):
        # Dùng `mergesort` để đảm bảo thứ tự sắp xếp tất định tuyệt đối.
        train_days = np.sort(
            sub.loc[sub["split"] == "train", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        val_days = np.sort(
            sub.loc[sub["split"] == "val", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        if len(train_days) < 2 or len(val_days) < 1:
            raise ValueError(
                f"Fold {int(fold_id)} must contain >= 2 train days and >= 1 val day; "
                f"got train={len(train_days)}, val={len(val_days)}"
            )
        if expected_val_len is None:
            expected_val_len = int(len(val_days))
        elif len(val_days) != expected_val_len:
            raise ValueError(
                f"Inconsistent validation horizon in fold {int(fold_id)}: "
                f"got {len(val_days)} days, expected {expected_val_len}"
            )
        if int(train_days.max()) + embargo >= int(val_days.min()):
            raise ValueError(
                f"L3.1 temporal leakage in fold {int(fold_id)}: "
                f"max(train_d)={int(train_days.max())} + embargo={embargo} "
                f">= min(val_d)={int(val_days.min())}"
            )
        val_set = {int(d) for d in val_days}
        if not seen_val_days.isdisjoint(val_set):
            raise ValueError(
                f"L3.2 cross-fold overlap detected in fold {int(fold_id)} validation window"
            )
        seen_val_days.update(val_set)

    return validated


def prepare_dataset(
    paths: M5Paths | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Điểm vào chuẩn bị dữ liệu Giai đoạn 3: kiểm định bảng thô và khóa cứng `folds.csv`.

    Nạp 3 bảng hợp lệ qua `load_stage2_raw_tables(..., valid_end_day <= 1913)` mà tuyệt đối
    không mở `sales_train_evaluation.csv` (`L1.1`). Hợp nhất sâu `base.yaml` +
    `cv_temporal.yaml` + `config` truyền vào. Nếu `data/processed/folds.csv` đã tồn tại
    (tệp đã khóa từ TV1 ở `T03`), hàm chỉ đọc & kiểm định chống rò rỉ mà không ghi đè; ngược
    lại sẽ sinh mới từ cấu hình `cv`.

    Tham số:
        paths: Đối tượng đường dẫn dự án `M5Paths` (tùy chọn).
        config: Từ điển cấu hình ghi đè tùy chọn (được gộp sâu lên `base` + `cv_temporal`).

    Trả về:
        Từ điển tóm tắt gồm `folds_path`, `folds_created`, `valid_end_day`, `n_series`,
        `n_days`, `n_folds`, `n_calendar_rows`, `n_price_rows`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _load_layered_config(
        resolved_paths,
        extra_filenames=("cv_temporal.yaml",),
        override=config,
    )

    end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=resolved_paths.raw_data_dir,
        valid_end_day=end_day,
    )

    cv_cfg = cfg.get("cv", {})
    embargo_days = int(cv_cfg.get("embargo_days", 0))
    folds_filename = str(cv_cfg.get("folds_filename", "folds.csv"))
    folds_path = resolved_paths.processed_data_dir / folds_filename

    if folds_path.is_file():
        # Giữ nguyên tệp folds.csv đã khóa của TV1, chỉ xác thực hợp đồng & chống rò rỉ.
        folds_df = validate_locked_folds_frame(
            pd.read_csv(folds_path),
            valid_end_day=end_day,
            embargo_days=embargo_days,
        )
        folds_created = False
    else:
        folds_df = build_temporal_folds(
            day_indices=list(range(1, end_day + 1)),
            n_splits=int(cv_cfg.get("n_splits", 5)),
            horizon=int(cv_cfg.get("horizon", M5_FORECAST_HORIZON)),
            embargo_days=embargo_days,
            mode=cv_cfg.get("mode", "expanding"),
            rolling_window_days=cv_cfg.get("rolling_window_days"),
        )
        save_folds(folds_df, folds_path)
        folds_df = validate_locked_folds_frame(
            folds_df,
            valid_end_day=end_day,
            embargo_days=embargo_days,
        )
        folds_created = True

    return {
        "folds_path": folds_path,
        "folds_created": folds_created,
        "valid_end_day": int(end_day),
        "n_series": int(len(sales_val_df)),
        "n_days": int(end_day),
        "n_folds": int(folds_df["fold"].nunique()),
        "n_calendar_rows": int(len(calendar_df)),
        "n_price_rows": int(len(prices_df)),
    }


if __name__ == "__main__":
    prepare_dataset()

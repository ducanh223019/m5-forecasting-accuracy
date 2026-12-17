"""Pipeline ETL bằng Polars chuyển đổi dữ liệu CSV thô M5 sang các tệp Parquet phân vùng theo cửa hàng."""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from m5_forecasting.config import get_repo_root, load_yaml
from m5_forecasting.day1_probe import (
    CALENDAR_FILENAME,
    SALES_FILENAME,
    SALES_ID_COLUMNS,
    SELL_PRICES_FILENAME,
)

EVENT_NONE_TOKEN = "__NONE__"
EVENT_COLUMNS: tuple[str, ...] = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
ID_CAT_COLUMNS: tuple[str, ...] = ("item_id", "dept_id", "cat_id", "store_id", "state_id")

BASE_SCHEMA_COLUMNS: list[str] = [
    "id",
    "item_id_code",
    "dept_id_code",
    "cat_id_code",
    "store_id_code",
    "state_id_code",
    "d",
    "wm_yr_wk",
    "release_wm_yr_wk",
    "wday",
    "month",
    "year",
    "event_name_1_code",
    "event_type_1_code",
    "event_name_2_code",
    "event_type_2_code",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "snap_active",
    "sales",
    "sell_price",
]


def get_store_parquet_path(base_by_store_dir: Path, store_id: str) -> Path:
    """Trả về đường dẫn Parquet chuẩn cho một phân vùng cửa hàng."""
    return Path(base_by_store_dir) / f"{store_id}.parquet"


def _sorted_unique_strings(df: pl.DataFrame, col: str) -> list[str]:
    values = df.get_column(col).drop_nulls().cast(pl.String).unique().to_list()
    return sorted(str(v) for v in values)


def build_category_maps(sales_df: pl.DataFrame, calendar_df: pl.DataFrame) -> dict[str, Any]:
    """Xây dựng bảng ánh xạ mã nguyên xác định cho tất cả cửa hàng và sự kiện lịch."""
    maps: dict[str, Any] = {}
    for col in ID_CAT_COLUMNS:
        unique_vals = _sorted_unique_strings(sales_df, col)
        maps[col] = {val: idx for idx, val in enumerate(unique_vals)}

    for col in EVENT_COLUMNS:
        raw_vals = calendar_df.get_column(col).drop_nulls().cast(pl.String).unique().to_list()
        clean_vals = sorted(str(v) for v in raw_vals if str(v) not in ("", "NA", EVENT_NONE_TOKEN))
        col_map: dict[str, int] = {EVENT_NONE_TOKEN: 0}
        for idx, val in enumerate(clean_vals, start=1):
            col_map[val] = idx
        maps[col] = col_map

    d_nums = [int(c[2:]) for c in sales_df.columns if c.startswith("d_") and c[2:].isdigit()]
    max_d = max(d_nums, default=0)
    maps["meta"] = {
        "schema_version": 1,
        "stores": sorted(maps["store_id"].keys()),
        "max_d": int(max_d),
    }
    return maps


def save_category_maps(category_maps: dict[str, Any], path: Path) -> Path:
    """Lưu tệp category_maps.json xuống đĩa."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(category_maps, indent=2, sort_keys=False), encoding="utf-8")
    return out_path


def load_category_maps(path: Path) -> dict[str, Any]:
    """Nạp tệp category_maps.json từ đĩa."""
    in_path = Path(path)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Kỳ vọng đối tượng JSON trong {in_path}")
    return data


def _resolve_store_order(present_stores: Sequence[str]) -> list[str]:
    present_set = set(present_stores)
    canonical: list[str] = []
    try:
        cfg = load_yaml(get_repo_root() / "configs" / "project.yaml")
        raw_stores = cfg.get("stores", [])
        if isinstance(raw_stores, list):
            canonical = [str(s) for s in raw_stores]
    except OSError:
        canonical = []

    ordered = [s for s in canonical if s in present_set]
    remaining = sorted(present_set - set(ordered))
    return ordered + remaining


def _encode_calendar(calendar_df: pl.DataFrame, category_maps: dict[str, Any]) -> pl.DataFrame:
    exprs: list[pl.Expr] = [
        pl.col("d").cast(pl.String).str.strip_prefix("d_").cast(pl.Int16).alias("d"),
        pl.col("wm_yr_wk").cast(pl.Int16).alias("wm_yr_wk"),
        pl.col("wday").cast(pl.Int8).alias("wday"),
        pl.col("month").cast(pl.Int8).alias("month"),
        pl.col("year").cast(pl.Int16).alias("year"),
        pl.col("snap_CA").cast(pl.Int8).alias("snap_CA"),
        pl.col("snap_TX").cast(pl.Int8).alias("snap_TX"),
        pl.col("snap_WI").cast(pl.Int8).alias("snap_WI"),
    ]
    for col in EVENT_COLUMNS:
        mapping: dict[str, int] = {str(k): int(v) for k, v in category_maps[col].items()}
        normalized = (
            pl.when(
                pl.col(col).is_null()
                | pl.col(col).cast(pl.String).is_in(["", "NA", EVENT_NONE_TOKEN])
            )
            .then(pl.lit(EVENT_NONE_TOKEN))
            .otherwise(pl.col(col).cast(pl.String))
        )
        exprs.append(
            normalized.replace_strict(mapping, default=0, return_dtype=pl.Int8).alias(f"{col}_code")
        )
    return calendar_df.select(exprs)


def _assert_no_forbidden_dtypes(df: pl.DataFrame) -> None:
    allowed_dtypes = {
        pl.String,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.Float32,
        pl.Float64,
    }
    for col_name, dtype in df.schema.items():
        if dtype not in allowed_dtypes:
            raise TypeError(f"Cột {col_name!r} có kiểu dữ liệu không được phép: {dtype!r}")


def prepare_base_by_store(
    data_raw_dir: Path,
    data_processed_dir: Path,
    stores: Sequence[str] | None = None,
    category_maps_path: Path | None = None,
    reuse_category_maps: bool = False,
    audit: bool = False,
) -> dict[str, Any]:
    """Chuyển đổi các tệp CSV thô M5 thành các tệp Polars Parquet phân vùng theo cửa hàng bằng .unpivot()."""
    raw_dir = Path(data_raw_dir)
    processed_dir = Path(data_processed_dir)
    base_by_store_dir = processed_dir / "base_by_store"
    base_by_store_dir.mkdir(parents=True, exist_ok=True)

    sales_path = raw_dir / SALES_FILENAME
    calendar_path = raw_dir / CALENDAR_FILENAME
    prices_path = raw_dir / SELL_PRICES_FILENAME

    for required in (sales_path, calendar_path, prices_path):
        if not required.is_file():
            raise FileNotFoundError(f"Thiếu tệp dữ liệu thô bắt buộc: {required}")

    maps_path = (
        Path(category_maps_path)
        if category_maps_path is not None
        else (processed_dir / "category_maps.json")
    )

    calendar_df = pl.read_csv(calendar_path, null_values=["NA", ""])
    sales_header = pl.read_csv(sales_path, n_rows=0).columns
    d_cols = [c for c in sales_header if c.startswith("d_") and c[2:].isdigit()]
    if not d_cols:
        raise ValueError(f"Không tìm thấy cột ngày 'd_*' nào trong {sales_path}")

    # Xây dựng hoặc nạp category_maps toàn cục TRƯỚC khi lọc theo các cửa hàng mục tiêu.
    sales_id_df = pl.read_csv(sales_path, columns=SALES_ID_COLUMNS)
    if reuse_category_maps and maps_path.is_file():
        category_maps = load_category_maps(maps_path)
    else:
        max_d_col = max(d_cols, key=lambda c: int(c[2:]))
        schema_stub = sales_id_df.with_columns(pl.lit(0, dtype=pl.Int8).alias(max_d_col))
        category_maps = build_category_maps(schema_stub, calendar_df)
        save_category_maps(category_maps, maps_path)

    present_stores = _sorted_unique_strings(sales_id_df, "store_id")
    if stores is None:
        target_stores = _resolve_store_order(present_stores)
    else:
        target_stores = [str(s) for s in stores]
        missing_stores = [s for s in target_stores if s not in set(present_stores)]
        if missing_stores:
            raise ValueError(
                f"Các cửa hàng được yêu cầu không tồn tại trong {sales_path}: {missing_stores}"
            )

    del sales_id_df

    cal_encoded = _encode_calendar(calendar_df, category_maps)
    del calendar_df

    prices_all = (
        pl.scan_csv(prices_path)
        .filter(pl.col("store_id").is_in(target_stores))
        .select(
            [
                pl.col("store_id").cast(pl.String),
                pl.col("item_id").cast(pl.String),
                pl.col("wm_yr_wk").cast(pl.Int16),
                pl.col("sell_price").cast(pl.Float32),
            ]
        )
        .collect()
    )
    release_all = (
        prices_all.filter(pl.col("sell_price").is_not_null())
        .group_by(["store_id", "item_id"])
        .agg(pl.col("wm_yr_wk").min().cast(pl.Int16).alias("release_wm_yr_wk"))
    )

    item_map = {str(k): int(v) for k, v in category_maps["item_id"].items()}
    dept_map = {str(k): int(v) for k, v in category_maps["dept_id"].items()}
    cat_map = {str(k): int(v) for k, v in category_maps["cat_id"].items()}
    store_map = {str(k): int(v) for k, v in category_maps["store_id"].items()}
    state_map = {str(k): int(v) for k, v in category_maps["state_id"].items()}

    stores_written: list[str] = []
    parquet_paths: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    raw_rows_before_trim = 0
    total_rows = 0
    zero_sales_when_null_price = True

    for store_id in target_stores:
        store_sales = pl.scan_csv(sales_path).filter(pl.col("store_id") == store_id).collect()
        long_df = store_sales.unpivot(
            index=SALES_ID_COLUMNS,
            on=d_cols,
            variable_name="d_str",
            value_name="sales",
        )
        del store_sales

        raw_rows_before_trim += int(long_df.height)

        long_df = long_df.with_columns(
            [
                pl.col("d_str").str.strip_prefix("d_").cast(pl.Int16).alias("d"),
                pl.col("sales").cast(pl.Float32).alias("sales"),
            ]
        ).drop("d_str")

        store_prices = prices_all.filter(pl.col("store_id") == store_id)
        store_release = release_all.filter(pl.col("store_id") == store_id)

        joined_df = (
            long_df.join(cal_encoded, on="d", how="left")
            .join(store_prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
            .join(store_release, on=["store_id", "item_id"], how="left")
        )
        del long_df

        if audit or zero_sales_when_null_price:
            null_price_df = joined_df.filter(pl.col("sell_price").is_null())
            if null_price_df.height > 0:
                all_zero = bool(null_price_df.select((pl.col("sales") == 0.0).all()).item())
                if not all_zero:
                    zero_sales_when_null_price = False

        trimmed_df = joined_df.filter(pl.col("wm_yr_wk") >= pl.col("release_wm_yr_wk"))
        del joined_df

        encoded_df = (
            trimmed_df.with_columns(
                [
                    pl.col("id").cast(pl.String),
                    pl.col("item_id")
                    .cast(pl.String)
                    .replace_strict(item_map, return_dtype=pl.Int16)
                    .alias("item_id_code"),
                    pl.col("dept_id")
                    .cast(pl.String)
                    .replace_strict(dept_map, return_dtype=pl.Int8)
                    .alias("dept_id_code"),
                    pl.col("cat_id")
                    .cast(pl.String)
                    .replace_strict(cat_map, return_dtype=pl.Int8)
                    .alias("cat_id_code"),
                    pl.col("store_id")
                    .cast(pl.String)
                    .replace_strict(store_map, return_dtype=pl.Int8)
                    .alias("store_id_code"),
                    pl.col("state_id")
                    .cast(pl.String)
                    .replace_strict(state_map, return_dtype=pl.Int8)
                    .alias("state_id_code"),
                    pl.when(pl.col("state_id") == "CA")
                    .then(pl.col("snap_CA"))
                    .when(pl.col("state_id") == "TX")
                    .then(pl.col("snap_TX"))
                    .otherwise(pl.col("snap_WI"))
                    .cast(pl.Int8)
                    .alias("snap_active"),
                ]
            )
            .select(BASE_SCHEMA_COLUMNS)
            .sort(["item_id_code", "d"])
        )
        del trimmed_df

        _assert_no_forbidden_dtypes(encoded_df)
        out_path = get_store_parquet_path(base_by_store_dir, store_id)
        encoded_df.write_parquet(out_path)

        n_rows = int(encoded_df.height)
        stores_written.append(store_id)
        parquet_paths[store_id] = str(out_path)
        row_counts[store_id] = n_rows
        total_rows += n_rows

        del encoded_df
        gc.collect()

    return {
        "stores_written": stores_written,
        "parquet_paths": parquet_paths,
        "category_maps_path": str(maps_path),
        "row_counts": row_counts,
        "raw_rows_before_trim": raw_rows_before_trim,
        "total_rows": total_rows,
        "pre_release_rows_dropped": raw_rows_before_trim - total_rows,
        "zero_sales_when_null_price": zero_sales_when_null_price,
    }

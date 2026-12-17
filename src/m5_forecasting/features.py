"""Tạo đặc trưng nhân quả trực tiếp (on-the-fly) bằng Polars (FeatureContract v1, ADR-002/003)."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28, 56)
CORE_CAT_COLS: tuple[str, ...] = (
    "item_id_code",
    "dept_id_code",
    "cat_id_code",
    "wday",
    "month",
)
EVENT_CAT_COLS: tuple[str, ...] = (
    "event_name_1_code",
    "event_type_1_code",
    "snap_active",
)
PRICE_FEATURE_COLS: tuple[str, ...] = (
    "sell_price",
    "price_expanding_max",
    "price_expanding_min",
    "price_expanding_mean",
    "price_expanding_std",
    "price_norm_expanding",
    "price_momentum_4w",
    "price_momentum_52w",
    "price_change_1w",
)
ENC_FEATURE_COLS: tuple[str, ...] = (
    "enc_item_mean",
    "enc_item_std",
    "enc_dept_mean",
    "enc_cat_mean",
    "enc_item_wday_mean",
)
SPARSITY_FEATURE_COLS: tuple[str, ...] = (
    "zero_rate_28",
    "zero_rate_56",
    "weeks_since_release",
)
DEFAULT_ABLATION_FLAGS: dict[str, bool] = {
    "use_lags": True,
    "use_rolling": True,
    "use_calendar_events": True,
    "use_price": True,
    "use_enc": True,
    "use_sparsity": True,
}
VALID_FEATURE_SETS: frozenset[str] = frozenset({"full", "minimal"})
ALLOWED_FEATURE_DTYPES: frozenset[pl.DataType] = frozenset(
    {pl.Int8, pl.Int16, pl.Int32, pl.Float32}
)


def _polars_version_tuple() -> tuple[int, int]:
    parts = pl.__version__.split(".")
    major = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 1
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return (major, minor)


def _rolling_kwargs(window_size: int) -> dict[str, int]:
    if _polars_version_tuple() >= (1, 21):
        return {"window_size": window_size, "min_samples": 1}
    return {"window_size": window_size, "min_periods": 1}


def _compute_lag_list(horizon_shift: int) -> list[int]:
    if horizon_shift == 28:
        return [28, 29, 30, 35, 42, 56, 364]
    candidates = (
        horizon_shift,
        horizon_shift + 1,
        horizon_shift + 2,
        horizon_shift + 7,
        horizon_shift + 14,
        horizon_shift + 28,
        364,
    )
    return sorted({lag for lag in candidates if lag >= horizon_shift and lag != 365})


def _is_forbidden_categorical_or_float16(dtype: pl.DataType) -> tuple[bool, bool]:
    is_cat = (
        dtype == pl.Categorical
        or isinstance(dtype, pl.Categorical)
        or dtype == pl.Enum
        or isinstance(dtype, pl.Enum)
    )
    is_f16 = dtype == pl.Float16 or isinstance(dtype, pl.Float16)
    return is_cat, is_f16


def validate_feature_frame(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> None:
    """Kiểm tra lược đồ FeatureContract v1, bảo đảm không có pl.Categorical và không có pl.Float16."""
    for col_name, dtype in df.schema.items():
        is_cat, is_f16 = _is_forbidden_categorical_or_float16(dtype)
        if is_cat:
            raise TypeError(
                f"Cột {col_name!r} dùng kiểu bị cấm pl.Categorical/Enum ({dtype!r}); "
                "hãy sử dụng mã nguyên Int8/Int16 trước khi đưa vào LightGBM Dataset"
            )
        if is_f16:
            raise TypeError(
                f"Cột {col_name!r} dùng kiểu bị cấm pl.Float16 ({dtype!r}); hãy dùng Float32"
            )

    if "lag_365" in feature_cols or "lag_365" in df.schema:
        raise ValueError(
            "Phát hiện đặc trưng bị cấm 'lag_365'; hãy dùng 'lag_364' để khớp thứ trong tuần"
        )

    missing_features = [c for c in feature_cols if c not in df.schema]
    if missing_features:
        raise ValueError(f"Thiếu các cột đặc trưng trong DataFrame: {missing_features}")

    missing_cats = [c for c in cat_cols if c not in df.schema]
    if missing_cats:
        raise ValueError(f"Thiếu các cột phân loại (categorical) trong DataFrame: {missing_cats}")

    if not set(cat_cols).issubset(set(feature_cols)):
        extra_cats = sorted(set(cat_cols) - set(feature_cols))
        raise ValueError(f"cat_cols phải là tập con của feature_cols; các cột thừa: {extra_cats}")

    for col in feature_cols:
        dtype = df.schema[col]
        if dtype not in ALLOWED_FEATURE_DTYPES:
            raise TypeError(f"Cột đặc trưng {col!r} có kiểu dữ liệu không được phép: {dtype!r}")

    for col in cat_cols:
        dtype = df.schema[col]
        if dtype not in (pl.Int8, pl.Int16):
            raise TypeError(f"Cột phân loại {col!r} phải có kiểu Int8/Int16, nhận được {dtype!r}")


def build_store_features(
    base_df: pl.DataFrame,
    cutoff_d: int,
    horizon_shift: int = 28,
    ablation_flags: dict[str, bool] | None = None,
    feature_set: str = "full",
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Xây dựng các đặc trưng nhân quả cấp cửa hàng đến cutoff_d + 28 mà không rò rỉ dữ liệu tương lai."""
    if horizon_shift < 1:
        raise ValueError(f"horizon_shift phải >= 1, nhận được {horizon_shift}")
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"feature_set không hợp lệ {feature_set!r}; kỳ vọng một trong {sorted(VALID_FEATURE_SETS)}"
        )

    flags = dict(ablation_flags or {})
    use_lags = bool(flags.get("use_lags", True))
    use_rolling = bool(flags.get("use_rolling", True))
    if feature_set == "minimal":
        use_calendar_events = False
        use_price = False
        use_enc = False
        use_sparsity = False
    else:
        use_calendar_events = bool(flags.get("use_calendar_events", True))
        use_price = bool(flags.get("use_price", True))
        use_enc = bool(flags.get("use_enc", True))
        use_sparsity = bool(flags.get("use_sparsity", True))

    # Sắp xếp xác định và cắt nghiêm ngặt theo cửa sổ cutoff TRƯỚC mọi phép tính giá/mã hóa.
    df = base_df.filter(pl.col("d") <= cutoff_d + 28).sort(["item_id_code", "d"])

    # Che (mask) doanh số nghiêm ngặt tại d <= cutoff_d trước khi tính lag, rolling, encoding và độ thưa.
    df = df.with_columns(
        pl.when(pl.col("d") <= cutoff_d)
        .then(pl.col("sales").cast(pl.Float32))
        .otherwise(None)
        .alias("_sales_causal")
    )

    # Nhóm 1 — Các đặc trưng trễ doanh số (Float32, lag >= horizon_shift, cấm lag_365).
    lag_cols: list[str] = []
    lag_and_shift_exprs: list[pl.Expr] = [
        pl.col("_sales_causal")
        .shift(horizon_shift)
        .over("item_id_code")
        .cast(pl.Float32)
        .alias("_shifted_sales"),
    ]
    if use_lags:
        lags = _compute_lag_list(horizon_shift)
        lag_cols = [f"lag_{lag}" for lag in lags]
        lag_and_shift_exprs.extend(
            pl.col("_sales_causal")
            .shift(lag)
            .over("item_id_code")
            .cast(pl.Float32)
            .alias(f"lag_{lag}")
            for lag in lags
        )
    df = df.with_columns(lag_and_shift_exprs)

    # Nhóm 2 — Thống kê trượt đã dịch chuyển và tỷ số ngắn/dài hạn (Float32).
    roll_cols: list[str] = []
    if use_rolling:
        roll_exprs: list[pl.Expr] = []
        for window in ROLLING_WINDOWS:
            mean_col = f"roll_mean_{window}"
            std_col = f"roll_std_{window}"
            roll_cols.extend([mean_col, std_col])
            rkw = _rolling_kwargs(window)
            roll_exprs.append(
                pl.col("_shifted_sales")
                .rolling_mean(**rkw)
                .over("item_id_code")
                .cast(pl.Float32)
                .alias(mean_col)
            )
            roll_exprs.append(
                pl.col("_shifted_sales")
                .rolling_std(**rkw)
                .over("item_id_code")
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias(std_col)
            )
        df = df.with_columns(roll_exprs).with_columns(
            pl.when(pl.col("roll_mean_28").is_not_null() & (pl.col("roll_mean_28") > 0.0))
            .then(pl.col("roll_mean_7") / pl.col("roll_mean_28"))
            .otherwise(0.0)
            .fill_nan(0.0)
            .fill_null(0.0)
            .cast(pl.Float32)
            .alias("roll_mean_ratio_7_28")
        )
        roll_cols.append("roll_mean_ratio_7_28")

    # Nhóm 3 — Lịch, SNAP và sự kiện.
    if "date" in df.columns:
        if df.schema["date"] == pl.Date:
            date_expr = pl.col("date")
        else:
            date_expr = pl.col("date").cast(pl.String).str.to_date()
    else:
        date_expr = pl.date(2011, 1, 29) + pl.duration(days=pl.col("d").cast(pl.Int64) - 1)

    dom_expr = date_expr.dt.day().cast(pl.Int8).alias("day_of_month")
    woy_expr = date_expr.dt.week().cast(pl.Int8).alias("week_of_year")

    df = df.with_columns(
        [
            pl.col("item_id_code").cast(pl.Int16),
            pl.col("dept_id_code").cast(pl.Int8),
            pl.col("cat_id_code").cast(pl.Int8),
            pl.col("wday").cast(pl.Int8),
            pl.col("month").cast(pl.Int8),
            pl.col("wday").is_in([1, 2]).cast(pl.Int8).alias("is_weekend"),
            dom_expr,
            woy_expr,
        ]
    ).with_columns(
        ((pl.col("month") == 12) & (pl.col("day_of_month") == 25))
        .cast(pl.Int8)
        .alias("is_christmas")
    )

    cat_cols: list[str] = list(CORE_CAT_COLS)
    calendar_num_cols: list[str] = ["is_weekend", "day_of_month", "week_of_year", "is_christmas"]

    if use_calendar_events:
        event_exprs: list[pl.Expr] = [
            pl.col("event_name_1_code").fill_null(0).cast(pl.Int8).alias("event_name_1_code"),
            pl.col("event_type_1_code").fill_null(0).cast(pl.Int8).alias("event_type_1_code"),
            pl.col("snap_active").fill_null(0).cast(pl.Int8).alias("snap_active"),
            (pl.col("event_name_1_code").fill_null(0) > 0).cast(pl.Int8).alias("has_event"),
        ]
        cat_cols.extend(EVENT_CAT_COLS)
        calendar_num_cols.append("has_event")
        if "event_name_2_code" in df.columns:
            event_exprs.append(
                (pl.col("event_name_2_code").fill_null(0) > 0).cast(pl.Int8).alias("has_event_2")
            )
            calendar_num_cols.append("has_event_2")
        df = df.with_columns(event_exprs)

    # Nhóm 4 — Đặc trưng giá nhân quả (Float32) ở cấp độ (item_id_code, wm_yr_wk).
    price_cols: list[str] = []
    if use_price:
        df = df.with_columns(
            pl.col("sell_price")
            .cast(pl.Float32)
            .fill_nan(None)
            .forward_fill()
            .over("item_id_code")
            .alias("sell_price")
        )

        price_weekly = (
            df.group_by(["item_id_code", "wm_yr_wk"])
            .agg(pl.col("sell_price").drop_nulls().first().cast(pl.Float64).alias("_wk_price"))
            .sort(["item_id_code", "wm_yr_wk"])
            .with_columns(pl.col("_wk_price").forward_fill().over("item_id_code"))
        )

        wk_p_zero = pl.col("_wk_price").fill_null(0.0)
        price_weekly = price_weekly.with_columns(
            [
                pl.col("_wk_price").cum_max().over("item_id_code").alias("_exp_max"),
                pl.col("_wk_price").cum_min().over("item_id_code").alias("_exp_min"),
                wk_p_zero.cum_sum().over("item_id_code").alias("_exp_sum"),
                (wk_p_zero * wk_p_zero).cum_sum().over("item_id_code").alias("_exp_sq_sum"),
                pl.col("_wk_price")
                .is_not_null()
                .cast(pl.Float64)
                .cum_sum()
                .over("item_id_code")
                .alias("_exp_cnt"),
                pl.col("_wk_price")
                .rolling_mean(**_rolling_kwargs(4))
                .over("item_id_code")
                .alias("_roll_4w"),
                pl.col("_wk_price")
                .rolling_mean(**_rolling_kwargs(52))
                .over("item_id_code")
                .alias("_roll_52w"),
                pl.col("_wk_price").shift(1).over("item_id_code").alias("_prev_wk"),
            ]
        ).select(
            [
                pl.col("item_id_code"),
                pl.col("wm_yr_wk"),
                pl.col("_exp_max").fill_null(0.0).cast(pl.Float32).alias("price_expanding_max"),
                pl.col("_exp_min").fill_null(0.0).cast(pl.Float32).alias("price_expanding_min"),
                pl.when(pl.col("_exp_cnt") > 0)
                .then(pl.col("_exp_sum") / pl.col("_exp_cnt"))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_expanding_mean"),
                pl.when(pl.col("_exp_cnt") > 1.0)
                .then(
                    (
                        (
                            pl.col("_exp_sq_sum")
                            - (pl.col("_exp_sum") * pl.col("_exp_sum")) / pl.col("_exp_cnt")
                        )
                        / (pl.col("_exp_cnt") - 1.0)
                    )
                    .clip(lower_bound=0.0)
                    .sqrt()
                )
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_expanding_std"),
                pl.when(pl.col("_exp_max") > 0)
                .then(pl.col("_wk_price") / pl.col("_exp_max"))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_norm_expanding"),
                pl.when(pl.col("_roll_4w") > 0)
                .then(pl.col("_wk_price") / pl.col("_roll_4w"))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_momentum_4w"),
                pl.when(pl.col("_roll_52w") > 0)
                .then(pl.col("_wk_price") / pl.col("_roll_52w"))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_momentum_52w"),
                pl.when(pl.col("_prev_wk").is_not_null() & (pl.col("_prev_wk") > 0))
                .then((pl.col("_wk_price") - pl.col("_prev_wk")) / pl.col("_prev_wk"))
                .otherwise(0.0)
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_change_1w"),
            ]
        )

        df = df.join(price_weekly, on=["item_id_code", "wm_yr_wk"], how="left").with_columns(
            [
                pl.col(col).fill_nan(0.0).fill_null(0.0).cast(pl.Float32).alias(col)
                for col in PRICE_FEATURE_COLS
            ]
        )
        price_cols = list(PRICE_FEATURE_COLS)

    # Nhóm 5 — Mã hóa mục tiêu giới hạn trong fold và đặc trưng độ thưa (Float32).
    group5_cols: list[str] = []
    if use_enc:
        causal_rows = df.filter(pl.col("d") <= cutoff_d)
        item_enc = causal_rows.group_by("item_id_code").agg(
            [
                pl.col("sales").cast(pl.Float64).mean().cast(pl.Float32).alias("enc_item_mean"),
                pl.col("sales")
                .cast(pl.Float64)
                .std()
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("enc_item_std"),
            ]
        )
        dept_enc = causal_rows.group_by("dept_id_code").agg(
            pl.col("sales").cast(pl.Float64).mean().cast(pl.Float32).alias("enc_dept_mean")
        )
        cat_enc = causal_rows.group_by("cat_id_code").agg(
            pl.col("sales").cast(pl.Float64).mean().cast(pl.Float32).alias("enc_cat_mean")
        )
        item_wday_enc = causal_rows.group_by(["item_id_code", "wday"]).agg(
            pl.col("sales").cast(pl.Float64).mean().cast(pl.Float32).alias("enc_item_wday_mean")
        )
        df = (
            df.join(item_enc, on="item_id_code", how="left")
            .join(dept_enc, on="dept_id_code", how="left")
            .join(cat_enc, on="cat_id_code", how="left")
            .join(item_wday_enc, on=["item_id_code", "wday"], how="left")
            .with_columns(
                [
                    pl.col(col).fill_nan(0.0).fill_null(0.0).cast(pl.Float32).alias(col)
                    for col in ENC_FEATURE_COLS
                ]
            )
        )
        group5_cols.extend(ENC_FEATURE_COLS)

    if use_sparsity:
        zero_ind = (pl.col("_shifted_sales") == 0).cast(pl.Float32)
        df = df.with_columns(
            [
                zero_ind.rolling_mean(**_rolling_kwargs(28))
                .over("item_id_code")
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("zero_rate_28"),
                zero_ind.rolling_mean(**_rolling_kwargs(56))
                .over("item_id_code")
                .fill_nan(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("zero_rate_56"),
                (pl.col("wm_yr_wk") - pl.col("release_wm_yr_wk"))
                .cast(pl.Float32)
                .fill_nan(0.0)
                .fill_null(0.0)
                .alias("weeks_since_release"),
            ]
        )
        group5_cols.extend(SPARSITY_FEATURE_COLS)

    df = df.drop(["_sales_causal", "_shifted_sales"]).sort(["item_id_code", "d"])

    feature_cols: list[str] = [
        *lag_cols,
        *roll_cols,
        *cat_cols,
        *calendar_num_cols,
        *price_cols,
        *group5_cols,
    ]
    validate_feature_frame(df, feature_cols, cat_cols)

    return df, feature_cols, cat_cols

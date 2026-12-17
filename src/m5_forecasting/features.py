"""Causal on-the-fly Polars feature engineering (FeatureContract v1, ADR-002/003)."""

from __future__ import annotations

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
    "price_norm_expanding",
    "price_momentum_4w",
    "price_momentum_52w",
    "price_change_1w",
)
VALID_FEATURE_SETS: frozenset[str] = frozenset({"full", "minimal"})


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


def build_store_features(
    base_df: pl.DataFrame,
    cutoff_d: int,
    horizon_shift: int = 28,
    ablation_flags: dict[str, bool] | None = None,
    feature_set: str = "full",
) -> tuple[pl.DataFrame, list[str], list[str]]:
    """Build causal store-level features up to cutoff_d + 28 without future leakage."""
    if horizon_shift < 1:
        raise ValueError(f"horizon_shift must be >= 1, got {horizon_shift}")
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Invalid feature_set {feature_set!r}; expected one of {sorted(VALID_FEATURE_SETS)}"
        )

    flags = dict(ablation_flags or {})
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

    # Deterministic sort and strict cutoff window BEFORE any price/encoding calculations.
    df = base_df.filter(pl.col("d") <= cutoff_d + 28).sort(["item_id_code", "d"])

    # Mask sales strictly at d <= cutoff_d before lags, rollings, encodings, and sparsity.
    df = df.with_columns(
        pl.when(pl.col("d") <= cutoff_d)
        .then(pl.col("sales").cast(pl.Float32))
        .otherwise(None)
        .alias("_sales_causal")
    )

    # Group 1 — Sales lags (Float32, lag >= horizon_shift, lag_365 forbidden).
    lags = _compute_lag_list(horizon_shift)
    lag_cols = [f"lag_{lag}" for lag in lags]
    lag_exprs = [
        pl.col("_sales_causal").shift(lag).over("item_id_code").cast(pl.Float32).alias(f"lag_{lag}")
        for lag in lags
    ]
    df = df.with_columns(
        [
            *lag_exprs,
            pl.col("_sales_causal")
            .shift(horizon_shift)
            .over("item_id_code")
            .alias("_shifted_sales"),
        ]
    )

    # Group 2 — Shifted rolling stats (Float32).
    roll_cols: list[str] = []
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
    df = df.with_columns(roll_exprs)

    # Group 3 — Calendar, SNAP & Events.
    if "date" in df.columns:
        if df.schema["date"] == pl.Date:
            dom_expr = pl.col("date").dt.day().cast(pl.Int8).alias("day_of_month")
        else:
            dom_expr = (
                pl.col("date")
                .cast(pl.String)
                .str.to_date()
                .dt.day()
                .cast(pl.Int8)
                .alias("day_of_month")
            )
    else:
        dom_expr = (
            (pl.date(2011, 1, 29) + pl.duration(days=pl.col("d").cast(pl.Int64) - 1))
            .dt.day()
            .cast(pl.Int8)
            .alias("day_of_month")
        )

    df = df.with_columns(
        [
            pl.col("item_id_code").cast(pl.Int16),
            pl.col("dept_id_code").cast(pl.Int8),
            pl.col("cat_id_code").cast(pl.Int8),
            pl.col("wday").cast(pl.Int8),
            pl.col("month").cast(pl.Int8),
            pl.col("wday").is_in([1, 2]).cast(pl.Int8).alias("is_weekend"),
            dom_expr,
        ]
    ).with_columns(
        ((pl.col("month") == 12) & (pl.col("day_of_month") == 25))
        .cast(pl.Int8)
        .alias("is_christmas")
    )

    cat_cols: list[str] = list(CORE_CAT_COLS)
    calendar_num_cols: list[str] = ["is_weekend", "day_of_month", "is_christmas"]

    if use_calendar_events:
        df = df.with_columns(
            [
                pl.col("event_name_1_code").cast(pl.Int8),
                pl.col("event_type_1_code").cast(pl.Int8),
                pl.col("snap_active").cast(pl.Int8),
                (pl.col("event_name_1_code") > 0).cast(pl.Int8).alias("has_event"),
            ]
        )
        cat_cols.extend(EVENT_CAT_COLS)
        calendar_num_cols.append("has_event")

    # Group 4 — Causal price features (Float32) at (item_id_code, wm_yr_wk) granularity.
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

        price_weekly = price_weekly.with_columns(
            [
                pl.col("_wk_price").cum_max().over("item_id_code").alias("_exp_max"),
                pl.col("_wk_price").cum_min().over("item_id_code").alias("_exp_min"),
                pl.col("_wk_price").fill_null(0.0).cum_sum().over("item_id_code").alias("_exp_sum"),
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
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_expanding_mean"),
                pl.when(pl.col("_exp_max") > 0)
                .then(pl.col("_wk_price") / pl.col("_exp_max"))
                .otherwise(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_norm_expanding"),
                pl.when(pl.col("_roll_4w") > 0)
                .then(pl.col("_wk_price") / pl.col("_roll_4w"))
                .otherwise(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_momentum_4w"),
                pl.when(pl.col("_roll_52w") > 0)
                .then(pl.col("_wk_price") / pl.col("_roll_52w"))
                .otherwise(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_momentum_52w"),
                pl.when(pl.col("_prev_wk").is_not_null() & (pl.col("_prev_wk") > 0))
                .then((pl.col("_wk_price") - pl.col("_prev_wk")) / pl.col("_prev_wk"))
                .otherwise(0.0)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("price_change_1w"),
            ]
        )

        df = df.join(price_weekly, on=["item_id_code", "wm_yr_wk"], how="left").with_columns(
            pl.col("sell_price").fill_null(0.0).cast(pl.Float32)
        )
        price_cols = list(PRICE_FEATURE_COLS)

    # Group 5 — Fold-bounded encodings & sparsity (Float32).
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
        df = (
            df.join(item_enc, on="item_id_code", how="left")
            .join(dept_enc, on="dept_id_code", how="left")
            .with_columns(
                [
                    pl.col("enc_item_mean").fill_null(0.0).cast(pl.Float32),
                    pl.col("enc_item_std").fill_null(0.0).cast(pl.Float32),
                    pl.col("enc_dept_mean").fill_null(0.0).cast(pl.Float32),
                ]
            )
        )
        group5_cols.extend(["enc_item_mean", "enc_item_std", "enc_dept_mean"])

    if use_sparsity:
        df = df.with_columns(
            [
                (pl.col("_shifted_sales") == 0)
                .cast(pl.Float32)
                .rolling_mean(**_rolling_kwargs(28))
                .over("item_id_code")
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("zero_rate_28"),
                (pl.col("wm_yr_wk") - pl.col("release_wm_yr_wk"))
                .cast(pl.Float32)
                .fill_null(0.0)
                .alias("weeks_since_release"),
            ]
        )
        group5_cols.extend(["zero_rate_28", "weeks_since_release"])

    df = df.drop(["_sales_causal", "_shifted_sales"]).sort(["item_id_code", "d"])

    feature_cols: list[str] = [
        *lag_cols,
        *roll_cols,
        *cat_cols,
        *calendar_num_cols,
        *price_cols,
        *group5_cols,
    ]
    assert "lag_365" not in feature_cols

    allowed_feature_dtypes = {pl.Int8, pl.Int16, pl.Int32, pl.Float32}
    for col in feature_cols:
        dtype = df.schema[col]
        if dtype not in allowed_feature_dtypes:
            raise TypeError(f"Feature column {col!r} has disallowed dtype {dtype!r}")
    for col in cat_cols:
        dtype = df.schema[col]
        if dtype not in (pl.Int8, pl.Int16):
            raise TypeError(f"Categorical column {col!r} must be Int8/Int16, got {dtype!r}")

    return df, feature_cols, cat_cols

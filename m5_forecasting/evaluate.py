"""Exact 12-level M5 WRMSSE evaluation, statistical testing, and error analysis utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from m5_forecasting.config import DEFAULT_SEED, M5_FORECAST_HORIZON, M5Paths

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
    """Aggregate bottom-level series across all 12 M5 hierarchy levels.

    Parameters
    ----------
    bottom_df:
        Bottom-level DataFrame containing ``metadata_cols`` and ``value_cols``.
    value_cols:
        Numeric columns to sum within each hierarchy level.
    metadata_cols:
        Expected hierarchy identifier columns.

    Returns
    -------
    pd.DataFrame
        Stacked DataFrame with columns ``["level_id", "series_id", *value_cols]``
        covering levels ``1..12``.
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
            grouped = (
                bottom_df.groupby(list(group_cols), sort=True, observed=True)[val_cols]
                .sum()
                .reset_index()
            )
            if len(group_cols) == 1:
                series_ids = grouped[group_cols[0]].astype(str)
            else:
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
    """Compute M5 12-level dollar-sales weights strictly from training history.

    Each level's weights sum to ``1 / 12`` so total weights across all 12 levels
    sum to ``1.0`` (preserving ``L2`` anti-leakage by using only training rows).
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
            weights[idx_arr] = level_target / len(idx_arr)

    agg["weight"] = weights
    return agg[["level_id", "series_id", "weight"]].reset_index(drop=True)


def compute_rmsse(
    y_train: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Compute exact M5 Root Mean Squared Scaled Error (RMSSE) for a single series."""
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

    numerator = float(np.mean((true_arr - pred_arr) ** 2))
    denominator = float(np.mean(np.diff(train_arr) ** 2))
    if denominator == 0.0:
        if numerator == 0.0:
            return 0.0
        denominator = 1e-12
    return float(np.sqrt(numerator / denominator))


def compute_wrmsse(series_rmsse: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted RMSSE across series given non-negative weights summing to 1.0."""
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
    """Run end-to-end 12-level M5 WRMSSE evaluation on long-format DataFrames."""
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
    """Compute vectorized WRMSSE, RMSSE mean/std, MAE, and RMSE for 2D arrays."""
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
    """Compute deterministic percentile bootstrap confidence interval."""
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

    rng = np.random.default_rng(seed)
    n = len(values)
    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[boot_indices].mean(axis=1)

    point_est = float(np.mean(values))
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return point_est, ci_low, ci_high


def alpaydin_5x2cv_f_test(diff_matrix: np.ndarray) -> tuple[float, float]:
    """Run Alpaydin's 5x2cv combined F-test on a (5, 2) score-difference matrix."""
    mat = np.asarray(diff_matrix, dtype=np.float64)
    if mat.shape != (5, 2):
        raise ValueError(f"diff_matrix must have shape (5, 2), got {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError("diff_matrix must contain only finite values")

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
    """Run paired Wilcoxon signed-rank test or paired t-test safely."""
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


def check_satisficing_metrics(
    metrics: dict[str, float],
    thresholds: dict[str, float],
) -> dict[str, bool]:
    """Evaluate Andrew Ng Satisficing Metrics against upper/lower thresholds."""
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
) -> pd.DataFrame:
    """Deterministically sample error rows and attach M5 error-taxonomy columns."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    sample_size = min(n_samples, len(error_df))
    sampled = (
        error_df.sample(n=sample_size, random_state=seed).copy()
        if sample_size > 0
        else error_df.copy()
    )
    taxonomy_cols = (
        "stockout_zero_inflation",
        "promo_price_spike",
        "holiday_event_shift",
        "cold_start_new_item",
        "outlier_bulk_order",
    )
    for col in taxonomy_cols:
        sampled[col] = False
    sampled["notes"] = ""
    return sampled


def run_evaluation(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> None:
    """Guarded Stage 5 evaluation entrypoint."""
    _ = config, paths
    raise NotImplementedError(
        "Stage 5 evaluation execution is disabled prior to Gate 0–4 approval."
    )


if __name__ == "__main__":
    run_evaluation()

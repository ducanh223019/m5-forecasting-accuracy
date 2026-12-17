"""Vectorized NumPy statistical baselines (sNaive, MA-28, Croston/SBA) and M1b Ridge Direct-28."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from m5_forecasting.splits import (
    HORIZON_DAYS,
    SplitSpec,
    assert_temporal_boundaries,
    get_cv_splits,
    get_split,
    make_custom_split,
)

if TYPE_CHECKING:
    import polars as pl

RIDGE_EXCLUDED_CAT_COLS: frozenset[str] = frozenset(
    {
        "item_id_code",
        "dept_id_code",
        "cat_id_code",
        "store_id_code",
        "state_id_code",
        "wday",
        "month",
        "event_name_1_code",
        "event_type_1_code",
        "event_name_2_code",
        "event_type_2_code",
    }
)
RIDGE_BINARY_INDICATOR_COLS: frozenset[str] = frozenset(
    {
        "snap_active",
        "is_weekend",
        "is_christmas",
        "has_event",
        "has_event_2",
    }
)
DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0)


def _current_peak_rss_gb(monitor_peak_gb: float = 0.0) -> float:
    """Return best-effort process peak RSS in GB across Linux (VmHWM) and Windows (peak_wset)."""
    from m5_forecasting.config import get_memory_stats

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
    """Format path relative to root as portable POSIX string when inside root."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return Path(path).name


def _validate_train_matrix(y_train: np.ndarray, horizon: int) -> np.ndarray:
    """Validate 2D horizontal demand matrix and horizon."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    y = np.asarray(y_train)
    if y.ndim != 2:
        raise ValueError(f"y_train must be 2D (N, T), got shape {y.shape}")
    if y.shape[1] < 1:
        raise ValueError(f"y_train must have T >= 1 time steps, got shape {y.shape}")
    if y.size > 0 and not np.all(np.isfinite(y)):
        raise ValueError("y_train must contain only finite values.")
    return y


def predict_snaive(
    y_train: np.ndarray,
    horizon: int = HORIZON_DAYS,
    season_length: int = 7,
) -> np.ndarray:
    """Seasonal naive baseline repeating the last min(T, season_length) days."""
    if season_length < 1:
        raise ValueError(f"season_length must be >= 1, got {season_length}")
    y = _validate_train_matrix(y_train, horizon)

    t_len = y.shape[1]
    m = min(t_len, season_length)
    idx = np.arange(horizon) % m
    preds = y[:, -m:][:, idx]
    return np.clip(preds, 0.0, None).astype(np.float32, copy=False)


def predict_ma28(
    y_train: np.ndarray,
    horizon: int = HORIZON_DAYS,
    window: int = 28,
) -> np.ndarray:
    """Flat moving-average baseline over the last min(T, window) days."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    y = _validate_train_matrix(y_train, horizon)

    w = min(y.shape[1], window)
    means = np.mean(y[:, -w:].astype(np.float64, copy=False), axis=1, keepdims=True)
    means = np.clip(means, 0.0, None).astype(np.float32)
    return np.repeat(means, horizon, axis=1)


def predict_croston_sba(
    y_train: np.ndarray,
    horizon: int = HORIZON_DAYS,
    alpha: float = 0.1,
    variant: str = "sba",
) -> np.ndarray:
    """Vectorized Croston (classic or Syntetos-Boylan Approximation) baseline."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha <= 1, got {alpha}")
    if variant == "sba":
        factor = 1.0 - alpha / 2.0
    elif variant == "classic":
        factor = 1.0
    else:
        raise ValueError(f"Unknown Croston variant {variant!r}; expected 'sba' or 'classic'.")

    y = _validate_train_matrix(y_train, horizon).astype(np.float64, copy=False)
    n_series, n_steps = y.shape

    initialized = np.zeros(n_series, dtype=bool)
    z = np.zeros(n_series, dtype=np.float64)
    p = np.zeros(n_series, dtype=np.float64)
    q = np.zeros(n_series, dtype=np.float64)

    one_minus_alpha = 1.0 - alpha
    for t in range(n_steps):
        yt = y[:, t]
        pos = yt > 0.0
        first_pos = (~initialized) & pos
        subseq_pos = initialized & pos
        zero_after_init = initialized & (~pos)

        if np.any(first_pos):
            z[first_pos] = yt[first_pos]
            p[first_pos] = 1.0
            q[first_pos] = 1.0
            initialized[first_pos] = True

        if np.any(subseq_pos):
            z[subseq_pos] = alpha * yt[subseq_pos] + one_minus_alpha * z[subseq_pos]
            p[subseq_pos] = alpha * q[subseq_pos] + one_minus_alpha * p[subseq_pos]
            q[subseq_pos] = 1.0

        if np.any(zero_after_init):
            q[zero_after_init] += 1.0

    point = np.zeros(n_series, dtype=np.float64)
    valid = initialized & (p > 0.0)
    point[valid] = factor * (z[valid] / p[valid])
    point = np.clip(point, 0.0, None).astype(np.float32)
    return np.repeat(point[:, np.newaxis], horizon, axis=1)


def run_baseline(
    model_name: str,
    y_train: np.ndarray,
    horizon: int = HORIZON_DAYS,
    **kwargs: Any,
) -> np.ndarray:
    """Dispatch a named statistical baseline predictor."""
    key = model_name.strip().lower().replace("-", "_")
    if key in {"snaive", "m0a", "m0a_snaive"}:
        return predict_snaive(y_train, horizon=horizon, **kwargs)
    if key in {"ma28", "m0b", "m0b_ma28"}:
        return predict_ma28(y_train, horizon=horizon, **kwargs)
    if key in {"croston_sba", "m1a", "m1a_croston_sba"}:
        params = {"variant": "sba", **kwargs}
        return predict_croston_sba(y_train, horizon=horizon, **params)
    if key == "croston":
        params = {"variant": "classic", **kwargs}
        return predict_croston_sba(y_train, horizon=horizon, **params)
    raise ValueError(f"Unknown baseline model: {model_name!r}")


def _matrix_to_prediction_df(ids: Sequence[str] | pl.Series, preds: np.ndarray) -> pl.DataFrame:
    """Build canonical (id, F1..FH) Float32 non-negative prediction DataFrame."""
    import polars as pl

    arr = np.asarray(preds, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"preds must be 2D (N, H), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("preds contains NaN or Inf values.")
    arr = np.clip(arr, 0.0, None).astype(np.float32, copy=False)

    id_series = (
        ids.cast(pl.String)
        if isinstance(ids, pl.Series)
        else pl.Series(name="id", values=[str(v) for v in ids], dtype=pl.String)
    )
    if id_series.len() != arr.shape[0]:
        raise ValueError(f"id length ({id_series.len()}) != preds rows ({arr.shape[0]})")

    horizon = arr.shape[1]
    data: dict[str, Any] = {"id": id_series}
    for h in range(horizon):
        col_name = f"F{h + 1}"
        data[col_name] = pl.Series(name=col_name, values=arr[:, h], dtype=pl.Float32)
    return pl.DataFrame(data)


def predict_from_horizontal_df(
    sales_df: pl.DataFrame,
    split: SplitSpec,
    model_name: str,
    **kwargs: Any,
) -> pl.DataFrame:
    """Generate (id, F1..F28) float32 baseline forecasts from a horizontal Polars DataFrame."""
    if "id" not in sales_df.columns:
        raise ValueError("sales_df must contain an 'id' column.")

    d_cols = [f"d_{d}" for d in range(split.train_start_d, split.train_end_d + 1)]
    missing = [col for col in d_cols if col not in sales_df.columns]
    if missing:
        raise ValueError(
            f"sales_df is missing {len(missing)} required training day columns "
            f"(first missing: {missing[:3]})."
        )

    horizon = split.eval_end_d - split.eval_start_d + 1
    y_train = sales_df.select(d_cols).to_numpy()
    preds = run_baseline(model_name, y_train, horizon=horizon, **kwargs)
    return _matrix_to_prediction_df(sales_df.get_column("id"), preds)


def select_ridge_feature_cols(
    feature_cols: Sequence[str],
    cat_cols: Sequence[str] | None = None,
) -> list[str]:
    """Select numeric/continuous & binary indicator features for M1b Ridge Direct-28.

    Excludes nominal/cyclic integer category codes (item_id_code, dept_id_code,
    cat_id_code, wday, month, event_name_1_code, event_type_1_code, etc.) while
    retaining continuous lags, rollings, binary calendar/SNAP indicators, causal
    prices, fold-bounded encodings, and sparsity features.
    """
    excluded = set(RIDGE_EXCLUDED_CAT_COLS)
    if cat_cols is not None:
        for col in cat_cols:
            if col not in RIDGE_BINARY_INDICATOR_COLS:
                excluded.add(col)

    selected = [col for col in feature_cols if col not in excluded]
    if not selected:
        raise ValueError(
            "No numeric/continuous features remained for M1b Ridge after excluding "
            f"categorical ID columns from {list(feature_cols)!r}."
        )
    return selected


def _validate_alphas(alphas: Sequence[float]) -> list[float]:
    alpha_list = [float(a) for a in alphas]
    if not alpha_list:
        raise ValueError("alphas must contain at least one positive regularization value.")
    for a in alpha_list:
        if not np.isfinite(a) or a <= 0.0:
            raise ValueError(f"Ridge alpha must be finite and > 0, got {a!r}")
    return alpha_list


def _impute_and_scale_chunk_inplace(
    chunk: np.ndarray,
    impute_vals: np.ndarray,
    scaler_mean: np.ndarray | None = None,
    scaler_std: np.ndarray | None = None,
) -> np.ndarray:
    """Replace non-finite entries in-place with train impute_vals and optionally standardize."""
    bad_mask = ~np.isfinite(chunk)
    if np.any(bad_mask):
        _, col_idx = np.nonzero(bad_mask)
        chunk[bad_mask] = impute_vals[col_idx]
    if scaler_mean is not None and scaler_std is not None:
        chunk -= scaler_mean
        chunk /= scaler_std
    return chunk


def fit_predict_ridge_gram_arrays(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
    *,
    chunk_size: int = 250_000,
    impute_strategy: str = "mean",
    clip_non_negative: bool = True,
) -> dict[float, dict[str, Any]]:
    """Closed-form chunked Gram Ridge solver across multiple alphas simultaneously.

    Fits train-only imputation + StandardScaler (std == 0 -> 1.0) without leakage,
    accumulates G = X_std^T X_std and c = X_std^T (y - y_mean) in chunks, and solves
    (G + alpha * I) w = c for every alpha in alphas.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if impute_strategy not in {"mean", "median"}:
        raise ValueError(f"impute_strategy must be 'mean' or 'median', got {impute_strategy!r}")
    alpha_list = _validate_alphas(alphas)

    X_tr = np.asarray(X_train)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_ev = np.asarray(X_eval)

    if X_tr.ndim != 2 or X_ev.ndim != 2:
        raise ValueError(f"X_train and X_eval must be 2D, got {X_tr.shape} and {X_ev.shape}")
    if X_tr.shape[0] < 1:
        raise ValueError("X_train must contain at least 1 row.")
    if X_tr.shape[0] != y_tr.size:
        raise ValueError(f"X_train rows ({X_tr.shape[0]}) != y_train length ({y_tr.size})")
    if X_tr.shape[1] != X_ev.shape[1]:
        raise ValueError(
            f"Feature count mismatch: X_train has {X_tr.shape[1]}, X_eval has {X_ev.shape[1]}"
        )
    if not np.all(np.isfinite(y_tr)):
        raise ValueError("y_train must contain only finite target values.")

    n_train, n_features = X_tr.shape
    y_mean = float(np.mean(y_tr))

    # Pass 1: Train-only imputation values.
    if impute_strategy == "mean":
        finite_sum = np.zeros(n_features, dtype=np.float64)
        finite_cnt = np.zeros(n_features, dtype=np.int64)
        for start in range(0, n_train, chunk_size):
            end = min(start + chunk_size, n_train)
            block = np.asarray(X_tr[start:end], dtype=np.float64)
            fmask = np.isfinite(block)
            finite_cnt += np.sum(fmask, axis=0)
            finite_sum += np.sum(np.where(fmask, block, 0.0), axis=0)
        impute_vals = np.where(finite_cnt > 0, finite_sum / np.maximum(finite_cnt, 1), 0.0)
    else:
        impute_vals = np.zeros(n_features, dtype=np.float64)
        for col_j in range(n_features):
            col_vals = np.asarray(X_tr[:, col_j], dtype=np.float64)
            finite_vals = col_vals[np.isfinite(col_vals)]
            impute_vals[col_j] = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0

    # Pass 2: Exact StandardScaler stats (population std, ddof=0; std==0 -> 1.0) after imputation.
    imp_sum = np.zeros(n_features, dtype=np.float64)
    for start in range(0, n_train, chunk_size):
        end = min(start + chunk_size, n_train)
        block = np.array(X_tr[start:end], dtype=np.float64, copy=True)
        _impute_and_scale_chunk_inplace(block, impute_vals)
        imp_sum += np.sum(block, axis=0)
    scaler_mean = imp_sum / float(n_train)

    sq_diff_sum = np.zeros(n_features, dtype=np.float64)
    for start in range(0, n_train, chunk_size):
        end = min(start + chunk_size, n_train)
        block = np.array(X_tr[start:end], dtype=np.float64, copy=True)
        _impute_and_scale_chunk_inplace(block, impute_vals)
        diff = block - scaler_mean
        sq_diff_sum += np.sum(diff * diff, axis=0)
    scaler_var = sq_diff_sum / float(n_train)
    scaler_std = np.sqrt(np.maximum(scaler_var, 0.0))
    scaler_std = np.where((scaler_std <= 1e-12) | (~np.isfinite(scaler_std)), 1.0, scaler_std)

    # Pass 3: Chunked Gram matrix G = Z^T Z and RHS c = Z^T (y - y_mean).
    gram = np.zeros((n_features, n_features), dtype=np.float64)
    rhs = np.zeros(n_features, dtype=np.float64)
    z_sum = np.zeros(n_features, dtype=np.float64)
    yc_sum = 0.0

    for start in range(0, n_train, chunk_size):
        end = min(start + chunk_size, n_train)
        z_chunk = np.array(X_tr[start:end], dtype=np.float64, copy=True)
        _impute_and_scale_chunk_inplace(z_chunk, impute_vals, scaler_mean, scaler_std)
        yc_chunk = y_tr[start:end] - y_mean

        gram += z_chunk.T @ z_chunk
        rhs += z_chunk.T @ yc_chunk
        z_sum += np.sum(z_chunk, axis=0)
        yc_sum += float(np.sum(yc_chunk))

    z_mean = z_sum / float(n_train)
    gram_centered = gram - float(n_train) * np.outer(z_mean, z_mean)
    gram_centered = 0.5 * (gram_centered + gram_centered.T)
    rhs_centered = rhs - z_mean * yc_sum

    # Solve all alphas simultaneously from the single (P, P) Gram matrix.
    eye = np.eye(n_features, dtype=np.float64)
    coefs_by_alpha: dict[float, np.ndarray] = {}
    intercepts_by_alpha: dict[float, float] = {}
    for alpha in alpha_list:
        reg_mat = gram_centered + alpha * eye
        try:
            coef = np.linalg.solve(reg_mat, rhs_centered)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(reg_mat, rhs_centered, rcond=None)
        coefs_by_alpha[alpha] = coef
        intercepts_by_alpha[alpha] = float(y_mean - float(z_mean @ coef))

    # Predict on X_eval in chunks using train-only imputation + scaler statistics.
    n_eval = X_ev.shape[0]
    raw_preds_by_alpha = {alpha: np.empty(n_eval, dtype=np.float64) for alpha in alpha_list}
    for start in range(0, n_eval, chunk_size):
        end = min(start + chunk_size, n_eval)
        z_eval = np.array(X_ev[start:end], dtype=np.float64, copy=True)
        _impute_and_scale_chunk_inplace(z_eval, impute_vals, scaler_mean, scaler_std)
        for alpha in alpha_list:
            raw_preds_by_alpha[alpha][start:end] = (
                z_eval @ coefs_by_alpha[alpha] + intercepts_by_alpha[alpha]
            )

    results: dict[float, dict[str, Any]] = {}
    for alpha in alpha_list:
        raw_p = raw_preds_by_alpha[alpha]
        clipped = np.clip(raw_p, 0.0, None) if clip_non_negative else raw_p
        results[alpha] = {
            "preds": clipped.astype(np.float32),
            "raw_preds": raw_p,
            "coef": coefs_by_alpha[alpha],
            "intercept": intercepts_by_alpha[alpha],
            "impute_values": impute_vals,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
        }
    return results


def check_ridge_sklearn_parity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    alpha: float = 10.0,
    *,
    chunk_size: int = 64,
    impute_strategy: str = "mean",
    clip_non_negative: bool = True,
) -> dict[str, Any]:
    """Verify exact equivalence between chunked Gram solver and sklearn.linear_model.Ridge."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    gram_res = fit_predict_ridge_gram_arrays(
        X_train=X_train,
        y_train=y_train,
        X_eval=X_eval,
        alphas=(float(alpha),),
        chunk_size=chunk_size,
        impute_strategy=impute_strategy,
        clip_non_negative=clip_non_negative,
    )[float(alpha)]

    X_tr_clean = np.where(np.isfinite(X_train), np.asarray(X_train, dtype=np.float64), np.nan)
    X_ev_clean = np.where(np.isfinite(X_eval), np.asarray(X_eval, dtype=np.float64), np.nan)
    y_tr_arr = np.asarray(y_train, dtype=np.float64).ravel()

    # Handle any all-NaN train column identically (fill 0.0) before SimpleImputer.
    all_nan_cols = np.all(np.isnan(X_tr_clean), axis=0)
    if np.any(all_nan_cols):
        X_tr_clean = X_tr_clean.copy()
        X_ev_clean = X_ev_clean.copy()
        X_tr_clean[:, all_nan_cols] = 0.0
        X_ev_clean[:, all_nan_cols] = 0.0

    imputer = SimpleImputer(strategy=impute_strategy)
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(imputer.fit_transform(X_tr_clean))
    X_ev_std = scaler.transform(imputer.transform(X_ev_clean))

    sk_model = Ridge(alpha=float(alpha), fit_intercept=True, solver="cholesky")
    sk_model.fit(X_tr_std, y_tr_arr)
    sk_raw = np.asarray(sk_model.predict(X_ev_std), dtype=np.float64).ravel()
    sk_final = (np.clip(sk_raw, 0.0, None) if clip_non_negative else sk_raw).astype(np.float32)

    max_abs_raw_diff = float(np.max(np.abs(gram_res["raw_preds"] - sk_raw)))
    max_abs_pred_diff = float(np.max(np.abs(gram_res["preds"] - sk_final)))
    max_abs_coef_diff = float(np.max(np.abs(gram_res["coef"] - sk_model.coef_.ravel())))
    intercept_diff = float(abs(gram_res["intercept"] - float(sk_model.intercept_)))

    return {
        "alpha": float(alpha),
        "gram_preds": gram_res["preds"],
        "sklearn_preds": sk_final,
        "gram_raw_preds": gram_res["raw_preds"],
        "sklearn_raw_preds": sk_raw,
        "gram_coef": gram_res["coef"],
        "sklearn_coef": sk_model.coef_.ravel(),
        "gram_intercept": gram_res["intercept"],
        "sklearn_intercept": float(sk_model.intercept_),
        "max_abs_raw_diff": max_abs_raw_diff,
        "max_abs_pred_diff": max_abs_pred_diff,
        "max_abs_coef_diff": max_abs_coef_diff,
        "intercept_diff": intercept_diff,
        "allclose": bool(
            np.allclose(gram_res["raw_preds"], sk_raw, rtol=1e-7, atol=1e-7)
            and np.allclose(gram_res["preds"], sk_final, rtol=1e-5, atol=1e-5)
        ),
    }


def fit_predict_ridge_store(
    feat_df: pl.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str] | None,
    split: SplitSpec,
    alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
    *,
    store_ids: Sequence[str] | None = None,
    chunk_size: int = 250_000,
    impute_strategy: str = "mean",
) -> dict[float, pl.DataFrame]:
    """Fit M1b Ridge Direct-28 on one store in memory-safe chunks and predict F1..F28.

    Strictly fits imputation + StandardScaler (std == 0 -> 1.0) on training rows
    (split.train_start_d <= d <= split.train_end_d), solves all alphas simultaneously
    via G = X_std^T X_std, clips predictions >= 0.0 as Float32, and scatters into
    a canonical (N_store_items, 29) (id, F1..F28) Polars DataFrame.
    """
    import polars as pl

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if impute_strategy not in {"mean", "median"}:
        raise ValueError(f"impute_strategy must be 'mean' or 'median', got {impute_strategy!r}")
    for req_col in ("id", "d", "sales"):
        if req_col not in feat_df.columns:
            raise ValueError(f"feat_df missing required column {req_col!r}")

    alpha_list = _validate_alphas(alphas)
    ridge_cols = select_ridge_feature_cols(feature_cols, cat_cols)
    missing_feats = [col for col in ridge_cols if col not in feat_df.columns]
    if missing_feats:
        raise ValueError(f"feat_df missing selected Ridge features: {missing_feats}")

    train_mask = (pl.col("d") >= split.train_start_d) & (pl.col("d") <= split.train_end_d)
    eval_mask = (pl.col("d") >= split.eval_start_d) & (pl.col("d") <= split.eval_end_d)

    train_d_stats = feat_df.filter(train_mask).select(
        [
            pl.len().alias("n_rows"),
            pl.col("d").min().alias("min_d"),
            pl.col("d").max().alias("max_d"),
            pl.col("sales").cast(pl.Float64).mean().alias("y_mean"),
        ]
    )
    n_train = int(train_d_stats["n_rows"][0])
    if n_train < 1:
        raise ValueError(f"No training rows found in feat_df for split {split.name!r}")

    val_df = feat_df.filter(eval_mask).select(["id", "d", *ridge_cols])
    if val_df.height < 1:
        raise ValueError(f"No evaluation rows found in feat_df for split {split.name!r}")

    assert_temporal_boundaries(
        split=split,
        train_d=[int(train_d_stats["min_d"][0]), int(train_d_stats["max_d"][0])],
        eval_d=[int(val_df["d"].min()), int(val_df["d"].max())],
    )

    n_features = len(ridge_cols)
    y_mean = float(train_d_stats["y_mean"][0])
    total_height = feat_df.height

    # Pass 1: Train-only imputation statistics across zero-copy Polars slices.
    if impute_strategy == "mean":
        finite_sum = np.zeros(n_features, dtype=np.float64)
        finite_cnt = np.zeros(n_features, dtype=np.int64)
        for offset in range(0, total_height, chunk_size):
            tr_slice = feat_df.slice(offset, chunk_size).filter(train_mask)
            if tr_slice.height == 0:
                continue
            block = tr_slice.select(ridge_cols).to_numpy().astype(np.float64, copy=False)
            fmask = np.isfinite(block)
            finite_cnt += np.sum(fmask, axis=0)
            finite_sum += np.sum(np.where(fmask, block, 0.0), axis=0)
        impute_vals = np.where(finite_cnt > 0, finite_sum / np.maximum(finite_cnt, 1), 0.0)
    else:
        med_exprs = [
            pl.when(pl.col(c).cast(pl.Float64).is_finite())
            .then(pl.col(c).cast(pl.Float64))
            .otherwise(None)
            .median()
            .fill_null(0.0)
            .alias(c)
            for c in ridge_cols
        ]
        med_row = feat_df.filter(train_mask).select(med_exprs)
        impute_vals = np.array([float(med_row[c][0]) for c in ridge_cols], dtype=np.float64)

    # Pass 2: Train-only StandardScaler mean & std (ddof=0, std==0 -> 1.0) after imputation.
    imp_sum = np.zeros(n_features, dtype=np.float64)
    for offset in range(0, total_height, chunk_size):
        tr_slice = feat_df.slice(offset, chunk_size).filter(train_mask)
        if tr_slice.height == 0:
            continue
        block = tr_slice.select(ridge_cols).to_numpy().astype(np.float64, copy=True)
        _impute_and_scale_chunk_inplace(block, impute_vals)
        imp_sum += np.sum(block, axis=0)
    scaler_mean = imp_sum / float(n_train)

    sq_diff_sum = np.zeros(n_features, dtype=np.float64)
    for offset in range(0, total_height, chunk_size):
        tr_slice = feat_df.slice(offset, chunk_size).filter(train_mask)
        if tr_slice.height == 0:
            continue
        block = tr_slice.select(ridge_cols).to_numpy().astype(np.float64, copy=True)
        _impute_and_scale_chunk_inplace(block, impute_vals)
        diff = block - scaler_mean
        sq_diff_sum += np.sum(diff * diff, axis=0)
    scaler_std = np.sqrt(np.maximum(sq_diff_sum / float(n_train), 0.0))
    scaler_std = np.where((scaler_std <= 1e-12) | (~np.isfinite(scaler_std)), 1.0, scaler_std)

    # Pass 3: Chunked Gram G = X_std^T X_std and c = X_std^T (y - y_mean).
    gram = np.zeros((n_features, n_features), dtype=np.float64)
    rhs = np.zeros(n_features, dtype=np.float64)
    z_sum = np.zeros(n_features, dtype=np.float64)
    yc_sum = 0.0

    for offset in range(0, total_height, chunk_size):
        tr_slice = feat_df.slice(offset, chunk_size).filter(train_mask)
        if tr_slice.height == 0:
            continue
        z_chunk = tr_slice.select(ridge_cols).to_numpy().astype(np.float64, copy=True)
        _impute_and_scale_chunk_inplace(z_chunk, impute_vals, scaler_mean, scaler_std)
        y_chunk = tr_slice["sales"].to_numpy().astype(np.float64, copy=False) - y_mean

        gram += z_chunk.T @ z_chunk
        rhs += z_chunk.T @ y_chunk
        z_sum += np.sum(z_chunk, axis=0)
        yc_sum += float(np.sum(y_chunk))

    z_mean = z_sum / float(n_train)
    gram_centered = gram - float(n_train) * np.outer(z_mean, z_mean)
    gram_centered = 0.5 * (gram_centered + gram_centered.T)
    rhs_centered = rhs - z_mean * yc_sum

    eye = np.eye(n_features, dtype=np.float64)
    coefs_by_alpha: dict[float, np.ndarray] = {}
    intercepts_by_alpha: dict[float, float] = {}
    for alpha in alpha_list:
        reg_mat = gram_centered + alpha * eye
        try:
            coef = np.linalg.solve(reg_mat, rhs_centered)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(reg_mat, rhs_centered, rcond=None)
        coefs_by_alpha[alpha] = coef
        intercepts_by_alpha[alpha] = float(y_mean - float(z_mean @ coef))

    # Evaluate on val_df and scatter into canonical (N_store_items, horizon) matrix.
    if store_ids is not None:
        canonical_ids = [str(v) for v in store_ids]
    else:
        canonical_ids = [
            str(v) for v in feat_df.select("id").unique(maintain_order=True)["id"].to_list()
        ]

    horizon = split.eval_end_d - split.eval_start_d + 1
    id_to_row = {item_id: idx for idx, item_id in enumerate(canonical_ids)}
    val_ids = val_df["id"].cast(pl.String).to_list()
    val_days = val_df["d"].to_numpy().astype(np.int64, copy=False)
    day_offsets = val_days - int(split.eval_start_d)

    mapped_rows = np.array([id_to_row.get(item_id, -1) for item_id in val_ids], dtype=np.int64)
    valid_scatter = (mapped_rows >= 0) & (day_offsets >= 0) & (day_offsets < horizon)

    z_val = val_df.select(ridge_cols).to_numpy().astype(np.float64, copy=True)
    _impute_and_scale_chunk_inplace(z_val, impute_vals, scaler_mean, scaler_std)

    out_dfs: dict[float, pl.DataFrame] = {}
    for alpha in alpha_list:
        raw_val_preds = z_val @ coefs_by_alpha[alpha] + intercepts_by_alpha[alpha]
        clipped_val_preds = np.clip(raw_val_preds, 0.0, None).astype(np.float32)

        mat = np.zeros((len(canonical_ids), horizon), dtype=np.float32)
        mat[mapped_rows[valid_scatter], day_offsets[valid_scatter]] = clipped_val_preds[
            valid_scatter
        ]
        out_dfs[alpha] = _matrix_to_prediction_df(canonical_ids, mat)

    return out_dfs


def _build_prices_weight_window(
    meta_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    sell_prices_df: pl.DataFrame,
    weight_start_d: int,
    weight_end_d: int,
) -> np.ndarray:
    """Build (N_bottom, 28) sell_price matrix aligned to meta_df row order."""
    import polars as pl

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


def _resolve_baseline_splits(
    *,
    raw_dir: Path,
    project_cfg: dict[str, Any],
    folds: Sequence[str] | None = None,
    cv_splits: Sequence[SplitSpec] | None = None,
) -> list[SplitSpec]:
    """Resolve CV SplitSpecs for full M5 or synthetic small-max_d datasets."""
    if cv_splits is not None:
        return list(cv_splits)

    import polars as pl

    sales_path = Path(raw_dir) / "sales_train_evaluation.csv"
    max_d = 1941
    if sales_path.is_file():
        header_cols = pl.read_csv(sales_path, n_rows=0).columns
        d_nums = [int(c[2:]) for c in header_cols if c.startswith("d_") and c[2:].isdigit()]
        if d_nums:
            max_d = max(d_nums)

    if max_d < 1913:
        from m5_forecasting.metrics import _resolve_splits_for_max_d

        auto_cv, _ = _resolve_splits_for_max_d(max_d, None, None)
        if folds is None:
            return auto_cv
        auto_map = {sp.name: sp for sp in auto_cv}
        fallback_end = (
            (max_d - 2 * HORIZON_DAYS) if max_d >= 3 * HORIZON_DAYS else (max_d - HORIZON_DAYS)
        )
        return [
            auto_map[name]
            if name in auto_map
            else make_custom_split(
                name=str(name),
                train_end_d=fallback_end,
                horizon=HORIZON_DAYS,
                label=f"Custom-{name}",
            )
            for name in folds
        ]

    return (
        [get_split(name, project_cfg=project_cfg) for name in folds]
        if folds is not None
        else get_cv_splits(project_cfg=project_cfg)
    )


def run_statistical_baselines_cv(
    *,
    data_raw_dir: Path | None = None,
    outputs_dir: Path | None = None,
    folds: Sequence[str] | None = None,
    cv_splits: Sequence[SplitSpec] | None = None,
    models: Sequence[str] = ("m0a_snaive", "m0b_ma28", "m1a_croston_sba"),
    stores: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate and save stitched 3F CV predictions for M0a sNaive, M0b MA-28, M1a Croston/SBA."""
    import polars as pl

    from m5_forecasting.config import MemoryMonitor, get_repo_root, load_configs, resolve_work_paths

    t0 = time.perf_counter()
    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    work_paths = resolve_work_paths(project_cfg=configs["project"], repo_root=repo_root)

    raw_dir = Path(data_raw_dir) if data_raw_dir is not None else work_paths.data_raw_dir
    out_dir = Path(outputs_dir) if outputs_dir is not None else work_paths.outputs_dir
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    splits = _resolve_baseline_splits(
        raw_dir=raw_dir,
        project_cfg=configs["project"],
        folds=folds,
        cv_splits=cv_splits,
    )

    monitor = MemoryMonitor().start()
    sales_scan = pl.scan_csv(raw_dir / "sales_train_evaluation.csv")
    if stores is not None:
        sales_scan = sales_scan.filter(pl.col("store_id").is_in([str(s) for s in stores]))
    sales_df = sales_scan.collect()
    monitor.snapshot("after_read_sales_csv")

    canonical_ids = sales_df["id"].cast(pl.String).to_list()
    written_paths: dict[str, dict[str, str]] = {}
    timings_sec: dict[str, float] = {}

    for model_key in models:
        m_start = time.perf_counter()
        written_paths[model_key] = {}
        for split in splits:
            pred_df = predict_from_horizontal_df(sales_df, split=split, model_name=model_key)
            if pred_df["id"].to_list() != canonical_ids:
                raise AssertionError(f"ID alignment mismatch in {model_key} on {split.name}")
            out_path = preds_dir / f"{model_key}_{split.name}.parquet"
            pred_df.write_parquet(out_path)
            written_paths[model_key][split.name] = _rel_posix(out_path, repo_root)
        timings_sec[model_key] = round(time.perf_counter() - m_start, 4)
        monitor.snapshot(f"after_{model_key}")

    del sales_df
    gc.collect()
    timings_sec["total"] = round(time.perf_counter() - t0, 4)

    return {
        "models": list(models),
        "folds": [s.name for s in splits],
        "n_series": len(canonical_ids),
        "prediction_paths": written_paths,
        "peak_rss_gb": round(_current_peak_rss_gb(monitor.peak_rss_gb), 4),
        "timings_sec": timings_sec,
    }


def run_ridge_direct28_cv(
    *,
    base_by_store_dir: Path | None = None,
    data_raw_dir: Path | None = None,
    outputs_dir: Path | None = None,
    stores: Sequence[str] | None = None,
    folds: Sequence[str] | None = None,
    cv_splits: Sequence[SplitSpec] | None = None,
    alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
    chunk_size: int = 250_000,
    impute_strategy: str = "mean",
    feature_set: str = "full",
    exp_id: str = "m1b_ridge",
    metrics_filename: str = "m1b_ridge_cv.json",
) -> dict[str, Any]:
    """Run M1b Ridge Direct-28 across stores x CV folds x alphas, pick best alpha, save artifacts."""
    import polars as pl

    from m5_forecasting.config import MemoryMonitor, get_repo_root, load_configs, resolve_work_paths
    from m5_forecasting.features import build_store_features
    from m5_forecasting.metrics import WRMSSEEvaluator
    from m5_forecasting.prep import get_store_parquet_path

    t_start = time.perf_counter()
    alpha_list = _validate_alphas(alphas)
    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    project_cfg = configs["project"]
    work_paths = resolve_work_paths(project_cfg=project_cfg, repo_root=repo_root)

    raw_dir = Path(data_raw_dir) if data_raw_dir is not None else work_paths.data_raw_dir
    store_dir = (
        Path(base_by_store_dir) if base_by_store_dir is not None else work_paths.base_by_store_dir
    )
    out_dir = Path(outputs_dir) if outputs_dir is not None else work_paths.outputs_dir
    preds_dir = out_dir / "predictions"
    metrics_dir = out_dir / "metrics"
    preds_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    store_list = (
        [str(s) for s in stores]
        if stores is not None
        else [str(s) for s in project_cfg.get("stores", [])]
    )
    if not store_list:
        raise ValueError("No target stores specified for run_ridge_direct28_cv.")

    splits = _resolve_baseline_splits(
        raw_dir=raw_dir,
        project_cfg=project_cfg,
        folds=folds,
        cv_splits=cv_splits,
    )

    monitor = MemoryMonitor().start()

    # Load canonical metadata & evaluation/training slices once per fold with low memory.
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_meta_df = (
        pl.scan_csv(raw_dir / "sales_train_evaluation.csv")
        .filter(pl.col("store_id").is_in(store_list))
        .select(meta_cols)
        .collect()
    )
    canonical_ids = sales_meta_df["id"].cast(pl.String).to_list()
    meta_store_ids = sales_meta_df["store_id"].cast(pl.String).to_list()
    n_series = len(canonical_ids)

    store_to_global_indices: dict[str, np.ndarray] = {}
    store_to_canonical_ids: dict[str, list[str]] = {}
    for s_id in store_list:
        idxs = np.array(
            [i for i, st in enumerate(meta_store_ids) if st == s_id],
            dtype=np.int64,
        )
        if idxs.size == 0:
            raise ValueError(f"Store {s_id!r} has 0 series in sales_train_evaluation.csv")
        store_to_global_indices[s_id] = idxs
        store_to_canonical_ids[s_id] = [canonical_ids[int(i)] for i in idxs]

    calendar_df = pl.read_csv(raw_dir / "calendar.csv", null_values=["NA", ""])
    sell_prices_df = (
        pl.scan_csv(raw_dir / "sell_prices.csv")
        .filter(pl.col("store_id").is_in(store_list))
        .select(
            [
                pl.col("store_id").cast(pl.String),
                pl.col("item_id").cast(pl.String),
                pl.col("wm_yr_wk").cast(pl.Int32),
                pl.col("sell_price").cast(pl.Float64),
            ]
        )
        .collect()
    )
    monitor.snapshot("after_load_meta_prices")

    # Stitched predictions buffer: fold_name -> alpha -> (n_series, 28) float32 (~3.4 MB each).
    stitched_preds: dict[str, dict[float, np.ndarray]] = {}
    folds_by_alpha: dict[str, dict[str, dict[str, Any]]] = {str(alpha): {} for alpha in alpha_list}
    selected_features_recorded: list[str] = []
    fold_timings_sec: dict[str, float] = {}

    for split in splits:
        f_start = time.perf_counter()
        horizon = split.eval_end_d - split.eval_start_d + 1
        pred_cols = [f"F{h + 1}" for h in range(horizon)]
        stitched_preds[split.name] = {
            alpha: np.zeros((n_series, horizon), dtype=np.float32) for alpha in alpha_list
        }

        for store_id in store_list:
            pq_path = get_store_parquet_path(store_dir, store_id)
            if not pq_path.is_file():
                raise FileNotFoundError(f"Missing store Parquet partition: {pq_path}")

            base_df = pl.read_parquet(pq_path)
            feat_df, feature_cols, cat_cols = build_store_features(
                base_df=base_df,
                cutoff_d=split.train_end_d,
                horizon_shift=28,
                feature_set=feature_set,
            )
            del base_df
            gc.collect()

            if not selected_features_recorded:
                selected_features_recorded = select_ridge_feature_cols(feature_cols, cat_cols)

            store_preds_by_alpha = fit_predict_ridge_store(
                feat_df=feat_df,
                feature_cols=feature_cols,
                cat_cols=cat_cols,
                split=split,
                alphas=alpha_list,
                store_ids=store_to_canonical_ids[store_id],
                chunk_size=chunk_size,
                impute_strategy=impute_strategy,
            )
            global_idxs = store_to_global_indices[store_id]
            for alpha in alpha_list:
                arr = store_preds_by_alpha[alpha].select(pred_cols).to_numpy()
                stitched_preds[split.name][alpha][global_idxs, :] = arr

            del feat_df, store_preds_by_alpha
            gc.collect()
            monitor.snapshot(f"ridge_{split.name}_{store_id}")

        # Official 12-level WRMSSE evaluation for this fold across all candidate alphas.
        train_d_cols = [f"d_{d}" for d in range(split.train_start_d, split.train_end_d + 1)]
        eval_d_cols = [f"d_{d}" for d in range(split.eval_start_d, split.eval_end_d + 1)]
        fold_sales = (
            pl.scan_csv(raw_dir / "sales_train_evaluation.csv")
            .filter(pl.col("store_id").is_in(store_list))
            .select(["id", *train_d_cols, *eval_d_cols])
            .collect()
        )
        if fold_sales["id"].cast(pl.String).to_list() != canonical_ids:
            raise AssertionError("Row order mismatch while loading fold evaluation sales.")

        y_train_fold = fold_sales.select(train_d_cols).to_numpy().astype(np.float64, copy=False)
        y_eval_true = fold_sales.select(eval_d_cols).to_numpy().astype(np.float64, copy=False)
        del fold_sales
        gc.collect()

        prices_w = _build_prices_weight_window(
            meta_df=sales_meta_df,
            calendar_df=calendar_df,
            sell_prices_df=sell_prices_df,
            weight_start_d=split.weight_start_d,
            weight_end_d=split.weight_end_d,
        )
        evaluator = WRMSSEEvaluator.from_raw(
            meta_df=sales_meta_df,
            y_train=y_train_fold,
            prices_weight_window=prices_w,
        )
        del y_train_fold, prices_w
        gc.collect()

        for alpha in alpha_list:
            pred_mat = stitched_preds[split.name][alpha].astype(np.float64, copy=False)
            detailed = evaluator.evaluate_detailed(y_eval_true, pred_mat)
            folds_by_alpha[str(alpha)][split.name] = {
                "wrmsse": round(float(detailed["wrmsse"]), 6),
                "rmse": round(float(detailed["rmse"]), 6),
                "wape": round(float(detailed["wape"]), 6),
                "bias_pct": round(float(detailed["bias_pct"]), 6),
                "n_edge": int(detailed["n_edge"]),
                "level_wrmsse": {
                    str(lvl): round(float(val), 6)
                    for lvl, val in sorted(detailed["level_wrmsse"].items())
                },
            }

        del evaluator, y_eval_true
        gc.collect()
        fold_timings_sec[split.name] = round(time.perf_counter() - f_start, 4)
        monitor.snapshot(f"after_eval_{split.name}")

    del sell_prices_df, calendar_df, sales_meta_df
    gc.collect()

    mean_cv_wrmsse_by_alpha: dict[str, float] = {}
    for alpha in alpha_list:
        a_key = str(alpha)
        scores = [float(folds_by_alpha[a_key][s.name]["wrmsse"]) for s in splits]
        mean_cv_wrmsse_by_alpha[a_key] = round(float(np.mean(scores)), 6)

    best_alpha = min(alpha_list, key=lambda a: mean_cv_wrmsse_by_alpha[str(a)])
    best_alpha_key = str(best_alpha)

    prediction_paths: dict[str, str] = {}
    for split in splits:
        best_mat = stitched_preds[split.name][best_alpha]
        pred_df = _matrix_to_prediction_df(canonical_ids, best_mat)
        out_pq = preds_dir / f"{exp_id}_{split.name}.parquet"
        pred_df.write_parquet(out_pq)
        prediction_paths[split.name] = _rel_posix(out_pq, repo_root)

    total_sec = round(time.perf_counter() - t_start, 4)
    peak_rss_gb = round(_current_peak_rss_gb(monitor.peak_rss_gb), 4)

    summary: dict[str, Any] = {
        "exp_id": exp_id,
        "model_family": "ridge_direct28",
        "stores": store_list,
        "n_stores": len(store_list),
        "n_series": n_series,
        "folds": [s.name for s in splits],
        "alphas_evaluated": alpha_list,
        "impute_strategy": impute_strategy,
        "chunk_size": int(chunk_size),
        "feature_set": feature_set,
        "n_selected_features": len(selected_features_recorded),
        "selected_features": selected_features_recorded,
        "mean_cv_wrmsse_by_alpha": mean_cv_wrmsse_by_alpha,
        "best_alpha": float(best_alpha),
        "best_mean_cv_wrmsse": mean_cv_wrmsse_by_alpha[best_alpha_key],
        "best_alpha_folds": folds_by_alpha[best_alpha_key],
        "folds_by_alpha": folds_by_alpha,
        "prediction_paths": prediction_paths,
        "peak_rss_gb": peak_rss_gb,
        "timings_sec": {
            **fold_timings_sec,
            "total": total_sec,
        },
    }

    metrics_path = metrics_dir / metrics_filename
    metrics_path.write_text(json.dumps(summary, indent=2, sort_keys=False), encoding="utf-8")
    return summary


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.baselines",
        description="Run M0a/M0b/M1a statistical baselines and M1b Ridge Direct-28 3F CV.",
    )
    parser.add_argument(
        "--mode",
        choices=["statistical", "ridge", "all"],
        default="all",
        help="Which baseline group to execute.",
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--base-by-store-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--stores", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--alphas", nargs="+", type=float, default=list(DEFAULT_RIDGE_ALPHAS))
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--impute-strategy", choices=["mean", "median"], default="mean")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    stores = None
    if args.stores:
        stores = [s.strip() for tok in args.stores for s in str(tok).split(",") if s.strip()]
    folds = None
    if args.folds:
        folds = [f.strip() for tok in args.folds for f in str(tok).split(",") if f.strip()]

    result: dict[str, Any] = {}
    if args.mode in {"statistical", "all"}:
        result["statistical"] = run_statistical_baselines_cv(
            data_raw_dir=args.data_raw_dir,
            outputs_dir=args.outputs_dir,
            folds=folds,
            stores=stores,
        )
    if args.mode in {"ridge", "all"}:
        result["ridge"] = run_ridge_direct28_cv(
            base_by_store_dir=args.base_by_store_dir,
            data_raw_dir=args.data_raw_dir,
            outputs_dir=args.outputs_dir,
            stores=stores,
            folds=folds,
            alphas=args.alphas,
            chunk_size=args.chunk_size,
            impute_strategy=args.impute_strategy,
        )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

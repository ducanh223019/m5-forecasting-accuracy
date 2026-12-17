"""Vectorized NumPy statistical baselines (sNaive, MA-28, Croston/SBA)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from m5_forecasting.splits import HORIZON_DAYS, SplitSpec

if TYPE_CHECKING:
    import polars as pl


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
    if key in {"snaive", "m0a"}:
        return predict_snaive(y_train, horizon=horizon, **kwargs)
    if key in {"ma28", "m0b"}:
        return predict_ma28(y_train, horizon=horizon, **kwargs)
    if key in {"croston_sba", "m1a"}:
        params = {"variant": "sba", **kwargs}
        return predict_croston_sba(y_train, horizon=horizon, **params)
    if key == "croston":
        params = {"variant": "classic", **kwargs}
        return predict_croston_sba(y_train, horizon=horizon, **params)
    raise ValueError(f"Unknown baseline model: {model_name!r}")


def predict_from_horizontal_df(
    sales_df: pl.DataFrame,
    split: SplitSpec,
    model_name: str,
    **kwargs: Any,
) -> pl.DataFrame:
    """Generate (id, F1..F28) float32 baseline forecasts from a horizontal Polars DataFrame."""
    import polars as pl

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

    data: dict[str, Any] = {"id": sales_df.get_column("id")}
    for h in range(horizon):
        col_name = f"F{h + 1}"
        data[col_name] = pl.Series(name=col_name, values=preds[:, h], dtype=pl.Float32)
    return pl.DataFrame(data)

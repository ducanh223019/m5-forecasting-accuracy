"""Leak-free scikit-learn feature transformers shared between training and serving."""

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
    """Compute causal lag and rolling statistics strictly shifted by ``min_lag``.

    Prevents ``L3.1`` future-target leakage in direct 28-day horizon forecasting by
    rejecting any lag smaller than ``min_lag`` and shifting the target before
    computing rolling means and standard deviations.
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
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.min_lag = min_lag
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _validate_params(self) -> None:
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
        """Validate causal lag constraints and input columns."""
        _ = y
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Append causal lag and shifted rolling features, preserving input row order."""
        check_is_fitted(self)
        self._validate_params()
        required = [*self.group_cols, self.time_col, self.target_col]
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required column(s): {missing}")

        out = X.copy()
        out["__orig_pos__"] = np.arange(len(out), dtype=np.int64)
        sort_cols = [*self.group_cols, self.time_col]
        sorted_df = out.sort_values(sort_cols, kind="mergesort")

        group_keys = [sorted_df[col] for col in self.group_cols]
        grouped_target = sorted_df[self.target_col].groupby(group_keys, sort=False)

        for lag in self.lags:
            sorted_df[f"lag_{lag}"] = grouped_target.shift(lag)

        base_shifted = grouped_target.shift(self.min_lag)
        shifted_grouped = base_shifted.groupby(group_keys, sort=False)
        for window in self.rolling_windows:
            rolled = shifted_grouped.rolling(window=window, min_periods=1)
            sorted_df[f"roll_mean_{window}"] = rolled.mean().reset_index(
                level=list(range(len(self.group_cols))), drop=True
            )
            sorted_df[f"roll_std_{window}"] = (
                rolled.std(ddof=0)
                .reset_index(level=list(range(len(self.group_cols))), drop=True)
                .fillna(0.0)
            )

        restored = sorted_df.sort_values("__orig_pos__", kind="mergesort").drop(
            columns=["__orig_pos__"]
        )
        restored.index = X.index
        return restored


class InFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Leak-free smoothed target encoder with Leave-One-Out (LOO) ``fit_transform``.

    Fits group statistics strictly on the training fold slice. During ``fit_transform``,
    applies LOO smoothing so training rows never leak their own target (``L1.2``).
    During ``transform``, maps groups cleanly even when ``target_col`` is absent.
    """

    def __init__(
        self,
        group_cols: tuple[str, ...] = ("item_id", "store_id"),
        target_col: str = "sales",
        smoothing: float = 10.0,
        output_col: str = "te_sales",
    ) -> None:
        self.group_cols = group_cols
        self.target_col = target_col
        self.smoothing = smoothing
        self.output_col = output_col

    def _resolve_target(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None,
    ) -> np.ndarray:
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
        """Fit global mean and smoothed group statistics on training data."""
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
        denom = grouped["count"] + self.smoothing
        encoded = np.where(
            denom > 0,
            (grouped["sum"] + self.smoothing * self.global_mean_) / denom,
            self.global_mean_,
        )
        self.encoding_map_: dict[Any, float] = dict(zip(grouped.index, encoded))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode groups using fitted training statistics; unseen groups get ``global_mean_``."""
        check_is_fitted(self, ["global_mean_", "encoding_map_"])
        keys = self._group_key_series(X)
        out = X.copy()
        out[self.output_col] = keys.map(self.encoding_map_).fillna(self.global_mean_).astype(float)
        return out

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Fit full-fold stats for serving/val and return LOO-encoded training features."""
        self.fit(X, y)
        target = self._resolve_target(X, y)
        keys = self._group_key_series(X)

        sums = keys.map(self.group_sums_).to_numpy(dtype=np.float64)
        counts = keys.map(self.group_counts_).to_numpy(dtype=np.float64)

        loo_counts = counts - 1.0
        loo_sums = sums - target
        denom = loo_counts + self.smoothing

        loo_values = np.where(
            (counts <= 1.0) | (denom <= 0.0),
            self.global_mean_,
            (loo_sums + self.smoothing * self.global_mean_) / denom,
        )

        out = X.copy()
        out[self.output_col] = loo_values.astype(float)
        return out


class PriceCalendarTransformer(BaseEstimator, TransformerMixin):
    """Add deterministic cyclical calendar and causal price-momentum features."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> PriceCalendarTransformer:
        """Stateless fit marking transformer ready."""
        _ = X, y
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute cyclical calendar encodings and causal price dynamics without ``sales``."""
        check_is_fitted(self)
        out = X.copy()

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


def build_feature_pipeline(config: dict[str, Any] | None = None) -> Pipeline:
    """Build the shared scikit-learn feature pipeline for training and serving."""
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

    return Pipeline(
        steps=[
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
    )

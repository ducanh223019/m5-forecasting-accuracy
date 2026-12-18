"""Dataset layout validation, memory downcasting, temporal CV splitting, and Pandera contracts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandera.pandas as pa

from m5_forecasting.config import M5_FORECAST_HORIZON, M5Paths

RAW_DATA_FILES: tuple[str, ...] = (
    "calendar.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sell_prices.csv",
    "sample_submission.csv",
)


def validate_raw_data_layout(raw_dir: Path) -> dict[str, Path]:
    """Verify required M5 raw files exist without reading CSV contents.

    Parameters
    ----------
    raw_dir:
        Directory expected to contain the 5 raw M5 CSV files.

    Returns
    -------
    dict[str, Path]
        Mapping from canonical filename to resolved file path.

    Raises
    ------
    FileNotFoundError
        If ``raw_dir`` does not exist or any file in ``RAW_DATA_FILES`` is missing.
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
    """Return a copy of ``df`` with numeric columns safely downcasted to smaller types.

    Downcasts ``float64 -> float32`` and ``int64`` (or wide signed integers) to
    ``int32`` / ``int16`` / ``int8`` whenever min/max fit without overflow.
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
    """Build leak-free chronological train/val folds for M5 horizon forecasting.

    Parameters
    ----------
    day_indices:
        Sequence of integer day indices (e.g., ``1..1913``). Duplicates are removed and
        days are sorted ascending before splitting.
    n_splits:
        Number of chronological validation folds (each of length ``horizon``).
    horizon:
        Forecast horizon length in days per validation window.
    embargo_days:
        Minimum gap in days between ``max(train_d)`` and ``min(val_d)``.
    mode:
        ``"expanding"`` uses all prior eligible days; ``"rolling"`` caps training length
        at ``rolling_window_days``.
    rolling_window_days:
        Required positive integer when ``mode == "rolling"``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["fold", "d_num", "split"]`` where ``split`` is
        ``"train"`` or ``"val"``.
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

    first_val_start = len(unique_days) - n_splits * horizon
    records: list[dict[str, Any]] = []

    for fold in range(n_splits):
        val_start = first_val_start + fold * horizon
        val_end = val_start + horizon
        val_days = unique_days[val_start:val_end]
        min_val_day = int(val_days[0])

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
    """Return Pandera DataFrameSchema for ``calendar.csv``."""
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
    """Return Pandera DataFrameSchema for long-format M5 sales records."""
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
    """Return Pandera DataFrameSchema for ``sell_prices.csv``."""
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
    """Return Pandera DataFrameSchema for ``folds.csv``."""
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
    """Validate and save temporal CV folds to CSV."""
    validated = get_folds_schema().validate(folds_df)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(target_path, index=False)
    return target_path


def prepare_dataset(
    paths: M5Paths | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Guarded Stage 2/3 dataset preparation entrypoint."""
    _ = paths, config
    raise NotImplementedError("Stage 2/3 data execution is disabled prior to Gate 0–2 approval.")


if __name__ == "__main__":
    prepare_dataset()

"""Layer 1 tests: Pandera data contracts, dtype downcasting, and raw layout validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors as pa_errors
import pytest

from m5_forecasting.dataset import (
    RAW_DATA_FILES,
    build_temporal_folds,
    downcast_dtypes,
    get_calendar_schema,
    get_folds_schema,
    get_prices_schema,
    get_sales_long_schema,
    save_folds,
    validate_raw_data_layout,
)


def _make_valid_calendar() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
            "wm_yr_wk": [11101, 11101, 11101],
            "d": ["d_1", "d_2", "d_3"],
            "wday": [1, 2, 3],
            "month": [1, 1, 1],
            "year": [2011, 2011, 2011],
            "snap_CA": [0, 1, 0],
            "snap_TX": [1, 0, 0],
            "snap_WI": [0, 0, 1],
        }
    )


def _make_valid_sales_long() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["HOBBIES_1_001_CA_1_validation", "FOODS_3_090_TX_1_validation"],
            "item_id": ["HOBBIES_1_001", "FOODS_3_090"],
            "dept_id": ["HOBBIES_1", "FOODS_3"],
            "cat_id": ["HOBBIES", "FOODS"],
            "store_id": ["CA_1", "TX_1"],
            "state_id": ["CA", "TX"],
            "d_num": [1, 2],
            "sales": [0.0, 12.5],
        }
    )


def _make_valid_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1"],
            "item_id": ["HOBBIES_1_001", "FOODS_3_090"],
            "wm_yr_wk": [11101, 11102],
            "sell_price": [8.26, 1.25],
        }
    )


def _make_valid_folds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "d_num": [1, 2, 2, 3],
            "split": ["train", "val", "train", "val"],
        }
    )


def test_valid_synthetic_dataframes_pass_schemas() -> None:
    cal_df = _make_valid_calendar()
    sales_df = _make_valid_sales_long()
    prices_df = _make_valid_prices()
    folds_df = _make_valid_folds()

    assert len(get_calendar_schema().validate(cal_df)) == 3
    assert len(get_sales_long_schema().validate(sales_df)) == 2
    assert len(get_prices_schema().validate(prices_df)) == 2
    assert len(get_folds_schema().validate(folds_df)) == 4


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("wm_yr_wk", 9999),
        ("d", "day_1"),
        ("wday", 0),
        ("wday", 8),
        ("month", 0),
        ("month", 13),
        ("year", 2010),
        ("snap_CA", 2),
        ("snap_TX", -1),
        ("snap_WI", 3),
    ],
)
def test_calendar_schema_rejects_invalid_values(column: str, bad_value: object) -> None:
    df = _make_valid_calendar()
    df.loc[0, column] = bad_value
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        get_calendar_schema().validate(df)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("id", ""),
        ("item_id", ""),
        ("d_num", 0),
        ("sales", -1.0),
        ("sales", np.nan),
        ("sales", np.inf),
    ],
)
def test_sales_long_schema_rejects_invalid_values(column: str, bad_value: object) -> None:
    df = _make_valid_sales_long()
    df.loc[0, column] = bad_value
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        get_sales_long_schema().validate(df)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("store_id", ""),
        ("wm_yr_wk", 9000),
        ("sell_price", 0.0),
        ("sell_price", -2.5),
        ("sell_price", np.nan),
        ("sell_price", np.inf),
    ],
)
def test_prices_schema_rejects_invalid_values(column: str, bad_value: object) -> None:
    df = _make_valid_prices()
    df.loc[0, column] = bad_value
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        get_prices_schema().validate(df)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("fold", -1),
        ("d_num", 0),
        ("split", "test"),
    ],
)
def test_folds_schema_rejects_invalid_values(column: str, bad_value: object) -> None:
    df = _make_valid_folds()
    df.loc[0, column] = bad_value
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        get_folds_schema().validate(df)


def test_downcast_dtypes_shrinks_numeric_types_without_loss() -> None:
    df = pd.DataFrame(
        {
            "tiny_int": np.array([0, 1, 127], dtype=np.int64),
            "med_int": np.array([-1000, 0, 20000], dtype=np.int64),
            "wide_int": np.array([0, 100_000, 2_000_000], dtype=np.int64),
            "float_col": np.array([1.25, 2.5, 3.75], dtype=np.float64),
            "text_col": ["a", "b", "c"],
        }
    )

    downcasted = downcast_dtypes(df)
    assert downcasted is not df
    assert downcasted["tiny_int"].dtype == np.int8
    assert downcasted["med_int"].dtype == np.int16
    assert downcasted["wide_int"].dtype == np.int32
    assert downcasted["float_col"].dtype == np.float32
    assert downcasted["text_col"].tolist() == ["a", "b", "c"]

    np.testing.assert_array_equal(downcasted["tiny_int"].to_numpy(), df["tiny_int"].to_numpy())
    np.testing.assert_array_equal(downcasted["med_int"].to_numpy(), df["med_int"].to_numpy())
    np.testing.assert_array_equal(downcasted["wide_int"].to_numpy(), df["wide_int"].to_numpy())
    np.testing.assert_allclose(downcasted["float_col"].to_numpy(), df["float_col"].to_numpy())


def test_downcast_dtypes_handles_empty_dataframe() -> None:
    empty = pd.DataFrame({"a": pd.Series(dtype="int64"), "b": pd.Series(dtype="float64")})
    out = downcast_dtypes(empty)
    assert out.empty
    assert list(out.columns) == ["a", "b"]


def test_validate_raw_data_layout_passes_and_fails_cleanly(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        validate_raw_data_layout(missing_dir)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for fname in RAW_DATA_FILES[:-1]:
        (raw_dir / fname).write_text("", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=RAW_DATA_FILES[-1]):
        validate_raw_data_layout(raw_dir)

    (raw_dir / RAW_DATA_FILES[-1]).write_text("", encoding="utf-8")
    resolved = validate_raw_data_layout(raw_dir)
    assert set(resolved.keys()) == set(RAW_DATA_FILES)
    for fname, path in resolved.items():
        assert path == raw_dir / fname


def test_save_folds_validates_and_writes_csv(tmp_path: Path) -> None:
    folds_df = build_temporal_folds(list(range(1, 101)), n_splits=3, horizon=7)
    out_path = tmp_path / "processed" / "folds.csv"
    saved_path = save_folds(folds_df, out_path)
    assert saved_path == out_path
    assert saved_path.is_file()
    reloaded = pd.read_csv(saved_path)
    get_folds_schema().validate(reloaded)
    assert len(reloaded) == len(folds_df)

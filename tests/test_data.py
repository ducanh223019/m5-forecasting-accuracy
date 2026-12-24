"""Kiểm thử lớp 1: hợp đồng `Pandera`, ép kiểu giảm RAM, EDA GĐ 2 và cấu trúc dữ liệu thô.

Vị trí trong DAG `data -> train -> evaluate`: kiểm soát chất lượng đầu vào của bước `data`
(kế hoạch GĐ 2–3). Phụ trách: TV1 (`Data Engineering, EDA & Anti-Leakage Lead`).
Quy tắc chống rò rỉ chính: khóa cứng `d_1914..d_1941` (`L1.1`), tách số 0 cấu trúc trước ngày
mở bán, cắt giá theo `valid_end_day <= 1913` và giảm bộ nhớ (`Peak RAM < 12 GB`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors as pa_errors
import pytest
from PIL import Image

from m5_forecasting.dataset import (
    RAW_DATA_FILES,
    analyze_cv_seasonal_coverage,
    analyze_hierarchy_and_calendar_patterns,
    build_temporal_folds,
    classify_syntetos_boylan,
    compute_structural_zero_mask,
    downcast_dtypes,
    generate_stage2_eda_figures,
    generate_temporal_folds_artifact,
    get_calendar_schema,
    get_folds_schema,
    get_prices_schema,
    get_sales_long_schema,
    inspect_raw_tables,
    load_stage2_raw_tables,
    prepare_dataset,
    run_adversarial_validation,
    save_folds,
    validate_raw_data_layout,
)
from m5_forecasting.features import StructuralZeroTransformer, build_feature_pipeline


def _make_valid_calendar() -> pd.DataFrame:
    """Tạo bảng `calendar` tổng hợp hợp lệ gồm 3 ngày để kiểm thử schema `Pandera`."""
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
    """Tạo bảng `sales` dạng dài hợp lệ gồm 2 dòng để kiểm thử schema `Pandera`."""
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
    """Tạo bảng `sell_prices` tổng hợp hợp lệ để kiểm thử schema `Pandera`."""
    return pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1"],
            "item_id": ["HOBBIES_1_001", "FOODS_3_090"],
            "wm_yr_wk": [11101, 11102],
            "sell_price": [8.26, 1.25],
        }
    )


def _make_valid_folds() -> pd.DataFrame:
    """Tạo bảng `folds` tổng hợp hợp lệ gồm 2 `fold` để kiểm thử schema `Pandera`."""
    return pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "d_num": [1, 2, 2, 3],
            "split": ["train", "val", "train", "val"],
        }
    )


def test_valid_synthetic_dataframes_pass_schemas() -> None:
    """Kiểm tra cả 4 bảng dữ liệu tổng hợp hợp lệ đều vượt qua hợp đồng `Pandera`."""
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
    """Kiểm tra schema `calendar` từ chối tuần, nhãn ngày, thứ, tháng, năm và cờ `SNAP` sai."""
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
    """Kiểm tra schema `sales_long` chặn mã rỗng, `d_num<=0`, doanh số âm, `NaN` và `Inf`."""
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
    """Kiểm tra schema `sell_prices` từ chối mã cửa hàng rỗng, tuần sai và giá `<= 0`/`NaN`."""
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
    """Kiểm tra schema `folds` từ chối chỉ số `fold` âm, `d_num<=0` và nhãn `split` lạ."""
    df = _make_valid_folds()
    df.loc[0, column] = bad_value
    with pytest.raises((pa_errors.SchemaError, pa_errors.SchemaErrors)):
        get_folds_schema().validate(df)


def test_downcast_dtypes_shrinks_numeric_types_without_loss() -> None:
    """Kiểm tra `downcast_dtypes` thu gọn kiểu số giảm RAM (`< 12 GB`) không mất giá trị."""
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
    """Kiểm tra `downcast_dtypes` xử lý an toàn `DataFrame` rỗng mà giữ nguyên danh sách cột."""
    empty = pd.DataFrame({"a": pd.Series(dtype="int64"), "b": pd.Series(dtype="float64")})
    out = downcast_dtypes(empty)
    assert out.empty
    assert list(out.columns) == ["a", "b"]


def test_validate_raw_data_layout_passes_and_fails_cleanly(tmp_path: Path) -> None:
    """Kiểm tra xác thực sự tồn tại của đủ 5 tệp CSV thô M5 mà không cần đọc nội dung tệp."""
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
    """Kiểm tra `save_folds` xác thực schema `Pandera` trước khi ghi và đọc lại `folds.csv`."""
    folds_df = build_temporal_folds(list(range(1, 101)), n_splits=3, horizon=7)
    out_path = tmp_path / "processed" / "folds.csv"
    saved_path = save_folds(folds_df, out_path)
    assert saved_path == out_path
    assert saved_path.is_file()
    reloaded = pd.read_csv(saved_path)
    get_folds_schema().validate(reloaded)
    assert len(reloaded) == len(folds_df)


def _make_stage2_calendar(n_days: int = 12, start_day: int = 1) -> pd.DataFrame:
    """Tạo bảng `calendar` tổng hợp tất định cho dải ngày `d_{start_day}..d_{end}`.

    Tham số:
        n_days: Số ngày liên tiếp cần sinh.
        start_day: Chỉ số ngày bắt đầu (`d_num`).

    Trả về:
        Bảng `calendar` có sẵn sự kiện (kể cả ký tự đặc biệt) và cờ `SNAP` theo bang.
    """
    d_nums = np.arange(start_day, start_day + n_days, dtype=np.int64)
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D").strftime("%Y-%m-%d")
    wm_yr_wk = 11101 + ((d_nums - start_day) // 5)
    event_1 = [None] * n_days
    event_type_1 = [None] * n_days
    event_2 = [None] * n_days
    event_type_2 = [None] * n_days
    if n_days >= 2:
        event_1[1] = "SuperBowl"
        event_type_1[1] = "Sporting"
    if n_days >= 6:
        event_1[5] = "Mother's day"
        event_type_1[5] = "Cultural"
        event_2[5] = "Father's day"
        event_type_2[5] = "Cultural"
    return pd.DataFrame(
        {
            "date": list(dates),
            "wm_yr_wk": wm_yr_wk,
            "weekday": ["Saturday"] * n_days,
            "wday": ((d_nums - 1) % 7) + 1,
            "month": np.where((d_nums - start_day) < (n_days // 2), 2, 3),
            "year": np.full(n_days, 2011, dtype=np.int64),
            "d": [f"d_{int(d)}" for d in d_nums],
            "event_name_1": event_1,
            "event_type_1": event_type_1,
            "event_name_2": event_2,
            "event_type_2": event_type_2,
            "snap_CA": (d_nums % 2 == 0).astype(np.int64),
            "snap_TX": (d_nums % 3 == 0).astype(np.int64),
            "snap_WI": (d_nums % 5 == 0).astype(np.int64),
        }
    )


def _make_stage2_wide_sales(
    series_rows: list[tuple[str, str, str, str, str, list[int]]],
    day_order: list[int] | None = None,
) -> pd.DataFrame:
    """Tạo bảng `sales_train_validation` dạng rộng theo thứ tự cột ngày tùy chỉnh.

    Tham số:
        series_rows: Danh sách bộ `(item_id, dept_id, cat_id, store_id, state_id, sales)`.
        day_order: Thứ tự cột `d_*` muốn ghi để kiểm tra lỗi sắp xếp từ điển (`d_10` trước `d_2`).

    Trả về:
        `DataFrame` dạng rộng khớp định dạng thô của M5.
    """
    n_days = len(series_rows[0][5])
    order = day_order if day_order is not None else list(range(1, n_days + 1))
    records: list[dict[str, object]] = []
    for item_id, dept_id, cat_id, store_id, state_id, sales_vals in series_rows:
        row: dict[str, object] = {
            "id": f"{item_id}_{store_id}_validation",
            "item_id": item_id,
            "dept_id": dept_id,
            "cat_id": cat_id,
            "store_id": store_id,
            "state_id": state_id,
        }
        for d_idx in order:
            row[f"d_{d_idx}"] = sales_vals[d_idx - 1]
        records.append(row)
    return pd.DataFrame(records)


def test_load_stage2_raw_tables_reads_only_valid_files_and_guards_sealed_test(
    tmp_path: Path,
) -> None:
    """Kiểm tra nạp dữ liệu GĐ 2 ép kiểu, cắt giá và tuyệt đối không mở tệp test (`L1.1`)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Ngày `d_1..d_10` thuộc tuần `11101..11102`; ngày `d_11..d_12` thuộc tuần `11103`.
    cal_df = _make_stage2_calendar(n_days=12, start_day=1)
    cal_df.to_csv(raw_dir / "calendar.csv", index=False)

    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "CA_1", "TX_1"],
            "item_id": ["HOBBIES_1_001", "HOBBIES_1_001", "HOBBIES_1_001", "FOODS_3_090"],
            "wm_yr_wk": [11101, 11102, 11103, 11101],
            "sell_price": [5.25, 5.50, 9.99, 1.75],
        }
    )
    prices_df.to_csv(raw_dir / "sell_prices.csv", index=False)

    # Cố tình ghi `d_10` trước `d_2` nhằm bắt lỗi sắp xếp chuỗi thay vì theo số nguyên.
    shuffled_days = [1, 10, 2, 3, 4, 5, 6, 7, 8, 9]
    sales_df = _make_stage2_wide_sales(
        [
            ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA", [0, 1, 2, 0, 3, 1, 0, 2, 1, 4]),
            ("FOODS_3_090", "FOODS_3", "FOODS", "TX_1", "TX", [2, 0, 1, 3, 0, 2, 1, 0, 2, 1]),
        ],
        day_order=shuffled_days,
    )
    sales_df.to_csv(raw_dir / "sales_train_validation.csv", index=False)

    # Tệp `evaluation` và `submission` niêm phong cố tình hỏng: tuyệt đối không được mở (`L1.1`).
    (raw_dir / "sales_train_evaluation.csv").write_bytes(b"\x00\xffSEALED_CORRUPT_DO_NOT_READ")
    (raw_dir / "sample_submission.csv").write_bytes(b"\x00\xffSUBMISSION_SENTINEL")

    loaded_cal, loaded_prices, loaded_sales = load_stage2_raw_tables(
        raw_dir=raw_dir,
        valid_end_day=10,
    )
    assert loaded_cal["wday"].dtype == np.int8
    assert loaded_cal["snap_CA"].dtype == np.int8
    assert loaded_prices["sell_price"].dtype == np.float32
    assert loaded_prices["wm_yr_wk"].max() <= 11102
    assert 11103 not in set(loaded_prices["wm_yr_wk"].tolist())
    assert loaded_sales["d_1"].dtype in (np.int8, np.int16, np.int32)
    assert [f"d_{i}" for i in range(1, 11)] == [
        c for c in sorted(
            [col for col in loaded_sales.columns if col.startswith("d_")],
            key=lambda x: int(x.split("_")[1]),
        )
    ]

    with pytest.raises(ValueError, match="1913"):
        load_stage2_raw_tables(raw_dir=raw_dir, valid_end_day=1914)

    with pytest.raises(ValueError):
        load_stage2_raw_tables(raw_dir=raw_dir, valid_end_day=5)

    # Dù giữ mặc định `valid_end_day=1913`, cột rò rỉ `d_1914` vẫn phải bị từ chối (`L1.1`).
    leaked_sales = sales_df.copy()
    leaked_sales["d_1914"] = 1
    leaked_sales.to_csv(raw_dir / "sales_train_validation.csv", index=False)
    with pytest.raises(ValueError):
        load_stage2_raw_tables(raw_dir=raw_dir)


def test_inspect_raw_tables_contract_and_n_rows_validation() -> None:
    """Kiểm tra thống kê kiểm tra nhanh 3 bảng thô M5 và bắt lỗi khi `n_rows <= 0`."""
    cal_df = _make_stage2_calendar(n_days=60, start_day=1)
    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1"] * 6 + ["TX_1"] * 6,
            "item_id": ["ITEM_1"] * 6 + ["ITEM_2"] * 6,
            "wm_yr_wk": [11101 + i for i in range(6)] * 2,
            "sell_price": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 2,
        }
    )
    sales_df = _make_stage2_wide_sales(
        [
            ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", [0, 1, 2, 3, 4]),
            ("ITEM_2", "HOBBIES_1", "HOBBIES", "TX_1", "TX", [0, 0, 5, 0, 1]),
        ]
    )

    with pytest.raises(ValueError, match="n_rows"):
        inspect_raw_tables(cal_df, prices_df, sales_df, n_rows=0)

    diag = inspect_raw_tables(cal_df, prices_df, sales_df, n_rows=50)
    assert set(diag.keys()) == {"calendar", "sell_prices", "sales_train_validation"}

    cal_info = diag["calendar"]
    assert cal_info["shape"] == cal_df.shape
    assert cal_info["inspected_rows"] == 50
    assert len(cal_info["head_sample"]) == 50
    assert cal_info["null_counts"]["event_name_1"] == int(cal_df["event_name_1"].isna().sum())
    assert cal_info["d_min"] == "d_1"
    assert cal_info["d_max"] == "d_60"
    assert cal_info["date_min"] == str(cal_df["date"].min())
    assert cal_info["date_max"] == str(cal_df["date"].max())
    assert cal_info["event_name_1_non_null"] == 2
    assert cal_info["event_name_2_non_null"] == 1
    assert len(cal_info["event_special_char_examples"]) >= 1

    price_info = diag["sell_prices"]
    assert price_info["shape"] == prices_df.shape
    assert price_info["inspected_rows"] == 12
    assert len(price_info["head_sample"]) == 12
    assert price_info["sell_price_min"] == pytest.approx(1.0)
    assert price_info["sell_price_median"] == pytest.approx(3.5)
    assert price_info["sell_price_max"] == pytest.approx(6.0)
    assert price_info["n_unique_store_item"] == 2

    sales_info = diag["sales_train_validation"]
    assert sales_info["shape"] == sales_df.shape
    assert sales_info["inspected_rows"] == 2
    assert sales_info["n_day_cols"] == 5
    assert sales_info["first_day_col"] == "d_1"
    assert sales_info["last_day_col"] == "d_5"
    assert sales_info["min_sales"] == 0
    assert sales_info["max_sales"] == 5
    assert sales_info["n_unique_items"] == 2
    assert sales_info["n_unique_stores"] == 2
    assert sales_info["n_unique_cats"] == 2
    assert sales_info["n_unique_depts"] == 2
    assert sales_info["n_unique_states"] == 2


def test_compute_structural_zero_mask_separates_zeros_and_catches_duplicates() -> None:
    """Kiểm tra tách số 0 cấu trúc khỏi số 0 nhu cầu theo tuần mở bán và bắt khóa trùng."""
    # Tuần: `d_1..d_5` -> `11101`, `d_6..d_10` -> `11102`, `d_11` -> `11103`.
    cal_df = _make_stage2_calendar(n_days=11, start_day=1)
    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1", "WI_1"],
            "item_id": ["ITEM_A", "ITEM_B", "ITEM_C"],
            "wm_yr_wk": [11102, 11101, 11103],  # ITEM_C chỉ có giá sau mốc cắt d_10!
            "sell_price": [2.0, 3.0, 4.0],
        }
    )
    # Đặt `d_10` trước `d_2` để phát hiện lỗi sắp xếp cột ngày theo thứ tự từ điển.
    shuffled_days = [1, 10, 2, 3, 4, 5, 6, 7, 8, 9]
    sales_df = _make_stage2_wide_sales(
        [
            # Mở bán từ tuần `11102` (`d_6..d_10`): 5 số 0 cấu trúc, 3 số 0 nhu cầu, 2 dương.
            ("ITEM_A", "FOODS_1", "FOODS", "CA_1", "CA", [0, 0, 0, 0, 0, 0, 2, 0, 3, 0]),
            # Mở bán từ tuần `11101` (`d_1..d_10`): 0 số 0 cấu trúc, 5 số 0 nhu cầu, 5 dương.
            ("ITEM_B", "HOBBIES_1", "HOBBIES", "TX_1", "TX", [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]),
            # Chưa có giá trước `valid_end_day=10`: toàn bộ 10 ô là số 0 cấu trúc.
            ("ITEM_C", "HOUSEHOLD_1", "HOUSEHOLD", "WI_1", "WI", [0] * 10),
        ],
        day_order=shuffled_days,
    )

    res = compute_structural_zero_mask(sales_df, cal_df, prices_df, valid_end_day=10)
    assert res["dup_id_count"] == 0
    assert res["dup_item_store_count"] == 0
    assert res["dup_price_key_count"] == 0
    assert res["total_cells"] == 30
    assert res["active_cells"] == 15
    assert res["structural_zero_cells"] == 15
    assert res["unreleased_nonzero_cells"] == 0
    assert res["demand_zero_cells"] == 8
    assert res["nonzero_cells"] == 7
    assert res["overall_zero_rate"] == pytest.approx(23.0 / 30.0)
    assert res["structural_zero_rate"] == pytest.approx(15.0 / 30.0)
    assert res["structural_zero_share_of_zeros"] == pytest.approx(15.0 / 23.0)
    assert res["active_demand_zero_rate"] == pytest.approx(8.0 / 15.0)

    mask = res["active_mask"]
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == bool
    assert mask.shape == (3, 10)
    assert not mask[0, :5].any()
    assert mask[0, 5:].all()
    assert mask[1, :].all()
    assert not mask[2, :].any()
    assert not res["per_category"].empty
    assert not res["per_state"].empty
    assert not res["release_df"].empty

    # Kiểm tra phát hiện khóa trùng trong cả bảng `sales` và bảng `sell_prices`.
    dup_sales = pd.concat([sales_df, sales_df.iloc[[0]]], ignore_index=True)
    dup_prices = pd.concat([prices_df, prices_df.iloc[[0]]], ignore_index=True)
    dup_res = compute_structural_zero_mask(dup_sales, cal_df, dup_prices, valid_end_day=10)
    assert dup_res["dup_id_count"] == 1
    assert dup_res["dup_item_store_count"] == 1
    assert dup_res["dup_price_key_count"] == 1

    # Vượt quá `valid_end_day` hoặc trần `1913` (`L1.1`) phải ném `ValueError`.
    with pytest.raises(ValueError):
        compute_structural_zero_mask(sales_df, cal_df, prices_df, valid_end_day=9)
    with pytest.raises(ValueError):
        compute_structural_zero_mask(sales_df, cal_df, prices_df, valid_end_day=1914)


def test_classify_syntetos_boylan_classes_edge_cases_and_active_mask() -> None:
    """Kiểm tra phân lớp SBC (`ADI=1.32`, `CV²=0.49`), biên đơn/0 và dịch chuyển `active_mask`."""
    shuffled_days = [1, 10, 2, 3, 4, 5, 6, 7, 8, 9]
    sales_df = _make_stage2_wide_sales(
        [
            ("SMOOTH", "FOODS_1", "FOODS", "CA_1", "CA", [2] * 10),
            ("ERRATIC", "FOODS_1", "FOODS", "CA_2", "CA", [1] * 9 + [20]),
            ("INTERMITTENT", "HOBBIES_1", "HOBBIES", "TX_1", "TX", [2, 0, 0, 2, 0, 0, 2, 0, 0, 0]),
            ("LUMPY", "HOBBIES_1", "HOBBIES", "TX_2", "TX", [1, 0, 0, 1, 0, 0, 20, 0, 0, 0]),
            (
                "SINGLE_SALE",
                "HOUSEHOLD_1",
                "HOUSEHOLD",
                "WI_1",
                "WI",
                [0, 0, 5, 0, 0, 0, 0, 0, 0, 0],
            ),
            ("ZERO_SALE", "HOUSEHOLD_1", "HOUSEHOLD", "WI_2", "WI", [0] * 10),
            ("LATE_RELEASE", "FOODS_2", "FOODS", "CA_3", "CA", [0, 0, 0, 0, 0, 2, 2, 2, 2, 2]),
        ],
        day_order=shuffled_days,
    )

    active_mask = np.ones((7, 10), dtype=bool)
    active_mask[5, :] = False  # Biên `active_days == 0` trên chuỗi `ZERO_SALE`.
    active_mask[6, :5] = False  # `LATE_RELEASE` chỉ hoạt động trong `d_6..d_10`.

    res = classify_syntetos_boylan(sales_df, active_mask=active_mask)
    sbc_df = res["series_sbc_df"].set_index("item_id")

    assert sbc_df.loc["SMOOTH", "overall_sbc_class"] == "Smooth"
    assert sbc_df.loc["ERRATIC", "overall_sbc_class"] == "Erratic"
    assert sbc_df.loc["INTERMITTENT", "overall_sbc_class"] == "Intermittent"
    assert sbc_df.loc["LUMPY", "overall_sbc_class"] == "Lumpy"

    # Biên bán đúng 1 lần duy nhất: `CV² == 0.0` (không sinh `NaN`).
    assert sbc_df.loc["SINGLE_SALE", "overall_sbc_class"] == "Intermittent"
    assert float(sbc_df.loc["SINGLE_SALE", "overall_cv2"]) == pytest.approx(0.0)

    # Biên không bán được đơn vị nào và biên `active_days == 0`.
    assert sbc_df.loc["ZERO_SALE", "overall_sbc_class"] == "Intermittent"
    assert np.isinf(float(sbc_df.loc["ZERO_SALE", "overall_adi"]))
    assert float(sbc_df.loc["ZERO_SALE", "overall_cv2"]) == pytest.approx(0.0)
    assert sbc_df.loc["ZERO_SALE", "active_sbc_class"] == "Intermittent"
    assert np.isinf(float(sbc_df.loc["ZERO_SALE", "active_adi"]))
    assert float(sbc_df.loc["ZERO_SALE", "active_cv2"]) == pytest.approx(0.0)

    # Dịch chuyển lớp khi lọc số 0 cấu trúc: `LATE_RELEASE` đổi từ `Intermittent` sang `Smooth`.
    assert sbc_df.loc["LATE_RELEASE", "overall_sbc_class"] == "Intermittent"
    assert sbc_df.loc["LATE_RELEASE", "active_sbc_class"] == "Smooth"

    assert res["overall_counts"]["Smooth"] == 1
    assert res["active_counts"]["Smooth"] == 2
    assert sum(res["overall_counts"].values()) == 7
    assert sum(res["overall_pct"].values()) == pytest.approx(100.0)
    assert sum(res["active_pct"].values()) == pytest.approx(100.0)
    assert res["zero_demand_series_count"] >= 1
    assert res["zero_active_days_series_count"] >= 1
    assert not res["by_category_overall"].empty
    assert not res["by_category_active"].empty
    for stat_key in ("p50", "p75", "p90", "p95", "p99", "max", "mean", "std", "skewness"):
        assert stat_key in res["sales_quantiles"]


def test_analyze_hierarchy_and_calendar_patterns_additivity_and_cutoffs() -> None:
    """Kiểm tra tính cộng dồn 12 cấp phân cấp, lịch/`SNAP` và mốc cắt giá `valid_end_day`."""
    cal_df = _make_stage2_calendar(n_days=15, start_day=1)
    # Ngày `1..15` thuộc tuần `11101..11103`; đặt `valid_end_day=10` (tuần `11101..11102`)
    # và chèn giá cực đoan ở tuần `11103` để kiểm chứng cắt giá trước tương lai.
    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1"],
            "item_id": ["ITEM_1", "ITEM_1", "ITEM_2", "ITEM_2"],
            "wm_yr_wk": [11101, 11102, 11101, 11103],
            "sell_price": [2.0, 2.5, 4.0, 999.0],
        }
    )
    sales_df = _make_stage2_wide_sales(
        [
            ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", [2, 3, 1, 4, 2, 5, 1, 2, 3, 4]),
            ("ITEM_2", "HOBBIES_1", "HOBBIES", "TX_1", "TX", [1, 0, 2, 1, 3, 0, 2, 1, 2, 3]),
        ]
    )

    res = analyze_hierarchy_and_calendar_patterns(
        sales_val_df=sales_df,
        calendar_df=cal_df,
        prices_df=prices_df,
        valid_end_day=10,
    )
    assert res["n_series"] > 2
    assert res["max_level_sum_abs_diff"] <= 1e-3
    assert not res["wday_profile"].empty
    assert not res["month_profile"].empty
    assert not res["event_lift_df"].empty
    assert not res["snap_lift_df"].empty
    assert not res["price_summary_df"].empty
    # Giá `999.0` của tuần `11103` (sau mốc cắt) không được lọt vào `price_summary_df`.
    numeric_vals = res["price_summary_df"].select_dtypes(include=[np.number]).to_numpy()
    assert float(np.nanmax(numeric_vals)) < 100.0


def test_run_adversarial_validation_guards_exclusions_and_determinism() -> None:
    """Kiểm tra `adversarial validation` loại cột rò rỉ thời gian, chặn cửa sổ chồng và tất định."""
    cal_df = _make_stage2_calendar(n_days=24, start_day=1)
    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1", "WI_1", "CA_2"],
            "item_id": ["ITEM_1", "ITEM_2", "ITEM_3", "ITEM_4", "ITEM_5", "ITEM_6"],
            "wm_yr_wk": [11101, 11101, 11102, 11101, 11101, 11102],
            "sell_price": [2.0, 3.0, 4.0, 5.0, 1.5, 6.0],
        }
    )
    rng = np.random.default_rng(42)
    series_rows = [
        ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", rng.integers(0, 5, size=24).tolist()),
        ("ITEM_2", "FOODS_2", "FOODS", "CA_1", "CA", rng.integers(0, 4, size=24).tolist()),
        ("ITEM_3", "HOBBIES_1", "HOBBIES", "TX_1", "TX", rng.integers(0, 3, size=24).tolist()),
        ("ITEM_4", "HOUSEHOLD_1", "HOUSEHOLD", "TX_1", "TX", rng.integers(0, 6, size=24).tolist()),
    ]
    sales_df = _make_stage2_wide_sales(series_rows)

    with pytest.raises(ValueError):
        run_adversarial_validation(sales_df, cal_df, prices_df, recent_window=(1886, 1914))
    with pytest.raises(ValueError):
        run_adversarial_validation(
            sales_df, cal_df, prices_df, recent_window=(13, 24), prior_window=(1, 13)
        )
    with pytest.raises(ValueError):
        run_adversarial_validation(
            sales_df, cal_df, prices_df, recent_window=(13, 24), prior_window=(0, 12)
        )

    res_1 = run_adversarial_validation(
        sales_df,
        cal_df,
        prices_df,
        recent_window=(13, 24),
        prior_window=(1, 12),
        seed=42,
    )
    res_2 = run_adversarial_validation(
        sales_df,
        cal_df,
        prices_df,
        recent_window=(13, 24),
        prior_window=(1, 12),
        seed=42,
    )

    assert res_1["roc_auc"] == res_2["roc_auc"]
    assert res_1["roc_auc_no_month"] == res_2["roc_auc_no_month"]
    assert res_1["fold_aucs"] == res_2["fold_aucs"]
    assert res_1["fold_aucs_no_month"] == res_2["fold_aucs_no_month"]
    assert 0.0 <= float(res_1["roc_auc"]) <= 1.0
    assert 0.0 <= float(res_1["roc_auc_no_month"]) <= 1.0
    assert len(res_1["fold_aucs"]) == 5
    assert len(res_1["fold_aucs_no_month"]) == 5
    assert res_1["n_rows"] == 96
    assert res_1["n_series"] == 4
    assert res_1["pos_rate"] == pytest.approx(0.5)

    # Các cột định danh thời gian/đích phải bị loại khỏi đặc trưng để đo đúng dịch chuyển phân phối.
    forbidden = {
        "sales",
        "d_num",
        "d",
        "date",
        "id",
        "wm_yr_wk",
        "year",
        "weeks_since_release",
        "is_recent_val",
    }
    assert forbidden.issubset(set(res_1["excluded_cols"]))
    top_df = pd.DataFrame(res_1["top_features"])
    top_no_month_df = pd.DataFrame(res_1["top_features_no_month"])
    if "feature" in top_df.columns:
        assert forbidden.isdisjoint(set(top_df["feature"]))
    if "feature" in top_no_month_df.columns:
        assert forbidden.isdisjoint(set(top_no_month_df["feature"]))
        assert "month" not in set(top_no_month_df["feature"])


def test_analyze_cv_seasonal_coverage_uses_only_calendar_and_folds() -> None:
    """Kiểm tra phân tích bao phủ mùa vụ CV chỉ dùng `calendar` và `folds` (không chạm `sales`)."""
    cal_df = _make_stage2_calendar(n_days=200, start_day=1750)
    folds_df = build_temporal_folds(list(range(1750, 1914)), n_splits=5, horizon=28)

    coverage = analyze_cv_seasonal_coverage(
        calendar_df=cal_df,
        folds_df=folds_df,
        test_start_day=1914,
        test_end_day=1941,
    )
    assert isinstance(coverage, dict)
    assert len(coverage) > 0


def test_generate_stage2_eda_figures_writes_four_300dpi_pngs(tmp_path: Path) -> None:
    """Kiểm tra sinh đúng 4 biểu đồ EDA GĐ 2 chuẩn `300 dpi` và từ chối dict thiếu khóa."""
    cal_df = _make_stage2_calendar(n_days=24, start_day=1)
    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1"],
            "item_id": ["ITEM_1", "ITEM_2"],
            "wm_yr_wk": [11101, 11102],
            "sell_price": [2.0, 3.5],
        }
    )
    rng = np.random.default_rng(42)
    sales_df = _make_stage2_wide_sales(
        [
            ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", rng.integers(0, 5, size=24).tolist()),
            ("ITEM_2", "HOBBIES_1", "HOBBIES", "TX_1", "TX", rng.integers(0, 3, size=24).tolist()),
        ]
    )

    struct_res = compute_structural_zero_mask(sales_df, cal_df, prices_df, valid_end_day=24)
    sbc_res = classify_syntetos_boylan(sales_df, active_mask=struct_res["active_mask"])
    hier_res = analyze_hierarchy_and_calendar_patterns(
        sales_df, cal_df, prices_df, valid_end_day=24
    )
    adv_res = run_adversarial_validation(
        sales_df, cal_df, prices_df, recent_window=(13, 24), prior_window=(1, 12), seed=42
    )
    eda_results: dict[str, object] = {
        "structural_zeros": struct_res,
        "sbc": sbc_res,
        "hierarchy_calendar": hier_res,
        "adversarial": adv_res,
    }

    figures_dir = tmp_path / "figures"
    with pytest.raises(ValueError):
        generate_stage2_eda_figures({"sbc": sbc_res}, figures_dir=figures_dir)

    written = generate_stage2_eda_figures(eda_results, figures_dir=figures_dir, dpi=300)
    expected_names = [
        "eda_zero_inflation_sbc.png",
        "eda_hierarchy_calendar_snap.png",
        "eda_structural_zeros_and_prices.png",
        "eda_adversarial_validation.png",
    ]
    assert [p.name for p in written] == expected_names
    for fig_path in written:
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 1000
        with Image.open(fig_path) as img:
            dpi_info = img.info.get("dpi")
            assert dpi_info is not None
            assert dpi_info[0] == pytest.approx(300.0, abs=1.5)
            assert dpi_info[1] == pytest.approx(300.0, abs=1.5)


def test_generate_temporal_folds_artifact_with_isolated_configs(tmp_path: Path) -> None:
    """Kiểm tra sinh `folds.csv` từ cấu hình cô lập, đảm bảo `embargo` và chặn `d_1914` (`L1.1`)."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "base.yaml").write_text(
        "project:\n  seed: 42\n  horizon: 7\ndata:\n  valid_end_day: 100\n",
        encoding="utf-8",
    )
    (cfg_dir / "cv_temporal.yaml").write_text(
        "cv:\n  n_splits: 3\n  horizon: 7\n  embargo_days: 2\n"
        "  mode: expanding\n  rolling_window_days: null\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "processed" / "folds.csv"
    saved = generate_temporal_folds_artifact(
        configs_dir=cfg_dir,
        output_path=out_path,
        valid_end_day=100,
    )
    assert saved == out_path
    assert saved.is_file()

    reloaded = pd.read_csv(saved)
    get_folds_schema().validate(reloaded)
    assert reloaded["fold"].nunique() == 3
    assert reloaded["d_num"].max() == 100
    for fold_id in range(3):
        sub = reloaded[reloaded["fold"] == fold_id]
        val_d = sub[sub["split"] == "val"]["d_num"]
        train_d = sub[sub["split"] == "train"]["d_num"]
        assert len(val_d) == 7
        assert int(val_d.min()) - int(train_d.max()) - 1 == 2

    with pytest.raises(ValueError, match="1913"):
        generate_temporal_folds_artifact(
            configs_dir=cfg_dir,
            output_path=out_path,
            valid_end_day=1914,
        )


def test_prepare_dataset_unlocks_stage3_preserves_locked_folds_and_guards_test(
    tmp_path: Path,
) -> None:
    """Kiểm tra `prepare_dataset()` mở khóa GĐ 3, bảo toàn `folds.csv` đã khóa và chặn `L1.1`."""
    from m5_forecasting.config import M5Paths
    from m5_forecasting.dataset import validate_locked_folds_frame

    raw_dir = tmp_path / "data_raw"
    raw_dir.mkdir()
    (raw_dir / ".gitkeep").write_text("", encoding="utf-8")

    cal_df = _make_stage2_calendar(n_days=30, start_day=1)
    cal_df.to_csv(raw_dir / "calendar.csv", index=False)

    prices_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "TX_1"],
            "item_id": ["ITEM_1", "ITEM_2"],
            "wm_yr_wk": [11101, 11101],
            "sell_price": [2.5, 4.0],
        }
    )
    prices_df.to_csv(raw_dir / "sell_prices.csv", index=False)

    sales_df = _make_stage2_wide_sales(
        [
            ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", [1 + (d % 4) for d in range(30)]),
            ("ITEM_2", "HOBBIES_1", "HOBBIES", "TX_1", "TX", [2 + (d % 3) for d in range(30)]),
        ]
    )
    sales_df.to_csv(raw_dir / "sales_train_validation.csv", index=False)
    # Cố tình ghi tệp hỏng cho evaluation/submission để chứng minh không bao giờ mở (`L1.1`).
    (raw_dir / "sales_train_evaluation.csv").write_bytes(b"\x00\xffSEALED_TEST_DO_NOT_OPEN")
    (raw_dir / "sample_submission.csv").write_bytes(b"\x00\xffSUBMISSION_SENTINEL")

    paths = M5Paths.from_root(tmp_path)
    cfg = {
        "data": {"valid_end_day": 30},
        "cv": {"n_splits": 2, "horizon": 5, "embargo_days": 0, "mode": "expanding"},
    }

    # Lần 1: chưa có folds.csv -> sinh mới và kiểm định hợp đồng.
    res_1 = prepare_dataset(paths=paths, config=cfg)
    assert res_1["folds_created"] is True
    assert res_1["n_folds"] == 2
    assert res_1["n_series"] == 2
    assert res_1["valid_end_day"] == 30
    folds_path = Path(res_1["folds_path"])
    assert folds_path.is_file()
    first_content = folds_path.read_text(encoding="utf-8")

    # Lần 2: folds.csv đã tồn tại -> chỉ kiểm định, tuyệt đối không ghi đè tệp đã khóa.
    res_2 = prepare_dataset(paths=paths, config=cfg)
    assert res_2["folds_created"] is False
    assert folds_path.read_text(encoding="utf-8") == first_content

    # Kiểm tra bắt lỗi vi phạm rò rỉ L1.1 / L3.1 / L3.2 trong `validate_locked_folds_frame`.
    bad_l11 = pd.DataFrame(
        {"fold": [0, 0, 0], "d_num": [1, 2, 31], "split": ["train", "train", "val"]}
    )
    with pytest.raises(ValueError, match="L1.1"):
        validate_locked_folds_frame(bad_l11, valid_end_day=30)

    bad_l31 = pd.DataFrame(
        {"fold": [0, 0, 0], "d_num": [1, 5, 5], "split": ["train", "train", "val"]}
    )
    with pytest.raises(ValueError, match="L3.1"):
        validate_locked_folds_frame(bad_l31, valid_end_day=30)

    bad_l32 = pd.DataFrame(
        {
            "fold": [0, 0, 0, 1, 1, 1],
            "d_num": [1, 2, 5, 1, 2, 5],
            "split": ["train", "train", "val", "train", "train", "val"],
        }
    )
    with pytest.raises(ValueError, match="L3.2"):
        validate_locked_folds_frame(bad_l32, valid_end_day=30)

    # Kiểm tra bắt lỗi trùng `(fold, d_num)` (`L1.4`), lệch horizon và vi phạm `embargo_days`.
    bad_dup_train = pd.DataFrame(
        {"fold": [0, 0, 0, 0], "d_num": [1, 2, 2, 5], "split": ["train", "train", "train", "val"]}
    )
    with pytest.raises(ValueError, match="L1.4"):
        validate_locked_folds_frame(bad_dup_train, valid_end_day=30)

    bad_dup_val = pd.DataFrame(
        {"fold": [0, 0, 0, 0], "d_num": [1, 2, 5, 5], "split": ["train", "train", "val", "val"]}
    )
    with pytest.raises(ValueError, match="L1.4"):
        validate_locked_folds_frame(bad_dup_val, valid_end_day=30)

    bad_horizon = pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 1, 1, 1],
            "d_num": [1, 2, 3, 4, 1, 2, 5],
            "split": ["train", "train", "val", "val", "train", "train", "val"],
        }
    )
    with pytest.raises(ValueError, match="Inconsistent validation horizon"):
        validate_locked_folds_frame(bad_horizon, valid_end_day=30)

    bad_embargo = pd.DataFrame(
        {"fold": [0, 0, 0], "d_num": [1, 5, 6], "split": ["train", "train", "val"]}
    )
    with pytest.raises(ValueError, match="L3.1"):
        validate_locked_folds_frame(bad_embargo, valid_end_day=30, embargo_days=2)

    # Kiểm tra `prepare_dataset()` gộp sâu `base.yaml` + `cv_temporal.yaml` với `config` bộ phận.
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "base.yaml").write_text(
        "project:\n  seed: 42\ndata:\n  valid_end_day: 30\n",
        encoding="utf-8",
    )
    (cfg_dir / "cv_temporal.yaml").write_text(
        "cv:\n  n_splits: 4\n  horizon: 4\n  embargo_days: 2\n"
        "  mode: expanding\n  folds_filename: custom_folds.csv\n",
        encoding="utf-8",
    )
    partial_res = prepare_dataset(paths=paths, config={"cv": {"n_splits": 2}})
    assert partial_res["folds_created"] is True
    assert Path(partial_res["folds_path"]).name == "custom_folds.csv"
    assert partial_res["n_folds"] == 2
    partial_folds = pd.read_csv(partial_res["folds_path"])
    f0 = partial_folds[partial_folds["fold"] == 0]
    gap = int(f0[f0["split"] == "val"]["d_num"].min()) - int(
        f0[f0["split"] == "train"]["d_num"].max()
    )
    assert gap - 1 == 2


def test_structural_zero_transformer_and_pipeline_integration() -> None:
    """Kiểm tra `StructuralZeroTransformer` nhân quả khi phục vụ và tích hợp vào `Pipeline`."""
    bad_df = pd.DataFrame({"store_id": ["CA_1"], "item_id": ["I1"]})
    with pytest.raises(ValueError):
        StructuralZeroTransformer().fit(bad_df)

    no_price_df = pd.DataFrame({"store_id": ["CA_1"], "item_id": ["I1"], "wm_yr_wk": [11101]})
    with pytest.raises(ValueError):
        StructuralZeroTransformer().fit(no_price_df)

    train_df = pd.DataFrame(
        {
            "id": ["I1_CA_1"] * 3 + ["I2_CA_1"] * 2,
            "store_id": ["CA_1"] * 5,
            "item_id": ["I1", "I1", "I1", "I2", "I2"],
            "wm_yr_wk": [11101, 11102, 11103, 11101, 11103],
            "sell_price": [np.nan, 2.5, 2.5, 0.0, 3.0],
            "sales": [0.0, 4.0, 2.0, 0.0, 1.0],
        }
    )

    t_price = StructuralZeroTransformer().fit(train_df)
    # Khung phục vụ nhân quả không có `sales` hay `sell_price`, kèm SKU lạ (`UNSEEN`).
    serve_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "CA_1", "CA_1", "CA_1", "TX_9"],
            "item_id": ["I1", "I1", "I1", "I2", "I2", "UNSEEN"],
            "wm_yr_wk": [11101, 11102, 11103, 11102, 11103, 11105],
        }
    )
    served = t_price.transform(serve_df)
    assert served["is_released"].dtype == np.int8
    assert served["is_released"].tolist() == [0, 1, 1, 0, 1, 0]
    assert "is_structural_zero" not in served.columns

    # Truyền trực tiếp `release_df` tại bước `fit()` và tại hàm khởi tạo `__init__()`.
    release_df = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1"],
            "item_id": ["I1", "I2"],
            "first_wm_yr_wk": [11102, 11103],
        }
    )
    t_fit_rel = StructuralZeroTransformer().fit(no_price_df, release_df=release_df)
    assert t_fit_rel.transform(serve_df)["is_released"].tolist() == [0, 1, 1, 0, 1, 0]

    t_init_rel = StructuralZeroTransformer(
        release_df=release_df,
        include_diagnostic_col=True,
    ).fit(no_price_df)
    # Bỏ qua cột chẩn đoán an toàn khi phục vụ vì không có `sales`.
    assert "is_structural_zero" not in t_init_rel.transform(serve_df).columns
    # Sinh cột chẩn đoán khi bảng đầu vào có `sales`.
    diag_out = t_init_rel.transform(train_df)
    assert diag_out["is_structural_zero"].dtype == np.int8
    assert diag_out["is_structural_zero"].tolist() == [1, 0, 0, 1, 0]

    # Tích hợp `Pipeline`: mặc định tắt, chỉ bật khi `include_structural_zero_flag=True`.
    default_pipe = build_feature_pipeline()
    assert not any(isinstance(step, StructuralZeroTransformer) for _, step in default_pipe.steps)

    flagged_pipe = build_feature_pipeline({"features": {"include_structural_zero_flag": True}})
    assert any(isinstance(step, StructuralZeroTransformer) for _, step in flagged_pipe.steps)
    pipe_df = pd.DataFrame(
        {
            "id": ["I1_CA_1"] * 35,
            "item_id": ["I1"] * 35,
            "store_id": ["CA_1"] * 35,
            "d_num": list(range(1, 36)),
            "wm_yr_wk": [11101 + (i // 7) for i in range(35)],
            "wday": [((d - 1) % 7) + 1 for d in range(1, 36)],
            "month": [1] * 35,
            "sell_price": [np.nan] * 7 + [2.0] * 28,
            "sales": [0.0] * 7 + [float(i) for i in range(1, 29)],
        }
    )
    pipe_out = flagged_pipe.fit_transform(pipe_df)
    assert pipe_out["is_released"].dtype == np.int8
    assert pipe_out["is_released"].iloc[:7].tolist() == [0] * 7
    assert pipe_out["is_released"].iloc[7:].tolist() == [1] * 28
    assert "lag_28" in pipe_out.columns
    assert "te_sales" in pipe_out.columns

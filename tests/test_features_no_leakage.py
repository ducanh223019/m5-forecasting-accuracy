"""Kiểm thử chống rò rỉ, loại bỏ nhóm đặc trưng, giá nhân quả, mã hóa theo fold và khóa tập test."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest


def _make_synthetic_store_base_df(
    *,
    n_days: int = 430,
    cutoff_d: int = 392,
) -> Any:
    """Tạo DataFrame gốc nhiều mặt hàng mang tính tất định cho kiểm thử chống rò rỉ FE."""
    pl = pytest.importorskip("polars")

    start_date = dt.date(2011, 1, 29)
    rows: list[dict[str, Any]] = []
    # Mặt hàng 0: đủ lịch sử, giá biến thiên theo tuần + giá null giữa vòng đời
    # Mặt hàng 1: khác dept/cat, giá cố định (kiểm thử price_expanding_std == 0.0)
    # Mặt hàng 2: ra mắt muộn tại cutoff_d - 5, có event_name_2 vào một ngày cụ thể
    item_specs = [
        (0, 0, 0, 1),
        (1, 1, 1, 1),
        (2, 0, 0, cutoff_d - 5),
    ]
    for item_code, dept_code, cat_code, release_d in item_specs:
        release_wk = 11101 + (release_d - 1) // 7
        for d in range(release_d, n_days + 1):
            cur_date = start_date + dt.timedelta(days=d - 1)
            wk = 11101 + (d - 1) // 7
            wk_idx = wk - 11101
            if item_code == 0:
                if 105 <= d <= 111:
                    price: float | None = None
                else:
                    price = round(2.0 + 0.5 * (wk_idx % 4) + 0.02 * (wk_idx // 10), 4)
            elif item_code == 1:
                price = 3.5
            else:
                price = round(4.0 + 0.25 * (wk_idx % 3), 4)

            sales_val = float(((d * 3 + item_code * 5) % 11) if (d % 3 != 0) else 0)
            rows.append(
                {
                    "id": f"ITEM_{item_code}_CA_1_evaluation",
                    "item_id_code": item_code,
                    "dept_id_code": dept_code,
                    "cat_id_code": cat_code,
                    "store_id_code": 0,
                    "state_id_code": 0,
                    "d": d,
                    "date": cur_date,
                    "wm_yr_wk": wk,
                    "release_wm_yr_wk": release_wk,
                    "wday": ((d - 1) % 7) + 1,
                    "month": cur_date.month,
                    "year": cur_date.year,
                    "event_name_1_code": 1 if d == 15 else 0,
                    "event_type_1_code": 1 if d == 15 else 0,
                    "event_name_2_code": 2 if d == 20 else 0,
                    "event_type_2_code": 1 if d == 20 else 0,
                    "snap_CA": 1 if d % 10 == 1 else 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                    "snap_active": 1 if d % 10 == 1 else 0,
                    "sales": sales_val,
                    "sell_price": price,
                }
            )

    return pl.DataFrame(rows).with_columns(
        pl.col("item_id_code").cast(pl.Int16),
        pl.col("dept_id_code").cast(pl.Int8),
        pl.col("cat_id_code").cast(pl.Int8),
        pl.col("store_id_code").cast(pl.Int8),
        pl.col("state_id_code").cast(pl.Int8),
        pl.col("d").cast(pl.Int16),
        pl.col("wm_yr_wk").cast(pl.Int16),
        pl.col("release_wm_yr_wk").cast(pl.Int16),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("event_name_1_code").cast(pl.Int8),
        pl.col("event_type_1_code").cast(pl.Int8),
        pl.col("event_name_2_code").cast(pl.Int8),
        pl.col("event_type_2_code").cast(pl.Int8),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
        pl.col("snap_active").cast(pl.Int8),
        pl.col("sales").cast(pl.Float32),
        pl.col("sell_price").cast(pl.Float32),
    )


@pytest.mark.parametrize("horizon_shift", [7, 14, 21, 28])
def test_future_sentinel_all_horizon_shifts(horizon_shift: int) -> None:
    """Chốt tương lai: làm nhiễu sales[d > cutoff_d] và sell_price[wk > wk(cutoff_d+28)] không được làm thay đổi bất kỳ đặc trưng nào."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import build_store_features, validate_feature_frame

    cutoff_d = 392
    base_df = _make_synthetic_store_base_df(n_days=440, cutoff_d=cutoff_d)
    wk_horizon_end = 11101 + (cutoff_d + 28 - 1) // 7

    df_clean, feature_cols, cat_cols = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=horizon_shift, feature_set="full"
    )
    validate_feature_frame(df_clean, feature_cols, cat_cols)

    # Xác minh bất biến độ trễ: lag nhỏ nhất >= horizon_shift, có lag_364, cấm lag_365.
    lag_nums = [int(c.split("_")[1]) for c in feature_cols if c.startswith("lag_")]
    assert lag_nums, "Cần có các cột lag"
    assert min(lag_nums) >= horizon_shift
    assert 364 in lag_nums
    assert 365 not in lag_nums
    assert df_clean["d"].max() <= cutoff_d + 28

    # Làm nhiễu toàn bộ doanh số tương lai (d > cutoff_d) và giá sau chân trời (wm_yr_wk > wk(cutoff_d + 28)).
    corrupted_df = base_df.with_columns(
        pl.when(pl.col("d") > cutoff_d)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sales"))
        .alias("sales"),
        pl.when(pl.col("wm_yr_wk") > wk_horizon_end)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sell_price"))
        .alias("sell_price"),
    )

    df_corrupted, fcols_corrupted, cats_corrupted = build_store_features(
        corrupted_df, cutoff_d=cutoff_d, horizon_shift=horizon_shift, feature_set="full"
    )
    assert fcols_corrupted == feature_cols
    assert cats_corrupted == cat_cols
    assert df_corrupted.height == df_clean.height

    for col in feature_cols:
        a = df_clean[col].to_numpy()
        b = df_corrupted[col].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), (
            f"Phát hiện rò rỉ tương lai ở {col!r} với horizon_shift={horizon_shift}"
        )

    # Với ngày > cutoff_d + horizon_shift, lag_{horizon_shift} phải là null (sales > cutoff_d đã bị che).
    if horizon_shift < 28:
        after_mask = df_clean.filter(
            (pl.col("item_id_code") == 0) & (pl.col("d") == cutoff_d + horizon_shift + 1)
        )
        assert after_mask.height == 1
        assert after_mask[f"lag_{horizon_shift}"][0] is None


def test_ablation_flags_toggling() -> None:
    """Xác minh cả 6 cờ ablation_flags bật/tắt độc lập đúng nhóm đặc trưng tương ứng."""
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import (
        ENC_FEATURE_COLS,
        PRICE_FEATURE_COLS,
        SPARSITY_FEATURE_COLS,
        build_store_features,
        validate_feature_frame,
    )

    cutoff_d = 392
    base_df = _make_synthetic_store_base_df(n_days=420, cutoff_d=cutoff_d)

    df_full, full_cols, full_cats = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )
    assert "roll_mean_ratio_7_28" in full_cols
    assert "week_of_year" in full_cols
    assert "has_event_2" in full_cols
    assert "price_expanding_std" in full_cols
    assert "enc_cat_mean" in full_cols
    assert "enc_item_wday_mean" in full_cols
    assert "zero_rate_56" in full_cols
    assert df_full.schema["week_of_year"] == pl.Int8
    assert df_full.schema["has_event_2"] == pl.Int8

    # Tắt độc lập từng cờ ablation.
    toggle_expectations = [
        ("use_lags", [c for c in full_cols if c.startswith("lag_")]),
        (
            "use_rolling",
            [c for c in full_cols if c.startswith("roll_mean_") or c.startswith("roll_std_")],
        ),
        (
            "use_calendar_events",
            ["event_name_1_code", "event_type_1_code", "snap_active", "has_event", "has_event_2"],
        ),
        ("use_price", list(PRICE_FEATURE_COLS)),
        ("use_enc", list(ENC_FEATURE_COLS)),
        ("use_sparsity", list(SPARSITY_FEATURE_COLS)),
    ]

    for flag_name, expected_dropped in toggle_expectations:
        df_sub, sub_cols, sub_cats = build_store_features(
            base_df,
            cutoff_d=cutoff_d,
            horizon_shift=28,
            ablation_flags={flag_name: False},
            feature_set="full",
        )
        validate_feature_frame(df_sub, sub_cols, sub_cats)
        for col in expected_dropped:
            assert col not in sub_cols, f"{col!r} phải bị loại bỏ khi {flag_name}=False"
        # Tất cả các cột khác vẫn phải giữ nguyên.
        expected_remaining = [c for c in full_cols if c not in set(expected_dropped)]
        assert sub_cols == expected_remaining

    # Tắt cả 6 cờ chỉ giữ lại các đặc trưng lịch cốt lõi và định danh.
    all_false = {k: False for k, _ in toggle_expectations}
    df_core, core_cols, core_cats = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, ablation_flags=all_false, feature_set="full"
    )
    validate_feature_frame(df_core, core_cols, core_cats)
    assert set(core_cats) == {"item_id_code", "dept_id_code", "cat_id_code", "wday", "month"}
    assert set(core_cols) == set(core_cats) | {
        "is_weekend",
        "day_of_month",
        "week_of_year",
        "is_christmas",
    }


def test_fold_bounded_encodings_analytical_and_invariance() -> None:
    """Xác minh các cột enc_* khớp chính xác thống kê d <= cutoff_d và bất biến trước doanh số tương lai."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import ENC_FEATURE_COLS, build_store_features

    cutoff_1 = 350
    cutoff_2 = 392
    base_df = _make_synthetic_store_base_df(n_days=420, cutoff_d=cutoff_2)

    df_f1, fcols_f1, _ = build_store_features(
        base_df, cutoff_d=cutoff_1, horizon_shift=28, feature_set="full"
    )
    for col in ENC_FEATURE_COLS:
        assert col in fcols_f1
        assert df_f1.schema[col] == pl.Float32
        assert df_f1[col].null_count() == 0
        assert np.all(np.isfinite(df_f1[col].to_numpy()))

    # So sánh với giá trị chuẩn tính độc lập chỉ trên miền d <= cutoff_1.
    tr = base_df.filter(pl.col("d") <= cutoff_1)
    item0_sales = tr.filter(pl.col("item_id_code") == 0)["sales"].to_numpy().astype(np.float64)
    dept0_sales = tr.filter(pl.col("dept_id_code") == 0)["sales"].to_numpy().astype(np.float64)
    cat1_sales = tr.filter(pl.col("cat_id_code") == 1)["sales"].to_numpy().astype(np.float64)
    item0_wday3 = (
        tr.filter((pl.col("item_id_code") == 0) & (pl.col("wday") == 3))["sales"]
        .to_numpy()
        .astype(np.float64)
    )

    eval_item0_w3 = df_f1.filter(
        (pl.col("item_id_code") == 0) & (pl.col("d") > cutoff_1) & (pl.col("wday") == 3)
    )
    assert eval_item0_w3.height >= 1
    assert np.isclose(
        float(eval_item0_w3["enc_item_mean"][0]), float(np.mean(item0_sales)), atol=1e-5
    )
    assert np.isclose(
        float(eval_item0_w3["enc_item_std"][0]), float(np.std(item0_sales, ddof=1)), atol=1e-5
    )
    assert np.isclose(
        float(eval_item0_w3["enc_dept_mean"][0]), float(np.mean(dept0_sales)), atol=1e-5
    )
    assert np.isclose(
        float(eval_item0_w3["enc_item_wday_mean"][0]), float(np.mean(item0_wday3)), atol=1e-5
    )

    eval_cat1 = df_f1.filter((pl.col("cat_id_code") == 1) & (pl.col("d") > cutoff_1))
    assert np.isclose(float(eval_cat1["enc_cat_mean"][0]), float(np.mean(cat1_sales)), atol=1e-5)

    # Làm nhiễu mạnh doanh số d > cutoff_1 phải giữ toàn bộ enc_* không đổi tại cutoff_1,
    # nhưng làm thay đổi chúng khi cutoff_d dịch sang cutoff_2 (chứng minh phạm vi giới hạn theo fold).
    boosted_df = base_df.with_columns(
        pl.when(pl.col("d") > cutoff_1)
        .then(pl.col("sales") + 500.0)
        .otherwise(pl.col("sales"))
        .cast(pl.Float32)
        .alias("sales")
    )
    df_f1_boosted, _, _ = build_store_features(
        boosted_df, cutoff_d=cutoff_1, horizon_shift=28, feature_set="full"
    )
    for col in ENC_FEATURE_COLS:
        assert np.array_equal(df_f1[col].to_numpy(), df_f1_boosted[col].to_numpy())

    df_f2_orig, _, _ = build_store_features(
        base_df, cutoff_d=cutoff_2, horizon_shift=28, feature_set="full"
    )
    df_f2_boosted, _, _ = build_store_features(
        boosted_df, cutoff_d=cutoff_2, horizon_shift=28, feature_set="full"
    )
    # Tại cutoff_2, miền d thuộc (cutoff_1, cutoff_2] đã vào trong fold nên enc_item_mean phải tăng.
    orig_m = float(df_f2_orig.filter(pl.col("item_id_code") == 0)["enc_item_mean"][0])
    boost_m = float(df_f2_boosted.filter(pl.col("item_id_code") == 0)["enc_item_mean"][0])
    assert boost_m > orig_m + 10.0


def test_causal_price_expanding_std_and_momentum_finiteness_and_non_leakage() -> None:
    """Xác minh công thức, tính hữu hạn và tính nhân quả của price_expanding_std và price_momentum_4w/52w."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import PRICE_FEATURE_COLS, build_store_features

    # Xây dựng 60 tuần (420 ngày) với một cú tăng giá đột biến tại tuần chỉ số 57 (sau tuần 55).
    n_weeks = 60
    n_days = n_weeks * 7
    cutoff_d = 385  # cuối tuần 55; đánh giá phủ các tuần 56..59
    start_date = dt.date(2011, 1, 29)
    weekly_prices_item0 = [2.0 + (0.5 if w % 3 == 0 else 0.0) for w in range(n_weeks)]
    weekly_prices_item0[57] = 50.0  # cú sốc giá tương lai tại tuần chỉ số 57

    rows: list[dict[str, Any]] = []
    for item_code in (0, 1):
        for d in range(1, n_days + 1):
            w_idx = (d - 1) // 7
            cur_date = start_date + dt.timedelta(days=d - 1)
            # Mặt hàng 1 có giá không đổi (kiểm thử chặn >=0 trước căn bậc hai -> độ lệch chuẩn đúng bằng 0.0).
            price = weekly_prices_item0[w_idx] if item_code == 0 else 5.0
            if item_code == 0 and w_idx == 10:
                price = float("nan")  # kiểm thử điền xuôi nhân quả cho giá trị NaN
            rows.append(
                {
                    "id": f"ITEM_{item_code}_CA_1_evaluation",
                    "item_id_code": item_code,
                    "dept_id_code": 0,
                    "cat_id_code": 0,
                    "store_id_code": 0,
                    "state_id_code": 0,
                    "d": d,
                    "date": cur_date,
                    "wm_yr_wk": 11101 + w_idx,
                    "release_wm_yr_wk": 11101,
                    "wday": ((d - 1) % 7) + 1,
                    "month": cur_date.month,
                    "year": cur_date.year,
                    "event_name_1_code": 0,
                    "event_type_1_code": 0,
                    "event_name_2_code": 0,
                    "event_type_2_code": 0,
                    "snap_CA": 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                    "snap_active": 0,
                    "sales": float(d % 5),
                    "sell_price": price,
                }
            )

    base_df = pl.DataFrame(rows).with_columns(
        pl.col("item_id_code").cast(pl.Int16),
        pl.col("dept_id_code").cast(pl.Int8),
        pl.col("cat_id_code").cast(pl.Int8),
        pl.col("store_id_code").cast(pl.Int8),
        pl.col("state_id_code").cast(pl.Int8),
        pl.col("d").cast(pl.Int16),
        pl.col("wm_yr_wk").cast(pl.Int16),
        pl.col("release_wm_yr_wk").cast(pl.Int16),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("event_name_1_code").cast(pl.Int8),
        pl.col("event_type_1_code").cast(pl.Int8),
        pl.col("event_name_2_code").cast(pl.Int8),
        pl.col("event_type_2_code").cast(pl.Int8),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
        pl.col("snap_active").cast(pl.Int8),
        pl.col("sales").cast(pl.Float32),
        pl.col("sell_price").cast(pl.Float32),
    )

    df_feat, _, _ = build_store_features(base_df, cutoff_d=cutoff_d, horizon_shift=28)

    for col in PRICE_FEATURE_COLS:
        arr = df_feat[col].to_numpy()
        assert df_feat.schema[col] == pl.Float32
        assert np.all(np.isfinite(arr)), f"Có giá trị không hữu hạn ở cột {col!r}"

    # Mặt hàng 1 giá cố định phải có expanding_std bằng đúng 0.0 và momentum bằng đúng 1.0 ở mọi nơi.
    item1 = df_feat.filter(pl.col("item_id_code") == 1)
    assert np.allclose(item1["price_expanding_std"].to_numpy(), 0.0, atol=1e-6)
    assert np.allclose(item1["price_momentum_4w"].to_numpy(), 1.0, atol=1e-6)
    assert np.allclose(item1["price_momentum_52w"].to_numpy(), 1.0, atol=1e-6)

    # Kiểm tra nhân quả: tuần chỉ số 55 (trước cú sốc 50.0 ở tuần 57) phải khớp đúng lịch sử các tuần 0..55.
    eff_prices = list(weekly_prices_item0)
    eff_prices[10] = eff_prices[9]  # điền xuôi nhân quả tại tuần 10
    p_hist_55 = np.array(eff_prices[:56], dtype=np.float64)
    expected_std_55 = float(np.std(p_hist_55, ddof=1))
    expected_mom4_55 = float(p_hist_55[-1] / np.mean(p_hist_55[-4:]))
    expected_mom52_55 = float(p_hist_55[-1] / np.mean(p_hist_55[-52:]))

    row_w55 = df_feat.filter((pl.col("item_id_code") == 0) & (pl.col("wm_yr_wk") == 11101 + 55))
    assert row_w55.height == 7
    assert np.isclose(
        float(row_w55["price_expanding_std"][0]), expected_std_55, rtol=1e-4, atol=1e-4
    )
    assert np.isclose(
        float(row_w55["price_momentum_4w"][0]), expected_mom4_55, rtol=1e-5, atol=1e-5
    )
    assert np.isclose(
        float(row_w55["price_momentum_52w"][0]), expected_mom52_55, rtol=1e-5, atol=1e-5
    )

    # Tuần đầu tiên có count=1 -> price_expanding_std phải bằng 0.0 (không NaN do ddof=1).
    row_w0 = df_feat.filter((pl.col("item_id_code") == 0) & (pl.col("wm_yr_wk") == 11101))
    assert float(row_w0["price_expanding_std"][0]) == 0.0


def test_locked_test_no_early_stopping() -> None:
    """Xác nhận train_lgbm.py từ chối valid_sets/early_stopping khi split.is_locked_test là True."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.features import build_store_features
    from m5_forecasting.splits import make_custom_split
    from m5_forecasting.train_lgbm import train_store_lgbm, validate_locked_test_policy

    cutoff_d = 392
    locked_split = make_custom_split(
        name="locked_test_synthetic",
        train_end_d=cutoff_d,
        horizon=28,
        is_locked_test=True,
    )
    assert locked_split.is_locked_test is True

    base_df = _make_synthetic_store_base_df(n_days=cutoff_d + 28, cutoff_d=cutoff_d)
    feat_df, feature_cols, cat_cols = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )

    # 1) Từ chối trực tiếp tại hàm kiểm tra chính sách.
    with pytest.raises(ValueError, match="use_early_stopping"):
        validate_locked_test_policy(
            locked_split, store_id="CA_1", use_early_stopping=True, num_boost_round=5
        )
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        validate_locked_test_policy(
            locked_split, store_id="CA_1", early_stopping_rounds=10, num_boost_round=5
        )
    with pytest.raises(ValueError, match="valid_sets"):
        validate_locked_test_policy(
            locked_split, store_id="CA_1", valid_sets=["dummy_val"], num_boost_round=5
        )
    with pytest.raises(ValueError, match="num_boost_round|frozen_iterations"):
        validate_locked_test_policy(locked_split, store_id="CA_1")

    # 2) Từ chối trên toàn luồng train_store_lgbm đối với locked_test.
    with pytest.raises(ValueError, match="use_early_stopping"):
        train_store_lgbm(
            store_id="CA_1",
            feat_df=feat_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            split=locked_split,
            use_early_stopping=True,
            num_boost_round=5,
        )
    with pytest.raises(ValueError, match="valid_sets"):
        train_store_lgbm(
            store_id="CA_1",
            feat_df=feat_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            split=locked_split,
            valid_sets=["forbidden_val"],
            num_boost_round=5,
        )
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        train_store_lgbm(
            store_id="CA_1",
            feat_df=feat_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            split=locked_split,
            early_stopping_rounds=5,
            num_boost_round=5,
        )

    # 3) Nhánh locked_test hợp lệ: valid_sets=None, không early stopping, truyền rõ frozen_iterations.
    # Đồng thời làm nhiễu doanh số đánh giá locked_test để xác minh huấn luyện KHÔNG BAO GIỜ đọc nhãn locked_test.
    corrupted_eval_feat = feat_df.with_columns(
        pl.when(pl.col("d") > cutoff_d)
        .then(pl.lit(float("nan"), dtype=pl.Float32))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    res_a = train_store_lgbm(
        store_id="CA_1",
        feat_df=feat_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        split=locked_split,
        frozen_iterations={"CA_1": 6},
        use_early_stopping=False,
        valid_sets=None,
        log_evaluation_period=0,
        seed=42,
    )
    res_b = train_store_lgbm(
        store_id="CA_1",
        feat_df=corrupted_eval_feat,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        split=locked_split,
        frozen_iterations={"CA_1": 6},
        use_early_stopping=False,
        valid_sets=None,
        log_evaluation_period=0,
        seed=42,
    )
    assert res_a["best_iteration"] == 6
    assert res_a["store_wrmsse"] is None
    assert res_a["evals_result"] == {}
    f_cols = [f"F{h}" for h in range(1, 29)]
    p_a = res_a["pred_df"].select(f_cols).to_numpy()
    p_b = res_b["pred_df"].select(f_cols).to_numpy()
    assert np.all(np.isfinite(p_a)) and np.all(p_a >= 0.0)
    assert np.array_equal(p_a, p_b)

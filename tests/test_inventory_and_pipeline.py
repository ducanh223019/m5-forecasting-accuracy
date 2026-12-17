"""Kiểm thử giải tích cho inventory_sim, M1b Ridge, eda_plots và CLI run_pipeline."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_tree(root: Path) -> set[tuple[str, int]]:
    if not root.exists():
        return set()
    return {
        (p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*") if p.is_file()
    }


def test_inventory_newsvendor_params_h_daily_invariance_and_exact_cr_zstar() -> None:
    """Xác minh c_s=0.25*p, h_daily=c_s/(7*r) hoàn toàn bất biến theo L và giá trị chính xác CR/z*."""
    np = pytest.importorskip("numpy")
    scipy_stats = pytest.importorskip("scipy.stats")
    from m5_forecasting.inventory_sim import compute_newsvendor_params

    prices = np.array([2.0, 4.0, 10.0], dtype=np.float64)
    for r in (3, 4, 5):
        p_l3 = compute_newsvendor_params(
            prices, lead_time_days=3, cost_ratio_r=r, gross_margin=0.25
        )
        p_l7 = compute_newsvendor_params(
            prices, lead_time_days=7, cost_ratio_r=r, gross_margin=0.25
        )

        expected_cs = 0.25 * prices
        expected_h = expected_cs / (7.0 * float(r))

        assert np.allclose(p_l3["c_s"], expected_cs, atol=1e-12)
        assert np.allclose(p_l7["c_s"], expected_cs, atol=1e-12)
        # Chi phí lưu kho theo ngày BẮT BUỘC phải bất biến với thời gian giao hàng L.
        assert np.allclose(p_l3["h_daily"], expected_h, atol=1e-12)
        assert np.allclose(p_l7["h_daily"], expected_h, atol=1e-12)
        assert np.allclose(p_l3["h_daily"], p_l7["h_daily"], atol=1e-12)

        for lead_l, params in ((3, p_l3), (7, p_l7)):
            expected_cr = (7.0 * float(r)) / (7.0 * float(r) + float(lead_l))
            expected_z = float(scipy_stats.norm.ppf(expected_cr))
            assert np.isclose(params["critical_ratio"], expected_cr, atol=1e-12)
            assert np.isclose(params["z_star"], expected_z, atol=1e-12)
            # Xác nhận đồng nhất thức đại số CR = c_s / (c_s + h_daily * L).
            cr_from_costs = expected_cs / (expected_cs + expected_h * float(lead_l))
            assert np.allclose(params["critical_ratio_array"], cr_from_costs, atol=1e-12)

        # L lớn hơn làm giảm CR và z* (do h_daily * L tăng trong khi c_s cố định).
        assert p_l7["critical_ratio"] < p_l3["critical_ratio"]
        assert p_l7["z_star"] < p_l3["z_star"]


def test_inventory_ceil_vs_round_prevents_slow_mover_collapse() -> None:
    """Xác minh làm tròn ceil ngăn sụp đổ S_t=0 trên hàng bán chậm so với round."""
    np = pytest.importorskip("numpy")
    from m5_forecasting.inventory_sim import compute_order_up_to_level, simulate_single_scenario

    # Hàng bán chậm: tổng dự báo 3 ngày = 0.21, sigma = 0.08, z* = 1.15, L = 3 -> S thô ~ 0.369.
    s_ceil = compute_order_up_to_level(
        lead_time_forecast_sum=np.array([0.21]),
        sigma=np.array([0.08]),
        z_star=1.15,
        lead_time_days=3,
        rounding_mode="ceil",
    )
    s_round = compute_order_up_to_level(
        lead_time_forecast_sum=np.array([0.21]),
        sigma=np.array([0.08]),
        z_star=1.15,
        lead_time_days=3,
        rounding_mode="round",
    )
    assert float(s_ceil[0]) == 1.0
    assert float(s_round[0]) == 0.0

    # Mô phỏng đầu-cuối 28 ngày trên nhu cầu gián đoạn bán chậm.
    n_skus, horizon = 20, 28
    y_true = np.zeros((n_skus, horizon), dtype=np.float64)
    y_true[:, [3, 10, 18, 25]] = 1.0
    y_pred = np.full((n_skus, horizon), 0.06, dtype=np.float64)  # tổng 3 ngày = 0.18
    sigma = np.full(n_skus, 0.08, dtype=np.float64)
    prices = np.full((n_skus, horizon), 8.0, dtype=np.float64)

    res_ceil = simulate_single_scenario(
        y_true, y_pred, sigma, prices, lead_time_days=3, cost_ratio_r=4, rounding_mode="ceil"
    )
    res_round = simulate_single_scenario(
        y_true, y_pred, sigma, prices, lead_time_days=3, cost_ratio_r=4, rounding_mode="round"
    )
    assert res_round["s_zero_rate_pct"] == 100.0
    assert res_round["fill_rate_pct"] == 0.0
    assert res_ceil["s_zero_rate_pct"] == 0.0
    assert res_ceil["fill_rate_pct"] > 90.0
    assert res_ceil["total_cost_usd"] < res_round["total_cost_usd"]


def test_inventory_l7_cost_exceeds_l3_and_zero_demand_safety() -> None:
    """Xác minh tổng chi phí L=7 > L=3 với mọi r trong {3,4,5}, OOF sigma và an toàn khi nhu cầu bằng 0."""
    np = pytest.importorskip("numpy")
    from m5_forecasting.inventory_sim import (
        estimate_oof_sigma,
        run_inventory_simulation,
        simulate_single_scenario,
    )

    rng = np.random.default_rng(42)
    n_skus, horizon = 60, 28
    rates = rng.uniform(0.4, 5.0, size=(n_skus, 1))
    y_oof_1 = rng.poisson(rates, size=(n_skus, horizon)).astype(np.float64)
    y_oof_2 = rng.poisson(rates, size=(n_skus, horizon)).astype(np.float64)
    p_oof_1 = np.repeat(rates, horizon, axis=1)
    p_oof_2 = np.repeat(rates, horizon, axis=1)

    sigma_oof = estimate_oof_sigma([y_oof_1, y_oof_2], [p_oof_1, p_oof_2], method="rmse")
    expected_sigma = np.sqrt(
        np.mean(np.concatenate([y_oof_1 - p_oof_1, y_oof_2 - p_oof_2], axis=1) ** 2, axis=1)
    )
    assert np.allclose(sigma_oof, expected_sigma, atol=1e-12)

    y_true = rng.poisson(rates, size=(n_skus, horizon)).astype(np.float64)
    y_pred = np.repeat(rates, horizon, axis=1)
    prices = rng.uniform(2.0, 12.0, size=(n_skus, horizon))
    sbc_classes = np.array(["Smooth", "Erratic", "Intermittent", "Lumpy"] * (n_skus // 4))

    report = run_inventory_simulation(
        y_true=y_true,
        y_pred=y_pred,
        prices=prices,
        y_true_folds=[y_oof_1, y_oof_2],
        y_pred_folds=[p_oof_1, p_oof_2],
        sbc_classes=sbc_classes,
        lead_times=(3, 7),
        cost_ratios=(3, 4, 5),
        gross_margin=0.25,
        rounding_mode="ceil",
        model_name="synthetic_model",
        fold_name="fold_2",
    )

    assert len(report["scenarios"]) == 6
    assert report["l_cost_monotonicity_passed"] is True
    for r in (3, 4, 5):
        c_l3 = report["scenarios"][f"L3_r{r}"]["total_cost_usd"]
        c_l7 = report["scenarios"][f"L7_r{r}"]["total_cost_usd"]
        assert c_l7 > c_l3, f"Kỳ vọng chi phí L=7 ({c_l7}) > chi phí L=3 ({c_l3}) tại r={r}"
        assert f"L3_r{r}" in report["fixed_vs_model_sigma"]
        assert set(report["scenarios"][f"L3_r{r}"]["sbc_breakdown"].keys()) == {
            "Smooth",
            "Erratic",
            "Intermittent",
            "Lumpy",
        }

    # An toàn khi nhu cầu bằng 0: nhu cầu và dự báo toàn 0 phải cho chi phí 0.0 và tỷ lệ đáp ứng 100%.
    y_zero = np.zeros((5, horizon), dtype=np.float64)
    res_zero = simulate_single_scenario(
        y_zero,
        y_zero,
        sigma=np.zeros(5, dtype=np.float64),
        prices=np.full((5, horizon), 4.0, dtype=np.float64),
        lead_time_days=7,
        cost_ratio_r=4,
    )
    assert np.isfinite(res_zero["total_cost_usd"]) and res_zero["total_cost_usd"] == 0.0
    assert res_zero["stockout_usd"] == 0.0
    assert res_zero["overstock_usd"] == 0.0
    assert res_zero["fill_rate_pct"] == 100.0
    assert res_zero["avg_on_hand"] == 0.0


def test_m1b_ridge_sklearn_equivalence_nonnegativity_and_zero_leakage() -> None:
    """Xác minh M1b Ridge dạng đóng Gram tương đương sklearn.linear_model.Ridge, >=0 và không rò rỉ."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    pytest.importorskip("sklearn")
    from m5_forecasting.baselines import (
        check_ridge_sklearn_parity,
        fit_predict_ridge_store,
        select_ridge_feature_cols,
    )
    from m5_forecasting.features import build_store_features
    from m5_forecasting.splits import make_custom_split

    # 1) Tương đương chính xác với sklearn.linear_model.Ridge khi có NaN và cột phương sai bằng 0.
    rng = np.random.default_rng(42)
    x_tr = rng.normal(size=(240, 8))
    x_ev = rng.normal(size=(60, 8))
    x_tr[:, 3] = 7.5  # cột phương sai bằng 0 -> std==0 được bảo vệ thành 1.0
    x_ev[:, 3] = 7.5
    x_tr[rng.random(x_tr.shape) < 0.08] = np.nan
    x_ev[rng.random(x_ev.shape) < 0.08] = np.nan
    true_w = np.array([1.2, -0.8, 0.5, 0.0, -2.0, 0.3, 0.9, -0.4])
    y_tr = np.nan_to_num(x_tr, nan=0.0) @ true_w + 1.5 + rng.normal(scale=0.5, size=240)

    for alpha in (1.0, 10.0, 100.0):
        parity = check_ridge_sklearn_parity(
            X_train=x_tr,
            y_train=y_tr,
            X_eval=x_ev,
            alpha=alpha,
            chunk_size=37,
            impute_strategy="mean",
            clip_non_negative=True,
        )
        assert parity["allclose"] is True
        assert parity["max_abs_raw_diff"] < 1e-8
        assert parity["max_abs_coef_diff"] < 1e-8
        assert parity["intercept_diff"] < 1e-8
        assert parity["gram_preds"].dtype == np.float32
        assert np.all(parity["gram_preds"] >= 0.0)

    # 2) Hàm fit_predict_ridge_store cấp cửa hàng: loại trừ đặc trưng, không âm và không rò rỉ.
    n_days = 160
    cutoff_d = 120
    split = make_custom_split("ridge_test", train_end_d=cutoff_d, horizon=28)
    start_date = dt.date(2011, 1, 29)
    rows: list[dict[str, Any]] = []
    for item_code in (0, 1, 2):
        for d in range(1, n_days + 1):
            cur_date = start_date + dt.timedelta(days=d - 1)
            rows.append(
                {
                    "id": f"ITEM_{item_code}_CA_1_evaluation",
                    "item_id_code": item_code,
                    "dept_id_code": item_code % 2,
                    "cat_id_code": 0,
                    "store_id_code": 0,
                    "state_id_code": 0,
                    "d": d,
                    "date": cur_date,
                    "wm_yr_wk": 11101 + (d - 1) // 7,
                    "release_wm_yr_wk": 11101,
                    "wday": ((d - 1) % 7) + 1,
                    "month": cur_date.month,
                    "year": cur_date.year,
                    "event_name_1_code": 1 if d == 10 else 0,
                    "event_type_1_code": 1 if d == 10 else 0,
                    "event_name_2_code": 0,
                    "event_type_2_code": 0,
                    "snap_CA": 1 if d % 7 == 0 else 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                    "snap_active": 1 if d % 7 == 0 else 0,
                    "sales": float((d + 2 * item_code) % 7),
                    "sell_price": float(2.5 + 0.1 * item_code),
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

    feat_df, feature_cols, cat_cols = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )
    ridge_cols = select_ridge_feature_cols(feature_cols, cat_cols)
    for excluded in (
        "item_id_code",
        "dept_id_code",
        "cat_id_code",
        "wday",
        "month",
        "event_name_1_code",
        "event_type_1_code",
    ):
        assert excluded not in ridge_cols
    assert "snap_active" in ridge_cols
    assert "lag_28" in ridge_cols

    preds_clean = fit_predict_ridge_store(
        feat_df, feature_cols, cat_cols, split, alphas=(1.0, 10.0, 100.0), chunk_size=50
    )

    # Làm nhiễu doanh số mục tiêu tương lai (d > split.train_end_d): dự báo phải bất biến từng bit.
    corrupted_feat = feat_df.with_columns(
        pl.when(pl.col("d") > split.train_end_d)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    preds_corrupted = fit_predict_ridge_store(
        corrupted_feat, feature_cols, cat_cols, split, alphas=(1.0, 10.0, 100.0), chunk_size=50
    )

    f_cols = [f"F{h}" for h in range(1, 29)]
    for alpha in (1.0, 10.0, 100.0):
        df_a = preds_clean[alpha]
        df_b = preds_corrupted[alpha]
        assert df_a.columns == ["id", *f_cols]
        assert df_a.height == 3
        for col in f_cols:
            assert df_a.schema[col] == pl.Float32
        arr_a = df_a.select(f_cols).to_numpy()
        arr_b = df_b.select(f_cols).to_numpy()
        assert np.all(np.isfinite(arr_a)) and np.all(arr_a >= 0.0)
        assert np.array_equal(arr_a, arr_b), f"Rò rỉ biến mục tiêu trong Ridge với alpha={alpha}"


def test_eda_plots_synthetic_sbc_analytical_and_4_pngs(tmp_path: Path) -> None:
    """Xác minh compute_sbc_audit cắt số 0 đầu + phân loại 4 chế độ và 4 ảnh PNG < 950 KB."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    pytest.importorskip("matplotlib")
    from m5_forecasting.eda_plots import (
        EDA_FIGURE_FILENAMES,
        MAX_PNG_BYTES,
        compute_sbc_audit,
        run_eda_plots,
    )

    # 1) Kiểm tra giải tích chính xác trên 4 SKU thiết kế sẵn (Smooth, Erratic, Intermittent, Lumpy) có số 0 đầu.
    n_days = 60
    start_dt = dt.date(2015, 1, 1)
    cal_df = pl.DataFrame(
        {
            "date": [(start_dt + dt.timedelta(days=i)).isoformat() for i in range(n_days)],
            "wm_yr_wk": [11501 + i // 7 for i in range(n_days)],
            "d": [f"d_{i + 1}" for i in range(n_days)],
        }
    )

    # 20 số 0 đầu trên SKU Smooth -> sau khi cắt t0=21, cả 40 ngày hoạt động đều có nhu cầu 5 (ADI=1.0, CV2=0.0).
    s_smooth = [0] * 20 + [5] * 40
    # Erratic: mọi ngày đều dương (ADI=1.0), xen kẽ 1 và 20 (CV2 >> 0.49).
    s_erratic = [1 if i % 2 == 0 else 20 for i in range(n_days)]
    # Intermittent: dương mỗi 4 ngày với mức cố định 4 (ADI=4.0 >= 1.32, CV2=0.0 < 0.49).
    s_intermittent = [4 if i % 4 == 0 else 0 for i in range(n_days)]
    # Lumpy: dương mỗi 4 ngày xen kẽ 1 và 25 (ADI=4.0 >= 1.32, CV2 >> 0.49).
    s_lumpy = [1 if i % 8 == 0 else (25 if i % 8 == 4 else 0) for i in range(n_days)]

    d_data = {
        f"d_{i + 1}": [s_smooth[i], s_erratic[i], s_intermittent[i], s_lumpy[i]]
        for i in range(n_days)
    }
    sales_df = pl.DataFrame(
        {
            "id": [
                "FOODS_1_001_CA_1_evaluation",
                "FOODS_1_002_CA_1_evaluation",
                "HOBBIES_1_001_TX_1_evaluation",
                "HOUSEHOLD_1_001_WI_1_evaluation",
            ],
            "item_id": ["FOODS_1_001", "FOODS_1_002", "HOBBIES_1_001", "HOUSEHOLD_1_001"],
            "dept_id": ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOUSEHOLD_1"],
            "cat_id": ["FOODS", "FOODS", "HOBBIES", "HOUSEHOLD"],
            "store_id": ["CA_1", "CA_1", "TX_1", "WI_1"],
            "state_id": ["CA", "CA", "TX", "WI"],
            **d_data,
        }
    )
    unique_wks = sorted(set(cal_df["wm_yr_wk"].to_list()))
    price_rows = [
        {"store_id": st, "item_id": it, "wm_yr_wk": wk, "sell_price": 2.0}
        for st, it in zip(
            sales_df["store_id"].to_list(), sales_df["item_id"].to_list(), strict=True
        )
        for wk in unique_wks
    ]
    prices_df = pl.DataFrame(price_rows)

    audit_path = tmp_path / "sbc_unit.json"
    audit = compute_sbc_audit(
        sales_df, prices_df, cal_df, train_end_d=n_days, output_path=audit_path
    )
    assert audit_path.is_file()
    assert audit["n_series"] == 4
    assert audit["sbc_counts"] == {
        "Smooth": 1,
        "Erratic": 1,
        "Intermittent": 1,
        "Lumpy": 1,
    }
    assert audit["leading_zero_trim"]["trimmed_series_count"] == 1
    assert np.isclose(audit["intermittent_plus_lumpy_pct"], 50.0, atol=1e-6)
    assert audit["pareto_28d_usd"]["total_revenue_usd"] > 0.0

    # 2) Chạy đầy đủ run_eda_plots tổng hợp -> 4 ảnh PNG dưới ngưỡng CI mà không chạm data/outputs kho mã.
    raw_before = _snapshot_tree(REPO_ROOT / "data_raw")
    figs_before = _snapshot_tree(REPO_ROOT / "outputs" / "figures")

    out_dir = tmp_path / "eda_out"
    work_dir = tmp_path / "eda_work"
    res = run_eda_plots(
        output_dir=out_dir,
        figures_dir=out_dir / "figures",
        sbc_audit=True,
        synthetic=True,
        work_dir=work_dir,
        seed=42,
    )

    assert _snapshot_tree(REPO_ROOT / "data_raw") == raw_before
    assert _snapshot_tree(REPO_ROOT / "outputs" / "figures") == figs_before
    assert res["synthetic"] is True
    assert Path(res["sbc_audit_path"]).is_file()
    parsed_sbc = json.loads(Path(res["sbc_audit_path"]).read_text(encoding="utf-8"))
    assert parsed_sbc["check"] == "UNV-03"

    for fname in EDA_FIGURE_FILENAMES:
        fig_path = out_dir / "figures" / fname
        assert fig_path.is_file(), f"Thiếu biểu đồ được sinh ra: {fname}"
        raw_bytes = fig_path.read_bytes()
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"), f"Tiêu đề PNG không hợp lệ ở {fname}"
        assert 1_000 < len(raw_bytes) < MAX_PNG_BYTES, (
            f"Kích thước {fname} là {len(raw_bytes)}B nằm ngoài khoảng (1KB..{MAX_PNG_BYTES}B)"
        )


def test_run_pipeline_cli_parsing_all_stages() -> None:
    """Kiểm thử không phụ thuộc ngoài xác minh trình phân tích CLI run_pipeline.py trên đủ 10 giai đoạn và cờ."""
    from m5_forecasting.run_pipeline import STAGE_CHOICES, build_parser, parse_stores_arg

    expected_stages = (
        "probe",
        "prep",
        "eda",
        "smoke",
        "baselines",
        "dryrun",
        "cv",
        "test",
        "m4",
        "eval",
    )
    assert expected_stages == STAGE_CHOICES

    parser = build_parser()
    for stage in expected_stages:
        ns = parser.parse_args(
            [
                "--stage",
                stage,
                "--stores",
                "CA_1,TX_1",
                "WI_1",
                "--isolate-stores",
                "--synthetic",
                "--seed",
                "77",
                "--num-boost-round",
                "12",
                "--objective",
                "regression",
            ]
        )
        assert ns.stage == stage
        assert ns.isolate_stores is True
        assert ns.synthetic is True
        assert ns.seed == 77
        assert ns.num_boost_round == 12
        assert ns.objective == "regression"
        assert parse_stores_arg(ns.stores, default_stores=("CA_1",)) == ["CA_1", "TX_1", "WI_1"]

    with pytest.raises(SystemExit):
        parser.parse_args(["--stage", "nonexistent_stage"])


def test_metrics_prices_window_prediction_validation_and_unv06_audit() -> None:
    """Xác minh build_prices_weight_window, validate_prediction_frame của metrics.py và kiểm toán UNV-06."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    pytest.importorskip("scipy.sparse")
    from m5_forecasting.metrics import (
        audit_unv06_snaive_and_edges,
        build_prices_weight_window,
        validate_prediction_frame,
    )

    n_days = 150
    start_dt = dt.date(2015, 1, 1)
    cal_df = pl.DataFrame(
        {
            "date": [(start_dt + dt.timedelta(days=i)).isoformat() for i in range(n_days)],
            "wm_yr_wk": [11501 + i // 7 for i in range(n_days)],
            "d": [f"d_{i + 1}" for i in range(n_days)],
        }
    )
    meta_df = pl.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1_evaluation", "HOBBIES_1_001_TX_1_evaluation"],
            "item_id": ["FOODS_1_001", "HOBBIES_1_001"],
            "dept_id": ["FOODS_1", "HOBBIES_1"],
            "cat_id": ["FOODS", "HOBBIES"],
            "store_id": ["CA_1", "TX_1"],
            "state_id": ["CA", "TX"],
        }
    )
    unique_wks = sorted(set(cal_df["wm_yr_wk"].to_list()))
    prices_df = pl.DataFrame(
        [
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": wk, "sell_price": 3.0}
            for wk in unique_wks
        ]
        + [
            {"store_id": "TX_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": wk, "sell_price": 5.5}
            for wk in unique_wks
        ]
    )

    pw = build_prices_weight_window(meta_df, cal_df, prices_df, weight_start_d=1, weight_end_d=28)
    assert pw.shape == (2, 28)
    assert np.allclose(pw[0], 3.0) and np.allclose(pw[1], 5.5)

    canonical_ids = meta_df["id"].to_list()
    good_pred = pl.DataFrame(
        {
            "id": pl.Series(canonical_ids, dtype=pl.String),
            **{f"F{h}": pl.Series([1.0, 2.0], dtype=pl.Float32) for h in range(1, 29)},
        }
    )
    arr = validate_prediction_frame(good_pred, canonical_ids, horizon=28)
    assert arr.shape == (2, 28) and arr.dtype == np.float32

    # Từ chối đảo thứ tự id, sai kiểu dữ liệu, giá trị âm và NaN.
    with pytest.raises(ValueError, match="order"):
        validate_prediction_frame(good_pred.reverse(), canonical_ids, horizon=28)
    with pytest.raises(ValueError, match="Float32"):
        validate_prediction_frame(
            good_pred.with_columns(pl.col("F1").cast(pl.Float64)), canonical_ids, horizon=28
        )
    with pytest.raises(ValueError, match="negative"):
        validate_prediction_frame(
            good_pred.with_columns(pl.lit(-0.1, dtype=pl.Float32).alias("F1")),
            canonical_ids,
            horizon=28,
        )

    # Kiểm toán UNV-06 tuyệt đối không chạm các cột đánh giá locked_test (d_123..150 trên chuỗi 150 ngày).
    d_cols = {f"d_{i}": [float((i % 7) + 1), float((i % 5) + 1)] for i in range(1, n_days + 1)}
    sales_df = meta_df.hstack(pl.DataFrame(d_cols))
    audit = audit_unv06_snaive_and_edges(
        sales_df=sales_df,
        calendar_df=cal_df,
        sell_prices_df=prices_df,
    )
    assert audit["check"] == "UNV-06"
    assert audit["locked_test"] is not None
    assert audit["locked_test"]["locked_eval_touched"] is False
    assert set(audit["folds"].keys()) == {"fold_1", "fold_2", "fold_3_yoy"}


def test_run_pipeline_synthetic_smoke_and_m4_dispatch(tmp_path: Path) -> None:
    """Xác minh luồng smoke & điều phối m4 tổng hợp của run_pipeline đầu-cuối mà không chạm thư mục kho mã."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.run_pipeline import run_pipeline

    raw_before = _snapshot_tree(REPO_ROOT / "data_raw")
    proc_before = _snapshot_tree(REPO_ROOT / "data_processed")

    smoke_work = tmp_path / "smoke_work"
    smoke_out = tmp_path / "smoke_out"
    res = run_pipeline(
        stage="smoke",
        stores=["CA_1"],
        synthetic=True,
        work_dir=smoke_work,
        output_dir=smoke_out,
        seed=42,
        num_boost_round=3,
    )
    assert res["stage"] == "smoke"
    assert res["synthetic"] is True
    assert (smoke_out / "smoke_report.json").is_file()
    assert res["lgbm_val_wrmsse"] >= 0.0

    # Tái sử dụng vùng làm việc tổng hợp cô lập để kiểm tra độ sẵn sàng M4 Direct-4-Week trên {7,14,21,28}.
    res_m4 = run_pipeline(
        stage="m4",
        stores=["CA_1"],
        synthetic=True,
        work_dir=smoke_work,
        output_dir=tmp_path / "m4_out",
        seed=42,
    )
    assert res_m4["stage"] == "m4"
    assert set(res_m4["direct4w_feature_counts"].keys()) == {"W_h7", "W_h14", "W_h21", "W_h28"}

    assert _snapshot_tree(REPO_ROOT / "data_raw") == raw_before
    assert _snapshot_tree(REPO_ROOT / "data_processed") == proc_before


def test_run_pipeline_synthetic_baselines_dryrun_and_eval_respect_output_dir(
    tmp_path: Path,
) -> None:
    """Xác minh các giai đoạn baselines, dryrun, eval của run_pipeline trên dữ liệu max_d nhỏ chỉ ghi vào eff_out."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.cli import _generate_synthetic_m5_data
    from m5_forecasting.run_pipeline import run_pipeline

    raw_before = _snapshot_tree(REPO_ROOT / "data_raw")
    proc_before = _snapshot_tree(REPO_ROOT / "data_processed")
    outputs_before = _snapshot_tree(REPO_ROOT / "outputs")

    # Tạo CSV tổng hợp có max_d nhỏ (n_days=120 << 1913/1941) và bỏ qua work_dir để xác minh
    # riêng output_dir đủ cô lập cả outputs lẫn _synthetic_work mà không chạm outputs/ của kho mã.
    raw_dir = tmp_path / "tiny_raw_120"
    out_dir = tmp_path / "isolated_out"
    _generate_synthetic_m5_data(output_dir=raw_dir, stores=["CA_1"], seed=42, n_days=120)

    res_base = run_pipeline(
        stage="baselines",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        output_dir=out_dir,
        seed=42,
    )
    assert res_base["stage"] == "baselines"
    assert Path(res_base["output_dir"]) == out_dir
    assert res_base["ridge_cv"] is not None
    assert res_base["ridge_cv"]["best_mean_cv_wrmsse"] >= 0.0
    assert (out_dir / "metrics" / "m1b_ridge_cv.json").is_file()
    for model_id in ("m0a_snaive", "m0b_ma28", "m1a_croston_sba", "m1b_ridge"):
        for fold_name in ("fold_1", "fold_2", "fold_3_yoy"):
            assert (out_dir / "predictions" / f"{model_id}_{fold_name}.parquet").is_file()

    res_dry = run_pipeline(
        stage="dryrun",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        output_dir=out_dir,
        seed=42,
        num_boost_round=3,
    )
    assert res_dry["stage"] == "dryrun"
    assert Path(res_dry["output_dir"]) == out_dir
    assert (out_dir / "metrics" / "dryrun_10stores_report.json").is_file()
    assert (out_dir / "predictions" / "dryrun_m3_tweedie_smoke_fold.parquet").is_file()
    assert (out_dir / "models" / "dryrun_m3_tweedie_smoke_fold_CA_1.txt").is_file()
    assert res_dry["result"]["wrmsse_12lv"] >= 0.0

    res_eval = run_pipeline(
        stage="eval",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        output_dir=out_dir,
        seed=42,
    )
    assert res_eval["stage"] == "eval"
    assert Path(res_eval["output_dir"]) == out_dir
    assert (out_dir / "metrics" / "summary_cv_baselines.json").is_file()
    assert (out_dir / "metrics" / "experiments.csv").is_file()
    assert (out_dir / "metrics" / "inventory_snaive_smoke.json").is_file()
    ranked_ids = {entry["exp_id"] for entry in res_eval["cv_ranking"]}
    assert ranked_ids == {"m0a_snaive", "m0b_ma28", "m1a_croston_sba", "m1b_ridge"}

    summary_json = json.loads(
        (out_dir / "metrics" / "summary_cv_baselines.json").read_text(encoding="utf-8")
    )
    assert summary_json["unv_06_audit"]["locked_test"]["locked_eval_touched"] is False

    assert _snapshot_tree(REPO_ROOT / "data_raw") == raw_before
    assert _snapshot_tree(REPO_ROOT / "data_processed") == proc_before
    assert _snapshot_tree(REPO_ROOT / "outputs") == outputs_before


def test_run_pipeline_synthetic_cv_test_and_m4_outputs_dir_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Xác minh cv, locked test và m4 chuyển tiếp outputs_dir=eff_out và các tập chia tùy chỉnh cho max_d nhỏ."""
    import sys
    import types

    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.cli import _generate_synthetic_m5_data
    from m5_forecasting.run_pipeline import run_pipeline

    raw_before = _snapshot_tree(REPO_ROOT / "data_raw")
    proc_before = _snapshot_tree(REPO_ROOT / "data_processed")
    outputs_before = _snapshot_tree(REPO_ROOT / "outputs")

    raw_dir = tmp_path / "raw_120"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    _generate_synthetic_m5_data(output_dir=raw_dir, stores=["CA_1"], seed=42, n_days=120)

    res_cv = run_pipeline(
        stage="cv",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        work_dir=work_dir,
        output_dir=out_dir,
        seed=42,
        num_boost_round=2,
    )
    assert res_cv["stage"] == "cv"
    assert set(res_cv["folds"].keys()) == {"fold_1", "fold_2", "fold_3_yoy"}
    for fold_name in ("fold_1", "fold_2", "fold_3_yoy"):
        assert (out_dir / "predictions" / f"m3_tweedie_{fold_name}.parquet").is_file()

    # Giai đoạn locked test dùng số vòng lặp cố định lồng {"stores": {"CA_1": 2}} bên trong eff_out.
    frozen_file = out_dir / "metrics" / "frozen_test_iterations.json"
    frozen_file.parent.mkdir(parents=True, exist_ok=True)
    frozen_file.write_text(json.dumps({"stores": {"CA_1": 2}}), encoding="utf-8")

    res_test = run_pipeline(
        stage="test",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        work_dir=work_dir,
        output_dir=out_dir,
        seed=42,
    )
    assert res_test["stage"] == "test"
    assert res_test["valid_sets"] is None
    assert (out_dir / "predictions" / "m3_tweedie_locked_test_locked_test.parquet").is_file()

    # Giai đoạn m4 với mô-đun giả train_m4_upgrade CHỈ nhận outputs_dir (số nhiều) + cv_splits.
    captured_m4: dict[str, Any] = {}
    fake_m4_mod = types.ModuleType("m5_forecasting.train_m4_upgrade")

    def _fake_run_m4_upgrade(
        *,
        stores: list[str],
        outputs_dir: Path | None = None,
        cv_splits: list[Any] | None = None,
        locked_test_split: Any | None = None,
    ) -> dict[str, Any]:
        captured_m4["stores"] = stores
        captured_m4["outputs_dir"] = outputs_dir
        captured_m4["cv_splits"] = cv_splits
        captured_m4["locked_test_split"] = locked_test_split
        assert outputs_dir is not None
        marker = Path(outputs_dir) / "metrics" / "m4_stub_marker.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"ok": True}), encoding="utf-8")
        return {"marker": str(marker)}

    fake_m4_mod.run_m4_upgrade = _fake_run_m4_upgrade  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "m5_forecasting.train_m4_upgrade", fake_m4_mod)

    m4_out = tmp_path / "m4_stub_out"
    res_m4 = run_pipeline(
        stage="m4",
        stores=["CA_1"],
        synthetic=True,
        data_raw_dir=raw_dir,
        work_dir=work_dir,
        output_dir=m4_out,
        seed=42,
    )
    assert res_m4["stage"] == "m4"
    assert Path(res_m4["output_dir"]) == m4_out
    assert captured_m4["outputs_dir"] == m4_out
    assert captured_m4["cv_splits"] is not None and len(captured_m4["cv_splits"]) == 3
    assert captured_m4["locked_test_split"] is not None
    assert (m4_out / "metrics" / "m4_stub_marker.json").is_file()

    assert _snapshot_tree(REPO_ROOT / "data_raw") == raw_before
    assert _snapshot_tree(REPO_ROOT / "data_processed") == proc_before
    assert _snapshot_tree(REPO_ROOT / "outputs") == outputs_before

"""Kiểm thử lớp 3: độ chính xác `WRMSSE`, kiểm định thống kê, CheckList và Demo cục bộ.

Vị trí trong DAG `data -> train -> evaluate`: bảo đảm tính đúng đắn của nhánh `evaluate` và
hợp đồng dự báo đơn chuỗi cho Demo trực tiếp (GĐ 5–6). Phụ trách: TV3 (`Evaluation, XAI & Demo`).
Quy tắc chống rò rỉ chính: tính trọng số 12 cấp `WRMSSE` chỉ trên cửa sổ cuối của tập `train`
(chống rò rỉ `L2`) và xác thực đầu vào/đầu ra chặt cho `predict_single_series()`.
"""

from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from pydantic import ValidationError

from m5_forecasting.config import M5Paths
from m5_forecasting.dataset import build_temporal_folds
from m5_forecasting.demo import ForecastRequest, predict_single_series
from m5_forecasting.evaluate import (
    ERROR_TAXONOMY,
    M5_HIERARCHY_LEVEL_COLS,
    aggregate_hierarchy_levels,
    alpaydin_5x2cv_f_test,
    bootstrap_confidence_interval,
    check_satisficing_metrics,
    cluster_bootstrap_weighted_diff,
    compare_paired_folds,
    compute_m5_hierarchy_weights,
    compute_rmsse,
    compute_wrmsse,
    diebold_mariano_test,
    evaluate_m5_hierarchy,
    evaluate_predictions,
    generate_error_analysis_template,
    paired_wilcoxon_or_ttest,
    run_evaluation,
    suggest_error_causes,
)
from m5_forecasting.stage5 import (
    E08_SPEC,
    Stage5Context,
    _sample_train_days,
    build_error_table,
    build_feature_store,
    build_validation_features,
    compare_eda_with_shap,
    compare_feature_directions,
    compare_models,
    compute_shap_values,
    decompose_errors,
    disaggregate_scores,
    estimate_cause_ceilings,
    load_oof_artifact,
    load_stage5_context,
    measure_shap_stability,
    plot_stage5_figures,
    run_behavioral_checks,
    run_error_step,
    run_feature_ablation,
    score_oof,
    select_error_sample,
    summarize_retrain_ablation,
    verify_oof_scores,
)
from m5_forecasting.train import ExperimentRecord, SeasonalNaiveBaseline, log_experiment


def test_compute_rmsse_and_wrmsse_analytical_and_zero_history_edge_cases() -> None:
    """Kiểm tra công thức giải tích `RMSSE`/`WRMSSE` và biên lịch sử toàn số `0` (tránh `NaN`)."""
    # `RMSSE = sqrt(mean((y_true - y_pred)^2) / mean(diff(y_train)^2))`.
    # `y_train=[1,2,3,4]` -> sai phân `[1,1,1]`, mẫu số `1.0`; sai số bình phương `[1,1]`, tử `1.0`.
    rmsse = compute_rmsse(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([5.0, 6.0]),
        np.array([4.0, 5.0]),
    )
    assert rmsse == pytest.approx(1.0)

    # Lịch sử toàn số `0` kèm dự báo đúng bằng `0` phải trả về `0.0` chính xác.
    zero_exact = compute_rmsse(
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
    )
    assert zero_exact == 0.0

    # Lịch sử toàn số `0` nhưng dự báo sai lệch phải trả số dương hữu hạn (mẫu số kẹp `1e-12`).
    zero_err = compute_rmsse(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.isfinite(zero_err)
    assert zero_err > 0.0

    wrmsse = compute_wrmsse(np.array([1.0, 3.0]), np.array([0.25, 0.75]))
    assert wrmsse == pytest.approx(2.5)

    with pytest.raises(ValueError, match="weights must sum to 1.0"):
        compute_wrmsse(np.array([1.0, 2.0]), np.array([0.5, 0.6]))

    with pytest.raises(ValueError, match="non-negative"):
        compute_wrmsse(np.array([1.0, 2.0]), np.array([-0.5, 1.5]))


def _build_synthetic_hierarchy_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tạo bộ dữ liệu tổng hợp dạng dài đa cấp bang/cửa hàng/nhóm/ngành/mặt hàng.

    Trả về:
        Bộ ba `(train_df, val_true_df, val_pred_df)` phục vụ kiểm thử phân cấp 12 cấp.
    """
    catalog = [
        ("ITEM_1", "HOBBIES_1", "HOBBIES", "CA_1", "CA", 2.0, 3.0),
        ("ITEM_2", "FOODS_1", "FOODS", "CA_2", "CA", 4.0, 1.5),
        ("ITEM_3", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 1.0, 2.0),
        ("ITEM_4", "FOODS_2", "FOODS", "TX_1", "TX", 5.0, 4.0),
    ]

    train_rows: list[dict[str, object]] = []
    for d in range(1, 11):
        for item_id, dept_id, cat_id, store_id, state_id, base_sales, price in catalog:
            train_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": d,
                    "sales": base_sales + (d % 3),
                    "sell_price": price,
                }
            )

    val_true_rows: list[dict[str, object]] = []
    val_pred_rows: list[dict[str, object]] = []
    for d in (11, 12):
        for item_id, dept_id, cat_id, store_id, state_id, base_sales, _ in catalog:
            true_y = base_sales + 1.0
            val_true_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": d,
                    "sales": true_y,
                }
            )
            val_pred_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": d,
                    "pred": true_y + 0.5,
                }
            )

    return pd.DataFrame(train_rows), pd.DataFrame(val_true_rows), pd.DataFrame(val_pred_rows)


def test_hierarchy_aggregation_weights_and_12_level_evaluation() -> None:
    """Kiểm tra tổng hợp 12 cấp, trọng số `1/12` chỉ dùng `train` (`L2`) và đánh giá 2D."""
    train_df, val_true_df, val_pred_df = _build_synthetic_hierarchy_frames()

    bottom_wide = train_df[train_df["d_num"] == 1][
        ["item_id", "dept_id", "cat_id", "store_id", "state_id", "sales"]
    ].copy()
    agg = aggregate_hierarchy_levels(bottom_wide, value_cols=["sales"])
    assert set(agg["level_id"].unique()) == set(range(1, len(M5_HIERARCHY_LEVEL_COLS) + 1))

    total_row = agg[(agg["level_id"] == 1) & (agg["series_id"] == "TOTAL")]
    assert float(total_row["sales"].iloc[0]) == pytest.approx(float(bottom_wide["sales"].sum()))

    # Trọng số doanh thu chỉ được tính trên `window_days` ngày cuối của tập `train` (chống `L2`).
    weights_df = compute_m5_hierarchy_weights(train_df, window_days=4)
    assert weights_df["weight"].sum() == pytest.approx(1.0)
    per_level_sum = weights_df.groupby("level_id")["weight"].sum()
    for lvl in range(1, 13):
        assert float(per_level_sum.loc[lvl]) == pytest.approx(1.0 / 12.0)

    # Thay đổi doanh số ngoài cửa sổ `window_days` cuối không được làm thay đổi trọng số.
    mutated_train = train_df.copy()
    mutated_train.loc[mutated_train["d_num"] <= 6, "sales"] = 9999.0
    weights_mut = compute_m5_hierarchy_weights(mutated_train, window_days=4)
    pd.testing.assert_frame_equal(weights_df, weights_mut)

    result = evaluate_m5_hierarchy(train_df, val_true_df, val_pred_df, weight_window_days=4)
    assert np.isfinite(result["wrmsse"])
    assert result["wrmsse"] > 0.0
    assert set(result["level_wrmsse"].keys()) == set(range(1, 13))
    assert result["n_series"] == len(weights_df)

    # Kiểm tra tính nhất quán của hàm đánh giá vector hóa 2D với dự báo hoàn hảo.
    vec_metrics = evaluate_predictions(
        y_true=np.array([[2.0, 3.0], [4.0, 5.0]]),
        y_pred=np.array([[2.0, 3.0], [4.0, 5.0]]),
        y_train_hist=np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 5.0]]),
        weights=np.array([0.4, 0.6]),
    )
    assert vec_metrics["wrmsse"] == 0.0
    assert vec_metrics["mae"] == 0.0
    assert vec_metrics["rmse"] == 0.0


def test_statistical_rigor_satisficing_error_template_and_experiment_log(tmp_path: Path) -> None:
    """Kiểm tra Bootstrap CI, kiểm định `5x2cv`/Wilcoxon, chỉ số phụ và nhật ký thí nghiệm."""
    a = np.array([0.50, 0.52, 0.48, 0.51, 0.49])
    b = np.array([0.68, 0.74, 0.65, 0.72, 0.71])

    pt1, lo1, hi1 = bootstrap_confidence_interval(a, b, n_boot=200, seed=42)
    pt2, lo2, hi2 = bootstrap_confidence_interval(a, b, n_boot=200, seed=42)
    assert (pt1, lo1, hi1) == (pt2, lo2, hi2)
    assert lo1 <= pt1 <= hi1
    assert pt1 == pytest.approx(-0.2)

    diff_mat = np.array(
        [
            [0.05, 0.06],
            [0.04, 0.05],
            [0.06, 0.04],
            [0.05, 0.05],
            [0.04, 0.06],
        ]
    )
    f_stat, p_val = alpaydin_5x2cv_f_test(diff_mat)
    assert np.isfinite(f_stat) and f_stat > 0.0
    assert 0.0 <= p_val <= 1.0

    stat_w, p_w = paired_wilcoxon_or_ttest(a, b, method="wilcoxon")
    stat_t, p_t = paired_wilcoxon_or_ttest(a, b, method="ttest")
    assert np.isfinite(stat_w) and 0.0 <= p_w <= 1.0
    assert np.isfinite(stat_t) and 0.0 <= p_t <= 1.0

    # Biên hai dãy giống hệt nhau: không có khác biệt có ý nghĩa (`p = 1.0`).
    assert paired_wilcoxon_or_ttest(a, a, method="wilcoxon") == (0.0, 1.0)
    assert paired_wilcoxon_or_ttest(a, a, method="ttest") == (0.0, 1.0)

    sat = check_satisficing_metrics(
        metrics={
            "train_time_sec": 120.0,
            "peak_ram_mb": 2048.0,
            "min_pred": 0.0,
        },
        thresholds={
            "max_train_time_sec": 2700.0,
            "max_ram_mb": 12288.0,
            "min_pred": 0.0,
        },
    )
    assert sat["all_passed"] is True

    err_df = pd.DataFrame(
        {
            "series_id": [f"S_{i}" for i in range(10)],
            "abs_err": np.arange(10, dtype=float),
        }
    )
    tpl_1 = generate_error_analysis_template(err_df, n_samples=5, seed=42)
    tpl_2 = generate_error_analysis_template(err_df, n_samples=5, seed=42)
    pd.testing.assert_frame_equal(tpl_1, tpl_2)
    assert len(tpl_1) == 5
    for col in (
        "stockout_zero_inflation",
        "promo_price_spike",
        "holiday_event_shift",
        "cold_start_new_item",
        "outlier_bulk_order",
        "notes",
    ):
        assert col in tpl_1.columns

    log_csv = tmp_path / "reports" / "experiments.csv"
    rec = ExperimentRecord(
        exp_id="E00",
        hypothesis="Seasonal naive 7d baseline sanity check",
        model_name="seasonal_naive_7",
        val_wrmsse_mean=0.85,
        val_wrmsse_std=0.02,
        train_time_sec=0.1,
        peak_ram_mb=128.0,
        decision="baseline",
    )
    saved = log_experiment(rec, log_csv, use_mlflow=False)
    assert saved.is_file()
    logged_df = pd.read_csv(saved)
    assert logged_df.loc[0, "exp_id"] == "E00"


def _make_periodic_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo dữ liệu bảng có chu kỳ 7 ngày cho 2 chuỗi để kiểm thử `SeasonalNaiveBaseline`."""
    weekly_pattern = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 12.0])
    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []

    for series_idx, (store_id, item_id, scale) in enumerate(
        [("CA_1", "ITEM_1", 1.0), ("TX_1", "ITEM_2", 2.0)]
    ):
        sid = f"{item_id}_{store_id}"
        for d in range(1, 29):
            train_rows.append(
                {
                    "id": sid,
                    "store_id": store_id,
                    "item_id": item_id,
                    "d_num": d,
                    "sales": float(weekly_pattern[(d - 1) % 7] * scale + series_idx),
                }
            )
        for d in range(29, 36):
            val_rows.append(
                {
                    "id": sid,
                    "store_id": store_id,
                    "item_id": item_id,
                    "d_num": d,
                    "sales": float(weekly_pattern[(d - 1) % 7] * scale + series_idx),
                }
            )
    return pd.DataFrame(train_rows), pd.DataFrame(val_rows)


def test_seasonal_naive_checklist_mft_inv_dir() -> None:
    """Kiểm tra hành vi `CheckList` (`MFT`/`INV`/`DIR`) của mô hình nền `SeasonalNaiveBaseline`."""
    train_df, val_df = _make_periodic_panel()

    # MFT: phải thắng đường cơ sở toàn `0` trên dữ liệu có chu kỳ 7 ngày hoàn hảo.
    model = SeasonalNaiveBaseline(seasonality=7, group_cols=("store_id", "item_id"))
    model.fit(train_df)
    preds = model.predict(val_df)
    y_true = val_df["sales"].to_numpy()
    naive_mae = float(np.mean(np.abs(y_true - preds)))
    zero_mae = float(np.mean(np.abs(y_true - 0.0)))
    assert naive_mae == pytest.approx(0.0)
    assert naive_mae < zero_mae

    # INV: hoán vị thứ tự dòng `(store_id, item_id)` không được làm đổi giá trị dự báo.
    perm_train = train_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    perm_idx = np.random.default_rng(7).permutation(len(val_df))
    perm_val = val_df.iloc[perm_idx].reset_index(drop=True)

    model_perm = SeasonalNaiveBaseline(seasonality=7, group_cols=("store_id", "item_id"))
    model_perm.fit(perm_train)
    preds_perm = model_perm.predict(perm_val)
    np.testing.assert_allclose(preds_perm, preds[perm_idx])

    # DIR: nhân tăng doanh số lịch sử phải làm dự báo tăng đơn điệu theo cùng hệ số.
    scaled_train = train_df.copy()
    scaled_train["sales"] = scaled_train["sales"] * 2.5
    model_scaled = SeasonalNaiveBaseline(seasonality=7, group_cols=("store_id", "item_id"))
    model_scaled.fit(scaled_train)
    preds_scaled = model_scaled.predict(val_df)
    assert np.all(preds_scaled > preds)
    np.testing.assert_allclose(preds_scaled, preds * 2.5)


def test_demo_predict_single_series_contract_and_non_negativity() -> None:
    """Kiểm tra hợp đồng `predict_single_series()` trả dự báo không âm đúng `horizon`."""
    req = ForecastRequest(
        store_id="CA_1",
        item_id="HOBBIES_1_001",
        start_date="2016-04-25",
        horizon=14,
        recent_sales=[1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 2.0],
        sell_price=3.5,
    )
    resp = predict_single_series(req)
    assert resp.store_id == "CA_1"
    assert resp.item_id == "HOBBIES_1_001"
    assert resp.horizon == 14
    assert len(resp.predictions) == 14
    assert all(p >= 0.0 for p in resp.predictions)
    assert resp.model_version.endswith("-baseline")
    assert resp.elapsed_ms >= 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"horizon": 29},
        {"horizon": 0},
        {"recent_sales": [1.0, -0.5, 2.0, 3.0, 4.0, 5.0, 6.0]},
        {"recent_sales": [1.0, 2.0, 3.0]},
        {"start_date": "2026-99-99"},
        {"store_id": "   "},
        {"sell_price": 0.0},
    ],
)
def test_demo_request_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    """Kiểm tra `ForecastRequest` ném `ValidationError` khi đầu vào vi phạm ràng buộc."""
    base_payload: dict[str, object] = {
        "store_id": "CA_1",
        "item_id": "HOBBIES_1_001",
        "start_date": "2016-04-25",
        "horizon": 7,
        "recent_sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
    base_payload.update(overrides)
    with pytest.raises(ValidationError):
        ForecastRequest(**base_payload)


def test_demo_request_rejects_nan_recent_sales() -> None:
    """Kiểm tra `ForecastRequest` từ chối giá trị `NaN` trong chuỗi `recent_sales`."""
    with pytest.raises(ValidationError):
        ForecastRequest(
            store_id="CA_1",
            item_id="HOBBIES_1_001",
            start_date="2016-04-25",
            horizon=7,
            recent_sales=[1.0, float("nan"), 2.0, 3.0, 4.0, 5.0, 6.0],
        )


def test_paired_ttest_constant_nonzero_diff_without_runtime_warning() -> None:
    """Kiểm tra `ttest` ghép cặp với hiệu hằng khác `0` trả `±inf`, `p=0.0`, không cảnh báo."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 3.0, 4.0, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stat_neg, p_neg = paired_wilcoxon_or_ttest(x, y, method="ttest")
        stat_pos, p_pos = paired_wilcoxon_or_ttest(y, x, method="ttest")
    assert stat_neg == float("-inf")
    assert p_neg == 0.0
    assert stat_pos == float("inf")
    assert p_pos == 0.0


def test_hierarchy_weights_and_evaluation_retain_window_inactive_series() -> None:
    """Kiểm tra trọng số và đánh giá vẫn giữ chuỗi vắng mặt ở cửa sổ cuối (trọng số `0.0`)."""
    train_df, val_true_df, val_pred_df = _build_synthetic_hierarchy_frames()
    # Chỉ giữ `ITEM_4` đến `d_num <= 5` để vắng mặt khỏi 4 ngày cuối (`7..10`) của tập `train`.
    filtered_train = train_df[~((train_df["item_id"] == "ITEM_4") & (train_df["d_num"] > 5))].copy()

    weights_df = compute_m5_hierarchy_weights(filtered_train, window_days=4)
    assert weights_df["weight"].sum() == pytest.approx(1.0)
    inactive_row = weights_df[
        (weights_df["level_id"] == 10) & (weights_df["series_id"] == "ITEM_4")
    ]
    assert len(inactive_row) == 1
    assert float(inactive_row["weight"].iloc[0]) == 0.0

    result = evaluate_m5_hierarchy(filtered_train, val_true_df, val_pred_df, weight_window_days=4)
    assert result["n_series"] == len(weights_df)
    assert np.isfinite(result["wrmsse"])


@pytest.mark.parametrize(
    "bad_output",
    [
        [float("nan")] * 7,
        [float("inf")] * 7,
        [1.0, 2.0],
    ],
)
def test_demo_predict_rejects_invalid_custom_predictor_outputs(
    bad_output: list[float],
) -> None:
    """Kiểm tra `predict_single_series` ném `ValueError` khi predictor sinh `NaN`/`Inf`/sai cỡ."""
    req = ForecastRequest(
        store_id="CA_1",
        item_id="HOBBIES_1_001",
        start_date="2016-04-25",
        horizon=7,
        recent_sales=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    )
    with pytest.raises(ValueError, match="non-finite or invalid-length"):
        predict_single_series(req, predictor=lambda _req: bad_output)


def test_compare_paired_folds_reports_wilcoxon_floor_on_five_folds() -> None:
    """Thắng cả 5 fold vẫn chỉ đạt `p = 0.0625` với Wilcoxon, trong khi t-CI loại trừ 0."""
    b = np.array([0.70, 0.71, 0.72, 0.73, 0.74])
    a = b - np.array([0.10, 0.11, 0.12, 0.13, 0.14])
    res = compare_paired_folds(a, b)

    assert res["n_folds"] == 5 and res["wins_a"] == 5
    assert res["mean_diff"] == pytest.approx(-0.12)
    assert res["wilcoxon_p"] == pytest.approx(0.0625)
    assert res["wilcoxon_min_p"] == pytest.approx(0.0625)
    # t(0.975, df=4) = 2.776445, sd = 0.0158114 -> nửa độ rộng = 0.0196324.
    assert res["ci_low"] == pytest.approx(-0.1396324, abs=1e-6)
    assert res["ci_high"] == pytest.approx(-0.1003676, abs=1e-6)
    with pytest.raises(ValueError, match="alpha"):
        compare_paired_folds(a, b, alpha=1.0)


def test_cluster_bootstrap_point_estimate_determinism_and_wider_ci() -> None:
    """CI theo cụm phải rộng hơn CI coi mọi chuỗi độc lập khi sai số tương quan trong cụm."""
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(50), 10)
    diff = np.repeat(rng.normal(size=50), 10)
    zeros, weights = np.zeros(500), rng.uniform(0.1, 1.0, size=500)

    res = cluster_bootstrap_weighted_diff(diff, zeros, weights, clusters, n_boot=300, seed=42)
    again = cluster_bootstrap_weighted_diff(diff, zeros, weights, clusters, n_boot=300, seed=42)
    naive = cluster_bootstrap_weighted_diff(diff, zeros, weights, np.arange(500), n_boot=300)
    assert res == again
    assert res[0] == pytest.approx(np.average(diff, weights=weights))
    assert res[1] <= res[0] <= res[2]
    assert (res[2] - res[1]) > 2.0 * (naive[2] - naive[1])

    # Hiệu hằng số cho CI suy biến; chuỗi trọng số 0 không được ảnh hưởng kết quả.
    w = np.array([1.0, 1.0, 0.0])
    const = cluster_bootstrap_weighted_diff([0.5, 0.5, 9.0], [0.3, 0.3, 0.0], w, ["a", "b", "c"])
    assert const == pytest.approx((0.2, 0.2, 0.2))


@pytest.mark.parametrize(
    ("weights", "clusters", "match"),
    [
        ([1.0, -1.0], ["a", "b"], "non-negative"),
        ([0.0, 0.0], ["a", "b"], "positive sum"),
        ([1.0, 1.0], ["a", "a"], "2 distinct"),
        ([1.0, 1.0], ["a", None], "non-null"),
        ([1.0], ["a", "b"], "same 1D shape"),
    ],
)
def test_cluster_bootstrap_rejects_invalid_inputs(
    weights: list[float], clusters: list[object], match: str
) -> None:
    """Trọng số hoặc nhãn cụm không hợp lệ phải bị từ chối rõ ràng."""
    with pytest.raises(ValueError, match=match):
        cluster_bootstrap_weighted_diff(
            [0.1, 0.2], [0.2, 0.1], weights, np.array(clusters, dtype=object)
        )


def test_diebold_mariano_sign_symmetry_reference_value_and_edge_cases() -> None:
    """Kiểm tra dấu, tính đối xứng, giá trị đối chiếu với t-test và các biên suy biến."""
    rng = np.random.default_rng(0)
    loss_b = rng.uniform(1.0, 2.0, size=140)
    loss_a = loss_b - 0.5 + rng.normal(scale=0.1, size=140)

    stat, p_val = diebold_mariano_test(loss_a, loss_b)
    stat_rev, p_rev = diebold_mariano_test(loss_b, loss_a)
    assert stat < 0.0 and p_val < 0.01
    assert stat_rev == pytest.approx(-stat) and p_rev == pytest.approx(p_val)

    # Với horizon = 1 không có độ trễ nào, DM hiệu chỉnh HLN trùng đúng paired t-test.
    expected = paired_wilcoxon_or_ttest(loss_a, loss_b, method="ttest")
    assert diebold_mariano_test(loss_a, loss_b, horizon=1) == pytest.approx(expected)

    assert diebold_mariano_test(loss_a, loss_a) == (0.0, 1.0)
    assert diebold_mariano_test(np.zeros(56), np.ones(56)) == (-np.inf, 0.0)
    with pytest.raises(ValueError, match="At least 56 days"):
        diebold_mariano_test(loss_a[:55], loss_b[:55])


STAGE5_N_DAYS = 70
STAGE5_HORIZON = 7


@pytest.fixture
def stage5_project(tmp_path: Path) -> tuple[M5Paths, Stage5Context, np.ndarray]:
    """Dự án thu nhỏ: 4 chuỗi, 70 ngày, 2 fold và một OOF `E08` có điểm từ hàm chấm độc lập."""
    rng = np.random.default_rng(0)
    paths = M5Paths.from_root(tmp_path)
    for folder in (paths.raw_data_dir, paths.processed_data_dir, paths.models_dir):
        folder.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    days = np.arange(1, STAGE5_N_DAYS + 1)
    dates = pd.date_range("2015-01-03", periods=STAGE5_N_DAYS, freq="D")
    weeks = 11501 + (days - 1) // 7
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": weeks,
            "weekday": dates.day_name(),
            "wday": (days - 1) % 7 + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{d}" for d in days],
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": 0,
            "snap_TX": 0,
            "snap_WI": 0,
        }
    ).to_csv(paths.raw_data_dir / "calendar.csv", index=False)

    # Cố ý không xếp theo bảng chữ cái: OOF phải khớp theo thứ tự hàng của tệp doanh số.
    meta = pd.DataFrame(
        [
            ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "TX_1", "TX"),
            ("FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"),
            ("FOODS_1_001", "FOODS_1", "FOODS", "TX_1", "TX"),
            ("FOODS_2_001", "FOODS_2", "FOODS", "CA_1", "CA"),
        ],
        columns=["item_id", "dept_id", "cat_id", "store_id", "state_id"],
    )
    sales = rng.poisson([[2.0], [9.0], [5.0], [3.0]], size=(4, STAGE5_N_DAYS))
    wide = meta.copy()
    wide.insert(0, "id", meta["item_id"] + "_" + meta["store_id"] + "_validation")
    wide = pd.concat([wide, pd.DataFrame(sales, columns=[f"d_{d}" for d in days])], axis=1)
    wide.to_csv(paths.raw_data_dir / "sales_train_validation.csv", index=False)

    base_price = np.array([8.0, 2.0, 2.5, 4.0])
    prices = meta[["store_id", "item_id"]].assign(sell_price=base_price)
    prices = prices.merge(pd.DataFrame({"wm_yr_wk": np.unique(weeks)}), how="cross")
    prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].to_csv(
        paths.raw_data_dir / "sell_prices.csv", index=False
    )
    # Byte hỏng: nếu module lỡ mở tập Test niêm phong thì test sẽ vỡ ngay (`L1.1`).
    for sealed in ("sales_train_evaluation.csv", "sample_submission.csv"):
        (paths.raw_data_dir / sealed).write_bytes(b"\x00\xffSEALED")

    build_temporal_folds(days.tolist(), n_splits=2, horizon=STAGE5_HORIZON).to_csv(
        paths.processed_data_dir / "folds.csv", index=False
    )
    ctx = load_stage5_context(paths, config={"data": {"valid_end_day": STAGE5_N_DAYS}})
    oof = rng.uniform(0.5, 8.0, size=ctx.oof_shape).astype(np.float32)

    # Chấm bằng `evaluate_m5_hierarchy()` trên bảng dài, không dùng chung code với `score_oof()`.
    def to_long(values: np.ndarray, day_nums: np.ndarray, col: str) -> pd.DataFrame:
        long_df = meta.loc[meta.index.repeat(len(day_nums))].reset_index(drop=True)
        return long_df.assign(
            d_num=np.tile(day_nums, len(meta)),
            sell_price=np.repeat(base_price, len(day_nums)),
            **{col: values.astype(np.float64).ravel()},
        )

    results = [
        evaluate_m5_hierarchy(
            to_long(sales[:, sp["train_idx"]], sp["train_days"], "sales"),
            to_long(sales[:, sp["val_idx"]], sp["val_days"], "sales"),
            to_long(oof[f_pos], sp["val_days"], "pred"),
        )
        for f_pos, sp in enumerate(ctx.fold_splits)
    ]
    folds = [float(res["wrmsse"]) for res in results]
    np.save(paths.models_dir / "oof_e08_xgboost.npy", oof)
    (paths.models_dir / "e08_xgboost_meta.json").write_text(
        json.dumps(
            {
                "exp_id": "E08",
                "model_name": "xgboost",
                "fold_wrmsse": folds,
                "fold_level_wrmsse": {
                    str(f): {str(k): float(v) for k, v in res["level_wrmsse"].items()}
                    for f, res in enumerate(results)
                },
                "oof_mean": float(oof.mean()),
                "oof_path": "D:\\may-khac\\models\\oof_e08_xgboost.npy",
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "exp_id": ["E08"],
            "val_wrmsse_mean": [np.mean(folds)],
            "val_wrmsse_std": [np.std(folds)],
        }
    ).to_csv(paths.reports_dir / "experiments.csv", index=False)
    return paths, ctx, oof


def test_stage5_rescore_matches_independent_long_format_evaluation(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Điểm tính lại phải khớp hàm chấm độc lập ở mọi fold và mọi cấp."""
    paths, ctx, _ = stage5_project
    assert ctx.oof_shape == (2, 4, STAGE5_HORIZON)
    report = verify_oof_scores(ctx, paths, tol=1e-9)
    assert report["exp_id"].tolist() == ["E08"]
    assert bool(report["ok"].all()), report.to_string()


def test_stage5_verification_flags_misaligned_oof_and_edited_log(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Đảo fold giữ nguyên trung bình OOF nên chỉ phép chấm lại mới phát hiện được."""
    paths, ctx, oof = stage5_project
    oof_path = paths.models_dir / "oof_e08_xgboost.npy"
    for corrupted in (oof[::-1], oof[:, ::-1], np.roll(oof, 1, axis=2)):
        np.save(oof_path, corrupted)
        assert not verify_oof_scores(ctx, paths)["ok"].any()

    np.save(oof_path, oof)
    log_path = paths.reports_dir / "experiments.csv"
    log = pd.read_csv(log_path)
    log["val_wrmsse_mean"] += 2e-4
    log.to_csv(log_path, index=False)
    assert not verify_oof_scores(ctx, paths)["ok"].any()


def test_stage5_oof_loader_rejects_invalid_artifacts(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Artefact thiếu, trùng, lệch kích thước hoặc có giá trị bất hợp lệ phải bị từ chối."""
    paths, ctx, oof = stage5_project
    oof_path = paths.models_dir / "oof_e08_xgboost.npy"

    def with_first_value(value: float) -> np.ndarray:
        bad = oof.copy()
        bad[0, 0, 0] = value
        return bad

    for bad, match in (
        (oof[:, :3], "shape"),
        (with_first_value(np.nan), "non-finite"),
        (with_first_value(-0.1), "negative"),
        (oof * 1.01, "metadata"),
    ):
        np.save(oof_path, bad)
        with pytest.raises(ValueError, match=match):
            load_oof_artifact("E08", ctx.oof_shape, paths)

    with pytest.raises(ValueError, match="shape"):
        score_oof(oof[:1], ctx)
    with pytest.raises(FileNotFoundError, match="E99"):
        load_oof_artifact("E99", ctx.oof_shape, paths)
    oof_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing OOF"):
        load_oof_artifact("E08", ctx.oof_shape, paths)
    (paths.models_dir / "e08_catboost_meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous"):
        load_oof_artifact("E08", ctx.oof_shape, paths)


def test_stage5_context_refuses_days_from_sealed_test_window(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Yêu cầu nạp quá `d_1913` phải bị chặn trước khi đọc dữ liệu (`L1.1`)."""
    paths, _, _ = stage5_project
    with pytest.raises(ValueError, match="1913"):
        load_stage5_context(paths, config={"data": {"valid_end_day": 1914}})


def test_run_evaluation_scores_oof_on_mock_project_and_flags_mismatch(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """`run_evaluation()` chấm OOF trên dữ liệu giả, không đọc file Test, và báo lỗi khi OOF sai."""
    paths, _, oof = stage5_project
    config = {"data": {"valid_end_day": STAGE5_N_DAYS}}
    # File Test trong fixture chứa byte hỏng, nên đọc nhầm sẽ làm vỡ bước này.
    run_evaluation(config=config, paths=paths, steps=("verify",))
    report = pd.read_csv(paths.reports_dir / "stage5_oof_rescore.csv")
    assert report["exp_id"].tolist() == ["E08"] and bool(report["ok"].all())

    np.save(paths.models_dir / "oof_e08_xgboost.npy", oof[::-1])
    with pytest.raises(RuntimeError, match="does not match"):
        run_evaluation(config=config, paths=paths, steps=("verify",))


def test_stage5_figures_skip_ablation_when_retrain_table_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Thiếu `stage5_ablation_retrain.csv` thì chỉ bỏ hình ablation, các hình khác vẫn được vẽ."""
    reports, figures = tmp_path / "reports", tmp_path / "figures"
    reports.mkdir()
    for table in M5Paths.from_root().reports_dir.glob("stage5_*.csv"):
        if table.name != "stage5_ablation_retrain.csv":
            shutil.copy(table, reports)
    plot_stage5_figures(reports, figures)
    drawn = {path.name for path in figures.glob("*.png")}
    assert "stage5_ablation.png" not in drawn
    assert {"stage5_level_scores.png", "stage5_cause_ceilings.png"} <= drawn
    assert "WARNING: missing" in capsys.readouterr().out


def test_weekly_device_falls_back_to_cpu_and_trains(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Không dùng được CUDA thì `E08-W` phải chọn CPU, và huấn luyện được trên CPU."""
    from m5_forecasting import weekly

    _, ctx, _ = stage5_project
    store = weekly.build_store(ctx, 7)
    pred = weekly.train_predict(ctx, store, 0, slice(0, 7), rounds=2, device="cpu")
    assert pred.shape == (4, 7) and np.isfinite(pred).all() and (pred >= 0.0).all()

    def no_cuda(*_args: object, **_kwargs: object) -> None:
        raise weekly.xgb.core.XGBoostError("no CUDA")

    monkeypatch.setattr(weekly.xgb, "train", no_cuda)
    assert weekly.resolve_xgb_device() == "cpu"


def _error_case(**overrides: np.ndarray) -> list[str]:
    """Một chuỗi bán đều 10/ngày, dự báo đúng trừ khi bị ghi đè; trả về các nhãn được gợi ý."""
    base: dict[str, np.ndarray] = {
        # Dao động ±1 để độ lệch chuẩn khác 0.
        "history": 10.0 + np.tile([1.0, -1.0], 50)[None, :],
        "history_prices": np.full((1, 100), 5.0),
        "y_true": np.full((1, 28), 10.0),
        "y_pred": np.full((1, 28), 10.0),
        "prices": np.full((1, 28), 5.0),
        "event_days": np.zeros(28, dtype=bool),
        "snap_days": np.zeros((1, 28), dtype=bool),
    }
    flags = suggest_error_causes(**{**base, **overrides})
    return [cause for cause in ERROR_TAXONOMY if bool(flags[cause].iloc[0])]


def _replace_days(start: int, stop: int, value: float, fill: float = 10.0) -> np.ndarray:
    row = np.full((1, 28), fill)
    row[0, start:stop] = value
    return row


def test_suggest_error_causes_recognises_each_synthetic_case_only() -> None:
    """Mỗi ca tổng hợp phải nhận đúng một nhãn, và chuỗi dự báo tốt không nhận nhãn nào."""
    assert _error_case() == []
    assert _error_case(y_true=_replace_days(5, 12, 0.0)) == ["stockout_zero_inflation"]
    assert _error_case(y_true=_replace_days(5, 11, 0.0)) == []  # 6 ngày: dưới ngưỡng 7.

    promo = {"prices": _replace_days(7, 14, 4.0, fill=5.0)}
    assert _error_case(y_true=_replace_days(7, 14, 14.0), **promo) == ["promo_price_spike"]
    assert _error_case(y_true=_replace_days(7, 14, 8.0), **promo) == []  # Giảm giá, bán không tăng.

    event = np.zeros(28, dtype=bool)
    event[10] = True
    spike = _replace_days(11, 12, 40.0)
    assert _error_case(y_true=spike, event_days=event) == ["holiday_event_shift"]
    assert _error_case(y_true=spike) == ["outlier_bulk_order"]
    # Chuỗi gần như không bán: bán 1 cái là bất thường về thống kê nhưng không phải đơn mua sỉ.
    sparse = {"history": np.zeros((1, 100)), "y_pred": np.zeros((1, 28))}
    assert _error_case(y_true=_replace_days(11, 12, 1.0, fill=0.0), **sparse) == []
    snap = np.zeros((1, 28), dtype=bool)
    snap[0, 3:6] = True
    assert _error_case(y_true=_replace_days(3, 6, 13.0), snap_days=snap) == ["holiday_event_shift"]

    new_prices = np.full((1, 100), np.nan)
    new_prices[0, -55:] = 5.0
    assert _error_case(history_prices=new_prices) == ["cold_start_new_item"]


def test_error_template_ranks_by_impact_within_strata() -> None:
    """Chế độ xếp hạng lấy đúng các lỗi lớn nhất, chia đều cho từng fold."""
    errors = pd.DataFrame({"fold": [0] * 5 + [1] * 5, "impact": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]})
    top = generate_error_analysis_template(errors, n_samples=4, rank_by="impact")
    assert top["impact"].tolist() == [9, 8, 7, 6]
    by_fold = generate_error_analysis_template(
        errors, n_samples=4, rank_by="impact", stratify_by="fold"
    )
    assert by_fold["impact"].tolist() == [9, 8, 4, 3]
    assert not by_fold[list(ERROR_TAXONOMY)].to_numpy().any()
    with pytest.raises(ValueError, match="divisible"):
        generate_error_analysis_template(errors, 5, rank_by="impact", stratify_by="fold")
    with pytest.raises(ValueError, match="requires rank_by"):
        generate_error_analysis_template(errors, 4, stratify_by="fold")


def test_stage5_error_table_and_groups_add_up_to_level_12_score(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Đóng góp từng chuỗi và từng nhóm phải cộng lại đúng điểm cấp 12."""
    _, ctx, oof = stage5_project
    level_12 = score_oof(oof, ctx)[1][:, 11]
    table = build_error_table(oof, ctx)
    assert table.groupby("fold")["contribution"].sum().to_numpy() == pytest.approx(level_12)

    # Dòng 5 là fold 1, chuỗi 1: đối chiếu trực tiếp với ma trận gốc.
    truth = ctx.sales_mat[1, ctx.fold_splits[1]["val_idx"]]
    assert table.loc[5, "actual_total"] == pytest.approx(truth.sum())
    worst = ctx.fold_splits[1]["val_days"][np.abs(oof[1, 1] - truth).argmax()]
    assert table.loc[5, "worst_day"] == worst

    groups = disaggregate_scores({"E08": oof}, ctx)
    totals = (groups["revenue_share"] * groups["weighted_rmsse"]).groupby(groups["axis"]).sum()
    # Tỷ trọng nhóm đổi theo fold nhưng tổng có trọng số vẫn phải bằng trung bình 5 fold.
    assert totals.to_numpy() == pytest.approx(np.full(len(totals), level_12.mean()))

    sample = select_error_sample(table, n_samples=4)
    assert sample["fold"].tolist() == [0, 0, 1, 1]
    assert not sample["reviewed"].any()


def test_stage5_cause_ceiling_reaches_zero_error_when_everything_is_fixed(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Gắn một nhãn cho mọi cửa sổ thì cận trên bằng toàn bộ WRMSSE; không gắn thì bằng 0."""
    _, ctx, oof = stage5_project
    table = build_error_table(oof, ctx)
    table[list(ERROR_TAXONOMY)] = False
    table["promo_price_spike"] = True
    gains = estimate_cause_ceilings(oof, ctx, table).set_index("cause")["ceiling_gain"]
    assert gains["promo_price_spike"] == pytest.approx(score_oof(oof, ctx)[0].mean())
    assert gains.drop("promo_price_spike").to_numpy() == pytest.approx(np.zeros(5))


def test_stage5_model_comparison_prefers_the_more_accurate_model(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Hiệu `A - B` phải âm ở cả ba góc nhìn khi A gần sự thật hơn."""
    _, ctx, oof = stage5_project
    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits])
    better = 0.8 * truth + 0.2 * oof
    row = compare_models({"A": better, "B": oof}, [("A", "B")], ctx).iloc[0]
    assert row["wins_a"] == 2
    assert row["mean_diff"] == pytest.approx(-0.8 * score_oof(oof, ctx)[0].mean(), rel=1e-5)
    assert row["level12_ci_high"] < 0.0
    assert row["dm_stat"] < 0.0


def test_stage5_validation_features_and_shap_match_full_pipeline(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Bản dựng tiết kiệm RAM phải trùng bản đầy đủ của TV2, và SHAP phải cộng đúng dự báo."""
    _, ctx, _ = stage5_project
    split = ctx.fold_splits[1]
    full = build_feature_store(ctx).build_fold_matrices(
        split["train_idx"], split["val_idx"], E08_SPEC
    )
    light = build_validation_features(build_feature_store(ctx), ctx, fold_pos=1)
    np.testing.assert_array_equal(light.to_numpy(), full["X_va"])

    booster = xgb.train(
        {"objective": "reg:tweedie", "max_depth": 3},
        xgb.DMatrix(full["X_tr"], label=full["y_tr"]),
        num_boost_round=10,
    )
    phi, base = compute_shap_values(booster, light)
    expected = booster.predict(xgb.DMatrix(light.to_numpy()))
    assert np.exp(base + phi.sum(axis=1)) == pytest.approx(expected, rel=1e-3)

    checks = run_behavioral_checks(booster, light).set_index("kind")
    assert checks.loc["INV", "pass_rate"] == 1.0


def test_stage5_error_step_keeps_sheet_already_reviewed_by_a_person(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray], tmp_path: Path
) -> None:
    """Chạy lại GĐ 5 không được xóa nhãn người rà soát đã điền vào bảng 100 mẫu."""
    _, ctx, oof = stage5_project
    sheet_path = tmp_path / "stage5_error_sample_100.csv"
    run_error_step({"E08": oof}, ctx, tmp_path)
    sheet = pd.read_csv(sheet_path)
    sheet.loc[0, "reviewed"] = True
    sheet.to_csv(sheet_path, index=False)
    reviewed_text = sheet_path.read_text(encoding="utf-8")

    run_error_step({"E08": 0.5 * oof}, ctx, tmp_path)
    assert sheet_path.read_text(encoding="utf-8") == reviewed_text


def test_stage5_error_decomposition_separates_bias_from_noise(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Dự báo lệch đều một mức lớn thì gần như toàn bộ sai số phải là lệch mức."""
    _, ctx, oof = stage5_project
    parts = ["level_bias", "poisson_noise", "other"]
    normal = decompose_errors(oof, ctx, build_error_table(oof, ctx))
    assert normal[parts].sum(axis=1).to_numpy() == pytest.approx(np.ones(len(normal)))
    assert (normal[parts] >= -1e-9).all().all()

    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits])
    shifted = truth + 1000.0
    biased = decompose_errors(shifted, ctx, build_error_table(shifted, ctx))
    assert biased.loc[0, "level_bias"] > 0.99


def test_stage5_monotone_variant_never_lowers_forecast_when_price_drops(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Biến thể đơn điệu phải chạy cùng `full` và giữ tổng dự báo không giảm khi giảm giá."""
    _, ctx, _ = stage5_project
    result = run_feature_ablation(
        ctx, {"full": E08_SPEC}, day_stride=1, num_rounds=5, n_threads=2
    ).set_index(["variant", "fold"])
    assert sorted(result.index.unique("variant")) == ["full", "monotone_price"]
    assert (result.loc["monotone_price", "price_cut_total_ratio"] >= 1.0).all()
    assert np.isfinite(result["wrmsse"]).all()


def test_stage5_day_sampling_keeps_every_event_and_total_weight() -> None:
    """Bỏ sót Giáng sinh từng làm fold 0 sai nặng, nên ngày sự kiện phải luôn có mặt."""
    is_event = np.zeros(400, dtype=bool)
    is_event[[30, 101, 330]] = True
    days, weights = _sample_train_days(np.arange(365), is_event, day_stride=5)
    assert {30, 101, 330} <= set(days.tolist())
    assert (np.diff(days) > 0).all()
    assert days[-1] == 364
    assert weights.sum() == pytest.approx(365.0)
    assert (weights[np.isin(days, [30, 101, 330])] == 1.0).all()


def test_stage5_ablation_summary_uses_with_minus_without() -> None:
    """Hiệu âm phải nghĩa là thành phần có ích, kể cả với thành phần được thêm vào `full`."""
    scores = {
        "full": [0.70, 0.72],
        "no_lag_rolling": [0.90, 0.95],
        "no_price_snap": [0.69, 0.70],
        "no_zero_filter": [0.70, 0.73],
        "add_target_encoding": [0.80, 0.83],
        "monotone_price": [0.71, 0.74],
    }
    frame = pd.DataFrame(
        [
            {"variant": name, "fold": fold, "wrmsse": value}
            for name, values in scores.items()
            for fold, value in enumerate(values)
        ]
    )
    out = summarize_retrain_ablation(frame).set_index("component")
    assert out.loc["Đặc trưng lag/rolling", "mean_diff"] == pytest.approx(-0.215)
    assert out.loc["Đặc trưng lag/rolling", "wins_with"] == 2
    assert out.loc["Đặc trưng giá và SNAP", "mean_diff"] == pytest.approx(0.015)
    assert out.loc["Target encoding (LOO)", "mean_diff"] == pytest.approx(0.105)
    assert out.loc["Ràng buộc đơn điệu theo giá", "diff_fold_1"] == pytest.approx(0.02)


def test_stage5_shap_directions_flag_compensation_but_not_group_effect() -> None:
    """Đặc trưng bù trừ phải lộ dấu ngược khi xét riêng và đúng dấu khi xét cả nhóm."""
    zero_rate = np.linspace(0.0, 1.0, 50)
    features = pd.DataFrame({"roll_mean_28": 1.0 - zero_rate, "zero_rate_28": zero_rate})
    phi = pd.DataFrame({"roll_mean_28": -2.0 * zero_rate, "zero_rate_28": 0.5 * zero_rate})
    out = compare_feature_directions(features, phi, 5.0 - 5.0 * zero_rate).set_index("feature")
    assert out.loc["zero_rate_28", "rho_sales"] == pytest.approx(-1.0)
    assert out.loc["zero_rate_28", "rho_shap"] == pytest.approx(1.0)
    assert out.loc["zero_rate_28 (cả nhóm)", "rho_shap"] == pytest.approx(-1.0)

    ranks = measure_shap_stability([phi.to_numpy(), phi.to_numpy()], list(phi))
    assert ranks["feature"].tolist() == ["roll_mean_28", "zero_rate_28"]
    assert ranks[["rank_fold_0", "rank_fold_1"]].to_numpy().tolist() == [[1, 1], [2, 2]]


def test_stage5_eda_shap_alignment_recovers_known_multipliers(
    stage5_project: tuple[M5Paths, Stage5Context, np.ndarray],
) -> None:
    """Cài sẵn hệ số cuối tuần và SNAP vào `phi` thì bảng phải trả lại đúng hệ số đó."""
    _, ctx, _ = stage5_project
    features = build_validation_features(build_feature_store(ctx), ctx, fold_pos=1)
    # Dữ liệu tổng hợp không có ngày SNAP nên đặt xen kẽ để cả hai nhóm đều có dòng.
    calendar = ctx.calendar_df.copy()
    snap_days = np.arange(len(calendar)) % 2
    calendar[["snap_CA", "snap_TX", "snap_WI"]] = np.column_stack([snap_days] * 3)
    ctx = replace(ctx, calendar_df=calendar)
    features["snap_active"] = (features.index.to_numpy() // ctx.oof_shape[1]) % 2
    phi = pd.DataFrame(0.0, index=features.index, columns=features.columns)
    phi.loc[features["wday"] <= 2, "wday"] = np.log(1.2)
    phi["snap_active"] = np.log(1.1) * features["snap_active"]
    series_pos = features.index.to_numpy() % ctx.oof_shape[1]
    out = compare_eda_with_shap(features, phi, series_pos, ctx).set_index("group")
    assert out.loc[["T7", "CN", "T2"], "shap_factor"].tolist() == pytest.approx([1.2, 1.2, 1.0])
    recent = ctx.sales_mat[:, -365:].sum(axis=0)
    wday = ctx.calendar_df.set_index("d").loc[ctx.day_cols, "wday"].to_numpy()[-365:]
    assert out.loc["T7", "eda_ratio"] == pytest.approx(recent[wday == 1].mean() / recent.mean())
    snap = out.loc[out["pattern"] == "SNAP", "shap_factor"].dropna()
    assert len(snap) > 0
    assert snap.to_numpy() == pytest.approx(np.full(len(snap), 1.1))


@pytest.fixture(scope="module")
def e08_demo():
    """Nạp mô hình cuối một lần; bỏ qua nếu máy không có file mô hình hoặc dữ liệu thô."""
    from m5_forecasting.demo import E08Demo

    try:
        return E08Demo()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_demo_e08_matches_locked_test_forecast(e08_demo) -> None:
    """Dự báo trong demo phải trùng dự báo đã khóa và được chấm trên tập Test."""
    locked_path = e08_demo.paths.reports_dir / "final_E08" / "du_bao_test.npz"
    locked = np.load(locked_path)["E08"]
    for (store, item), series in list(e08_demo.index.items())[::1500]:
        request = ForecastRequest(
            store_id=store,
            item_id=item,
            start_date="2016-04-25",
            recent_sales=e08_demo.recent_sales(store, item),
        )
        np.testing.assert_allclose(e08_demo.predict(request), locked[series], atol=1e-5)


def test_demo_e08_rejects_unknown_series_and_other_start_dates(e08_demo) -> None:
    """Chuỗi không tồn tại hoặc ngày bắt đầu khác kỳ Test đều bị từ chối."""
    base = {"store_id": "CA_1", "item_id": "FOODS_3_064", "recent_sales": [1.0] * 7}
    with pytest.raises(ValueError):
        e08_demo.predict(ForecastRequest(**base, start_date="2016-05-01"))
    with pytest.raises(ValueError):
        e08_demo.series_index("CA_1", "KHONG_CO")


def test_demo_e08_explain_views_and_missing_files_guard(e08_demo, tmp_path: Path) -> None:
    """Kiểm tra biên ngày SHAP, các hàm hiển thị demo và từ chối sạch khi thiếu file."""
    from m5_forecasting.demo import (
        E08Demo,
        build_demo,
        forecast_view,
        validate_view,
        waterfall_view,
    )

    for bad_day in (0, -1, 29, True, None, 1.5, float("nan")):
        with pytest.raises(ValueError):
            e08_demo.explain("CA_1", "FOODS_3_064", bad_day)  # type: ignore[arg-type]

    exp = e08_demo.explain("CA_1", "FOODS_3_064", 1)
    assert len(exp.values) == len(e08_demo.feature_names)
    assert np.isfinite(exp.values).all()

    summary, fig, table = forecast_view(e08_demo, "CA_1", "FOODS_3_064", 28)
    assert "E08" in summary
    assert fig is not None
    assert len(table) == 28

    # Định danh có khoảng trắng hai đầu phải được chuẩn hóa nhất quán với ForecastRequest.
    pad_summary, pad_fig, pad_table = forecast_view(e08_demo, " CA_1 ", " FOODS_3_064 ", 28)
    assert "E08" in pad_summary and pad_fig is not None and len(pad_table) == 28
    blank_summary, blank_fig, blank_table = forecast_view(e08_demo, "   ", "FOODS_3_064", 28)
    assert "Đầu vào bị từ chối" in blank_summary and blank_fig is None and blank_table is None

    wf = waterfall_view(e08_demo, "CA_1", "FOODS_3_064", 1)
    assert wf is not None
    for bad_wf_day in (0, None, True, 1.5):
        assert waterfall_view(e08_demo, "CA_1", "FOODS_3_064", bad_wf_day) is None
    assert "Bị từ chối" in validate_view(35, "1, 0, 2, 3, 0, 1, 4", 2.5, "2016-04-25")
    assert "Bị từ chối" in validate_view(28, None, 2.5, "2016-04-25")
    assert "Bị từ chối" in validate_view(28, "1, 0, 2, 3, 0, 1, 4", 2.5, None)
    assert "Hợp lệ" in validate_view(28, "1, 0, 2, 3, 0, 1, 4", 2.5, "2016-04-25")

    app = build_demo(e08_demo)
    assert app is not None

    with pytest.raises(FileNotFoundError):
        E08Demo(paths=M5Paths.from_root(tmp_path))


def test_tv3_modules_import_without_stage4_and_benchmark_helpers_cross_platform(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bảo đảm mọi module TV3 nạp sạch qua `train.py`, backend Agg và helper đa nền tảng."""
    import importlib
    import os

    import matplotlib

    for mod_name in ("stage5", "benchmark", "final_test", "weekly", "report_e08", "demo"):
        importlib.import_module(f"m5_forecasting.{mod_name}")

    assert matplotlib.get_backend().lower() == "agg"

    from m5_forecasting import benchmark as bench_mod
    from m5_forecasting import final_test as final_mod

    info = bench_mod.describe_machine()
    assert info["device"] == "cpu"
    assert isinstance(info["threads"], int) and info["threads"] >= 1
    assert isinstance(info["ram_gb"], float) and info["ram_gb"] > 0.0
    assert bench_mod.peak_ram_mb() > 0.0

    # Nếu `os.sysconf` trả giá trị âm (-1), `describe_machine` phải rơi sạch sang `psutil`.
    monkeypatch.setattr(os, "sysconf", lambda _name: -1, raising=False)
    fallback_info = bench_mod.describe_machine()
    assert isinstance(fallback_info["ram_gb"], float) and fallback_info["ram_gb"] > 0.0

    # Khi OS không trả peak_wset/ru_maxrss, `peak_ram_mb` phải dự phòng sạch sang RSS.
    monkeypatch.setattr(bench_mod, "get_process_peak_wset_mb", lambda: None)
    assert bench_mod.peak_ram_mb() > 0.0

    # Khóa tập Test: đã có `ket_qua_test.json` thì `open_test` bắt buộc từ chối chạy lại.
    fake_paths = M5Paths.from_root(tmp_path)
    out_dir = fake_paths.reports_dir / final_mod.OUTPUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ket_qua_test.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already opened"):
        final_mod.open_test(fake_paths)


def test_error_review_100_samples_synced_and_summarized() -> None:
    """100/100 mẫu lỗi phải đã rà soát, đồng bộ giữa 2 CSV và khớp bảng tổng hợp."""
    from m5_forecasting.report_e08 import (
        CAUSE_LABELS,
        NON_TAXONOMY_CAUSES,
        _parse_cause_tokens,
        summarize_review_table,
    )

    paths = M5Paths.from_root()
    st_path = paths.reports_dir / "stage5_error_sample_100.csv"
    ra_path = paths.reports_dir / "bao_cao_E08" / "bang" / "ra_soat_100_mau.csv"
    sum_path = paths.reports_dir / "bao_cao_E08" / "bang" / "tong_hop_ra_soat_100_mau.csv"
    if not (st_path.is_file() and ra_path.is_file() and sum_path.is_file()):
        pytest.skip("error review artifacts not generated")

    st = pd.read_csv(st_path, keep_default_na=False)
    ra = pd.read_csv(ra_path, keep_default_na=False)
    summary_disk = pd.read_csv(sum_path)

    assert len(st) == 100 and len(ra) == 100
    assert (st["item_id"].values == ra["item_id"].values).all()
    assert (st["store_id"].values == ra["store_id"].values).all()
    assert (st["fold"].astype(int).values == ra["fold"].astype(int).values).all()

    assert (st["reviewed"].astype(str) == "True").all()
    assert (ra["reviewed"].astype(str) == "True").all()
    assert (ra["reviewer_cause"].astype(str).str.strip() != "").all()
    assert (ra["reviewer_notes"].astype(str).str.strip() != "").all()
    assert (st["notes"].values == ra["reviewer_notes"].values).all()

    allowed = set(CAUSE_LABELS.values()) | set(NON_TAXONOMY_CAUSES)
    for i in range(100):
        tokens = _parse_cause_tokens(ra.loc[i, "reviewer_cause"])
        assert tokens and tokens <= allowed
        for col, label in CAUSE_LABELS.items():
            assert (label in tokens) == (str(st.loc[i, col]) == "True")

    recomputed = summarize_review_table(ra)
    pd.testing.assert_frame_equal(recomputed, summary_disk)
    assert int(recomputed["n_reviewed"].iloc[0]) == 100
    assert (
        recomputed["reviewed_count"]
        == recomputed["confirmed_from_suggested"] + recomputed["newly_added"]
    ).all()
    assert (
        recomputed["delta"]
        == recomputed["newly_added"] - recomputed["removed_false_positive"]
    ).all()
    none_count = int(
        recomputed.loc[
            recomputed["cause"] == "(không thuộc 5 nhóm chuẩn)", "reviewed_count"
        ].iloc[0]
    )
    non_tax_only_sum = int(
        recomputed.loc[
            recomputed["group"] == "non_taxonomy", "only_outside_taxonomy_5"
        ].sum()
    )
    assert non_tax_only_sum == none_count == 64


def test_summarize_review_table_string_false_and_invariants() -> None:
    """`summarize_review_table` không đếm `'False'` là đã rà soát và giữ bất biến cộng."""
    from m5_forecasting.report_e08 import _parse_bool_flag, summarize_review_table

    assert _parse_bool_flag("False") is False
    assert _parse_bool_flag("false") is False
    assert _parse_bool_flag("") is False
    assert _parse_bool_flag("0") is False
    assert _parse_bool_flag("True") is True
    assert _parse_bool_flag("1") is True
    assert _parse_bool_flag(True) is True
    assert _parse_bool_flag(False) is False

    df = pd.DataFrame(
        {
            "suggested_causes": ["hết hàng", "không có", "lễ/SNAP"],
            "reviewer_cause": ["", "hết hàng; phản ứng trễ", "phản ứng trễ"],
            "reviewed": ["False", "True", "False"],
        }
    )
    summary = summarize_review_table(df)
    assert int(summary["n_reviewed"].iloc[0]) == 1
    assert int(summary["n_total"].iloc[0]) == 3
    by_cause = summary.set_index("cause")
    assert int(by_cause.loc["hết hàng", "reviewed_count"]) == 1
    assert int(by_cause.loc["(không thuộc 5 nhóm chuẩn)", "reviewed_count"]) == 0
    assert int(by_cause.loc["phản ứng trễ", "reviewed_count"]) == 1
    assert int(by_cause.loc["phản ứng trễ", "newly_added"]) == 1
    assert int(by_cause.loc["phản ứng trễ", "only_outside_taxonomy_5"]) == 0
    assert (
        summary["reviewed_count"]
        == summary["confirmed_from_suggested"] + summary["newly_added"]
    ).all()


def test_merge_preserved_reviews_key_alignment_and_sample_fallback() -> None:
    """Gộp rà soát phải khớp theo `(fold, item_id, store_id)` và lấy fallback từ `sample`."""
    from m5_forecasting.report_e08 import merge_preserved_reviews

    review = pd.DataFrame(
        {
            "fold": [0, 1],
            "item_id": ["ITEM_A", "ITEM_B"],
            "store_id": ["CA_1", "TX_2"],
            "reviewer_cause": ["", ""],
            "reviewer_notes": ["", ""],
            "reviewed": [False, False],
        }
    )
    sample = pd.DataFrame(
        {
            "fold": [0, 1],
            "item_id": ["ITEM_A", "ITEM_B"],
            "store_id": ["CA_1", "TX_2"],
            "stockout_zero_inflation": ["True", "False"],
            "promo_price_spike": ["False", "False"],
            "holiday_event_shift": ["False", "True"],
            "cold_start_new_item": ["False", "False"],
            "outlier_bulk_order": ["False", "False"],
            "notes": ["note A from sample", "note B from sample"],
            "reviewed": ["True", "False"],
        }
    )
    # 1) Khi `filled` bị đảo thứ tự dòng (vd sắp xếp trong Excel), nhãn vẫn gắn đúng SKU.
    shuffled_filled = pd.DataFrame(
        {
            "fold": [1, 0],
            "item_id": ["ITEM_B", "ITEM_A"],
            "store_id": ["TX_2", "CA_1"],
            "reviewer_cause": ["phản ứng trễ", "hết hàng"],
            "reviewer_notes": ["note B filled", "note A filled"],
            "reviewed": ["True", "True"],
        }
    )
    merged_keyed = merge_preserved_reviews(review, sample, shuffled_filled)
    assert list(merged_keyed["reviewer_cause"]) == ["hết hàng", "phản ứng trễ"]
    assert list(merged_keyed["reviewer_notes"]) == ["note A filled", "note B filled"]
    assert list(merged_keyed["reviewed"]) == [True, True]

    # 2) Khi chưa có `ra_soat_100_mau.csv` (`filled=None`), phải giữ phần đã rà soát trong `sample`.
    merged_fallback = merge_preserved_reviews(review, sample, filled=None)
    assert list(merged_fallback["reviewer_cause"]) == ["hết hàng", ""]
    assert list(merged_fallback["reviewer_notes"]) == ["note A from sample", ""]
    assert list(merged_fallback["reviewed"]) == [True, False]


def test_stage_b_report_consistency_checks() -> None:
    """Bảo đảm các lỗi tài liệu GĐ B (MA28, RAM kép, 0/100, MSSV, Smooth) đã được sửa."""
    paths = M5Paths.from_root()
    bao_cao = (paths.reports_dir / "bao_cao_E08" / "BAO_CAO.md").read_text(encoding="utf-8")
    tv3 = (paths.reports_dir / "bao_cao_tv3" / "BAO_CAO_TV3.md").read_text(encoding="utf-8")
    card = (paths.models_dir / "MODEL_CARD.md").read_text(encoding="utf-8")

    # Mục 4.6 BAO_CAO.md phải có 1,188 cho MA28 (không còn dấu '—').
    assert "| Trung bình 28 ngày (MA28) | 1,118 | 1,188 |" in bao_cao
    # Không còn trạng thái 0/100 hay chưa rà soát ở cả 3 báo cáo, và Smooth khớp 0,942.
    for text in (bao_cao, tv3, card):
        assert "(0/100)" not in text
        assert "100/100" in text
        assert "chưa được người rà soát xác nhận" not in text
        assert "chưa có người rà soát" not in text
        assert "Smooth 0,942" in text
        assert "Smooth 0,943" not in text
    assert "chưa được rà soát bằng mắt" not in tv3
    # MODEL_CARD Mục 4 phải nêu rõ cả hai ngưỡng Peak RAM (Colab & cục bộ).
    sec4 = card.split("## 4.")[1].split("## 5.")[0]
    assert "12.288 MB" in sec4 and "24.576 MB" in sec4
    # Đầu BAO_CAO_TV3.md phải có đủ Họ tên và MSSV thật của TV3 (không còn placeholder).
    assert "CHƯA ĐIỀN" not in tv3.splitlines()[7]
    assert "Đinh Huy Hoàng" in tv3.splitlines()[7]
    assert "2451062013" in tv3.splitlines()[7]
    # Notebook 02 Cell 13 phải có đủ cả text/plain và text/html với 100 / 100.
    nb_path = paths.root / "notebooks" / "02-error-analysis.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell13_outputs = nb["cells"][13]["outputs"]
    assert "100 / 100" in "".join(cell13_outputs[0]["text"])
    assert "text/html" in cell13_outputs[1]["data"]
    assert "text/plain" in cell13_outputs[1]["data"]


def test_stage_d_report_consistency_with_stage_c_artifacts() -> None:
    """Đối chiếu chéo số liệu Giai đoạn C/D giữa CSV/JSON, các file Markdown và PDF."""
    paths = M5Paths.from_root()
    summary_path = paths.reports_dir / "stage_c_summary.json"
    ram_path = paths.reports_dir / "stage_c_ram_benchmark.json"
    if not (summary_path.is_file() and ram_path.is_file()):
        pytest.skip("stage C artifacts not generated")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ram = json.loads(ram_path.read_text(encoding="utf-8"))
    exp_df = pd.read_csv(paths.reports_dir / "experiments.csv").set_index("exp_id")

    bao_cao = (paths.reports_dir / "bao_cao_E08" / "BAO_CAO.md").read_text(encoding="utf-8")
    tv3 = (paths.reports_dir / "bao_cao_tv3" / "BAO_CAO_TV3.md").read_text(encoding="utf-8")
    xai = (paths.root / "docs" / "XAI.md").read_text(encoding="utf-8")
    card = (paths.models_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
    bench_readme = (paths.reports_dir / "benchmark_local" / "README.md").read_text(
        encoding="utf-8"
    )
    readme = (paths.root / "README.md").read_text(encoding="utf-8")

    # Mọi thí nghiệm GĐ C (E11..E14) phải khớp giữa experiments.csv, summary.json và báo cáo.
    by_id = {row["exp_id"]: row for row in summary["summary"]}
    for exp_id in ("E11", "E12", "E13", "E14"):
        assert exp_id in exp_df.index
        assert str(exp_df.loc[exp_id, "decision"]) == "discard"
        val_csv = float(exp_df.loc[exp_id, "val_wrmsse_mean"])
        assert val_csv == pytest.approx(float(by_id[exp_id]["val_wrmsse_mean"]), abs=1e-12)
        vn_4 = f"{val_csv:.4f}".replace(".", ",")
        for doc in (bao_cao, tv3, card):
            assert exp_id in doc
            assert vn_4 in doc
        assert f"{val_csv:.4f}" in readme

    # Chẩn đoán giảm giá gốc (E14) phải khớp nhất quán ở BAO_CAO, BAO_CAO_TV3, XAI, MODEL_CARD.
    e14 = by_id["E14"]
    assert float(e14["dir_price_all5_pass"]) == pytest.approx(0.94415, abs=1e-4)
    assert float(e14["dir_price_rel3_pass"]) == pytest.approx(1.0, abs=1e-12)
    for doc in (bao_cao, tv3, xai, card):
        assert "94,4%" in doc
        assert "100,0%" in doc
        assert "0,808" in doc
        assert "+0,0078" in doc

    # Số liệu tối ưu RAM đỉnh GĐ C phải khớp JSON và xuất hiện ở các báo cáo hiệu năng.
    os_red_mb = f"{float(ram['fold0_os_peak_reduction_mb']):,.1f}".replace(",", "X").replace(
        ".", ","
    ).replace("X", ".")
    assert os_red_mb == "5.706,1"
    for doc in (bao_cao, tv3, card, bench_readme):
        assert "16.959,5" in doc
        assert "22.665,6" in doc
        assert "5.706,1" in doc
        assert "18.011,7" in doc

    # Không còn dòng lỗi thời "chưa được thử nghiệm" / "chưa thử nghiệm" cho đề xuất GĐ C.
    assert "chưa được thử nghiệm" not in bao_cao
    assert "chưa thử nghiệm trừ đề xuất đầu" not in tv3
    assert "sẽ được ghi nhận riêng ở Giai đoạn C" not in bench_readme

    # MODEL_CARD Mục 6.3 phải chứa đủ dòng ablation ràng buộc đơn điệu 5 biến (+0,026).
    assert "Ràng buộc đơn điệu theo giá" in card
    assert "+0,026" in card

    # Lệnh tái lập GĐ C trong BAO_CAO và BAO_CAO_TV3 phải nêu rõ cờ --steps đầy đủ.
    expected_stage_c_cmd = (
        "python -m m5_forecasting.stage_c --steps ram,e11,e12,e13,e14,diagnostics"
    )
    assert expected_stage_c_cmd in bao_cao
    assert expected_stage_c_cmd in tv3

    # Notebook 02 mục 1 (Cell 2 & Cell 3) phải khớp đủ 16 thí nghiệm E00..E14.
    nb = json.loads((paths.root / "notebooks" / "02-error-analysis.ipynb").read_text("utf-8"))
    cell2_src = "".join(nb["cells"][2]["source"])
    cell3_out = "".join(nb["cells"][3]["outputs"][0]["text"])
    assert "16 thí nghiệm" in cell2_src
    for exp_id in ("E11", "E12", "E13", "E14"):
        assert exp_id in cell3_out

    # Các tài liệu điều phối (IMPLEMENTATION_PLAN, RUBRIC_AND_TEAM_PLAN) đã đồng bộ GĐ C.
    impl_plan = (paths.root / "docs" / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    rubric_plan = (paths.root / "docs" / "RUBRIC_AND_TEAM_PLAN.md").read_text(encoding="utf-8")
    assert "E11–E14" in impl_plan
    assert "E11–E14" in rubric_plan
    assert "Đang hoàn thiện báo cáo & cải tiến CV" not in rubric_plan

    # PDF đã được xuất lại sạch và hợp lệ (%PDF-, dung lượng > 100 KB).
    pdf_path = paths.reports_dir / "bao_cao_tv3" / "BAO_CAO_TV3.pdf"
    assert pdf_path.is_file()
    assert pdf_path.read_bytes()[:5] == b"%PDF-"
    assert pdf_path.stat().st_size > 100_000


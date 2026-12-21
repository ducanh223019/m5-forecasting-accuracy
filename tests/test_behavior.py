"""Kiểm thử lớp 3: độ chính xác `WRMSSE`, kiểm định thống kê, CheckList và `FastAPI` phục vụ.

Vị trí trong DAG `data -> train -> evaluate`: bảo đảm tính đúng đắn của nhánh `evaluate` và
lớp phục vụ mô hình (kế hoạch GĐ 5–6). Phụ trách: TV3 (`Evaluation, XAI & Serving Lead`).
Quy tắc chống rò rỉ chính: tính trọng số 12 cấp `WRMSSE` chỉ trên cửa sổ cuối của tập `train`
(chống rò rỉ `L2`) và kiểm soát đầu vào/đầu ra nghiêm ngặt tại `/predict`.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from m5_forecasting.evaluate import (
    M5_HIERARCHY_LEVEL_COLS,
    aggregate_hierarchy_levels,
    alpaydin_5x2cv_f_test,
    bootstrap_confidence_interval,
    check_satisficing_metrics,
    compute_m5_hierarchy_weights,
    compute_rmsse,
    compute_wrmsse,
    evaluate_m5_hierarchy,
    evaluate_predictions,
    generate_error_analysis_template,
    paired_wilcoxon_or_ttest,
)
from m5_forecasting.serve import create_app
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
            "p95_latency_ms": 12.0,
            "min_pred": 0.0,
        },
        thresholds={
            "max_train_time_sec": 2700.0,
            "max_ram_mb": 12288.0,
            "max_latency_ms": 100.0,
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


def test_fastapi_health_and_predict_contract_and_latency() -> None:
    """Kiểm tra hợp đồng JSON `/health`, `/predict` không âm và độ trễ `< 100 ms`."""
    app = create_app()
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_body = health_resp.json()
    assert health_body["status"] == "ok"
    assert health_body["model_loaded"] is False

    payload = {
        "store_id": "CA_1",
        "item_id": "HOBBIES_1_001",
        "start_date": "2016-04-25",
        "horizon": 14,
        "recent_sales": [1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 2.0],
        "sell_price": 3.5,
    }
    pred_resp = client.post("/predict", json=payload)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["store_id"] == "CA_1"
    assert body["item_id"] == "HOBBIES_1_001"
    assert body["horizon"] == 14
    assert len(body["predictions"]) == 14
    assert all(p >= 0.0 for p in body["predictions"])
    assert body["latency_ms"] < 100.0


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
def test_fastapi_predict_rejects_invalid_json_payloads(overrides: dict[str, object]) -> None:
    """Kiểm tra `POST /predict` trả HTTP 422 khi `horizon`, ngày, giá hoặc chuỗi bán hàng sai."""
    client = TestClient(create_app())
    base_payload: dict[str, object] = {
        "store_id": "CA_1",
        "item_id": "HOBBIES_1_001",
        "start_date": "2016-04-25",
        "horizon": 7,
        "recent_sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
    base_payload.update(overrides)
    resp = client.post("/predict", json=base_payload)
    assert resp.status_code == 422


def test_fastapi_predict_rejects_nan_recent_sales() -> None:
    """Kiểm tra `POST /predict` từ chối JSON chứa `NaN` trong `recent_sales` (HTTP 422)."""
    client = TestClient(create_app())
    raw_json = (
        '{"store_id": "CA_1", "item_id": "HOBBIES_1_001", '
        '"start_date": "2016-04-25", "horizon": 7, '
        '"recent_sales": [1.0, NaN, 2.0, 3.0, 4.0, 5.0, 6.0]}'
    )
    resp = client.post("/predict", content=raw_json, headers={"Content-Type": "application/json"})
    assert resp.status_code == 422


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
    filtered_train = train_df[
        ~((train_df["item_id"] == "ITEM_4") & (train_df["d_num"] > 5))
    ].copy()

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
def test_fastapi_predict_returns_500_for_invalid_custom_predictor_outputs(
    bad_output: list[float],
) -> None:
    """Kiểm tra API trả HTTP 500 khi bộ dự báo tùy biến sinh `NaN`, `Inf` hoặc sai độ dài."""
    client = TestClient(create_app(predictor=lambda _req: bad_output))
    payload = {
        "store_id": "CA_1",
        "item_id": "HOBBIES_1_001",
        "start_date": "2016-04-25",
        "horizon": 7,
        "recent_sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 500

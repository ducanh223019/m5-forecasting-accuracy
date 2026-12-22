"""Kiểm thử lớp 2: tính tất định, cấu hình/đường dẫn, `temporal CV` và chống rò rỉ dữ liệu.

Vị trí trong DAG `data -> train -> evaluate`: kiểm tra cả 3 giai đoạn ở quy mô tổng hợp
(kế hoạch GĐ 1, 3–4). Phụ trách: TV2 (`Modeling, Experimentation & Tuning Lead`).
Quy tắc chống rò rỉ chính: bắt buộc `lag >= 28` (`L3.1`), `groupby("id")` khi dịch chuyển
(`L3.2`), mã hóa mục tiêu `LOO` nội bộ từng `fold` (`L1.2`) và cô lập `embargo_days`.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m5_forecasting import __main__ as cli_main
from m5_forecasting.config import (
    M5Paths,
    get_reproducibility_metadata,
    load_config,
    resolve_raw_data_dir,
    seed_everything,
)
from m5_forecasting.dataset import build_temporal_folds, prepare_dataset
from m5_forecasting.evaluate import (
    check_satisficing_metrics,
    evaluate_m5_hierarchy,
    run_evaluation,
)
from m5_forecasting.features import (
    CausalLagRollingTransformer,
    InFoldTargetEncoder,
    PriceCalendarTransformer,
    build_feature_pipeline,
)
from m5_forecasting.train import (
    E01FeatureBuilder,
    ExperimentRecord,
    M5HierarchyMatrixEvaluator,
    SeasonalNaiveBaseline,
    _extract_fold_splits,
    _resolve_stage3_config,
    evaluate_m5_hierarchy_matrix,
    log_experiment,
    predict_seasonal_naive_matrix,
    run_training,
)


def test_seed_everything_produces_identical_sequences() -> None:
    """Kiểm tra `seed_everything(42)` cho cùng chuỗi ngẫu nhiên Python và NumPy để tái lập."""
    returned = seed_everything(42)
    assert returned == 42
    assert os.environ["PYTHONHASHSEED"] == "42"
    py_draw_1 = [random.random() for _ in range(5)]
    np_draw_1 = np.random.rand(5)

    seed_everything(42)
    py_draw_2 = [random.random() for _ in range(5)]
    np_draw_2 = np.random.rand(5)

    assert py_draw_1 == py_draw_2
    np.testing.assert_array_equal(np_draw_1, np_draw_2)


def test_resolve_raw_data_dir_priority_and_fallback(tmp_path: Path) -> None:
    """Kiểm tra thứ tự ưu tiên chọn thư mục dữ liệu thô (`data_raw` có dữ liệu hay `data/raw`)."""
    fallback = resolve_raw_data_dir(tmp_path)
    assert fallback == tmp_path / "data" / "raw"

    legacy = tmp_path / "data_raw"
    legacy.mkdir()
    assert resolve_raw_data_dir(tmp_path) == tmp_path / "data" / "raw"

    (legacy / ".gitkeep").write_text("", encoding="utf-8")
    assert resolve_raw_data_dir(tmp_path) == legacy

    paths = M5Paths.from_root(tmp_path)
    assert paths.raw_data_dir == legacy.resolve()
    assert paths.processed_data_dir == (tmp_path / "data" / "processed").resolve()


def test_load_config_loads_base_and_merges_overrides() -> None:
    """Kiểm tra `load_config` nạp `base.yaml` và hợp nhất đúng tệp ghi đè `cv`/`baseline`."""
    base_cfg = load_config()
    assert base_cfg["project"]["seed"] == 42
    assert base_cfg["project"]["horizon"] == 28
    assert base_cfg["project"]["num_hierarchy_levels"] == 12
    assert base_cfg["project"]["optimizing_metric"] == "WRMSSE"

    cv_cfg = load_config("configs/cv_temporal.yaml")
    assert cv_cfg["cv"]["n_splits"] == 5
    assert cv_cfg["cv"]["horizon"] == 28
    assert cv_cfg["project"]["seed"] == 42

    baseline_cfg = load_config("configs/baseline.yaml")
    assert baseline_cfg["baseline"]["tier1_seasonal_naive"]["seasonality"] == 7
    assert baseline_cfg["baseline"]["tier2_lightgbm_tweedie"]["objective"] == "tweedie"


def test_build_temporal_folds_deduplicates_sorts_and_enforces_embargo() -> None:
    """Kiểm tra chia `fold` mở rộng khử trùng, sắp xếp và giữ `embargo` để chống rò rỉ `L3.1`."""
    unsorted_duped = [10, 5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    folds = build_temporal_folds(
        day_indices=unsorted_duped,
        n_splits=3,
        horizon=4,
        embargo_days=2,
        mode="expanding",
    )

    assert list(folds.columns) == ["fold", "d_num", "split"]
    assert folds["fold"].nunique() == 3

    val_windows: list[list[int]] = []
    for fold_id in range(3):
        sub = folds[folds["fold"] == fold_id]
        train_d = sub[sub["split"] == "train"]["d_num"].to_numpy()
        val_d = sub[sub["split"] == "val"]["d_num"].to_numpy()

        assert len(train_d) >= 1
        assert len(val_d) == 4
        assert np.array_equal(val_d, np.arange(val_d[0], val_d[0] + 4))
        # Khoảng cách `embargo_days=2` đảm bảo `val` không sát ngày cuối `train` (chống `L3.1`).
        assert int(train_d.max()) + 2 < int(val_d.min())
        val_windows.append(val_d.tolist())

    all_val_days = [d for win in val_windows for d in win]
    assert len(all_val_days) == len(set(all_val_days))
    assert val_windows[0][-1] < val_windows[1][0]
    assert val_windows[1][-1] < val_windows[2][0]


def test_build_temporal_folds_rolling_mode_and_validation_errors() -> None:
    """Kiểm tra chế độ `rolling` giữ cố định độ dài cửa sổ và bắt lỗi tham số không hợp lệ."""
    days = list(range(1, 51))
    rolling = build_temporal_folds(
        day_indices=days,
        n_splits=2,
        horizon=7,
        embargo_days=1,
        mode="rolling",
        rolling_window_days=10,
    )
    for fold_id in range(2):
        train_d = rolling[(rolling["fold"] == fold_id) & (rolling["split"] == "train")]["d_num"]
        assert len(train_d) <= 10
        assert len(train_d) == 10

    with pytest.raises(ValueError, match="rolling_window_days"):
        build_temporal_folds(days, n_splits=2, horizon=7, mode="rolling", rolling_window_days=None)

    with pytest.raises(ValueError, match="rolling_window_days"):
        build_temporal_folds(days, n_splits=2, horizon=7, mode="rolling", rolling_window_days=0)

    # Biên: `len(unique_days) == n_splits * horizon + embargo_days` phải báo lỗi (cần `>` chặt).
    with pytest.raises(ValueError, match="Insufficient unique days"):
        build_temporal_folds(list(range(1, 15)), n_splits=2, horizon=7, embargo_days=0)

    with pytest.raises(ValueError, match="Insufficient unique days"):
        build_temporal_folds(list(range(1, 17)), n_splits=2, horizon=7, embargo_days=2)

    with pytest.raises(ValueError, match="n_splits"):
        build_temporal_folds(days, n_splits=0, horizon=7)

    with pytest.raises(ValueError, match="horizon"):
        build_temporal_folds(days, n_splits=2, horizon=0)

    with pytest.raises(ValueError, match="embargo_days"):
        build_temporal_folds(days, n_splits=2, horizon=7, embargo_days=-1)


@pytest.mark.parametrize("bad_days", [[0, 1, 2, 3, 4, 5], [-2, 1, 2, 3, 4, 5]])
def test_build_temporal_folds_rejects_non_positive_days(bad_days: list[int]) -> None:
    """Kiểm tra `build_temporal_folds` từ chối chỉ số ngày `<= 0` để giữ thứ tự `d_num >= 1`."""
    with pytest.raises(ValueError, match=">= 1"):
        build_temporal_folds(bad_days, n_splits=1, horizon=2)


def test_causal_lag_rolling_transformer_rejects_leaky_lags_and_prevents_future_leakage() -> None:
    """Kiểm tra `CausalLagRollingTransformer` cấm `lag < 28` và miễn nhiễm tương lai (`L3.1`)."""
    df = pd.DataFrame(
        {
            "id": ["S1"] * 40,
            "d_num": list(range(1, 41)),
            "sales": np.arange(1, 41, dtype=float),
        }
    )

    leaky = CausalLagRollingTransformer(lags=(7, 28), min_lag=28)
    with pytest.raises(ValueError, match="Causal violation"):
        leaky.fit(df)

    transformer = CausalLagRollingTransformer(
        lags=(28, 35),
        rolling_windows=(7,),
        min_lag=28,
    )
    # Xáo trộn dòng trước khi `fit`/`transform` nhằm đảm bảo bộ biến đổi tự sắp xếp nội bộ
    # theo thời gian và giữ nguyên chỉ số dòng gốc (chống xáo trộn rò rỉ `L3.2`).
    shuffled = df.sample(frac=1.0, random_state=42)
    out_1 = transformer.fit_transform(shuffled)
    out_2 = transformer.transform(shuffled)
    pd.testing.assert_frame_equal(out_1, out_2)
    assert out_1.index.equals(shuffled.index)

    # Thay đổi `sales` trong khoảng `[13..40]` không được làm đổi đặc trưng của ngày `d_num=40`,
    # vì với `min_lag=28` mô hình chỉ được nhìn lịch sử `d_num <= 12` (chống rò rỉ `L3.1`).
    mutated = shuffled.copy()
    mutated.loc[mutated["d_num"] >= 13, "sales"] = 99999.0
    out_mutated = transformer.transform(mutated)

    row_40_orig = out_1.loc[out_1["d_num"] == 40, ["lag_28", "lag_35", "roll_mean_7", "roll_std_7"]]
    row_40_mut = out_mutated.loc[
        out_mutated["d_num"] == 40, ["lag_28", "lag_35", "roll_mean_7", "roll_std_7"]
    ]
    pd.testing.assert_frame_equal(row_40_orig, row_40_mut)
    assert float(row_40_orig["lag_28"].iloc[0]) == pytest.approx(12.0)
    assert float(row_40_orig["lag_35"].iloc[0]) == pytest.approx(5.0)


def test_in_fold_target_encoder_loo_and_unseen_serving_behavior() -> None:
    """Kiểm tra mã hóa mục tiêu `LOO` nội `fold` (chống `L1.2`) và nhóm lạ khi suy luận."""
    train_df = pd.DataFrame(
        {
            "item_id": ["A", "A", "A", "B"],
            "store_id": ["S1", "S1", "S1", "S1"],
            "sales": [10.0, 20.0, 30.0, 100.0],
        }
    )

    enc = InFoldTargetEncoder(
        group_cols=("item_id", "store_id"),
        target_col="sales",
        smoothing=2.0,
        output_col="te_sales",
    )
    train_encoded = enc.fit_transform(train_df)
    global_mean = 40.0  # (10 + 20 + 30 + 100) / 4
    assert enc.global_mean_ == pytest.approx(global_mean)

    # Dòng 0 (A, S1, `sales=10`): tổng LOO = 20+30 = 50, `count-1` = 2 -> (50 + 2*40)/(2+2) = 32.5.
    assert train_encoded.loc[0, "te_sales"] == pytest.approx(32.5)
    # Dòng 2 (A, S1, `sales=30`): tổng LOO = 10+20 = 30, `count-1` = 2 -> (30 + 2*40)/(2+2) = 27.5.
    assert train_encoded.loc[2, "te_sales"] == pytest.approx(27.5)
    # Dòng 3 (B, S1, `count=1`): lùi về `global_mean_=40.0` để tránh tự rò rỉ nhãn `100.0`.
    assert train_encoded.loc[3, "te_sales"] == pytest.approx(global_mean)

    # Nhánh suy luận không có cột mục tiêu `target_col` và chứa nhóm chưa từng thấy (`UNSEEN`).
    serve_df = pd.DataFrame(
        {
            "item_id": ["A", "UNSEEN"],
            "store_id": ["S1", "S9"],
        }
    )
    serve_encoded = enc.transform(serve_df)
    # Khi suy luận dùng thống kê đầy đủ của `train fold` A: (60 + 2*40)/(3+2) = 28.0.
    assert serve_encoded.loc[0, "te_sales"] == pytest.approx(28.0)
    assert serve_encoded.loc[1, "te_sales"] == pytest.approx(global_mean)

    # Kiểm tra `fit` với mảng `y` truyền riêng khi `target_col` không nằm trong `X`.
    enc_y = InFoldTargetEncoder(group_cols=("item_id",), target_col="sales", smoothing=2.0)
    enc_y.fit(train_df[["item_id"]], y=train_df["sales"])
    assert enc_y.global_mean_ == pytest.approx(global_mean)


def test_price_calendar_and_shared_feature_pipeline_consistency() -> None:
    """Kiểm tra đặc trưng giá/lịch và tính nhất quán của `Pipeline` chung khi đánh giá/phục vụ."""
    df = pd.DataFrame(
        {
            "id": ["I1_S1"] * 35,
            "item_id": ["I1"] * 35,
            "store_id": ["S1"] * 35,
            "d_num": list(range(1, 36)),
            "wday": [((d - 1) % 7) + 1 for d in range(1, 36)],
            "month": [1] * 35,
            "sell_price": [2.0] * 30 + [2.5] * 5,
            "sales": np.arange(1, 36, dtype=float),
        }
    )

    pc = PriceCalendarTransformer()
    pc_out = pc.fit_transform(df)
    for col in ("wday_sin", "wday_cos", "month_sin", "month_cos", "price_rel_to_hist"):
        assert col in pc_out.columns
    assert "price_momentum" in pc_out.columns
    assert float(pc_out.loc[30, "price_momentum"]) == pytest.approx(0.25)

    pipeline = build_feature_pipeline()
    train_slice = df.iloc[:34].copy()
    pipeline.fit(train_slice)

    # Đánh giá cùng một cửa sổ lịch sử qua nhánh validation và nhánh serving phải khớp từng bit
    # nhằm ngăn chặn `training-serving skew`.
    val_out = pipeline.transform(df)
    serve_out = pipeline.transform(df.copy())
    pd.testing.assert_frame_equal(val_out, serve_out)


def test_stage5_evaluation_gate_remains_locked() -> None:
    """Kiểm tra nút `evaluate` (GĐ 5 của TV3) vẫn khóa an toàn bằng `NotImplementedError`."""
    with pytest.raises(NotImplementedError):
        run_evaluation()
    with pytest.raises(NotImplementedError):
        cli_main.run_pipeline(stage="evaluate")


def test_dag_entrypoint_enforces_order_and_stage_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra CLI thực thi đúng thứ tự DAG `data -> train -> evaluate` và chặn `stage` lạ."""
    assert cli_main.DAG_STAGES == ("data", "train", "evaluate")
    with pytest.raises(NotImplementedError):
        cli_main.run_pipeline(stage="evaluate")
    with pytest.raises(ValueError, match="Unknown stage"):
        cli_main.run_pipeline(stage="invalid")  # type: ignore[arg-type]

    called: list[str] = []
    monkeypatch.setattr(cli_main, "prepare_dataset", lambda paths, config: called.append("data"))
    monkeypatch.setattr(cli_main, "run_training", lambda config, paths: called.append("train"))
    monkeypatch.setattr(
        cli_main, "run_evaluation", lambda config, paths: called.append("evaluate")
    )

    executed = cli_main.run_pipeline(stage="all")
    assert executed == ["data", "train", "evaluate"]
    assert called == ["data", "train", "evaluate"]

    called.clear()
    exit_code = cli_main.main(["--stage", "train"])
    assert exit_code == 0
    assert called == ["train"]


def test_ram_profile_config_colab_vs_local() -> None:
    """Kiểm tra tách ngưỡng Peak RAM giữa Colab (`12288 MB`) và local (`configs/local.yaml`)."""
    colab_cfg = load_config()
    local_cfg = load_config("configs/local.yaml")

    assert colab_cfg["satisficing_thresholds"]["max_ram_mb"] == pytest.approx(12288.0)
    assert local_cfg["satisficing_thresholds"]["max_ram_mb"] == pytest.approx(24576.0)
    assert local_cfg["runtime"]["profile"] == "local"
    assert local_cfg["project"]["seed"] == 42

    # Một lần chạy 16 GB RAM: bị chặn ở chuẩn Colab nhưng hợp lệ trên máy cục bộ 32 GB RAM.
    sample_metrics = {"train_time_sec": 600.0, "peak_ram_mb": 16384.0, "min_pred": 0.0}
    sat_colab = check_satisficing_metrics(sample_metrics, colab_cfg["satisficing_thresholds"])
    sat_local = check_satisficing_metrics(sample_metrics, local_cfg["satisficing_thresholds"])
    assert sat_colab["ram_ok"] is False
    assert sat_local["ram_ok"] is True
    assert sat_local["all_passed"] is True


def test_vectorized_wrmsse_matrix_matches_evaluate_m5_hierarchy_exact() -> None:
    """Kiểm tra WRMSSE 12 cấp vector hóa 2D khớp `evaluate_m5_hierarchy()` (sai số `<= 1e-9`)."""
    catalog = [
        ("ITEM_1", "HOBBIES_1", "HOBBIES", "CA_1", "CA", 2.0, 3.0),
        ("ITEM_2", "FOODS_1", "FOODS", "CA_2", "CA", 4.0, 1.5),
        ("ITEM_3", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 1.0, 2.0),
        ("ITEM_4", "FOODS_2", "FOODS", "TX_1", "TX", 5.0, 4.0),
        ("ITEM_5", "HOUSEHOLD_1", "HOUSEHOLD", "WI_1", "WI", 0.0, 2.5),  # Chuỗi 0 hoàn toàn
    ]
    n_train, n_val = 12, 4
    meta_df = pd.DataFrame(
        [
            {
                "item_id": c[0],
                "dept_id": c[1],
                "cat_id": c[2],
                "store_id": c[3],
                "state_id": c[4],
            }
            for c in catalog
        ]
    )

    rng = np.random.default_rng(42)
    train_sales_2d = np.zeros((len(catalog), n_train), dtype=np.float64)
    train_prices_2d = np.zeros((len(catalog), n_train), dtype=np.float64)
    val_true_2d = np.zeros((len(catalog), n_val), dtype=np.float64)
    val_pred_2d = np.zeros((len(catalog), n_val), dtype=np.float64)

    train_rows: list[dict[str, object]] = []
    true_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    for i, (item_id, dept_id, cat_id, store_id, state_id, base_s, price) in enumerate(catalog):
        for t in range(n_train):
            y_val = 0.0 if base_s == 0.0 else float(base_s + ((t + i) % 4))
            p_val = float(price + 0.1 * (t // 4))
            train_sales_2d[i, t] = y_val
            train_prices_2d[i, t] = p_val
            train_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": t + 1,
                    "sales": y_val,
                    "sell_price": p_val,
                }
            )
        for h in range(n_val):
            y_t = 0.0 if base_s == 0.0 else float(base_s + 1.0 + (h % 2))
            y_p = 0.0 if base_s == 0.0 else float(max(0.0, y_t + rng.normal(0.0, 0.7)))
            val_true_2d[i, h] = y_t
            val_pred_2d[i, h] = y_p
            true_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": n_train + h + 1,
                    "sales": y_t,
                }
            )
            pred_rows.append(
                {
                    "item_id": item_id,
                    "dept_id": dept_id,
                    "cat_id": cat_id,
                    "store_id": store_id,
                    "state_id": state_id,
                    "d_num": n_train + h + 1,
                    "pred": y_p,
                }
            )

    ref = evaluate_m5_hierarchy(
        pd.DataFrame(train_rows),
        pd.DataFrame(true_rows),
        pd.DataFrame(pred_rows),
        weight_window_days=4,
    )
    vec = evaluate_m5_hierarchy_matrix(
        meta_df,
        train_sales_2d=train_sales_2d,
        train_prices_2d=train_prices_2d,
        val_true_2d=val_true_2d,
        val_pred_2d=val_pred_2d,
        weight_window_days=4,
    )

    assert vec["n_series"] == ref["n_series"]
    assert abs(vec["wrmsse"] - ref["wrmsse"]) <= 1e-9
    for lvl in range(1, 13):
        assert abs(vec["level_wrmsse"][lvl] - ref["level_wrmsse"][lvl]) <= 1e-9

    # Kiểm tra chia khối chunk nhỏ cho mẫu số RMSSE vẫn khớp chính xác <= 1e-12.
    evaluator = M5HierarchyMatrixEvaluator(meta_df)
    vec_chunked = evaluator.evaluate_fold(
        train_sales_2d,
        train_prices_2d,
        val_true_2d,
        val_pred_2d,
        weight_window_days=4,
        diff_chunk_size=3,
    )
    assert abs(vec_chunked["wrmsse"] - vec["wrmsse"]) <= 1e-12

    # Kiểm tra chống rò rỉ L2: sửa doanh số ngoài cửa sổ 4 ngày cuối không làm đổi trọng số.
    w_orig = evaluator.compute_weights(train_sales_2d, train_prices_2d, window_days=4)
    mut_sales = train_sales_2d.copy()
    mut_sales[:, :-4] = 9999.0
    w_mut = evaluator.compute_weights(mut_sales, train_prices_2d, window_days=4)
    np.testing.assert_allclose(w_orig, w_mut, atol=1e-12)

    # Kiểm tra giá NaN hợp lệ khi sales==0 (SKU chưa mở bán) và báo lỗi nếu sales > 0 với giá NaN.
    prices_with_nan = train_prices_2d.copy()
    prices_with_nan[4, :] = np.nan  # ITEM_5 có sales == 0 hoàn toàn -> hợp lệ
    vec_nan = evaluator.evaluate_fold(
        train_sales_2d, prices_with_nan, val_true_2d, val_pred_2d, weight_window_days=4
    )
    assert abs(vec_nan["wrmsse"] - ref["wrmsse"]) <= 1e-9

    bad_prices = train_prices_2d.copy()
    bad_prices[0, -1] = np.nan  # ITEM_1 có sales > 0 -> phải báo ValueError
    with pytest.raises(ValueError, match="NaN sell_price"):
        evaluator.compute_weights(train_sales_2d, bad_prices, window_days=4)

    # Kiểm tra chặn biên `NaN`/`inf` ở doanh số, ma trận 0 cột/1D và metadata rỗng/null.
    nan_sales = train_sales_2d.copy()
    nan_sales[0, -1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluator.compute_weights(nan_sales, train_prices_2d, window_days=4)

    inf_sales = train_sales_2d.copy()
    inf_sales[0, -1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        evaluator.compute_weights(inf_sales, train_prices_2d, window_days=4)

    with pytest.raises(ValueError, match="Expected shape"):
        evaluator.compute_weights(np.zeros((len(catalog), 0)), np.zeros((len(catalog), 0)))

    with pytest.raises(ValueError, match="2D arrays"):
        evaluator.compute_weights(np.zeros((len(catalog),)), np.zeros((len(catalog),)))

    null_meta = meta_df.copy()
    null_meta.loc[0, "item_id"] = None
    with pytest.raises(ValueError, match="null values"):
        M5HierarchyMatrixEvaluator(null_meta)


@pytest.mark.parametrize(("seasonality", "embargo"), [(7, 0), (28, 0), (7, 3)])
def test_predict_seasonal_naive_matrix_matches_estimator_exact(
    seasonality: int,
    embargo: int,
) -> None:
    """Kiểm tra `predict_seasonal_naive_matrix()` khớp tuyệt đối `SeasonalNaiveBaseline`."""
    rng = np.random.default_rng(42)
    n_series, n_train, horizon = 4, 35, 14
    train_days = list(range(1, n_train + 1))
    val_days = list(range(n_train + 1 + embargo, n_train + 1 + embargo + horizon))
    train_sales = rng.integers(0, 15, size=(n_series, n_train)).astype(np.float64)

    vec_preds = predict_seasonal_naive_matrix(
        train_sales_2d=train_sales,
        train_days=train_days,
        val_days=val_days,
        seasonality=seasonality,
    )

    train_rows = [
        {"id": f"S_{i}", "d_num": d, "sales": float(train_sales[i, t])}
        for i in range(n_series)
        for t, d in enumerate(train_days)
    ]
    val_rows = [{"id": f"S_{i}", "d_num": d} for i in range(n_series) for d in val_days]
    est = SeasonalNaiveBaseline(seasonality=seasonality).fit(pd.DataFrame(train_rows))
    ref_preds = est.predict(pd.DataFrame(val_rows)).reshape(n_series, horizon)

    np.testing.assert_allclose(vec_preds, ref_preds, atol=0.0, rtol=0.0)

    # Chặn `NaN` doanh số và ngày trùng trong `train_days`.
    bad_sales = train_sales.copy()
    bad_sales[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_seasonal_naive_matrix(bad_sales, train_days, val_days, seasonality=seasonality)

    dup_days = [1, 1] + list(range(3, n_train + 1))
    with pytest.raises(ValueError, match="duplicate"):
        predict_seasonal_naive_matrix(train_sales, dup_days, val_days, seasonality=seasonality)


def test_stage3_end_to_end_pipeline_and_sanity_checks_smoke(tmp_path: Path) -> None:
    """Kiểm thử smoke toàn chuỗi GĐ 3 (`data -> train`), `E00`, `E01` và cả 3 Sanity Checks."""
    raw_dir = tmp_path / "data_raw"
    raw_dir.mkdir()
    (raw_dir / ".gitkeep").write_text("", encoding="utf-8")

    n_days = 70
    d_nums = np.arange(1, n_days + 1, dtype=np.int64)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    event_1 = [None] * n_days
    event_type_1 = [None] * n_days
    for idx in range(5, n_days, 14):
        event_1[idx] = "SuperBowl"
        event_type_1[idx] = "Sporting"

    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + ((d_nums - 1) // 7),
            "weekday": dates.day_name(),
            "wday": ((d_nums - 1) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{int(d)}" for d in d_nums],
            "event_name_1": event_1,
            "event_type_1": event_type_1,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": (d_nums % 5 == 0).astype(np.int64),
            "snap_TX": (d_nums % 6 == 0).astype(np.int64),
            "snap_WI": (d_nums % 7 == 0).astype(np.int64),
        }
    )
    cal_df.to_csv(raw_dir / "calendar.csv", index=False)

    # Tạo 6 chuỗi với tín hiệu rõ theo item, wday, sự kiện và giá để E01 thắng Zero-Input.
    catalog = [
        ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", 12.0, 2.0),
        ("ITEM_2", "FOODS_2", "FOODS", "CA_1", "CA", 3.0, 5.0),
        ("ITEM_3", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 8.0, 3.5),
        ("ITEM_4", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 1.5, 7.0),
        ("ITEM_5", "HOUSEHOLD_1", "HOUSEHOLD", "WI_1", "WI", 10.0, 4.0),
        ("ITEM_6", "HOUSEHOLD_2", "HOUSEHOLD", "WI_1", "WI", 2.0, 6.0),
    ]
    wday_pattern = np.array([1.0, 1.2, 0.8, 0.7, 0.9, 1.5, 1.4])
    sales_records: list[dict[str, object]] = []
    price_records: list[dict[str, object]] = []
    unique_wks = sorted(cal_df["wm_yr_wk"].unique().tolist())

    for item_id, dept_id, cat_id, store_id, state_id, base_lvl, base_price in catalog:
        row: dict[str, object] = {
            "id": f"{item_id}_{store_id}_validation",
            "item_id": item_id,
            "dept_id": dept_id,
            "cat_id": cat_id,
            "store_id": store_id,
            "state_id": state_id,
        }
        for d_idx in range(n_days):
            wd = int(cal_df.loc[d_idx, "wday"]) - 1
            ev_boost = 2.0 if cal_df.loc[d_idx, "event_name_1"] is not None else 0.0
            row[f"d_{d_idx + 1}"] = round(base_lvl * wday_pattern[wd] + ev_boost)
        sales_records.append(row)

        for wk_i, wk in enumerate(unique_wks):
            price_records.append(
                {
                    "store_id": store_id,
                    "item_id": item_id,
                    "wm_yr_wk": int(wk),
                    "sell_price": float(base_price + 0.05 * (wk_i % 3)),
                }
            )

    pd.DataFrame(sales_records).to_csv(raw_dir / "sales_train_validation.csv", index=False)
    pd.DataFrame(price_records).to_csv(raw_dir / "sell_prices.csv", index=False)
    (raw_dir / "sales_train_evaluation.csv").write_bytes(b"\x00\xffSEALED_TEST_DO_NOT_OPEN")
    (raw_dir / "sample_submission.csv").write_bytes(b"\x00\xffSUBMISSION_SENTINEL")

    paths = M5Paths.from_root(tmp_path)
    cfg = {
        "project": {"seed": 42, "horizon": 7},
        "data": {"valid_end_day": n_days},
        "cv": {
            "n_splits": 3,
            "horizon": 7,
            "embargo_days": 0,
            "mode": "expanding",
            "weight_window_days": 7,
        },
        "runtime": {"profile": "local"},
        "satisficing_thresholds": {
            "max_train_time_sec": 2700.0,
            "max_ram_mb": 24576.0,
            "min_pred": 0.0,
        },
        "baseline": {
            "tier1_seasonal_naive": {"seasonality": 7, "fallback_seasonality": 14, "clip_min": 0.0},
            "tier2_lightgbm_tweedie": {
                "model_name": "lightgbm_tweedie",
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
                "learning_rate": 0.1,
                "num_leaves": 15,
                "min_child_samples": 5,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "n_estimators": 60,
                "early_stopping_rounds": 15,
                "random_state": 42,
                "data_random_seed": 42,
                "feature_fraction_seed": 42,
                "bagging_seed": 42,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            },
        },
        "sanity_checks": {"overfit_rounds": 150},
    }

    prep = prepare_dataset(paths=paths, config=cfg)
    assert prep["n_folds"] == 3

    out_1 = run_training(config=cfg, paths=paths)
    assert np.isfinite(out_1["e00"]["val_wrmsse_mean"])
    assert np.isfinite(out_1["e01"]["val_wrmsse_mean"])
    assert out_1["e00"]["min_pred"] >= 0.0
    assert out_1["e01"]["min_pred"] >= 0.0
    assert out_1["satisficing_e01"]["all_passed"] is True

    # Cả 3 Sanity Checks phải PASS và lưu báo cáo JSON đầy đủ.
    sanity = out_1["sanity_checks"]
    assert sanity["all_passed"] is True
    assert sanity["checks"]["check_1_initial_loss_and_metric"]["passed"] is True
    assert sanity["checks"]["check_2_zero_input_baseline"]["passed"] is True
    assert sanity["checks"]["check_3_single_subset_overfit"]["passed"] is True
    assert (paths.reports_dir / "stage3_sanity_checks.json").is_file()

    # Kiểm tra tệp log thí nghiệm `experiments.csv` có đủ E00 và E01.
    exp_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    assert exp_df["exp_id"].tolist() == ["E00", "E01"]
    assert exp_df.loc[0, "decision"] == "baseline"

    # Kiểm tra OOF đã lưu và tái lập bit-for-bit khi chạy lại với cùng seed=42.
    oof_1 = np.load(paths.models_dir / "oof_e01_lightgbm_tweedie.npy")
    assert oof_1.shape == (3, 6, 7)

    out_2 = run_training(config=cfg, paths=paths)
    oof_2 = np.load(paths.models_dir / "oof_e01_lightgbm_tweedie.npy")
    np.testing.assert_array_equal(oof_1, oof_2)
    assert out_1["e01"]["val_wrmsse_mean"] == out_2["e01"]["val_wrmsse_mean"]

    # Chạy lại `--stage train` phải lũy đẳng trên `experiments.csv` (không sinh trùng E00/E01).
    exp_df_2 = pd.read_csv(paths.reports_dir / "experiments.csv")
    assert exp_df_2["exp_id"].tolist() == ["E00", "E01"]


def test_stage3_defensive_guards_config_fallback_and_idempotent_experiment_log(
    tmp_path: Path,
) -> None:
    """Kiểm tra `log_experiment(replace_existing)`, fallback config và phòng thủ `E01`."""
    # 1. `log_experiment`: giữ tương thích chế độ append mặc định và thay thế tại chỗ khi bật cờ.
    csv_path = tmp_path / "reports" / "experiments.csv"
    rec_e00 = ExperimentRecord("E00", "h0", "naive", 1.1, 0.1, 1.0, 100.0, "baseline")
    rec_e01_a = ExperimentRecord("E01", "h1a", "lgbm", 0.90, 0.05, 10.0, 200.0, "keep")
    rec_e02 = ExperimentRecord("E02", "h2", "lgbm", 0.80, 0.04, 12.0, 220.0, "keep")
    rec_e01_b = ExperimentRecord("E01", "h1b", "lgbm", 0.85, 0.04, 11.0, 210.0, "keep")

    log_experiment(rec_e00, csv_path)
    log_experiment(rec_e01_a, csv_path)
    log_experiment(rec_e02, csv_path)
    log_experiment(rec_e01_b, csv_path, replace_existing=True)
    df_replaced = pd.read_csv(csv_path)
    assert df_replaced["exp_id"].tolist() == ["E00", "E01", "E02"]
    assert float(df_replaced.loc[1, "val_wrmsse_mean"]) == pytest.approx(0.85)

    # Biên: tệp CSV rỗng 0 byte có sẵn vẫn phải được ghi đầy đủ dòng tiêu đề.
    empty_csv = tmp_path / "reports" / "empty_experiments.csv"
    empty_csv.parent.mkdir(parents=True, exist_ok=True)
    empty_csv.write_text("", encoding="utf-8")
    log_experiment(rec_e00, empty_csv, replace_existing=True)
    df_from_empty = pd.read_csv(empty_csv)
    assert list(df_from_empty.columns)[:3] == ["exp_id", "hypothesis", "model_name"]
    assert df_from_empty["exp_id"].tolist() == ["E00"]

    # 2. `_resolve_stage3_config` khi `tmp_path` thiếu `configs/` vẫn nạp đủ `cv` & `baseline`.
    resolved = _resolve_stage3_config(None, M5Paths.from_root(tmp_path))
    assert "cv" in resolved and "baseline" in resolved
    assert resolved["baseline"]["tier2_lightgbm_tweedie"]["objective"] == "tweedie"

    # 3. `_extract_fold_splits` báo `ValueError` rõ ràng khi `folds.csv` tham chiếu ngày thiếu.
    bad_folds = pd.DataFrame(
        {"fold": [0, 0, 0], "d_num": [1, 2, 99], "split": ["train", "train", "val"]}
    )
    with pytest.raises(ValueError, match="missing from sales table"):
        _extract_fold_splits(bad_folds, {1: 0, 2: 1})

    # 4. `E01FeatureBuilder`: chống rò rỉ `L1.2` sự kiện lạ ở Val và bắt lỗi shape/null/ngày thiếu.
    sales_df = pd.DataFrame(
        {
            "item_id": ["I1", "I2"],
            "dept_id": ["D1", "D2"],
            "cat_id": ["C1", "C2"],
            "store_id": ["CA_1", "TX_1"],
            "state_id": ["CA", "TX"],
        }
    )
    cal_df = pd.DataFrame(
        {
            "date": ["2015-01-01", "2015-01-02", "2015-01-03"],
            "wm_yr_wk": [11501, 11501, 11501],
            "d": ["d_1", "d_2", "d_3"],
            "wday": [1, 2, 3],
            "month": [1, 1, 1],
            "year": [2015, 2015, 2015],
            "event_name_1": [np.nan, "TrainEvent", "ValOnlyEvent"],
            "event_type_1": [np.nan, "Sporting", "Cultural"],
            "event_name_2": [np.nan, np.nan, np.nan],
            "event_type_2": [np.nan, np.nan, np.nan],
            "snap_CA": [0, 1, 0],
            "snap_TX": [1, 0, 1],
            "snap_WI": [0, 0, 1],
        }
    )
    price_mat = np.full((2, 3), 2.5, dtype=np.float32)
    fb = E01FeatureBuilder(sales_df, cal_df, price_mat, ["d_1", "d_2", "d_3"])
    fb.fit_fold_vocab(np.array([0, 1]))
    assert "ValOnlyEvent" not in fb.event_vocabs_["event_name_1"]
    X_val = fb.build_matrix(np.array([2]))
    assert np.all(X_val[:, 9] == 0.0)

    with pytest.raises(ValueError, match="price_mat shape"):
        E01FeatureBuilder(
            sales_df,
            cal_df,
            np.zeros((2, 2), dtype=np.float32),
            ["d_1", "d_2", "d_3"],
        )
    with pytest.raises(ValueError, match="missing from calendar_df"):
        E01FeatureBuilder(sales_df, cal_df, np.zeros((2, 2), dtype=np.float32), ["d_1", "d_99"])
    bad_sales_df = sales_df.copy()
    bad_sales_df.loc[0, "item_id"] = None
    with pytest.raises(ValueError, match="null values"):
        E01FeatureBuilder(bad_sales_df, cal_df, price_mat, ["d_1", "d_2", "d_3"])


def test_stage3_config_merge_preserves_prior_extra_yaml_overrides(tmp_path: Path) -> None:
    """Đảm bảo gộp nhiều YAML phụ không nạp lại `base.yaml` làm mất khóa đã ghi đè trước đó."""
    # 1. `_resolve_stage3_config`: khóa `base.yaml` bị `cv_temporal.yaml` ghi đè phải được giữ
    # nguyên sau khi gộp tiếp `baseline.yaml` (cả chế độ cục bộ lẫn chế độ fallback repo).
    proj_root = tmp_path / "local_configs"
    cfg_dir = proj_root / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "base.yaml").write_text(
        "project:\n  seed: 42\n  horizon: 28\n"
        "data:\n  valid_end_day: 1913\n"
        "satisficing_thresholds:\n  max_ram_mb: 12288.0\n",
        encoding="utf-8",
    )
    (cfg_dir / "cv_temporal.yaml").write_text(
        "project:\n  horizon: 14\n"
        "data:\n  valid_end_day: 1500\n"
        "cv:\n  n_splits: 3\n  horizon: 14\n",
        encoding="utf-8",
    )
    (cfg_dir / "baseline.yaml").write_text(
        "satisficing_thresholds:\n  max_ram_mb: 24576.0\n"
        "baseline:\n  tier1_seasonal_naive:\n    seasonality: 7\n",
        encoding="utf-8",
    )

    merged = _resolve_stage3_config(None, M5Paths.from_root(proj_root))
    assert merged["data"]["valid_end_day"] == 1500
    assert merged["project"]["horizon"] == 14
    assert merged["project"]["seed"] == 42
    assert merged["cv"]["n_splits"] == 3
    assert merged["baseline"]["tier1_seasonal_naive"]["seasonality"] == 7
    assert merged["satisficing_thresholds"]["max_ram_mb"] == pytest.approx(24576.0)

    merged_override = _resolve_stage3_config(
        {"data": {"valid_end_day": 1200}}, M5Paths.from_root(proj_root)
    )
    assert merged_override["data"]["valid_end_day"] == 1200
    assert merged_override["project"]["horizon"] == 14

    # Biên: `baseline.yaml` chỉ chứa chú thích (rỗng) không được làm hỏng hoặc ghi đè khóa trước.
    (cfg_dir / "baseline.yaml").write_text("# empty override\n", encoding="utf-8")
    merged_empty = _resolve_stage3_config(None, M5Paths.from_root(proj_root))
    assert merged_empty["data"]["valid_end_day"] == 1500
    assert merged_empty["project"]["horizon"] == 14

    # Chế độ fallback: thiếu `base.yaml` và `baseline.yaml` cục bộ, nhưng `cv_temporal.yaml`
    # cục bộ ghi đè `data.valid_end_day` phải được bảo toàn khi fallback sang `baseline.yaml` repo.
    fb_root = tmp_path / "fallback_configs"
    fb_cfg_dir = fb_root / "configs"
    fb_cfg_dir.mkdir(parents=True)
    (fb_cfg_dir / "cv_temporal.yaml").write_text(
        "data:\n  valid_end_day: 1400\ncv:\n  n_splits: 4\n",
        encoding="utf-8",
    )
    merged_fb = _resolve_stage3_config(None, M5Paths.from_root(fb_root))
    assert merged_fb["data"]["valid_end_day"] == 1400
    assert merged_fb["cv"]["n_splits"] == 4
    assert merged_fb["baseline"]["tier2_lightgbm_tweedie"]["objective"] == "tweedie"

    # 2. `prepare_dataset`: `cv_temporal.yaml` ghi đè khóa `data.valid_end_day` từ `base.yaml`.
    prep_root = tmp_path / "prep_override"
    prep_cfg = prep_root / "configs"
    prep_raw = prep_root / "data_raw"
    prep_cfg.mkdir(parents=True)
    prep_raw.mkdir(parents=True)
    (prep_raw / ".gitkeep").write_text("", encoding="utf-8")
    (prep_cfg / "base.yaml").write_text(
        "project:\n  seed: 42\ndata:\n  valid_end_day: 1913\n",
        encoding="utf-8",
    )
    (prep_cfg / "cv_temporal.yaml").write_text(
        "data:\n  valid_end_day: 10\ncv:\n  n_splits: 2\n  horizon: 2\n  embargo_days: 0\n",
        encoding="utf-8",
    )

    days = np.arange(1, 11, dtype=np.int64)
    dates = pd.date_range("2015-01-01", periods=10, freq="D")
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + ((days - 1) // 7),
            "wday": ((days - 1) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{int(d)}" for d in days],
            "snap_CA": np.zeros(10, dtype=np.int64),
            "snap_TX": np.zeros(10, dtype=np.int64),
            "snap_WI": np.zeros(10, dtype=np.int64),
        }
    ).to_csv(prep_raw / "calendar.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["ITEM_1"],
            "wm_yr_wk": [11501],
            "sell_price": [2.5],
        }
    ).to_csv(prep_raw / "sell_prices.csv", index=False)
    sales_row = {
        "id": "ITEM_1_CA_1_validation",
        "item_id": "ITEM_1",
        "dept_id": "FOODS_1",
        "cat_id": "FOODS",
        "store_id": "CA_1",
        "state_id": "CA",
        **{f"d_{int(d)}": int(d % 3) for d in days},
    }
    pd.DataFrame([sales_row]).to_csv(prep_raw / "sales_train_validation.csv", index=False)
    (prep_raw / "sales_train_evaluation.csv").write_bytes(b"\x00\xffSEALED")
    (prep_raw / "sample_submission.csv").write_bytes(b"\x00\xffSENTINEL")

    prep_res = prepare_dataset(paths=M5Paths.from_root(prep_root))
    assert prep_res["valid_end_day"] == 10
    assert prep_res["n_folds"] == 2

    # 3. `run_pipeline()` qua CLI: giữ trọn thứ tự ưu tiên `base -> cv_temporal -> baseline ->
    # `--config`, cô lập `project_root` (không ghi đè ngược bằng `base.yaml` gốc), ưu tiên
    # đường dẫn tương đối trong `project_root` và áp dụng đúng `project.seed`.
    (prep_cfg / "base.yaml").write_text(
        "project:\n  seed: 99\n  horizon: 28\n"
        "data:\n  valid_end_day: 1913\n"
        "satisficing_thresholds:\n  max_ram_mb: 12288.0\n",
        encoding="utf-8",
    )
    (prep_cfg / "baseline.yaml").write_text(
        "project:\n  horizon: 14\n"
        "baseline:\n  tier2_lightgbm_tweedie:\n    n_estimators: 77\n",
        encoding="utf-8",
    )
    # Cố tình đặt trùng tên `configs/local.yaml` với repo gốc để chứng minh ưu tiên `project_root`.
    (prep_cfg / "local.yaml").write_text(
        "runtime:\n  profile: local_isolated\n"
        "satisficing_thresholds:\n  max_ram_mb: 20000.0\n",
        encoding="utf-8",
    )
    try:
        executed_data = cli_main.run_pipeline(stage="data", project_root=prep_root)
        assert executed_data == ["data"]
        assert os.environ["PYTHONHASHSEED"] == "99"

        captured_train_cfg: dict[str, object] = {}

        def _fake_train(config: dict[str, object] | None, paths: M5Paths) -> None:
            captured_train_cfg["raw_override"] = config
            captured_train_cfg["resolved"] = _resolve_stage3_config(config, paths)

        orig_run_training = cli_main.run_training
        cli_main.run_training = _fake_train  # type: ignore[assignment]
        try:
            executed_train = cli_main.run_pipeline(
                stage="train",
                config_path="configs/local.yaml",
                project_root=prep_root,
            )
        finally:
            cli_main.run_training = orig_run_training  # type: ignore[assignment]

        assert executed_train == ["train"]
        resolved_cli = captured_train_cfg["resolved"]
        assert isinstance(resolved_cli, dict)
        # Khóa `base.yaml` đã bị `cv_temporal.yaml` / `baseline.yaml` ghi đè phải còn nguyên.
        assert resolved_cli["data"]["valid_end_day"] == 10
        assert resolved_cli["project"]["horizon"] == 14
        assert resolved_cli["project"]["seed"] == 99
        assert resolved_cli["baseline"]["tier2_lightgbm_tweedie"]["n_estimators"] == 77
        # Ghi đè từ `prep_root/configs/local.yaml` thắng trên cùng (không dùng file repo gốc).
        assert resolved_cli["runtime"]["profile"] == "local_isolated"
        assert resolved_cli["satisficing_thresholds"]["max_ram_mb"] == pytest.approx(20000.0)
    finally:
        seed_everything(42)

    # 4. YAML không phải mapping (vd: list) ở tệp phụ hoặc `--config` phải báo `ValueError`.
    bad_root = tmp_path / "bad_yaml"
    bad_cfg = bad_root / "configs"
    bad_cfg.mkdir(parents=True)
    (bad_cfg / "base.yaml").write_text("project:\n  seed: 42\n", encoding="utf-8")
    (bad_cfg / "baseline.yaml").write_text("- invalid\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML mapping"):
        _resolve_stage3_config(None, M5Paths.from_root(bad_root))

    bad_override = bad_cfg / "bad_override.yaml"
    bad_override.write_text("- not_a_dict\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML mapping"):
        cli_main.run_pipeline(stage="data", config_path=bad_override, project_root=prep_root)


def test_reproducibility_config_and_metadata() -> None:
    """Kiểm tra cấu hình tái lập (`seed=42`, `mergesort`, `force_col_wise`) và metadata gói."""
    repro_cfg = load_config()["reproducibility"]
    assert repro_cfg["seed"] == 42
    assert repro_cfg["deterministic"] is True
    assert repro_cfg["force_col_wise"] is True
    assert repro_cfg["sort_kind"] == "mergesort"

    meta = get_reproducibility_metadata(42)
    assert meta["seed"] == 42
    assert meta["python_version"]
    assert meta["platform"]
    for pkg in ("numpy", "pandas", "lightgbm"):
        assert meta["packages"][pkg] != "not-installed"


def test_lightgbm_baseline_config_bit_for_bit_deterministic() -> None:
    """Kiểm tra cấu hình `LightGBM Tweedie` cho dự báo trùng khớp từng bit qua 2 lần huấn luyện."""
    import lightgbm as lgb

    lgb_cfg = load_config("configs/baseline.yaml")["baseline"]["tier2_lightgbm_tweedie"]
    assert lgb_cfg["deterministic"] is True
    assert lgb_cfg["force_col_wise"] is True
    for seed_key in ("random_state", "data_random_seed", "feature_fraction_seed", "bagging_seed"):
        assert lgb_cfg[seed_key] == 42

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=["f1", "f2", "f3", "f4"])
    y = np.abs(rng.normal(loc=2.0, scale=1.0, size=80))

    # Ghim toàn bộ seed ngẫu nhiên và `force_col_wise=True` để triệt tiêu sai số cộng dồn đa luồng.
    params = {
        "objective": lgb_cfg["objective"],
        "tweedie_variance_power": lgb_cfg["tweedie_variance_power"],
        "random_state": lgb_cfg["random_state"],
        "data_random_seed": lgb_cfg["data_random_seed"],
        "feature_fraction_seed": lgb_cfg["feature_fraction_seed"],
        "bagging_seed": lgb_cfg["bagging_seed"],
        "deterministic": lgb_cfg["deterministic"],
        "force_col_wise": lgb_cfg["force_col_wise"],
        "n_jobs": lgb_cfg["n_jobs"],
        "n_estimators": 10,
        "num_leaves": 7,
        "min_child_samples": 5,
        "verbose": -1,
    }
    model_1 = lgb.LGBMRegressor(**params).fit(X, y)
    model_2 = lgb.LGBMRegressor(**params).fit(X, y)
    np.testing.assert_array_equal(model_1.predict(X), model_2.predict(X))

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
    StructuralZeroTransformer,
    build_feature_pipeline,
)
from m5_forecasting.train import (
    E03_LAG_ROLLING_NAMES,
    E01FeatureBuilder,
    ExperimentRecord,
    M5HierarchyMatrixEvaluator,
    SeasonalNaiveBaseline,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _extract_fold_splits,
    _normalize_selected_experiments,
    _resolve_stage3_config,
    _try_load_cached_meta,
    apply_causal_release_zero_mask,
    compute_causal_lag_rolling_2d,
    compute_in_fold_loo_te,
    compute_price_calendar_snap_2d,
    compute_train_release_mask,
    evaluate_cold_start_bound,
    evaluate_m5_hierarchy_matrix,
    log_experiment,
    predict_seasonal_naive_matrix,
    run_e10_oof_blend_and_reconciliation,
    run_stage4_suite,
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


def test_stage5_evaluation_refuses_sealed_test_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nút `evaluate` phải từ chối `valid_end_day > 1913` trước khi chạy bước nào (`L1.1`)."""
    calls: list[object] = []
    monkeypatch.setattr("m5_forecasting.stage5.run_stage5", lambda *args: calls.append(args) or 0)
    with pytest.raises(ValueError, match="sealed Test window"):
        run_evaluation(config={"data": {"valid_end_day": 1941}})
    assert calls == []
    assert cli_main.run_pipeline(stage="evaluate") == ["evaluate"]
    assert len(calls) == 1


def test_dag_entrypoint_enforces_order_and_stage_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra CLI thực thi đúng thứ tự DAG `data -> train -> evaluate` và chặn `stage` lạ."""
    assert cli_main.DAG_STAGES == ("data", "train", "evaluate")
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


def test_stage4_structural_zero_mask_matches_transformer_and_no_val_leak() -> None:
    """Kiểm tra mặt nạ lọc số 0 cấu trúc khớp `StructuralZeroTransformer` và sạch `L1.2`."""
    # 2 SKU, 6 ngày (3 tuần): SKU 0 mở bán tuần 102, SKU 1 chỉ có giá ở Val (tuần 103).
    day_wks = np.array([101, 101, 102, 102, 103, 103], dtype=np.int32)
    price_mat = np.array(
        [
            [np.nan, np.nan, 2.5, 2.5, 2.5, 2.5],
            [np.nan, np.nan, np.nan, np.nan, 3.0, 3.0],
        ],
        dtype=np.float32,
    )
    tr_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    mask_1, first_wk_1 = compute_train_release_mask(price_mat, day_wks, tr_idx)

    assert int(first_wk_1[0]) == 102
    assert int(first_wk_1[1]) == -1
    np.testing.assert_array_equal(mask_1[0], [False, False, True, True])
    np.testing.assert_array_equal(mask_1[1], [False, False, False, False])

    # Chống rò rỉ L1.2: sửa giá trong Val không làm đổi mặt nạ Train.
    price_mut = price_mat.copy()
    price_mut[:, 4:] = 99.0
    mask_2, first_wk_2 = compute_train_release_mask(price_mut, day_wks, tr_idx)
    np.testing.assert_array_equal(mask_1, mask_2)
    np.testing.assert_array_equal(first_wk_1, first_wk_2)

    # Đối chiếu trực tiếp với `StructuralZeroTransformer` trên bảng dài của Train fold.
    rows = []
    for s_i, item in enumerate(("I1", "I2")):
        for t in tr_idx:
            rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": item,
                    "wm_yr_wk": int(day_wks[t]),
                    "sell_price": float(price_mat[s_i, t]),
                }
            )
    train_long = pd.DataFrame(rows)
    szt = StructuralZeroTransformer().fit(train_long)
    out_long = szt.transform(train_long)
    ref_mask = out_long["is_released"].to_numpy().reshape(2, len(tr_idx)).astype(bool)
    np.testing.assert_array_equal(mask_1, ref_mask)


def test_stage4_causal_lag_rolling_matches_transformer_and_blocks_future_leak() -> None:
    """Kiểm tra 13 đặc trưng trễ/trượt 2D khớp `CausalLagRollingTransformer`, chặn `L3.1`/`L3.2`."""
    rng = np.random.default_rng(42)
    n_series, n_days = 3, 95
    sales_mat = rng.integers(0, 10, size=(n_series, n_days)).astype(np.float32)
    sales_mat[1, :30] = 0.0  # Kiểm thử biên chuỗi 0 dài đầu kỳ cho days_since_last_sale/zero_rate.

    with pytest.raises(ValueError, match="Causal violation"):
        compute_causal_lag_rolling_2d(sales_mat, lags=(7, 28), min_lag=28)

    feats = compute_causal_lag_rolling_2d(sales_mat, lags=(28, 35, 42, 56), min_lag=28)
    assert set(E03_LAG_ROLLING_NAMES).issubset(feats.keys())

    # Đối chiếu exact các cột trùng tên với `CausalLagRollingTransformer`.
    long_df = pd.DataFrame(
        [
            {"id": f"S_{i}", "d_num": t + 1, "sales": float(sales_mat[i, t])}
            for i in range(n_series)
            for t in range(n_days)
        ]
    )
    ref_df = CausalLagRollingTransformer(
        lags=(28, 35, 42, 56),
        rolling_windows=(7, 28),
        min_lag=28,
    ).fit_transform(long_df)

    for col in (
        "lag_28",
        "lag_35",
        "lag_42",
        "lag_56",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_28",
        "roll_std_28",
    ):
        ref_2d = ref_df[col].to_numpy(dtype=np.float64).reshape(n_series, n_days)
        np.testing.assert_allclose(feats[col], ref_2d, atol=1e-5, rtol=1e-5, equal_nan=True)

    # Chống rò rỉ L3.1: thay đổi sales trong [t-27 .. n_days-1] không đổi đặc trưng tại ngày t.
    t_check = 80
    mut_sales = sales_mat.copy()
    mut_sales[:, t_check - 27 :] = 99999.0
    feats_mut = compute_causal_lag_rolling_2d(mut_sales, lags=(28, 35, 42, 56), min_lag=28)
    for name in E03_LAG_ROLLING_NAMES:
        np.testing.assert_array_equal(feats[name][:, t_check], feats_mut[name][:, t_check])

    # Chống rò rỉ L3.2: sửa chuỗi 0 không làm đổi bất kỳ đặc trưng nào của chuỗi 2.
    cross_sales = sales_mat.copy()
    cross_sales[0, :] = 777.0
    feats_cross = compute_causal_lag_rolling_2d(cross_sales, lags=(28, 35, 42, 56), min_lag=28)
    for name in E03_LAG_ROLLING_NAMES:
        np.testing.assert_array_equal(feats[name][2], feats_cross[name][2])


def test_stage4_loo_te_matches_in_fold_target_encoder_exact() -> None:
    """Kiểm tra `compute_in_fold_loo_te` khớp tuyệt đối `InFoldTargetEncoder` trên Train và Val."""
    train_df = pd.DataFrame(
        {
            "g": [0, 0, 0, 1, 2, 2],
            "sales": [10.0, 20.0, 30.0, 100.0, 0.0, 4.0],
        }
    )
    val_df = pd.DataFrame({"g": [0, 1, 2, 3, -1]})

    for smoothing in (0.0, 10.0):
        enc = InFoldTargetEncoder(group_cols=("g",), target_col="sales", smoothing=smoothing)
        tr_ref = enc.fit_transform(train_df)["te_sales"].to_numpy(dtype=np.float32)
        va_ref = enc.transform(val_df)["te_sales"].to_numpy(dtype=np.float32)

        te_tr, te_va = compute_in_fold_loo_te(
            train_groups=train_df["g"].to_numpy(),
            train_y=train_df["sales"].to_numpy(),
            val_groups=val_df["g"].to_numpy(),
            n_groups=4,
            smoothing=smoothing,
        )
        np.testing.assert_allclose(te_tr, tr_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(te_va, va_ref, atol=1e-5, rtol=1e-5)


def test_stage4_price_calendar_snap_matches_transformer_and_l2_clean() -> None:
    """Kiểm tra đặc trưng giá/lịch/SNAP khớp `PriceCalendarTransformer` và nhân quả tuyệt đối."""
    n_days = 20
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + (np.arange(n_days) // 7),
            "wday": (np.arange(n_days) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(n_days)],
            "event_name_1": ["SuperBowl" if i == 10 else None for i in range(n_days)],
            "snap_CA": (np.arange(n_days) % 2 == 0).astype(int),
            "snap_TX": (np.arange(n_days) % 3 == 0).astype(int),
            "snap_WI": (np.arange(n_days) % 5 == 0).astype(int),
        }
    )
    sales_df = pd.DataFrame(
        {
            "id": ["I1_CA_1", "I2_TX_1", "I3_WI_1"],
            "item_id": ["I1", "I2", "I3"],
            "dept_id": ["FOODS_1", "HOBBIES_1", "HOUSEHOLD_1"],
            "cat_id": ["FOODS", "HOBBIES", "HOUSEHOLD"],
            "store_id": ["CA_1", "TX_1", "WI_1"],
            "state_id": ["CA", "TX", "WI"],
        }
    )
    price_mat = np.array(
        [
            [2.0] * 10 + [1.5] * 10,
            [np.nan] * 4 + [4.0] * 10 + [5.0] * 6,
            [3.0] * 20,
        ],
        dtype=np.float32,
    )
    day_cols = [f"d_{i + 1}" for i in range(n_days)]
    ps_1 = compute_price_calendar_snap_2d(sales_df, cal_df, price_mat, day_cols)

    # Đối chiếu trực tiếp với `PriceCalendarTransformer` trên chuỗi 0.
    s0_df = pd.DataFrame(
        {
            "id": ["I1_CA_1"] * n_days,
            "store_id": ["CA_1"] * n_days,
            "item_id": ["I1"] * n_days,
            "d_num": np.arange(1, n_days + 1),
            "wday": cal_df["wday"].to_numpy(),
            "month": cal_df["month"].to_numpy(),
            "sell_price": price_mat[0].astype(float),
        }
    )
    pc_ref = PriceCalendarTransformer().fit_transform(s0_df)
    for c1d in ("wday_sin", "wday_cos", "month_sin", "month_cos"):
        np.testing.assert_allclose(ps_1["day_1d"][c1d], pc_ref[c1d].to_numpy(), atol=1e-5)
    np.testing.assert_allclose(
        ps_1["mat_2d"]["price_rel_to_hist"][0], pc_ref["price_rel_to_hist"].to_numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        ps_1["mat_2d"]["price_momentum"][0], pc_ref["price_momentum"].to_numpy(), atol=1e-5
    )
    # Kiểm tra promo proxy `price_rel_to_max`: giảm từ 2.0 xuống 1.5 -> -0.25.
    assert float(ps_1["mat_2d"]["price_rel_to_max"][0, 10]) == pytest.approx(-0.25, abs=1e-5)

    # Chống rò rỉ tương lai: sửa giá sau ngày t_chk=10 không đổi đặc trưng giá tại t_chk.
    price_mut = price_mat.copy()
    price_mut[:, 11:] = 999.0
    ps_2 = compute_price_calendar_snap_2d(sales_df, cal_df, price_mut, day_cols)
    for k in (
        "price_rel_to_hist",
        "price_momentum",
        "price_momentum_7d",
        "price_rel_to_max",
        "price_rel_to_dept",
    ):
        np.testing.assert_array_equal(ps_1["mat_2d"][k][:, 10], ps_2["mat_2d"][k][:, 10])

    # Kiểm tra `Stage4FeatureStore` dựng đúng nhóm đặc trưng với tương tác SNAP theo bang & ngành.
    store = Stage4FeatureStore(
        sales_df, cal_df, np.ones((3, n_days), dtype=np.float32), price_mat, day_cols, min_lag=7,
        lags=(7,),
    )
    spec_ps = Stage4FeatureSpec(use_price_snap_interactions=True)
    mats = store.build_fold_matrices(np.arange(15), np.arange(15, 20), spec_ps)
    fnames = mats["feature_names"]
    snap_act_col = fnames.index("snap_active")
    snap_foods_col = fnames.index("snap_x_foods")
    # Ngày t=15 (idx 0 của Val): snap_CA=0, snap_TX=1, snap_WI=1.
    assert mats["X_va"][0, snap_act_col] == pytest.approx(0.0)
    assert mats["X_va"][1, snap_act_col] == pytest.approx(1.0)
    assert mats["X_va"][2, snap_act_col] == pytest.approx(1.0)
    # Ngày t=16 (idx 1 của Val -> hàng 3..5): CA (FOODS) có snap_CA=1 => snap_x_foods=1.
    assert mats["X_va"][3, snap_foods_col] == pytest.approx(1.0)
    assert mats["X_va"][4, snap_foods_col] == pytest.approx(0.0)


def test_stage4_end_to_end_e02_to_e10_smoke_and_nested_lofo_blend(tmp_path: Path) -> None:
    """Kiểm thử smoke trọn vẹn vòng lặp 1-biến GĐ 4 (`E02..E10`), Optuna & Nested LOFO Blend."""
    raw_dir = tmp_path / "data_raw"
    raw_dir.mkdir()
    (raw_dir / ".gitkeep").write_text("", encoding="utf-8")

    n_days = 105
    d_nums = np.arange(1, n_days + 1, dtype=np.int64)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    ev1 = ["SuperBowl" if (i % 14 == 5) else None for i in range(n_days)]
    ev_t1 = ["Sporting" if (i % 14 == 5) else None for i in range(n_days)]
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + ((d_nums - 1) // 7),
            "weekday": dates.day_name(),
            "wday": ((d_nums - 1) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{int(d)}" for d in d_nums],
            "event_name_1": ev1,
            "event_type_1": ev_t1,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": (d_nums % 5 == 0).astype(np.int64),
            "snap_TX": (d_nums % 6 == 0).astype(np.int64),
            "snap_WI": (d_nums % 7 == 0).astype(np.int64),
        }
    )
    cal_df.to_csv(raw_dir / "calendar.csv", index=False)

    catalog = [
        ("ITEM_1", "FOODS_1", "FOODS", "CA_1", "CA", 12.0, 2.0, 0),
        ("ITEM_2", "FOODS_2", "FOODS", "CA_1", "CA", 4.0, 5.0, 3),  # Chưa mở bán 3 tuần đầu
        ("ITEM_3", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 7.0, 3.5, 0),
        ("ITEM_4", "HOBBIES_1", "HOBBIES", "TX_1", "TX", 2.0, 7.0, 2),
        ("ITEM_5", "HOUSEHOLD_1", "HOUSEHOLD", "WI_1", "WI", 9.0, 4.0, 0),
        ("ITEM_6", "HOUSEHOLD_2", "HOUSEHOLD", "WI_1", "WI", 3.0, 6.0, 0),
    ]
    wday_pat = np.array([1.3, 1.2, 0.8, 0.7, 0.9, 1.1, 1.0])
    unique_wks = sorted(cal_df["wm_yr_wk"].unique().tolist())
    sales_rows: list[dict[str, object]] = []
    price_rows: list[dict[str, object]] = []

    for item_id, dept_id, cat_id, store_id, state_id, base_lvl, base_p, start_wk_idx in catalog:
        row: dict[str, object] = {
            "id": f"{item_id}_{store_id}_validation",
            "item_id": item_id,
            "dept_id": dept_id,
            "cat_id": cat_id,
            "store_id": store_id,
            "state_id": state_id,
        }
        first_wk = unique_wks[start_wk_idx]
        for idx in range(n_days):
            wk = int(cal_df.loc[idx, "wm_yr_wk"])
            if wk < first_wk:
                row[f"d_{idx + 1}"] = 0
            else:
                wd = int(cal_df.loc[idx, "wday"]) - 1
                snap_v = int(cal_df.loc[idx, f"snap_{state_id}"])
                boost = 2.0 if (cat_id == "FOODS" and snap_v == 1) else 0.0
                ev_b = 1.5 if cal_df.loc[idx, "event_name_1"] is not None else 0.0
                row[f"d_{idx + 1}"] = round(base_lvl * wday_pat[wd] + boost + ev_b)
        sales_rows.append(row)

        for wk_i, wk in enumerate(unique_wks[start_wk_idx:]):
            price_rows.append(
                {
                    "store_id": store_id,
                    "item_id": item_id,
                    "wm_yr_wk": int(wk),
                    "sell_price": float(base_p * (0.9 if wk_i % 4 == 2 else 1.0)),
                }
            )

    pd.DataFrame(sales_rows).to_csv(raw_dir / "sales_train_validation.csv", index=False)
    pd.DataFrame(price_rows).to_csv(raw_dir / "sell_prices.csv", index=False)
    # Niêm phong tập evaluation bằng byte hỏng để chắc chắn Stage 4 tuyệt đối không mở tệp này.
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
        "satisficing_thresholds": {
            "max_train_time_sec": 2700.0,
            "max_ram_mb": 24576.0,
            "min_pred": 0.0,
        },
        "stage4": {
            "lgbm_ablation": {
                "n_estimators": 20,
                "early_stopping_rounds": 8,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "min_child_samples": 5,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "deterministic": True,
                "force_col_wise": True,
                "n_jobs": 1,
            },
            "features": {
                "lags": [28, 35, 42, 56],
                "min_lag": 28,
                "te_smoothing": 5.0,
            },
            "catboost": {
                "iterations": 20,
                "early_stopping_rounds": 8,
                "learning_rate": 0.1,
                "depth": 4,
                "border_count": 32,
                "prefer_gpu": False,
            },
            "xgboost": {
                "n_estimators": 20,
                "early_stopping_rounds": 8,
                "learning_rate": 0.1,
                "max_depth": 4,
                "min_child_weight": 5.0,
                "max_bin": 64,
                "chunk_rows": 200,
                "prefer_gpu": False,
            },
            "optuna": {
                "n_trials": 3,
                "search_folds": [1, 2],
                "search_n_estimators": 15,
                "search_early_stopping_rounds": 6,
                "final_n_estimators": 25,
                "final_early_stopping_rounds": 8,
                "space": {
                    "learning_rate": [0.05, 0.15],
                    "num_leaves": [7, 15],
                    "min_child_samples": [3, 10],
                    "colsample_bytree": [0.7, 1.0],
                    "subsample": [0.8, 1.0],
                    "subsample_freq": [0, 1],
                    "reg_alpha": [1e-3, 1.0],
                    "reg_lambda": [1e-3, 1.0],
                },
            },
            "ensemble": {
                "n_random_starts": 5,
                "max_opt_iter": 50,
                "check_reconciliation": True,
            },
        },
    }

    prep = prepare_dataset(paths=paths, config=cfg)
    assert prep["n_folds"] == 3

    summary = run_stage4_suite(config=cfg, paths=paths)
    expected_ids = ["E02", "E03", "E04", "E05", "E06a", "E06b", "E07", "E08", "E09", "E10"]
    assert list(summary["experiments"].keys()) == expected_ids

    exp_df = pd.read_csv(paths.reports_dir / "experiments.csv")
    assert exp_df["exp_id"].tolist() == expected_ids

    for eid in expected_ids:
        res = summary["experiments"][eid]
        assert np.isfinite(res["val_wrmsse_mean"])
        assert res["min_pred"] >= 0.0
        assert res["all_preds_finite"] is True
        oof = np.load(res["oof_path"])
        assert oof.shape == (3, 6, 7)

    # Kiểm tra CatBoost E07 thực sự huấn luyện > 1 cây (không dừng sớm lỗi log-space),
    # không để lại thư mục rác `catboost_info/` và XGBoost `.ubj` cắt đúng `best_iter` cây.
    import xgboost as xgb

    e07_meta = summary["experiments"]["E07"]
    assert all(it > 1 for it in e07_meta["fold_best_iterations"])
    assert not (Path.cwd() / "catboost_info").exists()

    e08_meta = summary["experiments"]["E08"]
    for mf_str, expected_trees in zip(e08_meta["model_files"], e08_meta["fold_best_iterations"]):
        bst_chk = xgb.Booster()
        bst_chk.load_model(mf_str)
        assert bst_chk.num_boosted_rounds() == int(expected_trees)

    # Kiểm tra Optuna study lưu đầy đủ, JSON trên đĩa dùng đường dẫn tương đối chuẩn POSIX,
    # và trọng số Nested LOFO tổng bằng 1.0.
    import json

    assert Path(summary["experiments"]["E09"]["optuna_study_path"]).is_file()
    e09_disk = json.loads(Path(summary["experiments"]["E09"]["meta_path"]).read_text("utf-8"))
    assert e09_disk["oof_path"] == "models/oof_e09_lightgbm_tuned.npy"
    assert e09_disk["optuna_study_path"] == "models/e09_optuna_study.json"
    assert all(p.startswith("models/") and "\\" not in p for p in e09_disk["model_files"])
    e10_meta = summary["experiments"]["E10"]
    w_sum = sum(e10_meta["consensus_weights"].values())
    assert w_sum == pytest.approx(1.0, abs=1e-6)
    for w_fold in e10_meta["lofo_weights_per_fold"]:
        assert sum(w_fold) == pytest.approx(1.0, abs=1e-6)
        assert all(w >= 0.0 for w in w_fold)

    # Gọi lại không có `force=True` phải tải cache sạch và giữ nguyên `experiments.csv`.
    summary_cached = run_stage4_suite(config=cfg, paths=paths)
    assert summary_cached["experiments"]["E10"]["val_wrmsse_mean"] == pytest.approx(
        e10_meta["val_wrmsse_mean"]
    )
    exp_df_2 = pd.read_csv(paths.reports_dir / "experiments.csv")
    assert exp_df_2["exp_id"].tolist() == expected_ids

    # Gọi lại `--experiments E07 --force` phải giữ đúng `current_spec` từ cache E02..E06b
    # thay vì quay về 17 đặc trưng mặc định.
    summary_partial_force = run_stage4_suite(
        config=cfg,
        paths=paths,
        experiments=["E07"],
        force=True,
    )
    assert summary_partial_force["experiments"]["E07"]["feature_names"] == e07_meta["feature_names"]
    assert summary_partial_force["final_feature_spec"] == summary["final_feature_spec"]


def test_stage4_fold_checkpoint_roundtrip_and_cleanup(tmp_path: Path) -> None:
    """Kiểm tra lưu/nạp checkpoint theo fold và tự dọn sau khi hoàn tất."""
    from m5_forecasting.train import (
        _cleanup_checkpoint_dir,
        _fold_checkpoint_dir,
        _load_fold_checkpoint,
        _save_fold_checkpoint,
    )

    paths = M5Paths.from_root(tmp_path)
    ckpt_dir = _fold_checkpoint_dir(paths, "E09", "lightgbm_tuned")
    assert _load_fold_checkpoint(ckpt_dir, 0, (4, 7)) is None

    pred = np.arange(28, dtype=np.float32).reshape(4, 7)
    meta = {
        "wrmsse": 0.6812,
        "level_wrmsse": {1: 0.41, 12: 1.02},
        "best_iter": 120,
        "fold_dt": 12.5,
        "n_train_rows": 1000,
        "peak_ram_mb": 512.0,
    }
    _save_fold_checkpoint(ckpt_dir, 0, meta, pred)

    # Sai kích thước hoặc không có fold khác đều trả về None an toàn.
    assert _load_fold_checkpoint(ckpt_dir, 0, (4, 8)) is None
    assert _load_fold_checkpoint(ckpt_dir, 1, (4, 7)) is None

    loaded = _load_fold_checkpoint(ckpt_dir, 0, (4, 7))
    assert loaded is not None
    loaded_meta, loaded_pred = loaded
    assert loaded_meta["wrmsse"] == pytest.approx(0.6812)
    np.testing.assert_array_equal(loaded_pred, pred)

    _cleanup_checkpoint_dir(ckpt_dir)
    assert not ckpt_dir.exists()


def test_stage4_custom_lags_rolling_unsorted_mask_and_loo_guard() -> None:
    """Kiểm tra `lags`/`rolling_windows` tùy chỉnh, mặt nạ bất biến thứ tự & chặn nhóm LOO âm."""
    n_days = 75
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + (np.arange(n_days) // 7),
            "wday": (np.arange(n_days) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(n_days)],
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": np.zeros(n_days, dtype=int),
            "snap_TX": np.zeros(n_days, dtype=int),
            "snap_WI": np.zeros(n_days, dtype=int),
        }
    )
    sales_df = pd.DataFrame(
        {
            "id": ["I1_CA_1", "I2_TX_1"],
            "item_id": ["I1", "I2"],
            "dept_id": ["FOODS_1", "HOBBIES_1"],
            "cat_id": ["FOODS", "HOBBIES"],
            "store_id": ["CA_1", "TX_1"],
            "state_id": ["CA", "TX"],
        }
    )
    day_cols = [f"d_{i + 1}" for i in range(n_days)]
    sales_mat = np.ones((2, n_days), dtype=np.float32)
    price_mat = np.full((2, n_days), 2.5, dtype=np.float32)
    price_mat[1, :14] = np.nan

    # 1. `lags`/`rolling_windows` tùy chỉnh không gây KeyError và khớp đúng tên đặc trưng.
    store = Stage4FeatureStore(
        sales_df,
        cal_df,
        sales_mat,
        price_mat,
        day_cols,
        lags=(28, 35),
        min_lag=28,
        rolling_windows=(7, 14),
    )
    spec = Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_price_snap_interactions=True,
    )
    mats = store.build_fold_matrices(np.arange(60), np.arange(60, 70), spec)
    assert "lag_28" in mats["feature_names"]
    assert "lag_35" in mats["feature_names"]
    assert "lag_42" not in mats["feature_names"]
    assert "roll_mean_14" in mats["feature_names"]
    assert "roll_mean_56" not in mats["feature_names"]
    assert mats["X_tr"].shape[1] == len(mats["feature_names"])
    # Cache nội bộ bỏ qua `price_momentum` thừa để tiết kiệm RAM.
    assert "price_momentum" not in store._ensure_price_snap_cache()["mat_2d"]

    # 2. `compute_train_release_mask` bất biến khi `train_col_indices` đảo ngược / chưa sắp xếp.
    wk_arr = cal_df["wm_yr_wk"].to_numpy(dtype=np.int32)
    tr_sorted = np.arange(35, dtype=np.int64)
    tr_rev = tr_sorted[::-1].copy()
    mask_s, first_s = compute_train_release_mask(price_mat, wk_arr, tr_sorted)
    mask_r, first_r = compute_train_release_mask(price_mat, wk_arr, tr_rev)
    np.testing.assert_array_equal(first_s, first_r)
    np.testing.assert_array_equal(mask_s[:, ::-1], mask_r)

    # 3. `compute_in_fold_loo_te` từ chối rõ ràng mã nhóm huấn luyện âm.
    with pytest.raises(ValueError, match="non-negative"):
        compute_in_fold_loo_te(
            train_groups=np.array([-1, 0, 1]),
            train_y=np.array([1.0, 2.0, 3.0]),
            val_groups=np.array([0]),
            n_groups=2,
        )


def test_stage4_e10_strict_nested_lofo_no_target_leak_and_cold_start_year_boundary(
    tmp_path: Path,
) -> None:
    """Chứng minh E10 Nested LOFO không rò rỉ nhãn giữ lại & Cold-Start chuẩn qua mốc đổi năm."""
    rng = np.random.default_rng(123)
    n_series, n_days = 4, 30
    sales_df = pd.DataFrame(
        {
            "id": [f"I{i}_CA_1" for i in range(n_series)],
            "item_id": [f"I{i}" for i in range(n_series)],
            "dept_id": ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOUSEHOLD_1"],
            "cat_id": ["FOODS", "FOODS", "HOBBIES", "HOUSEHOLD"],
            "store_id": ["CA_1"] * n_series,
            "state_id": ["CA"] * n_series,
        }
    )
    ev = M5HierarchyMatrixEvaluator(sales_df)
    sales_mat = rng.uniform(8.0, 15.0, size=(n_series, n_days)).astype(np.float32)
    price_mat = np.full((n_series, n_days), 2.0, dtype=np.float32)
    fold_splits = [
        {
            "fold": 0,
            "train_idx": np.arange(0, 15),
            "val_idx": np.arange(15, 20),
            "val_days": [f"d_{d}" for d in range(16, 21)],
        },
        {
            "fold": 1,
            "train_idx": np.arange(0, 20),
            "val_idx": np.arange(20, 25),
            "val_days": [f"d_{d}" for d in range(21, 26)],
        },
        {
            "fold": 2,
            "train_idx": np.arange(0, 25),
            "val_idx": np.arange(25, 30),
            "val_days": [f"d_{d}" for d in range(26, 31)],
        },
    ]
    noise = rng.normal(0.0, 1.5, size=(3, n_series, 5))
    c1 = np.stack(
        [sales_mat[:, sp["val_idx"]] * 0.90 + noise[i] for i, sp in enumerate(fold_splits)]
    ).clip(0.0).astype(np.float32)
    c2 = np.stack(
        [sales_mat[:, sp["val_idx"]] * 0.90 - noise[i] for i, sp in enumerate(fold_splits)]
    ).clip(0.0).astype(np.float32)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 5},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "ensemble": {
                "n_random_starts": 5,
                "max_opt_iter": 100,
                "check_reconciliation": True,
                "calibration_bounds": [0.85, 1.15],
            }
        },
    }

    r1 = run_e10_oof_blend_and_reconciliation(
        {"A": c1, "B": c2},
        sales_df,
        sales_mat,
        price_mat,
        ev,
        fold_splits,
        cfg,
        M5Paths.from_root(tmp_path / "run1"),
        1.0,
        log_to_csv=False,
    )
    oof1 = np.load(r1["oof_path"])
    assert r1["reconciliation_applied"] is True

    # Sửa DUY NHẤT nhãn Val của Fold 2 (không nằm trong Train của Fold 0/1):
    # Dự đoán OOF của Fold 2 (cả trọng số lẫn hệ số Reconciliation) phải bất biến 100% (0.0).
    sales_mut = sales_mat.copy()
    sales_mut[:, 25:30] = c1[2] * 1.10
    r2 = run_e10_oof_blend_and_reconciliation(
        {"A": c1, "B": c2},
        sales_df,
        sales_mut,
        price_mat,
        ev,
        fold_splits,
        cfg,
        M5Paths.from_root(tmp_path / "run2"),
        1.0,
        log_to_csv=False,
    )
    oof2 = np.load(r2["oof_path"])
    assert r2["reconciliation_applied"] is True
    assert float(np.max(np.abs(oof1[2] - oof2[2]))) == pytest.approx(0.0, abs=1e-7)

    # Kiểm tra `apply_causal_release_zero_mask` ép 0.0 cho ô chưa có giá hoặc dự báo âm.
    masked = apply_causal_release_zero_mask(
        np.array([[-1.0, 3.5], [2.0, 4.0]]),
        np.array([[2.0, np.nan], [0.0, 1.5]]),
    )
    np.testing.assert_array_equal(masked, np.array([[0.0, 0.0], [0.0, 4.0]]))

    # Kiểm tra `evaluate_cold_start_bound` qua ranh giới chuyển năm `11552 -> 11601` (1 tuần thực).
    # SKU 0 đã bán lâu (`11501`), SKU 1 mới mở bán tuần `11552` (cách `11601` đúng 1 tuần <= 8).
    wk_jump = np.array([11501] * 10 + [11552] * 5 + [11601] * 5, dtype=np.int32)
    p_jump = np.full((2, 20), 2.0, dtype=np.float32)
    p_jump[1, :10] = np.nan
    s_jump = np.full((2, 20), 10.0, dtype=np.float32)
    s_jump[1, :10] = 0.0
    split_jump = [
        {
            "fold": 0,
            "train_idx": np.arange(0, 16),  # tr_max_wk = 11601, SKU 1 first_wk = 11552
            "val_idx": np.arange(16, 20),
            "val_days": [f"d_{d}" for d in range(17, 21)],
        }
    ]
    # Mô hình sai lớn trên SKU 1 (lệch 5.0) còn baseline lệch 1.0 -> tỷ số phải là 5.0 (FAIL <=1.25)
    # Nếu bug `11601 - 11552 = 49 > 8` còn tồn tại, SKU 1 sẽ bị bỏ sót và trả sai `0.0` (PASS)!
    oof_mod = np.array([[[10.0] * 4, [5.0] * 4]], dtype=np.float32)
    oof_ref = np.array([[[10.0] * 4, [9.0] * 4]], dtype=np.float32)
    cs = evaluate_cold_start_bound(
        oof_mod, oof_ref, s_jump, p_jump, wk_jump, split_jump, recent_weeks=8, max_ratio=1.25
    )
    assert cs["cold_recent_ratio_per_fold"][0] == pytest.approx(5.0, abs=1e-6)
    assert cs["cold_start_ok"] is False


def test_stage4_cli_normalization_portable_cache_and_missing_e10_error(tmp_path: Path) -> None:
    """Kiểm tra chuẩn hóa `--experiments`, nạp cache di động và báo lỗi thiếu OOF cho E10."""
    import json

    # 1. Mở rộng bí danh `E06`, không phân biệt hoa/thường và báo lỗi mã không hợp lệ hoặc rỗng.
    assert _normalize_selected_experiments(["e06", "E10"], ("E06a", "E06b")) == {
        "E06a",
        "E06b",
        "E10",
    }
    with pytest.raises(ValueError, match="Unknown Stage 4 experiment ID"):
        _normalize_selected_experiments(["E99"], ("E06a", "E06b"))
    with pytest.raises(ValueError, match="At least one valid Stage 4 experiment ID"):
        _normalize_selected_experiments([], ("E06a", "E06b"))
    with pytest.raises(ValueError, match="At least one valid Stage 4 experiment ID"):
        _normalize_selected_experiments(["  ", ""], ("E06a", "E06b"))

    # 2. `_try_load_cached_meta` nạp được cả đường dẫn POSIX cũ, đường dẫn Windows tuyệt đối
    #    (giả lập chạy trên Linux/Colab) và đường dẫn tương đối `models/...`, đồng thời phân giải
    #    đủ `model_files`, `optuna_study_path`, `fallback_oof_path`.
    from m5_forecasting.train import _extract_portable_basename, _prepare_portable_meta_payload

    assert (
        _extract_portable_basename(
            r"D:\m5-forcasting-accuracy-team\m5-forecasting-accuracy\models\oof_e08_xgboost.npy"
        )
        == "oof_e08_xgboost.npy"
    )
    assert _extract_portable_basename("/nonexistent/old/path/oof_e08.npy") == "oof_e08.npy"
    assert _extract_portable_basename("models/oof_e08.npy") == "oof_e08.npy"
    assert _extract_portable_basename("/") == ""

    project_dir = tmp_path / "portable_proj"
    models_dir = project_dir / "models"
    models_dir.mkdir(parents=True)
    oof_file = models_dir / "oof_e02_lightgbm_tweedie.npy"
    fb_file = models_dir / "oof_e00_seasonal_naive_28.npy"
    model_file = models_dir / "e02_lgbm_fold_0.txt"
    study_file = models_dir / "e09_optuna_study.json"
    np.save(oof_file, np.zeros((2, 3, 4), dtype=np.float32))
    np.save(fb_file, np.zeros((2, 3, 4), dtype=np.float32))
    model_file.write_text("dummy_model", encoding="utf-8")
    study_file.write_text("{}", encoding="utf-8")

    # 2a. Khử đường dẫn tuyệt đối khi ghi JSON ra đĩa bằng `_prepare_portable_meta_payload`.
    portable_payload = _prepare_portable_meta_payload(
        {
            "exp_id": "E02",
            "val_wrmsse_mean": 0.8,
            "decision": "keep",
            "oof_path": str(oof_file),
            "fallback_oof_path": str(fb_file),
            "optuna_study_path": str(study_file),
            "model_files": [str(model_file)],
            "meta_path": str(models_dir / "e02_lightgbm_tweedie_meta.json"),
        },
        project_dir,
    )
    assert portable_payload["oof_path"] == "models/oof_e02_lightgbm_tweedie.npy"
    assert portable_payload["model_files"] == ["models/e02_lgbm_fold_0.txt"]
    assert portable_payload["optuna_study_path"] == "models/e09_optuna_study.json"
    assert "\\" not in portable_payload["oof_path"]

    meta_file = models_dir / "e02_lightgbm_tweedie_meta.json"
    for stored_oof, stored_model, stored_study in (
        (
            "/nonexistent/old/path/oof_e02_lightgbm_tweedie.npy",
            "/nonexistent/old/path/e02_lgbm_fold_0.txt",
            "/nonexistent/old/path/e09_optuna_study.json",
        ),
        (
            r"D:\private\win\models\oof_e02_lightgbm_tweedie.npy",
            r"D:\private\win\models\e02_lgbm_fold_0.txt",
            r"D:\private\win\models\e09_optuna_study.json",
        ),
        (
            "models/oof_e02_lightgbm_tweedie.npy",
            "models/e02_lgbm_fold_0.txt",
            "models/e09_optuna_study.json",
        ),
    ):
        meta_file.write_text(
            json.dumps(
                {
                    "exp_id": "E02",
                    "val_wrmsse_mean": 0.8,
                    "decision": "keep",
                    "oof_path": stored_oof,
                    "fallback_oof_path": r"D:\private\win\models\oof_e00_seasonal_naive_28.npy",
                    "optuna_study_path": stored_study,
                    "model_files": [stored_model],
                }
            ),
            encoding="utf-8",
        )
        loaded = _try_load_cached_meta(meta_file)
        assert loaded is not None
        assert Path(loaded["oof_path"]) == oof_file
        assert Path(loaded["fallback_oof_path"]) == fb_file
        assert Path(loaded["optuna_study_path"]) == study_file
        assert [Path(p) for p in loaded["model_files"]] == [model_file]

    # 3. Chạy chỉ `E10` khi thiếu OOF ứng viên phải báo `FileNotFoundError`, không bỏ qua im lặng.
    raw_dir = tmp_path / "empty_e10" / "data_raw"
    raw_dir.mkdir(parents=True)
    n_days = 40
    d_nums = np.arange(1, n_days + 1, dtype=np.int64)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + ((d_nums - 1) // 7),
            "weekday": dates.day_name(),
            "wday": ((d_nums - 1) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{int(d)}" for d in d_nums],
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": np.zeros(n_days, dtype=int),
            "snap_TX": np.zeros(n_days, dtype=int),
            "snap_WI": np.zeros(n_days, dtype=int),
        }
    ).to_csv(raw_dir / "calendar.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["ITEM_1"],
            "wm_yr_wk": [11501],
            "sell_price": [2.0],
        }
    ).to_csv(raw_dir / "sell_prices.csv", index=False)
    pd.DataFrame(
        [
            {
                "id": "ITEM_1_CA_1_validation",
                "item_id": "ITEM_1",
                "dept_id": "FOODS_1",
                "cat_id": "FOODS",
                "store_id": "CA_1",
                "state_id": "CA",
                **{f"d_{int(d)}": 1 for d in d_nums},
            }
        ]
    ).to_csv(raw_dir / "sales_train_validation.csv", index=False)
    (raw_dir / "sales_train_evaluation.csv").write_bytes(b"\x00\xffSEALED")
    (raw_dir / "sample_submission.csv").write_bytes(b"\x00\xffSENTINEL")
    e10_paths = M5Paths.from_root(tmp_path / "empty_e10")
    e10_cfg = {
        "project": {"seed": 42, "horizon": 5},
        "data": {"valid_end_day": n_days},
        "cv": {"n_splits": 2, "horizon": 5, "embargo_days": 0, "mode": "expanding"},
    }
    prepare_dataset(paths=e10_paths, config=e10_cfg)
    with pytest.raises(FileNotFoundError, match="Cannot run E10 OOF blend"):
        run_stage4_suite(config=e10_cfg, paths=e10_paths, experiments=["E10"])


def test_train_cli_mode_routing_and_baseline_flag_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Kiểm tra CLI `m5_forecasting.train.main` điều phối `baseline`/`stage4` và chặn cờ sai."""
    from m5_forecasting import train as train_mod

    # 1. Không cho phép `--experiments` hoặc `--force` trong chế độ `--mode baseline`,
    #    và từ chối `--experiments` rỗng/toàn khoảng trắng trong chế độ `--mode stage4`.
    with pytest.raises(SystemExit) as exc_exp:
        train_mod.main(["--mode", "baseline", "--experiments", "E02"])
    assert exc_exp.value.code == 2

    with pytest.raises(SystemExit) as exc_force:
        train_mod.main(["--mode", "baseline", "--force"])
    assert exc_force.value.code == 2

    with pytest.raises(SystemExit) as exc_empty:
        train_mod.main(["--mode", "stage4", "--experiments", ""])
    assert exc_empty.value.code == 2

    with pytest.raises(SystemExit) as exc_blank:
        train_mod.main(["--mode", "stage4", "--experiments", " , "])
    assert exc_blank.value.code == 2

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        train_mod.main(["--mode", "stage4", "--config", "configs/nonexistent_stage4.yaml"])

    # 2. Điều phối `--mode baseline` sang `run_training()` với cấu hình YAML tùy chỉnh.
    cfg_file = tmp_path / "override.yaml"
    cfg_file.write_text("project:\n  seed: 99\n", encoding="utf-8")
    recorded: dict[str, object] = {}

    def _fake_run_training(config: dict | None = None, paths: M5Paths | None = None) -> dict:
        recorded["baseline_cfg"] = config
        recorded["baseline_paths"] = paths
        return {}

    def _fake_run_stage4(
        config: dict | None = None,
        paths: M5Paths | None = None,
        experiments: list[str] | None = None,
        force: bool = False,
    ) -> dict:
        recorded["stage4_cfg"] = config
        recorded["stage4_experiments"] = experiments
        recorded["stage4_force"] = force
        return {
            "experiments": {
                "E02": {
                    "model_name": "lightgbm_tweedie",
                    "val_wrmsse_mean": 0.84,
                    "val_wrmsse_std": 0.06,
                    "train_time_sec": 1.0,
                    "peak_ram_mb": 100.0,
                    "decision": "keep",
                }
            }
        }

    monkeypatch.setattr(train_mod, "run_training", _fake_run_training)
    monkeypatch.setattr(train_mod, "run_stage4_suite", _fake_run_stage4)

    assert train_mod.main(["--mode", "baseline", "--config", str(cfg_file)]) == 0
    assert recorded["baseline_cfg"] == {"project": {"seed": 99}}

    assert (
        train_mod.main(
            ["--mode", "stage4", "--config", str(cfg_file), "--experiments", "E02,E03", "--force"]
        )
        == 0
    )
    assert recorded["stage4_cfg"] == {"project": {"seed": 99}}
    assert recorded["stage4_experiments"] == ["E02", "E03"]
    assert recorded["stage4_force"] is True

    # 3. Chạy `--mode stage4` từ ngoài repo vẫn phân giải đúng `configs/stage4.yaml`.
    monkeypatch.chdir(tmp_path)
    assert train_mod.main(["--mode", "stage4"]) == 0
    assert isinstance(recorded["stage4_cfg"], dict)
    assert "stage4" in recorded["stage4_cfg"]
    assert recorded["stage4_experiments"] is None
    assert recorded["stage4_force"] is False


def test_gitignore_allows_nested_case_insensitive_figures_and_blocks_junk(
    tmp_path: Path,
) -> None:
    """Kiểm tra `.gitignore` cho phép figure mọi cấp (hoa/thường) và chặn tệp rác/cache."""
    import shutil
    import subprocess

    git_bin = shutil.which("git")
    if git_bin is None:
        pytest.skip("git executable not available in PATH")

    repo_root = M5Paths.from_root().root
    gitignore_src = repo_root / ".gitignore"
    assert gitignore_src.is_file()

    sandbox = tmp_path / "gitignore_sandbox"
    sandbox.mkdir()
    shutil.copy2(gitignore_src, sandbox / ".gitignore")
    subprocess.run([git_bin, "init", "-q"], cwd=sandbox, check=True)

    allowed_paths = [
        # Top-level figures (lowercase & uppercase/mixed-case with distinct names for NTFS)
        "reports/figures/.gitkeep",
        "reports/figures/top_lower.png",
        "reports/figures/top_lower.jpg",
        "reports/figures/top_lower.jpeg",
        "reports/figures/top_lower.svg",
        "reports/figures/top_lower.pdf",
        "reports/figures/top_lower.webp",
        "reports/figures/top_upper.PNG",
        "reports/figures/top_upper.JPG",
        "reports/figures/top_upper.JPEG",
        "reports/figures/top_mixed.Svg",
        "reports/figures/top_upper.PDF",
        "reports/figures/top_mixed.WebP",
        # Nested figures (1-3 levels deep, uppercase/mixed-case, spaces, dist/ subfolder)
        "reports/figures/GD3-4/.gitkeep",
        "reports/figures/GD3-4/chart.png",
        "reports/figures/GD3-4/CHART_UP.PNG",
        "reports/figures/GD3-4/sub/fig.jpg",
        "reports/figures/GD3-4/sub/FIG_UP.PDF",
        "reports/figures/GD3-4/sub/Plot.SVG",
        "reports/figures/a/b/c/deep.jpeg",
        "reports/figures/a/b/c/deep.webp",
        "reports/figures/dist/sales_distribution.png",
        "reports/figures/stage 4/my plot.png",
        # Other tracked project contracts
        "data_raw/.gitkeep",
        "data_raw/README.md",
        "data/processed/folds.csv",
        "models/e08_xgboost_meta.json",
        "reports/experiments.csv",
    ]
    ignored_paths = [
        # Non-figure junk at top-level & nested under reports/figures/
        "reports/figures/notes.txt",
        "reports/figures/table.csv",
        "reports/figures/chart.png.bak",
        "reports/figures/temp.npy",
        "reports/figures/.DS_Store",
        "reports/figures/Thumbs.db",
        "reports/figures/.env",
        "reports/figures/GD3-4/notes.md",
        "reports/figures/GD3-4/sub/meta.json",
        "reports/figures/GD3-4/sub/scratch.tmp",
        "reports/figures/GD3-4/sub/.DS_Store",
        "reports/figures/GD3-4/sub/Thumbs.db",
        "reports/figures/GD3-4/sub/.env",
        # Tool/cache/venv directories nested inside reports/figures/ must stay ignored
        "reports/figures/GD3-4/__pycache__/bad.png",
        "reports/figures/GD3-4/.ipynb_checkpoints/bad.png",
        "reports/figures/GD3-4/.pytest_cache/bad.png",
        "reports/figures/GD3-4/.ruff_cache/bad.png",
        "reports/figures/GD3-4/.mypy_cache/bad.png",
        "reports/figures/GD3-4/.venv/bad.png",
        "reports/figures/GD3-4/venv/bad.png",
        # Other ignored project artifacts
        "data_raw/sales_train_validation.csv",
        "data/interim/tmp.parquet",
        "data/processed/tmp.parquet",
        "models/.checkpoints/fold_0.npz",
    ]

    for rel in (*allowed_paths, *ignored_paths):
        fpath = sandbox / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(b"fixture")

    for ignorecase in ("true", "false"):
        status_proc = subprocess.run(
            [
                git_bin,
                "-c",
                f"core.ignorecase={ignorecase}",
                "status",
                "--porcelain",
                "-uall",
                "--ignored",
            ],
            cwd=sandbox,
            capture_output=True,
            text=True,
            check=True,
        )
        status_map: dict[str, str] = {}
        for line in status_proc.stdout.splitlines():
            code = line[:2]
            rel_path = line[3:].strip('"')
            status_map[rel_path] = code

        for rel in allowed_paths:
            chk = subprocess.run(
                [git_bin, "-c", f"core.ignorecase={ignorecase}", "check-ignore", "-q", rel],
                cwd=sandbox,
                capture_output=True,
                text=True,
            )
            assert chk.returncode == 1, f"Expected allowed (ignorecase={ignorecase}): {rel}"
            assert status_map.get(rel) == "??", (
                f"Expected untracked '??' (ignorecase={ignorecase}) for {rel}, "
                f"got {status_map.get(rel)!r}"
            )

        for rel in ignored_paths:
            chk = subprocess.run(
                [git_bin, "-c", f"core.ignorecase={ignorecase}", "check-ignore", "-q", rel],
                cwd=sandbox,
                capture_output=True,
                text=True,
            )
            assert chk.returncode == 0, f"Expected ignored (ignorecase={ignorecase}): {rel}"
            assert status_map.get(rel) != "??", (
                f"Expected ignored (not '??') for {rel} (ignorecase={ignorecase})"
            )

    # Confirm `git add --dry-run` on reports/figures under case-sensitive mode stages only figures
    add_proc = subprocess.run(
        [git_bin, "-c", "core.ignorecase=false", "add", "--dry-run", "reports/figures"],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=True,
    )
    staged = {
        line.removeprefix("add '").removesuffix("'")
        for line in add_proc.stdout.splitlines()
        if line.startswith("add '")
    }
    expected_figures = {p for p in allowed_paths if p.startswith("reports/figures/")}
    assert staged == expected_figures


def test_gitattributes_protects_lgbm_model_lf_and_loads_cleanly() -> None:
    """Bảo đảm `.gitattributes` khóa LF cho model LightGBM `.txt` trên Windows và nạp sạch."""
    repo_root = Path(__file__).resolve().parent.parent
    gitattributes = repo_root / ".gitattributes"
    assert gitattributes.is_file(), f"Missing {gitattributes}"
    attr_text = gitattributes.read_text(encoding="utf-8")
    assert "models/*.txt text eol=lf" in attr_text

    models_dir = repo_root / "models"
    txt_models = sorted(models_dir.glob("*.txt"))
    bad_crlf = [p.name for p in txt_models if b"\r" in p.read_bytes()]
    assert not bad_crlf, f"Found CRLF byte(s) in LightGBM model file(s): {bad_crlf}"

    sample_model = models_dir / "e09_lgbm_fold_4.txt"
    if sample_model.is_file():
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(sample_model))
        assert booster.num_trees() > 0


def test_stage_c_causal_trend_ratios_exact_and_no_future_leak() -> None:
    """Chứng minh `E11` trend ratios khớp công thức tay và bất biến trước rò rỉ `L3.1`/`L3.2`."""
    from m5_forecasting.train import (
        E11_TREND_RATIO_NAMES,
        compute_causal_trend_ratios_2d,
    )

    n_days = 100
    min_lag = 28
    sales = np.zeros((2, n_days), dtype=np.float32)
    # Chuỗi 0: 42 ngày đầu bán 2 cái/ngày, 14 ngày kế (ngày 42..55) tăng lên 6 cái/ngày.
    sales[0, :42] = 2.0
    sales[0, 42:56] = 6.0
    sales[0, 56:] = 1.0
    # Chuỗi 1: toàn số 0 để kiểm tra biên mẫu số 0 + eps không sinh NaN/Inf.
    sales[1, :] = 0.0

    res = compute_causal_trend_ratios_2d(sales, min_lag=min_lag, eps=0.1)
    assert tuple(res.keys()) == E11_TREND_RATIO_NAMES

    # `min_lag` ngày đầu phải là NaN (không có lịch sử hợp lệ).
    for name in E11_TREND_RATIO_NAMES:
        assert np.isnan(res[name][:, :min_lag]).all()

    # Tại t = 83, lịch sử nhân quả kết thúc ở t - 28 = 55:
    # 7d [49..55]->6.0; 14d [42..55]->6.0; 28d [28..55]->4.0; 56d [0..55]->3.0.
    t = 83
    assert res["trend_ratio_7_56"][0, t] == pytest.approx(6.0 / (3.0 + 0.1), rel=1e-5)
    assert res["trend_ratio_14_56"][0, t] == pytest.approx(6.0 / (3.0 + 0.1), rel=1e-5)
    assert res["trend_ratio_28_56"][0, t] == pytest.approx(4.0 / (3.0 + 0.1), rel=1e-5)
    # Chuỗi 1 toàn 0 phải trả 0.0 hữu hạn sau min_lag.
    for name in E11_TREND_RATIO_NAMES:
        assert res[name][1, t] == pytest.approx(0.0, abs=1e-7)

    # Chống rò rỉ L3.1 & L3.2: đổi dữ liệu [t-27..99] và chuỗi 1 không đổi chuỗi 0 tại t.
    sales_mut = sales.copy()
    sales_mut[0, t - min_lag + 1 :] = 9999.0
    sales_mut[1, :] = 777.0
    res_mut = compute_causal_trend_ratios_2d(sales_mut, min_lag=min_lag, eps=0.1)
    for name in E11_TREND_RATIO_NAMES:
        np.testing.assert_array_equal(res[name][0, : t + 1], res_mut[name][0, : t + 1])

    with pytest.raises(ValueError, match="min_lag"):
        compute_causal_trend_ratios_2d(sales, min_lag=0)
    with pytest.raises(ValueError, match="eps"):
        compute_causal_trend_ratios_2d(sales, min_lag=28, eps=0.0)


def test_stage_c_causal_stockout_features_exact_and_no_future_leak() -> None:
    """Chứng minh `E12` tính đúng chuỗi 0 trong cửa sổ và bất biến `L3.1`/`L3.2`."""
    from m5_forecasting.train import (
        E12_STOCKOUT_NAMES,
        compute_causal_stockout_features_2d,
    )

    n_days = 110
    min_lag = 28
    sales = np.full((3, n_days), 4.0, dtype=np.float32)
    # Chuỗi 0: bán đều 4/ngày nhưng đứt hàng 4 ngày liên tiếp tại ngày 50..53.
    sales[0, 50:54] = 0.0
    # Chuỗi 1: chuỗi 5 ngày 0 tại 26..30 vắt ngang biên [28..55] -> trong 28d chỉ còn 3 ngày!
    sales[1, 26:31] = 0.0
    # Chuỗi 2: bán thưa (80% ngày bằng 0) -> không phải hàng bán đều nên cờ nghi hết hàng phải = 0.
    sales[2, :] = 0.0
    sales[2, ::5] = 2.0

    res = compute_causal_stockout_features_2d(sales, min_lag=min_lag)
    assert tuple(res.keys()) == E12_STOCKOUT_NAMES

    t = 83  # shifted history ends at day 55; 28d window = [28..55], 56d window = [0..55]
    for name in E12_STOCKOUT_NAMES:
        assert np.isnan(res[name][:, :min_lag]).all()

    assert res["max_zero_run_28"][0, t] == pytest.approx(4.0)
    assert res["max_zero_run_56"][0, t] == pytest.approx(4.0)
    assert res["suspected_stockout_flag"][0, t] == pytest.approx(1.0)
    assert res["roll_mean_active_28"][0, t] == pytest.approx(4.0)
    assert res["roll_mean_active_56"][0, t] == pytest.approx(4.0)

    # Cắt biên cửa sổ cho chuỗi 1: 5 ngày 0 ở [26..30] chỉ có 3 ngày nằm trong [28..55].
    assert res["max_zero_run_28"][1, t] == pytest.approx(3.0)
    assert res["max_zero_run_56"][1, t] == pytest.approx(5.0)
    assert res["suspected_stockout_flag"][1, t] == pytest.approx(1.0)

    # Chuỗi 2 bán thưa (zero_rate_56 = 0.8 > 0.5) không được gắn cờ hết hàng.
    assert res["suspected_stockout_flag"][2, t] == pytest.approx(0.0)
    assert res["roll_mean_active_28"][2, t] == pytest.approx(2.0)

    # Chống rò rỉ L3.1 & L3.2: đổi dữ liệu sau t - min_lag và chuỗi khác không đổi tại t.
    sales_mut = sales.copy()
    sales_mut[0, t - min_lag + 1 :] = 0.0
    sales_mut[1, :] = 99.0
    res_mut = compute_causal_stockout_features_2d(sales_mut, min_lag=min_lag)
    for name in E12_STOCKOUT_NAMES:
        np.testing.assert_array_equal(res[name][0, : t + 1], res_mut[name][0, : t + 1])


def test_stage_c_causal_event_cat_exact_and_no_future_leak() -> None:
    """Chứng minh `E13` event × cat lift chỉ dùng quá khứ `<= t - min_lag` và tách ngành."""
    from m5_forecasting.train import compute_causal_event_cat_2d

    n_days = 100
    min_lag = 28
    day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    cal = pd.DataFrame(
        {
            "d": day_cols,
            "date": pd.date_range("2015-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d"),
            "wm_yr_wk": [11501 + (i // 7) for i in range(n_days)],
            "wday": [(i % 7) + 1 for i in range(n_days)],
            "month": 1,
            "year": 2015,
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": 0,
            "snap_TX": 0,
            "snap_WI": 0,
        }
    )
    # Đặt cùng sự kiện SuperBowl ở ngày 35 và ngày 80 (cách nhau 45 ngày >= 28).
    cal.loc[35, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    cal.loc[80, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    # Đặt sự kiện quá gần (ngày 60, cách ngày 80 chỉ 20 ngày < 28) để kiểm tra chặn L3.1.
    cal.loc[60, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]

    sales_df = pd.DataFrame(
        {
            "item_id": ["FOODS_1_001", "HOBBIES_1_001"],
            "dept_id": ["FOODS_1", "HOBBIES_1"],
            "cat_id": ["FOODS", "HOBBIES"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
        }
    )
    sales = np.full((2, n_days), 10.0, dtype=np.float32)
    # Lần 1 (ngày 35): FOODS tăng gấp đôi (20), HOBBIES giảm một nửa (5).
    sales[0, 35] = 20.0
    sales[1, 35] = 5.0
    # Lần ngày 60 (trong vùng cấm < 28 ngày trước t=80): không được lọt vào t=80!
    sales[0, 60] = 0.0
    sales[1, 60] = 30.0
    # Lần ngày 80 (chính ngày mục tiêu): KHÔNG được tự đọc!
    sales[0, 80] = 1.0
    sales[1, 80] = 99.0

    ec = compute_causal_event_cat_2d(
        sales_df, cal, sales, day_cols, min_lag=min_lag, prior_weight=0.25
    )
    lift = ec["event_cat_past_lift"]  # (n_cats=2: FOODS=0, HOBBIES=1)

    # Ngày thường và lần xuất hiện đầu tiên (ngày 35) phải giữ prior 1.0.
    assert lift[0, 10] == pytest.approx(1.0)
    assert lift[0, 35] == pytest.approx(1.0)
    assert lift[1, 35] == pytest.approx(1.0)

    # Ngày 80 chỉ được dùng ngày 35 (<= 52), KHÔNG dùng ngày 60 hay ngày 80!
    expected_foods = (2.0 + 0.25 * 1.0) / (1.0 + 0.25)
    expected_hobbies = (0.5 + 0.25 * 1.0) / (1.0 + 0.25)
    assert lift[0, 80] == pytest.approx(expected_foods, rel=1e-5)
    assert lift[1, 80] == pytest.approx(expected_hobbies, rel=1e-5)

    # Đột biến mọi doanh số từ t - min_lag + 1 = 53 trở đi phải giữ nguyên lift[:, :81].
    sales_mut = sales.copy()
    sales_mut[:, 53:] = 500.0
    ec_mut = compute_causal_event_cat_2d(
        sales_df, cal, sales_mut, day_cols, min_lag=min_lag, prior_weight=0.25
    )
    np.testing.assert_array_equal(lift[:, :81], ec_mut["event_cat_past_lift"][:, :81])

    # Biên sự kiện ngay ngày 0 (không có ngày nền trước đó): rơi về prior 1.0, không lỗi.
    cal_day0 = cal.copy()
    cal_day0.loc[0, ["event_name_1", "event_type_1"]] = ["DayZeroEvent", "Cultural"]
    cal_day0.loc[40, ["event_name_1", "event_type_1"]] = ["DayZeroEvent", "Cultural"]
    ec_day0 = compute_causal_event_cat_2d(
        sales_df, cal_day0, sales, day_cols, min_lag=min_lag, prior_weight=0.25
    )
    assert np.all(ec_day0["event_cat_past_lift"][:, 0] == pytest.approx(1.0))
    assert np.all(ec_day0["event_cat_past_lift"][:, 40] == pytest.approx(1.0))

    # Kiểm tra từ chối đầu vào không hợp lệ rõ ràng bằng ValueError.
    with pytest.raises(ValueError, match="2D"):
        compute_causal_event_cat_2d(sales_df, cal, np.ones(n_days), day_cols)
    with pytest.raises(ValueError, match="2D"):
        compute_causal_event_cat_2d(sales_df.iloc[:0], cal, np.empty((0, n_days)), day_cols)
    with pytest.raises(ValueError, match="sales_val_df rows"):
        compute_causal_event_cat_2d(sales_df.iloc[:1], cal, sales, day_cols)
    with pytest.raises(ValueError, match="cat_id"):
        compute_causal_event_cat_2d(sales_df.drop(columns=["cat_id"]), cal, sales, day_cols)
    with pytest.raises(ValueError, match="clip_max"):
        compute_causal_event_cat_2d(sales_df, cal, sales, day_cols, clip_max=0.0)
    with pytest.raises(ValueError, match="min_lag"):
        compute_causal_event_cat_2d(sales_df, cal, sales, day_cols, min_lag=0)
    with pytest.raises(ValueError, match="prior_weight"):
        compute_causal_event_cat_2d(sales_df, cal, sales, day_cols, prior_weight=0.0)


def test_stage_c_streaming_matches_monolithic_and_relative_price_monotone(tmp_path: Path) -> None:
    """Chứng minh streaming `QuantileDMatrix` khớp monolithic và `E14` giữ đơn điệu giá."""
    import xgboost as xgb

    from m5_forecasting.train import (
        RELATIVE_PRICE_FEATURES,
        Stage4FeatureStore,
        run_xgboost_experiment,
    )

    rng = np.random.default_rng(7)
    n_series, n_days = 6, 90
    day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    sales_df = pd.DataFrame(
        {
            "item_id": [f"FOODS_1_00{i}" if i < 3 else f"HOBBIES_1_00{i}" for i in range(n_series)],
            "dept_id": ["FOODS_1"] * 3 + ["HOBBIES_1"] * 3,
            "cat_id": ["FOODS"] * 3 + ["HOBBIES"] * 3,
            "store_id": ["CA_1", "TX_1", "WI_1"] * 2,
            "state_id": ["CA", "TX", "WI"] * 2,
        }
    )
    cal = pd.DataFrame(
        {
            "d": day_cols,
            "date": pd.date_range("2015-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d"),
            "wm_yr_wk": [11501 + (i // 7) for i in range(n_days)],
            "wday": [(i % 7) + 1 for i in range(n_days)],
            "month": [(i // 30) + 1 for i in range(n_days)],
            "year": 2015,
            "event_name_1": ["SuperBowl" if i in (20, 65) else None for i in range(n_days)],
            "event_type_1": ["Sporting" if i in (20, 65) else None for i in range(n_days)],
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": [1 if i % 10 < 3 else 0 for i in range(n_days)],
            "snap_TX": [1 if i % 10 == 4 else 0 for i in range(n_days)],
            "snap_WI": [1 if i % 10 == 6 else 0 for i in range(n_days)],
        }
    )
    sales_mat = rng.poisson(lam=4.0, size=(n_series, n_days)).astype(np.float32)
    price_mat = rng.uniform(2.0, 8.0, size=(n_series, n_days)).astype(np.float32)
    # Giả lập chuỗi 0 mở bán muộn để kiểm tra lọc số 0 cấu trúc trên cả hai chế độ.
    price_mat[0, :14] = np.nan
    sales_mat[0, :14] = 0.0

    store = Stage4FeatureStore(
        sales_val_df=sales_df,
        calendar_df=cal,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        lags=(28, 35),
        min_lag=28,
        rolling_windows=(7, 14, 28, 56),
    )
    tr_idx = np.arange(0, 75, dtype=np.int64)
    va_idx = np.arange(75, 90, dtype=np.int64)

    for spec in (
        Stage4FeatureSpec(
            filter_structural_zeros=True,
            use_lag_rolling=True,
            use_price_snap_interactions=True,
            use_trend_ratios=True,
            use_stockout_features=True,
            use_event_cat_interactions=True,
        ),
        Stage4FeatureSpec(
            filter_structural_zeros=False,
            use_lag_rolling=True,
            use_price_snap_interactions=True,
        ),
    ):
        mono = store.build_fold_matrices(tr_idx, va_idx, spec)
        s_ctx = store.prepare_streaming_fold(tr_idx, va_idx, spec)
        chunks = list(store.iter_train_day_chunks(s_ctx, spec, chunk_days=17))
        X_stream = np.vstack([c[0] for c in chunks])
        y_stream = np.concatenate([c[1] for c in chunks])
        np.testing.assert_array_equal(X_stream, mono["X_tr"])
        np.testing.assert_array_equal(y_stream, mono["y_tr"])
        np.testing.assert_array_equal(s_ctx["X_va"], mono["X_va"])
        np.testing.assert_array_equal(s_ctx["y_va"], mono["y_va"])

    # Kiểm tra ràng buộc đơn điệu -1 chỉ trên 3 biến giảm giá tương đối trong XGBoost.
    spec_e08 = Stage4FeatureSpec(
        filter_structural_zeros=True, use_lag_rolling=True, use_price_snap_interactions=True
    )
    evaluator = M5HierarchyMatrixEvaluator(sales_df)
    splits = [
        {"fold": 0, "train_idx": tr_idx, "val_idx": va_idx, "val_days": list(range(76, 91))}
    ]
    paths = M5Paths.from_root(tmp_path)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 14},
        "stage4": {
            "xgboost": {
                "n_estimators": 20,
                "early_stopping_rounds": 10,
                "max_depth": 4,
                "min_child_weight": 1.0,
                "prefer_gpu": False,
            }
        },
    }
    res = run_xgboost_experiment(
        exp_id="E14T",
        hypothesis="test relative price monotone",
        spec=spec_e08,
        objective_name="tweedie",
        tweedie_power=1.1,
        store=store,
        evaluator=evaluator,
        fold_splits=splits,
        cfg=cfg,
        paths=paths,
        reference_wrmsse=1.0,
        save_models=True,
        log_to_csv=False,
        monotone_constraints={col: -1 for col in RELATIVE_PRICE_FEATURES},
        stream_train_chunks=True,
        stream_chunk_days=20,
        save_artifacts=False,
    )
    bst = xgb.Booster()
    bst.load_model(res["model_files"][0])
    s_ctx = store.prepare_streaming_fold(tr_idx, va_idx, spec_e08)
    feats = pd.DataFrame(s_ctx["X_va"], columns=s_ctx["feature_names"])
    base_pred = bst.predict(xgb.DMatrix(feats.to_numpy()))
    cheaper_rel3 = feats.copy()
    for col in RELATIVE_PRICE_FEATURES:
        cheaper_rel3[col] = (1.0 + cheaper_rel3[col]) * 0.8 - 1.0
    rel_pred = bst.predict(xgb.DMatrix(cheaper_rel3.to_numpy()))
    assert np.all(rel_pred >= base_pred - 1e-6)

    with pytest.raises(ValueError, match="Unknown feature"):
        run_xgboost_experiment(
            exp_id="E14BAD",
            hypothesis="bad constraint",
            spec=spec_e08,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=store,
            evaluator=evaluator,
            fold_splits=splits,
            cfg=cfg,
            paths=paths,
            reference_wrmsse=1.0,
            save_models=False,
            log_to_csv=False,
            monotone_constraints={"nonexistent_col": -1},
            save_artifacts=False,
        )
    store.release_caches()


def test_stage_c_guards_combo_eligibility_and_artifacts_integrity(tmp_path: Path) -> None:
    """Kiểm tra khóa bảo vệ `E00..E10`, logic tổ hợp `E15` và tính toàn vẹn artifact GĐ C."""
    import json

    from m5_forecasting.stage5 import E08_SPEC, PRICE_CHECK
    from m5_forecasting.stage_c import (
        PROTECTED_EXP_IDS,
        RELATIVE_PRICE_CHECK,
        StageCExperimentDef,
        _assert_protected_experiments_intact,
        build_combo_experiment_if_eligible,
        run_single_experiment,
    )

    # 1. Bảo vệ 12 dòng gốc E00..E10: phát hiện ngay khi giá trị số hoặc chuỗi bị chỉnh sửa.
    base_df = pd.DataFrame(
        [
            {
                "exp_id": eid,
                "model_name": "xgboost",
                "val_wrmsse_mean": 0.7,
                "val_wrmsse_std": 0.05,
                "train_time_sec": 100.0,
                "peak_ram_mb": 1000.0,
                "decision": "keep",
            }
            for eid in PROTECTED_EXP_IDS
        ]
    )
    ok_after = pd.concat(
        [
            base_df,
            pd.DataFrame(
                [
                    {
                        "exp_id": "E11",
                        "model_name": "xgboost",
                        "val_wrmsse_mean": 0.675,
                        "val_wrmsse_std": 0.05,
                        "train_time_sec": 800.0,
                        "peak_ram_mb": 15000.0,
                        "decision": "discard",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    _assert_protected_experiments_intact(base_df, ok_after)

    tampered = ok_after.copy()
    tampered.loc[tampered["exp_id"] == "E08", "val_wrmsse_mean"] = 0.65
    with pytest.raises(RuntimeError, match="Protected E00..E10"):
        _assert_protected_experiments_intact(base_df, tampered)

    tampered_str = ok_after.copy()
    tampered_str.loc[tampered_str["exp_id"] == "E08", "decision"] = "discard"
    with pytest.raises(RuntimeError, match="Protected E00..E10"):
        _assert_protected_experiments_intact(base_df, tampered_str)

    with pytest.raises(ValueError, match="protected experiment"):
        run_single_experiment(
            StageCExperimentDef(exp_id="E08", hypothesis="overwrite attempt", spec=E08_SPEC),
            paths=M5Paths.from_root(tmp_path),
        )

    # 2. Logic E15: chỉ kích hoạt khi có >= 2 thí nghiệm cá nhân E11..E14 đạt keep.
    tmp_paths = M5Paths.from_root(tmp_path)
    tmp_paths.reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"exp_id": "E11", "decision": "keep"},
            {"exp_id": "E12", "decision": "discard"},
            {"exp_id": "E13", "decision": "discard"},
            {"exp_id": "E14", "decision": "discard"},
        ]
    ).to_csv(tmp_paths.reports_dir / "experiments.csv", index=False)
    assert build_combo_experiment_if_eligible(tmp_paths) is None

    pd.DataFrame(
        [
            {"exp_id": "E11", "decision": "keep"},
            {"exp_id": "E12", "decision": "discard"},
            {"exp_id": "E13", "decision": "keep"},
            {"exp_id": "E14", "decision": "discard"},
        ]
    ).to_csv(tmp_paths.reports_dir / "experiments.csv", index=False)
    combo = build_combo_experiment_if_eligible(tmp_paths)
    assert combo is not None and combo.exp_id == "E15"
    assert combo.spec.use_trend_ratios is True
    assert combo.spec.use_event_cat_interactions is True
    assert combo.spec.use_stockout_features is False
    assert combo.monotone_constraints is None

    # 3. Kiểm tra đối chiếu artifact thật trên repo (nếu đã chạy Giai đoạn C).
    repo_root = Path(__file__).resolve().parent.parent
    summary_json = repo_root / "reports" / "stage_c_summary.json"
    ram_json = repo_root / "reports" / "stage_c_ram_benchmark.json"
    if summary_json.is_file() and ram_json.is_file():
        s_data = json.loads(summary_json.read_text(encoding="utf-8"))
        r_data = json.loads(ram_json.read_text(encoding="utf-8"))
        assert s_data["experiments_evaluated"] == ["E11", "E12", "E13", "E14"]
        assert r_data["fold0_os_peak_reduction_mb"] > 0.0
        assert r_data["fold0_rss_sampled_delta_mb"] > 0.0
        exp_df = pd.read_csv(repo_root / "reports" / "experiments.csv")
        assert list(exp_df["exp_id"].iloc[: len(PROTECTED_EXP_IDS)]) == list(PROTECTED_EXP_IDS)
        assert {"E11", "E12", "E13", "E14"}.issubset(set(exp_df["exp_id"]))
        rescore_df = pd.read_csv(repo_root / "reports" / "stage5_oof_rescore.csv")
        assert bool(rescore_df["ok"].all())
        assert {"E08", "E11", "E12", "E13", "E14"}.issubset(set(rescore_df["exp_id"]))

        # Đối chiếu khớp 100% giữa bảng chẩn đoán giá, CheckList GĐ C và CheckList GĐ 5.
        chk_df = pd.read_csv(repo_root / "reports" / "stage_c_checklist_comparison.csv")
        diag_df = pd.read_csv(repo_root / "reports" / "stage_c_price_dir_diagnosis.csv")
        s5_chk = pd.read_csv(repo_root / "reports" / "stage5_behavioral_checks.csv").set_index(
            "check"
        )
        for mid in ("E08", "E14"):
            for chk_name, sub_name in (
                (PRICE_CHECK, "all_5_price"),
                (RELATIVE_PRICE_CHECK, "relative_3_only"),
            ):
                r_chk = chk_df[(chk_df["model"] == mid) & (chk_df["check"] == chk_name)].iloc[0]
                r_diag = diag_df[(diag_df["model"] == mid) & (diag_df["subset"] == sub_name)].iloc[
                    0
                ]
                for metric in ("pass_rate", "median_ratio", "total_ratio"):
                    assert float(r_chk[metric]) == pytest.approx(float(r_diag[metric]), abs=1e-9)
        r_e08 = chk_df[(chk_df["model"] == "E08") & (chk_df["check"] == PRICE_CHECK)].iloc[0]
        for metric in ("pass_rate", "median_ratio", "total_ratio"):
            assert float(r_e08[metric]) == pytest.approx(
                float(s5_chk.loc[PRICE_CHECK, metric]), abs=1e-9
            )




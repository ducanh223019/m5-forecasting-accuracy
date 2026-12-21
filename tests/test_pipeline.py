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
from m5_forecasting.evaluate import run_evaluation
from m5_forecasting.features import (
    CausalLagRollingTransformer,
    InFoldTargetEncoder,
    PriceCalendarTransformer,
    build_feature_pipeline,
)
from m5_forecasting.train import run_training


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


def test_stage_gate_entrypoints_raise_not_implemented() -> None:
    """Kiểm tra các điểm vào `stage` chưa triển khai ném `NotImplementedError` rõ ràng."""
    with pytest.raises(NotImplementedError):
        prepare_dataset()
    with pytest.raises(NotImplementedError):
        run_training()
    with pytest.raises(NotImplementedError):
        run_evaluation()


def test_dag_entrypoint_enforces_order_and_stage_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra CLI thực thi đúng thứ tự DAG `data -> train -> evaluate` và chặn `stage` lạ."""
    assert cli_main.DAG_STAGES == ("data", "train", "evaluate")
    with pytest.raises(NotImplementedError):
        cli_main.run_pipeline()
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

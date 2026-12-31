"""Regression tests reproducing and verifying fixes for Part 02 (Mục 02, 03, 04, 13)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from m5_forecasting import train as train_mod
from m5_forecasting.config import M5Paths
from m5_forecasting.train import (
    E01FeatureBuilder,
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _apply_config_paths,
    _resolve_stage3_config,
    _resolve_stage4_config,
    _try_load_cached_meta,
    build_l9_origin_dataset,
    compute_file_sha256,
    nested_lofo_l9_reconcile,
    run_catboost_experiment,
    run_e01_lightgbm_baseline,
    run_e10_oof_blend_and_reconciliation,
    run_e12_l9_reconciliation,
    run_lgbm_experiment,
    run_optuna_lgbm_experiment,
    run_stage4_suite,
    run_xgboost_experiment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_panel(
    n_series: int = 6,
    n_days: int = 65,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days + 7, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11501 + (np.arange(len(dates)) // 7),
            "wday": (np.arange(len(dates)) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(len(dates))],
            "event_name_1": [None] * len(dates),
            "event_type_1": [None] * len(dates),
            "event_name_2": [None] * len(dates),
            "event_type_2": [None] * len(dates),
            "snap_CA": (np.arange(len(dates)) % 5 == 0).astype(int),
            "snap_TX": (np.arange(len(dates)) % 5 == 1).astype(int),
            "snap_WI": (np.arange(len(dates)) % 5 == 2).astype(int),
        }
    )
    cats = ["FOODS", "FOODS", "HOBBIES", "HOBBIES", "HOUSEHOLD", "HOUSEHOLD"]
    depts = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOBBIES_1", "HOUSEHOLD_1", "HOUSEHOLD_2"]
    stores = ["CA_1", "TX_1", "CA_1", "TX_1", "WI_1", "WI_1"]
    states = ["CA", "TX", "CA", "TX", "WI", "WI"]
    sales_df = pd.DataFrame(
        {
            "id": [f"I{i}_{stores[i % len(stores)]}" for i in range(n_series)],
            "item_id": [f"I{i}" for i in range(n_series)],
            "dept_id": [depts[i % len(depts)] for i in range(n_series)],
            "cat_id": [cats[i % len(cats)] for i in range(n_series)],
            "store_id": [stores[i % len(stores)] for i in range(n_series)],
            "state_id": [states[i % len(states)] for i in range(n_series)],
        }
    )
    day_cols = [f"d_{i + 1}" for i in range(n_days)]
    sales_mat = rng.poisson(lam=3.0, size=(n_series, n_days)).astype(np.float32)
    price_mat = rng.uniform(1.5, 5.0, size=(n_series, n_days)).astype(np.float32)
    return sales_df, cal_df, sales_mat, price_mat, day_cols


def _make_expanding_splits(
    train_ends: list[int],
    horizon: int,
) -> list[dict[str, object]]:
    splits: list[dict[str, object]] = []
    for f, tr_end in enumerate(train_ends):
        splits.append(
            {
                "fold": f,
                "train_idx": np.arange(0, tr_end, dtype=np.int64),
                "val_idx": np.arange(tr_end, tr_end + horizon, dtype=np.int64),
                "train_days": np.arange(1, tr_end + 1, dtype=np.int64),
                "val_days": np.arange(tr_end + 1, tr_end + horizon + 1, dtype=np.int64),
            }
        )
    return splits


def _write_fake_e01(
    paths: M5Paths,
    sales_mat: np.ndarray,
    fold_splits: list[dict[str, object]],
    val_wrmsse_mean: float = 0.90,
    cv_protocol_version: str | None = None,
) -> Path:
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])
    if val_wrmsse_mean < 0.05:
        oof = np.stack(
            [sales_mat[:, sp["val_idx"]] for sp in fold_splits], axis=0
        ).astype(np.float32)
    else:
        oof = np.full((n_folds, n_series, horizon), 2.0, dtype=np.float32)
    oof_p = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    np.save(oof_p, oof)
    model_files: list[str] = []
    model_files_sha256: list[str] = []
    for sp in fold_splits:
        f_id = int(sp["fold"])
        mf = paths.models_dir / f"e01_lightgbm_tweedie_fold_{f_id}.txt"
        mf.write_text(f"dummy_e01_model_fold_{f_id}", encoding="utf-8")
        model_files.append(mf.name)
        model_files_sha256.append(compute_file_sha256(mf))
    meta_p = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    payload = {
        "exp_id": "E01",
        "model_name": "lightgbm_tweedie",
        "val_wrmsse_mean": float(val_wrmsse_mean),
        "val_wrmsse_std": 0.0,
        "fold_wrmsse": [float(val_wrmsse_mean)] * n_folds,
        "metric_version": train_mod.WRMSSE_METRIC_VERSION,
        "structural_zero_version": "disabled",
        "cache_artifact_contract_version": train_mod.CACHE_ARTIFACT_CONTRACT_VERSION,
        "save_models": True,
        "model_files": model_files,
        "model_files_sha256": model_files_sha256,
        "oof_path": "oof_e01_lightgbm_tweedie.npy",
        "oof_sha256": compute_file_sha256(oof_p),
    }
    if cv_protocol_version is not None:
        payload["cv_protocol_version"] = cv_protocol_version
    meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return meta_p


# ---------------------------------------------------------------------------
# Mục 02 — Data leakage giữa các fold của E10, E12, E13
# ---------------------------------------------------------------------------


def test_muc02_e10_past_fold_invariant_to_future_label_mutation(tmp_path: Path) -> None:
    """Fold 0 (và đơn fold) không dùng nhãn bản thân/tương lai; Fold 1 bất biến khi đổi Fold 2."""
    sales_df, _, sales_mat, price_mat, _ = _make_synthetic_panel(n_series=4, n_days=40, seed=7)
    # 3 fold không chồng lấn: [0..24]->[25..29], [0..29]->[30..34], [0..34]->[35..39].
    sales_mat = np.full((4, 40), 10.0, dtype=np.float32)
    price_mat = np.full((4, 40), 2.0, dtype=np.float32)
    ev = M5HierarchyMatrixEvaluator(sales_df)
    fold_splits = _make_expanding_splits([25, 30, 35], horizon=5)

    # Ứng viên A gần 10.0, ứng viên B gần 15.0 -> nếu fold 1/2 đổi nhãn thành 15.0,
    # logic LOFO cũ (j != f) sẽ kéo trọng số fold 0 từ A sang B và bật reconciliation sai!
    c_a = np.full((3, 4, 5), 10.0, dtype=np.float32)
    c_b = np.full((3, 4, 5), 15.0, dtype=np.float32)
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 5},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "ensemble": {
                "n_random_starts": 10,
                "max_opt_iter": 100,
                "check_reconciliation": True,
                "calibration_bounds": [0.85, 1.15],
            }
        },
    }

    r1 = run_e10_oof_blend_and_reconciliation(
        {"A": c_a, "B": c_b},
        sales_df,
        sales_mat,
        price_mat,
        ev,
        fold_splits,
        cfg,
        M5Paths.from_root(tmp_path / "e10_base"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    oof1 = np.load(r1["oof_path"])

    # Đổi nhãn fold 1 và fold 2 (tương lai của fold 0) sang 16.0:
    # Trọng số, hệ số nhóm, quyết định reconciliation và dự báo fold 0 PHẢI bất biến 100%.
    sales_mut_f12 = sales_mat.copy()
    sales_mut_f12[:, 30:40] = 16.0
    r2 = run_e10_oof_blend_and_reconciliation(
        {"A": c_a, "B": c_b},
        sales_df,
        sales_mut_f12,
        price_mat,
        ev,
        fold_splits,
        cfg,
        M5Paths.from_root(tmp_path / "e10_mut12"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    oof2 = np.load(r2["oof_path"])
    assert r1["lofo_weights_per_fold"][0] == r2["lofo_weights_per_fold"][0]
    assert r1["lofo_weights_per_fold"][0] == [0.5, 0.5]
    assert float(np.max(np.abs(oof1[0] - oof2[0]))) == pytest.approx(0.0, abs=0.0)
    if r1.get("reconciliation_applied_per_fold") is not None:
        assert r1["reconciliation_applied_per_fold"][0] is False
        assert (
            r1["reconciliation_applied_per_fold"][0]
            == r2["reconciliation_applied_per_fold"][0]
        )

    # Đổi nhãn fold 2 (tương lai của fold 1): fold 0 & fold 1 đều PHẢI bất biến 100%.
    sales_mut_f2 = sales_mat.copy()
    sales_mut_f2[:, 35:40] = 16.0
    r3 = run_e10_oof_blend_and_reconciliation(
        {"A": c_a, "B": c_b},
        sales_df,
        sales_mut_f2,
        price_mat,
        ev,
        fold_splits,
        cfg,
        M5Paths.from_root(tmp_path / "e10_mut2"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    oof3 = np.load(r3["oof_path"])
    assert r1["lofo_weights_per_fold"][1] == r3["lofo_weights_per_fold"][1]
    assert float(np.max(np.abs(oof1[0] - oof3[0]))) == pytest.approx(0.0, abs=0.0)
    assert float(np.max(np.abs(oof1[1] - oof3[1]))) == pytest.approx(0.0, abs=0.0)

    # Đổi nhãn của CHÍNH fold 0: fold 0 không được đọc nhãn của chính mình.
    sales_mut_f0 = sales_mat.copy()
    sales_mut_f0[:, 25:30] = 16.0
    r_single_1 = run_e10_oof_blend_and_reconciliation(
        {"A": c_a[:1], "B": c_b[:1]},
        sales_df,
        sales_mat,
        price_mat,
        ev,
        fold_splits[:1],
        cfg,
        M5Paths.from_root(tmp_path / "e10_s1"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    r_single_2 = run_e10_oof_blend_and_reconciliation(
        {"A": c_a[:1], "B": c_b[:1]},
        sales_df,
        sales_mut_f0,
        price_mat,
        ev,
        fold_splits[:1],
        cfg,
        M5Paths.from_root(tmp_path / "e10_s2"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    assert r_single_1["lofo_weights_per_fold"][0] == [0.5, 0.5]
    assert r_single_1["lofo_weights_per_fold"][0] == r_single_2["lofo_weights_per_fold"][0]
    np.testing.assert_array_equal(
        np.load(r_single_1["oof_path"])[0],
        np.load(r_single_2["oof_path"])[0],
    )


def test_muc02_nested_l9_reconcile_past_fold_invariant_to_future_label_mutation() -> None:
    """Phản ví dụ báo cáo: đổi nhãn fold 1 từ 10 -> 12 không được đổi lambda/dự báo fold 0."""
    sales_df, _, _, _, _ = _make_synthetic_panel(n_series=2, n_days=40, seed=1)
    sales_df["dept_id"] = "FOODS_1"
    sales_df["cat_id"] = "FOODS"
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"
    ev = M5HierarchyMatrixEvaluator(sales_df)
    group_codes = np.array([0, 0], dtype=np.int64)
    fold_splits = _make_expanding_splits([20, 25, 30], horizon=5)
    sales_base = np.full((2, 35), 10.0, dtype=np.float32)
    price_mat = np.full((2, 35), 2.0, dtype=np.float32)
    base_oof = np.full((3, 2, 5), 10.0, dtype=np.float64)
    # Tổng L9 = 2 * 12 = 24.0 so với tổng nền = 2 * 10 = 20.0.
    l9_pred = np.full((3, 1, 5), 24.0, dtype=np.float64)

    # 2 fold đầu: đổi nhãn fold 1 từ 10 -> 12.
    rec1, lams1 = nested_lofo_l9_reconcile(
        base_oof[:2],
        l9_pred[:2],
        group_codes,
        sales_base,
        price_mat,
        ev,
        fold_splits[:2],
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    sales_mut_f1 = sales_base.copy()
    sales_mut_f1[:, 25:30] = 12.0
    rec2, lams2 = nested_lofo_l9_reconcile(
        base_oof[:2],
        l9_pred[:2],
        group_codes,
        sales_mut_f1,
        price_mat,
        ev,
        fold_splits[:2],
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    assert lams1[0] == lams2[0] == 0.0
    np.testing.assert_array_equal(rec1[0], rec2[0])

    # 3 fold: đổi nhãn fold 2 từ 10 -> 12 -> fold 0 và fold 1 bất biến.
    rec3_a, lams3_a = nested_lofo_l9_reconcile(
        base_oof,
        l9_pred,
        group_codes,
        sales_base,
        price_mat,
        ev,
        fold_splits,
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    sales_mut_f2 = sales_base.copy()
    sales_mut_f2[:, 30:35] = 12.0
    rec3_b, lams3_b = nested_lofo_l9_reconcile(
        base_oof,
        l9_pred,
        group_codes,
        sales_mut_f2,
        price_mat,
        ev,
        fold_splits,
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    assert lams3_a[0] == lams3_b[0] == 0.0
    assert lams3_a[1] == lams3_b[1]
    np.testing.assert_array_equal(rec3_a[0], rec3_b[0])
    np.testing.assert_array_equal(rec3_a[1], rec3_b[1])

    # 1 fold: phải dùng tham số chốt trước default_lambda=0.0, không dùng nhãn fold 0.
    sales_mut_f0 = sales_base.copy()
    sales_mut_f0[:, 20:25] = 12.0
    rec_s1, lams_s1 = nested_lofo_l9_reconcile(
        base_oof[:1],
        l9_pred[:1],
        group_codes,
        sales_base,
        price_mat,
        ev,
        fold_splits[:1],
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    rec_s2, lams_s2 = nested_lofo_l9_reconcile(
        base_oof[:1],
        l9_pred[:1],
        group_codes,
        sales_mut_f0,
        price_mat,
        ev,
        fold_splits[:1],
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    assert lams_s1 == lams_s2 == [0.0]
    np.testing.assert_array_equal(rec_s1[0], rec_s2[0])


# ---------------------------------------------------------------------------
# Mục 03 — Trọng số inner_train của E12/E13 bị leakage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [5, 7])
def test_muc03_l9_inner_train_invariant_to_inner_val_sales_mutation(horizon: int) -> None:
    """Sửa doanh số inner_val (T-H+1..T) không đổi cả 4 thành phần inner_train, có đổi refit."""
    n_days = 60
    sales_df, cal_df, _, _, day_cols = _make_synthetic_panel(n_series=4, n_days=n_days, seed=3)
    # 2 nhóm L9 ngang nhau về doanh số ban đầu (giá=2.0, sales=1.0 -> w=[1.0, 1.0]).
    sales_df["dept_id"] = ["FOODS_1", "FOODS_1", "HOBBIES_1", "HOBBIES_1"]
    sales_df["cat_id"] = ["FOODS", "FOODS", "HOBBIES", "HOBBIES"]
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"

    sales_mat = np.full((4, n_days), 1.0, dtype=np.float32)
    price_mat = np.full((4, n_days), 2.0, dtype=np.float32)
    tr_end = n_days - horizon
    fold_splits = _make_expanding_splits([tr_end], horizon=horizon)

    ds1 = build_l9_origin_dataset(
        sales_df,
        cal_df,
        sales_mat,
        price_mat,
        day_cols,
        fold_splits,
        stride=2,
        min_origin=10,
        weight_window_days=horizon,
    )
    # Đổi doanh số nhóm 0 trong cửa sổ inner_val [T-H+1 .. T] từ 1.0 -> 5.0.
    sales_mut = sales_mat.copy()
    sales_mut[:2, tr_end - horizon : tr_end] = 5.0
    ds2 = build_l9_origin_dataset(
        sales_df,
        cal_df,
        sales_mut,
        price_mat,
        day_cols,
        fold_splits,
        stride=2,
        min_origin=10,
        weight_window_days=horizon,
    )

    fd1 = ds1["folds"][0]
    fd2 = ds2["folds"][0]
    # Kiểm tra cả 4 thành phần (X_cat, X_num, y, w) của inner_train bất biến tuyệt đối.
    for idx in range(4):
        np.testing.assert_array_equal(fd1["train"][idx], fd2["train"][idx])
    # Trọng số của inner_val cũng không được đọc doanh thu của chính inner_val.
    np.testing.assert_array_equal(fd1["inner_val"][3], fd2["inner_val"][3])

    # Ranh giới ngày trọng số động theo horizon.
    np.testing.assert_array_equal(
        fd1["inner_weight_days"],
        np.arange(tr_end - 2 * horizon, tr_end - horizon, dtype=np.int64),
    )
    np.testing.assert_array_equal(
        fd1["full_weight_days"],
        np.arange(tr_end - horizon, tr_end, dtype=np.int64),
    )

    # Trọng số full refit ĐƯỢC PHÉP thay đổi theo công thức w[g] = n_g * R[g] / sum(R).
    # Nhóm 0: 5 * 2 = 10; Nhóm 1: 1 * 2 = 2 -> tỷ lệ [5/6, 1/6], chuẩn hóa ×2 -> [5/3, 1/3].
    np.testing.assert_allclose(fd2["group_weights"], [5.0 / 6.0, 1.0 / 6.0], rtol=1e-6)
    ft_w2 = fd2["full_train"][3]
    assert np.any(np.abs(fd1["full_train"][3] - ft_w2) > 0.1)
    assert float(ft_w2[0]) == pytest.approx(5.0 / 3.0, rel=1e-5)
    assert float(ft_w2[1]) == pytest.approx(1.0 / 3.0, rel=1e-5)


# ---------------------------------------------------------------------------
# Mục 04 — Leakage do early stopping và chọn siêu tham số
# ---------------------------------------------------------------------------


def test_muc04_outer_val_labels_never_affect_fit_or_predictions(tmp_path: Path) -> None:
    """Đổi nhãn outer val không được đổi best_iter, Optuna params hay dự báo của fold đó."""
    horizon = 5
    n_days = 70
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=6, n_days=n_days, seed=21
    )
    fold_splits = _make_expanding_splits([55, 60], horizon=horizon)
    ev = M5HierarchyMatrixEvaluator(sales_df)
    spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)

    # Mutate ONLY outer val of fold 1 (days 60..64). Both fold 0 and fold 1 must stay invariant!
    # Also mutate outer val of fold 0 (days 55..59): fold 0 itself must stay invariant!
    sales_mut_f1 = sales_mat.copy()
    sales_mut_f1[:, 60:65] = 500.0
    sales_mut_f0 = sales_mat.copy()
    sales_mut_f0[:, 55:60] = 500.0

    # --- E01 ---
    cfg_e01 = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": horizon},
        "baseline": {
            "tier2_lightgbm_tweedie": {
                "n_estimators": 20,
                "early_stopping_rounds": 5,
                "num_leaves": 7,
                "min_child_samples": 5,
                "learning_rate": 0.1,
                "n_jobs": 1,
            }
        },
    }
    e01_a = run_e01_lightgbm_baseline(
        sales_mat,
        price_mat,
        E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols),
        ev,
        fold_splits,
        cfg_e01,
        M5Paths.from_root(tmp_path / "e01_a"),
        log_to_csv=False,
    )
    e01_b = run_e01_lightgbm_baseline(
        sales_mut_f1,
        price_mat,
        E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols),
        ev,
        fold_splits,
        cfg_e01,
        M5Paths.from_root(tmp_path / "e01_b"),
        log_to_csv=False,
    )
    e01_c = run_e01_lightgbm_baseline(
        sales_mut_f0,
        price_mat,
        E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols),
        ev,
        fold_splits[:1],
        cfg_e01,
        M5Paths.from_root(tmp_path / "e01_c"),
        log_to_csv=False,
    )
    assert e01_a["fold_best_iterations"] == e01_b["fold_best_iterations"]
    np.testing.assert_array_equal(np.load(e01_a["oof_path"]), np.load(e01_b["oof_path"]))
    assert e01_a["fold_best_iterations"][0] == e01_c["fold_best_iterations"][0]
    np.testing.assert_array_equal(np.load(e01_a["oof_path"])[0], np.load(e01_c["oof_path"])[0])

    # --- LightGBM (E02-E06b) ---
    base_cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": horizon},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "catboost": {
                "iterations": 20,
                "early_stopping_rounds": 5,
                "depth": 3,
                "learning_rate": 0.1,
                "prefer_gpu": False,
                "loss_function": "RMSE",
            },
            "xgboost": {
                "n_estimators": 20,
                "early_stopping_rounds": 5,
                "max_depth": 3,
                "min_child_weight": 1.0,
                "learning_rate": 0.1,
                "prefer_gpu": False,
                "chunk_rows": 1000,
            },
            "optuna": {
                "n_trials": 3,
                "search_folds": [1],
                "search_n_estimators": 10,
                "search_early_stopping_rounds": 4,
                "final_n_estimators": 15,
                "final_early_stopping_rounds": 5,
                "space": {
                    "learning_rate": [0.05, 0.2],
                    "num_leaves": [4, 10],
                    "min_child_samples": [5, 15],
                    "colsample_bytree": [0.7, 1.0],
                    "subsample": [0.7, 1.0],
                    "subsample_freq": [0, 1],
                    "reg_alpha": [1e-3, 1.0],
                    "reg_lambda": [1e-3, 1.0],
                },
            },
        },
    }
    lgb_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 5,
        "n_jobs": 1,
    }
    store_a = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols)
    store_b = Stage4FeatureStore(sales_df, cal_df, sales_mut_f1, price_mat, day_cols)
    store_c = Stage4FeatureStore(sales_df, cal_df, sales_mut_f0, price_mat, day_cols)

    lgb_a = run_lgbm_experiment(
        "E03", "h", "lightgbm_tweedie", spec, lgb_params, 20, 5,
        store_a, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "lgb_a"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    lgb_b = run_lgbm_experiment(
        "E03", "h", "lightgbm_tweedie", spec, lgb_params, 20, 5,
        store_b, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "lgb_b"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    assert lgb_a["fold_best_iterations"] == lgb_b["fold_best_iterations"]
    np.testing.assert_array_equal(np.load(lgb_a["oof_path"]), np.load(lgb_b["oof_path"]))

    # --- CatBoost (E07) ---
    pytest.importorskip("catboost")
    cb_a = run_catboost_experiment(
        "E07", "h", spec, "tweedie", 1.1,
        store_a, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "cb_a"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    cb_b = run_catboost_experiment(
        "E07", "h", spec, "tweedie", 1.1,
        store_b, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "cb_b"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    assert cb_a["fold_best_iterations"] == cb_b["fold_best_iterations"]
    np.testing.assert_array_equal(np.load(cb_a["oof_path"]), np.load(cb_b["oof_path"]))

    # --- XGBoost (E08/E11/E11-DIR) ---
    pytest.importorskip("xgboost")
    xgb_a = run_xgboost_experiment(
        "E08", "h", spec, "tweedie", 1.1,
        store_a, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "xgb_a"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    xgb_b = run_xgboost_experiment(
        "E08", "h", spec, "tweedie", 1.1,
        store_b, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "xgb_b"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    assert xgb_a["fold_best_iterations"] == xgb_b["fold_best_iterations"]
    np.testing.assert_array_equal(np.load(xgb_a["oof_path"]), np.load(xgb_b["oof_path"]))

    # --- Optuna (E09): fold 1 (kể cả val của fold 0 dùng trong search_folds=[1])
    # tuyệt đối không được tác động ngược về params, best_iter hay dự báo của fold 0. ---
    pytest.importorskip("optuna")
    opt_a = run_optuna_lgbm_experiment(
        "E09", "h", spec, lgb_params,
        store_a, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "opt_a"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    opt_c = run_optuna_lgbm_experiment(
        "E09", "h", spec, lgb_params,
        store_c, ev, fold_splits, base_cfg, M5Paths.from_root(tmp_path / "opt_c"),
        reference_wrmsse=1.0, save_models=False, log_to_csv=False,
    )
    assert opt_a["fold_best_iterations"][0] == opt_c["fold_best_iterations"][0]
    np.testing.assert_array_equal(np.load(opt_a["oof_path"])[0], np.load(opt_c["oof_path"])[0])
    study_a = json.loads(Path(opt_a["optuna_study_path"]).read_text(encoding="utf-8"))
    study_c = json.loads(Path(opt_c["optuna_study_path"]).read_text(encoding="utf-8"))
    assert study_a["fold_best_params"][0] == study_c["fold_best_params"][0]


# ---------------------------------------------------------------------------
# Mục 13 — Baseline và lựa chọn mô hình tốt nhất
# ---------------------------------------------------------------------------


def _setup_minimal_stage4_workspace(
    tmp_path: Path,
    *,
    with_e01: bool = True,
    e01_score: float = 0.90,
) -> tuple[M5Paths, dict[str, object], np.ndarray, list[dict[str, object]]]:
    horizon = 5
    n_days = 65
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=n_days, seed=99
    )
    ws = tmp_path / "ws"
    paths = M5Paths.from_root(ws)
    paths.raw_data_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_data_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    cal_df.to_csv(paths.raw_data_dir / "calendar.csv", index=False)
    sales_full = sales_df.copy()
    for i, d_col in enumerate(day_cols):
        sales_full[d_col] = sales_mat[:, i]
    sales_full.to_csv(paths.raw_data_dir / "sales_train_validation.csv", index=False)

    prices_rows = []
    uniq_wks = sorted(cal_df.loc[cal_df["d"].isin(day_cols), "wm_yr_wk"].unique().tolist())
    for r_i, row in sales_df.iterrows():
        for wk in uniq_wks:
            prices_rows.append(
                {
                    "store_id": row["store_id"],
                    "item_id": row["item_id"],
                    "wm_yr_wk": int(wk),
                    "sell_price": float(price_mat[r_i, 0]),
                }
            )
    pd.DataFrame(prices_rows).to_csv(paths.raw_data_dir / "sell_prices.csv", index=False)
    # Placeholder trống thỏa kiểm tra tồn tại file của load_stage2_raw_tables (không đọc).
    (paths.raw_data_dir / "sales_train_evaluation.csv").write_text("", encoding="utf-8")
    (paths.raw_data_dir / "sample_submission.csv").write_text("id\n", encoding="utf-8")

    fold_splits = _make_expanding_splits([55, 60], horizon=horizon)
    folds_rows = []
    for sp in fold_splits:
        f_id = int(sp["fold"])
        for d in sp["train_days"]:
            folds_rows.append({"fold": f_id, "split": "train", "d_num": int(d), "d": f"d_{int(d)}"})
        for d in sp["val_days"]:
            folds_rows.append({"fold": f_id, "split": "val", "d_num": int(d), "d": f"d_{int(d)}"})
    pd.DataFrame(folds_rows).to_csv(paths.processed_data_dir / "folds.csv", index=False)

    cfg = {
        "project": {"seed": 42},
        "data": {"valid_end_day": n_days},
        "cv": {"weight_window_days": horizon, "folds_filename": "folds.csv", "embargo_days": 0},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "lgbm_ablation": {"n_estimators": 4, "early_stopping_rounds": 2},
            "e06_variants": [
                {
                    "exp_id": "E06a",
                    "objective": "tweedie",
                    "tweedie_variance_power": 1.2,
                    "label": "Tweedie p=1.2",
                }
            ],
            "ensemble": {
                "candidate_exp_ids": ["E05", "E08"],
                "n_random_starts": 2,
                "max_opt_iter": 20,
                "check_reconciliation": False,
            },
        },
    }
    if with_e01:
        _write_fake_e01(
            paths,
            sales_mat,
            fold_splits,
            val_wrmsse_mean=e01_score,
            cv_protocol_version=train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
        )
        _stamp_v4_mock_context_fingerprints(paths, cfg)
    return paths, cfg, sales_mat, fold_splits


def _stamp_v4_mock_context_fingerprints(
    paths: M5Paths,
    config: dict[str, Any],
    *,
    sync_e01_scores: bool = False,
) -> None:
    """Gắn đúng bộ fingerprint ngữ cảnh v4 cho các metadata mock trong test cũ."""
    from m5_forecasting.dataset import (
        load_stage2_raw_tables,
        validate_locked_folds_frame,
    )
    from m5_forecasting.temporal_integrity import (
        STAGE4_SELECTION_PROTOCOL_VERSION,
        DatasetFingerprintCache,
    )

    cfg = train_mod._resolve_stage4_config(config, paths)
    data_cfg = cfg.get("data", {})
    cv_cfg = cfg.get("cv", {})
    s4_cfg = cfg.get("stage4", {})
    feat_cfg = s4_cfg.get("features", {})
    valid_end_day = int(data_cfg.get("valid_end_day", 1913))
    weight_window_days = int(cv_cfg.get("weight_window_days", 28))
    embargo_days = int(cv_cfg.get("embargo_days", 0))
    seed = int(cfg.get("project", {}).get("seed", 42))

    cal_df, prices_df, sales_df = load_stage2_raw_tables(
        paths.raw_data_dir, valid_end_day=valid_end_day
    )
    day_cols, d_nums = train_mod._extract_sorted_day_columns(
        sales_df, valid_end_day=valid_end_day
    )
    sales_mat = sales_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = train_mod.build_price_matrix(sales_df, cal_df, prices_df, day_cols)
    folds_df = pd.read_csv(
        paths.processed_data_dir / str(cv_cfg.get("folds_filename", "folds.csv"))
    )
    validate_locked_folds_frame(folds_df, valid_end_day=valid_end_day)
    day_to_col = {int(d): i for i, d in enumerate(d_nums)}
    fold_splits = train_mod._extract_fold_splits(folds_df, day_to_col)
    fp_cache = DatasetFingerprintCache(
        sales_df,
        sales_mat,
        price_mat,
        fold_splits,
        d_nums=d_nums,
        calendar_df=cal_df,
        day_cols=day_cols,
    )

    store_feat_cfg = {
        "lags": list(int(x) for x in feat_cfg.get("lags", train_mod.DEFAULT_LAGS)),
        "min_lag": int(feat_cfg.get("min_lag", train_mod.M5_FORECAST_HORIZON)),
        "rolling_windows": list(
            int(w) for w in feat_cfg.get("rolling_windows", train_mod.DEFAULT_ROLLING_WINDOWS)
        ),
        "te_smoothing": float(feat_cfg.get("te_smoothing", 10.0)),
        "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
    }
    ab_cfg = dict(s4_cfg.get("lgbm_ablation", {}))
    ab_n_est = int(ab_cfg.get("n_estimators", 200))
    ab_es = int(ab_cfg.get("early_stopping_rounds", 50))
    ab_sub, ab_sf = train_mod._resolve_lgb_bagging_params(ab_cfg)
    base_lgb_params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": float(ab_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(ab_cfg.get("num_leaves", 63)),
        "min_child_samples": int(ab_cfg.get("min_child_samples", 50)),
        "subsample": ab_sub,
        "subsample_freq": ab_sf,
        "colsample_bytree": float(ab_cfg.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": bool(ab_cfg.get("deterministic", True)),
        "force_col_wise": bool(ab_cfg.get("force_col_wise", True)),
        "n_jobs": int(ab_cfg.get("n_jobs", -1)),
    }
    e02_spec = train_mod.Stage4FeatureSpec(filter_structural_zeros=True)
    e03_spec = train_mod.Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    e04_spec = train_mod.Stage4FeatureSpec(
        filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
    )
    df_cfg = s4_cfg.get("downstream_features") or {}
    downstream_use_loo_te = df_cfg["use_loo_te"] if "use_loo_te" in df_cfg else True
    e05_spec = train_mod.Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_loo_te=downstream_use_loo_te,
        use_price_snap_interactions=True,
    )
    downstream_spec = e05_spec
    ds_loss_cfg = s4_cfg.get("downstream_loss", {})
    downstream_obj = str(ds_loss_cfg.get("objective", "tweedie"))
    downstream_tp = (
        float(ds_loss_cfg.get("tweedie_variance_power", 1.1))
        if downstream_obj == "tweedie"
        else None
    )
    downstream_lgb_base = dict(base_lgb_params)
    downstream_lgb_base["objective"] = downstream_obj
    if downstream_tp is not None:
        downstream_lgb_base["tweedie_variance_power"] = downstream_tp
    else:
        downstream_lgb_base.pop("tweedie_variance_power", None)

    e11_e13_sec = s4_cfg.get("e11_e13", {})
    ens_sec = s4_cfg.get("ensemble", {})
    cand_ids_cfg = list(ens_sec.get("candidate_exp_ids", ["E05", "E08"]))

    def _ctx_for(
        eid: str,
        mname: str,
        *,
        spec: Any = None,
        mcfg: dict[str, Any] | None = None,
        deps: dict[str, str] | None = None,
        cands: list[str] | None = None,
        past: bool = False,
        rec: bool = False,
        ens: bool = False,
        l9w: bool = False,
    ) -> dict[str, str]:
        pv: dict[str, Any] = {
            "metric_version": train_mod.WRMSSE_METRIC_VERSION,
            "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": train_mod.STRUCTURAL_ZERO_RULE_VERSION,
            "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
            **train_mod._feature_impl_versions_for_spec(spec),
        }
        if rec:
            pv["reconciliation_version"] = train_mod.RECONCILIATION_VERSION
        if ens:
            pv["ensemble_selection_version"] = train_mod.ENSEMBLE_SELECTION_VERSION
        if l9w:
            pv["l9_weight_window_version"] = train_mod.L9_WEIGHT_WINDOW_VERSION
        return fp_cache.experiment_context_fingerprints(
            exp_id=eid,
            model_name=mname,
            protocol_versions=pv,
            feature_spec=spec,
            feature_config=store_feat_cfg if spec is not None else None,
            model_config=mcfg,
            seed=seed,
            weight_window_days=weight_window_days,
            embargo_days=embargo_days,
            dependency_fingerprints=deps,
            candidate_names=cands,
            uses_past_fold_selection=past,
        )

    e06_map: dict[str, dict[str, Any]] = {}
    for var in s4_cfg.get("e06_variants", []):
        vid = str(var["exp_id"])
        vp = dict(base_lgb_params)
        vp["objective"] = str(var["objective"])
        if var.get("tweedie_variance_power") is not None:
            vp["tweedie_variance_power"] = float(var["tweedie_variance_power"])
        else:
            vp.pop("tweedie_variance_power", None)
        e06_map[vid] = vp

    ab_mcfg = {
        "lgb_params": base_lgb_params,
        "n_estimators": ab_n_est,
        "early_stopping_rounds": ab_es,
    }
    for mp in sorted(paths.models_dir.glob("*_meta.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        eid = str(d.get("exp_id", ""))
        mname = str(d.get("model_name", ""))
        if not eid or eid == "E00":
            continue
        if eid == "E01":
            e01_lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
            e01_params, e01_n_est, e01_es = train_mod._build_lgb_train_params(e01_lgb_cfg)
            e01_mname = str(e01_lgb_cfg.get("model_name", "lightgbm_tweedie"))
            e01_seed = int(e01_params.get("random_state", seed))
            e01_ctx = fp_cache.experiment_context_fingerprints(
                exp_id="E01",
                model_name=e01_mname,
                protocol_versions={
                    "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                    "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
                    "structural_zero_version": "disabled",
                },
                feature_config={"feature_names": list(train_mod.E01_FEATURE_NAMES)},
                model_config={
                    "lgb_params": e01_params,
                    "n_estimators": e01_n_est,
                    "early_stopping_rounds": e01_es,
                },
                seed=e01_seed,
                weight_window_days=weight_window_days,
                embargo_days=embargo_days,
                uses_past_fold_selection=False,
                include_weight_window_in_fit=False,
            )
            d["context_fingerprint_version"] = train_mod.CONTEXT_FINGERPRINT_VERSION
            d["lgb_params"] = e01_params
            d.update(e01_ctx)
            if d.get("oof_sha256") is not None:
                d["cache_artifact_contract_version"] = train_mod.CACHE_ARTIFACT_CONTRACT_VERSION
                if not d.get("model_files"):
                    e01_mfiles: list[str] = []
                    e01_mshas: list[str] = []
                    for sp in fold_splits:
                        f_id = int(sp["fold"])
                        mf = mp.parent / f"e01_{e01_mname}_fold_{f_id}.txt"
                        if not mf.is_file() or mf.stat().st_size <= 0:
                            mf.write_text(f"dummy_e01_model_fold_{f_id}", encoding="utf-8")
                        e01_mfiles.append(mf.name)
                        e01_mshas.append(compute_file_sha256(mf))
                    d["save_models"] = True
                    d["model_files"] = e01_mfiles
                    d["model_files_sha256"] = e01_mshas
            if sync_e01_scores:
                oof_p = train_mod._resolve_artifact_path(d.get("oof_path"), mp.parent)
                if oof_p is not None and oof_p.is_file():
                    ev = M5HierarchyMatrixEvaluator(sales_df)
                    oof_arr = np.load(oof_p, allow_pickle=False)
                    mean_v, std_v, f_scores, f_levels = train_mod._rescore_e01_details_from_oof(
                        oof_arr, ev, sales_mat, price_mat, fold_splits, weight_window_days, mp
                    )
                    d["val_wrmsse_mean"] = mean_v
                    d["val_wrmsse_std"] = std_v
                    d["fold_wrmsse"] = f_scores
                    d["fold_level_wrmsse"] = f_levels
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")
            continue
        if "fold_wrmsse" not in d and "val_wrmsse_mean" in d:
            d["fold_wrmsse"] = [float(d["val_wrmsse_mean"])] * len(fold_splits)
        ctx: dict[str, str] | None = None
        if eid == "E02":
            ctx = _ctx_for(eid, mname, spec=e02_spec, mcfg=ab_mcfg)
        elif eid == "E03":
            ctx = _ctx_for(eid, mname, spec=e03_spec, mcfg=ab_mcfg)
        elif eid == "E04":
            ctx = _ctx_for(eid, mname, spec=e04_spec, mcfg=ab_mcfg)
        elif eid == "E05":
            ctx = _ctx_for(eid, mname, spec=e05_spec, mcfg=ab_mcfg)
        elif eid in e06_map:
            ctx = _ctx_for(
                eid,
                mname,
                spec=downstream_spec,
                mcfg={
                    "lgb_params": e06_map[eid],
                    "n_estimators": ab_n_est,
                    "early_stopping_rounds": ab_es,
                },
            )
        elif eid == "E07":
            ctx = _ctx_for(
                eid,
                mname,
                spec=downstream_spec,
                mcfg={
                    "catboost_cfg": dict(s4_cfg.get("catboost", {})),
                    "objective_name": downstream_obj,
                    "tweedie_power": downstream_tp,
                },
            )
        elif eid == "E08":
            ctx = _ctx_for(
                eid,
                mname,
                spec=downstream_spec,
                mcfg={
                    "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                    "objective_name": downstream_obj,
                    "tweedie_power": downstream_tp,
                },
            )
        elif eid == "E09":
            ctx = _ctx_for(
                eid,
                mname,
                spec=downstream_spec,
                mcfg={
                    "base_lgb_params": downstream_lgb_base,
                    "optuna_cfg": dict(s4_cfg.get("optuna", {})),
                },
            )
        elif eid == "E10":
            ctx = _ctx_for(
                eid,
                mname,
                mcfg={
                    "ensemble_cfg": {
                        "n_random_starts": int(ens_sec.get("n_random_starts", 40)),
                        "max_opt_iter": int(ens_sec.get("max_opt_iter", 200)),
                        "check_reconciliation": bool(ens_sec.get("check_reconciliation", True)),
                        "calibration_bounds": list(ens_sec.get("calibration_bounds", [0.90, 1.10])),
                    },
                    "candidate_exp_ids": cand_ids_cfg,
                },
                deps=d.get("input_oof_fingerprints"),
                cands=d.get("candidate_names"),
                past=True,
                rec=True,
                ens=True,
            )
        elif eid == "E12":
            ctx = _ctx_for(
                eid,
                mname,
                mcfg={
                    "l9_dataset": dict(e11_e13_sec.get("l9_dataset", {})),
                    "l9_lgbm": train_mod._canonicalize_lgb_bagging_cfg(
                        e11_e13_sec.get("l9_lgbm")
                    ),
                    "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
                },
                deps=d.get("input_oof_fingerprints"),
                past=True,
                rec=True,
                ens=True,
                l9w=True,
            )
        elif eid == "E13":
            ctx = _ctx_for(
                eid,
                mname,
                mcfg={
                    "l9_dataset": dict(e11_e13_sec.get("l9_dataset", {})),
                    "e13_mlp": dict(e11_e13_sec.get("e13_mlp", {})),
                    "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
                },
                deps=d.get("input_oof_fingerprints"),
                past=True,
                rec=True,
                ens=True,
                l9w=True,
            )
        if ctx is not None:
            d["context_fingerprint_version"] = train_mod.CONTEXT_FINGERPRINT_VERSION
            d["cache_artifact_contract_version"] = train_mod.CACHE_ARTIFACT_CONTRACT_VERSION
            if eid in {"E10", "E12"}:
                d.setdefault("save_models", False)
                if eid == "E12":
                    d.setdefault("model_files", [])
            elif not d.get("model_files"):
                ext = (
                    ".cbm"
                    if eid == "E07"
                    else (
                        ".ubj"
                        if eid in {"E08", "E11", "E11-DIR"}
                        else (".pt" if eid == "E13" else ".txt")
                    )
                )
                slug = train_mod._exp_id_slug(eid)
                mfiles: list[str] = []
                mshas: list[str] = []
                for sp in fold_splits:
                    f_id = int(sp["fold"])
                    mf = mp.parent / f"{slug}_{mname}_fold_{f_id}{ext}"
                    if not mf.is_file() or mf.stat().st_size <= 0:
                        mf.write_text(f"dummy_{slug}_model_fold_{f_id}", encoding="utf-8")
                    mfiles.append(mf.name)
                    mshas.append(compute_file_sha256(mf))
                d["save_models"] = True
                d["model_files"] = mfiles
                d["model_files_sha256"] = mshas
            if eid == "E09" and not d.get("optuna_study_path"):
                study_p = mp.parent / "e09_optuna_study.json"
                if not study_p.is_file():
                    study_p.write_text(
                        json.dumps({"exp_id": "E09", "n_trials": 1, "best_params": {}}),
                        encoding="utf-8",
                    )
                d["optuna_study_path"] = study_p.name
                d["optuna_study_sha256"] = compute_file_sha256(study_p)
            d.update(ctx)
            mp.write_text(json.dumps(d, indent=2), encoding="utf-8")


def test_muc13_missing_e01_baseline_raises_and_rejects_inf_ref(tmp_path: Path) -> None:
    """Thiếu E01 phải ném FileNotFoundError; reference_wrmsse=inf phải ném ValueError."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(tmp_path, with_e01=False)
    with pytest.raises(FileNotFoundError, match="E01"):
        run_stage4_suite(config=cfg, paths=paths, experiments=["E02"])

    sales_df, cal_df, _, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=65, seed=99
    )
    ev = M5HierarchyMatrixEvaluator(sales_df)
    store = Stage4FeatureStore(sales_df, cal_df, sales_mat, price_mat, day_cols)
    with pytest.raises(ValueError, match="finite"):
        run_lgbm_experiment(
            "E02", "h", "lightgbm_tweedie", Stage4FeatureSpec(filter_structural_zeros=True),
            {"objective": "tweedie", "tweedie_variance_power": 1.1, "n_jobs": 1},
            4, 2, store, ev, fold_splits, cfg, paths,
            reference_wrmsse=float("inf"), save_models=False, log_to_csv=False,
        )
    oof_zero = np.zeros((len(fold_splits), 4, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        run_e10_oof_blend_and_reconciliation(
            {"A": oof_zero}, sales_df, sales_mat, price_mat, ev, fold_splits, cfg, paths,
            best_single_wrmsse=float("inf"), log_to_csv=False,
        )
    with pytest.raises(ValueError, match="finite"):
        run_e12_l9_reconciliation(
            oof_zero, sales_df, cal_df, sales_mat, price_mat, day_cols, ev, fold_splits,
            cfg, paths, reference_wrmsse=float("inf"), log_to_csv=False,
        )


def test_muc13_e10_missing_candidate_e13_missing_e12_and_best_single_updates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E10 không bỏ âm thầm ứng viên; E13 đòi E12; E11/E11-DIR cập nhật best_single_wrmsse."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path, with_e01=True, e01_score=0.90
    )
    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])

    def _write_cached(
        exp_id: str,
        model_name: str,
        score: float,
        meta_filename: str | None = None,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        slug = train_mod._exp_id_slug(exp_id)
        oof_p = paths.models_dir / f"oof_{slug}_{model_name}.npy"
        np.save(oof_p, np.full((n_folds, n_series, horizon), 1.5, dtype=np.float32))
        ext = (
            ".cbm"
            if exp_id == "E07"
            else (
                ".ubj"
                if exp_id in {"E08", "E11", "E11-DIR"}
                else (".pt" if exp_id == "E13" else ".txt")
            )
        )
        mfiles: list[str] = []
        mshas: list[str] = []
        for sp in fold_splits:
            f_id = int(sp["fold"])
            mf = paths.models_dir / f"{slug}_{model_name}_fold_{f_id}{ext}"
            mf.write_text(f"dummy_{slug}_model_fold_{f_id}", encoding="utf-8")
            mfiles.append(mf.name)
            mshas.append(compute_file_sha256(mf))
        meta_p = paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
        payload: dict[str, object] = {
            "exp_id": exp_id,
            "model_name": model_name,
            "val_wrmsse_mean": score,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [score] * n_folds,
            "decision": "keep",
            "metric_version": train_mod.WRMSSE_METRIC_VERSION,
            "structural_zero_version": train_mod.STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
            "cache_artifact_contract_version": train_mod.CACHE_ARTIFACT_CONTRACT_VERSION,
            "context_fingerprint_version": train_mod.CONTEXT_FINGERPRINT_VERSION,
            "save_models": True,
            "model_files": mfiles,
            "model_files_sha256": mshas,
            "oof_path": oof_p.name,
            "oof_sha256": compute_file_sha256(oof_p),
        }
        if exp_id == "E09":
            study_p = paths.models_dir / "e09_optuna_study.json"
            study_p.write_text(
                json.dumps({"exp_id": "E09", "n_trials": 1, "best_params": {}}),
                encoding="utf-8",
            )
            payload["optuna_study_path"] = study_p.name
            payload["optuna_study_sha256"] = compute_file_sha256(study_p)
        if extra:
            payload.update(extra)
        meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # Cache E02..E08 với E08 = 0.70; thiếu E05 -> E10 phải ném lỗi nêu rõ E05.
    for eid, mname, sc in [
        ("E02", "lightgbm_tweedie", 0.85),
        ("E03", "lightgbm_tweedie", 0.80),
        ("E04", "lightgbm_tweedie", 0.82),
        ("E06a", "lightgbm_tweedie_12", 0.79),
        ("E07", "catboost", 0.78),
        ("E08", "xgboost", 0.70),
    ]:
        _write_cached(eid, mname, sc)
    _stamp_v4_mock_context_fingerprints(paths, cfg)
    with pytest.raises(FileNotFoundError, match="E05"):
        run_stage4_suite(config=cfg, paths=paths, experiments=["E10"])

    # Thiếu E12 -> E13 phải ném lỗi nêu rõ E12 (không âm thầm đổi baseline sang E08).
    with pytest.raises(FileNotFoundError, match="E12"):
        run_stage4_suite(config=cfg, paths=paths, experiments=["E13"])

    # Bổ sung E05 và E09; kiểm tra E11 và E11-DIR cập nhật best_single_wrmsse + best_single_exp_id.
    _write_cached("E05", "lightgbm_tweedie", 0.75)
    _write_cached("E09", "lightgbm_tuned", 0.72)
    _stamp_v4_mock_context_fingerprints(paths, cfg)

    def _stub_xgb(
        exp_id: str,
        model_name: str = "xgboost",
        reference_wrmsse: float = 0.0,
        reference_exp_id: str | None = None,
        context_fingerprints: dict[str, str] | None = None,
        **_kwargs: object,
    ) -> dict[str, object]:
        sc = 0.65 if exp_id == "E11" else 0.60
        return _write_cached(
            exp_id,
            model_name,
            sc,
            extra={
                "reference_wrmsse": reference_wrmsse,
                "reference_exp_id": reference_exp_id,
                **(context_fingerprints or {}),
            },
        )

    monkeypatch.setattr(train_mod, "run_xgboost_experiment", _stub_xgb)

    out_e11 = run_stage4_suite(config=cfg, paths=paths, experiments=["E11"])
    assert out_e11["best_single_wrmsse"] == pytest.approx(0.65)
    assert out_e11["best_single_exp_id"] == "E11"

    out_e11dir = run_stage4_suite(config=cfg, paths=paths, experiments=["E11-DIR"])
    assert out_e11dir["best_single_wrmsse"] == pytest.approx(0.60)
    assert out_e11dir["best_single_exp_id"] == "E11-DIR"


# ---------------------------------------------------------------------------
# Versioning v3 & Bảo vệ artifact v1, v2
# ---------------------------------------------------------------------------


def test_v3_versioning_protects_v1_v2_and_rejects_legacy_cache(tmp_path: Path) -> None:
    """Config mặc định trỏ v4; v1/v2/v3 bất biến; cache thiếu cv_protocol_version bị từ chối."""
    repo_paths = M5Paths.from_root(REPO_ROOT)
    expected_m = (REPO_ROOT / "models" / "v4_temporal_selection_clean").resolve()
    expected_r = (REPO_ROOT / "reports" / "v4_temporal_selection_clean").resolve()
    expected_f = (REPO_ROOT / "reports" / "v4_temporal_selection_clean" / "figures").resolve()

    cfg_s3 = _resolve_stage3_config(None, repo_paths)
    p_s3 = _apply_config_paths(repo_paths, cfg_s3, explicit_override=None)
    assert p_s3.models_dir.resolve() == expected_m
    assert p_s3.reports_dir.resolve() == expected_r
    assert p_s3.figures_dir.resolve() == expected_f

    cfg_s4 = _resolve_stage4_config(None, repo_paths)
    p_s4 = _apply_config_paths(repo_paths, cfg_s4, explicit_override=None)
    assert p_s4.models_dir.resolve() == expected_m

    # Kiểm tra sentinel v1, v2 và v3 không bị ghi đè.
    ws = tmp_path / "ws_v4"
    (ws / "configs").mkdir(parents=True)
    for fname in ("base.yaml", "cv_temporal.yaml", "baseline.yaml", "local.yaml", "stage4.yaml"):
        src = REPO_ROOT / "configs" / fname
        if src.is_file():
            shutil.copy2(src, ws / "configs" / fname)
    v1_m = ws / "models"
    v2_m = ws / "models" / "v2_m5_guide_wrmsse"
    v3_m = ws / "models" / "v3_temporal_cv_clean"
    v1_m.mkdir(parents=True)
    v2_m.mkdir(parents=True)
    v3_m.mkdir(parents=True)
    (v1_m / "sentinel.txt").write_text("v1", encoding="utf-8")
    (v2_m / "sentinel.txt").write_text("v2", encoding="utf-8")
    (v3_m / "sentinel.txt").write_text("v3", encoding="utf-8")

    ws_paths = M5Paths.from_root(ws)
    resolved_ws = _apply_config_paths(ws_paths, _resolve_stage3_config(None, ws_paths))
    assert (
        resolved_ws.models_dir.resolve()
        == (ws / "models" / "v4_temporal_selection_clean").resolve()
    )
    assert (v1_m / "sentinel.txt").read_text(encoding="utf-8") == "v1"
    assert (v2_m / "sentinel.txt").read_text(encoding="utf-8") == "v2"
    assert (v3_m / "sentinel.txt").read_text(encoding="utf-8") == "v3"

    # Metadata v2 (thiếu cv_protocol_version) bị từ chối khi require_cv_protocol_version=True.
    oof_p = v2_m / "oof_e08_xgboost.npy"
    np.save(oof_p, np.zeros((1, 2, 2), dtype=np.float32))
    meta_p = v2_m / "e08_xgboost_meta.json"
    meta_p.write_text(
        json.dumps(
            {
                "exp_id": "E08",
                "metric_version": train_mod.WRMSSE_METRIC_VERSION,
                "structural_zero_version": train_mod.STRUCTURAL_ZERO_RULE_VERSION,
                "oof_path": oof_p.name,
                "oof_sha256": compute_file_sha256(oof_p),
            }
        ),
        encoding="utf-8",
    )
    assert (
        _try_load_cached_meta(
            meta_p,
            require_oof_fingerprint=True,
            require_cv_protocol_version=True,
        )
        is None
    )


# ---------------------------------------------------------------------------
# Edge cases & bổ sung phúc tra độc lập (Mục 02, 04, 13)
# ---------------------------------------------------------------------------


def test_muc02_overlapping_folds_and_inner_val_split_boundaries(tmp_path: Path) -> None:
    """Fold chồng lấn (`end_val[0] > end_train[1]`) rơi về mặc định; `train <= horizon` báo lỗi."""
    with pytest.raises(ValueError, match="strictly greater"):
        train_mod._split_outer_train_inner_val(np.arange(5, dtype=np.int64), horizon=5)
    with pytest.raises(ValueError, match="horizon must be >= 1"):
        train_mod._split_outer_train_inner_val(np.arange(10, dtype=np.int64), horizon=0)

    # Fold 0: train [0..19], val [20..24] (end_val=24).
    # Fold 1: train [0..22], val [23..27] (end_train=22 < end_val[0]=24 -> chồng lấn!).
    sales_df, _, _, _, _ = _make_synthetic_panel(n_series=2, n_days=30, seed=11)
    sales_df["dept_id"] = "FOODS_1"
    sales_df["cat_id"] = "FOODS"
    sales_df["store_id"] = "CA_1"
    sales_df["state_id"] = "CA"
    ev = M5HierarchyMatrixEvaluator(sales_df)
    overlap_splits = _make_expanding_splits([20, 23], horizon=5)
    sales_mat = np.full((2, 30), 10.0, dtype=np.float32)
    sales_mat[:, 20:25] = 15.0
    price_mat = np.full((2, 30), 2.0, dtype=np.float32)

    # L9 reconcile: cả fold 0 và fold 1 đều không có fold quá khứ hợp lệ -> lambda == [0.0, 0.0].
    base_oof = np.full((2, 2, 5), 10.0, dtype=np.float64)
    l9_pred = np.full((2, 1, 5), 24.0, dtype=np.float64)
    _, lams = nested_lofo_l9_reconcile(
        base_oof,
        l9_pred,
        np.array([0, 0], dtype=np.int64),
        sales_mat,
        price_mat,
        ev,
        overlap_splits,
        lam_grid=[0.0, 0.5, 1.0],
        weight_window_days=5,
    )
    assert lams == [0.0, 0.0]

    # E10: cả fold 0 và fold 1 đều không có fold quá khứ hợp lệ -> trọng số đều [0.5, 0.5].
    cfg = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": 5},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "ensemble": {
                "n_random_starts": 5,
                "max_opt_iter": 50,
                "check_reconciliation": True,
                "calibration_bounds": [0.9, 1.1],
            }
        },
    }
    res = run_e10_oof_blend_and_reconciliation(
        {
            "A": np.full((2, 2, 5), 10.0, dtype=np.float32),
            "B": np.full((2, 2, 5), 15.0, dtype=np.float32),
        },
        sales_df,
        sales_mat,
        price_mat,
        ev,
        overlap_splits,
        cfg,
        M5Paths.from_root(tmp_path / "e10_overlap"),
        best_single_wrmsse=1.0,
        log_to_csv=False,
    )
    assert res["eligible_past_folds_per_fold"] == [[], []]
    assert res["lofo_weights_per_fold"] == [[0.5, 0.5], [0.5, 0.5]]
    assert res["reconciliation_applied_per_fold"] == [False, False]


def test_muc04_e12_end_to_end_outer_val_invariance_and_e01_inf_ref(tmp_path: Path) -> None:
    """E12 raw L9 & fold 0 reconciled bất biến khi sửa nhãn outer val; E01 chặn e00_ref=+inf."""
    horizon = 5
    n_days = 70
    sales_df, cal_df, sales_mat, price_mat, day_cols = _make_synthetic_panel(
        n_series=4, n_days=n_days, seed=31
    )
    fold_splits = _make_expanding_splits([55, 60], horizon=horizon)
    ev = M5HierarchyMatrixEvaluator(sales_df)

    # E01 phải từ chối e00_val_wrmsse_mean = +inf.
    with pytest.raises(ValueError, match="finite"):
        run_e01_lightgbm_baseline(
            sales_mat,
            price_mat,
            E01FeatureBuilder(sales_df, cal_df, price_mat, day_cols),
            ev,
            fold_splits,
            {"project": {"seed": 42}, "cv": {"weight_window_days": horizon}},
            M5Paths.from_root(tmp_path / "e01_inf"),
            e00_val_wrmsse_mean=float("inf"),
            log_to_csv=False,
        )

    # E12: sửa nhãn outer val fold 1 (60..64) lên 500.0 -> raw L9 cả 2 fold và reconciled fold 0
    # phải bất biến tuyệt đối.
    base_oof = np.full((2, 4, horizon), 2.5, dtype=np.float32)
    sales_mut_f1 = sales_mat.copy()
    sales_mut_f1[:, 60:65] = 500.0
    cfg_e12 = {
        "project": {"seed": 42},
        "cv": {"weight_window_days": horizon},
        "satisficing_thresholds": {"max_train_time_sec": 2700, "max_ram_mb": 24576, "min_pred": 0},
        "stage4": {
            "e11_e13": {
                "l9_dataset": {"stride": 2, "min_origin": 10, "clip_bounds": [0.75, 1.25]},
                "l9_lgbm": {
                    "n_estimators": 20,
                    "early_stopping_rounds": 5,
                    "num_leaves": 7,
                    "min_child_samples": 5,
                    "n_jobs": 1,
                },
            }
        },
    }
    r1 = run_e12_l9_reconciliation(
        base_oof, sales_df, cal_df, sales_mat, price_mat, day_cols, ev, fold_splits,
        cfg_e12, M5Paths.from_root(tmp_path / "e12_a"), reference_wrmsse=1.0, log_to_csv=False,
    )
    r2 = run_e12_l9_reconciliation(
        base_oof, sales_df, cal_df, sales_mut_f1, price_mat, day_cols, ev, fold_splits,
        cfg_e12, M5Paths.from_root(tmp_path / "e12_b"), reference_wrmsse=1.0, log_to_csv=False,
    )
    assert r1["best_iterations"] == r2["best_iterations"]
    np.testing.assert_array_equal(np.load(r1["raw_oof_path"]), np.load(r2["raw_oof_path"]))
    assert r1["nested_lofo_lambdas_e08"][0] == r2["nested_lofo_lambdas_e08"][0] == 0.0
    np.testing.assert_array_equal(np.load(r1["oof_path"])[0], np.load(r2["oof_path"])[0])


def test_muc13_e10_distinct_candidate_sets_and_e09_force_cleans_fold_dbs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E10 giữ đúng tập ứng viên cấu hình, phân biệt cache theo tập ứng viên; E09 force xóa db."""
    paths, cfg, sales_mat, fold_splits = _setup_minimal_stage4_workspace(
        tmp_path, with_e01=True, e01_score=0.90
    )
    n_folds = len(fold_splits)
    n_series = sales_mat.shape[0]
    horizon = len(fold_splits[0]["val_idx"])

    def _cache_model(exp_id: str, model_name: str, score: float, fill_val: float) -> None:
        slug = train_mod._exp_id_slug(exp_id)
        oof_p = paths.models_dir / f"oof_{slug}_{model_name}.npy"
        np.save(oof_p, np.full((n_folds, n_series, horizon), fill_val, dtype=np.float32))
        ext = (
            ".cbm"
            if exp_id == "E07"
            else (
                ".ubj"
                if exp_id in {"E08", "E11", "E11-DIR"}
                else (".pt" if exp_id == "E13" else ".txt")
            )
        )
        mfiles: list[str] = []
        mshas: list[str] = []
        for sp in fold_splits:
            f_id = int(sp["fold"])
            mf = paths.models_dir / f"{slug}_{model_name}_fold_{f_id}{ext}"
            mf.write_text(f"dummy_{slug}_model_fold_{f_id}", encoding="utf-8")
            mfiles.append(mf.name)
            mshas.append(compute_file_sha256(mf))
        payload: dict[str, Any] = {
            "exp_id": exp_id,
            "model_name": model_name,
            "val_wrmsse_mean": score,
            "val_wrmsse_std": 0.0,
            "fold_wrmsse": [score] * n_folds,
            "decision": "keep",
            "metric_version": train_mod.WRMSSE_METRIC_VERSION,
            "structural_zero_version": train_mod.STRUCTURAL_ZERO_RULE_VERSION,
            "cv_protocol_version": train_mod.TEMPORAL_CV_PROTOCOL_VERSION,
            "cache_artifact_contract_version": train_mod.CACHE_ARTIFACT_CONTRACT_VERSION,
            "save_models": True,
            "model_files": mfiles,
            "model_files_sha256": mshas,
            "oof_path": oof_p.name,
            "oof_sha256": compute_file_sha256(oof_p),
        }
        if exp_id == "E09":
            study_p = paths.models_dir / "e09_optuna_study.json"
            study_p.write_text(
                json.dumps({"exp_id": "E09", "n_trials": 1, "best_params": {}}),
                encoding="utf-8",
            )
            payload["optuna_study_path"] = study_p.name
            payload["optuna_study_sha256"] = compute_file_sha256(study_p)
        meta_p = paths.models_dir / f"{slug}_{model_name}_meta.json"
        meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for eid, mname, sc, fv in [
        ("E02", "lightgbm_tweedie", 0.85, 2.0),
        ("E03", "lightgbm_tweedie", 0.80, 2.0),
        ("E04", "lightgbm_tweedie", 0.82, 2.0),
        ("E05", "lightgbm_tweedie", 0.75, 2.1),
        ("E06a", "lightgbm_tweedie_12", 0.79, 2.0),
        ("E07", "catboost", 0.78, 2.3),
        ("E08", "xgboost", 0.70, 2.5),
        ("E09", "lightgbm_tuned", 0.68, 2.2),
    ]:
        _cache_model(eid, mname, sc, fv)
    _stamp_v4_mock_context_fingerprints(paths, cfg)

    # 1. Chạy E10 với tập ứng viên tường minh ["E05", "E08"]: tuyệt đối không tự chèn E09.
    out_2 = run_stage4_suite(config=cfg, paths=paths, experiments=["E10"])
    e10_2 = out_2["experiments"]["E10"]
    assert e10_2["n_candidates"] == 2
    assert e10_2["candidate_names"] == ["E05_lightgbm_tweedie", "E08_xgboost"]

    # 2. Đổi tập ứng viên sang ["E05", "E07", "E08"] (force=False): phải tự vô hiệu cache cũ.
    cfg_3 = json.loads(json.dumps(cfg))
    cfg_3["stage4"]["ensemble"]["candidate_exp_ids"] = ["E05", "E07", "E08"]
    out_3 = run_stage4_suite(config=cfg_3, paths=paths, experiments=["E10"])
    e10_3 = out_3["experiments"]["E10"]
    assert e10_3["n_candidates"] == 3
    assert e10_3["candidate_names"] == ["E05_lightgbm_tweedie", "E07_catboost", "E08_xgboost"]

    # 3. E09 force=True phải xóa các tệp SQLite theo fold `.checkpoints/e09_optuna_fold_*.db`.
    ckpt_root = paths.models_dir / ".checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    stale_db = ckpt_root / "e09_optuna_fold_0.db"
    stale_db.write_text("stale", encoding="utf-8")

    observed_exists: list[bool] = []

    def _stub_optuna(**_kwargs: object) -> dict[str, object]:
        observed_exists.append(stale_db.exists())
        return json.loads(
            (paths.models_dir / "e09_lightgbm_tuned_meta.json").read_text(encoding="utf-8")
        )

    monkeypatch.setattr(train_mod, "run_optuna_lgbm_experiment", _stub_optuna)
    run_stage4_suite(config=cfg, paths=paths, experiments=["E09"], force=True)
    assert observed_exists == [False]

"""Cải tiến mô hình Giai đoạn 5–6 trên 5-fold CV (`d_1..d_1913`), tuyệt đối không mở tập Test.

Bao gồm:
- `E11`: XGBoost Tweedie GPU với 41 đặc trưng (`use_full_calendar_events=True` + 4 đặc trưng xu
  hướng & nghi hết hàng nhân quả `lag >= 28`).
- `E11-DIR`: chẩn đoán tách từng cột giá cho CheckList `DIR` giảm giá 20% và thử ràng buộc đơn
  điệu chọn lọc (`-1` chỉ trên `price_rel_to_hist`, `price_momentum_7d`, `price_rel_to_max`).
- `E12`: mô hình LightGBM Tweedie neo gốc dự báo `origin` ở cấp `L9` (`70 Store × Dept`) +
  Damped Proportional Reconciliation `L9 -> L12` chọn `lambda` qua Nested LOFO + kiểm chứng hệ số
  thu hẹp nhân quả cho mặt hàng mới (`< 56` ngày).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from m5_forecasting.config import M5Paths
from m5_forecasting.evaluate import (
    cluster_bootstrap_weighted_diff,
    compare_paired_folds,
    diebold_mariano_test,
)
from m5_forecasting.report_e08 import (
    build_percentage_tables,
    build_trend_table,
    moving_average_forecast,
)
from m5_forecasting.stage5 import (
    Stage5Context,
    _ValOnlyFeatureStore,
    bottom_level_scores,
    build_feature_store,
    build_validation_features,
    load_e08_booster,
    load_oof_artifact,
    load_stage5_context,
    score_oof,
)
from m5_forecasting.train import (
    DEFAULT_SEED,
    PeakRamTracker,
    Stage4FeatureSpec,
    _resolve_stage4_config,
    apply_causal_release_zero_mask,
    run_xgboost_experiment,
)

OUTPUT_DIR_NAME = "tv3_improvements"
E11_SPEC = Stage4FeatureSpec(
    filter_structural_zeros=True,
    use_lag_rolling=True,
    use_loo_te=False,
    use_price_snap_interactions=True,
    use_full_calendar_events=True,
    use_trend_stockout_features=True,
)
PRICE_COLS: tuple[str, ...] = (
    "sell_price",
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
)
SELECTIVE_MONO_COLS: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
)
L9_CONTINUOUS_COLS: tuple[str, ...] = (
    "origin_roll_mean_7",
    "origin_roll_mean_14",
    "origin_roll_mean_28",
    "origin_roll_mean_56",
    "origin_roll_std_28",
    "origin_trend_7_56",
    "origin_trend_14_56",
    "origin_same_wday_mean_4w",
    "origin_same_wday_ratio",
    "origin_yoy_lag_364",
    "h",
    "wday_sin",
    "wday_cos",
    "month_sin",
    "month_cos",
    "mday",
    "is_weekend",
    "snap_active",
    "snap_foods",
    "days_to_next_event",
    "days_since_prev_event",
    "active_skus",
    "mean_price_ratio_vs_origin",
)
L9_CATEGORICAL_COLS: tuple[str, ...] = (
    "l9_group_id",
    "store_id",
    "dept_id",
    "cat_id",
    "state_id",
    "wday",
    "month",
    "event_name_1",
    "event_type_1",
)
L9_FEATURE_COLS: tuple[str, ...] = L9_CATEGORICAL_COLS + L9_CONTINUOUS_COLS


def _output_dir(paths: M5Paths) -> Path:
    out = paths.reports_dir / OUTPUT_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    return out


def _make_full_store(ctx: Stage5Context) -> _ValOnlyFeatureStore:
    return _ValOnlyFeatureStore(
        sales_val_df=ctx.sales_val_df,
        calendar_df=ctx.calendar_df,
        sales_mat=ctx.sales_mat,
        price_mat=ctx.price_mat,
        day_cols=ctx.day_cols,
        rolling_windows=(7, 14, 28, 56),
    )


def _apply_price_drop(
    X: np.ndarray,
    feature_names: Sequence[str],
    cols: Sequence[str],
    drop: float = 0.20,
) -> np.ndarray:
    """Áp mức giảm giá tương đối `drop` lên đúng danh sách cột giá `cols`."""
    out = X.copy()
    factor = 1.0 - float(drop)
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    for col in cols:
        if col not in name_to_idx:
            continue
        j = name_to_idx[col]
        if col == "sell_price":
            out[:, j] = out[:, j] * factor
        else:
            out[:, j] = (out[:, j] + 1.0) * factor - 1.0
    return out


def _dir_metrics(
    booster: xgb.Booster,
    X_sample: np.ndarray,
    feature_names: Sequence[str],
    cols: Sequence[str],
    drop: float = 0.20,
) -> tuple[float, float]:
    """Trả về `(pass_rate, total_ratio)` cho kiểm thử DIR giảm giá `drop`."""
    base_pred = np.clip(booster.predict(xgb.DMatrix(X_sample)), 0.0, None)
    X_mod = _apply_price_drop(X_sample, feature_names, cols, drop=drop)
    mod_pred = np.clip(booster.predict(xgb.DMatrix(X_mod)), 0.0, None)
    pass_rate = float(np.mean(mod_pred >= base_pred - 1e-6))
    total_ratio = float(mod_pred.sum() / max(base_pred.sum(), 1e-9))
    return pass_rate, total_ratio


def _sample_fold4_valid_prices(X_va: np.ndarray, feature_names: Sequence[str], n: int = 4000):
    sp_idx = list(feature_names).index("sell_price")
    valid_pos = np.flatnonzero(np.isfinite(X_va[:, sp_idx]) & (X_va[:, sp_idx] > 0.0))
    rng = np.random.default_rng(DEFAULT_SEED)
    pick = rng.choice(valid_pos, size=min(n, len(valid_pos)), replace=False)
    return X_va[pick]


def compare_vs_reference(
    name: str,
    oof: np.ndarray,
    ref_name: str,
    ref_oof: np.ndarray,
    ctx: Stage5Context,
) -> dict[str, Any]:
    """So sánh WRMSSE 5 fold, Fold 4, kiểm định thống kê & chỉ số lát cắt chính."""
    folds, levels = score_oof(oof, ctx)
    ref_folds, ref_levels = score_oof(ref_oof, ctx)
    paired = compare_paired_folds(folds, ref_folds)

    b_a, w = bottom_level_scores(oof, ctx)
    b_b, _ = bottom_level_scores(ref_oof, ctx)
    items = np.tile(ctx.sales_val_df["item_id"].astype(str).to_numpy(), len(ctx.fold_splits))
    cb_pt, cb_lo, cb_hi = cluster_bootstrap_weighted_diff(
        b_a.ravel(), b_b.ravel(), w.ravel(), items
    )

    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]).astype(np.float64)
    daily_a = np.concatenate(
        [((oof[f] - truth[f]) ** 2).mean(axis=0) for f in range(len(ctx.fold_splits))]
    )
    daily_b = np.concatenate(
        [((ref_oof[f] - truth[f]) ** 2).mean(axis=0) for f in range(len(ctx.fold_splits))]
    )
    dm_stat, dm_p = diebold_mariano_test(daily_a, daily_b)

    # FOODS bias across all 10 stores + WI_2 weighted RMSSE + cold-start < 56d
    meta = ctx.sales_val_df
    foods_mask = (meta["cat_id"] == "FOODS").to_numpy()
    stores = sorted(meta["store_id"].unique().tolist())
    foods_neg_stores = 0
    for st in stores:
        m = foods_mask & (meta["store_id"] == st).to_numpy()
        diff_pct = (oof[:, m].sum() - truth[:, m].sum()) / max(truth[:, m].sum(), 1e-9)
        if diff_pct < 0.0:
            foods_neg_stores += 1
    wi2_mask = (meta["store_id"] == "WI_2").to_numpy()
    wi2_rmsse = float(
        np.average(b_a[:, wi2_mask].ravel(), weights=np.maximum(w[:, wi2_mask].ravel(), 1e-15))
    )

    cs_biases, cs_w_true, cs_w_pred = [], [], []
    naive_oof = np.stack(
        [
            np.tile(ctx.sales_mat[:, sp["train_idx"][-7:]], 4).astype(np.float64)
            for sp in ctx.fold_splits
        ]
    )
    cs_mask_all = []
    for f_pos, sp in enumerate(ctx.fold_splits):
        n_active = np.isfinite(ctx.price_mat[:, sp["train_idx"]]).sum(axis=1)
        m = n_active < 56
        cs_mask_all.append(m)
        if m.any():
            cs_w_true.append(truth[f_pos, m].sum())
            cs_w_pred.append(oof[f_pos, m].sum())
    cs_mask_2d = np.stack(cs_mask_all)
    cs_bias = (
        float((sum(cs_w_pred) - sum(cs_w_true)) / max(sum(cs_w_true), 1e-9)) if cs_w_true else 0.0
    )
    cs_w = np.maximum(w[cs_mask_2d], 0.0)
    cs_rmsse = (
        float(np.average(b_a[cs_mask_2d], weights=cs_w)) if cs_w.sum() > 0 else float("nan")
    )
    b_naive, _ = bottom_level_scores(naive_oof, ctx)
    cs_naive_rmsse = (
        float(np.average(b_naive[cs_mask_2d], weights=cs_w)) if cs_w.sum() > 0 else float("nan")
    )
    cs_biases.append(cs_bias)

    # 28-day aggregate WAPE at Level 1 vs MA28
    ma28 = moving_average_forecast(ctx)
    pct_tables = build_percentage_tables(truth, {name: oof, "MA28": ma28}, ctx)
    by_level = pct_tables["sai_so_theo_cap"]
    l1_rows = by_level[by_level["level"] == "Toàn hệ thống"]
    l1_wape = float(l1_rows[l1_rows["model"] == name]["wape_28d"].iloc[0])
    ma28_l1_wape = float(l1_rows[l1_rows["model"] == "MA28"]["wape_28d"].iloc[0])

    trend_tbl = build_trend_table(truth, oof, ctx)
    # Row 0 is drop > 50%, Row 4 is surge > 100% (`bias_e08` in percent points)
    drop50_bias = float(trend_tbl.iloc[0]["bias_e08"])
    surge100_bias = float(trend_tbl.iloc[-1]["bias_e08"])

    return {
        "model": name,
        "vs_ref": ref_name,
        "wrmsse_mean": round(float(folds.mean()), 6),
        "wrmsse_std": round(float(folds.std()), 6),
        "fold_0": round(float(folds[0]), 6),
        "fold_1": round(float(folds[1]), 6),
        "fold_2": round(float(folds[2]), 6),
        "fold_3": round(float(folds[3]), 6),
        "fold_4": round(float(folds[4]), 6),
        "l1_l9_wrmsse_mean": round(float(levels[:, :9].mean()), 6),
        "l9_wrmsse_mean": round(float(levels[:, 8].mean()), 6),
        "delta_vs_ref": round(float(paired["mean_diff"]), 6),
        "ci_low": round(float(paired["ci_low"]), 6),
        "ci_high": round(float(paired["ci_high"]), 6),
        "wins_vs_ref": int(paired["wins_a"]),
        "dm_stat": round(float(dm_stat), 4),
        "dm_p": round(float(dm_p), 5),
        "l12_cb_diff": round(float(cb_pt), 6),
        "l12_cb_low": round(float(cb_lo), 6),
        "l12_cb_high": round(float(cb_hi), 6),
        "foods_neg_stores": int(foods_neg_stores),
        "wi2_rmsse": round(wi2_rmsse, 5),
        "cold_start_bias": round(cs_bias, 4),
        "cold_start_vs_naive": round(cs_rmsse / max(cs_naive_rmsse, 1e-9), 4),
        "l1_28d_wape": round(l1_wape, 5),
        "ma28_l1_28d_wape": round(ma28_l1_wape, 5),
        "lag_drop50_bias": round(drop50_bias, 4),
        "lag_surge100_bias": round(surge100_bias, 4),
        "ref_l1_l9_wrmsse": round(float(ref_levels[:, :9].mean()), 6),
    }


def _build_l9_metadata(sales_val_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Xác định 70 nhóm `L9` (`store_id × dept_id`) theo thứ tự tất định."""
    keys = sales_val_df[["store_id", "dept_id", "cat_id", "state_id"]].astype(str)
    combo = keys["store_id"] + "|" + keys["dept_id"]
    uniq = sorted(combo.unique().tolist())
    code_map = {k: i for i, k in enumerate(uniq)}
    group_codes = combo.map(code_map).to_numpy(dtype=np.int32)

    store_cats = sorted(keys["store_id"].unique().tolist())
    dept_cats = sorted(keys["dept_id"].unique().tolist())
    cat_cats = sorted(keys["cat_id"].unique().tolist())
    state_cats = sorted(keys["state_id"].unique().tolist())
    s_map = {k: i for i, k in enumerate(store_cats)}
    d_map = {k: i for i, k in enumerate(dept_cats)}
    c_map = {k: i for i, k in enumerate(cat_cats)}
    st_map = {k: i for i, k in enumerate(state_cats)}

    rows = []
    for gid, k in enumerate(uniq):
        st_id, dp_id = k.split("|", 1)
        ct_id = dp_id.rsplit("_", 1)[0]
        state_id = st_id.split("_", 1)[0]
        rows.append(
            {
                "l9_group_id": gid,
                "store_name": st_id,
                "dept_name": dp_id,
                "cat_name": ct_id,
                "state_name": state_id,
                "store_id": s_map[st_id],
                "dept_id": d_map[dp_id],
                "cat_id": c_map[ct_id],
                "state_id": st_map[state_id],
            }
        )
    return pd.DataFrame(rows), group_codes


def _compute_full_calendar_arrays(calendar_df: pd.DataFrame, day_cols: Sequence[str]):
    """Tính vector lịch đầy đủ `d_1..d_1969` (deterministic public calendar, không dùng sales)."""
    d_nums = calendar_df["d"].astype(str).str.slice(2).astype(np.int32).to_numpy()
    cal_full = calendar_df.iloc[np.argsort(d_nums, kind="mergesort")].reset_index(drop=True)
    full_days = cal_full["d"].astype(str).to_numpy()
    n_full = len(full_days)
    cap = 30.0
    has_ev = (
        cal_full["event_name_1"].notna().to_numpy(dtype=bool)
        if "event_name_1" in cal_full.columns
        else np.zeros(n_full, dtype=bool)
    )
    idx = np.arange(n_full, dtype=np.int32)
    prev_ev = np.maximum.accumulate(np.where(has_ev, idx, -1))
    d_prev = np.where(prev_ev >= 0, np.minimum(idx - prev_ev, cap), cap).astype(np.float32)
    next_rev = np.minimum.accumulate(np.where(has_ev[::-1], idx[::-1], n_full + int(cap)))
    d_next = np.where(next_rev[::-1] < n_full, np.minimum(next_rev[::-1] - idx, cap), cap).astype(
        np.float32
    )
    pos = {d: i for i, d in enumerate(full_days)}
    sel = np.array([pos[str(d)] for d in day_cols], dtype=np.int32)
    sub = cal_full.iloc[sel].reset_index(drop=True)
    wday = sub["wday"].to_numpy(dtype=np.int32)
    month = sub["month"].to_numpy(dtype=np.int32)
    mday = pd.to_datetime(sub["date"]).dt.day.to_numpy(dtype=np.float32)
    ev1 = sub["event_name_1"].astype(object).where(sub["event_name_1"].notna(), "NONE").astype(str)
    et1 = sub["event_type_1"].astype(object).where(sub["event_type_1"].notna(), "NONE").astype(str)
    return {
        "wday": wday,
        "wday_sin": np.sin(2.0 * np.pi * (wday - 1.0) / 7.0).astype(np.float32),
        "wday_cos": np.cos(2.0 * np.pi * (wday - 1.0) / 7.0).astype(np.float32),
        "month": month,
        "month_sin": np.sin(2.0 * np.pi * (month - 1.0) / 12.0).astype(np.float32),
        "month_cos": np.cos(2.0 * np.pi * (month - 1.0) / 12.0).astype(np.float32),
        "mday": mday,
        "is_weekend": np.isin(wday, (1, 2)).astype(np.float32),
        "snap_CA": sub["snap_CA"].to_numpy(dtype=np.float32),
        "snap_TX": sub["snap_TX"].to_numpy(dtype=np.float32),
        "snap_WI": sub["snap_WI"].to_numpy(dtype=np.float32),
        "days_to_next_event": d_next[sel],
        "days_since_prev_event": d_prev[sel],
        "event_name_1": ev1.to_numpy(),
        "event_type_1": et1.to_numpy(),
    }


def _aggregate_l9_matrices(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int = 70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tổng hợp `sales_l9`, `active_skus_l9`, `mean_price_l9` cho 70 nhóm `L9`."""
    _, n_days = sales_mat.shape
    sales_l9 = np.zeros((n_groups, n_days), dtype=np.float64)
    active_l9 = np.zeros((n_groups, n_days), dtype=np.float64)
    price_sum = np.zeros((n_groups, n_days), dtype=np.float64)
    valid = np.isfinite(price_mat) & (price_mat > 0.0)
    safe_p = np.where(valid, price_mat, 0.0)
    for g in range(n_groups):
        m = group_codes == g
        sales_l9[g] = sales_mat[m].sum(axis=0, dtype=np.float64)
        active_l9[g] = valid[m].sum(axis=0, dtype=np.float64)
        price_sum[g] = safe_p[m].sum(axis=0, dtype=np.float64)
    mean_price_l9 = np.where(active_l9 > 0, price_sum / np.maximum(active_l9, 1.0), np.nan)
    return sales_l9, active_l9, mean_price_l9


def _compute_l9_origin_block(
    origins: np.ndarray,
    horizons: np.ndarray,
    sales_l9: np.ndarray,
    active_l9: np.ndarray,
    mean_price_l9: np.ndarray,
    l9_meta: pd.DataFrame,
    cal: dict[str, np.ndarray],
    ev1_map: dict[str, int],
    et1_map: dict[str, int],
    group_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng khối `(X_cat, X_num, y, w)` nhân quả tuyệt đối tại gốc `origin`."""
    n_g = len(l9_meta)
    n_o = len(origins)
    n_h = len(horizons)
    n_rows = n_o * n_h * n_g

    # Ma trận đặc trưng chỉ đọc `sales_l9[:, :o+1]` cho từng `origin` `o`.
    o_grid = np.repeat(origins, n_h)  # (n_o * n_h,)
    h_grid = np.tile(horizons, n_o)
    t_grid = o_grid + h_grid

    # Precompute cumulative sums for fast rolling at each origin
    cs = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_l9, axis=1)], axis=1)
    cs_sq = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_l9**2, axis=1)], axis=1)

    def _win_mean(o_idx: np.ndarray, w: int) -> np.ndarray:
        end = o_idx + 1
        start = np.maximum(0, end - w)
        return (cs[:, end] - cs[:, start]) / np.maximum(end - start, 1)

    rm7 = _win_mean(origins, 7)
    rm14 = _win_mean(origins, 14)
    rm28 = _win_mean(origins, 28)
    rm56 = _win_mean(origins, 56)
    end_o = origins + 1
    st28 = np.maximum(0, end_o - 28)
    m2 = (cs_sq[:, end_o] - cs_sq[:, st28]) / np.maximum(end_o - st28, 1)
    rstd28 = np.sqrt(np.maximum(m2 - rm28**2, 0.0))
    tr7_56 = np.clip((rm7 + 0.1) / (rm56 + 0.1), 0.0, 5.0)
    tr14_56 = np.clip((rm14 + 0.1) / (rm56 + 0.1), 0.0, 5.0)

    # Expand across (origin, h, group)
    oh_o = np.repeat(np.arange(n_o), n_h * n_g)
    g_rep = np.tile(np.arange(n_g), n_o * n_h)
    o_rep = np.repeat(o_grid, n_g)
    h_rep = np.repeat(h_grid, n_g)
    t_rep = np.repeat(t_grid, n_g)

    # Same-weekday mean of last 4 occurrences <= origin matching wday(t)
    # Using exact offset: shift backward by multiples of 7 from t until <= origin
    # offset = ((t - origin - 1) % 7) + 1 -> k=0..3 => t - 7*k <= origin
    days_back_base = ((h_rep - 1) % 7) + 1
    sw_pos0 = np.maximum(0, o_rep - (days_back_base - 1))
    # Cleaner exact formula: for target t and origin o, largest day <= o with same weekday is
    # d0 = t - 7 * ceil((t - o) / 7)
    step_k = (h_rep + 6) // 7
    d0 = t_rep - 7 * step_k
    same_sum = np.zeros(n_rows, dtype=np.float64)
    same_cnt = np.zeros(n_rows, dtype=np.float64)
    for k in range(4):
        dk = d0 - 7 * k
        ok = dk >= 0
        safe_dk = np.where(ok, dk, 0)
        same_sum += np.where(ok, sales_l9[g_rep, safe_dk], 0.0)
        same_cnt += ok.astype(np.float64)
    del sw_pos0
    same_wday_4w = same_sum / np.maximum(same_cnt, 1.0)
    rm28_flat = rm28.T[oh_o, g_rep]
    same_wday_ratio = np.clip((same_wday_4w + 0.1) / (rm28_flat + 0.1), 0.2, 4.0)

    # YoY lag 364 from target day t (strictly <= origin because h <= 28)
    yoy_day = t_rep - 364
    yoy_ok = (yoy_day >= 0) & (yoy_day <= o_rep)
    yoy_val = np.where(yoy_ok, sales_l9[g_rep, np.where(yoy_ok, yoy_day, 0)], rm28_flat)

    # Price ratio at target t vs origin o (prices are listing info, zero sales)
    p_o = mean_price_l9[g_rep, o_rep]
    p_t = mean_price_l9[g_rep, t_rep]
    p_ok = np.isfinite(p_o) & np.isfinite(p_t) & (p_o > 0.0)
    p_ratio = np.where(p_ok, np.clip(p_t / np.where(p_ok, p_o, 1.0), 0.5, 2.0), 1.0)
    act_skus = active_l9[g_rep, t_rep]

    state_names = l9_meta["state_name"].to_numpy()
    is_foods = (l9_meta["cat_name"].to_numpy() == "FOODS").astype(np.float32)
    snap_mat = np.vstack([cal["snap_CA"], cal["snap_TX"], cal["snap_WI"]])
    st_idx_g = np.where(state_names == "CA", 0, np.where(state_names == "TX", 1, 2))
    snap_act = snap_mat[st_idx_g[g_rep], t_rep]
    snap_foods = snap_act * is_foods[g_rep]

    ev1_codes = np.array([ev1_map.get(str(v), 0) for v in cal["event_name_1"]], dtype=np.int32)
    et1_codes = np.array([et1_map.get(str(v), 0) for v in cal["event_type_1"]], dtype=np.int32)

    X_cat = np.column_stack(
        [
            l9_meta["l9_group_id"].to_numpy(np.int32)[g_rep],
            l9_meta["store_id"].to_numpy(np.int32)[g_rep],
            l9_meta["dept_id"].to_numpy(np.int32)[g_rep],
            l9_meta["cat_id"].to_numpy(np.int32)[g_rep],
            l9_meta["state_id"].to_numpy(np.int32)[g_rep],
            (cal["wday"][t_rep] - 1).astype(np.int32),
            (cal["month"][t_rep] - 1).astype(np.int32),
            ev1_codes[t_rep],
            et1_codes[t_rep],
        ]
    ).astype(np.int32)

    X_num = np.column_stack(
        [
            rm7.T[oh_o, g_rep],
            rm14.T[oh_o, g_rep],
            rm28_flat,
            rm56.T[oh_o, g_rep],
            rstd28.T[oh_o, g_rep],
            tr7_56.T[oh_o, g_rep],
            tr14_56.T[oh_o, g_rep],
            same_wday_4w,
            same_wday_ratio,
            yoy_val,
            h_rep,
            cal["wday_sin"][t_rep],
            cal["wday_cos"][t_rep],
            cal["month_sin"][t_rep],
            cal["month_cos"][t_rep],
            cal["mday"][t_rep],
            cal["is_weekend"][t_rep],
            snap_act,
            snap_foods,
            cal["days_to_next_event"][t_rep],
            cal["days_since_prev_event"][t_rep],
            act_skus,
            p_ratio,
        ]
    ).astype(np.float32)

    y = sales_l9[g_rep, t_rep].astype(np.float32)
    w = group_weights[g_rep].astype(np.float32)
    return X_cat, X_num, y, w


def build_l9_origin_dataset(
    ctx: Stage5Context,
    stride: int = 3,
    min_origin: int = 365,
) -> dict[str, Any]:
    """Xây bộ dữ liệu gốc `origin -> h=1..28` sạch rò rỉ dùng chung cho `E12` và `E13`."""
    l9_meta, group_codes = _build_l9_metadata(ctx.sales_val_df)
    n_g = len(l9_meta)
    sales_l9, active_l9, mean_price_l9 = _aggregate_l9_matrices(
        ctx.sales_mat, ctx.price_mat, group_codes, n_groups=n_g
    )
    cal = _compute_full_calendar_arrays(ctx.calendar_df, ctx.day_cols)
    horizons = np.arange(1, 29, dtype=np.int32)
    folds_data: list[dict[str, Any]] = []

    for f_pos, split in enumerate(ctx.fold_splits):
        tr_idx = split["train_idx"]
        t_end = int(tr_idx[-1])  # last day index inside train_idx
        val_origin = np.array([t_end], dtype=np.int32)

        # Internal temporal split for early stopping: last 28 days inside train_idx!
        in_val_origin = np.array([t_end - 28], dtype=np.int32)
        in_tr_origins = np.arange(min_origin, (t_end - 28) - 28 + 1, stride, dtype=np.int32)
        # Full training origins up to t_end - 28 (so max target day <= t_end)
        full_tr_origins = np.arange(min_origin, t_end - 28 + 1, stride, dtype=np.int32)

        # Fit event vocabs strictly on train_idx
        ev1_uniq = sorted(set(cal["event_name_1"][tr_idx].tolist()) | {"NONE"})
        ev1_ord = ["NONE"] + [v for v in ev1_uniq if v != "NONE"]
        ev1_map = {v: i for i, v in enumerate(ev1_ord)}
        et1_uniq = sorted(set(cal["event_type_1"][tr_idx].tolist()) | {"NONE"})
        et1_ord = ["NONE"] + [v for v in et1_uniq if v != "NONE"]
        et1_map = {v: i for i, v in enumerate(et1_ord)}

        # Revenue weights strictly from last 28d of train_idx (matches Level 9 WRMSSE weighting)
        w_days = tr_idx[-28:]
        rev_g = np.zeros(n_g, dtype=np.float64)
        sales_w = ctx.sales_mat[:, w_days].astype(np.float64)
        price_w = np.nan_to_num(ctx.price_mat[:, w_days].astype(np.float64), nan=0.0)
        rev_s = (sales_w * price_w).sum(axis=1)
        for g in range(n_g):
            rev_g[g] = rev_s[group_codes == g].sum()
        group_weights = rev_g / max(rev_g.sum(), 1e-9)

        # Compute RMSSE scale per group strictly on train_idx for evaluation diagnostics
        scales_g = np.mean(np.diff(sales_l9[:, tr_idx], axis=1) ** 2, axis=1)
        group_weights_norm = group_weights * n_g  # mean weight = 1.0 for loss stability

        tr_cat, tr_num, tr_y, tr_w = _compute_l9_origin_block(
            in_tr_origins, horizons, sales_l9, active_l9, mean_price_l9,
            l9_meta, cal, ev1_map, et1_map, group_weights_norm,
        )
        iv_cat, iv_num, iv_y, iv_w = _compute_l9_origin_block(
            in_val_origin, horizons, sales_l9, active_l9, mean_price_l9,
            l9_meta, cal, ev1_map, et1_map, group_weights_norm,
        )
        ft_cat, ft_num, ft_y, ft_w = _compute_l9_origin_block(
            full_tr_origins, horizons, sales_l9, active_l9, mean_price_l9,
            l9_meta, cal, ev1_map, et1_map, group_weights_norm,
        )
        va_cat, va_num, va_y, va_w = _compute_l9_origin_block(
            val_origin, horizons, sales_l9, active_l9, mean_price_l9,
            l9_meta, cal, ev1_map, et1_map, group_weights_norm,
        )
        folds_data.append(
            {
                "fold": int(split["fold"]),
                "train": (tr_cat, tr_num, tr_y, tr_w),
                "inner_val": (iv_cat, iv_num, iv_y, iv_w),
                "full_train": (ft_cat, ft_num, ft_y, ft_w),
                "val": (va_cat, va_num, va_y, va_w),
                "ev1_vocab_size": len(ev1_ord),
                "et1_vocab_size": len(et1_ord),
                "group_weights": group_weights,
                "group_scales": scales_g,
            }
        )

    return {
        "l9_meta": l9_meta,
        "group_codes": group_codes,
        "sales_l9": sales_l9,
        "folds": folds_data,
        "cat_cols": list(L9_CATEGORICAL_COLS),
        "num_cols": list(L9_CONTINUOUS_COLS),
        "feature_cols": list(L9_FEATURE_COLS),
    }


def reconcile_l9_to_l12(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    lam: float,
    price_val_masks: Sequence[np.ndarray] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
) -> np.ndarray:
    """Damped Proportional Reconciliation `L9 -> L12`, bảo toàn tổng theo hệ số kẹp và mask 0."""
    n_folds, n_series, horizon = base_oof.shape
    n_g = l9_pred.shape[1]
    out = np.empty_like(base_oof, dtype=np.float64)
    lo, hi = float(clip_bounds[0]), float(clip_bounds[1])
    for f in range(n_folds):
        base_f = np.maximum(base_oof[f].astype(np.float64), 0.0)
        b_l9 = np.zeros((n_g, horizon), dtype=np.float64)
        for g in range(n_g):
            b_l9[g] = base_f[group_codes == g].sum(axis=0)
        target_l9 = (1.0 - lam) * b_l9 + lam * np.maximum(l9_pred[f].astype(np.float64), 0.0)
        ratios = np.where(
            b_l9 > 1e-6,
            np.clip(target_l9 / np.maximum(b_l9, 1e-6), lo, hi),
            1.0,
        )
        rec = base_f * ratios[group_codes]
        if price_val_masks is not None:
            rec = apply_causal_release_zero_mask(rec, price_val_masks[f])
        out[f] = np.maximum(rec, 0.0)
    return out


def score_l9_wrmsse(l9_pred: np.ndarray, sales_l9: np.ndarray, ds: dict[str, Any]) -> np.ndarray:
    """Tính WRMSSE cấp `L9` cho từng fold (`(5,)`)."""
    folds = ds["folds"]
    scores = np.empty(len(folds), dtype=np.float64)
    for f_pos, fd in enumerate(folds):
        y_true = sales_l9[:, ds["ctx_val_idx"][f_pos]]
        mse = np.mean((y_true - l9_pred[f_pos]) ** 2, axis=1)
        rmsse = np.sqrt(mse / np.maximum(fd["group_scales"], 1e-12))
        scores[f_pos] = float(np.sum(rmsse * fd["group_weights"]))
    return scores


def nested_lofo_l9_reconcile(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    ctx: Stage5Context,
    lam_grid: Sequence[float] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
) -> tuple[np.ndarray, list[float]]:
    """Chọn hệ số `lambda` nghiêm ngặt qua Nested Leave-One-Fold-Out (không rò rỉ)."""
    grid = list(lam_grid) if lam_grid is not None else [round(i * 0.05, 2) for i in range(21)]
    price_masks = [ctx.price_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]
    n_folds = len(ctx.fold_splits)

    score_mat = np.empty((len(grid), n_folds), dtype=np.float64)
    for k, lam in enumerate(grid):
        rec = reconcile_l9_to_l12(base_oof, l9_pred, group_codes, lam, price_masks, clip_bounds)
        fold_scores, _ = score_oof(rec, ctx)
        score_mat[k] = fold_scores

    out = np.empty_like(base_oof, dtype=np.float64)
    chosen_lams: list[float] = []
    for f in range(n_folds):
        other = [j for j in range(n_folds) if j != f]
        best_k = int(np.argmin(score_mat[:, other].mean(axis=1)))
        lam_f = float(grid[best_k])
        chosen_lams.append(lam_f)
        rec_f = reconcile_l9_to_l12(
            base_oof[f : f + 1],
            l9_pred[f : f + 1],
            group_codes,
            lam_f,
            [price_masks[f]],
            clip_bounds,
        )
        out[f] = rec_f[0]
    return out, chosen_lams


def nested_lofo_cold_start_shrink(
    base_oof: np.ndarray,
    ctx: Stage5Context,
    alpha_grid: Sequence[float] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Hiệu chỉnh nhân quả mặt hàng mới (`< 56` ngày có giá ở Train) qua Nested LOFO."""
    grid = (
        list(alpha_grid)
        if alpha_grid is not None
        else [round(0.65 + 0.05 * i, 2) for i in range(8)]
    )
    n_folds = len(ctx.fold_splits)
    cs_masks = [
        np.isfinite(ctx.price_mat[:, sp["train_idx"]]).sum(axis=1) < 56
        for sp in ctx.fold_splits
    ]

    score_mat = np.empty((len(grid), n_folds), dtype=np.float64)
    for k, alpha in enumerate(grid):
        adj = base_oof.copy().astype(np.float64)
        for f in range(n_folds):
            adj[f, cs_masks[f]] *= alpha
        fold_scores, _ = score_oof(adj, ctx)
        score_mat[k] = fold_scores

    out = base_oof.copy().astype(np.float64)
    alphas: list[float] = []
    for f in range(n_folds):
        other = [j for j in range(n_folds) if j != f]
        best_k = int(np.argmin(score_mat[:, other].mean(axis=1)))
        a_f = float(grid[best_k])
        alphas.append(a_f)
        out[f, cs_masks[f]] *= a_f
    return out, alphas


def run_e11_and_dir(ctx: Stage5Context, paths: M5Paths) -> dict[str, Any]:
    """Chạy `E11` (41 đặc trưng), chẩn đoán `DIR` tách từng cột giá và thử `E11-DIR`."""
    out_dir = _output_dir(paths)
    e08_art = load_oof_artifact("E08", ctx.oof_shape, paths)
    e08_oof = e08_art.oof.astype(np.float64)
    e08_wrmsse = float(e08_art.meta["val_wrmsse_mean"])

    # 1. Price perturbation decomposition on E08 Fold 4
    e08_store = build_feature_store(ctx)
    f4_e08 = build_validation_features(e08_store, ctx, 4)
    e08_fnames = list(f4_e08.columns)
    X_s_e08 = _sample_fold4_valid_prices(f4_e08.to_numpy(np.float32), e08_fnames, n=4000)
    e08_bst = load_e08_booster(4, paths)
    decomp_rows = []
    for label, cols in [(c, (c,)) for c in PRICE_COLS] + [("ALL_5_PRICE_COLS", PRICE_COLS)]:
        pr, tr = _dir_metrics(e08_bst, X_s_e08, e08_fnames, cols, drop=0.20)
        decomp_rows.append(
            {
                "model": "E08_fold4",
                "perturbed_cols": label,
                "drop_pct": 20,
                "pass_rate": round(pr, 4),
                "total_ratio": round(tr, 4),
                "total_change_pct": round((tr - 1.0) * 100.0, 2),
            }
        )
    pd.DataFrame(decomp_rows).to_csv(out_dir / "dir_price_decomposition.csv", index=False)
    _, e08_tr_sel = _dir_metrics(e08_bst, X_s_e08, e08_fnames, SELECTIVE_MONO_COLS, drop=0.20)
    del f4_e08, X_s_e08, e08_bst, e08_store
    gc.collect()

    # 2. Train E11 (XGBoost Tweedie GPU, 41 features)
    store = _make_full_store(ctx)
    cfg = _resolve_stage4_config(None, paths)
    e11_oof_path = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11_meta_path = paths.models_dir / "e11_xgboost_trend_meta.json"
    if not e11_oof_path.exists():
        e11_res = run_xgboost_experiment(
            exp_id="E11",
            hypothesis="Full calendar days_to_next_event + 4 causal trend/stockout features",
            spec=E11_SPEC,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=store,
            evaluator=ctx.evaluator,
            fold_splits=ctx.fold_splits,
            cfg=cfg,
            paths=paths,
            reference_wrmsse=e08_wrmsse,
            save_models=True,
            log_to_csv=False,
            model_name="xgboost_trend",
        )
    else:
        e11_res = json.loads(e11_meta_path.read_text("utf-8"))
    e11_oof = np.load(e11_oof_path).astype(np.float64)

    # 3. Evaluate DIR on E11 Fold 4 (use full Fold 4 train vocabulary via _ValOnlyFeatureStore)
    fnames_e11 = store.feature_names_for_spec(E11_SPEC)
    split4 = ctx.fold_splits[4]
    store.vocab_train_idx = split4["train_idx"]
    try:
        mats4 = store.build_fold_matrices(split4["train_idx"][-1:], split4["val_idx"], E11_SPEC)
    finally:
        store.vocab_train_idx = None
    X_s_e11 = _sample_fold4_valid_prices(mats4["X_va"], fnames_e11, n=4000)
    del mats4
    e11_bst4 = xgb.Booster()
    e11_bst4.load_model(str(paths.models_dir / "e11_xgboost_fold_4.ubj"))
    e11_pr, e11_tr = _dir_metrics(e11_bst4, X_s_e11, fnames_e11, PRICE_COLS, drop=0.20)
    _, e11_tr_sel = _dir_metrics(e11_bst4, X_s_e11, fnames_e11, SELECTIVE_MONO_COLS, drop=0.20)
    del e11_bst4

    # 4. Train E11-DIR with selective monotone constraints (-1 on relative price cols only)
    mono_vec = tuple(-1 if name in SELECTIVE_MONO_COLS else 0 for name in fnames_e11)
    dir_cfg = _resolve_stage4_config(
        {"stage4": {"xgboost": {"monotone_constraints": mono_vec}}}, paths
    )
    dir_oof_path = paths.models_dir / "oof_e11dir_xgboost_mono.npy"
    dir_meta_path = paths.models_dir / "e11dir_xgboost_mono_meta.json"
    if not dir_oof_path.exists():
        dir_res = run_xgboost_experiment(
            exp_id="E11DIR",
            hypothesis="Selective monotone constraints (-1) on relative price columns",
            spec=E11_SPEC,
            objective_name="tweedie",
            tweedie_power=1.1,
            store=store,
            evaluator=ctx.evaluator,
            fold_splits=ctx.fold_splits,
            cfg=dir_cfg,
            paths=paths,
            reference_wrmsse=float(e11_res["val_wrmsse_mean"]),
            save_models=True,
            log_to_csv=False,
            model_name="xgboost_mono",
        )
    else:
        dir_res = json.loads(dir_meta_path.read_text("utf-8"))
    dir_oof = np.load(dir_oof_path).astype(np.float64)
    dir_bst4 = xgb.Booster()
    dir_bst4.load_model(str(paths.models_dir / "e11dir_xgboost_fold_4.ubj"))
    dir_pr, dir_tr = _dir_metrics(dir_bst4, X_s_e11, fnames_e11, PRICE_COLS, drop=0.20)
    dir_pr_sel, dir_tr_sel = _dir_metrics(
        dir_bst4, X_s_e11, fnames_e11, SELECTIVE_MONO_COLS, drop=0.20
    )
    del dir_bst4, X_s_e11
    gc.collect()

    e11_cmp = compare_vs_reference("E11", e11_oof, "E08", e08_oof, ctx)
    dir_cmp = compare_vs_reference("E11-DIR", dir_oof, "E08", e08_oof, ctx)
    e08_cmp = compare_vs_reference("E08", e08_oof, "E08", e08_oof, ctx)
    e11_dir_tbl = pd.DataFrame(
        [
            {
                "model": "E08",
                "wrmsse_mean": e08_cmp["wrmsse_mean"],
                "fold_4": e08_cmp["fold_4"],
                "dir_all5_pass_rate": round(decomp_rows[-1]["pass_rate"], 4),
                "dir_all5_total_ratio": round(decomp_rows[-1]["total_ratio"], 4),
                "dir_sel3_total_ratio": round(e08_tr_sel, 4),
                "keep_monotone": False,
                "train_time_sec": round(float(e08_art.meta.get("train_time_sec", 0.0)), 1),
            },
            {
                "model": "E11",
                "wrmsse_mean": e11_cmp["wrmsse_mean"],
                "fold_4": e11_cmp["fold_4"],
                "dir_all5_pass_rate": round(e11_pr, 4),
                "dir_all5_total_ratio": round(e11_tr, 4),
                "dir_sel3_total_ratio": round(e11_tr_sel, 4),
                "keep_monotone": False,
                "train_time_sec": round(float(e11_res.get("train_time_sec", 0.0)), 1),
            },
            {
                "model": "E11-DIR",
                "wrmsse_mean": dir_cmp["wrmsse_mean"],
                "fold_4": dir_cmp["fold_4"],
                "dir_all5_pass_rate": round(dir_pr, 4),
                "dir_all5_total_ratio": round(dir_tr, 4),
                "dir_sel3_total_ratio": round(dir_tr_sel, 4),
                "keep_monotone": bool(
                    dir_tr >= 1.0
                    and dir_cmp["wrmsse_mean"]
                    <= min(e08_cmp["wrmsse_mean"], e11_cmp["wrmsse_mean"])
                    and dir_cmp["fold_4"] <= min(e08_cmp["fold_4"], e11_cmp["fold_4"])
                ),
                "train_time_sec": round(float(dir_res.get("train_time_sec", 0.0)), 1),
            },
        ]
    )
    e11_dir_tbl.to_csv(out_dir / "e11_dir_comparison.csv", index=False)
    print("=== E11 & E11-DIR ===")
    print(e11_dir_tbl.to_string(index=False))
    return {
        "e11_cmp": e11_cmp,
        "dir_cmp": dir_cmp,
        "e11_dir_table": e11_dir_tbl,
        "e11_res": e11_res,
    }


def run_e12_l9(ctx: Stage5Context, paths: M5Paths) -> dict[str, Any]:
    """Huấn luyện LightGBM Tweedie `L9` neo gốc `origin`, reconciliation `L9->L12` & cold-start."""
    out_dir = _output_dir(paths)
    t0 = time.perf_counter()
    # Đỉnh do hệ điều hành ghi, cùng chuẩn với `benchmark.peak_ram_mb()`. Số này tính cho cả tiến
    # trình, nên muốn đo riêng `E12` thì chạy riêng `--steps e12`.
    ram = PeakRamTracker(include_os_peak=True)
    ds = build_l9_origin_dataset(ctx, stride=3)
    ds["ctx_val_idx"] = [sp["val_idx"] for sp in ctx.fold_splits]
    n_folds = len(ds["folds"])
    n_g = len(ds["l9_meta"])
    cat_indices = list(range(len(ds["cat_cols"])))

    raw_l9 = np.empty((n_folds, n_g, 28), dtype=np.float32)
    best_iters: list[int] = []
    fold_times: list[float] = []
    ram.sample()

    for f_pos, fd in enumerate(ds["folds"]):
        tf = time.perf_counter()
        tr_cat, tr_num, tr_y, tr_w = fd["train"]
        iv_cat, iv_num, iv_y, iv_w = fd["inner_val"]
        ft_cat, ft_num, ft_y, ft_w = fd["full_train"]
        va_cat, va_num, _, _ = fd["val"]

        X_tr = np.hstack([tr_cat.astype(np.float32), tr_num])
        X_iv = np.hstack([iv_cat.astype(np.float32), iv_num])
        X_ft = np.hstack([ft_cat.astype(np.float32), ft_num])
        X_va = np.hstack([va_cat.astype(np.float32), va_num])

        params = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "deterministic": True,
            "force_col_wise": True,
            "seed": DEFAULT_SEED,
            "verbose": -1,
            "n_jobs": -1,
        }
        dtr = lgb.Dataset(X_tr, label=tr_y, weight=tr_w, categorical_feature=cat_indices)
        div = lgb.Dataset(
            X_iv, label=iv_y, weight=iv_w, categorical_feature=cat_indices, reference=dtr
        )
        m_es = lgb.train(
            params,
            dtr,
            num_boost_round=600,
            valid_sets=[div],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bi = max(20, int(m_es.best_iteration))
        best_iters.append(bi)

        dft = lgb.Dataset(X_ft, label=ft_y, weight=ft_w, categorical_feature=cat_indices)
        model = lgb.train(params, dft, num_boost_round=bi)
        pred = np.clip(model.predict(X_va), 0.0, None).reshape(28, n_g).T
        raw_l9[f_pos] = pred.astype(np.float32)
        fold_times.append(round(time.perf_counter() - tf, 2))
        ram.sample()

    train_time = time.perf_counter() - t0
    np.save(paths.models_dir / "oof_e12_l9_raw.npy", raw_l9)

    e08_oof = load_oof_artifact("E08", ctx.oof_shape, paths).oof.astype(np.float64)
    e08_l9_scores = score_l9_wrmsse(
        np.stack(
            [
                np.vstack([e08_oof[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
                for f in range(n_folds)
            ]
        ),
        ds["sales_l9"],
        ds,
    )
    e12_l9_scores = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

    # Nested LOFO damped reconciliation on E08
    rec_e08, lams_e08 = nested_lofo_l9_reconcile(
        e08_oof, raw_l9.astype(np.float64), ds["group_codes"], ctx
    )
    rec_e08_cs, alphas_cs = nested_lofo_cold_start_shrink(rec_e08, ctx)
    np.save(paths.models_dir / "oof_e12_l9_reconciled.npy", rec_e08.astype(np.float32))

    # Also check reconciliation on E11 if available
    rows = [
        compare_vs_reference("E08", e08_oof, "E08", e08_oof, ctx),
        compare_vs_reference("E12(E08+L9)", rec_e08, "E08", e08_oof, ctx),
        compare_vs_reference("E12+CS", rec_e08_cs, "E08", e08_oof, ctx),
    ]
    e11_path = paths.models_dir / "oof_e11_xgboost_trend.npy"
    lams_e11: list[float] = []
    if e11_path.exists():
        e11_oof = np.load(e11_path).astype(np.float64)
        rows.append(compare_vs_reference("E11", e11_oof, "E08", e08_oof, ctx))
        rec_e11, lams_e11 = nested_lofo_l9_reconcile(
            e11_oof, raw_l9.astype(np.float64), ds["group_codes"], ctx
        )
        rows.append(compare_vs_reference("E12(E11+L9)", rec_e11, "E08", e08_oof, ctx))

    meta = {
        "exp_id": "E12",
        "model_name": "l9_lightgbm_reconciled",
        "train_time_sec": round(train_time, 2),
        "peak_ram_mb": round(float(ram.peak_mb), 1),
        "fold_times_sec": fold_times,
        "best_iterations": best_iters,
        "l9_wrmsse_e08_sum": round(float(e08_l9_scores.mean()), 6),
        "l9_wrmsse_e12_raw": round(float(e12_l9_scores.mean()), 6),
        "l9_fold_wrmsse_e12_raw": [round(float(v), 6) for v in e12_l9_scores],
        "nested_lofo_lambdas_e08": lams_e08,
        "nested_lofo_lambdas_e11": lams_e11,
        "nested_lofo_cold_start_alphas": alphas_cs,
        "feature_cols": ds["feature_cols"],
        "e11_spec": asdict(E11_SPEC),
    }
    (paths.models_dir / "e12_l9_reconciled_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(out_dir / "e12_l9_comparison.csv", index=False)
    print("=== E12 L9 LIGHTGBM & RECONCILIATION ===")
    print(
        f"L9 raw time={train_time:.1f}s | "
        f"L9 WRMSSE: E08-sum={e08_l9_scores.mean():.4f} vs E12={e12_l9_scores.mean():.4f}"
    )
    print(f"Nested LOFO lambdas (E08): {lams_e08} | cold-start alphas: {alphas_cs}")
    show_cols = [
        "model",
        "wrmsse_mean",
        "fold_4",
        "foods_neg_stores",
        "wi2_rmsse",
        "cold_start_bias",
        "l1_28d_wape",
        "ma28_l1_28d_wape",
    ]
    print(cmp_df[show_cols].to_string(index=False))
    return {"meta": meta, "comparison": cmp_df, "raw_l9": raw_l9, "ds": ds}


def compute_foods_store_bias_table(
    models_oof: dict[str, np.ndarray],
    ctx: Stage5Context,
) -> pd.DataFrame:
    """Tính độ lệch (%) ngành `FOODS` cho từng cửa hàng và tổng hợp toàn ngành."""
    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]).astype(np.float64)
    meta = ctx.sales_val_df
    foods_mask = (meta["cat_id"].astype(str) == "FOODS").to_numpy()
    stores = sorted(meta["store_id"].astype(str).unique().tolist())

    rows: list[dict[str, Any]] = []
    for name, oof in models_oof.items():
        oof_f = np.asarray(oof, dtype=np.float64)
        row: dict[str, Any] = {"model": name}
        store_biases: list[float] = []
        for st in stores:
            m = foods_mask & (meta["store_id"].astype(str) == st).to_numpy()
            denom = max(float(truth[:, m].sum()), 1e-9)
            bias_pct = 100.0 * (float(oof_f[:, m].sum()) - float(truth[:, m].sum())) / denom
            row[st] = round(bias_pct, 2)
            store_biases.append(bias_pct)
        total_denom = max(float(truth[:, foods_mask].sum()), 1e-9)
        total_bias = (
            100.0
            * (float(oof_f[:, foods_mask].sum()) - float(truth[:, foods_mask].sum()))
            / total_denom
        )
        row["foods_total_bias_pct"] = round(total_bias, 2)
        row["neg_stores"] = int(sum(1 for b in store_biases if b < 0.0))
        row["mean_store_bias_pct"] = round(float(np.mean(store_biases)), 2)
        row["min_store_bias_pct"] = round(float(np.min(store_biases)), 2)
        row["max_store_bias_pct"] = round(float(np.max(store_biases)), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_trend_wape_diagnostics(
    models_oof: dict[str, np.ndarray],
    ctx: Stage5Context,
) -> pd.DataFrame:
    """Tổng hợp độ lệch phản ứng trễ (5 nhóm xu hướng) và WAPE 28 ngày so với `MA28`."""
    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]).astype(np.float64)
    ma28 = moving_average_forecast(ctx)
    all_preds = {k: np.asarray(v, dtype=np.float64) for k, v in models_oof.items()}
    all_preds["MA28"] = ma28

    pct_tbl = build_percentage_tables(truth, all_preds, ctx)["sai_so_theo_cap"]
    level_col_map = {
        "Toàn hệ thống": "wape_28d_l1_total",
        "Bang": "wape_28d_state",
        "Cửa hàng": "wape_28d_store",
        "Cửa hàng × ngành hàng": "wape_28d_store_cat",
        "Cửa hàng × nhóm hàng": "wape_28d_store_dept",
        "Mặt hàng (cộng 10 cửa hàng)": "wape_28d_item",
        "Mặt hàng × cửa hàng": "wape_28d_l12_sku",
    }
    trend_col_map = {
        "Giảm trên 50%": "lag_drop50_bias",
        "Giảm 20–50%": "lag_drop20_50_bias",
        "Ổn định": "lag_stable_bias",
        "Tăng 25–100%": "lag_surge25_100_bias",
        "Tăng trên 100%": "lag_surge100_bias",
    }

    rows: list[dict[str, Any]] = []
    for name, pred in all_preds.items():
        trend_tbl = build_trend_table(truth, pred, ctx)
        row: dict[str, Any] = {"model": name}
        for t_label, col_name in trend_col_map.items():
            sub_t = trend_tbl[trend_tbl["trend"].astype(str) == t_label]
            row[col_name] = round(float(sub_t["bias_e08"].iloc[0]), 2) if len(sub_t) else np.nan
        sub_p = pct_tbl[pct_tbl["model"] == name]
        for lvl_label, col_name in level_col_map.items():
            sub_l = sub_p[sub_p["level"] == lvl_label]
            row[col_name] = round(float(sub_l["wape_28d"].iloc[0]), 2) if len(sub_l) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def refresh_improvements_summary(ctx: Stage5Context, paths: M5Paths) -> dict[str, Any]:
    """Làm mới bảng tổng hợp `E11/E12/E13`, biểu đồ và chẩn đoán từ OOF đã lưu (không retrain)."""
    # Lazy import tránh vòng lặp vì `dl_model.py` import tiện ích từ module này.
    from m5_forecasting.dl_model import (
        _nested_lofo_l9_blend_reconcile,
        _plot_l9_comparison,
    )

    out_dir = _output_dir(paths)
    e08_oof = load_oof_artifact("E08", ctx.oof_shape, paths).oof.astype(np.float64)
    e11_path = paths.models_dir / "oof_e11_xgboost_trend.npy"
    e11dir_path = paths.models_dir / "oof_e11dir_xgboost_mono.npy"
    e12_raw_path = paths.models_dir / "oof_e12_l9_raw.npy"
    e13_raw_path = paths.models_dir / "oof_e13_mlp_l9_raw.npy"

    e11_oof = np.load(e11_path).astype(np.float64) if e11_path.exists() else None
    e11dir_oof = np.load(e11dir_path).astype(np.float64) if e11dir_path.exists() else None
    e12_raw = np.load(e12_raw_path).astype(np.float64) if e12_raw_path.exists() else None
    e13_raw = np.load(e13_raw_path).astype(np.float64) if e13_raw_path.exists() else None

    ds = build_l9_origin_dataset(ctx, stride=3)
    ds["ctx_val_idx"] = [sp["val_idx"] for sp in ctx.fold_splits]
    n_folds = len(ds["folds"])
    n_g = len(ds["l9_meta"])
    e08_l9_folds = score_l9_wrmsse(
        np.stack(
            [
                np.vstack([e08_oof[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
                for f in range(n_folds)
            ]
        ),
        ds["sales_l9"],
        ds,
    )
    e12_l9_folds = (
        score_l9_wrmsse(e12_raw, ds["sales_l9"], ds)
        if e12_raw is not None
        else e08_l9_folds
    )
    e13_l9_folds = (
        score_l9_wrmsse(e13_raw, ds["sales_l9"], ds)
        if e13_raw is not None
        else e08_l9_folds
    )

    models_oof: dict[str, np.ndarray] = {"E08": e08_oof}
    summary_rows: list[dict[str, Any]] = [compare_vs_reference("E08", e08_oof, "E08", e08_oof, ctx)]
    e12_rows: list[dict[str, Any]] = [summary_rows[0]]
    e13_rows: list[dict[str, Any]] = [summary_rows[0]]

    if e11_oof is not None:
        models_oof["E11"] = e11_oof
        r_e11 = compare_vs_reference("E11", e11_oof, "E08", e08_oof, ctx)
        summary_rows.append(r_e11)
        e12_rows.append(r_e11)
        e13_rows.append(r_e11)
    if e11dir_oof is not None:
        models_oof["E11-DIR"] = e11dir_oof
        summary_rows.append(compare_vs_reference("E11-DIR", e11dir_oof, "E08", e08_oof, ctx))

    lams_e12_e08: list[float] = []
    lams_e12_e11: list[float] = []
    alphas_cs: list[float] = []
    if e12_raw is not None:
        rec_e12_e08, lams_e12_e08 = nested_lofo_l9_reconcile(
            e08_oof, e12_raw, ds["group_codes"], ctx
        )
        rec_e12_cs, alphas_cs = nested_lofo_cold_start_shrink(rec_e12_e08, ctx)
        models_oof["E12(E08+L9)"] = rec_e12_e08
        r_e12_e08 = compare_vs_reference("E12(E08+L9)", rec_e12_e08, "E08", e08_oof, ctx)
        r_e12_cs = compare_vs_reference("E12+CS", rec_e12_cs, "E08", e08_oof, ctx)
        summary_rows.append(r_e12_e08)
        e12_rows.extend([r_e12_e08, r_e12_cs])
        e13_rows.append(r_e12_e08)
        if e11_oof is not None:
            rec_e12_e11, lams_e12_e11 = nested_lofo_l9_reconcile(
                e11_oof, e12_raw, ds["group_codes"], ctx
            )
            models_oof["E12(E11+L9)"] = rec_e12_e11
            r_e12_e11 = compare_vs_reference("E12(E11+L9)", rec_e12_e11, "E08", e08_oof, ctx)
            summary_rows.append(r_e12_e11)
            e12_rows.append(r_e12_e11)

    lams_e13_e08: list[float] = []
    lams_e13_e11: list[float] = []
    bl_choices_e08: list[tuple[float, float]] = []
    bl_choices_e11: list[tuple[float, float]] = []
    if e13_raw is not None:
        rec_e13_e08, lams_e13_e08 = nested_lofo_l9_reconcile(
            e08_oof, e13_raw, ds["group_codes"], ctx
        )
        models_oof["E13(E08+MLP)"] = rec_e13_e08
        r_e13_e08 = compare_vs_reference("E13(E08+MLP)", rec_e13_e08, "E08", e08_oof, ctx)
        summary_rows.append(r_e13_e08)
        e13_rows.append(r_e13_e08)

        if e12_raw is not None:
            rec_bl_e08, bl_choices_e08 = _nested_lofo_l9_blend_reconcile(
                e08_oof, e12_raw, e13_raw, ds["group_codes"], ctx
            )
            models_oof["E08+Blend(E12,E13)"] = rec_bl_e08
            r_bl_e08 = compare_vs_reference("E08+Blend(E12,E13)", rec_bl_e08, "E08", e08_oof, ctx)
            summary_rows.append(r_bl_e08)
            e13_rows.append(r_bl_e08)

        if e11_oof is not None:
            rec_e13_e11, lams_e13_e11 = nested_lofo_l9_reconcile(
                e11_oof, e13_raw, ds["group_codes"], ctx
            )
            models_oof["E11+MLP(L9)"] = rec_e13_e11
            r_e13_e11 = compare_vs_reference("E11+MLP(L9)", rec_e13_e11, "E08", e08_oof, ctx)
            summary_rows.append(r_e13_e11)
            e13_rows.append(r_e13_e11)
            if e12_raw is not None:
                rec_bl_e11, bl_choices_e11 = _nested_lofo_l9_blend_reconcile(
                    e11_oof, e12_raw, e13_raw, ds["group_codes"], ctx
                )
                models_oof["E11+Blend(E12,E13)"] = rec_bl_e11
                r_bl_e11 = compare_vs_reference(
                    "E11+Blend(E12,E13)", rec_bl_e11, "E08", e08_oof, ctx
                )
                summary_rows.append(r_bl_e11)
                e13_rows.append(r_bl_e11)

    e12_df = pd.DataFrame(e12_rows)
    e13_df = pd.DataFrame(e13_rows)
    summary_df = pd.DataFrame(summary_rows)
    e12_df.to_csv(out_dir / "e12_l9_comparison.csv", index=False)
    e13_df.to_csv(out_dir / "e13_dl_comparison.csv", index=False)
    summary_df.to_csv(out_dir / "tv3_improvements_summary.csv", index=False)

    foods_df = compute_foods_store_bias_table(models_oof, ctx)
    trend_wape_df = compute_trend_wape_diagnostics(models_oof, ctx)
    foods_df.to_csv(out_dir / "foods_store_bias.csv", index=False)
    trend_wape_df.to_csv(out_dir / "trend_wape_diagnostics.csv", index=False)

    _plot_l9_comparison(
        out_dir / "e13_l9_comparison.png",
        e08_l9_folds,
        e12_l9_folds,
        e13_l9_folds,
        summary_df,
    )

    e12_meta_path = paths.models_dir / "e12_l9_reconciled_meta.json"
    if e12_meta_path.exists() and e12_raw is not None:
        e12_meta = json.loads(e12_meta_path.read_text("utf-8"))
        e12_meta["nested_lofo_lambdas_e08"] = lams_e12_e08
        e12_meta["nested_lofo_lambdas_e11"] = lams_e12_e11
        e12_meta["nested_lofo_cold_start_alphas"] = alphas_cs
        e12_meta_path.write_text(
            json.dumps(e12_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    e13_meta_path = paths.models_dir / "e13_mlp_l9_meta.json"
    if e13_meta_path.exists() and e13_raw is not None:
        e13_meta = json.loads(e13_meta_path.read_text("utf-8"))
        e13_meta["nested_lofo_lambdas_e08"] = lams_e13_e08
        e13_meta["nested_lofo_lambdas_e11"] = lams_e13_e11
        e13_meta["nested_lofo_blend_choices_w_dl_lam"] = [[w, lm] for w, lm in bl_choices_e08]
        e13_meta["nested_lofo_blend_choices_e11_w_dl_lam"] = [[w, lm] for w, lm in bl_choices_e11]
        e13_meta_path.write_text(
            json.dumps(e13_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("=== TV3 IMPROVEMENTS SUMMARY (NO RETRAIN) ===")
    print(
        summary_df[
            [
                "model",
                "wrmsse_mean",
                "fold_4",
                "delta_vs_ref",
                "ci_low",
                "ci_high",
                "wins_vs_ref",
                "dm_p",
                "foods_neg_stores",
                "wi2_rmsse",
            ]
        ].to_string(index=False)
    )
    print("=== FOODS STORE BIAS (%) ===")
    print(foods_df.to_string(index=False))
    print("=== TREND LAG & 28D WAPE (%) ===")
    print(trend_wape_df.to_string(index=False))
    return {
        "summary": summary_df,
        "foods_bias": foods_df,
        "trend_wape": trend_wape_df,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m m5_forecasting.improvements")
    parser.add_argument(
        "--steps", default="e11,e12", help="Comma-separated steps: e11,e12,summary"
    )
    args = parser.parse_args(argv)
    steps = {s.strip().lower() for s in args.steps.split(",") if s.strip()}

    paths = M5Paths.from_root()
    ctx = load_stage5_context(paths)
    if "e11" in steps:
        run_e11_and_dir(ctx, paths)
    if "e12" in steps:
        run_e12_l9(ctx, paths)
    if "summary" in steps:
        refresh_improvements_summary(ctx, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Headless M5 exploratory data analysis: UNV-03 SBC audit and 4 300-DPI figures."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl

from m5_forecasting.config import (
    MemoryMonitor,
    get_memory_stats,
    get_repo_root,
    load_yaml,
    resolve_work_paths,
)
from m5_forecasting.day1_probe import (
    CALENDAR_FILENAME,
    SALES_FILENAME,
    SELL_PRICES_FILENAME,
)

matplotlib.use("Agg")

SBC_CLASSES: tuple[str, ...] = ("Smooth", "Erratic", "Intermittent", "Lumpy")
EDA_FIGURE_FILENAMES: tuple[str, ...] = (
    "eda_01_hierarchy_revenue_pareto.png",
    "eda_02_sbc_intermittency_matrix.png",
    "eda_03_calendar_snap_seasonality.png",
    "eda_04_price_prerelease_lifecycle.png",
)
MAX_PNG_BYTES: int = 950_000

_CAT_COLORS: dict[str, str] = {
    "FOODS": "#1b6ca8",
    "HOUSEHOLD": "#2a9d8f",
    "HOBBIES": "#e76f51",
}
_SBC_COLORS: dict[str, str] = {
    "Smooth": "#2a9d8f",
    "Erratic": "#e9a03b",
    "Intermittent": "#264653",
    "Lumpy": "#e76f51",
}


def _ensure_polars_df(df: Any, name: str) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    if hasattr(df, "to_dict") and hasattr(df, "columns"):
        return pl.from_pandas(df)
    raise TypeError(f"Expected polars.DataFrame for {name}, got {type(df).__name__}")


def _load_sbc_thresholds(
    adi_threshold: float | None = None,
    cv2_threshold: float | None = None,
) -> tuple[float, float]:
    adi_val = 1.32
    cv2_val = 0.49
    try:
        cfg_path = get_repo_root() / "configs" / "eval_inventory.yaml"
        if cfg_path.is_file():
            cfg = load_yaml(cfg_path)
            sbc_cfg = cfg.get("sbc_thresholds", {})
            if isinstance(sbc_cfg, dict):
                adi_val = float(sbc_cfg.get("adi", adi_val))
                cv2_val = float(sbc_cfg.get("cv2", cv2_val))
    except OSError:
        pass

    if adi_threshold is not None:
        adi_val = float(adi_threshold)
    if cv2_threshold is not None:
        cv2_val = float(cv2_threshold)
    return adi_val, cv2_val


def _generate_synthetic_eda_data(
    output_dir: Path,
    seed: int = 42,
    n_days: int = 120,
) -> dict[str, Any]:
    """Create isolated synthetic M5 CSVs covering all 3 states, 3 categories, and 4 SBC regimes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start_dt = date(2015, 10, 1)
    weekday_names = [
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
    ]
    cal_rows: list[list[Any]] = []
    d_to_wk: dict[int, int] = {}
    for d_idx in range(1, n_days + 1):
        cur_dt = start_dt + timedelta(days=d_idx - 1)
        wm_yr_wk = 11535 + (d_idx - 1) // 7
        d_to_wk[d_idx] = wm_yr_wk
        wday = ((cur_dt.weekday() + 2) % 7) + 1
        weekday = weekday_names[wday - 1]
        ev1_name = "Christmas" if (cur_dt.month == 12 and cur_dt.day == 25) else ""
        ev1_type = "National" if ev1_name else ""
        snap_ca = 1 if cur_dt.day <= 10 else 0
        snap_tx = 1 if cur_dt.day in (1, 3, 5, 7, 9, 11, 12, 13, 14, 15) else 0
        snap_wi = 1 if cur_dt.day in (2, 3, 5, 6, 8, 9, 11, 12, 14, 15) else 0
        cal_rows.append(
            [
                cur_dt.isoformat(),
                wm_yr_wk,
                weekday,
                wday,
                cur_dt.month,
                cur_dt.year,
                f"d_{d_idx}",
                ev1_name,
                ev1_type,
                "",
                "",
                snap_ca,
                snap_tx,
                snap_wi,
            ]
        )

    with (output_dir / CALENDAR_FILENAME).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "date",
                "wm_yr_wk",
                "weekday",
                "wday",
                "month",
                "year",
                "d",
                "event_name_1",
                "event_type_1",
                "event_name_2",
                "event_type_2",
                "snap_CA",
                "snap_TX",
                "snap_WI",
            ]
        )
        writer.writerows(cal_rows)

    stores = ("CA_1", "TX_1", "WI_1")
    catalog = [
        ("FOODS_1_001", "FOODS_1", "FOODS", "Smooth"),
        ("FOODS_1_002", "FOODS_1", "FOODS", "Erratic"),
        ("FOODS_2_001", "FOODS_2", "FOODS", "Intermittent"),
        ("FOODS_3_001", "FOODS_3", "FOODS", "Lumpy"),
        ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD", "Smooth"),
        ("HOUSEHOLD_1_002", "HOUSEHOLD_1", "HOUSEHOLD", "Intermittent"),
        ("HOUSEHOLD_2_001", "HOUSEHOLD_2", "HOUSEHOLD", "Lumpy"),
        ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "Erratic"),
        ("HOBBIES_1_002", "HOBBIES_1", "HOBBIES", "Intermittent"),
        ("HOBBIES_2_001", "HOBBIES_2", "HOBBIES", "Lumpy"),
    ]

    unique_wks = sorted(set(d_to_wk.values()))
    day_headers = [f"d_{i}" for i in range(1, n_days + 1)]
    sales_rows: list[list[Any]] = []
    price_rows: list[list[Any]] = []

    for store_id in stores:
        state_id = store_id.split("_")[0]
        for idx, (item_id, dept_id, cat_id, regime) in enumerate(catalog):
            release_wk = unique_wks[min(idx % 4, len(unique_wks) - 1)]
            if regime == "Smooth":
                series = rng.integers(4, 8, size=n_days)
            elif regime == "Erratic":
                series = np.where(rng.random(n_days) < 0.5, 1, 18)
            elif regime == "Intermittent":
                series = np.where(rng.random(n_days) < 0.30, 4, 0)
            else:
                active_draw = np.where(rng.random(n_days) < 0.5, 1, 20)
                series = np.where(rng.random(n_days) < 0.25, active_draw, 0)

            for d_idx in range(1, n_days + 1):
                if d_to_wk[d_idx] < release_wk or cal_rows[d_idx - 1][7] == "Christmas":
                    series[d_idx - 1] = 0

            row_id = f"{item_id}_{store_id}_evaluation"
            sales_rows.append(
                [row_id, item_id, dept_id, cat_id, store_id, state_id, *series.tolist()]
            )

            base_price = round(float(rng.uniform(1.5, 14.0)), 2)
            for wk_idx, wk in enumerate(unique_wks):
                if wk < release_wk:
                    continue
                price_val = round(base_price * (1.0 - 0.05 * int(wk_idx > len(unique_wks) // 2)), 2)
                price_rows.append([store_id, item_id, wk, price_val])

    with (output_dir / SALES_FILENAME).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *day_headers]
        )
        writer.writerows(sales_rows)

    with (output_dir / SELL_PRICES_FILENAME).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["store_id", "item_id", "wm_yr_wk", "sell_price"])
        writer.writerows(price_rows)

    return {"n_series": len(sales_rows), "n_days": n_days, "data_raw_dir": str(output_dir)}


def _compute_sbc_core(
    sales_df: pl.DataFrame,
    prices_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    train_end_d: int = 1913,
    adi_threshold: float | None = None,
    cv2_threshold: float | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Vectorized UNV-03 SBC classification and 28-day USD revenue Pareto computation."""
    adi_thr, cv2_thr = _load_sbc_thresholds(adi_threshold, cv2_threshold)

    d_num_map = {int(c[2:]): c for c in sales_df.columns if c.startswith("d_") and c[2:].isdigit()}
    if not d_num_map:
        raise ValueError("sales_df must contain horizontal daily columns 'd_1..d_N'")

    max_avail_d = max(d_num_map)
    end_d = min(int(train_end_d), max_avail_d)
    if end_d < 1:
        raise ValueError(f"train_end_d must be >= 1, got {train_end_d}")

    ordered_days = [d for d in range(1, end_d + 1) if d in d_num_map]
    train_d_cols = [d_num_map[d] for d in ordered_days]
    n_days = len(train_d_cols)
    n_series = int(sales_df.height)
    if n_series == 0:
        raise ValueError("sales_df must contain at least 1 bottom series")

    y_mat = sales_df.select(train_d_cols).to_numpy().astype(np.float32, copy=False)
    y_nonneg = np.maximum(y_mat, np.float32(0.0))
    pos_mask = y_nonneg > 0.0
    has_pos = np.any(pos_mask, axis=1)
    idx0 = np.argmax(pos_mask, axis=1)  # 0-based index of t_{0,j}

    t0_d = np.where(has_pos, idx0 + 1, n_days + 1).astype(np.int32)
    active_len = np.where(has_pos, float(n_days) - idx0.astype(np.float64), 0.0)
    k_pos = np.sum(pos_mask, axis=1, dtype=np.int64)
    k_pos_f = k_pos.astype(np.float64)

    sum_pos = np.sum(y_nonneg, axis=1, dtype=np.float64)
    sum_sq_pos = np.einsum("ij,ij->i", y_nonneg, y_nonneg, dtype=np.float64)

    adi = np.where(k_pos > 0, active_len / np.maximum(k_pos_f, 1.0), float(n_days))
    mean_pos = np.where(k_pos > 0, sum_pos / np.maximum(k_pos_f, 1.0), 0.0)
    num_var = np.maximum(0.0, sum_sq_pos - (sum_pos * sum_pos) / np.maximum(k_pos_f, 1.0))
    var_pos = np.where(k_pos > 1, num_var / np.maximum(k_pos_f - 1.0, 1.0), 0.0)
    cv2 = np.where(
        (k_pos > 1) & (mean_pos > 0.0),
        var_pos / np.maximum(mean_pos * mean_pos, 1e-18),
        0.0,
    )
    active_zero_rate = np.where(
        has_pos & (active_len > 0.0),
        1.0 - (k_pos_f / np.maximum(active_len, 1.0)),
        1.0,
    )

    sbc_labels = np.empty(n_series, dtype="<U12")
    sbc_labels[(adi < adi_thr) & (cv2 < cv2_thr)] = "Smooth"
    sbc_labels[(adi < adi_thr) & (cv2 >= cv2_thr)] = "Erratic"
    sbc_labels[(adi >= adi_thr) & (cv2 < cv2_thr)] = "Intermittent"
    sbc_labels[(adi >= adi_thr) & (cv2 >= cv2_thr)] = "Lumpy"

    # 28-day trailing USD revenue window (d_1886..1913 when end_d=1913).
    w_len = min(28, n_days)
    w_start_d = ordered_days[-w_len]
    w_end_d = ordered_days[-1]
    y_w = y_nonneg[:, -w_len:].astype(np.float64)

    cal_w = (
        calendar_df.with_columns(
            pl.col("d").cast(pl.String).str.strip_prefix("d_").cast(pl.Int32).alias("_d_int"),
            pl.col("wm_yr_wk").cast(pl.Int32).alias("wm_yr_wk"),
        )
        .filter(pl.col("_d_int").is_in(ordered_days[-w_len:]))
        .select(["_d_int", "wm_yr_wk"])
        .sort("_d_int")
    )
    meta_idx = sales_df.select(
        ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ).with_row_index("_row_idx")
    prices_clean = prices_df.select(
        [
            pl.col("store_id").cast(pl.String),
            pl.col("item_id").cast(pl.String),
            pl.col("wm_yr_wk").cast(pl.Int32),
            pl.col("sell_price").cast(pl.Float64),
        ]
    )
    joined_p = (
        meta_idx.select(["_row_idx", "store_id", "item_id"])
        .join(cal_w, how="cross")
        .join(prices_clean, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .with_columns(pl.col("sell_price").fill_nan(0.0).fill_null(0.0))
        .sort(["_row_idx", "_d_int"])
    )
    p_w = joined_p["sell_price"].to_numpy().reshape(n_series, cal_w.height)
    v_bottom = np.sum(y_w * p_w, axis=1)
    total_rev = float(np.sum(v_bottom))

    sorted_rev_desc = np.sort(v_bottom)[::-1]
    cum_rev = np.cumsum(sorted_rev_desc)
    cum_share = cum_rev / total_rev if total_rev > 0.0 else np.zeros_like(cum_rev)

    def _top_pct_rev_share(pct: float) -> float:
        if total_rev <= 0.0:
            return 0.0
        k = max(1, min(n_series, int(round((pct / 100.0) * n_series))))
        return round(100.0 * float(cum_share[k - 1]), 4)

    def _skus_for_rev_pct(target_pct: float) -> tuple[int, float]:
        if total_rev <= 0.0:
            return n_series, 100.0
        idx_q = int(np.searchsorted(cum_share, target_pct / 100.0, side="left"))
        cnt = min(idx_q + 1, n_series)
        return cnt, round(100.0 * cnt / n_series, 4)

    cnt_50, pct_50 = _skus_for_rev_pct(50.0)
    cnt_80, pct_80 = _skus_for_rev_pct(80.0)
    cnt_90, pct_90 = _skus_for_rev_pct(90.0)

    asc_rev = sorted_rev_desc[::-1]
    if total_rev > 0.0 and n_series > 0:
        ranks = np.arange(1, n_series + 1, dtype=np.float64)
        gini = float(
            (2.0 * np.sum(ranks * asc_rev) / (n_series * total_rev)) - (n_series + 1.0) / n_series
        )
    else:
        gini = 0.0

    sbc_classes_summary: dict[str, dict[str, float | int]] = {}
    sbc_counts: dict[str, int] = {}
    sbc_pcts: dict[str, float] = {}
    for cls_name in SBC_CLASSES:
        mask = sbc_labels == cls_name
        cnt = int(np.sum(mask))
        pct = round(100.0 * cnt / n_series, 4)
        rev = float(np.sum(v_bottom[mask]))
        rev_pct = round(100.0 * rev / total_rev, 4) if total_rev > 0.0 else 0.0
        sbc_counts[cls_name] = cnt
        sbc_pcts[cls_name] = pct
        sbc_classes_summary[cls_name] = {
            "count": cnt,
            "pct": pct,
            "revenue_28d_usd": round(rev, 2),
            "revenue_share_pct": rev_pct,
        }

    cat_arr = np.asarray(sales_df["cat_id"].to_list(), dtype=str)
    state_arr = np.asarray(sales_df["state_id"].to_list(), dtype=str)

    by_category: dict[str, Any] = {}
    for cat_name in sorted(set(cat_arr.tolist())):
        cmask = cat_arr == cat_name
        c_cnt = int(np.sum(cmask))
        c_rev = float(np.sum(v_bottom[cmask]))
        c_sbc = {
            cls_name: round(
                100.0 * int(np.sum(cmask & (sbc_labels == cls_name))) / max(c_cnt, 1), 4
            )
            for cls_name in SBC_CLASSES
        }
        by_category[cat_name] = {
            "sku_count": c_cnt,
            "revenue_28d_usd": round(c_rev, 2),
            "revenue_share_pct": round(100.0 * c_rev / total_rev, 4) if total_rev > 0.0 else 0.0,
            "sbc_pcts": c_sbc,
        }

    by_state: dict[str, Any] = {}
    for st_name in sorted(set(state_arr.tolist())):
        smask = state_arr == st_name
        s_cnt = int(np.sum(smask))
        s_rev = float(np.sum(v_bottom[smask]))
        s_cats = {
            cat_name: round(float(np.sum(v_bottom[smask & (cat_arr == cat_name)])), 2)
            for cat_name in sorted(set(cat_arr.tolist()))
        }
        by_state[st_name] = {
            "sku_count": s_cnt,
            "revenue_28d_usd": round(s_rev, 2),
            "revenue_share_pct": round(100.0 * s_rev / total_rev, 4) if total_rev > 0.0 else 0.0,
            "category_revenue_28d_usd": s_cats,
        }

    intermittent_plus_lumpy_cnt = sbc_counts["Intermittent"] + sbc_counts["Lumpy"]
    intermittent_plus_lumpy_pct = round(100.0 * intermittent_plus_lumpy_cnt / n_series, 4)

    pos_t0 = t0_d[has_pos]
    audit_dict: dict[str, Any] = {
        "check": "UNV-03",
        "train_end_d": int(end_d),
        "revenue_window": {
            "start_d": int(w_start_d),
            "end_d": int(w_end_d),
            "days": int(w_len),
        },
        "thresholds": {
            "adi": float(adi_thr),
            "cv2": float(cv2_thr),
        },
        "n_series": n_series,
        "all_zero_series_count": int(np.sum(~has_pos)),
        "leading_zero_trim": {
            "trimmed_series_count": int(np.sum(t0_d > 1)),
            "trimmed_series_pct": round(100.0 * float(np.mean(t0_d > 1)), 4),
            "mean_t0_d": round(float(np.mean(pos_t0)) if pos_t0.size > 0 else float(n_days), 2),
            "median_t0_d": round(float(np.median(pos_t0)) if pos_t0.size > 0 else float(n_days), 2),
            "max_t0_d": int(np.max(pos_t0)) if pos_t0.size > 0 else int(n_days),
            "mean_active_zero_rate_pct": round(100.0 * float(np.mean(active_zero_rate)), 4),
        },
        "sbc_classes": sbc_classes_summary,
        "sbc_counts": sbc_counts,
        "sbc_pcts": sbc_pcts,
        "intermittent_plus_lumpy_count": int(intermittent_plus_lumpy_cnt),
        "intermittent_plus_lumpy_pct": intermittent_plus_lumpy_pct,
        "pareto_28d_usd": {
            "total_revenue_usd": round(total_rev, 2),
            "top_5pct_sku_revenue_share_pct": _top_pct_rev_share(5.0),
            "top_10pct_sku_revenue_share_pct": _top_pct_rev_share(10.0),
            "top_20pct_sku_revenue_share_pct": _top_pct_rev_share(20.0),
            "top_50pct_sku_revenue_share_pct": _top_pct_rev_share(50.0),
            "count_skus_for_50pct_revenue": int(cnt_50),
            "pct_skus_for_50pct_revenue": pct_50,
            "count_skus_for_80pct_revenue": int(cnt_80),
            "pct_skus_for_80pct_revenue": pct_80,
            "count_skus_for_90pct_revenue": int(cnt_90),
            "pct_skus_for_90pct_revenue": pct_90,
            "zero_revenue_28d_sku_count": int(np.sum(v_bottom <= 0.0)),
            "gini_coefficient": round(gini, 4),
        },
        "by_category": by_category,
        "by_state": by_state,
    }

    arrays: dict[str, np.ndarray] = {
        "adi": adi,
        "cv2": cv2,
        "t0_d": t0_d,
        "has_pos": has_pos,
        "sbc_labels": sbc_labels,
        "v_bottom": v_bottom,
        "cum_share": cum_share,
        "cat_arr": cat_arr,
        "state_arr": state_arr,
    }
    return audit_dict, arrays


def compute_sbc_audit(
    sales_df: pl.DataFrame,
    prices_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    train_end_d: int = 1913,
    *,
    adi_threshold: float | None = None,
    cv2_threshold: float | None = None,
    output_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Close UNV-03: post-t0 SBC classification (ADI=1.32, CV^2=0.49) & 28d USD revenue Pareto."""
    s_df = _ensure_polars_df(sales_df, "sales_df")
    p_df = _ensure_polars_df(prices_df, "prices_df")
    c_df = _ensure_polars_df(calendar_df, "calendar_df")

    audit_dict, _ = _compute_sbc_core(
        sales_df=s_df,
        prices_df=p_df,
        calendar_df=c_df,
        train_end_d=train_end_d,
        adi_threshold=adi_threshold,
        cv2_threshold=cv2_threshold,
    )

    target_path = output_path
    if target_path is None and output_dir is not None:
        out_d = Path(output_dir)
        target_path = (
            out_d / "sbc_audit.json"
            if out_d.name == "metrics"
            else out_d / "metrics" / "sbc_audit.json"
        )
    if target_path is not None:
        out_file = Path(target_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(audit_dict, indent=2), encoding="utf-8")

    return audit_dict


def _save_figure_300dpi(fig: Any, out_path: Path, max_bytes: int = MAX_PNG_BYTES) -> int:
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    size_bytes = int(out_path.stat().st_size)
    if size_bytes >= max_bytes:
        w_in, h_in = fig.get_size_inches()
        for scale in (0.85, 0.72, 0.60):
            fig.set_size_inches(w_in * scale, h_in * scale)
            fig.savefig(out_path, dpi=300)
            size_bytes = int(out_path.stat().st_size)
            if size_bytes < max_bytes:
                break
    plt.close(fig)
    if size_bytes >= max_bytes:
        raise RuntimeError(
            f"Generated PNG {out_path.name} ({size_bytes} B) exceeds {max_bytes} B cap"
        )
    return size_bytes


def _plot_01_hierarchy_revenue_pareto(
    audit: dict[str, Any],
    arrays: dict[str, np.ndarray],
    out_path: Path,
) -> int:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)

    states = sorted(audit["by_state"].keys())
    cats = [c for c in ("FOODS", "HOUSEHOLD", "HOBBIES") if c in audit["by_category"]]
    if not cats:
        cats = sorted(audit["by_category"].keys())

    total_rev = max(float(audit["pareto_28d_usd"]["total_revenue_usd"]), 1e-9)
    scale_div = 1e6 if total_rev >= 1e6 else 1e3
    unit_lbl = "USD ($M)" if scale_div == 1e6 else "USD ($K)"

    x = np.arange(len(states))
    bottoms = np.zeros(len(states), dtype=np.float64)
    for cat in cats:
        vals = np.array(
            [
                float(audit["by_state"][st]["category_revenue_28d_usd"].get(cat, 0.0)) / scale_div
                for st in states
            ],
            dtype=np.float64,
        )
        ax1.bar(
            x,
            vals,
            width=0.55,
            bottom=bottoms,
            label=cat,
            color=_CAT_COLORS.get(cat, "#4c72b0"),
            edgecolor="white",
            linewidth=0.8,
        )
        bottoms += vals

    for idx, st in enumerate(states):
        share_pct = float(audit["by_state"][st]["revenue_share_pct"])
        ax1.text(
            x[idx],
            bottoms[idx] * 1.015,
            f"{share_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    w_info = audit["revenue_window"]
    ax1.set_xticks(x)
    ax1.set_xticklabels(states, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel(f"28-Day Revenue ({unit_lbl})", fontsize=9.5)
    ax1.set_ylim(0, max(float(np.max(bottoms)) * 1.16, 1e-3))
    ax1.set_title(
        f"A. State x Category USD Revenue (d_{w_info['start_d']}..d_{w_info['end_d']})\n"
        "12-Level WRMSSE: 42,840 series (L1-L5 = 41.7% weight)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    cum_share = arrays["cum_share"]
    n_series = cum_share.size
    n_pts = min(400, n_series)
    sample_idx = np.unique(np.linspace(0, n_series - 1, n_pts, dtype=np.int64))
    sku_pct = np.concatenate(([0.0], 100.0 * (sample_idx + 1) / n_series))
    rev_pct = np.concatenate(([0.0], 100.0 * cum_share[sample_idx]))

    ax2.plot(sku_pct, rev_pct, color="#1b6ca8", linewidth=2.2, label="Cumulative USD Revenue")
    ax2.fill_between(sku_pct, rev_pct, sku_pct, color="#1b6ca8", alpha=0.10)
    ax2.plot(
        [0, 100], [0, 100], linestyle=":", color="#777777", linewidth=1.2, label="Equality Line"
    )

    pareto = audit["pareto_28d_usd"]
    p80 = float(pareto["pct_skus_for_80pct_revenue"])
    top20 = float(pareto["top_20pct_sku_revenue_share_pct"])
    gini = float(pareto["gini_coefficient"])

    ax2.axhline(80.0, color="#e76f51", linestyle="--", linewidth=1.1)
    ax2.axvline(p80, color="#e76f51", linestyle="--", linewidth=1.1)
    ax2.scatter([20.0, p80], [top20, 80.0], color="#e76f51", zorder=5, s=28)

    summary_txt = (
        f"Top 20% SKUs -> {top20:.1f}% USD\n"
        f"80% USD -> {p80:.1f}% SKUs\n"
        f"Gini = {gini:.3f} (N = {n_series:,})"
    )
    ax2.text(
        0.96,
        0.18,
        summary_txt,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
    )
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Cumulative % of Bottom SKUs (Ranked by USD)", fontsize=9.5)
    ax2.set_ylabel("Cumulative % of 28-Day USD Revenue", fontsize=9.5)
    ax2.set_title(
        "B. Bottom-Level SKU Dollar-Weight Concentration\n"
        "(Motivating Revenue-Weighted WRMSSE & Stratified SHAP)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    return _save_figure_300dpi(fig, out_path)


def _plot_02_sbc_intermittency_matrix(
    audit: dict[str, Any],
    arrays: dict[str, np.ndarray],
    out_path: Path,
    seed: int = 42,
) -> int:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)

    adi = arrays["adi"]
    cv2 = arrays["cv2"]
    labels = arrays["sbc_labels"]
    adi_thr = float(audit["thresholds"]["adi"])
    cv2_thr = float(audit["thresholds"]["cv2"])

    rng = np.random.default_rng(seed)
    n_total = adi.size
    max_sample = min(1600, n_total)
    sample_indices: list[np.ndarray] = []
    for cls_name in SBC_CLASSES:
        cls_idx = np.flatnonzero(labels == cls_name)
        if cls_idx.size == 0:
            continue
        quota = max(1, int(round(max_sample * (cls_idx.size / n_total))))
        take = min(cls_idx.size, quota)
        chosen = rng.choice(cls_idx, size=take, replace=False)
        sample_indices.append(chosen)

    adi_cap, cv2_cap = 12.0, 2.5
    for cls_name in SBC_CLASSES:
        cls_pts = [arr for arr in sample_indices if labels[arr[0]] == cls_name]
        if not cls_pts:
            continue
        idx_c = cls_pts[0]
        x_vals = np.clip(adi[idx_c], 1.0, adi_cap)
        y_vals = np.clip(cv2[idx_c], 0.0, cv2_cap)
        pct_cls = float(audit["sbc_pcts"][cls_name])
        ax1.scatter(
            x_vals,
            y_vals,
            s=11,
            alpha=0.65,
            color=_SBC_COLORS[cls_name],
            edgecolors="none",
            label=f"{cls_name} ({pct_cls:.1f}%)",
        )

    ax1.axvline(adi_thr, color="#111111", linestyle="--", linewidth=1.2)
    ax1.axhline(cv2_thr, color="#111111", linestyle="--", linewidth=1.2)
    ax1.text(
        adi_thr + 0.15,
        cv2_cap * 0.94,
        f"ADI = {adi_thr:.2f}",
        fontsize=8,
        fontweight="bold",
        color="#111111",
    )
    ax1.text(
        adi_cap * 0.97,
        cv2_thr + 0.05,
        f"CV² = {cv2_thr:.2f}",
        fontsize=8,
        fontweight="bold",
        ha="right",
        color="#111111",
    )

    ax1.set_xlim(0.95, adi_cap + 0.3)
    ax1.set_ylim(-0.04, cv2_cap + 0.12)
    ax1.set_xlabel("Average Demand Interval — ADI (Clipped at 12)", fontsize=9.5)
    ax1.set_ylabel("Squared Coeff. of Variation — CV² (Clipped at 2.5)", fontsize=9.5)
    il_pct = float(audit["intermittent_plus_lumpy_pct"])
    ax1.set_title(
        f"A. Post-t₀ SBC Matrix (d_1..d_{audit['train_end_d']})\n"
        f"Intermittent + Lumpy = {il_pct:.1f}% of Bottom SKUs",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8, loc="upper right")

    x = np.arange(len(SBC_CLASSES))
    width = 0.36
    sku_shares = [float(audit["sbc_classes"][c]["pct"]) for c in SBC_CLASSES]
    rev_shares = [float(audit["sbc_classes"][c]["revenue_share_pct"]) for c in SBC_CLASSES]

    b1 = ax2.bar(
        x - width / 2,
        sku_shares,
        width=width,
        color="#264653",
        label="% of SKUs (Count)",
    )
    b2 = ax2.bar(
        x + width / 2,
        rev_shares,
        width=width,
        color="#e76f51",
        label="% of 28d USD Revenue",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = float(bar.get_height())
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(SBC_CLASSES, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Share (%)", fontsize=9.5)
    ax2.set_ylim(0, max(*sku_shares, *rev_shares, 10.0) * 1.18)
    ax2.set_title(
        "B. SKU Count vs Dollar-Weight Share by SBC Class\n"
        "(Why Tweedie Log-Link Outperforms L2 & MAE)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    return _save_figure_300dpi(fig, out_path)


def _plot_03_calendar_snap_seasonality(
    sales_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    train_end_d: int,
    out_path: Path,
) -> int:
    import matplotlib.pyplot as plt

    d_cols = [
        c
        for c in sales_df.columns
        if c.startswith("d_") and c[2:].isdigit() and int(c[2:]) <= train_end_d
    ]
    state_cat_wide = sales_df.group_by(["state_id", "cat_id"]).agg(
        [pl.col(c).sum().cast(pl.Float64) for c in d_cols]
    )
    state_cat_long = state_cat_wide.unpivot(
        index=["state_id", "cat_id"],
        on=d_cols,
        variable_name="d",
        value_name="units",
    )
    cal_sub = calendar_df.select(
        [
            pl.col("d").cast(pl.String),
            pl.col("date").cast(pl.String),
            pl.col("wday").cast(pl.Int8),
            pl.col("month").cast(pl.Int8),
            pl.col("snap_CA").cast(pl.Int8),
            pl.col("snap_TX").cast(pl.Int8),
            pl.col("snap_WI").cast(pl.Int8),
        ]
    )
    daily = state_cat_long.join(cal_sub, on="d", how="left").with_columns(
        pl.when(pl.col("state_id") == "CA")
        .then(pl.col("snap_CA"))
        .when(pl.col("state_id") == "TX")
        .then(pl.col("snap_TX"))
        .otherwise(pl.col("snap_WI"))
        .cast(pl.Int8)
        .alias("snap_active"),
        pl.col("date").str.ends_with("-12-25").alias("is_xmas"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)

    # Panel A: Day-of-week index by category (wday 1=Sat .. 7=Fri).
    cat_daily = daily.group_by(["cat_id", "d", "wday", "is_xmas"]).agg(
        pl.col("units").sum().alias("units")
    )
    wday_stats = (
        cat_daily.group_by(["cat_id", "wday"])
        .agg(pl.col("units").mean().alias("mean_units"))
        .sort(["cat_id", "wday"])
    )
    cat_means = cat_daily.group_by("cat_id").agg(pl.col("units").mean().alias("overall_mean"))
    wday_norm = wday_stats.join(cat_means, on="cat_id", how="left").with_columns(
        (pl.col("mean_units") / pl.max_horizontal(pl.col("overall_mean"), pl.lit(1e-9))).alias(
            "seasonality_idx"
        )
    )

    wday_labels = ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
    cats_present = [
        c for c in ("FOODS", "HOUSEHOLD", "HOBBIES") if c in set(cat_means["cat_id"].to_list())
    ]
    for cat in cats_present:
        sub = wday_norm.filter(pl.col("cat_id") == cat).sort("wday")
        ax1.plot(
            sub["wday"].to_numpy(),
            sub["seasonality_idx"].to_numpy(),
            marker="o",
            markersize=5,
            linewidth=2.0,
            color=_CAT_COLORS.get(cat, "#4c72b0"),
            label=cat,
        )

    tot_daily = cat_daily.group_by(["d", "is_xmas"]).agg(pl.col("units").sum().alias("units"))
    xmas_rows = tot_daily.filter(pl.col("is_xmas"))
    non_xmas_mean = float(tot_daily.filter(~pl.col("is_xmas"))["units"].mean() or 1.0)
    if xmas_rows.height > 0 and non_xmas_mean > 0:
        xmas_mean = float(xmas_rows["units"].mean() or 0.0)
        xmas_drop_pct = 100.0 * (xmas_mean / non_xmas_mean - 1.0)
        note_txt = f"Dec 25 Closure Effect: {xmas_drop_pct:.1f}% vs daily mean\n(Captured via is_christmas & lag_364)"
    else:
        note_txt = (
            "Weekend surge across all 3 categories\n(Captured via wday, is_weekend & lag_364)"
        )

    ax1.axhline(1.0, color="#777777", linestyle=":", linewidth=1.1)
    ax1.set_xticks(range(1, 8))
    ax1.set_xticklabels(wday_labels, fontsize=9)
    ax1.set_ylabel("Normalized Demand Index (1.0 = Mean)", fontsize=9.5)
    ax1.set_title(
        "A. Weekly Seasonality Profile by Category\n(Saturday-Sunday Peak vs Mid-Week Trough)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.text(
        0.97,
        0.95,
        note_txt,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff8f0", "edgecolor": "#e76f51"},
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel B: State x Category SNAP demand lift (%).
    snap_grp = daily.group_by(["state_id", "cat_id", "snap_active"]).agg(
        pl.col("units").mean().alias("mean_units")
    )
    snap_0 = snap_grp.filter(pl.col("snap_active") == 0).select(
        ["state_id", "cat_id", pl.col("mean_units").alias("m0")]
    )
    snap_1 = snap_grp.filter(pl.col("snap_active") == 1).select(
        ["state_id", "cat_id", pl.col("mean_units").alias("m1")]
    )
    snap_lift_df = snap_0.join(snap_1, on=["state_id", "cat_id"], how="inner").with_columns(
        (100.0 * (pl.col("m1") / pl.max_horizontal(pl.col("m0"), pl.lit(1e-9)) - 1.0)).alias(
            "lift_pct"
        )
    )

    states = sorted(set(daily["state_id"].to_list()))
    x_st = np.arange(len(states))
    bar_w = 0.25
    offsets = np.linspace(-bar_w, bar_w, max(len(cats_present), 1))
    all_lifts: list[float] = []
    for idx_c, cat in enumerate(cats_present):
        lifts: list[float] = []
        for st in states:
            row = snap_lift_df.filter((pl.col("state_id") == st) & (pl.col("cat_id") == cat))
            val = float(row["lift_pct"][0]) if row.height > 0 else 0.0
            lifts.append(val)
            all_lifts.append(val)
        bars = ax2.bar(
            x_st + offsets[idx_c],
            lifts,
            width=bar_w,
            color=_CAT_COLORS.get(cat, "#4c72b0"),
            label=cat,
        )
        for bar in bars:
            h = float(bar.get_height())
            va = "bottom" if h >= 0 else "top"
            y_pos = h + (0.35 if h >= 0 else -0.35)
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{h:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.5,
            )

    ax2.axhline(0.0, color="#444444", linewidth=1.0)
    ax2.set_xticks(x_st)
    ax2.set_xticklabels(states, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Mean Demand Lift on SNAP=1 vs SNAP=0 (%)", fontsize=9.5)
    min_l = min(all_lifts, default=0.0)
    max_l = max(all_lifts, default=10.0)
    ax2.set_ylim(min(min_l * 1.35, -2.5), max(max_l * 1.25, 5.0))
    ax2.set_title(
        "B. State-Specific SNAP Disbursement Lift\n(Concentrated in FOODS Across CA, TX, WI)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    return _save_figure_300dpi(fig, out_path)


def _plot_04_price_prerelease_lifecycle(
    sales_df: pl.DataFrame,
    prices_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    arrays: dict[str, np.ndarray],
    train_end_d: int,
    out_path: Path,
) -> int:
    import matplotlib.pyplot as plt

    n_series = int(sales_df.height)
    cal_train = (
        calendar_df.with_columns(
            pl.col("d").cast(pl.String).str.strip_prefix("d_").cast(pl.Int32).alias("_d_int"),
            pl.col("wm_yr_wk").cast(pl.Int32).alias("wm_yr_wk"),
        )
        .filter(pl.col("_d_int") <= train_end_d)
        .sort("_d_int")
    )
    days_arr = cal_train["_d_int"].to_numpy()
    wks_arr = cal_train["wm_yr_wk"].to_numpy()

    sku_price_stats = (
        prices_df.filter(pl.col("sell_price").is_not_null())
        .group_by(["store_id", "item_id"])
        .agg(
            [
                pl.col("wm_yr_wk").min().cast(pl.Int32).alias("release_wm_yr_wk"),
                pl.col("sell_price").cast(pl.Float64).median().alias("median_price"),
            ]
        )
    )
    meta_joined = sales_df.select(["store_id", "item_id", "cat_id"]).join(
        sku_price_stats, on=["store_id", "item_id"], how="left"
    )
    min_wk = int(wks_arr.min()) if wks_arr.size > 0 else 11101
    rel_wks = meta_joined["release_wm_yr_wk"].fill_null(min_wk).to_numpy()
    rel_wks_sorted = np.sort(rel_wks)
    active_by_price_pct = 100.0 * np.searchsorted(rel_wks_sorted, wks_arr, side="right") / n_series

    t0_sorted = np.sort(arrays["t0_d"])
    active_by_t0_pct = 100.0 * np.searchsorted(t0_sorted, days_arr, side="right") / n_series
    prerelease_dropped_pct = float(100.0 - np.mean(active_by_price_pct))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)

    ax1.plot(
        days_arr,
        active_by_price_pct,
        color="#1b6ca8",
        linewidth=2.1,
        label="Price-Released (wm_yr_wk >= release_wk)",
    )
    ax1.plot(
        days_arr,
        active_by_t0_pct,
        color="#e76f51",
        linewidth=1.8,
        linestyle="--",
        label="First Sale Observed (d >= t₀)",
    )
    ax1.fill_between(
        days_arr,
        active_by_price_pct,
        100.0,
        color="#264653",
        alpha=0.13,
        label=f"Pre-Release Zeros Trimmed ({prerelease_dropped_pct:.1f}%)",
    )
    ax1.set_xlim(int(days_arr.min()), int(days_arr.max()))
    ax1.set_ylim(0, 104)
    ax1.set_xlabel("M5 Day Index (d)", fontsize=9.5)
    ax1.set_ylabel("% of 30,490 Bottom SKUs Active", fontsize=9.5)
    ax1.set_title(
        "A. Catalog Rollout & Pre-Release Zero Trimming\n"
        "(Separating release_wm_yr_wk ETL Trim vs WRMSSE t₀)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8, loc="lower right")

    cats = [
        c for c in ("FOODS", "HOUSEHOLD", "HOBBIES") if c in set(meta_joined["cat_id"].to_list())
    ]
    price_groups: list[np.ndarray] = []
    for cat in cats:
        vals = (
            meta_joined.filter((pl.col("cat_id") == cat) & pl.col("median_price").is_not_null())[
                "median_price"
            ]
            .to_numpy()
            .astype(np.float64)
        )
        price_groups.append(vals if vals.size > 0 else np.array([0.0]))

    mpl_parts = matplotlib.__version__.split(".")
    mpl_ver = (
        int(mpl_parts[0]) if len(mpl_parts) > 0 and mpl_parts[0].isdigit() else 3,
        int(mpl_parts[1]) if len(mpl_parts) > 1 and mpl_parts[1].isdigit() else 8,
    )
    orient_kw: dict[str, Any] = (
        {"orientation": "horizontal"} if mpl_ver >= (3, 10) else {"vert": False}
    )
    bp = ax2.boxplot(
        price_groups,
        **orient_kw,
        tick_labels=cats,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": "#111111", "linewidth": 2.0},
    )
    for patch, cat in zip(bp["boxes"], cats, strict=True):
        patch.set_facecolor(_CAT_COLORS.get(cat, "#4c72b0"))
        patch.set_alpha(0.75)

    max_whisker = 1.0
    for idx_c, vals in enumerate(price_groups, start=1):
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))
        max_whisker = max(max_whisker, p95)
        ax2.text(
            p95 + 0.25,
            idx_c,
            f"Med ${med:.2f} (P95 ${p95:.2f})",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color="#222222",
        )

    ax2.set_xlim(0, max_whisker * 1.42)
    ax2.set_xlabel("SKU Median Sell Price (USD, Whiskers = P5–P95)", fontsize=9.5)
    ax2.set_title(
        "B. Sell Price Distribution Across Categories\n"
        "(Causal Expanding & 4w/52w Momentum Features)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    return _save_figure_300dpi(fig, out_path)


def run_eda_plots(
    data_raw_dir: Path | None = None,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
    sbc_audit: bool = True,
    synthetic: bool = False,
    work_dir: Path | None = None,
    train_end_d: int = 1913,
    seed: int = 42,
) -> dict[str, Any]:
    """Run UNV-03 SBC audit and generate all 4 300-DPI EDA figures (<950 KB each)."""
    t_start = time.perf_counter()
    timings_sec: dict[str, float] = {}
    monitor = MemoryMonitor().start()

    repo_root = get_repo_root()
    base_wp = resolve_work_paths(repo_root=repo_root, work_dir=work_dir)
    candidate_raw = Path(data_raw_dir) if data_raw_dir is not None else base_wp.data_raw_dir
    raw_present = all(
        (candidate_raw / fname).is_file()
        for fname in (SALES_FILENAME, CALENDAR_FILENAME, SELL_PRICES_FILENAME)
    )
    use_synthetic = bool(synthetic) or (not raw_present)

    if use_synthetic:
        isolated_root = (
            Path(work_dir)
            if work_dir is not None
            else (
                Path(output_dir) / "_synthetic_work"
                if output_dir is not None
                else repo_root / "outputs" / "eda_synthetic"
            )
        )
        effective_raw = (
            Path(data_raw_dir)
            if (
                data_raw_dir is not None
                and Path(data_raw_dir).resolve() != (repo_root / "data_raw").resolve()
            )
            else (isolated_root / "data_raw")
        )
        if not all(
            (effective_raw / fname).is_file()
            for fname in (SALES_FILENAME, CALENDAR_FILENAME, SELL_PRICES_FILENAME)
        ):
            t0 = time.perf_counter()
            _generate_synthetic_eda_data(effective_raw, seed=seed)
            timings_sec["synthetic_gen"] = round(time.perf_counter() - t0, 4)
        effective_out = Path(output_dir) if output_dir is not None else (isolated_root / "outputs")
    else:
        effective_raw = candidate_raw
        effective_out = Path(output_dir) if output_dir is not None else base_wp.outputs_dir

    effective_figs = Path(figures_dir) if figures_dir is not None else (effective_out / "figures")
    effective_figs.mkdir(parents=True, exist_ok=True)
    effective_out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    calendar_df = pl.read_csv(effective_raw / CALENDAR_FILENAME, null_values=["NA", ""])
    prices_df = pl.read_csv(
        effective_raw / SELL_PRICES_FILENAME,
        schema_overrides={
            "store_id": pl.String,
            "item_id": pl.String,
            "wm_yr_wk": pl.Int16,
            "sell_price": pl.Float32,
        },
    )
    sales_header = pl.read_csv(effective_raw / SALES_FILENAME, n_rows=0).columns
    d_overrides = {c: pl.Int32 for c in sales_header if c.startswith("d_") and c[2:].isdigit()}
    sales_df = pl.read_csv(
        effective_raw / SALES_FILENAME,
        schema_overrides={
            "id": pl.String,
            "item_id": pl.String,
            "dept_id": pl.String,
            "cat_id": pl.String,
            "store_id": pl.String,
            "state_id": pl.String,
            **d_overrides,
        },
    )
    timings_sec["load_csvs"] = round(time.perf_counter() - t0, 4)
    monitor.snapshot("after_load_csvs")

    t0 = time.perf_counter()
    audit_dict, arrays = _compute_sbc_core(
        sales_df=sales_df,
        prices_df=prices_df,
        calendar_df=calendar_df,
        train_end_d=train_end_d,
    )
    sbc_audit_path: Path | None = None
    if sbc_audit:
        sbc_audit_path = effective_out / "metrics" / "sbc_audit.json"
        sbc_audit_path.parent.mkdir(parents=True, exist_ok=True)
        sbc_audit_path.write_text(json.dumps(audit_dict, indent=2), encoding="utf-8")
    timings_sec["sbc_audit"] = round(time.perf_counter() - t0, 4)
    monitor.snapshot("after_sbc_audit")

    effective_end_d = int(audit_dict["train_end_d"])
    t0 = time.perf_counter()
    fig_paths = [effective_figs / fname for fname in EDA_FIGURE_FILENAMES]
    s1 = _plot_01_hierarchy_revenue_pareto(audit_dict, arrays, fig_paths[0])
    s2 = _plot_02_sbc_intermittency_matrix(audit_dict, arrays, fig_paths[1], seed=seed)
    s3 = _plot_03_calendar_snap_seasonality(sales_df, calendar_df, effective_end_d, fig_paths[2])
    s4 = _plot_04_price_prerelease_lifecycle(
        sales_df, prices_df, calendar_df, arrays, effective_end_d, fig_paths[3]
    )
    timings_sec["render_figures"] = round(time.perf_counter() - t0, 4)
    timings_sec["total"] = round(time.perf_counter() - t_start, 4)
    monitor.snapshot("after_figures")

    mem_stats = get_memory_stats()
    peak_rss_gb = max(float(mem_stats.get("peak_rss_gb") or 0.0), float(monitor.peak_rss_gb))

    figures_report = {
        fname: {"path": str(fpath), "size_bytes": int(fsize)}
        for fname, fpath, fsize in zip(
            EDA_FIGURE_FILENAMES, fig_paths, (s1, s2, s3, s4), strict=True
        )
    }

    return {
        "synthetic": use_synthetic,
        "data_raw_dir": str(effective_raw),
        "output_dir": str(effective_out),
        "figures_dir": str(effective_figs),
        "sbc_audit_path": str(sbc_audit_path) if sbc_audit_path is not None else None,
        "sbc_audit": audit_dict,
        "figures": figures_report,
        "peak_rss_gb": round(peak_rss_gb, 4),
        "timings_sec": timings_sec,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.eda_plots",
        description="Run UNV-03 SBC audit and generate 4 300-DPI M5 EDA figures.",
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument(
        "--sbc-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute UNV-03 SBC & Pareto audit and write outputs/metrics/sbc_audit.json.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run against isolated synthetic M5 data without touching repo data directories.",
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--train-end-d", type=int, default=1913)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run_eda_plots(
        data_raw_dir=args.data_raw_dir,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        sbc_audit=bool(args.sbc_audit),
        synthetic=bool(args.synthetic),
        work_dir=args.work_dir,
        train_end_d=int(args.train_end_d),
        seed=int(args.seed),
    )
    summary = {
        "synthetic": result["synthetic"],
        "sbc_audit_path": result["sbc_audit_path"],
        "intermittent_plus_lumpy_pct": result["sbc_audit"]["intermittent_plus_lumpy_pct"],
        "figures": result["figures"],
        "peak_rss_gb": result["peak_rss_gb"],
        "timings_sec": result["timings_sec"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

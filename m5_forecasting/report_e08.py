"""Tạo bảng và hình bổ sung cho báo cáo đánh giá mô hình đã chốt `E08`.

Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`). Chỉ đọc OOF, mô hình fold và các bảng `stage5_*`;
mọi kết quả ghi vào `reports/bao_cao_E08/`. Dữ liệu chỉ nạp tới `d_1913`, không đọc tập Test.

    python -m m5_forecasting.report_e08
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m5_forecasting.config import M5Paths
from m5_forecasting.evaluate import suggest_error_causes
from m5_forecasting.stage5 import (
    GRID,
    INK,
    MODEL_COLORS,
    MUTED,
    RESCORE_REPORT_NAME,
    Stage5Context,
    _save_figure,
    _style_axis,
    build_feature_store,
    build_validation_features,
    compute_shap_values,
    load_e08_booster,
    load_oof_artifact,
    load_stage5_context,
    score_oof,
)

REPORT_DIR_NAME = "bao_cao_E08"
MODEL_LABELS = {"E08": "E08 XGBoost", "E00": "Seasonal Naive"}
MA28 = "MA28"
EVENT_FEATURES = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
CAUSE_LABELS = {
    "stockout_zero_inflation": "hết hàng",
    "promo_price_spike": "giảm giá",
    "holiday_event_shift": "lễ/SNAP",
    "cold_start_new_item": "SKU mới",
    "outlier_bulk_order": "đơn mua sỉ",
}
NON_TAXONOMY_CAUSES: tuple[str, ...] = (
    "phản ứng trễ",
    "đổi mức nhu cầu",
    "dự báo thấp hệ thống",
    "dao động từng ngày",
)
# Hình GĐ 5 có sẵn được chép vào để thư mục báo cáo đọc được độc lập.
REUSED_FIGURES = (
    "stage5_level_scores.png",
    "stage5_ablation.png",
    "stage5_cause_ceilings.png",
    "stage5_shap_summary.png",
    "stage5_eda_shap.png",
    *(f"stage5_shap_waterfall_fold_{fold}.png" for fold in range(5)),
)
N_SHAP_SERIES = 3000


def _group_sum(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Cộng `(fold, chuỗi, ngày)` theo nhóm của trục chuỗi."""
    out = np.zeros((values.shape[0], int(codes.max()) + 1, values.shape[2]))
    for fold in range(values.shape[0]):
        np.add.at(out[fold], codes, values[fold])
    return out


def wape(truth: np.ndarray, pred: np.ndarray) -> float:
    """Tổng sai số tuyệt đối chia tổng lượng bán thật, tính bằng phần trăm."""
    return float(100.0 * np.abs(truth - pred).sum() / truth.sum())


def build_percentage_tables(
    truth: np.ndarray, preds: dict[str, np.ndarray], ctx: Stage5Context
) -> dict[str, pd.DataFrame]:
    """Quy sai số ra phần trăm theo cấp, fold, tuần, cửa hàng × ngành và tốc độ bán."""
    ids = ctx.sales_val_df[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].astype(str)
    groupings = {
        "Toàn hệ thống": pd.Series("all", index=ids.index),
        "Bang": ids["state_id"],
        "Cửa hàng": ids["store_id"],
        "Cửa hàng × ngành hàng": ids["store_id"] + "|" + ids["cat_id"],
        "Cửa hàng × nhóm hàng": ids["store_id"] + "|" + ids["dept_id"],
        "Mặt hàng (cộng 10 cửa hàng)": ids["item_id"],
        "Mặt hàng × cửa hàng": ids["item_id"] + "|" + ids["store_id"],
    }
    level_rows, fold_rows, week_rows, cell_rows, speed_rows = [], [], [], [], []
    for model, pred in preds.items():
        for level, key in groupings.items():
            codes = pd.factorize(key)[0]
            a, p = _group_sum(truth, codes), _group_sum(pred, codes)
            level_rows.append(
                {
                    "level": level,
                    "model": model,
                    "n_series": a.shape[1],
                    "wape_daily": wape(a, p),
                    "wape_28d": wape(a.sum(axis=2), p.sum(axis=2)),
                }
            )
        store_codes = pd.factorize(ids["store_id"])[0]
        a_store, p_store = _group_sum(truth, store_codes), _group_sum(pred, store_codes)
        for fold in range(truth.shape[0]):
            a, p = truth[fold], pred[fold]
            fold_rows.append(
                {
                    "fold": fold,
                    "model": model,
                    "actual_units": a.sum(),
                    "predicted_units": p.sum(),
                    "bias_pct": 100.0 * (p.sum() / a.sum() - 1.0),
                    "wape_store_daily": wape(a_store[fold], p_store[fold]),
                    "wape_sku_28d": wape(a.sum(axis=1), p.sum(axis=1)),
                }
            )
        # Mỗi fold bắt đầu cùng một thứ trong tuần nên "ngày thứ mấy" trùng với "thứ mấy";
        # gộp theo tuần để độ xa của dự báo không lẫn với hiệu ứng cuối tuần.
        for week in range(4):
            days = slice(7 * week, 7 * week + 7)
            week_rows.append(
                {
                    "week": week + 1,
                    "model": model,
                    "wape_store_daily": wape(a_store[:, :, days], p_store[:, :, days]),
                    "wape_sku_daily": wape(truth[:, :, days], pred[:, :, days]),
                }
            )
        codes, names = pd.factorize(groupings["Cửa hàng × ngành hàng"])
        a = _group_sum(truth, codes).sum(axis=2)
        p = _group_sum(pred, codes).sum(axis=2)
        for i, name in enumerate(names):
            store, category = str(name).split("|")
            cell_rows.append(
                {
                    "store_id": store,
                    "cat_id": category,
                    "model": model,
                    "wape_28d": wape(a[:, i], p[:, i]),
                    "bias_pct": 100.0 * (p[:, i].sum() / a[:, i].sum() - 1.0),
                }
            )
        # Chia theo tốc độ bán 28 ngày ngay trước kỳ dự báo để không dùng thông tin tương lai.
        recent = np.stack(
            [ctx.sales_mat[:, s["val_idx"][0] - 28 : s["val_idx"][0]] for s in ctx.fold_splits]
        ).mean(axis=2)
        edges = (
            ("Dưới 0,5 cái/ngày", 0.0, 0.5),
            ("0,5 đến dưới 2", 0.5, 2.0),
            ("2 đến dưới 10", 2.0, 10.0),
            ("Từ 10 trở lên", 10.0, np.inf),
        )
        a28, p28 = truth.sum(axis=2), pred.sum(axis=2)
        for label, low, high in edges:
            mask = (recent >= low) & (recent < high)
            speed_rows.append(
                {
                    "recent_speed": label,
                    "model": model,
                    "share_windows": 100.0 * mask.mean(),
                    "share_units": 100.0 * a28[mask].sum() / a28.sum(),
                    "wape_28d": wape(a28[mask], p28[mask]),
                    "bias_pct": 100.0 * (p28[mask].sum() / a28[mask].sum() - 1.0),
                }
            )
    return {
        "sai_so_theo_cap": pd.DataFrame(level_rows),
        "sai_so_theo_fold": pd.DataFrame(fold_rows),
        "sai_so_theo_tuan": pd.DataFrame(week_rows),
        "sai_so_cua_hang_nganh": pd.DataFrame(cell_rows),
        "sai_so_theo_toc_do_ban": pd.DataFrame(speed_rows),
    }


def moving_average_forecast(ctx: Stage5Context) -> np.ndarray:
    """Mốc `MA28`: mỗi ngày dự báo bằng trung bình 28 ngày ngay trước kỳ dự báo."""
    horizon = ctx.oof_shape[2]
    means = [
        ctx.sales_mat[:, s["val_idx"][0] - 28 : s["val_idx"][0]].mean(axis=1, dtype=np.float64)
        for s in ctx.fold_splits
    ]
    return np.repeat(np.stack(means)[:, :, None], horizon, axis=2)


def build_trend_table(truth: np.ndarray, pred: np.ndarray, ctx: Stage5Context) -> pd.DataFrame:
    """Đo độ lệch của dự báo theo xu hướng bán ngay trước kỳ dự báo.

    Xu hướng là tổng 28 ngày gần nhất chia tổng 28 ngày trước đó, đều biết trước khi dự báo. Chỉ
    lấy chuỗi bán từ 28 cái trở lên ở ít nhất một trong hai giai đoạn để tỷ lệ không quá nhiễu.
    """
    frames = []
    for fold, split in enumerate(ctx.fold_splits):
        start = split["val_idx"][0]
        last = ctx.sales_mat[:, start - 28 : start].sum(axis=1, dtype=np.float64)
        previous = ctx.sales_mat[:, start - 56 : start - 28].sum(axis=1, dtype=np.float64)
        frame = pd.DataFrame(
            {
                "fold": fold,
                "last": last,
                "previous": previous,
                "actual": truth[fold].sum(axis=1),
                "predicted": pred[fold].sum(axis=1),
            }
        )
        frames.append(frame[(last >= 28) | (previous >= 28)])
    data = pd.concat(frames, ignore_index=True)
    # Cộng 1 ở mẫu số để chuỗi vừa bắt đầu bán không bị chia cho 0.
    ratio = data["last"] / (data["previous"] + 1.0)
    labels = ["Giảm trên 50%", "Giảm 20–50%", "Ổn định", "Tăng 25–100%", "Tăng trên 100%"]
    edges = [0, 0.5, 0.8, 1.25, 2, np.inf]
    data["trend"] = pd.cut(ratio, edges, labels=labels, include_lowest=True)
    rows = []
    for trend, group in data.groupby("trend", observed=True):
        total = group["actual"].sum()
        by_fold = group.groupby("fold")[["predicted", "actual"]].sum()
        fold_bias = 100.0 * (by_fold["predicted"] / by_fold["actual"] - 1.0)
        rows.append(
            {
                "trend": trend,
                "n_windows": len(group),
                "share_units": 100.0 * total / data["actual"].sum(),
                "bias_e08": 100.0 * (group["predicted"].sum() / total - 1.0),
                "bias_ma28": 100.0 * (group["last"].sum() / total - 1.0),
                "wape_e08": 100.0 * (group["predicted"] - group["actual"]).abs().sum() / total,
                "wape_ma28": 100.0 * (group["last"] - group["actual"]).abs().sum() / total,
                **{f"bias_e08_fold_{fold}": value for fold, value in fold_bias.items()},
            }
        )
    return pd.DataFrame(rows)


def build_event_table(
    truth: np.ndarray, pred: np.ndarray, ctx: Stage5Context, paths: M5Paths
) -> pd.DataFrame:
    """So tác động của từng sự kiện: dữ liệu thật, dự báo và hệ số SHAP của nhóm sự kiện.

    Hệ số bằng lượng bán ngày sự kiện chia trung bình các ngày cùng thứ, không có sự kiện, trong
    cùng fold. SHAP là trung bình có trọng số theo dự báo của `exp(tổng phi)` bốn đặc trưng sự kiện,
    lấy trên `N_SHAP_SERIES` chuỗi ngẫu nhiên đã mở bán.
    """
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    store = build_feature_store(ctx)
    rng = np.random.default_rng(42)
    series = np.sort(rng.choice(truth.shape[1], N_SHAP_SERIES, replace=False))
    rows = []
    for fold, split in enumerate(ctx.fold_splits):
        cal = calendar.iloc[split["val_idx"]]
        is_event = cal["event_name_1"].notna().to_numpy()
        weekday = cal["wday"].to_numpy()
        features = build_validation_features(store, ctx, fold)
        booster = load_e08_booster(int(split["fold"]), paths)
        columns = [features.columns.get_loc(name) for name in EVENT_FEATURES]
        actual_daily, predicted_daily = truth[fold].sum(axis=0), pred[fold].sum(axis=0)
        for day in np.flatnonzero(is_event):
            base = (weekday == weekday[day]) & ~is_event
            released = np.isfinite(ctx.price_mat[series, split["val_idx"][day]])
            picked = series[released]
            sample = features.iloc[day * truth.shape[1] + picked]
            phi, _ = compute_shap_values(booster, sample)
            weight = pred[fold][picked, day]
            factor = np.exp(phi[:, columns].sum(axis=1))
            rows.append(
                {
                    "event": cal["event_name_1"].iloc[day],
                    "date": str(cal["date"].iloc[day])[:10],
                    "fold": fold,
                    "n_base_days": int(base.sum()),
                    "actual_ratio": actual_daily[day] / actual_daily[base].mean(),
                    "predicted_ratio": predicted_daily[day] / predicted_daily[base].mean(),
                    "shap_event_factor": float(np.average(factor, weights=weight)),
                }
            )
    return pd.DataFrame(rows)


def _compute_suggested_flags(
    sample: pd.DataFrame, truth: np.ndarray, pred: np.ndarray, ctx: Stage5Context
) -> pd.DataFrame:
    """Tính lại nhãn gợi ý tự động cho đúng 100 mẫu, không phụ thuộc cột đã sửa trong CSV."""
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    event_all = calendar["event_name_1"].notna().to_numpy()
    snap_by_state = {
        state: calendar[f"snap_{state}"].to_numpy(dtype=bool)
        for state in sorted(sample["state_id"].astype(str).unique())
    }
    frames = []
    for fold, group in sample.groupby("fold", sort=False):
        fold_i = int(fold)
        split = ctx.fold_splits[fold_i]
        tr, va = split["train_idx"], split["val_idx"]
        pos = group["series_pos"].to_numpy(dtype=int)
        snap_days = np.stack([snap_by_state[str(s)][va] for s in group["state_id"]])
        flags = suggest_error_causes(
            history=ctx.sales_mat[np.ix_(pos, tr)],
            history_prices=ctx.price_mat[np.ix_(pos, tr)],
            y_true=truth[fold_i, pos],
            y_pred=pred[fold_i, pos],
            prices=ctx.price_mat[np.ix_(pos, va)],
            event_days=event_all[va],
            snap_days=snap_days,
        )
        flags.index = group.index
        frames.append(flags)
    return pd.concat(frames).loc[sample.index]


def _parse_bool_flag(value: Any) -> bool:
    """Chuyển cờ boolean đọc từ CSV an toàn, tránh `bool('False') == True`."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return False if np.isnan(value) else bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_bool_series(series: pd.Series) -> pd.Series:
    """Chuyển cả cột cờ boolean đọc từ CSV thành Series kiểu `bool` chuẩn."""
    return pd.Series([_parse_bool_flag(v) for v in series], index=series.index, dtype=bool)


def _parse_cause_tokens(value: Any) -> set[str]:
    """Tách chuỗi nhãn phân cách bởi `;` thành tập nhãn chuẩn hóa."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    tokens = {part.strip() for part in str(value).split(";") if part.strip()}
    tokens.discard("không có")
    return tokens


def summarize_review_table(review: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp số mẫu theo nguyên nhân gợi ý tự động và sau khi người rà soát xác nhận."""
    suggested_sets = [_parse_cause_tokens(v) for v in review["suggested_causes"]]
    reviewed_flags = (
        _parse_bool_series(review["reviewed"]).tolist()
        if "reviewed" in review
        else [bool(str(v).strip()) for v in review["reviewer_cause"]]
    )
    reviewed_sets = [
        _parse_cause_tokens(v) if done else set()
        for v, done in zip(review["reviewer_cause"], reviewed_flags, strict=True)
    ]
    n_reviewed = int(sum(reviewed_flags))
    taxonomy_labels = list(CAUSE_LABELS.values())
    taxonomy_set = set(taxonomy_labels)
    rows: list[dict[str, Any]] = []
    for label in taxonomy_labels:
        sug_mask = [label in s for s in suggested_sets]
        rev_mask = [label in s for s in reviewed_sets]
        rows.append(
            {
                "group": "taxonomy_5",
                "cause": label,
                "suggested_count": int(sum(sug_mask)),
                "reviewed_count": int(sum(rev_mask)),
                "delta": int(sum(rev_mask) - sum(sug_mask)),
                "confirmed_from_suggested": int(
                    sum(a and b for a, b in zip(sug_mask, rev_mask, strict=True))
                ),
                "newly_added": int(
                    sum((not a) and b for a, b in zip(sug_mask, rev_mask, strict=True))
                ),
                "removed_false_positive": int(
                    sum(a and (not b) for a, b in zip(sug_mask, rev_mask, strict=True))
                ),
                "only_outside_taxonomy_5": 0,
                "n_reviewed": n_reviewed,
                "n_total": len(review),
            }
        )
    sug_none = [not (s & taxonomy_set) for s in suggested_sets]
    rev_none = [
        done and not (s & taxonomy_set)
        for s, done in zip(reviewed_sets, reviewed_flags, strict=True)
    ]
    rows.append(
        {
            "group": "taxonomy_5",
            "cause": "(không thuộc 5 nhóm chuẩn)",
            "suggested_count": int(sum(sug_none)),
            "reviewed_count": int(sum(rev_none)),
            "delta": int(sum(rev_none) - sum(sug_none)),
            "confirmed_from_suggested": int(
                sum(a and b for a, b in zip(sug_none, rev_none, strict=True))
            ),
            "newly_added": int(sum((not a) and b for a, b in zip(sug_none, rev_none, strict=True))),
            "removed_false_positive": int(
                sum(a and (not b) for a, b in zip(sug_none, rev_none, strict=True))
            ),
            "only_outside_taxonomy_5": int(sum(rev_none)),
            "n_reviewed": n_reviewed,
            "n_total": len(review),
        }
    )
    for label in NON_TAXONOMY_CAUSES:
        rev_count = int(sum(label in s for s in reviewed_sets))
        only_non_tax = int(
            sum(
                (label in s) and not (s & taxonomy_set)
                for s in reviewed_sets
            )
        )
        rows.append(
            {
                "group": "non_taxonomy",
                "cause": label,
                "suggested_count": 0,
                "reviewed_count": rev_count,
                "delta": rev_count,
                "confirmed_from_suggested": 0,
                "newly_added": rev_count,
                "removed_false_positive": 0,
                "only_outside_taxonomy_5": only_non_tax,
                "n_reviewed": n_reviewed,
                "n_total": len(review),
            }
        )
    return pd.DataFrame(rows)


def merge_preserved_reviews(
    review: pd.DataFrame,
    sample: pd.DataFrame,
    filled: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Giữ lại kết quả rà soát khớp theo khóa `(fold, item_id, store_id)`.

    Ưu tiên bảng `ra_soat_100_mau.csv` (`filled`) vì giữ đủ cả nhãn ngoài 5 nhóm chuẩn;
    nếu `filled` chưa tồn tại hoặc dòng nào chưa rà soát thì lấy fallback từ `sample`
    (`stage5_error_sample_100.csv`) khi `sample['reviewed']` là `True`.
    """
    out = review.copy()
    key_cols = ("fold", "item_id", "store_id")

    def _row_key(df_row: Any) -> tuple[int, str, str]:
        return (int(df_row.fold), str(df_row.item_id), str(df_row.store_id))

    sample_by_key: dict[tuple[int, str, str], tuple[str, str, bool]] = {}
    if sample is not None and all(c in sample.columns for c in (*key_cols, "reviewed")):
        for row in sample.itertuples(index=False):
            if _parse_bool_flag(row.reviewed):
                labels = [
                    text
                    for name, text in CAUSE_LABELS.items()
                    if _parse_bool_flag(getattr(row, name, False))
                ]
                note = str(getattr(row, "notes", "") or "")
                sample_by_key[_row_key(row)] = ("; ".join(labels), note, True)

    filled_by_key: dict[tuple[int, str, str], tuple[str, str, bool]] = {}
    if filled is not None and len(filled) > 0:
        if all(c in filled.columns for c in key_cols):
            for row in filled.itertuples(index=False):
                cause = str(getattr(row, "reviewer_cause", "") or "")
                note = str(getattr(row, "reviewer_notes", "") or "")
                done = (
                    _parse_bool_flag(row.reviewed)
                    if "reviewed" in filled.columns
                    else bool(cause.strip())
                )
                filled_by_key[_row_key(row)] = (cause, note, done)
        else:
            raise ValueError(
                "Existing review CSV is missing required key columns: fold, item_id, store_id"
            )

    causes: list[str] = []
    notes: list[str] = []
    done_flags: list[bool] = []
    for row in out.itertuples(index=False):
        key = _row_key(row)
        filled_entry = filled_by_key.get(key)
        has_filled_data = bool(
            filled_entry
            and (filled_entry[2] or filled_entry[0].strip() or filled_entry[1].strip())
        )
        if filled_entry is not None and has_filled_data:
            c, n, d = filled_entry
        elif key in sample_by_key:
            c, n, d = sample_by_key[key]
        elif filled_entry is not None:
            c, n, d = filled_entry
        else:
            c, n, d = "", "", False
        causes.append(c)
        notes.append(n)
        done_flags.append(d)

    out["reviewer_cause"] = causes
    out["reviewer_notes"] = notes
    out["reviewed"] = pd.Series(done_flags, index=out.index, dtype=bool)
    return out


def build_review_table(
    sample: pd.DataFrame, truth: np.ndarray, pred: np.ndarray, ctx: Stage5Context
) -> pd.DataFrame:
    """Bổ sung số liệu khách quan cho 100 mẫu lỗi và giữ tách biệt nhãn gợi ý với nhãn rà soát.

    `error_form` mô tả hình dạng sai số, không phải nguyên nhân: lệch mức cả kỳ nếu
    `bias_share >= 0,5`; một ngày đột biến nếu một ngày chiếm từ nửa sai số bình phương.
    """
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    suggested_flags = _compute_suggested_flags(sample, truth, pred, ctx)
    rows = []
    for number, (row, sug_row) in enumerate(
        zip(sample.itertuples(index=False), suggested_flags.itertuples(index=False), strict=True),
        start=1,
    ):
        fold, pos = int(row.fold), int(row.series_pos)
        val_idx = ctx.fold_splits[fold]["val_idx"]
        a, p = truth[fold, pos], pred[fold, pos]
        squared = (a - p) ** 2
        worst = int(np.abs(a - p).argmax())
        before = ctx.sales_mat[pos, val_idx[0] - 28 : val_idx[0]]
        old_price = ctx.price_mat[pos, val_idx[0] - 1]
        new_price = np.nanmin(ctx.price_mat[pos, val_idx])
        if float(row.bias_share) >= 0.5:
            form = "dự báo thấp cả kỳ" if a.sum() > p.sum() else "dự báo cao cả kỳ"
        elif squared.max() >= 0.5 * squared.sum():
            form = "một ngày đột biến"
        else:
            form = "dao động từng ngày"
        half = "a" if (number - 1) % 20 < 10 else "b"
        labels = [text for name, text in CAUSE_LABELS.items() if getattr(sug_row, name)]
        rows.append(
            {
                "no": number,
                "chart_page": f"hinh/ra_soat_fold{fold}_{half}.png",
                "item_id": row.item_id,
                "store_id": row.store_id,
                "fold": fold,
                "actual_28d": float(a.sum()),
                "predicted_28d": round(float(p.sum()), 1),
                "gap_pct": round(100.0 * (p.sum() / a.sum() - 1.0), 1) if a.sum() else np.nan,
                "units_28d_before": float(before.sum()),
                "bias_share": round(float(row.bias_share), 3),
                "error_form": form,
                "worst_date": str(calendar["date"].iloc[val_idx[worst]])[:10],
                "worst_actual": float(a[worst]),
                "worst_predicted": round(float(p[worst]), 1),
                "price_change_pct": round(100.0 * (new_price / old_price - 1.0), 1),
                "longest_zero_run": _longest_zero_run(a),
                "suggested_causes": "; ".join(labels) or "không có",
                "reviewer_cause": "",
                "reviewer_notes": "",
                "reviewed": False,
            }
        )
    return pd.DataFrame(rows)


def _longest_zero_run(values: np.ndarray) -> int:
    """Số ngày bán bằng 0 liên tiếp dài nhất."""
    best = run = 0
    for value in values:
        run = run + 1 if value == 0 else 0
        best = max(best, run)
    return best


def plot_overview_figures(
    tables: dict[str, pd.DataFrame],
    truth: np.ndarray,
    preds: dict[str, np.ndarray],
    ctx: Stage5Context,
    reports_dir: Path,
    out: Path,
) -> None:
    """Vẽ các hình tổng quan từ những bảng vừa tính."""
    dates = pd.to_datetime(ctx.calendar_df.set_index("d").loc[ctx.day_cols]["date"]).to_numpy()

    # 1. Tổng lượng bán từng ngày trên cả 5 fold.
    val_idx = np.concatenate([s["val_idx"] for s in ctx.fold_splits])
    x = dates[val_idx]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(x, truth.sum(axis=1).ravel() / 1000, color=INK, linewidth=1.6, label="Thực tế")
    ax.plot(x, preds["E08"].sum(axis=1).ravel() / 1000, color=MODEL_COLORS["E08"], linewidth=2,
            label=MODEL_LABELS["E08"])
    for split in ctx.fold_splits:
        start = dates[split["val_idx"][0]]
        ax.axvline(start, color="#c2c2c2", linewidth=1)
        ax.annotate(f"Fold {split['fold']}", (start, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -10), textcoords="offset points", fontsize=9, color=MUTED)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    _style_axis(ax, "E08 bám nhịp tuần; dự báo thấp ở fold 1 và 2", "",
                "Tổng lượng bán (nghìn cái/ngày)", grid="y")
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncols=2)
    _save_figure(out / "tong_ban_theo_ngay.png")

    # 2. Sai số phần trăm của tổng 28 ngày theo cấp.
    level = tables["sai_so_theo_cap"].pivot(index="level", columns="model", values="wape_28d")
    level = level.loc[tables["sai_so_theo_cap"]["level"].unique()]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(level))
    ax.hlines(y, level["E08"], level["E00"], color=GRID, linewidth=3, zorder=1)
    for model, dx, align in (("E00", 8, "left"), ("E08", -8, "right")):
        ax.scatter(level[model], y, s=80, color=MODEL_COLORS[model], edgecolor="white",
                   label=MODEL_LABELS[model], zorder=3)
        for yy, value in zip(y, level[model], strict=True):
            ax.annotate(f"{value:.1f}%", (value, yy), xytext=(dx, 0), textcoords="offset points",
                        ha=align, va="center", fontsize=9, color=INK)
    ax.set_yticks(y, level.index)
    ax.invert_yaxis()
    ax.set_xlim(-3, level[["E00", "E08"]].to_numpy().max() + 5)
    _style_axis(ax, "Càng gộp nhiều, dự báo càng chính xác",
                "WAPE của tổng lượng bán 28 ngày, 5 fold (thấp hơn là tốt hơn)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _save_figure(out / "sai_so_theo_cap.png")

    # 3. WRMSSE từng fold của E08 và hai mốc so sánh.
    scores = pd.read_csv(reports_dir / RESCORE_REPORT_NAME).set_index("exp_id")
    fold_cols = [c for c in scores if c.startswith("fold_")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for exp_id, color, label in (
        ("E00", MODEL_COLORS["E00"], "E00 Seasonal Naive"),
        ("E01", "#8a8a8a", "E01 LightGBM cơ sở"),
        ("E08", MODEL_COLORS["E08"], "E08 XGBoost"),
    ):
        values = scores.loc[exp_id, fold_cols].to_numpy(dtype=float)
        ax.plot(values, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", label=label)
        for i, value in enumerate(values):
            # Chỉ E00 có nhãn phía trên; hai đường dưới đặt nhãn dưới điểm để không đè nhau.
            ax.annotate(f"{value:.3f}", (i, value), ha="center", fontsize=8, color=INK,
                        xytext=(0, 8 if exp_id == "E00" else -16), textcoords="offset points")
    ax.set_xticks(range(5), [f"Fold {i}" for i in range(5)])
    ax.set_ylim(0, 1.6)
    _style_axis(ax, "E08 tốt hơn cả hai mốc ở mọi fold", "Fold 4 gần tập Test nhất",
                "WRMSSE (thấp hơn là tốt hơn)", grid="y")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncols=3)
    _save_figure(out / "wrmsse_theo_fold.png")

    # 4. Cửa hàng × ngành hàng.
    cells = tables["sai_so_cua_hang_nganh"].query("model == 'E08'")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    grid = cells.pivot(index="store_id", columns="cat_id", values="wape_28d")
    bias = cells.pivot(index="store_id", columns="cat_id", values="bias_pct")
    limit = float(np.abs(bias.to_numpy()).max())
    for ax, frame, cmap, low, high, fmt, title in (
        (axes[0], grid, "Blues", 0.0, float(grid.to_numpy().max()) * 2.2, "{:.1f}%",
         "Sai số tổng 28 ngày (WAPE)"),
        (axes[1], bias, "PuOr_r", -limit * 2.4, limit * 2.4, "{:+.1f}%",
         "Độ lệch (âm là dự báo thấp)"),
    ):
        ax.imshow(frame, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        for i in range(frame.shape[0]):
            for j in range(frame.shape[1]):
                ax.text(j, i, fmt.format(frame.iat[i, j]), ha="center", va="center", fontsize=9,
                        color=INK)
        ax.set_xticks(range(frame.shape[1]), frame.columns)
        ax.set_yticks(range(frame.shape[0]), frame.index)
        ax.set_xticks(np.arange(-0.5, frame.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, frame.shape[0]), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save_figure(out / "cua_hang_nganh_hang.png")

    # 5. Độ lệch theo xu hướng bán gần đây.
    trend = tables["do_lech_theo_xu_huong"]
    fold_bias = trend[[c for c in trend if c.startswith("bias_e08_fold_")]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(trend))
    for column in fold_bias:
        ax.scatter(fold_bias[column], y, s=28, color="#9dc8f7", zorder=2)
    ax.scatter(trend["bias_e08"], y, s=90, color=MODEL_COLORS["E08"], edgecolor="white", zorder=3)
    for yy, value in zip(y, trend["bias_e08"], strict=True):
        ax.annotate(f"{value:+.1f}%", (value, yy), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_yticks(y, trend["trend"])
    ax.set_ylim(len(trend) - 0.5, -0.7)
    _style_axis(ax, "E08 phản ứng trễ với thay đổi gần đây (nhạt: từng fold, đậm: gộp 5 fold)",
                "Dự báo so với thực tế, tổng 28 ngày (âm là dự báo thấp)")
    ax.set_ylabel("Lượng bán 28 ngày gần nhất", color=MUTED)
    _save_figure(out / "do_lech_theo_xu_huong.png")

    # 6. Tác động của sự kiện.
    events = tables["su_kien_eda_shap"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y = np.arange(len(events))
    ax.hlines(y, events["actual_ratio"], events["predicted_ratio"], color=GRID, linewidth=3,
              zorder=1)
    ax.scatter(events["actual_ratio"], y, s=70, color="#f47230", edgecolor="white",
               label="Thực tế", zorder=3)
    ax.scatter(events["predicted_ratio"], y, s=70, color=MODEL_COLORS["E08"], edgecolor="white",
               label="E08 dự báo", zorder=3)
    ax.axvline(1, color="#c2c2c2", linewidth=1)
    ax.set_yticks(y, [f"{e.event} ({e.date[8:10]}/{e.date[5:7]})" for e in events.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    _style_axis(ax, "Tác động của từng sự kiện: thực tế và dự báo",
                "Lượng bán so với ngày thường cùng thứ trong cùng fold (1 = bình thường)")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.02, 0.45))
    _save_figure(out / "su_kien.png")


def plot_review_pages(
    review: pd.DataFrame,
    sample: pd.DataFrame,
    truth: np.ndarray,
    pred: np.ndarray,
    ctx: Stage5Context,
    out: Path,
) -> None:
    """Vẽ mỗi mẫu lỗi một ô: 56 ngày trước đó, thực tế và dự báo; 10 mẫu mỗi trang."""
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    dates = pd.to_datetime(calendar["date"]).to_numpy()
    has_event = calendar["event_name_1"].notna().to_numpy()
    positions = sample["series_pos"].to_numpy(dtype=int)
    for page, rows in review.groupby("chart_page", sort=False):
        fig, axes = plt.subplots(5, 2, figsize=(13, 15))
        for ax, row in zip(axes.ravel(), rows.itertuples(index=False), strict=True):
            pos, val_idx = positions[row.no - 1], ctx.fold_splits[row.fold]["val_idx"]
            before = np.arange(val_idx[0] - 56, val_idx[0])
            ax.plot(dates[before], ctx.sales_mat[pos, before], color="#a8a8a8", linewidth=1.2)
            ax.plot(dates[val_idx], truth[row.fold, pos], color=INK, linewidth=1.4)
            ax.plot(dates[val_idx], pred[row.fold, pos], color=MODEL_COLORS["E08"], linewidth=2)
            ax.axvline(dates[val_idx[0]], color="#c2c2c2", linewidth=1)
            marked = val_idx[has_event[val_idx]]
            ax.scatter(dates[marked], np.zeros(len(marked)), marker="^", s=28, color="#f47230",
                       zorder=4, clip_on=False)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
            totals = f"thật {row.actual_28d:.0f}, dự báo {row.predicted_28d:.0f}"
            title = f"#{row.no}  {row.item_id} · {row.store_id}  ({totals})"
            _style_axis(ax, title, "", grid="y")
            is_reviewed = _parse_bool_flag(getattr(row, "reviewed", False))
            if is_reviewed and str(row.reviewer_cause).strip():
                subtitle = f"{row.error_form} | rà soát: {row.reviewer_cause}"
            else:
                subtitle = f"{row.error_form} | máy gợi ý: {row.suggested_causes}"
            ax.annotate(subtitle, (0, 1),
                        xycoords="axes fraction", xytext=(0, -2), textcoords="offset points",
                        fontsize=8, color=MUTED, va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.margins(y=0.2)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        handles = [
            plt.Line2D([], [], color="#a8a8a8", linewidth=1.2),
            plt.Line2D([], [], color=INK, linewidth=1.4),
            plt.Line2D([], [], color=MODEL_COLORS["E08"], linewidth=2),
            plt.Line2D([], [], color="#f47230", marker="^", linestyle="", markersize=6),
        ]
        fig.legend(handles, ["56 ngày trước đó", "Thực tế", "E08 dự báo", "Ngày có sự kiện"],
                   loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        path = out / Path(str(page)).name
        fig.savefig(path, dpi=110, facecolor="white")
        plt.close(fig)


def main() -> int:
    """Tính bảng, vẽ hình và chép các hình GĐ 5 được trích trong báo cáo."""
    paths = M5Paths.from_root()
    out_dir = paths.reports_dir / REPORT_DIR_NAME
    table_dir, figure_dir = out_dir / "bang", out_dir / "hinh"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_stage5_context(paths)
    truth = np.stack([ctx.sales_mat[:, s["val_idx"]] for s in ctx.fold_splits]).astype(np.float64)
    preds = {
        model: load_oof_artifact(model, ctx.oof_shape, paths).oof.astype(np.float64)
        for model in ("E08", "E00")
    }
    preds[MA28] = moving_average_forecast(ctx)
    tables = build_percentage_tables(truth, preds, ctx)
    tables["do_lech_theo_xu_huong"] = build_trend_table(truth, preds["E08"], ctx)
    tables["wrmsse_moc_so_sanh"] = pd.DataFrame(
        [
            {"model": model, "wrmsse_mean": scores.mean(), "wrmsse_std": scores.std()}
            | {f"fold_{i}": value for i, value in enumerate(scores)}
            | {f"level_{i}": value for i, value in enumerate(levels.mean(axis=0), start=1)}
            for model, (scores, levels) in ((m, score_oof(p, ctx)) for m, p in preds.items())
        ]
    )
    tables["su_kien_eda_shap"] = build_event_table(truth, preds["E08"], ctx, paths)

    sample = pd.read_csv(paths.reports_dir / "stage5_error_sample_100.csv", keep_default_na=False)
    review = build_review_table(sample, truth, preds["E08"], ctx)
    review_path = table_dir / "ra_soat_100_mau.csv"
    filled = pd.read_csv(review_path, keep_default_na=False) if review_path.is_file() else None
    # Không ghi đè công sức của người đã điền nhãn; khớp theo khóa `(fold, item_id, store_id)`.
    review = merge_preserved_reviews(review, sample, filled)
    # `utf-8-sig` để Excel hiển thị đúng tiếng Việt.
    review.to_csv(review_path, index=False, encoding="utf-8-sig")
    tables["tong_hop_ra_soat_100_mau"] = summarize_review_table(review)
    for name, table in tables.items():
        table.round(5).to_csv(table_dir / f"{name}.csv", index=False)

    plot_overview_figures(tables, truth, preds, ctx, paths.reports_dir, figure_dir)
    plot_review_pages(review, sample, truth, preds["E08"], ctx, figure_dir)
    for name in REUSED_FIGURES:
        shutil.copyfile(paths.figures_dir / "GD5" / name, figure_dir / name)
    print(f"Report assets written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

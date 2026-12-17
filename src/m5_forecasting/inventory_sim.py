"""Mô phỏng tồn kho M5 theo chính sách kiểm kê định kỳ với nhu cầu mất đơn (lost-sales) theo ADR-003 và configs/eval_inventory.yaml."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm

from m5_forecasting.baselines import predict_from_horizontal_df
from m5_forecasting.config import get_repo_root, load_configs, resolve_work_paths
from m5_forecasting.day1_probe import CALENDAR_FILENAME, SALES_FILENAME, SELL_PRICES_FILENAME
from m5_forecasting.metrics import build_prices_weight_window, validate_prediction_frame
from m5_forecasting.splits import SplitSpec, get_split

SBC_CLASS_ORDER: tuple[str, ...] = ("Smooth", "Erratic", "Intermittent", "Lumpy")
VALID_ROUNDING_MODES: tuple[str, ...] = ("ceil", "round", "floor", "none")


def _to_portable_path_str(path: Path, repo_root: Path | None = None) -> str:
    root = get_repo_root() if repo_root is None else Path(repo_root)
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _apply_rounding(values: np.ndarray, rounding_mode: str = "ceil") -> np.ndarray:
    mode = str(rounding_mode).strip().lower()
    if mode == "ceil":
        return np.ceil(values)
    if mode == "round":
        return np.round(values)
    if mode == "floor":
        return np.floor(values)
    if mode == "none":
        return values.copy()
    raise ValueError(
        f"rounding_mode không hợp lệ {rounding_mode!r}; phải thuộc {VALID_ROUNDING_MODES}"
    )


def compute_newsvendor_params(
    prices: np.ndarray | float,
    lead_time_days: int,
    cost_ratio_r: float,
    gross_margin: float = 0.25,
) -> dict[str, Any]:
    """Tính toán theo ADR-003: chi phí thiếu hàng đồng nhất đơn vị, chi phí lưu kho theo ngày bất biến theo L, tỷ số tới hạn CR và z*.

    Công thức:
      c_s = gross_margin * p
      h_daily = c_s / (7 * r)          (hoàn toàn bất biến theo thời gian giao hàng L)
      CR = c_s / (c_s + h_daily * L)   (= 7*r / (7*r + L) khi c_s > 0)
      z* = Phi^{-1}(CR)
    """
    if int(lead_time_days) < 1:
        raise ValueError(f"lead_time_days phải >= 1, nhận được {lead_time_days}")
    if float(cost_ratio_r) <= 0.0:
        raise ValueError(f"cost_ratio_r phải > 0, nhận được {cost_ratio_r}")
    if not (0.0 < float(gross_margin) <= 1.0):
        raise ValueError(f"gross_margin phải thỏa mãn 0 < m <= 1, nhận được {gross_margin}")

    lead_l = float(int(lead_time_days))
    ratio_r = float(cost_ratio_r)
    margin_m = float(gross_margin)

    is_scalar = np.ndim(prices) == 0
    p_arr = np.asarray(prices, dtype=np.float64)
    p_clean = np.maximum(0.0, np.where(np.isfinite(p_arr), p_arr, 0.0))

    c_s_arr = margin_m * p_clean
    h_daily_arr = c_s_arr / (7.0 * ratio_r)

    cr_exact = float((7.0 * ratio_r) / (7.0 * ratio_r + lead_l))
    denom = c_s_arr + h_daily_arr * lead_l
    cr_arr = np.where(denom > 0.0, c_s_arr / denom, cr_exact)
    z_star = float(norm.ppf(np.clip(cr_exact, 1e-12, 1.0 - 1e-12)))

    return {
        "c_s": float(c_s_arr) if is_scalar else c_s_arr,
        "h_daily": float(h_daily_arr) if is_scalar else h_daily_arr,
        "critical_ratio": cr_exact,
        "critical_ratio_array": float(cr_arr) if is_scalar else cr_arr,
        "z_star": z_star,
        "lead_time_days": int(lead_time_days),
        "cost_ratio_r": ratio_r,
        "gross_margin": margin_m,
    }


def compute_order_up_to_level(
    lead_time_forecast_sum: np.ndarray | float,
    sigma: np.ndarray | float,
    z_star: float,
    lead_time_days: int,
    rounding_mode: str = "ceil",
) -> np.ndarray:
    """Tính mức đặt hàng mục tiêu S_{j,t} = round_fn(max(0, sum_{k=1..L} yhat_{j,t+k} + z* * sigma_{j,M} * sqrt(L)))."""
    if int(lead_time_days) < 1:
        raise ValueError(f"lead_time_days phải >= 1, nhận được {lead_time_days}")

    fc_sum = np.asarray(lead_time_forecast_sum, dtype=np.float64)
    sig = np.maximum(0.0, np.asarray(sigma, dtype=np.float64))
    if np.any(~np.isfinite(fc_sum)) or np.any(~np.isfinite(sig)):
        raise ValueError("lead_time_forecast_sum và sigma chỉ được chứa các giá trị hữu hạn")

    raw_target = np.maximum(
        0.0,
        fc_sum + float(z_star) * sig * np.sqrt(float(int(lead_time_days))),
    )
    return _apply_rounding(raw_target, rounding_mode=rounding_mode)


def _stack_oof_folds(folds: Any, label: str) -> np.ndarray:
    if isinstance(folds, Mapping):
        if not folds:
            raise ValueError(f"Từ điển {label} không được rỗng")
        parts = [np.asarray(folds[k], dtype=np.float64) for k in sorted(folds.keys())]
    elif isinstance(folds, np.ndarray):
        arr = np.asarray(folds, dtype=np.float64)
        if arr.ndim == 2:
            parts = [arr]
        elif arr.ndim == 3:
            if arr.shape[0] == 0:
                raise ValueError(f"Mảng 3D {label} phải có ít nhất 1 fold")
            parts = [arr[idx] for idx in range(arr.shape[0])]
        else:
            raise ValueError(
                f"Mảng {label} phải có dạng 2D (N, T) hoặc 3D (K, N, H), nhận được {arr.shape}"
            )
    elif isinstance(folds, Sequence):
        if not folds:
            raise ValueError(f"Chuỗi {label} không được rỗng")
        parts = [np.asarray(part, dtype=np.float64) for part in folds]
    else:
        raise TypeError(f"Kiểu dữ liệu không được hỗ trợ cho {label}: {type(folds).__name__}")

    n_rows = parts[0].shape[0] if parts[0].ndim == 2 else -1
    for idx, part in enumerate(parts):
        if part.ndim != 2:
            raise ValueError(
                f"{label}[{idx}] phải là mảng 2D (N, H), nhận được kích thước {part.shape}"
            )
        if part.shape[0] != n_rows or part.shape[1] < 1:
            raise ValueError(
                f"Kích thước {label}[{idx}] là {part.shape}, không tương thích với N={n_rows} hoặc chân trời dự báo rỗng"
            )
        if not np.all(np.isfinite(part)):
            raise ValueError(f"{label}[{idx}] chứa giá trị NaN hoặc Inf")

    return np.concatenate(parts, axis=1)


def estimate_oof_sigma(
    y_true_folds: Any,
    y_pred_folds: Any,
    method: str = "rmse",
) -> np.ndarray:
    """Ước lượng độ lệch sai số dự báo theo ngày sigma_{j,M} cho từng SKU từ phần dư OOF CV."""
    y_true_cat = _stack_oof_folds(y_true_folds, "y_true_folds")
    y_pred_cat = _stack_oof_folds(y_pred_folds, "y_pred_folds")
    if y_true_cat.shape != y_pred_cat.shape:
        raise ValueError(
            f"Kích thước OOF fold không khớp: y_true={y_true_cat.shape} so với y_pred={y_pred_cat.shape}"
        )

    residuals = y_true_cat - y_pred_cat
    mode = str(method).strip().lower()
    if mode == "rmse":
        sigma = np.sqrt(np.mean(residuals * residuals, axis=1))
    elif mode == "std":
        ddof = 1 if residuals.shape[1] > 1 else 0
        sigma = np.std(residuals, axis=1, ddof=ddof)
    else:
        raise ValueError(
            f"Phương pháp ước lượng sigma không hợp lệ {method!r}; kỳ vọng 'rmse' hoặc 'std'"
        )

    return np.maximum(0.0, np.where(np.isfinite(sigma), sigma, 0.0)).astype(np.float64, copy=False)


def classify_sbc_series(
    y_train: np.ndarray,
    adi_threshold: float = 1.32,
    cv2_threshold: float = 0.49,
) -> np.ndarray:
    """Phân loại các SKU cấp đáy thành 4 nhóm Smooth/Erratic/Intermittent/Lumpy sau khi cắt các số 0 mở đầu t_{0,j}."""
    y_arr = np.asarray(y_train, dtype=np.float64)
    if y_arr.ndim != 2:
        raise ValueError(f"y_train phải là mảng 2D (N, T), nhận được kích thước {y_arr.shape}")

    n_skus, t_len = y_arr.shape
    labels = np.full(n_skus, "Intermittent", dtype="<U16")
    if t_len == 0 or n_skus == 0:
        return labels

    y_nonneg = np.maximum(y_arr, 0.0)
    pos_mask = y_nonneg > 0.0
    has_pos = np.any(pos_mask, axis=1)
    first_pos = np.argmax(pos_mask, axis=1)

    active_len = np.where(has_pos, float(t_len) - first_pos.astype(np.float64), 0.0)
    k_pos = np.sum(pos_mask, axis=1, dtype=np.int64)
    k_pos_f = k_pos.astype(np.float64)

    sum_pos = np.sum(y_nonneg, axis=1, dtype=np.float64)
    sum_sq_pos = np.einsum("ij,ij->i", y_nonneg, y_nonneg, dtype=np.float64)

    adi = np.where(
        k_pos > 0, active_len / np.maximum(k_pos_f, 1.0), max(float(t_len), adi_threshold)
    )
    mean_pos = np.where(k_pos > 0, sum_pos / np.maximum(k_pos_f, 1.0), 0.0)
    num_var = np.maximum(0.0, sum_sq_pos - (sum_pos * sum_pos) / np.maximum(k_pos_f, 1.0))
    var_pos = np.where(k_pos > 1, num_var / np.maximum(k_pos_f - 1.0, 1.0), 0.0)
    cv2 = np.where(
        (k_pos > 1) & (mean_pos > 0.0),
        var_pos / np.maximum(mean_pos * mean_pos, 1e-18),
        0.0,
    )

    labels[(adi < adi_threshold) & (cv2 < cv2_threshold)] = "Smooth"
    labels[(adi < adi_threshold) & (cv2 >= cv2_threshold)] = "Erratic"
    labels[(adi >= adi_threshold) & (cv2 < cv2_threshold)] = "Intermittent"
    labels[(adi >= adi_threshold) & (cv2 >= cv2_threshold)] = "Lumpy"
    return labels


def _normalize_prices_matrix(
    prices: np.ndarray | float | None, n_skus: int, horizon: int
) -> np.ndarray:
    if prices is None:
        return np.ones((n_skus, horizon), dtype=np.float64)
    p_arr = np.asarray(prices, dtype=np.float64)
    p_clean = np.maximum(0.0, np.where(np.isfinite(p_arr), p_arr, 0.0))
    if p_clean.ndim == 0:
        return np.full((n_skus, horizon), float(p_clean), dtype=np.float64)
    if p_clean.ndim == 1:
        if p_clean.shape[0] != n_skus:
            raise ValueError(f"Độ dài mảng giá 1D ({p_clean.shape[0]}) != n_skus ({n_skus})")
        return np.repeat(p_clean[:, np.newaxis], horizon, axis=1)
    if p_clean.ndim == 2:
        if p_clean.shape != (n_skus, horizon):
            raise ValueError(
                f"Kích thước mảng giá 2D {p_clean.shape} != kỳ vọng ({n_skus}, {horizon})"
            )
        return p_clean
    raise ValueError(
        f"prices phải là số vô hướng, mảng 1D (N,) hoặc mảng 2D (N, H), nhận được kích thước {p_clean.shape}"
    )


def _aggregate_sku_kpis(
    mask: np.ndarray,
    sku_stockout_usd: np.ndarray,
    sku_overstock_usd: np.ndarray,
    sku_demand_units: np.ndarray,
    sku_sold_units: np.ndarray,
    sku_avg_on_hand: np.ndarray,
    sku_s_zero_days: np.ndarray,
    horizon: int,
    overall_total_cost: float | None = None,
) -> dict[str, Any]:
    n_skus = int(np.sum(mask))
    if n_skus == 0:
        out: dict[str, Any] = {
            "n_skus": 0,
            "total_cost_usd": 0.0,
            "stockout_usd": 0.0,
            "overstock_usd": 0.0,
            "fill_rate_pct": 100.0,
            "avg_on_hand": 0.0,
            "total_daily_on_hand_units": 0.0,
            "demand_units": 0.0,
            "sold_units": 0.0,
            "lost_units": 0.0,
            "s_zero_rate_pct": 0.0,
        }
        if overall_total_cost is not None:
            out["cost_share_pct"] = 0.0
        return out

    stockout_usd = float(np.sum(sku_stockout_usd[mask]))
    overstock_usd = float(np.sum(sku_overstock_usd[mask]))
    total_cost_usd = stockout_usd + overstock_usd
    demand_units = float(np.sum(sku_demand_units[mask]))
    sold_units = float(np.sum(sku_sold_units[mask]))
    lost_units = max(0.0, demand_units - sold_units)
    fill_rate_pct = float(100.0 * sold_units / demand_units) if demand_units > 0.0 else 100.0
    avg_on_hand = float(np.mean(sku_avg_on_hand[mask]))
    total_daily_on_hand = float(np.sum(sku_avg_on_hand[mask]))
    s_zero_rate_pct = float(100.0 * np.sum(sku_s_zero_days[mask]) / float(n_skus * horizon))

    result: dict[str, Any] = {
        "n_skus": n_skus,
        "total_cost_usd": total_cost_usd,
        "stockout_usd": stockout_usd,
        "overstock_usd": overstock_usd,
        "fill_rate_pct": fill_rate_pct,
        "avg_on_hand": avg_on_hand,
        "total_daily_on_hand_units": total_daily_on_hand,
        "demand_units": demand_units,
        "sold_units": sold_units,
        "lost_units": lost_units,
        "s_zero_rate_pct": s_zero_rate_pct,
    }
    if overall_total_cost is not None:
        result["cost_share_pct"] = (
            float(100.0 * total_cost_usd / overall_total_cost) if overall_total_cost > 0.0 else 0.0
        )
    return result


def simulate_single_scenario(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
    prices: np.ndarray | float | None,
    lead_time_days: int,
    cost_ratio_r: float,
    *,
    gross_margin: float = 0.25,
    rounding_mode: str = "ceil",
    sbc_classes: Sequence[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Chạy mô phỏng tồn kho mất đơn hàng ngày trong 28 ngày theo chính sách đặt hàng mục tiêu (order-up-to) cho một kịch bản (L, r)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.ndim != 2 or y_t.shape != y_p.shape:
        raise ValueError(
            f"y_true và y_pred phải là mảng 2D (N, H) khớp kích thước, nhận được {y_t.shape} so với {y_p.shape}"
        )
    n_skus, horizon = y_t.shape
    if n_skus < 1 or horizon < 1:
        raise ValueError(f"y_true phải có N >= 1 và H >= 1, nhận được {y_t.shape}")
    if not np.all(np.isfinite(y_t)) or not np.all(np.isfinite(y_p)):
        raise ValueError("y_true và y_pred chỉ được chứa các giá trị hữu hạn")

    y_t = np.maximum(0.0, y_t)
    y_p = np.maximum(0.0, y_p)
    sig = np.asarray(sigma, dtype=np.float64).ravel()
    if sig.shape[0] != n_skus:
        raise ValueError(f"Độ dài sigma ({sig.shape[0]}) != n_skus ({n_skus})")
    if not np.all(np.isfinite(sig)):
        raise ValueError("sigma chứa giá trị không hữu hạn")
    sig = np.maximum(0.0, sig)

    lead_l = int(lead_time_days)
    p_mat = _normalize_prices_matrix(prices, n_skus=n_skus, horizon=horizon)
    nv_params = compute_newsvendor_params(
        prices=p_mat,
        lead_time_days=lead_l,
        cost_ratio_r=cost_ratio_r,
        gross_margin=gross_margin,
    )
    c_s_mat = np.asarray(nv_params["c_s"], dtype=np.float64)
    h_daily_mat = np.asarray(nv_params["h_daily"], dtype=np.float64)
    z_star = float(nv_params["z_star"])
    cr_val = float(nv_params["critical_ratio"])

    # Gia hạn biên theo chu kỳ mùa vụ cho các lần kiểm kê gần cuối chân trời 28 ngày
    season_m = min(horizon, 7)
    pad_idx = np.arange(lead_l + 1) % season_m
    y_p_padded = np.concatenate([y_p, y_p[:, -season_m:][:, pad_idx]], axis=1)

    # Khởi tạo trạng thái dừng bảo toàn số nguyên kiểu vi phân bao phủ các ngày 0..L-1
    cum_targets = [
        compute_order_up_to_level(
            lead_time_forecast_sum=np.sum(y_p_padded[:, 0:k], axis=1),
            sigma=sig,
            z_star=z_star,
            lead_time_days=lead_l,
            rounding_mode=rounding_mode,
        )
        for k in range(1, lead_l + 1)
    ]
    on_hand = cum_targets[0].copy()
    if lead_l > 1:
        transit = np.stack(
            [np.maximum(0.0, cum_targets[k] - cum_targets[k - 1]) for k in range(1, lead_l)],
            axis=1,
        )
    else:
        transit = np.zeros((n_skus, 0), dtype=np.float64)

    sku_stockout_usd = np.zeros(n_skus, dtype=np.float64)
    sku_overstock_usd = np.zeros(n_skus, dtype=np.float64)
    sku_sold_units = np.zeros(n_skus, dtype=np.float64)
    sku_on_hand_sum = np.zeros(n_skus, dtype=np.float64)
    sku_s_zero_days = np.zeros(n_skus, dtype=np.int64)

    for t in range(horizon):
        demand_t = y_t[:, t]
        sold_t = np.minimum(on_hand, demand_t)
        lost_t = np.maximum(0.0, demand_t - on_hand)
        on_hand = on_hand - sold_t

        sku_sold_units += sold_t
        sku_stockout_usd += c_s_mat[:, t] * lost_t
        sku_overstock_usd += h_daily_mat[:, t] * on_hand
        sku_on_hand_sum += on_hand

        # Kiểm kê cuối ngày t: tính S_{j,t} bằng sum_{k=1..L} yhat_{j,t+k}
        fc_sum_next_l = np.sum(y_p_padded[:, t + 1 : t + 1 + lead_l], axis=1)
        s_t = compute_order_up_to_level(
            lead_time_forecast_sum=fc_sum_next_l,
            sigma=sig,
            z_star=z_star,
            lead_time_days=lead_l,
            rounding_mode=rounding_mode,
        )
        sku_s_zero_days += (s_t <= 0.0).astype(np.int64)

        inv_pos = on_hand + (np.sum(transit, axis=1) if lead_l > 1 else 0.0)
        order_qty = np.maximum(0.0, s_t - inv_pos)

        # Cập nhật luồng hàng đang vận chuyển sang sáng ngày t + 1
        if lead_l == 1:
            on_hand = on_hand + order_qty
        else:
            on_hand = on_hand + transit[:, 0]
            if lead_l > 2:
                transit[:, :-1] = transit[:, 1:]
            transit[:, -1] = order_qty

    sku_demand_units = np.sum(y_t, axis=1)
    sku_avg_on_hand = sku_on_hand_sum / float(horizon)
    all_mask = np.ones(n_skus, dtype=bool)
    overall = _aggregate_sku_kpis(
        mask=all_mask,
        sku_stockout_usd=sku_stockout_usd,
        sku_overstock_usd=sku_overstock_usd,
        sku_demand_units=sku_demand_units,
        sku_sold_units=sku_sold_units,
        sku_avg_on_hand=sku_avg_on_hand,
        sku_s_zero_days=sku_s_zero_days,
        horizon=horizon,
    )

    sbc_breakdown: dict[str, dict[str, Any]] = {}
    if sbc_classes is not None:
        sbc_arr = np.asarray([str(x) for x in sbc_classes], dtype=object)
        if sbc_arr.shape[0] != n_skus:
            raise ValueError(f"Độ dài sbc_classes ({sbc_arr.shape[0]}) != n_skus ({n_skus})")
        present_extra = sorted({str(x) for x in sbc_arr.tolist()} - set(SBC_CLASS_ORDER))
        ordered_classes = [*SBC_CLASS_ORDER, *present_extra]
        for cls_name in ordered_classes:
            cls_mask = sbc_arr == cls_name
            if cls_name in SBC_CLASS_ORDER or np.any(cls_mask):
                sbc_breakdown[cls_name] = _aggregate_sku_kpis(
                    mask=cls_mask,
                    sku_stockout_usd=sku_stockout_usd,
                    sku_overstock_usd=sku_overstock_usd,
                    sku_demand_units=sku_demand_units,
                    sku_sold_units=sku_sold_units,
                    sku_avg_on_hand=sku_avg_on_hand,
                    sku_s_zero_days=sku_s_zero_days,
                    horizon=horizon,
                    overall_total_cost=float(overall["total_cost_usd"]),
                )

    return {
        "scenario_id": f"L{lead_l}_r{int(cost_ratio_r) if float(cost_ratio_r).is_integer() else cost_ratio_r}",
        "lead_time_days": lead_l,
        "cost_ratio_r": float(cost_ratio_r),
        "gross_margin": float(gross_margin),
        "rounding_mode": str(rounding_mode),
        "critical_ratio": cr_val,
        "z_star": z_star,
        **overall,
        "sbc_breakdown": sbc_breakdown,
    }


def run_inventory_simulation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray | None = None,
    prices: np.ndarray | float | None = None,
    *,
    y_true_folds: Any | None = None,
    y_pred_folds: Any | None = None,
    fixed_sigma: np.ndarray | None = None,
    sbc_classes: Sequence[str] | np.ndarray | None = None,
    y_train_for_sbc: np.ndarray | None = None,
    lead_times: Sequence[int] = (3, 7),
    cost_ratios: Sequence[float] = (3, 4, 5),
    gross_margin: float = 0.25,
    rounding_mode: str = "ceil",
    model_name: str = "model",
    fold_name: str = "eval",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy mô phỏng tồn kho mất đơn 6 kịch bản (L thuộc {3,7} x r thuộc {3,4,5}) và đối chiếu với fixed-sigma."""
    t0 = time.perf_counter()
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.ndim != 2 or y_t.shape != y_p.shape:
        raise ValueError(
            f"y_true và y_pred phải là mảng 2D (N, H) khớp kích thước, nhận được {y_t.shape} so với {y_p.shape}"
        )
    n_skus, horizon = y_t.shape

    if sigma is not None:
        model_sigma = np.asarray(sigma, dtype=np.float64).ravel()
        sigma_source = "explicit_sigma"
    elif y_true_folds is not None and y_pred_folds is not None:
        model_sigma = estimate_oof_sigma(y_true_folds, y_pred_folds)
        sigma_source = "oof_cv"
    else:
        raise ValueError("Cần cung cấp `sigma` hoặc đồng thời cả `y_true_folds` và `y_pred_folds`.")

    if sbc_classes is None and y_train_for_sbc is not None:
        configs = load_configs()
        sbc_cfg = configs.get("eval_inventory", {}).get("sbc_thresholds", {})
        sbc_resolved: Sequence[str] | np.ndarray | None = classify_sbc_series(
            y_train_for_sbc,
            adi_threshold=float(sbc_cfg.get("adi", 1.32)),
            cv2_threshold=float(sbc_cfg.get("cv2", 0.49)),
        )
    else:
        sbc_resolved = sbc_classes

    if fixed_sigma is not None:
        ref_sigma = np.asarray(fixed_sigma, dtype=np.float64).ravel()
        fixed_sigma_source = "provided_reference_sigma"
    elif y_true_folds is not None:
        oof_true_cat = _stack_oof_folds(y_true_folds, "y_true_folds")
        ddof = 1 if oof_true_cat.shape[1] > 1 else 0
        ref_sigma = np.std(oof_true_cat, axis=1, ddof=ddof)
        fixed_sigma_source = "oof_empirical_demand_std"
    else:
        ref_sigma = np.full(n_skus, float(np.mean(model_sigma)), dtype=np.float64)
        fixed_sigma_source = "cross_sku_mean_sigma"

    scenarios: dict[str, dict[str, Any]] = {}
    fixed_sigma_comparison: dict[str, dict[str, Any]] = {}

    for lead_l in lead_times:
        for ratio_r in cost_ratios:
            model_res = simulate_single_scenario(
                y_true=y_t,
                y_pred=y_p,
                sigma=model_sigma,
                prices=prices,
                lead_time_days=int(lead_l),
                cost_ratio_r=float(ratio_r),
                gross_margin=gross_margin,
                rounding_mode=rounding_mode,
                sbc_classes=sbc_resolved,
            )
            scen_key = str(model_res["scenario_id"])
            scenarios[scen_key] = model_res

            fixed_res = simulate_single_scenario(
                y_true=y_t,
                y_pred=y_p,
                sigma=ref_sigma,
                prices=prices,
                lead_time_days=int(lead_l),
                cost_ratio_r=float(ratio_r),
                gross_margin=gross_margin,
                rounding_mode=rounding_mode,
                sbc_classes=sbc_resolved,
            )
            fixed_sigma_comparison[scen_key] = {
                "lead_time_days": int(lead_l),
                "cost_ratio_r": float(ratio_r),
                "model_sigma_kpis": {
                    "total_cost_usd": model_res["total_cost_usd"],
                    "stockout_usd": model_res["stockout_usd"],
                    "overstock_usd": model_res["overstock_usd"],
                    "fill_rate_pct": model_res["fill_rate_pct"],
                    "avg_on_hand": model_res["avg_on_hand"],
                },
                "fixed_sigma_kpis": {
                    "total_cost_usd": fixed_res["total_cost_usd"],
                    "stockout_usd": fixed_res["stockout_usd"],
                    "overstock_usd": fixed_res["overstock_usd"],
                    "fill_rate_pct": fixed_res["fill_rate_pct"],
                    "avg_on_hand": fixed_res["avg_on_hand"],
                },
                "delta_model_minus_fixed": {
                    "total_cost_usd": float(
                        model_res["total_cost_usd"] - fixed_res["total_cost_usd"]
                    ),
                    "stockout_usd": float(model_res["stockout_usd"] - fixed_res["stockout_usd"]),
                    "overstock_usd": float(model_res["overstock_usd"] - fixed_res["overstock_usd"]),
                    "fill_rate_pct": float(model_res["fill_rate_pct"] - fixed_res["fill_rate_pct"]),
                    "avg_on_hand": float(model_res["avg_on_hand"] - fixed_res["avg_on_hand"]),
                },
            }

    # Kiểm tra tính đơn điệu kinh tế theo thời gian giao hàng (L_high > L_low) khi có nhiều mức lead time
    sorted_leads = sorted(int(v) for v in set(lead_times))
    monotonicity_l_cost_holds = True
    if len(sorted_leads) >= 2:
        l_low, l_high = sorted_leads[0], sorted_leads[-1]
        for ratio_r in cost_ratios:
            r_lbl = int(ratio_r) if float(ratio_r).is_integer() else ratio_r
            c_low = scenarios[f"L{l_low}_r{r_lbl}"]["total_cost_usd"]
            c_high = scenarios[f"L{l_high}_r{r_lbl}"]["total_cost_usd"]
            if c_high < c_low:
                monotonicity_l_cost_holds = False

    report: dict[str, Any] = {
        "model": str(model_name),
        "eval_fold": str(fold_name),
        "n_skus": int(n_skus),
        "horizon_days": int(horizon),
        "gross_margin_m": float(gross_margin),
        "h_daily_formula": "c_s / (7 * r)",
        "rounding_mode": str(rounding_mode),
        "sigma_source": sigma_source,
        "fixed_sigma_source": fixed_sigma_source,
        "sigma_summary": {
            "model_sigma_mean": float(np.mean(model_sigma)),
            "model_sigma_median": float(np.median(model_sigma)),
            "model_sigma_p90": float(np.percentile(model_sigma, 90)),
            "fixed_sigma_mean": float(np.mean(ref_sigma)),
            "fixed_sigma_median": float(np.median(ref_sigma)),
            "fixed_sigma_p90": float(np.percentile(ref_sigma, 90)),
        },
        "lead_times_days": [int(v) for v in lead_times],
        "cost_ratios_r": [float(v) for v in cost_ratios],
        "l_cost_monotonicity_passed": monotonicity_l_cost_holds,
        "scenarios": scenarios,
        "fixed_vs_model_sigma": fixed_sigma_comparison,
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def _load_or_compute_snaive_pred(
    sales_df: pl.DataFrame,
    split: SplitSpec,
    predictions_dir: Path | None,
    canonical_ids: list[str],
) -> tuple[np.ndarray, str]:
    horizon = split.eval_end_d - split.eval_start_d + 1
    if predictions_dir is not None:
        candidate = Path(predictions_dir) / f"m0a_snaive_{split.name}.parquet"
        if candidate.is_file():
            pred_df = pl.read_parquet(candidate)
            arr = validate_prediction_frame(pred_df, canonical_ids, horizon=horizon)
            return arr.astype(np.float64), _to_portable_path_str(candidate)

    pred_df = predict_from_horizontal_df(sales_df, split=split, model_name="snaive")
    arr = validate_prediction_frame(pred_df, canonical_ids, horizon=horizon)
    return arr.astype(np.float64), "computed_in_memory:predict_snaive"


def run_snaive_inventory_smoke(
    *,
    data_raw_dir: Path | None = None,
    predictions_dir: Path | None = None,
    output_path: Path | None = None,
    eval_fold: str = "fold_2",
    oof_folds: Sequence[str] = ("fold_1", "fold_3_yoy"),
) -> dict[str, Any]:
    """Chạy kiểm thử smoke tồn kho Gate 1 trên M0a sNaive (đánh giá Fold 2 bằng OOF sigma từ Fold 1+3)."""
    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    project_cfg = configs["project"]
    inv_cfg = configs["eval_inventory"]["inventory_simulation"]
    sbc_cfg = configs["eval_inventory"]["sbc_thresholds"]

    work_paths = resolve_work_paths(project_cfg=project_cfg, repo_root=repo_root)
    raw_dir = Path(data_raw_dir) if data_raw_dir is not None else work_paths.data_raw_dir
    preds_dir = (
        Path(predictions_dir)
        if predictions_dir is not None
        else (work_paths.outputs_dir / "predictions")
    )
    out_path = (
        Path(output_path)
        if output_path is not None
        else (work_paths.outputs_dir / "metrics" / "inventory_snaive_smoke.json")
    )

    eval_split = get_split(eval_fold, project_cfg=project_cfg)
    if eval_split.is_locked_test:
        raise ValueError(
            "Lần chạy smoke tồn kho không được chạm vào tập locked_test (d_1914..1941)."
        )
    oof_split_specs = [get_split(name, project_cfg=project_cfg) for name in oof_folds]
    for sp in oof_split_specs:
        if sp.is_locked_test:
            raise ValueError(f"Phân chia OOF sigma {sp.name!r} không được là locked_test.")

    max_needed_d = max(
        eval_split.eval_end_d,
        *(sp.eval_end_d for sp in oof_split_specs),
    )
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    needed_d_cols = [f"d_{d}" for d in range(1, max_needed_d + 1)]
    sales_df = pl.scan_csv(raw_dir / SALES_FILENAME).select([*meta_cols, *needed_d_cols]).collect()
    calendar_df = pl.read_csv(raw_dir / CALENDAR_FILENAME)
    sell_prices_df = pl.read_csv(raw_dir / SELL_PRICES_FILENAME)

    meta_df = sales_df.select(meta_cols)
    canonical_ids = [str(v) for v in meta_df["id"].to_list()]

    y_true_oof: list[np.ndarray] = []
    y_pred_oof: list[np.ndarray] = []
    pred_sources: dict[str, str] = {}
    for sp in oof_split_specs:
        eval_cols = [f"d_{d}" for d in range(sp.eval_start_d, sp.eval_end_d + 1)]
        y_true_oof.append(sales_df.select(eval_cols).to_numpy().astype(np.float64))
        pred_arr, src_str = _load_or_compute_snaive_pred(
            sales_df=sales_df,
            split=sp,
            predictions_dir=preds_dir,
            canonical_ids=canonical_ids,
        )
        y_pred_oof.append(pred_arr)
        pred_sources[sp.name] = src_str

    eval_d_cols = [f"d_{d}" for d in range(eval_split.eval_start_d, eval_split.eval_end_d + 1)]
    y_eval_true = sales_df.select(eval_d_cols).to_numpy().astype(np.float64)
    y_eval_pred, eval_src = _load_or_compute_snaive_pred(
        sales_df=sales_df,
        split=eval_split,
        predictions_dir=preds_dir,
        canonical_ids=canonical_ids,
    )
    pred_sources[eval_split.name] = eval_src

    # Phân loại SBC nghiêm ngặt trên lịch sử huấn luyện <= eval_split.train_end_d (không rò rỉ tập đánh giá)
    train_d_cols = [f"d_{d}" for d in range(eval_split.train_start_d, eval_split.train_end_d + 1)]
    y_train_eval = sales_df.select(train_d_cols).to_numpy().astype(np.float64)
    sbc_labels = classify_sbc_series(
        y_train_eval,
        adi_threshold=float(sbc_cfg.get("adi", 1.32)),
        cv2_threshold=float(sbc_cfg.get("cv2", 0.49)),
    )

    prices_eval = build_prices_weight_window(
        meta_df=meta_df,
        calendar_df=calendar_df,
        sell_prices_df=sell_prices_df,
        weight_start_d=eval_split.eval_start_d,
        weight_end_d=eval_split.eval_end_d,
    )

    result = run_inventory_simulation(
        y_true=y_eval_true,
        y_pred=y_eval_pred,
        prices=prices_eval,
        y_true_folds=y_true_oof,
        y_pred_folds=y_pred_oof,
        sbc_classes=sbc_labels,
        lead_times=[int(v) for v in inv_cfg.get("lead_times_days", [3, 7])],
        cost_ratios=[float(v) for v in inv_cfg.get("cost_ratios_r", [3, 4, 5])],
        gross_margin=float(inv_cfg.get("gross_margin_m", 0.25)),
        rounding_mode=str(inv_cfg.get("rounding_mode", "ceil")),
        model_name="m0a_snaive",
        fold_name=eval_split.name,
        output_path=None,
    )
    result["oof_folds"] = [sp.name for sp in oof_split_specs]
    result["eval_window_d"] = [int(eval_split.eval_start_d), int(eval_split.eval_end_d)]
    result["locked_test_touched"] = False
    result["prediction_sources"] = pred_sources

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.inventory_sim",
        description="Chạy mô phỏng tồn kho M5 mất đơn 6 kịch bản theo ADR-003.",
    )
    parser.add_argument(
        "--smoke-snaive", action="store_true", help="Chạy kiểm thử smoke M0a sNaive trên Fold 2."
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--eval-fold", type=str, default="fold_2")
    parser.add_argument("--oof-folds", nargs="+", default=["fold_1", "fold_3_yoy"])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.smoke_snaive:
        report = run_snaive_inventory_smoke(
            data_raw_dir=args.data_raw_dir,
            predictions_dir=args.predictions_dir,
            output_path=args.output_path,
            eval_fold=args.eval_fold,
            oof_folds=args.oof_folds,
        )
        print(
            json.dumps(
                {
                    "model": report["model"],
                    "eval_fold": report["eval_fold"],
                    "l_cost_monotonicity_passed": report["l_cost_monotonicity_passed"],
                    "scenarios_total_cost_usd": {
                        k: round(v["total_cost_usd"], 2) for k, v in report["scenarios"].items()
                    },
                },
                indent=2,
            )
        )
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

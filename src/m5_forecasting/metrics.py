"""Các chỉ số WRMSSE phân cấp cho M5, lưu trữ tài nguyên đánh giá, bộ đánh giá CV baseline và hàm feval LightGBM 4.x."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    import pandas as pd

    from m5_forecasting.splits import SplitSpec

_REQUIRED_META_COLS = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")

EXPERIMENTS_LEDGER_COLUMNS: tuple[str, ...] = (
    "run_id",
    "timestamp_utc",
    "exp_id",
    "model_family",
    "scope",
    "fold",
    "git_sha",
    "seed",
    "wrmsse_12lv",
    "rmse",
    "wape",
    "bias_pct",
    "peak_rss_gb",
    "runtime_sec",
    "config_path",
    "notes",
)

DEFAULT_BASELINE_SPECS: dict[str, dict[str, str]] = {
    "m0a_snaive": {
        "baseline_key": "snaive",
        "model_family": "statistical_snaive",
        "label": "M0a sNaive (m=7)",
    },
    "m0b_ma28": {
        "baseline_key": "ma28",
        "model_family": "statistical_ma28",
        "label": "M0b MA-28",
    },
    "m1a_croston_sba": {
        "baseline_key": "croston_sba",
        "model_family": "statistical_croston_sba",
        "label": "M1a Croston/SBA (alpha=0.1)",
    },
    "m1b_ridge": {
        "baseline_key": "",
        "model_family": "linear_ridge_direct28",
        "label": "M1b Ridge Direct-28",
    },
}


def _extract_meta_columns(
    meta_df: pl.DataFrame | pd.DataFrame,
    columns: Sequence[str],
) -> dict[str, list[Any]]:
    if isinstance(meta_df, pl.DataFrame):
        missing = [col for col in columns if col not in meta_df.columns]
        if missing:
            raise ValueError(f"meta_df thiếu các cột bắt buộc: {missing}")
        return {col: meta_df[col].to_list() for col in columns}

    missing = [col for col in columns if col not in meta_df.columns]
    if missing:
        raise ValueError(f"meta_df thiếu các cột bắt buộc: {missing}")
    return {col: meta_df[col].tolist() for col in columns}


def _has_column(meta_df: pl.DataFrame | pd.DataFrame, col: str) -> bool:
    return col in meta_df.columns


def _append_group_level(
    keys: Sequence[Any],
    n_bottom: int,
    level_id: int,
    prefix: str,
    row_offset: int,
    row_parts: list[np.ndarray],
    col_parts: list[np.ndarray],
    level_parts: list[np.ndarray],
    series_ids: list[str],
) -> int:
    unique_keys = sorted(set(keys))
    key_to_local_idx = {key: idx for idx, key in enumerate(unique_keys)}
    local_rows = np.fromiter(
        (key_to_local_idx[key] for key in keys),
        dtype=np.int64,
        count=n_bottom,
    )
    n_groups = len(unique_keys)
    row_parts.append(local_rows + row_offset)
    col_parts.append(np.arange(n_bottom, dtype=np.int64))
    level_parts.append(np.full(n_groups, level_id, dtype=np.int8))
    for key in unique_keys:
        if isinstance(key, tuple):
            joined = "_".join(str(part) for part in key)
            series_ids.append(f"{prefix}:{joined}")
        else:
            series_ids.append(f"{prefix}:{key}")
    return row_offset + n_groups


def build_hierarchy_matrix(
    meta_df: pl.DataFrame | pd.DataFrame,
) -> tuple[csr_matrix, np.ndarray, list[str]]:
    """Xây dựng ma trận tổng hợp phân cấp M5 12 cấp dạng CSR (S) từ metadata cấp đáy."""
    cols = _extract_meta_columns(meta_df, _REQUIRED_META_COLS)
    n_bottom = len(cols["id"])
    if n_bottom == 0:
        raise ValueError("meta_df phải chứa ít nhất một dòng")

    item_ids = [str(v) for v in cols["item_id"]]
    dept_ids = [str(v) for v in cols["dept_id"]]
    cat_ids = [str(v) for v in cols["cat_id"]]
    store_ids = [str(v) for v in cols["store_id"]]
    state_ids = [str(v) for v in cols["state_id"]]
    bottom_ids = [str(v) for v in cols["id"]]

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    level_parts: list[np.ndarray] = []
    series_ids: list[str] = []
    row_offset = 0

    # L1: Tổng toàn hệ thống
    row_parts.append(np.zeros(n_bottom, dtype=np.int64))
    col_parts.append(np.arange(n_bottom, dtype=np.int64))
    level_parts.append(np.array([1], dtype=np.int8))
    series_ids.append("L1:all")
    row_offset += 1

    # Các cấp trung gian L2..L11
    level_specs: list[tuple[int, str, Sequence[Any]]] = [
        (2, "L2", state_ids),
        (3, "L3", store_ids),
        (4, "L4", cat_ids),
        (5, "L5", dept_ids),
        (6, "L6", list(zip(state_ids, cat_ids, strict=True))),
        (7, "L7", list(zip(state_ids, dept_ids, strict=True))),
        (8, "L8", list(zip(store_ids, cat_ids, strict=True))),
        (9, "L9", list(zip(store_ids, dept_ids, strict=True))),
        (10, "L10", item_ids),
        (11, "L11", list(zip(state_ids, item_ids, strict=True))),
    ]
    for level_id, prefix, keys in level_specs:
        row_offset = _append_group_level(
            keys=keys,
            n_bottom=n_bottom,
            level_id=level_id,
            prefix=prefix,
            row_offset=row_offset,
            row_parts=row_parts,
            col_parts=col_parts,
            level_parts=level_parts,
            series_ids=series_ids,
        )

    # L12: Ma trận đơn vị cấp đáy giữ nguyên chính xác thứ tự dòng của meta_df
    row_parts.append(np.arange(n_bottom, dtype=np.int64) + row_offset)
    col_parts.append(np.arange(n_bottom, dtype=np.int64))
    level_parts.append(np.full(n_bottom, 12, dtype=np.int8))
    series_ids.extend(bottom_ids)
    n_total = row_offset + n_bottom

    rows = np.concatenate(row_parts)
    cols_idx = np.concatenate(col_parts)
    data = np.ones(rows.size, dtype=np.float64)
    S_csr = csr_matrix((data, (rows, cols_idx)), shape=(n_total, n_bottom), dtype=np.float64)
    level_ids = np.concatenate(level_parts).astype(np.int8, copy=False)
    return S_csr, level_ids, series_ids


def _build_store_hierarchy_matrix(
    meta_df: pl.DataFrame | pd.DataFrame,
) -> tuple[csr_matrix, np.ndarray, list[str]]:
    """Xây dựng ma trận tổng hợp phân cấp 4 cấp theo cửa hàng dạng CSR (L3, L8, L9, L12)."""
    cols = _extract_meta_columns(meta_df, _REQUIRED_META_COLS)
    n_bottom = len(cols["id"])
    if n_bottom == 0:
        raise ValueError("store_meta_df phải chứa ít nhất một dòng")

    dept_ids = [str(v) for v in cols["dept_id"]]
    cat_ids = [str(v) for v in cols["cat_id"]]
    store_ids = [str(v) for v in cols["store_id"]]
    bottom_ids = [str(v) for v in cols["id"]]

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    level_parts: list[np.ndarray] = []
    series_ids: list[str] = []
    row_offset = 0

    for level_id, prefix, keys in (
        (3, "L3", store_ids),
        (8, "L8", list(zip(store_ids, cat_ids, strict=True))),
        (9, "L9", list(zip(store_ids, dept_ids, strict=True))),
    ):
        row_offset = _append_group_level(
            keys=keys,
            n_bottom=n_bottom,
            level_id=level_id,
            prefix=prefix,
            row_offset=row_offset,
            row_parts=row_parts,
            col_parts=col_parts,
            level_parts=level_parts,
            series_ids=series_ids,
        )

    row_parts.append(np.arange(n_bottom, dtype=np.int64) + row_offset)
    col_parts.append(np.arange(n_bottom, dtype=np.int64))
    level_parts.append(np.full(n_bottom, 12, dtype=np.int8))
    series_ids.extend(bottom_ids)
    n_total = row_offset + n_bottom

    rows = np.concatenate(row_parts)
    cols_idx = np.concatenate(col_parts)
    data = np.ones(rows.size, dtype=np.float64)
    S_csr = csr_matrix((data, (rows, cols_idx)), shape=(n_total, n_bottom), dtype=np.float64)
    level_ids = np.concatenate(level_parts).astype(np.int8, copy=False)
    return S_csr, level_ids, series_ids


def compute_scales_and_weights(
    S: csr_matrix,
    level_ids: np.ndarray,
    y_train: np.ndarray,
    prices_weight_window: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Tính hệ số chuẩn hóa WRMSSE (cắt số 0 mở đầu sau khi tổng hợp) và trọng số doanh thu USD."""
    y_arr = np.asarray(y_train, dtype=np.float64)
    prices_arr = np.asarray(prices_weight_window, dtype=np.float64)
    level_arr = np.asarray(level_ids, dtype=np.int8)

    if y_arr.ndim != 2:
        raise ValueError(
            f"y_train phải là mảng 2D (N_bottom, T_train), nhận được kích thước {y_arr.shape}"
        )
    if prices_arr.ndim != 2 or prices_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            "prices_weight_window phải là mảng 2D khớp số dòng N_bottom của y_train: "
            f"nhận được {prices_arr.shape} so với y_train {y_arr.shape}"
        )
    if S.shape != (level_arr.size, y_arr.shape[0]):
        raise ValueError(
            f"Kích thước không khớp: S={S.shape}, level_ids={level_arr.shape}, y_train={y_arr.shape}"
        )

    n_total, t_train = S.shape[0], y_arr.shape[1]
    prices_clean = np.where(np.isfinite(prices_arr), prices_arr, 0.0)

    # Tổng hợp theo cây phân cấp trước khi cắt các số 0 mở đầu
    y_all = np.asarray(S @ y_arr, dtype=np.float64)
    scales = np.zeros(n_total, dtype=np.float64)
    if t_train >= 2:
        pos_mask = y_all > 0.0
        has_pos = np.any(pos_mask, axis=1)
        t0 = np.argmax(pos_mask, axis=1)
        valid_scale = has_pos & (t0 < t_train - 1)
        if np.any(valid_scale):
            valid_indices = np.flatnonzero(valid_scale)
            unique_t0 = np.unique(t0[valid_indices])
            for start_t in unique_t0:
                group_idx = valid_indices[t0[valid_indices] == start_t]
                diffs = np.diff(y_all[group_idx, int(start_t) :], axis=1)
                scales[group_idx] = np.mean(diffs * diffs, axis=1)

    # Trọng số theo doanh thu USD trên cửa sổ tính trọng số gần nhất
    w_len = prices_clean.shape[1]
    if t_train >= w_len:
        y_w = y_arr[:, -w_len:]
        p_w = prices_clean
    else:
        y_w = y_arr
        p_w = prices_clean[:, -t_train:]

    v_bottom = np.sum(y_w * p_w, axis=1)
    v_all = np.asarray(S @ v_bottom, dtype=np.float64).ravel()

    unique_levels = np.unique(level_arr)
    n_levels = int(unique_levels.size)
    per_level_weight = 1.0 / float(n_levels) if n_levels > 0 else 0.0

    top_level = int(unique_levels[0]) if n_levels > 0 else 1
    v_total = float(np.sum(v_all[level_arr == top_level]))

    if v_total <= 0.0 or not np.isfinite(v_total):
        weights = np.zeros(n_total, dtype=np.float64)
    else:
        weights = per_level_weight * (v_all / v_total)

    # Chống lỗi IEEE-754 0 * inf = NaN và chuẩn hóa lại trọng số theo từng cấp
    n_edge = int(np.sum((scales == 0.0) & (weights > 0.0)))
    if n_edge > 0:
        for lvl in unique_levels:
            lvl_mask = level_arr == lvl
            if np.any(lvl_mask & (scales == 0.0) & (weights > 0.0)):
                weights[lvl_mask & (scales <= 0.0)] = 0.0
                valid_lvl = lvl_mask & (scales > 0.0) & (weights > 0.0)
                lvl_sum = float(np.sum(weights[valid_lvl]))
                if lvl_sum > 0.0:
                    weights[valid_lvl] *= per_level_weight / lvl_sum

    return scales, weights, n_edge


def compute_secondary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính các chỉ số phụ cấp đáy gồm RMSE, WAPE và Bias%."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Kích thước không khớp: y_true={y_t.shape}, y_pred={y_p.shape}")

    err = y_p - y_t
    rmse = float(np.sqrt(np.mean(err * err)))
    sum_true = float(np.sum(y_t))
    abs_true_sum = float(np.sum(np.abs(y_t)))
    wape = float(np.sum(np.abs(err)) / max(abs_true_sum, 1e-12))
    bias_pct = float(100.0 * np.sum(err) / max(sum_true, 1e-12))
    return {"rmse": rmse, "wape": wape, "bias_pct": bias_pct}


def save_wrmsse_assets(
    path: Path,
    S: csr_matrix,
    level_ids: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
    n_edge: int,
    series_ids: list[str] | None = None,
) -> Path:
    """Lưu trữ ma trận phân cấp WRMSSE, hệ số chuẩn hóa và trọng số đã tính sẵn ra tệp .npz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    S_csr = S.tocsr()
    ids_arr = np.array(series_ids if series_ids is not None else [], dtype=str)
    np.savez_compressed(
        out_path,
        S_data=np.asarray(S_csr.data, dtype=np.float64),
        S_indices=np.asarray(S_csr.indices, dtype=np.int32),
        S_indptr=np.asarray(S_csr.indptr, dtype=np.int64),
        S_shape=np.array(S_csr.shape, dtype=np.int64),
        level_ids=np.asarray(level_ids, dtype=np.int8),
        scales=np.asarray(scales, dtype=np.float64),
        weights=np.asarray(weights, dtype=np.float64),
        n_edge=np.array([int(n_edge)], dtype=np.int64),
        series_ids=ids_arr,
    )
    return out_path


def load_wrmsse_assets(path: Path) -> dict[str, Any]:
    """Nạp các tài nguyên WRMSSE đã lưu từ tệp .npz mà không dùng pickle."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        shape = tuple(int(v) for v in data["S_shape"])
        S = csr_matrix(
            (data["S_data"], data["S_indices"], data["S_indptr"]),
            shape=shape,
            dtype=np.float64,
        )
        level_ids = np.asarray(data["level_ids"], dtype=np.int8)
        scales = np.asarray(data["scales"], dtype=np.float64)
        weights = np.asarray(data["weights"], dtype=np.float64)
        n_edge = int(data["n_edge"][0])
        series_ids = [str(v) for v in data["series_ids"].tolist()]
    return {
        "S": S,
        "level_ids": level_ids,
        "scales": scales,
        "weights": weights,
        "n_edge": n_edge,
        "series_ids": series_ids,
    }


class WRMSSEEvaluator:
    """Bộ đánh giá WRMSSE 12 cấp (hoặc phân cấp tùy chỉnh) cho M5."""

    def __init__(
        self,
        S: csr_matrix,
        level_ids: np.ndarray,
        scales: np.ndarray,
        weights: np.ndarray,
        n_edge: int = 0,
        series_ids: list[str] | None = None,
    ) -> None:
        self.S = S.tocsr()
        self.level_ids = np.asarray(level_ids, dtype=np.int8)
        self.scales = np.asarray(scales, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.n_edge = int(n_edge)
        self.series_ids = list(series_ids) if series_ids is not None else []
        self.valid_mask = (self.scales > 0.0) & (self.weights > 0.0)

    @classmethod
    def from_raw(
        cls,
        meta_df: pl.DataFrame | pd.DataFrame,
        y_train: np.ndarray,
        prices_weight_window: np.ndarray,
    ) -> WRMSSEEvaluator:
        S, level_ids, series_ids = build_hierarchy_matrix(meta_df)
        scales, weights, n_edge = compute_scales_and_weights(
            S=S,
            level_ids=level_ids,
            y_train=y_train,
            prices_weight_window=prices_weight_window,
        )
        return cls(
            S=S,
            level_ids=level_ids,
            scales=scales,
            weights=weights,
            n_edge=n_edge,
            series_ids=series_ids,
        )

    @classmethod
    def from_assets(cls, path: Path) -> WRMSSEEvaluator:
        assets = load_wrmsse_assets(path)
        return cls(
            S=assets["S"],
            level_ids=assets["level_ids"],
            scales=assets["scales"],
            weights=assets["weights"],
            n_edge=assets["n_edge"],
            series_ids=assets["series_ids"],
        )

    def save_assets(self, path: Path) -> Path:
        return save_wrmsse_assets(
            path=path,
            S=self.S,
            level_ids=self.level_ids,
            scales=self.scales,
            weights=self.weights,
            n_edge=self.n_edge,
            series_ids=self.series_ids,
        )

    def _compute_rmsse(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        y_t = np.asarray(y_true, dtype=np.float64)
        y_p = np.asarray(y_pred, dtype=np.float64)
        if y_t.shape != y_p.shape:
            raise ValueError(f"Kích thước không khớp: y_true={y_t.shape}, y_pred={y_p.shape}")
        if y_t.ndim != 2 or y_t.shape[0] != self.S.shape[1]:
            raise ValueError(
                f"Kỳ vọng mảng 2D với {self.S.shape[1]} chuỗi cấp đáy, nhận được {y_t.shape}"
            )
        e_all = np.asarray(self.S @ (y_t - y_p), dtype=np.float64)
        mse_all = np.mean(e_all * e_all, axis=1)
        rmsse = np.zeros(self.S.shape[0], dtype=np.float64)
        if np.any(self.valid_mask):
            rmsse[self.valid_mask] = np.sqrt(
                mse_all[self.valid_mask] / self.scales[self.valid_mask]
            )
        return rmsse

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not np.any(self.valid_mask):
            _ = np.asarray(y_true, dtype=np.float64)
            _ = np.asarray(y_pred, dtype=np.float64)
            return 0.0
        rmsse = self._compute_rmsse(y_true, y_pred)
        return float(np.sum(self.weights[self.valid_mask] * rmsse[self.valid_mask]))

    def evaluate_detailed(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        rmsse = self._compute_rmsse(y_true, y_pred)
        wrmsse = (
            float(np.sum(self.weights[self.valid_mask] * rmsse[self.valid_mask]))
            if np.any(self.valid_mask)
            else 0.0
        )

        level_wrmsse: dict[int, float] = {}
        for lvl in np.unique(self.level_ids):
            lvl_int = int(lvl)
            lvl_valid = (self.level_ids == lvl_int) & self.valid_mask
            lvl_w_sum = float(np.sum(self.weights[lvl_valid]))
            if lvl_w_sum > 0.0:
                level_wrmsse[lvl_int] = float(
                    np.sum(self.weights[lvl_valid] * rmsse[lvl_valid]) / lvl_w_sum
                )
            else:
                level_wrmsse[lvl_int] = 0.0

        secondary = compute_secondary_metrics(y_true, y_pred)
        return {
            "wrmsse": wrmsse,
            "level_wrmsse": level_wrmsse,
            "n_edge": self.n_edge,
            **secondary,
        }


def make_store_wrmsse_feval(
    store_meta_df: pl.DataFrame | pd.DataFrame,
    y_train_store: np.ndarray,
    prices_weight_window: np.ndarray,
    y_val_true: np.ndarray | None = None,
    horizon: int = 28,
    val_item_ids: Sequence[str] | np.ndarray | None = None,
    val_days: Sequence[int] | np.ndarray | None = None,
    eval_start_d: int | None = None,
    store_item_codes: Sequence[int] | np.ndarray | None = None,
    val_item_codes: Sequence[int] | np.ndarray | None = None,
) -> Callable[[np.ndarray, Any], tuple[str, float, bool]]:
    """Tạo hàm đánh giá feval WRMSSE 4 cấp theo cửa hàng (L3+L8+L9+L12) tương thích với LightGBM 4.x."""
    if horizon < 1:
        raise ValueError(f"horizon phải >= 1, nhận được {horizon}")

    S_store, level_ids_store, series_ids_store = _build_store_hierarchy_matrix(store_meta_df)
    scales, weights, n_edge = compute_scales_and_weights(
        S=S_store,
        level_ids=level_ids_store,
        y_train=y_train_store,
        prices_weight_window=prices_weight_window,
    )
    evaluator = WRMSSEEvaluator(
        S=S_store,
        level_ids=level_ids_store,
        scales=scales,
        weights=weights,
        n_edge=n_edge,
        series_ids=series_ids_store,
    )
    n_items = S_store.shape[1]

    # Xây dựng ánh xạ khóa chuẩn -> chỉ số dòng của cửa hàng khớp kiểu khóa tập validation
    if val_item_codes is not None:
        if store_item_codes is not None:
            store_keys: list[Any] = [int(v) for v in np.asarray(store_item_codes).tolist()]
            if len(store_keys) != n_items:
                raise ValueError(
                    f"Độ dài store_item_codes ({len(store_keys)}) != n_items ({n_items})"
                )
        elif _has_column(store_meta_df, "item_id_code"):
            meta_codes = _extract_meta_columns(store_meta_df, ("item_id_code",))["item_id_code"]
            store_keys = [int(v) for v in meta_codes]
        else:
            raise ValueError(
                "Cần có store_item_codes hoặc store_meta_df['item_id_code'] khi dùng val_item_codes"
            )
    else:
        meta_items = _extract_meta_columns(store_meta_df, ("item_id",))["item_id"]
        store_keys = [str(v) for v in meta_items]

    key_to_idx = {key: idx for idx, key in enumerate(store_keys)}

    use_scatter = val_days is not None or eval_start_d is not None
    if use_scatter:
        if val_days is None or eval_start_d is None:
            raise ValueError("Phải cung cấp đồng thời cả val_days và eval_start_d")
        val_days_arr = np.asarray(val_days, dtype=np.int64).ravel()

        if val_item_codes is not None:
            val_keys: list[Any] = [int(v) for v in np.asarray(val_item_codes).tolist()]
        elif val_item_ids is not None:
            val_keys = [str(v) for v in np.asarray(val_item_ids).tolist()]
        else:
            raise ValueError(
                "Phải cung cấp val_item_codes hoặc val_item_ids khi đã chỉ định val_days"
            )

        if len(val_keys) != val_days_arr.size:
            raise ValueError(
                f"Độ dài khóa validation ({len(val_keys)}) != độ dài val_days ({val_days_arr.size})"
            )

        try:
            mapped_items = np.array([key_to_idx[k] for k in val_keys], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Khóa sản phẩm tập validation không tồn tại {exc.args[0]!r}") from exc

        day_offsets = val_days_arr - int(eval_start_d)
        valid_rows = (day_offsets >= 0) & (day_offsets < horizon)
        scatter_item_idx = mapped_items[valid_rows]
        scatter_day_idx = day_offsets[valid_rows]
        n_expected_rows = int(val_days_arr.size)
    else:
        valid_rows = None
        scatter_item_idx = None
        scatter_day_idx = None
        n_expected_rows = n_items * horizon

    precomputed_true_mat: np.ndarray | None = None
    if y_val_true is not None:
        true_arr = np.asarray(y_val_true, dtype=np.float64)
        if true_arr.ndim == 2:
            if true_arr.shape != (n_items, horizon):
                raise ValueError(
                    f"Kích thước y_val_true {true_arr.shape} != kỳ vọng ({n_items}, {horizon})"
                )
            precomputed_true_mat = true_arr
        elif true_arr.ndim == 1 and use_scatter:
            if true_arr.size != n_expected_rows:
                raise ValueError(
                    f"Kích thước mảng 1D y_val_true ({true_arr.size}) != kích thước val_days ({n_expected_rows})"
                )
            true_mat = np.zeros((n_items, horizon), dtype=np.float64)
            true_mat[scatter_item_idx, scatter_day_idx] = true_arr[valid_rows]
            precomputed_true_mat = true_mat
        else:
            if true_arr.size != n_items * horizon:
                raise ValueError(
                    f"Kích thước y_val_true ({true_arr.size}) != kỳ vọng ({n_items * horizon})"
                )
            precomputed_true_mat = true_arr.reshape(n_items, horizon)

    def _store_wrmsse_feval(preds: np.ndarray, dataset: Any) -> tuple[str, float, bool]:
        # LightGBM 4.x với objective="tweedie" đã truyền sẵn dự báo ở không gian phản hồi (response-space).
        preds_arr = np.asarray(preds, dtype=np.float64).ravel()

        if use_scatter:
            if preds_arr.size != n_expected_rows:
                raise ValueError(
                    f"Kích thước preds ({preds_arr.size}) != số dòng tập validation ({n_expected_rows})"
                )
            y_pred_mat = np.zeros((n_items, horizon), dtype=np.float64)
            y_pred_mat[scatter_item_idx, scatter_day_idx] = preds_arr[valid_rows]

            if precomputed_true_mat is None:
                raw_true = np.asarray(dataset.get_label(), dtype=np.float64).ravel()
                if raw_true.size != n_expected_rows:
                    raise ValueError(
                        f"Kích thước label ({raw_true.size}) != số dòng tập validation ({n_expected_rows})"
                    )
                y_true_mat = np.zeros((n_items, horizon), dtype=np.float64)
                y_true_mat[scatter_item_idx, scatter_day_idx] = raw_true[valid_rows]
            else:
                y_true_mat = precomputed_true_mat
        else:
            if preds_arr.size != n_items * horizon:
                raise ValueError(
                    f"Kích thước preds ({preds_arr.size}) != n_items*horizon kỳ vọng ({n_items * horizon}); "
                    "hãy truyền val_item_codes/val_item_ids, val_days và eval_start_d cho tập validation không đều"
                )
            y_pred_mat = preds_arr.reshape(n_items, horizon)

            if precomputed_true_mat is None:
                raw_true = np.asarray(dataset.get_label(), dtype=np.float64).ravel()
                if raw_true.size != n_items * horizon:
                    raise ValueError(
                        f"Kích thước label ({raw_true.size}) != kỳ vọng ({n_items * horizon})"
                    )
                y_true_mat = raw_true.reshape(n_items, horizon)
            else:
                y_true_mat = precomputed_true_mat

        score = evaluator.evaluate(y_true_mat, y_pred_mat)
        return ("store_wrmsse", float(score), False)

    return _store_wrmsse_feval


def _as_polars_df(df: pl.DataFrame | pd.DataFrame, name: str) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    return pl.from_pandas(df)


def _portable_path(path: Path, repo_root: Path | None = None) -> str:
    from m5_forecasting.config import get_repo_root

    root = get_repo_root() if repo_root is None else Path(repo_root)
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _resolve_git_sha(repo_root: Path | None = None) -> str:
    from m5_forecasting.config import get_repo_root

    root = get_repo_root() if repo_root is None else Path(repo_root)
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def build_prices_weight_window(
    meta_df: pl.DataFrame | pd.DataFrame,
    calendar_df: pl.DataFrame | pd.DataFrame,
    sell_prices_df: pl.DataFrame | pd.DataFrame,
    weight_start_d: int,
    weight_end_d: int,
) -> np.ndarray:
    """Xây dựng ma trận giá bán sell_price kích thước (N_bottom, W) khớp thứ tự dòng của meta_df trên đoạn d_{start}..d_{end}."""
    start_d = int(weight_start_d)
    end_d = int(weight_end_d)
    if end_d < start_d:
        raise ValueError(f"weight_end_d ({end_d}) phải >= weight_start_d ({start_d})")

    meta_pl = _as_polars_df(meta_df, "meta_df")
    cal_pl = _as_polars_df(calendar_df, "calendar_df")
    prices_pl = _as_polars_df(sell_prices_df, "sell_prices_df")

    for req_col in ("store_id", "item_id"):
        if req_col not in meta_pl.columns:
            raise ValueError(f"meta_df thiếu cột bắt buộc {req_col!r}")
    for req_col in ("d", "wm_yr_wk"):
        if req_col not in cal_pl.columns:
            raise ValueError(f"calendar_df thiếu cột bắt buộc {req_col!r}")
    for req_col in ("store_id", "item_id", "wm_yr_wk", "sell_price"):
        if req_col not in prices_pl.columns:
            raise ValueError(f"sell_prices_df thiếu cột bắt buộc {req_col!r}")

    n_items = int(meta_pl.height)
    window_len = end_d - start_d + 1
    if n_items == 0:
        return np.zeros((0, window_len), dtype=np.float64)

    d_dtype = cal_pl.schema["d"]
    if d_dtype == pl.String or d_dtype == pl.Utf8:
        d_int_expr = pl.col("d").str.strip_prefix("d_").cast(pl.Int32).alias("d_int")
    else:
        d_int_expr = pl.col("d").cast(pl.Int32).alias("d_int")

    cal_w = (
        cal_pl.with_columns(
            d_int_expr,
            pl.col("wm_yr_wk").cast(pl.Int32),
        )
        .filter((pl.col("d_int") >= start_d) & (pl.col("d_int") <= end_d))
        .select(["d_int", "wm_yr_wk"])
        .sort("d_int")
    )
    if cal_w.height != window_len:
        raise ValueError(
            f"calendar_df chỉ có {cal_w.height} ngày trong [{start_d}, {end_d}], kỳ vọng {window_len}"
        )

    unique_wks = cal_w["wm_yr_wk"].unique().to_list()
    prices_filtered = (
        prices_pl.with_columns(
            pl.col("store_id").cast(pl.String),
            pl.col("item_id").cast(pl.String),
            pl.col("wm_yr_wk").cast(pl.Int32),
            pl.col("sell_price").cast(pl.Float64),
        )
        .filter(pl.col("wm_yr_wk").is_in(unique_wks))
        .unique(subset=["store_id", "item_id", "wm_yr_wk"], keep="first")
    )

    items_idx = (
        meta_pl.select(
            [
                pl.col("store_id").cast(pl.String),
                pl.col("item_id").cast(pl.String),
            ]
        )
        .with_row_index("_row_idx")
        .select(["_row_idx", "store_id", "item_id"])
    )

    joined = (
        items_idx.join(cal_w, how="cross")
        .join(
            prices_filtered,
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )
        .with_columns(pl.col("sell_price").fill_null(0.0))
        .sort(["_row_idx", "d_int"])
    )
    arr = (
        joined["sell_price"].to_numpy().reshape(n_items, window_len).astype(np.float64, copy=False)
    )
    return np.where(np.isfinite(arr), arr, 0.0)


def validate_prediction_frame(
    pred_df: pl.DataFrame | pd.DataFrame,
    canonical_ids: Sequence[str] | pl.Series | np.ndarray,
    horizon: int = 28,
) -> np.ndarray:
    """Kiểm tra kích thước DataFrame dự báo, đúng thứ tự id, các cột F1..F{horizon} kiểu Float32, >= 0.0 và không có NaN/Inf."""
    if int(horizon) < 1:
        raise ValueError(f"horizon phải >= 1, nhận được {horizon}")

    pred_pl = _as_polars_df(pred_df, "pred_df")
    if isinstance(canonical_ids, pl.Series):
        expected_ids = [str(v) for v in canonical_ids.to_list()]
    elif isinstance(canonical_ids, np.ndarray):
        expected_ids = [str(v) for v in canonical_ids.ravel().tolist()]
    else:
        expected_ids = [str(v) for v in canonical_ids]

    f_cols = [f"F{h}" for h in range(1, int(horizon) + 1)]
    expected_cols = ["id", *f_cols]
    if list(pred_pl.columns) != expected_cols:
        raise ValueError(
            f"Danh sách cột của bảng dự báo không khớp: kỳ vọng {expected_cols}, nhận được {list(pred_pl.columns)}"
        )

    expected_rows = len(expected_ids)
    if pred_pl.height != expected_rows:
        raise ValueError(
            f"Số dòng của bảng dự báo không khớp: kỳ vọng {expected_rows}, nhận được {pred_pl.height}"
        )

    if pred_pl["id"].null_count() > 0:
        raise ValueError("Cột 'id' của bảng dự báo chứa giá trị null")

    actual_ids = [str(v) for v in pred_pl["id"].to_list()]
    if actual_ids != expected_ids:
        mismatch_idx = next(
            (i for i, (a, b) in enumerate(zip(actual_ids, expected_ids, strict=True)) if a != b),
            0,
        )
        raise ValueError(
            f"Thứ tự (order) cột 'id' trong bảng dự báo không khớp tại dòng {mismatch_idx}: "
            f"nhận được {actual_ids[mismatch_idx]!r}, kỳ vọng {expected_ids[mismatch_idx]!r}"
        )

    for col in f_cols:
        col_dtype = pred_pl.schema[col]
        if col_dtype != pl.Float32:
            raise ValueError(f"Cột {col!r} phải có kiểu dữ liệu Float32, nhận được {col_dtype!r}")
        if pred_pl[col].null_count() > 0:
            raise ValueError(f"Cột {col!r} chứa {pred_pl[col].null_count()} giá trị null")

    arr = np.asarray(pred_pl.select(f_cols).to_numpy(), dtype=np.float32)
    if arr.shape != (expected_rows, int(horizon)):
        raise ValueError(
            f"Kích thước ma trận dự báo {arr.shape} != kỳ vọng ({expected_rows}, {int(horizon)})"
        )
    if not np.all(np.isfinite(arr)):
        bad_count = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"Ma trận dự báo chứa {bad_count} giá trị NaN hoặc Inf")
    if np.any(arr < 0.0):
        neg_count = int(np.sum(arr < 0.0))
        min_val = float(np.min(arr))
        raise ValueError(
            f"Ma trận dự báo chứa {neg_count} giá trị âm (negative) (min={min_val:.6g})"
        )
    return arr


def _edge_counts_by_level(
    level_ids: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
) -> dict[str, int]:
    edge_mask = (scales == 0.0) & (weights > 0.0)
    return {
        f"L{int(lvl)}": int(np.sum(edge_mask & (level_ids == int(lvl))))
        for lvl in sorted(int(v) for v in np.unique(level_ids))
    }


def _resolve_splits_for_max_d(
    max_d: int,
    cv_splits: Sequence[SplitSpec] | None,
    locked_test_split: SplitSpec | None,
) -> tuple[list[SplitSpec], SplitSpec | None]:
    from m5_forecasting.splits import get_cv_splits, get_split, make_custom_split

    horizon = 28
    if cv_splits is None and max_d < 2 * horizon:
        raise ValueError(
            f"Tập dữ liệu có max_d={max_d} quá ngắn cho {horizon} ngày huấn luyện + {horizon} ngày đánh giá "
            f"(yêu cầu tối thiểu max_d={2 * horizon})."
        )

    if cv_splits is not None:
        resolved_cv = list(cv_splits)
    elif max_d >= 1913:
        resolved_cv = get_cv_splits()
    elif max_d >= 3 * horizon:
        # Phương án dự phòng cho dữ liệu tổng hợp nhằm giữ nguyên vẹn phần đuôi locked_test
        lt_train_end = max_d - horizon
        resolved_cv = [
            make_custom_split(
                "fold_1",
                train_end_d=max(horizon, lt_train_end - 2 * horizon),
                horizon=horizon,
            ),
            make_custom_split(
                "fold_2",
                train_end_d=max(horizon, lt_train_end - horizon),
                horizon=horizon,
            ),
            make_custom_split(
                "fold_3_yoy",
                train_end_d=max(horizon, lt_train_end - 3 * horizon),
                horizon=horizon,
            ),
        ]
    else:
        # Tập dữ liệu tổng hợp tối thiểu 2 cửa sổ (56 <= max_d < 84): không đủ chỗ cho phần đuôi locked_test riêng
        cv_train_end = max_d - horizon
        resolved_cv = [
            make_custom_split("fold_1", train_end_d=cv_train_end, horizon=horizon),
            make_custom_split("fold_2", train_end_d=cv_train_end, horizon=horizon),
            make_custom_split("fold_3_yoy", train_end_d=cv_train_end, horizon=horizon),
        ]

    if locked_test_split is not None:
        resolved_lt: SplitSpec | None = locked_test_split
    elif max_d >= 1913:
        resolved_lt = get_split("locked_test")
    elif max_d >= 3 * horizon:
        resolved_lt = make_custom_split(
            "locked_test",
            train_end_d=max_d - horizon,
            horizon=horizon,
            is_locked_test=True,
            label="Synthetic-Locked-Test",
        )
    else:
        resolved_lt = None

    return resolved_cv, resolved_lt


def _load_bounded_raw_frames(
    sales_df: pl.DataFrame | None,
    calendar_df: pl.DataFrame | None,
    sell_prices_df: pl.DataFrame | None,
    data_raw_dir: Path | None,
    cv_splits: Sequence[SplitSpec] | None,
    locked_test_split: SplitSpec | None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[SplitSpec], SplitSpec | None]:
    from m5_forecasting.config import get_repo_root, load_configs, resolve_work_paths
    from m5_forecasting.day1_probe import (
        CALENDAR_FILENAME,
        SALES_FILENAME,
        SELL_PRICES_FILENAME,
    )

    repo_root = get_repo_root()
    project_cfg = load_configs(repo_root=repo_root)["project"]
    wp = resolve_work_paths(project_cfg=project_cfg, repo_root=repo_root)
    raw_dir = Path(data_raw_dir) if data_raw_dir is not None else wp.data_raw_dir

    cal_pl = calendar_df if calendar_df is not None else pl.read_csv(raw_dir / CALENDAR_FILENAME)
    prices_pl = (
        sell_prices_df
        if sell_prices_df is not None
        else pl.read_csv(raw_dir / SELL_PRICES_FILENAME)
    )

    if sales_df is not None:
        d_nums = [int(c[2:]) for c in sales_df.columns if c.startswith("d_") and c[2:].isdigit()]
        if not d_nums:
            raise ValueError("sales_df không chứa cột theo ngày 'd_*' nào")
        max_d = max(d_nums)
        resolved_cv, resolved_lt = _resolve_splits_for_max_d(
            max_d=max_d,
            cv_splits=cv_splits,
            locked_test_split=locked_test_split,
        )
        max_allowed_d = max(int(sp.eval_end_d) for sp in resolved_cv)
        if resolved_lt is not None:
            max_allowed_d = max(max_allowed_d, int(resolved_lt.train_end_d))
            if resolved_lt.is_locked_test and max_allowed_d >= resolved_lt.eval_start_d:
                raise ValueError(
                    f"Phân chia CV bị rò rỉ sang cửa sổ locked_test bắt đầu từ d_{resolved_lt.eval_start_d}"
                )
        bounded_cols = [
            *list(_REQUIRED_META_COLS),
            *[f"d_{d}" for d in range(1, max_allowed_d + 1)],
        ]
        sales_pl = sales_df.select(bounded_cols)
        return sales_pl, cal_pl, prices_pl, resolved_cv, resolved_lt

    sales_path = raw_dir / SALES_FILENAME
    header_cols = pl.read_csv(sales_path, n_rows=0).columns
    d_nums = [int(c[2:]) for c in header_cols if c.startswith("d_") and c[2:].isdigit()]
    if not d_nums:
        raise ValueError(f"Không tìm thấy cột theo ngày 'd_*' trong {sales_path}")
    max_d = max(d_nums)
    resolved_cv, resolved_lt = _resolve_splits_for_max_d(
        max_d=max_d,
        cv_splits=cv_splits,
        locked_test_split=locked_test_split,
    )
    max_allowed_d = max(int(sp.eval_end_d) for sp in resolved_cv)
    if resolved_lt is not None:
        max_allowed_d = max(max_allowed_d, int(resolved_lt.train_end_d))
        if resolved_lt.is_locked_test and max_allowed_d >= resolved_lt.eval_start_d:
            raise ValueError(
                f"Phân chia CV bị rò rỉ sang cửa sổ locked_test bắt đầu từ d_{resolved_lt.eval_start_d}"
            )

    # Quét chống rò rỉ nghiêm ngặt: tuyệt đối không đọc cột d_1914..1941 từ đĩa
    bounded_cols = [
        *list(_REQUIRED_META_COLS),
        *[f"d_{d}" for d in range(1, max_allowed_d + 1)],
    ]
    sales_pl = pl.scan_csv(sales_path).select(bounded_cols).collect()
    return sales_pl, cal_pl, prices_pl, resolved_cv, resolved_lt


def audit_unv06_snaive_and_edges(
    sales_df: pl.DataFrame | None = None,
    calendar_df: pl.DataFrame | None = None,
    sell_prices_df: pl.DataFrame | None = None,
    *,
    data_raw_dir: Path | None = None,
    cv_splits: Sequence[SplitSpec] | None = None,
    locked_test_split: SplitSpec | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """UNV-06: Chấm điểm WRMSSE 12 cấp của sNaive trên 3 fold CV và kiểm toán n_edge (bao gồm phần chỉ-huấn-luyện của locked_test)."""
    from m5_forecasting.baselines import predict_snaive

    t0 = time.perf_counter()
    sales_pl, cal_pl, prices_pl, resolved_cv, resolved_lt = _load_bounded_raw_frames(
        sales_df=sales_df,
        calendar_df=calendar_df,
        sell_prices_df=sell_prices_df,
        data_raw_dir=data_raw_dir,
        cv_splits=cv_splits,
        locked_test_split=locked_test_split,
    )

    meta_df = sales_pl.select(list(_REQUIRED_META_COLS))
    s_csr, level_ids, series_ids = build_hierarchy_matrix(meta_df)

    fold_reports: dict[str, dict[str, Any]] = {}
    n_edge_summary: dict[str, int] = {}

    for sp in resolved_cv:
        if sp.is_locked_test:
            raise ValueError(f"Phân chia CV {sp.name!r} không được có is_locked_test=True")
        horizon = sp.eval_end_d - sp.eval_start_d + 1
        train_cols = [f"d_{d}" for d in range(sp.train_start_d, sp.train_end_d + 1)]
        eval_cols = [f"d_{d}" for d in range(sp.eval_start_d, sp.eval_end_d + 1)]

        y_train = sales_pl.select(train_cols).to_numpy().astype(np.float64)
        y_true = sales_pl.select(eval_cols).to_numpy().astype(np.float64)
        prices_w = build_prices_weight_window(
            meta_df=meta_df,
            calendar_df=cal_pl,
            sell_prices_df=prices_pl,
            weight_start_d=sp.weight_start_d,
            weight_end_d=sp.weight_end_d,
        )
        scales, weights, n_edge = compute_scales_and_weights(
            S=s_csr,
            level_ids=level_ids,
            y_train=y_train,
            prices_weight_window=prices_w,
        )
        edge_by_lvl = _edge_counts_by_level(level_ids, scales, weights)
        evaluator = WRMSSEEvaluator(
            S=s_csr,
            level_ids=level_ids,
            scales=scales,
            weights=weights,
            n_edge=n_edge,
            series_ids=series_ids,
        )
        y_pred = predict_snaive(y_train, horizon=horizon).astype(np.float64)
        detailed = evaluator.evaluate_detailed(y_true, y_pred)

        fold_reports[sp.name] = {
            "label": sp.label,
            "train_window_d": [int(sp.train_start_d), int(sp.train_end_d)],
            "weight_window_d": [int(sp.weight_start_d), int(sp.weight_end_d)],
            "eval_window_d": [int(sp.eval_start_d), int(sp.eval_end_d)],
            "wrmsse": float(detailed["wrmsse"]),
            "level_wrmsse": {
                f"L{int(k)}": float(v) for k, v in sorted(detailed["level_wrmsse"].items())
            },
            "rmse": float(detailed["rmse"]),
            "wape": float(detailed["wape"]),
            "bias_pct": float(detailed["bias_pct"]),
            "n_edge": int(n_edge),
            "edge_by_level": edge_by_lvl,
        }
        n_edge_summary[sp.name] = int(n_edge)

    locked_test_audit: dict[str, Any] | None = None
    if resolved_lt is not None:
        # Kiểm toán hệ số chuẩn hóa và trọng số chỉ trên phần huấn luyện: CHỈ dùng d_1..train_end_d (d_1..1913) và trọng số d_1886..1913
        lt_train_cols = [
            f"d_{d}" for d in range(resolved_lt.train_start_d, resolved_lt.train_end_d + 1)
        ]
        if any(int(col[2:]) >= resolved_lt.eval_start_d for col in lt_train_cols):
            raise AssertionError("Đã chọn nhầm các cột đánh giá bị cấm của locked_test")
        y_train_lt = sales_pl.select(lt_train_cols).to_numpy().astype(np.float64)
        prices_w_lt = build_prices_weight_window(
            meta_df=meta_df,
            calendar_df=cal_pl,
            sell_prices_df=prices_pl,
            weight_start_d=resolved_lt.weight_start_d,
            weight_end_d=resolved_lt.weight_end_d,
        )
        scales_lt, weights_lt, n_edge_lt = compute_scales_and_weights(
            S=s_csr,
            level_ids=level_ids,
            y_train=y_train_lt,
            prices_weight_window=prices_w_lt,
        )
        locked_test_audit = {
            "label": resolved_lt.label,
            "train_window_d": [int(resolved_lt.train_start_d), int(resolved_lt.train_end_d)],
            "weight_window_d": [int(resolved_lt.weight_start_d), int(resolved_lt.weight_end_d)],
            "locked_eval_window_d": [int(resolved_lt.eval_start_d), int(resolved_lt.eval_end_d)],
            "locked_eval_touched": False,
            "n_edge": int(n_edge_lt),
            "edge_by_level": _edge_counts_by_level(level_ids, scales_lt, weights_lt),
        }
        n_edge_summary[resolved_lt.name] = int(n_edge_lt)

    cv_scores = [rep["wrmsse"] for rep in fold_reports.values()]
    f2_easter_delta = (
        float(fold_reports["fold_2"]["wrmsse"] - fold_reports["fold_1"]["wrmsse"])
        if ("fold_1" in fold_reports and "fold_2" in fold_reports)
        else None
    )

    audit_result: dict[str, Any] = {
        "check": "UNV-06",
        "n_bottom_series": int(s_csr.shape[1]),
        "n_total_hierarchy_series": int(s_csr.shape[0]),
        "snaive_cv_mean_wrmsse": float(np.mean(cv_scores)) if cv_scores else 0.0,
        "snaive_cv_std_wrmsse": float(np.std(cv_scores, ddof=0)) if cv_scores else 0.0,
        "fold_2_minus_fold_1_easter_spike": f2_easter_delta,
        "n_edge_summary": n_edge_summary,
        "folds": fold_reports,
        "locked_test": locked_test_audit,
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(audit_result, indent=2), encoding="utf-8")

    return audit_result


def append_experiments_ledger(
    ledger_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Cập nhật hoặc chèn (upsert) các dòng thí nghiệm theo khóa (exp_id, fold, scope) vào experiments.csv và giữ nguyên tiêu đề cột chuẩn."""
    out_path = Path(ledger_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    if out_path.is_file():
        with out_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if (
                reader.fieldnames is not None
                and tuple(reader.fieldnames) != EXPERIMENTS_LEDGER_COLUMNS
            ):
                raise ValueError(
                    f"Tiêu đề hiện có của {out_path} là {reader.fieldnames} != tiêu đề chuẩn {list(EXPERIMENTS_LEDGER_COLUMNS)}"
                )
            for row in reader:
                existing_rows.append(
                    {col: str(row.get(col, "")) for col in EXPERIMENTS_LEDGER_COLUMNS}
                )

    index_by_key: dict[tuple[str, str, str], int] = {
        (r["exp_id"], r["fold"], r["scope"]): idx for idx, r in enumerate(existing_rows)
    }
    for raw_row in rows:
        formatted = {col: str(raw_row.get(col, "")) for col in EXPERIMENTS_LEDGER_COLUMNS}
        key = (formatted["exp_id"], formatted["fold"], formatted["scope"])
        if key in index_by_key:
            existing_rows[index_by_key[key]] = formatted
        else:
            index_by_key[key] = len(existing_rows)
            existing_rows.append(formatted)

    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPERIMENTS_LEDGER_COLUMNS))
        writer.writeheader()
        writer.writerows(existing_rows)

    return out_path


def evaluate_baseline_cv_suite(
    *,
    data_raw_dir: Path | None = None,
    predictions_dir: Path | None = None,
    output_path: Path | None = None,
    experiments_csv_path: Path | None = None,
    sales_df: pl.DataFrame | None = None,
    calendar_df: pl.DataFrame | None = None,
    sell_prices_df: pl.DataFrame | None = None,
    prediction_frames: Mapping[str, Mapping[str, pl.DataFrame]] | None = None,
    model_ids: Sequence[str] = ("m0a_snaive", "m0b_ma28", "m1a_croston_sba", "m1b_ridge"),
    cv_splits: Sequence[SplitSpec] | None = None,
    locked_test_split: SplitSpec | None = None,
    compute_missing_stat_baselines: bool = True,
    require_saved_predictions: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Chấm điểm các mô hình baseline M0/M1 trên 3 fold CV theo WRMSSE 12 cấp kèm kiểm toán n_edge UNV-06."""
    from m5_forecasting.baselines import predict_from_horizontal_df
    from m5_forecasting.config import (
        get_memory_stats,
        get_repo_root,
        load_configs,
        resolve_work_paths,
    )

    t_start = time.perf_counter()
    repo_root = get_repo_root()
    project_cfg = load_configs(repo_root=repo_root)["project"]
    wp = resolve_work_paths(project_cfg=project_cfg, repo_root=repo_root)

    preds_dir = (
        Path(predictions_dir) if predictions_dir is not None else (wp.outputs_dir / "predictions")
    )

    sales_pl, cal_pl, prices_pl, resolved_cv, resolved_lt = _load_bounded_raw_frames(
        sales_df=sales_df,
        calendar_df=calendar_df,
        sell_prices_df=sell_prices_df,
        data_raw_dir=data_raw_dir,
        cv_splits=cv_splits,
        locked_test_split=locked_test_split,
    )

    meta_df = sales_pl.select(list(_REQUIRED_META_COLS))
    canonical_ids = [str(v) for v in meta_df["id"].to_list()]
    n_stores = int(meta_df["store_id"].n_unique())
    scope_label = "all_10_stores" if n_stores == 10 else f"{n_stores}_stores"

    s_csr, level_ids, series_ids = build_hierarchy_matrix(meta_df)

    # Tính sẵn bộ đánh giá theo fold và ma trận giá trị thực một lần cho tất cả các mô hình
    fold_evaluators: dict[str, WRMSSEEvaluator] = {}
    fold_y_true: dict[str, np.ndarray] = {}
    fold_edge_by_level: dict[str, dict[str, int]] = {}
    n_edge_summary: dict[str, int] = {}

    for sp in resolved_cv:
        if sp.is_locked_test:
            raise ValueError(f"Phân chia CV {sp.name!r} không được có is_locked_test=True")
        train_cols = [f"d_{d}" for d in range(sp.train_start_d, sp.train_end_d + 1)]
        eval_cols = [f"d_{d}" for d in range(sp.eval_start_d, sp.eval_end_d + 1)]
        y_train = sales_pl.select(train_cols).to_numpy().astype(np.float64)
        y_true = sales_pl.select(eval_cols).to_numpy().astype(np.float64)
        prices_w = build_prices_weight_window(
            meta_df=meta_df,
            calendar_df=cal_pl,
            sell_prices_df=prices_pl,
            weight_start_d=sp.weight_start_d,
            weight_end_d=sp.weight_end_d,
        )
        scales, weights, n_edge = compute_scales_and_weights(
            S=s_csr,
            level_ids=level_ids,
            y_train=y_train,
            prices_weight_window=prices_w,
        )
        fold_evaluators[sp.name] = WRMSSEEvaluator(
            S=s_csr,
            level_ids=level_ids,
            scales=scales,
            weights=weights,
            n_edge=n_edge,
            series_ids=series_ids,
        )
        fold_y_true[sp.name] = y_true
        fold_edge_by_level[sp.name] = _edge_counts_by_level(level_ids, scales, weights)
        n_edge_summary[sp.name] = int(n_edge)

    locked_test_audit: dict[str, Any] | None = None
    if resolved_lt is not None:
        lt_train_cols = [
            f"d_{d}" for d in range(resolved_lt.train_start_d, resolved_lt.train_end_d + 1)
        ]
        if any(int(c[2:]) >= resolved_lt.eval_start_d for c in lt_train_cols):
            raise AssertionError("Đã chọn nhầm các cột đánh giá bị cấm của locked_test")
        y_train_lt = sales_pl.select(lt_train_cols).to_numpy().astype(np.float64)
        prices_w_lt = build_prices_weight_window(
            meta_df=meta_df,
            calendar_df=cal_pl,
            sell_prices_df=prices_pl,
            weight_start_d=resolved_lt.weight_start_d,
            weight_end_d=resolved_lt.weight_end_d,
        )
        scales_lt, weights_lt, n_edge_lt = compute_scales_and_weights(
            S=s_csr,
            level_ids=level_ids,
            y_train=y_train_lt,
            prices_weight_window=prices_w_lt,
        )
        locked_test_audit = {
            "label": resolved_lt.label,
            "train_window_d": [int(resolved_lt.train_start_d), int(resolved_lt.train_end_d)],
            "weight_window_d": [int(resolved_lt.weight_start_d), int(resolved_lt.weight_end_d)],
            "locked_eval_window_d": [int(resolved_lt.eval_start_d), int(resolved_lt.eval_end_d)],
            "locked_eval_touched": False,
            "n_edge": int(n_edge_lt),
            "edge_by_level": _edge_counts_by_level(level_ids, scales_lt, weights_lt),
        }
        n_edge_summary[resolved_lt.name] = int(n_edge_lt)

    models_summary: dict[str, dict[str, Any]] = {}
    ledger_rows: list[dict[str, Any]] = []
    git_sha = _resolve_git_sha(repo_root)
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for exp_id in model_ids:
        spec = DEFAULT_BASELINE_SPECS.get(
            exp_id,
            {"baseline_key": exp_id, "model_family": exp_id, "label": exp_id},
        )
        model_t0 = time.perf_counter()
        per_fold_results: dict[str, dict[str, Any]] = {}

        for sp in resolved_cv:
            fold_t0 = time.perf_counter()
            horizon = sp.eval_end_d - sp.eval_start_d + 1
            pred_source = ""
            pred_frame: pl.DataFrame | None = None

            if prediction_frames is not None and exp_id in prediction_frames:
                pred_frame = prediction_frames[exp_id].get(sp.name)
                if pred_frame is not None:
                    pred_source = f"in_memory:{exp_id}_{sp.name}"

            if pred_frame is None:
                candidate_pq = preds_dir / f"{exp_id}_{sp.name}.parquet"
                if candidate_pq.is_file():
                    pred_frame = pl.read_parquet(candidate_pq)
                    pred_source = _portable_path(candidate_pq, repo_root=repo_root)
                elif (
                    not require_saved_predictions
                    and compute_missing_stat_baselines
                    and spec["baseline_key"]
                ):
                    pred_frame = predict_from_horizontal_df(
                        sales_pl, split=sp, model_name=spec["baseline_key"]
                    )
                    pred_source = f"computed_in_memory:{spec['baseline_key']}"
                else:
                    raise FileNotFoundError(
                        f"Thiếu tệp dự báo đã ghép bắt buộc cho {exp_id!r} trên {sp.name!r}: {candidate_pq}"
                    )

            pred_arr_f32 = validate_prediction_frame(pred_frame, canonical_ids, horizon=horizon)
            evaluator = fold_evaluators[sp.name]
            detailed = evaluator.evaluate_detailed(
                fold_y_true[sp.name], pred_arr_f32.astype(np.float64)
            )
            fold_elapsed = round(time.perf_counter() - fold_t0, 4)
            peak_rss = float(get_memory_stats().get("peak_rss_gb") or 0.0)

            level_map = {
                f"L{int(k)}": float(v) for k, v in sorted(detailed["level_wrmsse"].items())
            }
            per_fold_results[sp.name] = {
                "prediction_source": pred_source,
                "wrmsse": float(detailed["wrmsse"]),
                "level_wrmsse": level_map,
                "rmse": float(detailed["rmse"]),
                "wape": float(detailed["wape"]),
                "bias_pct": float(detailed["bias_pct"]),
                "n_edge": int(detailed["n_edge"]),
                "runtime_sec": fold_elapsed,
            }

            ledger_rows.append(
                {
                    "run_id": f"{exp_id}_{sp.name}_s{int(seed)}",
                    "timestamp_utc": ts_utc,
                    "exp_id": exp_id,
                    "model_family": spec["model_family"],
                    "scope": scope_label,
                    "fold": sp.name,
                    "git_sha": git_sha,
                    "seed": int(seed),
                    "wrmsse_12lv": f"{float(detailed['wrmsse']):.6f}",
                    "rmse": f"{float(detailed['rmse']):.6f}",
                    "wape": f"{float(detailed['wape']):.6f}",
                    "bias_pct": f"{float(detailed['bias_pct']):.6f}",
                    "peak_rss_gb": f"{peak_rss:.4f}",
                    "runtime_sec": f"{fold_elapsed:.4f}",
                    "config_path": "configs/project.yaml",
                    "notes": f"Gate1 12-level WRMSSE ({spec['label']}, n_edge={int(detailed['n_edge'])})",
                }
            )

        wrmsse_vals = [r["wrmsse"] for r in per_fold_results.values()]
        rmse_vals = [r["rmse"] for r in per_fold_results.values()]
        wape_vals = [r["wape"] for r in per_fold_results.values()]
        bias_vals = [r["bias_pct"] for r in per_fold_results.values()]

        all_level_keys = [f"L{lvl}" for lvl in sorted(int(v) for v in np.unique(level_ids))]
        cv_mean_levels = {
            lk: float(np.mean([r["level_wrmsse"][lk] for r in per_fold_results.values()]))
            for lk in all_level_keys
        }
        model_elapsed = round(time.perf_counter() - model_t0, 4)
        peak_rss = float(get_memory_stats().get("peak_rss_gb") or 0.0)

        cv_mean_wrmsse = float(np.mean(wrmsse_vals))
        cv_std_wrmsse = float(np.std(wrmsse_vals, ddof=0))
        cv_mean_rmse = float(np.mean(rmse_vals))
        cv_mean_wape = float(np.mean(wape_vals))
        cv_mean_bias = float(np.mean(bias_vals))

        models_summary[exp_id] = {
            "label": spec["label"],
            "model_family": spec["model_family"],
            "cv_mean_wrmsse": cv_mean_wrmsse,
            "cv_std_wrmsse": cv_std_wrmsse,
            "cv_mean_rmse": cv_mean_rmse,
            "cv_mean_wape": cv_mean_wape,
            "cv_mean_bias_pct": cv_mean_bias,
            "cv_mean_level_wrmsse": cv_mean_levels,
            "folds": per_fold_results,
        }

        ledger_rows.append(
            {
                "run_id": f"{exp_id}_cv_mean_3f_s{int(seed)}",
                "timestamp_utc": ts_utc,
                "exp_id": exp_id,
                "model_family": spec["model_family"],
                "scope": scope_label,
                "fold": "cv_mean_3f",
                "git_sha": git_sha,
                "seed": int(seed),
                "wrmsse_12lv": f"{cv_mean_wrmsse:.6f}",
                "rmse": f"{cv_mean_rmse:.6f}",
                "wape": f"{cv_mean_wape:.6f}",
                "bias_pct": f"{cv_mean_bias:.6f}",
                "peak_rss_gb": f"{peak_rss:.4f}",
                "runtime_sec": f"{model_elapsed:.4f}",
                "config_path": "configs/project.yaml",
                "notes": f"3-fold CV mean +- {cv_std_wrmsse:.6f} ({spec['label']})",
            }
        )

    snaive_entry = models_summary.get("m0a_snaive")
    f2_easter_spike = None
    if snaive_entry and "fold_1" in snaive_entry["folds"] and "fold_2" in snaive_entry["folds"]:
        f2_easter_spike = float(
            snaive_entry["folds"]["fold_2"]["wrmsse"] - snaive_entry["folds"]["fold_1"]["wrmsse"]
        )

    ranking = sorted(
        (
            {
                "exp_id": eid,
                "cv_mean_wrmsse": info["cv_mean_wrmsse"],
                "cv_std_wrmsse": info["cv_std_wrmsse"],
            }
            for eid, info in models_summary.items()
        ),
        key=lambda item: item["cv_mean_wrmsse"],
    )

    summary_payload: dict[str, Any] = {
        "timestamp_utc": ts_utc,
        "git_sha": git_sha,
        "seed": int(seed),
        "scope": scope_label,
        "n_bottom_series": int(s_csr.shape[1]),
        "n_total_hierarchy_series": int(s_csr.shape[0]),
        "cv_folds": [sp.name for sp in resolved_cv],
        "ranking_by_cv_mean_wrmsse": ranking,
        "models": models_summary,
        "unv_06_audit": {
            "check": "UNV-06",
            "n_edge_summary": n_edge_summary,
            "edge_by_level": fold_edge_by_level,
            "fold_2_minus_fold_1_snaive_easter_spike": f2_easter_spike,
            "locked_test": locked_test_audit,
        },
        "peak_rss_gb": float(get_memory_stats().get("peak_rss_gb") or 0.0),
        "runtime_sec": round(time.perf_counter() - t_start, 4),
    }

    if output_path is not None:
        out_json = Path(output_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    if experiments_csv_path is not None:
        append_experiments_ledger(Path(experiments_csv_path), ledger_rows)

    return summary_payload


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.metrics",
        description="CLI đánh giá CV baseline theo WRMSSE 12 cấp cho M5 và kiểm toán UNV-06.",
    )
    parser.add_argument(
        "--audit-snaive-cv",
        action="store_true",
        help="Chạy kiểm toán UNV-06 cho sNaive trên 3 fold CV và n_edge (bao gồm phần chỉ-huấn-luyện của locked_test).",
    )
    parser.add_argument(
        "--eval-baselines",
        action="store_true",
        help="Đánh giá M0a, M0b, M1a, M1b trên cả 3 fold CV và xuất tệp JSON tổng hợp + experiments.csv.",
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--experiments-csv", type=Path, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["m0a_snaive", "m0b_ma28", "m1a_croston_sba", "m1b_ridge"],
    )
    parser.add_argument("--require-saved-predictions", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from m5_forecasting.config import get_repo_root, load_configs, resolve_work_paths

    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = get_repo_root()
    wp = resolve_work_paths(
        project_cfg=load_configs(repo_root=repo_root)["project"],
        repo_root=repo_root,
    )

    if args.audit_snaive_cv:
        report = audit_unv06_snaive_and_edges(
            data_raw_dir=args.data_raw_dir,
            output_path=args.output_path,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.eval_baselines:
        out_json = (
            args.output_path
            if args.output_path is not None
            else (wp.outputs_dir / "metrics" / "summary_cv_baselines.json")
        )
        exp_csv = (
            args.experiments_csv
            if args.experiments_csv is not None
            else (wp.outputs_dir / "metrics" / "experiments.csv")
        )
        summary = evaluate_baseline_cv_suite(
            data_raw_dir=args.data_raw_dir,
            predictions_dir=args.predictions_dir,
            output_path=out_json,
            experiments_csv_path=exp_csv,
            model_ids=args.models,
            require_saved_predictions=args.require_saved_predictions,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "ranking_by_cv_mean_wrmsse": summary["ranking_by_cv_mean_wrmsse"],
                    "n_edge_summary": summary["unv_06_audit"]["n_edge_summary"],
                    "runtime_sec": summary["runtime_sec"],
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

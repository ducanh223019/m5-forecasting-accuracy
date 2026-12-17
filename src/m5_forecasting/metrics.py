"""Hierarchical M5 WRMSSE metrics, asset persistence, and LightGBM 4.x feval."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    import pandas as pd

_REQUIRED_META_COLS = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")


def _extract_meta_columns(
    meta_df: pl.DataFrame | pd.DataFrame,
    columns: Sequence[str],
) -> dict[str, list[Any]]:
    if isinstance(meta_df, pl.DataFrame):
        missing = [col for col in columns if col not in meta_df.columns]
        if missing:
            raise ValueError(f"meta_df missing required columns: {missing}")
        return {col: meta_df[col].to_list() for col in columns}

    missing = [col for col in columns if col not in meta_df.columns]
    if missing:
        raise ValueError(f"meta_df missing required columns: {missing}")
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
    """Build the 12-level M5 CSR aggregation matrix S from bottom-level metadata."""
    cols = _extract_meta_columns(meta_df, _REQUIRED_META_COLS)
    n_bottom = len(cols["id"])
    if n_bottom == 0:
        raise ValueError("meta_df must contain at least one row")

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

    # L1: Total
    row_parts.append(np.zeros(n_bottom, dtype=np.int64))
    col_parts.append(np.arange(n_bottom, dtype=np.int64))
    level_parts.append(np.array([1], dtype=np.int8))
    series_ids.append("L1:all")
    row_offset += 1

    # L2..L11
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

    # L12: Bottom-level identity preserving exact row order of meta_df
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
    """Build the 4-level store CSR aggregation matrix (L3, L8, L9, L12)."""
    cols = _extract_meta_columns(meta_df, _REQUIRED_META_COLS)
    n_bottom = len(cols["id"])
    if n_bottom == 0:
        raise ValueError("store_meta_df must contain at least one row")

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
    """Compute WRMSSE scales (post-aggregation leading-zero trim) and dollar weights."""
    y_arr = np.asarray(y_train, dtype=np.float64)
    prices_arr = np.asarray(prices_weight_window, dtype=np.float64)
    level_arr = np.asarray(level_ids, dtype=np.int8)

    if y_arr.ndim != 2:
        raise ValueError(f"y_train must be 2D (N_bottom, T_train), got shape {y_arr.shape}")
    if prices_arr.ndim != 2 or prices_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            "prices_weight_window must be 2D matching N_bottom of y_train: "
            f"got {prices_arr.shape} vs y_train {y_arr.shape}"
        )
    if S.shape != (level_arr.size, y_arr.shape[0]):
        raise ValueError(
            f"Shape mismatch: S={S.shape}, level_ids={level_arr.shape}, y_train={y_arr.shape}"
        )

    n_total, t_train = S.shape[0], y_arr.shape[1]
    prices_clean = np.where(np.isfinite(prices_arr), prices_arr, 0.0)

    # Aggregate before leading-zero trim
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

    # Dollar-sales weights over trailing weight window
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

    # IEEE-754 0 * inf = NaN guard & per-level weight re-normalization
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
    """Compute bottom-level RMSE, WAPE, and Bias%."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}")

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
    """Persist precomputed WRMSSE hierarchy matrix, scales, and weights to .npz."""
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
    """Load persisted WRMSSE assets from .npz without pickle."""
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
    """Evaluator for 12-level (or custom hierarchy) M5 WRMSSE."""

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
            raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}")
        if y_t.ndim != 2 or y_t.shape[0] != self.S.shape[1]:
            raise ValueError(
                f"Expected 2D array with {self.S.shape[1]} bottom series, got {y_t.shape}"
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
    """Build a 4-level (L3+L8+L9+L12) store WRMSSE feval compatible with LightGBM 4.x."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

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

    # Build canonical key -> store row index mapping matching validation key type
    if val_item_codes is not None:
        if store_item_codes is not None:
            store_keys: list[Any] = [int(v) for v in np.asarray(store_item_codes).tolist()]
            if len(store_keys) != n_items:
                raise ValueError(
                    f"store_item_codes length ({len(store_keys)}) != n_items ({n_items})"
                )
        elif _has_column(store_meta_df, "item_id_code"):
            meta_codes = _extract_meta_columns(store_meta_df, ("item_id_code",))["item_id_code"]
            store_keys = [int(v) for v in meta_codes]
        else:
            raise ValueError(
                "store_item_codes or store_meta_df['item_id_code'] required with val_item_codes"
            )
    else:
        meta_items = _extract_meta_columns(store_meta_df, ("item_id",))["item_id"]
        store_keys = [str(v) for v in meta_items]

    key_to_idx = {key: idx for idx, key in enumerate(store_keys)}

    use_scatter = val_days is not None or eval_start_d is not None
    if use_scatter:
        if val_days is None or eval_start_d is None:
            raise ValueError("Both val_days and eval_start_d must be provided together")
        val_days_arr = np.asarray(val_days, dtype=np.int64).ravel()

        if val_item_codes is not None:
            val_keys: list[Any] = [int(v) for v in np.asarray(val_item_codes).tolist()]
        elif val_item_ids is not None:
            val_keys = [str(v) for v in np.asarray(val_item_ids).tolist()]
        else:
            raise ValueError(
                "val_item_codes or val_item_ids must be provided when val_days is specified"
            )

        if len(val_keys) != val_days_arr.size:
            raise ValueError(
                f"Validation key length ({len(val_keys)}) != val_days length ({val_days_arr.size})"
            )

        try:
            mapped_items = np.array([key_to_idx[k] for k in val_keys], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown validation item key {exc.args[0]!r}") from exc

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
                    f"y_val_true shape {true_arr.shape} != expected ({n_items}, {horizon})"
                )
            precomputed_true_mat = true_arr
        elif true_arr.ndim == 1 and use_scatter:
            if true_arr.size != n_expected_rows:
                raise ValueError(
                    f"1D y_val_true size ({true_arr.size}) != val_days size ({n_expected_rows})"
                )
            true_mat = np.zeros((n_items, horizon), dtype=np.float64)
            true_mat[scatter_item_idx, scatter_day_idx] = true_arr[valid_rows]
            precomputed_true_mat = true_mat
        else:
            if true_arr.size != n_items * horizon:
                raise ValueError(
                    f"y_val_true size ({true_arr.size}) != expected ({n_items * horizon})"
                )
            precomputed_true_mat = true_arr.reshape(n_items, horizon)

    def _store_wrmsse_feval(preds: np.ndarray, dataset: Any) -> tuple[str, float, bool]:
        # LightGBM 4.x with objective="tweedie" already passes response-space predictions.
        preds_arr = np.asarray(preds, dtype=np.float64).ravel()

        if use_scatter:
            if preds_arr.size != n_expected_rows:
                raise ValueError(
                    f"preds size ({preds_arr.size}) != validation row count ({n_expected_rows})"
                )
            y_pred_mat = np.zeros((n_items, horizon), dtype=np.float64)
            y_pred_mat[scatter_item_idx, scatter_day_idx] = preds_arr[valid_rows]

            if precomputed_true_mat is None:
                raw_true = np.asarray(dataset.get_label(), dtype=np.float64).ravel()
                if raw_true.size != n_expected_rows:
                    raise ValueError(
                        f"label size ({raw_true.size}) != validation row count ({n_expected_rows})"
                    )
                y_true_mat = np.zeros((n_items, horizon), dtype=np.float64)
                y_true_mat[scatter_item_idx, scatter_day_idx] = raw_true[valid_rows]
            else:
                y_true_mat = precomputed_true_mat
        else:
            if preds_arr.size != n_items * horizon:
                raise ValueError(
                    f"preds size ({preds_arr.size}) != expected n_items*horizon ({n_items * horizon}); "
                    "pass val_item_codes/val_item_ids, val_days, and eval_start_d for ragged validation"
                )
            y_pred_mat = preds_arr.reshape(n_items, horizon)

            if precomputed_true_mat is None:
                raw_true = np.asarray(dataset.get_label(), dtype=np.float64).ravel()
                if raw_true.size != n_items * horizon:
                    raise ValueError(
                        f"label size ({raw_true.size}) != expected ({n_items * horizon})"
                    )
                y_true_mat = raw_true.reshape(n_items, horizon)
            else:
                y_true_mat = precomputed_true_mat

        score = evaluator.evaluate(y_true_mat, y_pred_mat)
        return ("store_wrmsse", float(score), False)

    return _store_wrmsse_feval

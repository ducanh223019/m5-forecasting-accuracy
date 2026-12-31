"""Mô hình nền (GĐ 3), vòng lặp thực nghiệm 1-biến (GĐ 4) và điều phối huấn luyện.

Đóng vai trò nút `train` trong DAG `data -> train -> evaluate` (GĐ 3–4, `T04` & `T05`).
Do TV2 (Modeling, Experimentation & Tuning Lead) phụ trách chính theo phân công nhóm.
Bao gồm:
- Giai đoạn 3 (`T04` — `run_training()`): Baseline 2 tầng (`E00` SeasonalNaive, `E01` LightGBM
  Tweedie), WRMSSE 12 cấp 2D vector hóa, 3 Sanity Checks & nhật ký `reports/experiments.csv`.
- Giai đoạn 4 (`T05` — `run_stage4_suite()`): Chuỗi thực nghiệm khoa học 1-biến `E02..E13`
  (lọc số 0 cấu trúc, đặc trưng trễ/trượt `lag >= 28`, LOO TE nội fold, tương tác giá/SNAP,
  so sánh hàm mất mát Tweedie/Poisson, đa dạng họ mô hình CatBoost/XGBoost, tinh chỉnh Optuna
  `TPESampler(seed=42)`, Nested LOFO OOF Blending + Category-Scale Reconciliation, `E11` xu
  hướng/nghi hết hàng, `E11-DIR` ràng buộc đơn điệu giá, `E12` LightGBM `L9` + Nested LOFO
  Reconciliation và `E13` PyTorch Residual MLP + Entity Embeddings `L9`).
- Chống rò rỉ nghiêm ngặt `L1.1`–`L3.3`: khóa cứng `data/processed/folds.csv` (`d_1..d_1913`),
  tuyệt đối không mở `sales_train_evaluation.csv`, hỗ trợ profile RAM Colab High-RAM (`51200 MB`) và
  máy cục bộ (`configs/local.yaml`, `configs/stage4.yaml`, `24576 MB`).
"""

from __future__ import annotations

import argparse
import contextvars
import csv
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _deep_merge,
    _load_layered_config,
    _read_yaml_dict,
    _resolve_override_path,
    get_reproducibility_metadata,
    seed_everything,
)
from m5_forecasting.dataset import (
    STAGE2_MAX_VALID_DAY,
    _extract_sorted_day_columns,
    _validate_valid_end_day,
    load_stage2_raw_tables,
    validate_locked_folds_frame,
    validate_unique_price_keys,
)
from m5_forecasting.evaluate import (
    M5_HIERARCHY_LEVEL_COLS,
    CheckStatus,
    check_satisficing_metrics,
    compute_rmsse,
    compute_rmsse_denominators_2d,
    compute_wrmsse,
)
from m5_forecasting.temporal_integrity import (
    CONTEXT_FINGERPRINT_VERSION,
    DEFAULT_E10_CANDIDATE_EXP_IDS,
    STAGE4_SELECTION_PROTOCOL_VERSION,
    DatasetFingerprintCache,
    _hash_2d_cols_sha256,
    canonical_all_fold_positions,
    canonical_past_fold_positions,
    compute_optuna_trial_history_sha256,
    derive_stable_fold_seed,
    hash_canonical_json,
    hash_hierarchy_sha256,
    hash_ndarray_sha256,
    hash_sku_order_sha256,
    is_valid_finite_nonneg_number,
    restore_tpe_sampler_state,
    serialize_tpe_sampler_state,
    validate_experiment_metadata,
    validate_nonneg_int_config,
    validate_oof_array,
    validate_positive_int_config,
)

# Danh sách 17 đặc trưng cơ bản nhân quả đúng ranh giới E01 (IMPLEMENTATION_PLAN.md §4.3):
# Chỉ dùng định danh phân cấp tĩnh + lịch cơ bản + giá bán tuần gốc (`sell_price`).
# Tuyệt đối KHÔNG làm sớm E02 (lọc số 0 cấu trúc), E03 (lag/rolling), E04 (LOO TE)
# hay E05 (tương tác SNAP × cat_id).
E01_STATIC_CATEGORICAL_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)
E01_EVENT_CATEGORICAL_COLS: tuple[str, ...] = (
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
)
E01_FEATURE_NAMES: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "wday",
    "month",
    "year",
    "mday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "sell_price",
)
E01_CATEGORICAL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 9, 10, 11, 12)
HIERARCHY_METADATA_COLS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
)


_META_SINGLE_PATH_KEYS: tuple[str, ...] = (
    "oof_path",
    "fallback_oof_path",
    "raw_oof_path",
    "meta_path",
    "optuna_study_path",
)
_META_LIST_PATH_KEYS: tuple[str, ...] = ("model_files",)

# Phiên bản chuẩn cho công thức WRMSSE, quy tắc lọc structural zeros và phân bổ L9 -> L12.
# Metadata/checkpoint cũ không có hoặc khác phiên bản này sẽ bị nhận diện là không tương thích.
WRMSSE_METRIC_VERSION: str = "m5_guide_leading_zero_v2"
STRUCTURAL_ZERO_RULE_VERSION: str = "causal_release_price_gt0_v2"
RECONCILIATION_VERSION: str = "l9_to_l12_masked_base_v2"
TEMPORAL_CV_PROTOCOL_VERSION: str = "strict_temporal_inner_val_v4"
CACHE_ARTIFACT_CONTRACT_VERSION: str = "artifact_integrity_v2"
ENSEMBLE_SELECTION_VERSION: str = "strict_past_only_temporal_v4"
L9_WEIGHT_WINDOW_VERSION: str = "causal_inner_train_split_w_v4"
TREND_STOCKOUT_IMPL_VERSION: str = "in_window_triple_zero_v2"
LOO_TE_IMPL_VERSION: str = "strict_loo_prior_v2"
COLD_START_PROTOCOL_VERSION: str = "cold_start_ordinal_v2"
OOF_FINGERPRINT_ALGORITHM: str = "sha256"


def _feature_impl_versions_for_spec(spec: Stage4FeatureSpec | None) -> dict[str, str]:
    """Trả về phiên bản cài đặt đặc trưng Phần 03 chỉ cho các nhóm thực sự bật trong `spec`."""
    if spec is None:
        return {}
    versions: dict[str, str] = {}
    if spec.use_trend_stockout_features:
        versions["trend_stockout_impl_version"] = TREND_STOCKOUT_IMPL_VERSION
    if spec.use_loo_te:
        versions["loo_te_impl_version"] = LOO_TE_IMPL_VERSION
    return versions


def _split_outer_train_inner_val(
    tr_idx: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tách `outer train` thành `(inner_train, inner_val)` theo thời gian cho dừng sớm/tuning."""
    tr_arr = np.asarray(tr_idx, dtype=np.int64)
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if len(tr_arr) <= h:
        raise ValueError(
            f"outer train length ({len(tr_arr)}) must be strictly greater than horizon ({h}) "
            "to carve out a non-empty inner_train and inner_val split."
        )
    return tr_arr[:-h], tr_arr[-h:]


def _validate_reference_wrmsse(
    reference_wrmsse: float,
    exp_id: str,
    reference_exp_id: str | None = None,
) -> float:
    """Xác nhận điểm đối chứng là số thực hữu hạn không âm trước khi so sánh keep/discard."""
    ref_label = f" (baseline={reference_exp_id})" if reference_exp_id else ""
    if isinstance(reference_wrmsse, (bool, np.bool_)):
        raise ValueError(
            f"[{exp_id}] Invalid reference_wrmsse{ref_label}: expected finite float, "
            f"got {reference_wrmsse!r}"
        )
    try:
        val = float(reference_wrmsse)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"[{exp_id}] Invalid reference_wrmsse{ref_label}: expected finite float, "
            f"got {reference_wrmsse!r}"
        ) from exc
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(
            f"[{exp_id}] reference_wrmsse{ref_label} must be finite and >= 0.0, got {val!r}"
        )
    return val


def _eligible_past_fold_positions(
    fold_splits: Sequence[dict[str, Any]],
    target_pos: int,
) -> list[int]:
    """Trả về các vị trí fold quá khứ thỏa mãn `end_val[j] <= end_train[f]`, sắp theo ngày."""
    return canonical_past_fold_positions(fold_splits, target_pos)


def _compute_l9_group_weights(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    w_days: np.ndarray,
    *,
    fold_id: int | None = None,
    window_label: str = "weight_window",
    sku_ids: Sequence[str] | None = None,
    day_labels: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính trọng số doanh thu cấp L9: `R[g] = sum(sales*price)`, `w[g] = n_g * R[g] / sum(R)`.

    Đồng bộ quy tắc kiểm tra dữ liệu với `M5HierarchyMatrixEvaluator.compute_weights`:
    - Từ chối doanh số âm hoặc không hữu hạn.
    - Từ chối giá vô hạn hoặc âm.
    - Từ chối doanh số dương đi kèm giá thiếu (`NaN`) hoặc `<= 0` (không âm thầm quy về 0).
    - Chỉ quy giá `NaN` thành `0.0` tại các ô `sales == 0` (chính sách structural zero).
    """
    if n_groups < 1:
        raise ValueError(f"n_groups must be >= 1, got {n_groups}")
    w_arr = np.asarray(w_days, dtype=np.int64)
    if len(w_arr) == 0:
        gw = np.full(n_groups, 1.0 / float(n_groups), dtype=np.float64)
        return gw, np.ones(n_groups, dtype=np.float64)

    sales_w = np.asarray(sales_mat[:, w_arr], dtype=np.float64)
    price_w = np.asarray(price_mat[:, w_arr], dtype=np.float64)
    ctx_prefix = (
        f"[L9 {window_label}" + (f", fold={fold_id}" if fold_id is not None else "") + "] "
    )

    def _loc_str(s_idx: int, d_pos: int) -> str:
        day_idx = int(w_arr[d_pos])
        sku_part = (
            f"sku={sku_ids[s_idx]} (row={s_idx})"
            if sku_ids is not None and s_idx < len(sku_ids)
            else f"row={s_idx}"
        )
        day_part = (
            f"day={day_labels[day_idx]} (col={day_idx})"
            if day_labels is not None and day_idx < len(day_labels)
            else f"col={day_idx}"
        )
        return f"{sku_part}, {day_part}"

    bad_sales = (~np.isfinite(sales_w)) | (sales_w < 0.0)
    if np.any(bad_sales):
        s_i, d_p = np.argwhere(bad_sales)[0]
        raise ValueError(
            f"{ctx_prefix}Invalid sales value ({sales_w[s_i, d_p]!r}) at "
            f"{_loc_str(int(s_i), int(d_p))}: sales must be finite and >= 0."
        )

    bad_price = np.isinf(price_w) | (price_w < 0.0)
    if np.any(bad_price):
        s_i, d_p = np.argwhere(bad_price)[0]
        raise ValueError(
            f"{ctx_prefix}Invalid sell_price ({price_w[s_i, d_p]!r}) at "
            f"{_loc_str(int(s_i), int(d_p))}: price must be finite and >= 0."
        )

    pos_sales_bad_price = (sales_w > 0.0) & ((~np.isfinite(price_w)) | (price_w <= 0.0))
    if np.any(pos_sales_bad_price):
        s_i, d_p = np.argwhere(pos_sales_bad_price)[0]
        raise ValueError(
            f"{ctx_prefix}Positive sales ({sales_w[s_i, d_p]:.4f}) encountered with missing or "
            f"non-positive sell_price ({price_w[s_i, d_p]!r}) at {_loc_str(int(s_i), int(d_p))}. "
            "Refusing to treat missing price on positive sales as zero revenue."
        )

    safe_price_w = np.where(sales_w > 0.0, price_w, 0.0)
    rev_s = (sales_w * safe_price_w).sum(axis=1)
    rev_g = np.zeros(n_groups, dtype=np.float64)
    for g in range(n_groups):
        rev_g[g] = rev_s[group_codes == g].sum()
    rev_sum = float(rev_g.sum())
    if not np.isfinite(rev_sum) or rev_sum <= 0.0:
        gw = np.full(n_groups, 1.0 / float(n_groups), dtype=np.float64)
    else:
        gw = rev_g / rev_sum
    return gw, gw * float(n_groups)


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 ổn định theo từng khối dữ liệu để tránh tăng RAM không cần thiết."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _create_unique_temp_path(target_path: Path) -> Path:
    """Tạo đường dẫn tệp tạm duy nhất theo PID + UUID trong cùng thư mục đích."""
    return target_path.with_name(
        f"{target_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{target_path.suffix}"
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Ghi JSON qua tệp tạm duy nhất cùng thư mục rồi thay thế nguyên tử bằng `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _create_unique_temp_path(path)
    tmp_created = False
    try:
        with tmp_path.open("x", encoding="utf-8") as fh:
            tmp_created = True
            json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_created:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Ghi mảng NumPy qua tệp tạm duy nhất `.npy` rồi thay thế nguyên tử bằng `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _create_unique_temp_path(path)
    tmp_created = False
    try:
        with tmp_p.open("xb") as fh:
            tmp_created = True
            np.save(fh, arr, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, path)
    except BaseException:
        if tmp_created:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _atomic_save_model_file(path: Path, save_fn: Callable[[Path], None]) -> None:
    """Ghi tệp mô hình qua tệp tạm duy nhất giữ nguyên phần mở rộng rồi `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _create_unique_temp_path(path)
    try:
        save_fn(tmp_p)
        if not tmp_p.is_file():
            raise OSError(f"Model save callback did not produce temp file: {tmp_p}")
        os.replace(tmp_p, path)
    except BaseException:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    """Ghi DataFrame CSV qua tệp tạm duy nhất rồi thay thế nguyên tử bằng `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _create_unique_temp_path(path)
    tmp_created = False
    try:
        with tmp_p.open("x", encoding="utf-8", newline="") as fh:
            tmp_created = True
            df.to_csv(fh, index=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_p, path)
    except BaseException:
        if tmp_created:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _apply_config_paths(
    paths: M5Paths,
    cfg: dict[str, Any],
    *,
    explicit_override: dict[str, Any] | None = None,
) -> M5Paths:
    """Áp dụng cấu hình thư mục đầu ra phiên bản mới (vd. `models/v2_m5_guide_wrmsse`) nếu có.

    Chỉ ghi đè khi workspace có thư mục `configs/` riêng hoặc caller truyền tường minh `paths`
    trong `explicit_override`, tránh làm lệch thư mục tạm của unit test dùng `tmp_path`.
    """
    explicit_paths_cfg = (explicit_override or {}).get("paths") or {}
    has_explicit_paths = bool(explicit_paths_cfg)
    if not (paths.configs_dir.is_dir() or has_explicit_paths):
        return paths
    paths_cfg = cfg.get("paths") or {}
    updates: dict[str, Path] = {}
    default_models = (paths.root / "models").resolve()
    default_reports = (paths.root / "reports").resolve()
    default_figures = (paths.root / "reports" / "figures").resolve()

    if paths.models_dir.resolve() == default_models and paths_cfg.get("models_dir"):
        updates["models_dir"] = (paths.root / str(paths_cfg["models_dir"])).resolve()
    if paths.reports_dir.resolve() == default_reports and paths_cfg.get("reports_dir"):
        updates["reports_dir"] = (paths.root / str(paths_cfg["reports_dir"])).resolve()
    if paths.figures_dir.resolve() == default_figures:
        if (
            "reports_dir" in explicit_paths_cfg
            and "figures_dir" not in explicit_paths_cfg
            and "reports_dir" in updates
        ):
            updates["figures_dir"] = updates["reports_dir"] / "figures"
        elif paths_cfg.get("figures_dir"):
            updates["figures_dir"] = (paths.root / str(paths_cfg["figures_dir"])).resolve()
    return replace(paths, **updates) if updates else paths


def _exp_id_slug(exp_id: str) -> str:
    """Chuẩn hóa mã thí nghiệm sang tiền tố tệp an toàn (vd: `E11-DIR` -> `e11dir`)."""
    return str(exp_id).lower().replace("-", "").replace("_", "")


def _to_portable_artifact_path(path: Path | str, project_root: Path) -> str:
    """Chuyển đường dẫn artifact sang dạng tương đối POSIX (`models/...`) để di động đa HĐH."""
    p = Path(path)
    try:
        return p.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _prepare_portable_meta_payload(
    result: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Tạo bản sao metadata có đường dẫn tương đối chuẩn POSIX để lưu đĩa an toàn giữa các HĐH."""
    payload = dict(result)
    for key in _META_SINGLE_PATH_KEYS:
        val = payload.get(key)
        if isinstance(val, (str, Path)) and str(val).strip():
            payload[key] = _to_portable_artifact_path(val, project_root)
    for key in _META_LIST_PATH_KEYS:
        vals = payload.get(key)
        if isinstance(vals, list):
            payload[key] = [
                _to_portable_artifact_path(v, project_root)
                if isinstance(v, (str, Path)) and str(v).strip()
                else v
                for v in vals
            ]
    return payload


@dataclass(frozen=True)
class ExperimentRecord:
    """Bản ghi có cấu trúc cho từng thí nghiệm đổi đúng một biến (`E00..En`).

    Giữ lại cả các thử nghiệm `"discard"` để đảm bảo tính minh bạch và truy vết khoa học.
    """

    exp_id: str
    hypothesis: str
    model_name: str
    val_wrmsse_mean: float
    val_wrmsse_std: float
    train_time_sec: float | None
    peak_ram_mb: float | None
    decision: Literal["keep", "discard", "baseline"]
    notes: str = ""
    reference_exp_id: str | None = None
    reference_wrmsse: float | None = None
    delta_wrmsse: float | None = None


class CsvCorruptionError(ValueError):
    """Ngoại lệ khi phát hiện nội dung/cấu trúc `experiments.csv` bị hỏng."""


EXPERIMENT_RECORD_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(ExperimentRecord))
_INVALID_EXP_ID_TOKENS: frozenset[str] = frozenset({"", "nan", "none", "null", "na"})
_DEFER_CSV_SYNC_TO_SUITE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_DEFER_CSV_SYNC_TO_SUITE", default=False
)


def _validate_exp_id(raw_id: Any) -> str:
    """Xác thực `exp_id` nghiêm ngặt: chuỗi sạch, không khoảng trắng đệm, không token rác."""
    if not isinstance(raw_id, str):
        raise CsvCorruptionError(
            f"Invalid exp_id type: expected str, got {type(raw_id).__name__}"
        )
    if raw_id != raw_id.strip():
        raise CsvCorruptionError(
            f"Invalid exp_id with leading/trailing whitespace: {raw_id!r}"
        )
    if not raw_id or any(ch in raw_id for ch in ("\x00", "\r", "\n", "\t")):
        raise CsvCorruptionError(f"Invalid exp_id characters: {raw_id!r}")
    if raw_id.lower() in _INVALID_EXP_ID_TOKENS:
        raise CsvCorruptionError(f"Disallowed placeholder exp_id: {raw_id!r}")
    return raw_id


def _validate_experiment_record(record: ExperimentRecord) -> None:
    """Kiểm định tính hợp lệ toàn bộ 12 trường của `ExperimentRecord` trước khi ghi CSV."""
    _validate_exp_id(record.exp_id)
    for fname, s_val in (
        ("hypothesis", record.hypothesis),
        ("model_name", record.model_name),
        ("notes", record.notes),
    ):
        if not isinstance(s_val, str) or "\x00" in s_val:
            raise ValueError(f"Invalid {fname} in ExperimentRecord({record.exp_id!r})")

    for fname, num_val in (
        ("val_wrmsse_mean", record.val_wrmsse_mean),
        ("val_wrmsse_std", record.val_wrmsse_std),
    ):
        if (
            isinstance(num_val, (bool, np.bool_))
            or not isinstance(num_val, (int, float, np.number))
            or not math.isfinite(float(num_val))
            or float(num_val) < 0.0
        ):
            raise ValueError(
                f"Invalid {fname}={num_val!r} in ExperimentRecord({record.exp_id!r})"
            )

    if record.train_time_sec is not None:
        if (
            isinstance(record.train_time_sec, (bool, np.bool_))
            or not isinstance(record.train_time_sec, (int, float, np.number))
            or not math.isfinite(float(record.train_time_sec))
            or float(record.train_time_sec) < 0.0
        ):
            raise ValueError(
                f"Invalid train_time_sec={record.train_time_sec!r} in "
                f"ExperimentRecord({record.exp_id!r})"
            )

    if record.peak_ram_mb is not None:
        if (
            isinstance(record.peak_ram_mb, (bool, np.bool_))
            or not isinstance(record.peak_ram_mb, (int, float, np.number))
            or not math.isfinite(float(record.peak_ram_mb))
            or float(record.peak_ram_mb) <= 0.0
        ):
            raise ValueError(
                f"Invalid peak_ram_mb={record.peak_ram_mb!r} in "
                f"ExperimentRecord({record.exp_id!r})"
            )

    if record.decision not in ("keep", "discard", "baseline"):
        raise ValueError(
            f"Invalid decision={record.decision!r} in ExperimentRecord({record.exp_id!r})"
        )

    if record.reference_exp_id is not None:
        if (
            not isinstance(record.reference_exp_id, str)
            or record.reference_exp_id.strip() == ""
            or "\x00" in record.reference_exp_id
        ):
            raise ValueError(
                f"Invalid reference_exp_id={record.reference_exp_id!r} in "
                f"ExperimentRecord({record.exp_id!r})"
            )

    if record.reference_wrmsse is not None:
        if (
            isinstance(record.reference_wrmsse, (bool, np.bool_))
            or not isinstance(record.reference_wrmsse, (int, float, np.number))
            or not math.isfinite(float(record.reference_wrmsse))
            or float(record.reference_wrmsse) < 0.0
        ):
            raise ValueError(
                f"Invalid reference_wrmsse={record.reference_wrmsse!r} in "
                f"ExperimentRecord({record.exp_id!r})"
            )

    if record.delta_wrmsse is not None:
        if (
            isinstance(record.delta_wrmsse, (bool, np.bool_))
            or not isinstance(record.delta_wrmsse, (int, float, np.number))
            or not math.isfinite(float(record.delta_wrmsse))
        ):
            raise ValueError(
                f"Invalid delta_wrmsse={record.delta_wrmsse!r} in "
                f"ExperimentRecord({record.exp_id!r})"
            )


def _has_unclosed_rfc4180_quote(text: str) -> bool:
    """Kiểm tra dấu ngoặc kép chưa đóng tới EOF theo quy tắc thoát `\"\"` RFC-4180."""
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            if in_quotes and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            in_quotes = not in_quotes
        i += 1
    return in_quotes


def _parse_strict_csv_float(
    raw: str,
    *,
    field_name: str,
    allow_none: bool,
    min_val: float | None = None,
    strict_gt_zero: bool = False,
) -> float | None:
    """Phân tích ô số thực CSV chặt chẽ (từ chối `NaN`/`Inf`/`bool`/`na`, giữ `0.0` vs `""`)."""
    s = raw.strip()
    if s == "":
        if allow_none:
            return None
        raise CsvCorruptionError(f"Missing required float field {field_name!r}")
    if s.lower() in {
        "nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
        "true",
        "false",
        "none",
        "null",
        "na",
    }:
        raise CsvCorruptionError(f"Invalid float token {raw!r} in field {field_name!r}")
    try:
        val = float(s)
    except (TypeError, ValueError) as exc:
        raise CsvCorruptionError(
            f"Unparseable float {raw!r} in field {field_name!r}"
        ) from exc
    if not math.isfinite(val):
        raise CsvCorruptionError(f"Non-finite float {raw!r} in field {field_name!r}")
    if min_val is not None and val < min_val:
        raise CsvCorruptionError(
            f"Out-of-range float {val!r} < {min_val!r} in field {field_name!r}"
        )
    if strict_gt_zero and val <= 0.0:
        raise CsvCorruptionError(
            f"Non-positive float {val!r} in field {field_name!r} (expected > 0)"
        )
    return val


def _parse_experiment_record_row(raw_row: Sequence[str]) -> ExperimentRecord:
    """Phân tích 1 dòng CSV chuẩn 12 cột sang `ExperimentRecord` (giữ nguyên chuỗi `'N/A'`)."""
    if len(raw_row) != len(EXPERIMENT_RECORD_COLUMNS):
        raise CsvCorruptionError(
            f"Expected {len(EXPERIMENT_RECORD_COLUMNS)} columns, got {len(raw_row)}"
        )
    for cell in raw_row:
        if "\x00" in cell:
            raise CsvCorruptionError("Unexpected NUL byte in CSV cell")

    exp_id = _validate_exp_id(raw_row[0])
    hypothesis = raw_row[1]
    model_name = raw_row[2]
    val_wrmsse_mean = _parse_strict_csv_float(
        raw_row[3], field_name="val_wrmsse_mean", allow_none=False, min_val=0.0
    )
    val_wrmsse_std = _parse_strict_csv_float(
        raw_row[4], field_name="val_wrmsse_std", allow_none=False, min_val=0.0
    )
    assert val_wrmsse_mean is not None and val_wrmsse_std is not None
    train_time_sec = _parse_strict_csv_float(
        raw_row[5], field_name="train_time_sec", allow_none=True, min_val=0.0
    )
    peak_ram_mb = _parse_strict_csv_float(
        raw_row[6],
        field_name="peak_ram_mb",
        allow_none=True,
        min_val=0.0,
        strict_gt_zero=True,
    )
    decision_raw = raw_row[7]
    if decision_raw not in ("keep", "discard", "baseline"):
        raise CsvCorruptionError(f"Invalid decision value {decision_raw!r}")
    decision: Literal["keep", "discard", "baseline"] = decision_raw  # type: ignore[assignment]
    notes = raw_row[8]
    ref_id_raw = raw_row[9]
    reference_exp_id = None if ref_id_raw.strip() == "" else ref_id_raw
    reference_wrmsse = _parse_strict_csv_float(
        raw_row[10], field_name="reference_wrmsse", allow_none=True, min_val=0.0
    )
    delta_wrmsse = _parse_strict_csv_float(
        raw_row[11], field_name="delta_wrmsse", allow_none=True
    )
    return ExperimentRecord(
        exp_id=exp_id,
        hypothesis=hypothesis,
        model_name=model_name,
        val_wrmsse_mean=val_wrmsse_mean,
        val_wrmsse_std=val_wrmsse_std,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        reference_exp_id=reference_exp_id,
        reference_wrmsse=reference_wrmsse,
        delta_wrmsse=delta_wrmsse,
    )


def _read_experiments_csv_strict(csv_path: Path) -> dict[str, Any]:
    """Đọc & kiểm định `experiments.csv` bằng `csv.reader`; lan truyền nguyên vẹn `OSError`."""

    def _ret(
        status: str,
        records: list[ExperimentRecord] | None = None,
        *,
        has_corrupt_rows: bool = False,
        has_duplicate_ids: bool = False,
        reason: str = "",
    ) -> dict[str, Any]:
        return {
            "status": status,
            "records": records or [],
            "has_corrupt_rows": bool(has_corrupt_rows),
            "has_duplicate_ids": bool(has_duplicate_ids),
            "reason": reason,
        }

    try:
        st = csv_path.stat()
    except FileNotFoundError:
        return _ret("missing", reason="file_not_found")

    if st.st_size == 0:
        return _ret("empty", reason="zero_byte_file")

    raw_bytes = csv_path.read_bytes()
    if b"\x00" in raw_bytes or raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return _ret("corrupt_binary", reason="nul_or_utf16_bom")

    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return _ret("corrupt_encoding", reason=f"utf8_decode_error: {exc}")

    if not text.strip():
        return _ret("empty", reason="whitespace_only")

    if _has_unclosed_rfc4180_quote(text):
        return _ret("corrupt_syntax", reason="unclosed_rfc4180_quote")

    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), dialect="excel", strict=True))
    except csv.Error as exc:
        return _ret("corrupt_syntax", reason=f"csv_reader_error: {exc}")

    if not rows:
        return _ret("empty", reason="no_rows")

    header = rows[0]
    if len(set(header)) != len(header) or tuple(header) != EXPERIMENT_RECORD_COLUMNS:
        return _ret("corrupt_schema", reason=f"invalid_header: {header!r}")

    valid_records: list[ExperimentRecord] = []
    has_corrupt_rows = False
    seen_ids: set[str] = set()
    has_duplicate_ids = False
    for raw_row in rows[1:]:
        try:
            rec = _parse_experiment_record_row(raw_row)
        except CsvCorruptionError:
            has_corrupt_rows = True
            continue
        if rec.exp_id in seen_ids:
            has_duplicate_ids = True
        seen_ids.add(rec.exp_id)
        valid_records.append(rec)

    return _ret(
        "ok",
        valid_records,
        has_corrupt_rows=has_corrupt_rows,
        has_duplicate_ids=has_duplicate_ids,
        reason="ok",
    )


def _records_to_canonical_dataframe(
    records: Sequence[ExperimentRecord],
) -> pd.DataFrame:
    """Chuyển danh sách `ExperimentRecord` sang DataFrame đúng 12 cột chuẩn."""
    rows = [asdict(r) for r in records]
    return pd.DataFrame(rows, columns=list(EXPERIMENT_RECORD_COLUMNS))


def _experiment_records_equal(
    a: ExperimentRecord,
    b: ExperimentRecord,
    *,
    tol: float = 1e-6,
) -> bool:
    """So khớp chính xác từng trường chuỗi và sai số `<= tol` cho các trường số thực."""
    if (
        a.exp_id != b.exp_id
        or a.hypothesis != b.hypothesis
        or a.model_name != b.model_name
        or a.decision != b.decision
        or a.notes != b.notes
        or a.reference_exp_id != b.reference_exp_id
    ):
        return False

    for va, vb in (
        (a.val_wrmsse_mean, b.val_wrmsse_mean),
        (a.val_wrmsse_std, b.val_wrmsse_std),
    ):
        if (
            not math.isfinite(float(va))
            or not math.isfinite(float(vb))
            or abs(float(va) - float(vb)) > tol
        ):
            return False

    for va_opt, vb_opt in (
        (a.train_time_sec, b.train_time_sec),
        (a.peak_ram_mb, b.peak_ram_mb),
        (a.reference_wrmsse, b.reference_wrmsse),
        (a.delta_wrmsse, b.delta_wrmsse),
    ):
        if (va_opt is None) != (vb_opt is None):
            return False
        if va_opt is not None and vb_opt is not None:
            if (
                not math.isfinite(float(va_opt))
                or not math.isfinite(float(vb_opt))
                or abs(float(va_opt) - float(vb_opt)) > tol
            ):
                return False

    return True


def _format_e00_notes(e00_data: Mapping[str, Any]) -> str:
    """Dựng chuỗi `notes` chuẩn cho `E00` từ metadata mà không phụ thuộc `notes` trên đĩa."""
    seasonality = e00_data.get("seasonality", 7)
    fb_s = e00_data.get("fallback_seasonality", 28)
    fb_mean_raw = e00_data.get("fallback_val_wrmsse_mean")
    fb_std_raw = e00_data.get("fallback_val_wrmsse_std")
    fb_tag = ""
    if is_valid_finite_nonneg_number(fb_mean_raw) and is_valid_finite_nonneg_number(
        fb_std_raw
    ):
        fb_tag = f" WRMSSE={float(fb_mean_raw):.6f}+/-{float(fb_std_raw):.6f}"
    raw_folds = e00_data.get("fold_wrmsse") or []
    folds_fmt = [round(float(v), 4) for v in raw_folds]
    return (
        f"Tier-1 Non-ML Proxy (s={seasonality}); ref s={fb_s}{fb_tag}; "
        f"folds={folds_fmt}"
    )


def _build_e00_experiment_record(
    e00_data: Mapping[str, Any],
    *,
    notes_override: str | None = None,
) -> ExperimentRecord:
    """Dựng `ExperimentRecord` chuẩn cho `E00` (luôn giữ `decision='baseline'` và `notes`)."""
    payload = dict(e00_data)
    if notes_override is not None:
        payload["notes"] = str(notes_override)
    elif not (isinstance(payload.get("notes"), str) and payload["notes"].strip()):
        payload["notes"] = _format_e00_notes(payload)
    payload["decision"] = "baseline"
    return _build_experiment_record_from_meta("E00", payload)


def _reconcile_experiments_csv(
    csv_path: Path,
    verified_records: Sequence[ExperimentRecord],
    *,
    full_suite: bool,
    expected_exp_ids: Sequence[str] | None = None,
) -> bool:
    """Đối chiếu an toàn `experiments.csv` với tập bản ghi thẩm quyền; trả về `True` nếu có ghi."""
    if not full_suite and expected_exp_ids is not None:
        raise ValueError("expected_exp_ids is only valid when full_suite=True")

    expected_id_list: list[str] | None = None
    expected_id_set: set[str] | None = None
    if full_suite and expected_exp_ids is not None:
        expected_id_list = []
        expected_id_set = set()
        for raw_eid in expected_exp_ids:
            eid = _validate_exp_id(raw_eid)
            if eid in expected_id_set:
                raise ValueError(
                    f"Duplicate exp_id {eid!r} in expected_exp_ids for CSV reconciliation"
                )
            expected_id_set.add(eid)
            expected_id_list.append(eid)
        if not expected_id_list:
            raise ValueError(
                "expected_exp_ids must not be empty when reconciling full-suite experiments.csv"
            )

    seen_verified: set[str] = set()
    for rec in verified_records:
        _validate_experiment_record(rec)
        if rec.exp_id in seen_verified:
            raise ValueError(
                f"Duplicate exp_id {rec.exp_id!r} in verified_records for CSV reconciliation"
            )
        seen_verified.add(rec.exp_id)

    target_csv = Path(csv_path)
    parsed = _read_experiments_csv_strict(target_csv)
    status = parsed["status"]
    valid_records: list[ExperimentRecord] = list(parsed["records"])
    has_corrupt_rows = bool(parsed["has_corrupt_rows"])
    has_duplicate_ids = bool(parsed["has_duplicate_ids"])
    reason = str(parsed["reason"])

    is_corrupt = (
        status in {"corrupt_binary", "corrupt_encoding", "corrupt_syntax", "corrupt_schema"}
        or has_corrupt_rows
    )
    if full_suite:
        if expected_id_set is not None and expected_id_list is not None:
            if not verified_records or seen_verified != expected_id_set:
                missing_ids = [eid for eid in expected_id_list if eid not in seen_verified]
                extra_ids = sorted(seen_verified - expected_id_set)
                empty_note = "verified_records is empty; " if not verified_records else ""
                msg = (
                    f"Refusing to overwrite {'corrupt ' if is_corrupt else ''}"
                    f"full-suite experiments CSV at {target_csv} ({reason}): "
                    f"{empty_note}verified_records IDs do not match expected_exp_ids "
                    f"(missing={missing_ids}, extra={extra_ids})."
                )
                if is_corrupt:
                    raise CsvCorruptionError(msg)
                raise ValueError(msg)
        else:
            if not verified_records:
                if is_corrupt:
                    raise CsvCorruptionError(
                        f"Refusing to overwrite corrupt experiments CSV at {target_csv} ({reason}) "
                        "with empty verified_records."
                    )
                raise ValueError(
                    "verified_records must not be empty when reconciling experiments.csv"
                )
            is_multi_record = status == "ok" and len(valid_records) >= 2
            if is_corrupt and len(verified_records) < 2:
                raise CsvCorruptionError(
                    f"Refusing to overwrite corrupt experiments CSV at {target_csv} ({reason}) "
                    f"with only {len(verified_records)} verified record(s)."
                )
            if is_multi_record and len(verified_records) < 2:
                raise ValueError(
                    f"Refusing to overwrite multi-record experiments CSV at {target_csv} "
                    f"({len(valid_records)} records) with only {len(verified_records)} "
                    "verified record(s)."
                )
            if is_corrupt and "E00" not in seen_verified:
                raise CsvCorruptionError(
                    f"Refusing to overwrite corrupt experiments CSV at {target_csv} ({reason}) "
                    "without verified baseline 'E00' record."
                )
            if is_multi_record and "E00" not in seen_verified:
                raise ValueError(
                    f"Refusing to overwrite multi-record experiments CSV at {target_csv} "
                    f"({len(valid_records)} records) without verified baseline 'E00' record."
                )
        if is_corrupt:
            warnings.warn(
                f"Reconciling corrupt experiments CSV at {target_csv} "
                f"(status={status}, has_corrupt_rows={has_corrupt_rows}, reason={reason}) "
                f"from {len(verified_records)} verified authoritative records.",
                UserWarning,
                stacklevel=2,
            )
        target_records = list(verified_records)
    else:
        if is_corrupt:
            raise CsvCorruptionError(
                f"Refusing partial-suite overwrite of corrupt experiments CSV at {target_csv} "
                f"(status={status}, has_corrupt_rows={has_corrupt_rows}, reason={reason})."
            )
        if not verified_records:
            raise ValueError(
                "verified_records must not be empty when reconciling experiments.csv"
            )
        if status in {"missing", "empty"}:
            target_records = list(verified_records)
        else:
            verified_by_id = {r.exp_id: r for r in verified_records}
            latest_valid_by_id: dict[str, ExperimentRecord] = {}
            ordered_existing_ids: list[str] = []
            for r in valid_records:
                if r.exp_id not in latest_valid_by_id:
                    ordered_existing_ids.append(r.exp_id)
                latest_valid_by_id[r.exp_id] = r

            target_records = []
            placed_ids: set[str] = set()
            for eid in ordered_existing_ids:
                if eid in verified_by_id:
                    target_records.append(verified_by_id[eid])
                else:
                    target_records.append(latest_valid_by_id[eid])
                placed_ids.add(eid)
            for r in verified_records:
                if r.exp_id not in placed_ids:
                    target_records.append(r)
                    placed_ids.add(r.exp_id)

    if (
        status == "ok"
        and not has_corrupt_rows
        and not has_duplicate_ids
        and len(valid_records) == len(target_records)
        and all(
            _experiment_records_equal(actual, target)
            for actual, target in zip(valid_records, target_records)
        )
    ):
        return False

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = _records_to_canonical_dataframe(target_records)
    _atomic_write_csv(target_csv, out_df)
    return True


class SeasonalNaiveBaseline(BaseEstimator, RegressorMixin):
    """Mô hình nền phi-ML Tầng 1 theo quy luật mùa vụ ngây thơ (Seasonal Naive).

    Với mỗi dòng `(nhóm, t)`, tra cứu doanh số tại `t - seasonality` (hoặc quay vòng trên
    `seasonality` quan sát gần nhất của nhóm đó) và cắt ngưỡng dự báo ở `>= 0.0`.
    """

    def __init__(
        self,
        seasonality: int = 7,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo tham số chu kỳ mùa vụ và tên cột nhóm/thời gian/mục tiêu."""
        self.seasonality = seasonality
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _extract_group_keys(self, X: pd.DataFrame) -> list[Any]:
        """Tạo danh sách khóa nhóm (đơn hoặc tuple) từ `group_cols` của `X`.

        Tham số:
            X: Bảng dữ liệu đầu vào cần trích xuất khóa nhóm.

        Trả về:
            Danh sách khóa định danh cho từng dòng trong `X`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `group_cols`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].tolist()
        return list(zip(*(X[col].tolist() for col in self.group_cols)))

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> SeasonalNaiveBaseline:
        """Lưu lịch sử doanh số đã sắp xếp xác định theo từng nhóm.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa cột nhóm, thời gian (và tùy chọn `target_col`).
            y: Chuỗi nhãn doanh số; nếu `None` sẽ đọc từ `X[self.target_col]`.

        Trả về:
            Chính đối tượng đã fit (`self`).

        Ngoại lệ:
            ValueError: Nếu tham số không hợp lệ, thiếu cột, lệch độ dài hoặc dữ liệu rỗng.
        """
        if self.seasonality < 1:
            raise ValueError(f"seasonality must be >= 1, got {self.seasonality}")
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        if y is not None:
            target = np.asarray(y, dtype=np.float64)
            if len(target) != len(X):
                raise ValueError(f"y length ({len(target)}) != X length ({len(X)})")
        elif self.target_col in X.columns:
            target = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            raise ValueError(
                f"Target must be supplied via `y` or column `{self.target_col}` in X"
            )

        if len(X) == 0:
            raise ValueError("Cannot fit SeasonalNaiveBaseline on empty data")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)

        work = pd.DataFrame({"__key__": keys, "__t__": times, "__y__": target})
        # Dùng mergesort để bảo toàn thứ tự ổn định khi có bản ghi trùng khóa thời gian.
        work = work.sort_values(["__key__", "__t__"], kind="mergesort")

        self.group_history_: dict[Any, tuple[int, dict[int, float], np.ndarray]] = {}
        for key, grp in work.groupby("__key__", sort=False):
            t_arr = grp["__t__"].to_numpy(dtype=np.int64)
            # Cắt âm ở >= 0.0 vì doanh số thực tế không thể nhận giá trị âm.
            y_arr = np.clip(grp["__y__"].to_numpy(dtype=np.float64), 0.0, None)
            day_map = {int(t_val): float(y_val) for t_val, y_val in zip(t_arr, y_arr)}
            self.group_history_[key] = (int(t_arr[-1]), day_map, y_arr)

        self.global_fallback_: float = float(np.clip(np.mean(target), 0.0, None))
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Dự báo doanh số không âm bằng phép tra cứu lag mùa vụ cho từng dòng.

        Tham số:
            X: Bảng dữ liệu cần dự báo, bắt buộc có `group_cols` và `time_col`.

        Trả về:
            Mảng NumPy 1D chứa giá trị dự báo đã cắt ngưỡng `>= 0.0`.

        Ngoại lệ:
            NotFittedError: Nếu mô hình chưa được gọi `fit`.
            ValueError: Nếu thiếu cột thời gian hoặc cột nhóm bắt buộc.
        """
        check_is_fitted(self, ["group_history_", "global_fallback_"])
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)
        preds = np.empty(len(X), dtype=np.float64)

        for idx, (key, t_val) in enumerate(zip(keys, times)):
            t_int = int(t_val)
            # Ưu tiên tra cứu chính xác t - seasonality; nhóm chưa từng thấy dùng trung bình.
            if key not in self.group_history_:
                preds[idx] = self.global_fallback_
                continue

            last_day, day_map, y_arr = self.group_history_[key]
            lag_day = t_int - self.seasonality
            if lag_day in day_map:
                preds[idx] = day_map[lag_day]
            # Khi vượt quá ngày cuối lịch sử, lặp vòng trên cửa sổ `seasonality` ngày gần nhất.
            elif t_int > last_day:
                tail = y_arr[-self.seasonality :]
                pos = (t_int - last_day - 1) % len(tail)
                preds[idx] = float(tail[pos])
            else:
                preds[idx] = float(y_arr[-1])

        return np.clip(preds, 0.0, None)


def get_process_rss_mb() -> float | None:
    """Đo bộ nhớ RSS hiện tại của tiến trình chính bằng MiB (`None` nếu thiếu `psutil`)."""
    try:
        import psutil

        rss_bytes = float(psutil.Process(os.getpid()).memory_info().rss)
        if not math.isfinite(rss_bytes) or rss_bytes <= 0.0:
            return None
        return float(rss_bytes / (1024.0**2))
    except ImportError:
        return None


def get_process_tree_rss_mb() -> float | None:
    """Đo tổng RSS (MiB) của tiến trình hiện tại và mọi tiến trình con đệ quy (`psutil`).

    Trả về `None` khi `psutil` không khả dụng (tuyệt đối không giả lập `0.0` là `"measured"`).
    """
    try:
        import psutil
    except ImportError:
        return None

    try:
        proc = psutil.Process(os.getpid())
        seen_pids: set[int] = {int(proc.pid)}
        total_bytes = float(proc.memory_info().rss)
        for child in proc.children(recursive=True):
            try:
                cpid = int(child.pid)
                if cpid in seen_pids:
                    continue
                seen_pids.add(cpid)
                total_bytes += float(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        if not math.isfinite(total_bytes) or total_bytes <= 0.0:
            return None
        return float(total_bytes / (1024.0**2))
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return None


def get_process_peak_wset_mb() -> float | None:
    """Trả về đỉnh RAM mức hệ điều hành (MiB: Windows `peak_wset`, POSIX `ru_maxrss`)."""
    try:
        import psutil

        mem = psutil.Process(os.getpid()).memory_info()
        peak_wset = getattr(mem, "peak_wset", None)
        if peak_wset is not None:
            return float(peak_wset / (1024.0**2))
    except ImportError:
        pass
    # Dự phòng đa nền tảng (Google Colab/Linux trả KB, macOS trả byte).
    try:
        import resource

        ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if ru_maxrss > 0.0:
            divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
            return float(ru_maxrss / divisor)
    except (ImportError, AttributeError, ValueError):
        pass
    return None


class PeakRamTracker:
    """Theo dõi mức sử dụng RAM đỉnh (MiB) theo cây tiến trình bằng luồng nền 50 ms."""

    def __init__(
        self,
        include_os_peak: bool = False,
        poll_interval_sec: float = 0.05,
        auto_start: bool = True,
    ) -> None:
        """Khởi tạo bộ đo RAM (cấm bật `include_os_peak=True` cho các bước trong suite chung)."""
        self.include_os_peak = bool(include_os_peak)
        self.poll_interval_sec = max(0.005, float(poll_interval_sec))
        self.ram_unit: str = "MiB"
        self.ram_measurement_scope: str = (
            "isolated_os_peak" if self.include_os_peak else "shared_process_tree_rss"
        )
        self.peak_mb: float | None = None
        self._observed_peak_mb: float | None = None
        self.ram_status: str = "unavailable"
        self._partial_resumed: bool = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.sample()
        if auto_start:
            self.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            self.sample()

    def start(self) -> PeakRamTracker:
        """Bắt đầu luồng daemon lấy mẫu RAM theo chu kỳ `poll_interval_sec`."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._poll_loop,
                    name="m5-peak-ram-sampler",
                    daemon=True,
                )
                self._thread.start()
        return self

    def stop(self) -> float | None:
        """Dừng luồng lấy mẫu nền, lấy mẫu chốt cuối và trả về `peak_mb` (`float | None`)."""
        self._stop_event.set()
        thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=max(0.5, 5.0 * self.poll_interval_sec))
        self._thread = None
        self.sample()
        return self.peak_mb

    @property
    def observed_peak_mb(self) -> float | None:
        """Trả về đỉnh RAM đã quan sát một cách an toàn luồng (MiB)."""
        with self._lock:
            return self._observed_peak_mb

    def __enter__(self) -> PeakRamTracker:
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stop()

    def mark_partial_resumed(self) -> None:
        """Đánh dấu tiến độ resume một phần; giữ `_observed_peak_mb` làm cận dưới."""
        with self._lock:
            self._partial_resumed = True
            self.peak_mb = None
            self.ram_status = "partial_resumed"

    def merge_resumed_fold_ram(self, fold_peak_mb: Any) -> None:
        """Hợp nhất đỉnh RAM từ fold checkpoint khi resume; thiếu/lỗi -> `partial_resumed`."""
        valid = (
            fold_peak_mb is not None
            and not isinstance(fold_peak_mb, (bool, np.bool_))
            and isinstance(fold_peak_mb, (int, float, np.number))
            and math.isfinite(float(fold_peak_mb))
            and float(fold_peak_mb) > 0.0
        )
        with self._lock:
            if not valid:
                self._partial_resumed = True
                self.peak_mb = None
                self.ram_status = "partial_resumed"
                return
            f_val = float(fold_peak_mb)
            self._observed_peak_mb = (
                f_val
                if self._observed_peak_mb is None
                else max(self._observed_peak_mb, f_val)
            )
            if not self._partial_resumed:
                self.peak_mb = self._observed_peak_mb
                self.ram_status = "measured"

    def sample(self) -> float | None:
        """Lấy mẫu RSS cây tiến trình hiện tại và cập nhật ngưỡng đỉnh `peak_mb`."""
        current = get_process_tree_rss_mb()
        os_peak = get_process_peak_wset_mb() if self.include_os_peak else None
        with self._lock:
            if current is not None and math.isfinite(current) and current > 0.0:
                self._observed_peak_mb = (
                    current
                    if self._observed_peak_mb is None
                    else max(self._observed_peak_mb, current)
                )
            if os_peak is not None and math.isfinite(os_peak) and os_peak > 0.0:
                self._observed_peak_mb = (
                    os_peak
                    if self._observed_peak_mb is None
                    else max(self._observed_peak_mb, os_peak)
                )
            if self._partial_resumed:
                self.peak_mb = None
                self.ram_status = "partial_resumed"
            elif (
                self._observed_peak_mb is not None
                and math.isfinite(self._observed_peak_mb)
                and self._observed_peak_mb > 0.0
            ):
                self.peak_mb = self._observed_peak_mb
                self.ram_status = "measured"
            else:
                self.peak_mb = None
                self.ram_status = "unavailable"
        return current


class M5HierarchyMatrixEvaluator:
    """Bộ đánh giá WRMSSE 12 cấp vector hóa trên ma trận 2D `(n_series, n_days)`.

    Xây dựng sẵn ma trận tổng hợp thưa CSR `S` kích thước `(n_agg_series, n_bottom)` một lần
    duy nhất (ví dụ `42.840 × 30.490` chỉ chiếm `< 5 MB`), giúp tính chính xác WRMSSE 12 cấp
    khớp tuyệt đối `evaluate_m5_hierarchy()` (sai số `<= 1e-9`) mà không cần pivot bảng dài
    58,3 triệu dòng.
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        metadata_cols: tuple[str, ...] = HIERARCHY_METADATA_COLS,
    ) -> None:
        """Khởi tạo ma trận tổng hợp 12 cấp CSR từ các cột siêu dữ liệu cấp đáy."""
        missing = [col for col in metadata_cols if col not in metadata_df.columns]
        if missing:
            raise ValueError(f"Missing hierarchy metadata column(s): {missing}")
        if metadata_df.empty:
            raise ValueError("metadata_df must not be empty")
        if metadata_df[list(metadata_cols)].isna().any().any():
            raise ValueError("metadata_df contains null values in hierarchy metadata columns")

        self.metadata_cols = metadata_cols
        self.n_bottom = int(len(metadata_df))
        self.sku_order_sha256 = hash_sku_order_sha256(metadata_df)
        self.hierarchy_sha256 = hash_hierarchy_sha256(metadata_df)
        meta_str = pd.DataFrame(
            {col: metadata_df[col].astype(str).to_numpy() for col in metadata_cols}
        )

        row_indices: list[np.ndarray] = []
        col_indices: list[np.ndarray] = []
        level_id_parts: list[np.ndarray] = []
        series_id_parts: list[str] = []
        bottom_arange = np.arange(self.n_bottom, dtype=np.int32)
        row_offset = 0

        for level_id, group_cols in enumerate(M5_HIERARCHY_LEVEL_COLS, start=1):
            if not group_cols:
                row_indices.append(np.full(self.n_bottom, row_offset, dtype=np.int32))
                col_indices.append(bottom_arange)
                level_id_parts.append(np.array([level_id], dtype=np.int32))
                series_id_parts.append("TOTAL")
                row_offset += 1
            else:
                # Khớp thứ tự nhóm sort=True, observed=True với `aggregate_hierarchy_levels()`.
                group_by: str | list[str] = (
                    group_cols[0] if len(group_cols) == 1 else list(group_cols)
                )
                grouped = meta_str.groupby(group_by, sort=True, observed=True)
                group_codes = grouped.ngroup().to_numpy(dtype=np.int32)
                n_groups = int(group_codes.max()) + 1
                row_indices.append(group_codes + row_offset)
                col_indices.append(bottom_arange)
                level_id_parts.append(np.full(n_groups, level_id, dtype=np.int32))
                for key in grouped.groups.keys():
                    if len(group_cols) == 1:
                        series_id_parts.append(str(key))
                    else:
                        series_id_parts.append("|".join(str(part) for part in key))
                row_offset += n_groups

        all_rows = np.concatenate(row_indices)
        all_cols = np.concatenate(col_indices)
        ones = np.ones(len(all_rows), dtype=np.float64)
        self.agg_matrix = sparse.csr_matrix(
            (ones, (all_rows, all_cols)),
            shape=(row_offset, self.n_bottom),
        )
        self.level_ids = np.concatenate(level_id_parts)
        self.series_ids = series_id_parts
        self.n_agg_series = int(row_offset)
        self.n_levels = len(M5_HIERARCHY_LEVEL_COLS)
        self.level_masks: dict[int, np.ndarray] = {
            lvl: (self.level_ids == lvl) for lvl in range(1, self.n_levels + 1)
        }

    def compute_weights(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        window_days: int = M5_FORECAST_HORIZON,
    ) -> np.ndarray:
        """Tính vector trọng số 12 cấp chỉ từ `window_days` ngày cuối tập Train (`L2`).

        Tham số:
            train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
            train_prices_2d: Ma trận giá bán huấn luyện `(n_bottom, n_train)` (có thể chứa `NaN`
                ở ô chưa mở bán với `sales == 0`).
            window_days: Số ngày cuối tập Train dùng tính trọng số doanh thu đô-la.

        Trả về:
            Mảng trọng số 1D kích thước `(n_agg_series,)` có tổng bằng `1.0`.
        """
        window_days = validate_positive_int_config(window_days, "window_days")
        sales_arr = np.asarray(train_sales_2d)
        prices_arr = np.asarray(train_prices_2d)
        if sales_arr.ndim != 2 or prices_arr.ndim != 2:
            raise ValueError(
                "train_sales_2d and train_prices_2d must be 2D arrays; "
                f"got ndim={sales_arr.ndim} and {prices_arr.ndim}"
            )
        if sales_arr.shape != prices_arr.shape:
            raise ValueError(
                "train_sales_2d and train_prices_2d must have identical shape; "
                f"got {sales_arr.shape} vs {prices_arr.shape}"
            )
        if sales_arr.shape[0] != self.n_bottom or sales_arr.shape[1] < 1:
            raise ValueError(
                f"Expected shape ({self.n_bottom}, >=1), got {sales_arr.shape}"
            )

        w_days = min(int(window_days), int(sales_arr.shape[1]))
        sales_win = np.asarray(sales_arr[:, -w_days:], dtype=np.float64)
        prices_win = np.asarray(prices_arr[:, -w_days:], dtype=np.float64)

        if not np.isfinite(sales_win).all():
            raise ValueError("Train sales must be finite")
        if np.any(sales_win < 0.0):
            raise ValueError("Train sales must be non-negative")
        nan_price_mask = np.isnan(prices_win)
        if np.any(nan_price_mask & (sales_win > 0.0)):
            raise ValueError(
                "Positive train sales encountered with NaN sell_price in weight window"
            )
        if np.any(
            (~nan_price_mask)
            & (sales_win > 0.0)
            & ((~np.isfinite(prices_win)) | (prices_win <= 0.0))
        ):
            raise ValueError(
                "Positive train sales encountered with non-positive or non-finite sell_price "
                "in weight window"
            )
        safe_prices = np.where(nan_price_mask, 0.0, prices_win)
        if np.any(safe_prices < 0.0) or not np.isfinite(safe_prices).all():
            raise ValueError("Train prices must be finite and non-negative")

        bottom_dollars = np.sum(sales_win * safe_prices, axis=1, dtype=np.float64)
        agg_dollars = np.asarray(self.agg_matrix @ bottom_dollars, dtype=np.float64)

        level_target = 1.0 / float(self.n_levels)
        weights = np.empty(self.n_agg_series, dtype=np.float64)
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            lvl_dollars = agg_dollars[mask]
            total_dollar = float(np.sum(lvl_dollars))
            if total_dollar > 0.0:
                weights[mask] = (lvl_dollars / total_dollar) * level_target
            else:
                weights[mask] = level_target / float(len(lvl_dollars))
        return weights

    def compute_rmsse_denominators(
        self,
        train_sales_2d: np.ndarray,
        diff_chunk_size: int = 256,
    ) -> np.ndarray:
        """Tính mẫu số RMSSE chuẩn M5 cho toàn bộ `n_agg_series` theo khối cột ngày.

        Mỗi chuỗi sau cộng gộp chỉ bắt đầu tính sai phân bậc 1 kể từ ngày đầu tiên
        có doanh số dương `s` (`t = s + 1 .. T - 1`), giữ nguyên các số 0 sau `s`.
        Trả về `0.0` nếu chuỗi toàn số 0 hoặc không đủ sai phân sau `s`.
        """
        tr_sales = np.asarray(train_sales_2d, dtype=np.float64)
        if tr_sales.ndim != 2 or tr_sales.shape[0] != self.n_bottom or tr_sales.shape[1] < 2:
            raise ValueError(
                f"train_sales_2d must have shape ({self.n_bottom}, >=2); got {tr_sales.shape}"
            )
        if not np.isfinite(tr_sales).all():
            raise ValueError("train_sales_2d must be finite")
        if np.any(tr_sales < 0.0):
            raise ValueError("train_sales_2d must be non-negative")

        n_train = tr_sales.shape[1]
        first_nz = np.full(self.n_agg_series, n_train, dtype=np.int64)
        sum_sq_diff = np.zeros(self.n_agg_series, dtype=np.float64)
        step = max(1, int(diff_chunk_size))
        prev_col: np.ndarray | None = None

        for start in range(0, n_train, step):
            end = min(start + step, n_train)
            agg_chunk = np.asarray(self.agg_matrix @ tr_sales[:, start:end], dtype=np.float64)

            unresolved = first_nz == n_train
            if np.any(unresolved):
                nz_chunk = agg_chunk[unresolved] > 0.0
                has_nz = nz_chunk.any(axis=1)
                if np.any(has_nz):
                    unresolved_idx = np.flatnonzero(unresolved)
                    found_idx = unresolved_idx[has_nz]
                    first_nz[found_idx] = start + np.argmax(nz_chunk[has_nz], axis=1)

            if prev_col is None:
                if agg_chunk.shape[1] > 1:
                    agg_diff = agg_chunk[:, 1:] - agg_chunk[:, :-1]
                    t_indices = np.arange(1, end, dtype=np.int64)
                    active_mask = t_indices[None, :] > first_nz[:, None]
                    sum_sq_diff += np.sum(
                        np.where(active_mask, agg_diff * agg_diff, 0.0), axis=1
                    )
            else:
                agg_diff = np.empty_like(agg_chunk)
                agg_diff[:, 0] = agg_chunk[:, 0] - prev_col
                if agg_chunk.shape[1] > 1:
                    agg_diff[:, 1:] = agg_chunk[:, 1:] - agg_chunk[:, :-1]
                t_indices = np.arange(start, end, dtype=np.int64)
                active_mask = t_indices[None, :] > first_nz[:, None]
                sum_sq_diff += np.sum(
                    np.where(active_mask, agg_diff * agg_diff, 0.0), axis=1
                )

            prev_col = agg_chunk[:, -1].copy()

        active_diffs = np.maximum(0, (n_train - 1) - first_nz)
        return np.where(active_diffs > 0, sum_sq_diff / np.maximum(active_diffs, 1), 0.0)

    def evaluate_fold(
        self,
        train_sales_2d: np.ndarray,
        train_prices_2d: np.ndarray,
        val_true_2d: np.ndarray,
        val_pred_2d: np.ndarray,
        weight_window_days: int = M5_FORECAST_HORIZON,
        diff_chunk_size: int = 256,
    ) -> dict[str, Any]:
        """Đánh giá WRMSSE 12 cấp vector hóa cho 1 fold với mức RAM tối thiểu.

        Khớp công thức toán học của `evaluate_m5_hierarchy()` (sai số `<= 1e-9`), tính mẫu số
        RMSSE từ ngày bán dương đầu tiên của từng chuỗi sau cộng gộp và chia khối theo cột
        thời gian để tránh cấp phát ma trận `(42.840 × 1.885)` dày đặc trong RAM.

        Tham số:
            train_sales_2d: Ma trận doanh số Train `(n_bottom, n_train)` (`n_train >= 2`).
            train_prices_2d: Ma trận giá Train `(n_bottom, n_train)`.
            val_true_2d: Ma trận doanh số thực tế Val `(n_bottom, horizon)`.
            val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
            weight_window_days: Số ngày cuối Train dùng tính trọng số doanh thu (`L2`).
            diff_chunk_size: Kích thước khối cột ngày khi tính mẫu số sai phân RMSSE.

        Trả về:
            Từ điển gồm `wrmsse`, `level_wrmsse` (`1..12`), `n_series`, `rmsse_mean`.
        """
        tr_sales = np.asarray(train_sales_2d, dtype=np.float64)
        va_true = np.asarray(val_true_2d, dtype=np.float64)
        va_pred = np.asarray(val_pred_2d, dtype=np.float64)

        if tr_sales.ndim != 2 or tr_sales.shape[0] != self.n_bottom or tr_sales.shape[1] < 2:
            raise ValueError(
                f"train_sales_2d must have shape ({self.n_bottom}, >=2); got {tr_sales.shape}"
            )
        if va_true.ndim != 2 or va_pred.ndim != 2 or va_true.shape != va_pred.shape:
            raise ValueError("val_true_2d and val_pred_2d must be 2D arrays of identical shape")
        if va_true.shape[0] != self.n_bottom or va_true.shape[1] < 1:
            raise ValueError(
                f"val_true_2d must have shape ({self.n_bottom}, >=1); got {va_true.shape}"
            )
        if not (
            np.isfinite(tr_sales).all()
            and np.isfinite(va_true).all()
            and np.isfinite(va_pred).all()
        ):
            raise ValueError("Inputs to evaluate_fold must be finite")
        if np.any(tr_sales < 0.0) or np.any(va_true < 0.0):
            raise ValueError("train_sales_2d and val_true_2d must be non-negative")

        weights = self.compute_weights(
            train_sales_2d=tr_sales,
            train_prices_2d=train_prices_2d,
            window_days=weight_window_days,
        )

        # Tính mẫu số RMSSE chuẩn M5 theo khối cột ngày (giữ đỉnh RAM < 200 MB).
        denom = self.compute_rmsse_denominators(tr_sales, diff_chunk_size=diff_chunk_size)

        agg_true = np.asarray(self.agg_matrix @ va_true, dtype=np.float64)
        agg_pred = np.asarray(self.agg_matrix @ va_pred, dtype=np.float64)
        numer = np.mean((agg_true - agg_pred) ** 2, axis=1)

        # Áp dụng chính xác quy tắc mẫu số 0 giống `compute_rmsse()` trong `evaluate.py`.
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        rmsse_vals = np.where(
            (denom == 0.0) & (numer == 0.0),
            0.0,
            np.sqrt(numer / safe_denom),
        )

        total_wrmsse = compute_wrmsse(rmsse_vals, weights)
        level_wrmsse: dict[int, float] = {}
        for lvl in range(1, self.n_levels + 1):
            mask = self.level_masks[lvl]
            level_wrmsse[lvl] = float(np.sum(rmsse_vals[mask] * weights[mask]) * self.n_levels)

        return {
            "wrmsse": float(total_wrmsse),
            "level_wrmsse": level_wrmsse,
            "n_series": self.n_agg_series,
            "rmsse_mean": float(np.mean(rmsse_vals)),
        }


def evaluate_m5_hierarchy_matrix(
    metadata_df: pd.DataFrame,
    train_sales_2d: np.ndarray,
    train_prices_2d: np.ndarray,
    val_true_2d: np.ndarray,
    val_pred_2d: np.ndarray,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Hàm tiện ích đánh giá WRMSSE 12 cấp vector hóa trực tiếp từ ma trận 2D.

    Tham số:
        metadata_df: Bảng chứa 5 cột định danh phân cấp (`item_id..state_id`) khớp hàng ma trận.
        train_sales_2d: Ma trận doanh số huấn luyện `(n_bottom, n_train)`.
        train_prices_2d: Ma trận giá huấn luyện `(n_bottom, n_train)`.
        val_true_2d: Ma trận giá trị thực tế Val `(n_bottom, horizon)`.
        val_pred_2d: Ma trận dự báo Val `(n_bottom, horizon)`.
        weight_window_days: Số ngày cuối tập Train dùng tính trọng số (`L2`).

    Trả về:
        Từ điển kết quả gồm `wrmsse`, `level_wrmsse`, `n_series`, `rmsse_mean`.
    """
    evaluator = M5HierarchyMatrixEvaluator(metadata_df)
    return evaluator.evaluate_fold(
        train_sales_2d=train_sales_2d,
        train_prices_2d=train_prices_2d,
        val_true_2d=val_true_2d,
        val_pred_2d=val_pred_2d,
        weight_window_days=weight_window_days,
    )


def predict_seasonal_naive_matrix(
    train_sales_2d: np.ndarray,
    train_days: Sequence[int],
    val_days: Sequence[int],
    seasonality: int = 7,
    clip_min: float = 0.0,
) -> np.ndarray:
    """Dự báo Seasonal Naive vector hóa trên ma trận 2D `(n_series, n_train)`.

    Khớp hoàn toàn logic tra cứu `t - seasonality` và quay vòng cửa sổ cuối của
    `SeasonalNaiveBaseline` nhưng không dùng vòng lặp Python trên từng chuỗi SKU.

    Tham số:
        train_sales_2d: Ma trận doanh số Train `(n_series, n_train)` theo thứ tự `train_days`.
        train_days: Dãy chỉ số ngày `d_num` tăng dần tương ứng các cột của `train_sales_2d`.
        val_days: Dãy chỉ số ngày `d_num` cần dự báo.
        seasonality: Chu kỳ mùa vụ (mặc định `7`, hoặc `28` để tham chiếu).
        clip_min: Cận dưới cắt dự báo không âm (mặc định `0.0`).

    Trả về:
        Ma trận dự báo `float64` có shape `(n_series, len(val_days))`.
    """
    if seasonality < 1:
        raise ValueError(f"seasonality must be >= 1, got {seasonality}")
    sales_arr = np.asarray(train_sales_2d, dtype=np.float64)
    if sales_arr.ndim != 2 or sales_arr.shape[1] == 0:
        raise ValueError("train_sales_2d must be a non-empty 2D array")
    if not np.isfinite(sales_arr).all():
        raise ValueError("train_sales_2d must contain only finite values")

    tr_days = np.asarray(list(train_days), dtype=np.int64)
    va_days = np.asarray(list(val_days), dtype=np.int64)
    if len(tr_days) != sales_arr.shape[1]:
        raise ValueError(
            f"train_days length ({len(tr_days)}) != train_sales_2d columns ({sales_arr.shape[1]})"
        )
    if len(np.unique(tr_days)) != len(tr_days):
        raise ValueError("train_days must not contain duplicate day indices")
    if len(va_days) == 0:
        raise ValueError("val_days must not be empty")

    # Đảm bảo thứ tự thời gian ổn định bằng mergesort khi tính tra cứu ngày.
    order = np.argsort(tr_days, kind="mergesort")
    sorted_days = tr_days[order]
    sorted_sales = np.clip(sales_arr[:, order], clip_min, None)

    last_day = int(sorted_days[-1])
    day_to_col = {int(d): idx for idx, d in enumerate(sorted_days)}
    tail = sorted_sales[:, -seasonality:]
    tail_len = tail.shape[1]

    preds = np.empty((sorted_sales.shape[0], len(va_days)), dtype=np.float64)
    for col_out, t_val in enumerate(va_days):
        t_int = int(t_val)
        lag_day = t_int - seasonality
        if lag_day in day_to_col:
            preds[:, col_out] = sorted_sales[:, day_to_col[lag_day]]
        elif t_int > last_day:
            pos = (t_int - last_day - 1) % tail_len
            preds[:, col_out] = tail[:, pos]
        else:
            preds[:, col_out] = sorted_sales[:, -1]

    return np.clip(preds, clip_min, None)


def build_price_matrix(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    day_cols: Sequence[str],
) -> np.ndarray:
    """Dựng ma trận giá bán 2D `float32` kích thước `(n_series, n_days)` theo `(store, item, wk)`.

    Các ô trước tuần mở bán đầu tiên (chưa xuất hiện trong `sell_prices.csv`) giữ nguyên `NaN`
    để LightGBM xử lý tự nhiên mà không rò rỉ tương lai.

    Tham số:
        sales_val_df: Bảng doanh số rộng chứa `store_id` và `item_id`.
        calendar_df: Bảng lịch ánh xạ `d -> wm_yr_wk`.
        prices_df: Bảng giá bán lẻ đã cắt tại `valid_end_day <= 1913`.
        day_cols: Danh sách tên cột ngày `d_1..d_end` đã sắp tăng dần.

    Trả về:
        Ma trận `np.ndarray` kiểu `float32` có shape `(len(sales_val_df), len(day_cols))`.
    """
    n_series = len(sales_val_df)
    n_days = len(day_cols)
    if n_series == 0 or n_days == 0:
        raise ValueError("sales_val_df and day_cols must not be empty")

    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    missing_days = [col for col in day_cols if col not in cal_indexed.index]
    if missing_days:
        raise ValueError(f"Day column(s) missing from calendar_df['d']: {missing_days[:5]}")

    day_weeks = cal_indexed.loc[list(day_cols), "wm_yr_wk"].to_numpy(dtype=np.int64)
    uniq_weeks, week_inv = np.unique(day_weeks, return_inverse=True)

    wk_price = np.full((n_series, len(uniq_weeks)), np.nan, dtype=np.float32)
    validate_unique_price_keys(prices_df, context="build_price_matrix")
    if not prices_df.empty:
        # Sắp xếp tất định bằng mergesort trước khi điền ma trận tuần × chuỗi.
        prices_sorted = prices_df.sort_values(
            ["store_id", "item_id", "wm_yr_wk"],
            kind="mergesort",
        )
        key_index = pd.MultiIndex.from_arrays(
            [sales_val_df["store_id"].astype(str), sales_val_df["item_id"].astype(str)]
        )
        key_to_row = pd.Series(np.arange(n_series, dtype=np.int32), index=key_index)
        wk_to_col = pd.Series(np.arange(len(uniq_weeks), dtype=np.int32), index=uniq_weeks)

        p_keys = pd.MultiIndex.from_arrays(
            [prices_sorted["store_id"].astype(str), prices_sorted["item_id"].astype(str)]
        )
        p_rows = key_to_row.reindex(p_keys).to_numpy()
        p_cols = wk_to_col.reindex(prices_sorted["wm_yr_wk"].to_numpy(dtype=np.int64)).to_numpy()
        valid_mask = pd.notna(p_rows) & pd.notna(p_cols)
        if valid_mask.any():
            wk_price[
                p_rows[valid_mask].astype(np.int32),
                p_cols[valid_mask].astype(np.int32),
            ] = prices_sorted["sell_price"].to_numpy(dtype=np.float32)[valid_mask]

    return wk_price[:, week_inv]


class E01FeatureBuilder:
    """Bộ dựng ma trận đặc trưng `float32` gọn nhẹ cho Baseline Tầng 2 (`E01`).

    Tuân thủ nghiêm ngặt ranh giới `E01` của `docs/IMPLEMENTATION_PLAN.md` §4.3:
    chỉ gồm 5 định danh phân cấp tĩnh + 11 biến lịch cơ bản + 1 giá tuần gốc `sell_price`.
    Từ điển mã hóa chuỗi sự kiện (`event_*`) được `fit` nội bộ trên `train_days` của từng fold
    để chặn hoàn toàn rò rỉ `L1.2`.
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
    ) -> None:
        """Chuẩn bị trước các vector tĩnh và vector lịch đã căn khớp `day_cols`."""
        self.sales_val_df = sales_val_df
        self.calendar_df = calendar_df
        self.day_cols = list(day_cols)
        self.n_series = int(len(sales_val_df))
        self.n_days = int(len(day_cols))
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != "
                f"expected ({self.n_series}, {self.n_days})"
            )
        missing_static = [c for c in E01_STATIC_CATEGORICAL_COLS if c not in sales_val_df.columns]
        if missing_static:
            raise ValueError(f"Missing static categorical column(s): {missing_static}")
        if sales_val_df[list(E01_STATIC_CATEGORICAL_COLS)].isna().any().any():
            raise ValueError("sales_val_df contains null values in static categorical columns")

        # Mã hóa danh mục tĩnh theo thứ tự từ điển tăng dần để tất định tuyệt đối.
        self.static_codes: list[np.ndarray] = []
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.float32)
            self.static_codes.append(codes)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        missing_cal_days = [col for col in day_cols if col not in cal_indexed.index]
        if missing_cal_days:
            raise ValueError(
                f"Day column(s) missing from calendar_df['d']: {missing_cal_days[:5]}"
            )
        cal_sub = cal_indexed.loc[list(day_cols)]
        parsed_dates = pd.to_datetime(cal_sub["date"])
        self.wday = cal_sub["wday"].to_numpy(dtype=np.float32)
        self.month = cal_sub["month"].to_numpy(dtype=np.float32)
        self.year = cal_sub["year"].to_numpy(dtype=np.float32)
        self.mday = parsed_dates.dt.day.to_numpy(dtype=np.float32)
        self.snap_ca = cal_sub["snap_CA"].to_numpy(dtype=np.float32)
        self.snap_tx = cal_sub["snap_TX"].to_numpy(dtype=np.float32)
        self.snap_wi = cal_sub["snap_WI"].to_numpy(dtype=np.float32)

        self.raw_events: dict[str, np.ndarray] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            if ev_col in cal_sub.columns:
                raw_series = cal_sub[ev_col]
                filled_events = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled_events.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        self.event_vocabs_: dict[str, dict[str, float]] = {}

    def fit_fold_vocab(self, train_col_indices: np.ndarray) -> E01FeatureBuilder:
        """Học từ điển mã hóa cột sự kiện chỉ trên các ngày huấn luyện của fold (`L1.2`)."""
        self.event_vocabs_ = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            train_vals = self.raw_events[ev_col][train_col_indices]
            unique_events = sorted(set(train_vals.tolist()) | {"NONE"})
            # Quy ước "NONE" luôn mang mã 0.0; sự kiện chưa từng gặp ở Val cũng về 0.0.
            ordered = ["NONE"] + [v for v in unique_events if v != "NONE"]
            self.event_vocabs_[ev_col] = {val: float(idx) for idx, val in enumerate(ordered)}
        return self

    def _encode_event_col(self, ev_col: str, col_indices: np.ndarray) -> np.ndarray:
        """Ánh xạ chuỗi sự kiện trên `col_indices` sang mã số `float32` từ từ điển đã fit."""
        vocab = self.event_vocabs_[ev_col]
        vals = self.raw_events[ev_col][col_indices]
        return np.array([vocab.get(str(v), 0.0) for v in vals], dtype=np.float32)

    def build_matrix(
        self,
        day_col_indices: np.ndarray,
        series_indices: np.ndarray | None = None,
        zero_features: bool = False,
    ) -> np.ndarray:
        """Tạo ma trận đặc trưng 2D `float32` theo thứ tự ngày-ngoài / chuỗi-trong.

        Tham số:
            day_col_indices: Chỉ số cột ngày (0-based tương ứng `day_cols`).
            series_indices: Chỉ số hàng chuỗi tùy chọn (mặc định dùng toàn bộ chuỗi).
            zero_features: Nếu `True`, trả về ma trận toàn `0.0` cho Sanity Check #2.

        Trả về:
            Ma trận `float32` shape `(len(day_col_indices) * n_sel_series, 17)`.
        """
        day_idx = np.asarray(day_col_indices, dtype=np.int64)
        sel_series = (
            np.arange(self.n_series, dtype=np.int64)
            if series_indices is None
            else np.asarray(series_indices, dtype=np.int64)
        )
        n_d = len(day_idx)
        n_s = len(sel_series)
        n_features = len(E01_FEATURE_NAMES)

        if zero_features:
            return np.zeros((n_d * n_s, n_features), dtype=np.float32)

        if not self.event_vocabs_:
            raise RuntimeError("Call fit_fold_vocab() on train days before build_matrix()")

        X = np.empty((n_d * n_s, n_features), dtype=np.float32)
        for j, static_arr in enumerate(self.static_codes):
            X[:, j] = np.tile(static_arr[sel_series], n_d)

        cal_arrays = (
            self.wday[day_idx],
            self.month[day_idx],
            self.year[day_idx],
            self.mday[day_idx],
            self._encode_event_col("event_name_1", day_idx),
            self._encode_event_col("event_type_1", day_idx),
            self._encode_event_col("event_name_2", day_idx),
            self._encode_event_col("event_type_2", day_idx),
            self.snap_ca[day_idx],
            self.snap_tx[day_idx],
            self.snap_wi[day_idx],
        )
        for j, cal_arr in enumerate(cal_arrays, start=5):
            X[:, j] = np.repeat(cal_arr, n_s)

        # Lấy lát giá 2D rồi chuyển vị sang thứ tự ngày-ngoài / chuỗi-trong khớp với nhãn y.
        price_slice = self.price_mat[np.ix_(sel_series, day_idx)]
        X[:, 16] = price_slice.T.reshape(-1)
        return X


def log_experiment(
    record: ExperimentRecord,
    log_csv_path: Path,
    use_mlflow: bool = False,
    replace_existing: bool = False,
) -> Path:
    """Ghi một `ExperimentRecord` vào file CSV (nối thêm hoặc cập nhật theo `exp_id`).

    Tham số:
        record: Bản ghi kết quả thí nghiệm cần lưu.
        log_csv_path: Đường dẫn file nhật ký CSV (ví dụ `reports/experiments.csv`).
        use_mlflow: Nếu `True`, gửi thêm tham số và chỉ số đánh giá lên MLflow.
        replace_existing: Nếu `True`, thay thế bản ghi có cùng `exp_id` tại chỗ để đảm bảo
            tính lũy đẳng (idempotent) khi chạy lại pipeline mà vẫn giữ nguyên thứ tự các
            thí nghiệm khác. Mặc định `False` để tương thích ngược chế độ ghi nối.

    Trả về:
        Đường dẫn `Path` tới file CSV đã ghi.

    Ngoại lệ:
        ImportError: Khi `use_mlflow=True` nhưng môi trường chưa cài `mlflow`.
    """
    _validate_experiment_record(record)
    csv_path = Path(log_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    parsed = _read_experiments_csv_strict(csv_path)
    status = parsed["status"]
    if status in {"missing", "empty"}:
        out_records = [record]
    elif status == "ok" and not parsed["has_corrupt_rows"]:
        existing_records: list[ExperimentRecord] = list(parsed["records"])
        if replace_existing:
            first_pos = next(
                (idx for idx, r in enumerate(existing_records) if r.exp_id == record.exp_id),
                None,
            )
            if first_pos is not None:
                kept_after = [
                    r for r in existing_records[first_pos + 1 :] if r.exp_id != record.exp_id
                ]
                out_records = [*existing_records[:first_pos], record, *kept_after]
            else:
                out_records = [*existing_records, record]
        else:
            out_records = [*existing_records, record]
    else:
        raise CsvCorruptionError(
            f"Refusing to mutate corrupt experiments CSV at {csv_path} "
            f"(status={status}, has_corrupt_rows={parsed['has_corrupt_rows']}, "
            f"reason={parsed['reason']})."
        )

    out_df = _records_to_canonical_dataframe(out_records)
    _atomic_write_csv(csv_path, out_df)

    if use_mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "mlflow is required when use_mlflow=True; install mlflow or pass use_mlflow=False."
            ) from exc

        with mlflow.start_run(run_name=record.exp_id):
            mlflow.log_params(
                {
                    "exp_id": record.exp_id,
                    "model_name": record.model_name,
                    "hypothesis": record.hypothesis,
                    "decision": record.decision,
                }
            )
            mlflow_metrics: dict[str, float] = {
                "val_wrmsse_mean": float(record.val_wrmsse_mean),
                "val_wrmsse_std": float(record.val_wrmsse_std),
            }
            if record.train_time_sec is not None:
                mlflow_metrics["train_time_sec"] = float(record.train_time_sec)
            if record.peak_ram_mb is not None:
                mlflow_metrics["peak_ram_mb"] = float(record.peak_ram_mb)
            mlflow.log_metrics(mlflow_metrics)
    return csv_path


def _parse_valid_nonneg_float(val: Any) -> float | None:
    """Phân tích số thực hữu hạn `>= 0` (trả về `None` nếu thiếu, `bool`, `NaN`/`±Inf`, `< 0`)."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _parse_valid_pos_float(val: Any) -> float | None:
    """Phân tích số thực hữu hạn `> 0` (trả về `None` nếu thiếu, `bool`, `NaN`/`±Inf`, `<= 0`)."""
    fval = _parse_valid_nonneg_float(val)
    if fval is None or fval <= 0.0:
        return None
    return fval


_UNMEASURED_RESOURCE_HINTS: frozenset[str] = frozenset(
    {"unavailable", "partial_resumed", "not_measured"}
)
_VALID_RESOURCE_STATUS_STRINGS: frozenset[str] = frozenset(
    {"measured", "unavailable", "partial_resumed", "not_measured", "invalid"}
)


def _infer_expected_n_folds(
    meta: Mapping[str, Any],
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    expected_n_folds: int | None = None,
    candidate_ids: Sequence[str] | None = None,
) -> tuple[int | None, bool]:
    """Suy ra và kiểm tra nhất quán số fold kỳ vọng từ tham số hoặc metadata đã xác minh."""
    counts: list[int] = []
    if expected_n_folds is not None:
        if (
            isinstance(expected_n_folds, (bool, np.bool_))
            or not isinstance(expected_n_folds, (int, np.integer))
            or int(expected_n_folds) <= 0
        ):
            return None, True
        counts.append(int(expected_n_folds))

    def _collect_meta_fold_counts(m: Mapping[str, Any]) -> tuple[list[int], bool]:
        found: list[int] = []
        if "n_folds" in m and m.get("n_folds") is not None:
            nf_raw = m.get("n_folds")
            if (
                isinstance(nf_raw, (bool, np.bool_))
                or not isinstance(nf_raw, (int, np.integer))
                or int(nf_raw) <= 0
            ):
                return [], True
            found.append(int(nf_raw))
        for seq_k in (
            "fold_schedule",
            "fold_times_sec",
            "fold_wrmsse",
            "bottom_up_fold_wrmsse",
            "reconciliation_fold_wrmsse",
            "eligible_past_folds_per_fold",
        ):
            if seq_k in m and m.get(seq_k) is not None:
                seq_v = m.get(seq_k)
                if (
                    not isinstance(seq_v, Sequence)
                    or isinstance(seq_v, (str, bytes))
                    or len(seq_v) == 0
                ):
                    return [], True
                found.append(len(seq_v))
        if "fold_level_wrmsse" in m and m.get("fold_level_wrmsse") is not None:
            fl_v = m.get("fold_level_wrmsse")
            if not isinstance(fl_v, Mapping) or len(fl_v) == 0:
                return [], True
            found.append(len(fl_v))
        return found, False

    meta_counts, meta_bad = _collect_meta_fold_counts(meta)
    if meta_bad:
        return None, True
    counts.extend(meta_counts)
    if len(set(counts)) > 1:
        return None, True

    if not counts and ancestor_metas:
        check_ids = (
            [str(c) for c in candidate_ids if str(c) in ancestor_metas]
            if candidate_ids is not None
            else list(ancestor_metas.keys())
        )
        for aid in check_ids:
            am = ancestor_metas.get(aid)
            if not isinstance(am, Mapping):
                continue
            anc_counts, anc_bad = _collect_meta_fold_counts(am)
            if anc_bad:
                return None, True
            counts.extend(anc_counts)
        if len(set(counts)) > 1:
            return None, True

    return (counts[0] if counts else None), False


def _resolve_participating_dependencies(
    exp_id: str,
    meta: Mapping[str, Any],
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    configured_candidate_exp_ids: Sequence[str] | None = None,
    *,
    expected_n_folds: int | None = None,
) -> dict[str, Any]:
    """Phân giải thống nhất tập thí nghiệm phụ thuộc CV, phục vụ và toàn suite cho runtime & RAM."""
    eid = str(exp_id)

    def _cand_to_exp_id(cand_name: str) -> str:
        s = str(cand_name).strip()
        if not s:
            return ""
        if ancestor_metas and s in ancestor_metas:
            return s
        return s.split("_", 1)[0]

    participating_cv_ancestors: list[str] = []
    serving_consensus_ancestors: list[str] = []
    full_suite_candidates: list[str] = []
    dep_status = "ok"

    if eid == "E10":
        raw_cands = meta.get("candidate_names")
        cand_ids: list[str] = []
        if raw_cands is None:
            pass
        elif isinstance(raw_cands, Sequence) and not isinstance(raw_cands, (str, bytes)):
            for c in raw_cands:
                if not isinstance(c, str) or not c.strip():
                    dep_status = CheckStatus.INVALID.value
                    cand_ids.append("")
                else:
                    cid = _cand_to_exp_id(c)
                    if not cid:
                        dep_status = CheckStatus.INVALID.value
                    cand_ids.append(cid)
        else:
            dep_status = CheckStatus.INVALID.value

        eff_n_folds, fold_meta_invalid = _infer_expected_n_folds(
            meta,
            ancestor_metas=ancestor_metas,
            expected_n_folds=expected_n_folds,
            candidate_ids=[c for c in cand_ids if c],
        )
        if fold_meta_invalid:
            dep_status = CheckStatus.INVALID.value

        lofo_w = meta.get("lofo_weights_per_fold")
        if dep_status == "ok":
            if lofo_w is not None:
                if (
                    not isinstance(lofo_w, Sequence)
                    or isinstance(lofo_w, (str, bytes))
                    or len(lofo_w) == 0
                    or len(cand_ids) == 0
                    or (eff_n_folds is not None and len(lofo_w) != eff_n_folds)
                ):
                    dep_status = CheckStatus.INVALID.value
                else:
                    seen_cv: set[str] = set()
                    for w_vec in lofo_w:
                        if (
                            not isinstance(w_vec, Sequence)
                            or isinstance(w_vec, (str, bytes))
                            or len(w_vec) != len(cand_ids)
                        ):
                            dep_status = CheckStatus.INVALID.value
                            break
                        row_abs_sum = 0.0
                        non_self_abs_sum = 0.0
                        for k, cid in enumerate(cand_ids):
                            wk = w_vec[k]
                            if (
                                wk is None
                                or isinstance(wk, (bool, np.bool_))
                                or not isinstance(wk, (int, float, np.number))
                                or not math.isfinite(float(wk))
                            ):
                                dep_status = CheckStatus.INVALID.value
                                break
                            w_abs = abs(float(wk))
                            row_abs_sum += w_abs
                            if not cid or cid in {"E00", eid}:
                                continue
                            non_self_abs_sum += w_abs
                            if w_abs > 1e-12 and cid not in seen_cv:
                                seen_cv.add(cid)
                                participating_cv_ancestors.append(cid)
                        if dep_status != "ok":
                            break
                        if row_abs_sum <= 1e-12 or non_self_abs_sum <= 1e-12:
                            dep_status = CheckStatus.INVALID.value
                            break
                    if dep_status == "ok" and len(participating_cv_ancestors) == 0:
                        dep_status = CheckStatus.INVALID.value
            else:
                participating_cv_ancestors = list(
                    dict.fromkeys(c for c in cand_ids if c and c not in {"E00", eid})
                )
                if len(participating_cv_ancestors) == 0:
                    dep_status = CheckStatus.NOT_MEASURED.value

        cons_w = meta.get("consensus_weights")
        seen_srv: set[str] = set()
        if isinstance(cons_w, Mapping):
            for cname, wk in cons_w.items():
                if not isinstance(cname, str) or not cname.strip():
                    dep_status = CheckStatus.INVALID.value
                    continue
                cid = _cand_to_exp_id(cname)
                if not cid:
                    dep_status = CheckStatus.INVALID.value
                    continue
                if cid in {"E00", eid}:
                    continue
                if (
                    wk is not None
                    and not isinstance(wk, (bool, np.bool_))
                    and isinstance(wk, (int, float, np.number))
                    and math.isfinite(float(wk))
                    and abs(float(wk)) > 1e-6
                    and cid not in seen_srv
                ):
                    seen_srv.add(cid)
                    serving_consensus_ancestors.append(cid)
        elif isinstance(cons_w, Sequence) and not isinstance(cons_w, (str, bytes)):
            for k, cid in enumerate(cand_ids):
                if not cid or cid in {"E00", eid} or k >= len(cons_w):
                    continue
                wk = cons_w[k]
                if (
                    wk is not None
                    and not isinstance(wk, (bool, np.bool_))
                    and isinstance(wk, (int, float, np.number))
                    and math.isfinite(float(wk))
                    and abs(float(wk)) > 1e-6
                    and cid not in seen_srv
                ):
                    seen_srv.add(cid)
                    serving_consensus_ancestors.append(cid)

        src_full = (
            configured_candidate_exp_ids
            if configured_candidate_exp_ids is not None
            else cand_ids
        )
        full_suite_candidates = list(
            dict.fromkeys(
                str(c) for c in src_full if str(c).strip() and str(c) not in {"E00", eid}
            )
        )
    elif eid in {"E12", "E13"}:
        participating_cv_ancestors = ["E08"]
        serving_consensus_ancestors = ["E08"]
        src_full = (
            configured_candidate_exp_ids
            if configured_candidate_exp_ids is not None
            else ["E08"]
        )
        full_suite_candidates = list(
            dict.fromkeys(str(c) for c in src_full if str(c) not in {"E00", eid})
        )
    else:
        src_full = configured_candidate_exp_ids or []
        full_suite_candidates = list(
            dict.fromkeys(str(c) for c in src_full if str(c) not in {"E00", eid})
        )

    return {
        "participating_cv_ancestors": participating_cv_ancestors,
        "serving_consensus_ancestors": serving_consensus_ancestors,
        "full_suite_candidates": full_suite_candidates,
        "dep_status": dep_status,
    }


def compute_experiment_runtime_breakdown(
    exp_id: str,
    meta: Mapping[str, Any],
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    shared_prep_time_sec: float | None = None,
    shared_prep_warm: bool = False,
    configured_candidate_exp_ids: Sequence[str] | None = None,
    resource_metrics_origin: str | None = None,
    require_shared_prep: bool | None = None,
    required_oof_io_runtime_sec: float | None = None,
    require_oof_io: bool | None = None,
    expected_n_folds: int | None = None,
) -> dict[str, Any]:
    """Tính 4 chỉ số thời gian chạy theo DAG phụ thuộc (C07, không cộng trùng `shared_prep`)."""
    eid = str(exp_id)
    require_shared_prep_eff = (eid != "E00") if require_shared_prep is None else bool(
        require_shared_prep
    )
    require_oof_io_eff = (
        (eid in {"E10", "E12", "E13"})
        if require_oof_io is None
        else bool(require_oof_io)
    )

    def _extract_step_rt(m: Mapping[str, Any]) -> tuple[float | None, str]:
        raw_st = m.get("runtime_status")
        st_l = str(raw_st).strip().lower() if raw_st is not None else ""
        raw_rt = m.get("train_time_sec")
        if raw_rt is None and "train_time_sec" not in m and isinstance(
            m.get("runtime_breakdown"), Mapping
        ):
            raw_rt = m["runtime_breakdown"].get("measured_step_wall_clock_sec")
        if raw_rt is not None:
            parsed = _parse_valid_nonneg_float(raw_rt)
            if parsed is None:
                return None, CheckStatus.INVALID.value
            if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
                return None, CheckStatus.INVALID.value
            if st_l in _UNMEASURED_RESOURCE_HINTS:
                return None, CheckStatus.NOT_MEASURED.value
            return parsed, "measured"
        if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
            return None, CheckStatus.INVALID.value
        return None, CheckStatus.NOT_MEASURED.value

    def _extract_step_obs_rt(m: Mapping[str, Any]) -> tuple[float | None, bool]:
        vals: list[float] = []
        if (
            "observed_step_runtime_sec" in m
            and m.get("observed_step_runtime_sec") is not None
        ):
            v_top = _parse_valid_nonneg_float(m.get("observed_step_runtime_sec"))
            if v_top is None:
                return None, True
            vals.append(v_top)
        rb_m = m.get("runtime_breakdown")
        if (
            isinstance(rb_m, Mapping)
            and "observed_step_wall_clock_sec" in rb_m
            and rb_m.get("observed_step_wall_clock_sec") is not None
        ):
            v_rb = _parse_valid_nonneg_float(rb_m.get("observed_step_wall_clock_sec"))
            if v_rb is None:
                return None, True
            vals.append(v_rb)
        if vals:
            return float(max(vals)), False

        raw_st = m.get("runtime_status")
        st_l = str(raw_st).strip().lower() if raw_st is not None else ""
        if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
            return None, False
        raw_rt = m.get("train_time_sec")
        if raw_rt is None and "train_time_sec" not in m and isinstance(rb_m, Mapping):
            raw_rt = rb_m.get("measured_step_wall_clock_sec")
        if raw_rt is not None:
            parsed_rt = _parse_valid_nonneg_float(raw_rt)
            if parsed_rt is not None:
                return parsed_rt, False
        return None, False

    step_rt, step_st = _extract_step_rt(meta)
    step_obs_rt, step_obs_invalid = _extract_step_obs_rt(meta)
    if step_obs_invalid:
        step_st = CheckStatus.INVALID.value
        step_rt = None
    eff_step_obs_rt: float | None = (
        None
        if step_obs_invalid
        else (
            float(max(step_rt, step_obs_rt))
            if (step_rt is not None and step_st == "measured" and step_obs_rt is not None)
            else (
                step_rt
                if (step_rt is not None and step_st == "measured")
                else step_obs_rt
            )
        )
    )

    prep_sec: float | None = None
    prep_add = 0.0
    prep_valid = True
    prep_missing = False
    if shared_prep_time_sec is not None:
        parsed_prep = _parse_valid_nonneg_float(shared_prep_time_sec)
        if parsed_prep is None:
            prep_valid = False
        else:
            prep_sec = parsed_prep
            prep_add = parsed_prep
    elif require_shared_prep_eff:
        prep_missing = True

    io_sec: float | None = None
    io_obs: float | None = None
    io_add = 0.0
    io_valid = True
    io_missing = False
    if required_oof_io_runtime_sec is not None:
        parsed_io = _parse_valid_nonneg_float(required_oof_io_runtime_sec)
        if parsed_io is None:
            io_valid = False
        else:
            io_sec = parsed_io
            io_obs = parsed_io
            io_add = parsed_io
    else:
        has_top_io = "required_oof_io_runtime_sec" in meta
        top_io_raw = meta.get("required_oof_io_runtime_sec") if has_top_io else None
        rb_map = meta.get("runtime_breakdown")
        has_rb_io = (
            isinstance(rb_map, Mapping) and "required_oof_io_runtime_sec" in rb_map
        )
        rb_io_raw = rb_map.get("required_oof_io_runtime_sec") if has_rb_io else None

        top_io_val: float | None = None
        rb_io_val: float | None = None
        top_io_missing = False
        rb_io_missing = False
        if has_top_io:
            if top_io_raw is None:
                top_io_missing = True
            else:
                top_io_val = _parse_valid_nonneg_float(top_io_raw)
                if top_io_val is None:
                    io_valid = False
        if has_rb_io:
            if rb_io_raw is None:
                rb_io_missing = True
            else:
                rb_io_val = _parse_valid_nonneg_float(rb_io_raw)
                if rb_io_val is None:
                    io_valid = False

        valid_io_vals = [v for v in (top_io_val, rb_io_val) if v is not None]
        if valid_io_vals:
            io_obs = float(max(valid_io_vals))

        if not io_valid:
            pass
        elif top_io_missing or rb_io_missing:
            if require_oof_io_eff:
                io_missing = True
        elif top_io_val is not None and rb_io_val is not None:
            max_io_val = float(max(top_io_val, rb_io_val))
            io_sec = max_io_val
            io_add = max_io_val
        elif top_io_val is not None:
            io_sec = top_io_val
            io_add = top_io_val
        elif rb_io_val is not None:
            io_sec = rb_io_val
            io_add = rb_io_val
        elif require_oof_io_eff:
            io_missing = True

    deps = _resolve_participating_dependencies(
        eid,
        meta,
        ancestor_metas=ancestor_metas,
        configured_candidate_exp_ids=configured_candidate_exp_ids,
        expected_n_folds=expected_n_folds,
    )
    participating_cv_ancestors: list[str] = deps["participating_cv_ancestors"]
    serving_consensus_ancestors: list[str] = deps["serving_consensus_ancestors"]
    full_suite_candidates: list[str] = deps["full_suite_candidates"]
    dep_status: str = deps["dep_status"]

    def _sum_dag(
        anc_ids: Sequence[str], *, check_dep_status: bool = False
    ) -> tuple[float | None, float | None, str]:
        has_invalid = (
            (not prep_valid)
            or (not io_valid)
            or (step_st == CheckStatus.INVALID.value)
            or step_obs_invalid
            or (check_dep_status and dep_status == CheckStatus.INVALID.value)
        )
        has_unmeasured = (
            prep_missing
            or io_missing
            or (step_rt is None)
            or (step_st != "measured")
            or (check_dep_status and dep_status == CheckStatus.NOT_MEASURED.value)
        )
        observed_parts: list[float] = []
        if step_rt is not None and step_st == "measured":
            observed_parts.append(
                float(max(step_rt, step_obs_rt)) if step_obs_rt is not None else step_rt
            )
        elif not step_obs_invalid and step_obs_rt is not None:
            observed_parts.append(step_obs_rt)
        if prep_valid and not prep_missing and prep_sec is not None:
            observed_parts.append(prep_sec)
        if io_valid and io_sec is not None:
            observed_parts.append(io_sec)
        elif io_obs is not None:
            observed_parts.append(io_obs)

        total = (
            (step_rt if (step_rt is not None and step_st == "measured") else 0.0)
            + prep_add
            + io_add
        )
        seen: set[str] = set()
        for aid in anc_ids:
            if aid in {"E00", eid} or aid in seen:
                continue
            seen.add(aid)
            am = (ancestor_metas or {}).get(aid)
            if am is None:
                has_unmeasured = True
                continue
            a_rt, a_st = _extract_step_rt(am)
            a_obs_rt, a_obs_invalid = _extract_step_obs_rt(am)
            if a_obs_invalid or a_st == CheckStatus.INVALID.value:
                has_invalid = True
                if not a_obs_invalid and a_obs_rt is not None:
                    observed_parts.append(a_obs_rt)
            elif a_rt is None or a_st != "measured":
                has_unmeasured = True
                if a_obs_rt is not None:
                    observed_parts.append(a_obs_rt)
            else:
                total += a_rt
                observed_parts.append(
                    float(max(a_rt, a_obs_rt)) if a_obs_rt is not None else a_rt
                )
        observed_total = float(sum(observed_parts)) if observed_parts else None
        if has_invalid:
            return None, observed_total, CheckStatus.INVALID.value
        if has_unmeasured:
            return None, observed_total, CheckStatus.NOT_MEASURED.value
        return float(total), observed_total, "measured"

    cv_repro_rt, obs_cv_rt, cv_status = _sum_dag(
        participating_cv_ancestors, check_dep_status=True
    )
    serving_rt, _obs_srv_rt, _serving_status = _sum_dag(serving_consensus_ancestors)
    full_suite_rt, _obs_full_rt, _full_status = _sum_dag(full_suite_candidates)

    origin = resource_metrics_origin or str(
        meta.get("resource_metrics_origin") or "measured_in_run"
    )
    return {
        "measured_step_wall_clock_sec": step_rt,
        "observed_step_wall_clock_sec": eff_step_obs_rt,
        "cv_reproduction_runtime_sec": cv_repro_rt,
        "observed_cv_runtime_sec": obs_cv_rt,
        "serving_consensus_runtime_sec": serving_rt,
        "full_suite_candidates_runtime_sec": full_suite_rt,
        "shared_prep_warm": bool(shared_prep_warm),
        "shared_prep_time_sec": prep_sec,
        "prep_valid": bool(prep_valid and not prep_missing),
        "required_oof_io_runtime_sec": io_sec,
        "runtime_status": cv_status,
        "dependency_status": dep_status,
        "participating_cv_ancestors": participating_cv_ancestors,
        "serving_consensus_ancestors": serving_consensus_ancestors,
        "resource_metrics_origin": origin,
    }


def compute_experiment_ram_breakdown(
    exp_id: str,
    meta: Mapping[str, Any],
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    shared_prep_peak_ram_mb: float | None = None,
    shared_prep_ram_status: str | None = None,
    configured_candidate_exp_ids: Sequence[str] | None = None,
    resource_metrics_origin: str | None = None,
    require_shared_prep: bool | None = None,
    required_oof_io_peak_ram_mb: float | None = None,
    required_oof_io_ram_status: str | None = None,
    require_oof_io: bool | None = None,
    expected_n_folds: int | None = None,
) -> dict[str, Any]:
    """Tính đỉnh RAM tái lập CV tuần tự theo `max(...)` trên cùng DAG phụ thuộc (không cộng dồn)."""
    eid = str(exp_id)
    require_shared_prep_eff = (eid != "E00") if require_shared_prep is None else bool(
        require_shared_prep
    )
    require_oof_io_eff = (
        (eid in {"E10", "E12", "E13"})
        if require_oof_io is None
        else bool(require_oof_io)
    )

    def _extract_ram_val(
        raw_val: Any,
        raw_status: Any,
        *,
        required: bool,
    ) -> tuple[float | None, str, str]:
        st_l = str(raw_status).strip().lower() if raw_status is not None else ""
        if raw_val is not None:
            parsed = _parse_valid_pos_float(raw_val)
            if parsed is None:
                return None, CheckStatus.INVALID.value, "invalid"
            if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
                return None, CheckStatus.INVALID.value, "invalid"
            if st_l in _UNMEASURED_RESOURCE_HINTS:
                return None, CheckStatus.NOT_MEASURED.value, st_l
            return parsed, "measured", "measured"
        if not required and st_l in {"", "not_required"}:
            return None, "not_required", "not_required"
        if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
            return None, CheckStatus.INVALID.value, "invalid"
        if st_l in _UNMEASURED_RESOURCE_HINTS:
            return None, CheckStatus.NOT_MEASURED.value, st_l
        if required:
            return None, CheckStatus.NOT_MEASURED.value, "unavailable"
        return None, "not_required", "not_required"

    def _extract_step_ram(m: Mapping[str, Any]) -> tuple[float | None, str]:
        raw_ram = m.get("peak_ram_mb")
        if raw_ram is None and "peak_ram_mb" not in m and isinstance(
            m.get("ram_breakdown"), Mapping
        ):
            raw_ram = m["ram_breakdown"].get("step_peak_ram_mb")
        val, st, _ = _extract_ram_val(raw_ram, m.get("ram_status"), required=True)
        return val, st

    def _extract_step_obs_ram(m: Mapping[str, Any]) -> tuple[float | None, bool]:
        vals: list[float] = []
        if (
            "observed_step_peak_ram_mb" in m
            and m.get("observed_step_peak_ram_mb") is not None
        ):
            v_top = _parse_valid_pos_float(m.get("observed_step_peak_ram_mb"))
            if v_top is None:
                return None, True
            vals.append(v_top)
        rb_m = m.get("ram_breakdown")
        if (
            isinstance(rb_m, Mapping)
            and "observed_step_peak_ram_mb" in rb_m
            and rb_m.get("observed_step_peak_ram_mb") is not None
        ):
            v_rb = _parse_valid_pos_float(rb_m.get("observed_step_peak_ram_mb"))
            if v_rb is None:
                return None, True
            vals.append(v_rb)
        if vals:
            return float(max(vals)), False

        raw_st = m.get("ram_status")
        st_l = str(raw_st).strip().lower() if raw_st is not None else ""
        if st_l == "invalid" or (st_l and st_l not in _VALID_RESOURCE_STATUS_STRINGS):
            return None, False
        raw_ram = m.get("peak_ram_mb")
        if raw_ram is None and "peak_ram_mb" not in m and isinstance(rb_m, Mapping):
            raw_ram = rb_m.get("step_peak_ram_mb")
        if raw_ram is not None:
            parsed_ram = _parse_valid_pos_float(raw_ram)
            if parsed_ram is not None:
                return parsed_ram, False
        return None, False

    step_ram, step_st = _extract_step_ram(meta)
    step_obs_ram, step_obs_ram_invalid = _extract_step_obs_ram(meta)
    if step_obs_ram_invalid:
        step_st = CheckStatus.INVALID.value
        step_ram = None
    eff_step_obs_ram: float | None = (
        None
        if step_obs_ram_invalid
        else (
            float(max(step_ram, step_obs_ram))
            if (step_ram is not None and step_st == "measured" and step_obs_ram is not None)
            else (
                step_ram
                if (step_ram is not None and step_st == "measured")
                else step_obs_ram
            )
        )
    )
    prep_ram, prep_st, prep_raw_st = _extract_ram_val(
        shared_prep_peak_ram_mb,
        shared_prep_ram_status,
        required=require_shared_prep_eff,
    )

    io_obs_ram: float | None = None
    if (
        required_oof_io_peak_ram_mb is not None
        or required_oof_io_ram_status is not None
    ):
        io_ram, io_st, io_raw_st = _extract_ram_val(
            required_oof_io_peak_ram_mb,
            required_oof_io_ram_status,
            required=require_oof_io_eff,
        )
        io_obs_ram = io_ram
    else:
        has_top_io_ram = (
            "required_oof_io_peak_ram_mb" in meta
            or "required_oof_io_ram_status" in meta
        )
        ram_b_map = meta.get("ram_breakdown")
        has_rb_io_ram = isinstance(ram_b_map, Mapping) and (
            "required_oof_io_peak_ram_mb" in ram_b_map
            or "required_oof_io_ram_status" in ram_b_map
        )
        if not has_top_io_ram and not has_rb_io_ram:
            io_ram, io_st, io_raw_st = _extract_ram_val(
                None,
                None,
                required=require_oof_io_eff,
            )
        else:
            top_io_res = (
                _extract_ram_val(
                    meta.get("required_oof_io_peak_ram_mb"),
                    meta.get("required_oof_io_ram_status"),
                    required=require_oof_io_eff,
                )
                if has_top_io_ram
                else None
            )
            rb_io_res = (
                _extract_ram_val(
                    ram_b_map.get("required_oof_io_peak_ram_mb"),
                    ram_b_map.get("required_oof_io_ram_status"),
                    required=require_oof_io_eff,
                )
                if has_rb_io_ram and isinstance(ram_b_map, Mapping)
                else None
            )
            obs_io_candidates = [
                res[0]
                for res in (top_io_res, rb_io_res)
                if res is not None and res[0] is not None
            ]
            if obs_io_candidates:
                io_obs_ram = float(max(obs_io_candidates))
            if top_io_res is not None and rb_io_res is not None:
                if (
                    top_io_res[1] == CheckStatus.INVALID.value
                    or rb_io_res[1] == CheckStatus.INVALID.value
                ):
                    io_ram, io_st, io_raw_st = None, CheckStatus.INVALID.value, "invalid"
                elif (
                    top_io_res[1] == CheckStatus.NOT_MEASURED.value
                    or rb_io_res[1] == CheckStatus.NOT_MEASURED.value
                ):
                    raw_hint = (
                        top_io_res[2]
                        if top_io_res[1] == CheckStatus.NOT_MEASURED.value
                        else rb_io_res[2]
                    )
                    io_ram, io_st, io_raw_st = (
                        None,
                        CheckStatus.NOT_MEASURED.value,
                        raw_hint,
                    )
                elif top_io_res[0] is not None and rb_io_res[0] is not None:
                    io_ram = float(max(top_io_res[0], rb_io_res[0]))
                    io_st = "measured"
                    io_raw_st = "measured"
                else:
                    io_ram, io_st, io_raw_st = top_io_res
            else:
                chosen_io_res = top_io_res if top_io_res is not None else rb_io_res
                assert chosen_io_res is not None
                io_ram, io_st, io_raw_st = chosen_io_res

    deps = _resolve_participating_dependencies(
        eid,
        meta,
        ancestor_metas=ancestor_metas,
        configured_candidate_exp_ids=configured_candidate_exp_ids,
        expected_n_folds=expected_n_folds,
    )
    participating_cv_ancestors: list[str] = deps["participating_cv_ancestors"]
    serving_consensus_ancestors: list[str] = deps["serving_consensus_ancestors"]
    full_suite_candidates: list[str] = deps["full_suite_candidates"]
    dep_status: str = deps["dep_status"]

    def _max_dag(
        anc_ids: Sequence[str], *, check_dep_status: bool = False
    ) -> tuple[float | None, float | None, str]:
        has_invalid = (
            (prep_st == CheckStatus.INVALID.value)
            or (io_st == CheckStatus.INVALID.value)
            or (step_st == CheckStatus.INVALID.value)
            or step_obs_ram_invalid
            or (check_dep_status and dep_status == CheckStatus.INVALID.value)
        )
        has_unmeasured = (
            (prep_st == CheckStatus.NOT_MEASURED.value)
            or (io_st == CheckStatus.NOT_MEASURED.value)
            or (step_st != "measured")
            or (check_dep_status and dep_status == CheckStatus.NOT_MEASURED.value)
        )
        observed_peaks: list[float] = []
        if step_ram is not None and step_st == "measured":
            observed_peaks.append(
                float(max(step_ram, step_obs_ram)) if step_obs_ram is not None else step_ram
            )
        elif not step_obs_ram_invalid and step_obs_ram is not None:
            observed_peaks.append(step_obs_ram)
        if prep_ram is not None and prep_st == "measured":
            observed_peaks.append(prep_ram)
        if io_ram is not None and io_st == "measured":
            observed_peaks.append(io_ram)
        elif io_obs_ram is not None:
            observed_peaks.append(io_obs_ram)

        seen: set[str] = set()
        for aid in anc_ids:
            if aid in {"E00", eid} or aid in seen:
                continue
            seen.add(aid)
            am = (ancestor_metas or {}).get(aid)
            if am is None:
                has_unmeasured = True
                continue
            a_ram, a_st = _extract_step_ram(am)
            a_obs_ram, a_obs_ram_invalid = _extract_step_obs_ram(am)
            if a_obs_ram_invalid or a_st == CheckStatus.INVALID.value:
                has_invalid = True
                if not a_obs_ram_invalid and a_obs_ram is not None:
                    observed_peaks.append(a_obs_ram)
            elif a_ram is None or a_st != "measured":
                has_unmeasured = True
                if a_obs_ram is not None:
                    observed_peaks.append(a_obs_ram)
            else:
                observed_peaks.append(
                    float(max(a_ram, a_obs_ram)) if a_obs_ram is not None else a_ram
                )

        observed_max = float(max(observed_peaks)) if observed_peaks else None
        if has_invalid:
            return None, observed_max, CheckStatus.INVALID.value
        if has_unmeasured:
            return None, observed_max, CheckStatus.NOT_MEASURED.value
        if observed_max is None:
            return None, None, CheckStatus.NOT_MEASURED.value
        return observed_max, observed_max, "measured"

    cv_peak, obs_cv_peak, cv_ram_status = _max_dag(
        participating_cv_ancestors, check_dep_status=True
    )
    srv_peak, _obs_srv_peak, _srv_st = _max_dag(serving_consensus_ancestors)
    full_peak, _obs_full_peak, _full_st = _max_dag(full_suite_candidates)

    origin = resource_metrics_origin or str(
        meta.get("resource_metrics_origin") or "measured_in_run"
    )
    return {
        "step_peak_ram_mb": step_ram,
        "observed_step_peak_ram_mb": eff_step_obs_ram,
        "shared_prep_peak_ram_mb": prep_ram,
        "required_oof_io_peak_ram_mb": io_ram,
        "cv_reproduction_peak_ram_mb": cv_peak,
        "observed_cv_peak_ram_mb": obs_cv_peak,
        "serving_consensus_peak_ram_mb": srv_peak,
        "full_suite_candidates_peak_ram_mb": full_peak,
        "shared_prep_ram_status": prep_raw_st,
        "required_oof_io_ram_status": io_raw_st,
        "ram_status": cv_ram_status,
        "dependency_status": dep_status,
        "participating_cv_ancestors": participating_cv_ancestors,
        "serving_consensus_ancestors": serving_consensus_ancestors,
        "ram_unit": str(meta.get("ram_unit") or "MiB"),
        "ram_measurement_scope": str(
            meta.get("ram_measurement_scope") or "shared_process_tree_rss"
        ),
        "resource_metrics_origin": origin,
    }


def _validate_model_files_binding(
    raw_model_files: Sequence[Any],
    resolved_mfs: Sequence[Path],
    *,
    exp_id: str | None = None,
    fold_splits: Sequence[Mapping[str, Any]] | None = None,
    fold_ids: Sequence[int] | None = None,
) -> tuple[bool, str]:
    """Xác thực tính duy nhất đường dẫn, `fold_id` (đúng thứ tự) và `exp_id` trên `model_files`."""
    if len(raw_model_files) != len(resolved_mfs):
        return False, "model_files length mismatch against resolved paths"
    resolved_norm = [p.resolve() for p in resolved_mfs]
    if len(set(resolved_norm)) != len(resolved_norm):
        return False, "duplicate resolved model_files paths"
    if fold_splits is not None and len(resolved_mfs) != len(fold_splits):
        return (
            False,
            f"model_files length ({len(resolved_mfs)}) != fold_splits length ({len(fold_splits)})",
        )
    if fold_ids is not None and len(fold_ids) != len(resolved_mfs):
        return (
            False,
            f"model_files length ({len(resolved_mfs)}) != fold_ids length ({len(fold_ids)})",
        )

    expected_slug = _exp_id_slug(exp_id) if (exp_id is not None and str(exp_id).strip()) else None
    for idx, rmf in enumerate(resolved_mfs):
        if fold_splits is not None:
            expected_fid = int(fold_splits[idx].get("fold", idx))
        elif fold_ids is not None:
            expected_fid = int(fold_ids[idx])
        else:
            expected_fid = idx
        stem = rmf.stem
        if not re.search(rf"(?:^|_)fold_{expected_fid}(?:_|$)", stem):
            return False, f"model_file {rmf.name!r} does not match expected fold_{expected_fid}"
        if expected_slug is not None:
            m_exp = re.match(r"^(e\d+(?:-?[a-z]+)?)_", stem.lower())
            if m_exp is not None and _exp_id_slug(m_exp.group(1)) != expected_slug:
                return (
                    False,
                    f"model_file {rmf.name!r} exp_id prefix "
                    f"{m_exp.group(1)!r} != {expected_slug!r}",
                )
    return True, "ok"


def _build_experiment_record_from_meta(
    exp_id: str,
    data: Mapping[str, Any],
) -> ExperimentRecord:
    """Dựng `ExperimentRecord` từ metadata thí nghiệm đã xác minh để đồng bộ CSV."""
    raw_hyp = data.get("hypothesis")
    if isinstance(raw_hyp, str) and raw_hyp.strip():
        hypothesis = raw_hyp
    elif exp_id == "E00":
        seasonality = data.get("seasonality", 7)
        hypothesis = (
            f"San toi thieu Tier-1: lap chu ky {seasonality} ngay gan nhat "
            "(SeasonalNaiveBaseline tren 5 folds co dinh)"
        )
    elif exp_id == "E01":
        hypothesis = (
            "Baseline ML Tier-2 dau tien (LightGBM Tweedie p=1.1, dac trung tinh + "
            "lich + gia co ban nhan qua tren 5 folds co dinh)"
        )
    else:
        hypothesis = ""

    raw_ref_id = data.get("reference_exp_id")
    ref_exp_id = (
        str(raw_ref_id)
        if raw_ref_id is not None and str(raw_ref_id).strip()
        else None
    )
    raw_ref_w = data.get("reference_wrmsse")
    ref_wrmsse = (
        float(raw_ref_w) if is_valid_finite_nonneg_number(raw_ref_w) else None
    )
    raw_delta_w = data.get("delta_wrmsse")
    delta_wrmsse: float | None = None
    if (
        raw_delta_w is not None
        and not isinstance(raw_delta_w, (bool, np.bool_))
        and isinstance(raw_delta_w, (int, float, np.number))
        and np.isfinite(float(raw_delta_w))
    ):
        delta_wrmsse = float(raw_delta_w)

    raw_dec = str(data.get("decision", "baseline"))
    decision: Literal["keep", "discard", "baseline"] = (
        raw_dec if raw_dec in ("keep", "discard", "baseline") else "baseline"  # type: ignore[assignment]
    )

    rt_hint = (
        str(data.get("runtime_status", "")).strip().lower()
        if data.get("runtime_status") is not None
        else ""
    )
    train_time_sec: float | None = (
        None
        if rt_hint in {"unavailable", "partial_resumed", "not_measured", "invalid"}
        else _parse_valid_nonneg_float(data.get("train_time_sec"))
    )

    rm_hint = (
        str(data.get("ram_status", "")).strip().lower()
        if data.get("ram_status") is not None
        else ""
    )
    peak_ram_mb: float | None = (
        None
        if rm_hint in {"unavailable", "partial_resumed", "not_measured", "invalid"}
        else _parse_valid_pos_float(data.get("peak_ram_mb"))
    )

    return ExperimentRecord(
        exp_id=str(exp_id),
        hypothesis=hypothesis,
        model_name=str(data.get("model_name", "")),
        val_wrmsse_mean=float(data["val_wrmsse_mean"]),
        val_wrmsse_std=float(data.get("val_wrmsse_std", 0.0)),
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=str(data.get("notes", "")),
        reference_exp_id=ref_exp_id,
        reference_wrmsse=ref_wrmsse,
        delta_wrmsse=delta_wrmsse,
    )


def _csv_row_matches_record(csv_path: Path, record: ExperimentRecord) -> bool:
    """Kiểm tra `csv_path` hợp lệ chuẩn 12 cột và có đúng 1 dòng khớp `record`."""
    parsed = _read_experiments_csv_strict(csv_path)
    if (
        parsed["status"] != "ok"
        or parsed["has_corrupt_rows"]
        or parsed["has_duplicate_ids"]
    ):
        return False
    matches = [r for r in parsed["records"] if r.exp_id == record.exp_id]
    if len(matches) != 1:
        return False
    return _experiment_records_equal(matches[0], record)


def _resolve_stage3_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình nền `base` + `cv_temporal` + `baseline` rồi ghi đè `config` truyền vào."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml"),
        override=config,
    )


def _validate_lgb_subsample(val: Any, name: str) -> float:
    """Xác thực `subsample`/`bagging_fraction` là số thực hữu hạn trong `(0, 1]`, từ chối `bool`."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number in (0, 1], got bool {val!r}")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"{name} must be a finite number in (0, 1], got {type(val).__name__} {val!r}"
        )
    v = float(val)
    if not np.isfinite(v) or v <= 0.0 or v > 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1], got {val!r}")
    return v


def _validate_lgb_bagging_freq(val: Any, name: str) -> int:
    """Xác thực `subsample_freq`/`bagging_freq` là số nguyên >= 0, từ chối `bool`/phân số/NaN."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer, got bool {val!r}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        max_exact_float_int = float(1 << 53)
        if not np.isfinite(fv) or fv != float(np.floor(fv)) or abs(fv) > max_exact_float_int:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        iv = int(fv)
    else:
        raise ValueError(f"{name} must be a non-negative integer, got {type(val).__name__} {val!r}")
    if iv < 0:
        raise ValueError(f"{name} must be a non-negative integer (>= 0), got {val!r}")
    if iv > 2_147_483_647:
        raise ValueError(
            f"{name} must be <= 2147483647 (signed int32 max), got {val!r}"
        )
    return iv


def _validate_optional_mapping(raw: Any, name: str) -> dict[str, Any]:
    """Xác thực cấu hình ánh xạ tùy chọn (`None` -> `{}`, từ chối mọi kiểu phi-Mapping)."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{name} must be a mapping or null, got {type(raw).__name__} {raw!r}"
        )
    return dict(raw)


def _resolve_cv_embargo_days(cfg: Mapping[str, Any]) -> int:
    """Xác thực `cv.embargo_days` theo chính sách HYBRID (thiếu -> 0, null -> ValueError)."""
    cv_cfg = _validate_optional_mapping(cfg.get("cv"), "cv")
    if "embargo_days" not in cv_cfg:
        return 0
    return validate_nonneg_int_config(cv_cfg["embargo_days"], "cv.embargo_days")


def _normalize_stage4_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa và xác thực sớm các nhánh `cv` và `stage4` theo chính sách HYBRID."""
    norm_cfg = dict(cfg)
    cv_cfg = _validate_optional_mapping(norm_cfg.get("cv"), "cv")
    _resolve_cv_embargo_days({"cv": cv_cfg})
    if "weight_window_days" in cv_cfg:
        validate_positive_int_config(cv_cfg["weight_window_days"], "cv.weight_window_days")
    norm_cfg["cv"] = cv_cfg

    s4_cfg = _validate_optional_mapping(norm_cfg.get("stage4"), "stage4")
    for sec_key in (
        "features",
        "downstream_features",
        "downstream_loss",
        "lgbm_ablation",
        "catboost",
        "xgboost",
        "ensemble",
    ):
        if sec_key in s4_cfg:
            s4_cfg[sec_key] = _validate_optional_mapping(
                s4_cfg.get(sec_key), f"stage4.{sec_key}"
            )
    if "downstream_features" in s4_cfg:
        df_cfg = s4_cfg["downstream_features"]
        unknown_df_keys = sorted(set(df_cfg.keys()) - {"use_loo_te"})
        if unknown_df_keys:
            raise ValueError(
                "Unknown key(s) in stage4.downstream_features: "
                f"{unknown_df_keys}; allowed keys: ['use_loo_te']"
            )
        if "use_loo_te" in df_cfg:
            raw_use_loo_te = df_cfg["use_loo_te"]
            if type(raw_use_loo_te) is not bool:
                raise ValueError(
                    "stage4.downstream_features.use_loo_te must be a real bool, "
                    f"got {type(raw_use_loo_te).__name__} {raw_use_loo_te!r}"
                )
    if "e11_e13" in s4_cfg:
        e11_e13_cfg = _validate_optional_mapping(s4_cfg.get("e11_e13"), "stage4.e11_e13")
        for sub_key in ("l9_dataset", "l9_lgbm", "e13_mlp"):
            if sub_key in e11_e13_cfg:
                e11_e13_cfg[sub_key] = _validate_optional_mapping(
                    e11_e13_cfg.get(sub_key), f"stage4.e11_e13.{sub_key}"
                )
        s4_cfg["e11_e13"] = e11_e13_cfg
    if "optuna" in s4_cfg:
        opt_cfg = _validate_optional_mapping(s4_cfg.get("optuna"), "stage4.optuna")
        if "space" in opt_cfg:
            space_cfg = _validate_optional_mapping(
                opt_cfg.get("space"), "stage4.optuna.space"
            )
            if space_cfg:
                opt_cfg["space"] = space_cfg
            else:
                opt_cfg.pop("space", None)
        s4_cfg["optuna"] = opt_cfg
    norm_cfg["stage4"] = s4_cfg
    return norm_cfg


def _resolve_lgb_bagging_params(lgb_cfg: Mapping[str, Any]) -> tuple[float, int]:
    """Chuẩn hóa cặp `(subsample, subsample_freq)` và xác thực chặt miền/kiểu & mâu thuẫn alias."""
    has_sub = "subsample" in lgb_cfg and lgb_cfg["subsample"] is not None
    has_bf = "bagging_fraction" in lgb_cfg and lgb_cfg["bagging_fraction"] is not None
    if has_sub and has_bf:
        sub_v = _validate_lgb_subsample(lgb_cfg["subsample"], "subsample")
        bf_v = _validate_lgb_subsample(lgb_cfg["bagging_fraction"], "bagging_fraction")
        if abs(sub_v - bf_v) > 1e-12:
            raise ValueError(
                f"Conflicting LightGBM row-subsampling aliases: "
                f"subsample={sub_v} vs bagging_fraction={bf_v}"
            )
        subsample = sub_v
    elif has_sub:
        subsample = _validate_lgb_subsample(lgb_cfg["subsample"], "subsample")
    elif has_bf:
        subsample = _validate_lgb_subsample(lgb_cfg["bagging_fraction"], "bagging_fraction")
    else:
        subsample = 0.8

    has_sf = "subsample_freq" in lgb_cfg and lgb_cfg["subsample_freq"] is not None
    has_freq = "bagging_freq" in lgb_cfg and lgb_cfg["bagging_freq"] is not None
    if has_sf and has_freq:
        sf_v = _validate_lgb_bagging_freq(lgb_cfg["subsample_freq"], "subsample_freq")
        freq_v = _validate_lgb_bagging_freq(lgb_cfg["bagging_freq"], "bagging_freq")
        if sf_v != freq_v:
            raise ValueError(
                f"Conflicting LightGBM bagging-frequency aliases: "
                f"subsample_freq={sf_v} vs bagging_freq={freq_v}"
            )
        subsample_freq = sf_v
    elif has_sf:
        subsample_freq = _validate_lgb_bagging_freq(lgb_cfg["subsample_freq"], "subsample_freq")
    elif has_freq:
        subsample_freq = _validate_lgb_bagging_freq(lgb_cfg["bagging_freq"], "bagging_freq")
    else:
        # Mặc định kích hoạt bagging mỗi vòng khi subsample < 1.0, tắt khi subsample == 1.0.
        subsample_freq = 1 if subsample < 1.0 else 0

    # Trong LightGBM, khi subsample == 1.0 (100% số hàng) việc lấy mẫu hàng không hoạt động;
    # chuẩn hóa subsample_freq = 0 sau khi đã xác thực miền và kiểm tra xung đột alias.
    if subsample >= 1.0:
        subsample_freq = 0

    return subsample, subsample_freq


def _canonicalize_lgb_bagging_cfg(lgb_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Xác thực và chuẩn hóa alias bagging trong bản sao từ điển cấu hình LightGBM."""
    canon = _validate_optional_mapping(lgb_cfg, "lgb_cfg")
    sub, sf = _resolve_lgb_bagging_params(canon)
    canon.pop("bagging_fraction", None)
    canon.pop("bagging_freq", None)
    canon["subsample"] = sub
    canon["subsample_freq"] = sf
    return canon


def _validate_optuna_bagging_space(
    opt_cfg: Any,
    base_lgb_params: Mapping[str, Any] | None,
) -> tuple[float, float, list[int]]:
    """Xác thực `base_lgb_params` và không gian `subsample`/`subsample_freq` cho Optuna."""
    base_map = _validate_optional_mapping(base_lgb_params, "base_lgb_params")
    _resolve_lgb_bagging_params(base_map)
    opt_map = _validate_optional_mapping(opt_cfg, "stage4.optuna")
    space = _validate_optional_mapping(opt_map.get("space"), "stage4.optuna.space")

    raw_sub = space["subsample"] if "subsample" in space else (0.65, 0.95)
    if isinstance(raw_sub, (str, bytes, bytearray)) or not isinstance(raw_sub, Sequence):
        raise ValueError(
            "stage4.optuna.space.subsample must be a 2-element sequence [lo, hi], "
            f"got {type(raw_sub).__name__} {raw_sub!r}"
        )
    if len(raw_sub) != 2:
        raise ValueError(
            "stage4.optuna.space.subsample must have length 2 [lo, hi], "
            f"got length {len(raw_sub)}: {raw_sub!r}"
        )
    ss_lo = _validate_lgb_subsample(raw_sub[0], "stage4.optuna.space.subsample[0]")
    ss_hi = _validate_lgb_subsample(raw_sub[1], "stage4.optuna.space.subsample[1]")
    if ss_lo > ss_hi:
        raise ValueError(
            f"stage4.optuna.space.subsample lower bound ({ss_lo}) > upper bound ({ss_hi})"
        )

    raw_sf = space["subsample_freq"] if "subsample_freq" in space else [0, 1]
    if isinstance(raw_sf, (str, bytes, bytearray)) or not isinstance(raw_sf, Sequence):
        raise ValueError(
            "stage4.optuna.space.subsample_freq must be a non-empty sequence of integers, "
            f"got {type(raw_sf).__name__} {raw_sf!r}"
        )
    sf_choices = [
        _validate_lgb_bagging_freq(v, "stage4.optuna.space.subsample_freq") for v in raw_sf
    ]
    if len(sf_choices) == 0:
        raise ValueError("stage4.optuna.space.subsample_freq must be non-empty")
    return ss_lo, ss_hi, sf_choices


def _build_lgb_train_params(lgb_cfg: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
    """Chuẩn hóa từ điển tham số LightGBM tất định từ `configs/baseline.yaml`."""
    n_estimators = int(lgb_cfg.get("n_estimators", 1000))
    early_stopping_rounds = int(lgb_cfg.get("early_stopping_rounds", 50))
    subsample, subsample_freq = _resolve_lgb_bagging_params(lgb_cfg)
    params: dict[str, Any] = {
        "objective": str(lgb_cfg.get("objective", "tweedie")),
        "tweedie_variance_power": float(lgb_cfg.get("tweedie_variance_power", 1.1)),
        "metric": str(lgb_cfg.get("metric", "rmse")),
        "learning_rate": float(lgb_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_cfg.get("num_leaves", 63)),
        "min_child_samples": int(lgb_cfg.get("min_child_samples", 50)),
        "subsample": subsample,
        "subsample_freq": subsample_freq,
        "colsample_bytree": float(lgb_cfg.get("colsample_bytree", 0.8)),
        "random_state": int(lgb_cfg.get("random_state", DEFAULT_SEED)),
        "data_random_seed": int(lgb_cfg.get("data_random_seed", DEFAULT_SEED)),
        "feature_fraction_seed": int(lgb_cfg.get("feature_fraction_seed", DEFAULT_SEED)),
        "bagging_seed": int(lgb_cfg.get("bagging_seed", DEFAULT_SEED)),
        "deterministic": bool(lgb_cfg.get("deterministic", True)),
        "force_col_wise": bool(lgb_cfg.get("force_col_wise", True)),
        "n_jobs": int(lgb_cfg.get("n_jobs", -1)),
        "verbose": -1,
    }
    return params, n_estimators, early_stopping_rounds


def _extract_fold_splits(
    folds_df: pd.DataFrame,
    day_to_col_idx: dict[int, int],
) -> list[dict[str, Any]]:
    """Tách danh sách chỉ số ngày train/val đã sắp xếp tăng dần cho từng fold."""
    splits: list[dict[str, Any]] = []
    for fold_id, sub in folds_df.groupby("fold", sort=True):
        train_days = np.sort(
            sub.loc[sub["split"] == "train", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        val_days = np.sort(
            sub.loc[sub["split"] == "val", "d_num"].to_numpy(dtype=np.int64),
            kind="mergesort",
        )
        missing_days = [
            int(d)
            for d in np.concatenate([train_days, val_days])
            if int(d) not in day_to_col_idx
        ]
        if missing_days:
            raise ValueError(
                f"Fold {int(fold_id)} references day index(es) missing from sales table: "
                f"{missing_days[:5]}"
            )
        tr_idx = np.array([day_to_col_idx[int(d)] for d in train_days], dtype=np.int64)
        va_idx = np.array([day_to_col_idx[int(d)] for d in val_days], dtype=np.int64)
        splits.append(
            {
                "fold": int(fold_id),
                "train_days": train_days,
                "val_days": val_days,
                "train_idx": tr_idx,
                "val_idx": va_idx,
            }
        )
    return splits


def _compute_e00_fit_context_sha256(
    *,
    sku_order_sha256: str,
    hierarchy_sha256: str,
    sales_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    seasonality: int,
    clip_min: float,
) -> tuple[list[dict[str, Any]], str]:
    """Tính `fold_schedule` & `fit_context_sha256` E00 độc lập (kể cả khi thiếu evaluator)."""
    fold_schedule: list[dict[str, Any]] = []
    fit_folds: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        tr_days = [int(d) for d in sp.get("train_days", tr_idx + 1)]
        va_days = [int(d) for d in sp.get("val_days", va_idx + 1)]
        sched = {
            "fold": int(sp["fold"]),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "train_start_idx": int(tr_idx[0]),
            "train_end_idx": int(tr_idx[-1]),
            "val_start_idx": int(va_idx[0]),
            "val_end_idx": int(va_idx[-1]),
            "train_start_day": int(tr_days[0]),
            "train_end_day": int(tr_days[-1]),
            "val_start_day": int(va_days[0]),
            "val_end_day": int(va_days[-1]),
        }
        fold_schedule.append(sched)
        fit_folds.append(
            {
                "schedule": sched,
                "train_sales_sha256": _hash_2d_cols_sha256(sales_mat, tr_idx),
            }
        )
    fit_sha = hash_canonical_json(
        {
            "version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": "E00",
            "seasonality": int(seasonality),
            "clip_min": float(clip_min),
            "sku_order_sha256": str(sku_order_sha256),
            "hierarchy_sha256": str(hierarchy_sha256),
            "folds": fit_folds,
        }
    )
    return fold_schedule, fit_sha


def _compute_e00_context_fingerprints(
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    *,
    seasonality: int,
    clip_min: float,
    weight_window_days: int,
) -> dict[str, Any]:
    """PT02-L3-01: Tính dấu vân tay ngữ cảnh fit/eval cho E00 (fit KHÔNG chứa nhãn outer val)."""
    fold_schedule: list[dict[str, Any]] = []
    fit_folds: list[dict[str, Any]] = []
    eval_folds: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        tr_days = [int(d) for d in sp.get("train_days", tr_idx + 1)]
        va_days = [int(d) for d in sp.get("val_days", va_idx + 1)]
        sched = {
            "fold": int(sp["fold"]),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "train_start_idx": int(tr_idx[0]),
            "train_end_idx": int(tr_idx[-1]),
            "val_start_idx": int(va_idx[0]),
            "val_end_idx": int(va_idx[-1]),
            "train_start_day": int(tr_days[0]),
            "train_end_day": int(tr_days[-1]),
            "val_start_day": int(va_days[0]),
            "val_end_day": int(va_days[-1]),
        }
        fold_schedule.append(sched)
        tr_sales_sha = _hash_2d_cols_sha256(sales_mat, tr_idx)
        fit_folds.append(
            {
                "schedule": sched,
                "train_sales_sha256": tr_sales_sha,
            }
        )
        eval_folds.append(
            {
                "schedule": sched,
                "train_sales_sha256": tr_sales_sha,
                "train_price_sha256": _hash_2d_cols_sha256(price_mat, tr_idx),
                "val_sales_sha256": _hash_2d_cols_sha256(sales_mat, va_idx),
            }
        )
    fit_sha = hash_canonical_json(
        {
            "version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": "E00",
            "seasonality": int(seasonality),
            "clip_min": float(clip_min),
            "sku_order_sha256": evaluator.sku_order_sha256,
            "hierarchy_sha256": evaluator.hierarchy_sha256,
            "folds": fit_folds,
        }
    )
    eval_sha = hash_canonical_json(
        {
            "version": CONTEXT_FINGERPRINT_VERSION,
            "exp_id": "E00",
            "metric_version": WRMSSE_METRIC_VERSION,
            "weight_window_days": int(weight_window_days),
            "sku_order_sha256": evaluator.sku_order_sha256,
            "hierarchy_sha256": evaluator.hierarchy_sha256,
            "folds": eval_folds,
        }
    )
    return {
        "fold_schedule": fold_schedule,
        "fit_context_sha256": fit_sha,
        "eval_context_sha256": eval_sha,
    }


def _format_e01_notes(
    params: Mapping[str, Any],
    *,
    n_estimators: Any,
    fold_best_iterations: Any,
    fold_wrmsse: Sequence[float],
    runtime_profile: str | None = None,
    max_ram_mb_cfg: float | None = None,
    ref_exp_id: str | None = None,
    ref_wrmsse: float | None = None,
    delta_wrmsse: float | None = None,
) -> str:
    """Định dạng chuỗi ghi chú E01 phản ánh đúng `objective` thực tế và đối chứng E00 hiện hành."""
    obj = str(params.get("objective", "tweedie"))
    if obj == "tweedie":
        loss_tag = f"Tweedie p={params.get('tweedie_variance_power', 1.1)}"
    else:
        loss_tag = f"objective={obj}"
    parts = [
        f"Tier-2 End-to-End Baseline ({loss_tag}",
        "17 static+cal+price features",
        f"n_est={n_estimators}",
        f"best_iters={fold_best_iterations}",
    ]
    if runtime_profile is not None:
        parts.append(f"profile={runtime_profile}")
    if max_ram_mb_cfg is not None:
        parts.append(f"max_ram_cfg={max_ram_mb_cfg:.0f}MB")
    if (
        ref_exp_id is not None
        and ref_wrmsse is not None
        and delta_wrmsse is not None
        and np.isfinite(float(ref_wrmsse))
        and np.isfinite(float(delta_wrmsse))
    ):
        parts.append(f"ref={ref_exp_id}({float(ref_wrmsse):.6f})")
        parts.append(f"delta={float(delta_wrmsse):+.6f}")
    else:
        parts.append("ref=none (baseline)")
    parts.append(f"folds={[round(float(v), 4) for v in fold_wrmsse]})")
    return ", ".join(parts)


def run_e00_seasonal_naive(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    log_to_csv: bool = True,
    *,
    shared_prep_time_sec: float | None = None,
    shared_prep_peak_ram_mb: float | None = None,
    shared_prep_ram_status: str | None = None,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 1 (`E00` — `SeasonalNaiveBaseline`) trên đủ 5 folds.

    Chạy phiên bản chính `seasonality=7` và phiên bản tham chiếu `fallback_seasonality=28`,
    lưu mảng dự đoán OOF + metadata vào `models/` và ghi log `E00` (`decision="baseline"`).
    """
    t1_cfg = cfg.get("baseline", {}).get("tier1_seasonal_naive", {})
    seasonality = validate_positive_int_config(t1_cfg.get("seasonality", 7), "seasonality")
    fallback_seasonality = validate_positive_int_config(
        t1_cfg.get("fallback_seasonality", 28), "fallback_seasonality"
    )
    clip_min = float(t1_cfg.get("clip_min", 0.0))
    cv_cfg = _validate_optional_mapping(cfg.get("cv"), "cv")
    _resolve_cv_embargo_days({"cv": cv_cfg})
    weight_window_days = validate_positive_int_config(
        cv_cfg.get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_primary = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_train_means: list[float] = []
    oof_fallback = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fallback_fold_wrmsse: list[float] = []

    try:
        for f_pos, split in enumerate(fold_splits):
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            tr_sales = sales_mat[:, tr_idx]
            tr_prices = price_mat[:, tr_idx]
            va_true = sales_mat[:, va_idx]

            pred_mat = predict_seasonal_naive_matrix(
                train_sales_2d=tr_sales,
                train_days=split["train_days"],
                val_days=split["val_days"],
                seasonality=seasonality,
                clip_min=clip_min,
            )
            oof_primary[f_pos] = pred_mat.astype(np.float32)
            eval_res = evaluator.evaluate_fold(
                train_sales_2d=tr_sales,
                train_prices_2d=tr_prices,
                val_true_2d=va_true,
                val_pred_2d=pred_mat,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(eval_res["wrmsse"]))
            fold_level_wrmsse[int(split["fold"])] = eval_res["level_wrmsse"]
            fold_train_means.append(float(np.mean(tr_sales)))
            ram_tracker.sample()

        train_time_sec = float(time.perf_counter() - t_start)

        # Chạy thêm tham chiếu seasonality=28 (tách riêng `fallback_time_sec`, không gộp vào s=7).
        t_fb_start = time.perf_counter()
        for f_pos, split in enumerate(fold_splits):
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            pred_fb = predict_seasonal_naive_matrix(
                train_sales_2d=sales_mat[:, tr_idx],
                train_days=split["train_days"],
                val_days=split["val_days"],
                seasonality=fallback_seasonality,
                clip_min=clip_min,
            )
            oof_fallback[f_pos] = pred_fb.astype(np.float32)
            fb_eval = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, tr_idx],
                train_prices_2d=price_mat[:, tr_idx],
                val_true_2d=sales_mat[:, va_idx],
                val_pred_2d=pred_fb,
                weight_window_days=weight_window_days,
            )
            fallback_fold_wrmsse.append(float(fb_eval["wrmsse"]))
            ram_tracker.sample()
        fallback_time_sec = float(time.perf_counter() - t_fb_start)
    finally:
        ram_tracker.stop()

    if not fold_wrmsse:
        raise ValueError("[E00] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[E00] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    fb_mean = float(np.mean(fallback_fold_wrmsse))
    fb_std = float(np.std(fallback_fold_wrmsse))

    expected_oof_shape = (n_folds, n_series, horizon)
    ok_primary, reason_primary = validate_oof_array(
        oof_primary, expected_shape=expected_oof_shape, require_non_negative=True
    )
    if not ok_primary:
        raise ValueError(f"[E00] Invalid primary OOF predictions before saving: {reason_primary}")
    ok_fb, reason_fb = validate_oof_array(
        oof_fallback, expected_shape=expected_oof_shape, require_non_negative=True
    )
    if not ok_fb:
        raise ValueError(f"[E00] Invalid fallback OOF predictions before saving: {reason_fb}")

    min_pred = float(np.min(oof_primary))
    oof_mean = float(np.mean(oof_primary))
    all_preds_finite = bool(np.isfinite(oof_primary).all())
    thresholds = dict(cfg.get("satisficing_thresholds") or {})
    e00_peak_ram: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    sat = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(train_time_sec),
            "peak_ram_mb": e00_peak_ram,
            "min_pred": min_pred,
            "all_preds_finite": all_preds_finite,
            "runtime_status": "measured",
            "ram_status": ram_tracker.ram_status,
        },
        thresholds=thresholds,
    )

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{seasonality}.npy"
    fb_oof_path = paths.models_dir / f"oof_e00_seasonal_naive_{fallback_seasonality}.npy"
    meta_path = paths.models_dir / "e00_seasonal_naive_meta.json"
    _atomic_save_npy(oof_path, oof_primary)
    _atomic_save_npy(fb_oof_path, oof_fallback)
    oof_sha256 = compute_file_sha256(oof_path)
    fb_oof_sha256 = compute_file_sha256(fb_oof_path)

    e00_ctx = _compute_e00_context_fingerprints(
        evaluator,
        sales_mat,
        price_mat,
        fold_splits,
        seasonality=seasonality,
        clip_min=clip_min,
        weight_window_days=weight_window_days,
    )

    e00_rb = compute_experiment_runtime_breakdown(
        "E00",
        {"train_time_sec": train_time_sec, "runtime_status": "measured"},
        shared_prep_time_sec=shared_prep_time_sec,
        shared_prep_warm=(shared_prep_time_sec is not None),
        resource_metrics_origin="measured_in_run",
    )
    e00_ram_b = compute_experiment_ram_breakdown(
        "E00",
        {
            "peak_ram_mb": e00_peak_ram,
            "ram_status": ram_tracker.ram_status,
            "ram_unit": ram_tracker.ram_unit,
            "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        },
        shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
        shared_prep_ram_status=shared_prep_ram_status,
        resource_metrics_origin="measured_in_run",
    )

    result: dict[str, Any] = {
        "exp_id": "E00",
        "model_name": f"seasonal_naive_{seasonality}",
        "seasonality": seasonality,
        "fallback_seasonality": fallback_seasonality,
        "clip_min": float(clip_min),
        "weight_window_days": int(weight_window_days),
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fallback_val_wrmsse_mean": fb_mean,
        "fallback_val_wrmsse_std": fb_std,
        "fallback_fold_wrmsse": fallback_fold_wrmsse,
        "fallback_time_sec": fallback_time_sec,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": e00_peak_ram,
        "runtime_status": "measured",
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "runtime_breakdown": e00_rb,
        "ram_breakdown": e00_ram_b,
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": all_preds_finite,
        "satisficing": sat,
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "fold_schedule": e00_ctx["fold_schedule"],
        "sku_order_sha256": evaluator.sku_order_sha256,
        "hierarchy_sha256": evaluator.hierarchy_sha256,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "fit_context_sha256": e00_ctx["fit_context_sha256"],
        "eval_context_sha256": e00_ctx["eval_context_sha256"],
        "oof_path": str(oof_path),
        "oof_sha256": oof_sha256,
        "fallback_oof_path": str(fb_oof_path),
        "fallback_oof_sha256": fb_oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": "disabled",
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
        "log_to_csv": bool(log_to_csv),
        "meta_path": str(meta_path),
    }

    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv and not _DEFER_CSV_SYNC_TO_SUITE.get():
        notes = _format_e00_notes(result)
        record = _build_e00_experiment_record(result, notes_override=notes)
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )

    return result


def run_e01_lightgbm_baseline(
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    e00_val_wrmsse_mean: float | None = None,
    log_to_csv: bool = True,
    *,
    shared_prep_time_sec: float | None = None,
    shared_prep_peak_ram_mb: float | None = None,
    shared_prep_ram_status: str | None = None,
) -> dict[str, Any]:
    """Thực thi Baseline Tầng 2 (`E01` — Global `LightGBM Tweedie`) trên 5 folds cố định.

    Dùng đúng tham số tất định từ `configs/baseline.yaml` (có thể ghi đè qua `configs/local.yaml`),
    chỉ dùng 17 đặc trưng cơ bản tĩnh + lịch + giá bán gốc (`IMPLEMENTATION_PLAN.md` §4.3),
    cắt dự báo `>= 0.0`, lưu OOF + mô hình từng fold + metadata vào `models/` và ghi log `E01`.
    """
    if e00_val_wrmsse_mean is not None:
        e00_val_wrmsse_mean = _validate_reference_wrmsse(
            e00_val_wrmsse_mean, "E01", "E00"
        )
    cv_cfg = _validate_optional_mapping(cfg.get("cv"), "cv")
    e01_embargo = _resolve_cv_embargo_days({"cv": cv_cfg})
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)
    weight_window_days = validate_positive_int_config(
        cv_cfg.get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    model_name = str(lgb_cfg.get("model_name", "lightgbm_tweedie"))
    runtime_profile = str(cfg.get("runtime", {}).get("profile", "colab_default"))
    max_ram_mb_cfg = float(cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 51200.0))

    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = int(len(fold_splits[0]["val_days"]))

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iterations: list[int] = []
    fold_val_rmse: list[float] = []
    fold_times_sec: list[float] = []
    fold_train_means: list[float] = []
    fold0_init_pred_mean: float = 0.0
    fold0_train_mean: float = 0.0
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    cat_indices = list(E01_CATEGORICAL_INDICES)

    try:
        for f_pos, split in enumerate(fold_splits):
            t_fold = time.perf_counter()
            fold_id = int(split["fold"])
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            n_va = len(va_idx)

            # Giao thức kiểm định v3: dừng sớm CHỈ trên inner_val nằm trong outer train,
            # sau đó refit trên toàn bộ outer train với số cây đã chọn và dự báo outer val 1 lần.
            in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, horizon=n_va)

            # Bước 1: Dừng sớm nội bộ trên (inner_train -> inner_val).
            feature_builder.fit_fold_vocab(in_tr_idx)
            X_in_tr = feature_builder.build_matrix(in_tr_idx)
            y_in_tr = sales_mat[:, in_tr_idx].T.reshape(-1)
            d_in_tr = lgb.Dataset(
                X_in_tr,
                label=y_in_tr,
                params=params,
                feature_name=list(E01_FEATURE_NAMES),
                categorical_feature=cat_indices,
                free_raw_data=True,
            ).construct()
            del X_in_tr, y_in_tr
            gc.collect()
            ram_tracker.sample()

            X_in_va = feature_builder.build_matrix(in_va_idx)
            y_in_va = sales_mat[:, in_va_idx].T.reshape(-1)
            d_in_va = lgb.Dataset(
                X_in_va,
                label=y_in_va,
                reference=d_in_tr,
                params=params,
                feature_name=list(E01_FEATURE_NAMES),
                categorical_feature=cat_indices,
                free_raw_data=False,
            ).construct()
            ram_tracker.sample()

            callbacks = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
            es_booster = lgb.train(
                params=params,
                train_set=d_in_tr,
                num_boost_round=n_estimators,
                valid_sets=[d_in_va],
                valid_names=["inner_val"],
                callbacks=callbacks,
            )
            best_iter = (
                int(es_booster.best_iteration) if es_booster.best_iteration > 0 else n_estimators
            )
            fold_best_iterations.append(best_iter)
            val_metric_dict = es_booster.best_score.get("inner_val", {})
            metric_name = str(params["metric"])
            fold_val_rmse.append(float(val_metric_dict.get(metric_name, np.nan)))
            del d_in_tr, d_in_va, X_in_va, y_in_va, es_booster
            gc.collect()
            ram_tracker.sample()

            # Bước 2: Fit từ điển và huấn luyện lại trên toàn bộ outer train với `best_iter` cây.
            feature_builder.fit_fold_vocab(tr_idx)
            X_tr = feature_builder.build_matrix(tr_idx)
            y_tr = sales_mat[:, tr_idx].T.reshape(-1)
            fold_train_mean = float(np.mean(y_tr))
            fold_train_means.append(fold_train_mean)
            ram_tracker.sample()

            dtrain = lgb.Dataset(
                X_tr,
                label=y_tr,
                params=params,
                feature_name=list(E01_FEATURE_NAMES),
                categorical_feature=cat_indices,
                free_raw_data=True,
            ).construct()
            # Giải phóng ngay mảng raw float32 sau khi LightGBM hoàn tất binning để giảm đỉnh RAM.
            del X_tr, y_tr
            gc.collect()
            ram_tracker.sample()

            booster = lgb.train(
                params=params,
                train_set=dtrain,
                num_boost_round=best_iter,
            )
            ram_tracker.sample()

            # Bước 3: Chỉ tạo đặc trưng X_va (tuyệt đối không truyền nhãn y_va vào mô hình).
            X_va = feature_builder.build_matrix(va_idx)
            if f_pos == 0:
                # Lưu trung bình dự đoán vòng cây đầu tiên để kiểm định Sanity Check #1.
                init_pred = np.clip(booster.predict(X_va, num_iteration=1), 0.0, None)
                fold0_init_pred_mean = float(np.mean(init_pred))
                fold0_train_mean = fold_train_mean

            raw_pred = booster.predict(X_va, num_iteration=best_iter)
            clipped_pred = np.clip(raw_pred, 0.0, None)
            pred_2d = clipped_pred.reshape(n_va, n_series).T
            oof_preds[f_pos] = pred_2d.astype(np.float32)

            eval_res = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, tr_idx],
                train_prices_2d=price_mat[:, tr_idx],
                val_true_2d=sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(eval_res["wrmsse"]))
            fold_level_wrmsse[fold_id] = eval_res["level_wrmsse"]

            model_file = paths.models_dir / f"e01_lgbm_fold_{fold_id}.txt"
            _atomic_save_model_file(
                model_file,
                lambda tmp_p, _b=booster, _bi=best_iter: _b.save_model(
                    str(tmp_p), num_iteration=_bi
                ),
            )
            model_files.append(str(model_file))

            fold_times_sec.append(float(time.perf_counter() - t_fold))
            del dtrain, X_va, booster
            gc.collect()
            ram_tracker.sample()

        train_time_sec = float(time.perf_counter() - t_start)
    finally:
        ram_tracker.stop()
    if not fold_wrmsse:
        raise ValueError("[E01] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[E01] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))

    ok_oof, reason_oof = validate_oof_array(oof_preds, require_non_negative=True)
    if not ok_oof:
        raise ValueError(f"[E01] Invalid OOF predictions before saving: {reason_oof}")

    min_pred = float(np.min(oof_preds))
    oof_mean = float(np.mean(oof_preds))
    all_preds_finite = bool(np.isfinite(oof_preds).all())
    thresholds = dict(cfg.get("satisficing_thresholds") or {})
    e01_peak_ram: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    sat = check_satisficing_metrics(
        metrics={
            "train_time_sec": float(train_time_sec),
            "peak_ram_mb": e01_peak_ram,
            "min_pred": min_pred,
            "all_preds_finite": all_preds_finite,
            "runtime_status": "measured",
            "ram_status": ram_tracker.ram_status,
        },
        thresholds=thresholds,
    )

    oof_path = paths.models_dir / "oof_e01_lightgbm_tweedie.npy"
    meta_path = paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    _atomic_save_npy(oof_path, oof_preds)
    oof_sha256 = compute_file_sha256(oof_path)

    if e00_val_wrmsse_mean is None:
        decision: Literal["baseline", "keep", "discard"] = "baseline"
    else:
        decision = "keep" if (val_mean - e00_val_wrmsse_mean) < 0.0 else "discard"
    e01_ref_exp_id: str | None = "E00" if e00_val_wrmsse_mean is not None else None
    e01_delta: float | None = (
        float(val_mean - e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None
    )

    e01_d_nums = [int(str(c).split("_", 1)[1]) for c in feature_builder.day_cols]
    e01_seed = int(params.get("random_state", cfg.get("project", {}).get("seed", DEFAULT_SEED)))
    e01_fp_cache = DatasetFingerprintCache(
        sales_val_df=feature_builder.sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        d_nums=e01_d_nums,
        calendar_df=feature_builder.calendar_df,
        day_cols=feature_builder.day_cols,
    )
    e01_ctx_fps = e01_fp_cache.experiment_context_fingerprints(
        exp_id="E01",
        model_name=model_name,
        protocol_versions={
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": "disabled",
        },
        feature_config={"feature_names": list(E01_FEATURE_NAMES)},
        model_config={
            "lgb_params": params,
            "n_estimators": n_estimators,
            "early_stopping_rounds": early_stopping_rounds,
        },
        seed=e01_seed,
        weight_window_days=weight_window_days,
        embargo_days=e01_embargo,
        uses_past_fold_selection=False,
        include_weight_window_in_fit=False,
    )

    e01_rb = compute_experiment_runtime_breakdown(
        "E01",
        {"train_time_sec": train_time_sec, "runtime_status": "measured"},
        shared_prep_time_sec=shared_prep_time_sec,
        shared_prep_warm=(shared_prep_time_sec is not None),
        resource_metrics_origin="measured_in_run",
    )
    e01_ram_b = compute_experiment_ram_breakdown(
        "E01",
        {
            "peak_ram_mb": e01_peak_ram,
            "ram_status": ram_tracker.ram_status,
            "ram_unit": ram_tracker.ram_unit,
            "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        },
        shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
        shared_prep_ram_status=shared_prep_ram_status,
        resource_metrics_origin="measured_in_run",
    )

    result: dict[str, Any] = {
        "exp_id": "E01",
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": fold_wrmsse,
        "fold_level_wrmsse": fold_level_wrmsse,
        "fold_best_iterations": fold_best_iterations,
        "fold_val_rmse": fold_val_rmse,
        "fold_times_sec": fold_times_sec,
        "train_time_sec": train_time_sec,
        "peak_ram_mb": e01_peak_ram,
        "runtime_status": "measured",
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "runtime_breakdown": e01_rb,
        "ram_breakdown": e01_ram_b,
        "runtime_profile": runtime_profile,
        "configured_max_ram_mb": max_ram_mb_cfg,
        "min_pred": min_pred,
        "oof_mean": oof_mean,
        "all_preds_finite": all_preds_finite,
        "satisficing": sat,
        "fold0_init_pred_mean": fold0_init_pred_mean,
        "fold0_train_mean": fold0_train_mean,
        "train_mean_5fold": float(np.mean(fold_train_means)),
        "feature_names": list(E01_FEATURE_NAMES),
        "n_estimators_budget": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "lgb_params": params,
        "weight_window_days": int(weight_window_days),
        "fold_schedule": e01_fp_cache.fold_schedule_summary(),
        "sku_order_sha256": e01_fp_cache.sku_order_sha256,
        "hierarchy_sha256": e01_fp_cache.hierarchy_sha256,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "fit_context_sha256": e01_ctx_fps["fit_context_sha256"],
        "selection_context_sha256": e01_ctx_fps["selection_context_sha256"],
        "eval_context_sha256": e01_ctx_fps["eval_context_sha256"],
        "reference_exp_id": e01_ref_exp_id,
        "reference_wrmsse": float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None,
        "delta_wrmsse": e01_delta,
        "decision": decision,
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": "disabled",
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
        "log_to_csv": bool(log_to_csv),
        "early_stopping_source": "inner_val",
        "oof_path": str(oof_path),
        "oof_sha256": oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
        "save_models": True,
        "model_files": model_files,
        "model_files_sha256": [compute_file_sha256(Path(p)) for p in model_files],
        "meta_path": str(meta_path),
    }

    notes = _format_e01_notes(
        params,
        n_estimators=n_estimators,
        fold_best_iterations=fold_best_iterations,
        fold_wrmsse=fold_wrmsse,
        runtime_profile=runtime_profile,
        max_ram_mb_cfg=max_ram_mb_cfg,
        ref_exp_id=e01_ref_exp_id,
        ref_wrmsse=float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None,
        delta_wrmsse=e01_delta,
    )
    result["notes"] = notes

    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv and not _DEFER_CSV_SYNC_TO_SUITE.get():
        record = ExperimentRecord(
            exp_id="E01",
            hypothesis=(
                "Baseline ML Tier-2 dau tien (LightGBM Tweedie p=1.1, dac trung tinh + lich + "
                "gia co ban nhan qua tren 5 folds co dinh)"
            ),
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=train_time_sec,
            peak_ram_mb=e01_peak_ram,
            decision=decision,
            notes=notes,
            reference_exp_id=e01_ref_exp_id,
            reference_wrmsse=(
                float(e00_val_wrmsse_mean) if e00_val_wrmsse_mean is not None else None
            ),
            delta_wrmsse=e01_delta,
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )

    return result


def run_stage3_sanity_checks(
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    feature_builder: E01FeatureBuilder,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    e00_result: dict[str, Any],
    e01_result: dict[str, Any],
    cfg: dict[str, Any],
    paths: M5Paths,
) -> dict[str, Any]:
    """Thực thi đủ 3 bài kiểm tra chẩn đoán Karpathy-adapted (điều kiện bắt buộc qua Gate 3).

    1. **Check #1 — Initial Loss & Metric Sanity:** Kiểm tra bậc độ lớn trung bình dự đoán
       khởi tạo/OOF so với trung bình Train, WRMSSE hữu hạn trên mọi fold và `min(pred) >= 0`.
    2. **Check #2 — Zero-Input (Input-Independent) Baseline:** Thay toàn bộ `X` bằng `0` và
       huấn luyện LightGBM trên cùng thiết lập 5 folds để chứng minh `E01` thật thắng rõ rệt.
    3. **Check #3 — Single-Subset Overfit Check:** Lấy lát cắt cố định (ưu tiên cửa hàng `CA_1`,
       tối đa `100` SKU hoạt động × `90` ngày), tắt regularization (`min_child_samples=1`,
       `reg_alpha=0`, `reg_lambda=0`, `num_leaves=127`) và chứng minh Train RMSSE giảm sâu về ~`0`.
    """
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    base_params, n_estimators, early_stopping_rounds = _build_lgb_train_params(lgb_cfg)

    # ------------------------------------------------------------------
    # Sanity Check #1: Initial Loss & Metric Sanity
    # ------------------------------------------------------------------
    e00_folds = np.asarray(e00_result["fold_wrmsse"], dtype=np.float64)
    e01_folds = np.asarray(e01_result["fold_wrmsse"], dtype=np.float64)
    wrmsse_finite_ok = bool(
        np.isfinite(e00_folds).all()
        and np.isfinite(e01_folds).all()
        and (e00_folds >= 0.0).all()
        and (e01_folds >= 0.0).all()
    )
    non_negative_ok = bool(
        e00_result["all_preds_finite"]
        and e01_result["all_preds_finite"]
        and float(e00_result["min_pred"]) >= 0.0
        and float(e01_result["min_pred"]) >= 0.0
    )

    f0_train_mean = float(e01_result["fold0_train_mean"])
    f0_init_mean = float(e01_result["fold0_init_pred_mean"])
    train_mean_5f = float(e01_result["train_mean_5fold"])
    e01_oof_mean = float(e01_result["oof_mean"])
    e00_oof_mean = float(e00_result["oof_mean"])

    def _safe_ratio(num: float, den: float) -> float:
        if den <= 0.0:
            return 1.0 if num == 0.0 else float("inf")
        return float(num / den)

    init_to_train_ratio = _safe_ratio(f0_init_mean, f0_train_mean)
    e01_oof_to_train_ratio = _safe_ratio(e01_oof_mean, train_mean_5f)
    e00_oof_to_train_ratio = _safe_ratio(e00_oof_mean, train_mean_5f)

    scale_ok = bool(
        (0.25 <= init_to_train_ratio <= 4.0)
        and (0.25 <= e01_oof_to_train_ratio <= 4.0)
        and (0.25 <= e00_oof_to_train_ratio <= 4.0)
    )
    check1_passed = bool(wrmsse_finite_ok and non_negative_ok and scale_ok)
    check1 = {
        "name": "Check #1 — Initial Loss & Metric Sanity",
        "passed": check1_passed,
        "wrmsse_finite_ok": wrmsse_finite_ok,
        "non_negative_ok": non_negative_ok,
        "scale_order_of_magnitude_ok": scale_ok,
        "e00_min_pred": float(e00_result["min_pred"]),
        "e01_min_pred": float(e01_result["min_pred"]),
        "fold0_train_mean": f0_train_mean,
        "fold0_init_pred_mean": f0_init_mean,
        "init_to_train_ratio": init_to_train_ratio,
        "train_mean_5fold": train_mean_5f,
        "e00_oof_mean": e00_oof_mean,
        "e01_oof_mean": e01_oof_mean,
        "e00_oof_to_train_ratio": e00_oof_to_train_ratio,
        "e01_oof_to_train_ratio": e01_oof_to_train_ratio,
        "e00_val_wrmsse_mean": float(e00_result["val_wrmsse_mean"]),
        "e01_val_wrmsse_mean": float(e01_result["val_wrmsse_mean"]),
    }

    # ------------------------------------------------------------------
    # Sanity Check #2: Input-Independent (Zero-Input) Baseline
    # ------------------------------------------------------------------
    t_c2 = time.perf_counter()
    n_series = int(sales_mat.shape[0])
    zero_fold_wrmsse: list[float] = []
    zero_pred_means: list[float] = []
    # Với X toàn 0, mọi phép chia đều vô ích nên chỉ cần số vòng nhỏ + early stopping.
    zero_rounds = min(n_estimators, max(early_stopping_rounds + 5, 60))

    for split in fold_splits:
        tr_idx = split["train_idx"]
        va_idx = split["val_idx"]
        n_va = len(va_idx)

        X_tr_zero = feature_builder.build_matrix(tr_idx, zero_features=True)
        y_tr = sales_mat[:, tr_idx].T.reshape(-1)
        # Toàn bộ cột X đều là hằng 0 nên bỏ qua `categorical_feature` để LightGBM nhận
        # diện cột hằng tức thì trên 55M dòng (tương đương toán học tuyệt đối, sai số 0.0).
        dtrain_z = lgb.Dataset(
            X_tr_zero,
            label=y_tr,
            params=base_params,
            feature_name=list(E01_FEATURE_NAMES),
            free_raw_data=True,
        ).construct()
        del X_tr_zero, y_tr
        gc.collect()

        X_va_zero = feature_builder.build_matrix(va_idx, zero_features=True)
        # Tuyệt đối không truyền nhãn outer validation `y_va` vào `lgb.train`.
        bst_z = lgb.train(
            params=base_params,
            train_set=dtrain_z,
            num_boost_round=zero_rounds,
        )
        pred_z = np.clip(bst_z.predict(X_va_zero, num_iteration=zero_rounds), 0.0, None)
        zero_pred_means.append(float(np.mean(pred_z)))
        pred_z_2d = pred_z.reshape(n_va, n_series).T

        z_eval = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, tr_idx],
            train_prices_2d=price_mat[:, tr_idx],
            val_true_2d=sales_mat[:, va_idx],
            val_pred_2d=pred_z_2d,
            weight_window_days=weight_window_days,
        )
        zero_fold_wrmsse.append(float(z_eval["wrmsse"]))
        del dtrain_z, X_va_zero, bst_z
        gc.collect()

    zero_mean = float(np.mean(zero_fold_wrmsse))
    zero_std = float(np.std(zero_fold_wrmsse))
    e01_mean = float(e01_result["val_wrmsse_mean"])
    improvement_abs = float(zero_mean - e01_mean)
    improvement_pct = float((improvement_abs / zero_mean) * 100.0) if zero_mean > 0.0 else 0.0
    folds_won = int(sum(e1 < z for e1, z in zip(e01_result["fold_wrmsse"], zero_fold_wrmsse)))
    check2_passed = bool(
        np.isfinite(zero_mean)
        and (e01_mean < zero_mean)
        and (folds_won == len(fold_splits))
    )
    check2 = {
        "name": "Check #2 — Input-Independent (Zero-Input) Baseline",
        "passed": check2_passed,
        "e01_val_wrmsse_mean": e01_mean,
        "zero_input_val_wrmsse_mean": zero_mean,
        "zero_input_val_wrmsse_std": zero_std,
        "zero_input_fold_wrmsse": zero_fold_wrmsse,
        "e01_fold_wrmsse": [float(v) for v in e01_result["fold_wrmsse"]],
        "wrmsse_improvement_abs": improvement_abs,
        "wrmsse_improvement_pct": improvement_pct,
        "folds_won": folds_won,
        "n_folds": len(fold_splits),
        "zero_input_pred_mean": float(np.mean(zero_pred_means)),
        "runtime_sec": float(time.perf_counter() - t_c2),
    }

    # ------------------------------------------------------------------
    # Sanity Check #3: Single-Subset Overfit Check
    # ------------------------------------------------------------------
    t_c3 = time.perf_counter()
    stores_available = sorted(sales_val_df["store_id"].astype(str).unique().tolist())
    target_store = "CA_1" if "CA_1" in stores_available else stores_available[0]
    store_mask = sales_val_df["store_id"].astype(str).to_numpy() == target_store
    store_indices = np.flatnonzero(store_mask)

    f0_train_idx = fold_splits[0]["train_idx"]
    n_overfit_days = min(90, len(f0_train_idx))
    overfit_day_idx = f0_train_idx[-n_overfit_days:]

    # Chọn tối đa 100 SKU có biến thiên doanh số dương trong lát cắt (sắp theo id xác định).
    store_sales_slice = sales_mat[np.ix_(store_indices, overfit_day_idx)].astype(np.float64)
    has_variation = np.mean(np.diff(store_sales_slice, axis=1) ** 2, axis=1) > 0.0
    active_store_indices = store_indices[has_variation] if has_variation.any() else store_indices
    if "id" in sales_val_df.columns:
        id_order = np.argsort(
            sales_val_df["id"].astype(str).to_numpy()[active_store_indices],
            kind="mergesort",
        )
        active_store_indices = active_store_indices[id_order]
    sel_series_idx = active_store_indices[: min(100, len(active_store_indices))]

    feature_builder.fit_fold_vocab(overfit_day_idx)
    X_sub = feature_builder.build_matrix(overfit_day_idx, series_indices=sel_series_idx)
    y_sub_2d = sales_mat[np.ix_(sel_series_idx, overfit_day_idx)].astype(np.float64)
    y_sub = y_sub_2d.T.reshape(-1)

    # Tắt regularization đúng yêu cầu Check #3 để kiểm chứng khả năng ghi nhớ lát cắt nhỏ.
    overfit_params: dict[str, Any] = {
        "objective": str(base_params["objective"]),
        "tweedie_variance_power": float(base_params["tweedie_variance_power"]),
        "metric": "rmse",
        "learning_rate": 0.1,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 1,
        "min_data_in_bin": 1,
        "min_sum_hessian_in_leaf": 1e-6,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": int(base_params["n_jobs"]),
        "verbose": -1,
    }
    overfit_rounds = int(cfg.get("sanity_checks", {}).get("overfit_rounds", 800))

    d_overfit = lgb.Dataset(
        X_sub,
        label=y_sub,
        params=overfit_params,
        feature_name=list(E01_FEATURE_NAMES),
        categorical_feature=list(E01_CATEGORICAL_INDICES),
        free_raw_data=False,
    ).construct()
    bst_overfit = lgb.train(
        params=overfit_params,
        train_set=d_overfit,
        num_boost_round=overfit_rounds,
    )
    pred_sub = np.clip(bst_overfit.predict(X_sub), 0.0, None)
    pred_sub_2d = pred_sub.reshape(n_overfit_days, len(sel_series_idx)).T

    const_mean_pred_2d = np.full_like(y_sub_2d, float(np.mean(y_sub_2d)))
    initial_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], const_mean_pred_2d[i])
        for i in range(len(sel_series_idx))
    ]
    final_rmsse_list = [
        compute_rmsse(y_sub_2d[i], y_sub_2d[i], pred_sub_2d[i])
        for i in range(len(sel_series_idx))
    ]
    initial_train_rmsse = float(np.mean(initial_rmsse_list))
    final_train_rmsse = float(np.mean(final_rmsse_list))
    initial_train_rmse = float(np.sqrt(np.mean((y_sub - float(np.mean(y_sub))) ** 2)))
    final_train_rmse = float(np.sqrt(np.mean((y_sub - pred_sub) ** 2)))
    rmsse_reduction_pct = (
        float(((initial_train_rmsse - final_train_rmsse) / initial_train_rmsse) * 100.0)
        if initial_train_rmsse > 0.0
        else 0.0
    )

    check3_passed = bool(
        np.isfinite(final_train_rmsse)
        and (final_train_rmsse < 0.20)
        and (initial_train_rmsse == 0.0 or final_train_rmsse < 0.25 * initial_train_rmsse)
    )
    check3 = {
        "name": "Check #3 — Single-Subset Overfit Check",
        "passed": check3_passed,
        "subset_store_id": target_store,
        "n_subset_skus": int(len(sel_series_idx)),
        "n_subset_days": int(n_overfit_days),
        "n_subset_rows": int(len(y_sub)),
        "overfit_rounds": overfit_rounds,
        "overfit_hyperparams": {
            "min_child_samples": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "num_leaves": 127,
            "learning_rate": 0.1,
        },
        "initial_train_rmsse_mean": initial_train_rmsse,
        "final_train_rmsse_mean": final_train_rmsse,
        "rmsse_reduction_pct": rmsse_reduction_pct,
        "initial_train_rmse": initial_train_rmse,
        "final_train_rmse": final_train_rmse,
        "runtime_sec": float(time.perf_counter() - t_c3),
    }

    report: dict[str, Any] = {
        "stage": "Stage 3 (T04 — Quality Gate 3)",
        "all_passed": bool(check1_passed and check2_passed and check3_passed),
        "checks": {
            "check_1_initial_loss_and_metric": check1,
            "check_2_zero_input_baseline": check2,
            "check_3_single_subset_overfit": check3,
        },
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "configured_max_ram_mb": float(
            cfg.get("satisficing_thresholds", {}).get("max_ram_mb", 51200.0)
        ),
        "reproducibility": get_reproducibility_metadata(seed),
    }

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = paths.reports_dir / "stage3_sanity_checks.json"
    _atomic_write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def run_training(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> dict[str, Any]:
    """Điểm vào điều phối huấn luyện Giai đoạn 3 (`T04`: `E00`, `E01` & 3 Sanity Checks).

    Nạp dữ liệu hợp lệ qua `load_stage2_raw_tables(..., valid_end_day <= 1913)`, khóa cứng
    `data/processed/folds.csv` (không ghi đè, không đọc `sales_train_evaluation.csv`), chạy
    Baseline Tầng 1 (`E00`), Baseline Tầng 2 (`E01`), 3 Sanity Checks và kiểm tra 3 chỉ số
    Satisficing theo ngưỡng cấu hình (hỗ trợ profile Colab High-RAM `51200 MB` và local `24576 MB`).

    Tham số:
        config: Từ điển cấu hình ghi đè tùy chọn (được gộp sâu lên `base`+`cv`+`baseline`).
        paths: Bộ đường dẫn dự án `M5Paths` tùy chọn.

    Trả về:
        Từ điển tổng hợp kết quả `e00`, `e01`, `sanity_checks`, `satisficing_e00`,
        `satisficing_e01`, `runtime_profile` và `thresholds`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage3_config(config, resolved_paths)
    resolved_paths = _apply_config_paths(resolved_paths, cfg, explicit_override=config)

    seed = int((cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    valid_end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    prep_ram_tracker = PeakRamTracker(include_os_peak=False)
    prep_t0 = time.perf_counter()
    try:
        calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
            raw_dir=resolved_paths.raw_data_dir,
            valid_end_day=valid_end_day,
        )

        folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
        folds_path = resolved_paths.processed_data_dir / folds_filename
        if not folds_path.is_file():
            raise FileNotFoundError(
                f"Locked folds file not found at {folds_path}. "
                "Run `python -m m5_forecasting --stage data` first to prepare folds.csv."
            )
        embargo_days = _resolve_cv_embargo_days(cfg)
        folds_df = validate_locked_folds_frame(
            pd.read_csv(folds_path),
            valid_end_day=valid_end_day,
            embargo_days=embargo_days,
        )

        day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
        day_to_col_idx = {int(d): idx for idx, d in enumerate(d_nums)}
        fold_splits = _extract_fold_splits(folds_df, day_to_col_idx)

        # Trích ma trận 2D `float32` gọn nhẹ để tránh mở rộng 58,3 triệu dòng khi không cần thiết.
        sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
        price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
        evaluator = M5HierarchyMatrixEvaluator(sales_val_df)
        feature_builder = E01FeatureBuilder(sales_val_df, calendar_df, price_mat, day_cols)
        prep_ram_tracker.sample()
    finally:
        prep_ram_tracker.stop()

    shared_prep_time_sec = float(time.perf_counter() - prep_t0)
    shared_prep_peak_ram_mb: float | None = (
        float(prep_ram_tracker.peak_mb)
        if (
            prep_ram_tracker.ram_status == "measured"
            and prep_ram_tracker.peak_mb is not None
            and prep_ram_tracker.peak_mb > 0.0
        )
        else None
    )
    shared_prep_ram_status = prep_ram_tracker.ram_status

    tok = _DEFER_CSV_SYNC_TO_SUITE.set(True)
    try:
        e00_result = run_e00_seasonal_naive(
            sales_mat=sales_mat,
            price_mat=price_mat,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            log_to_csv=True,
            shared_prep_time_sec=shared_prep_time_sec,
            shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
            shared_prep_ram_status=shared_prep_ram_status,
        )

        e01_result = run_e01_lightgbm_baseline(
            sales_mat=sales_mat,
            price_mat=price_mat,
            feature_builder=feature_builder,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            e00_val_wrmsse_mean=float(e00_result["val_wrmsse_mean"]),
            log_to_csv=True,
            shared_prep_time_sec=shared_prep_time_sec,
            shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
            shared_prep_ram_status=shared_prep_ram_status,
        )

        sanity_report = run_stage3_sanity_checks(
            sales_val_df=sales_val_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            feature_builder=feature_builder,
            evaluator=evaluator,
            fold_splits=fold_splits,
            e00_result=e00_result,
            e01_result=e01_result,
            cfg=cfg,
            paths=resolved_paths,
        )

        stage3_records: list[ExperimentRecord] = []
        for s3_eid, s3_res in (("E00", e00_result), ("E01", e01_result)):
            if s3_res.get("log_to_csv") is False:
                continue
            s3_meta_p = s3_res.get("meta_path")
            s3_inside = False
            if s3_meta_p:
                try:
                    Path(s3_meta_p).resolve().relative_to(
                        resolved_paths.models_dir.resolve()
                    )
                    s3_inside = True
                except ValueError:
                    s3_inside = False
            if s3_inside:
                stage3_records.append(
                    _build_e00_experiment_record(s3_res)
                    if s3_eid == "E00"
                    else _build_experiment_record_from_meta("E01", s3_res)
                )
        if stage3_records:
            _reconcile_experiments_csv(
                resolved_paths.reports_dir / "experiments.csv",
                stage3_records,
                full_suite=False,
            )
    finally:
        _DEFER_CSV_SYNC_TO_SUITE.reset(tok)

    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    def _build_stage3_sat_metrics(res_dict: Mapping[str, Any]) -> dict[str, Any]:
        rt_val = res_dict.get("train_time_sec")
        rm_val = res_dict.get("peak_ram_mb")
        payload: dict[str, Any] = {
            "train_time_sec": (None if rt_val is None else float(rt_val)),
            "peak_ram_mb": (None if rm_val is None else float(rm_val)),
            "min_pred": float(res_dict["min_pred"]),
            "all_preds_finite": bool(res_dict.get("all_preds_finite", False)),
        }
        if rt_val is None or "runtime_status" in res_dict:
            payload["runtime_status"] = res_dict.get("runtime_status", "unavailable")
        if rm_val is None or "ram_status" in res_dict:
            payload["ram_status"] = res_dict.get("ram_status", "unavailable")
        return payload

    sat_e00 = check_satisficing_metrics(
        metrics=_build_stage3_sat_metrics(e00_result),
        thresholds=thresholds,
    )
    sat_e01 = check_satisficing_metrics(
        metrics=_build_stage3_sat_metrics(e01_result),
        thresholds=thresholds,
    )

    return {
        "e00": e00_result,
        "e01": e01_result,
        "sanity_checks": sanity_report,
        "satisficing_e00": sat_e00,
        "satisficing_e01": sat_e01,
        "runtime_profile": str(cfg.get("runtime", {}).get("profile", "colab_default")),
        "thresholds": thresholds,
        "shared_prep_time_sec": shared_prep_time_sec,
        "shared_prep_peak_ram_mb": shared_prep_peak_ram_mb,
        "shared_prep_ram_status": shared_prep_ram_status,
    }


# ==============================================================================
# Giai đoạn 4 (T05 — Quality Gate 4): Vòng lặp thực nghiệm khoa học 1-biến E02..E13
# ==============================================================================


DEFAULT_LAGS: tuple[int, ...] = (28, 35, 42, 56)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28, 56)
DEFAULT_ROLLING_STD_WINDOWS: tuple[int, ...] = (7, 28)


def build_e03_lag_rolling_names(
    lags: Sequence[int] = DEFAULT_LAGS,
    rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: Sequence[int] = DEFAULT_ROLLING_STD_WINDOWS,
) -> tuple[str, ...]:
    """Sinh danh sách tên đặc trưng `E03` nhất quán theo cấu hình `lags` và `rolling_windows`."""
    std_set = {int(w) for w in rolling_std_windows}
    names: list[str] = [f"lag_{int(lag)}" for lag in lags]
    for window in rolling_windows:
        w_int = int(window)
        names.append(f"roll_mean_{w_int}")
        if w_int in std_set:
            names.append(f"roll_std_{w_int}")
    names.extend(("roll_max_28", "zero_rate_28", "days_since_last_sale"))
    return tuple(names)


# Danh sách tên đặc trưng mở rộng cho từng đòn bẩy Giai đoạn 4 (E03, E04, E05).
E03_LAG_ROLLING_NAMES: tuple[str, ...] = build_e03_lag_rolling_names()

E04_LOO_TE_NAMES: tuple[str, ...] = (
    "te_item_store",
    "te_dept_store_wday",
    "te_item_wday",
    "te_item_event",
)

E05_PRICE_SNAP_NAMES: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
    "snap_active",
    "snap_x_foods",
    "days_to_next_event",
)

E11_TREND_STOCKOUT_NAMES: tuple[str, ...] = (
    "trend_ratio_7_56",
    "trend_ratio_14_56",
    "suspected_stockout_28",
    "nonzero_roll_mean_28",
)

SELECTIVE_MONO_COLS: tuple[str, ...] = (
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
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

L9_FEATURE_COLS: tuple[str, ...] = L9_CATEGORICAL_COLS + L9_CONTINUOUS_COLS


@dataclass(frozen=True)
class Stage4FeatureSpec:
    """Cấu hình bật/tắt từng nhóm đặc trưng 1-biến cho các thí nghiệm `E02..E11-DIR`."""

    filter_structural_zeros: bool = False
    use_lag_rolling: bool = False
    use_loo_te: bool = False
    use_price_snap_interactions: bool = False
    use_full_calendar_events: bool = False
    use_trend_stockout_features: bool = False

    def feature_names(
        self,
        lags: Sequence[int] = DEFAULT_LAGS,
        rolling_windows: Sequence[int] = DEFAULT_ROLLING_WINDOWS,
    ) -> list[str]:
        """Trả về danh sách tên đặc trưng đầy đủ theo thứ tự cố định."""
        names = list(E01_FEATURE_NAMES)
        if self.use_lag_rolling:
            names.extend(build_e03_lag_rolling_names(lags=lags, rolling_windows=rolling_windows))
        if self.use_loo_te:
            names.extend(E04_LOO_TE_NAMES)
        if self.use_price_snap_interactions:
            names.extend(E05_PRICE_SNAP_NAMES)
        if self.use_trend_stockout_features:
            names.extend(E11_TREND_STOCKOUT_NAMES)
        return names

    def categorical_indices(self) -> list[int]:
        """Chỉ số các cột danh mục (giữ nhất quán tuyệt đối với `E01_CATEGORICAL_INDICES`)."""
        return list(E01_CATEGORICAL_INDICES)


E11_SPEC = Stage4FeatureSpec(
    filter_structural_zeros=True,
    use_lag_rolling=True,
    use_loo_te=False,
    use_price_snap_interactions=True,
    use_full_calendar_events=True,
    use_trend_stockout_features=True,
)


def apply_causal_release_zero_mask(
    pred_2d: np.ndarray,
    val_prices_2d: np.ndarray,
) -> np.ndarray:
    """Áp ràng buộc nhân quả `L2`: SKU chưa mở bán (`sell_price` không hữu hạn hoặc `<=0`) về `0.0`.

    Không đọc `sales`, chỉ dùng giá bán niêm yết đã biết tại thời điểm suy luận.
    """
    clipped = np.clip(np.asarray(pred_2d, dtype=np.float64), 0.0, None)
    prices = np.asarray(val_prices_2d, dtype=np.float64)
    unreleased = (~np.isfinite(prices)) | (prices <= 0.0)
    return np.where(unreleased, 0.0, clipped)


def audit_oof_release_zero_compliance(
    oof_preds: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Kiểm tra tính tuân thủ quy tắc đặt `0.0` cho SKU chưa mở bán trên mảng OOF 3D.

    Trả về từ điển gồm `compliant`, `n_unreleased_cells`, `n_unreleased_positive`,
    `max_unreleased_pred` và `per_fold_positive`.
    """
    oof_arr = np.asarray(oof_preds, dtype=np.float64)
    if oof_arr.ndim != 3:
        raise ValueError(f"oof_preds must be 3D (n_folds, n_series, horizon), got {oof_arr.shape}")
    if not np.isfinite(oof_arr).all():
        raise ValueError("oof_preds must contain only finite values")
    if oof_arr.shape[0] != len(fold_splits):
        raise ValueError(
            f"oof_preds fold count ({oof_arr.shape[0]}) != len(fold_splits) ({len(fold_splits)})"
        )

    total_unrel = 0
    total_pos = 0
    total_nonzero = 0
    max_unrel = 0.0
    per_fold_pos: list[int] = []
    for f_pos, sp in enumerate(fold_splits):
        va_prices = np.asarray(price_mat[:, sp["val_idx"]], dtype=np.float64)
        pred_f = oof_arr[f_pos]
        if pred_f.shape != va_prices.shape:
            raise ValueError(
                f"Fold {f_pos} shape mismatch: pred {pred_f.shape} vs prices {va_prices.shape}"
            )
        unrel = (~np.isfinite(va_prices)) | (va_prices <= 0.0)
        unrel_preds = pred_f[unrel]
        n_pos = int(np.sum(unrel_preds > 0.0))
        n_nonzero = int(np.sum(unrel_preds != 0.0))
        total_unrel += int(np.sum(unrel))
        total_pos += n_pos
        total_nonzero += n_nonzero
        per_fold_pos.append(n_pos)
        if unrel_preds.size > 0:
            max_unrel = max(max_unrel, float(np.max(unrel_preds)))

    return {
        "compliant": total_nonzero == 0,
        "n_unreleased_cells": total_unrel,
        "n_unreleased_positive": total_pos,
        "n_unreleased_nonzero": total_nonzero,
        "max_unreleased_pred": max_unrel,
        "per_fold_positive": per_fold_pos,
    }


def compute_train_release_mask(
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    train_col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mặt nạ hoạt động nhân quả `tr_active_2d` chỉ từ giá bán của Train fold (`L1.2`/`L2`).

    Khớp hoàn toàn định nghĩa của `StructuralZeroTransformer`: một ô `(series, day)` thuộc tập
    Train được giữ lại khi và chỉ khi `wm_yr_wk[day] >= first_wm_yr_wk_in_train[series]`.
    Bất biến với thứ tự chỉ số trong `train_col_indices`.

    Tham số:
        price_mat: Ma trận giá `(n_series, n_days)` (`NaN` ở tuần chưa mở bán).
        day_wm_yr_wk: Vector tuần `wm_yr_wk` độ dài `n_days`.
        train_col_indices: Mảng chỉ số cột ngày thuộc Train fold.

    Trả về:
        Bộ `(tr_active_2d, first_wk_train)` với `tr_active_2d` có shape `(n_series, len(tr_idx))`
        và `first_wk_train` shape `(n_series,)` (`-1` nếu SKU chưa từng có giá trong Train fold).
    """
    tr_idx = np.asarray(train_col_indices, dtype=np.int64)
    if tr_idx.size == 0:
        raise ValueError("train_col_indices must not be empty")

    tr_prices = price_mat[:, tr_idx]
    tr_has_price = (~np.isnan(tr_prices)) & (tr_prices > 0.0)
    any_priced = tr_has_price.any(axis=1)

    tr_weeks = np.asarray(day_wm_yr_wk[tr_idx], dtype=np.int64)
    sentinel = np.iinfo(np.int64).max
    min_wk = np.where(tr_has_price, tr_weeks[None, :], sentinel).min(axis=1)
    first_wk_train = np.where(any_priced, min_wk, -1)
    tr_active_2d = (first_wk_train[:, None] >= 0) & (tr_weeks[None, :] >= first_wk_train[:, None])
    return tr_active_2d, first_wk_train


def _shift_2d_causal(arr: np.ndarray, lag: int) -> np.ndarray:
    """Dịch ma trận 2D `(n_series, n_days)` sang phải đúng `lag` ngày theo từng chuỗi."""
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if lag < arr.shape[1]:
        out[:, lag:] = arr[:, :-lag]
    return out


def _causal_rolling_mean_std(
    shifted_2d: np.ndarray,
    window: int,
    compute_std: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Tính `roll_mean` (và tùy chọn `roll_std` với `ddof=0`) nhân quả trên ma trận đã dịch.

    Khớp hoàn toàn `CausalLagRollingTransformer`: `min_periods=1`, `ddof=0`, và `roll_std` điền
    `0.0` tại các ô chỉ có 0–1 điểm hợp lệ (giống `.std(ddof=0).fillna(0.0)`).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    _, n_days = shifted_2d.shape
    valid = (~np.isnan(shifted_2d)).astype(np.float64)
    zeroed = np.where(np.isnan(shifted_2d), 0.0, shifted_2d).astype(np.float64)

    cs_sum = np.cumsum(zeroed, axis=1)
    cs_cnt = np.cumsum(valid, axis=1)
    if window < n_days:
        w_sum = cs_sum.copy()
        w_sum[:, window:] -= cs_sum[:, :-window]
        w_cnt = cs_cnt.copy()
        w_cnt[:, window:] -= cs_cnt[:, :-window]
    else:
        w_sum = cs_sum
        w_cnt = cs_cnt

    safe_cnt = np.where(w_cnt > 0.0, w_cnt, 1.0)
    mean_f64 = np.where(w_cnt > 0.0, w_sum / safe_cnt, np.nan)
    mean_f32 = mean_f64.astype(np.float32)

    if not compute_std:
        return mean_f32, None

    cs_sq = np.cumsum(zeroed * zeroed, axis=1)
    if window < n_days:
        w_sq = cs_sq.copy()
        w_sq[:, window:] -= cs_sq[:, :-window]
    else:
        w_sq = cs_sq

    # Dùng ddof=0 và kẹp phương sai >= 0.0 tránh nhiễu làm tròn âm nhỏ (~ -1e-12).
    var_f64 = np.where(w_cnt > 0.0, np.maximum(w_sq / safe_cnt - mean_f64 * mean_f64, 0.0), 0.0)
    std_f32 = np.sqrt(var_f64).astype(np.float32)
    return mean_f32, std_f32


def _causal_rolling_max(shifted_2d: np.ndarray, window: int, chunk_days: int = 256) -> np.ndarray:
    """Tính `roll_max` nhân quả theo từng chuỗi trên ma trận đã dịch mà không tốn nhiều RAM."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    n_series, n_days = shifted_2d.shape
    out = np.full((n_series, n_days), np.nan, dtype=np.float32)
    if n_days == 0:
        return out

    padded = np.full((n_series, n_days + window - 1), -np.inf, dtype=np.float32)
    padded[:, window - 1 :] = np.where(np.isnan(shifted_2d), -np.inf, shifted_2d)

    step = max(1, int(chunk_days))
    for start in range(0, n_days, step):
        end = min(start + step, n_days)
        # Cửa sổ trượt độ dài `window` cho đoạn ngày `[start, end)`.
        seg = padded[:, start : end + window - 1]
        win_view = sliding_window_view(seg, window_shape=window, axis=1)
        seg_max = np.max(win_view, axis=-1)
        out[:, start:end] = np.where(np.isneginf(seg_max), np.nan, seg_max)
    return out


def validate_direct_forecast_lag_bounds(
    lags: Sequence[int],
    min_lag: Any,
    *,
    fold_splits: Sequence[Mapping[str, Any]] | None = None,
    d_nums: Sequence[int] | np.ndarray | None = None,
    horizon: Any | None = None,
    embargo_days: Any = 0,
) -> int:
    """Xác thực cận dưới trễ nhân quả (`min_lag`, `lags`) cho dự báo trực tiếp."""
    min_lag_int = validate_positive_int_config(min_lag, "min_lag")
    if isinstance(lags, (str, bytes, Mapping)) or not isinstance(lags, (Sequence, np.ndarray)):
        raise ValueError(
            f"lags must be a non-empty sequence of positive integers, got {type(lags).__name__}"
        )
    lags_tuple = tuple(validate_positive_int_config(v, "lags") for v in lags)
    if not lags_tuple:
        raise ValueError("Causal violation (L3.1): lags must not be empty")
    if min(lags_tuple) < min_lag_int:
        raise ValueError(
            f"Causal violation (L3.1): lags={lags_tuple} must have "
            f"min(lags) >= min_lag={min_lag_int}"
        )

    required_candidates: list[int] = []
    if horizon is not None:
        h_int = validate_positive_int_config(horizon, "horizon")
        e_int = validate_nonneg_int_config(embargo_days, "cv.embargo_days")
        required_candidates.append(h_int + e_int)

    if fold_splits is not None:
        d_arr = np.asarray(d_nums, dtype=np.int64) if d_nums is not None else None
        for sp in fold_splits:
            tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
            va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
            if tr_idx.size == 0 or va_idx.size == 0:
                raise ValueError(
                    f"Fold {sp.get('fold', '?')} must have non-empty train_idx and val_idx"
                )
            idx_gap = int(np.max(va_idx)) - int(np.max(tr_idx))
            if idx_gap < 1:
                raise ValueError(
                    f"Causal split violation on fold {sp.get('fold', '?')}: "
                    f"max(val_idx)={int(np.max(va_idx))} must be > "
                    f"max(train_idx)={int(np.max(tr_idx))}"
                )
            required_candidates.append(idx_gap)

            if d_arr is not None:
                max_tr_day = int(np.max(d_arr[tr_idx]))
                max_va_day = int(np.max(d_arr[va_idx]))
                day_gap = max_va_day - max_tr_day
                if day_gap < 1:
                    raise ValueError(
                        f"Causal day split violation on fold {sp.get('fold', '?')}: "
                        f"max(val_day)={max_va_day} must be > max(train_day)={max_tr_day}"
                    )
                required_candidates.append(day_gap)
            elif "train_days" in sp and "val_days" in sp:
                tr_days_arr = np.asarray(sp["train_days"])
                va_days_arr = np.asarray(sp["val_days"])
                if (
                    tr_days_arr.size > 0
                    and va_days_arr.size > 0
                    and np.issubdtype(tr_days_arr.dtype, np.integer)
                    and np.issubdtype(va_days_arr.dtype, np.integer)
                ):
                    day_gap = int(np.max(va_days_arr)) - int(np.max(tr_days_arr))
                    if day_gap < 1:
                        raise ValueError(
                            f"Causal day split violation on fold {sp.get('fold', '?')}: "
                            f"max(val_days)={int(np.max(va_days_arr))} must be > "
                            f"max(train_days)={int(np.max(tr_days_arr))}"
                        )
                    required_candidates.append(day_gap)

    required_min_lag = max(required_candidates) if required_candidates else 1
    if min_lag_int < required_min_lag or min(lags_tuple) < required_min_lag:
        raise ValueError(
            f"Causal lag leakage violation: direct forecast requires min_lag >= {required_min_lag} "
            f"and min(lags) >= {required_min_lag}, got min_lag={min_lag_int}, lags={lags_tuple}."
        )
    return required_min_lag


def compute_causal_lag_rolling_2d(
    sales_mat: np.ndarray,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    min_lag: int = M5_FORECAST_HORIZON,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    rolling_std_windows: tuple[int, ...] = DEFAULT_ROLLING_STD_WINDOWS,
    required_min_lag: int = 1,
) -> dict[str, np.ndarray]:
    """Tính các đặc trưng trễ, thống kê trượt và gián đoạn nhân quả 2D (`L3.1` & `L3.2`).

    Cưỡng chế `min_lag >= required_min_lag >= 1`, `min(lags) >= min_lag` và `rolling_windows`
    dương. Mọi phép dịch đều thực hiện độc lập trên từng hàng chuỗi `axis=1`, bảo đảm không
    rò rỉ giữa các SKU (`L3.2`) và không nhìn dữ liệu sau `t - min_lag` (`L3.1`).
    """
    req_min_lag = validate_positive_int_config(required_min_lag, "required_min_lag")
    min_lag_int = validate_positive_int_config(min_lag, "min_lag")
    if min_lag_int < req_min_lag:
        raise ValueError(f"min_lag must be >= {req_min_lag}, got {min_lag_int}")
    if isinstance(lags, (str, bytes, Mapping)) or not isinstance(lags, (Sequence, np.ndarray)):
        raise ValueError(
            f"lags must be a non-empty sequence of positive integers, got {type(lags).__name__}"
        )
    lags_tuple = tuple(validate_positive_int_config(v, "lags") for v in lags)
    if not lags_tuple or min(lags_tuple) < min_lag_int:
        raise ValueError(
            f"Causal violation (L3.1): lags={lags_tuple} must be non-empty with "
            f"min(lags) >= {min_lag_int}"
        )
    rolling_tuple = tuple(
        validate_positive_int_config(w, "rolling_windows") for w in rolling_windows
    )

    sales_f32 = np.asarray(sales_mat, dtype=np.float32)
    if sales_f32.ndim != 2 or sales_f32.shape[0] == 0 or sales_f32.shape[1] == 0:
        raise ValueError(f"sales_mat must be a non-empty 2D array; got {sales_f32.shape}")

    _, n_days = sales_f32.shape
    base_shifted = _shift_2d_causal(sales_f32, min_lag_int)

    feats: dict[str, np.ndarray] = {}
    for lag_i in lags_tuple:
        feats[f"lag_{lag_i}"] = (
            base_shifted if lag_i == min_lag_int else _shift_2d_causal(sales_f32, lag_i)
        )

    std_set = {int(w) for w in rolling_std_windows}
    for w_int in rolling_tuple:
        need_std = w_int in std_set
        rm, rs = _causal_rolling_mean_std(base_shifted, window=w_int, compute_std=need_std)
        feats[f"roll_mean_{w_int}"] = rm
        if need_std:
            feats[f"roll_std_{w_int}"] = rs if rs is not None else np.zeros_like(rm)

    feats["roll_max_28"] = _causal_rolling_max(base_shifted, window=28)

    # Tỷ lệ ngày bán bằng 0 trong cửa sổ 28 ngày đã dịch `min_lag` (đặc trưng độ thưa/stockout).
    is_zero_shifted = np.where(
        np.isnan(base_shifted),
        np.nan,
        (base_shifted == 0.0).astype(np.float32),
    ).astype(np.float32)
    zero_rate_28, _ = _causal_rolling_mean_std(is_zero_shifted, window=28, compute_std=False)
    feats["zero_rate_28"] = zero_rate_28

    # Số ngày kể từ lần bán dương gần nhất tính tại mốc nhân quả `t - min_lag`.
    day_grid = np.arange(n_days, dtype=np.int32)[None, :]
    pos_day = np.where(sales_f32 > 0.0, day_grid, -1)
    last_pos = np.maximum.accumulate(pos_day, axis=1)
    gap_days = np.where(last_pos >= 0, day_grid - last_pos, np.nan).astype(np.float32)
    feats["days_since_last_sale"] = _shift_2d_causal(gap_days, min_lag_int)
    return feats


def compute_causal_trend_stockout_2d(
    sales_mat: np.ndarray,
    lag_cache: dict[str, np.ndarray],
    min_lag: int = M5_FORECAST_HORIZON,
    required_min_lag: int | None = None,
) -> dict[str, np.ndarray]:
    """Tính 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`lag >= min_lag`, sạch `L3.1`/`L3.2`)."""
    eff_req = (
        M5_FORECAST_HORIZON
        if required_min_lag is None
        else validate_positive_int_config(required_min_lag, "required_min_lag")
    )
    min_lag_int = validate_positive_int_config(min_lag, "min_lag")
    if min_lag_int < eff_req:
        raise ValueError(f"min_lag must be >= {eff_req}, got {min_lag_int}")

    sales_f32 = np.asarray(sales_mat, dtype=np.float32)
    base_shifted = _shift_2d_causal(sales_f32, min_lag_int)
    n_series, n_days = base_shifted.shape

    def _get_rm(window: int) -> np.ndarray:
        key = f"roll_mean_{window}"
        if key in lag_cache:
            return lag_cache[key]
        rm, _ = _causal_rolling_mean_std(base_shifted, window=window, compute_std=False)
        return rm

    rm7 = _get_rm(7)
    rm14 = _get_rm(14)
    rm56 = _get_rm(56)

    trend_ratio_7_56 = np.where(
        np.isfinite(rm7) & np.isfinite(rm56),
        np.clip((rm7 + 0.1) / (rm56 + 0.1), 0.0, 5.0),
        np.nan,
    ).astype(np.float32)
    trend_ratio_14_56 = np.where(
        np.isfinite(rm14) & np.isfinite(rm56),
        np.clip((rm14 + 0.1) / (rm56 + 0.1), 0.0, 5.0),
        np.nan,
    ).astype(np.float32)

    # Kiểm tra chuỗi 3 ngày 0 liên tiếp nằm HOÀN TOÀN trong cửa sổ 28 ngày [t-27..t] (TV2-P03-06).
    # Chuỗi 3 ngày kết thúc tại u nằm trọn trong [t-27..t] khi và chỉ khi u in [t-25..t] (26 ô).
    # Lưu ý: NaN == 0.0 là False nên NaN không bị coi là doanh số 0 và luôn ngắt chuỗi.
    is_zero_bool = base_shifted == 0.0
    triple_zero = np.zeros((n_series, n_days), dtype=np.uint8)
    if n_days >= 3:
        triple_zero[:, 2:] = (
            is_zero_bool[:, :-2] & is_zero_bool[:, 1:-1] & is_zero_bool[:, 2:]
        )
    del is_zero_bool

    w_end = 26  # 28 - 3 + 1 vị trí kết thúc hợp lệ trong cửa sổ 28 ngày.
    cs_triple = np.cumsum(triple_zero, axis=1, dtype=np.int32)
    del triple_zero
    has_triple_zero_28 = cs_triple > 0
    if w_end < n_days:
        has_triple_zero_28[:, w_end:] = (cs_triple[:, w_end:] - cs_triple[:, :-w_end]) > 0
    del cs_triple

    is_zero_shifted = np.where(
        np.isnan(base_shifted),
        np.nan,
        (base_shifted == 0.0).astype(np.float32),
    ).astype(np.float32)
    zero_rate_56, _ = _causal_rolling_mean_std(is_zero_shifted, window=56, compute_std=False)
    del is_zero_shifted
    suspected_stockout_28 = np.where(
        np.isfinite(rm56)
        & has_triple_zero_28
        & ((rm56 >= 3.0) | ((rm56 >= 1.0) & (zero_rate_56 <= 0.3))),
        1.0,
        0.0,
    ).astype(np.float32)
    del has_triple_zero_28, zero_rate_56

    # Trung bình doanh số chỉ tính trên các ngày bán > 0 trong cửa sổ 28 ngày nhân quả.
    pos_mask = (~np.isnan(base_shifted)) & (base_shifted > 0.0)
    fin_mask = ~np.isnan(base_shifted)
    pos_vals = np.where(pos_mask, base_shifted, 0.0).astype(np.float64)
    cs_sum = np.cumsum(pos_vals, axis=1)
    cs_pos = np.cumsum(pos_mask.astype(np.float64), axis=1)
    cs_fin = np.cumsum(fin_mask.astype(np.float64), axis=1)
    w = 28
    if w < n_days:
        w_sum = cs_sum.copy()
        w_sum[:, w:] -= cs_sum[:, :-w]
        w_pos = cs_pos.copy()
        w_pos[:, w:] -= cs_pos[:, :-w]
        w_fin = cs_fin.copy()
        w_fin[:, w:] -= cs_fin[:, :-w]
    else:
        w_sum, w_pos, w_fin = cs_sum, cs_pos, cs_fin
    safe_pos = np.where(w_pos > 0.0, w_pos, 1.0)
    nonzero_roll_mean_28 = np.where(
        w_fin == 0.0,
        np.nan,
        np.where(w_pos > 0.0, w_sum / safe_pos, 0.0),
    ).astype(np.float32)

    return {
        "trend_ratio_7_56": trend_ratio_7_56,
        "trend_ratio_14_56": trend_ratio_14_56,
        "suspected_stockout_28": suspected_stockout_28,
        "nonzero_roll_mean_28": nonzero_roll_mean_28,
    }


def compute_price_calendar_snap_2d(
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    event_dist_cap: float = 30.0,
    include_daily_momentum: bool = True,
    use_full_calendar_events: bool = False,
) -> dict[str, Any]:
    """Tính các đặc trưng lịch chu kỳ, động lượng giá nhân quả và tương tác `SNAP × cat_id` (`L2`).

    Tuyệt đối không sử dụng cột `sales`: mọi thống kê giá (`price_rel_to_hist`, `price_rel_to_max`,
    `price_momentum*`, `price_rel_to_dept`) đều chỉ nhìn giá từ `d_1` đến đúng ngày hiện tại `t`.
    Khi `use_full_calendar_events=True`, khoảng cách tới/từ sự kiện được tính trên toàn bộ lịch
    `calendar_df` (`d_1..d_1969`, thông tin biết trước công khai) để tránh cắt biên tại `d_1913`.
    """
    n_series, n_days = price_mat.shape
    cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
    cal_sub = cal_indexed.loc[list(day_cols)]

    wday = cal_sub["wday"].to_numpy(dtype=np.float64)
    month = cal_sub["month"].to_numpy(dtype=np.float64)
    wday_angle = 2.0 * np.pi * (wday - 1.0) / 7.0
    month_angle = 2.0 * np.pi * (month - 1.0) / 12.0

    # Trong lịch M5, wday=1 là Thứ Bảy và wday=2 là Chủ Nhật (đã xác nhận ở EDA GĐ 2).
    is_weekend = np.isin(wday.astype(np.int32), (1, 2)).astype(np.float32)

    cap = float(event_dist_cap)
    if use_full_calendar_events:
        # Lịch sự kiện là thông tin biết trước (deterministic calendar), không dùng sales.
        d_nums = calendar_df["d"].astype(str).str.slice(2).astype(np.int32).to_numpy()
        order = np.argsort(d_nums, kind="mergesort")
        cal_full = calendar_df.iloc[order]
        full_days = cal_full["d"].astype(str).to_numpy()
        n_full = len(full_days)
        if "event_name_1" in cal_full.columns:
            has_ev_full = cal_full["event_name_1"].notna().to_numpy(dtype=bool)
        else:
            has_ev_full = np.zeros(n_full, dtype=bool)
        f_idx = np.arange(n_full, dtype=np.int32)
        prev_full = np.maximum.accumulate(np.where(has_ev_full, f_idx, -1))
        d_prev_full = np.where(prev_full >= 0, np.minimum(f_idx - prev_full, cap), cap).astype(
            np.float32
        )
        next_full_rev = np.minimum.accumulate(
            np.where(has_ev_full[::-1], f_idx[::-1], n_full + int(cap))
        )
        next_full = next_full_rev[::-1]
        d_next_full = np.where(next_full < n_full, np.minimum(next_full - f_idx, cap), cap).astype(
            np.float32
        )
        pos_map = {d_str: i for i, d_str in enumerate(full_days)}
        sel = np.array([pos_map[str(d)] for d in day_cols], dtype=np.int32)
        days_since_prev = d_prev_full[sel]
        days_to_next = d_next_full[sel]
    else:
        # Khoảng cách xác định trong phạm vi `day_cols` (giữ bit-identical cho E05..E09).
        if "event_name_1" in cal_sub.columns:
            has_event = cal_sub["event_name_1"].notna().to_numpy(dtype=bool)
        else:
            has_event = np.zeros(n_days, dtype=bool)
        day_idx = np.arange(n_days, dtype=np.int32)
        prev_ev = np.maximum.accumulate(np.where(has_event, day_idx, -1))
        days_since_prev = np.where(prev_ev >= 0, np.minimum(day_idx - prev_ev, cap), cap).astype(
            np.float32
        )
        next_ev_rev = np.minimum.accumulate(
            np.where(has_event[::-1], day_idx[::-1], n_days + int(cap))
        )
        next_ev = next_ev_rev[::-1]
        days_to_next = np.where(next_ev < n_days, np.minimum(next_ev - day_idx, cap), cap).astype(
            np.float32
        )

    # Động lượng & chuẩn hóa giá nhân quả 2D trên `price_mat` (chỉ nhìn <= t, không dùng sales).
    p_f64 = np.asarray(price_mat, dtype=np.float64)
    valid_p = (~np.isnan(p_f64)) & (p_f64 > 0.0)
    safe_p = np.where(valid_p, p_f64, 0.0)
    cum_sum = np.cumsum(safe_p, axis=1)
    cum_cnt = np.cumsum(valid_p.astype(np.float64), axis=1)
    exp_mean = np.where(cum_cnt > 0.0, cum_sum / np.where(cum_cnt > 0.0, cum_cnt, 1.0), np.nan)
    price_rel_to_hist = np.where(
        valid_p & (exp_mean > 0.0),
        (p_f64 / np.where(exp_mean > 0.0, exp_mean, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Giá đỉnh tích lũy nhân quả: < 0 khi đang giảm giá / khuyến mãi (promo proxy).
    exp_max = np.maximum.accumulate(np.where(valid_p, p_f64, 0.0), axis=1)
    price_rel_to_max = np.where(
        valid_p & (exp_max > 0.0),
        (p_f64 / np.where(exp_max > 0.0, exp_max, 1.0)) - 1.0,
        0.0,
    ).astype(np.float32)

    # Động lượng giá theo ngày (`shift(1)`, tùy chọn tiết kiệm RAM) và tuần (`shift(7)`).
    price_momentum: np.ndarray | None = None
    if include_daily_momentum:
        prev_1d = np.full_like(p_f64, np.nan)
        if n_days > 1:
            prev_1d[:, 1:] = p_f64[:, :-1]
        valid_p1 = valid_p & (~np.isnan(prev_1d)) & (prev_1d > 0.0)
        price_momentum = np.where(
            valid_p1,
            (p_f64 - prev_1d) / np.where(valid_p1, prev_1d, 1.0),
            0.0,
        ).astype(np.float32)

    prev_7d = np.full_like(p_f64, np.nan)
    if n_days > 7:
        prev_7d[:, 7:] = p_f64[:, :-7]
    valid_p7 = valid_p & (~np.isnan(prev_7d)) & (prev_7d > 0.0)
    price_momentum_7d = np.where(
        valid_p7,
        (p_f64 - prev_7d) / np.where(valid_p7, prev_7d, 1.0),
        0.0,
    ).astype(np.float32)

    # Tỷ số giá tương đối so với trung bình cùng `dept_id` tại đúng ngày `t` (không dùng `sales`).
    dept_vals = sales_val_df["dept_id"].astype(str).to_numpy()
    dept_cats = sorted(set(dept_vals.tolist()))
    dept_codes = pd.Categorical(dept_vals, categories=dept_cats).codes
    price_rel_to_dept = np.zeros((n_series, n_days), dtype=np.float32)
    for d_code in range(len(dept_cats)):
        d_mask = dept_codes == d_code
        if not d_mask.any():
            continue
        sub_p = p_f64[d_mask]
        sub_v = valid_p[d_mask]
        cnt_t = np.sum(sub_v, axis=0)
        sum_t = np.sum(np.where(sub_v, sub_p, 0.0), axis=0)
        mean_t = np.where(cnt_t > 0, sum_t / np.where(cnt_t > 0, cnt_t, 1.0), np.nan)
        ok = sub_v & (mean_t[None, :] > 0.0)
        rel = np.where(ok, (sub_p / np.where(ok, mean_t[None, :], 1.0)) - 1.0, 0.0)
        price_rel_to_dept[d_mask] = rel.astype(np.float32)

    # Mảng tĩnh phục vụ tính nhanh `snap_active` và `snap × cat_id` theo bang & ngành hàng của SKU.
    state_arr = sales_val_df["state_id"].astype(str).to_numpy()
    cat_arr = sales_val_df["cat_id"].astype(str).to_numpy()
    state_idx = np.where(state_arr == "CA", 0, np.where(state_arr == "TX", 1, 2)).astype(np.int8)
    # Bảo vệ trường hợp bảng tổng hợp có tên bang khác ngoài CA/TX/WI: quy về CA=0.
    state_known = np.isin(state_arr, ("CA", "TX", "WI"))
    state_idx = np.where(state_known, state_idx, -1).astype(np.int8)

    snap_by_state = np.vstack(
        [
            cal_sub["snap_CA"].to_numpy(dtype=np.float32),
            cal_sub["snap_TX"].to_numpy(dtype=np.float32),
            cal_sub["snap_WI"].to_numpy(dtype=np.float32),
        ]
    )  # shape (3, n_days)

    mat_2d: dict[str, np.ndarray] = {
        "price_rel_to_hist": price_rel_to_hist,
        "price_momentum_7d": price_momentum_7d,
        "price_rel_to_max": price_rel_to_max,
        "price_rel_to_dept": price_rel_to_dept,
    }
    if price_momentum is not None:
        mat_2d["price_momentum"] = price_momentum

    return {
        "day_1d": {
            "wday_sin": np.sin(wday_angle).astype(np.float32),
            "wday_cos": np.cos(wday_angle).astype(np.float32),
            "month_sin": np.sin(month_angle).astype(np.float32),
            "month_cos": np.cos(month_angle).astype(np.float32),
            "is_weekend": is_weekend,
            "days_since_prev_event": days_since_prev,
            "days_to_next_event": days_to_next,
        },
        "mat_2d": mat_2d,
        "snap_by_state": snap_by_state,
        "state_snap_idx": state_idx,
        "is_foods": (cat_arr == "FOODS").astype(np.float32),
        "is_hobbies": (cat_arr == "HOBBIES").astype(np.float32),
        "is_household": (cat_arr == "HOUSEHOLD").astype(np.float32),
    }


def compute_in_fold_loo_te(
    train_groups: np.ndarray,
    train_y: np.ndarray,
    val_groups: np.ndarray,
    n_groups: int,
    smoothing: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính mã hóa mục tiêu Leave-One-Out (`L1.2`) vector hóa bằng `np.bincount`.

    Khớp công thức toán học của `InFoldTargetEncoder.fit_transform()` trên Train và
    `InFoldTargetEncoder.transform()` trên Val (nhóm chưa thấy hoặc `g < 0` về `global_mean`).

    Tham số:
        train_groups: Mảng chỉ số nhóm nguyên `0..n_groups-1` của tập Train fold.
        train_y: Mảng nhãn doanh số `y` tương ứng của tập Train fold.
        val_groups: Mảng chỉ số nhóm nguyên của tập Val fold (`-1` nếu khóa chưa thấy ở Train).
        n_groups: Tổng số mã nhóm hợp lệ ở Train fold.
        smoothing: Hệ số làm mượt m-estimate (`>= 0.0`).

    Trả về:
        Bộ `(te_train_f32, te_val_f32)` kiểu `float32`.
    """
    if smoothing < 0.0:
        raise ValueError(f"smoothing must be >= 0.0, got {smoothing}")
    if len(train_groups) == 0 or len(train_groups) != len(train_y):
        raise ValueError("train_groups and train_y must be non-empty and of equal length")

    g_tr = np.asarray(train_groups, dtype=np.int64)
    if int(g_tr.min()) < 0:
        raise ValueError(f"train_groups must be non-negative; got min={int(g_tr.min())}")
    y_tr = np.asarray(train_y, dtype=np.float64)
    g_va = np.asarray(val_groups, dtype=np.int64)
    n_g = max(int(n_groups), int(g_tr.max()) + 1)

    global_mean = float(np.mean(y_tr))
    g_sums = np.bincount(g_tr, weights=y_tr, minlength=n_g).astype(np.float64)
    g_cnts = np.bincount(g_tr, minlength=n_g).astype(np.float64)

    # Train: LOO trừ đúng y_i khỏi cả thống kê nhóm lẫn prior toàn cục mu[-i] (TV2-P03-08).
    n_rows = len(y_tr)
    if n_rows <= 1:
        # Với N = 1 không còn dòng nào khác nên dùng hằng số dự phòng 0.0 độc lập với y[0].
        te_tr = np.zeros(n_rows, dtype=np.float32)
    else:
        total_sum = float(np.sum(y_tr))
        mu_minus_i = (total_sum - y_tr) / float(n_rows - 1)
        row_sums = g_sums[g_tr]
        row_cnts = g_cnts[g_tr]
        loo_denom = (row_cnts - 1.0) + smoothing
        invalid_mask = (row_cnts <= 1.0) | (loo_denom <= 0.0)
        safe_loo_denom = np.where(invalid_mask, 1.0, loo_denom)
        te_tr = np.where(
            invalid_mask,
            mu_minus_i,
            ((row_sums - y_tr) + smoothing * mu_minus_i) / safe_loo_denom,
        ).astype(np.float32)

    # Val: dùng thống kê đầy đủ của Train fold; nhóm chưa thấy (cnt==0 hoặc g<0) -> global_mean.
    val_denom = g_cnts + smoothing
    safe_val_denom = np.where(val_denom > 0.0, val_denom, 1.0)
    val_lookup = np.where(
        (g_cnts > 0.0) & (val_denom > 0.0),
        (g_sums + smoothing * global_mean) / safe_val_denom,
        global_mean,
    )
    in_bounds = (g_va >= 0) & (g_va < n_g)
    safe_g_va = np.where(in_bounds, g_va, 0)
    te_va = np.where(in_bounds, val_lookup[safe_g_va], global_mean).astype(np.float32)
    return te_tr, te_va


class Stage4FeatureStore:
    """Kho dựng đặc trưng Giai đoạn 4 tiết kiệm RAM, không rò rỉ (`L1.1`–`L3.2`).

    Mở rộng trực tiếp nền 17 đặc trưng tĩnh + lịch + giá của `E01FeatureBuilder` với 4 công tắc
    độc lập phục vụ chuỗi thí nghiệm 1-biến `E02..E09`:
    - `filter_structural_zeros` (`E02`)
    - `use_lag_rolling` (`E03`)
    - `use_loo_te` (`E04`)
    - `use_price_snap_interactions` (`E05`)
    """

    def __init__(
        self,
        sales_val_df: pd.DataFrame,
        calendar_df: pd.DataFrame,
        sales_mat: np.ndarray,
        price_mat: np.ndarray,
        day_cols: Sequence[str],
        lags: tuple[int, ...] = DEFAULT_LAGS,
        min_lag: int = M5_FORECAST_HORIZON,
        rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
        te_smoothing: float = 10.0,
        event_dist_cap: float = 30.0,
        required_min_lag: int | None = None,
    ) -> None:
        """Khởi tạo bộ mã hóa tĩnh, vector lịch và cache lười cho các đặc trưng 2D."""
        self.sales_val_df = sales_val_df
        self.calendar_df = calendar_df
        self.sales_mat = np.asarray(sales_mat, dtype=np.float32)
        self.price_mat = np.asarray(price_mat, dtype=np.float32)
        self.day_cols = list(day_cols)
        self.n_series, self.n_days = self.sales_mat.shape
        if isinstance(lags, (str, bytes, Mapping)) or not isinstance(lags, (Sequence, np.ndarray)):
            raise ValueError(
                f"lags must be a sequence of positive integers, got {type(lags).__name__}"
            )
        self.lags = tuple(validate_positive_int_config(v, "lags") for v in lags)
        self.min_lag = validate_positive_int_config(min_lag, "min_lag")
        if self.lags and min(self.lags) < self.min_lag:
            raise ValueError(
                f"Causal violation (L3.1): lags={self.lags} must have "
                f"min(lags) >= min_lag={self.min_lag}"
            )
        if isinstance(rolling_windows, (str, bytes, Mapping)) or not isinstance(
            rolling_windows, (Sequence, np.ndarray)
        ):
            raise ValueError(
                "rolling_windows must be a sequence of positive integers, "
                f"got {type(rolling_windows).__name__}"
            )
        self.rolling_windows = tuple(
            validate_positive_int_config(w, "rolling_windows") for w in rolling_windows
        )
        if required_min_lag is not None:
            req_ml = validate_positive_int_config(required_min_lag, "required_min_lag")
            if self.min_lag < req_ml or (self.lags and min(self.lags) < req_ml):
                raise ValueError(
                    f"Causal lag leakage violation: required min_lag >= {req_ml}, "
                    f"got min_lag={self.min_lag}, lags={self.lags}."
                )
            self.required_min_lag: int | None = req_ml
        else:
            self.required_min_lag = None
        self.e03_feature_names = build_e03_lag_rolling_names(
            lags=self.lags,
            rolling_windows=self.rolling_windows,
        )
        self.te_smoothing = float(te_smoothing)
        self.event_dist_cap = float(event_dist_cap)

        if self.price_mat.shape != (self.n_series, self.n_days):
            raise ValueError(
                f"price_mat shape {self.price_mat.shape} != sales_mat shape {self.sales_mat.shape}"
            )

        # Mã hóa 5 cột danh mục tĩnh theo thứ tự từ điển tăng dần khớp tuyệt đối E01FeatureBuilder.
        self.static_codes_f32: list[np.ndarray] = []
        self.static_codes_i32: dict[str, np.ndarray] = {}
        self.static_cardinalities: dict[str, int] = {}
        for col in E01_STATIC_CATEGORICAL_COLS:
            str_vals = sales_val_df[col].astype(str)
            cats = sorted(str_vals.unique().tolist())
            codes = pd.Categorical(str_vals, categories=cats).codes.astype(np.int32)
            self.static_codes_i32[col] = codes
            self.static_codes_f32.append(codes.astype(np.float32))
            self.static_cardinalities[col] = len(cats)

        cal_indexed = calendar_df.set_index(calendar_df["d"].astype(str))
        cal_sub = cal_indexed.loc[self.day_cols]
        parsed_dates = pd.to_datetime(cal_sub["date"])

        self.day_wm_yr_wk = cal_sub["wm_yr_wk"].to_numpy(dtype=np.int32)
        self.wday_i32 = cal_sub["wday"].to_numpy(dtype=np.int32)
        self.wday = self.wday_i32.astype(np.float32)
        self.month = cal_sub["month"].to_numpy(dtype=np.float32)
        self.year = cal_sub["year"].to_numpy(dtype=np.float32)
        self.mday = parsed_dates.dt.day.to_numpy(dtype=np.float32)
        self.snap_ca = cal_sub["snap_CA"].to_numpy(dtype=np.float32)
        self.snap_tx = cal_sub["snap_TX"].to_numpy(dtype=np.float32)
        self.snap_wi = cal_sub["snap_WI"].to_numpy(dtype=np.float32)

        self.raw_events: dict[str, np.ndarray] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            if ev_col in cal_sub.columns:
                raw_series = cal_sub[ev_col]
                filled = raw_series.astype(object).where(raw_series.notna(), "NONE")
                self.raw_events[ev_col] = filled.astype(str).to_numpy()
            else:
                self.raw_events[ev_col] = np.full(self.n_days, "NONE", dtype=object)

        # Cache lười để chỉ cấp phát RAM cho E03/E05/E11 khi thí nghiệm thực sự bật nhóm đó.
        self._lag_rolling_cache: dict[str, np.ndarray] | None = None
        self._price_snap_cache: dict[str, Any] | None = None
        self._price_snap_full_cal_cache: dict[str, Any] | None = None
        self._trend_stockout_cache: dict[str, np.ndarray] | None = None

    def feature_names_for_spec(self, spec: Stage4FeatureSpec) -> list[str]:
        """Trả về danh sách tên đặc trưng tương ứng `spec` và cấu hình `lags`/`rolling_windows`."""
        return spec.feature_names(lags=self.lags, rolling_windows=self.rolling_windows)

    def _ensure_lag_rolling_cache(
        self, required_min_lag: int | None = None
    ) -> dict[str, np.ndarray]:
        """Khởi tạo lười các ma trận đặc trưng trễ/trượt nhân quả 2D (`E03`)."""
        eff_req = (
            required_min_lag
            if required_min_lag is not None
            else (self.required_min_lag if self.required_min_lag is not None else 1)
        )
        eff_req = validate_positive_int_config(eff_req, "required_min_lag")
        if self.min_lag < eff_req or (self.lags and min(self.lags) < eff_req):
            raise ValueError(
                f"Causal lag leakage violation: required min_lag >= {eff_req}, "
                f"got min_lag={self.min_lag}, lags={self.lags}."
            )
        if self._lag_rolling_cache is None:
            self._lag_rolling_cache = compute_causal_lag_rolling_2d(
                self.sales_mat,
                lags=self.lags,
                min_lag=self.min_lag,
                rolling_windows=self.rolling_windows,
                required_min_lag=eff_req,
            )
        return self._lag_rolling_cache

    def _ensure_trend_stockout_cache(
        self, required_min_lag: int | None = None
    ) -> dict[str, np.ndarray]:
        """Khởi tạo lười 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`E11`)."""
        eff_req = required_min_lag if required_min_lag is not None else self.required_min_lag
        if eff_req is not None:
            eff_req = validate_positive_int_config(eff_req, "required_min_lag")
            if self.min_lag < eff_req:
                raise ValueError(
                    f"Causal lag leakage violation: required min_lag >= {eff_req}, "
                    f"got min_lag={self.min_lag}."
                )
        lag_cache = self._ensure_lag_rolling_cache(required_min_lag=eff_req)
        if self._trend_stockout_cache is None:
            self._trend_stockout_cache = compute_causal_trend_stockout_2d(
                self.sales_mat,
                lag_cache=lag_cache,
                min_lag=self.min_lag,
                required_min_lag=eff_req,
            )
        return self._trend_stockout_cache

    def _ensure_price_snap_cache(self, use_full_calendar_events: bool = False) -> dict[str, Any]:
        """Khởi tạo lười nhóm đặc trưng giá, lịch chu kỳ và SNAP × `cat_id` (`E05`/`E11`)."""
        if use_full_calendar_events:
            if self._price_snap_full_cal_cache is None:
                self._price_snap_full_cal_cache = compute_price_calendar_snap_2d(
                    sales_val_df=self.sales_val_df,
                    calendar_df=self.calendar_df,
                    price_mat=self.price_mat,
                    day_cols=self.day_cols,
                    event_dist_cap=self.event_dist_cap,
                    include_daily_momentum=False,
                    use_full_calendar_events=True,
                )
            return self._price_snap_full_cal_cache
        if self._price_snap_cache is None:
            self._price_snap_cache = compute_price_calendar_snap_2d(
                sales_val_df=self.sales_val_df,
                calendar_df=self.calendar_df,
                price_mat=self.price_mat,
                day_cols=self.day_cols,
                event_dist_cap=self.event_dist_cap,
                include_daily_momentum=False,
                use_full_calendar_events=False,
            )
        return self._price_snap_cache

    def _fit_event_vocabs(self, train_col_indices: np.ndarray) -> dict[str, dict[str, int]]:
        """Học từ điển mã hóa sự kiện chỉ trên tập Train của fold hiện tại (`L1.2`)."""
        vocabs: dict[str, dict[str, int]] = {}
        for ev_col in E01_EVENT_CATEGORICAL_COLS:
            tr_vals = self.raw_events[ev_col][train_col_indices]
            uniq = sorted(set(tr_vals.tolist()) | {"NONE"})
            ordered = ["NONE"] + [v for v in uniq if v != "NONE"]
            vocabs[ev_col] = {val: idx for idx, val in enumerate(ordered)}
        return vocabs

    def build_fold_matrices(
        self,
        train_col_indices: np.ndarray,
        val_col_indices: np.ndarray,
        spec: Stage4FeatureSpec,
    ) -> dict[str, Any]:
        """Dựng trực tiếp `(X_tr, y_tr, X_va, y_va)` gọn RAM cho 1 fold theo `spec`.

        Bố cục thứ tự dòng khớp hoàn toàn `E01FeatureBuilder`: ngày-ngoài / chuỗi-trong.
        """
        tr_idx = np.asarray(train_col_indices, dtype=np.int64)
        va_idx = np.asarray(val_col_indices, dtype=np.int64)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            raise ValueError(
                f"train_col_indices (len={len(tr_idx)}) and val_col_indices (len={len(va_idx)}) "
                "must both be non-empty."
            )
        # PT02-L1-03: Kiểm tra trực tiếp từng ngày dự báo với mọi đặc trưng phụ thuộc doanh số:
        # bắt buộc `t - lag <= max(train_idx)` với mọi `t in val_idx`
        # (tức `min_lag >= max(va_idx) - max(tr_idx)`).
        fold_required_min_lag: int | None = None
        if spec.use_lag_rolling or spec.use_trend_stockout_features:
            max_tr = int(np.max(tr_idx))
            max_va = int(np.max(va_idx))
            required_min_lag = max_va - max_tr
            if required_min_lag < 1:
                raise ValueError(
                    f"Causal split violation: max(val_idx)={max_va} must be > "
                    f"max(train_idx)={max_tr}."
                )
            eff_min_lag = min([int(self.min_lag), *(int(x) for x in self.lags)])
            if int(self.min_lag) < required_min_lag or eff_min_lag < required_min_lag:
                raise ValueError(
                    f"Causal lag leakage violation (PT02-L1-03): direct forecast requires "
                    f"t - lag <= max(train_idx)={max_tr} for all val days up to "
                    f"max(val_idx)={max_va} (required min_lag >= {required_min_lag}), "
                    f"but got min_lag={self.min_lag}, lags={self.lags}."
                )
            fold_required_min_lag = required_min_lag
        n_s = self.n_series
        n_tr_days = len(tr_idx)
        n_va_days = len(va_idx)

        feature_names = self.feature_names_for_spec(spec)
        n_features = len(feature_names)
        vocabs = self._fit_event_vocabs(tr_idx)

        # 1. Xác định các cặp (vị trí ngày trong tr_idx, chỉ số chuỗi) được giữ lại ở Train.
        if spec.filter_structural_zeros:
            tr_active_2d, _ = compute_train_release_mask(
                self.price_mat,
                self.day_wm_yr_wk,
                tr_idx,
            )
            tr_active_T = np.ascontiguousarray(tr_active_2d.T)
            act_d_pos, act_s_pos = np.nonzero(tr_active_T)
            act_d_pos = act_d_pos.astype(np.int32)
            act_s_pos = act_s_pos.astype(np.int32)
            n_tr_rows = int(len(act_d_pos))
            y_tr = self.sales_mat[:, tr_idx].T[tr_active_T].astype(np.float32, copy=False)
        else:
            tr_active_T = None
            n_tr_rows = n_tr_days * n_s
            act_d_pos = np.repeat(np.arange(n_tr_days, dtype=np.int32), n_s)
            act_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_tr_days)
            y_tr = self.sales_mat[:, tr_idx].T.reshape(-1).astype(np.float32, copy=False)

        n_va_rows = n_va_days * n_s
        va_d_pos = np.repeat(np.arange(n_va_days, dtype=np.int32), n_s)
        va_s_pos = np.tile(np.arange(n_s, dtype=np.int32), n_va_days)
        y_va = self.sales_mat[:, va_idx].T.reshape(-1).astype(np.float32, copy=False)

        X_tr = np.empty((n_tr_rows, n_features), dtype=np.float32)
        X_va = np.empty((n_va_rows, n_features), dtype=np.float32)

        # 2. Điền 17 đặc trưng nền E01 (cột 0..16).
        for j, static_arr in enumerate(self.static_codes_f32):
            X_tr[:, j] = static_arr[act_s_pos]
            X_va[:, j] = static_arr[va_s_pos]

        def _encode_ev(ev_col: str, col_idx: np.ndarray, unknown_val: int = 0) -> np.ndarray:
            vmap = vocabs[ev_col]
            vals = self.raw_events[ev_col][col_idx]
            return np.array([vmap.get(str(v), unknown_val) for v in vals], dtype=np.int32)

        ev1_tr_codes = _encode_ev("event_name_1", tr_idx, unknown_val=0)
        ev1_va_codes_feat = _encode_ev("event_name_1", va_idx, unknown_val=0)
        # Dùng -1 cho sự kiện Val chưa từng xuất hiện ở Train khi tính LOO TE `te_item_event`.
        ev1_va_codes_te = _encode_ev("event_name_1", va_idx, unknown_val=-1)

        cal_tr_list = (
            self.wday[tr_idx],
            self.month[tr_idx],
            self.year[tr_idx],
            self.mday[tr_idx],
            ev1_tr_codes.astype(np.float32),
            _encode_ev("event_type_1", tr_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", tr_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", tr_idx, 0).astype(np.float32),
            self.snap_ca[tr_idx],
            self.snap_tx[tr_idx],
            self.snap_wi[tr_idx],
        )
        cal_va_list = (
            self.wday[va_idx],
            self.month[va_idx],
            self.year[va_idx],
            self.mday[va_idx],
            ev1_va_codes_feat.astype(np.float32),
            _encode_ev("event_type_1", va_idx, 0).astype(np.float32),
            _encode_ev("event_name_2", va_idx, 0).astype(np.float32),
            _encode_ev("event_type_2", va_idx, 0).astype(np.float32),
            self.snap_ca[va_idx],
            self.snap_tx[va_idx],
            self.snap_wi[va_idx],
        )
        for j, (c_tr, c_va) in enumerate(zip(cal_tr_list, cal_va_list), start=5):
            X_tr[:, j] = c_tr[act_d_pos]
            X_va[:, j] = c_va[va_d_pos]

        def _extract_2d(mat_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tr_slice = mat_2d[:, tr_idx].T
            tr_vec = tr_slice[tr_active_T] if tr_active_T is not None else tr_slice.reshape(-1)
            va_vec = mat_2d[:, va_idx].T.reshape(-1)
            return tr_vec, va_vec

        X_tr[:, 16], X_va[:, 16] = _extract_2d(self.price_mat)
        col_ptr = 17

        # 3. Nhóm E03: các đặc trưng trễ & trượt nhân quả (lag >= min_lag).
        if spec.use_lag_rolling:
            lag_cache = self._ensure_lag_rolling_cache(required_min_lag=fold_required_min_lag)
            for fname in self.e03_feature_names:
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(lag_cache[fname])
                col_ptr += 1

        # 4. Nhóm E04: 4 đặc trưng mã hóa mục tiêu LOO nội fold (L1.2).
        if spec.use_loo_te:
            item_codes = self.static_codes_i32["item_id"]
            dept_codes = self.static_codes_i32["dept_id"]
            store_codes = self.static_codes_i32["store_id"]
            n_items = self.static_cardinalities["item_id"]
            n_depts = self.static_cardinalities["dept_id"]
            n_stores = self.static_cardinalities["store_id"]

            wday_tr_0 = self.wday_i32[tr_idx] - 1
            wday_va_0 = self.wday_i32[va_idx] - 1

            # (a) te_item_store: mỗi hàng trong sales_mat là một cặp (item_id, store_id) duy nhất.
            te_tr_0, te_va_0 = compute_in_fold_loo_te(
                train_groups=act_s_pos,
                train_y=y_tr,
                val_groups=va_s_pos,
                n_groups=n_s,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_0
            X_va[:, col_ptr] = te_va_0
            col_ptr += 1

            # (b) te_dept_store_wday: (dept_id, store_id, wday).
            ds_codes = dept_codes * n_stores + store_codes
            g_dsw_tr = ds_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_dsw_va = ds_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_1, te_va_1 = compute_in_fold_loo_te(
                train_groups=g_dsw_tr,
                train_y=y_tr,
                val_groups=g_dsw_va,
                n_groups=n_depts * n_stores * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_1
            X_va[:, col_ptr] = te_va_1
            col_ptr += 1

            # (c) te_item_wday: (item_id, wday).
            g_iw_tr = item_codes[act_s_pos] * 7 + wday_tr_0[act_d_pos]
            g_iw_va = item_codes[va_s_pos] * 7 + wday_va_0[va_d_pos]
            te_tr_2, te_va_2 = compute_in_fold_loo_te(
                train_groups=g_iw_tr,
                train_y=y_tr,
                val_groups=g_iw_va,
                n_groups=n_items * 7,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_2
            X_va[:, col_ptr] = te_va_2
            col_ptr += 1

            # (d) te_item_event: (item_id, event_name_1) với sự kiện lạ ở Val -> -1 (global_mean).
            n_ev1 = len(vocabs["event_name_1"])
            g_ie_tr = item_codes[act_s_pos] * n_ev1 + ev1_tr_codes[act_d_pos]
            ev1_va_expanded = ev1_va_codes_te[va_d_pos]
            g_ie_va = np.where(
                ev1_va_expanded >= 0,
                item_codes[va_s_pos] * n_ev1 + ev1_va_expanded,
                -1,
            )
            te_tr_3, te_va_3 = compute_in_fold_loo_te(
                train_groups=g_ie_tr,
                train_y=y_tr,
                val_groups=g_ie_va,
                n_groups=n_items * n_ev1,
                smoothing=self.te_smoothing,
            )
            X_tr[:, col_ptr] = te_tr_3
            X_va[:, col_ptr] = te_va_3
            col_ptr += 1

        # 5. Nhóm E05: 7 đặc trưng giá nhân quả, SNAP × cat_id & khoảng cách sự kiện (L2 sạch).
        if spec.use_price_snap_interactions:
            ps_cache = self._ensure_price_snap_cache(
                use_full_calendar_events=spec.use_full_calendar_events
            )
            day_1d = ps_cache["day_1d"]
            mat_2d = ps_cache["mat_2d"]

            for name_2d in (
                "price_rel_to_hist",
                "price_momentum_7d",
                "price_rel_to_max",
                "price_rel_to_dept",
            ):
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(mat_2d[name_2d])
                col_ptr += 1

            # Tương tác SNAP theo đúng bang của chuỗi và ngành hàng chính `FOODS`.
            snap_by_state = ps_cache["snap_by_state"]  # (3, n_days)
            st_idx = ps_cache["state_snap_idx"]  # (n_series,)
            snap_tr_s = snap_by_state[:, tr_idx]
            snap_va_s = snap_by_state[:, va_idx]

            tr_st = st_idx[act_s_pos]
            va_st = st_idx[va_s_pos]
            snap_act_tr = np.where(
                tr_st >= 0,
                snap_tr_s[np.maximum(tr_st, 0), act_d_pos],
                0.0,
            ).astype(np.float32)
            snap_act_va = np.where(
                va_st >= 0,
                snap_va_s[np.maximum(va_st, 0), va_d_pos],
                0.0,
            ).astype(np.float32)

            X_tr[:, col_ptr] = snap_act_tr
            X_va[:, col_ptr] = snap_act_va
            col_ptr += 1

            foods_vec = ps_cache["is_foods"]
            X_tr[:, col_ptr] = snap_act_tr * foods_vec[act_s_pos]
            X_va[:, col_ptr] = snap_act_va * foods_vec[va_s_pos]
            col_ptr += 1

            ev_dist_arr = day_1d["days_to_next_event"]
            X_tr[:, col_ptr] = ev_dist_arr[tr_idx][act_d_pos]
            X_va[:, col_ptr] = ev_dist_arr[va_idx][va_d_pos]
            col_ptr += 1

        # 6. Nhóm E11: 4 đặc trưng xu hướng & nghi hết hàng nhân quả (`lag >= min_lag`).
        if spec.use_trend_stockout_features:
            ts_cache = self._ensure_trend_stockout_cache(required_min_lag=fold_required_min_lag)
            for fname in E11_TREND_STOCKOUT_NAMES:
                X_tr[:, col_ptr], X_va[:, col_ptr] = _extract_2d(ts_cache[fname])
                col_ptr += 1

        if col_ptr != n_features:
            raise RuntimeError(f"Feature column pointer mismatch: filled {col_ptr} != {n_features}")

        return {
            "X_tr": X_tr,
            "y_tr": y_tr,
            "X_va": X_va,
            "y_va": y_va,
            "feature_names": feature_names,
            "categorical_indices": spec.categorical_indices(),
            "n_train_rows": n_tr_rows,
            "n_val_rows": n_va_rows,
        }


def _resolve_stage4_config(
    config: dict[str, Any] | None,
    paths: M5Paths,
) -> dict[str, Any]:
    """Hợp nhất cấu hình `base` + `cv_temporal` + `baseline` + `local` + `stage4` + `config`."""
    return _load_layered_config(
        paths,
        extra_filenames=("cv_temporal.yaml", "baseline.yaml", "local.yaml", "stage4.yaml"),
        override=config,
    )


_ACTIVE_SESSION_OOF_SINK: contextvars.ContextVar[dict[str, tuple[np.ndarray, str]] | None] = (
    contextvars.ContextVar("_ACTIVE_SESSION_OOF_SINK", default=None)
)


def _save_experiment_artifacts(
    exp_id: str,
    model_name: str,
    hypothesis: str,
    oof_preds: np.ndarray,
    fold_wrmsse: list[float],
    fold_level_wrmsse: dict[int, dict[int, float]],
    train_time_sec: float | None,
    peak_ram_mb: float | None,
    decision: Literal["keep", "discard", "baseline"],
    notes: str,
    extra_meta: dict[str, Any],
    paths: M5Paths,
    thresholds: dict[str, Any],
    log_to_csv: bool = True,
    oof_filename: str | None = None,
    meta_filename: str | None = None,
    price_mat: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    require_release_zero_compliance: bool = False,
    reconciliation_version: str | None = None,
    ensemble_selection_version: str | None = None,
    l9_weight_window_version: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
    save_models: bool | None = None,
) -> dict[str, Any]:
    """Lưu mảng OOF `.npy`, metadata `.json`, kiểm tra tuân thủ OOF & Satisficing và ghi CSV."""
    oof_arr = np.asarray(oof_preds, dtype=np.float64)
    oof_ok, oof_reason = validate_oof_array(oof_arr, require_non_negative=True)
    if not oof_ok:
        raise ValueError(f"[{exp_id}] Invalid OOF predictions before saving: {oof_reason}")

    oof_audit: dict[str, Any] | None = None
    if price_mat is not None and fold_splits is not None:
        oof_audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
        if require_release_zero_compliance and not oof_audit["compliant"]:
            raise ValueError(
                f"[{exp_id}] OOF failed causal structural-zero compliance before saving: "
                f"n_unreleased_nonzero={oof_audit['n_unreleased_nonzero']}, "
                f"per_fold_positive={oof_audit['per_fold_positive']}"
            )
    elif require_release_zero_compliance:
        raise ValueError(
            f"[{exp_id}] price_mat and fold_splits are required when "
            "require_release_zero_compliance=True"
        )

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    oof_path = paths.models_dir / (oof_filename or f"oof_{slug}_{model_name}.npy")
    meta_path = paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
    oof_f32 = oof_preds.astype(np.float32)
    _atomic_save_npy(oof_path, oof_f32)
    oof_sha256 = compute_file_sha256(oof_path)
    oof_sink = _ACTIVE_SESSION_OOF_SINK.get()
    if oof_sink is not None:
        oof_sink[exp_id] = (oof_f32, oof_sha256)

    if not fold_wrmsse:
        raise ValueError(f"[{exp_id}] fold_wrmsse must be non-empty before saving artifacts.")
    for f_idx, f_score in enumerate(fold_wrmsse):
        if not is_valid_finite_nonneg_number(f_score):
            raise ValueError(
                f"[{exp_id}] Invalid fold_wrmsse[{f_idx}]={f_score!r}; "
                "refusing to save experiment artifacts."
            )

    val_mean = float(np.mean(fold_wrmsse))
    val_std = float(np.std(fold_wrmsse))
    min_pred = float(np.min(oof_arr))
    all_preds_finite = bool(np.isfinite(oof_arr).all())
    sat_metrics: dict[str, Any] = {
        "train_time_sec": (None if train_time_sec is None else float(train_time_sec)),
        "peak_ram_mb": (None if peak_ram_mb is None else float(peak_ram_mb)),
        "min_pred": min_pred,
        "all_preds_finite": all_preds_finite,
    }
    if train_time_sec is None or "runtime_status" in extra_meta:
        sat_metrics["runtime_status"] = extra_meta.get("runtime_status", "unavailable")
    if peak_ram_mb is None or "ram_status" in extra_meta:
        sat_metrics["ram_status"] = extra_meta.get("ram_status", "unavailable")
    sat = check_satisficing_metrics(
        metrics=sat_metrics,
        thresholds=thresholds,
    )

    version_meta: dict[str, Any] = {
        "metric_version": WRMSSE_METRIC_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if require_release_zero_compliance else "disabled"
        ),
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "cache_artifact_contract_version": CACHE_ARTIFACT_CONTRACT_VERSION,
        "log_to_csv": bool(log_to_csv),
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
        "context_fingerprint_version": CONTEXT_FINGERPRINT_VERSION,
        "oof_sha256": oof_sha256,
        "fingerprint_algorithm": OOF_FINGERPRINT_ALGORITHM,
    }
    if context_fingerprints:
        for ctx_k in (
            "fit_context_sha256",
            "selection_context_sha256",
            "eval_context_sha256",
        ):
            if ctx_k in context_fingerprints and context_fingerprints[ctx_k]:
                version_meta[ctx_k] = str(context_fingerprints[ctx_k])
    raw_oof_val = extra_meta.get("raw_oof_path")
    if isinstance(raw_oof_val, (str, Path)) and Path(raw_oof_val).is_file():
        version_meta["raw_oof_sha256"] = compute_file_sha256(raw_oof_val)
    study_val = extra_meta.get("optuna_study_path")
    if isinstance(study_val, (str, Path)) and str(study_val).strip() and Path(study_val).is_file():
        version_meta["optuna_study_sha256"] = compute_file_sha256(study_val)
    if save_models is not None:
        version_meta["save_models"] = bool(save_models)
    raw_model_files = extra_meta.get("model_files")
    if isinstance(raw_model_files, (list, tuple)) and len(raw_model_files) > 0:
        version_meta["model_files_sha256"] = [
            compute_file_sha256(Path(p)) for p in raw_model_files
        ]
    if reconciliation_version is not None:
        version_meta["reconciliation_version"] = reconciliation_version
    if ensemble_selection_version is not None:
        version_meta["ensemble_selection_version"] = ensemble_selection_version
    if l9_weight_window_version is not None:
        version_meta["l9_weight_window_version"] = l9_weight_window_version
    if oof_audit is not None:
        version_meta["oof_release_zero_audit"] = oof_audit

    default_rb = extra_meta.get("runtime_breakdown")
    if not isinstance(default_rb, Mapping):
        default_rb = compute_experiment_runtime_breakdown(
            exp_id,
            {
                **extra_meta,
                "train_time_sec": (None if train_time_sec is None else float(train_time_sec)),
            },
            resource_metrics_origin=str(
                extra_meta.get("resource_metrics_origin") or "measured_in_run"
            ),
        )
    default_ram_b = extra_meta.get("ram_breakdown")
    if not isinstance(default_ram_b, Mapping):
        default_ram_b = compute_experiment_ram_breakdown(
            exp_id,
            {
                **extra_meta,
                "peak_ram_mb": (None if peak_ram_mb is None else float(peak_ram_mb)),
            },
            resource_metrics_origin=str(
                extra_meta.get("resource_metrics_origin") or "measured_in_run"
            ),
        )

    result: dict[str, Any] = {
        "exp_id": exp_id,
        "hypothesis": hypothesis,
        "model_name": model_name,
        "val_wrmsse_mean": val_mean,
        "val_wrmsse_std": val_std,
        "fold_wrmsse": [float(v) for v in fold_wrmsse],
        "fold_level_wrmsse": fold_level_wrmsse,
        "train_time_sec": (None if train_time_sec is None else float(train_time_sec)),
        "peak_ram_mb": (None if peak_ram_mb is None else float(peak_ram_mb)),
        "runtime_status": extra_meta.get(
            "runtime_status",
            ("measured" if train_time_sec is not None else "unavailable"),
        ),
        "ram_status": extra_meta.get(
            "ram_status",
            ("measured" if peak_ram_mb is not None else "unavailable"),
        ),
        "ram_unit": extra_meta.get("ram_unit", "MiB"),
        "ram_measurement_scope": extra_meta.get(
            "ram_measurement_scope", "shared_process_tree_rss"
        ),
        "resource_metrics_origin": extra_meta.get(
            "resource_metrics_origin", "measured_in_run"
        ),
        "runtime_breakdown": dict(default_rb),
        "ram_breakdown": dict(default_ram_b),
        "min_pred": min_pred,
        "oof_mean": float(np.mean(oof_preds)),
        "all_preds_finite": all_preds_finite,
        "decision": decision,
        "notes": notes,
        "satisficing": sat,
        "oof_path": str(oof_path),
        "meta_path": str(meta_path),
        **version_meta,
        **extra_meta,
    }
    if exp_id in _COLD_START_DIAG_EXP_IDS and isinstance(
        result.get("cold_start_diagnostics"), Mapping
    ):
        cs_final = dict(result["cold_start_diagnostics"])
        cs_final["candidate_exp_id"] = str(exp_id)
        cs_final["candidate_oof_sha256"] = oof_sha256
        cs_final["eval_context_sha256"] = result.get("eval_context_sha256")
        cs_final.setdefault("cold_start_protocol_version", COLD_START_PROTOCOL_VERSION)
        cs_final["diagnostics_sha256"] = _compute_cold_start_diagnostics_sha256(cs_final)
        result["cold_start_diagnostics"] = cs_final
    elif exp_id not in _COLD_START_DIAG_EXP_IDS:
        result.pop("cold_start_diagnostics", None)

    _atomic_write_json(meta_path, _prepare_portable_meta_payload(result, paths.root))

    if log_to_csv and not _DEFER_CSV_SYNC_TO_SUITE.get():
        raw_ref_id = extra_meta.get("reference_exp_id")
        raw_ref_w = extra_meta.get("reference_wrmsse")
        raw_delta_w = extra_meta.get("delta_wrmsse")
        record = ExperimentRecord(
            exp_id=exp_id,
            hypothesis=hypothesis,
            model_name=model_name,
            val_wrmsse_mean=val_mean,
            val_wrmsse_std=val_std,
            train_time_sec=(None if train_time_sec is None else float(train_time_sec)),
            peak_ram_mb=(None if peak_ram_mb is None else float(peak_ram_mb)),
            decision=decision,
            notes=notes,
            reference_exp_id=(
                str(raw_ref_id).strip()
                if raw_ref_id is not None and str(raw_ref_id).strip()
                else None
            ),
            reference_wrmsse=(
                float(raw_ref_w) if is_valid_finite_nonneg_number(raw_ref_w) else None
            ),
            delta_wrmsse=(
                float(raw_delta_w)
                if raw_delta_w is not None
                and not isinstance(raw_delta_w, (bool, np.bool_))
                and np.isfinite(float(raw_delta_w))
                else None
            ),
        )
        log_experiment(
            record,
            paths.reports_dir / "experiments.csv",
            use_mlflow=False,
            replace_existing=True,
        )
    return result


def _fold_checkpoint_dir(paths: M5Paths, exp_id: str, model_tag: str) -> Path:
    """Trả về thư mục checkpoint theo từng fold để phục hồi an toàn nếu tiến trình bị gián đoạn."""
    return paths.models_dir / ".checkpoints" / f"{_exp_id_slug(exp_id)}_{model_tag}"


def _load_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    expected_shape: tuple[int, int],
    *,
    expected_metric_version: str = WRMSSE_METRIC_VERSION,
    expected_cv_protocol_version: str = TEMPORAL_CV_PROTOCOL_VERSION,
    val_prices_2d: np.ndarray | None = None,
    require_release_zero_compliance: bool = False,
    expected_context_fingerprint: str | None = None,
    require_model_file: bool = False,
    expected_exp_id: str | None = None,
) -> tuple[dict[str, Any], np.ndarray] | None:
    """Đọc lại kết quả 1 fold nếu metadata, phiên bản, ngữ cảnh fit & SHA dự báo tương thích."""
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    if not (meta_p.is_file() and pred_p.is_file()):
        return None
    try:
        with meta_p.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not isinstance(meta, dict):
            return None
        if "fold_id" in meta and meta.get("fold_id") is not None:
            raw_fid = meta.get("fold_id")
            if isinstance(raw_fid, (bool, np.bool_)) or int(raw_fid) != int(fold_id):
                return None
        if (
            expected_exp_id is not None
            and "exp_id" in meta
            and meta.get("exp_id") is not None
            and str(meta.get("exp_id")) != str(expected_exp_id)
        ):
            return None
        if meta.get("metric_version") != expected_metric_version:
            return None
        if meta.get("cv_protocol_version") != expected_cv_protocol_version:
            return None
        if (
            require_release_zero_compliance
            and meta.get("structural_zero_version") != STRUCTURAL_ZERO_RULE_VERSION
        ):
            return None
        if expected_context_fingerprint is not None:
            if meta.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
                return None
            if meta.get("context_fingerprint") != expected_context_fingerprint:
                return None
        stored_pred_sha = meta.get("pred_sha256")
        if not _is_valid_sha256_hex(stored_pred_sha):
            return None
        if compute_file_sha256(pred_p) != stored_pred_sha:
            return None
        mf_raw = meta.get("model_file")
        if mf_raw is not None and not isinstance(mf_raw, str):
            return None
        has_mf = isinstance(mf_raw, str) and bool(mf_raw.strip())
        if require_model_file and not has_mf:
            return None
        if not has_mf and meta.get("model_file_sha256") not in (None, ""):
            return None
        if has_mf:
            mf_p = _resolve_artifact_path(mf_raw, ckpt_dir) or _resolve_artifact_path(
                mf_raw, ckpt_dir.parent.parent
            )
            if mf_p is None or not mf_p.is_file() or mf_p.stat().st_size <= 0:
                return None
            if not re.search(rf"(?:^|_)fold_{int(fold_id)}(?:_|$)", mf_p.stem):
                return None
            if expected_exp_id is not None and str(expected_exp_id).strip():
                m_exp = re.match(r"^(e\d+(?:-?[a-z]+)?)_", mf_p.stem.lower())
                if m_exp is not None and _exp_id_slug(m_exp.group(1)) != _exp_id_slug(
                    expected_exp_id
                ):
                    return None
            stored_mf_sha = meta.get("model_file_sha256")
            if not _is_valid_sha256_hex(stored_mf_sha):
                return None
            if compute_file_sha256(mf_p) != stored_mf_sha:
                return None
            meta = dict(meta)
            meta["model_file"] = str(mf_p)
        pred = np.load(pred_p, allow_pickle=False)
        if (
            not isinstance(pred, np.ndarray)
            or not np.issubdtype(pred.dtype, np.number)
            or np.issubdtype(pred.dtype, np.bool_)
            or np.issubdtype(pred.dtype, np.complexfloating)
            or tuple(pred.shape) != expected_shape
            or not np.isfinite(pred).all()
            or float(np.min(pred)) < 0.0
        ):
            return None
        if require_release_zero_compliance and val_prices_2d is not None:
            prices = np.asarray(val_prices_2d, dtype=np.float64)
            if prices.shape != tuple(pred.shape):
                return None
            unrel = (~np.isfinite(prices)) | (prices <= 0.0)
            if np.any(pred[unrel] != 0.0):
                return None
        return meta, pred.astype(np.float32, copy=False)
    except Exception:
        return None


def _save_fold_checkpoint(
    ckpt_dir: Path,
    fold_id: int,
    meta: dict[str, Any],
    pred_2d: np.ndarray,
    *,
    filter_structural_zeros: bool = False,
    enforce_release_zero_mask: bool | None = None,
    context_fingerprint: str | None = None,
    val_label_sha256: str | None = None,
    exp_id: str | None = None,
) -> None:
    """Lưu checkpoint nguyên tử cho 1 fold kèm SHA-256 mảng dự báo và fingerprint ngữ cảnh."""
    if "wrmsse" in meta and not is_valid_finite_nonneg_number(meta.get("wrmsse")):
        raise ValueError(
            f"[Fold {fold_id}] Invalid checkpoint wrmsse={meta.get('wrmsse')!r}; "
            "refusing to save fold checkpoint."
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_p = ckpt_dir / f"fold_{fold_id}_pred.npy"
    meta_p = ckpt_dir / f"fold_{fold_id}.json"
    _atomic_save_npy(pred_p, np.asarray(pred_2d, dtype=np.float32))
    pred_sha256 = compute_file_sha256(pred_p)
    mask_enforced = (
        bool(enforce_release_zero_mask)
        if enforce_release_zero_mask is not None
        else bool(filter_structural_zeros)
    )
    stamped_meta: dict[str, Any] = {
        **meta,
        "fold_id": int(fold_id),
        "metric_version": WRMSSE_METRIC_VERSION,
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if mask_enforced else "disabled"
        ),
        "pred_sha256": pred_sha256,
    }
    if exp_id is not None and str(exp_id).strip():
        stamped_meta["exp_id"] = str(exp_id)
    mf_val = meta.get("model_file")
    if isinstance(mf_val, (str, Path)) and str(mf_val).strip():
        mf_p = Path(mf_val)
        if not mf_p.is_file():
            raise FileNotFoundError(
                f"[Fold {fold_id}] Checkpoint model_file does not exist: {mf_p}"
            )
        stamped_meta["model_file_sha256"] = compute_file_sha256(mf_p)
    if context_fingerprint is not None:
        stamped_meta["context_fingerprint_version"] = CONTEXT_FINGERPRINT_VERSION
        stamped_meta["context_fingerprint"] = str(context_fingerprint)
    if val_label_sha256 is not None:
        stamped_meta["val_label_sha256"] = str(val_label_sha256)
    _atomic_write_json(meta_p, stamped_meta)


def _compute_runner_fold_fingerprints(
    *,
    store: Stage4FeatureStore,
    fold_splits: Sequence[dict[str, Any]],
    exp_id: str,
    model_tag: str,
    spec: Stage4FeatureSpec,
    model_config: dict[str, Any],
    seed: int,
    weight_window_days: int,
    embargo_days: int,
    enforce_release_zero_mask: bool,
) -> tuple[list[str], list[str]]:
    """Tính `(fold_ctx_fingerprints, fold_val_label_fingerprints)` cho 1 runner trực tiếp."""
    d_nums = [int(str(c).split("_", 1)[1]) for c in store.day_cols]
    fp_cache = DatasetFingerprintCache(
        sales_val_df=store.sales_val_df,
        sales_mat=store.sales_mat,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        d_nums=d_nums,
        calendar_df=store.calendar_df,
        day_cols=store.day_cols,
    )
    protocol_versions = {
        "metric_version": WRMSSE_METRIC_VERSION,
        "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
        "structural_zero_version": (
            STRUCTURAL_ZERO_RULE_VERSION if enforce_release_zero_mask else "disabled"
        ),
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
        **_feature_impl_versions_for_spec(spec),
    }
    feat_cfg = {
        "lags": list(store.lags),
        "min_lag": int(store.min_lag),
        "rolling_windows": list(store.rolling_windows),
        "te_smoothing": float(store.te_smoothing),
        "event_dist_cap": float(store.event_dist_cap),
    }
    ctx_fps: list[str] = []
    val_lbl_fps: list[str] = []
    for f_pos in range(len(fold_splits)):
        ctx_fps.append(
            fp_cache.fold_fit_fingerprint(
                f_pos=f_pos,
                exp_id=exp_id,
                model_tag=model_tag,
                protocol_versions=protocol_versions,
                feature_spec=spec,
                feature_config=feat_cfg,
                model_config=model_config,
                seed=seed,
                weight_window_days=weight_window_days,
                embargo_days=embargo_days,
            )
        )
        val_lbl_fps.append(str(fp_cache.fold_entry(f_pos)["val_label_sha256"]))
    return ctx_fps, val_lbl_fps


def _cleanup_checkpoint_dir(ckpt_dir: Path) -> None:
    """Dọn thư mục checkpoint sau khi thí nghiệm đã ghi xong OOF và metadata đầy đủ."""
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)


def run_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    model_name: str,
    spec: Stage4FeatureSpec,
    lgb_params: dict[str, Any],
    n_estimators: int,
    early_stopping_rounds: int,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    extra_note: str = "",
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy 1 thí nghiệm LightGBM 5-fold CV đầy đủ với kiểm soát RAM và tính tất định."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = _resolve_cv_embargo_days(cfg)
    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    params = dict(lgb_params)
    if any(
        k in params for k in ("subsample", "bagging_fraction", "subsample_freq", "bagging_freq")
    ):
        res_sub, res_sf = _resolve_lgb_bagging_params(params)
        params.pop("bagging_fraction", None)
        params.pop("bagging_freq", None)
        params["subsample"] = res_sub
        params["subsample_freq"] = res_sf
    params.setdefault("metric", "rmse")
    params.setdefault("random_state", seed)
    params.setdefault("data_random_seed", seed)
    params.setdefault("feature_fraction_seed", seed)
    params.setdefault("bagging_seed", seed)
    params.setdefault("deterministic", True)
    params.setdefault("force_col_wise", True)
    params.setdefault("n_jobs", -1)
    params["verbose"] = -1
    if params.get("objective") != "tweedie":
        params.pop("tweedie_variance_power", None)

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    fold_train_rows: list[int] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, model_name)
    resumed_any = False
    missing_resume_runtime = False
    loaded_prior_fold_obs_times: list[float] = []
    ckpt_load_wall_sec = 0.0
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag=model_name,
        spec=spec,
        model_config={
            "lgb_params": params,
            "n_estimators": int(n_estimators),
            "early_stopping_rounds": int(early_stopping_rounds),
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    try:
        for f_pos, split in enumerate(fold_splits):
            t_fold = time.perf_counter()
            fold_id = int(split["fold"])
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            n_va = len(va_idx)

            t_ck = time.perf_counter()
            loaded = _load_fold_checkpoint(
                ckpt_dir,
                fold_id,
                (n_series, n_va),
                val_prices_2d=store.price_mat[:, va_idx],
                require_release_zero_compliance=enforce_release_zero_mask,
                expected_context_fingerprint=fold_ctx_fps[f_pos],
                require_model_file=bool(save_models),
                expected_exp_id=exp_id,
            )
            if loaded is not None:
                ck_meta, ck_pred = loaded
                resumed_any = True
                oof_preds[f_pos] = ck_pred
                # PT02-L2-04: Chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
                # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
                ev_ck = evaluator.evaluate_fold(
                    train_sales_2d=store.sales_mat[:, tr_idx],
                    train_prices_2d=store.price_mat[:, tr_idx],
                    val_true_2d=store.sales_mat[:, va_idx],
                    val_pred_2d=ck_pred.astype(np.float64),
                    weight_window_days=weight_window_days,
                )
                fold_wrmsse.append(float(ev_ck["wrmsse"]))
                fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
                fold_best_iters.append(int(ck_meta["best_iter"]))
                ck_rt_hint = (
                    str(ck_meta.get("runtime_status", "")).strip().lower()
                    if ck_meta.get("runtime_status") is not None
                    else ""
                )
                ck_dt = _parse_valid_nonneg_float(ck_meta.get("fold_dt"))
                ck_obs_dt = _parse_valid_nonneg_float(ck_meta.get("observed_fold_dt"))
                if ck_rt_hint in _UNMEASURED_RESOURCE_HINTS or ck_dt is None:
                    missing_resume_runtime = True
                    obs_dt_val = ck_obs_dt if ck_obs_dt is not None else ck_dt
                    if obs_dt_val is not None:
                        loaded_prior_fold_obs_times.append(obs_dt_val)
                    dt_str = "N/A"
                else:
                    fold_times.append(ck_dt)
                    loaded_prior_fold_obs_times.append(ck_dt)
                    dt_str = f"{ck_dt:.1f}s"
                fold_train_rows.append(int(ck_meta["n_train_rows"]))
                ck_ram_hint = (
                    str(ck_meta.get("ram_status", "")).strip().lower()
                    if ck_meta.get("ram_status") is not None
                    else ""
                )
                ck_ram = _parse_valid_pos_float(ck_meta.get("peak_ram_mb"))
                ck_obs_ram = _parse_valid_pos_float(ck_meta.get("observed_peak_ram_mb"))
                if ck_ram_hint in _UNMEASURED_RESOURCE_HINTS or ck_ram is None:
                    obs_ram_prior = ck_obs_ram if ck_obs_ram is not None else ck_ram
                    if obs_ram_prior is not None:
                        ram_tracker.merge_resumed_fold_ram(obs_ram_prior)
                    ram_tracker.mark_partial_resumed()
                else:
                    ram_tracker.merge_resumed_fold_ram(ck_ram)
                if save_models and ck_meta.get("model_file"):
                    model_files.append(str(ck_meta["model_file"]))
                print(
                    f"[{exp_id}] Fold {fold_id} (resumed): WRMSSE={fold_wrmsse[-1]:.4f}, "
                    f"best_iter={fold_best_iters[-1]}, dt={dt_str}",
                    flush=True,
                )
                ckpt_load_wall_sec += time.perf_counter() - t_ck
                continue

            # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
            in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
            in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
            X_in_tr = in_mats["X_tr"]
            y_in_tr = in_mats["y_tr"]
            X_in_va = in_mats["X_va"]
            y_in_va = in_mats["y_va"]
            in_fnames = in_mats["feature_names"]
            in_cats = in_mats["categorical_indices"]
            ram_tracker.sample()

            d_in_tr = lgb.Dataset(
                X_in_tr,
                label=y_in_tr,
                params=params,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=True,
            ).construct()
            del X_in_tr, y_in_tr
            in_mats["X_tr"] = None
            in_mats["y_tr"] = None
            gc.collect()
            ram_tracker.sample()

            d_in_va = lgb.Dataset(
                X_in_va,
                label=y_in_va,
                reference=d_in_tr,
                params=params,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=False,
            ).construct()
            ram_tracker.sample()

            es_booster = lgb.train(
                params=params,
                train_set=d_in_tr,
                num_boost_round=int(n_estimators),
                valid_sets=[d_in_va],
                valid_names=["inner_val"],
                callbacks=[lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
            )
            best_iter = (
                int(es_booster.best_iteration)
                if es_booster.best_iteration > 0
                else int(n_estimators)
            )
            fold_best_iters.append(best_iter)
            del d_in_tr, d_in_va, X_in_va, y_in_va, es_booster, in_mats
            gc.collect()
            ram_tracker.sample()

            # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG truyền `y_va`).
            mats = store.build_fold_matrices(tr_idx, va_idx, spec)
            X_tr = mats["X_tr"]
            y_tr = mats["y_tr"]
            X_va = mats["X_va"]
            fnames = mats["feature_names"]
            cats = mats["categorical_indices"]
            fold_train_rows.append(int(mats["n_train_rows"]))
            ram_tracker.sample()

            dtrain = lgb.Dataset(
                X_tr,
                label=y_tr,
                params=params,
                feature_name=fnames,
                categorical_feature=cats,
                free_raw_data=True,
            ).construct()
            del X_tr, y_tr
            mats["X_tr"] = None
            mats["y_tr"] = None
            mats["y_va"] = None
            gc.collect()
            ram_tracker.sample()

            booster = lgb.train(
                params=params,
                train_set=dtrain,
                num_boost_round=best_iter,
            )
            ram_tracker.sample()

            raw_pred = booster.predict(X_va, num_iteration=best_iter)
            pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
            if enforce_release_zero_mask:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
            oof_preds[f_pos] = pred_2d.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

            mf_str = ""
            if save_models:
                mf = paths.models_dir / f"{slug}_lgbm_fold_{fold_id}.txt"
                _atomic_save_model_file(
                    mf,
                    lambda tmp_p, _b=booster, _bi=best_iter: _b.save_model(
                        str(tmp_p), num_iteration=_bi
                    ),
                )
                mf_str = str(mf)
                model_files.append(mf_str)

            fold_dt = float(time.perf_counter() - t_fold)
            fold_times.append(fold_dt)
            obs_ram = ram_tracker.observed_peak_mb
            _save_fold_checkpoint(
                ckpt_dir,
                fold_id,
                {
                    "wrmsse": float(ev["wrmsse"]),
                    "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                    "best_iter": best_iter,
                    "fold_dt": fold_dt,
                    "n_train_rows": int(fold_train_rows[-1]),
                    "peak_ram_mb": (float(obs_ram) if obs_ram is not None else None),
                    "ram_status": ("measured" if obs_ram is not None else "unavailable"),
                    "model_file": mf_str,
                },
                pred_2d,
                filter_structural_zeros=bool(spec.filter_structural_zeros),
                enforce_release_zero_mask=enforce_release_zero_mask,
                context_fingerprint=fold_ctx_fps[f_pos],
                val_label_sha256=fold_val_lbl_fps[f_pos],
                exp_id=exp_id,
            )
            print(
                f"[{exp_id}] Fold {fold_id}: WRMSSE={ev['wrmsse']:.4f}, "
                f"best_iter={best_iter}, rows={fold_train_rows[-1]:,}, dt={fold_dt:.1f}s",
                flush=True,
            )
            del dtrain, X_va, booster, mats
            gc.collect()
            ram_tracker.sample()
    finally:
        ram_tracker.stop()

    p2_exec_sec = max(0.0, (time.perf_counter() - t_start) - ckpt_load_wall_sec)
    if resumed_any:
        if missing_resume_runtime:
            train_time_sec: float | None = None
            runtime_status = "partial_resumed"
            observed_step_runtime_sec: float | None = float(
                sum(loaded_prior_fold_obs_times) + p2_exec_sec
            )
            fold_times_out: list[float] | None = None
        else:
            train_time_sec = float(sum(fold_times))
            runtime_status = "measured"
            observed_step_runtime_sec = train_time_sec
            fold_times_out = fold_times
    else:
        train_time_sec = p2_exec_sec
        runtime_status = "measured"
        observed_step_runtime_sec = train_time_sec
        fold_times_out = fold_times
    peak_ram_mb: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    obs_ram_final = ram_tracker.observed_peak_mb
    observed_step_peak_ram_mb: float | None = (
        float(obs_ram_final)
        if (obs_ram_final is not None and math.isfinite(obs_ram_final) and obs_ram_final > 0.0)
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    note_parts = [
        f"obj={params['objective']}",
        f"p={params.get('tweedie_variance_power', 'N/A')}",
        f"n_feats={len(spec_fnames)}",
        f"n_est={n_estimators}",
        f"best_iters={fold_best_iters}",
        f"delta_vs_ref={delta:+.4f}",
        f"folds={[round(v, 4) for v in fold_wrmsse]}",
    ]
    if extra_note:
        note_parts.append(extra_note)

    lgbm_extra_meta: dict[str, Any] = {
        "feature_spec": asdict(spec),
        "feature_names": spec_fnames,
        "lgb_params": params,
        "n_estimators_budget": int(n_estimators),
        "early_stopping_rounds": int(early_stopping_rounds),
        "fold_best_iterations": fold_best_iters,
        "fold_times_sec": fold_times_out,
        "fold_train_rows": fold_train_rows,
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "early_stopping_source": "inner_val",
        "model_files": model_files,
        "runtime_status": runtime_status,
        "observed_step_runtime_sec": observed_step_runtime_sec,
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if observed_step_peak_ram_mb is not None:
        lgbm_extra_meta["observed_step_peak_ram_mb"] = observed_step_peak_ram_mb

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name=model_name,
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes="; ".join(note_parts),
        extra_meta=lgbm_extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_catboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Chạy thí nghiệm `E07` với họ mô hình CatBoost (Oblivious Trees, ưu tiên GPU / CPU)."""
    import catboost as cb

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = _resolve_cv_embargo_days(cfg)
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    cb_cfg = cfg.get("stage4", {}).get("catboost", {})

    iterations = int(cb_cfg.get("iterations", 600))
    early_stopping = int(cb_cfg.get("early_stopping_rounds", 50))
    learning_rate = float(cb_cfg.get("learning_rate", 0.06))
    depth = int(cb_cfg.get("depth", 6))
    l2_leaf_reg = float(cb_cfg.get("l2_leaf_reg", 5.0))
    border_count = int(cb_cfg.get("border_count", 128))
    gpu_ram_part = float(cb_cfg.get("gpu_ram_part", 0.80))
    prefer_gpu = bool(cb_cfg.get("prefer_gpu", True))

    explicit_loss = cb_cfg.get("loss_function")
    if explicit_loss:
        loss_fn = str(explicit_loss)
    elif objective_name == "poisson":
        loss_fn = "Poisson"
    else:
        p_val = float(tweedie_power if tweedie_power is not None else 1.1)
        loss_fn = f"Tweedie:variance_power={p_val}"

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []
    used_task_type = "GPU" if prefer_gpu else "CPU"

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = exp_id.lower()
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "catboost")
    resumed_any = False
    missing_resume_runtime = False
    loaded_prior_fold_obs_times: list[float] = []
    ckpt_load_wall_sec = 0.0
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag="catboost",
        spec=spec,
        model_config={
            "loss_function": loss_fn,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "border_count": border_count,
            "prefer_gpu": prefer_gpu,
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    try:
        for f_pos, split in enumerate(fold_splits):
            t_fold = time.perf_counter()
            fold_id = int(split["fold"])
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            n_va = len(va_idx)

            t_ck = time.perf_counter()
            loaded = _load_fold_checkpoint(
                ckpt_dir,
                fold_id,
                (n_series, n_va),
                val_prices_2d=store.price_mat[:, va_idx],
                require_release_zero_compliance=enforce_release_zero_mask,
                expected_context_fingerprint=fold_ctx_fps[f_pos],
                require_model_file=bool(save_models),
                expected_exp_id=exp_id,
            )
            if loaded is not None:
                ck_meta, ck_pred = loaded
                resumed_any = True
                oof_preds[f_pos] = ck_pred
                # PT02-L2-04: Chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
                # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
                ev_ck = evaluator.evaluate_fold(
                    train_sales_2d=store.sales_mat[:, tr_idx],
                    train_prices_2d=store.price_mat[:, tr_idx],
                    val_true_2d=store.sales_mat[:, va_idx],
                    val_pred_2d=ck_pred.astype(np.float64),
                    weight_window_days=weight_window_days,
                )
                fold_wrmsse.append(float(ev_ck["wrmsse"]))
                fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
                fold_best_iters.append(int(ck_meta["best_iter"]))
                ck_rt_hint = (
                    str(ck_meta.get("runtime_status", "")).strip().lower()
                    if ck_meta.get("runtime_status") is not None
                    else ""
                )
                ck_dt = _parse_valid_nonneg_float(ck_meta.get("fold_dt"))
                ck_obs_dt = _parse_valid_nonneg_float(ck_meta.get("observed_fold_dt"))
                if ck_rt_hint in _UNMEASURED_RESOURCE_HINTS or ck_dt is None:
                    missing_resume_runtime = True
                    obs_dt_val = ck_obs_dt if ck_obs_dt is not None else ck_dt
                    if obs_dt_val is not None:
                        loaded_prior_fold_obs_times.append(obs_dt_val)
                    dt_str = "N/A"
                else:
                    fold_times.append(ck_dt)
                    loaded_prior_fold_obs_times.append(ck_dt)
                    dt_str = f"{ck_dt:.1f}s"
                used_task_type = str(ck_meta.get("task_type", used_task_type))
                ck_ram_hint = (
                    str(ck_meta.get("ram_status", "")).strip().lower()
                    if ck_meta.get("ram_status") is not None
                    else ""
                )
                ck_ram = _parse_valid_pos_float(ck_meta.get("peak_ram_mb"))
                ck_obs_ram = _parse_valid_pos_float(ck_meta.get("observed_peak_ram_mb"))
                if ck_ram_hint in _UNMEASURED_RESOURCE_HINTS or ck_ram is None:
                    obs_ram_prior = ck_obs_ram if ck_obs_ram is not None else ck_ram
                    if obs_ram_prior is not None:
                        ram_tracker.merge_resumed_fold_ram(obs_ram_prior)
                    ram_tracker.mark_partial_resumed()
                else:
                    ram_tracker.merge_resumed_fold_ram(ck_ram)
                if save_models and ck_meta.get("model_file"):
                    model_files.append(str(ck_meta["model_file"]))
                print(
                    f"[{exp_id}] Fold {fold_id} ({used_task_type}, resumed): "
                    f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                    f"dt={dt_str}",
                    flush=True,
                )
                ckpt_load_wall_sec += time.perf_counter() - t_ck
                continue

            def _fit_cb_es(
                task_type: str,
                b_cnt: int,
                x_train: np.ndarray,
                y_train: np.ndarray,
                x_val: np.ndarray,
                y_val: np.ndarray,
            ) -> cb.CatBoostRegressor:
                cb_kwargs: dict[str, Any] = {
                    "iterations": iterations,
                    "learning_rate": learning_rate,
                    "depth": depth,
                    "l2_leaf_reg": l2_leaf_reg,
                    "loss_function": loss_fn,
                    # Dùng chính hàm mất mát Tweedie/Poisson làm eval_metric vì CatBoost đánh giá
                    # RMSE trên không gian log-margin thô (chưa qua exp()), làm dừng sớm ở cây 0.
                    "eval_metric": loss_fn,
                    "border_count": b_cnt,
                    "random_seed": seed,
                    "task_type": task_type,
                    "early_stopping_rounds": early_stopping,
                    "allow_writing_files": False,
                    "verbose": 0,
                }
                if task_type == "GPU":
                    cb_kwargs["gpu_ram_part"] = gpu_ram_part
                else:
                    cb_kwargs["thread_count"] = -1
                model_obj = cb.CatBoostRegressor(**cb_kwargs)
                model_obj.fit(x_train, y_train, eval_set=(x_val, y_val), use_best_model=True)
                return model_obj

            def _fit_cb_refit(
                task_type: str,
                b_cnt: int,
                n_iters: int,
                x_train: np.ndarray,
                y_train: np.ndarray,
            ) -> cb.CatBoostRegressor:
                cb_kwargs: dict[str, Any] = {
                    "iterations": max(1, int(n_iters)),
                    "learning_rate": learning_rate,
                    "depth": depth,
                    "l2_leaf_reg": l2_leaf_reg,
                    "loss_function": loss_fn,
                    "border_count": b_cnt,
                    "random_seed": seed,
                    "task_type": task_type,
                    "allow_writing_files": False,
                    "verbose": 0,
                }
                if task_type == "GPU":
                    cb_kwargs["gpu_ram_part"] = gpu_ram_part
                else:
                    cb_kwargs["thread_count"] = -1
                model_obj = cb.CatBoostRegressor(**cb_kwargs)
                model_obj.fit(x_train, y_train)
                return model_obj

            # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
            in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
            in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
            ram_tracker.sample()
            try:
                es_model = _fit_cb_es(
                    used_task_type,
                    border_count,
                    in_mats["X_tr"],
                    in_mats["y_tr"],
                    in_mats["X_va"],
                    in_mats["y_va"],
                )
            except Exception:
                if used_task_type == "GPU":
                    used_task_type = "CPU"
                    es_model = _fit_cb_es(
                        "CPU",
                        min(border_count, 128),
                        in_mats["X_tr"],
                        in_mats["y_tr"],
                        in_mats["X_va"],
                        in_mats["y_va"],
                    )
                else:
                    raise
            raw_best = es_model.get_best_iteration()
            best_iter = (
                max(1, int(raw_best) + 1)
                if raw_best is not None and raw_best >= 0
                else max(1, int(es_model.tree_count_))
            )
            fold_best_iters.append(best_iter)
            del es_model, in_mats
            gc.collect()
            ram_tracker.sample()

            # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG dùng `y_va`).
            mats = store.build_fold_matrices(tr_idx, va_idx, spec)
            X_tr = mats["X_tr"]
            y_tr = mats["y_tr"]
            X_va = mats["X_va"]
            mats["y_va"] = None
            ram_tracker.sample()

            try:
                model = _fit_cb_refit(used_task_type, border_count, best_iter, X_tr, y_tr)
            except Exception:
                if used_task_type == "GPU":
                    used_task_type = "CPU"
                    model = _fit_cb_refit("CPU", min(border_count, 128), best_iter, X_tr, y_tr)
                else:
                    raise
            ram_tracker.sample()

            raw_pred = model.predict(X_va)
            pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
            if enforce_release_zero_mask:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
            oof_preds[f_pos] = pred_2d.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

            mf_str = ""
            if save_models:
                mf = paths.models_dir / f"{slug}_catboost_fold_{fold_id}.cbm"
                _atomic_save_model_file(mf, lambda tmp_p, _m=model: _m.save_model(str(tmp_p)))
                mf_str = str(mf)
                model_files.append(mf_str)

            fold_dt = float(time.perf_counter() - t_fold)
            fold_times.append(fold_dt)
            obs_ram = ram_tracker.observed_peak_mb
            _save_fold_checkpoint(
                ckpt_dir,
                fold_id,
                {
                    "wrmsse": float(ev["wrmsse"]),
                    "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                    "best_iter": best_iter,
                    "fold_dt": fold_dt,
                    "task_type": used_task_type,
                    "peak_ram_mb": (float(obs_ram) if obs_ram is not None else None),
                    "ram_status": ("measured" if obs_ram is not None else "unavailable"),
                    "model_file": mf_str,
                },
                pred_2d,
                filter_structural_zeros=bool(spec.filter_structural_zeros),
                enforce_release_zero_mask=enforce_release_zero_mask,
                context_fingerprint=fold_ctx_fps[f_pos],
                val_label_sha256=fold_val_lbl_fps[f_pos],
                exp_id=exp_id,
            )
            print(
                f"[{exp_id}] Fold {fold_id} ({used_task_type}): WRMSSE={ev['wrmsse']:.4f}, "
                f"best_iter={best_iter}, dt={fold_dt:.1f}s",
                flush=True,
            )
            del X_tr, y_tr, X_va, model, mats
            gc.collect()
            ram_tracker.sample()
    finally:
        ram_tracker.stop()

    p2_exec_sec = max(0.0, (time.perf_counter() - t_start) - ckpt_load_wall_sec)
    if resumed_any:
        if missing_resume_runtime:
            train_time_sec: float | None = None
            runtime_status = "partial_resumed"
            observed_step_runtime_sec: float | None = float(
                sum(loaded_prior_fold_obs_times) + p2_exec_sec
            )
            fold_times_out: list[float] | None = None
        else:
            train_time_sec = float(sum(fold_times))
            runtime_status = "measured"
            observed_step_runtime_sec = train_time_sec
            fold_times_out = fold_times
    else:
        train_time_sec = p2_exec_sec
        runtime_status = "measured"
        observed_step_runtime_sec = train_time_sec
        fold_times_out = fold_times
    peak_ram_mb: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    obs_ram_final = ram_tracker.observed_peak_mb
    observed_step_peak_ram_mb: float | None = (
        float(obs_ram_final)
        if (obs_ram_final is not None and math.isfinite(obs_ram_final) and obs_ram_final > 0.0)
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"CatBoost {used_task_type} ({loss_fn}, depth={depth}, lr={learning_rate}, "
        f"iters={iterations}, best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
        f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    cb_extra_meta: dict[str, Any] = {
        "feature_spec": asdict(spec),
        "feature_names": spec_fnames,
        "catboost_params": {
            "loss_function": loss_fn,
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "border_count": border_count,
            "task_type": used_task_type,
        },
        "fold_best_iterations": fold_best_iters,
        "fold_times_sec": fold_times_out,
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "early_stopping_source": "inner_val",
        "model_files": model_files,
        "runtime_status": runtime_status,
        "observed_step_runtime_sec": observed_step_runtime_sec,
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if observed_step_peak_ram_mb is not None:
        cb_extra_meta["observed_step_peak_ram_mb"] = observed_step_peak_ram_mb

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="catboost",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=cb_extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


DIR_DIAGNOSTICS_VERSION: str = "dir_price_cut_20pct_v1"
DIR_ALL5_PRICE_COLS: tuple[str, ...] = (
    "sell_price",
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
)


def _format_dir_note_prefix(dir_diagnostics: Mapping[str, Any] | None) -> str:
    """Định dạng chuỗi tóm tắt chẩn đoán DIR ngắn gọn cho cột `notes`."""
    if not isinstance(dir_diagnostics, Mapping):
        return ""
    p_rate = dir_diagnostics.get("dir_all5_pass_rate")
    r5 = dir_diagnostics.get("dir_all5_total_ratio")
    r3 = dir_diagnostics.get("dir_sel3_total_ratio")
    if p_rate is None and isinstance(dir_diagnostics.get("dir_all5"), Mapping):
        p_rate = dir_diagnostics["dir_all5"].get("pass_rate")
    if r5 is None and isinstance(dir_diagnostics.get("dir_all5"), Mapping):
        r5 = dir_diagnostics["dir_all5"].get("total_ratio")
    if r3 is None and isinstance(dir_diagnostics.get("dir_sel3"), Mapping):
        r3 = dir_diagnostics["dir_sel3"].get("total_ratio")
    if p_rate is None:
        return ""
    r5_s = f"{float(r5):.4f}" if r5 is not None and math.isfinite(float(r5)) else "N/A"
    r3_s = f"{float(r3):.4f}" if r3 is not None and math.isfinite(float(r3)) else "N/A"
    return f"DIR_pass={float(p_rate) * 100.0:.2f}%, ratio_5col={r5_s}, ratio_3col={r3_s}, "


def compute_e11_dir_diagnostics(
    *,
    exp_id: str,
    meta: Mapping[str, Any],
    store: Stage4FeatureStore,
    spec: Stage4FeatureSpec,
    fold_splits: Sequence[Mapping[str, Any]],
    oof_arr: np.ndarray,
    price_mat: np.ndarray,
    folds: Sequence[int] | None = None,
    sampling_mode: str = "full_eligible",
    sample_size: int | None = None,
    seed: int = DEFAULT_SEED,
    price_cut_factor: float = 0.8,
    oof_parity_tol: float = 1e-4,
    tie_tol: float = 0.0,
    selective_monotone_cols: Sequence[str] | None = None,
    device: str | None = None,
    enforce_release_zero_mask: bool = True,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Tính chẩn đoán phản ứng đầu vào khi giảm giá (-20%) hậu kiểm cho E08 / E11 / E11-DIR.

    Chú ý ngữ nghĩa (C11): Đây là chẩn đoán phản ứng đầu vào mức đặc trưng
    (`feature_level_price_cut_input_reaction_fixed_denominators`), giữ cố định mẫu số
    lịch sử/ngành hàng và đánh giá riêng trên các dòng đang mở bán (`sell_price > 0`).
    Tuyệt đối không diễn giải như độ co giãn giá nhân quả hay mô phỏng kinh doanh toàn ngành.
    """
    import xgboost as xgb

    if not fold_splits:
        raise ValueError("fold_splits must be non-empty for compute_e11_dir_diagnostics.")
    factor = float(price_cut_factor)
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"price_cut_factor must be finite and > 0, got {price_cut_factor!r}")
    parity_tol = float(oof_parity_tol)
    if not math.isfinite(parity_tol) or parity_tol < 0.0:
        raise ValueError(f"oof_parity_tol must be finite and >= 0, got {oof_parity_tol!r}")
    tie_tol_f = float(tie_tol)
    if not math.isfinite(tie_tol_f) or tie_tol_f < 0.0:
        raise ValueError(f"tie_tol must be finite and >= 0, got {tie_tol!r}")

    oof_f32 = np.asarray(oof_arr, dtype=np.float32)
    if oof_f32.ndim != 3 or oof_f32.shape[0] != len(fold_splits):
        raise ValueError(
            f"[{exp_id}] oof_arr shape {oof_f32.shape} incompatible with "
            f"len(fold_splits)={len(fold_splits)}"
        )

    avail_fold_ids = [int(sp["fold"]) for sp in fold_splits]
    fold_pos_by_id = {int(sp["fold"]): idx for idx, sp in enumerate(fold_splits)}
    if folds is None:
        target_folds = [4] if 4 in fold_pos_by_id else [avail_fold_ids[-1]]
    else:
        target_folds = [int(f) for f in folds]
        if not target_folds:
            raise ValueError("folds must be non-empty when explicitly specified.")
        for fid in target_folds:
            if fid not in fold_pos_by_id:
                raise ValueError(
                    f"[{exp_id}] Requested fold_id={fid} not in fold_splits={avail_fold_ids}"
                )

    raw_model_files = meta.get("model_files")
    if not isinstance(raw_model_files, Sequence) or isinstance(raw_model_files, (str, bytes)):
        raise ValueError(
            f"[{exp_id}] model_files missing in metadata; cannot run post-hoc DIR diagnostics."
        )
    if len(raw_model_files) != len(fold_splits):
        raise ValueError(
            f"[{exp_id}] model_files count ({len(raw_model_files)}) != "
            f"len(fold_splits) ({len(fold_splits)})."
        )

    fallback_models_dir: Path | None = Path(models_dir) if models_dir is not None else None
    if fallback_models_dir is None and meta.get("meta_path"):
        fallback_models_dir = Path(str(meta["meta_path"])).parent
    if fallback_models_dir is None:
        fallback_models_dir = M5Paths.from_root().models_dir

    sel_cols = tuple(
        str(c)
        for c in (
            selective_monotone_cols
            if selective_monotone_cols is not None
            else SELECTIVE_MONO_COLS
        )
    )
    all5_cols = tuple(DIR_ALL5_PRICE_COLS)

    raw_xgb_params = meta.get("xgboost_params")
    xgb_params = raw_xgb_params if isinstance(raw_xgb_params, Mapping) else {}
    eff_device = str(device) if device is not None else str(xgb_params.get("device", "cpu"))
    fold_best_iters = meta.get("fold_best_iterations")
    stored_mf_shas = meta.get("model_files_sha256")

    feature_names = store.feature_names_for_spec(spec)
    feature_names_sha256 = hash_canonical_json(feature_names)
    col_index_by_name = {name: idx for idx, name in enumerate(feature_names)}
    for req_col in (*all5_cols, *sel_cols):
        if req_col not in col_index_by_name:
            raise ValueError(
                f"[{exp_id}] Required price column {req_col!r} missing from feature_names for spec."
            )

    sell_price_idx = col_index_by_name["sell_price"]
    n_series = store.n_series

    eval_shas: list[str] = []
    max_parity_diff = 0.0
    total_eligible_rows = 0
    total_evaluated_rows = 0
    orig_parts_all5: list[np.ndarray] = []
    pert_parts_all5: list[np.ndarray] = []
    orig_parts_sel3: list[np.ndarray] = []
    pert_parts_sel3: list[np.ndarray] = []

    def _apply_perturbation_and_predict(
        bst_obj: Any,
        X_sub: np.ndarray,
        cols_to_perturb: Sequence[str],
        va_prices_sub: np.ndarray,
        iter_limit: int | None,
    ) -> np.ndarray:
        X_pert = np.array(X_sub, dtype=np.float32, copy=True)
        for cname in cols_to_perturb:
            c_idx = col_index_by_name[cname]
            if cname == "sell_price":
                X_pert[:, c_idx] = (factor * X_pert[:, c_idx].astype(np.float64)).astype(np.float32)
            else:
                X_pert[:, c_idx] = (
                    factor * (1.0 + X_pert[:, c_idx].astype(np.float64)) - 1.0
                ).astype(np.float32)
        d_pert = xgb.DMatrix(X_pert)
        if iter_limit is not None and 0 < iter_limit <= bst_obj.num_boosted_rounds():
            raw_pert = bst_obj.predict(d_pert, iteration_range=(0, iter_limit))
        else:
            raw_pert = bst_obj.predict(d_pert)
        pred_pert = np.clip(np.asarray(raw_pert, dtype=np.float64), 0.0, None)
        if enforce_release_zero_mask:
            pert_prices = (
                X_pert[:, sell_price_idx].astype(np.float64)
                if "sell_price" in cols_to_perturb
                else np.asarray(va_prices_sub, dtype=np.float64)
            )
            unrel = (~np.isfinite(pert_prices)) | (pert_prices <= 0.0)
            pred_pert = np.where(unrel, 0.0, pred_pert)
        return pred_pert.astype(np.float32)

    effective_sampling_mode = str(sampling_mode)
    for fid in target_folds:
        f_pos = fold_pos_by_id[fid]
        sp = fold_splits[f_pos]
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        n_va = len(va_idx)

        mf_raw = raw_model_files[f_pos]
        mf_resolved = _resolve_artifact_path(mf_raw, fallback_models_dir)
        if mf_resolved is None or not mf_resolved.is_file():
            raise FileNotFoundError(
                f"[{exp_id}] Model file for fold {fid} not found: {mf_raw!r} "
                f"(searched under {fallback_models_dir})."
            )
        mf_sha = compute_file_sha256(mf_resolved)
        if isinstance(stored_mf_shas, Sequence) and f_pos < len(stored_mf_shas):
            exp_sha = stored_mf_shas[f_pos]
            if exp_sha and str(exp_sha) != mf_sha:
                raise ValueError(
                    f"[{exp_id}] Model file SHA-256 mismatch on fold {fid}: "
                    f"expected {exp_sha}, got {mf_sha}"
                )
        eval_shas.append(mf_sha)

        mats = store.build_fold_matrices(tr_idx, va_idx, spec)
        X_va = mats["X_va"]
        mats["X_tr"] = None
        mats["y_tr"] = None
        mats["y_va"] = None

        bst = xgb.Booster()
        bst.load_model(str(mf_resolved))
        try:
            bst.set_param({"device": eff_device})
        except Exception:
            if eff_device != "cpu":
                eff_device = "cpu"
                bst.set_param({"device": "cpu"})
            else:
                raise

        iter_limit: int | None = None
        if isinstance(fold_best_iters, Sequence) and f_pos < len(fold_best_iters):
            bi_raw = fold_best_iters[f_pos]
            if bi_raw is not None and not isinstance(bi_raw, (bool, np.bool_)):
                iter_limit = int(bi_raw)

        d_orig = xgb.DMatrix(X_va)
        if iter_limit is not None and 0 < iter_limit <= bst.num_boosted_rounds():
            raw_orig = bst.predict(d_orig, iteration_range=(0, iter_limit))
        else:
            raw_orig = bst.predict(d_orig)

        va_prices_2d = np.asarray(price_mat[:, va_idx], dtype=np.float64)
        pred_orig_2d = np.clip(np.asarray(raw_orig, dtype=np.float64), 0.0, None).reshape(
            n_va, n_series
        ).T
        if enforce_release_zero_mask:
            pred_orig_2d = apply_causal_release_zero_mask(pred_orig_2d, va_prices_2d)
        pred_orig_2d_f32 = pred_orig_2d.astype(np.float32)

        saved_fold_oof = oof_f32[f_pos]
        if saved_fold_oof.shape != pred_orig_2d_f32.shape:
            raise ValueError(
                f"[{exp_id}] Saved OOF fold {fid} shape "
                f"{saved_fold_oof.shape} != {pred_orig_2d_f32.shape}"
            )
        fold_parity_diff = float(np.max(np.abs(pred_orig_2d_f32 - saved_fold_oof)))
        if not math.isfinite(fold_parity_diff) or fold_parity_diff > parity_tol:
            raise ValueError(
                f"[{exp_id}] DIR OOF parity check failed on fold {fid}: "
                f"max_abs_diff={fold_parity_diff:.6g} > tol={parity_tol:.6g}"
            )
        max_parity_diff = max(max_parity_diff, fold_parity_diff)

        # Thứ tự dòng day_outer_series_inner: (n_va, n_series) -> reshape(-1)
        pred_orig_flat = pred_orig_2d_f32.T.reshape(-1)
        sell_price_flat = X_va[:, sell_price_idx].astype(np.float64)
        eligible_idx = np.flatnonzero(np.isfinite(sell_price_flat) & (sell_price_flat > 0.0))
        n_eligible = int(len(eligible_idx))
        total_eligible_rows += n_eligible

        if (
            sampling_mode == "full_eligible"
            or sample_size is None
            or int(sample_size) >= n_eligible
        ):
            eval_idx = eligible_idx
            effective_sampling_mode = (
                "full_eligible" if sampling_mode == "full_eligible" else str(sampling_mode)
            )
        elif sampling_mode == "strided":
            req_n = validate_positive_int_config(sample_size, "sample_size")
            step = max(1, n_eligible // req_n)
            eval_idx = eligible_idx[::step][:req_n]
            effective_sampling_mode = "strided"
        elif sampling_mode == "pcg64_choice":
            req_n = validate_positive_int_config(sample_size, "sample_size")
            rng = np.random.Generator(np.random.PCG64(int(seed) + int(fid)))
            eval_idx = np.sort(rng.choice(eligible_idx, size=min(req_n, n_eligible), replace=False))
            effective_sampling_mode = "pcg64_choice"
        else:
            raise ValueError(
                f"Unsupported sampling_mode={sampling_mode!r}; "
                "expected 'full_eligible', 'strided', or 'pcg64_choice'."
            )

        total_evaluated_rows += int(len(eval_idx))
        if len(eval_idx) == 0:
            continue

        X_sub = X_va[eval_idx]
        va_prices_sub = va_prices_2d.T.reshape(-1)[eval_idx]
        orig_sub = pred_orig_flat[eval_idx]
        pert_all5_sub = _apply_perturbation_and_predict(
            bst, X_sub, all5_cols, va_prices_sub, iter_limit
        )
        pert_sel3_sub = _apply_perturbation_and_predict(
            bst, X_sub, sel_cols, va_prices_sub, iter_limit
        )

        orig_parts_all5.append(orig_sub)
        pert_parts_all5.append(pert_all5_sub)
        orig_parts_sel3.append(orig_sub)
        pert_parts_sel3.append(pert_sel3_sub)

    def _summarize_variant(
        orig_parts: list[np.ndarray],
        pert_parts: list[np.ndarray],
        cols: Sequence[str],
    ) -> dict[str, Any]:
        if not orig_parts:
            return {
                "columns": list(cols),
                "status": CheckStatus.NO_SAMPLES.value,
                "n_eligible_rows": int(total_eligible_rows),
                "n_evaluated_rows": 0,
                "pass_rate": None,
                "strict_increase_rate": None,
                "tie_count": 0,
                "zero_pred_count": 0,
                "median_ratio": None,
                "total_ratio": None,
            }
        orig_v = np.concatenate(orig_parts).astype(np.float64)
        pert_v = np.concatenate(pert_parts).astype(np.float64)
        n_eval = int(len(orig_v))
        if n_eval == 0:
            return {
                "columns": list(cols),
                "status": CheckStatus.NO_SAMPLES.value,
                "n_eligible_rows": int(total_eligible_rows),
                "n_evaluated_rows": 0,
                "pass_rate": None,
                "strict_increase_rate": None,
                "tie_count": 0,
                "zero_pred_count": 0,
                "median_ratio": None,
                "total_ratio": None,
            }
        pass_rate = float(np.mean(pert_v >= (orig_v - tie_tol_f)))
        strict_increase_rate = float(np.mean(pert_v > (orig_v + tie_tol_f)))
        tie_count = int(np.sum(np.abs(pert_v - orig_v) <= tie_tol_f))
        zero_pred_count = int(np.sum(orig_v == 0.0))
        pos_mask = orig_v > 0.0
        median_ratio: float | None = None
        if np.any(pos_mask):
            m_val = float(np.median(pert_v[pos_mask] / orig_v[pos_mask]))
            if math.isfinite(m_val):
                median_ratio = m_val
        sum_orig = float(np.sum(orig_v))
        sum_pert = float(np.sum(pert_v))
        if sum_orig > 0.0 and math.isfinite(sum_pert / sum_orig):
            total_ratio: float | None = float(sum_pert / sum_orig)
            status = "ok"
        else:
            total_ratio = None
            status = "zero_denominator"
        return {
            "columns": list(cols),
            "status": status,
            "n_eligible_rows": int(total_eligible_rows),
            "n_evaluated_rows": n_eval,
            "pass_rate": pass_rate,
            "strict_increase_rate": strict_increase_rate,
            "tie_count": tie_count,
            "zero_pred_count": zero_pred_count,
            "median_ratio": median_ratio,
            "total_ratio": total_ratio,
        }

    dir_all5 = _summarize_variant(orig_parts_all5, pert_parts_all5, all5_cols)
    dir_sel3 = _summarize_variant(orig_parts_sel3, pert_parts_sel3, sel_cols)

    has_monotone = xgb_params.get("monotone_constraints") is not None
    primary = dir_sel3 if has_monotone else dir_all5

    return {
        "dir_diagnostics_version": DIR_DIAGNOSTICS_VERSION,
        "diagnostic_semantics": "feature_level_price_cut_input_reaction_fixed_denominators",
        "exp_id": str(exp_id),
        "model_name": str(meta.get("model_name", "")),
        "cv_protocol_version": str(meta.get("cv_protocol_version", TEMPORAL_CV_PROTOCOL_VERSION)),
        "fit_context_sha256": meta.get("fit_context_sha256"),
        "oof_sha256": meta.get("oof_sha256"),
        "folds_evaluated": [int(f) for f in target_folds],
        "model_files_sha256_evaluated": eval_shas,
        "feature_names_sha256": feature_names_sha256,
        "selective_monotone_cols": list(sel_cols),
        "row_order_convention": "day_outer_series_inner",
        "row_filter": "on_sale_finite_sell_price_gt_0",
        "sampling": {
            "mode": effective_sampling_mode,
            "sample_size": (int(sample_size) if sample_size is not None else None),
            "seed": int(seed),
            "n_eligible_rows": int(total_eligible_rows),
            "n_evaluated_rows": int(total_evaluated_rows),
        },
        "perturbation": {
            "price_cut_factor": float(factor),
            "sell_price_transform": "factor * p",
            "relative_price_transform": "factor * (1 + r) - 1",
            "denominators_held_fixed": True,
            "dir_all5_cols": list(all5_cols),
            "dir_sel3_cols": list(sel_cols),
        },
        "prediction_contract": {
            "dtype": "float32",
            "device": eff_device,
            "oof_parity_tol": float(parity_tol),
            "oof_parity_max_abs_diff": float(max_parity_diff),
            "oof_parity_passed": True,
            "tie_tol": float(tie_tol_f),
        },
        "dir_all5": dir_all5,
        "dir_sel3": dir_sel3,
        "dir_all5_pass_rate": dir_all5["pass_rate"],
        "dir_all5_total_ratio": dir_all5["total_ratio"],
        "dir_all5_median_ratio": dir_all5["median_ratio"],
        "dir_sel3_pass_rate": dir_sel3["pass_rate"],
        "dir_sel3_total_ratio": dir_sel3["total_ratio"],
        "dir_sel3_median_ratio": dir_sel3["median_ratio"],
        "pass_rate": primary["pass_rate"],
        "total_ratio": primary["total_ratio"],
        "median_ratio": primary["median_ratio"],
    }


def run_xgboost_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    objective_name: str,
    tweedie_power: float | None,
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    model_name: str = "xgboost",
    baseline_oof: np.ndarray | None = None,
    dir_diagnostics: dict[str, Any] | None = None,
    compute_dir_diagnostics: bool | None = None,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
    verified_e00: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy XGBoost (`E08`, `E11`, `E11-DIR` — `QuantileDMatrix`, CUDA + CPU dự phòng)."""
    import xgboost as xgb

    if compute_dir_diagnostics is True and not save_models:
        raise ValueError("compute_dir_diagnostics=True requires save_models=True.")

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)

    class _ChunkArrayIter(xgb.DataIter):
        """Bộ lặp cấp dữ liệu theo khối cho `QuantileDMatrix` nhằm hạn chế đỉnh VRAM."""

        def __init__(self, X_arr: np.ndarray, y_arr: np.ndarray, chunk_size: int) -> None:
            super().__init__()
            self._X = X_arr
            self._y = y_arr
            self._chunk = max(1, int(chunk_size))
            self._pos = 0

        def next(self, input_data: Any) -> int:
            if self._pos >= len(self._X):
                return 0
            end = min(self._pos + self._chunk, len(self._X))
            input_data(data=self._X[self._pos : end], label=self._y[self._pos : end])
            self._pos = end
            return 1

        def reset(self) -> None:
            self._pos = 0

    cfg = _normalize_stage4_config(cfg)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = _resolve_cv_embargo_days(cfg)
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    xgb_cfg = cfg.get("stage4", {}).get("xgboost", {})

    n_estimators = int(xgb_cfg.get("n_estimators", 500))
    early_stopping = int(xgb_cfg.get("early_stopping_rounds", 50))
    max_bin = int(xgb_cfg.get("max_bin", 256))
    chunk_rows = int(xgb_cfg.get("chunk_rows", 5_000_000))
    prefer_gpu = bool(xgb_cfg.get("prefer_gpu", True))
    device = "cuda" if prefer_gpu else "cpu"

    xgb_obj = "count:poisson" if objective_name == "poisson" else "reg:tweedie"
    params: dict[str, Any] = {
        "objective": xgb_obj,
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": device,
        "learning_rate": float(xgb_cfg.get("learning_rate", 0.05)),
        "max_depth": int(xgb_cfg.get("max_depth", 8)),
        "min_child_weight": float(xgb_cfg.get("min_child_weight", 50.0)),
        "subsample": float(xgb_cfg.get("subsample", 0.8)),
        "colsample_bytree": float(xgb_cfg.get("colsample_bytree", 0.8)),
        "reg_alpha": float(xgb_cfg.get("reg_alpha", 0.1)),
        "reg_lambda": float(xgb_cfg.get("reg_lambda", 1.0)),
        "max_bin": max_bin,
        "seed": seed,
    }
    if xgb_obj == "reg:tweedie":
        params["tweedie_variance_power"] = float(
            tweedie_power if tweedie_power is not None else 1.1
        )
    if xgb_cfg.get("monotone_constraints") is not None:
        params["monotone_constraints"] = tuple(int(v) for v in xgb_cfg["monotone_constraints"])

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    model_files: list[str] = []

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, model_name)
    resumed_any = False
    missing_resume_runtime = False
    loaded_prior_fold_obs_times: list[float] = []
    ckpt_load_wall_sec = 0.0
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag=model_name,
        spec=spec,
        model_config={
            "xgboost_params": params,
            "n_estimators": n_estimators,
            "early_stopping_rounds": early_stopping,
        },
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    try:
        for f_pos, split in enumerate(fold_splits):
            t_fold = time.perf_counter()
            fold_id = int(split["fold"])
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            n_va = len(va_idx)

            t_ck = time.perf_counter()
            loaded = _load_fold_checkpoint(
                ckpt_dir,
                fold_id,
                (n_series, n_va),
                val_prices_2d=store.price_mat[:, va_idx],
                require_release_zero_compliance=enforce_release_zero_mask,
                expected_context_fingerprint=fold_ctx_fps[f_pos],
                require_model_file=bool(save_models),
                expected_exp_id=exp_id,
            )
            if loaded is not None:
                ck_meta, ck_pred = loaded
                resumed_any = True
                oof_preds[f_pos] = ck_pred
                # PT02-L2-04: Chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
                # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
                ev_ck = evaluator.evaluate_fold(
                    train_sales_2d=store.sales_mat[:, tr_idx],
                    train_prices_2d=store.price_mat[:, tr_idx],
                    val_true_2d=store.sales_mat[:, va_idx],
                    val_pred_2d=ck_pred.astype(np.float64),
                    weight_window_days=weight_window_days,
                )
                fold_wrmsse.append(float(ev_ck["wrmsse"]))
                fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
                fold_best_iters.append(int(ck_meta["best_iter"]))
                ck_rt_hint = (
                    str(ck_meta.get("runtime_status", "")).strip().lower()
                    if ck_meta.get("runtime_status") is not None
                    else ""
                )
                ck_dt = _parse_valid_nonneg_float(ck_meta.get("fold_dt"))
                ck_obs_dt = _parse_valid_nonneg_float(ck_meta.get("observed_fold_dt"))
                if ck_rt_hint in _UNMEASURED_RESOURCE_HINTS or ck_dt is None:
                    missing_resume_runtime = True
                    obs_dt_val = ck_obs_dt if ck_obs_dt is not None else ck_dt
                    if obs_dt_val is not None:
                        loaded_prior_fold_obs_times.append(obs_dt_val)
                    dt_str = "N/A"
                else:
                    fold_times.append(ck_dt)
                    loaded_prior_fold_obs_times.append(ck_dt)
                    dt_str = f"{ck_dt:.1f}s"
                params["device"] = str(ck_meta.get("device", params["device"]))
                ck_ram_hint = (
                    str(ck_meta.get("ram_status", "")).strip().lower()
                    if ck_meta.get("ram_status") is not None
                    else ""
                )
                ck_ram = _parse_valid_pos_float(ck_meta.get("peak_ram_mb"))
                ck_obs_ram = _parse_valid_pos_float(ck_meta.get("observed_peak_ram_mb"))
                if ck_ram_hint in _UNMEASURED_RESOURCE_HINTS or ck_ram is None:
                    obs_ram_prior = ck_obs_ram if ck_obs_ram is not None else ck_ram
                    if obs_ram_prior is not None:
                        ram_tracker.merge_resumed_fold_ram(obs_ram_prior)
                    ram_tracker.mark_partial_resumed()
                else:
                    ram_tracker.merge_resumed_fold_ram(ck_ram)
                if save_models and ck_meta.get("model_file"):
                    model_files.append(str(ck_meta["model_file"]))
                print(
                    f"[{exp_id}] Fold {fold_id} ({params['device']}, resumed): "
                    f"WRMSSE={fold_wrmsse[-1]:.4f}, best_iter={fold_best_iters[-1]}, "
                    f"dt={dt_str}",
                    flush=True,
                )
                ckpt_load_wall_sec += time.perf_counter() - t_ck
                continue

            # Bước 1: Chọn `best_iter` bằng early stopping CHỈ trên `(inner_train, inner_val)`.
            in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
            in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
            X_in_tr = in_mats["X_tr"]
            y_in_tr = in_mats["y_tr"]
            X_in_va = in_mats["X_va"]
            y_in_va = in_mats["y_va"]
            ram_tracker.sample()

            d_in_tr = xgb.QuantileDMatrix(
                _ChunkArrayIter(X_in_tr, y_in_tr, chunk_rows), max_bin=max_bin
            )
            del X_in_tr, y_in_tr
            in_mats["X_tr"] = None
            in_mats["y_tr"] = None
            gc.collect()
            ram_tracker.sample()

            d_in_va = xgb.QuantileDMatrix(X_in_va, label=y_in_va, ref=d_in_tr, max_bin=max_bin)
            try:
                es_bst = xgb.train(
                    params=params,
                    dtrain=d_in_tr,
                    num_boost_round=n_estimators,
                    evals=[(d_in_va, "inner_val")],
                    early_stopping_rounds=early_stopping,
                    verbose_eval=False,
                )
            except Exception:
                if params["device"] == "cuda":
                    params["device"] = "cpu"
                    es_bst = xgb.train(
                        params=params,
                        dtrain=d_in_tr,
                        num_boost_round=n_estimators,
                        evals=[(d_in_va, "inner_val")],
                        early_stopping_rounds=early_stopping,
                        verbose_eval=False,
                    )
                else:
                    raise
            best_iter = max(1, int(getattr(es_bst, "best_iteration", n_estimators - 1)) + 1)
            fold_best_iters.append(best_iter)
            del d_in_tr, d_in_va, X_in_va, y_in_va, es_bst, in_mats
            gc.collect()
            ram_tracker.sample()

            # Bước 2: Refit trên toàn bộ outer train với đúng `best_iter` cây (KHÔNG truyền `y_va`).
            mats = store.build_fold_matrices(tr_idx, va_idx, spec)
            X_tr = mats["X_tr"]
            y_tr = mats["y_tr"]
            X_va = mats["X_va"]
            mats["y_va"] = None
            ram_tracker.sample()

            dtrain = xgb.QuantileDMatrix(_ChunkArrayIter(X_tr, y_tr, chunk_rows), max_bin=max_bin)
            del X_tr, y_tr
            mats["X_tr"] = None
            mats["y_tr"] = None
            gc.collect()
            ram_tracker.sample()

            try:
                bst = xgb.train(
                    params=params,
                    dtrain=dtrain,
                    num_boost_round=best_iter,
                    verbose_eval=False,
                )
            except Exception:
                if params["device"] == "cuda":
                    params["device"] = "cpu"
                    bst = xgb.train(
                        params=params,
                        dtrain=dtrain,
                        num_boost_round=best_iter,
                        verbose_eval=False,
                    )
                else:
                    raise
            ram_tracker.sample()

            dval = xgb.DMatrix(X_va)
            raw_pred = bst.predict(dval, iteration_range=(0, best_iter))
            pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
            if enforce_release_zero_mask:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
            oof_preds[f_pos] = pred_2d.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

            mf_str = ""
            if save_models:
                mf = paths.models_dir / f"{slug}_xgboost_fold_{fold_id}.ubj"
                # Cắt đúng `best_iter` cây trước khi lưu để chặn Training-Serving Skew ở GĐ 5–6.
                trimmed_bst = bst[:best_iter]
                trimmed_bst.set_attr(best_iteration=str(best_iter - 1))
                _atomic_save_model_file(
                    mf, lambda tmp_p, _tb=trimmed_bst: _tb.save_model(str(tmp_p))
                )
                mf_str = str(mf)
                model_files.append(mf_str)

            fold_dt = float(time.perf_counter() - t_fold)
            fold_times.append(fold_dt)
            obs_ram = ram_tracker.observed_peak_mb
            _save_fold_checkpoint(
                ckpt_dir,
                fold_id,
                {
                    "wrmsse": float(ev["wrmsse"]),
                    "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                    "best_iter": best_iter,
                    "fold_dt": fold_dt,
                    "device": params["device"],
                    "peak_ram_mb": (float(obs_ram) if obs_ram is not None else None),
                    "ram_status": ("measured" if obs_ram is not None else "unavailable"),
                    "model_file": mf_str,
                },
                pred_2d,
                filter_structural_zeros=bool(spec.filter_structural_zeros),
                enforce_release_zero_mask=enforce_release_zero_mask,
                context_fingerprint=fold_ctx_fps[f_pos],
                val_label_sha256=fold_val_lbl_fps[f_pos],
                exp_id=exp_id,
            )
            print(
                f"[{exp_id}] Fold {fold_id} ({params['device']}): WRMSSE={ev['wrmsse']:.4f}, "
                f"best_iter={best_iter}, dt={fold_dt:.1f}s",
                flush=True,
            )
            del dtrain, dval, X_va, bst, mats
            gc.collect()
            ram_tracker.sample()

        cold_start_diag: dict[str, Any] | None = None
        cs_recent_weeks, cs_max_ratio, _ = _resolve_cold_start_config(thresholds)
        if store.day_wm_yr_wk is not None:
            ref_oof_xgb: np.ndarray | None = None
            if baseline_oof is not None:
                ok_b, _ = validate_oof_array(
                    baseline_oof,
                    expected_shape=oof_preds.shape,
                    require_non_negative=True,
                )
                if not ok_b:
                    cold_start_diag = _invalid_baseline_cold_start_diag(
                        cs_recent_weeks, cs_max_ratio
                    )
                else:
                    ref_oof_xgb = baseline_oof
            elif (
                verified_e00 is not None
                and verified_e00.get("status") == "ok"
                and verified_e00.get("oof_arr") is not None
                and verified_e00["oof_arr"].shape == oof_preds.shape
            ):
                ref_oof_xgb = verified_e00["oof_arr"]

            if ref_oof_xgb is not None:
                cs_raw = evaluate_cold_start_bound(
                    oof_preds=oof_preds,
                    baseline_oof=ref_oof_xgb,
                    sales_mat=store.sales_mat,
                    price_mat=store.price_mat,
                    day_wm_yr_wk=store.day_wm_yr_wk,
                    fold_splits=fold_splits,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                cold_start_diag = _attach_cold_start_provenance(
                    cs_raw,
                    exp_id=exp_id,
                    e00_art=verified_e00,
                    sales_mat=store.sales_mat,
                    price_mat=store.price_mat,
                    day_wm_yr_wk=store.day_wm_yr_wk,
                    fold_splits=fold_splits,
                    sku_order_sha256=evaluator.sku_order_sha256,
                    hierarchy_sha256=evaluator.hierarchy_sha256,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
    finally:
        ram_tracker.stop()

    p2_exec_sec = max(0.0, (time.perf_counter() - t_start) - ckpt_load_wall_sec)
    if resumed_any:
        if missing_resume_runtime:
            train_time_sec: float | None = None
            runtime_status = "partial_resumed"
            observed_step_runtime_sec: float | None = float(
                sum(loaded_prior_fold_obs_times) + p2_exec_sec
            )
            fold_times_out: list[float] | None = None
        else:
            train_time_sec = float(sum(fold_times))
            runtime_status = "measured"
            observed_step_runtime_sec = train_time_sec
            fold_times_out = fold_times
    else:
        train_time_sec = p2_exec_sec
        runtime_status = "measured"
        observed_step_runtime_sec = train_time_sec
        fold_times_out = fold_times
    peak_ram_mb: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    obs_ram_final = ram_tracker.observed_peak_mb
    observed_step_peak_ram_mb: float | None = (
        float(obs_ram_final)
        if (obs_ram_final is not None and math.isfinite(obs_ram_final) and obs_ram_final > 0.0)
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse

    spec_fnames = store.feature_names_for_spec(spec)
    cs_note = _format_cold_start_note_tag(cold_start_diag, prefix="", suffix=", ")

    tweedie_p_str = params.get("tweedie_variance_power", "N/A")
    if params.get("monotone_constraints") is not None:
        dir_note = _format_dir_note_prefix(dir_diagnostics)
        notes = (
            f"XGBoost {params['device']} monotone (-1 on 3 rel price cols, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"{dir_note}delta_vs_ref={delta:+.4f}, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )
    elif exp_id.startswith("E11"):
        notes = (
            f"XGBoost {params['device']} ({xgb_obj}, p={tweedie_p_str}, "
            f"depth={params['max_depth']}, lr={params['learning_rate']}, n_est={n_estimators}, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"delta_vs_ref={delta:+.4f}, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )
    else:
        notes = (
            f"XGBoost {params['device']} ({xgb_obj}, p={tweedie_p_str}, "
            f"depth={params['max_depth']}, lr={params['learning_rate']}, n_est={n_estimators}, "
            f"best_iters={fold_best_iters}, n_feats={len(spec_fnames)}, "
            f"delta_vs_ref={delta:+.4f}, OOF retained for E10 diversity, {cs_note}"
            f"folds={[round(v, 4) for v in fold_wrmsse]})"
        )

    extra_meta: dict[str, Any] = {
        "feature_spec": asdict(spec),
        "feature_names": spec_fnames,
        "xgboost_params": params,
        "n_estimators_budget": n_estimators,
        "fold_best_iterations": fold_best_iters,
        "fold_times_sec": fold_times_out,
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "early_stopping_source": "inner_val",
        "model_files": model_files,
        "runtime_status": runtime_status,
        "observed_step_runtime_sec": observed_step_runtime_sec,
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if observed_step_peak_ram_mb is not None:
        extra_meta["observed_step_peak_ram_mb"] = observed_step_peak_ram_mb
    if dir_diagnostics is not None:
        extra_meta["dir_diagnostics"] = dict(dir_diagnostics)
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name=model_name,
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )
    should_compute_dir = (
        dir_diagnostics is None
        and bool(save_models)
        and (
            compute_dir_diagnostics is True
            or (compute_dir_diagnostics is None and exp_id == "E11-DIR")
        )
    )
    if should_compute_dir:
        dir_cfg = dict(cfg.get("stage4", {}).get("dir_diagnostics", {}))
        sel_cols_cfg = cfg.get("stage4", {}).get("e11_e13", {}).get(
            "selective_monotone_cols", SELECTIVE_MONO_COLS
        )
        computed_dir = compute_e11_dir_diagnostics(
            exp_id=exp_id,
            meta=res,
            store=store,
            spec=spec,
            fold_splits=fold_splits,
            oof_arr=oof_preds,
            price_mat=store.price_mat,
            folds=dir_cfg.get("folds"),
            sampling_mode=str(dir_cfg.get("sampling_mode", "full_eligible")),
            sample_size=dir_cfg.get("sample_size"),
            seed=seed,
            price_cut_factor=float(dir_cfg.get("price_cut_factor", 0.8)),
            oof_parity_tol=float(dir_cfg.get("oof_parity_tol", 1e-4)),
            tie_tol=float(dir_cfg.get("tie_tol", 0.0)),
            selective_monotone_cols=tuple(str(c) for c in sel_cols_cfg),
            device=params["device"],
            enforce_release_zero_mask=enforce_release_zero_mask,
            models_dir=paths.models_dir,
        )
        res["dir_diagnostics"] = computed_dir
        res["notes"] = _rebuild_rescored_notes(exp_id, res)
        _atomic_write_json(
            Path(res["meta_path"]),
            _prepare_portable_meta_payload(res, paths.root),
        )
        if log_to_csv and not _DEFER_CSV_SYNC_TO_SUITE.get():
            record = _build_experiment_record_from_meta(exp_id, res)
            log_experiment(
                record,
                paths.reports_dir / "experiments.csv",
                use_mlflow=False,
                replace_existing=True,
            )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res


def run_optuna_lgbm_experiment(
    exp_id: str,
    hypothesis: str,
    spec: Stage4FeatureSpec,
    base_lgb_params: dict[str, Any],
    store: Stage4FeatureStore,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    reference_exp_id: str | None = None,
    enforce_release_zero_mask: bool = True,
    context_fingerprints: dict[str, str] | None = None,
    force_fresh_study: bool = False,
) -> dict[str, Any]:
    """Chạy `E09`: tinh chỉnh LightGBM lồng nhau theo từng fold trên `(inner_train, inner_val)`.

    Tuyệt đối không dùng nhãn `outer val` của fold hiện tại hoặc bất kỳ fold tương lai nào
    cho Optuna hay early stopping; mỗi fold `f` tối ưu riêng trong `train_idx[f]`, chọn
    `best_iter` trong `train_idx[f]`, refit trên toàn bộ `train_idx[f]` và dự báo `val_idx[f]`
    đúng một lần.
    """
    import optuna
    from sqlalchemy.pool import NullPool

    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    embargo_days = _resolve_cv_embargo_days(cfg)
    thresholds = dict(cfg.get("satisficing_thresholds", {}))

    opt_cfg = cfg.get("stage4", {}).get("optuna", {})
    ss_lo, ss_hi, sf_choices = _validate_optuna_bagging_space(opt_cfg, base_lgb_params)
    n_trials = int(opt_cfg.get("n_trials", 10))
    search_n_est = int(opt_cfg.get("search_n_estimators", 120))
    search_es = int(opt_cfg.get("search_early_stopping_rounds", 30))
    final_n_est = int(opt_cfg.get("final_n_estimators", 280))
    final_es = int(opt_cfg.get("final_early_stopping_rounds", 50))
    space = opt_cfg.get("space", {})

    def _bounds(key: str, default: tuple[float, float]) -> tuple[float, float]:
        vals = space.get(key, default)
        return float(vals[0]), float(vals[1])

    lr_lo, lr_hi = _bounds("learning_rate", (0.04, 0.12))
    nl_lo, nl_hi = _bounds("num_leaves", (31, 127))
    mcs_lo, mcs_hi = _bounds("min_child_samples", (40, 250))
    cs_lo, cs_hi = _bounds("colsample_bytree", (0.6, 0.95))
    ra_lo, ra_hi = _bounds("reg_alpha", (1e-3, 10.0))
    rl_lo, rl_hi = _bounds("reg_lambda", (1e-3, 20.0))

    n_folds = len(fold_splits)
    n_series = store.n_series
    horizon = len(fold_splits[0]["val_days"])
    expected_sz_version = (
        STRUCTURAL_ZERO_RULE_VERSION if enforce_release_zero_mask else "disabled"
    )

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = paths.models_dir / ".checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    slug = _exp_id_slug(exp_id)
    ckpt_dir = _fold_checkpoint_dir(paths, exp_id, "lightgbm_tuned")
    optuna_model_cfg = {
        "base_lgb_params": dict(base_lgb_params),
        "n_trials": n_trials,
        "search_n_estimators": search_n_est,
        "search_early_stopping_rounds": search_es,
        "final_n_estimators": final_n_est,
        "final_early_stopping_rounds": final_es,
        "space": {
            "learning_rate": [lr_lo, lr_hi],
            "num_leaves": [nl_lo, nl_hi],
            "min_child_samples": [mcs_lo, mcs_hi],
            "colsample_bytree": [cs_lo, cs_hi],
            "subsample": [ss_lo, ss_hi],
            "subsample_freq": list(sf_choices),
            "reg_alpha": [ra_lo, ra_hi],
            "reg_lambda": [rl_lo, rl_hi],
        },
    }
    fold_ctx_fps, fold_val_lbl_fps = _compute_runner_fold_fingerprints(
        store=store,
        fold_splits=fold_splits,
        exp_id=exp_id,
        model_tag="lightgbm_tuned",
        spec=spec,
        model_config=optuna_model_cfg,
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        enforce_release_zero_mask=enforce_release_zero_mask,
    )

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    oof_preds = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    fold_wrmsse: list[float] = []
    fold_level_wrmsse: dict[int, dict[int, float]] = {}
    fold_best_iters: list[int] = []
    fold_times: list[float] = []
    fold_train_rows: list[int] = []
    fold_best_params: list[dict[str, Any]] = []
    fold_studies_summary: list[dict[str, Any]] = []
    model_files: list[str] = []
    total_search_time_sec = 0.0
    resumed_any = False
    resumed_optuna_any = False
    missing_resume_runtime = False
    loaded_prior_fold_obs_times: list[float] = []
    ckpt_load_wall_sec = 0.0

    try:
        for f_pos, split in enumerate(fold_splits):
            t_fold = time.perf_counter()
            fold_id = int(split["fold"])
            tr_idx = split["train_idx"]
            va_idx = split["val_idx"]
            n_va = len(va_idx)
            fold_ctx_fp = fold_ctx_fps[f_pos]

            t_ck = time.perf_counter()
            loaded = (
                None
                if force_fresh_study
                else _load_fold_checkpoint(
                    ckpt_dir,
                    fold_id,
                    (n_series, n_va),
                    val_prices_2d=store.price_mat[:, va_idx],
                    require_release_zero_compliance=enforce_release_zero_mask,
                    expected_context_fingerprint=fold_ctx_fp,
                    require_model_file=bool(save_models),
                    expected_exp_id=exp_id,
                )
            )
            if loaded is not None and isinstance(loaded[0].get("best_params"), dict):
                ck_meta, ck_pred = loaded
                resumed_any = True
                oof_preds[f_pos] = ck_pred
                # PT02-L2-04: Chấm lại WRMSSE từ dự báo checkpoint đã xác minh SHA-256 & ngữ cảnh
                # thay vì tin mù điểm lưu trong JSON checkpoint (chống giả mạo điểm âm/sai).
                ev_ck = evaluator.evaluate_fold(
                    train_sales_2d=store.sales_mat[:, tr_idx],
                    train_prices_2d=store.price_mat[:, tr_idx],
                    val_true_2d=store.sales_mat[:, va_idx],
                    val_pred_2d=ck_pred.astype(np.float64),
                    weight_window_days=weight_window_days,
                )
                fold_wrmsse.append(float(ev_ck["wrmsse"]))
                fold_level_wrmsse[fold_id] = ev_ck["level_wrmsse"]
                fold_best_iters.append(int(ck_meta["best_iter"]))
                ck_partial_sql = bool(ck_meta.get("partial_sql_resumed", False))
                ck_rt_hint = (
                    str(ck_meta.get("runtime_status", "")).strip().lower()
                    if ck_meta.get("runtime_status") is not None
                    else ""
                )
                ck_dt = _parse_valid_nonneg_float(ck_meta.get("fold_dt"))
                ck_obs_dt = _parse_valid_nonneg_float(ck_meta.get("observed_fold_dt"))
                if ck_partial_sql or ck_rt_hint in _UNMEASURED_RESOURCE_HINTS or ck_dt is None:
                    missing_resume_runtime = True
                    if ck_partial_sql:
                        resumed_optuna_any = True
                    obs_dt_val = ck_obs_dt if ck_obs_dt is not None else ck_dt
                    if obs_dt_val is not None:
                        loaded_prior_fold_obs_times.append(obs_dt_val)
                else:
                    fold_times.append(ck_dt)
                    loaded_prior_fold_obs_times.append(ck_dt)
                fold_train_rows.append(int(ck_meta["n_train_rows"]))
                fold_best_params.append(dict(ck_meta["best_params"]))
                fold_studies_summary.append(dict(ck_meta.get("study_summary", {"fold": fold_id})))
                total_search_time_sec += float(ck_meta.get("search_time_sec", 0.0))
                ck_ram_hint = (
                    str(ck_meta.get("ram_status", "")).strip().lower()
                    if ck_meta.get("ram_status") is not None
                    else ""
                )
                ck_ram = _parse_valid_pos_float(ck_meta.get("peak_ram_mb"))
                ck_obs_ram = _parse_valid_pos_float(ck_meta.get("observed_peak_ram_mb"))
                if ck_partial_sql or ck_ram_hint in _UNMEASURED_RESOURCE_HINTS or ck_ram is None:
                    obs_ram_prior = ck_obs_ram if ck_obs_ram is not None else ck_ram
                    if obs_ram_prior is not None:
                        ram_tracker.merge_resumed_fold_ram(obs_ram_prior)
                    ram_tracker.mark_partial_resumed()
                else:
                    ram_tracker.merge_resumed_fold_ram(ck_ram)
                if save_models and ck_meta.get("model_file"):
                    model_files.append(str(ck_meta["model_file"]))
                ckpt_load_wall_sec += time.perf_counter() - t_ck
                continue

        # Bước 1: Tách `(inner_train, inner_val)` hoàn toàn nằm trong `tr_idx` của riêng fold này.
            in_tr_idx, in_va_idx = _split_outer_train_inner_val(tr_idx, n_va)
            n_in_va = len(in_va_idx)
            in_mats = store.build_fold_matrices(in_tr_idx, in_va_idx, spec)
            X_in_tr = in_mats["X_tr"]
            y_in_tr = in_mats["y_tr"]
            X_in_va = in_mats["X_va"]
            y_in_va = in_mats["y_va"]
            in_fnames = in_mats["feature_names"]
            in_cats = in_mats["categorical_indices"]
            ram_tracker.sample()

            ctx_tag = fold_ctx_fp[:16]
            db_path = ckpt_root / f"{slug}_optuna_fold_{fold_id}_{ctx_tag}.db"
            study_name = f"{slug}_fold_{fold_id}_{ctx_tag}_study"
            fold_seed = seed + fold_id
            try:
                from sqlalchemy.exc import SQLAlchemyError as _SQLAlchemyError
            except ImportError:
                _SQLAlchemyError = sqlite3.DatabaseError

            if force_fresh_study:
                _unlink_optuna_db_and_sidecars(
                    db_path,
                    fold_id=fold_id,
                    study_name=study_name,
                )
            else:
                _inspect_optuna_sqlite_db(
                    db_path,
                    fold_id=fold_id,
                    study_name=study_name,
                )

            storage_url = f"sqlite:///{db_path.resolve().as_posix()}"
            sampler = optuna.samplers.TPESampler(seed=fold_seed)
            storage: Any = None
            study: Any = None
            try:
                storage = optuna.storages.RDBStorage(
                    storage_url,
                    engine_kwargs={"poolclass": NullPool, "connect_args": {"timeout": 5.0}},
                )
                study = optuna.create_study(
                    study_name=study_name,
                    storage=storage,
                    direction="minimize",
                    sampler=sampler,
                    pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0),
                    load_if_exists=not force_fresh_study,
                )
                trials_snapshot = list(study.trials)
                attrs_snapshot = dict(study.user_attrs)
            except (KeyboardInterrupt, SystemExit, InterruptedError):
                _dispose_optuna_study_storage(study, storage=storage)
                raise
            except (sqlite3.DatabaseError, _SQLAlchemyError, OSError, RuntimeError) as exc:
                _dispose_optuna_study_storage(study, storage=storage)
                if isinstance(exc, RuntimeError) and "[E09][fold=" in str(exc):
                    raise
                sidecars = [p for p in _optuna_db_sidecar_paths(db_path) if p.exists()]
                msg_lower = str(exc).lower()
                if isinstance(exc, RuntimeError) and (
                    "compatible with the table schema" in msg_lower
                    or "optuna storage upgrade" in msg_lower
                    or "alembic" in msg_lower
                ):
                    cat = "Optuna storage schema/version incompatibility"
                else:
                    cat = "Optuna SQLite storage open/read failure"
                raise RuntimeError(
                    _format_optuna_db_error(
                        fold_id=fold_id,
                        study_name=study_name,
                        category=cat,
                        db_path=db_path,
                        sidecars=sidecars,
                        root_cause=f"{type(exc).__name__}: {exc}",
                    )
                ) from exc
            except BaseException:
                _dispose_optuna_study_storage(study, storage=storage)
                raise

            done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            incomplete_states = (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.FAIL)
            need_recreate = False
            if len(trials_snapshot) > 0:
                has_incomplete = any(t.state in incomplete_states for t in trials_snapshot)
                if (
                    has_incomplete
                    or attrs_snapshot.get("metric_version") != WRMSSE_METRIC_VERSION
                    or attrs_snapshot.get("structural_zero_version") != expected_sz_version
                    or attrs_snapshot.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION
                    or attrs_snapshot.get("context_fingerprint_version")
                    != CONTEXT_FINGERPRINT_VERSION
                    or attrs_snapshot.get("context_fingerprint") != fold_ctx_fp
                ):
                    need_recreate = True
                else:
                    done_list = [t for t in trials_snapshot if t.state in done_states]
                    done_now = len(done_list)
                    if 0 < done_now < n_trials:
                        # PT02-L2-06: Xác minh trạng thái RNG khớp chính xác trial cuối và
                        # toàn bộ lịch sử trial đã hoàn tất; nếu lệch (ngắt trước callback
                        # lưu RNG hoặc study dở) thì tạo lại study từ đầu theo đúng `fold_seed`.
                        saved_rng = attrs_snapshot.get("tpe_sampler_state")
                        last_done_num = max(int(t.number) for t in done_list)
                        hist_sha = compute_optuna_trial_history_sha256(trials_snapshot)
                        if not restore_tpe_sampler_state(
                            sampler,
                            saved_rng,
                            expected_last_trial_number=last_done_num,
                            expected_completed_trial_count=done_now,
                            expected_trial_history_sha256=hist_sha,
                        ):
                            need_recreate = True
            if need_recreate:
                try:
                    optuna.delete_study(study_name=study_name, storage=storage)
                    sampler = optuna.samplers.TPESampler(seed=fold_seed)
                    study = optuna.create_study(
                        study_name=study_name,
                        storage=storage,
                        direction="minimize",
                        sampler=sampler,
                        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0),
                        load_if_exists=False,
                    )
                except (KeyboardInterrupt, SystemExit, InterruptedError):
                    _dispose_optuna_study_storage(study, storage=storage)
                    raise
                except (sqlite3.DatabaseError, _SQLAlchemyError, OSError, RuntimeError) as exc:
                    _dispose_optuna_study_storage(study, storage=storage)
                    sidecars = [p for p in _optuna_db_sidecar_paths(db_path) if p.exists()]
                    raise RuntimeError(
                        _format_optuna_db_error(
                            fold_id=fold_id,
                            study_name=study_name,
                            category="Optuna study recreate failure",
                            db_path=db_path,
                            sidecars=sidecars,
                            root_cause=f"{type(exc).__name__}: {exc}",
                        )
                    ) from exc
                except BaseException:
                    _dispose_optuna_study_storage(study, storage=storage)
                    raise
            reused_done_count = (
                0
                if need_recreate
                else sum(1 for t in trials_snapshot if t.state in done_states)
            )
            fold_partial_sql_resumed = bool(
                (not need_recreate) and len(trials_snapshot) > 0 and reused_done_count > 0
            )
            if fold_partial_sql_resumed:
                resumed_optuna_any = True
                ram_tracker.mark_partial_resumed()

            def _objective(
                trial: optuna.Trial,
                _x_tr: np.ndarray = X_in_tr,
                _y_tr: np.ndarray = y_in_tr,
                _x_va: np.ndarray = X_in_va,
                _y_va: np.ndarray = y_in_va,
            ) -> float:
                t_trial = time.perf_counter()
                trial_params = dict(base_lgb_params)
                trial_params.pop("bagging_fraction", None)
                trial_params.pop("bagging_freq", None)
                trial_params.update(
                    {
                        "learning_rate": trial.suggest_float(
                            "learning_rate", lr_lo, lr_hi, log=True
                        ),
                        "num_leaves": trial.suggest_int("num_leaves", int(nl_lo), int(nl_hi)),
                        "min_child_samples": trial.suggest_int(
                            "min_child_samples", int(mcs_lo), int(mcs_hi)
                        ),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", cs_lo, cs_hi),
                        "subsample": trial.suggest_float("subsample", ss_lo, ss_hi),
                        "subsample_freq": trial.suggest_categorical("subsample_freq", sf_choices),
                        "reg_alpha": trial.suggest_float("reg_alpha", ra_lo, ra_hi, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", rl_lo, rl_hi, log=True),
                        "metric": trial_params.get("metric", "rmse"),
                        "random_state": seed,
                        "data_random_seed": seed,
                        "feature_fraction_seed": seed,
                        "bagging_seed": seed,
                        "deterministic": True,
                        "force_col_wise": True,
                        "verbose": -1,
                    }
                )
                tr_sub, tr_sf = _resolve_lgb_bagging_params(trial_params)
                trial_params["subsample"] = tr_sub
                trial_params["subsample_freq"] = tr_sf
                if trial_params.get("objective") != "tweedie":
                    trial_params.pop("tweedie_variance_power", None)

                d_tr = lgb.Dataset(
                    _x_tr,
                    label=_y_tr,
                    params=trial_params,
                    feature_name=in_fnames,
                    categorical_feature=in_cats,
                    free_raw_data=False,
                ).construct()
                d_iv = lgb.Dataset(
                    _x_va,
                    label=_y_va,
                    reference=d_tr,
                    params=trial_params,
                    feature_name=in_fnames,
                    categorical_feature=in_cats,
                    free_raw_data=False,
                ).construct()
                bst = lgb.train(
                    params=trial_params,
                    train_set=d_tr,
                    num_boost_round=search_n_est,
                    valid_sets=[d_iv],
                    valid_names=["inner_val"],
                    callbacks=[lgb.early_stopping(search_es, verbose=False)],
                )
                best_it = int(bst.best_iteration) if bst.best_iteration > 0 else search_n_est
                pred_2d = np.clip(bst.predict(_x_va, num_iteration=best_it), 0.0, None).reshape(
                    n_in_va, n_series
                ).T
                if enforce_release_zero_mask:
                    pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, in_va_idx])
                ev = evaluator.evaluate_fold(
                    train_sales_2d=store.sales_mat[:, in_tr_idx],
                    train_prices_2d=store.price_mat[:, in_tr_idx],
                    val_true_2d=store.sales_mat[:, in_va_idx],
                    val_pred_2d=pred_2d,
                    weight_window_days=min(weight_window_days, len(in_tr_idx)),
                )
                score = float(ev["wrmsse"])
                trial.set_user_attr("time_sec", float(time.perf_counter() - t_trial))
                del d_tr, d_iv, bst
                return score

            def _persist_sampler_state_cb(
                _study: optuna.Study, _trial: optuna.trial.FrozenTrial
            ) -> None:
                done_now_list = [t for t in _study.trials if t.state in done_states]
                hist_sha = compute_optuna_trial_history_sha256(_study.trials)
                st_payload = serialize_tpe_sampler_state(
                    sampler,
                    last_trial_number=int(_trial.number),
                    completed_trial_count=len(done_now_list),
                    trial_history_sha256=hist_sha,
                )
                if st_payload is not None:
                    _study.set_user_attr("tpe_sampler_state", st_payload)

            try:
                study.set_user_attr("metric_version", WRMSSE_METRIC_VERSION)
                study.set_user_attr("structural_zero_version", expected_sz_version)
                study.set_user_attr("cv_protocol_version", TEMPORAL_CV_PROTOCOL_VERSION)
                study.set_user_attr("context_fingerprint_version", CONTEXT_FINGERPRINT_VERSION)
                study.set_user_attr("context_fingerprint", fold_ctx_fp)

                if len(study.trials) == 0:
                    study.enqueue_trial(
                        {
                            "learning_rate": float(
                                np.clip(base_lgb_params.get("learning_rate", 0.05), lr_lo, lr_hi)
                            ),
                            "num_leaves": int(
                                np.clip(base_lgb_params.get("num_leaves", 63), nl_lo, nl_hi)
                            ),
                            "min_child_samples": int(
                                np.clip(
                                    base_lgb_params.get("min_child_samples", 50), mcs_lo, mcs_hi
                                )
                            ),
                            "colsample_bytree": float(
                                np.clip(base_lgb_params.get("colsample_bytree", 0.8), cs_lo, cs_hi)
                            ),
                            "subsample": float(
                                np.clip(base_lgb_params.get("subsample", 0.8), ss_lo, ss_hi)
                            ),
                            "subsample_freq": int(sf_choices[0]),
                            "reg_alpha": float(np.clip(1e-3, ra_lo, ra_hi)),
                            "reg_lambda": float(np.clip(1e-3, rl_lo, rl_hi)),
                        }
                    )

                done_trials = sum(1 for t in study.trials if t.state in done_states)
                remaining_trials = max(0, n_trials - done_trials)
                if remaining_trials > 0:
                    study.optimize(
                        _objective,
                        n_trials=remaining_trials,
                        show_progress_bar=False,
                        callbacks=[_persist_sampler_state_cb],
                    )

                fold_search_sec = 0.0
                trial_logs: list[dict[str, Any]] = []
                for t in study.trials:
                    if t.state not in done_states:
                        continue
                    t_sec = float(t.user_attrs.get("time_sec", 0.0))
                    fold_search_sec += t_sec
                    status_str = (
                        "complete" if t.state == optuna.trial.TrialState.COMPLETE else "pruned"
                    )
                    trial_logs.append(
                        {
                            "trial": int(t.number),
                            "status": status_str,
                            "wrmsse": float(t.value) if t.value is not None else None,
                            "params": dict(t.params),
                            "time_sec": t_sec,
                        }
                    )
                total_search_time_sec += fold_search_sec

                complete_trials = [
                    t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
                ]
                if complete_trials:
                    best_trial_params_f = dict(study.best_params)
                    best_trial_num_f = int(study.best_trial.number)
                    best_search_val_f = float(study.best_value)
                else:
                    best_trial_params_f = {}
                    best_trial_num_f = -1
                    best_search_val_f = float("nan")
            except (KeyboardInterrupt, SystemExit, InterruptedError):
                raise
            except (sqlite3.DatabaseError, _SQLAlchemyError, OSError) as exc:
                sidecars = [p for p in _optuna_db_sidecar_paths(db_path) if p.exists()]
                raise RuntimeError(
                    _format_optuna_db_error(
                        fold_id=fold_id,
                        study_name=study_name,
                        category="Optuna SQLite failure during study optimization",
                        db_path=db_path,
                        sidecars=sidecars,
                        root_cause=f"{type(exc).__name__}: {exc}",
                    )
                ) from exc
            finally:
                _dispose_optuna_study_storage(study, storage=storage)
            fold_best_params.append(best_trial_params_f)
            study_summary_f = {
                "fold": fold_id,
                "best_trial_number": best_trial_num_f,
                "best_inner_val_wrmsse": best_search_val_f,
                "best_params": best_trial_params_f,
                "search_time_sec": fold_search_sec,
                "trials": trial_logs,
            }
            fold_studies_summary.append(study_summary_f)

            # Bước 2: Tìm `best_iter` với `final_n_est` CHỈ trên `(inner_train, inner_val)`.
            tuned_params_f = dict(base_lgb_params)
            tuned_params_f.pop("bagging_fraction", None)
            tuned_params_f.pop("bagging_freq", None)
            tuned_params_f.update(best_trial_params_f)
            tn_sub, tn_sf = _resolve_lgb_bagging_params(tuned_params_f)
            tuned_params_f["subsample"] = tn_sub
            tuned_params_f["subsample_freq"] = tn_sf
            tuned_params_f.setdefault("metric", "rmse")
            tuned_params_f.setdefault("random_state", seed)
            tuned_params_f.setdefault("data_random_seed", seed)
            tuned_params_f.setdefault("feature_fraction_seed", seed)
            tuned_params_f.setdefault("bagging_seed", seed)
            tuned_params_f.setdefault("deterministic", True)
            tuned_params_f.setdefault("force_col_wise", True)
            tuned_params_f.setdefault("n_jobs", -1)
            tuned_params_f["verbose"] = -1
            if tuned_params_f.get("objective") != "tweedie":
                tuned_params_f.pop("tweedie_variance_power", None)

            d_es_tr = lgb.Dataset(
                X_in_tr,
                label=y_in_tr,
                params=tuned_params_f,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=True,
            ).construct()
            d_es_iv = lgb.Dataset(
                X_in_va,
                label=y_in_va,
                reference=d_es_tr,
                params=tuned_params_f,
                feature_name=in_fnames,
                categorical_feature=in_cats,
                free_raw_data=False,
            ).construct()
            es_bst = lgb.train(
                params=tuned_params_f,
                train_set=d_es_tr,
                num_boost_round=final_n_est,
                valid_sets=[d_es_iv],
                valid_names=["inner_val"],
                callbacks=[lgb.early_stopping(final_es, verbose=False)],
            )
            best_iter_f = int(es_bst.best_iteration) if es_bst.best_iteration > 0 else final_n_est
            fold_best_iters.append(best_iter_f)
            del d_es_tr, d_es_iv, es_bst, X_in_tr, y_in_tr, X_in_va, y_in_va, in_mats
            gc.collect()
            ram_tracker.sample()

            # Bước 3: Refit trên outer train của fold `f` với `(tuned_params_f, best_iter_f)`
            # và dự báo `va_idx` đúng một lần (KHÔNG chạm `y_va`).
            mats = store.build_fold_matrices(tr_idx, va_idx, spec)
            X_tr = mats["X_tr"]
            y_tr = mats["y_tr"]
            X_va = mats["X_va"]
            fnames = mats["feature_names"]
            cats = mats["categorical_indices"]
            fold_train_rows.append(int(mats["n_train_rows"]))
            mats["y_va"] = None
            ram_tracker.sample()

            dtrain = lgb.Dataset(
                X_tr,
                label=y_tr,
                params=tuned_params_f,
                feature_name=fnames,
                categorical_feature=cats,
                free_raw_data=True,
            ).construct()
            del X_tr, y_tr
            mats["X_tr"] = None
            mats["y_tr"] = None
            gc.collect()
            ram_tracker.sample()

            booster = lgb.train(
                params=tuned_params_f,
                train_set=dtrain,
                num_boost_round=best_iter_f,
            )
            raw_pred = booster.predict(X_va, num_iteration=best_iter_f)
            pred_2d = np.clip(raw_pred, 0.0, None).reshape(n_va, n_series).T
            if enforce_release_zero_mask:
                pred_2d = apply_causal_release_zero_mask(pred_2d, store.price_mat[:, va_idx])
            oof_preds[f_pos] = pred_2d.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=store.sales_mat[:, tr_idx],
                train_prices_2d=store.price_mat[:, tr_idx],
                val_true_2d=store.sales_mat[:, va_idx],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[fold_id] = ev["level_wrmsse"]

            mf_str = ""
            if save_models:
                mf = paths.models_dir / f"{slug}_lgbm_fold_{fold_id}.txt"
                _atomic_save_model_file(
                    mf,
                    lambda tmp_p, _b=booster, _bi=best_iter_f: _b.save_model(
                        str(tmp_p), num_iteration=_bi
                    ),
                )
                mf_str = str(mf)
                model_files.append(mf_str)

            fold_dt = float(time.perf_counter() - t_fold)
            obs_ram = ram_tracker.observed_peak_mb
            if fold_partial_sql_resumed:
                ck_payload_extra: dict[str, Any] = {
                    "partial_sql_resumed": True,
                    "fold_dt": None,
                    "observed_fold_dt": fold_dt,
                    "runtime_status": "partial_resumed",
                    "peak_ram_mb": None,
                    "observed_peak_ram_mb": (float(obs_ram) if obs_ram is not None else None),
                    "ram_status": "partial_resumed",
                }
            else:
                fold_times.append(fold_dt)
                ck_payload_extra = {
                    "partial_sql_resumed": False,
                    "fold_dt": fold_dt,
                    "runtime_status": "measured",
                    "peak_ram_mb": (float(obs_ram) if obs_ram is not None else None),
                    "ram_status": ("measured" if obs_ram is not None else "unavailable"),
                }
            _save_fold_checkpoint(
                ckpt_dir,
                fold_id,
                {
                    "wrmsse": float(ev["wrmsse"]),
                    "level_wrmsse": {int(k): float(v) for k, v in ev["level_wrmsse"].items()},
                    "best_iter": best_iter_f,
                    "n_train_rows": int(fold_train_rows[-1]),
                    "model_file": mf_str,
                    "best_params": best_trial_params_f,
                    "study_summary": study_summary_f,
                    "search_time_sec": fold_search_sec,
                    **ck_payload_extra,
                },
                pred_2d,
                filter_structural_zeros=bool(spec.filter_structural_zeros),
                enforce_release_zero_mask=enforce_release_zero_mask,
                context_fingerprint=fold_ctx_fp,
                val_label_sha256=fold_val_lbl_fps[f_pos],
                exp_id=exp_id,
            )
            _dispose_optuna_study_storage(study, storage=storage)
            if db_path.exists():
                try:
                    db_path.unlink()
                except OSError:
                    pass
            if not db_path.exists():
                for sc in _optuna_db_sidecar_paths(db_path):
                    try:
                        sc.unlink(missing_ok=True)
                    except OSError:
                        pass
            del dtrain, X_va, booster, mats
            gc.collect()
            ram_tracker.sample()

        # PT02-L2-08: Chọn fold triển khai theo ngày cuối train thực gần nhất, phá hòa theo fold_id.
        deployment_selection_policy = "latest_train_end_day_then_max_fold_id"
        if fold_best_params and fold_splits:
            def _split_train_end_day(sp: dict[str, Any]) -> int:
                if "train_days" in sp and len(sp["train_days"]) > 0:
                    return int(np.max(sp["train_days"]))
                return int(np.max(sp["train_idx"]))

            best_deploy_pos = max(
                range(len(fold_splits)),
                key=lambda pos: (
                    _split_train_end_day(fold_splits[pos]),
                    int(fold_splits[pos]["fold"]),
                ),
            )
            deployment_best_params = dict(fold_best_params[best_deploy_pos])
            deployment_source_fold = int(fold_splits[best_deploy_pos]["fold"])
            deployment_source_train_end_day = _split_train_end_day(fold_splits[best_deploy_pos])
        else:
            deployment_best_params = {}
            deployment_source_fold = -1
            deployment_source_train_end_day = -1

        study_path = paths.models_dir / f"{slug}_optuna_study.json"
        _atomic_write_json(
            study_path,
            {
                "exp_id": exp_id,
                "tuning_protocol": "nested_per_fold_inner_val",
                "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
                "sampler": f"TPESampler(seed={seed}+fold_id)",
                "search_n_estimators": search_n_est,
                "n_trials": n_trials,
                "search_time_sec": total_search_time_sec,
                "fold_best_params": fold_best_params,
                "fold_studies": fold_studies_summary,
                "best_params": deployment_best_params,
                "deployment_source_fold": deployment_source_fold,
                "deployment_source_train_end_day": deployment_source_train_end_day,
                "deployment_selection_policy": deployment_selection_policy,
            },
        )
    finally:
        ram_tracker.stop()

    p2_exec_sec = max(0.0, (time.perf_counter() - t_start) - ckpt_load_wall_sec)
    is_partial_runtime = bool(
        resumed_optuna_any or (resumed_any and missing_resume_runtime)
    )
    if is_partial_runtime:
        train_time_sec: float | None = None
        runtime_status = "partial_resumed"
        observed_step_runtime_sec: float | None = float(
            sum(loaded_prior_fold_obs_times) + p2_exec_sec
        )
        fold_times_out: list[float] | None = None
    elif resumed_any:
        train_time_sec = float(sum(fold_times))
        runtime_status = "measured"
        observed_step_runtime_sec = train_time_sec
        fold_times_out = fold_times
    else:
        train_time_sec = p2_exec_sec
        runtime_status = "measured"
        observed_step_runtime_sec = train_time_sec
        fold_times_out = fold_times
    peak_ram_mb: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    obs_ram_final = ram_tracker.observed_peak_mb
    observed_step_peak_ram_mb: float | None = (
        float(obs_ram_final)
        if (obs_ram_final is not None and math.isfinite(obs_ram_final) and obs_ram_final > 0.0)
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    spec_fnames = store.feature_names_for_spec(spec)
    notes = (
        f"Nested per-fold Optuna TPESampler(trials={n_trials}, inner_val ES, "
        f"search_sec={total_search_time_sec:.1f}, best_iters={fold_best_iters}, "
        f"n_feats={len(spec_fnames)}, delta_vs_ref={delta:+.4f}, "
        f"folds={[round(v, 4) for v in fold_wrmsse]})"
    )
    optuna_extra_meta: dict[str, Any] = {
        "feature_spec": asdict(spec),
        "feature_names": spec_fnames,
        "tuning_protocol": "nested_per_fold_inner_val",
        "early_stopping_source": "inner_val",
        "n_estimators_budget": int(final_n_est),
        "early_stopping_rounds": int(final_es),
        "fold_best_iterations": fold_best_iters,
        "fold_best_params": fold_best_params,
        "fold_times_sec": fold_times_out,
        "fold_train_rows": fold_train_rows,
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "model_files": model_files,
        "optuna_study_path": str(study_path),
        "optuna_search_time_sec": total_search_time_sec,
        "optuna_best_params": deployment_best_params,
        "runtime_status": runtime_status,
        "observed_step_runtime_sec": observed_step_runtime_sec,
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if observed_step_peak_ram_mb is not None:
        optuna_extra_meta["observed_step_peak_ram_mb"] = observed_step_peak_ram_mb

    res = _save_experiment_artifacts(
        exp_id=exp_id,
        model_name="lightgbm_tuned",
        hypothesis=hypothesis,
        oof_preds=oof_preds,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=optuna_extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=store.price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=enforce_release_zero_mask,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )
    _cleanup_checkpoint_dir(ckpt_dir)
    return res

def _precompute_fold_wrmsse_context(
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: list[dict[str, Any]],
    weight_window_days: int,
) -> list[dict[str, Any]]:
    """Tính sẵn mẫu số RMSSE, trọng số `L2` và `agg_true` từng fold để tối ưu blend siêu nhanh."""
    contexts: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        tr_sales = np.asarray(sales_mat[:, tr_idx], dtype=np.float64)
        tr_prices = np.asarray(price_mat[:, tr_idx], dtype=np.float64)
        va_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)

        weights = evaluator.compute_weights(tr_sales, tr_prices, window_days=weight_window_days)
        denom = evaluator.compute_rmsse_denominators(tr_sales)
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        agg_true = np.asarray(evaluator.agg_matrix @ va_true, dtype=np.float64)

        contexts.append(
            {
                "fold": int(sp["fold"]),
                "weights": weights,
                "denom": denom,
                "safe_denom": safe_denom,
                "agg_true": agg_true,
            }
        )
    return contexts


def _eval_agg_pred_wrmsse(agg_pred: np.ndarray, ctx: dict[str, Any]) -> float:
    """Đánh giá nhanh WRMSSE từ ma trận dự báo đã cộng gộp 12 cấp `(n_agg_series, horizon)`."""
    numer = np.mean((ctx["agg_true"] - agg_pred) ** 2, axis=1)
    rmsse = np.where(
        (ctx["denom"] == 0.0) & (numer == 0.0),
        0.0,
        np.sqrt(numer / ctx["safe_denom"]),
    )
    return float(np.sum(rmsse * ctx["weights"]))


def optimize_wrmsse_blend_weights(
    agg_candidates_per_fold: list[list[np.ndarray]],
    fold_contexts: list[dict[str, Any]],
    train_fold_positions: Sequence[int],
    seed: int = DEFAULT_SEED,
    n_random_starts: int = 40,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Tối ưu trọng số simplex (`w >= 0, sum(w) == 1`) giảm thiểu WRMSSE trên tập fold chọn.

    Khai thác tính tuyến tính tổng hợp phân cấp: `S @ (sum_k w_k * P_k) == sum_k w_k * (S @ P_k)`.
    """
    n_models = len(agg_candidates_per_fold[0])
    if n_models == 1:
        w = np.array([1.0], dtype=np.float64)
        score = float(
            np.mean(
                [
                    _eval_agg_pred_wrmsse(agg_candidates_per_fold[fp][0], fold_contexts[fp])
                    for fp in train_fold_positions
                ]
            )
        )
        return w, score

    def _loss_from_weights(w: np.ndarray) -> float:
        total = 0.0
        for fp in train_fold_positions:
            blend_agg = np.zeros_like(agg_candidates_per_fold[fp][0])
            for k in range(n_models):
                if w[k] != 0.0:
                    blend_agg += w[k] * agg_candidates_per_fold[fp][k]
            total += _eval_agg_pred_wrmsse(blend_agg, fold_contexts[fp])
        return total / float(len(train_fold_positions))

    # Khởi tạo có hệ thống: từng mô hình đơn, trung bình đều và điểm Dirichlet cố định seed.
    rng = np.random.default_rng(seed)
    init_points: list[np.ndarray] = [np.full(n_models, 1.0 / n_models, dtype=np.float64)]
    for k in range(n_models):
        ek = np.zeros(n_models, dtype=np.float64)
        ek[k] = 1.0
        init_points.append(ek)
    for _ in range(int(n_random_starts)):
        init_points.append(rng.dirichlet(np.ones(n_models, dtype=np.float64)))

    best_w = init_points[0]
    best_val = float("inf")
    for w0 in init_points:
        val = _loss_from_weights(w0)
        if val < best_val:
            best_val = val
            best_w = w0.copy()

    # Tinh chỉnh trên miền simplex bằng SLSQP từ điểm khởi đầu tốt nhất và trung bình đều.
    bounds = [(0.0, 1.0)] * n_models
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    for start_w in (best_w, np.full(n_models, 1.0 / n_models, dtype=np.float64)):
        res = minimize(
            _loss_from_weights,
            start_w,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": int(max_iter), "ftol": 1e-9},
        )
        cand_w = np.clip(res.x, 0.0, 1.0)
        s = float(np.sum(cand_w))
        if s > 0.0:
            cand_w /= s
            cand_val = _loss_from_weights(cand_w)
            if cand_val < best_val:
                best_val = cand_val
                best_w = cand_w

    return best_w, float(best_val)


def _format_cold_start_note_tag(
    cs_diag: Mapping[str, Any] | None,
    *,
    prefix: str = "; ",
    suffix: str = "",
) -> str:
    """Định dạng chuỗi chẩn đoán cold-start an toàn với giá trị `None` (không lỗi `:.4f`)."""
    if not isinstance(cs_diag, Mapping):
        return ""
    if (
        "max_cold_recent_ratio" not in cs_diag
        or "max_unseen_in_train_ratio" not in cs_diag
        or "cold_start_ok" not in cs_diag
    ):
        return ""
    max_rec = cs_diag.get("max_cold_recent_ratio")
    max_uns = cs_diag.get("max_unseen_in_train_ratio")
    max_rec_s = f"{float(max_rec):.4f}" if max_rec is not None else "N/A"
    max_uns_s = f"{float(max_uns):.4f}" if max_uns is not None else "N/A"
    cs_status_raw = cs_diag.get("cold_start_status")
    max_allowed = float(cs_diag.get("max_allowed_ratio", 1.25))
    if cs_status_raw in {
        CheckStatus.INVALID.value,
        CheckStatus.NO_SAMPLES.value,
        CheckStatus.NOT_MEASURED.value,
    }:
        status_label = str(cs_status_raw)
    elif cs_diag.get("cold_start_ok"):
        status_label = f"PASS<={max_allowed:.2f}x"
    else:
        status_label = f"FAIL>{max_allowed:.2f}x"
    return f"{prefix}cold_start_max_ratio={max_rec_s}/{max_uns_s} ({status_label}){suffix}"


def _invalid_baseline_cold_start_diag(
    cs_recent_weeks: int, cs_max_ratio: float
) -> dict[str, Any]:
    """Tạo từ điển chẩn đoán cold-start `INVALID` thống nhất khi `baseline_oof` không hợp lệ."""
    return {
        "cold_start_status": CheckStatus.INVALID.value,
        "cold_start_ok": False,
        "max_cold_recent_ratio": None,
        "max_unseen_in_train_ratio": None,
        "max_allowed_ratio": float(cs_max_ratio),
        "recent_weeks": int(cs_recent_weeks),
        "reason": "invalid_baseline_oof",
    }


def _resolve_cold_start_config(
    thresholds: Mapping[str, Any] | None,
) -> tuple[int, float, bool]:
    """Trích cấu hình `(recent_weeks, max_ratio, config_valid)` cho cold-start từ `thresholds`."""
    t_map = thresholds or {}
    rw_raw = t_map.get("cold_start_recent_weeks", 8)
    if rw_raw is None:
        rw_val = 8
        rw_ok = True
    elif isinstance(rw_raw, (bool, np.bool_)):
        rw_val = 8
        rw_ok = False
    else:
        try:
            rw_f = float(rw_raw)
            rw_val = int(rw_raw)
            rw_ok = math.isfinite(rw_f) and rw_f == float(rw_val) and rw_val >= 0
        except (TypeError, ValueError):
            rw_val = 8
            rw_ok = False

    mr_raw = t_map.get("cold_start_max_ratio", 1.25)
    if mr_raw is None:
        mr_val = 1.25
        mr_ok = True
    else:
        mr_parsed = _parse_valid_pos_float(mr_raw)
        if mr_parsed is None:
            mr_val = 1.25
            mr_ok = False
        else:
            mr_val = mr_parsed
            mr_ok = True

    return rw_val, mr_val, (rw_ok and mr_ok)


def _compute_cold_start_diagnostics_sha256(diag: Mapping[str, Any]) -> str:
    """Tính SHA-256 chuẩn tắc cho `cold_start_diagnostics` (loại trừ chính `diagnostics_sha256`)."""
    payload = {k: v for k, v in diag.items() if k != "diagnostics_sha256"}
    return hash_canonical_json(payload)


def _compute_cold_start_eval_context_sha256(
    *,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    fold_splits: Sequence[Mapping[str, Any]],
    sku_order_sha256: str | None = None,
    hierarchy_sha256: str | None = None,
    e00_eval_context_sha256: str | None = None,
    seasonality: int | None = None,
    recent_weeks: int = 8,
    max_ratio: float = 1.25,
) -> str:
    """Tính SHA-256 ngữ cảnh đánh giá cold-start gắn chặt dữ liệu/lịch/ngưỡng."""
    wk_arr = np.asarray(day_wm_yr_wk, dtype=np.int64)
    fold_items: list[dict[str, Any]] = []
    for sp in fold_splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        fold_items.append(
            {
                "fold": int(sp["fold"]),
                "train_idx_sha256": hash_ndarray_sha256(tr_idx),
                "val_idx_sha256": hash_ndarray_sha256(va_idx),
                "train_price_sha256": _hash_2d_cols_sha256(price_mat, tr_idx),
                "val_sales_sha256": _hash_2d_cols_sha256(sales_mat, va_idx),
            }
        )
    return hash_canonical_json(
        {
            "cold_start_protocol_version": COLD_START_PROTOCOL_VERSION,
            "recent_weeks": int(recent_weeks),
            "max_ratio": float(max_ratio),
            "seasonality": (int(seasonality) if seasonality is not None else None),
            "sku_order_sha256": sku_order_sha256,
            "hierarchy_sha256": hierarchy_sha256,
            "e00_eval_context_sha256": e00_eval_context_sha256,
            "day_wm_yr_wk_sha256": hash_ndarray_sha256(wk_arr),
            "folds": fold_items,
        }
    )


def _attach_cold_start_provenance(
    cs_raw: Mapping[str, Any],
    *,
    exp_id: str,
    e00_art: Mapping[str, Any] | None = None,
    candidate_oof_sha256: str | None = None,
    eval_context_sha256: str | None = None,
    cold_start_eval_ctx_sha256: str | None = None,
    sales_mat: np.ndarray | None = None,
    price_mat: np.ndarray | None = None,
    day_wm_yr_wk: np.ndarray | None = None,
    fold_splits: Sequence[Mapping[str, Any]] | None = None,
    sku_order_sha256: str | None = None,
    hierarchy_sha256: str | None = None,
    recent_weeks: int = 8,
    max_ratio: float = 1.25,
) -> dict[str, Any]:
    """Gắn provenance đầy đủ và `diagnostics_sha256` vào kết quả `evaluate_cold_start_bound`."""
    out = dict(cs_raw)
    e00_meta = e00_art.get("meta") if isinstance(e00_art, Mapping) else None
    eff_sku_sha = sku_order_sha256 or (
        e00_meta.get("sku_order_sha256") if isinstance(e00_meta, Mapping) else None
    )
    eff_hier_sha = hierarchy_sha256 or (
        e00_meta.get("hierarchy_sha256") if isinstance(e00_meta, Mapping) else None
    )
    eff_seasonality = e00_art.get("seasonality") if isinstance(e00_art, Mapping) else None
    eff_e00_eval_sha = e00_art.get("eval_context_sha256") if isinstance(e00_art, Mapping) else None
    eff_cs_ctx = cold_start_eval_ctx_sha256
    if (
        eff_cs_ctx is None
        and sales_mat is not None
        and price_mat is not None
        and day_wm_yr_wk is not None
        and fold_splits is not None
    ):
        eff_cs_ctx = _compute_cold_start_eval_context_sha256(
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_wm_yr_wk=day_wm_yr_wk,
            fold_splits=fold_splits,
            sku_order_sha256=eff_sku_sha,
            hierarchy_sha256=eff_hier_sha,
            e00_eval_context_sha256=eff_e00_eval_sha,
            seasonality=eff_seasonality,
            recent_weeks=recent_weeks,
            max_ratio=max_ratio,
        )
    out["cold_start_protocol_version"] = COLD_START_PROTOCOL_VERSION
    out["e00_exp_id"] = "E00" if isinstance(e00_art, Mapping) else None
    out["e00_oof_sha256"] = (
        e00_art.get("oof_sha256") if isinstance(e00_art, Mapping) else None
    )
    out["e00_meta_sha256"] = (
        e00_art.get("meta_sha256") if isinstance(e00_art, Mapping) else None
    )
    out["e00_fit_context_sha256"] = (
        e00_art.get("fit_context_sha256") if isinstance(e00_art, Mapping) else None
    )
    out["seasonality"] = eff_seasonality
    out["candidate_exp_id"] = str(exp_id)
    out["candidate_oof_sha256"] = candidate_oof_sha256
    out["eval_context_sha256"] = eval_context_sha256
    out["cold_start_eval_context_sha256"] = eff_cs_ctx
    out["diagnostics_sha256"] = _compute_cold_start_diagnostics_sha256(out)
    return out


def evaluate_cold_start_bound(
    oof_preds: np.ndarray,
    baseline_oof: np.ndarray,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_wm_yr_wk: np.ndarray,
    fold_splits: list[dict[str, Any]],
    recent_weeks: int = 8,
    max_ratio: float = 1.25,
) -> dict[str, Any]:
    """Kiểm định Cold-Start (Satisficing #4: RMSE SKU mới <= `max_ratio` × Seasonal Naive).

    Ánh xạ `wm_yr_wk` sang chỉ số tuần liên tục (tránh lỗi bước nhảy năm `11552 -> 11601`).
    """
    wk_arr = np.asarray(day_wm_yr_wk, dtype=np.int64)
    uniq_wks = np.unique(wk_arr)
    day_wk_ord = np.searchsorted(uniq_wks, wk_arr).astype(np.int64)

    recent_ratios: dict[int, float | None] = {}
    unseen_ratios: dict[int, float | None] = {}
    recent_n_series: dict[int, int] = {}
    unseen_n_series: dict[int, int] = {}
    fold_statuses: dict[int, str] = {}

    invalid_found = False
    recent_invalid = False
    unseen_invalid = False
    zero_ref_found = False
    total_recent_samples = 0
    total_unseen_samples = 0
    finite_recent_vals: list[float] = []
    finite_unseen_vals: list[float] = []

    def _eval_subset(
        y_true: np.ndarray,
        p_mod: np.ndarray,
        p_ref: np.ndarray,
        sub_mask: np.ndarray,
    ) -> tuple[float | None, int, str]:
        n_sub = int(sub_mask.sum())
        if y_true.shape != p_mod.shape or y_true.shape != p_ref.shape:
            return None, n_sub, CheckStatus.INVALID.value
        if n_sub == 0:
            return None, 0, CheckStatus.NO_SAMPLES.value
        err_m = y_true[sub_mask] - p_mod[sub_mask]
        err_r = y_true[sub_mask] - p_ref[sub_mask]
        if not (np.isfinite(err_m).all() and np.isfinite(err_r).all()):
            return None, n_sub, CheckStatus.INVALID.value
        rmse_m = float(np.sqrt(np.mean(err_m**2)))
        rmse_r = float(np.sqrt(np.mean(err_r**2)))
        if not (math.isfinite(rmse_m) and math.isfinite(rmse_r)):
            return None, n_sub, CheckStatus.INVALID.value
        if rmse_r == 0.0:
            if rmse_m == 0.0:
                st_zero = (
                    CheckStatus.PASS.value
                    if 0.0 <= float(max_ratio)
                    else CheckStatus.FAIL.value
                )
                return 0.0, n_sub, st_zero
            return None, n_sub, "ZERO_REF"
        ratio_val = float(rmse_m / rmse_r)
        if not math.isfinite(ratio_val):
            return None, n_sub, CheckStatus.INVALID.value
        st = (
            CheckStatus.PASS.value
            if ratio_val <= float(max_ratio)
            else CheckStatus.FAIL.value
        )
        return ratio_val, n_sub, st

    for f_pos, sp in enumerate(fold_splits):
        fold_id = int(sp["fold"])
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        _, first_wk = compute_train_release_mask(price_mat, wk_arr, tr_idx)
        tr_max_ord = int(np.max(day_wk_ord[tr_idx]))
        unseen_mask = first_wk < 0
        first_wk_ord = np.where(
            unseen_mask,
            -1,
            np.searchsorted(uniq_wks, np.maximum(first_wk, int(uniq_wks[0]))),
        )
        cold_mask = unseen_mask | ((tr_max_ord - first_wk_ord) <= int(recent_weeks))

        y_true = np.asarray(sales_mat[:, va_idx], dtype=np.float64)
        p_mod = np.asarray(oof_preds[f_pos], dtype=np.float64)
        p_ref = np.asarray(baseline_oof[f_pos], dtype=np.float64)

        rec_ratio, n_rec, rec_st = _eval_subset(y_true, p_mod, p_ref, cold_mask)
        uns_ratio, n_uns, uns_st = _eval_subset(y_true, p_mod, p_ref, unseen_mask)

        recent_ratios[fold_id] = rec_ratio
        unseen_ratios[fold_id] = uns_ratio
        recent_n_series[fold_id] = n_rec
        unseen_n_series[fold_id] = n_uns
        total_recent_samples += n_rec
        total_unseen_samples += n_uns

        if rec_ratio is not None:
            finite_recent_vals.append(rec_ratio)
        elif rec_st in {CheckStatus.INVALID.value, "ZERO_REF"}:
            recent_invalid = True

        if uns_ratio is not None:
            finite_unseen_vals.append(uns_ratio)
        elif uns_st in {CheckStatus.INVALID.value, "ZERO_REF"}:
            unseen_invalid = True

        if "ZERO_REF" in (rec_st, uns_st):
            zero_ref_found = True
            invalid_found = True
            fold_statuses[fold_id] = "ZERO_REF"
        elif CheckStatus.INVALID.value in (rec_st, uns_st):
            invalid_found = True
            fold_statuses[fold_id] = CheckStatus.INVALID.value
        elif CheckStatus.FAIL.value in (rec_st, uns_st):
            fold_statuses[fold_id] = CheckStatus.FAIL.value
        elif CheckStatus.PASS.value in (rec_st, uns_st):
            fold_statuses[fold_id] = CheckStatus.PASS.value
        else:
            fold_statuses[fold_id] = CheckStatus.NO_SAMPLES.value

    max_recent: float | None = (
        None if (recent_invalid or not finite_recent_vals) else float(max(finite_recent_vals))
    )
    max_unseen: float | None = (
        None if (unseen_invalid or not finite_unseen_vals) else float(max(finite_unseen_vals))
    )
    if max_recent is not None and not math.isfinite(max_recent):
        max_recent = None
        invalid_found = True
    if max_unseen is not None and not math.isfinite(max_unseen):
        max_unseen = None
        invalid_found = True

    if invalid_found:
        cold_start_status = CheckStatus.INVALID.value
        passed = False
    elif total_recent_samples == 0 and total_unseen_samples == 0:
        cold_start_status = CheckStatus.NO_SAMPLES.value
        passed = False
        max_recent = None
        max_unseen = None
    else:
        passed = (max_recent is None or max_recent <= float(max_ratio)) and (
            max_unseen is None or max_unseen <= float(max_ratio)
        )
        cold_start_status = (
            CheckStatus.PASS.value if passed else CheckStatus.FAIL.value
        )

    return {
        "recent_weeks_threshold": int(recent_weeks),
        "max_allowed_ratio": float(max_ratio),
        "cold_recent_ratio_per_fold": recent_ratios,
        "unseen_in_train_ratio_per_fold": unseen_ratios,
        "cold_recent_n_series_per_fold": recent_n_series,
        "unseen_in_train_n_series_per_fold": unseen_n_series,
        "fold_statuses": fold_statuses,
        "total_recent_samples": int(total_recent_samples),
        "total_unseen_samples": int(total_unseen_samples),
        "max_cold_recent_ratio": max_recent,
        "max_unseen_in_train_ratio": max_unseen,
        "cold_start_status": cold_start_status,
        "zero_ref_found": bool(zero_ref_found),
        "cold_start_ok": bool(passed),
    }


def run_e10_oof_blend_and_reconciliation(
    candidate_oofs: dict[str, np.ndarray],
    sales_val_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    best_single_wrmsse: float,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    candidate_oof_fingerprints: dict[str, str] | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
    verified_e00: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy `E10`: OOF Blending theo thời gian nghiêm ngặt (`end_val[j] <= end_train[f]`).

    Đánh giá hoàn toàn trung thực trên OOF không rò rỉ ngược thời gian:
    - Với mỗi fold `f`, trọng số blend `w_f`, hệ số hiệu chỉnh theo ngành hàng `scales_f` VÀ
      quyết định áp dụng hiệu chỉnh chỉ dùng `eligible_folds(f) = {j | end_val[j] <= end_train[f]}`.
    - Khi `eligible_folds(f)` rỗng (fold đầu tiên hoặc chỉ có 1 fold), dùng tham số chốt trước
      (trọng số đều `1/M`, không áp hiệu chỉnh `scales=1.0`), tuyệt đối không chạm nhãn fold `f`.
    - Áp mặt nạ nhân quả `sell_price is NaN / <= 0 -> pred = 0.0` (`L2`) trước khi tổng hợp.
    """
    best_single_wrmsse = _validate_reference_wrmsse(best_single_wrmsse, "E10", reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    if not candidate_oofs:
        raise ValueError("candidate_oofs must contain at least one candidate OOF array")

    for cand_name, cand_arr in candidate_oofs.items():
        cand_audit = audit_oof_release_zero_compliance(cand_arr, price_mat, fold_splits)
        if not cand_audit["compliant"]:
            raise ValueError(
                f"[E10] Candidate OOF '{cand_name}' failed causal structural-zero compliance "
                f"(n_unreleased_nonzero={cand_audit['n_unreleased_nonzero']}); "
                "refusing to mix unfiltered/legacy OOF into ensemble."
            )

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    ens_cfg = cfg.get("stage4", {}).get("ensemble", {})
    n_random_starts = int(ens_cfg.get("n_random_starts", 40))
    max_opt_iter = int(ens_cfg.get("max_opt_iter", 200))
    check_rec = bool(ens_cfg.get("check_reconciliation", True))
    cal_lo, cal_hi = (
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[0]),
        float(ens_cfg.get("calibration_bounds", [0.90, 1.10])[1]),
    )

    ram_tracker = PeakRamTracker(include_os_peak=False)
    t_start = time.perf_counter()

    cand_names = list(candidate_oofs.keys())
    n_models = len(cand_names)
    n_folds = len(fold_splits)
    n_series = int(sales_mat.shape[0])
    horizon = len(fold_splits[0]["val_days"])

    try:
        fold_contexts = _precompute_fold_wrmsse_context(
            evaluator, sales_mat, price_mat, fold_splits, weight_window_days
        )

        # Chuẩn hóa từng ứng viên (không âm + mặt nạ SKU chưa mở bán theo `sell_price` nhân quả)
        # và cộng gộp sẵn lên 12 cấp cho mỗi fold để tối ưu nhanh và chính xác.
        masked_cands_per_fold: list[list[np.ndarray]] = []
        agg_cands_per_fold: list[list[np.ndarray]] = []
        for f_pos, sp in enumerate(fold_splits):
            va_prices = price_mat[:, sp["val_idx"]]
            fold_masked: list[np.ndarray] = []
            fold_aggs: list[np.ndarray] = []
            for name in cand_names:
                pred_2d = apply_causal_release_zero_mask(candidate_oofs[name][f_pos], va_prices)
                fold_masked.append(pred_2d)
                fold_aggs.append(np.asarray(evaluator.agg_matrix @ pred_2d, dtype=np.float64))
            masked_cands_per_fold.append(fold_masked)
            agg_cands_per_fold.append(fold_aggs)
        ram_tracker.sample()

        # 1. OOF Blending theo thời gian nghiêm ngặt (chỉ dùng `eligible_folds(f)` trong quá khứ).
        oof_blend_bu = np.empty((n_folds, n_series, horizon), dtype=np.float32)
        lofo_weights: list[list[float]] = []
        eligible_past_folds_per_fold: list[list[int]] = []
        bu_fold_wrmsse: list[float] = []
        bu_level_wrmsse: dict[int, dict[int, float]] = {}

        for f_pos, sp in enumerate(fold_splits):
            eligible_folds = _eligible_past_fold_positions(fold_splits, f_pos)
            eligible_past_folds_per_fold.append(list(eligible_folds))
            if not eligible_folds:
                w_fold = np.full(n_models, 1.0 / float(n_models), dtype=np.float64)
            else:
                w_fold, _ = optimize_wrmsse_blend_weights(
                    agg_cands_per_fold,
                    fold_contexts,
                    train_fold_positions=eligible_folds,
                    seed=derive_stable_fold_seed(seed, "E10", int(sp["fold"]), "blend"),
                    n_random_starts=n_random_starts,
                    max_iter=max_opt_iter,
                )
            lofo_weights.append([float(v) for v in w_fold])

            pred_2d = np.zeros((n_series, horizon), dtype=np.float64)
            for k in range(n_models):
                if w_fold[k] != 0.0:
                    pred_2d += w_fold[k] * masked_cands_per_fold[f_pos][k]
            pred_2d = apply_causal_release_zero_mask(pred_2d, price_mat[:, sp["val_idx"]])
            oof_blend_bu[f_pos] = pred_2d.astype(np.float32)

            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=pred_2d,
                weight_window_days=weight_window_days,
            )
            bu_fold_wrmsse.append(float(ev["wrmsse"]))
            bu_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

        bu_mean = float(np.mean(bu_fold_wrmsse))
        bu_std = float(np.std(bu_fold_wrmsse))

        # 2. Trọng số đồng thuận trên toàn bộ 5 OOF folds (lưu phục vụ suy luận GĐ 5).
        canonical_all_pos = canonical_all_fold_positions(fold_splits)
        consensus_w, in_sample_blend_wrmsse = optimize_wrmsse_blend_weights(
            agg_cands_per_fold,
            fold_contexts,
            train_fold_positions=canonical_all_pos,
            seed=derive_stable_fold_seed(seed, "E10", -1, "consensus"),
            n_random_starts=n_random_starts,
            max_iter=max_opt_iter,
        )

        # 3. Kiểm chứng Reconciliation theo thời gian nghiêm ngặt theo từng fold:
        # cả hệ số ngành hàng `scales_f` VÀ quyết định có áp dụng hiệu chỉnh cho fold `f` đều
        # chỉ dựa trên `eligible_folds(f)` (không dùng trung bình toàn cục gồm fold tương lai).
        rec_used = False
        rec_mean = bu_mean
        rec_fold_wrmsse = list(bu_fold_wrmsse)
        rec_level_wrmsse = dict(bu_level_wrmsse)
        oof_final = oof_blend_bu.copy()
        final_fold_wrmsse = list(bu_fold_wrmsse)
        final_level_wrmsse = dict(bu_level_wrmsse)
        cat_labels = sorted(sales_val_df["cat_id"].astype(str).unique().tolist())
        cat_masks = [(sales_val_df["cat_id"].astype(str).to_numpy() == c) for c in cat_labels]
        consensus_cat_scales = {c: 1.0 for c in cat_labels}
        lofo_cat_scales_per_fold: list[dict[str, float]] = [
            {c: 1.0 for c in cat_labels} for _ in range(n_folds)
        ]
        reconciliation_applied_per_fold: list[bool] = [False] * n_folds

        if check_rec and len(cat_labels) >= 1:
            # Tính tuyến tính: S @ (mask_c * sum_k w_k P_k) == sum_k w_k * (S @ (mask_c * P_k)).
            cand_cat_agg: list[list[list[np.ndarray]]] = []
            for f_pos in range(n_folds):
                fold_cands: list[list[np.ndarray]] = []
                for k in range(n_models):
                    p_k = masked_cands_per_fold[f_pos][k]
                    c_parts = [
                        np.asarray(
                            evaluator.agg_matrix @ np.where(cmask[:, None], p_k, 0.0),
                            dtype=np.float64,
                        )
                        for cmask in cat_masks
                    ]
                    fold_cands.append(c_parts)
                cand_cat_agg.append(fold_cands)

            def _fit_cat_scales_for_weights(
                weights_vec: Sequence[float] | np.ndarray,
                train_fps: Sequence[int],
            ) -> tuple[np.ndarray, float, float]:
                blended_parts: dict[int, list[np.ndarray]] = {}
                for fp in train_fps:
                    parts_fp: list[np.ndarray] = []
                    for c_i in range(len(cat_labels)):
                        acc = np.zeros_like(cand_cat_agg[fp][0][c_i])
                        for k in range(n_models):
                            wk = float(weights_vec[k])
                            if wk != 0.0:
                                acc += wk * cand_cat_agg[fp][k][c_i]
                        parts_fp.append(acc)
                    blended_parts[fp] = parts_fp

                def _obj(scales: np.ndarray) -> float:
                    tot = 0.0
                    for fp in train_fps:
                        agg_s = np.zeros_like(blended_parts[fp][0])
                        for c_i in range(len(cat_labels)):
                            agg_s += scales[c_i] * blended_parts[fp][c_i]
                        tot += _eval_agg_pred_wrmsse(agg_s, fold_contexts[fp])
                    return tot / float(len(train_fps))

                ones = np.ones(len(cat_labels), dtype=np.float64)
                bu_past_score = float(_obj(ones))
                res = minimize(
                    _obj,
                    ones,
                    method="L-BFGS-B",
                    bounds=[(cal_lo, cal_hi)] * len(cat_labels),
                )
                best_scales = np.clip(res.x, cal_lo, cal_hi)
                rec_past_score = float(_obj(best_scales))
                return best_scales, bu_past_score, rec_past_score

            oof_rec = oof_blend_bu.copy()
            rec_fold_wrmsse = []
            rec_level_wrmsse = {}
            final_fold_wrmsse = []
            final_level_wrmsse = {}
            lofo_cat_scales_per_fold = []
            reconciliation_applied_per_fold = []
            for f_pos, sp in enumerate(fold_splits):
                eligible_folds = eligible_past_folds_per_fold[f_pos]
                if not eligible_folds:
                    scales_f = np.ones(len(cat_labels), dtype=np.float64)
                    apply_rec_f = False
                else:
                    scales_f, bu_past_sc, rec_past_sc = _fit_cat_scales_for_weights(
                        lofo_weights[f_pos], eligible_folds
                    )
                    apply_rec_f = bool(rec_past_sc < bu_past_sc - 1e-12)
                lofo_cat_scales_per_fold.append(
                    {c: float(scales_f[i]) for i, c in enumerate(cat_labels)}
                )
                reconciliation_applied_per_fold.append(apply_rec_f)

                pred_rec = oof_blend_bu[f_pos].astype(np.float64).copy()
                for c_i, cmask in enumerate(cat_masks):
                    pred_rec[cmask, :] *= scales_f[c_i]
                pred_rec = apply_causal_release_zero_mask(pred_rec, price_mat[:, sp["val_idx"]])
                oof_rec[f_pos] = pred_rec.astype(np.float32)

                ev_rec = evaluator.evaluate_fold(
                    train_sales_2d=sales_mat[:, sp["train_idx"]],
                    train_prices_2d=price_mat[:, sp["train_idx"]],
                    val_true_2d=sales_mat[:, sp["val_idx"]],
                    val_pred_2d=pred_rec,
                    weight_window_days=weight_window_days,
                )
                rec_fold_wrmsse.append(float(ev_rec["wrmsse"]))
                rec_level_wrmsse[int(sp["fold"])] = ev_rec["level_wrmsse"]

                if apply_rec_f:
                    oof_final[f_pos] = oof_rec[f_pos]
                    final_fold_wrmsse.append(float(ev_rec["wrmsse"]))
                    final_level_wrmsse[int(sp["fold"])] = ev_rec["level_wrmsse"]
                else:
                    oof_final[f_pos] = oof_blend_bu[f_pos]
                    final_fold_wrmsse.append(float(bu_fold_wrmsse[f_pos]))
                    final_level_wrmsse[int(sp["fold"])] = bu_level_wrmsse[int(sp["fold"])]

            rec_mean = float(np.mean(rec_fold_wrmsse))
            rec_used = any(reconciliation_applied_per_fold)
            # Fit hệ số đồng thuận khớp trực tiếp với `consensus_w` (CHỈ phục vụ triển khai sau CV).
            full_scales, _, _ = _fit_cat_scales_for_weights(consensus_w, canonical_all_pos)
            consensus_cat_scales = {c: float(full_scales[i]) for i, c in enumerate(cat_labels)}

        # 4. Kiểm định Cold-Start Bound (Satisficing #4) khi có `day_wm_yr_wk` và E00 hợp lệ.
        cold_start_diag: dict[str, Any] | None = None
        if day_wm_yr_wk is not None:
            cs_recent_weeks, cs_max_ratio, _ = _resolve_cold_start_config(thresholds)
            ref_oof: np.ndarray | None = None
            e00_art_for_prov: Mapping[str, Any] | None = verified_e00
            if baseline_oof is not None:
                ok_b, _ = validate_oof_array(
                    baseline_oof,
                    expected_shape=oof_final.shape,
                    require_non_negative=True,
                )
                if ok_b:
                    ref_oof = baseline_oof
                else:
                    cold_start_diag = _invalid_baseline_cold_start_diag(
                        cs_recent_weeks, cs_max_ratio
                    )
            else:
                e00_art = (
                    verified_e00
                    if verified_e00 is not None
                    else _resolve_verified_e00_artifact(
                        paths.models_dir,
                        evaluator=evaluator,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        fold_splits=fold_splits,
                        cfg=cfg,
                        weight_window_days=weight_window_days,
                    )
                )
                e00_art_for_prov = e00_art
                if (
                    e00_art.get("status") == "ok"
                    and e00_art.get("oof_arr") is not None
                    and e00_art["oof_arr"].shape == oof_final.shape
                ):
                    ref_oof = e00_art["oof_arr"]
            if ref_oof is not None and ref_oof.shape == oof_final.shape:
                cs_raw = evaluate_cold_start_bound(
                    oof_preds=oof_final,
                    baseline_oof=ref_oof,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                cold_start_diag = _attach_cold_start_provenance(
                    cs_raw,
                    exp_id="E10",
                    e00_art=e00_art_for_prov,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    sku_order_sha256=evaluator.sku_order_sha256,
                    hierarchy_sha256=evaluator.hierarchy_sha256,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
    finally:
        ram_tracker.stop()

    train_time_sec = float(time.perf_counter() - t_start)
    peak_ram_mb: float | None = (
        float(ram_tracker.peak_mb)
        if (
            ram_tracker.ram_status == "measured"
            and ram_tracker.peak_mb is not None
            and ram_tracker.peak_mb > 0.0
        )
        else None
    )
    final_mean = float(np.mean(final_fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if final_mean < best_single_wrmsse else "discard"
    delta = final_mean - best_single_wrmsse

    weights_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(cand_names, consensus_w))
    rec_tag = (
        f"Cat-Scale Reconciliation KEPT (strict LOFO {bu_mean:.4f}->{rec_mean:.4f})"
        if rec_used
        else f"Pure Bottom-Up KEPT (strict Cat-Scale Rec LOFO {rec_mean:.4f} vs BU {bu_mean:.4f})"
    )
    cs_tag = _format_cold_start_note_tag(cold_start_diag, prefix="; ", suffix="")
    notes = (
        f"Strict Temporal OOF Blend (n_candidates={n_models}; {weights_str}); {rec_tag}{cs_tag}; "
        f"in_sample_wrmsse={in_sample_blend_wrmsse:.4f}; delta_vs_best_single={delta:+.4f}; "
        f"folds={[round(v, 4) for v in final_fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "n_candidates": int(n_models),
        "candidate_names": cand_names,
        "consensus_weights": {n: float(w) for n, w in zip(cand_names, consensus_w)},
        "lofo_weights_per_fold": lofo_weights,
        "eligible_past_folds_per_fold": eligible_past_folds_per_fold,
        "in_sample_blend_wrmsse": float(in_sample_blend_wrmsse),
        "bottom_up_lofo_wrmsse_mean": bu_mean,
        "bottom_up_lofo_wrmsse_std": bu_std,
        "bottom_up_fold_wrmsse": bu_fold_wrmsse,
        "reconciliation_applied": rec_used,
        "reconciliation_applied_per_fold": reconciliation_applied_per_fold,
        "reconciliation_lofo_wrmsse_mean": float(rec_mean),
        "reconciliation_fold_wrmsse": rec_fold_wrmsse,
        "lofo_cat_scales_per_fold": lofo_cat_scales_per_fold,
        "consensus_cat_scales": consensus_cat_scales,
        "causal_unreleased_zero_mask": True,
        "best_single_wrmsse": float(best_single_wrmsse),
        "reference_wrmsse": float(best_single_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "runtime_status": "measured",
        "ram_status": ram_tracker.ram_status,
        "ram_unit": ram_tracker.ram_unit,
        "ram_measurement_scope": ram_tracker.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if candidate_oof_fingerprints is not None:
        extra_meta["input_oof_fingerprints"] = {
            str(k): str(v) for k, v in candidate_oof_fingerprints.items()
        }
    e10_eval_dep_sha = _compute_eval_dependent_sha256("E10", extra_meta)
    if e10_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e10_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E10",
        model_name="oof_ensemble",
        hypothesis=(
            "OOF Blending da ho mo hinh (LGBM + CatBoost + XGBoost) bang Nested LOFO "
            "toi uu truc tiep WRMSSE 12 cap + kiem dinh Reconciliation"
        ),
        oof_preds=oof_final,
        fold_wrmsse=final_fold_wrmsse,
        fold_level_wrmsse=final_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        context_fingerprints=context_fingerprints,
    )


def _build_l9_metadata(sales_val_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Xác định các nhóm `L9` (`store_id × dept_id`, 70 nhóm trên M5) theo thứ tự tất định."""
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

    first_idx_by_combo: dict[str, int] = {}
    combo_arr = combo.to_numpy()
    cat_arr = keys["cat_id"].to_numpy()
    state_arr = keys["state_id"].to_numpy()
    for row_idx, key_val in enumerate(combo_arr):
        if key_val not in first_idx_by_combo:
            first_idx_by_combo[key_val] = row_idx

    rows = []
    for gid, k in enumerate(uniq):
        st_id, dp_id = k.split("|", 1)
        f_idx = first_idx_by_combo[k]
        ct_id = str(cat_arr[f_idx])
        state_id = str(state_arr[f_idx])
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


def _compute_full_calendar_arrays(
    calendar_df: pd.DataFrame,
    day_cols: Sequence[str],
    event_dist_cap: float = 30.0,
) -> dict[str, np.ndarray]:
    """Tính vector lịch đầy đủ `d_1..d_1969` (public calendar, không dùng sales)."""
    d_nums = calendar_df["d"].astype(str).str.slice(2).astype(np.int32).to_numpy()
    cal_full = calendar_df.iloc[np.argsort(d_nums, kind="mergesort")].reset_index(drop=True)
    full_days = cal_full["d"].astype(str).to_numpy()
    n_full = len(full_days)
    cap = float(event_dist_cap)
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
    n_groups: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tổng hợp `sales_l9`, `active_skus_l9`, `mean_price_l9` cho các nhóm `L9`."""
    n_g = int(n_groups) if n_groups is not None else int(np.max(group_codes)) + 1
    _, n_days = sales_mat.shape
    sales_l9 = np.zeros((n_g, n_days), dtype=np.float64)
    active_l9 = np.zeros((n_g, n_days), dtype=np.float64)
    price_sum = np.zeros((n_g, n_days), dtype=np.float64)
    valid = np.isfinite(price_mat) & (price_mat > 0.0)
    safe_p = np.where(valid, price_mat, 0.0)
    for g in range(n_g):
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
    *,
    window_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng khối `(X_cat, X_num, y, w)` nhân quả tuyệt đối tại gốc `origin`."""
    n_g = len(l9_meta)
    n_o = len(origins)
    n_h = len(horizons)
    n_rows = n_o * n_h * n_g
    win_start = max(0, int(window_start))

    # Ma trận đặc trưng chỉ đọc `sales_l9[:, win_start:o+1]` cho từng `origin` `o`.
    o_grid = np.repeat(origins, n_h)
    h_grid = np.tile(horizons, n_o)
    t_grid = o_grid + h_grid

    if win_start > 0:
        sales_eff = sales_l9.copy()
        sales_eff[:, :win_start] = 0.0
    else:
        sales_eff = sales_l9

    cs = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_eff, axis=1)], axis=1)
    cs_sq = np.concatenate([np.zeros((n_g, 1)), np.cumsum(sales_eff**2, axis=1)], axis=1)

    def _win_mean(o_idx: np.ndarray, w: int) -> np.ndarray:
        end = o_idx + 1
        start = np.maximum(win_start, end - w)
        return (cs[:, end] - cs[:, start]) / np.maximum(end - start, 1)

    rm7 = _win_mean(origins, 7)
    rm14 = _win_mean(origins, 14)
    rm28 = _win_mean(origins, 28)
    rm56 = _win_mean(origins, 56)
    end_o = origins + 1
    st28 = np.maximum(win_start, end_o - 28)
    m2 = (cs_sq[:, end_o] - cs_sq[:, st28]) / np.maximum(end_o - st28, 1)
    rstd28 = np.sqrt(np.maximum(m2 - rm28**2, 0.0))
    tr7_56 = np.clip((rm7 + 0.1) / (rm56 + 0.1), 0.0, 5.0)
    tr14_56 = np.clip((rm14 + 0.1) / (rm56 + 0.1), 0.0, 5.0)

    oh_o = np.repeat(np.arange(n_o), n_h * n_g)
    g_rep = np.tile(np.arange(n_g), n_o * n_h)
    o_rep = np.repeat(o_grid, n_g)
    h_rep = np.repeat(h_grid, n_g)
    t_rep = np.repeat(t_grid, n_g)

    # Trung bình 4 lần cùng thứ trong tuần gần nhất trong `[win_start, origin]`.
    step_k = (h_rep + 6) // 7
    d0 = t_rep - 7 * step_k
    same_sum = np.zeros(n_rows, dtype=np.float64)
    same_cnt = np.zeros(n_rows, dtype=np.float64)
    for k in range(4):
        dk = d0 - 7 * k
        ok = (dk >= win_start) & (dk <= o_rep)
        safe_dk = np.where(ok, dk, 0)
        same_sum += np.where(ok, sales_eff[g_rep, safe_dk], 0.0)
        same_cnt += ok.astype(np.float64)
    same_wday_4w = same_sum / np.maximum(same_cnt, 1.0)
    rm28_flat = rm28.T[oh_o, g_rep]
    same_wday_ratio = np.clip((same_wday_4w + 0.1) / (rm28_flat + 0.1), 0.2, 4.0)

    # YoY lag 364 từ ngày mục tiêu t (nghiêm ngặt trong `[win_start, origin]`).
    yoy_day = t_rep - 364
    yoy_ok = (yoy_day >= win_start) & (yoy_day <= o_rep)
    yoy_val = np.where(yoy_ok, sales_eff[g_rep, np.where(yoy_ok, yoy_day, 0)], rm28_flat)

    # Tỷ số giá tại t so với origin o (giá niêm yết công khai, không dùng sales).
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
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    fold_splits: list[dict[str, Any]],
    stride: int = 3,
    min_origin: int = 365,
    event_dist_cap: float = 30.0,
    weight_window_days: int = M5_FORECAST_HORIZON,
) -> dict[str, Any]:
    """Xây bộ dữ liệu gốc `origin -> h` sạch rò rỉ dùng chung cho `E12` và `E13`.

    Hỗ trợ đầy đủ expanding window, rolling window (`t_start > 0`), `embargo >= 0`, và
    cửa sổ trọng số doanh thu `W = weight_window_days` độc lập với chân trời `H = horizon`.
    Từ chối sớm bằng `ValueError` khi lịch sử huấn luyện quá ngắn không thể tách rời hoàn toàn
    `inner_train`, `inner_val` và `outer_val`.
    """
    w_days = validate_positive_int_config(weight_window_days, "weight_window_days")
    stride_i = validate_positive_int_config(stride, "stride")
    min_origin_i = validate_nonneg_int_config(min_origin, "min_origin")
    if not fold_splits:
        raise ValueError("fold_splits must be non-empty")

    l9_meta, group_codes = _build_l9_metadata(sales_val_df)
    n_g = len(l9_meta)
    sales_l9, active_l9, mean_price_l9 = _aggregate_l9_matrices(
        sales_mat, price_mat, group_codes, n_groups=n_g
    )
    sku_ids = (
        sales_val_df["id"].astype(str).tolist()
        if "id" in sales_val_df.columns
        else [f"sku_{i}" for i in range(len(sales_val_df))]
    )
    cal = _compute_full_calendar_arrays(calendar_df, day_cols, event_dist_cap=event_dist_cap)
    horizon = len(fold_splits[0]["val_idx"])
    if horizon < 1:
        raise ValueError(f"Validation horizon must be >= 1, got {horizon}")
    folds_data: list[dict[str, Any]] = []

    for split in fold_splits:
        fold_id = int(split["fold"])
        tr_idx_arr = np.asarray(split["train_idx"], dtype=np.int64)
        va_idx_arr = np.asarray(split["val_idx"], dtype=np.int64)
        if len(tr_idx_arr) == 0 or len(va_idx_arr) == 0:
            raise ValueError(f"[Fold {fold_id}] train_idx and val_idx must be non-empty.")
        if len(va_idx_arr) != horizon:
            raise ValueError(
                f"[Fold {fold_id}] Inconsistent val horizon {len(va_idx_arr)} != {horizon}."
            )
        if (len(tr_idx_arr) > 1 and not np.all(np.diff(tr_idx_arr) == 1)) or (
            len(va_idx_arr) > 1 and not np.all(np.diff(va_idx_arr) == 1)
        ):
            raise ValueError(
                f"[Fold {fold_id}] L9 origin dataset requires contiguous 1-day train_idx and "
                "val_idx slices."
            )

        t_start = int(tr_idx_arr[0])
        t_end = int(tr_idx_arr[-1])
        v_start = int(va_idx_arr[0])
        embargo = v_start - t_end - 1
        if embargo < 0:
            raise ValueError(
                f"[Fold {fold_id}] Overlapping train/val split: train_end={t_end}, "
                f"val_start={v_start}."
            )

        eff_h = horizon + embargo
        horizons = np.arange(1, horizon + 1, dtype=np.int32) + int(embargo)
        val_origin = np.array([t_end], dtype=np.int32)

        in_val_origin_day = t_end - eff_h
        in_tr_max_origin = t_end - 2 * eff_h
        min_required_train_days = 2 * eff_h + 1
        if in_tr_max_origin < t_start or len(tr_idx_arr) < min_required_train_days:
            raise ValueError(
                f"[Fold {fold_id}] Insufficient L9 training history: train_len={len(tr_idx_arr)} "
                f"(train_idx=[{t_start}..{t_end}]), horizon={horizon}, embargo={embargo}. "
                f"Requires at least 2*(horizon+embargo)+1 = {min_required_train_days} contiguous "
                "training days so inner_train, inner_val, and outer_val targets are disjoint."
            )

        in_val_origin = np.array([in_val_origin_day], dtype=np.int32)
        rel_min_origin = t_start + min_origin_i
        eff_min_origin = (
            rel_min_origin
            if in_tr_max_origin >= rel_min_origin
            else max(t_start, min(t_start + horizon, in_tr_max_origin))
        )
        in_tr_origins = np.arange(eff_min_origin, in_tr_max_origin + 1, stride_i, dtype=np.int32)
        full_tr_origins = np.arange(
            eff_min_origin, in_val_origin_day + 1, stride_i, dtype=np.int32
        )
        if len(in_tr_origins) == 0 or len(full_tr_origins) == 0:
            raise ValueError(
                f"[Fold {fold_id}] Empty L9 origin grid (eff_min_origin={eff_min_origin}, "
                f"in_tr_max_origin={in_tr_max_origin}, in_val_origin={in_val_origin_day}, "
                f"stride={stride_i})."
            )

        ev1_uniq = sorted(set(cal["event_name_1"][tr_idx_arr].tolist()) | {"NONE"})
        ev1_ord = ["NONE"] + [v for v in ev1_uniq if v != "NONE"]
        ev1_map = {v: i for i, v in enumerate(ev1_ord)}
        et1_uniq = sorted(set(cal["event_type_1"][tr_idx_arr].tolist()) | {"NONE"})
        et1_ord = ["NONE"] + [v for v in et1_uniq if v != "NONE"]
        et1_map = {v: i for i, v in enumerate(et1_ord)}

        # PT02-L1-05: Cửa sổ trọng số doanh thu W = `weight_window_days` độc lập với H.
        full_w_days = tr_idx_arr[-min(w_days, len(tr_idx_arr)) :]
        inner_tr_len = in_val_origin_day - t_start + 1
        inner_tr_days = tr_idx_arr[:inner_tr_len]
        inner_w_days = inner_tr_days[-min(w_days, len(inner_tr_days)) :]

        inner_group_weights, inner_group_weights_norm = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            inner_w_days,
            fold_id=fold_id,
            window_label="inner_train_weights",
            sku_ids=sku_ids,
            day_labels=day_cols,
        )
        group_weights, group_weights_norm = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            full_w_days,
            fold_id=fold_id,
            window_label="full_train_weights",
            sku_ids=sku_ids,
            day_labels=day_cols,
        )

        scales_g = compute_rmsse_denominators_2d(sales_l9[:, tr_idx_arr])

        tr_cat, tr_num, tr_y, tr_w = _compute_l9_origin_block(
            in_tr_origins,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            inner_group_weights_norm,
            window_start=t_start,
        )
        iv_cat, iv_num, iv_y, iv_w = _compute_l9_origin_block(
            in_val_origin,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            inner_group_weights_norm,
            window_start=t_start,
        )
        ft_cat, ft_num, ft_y, ft_w = _compute_l9_origin_block(
            full_tr_origins,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            group_weights_norm,
            window_start=t_start,
        )
        va_cat, va_num, va_y, va_w = _compute_l9_origin_block(
            val_origin,
            horizons,
            sales_l9,
            active_l9,
            mean_price_l9,
            l9_meta,
            cal,
            ev1_map,
            et1_map,
            group_weights_norm,
            window_start=t_start,
        )
        folds_data.append(
            {
                "fold": fold_id,
                "train": (tr_cat, tr_num, tr_y, tr_w),
                "inner_val": (iv_cat, iv_num, iv_y, iv_w),
                "full_train": (ft_cat, ft_num, ft_y, ft_w),
                "val": (va_cat, va_num, va_y, va_w),
                "ev1_vocab_size": len(ev1_ord),
                "et1_vocab_size": len(et1_ord),
                "ev1_map": dict(ev1_map),
                "et1_map": dict(et1_map),
                "inner_group_weights": inner_group_weights,
                "group_weights": group_weights,
                "inner_weight_days": inner_w_days,
                "full_weight_days": full_w_days,
                "weight_window_days": w_days,
                "embargo_days": embargo,
                "train_start_idx": t_start,
                "group_scales": scales_g,
            }
        )

    return {
        "l9_meta": l9_meta,
        "group_codes": group_codes,
        "sales_l9": sales_l9,
        "folds": folds_data,
        "val_indices": [sp["val_idx"] for sp in fold_splits],
        "horizon": horizon,
        "weight_window_days": w_days,
        "cat_cols": list(L9_CATEGORICAL_COLS),
        "num_cols": list(L9_CONTINUOUS_COLS),
        "feature_cols": list(L9_FEATURE_COLS),
    }


def _validate_group_codes(group_codes: Any, n_series: int, n_groups: int) -> np.ndarray:
    """Kiểm tra chặt `group_codes` trước khi NumPy tự ép kiểu.

    Từ chối boolean (kể cả danh sách trộn bool và int như `[0, True]`), số phức (kể cả phần ảo
    bằng 0 như `0+0j`), NaN/Inf, số thập phân không nguyên, số âm, ngoài phạm vi và sai shape.
    Cho phép float có giá trị nguyên (vd. `0.0, 1.0`) sau khi đã xác nhận không phải bool/complex.
    Lưu ý giới hạn: nếu caller đã ép `[0, True]` thành `np.ndarray(dtype=int64)` trước khi truyền
    vào hàm thì thông tin kiểu gốc đã bị NumPy làm mất và không thể khôi phục.
    """
    if isinstance(group_codes, (str, bytes)):
        raise ValueError("group_codes must be a 1D sequence of integer codes")

    if isinstance(group_codes, np.ndarray):
        raw = group_codes
        if np.issubdtype(raw.dtype, np.bool_):
            raise ValueError("group_codes must be integer codes, not booleans")
        if np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError("group_codes must not contain complex numbers")
        if raw.dtype.kind in ("U", "S"):
            raise ValueError("group_codes must be numeric integer codes, not strings or bytes")
        if raw.dtype == object:
            for val in raw.flat:
                if isinstance(val, (bool, np.bool_)):
                    raise ValueError("group_codes must be integer codes, not booleans")
                if isinstance(val, (complex, np.complexfloating)):
                    raise ValueError("group_codes must not contain complex numbers")
                if isinstance(val, (str, bytes)):
                    raise ValueError(
                        "group_codes must be numeric integer codes, not strings or bytes"
                    )
    else:
        if hasattr(group_codes, "dtype"):
            try:
                src_dtype = np.dtype(group_codes.dtype)
            except TypeError:
                src_dtype = None
            if src_dtype is not None:
                if np.issubdtype(src_dtype, np.bool_):
                    raise ValueError("group_codes must be integer codes, not booleans")
                if np.issubdtype(src_dtype, np.complexfloating):
                    raise ValueError("group_codes must not contain complex numbers")
                if src_dtype.kind in ("U", "S"):
                    raise ValueError(
                        "group_codes must be numeric integer codes, not strings or bytes"
                    )
        try:
            items = list(group_codes)
        except TypeError as exc:
            raise ValueError(
                f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
            ) from exc
        for val in items:
            if isinstance(val, (bool, np.bool_)):
                raise ValueError("group_codes must be integer codes, not booleans")
            if isinstance(val, (complex, np.complexfloating)):
                raise ValueError("group_codes must not contain complex numbers")
            if isinstance(val, (str, bytes)):
                raise ValueError(
                    "group_codes must be numeric integer codes, not strings or bytes"
                )
        raw = np.asarray(items)

    if raw.ndim != 1 or raw.shape[0] != n_series:
        raise ValueError(
            f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
        )
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("group_codes must be integer codes, not booleans")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError("group_codes must not contain complex numbers")
    if raw.dtype.kind in ("U", "S"):
        raise ValueError("group_codes must be numeric integer codes, not strings or bytes")
    if np.issubdtype(raw.dtype, np.integer):
        gc = raw.astype(np.int64, copy=False)
    else:
        try:
            raw_f = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("group_codes must contain integer values") from exc
        if not np.isfinite(raw_f).all():
            raise ValueError("group_codes must contain only finite integer values")
        if not np.all(np.floor(raw_f) == raw_f):
            raise ValueError("group_codes must not contain fractional values")
        gc = raw_f.astype(np.int64)
    if n_groups < 1 or np.any((gc < 0) | (gc >= n_groups)):
        raise ValueError(
            f"group_codes must be 1D of length {n_series} with values in [0, {n_groups - 1}]"
        )
    return gc


def reconcile_l9_to_l12(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    lam: float,
    price_val_masks: Sequence[np.ndarray] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
) -> np.ndarray:
    """Phân bổ tỷ lệ có giảm chấn `L9 -> L12`, lọc SKU chưa mở bán trước khi tổng hợp nền."""
    base_arr = np.asarray(base_oof, dtype=np.float64)
    l9_arr = np.asarray(l9_pred, dtype=np.float64)
    if base_arr.ndim != 3 or l9_arr.ndim != 3:
        raise ValueError(
            f"base_oof and l9_pred must be 3D arrays; got {base_arr.shape} and {l9_arr.shape}"
        )
    if base_arr.shape[0] != l9_arr.shape[0] or base_arr.shape[2] != l9_arr.shape[2]:
        raise ValueError(
            f"base_oof {base_arr.shape} and l9_pred {l9_arr.shape} must match on folds and horizon"
        )
    if not np.isfinite(base_arr).all():
        raise ValueError("base_oof must contain only finite values")
    if not np.isfinite(l9_arr).all():
        raise ValueError("l9_pred must contain only finite values")

    lam_val = float(lam)
    if not np.isfinite(lam_val) or not (0.0 <= lam_val <= 1.0):
        raise ValueError(f"lam must be finite and in [0, 1], got {lam}")
    lo, hi = float(clip_bounds[0]), float(clip_bounds[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo < 0.0 or lo > hi:
        raise ValueError(f"clip_bounds must satisfy 0 <= lo <= hi, got {clip_bounds}")

    n_folds, n_series, horizon = base_arr.shape
    n_g = l9_arr.shape[1]
    gc = _validate_group_codes(group_codes, n_series=n_series, n_groups=n_g)
    if price_val_masks is not None and len(price_val_masks) != n_folds:
        raise ValueError(
            f"price_val_masks length ({len(price_val_masks)}) != n_folds ({n_folds})"
        )

    out = np.empty_like(base_arr, dtype=np.float64)
    for f in range(n_folds):
        base_f = np.maximum(base_arr[f], 0.0)
        if price_val_masks is not None:
            mask_f = np.asarray(price_val_masks[f], dtype=np.float64)
            if mask_f.shape != base_f.shape:
                raise ValueError(
                    f"Fold {f} price mask shape {mask_f.shape} != base shape {base_f.shape}"
                )
            base_f = apply_causal_release_zero_mask(base_f, mask_f)
        b_l9 = np.zeros((n_g, horizon), dtype=np.float64)
        for g in range(n_g):
            b_l9[g] = base_f[gc == g].sum(axis=0)
        target_l9 = (1.0 - lam_val) * b_l9 + lam_val * np.maximum(l9_arr[f], 0.0)
        raw_ratios = np.divide(
            target_l9,
            b_l9,
            out=np.ones_like(b_l9, dtype=np.float64),
            where=b_l9 > 0.0,
        )
        ratios = np.where(b_l9 > 0.0, np.clip(raw_ratios, lo, hi), 1.0)
        rec = base_f * ratios[gc]
        if price_val_masks is not None:
            rec = apply_causal_release_zero_mask(rec, price_val_masks[f])
        out[f] = np.maximum(rec, 0.0)
    return out


def score_l9_wrmsse(l9_pred: np.ndarray, sales_l9: np.ndarray, ds: dict[str, Any]) -> np.ndarray:
    """Tính WRMSSE cấp `L9` cho từng fold (`(n_folds,)`)."""
    folds = ds["folds"]
    val_indices = ds.get("val_indices") or ds["ctx_val_idx"]
    scores = np.empty(len(folds), dtype=np.float64)
    for f_pos, fd in enumerate(folds):
        y_true = np.asarray(sales_l9[:, val_indices[f_pos]], dtype=np.float64)
        y_pred = np.asarray(l9_pred[f_pos], dtype=np.float64)
        if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
            raise ValueError("sales_l9 and l9_pred must contain only finite values")
        mse = np.mean((y_true - y_pred) ** 2, axis=1)
        denom = np.asarray(fd["group_scales"], dtype=np.float64)
        safe_denom = np.where(denom == 0.0, 1e-12, denom)
        rmsse = np.where(
            (denom == 0.0) & (mse == 0.0),
            0.0,
            np.sqrt(mse / safe_denom),
        )
        scores[f_pos] = float(np.sum(rmsse * fd["group_weights"]))
    return scores


def nested_lofo_l9_reconcile(
    base_oof: np.ndarray,
    l9_pred: np.ndarray,
    group_codes: np.ndarray,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    lam_grid: Sequence[float] | None = None,
    clip_bounds: tuple[float, float] = (0.75, 1.25),
    weight_window_days: int = M5_FORECAST_HORIZON,
    default_lambda: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    """Chọn hệ số `lambda` nghiêm ngặt theo thời gian: chỉ dùng `end_val[j] <= end_train[f]`."""
    grid = list(lam_grid) if lam_grid is not None else [round(i * 0.05, 2) for i in range(21)]
    if not grid:
        raise ValueError("lam_grid must be non-empty")
    price_masks = [price_mat[:, sp["val_idx"]] for sp in fold_splits]
    n_folds = len(fold_splits)
    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator, sales_mat, price_mat, fold_splits, weight_window_days
    )

    score_mat = np.empty((len(grid), n_folds), dtype=np.float64)
    for k, lam in enumerate(grid):
        rec = reconcile_l9_to_l12(base_oof, l9_pred, group_codes, lam, price_masks, clip_bounds)
        for f_pos in range(n_folds):
            agg_pred = np.asarray(evaluator.agg_matrix @ rec[f_pos], dtype=np.float64)
            score_mat[k, f_pos] = _eval_agg_pred_wrmsse(agg_pred, fold_contexts[f_pos])

    out = np.empty_like(base_oof, dtype=np.float64)
    chosen_lams: list[float] = []
    for f in range(n_folds):
        eligible = _eligible_past_fold_positions(fold_splits, f)
        if not eligible:
            lam_f = float(default_lambda)
        else:
            best_k = int(np.argmin(score_mat[:, eligible].mean(axis=1)))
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


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Biến đổi `sign(x) * log1p(|x|)` ổn định cho đầu vào MLP cấp `L9`."""
    return np.sign(arr) * np.log1p(np.abs(arr))


def fit_l9_fold_scaler(x_num_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation + `StandardScaler` trên `signed_log1p` CHỈ từ tập Train của fold."""
    medians = np.nanmedian(x_num_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(x_num_train), x_num_train, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    mean = trans.mean(axis=0)
    std = trans.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return medians.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def apply_l9_fold_scaler(
    x_num: np.ndarray,
    medians: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Áp dụng median imputation + chuẩn hóa `signed_log1p` đã fit trên Train fold."""
    filled = np.where(np.isfinite(x_num), x_num, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    return ((trans - mean[None, :]) / std[None, :]).astype(np.float32)


def run_e12_l9_reconciliation(
    base_oof: np.ndarray,
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = False,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    base_oof_fingerprint: str | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
    verified_e00: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy `E12`: LightGBM Tweedie neo gốc `origin` cấp `L9` + Reconciliation theo thời gian."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, "E12", reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    base_f64 = np.asarray(base_oof, dtype=np.float64)
    base_audit = audit_oof_release_zero_compliance(base_f64, price_mat, fold_splits)
    if not base_audit["compliant"]:
        raise ValueError(
            "[E12] Base E08 OOF failed causal structural-zero compliance "
            f"(n_unreleased_nonzero={base_audit['n_unreleased_nonzero']}); "
            "refusing to mix unfiltered E08 into L9 benchmark and reconciliation."
        )

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    e11_e13_cfg = cfg.get("stage4", {}).get("e11_e13", {})
    l9_ds_cfg = dict(e11_e13_cfg.get("l9_dataset", {}))
    l9_lgb_cfg = _validate_optional_mapping(
        e11_e13_cfg.get("l9_lgbm"), "stage4.e11_e13.l9_lgbm"
    )
    e12_subsample, e12_subsample_freq = _resolve_lgb_bagging_params(l9_lgb_cfg)
    event_dist_cap = float(cfg.get("stage4", {}).get("features", {}).get("event_dist_cap", 30.0))

    stride = int(l9_ds_cfg.get("stride", 3))
    min_origin = int(l9_ds_cfg.get("min_origin", 365))
    cb_raw = l9_ds_cfg.get("clip_bounds", [0.75, 1.25])
    clip_bounds = (float(cb_raw[0]), float(cb_raw[1]))

    ram = PeakRamTracker(include_os_peak=False)
    t0 = time.perf_counter()

    try:
        ds = build_l9_origin_dataset(
            sales_val_df=sales_val_df,
            calendar_df=calendar_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            fold_splits=fold_splits,
            stride=stride,
            min_origin=min_origin,
            event_dist_cap=event_dist_cap,
            weight_window_days=weight_window_days,
        )
        n_folds = len(ds["folds"])
        n_g = len(ds["l9_meta"])
        horizon = int(ds["horizon"])
        cat_indices = list(range(len(ds["cat_cols"])))

        params: dict[str, Any] = {
            "objective": str(l9_lgb_cfg.get("objective", "tweedie")),
            "tweedie_variance_power": float(l9_lgb_cfg.get("tweedie_variance_power", 1.1)),
            "metric": str(l9_lgb_cfg.get("metric", "rmse")),
            "learning_rate": float(l9_lgb_cfg.get("learning_rate", 0.05)),
            "num_leaves": int(l9_lgb_cfg.get("num_leaves", 31)),
            "min_child_samples": int(l9_lgb_cfg.get("min_child_samples", 40)),
            "subsample": e12_subsample,
            "subsample_freq": e12_subsample_freq,
            "colsample_bytree": float(l9_lgb_cfg.get("colsample_bytree", 0.8)),
            "reg_alpha": float(l9_lgb_cfg.get("reg_alpha", 0.1)),
            "reg_lambda": float(l9_lgb_cfg.get("reg_lambda", 2.0)),
            "deterministic": bool(l9_lgb_cfg.get("deterministic", True)),
            "force_col_wise": bool(l9_lgb_cfg.get("force_col_wise", True)),
            "seed": seed,
            "verbose": -1,
            "n_jobs": int(l9_lgb_cfg.get("n_jobs", -1)),
        }
        n_estimators = int(l9_lgb_cfg.get("n_estimators", 600))
        es_rounds = int(l9_lgb_cfg.get("early_stopping_rounds", 50))
        min_iter = min(20, n_estimators)

        paths.models_dir.mkdir(parents=True, exist_ok=True)
        raw_l9 = np.empty((n_folds, n_g, horizon), dtype=np.float32)
        best_iters: list[int] = []
        fold_times: list[float] = []
        model_files: list[str] = []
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

            dtr = lgb.Dataset(X_tr, label=tr_y, weight=tr_w, categorical_feature=cat_indices)
            div = lgb.Dataset(
                X_iv, label=iv_y, weight=iv_w, categorical_feature=cat_indices, reference=dtr
            )
            m_es = lgb.train(
                params,
                dtr,
                num_boost_round=n_estimators,
                valid_sets=[div],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            raw_bi = int(m_es.best_iteration) if m_es.best_iteration > 0 else n_estimators
            bi = max(min_iter, raw_bi)
            best_iters.append(bi)

            dft = lgb.Dataset(X_ft, label=ft_y, weight=ft_w, categorical_feature=cat_indices)
            model = lgb.train(params, dft, num_boost_round=bi)
            pred = np.clip(model.predict(X_va), 0.0, None).reshape(horizon, n_g).T
            raw_l9[f_pos] = pred.astype(np.float32)

            if save_models:
                mf = paths.models_dir / f"e12_l9_lgbm_fold_{fd['fold']}.txt"

                def _save_e12_model(tmp_p: Path, _m: Any = model, _bi: int = bi) -> None:
                    _m.save_model(str(tmp_p), num_iteration=_bi)
                    tmp_p.write_bytes(tmp_p.read_bytes().replace(b"\r\n", b"\n"))

                _atomic_save_model_file(mf, _save_e12_model)
                model_files.append(str(mf))

            fold_times.append(round(time.perf_counter() - tf, 2))
            ram.sample()

        ok_raw_l9, reason_raw_l9 = validate_oof_array(raw_l9, require_non_negative=True)
        if not ok_raw_l9:
            raise ValueError(f"[E12] Invalid raw L9 OOF predictions before saving: {reason_raw_l9}")

        raw_oof_path = paths.models_dir / "oof_e12_l9_raw.npy"
        _atomic_save_npy(raw_oof_path, raw_l9)

        base_l9 = np.stack(
            [
                np.vstack([base_f64[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
                for f in range(n_folds)
            ]
        )
        e08_l9_scores = score_l9_wrmsse(base_l9, ds["sales_l9"], ds)
        e12_l9_scores = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

        rec_oof, lams = nested_lofo_l9_reconcile(
            base_f64,
            raw_l9.astype(np.float64),
            ds["group_codes"],
            sales_mat=sales_mat,
            price_mat=price_mat,
            evaluator=evaluator,
            fold_splits=fold_splits,
            clip_bounds=clip_bounds,
            weight_window_days=weight_window_days,
        )

        fold_wrmsse: list[float] = []
        fold_level_wrmsse: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=rec_oof[f_pos],
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

        cold_start_diag: dict[str, Any] | None = None
        if day_wm_yr_wk is not None:
            cs_recent_weeks, cs_max_ratio, _ = _resolve_cold_start_config(thresholds)
            ref_oof_e12: np.ndarray | None = None
            e00_art_e12: Mapping[str, Any] | None = verified_e00
            if baseline_oof is not None:
                ok_b, _ = validate_oof_array(
                    baseline_oof,
                    expected_shape=rec_oof.shape,
                    require_non_negative=True,
                )
                if ok_b:
                    ref_oof_e12 = baseline_oof
                else:
                    cold_start_diag = _invalid_baseline_cold_start_diag(
                        cs_recent_weeks, cs_max_ratio
                    )
            else:
                e00_art_e12 = (
                    verified_e00
                    if verified_e00 is not None
                    else _resolve_verified_e00_artifact(
                        paths.models_dir,
                        evaluator=evaluator,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        fold_splits=fold_splits,
                        cfg=cfg,
                        weight_window_days=weight_window_days,
                    )
                )
                if (
                    e00_art_e12.get("status") == "ok"
                    and e00_art_e12.get("oof_arr") is not None
                    and e00_art_e12["oof_arr"].shape == rec_oof.shape
                ):
                    ref_oof_e12 = e00_art_e12["oof_arr"]
            if ref_oof_e12 is not None and ref_oof_e12.shape == rec_oof.shape:
                cs_raw = evaluate_cold_start_bound(
                    oof_preds=rec_oof,
                    baseline_oof=ref_oof_e12,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                cold_start_diag = _attach_cold_start_provenance(
                    cs_raw,
                    exp_id="E12",
                    e00_art=e00_art_e12,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    sku_order_sha256=evaluator.sku_order_sha256,
                    hierarchy_sha256=evaluator.hierarchy_sha256,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
    finally:
        ram.stop()

    train_time_sec = float(time.perf_counter() - t0)
    peak_ram_mb: float | None = (
        float(ram.peak_mb)
        if (
            ram.ram_status == "measured"
            and ram.peak_mb is not None
            and ram.peak_mb > 0.0
        )
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    cs_tag = _format_cold_start_note_tag(cold_start_diag, prefix="; ", suffix="")
    notes = (
        f"L9 LightGBM Tweedie (raw L9 WRMSSE={e12_l9_scores.mean():.4f} vs "
        f"E08-sum={e08_l9_scores.mean():.4f}); Nested LOFO lambdas={lams}; "
        f"clip={list(clip_bounds)}; delta_vs_ref={delta:+.4f}{cs_tag}; "
        f"folds={[round(v, 4) for v in fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "raw_oof_path": str(raw_oof_path),
        "model_files": model_files,
        "l9_wrmsse_e08_sum": round(float(e08_l9_scores.mean()), 6),
        "l9_wrmsse_e12_raw": round(float(e12_l9_scores.mean()), 6),
        "l9_fold_wrmsse_e12_raw": [round(float(v), 6) for v in e12_l9_scores],
        "nested_lofo_lambdas_e08": lams,
        "clip_bounds": list(clip_bounds),
        "weight_window_days": int(weight_window_days),
        "best_iterations": best_iters,
        "fold_times_sec": fold_times,
        "feature_cols": ds["feature_cols"],
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "runtime_status": "measured",
        "ram_status": ram.ram_status,
        "ram_unit": ram.ram_unit,
        "ram_measurement_scope": ram.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if base_oof_fingerprint is not None:
        extra_meta["input_oof_fingerprints"] = {"base_e08": str(base_oof_fingerprint)}
    e12_eval_dep_sha = _compute_eval_dependent_sha256("E12", extra_meta)
    if e12_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e12_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E12",
        model_name="l9_lightgbm_reconciled",
        hypothesis=(
            "LightGBM Tweedie neo goc origin o cap L9 (Store x Dept) + "
            "Damped Proportional Reconciliation L9->L12 qua Nested LOFO"
        ),
        oof_preds=rec_oof,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        oof_filename="oof_e12_l9_reconciled.npy",
        meta_filename="e12_l9_reconciled_meta.json",
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        l9_weight_window_version=L9_WEIGHT_WINDOW_VERSION,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )


def _build_m5_l9_mlp_class(nn_mod: Any) -> type[Any]:
    """Tạo lớp `_M5L9EntityEmbeddingMLP` cấp module để nạp độc lập không cần `ds`."""

    class _ResidualMLPBlock(nn_mod.Module):
        def __init__(self, dim: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.net = nn_mod.Sequential(
                nn_mod.LayerNorm(dim),
                nn_mod.SiLU(),
                nn_mod.Linear(dim, dim),
                nn_mod.Dropout(dropout),
                nn_mod.LayerNorm(dim),
                nn_mod.SiLU(),
                nn_mod.Linear(dim, dim),
                nn_mod.Dropout(dropout),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class _M5L9EntityEmbeddingMLP(nn_mod.Module):
        def __init__(
            self,
            emb_specs: list[tuple[int, int]],
            n_num_features: int,
            hidden_dim: int = 128,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.embeddings = nn_mod.ModuleList([nn_mod.Embedding(n, d) for n, d in emb_specs])
            in_dim = sum(d for _, d in emb_specs) + int(n_num_features)
            self.input_proj = nn_mod.Sequential(
                nn_mod.Linear(in_dim, hidden_dim),
                nn_mod.LayerNorm(hidden_dim),
                nn_mod.SiLU(),
                nn_mod.Dropout(dropout),
            )
            self.block1 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
            self.block2 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
            self.head = nn_mod.Sequential(
                nn_mod.Linear(hidden_dim, hidden_dim // 2),
                nn_mod.LayerNorm(hidden_dim // 2),
                nn_mod.SiLU(),
                nn_mod.Linear(hidden_dim // 2, 1),
            )

        def forward_log_mu(
            self,
            x_cat: Any,
            x_num: Any,
            log_anchor: Any,
        ) -> Any:
            import torch

            emb_list = [
                emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1))
                for i, emb in enumerate(self.embeddings)
            ]
            x = torch.cat(emb_list + [x_num], dim=1)
            h = self.input_proj(x)
            h = self.block1(h)
            h = self.block2(h)
            delta = self.head(h).squeeze(-1)
            return (log_anchor + delta).clamp(-10.0, 12.0)

        def forward(
            self,
            x_cat: Any,
            x_num: Any,
            log_anchor: Any,
        ) -> Any:
            import torch

            return torch.exp(self.forward_log_mu(x_cat, x_num, log_anchor))

    return _M5L9EntityEmbeddingMLP


def _prepare_e13_l9_num_and_anchor(
    x_num: np.ndarray,
    anchor_idx: int,
    medians: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Điền median huấn luyện một lần trước khi tính `log_anchor` và chuẩn hóa `L9`."""
    x_num_f32 = np.asarray(x_num, dtype=np.float32)
    med_f32 = np.asarray(medians, dtype=np.float32)
    filled = np.where(np.isfinite(x_num_f32), x_num_f32, med_f32[None, :])
    log_anchor = np.log(
        np.maximum(filled[:, anchor_idx].astype(np.float32), 0.0) + 1e-3
    ).astype(np.float32)
    num_sc = apply_l9_fold_scaler(filled, med_f32, mean, std)
    if not (np.isfinite(log_anchor).all() and np.isfinite(num_sc).all()):
        raise ValueError(
            "Non-finite values remain in E13 L9 inputs after fold-median imputation."
        )
    return num_sc, log_anchor


def load_e13_raw_l9_checkpoint(
    ckpt_path: Path | str,
    *,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Nạp độc lập checkpoint `.pt` của mô hình E13 raw L9 không cần dựng lại `ds`."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch ('torch') is required to load E13 checkpoints. "
            'Install optional deep learning dependencies with: pip install -e ".[dl]"'
        ) from exc

    resolved_ckpt = Path(ckpt_path)
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"E13 checkpoint not found: {resolved_ckpt}")

    # Explicit weights_only=False is required because E13 checkpoints store NumPy float32
    # scaler arrays (`scaler_medians`, `scaler_mean`, `scaler_std`) alongside state_dict.
    ckpt = torch.load(resolved_ckpt, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Invalid E13 checkpoint format at {resolved_ckpt}: expected Mapping.")

    raw_sd = ckpt.get("model_state_dict")
    if raw_sd is None:
        raw_sd = ckpt.get("state_dict")
    if not isinstance(raw_sd, Mapping) or not raw_sd:
        raise ValueError(
            f"E13 checkpoint at {resolved_ckpt} missing 'model_state_dict'/'state_dict'."
        )
    state_dict = dict(raw_sd)

    emb_specs_raw = ckpt.get("emb_specs")
    if emb_specs_raw is not None:
        emb_specs = [(int(n), int(d)) for n, d in emb_specs_raw]
    else:
        emb_indices: list[tuple[int, int, int]] = []
        for k, v in state_dict.items():
            m = re.match(r"^embeddings\.(\d+)\.weight$", str(k))
            if m and hasattr(v, "shape") and len(v.shape) == 2:
                emb_indices.append((int(m.group(1)), int(v.shape[0]), int(v.shape[1])))
        if not emb_indices:
            raise ValueError(
                f"E13 checkpoint at {resolved_ckpt} missing 'emb_specs' and embedding weights."
            )
        emb_indices.sort(key=lambda item: item[0])
        emb_specs = [(n, d) for _, n, d in emb_indices]

    in_proj_w = state_dict.get("input_proj.0.weight")
    if ckpt.get("hidden_dim") is not None:
        hidden_dim = int(ckpt["hidden_dim"])
    elif in_proj_w is not None and hasattr(in_proj_w, "shape") and len(in_proj_w.shape) == 2:
        hidden_dim = int(in_proj_w.shape[0])
    else:
        raise ValueError(
            f"E13 checkpoint at {resolved_ckpt} missing 'hidden_dim' and 'input_proj.0.weight'."
        )

    emb_total_dim = sum(d for _, d in emb_specs)
    if ckpt.get("n_num_features") is not None:
        n_num_features = int(ckpt["n_num_features"])
    elif in_proj_w is not None and hasattr(in_proj_w, "shape") and len(in_proj_w.shape) == 2:
        n_num_features = int(in_proj_w.shape[1]) - emb_total_dim
    else:
        raise ValueError(
            f"E13 checkpoint at {resolved_ckpt} missing 'n_num_features' and 'input_proj.0.weight'."
        )
    if n_num_features <= 0:
        raise ValueError(
            f"Invalid inferred n_num_features={n_num_features} in {resolved_ckpt}."
        )

    scaler_obj = ckpt.get("scaler")
    if isinstance(scaler_obj, Mapping):
        raw_med = scaler_obj.get("medians", ckpt.get("scaler_medians"))
        raw_mean = scaler_obj.get("mean", ckpt.get("scaler_mean"))
        raw_std = scaler_obj.get("std", ckpt.get("scaler_std"))
    else:
        raw_med = ckpt.get("scaler_medians")
        raw_mean = ckpt.get("scaler_mean")
        raw_std = ckpt.get("scaler_std")
    if raw_med is None or raw_mean is None or raw_std is None:
        raise ValueError(
            f"E13 checkpoint at {resolved_ckpt} missing scaler arrays "
            "(scaler_medians, scaler_mean, scaler_std)."
        )
    medians = np.asarray(raw_med, dtype=np.float32)
    mean = np.asarray(raw_mean, dtype=np.float32)
    std = np.asarray(raw_std, dtype=np.float32)
    for arr_name, arr_v in (("medians", medians), ("mean", mean), ("std", std)):
        if arr_v.shape != (n_num_features,) or not np.isfinite(arr_v).all():
            raise ValueError(
                f"Invalid scaler {arr_name} in {resolved_ckpt}: shape={arr_v.shape}, "
                f"expected ({n_num_features},)"
            )
    if np.any(std <= 0.0):
        raise ValueError(f"Invalid non-positive scaler std in {resolved_ckpt}")

    num_cols = list(ckpt.get("num_cols") or L9_CONTINUOUS_COLS)
    cat_cols = list(ckpt.get("cat_cols") or L9_CATEGORICAL_COLS)
    if len(num_cols) != n_num_features:
        raise ValueError(
            f"num_cols length ({len(num_cols)}) != "
            f"n_num_features ({n_num_features}) in {resolved_ckpt}"
        )
    log_anchor_col = str(ckpt.get("log_anchor_col") or "origin_roll_mean_28")
    if log_anchor_col not in num_cols:
        raise ValueError(
            f"log_anchor_col={log_anchor_col!r} not found in num_cols in {resolved_ckpt}"
        )
    anchor_idx = num_cols.index(log_anchor_col)
    if not np.isfinite(medians[anchor_idx]) or float(medians[anchor_idx]) < 0.0:
        raise ValueError(
            f"Invalid anchor median for {log_anchor_col!r} in {resolved_ckpt}: "
            f"{medians[anchor_idx]!r} (must be finite and >= 0.0)"
        )
    dropout = float(ckpt.get("dropout", 0.1))

    mlp_cls = _build_m5_l9_mlp_class(nn)
    model = mlp_cls(
        emb_specs=emb_specs,
        n_num_features=n_num_features,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(map_location)
    model.load_state_dict({k: v.to(map_location) for k, v in state_dict.items()}, strict=True)
    model.eval()

    return {
        "model": model,
        "scaler": (medians, mean, std),
        "emb_specs": emb_specs,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "n_num_features": n_num_features,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "log_anchor_col": log_anchor_col,
        "horizon": (int(ckpt["horizon"]) if ckpt.get("horizon") is not None else None),
        "l9_meta_records": ckpt.get("l9_meta_records"),
        "ev1_map": ckpt.get("ev1_map"),
        "et1_map": ckpt.get("et1_map"),
        "checkpoint": dict(ckpt),
    }


def predict_e13_raw_l9_from_checkpoint(
    ckpt_path: Path | str,
    val_cat: np.ndarray,
    val_num_raw: np.ndarray,
    *,
    n_groups: int | None = None,
    horizon: int | None = None,
    map_location: str = "cpu",
) -> np.ndarray:
    """Dự báo độc lập `raw L9` shape `(n_groups, horizon)` từ `.pt` checkpoint của E13."""
    import torch

    loaded = load_e13_raw_l9_checkpoint(ckpt_path, map_location=map_location)
    model = loaded["model"]
    medians, mean, std = loaded["scaler"]
    emb_specs = loaded["emb_specs"]
    num_cols = loaded["num_cols"]
    log_anchor_col = loaded["log_anchor_col"]
    n_num_features = int(loaded["n_num_features"])

    x_cat_arr = np.asarray(val_cat, dtype=np.int64)
    x_num_arr = np.asarray(val_num_raw, dtype=np.float32)
    if x_cat_arr.ndim != 2 or x_num_arr.ndim != 2:
        raise ValueError(
            f"val_cat and val_num_raw must be 2D; got {x_cat_arr.shape} and {x_num_arr.shape}"
        )
    if x_cat_arr.shape[0] != x_num_arr.shape[0]:
        raise ValueError(
            f"Row count mismatch: val_cat={x_cat_arr.shape[0]} vs val_num_raw={x_num_arr.shape[0]}"
        )
    if x_cat_arr.shape[1] != len(emb_specs):
        raise ValueError(
            f"val_cat column count ({x_cat_arr.shape[1]}) != len(emb_specs) ({len(emb_specs)})"
        )
    if x_num_arr.shape[1] != n_num_features:
        raise ValueError(
            f"val_num_raw column count ({x_num_arr.shape[1]}) != n_num_features ({n_num_features})"
        )

    anchor_idx = num_cols.index(log_anchor_col)
    num_sc, log_anchor = _prepare_e13_l9_num_and_anchor(
        x_num_arr, anchor_idx, medians, mean, std
    )

    device_t = next(model.parameters()).device
    cat_t = torch.from_numpy(x_cat_arr).to(device_t)
    num_t = torch.from_numpy(num_sc).to(device_t)
    anc_t = torch.from_numpy(log_anchor.astype(np.float32)).to(device_t)

    model.eval()
    with torch.no_grad():
        pred_flat = model(cat_t, num_t, anc_t).detach().cpu().numpy()

    l9_recs = loaded.get("l9_meta_records")
    eff_n_g = (
        int(n_groups)
        if n_groups is not None
        else (
            len(l9_recs)
            if isinstance(l9_recs, Sequence) and len(l9_recs) > 0
            else int(emb_specs[0][0])
        )
    )
    eff_horizon = (
        int(horizon)
        if horizon is not None
        else (
            int(loaded["horizon"])
            if loaded.get("horizon") is not None
            else int(pred_flat.shape[0] // max(1, eff_n_g))
        )
    )
    if pred_flat.shape[0] != eff_n_g * eff_horizon:
        raise ValueError(
            f"Prediction count ({pred_flat.shape[0]}) != "
            f"n_groups * horizon ({eff_n_g} * {eff_horizon})"
        )
    return np.clip(pred_flat, 0.0, None).reshape(eff_horizon, eff_n_g).T.astype(np.float32)


def run_e13_mlp_l9_reconciliation(
    base_oof: np.ndarray,
    sales_val_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    day_cols: Sequence[str],
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: M5Paths,
    reference_wrmsse: float,
    save_models: bool = True,
    log_to_csv: bool = True,
    day_wm_yr_wk: np.ndarray | None = None,
    baseline_oof: np.ndarray | None = None,
    base_oof_fingerprint: str | None = None,
    reference_exp_id: str | None = None,
    context_fingerprints: dict[str, str] | None = None,
    verified_e00: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy `E13`: PyTorch Residual MLP + Entity Embeddings `L9` + Reconciliation theo thời gian."""
    reference_wrmsse = _validate_reference_wrmsse(reference_wrmsse, "E13", reference_exp_id)
    cfg = _normalize_stage4_config(cfg)
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch ('torch') is required to train E13 (M5L9EntityEmbeddingMLP). "
            'Install optional deep learning dependencies with: pip install -e ".[dl]"'
        ) from exc

    import random

    base_f64 = np.asarray(base_oof, dtype=np.float64)
    base_audit = audit_oof_release_zero_compliance(base_f64, price_mat, fold_splits)
    if not base_audit["compliant"]:
        raise ValueError(
            "[E13] Base E08 OOF failed causal structural-zero compliance "
            f"(n_unreleased_nonzero={base_audit['n_unreleased_nonzero']}); "
            "refusing to mix unfiltered E08 into L9 benchmark and reconciliation."
        )

    anchor_col_idx = L9_CONTINUOUS_COLS.index("origin_roll_mean_28")

    def _seed_torch(s: int) -> None:
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    def _tweedie_log_loss(
        log_mu: torch.Tensor,
        y_true: torch.Tensor,
        weights: torch.Tensor,
        p: float = 1.1,
    ) -> torch.Tensor:
        lm = log_mu.float().clamp(-10.0, 12.0)
        y = y_true.float().clamp(min=0.0)
        w = weights.float()
        loss_i = torch.exp((2.0 - p) * lm) / (2.0 - p) - y * torch.exp((1.0 - p) * lm) / (1.0 - p)
        return torch.sum(w * loss_i) / torch.clamp(torch.sum(w), min=1e-9)

    _M5L9EntityEmbeddingMLP = _build_m5_l9_mlp_class(nn)

    def _make_tensors(
        cat_arr: np.ndarray,
        num_raw: np.ndarray,
        y_arr: np.ndarray,
        w_arr: np.ndarray,
        scaler: tuple[np.ndarray, np.ndarray, np.ndarray],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_sc, anchor = _prepare_e13_l9_num_and_anchor(
            num_raw, anchor_col_idx, *scaler
        )
        return (
            torch.from_numpy(cat_arr.astype(np.int64)).to(device),
            torch.from_numpy(num_sc).to(device),
            torch.from_numpy(anchor.astype(np.float32)).to(device),
            torch.from_numpy(y_arr.astype(np.float32)).to(device),
            torch.from_numpy(w_arr.astype(np.float32)).to(device),
        )

    def _validate_fitted_anchor_median(
        scaler: tuple[np.ndarray, np.ndarray, np.ndarray],
        stage_label: str,
        fold_id: int,
    ) -> None:
        anc_med = float(scaler[0][anchor_col_idx])
        if not math.isfinite(anc_med) or anc_med < 0.0:
            raise ValueError(
                f"[E13] Invalid fitted anchor median for 'origin_roll_mean_28' at fold "
                f"{fold_id} ({stage_label}): {anc_med!r} (must be finite and >= 0.0)"
            )

    def _train_single_run(
        model: _M5L9EntityEmbeddingMLP,
        train_tensors: tuple[torch.Tensor, ...],
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        device: torch.device,
        val_tensors: tuple[torch.Tensor, ...] | None = None,
        patience: int = 8,
        p: float = 1.1,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        tr_cat, tr_num, tr_anc, tr_y, tr_w = train_tensors
        n = tr_cat.shape[0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        use_amp = device.type == "cuda"

        best_loss = float("inf")
        best_epoch = epochs
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    log_mu = model.forward_log_mu(tr_cat[idx], tr_num[idx], tr_anc[idx])
                loss = _tweedie_log_loss(log_mu, tr_y[idx], tr_w[idx], p=p)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            scheduler.step()

            if val_tensors is not None:
                model.eval()
                va_cat, va_num, va_anc, va_y, va_w = val_tensors
                with torch.no_grad():
                    va_lm = model.forward_log_mu(va_cat, va_num, va_anc)
                    va_loss = float(_tweedie_log_loss(va_lm, va_y, va_w, p=p).item())
                if va_loss < best_loss - 1e-5:
                    best_loss = va_loss
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            else:
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        return best_epoch, best_state

    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)
    _seed_torch(seed)
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    thresholds = dict(cfg.get("satisficing_thresholds", {}))
    e11_e13_cfg = cfg.get("stage4", {}).get("e11_e13", {})
    l9_ds_cfg = dict(e11_e13_cfg.get("l9_dataset", {}))
    mlp_cfg = dict(e11_e13_cfg.get("e13_mlp", {}))
    event_dist_cap = float(cfg.get("stage4", {}).get("features", {}).get("event_dist_cap", 30.0))

    stride = int(l9_ds_cfg.get("stride", 3))
    min_origin = int(l9_ds_cfg.get("min_origin", 365))
    cb_raw = l9_ds_cfg.get("clip_bounds", [0.75, 1.25])
    clip_bounds = (float(cb_raw[0]), float(cb_raw[1]))

    hidden_dim = int(mlp_cfg.get("hidden_dim", 128))
    dropout = float(mlp_cfg.get("dropout", 0.1))
    max_epochs = int(mlp_cfg.get("max_epochs", 35))
    batch_size = int(mlp_cfg.get("batch_size", 4096))
    lr = float(mlp_cfg.get("lr", 1e-3))
    weight_decay = float(mlp_cfg.get("weight_decay", 1e-4))
    patience = int(mlp_cfg.get("patience", 8))
    tweedie_p = float(mlp_cfg.get("tweedie_variance_power", 1.1))
    prefer_gpu = bool(mlp_cfg.get("prefer_gpu", True))

    device = torch.device("cuda" if (prefer_gpu and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ram = PeakRamTracker(include_os_peak=False)
    t0 = time.perf_counter()

    try:
        ds = build_l9_origin_dataset(
            sales_val_df=sales_val_df,
            calendar_df=calendar_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            fold_splits=fold_splits,
            stride=stride,
            min_origin=min_origin,
            event_dist_cap=event_dist_cap,
            weight_window_days=weight_window_days,
        )
        l9_meta = ds["l9_meta"]
        n_folds = len(ds["folds"])
        n_g = len(l9_meta)
        n_num = len(ds["num_cols"])
        horizon = int(ds["horizon"])

        def _build_emb_specs(ev1_vocab_size: int, et1_vocab_size: int) -> list[tuple[int, int]]:
            return [
                (max(2, int(n_g)), 8),
                (max(2, int(l9_meta["store_id"].nunique())), 4),
                (max(2, int(l9_meta["dept_id"].nunique())), 4),
                (max(2, int(l9_meta["cat_id"].nunique())), 2),
                (max(2, int(l9_meta["state_id"].nunique())), 2),
                (7, 3),
                (12, 4),
                (max(2, int(ev1_vocab_size)), 6),
                (max(2, int(et1_vocab_size)), 3),
            ]

        paths.models_dir.mkdir(parents=True, exist_ok=True)
        raw_l9 = np.empty((n_folds, n_g, horizon), dtype=np.float32)
        best_epochs: list[int] = []
        fold_times: list[float] = []
        model_files: list[str] = []
        param_count = 0
        ram.sample()

        for f_pos, fd in enumerate(ds["folds"]):
            tf = time.perf_counter()
            fold_id = int(fd["fold"])
            _seed_torch(derive_stable_fold_seed(seed, "E13", fold_id, "inner_es"))
            tr_cat, tr_num, tr_y, tr_w = fd["train"]
            iv_cat, iv_num, iv_y, iv_w = fd["inner_val"]
            ft_cat, ft_num, ft_y, ft_w = fd["full_train"]
            va_cat, va_num, va_y, va_w = fd["val"]
            emb_specs = _build_emb_specs(fd["ev1_vocab_size"], fd["et1_vocab_size"])

            in_scaler = fit_l9_fold_scaler(tr_num)
            _validate_fitted_anchor_median(in_scaler, "inner_es", fold_id)
            tr_t = _make_tensors(tr_cat, tr_num, tr_y, tr_w, in_scaler, device)
            iv_t = _make_tensors(iv_cat, iv_num, iv_y, iv_w, in_scaler, device)
            model_es = _M5L9EntityEmbeddingMLP(
                emb_specs=emb_specs,
                n_num_features=n_num,
                hidden_dim=hidden_dim,
                dropout=dropout,
            ).to(device)
            if param_count == 0:
                param_count = int(sum(p.numel() for p in model_es.parameters()))
            be, _ = _train_single_run(
                model_es,
                tr_t,
                max_epochs,
                batch_size,
                lr,
                weight_decay,
                device,
                val_tensors=iv_t,
                patience=patience,
                p=tweedie_p,
            )
            best_epochs.append(be)

            _seed_torch(derive_stable_fold_seed(seed, "E13", fold_id, "full_refit"))
            ft_scaler = fit_l9_fold_scaler(ft_num)
            _validate_fitted_anchor_median(ft_scaler, "full_refit", fold_id)
            ft_t = _make_tensors(ft_cat, ft_num, ft_y, ft_w, ft_scaler, device)
            va_t = _make_tensors(va_cat, va_num, va_y, va_w, ft_scaler, device)
            model = _M5L9EntityEmbeddingMLP(
                emb_specs=emb_specs,
                n_num_features=n_num,
                hidden_dim=hidden_dim,
                dropout=dropout,
            ).to(device)
            _, state = _train_single_run(
                model,
                ft_t,
                be,
                batch_size,
                lr,
                weight_decay,
                device,
                val_tensors=None,
                patience=patience,
                p=tweedie_p,
            )
            model.load_state_dict({k: v.to(device) for k, v in state.items()})
            model.eval()
            with torch.no_grad():
                pred_flat = model(va_t[0], va_t[1], va_t[2]).detach().cpu().numpy()
            raw_l9[f_pos] = np.clip(pred_flat, 0.0, None).reshape(horizon, n_g).T.astype(np.float32)

            if save_models:
                mf = paths.models_dir / f"e13_mlp_l9_fold_{fd['fold']}.pt"
                l9_meta_records = l9_meta.to_dict(orient="records")
                payload = {
                    "checkpoint_schema_version": "e13_raw_l9_v1",
                    "exp_id": "E13",
                    "fold_id": fold_id,
                    "model_state_dict": state,
                    "state_dict": state,
                    "scaler": {
                        "medians": ft_scaler[0],
                        "mean": ft_scaler[1],
                        "std": ft_scaler[2],
                        "transform": "signed_log1p_zscore",
                    },
                    "scaler_medians": ft_scaler[0],
                    "scaler_mean": ft_scaler[1],
                    "scaler_std": ft_scaler[2],
                    "emb_specs": emb_specs,
                    "ev1_vocab_size": fd["ev1_vocab_size"],
                    "et1_vocab_size": fd["et1_vocab_size"],
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                    "n_num_features": n_num,
                    "num_cols": list(ds["num_cols"]),
                    "cat_cols": list(ds["cat_cols"]),
                    "log_anchor_col": "origin_roll_mean_28",
                    "tweedie_variance_power": float(tweedie_p),
                    "horizon": horizon,
                    "stride": stride,
                    "min_origin": min_origin,
                    "event_dist_cap": event_dist_cap,
                    "weight_window_days": int(weight_window_days),
                    "ev1_map": dict(fd.get("ev1_map", {})),
                    "et1_map": dict(fd.get("et1_map", {})),
                    "l9_meta_records": l9_meta_records,
                    "best_epoch": be,
                }
                _atomic_save_model_file(mf, lambda tmp_p, _pl=payload: torch.save(_pl, tmp_p))
                model_files.append(str(mf))

            fold_times.append(round(time.perf_counter() - tf, 2))
            ram.sample()

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if device.type == "cuda"
            else 0.0
        )
        ok_raw_l9, reason_raw_l9 = validate_oof_array(raw_l9, require_non_negative=True)
        if not ok_raw_l9:
            raise ValueError(f"[E13] Invalid raw L9 OOF predictions before saving: {reason_raw_l9}")

        raw_oof_path = paths.models_dir / "oof_e13_mlp_l9_raw.npy"
        _atomic_save_npy(raw_oof_path, raw_l9)

        base_l9 = np.stack(
            [
                np.vstack([base_f64[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
                for f in range(n_folds)
            ]
        )
        e08_l9_scores = score_l9_wrmsse(base_l9, ds["sales_l9"], ds)
        e13_l9_scores = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

        rec_oof, lams = nested_lofo_l9_reconcile(
            base_f64,
            raw_l9.astype(np.float64),
            ds["group_codes"],
            sales_mat=sales_mat,
            price_mat=price_mat,
            evaluator=evaluator,
            fold_splits=fold_splits,
            clip_bounds=clip_bounds,
            weight_window_days=weight_window_days,
        )

        fold_wrmsse: list[float] = []
        fold_level_wrmsse: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=rec_oof[f_pos],
                weight_window_days=weight_window_days,
            )
            fold_wrmsse.append(float(ev["wrmsse"]))
            fold_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

        cold_start_diag: dict[str, Any] | None = None
        if day_wm_yr_wk is not None:
            cs_recent_weeks, cs_max_ratio, _ = _resolve_cold_start_config(thresholds)
            ref_oof_e13: np.ndarray | None = None
            e00_art_e13: Mapping[str, Any] | None = verified_e00
            if baseline_oof is not None:
                ok_b, _ = validate_oof_array(
                    baseline_oof,
                    expected_shape=rec_oof.shape,
                    require_non_negative=True,
                )
                if ok_b:
                    ref_oof_e13 = baseline_oof
                else:
                    cold_start_diag = _invalid_baseline_cold_start_diag(
                        cs_recent_weeks, cs_max_ratio
                    )
            else:
                e00_art_e13 = (
                    verified_e00
                    if verified_e00 is not None
                    else _resolve_verified_e00_artifact(
                        paths.models_dir,
                        evaluator=evaluator,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        fold_splits=fold_splits,
                        cfg=cfg,
                        weight_window_days=weight_window_days,
                    )
                )
                if (
                    e00_art_e13.get("status") == "ok"
                    and e00_art_e13.get("oof_arr") is not None
                    and e00_art_e13["oof_arr"].shape == rec_oof.shape
                ):
                    ref_oof_e13 = e00_art_e13["oof_arr"]
            if ref_oof_e13 is not None and ref_oof_e13.shape == rec_oof.shape:
                cs_raw = evaluate_cold_start_bound(
                    oof_preds=rec_oof,
                    baseline_oof=ref_oof_e13,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                cold_start_diag = _attach_cold_start_provenance(
                    cs_raw,
                    exp_id="E13",
                    e00_art=e00_art_e13,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    sku_order_sha256=evaluator.sku_order_sha256,
                    hierarchy_sha256=evaluator.hierarchy_sha256,
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
    finally:
        ram.stop()

    train_time_sec = float(time.perf_counter() - t0)
    peak_ram_mb: float | None = (
        float(ram.peak_mb)
        if (
            ram.ram_status == "measured"
            and ram.peak_mb is not None
            and ram.peak_mb > 0.0
        )
        else None
    )
    val_mean = float(np.mean(fold_wrmsse))
    decision: Literal["keep", "discard"] = "keep" if val_mean < reference_wrmsse else "discard"
    delta = val_mean - reference_wrmsse
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    cs_tag = _format_cold_start_note_tag(cold_start_diag, prefix="; ", suffix="")
    notes = (
        f"PyTorch MLP+EntityEmb L9 ({gpu_name}, params={param_count}, "
        f"vram={peak_vram_mb:.1f}MB, raw L9 WRMSSE={e13_l9_scores.mean():.4f} vs "
        f"E08-sum={e08_l9_scores.mean():.4f}); Nested LOFO lambdas={lams}; "
        f"clip={list(clip_bounds)}; delta_vs_ref={delta:+.4f}{cs_tag}; "
        f"folds={[round(v, 4) for v in fold_wrmsse]}"
    )

    extra_meta: dict[str, Any] = {
        "raw_oof_path": str(raw_oof_path),
        "model_files": model_files,
        "device": str(device),
        "gpu_name": gpu_name,
        "param_count": param_count,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "best_epochs": best_epochs,
        "fold_times_sec": fold_times,
        "l9_wrmsse_e08_sum": round(float(e08_l9_scores.mean()), 6),
        "l9_wrmsse_e13_raw": round(float(e13_l9_scores.mean()), 6),
        "l9_fold_wrmsse_e13_raw": [round(float(v), 6) for v in e13_l9_scores],
        "nested_lofo_lambdas_e08": lams,
        "clip_bounds": list(clip_bounds),
        "weight_window_days": int(weight_window_days),
        "feature_cols": ds["feature_cols"],
        "reference_wrmsse": float(reference_wrmsse),
        "reference_exp_id": reference_exp_id,
        "delta_wrmsse": float(delta),
        "runtime_status": "measured",
        "ram_status": ram.ram_status,
        "ram_unit": ram.ram_unit,
        "ram_measurement_scope": ram.ram_measurement_scope,
        "resource_metrics_origin": "measured_in_run",
        "reproducibility": get_reproducibility_metadata(seed),
    }
    if cold_start_diag is not None:
        extra_meta["cold_start_diagnostics"] = cold_start_diag
    if base_oof_fingerprint is not None:
        extra_meta["input_oof_fingerprints"] = {"base_e08": str(base_oof_fingerprint)}
    e13_eval_dep_sha = _compute_eval_dependent_sha256("E13", extra_meta)
    if e13_eval_dep_sha is not None:
        extra_meta["eval_dependent_sha256"] = e13_eval_dep_sha

    return _save_experiment_artifacts(
        exp_id="E13",
        model_name="mlp_l9_entity_embeddings",
        hypothesis=(
            "PyTorch Residual MLP + Entity Embeddings neo goc origin o cap L9 (Store x Dept) + "
            "Damped Proportional Reconciliation L9->L12 qua Nested LOFO"
        ),
        oof_preds=rec_oof,
        fold_wrmsse=fold_wrmsse,
        fold_level_wrmsse=fold_level_wrmsse,
        train_time_sec=train_time_sec,
        peak_ram_mb=peak_ram_mb,
        decision=decision,
        notes=notes,
        extra_meta=extra_meta,
        paths=paths,
        thresholds=thresholds,
        log_to_csv=log_to_csv,
        oof_filename="oof_e13_mlp_l9_reconciled.npy",
        meta_filename="e13_mlp_l9_meta.json",
        price_mat=price_mat,
        fold_splits=fold_splits,
        require_release_zero_compliance=True,
        reconciliation_version=RECONCILIATION_VERSION,
        ensemble_selection_version=ENSEMBLE_SELECTION_VERSION,
        l9_weight_window_version=L9_WEIGHT_WINDOW_VERSION,
        context_fingerprints=context_fingerprints,
        save_models=bool(save_models),
    )


def _extract_portable_basename(stored_path: str | Path) -> str:
    """Trích tên tệp cuối bất kể chuỗi dùng dấu phân tách Windows (`\\`) hay POSIX (`/`)."""
    normalized = str(stored_path).strip().replace("\\", "/")
    if not normalized or normalized.endswith("/"):
        return ""
    return PurePosixPath(normalized).name


def _resolve_artifact_path(stored_path: str | Path | None, fallback_dir: Path) -> Path | None:
    """Tìm tệp artifact từ đường dẫn tương đối/tuyệt đối hoặc dự phòng trong `fallback_dir`.

    Hỗ trợ xuyên nền tảng Windows <-> Linux/macOS/Colab ngay cả khi tệp JSON cũ lưu đường dẫn
    tuyệt đối Windows (`D:\\...\\file.npy`) hoặc đường dẫn tương đối POSIX (`models/file.npy`).
    Với đường dẫn tương đối, ưu tiên phân giải theo thư mục gốc của `fallback_dir` trước CWD
    để tránh nạp nhầm tệp từ thư mục làm việc hiện hành.
    """
    if not stored_path:
        return None
    raw_str = str(stored_path).strip()
    if not raw_str:
        return None

    norm_str = raw_str.replace("\\", "/")
    is_win_abs = len(norm_str) >= 2 and norm_str[1] == ":"
    is_posix_abs = PurePosixPath(norm_str).is_absolute()
    is_any_abs = is_win_abs or is_posix_abs

    if is_any_abs:
        raw_p = Path(raw_str)
        if raw_p.is_file():
            return raw_p
    else:
        for base_dir in (fallback_dir.parent, fallback_dir.parent.parent):
            rel_candidate = base_dir / PurePosixPath(norm_str)
            if rel_candidate.is_file():
                return rel_candidate

    basename = _extract_portable_basename(raw_str)
    if basename:
        sibling = fallback_dir / basename
        if sibling.is_file():
            return sibling

    if not is_any_abs:
        cwd_candidate = Path(raw_str)
        if cwd_candidate.is_file():
            return cwd_candidate
    return None


def _is_valid_sha256_hex(value: Any) -> bool:
    """Kiểm tra chuỗi có đúng định dạng mã băm SHA-256 64 ký tự hex hay không."""
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


_COLD_START_DIAG_EXP_IDS: frozenset[str] = frozenset({"E10", "E11", "E11-DIR", "E12", "E13"})


def _optuna_db_sidecar_paths(db_path: Path) -> list[Path]:
    """Trả về danh sách đường dẫn sidecar SQLite (`-wal`, `-shm`, `-journal`) của `db_path`."""
    return [Path(f"{db_path}{suffix}") for suffix in ("-wal", "-shm", "-journal")]


def _format_optuna_db_error(
    *,
    fold_id: int,
    study_name: str,
    category: str,
    db_path: Path,
    sidecars: Sequence[Path],
    root_cause: str,
    preservation: str = (
        "Original Optuna SQLite DB and any sidecar files were left untouched on disk."
    ),
    recovery: str | None = None,
) -> str:
    """Tạo thông báo lỗi fail-fast chuẩn hóa cho Optuna SQLite DB."""
    sidecar_str = ", ".join(str(p) for p in sidecars) if sidecars else "none"
    rec = recovery or (
        f"Inspect/back up {db_path} (and any sidecar files) before manual SQLite recovery "
        "(e.g., `sqlite3 <db> .recover`), or re-run with `force_fresh_study=True` / "
        "`run_stage4_suite(..., force=True)` only if you intentionally want to discard "
        "this fold study."
    )
    return (
        f"[E09][fold={fold_id}][study={study_name}] {category}: "
        f"db_path={db_path}; sidecars=[{sidecar_str}]; "
        f"root_cause={root_cause}; preservation={preservation}; recovery={rec}"
    )


def _unlink_optuna_db_and_sidecars(
    db_path: Path,
    *,
    fold_id: int,
    study_name: str,
) -> None:
    """Xóa an toàn DB Optuna và sidecar khi `force_fresh_study=True` (fail-fast nếu đang khóa)."""
    try:
        sidecars = [p for p in _optuna_db_sidecar_paths(db_path) if p.exists()]
        db_exists = db_path.exists()
    except OSError as exc:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Undetermined Optuna DB/sidecar state during force reset",
                db_path=db_path,
                sidecars=[],
                root_cause=f"{type(exc).__name__}: {exc}",
            )
        ) from exc

    if db_exists:
        try:
            st = db_path.stat()
            header = b""
            if st.st_size > 0:
                with db_path.open("rb") as fh:
                    header = fh.read(16)
        except OSError as exc:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="Optuna DB inaccessible during force reset",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=f"{type(exc).__name__}: {exc}",
                )
            ) from exc

        if st.st_size > 0 and header == b"SQLite format 3\x00":
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(str(db_path), timeout=0.05)
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("ROLLBACK")
            except (sqlite3.DatabaseError, OSError) as exc:
                raw_code = getattr(exc, "sqlite_errorcode", None)
                base_code = (int(raw_code) & 0xFF) if raw_code is not None else None
                msg_l = str(exc).lower()
                is_lock_or_io = (
                    isinstance(exc, OSError)
                    or base_code in {3, 5, 6, 7, 8, 9, 10, 13, 14, 15, 22, 23}
                    or "locked" in msg_l
                    or "busy" in msg_l
                )
                if is_lock_or_io:
                    raise RuntimeError(
                        _format_optuna_db_error(
                            fold_id=fold_id,
                            study_name=study_name,
                            category="Optuna DB locked/inaccessible during force reset",
                            db_path=db_path,
                            sidecars=sidecars,
                            root_cause=f"{type(exc).__name__}: {exc}",
                        )
                    ) from exc
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        try:
            db_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="Failed to unlink Optuna DB during force reset",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=f"{type(exc).__name__}: {exc}",
                    preservation=(
                        "Sidecars were preserved because the main DB could not be unlinked."
                    ),
                )
            ) from exc

    if db_path.exists():
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Optuna DB still exists after unlink during force reset",
                db_path=db_path,
                sidecars=sidecars,
                root_cause="db_path remained on disk after unlink",
            )
        )

    for sc in sidecars:
        try:
            sc.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="Failed to unlink Optuna SQLite sidecar during force reset",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=f"{sc}: {type(exc).__name__}: {exc}",
                )
            ) from exc


def _get_optuna_expected_schema() -> tuple[str, int, set[str]]:
    """Lấy head `alembic_version`, `SCHEMA_VERSION` và tập bảng chuẩn của Optuna hiện hành."""
    from alembic import config as alembic_config
    from alembic import script as alembic_script
    from optuna.storages._rdb import models as optuna_models
    from optuna.storages._rdb import storage as optuna_rdb_storage

    rdb_dir = os.path.dirname(optuna_rdb_storage.__file__)
    alembic_cfg = alembic_config.Config(os.path.join(rdb_dir, "alembic.ini"))
    alembic_cfg.set_main_option(
        "script_location",
        optuna_rdb_storage.escape_alembic_config_value(os.path.join(rdb_dir, "alembic")),
    )
    head = alembic_script.ScriptDirectory.from_config(alembic_cfg).get_current_head()
    if head is None:
        raise RuntimeError("Failed to resolve Optuna alembic head revision.")
    return (
        str(head),
        int(optuna_models.SCHEMA_VERSION),
        set(optuna_models.BaseModel.metadata.tables.keys()),
    )


def _inspect_optuna_sqlite_db(
    db_path: Path,
    *,
    fold_id: int,
    study_name: str,
) -> str:
    """Kiểm tra tiền khởi động Optuna SQLite DB khi `force_fresh_study=False`."""
    try:
        sidecars = [p for p in _optuna_db_sidecar_paths(db_path) if p.exists()]
        exists = db_path.exists()
    except OSError as exc:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Undetermined Optuna DB/sidecar state (OSError)",
                db_path=db_path,
                sidecars=[],
                root_cause=f"{type(exc).__name__}: {exc}",
            )
        ) from exc

    if not exists:
        if sidecars:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="Orphaned SQLite sidecars without main Optuna DB",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=(
                        "Main DB is missing while residual WAL/SHM/journal sidecar(s) exist."
                    ),
                )
            )
        return "fresh"

    try:
        st = db_path.stat()
    except OSError as exc:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Transient/I/O error during stat() on Optuna DB",
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"{type(exc).__name__}: {exc}",
            )
        ) from exc

    ro_uri = f"{db_path.resolve().as_uri()}?mode=ro"

    if st.st_size == 0:
        if sidecars:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="0-byte Optuna DB with residual SQLite sidecars",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause="0-byte DB cannot safely co-exist with orphaned SQLite sidecar(s).",
                )
            )
        conn_z: sqlite3.Connection | None = None
        try:
            with db_path.open("rb") as fh:
                _ = fh.read(1)
            conn_z = sqlite3.connect(ro_uri, uri=True, timeout=0.5)
            q_rows = conn_z.execute("PRAGMA quick_check").fetchall()
            if q_rows != [("ok",)]:
                raise RuntimeError(
                    _format_optuna_db_error(
                        fold_id=fold_id,
                        study_name=study_name,
                        category="0-byte Optuna DB failed PRAGMA quick_check",
                        db_path=db_path,
                        sidecars=sidecars,
                        root_cause=f"PRAGMA quick_check returned {q_rows!r}",
                    )
                )
        except (KeyboardInterrupt, SystemExit, InterruptedError):
            raise
        except RuntimeError:
            raise
        except (sqlite3.DatabaseError, OSError) as exc:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="0-byte Optuna DB locked or inaccessible",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=f"{type(exc).__name__}: {exc}",
                )
            ) from exc
        finally:
            if conn_z is not None:
                try:
                    conn_z.close()
                except Exception:
                    pass
        return "zero_byte"

    if st.st_size < 100:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Confirmed SQLite corruption (truncated file < 100 bytes)",
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"File size {st.st_size} bytes is smaller than 100-byte SQLite header.",
            )
        )

    try:
        with db_path.open("rb") as fh:
            header = fh.read(16)
    except OSError as exc:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Transient/I/O error reading Optuna DB header",
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"{type(exc).__name__}: {exc}",
            )
        ) from exc

    if header != b"SQLite format 3\x00":
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Confirmed SQLite corruption (invalid SQLite file header)",
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"Header {header!r} != b'SQLite format 3\\x00'",
            )
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        if rows != [("ok",)]:
            raise RuntimeError(
                _format_optuna_db_error(
                    fold_id=fold_id,
                    study_name=study_name,
                    category="Confirmed SQLite corruption (PRAGMA integrity_check failed)",
                    db_path=db_path,
                    sidecars=sidecars,
                    root_cause=f"PRAGMA integrity_check returned {rows!r}",
                )
            )
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if tables:
            if "alembic_version" not in tables and "studies" not in tables:
                raise RuntimeError(
                    _format_optuna_db_error(
                        fold_id=fold_id,
                        study_name=study_name,
                        category="Non-Optuna SQLite schema in DB",
                        db_path=db_path,
                        sidecars=sidecars,
                        root_cause=(
                            f"Unexpected SQLite tables {sorted(tables)!r} without Optuna schema."
                        ),
                    )
                )
            expected_head, expected_schema_ver, expected_tables = _get_optuna_expected_schema()
            if "alembic_version" in tables:
                alembic_rows = conn.execute(
                    "SELECT version_num FROM alembic_version"
                ).fetchall()
                if len(alembic_rows) != 1 or str(alembic_rows[0][0]) != expected_head:
                    raise RuntimeError(
                        _format_optuna_db_error(
                            fold_id=fold_id,
                            study_name=study_name,
                            category="Optuna storage schema/version incompatibility",
                            db_path=db_path,
                            sidecars=sidecars,
                            root_cause=(
                                f"alembic_version={alembic_rows!r} != expected {expected_head!r}"
                            ),
                        )
                    )
            if "version_info" in tables:
                vi_rows = conn.execute("SELECT schema_version FROM version_info").fetchall()
                if len(vi_rows) > 1 or (
                    len(vi_rows) == 1 and vi_rows[0][0] != expected_schema_ver
                ):
                    raise RuntimeError(
                        _format_optuna_db_error(
                            fold_id=fold_id,
                            study_name=study_name,
                            category="Optuna storage schema/version incompatibility",
                            db_path=db_path,
                            sidecars=sidecars,
                            root_cause=(
                                f"version_info.schema_version={vi_rows!r} != "
                                f"expected {expected_schema_ver!r}"
                            ),
                        )
                    )
            missing_tables = sorted(expected_tables - tables)
            if missing_tables or "alembic_version" not in tables:
                raise RuntimeError(
                    _format_optuna_db_error(
                        fold_id=fold_id,
                        study_name=study_name,
                        category="Optuna storage schema/version incompatibility",
                        db_path=db_path,
                        sidecars=sidecars,
                        root_cause=(
                            f"Missing required Optuna schema tables={missing_tables!r}; "
                            f"has_alembic={'alembic_version' in tables}"
                        ),
                    )
                )
    except (KeyboardInterrupt, SystemExit, InterruptedError):
        raise
    except RuntimeError:
        raise
    except sqlite3.DatabaseError as exc:
        raw_code = getattr(exc, "sqlite_errorcode", None)
        base_code = (int(raw_code) & 0xFF) if raw_code is not None else None
        if base_code in {11, 24, 26}:
            category = "Confirmed SQLite corruption"
        elif base_code in {3, 5, 6, 7, 8, 9, 10, 13, 14, 15, 22, 23}:
            category = "Transient SQLite lock/I/O/permission error"
        else:
            category = "Undetermined SQLite database error"
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category=category,
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"{type(exc).__name__} (sqlite_errorcode={raw_code}): {exc}",
            )
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            _format_optuna_db_error(
                fold_id=fold_id,
                study_name=study_name,
                category="Transient/I/O/permission error inspecting Optuna DB",
                db_path=db_path,
                sidecars=sidecars,
                root_cause=f"{type(exc).__name__}: {exc}",
            )
        ) from exc
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return "valid"


def _dispose_optuna_study_storage(study: Any, *, storage: Any = None) -> None:
    """Giải phóng kết nối SQLite/SQLAlchemy của Optuna study và storage không phụ thuộc GC."""
    seen_ids: set[int] = set()
    storage_candidates: list[Any] = []
    for st_obj in (storage, getattr(study, "_storage", None) if study is not None else None):
        if st_obj is not None and id(st_obj) not in seen_ids:
            seen_ids.add(id(st_obj))
            storage_candidates.append(st_obj)

    for storage_obj in storage_candidates:
        try:
            for candidate in (storage_obj, getattr(storage_obj, "_backend", None)):
                if candidate is None:
                    continue
                remove_session = getattr(candidate, "remove_session", None)
                if callable(remove_session):
                    try:
                        remove_session()
                    except Exception:
                        pass
                scoped_session = getattr(candidate, "scoped_session", None)
                if scoped_session is not None:
                    remove_fn = getattr(scoped_session, "remove", None)
                    if callable(remove_fn):
                        try:
                            remove_fn()
                        except Exception:
                            pass
                engine = getattr(candidate, "engine", None)
                if engine is not None:
                    try:
                        engine.dispose()
                    except Exception:
                        pass
        except Exception:
            pass


def _score_value_matches(raw_val: Any, actual_val: float, tol: float = 1e-4) -> bool:
    """Kiểm tra giá trị điểm số lưu trong metadata hợp lệ (không bool/None/NaN/âm) và khớp OOF."""
    if not is_valid_finite_nonneg_number(raw_val):
        return False
    return abs(float(raw_val) - float(actual_val)) <= tol


def _compute_eval_dependent_sha256(exp_id: str, data: Mapping[str, Any]) -> str | None:
    """PT02-L3-02: Tính checksum cho các trường triển khai/phụ thuộc nhãn của E10, E12, E13.

    Lưu ý bảo mật: Đây là checksum phát hiện hỏng dữ liệu/sửa trực tiếp trường trên đĩa
    khi hash không được tính lại tương ứng; không thay thế xác thực mật mã có khóa bí mật.
    """
    if exp_id == "E10":
        return hash_canonical_json(
            {
                "exp_id": "E10",
                "candidate_names": data.get("candidate_names"),
                "consensus_weights": data.get("consensus_weights"),
                "consensus_cat_scales": data.get("consensus_cat_scales"),
                "in_sample_blend_wrmsse": data.get("in_sample_blend_wrmsse"),
                "bottom_up_lofo_wrmsse_mean": data.get("bottom_up_lofo_wrmsse_mean"),
                "bottom_up_lofo_wrmsse_std": data.get("bottom_up_lofo_wrmsse_std"),
                "bottom_up_fold_wrmsse": data.get("bottom_up_fold_wrmsse"),
                "reconciliation_lofo_wrmsse_mean": data.get("reconciliation_lofo_wrmsse_mean"),
                "reconciliation_fold_wrmsse": data.get("reconciliation_fold_wrmsse"),
            }
        )
    if exp_id in {"E12", "E13"}:
        kp = exp_id.lower()
        return hash_canonical_json(
            {
                "exp_id": exp_id,
                "l9_wrmsse_e08_sum": data.get("l9_wrmsse_e08_sum"),
                f"l9_wrmsse_{kp}_raw": data.get(f"l9_wrmsse_{kp}_raw"),
                f"l9_fold_wrmsse_{kp}_raw": data.get(f"l9_fold_wrmsse_{kp}_raw"),
            }
        )
    return None


def _eval_dependent_fields_mismatch(
    exp_id: str,
    data: Mapping[str, Any],
    n_folds: int,
) -> bool:
    """PT02-L3-02: Kiểm tra toàn vẹn cấu trúc & checksum của trường phụ thuộc nhãn (E10/E12/E13)."""
    expected_sha = _compute_eval_dependent_sha256(exp_id, data)
    if expected_sha is None:
        return False
    stored_sha = data.get("eval_dependent_sha256")
    if not _is_valid_sha256_hex(stored_sha) or stored_sha != expected_sha:
        return True

    if exp_id == "E10":
        cand_names = data.get("candidate_names")
        cw = data.get("consensus_weights")
        cs = data.get("consensus_cat_scales")
        if (
            not isinstance(cand_names, list)
            or not cand_names
            or not isinstance(cw, Mapping)
            or set(cw.keys()) != set(cand_names)
        ):
            return True
        w_vals: list[float] = []
        for k in cand_names:
            if not is_valid_finite_nonneg_number(cw.get(k)):
                return True
            w_vals.append(float(cw[k]))
        if abs(sum(w_vals) - 1.0) > 1e-4:
            return True
        if not isinstance(cs, Mapping) or not cs:
            return True
        for v in cs.values():
            if not is_valid_finite_nonneg_number(v) or float(v) <= 0.0:
                return True
        if not is_valid_finite_nonneg_number(data.get("in_sample_blend_wrmsse")):
            return True
        return False

    if exp_id in {"E12", "E13"}:
        kp = exp_id.lower()
        if not is_valid_finite_nonneg_number(data.get("l9_wrmsse_e08_sum")):
            return True
        if not is_valid_finite_nonneg_number(data.get(f"l9_wrmsse_{kp}_raw")):
            return True
        raw_folds = data.get(f"l9_fold_wrmsse_{kp}_raw")
        if (
            not isinstance(raw_folds, list)
            or len(raw_folds) != n_folds
            or not all(is_valid_finite_nonneg_number(v) for v in raw_folds)
        ):
            return True
        return False

    return False


def _level_wrmsse_mismatch(
    stored_levels: Any,
    actual_levels: Mapping[int, Mapping[int, float]],
    tol: float = 1e-4,
) -> bool:
    """Kiểm tra `fold_level_wrmsse` lưu trong metadata có khớp 12 cấp tính từ OOF thật không."""
    if not isinstance(stored_levels, Mapping) or len(stored_levels) != len(actual_levels):
        return True
    for fold_id, actual_lv in actual_levels.items():
        stored_lv = stored_levels.get(fold_id)
        if stored_lv is None:
            stored_lv = stored_levels.get(str(fold_id))
        if not isinstance(stored_lv, Mapping) or len(stored_lv) != len(actual_lv):
            return True
        for lv_id, act_val in actual_lv.items():
            raw_v = stored_lv.get(lv_id)
            if raw_v is None:
                raw_v = stored_lv.get(str(lv_id))
            if not is_valid_finite_nonneg_number(raw_v):
                return True
            if abs(float(raw_v) - float(act_val)) > tol:
                return True
    return False


def _rescore_cold_start_if_available(
    exp_id: str,
    data: dict[str, Any],
    oof_arr: np.ndarray,
    *,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    day_wm_yr_wk: np.ndarray | None,
    models_dir: Path | None,
    evaluator: M5HierarchyMatrixEvaluator | None = None,
    cfg: Mapping[str, Any] | None = None,
    thresholds: Mapping[str, Any] | None = None,
    verified_e00: Mapping[str, Any] | None = None,
    weight_window_days: int | None = None,
) -> Mapping[str, Any] | None:
    """Tính lại `cold_start_diagnostics` phụ thuộc nhãn cho các mã có chẩn đoán cold-start.

    - Không gắn `cold_start_diagnostics` thừa cho E02..E09 (khớp chạy sạch).
    - Xác minh E00 thống nhất qua `_resolve_verified_e00_artifact` (không đọc thô `.npy`);
      nếu E00 thiếu hoặc hỏng, xóa `cold_start_diagnostics` cũ để tránh giữ số đo sai.
    """
    if exp_id not in _COLD_START_DIAG_EXP_IDS:
        data.pop("cold_start_diagnostics", None)
        return None
    if day_wm_yr_wk is None or (verified_e00 is None and models_dir is None):
        data.pop("cold_start_diagnostics", None)
        return None
    e00_art = (
        verified_e00
        if verified_e00 is not None
        else _resolve_verified_e00_artifact(
            models_dir,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            cfg=cfg,
            weight_window_days=weight_window_days,
        )
    )
    if e00_art.get("status") != "ok" or e00_art.get("oof_arr") is None:
        data.pop("cold_start_diagnostics", None)
        return e00_art

    ref_oof = e00_art["oof_arr"]
    ok_cand, _ = validate_oof_array(
        oof_arr,
        expected_shape=ref_oof.shape,
        require_non_negative=True,
    )
    if not ok_cand:
        data.pop("cold_start_diagnostics", None)
        return e00_art

    eff_thresholds = thresholds
    if eff_thresholds is None and isinstance(cfg, Mapping):
        eff_thresholds = cfg.get("satisficing_thresholds")
    cs_recent_weeks, cs_max_ratio, cs_cfg_ok = _resolve_cold_start_config(eff_thresholds)
    if not cs_cfg_ok:
        data.pop("cold_start_diagnostics", None)
        return e00_art

    cs_raw = evaluate_cold_start_bound(
        oof_preds=oof_arr,
        baseline_oof=ref_oof,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_wm_yr_wk=day_wm_yr_wk,
        fold_splits=fold_splits,
        recent_weeks=cs_recent_weeks,
        max_ratio=cs_max_ratio,
    )
    cand_sha = data.get("oof_sha256")
    if not _is_valid_sha256_hex(cand_sha) and models_dir is not None and data.get("oof_path"):
        oof_p_cand = _resolve_artifact_path(data.get("oof_path"), models_dir)
        if oof_p_cand is not None and oof_p_cand.is_file():
            try:
                cand_sha = compute_file_sha256(oof_p_cand)
            except OSError:
                cand_sha = None
    data["cold_start_diagnostics"] = _attach_cold_start_provenance(
        cs_raw,
        exp_id=exp_id,
        e00_art=e00_art,
        candidate_oof_sha256=cand_sha,
        eval_context_sha256=data.get("eval_context_sha256"),
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_wm_yr_wk=day_wm_yr_wk,
        fold_splits=fold_splits,
        sku_order_sha256=(evaluator.sku_order_sha256 if evaluator is not None else None),
        hierarchy_sha256=(evaluator.hierarchy_sha256 if evaluator is not None else None),
        recent_weeks=cs_recent_weeks,
        max_ratio=cs_max_ratio,
    )
    return e00_art


def _rescore_e10_eval_dependent_fields(
    data: dict[str, Any],
    *,
    oof_arr: np.ndarray,
    candidate_oof_paths: dict[str, Path] | None,
    sales_val_df: pd.DataFrame | None,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    cfg: dict[str, Any] | None,
) -> bool:
    """PT02-L2-03: Tính lại toàn bộ tham số triển khai & điểm thành phần E10 khi đổi nhãn chấm.

    KHÔNG đưa tham số triển khai (`consensus_weights`, `consensus_cat_scales`) ngược vào OOF
    từng fold — chỉ cập nhật tham số triển khai toàn CV, điểm bottom-up/reconciled và chẩn đoán.
    Trả về `False` nếu thiếu bất kỳ đầu vào bắt buộc nào để vô hiệu hóa cache an toàn.
    """
    if candidate_oof_paths is None or sales_val_df is None or cfg is None:
        return False
    cand_names = data.get("candidate_names")
    lofo_weights = data.get("lofo_weights_per_fold")
    if (
        not isinstance(cand_names, list)
        or not cand_names
        or not isinstance(lofo_weights, list)
        or len(lofo_weights) != len(fold_splits)
    ):
        return False
    if list(candidate_oof_paths.keys()) != list(cand_names):
        return False

    n_folds = len(fold_splits)
    n_series, _ = sales_mat.shape
    horizon = len(fold_splits[0]["val_idx"])
    n_models = len(cand_names)

    candidate_oofs: dict[str, np.ndarray] = {}
    for name in cand_names:
        p = candidate_oof_paths[name]
        if not p.is_file():
            return False
        try:
            arr = np.load(p, allow_pickle=False)
        except Exception:
            return False
        if arr.shape != (n_folds, n_series, horizon):
            return False
        candidate_oofs[name] = arr

    ens_cfg = cfg.get("stage4", {}).get("ensemble", {})
    n_random_starts = int(ens_cfg.get("n_random_starts", 40))
    max_opt_iter = int(ens_cfg.get("max_opt_iter", 200))
    check_rec = bool(ens_cfg.get("check_reconciliation", True))
    cal_lo, cal_hi = (float(x) for x in ens_cfg.get("calibration_bounds", [0.90, 1.10]))
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))

    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator,
        sales_mat,
        price_mat,
        list(fold_splits),
        weight_window_days=weight_window_days,
    )
    agg_cands_per_fold: list[list[np.ndarray]] = []
    masked_cands_per_fold: list[list[np.ndarray]] = []
    for f_pos, sp in enumerate(fold_splits):
        val_prices = price_mat[:, sp["val_idx"]]
        fold_masked: list[np.ndarray] = []
        fold_aggs: list[np.ndarray] = []
        for name in cand_names:
            pred_2d = apply_causal_release_zero_mask(
                candidate_oofs[name][f_pos].astype(np.float64),
                val_prices,
            )
            fold_masked.append(pred_2d)
            fold_aggs.append(np.asarray(evaluator.agg_matrix @ pred_2d, dtype=np.float64))
        masked_cands_per_fold.append(fold_masked)
        agg_cands_per_fold.append(fold_aggs)

    # 1. Tính lại điểm thành phần bottom-up trên từng fold từ đúng `lofo_weights_per_fold` quá khứ.
    bu_fold_wrmsse: list[float] = []
    bu_level_wrmsse: dict[int, dict[int, float]] = {}
    oof_blend_bu = np.empty((n_folds, n_series, horizon), dtype=np.float32)
    for f_pos, sp in enumerate(fold_splits):
        w_fold = np.asarray(lofo_weights[f_pos], dtype=np.float64)
        if w_fold.shape != (n_models,):
            return False
        pred_2d = np.zeros((n_series, horizon), dtype=np.float64)
        for k in range(n_models):
            if w_fold[k] != 0.0:
                pred_2d += w_fold[k] * masked_cands_per_fold[f_pos][k]
        pred_2d = apply_causal_release_zero_mask(pred_2d, price_mat[:, sp["val_idx"]])
        oof_blend_bu[f_pos] = pred_2d.astype(np.float32)
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=pred_2d,
            weight_window_days=weight_window_days,
        )
        bu_fold_wrmsse.append(float(ev["wrmsse"]))
        bu_level_wrmsse[int(sp["fold"])] = ev["level_wrmsse"]

    # 2. Tối ưu lại trọng số đồng thuận toàn CV (CHỈ cho triển khai sau CV).
    canonical_all_pos = canonical_all_fold_positions(fold_splits)
    consensus_w, in_sample_blend_wrmsse = optimize_wrmsse_blend_weights(
        agg_cands_per_fold,
        fold_contexts,
        train_fold_positions=canonical_all_pos,
        seed=derive_stable_fold_seed(seed, "E10", -1, "consensus"),
        n_random_starts=n_random_starts,
        max_iter=max_opt_iter,
    )

    cat_labels = sorted(sales_val_df["cat_id"].astype(str).unique().tolist())
    cat_masks = [(sales_val_df["cat_id"].astype(str).to_numpy() == c) for c in cat_labels]
    consensus_cat_scales = {c: 1.0 for c in cat_labels}
    rec_fold_wrmsse = list(bu_fold_wrmsse)

    if check_rec and len(cat_labels) >= 1:
        lofo_cat_scales = data.get("lofo_cat_scales_per_fold")
        if not isinstance(lofo_cat_scales, list) or len(lofo_cat_scales) != n_folds:
            return False
        rec_fold_wrmsse = []
        for f_pos, sp in enumerate(fold_splits):
            sc_map = lofo_cat_scales[f_pos]
            if not isinstance(sc_map, dict):
                return False
            pred_rec = oof_blend_bu[f_pos].astype(np.float64).copy()
            for c_label, cmask in zip(cat_labels, cat_masks):
                pred_rec[cmask, :] *= float(sc_map.get(c_label, 1.0))
            pred_rec = apply_causal_release_zero_mask(pred_rec, price_mat[:, sp["val_idx"]])
            ev_rec = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=pred_rec,
                weight_window_days=weight_window_days,
            )
            rec_fold_wrmsse.append(float(ev_rec["wrmsse"]))

        # Tối ưu lại hệ số ngành hàng đồng thuận khớp trực tiếp `consensus_w` (chỉ triển khai).
        blended_parts: dict[int, list[np.ndarray]] = {}
        for fp in canonical_all_pos:
            parts_fp: list[np.ndarray] = []
            for cmask in cat_masks:
                acc = np.zeros_like(agg_cands_per_fold[fp][0])
                for k in range(n_models):
                    wk = float(consensus_w[k])
                    if wk != 0.0:
                        acc += wk * np.asarray(
                            evaluator.agg_matrix
                            @ np.where(cmask[:, None], masked_cands_per_fold[fp][k], 0.0),
                            dtype=np.float64,
                        )
                parts_fp.append(acc)
            blended_parts[fp] = parts_fp

        def _obj_cons(scales: np.ndarray) -> float:
            tot = 0.0
            for fp in canonical_all_pos:
                agg_s = np.zeros_like(blended_parts[fp][0])
                for c_i in range(len(cat_labels)):
                    agg_s += scales[c_i] * blended_parts[fp][c_i]
                tot += _eval_agg_pred_wrmsse(agg_s, fold_contexts[fp])
            return tot / float(len(canonical_all_pos))

        ones = np.ones(len(cat_labels), dtype=np.float64)
        res_opt = minimize(
            _obj_cons,
            ones,
            method="L-BFGS-B",
            bounds=[(cal_lo, cal_hi)] * len(cat_labels),
        )
        full_scales = np.clip(res_opt.x, cal_lo, cal_hi)
        consensus_cat_scales = {c: float(full_scales[i]) for i, c in enumerate(cat_labels)}

    data["consensus_weights"] = {n: float(w) for n, w in zip(cand_names, consensus_w)}
    data["consensus_cat_scales"] = consensus_cat_scales
    data["in_sample_blend_wrmsse"] = float(in_sample_blend_wrmsse)
    data["bottom_up_lofo_wrmsse_mean"] = float(np.mean(bu_fold_wrmsse))
    data["bottom_up_lofo_wrmsse_std"] = float(np.std(bu_fold_wrmsse))
    data["bottom_up_fold_wrmsse"] = [float(v) for v in bu_fold_wrmsse]
    data["reconciliation_lofo_wrmsse_mean"] = float(np.mean(rec_fold_wrmsse))
    data["reconciliation_fold_wrmsse"] = [float(v) for v in rec_fold_wrmsse]
    e10_dep_sha = _compute_eval_dependent_sha256("E10", data)
    if e10_dep_sha is not None:
        data["eval_dependent_sha256"] = e10_dep_sha
    return True


def _rescore_l9_eval_dependent_fields(
    exp_id: str,
    data: dict[str, Any],
    *,
    meta_path: Path,
    base_e08_oof_path: Path | None,
    sales_val_df: pd.DataFrame | None,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
) -> bool:
    """PT02-L2-03: Tính lại điểm L9 thô (`l9_wrmsse_e12_raw`/`e13_raw`, `e08_sum`) khi đổi nhãn."""
    if base_e08_oof_path is None or not base_e08_oof_path.is_file() or sales_val_df is None:
        return False
    raw_p = _resolve_artifact_path(data.get("raw_oof_path"), meta_path.parent)
    if raw_p is None or not raw_p.is_file():
        return False
    try:
        raw_l9 = np.load(raw_p, allow_pickle=False).astype(np.float64)
        base_f64 = np.load(base_e08_oof_path, allow_pickle=False).astype(np.float64)
    except Exception:
        return False

    l9_meta, group_codes = _build_l9_metadata(sales_val_df)
    n_g = len(l9_meta)
    n_folds = len(fold_splits)
    horizon = len(fold_splits[0]["val_idx"])
    if raw_l9.shape != (n_folds, n_g, horizon) or base_f64.shape != (
        n_folds,
        sales_mat.shape[0],
        horizon,
    ):
        return False

    sales_l9, _, _ = _aggregate_l9_matrices(sales_mat, price_mat, group_codes, n_groups=n_g)
    sku_ids = (
        sales_val_df["id"].astype(str).tolist()
        if "id" in sales_val_df.columns
        else [f"sku_{i}" for i in range(len(sales_val_df))]
    )
    folds_l9_ctx: list[dict[str, Any]] = []
    val_indices: list[np.ndarray] = []
    for sp in fold_splits:
        tr_idx_arr = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx_arr = np.asarray(sp["val_idx"], dtype=np.int64)
        full_w_days = tr_idx_arr[-min(weight_window_days, len(tr_idx_arr)) :]
        group_weights, _ = _compute_l9_group_weights(
            sales_mat,
            price_mat,
            group_codes,
            n_g,
            full_w_days,
            fold_id=int(sp["fold"]),
            window_label="full_train_weights",
            sku_ids=sku_ids,
        )
        scales_g = compute_rmsse_denominators_2d(sales_l9[:, tr_idx_arr])
        val_indices.append(va_idx_arr)
        folds_l9_ctx.append(
            {
                "group_scales": scales_g,
                "group_weights": group_weights,
            }
        )
    ds_eval = {"folds": folds_l9_ctx, "val_indices": val_indices}

    base_l9 = np.stack(
        [
            np.vstack([base_f64[f, group_codes == g].sum(axis=0) for g in range(n_g)])
            for f in range(n_folds)
        ]
    )
    e08_l9_scores = score_l9_wrmsse(base_l9, sales_l9, ds_eval)
    raw_l9_scores = score_l9_wrmsse(raw_l9, sales_l9, ds_eval)

    data["l9_wrmsse_e08_sum"] = round(float(e08_l9_scores.mean()), 6)
    key_prefix = exp_id.lower()
    data[f"l9_wrmsse_{key_prefix}_raw"] = round(float(raw_l9_scores.mean()), 6)
    data[f"l9_fold_wrmsse_{key_prefix}_raw"] = [round(float(v), 6) for v in raw_l9_scores]
    l9_dep_sha = _compute_eval_dependent_sha256(exp_id, data)
    if l9_dep_sha is not None:
        data["eval_dependent_sha256"] = l9_dep_sha
    return True


def _rebuild_rescored_notes(exp_id: str, data: dict[str, Any]) -> str:
    """Tạo lại chuỗi `notes` sạch theo đúng điểm số mới sau khi chấm lại (tránh lưu số cũ)."""
    folds_fmt = [round(float(v), 4) for v in data.get("fold_wrmsse", [])]
    delta_val = data.get("delta_wrmsse")
    delta_str = f"{float(delta_val):+.4f}" if delta_val is not None else "n/a"
    cs_diag = data.get("cold_start_diagnostics")
    cs_tag = _format_cold_start_note_tag(cs_diag, prefix="; ", suffix="")

    if exp_id == "E10":
        cand_names = data.get("candidate_names", [])
        cons_w = data.get("consensus_weights", {})
        if isinstance(cons_w, dict):
            weights_str = ", ".join(
                f"{n}={float(cons_w.get(n, 0.0)):.3f}" for n in cand_names
            )
        else:
            weights_str = ", ".join(f"{n}={float(w):.3f}" for n, w in zip(cand_names, cons_w))
        rec_used = bool(data.get("reconciliation_applied", False))
        bu_mean = float(
            data.get("bottom_up_lofo_wrmsse_mean", data.get("val_wrmsse_mean", 0.0))
        )
        rec_mean = float(data.get("reconciliation_lofo_wrmsse_mean", bu_mean))
        in_sample = float(data.get("in_sample_blend_wrmsse", data.get("val_wrmsse_mean", 0.0)))
        rec_tag = (
            f"Cat-Scale Reconciliation KEPT (strict LOFO {bu_mean:.4f}->{rec_mean:.4f})"
            if rec_used
            else (
                f"Pure Bottom-Up KEPT (strict Cat-Scale Rec LOFO {rec_mean:.4f} "
                f"vs BU {bu_mean:.4f})"
            )
        )
        return (
            f"Strict Temporal OOF Blend (n_candidates={len(cand_names)}; {weights_str}); "
            f"{rec_tag}{cs_tag}; in_sample_wrmsse={in_sample:.4f}; "
            f"delta_vs_best_single={delta_str}; folds={folds_fmt}"
        )

    if exp_id == "E12":
        raw_s = float(data.get("l9_wrmsse_e12_raw", 0.0))
        e08_s = float(data.get("l9_wrmsse_e08_sum", 0.0))
        lams = data.get("nested_lofo_lambdas_e08", [])
        clip_b = data.get("clip_bounds", [])
        return (
            f"L9 LightGBM Tweedie (raw L9 WRMSSE={raw_s:.4f} vs E08-sum={e08_s:.4f}); "
            f"Nested LOFO lambdas={lams}; clip={clip_b}; "
            f"delta_vs_ref={delta_str}{cs_tag}; folds={folds_fmt}"
        )

    if exp_id == "E13":
        raw_s = float(data.get("l9_wrmsse_e13_raw", 0.0))
        e08_s = float(data.get("l9_wrmsse_e08_sum", 0.0))
        gpu_name = data.get("gpu_name", "cpu")
        param_count = data.get("param_count", 0)
        peak_vram = float(data.get("peak_vram_mb", 0.0))
        lams = data.get("nested_lofo_lambdas_e08", [])
        clip_b = data.get("clip_bounds", [])
        return (
            f"PyTorch MLP+EntityEmb L9 ({gpu_name}, params={param_count}, "
            f"vram={peak_vram:.1f}MB, raw L9 WRMSSE={raw_s:.4f} vs E08-sum={e08_s:.4f}); "
            f"Nested LOFO lambdas={lams}; clip={clip_b}; "
            f"delta_vs_ref={delta_str}{cs_tag}; folds={folds_fmt}"
        )

    # Với các mô hình đơn (E01..E09, E11, E11-DIR): cập nhật `folds=[...]`, `delta_vs_ref=...`
    # và `cold_start_max_ratio=...` (nếu có) khớp định dạng chạy sạch.
    old_notes = str(data.get("notes", ""))
    if " | refreshed: " in old_notes:
        old_notes = old_notes.split(" | refreshed: ", 1)[0]
    import re

    old_notes = re.sub(r"folds=\[[^\]]*\]", f"folds={folds_fmt}", old_notes)
    if delta_val is not None:
        old_notes = re.sub(
            r"delta_vs_ref=[+-]?\d+(?:\.\d+)?", f"delta_vs_ref={delta_str}", old_notes
        )
    if exp_id in {"E11", "E11-DIR"}:
        if exp_id == "E11-DIR":
            dir_prefix = _format_dir_note_prefix(data.get("dir_diagnostics"))
            if dir_prefix:
                dir_pat = r"DIR_pass=[^,]*,\s*ratio_5col=[^,]*,\s*ratio_3col=[^,]*,\s*"
                if re.search(dir_pat, old_notes):
                    old_notes = re.sub(
                        dir_pat,
                        dir_prefix,
                        old_notes,
                    )
                elif "delta_vs_ref=" in old_notes:
                    old_notes = old_notes.replace("delta_vs_ref=", f"{dir_prefix}delta_vs_ref=", 1)
                elif "folds=" in old_notes:
                    old_notes = old_notes.replace("folds=", f"{dir_prefix}folds=", 1)
        cs_note_new = _format_cold_start_note_tag(cs_diag, prefix="", suffix=", ")
        if cs_note_new:
            if re.search(r"cold_start_max_ratio=[^,]*,\s*", old_notes):
                old_notes = re.sub(
                    r"cold_start_max_ratio=[^,]*,\s*", cs_note_new, old_notes
                )
            elif "folds=" in old_notes:
                old_notes = old_notes.replace("folds=", f"{cs_note_new}folds=", 1)
        else:
            old_notes = re.sub(r"cold_start_max_ratio=[^,]*,\s*", "", old_notes)
    if not old_notes:
        old_notes = f"delta_vs_ref={delta_str}; folds={folds_fmt}"
    return old_notes


def _evaluate_satisficing_for_meta(
    data: Mapping[str, Any],
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    """Đánh giá lại `satisficing` trong bộ nhớ từ metadata đối chiếu ngưỡng hiện hành."""
    metrics: dict[str, Any] = {}
    rt_hint = (
        str(data.get("runtime_status", "")).strip().lower()
        if data.get("runtime_status") is not None
        else ""
    )
    rt_status_invalid = rt_hint == "invalid" or (
        bool(rt_hint) and rt_hint not in _VALID_RESOURCE_STATUS_STRINGS
    )
    if "train_time_sec" in data:
        raw_rt = data["train_time_sec"]
        if raw_rt is None:
            metrics["train_time_sec"] = None
            if data.get("runtime_status") is not None:
                metrics["runtime_status"] = data["runtime_status"]
        else:
            parsed_rt = _parse_valid_nonneg_float(raw_rt)
            if parsed_rt is None or rt_status_invalid:
                metrics["train_time_sec"] = (
                    float("nan") if (parsed_rt is not None and rt_status_invalid) else raw_rt
                )
                if data.get("runtime_status") is not None:
                    metrics["runtime_status"] = data["runtime_status"]
            elif rt_hint in _UNMEASURED_RESOURCE_HINTS:
                metrics["train_time_sec"] = None
                metrics["runtime_status"] = data["runtime_status"]
            else:
                metrics["train_time_sec"] = raw_rt
                if data.get("runtime_status") is not None:
                    metrics["runtime_status"] = data["runtime_status"]
    elif rt_status_invalid:
        metrics["train_time_sec"] = float("nan")
        metrics["runtime_status"] = data.get("runtime_status")
    elif rt_hint in _UNMEASURED_RESOURCE_HINTS:
        metrics["train_time_sec"] = None
        metrics["runtime_status"] = data.get("runtime_status")

    rm_hint = (
        str(data.get("ram_status", "")).strip().lower()
        if data.get("ram_status") is not None
        else ""
    )
    rm_status_invalid = rm_hint == "invalid" or (
        bool(rm_hint) and rm_hint not in _VALID_RESOURCE_STATUS_STRINGS
    )
    if "peak_ram_mb" in data:
        raw_rm = data["peak_ram_mb"]
        if raw_rm is None:
            metrics["peak_ram_mb"] = None
            if data.get("ram_status") is not None:
                metrics["ram_status"] = data["ram_status"]
        else:
            parsed_rm = _parse_valid_pos_float(raw_rm)
            if parsed_rm is None or rm_status_invalid:
                metrics["peak_ram_mb"] = (
                    float("nan") if (parsed_rm is not None and rm_status_invalid) else raw_rm
                )
                if data.get("ram_status") is not None:
                    metrics["ram_status"] = data["ram_status"]
            elif rm_hint in _UNMEASURED_RESOURCE_HINTS:
                metrics["peak_ram_mb"] = None
                metrics["ram_status"] = data["ram_status"]
            else:
                metrics["peak_ram_mb"] = raw_rm
                if data.get("ram_status") is not None:
                    metrics["ram_status"] = data["ram_status"]
    elif rm_status_invalid:
        metrics["peak_ram_mb"] = float("nan")
        metrics["ram_status"] = data.get("ram_status")
    elif rm_hint in _UNMEASURED_RESOURCE_HINTS:
        metrics["peak_ram_mb"] = None
        metrics["ram_status"] = data["ram_status"]

    if "min_pred" in data:
        metrics["min_pred"] = data["min_pred"]
    if "all_preds_finite" in data:
        metrics["all_preds_finite"] = data["all_preds_finite"]
    if "p95_latency_ms" in data:
        metrics["p95_latency_ms"] = data["p95_latency_ms"]
    if "latency_status" in data:
        metrics["latency_status"] = data["latency_status"]

    return check_satisficing_metrics(metrics=metrics, thresholds=thresholds)


def _compute_model_eligibility(
    exp_id: str,
    data: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    *,
    cold_start_eval: Mapping[str, Any] | None = None,
    models_dir: Path | None = None,
    n_folds: int | None = None,
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    shared_prep_time_sec: float | None = None,
    shared_prep_peak_ram_mb: float | None = None,
    shared_prep_ram_status: str | None = None,
) -> dict[str, Any]:
    """Tính `model_eligibility` 4 tầng (`ELIGIBLE`/`PROVISIONAL_UNMEASURED`/`INELIGIBLE`)."""
    sat = _evaluate_satisficing_for_meta(data, thresholds)
    sat_statuses = sat.get("statuses") or {}

    pred_validity_status = str(sat_statuses.get("pred_validity", CheckStatus.NOT_MEASURED.value))

    if exp_id in {"E00", "E01"} or data.get("structural_zero_version") == "disabled":
        sz_status = CheckStatus.NOT_APPLICABLE.value
    else:
        audit = data.get("oof_release_zero_audit")
        if isinstance(audit, Mapping) and isinstance(audit.get("compliant"), (bool, np.bool_)):
            sz_status = (
                CheckStatus.PASS.value if bool(audit["compliant"]) else CheckStatus.FAIL.value
            )
        else:
            sz_status = CheckStatus.NOT_MEASURED.value

    max_time_val = _parse_valid_nonneg_float(thresholds.get("max_train_time_sec"))
    max_ram_val = _parse_valid_pos_float(thresholds.get("max_ram_mb"))
    dep_check = _resolve_participating_dependencies(
        exp_id,
        data,
        ancestor_metas=ancestor_metas,
        expected_n_folds=n_folds,
    )
    dep_invalid = dep_check["dep_status"] == CheckStatus.INVALID.value

    rb: Any = data.get("runtime_breakdown")
    if ancestor_metas is not None or shared_prep_time_sec is not None:
        rb = compute_experiment_runtime_breakdown(
            exp_id,
            data,
            ancestor_metas,
            shared_prep_time_sec=shared_prep_time_sec,
            shared_prep_warm=(shared_prep_time_sec is not None),
            expected_n_folds=n_folds,
        )
    ram_b: Any = data.get("ram_breakdown")
    if (
        ancestor_metas is not None
        or shared_prep_peak_ram_mb is not None
        or shared_prep_ram_status is not None
    ):
        ram_b = compute_experiment_ram_breakdown(
            exp_id,
            data,
            ancestor_metas,
            shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
            shared_prep_ram_status=shared_prep_ram_status,
            expected_n_folds=n_folds,
        )

    def _parse_bd_ancestors(bd: Mapping[str, Any]) -> tuple[list[str] | None, bool]:
        if (
            "participating_cv_ancestors" not in bd
            or bd.get("participating_cv_ancestors") is None
        ):
            return None, False
        raw = bd.get("participating_cv_ancestors")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
            return None, True
        items: list[str] = []
        for x in raw:
            if not isinstance(x, str):
                return items, True
            sx = x.strip()
            if not sx or sx in {"E00", str(exp_id)}:
                return items, True
            items.append(sx)
        if len(set(items)) != len(items):
            return items, True
        return items, False

    rb_anc: list[str] | None = None
    rb_anc_invalid = False
    if isinstance(rb, Mapping):
        rb_anc, rb_anc_invalid = _parse_bd_ancestors(rb)

    ram_anc: list[str] | None = None
    ram_anc_invalid = False
    if isinstance(ram_b, Mapping):
        ram_anc, ram_anc_invalid = _parse_bd_ancestors(ram_b)

    cross_anc_mismatch = (
        isinstance(rb, Mapping)
        and isinstance(ram_b, Mapping)
        and not rb_anc_invalid
        and not ram_anc_invalid
        and rb_anc is not None
        and ram_anc is not None
        and set(rb_anc) != set(ram_anc)
    )

    # --- Runtime gate (R01, R03, R07, A1): thống nhất mọi ứng viên E01..E13 ---
    rt_hint = (
        str(data.get("runtime_status", "")).strip().lower()
        if data.get("runtime_status") is not None
        else ""
    )
    has_obs_step_rt_data = (
        "observed_step_runtime_sec" in data
        and data.get("observed_step_runtime_sec") is not None
    )
    obs_step_rt_data = (
        _parse_valid_nonneg_float(data.get("observed_step_runtime_sec"))
        if has_obs_step_rt_data
        else None
    )
    obs_step_rt_data_invalid = has_obs_step_rt_data and obs_step_rt_data is None
    step_rt_sat_status = str(sat_statuses.get("runtime", CheckStatus.NOT_MEASURED.value))
    if step_rt_sat_status == CheckStatus.INVALID.value or obs_step_rt_data_invalid:
        runtime_status = CheckStatus.INVALID.value
    elif max_time_val is None:
        runtime_status = (
            CheckStatus.INVALID.value if dep_invalid else step_rt_sat_status
        )
    else:
        if isinstance(rb, Mapping):
            rb_numeric_invalid = False
            if rb_anc_invalid:
                rb_numeric_invalid = True
            for fld in (
                "measured_step_wall_clock_sec",
                "observed_step_wall_clock_sec",
                "shared_prep_time_sec",
                "required_oof_io_runtime_sec",
                "cv_reproduction_runtime_sec",
                "observed_cv_runtime_sec",
            ):
                if fld in rb and rb.get(fld) is not None:
                    if _parse_valid_nonneg_float(rb.get(fld)) is None:
                        rb_numeric_invalid = True
                        break
            rb_st = (
                str(rb.get("runtime_status")).strip().lower()
                if rb.get("runtime_status") is not None
                else ""
            )
            rb_dep_invalid = (
                dep_invalid or rb.get("dependency_status") == CheckStatus.INVALID.value
            )
            if rb_st and rb_st not in _VALID_RESOURCE_STATUS_STRINGS:
                rb_numeric_invalid = True
            elif rb_st == "invalid" and not rb_dep_invalid:
                rb_numeric_invalid = True
            if (
                "required_oof_io_runtime_sec" in data
                and data.get("required_oof_io_runtime_sec") is not None
            ):
                if _parse_valid_nonneg_float(data.get("required_oof_io_runtime_sec")) is None:
                    rb_numeric_invalid = True

            step_rt_data = (
                _parse_valid_nonneg_float(data.get("train_time_sec"))
                if (
                    data.get("train_time_sec") is not None
                    and rt_hint not in _UNMEASURED_RESOURCE_HINTS
                )
                else None
            )
            rb_step = _parse_valid_nonneg_float(rb.get("measured_step_wall_clock_sec"))
            rb_obs_step = _parse_valid_nonneg_float(rb.get("observed_step_wall_clock_sec"))
            rb_prep_raw = _parse_valid_nonneg_float(rb.get("shared_prep_time_sec"))
            rb_prep = rb_prep_raw
            rb_io = _parse_valid_nonneg_float(rb.get("required_oof_io_runtime_sec"))
            top_io = _parse_valid_nonneg_float(data.get("required_oof_io_runtime_sec"))
            eff_io_candidates = [v for v in (rb_io, top_io) if v is not None]
            eff_io_rt = max(eff_io_candidates) if eff_io_candidates else None
            rb_cv = _parse_valid_nonneg_float(rb.get("cv_reproduction_runtime_sec"))
            rb_obs = _parse_valid_nonneg_float(rb.get("observed_cv_runtime_sec"))

            missing_step_rt = step_rt_data is None and rb_step is None
            stale_or_incomplete = False
            rt_anc_mismatch = False
            rt_prep_invalid_flag = (
                exp_id != "E00"
                and (
                    rb.get("prep_valid") is False
                    or (
                        isinstance(rb.get("prep_valid"), np.bool_)
                        and not bool(rb.get("prep_valid"))
                    )
                )
            )
            if rt_prep_invalid_flag:
                stale_or_incomplete = True
                rb_prep = None
            if exp_id in {"E10", "E12", "E13"}:
                if not rb_anc:
                    stale_or_incomplete = True
                    rt_anc_mismatch = True
                elif (
                    dep_check["dep_status"] == "ok"
                    and set(rb_anc) != set(dep_check["participating_cv_ancestors"])
                ):
                    stale_or_incomplete = True
                    rt_anc_mismatch = True
            else:
                if rb_anc:
                    stale_or_incomplete = True
                    rt_anc_mismatch = True
            if cross_anc_mismatch:
                stale_or_incomplete = True
                rt_anc_mismatch = True
            if (
                step_rt_data is not None
                and rb_step is not None
                and abs(step_rt_data - rb_step) > 1e-9
            ):
                stale_or_incomplete = True
            if (
                "train_time_sec" in data
                and data.get("train_time_sec") is None
                and rb_step is not None
            ):
                stale_or_incomplete = True
            if exp_id != "E00" and rb_prep is None and rb_cv is not None:
                stale_or_incomplete = True
            if exp_id in {"E10", "E12", "E13"}:
                has_top_io = "required_oof_io_runtime_sec" in data
                has_rb_io = "required_oof_io_runtime_sec" in rb
                io_rt_missing = (
                    (not has_top_io and not has_rb_io)
                    or (has_top_io and data.get("required_oof_io_runtime_sec") is None)
                    or (has_rb_io and rb.get("required_oof_io_runtime_sec") is None)
                )
                if io_rt_missing:
                    stale_or_incomplete = True
            if rb_cv is not None:
                eff_step = step_rt_data if step_rt_data is not None else (rb_step or 0.0)
                min_expected = eff_step + (rb_prep or 0.0) + (eff_io_rt or 0.0)
                if rb_cv + 1e-9 < min_expected:
                    stale_or_incomplete = True

            obs_rt_candidates = [
                v
                for v in (
                    rb_obs,
                    rb_cv,
                    step_rt_data,
                    rb_step,
                    obs_step_rt_data,
                    rb_obs_step,
                    rb_prep_raw,
                    eff_io_rt,
                )
                if v is not None
            ]
            if (stale_or_incomplete or missing_step_rt or rb_dep_invalid) and (
                step_rt_data is not None
                or rb_step is not None
                or obs_step_rt_data is not None
                or rb_obs_step is not None
                or rb_prep_raw is not None
                or eff_io_rt is not None
            ):
                eff_obs_step = max(
                    [
                        v
                        for v in (step_rt_data, rb_step, obs_step_rt_data, rb_obs_step)
                        if v is not None
                    ],
                    default=0.0,
                )
                obs_rt_candidates.append(
                    eff_obs_step + (rb_prep_raw or 0.0) + (eff_io_rt or 0.0)
                )
            obs_max_rt = max(obs_rt_candidates) if obs_rt_candidates else None

            if rb_numeric_invalid:
                runtime_status = CheckStatus.INVALID.value
            elif rb_dep_invalid:
                if obs_max_rt is not None and obs_max_rt > max_time_val:
                    runtime_status = CheckStatus.FAIL.value
                else:
                    runtime_status = CheckStatus.INVALID.value
            elif obs_max_rt is not None and obs_max_rt > max_time_val:
                runtime_status = CheckStatus.FAIL.value
            elif stale_or_incomplete or missing_step_rt:
                if (
                    not missing_step_rt
                    and not rt_anc_mismatch
                    and not rt_prep_invalid_flag
                    and exp_id not in {"E10", "E12", "E13"}
                    and (exp_id == "E00" or rb_prep is not None)
                    and step_rt_data is not None
                    and rt_hint not in _UNMEASURED_RESOURCE_HINTS
                    and rb_st not in _UNMEASURED_RESOURCE_HINTS
                ):
                    recomputed_rt = step_rt_data + (rb_prep or 0.0) + (eff_io_rt or 0.0)
                    runtime_status = (
                        CheckStatus.PASS.value
                        if recomputed_rt <= max_time_val
                        else CheckStatus.FAIL.value
                    )
                else:
                    runtime_status = CheckStatus.NOT_MEASURED.value
            elif (
                rt_hint in _UNMEASURED_RESOURCE_HINTS
                or rb_st in _UNMEASURED_RESOURCE_HINTS
                or rb_cv is None
                or (exp_id != "E00" and rb_prep is None)
            ):
                runtime_status = CheckStatus.NOT_MEASURED.value
            else:
                runtime_status = (
                    CheckStatus.PASS.value
                    if rb_cv <= max_time_val
                    else CheckStatus.FAIL.value
                )
        else:
            obs_no_rb_cands = [
                v
                for v in (
                    _parse_valid_nonneg_float(data.get("train_time_sec"))
                    if (
                        data.get("train_time_sec") is not None
                        and rt_hint not in _UNMEASURED_RESOURCE_HINTS
                        and rt_hint != "invalid"
                    )
                    else None,
                    obs_step_rt_data,
                )
                if v is not None
            ]
            obs_max_rt_no_rb = max(obs_no_rb_cands) if obs_no_rb_cands else None
            if dep_invalid:
                if (
                    step_rt_sat_status == CheckStatus.FAIL.value
                    or (obs_max_rt_no_rb is not None and obs_max_rt_no_rb > max_time_val)
                ):
                    runtime_status = CheckStatus.FAIL.value
                else:
                    runtime_status = CheckStatus.INVALID.value
            elif exp_id == "E00":
                if (
                    step_rt_sat_status != CheckStatus.FAIL.value
                    and obs_max_rt_no_rb is not None
                    and obs_max_rt_no_rb > max_time_val
                ):
                    runtime_status = CheckStatus.FAIL.value
                else:
                    runtime_status = step_rt_sat_status
            elif (
                step_rt_sat_status == CheckStatus.FAIL.value
                or (obs_max_rt_no_rb is not None and obs_max_rt_no_rb > max_time_val)
            ):
                runtime_status = CheckStatus.FAIL.value
            else:
                runtime_status = CheckStatus.NOT_MEASURED.value

    # --- RAM gate (R06, R07, A4): không fallback step-only khi thiếu chuỗi ---
    rm_hint = (
        str(data.get("ram_status", "")).strip().lower()
        if data.get("ram_status") is not None
        else ""
    )
    has_obs_step_ram_data = (
        "observed_step_peak_ram_mb" in data
        and data.get("observed_step_peak_ram_mb") is not None
    )
    obs_step_ram_data = (
        _parse_valid_pos_float(data.get("observed_step_peak_ram_mb"))
        if has_obs_step_ram_data
        else None
    )
    obs_step_ram_data_invalid = has_obs_step_ram_data and obs_step_ram_data is None
    step_ram_sat_status = str(sat_statuses.get("ram", CheckStatus.NOT_MEASURED.value))
    if step_ram_sat_status == CheckStatus.INVALID.value or obs_step_ram_data_invalid:
        ram_status = CheckStatus.INVALID.value
    elif max_ram_val is None:
        ram_status = (
            CheckStatus.INVALID.value if dep_invalid else step_ram_sat_status
        )
    else:
        if isinstance(ram_b, Mapping):
            ram_b_numeric_invalid = False
            if ram_anc_invalid:
                ram_b_numeric_invalid = True
            for fld in (
                "step_peak_ram_mb",
                "observed_step_peak_ram_mb",
                "shared_prep_peak_ram_mb",
                "required_oof_io_peak_ram_mb",
                "cv_reproduction_peak_ram_mb",
                "observed_cv_peak_ram_mb",
            ):
                if fld in ram_b and ram_b.get(fld) is not None:
                    if _parse_valid_pos_float(ram_b.get(fld)) is None:
                        ram_b_numeric_invalid = True
                        break
            ram_b_st = (
                str(ram_b.get("ram_status")).strip().lower()
                if ram_b.get("ram_status") is not None
                else ""
            )
            ram_dep_invalid = (
                dep_invalid or ram_b.get("dependency_status") == CheckStatus.INVALID.value
            )
            if ram_b_st and ram_b_st not in _VALID_RESOURCE_STATUS_STRINGS:
                ram_b_numeric_invalid = True
            elif ram_b_st == "invalid" and not ram_dep_invalid:
                ram_b_numeric_invalid = True

            if (
                "required_oof_io_peak_ram_mb" in data
                and data.get("required_oof_io_peak_ram_mb") is not None
            ):
                if _parse_valid_pos_float(data.get("required_oof_io_peak_ram_mb")) is None:
                    ram_b_numeric_invalid = True
            for io_src in (data, ram_b):
                if (
                    "required_oof_io_ram_status" in io_src
                    and io_src.get("required_oof_io_ram_status") is not None
                ):
                    io_st_l = str(io_src.get("required_oof_io_ram_status")).strip().lower()
                    if io_st_l == "invalid" or (
                        io_st_l
                        and io_st_l not in _VALID_RESOURCE_STATUS_STRINGS
                        and not (
                            exp_id not in {"E10", "E12", "E13"} and io_st_l == "not_required"
                        )
                    ):
                        ram_b_numeric_invalid = True
                        break

            step_ram_data = (
                _parse_valid_pos_float(data.get("peak_ram_mb"))
                if (
                    data.get("peak_ram_mb") is not None
                    and rm_hint not in _UNMEASURED_RESOURCE_HINTS
                )
                else None
            )
            rb_ram_step = _parse_valid_pos_float(ram_b.get("step_peak_ram_mb"))
            rb_obs_step_ram = _parse_valid_pos_float(
                ram_b.get("observed_step_peak_ram_mb")
            )
            rb_ram_prep_raw = _parse_valid_pos_float(ram_b.get("shared_prep_peak_ram_mb"))
            rb_ram_prep = rb_ram_prep_raw
            stale_ram = False
            if (
                exp_id != "E00"
                and "shared_prep_ram_status" in ram_b
                and ram_b.get("shared_prep_ram_status") is not None
            ):
                prep_ram_st_l = str(ram_b.get("shared_prep_ram_status")).strip().lower()
                if prep_ram_st_l == "invalid" or (
                    prep_ram_st_l
                    and prep_ram_st_l not in _VALID_RESOURCE_STATUS_STRINGS
                ):
                    ram_b_numeric_invalid = True
                elif prep_ram_st_l in _UNMEASURED_RESOURCE_HINTS:
                    rb_ram_prep = None
                    stale_ram = True
            rb_ram_io_hint = (
                str(ram_b.get("required_oof_io_ram_status")).strip().lower()
                if ram_b.get("required_oof_io_ram_status") is not None
                else ""
            )
            top_ram_io_hint = (
                str(data.get("required_oof_io_ram_status")).strip().lower()
                if data.get("required_oof_io_ram_status") is not None
                else ""
            )
            rb_ram_io = (
                _parse_valid_pos_float(ram_b.get("required_oof_io_peak_ram_mb"))
                if rb_ram_io_hint not in _UNMEASURED_RESOURCE_HINTS
                else None
            )
            top_ram_io = (
                _parse_valid_pos_float(data.get("required_oof_io_peak_ram_mb"))
                if top_ram_io_hint not in _UNMEASURED_RESOURCE_HINTS
                else None
            )
            eff_ram_io_candidates = [v for v in (rb_ram_io, top_ram_io) if v is not None]
            eff_ram_io = max(eff_ram_io_candidates) if eff_ram_io_candidates else None
            rb_ram_cv = _parse_valid_pos_float(ram_b.get("cv_reproduction_peak_ram_mb"))
            rb_ram_obs = _parse_valid_pos_float(ram_b.get("observed_cv_peak_ram_mb"))

            missing_step_ram = step_ram_data is None and rb_ram_step is None
            ram_anc_mismatch = False
            if exp_id in {"E10", "E12", "E13"}:
                if not ram_anc:
                    stale_ram = True
                    ram_anc_mismatch = True
                elif (
                    dep_check["dep_status"] == "ok"
                    and set(ram_anc) != set(dep_check["participating_cv_ancestors"])
                ):
                    stale_ram = True
                    ram_anc_mismatch = True
            else:
                if ram_anc:
                    stale_ram = True
                    ram_anc_mismatch = True
            if cross_anc_mismatch:
                stale_ram = True
                ram_anc_mismatch = True
            if (
                step_ram_data is not None
                and rb_ram_step is not None
                and abs(step_ram_data - rb_ram_step) > 1e-9
            ):
                stale_ram = True
            if (
                "peak_ram_mb" in data
                and data.get("peak_ram_mb") is None
                and rb_ram_step is not None
            ):
                stale_ram = True
            if exp_id != "E00" and rb_ram_prep is None and rb_ram_cv is not None:
                stale_ram = True
            if exp_id in {"E10", "E12", "E13"}:
                has_top_io_ram = (
                    "required_oof_io_peak_ram_mb" in data
                    or "required_oof_io_ram_status" in data
                )
                has_rb_io_ram = (
                    "required_oof_io_peak_ram_mb" in ram_b
                    or "required_oof_io_ram_status" in ram_b
                )
                top_io_ram_missing = has_top_io_ram and (
                    top_ram_io is None or top_ram_io_hint in _UNMEASURED_RESOURCE_HINTS
                )
                rb_io_ram_missing = has_rb_io_ram and (
                    rb_ram_io is None or rb_ram_io_hint in _UNMEASURED_RESOURCE_HINTS
                )
                io_ram_missing = (
                    (not has_top_io_ram and not has_rb_io_ram)
                    or top_io_ram_missing
                    or rb_io_ram_missing
                )
                if io_ram_missing:
                    stale_ram = True
            if rb_ram_cv is not None:
                min_ram_expected = max(
                    [
                        v
                        for v in (step_ram_data, rb_ram_step, rb_ram_prep, eff_ram_io)
                        if v is not None
                    ],
                    default=0.0,
                )
                if rb_ram_cv + 1e-9 < min_ram_expected:
                    stale_ram = True

            obs_ram_candidates = [
                v
                for v in (
                    rb_ram_obs,
                    rb_ram_cv,
                    step_ram_data,
                    rb_ram_step,
                    obs_step_ram_data,
                    rb_obs_step_ram,
                    rb_ram_prep_raw,
                    eff_ram_io,
                )
                if v is not None
            ]
            obs_max_ram = max(obs_ram_candidates) if obs_ram_candidates else None

            if ram_b_numeric_invalid:
                ram_status = CheckStatus.INVALID.value
            elif ram_dep_invalid:
                if obs_max_ram is not None and obs_max_ram > max_ram_val:
                    ram_status = CheckStatus.FAIL.value
                else:
                    ram_status = CheckStatus.INVALID.value
            elif obs_max_ram is not None and obs_max_ram > max_ram_val:
                ram_status = CheckStatus.FAIL.value
            elif stale_ram or missing_step_ram:
                if (
                    not missing_step_ram
                    and not ram_anc_mismatch
                    and exp_id not in {"E10", "E12", "E13"}
                    and (exp_id == "E00" or rb_ram_prep is not None)
                    and step_ram_data is not None
                    and rm_hint not in _UNMEASURED_RESOURCE_HINTS
                    and ram_b_st not in _UNMEASURED_RESOURCE_HINTS
                ):
                    recomputed_ram = max(
                        [
                            v
                            for v in (step_ram_data, rb_ram_prep, eff_ram_io)
                            if v is not None
                        ]
                    )
                    ram_status = (
                        CheckStatus.PASS.value
                        if recomputed_ram <= max_ram_val
                        else CheckStatus.FAIL.value
                    )
                else:
                    ram_status = CheckStatus.NOT_MEASURED.value
            elif (
                rm_hint in _UNMEASURED_RESOURCE_HINTS
                or ram_b_st in _UNMEASURED_RESOURCE_HINTS
                or rb_ram_cv is None
                or (exp_id != "E00" and rb_ram_prep is None)
            ):
                ram_status = CheckStatus.NOT_MEASURED.value
            else:
                ram_status = (
                    CheckStatus.PASS.value
                    if rb_ram_cv <= max_ram_val
                    else CheckStatus.FAIL.value
                )
        else:
            obs_ram_no_rb_cands = [
                v
                for v in (
                    _parse_valid_pos_float(data.get("peak_ram_mb"))
                    if (
                        data.get("peak_ram_mb") is not None
                        and rm_hint not in _UNMEASURED_RESOURCE_HINTS
                        and rm_hint != "invalid"
                    )
                    else None,
                    obs_step_ram_data,
                )
                if v is not None
            ]
            obs_max_ram_no_rb = max(obs_ram_no_rb_cands) if obs_ram_no_rb_cands else None
            if dep_invalid:
                if (
                    step_ram_sat_status == CheckStatus.FAIL.value
                    or (obs_max_ram_no_rb is not None and obs_max_ram_no_rb > max_ram_val)
                ):
                    ram_status = CheckStatus.FAIL.value
                else:
                    ram_status = CheckStatus.INVALID.value
            elif exp_id == "E00":
                if (
                    step_ram_sat_status != CheckStatus.FAIL.value
                    and obs_max_ram_no_rb is not None
                    and obs_max_ram_no_rb > max_ram_val
                ):
                    ram_status = CheckStatus.FAIL.value
                else:
                    ram_status = step_ram_sat_status
            elif (
                step_ram_sat_status == CheckStatus.FAIL.value
                or (obs_max_ram_no_rb is not None and obs_max_ram_no_rb > max_ram_val)
            ):
                ram_status = CheckStatus.FAIL.value
            else:
                ram_status = CheckStatus.NOT_MEASURED.value

    _, cs_max_ratio, cs_cfg_ok = _resolve_cold_start_config(thresholds)
    if cold_start_eval is not None:
        cs_src: Mapping[str, Any] | None = cold_start_eval
        cs_source_label = "oof_in_memory"
    elif models_dir is None:
        raw_cs_meta = data.get("cold_start_diagnostics")
        cs_src = raw_cs_meta if isinstance(raw_cs_meta, Mapping) else None
        cs_source_label = (
            "meta_cold_start_diagnostics" if cs_src is not None else "unavailable"
        )
    else:
        cs_src = None
        cs_source_label = "unavailable"
    valid_check_statuses = {s.value for s in CheckStatus}
    if not cs_cfg_ok:
        cs_status = CheckStatus.INVALID.value
    elif isinstance(cs_src, Mapping):
        raw_cs_st = cs_src.get("cold_start_status")
        if raw_cs_st in valid_check_statuses:
            cs_status = str(raw_cs_st)
        else:
            r_map = cs_src.get("cold_recent_ratio_per_fold") or {}
            u_map = cs_src.get("unseen_in_train_ratio_per_fold") or {}
            all_vals = list(r_map.values()) + list(u_map.values())
            has_nonfinite = any(
                v is not None
                and (isinstance(v, (bool, np.bool_)) or not math.isfinite(float(v)))
                for v in all_vals
            )
            if has_nonfinite:
                cs_status = CheckStatus.INVALID.value
            elif cs_src.get("cold_start_ok") is True:
                cs_status = CheckStatus.PASS.value
            elif cs_src.get("cold_start_ok") is False:
                cs_status = CheckStatus.FAIL.value
            else:
                cs_status = CheckStatus.INVALID.value

        r_rec = cs_src.get("max_cold_recent_ratio")
        r_uns = cs_src.get("max_unseen_in_train_ratio")
        for rv in (r_rec, r_uns):
            if rv is not None:
                if (
                    isinstance(rv, (bool, np.bool_))
                    or not isinstance(rv, (int, float, np.number))
                    or not math.isfinite(float(rv))
                    or float(rv) < 0.0
                ):
                    cs_status = CheckStatus.INVALID.value
                    break
        if cs_status == CheckStatus.PASS.value:
            for rv in (r_rec, r_uns):
                if rv is not None and float(rv) > cs_max_ratio:
                    cs_status = CheckStatus.FAIL.value
                    break
    else:
        cs_status = CheckStatus.NOT_MEASURED.value

    if models_dir is not None:
        oof_p = _resolve_artifact_path(data.get("oof_path"), models_dir)
        oof_valid = oof_p is not None and oof_p.is_file() and oof_p.stat().st_size > 0
    else:
        oof_valid = (
            isinstance(data.get("oof_path"), (str, Path))
            and bool(str(data.get("oof_path")).strip())
        )

    raw_mf = data.get("model_files")
    save_models_flag = data.get("save_models")
    if exp_id == "E00":
        serving_artifact_mode = "oof_only"
        artifact_status = CheckStatus.PASS.value if oof_valid else CheckStatus.FAIL.value
    elif exp_id == "E10":
        has_weights = (
            isinstance(data.get("consensus_weights"), Mapping)
            and len(data.get("consensus_weights") or {}) > 0
        )
        serving_artifact_mode = "ensemble_weights" if has_weights else "oof_only"
        mf_ok = raw_mf in (None, [])
        artifact_status = (
            CheckStatus.PASS.value if (oof_valid and mf_ok) else CheckStatus.FAIL.value
        )
    elif save_models_flag is False:
        serving_artifact_mode = "oof_only"
        mf_ok = raw_mf in (None, [])
        artifact_status = (
            CheckStatus.PASS.value if (oof_valid and mf_ok) else CheckStatus.FAIL.value
        )
    else:
        mf_valid = isinstance(raw_mf, (list, tuple)) and len(raw_mf) > 0
        if mf_valid and n_folds is not None:
            mf_valid = len(raw_mf) == int(n_folds)
        if mf_valid and models_dir is not None:
            for mf in raw_mf:
                if not isinstance(mf, (str, Path)):
                    mf_valid = False
                    break
                rmf = _resolve_artifact_path(mf, models_dir)
                if rmf is None or not rmf.is_file() or rmf.stat().st_size <= 0:
                    mf_valid = False
                    break
        if oof_valid and mf_valid:
            serving_artifact_mode = "deployable_checkpoints"
            artifact_status = CheckStatus.PASS.value
        else:
            serving_artifact_mode = "oof_only" if oof_valid else "invalid"
            artifact_status = CheckStatus.FAIL.value

    statuses = {
        "pred_validity": pred_validity_status,
        "structural_zero": sz_status,
        "ram": ram_status,
        "runtime": runtime_status,
        "cold_start": cs_status,
        "artifact_contract": artifact_status,
    }
    status_vals = list(statuses.values())
    if any(
        st in {CheckStatus.FAIL.value, CheckStatus.INVALID.value, CheckStatus.NO_SAMPLES.value}
        for st in status_vals
    ):
        eligibility = "INELIGIBLE"
    elif any(st == CheckStatus.NOT_MEASURED.value for st in status_vals):
        eligibility = "PROVISIONAL_UNMEASURED"
    else:
        eligibility = "ELIGIBLE"

    sat_effective = dict(sat)
    sat_statuses_eff = dict(sat_effective.get("statuses") or {})
    sat_statuses_eff["runtime"] = runtime_status
    sat_statuses_eff["ram"] = ram_status
    sat_effective["statuses"] = sat_statuses_eff
    sat_effective["train_time_ok"] = runtime_status == CheckStatus.PASS.value
    sat_effective["ram_ok"] = ram_status == CheckStatus.PASS.value
    eff_vals = list(sat_statuses_eff.values())
    if any(v == CheckStatus.INVALID.value for v in eff_vals):
        sat_effective["overall_status"] = CheckStatus.INVALID.value
    elif any(v == CheckStatus.FAIL.value for v in eff_vals):
        sat_effective["overall_status"] = CheckStatus.FAIL.value
    elif any(v == CheckStatus.NO_SAMPLES.value for v in eff_vals):
        sat_effective["overall_status"] = CheckStatus.NO_SAMPLES.value
    elif any(v == CheckStatus.NOT_MEASURED.value for v in eff_vals):
        sat_effective["overall_status"] = CheckStatus.NOT_MEASURED.value
    else:
        sat_effective["overall_status"] = CheckStatus.PASS.value
    sat_effective["all_passed"] = (
        sat_effective["overall_status"] == CheckStatus.PASS.value
    )

    out: dict[str, Any] = {
        "model_eligibility": eligibility,
        "statuses": statuses,
        "serving_artifact_mode": serving_artifact_mode,
        "satisficing": sat_effective,
        "cold_start_source": cs_source_label,
    }
    if isinstance(cs_src, Mapping):
        out["cold_start_summary"] = {
            "cold_start_status": cs_status,
            "max_cold_recent_ratio": cs_src.get("max_cold_recent_ratio"),
            "max_unseen_in_train_ratio": cs_src.get("max_unseen_in_train_ratio"),
            "cold_start_ok": cs_src.get("cold_start_ok"),
        }
    return out


def _load_and_verify_candidate_oof_for_eligibility(
    data: Mapping[str, Any],
    *,
    expected_shape: tuple[int, ...],
    models_dir: Path | None,
) -> tuple[str, np.ndarray | None, str | None, str]:
    """Nạp và xác thực SHA-256 + tính hợp lệ mảng OOF ứng viên từ đĩa trước khi đánh giá."""
    raw_oof_path = data.get("oof_path")
    has_oof_path = isinstance(raw_oof_path, (str, Path)) and bool(str(raw_oof_path).strip())
    if models_dir is not None:
        oof_p = _resolve_artifact_path(raw_oof_path, models_dir)
    elif has_oof_path:
        oof_p = Path(raw_oof_path)
    else:
        oof_p = None

    if oof_p is None:
        return (
            "invalid",
            None,
            None,
            ("candidate_oof_invalid_path" if has_oof_path else "candidate_oof_path_missing"),
        )
    if not oof_p.is_file():
        return "invalid", None, None, "candidate_oof_file_missing"

    stored_sha = data.get("oof_sha256")
    if not _is_valid_sha256_hex(stored_sha):
        return "invalid", None, None, "candidate_oof_sha_missing_or_invalid"
    try:
        actual_sha = compute_file_sha256(oof_p)
    except OSError:
        return "invalid", None, None, "candidate_oof_unreadable"
    if actual_sha != stored_sha:
        return "invalid", None, None, "candidate_oof_sha_mismatch"

    try:
        loaded_arr = np.load(oof_p, allow_pickle=False)
    except Exception:
        return "invalid", None, None, "candidate_oof_load_failed"
    ok_l, _ = validate_oof_array(
        loaded_arr,
        expected_shape=expected_shape,
        require_non_negative=True,
    )
    if not ok_l:
        return "invalid", None, None, "candidate_oof_array_invalid"
    return "ok", loaded_arr, actual_sha, "ok"


def _assess_experiment_eligibility(
    exp_id: str,
    data: dict[str, Any],
    thresholds: Mapping[str, Any],
    *,
    baseline_oof: np.ndarray | None = None,
    sales_mat: np.ndarray | None = None,
    price_mat: np.ndarray | None = None,
    day_wm_yr_wk: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    models_dir: Path | None = None,
    ancestor_metas: Mapping[str, Mapping[str, Any]] | None = None,
    shared_prep_time_sec: float | None = None,
    shared_prep_peak_ram_mb: float | None = None,
    shared_prep_ram_status: str | None = None,
    verified_e00: Mapping[str, Any] | None = None,
    verified_oof_arr: np.ndarray | None = None,
    verified_cold_start_eval: Mapping[str, Any] | None = None,
    cold_start_eval_ctx_sha256: str | None = None,
    evaluator: M5HierarchyMatrixEvaluator | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Đánh giá `satisficing`, cold-start xác thực từ OOF (A3: không tin mù JSON lưu đĩa)."""
    cs_recent_weeks, cs_max_ratio, cs_cfg_ok = _resolve_cold_start_config(thresholds)
    cold_start_eval: dict[str, Any] | None = None

    def _strip_stale_cs_from_meta() -> None:
        had_cs = "cold_start_diagnostics" in data
        data.pop("cold_start_diagnostics", None)
        if exp_id in _COLD_START_DIAG_EXP_IDS and (
            had_cs or "cold_start_max_ratio=" in str(data.get("notes", ""))
        ):
            data["notes"] = _rebuild_rescored_notes(exp_id, data)

    def _sync_cs_to_meta(cs_auth: dict[str, Any]) -> None:
        if exp_id in _COLD_START_DIAG_EXP_IDS:
            existing_cs = data.get("cold_start_diagnostics")
            if (
                not isinstance(existing_cs, Mapping)
                or hash_canonical_json(dict(existing_cs)) != hash_canonical_json(cs_auth)
            ):
                data["cold_start_diagnostics"] = cs_auth
                data["notes"] = _rebuild_rescored_notes(exp_id, data)
        else:
            data.pop("cold_start_diagnostics", None)

    def _verified_cs_matches(
        cs_cand: Mapping[str, Any] | None,
        *,
        e00_art_ref: Mapping[str, Any] | None,
    ) -> bool:
        if not isinstance(cs_cand, Mapping):
            return False
        rw_cand = cs_cand.get("recent_weeks_threshold", cs_cand.get("recent_weeks"))
        if isinstance(rw_cand, (bool, np.bool_)) or rw_cand != cs_recent_weeks:
            return False
        raw_mr = cs_cand.get("max_allowed_ratio")
        if raw_mr is None or isinstance(raw_mr, (bool, np.bool_)):
            return False
        try:
            if abs(float(raw_mr) - cs_max_ratio) > 1e-12:
                return False
        except (TypeError, ValueError):
            return False
        if cs_cand.get("cold_start_protocol_version") != COLD_START_PROTOCOL_VERSION:
            return False
        if cs_cand.get("candidate_exp_id") != str(exp_id):
            return False
        eff_cs_ctx = cold_start_eval_ctx_sha256
        if (
            eff_cs_ctx is None
            and sales_mat is not None
            and price_mat is not None
            and day_wm_yr_wk is not None
            and fold_splits is not None
        ):
            e00_meta_ref = (
                e00_art_ref.get("meta") if isinstance(e00_art_ref, Mapping) else None
            )
            eff_sku_sha = (
                evaluator.sku_order_sha256 if evaluator is not None else None
            ) or (
                e00_meta_ref.get("sku_order_sha256")
                if isinstance(e00_meta_ref, Mapping)
                else None
            )
            eff_hier_sha = (
                evaluator.hierarchy_sha256 if evaluator is not None else None
            ) or (
                e00_meta_ref.get("hierarchy_sha256")
                if isinstance(e00_meta_ref, Mapping)
                else None
            )
            eff_cs_ctx = _compute_cold_start_eval_context_sha256(
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_wm_yr_wk=day_wm_yr_wk,
                fold_splits=fold_splits,
                sku_order_sha256=eff_sku_sha,
                hierarchy_sha256=eff_hier_sha,
                e00_eval_context_sha256=(
                    e00_art_ref.get("eval_context_sha256")
                    if isinstance(e00_art_ref, Mapping)
                    else None
                ),
                seasonality=(
                    e00_art_ref.get("seasonality")
                    if isinstance(e00_art_ref, Mapping)
                    else None
                ),
                recent_weeks=cs_recent_weeks,
                max_ratio=cs_max_ratio,
            )
        if (
            eff_cs_ctx is not None
            and cs_cand.get("cold_start_eval_context_sha256") != eff_cs_ctx
        ):
            return False
        cand_sha_meta = data.get("oof_sha256")
        if (
            not _is_valid_sha256_hex(cand_sha_meta)
            or cs_cand.get("candidate_oof_sha256") != cand_sha_meta
        ):
            return False
        data_eval_ctx_sha = data.get("eval_context_sha256")
        if (
            data_eval_ctx_sha is not None
            and cs_cand.get("eval_context_sha256") != data_eval_ctx_sha
        ):
            return False
        if isinstance(e00_art_ref, Mapping):
            if cs_cand.get("e00_oof_sha256") != e00_art_ref.get("oof_sha256"):
                return False
            if cs_cand.get("e00_meta_sha256") != e00_art_ref.get("meta_sha256"):
                return False
            if cs_cand.get("e00_fit_context_sha256") != e00_art_ref.get(
                "fit_context_sha256"
            ):
                return False
            if cs_cand.get("seasonality") != e00_art_ref.get("seasonality"):
                return False
        if baseline_oof is not None:
            if not isinstance(e00_art_ref, Mapping):
                return False
            e00_ref_arr = e00_art_ref.get("oof_arr")
            if not isinstance(e00_ref_arr, np.ndarray):
                return False
            if baseline_oof is not e00_ref_arr and not (
                isinstance(baseline_oof, np.ndarray)
                and baseline_oof.dtype == e00_ref_arr.dtype
                and baseline_oof.shape == e00_ref_arr.shape
                and np.array_equal(baseline_oof, e00_ref_arr)
            ):
                return False
        stored_dsha = cs_cand.get("diagnostics_sha256")
        if not _is_valid_sha256_hex(stored_dsha):
            return False
        return stored_dsha == _compute_cold_start_diagnostics_sha256(cs_cand)

    eff_e00_art: Mapping[str, Any] | None = verified_e00
    if (
        eff_e00_art is None
        and baseline_oof is None
        and models_dir is not None
        and sales_mat is not None
        and price_mat is not None
        and day_wm_yr_wk is not None
        and fold_splits is not None
    ):
        eff_e00_art = _resolve_verified_e00_artifact(
            models_dir,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            cfg=cfg,
        )

    if not cs_cfg_ok:
        _strip_stale_cs_from_meta()
        cold_start_eval = {
            "cold_start_status": CheckStatus.INVALID.value,
            "cold_start_ok": False,
            "reason": "invalid_cold_start_thresholds",
        }
    elif eff_e00_art is not None:
        e00_status = eff_e00_art.get("status")
        if e00_status == "invalid":
            _strip_stale_cs_from_meta()
            cold_start_eval = {
                "cold_start_status": CheckStatus.INVALID.value,
                "cold_start_ok": False,
                "reason": str(eff_e00_art.get("reason", "invalid_e00")),
            }
        elif e00_status != "ok" or day_wm_yr_wk is None:
            _strip_stale_cs_from_meta()
            cold_start_eval = None
        else:
            eff_base_oof = eff_e00_art.get("oof_arr") if baseline_oof is None else baseline_oof
            if baseline_oof is not None:
                ok_b_eff, _ = validate_oof_array(baseline_oof, require_non_negative=True)
                if not ok_b_eff:
                    _strip_stale_cs_from_meta()
                    cold_start_eval = {
                        "cold_start_status": CheckStatus.INVALID.value,
                        "cold_start_ok": False,
                        "reason": "invalid_baseline_oof",
                    }
                    eff_base_oof = None
            if cold_start_eval is not None:
                pass
            elif (
                eff_base_oof is None
                or sales_mat is None
                or price_mat is None
                or fold_splits is None
            ):
                _strip_stale_cs_from_meta()
                cold_start_eval = None
            elif _verified_cs_matches(verified_cold_start_eval, e00_art_ref=eff_e00_art):
                cold_start_eval = dict(verified_cold_start_eval)  # type: ignore[arg-type]
                _sync_cs_to_meta(cold_start_eval)
            else:
                oof_arr_use: np.ndarray | None = None
                actual_cand_sha: str | None = None
                cand_err_reason: str | None = None
                if verified_oof_arr is not None:
                    ok_v, _ = validate_oof_array(
                        verified_oof_arr,
                        expected_shape=eff_base_oof.shape,
                        require_non_negative=True,
                    )
                    if ok_v:
                        oof_arr_use = verified_oof_arr
                        actual_cand_sha = (
                            str(data.get("oof_sha256"))
                            if _is_valid_sha256_hex(data.get("oof_sha256"))
                            else None
                        )
                    else:
                        cand_err_reason = "invalid_verified_candidate_oof"
                else:
                    c_st, c_arr, c_sha, c_reason = (
                        _load_and_verify_candidate_oof_for_eligibility(
                            data,
                            expected_shape=eff_base_oof.shape,
                            models_dir=models_dir,
                        )
                    )
                    if c_st == "ok" and c_arr is not None:
                        oof_arr_use = c_arr
                        actual_cand_sha = c_sha
                    else:
                        cand_err_reason = c_reason

                if oof_arr_use is not None:
                    cs_raw = evaluate_cold_start_bound(
                        oof_preds=oof_arr_use,
                        baseline_oof=eff_base_oof,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        day_wm_yr_wk=day_wm_yr_wk,
                        fold_splits=list(fold_splits),
                        recent_weeks=cs_recent_weeks,
                        max_ratio=cs_max_ratio,
                    )
                    cand_sha = actual_cand_sha or (
                        str(data.get("oof_sha256"))
                        if _is_valid_sha256_hex(data.get("oof_sha256"))
                        else None
                    )
                    cold_start_eval = _attach_cold_start_provenance(
                        cs_raw,
                        exp_id=exp_id,
                        e00_art=eff_e00_art,
                        candidate_oof_sha256=cand_sha,
                        eval_context_sha256=data.get("eval_context_sha256"),
                        cold_start_eval_ctx_sha256=cold_start_eval_ctx_sha256,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        day_wm_yr_wk=day_wm_yr_wk,
                        fold_splits=fold_splits,
                        sku_order_sha256=(
                            evaluator.sku_order_sha256 if evaluator is not None else None
                        ),
                        hierarchy_sha256=(
                            evaluator.hierarchy_sha256 if evaluator is not None else None
                        ),
                        recent_weeks=cs_recent_weeks,
                        max_ratio=cs_max_ratio,
                    )
                    _sync_cs_to_meta(cold_start_eval)
                else:
                    _strip_stale_cs_from_meta()
                    cold_start_eval = {
                        "cold_start_status": CheckStatus.INVALID.value,
                        "cold_start_ok": False,
                        "reason": str(cand_err_reason or "candidate_oof_verification_failed"),
                    }
    elif baseline_oof is not None:
        ok_b, _ = validate_oof_array(baseline_oof, require_non_negative=True)
        if not ok_b:
            _strip_stale_cs_from_meta()
            cold_start_eval = {
                "cold_start_status": CheckStatus.INVALID.value,
                "cold_start_ok": False,
                "reason": "invalid_baseline_oof",
            }
        elif (
            day_wm_yr_wk is None
            or sales_mat is None
            or price_mat is None
            or fold_splits is None
        ):
            _strip_stale_cs_from_meta()
            cold_start_eval = None
        else:
            oof_arr_use = None
            actual_cand_sha = None
            cand_err_reason = None
            if verified_oof_arr is not None:
                ok_v, _ = validate_oof_array(
                    verified_oof_arr,
                    expected_shape=baseline_oof.shape,
                    require_non_negative=True,
                )
                if ok_v:
                    oof_arr_use = verified_oof_arr
                    actual_cand_sha = (
                        str(data.get("oof_sha256"))
                        if _is_valid_sha256_hex(data.get("oof_sha256"))
                        else None
                    )
                else:
                    cand_err_reason = "invalid_verified_candidate_oof"
            else:
                c_st, c_arr, c_sha, c_reason = (
                    _load_and_verify_candidate_oof_for_eligibility(
                        data,
                        expected_shape=baseline_oof.shape,
                        models_dir=models_dir,
                    )
                )
                if c_st == "ok" and c_arr is not None:
                    oof_arr_use = c_arr
                    actual_cand_sha = c_sha
                else:
                    cand_err_reason = c_reason

            if oof_arr_use is not None:
                cs_raw = evaluate_cold_start_bound(
                    oof_preds=oof_arr_use,
                    baseline_oof=baseline_oof,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=list(fold_splits),
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                cand_sha = actual_cand_sha or (
                    str(data.get("oof_sha256"))
                    if _is_valid_sha256_hex(data.get("oof_sha256"))
                    else None
                )
                cold_start_eval = _attach_cold_start_provenance(
                    cs_raw,
                    exp_id=exp_id,
                    e00_art=None,
                    candidate_oof_sha256=cand_sha,
                    eval_context_sha256=data.get("eval_context_sha256"),
                    cold_start_eval_ctx_sha256=cold_start_eval_ctx_sha256,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    day_wm_yr_wk=day_wm_yr_wk,
                    fold_splits=fold_splits,
                    sku_order_sha256=(
                        evaluator.sku_order_sha256 if evaluator is not None else None
                    ),
                    hierarchy_sha256=(
                        evaluator.hierarchy_sha256 if evaluator is not None else None
                    ),
                    recent_weeks=cs_recent_weeks,
                    max_ratio=cs_max_ratio,
                )
                _sync_cs_to_meta(cold_start_eval)
            else:
                _strip_stale_cs_from_meta()
                cold_start_eval = {
                    "cold_start_status": CheckStatus.INVALID.value,
                    "cold_start_ok": False,
                    "reason": str(cand_err_reason or "candidate_oof_verification_failed"),
                }
    else:
        _strip_stale_cs_from_meta()
        cold_start_eval = None

    if exp_id not in _COLD_START_DIAG_EXP_IDS:
        data.pop("cold_start_diagnostics", None)

    elig = _compute_model_eligibility(
        exp_id,
        data,
        thresholds,
        cold_start_eval=cold_start_eval,
        models_dir=models_dir,
        n_folds=(len(fold_splits) if fold_splits is not None else None),
        ancestor_metas=ancestor_metas,
        shared_prep_time_sec=shared_prep_time_sec,
        shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
        shared_prep_ram_status=shared_prep_ram_status,
    )
    data["satisficing"] = elig["satisficing"]
    data["model_eligibility"] = elig["model_eligibility"]
    data["eligibility_details"] = {
        k: v for k, v in elig.items() if k != "satisficing"
    }
    return elig


def _try_load_cached_meta(
    meta_path: Path,
    *,
    expected_metric_version: str = WRMSSE_METRIC_VERSION,
    expected_cv_protocol_version: str = TEMPORAL_CV_PROTOCOL_VERSION,
    price_mat: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    require_release_zero_compliance: bool = False,
    require_reconciliation_version: bool = False,
    require_cv_protocol_version: bool = False,
    require_ensemble_selection_version: bool = False,
    require_l9_weight_window_version: bool = False,
    require_oof_fingerprint: bool = True,
    require_fallback_oof_fingerprint: bool = False,
    expected_input_fingerprints: dict[str, str] | None = None,
    expected_candidate_names: Sequence[str] | None = None,
    require_raw_oof_fingerprint: bool = False,
    require_optuna_study: bool = False,
    expected_save_models: bool | None = None,
    require_artifact_contract: bool = False,
    expected_exp_id: str | None = None,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_selection_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    evaluator: M5HierarchyMatrixEvaluator | None = None,
    sales_mat: np.ndarray | None = None,
    weight_window_days: int = M5_FORECAST_HORIZON,
    rescore_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Đọc lại kết quả thí nghiệm đã lưu nếu phiên bản, ngữ cảnh, schema & SHA-256 OOF khớp."""
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    # PT02-L1-11: Kiểm tra schema, định danh và tính hợp lệ/nhất quán điểm trước mọi thao tác.
    n_folds_expected = len(fold_splits) if fold_splits is not None else None
    meta_ok, _ = validate_experiment_metadata(
        data,
        expected_exp_id=expected_exp_id,
        expected_model_name=expected_model_name,
        n_folds=n_folds_expected,
    )
    if not meta_ok:
        return None

    # Chặn dùng lại kết quả cũ thiếu hoặc khác phiên bản công thức WRMSSE.
    if data.get("metric_version") != expected_metric_version:
        return None

    if (
        require_cv_protocol_version
        and data.get("cv_protocol_version") != expected_cv_protocol_version
    ):
        return None

    if (
        require_artifact_contract
        and data.get("cache_artifact_contract_version") != CACHE_ARTIFACT_CONTRACT_VERSION
    ):
        return None

    if (
        require_ensemble_selection_version
        and data.get("ensemble_selection_version") != ENSEMBLE_SELECTION_VERSION
    ):
        return None

    if (
        require_l9_weight_window_version
        and data.get("l9_weight_window_version") != L9_WEIGHT_WINDOW_VERSION
    ):
        return None

    # PT02-L2-02: Xác minh phiên bản khóa và fingerprint ngữ cảnh fit + selection.
    if expected_fit_context_sha256 is not None:
        if data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
            return None
        if data.get("fit_context_sha256") != expected_fit_context_sha256:
            return None
    if expected_selection_context_sha256 is not None:
        if data.get("selection_context_sha256") != expected_selection_context_sha256:
            return None

    feat_spec = data.get("feature_spec") or {}
    need_sz_check = bool(
        require_release_zero_compliance or feat_spec.get("filter_structural_zeros")
    )
    if need_sz_check and data.get("structural_zero_version") != STRUCTURAL_ZERO_RULE_VERSION:
        return None

    if (
        require_reconciliation_version
        and data.get("reconciliation_version") != RECONCILIATION_VERSION
    ):
        return None

    oof_p = _resolve_artifact_path(data.get("oof_path"), meta_path.parent)
    if oof_p is None:
        return None

    # Kiểm tra tính toàn vẹn nội dung OOF đầu ra bằng SHA-256 (theo từng khối 1 MB).
    stored_oof_sha = data.get("oof_sha256")
    if require_oof_fingerprint and not _is_valid_sha256_hex(stored_oof_sha):
        return None
    actual_oof_sha: str | None = None
    if stored_oof_sha is not None:
        if not _is_valid_sha256_hex(stored_oof_sha):
            return None
        try:
            actual_oof_sha = compute_file_sha256(oof_p)
        except OSError:
            return None
        if actual_oof_sha != stored_oof_sha:
            return None

    # Kiểm tra SHA-256 và tính hợp lệ của fallback OOF (nếu metadata có khai báo hoặc bắt buộc).
    stored_fb_sha = data.get("fallback_oof_sha256")
    has_fb_key = "fallback_oof_path" in data
    if require_fallback_oof_fingerprint or stored_fb_sha is not None or has_fb_key:
        fb_p = _resolve_artifact_path(data.get("fallback_oof_path"), meta_path.parent)
        if fb_p is None:
            return None
        if not _is_valid_sha256_hex(stored_fb_sha):
            return None
        try:
            if compute_file_sha256(fb_p) != stored_fb_sha:
                return None
        except OSError:
            return None
        try:
            fb_arr = np.load(fb_p, allow_pickle=False)
        except Exception:
            return None
        fb_ok, _ = validate_oof_array(fb_arr, require_non_negative=True)
        if not fb_ok:
            return None

    # Kiểm tra SHA-256 và tính hợp lệ của raw L9 OOF (E12, E13 hoặc nếu metadata khai báo).
    stored_raw_sha = data.get("raw_oof_sha256")
    has_raw_key = "raw_oof_path" in data
    if require_raw_oof_fingerprint or stored_raw_sha is not None or has_raw_key:
        raw_p = _resolve_artifact_path(data.get("raw_oof_path"), meta_path.parent)
        if raw_p is None:
            return None
        if not _is_valid_sha256_hex(stored_raw_sha):
            return None
        try:
            if compute_file_sha256(raw_p) != stored_raw_sha:
                return None
        except OSError:
            return None
        try:
            raw_arr = np.load(raw_p, allow_pickle=False)
        except Exception:
            return None
        raw_ok, _ = validate_oof_array(raw_arr, require_non_negative=True)
        if not raw_ok:
            return None

    # Kiểm tra model_files & model_files_sha256 theo kỳ vọng save_models / thực tế trên đĩa.
    raw_model_files = data.get("model_files")
    if expected_save_models is True:
        if data.get("save_models") is not True:
            return None
    elif expected_save_models is False:
        if data.get("save_models") not in (None, False):
            return None
        if raw_model_files not in (None, []):
            return None
        if data.get("model_files_sha256") not in (None, []):
            return None

    require_models_now = (
        data.get("save_models") is True
        or expected_save_models is True
        or (
            raw_model_files is not None
            and (not isinstance(raw_model_files, list) or len(raw_model_files) > 0)
        )
    )
    if require_models_now:
        if not isinstance(raw_model_files, list):
            return None
        if fold_splits is not None:
            if len(raw_model_files) != len(fold_splits):
                return None
        elif len(raw_model_files) == 0:
            return None
        resolved_mfs: list[Path] = []
        for mf in raw_model_files:
            if not isinstance(mf, (str, Path)):
                return None
            rmf = _resolve_artifact_path(mf, meta_path.parent)
            if rmf is None or not rmf.is_file() or rmf.stat().st_size <= 0:
                return None
            resolved_mfs.append(rmf)
        bind_exp_id = str(expected_exp_id or data.get("exp_id") or "").strip() or None
        bind_ok, _ = _validate_model_files_binding(
            raw_model_files,
            resolved_mfs,
            exp_id=bind_exp_id,
            fold_splits=fold_splits,
        )
        if not bind_ok:
            return None
        stored_mf_shas = data.get("model_files_sha256")
        if not isinstance(stored_mf_shas, list) or len(stored_mf_shas) != len(resolved_mfs):
            return None
        for rmf, s_sha in zip(resolved_mfs, stored_mf_shas):
            if not _is_valid_sha256_hex(s_sha):
                return None
            try:
                if compute_file_sha256(rmf) != s_sha:
                    return None
            except OSError:
                return None
    elif data.get("model_files_sha256") not in (None, []):
        return None

    # Kiểm tra optuna_study_path (JSON dict hợp lệ) & optuna_study_sha256.
    has_study_key = "optuna_study_path" in data
    raw_study_path = data.get("optuna_study_path")
    if raw_study_path is not None and not isinstance(raw_study_path, (str, Path)):
        return None
    stored_study_sha = data.get("optuna_study_sha256")
    has_nonempty_study = (
        isinstance(raw_study_path, (str, Path)) and bool(str(raw_study_path).strip())
    )
    if require_optuna_study and not has_nonempty_study:
        return None
    if (
        has_nonempty_study
        or stored_study_sha is not None
        or (has_study_key and raw_study_path is not None)
    ):
        if not has_nonempty_study:
            return None
        study_p = _resolve_artifact_path(raw_study_path, meta_path.parent)
        if study_p is None or not study_p.is_file():
            return None
        try:
            with study_p.open("r", encoding="utf-8") as fh:
                study_obj = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(study_obj, dict):
            return None
        if not _is_valid_sha256_hex(stored_study_sha):
            return None
        try:
            if compute_file_sha256(study_p) != stored_study_sha:
                return None
        except OSError:
            return None

    # Kiểm tra fingerprint các OOF đầu vào phụ thuộc (vd. E08 -> E10/E12/E13, các ứng viên E10).
    if expected_input_fingerprints is not None:
        stored_inputs = data.get("input_oof_fingerprints")
        if not isinstance(stored_inputs, dict):
            return None
        if set(stored_inputs.keys()) != set(expected_input_fingerprints.keys()):
            return None
        for dep_key, expected_sha in expected_input_fingerprints.items():
            stored_dep_sha = stored_inputs.get(dep_key)
            if not _is_valid_sha256_hex(stored_dep_sha) or stored_dep_sha != expected_sha:
                return None

    # Kiểm tra danh sách ứng viên thực tế của ensemble (E10).
    if expected_candidate_names is not None:
        stored_cands = data.get("candidate_names")
        if not isinstance(stored_cands, list) or list(stored_cands) != list(
            expected_candidate_names
        ):
            return None

    # Kiểm tra tính toàn vẹn OOF (hữu hạn, không âm, kích thước và tuân thủ structural zeros).
    try:
        oof_arr = np.load(oof_p, allow_pickle=False)
    except Exception:
        return None
    expected_shape: tuple[int, int, int] | None = None
    if price_mat is not None and fold_splits is not None and len(fold_splits) > 0:
        expected_shape = (len(fold_splits), int(price_mat.shape[0]), len(fold_splits[0]["val_idx"]))
    oof_ok, _ = validate_oof_array(
        oof_arr,
        expected_shape=expected_shape,
        require_non_negative=True,
    )
    if not oof_ok:
        return None
    if price_mat is not None and fold_splits is not None:
        try:
            audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
        except ValueError:
            return None
        if need_sz_check and not audit["compliant"]:
            return None
        data["oof_release_zero_audit"] = audit

    # Luôn tính lại `min_pred`, `oof_mean` và `all_preds_finite` từ mảng OOF đã xác thực SHA-256
    # (không tin mù quáng các giá trị có thể đã bị sửa trong JSON).
    data["min_pred"] = float(np.min(oof_arr))
    data["oof_mean"] = float(np.mean(oof_arr))
    data["all_preds_finite"] = bool(np.isfinite(oof_arr).all())
    if isinstance(rescore_context, dict):
        rescore_context["_loaded_oof_arr"] = oof_arr

    # PT02-L2-03 & PT02-L2-04: Luôn xác minh điểm lưu trong metadata khớp với OOF đã xác thực.
    # Khi `eval_context_sha256` thay đổi HOẶC điểm lưu trong metadata lệch OOF thật, tính lại
    # đầy đủ điểm fold, 12 cấp, tham số triển khai E10, điểm L9 thô E12/E13, cold-start & ghi chú;
    # chỉ cập nhật `eval_context_sha256` sau khi mọi tính toán đều thành công.
    eval_rescored = False
    eval_ctx_changed = (
        expected_eval_context_sha256 is not None
        and data.get("eval_context_sha256") != expected_eval_context_sha256
    )
    if (
        evaluator is not None
        and sales_mat is not None
        and price_mat is not None
        and fold_splits is not None
    ):
        actual_fold_scores: list[float] = []
        actual_level_scores: dict[int, dict[int, float]] = {}
        for f_pos, sp in enumerate(fold_splits):
            ev = evaluator.evaluate_fold(
                train_sales_2d=sales_mat[:, sp["train_idx"]],
                train_prices_2d=price_mat[:, sp["train_idx"]],
                val_true_2d=sales_mat[:, sp["val_idx"]],
                val_pred_2d=oof_arr[f_pos].astype(np.float64),
                weight_window_days=weight_window_days,
            )
            actual_fold_scores.append(float(ev["wrmsse"]))
            actual_level_scores[int(sp["fold"])] = ev["level_wrmsse"]
        actual_mean = float(np.mean(actual_fold_scores))
        actual_std = float(np.std(actual_fold_scores))

        exp_key = str(expected_exp_id or data.get("exp_id", ""))
        stored_folds = data.get("fold_wrmsse")
        score_mismatch = (
            not isinstance(stored_folds, list)
            or len(stored_folds) != len(actual_fold_scores)
            or any(
                not _score_value_matches(sf, af)
                for sf, af in zip(stored_folds, actual_fold_scores)
            )
            or not _score_value_matches(data.get("val_wrmsse_mean"), actual_mean)
            or not _score_value_matches(data.get("val_wrmsse_std"), actual_std)
            or _level_wrmsse_mismatch(data.get("fold_level_wrmsse"), actual_level_scores)
            or _eval_dependent_fields_mismatch(exp_key, data, len(fold_splits))
        )
        if eval_ctx_changed or score_mismatch:
            rc = rescore_context or {}
            if exp_key == "E10":
                ok_e10 = _rescore_e10_eval_dependent_fields(
                    data,
                    oof_arr=oof_arr,
                    candidate_oof_paths=rc.get("candidate_oof_paths"),
                    sales_val_df=rc.get("sales_val_df"),
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    evaluator=evaluator,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                    cfg=rc.get("cfg"),
                )
                if not ok_e10:
                    return None
            elif exp_key in {"E12", "E13"}:
                ok_l9 = _rescore_l9_eval_dependent_fields(
                    exp_key,
                    data,
                    meta_path=meta_path,
                    base_e08_oof_path=rc.get("base_e08_oof_path"),
                    sales_val_df=rc.get("sales_val_df"),
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                )
                if not ok_l9:
                    return None

            if expected_eval_context_sha256 is not None:
                data["eval_context_sha256"] = expected_eval_context_sha256
            rc_cfg = rc.get("cfg")
            rc_thresholds = (
                rc_cfg.get("satisficing_thresholds")
                if isinstance(rc_cfg, Mapping)
                else None
            )
            _rescore_cold_start_if_available(
                exp_key,
                data,
                oof_arr,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                day_wm_yr_wk=rc.get("day_wm_yr_wk"),
                models_dir=rc.get("models_dir", meta_path.parent),
                evaluator=evaluator,
                cfg=rc_cfg,
                thresholds=rc_thresholds,
                verified_e00=rc.get("verified_e00"),
                weight_window_days=weight_window_days,
            )
            if isinstance(rescore_context, dict) and isinstance(
                data.get("cold_start_diagnostics"), Mapping
            ):
                rescore_context["_verified_cs_diag"] = dict(data["cold_start_diagnostics"])
            data["fold_wrmsse"] = actual_fold_scores
            data["fold_level_wrmsse"] = actual_level_scores
            data["val_wrmsse_mean"] = actual_mean
            data["val_wrmsse_std"] = actual_std
            data["notes"] = _rebuild_rescored_notes(exp_key, data)
            if (
                "train_time_sec" in data
                or "peak_ram_mb" in data
                or isinstance(data.get("runtime_breakdown"), Mapping)
                or isinstance(data.get("ram_breakdown"), Mapping)
            ):
                data["resource_metrics_origin"] = "preserved_from_original_fit"
                if isinstance(data.get("runtime_breakdown"), dict):
                    data["runtime_breakdown"]["resource_metrics_origin"] = (
                        "preserved_from_original_fit"
                    )
                if isinstance(data.get("ram_breakdown"), dict):
                    data["ram_breakdown"]["resource_metrics_origin"] = (
                        "preserved_from_original_fit"
                    )
            eval_rescored = True
        else:
            rc = rescore_context or {}
            if exp_key not in _COLD_START_DIAG_EXP_IDS:
                if "cold_start_diagnostics" in data:
                    data.pop("cold_start_diagnostics", None)
                    data["notes"] = _rebuild_rescored_notes(exp_key, data)
                    eval_rescored = True
            else:
                day_wk = rc.get("day_wm_yr_wk")
                m_dir = rc.get("models_dir", meta_path.parent)
                rc_cfg = rc.get("cfg")
                rc_thresholds = (
                    rc_cfg.get("satisficing_thresholds")
                    if isinstance(rc_cfg, Mapping)
                    else None
                )
                e00_art = rc.get("verified_e00")
                if e00_art is None and day_wk is not None and m_dir is not None:
                    e00_art = _resolve_verified_e00_artifact(
                        m_dir,
                        evaluator=evaluator,
                        sales_mat=sales_mat,
                        price_mat=price_mat,
                        fold_splits=fold_splits,
                        cfg=rc_cfg,
                        weight_window_days=weight_window_days,
                    )
                if e00_art is not None:
                    if e00_art.get("status") != "ok" or day_wk is None:
                        had_cs_key = "cold_start_diagnostics" in data
                        data.pop("cold_start_diagnostics", None)
                        if had_cs_key or "cold_start_max_ratio=" in str(data.get("notes", "")):
                            data["notes"] = _rebuild_rescored_notes(exp_key, data)
                            eval_rescored = True
                    elif (
                        e00_art.get("oof_arr") is not None
                        and e00_art["oof_arr"].shape == oof_arr.shape
                    ):
                        cs_rw, cs_mr, cs_ok = _resolve_cold_start_config(rc_thresholds)
                        if cs_ok:
                            cs_raw = evaluate_cold_start_bound(
                                oof_preds=oof_arr,
                                baseline_oof=e00_art["oof_arr"],
                                sales_mat=sales_mat,
                                price_mat=price_mat,
                                day_wm_yr_wk=day_wk,
                                fold_splits=fold_splits,
                                recent_weeks=cs_rw,
                                max_ratio=cs_mr,
                            )
                            cand_sha_use = actual_oof_sha or data.get("oof_sha256")
                            cs_auth = _attach_cold_start_provenance(
                                cs_raw,
                                exp_id=exp_key,
                                e00_art=e00_art,
                                candidate_oof_sha256=cand_sha_use,
                                eval_context_sha256=data.get("eval_context_sha256"),
                                sales_mat=sales_mat,
                                price_mat=price_mat,
                                day_wm_yr_wk=day_wk,
                                fold_splits=fold_splits,
                                sku_order_sha256=evaluator.sku_order_sha256,
                                hierarchy_sha256=evaluator.hierarchy_sha256,
                                recent_weeks=cs_rw,
                                max_ratio=cs_mr,
                            )
                            existing_cs = data.get("cold_start_diagnostics")
                            if (
                                not isinstance(existing_cs, Mapping)
                                or hash_canonical_json(dict(existing_cs))
                                != hash_canonical_json(cs_auth)
                            ):
                                data["cold_start_diagnostics"] = cs_auth
                                data["notes"] = _rebuild_rescored_notes(exp_key, data)
                                eval_rescored = True
                            if isinstance(rescore_context, dict):
                                rescore_context["_verified_cs_diag"] = cs_auth
                elif day_wk is None:
                    had_cs_key = "cold_start_diagnostics" in data
                    data.pop("cold_start_diagnostics", None)
                    if had_cs_key or "cold_start_max_ratio=" in str(data.get("notes", "")):
                        data["notes"] = _rebuild_rescored_notes(exp_key, data)
                        eval_rescored = True
    else:
        if eval_ctx_changed:
            return None
        # PT02-L3-02: Khi không có evaluator để chấm lại từ OOF, tuyệt đối không âm thầm
        # chấp nhận metadata thiếu/None std, thiếu/None fold_level_wrmsse hoặc lệch checksum.
        exp_key = str(expected_exp_id or data.get("exp_id", ""))
        if ("val_wrmsse_std" in data and data.get("val_wrmsse_std") is None) or (
            "fold_level_wrmsse" in data and data.get("fold_level_wrmsse") is None
        ):
            return None
        strict_eval_meta = (
            data.get("context_fingerprint_version") == CONTEXT_FINGERPRINT_VERSION
            or expected_eval_context_sha256 is not None
            or require_cv_protocol_version
        )
        if strict_eval_meta:
            if not is_valid_finite_nonneg_number(data.get("val_wrmsse_std")):
                return None
            stored_levels = data.get("fold_level_wrmsse")
            if not isinstance(stored_levels, Mapping) or len(stored_levels) == 0:
                return None
            exp_fold_cnt = (
                len(fold_splits)
                if fold_splits is not None
                else (
                    len(data["fold_wrmsse"])
                    if isinstance(data.get("fold_wrmsse"), list)
                    else None
                )
            )
            if exp_fold_cnt is not None and len(stored_levels) != exp_fold_cnt:
                return None
            for lv_map in stored_levels.values():
                if not isinstance(lv_map, Mapping) or len(lv_map) != len(M5_HIERARCHY_LEVEL_COLS):
                    return None
                for lv_id in range(1, len(M5_HIERARCHY_LEVEL_COLS) + 1):
                    raw_v = lv_map.get(lv_id)
                    if raw_v is None:
                        raw_v = lv_map.get(str(lv_id))
                    if not is_valid_finite_nonneg_number(raw_v):
                        return None
        if strict_eval_meta or "eval_dependent_sha256" in data:
            n_folds_chk = (
                len(fold_splits)
                if fold_splits is not None
                else (
                    len(data["fold_wrmsse"])
                    if isinstance(data.get("fold_wrmsse"), list)
                    else int(oof_arr.shape[0])
                )
            )
            if _eval_dependent_fields_mismatch(exp_key, data, n_folds_chk):
                return None

    data["_eval_rescored"] = eval_rescored
    if isinstance(rescore_context, Mapping) and isinstance(rescore_context.get("cfg"), Mapping):
        rc_thresholds = dict(rescore_context["cfg"].get("satisficing_thresholds") or {})
        data["satisficing"] = _evaluate_satisficing_for_meta(data, rc_thresholds)
    data["oof_path"] = str(oof_p)
    data["meta_path"] = str(meta_path)
    if actual_oof_sha is not None:
        data["oof_sha256"] = actual_oof_sha
    for opt_key in ("fallback_oof_path", "optuna_study_path", "raw_oof_path"):
        if opt_key in data and data[opt_key]:
            resolved_opt = _resolve_artifact_path(data[opt_key], meta_path.parent)
            if resolved_opt is not None:
                data[opt_key] = str(resolved_opt)
    if isinstance(data.get("model_files"), list):
        resolved_models: list[str] = []
        for mf in data["model_files"]:
            resolved_mf = _resolve_artifact_path(mf, meta_path.parent)
            resolved_models.append(str(resolved_mf) if resolved_mf is not None else str(mf))
        data["model_files"] = resolved_models
    return data


def _validate_and_load_e01_oof(
    oof_p: Path,
    sales_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Nạp và kiểm tra tính hợp lệ của mảng OOF E01 (3D, hữu hạn, khớp fold/SKU/horizon)."""
    try:
        oof_arr = np.load(oof_p, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"Failed to load E01 OOF array at {oof_p}: {exc}") from exc
    if (
        not isinstance(oof_arr, np.ndarray)
        or not np.issubdtype(oof_arr.dtype, np.number)
        or np.issubdtype(oof_arr.dtype, np.complexfloating)
        or oof_arr.ndim != 3
        or oof_arr.shape[0] != len(fold_splits)
        or oof_arr.shape[1] != sales_mat.shape[0]
        or not all(oof_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
        or not np.isfinite(oof_arr).all()
        or bool(np.any(oof_arr < 0.0))
    ):
        raise ValueError(
            f"Invalid E01 OOF array at {oof_p}: "
            f"shape={getattr(oof_arr, 'shape', None)}, dtype={getattr(oof_arr, 'dtype', None)}"
        )
    return oof_arr


def _parse_valid_e01_wrmsse_score(raw_val: Any, meta_path: Path) -> float:
    """Xác nhận giá trị `val_wrmsse_mean` của E01 là số thực hữu hạn không âm."""
    if raw_val is None or isinstance(raw_val, bool):
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}")
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}") from exc
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid E01 val_wrmsse_mean in {meta_path}: {raw_val!r}")
    return val


def _rescore_e01_details_from_oof(
    oof_arr: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    meta_path: Path,
) -> tuple[float, float, list[float], dict[int, dict[int, float]]]:
    """Chấm lại đầy đủ điểm từng fold, 12 cấp, mean & std cho E01 từ OOF đã xác minh."""
    rescored: list[float] = []
    level_scores: dict[int, dict[int, float]] = {}
    for f_pos, sp in enumerate(fold_splits):
        ev = evaluator.evaluate_fold(
            train_sales_2d=sales_mat[:, sp["train_idx"]],
            train_prices_2d=price_mat[:, sp["train_idx"]],
            val_true_2d=sales_mat[:, sp["val_idx"]],
            val_pred_2d=oof_arr[f_pos].astype(np.float64),
            weight_window_days=weight_window_days,
        )
        rescored.append(float(ev["wrmsse"]))
        level_scores[int(sp["fold"])] = ev["level_wrmsse"]
    mean_val = _parse_valid_e01_wrmsse_score(float(np.mean(rescored)), meta_path)
    std_val = _parse_valid_e01_wrmsse_score(float(np.std(rescored)), meta_path)
    return mean_val, std_val, rescored, level_scores


def _rescore_e01_from_oof(
    oof_arr: np.ndarray,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    meta_path: Path,
) -> float:
    """Chấm lại WRMSSE v2 cho E01 từ OOF hợp lệ (không áp structural-zero mask)."""
    mean_val, _, _, _ = _rescore_e01_details_from_oof(
        oof_arr=oof_arr,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        meta_path=meta_path,
    )
    return mean_val


def _resolve_verified_e00_artifact(
    models_dir: Path | None,
    *,
    evaluator: M5HierarchyMatrixEvaluator | None = None,
    sales_mat: np.ndarray | None = None,
    price_mat: np.ndarray | None = None,
    fold_splits: Sequence[dict[str, Any]] | None = None,
    cfg: Mapping[str, Any] | None = None,
    weight_window_days: int | None = None,
    paths: M5Paths | None = None,
    update_e00_artifacts: bool = False,
    require_csv_sync: bool = False,
) -> dict[str, Any]:
    """Xác minh thống nhất toàn vẹn E00 (R08, A3) trả về `status` (`ok`/`missing`/`invalid`).

    - Thiếu `e00_seasonal_naive_meta.json` (kể cả khi còn `.npy` trần) -> `status="missing"`.
    - Có metadata nhưng thiếu/hỏng/lệch `.npy`, schema, context, fallback -> `status="invalid"`.
    - Hỗ trợ đầy đủ cả khi có `evaluator` lẫn khi `evaluator is None` (xác minh `fit_context_sha256`
      qua `_compute_e00_fit_context_sha256` và `fold_schedule`).
    """
    def _res_err(status: Literal["missing", "invalid"], reason: str) -> dict[str, Any]:
        return {
            "status": status,
            "reason": reason,
            "ref": None,
            "meta": None,
            "meta_sha256": None,
            "oof_arr": None,
            "oof_sha256": None,
            "seasonality": None,
            "fit_context_sha256": None,
            "eval_context_sha256": None,
        }

    if models_dir is None:
        return _res_err("missing", "models_dir_missing")
    e00_meta_path = models_dir / "e00_seasonal_naive_meta.json"
    if not e00_meta_path.is_file():
        return _res_err("missing", "e00_meta_missing")
    try:
        meta_sha256 = compute_file_sha256(e00_meta_path)
        with e00_meta_path.open("r", encoding="utf-8") as fh:
            e00_data = json.load(fh)
    except Exception:
        return _res_err("invalid", "e00_meta_unreadable")
    if not isinstance(e00_data, dict):
        return _res_err("invalid", "e00_meta_not_dict")
    if str(e00_data.get("exp_id")) != "E00":
        return _res_err("invalid", "e00_exp_id_mismatch")
    if e00_data.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION:
        return _res_err("invalid", "e00_cv_protocol_mismatch")
    if e00_data.get("cache_artifact_contract_version") != CACHE_ARTIFACT_CONTRACT_VERSION:
        return _res_err("invalid", "e00_artifact_contract_mismatch")
    if e00_data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
        return _res_err("invalid", "e00_context_version_mismatch")
    if e00_data.get("metric_version") != WRMSSE_METRIC_VERSION:
        return _res_err("invalid", "e00_metric_version_mismatch")

    try:
        seasonality = validate_positive_int_config(e00_data.get("seasonality"), "seasonality")
    except ValueError:
        return _res_err("invalid", "e00_invalid_seasonality")

    expected_fb_s: int | None = None
    expected_clip_min: float | None = None
    if isinstance(cfg, Mapping):
        t1_cfg = (cfg.get("baseline") or {}).get("tier1_seasonal_naive") or {}
        if "seasonality" in t1_cfg:
            if t1_cfg.get("seasonality") is None:
                return _res_err("invalid", "e00_cfg_invalid_seasonality")
            try:
                expected_s = validate_positive_int_config(t1_cfg.get("seasonality"), "seasonality")
            except ValueError:
                return _res_err("invalid", "e00_cfg_invalid_seasonality")
            if seasonality != expected_s:
                return _res_err("invalid", "e00_seasonality_mismatch")
        if "fallback_seasonality" in t1_cfg:
            if t1_cfg.get("fallback_seasonality") is None:
                return _res_err("invalid", "e00_cfg_invalid_fallback_seasonality")
            try:
                expected_fb_s = validate_positive_int_config(
                    t1_cfg.get("fallback_seasonality"), "fallback_seasonality"
                )
            except ValueError:
                return _res_err("invalid", "e00_cfg_invalid_fallback_seasonality")
        if "clip_min" in t1_cfg and t1_cfg.get("clip_min") is not None:
            raw_cm = t1_cfg.get("clip_min")
            if isinstance(raw_cm, (bool, np.bool_)):
                return _res_err("invalid", "e00_cfg_invalid_clip_min")
            try:
                expected_clip_min = float(raw_cm)
            except (TypeError, ValueError):
                return _res_err("invalid", "e00_cfg_invalid_clip_min")
            if not np.isfinite(expected_clip_min):
                return _res_err("invalid", "e00_cfg_invalid_clip_min")
        if weight_window_days is None:
            cv_cfg = cfg.get("cv") or {}
            try:
                weight_window_days = validate_positive_int_config(
                    cv_cfg.get("weight_window_days", M5_FORECAST_HORIZON),
                    "weight_window_days",
                )
            except ValueError:
                return _res_err("invalid", "e00_cfg_invalid_weight_window")
    if weight_window_days is None:
        raw_ww = e00_data.get("weight_window_days", M5_FORECAST_HORIZON)
        try:
            weight_window_days = validate_positive_int_config(raw_ww, "weight_window_days")
        except ValueError:
            return _res_err("invalid", "e00_invalid_weight_window")

    expected_model_name = f"seasonal_naive_{seasonality}"
    if str(e00_data.get("model_name")) != expected_model_name:
        return _res_err("invalid", "e00_model_name_mismatch")

    n_folds_expected = len(fold_splits) if fold_splits is not None else None
    meta_ok, _ = validate_experiment_metadata(
        e00_data,
        expected_exp_id="E00",
        expected_model_name=expected_model_name,
        n_folds=n_folds_expected,
    )
    if not meta_ok:
        return _res_err("invalid", "e00_metadata_schema_invalid")

    sku_sha = e00_data.get("sku_order_sha256")
    hier_sha = e00_data.get("hierarchy_sha256")
    if not _is_valid_sha256_hex(sku_sha) or not _is_valid_sha256_hex(hier_sha):
        return _res_err("invalid", "e00_missing_sku_or_hierarchy_sha")
    if evaluator is not None:
        if sku_sha != evaluator.sku_order_sha256:
            return _res_err("invalid", "e00_sku_order_mismatch")
        if hier_sha != evaluator.hierarchy_sha256:
            return _res_err("invalid", "e00_hierarchy_mismatch")

    clip_min_raw = e00_data.get("clip_min", 0.0)
    if isinstance(clip_min_raw, (bool, np.bool_)):
        return _res_err("invalid", "e00_invalid_clip_min")
    try:
        clip_min = float(clip_min_raw)
    except (TypeError, ValueError):
        return _res_err("invalid", "e00_invalid_clip_min")
    if not np.isfinite(clip_min):
        return _res_err("invalid", "e00_nonfinite_clip_min")
    if expected_clip_min is not None and abs(clip_min - expected_clip_min) > 1e-12:
        return _res_err("invalid", "e00_clip_min_mismatch")

    expected_eval_sha: str | None = None
    if sales_mat is not None and fold_splits is not None:
        expected_sched, expected_fit_sha = _compute_e00_fit_context_sha256(
            sku_order_sha256=str(sku_sha),
            hierarchy_sha256=str(hier_sha),
            sales_mat=sales_mat,
            fold_splits=fold_splits,
            seasonality=seasonality,
            clip_min=clip_min,
        )
        if e00_data.get("fold_schedule") != expected_sched:
            return _res_err("invalid", "e00_fold_schedule_mismatch")
        if e00_data.get("fit_context_sha256") != expected_fit_sha:
            return _res_err("invalid", "e00_fit_context_mismatch")
        if evaluator is not None and price_mat is not None:
            expected_ctx = _compute_e00_context_fingerprints(
                evaluator,
                sales_mat,
                price_mat,
                fold_splits,
                seasonality=seasonality,
                clip_min=clip_min,
                weight_window_days=weight_window_days,
            )
            expected_eval_sha = expected_ctx["eval_context_sha256"]

    e00_oof_p = _resolve_artifact_path(e00_data.get("oof_path"), e00_meta_path.parent)
    stored_sha = e00_data.get("oof_sha256")
    if (
        e00_oof_p is None
        or e00_oof_p.name != f"oof_e00_seasonal_naive_{seasonality}.npy"
        or not _is_valid_sha256_hex(stored_sha)
    ):
        return _res_err("invalid", "e00_oof_path_or_sha_invalid")
    try:
        actual_oof_sha = compute_file_sha256(e00_oof_p)
    except OSError:
        return _res_err("invalid", "e00_oof_unreadable")
    if actual_oof_sha != stored_sha:
        return _res_err("invalid", "e00_oof_sha_mismatch")

    expected_oof_shape: tuple[int, int, int] | None = None
    if sales_mat is not None and fold_splits is not None and len(fold_splits) > 0:
        expected_oof_shape = (
            len(fold_splits),
            int(sales_mat.shape[0]),
            len(fold_splits[0]["val_idx"]),
        )
    try:
        e00_oof_arr = np.load(e00_oof_p, allow_pickle=False)
    except Exception:
        return _res_err("invalid", "e00_oof_load_failed")
    ok_oof, _ = validate_oof_array(
        e00_oof_arr, expected_shape=expected_oof_shape, require_non_negative=True
    )
    if not ok_oof:
        return _res_err("invalid", "e00_oof_array_invalid")

    # Hợp đồng fallback (s=28) là BẮT BUỘC dưới CACHE_ARTIFACT_CONTRACT_VERSION (chặn S15/B10/B11).
    has_fallback_contract = (
        e00_data.get("cache_artifact_contract_version") == CACHE_ARTIFACT_CONTRACT_VERSION
        or e00_data.get("fallback_seasonality") is not None
        or "fallback_oof_path" in e00_data
        or "fallback_oof_sha256" in e00_data
        or e00_data.get("fallback_val_wrmsse_mean") is not None
        or e00_data.get("fallback_val_wrmsse_std") is not None
        or e00_data.get("fallback_fold_wrmsse") is not None
    )
    fb_rescored_tag = ""
    fb_needs_update = False
    fb_mean: float | None = None
    fb_std: float | None = None
    fb_folds: list[float] | None = None
    if has_fallback_contract:
        try:
            fb_seasonality = validate_positive_int_config(
                e00_data.get("fallback_seasonality"), "fallback_seasonality"
            )
        except ValueError:
            return _res_err("invalid", "e00_invalid_fallback_seasonality")
        if expected_fb_s is not None and fb_seasonality != expected_fb_s:
            return _res_err("invalid", "e00_fallback_seasonality_mismatch")
        fb_oof_p = _resolve_artifact_path(
            e00_data.get("fallback_oof_path"), e00_meta_path.parent
        )
        fb_stored_sha = e00_data.get("fallback_oof_sha256")
        if (
            fb_oof_p is None
            or fb_oof_p.name != f"oof_e00_seasonal_naive_{fb_seasonality}.npy"
            or not _is_valid_sha256_hex(fb_stored_sha)
        ):
            return _res_err("invalid", "e00_fallback_oof_path_or_sha_invalid")
        try:
            if compute_file_sha256(fb_oof_p) != fb_stored_sha:
                return _res_err("invalid", "e00_fallback_oof_sha_mismatch")
            fb_oof_arr = np.load(fb_oof_p, allow_pickle=False)
        except Exception:
            return _res_err("invalid", "e00_fallback_oof_load_failed")
        ok_fb, _ = validate_oof_array(
            fb_oof_arr, expected_shape=expected_oof_shape, require_non_negative=True
        )
        if not ok_fb:
            return _res_err("invalid", "e00_fallback_oof_array_invalid")
        if not is_valid_finite_nonneg_number(e00_data.get("fallback_val_wrmsse_mean")):
            return _res_err("invalid", "e00_fallback_mean_invalid")
        if not is_valid_finite_nonneg_number(e00_data.get("fallback_val_wrmsse_std")):
            return _res_err("invalid", "e00_fallback_std_invalid")
        raw_fb_folds = e00_data.get("fallback_fold_wrmsse")
        if (
            not isinstance(raw_fb_folds, list)
            or not raw_fb_folds
            or (n_folds_expected is not None and len(raw_fb_folds) != n_folds_expected)
            or any(not is_valid_finite_nonneg_number(v) for v in raw_fb_folds)
        ):
            return _res_err("invalid", "e00_fallback_folds_invalid")

        if (
            evaluator is not None
            and sales_mat is not None
            and price_mat is not None
            and fold_splits is not None
        ):
            try:
                fb_mean, fb_std, fb_folds, _ = _rescore_e01_details_from_oof(
                    oof_arr=fb_oof_arr,
                    evaluator=evaluator,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                    meta_path=e00_meta_path,
                )
            except ValueError:
                return _res_err("invalid", "e00_fallback_rescore_failed")
            fb_needs_update = (
                not _score_value_matches(e00_data.get("fallback_val_wrmsse_mean"), fb_mean)
                or not _score_value_matches(e00_data.get("fallback_val_wrmsse_std"), fb_std)
                or len(raw_fb_folds) != len(fb_folds)
                or any(
                    not _score_value_matches(sf, af)
                    for sf, af in zip(raw_fb_folds, fb_folds)
                )
            )
            fb_rescored_tag = f" WRMSSE={fb_mean:.6f}+/-{fb_std:.6f}"

    e00_mean = float(e00_data["val_wrmsse_mean"])
    e00_std = float(e00_data["val_wrmsse_std"])
    e00_folds = [float(v) for v in e00_data["fold_wrmsse"]]
    if (
        evaluator is not None
        and sales_mat is not None
        and price_mat is not None
        and fold_splits is not None
    ):
        try:
            e00_mean, e00_std, e00_folds, e00_levels = _rescore_e01_details_from_oof(
                oof_arr=e00_oof_arr,
                evaluator=evaluator,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                weight_window_days=weight_window_days,
                meta_path=e00_meta_path,
            )
        except ValueError:
            return _res_err("invalid", "e00_primary_rescore_failed")

        e00_needs_update = (
            fb_needs_update
            or (
                expected_eval_sha is not None
                and e00_data.get("eval_context_sha256") != expected_eval_sha
            )
            or not _score_value_matches(e00_data.get("val_wrmsse_mean"), e00_mean)
            or not _score_value_matches(e00_data.get("val_wrmsse_std"), e00_std)
            or not isinstance(e00_data.get("fold_wrmsse"), list)
            or len(e00_data["fold_wrmsse"]) != len(e00_folds)
            or any(
                not _score_value_matches(sf, af)
                for sf, af in zip(e00_data["fold_wrmsse"], e00_folds)
            )
            or _level_wrmsse_mismatch(e00_data.get("fold_level_wrmsse"), e00_levels)
        )
        if e00_needs_update:
            e00_data["val_wrmsse_mean"] = e00_mean
            e00_data["val_wrmsse_std"] = e00_std
            e00_data["fold_wrmsse"] = e00_folds
            e00_data["fold_level_wrmsse"] = e00_levels
            e00_data["weight_window_days"] = int(weight_window_days)
            if expected_eval_sha is not None:
                e00_data["eval_context_sha256"] = expected_eval_sha
            if (
                has_fallback_contract
                and fb_mean is not None
                and fb_std is not None
                and fb_folds is not None
            ):
                e00_data["fallback_val_wrmsse_mean"] = fb_mean
                e00_data["fallback_val_wrmsse_std"] = fb_std
                e00_data["fallback_fold_wrmsse"] = fb_folds

        e00_inside_models = False
        e00_rec: ExperimentRecord | None = None
        if paths is not None:
            try:
                e00_meta_path.resolve().relative_to(paths.models_dir.resolve())
                e00_inside_models = True
            except ValueError:
                e00_inside_models = False
            fb_s = e00_data.get("fallback_seasonality", 28)
            e00_notes = (
                f"Tier-1 Non-ML Proxy (s={seasonality}); ref s={fb_s}{fb_rescored_tag}; "
                f"folds={[round(v, 4) for v in e00_folds]}"
            )
            e00_rec = _build_e00_experiment_record(e00_data, notes_override=e00_notes)

        if update_e00_artifacts and paths is not None:
            if e00_needs_update and e00_inside_models:
                _atomic_write_json(
                    e00_meta_path, _prepare_portable_meta_payload(e00_data, paths.root)
                )
                meta_sha256 = compute_file_sha256(e00_meta_path)

            if e00_inside_models and e00_rec is not None and not _DEFER_CSV_SYNC_TO_SUITE.get():
                csv_path = paths.reports_dir / "experiments.csv"
                should_sync_csv = require_csv_sync or (
                    e00_data.get("log_to_csv") is not False
                    and (e00_needs_update or csv_path.is_file())
                )
                if should_sync_csv and not _csv_row_matches_record(csv_path, e00_rec):
                    log_experiment(
                        e00_rec,
                        csv_path,
                        use_mlflow=False,
                        replace_existing=True,
                    )

    eff_eval_sha = expected_eval_sha or e00_data.get("eval_context_sha256")
    ref_obj = {
        "exp_id": "E00",
        "val_wrmsse_mean": e00_mean,
        "val_wrmsse_std": e00_std,
        "fold_wrmsse": e00_folds,
        "eval_context_sha256": eff_eval_sha,
    }
    e00_inside_ret = False
    if paths is not None:
        try:
            e00_meta_path.resolve().relative_to(paths.models_dir.resolve())
            e00_inside_ret = True
        except ValueError:
            e00_inside_ret = False
    e00_rec_ret = (
        _build_e00_experiment_record(e00_data)
        if e00_inside_ret and e00_data.get("log_to_csv") is not False
        else None
    )
    return {
        "status": "ok",
        "reason": "ok",
        "ref": ref_obj,
        "meta": e00_data,
        "meta_sha256": meta_sha256,
        "oof_arr": e00_oof_arr,
        "oof_sha256": actual_oof_sha,
        "seasonality": int(seasonality),
        "fit_context_sha256": e00_data.get("fit_context_sha256"),
        "eval_context_sha256": eff_eval_sha,
        "inside_models_dir": e00_inside_ret,
        "record": e00_rec_ret,
    }


def _resolve_verified_e00_reference(
    models_dir: Path,
    *,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int,
    paths: M5Paths | None = None,
    update_e00_artifacts: bool = False,
    require_csv_sync: bool = False,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """PT02-L3-01: Wrapper tương thích ngược trả về `ref` khi E00 hợp lệ, ngược lại `None`."""
    res = _resolve_verified_e00_artifact(
        models_dir,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        cfg=cfg,
        weight_window_days=weight_window_days,
        paths=paths,
        update_e00_artifacts=update_e00_artifacts,
        require_csv_sync=require_csv_sync,
    )
    return res["ref"] if res.get("status") == "ok" else None


def _resolve_baseline_e01_meta(
    meta_path: Path,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int = M5_FORECAST_HORIZON,
    *,
    require_cv_protocol_version: bool = False,
    require_oof_fingerprint: bool = False,
    expected_save_models: bool | None = None,
    require_artifact_contract: bool = False,
    require_csv_sync: bool = False,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    paths: M5Paths | None = None,
    update_artifacts_on_rescore: bool = False,
    verified_e00_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Xác minh toàn vẹn & ngữ cảnh E01, chấm lại nếu chỉ đổi nhãn và trả về metadata đầy đủ.

    - PT02-L2-01: Bắt buộc xác minh `fit_context_sha256` & `context_fingerprint_version` khi
      Stage 4 truyền `expected_fit_context_sha256`; nếu thiếu hoặc lệch (đổi lịch, thứ tự SKU,
      phân cấp, dữ liệu train hoặc cấu hình E01) thì từ chối rõ ràng bằng `ValueError`.
    - Khi chỉ đổi nhãn đánh giá hoặc cửa sổ W (`eval_context_sha256` đổi nhưng `fit_context_sha256`
      khớp): giữ OOF hợp lệ, chấm lại từng fold, 12 cấp, mean/std, cập nhật metadata & CSV.
    - PT02-L2-04: Bắt buộc `exp_id == 'E01'`, đúng `model_name`, có `fold_wrmsse` đủ số fold,
      nhất quán với `val_wrmsse_mean` và khớp điểm thật từ OOF đã xác minh.
    """
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Required E01 baseline metadata not found at {meta_path}. "
            "Run E01 baseline first before Stage 4 comparisons."
        )
    with meta_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: expected JSON object, got {type(data).__name__}"
        )
    if str(data.get("exp_id")) != "E01":
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: missing or invalid exp_id={data.get('exp_id')!r}"
            " (expected 'E01')."
        )
    if expected_model_name is not None and str(data.get("model_name")) != str(expected_model_name):
        raise ValueError(
            f"Invalid E01 metadata at {meta_path}: model_name={data.get('model_name')!r} != "
            f"{expected_model_name!r}."
        )
    if (
        require_cv_protocol_version
        and data.get("cv_protocol_version") != TEMPORAL_CV_PROTOCOL_VERSION
    ):
        raise ValueError(
            f"Incompatible E01 baseline at {meta_path}: "
            f"cv_protocol_version={data.get('cv_protocol_version')!r} != "
            f"{TEMPORAL_CV_PROTOCOL_VERSION!r}. Refusing to mix legacy E01 baseline into "
            f"{TEMPORAL_CV_PROTOCOL_VERSION}."
        )
    if (
        require_artifact_contract
        and data.get("cache_artifact_contract_version") != CACHE_ARTIFACT_CONTRACT_VERSION
    ):
        raise ValueError(
            f"Incompatible E01 baseline at {meta_path}: "
            f"cache_artifact_contract_version={data.get('cache_artifact_contract_version')!r} != "
            f"{CACHE_ARTIFACT_CONTRACT_VERSION!r}."
        )

    oof_p = _resolve_artifact_path(data.get("oof_path"), meta_path.parent)

    # PT02-L1-10 + PT04-L1-03: Xác minh SHA-256 độc lập với `metric_version` trước rescore.
    has_stored_sha = "oof_sha256" in data and data.get("oof_sha256") is not None
    if require_oof_fingerprint and not has_stored_sha:
        raise ValueError(
            f"E01 OOF integrity check failed for {meta_path}: "
            "missing required oof_sha256."
        )
    if has_stored_sha:
        stored_sha = data.get("oof_sha256")
        if (
            oof_p is None
            or not _is_valid_sha256_hex(stored_sha)
            or compute_file_sha256(oof_p) != stored_sha
        ):
            raise ValueError(
                f"E01 OOF integrity check failed for {meta_path}: "
                "stored oof_sha256 is invalid or does not match the OOF file on disk."
            )

    raw_model_files = data.get("model_files")
    if expected_save_models is True:
        if data.get("save_models") is not True:
            raise ValueError(
                f"E01 model artifact check failed at {meta_path}: "
                f"save_models={data.get('save_models')!r} != True."
            )
    elif expected_save_models is False:
        if data.get("save_models") not in (None, False) or raw_model_files not in (None, []):
            raise ValueError(
                f"E01 model artifact check failed at {meta_path}: "
                "unexpected model artifacts when save_models=False is expected."
            )

    require_e01_models = (
        expected_save_models is True
        or data.get("save_models") is True
        or (
            raw_model_files is not None
            and (not isinstance(raw_model_files, list) or len(raw_model_files) > 0)
        )
    )
    if require_e01_models:
        if not isinstance(raw_model_files, list):
            raise ValueError(
                f"E01 model artifact check failed at {meta_path}: "
                f"model_files must be a list, got {type(raw_model_files).__name__}."
            )
        if expected_save_models is True or data.get("save_models") is True:
            if len(raw_model_files) != len(fold_splits):
                raise ValueError(
                    f"E01 model artifact check failed at {meta_path}: "
                    f"expected {len(fold_splits)} model_files, got {len(raw_model_files)}."
                )
        elif len(raw_model_files) == 0:
            raise ValueError(
                f"E01 model artifact check failed at {meta_path}: empty model_files."
            )
        resolved_mfs: list[Path] = []
        for mf in raw_model_files:
            if not isinstance(mf, (str, Path)):
                raise ValueError(
                    f"E01 model artifact check failed at {meta_path}: invalid model_file {mf!r}."
                )
            rmf = _resolve_artifact_path(mf, meta_path.parent)
            if rmf is None or not rmf.is_file() or rmf.stat().st_size <= 0:
                raise ValueError(
                    f"E01 model artifact missing or empty at {meta_path}: {mf!r}."
                )
            resolved_mfs.append(rmf)
        bind_ok, bind_reason = _validate_model_files_binding(
            raw_model_files,
            resolved_mfs,
            exp_id="E01",
            fold_splits=fold_splits,
        )
        if not bind_ok:
            raise ValueError(
                f"E01 model artifact binding check failed at {meta_path}: {bind_reason}."
            )
        stored_mf_shas = data.get("model_files_sha256")
        if (
            require_artifact_contract
            or expected_save_models is True
            or stored_mf_shas is not None
        ):
            if not isinstance(stored_mf_shas, list) or len(stored_mf_shas) != len(resolved_mfs):
                raise ValueError(
                    f"E01 model artifact check failed at {meta_path}: "
                    "missing or length-mismatched model_files_sha256."
                )
            for rmf, s_sha in zip(resolved_mfs, stored_mf_shas):
                if not _is_valid_sha256_hex(s_sha) or compute_file_sha256(rmf) != s_sha:
                    raise ValueError(
                        f"E01 model artifact SHA-256 mismatch at {meta_path} for {rmf}."
                    )

    # PT02-L2-01: Xác minh nguồn gốc dự báo E01 xuyên suốt Stage 3 -> Stage 4.
    if expected_fit_context_sha256 is not None:
        if data.get("context_fingerprint_version") != CONTEXT_FINGERPRINT_VERSION:
            raise ValueError(
                f"E01 provenance check failed at {meta_path}: "
                f"context_fingerprint_version={data.get('context_fingerprint_version')!r} != "
                f"{CONTEXT_FINGERPRINT_VERSION!r}. Regenerate E01 on the current dataset/schedule."
            )
        if data.get("fit_context_sha256") != expected_fit_context_sha256:
            raise ValueError(
                f"E01 provenance check failed at {meta_path}: fit_context_sha256 does not match "
                "the current fold schedule, SKU order, hierarchy, training data, or E01 config. "
                "Regenerate E01 before running Stage 4."
            )

    if data.get("metric_version") == WRMSSE_METRIC_VERSION:
        if has_stored_sha:
            assert oof_p is not None
            oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
            data["min_pred"] = float(np.min(oof_arr))
            data["oof_mean"] = float(np.mean(oof_arr))
            data["all_preds_finite"] = bool(np.isfinite(oof_arr).all())
            mean_val = _parse_valid_e01_wrmsse_score(data.get("val_wrmsse_mean"), meta_path)
            fold_scores_raw = data.get("fold_wrmsse")
            if fold_scores_raw is None:
                raise ValueError(
                    f"Invalid E01 metadata at {meta_path}: missing required fold_wrmsse list."
                )
            if not isinstance(fold_scores_raw, list) or len(fold_scores_raw) != len(fold_splits):
                raise ValueError(
                    f"Invalid E01 fold_wrmsse in {meta_path}: expected list of len "
                    f"{len(fold_splits)}, got {fold_scores_raw!r}"
                )
            parsed_f = [_parse_valid_e01_wrmsse_score(v, meta_path) for v in fold_scores_raw]
            calc_mean = float(np.mean(parsed_f))
            if abs(mean_val - calc_mean) > 1e-4:
                raise ValueError(
                    f"Inconsistent E01 metadata at {meta_path}: "
                    f"val_wrmsse_mean={mean_val:.6f} != mean(fold_wrmsse)={calc_mean:.6f}."
                )
            std_val: float | None = None
            if "val_wrmsse_std" in data and data.get("val_wrmsse_std") is not None:
                std_val = _parse_valid_e01_wrmsse_score(data.get("val_wrmsse_std"), meta_path)
                calc_std = float(np.std(parsed_f))
                if abs(std_val - calc_std) > 1e-4:
                    raise ValueError(
                        f"Inconsistent E01 metadata at {meta_path}: "
                        f"val_wrmsse_std={std_val:.6f} != std(fold_wrmsse)={calc_std:.6f}."
                    )

            actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
                oof_arr=oof_arr,
                evaluator=evaluator,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                weight_window_days=weight_window_days,
                meta_path=meta_path,
            )
            eval_ctx_changed = (
                expected_eval_context_sha256 is not None
                and data.get("eval_context_sha256") != expected_eval_context_sha256
            )
            score_mismatch = (
                any(abs(pf - af) > 1e-4 for pf, af in zip(parsed_f, actual_folds))
                or abs(mean_val - actual_mean) > 1e-4
                or std_val is None
                or abs(std_val - actual_std) > 1e-4
                or _level_wrmsse_mismatch(data.get("fold_level_wrmsse"), actual_levels)
            )
            # PT02-L3-01: Chỉ cho phép E01 so sánh với E00 đã xác minh hợp lệ trong đúng
            # ngữ cảnh đánh giá hiện tại; nếu thiếu/hỏng/lệch ngữ cảnh E00 -> None & "baseline".
            verified_e00 = (
                (
                    verified_e00_artifact.get("ref")
                    if verified_e00_artifact.get("status") == "ok"
                    else None
                )
                if verified_e00_artifact is not None
                else _resolve_verified_e00_reference(
                    meta_path.parent,
                    evaluator=evaluator,
                    sales_mat=sales_mat,
                    price_mat=price_mat,
                    fold_splits=fold_splits,
                    weight_window_days=weight_window_days,
                    paths=paths,
                    update_e00_artifacts=update_artifacts_on_rescore,
                    require_csv_sync=require_csv_sync,
                )
            )
            if verified_e00 is not None:
                desired_ref_exp_id: str | None = "E00"
                desired_ref_wrmsse: float | None = float(verified_e00["val_wrmsse_mean"])
                desired_delta: float | None = float(actual_mean - desired_ref_wrmsse)
                desired_decision: Literal["baseline", "keep", "discard"] = (
                    "keep" if desired_delta < 0.0 else "discard"
                )
            else:
                desired_ref_exp_id = None
                desired_ref_wrmsse = None
                desired_delta = None
                desired_decision = "baseline"

            old_ref_id = data.get("reference_exp_id")
            old_ref_w = data.get("reference_wrmsse")
            old_delta = data.get("delta_wrmsse")
            old_dec = data.get("decision")
            ref_w_changed = (
                (old_ref_w is None) != (desired_ref_wrmsse is None)
                or (
                    desired_ref_wrmsse is not None
                    and (
                        not is_valid_finite_nonneg_number(old_ref_w)
                        or abs(float(old_ref_w) - desired_ref_wrmsse) > 1e-6
                    )
                )
            )
            delta_changed = (
                (old_delta is None) != (desired_delta is None)
                or (
                    desired_delta is not None
                    and (
                        isinstance(old_delta, (bool, np.bool_))
                        or not isinstance(old_delta, (int, float, np.number))
                        or not np.isfinite(float(old_delta))
                        or abs(float(old_delta) - desired_delta) > 1e-6
                    )
                )
            )
            ref_mismatch = (
                old_ref_id != desired_ref_exp_id
                or ref_w_changed
                or delta_changed
                or old_dec != desired_decision
            )

            e01_changed = eval_ctx_changed or score_mismatch or ref_mismatch
            if e01_changed:
                data["fold_wrmsse"] = actual_folds
                data["fold_level_wrmsse"] = actual_levels
                data["val_wrmsse_mean"] = actual_mean
                data["val_wrmsse_std"] = actual_std
                data["weight_window_days"] = int(weight_window_days)
                if expected_eval_context_sha256 is not None:
                    data["eval_context_sha256"] = expected_eval_context_sha256
                if (
                    "train_time_sec" in data
                    or "peak_ram_mb" in data
                    or isinstance(data.get("runtime_breakdown"), Mapping)
                    or isinstance(data.get("ram_breakdown"), Mapping)
                ):
                    data["resource_metrics_origin"] = "preserved_from_original_fit"
                    if isinstance(data.get("runtime_breakdown"), dict):
                        data["runtime_breakdown"]["resource_metrics_origin"] = (
                            "preserved_from_original_fit"
                        )
                    if isinstance(data.get("ram_breakdown"), dict):
                        data["ram_breakdown"]["resource_metrics_origin"] = (
                            "preserved_from_original_fit"
                        )
                data["reference_exp_id"] = desired_ref_exp_id
                data["reference_wrmsse"] = desired_ref_wrmsse
                data["delta_wrmsse"] = desired_delta
                data["decision"] = desired_decision

                lgb_p = data.get("lgb_params") or {}
                e01_notes = _format_e01_notes(
                    lgb_p,
                    n_estimators=data.get("n_estimators_budget"),
                    fold_best_iterations=data.get("fold_best_iterations"),
                    fold_wrmsse=actual_folds,
                    runtime_profile=data.get("runtime_profile"),
                    max_ram_mb_cfg=(
                        float(data["configured_max_ram_mb"])
                        if data.get("configured_max_ram_mb") is not None
                        else None
                    ),
                    ref_exp_id=desired_ref_exp_id,
                    ref_wrmsse=desired_ref_wrmsse,
                    delta_wrmsse=desired_delta,
                )
                data["notes"] = e01_notes

            if update_artifacts_on_rescore and paths is not None:
                e01_inside_models = False
                try:
                    meta_path.resolve().relative_to(paths.models_dir.resolve())
                    e01_inside_models = True
                except ValueError:
                    e01_inside_models = False

                if e01_changed and e01_inside_models:
                    _atomic_write_json(
                        meta_path, _prepare_portable_meta_payload(data, paths.root)
                    )
                if e01_inside_models and not _DEFER_CSV_SYNC_TO_SUITE.get():
                    e01_rec = _build_experiment_record_from_meta("E01", data)
                    csv_path = paths.reports_dir / "experiments.csv"
                    should_sync_csv = require_csv_sync or (
                        data.get("log_to_csv") is not False
                        and (e01_changed or csv_path.is_file())
                    )
                    if should_sync_csv and not _csv_row_matches_record(csv_path, e01_rec):
                        log_experiment(
                            e01_rec,
                            csv_path,
                            use_mlflow=False,
                            replace_existing=True,
                        )
            return data

        if oof_p is None:
            raise ValueError(
                f"E01 metadata at {meta_path} is missing oof_sha256 and E01 OOF file "
                "is unavailable for verification/rescoring."
            )
        oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
        data["min_pred"] = float(np.min(oof_arr))
        data["oof_mean"] = float(np.mean(oof_arr))
        data["all_preds_finite"] = bool(np.isfinite(oof_arr).all())
        actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
            oof_arr=oof_arr,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            weight_window_days=weight_window_days,
            meta_path=meta_path,
        )
        data["val_wrmsse_mean"] = actual_mean
        data["val_wrmsse_std"] = actual_std
        data["fold_wrmsse"] = actual_folds
        data["fold_level_wrmsse"] = actual_levels
        data["weight_window_days"] = int(weight_window_days)
        if expected_eval_context_sha256 is not None:
            data["eval_context_sha256"] = expected_eval_context_sha256
        verified_e00 = (
            (
                verified_e00_artifact.get("ref")
                if verified_e00_artifact.get("status") == "ok"
                else None
            )
            if verified_e00_artifact is not None
            else _resolve_verified_e00_reference(
                meta_path.parent,
                evaluator=evaluator,
                sales_mat=sales_mat,
                price_mat=price_mat,
                fold_splits=fold_splits,
                weight_window_days=weight_window_days,
                paths=paths,
                update_e00_artifacts=update_artifacts_on_rescore,
            )
        )
        if verified_e00 is not None:
            data["reference_exp_id"] = "E00"
            data["reference_wrmsse"] = float(verified_e00["val_wrmsse_mean"])
            data["delta_wrmsse"] = float(actual_mean - float(verified_e00["val_wrmsse_mean"]))
            data["decision"] = "keep" if data["delta_wrmsse"] < 0.0 else "discard"
        else:
            data["reference_exp_id"] = None
            data["reference_wrmsse"] = None
            data["delta_wrmsse"] = None
            data["decision"] = "baseline"
        data["notes"] = _format_e01_notes(
            data.get("lgb_params") or {},
            n_estimators=data.get("n_estimators_budget"),
            fold_best_iterations=data.get("fold_best_iterations"),
            fold_wrmsse=actual_folds,
            runtime_profile=data.get("runtime_profile"),
            max_ram_mb_cfg=(
                float(data["configured_max_ram_mb"])
                if data.get("configured_max_ram_mb") is not None
                else None
            ),
            ref_exp_id=data["reference_exp_id"],
            ref_wrmsse=data["reference_wrmsse"],
            delta_wrmsse=data["delta_wrmsse"],
        )
        print(
            f"[E01] Missing oof_sha256 in {meta_path}; "
            f"rescored E01 OOF under {WRMSSE_METRIC_VERSION}: WRMSSE={actual_mean:.6f}",
            flush=True,
        )
        return data

    if oof_p is None:
        raise ValueError(
            f"Incompatible legacy E01 metadata at {meta_path} "
            f"(metric_version={data.get('metric_version')!r} != {WRMSSE_METRIC_VERSION!r}) "
            "and E01 OOF file is unavailable for rescoring."
        )
    oof_arr = _validate_and_load_e01_oof(oof_p, sales_mat, fold_splits)
    data["min_pred"] = float(np.min(oof_arr))
    data["oof_mean"] = float(np.mean(oof_arr))
    data["all_preds_finite"] = bool(np.isfinite(oof_arr).all())
    actual_mean, actual_std, actual_folds, actual_levels = _rescore_e01_details_from_oof(
        oof_arr=oof_arr,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        meta_path=meta_path,
    )
    data["val_wrmsse_mean"] = actual_mean
    data["val_wrmsse_std"] = actual_std
    data["fold_wrmsse"] = actual_folds
    data["fold_level_wrmsse"] = actual_levels
    data["weight_window_days"] = int(weight_window_days)
    if expected_eval_context_sha256 is not None:
        data["eval_context_sha256"] = expected_eval_context_sha256
    verified_e00 = (
        (
            verified_e00_artifact.get("ref")
            if verified_e00_artifact.get("status") == "ok"
            else None
        )
        if verified_e00_artifact is not None
        else _resolve_verified_e00_reference(
            meta_path.parent,
            evaluator=evaluator,
            sales_mat=sales_mat,
            price_mat=price_mat,
            fold_splits=fold_splits,
            weight_window_days=weight_window_days,
            paths=paths,
            update_e00_artifacts=update_artifacts_on_rescore,
        )
    )
    if verified_e00 is not None:
        data["reference_exp_id"] = "E00"
        data["reference_wrmsse"] = float(verified_e00["val_wrmsse_mean"])
        data["delta_wrmsse"] = float(actual_mean - float(verified_e00["val_wrmsse_mean"]))
        data["decision"] = "keep" if data["delta_wrmsse"] < 0.0 else "discard"
    else:
        data["reference_exp_id"] = None
        data["reference_wrmsse"] = None
        data["delta_wrmsse"] = None
        data["decision"] = "baseline"
    data["notes"] = _format_e01_notes(
        data.get("lgb_params") or {},
        n_estimators=data.get("n_estimators_budget"),
        fold_best_iterations=data.get("fold_best_iterations"),
        fold_wrmsse=actual_folds,
        runtime_profile=data.get("runtime_profile"),
        max_ram_mb_cfg=(
            float(data["configured_max_ram_mb"])
            if data.get("configured_max_ram_mb") is not None
            else None
        ),
        ref_exp_id=data["reference_exp_id"],
        ref_wrmsse=data["reference_wrmsse"],
        delta_wrmsse=data["delta_wrmsse"],
    )
    print(
        f"[E01] Legacy metadata detected (metric_version={data.get('metric_version')!r}); "
        f"rescored E01 OOF under {WRMSSE_METRIC_VERSION}: WRMSSE={actual_mean:.6f}",
        flush=True,
    )
    return data


def _resolve_baseline_e01_wrmsse(
    meta_path: Path,
    evaluator: M5HierarchyMatrixEvaluator,
    sales_mat: np.ndarray,
    price_mat: np.ndarray,
    fold_splits: Sequence[dict[str, Any]],
    weight_window_days: int = M5_FORECAST_HORIZON,
    *,
    require_cv_protocol_version: bool = False,
    require_oof_fingerprint: bool = False,
    expected_save_models: bool | None = None,
    require_artifact_contract: bool = False,
    require_csv_sync: bool = False,
    expected_model_name: str | None = None,
    expected_fit_context_sha256: str | None = None,
    expected_eval_context_sha256: str | None = None,
    paths: M5Paths | None = None,
    update_artifacts_on_rescore: bool = False,
) -> float:
    """Đọc mốc WRMSSE của E01 đồng bộ phiên bản sau khi xác minh toàn vẹn OOF và ngữ cảnh."""
    meta = _resolve_baseline_e01_meta(
        meta_path=meta_path,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        require_cv_protocol_version=require_cv_protocol_version,
        require_oof_fingerprint=require_oof_fingerprint,
        expected_save_models=expected_save_models,
        require_artifact_contract=require_artifact_contract,
        require_csv_sync=require_csv_sync,
        expected_model_name=expected_model_name,
        expected_fit_context_sha256=expected_fit_context_sha256,
        expected_eval_context_sha256=expected_eval_context_sha256,
        paths=paths,
        update_artifacts_on_rescore=update_artifacts_on_rescore,
    )
    return float(meta["val_wrmsse_mean"])


def _normalize_selected_experiments(
    experiments: Sequence[str] | None,
    e06_variant_ids: Sequence[str],
) -> set[str]:
    """Chuẩn hóa mã thí nghiệm (không phân biệt hoa/thường, mở rộng `E06`/`E11DIR`)."""
    all_ids = (
        "E02",
        "E03",
        "E04",
        "E05",
        *e06_variant_ids,
        "E07",
        "E08",
        "E09",
        "E10",
        "E11",
        "E11-DIR",
        "E12",
        "E13",
    )
    if experiments is None:
        return set(all_ids)
    canon_map = {eid.upper(): eid for eid in all_ids}
    alias_map = {"E11DIR": "E11-DIR"}
    selected: set[str] = set()
    invalid: list[str] = []
    for raw in experiments:
        token = str(raw).strip()
        if not token:
            continue
        upper = token.upper()
        if upper == "E06" and "E06" not in canon_map:
            selected.update(e06_variant_ids)
        elif upper in alias_map:
            selected.add(alias_map[upper])
        elif upper in canon_map:
            selected.add(canon_map[upper])
        else:
            invalid.append(token)
    if invalid:
        raise ValueError(
            f"Unknown Stage 4 experiment ID(s): {invalid}. "
            f"Valid IDs: {list(all_ids)} (or aliases 'E06', 'E11DIR')."
        )
    if not selected:
        raise ValueError(
            "At least one valid Stage 4 experiment ID must be specified when "
            f"`experiments` is provided. Valid IDs: {list(all_ids)} (or aliases 'E06', 'E11DIR')."
        )
    return selected


def build_stage4_experiment_specs(
    cfg: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Chuẩn hóa spec đặc trưng, siêu tham số cơ sở và cấu hình store dùng chung cho Stage 4."""
    norm_cfg = _normalize_stage4_config(cfg)
    s4_cfg = norm_cfg.get("stage4") or {}
    feat_cfg = s4_cfg.get("features") or {}
    lgb_ab = dict(s4_cfg.get("lgbm_ablation", {}))
    ab_subsample, ab_subsample_freq = _resolve_lgb_bagging_params(lgb_ab)
    base_lgb_params: dict[str, Any] = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": float(lgb_ab.get("learning_rate", 0.05)),
        "num_leaves": int(lgb_ab.get("num_leaves", 63)),
        "min_child_samples": int(lgb_ab.get("min_child_samples", 50)),
        "subsample": ab_subsample,
        "subsample_freq": ab_subsample_freq,
        "colsample_bytree": float(lgb_ab.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "data_random_seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": bool(lgb_ab.get("deterministic", True)),
        "force_col_wise": bool(lgb_ab.get("force_col_wise", True)),
        "n_jobs": int(lgb_ab.get("n_jobs", -1)),
    }
    ab_n_est = int(lgb_ab.get("n_estimators", 200))
    ab_es = int(lgb_ab.get("early_stopping_rounds", 50))

    e06_variants = s4_cfg.get(
        "e06_variants",
        [
            {
                "exp_id": "E06a",
                "objective": "tweedie",
                "tweedie_variance_power": 1.2,
                "label": "Tweedie p=1.2",
            },
            {
                "exp_id": "E06b",
                "objective": "poisson",
                "tweedie_variance_power": None,
                "label": "Poisson",
            },
        ],
    )
    df_cfg = s4_cfg.get("downstream_features") or {}
    downstream_use_loo_te = (
        df_cfg["use_loo_te"] if "use_loo_te" in df_cfg else True
    )
    e02_spec = Stage4FeatureSpec(filter_structural_zeros=True)
    e03_spec = Stage4FeatureSpec(filter_structural_zeros=True, use_lag_rolling=True)
    e04_spec = Stage4FeatureSpec(
        filter_structural_zeros=True, use_lag_rolling=True, use_loo_te=True
    )
    e05_spec = Stage4FeatureSpec(
        filter_structural_zeros=True,
        use_lag_rolling=True,
        use_loo_te=downstream_use_loo_te,
        use_price_snap_interactions=True,
    )
    downstream_spec = e05_spec

    dl_cfg = s4_cfg.get("downstream_loss") or {}
    downstream_objective = str(dl_cfg.get("objective", "tweedie"))
    if downstream_objective == "tweedie":
        raw_dl_p = dl_cfg.get("tweedie_variance_power", 1.1)
        downstream_tweedie_power: float | None = float(raw_dl_p) if raw_dl_p is not None else 1.1
    else:
        downstream_tweedie_power = None

    downstream_lgb_base_params = dict(base_lgb_params)
    downstream_lgb_base_params["objective"] = downstream_objective
    if downstream_tweedie_power is not None:
        downstream_lgb_base_params["tweedie_variance_power"] = downstream_tweedie_power
    else:
        downstream_lgb_base_params.pop("tweedie_variance_power", None)

    store_feat_cfg = {
        "lags": [int(x) for x in feat_cfg.get("lags", DEFAULT_LAGS)],
        "min_lag": int(feat_cfg.get("min_lag", M5_FORECAST_HORIZON)),
        "rolling_windows": [
            int(w) for w in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS)
        ],
        "te_smoothing": float(feat_cfg.get("te_smoothing", 10.0)),
        "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
    }
    return {
        "base_lgb_params": base_lgb_params,
        "ab_n_est": ab_n_est,
        "ab_es": ab_es,
        "e06_variants": e06_variants,
        "e02_spec": e02_spec,
        "e03_spec": e03_spec,
        "e04_spec": e04_spec,
        "e05_spec": e05_spec,
        "downstream_spec": downstream_spec,
        "downstream_use_loo_te": downstream_use_loo_te,
        "downstream_objective": downstream_objective,
        "downstream_tweedie_power": downstream_tweedie_power,
        "downstream_lgb_base_params": downstream_lgb_base_params,
        "store_feat_cfg": store_feat_cfg,
    }


def build_experiment_context_fingerprints(
    exp_id: str,
    *,
    fp_cache: DatasetFingerprintCache,
    cfg: Mapping[str, Any],
    seed: int,
    weight_window_days: int,
    embargo_days: int,
    store_feat_cfg: Mapping[str, Any],
    specs_bundle: Mapping[str, Any] | None = None,
    e11_feature_names: Sequence[str] | None = None,
    dependency_fingerprints: Mapping[str, str] | None = None,
    candidate_names: Sequence[str] | None = None,
    candidate_exp_ids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Sinh context fingerprint production dùng chung cho `E01` và toàn bộ `E02..E13`."""
    norm_cfg = _normalize_stage4_config(cfg)
    s4_cfg = norm_cfg.get("stage4") or {}
    if exp_id == "E01":
        e01_lgb_cfg = norm_cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
        e01_params, e01_n_est, e01_es = _build_lgb_train_params(e01_lgb_cfg)
        e01_model_name = str(e01_lgb_cfg.get("model_name", "lightgbm_tweedie"))
        e01_seed = int(e01_params.get("random_state", seed))
        return fp_cache.experiment_context_fingerprints(
            exp_id="E01",
            model_name=e01_model_name,
            protocol_versions={
                "metric_version": WRMSSE_METRIC_VERSION,
                "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
                "structural_zero_version": "disabled",
            },
            feature_config={"feature_names": list(E01_FEATURE_NAMES)},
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

    bundle = (
        specs_bundle
        if specs_bundle is not None
        else build_stage4_experiment_specs(norm_cfg, seed)
    )
    base_lgb_params = bundle["base_lgb_params"]
    ab_n_est = bundle["ab_n_est"]
    ab_es = bundle["ab_es"]
    downstream_spec = bundle["downstream_spec"]
    downstream_objective = bundle["downstream_objective"]
    downstream_tweedie_power = bundle["downstream_tweedie_power"]
    downstream_lgb_base_params = bundle["downstream_lgb_base_params"]
    e06_variants = bundle["e06_variants"]
    feat_cfg = s4_cfg.get("features") or {}
    e11_e13_section = s4_cfg.get("e11_e13", {})
    ens_section = s4_cfg.get("ensemble", {})

    def _emit(
        mname: str,
        *,
        feature_spec: Stage4FeatureSpec | None = None,
        model_config: Mapping[str, Any] | None = None,
        deps: Mapping[str, str] | None = None,
        cands: Sequence[str] | None = None,
        uses_past_fold_selection: bool = False,
        require_rec: bool = False,
        require_ens_ver: bool = False,
        require_l9_w_ver: bool = False,
    ) -> dict[str, str]:
        p_vers: dict[str, Any] = {
            "metric_version": WRMSSE_METRIC_VERSION,
            "cv_protocol_version": TEMPORAL_CV_PROTOCOL_VERSION,
            "structural_zero_version": STRUCTURAL_ZERO_RULE_VERSION,
            "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
            **_feature_impl_versions_for_spec(feature_spec),
        }
        if require_rec:
            p_vers["reconciliation_version"] = RECONCILIATION_VERSION
        if require_ens_ver:
            p_vers["ensemble_selection_version"] = ENSEMBLE_SELECTION_VERSION
        if require_l9_w_ver:
            p_vers["l9_weight_window_version"] = L9_WEIGHT_WINDOW_VERSION
        return fp_cache.experiment_context_fingerprints(
            exp_id=exp_id,
            model_name=mname,
            protocol_versions=p_vers,
            feature_spec=feature_spec,
            feature_config=dict(store_feat_cfg) if feature_spec is not None else None,
            model_config=dict(model_config) if model_config is not None else None,
            seed=seed,
            weight_window_days=weight_window_days,
            embargo_days=embargo_days,
            dependency_fingerprints=dict(deps) if deps is not None else None,
            candidate_names=cands,
            uses_past_fold_selection=uses_past_fold_selection,
        )

    ab_mcfg = {
        "lgb_params": base_lgb_params,
        "n_estimators": ab_n_est,
        "early_stopping_rounds": ab_es,
    }
    if exp_id == "E02":
        return _emit("lightgbm_tweedie", feature_spec=bundle["e02_spec"], model_config=ab_mcfg)
    if exp_id == "E03":
        return _emit("lightgbm_tweedie", feature_spec=bundle["e03_spec"], model_config=ab_mcfg)
    if exp_id == "E04":
        return _emit("lightgbm_tweedie", feature_spec=bundle["e04_spec"], model_config=ab_mcfg)
    if exp_id == "E05":
        return _emit("lightgbm_tweedie", feature_spec=bundle["e05_spec"], model_config=ab_mcfg)

    for var in e06_variants:
        if str(var["exp_id"]) == exp_id:
            vobj = str(var["objective"])
            vpwr = var.get("tweedie_variance_power", None)
            m_name = (
                f"lightgbm_{vobj}"
                if vpwr is None
                else f"lightgbm_tweedie_{str(vpwr).replace('.', '')}"
            )
            v_params = dict(base_lgb_params)
            v_params["objective"] = vobj
            if vpwr is not None:
                v_params["tweedie_variance_power"] = float(vpwr)
            else:
                v_params.pop("tweedie_variance_power", None)
            return _emit(
                m_name,
                feature_spec=downstream_spec,
                model_config={
                    "lgb_params": v_params,
                    "n_estimators": ab_n_est,
                    "early_stopping_rounds": ab_es,
                },
            )

    if exp_id == "E07":
        return _emit(
            "catboost",
            feature_spec=downstream_spec,
            model_config={
                "catboost_cfg": dict(s4_cfg.get("catboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
    if exp_id == "E08":
        return _emit(
            "xgboost",
            feature_spec=downstream_spec,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
    if exp_id == "E09":
        return _emit(
            "lightgbm_tuned",
            feature_spec=downstream_spec,
            model_config={
                "base_lgb_params": downstream_lgb_base_params,
                "optuna_cfg": dict(s4_cfg.get("optuna", {})),
            },
        )
    if exp_id == "E10":
        c_ids = (
            list(candidate_exp_ids)
            if candidate_exp_ids is not None
            else list(ens_section.get("candidate_exp_ids", DEFAULT_E10_CANDIDATE_EXP_IDS))
        )
        return _emit(
            "oof_ensemble",
            model_config={
                "ensemble_cfg": {
                    "n_random_starts": int(ens_section.get("n_random_starts", 40)),
                    "max_opt_iter": int(ens_section.get("max_opt_iter", 200)),
                    "check_reconciliation": bool(ens_section.get("check_reconciliation", True)),
                    "calibration_bounds": list(
                        ens_section.get("calibration_bounds", [0.90, 1.10])
                    ),
                },
                "candidate_exp_ids": c_ids,
            },
            deps=dependency_fingerprints,
            cands=candidate_names,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
        )
    if exp_id == "E11":
        return _emit(
            "xgboost_trend",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
    if exp_id == "E11-DIR":
        sel_mono_cols = tuple(
            str(c) for c in e11_e13_section.get("selective_monotone_cols", SELECTIVE_MONO_COLS)
        )
        fnames = (
            list(e11_feature_names)
            if e11_feature_names is not None
            else E11_SPEC.feature_names(
                lags=store_feat_cfg["lags"],
                rolling_windows=store_feat_cfg["rolling_windows"],
            )
        )
        mono_vec = tuple(-1 if name in sel_mono_cols else 0 for name in fnames)
        dir_xgb_cfg = {**dict(s4_cfg.get("xgboost", {})), "monotone_constraints": mono_vec}
        return _emit(
            "xgboost_mono",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dir_xgb_cfg,
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
    if exp_id == "E12":
        e12_l9_lgbm_canon = _canonicalize_lgb_bagging_cfg(e11_e13_section.get("l9_lgbm"))
        return _emit(
            "l9_lightgbm_reconciled",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "l9_lgbm": e12_l9_lgbm_canon,
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            deps=dependency_fingerprints,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
    if exp_id == "E13":
        return _emit(
            "mlp_l9_entity_embeddings",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "e13_mlp": dict(e11_e13_section.get("e13_mlp", {})),
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            deps=dependency_fingerprints,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
    raise ValueError(f"Unsupported exp_id for context fingerprint builder: {exp_id!r}")


def run_stage4_suite(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
    experiments: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Điều phối chuỗi vòng lặp 1-biến Giai đoạn 4 (`E02..E13`) có lưu checkpoint theo thí nghiệm.

    Tuân thủ nghiêm ngặt quy tắc đổi 1 biến mỗi bước: các đặc trưng hoặc hàm mất mát bị
    `discard` sẽ không được mang sang thí nghiệm tiếp theo; OOF của mọi ứng viên đa họ mô hình
    (`E06..E09`) đều được lưu trong `models/` để phục vụ `E10`.
    """
    tok = _DEFER_CSV_SYNC_TO_SUITE.set(True)
    try:
        return _run_stage4_suite_impl(
            config=config,
            paths=paths,
            experiments=experiments,
            force=force,
        )
    finally:
        _DEFER_CSV_SYNC_TO_SUITE.reset(tok)


def _run_stage4_suite_impl(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
    experiments: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Thân thực thi `run_stage4_suite` chạy dưới ngữ cảnh trì hoãn đối chiếu CSV."""
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _normalize_stage4_config(_resolve_stage4_config(config, resolved_paths))
    resolved_paths = _apply_config_paths(resolved_paths, cfg, explicit_override=config)

    seed = int((cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    valid_end_day = _validate_valid_end_day(
        int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
    )
    prep_ram_tracker = PeakRamTracker(include_os_peak=False)
    prep_t0 = time.perf_counter()
    try:
        calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
            raw_dir=resolved_paths.raw_data_dir,
            valid_end_day=valid_end_day,
        )

        folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
        folds_path = resolved_paths.processed_data_dir / folds_filename
        if not folds_path.is_file():
            raise FileNotFoundError(
                f"Locked folds file not found at {folds_path}. Run Stage 3 data preparation first."
            )
        cv_cfg = cfg.get("cv") or {}
        embargo_days = _resolve_cv_embargo_days(cfg)
        folds_df = validate_locked_folds_frame(
            pd.read_csv(folds_path),
            valid_end_day=valid_end_day,
            embargo_days=embargo_days,
        )

        day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
        day_to_col = {int(d): idx for idx, d in enumerate(d_nums)}
        fold_splits = _extract_fold_splits(folds_df, day_to_col)

        s4_cfg = cfg.get("stage4") or {}
        feat_cfg = s4_cfg.get("features") or {}
        raw_lags = feat_cfg.get("lags", DEFAULT_LAGS)
        raw_min_lag = feat_cfg.get("min_lag", M5_FORECAST_HORIZON)
        raw_horizon = cv_cfg.get("horizon")
        required_min_lag = validate_direct_forecast_lag_bounds(
            raw_lags,
            raw_min_lag,
            fold_splits=fold_splits,
            d_nums=d_nums,
            horizon=raw_horizon,
            embargo_days=embargo_days,
        )

        sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
        price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
        evaluator = M5HierarchyMatrixEvaluator(sales_val_df)

        store = Stage4FeatureStore(
            sales_val_df=sales_val_df,
            calendar_df=calendar_df,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_cols=day_cols,
            lags=tuple(int(x) for x in raw_lags),
            min_lag=int(raw_min_lag),
            rolling_windows=tuple(
                int(w) for w in feat_cfg.get("rolling_windows", DEFAULT_ROLLING_WINDOWS)
            ),
            te_smoothing=float(feat_cfg.get("te_smoothing", 10.0)),
            event_dist_cap=float(feat_cfg.get("event_dist_cap", 30.0)),
            required_min_lag=required_min_lag,
        )
        prep_ram_tracker.sample()
    finally:
        prep_ram_tracker.stop()

    shared_prep_time_sec = float(time.perf_counter() - prep_t0)
    shared_prep_peak_ram_mb: float | None = (
        float(prep_ram_tracker.peak_mb)
        if (
            prep_ram_tracker.ram_status == "measured"
            and prep_ram_tracker.peak_mb is not None
            and prep_ram_tracker.peak_mb > 0.0
        )
        else None
    )
    shared_prep_ram_status = prep_ram_tracker.ram_status

    # Đọc mốc WRMSSE của E01 đồng bộ phiên bản công thức & giao thức CV làm điểm neo cho E02.
    # Tuyệt đối không âm thầm rơi về E01 legacy ở thư mục v1 hay dùng `+inf` khi thiếu E01.
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )
    fp_cache = DatasetFingerprintCache(
        sales_val_df=sales_val_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        d_nums=d_nums,
        calendar_df=calendar_df,
        day_cols=day_cols,
    )
    e01_lgb_cfg = cfg.get("baseline", {}).get("tier2_lightgbm_tweedie", {})
    e01_params, e01_n_est, e01_es = _build_lgb_train_params(e01_lgb_cfg)
    e01_model_name = str(e01_lgb_cfg.get("model_name", "lightgbm_tweedie"))
    specs_bundle = build_stage4_experiment_specs(cfg, seed)
    store_feat_cfg = {
        "lags": list(store.lags),
        "min_lag": int(store.min_lag),
        "rolling_windows": list(store.rolling_windows),
        "te_smoothing": float(store.te_smoothing),
        "event_dist_cap": float(store.event_dist_cap),
    }
    e01_ctx_fps = build_experiment_context_fingerprints(
        "E01",
        fp_cache=fp_cache,
        cfg=cfg,
        seed=seed,
        weight_window_days=weight_window_days,
        embargo_days=embargo_days,
        store_feat_cfg=store_feat_cfg,
        specs_bundle=specs_bundle,
    )
    e01_meta_path = resolved_paths.models_dir / "e01_lightgbm_tweedie_meta.json"
    verified_e00_session = _resolve_verified_e00_artifact(
        resolved_paths.models_dir,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        cfg=cfg,
        weight_window_days=weight_window_days,
        paths=resolved_paths,
        update_e00_artifacts=True,
        require_csv_sync=True,
    )
    if experiments is None:
        e00_status = verified_e00_session.get("status")
        e00_reason = str(verified_e00_session.get("reason") or "unknown")
        if e00_status == "missing":
            raise FileNotFoundError(
                f"Full-suite execution requires verified E00 baseline metadata inside "
                f"{resolved_paths.models_dir} (reason={e00_reason})."
            )
        if e00_status != "ok":
            raise ValueError(
                f"Full-suite execution requires valid verified E00 baseline artifact "
                f"(status={e00_status!r}, reason={e00_reason})."
            )
        if not verified_e00_session.get("inside_models_dir"):
            raise ValueError(
                f"Full-suite execution requires verified E00 metadata inside models_dir "
                f"({resolved_paths.models_dir}); containment check failed."
            )
    e01_meta = _resolve_baseline_e01_meta(
        e01_meta_path,
        evaluator=evaluator,
        sales_mat=sales_mat,
        price_mat=price_mat,
        fold_splits=fold_splits,
        weight_window_days=weight_window_days,
        require_cv_protocol_version=True,
        require_oof_fingerprint=True,
        require_artifact_contract=True,
        expected_save_models=True,
        require_csv_sync=True,
        expected_model_name=e01_model_name,
        expected_fit_context_sha256=e01_ctx_fps["fit_context_sha256"],
        expected_eval_context_sha256=e01_ctx_fps["eval_context_sha256"],
        paths=resolved_paths,
        update_artifacts_on_rescore=True,
        verified_e00_artifact=verified_e00_session,
    )
    e01_wrmsse = float(e01_meta["val_wrmsse_mean"])
    e01_actual_lgb_params = e01_meta.get("lgb_params") or e01_params
    e01_actual_objective = str(e01_actual_lgb_params.get("objective", "tweedie"))
    e01_actual_tweedie_power: float | None = (
        float(e01_actual_lgb_params["tweedie_variance_power"])
        if e01_actual_objective == "tweedie"
        and e01_actual_lgb_params.get("tweedie_variance_power") is not None
        else None
    )

    base_lgb_params: dict[str, Any] = specs_bundle["base_lgb_params"]
    ab_n_est = int(specs_bundle["ab_n_est"])
    ab_es = int(specs_bundle["ab_es"])
    e06_variants = specs_bundle["e06_variants"]
    e06_variant_ids = [str(v["exp_id"]) for v in e06_variants]
    selected = _normalize_selected_experiments(experiments, e06_variant_ids)

    # PT02-L1-01 (Phương án A — Giao thức v4): Cấu hình đặc trưng và hàm mất mát của từng
    # thí nghiệm được khai báo trước, độc lập hoàn toàn với điểm outer CV của các bước trước.
    # Điểm outer CV (`best_lgbm_wrmsse`, `best_single_wrmsse`, `keep/discard`) chỉ phục vụ
    # Lớp 3 (đối chứng, xếp hạng và lựa chọn triển khai sau CV), không bao giờ tác động ngược
    # vào cấu hình huấn luyện của bất kỳ fold nào.
    e02_spec = specs_bundle["e02_spec"]
    e03_spec = specs_bundle["e03_spec"]
    e04_spec = specs_bundle["e04_spec"]
    e05_spec = specs_bundle["e05_spec"]
    downstream_spec = specs_bundle["downstream_spec"]
    downstream_objective = specs_bundle["downstream_objective"]
    downstream_tweedie_power: float | None = specs_bundle["downstream_tweedie_power"]
    downstream_lgb_base_params = specs_bundle["downstream_lgb_base_params"]

    if "optuna" in s4_cfg or "E09" in selected:
        _validate_optuna_bagging_space(s4_cfg.get("optuna"), downstream_lgb_base_params)

    results: dict[str, Any] = {}
    cached_exp_ids: set[str] = set()
    invalid_cached_meta: dict[str, Path] = {}
    session_verified_oofs: dict[str, np.ndarray] = {}
    session_verified_cs: dict[str, dict[str, Any]] = {}
    best_lgbm_wrmsse = float(e01_wrmsse)
    best_single_wrmsse = float(e01_wrmsse)
    best_single_exp_id = "E01"
    # PT02-L2-07: Khởi tạo loss của LightGBM thắng từ bản ghi E01 thực tế,
    # tách biệt với cấu hình `downstream_objective` / `downstream_tweedie_power` chốt trước.
    best_objective = e01_actual_objective
    best_tweedie_power: float | None = e01_actual_tweedie_power
    best_lgbm_exp_id = "E01"

    def _validate_fold_scores_for_ranking(exp_id: str, res_obj: Mapping[str, Any] | None) -> None:
        if res_obj is None:
            return
        folds_raw = res_obj.get("fold_wrmsse")
        if not isinstance(folds_raw, list) or len(folds_raw) != len(fold_splits):
            raise ValueError(
                f"[{exp_id}] Invalid or missing fold_wrmsse ({folds_raw!r}); refusing to rank."
            )
        for idx, fv in enumerate(folds_raw):
            if not is_valid_finite_nonneg_number(fv):
                raise ValueError(
                    f"[{exp_id}] Invalid fold_wrmsse[{idx}] ({fv!r}); refusing to rank."
                )

    def _update_best_single(
        exp_id: str,
        score: Any,
        res_obj: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal best_single_wrmsse, best_single_exp_id
        if not is_valid_finite_nonneg_number(score):
            raise ValueError(
                f"[{exp_id}] Invalid val_wrmsse_mean ({score!r}); refusing to rank."
            )
        _validate_fold_scores_for_ranking(exp_id, res_obj)
        s_val = float(score)
        if s_val < best_single_wrmsse:
            best_single_wrmsse = s_val
            best_single_exp_id = exp_id

    def _update_best_lgbm(
        exp_id: str,
        score: Any,
        *,
        obj: str,
        pwr: float | None,
        res_obj: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal best_lgbm_wrmsse, best_lgbm_exp_id, best_objective, best_tweedie_power
        if not is_valid_finite_nonneg_number(score):
            raise ValueError(
                f"[{exp_id}] Invalid val_wrmsse_mean ({score!r}); refusing to rank."
            )
        _validate_fold_scores_for_ranking(exp_id, res_obj)
        s_val = float(score)
        if s_val < best_lgbm_wrmsse:
            best_lgbm_wrmsse = s_val
            best_lgbm_exp_id = exp_id
            best_objective = str(obj)
            best_tweedie_power = float(pwr) if (str(obj) == "tweedie" and pwr is not None) else None

    def _refresh_cached_baseline_comparison(
        exp_id: str,
        cached: dict[str, Any],
        *,
        reference_exp_id: str | None,
        reference_wrmsse: float | None,
        log_to_csv: bool = True,
    ) -> dict[str, Any]:
        """PT02-L1-12, PT02-L2-05 & PT04-L1-05: Tính lại delta/decision & đồng bộ CSV."""
        eval_rescored = bool(cached.pop("_eval_rescored", False))
        meta_p_str = cached.get("meta_path")
        meta_inside_models = False
        if meta_p_str:
            try:
                Path(meta_p_str).resolve().relative_to(resolved_paths.models_dir.resolve())
                meta_inside_models = True
            except ValueError:
                meta_inside_models = False
        else:
            meta_inside_models = True

        if reference_wrmsse is not None:
            ref_val = _validate_reference_wrmsse(reference_wrmsse, exp_id, reference_exp_id)
            cand_val = float(cached["val_wrmsse_mean"])
            new_delta = cand_val - ref_val
            new_decision: Literal["keep", "discard"] = "keep" if new_delta < 0.0 else "discard"

            old_ref_id = cached.get("reference_exp_id")
            old_ref_val = cached.get("reference_wrmsse")
            old_dec = cached.get("decision")
            old_delta = cached.get("delta_wrmsse")

            ref_changed = (
                eval_rescored
                or old_ref_id != reference_exp_id
                or not is_valid_finite_nonneg_number(old_ref_val)
                or abs(float(old_ref_val) - ref_val) > 1e-12
                or old_dec != new_decision
                or old_delta is None
                or abs(float(old_delta) - new_delta) > 1e-12
            )
            if ref_changed:
                cached["reference_exp_id"] = reference_exp_id
                cached["reference_wrmsse"] = float(ref_val)
                cached["delta_wrmsse"] = float(new_delta)
                cached["decision"] = new_decision
                if exp_id == "E10":
                    cached["best_single_wrmsse"] = float(ref_val)
                cached["notes"] = _rebuild_rescored_notes(exp_id, cached)

                if meta_p_str and meta_inside_models:
                    _atomic_write_json(
                        Path(meta_p_str),
                        _prepare_portable_meta_payload(cached, resolved_paths.root),
                    )
        elif eval_rescored and meta_p_str and meta_inside_models:
            _atomic_write_json(
                Path(meta_p_str),
                _prepare_portable_meta_payload(cached, resolved_paths.root),
            )

        if log_to_csv and meta_inside_models and not _DEFER_CSV_SYNC_TO_SUITE.get():
            record = _build_experiment_record_from_meta(exp_id, cached)
            csv_path = resolved_paths.reports_dir / "experiments.csv"
            if not _csv_row_matches_record(csv_path, record):
                log_experiment(
                    record,
                    csv_path,
                    use_mlflow=False,
                    replace_existing=True,
                )
        return cached

    def _build_ctx_fps(
        exp_id: str,
        model_name: str,
        *,
        feature_spec: Stage4FeatureSpec | None = None,
        model_config: dict[str, Any] | None = None,
        dependency_fingerprints: dict[str, str] | None = None,
        candidate_names: Sequence[str] | None = None,
        uses_past_fold_selection: bool = False,
        require_rec: bool = False,
        require_ens_ver: bool = False,
        require_l9_w_ver: bool = False,
    ) -> dict[str, str]:
        del model_name, feature_spec, uses_past_fold_selection
        del require_rec, require_ens_ver, require_l9_w_ver
        c_ids = (
            (model_config or {}).get("candidate_exp_ids")
            if exp_id == "E10" and isinstance(model_config, Mapping)
            else None
        )
        return build_experiment_context_fingerprints(
            exp_id,
            fp_cache=fp_cache,
            cfg=cfg,
            seed=seed,
            weight_window_days=weight_window_days,
            embargo_days=embargo_days,
            store_feat_cfg=store_feat_cfg,
            specs_bundle=specs_bundle,
            e11_feature_names=(
                store.feature_names_for_spec(E11_SPEC) if exp_id == "E11-DIR" else None
            ),
            dependency_fingerprints=dependency_fingerprints,
            candidate_names=candidate_names,
            candidate_exp_ids=c_ids,
        )

    def _run_or_load(
        exp_id: str,
        model_name: str,
        runner: Any,
        meta_filename: str | None = None,
        *,
        expected_input_fingerprints: dict[str, str] | None = None,
        expected_candidate_names: Sequence[str] | None = None,
        require_raw_oof_fingerprint: bool = False,
        context_fingerprints: dict[str, str] | None = None,
        reference_exp_id: str | None = None,
        reference_wrmsse: float | None = None,
        rescore_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        slug = _exp_id_slug(exp_id)
        meta_p = resolved_paths.models_dir / (meta_filename or f"{slug}_{model_name}_meta.json")
        require_sz = exp_id not in {"E00", "E01"}
        require_rec = exp_id in {"E10", "E12", "E13"}
        require_ens_ver = exp_id in {"E10", "E12", "E13"}
        require_l9_w_ver = exp_id in {"E12", "E13"}
        base_rc: dict[str, Any] = {
            "sales_val_df": sales_val_df,
            "cfg": cfg,
            "day_wm_yr_wk": store.day_wm_yr_wk,
            "models_dir": resolved_paths.models_dir,
            "verified_e00": verified_e00_session,
        }
        if rescore_context:
            base_rc.update(rescore_context)
        cached = (
            None
            if (force and exp_id in selected)
            else _try_load_cached_meta(
                meta_p,
                price_mat=price_mat,
                fold_splits=fold_splits,
                require_release_zero_compliance=require_sz,
                require_reconciliation_version=require_rec,
                require_cv_protocol_version=True,
                require_ensemble_selection_version=require_ens_ver,
                require_l9_weight_window_version=require_l9_w_ver,
                require_oof_fingerprint=True,
                expected_input_fingerprints=expected_input_fingerprints,
                expected_candidate_names=expected_candidate_names,
                require_raw_oof_fingerprint=require_raw_oof_fingerprint,
                require_optuna_study=(exp_id == "E09"),
                expected_save_models=(False if exp_id in {"E10", "E12"} else True),
                require_artifact_contract=True,
                expected_exp_id=exp_id,
                expected_model_name=model_name,
                expected_fit_context_sha256=(
                    context_fingerprints.get("fit_context_sha256")
                    if context_fingerprints
                    else None
                ),
                expected_selection_context_sha256=(
                    context_fingerprints.get("selection_context_sha256")
                    if context_fingerprints
                    else None
                ),
                expected_eval_context_sha256=(
                    context_fingerprints.get("eval_context_sha256")
                    if context_fingerprints
                    else None
                ),
                evaluator=evaluator,
                sales_mat=sales_mat,
                weight_window_days=weight_window_days,
                rescore_context=base_rc,
            )
        )
        if cached is not None:
            if isinstance(base_rc.get("_loaded_oof_arr"), np.ndarray):
                session_verified_oofs[exp_id] = base_rc["_loaded_oof_arr"]
            if isinstance(base_rc.get("_verified_cs_diag"), Mapping):
                session_verified_cs[exp_id] = dict(base_rc["_verified_cs_diag"])
            cached = _refresh_cached_baseline_comparison(
                exp_id,
                cached,
                reference_exp_id=reference_exp_id,
                reference_wrmsse=reference_wrmsse,
                log_to_csv=True,
            )
            cached_exp_ids.add(exp_id)
            print(
                f"[{exp_id}] Loaded cached result: WRMSSE={cached['val_wrmsse_mean']:.4f} "
                f"({cached['decision']})",
                flush=True,
            )
            return cached
        if not (force and exp_id in selected) and meta_p.is_file():
            invalid_cached_meta[exp_id] = meta_p
        if exp_id not in selected:
            return None
        if force:
            _cleanup_checkpoint_dir(_fold_checkpoint_dir(resolved_paths, exp_id, model_name))
            ckpt_root = resolved_paths.models_dir / ".checkpoints"
            if ckpt_root.is_dir():
                for db_p in sorted(ckpt_root.glob(f"{slug}_optuna*.db")):
                    _unlink_optuna_db_and_sidecars(
                        db_p,
                        fold_id=-1,
                        study_name=f"{slug}_force_cleanup",
                    )
                for suffix in ("-wal", "-shm", "-journal"):
                    for sc_p in sorted(ckpt_root.glob(f"{slug}_optuna*.db{suffix}")):
                        try:
                            sc_p.unlink(missing_ok=True)
                        except OSError as exc:
                            raise RuntimeError(
                                f"[{exp_id}] Failed to clean orphaned Optuna sidecar {sc_p}: {exc}"
                            ) from exc
        fresh_oof_sink: dict[str, tuple[np.ndarray, str]] = {}
        sink_tok = _ACTIVE_SESSION_OOF_SINK.set(fresh_oof_sink)
        try:
            out = runner()
        finally:
            _ACTIVE_SESSION_OOF_SINK.reset(sink_tok)
        if isinstance(out, Mapping):
            sink_entry = fresh_oof_sink.get(exp_id)
            if sink_entry is not None and sink_entry[1] == out.get("oof_sha256"):
                session_verified_oofs[exp_id] = sink_entry[0]
            if exp_id in _COLD_START_DIAG_EXP_IDS and isinstance(
                out.get("cold_start_diagnostics"), Mapping
            ):
                session_verified_cs[exp_id] = dict(out["cold_start_diagnostics"])
        cached_exp_ids.discard(exp_id)
        invalid_cached_meta.pop(exp_id, None)
        return out

    def _prereqs_satisfied(required_ids: Sequence[str]) -> bool:
        """PT02-L2-05: Chỉ cho phép tải gián tiếp cache khi đủ mọi thí nghiệm phụ thuộc."""
        return all(req in results for req in required_ids)

    def _require_prereqs(exp_id: str, required_ids: Sequence[str]) -> None:
        invalid = [
            req for req in required_ids if req in invalid_cached_meta and req not in results
        ]
        if invalid:
            raise ValueError(
                f"Cannot run {exp_id}: prerequisite experiment(s) {invalid} failed cache/OOF "
                f"integrity validation in {resolved_paths.models_dir} "
                f"({[str(invalid_cached_meta[r]) for r in invalid]}). "
                "Regenerate or restore the invalidated prerequisite(s) first."
            )
        missing = [req for req in required_ids if req not in results]
        if missing:
            raise FileNotFoundError(
                f"Cannot run {exp_id} without completed/cached prerequisite experiment(s) "
                f"{missing} in {resolved_paths.models_dir}. Run prerequisite Stage 4 "
                "experiments first so comparison baselines and dependencies remain faithful."
            )

    # --- E02: Lọc số 0 cấu trúc (SKU chưa mở bán) ---
    e02_ctx = _build_ctx_fps(
        "E02",
        "lightgbm_tweedie",
        feature_spec=e02_spec,
        model_config={
            "lgb_params": base_lgb_params,
            "n_estimators": ab_n_est,
            "early_stopping_rounds": ab_es,
        },
    )
    e02_ref_wrmsse, e02_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
    e02_res = _run_or_load(
        "E02",
        "lightgbm_tweedie",
        lambda: run_lgbm_experiment(
            exp_id="E02",
            hypothesis="Loc so 0 cau truc (chi giu dong SKU da mo ban trong Train fold)",
            model_name="lightgbm_tweedie",
            spec=e02_spec,
            lgb_params=base_lgb_params,
            n_estimators=ab_n_est,
            early_stopping_rounds=ab_es,
            store=store,
            evaluator=evaluator,
            fold_splits=fold_splits,
            cfg=cfg,
            paths=resolved_paths,
            reference_wrmsse=e02_ref_wrmsse,
            reference_exp_id=e02_ref_id,
            enforce_release_zero_mask=True,
            context_fingerprints=e02_ctx,
        ),
        context_fingerprints=e02_ctx,
        reference_exp_id=e02_ref_id,
        reference_wrmsse=e02_ref_wrmsse,
    )
    if e02_res is not None:
        results["E02"] = e02_res
        _update_best_single("E02", e02_res["val_wrmsse_mean"], e02_res)
        _update_best_lgbm(
            "E02",
            e02_res["val_wrmsse_mean"],
            obj=str(base_lgb_params["objective"]),
            pwr=base_lgb_params.get("tweedie_variance_power"),
            res_obj=e02_res,
        )

    # --- E03: Bổ sung đặc trưng trễ & trượt nhân quả (lag >= 28) ---
    if "E03" in selected:
        _require_prereqs("E03", ("E02",))
    if "E03" in selected or _prereqs_satisfied(("E02",)):
        e03_ctx = _build_ctx_fps(
            "E03",
            "lightgbm_tweedie",
            feature_spec=e03_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e03_ref_wrmsse, e03_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e03_res = _run_or_load(
            "E03",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E03",
                hypothesis=(
                    "Them CausalLagRolling "
                    "(lag>=28, roll_mean/std/max, zero_rate, days_since_sale)"
                ),
                model_name="lightgbm_tweedie",
                spec=e03_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e03_ref_wrmsse,
                reference_exp_id=e03_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e03_ctx,
            ),
            context_fingerprints=e03_ctx,
            reference_exp_id=e03_ref_id,
            reference_wrmsse=e03_ref_wrmsse,
        )
        if e03_res is not None:
            results["E03"] = e03_res
            _update_best_single("E03", e03_res["val_wrmsse_mean"], e03_res)
            _update_best_lgbm(
                "E03",
                e03_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e03_res,
            )

    # --- E04: Bổ sung InFoldTargetEncoder (LOO nội fold, L1.2) ---
    if "E04" in selected:
        _require_prereqs("E04", ("E02", "E03"))
    if "E04" in selected or _prereqs_satisfied(("E02", "E03")):
        e04_ctx = _build_ctx_fps(
            "E04",
            "lightgbm_tweedie",
            feature_spec=e04_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e04_ref_wrmsse, e04_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e04_res = _run_or_load(
            "E04",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E04",
                hypothesis=(
                    "Them InFoldTargetEncoder LOO noi fold "
                    "(item x store, dept x store x wday, item x wday, item x event)"
                ),
                model_name="lightgbm_tweedie",
                spec=e04_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e04_ref_wrmsse,
                reference_exp_id=e04_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e04_ctx,
            ),
            context_fingerprints=e04_ctx,
            reference_exp_id=e04_ref_id,
            reference_wrmsse=e04_ref_wrmsse,
        )
        if e04_res is not None:
            results["E04"] = e04_res
            _update_best_single("E04", e04_res["val_wrmsse_mean"], e04_res)
            _update_best_lgbm(
                "E04",
                e04_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e04_res,
            )

    # --- E05: Bổ sung tương tác giá nhân quả, lịch chu kỳ & SNAP × cat_id ---
    if "E05" in selected:
        _require_prereqs("E05", ("E02", "E03", "E04"))
    if "E05" in selected or _prereqs_satisfied(("E02", "E03", "E04")):
        e05_ctx = _build_ctx_fps(
            "E05",
            "lightgbm_tweedie",
            feature_spec=e05_spec,
            model_config={
                "lgb_params": base_lgb_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        e05_ref_wrmsse, e05_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e05_res = _run_or_load(
            "E05",
            "lightgbm_tweedie",
            lambda: run_lgbm_experiment(
                exp_id="E05",
                hypothesis=(
                    "Them dac trung gia nhan qua (rel_to_hist/max/dept, momentum_7d), "
                    "tuong tac SNAP x cat_id va khoang cach su kien"
                ),
                model_name="lightgbm_tweedie",
                spec=e05_spec,
                lgb_params=base_lgb_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e05_ref_wrmsse,
                reference_exp_id=e05_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e05_ctx,
            ),
            context_fingerprints=e05_ctx,
            reference_exp_id=e05_ref_id,
            reference_wrmsse=e05_ref_wrmsse,
        )
        if e05_res is not None:
            results["E05"] = e05_res
            _update_best_single("E05", e05_res["val_wrmsse_mean"], e05_res)
            _update_best_lgbm(
                "E05",
                e05_res["val_wrmsse_mean"],
                obj=str(base_lgb_params["objective"]),
                pwr=base_lgb_params.get("tweedie_variance_power"),
                res_obj=e05_res,
            )

    # --- E06: Thử nghiệm hàm mất mát (Tweedie p=1.1 vs p=1.2 vs Poisson) ---
    for var in e06_variants:
        vid = str(var["exp_id"])
        if vid in selected:
            _require_prereqs(vid, ("E02", "E03", "E04", "E05"))
        if vid not in selected and not _prereqs_satisfied(("E02", "E03", "E04", "E05")):
            continue
        vobj = str(var["objective"])
        vpwr = var.get("tweedie_variance_power", None)
        vlabel = str(var.get("label", vobj))
        m_name = (
            f"lightgbm_{vobj}"
            if vpwr is None
            else f"lightgbm_tweedie_{str(vpwr).replace('.', '')}"
        )
        v_params = dict(base_lgb_params)
        v_params["objective"] = vobj
        if vpwr is not None:
            v_params["tweedie_variance_power"] = float(vpwr)
        else:
            v_params.pop("tweedie_variance_power", None)

        v_ctx = _build_ctx_fps(
            vid,
            m_name,
            feature_spec=downstream_spec,
            model_config={
                "lgb_params": v_params,
                "n_estimators": ab_n_est,
                "early_stopping_rounds": ab_es,
            },
        )
        ref_before = best_lgbm_wrmsse
        ref_exp_before = best_lgbm_exp_id
        v_res = _run_or_load(
            vid,
            m_name,
            lambda _vid=vid,
            _m_name=m_name,
            _v_params=v_params,
            _vlabel=vlabel,
            _ref=ref_before,
            _ref_exp=ref_exp_before,
            _v_ctx=v_ctx: run_lgbm_experiment(
                exp_id=_vid,
                hypothesis=(
                    f"Thu nghiem ham mat mat {_vlabel} so voi moc tot nhat "
                    "tren cung bo dac trung"
                ),
                model_name=_m_name,
                spec=downstream_spec,
                lgb_params=_v_params,
                n_estimators=ab_n_est,
                early_stopping_rounds=ab_es,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=_ref,
                extra_note="OOF retained for E10 loss diversity",
                reference_exp_id=_ref_exp,
                enforce_release_zero_mask=True,
                context_fingerprints=_v_ctx,
            ),
            context_fingerprints=v_ctx,
            reference_exp_id=ref_exp_before,
            reference_wrmsse=ref_before,
        )
        if v_res is not None:
            results[vid] = v_res
            _update_best_single(vid, v_res["val_wrmsse_mean"], v_res)
            _update_best_lgbm(
                vid,
                v_res["val_wrmsse_mean"],
                obj=vobj,
                pwr=float(vpwr) if vpwr is not None else None,
                res_obj=v_res,
            )

    # --- E07: Đổi họ mô hình sang CatBoost trên bộ đặc trưng & loss khai báo trước ---
    if "E07" in selected:
        _require_prereqs("E07", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E07" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        e07_ctx = _build_ctx_fps(
            "E07",
            "catboost",
            feature_spec=downstream_spec,
            model_config={
                "catboost_cfg": dict(s4_cfg.get("catboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e07_ref_wrmsse, e07_ref_id = best_single_wrmsse, best_single_exp_id
        e07_res = _run_or_load(
            "E07",
            "catboost",
            lambda: run_catboost_experiment(
                exp_id="E07",
                hypothesis=(
                    "Doi ho mo hinh sang CatBoost (Oblivious Trees) tren bo dac trung co dinh"
                ),
                spec=downstream_spec,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e07_ref_wrmsse,
                reference_exp_id=e07_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e07_ctx,
            ),
            context_fingerprints=e07_ctx,
            reference_exp_id=e07_ref_id,
            reference_wrmsse=e07_ref_wrmsse,
        )
        if e07_res is not None:
            results["E07"] = e07_res
            _update_best_single("E07", e07_res["val_wrmsse_mean"], e07_res)

    # --- E08: Đổi họ mô hình sang XGBoost trên bộ đặc trưng & loss khai báo trước ---
    if "E08" in selected:
        _require_prereqs("E08", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E08" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        e08_ctx = _build_ctx_fps(
            "E08",
            "xgboost",
            feature_spec=downstream_spec,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e08_ref_wrmsse, e08_ref_id = best_single_wrmsse, best_single_exp_id
        e08_res = _run_or_load(
            "E08",
            "xgboost",
            lambda: run_xgboost_experiment(
                exp_id="E08",
                hypothesis=(
                    "Doi ho mo hinh sang XGBoost (Depth-wise Hist) tren bo dac trung co dinh"
                ),
                spec=downstream_spec,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e08_ref_wrmsse,
                reference_exp_id=e08_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e08_ctx,
            ),
            context_fingerprints=e08_ctx,
            reference_exp_id=e08_ref_id,
            reference_wrmsse=e08_ref_wrmsse,
        )
        if e08_res is not None:
            results["E08"] = e08_res
            _update_best_single("E08", e08_res["val_wrmsse_mean"], e08_res)

    # --- E09: Tinh chỉnh siêu tham số Optuna (LightGBM, TPESampler(seed=42)) ---
    if "E09" in selected:
        _validate_optuna_bagging_space(s4_cfg.get("optuna"), downstream_lgb_base_params)
        _require_prereqs("E09", ("E02", "E03", "E04", "E05", *e06_variant_ids))
    if "E09" in selected or _prereqs_satisfied(("E02", "E03", "E04", "E05", *e06_variant_ids)):
        _validate_optuna_bagging_space(s4_cfg.get("optuna"), downstream_lgb_base_params)
        e09_ctx = _build_ctx_fps(
            "E09",
            "lightgbm_tuned",
            feature_spec=downstream_spec,
            model_config={
                "base_lgb_params": downstream_lgb_base_params,
                "optuna_cfg": dict(s4_cfg.get("optuna", {})),
            },
        )
        e09_ref_wrmsse, e09_ref_id = best_lgbm_wrmsse, best_lgbm_exp_id
        e09_res = _run_or_load(
            "E09",
            "lightgbm_tuned",
            lambda: run_optuna_lgbm_experiment(
                exp_id="E09",
                hypothesis=(
                    "Tinh chinh sieu tham so LightGBM bang Optuna TPESampler(seed=42) "
                    "long nhau theo tung fold tren inner_val"
                ),
                spec=downstream_spec,
                base_lgb_params=downstream_lgb_base_params,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e09_ref_wrmsse,
                reference_exp_id=e09_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e09_ctx,
                force_fresh_study=bool(force and "E09" in selected),
            ),
            context_fingerprints=e09_ctx,
            reference_exp_id=e09_ref_id,
            reference_wrmsse=e09_ref_wrmsse,
        )
        if e09_res is not None:
            results["E09"] = e09_res
            _update_best_lgbm(
                "E09",
                e09_res["val_wrmsse_mean"],
                obj=downstream_objective,
                pwr=downstream_tweedie_power,
                res_obj=e09_res,
            )
            _update_best_single("E09", e09_res["val_wrmsse_mean"], e09_res)

    # --- E10: OOF Blending (Strict Past-Only Temporal) + Kiểm chứng Reconciliation ---
    if "E10" in selected:
        # PT02-L1-02: Tuyệt đối KHÔNG chèn `best_lgbm_exp_id` từ outer CV vào danh sách ứng viên.
        # - Thiếu khóa `candidate_exp_ids`: dùng danh sách mặc định cố định khai báo trước.
        # - Khóa có mặt nhưng bằng `null` hoặc rỗng hoặc sai ID: báo `ValueError` tường minh.
        ens_section = s4_cfg.get("ensemble", {})
        if "candidate_exp_ids" in ens_section:
            raw_cfg_cands = ens_section.get("candidate_exp_ids")
            if raw_cfg_cands is None:
                raise ValueError(
                    "Invalid stage4.ensemble.candidate_exp_ids: got null. "
                    "Omit the key to use the fixed default candidate list "
                    f"{list(DEFAULT_E10_CANDIDATE_EXP_IDS)} or pass a non-empty list."
                )
            if not isinstance(raw_cfg_cands, (list, tuple)) or len(raw_cfg_cands) == 0:
                raise ValueError(
                    "Invalid stage4.ensemble.candidate_exp_ids: expected a non-empty list of "
                    f"experiment IDs, got {raw_cfg_cands!r}."
                )
            raw_cand_ids = list(raw_cfg_cands)
        else:
            raw_cand_ids = list(DEFAULT_E10_CANDIDATE_EXP_IDS)

        valid_e10_cands = {"E02", "E03", "E04", "E05", *e06_variant_ids, "E07", "E08", "E09"}
        cand_ids_cfg = list(dict.fromkeys(str(c).strip() for c in raw_cand_ids if str(c).strip()))
        if not cand_ids_cfg:
            raise ValueError("stage4.ensemble.candidate_exp_ids resolved to an empty list.")
        unknown_cands = [cid for cid in cand_ids_cfg if cid not in valid_e10_cands]
        if unknown_cands:
            raise ValueError(
                f"Unknown or unsupported E10 candidate_exp_ids: {unknown_cands}. "
                f"Allowed candidates: {sorted(valid_e10_cands)}."
            )

        invalid_cands = [
            cid for cid in cand_ids_cfg if cid in invalid_cached_meta and cid not in results
        ]
        if invalid_cands:
            raise ValueError(
                f"Cannot run E10: candidate experiment(s) {invalid_cands} failed cache/OOF "
                f"integrity validation in {resolved_paths.models_dir} "
                f"({[str(invalid_cached_meta[c]) for c in invalid_cands]}). "
                "Refusing to drop corrupted candidate(s) silently."
            )

        missing_cands = [cid for cid in cand_ids_cfg if cid not in results]
        if missing_cands:
            raise FileNotFoundError(
                f"Cannot run E10 OOF blend: missing candidate experiment(s) {missing_cands} "
                f"from configured candidate_exp_ids={cand_ids_cfg} in {resolved_paths.models_dir}. "
                "Refusing to silently drop missing candidates."
            )

        candidate_oof_paths: dict[str, Path] = {}
        candidate_oof_fingerprints: dict[str, str] = {}
        missing_oof_cands: list[str] = []
        for cid in cand_ids_cfg:
            oof_p = _resolve_artifact_path(
                results[cid].get("oof_path"),
                resolved_paths.models_dir,
            )
            if oof_p is None:
                missing_oof_cands.append(cid)
            else:
                cand_key = f"{cid}_{results[cid]['model_name']}"
                candidate_oof_paths[cand_key] = oof_p
                candidate_oof_fingerprints[cand_key] = compute_file_sha256(oof_p)

        if missing_oof_cands:
            raise FileNotFoundError(
                f"Cannot run E10 OOF blend: missing OOF artifact file(s) for candidate(s) "
                f"{missing_oof_cands} in {resolved_paths.models_dir}."
            )

        e10_ctx = _build_ctx_fps(
            "E10",
            "oof_ensemble",
            model_config={
                "ensemble_cfg": {
                    "n_random_starts": int(ens_section.get("n_random_starts", 40)),
                    "max_opt_iter": int(ens_section.get("max_opt_iter", 200)),
                    "check_reconciliation": bool(ens_section.get("check_reconciliation", True)),
                    "calibration_bounds": list(ens_section.get("calibration_bounds", [0.90, 1.10])),
                },
                "candidate_exp_ids": cand_ids_cfg,
            },
            dependency_fingerprints=candidate_oof_fingerprints,
            candidate_names=list(candidate_oof_paths.keys()),
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
        )
        e10_ref_wrmsse, e10_ref_id = best_single_wrmsse, best_single_exp_id

        def _run_e10() -> dict[str, Any]:
            io_ram_tracker = PeakRamTracker(include_os_peak=False)
            io_t0 = time.perf_counter()
            try:
                candidate_oofs = {
                    k: np.load(p, allow_pickle=False) for k, p in candidate_oof_paths.items()
                }
                io_ram_tracker.sample()
            finally:
                io_ram_tracker.stop()
            io_dt = float(time.perf_counter() - io_t0)
            io_peak_raw = io_ram_tracker.observed_peak_mb
            if (
                io_ram_tracker.ram_status == "measured"
                and io_peak_raw is not None
                and io_peak_raw > 0.0
            ):
                io_peak_mb: float | None = float(io_peak_raw)
                io_ram_st = "measured"
            else:
                io_peak_mb = None
                io_ram_st = (
                    io_ram_tracker.ram_status
                    if io_ram_tracker.ram_status != "measured"
                    else "unavailable"
                )
            e10_out = run_e10_oof_blend_and_reconciliation(
                candidate_oofs=candidate_oofs,
                sales_val_df=sales_val_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                best_single_wrmsse=e10_ref_wrmsse,
                day_wm_yr_wk=store.day_wm_yr_wk,
                baseline_oof=(
                    verified_e00_session["oof_arr"]
                    if verified_e00_session.get("status") == "ok"
                    else None
                ),
                candidate_oof_fingerprints=candidate_oof_fingerprints,
                reference_exp_id=e10_ref_id,
                context_fingerprints=e10_ctx,
                verified_e00=verified_e00_session,
            )
            e10_out["required_oof_io_runtime_sec"] = io_dt
            e10_out["required_oof_io_peak_ram_mb"] = io_peak_mb
            e10_out["required_oof_io_ram_status"] = io_ram_st
            return e10_out

        e10_res = _run_or_load(
            "E10",
            "oof_ensemble",
            _run_e10,
            expected_input_fingerprints=candidate_oof_fingerprints,
            expected_candidate_names=list(candidate_oof_paths.keys()),
            context_fingerprints=e10_ctx,
            reference_exp_id=e10_ref_id,
            reference_wrmsse=e10_ref_wrmsse,
            rescore_context={"candidate_oof_paths": candidate_oof_paths},
        )
        if e10_res is not None:
            results["E10"] = e10_res

    # --- E11: XGBoost Tweedie với lịch sự kiện đầy đủ + 4 đặc trưng xu hướng/nghi hết hàng ---
    e00_oof_for_cs: np.ndarray | None = (
        verified_e00_session["oof_arr"]
        if verified_e00_session.get("status") == "ok"
        else None
    )

    if "E11" in selected:
        _require_prereqs("E11", ("E08",))
    if "E11" in selected or _prereqs_satisfied(("E08",)):
        e11_ref = float(results["E08"]["val_wrmsse_mean"])
        e11_ref_id = "E08"
        e11_ctx = _build_ctx_fps(
            "E11",
            "xgboost_trend",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dict(s4_cfg.get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e11_res = _run_or_load(
            "E11",
            "xgboost_trend",
            lambda: run_xgboost_experiment(
                exp_id="E11",
                hypothesis="Full calendar days_to_next_event + 4 causal trend/stockout features",
                spec=E11_SPEC,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=e11_ref,
                model_name="xgboost_trend",
                baseline_oof=e00_oof_for_cs,
                reference_exp_id=e11_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e11_ctx,
                verified_e00=verified_e00_session,
            ),
            context_fingerprints=e11_ctx,
            reference_exp_id=e11_ref_id,
            reference_wrmsse=e11_ref,
        )
        if e11_res is not None:
            results["E11"] = e11_res
            _update_best_single("E11", e11_res["val_wrmsse_mean"], e11_res)

    # --- E11-DIR: Ràng buộc đơn điệu chọn lọc (-1) trên 3 cột giá tương đối ---
    if "E11-DIR" in selected:
        _require_prereqs("E11-DIR", ("E11",))
    if "E11-DIR" in selected or _prereqs_satisfied(("E11",)):
        sel_mono_cols = tuple(
            str(c)
            for c in s4_cfg.get("e11_e13", {}).get("selective_monotone_cols", SELECTIVE_MONO_COLS)
        )
        e11_fnames = store.feature_names_for_spec(E11_SPEC)
        mono_vec = tuple(-1 if name in sel_mono_cols else 0 for name in e11_fnames)
        dir_cfg = _deep_merge(cfg, {"stage4": {"xgboost": {"monotone_constraints": mono_vec}}})
        e11_dir_ref = float(results["E11"]["val_wrmsse_mean"])
        e11_dir_ref_id = "E11"
        e11_dir_ctx = _build_ctx_fps(
            "E11-DIR",
            "xgboost_mono",
            feature_spec=E11_SPEC,
            model_config={
                "xgboost_cfg": dict(dir_cfg.get("stage4", {}).get("xgboost", {})),
                "objective_name": downstream_objective,
                "tweedie_power": downstream_tweedie_power,
            },
        )
        e11_dir_res = _run_or_load(
            "E11-DIR",
            "xgboost_mono",
            lambda: run_xgboost_experiment(
                exp_id="E11-DIR",
                hypothesis="Selective monotone constraints (-1) on relative price columns",
                spec=E11_SPEC,
                objective_name=downstream_objective,
                tweedie_power=downstream_tweedie_power,
                store=store,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=dir_cfg,
                paths=resolved_paths,
                reference_wrmsse=e11_dir_ref,
                model_name="xgboost_mono",
                baseline_oof=e00_oof_for_cs,
                reference_exp_id=e11_dir_ref_id,
                enforce_release_zero_mask=True,
                context_fingerprints=e11_dir_ctx,
                verified_e00=verified_e00_session,
            ),
            context_fingerprints=e11_dir_ctx,
            reference_exp_id=e11_dir_ref_id,
            reference_wrmsse=e11_dir_ref,
        )
        if e11_dir_res is not None:
            if (
                "E11-DIR" in cached_exp_ids
                and e11_dir_res.get("dir_diagnostics") is None
                and e11_dir_res.get("save_models") is True
            ):
                e11_dir_oof_p = _resolve_artifact_path(
                    e11_dir_res.get("oof_path"),
                    resolved_paths.models_dir,
                )
                if e11_dir_oof_p is not None and e11_dir_oof_p.is_file():
                    e11_dir_oof_arr = np.load(e11_dir_oof_p, allow_pickle=False)
                    dir_diag_cfg = dict(s4_cfg.get("dir_diagnostics", {}))
                    e11_dir_res["dir_diagnostics"] = compute_e11_dir_diagnostics(
                        exp_id="E11-DIR",
                        meta=e11_dir_res,
                        store=store,
                        spec=E11_SPEC,
                        fold_splits=fold_splits,
                        oof_arr=e11_dir_oof_arr,
                        price_mat=price_mat,
                        folds=dir_diag_cfg.get("folds"),
                        sampling_mode=str(dir_diag_cfg.get("sampling_mode", "full_eligible")),
                        sample_size=dir_diag_cfg.get("sample_size"),
                        seed=seed,
                        price_cut_factor=float(dir_diag_cfg.get("price_cut_factor", 0.8)),
                        oof_parity_tol=float(dir_diag_cfg.get("oof_parity_tol", 1e-4)),
                        tie_tol=float(dir_diag_cfg.get("tie_tol", 0.0)),
                        selective_monotone_cols=sel_mono_cols,
                        enforce_release_zero_mask=True,
                        models_dir=resolved_paths.models_dir,
                    )
                    e11_dir_res["notes"] = _rebuild_rescored_notes("E11-DIR", e11_dir_res)
                    e11_dir_rec = _build_experiment_record_from_meta("E11-DIR", e11_dir_res)
                    e11_dir_meta_p = e11_dir_res.get("meta_path")
                    e11_dir_inside_models = False
                    if e11_dir_meta_p:
                        try:
                            Path(e11_dir_meta_p).resolve().relative_to(
                                resolved_paths.models_dir.resolve()
                            )
                            e11_dir_inside_models = True
                        except ValueError:
                            e11_dir_inside_models = False
                    if e11_dir_meta_p and e11_dir_inside_models:
                        _atomic_write_json(
                            Path(e11_dir_meta_p),
                            _prepare_portable_meta_payload(e11_dir_res, resolved_paths.root),
                        )
                    if (
                        e11_dir_inside_models
                        and e11_dir_res.get("log_to_csv") is not False
                        and not _DEFER_CSV_SYNC_TO_SUITE.get()
                    ):
                        e11_dir_csv = resolved_paths.reports_dir / "experiments.csv"
                        if not _csv_row_matches_record(e11_dir_csv, e11_dir_rec):
                            log_experiment(
                                e11_dir_rec,
                                e11_dir_csv,
                                use_mlflow=False,
                                replace_existing=True,
                            )
            results["E11-DIR"] = e11_dir_res
            _update_best_single("E11-DIR", e11_dir_res["val_wrmsse_mean"], e11_dir_res)

    # --- E12: LightGBM Tweedie L9 (Store x Dept) + Reconciliation theo thời gian ---
    if "E12" in selected:
        _require_prereqs("E12", ("E08",))
    e08_oof_p_for_l9: Path | None = None
    e08_oof_sha256: str | None = None
    if "E08" in results:
        e08_oof_p_for_l9 = _resolve_artifact_path(
            results["E08"].get("oof_path"),
            resolved_paths.models_dir,
        )
        if e08_oof_p_for_l9 is not None:
            e08_oof_sha256 = compute_file_sha256(e08_oof_p_for_l9)
    l9_expected_inputs: dict[str, str] | None = (
        {"base_e08": e08_oof_sha256} if e08_oof_sha256 is not None else {"base_e08": ""}
    )
    e11_e13_section = s4_cfg.get("e11_e13", {})

    if "E12" in selected or (_prereqs_satisfied(("E08",)) and e08_oof_p_for_l9 is not None):
        e12_l9_lgbm_canon = _canonicalize_lgb_bagging_cfg(e11_e13_section.get("l9_lgbm"))
        e12_ctx = _build_ctx_fps(
            "E12",
            "l9_lightgbm_reconciled",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "l9_lgbm": e12_l9_lgbm_canon,
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            dependency_fingerprints=l9_expected_inputs,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
        e12_ref_wrmsse = float(results["E08"]["val_wrmsse_mean"])

        def _run_e12() -> dict[str, Any]:
            if e08_oof_p_for_l9 is None:
                raise FileNotFoundError(
                    f"Cannot run E12: E08 OOF file not found in {resolved_paths.models_dir}."
                )
            io_ram_tracker = PeakRamTracker(include_os_peak=False)
            io_t0 = time.perf_counter()
            try:
                e08_oof_arr = np.load(e08_oof_p_for_l9, allow_pickle=False)
                io_ram_tracker.sample()
            finally:
                io_ram_tracker.stop()
            io_dt = float(time.perf_counter() - io_t0)
            io_peak_raw = io_ram_tracker.observed_peak_mb
            if (
                io_ram_tracker.ram_status == "measured"
                and io_peak_raw is not None
                and io_peak_raw > 0.0
            ):
                io_peak_mb: float | None = float(io_peak_raw)
                io_ram_st = "measured"
            else:
                io_peak_mb = None
                io_ram_st = (
                    io_ram_tracker.ram_status
                    if io_ram_tracker.ram_status != "measured"
                    else "unavailable"
                )
            e12_out = run_e12_l9_reconciliation(
                base_oof=e08_oof_arr,
                sales_val_df=sales_val_df,
                calendar_df=calendar_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_cols=day_cols,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=float(results["E08"]["val_wrmsse_mean"]),
                save_models=False,
                day_wm_yr_wk=store.day_wm_yr_wk,
                baseline_oof=(
                    verified_e00_session["oof_arr"]
                    if verified_e00_session.get("status") == "ok"
                    else None
                ),
                base_oof_fingerprint=e08_oof_sha256,
                reference_exp_id="E08",
                context_fingerprints=e12_ctx,
                verified_e00=verified_e00_session,
            )
            e12_out["required_oof_io_runtime_sec"] = io_dt
            e12_out["required_oof_io_peak_ram_mb"] = io_peak_mb
            e12_out["required_oof_io_ram_status"] = io_ram_st
            return e12_out

        e12_res = _run_or_load(
            "E12",
            "l9_lightgbm_reconciled",
            _run_e12,
            meta_filename="e12_l9_reconciled_meta.json",
            expected_input_fingerprints=l9_expected_inputs,
            require_raw_oof_fingerprint=True,
            context_fingerprints=e12_ctx,
            reference_exp_id="E08",
            reference_wrmsse=e12_ref_wrmsse,
            rescore_context={"base_e08_oof_path": e08_oof_p_for_l9},
        )
        if e12_res is not None:
            results["E12"] = e12_res

    # --- E13: PyTorch Residual MLP + Entity Embeddings L9 + Reconciliation theo thời gian ---
    if "E13" in selected:
        _require_prereqs("E13", ("E08", "E12"))
    if "E13" in selected or (_prereqs_satisfied(("E08", "E12")) and e08_oof_p_for_l9 is not None):
        e13_ctx = _build_ctx_fps(
            "E13",
            "mlp_l9_entity_embeddings",
            model_config={
                "l9_dataset": dict(e11_e13_section.get("l9_dataset", {})),
                "e13_mlp": dict(e11_e13_section.get("e13_mlp", {})),
                "event_dist_cap": float(feat_cfg.get("event_dist_cap", 30.0)),
            },
            dependency_fingerprints=l9_expected_inputs,
            uses_past_fold_selection=True,
            require_rec=True,
            require_ens_ver=True,
            require_l9_w_ver=True,
        )
        e13_ref_wrmsse = float(results["E12"]["val_wrmsse_mean"])

        def _run_e13() -> dict[str, Any]:
            if e08_oof_p_for_l9 is None:
                raise FileNotFoundError(
                    f"Cannot run E13: E08 OOF file not found in {resolved_paths.models_dir}."
                )
            io_ram_tracker = PeakRamTracker(include_os_peak=False)
            io_t0 = time.perf_counter()
            try:
                e08_oof_arr = np.load(e08_oof_p_for_l9, allow_pickle=False)
                io_ram_tracker.sample()
            finally:
                io_ram_tracker.stop()
            io_dt = float(time.perf_counter() - io_t0)
            io_peak_raw = io_ram_tracker.observed_peak_mb
            if (
                io_ram_tracker.ram_status == "measured"
                and io_peak_raw is not None
                and io_peak_raw > 0.0
            ):
                io_peak_mb: float | None = float(io_peak_raw)
                io_ram_st = "measured"
            else:
                io_peak_mb = None
                io_ram_st = (
                    io_ram_tracker.ram_status
                    if io_ram_tracker.ram_status != "measured"
                    else "unavailable"
                )
            e13_out = run_e13_mlp_l9_reconciliation(
                base_oof=e08_oof_arr,
                sales_val_df=sales_val_df,
                calendar_df=calendar_df,
                sales_mat=sales_mat,
                price_mat=price_mat,
                day_cols=day_cols,
                evaluator=evaluator,
                fold_splits=fold_splits,
                cfg=cfg,
                paths=resolved_paths,
                reference_wrmsse=float(results["E12"]["val_wrmsse_mean"]),
                save_models=True,
                day_wm_yr_wk=store.day_wm_yr_wk,
                baseline_oof=(
                    verified_e00_session["oof_arr"]
                    if verified_e00_session.get("status") == "ok"
                    else None
                ),
                base_oof_fingerprint=e08_oof_sha256,
                reference_exp_id="E12",
                context_fingerprints=e13_ctx,
                verified_e00=verified_e00_session,
            )
            e13_out["required_oof_io_runtime_sec"] = io_dt
            e13_out["required_oof_io_peak_ram_mb"] = io_peak_mb
            e13_out["required_oof_io_ram_status"] = io_ram_st
            return e13_out

        e13_res = _run_or_load(
            "E13",
            "mlp_l9_entity_embeddings",
            _run_e13,
            meta_filename="e13_mlp_l9_meta.json",
            expected_input_fingerprints=l9_expected_inputs,
            require_raw_oof_fingerprint=True,
            context_fingerprints=e13_ctx,
            reference_exp_id="E12",
            reference_wrmsse=e13_ref_wrmsse,
            rescore_context={"base_e08_oof_path": e08_oof_p_for_l9},
        )
        if e13_res is not None:
            results["E13"] = e13_res

    ens_cfg_for_rb = s4_cfg.get("ensemble", {})
    if "candidate_exp_ids" in ens_cfg_for_rb and isinstance(
        ens_cfg_for_rb.get("candidate_exp_ids"), (list, tuple)
    ):
        configured_e10_cands: list[str] | None = list(
            dict.fromkeys(
                str(c).strip()
                for c in ens_cfg_for_rb["candidate_exp_ids"]
                if str(c).strip()
            )
        )
    elif "candidate_exp_ids" not in ens_cfg_for_rb:
        configured_e10_cands = list(DEFAULT_E10_CANDIDATE_EXP_IDS)
    else:
        configured_e10_cands = None

    thresholds = dict(cfg.get("satisficing_thresholds") or {})
    e00_oof_for_eligibility: np.ndarray | None = (
        verified_e00_session["oof_arr"]
        if verified_e00_session.get("status") == "ok"
        else None
    )
    cs_recent_weeks_cfg, cs_max_ratio_cfg, cs_cfg_ok_suite = _resolve_cold_start_config(
        thresholds
    )
    cs_eval_ctx_sha: str | None = None
    if (
        cs_cfg_ok_suite
        and verified_e00_session.get("status") == "ok"
        and store.day_wm_yr_wk is not None
    ):
        cs_eval_ctx_sha = _compute_cold_start_eval_context_sha256(
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_wm_yr_wk=store.day_wm_yr_wk,
            fold_splits=fold_splits,
            sku_order_sha256=evaluator.sku_order_sha256,
            hierarchy_sha256=evaluator.hierarchy_sha256,
            e00_eval_context_sha256=verified_e00_session.get("eval_context_sha256"),
            seasonality=verified_e00_session.get("seasonality"),
            recent_weeks=cs_recent_weeks_cfg,
            max_ratio=cs_max_ratio_cfg,
        )

    eligible_exp_ids: list[str] = []
    eligibility_summary: dict[str, dict[str, Any]] = {}
    best_eligible_exp_id: str | None = None
    best_eligible_wrmsse: float | None = None
    for eid, exp_res in results.items():
        if not isinstance(exp_res, dict):
            continue
        was_cached = eid in cached_exp_ids
        if not was_cached:
            rb = compute_experiment_runtime_breakdown(
                eid,
                exp_res,
                results,
                shared_prep_time_sec=shared_prep_time_sec,
                shared_prep_warm=True,
                configured_candidate_exp_ids=configured_e10_cands,
                resource_metrics_origin="measured_in_run",
                required_oof_io_runtime_sec=exp_res.get("required_oof_io_runtime_sec"),
                expected_n_folds=len(fold_splits),
            )
            ram_b = compute_experiment_ram_breakdown(
                eid,
                exp_res,
                results,
                shared_prep_peak_ram_mb=shared_prep_peak_ram_mb,
                shared_prep_ram_status=shared_prep_ram_status,
                configured_candidate_exp_ids=configured_e10_cands,
                resource_metrics_origin="measured_in_run",
                required_oof_io_peak_ram_mb=exp_res.get("required_oof_io_peak_ram_mb"),
                required_oof_io_ram_status=exp_res.get("required_oof_io_ram_status"),
                expected_n_folds=len(fold_splits),
            )
            exp_res["runtime_breakdown"] = rb
            exp_res["ram_breakdown"] = ram_b
            exp_res["resource_metrics_origin"] = "measured_in_run"
        else:
            existing_rb = exp_res.get("runtime_breakdown")
            raw_orig_prep = (
                existing_rb.get("shared_prep_time_sec")
                if isinstance(existing_rb, Mapping)
                else None
            )
            parsed_orig_prep = _parse_valid_nonneg_float(raw_orig_prep)
            prep_valid_raw = (
                existing_rb.get("prep_valid") if isinstance(existing_rb, Mapping) else None
            )
            prep_valid_ok = prep_valid_raw is None or (
                isinstance(prep_valid_raw, (bool, np.bool_)) and bool(prep_valid_raw)
            )
            preserve_obs_rt = False
            if eid != "E00" and isinstance(existing_rb, Mapping) and not prep_valid_ok:
                if raw_orig_prep is not None and parsed_orig_prep is None:
                    orig_prep_time = raw_orig_prep
                    orig_prep_warm = False
                else:
                    orig_prep_time = None
                    orig_prep_warm = False
                    preserve_obs_rt = True
            else:
                orig_prep_time = raw_orig_prep
                orig_prep_warm = (
                    bool(existing_rb.get("shared_prep_warm", False))
                    if isinstance(existing_rb, Mapping) and orig_prep_time is not None
                    else False
                )
            rb = compute_experiment_runtime_breakdown(
                eid,
                exp_res,
                results,
                shared_prep_time_sec=orig_prep_time,
                shared_prep_warm=orig_prep_warm,
                configured_candidate_exp_ids=configured_e10_cands,
                resource_metrics_origin="preserved_from_original_fit",
                expected_n_folds=len(fold_splits),
            )
            if preserve_obs_rt and isinstance(existing_rb, Mapping):
                rb_obs = _parse_valid_nonneg_float(rb.get("observed_cv_runtime_sec"))
                obs_rt_cands = [
                    v
                    for v in (
                        rb_obs,
                        _parse_valid_nonneg_float(existing_rb.get("observed_cv_runtime_sec")),
                    )
                    if v is not None
                ]
                if parsed_orig_prep is not None:
                    obs_rt_cands.append((rb_obs or 0.0) + parsed_orig_prep)
                if obs_rt_cands:
                    rb["observed_cv_runtime_sec"] = float(max(obs_rt_cands))
            rb["current_session_shared_prep_time_sec"] = shared_prep_time_sec

            existing_ram_b = exp_res.get("ram_breakdown")
            if (
                isinstance(existing_ram_b, Mapping)
                and "shared_prep_peak_ram_mb" in existing_ram_b
            ):
                orig_prep_ram_mb = existing_ram_b.get("shared_prep_peak_ram_mb")
                orig_prep_ram_st = existing_ram_b.get("shared_prep_ram_status")
                if orig_prep_ram_st is None:
                    orig_prep_ram_st = (
                        "measured"
                        if _parse_valid_pos_float(orig_prep_ram_mb) is not None
                        else "unavailable"
                    )
            else:
                orig_prep_ram_mb = None
                orig_prep_ram_st = "unavailable"
            ram_b = compute_experiment_ram_breakdown(
                eid,
                exp_res,
                results,
                shared_prep_peak_ram_mb=orig_prep_ram_mb,
                shared_prep_ram_status=orig_prep_ram_st,
                configured_candidate_exp_ids=configured_e10_cands,
                resource_metrics_origin="preserved_from_original_fit",
                expected_n_folds=len(fold_splits),
            )
            if (
                eid != "E00"
                and isinstance(existing_ram_b, Mapping)
                and str(orig_prep_ram_st or "").strip().lower()
                in _UNMEASURED_RESOURCE_HINTS
            ):
                ram_obs_cands = [
                    v
                    for v in (
                        _parse_valid_pos_float(ram_b.get("observed_cv_peak_ram_mb")),
                        _parse_valid_pos_float(
                            existing_ram_b.get("observed_cv_peak_ram_mb")
                        ),
                        _parse_valid_pos_float(orig_prep_ram_mb),
                    )
                    if v is not None
                ]
                if ram_obs_cands:
                    ram_b["observed_cv_peak_ram_mb"] = float(max(ram_obs_cands))
            ram_b["current_session_shared_prep_peak_ram_mb"] = shared_prep_peak_ram_mb
            ram_b["current_session_shared_prep_ram_status"] = shared_prep_ram_status

            exp_res["runtime_breakdown"] = rb
            exp_res["ram_breakdown"] = ram_b
            exp_res["resource_metrics_origin"] = "preserved_from_original_fit"

        elig = _assess_experiment_eligibility(
            eid,
            exp_res,
            thresholds,
            baseline_oof=e00_oof_for_eligibility,
            sales_mat=sales_mat,
            price_mat=price_mat,
            day_wm_yr_wk=store.day_wm_yr_wk,
            fold_splits=fold_splits,
            models_dir=resolved_paths.models_dir,
            verified_e00=verified_e00_session,
            verified_oof_arr=session_verified_oofs.get(eid),
            verified_cold_start_eval=session_verified_cs.get(eid),
            cold_start_eval_ctx_sha256=cs_eval_ctx_sha,
            evaluator=evaluator,
            cfg=cfg,
        )
        meta_p_str = exp_res.get("meta_path")
        if meta_p_str:
            try:
                meta_p_resolved = Path(meta_p_str).resolve()
                meta_p_resolved.relative_to(resolved_paths.models_dir.resolve())
                _atomic_write_json(
                    meta_p_resolved,
                    _prepare_portable_meta_payload(exp_res, resolved_paths.root),
                )
                if exp_res.get("log_to_csv") is not False and not _DEFER_CSV_SYNC_TO_SUITE.get():
                    sync_rec = _build_experiment_record_from_meta(eid, exp_res)
                    csv_path = resolved_paths.reports_dir / "experiments.csv"
                    if not _csv_row_matches_record(csv_path, sync_rec):
                        log_experiment(
                            sync_rec,
                            csv_path,
                            use_mlflow=False,
                            replace_existing=True,
                        )
            except ValueError:
                pass
        w_val = exp_res.get("val_wrmsse_mean")
        eligibility_summary[eid] = {
            "model_eligibility": elig["model_eligibility"],
            "statuses": dict(elig["statuses"]),
            "serving_artifact_mode": elig["serving_artifact_mode"],
            "val_wrmsse_mean": (float(w_val) if is_valid_finite_nonneg_number(w_val) else None),
        }
        if isinstance(elig.get("cold_start_summary"), Mapping):
            eligibility_summary[eid]["cold_start_summary"] = dict(
                elig["cold_start_summary"]
            )
        if elig["model_eligibility"] == "ELIGIBLE":
            eligible_exp_ids.append(eid)
            if is_valid_finite_nonneg_number(w_val):
                wf = float(w_val)
                if best_eligible_wrmsse is None or wf < best_eligible_wrmsse:
                    best_eligible_wrmsse = wf
                    best_eligible_exp_id = eid

    verified_csv_records: list[ExperimentRecord] = []
    if verified_e00_session.get("status") == "ok":
        e00_rec_obj = verified_e00_session.get("record")
        if isinstance(e00_rec_obj, ExperimentRecord):
            verified_csv_records.append(e00_rec_obj)
        elif (
            verified_e00_session.get("inside_models_dir")
            and isinstance(verified_e00_session.get("meta"), Mapping)
            and verified_e00_session["meta"].get("log_to_csv") is not False
        ):
            verified_csv_records.append(
                _build_e00_experiment_record(verified_e00_session["meta"])
            )

    e01_inside_models = False
    try:
        e01_meta_path.resolve().relative_to(resolved_paths.models_dir.resolve())
        e01_inside_models = True
    except ValueError:
        e01_inside_models = False
    if e01_inside_models and e01_meta.get("log_to_csv") is not False:
        verified_csv_records.append(_build_experiment_record_from_meta("E01", e01_meta))

    for eid, exp_res in results.items():
        if not isinstance(exp_res, Mapping) or exp_res.get("log_to_csv") is False:
            continue
        meta_p_str = exp_res.get("meta_path")
        if not meta_p_str:
            continue
        try:
            Path(meta_p_str).resolve().relative_to(resolved_paths.models_dir.resolve())
        except ValueError:
            continue
        verified_csv_records.append(_build_experiment_record_from_meta(eid, exp_res))

    if experiments is None:
        expected_csv_ids: list[str] = []
        models_dir_resolved = resolved_paths.models_dir.resolve()

        e00_valid_excl = (
            verified_e00_session.get("status") == "ok"
            and bool(verified_e00_session.get("inside_models_dir"))
            and isinstance(verified_e00_session.get("meta"), Mapping)
            and verified_e00_session["meta"].get("log_to_csv") is False
        )
        if not e00_valid_excl:
            expected_csv_ids.append("E00")

        e01_valid_excl = e01_inside_models and e01_meta.get("log_to_csv") is False
        if not e01_valid_excl:
            expected_csv_ids.append("E01")

        stage4_catalog_ids = (
            "E02",
            "E03",
            "E04",
            "E05",
            *e06_variant_ids,
            "E07",
            "E08",
            "E09",
            "E10",
            "E11",
            "E11-DIR",
            "E12",
            "E13",
        )
        for eid in stage4_catalog_ids:
            exp_res = results.get(eid)
            is_valid_excl = False
            if isinstance(exp_res, Mapping) and exp_res.get("log_to_csv") is False:
                meta_p_str = exp_res.get("meta_path")
                if meta_p_str:
                    try:
                        Path(meta_p_str).resolve().relative_to(models_dir_resolved)
                        is_valid_excl = True
                    except ValueError:
                        is_valid_excl = False
            if not is_valid_excl:
                expected_csv_ids.append(eid)

        if expected_csv_ids:
            _reconcile_experiments_csv(
                resolved_paths.reports_dir / "experiments.csv",
                verified_csv_records,
                full_suite=True,
                expected_exp_ids=expected_csv_ids,
            )
    elif verified_csv_records:
        _reconcile_experiments_csv(
            resolved_paths.reports_dir / "experiments.csv",
            verified_csv_records,
            full_suite=False,
        )

    return {
        "experiments": results,
        "final_feature_spec": asdict(downstream_spec),
        "best_lgbm_exp_id": best_lgbm_exp_id,
        "best_lgbm_wrmsse": float(best_lgbm_wrmsse),
        "best_single_exp_id": best_single_exp_id,
        "best_single_wrmsse": float(best_single_wrmsse),
        "best_eligible_exp_id": best_eligible_exp_id,
        "best_eligible_wrmsse": best_eligible_wrmsse,
        "eligible_exp_ids": eligible_exp_ids,
        "eligibility_summary": eligibility_summary,
        "best_objective": best_objective,
        "best_tweedie_power": best_tweedie_power,
        "downstream_objective": downstream_objective,
        "downstream_tweedie_power": downstream_tweedie_power,
        "stage4_selection_protocol_version": STAGE4_SELECTION_PROTOCOL_VERSION,
        "shared_prep_time_sec": shared_prep_time_sec,
        "shared_prep_peak_ram_mb": shared_prep_peak_ram_mb,
        "shared_prep_ram_status": shared_prep_ram_status,
        "ram_unit": "MiB",
        "ram_measurement_scope": "shared_process_tree_rss",
    }


def migrate_v2_metadata_integrity(
    paths: M5Paths | None = None,
    *,
    verify_scores: bool = True,
    tol: float = 1e-6,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Di trú an toàn & idempotent cho metadata v2: chấm lại E00 fallback và gắn SHA-256.

    Nguyên tắc an toàn:
    - Mọi fingerprint được cache tin cậy chỉ được ghi khi `verify_scores=True` và toàn bộ
      kiểm tra điểm WRMSSE v2, structural-zero và dự báo phụ thuộc (E10 blend, E12/E13
      reconciliation từ E08 + raw L9, E00 fallback) đều đạt.
    - Khi `verify_scores=False`: chạy ở chế độ CHỈ ĐỌC & CHẨN ĐOÁN — không ghi metadata,
      không cập nhật bất kỳ fingerprint nào trên đĩa, phát cảnh báo rõ kết quả chưa xác minh.
    - Lập kế hoạch và xác minh trọn bộ trước khi ghi (two-phase): nếu một mô hình phụ thuộc
      thất bại, không có tệp metadata nào bị cập nhật dở dang.
    """
    base_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _resolve_stage4_config(config, base_paths)
    resolved_paths = (
        _apply_config_paths(base_paths, cfg, explicit_override=config)
        if paths is None or config is not None
        else base_paths
    )
    models_dir = resolved_paths.models_dir
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    meta_files = sorted(models_dir.glob("*_meta.json"))
    if not meta_files:
        raise FileNotFoundError(f"No *_meta.json files found in {models_dir}")

    unverified_warning: str | None = None
    if not verify_scores:
        unverified_warning = (
            "migrate_v2_metadata_integrity(verify_scores=False) is running in read-only "
            "diagnostic mode: scores and dependent forecasts are NOT verified and NO "
            "metadata or cache fingerprints will be written to disk."
        )
        warnings.warn(unverified_warning, UserWarning, stacklevel=2)

    sales_mat: np.ndarray | None = None
    price_mat: np.ndarray | None = None
    evaluator: M5HierarchyMatrixEvaluator | None = None
    fold_splits: list[dict[str, Any]] | None = None
    sales_val_df: pd.DataFrame | None = None
    weight_window_days = validate_positive_int_config(
        cfg.get("cv", {}).get("weight_window_days", M5_FORECAST_HORIZON),
        "weight_window_days",
    )

    if verify_scores:
        valid_end_day = _validate_valid_end_day(
            int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))
        )
        calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
            raw_dir=resolved_paths.raw_data_dir,
            valid_end_day=valid_end_day,
        )
        folds_filename = str(cfg.get("cv", {}).get("folds_filename", "folds.csv"))
        folds_path = resolved_paths.processed_data_dir / folds_filename
        embargo_days = _resolve_cv_embargo_days(cfg)
        folds_df = validate_locked_folds_frame(
            pd.read_csv(folds_path),
            valid_end_day=valid_end_day,
            embargo_days=embargo_days,
        )
        day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
        day_to_col_idx = {int(d): idx for idx, d in enumerate(d_nums)}
        fold_splits = _extract_fold_splits(folds_df, day_to_col_idx)
        sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32, copy=False)
        price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
        evaluator = M5HierarchyMatrixEvaluator(sales_val_df[list(HIERARCHY_METADATA_COLS)])

    loaded_meta: dict[str, tuple[Path, dict[str, Any]]] = {}
    oof_paths_by_id: dict[str, Path] = {}
    oof_sha_by_id: dict[str, str] = {}

    for mp in meta_files:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid metadata at {mp}: expected JSON object, got {type(payload).__name__}"
            )
        exp_id = str(payload.get("exp_id", ""))
        if not exp_id:
            continue
        if payload.get("metric_version") != WRMSSE_METRIC_VERSION:
            raise ValueError(
                f"[{exp_id}] Cannot migrate metadata with incompatible metric_version="
                f"{payload.get('metric_version')!r} (expected {WRMSSE_METRIC_VERSION!r})"
            )
        oof_p = _resolve_artifact_path(payload.get("oof_path"), mp.parent)
        if oof_p is None:
            raise FileNotFoundError(f"[{exp_id}] OOF file not found for {mp}")
        oof_arr = np.load(oof_p, allow_pickle=False)
        if (
            not isinstance(oof_arr, np.ndarray)
            or not np.issubdtype(oof_arr.dtype, np.number)
            or np.issubdtype(oof_arr.dtype, np.complexfloating)
            or oof_arr.ndim != 3
            or not np.isfinite(oof_arr).all()
        ):
            raise ValueError(f"[{exp_id}] OOF array is invalid or non-finite: {oof_p}")

        if verify_scores:
            assert sales_mat is not None and price_mat is not None
            assert evaluator is not None and fold_splits is not None
            if (
                oof_arr.shape[0] != len(fold_splits)
                or oof_arr.shape[1] != sales_mat.shape[0]
                or not all(oof_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
            ):
                raise ValueError(
                    f"[{exp_id}] OOF shape mismatch for {oof_p}: got {oof_arr.shape}, "
                    f"expected ({len(fold_splits)}, {sales_mat.shape[0]}, horizon)"
                )
            recomputed_folds: list[float] = []
            for f_pos, sp in enumerate(fold_splits):
                ev = evaluator.evaluate_fold(
                    train_sales_2d=sales_mat[:, sp["train_idx"]],
                    train_prices_2d=price_mat[:, sp["train_idx"]],
                    val_true_2d=sales_mat[:, sp["val_idx"]],
                    val_pred_2d=oof_arr[f_pos],
                    weight_window_days=weight_window_days,
                )
                recomputed_folds.append(float(ev["wrmsse"]))
            raw_stored_folds = payload.get("fold_wrmsse")
            if not isinstance(raw_stored_folds, list) or len(raw_stored_folds) != len(
                recomputed_folds
            ):
                raise ValueError(f"[{exp_id}] Stored fold_wrmsse length mismatch or invalid type")
            stored_folds: list[float] = []
            for v in raw_stored_folds:
                if v is None or isinstance(v, bool):
                    raise ValueError(f"[{exp_id}] Invalid stored fold_wrmsse entry: {v!r}")
                fv = float(v)
                if not np.isfinite(fv):
                    raise ValueError(f"[{exp_id}] Non-finite stored fold_wrmsse entry: {v!r}")
                stored_folds.append(fv)
            stored_mean_raw = payload.get("val_wrmsse_mean")
            if stored_mean_raw is None or isinstance(stored_mean_raw, bool):
                raise ValueError(f"[{exp_id}] Invalid stored val_wrmsse_mean: {stored_mean_raw!r}")
            stored_mean = float(stored_mean_raw)
            if not np.isfinite(stored_mean):
                raise ValueError(f"[{exp_id}] Non-finite stored val_wrmsse_mean: {stored_mean!r}")
            max_fold_diff = max(
                abs(a - b) for a, b in zip(recomputed_folds, stored_folds)
            )
            mean_diff = abs(float(np.mean(recomputed_folds)) - stored_mean)
            if (
                not np.isfinite(max_fold_diff)
                or not np.isfinite(mean_diff)
                or max_fold_diff > tol
                or mean_diff > tol
            ):
                raise ValueError(
                    f"[{exp_id}] Refusing to certify stale metadata: WRMSSE mismatch "
                    f"(max_fold_diff={max_fold_diff:.2e}, mean_diff={mean_diff:.2e})"
                )
            need_sz = exp_id not in {"E00", "E01"}
            if need_sz:
                audit = audit_oof_release_zero_compliance(oof_arr, price_mat, fold_splits)
                if not audit["compliant"]:
                    raise ValueError(
                        f"[{exp_id}] Refusing to certify metadata: structural-zero audit failed "
                        f"(n_unreleased_nonzero={audit['n_unreleased_nonzero']})"
                    )

        loaded_meta[exp_id] = (mp, payload)
        oof_paths_by_id[exp_id] = oof_p
        oof_sha_by_id[exp_id] = compute_file_sha256(oof_p)

    report: dict[str, Any] = {
        "models_dir": str(models_dir),
        "verified": bool(verify_scores),
        "read_only": not bool(verify_scores),
        "status": "verified_and_applied" if verify_scores else "unverified_read_only",
        "warning": unverified_warning,
        "updated_files": [],
        "unchanged_files": [],
        "planned_updates": [],
        "e00_fallback_before": None,
        "e00_fallback_after": None,
        "fingerprints": dict(oof_sha_by_id),
    }

    # Precompute L9 group codes & price masks if E12 or E13 need reconciliation verification.
    group_codes: np.ndarray | None = None
    price_val_masks: list[np.ndarray] | None = None
    if verify_scores and any(eid in loaded_meta for eid in ("E12", "E13")):
        assert sales_val_df is not None and price_mat is not None and fold_splits is not None
        _, group_codes = _build_l9_metadata(sales_val_df)
        price_val_masks = [
            np.isfinite(price_mat[:, sp["val_idx"]]) & (price_mat[:, sp["val_idx"]] > 0.0)
            for sp in fold_splits
        ]

    # Phase 1: Lập kế hoạch & xác minh toàn bộ mô hình trước khi ghi bất kỳ tệp nào.
    planned_writes: list[tuple[Path, dict[str, Any]]] = []
    unchanged_candidates: list[str] = []

    for exp_id, (mp, orig_payload) in sorted(loaded_meta.items()):
        new_payload = dict(orig_payload)
        new_payload["oof_sha256"] = oof_sha_by_id[exp_id]
        new_payload["fingerprint_algorithm"] = OOF_FINGERPRINT_ALGORITHM

        # --- E00: chấm lại fallback 28 ngày bằng WRMSSE v2 và gắn fallback_oof_sha256 ---
        if exp_id == "E00" and orig_payload.get("fallback_oof_path"):
            fb_p = _resolve_artifact_path(orig_payload.get("fallback_oof_path"), mp.parent)
            if fb_p is None:
                raise FileNotFoundError(f"[E00] Fallback OOF file not found: {orig_payload}")
            fb_arr = np.load(fb_p, allow_pickle=False)
            if fb_arr.ndim != 3 or not np.isfinite(fb_arr).all() or float(np.min(fb_arr)) < 0.0:
                raise ValueError(
                    "[E00] Fallback OOF is invalid or has negative/non-finite cells"
                )
            report["e00_fallback_before"] = {
                "fallback_fold_wrmsse": list(orig_payload.get("fallback_fold_wrmsse", [])),
                "fallback_val_wrmsse_mean": orig_payload.get("fallback_val_wrmsse_mean"),
                "fallback_val_wrmsse_std": orig_payload.get("fallback_val_wrmsse_std"),
            }
            if verify_scores:
                assert sales_mat is not None and price_mat is not None
                assert evaluator is not None and fold_splits is not None
                if (
                    fb_arr.shape[0] != len(fold_splits)
                    or fb_arr.shape[1] != sales_mat.shape[0]
                    or not all(fb_arr.shape[2] == len(sp["val_idx"]) for sp in fold_splits)
                ):
                    raise ValueError(f"[E00] Fallback OOF shape mismatch: {fb_arr.shape}")
                fb_folds: list[float] = []
                for f_pos, sp in enumerate(fold_splits):
                    fb_ev = evaluator.evaluate_fold(
                        train_sales_2d=sales_mat[:, sp["train_idx"]],
                        train_prices_2d=price_mat[:, sp["train_idx"]],
                        val_true_2d=sales_mat[:, sp["val_idx"]],
                        val_pred_2d=fb_arr[f_pos],
                        weight_window_days=weight_window_days,
                    )
                    fb_folds.append(float(fb_ev["wrmsse"]))
                fb_mean = float(np.mean(fb_folds))
                fb_std = float(np.std(fb_folds, ddof=0))
                new_payload["fallback_fold_wrmsse"] = fb_folds
                new_payload["fallback_val_wrmsse_mean"] = fb_mean
                new_payload["fallback_val_wrmsse_std"] = fb_std
                report["e00_fallback_after"] = {
                    "fallback_fold_wrmsse": fb_folds,
                    "fallback_val_wrmsse_mean": fb_mean,
                    "fallback_val_wrmsse_std": fb_std,
                }
            new_payload["fallback_oof_sha256"] = compute_file_sha256(fb_p)

        # --- E10: xác minh tái tạo ensemble từ các candidate OOF trước khi gắn fingerprint ---
        if exp_id == "E10":
            cand_names = list(orig_payload.get("candidate_names") or [])
            if not cand_names:
                raise ValueError("[E10] Missing candidate_names in metadata")
            cand_fps: dict[str, str] = {}
            cand_arrays: list[np.ndarray] = []
            for cname in cand_names:
                cid = cname.split("_", 1)[0]
                if cid not in oof_paths_by_id:
                    raise FileNotFoundError(
                        f"[E10] Candidate OOF for {cname!r} (id={cid}) not found in {models_dir}"
                    )
                cand_fps[cname] = oof_sha_by_id[cid]
                if verify_scores:
                    cand_arrays.append(np.load(oof_paths_by_id[cid], allow_pickle=False))
            if verify_scores:
                assert sales_val_df is not None and price_mat is not None
                assert fold_splits is not None
                e10_stored = np.load(oof_paths_by_id["E10"], allow_pickle=False)
                lofo_w = orig_payload.get("lofo_weights_per_fold") or []
                lofo_scales = orig_payload.get("lofo_cat_scales_per_fold") or []
                if len(lofo_w) != len(fold_splits):
                    raise ValueError("[E10] lofo_weights_per_fold length mismatch")
                rec_applied = bool(orig_payload.get("reconciliation_applied", False))
                cat_arr = sales_val_df["cat_id"].astype(str).to_numpy()
                rebuilt_e10 = np.empty_like(e10_stored, dtype=np.float32)
                for f_pos, sp in enumerate(fold_splits):
                    weights = np.asarray(lofo_w[f_pos], dtype=np.float64)
                    if weights.ndim != 1 or len(weights) != len(cand_arrays) or not np.isfinite(
                        weights
                    ).all():
                        raise ValueError(
                            f"[E10] Invalid or non-finite lofo_weights_per_fold at fold {f_pos}"
                        )
                    blend_f = np.zeros_like(cand_arrays[0][f_pos], dtype=np.float64)
                    for w_i, arr_i in zip(weights, cand_arrays):
                        if w_i != 0.0:
                            blend_f += w_i * arr_i[f_pos].astype(np.float64)
                    blend_f = blend_f.astype(np.float32).astype(np.float64)
                    if rec_applied and f_pos < len(lofo_scales):
                        scales_map = lofo_scales[f_pos]
                        for cat_name, sc in scales_map.items():
                            sc_f = float(sc)
                            if not np.isfinite(sc_f):
                                raise ValueError(
                                    f"[E10] Non-finite category scale for {cat_name!r} "
                                    f"at fold {f_pos}"
                                )
                            blend_f[cat_arr == str(cat_name)] *= sc_f
                    val_prices = price_mat[:, sp["val_idx"]]
                    unreleased = (~np.isfinite(val_prices)) | (val_prices <= 0.0)
                    blend_f[unreleased] = 0.0
                    rebuilt_e10[f_pos] = np.clip(blend_f, 0.0, None).astype(np.float32)
                max_diff = float(np.max(np.abs(rebuilt_e10 - e10_stored)))
                if not np.isfinite(max_diff) or max_diff > 1e-5:
                    raise ValueError(
                        f"[E10] Refusing to certify input fingerprints: rebuilt ensemble differs "
                        f"from stored OOF (max_abs_diff={max_diff:.2e})"
                    )
            new_payload["input_oof_fingerprints"] = cand_fps

        # --- E12 & E13: xác minh tái tạo reconciliation từ E08 + raw L9 ---
        if exp_id in {"E12", "E13"}:
            if "E08" not in oof_paths_by_id:
                raise FileNotFoundError(f"[{exp_id}] Base E08 OOF not found in {models_dir}")
            raw_p = _resolve_artifact_path(orig_payload.get("raw_oof_path"), mp.parent)
            if raw_p is None:
                raise FileNotFoundError(f"[{exp_id}] Raw L9 OOF file not found")
            raw_sha = compute_file_sha256(raw_p)
            if verify_scores:
                assert group_codes is not None and price_val_masks is not None
                e08_arr = np.load(oof_paths_by_id["E08"], allow_pickle=False)
                raw_arr = np.load(raw_p, allow_pickle=False)
                if not np.isfinite(raw_arr).all():
                    raise ValueError(f"[{exp_id}] Raw L9 OOF contains non-finite values: {raw_p}")
                rec_stored = np.load(oof_paths_by_id[exp_id], allow_pickle=False)
                lams = [float(v) for v in orig_payload.get("nested_lofo_lambdas_e08", [])]
                cbounds = orig_payload.get("clip_bounds", [0.75, 1.25])
                clip_tuple = (float(cbounds[0]), float(cbounds[1]))
                if len(lams) != rec_stored.shape[0]:
                    raise ValueError(f"[{exp_id}] nested_lofo_lambdas_e08 length mismatch")
                rebuilt = np.empty_like(rec_stored, dtype=np.float32)
                for f_pos, lam_f in enumerate(lams):
                    rec_f = reconcile_l9_to_l12(
                        base_oof=e08_arr[f_pos : f_pos + 1],
                        l9_pred=raw_arr[f_pos : f_pos + 1],
                        group_codes=group_codes,
                        lam=lam_f,
                        price_val_masks=[price_val_masks[f_pos]],
                        clip_bounds=clip_tuple,
                    )
                    rebuilt[f_pos] = rec_f[0].astype(np.float32)
                max_diff = float(np.max(np.abs(rebuilt - rec_stored)))
                if not np.isfinite(max_diff) or max_diff > 1e-5:
                    raise ValueError(
                        f"[{exp_id}] Refusing to certify input fingerprints: rebuilt "
                        f"reconciliation from E08 + raw L9 differs from stored OOF "
                        f"(max_abs_diff={max_diff:.2e})"
                    )
            new_payload["raw_oof_sha256"] = raw_sha
            new_payload["input_oof_fingerprints"] = {"base_e08": oof_sha_by_id["E08"]}

        portable_new = _prepare_portable_meta_payload(new_payload, resolved_paths.root)
        if portable_new != orig_payload:
            planned_writes.append((mp, portable_new))
            report["planned_updates"].append(str(mp))
        else:
            unchanged_candidates.append(str(mp))

    # Phase 2: Chỉ ghi khi `verify_scores=True` và toàn bộ kiểm tra ở Phase 1 đã đạt.
    if verify_scores:
        for mp, portable_new in planned_writes:
            _atomic_write_json(mp, portable_new)
            report["updated_files"].append(str(mp))
        report["unchanged_files"] = unchanged_candidates
    else:
        report["updated_files"] = []
        report["unchanged_files"] = [str(mp) for _, (mp, _) in sorted(loaded_meta.items())]

    return report


STAGE3_4_FIGURE_NAMES: tuple[str, ...] = (
    "stage3_temporal_cv_splits.png",
    "stage3_baseline_comparison.png",
    "stage3_sanity_checks.png",
    "stage4_experiment_progression.png",
    "stage4_fe_and_hierarchy_impact.png",
    "stage4_loss_and_model_diversity.png",
    "stage4_optuna_tuning.png",
    "stage4_ensemble_and_reconciliation.png",
    "stage4_l9_reconciliation_and_dl.png",
)


def _mean_level_scores(meta: dict[str, Any]) -> list[float]:
    """Tính WRMSSE trung bình qua các fold cho từng cấp phân cấp 1..12."""
    fold_levels = meta["fold_level_wrmsse"]
    fold_keys = sorted(fold_levels.keys(), key=int)
    return [
        float(np.mean([float(fold_levels[fk][str(lv)]) for fk in fold_keys]))
        for lv in range(1, 13)
    ]


def _infer_device_label(meta: Mapping[str, Any]) -> str:
    """Suy luận nhãn phần cứng (`GPU` hoặc `CPU`) động từ metadata thí nghiệm."""
    candidates = [
        meta.get("device"),
        meta.get("used_task_type"),
    ]
    for param_key in ("xgboost_params", "lgb_params", "params"):
        sub = meta.get(param_key)
        if isinstance(sub, Mapping):
            candidates.append(sub.get("device"))
            candidates.append(sub.get("task_type"))
    for val in candidates:
        if val is None:
            continue
        s = str(val).strip().lower()
        if any(tok in s for tok in ("cuda", "gpu")):
            return "GPU"
    return "CPU"


def _format_e10_runtime_title_tag(meta_by_id: Mapping[str, Mapping[str, Any]]) -> str:
    """Tạo chuỗi nhãn thời gian cho E10 phân biệt rõ tổng dẫn xuất CV-repro và wall-clock bước."""
    e10 = meta_by_id.get("E10")
    if not isinstance(e10, Mapping):
        return "E10 CV-repro=N/A"
    rb = e10.get("runtime_breakdown")
    cv_repro = (
        _parse_valid_nonneg_float(rb.get("cv_reproduction_runtime_sec"))
        if isinstance(rb, Mapping)
        else None
    )
    step_rt = (
        _parse_valid_nonneg_float(rb.get("measured_step_wall_clock_sec"))
        if isinstance(rb, Mapping)
        else None
    )
    if step_rt is None:
        step_rt = _parse_valid_nonneg_float(e10.get("train_time_sec"))
    if cv_repro is not None and step_rt is not None:
        return f"E10 CV-repro (derived sum)={cv_repro / 60.0:.1f}m | step={step_rt / 60.0:.1f}m"
    if cv_repro is not None:
        return f"E10 CV-repro (derived sum)={cv_repro / 60.0:.1f}m"
    if step_rt is not None:
        return f"E10 step={step_rt / 60.0:.1f}m | CV-repro=N/A"
    return "E10 CV-repro=N/A"


def generate_stage3_4_figures(
    paths: M5Paths | None = None,
    output_dir: Path | None = None,
    dpi: int = 300,
    config: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Tái tạo bộ biểu đồ Giai đoạn 3–4 (300 DPI) từ các artifact TV2 theo cấu hình đang kích hoạt.

    - Khi `paths=None` (mặc định), tự động nạp cấu hình để dùng đúng kho artifact cấu hình
      (`configs/stage4.yaml` / `configs/baseline.yaml` / `config` truyền vào).
    - Khi truyền `paths` tường minh mà `config=None`, giữ nguyên `paths` (không ghi đè thư mục
      đích) và chỉ đọc ngưỡng cấu hình để vẽ ranh giới ngân sách/chỉ số động.
    - Xử lý minh bạch trường hợp thiếu artifact phụ hoặc thiếu một số thí nghiệm tùy chọn,
      cảnh báo khi phát hiện trộn nhiều `metric_version` hoặc `cv_protocol_version`.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if paths is None:
        base_paths = M5Paths.from_root()
        cfg = _resolve_stage3_config(config, base_paths)
        resolved_paths = _apply_config_paths(base_paths, cfg, explicit_override=config)
    elif config is not None:
        cfg_src = paths if (paths.configs_dir / "base.yaml").is_file() else M5Paths.from_root()
        cfg = _resolve_stage3_config(config, cfg_src)
        resolved_paths = (
            _apply_config_paths(paths, cfg, explicit_override=config)
            if bool(config.get("paths"))
            else paths
        )
    else:
        resolved_paths = paths
        cfg_src = paths if (paths.configs_dir / "base.yaml").is_file() else M5Paths.from_root()
        cfg = _resolve_stage3_config(None, cfg_src)

    out_dir = Path(output_dir) if output_dir is not None else resolved_paths.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_path = resolved_paths.processed_data_dir / "folds.csv"
    exp_csv_path = resolved_paths.reports_dir / "experiments.csv"
    sanity_path = resolved_paths.reports_dir / "stage3_sanity_checks.json"
    optuna_path = resolved_paths.models_dir / "e09_optuna_study.json"

    for req_path in (folds_path, exp_csv_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Required Stage 3-4 artifact not found: {req_path}")

    folds_df = pd.read_csv(folds_path)
    exp_df = pd.read_csv(exp_csv_path)

    sanity: dict[str, Any] | None = None
    if sanity_path.is_file():
        with sanity_path.open("r", encoding="utf-8") as fh:
            sanity = json.load(fh)
    else:
        warnings.warn(
            f"Skipping stage3_sanity_checks.png: missing {sanity_path}. "
            "Refusing to substitute historical v1 sanity check results under active run.",
            UserWarning,
            stacklevel=2,
        )

    optuna_study: dict[str, Any] | None = None
    if optuna_path.is_file():
        with optuna_path.open("r", encoding="utf-8") as fh:
            optuna_study = json.load(fh)
    else:
        warnings.warn(
            f"Skipping stage4_optuna_tuning.png: missing {optuna_path}. "
            "Refusing to substitute historical v1 Optuna search history under active run.",
            UserWarning,
            stacklevel=2,
        )

    meta_by_id: dict[str, dict[str, Any]] = {}
    for mp in sorted(resolved_paths.models_dir.glob("*_meta.json")):
        with mp.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and "exp_id" in payload:
            meta_by_id[str(payload["exp_id"])] = payload

    if not meta_by_id:
        raise FileNotFoundError(
            f"No model metadata JSON (*_meta.json) found in {resolved_paths.models_dir}"
        )

    # Kiểm tra nhất quán `metric_version` & `cv_protocol_version` giữa các thí nghiệm được vẽ.
    metric_versions: set[str] = set()
    cv_versions: set[str] = set()
    for m in meta_by_id.values():
        mv = m.get("metric_version")
        if isinstance(mv, str) and mv.strip():
            metric_versions.add(mv.strip())
        cvv = m.get("cv_protocol_version")
        if isinstance(cvv, str) and cvv.strip():
            cv_versions.add(cvv.strip())
    for col_name, target_set in (
        ("metric_version", metric_versions),
        ("cv_protocol_version", cv_versions),
    ):
        if col_name in exp_df.columns:
            for val in exp_df[col_name].dropna().astype(str):
                if val.strip():
                    target_set.add(val.strip())
    if len(metric_versions) > 1 or len(cv_versions) > 1:
        warnings.warn(
            "Mixed provenance versions detected across plotted experiments: "
            f"metric_version={sorted(metric_versions)}, "
            f"cv_protocol_version={sorted(cv_versions)}.",
            UserWarning,
            stacklevel=2,
        )

    core_ids = (
        "E00",
        "E01",
        "E02",
        "E03",
        "E04",
        "E05",
        "E06a",
        "E06b",
        "E07",
        "E08",
        "E09",
        "E10",
        "E11",
        "E11-DIR",
        "E12",
        "E13",
    )
    missing_core = [eid for eid in core_ids if eid not in meta_by_id]
    if missing_core:
        warnings.warn(
            f"Some Stage 3-4 metadata files are absent ({missing_core}); "
            "plotting available experiments dynamically.",
            UserWarning,
            stacklevel=2,
        )

    outputs: dict[str, Path] = {}
    level_labels = [f"L{i}" for i in range(1, 13)]
    fold_ids = sorted(int(f) for f in folds_df["fold"].unique())
    n_folds_cv = len(fold_ids)

    # 1. Stage 3: Expanding Origin CV splits.
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for pos, fid in enumerate(fold_ids):
        sub = folds_df[folds_df["fold"] == fid]
        tr = sub[sub["split"] == "train"]["d_num"]
        va = sub[sub["split"] == "val"]["d_num"]
        ax.barh(
            pos,
            int(tr.max()) - int(tr.min()) + 1,
            left=int(tr.min()),
            color="#4C72B0",
            label="Train" if pos == 0 else None,
        )
        ax.barh(
            pos,
            int(va.max()) - int(va.min()) + 1,
            left=int(va.min()),
            color="#DD8452",
            label="Val (28d)" if pos == 0 else None,
        )
    max_d_num = int(folds_df["d_num"].max())
    sealed_start = max_d_num + 1
    sealed_end = sealed_start + M5_FORECAST_HORIZON - 1
    ax.axvspan(
        sealed_start,
        sealed_end,
        color="#C44E52",
        alpha=0.25,
        label=f"Sealed Test (d_{sealed_start}..d_{sealed_end})",
    )
    ax.set_yticks(range(len(fold_ids)))
    ax.set_yticklabels([f"Fold {f}" for f in fold_ids])
    ax.set_xlabel("Day Index (d_num)")
    ax.set_title(f"{n_folds_cv}-Fold Expanding Origin Temporal CV Splits (Stage 3 — L1.1 Sealed)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    p1 = out_dir / "stage3_temporal_cv_splits.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    outputs["stage3_temporal_cv_splits"] = p1

    # 2. Stage 3: Baseline Tier-1 (E00) vs Tier-2 (E01) across folds and 12 hierarchy levels.
    if "E00" in meta_by_id and "E01" in meta_by_id:
        e00, e01 = meta_by_id["E00"], meta_by_id["E01"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
        e01_folds = e01["fold_wrmsse"]
        x = np.arange(len(e01_folds))
        w = 0.27
        ax1.bar(x - w, e00["fold_wrmsse"], w, label=f"E00 Naive(7) ({e00['val_wrmsse_mean']:.4f})")
        if "fallback_fold_wrmsse" in e00:
            ax1.bar(
                x,
                e00["fallback_fold_wrmsse"],
                w,
                label=f"E00 Ref(28) ({e00['fallback_val_wrmsse_mean']:.4f})",
            )
        ax1.bar(x + w, e01_folds, w, label=f"E01 LGBM ({e01['val_wrmsse_mean']:.4f})")
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            [f"Fold {f}" for f in fold_ids]
            if len(fold_ids) == len(x)
            else [f"Fold {i}" for i in range(len(x))]
        )
        ax1.set_ylabel("Hierarchical WRMSSE (12 levels)")
        ax1.set_title("Stage 3 Baselines per Fold (E00 vs E01)")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)

        ax2.plot(level_labels, _mean_level_scores(e00), marker="s", label="E00 SeasonalNaive(7)")
        ax2.plot(level_labels, _mean_level_scores(e01), marker="o", label="E01 LightGBM Tweedie")
        ax2.set_ylabel(f"Mean WRMSSE across {len(e01_folds)} folds")
        ax2.set_title("WRMSSE by M5 Hierarchy Level (L1..L12)")
        ax2.legend()
        ax2.grid(alpha=0.3)
        p2 = out_dir / "stage3_baseline_comparison.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=dpi)
        plt.close(fig)
        outputs["stage3_baseline_comparison"] = p2
    else:
        warnings.warn(
            "Skipping stage3_baseline_comparison.png: missing E00 or E01 metadata.",
            UserWarning,
            stacklevel=2,
        )

    # 3. Stage 3: 3 Sanity Checks (Gate 3) — chỉ vẽ khi có đúng artifact cùng phiên bản.
    if sanity is not None:
        c1 = sanity["checks"]["check_1_initial_loss_and_metric"]
        c2 = sanity["checks"]["check_2_zero_input_baseline"]
        c3 = sanity["checks"]["check_3_single_subset_overfit"]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))
        train_mean_val = c1.get("train_mean_5fold")
        if train_mean_val is None:
            train_mean_val = c1.get("train_mean")
        ax1.bar(
            ["Train Mean", "Fold0 Init", "E01 OOF", "E00 OOF"],
            [
                float(train_mean_val or 0.0),
                float(c1["fold0_init_pred_mean"]),
                float(c1["e01_oof_mean"]),
                float(c1["e00_oof_mean"]),
            ],
            color=["#7F7F7F", "#55A868", "#4C72B0", "#DD8452"],
        )
        ax1.set_title(f"Check #1 Scale Sanity (Init/Train={c1['init_to_train_ratio']:.4f})")
        ax1.set_ylabel("Mean Daily Sales")
        ax1.grid(axis="y", alpha=0.3)

        fx = np.arange(len(c2["e01_fold_wrmsse"]))
        ax2.bar(fx - 0.18, c2["zero_input_fold_wrmsse"], 0.36, label="Zero-Input", color="#C44E52")
        ax2.bar(fx + 0.18, c2["e01_fold_wrmsse"], 0.36, label="E01 Real X", color="#4C72B0")
        ax2.set_xticks(fx)
        ax2.set_xticklabels([f"F{i}" for i in range(len(fx))])
        ax2.set_title(f"Check #2 Zero-Input (-{c2['wrmsse_improvement_pct']:.1f}%)")
        ax2.set_ylabel("WRMSSE")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)

        ax3.bar(
            ["Init RMSSE", "Final RMSSE", "Init RMSE", "Final RMSE"],
            [
                c3["initial_train_rmsse_mean"],
                c3["final_train_rmsse_mean"],
                c3["initial_train_rmse"],
                c3["final_train_rmse"],
            ],
            color=["#DD8452", "#55A868", "#DD8452", "#55A868"],
        )
        ax3.set_title(f"Check #3 Subset Overfit (-{c3['rmsse_reduction_pct']:.1f}%)")
        ax3.grid(axis="y", alpha=0.3)
        p3 = out_dir / "stage3_sanity_checks.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=dpi)
        plt.close(fig)
        outputs["stage3_sanity_checks"] = p3

    # 4. Stage 4: Progression & Resource Trade-off.
    exp_df_indexed = exp_df.drop_duplicates(subset=["exp_id"], keep="last").set_index("exp_id")
    present_core_ids = [eid for eid in core_ids if eid in exp_df_indexed.index]
    extra_csv_ids = [str(eid) for eid in exp_df_indexed.index if str(eid) not in core_ids]
    plot_ids = present_core_ids + extra_csv_ids
    core_rows = exp_df_indexed.loc[plot_ids].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    colors = [
        "#8C8C8C"
        if d == "baseline"
        else (
            "#2CA02C"
            if eid == "E13"
            else (
                "#55A868"
                if eid in ("E10", "E12")
                else ("#4C72B0" if d == "keep" else "#C44E52")
            )
        )
        for eid, d in zip(core_rows["exp_id"], core_rows["decision"])
    ]
    ax1.bar(
        core_rows["exp_id"],
        core_rows["val_wrmsse_mean"],
        yerr=core_rows["val_wrmsse_std"],
        color=colors,
        capsize=3,
    )
    ax1.set_ylabel("Hierarchical WRMSSE (mean +/- std)")
    prog_span = f"{plot_ids[0]}..{plot_ids[-1]}" if plot_ids else "Available"
    ax1.set_title(f"1-Variable Experiment Progression ({prog_span})")
    ax1.tick_params(axis="x", rotation=40)
    ax1.grid(axis="y", alpha=0.3)

    raw_ram_vals = pd.to_numeric(core_rows["peak_ram_mb"], errors="coerce").to_numpy(dtype=float)
    valid_ram = np.isfinite(raw_ram_vals) & (raw_ram_vals > 0.0)
    sizes = np.where(valid_ram, np.clip(raw_ram_vals / 20.0, 40.0, 900.0), 80.0)
    raw_time_mins = (
        pd.to_numeric(core_rows["train_time_sec"], errors="coerce").to_numpy(dtype=float) / 60.0
    )
    raw_wrmsse_vals = pd.to_numeric(core_rows["val_wrmsse_mean"], errors="coerce").to_numpy(
        dtype=float
    )
    finite_scatter = np.isfinite(raw_time_mins) & np.isfinite(raw_wrmsse_vals)
    if np.any(finite_scatter):
        ax2.scatter(
            raw_time_mins[finite_scatter],
            raw_wrmsse_vals[finite_scatter],
            s=sizes[finite_scatter],
            c=[c for c, ok in zip(colors, finite_scatter) if ok],
            alpha=0.8,
            edgecolors="black",
        )
    scatter_label_offsets: dict[str, tuple[float, float]] = {
        "E00": (10, -3),
        "E01": (-28, 14),
        "E02": (-30, -14),
        "E03": (-18, 16),
        "E04": (16, 10),
        "E05": (-36, -20),
        "E06a": (18, -12),
        "E06b": (18, -2),
        "E07": (16, 12),
        "E08": (16, -24),
        "E09": (-10, -24),
        "E10": (-24, -26),
        "E11": (18, 12),
        "E11-DIR": (-32, 34),
        "E12": (-30, 14),
        "E13": (12, -16),
    }
    na_runtime_ids: list[str] = []
    for _, r in core_rows.iterrows():
        eid_str = str(r["exp_id"])
        raw_t = pd.to_numeric(r["train_time_sec"], errors="coerce")
        raw_w = pd.to_numeric(r["val_wrmsse_mean"], errors="coerce")
        if not (np.isfinite(raw_t) and np.isfinite(raw_w)):
            na_runtime_ids.append(eid_str)
            continue
        dx, dy = scatter_label_offsets.get(eid_str, (6, 6))
        dist = float(np.hypot(dx, dy))
        arrow_kw = (
            {"arrowstyle": "-", "color": "#666666", "lw": 0.6, "alpha": 0.6}
            if dist >= 16.0
            else None
        )
        ax2.annotate(
            eid_str,
            (float(raw_t) / 60.0, float(raw_w)),
            fontsize=8,
            xytext=(dx, dy),
            textcoords="offset points",
            arrowprops=arrow_kw,
        )
    if na_runtime_ids:
        ax2.text(
            0.02,
            0.98,
            f"Runtime N/A: {', '.join(na_runtime_ids)}",
            transform=ax2.transAxes,
            va="top",
            fontsize=8,
            color="#666666",
        )
    max_train_sec = _parse_valid_pos_float(
        (cfg.get("satisficing_thresholds") or {}).get("max_train_time_sec")
    )
    budget_min = (max_train_sec / 60.0) if max_train_sec is not None else 45.0
    ax2.axvline(budget_min, color="#C44E52", linestyle="--", label=f"CV Budget {budget_min:g} min")
    ax2.margins(x=0.08, y=0.10)
    gpu_exps = [
        eid
        for eid in plot_ids
        if eid in meta_by_id and _infer_device_label(meta_by_id[eid]) == "GPU"
    ]
    hw_label = f"GPU: {', '.join(gpu_exps)}" if gpu_exps else "CPU-only"
    e10_rt_tag = _format_e10_runtime_title_tag(meta_by_id)
    ax2.set_xlabel(f"{n_folds_cv}-Fold CV Step Runtime (minutes; {hw_label})")
    ax2.set_ylabel("Mean Val WRMSSE")
    ax2.set_title(
        f"WRMSSE vs Step Runtime & Peak RAM (bubble size)\n({e10_rt_tag})",
        fontsize=11,
    )
    ax2.legend()
    ax2.grid(alpha=0.3)
    p4 = out_dir / "stage4_experiment_progression.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    outputs["stage4_experiment_progression"] = p4

    # 5. Stage 4: Feature & Constraint Delta & 12-Level Hierarchy Impact.
    fe_pair_specs = (
        ("E02 ZeroFilt", "E02", "E01"),
        ("E03 CausalLags", "E03", "E02"),
        ("E04 LOO TE", "E04", "E03"),
        ("E05 Price+SNAP", "E05", "E03"),
        ("E11 Trend/Stock", "E11", "E08"),
        ("E11-DIR Mono", "E11-DIR", "E11"),
    )
    fe_steps = [
        (
            lbl,
            float(meta_by_id[cur_id]["val_wrmsse_mean"])
            - float(meta_by_id[ref_id]["val_wrmsse_mean"]),
        )
        for lbl, cur_id, ref_id in fe_pair_specs
        if cur_id in meta_by_id and ref_id in meta_by_id
    ]
    hier_candidates = [
        (eid, lbl)
        for eid, lbl in (
            ("E01", "E01 Baseline"),
            ("E03", "E03 + CausalLags"),
            ("E08", "E08 XGBoost"),
            ("E10", "E10 Ensemble"),
            ("E12", "E12 + L9 LGBM Rec"),
            ("E13", "E13 + L9 MLP Rec"),
        )
        if eid in meta_by_id and isinstance(meta_by_id[eid].get("fold_level_wrmsse"), Mapping)
    ]
    if fe_steps or hier_candidates:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
        if fe_steps:
            fe_labels = [s[0] for s in fe_steps]
            fe_deltas = [float(s[1]) for s in fe_steps]
            ax1.barh(
                fe_labels,
                fe_deltas,
                color=["#55A868" if d < 0 else "#C44E52" for d in fe_deltas],
            )
            ax1.axvline(0.0, color="black", linewidth=0.8)
            ax1.invert_yaxis()
        else:
            ax1.text(0.5, 0.5, "No feature delta pairs available", ha="center", va="center")
        ax1.set_xlabel("Delta Val WRMSSE vs Reference")
        ax1.set_title("1-Variable Feature & Constraint Impact")
        ax1.grid(axis="x", alpha=0.3)

        if hier_candidates:
            for eid, lbl in hier_candidates:
                ax2.plot(level_labels, _mean_level_scores(meta_by_id[eid]), marker="o", label=lbl)
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, "No hierarchy level data available", ha="center", va="center")
        ax2.set_ylabel(f"Mean WRMSSE ({n_folds_cv} folds)")
        ax2.set_title("Hierarchy Level WRMSSE Progression (L1..L12)")
        ax2.grid(alpha=0.3)
        p5 = out_dir / "stage4_fe_and_hierarchy_impact.png"
        fig.tight_layout()
        fig.savefig(p5, dpi=dpi)
        plt.close(fig)
        outputs["stage4_fe_and_hierarchy_impact"] = p5

    # 6. Stage 4: Loss Function Comparison & Model Diversity.
    loss_candidates = [
        (eid, lbl, col)
        for eid, lbl, col in (
            ("E05", "E05 Tweedie 1.1", "#4C72B0"),
            ("E06a", "E06a Tweedie 1.2", "#C44E52"),
            ("E06b", "E06b Poisson", "#C44E52"),
        )
        if eid in meta_by_id
    ]
    div_candidates = [
        (eid, lbl)
        for eid, lbl in (
            ("E07", "E07 CatBoost"),
            ("E09", "E09 LGBM Optuna"),
            ("E08", "E08 XGBoost"),
            ("E10", "E10 OOF Ensemble"),
            ("E12", "E12 L9 LGBM Rec"),
            ("E13", "E13 L9 MLP Rec"),
        )
        if eid in meta_by_id and isinstance(meta_by_id[eid].get("fold_wrmsse"), Sequence)
    ]
    if loss_candidates or div_candidates:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
        if loss_candidates:
            ax1.bar(
                [lbl for _, lbl, _ in loss_candidates],
                [float(meta_by_id[eid]["val_wrmsse_mean"]) for eid, _, _ in loss_candidates],
                yerr=[float(meta_by_id[eid]["val_wrmsse_std"]) for eid, _, _ in loss_candidates],
                color=[col for _, _, col in loss_candidates],
                capsize=4,
            )
        else:
            ax1.text(0.5, 0.5, "No loss comparison models available", ha="center", va="center")
        ax1.set_ylabel("Val WRMSSE (mean +/- std)")
        ax1.set_title("Loss Function Comparison")
        ax1.grid(axis="y", alpha=0.3)

        if div_candidates:
            for eid, lbl in div_candidates:
                f_vals = meta_by_id[eid]["fold_wrmsse"]
                f_lbls = (
                    [f"F{f}" for f in fold_ids]
                    if len(fold_ids) == len(f_vals)
                    else [f"F{i}" for i in range(len(f_vals))]
                )
                ax2.plot(f_lbls, f_vals, marker="o", label=lbl)
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, "No model diversity families available", ha="center", va="center")
        ax2.set_ylabel("Fold WRMSSE")
        ax2.set_title(f"Model Family Diversity across {n_folds_cv} Folds")
        ax2.grid(alpha=0.3)
        p6 = out_dir / "stage4_loss_and_model_diversity.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=dpi)
        plt.close(fig)
        outputs["stage4_loss_and_model_diversity"] = p6

    # 7. Stage 4: Optuna TPE Search History & E05 vs E09 (v4 `fold_studies` + legacy `trials`).
    if optuna_study is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.0))
        comp_x, comp_y, prun_x, prun_y = [], [], [], []
        best_curve_x, best_curve_y = [], []
        tick_positions: list[int] = []
        tick_labels: list[str] = []
        best_so_far = float("inf")
        best_label = "N/A"

        raw_trials = optuna_study.get("trials")
        raw_fold_studies = optuna_study.get("fold_studies")

        if isinstance(raw_trials, list) and len(raw_trials) > 0:
            for pos_t, tr in enumerate(raw_trials):
                t_num = int(tr.get("trial", pos_t))
                tick_positions.append(t_num)
                tick_labels.append(f"T{t_num}")
                if tr.get("status") == "complete" and tr.get("wrmsse") is not None:
                    val = float(tr["wrmsse"])
                    comp_x.append(t_num)
                    comp_y.append(val)
                    if val < best_so_far:
                        best_so_far = val
                        best_label = f"T{t_num}={val:.4f}"
                    best_curve_x.append(t_num)
                    best_curve_y.append(best_so_far)
                else:
                    p_val = tr.get("partial_wrmsse")
                    if p_val is not None:
                        prun_x.append(t_num)
                        prun_y.append(float(p_val))
            if "best_trial_number" in optuna_study and "best_search_wrmsse" in optuna_study:
                best_label = (
                    f"T{optuna_study['best_trial_number']}="
                    f"{float(optuna_study['best_search_wrmsse']):.4f}"
                )
        elif raw_fold_studies is not None:
            if isinstance(raw_fold_studies, Mapping):
                study_items = [
                    (int(k), v)
                    for k, v in sorted(raw_fold_studies.items(), key=lambda kv: int(kv[0]))
                    if isinstance(v, Mapping)
                ]
            elif isinstance(raw_fold_studies, Sequence):
                study_items = [
                    (int(fs.get("fold", idx)), fs)
                    for idx, fs in enumerate(raw_fold_studies)
                    if isinstance(fs, Mapping)
                ]
                study_items.sort(key=lambda item: item[0])
            else:
                study_items = []

            x_cursor = 0
            for fs_pos, (fid, fs) in enumerate(study_items):
                fs_trials = fs.get("trials")
                if fs_pos > 0 and x_cursor > 0:
                    ax1.axvline(x_cursor - 0.5, color="#CCCCCC", linestyle=":", linewidth=0.9)
                if isinstance(fs_trials, Sequence) and len(fs_trials) > 0:
                    fold_best = float("inf")
                    fold_cx, fold_cy = [], []
                    for pos_t, tr in enumerate(fs_trials):
                        t_num = int(tr.get("trial", tr.get("number", pos_t)))
                        tick_positions.append(x_cursor)
                        tick_labels.append(f"F{fid}:T{t_num}")
                        status = str(tr.get("status", tr.get("state", ""))).lower()
                        val_raw = tr.get("wrmsse", tr.get("value"))
                        if status == "complete" and val_raw is not None:
                            val = float(val_raw)
                            comp_x.append(x_cursor)
                            comp_y.append(val)
                            fold_best = min(fold_best, val)
                            fold_cx.append(x_cursor)
                            fold_cy.append(fold_best)
                            if val < best_so_far:
                                best_so_far = val
                                best_label = f"F{fid}:T{t_num}={val:.4f}"
                        else:
                            p_val = tr.get("partial_wrmsse")
                            if p_val is not None:
                                prun_x.append(x_cursor)
                                prun_y.append(float(p_val))
                        x_cursor += 1
                    if fold_cx:
                        ax1.plot(
                            fold_cx,
                            fold_cy,
                            linestyle="--",
                            color="#55A868",
                            label="Best-so-far" if fs_pos == 0 else None,
                        )
                else:
                    val_raw = fs.get("best_inner_val_wrmsse")
                    t_num = int(fs.get("best_trial_number", 0))
                    tick_positions.append(x_cursor)
                    tick_labels.append(f"F{fid}:T{t_num}")
                    if val_raw is not None and math.isfinite(float(val_raw)):
                        val = float(val_raw)
                        comp_x.append(x_cursor)
                        comp_y.append(val)
                        best_curve_x.append(x_cursor)
                        best_so_far = min(best_so_far, val)
                        best_curve_y.append(best_so_far)
                        if val <= best_so_far:
                            best_label = f"F{fid}:T{t_num}={val:.4f}"
                    x_cursor += 1

        if comp_x:
            ax1.scatter(comp_x, comp_y, label="Complete", color="#4C72B0", s=50)
        if prun_x:
            ax1.scatter(prun_x, prun_y, marker="X", label="Pruned (partial)", color="#C44E52", s=50)
        if best_curve_x:
            ax1.plot(
                best_curve_x,
                best_curve_y,
                linestyle="--",
                color="#55A868",
                label="Best-so-far",
            )
        if tick_positions:
            step_lbl = max(1, len(tick_positions) // 12)
            ax1.set_xticks(tick_positions[::step_lbl])
            ax1.set_xticklabels(tick_labels[::step_lbl], rotation=30, fontsize=8)
        ax1.set_ylabel("Search Objective WRMSSE")
        sampler_str = str(optuna_study.get("sampler", "TPESampler"))
        ax1.set_title(f"Optuna {sampler_str} (Best {best_label})")
        if comp_x or prun_x or best_curve_x:
            ax1.legend()
        ax1.grid(alpha=0.3)

        if "E09" in meta_by_id:
            e09_f = meta_by_id["E09"]["fold_wrmsse"]
            fx = np.arange(len(e09_f))
            if "E05" in meta_by_id and len(meta_by_id["E05"].get("fold_wrmsse", [])) == len(e09_f):
                e05_f = meta_by_id["E05"]["fold_wrmsse"]
                ax2.bar(fx - 0.18, e05_f, 0.36, label="E05 Default", color="#DD8452")
                ax2.bar(fx + 0.18, e09_f, 0.36, label="E09 Tuned", color="#4C72B0")
                ax2.set_title(f"{len(e09_f)}-Fold CV Refit: E05 Default vs E09 Optuna Tuned")
            else:
                ax2.bar(fx, e09_f, 0.5, label="E09 Tuned", color="#4C72B0")
                ax2.set_title(f"{len(e09_f)}-Fold CV Refit: E09 Optuna Tuned")
            ax2.set_xticks(fx)
            ax2.set_xticklabels(
                [f"F{f}" for f in fold_ids]
                if len(fold_ids) == len(fx)
                else [f"F{i}" for i in range(len(fx))]
            )
            ax2.set_ylabel("Fold WRMSSE")
            ax2.legend()
            ax2.grid(axis="y", alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "E09 metadata unavailable", ha="center", va="center")
        p7 = out_dir / "stage4_optuna_tuning.png"
        fig.tight_layout()
        fig.savefig(p7, dpi=dpi)
        plt.close(fig)
        outputs["stage4_optuna_tuning"] = p7

    # 8. Stage 4: E10 Nested LOFO Weights, Cat-Scale Reconciliation & Cold-Start (Satisficing #3).
    if "E10" in meta_by_id:
        e10 = meta_by_id["E10"]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.0))
        cand_names = list(e10.get("candidate_names") or [])
        lofo_w = e10.get("lofo_weights_per_fold") or []
        raw_cons = e10.get("consensus_weights")
        cons_map: dict[str, float] = {}
        if isinstance(raw_cons, Mapping):
            cons_map = {str(k): float(v) for k, v in raw_cons.items()}
        elif isinstance(raw_cons, Sequence) and not isinstance(raw_cons, (str, bytes)):
            cons_map = {
                str(cname): float(raw_cons[idx])
                for idx, cname in enumerate(cand_names)
                if idx < len(raw_cons)
            }

        active_cands: list[tuple[int, str]] = []
        for idx_c, cname in enumerate(cand_names):
            cons_nz = abs(cons_map.get(cname, 0.0)) > 1e-9
            fold_nz = any(
                idx_c < len(row) and abs(float(row[idx_c])) > 1e-9
                for row in lofo_w
            )
            if cons_nz or fold_nz:
                active_cands.append((idx_c, cname))
        if not active_cands:
            active_cands = [(idx_c, cname) for idx_c, cname in enumerate(cand_names)]

        lbls = (
            [f"F{f}" for f in fold_ids[: len(lofo_w)]]
            if len(fold_ids) >= len(lofo_w)
            else [f"F{i}" for i in range(len(lofo_w))]
        ) + ["Consensus"]
        palette = ["#4C72B0", "#8172B3", "#55A868", "#DD8452", "#C44E52", "#937860", "#DA8BC3"]
        bottoms = np.zeros(len(lbls), dtype=float)
        for p_idx, (idx_c, cname) in enumerate(active_cands):
            vals = [
                (float(row[idx_c]) * 100.0 if idx_c < len(row) else 0.0) for row in lofo_w
            ] + [float(cons_map.get(cname, 0.0)) * 100.0]
            ax1.bar(
                lbls,
                vals,
                bottom=bottoms,
                label=cname,
                color=palette[p_idx % len(palette)],
            )
            bottoms = bottoms + np.asarray(vals, dtype=float)
        ax1.set_ylabel("Blend Weight (%)")
        ax1.set_title("E10 Nested LOFO Blend Weights")
        if active_cands:
            ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3)

        e10_folds = e10.get("fold_wrmsse") or []
        fl = (
            [f"F{f}" for f in fold_ids[: len(e10_folds)]]
            if len(fold_ids) >= len(e10_folds)
            else [f"F{i}" for i in range(len(e10_folds))]
        )
        if "E08" in meta_by_id and len(meta_by_id["E08"].get("fold_wrmsse", [])) == len(fl):
            ax2.plot(
                fl,
                meta_by_id["E08"]["fold_wrmsse"],
                marker="o",
                linestyle="--",
                label="E08 Single",
            )
        if isinstance(e10.get("bottom_up_fold_wrmsse"), Sequence) and len(
            e10["bottom_up_fold_wrmsse"]
        ) == len(fl):
            ax2.plot(
                fl,
                e10["bottom_up_fold_wrmsse"],
                marker="s",
                linestyle=":",
                label="E10 Pure BU",
            )
        rec_applied = bool(e10.get("reconciliation_applied", False))
        e10_rec_lbl = "E10 + Cat-Scale Rec" if rec_applied else "E10 (No Cat-Scale Rec)"
        ax2.plot(fl, e10_folds, marker="^", label=e10_rec_lbl)
        ax2.set_ylabel("Fold WRMSSE")
        ax2.set_title("Bottom-Up vs Category-Scale Reconciliation")
        ax2.legend()
        ax2.grid(alpha=0.3)

        cs = e10.get("cold_start_diagnostics") or {}
        recent_map = cs.get("cold_recent_ratio_per_fold") or {}
        unseen_map = cs.get("unseen_in_train_ratio_per_fold") or {}
        f_keys = sorted(set(recent_map.keys()) | set(unseen_map.keys()), key=int)
        if not f_keys:
            f_keys = (
                [str(f) for f in fold_ids]
                if fold_ids
                else [str(i) for i in range(len(e10_folds))]
            )
        fx = np.arange(len(f_keys))
        rec_x, rec_y = [], []
        uns_x, uns_y = [], []
        na_notes: list[float] = []
        for pos_i, fk in enumerate(f_keys):
            rv = recent_map.get(fk)
            uv = unseen_map.get(fk)
            rv_f = (
                float(rv)
                if rv is not None and not isinstance(rv, bool) and math.isfinite(float(rv))
                else None
            )
            uv_f = (
                float(uv)
                if uv is not None and not isinstance(uv, bool) and math.isfinite(float(uv))
                else None
            )
            if rv_f is not None:
                rec_x.append(float(pos_i) - 0.18)
                rec_y.append(rv_f)
            else:
                na_notes.append(float(pos_i) - 0.18)
            if uv_f is not None:
                uns_x.append(float(pos_i) + 0.18)
                uns_y.append(uv_f)
            else:
                na_notes.append(float(pos_i) + 0.18)
        if rec_x:
            ax3.bar(rec_x, rec_y, 0.36, label="Recent <=8w")
        if uns_x:
            ax3.bar(uns_x, uns_y, 0.36, label="Unseen in Train")
        for x_na in na_notes:
            ax3.text(
                x_na,
                0.02,
                "N/A (0)",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
                color="#666666",
            )
        max_allowed = float(cs.get("max_allowed_ratio", 1.25))
        ax3.axhline(max_allowed, color="#C44E52", linestyle="--")
        if not rec_x and not uns_x and na_notes:
            ax3.set_ylim(0.0, max_allowed * 1.15)
        ax3.set_xticks(fx)
        ax3.set_xticklabels([f"F{k}" for k in f_keys])
        ax3.set_ylabel("RMSE Ratio vs SeasonalNaive")
        cs_status = cs.get("cold_start_status")
        if cs_status is None:
            if not cs:
                cs_status = CheckStatus.NOT_MEASURED.value
            elif cs.get("cold_start_ok") is True:
                cs_status = CheckStatus.PASS.value
            else:
                cs_status = CheckStatus.FAIL.value
        if cs_status == CheckStatus.PASS.value:
            cs_title = f"Satisficing #3: Cold-Start Bound\n(PASS <= {max_allowed:.2f}x)"
        elif cs_status == CheckStatus.FAIL.value:
            cs_title = f"Satisficing #3: Cold-Start Bound\n(FAIL > {max_allowed:.2f}x)"
        else:
            cs_title = (
                f"Satisficing #3: Cold-Start Bound\n({cs_status}; limit <= {max_allowed:.2f}x)"
            )
        ax3.set_title(cs_title, fontsize=10.5)
        if rec_x or uns_x:
            ax3.legend()
        ax3.grid(axis="y", alpha=0.3)
        p8 = out_dir / "stage4_ensemble_and_reconciliation.png"
        fig.tight_layout()
        fig.savefig(p8, dpi=dpi)
        plt.close(fig)
        outputs["stage4_ensemble_and_reconciliation"] = p8
    else:
        warnings.warn(
            "Skipping stage4_ensemble_and_reconciliation.png: missing E10 metadata.",
            UserWarning,
            stacklevel=2,
        )

    # 9. Stage 4: Direct L9 WRMSSE & 12-Level Summary.
    e08_meta = meta_by_id.get("E08")
    e12_meta = meta_by_id.get("E12")
    e13_meta = meta_by_id.get("E13")
    cmp_ids = [
        eid
        for eid in ("E08", "E09", "E10", "E11", "E11-DIR", "E12", "E13")
        if eid in meta_by_id
    ]
    if (e08_meta or e12_meta or e13_meta) and cmp_ids:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))
        l9_series: list[tuple[str, list[float], str]] = []
        l9_fold_ids: list[int] = list(fold_ids)
        if e08_meta and isinstance(e08_meta.get("fold_level_wrmsse"), Mapping):
            e08_fkeys = sorted(e08_meta["fold_level_wrmsse"].keys(), key=int)
            if e08_fkeys:
                l9_fold_ids = [int(fk) for fk in e08_fkeys]
            e08_l9_vals = [float(e08_meta["fold_level_wrmsse"][fk]["9"]) for fk in e08_fkeys]
            if e08_l9_vals:
                l9_series.append(
                    (f"E08 sum L12->L9 ({np.mean(e08_l9_vals):.4f})", e08_l9_vals, "#4C72B0")
                )
        if e12_meta and isinstance(e12_meta.get("l9_fold_wrmsse_e12_raw"), Sequence):
            e12_l9_vals = [float(v) for v in e12_meta["l9_fold_wrmsse_e12_raw"]]
            if e12_l9_vals:
                l9_series.append(
                    (f"E12 L9 LGBM raw ({np.mean(e12_l9_vals):.4f})", e12_l9_vals, "#DD8452")
                )
        if e13_meta and isinstance(e13_meta.get("l9_fold_wrmsse_e13_raw"), Sequence):
            e13_l9_vals = [float(v) for v in e13_meta["l9_fold_wrmsse_e13_raw"]]
            if e13_l9_vals:
                l9_series.append(
                    (f"E13 L9 MLP raw ({np.mean(e13_l9_vals):.4f})", e13_l9_vals, "#2CA02C")
                )

        if l9_series:
            n_l9_folds = min(len(vals) for _, vals, _ in l9_series)
            fx9 = np.arange(n_l9_folds)
            n_bars = len(l9_series)
            w9 = 0.75 / max(1, n_bars)
            offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * w9
            max_l9 = 0.0
            for (lbl, vals, col), off in zip(l9_series, offsets):
                sliced = vals[:n_l9_folds]
                ax1.bar(fx9 + off, sliced, w9, label=lbl, color=col)
                max_l9 = max(max_l9, max(sliced))
            ax1.set_xticks(fx9)
            ax1.set_xticklabels(
                [f"Fold {fid}" for fid in l9_fold_ids[:n_l9_folds]]
                if len(l9_fold_ids) >= n_l9_folds
                else [f"Fold {i}" for i in fx9]
            )
            ax1.set_ylim(0.0, max(1e-6, max_l9 * 1.22))
            ax1.legend(fontsize=8, loc="upper right")
        else:
            ax1.text(0.5, 0.5, "No L9 WRMSSE data available", ha="center", va="center")
        ax1.set_ylabel("Direct L9 WRMSSE (lower is better)")
        ax1.set_title("Direct Level-9 WRMSSE by Fold (Store x Dept)")
        ax1.grid(axis="y", alpha=0.3)

        cmp_means = [float(meta_by_id[eid]["val_wrmsse_mean"]) for eid in cmp_ids]
        cmp_stds = [float(meta_by_id[eid]["val_wrmsse_std"]) for eid in cmp_ids]
        cmp_colors = [
            "#2CA02C"
            if eid == "E13"
            else (
                "#55A868"
                if eid == "E12"
                else ("#4C72B0" if eid in ("E08", "E09", "E10") else "#C44E52")
            )
            for eid in cmp_ids
        ]
        y_pos = np.arange(len(cmp_ids))
        ax2.barh(y_pos, cmp_means[::-1], xerr=cmp_stds[::-1], color=cmp_colors[::-1], capsize=3)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(list(cmp_ids)[::-1])
        for idx_b, (m_val, s_val) in enumerate(zip(cmp_means[::-1], cmp_stds[::-1])):
            ax2.text(m_val + s_val + 0.003, idx_b, f"{m_val:.4f}", va="center", fontsize=8)
        ax2.set_xlim(
            min(cmp_means) - 0.09,
            max(m + s for m, s in zip(cmp_means, cmp_stds)) + 0.06,
        )
        ax2.set_xlabel("12-Level Hierarchical WRMSSE (mean +/- std)")
        cmp_span = f"{cmp_ids[0]}..{cmp_ids[-1]}"
        ax2.set_title(f"{n_folds_cv}-Fold CV Comparison: {cmp_span} (12 Levels)")
        ax2.grid(axis="x", alpha=0.3)
        p9 = out_dir / "stage4_l9_reconciliation_and_dl.png"
        fig.tight_layout()
        fig.savefig(p9, dpi=dpi)
        plt.close(fig)
        outputs["stage4_l9_reconciliation_and_dl"] = p9

    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho huấn luyện GĐ 3 (`baseline`), GĐ 4 (`stage4`) và xuất biểu đồ (`figures`).

    Ví dụ:
        python -m m5_forecasting.train --mode baseline --config configs/local.yaml
        python -m m5_forecasting.train --mode stage4 --config configs/stage4.yaml
        python -m m5_forecasting.train --mode figures
    """
    parser = argparse.ArgumentParser(
        prog="python -m m5_forecasting.train",
        description=(
            "Run M5 Stage 3 baselines (E00-E01), Stage 4 1-variable loop (E02..E13), "
            "or regenerate Stage 3-4 figures."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "stage4", "figures"),
        default="baseline",
        help=(
            "Execution mode: 'baseline' for Stage 3 (E00-E01), 'stage4' for E02..E13, "
            "or 'figures' to regenerate Stage 3-4 300-DPI PNGs."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional YAML override config path (defaults to configs/stage4.yaml in stage4 mode)."
        ),
    )
    parser.add_argument(
        "--experiments",
        default=None,
        help=(
            "Comma-separated Stage 4 experiment IDs (e.g., E02,E03,E04). "
            "Only valid with --mode stage4."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun selected Stage 4 experiments even if cached meta/OOF exist.",
    )
    args = parser.parse_args(argv)

    if args.mode != "stage4" and (args.experiments is not None or args.force):
        parser.error("--experiments and --force are only supported with --mode stage4.")

    paths = M5Paths.from_root()
    config_arg = args.config
    if config_arg is None and args.mode == "stage4":
        config_arg = "configs/stage4.yaml"

    override_cfg: dict[str, Any] | None = None
    if config_arg is not None:
        resolved_override = _resolve_override_path(config_arg, project_root=paths.root)
        override_cfg = _read_yaml_dict(resolved_override)

    if args.mode == "figures":
        fig_cfg = _resolve_stage3_config(override_cfg, paths)
        fig_paths = _apply_config_paths(paths, fig_cfg, explicit_override=override_cfg)
        generated = generate_stage3_4_figures(paths=fig_paths, config=override_cfg)
        print(
            f"Generated {len(generated)} Stage 3-4 figures in {fig_paths.figures_dir}",
            flush=True,
        )
        return 0

    if args.mode == "baseline":
        run_training(config=override_cfg, paths=paths)
        return 0

    exp_list: list[str] | None = None
    if args.experiments is not None:
        exp_list = [e.strip() for e in str(args.experiments).split(",") if e.strip()]
        if not exp_list:
            parser.error("--experiments must specify at least one experiment ID (e.g., E02,E03).")
    summary = run_stage4_suite(
        config=override_cfg or {},
        paths=paths,
        experiments=exp_list,
        force=bool(args.force),
    )
    print("\n=== Stage 4 Summary ===", flush=True)
    for eid, res in summary["experiments"].items():
        rt_val = res.get("train_time_sec")
        rm_val = res.get("peak_ram_mb")
        rt_str = (
            f"{float(rt_val):.1f}s"
            if is_valid_finite_nonneg_number(rt_val)
            else f"N/A ({res.get('runtime_status', 'unavailable')})"
        )
        rm_str = (
            f"{float(rm_val):.1f}MB"
            if is_valid_finite_nonneg_number(rm_val) and float(rm_val) > 0.0
            else f"N/A ({res.get('ram_status', 'unavailable')})"
        )
        print(
            f"  {eid:5s} | {res['model_name']:22s} | WRMSSE={res['val_wrmsse_mean']:.4f} "
            f"+/- {res['val_wrmsse_std']:.4f} | time={rt_str} | "
            f"RAM={rm_str} | {res['decision']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

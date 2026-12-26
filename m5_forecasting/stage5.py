"""Đánh giá, phân tích lỗi và giải thích mô hình trên OOF cho Giai đoạn 5 (`T06`, bước S1–S5).

Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`), theo `docs/TV3_ARCHITECTURE.md`.
Trước khi phân tích lỗi, ablation hay SHAP, module này chứng minh rằng OOF trong `models/` cho ra
đúng WRMSSE đã ghi ở `reports/experiments.csv`.
`python -m m5_forecasting.stage5` ghi bảng `reports/stage5_*.csv` và hình `reports/figures/GD5/`.
Ràng buộc chống rò rỉ: chỉ dùng `d_1..d_1913`, không mở `sales_train_evaluation.csv` (`L1.1`);
trọng số và mẫu số RMSSE chỉ tính từ tập Train của từng fold (`L2`).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5Paths,
    _load_layered_config,
)
from m5_forecasting.dataset import (
    STAGE2_MAX_VALID_DAY,
    _compute_sbc_metrics,
    _extract_sorted_day_columns,
    load_stage2_raw_tables,
    validate_locked_folds_frame,
)
from m5_forecasting.evaluate import (
    ERROR_TAXONOMY,
    cluster_bootstrap_weighted_diff,
    compare_paired_folds,
    diebold_mariano_test,
    generate_error_analysis_template,
    suggest_error_causes,
)
from m5_forecasting.train import (
    M5HierarchyMatrixEvaluator,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _extract_fold_splits,
    _precompute_fold_wrmsse_context,
    apply_causal_release_zero_mask,
    build_price_matrix,
    compute_train_release_mask,
)

# Ngưỡng lệch WRMSSE cho phép giữa hai máy, khớp `cross_platform_wrmsse_tol` trong `base.yaml`.
WRMSSE_TOLERANCE = 1e-4
RESCORE_REPORT_NAME = "stage5_oof_rescore.csv"
ABLATION_RETRAIN_NAME = "stage5_ablation_retrain.csv"


@dataclass(frozen=True)
class Stage5Context:
    """Dữ liệu dùng chung của Giai đoạn 5; hàng ma trận theo thứ tự `sales_train_validation.csv`.

    `fold_contexts` giữ sẵn `weights`, `denom`, `safe_denom` và `agg_true` của từng fold, nên chấm
    thêm một mảng OOF không phải tính lại mẫu số RMSSE.
    """

    sales_val_df: pd.DataFrame
    calendar_df: pd.DataFrame
    sales_mat: np.ndarray
    price_mat: np.ndarray
    day_cols: list[str]
    fold_splits: list[dict[str, Any]]
    evaluator: M5HierarchyMatrixEvaluator
    fold_contexts: list[dict[str, Any]]

    @property
    def oof_shape(self) -> tuple[int, int, int]:
        """Kích thước OOF bắt buộc `(n_folds, n_series, horizon)`."""
        return len(self.fold_splits), len(self.sales_val_df), len(self.fold_splits[0]["val_idx"])


def load_stage5_context(
    paths: M5Paths | None = None,
    config: dict[str, Any] | None = None,
) -> Stage5Context:
    """Nạp dữ liệu tới `valid_end_day` và `folds.csv` đã khóa, rồi tính sẵn ngữ cảnh chấm điểm.

    Tham số:
        paths: Bộ đường dẫn dự án; mặc định suy ra từ vị trí module.
        config: Cấu hình ghi đè lên `base.yaml` và `cv_temporal.yaml`.

    Trả về:
        `Stage5Context` sẵn sàng để chấm OOF.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    cfg = _load_layered_config(
        resolved_paths, extra_filenames=("cv_temporal.yaml",), override=config
    )
    cv_cfg = cfg.get("cv", {})
    valid_end_day = int(cfg.get("data", {}).get("valid_end_day", STAGE2_MAX_VALID_DAY))

    # Hàm này tự từ chối `valid_end_day > 1913` nên tập Test không thể lọt vào ngữ cảnh.
    calendar_df, prices_df, sales_val_df = load_stage2_raw_tables(
        raw_dir=resolved_paths.raw_data_dir, valid_end_day=valid_end_day
    )
    folds_df = validate_locked_folds_frame(
        pd.read_csv(
            resolved_paths.processed_data_dir / str(cv_cfg.get("folds_filename", "folds.csv"))
        ),
        valid_end_day=valid_end_day,
        embargo_days=int(cv_cfg.get("embargo_days", 0)),
    )
    day_cols, d_nums = _extract_sorted_day_columns(sales_val_df, valid_end_day=valid_end_day)
    fold_splits = _extract_fold_splits(folds_df, {int(d): i for i, d in enumerate(d_nums)})

    sales_mat = sales_val_df[day_cols].to_numpy(dtype=np.float32)
    price_mat = build_price_matrix(sales_val_df, calendar_df, prices_df, day_cols)
    evaluator = M5HierarchyMatrixEvaluator(sales_val_df)
    fold_contexts = _precompute_fold_wrmsse_context(
        evaluator,
        sales_mat,
        price_mat,
        fold_splits,
        int(cv_cfg.get("weight_window_days", M5_FORECAST_HORIZON)),
    )
    return Stage5Context(
        sales_val_df=sales_val_df,
        calendar_df=calendar_df,
        sales_mat=sales_mat,
        price_mat=price_mat,
        day_cols=day_cols,
        fold_splits=fold_splits,
        evaluator=evaluator,
        fold_contexts=fold_contexts,
    )


@dataclass(frozen=True)
class OofArtifact:
    """Dự đoán OOF của một thí nghiệm kèm metadata do TV2 ghi lại."""

    exp_id: str
    model_name: str
    path: Path
    oof: np.ndarray
    meta: dict[str, Any]


def load_oof_artifact(
    exp_id: str,
    expected_shape: tuple[int, int, int],
    paths: M5Paths | None = None,
) -> OofArtifact:
    """Nạp OOF của `exp_id` và từ chối tệp thiếu, lệch kích thước hoặc có giá trị bất hợp lệ.

    Đường dẫn OOF suy ra từ `model_name`, không dùng `oof_path` trong metadata vì đó là đường dẫn
    tuyệt đối trên máy của TV2.

    Tham số:
        exp_id: Mã thí nghiệm, ví dụ `"E08"` hoặc `"E06a"`.
        expected_shape: Kích thước bắt buộc, lấy từ `Stage5Context.oof_shape`.
        paths: Bộ đường dẫn dự án; mặc định suy ra từ vị trí module.

    Trả về:
        `OofArtifact` đã kiểm tra.

    Ngoại lệ:
        FileNotFoundError: Nếu thiếu metadata hoặc thiếu tệp OOF.
        ValueError: Nếu metadata không duy nhất hoặc sai `exp_id`, hoặc OOF sai kích thước, có
            `NaN`/`Inf`, có số âm, hay lệch `oof_mean` trong metadata.
    """
    models_dir = (paths if paths is not None else M5Paths.from_root()).models_dir
    slug = exp_id.lower()
    metas = sorted(models_dir.glob(f"{slug}_*_meta.json"))
    if not metas:
        raise FileNotFoundError(f"{exp_id}: no {slug}_*_meta.json in {models_dir}")
    if len(metas) > 1:
        raise ValueError(f"{exp_id}: ambiguous metadata files {[p.name for p in metas]}")
    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    if meta["exp_id"] != exp_id:
        raise ValueError(f"{exp_id}: metadata {metas[0].name} belongs to {meta['exp_id']}")

    oof_path = models_dir / f"oof_{slug}_{meta['model_name']}.npy"
    if not oof_path.is_file():
        raise FileNotFoundError(f"{exp_id}: missing OOF file {oof_path}")
    oof = np.load(oof_path, allow_pickle=False)
    if oof.shape != tuple(expected_shape):
        raise ValueError(f"{exp_id}: OOF shape {oof.shape} != expected {tuple(expected_shape)}")
    if not np.isfinite(oof).all():
        raise ValueError(f"{exp_id}: OOF contains non-finite values")
    if float(oof.min()) < 0.0:
        raise ValueError(f"{exp_id}: OOF contains negative predictions")
    # Bắt trường hợp `.npy` và metadata đến từ hai lần chạy khác nhau. Tính trung bình bằng
    # float64 còn TV2 có thể tính bằng float32, nên cần sai số tương đối thay vì so bằng.
    oof_mean = float(oof.mean(dtype=np.float64))
    if not np.isclose(oof_mean, float(meta["oof_mean"]), rtol=1e-6, atol=1e-9):
        raise ValueError(f"{exp_id}: OOF mean {oof_mean:.6f} != metadata {meta['oof_mean']:.6f}")
    return OofArtifact(exp_id, str(meta["model_name"]), oof_path, oof, meta)


def compute_oof_series_rmsse(oof: np.ndarray, ctx: Stage5Context) -> np.ndarray:
    """Tính RMSSE của từng chuỗi ở cả 12 cấp cho mọi fold.

    Tham số:
        oof: Dự đoán OOF `(n_folds, n_series, horizon)` ở cấp đáy.
        ctx: Ngữ cảnh từ `load_stage5_context()`.

    Trả về:
        Mảng `(n_folds, n_agg_series)`; cột theo thứ tự `ctx.evaluator.series_ids`.

    Ngoại lệ:
        ValueError: Nếu `oof` sai kích thước.
    """
    if oof.shape != ctx.oof_shape:
        raise ValueError(f"OOF shape {oof.shape} != expected {ctx.oof_shape}")
    rmsse = np.empty((len(ctx.fold_contexts), ctx.evaluator.n_agg_series), dtype=np.float64)
    for f_pos, fold in enumerate(ctx.fold_contexts):
        agg_pred = ctx.evaluator.agg_matrix @ oof[f_pos].astype(np.float64)
        mse = np.mean((fold["agg_true"] - agg_pred) ** 2, axis=1)
        # `safe_denom` kẹp mẫu số 0 về `1e-12` giống `compute_rmsse()`; `mse = 0` vẫn cho 0.
        rmsse[f_pos] = np.sqrt(mse / fold["safe_denom"])
    return rmsse


def score_oof(oof: np.ndarray, ctx: Stage5Context) -> tuple[np.ndarray, np.ndarray]:
    """Tính WRMSSE từng fold và từng cấp của một mảng OOF.

    Tham số:
        oof: Dự đoán OOF `(n_folds, n_series, horizon)` ở cấp đáy.
        ctx: Ngữ cảnh từ `load_stage5_context()`.

    Trả về:
        Bộ đôi `(fold_wrmsse, level_wrmsse)` có kích thước `(n_folds,)` và `(n_folds, 12)`.
    """
    weighted = compute_oof_series_rmsse(oof, ctx) * np.stack(
        [fold["weights"] for fold in ctx.fold_contexts]
    )
    n_levels = ctx.evaluator.n_levels
    # Trọng số mỗi cấp cộng lại bằng `1/12`, nên nhân 12 để về đúng thang WRMSSE của cấp đó.
    level_wrmsse = np.column_stack(
        [
            weighted[:, ctx.evaluator.level_masks[level]].sum(axis=1) * n_levels
            for level in range(1, n_levels + 1)
        ]
    )
    return weighted.sum(axis=1), level_wrmsse


def verify_oof_scores(
    ctx: Stage5Context,
    paths: M5Paths | None = None,
    tol: float = WRMSSE_TOLERANCE,
) -> pd.DataFrame:
    """Tính lại điểm mọi thí nghiệm trong `experiments.csv` và đối chiếu với số đã ghi.

    So cả trung bình và độ lệch chuẩn trong nhật ký lẫn điểm từng fold, từng cấp trong metadata,
    vì sai lệch ở hai fold có thể triệt tiêu nhau khi chỉ nhìn trung bình.

    Tham số:
        ctx: Ngữ cảnh từ `load_stage5_context()`.
        paths: Bộ đường dẫn dự án; mặc định suy ra từ vị trí module.
        tol: Độ lệch tuyệt đối tối đa cho phép.

    Trả về:
        Bảng một dòng mỗi thí nghiệm: điểm đã ghi, điểm tính lại, điểm từng fold, các độ lệch lớn
        nhất và cột `ok`.
    """
    resolved_paths = paths if paths is not None else M5Paths.from_root()
    log = pd.read_csv(resolved_paths.reports_dir / "experiments.csv")
    rows: list[dict[str, Any]] = []
    for record in log.itertuples(index=False):
        artifact = load_oof_artifact(record.exp_id, ctx.oof_shape, resolved_paths)
        folds, levels = score_oof(artifact.oof, ctx)
        meta_folds = np.array(artifact.meta["fold_wrmsse"], dtype=np.float64)
        meta_levels = np.array(
            [
                [artifact.meta["fold_level_wrmsse"][str(sp["fold"])][str(level)]
                 for level in range(1, ctx.evaluator.n_levels + 1)]
                for sp in ctx.fold_splits
            ],
            dtype=np.float64,
        )
        diffs = {
            "diff_mean": abs(float(folds.mean()) - record.val_wrmsse_mean),
            "diff_std": abs(float(folds.std()) - record.val_wrmsse_std),
            "max_diff_fold": float(np.abs(folds - meta_folds).max()),
            "max_diff_level": float(np.abs(levels - meta_levels).max()),
        }
        rows.append(
            {
                "exp_id": record.exp_id,
                "model_name": artifact.model_name,
                "logged_wrmsse": record.val_wrmsse_mean,
                "rescored_wrmsse": float(folds.mean()),
                **{f"fold_{sp['fold']}": v for sp, v in zip(ctx.fold_splits, folds, strict=True)},
                **diffs,
                "ok": all(diff <= tol for diff in diffs.values()),
            }
        )
    return pd.DataFrame(rows)


# Cấu hình đặc trưng của `E08`/`E09`: lọc số 0 cấu trúc, lag/rolling, giá và SNAP; không có TE.
E08_SPEC = Stage4FeatureSpec(
    filter_structural_zeros=True, use_lag_rolling=True, use_price_snap_interactions=True
)

# Các biến thể ablation: mỗi biến thể khác `full` đúng một nhóm đặc trưng.
ABLATION_SPECS: dict[str, Stage4FeatureSpec] = {
    "full": E08_SPEC,
    "no_lag_rolling": replace(E08_SPEC, use_lag_rolling=False),
    "no_price_snap": replace(E08_SPEC, use_price_snap_interactions=False),
    "no_zero_filter": replace(E08_SPEC, filter_structural_zeros=False),
    "add_target_encoding": replace(E08_SPEC, use_loo_te=True),
}
# Cùng đặc trưng với `full`, thêm ràng buộc "giá giảm thì dự báo không giảm".
MONOTONE_VARIANT = "monotone_price"
PRICE_FEATURES: tuple[str, ...] = (
    "sell_price",
    "price_rel_to_hist",
    "price_momentum_7d",
    "price_rel_to_max",
    "price_rel_to_dept",
)


class _ValOnlyFeatureStore(Stage4FeatureStore):
    """Kho đặc trưng dùng từ điển sự kiện của toàn bộ Train nhưng chỉ dựng ít ngày Train.

    Dựng đủ `X_tr` tốn hơn 6 GB RAM trong khi suy luận và SHAP chỉ cần `X_va`. Với cấu hình không có
    target encoding, `X_va` chỉ phụ thuộc Train qua từ điển sự kiện.
    """

    vocab_train_idx: np.ndarray | None = None

    def _fit_event_vocabs(self, train_col_indices: np.ndarray) -> dict[str, dict[str, int]]:
        source = train_col_indices if self.vocab_train_idx is None else self.vocab_train_idx
        return super()._fit_event_vocabs(source)


def build_feature_store(ctx: Stage5Context) -> _ValOnlyFeatureStore:
    """Tạo kho đặc trưng GĐ 4 trên dữ liệu của `ctx` với cấu hình lag/rolling mặc định của TV2."""
    return _ValOnlyFeatureStore(
        ctx.sales_val_df, ctx.calendar_df, ctx.sales_mat, ctx.price_mat, ctx.day_cols
    )


def build_validation_features(
    store: _ValOnlyFeatureStore, ctx: Stage5Context, fold_pos: int
) -> pd.DataFrame:
    """Dựng đặc trưng Validation của một fold; dòng xếp theo ngày trước, chuỗi sau."""
    split = ctx.fold_splits[fold_pos]
    store.vocab_train_idx = split["train_idx"]
    try:
        mats = store.build_fold_matrices(split["train_idx"][-1:], split["val_idx"], E08_SPEC)
    finally:
        store.vocab_train_idx = None
    return pd.DataFrame(mats["X_va"], columns=mats["feature_names"])


def load_e08_booster(fold_id: int, paths: M5Paths | None = None) -> xgb.Booster:
    """Nạp mô hình XGBoost `E08` của một fold (đã được TV2 cắt đúng `best_iter` cây)."""
    models_dir = (paths if paths is not None else M5Paths.from_root()).models_dir
    booster = xgb.Booster()
    booster.load_model(models_dir / f"e08_xgboost_fold_{fold_id}.ubj")
    booster.set_param({"device": "cpu"})
    return booster


def predict_e08_fold(
    booster: xgb.Booster, features: pd.DataFrame, ctx: Stage5Context, fold_pos: int
) -> np.ndarray:
    """Dự báo một fold như lúc sinh OOF: cắt không âm và đặt 0 cho SKU chưa mở bán."""
    # Mô hình được huấn luyện từ mảng NumPy nên không có tên cột; truyền mảng để khớp.
    raw = booster.predict(xgb.DMatrix(features.to_numpy()))
    n_series, horizon = ctx.oof_shape[1], ctx.oof_shape[2]
    pred = raw.reshape(horizon, n_series).T
    return apply_causal_release_zero_mask(
        pred, ctx.price_mat[:, ctx.fold_splits[fold_pos]["val_idx"]]
    )


def _sample_train_days(
    train_idx: np.ndarray, is_event: np.ndarray, day_stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Chọn ngày Train để học nhanh hơn, trả về chỉ số ngày và trọng số của từng ngày.

    Giữ mọi ngày có sự kiện với trọng số 1. Nếu chỉ nhảy cách đều thì có thể sót hết các ngày Giáng
    sinh, và mô hình không biết hôm đó cửa hàng đóng cửa. Ngày thường lấy mỗi `day_stride` ngày một
    ngày, đếm lùi từ cuối, với trọng số bằng nghịch đảo tỷ lệ lấy mẫu.
    """
    ordinary = train_idx[~is_event[train_idx]]
    picked = ordinary[::-1][::day_stride][::-1]
    days = np.concatenate([train_idx[is_event[train_idx]], picked])
    weights = np.concatenate(
        [np.ones(len(days) - len(picked)), np.full(len(picked), len(ordinary) / len(picked))]
    )
    order = np.argsort(days, kind="mergesort")
    return days[order], weights[order]


def run_feature_ablation(
    ctx: Stage5Context,
    specs: dict[str, Stage4FeatureSpec] | None = None,
    day_stride: int = 5,
    num_rounds: int = 250,
    n_threads: int = 16,
) -> pd.DataFrame:
    """Huấn luyện lại XGBoost khi bật/tắt từng nhóm đặc trưng, mỗi lần đổi đúng một thứ.

    Đây là bản thu nhỏ của `E08` để chạy được trên CPU: giữ toàn bộ khoảng lịch sử nhưng lấy mẫu
    ngày bằng `_sample_train_days()`, và học nhanh gấp đôi với một nửa số cây. Số cây cố định, không
    dừng sớm, nên tập Validation không tham gia chọn mô hình. Chỉ đọc chênh lệch giữa các biến thể,
    không so điểm tuyệt đối với `E08`.

    Tham số:
        ctx: Ngữ cảnh từ `load_stage5_context()`.
        specs: Các biến thể đặc trưng; mặc định `ABLATION_SPECS`. Có `full` thì chạy thêm
            `MONOTONE_VARIANT` trên cùng ma trận.
        day_stride: Lấy mỗi bao nhiêu ngày thường một ngày.
        num_rounds: Số cây cố định.
        n_threads: Số luồng CPU.

    Trả về:
        Bảng `variant`, `fold`, `wrmsse`, `price_cut_total_ratio` (tổng dự báo khi giảm giá 20% chia
        tổng dự báo gốc; `NaN` nếu không đo), `n_features`, `train_rows`, `seconds`.
    """
    store = build_feature_store(ctx)
    params = {
        "objective": "reg:tweedie",
        "tweedie_variance_power": 1.1,
        "tree_method": "hist",
        "learning_rate": 0.1,
        "max_depth": 8,
        "min_child_weight": 50.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "max_bin": 256,
        "seed": DEFAULT_SEED,
        "nthread": n_threads,
    }
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    is_event = calendar["event_name_1"].notna().to_numpy()
    rows: list[dict[str, Any]] = []
    for f_pos, split in enumerate(ctx.fold_splits):
        train_idx, day_weights = _sample_train_days(split["train_idx"], is_event, day_stride)
        on_sale = np.isfinite(ctx.price_mat[:, split["val_idx"]]).T.ravel()
        for name, spec in (specs if specs is not None else ABLATION_SPECS).items():
            mats = store.build_fold_matrices(train_idx, split["val_idx"], spec)
            # Dòng Train xếp theo ngày trước nên trọng số ngày được lặp theo số chuỗi mỗi ngày.
            rows_per_day = np.full(len(train_idx), ctx.oof_shape[1])
            if spec.filter_structural_zeros:
                released, _ = compute_train_release_mask(
                    store.price_mat, store.day_wm_yr_wk, train_idx
                )
                rows_per_day = released.sum(axis=0)
            dtrain = xgb.QuantileDMatrix(
                mats.pop("X_tr"),
                label=mats["y_tr"],
                weight=np.repeat(day_weights, rows_per_day),
                nthread=n_threads,
            )
            features = pd.DataFrame(mats["X_va"], columns=mats["feature_names"], copy=False)
            constraint = tuple(-1 if col in PRICE_FEATURES else 0 for col in features)
            runs = {name: params}
            if name == "full":
                runs[MONOTONE_VARIANT] = params | {"monotone_constraints": constraint}
            for variant, run_params in runs.items():
                started = time.perf_counter()
                booster = xgb.train(run_params, dtrain, num_boost_round=num_rounds)
                pred = predict_e08_fold(booster, features, ctx, f_pos)
                fold = ctx.fold_contexts[f_pos]
                mse = np.mean((fold["agg_true"] - ctx.evaluator.agg_matrix @ pred) ** 2, axis=1)
                price_ratio = np.nan
                if name == "full":
                    checks = run_behavioral_checks(booster, features[on_sale].iloc[::20])
                    price_ratio = checks.set_index("check").loc[PRICE_CHECK, "total_ratio"]
                rows.append(
                    {
                        "variant": variant,
                        "fold": int(split["fold"]),
                        "wrmsse": float(
                            np.sum(np.sqrt(mse / fold["safe_denom"]) * fold["weights"])
                        ),
                        "price_cut_total_ratio": float(price_ratio),
                        "n_features": features.shape[1],
                        "train_rows": mats["n_train_rows"],
                        "seconds": round(time.perf_counter() - started, 1),
                    }
                )
                print(rows[-1], flush=True)
            del mats, dtrain, booster, features
    return pd.DataFrame(rows)


# (thành phần, biến thể có, biến thể không có).
RETRAIN_COMPONENTS: tuple[tuple[str, str, str], ...] = (
    ("Đặc trưng lag/rolling", "full", "no_lag_rolling"),
    ("Đặc trưng giá và SNAP", "full", "no_price_snap"),
    ("Lọc số 0 cấu trúc", "full", "no_zero_filter"),
    ("Target encoding (LOO)", "add_target_encoding", "full"),
    ("Ràng buộc đơn điệu theo giá", MONOTONE_VARIANT, "full"),
)


def summarize_retrain_ablation(results: pd.DataFrame) -> pd.DataFrame:
    """Tính hiệu WRMSSE "có − không có" từng fold và t-CI 95% từ bảng `run_feature_ablation()`."""
    wide = results.pivot(index="fold", columns="variant", values="wrmsse")
    rows = []
    for component, with_variant, without_variant in RETRAIN_COMPONENTS:
        with_scores = wide[with_variant].to_numpy()
        without_scores = wide[without_variant].to_numpy()
        test = compare_paired_folds(with_scores, without_scores)
        rows.append(
            {
                "component": component,
                "with_wrmsse": float(with_scores.mean()),
                "without_wrmsse": float(without_scores.mean()),
                "wins_with": test["wins_a"],
                "mean_diff": test["mean_diff"],
                "ci_low": test["ci_low"],
                "ci_high": test["ci_high"],
                **{
                    f"diff_fold_{fold}": float(diff)
                    for fold, diff in zip(wide.index, with_scores - without_scores, strict=True)
                },
            }
        )
    return pd.DataFrame(rows)


def _wrmsse_level_12_rows(ctx: Stage5Context) -> tuple[np.ndarray, np.ndarray]:
    """Vị trí các chuỗi cấp 12 trong mảng tổng hợp và hàng cấp đáy tương ứng của chúng."""
    agg_rows = np.flatnonzero(ctx.evaluator.level_masks[ctx.evaluator.n_levels])
    # Cấp 12 xếp theo bảng chữ cái nên khác thứ tự hàng của tệp doanh số.
    return agg_rows, ctx.evaluator.agg_matrix[agg_rows].indices


def bottom_level_scores(oof: np.ndarray, ctx: Stage5Context) -> tuple[np.ndarray, np.ndarray]:
    """RMSSE và trọng số cấp 12 theo thứ tự hàng cấp đáy, mỗi mảng `(n_folds, n_series)`.

    Trọng số được chuẩn hóa để cộng lại bằng 1 trong mỗi fold.
    """
    agg_rows, bottom_rows = _wrmsse_level_12_rows(ctx)
    rmsse = np.empty(ctx.oof_shape[:2])
    weights = np.empty(ctx.oof_shape[:2])
    rmsse[:, bottom_rows] = compute_oof_series_rmsse(oof, ctx)[:, agg_rows]
    weights[:, bottom_rows] = np.stack([f["weights"][agg_rows] for f in ctx.fold_contexts])
    return rmsse, weights * ctx.evaluator.n_levels


def build_error_table(oof: np.ndarray, ctx: Stage5Context) -> pd.DataFrame:
    """Lập bảng lỗi cho mọi cặp (fold, chuỗi đáy) kèm nhãn nguyên nhân gợi ý.

    `contribution` là `trọng số x RMSSE` ở cấp 12. `bias_share` là phần sai số bình phương do lệch
    mức trung bình cả kỳ; gần 1 nghĩa là dự báo sai mức, gần 0 nghĩa là sai theo từng ngày.

    Tham số:
        oof: Dự đoán OOF `(n_folds, n_series, horizon)`.
        ctx: Ngữ cảnh từ `load_stage5_context()`.

    Trả về:
        Bảng `n_folds * n_series` dòng, xếp theo fold rồi theo hàng của tệp doanh số.
    """
    rmsse, weights = bottom_level_scores(oof, ctx)
    ids = ctx.sales_val_df[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].astype(str)
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    snap_by_series = np.stack(
        [calendar[f"snap_{state}"].to_numpy(dtype=bool) for state in ids["state_id"]]
    )
    frames = []
    for f_pos, split in enumerate(ctx.fold_splits):
        tr, va = split["train_idx"], split["val_idx"]
        truth, pred = ctx.sales_mat[:, va].astype(np.float64), oof[f_pos].astype(np.float64)
        error = pred - truth
        sse = (error**2).sum(axis=1)
        table = ids.assign(
            fold=int(split["fold"]),
            series_pos=np.arange(len(ids)),
            rmsse=rmsse[f_pos],
            weight=weights[f_pos],
            contribution=rmsse[f_pos] * weights[f_pos],
            actual_total=truth.sum(axis=1),
            predicted_total=pred.sum(axis=1),
            bias_share=error.shape[1] * error.mean(axis=1) ** 2 / np.where(sse > 0, sse, 1.0),
            worst_day=split["val_days"][np.abs(error).argmax(axis=1)],
        ).reset_index(drop=True)
        causes = suggest_error_causes(
            history=ctx.sales_mat[:, tr],
            history_prices=ctx.price_mat[:, tr],
            y_true=truth,
            y_pred=pred,
            prices=ctx.price_mat[:, va],
            event_days=calendar["event_name_1"].notna().to_numpy()[va],
            snap_days=snap_by_series[:, va],
        )
        frames.append(pd.concat([table, causes], axis=1))
    return pd.concat(frames, ignore_index=True)


def select_error_sample(error_table: pd.DataFrame, n_samples: int = 100) -> pd.DataFrame:
    """Chọn các lỗi đóng góp WRMSSE lớn nhất, chia đều theo fold, và điền nhãn gợi ý.

    Cột `reviewed` để `False`: chỉ người rà soát mới được đổi sang `True`.
    """
    suggested = error_table[list(ERROR_TAXONOMY)]
    sample = generate_error_analysis_template(
        error_table.drop(columns=list(ERROR_TAXONOMY)),
        n_samples=n_samples,
        rank_by="contribution",
        stratify_by="fold",
    )
    sample[list(ERROR_TAXONOMY)] = suggested.loc[sample.index]
    sample["reviewed"] = False
    return sample.sort_values(["fold", "contribution"], ascending=[True, False])


def estimate_cause_ceilings(
    oof: np.ndarray, ctx: Stage5Context, error_table: pd.DataFrame
) -> pd.DataFrame:
    """Tính cận trên cải thiện: WRMSSE giảm bao nhiêu nếu dự báo đúng hoàn toàn nhóm bị gắn nhãn.

    Một chuỗi có thể mang nhiều nhãn, nên các cận trên không cộng dồn được với nhau.
    """
    base = float(score_oof(oof, ctx)[0].mean())
    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits])
    flags = {cause: error_table[cause].to_numpy(dtype=bool) for cause in ERROR_TAXONOMY}
    flags["(không nhãn nào)"] = ~error_table[list(ERROR_TAXONOMY)].any(axis=1).to_numpy()
    n_folds = len(ctx.fold_splits)
    rows = []
    for cause, flag in flags.items():
        fixed = np.where(flag.reshape(ctx.oof_shape[:2])[:, :, None], truth, oof)
        score = float(score_oof(fixed, ctx)[0].mean())
        rows.append(
            {
                "cause": cause,
                "n_windows": int(flag.sum()),
                "share_windows": float(flag.mean()),
                "share_level12_error": float(
                    error_table.loc[flag, "contribution"].sum()
                    / error_table["contribution"].sum()
                ),
                "mean_level12_weight": float(error_table.loc[flag, "weight"].sum() / n_folds),
                "wrmsse_if_perfect": score,
                "ceiling_gain": base - score,
            }
        )
    return pd.DataFrame(rows)


def decompose_errors(
    oof: np.ndarray, ctx: Stage5Context, error_table: pd.DataFrame
) -> pd.DataFrame:
    """Tách sai số bình phương cấp 12 thành lệch mức, nhiễu ngẫu nhiên tối thiểu và phần còn lại.

    Nhiễu tối thiểu lấy theo Poisson: dù biết đúng mức bán trung bình, sai số bình phương mỗi ngày
    vẫn bằng chính mức đó. Nhu cầu thật thường biến động hơn Poisson nên đây là mức thận trọng.
    Mức bán lấy từ dự báo. Ba phần được chia tỷ lệ trong từng cửa sổ rồi lấy trung bình theo
    `contribution`.

    Trả về:
        Bảng `group`, `share_error`, `level_bias`, `poisson_noise`, `other` (cộng bằng 1).
    """
    parts = []
    for f_pos, split in enumerate(ctx.fold_splits):
        pred = oof[f_pos].astype(np.float64)
        error = ctx.sales_mat[:, split["val_idx"]] - pred
        mse = np.maximum(np.mean(error**2, axis=1), 1e-12)
        bias = np.mean(error, axis=1) ** 2 / mse
        noise = np.minimum(np.maximum(pred.mean(axis=1), 0.0) / mse, 1.0 - bias)
        parts.append(np.column_stack([bias, noise, 1.0 - bias - noise]))
    shares = np.vstack(parts)
    impact = error_table["contribution"].to_numpy()
    labelled = error_table[list(ERROR_TAXONOMY)].any(axis=1).to_numpy()
    rows = []
    for name, mask in (
        ("Tất cả", np.ones(len(impact), dtype=bool)),
        ("Có nhãn nguyên nhân", labelled),
        ("Không nhãn", ~labelled),
    ):
        if not mask.any() or impact[mask].sum() <= 0.0:
            continue
        mean = np.average(shares[mask], axis=0, weights=impact[mask])
        rows.append(
            {
                "group": name,
                "share_error": float(impact[mask].sum() / impact.sum()),
                "level_bias": float(mean[0]),
                "poisson_noise": float(mean[1]),
                "other": float(mean[2]),
            }
        )
    return pd.DataFrame(rows)


def measure_holiday_placebo(oof: np.ndarray, ctx: Stage5Context) -> pd.DataFrame:
    """Đo tỷ lệ nhãn `holiday_event_shift` khi dời lịch sự kiện và SNAP đi 7, 14, 21 ngày.

    Dời theo bội số của 7 giữ nguyên thứ trong tuần. Tỷ lệ ở lịch giả là mức nền do ngẫu nhiên; chỉ
    phần vượt mức đó mới là dấu hiệu của ngày lễ/SNAP.
    """
    _, weights = bottom_level_scores(oof, ctx)
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    event = calendar["event_name_1"].notna().to_numpy()
    snap = np.stack(
        [
            calendar[f"snap_{state}"].to_numpy(dtype=bool)
            for state in ctx.sales_val_df["state_id"].astype(str)
        ]
    )
    rows = []
    for shift in (0, 7, 14, 21):
        rate, revenue = [], []
        for f_pos, split in enumerate(ctx.fold_splits):
            recent, va = split["train_idx"][-56:], split["val_idx"]
            flag = suggest_error_causes(
                history=ctx.sales_mat[:, recent],
                history_prices=ctx.price_mat[:, recent],
                y_true=ctx.sales_mat[:, va].astype(np.float64),
                y_pred=oof[f_pos].astype(np.float64),
                prices=ctx.price_mat[:, va],
                event_days=np.roll(event[va], shift),
                snap_days=np.roll(snap[:, va], shift, axis=1),
            )["holiday_event_shift"].to_numpy()
            rate.append(flag.mean())
            revenue.append(weights[f_pos][flag].sum())
        rows.append(
            {
                "shift_days": shift,
                "share_windows": float(np.mean(rate)),
                "share_revenue": float(np.mean(revenue)),
            }
        )
    return pd.DataFrame(rows)


def rebuild_bottom_up_blend(ctx: Stage5Context, paths: M5Paths | None = None) -> np.ndarray:
    """Dựng lại OOF blend của `E10` trước bước nhân hệ số ngành hàng.

    TV2 chỉ lưu OOF sau khi nhân hệ số. Hàm này trộn lại theo trọng số Nested LOFO trong metadata và
    kiểm tra kết quả khớp `bottom_up_fold_wrmsse`.

    Ngoại lệ:
        ValueError: Nếu điểm dựng lại lệch quá `WRMSSE_TOLERANCE`.
    """
    meta = load_oof_artifact("E10", ctx.oof_shape, paths).meta
    weights = np.array(meta["lofo_weights_per_fold"])
    blend = np.zeros(ctx.oof_shape)
    for k, name in enumerate(meta["candidate_names"]):
        candidate = load_oof_artifact(name.split("_")[0], ctx.oof_shape, paths).oof
        blend += weights[:, k][:, None, None] * candidate
    for f_pos, split in enumerate(ctx.fold_splits):
        blend[f_pos] = apply_causal_release_zero_mask(
            blend[f_pos], ctx.price_mat[:, split["val_idx"]]
        )
    gap = np.abs(score_oof(blend, ctx)[0] - np.array(meta["bottom_up_fold_wrmsse"])).max()
    if not gap <= WRMSSE_TOLERANCE:
        raise ValueError(f"Rebuilt bottom-up blend is off by {gap:.2e} from metadata")
    return blend


def compare_models(
    oofs: dict[str, np.ndarray], pairs: Sequence[tuple[str, str]], ctx: Stage5Context
) -> pd.DataFrame:
    """So từng cặp mô hình theo ba góc: từng fold, theo sản phẩm và theo ngày.

    - Fold: hiệu WRMSSE 12 cấp trên 5 fold, kèm t-CI 95% và Wilcoxon.
    - Sản phẩm: cluster bootstrap theo `item_id` trên RMSSE cấp 12 gộp 5 fold.
    - Ngày: Diebold–Mariano trên tổn thất ngày `sum_j w_j * e_jt^2 / denom_j` của cả 12 cấp.

    Hiệu luôn là `A - B`; giá trị âm nghĩa là A tốt hơn.
    """
    clusters = np.tile(ctx.sales_val_df["item_id"].astype(str).to_numpy(), len(ctx.fold_splits))
    needed = {name for pair in pairs for name in pair}
    folds, bottom, daily = {}, {}, {}
    for name in needed:
        folds[name] = score_oof(oofs[name], ctx)[0]
        bottom[name], weights = bottom_level_scores(oofs[name], ctx)
        daily[name] = np.concatenate(
            [
                (ctx_f["weights"] / ctx_f["safe_denom"])
                @ (ctx_f["agg_true"] - ctx.evaluator.agg_matrix @ oofs[name][f_pos]) ** 2
                for f_pos, ctx_f in enumerate(ctx.fold_contexts)
            ]
        )
    rows = []
    for a, b in pairs:
        by_fold = compare_paired_folds(folds[a], folds[b])
        est, low, high = cluster_bootstrap_weighted_diff(
            bottom[a].ravel(), bottom[b].ravel(), weights.ravel(), clusters
        )
        dm_stat, dm_p = diebold_mariano_test(daily[a], daily[b], horizon=ctx.oof_shape[2])
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                **by_fold,
                "level12_diff": est,
                "level12_ci_low": low,
                "level12_ci_high": high,
                "dm_stat": dm_stat,
                "dm_p": dm_p,
            }
        )
    return pd.DataFrame(rows)


def disaggregate_scores(oofs: dict[str, np.ndarray], ctx: Stage5Context) -> pd.DataFrame:
    """Rã RMSSE có trọng số ở cấp 12 theo bang, cửa hàng, ngành hàng, lớp SBC và cold-start.

    Lớp SBC và nhóm cold-start (dưới 56 ngày có giá) xác định riêng từng fold, chỉ từ tập Train.

    Trả về:
        Bảng một dòng mỗi `(axis, group, model)`: số cửa sổ, tỷ trọng doanh thu, RMSSE có trọng số
        và `bias` (tổng dự báo / tổng thực tế - 1).
    """
    n_folds, n_series, _ = ctx.oof_shape
    truth = np.stack([ctx.sales_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]).sum(axis=2)
    groups: dict[str, np.ndarray] = {
        axis: np.tile(ctx.sales_val_df[axis].astype(str).to_numpy(), (n_folds, 1))
        for axis in ("state_id", "store_id", "cat_id", "dept_id")
    }
    sbc = np.empty((n_folds, n_series), dtype=object)
    cold = np.empty((n_folds, n_series), dtype=object)
    for f_pos, split in enumerate(ctx.fold_splits):
        on_sale = np.isfinite(ctx.price_mat[:, split["train_idx"]])
        sbc[f_pos] = _compute_sbc_metrics(ctx.sales_mat[:, split["train_idx"]], on_sale)[-1]
        cold[f_pos] = np.where(on_sale.sum(axis=1) < 56, "Dưới 56 ngày", "Từ 56 ngày")
    groups["sbc_class"], groups["cold_start"] = sbc, cold

    rows = []
    for model, oof in oofs.items():
        rmsse, weights = bottom_level_scores(oof, ctx)
        predicted = oof.astype(np.float64).sum(axis=2)
        for axis, labels in groups.items():
            for group in sorted(set(labels.ravel())):
                mask = labels == group
                w = weights[mask]
                rows.append(
                    {
                        "axis": axis,
                        "group": group,
                        "model": model,
                        "n_windows": int(mask.sum()),
                        "revenue_share": float(w.sum() / n_folds),
                        "weighted_rmsse": float((w * rmsse[mask]).sum() / w.sum())
                        if w.sum() > 0
                        else float("nan"),
                        "bias": float(predicted[mask].sum() / truth[mask].sum() - 1.0),
                    }
                )
    return pd.DataFrame(rows)


def compute_shap_values(
    booster: xgb.Booster, features: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Tính SHAP bằng `pred_contribs` của XGBoost, ở thang log của Tweedie.

    Trả về:
        Bộ đôi `(phi, base)`: `phi` có kích thước như `features`; `exp(base + phi.sum(axis=1))` bằng
        dự báo, nên đóng góp `phi` nghĩa là nhân dự báo với `exp(phi)`.

    Ngoại lệ:
        ValueError: Nếu tổng SHAP không khớp đầu ra của mô hình.
    """
    dmatrix = xgb.DMatrix(features.to_numpy())
    contribs = booster.predict(dmatrix, pred_contribs=True)
    margin = booster.predict(dmatrix, output_margin=True)
    if not np.allclose(contribs.sum(axis=1), margin, atol=1e-3):
        raise ValueError("SHAP contributions do not sum to the model margin")
    return contribs[:, :-1], contribs[:, -1]


def is_history_feature(name: str) -> bool:
    """Cho biết đặc trưng có thuộc nhóm lịch sử bán (lag, rolling, tỷ lệ ngày 0) hay không."""
    return name.startswith(("lag_", "roll_")) or name in ("zero_rate_28", "days_since_last_sale")


def measure_shap_stability(phis: Sequence[np.ndarray], features: Sequence[str]) -> pd.DataFrame:
    """Xếp hạng đặc trưng theo trung bình `|phi|` ở từng fold để xem thứ hạng có ổn định không."""
    importance = pd.DataFrame(
        {f"rank_fold_{i}": np.abs(phi).mean(axis=0) for i, phi in enumerate(phis)},
        index=pd.Index(features, name="feature"),
    )
    order = importance.mean(axis=1).sort_values(ascending=False, kind="mergesort").index
    return importance.rank(ascending=False).astype(int).loc[order].reset_index()


def compare_feature_directions(
    features: pd.DataFrame, phi: pd.DataFrame, actual: np.ndarray
) -> pd.DataFrame:
    """So chiều của từng đặc trưng với lượng bán thật và với chính SHAP của nó.

    `rho_sales` là tương quan Spearman giữa giá trị đặc trưng và lượng bán thật, `rho_shap` là giữa
    giá trị và `phi`. Hai số trái dấu là dấu hiệu cần giải thích, chưa chắc là lỗi, vì SHAP tính khi
    các đặc trưng khác đã có mặt. Dòng `zero_rate_28 (cả nhóm)` dùng tổng `phi` của
    nhóm lịch sử bán.
    """
    sales = pd.Series(np.asarray(actual, dtype=np.float64), index=features.index)
    history = [c for c in features if is_history_feature(c)]
    price = [c for c in PRICE_FEATURES if c in features]
    pairs = [(name, name, phi[name]) for name in [*history, *price]]
    pairs.append(("zero_rate_28 (cả nhóm)", "zero_rate_28", phi[history].sum(axis=1)))
    return pd.DataFrame(
        [
            {
                "feature": label,
                "rho_sales": float(features[name].corr(sales, method="spearman")),
                "rho_shap": float(features[name].corr(contribution, method="spearman")),
            }
            for label, name, contribution in pairs
        ]
    )


def compare_eda_with_shap(
    features: pd.DataFrame, phi: pd.DataFrame, series_pos: np.ndarray, ctx: Stage5Context
) -> pd.DataFrame:
    """Đặt quy luật thứ trong tuần, SNAP và Giáng sinh trong dữ liệu cạnh hệ số nhân từ SHAP.

    Phía dữ liệu dùng 365 ngày cuối của `d_1..d_1913`, riêng Giáng sinh dùng mọi năm. Phía SHAP là
    `exp(trung bình phi)`. SNAP cộng `phi` của mọi đặc trưng SNAP rồi chia nhóm có cho nhóm không.
    `eda_ratio_same_half` chỉ so các ngày 1–15, vì SNAP luôn rơi vào nửa đầu tháng.
    """
    calendar = ctx.calendar_df.set_index("d").loc[ctx.day_cols]
    recent = np.arange(max(0, len(calendar) - 365), len(calendar))
    recent_cal = calendar.iloc[recent]
    daily = ctx.sales_mat.sum(axis=0, dtype=np.float64)
    rows = []

    wday = recent_cal["wday"].to_numpy()
    for day in range(1, 8):
        rows.append(
            {
                "pattern": "Thứ trong tuần",
                "group": ("T7", "CN", "T2", "T3", "T4", "T5", "T6")[day - 1],
                "eda_ratio": daily[recent][wday == day].mean() / daily[recent].mean(),
                "shap_factor": np.exp(phi.loc[features["wday"] == day, "wday"].mean()),
            }
        )

    snap_phi = phi[[c for c in phi if c.startswith("snap_")]].sum(axis=1).to_numpy()
    snap_on = features["snap_active"].to_numpy() > 0
    first_half = pd.to_datetime(recent_cal["date"]).dt.day.to_numpy() <= 15
    states = ctx.sales_val_df["state_id"].astype(str).to_numpy()
    cats = ctx.sales_val_df["cat_id"].astype(str).to_numpy()
    for state in sorted(set(states)):
        flag = recent_cal[f"snap_{state}"].to_numpy(dtype=bool)
        for cat in sorted(set(cats)):
            in_group = (states == state) & (cats == cat)
            if not in_group[series_pos].any():
                continue
            sales = ctx.sales_mat[np.ix_(in_group, recent)].sum(axis=0, dtype=np.float64)
            row_in = in_group[series_pos]
            rows.append(
                {
                    "pattern": "SNAP",
                    "group": f"{state} {cat}",
                    "eda_ratio": sales[flag].mean() / sales[~flag].mean(),
                    "eda_ratio_same_half": sales[flag & first_half].mean()
                    / sales[~flag & first_half].mean(),
                    "shap_factor": np.exp(
                        snap_phi[row_in & snap_on].mean() - snap_phi[row_in & ~snap_on].mean()
                    ),
                }
            )

    # Mã Giáng sinh phụ thuộc từ điển từng fold nên nhận diện qua tháng và ngày.
    is_xmas = (calendar["event_name_1"] == "Christmas").to_numpy()
    xmas_rows = (features["month"] == 12) & (features["mday"] == 25)
    if is_xmas.any() and xmas_rows.any():
        rows.append(
            {
                "pattern": "Giáng sinh",
                "group": "25/12",
                "eda_ratio": daily[is_xmas].mean() / daily.mean(),
                "shap_factor": np.exp(phi.loc[xmas_rows, "event_name_1"].mean()),
            }
        )
    return pd.DataFrame(rows)


def measure_history_correlation(ctx: Stage5Context) -> pd.DataFrame:
    """Đo tương quan Spearman giữa mức bán quá khứ và 28 ngày kiểm định của từng fold.

    So trung bình `k` ngày Train cuối với trung bình 28 ngày kiểm định. Dòng `1 ngày` so doanh số
    ngày Train cuối với một ngày cách đó đúng 28 ngày, tương ứng `lag_28`.
    """
    rows = []
    for split in ctx.fold_splits:
        future = ctx.sales_mat[:, split["val_idx"]]
        on_sale = np.isfinite(ctx.price_mat[:, split["train_idx"][-1]])
        for window in (1, 7, 14, 28, 56):
            past = ctx.sales_mat[:, split["train_idx"][-window:]].mean(axis=1, dtype=np.float64)
            target = future[:, -1] if window == 1 else future.mean(axis=1, dtype=np.float64)
            rows.append(
                {
                    "history": f"{window} ngày",
                    "fold": int(split["fold"]),
                    "spearman": float(
                        pd.Series(past[on_sale]).corr(pd.Series(target[on_sale]), method="spearman")
                    ),
                }
            )
    return pd.DataFrame(rows)


PRICE_CHECK = "Giảm giá 20% thì dự báo không giảm"


def run_behavioral_checks(booster: xgb.Booster, features: pd.DataFrame) -> pd.DataFrame:
    """Chạy CheckList (MFT, INV, DIR) trên mô hình thật bằng cách sửa đặc trưng đầu vào.

    Tham số:
        booster: Mô hình `E08` của một fold.
        features: Các dòng đặc trưng Validation của SKU đã mở bán.

    Trả về:
        Bảng `check`, `kind`, `pass_rate` (tỷ lệ dòng đạt), `median_ratio` (trung vị mới / gốc)
        và `total_ratio` (tổng dự báo mới / tổng dự báo gốc).
    """
    def predict(frame: pd.DataFrame) -> np.ndarray:
        return booster.predict(xgb.DMatrix(frame.to_numpy()))

    base = predict(features)
    history = [c for c in features if c.startswith(("lag_", "roll_"))]

    no_sales = features.copy()
    no_sales[history] = 0.0
    no_sales["zero_rate_28"] = 1.0
    no_sales["days_since_last_sale"] = np.maximum(no_sales["days_since_last_sale"], 90.0)
    no_sales_pred = predict(no_sales)

    order = np.random.default_rng(DEFAULT_SEED).permutation(len(features))
    shuffled = predict(features.iloc[order])

    more_sales = features.copy()
    more_sales[history] *= 1.5
    more_pred = predict(more_sales)

    cheaper = features.copy()
    cheaper["sell_price"] *= 0.8
    for col in PRICE_FEATURES[1:]:
        cheaper[col] = (1.0 + cheaper[col]) * 0.8 - 1.0
    cheaper_pred = predict(cheaper)

    checks = [
        ("Lịch sử toàn 0 thì dự báo < 0,5", "MFT", no_sales_pred < 0.5, no_sales_pred, base),
        ("Đảo dòng, dự báo giữ nguyên", "INV", shuffled == base[order], shuffled, base[order]),
        ("Lịch sử bán x1,5 thì dự báo tăng", "DIR", more_pred > base, more_pred, base),
        (PRICE_CHECK, "DIR", cheaper_pred >= base, cheaper_pred, base),
    ]
    return pd.DataFrame(
        [
            {
                "check": name,
                "kind": kind,
                "pass_rate": float(np.mean(ok)),
                "median_ratio": float(np.median(new / old)),
                "total_ratio": float(new.sum(dtype=np.float64) / old.sum(dtype=np.float64)),
            }
            for name, kind, ok, new, old in checks
        ]
    )


# (thành phần, bản có, bản không có, mô hình nền). Hiệu luôn là "có - không có".
OOF_ABLATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("Hệ số nhân theo ngành hàng", "E10", "E10-BU", "Ensemble"),
    ("Blend với LightGBM", "E10-BU", "E08", "XGBoost"),
    ("Đặc trưng giá và SNAP", "E05", "E03", "LightGBM"),
    ("Đặc trưng lag/rolling", "E03", "E02", "LightGBM"),
    ("Lọc số 0 cấu trúc", "E02", "E01", "LightGBM"),
    ("Target encoding (LOO)", "E04", "E03", "LightGBM"),
)
MODEL_PAIRS: tuple[tuple[str, str], ...] = (
    ("E01", "E00"),
    ("E08", "E00"),
    ("E08", "E01"),
    ("E10", "E00"),
    ("E10", "E01"),
    ("E10", "E08"),
    ("E10-BU", "E08"),
)
SHAP_ROWS_PER_FOLD = 4000


def run_error_step(oofs: dict[str, np.ndarray], ctx: Stage5Context, reports_dir: Path) -> None:
    """Ghi bảng 100 mẫu lỗi, cận trên cải thiện và mức nền giả dược cho ứng viên `E08`."""
    table = build_error_table(oofs["E08"], ctx)
    sheet_path = reports_dir / "stage5_error_sample_100.csv"
    # Không ghi đè khi đã có người rà soát, vì cột `reviewed`/`notes` là công sức làm tay.
    if sheet_path.is_file():
        existing_sheet = pd.read_csv(sheet_path, keep_default_na=False)
        has_reviewed = (
            "reviewed" in existing_sheet.columns
            and existing_sheet["reviewed"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes"})
            .any()
        )
    else:
        has_reviewed = False
    if has_reviewed:
        print(f"Kept {sheet_path}: it already contains reviewed rows")
    else:
        select_error_sample(table).to_csv(sheet_path, index=False)
    estimate_cause_ceilings(oofs["E08"], ctx, table).to_csv(
        reports_dir / "stage5_cause_ceilings.csv", index=False
    )
    decompose_errors(oofs["E08"], ctx, table).to_csv(
        reports_dir / "stage5_error_decomposition.csv", index=False
    )
    measure_holiday_placebo(oofs["E08"], ctx).to_csv(
        reports_dir / "stage5_holiday_placebo.csv", index=False
    )


def run_comparison_step(
    oofs: dict[str, np.ndarray], ctx: Stage5Context, reports_dir: Path
) -> None:
    """Ghi bảng kiểm định, ablation từ OOF, điểm 12 cấp và điểm rã nhóm."""
    compare_models(oofs, MODEL_PAIRS, ctx).to_csv(
        reports_dir / "stage5_model_comparison.csv", index=False
    )
    ablation = compare_models(oofs, [(a, b) for _, a, b, _ in OOF_ABLATIONS], ctx)
    ablation.insert(0, "component", [name for name, *_ in OOF_ABLATIONS])
    ablation.insert(1, "base_model", [base for *_, base in OOF_ABLATIONS])
    for f_pos, split in enumerate(ctx.fold_splits):
        ablation[f"diff_fold_{split['fold']}"] = [
            score_oof(oofs[a], ctx)[0][f_pos] - score_oof(oofs[b], ctx)[0][f_pos]
            for _, a, b, _ in OOF_ABLATIONS
        ]
    ablation.to_csv(reports_dir / "stage5_ablation_oof.csv", index=False)

    level_rows = []
    for model in ("E00", "E01", "E08", "E10-BU", "E10"):
        levels = score_oof(oofs[model], ctx)[1]
        for level in range(1, levels.shape[1] + 1):
            level_rows.append(
                {
                    "model": model,
                    "level": level,
                    "wrmsse_mean": float(levels[:, level - 1].mean()),
                    "wrmsse_std": float(levels[:, level - 1].std()),
                }
            )
    pd.DataFrame(level_rows).to_csv(reports_dir / "stage5_level_scores.csv", index=False)
    disaggregate_scores({m: oofs[m] for m in ("E00", "E08", "E10")}, ctx).to_csv(
        reports_dir / "stage5_disaggregated.csv", index=False
    )


def run_shap_step(
    oof: np.ndarray, ctx: Stage5Context, paths: M5Paths, figures_dir: Path
) -> None:
    """Tính SHAP cho `E08`: tầm quan trọng toàn cục, summary, 5 waterfall và CheckList.

    Mỗi fold lấy ngẫu nhiên `SHAP_ROWS_PER_FOLD` dòng của SKU đã mở bán và dùng đúng mô hình của
    fold đó. Waterfall là lỗi đóng góp lớn nhất của từng fold tại ngày sai nhiều nhất,
    bỏ qua chuỗi đã giải thích ở fold trước để các ca không trùng sản phẩm.
    """
    import shap

    store = build_feature_store(ctx)
    ranked_errors = build_error_table(oof, ctx).sort_values(
        "contribution", ascending=False, kind="mergesort"
    )
    explained_series: set[int] = set()
    rng = np.random.default_rng(DEFAULT_SEED)
    phis, samples, checks, cases = [], [], [], []
    for f_pos, split in enumerate(ctx.fold_splits):
        fold = int(split["fold"])
        features = build_validation_features(store, ctx, f_pos)
        booster = load_e08_booster(fold, paths)
        pred = predict_e08_fold(booster, features, ctx, f_pos)
        on_sale = np.isfinite(ctx.price_mat[:, split["val_idx"]])
        # Mô hình và đặc trưng phải tái tạo được OOF, nếu không SHAP giải thích nhầm mô hình.
        gap = float(np.abs(pred - oof[f_pos])[on_sale].max())
        if gap > 1e-3:
            raise ValueError(f"Fold {fold}: E08 model does not reproduce its OOF (gap {gap:.2e})")

        rows = rng.choice(np.flatnonzero(on_sale.T.ravel()), SHAP_ROWS_PER_FOLD, replace=False)
        sample = features.iloc[np.sort(rows)]
        phi, _ = compute_shap_values(booster, sample)
        phis.append(phi)
        samples.append(sample)
        checks.append(run_behavioral_checks(booster, sample).assign(fold=fold))

        case = ranked_errors[
            (ranked_errors["fold"] == fold) & ~ranked_errors["series_pos"].isin(explained_series)
        ].iloc[0]
        explained_series.add(int(case["series_pos"]))
        day_pos = int(case["worst_day"] - split["val_days"][0])
        row = features.iloc[[day_pos * ctx.oof_shape[1] + int(case["series_pos"])]]
        case_phi, case_base = compute_shap_values(booster, row)
        actual = float(ctx.sales_mat[int(case["series_pos"]), split["val_idx"][day_pos]])
        predicted = float(np.exp(case_base[0] + case_phi[0].sum()))
        cases.append(
            {
                "fold": fold,
                "item_id": case["item_id"],
                "store_id": case["store_id"],
                "day": int(case["worst_day"]),
                "actual": actual,
                "predicted": predicted,
                "top_features": "; ".join(
                    f"{features.columns[j]} x{np.exp(case_phi[0][j]):.2f}"
                    for j in np.argsort(-np.abs(case_phi[0]))[:5]
                ),
            }
        )
        explanation = shap.Explanation(
            case_phi[0], case_base[0], row.to_numpy()[0], feature_names=list(row.columns)
        )
        shap.plots.waterfall(explanation, max_display=12, show=False)
        plt.title(
            f"{case['item_id']} tại {case['store_id']}, d_{int(case['worst_day'])} (fold {fold}): "
            f"dự báo {predicted:.1f}, thực tế {actual:.0f}",
            fontsize=12,
        )
        plt.xlabel("Đóng góp SHAP (thang log của Tweedie)")
        _save_figure(figures_dir / f"stage5_shap_waterfall_fold_{fold}.png")

    phi_all, sample_all = np.vstack(phis), pd.concat(samples, ignore_index=True)
    importance = pd.DataFrame(
        {"feature": sample_all.columns, "mean_abs_shap": np.abs(phi_all).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    importance["share"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance.to_csv(paths.reports_dir / "stage5_shap_importance.csv", index=False)
    pd.concat(checks).groupby(["check", "kind"], sort=False)[
        ["pass_rate", "median_ratio", "total_ratio"]
    ].mean().reset_index().to_csv(paths.reports_dir / "stage5_behavioral_checks.csv", index=False)
    pd.DataFrame(cases).to_csv(paths.reports_dir / "stage5_shap_cases.csv", index=False)

    # Chỉ số dòng gốc xếp ngày trước, chuỗi sau nên suy ra được chuỗi và ngày của từng dòng mẫu.
    n_series = ctx.oof_shape[1]
    series_pos = np.concatenate([part.index.to_numpy() % n_series for part in samples])
    actual = np.concatenate(
        [
            ctx.sales_mat[
                part.index.to_numpy() % n_series, sp["val_idx"][part.index.to_numpy() // n_series]
            ]
            for part, sp in zip(samples, ctx.fold_splits, strict=True)
        ]
    )
    phi_frame = pd.DataFrame(phi_all, columns=sample_all.columns)
    for name, frame in (
        ("shap_stability", measure_shap_stability(phis, list(sample_all))),
        ("shap_directions", compare_feature_directions(sample_all, phi_frame, actual)),
        ("eda_shap_alignment", compare_eda_with_shap(sample_all, phi_frame, series_pos, ctx)),
        ("history_correlation", measure_history_correlation(ctx)),
    ):
        frame.to_csv(paths.reports_dir / f"stage5_{name}.csv", index=False)

    shap.plots.beeswarm(
        shap.Explanation(phi_all, data=sample_all.to_numpy(), feature_names=list(sample_all)),
        max_display=20,
        show=False,
    )
    plt.title("20 đặc trưng ảnh hưởng nhất đến XGBoost E08 (OOF, 5 fold)", fontsize=12)
    plt.xlabel("Đóng góp SHAP (thang log của Tweedie)")
    _save_figure(figures_dir / "stage5_shap_summary.png")


# Màu cố định theo mô hình để người đọc không phải học lại giữa các hình.
MODEL_COLORS = {"E00": "#00b894", "E08": "#257de0", "E10-BU": "#c2c2c2", "E10": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LEVEL_NAMES = (
    "1 Tổng",
    "2 Bang",
    "3 Cửa hàng",
    "4 Ngành hàng",
    "5 Nhóm hàng",
    "6 Bang × ngành",
    "7 Bang × nhóm",
    "8 Cửa hàng × ngành",
    "9 Cửa hàng × nhóm",
    "10 Mặt hàng",
    "11 Mặt hàng × bang",
    "12 Mặt hàng × cửa hàng",
)


def _save_figure(path: Path) -> None:
    """Lưu hình hiện tại ở 200 DPI rồi đóng để không giữ bộ nhớ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close("all")


def _style_axis(ax: Any, title: str, xlabel: str, ylabel: str = "", grid: str = "x") -> None:
    """Áp kiểu chung: tiêu đề căn trái, lưới mảnh, bỏ viền thừa."""
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def _plot_ablation(retrain: pd.DataFrame, ablation: pd.DataFrame, figures_dir: Path) -> None:
    """Vẽ ablation: đặc trưng lấy từ bản huấn luyện lại, bước ghép mô hình lấy từ OOF."""
    diff_cols = [c for c in ablation if c.startswith("diff_fold_")]
    parts = summarize_retrain_ablation(retrain).set_index("component")
    blend_steps = ablation.loc[["Blend với LightGBM", "Hệ số nhân theo ngành hàng"]]
    both = pd.concat([parts, blend_steps])[[*diff_cols, "mean_diff"]]
    both = both.sort_values("mean_diff", kind="mergesort")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    rows = np.arange(len(both))
    for col in diff_cols:
        ax.scatter(both[col], rows, s=28, color="#9dc8f7", zorder=2)
    ax.scatter(both["mean_diff"], rows, s=80, color="#257de0", edgecolor="white", zorder=3)
    for row, mean in zip(rows, both["mean_diff"], strict=True):
        ax.annotate(f"{mean:+.3f}", (mean, row), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_yticks(rows, both.index)
    ax.set_ylim(len(both) - 0.5, -0.7)
    _style_axis(ax, "Đóng góp của từng thành phần (nhạt: từng fold, đậm: trung bình)",
                "Thay đổi WRMSSE khi có thành phần (âm là có ích)")
    _save_figure(figures_dir / "stage5_ablation.png")


def plot_stage5_figures(reports_dir: Path, figures_dir: Path) -> None:
    """Vẽ các hình GĐ 5 từ những bảng CSV đã ghi trong `reports_dir`."""
    # 1. Điểm từng fold: E08, blend và E10.
    ablation = pd.read_csv(reports_dir / "stage5_ablation_oof.csv").set_index("component")
    diff_cols = [c for c in ablation if c.startswith("diff_fold_")]
    scores = pd.read_csv(reports_dir / RESCORE_REPORT_NAME).set_index("exp_id")
    fold_cols = [c for c in scores if c.startswith("fold_")]
    e10 = scores.loc["E10", fold_cols].to_numpy(dtype=float)
    lines = {
        "E08": scores.loc["E08", fold_cols].to_numpy(dtype=float),
        "E10-BU": e10
        - ablation.loc["Hệ số nhân theo ngành hàng", diff_cols].to_numpy(dtype=float),
        "E10": e10,
    }
    labels = {"E08": "E08 XGBoost", "E10-BU": "Blend, chưa nhân hệ số", "E10": "E10 đã nhân hệ số"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    # Blend gần trùng E08 nên vẽ thành dải xám rộng nằm dưới để vẫn thấy cả hai.
    for model in ("E10-BU", "E08", "E10"):
        is_band = model == "E10-BU"
        ax.plot(lines[model], color=MODEL_COLORS[model], linewidth=9 if is_band else 2,
                marker=None if is_band else "o", markersize=7, markeredgecolor="white",
                solid_capstyle="round", label=labels[model])
    for x, offset, align in ((0, -12, "right"), (len(e10) - 1, 12, "left")):
        for model in ("E08", "E10"):
            ax.annotate(f"{lines[model][x]:.3f}", (x, lines[model][x]), ha=align, va="center",
                        xytext=(offset, 0), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xticks(range(len(e10)), [f"Fold {i}" for i in range(len(e10))])
    ax.margins(x=0.12, y=0.15)
    _style_axis(ax, "Nhân hệ số ngành hàng giúp fold 1–3 nhưng hại fold 0 và fold 4",
                "Fold 4 gần tập Test nhất", "WRMSSE (thấp hơn là tốt hơn)", grid="y")
    ax.legend(frameon=False, fontsize=9)
    _save_figure(figures_dir / "stage5_fold_scores.png")

    # 2. Điểm theo 12 cấp.
    levels = pd.read_csv(reports_dir / "stage5_level_scores.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(LEVEL_NAMES))
    # E10 vẽ nhỏ hơn và nằm trên E08 vì hai mô hình gần như trùng nhau ở mọi cấp.
    for model, label, size in (("E00", "E00 Seasonal Naive", 70), ("E08", "E08 XGBoost", 150),
                               ("E10", "E10 Ensemble", 35)):
        values = levels[levels["model"] == model].sort_values("level")["wrmsse_mean"]
        ax.scatter(values, y, s=size, color=MODEL_COLORS[model], edgecolor="white", label=label,
                   zorder=3)
    ax.set_yticks(y, LEVEL_NAMES)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    _style_axis(ax, "Dự báo tốt ở cấp tổng hợp, khó nhất ở cấp mặt hàng",
                "WRMSSE của cấp, trung bình 5 fold (thấp hơn là tốt hơn)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _save_figure(figures_dir / "stage5_level_scores.png")

    # 3. Ablation: cần bảng của bước `ablation`, vốn không nằm trong `DEFAULT_STEPS`.
    retrain_path = reports_dir / ABLATION_RETRAIN_NAME
    if retrain_path.is_file():
        _plot_ablation(pd.read_csv(retrain_path), ablation, figures_dir)
    else:
        print(
            f"WARNING: missing {retrain_path}; skipped stage5_ablation.png "
            "(run `python -m m5_forecasting.stage5 --steps ablation,figures`)"
        )

    # 4. Cận trên cải thiện theo nguyên nhân.
    ceilings = pd.read_csv(reports_dir / "stage5_cause_ceilings.csv").sort_values("ceiling_gain")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(ceilings["cause"], ceilings["ceiling_gain"], color="#257de0", height=0.6)
    for bar, gain, share in zip(
        bars, ceilings["ceiling_gain"], ceilings["share_windows"], strict=True
    ):
        # Nhãn luôn nằm bên phải trục 0 để cột âm không đè lên tên nguyên nhân.
        ax.annotate(f"{gain:+.3f} ({share:.1%} số cửa sổ)",
                    (max(gain, 0.0), bar.get_y() + bar.get_height() / 2), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.margins(x=0.3)
    _style_axis(ax, "Phần lớn sai số không thuộc 5 nguyên nhân định sẵn",
                "WRMSSE giảm tối đa nếu dự báo đúng hoàn toàn nhóm này")
    _save_figure(figures_dir / "stage5_cause_ceilings.png")

    # 5. Đối chiếu EDA và SHAP.
    aligned = pd.read_csv(reports_dir / "stage5_eda_shap_alignment.csv")
    week = aligned[aligned["pattern"] == "Thứ trong tuần"]
    week = week.set_index("group").loc[["T2", "T3", "T4", "T5", "T6", "T7", "CN"]].reset_index()
    snap = aligned[(aligned["pattern"] == "SNAP") & aligned["group"].str.endswith("FOODS")]
    history = pd.read_csv(reports_dir / "stage5_history_correlation.csv")
    history = history.groupby("history", sort=False)["spearman"].mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), width_ratios=[1.5, 1, 1.2])
    for ax, frame in ((axes[0], week), (axes[1], snap)):
        for column, color, label, offset in (
            ("eda_ratio", "#f47230", "Dữ liệu (EDA)", -0.1),
            ("shap_factor", "#257de0", "SHAP của E08", 0.1),
        ):
            ax.scatter(np.arange(len(frame)) + offset, frame[column], s=60, color=color,
                       edgecolor="white", label=label, zorder=3)
        ax.axhline(1, color="#c2c2c2", linewidth=1)
        ax.set_xticks(range(len(frame)), frame["group"].str.replace(" FOODS", ""))
    axes[1].set_xlim(-0.6, len(snap) - 0.4)
    _style_axis(axes[0], "Thứ trong tuần", "", "Hệ số nhân (1 = bình thường)", grid="y")
    _style_axis(axes[1], "Ngày có SNAP, ngành FOODS", "", grid="y")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    bars = axes[2].bar(history.index, history, color="#257de0", width=0.6)
    axes[2].bar_label(bars, [f"{v:.2f}" for v in history], padding=3, fontsize=9, color=INK)
    axes[2].set_ylim(0, 1)
    _style_axis(axes[2], "Lịch sử bán dự đoán 28 ngày sau", "Độ dài lịch sử lấy trung bình",
                "Tương quan Spearman", grid="y")
    fig.tight_layout()
    _save_figure(figures_dir / "stage5_eda_shap.png")


STEPS: tuple[str, ...] = ("verify", "errors", "compare", "shap", "ablation", "figures")
# `ablation` huấn luyện lại 30 mô hình trên CPU nên chỉ chạy khi được gọi tên.
DEFAULT_STEPS: tuple[str, ...] = ("verify", "errors", "compare", "shap", "figures")


def run_stage5(
    steps: Sequence[str] = DEFAULT_STEPS,
    paths: M5Paths | None = None,
    config: dict[str, Any] | None = None,
) -> int:
    """Chạy các bước GĐ 5 trên OOF; trả `1` nếu đối chiếu OOF với nhật ký thất bại.

    Tham số:
        steps: Tập con của `STEPS`.
        paths: Bộ đường dẫn dự án; mặc định suy ra từ vị trí module.
        config: Cấu hình ghi đè, chuyển cho `load_stage5_context()`.

    Ngoại lệ:
        ValueError: Nếu có bước lạ hoặc cấu hình đòi dữ liệu sau `d_1913`.
    """
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError(f"unknown step(s): {', '.join(unknown)}")

    paths = paths if paths is not None else M5Paths.from_root()
    figures_dir = paths.figures_dir / "GD5"
    if set(steps) != {"figures"}:
        ctx = load_stage5_context(paths, config)
    if "verify" in steps:
        report = verify_oof_scores(ctx, paths)
        report.to_csv(paths.reports_dir / RESCORE_REPORT_NAME, index=False)
        shown = ["exp_id", "logged_wrmsse", "rescored_wrmsse", "max_diff_fold", "ok"]
        print(report[shown].to_string(index=False))
        if not bool(report["ok"].all()):
            # Mọi phân tích phía sau đều vô nghĩa nếu OOF không khớp nhật ký.
            return 1
    if {"errors", "compare", "shap"} & set(steps):
        oofs = {
            exp_id: load_oof_artifact(exp_id, ctx.oof_shape, paths).oof
            for exp_id in ("E00", "E01", "E02", "E03", "E04", "E05", "E08", "E10")
        }
        oofs["E10-BU"] = rebuild_bottom_up_blend(ctx, paths)
    if "errors" in steps:
        run_error_step(oofs, ctx, paths.reports_dir)
    if "compare" in steps:
        run_comparison_step(oofs, ctx, paths.reports_dir)
    if "shap" in steps:
        run_shap_step(oofs["E08"], ctx, paths, figures_dir)
    if "ablation" in steps:
        retrain = run_feature_ablation(ctx)
        retrain.to_csv(paths.reports_dir / ABLATION_RETRAIN_NAME, index=False)
        summarize_retrain_ablation(retrain).to_csv(
            paths.reports_dir / "stage5_ablation_summary.csv", index=False
        )
    if "figures" in steps:
        plot_stage5_figures(paths.reports_dir, figures_dir)
    print(f"Finished steps: {', '.join(steps)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Phân tích tham số dòng lệnh rồi gọi `run_stage5()`."""
    parser = argparse.ArgumentParser(
        prog="python -m m5_forecasting.stage5",
        description="Stage 5 evaluation on OOF predictions (never reads d_1914..d_1941).",
    )
    parser.add_argument(
        "--steps",
        default=",".join(DEFAULT_STEPS),
        help=f"Comma-separated steps from {', '.join(STEPS)} "
        "(default: all except ablation, which retrains 30 models on CPU).",
    )
    steps = [step.strip() for step in parser.parse_args(argv).steps.split(",")]
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        parser.error(f"unknown step(s): {', '.join(unknown)}")
    return run_stage5(steps)


if __name__ == "__main__":
    raise SystemExit(main())

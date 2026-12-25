"""Lớp tương thích ngược cho các module GĐ 5–6 từng import từ `m5_forecasting.stage4`.

Từ commit tái cấu trúc CCDS v2 (`4733ec7`), toàn bộ logic Giai đoạn 4 đã được gộp vào
`m5_forecasting/train.py`. Module này tái xuất (re-export) đúng các ký hiệu mà
`benchmark.py`, `final_test.py`, `stage5.py` và `weekly.py` sử dụng.
"""

from __future__ import annotations

from m5_forecasting.train import (
    E11_TREND_STOCKOUT_NAMES,
    Stage4FeatureSpec,
    Stage4FeatureStore,
    _precompute_fold_wrmsse_context,
    _resolve_stage4_config,
    apply_causal_release_zero_mask,
    compute_causal_lag_rolling_2d,
    compute_causal_trend_stockout_2d,
    compute_train_release_mask,
    run_e10_oof_blend_and_reconciliation,
    run_lgbm_experiment,
    run_xgboost_experiment,
)

__all__ = [
    "E11_TREND_STOCKOUT_NAMES",
    "Stage4FeatureSpec",
    "Stage4FeatureStore",
    "_precompute_fold_wrmsse_context",
    "_resolve_stage4_config",
    "apply_causal_release_zero_mask",
    "compute_causal_lag_rolling_2d",
    "compute_causal_trend_stockout_2d",
    "compute_train_release_mask",
    "run_e10_oof_blend_and_reconciliation",
    "run_lgbm_experiment",
    "run_xgboost_experiment",
]

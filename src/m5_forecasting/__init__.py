"""M5 Forecasting – Accuracy (Pipeline Colab PA 3 phân vùng theo cửa hàng)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0-dev"
PACKAGE_STAGE = "day0-blueprint"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SplitSpec": ("m5_forecasting.splits", "SplitSpec"),
    "WRMSSEEvaluator": ("m5_forecasting.metrics", "WRMSSEEvaluator"),
    "audit_unv06_snaive_and_edges": ("m5_forecasting.metrics", "audit_unv06_snaive_and_edges"),
    "build_prices_weight_window": ("m5_forecasting.metrics", "build_prices_weight_window"),
    "build_store_features": ("m5_forecasting.features", "build_store_features"),
    "compute_sbc_audit": ("m5_forecasting.eda_plots", "compute_sbc_audit"),
    "estimate_oof_sigma": ("m5_forecasting.inventory_sim", "estimate_oof_sigma"),
    "evaluate_baseline_cv_suite": ("m5_forecasting.metrics", "evaluate_baseline_cv_suite"),
    "get_memory_stats": ("m5_forecasting.config", "get_memory_stats"),
    "get_split": ("m5_forecasting.splits", "get_split"),
    "load_configs": ("m5_forecasting.config", "load_configs"),
    "load_splits": ("m5_forecasting.splits", "load_splits"),
    "make_store_wrmsse_feval": ("m5_forecasting.metrics", "make_store_wrmsse_feval"),
    "predict_croston_sba": ("m5_forecasting.baselines", "predict_croston_sba"),
    "predict_ma28": ("m5_forecasting.baselines", "predict_ma28"),
    "predict_snaive": ("m5_forecasting.baselines", "predict_snaive"),
    "prepare_base_by_store": ("m5_forecasting.prep", "prepare_base_by_store"),
    "resolve_work_paths": ("m5_forecasting.config", "resolve_work_paths"),
    "run_day1_probe": ("m5_forecasting.day1_probe", "run_day1_probe"),
    "run_eda_plots": ("m5_forecasting.eda_plots", "run_eda_plots"),
    "run_inventory_simulation": ("m5_forecasting.inventory_sim", "run_inventory_simulation"),
    "run_pa3_lgbm": ("m5_forecasting.train_lgbm", "run_pa3_lgbm"),
    "run_pipeline": ("m5_forecasting.run_pipeline", "run_pipeline"),
    "run_ridge_direct28_cv": ("m5_forecasting.baselines", "run_ridge_direct28_cv"),
    "run_smoke": ("m5_forecasting.cli", "run_smoke"),
    "sync_cache_to_drive": ("m5_forecasting.config", "sync_cache_to_drive"),
    "sync_drive_to_cache": ("m5_forecasting.config", "sync_drive_to_cache"),
    "train_store_lgbm": ("m5_forecasting.train_lgbm", "train_store_lgbm"),
    "validate_prediction_frame": ("m5_forecasting.metrics", "validate_prediction_frame"),
}

__all__ = ["PACKAGE_STAGE", "__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"Module {__name__!r} không có thuộc tính {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

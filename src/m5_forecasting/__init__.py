"""M5 Forecasting – Accuracy (PA 3 Store-Partitioned Colab Pipeline)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0-dev"
PACKAGE_STAGE = "day0-blueprint"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SplitSpec": ("m5_forecasting.splits", "SplitSpec"),
    "WRMSSEEvaluator": ("m5_forecasting.metrics", "WRMSSEEvaluator"),
    "build_store_features": ("m5_forecasting.features", "build_store_features"),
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
    "run_smoke": ("m5_forecasting.cli", "run_smoke"),
}

__all__ = ["PACKAGE_STAGE", "__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""M5 Forecasting Accuracy package (CCDS v2 benchmark-integrity layout)."""

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5_FORECAST_HORIZON,
    M5_NUM_HIERARCHY_LEVELS,
    M5_OPTIMIZING_METRIC,
    M5Paths,
    get_reproducibility_metadata,
    load_config,
    seed_everything,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_SEED",
    "M5_FORECAST_HORIZON",
    "M5_NUM_HIERARCHY_LEVELS",
    "M5_OPTIMIZING_METRIC",
    "M5Paths",
    "get_reproducibility_metadata",
    "load_config",
    "seed_everything",
]

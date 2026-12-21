"""Gói `m5_forecasting` cho bài toán dự báo doanh số M5 (bố cục CCDS v2).

Nằm ở lớp gốc của DAG `data -> train -> evaluate` (kế hoạch 8 giai đoạn, GĐ 0–7).
Hạ tầng dùng chung do TV1 và TV2 phối hợp quản lý theo `RUBRIC_AND_TEAM_PLAN.md`.
Tái xuất các hằng số và tiện ích tái lập cốt lõi để kiểm soát tính nhất quán toàn gói.
"""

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

# Chỉ xuất hằng số và hàm cấu hình nhẹ để tránh nạp sớm thư viện ML nặng khi import gói.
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

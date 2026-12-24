"""Nạp cấu hình YAML, phân giải đường dẫn chuẩn CCDS v2 và cố định tái lập.

Cung cấp nền tảng dùng chung cho mọi nút của DAG `data -> train -> evaluate` (GĐ 0–7).
Thuộc phạm vi hạ tầng do TV2 chủ trì cùng TV1/TV3 (hạng mục `T01` trong kế hoạch nhóm).
Cố định `M5_FORECAST_HORIZON=28`, `seed` xác định và tách biệt thư mục dữ liệu thô/xử lý.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Các hằng số bất biến theo luật cuộc thi M5: dự báo 28 ngày, 12 cấp phân cấp, WRMSSE.
M5_FORECAST_HORIZON: int = 28
M5_NUM_HIERARCHY_LEVELS: int = 12
M5_OPTIMIZING_METRIC: str = "WRMSSE"
DEFAULT_SEED: int = 42


def _default_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc repository suy ra từ vị trí module hiện tại."""
    return Path(__file__).resolve().parent.parent


def resolve_raw_data_dir(project_root: Path | None = None) -> Path:
    """Xác định thư mục dữ liệu thô, ưu tiên `data_raw/` hơn `data/raw/`.

    Giữ tương thích ngược với cấu trúc `data_raw/` sẵn có của dự án.

    Tham số:
        project_root: Thư mục gốc tùy chọn; mặc định lấy thư mục cha của `m5_forecasting/`.

    Trả về:
        Đường dẫn `<root>/data_raw` nếu tồn tại và chứa `.csv` hoặc `.gitkeep`;
        ngược lại trả về `<root>/data/raw`.
    """
    root = Path(project_root) if project_root is not None else _default_project_root()
    legacy_raw = root / "data_raw"
    if legacy_raw.is_dir() and (
        (legacy_raw / ".gitkeep").exists() or any(legacy_raw.glob("*.csv"))
    ):
        return legacy_raw
    return root / "data" / "raw"


@dataclass(frozen=True)
class M5Paths:
    """Tập hợp đường dẫn bất biến chuẩn CCDS v2 để tránh ghi đè chéo dữ liệu."""

    root: Path
    raw_data_dir: Path
    interim_data_dir: Path
    processed_data_dir: Path
    configs_dir: Path
    models_dir: Path
    reports_dir: Path
    figures_dir: Path

    @classmethod
    def from_root(cls, project_root: Path | None = None) -> M5Paths:
        """Khởi tạo `M5Paths` neo theo `project_root` (hoặc gốc repository)."""
        root = (
            Path(project_root).resolve()
            if project_root is not None
            else _default_project_root().resolve()
        )
        return cls(
            root=root,
            raw_data_dir=resolve_raw_data_dir(root),
            interim_data_dir=root / "data" / "interim",
            processed_data_dir=root / "data" / "processed",
            configs_dir=root / "configs",
            models_dir=root / "models",
            reports_dir=root / "reports",
            figures_dir=root / "reports" / "figures",
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Gộp đệ quy dict `override` vào bản sao của `base` mà không sửa tại chỗ.

    Tham số:
        base: Từ điển cấu hình nền ban đầu.
        override: Từ điển cấu hình ghi đè các khóa tương ứng.

    Trả về:
        Từ điển mới đã kết hợp sâu giữa `base` và `override`.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    """Đọc file YAML và bảo đảm cấu trúc cấp cao nhất là một `dict`.

    Tham số:
        path: Đường dẫn file YAML cần đọc.

    Trả về:
        Nội dung cấu hình dạng từ điển (rỗng nếu file trống).

    Ngoại lệ:
        FileNotFoundError: Khi file không tồn tại.
        ValueError: Khi cấu trúc cấp cao nhất không phải ánh xạ YAML.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}, got {type(loaded)}")
    return loaded


def load_config(
    config_path: Path | str | None = None,
    base_path: Path | str | None = None,
) -> dict[str, Any]:
    """Nạp `configs/base.yaml` và gộp sâu file ghi đè thử nghiệm nếu có.

    Tham số:
        config_path: Đường dẫn YAML ghi đè (tuyệt đối, theo CWD, hoặc theo gốc repo).
        base_path: Đường dẫn YAML nền; mặc định là `configs/base.yaml`.

    Trả về:
        Từ điển cấu hình đã hợp nhất.

    Ngoại lệ:
        FileNotFoundError: Khi không tìm thấy file nền hoặc file ghi đè.
        ValueError: Khi file YAML không phải ánh xạ hợp lệ ở cấp cao nhất.
    """
    paths = M5Paths.from_root()
    resolved_base = Path(base_path) if base_path is not None else paths.configs_dir / "base.yaml"
    # Cho phép truyền đường dẫn tương đối theo CWD hoặc theo gốc repo để CLI linh hoạt.
    if not resolved_base.is_absolute() and not resolved_base.exists():
        resolved_base = paths.root / resolved_base

    config = _read_yaml_dict(resolved_base)
    if config_path is not None:
        resolved_override = _resolve_override_path(config_path)
        override = _read_yaml_dict(resolved_override)
        config = _deep_merge(config, override)
    return config


def _resolve_override_path(
    config_path: Path | str,
    project_root: Path | None = None,
) -> Path:
    """Phân giải đường dẫn YAML ghi đè theo `project_root`, CWD rồi gốc repository."""
    candidate = Path(config_path)
    if candidate.is_absolute():
        return candidate
    if project_root is not None:
        in_project = Path(project_root) / candidate
        if in_project.exists():
            return in_project
    if candidate.exists():
        return candidate
    return _default_project_root() / candidate


def _load_layered_config(
    paths: M5Paths,
    extra_filenames: Sequence[str] = (),
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hợp nhất lần lượt `base.yaml`, từng YAML phụ trong `extra_filenames` và `override`.

    Mỗi tệp YAML phụ được đọc trực tiếp qua `_read_yaml_dict()` trước khi `_deep_merge()`,
    tránh nạp lại `base.yaml` làm ghi đè ngược các khóa nền đã được YAML phụ trước đó đổi.
    """
    default_configs_dir = M5Paths.from_root().configs_dir
    base_yaml = paths.configs_dir / "base.yaml"
    if base_yaml.is_file():
        merged = _read_yaml_dict(base_yaml)
        use_default_fallback = False
    else:
        merged = _read_yaml_dict(default_configs_dir / "base.yaml")
        use_default_fallback = True

    for extra_name in extra_filenames:
        local_extra = paths.configs_dir / extra_name
        extra_yaml = (
            local_extra
            if local_extra.is_file()
            else (default_configs_dir / extra_name if use_default_fallback else local_extra)
        )
        if extra_yaml.is_file():
            merged = _deep_merge(merged, _read_yaml_dict(extra_yaml))

    if override is not None:
        merged = _deep_merge(merged, override)
    return merged


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Cố định seed xác định cho Python, NumPy và PyTorch (nếu đã cài đặt).

    Tham số:
        seed: Số nguyên không âm dùng làm hạt giống ngẫu nhiên.

    Trả về:
        Giá trị `seed` đã áp dụng.
    """
    # Đặt biến môi trường xác định cho bảng băm Python và kernel ma trận cuBLAS.
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch là tùy chọn vì nhánh baseline/chính dùng GBDT dạng bảng.
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def get_reproducibility_metadata(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Thu thập phiên bản Python, nền tảng, phần cứng và gói lõi để truy vết lần chạy.

    Tham số:
        seed: Giá trị seed đã dùng cho lần chạy cần ghi nhận.

    Trả về:
        Từ điển metadata gồm `seed`, `python_version`, `platform`, `machine`, `packages`.
    """
    tracked_packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "lightgbm",
        "catboost",
        "xgboost",
        "optuna",
        "pandera",
    )
    pkg_versions: dict[str, str] = {}
    for pkg in tracked_packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not-installed"
    return {
        "seed": int(seed),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": pkg_versions,
    }

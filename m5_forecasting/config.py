"""Configuration loading, path resolution, and reproducibility utilities."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

M5_FORECAST_HORIZON: int = 28
M5_NUM_HIERARCHY_LEVELS: int = 12
M5_OPTIMIZING_METRIC: str = "WRMSSE"
DEFAULT_SEED: int = 42


def _default_project_root() -> Path:
    """Return repository root inferred relative to this module."""
    return Path(__file__).resolve().parent.parent


def resolve_raw_data_dir(project_root: Path | None = None) -> Path:
    """Resolve the raw data directory, preferring ``data_raw/`` over ``data/raw/``.

    Parameters
    ----------
    project_root:
        Optional repository root directory. Defaults to the parent of ``m5_forecasting/``.

    Returns
    -------
    Path
        Path to ``<root>/data_raw`` if it exists and contains at least one ``.csv`` or
        ``.gitkeep`` file; otherwise ``<root>/data/raw``.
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
    """Immutable container of canonical CCDS v2 project paths."""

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
        """Construct ``M5Paths`` anchored at ``project_root`` (or repository root)."""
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
    """Recursively merge ``override`` into a copy of ``base``."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    """Load a YAML file and ensure its top-level structure is a dictionary."""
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
    """Load ``configs/base.yaml`` and deep-merge an optional experiment config file.

    Parameters
    ----------
    config_path:
        Optional override YAML path (absolute, relative to CWD, or relative to repo root).
    base_path:
        Optional base YAML path. Defaults to ``configs/base.yaml`` inside the repository.

    Returns
    -------
    dict[str, Any]
        Merged configuration dictionary.
    """
    paths = M5Paths.from_root()
    resolved_base = Path(base_path) if base_path is not None else paths.configs_dir / "base.yaml"
    if not resolved_base.is_absolute() and not resolved_base.exists():
        resolved_base = paths.root / resolved_base

    config = _read_yaml_dict(resolved_base)
    if config_path is not None:
        resolved_override = Path(config_path)
        if not resolved_override.is_absolute() and not resolved_override.exists():
            resolved_override = paths.root / resolved_override
        override = _read_yaml_dict(resolved_override)
        config = _deep_merge(config, override)
    return config


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs deterministically.

    Parameters
    ----------
    seed:
        Non-negative integer random seed.

    Returns
    -------
    int
        The seed value applied.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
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
    """Capture Python, platform, hardware, and core package versions for run provenance."""
    tracked_packages = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "pandera")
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

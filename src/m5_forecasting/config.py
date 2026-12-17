"""Configuration loading, Colab/local path resolution, and memory monitoring."""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_NAMES: tuple[str, ...] = ("project", "features", "lgbm_params", "eval_inventory")


@dataclass(frozen=True)
class WorkPaths:
    """Resolved workspace paths for local or Google Colab execution."""

    repo_root: Path
    drive_root: Path
    work_cache_dir: Path
    data_raw_dir: Path
    data_processed_dir: Path
    base_by_store_dir: Path
    outputs_dir: Path
    is_colab: bool


def get_repo_root(start: Path | None = None) -> Path:
    """Walk parent directories for pyproject.toml + configs/, falling back to cwd."""
    origin = Path(start).resolve() if start is not None else Path(__file__).resolve()
    candidates = [origin, *origin.parents] if origin.is_dir() else list(origin.parents)
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate

    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return cwd


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    yaml_path = Path(path)
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(data).__name__}")
    return data


def load_configs(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load project, features, lgbm_params, and eval_inventory YAML configs."""
    root = get_repo_root() if repo_root is None else Path(repo_root).resolve()
    configs_dir = root / "configs"
    return {name: load_yaml(configs_dir / f"{name}.yaml") for name in CONFIG_NAMES}


def is_colab_env() -> bool:
    """Return True when running inside Google Colab."""
    return (
        "google.colab" in sys.modules
        or bool(os.environ.get("COLAB_RELEASE_TAG"))
        or Path("/content").exists()
    )


def resolve_work_paths(
    project_cfg: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    use_work_cache: bool | None = None,
    work_dir: Path | None = None,
) -> WorkPaths:
    """Resolve data/cache/output paths safely for Colab or local Windows/Linux."""
    root = get_repo_root() if repo_root is None else Path(repo_root).resolve()
    cfg = project_cfg if project_cfg is not None else load_yaml(root / "configs" / "project.yaml")
    paths_cfg = cfg.get("paths", {})

    colab_detected = is_colab_env()
    use_cache = colab_detected if use_work_cache is None else bool(use_work_cache)

    if use_cache:
        drive_root = Path(
            paths_cfg.get("drive_root", "/content/drive/MyDrive/m5-forecasting-accuracy")
        )
        work_cache_dir = (
            Path(work_dir).resolve()
            if work_dir is not None
            else Path(paths_cfg.get("work_cache_dir", "/content/work_cache"))
        )
        data_raw_dir = work_cache_dir / "data_raw"
        data_processed_dir = work_cache_dir / "data_processed"
        base_by_store_dir = data_processed_dir / "base_by_store"
        outputs_dir = work_cache_dir / "outputs"
        return WorkPaths(
            repo_root=root,
            drive_root=drive_root,
            work_cache_dir=work_cache_dir,
            data_raw_dir=data_raw_dir,
            data_processed_dir=data_processed_dir,
            base_by_store_dir=base_by_store_dir,
            outputs_dir=outputs_dir,
            is_colab=colab_detected,
        )

    base_dir = Path(work_dir).resolve() if work_dir is not None else root
    data_raw_dir = base_dir / str(paths_cfg.get("data_raw_dir", "data_raw"))
    data_processed_dir = base_dir / str(paths_cfg.get("data_processed_dir", "data_processed"))
    base_by_store_rel = str(paths_cfg.get("base_by_store_dir", "data_processed/base_by_store"))
    base_by_store_dir = base_dir / base_by_store_rel
    outputs_dir = base_dir / str(paths_cfg.get("outputs_dir", "outputs"))

    return WorkPaths(
        repo_root=root,
        drive_root=base_dir,
        work_cache_dir=base_dir,
        data_raw_dir=data_raw_dir,
        data_processed_dir=data_processed_dir,
        base_by_store_dir=base_by_store_dir,
        outputs_dir=outputs_dir,
        is_colab=False,
    )


def sync_drive_to_cache(
    src_dir: Path,
    cache_dir: Path,
    filenames: Sequence[str] | None = None,
    overwrite: bool = False,
    strict: bool = False,
) -> list[Path]:
    """Copy files from Drive/source directory into local cache directory."""
    src_path = Path(src_dir)
    dst_path = Path(cache_dir)

    if not src_path.exists():
        if strict:
            raise FileNotFoundError(f"Source directory not found: {src_path}")
        return []

    dst_path.mkdir(parents=True, exist_ok=True)
    if filenames is None:
        targets = [p.name for p in sorted(src_path.iterdir()) if p.is_file()]
    else:
        targets = list(filenames)

    copied: list[Path] = []
    for name in targets:
        src_file = src_path / name
        if not src_file.is_file():
            if strict:
                raise FileNotFoundError(f"Source file not found: {src_file}")
            continue

        dst_file = dst_path / name
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if not overwrite and dst_file.is_file():
            src_stat = src_file.stat()
            dst_stat = dst_file.stat()
            if (
                src_stat.st_size == dst_stat.st_size
                and abs(src_stat.st_mtime - dst_stat.st_mtime) < 1e-3
            ):
                continue

        shutil.copy2(src_file, dst_file)
        copied.append(dst_file)
    return copied


def sync_cache_to_drive(
    cache_dir: Path,
    drive_dir: Path,
    filenames: Sequence[str] | None = None,
    overwrite: bool = True,
) -> list[Path]:
    """Checkpoint files from local cache directory back to Drive/destination."""
    return sync_drive_to_cache(
        src_dir=cache_dir,
        cache_dir=drive_dir,
        filenames=filenames,
        overwrite=overwrite,
        strict=False,
    )


def _read_linux_vm_hwm_kb() -> float | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1])
    except OSError:
        return None
    return None


def _read_proc_rss_bytes() -> float:
    statm_path = Path("/proc/self/statm")
    if statm_path.is_file():
        try:
            parts = statm_path.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
                return float(int(parts[1]) * int(page_size))
        except (OSError, ValueError):
            return 0.0
    return 0.0


def get_memory_stats() -> dict[str, float | None]:
    """Return current RSS and Linux VmHWM peak memory metrics without top-level psutil."""
    rss_bytes = 0.0
    try:
        import psutil  # lazy import for minimal CI compatibility

        rss_bytes = float(psutil.Process().memory_info().rss)
    except ImportError:
        rss_bytes = _read_proc_rss_bytes()

    rss_mb = rss_bytes / (1024.0 * 1024.0)
    rss_gb = rss_bytes / (1024.0 * 1024.0 * 1024.0)

    vm_hwm_kb = _read_linux_vm_hwm_kb()
    vm_hwm_mb = vm_hwm_kb / 1024.0 if vm_hwm_kb is not None else None
    vm_hwm_gb = vm_hwm_kb / (1024.0 * 1024.0) if vm_hwm_kb is not None else None

    peak_rss_gb = max(rss_gb, vm_hwm_gb if vm_hwm_gb is not None else 0.0)
    return {
        "rss_mb": rss_mb,
        "rss_gb": rss_gb,
        "vm_hwm_mb": vm_hwm_mb,
        "vm_hwm_gb": vm_hwm_gb,
        "peak_rss_gb": peak_rss_gb,
    }


class MemoryMonitor:
    """Lightweight memory tracker recording labeled RSS / VmHWM snapshots."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._peak_rss_gb: float = 0.0
        self._start_time: float | None = None

    def start(self) -> MemoryMonitor:
        """Start (or reset) memory tracking and record an initial snapshot."""
        self._records = []
        self._peak_rss_gb = 0.0
        self._start_time = time.perf_counter()
        self.snapshot("start")
        return self

    def snapshot(self, label: str) -> dict[str, Any]:
        """Record and return a labeled memory snapshot."""
        stats = get_memory_stats()
        elapsed = time.perf_counter() - self._start_time if self._start_time is not None else 0.0
        peak_val = float(stats["peak_rss_gb"] or 0.0)
        if peak_val > self._peak_rss_gb:
            self._peak_rss_gb = peak_val
        record: dict[str, Any] = {
            "label": label,
            "elapsed_sec": elapsed,
            **stats,
        }
        self._records.append(record)
        return record

    @property
    def peak_rss_gb(self) -> float:
        """Return peak RSS observed in gigabytes."""
        return self._peak_rss_gb

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return a copy of recorded memory snapshots."""
        return list(self._records)

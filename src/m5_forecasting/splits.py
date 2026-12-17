"""Chia tập CV mở rộng theo thời gian và kiểm định ranh giới cho bài toán dự báo M5."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

HORIZON_DAYS = 28

_CANONICAL_PROJECT_CFG: dict[str, Any] = {
    "history_cutoff_d": 1,
    "splits": {
        "fold_1": {
            "label": "Recent-1",
            "train_end_d": 1857,
            "weight_start_d": 1830,
            "weight_end_d": 1857,
            "val_start_d": 1858,
            "val_end_d": 1885,
        },
        "fold_2": {
            "label": "Recent-2",
            "train_end_d": 1885,
            "weight_start_d": 1858,
            "weight_end_d": 1885,
            "val_start_d": 1886,
            "val_end_d": 1913,
        },
        "fold_3_yoy": {
            "label": "Year-Ago-52w",
            "train_end_d": 1549,
            "weight_start_d": 1522,
            "weight_end_d": 1549,
            "val_start_d": 1550,
            "val_end_d": 1577,
        },
        "locked_test": {
            "label": "Locked-Test-Public-Val",
            "train_end_d": 1913,
            "weight_start_d": 1886,
            "weight_end_d": 1913,
            "test_start_d": 1914,
            "test_end_d": 1941,
        },
    },
}

_CV_FOLD_ORDER = ("fold_1", "fold_2", "fold_3_yoy")


@dataclass(frozen=True)
class SplitSpec:
    """Đặc tả bất biến cho một fold CV theo thời gian hoặc tập kiểm tra khóa (locked test)."""

    name: str
    label: str
    train_end_d: int
    weight_start_d: int
    weight_end_d: int
    eval_start_d: int
    eval_end_d: int
    train_start_d: int = 1
    is_locked_test: bool = False

    def __post_init__(self) -> None:
        if self.train_start_d < 1:
            raise ValueError(
                f"{self.name}: train_start_d phải >= 1, nhận được {self.train_start_d}"
            )
        if self.train_start_d > self.train_end_d:
            raise ValueError(
                f"{self.name}: train_start_d ({self.train_start_d}) > "
                f"train_end_d ({self.train_end_d})"
            )
        if self.weight_end_d != self.train_end_d:
            raise ValueError(
                f"{self.name}: weight_end_d ({self.weight_end_d}) != "
                f"train_end_d ({self.train_end_d})"
            )
        if self.weight_start_d < self.train_start_d:
            raise ValueError(
                f"{self.name}: weight_start_d ({self.weight_start_d}) < "
                f"train_start_d ({self.train_start_d})"
            )
        weight_len = self.weight_end_d - self.weight_start_d + 1
        if weight_len != HORIZON_DAYS:
            raise ValueError(
                f"{self.name}: độ dài cửa sổ trọng số phải bằng {HORIZON_DAYS}, nhận được {weight_len}"
            )
        if self.eval_start_d != self.train_end_d + 1:
            raise ValueError(
                f"{self.name}: eval_start_d ({self.eval_start_d}) != "
                f"train_end_d + 1 ({self.train_end_d + 1})"
            )
        eval_len = self.eval_end_d - self.eval_start_d + 1
        if eval_len != HORIZON_DAYS:
            raise ValueError(
                f"{self.name}: độ dài cửa sổ đánh giá phải bằng {HORIZON_DAYS}, nhận được {eval_len}"
            )


def _find_project_yaml() -> Path | None:
    """Tìm tệp configs/project.yaml bằng cách duyệt ngược từ module này hoặc cwd."""
    candidates: list[Path] = []
    module_path = Path(__file__).resolve()
    candidates.extend(module_path.parents)
    cwd = Path.cwd().resolve()
    candidates.append(cwd)
    candidates.extend(cwd.parents)

    for root in candidates:
        candidate = root / "configs" / "project.yaml"
        if candidate.is_file():
            return candidate
    return None


def _load_default_project_cfg() -> dict[str, Any]:
    """Nạp configs/project.yaml gọn gàng mà không cần các thư viện phụ thuộc nặng."""
    try:
        from m5_forecasting.config import load_configs

        configs = load_configs()
        if "project" in configs and isinstance(configs["project"], dict):
            return configs["project"]
    except ImportError:
        pass

    project_yaml = _find_project_yaml()
    if project_yaml is not None:
        try:
            import yaml

            with project_yaml.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
            if isinstance(loaded, dict) and "splits" in loaded:
                return loaded
        except ImportError:
            pass

    return _CANONICAL_PROJECT_CFG


def _extract_eval_bounds(entry: dict[str, Any], name: str) -> tuple[int, int]:
    """Trích xuất (eval_start_d, eval_end_d) từ các khóa val_*, test_* hoặc eval_*."""
    for start_key, end_key in (
        ("eval_start_d", "eval_end_d"),
        ("val_start_d", "val_end_d"),
        ("test_start_d", "test_end_d"),
    ):
        if start_key in entry and end_key in entry:
            return int(entry[start_key]), int(entry[end_key])
    raise KeyError(
        f"Split {name!r} thiếu các khóa ranh giới đánh giá "
        "(kỳ vọng val_start_d/val_end_d, test_start_d/test_end_d hoặc eval_start_d/eval_end_d)."
    )


def load_splits(project_cfg: dict[str, Any] | None = None) -> dict[str, SplitSpec]:
    """Nạp tất cả định nghĩa SplitSpec theo tên từ cấu hình dự án hoặc giá trị mặc định."""
    cfg = _load_default_project_cfg() if project_cfg is None else project_cfg
    if "project" in cfg and "splits" not in cfg and isinstance(cfg["project"], dict):
        cfg = cfg["project"]

    raw_splits = cfg.get("splits")
    if not isinstance(raw_splits, dict) or not raw_splits:
        raise ValueError("Cấu hình dự án phải định nghĩa ánh xạ 'splits' khác rỗng.")

    default_train_start = int(cfg.get("history_cutoff_d", 1))
    specs: dict[str, SplitSpec] = {}
    for name, entry in raw_splits.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Cấu hình của split {name!r} phải là một ánh xạ (dict).")
        eval_start_d, eval_end_d = _extract_eval_bounds(entry, name)
        specs[name] = SplitSpec(
            name=str(name),
            label=str(entry.get("label", name)),
            train_start_d=int(entry.get("train_start_d", default_train_start)),
            train_end_d=int(entry["train_end_d"]),
            weight_start_d=int(entry["weight_start_d"]),
            weight_end_d=int(entry["weight_end_d"]),
            eval_start_d=eval_start_d,
            eval_end_d=eval_end_d,
            is_locked_test=bool(entry.get("is_locked_test", name == "locked_test")),
        )
    return specs


def get_split(name: str, project_cfg: dict[str, Any] | None = None) -> SplitSpec:
    """Trả về một SplitSpec duy nhất theo tên."""
    splits = load_splits(project_cfg=project_cfg)
    if name not in splits:
        available = ", ".join(splits.keys())
        raise KeyError(f"Không tồn tại split {name!r}; các split khả dụng: {available}")
    return splits[name]


def get_cv_splits(project_cfg: dict[str, Any] | None = None) -> list[SplitSpec]:
    """Trả về 3 tập CV mở rộng theo thời gian [fold_1, fold_2, fold_3_yoy]."""
    splits = load_splits(project_cfg=project_cfg)
    missing = [name for name in _CV_FOLD_ORDER if name not in splits]
    if missing:
        raise KeyError(f"Thiếu các split CV trong cấu hình: {missing}")
    return [splits[name] for name in _CV_FOLD_ORDER]


def make_custom_split(
    name: str,
    train_end_d: int,
    horizon: int = HORIZON_DAYS,
    train_start_d: int = 1,
    is_locked_test: bool = False,
    label: str = "Custom",
) -> SplitSpec:
    """Khởi tạo một SplitSpec tùy chỉnh cho bộ dữ liệu tổng hợp hoặc kiểm thử smoke cỡ nhỏ."""
    if horizon < 1:
        raise ValueError(f"horizon phải >= 1, nhận được {horizon}")
    return SplitSpec(
        name=name,
        label=label,
        train_start_d=int(train_start_d),
        train_end_d=int(train_end_d),
        weight_start_d=int(train_end_d - horizon + 1),
        weight_end_d=int(train_end_d),
        eval_start_d=int(train_end_d + 1),
        eval_end_d=int(train_end_d + horizon),
        is_locked_test=is_locked_test,
    )


def _min_max_int(values: Sequence[int] | np.ndarray, label: str) -> tuple[int, int]:
    """Trả về (min, max) dạng số nguyên cho dãy hoặc mảng mà không giả định sẵn numpy."""
    if hasattr(values, "size") and hasattr(values, "min") and hasattr(values, "max"):
        if int(values.size) == 0:
            raise ValueError(f"{label} không được rỗng.")
        return int(values.min()), int(values.max())

    seq = list(values)
    if not seq:
        raise ValueError(f"{label} không được rỗng.")
    return int(min(seq)), int(max(seq))


def assert_temporal_boundaries(
    split: SplitSpec,
    train_d: Sequence[int] | np.ndarray,
    eval_d: Sequence[int] | np.ndarray,
) -> None:
    """Khẳng định không có chồng lấp thời gian hoặc dòng vượt ngoài cửa sổ giữa tập huấn luyện và đánh giá."""
    min_train, max_train = _min_max_int(train_d, "train_d")
    min_eval, max_eval = _min_max_int(eval_d, "eval_d")

    if min_train < split.train_start_d:
        raise ValueError(
            f"{split.name}: train_d chứa d={min_train} < train_start_d={split.train_start_d}"
        )
    if max_train > split.train_end_d:
        raise ValueError(
            f"{split.name}: phát hiện rò rỉ thời gian (temporal leakage) — max(train_d)={max_train} > "
            f"train_end_d={split.train_end_d}"
        )
    if min_eval < split.eval_start_d:
        raise ValueError(
            f"{split.name}: phát hiện chồng lấp thời gian (temporal overlap) — min(eval_d)={min_eval} < "
            f"eval_start_d={split.eval_start_d}"
        )
    if max_eval > split.eval_end_d:
        raise ValueError(
            f"{split.name}: vượt quá cửa sổ đánh giá — max(eval_d)={max_eval} > "
            f"eval_end_d={split.eval_end_d}"
        )

"""Điểm vào dòng lệnh (CLI) đơn nhất cho DAG không chu trình của pipeline M5.

Thực thi các bước `data -> train -> evaluate` theo đúng thứ tự tô-pô (GĐ 0–7).
Hạ tầng điều phối chung do TV1, TV2 và TV3 phối hợp theo từng chặng phụ trách.
Cố định `seed` trước khi chạy; các nút `data` và `train` đã mở khóa cho Giai đoạn 3
(`T04`), trong khi nút `evaluate` vẫn bị khóa bởi `NotImplementedError` trước khi
phê duyệt Gate 0–4 (Giai đoạn 5).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from m5_forecasting.config import (
    DEFAULT_SEED,
    M5Paths,
    _load_layered_config,
    _read_yaml_dict,
    _resolve_override_path,
    seed_everything,
)
from m5_forecasting.dataset import prepare_dataset
from m5_forecasting.evaluate import run_evaluation
from m5_forecasting.train import run_training

# Thứ tự tô-pô bắt buộc: chuẩn bị dữ liệu trước khi huấn luyện và đánh giá.
DAG_STAGES: tuple[str, ...] = ("data", "train", "evaluate")
StageChoice = Literal["all", "data", "train", "evaluate"]


def run_pipeline(
    stage: StageChoice = "all",
    config_path: Path | str | None = None,
    project_root: Path | None = None,
) -> list[str]:
    """Chạy một hoặc toàn bộ giai đoạn của DAG M5 theo đúng thứ tự tô-pô.

    Các nút `data` và `train` đã mở khóa phục vụ Giai đoạn 3 (`T04`); riêng nút `evaluate`
    vẫn bị khóa bởi `NotImplementedError` cho tới khi hoàn tất duyệt Gate 0–4 (Giai đoạn 5).

    Tham số:
        stage: Tên giai đoạn cần chạy (`"all"`, `"data"`, `"train"`, `"evaluate"`).
        config_path: Đường dẫn file YAML ghi đè tùy chọn trên nền `configs/base.yaml`.
        project_root: Thư mục gốc dự án; mặc định tự suy ra từ vị trí module.

    Trả về:
        Danh sách tên các giai đoạn đã thực thi theo đúng thứ tự.

    Ngoại lệ:
        ValueError: Nếu `stage` không thuộc tập giai đoạn hợp lệ của DAG.
        NotImplementedError: Nếu giai đoạn `evaluate` được gọi trước khi qua Gate 0–4 (GĐ 5).
    """
    valid_stages = ("all", *DAG_STAGES)
    if stage not in valid_stages:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {valid_stages}")

    paths = M5Paths.from_root(project_root)
    override_cfg: dict[str, Any] = {}
    if config_path is not None:
        # Chỉ đọc phần ghi đè tường minh từ `--config` để tránh nạp lại `base.yaml`
        # làm mất các khóa đã được `cv_temporal.yaml` hoặc `baseline.yaml` ghi đè.
        resolved_override = _resolve_override_path(config_path, project_root=paths.root)
        override_cfg = _read_yaml_dict(resolved_override)

    extra_files: tuple[str, ...] = (
        ("cv_temporal.yaml",) if stage == "data" else ("cv_temporal.yaml", "baseline.yaml")
    )
    effective_cfg = _load_layered_config(
        paths,
        extra_filenames=extra_files,
        override=override_cfg,
    )
    # Cố định seed trước khi chạy bất kỳ giai đoạn nào để bảo đảm tính tái lập.
    seed = int((effective_cfg.get("project") or {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    selected: tuple[str, ...] = DAG_STAGES if stage == "all" else (stage,)
    executed: list[str] = []
    for step in selected:
        if step == "data":
            prepare_dataset(paths=paths, config=override_cfg)
        elif step == "train":
            run_training(config=override_cfg, paths=paths)
        elif step == "evaluate":
            run_evaluation(config=effective_cfg, paths=paths)
        executed.append(step)
    return executed


def main(argv: Sequence[str] | None = None) -> int:
    """Phân tích tham số dòng lệnh và kích hoạt giai đoạn DAG được yêu cầu.

    Tham số:
        argv: Danh sách đối số CLI tùy chọn (mặc định đọc từ `sys.argv`).

    Trả về:
        Mã thoát `0` khi pipeline hoàn tất thành công.
    """
    parser = argparse.ArgumentParser(
        prog="python -m m5_forecasting",
        description="Run the deterministic M5 Forecasting DAG (data -> train -> evaluate).",
    )
    parser.add_argument(
        "--stage",
        choices=("all", *DAG_STAGES),
        default="all",
        help="DAG stage to execute (default: all).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML override config path merged on top of configs/base.yaml.",
    )
    args = parser.parse_args(argv)
    run_pipeline(stage=args.stage, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

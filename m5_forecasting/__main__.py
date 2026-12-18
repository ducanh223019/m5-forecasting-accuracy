"""Single-command acyclic DAG entrypoint for the M5 Forecasting pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from m5_forecasting.config import DEFAULT_SEED, M5Paths, load_config, seed_everything
from m5_forecasting.dataset import prepare_dataset
from m5_forecasting.evaluate import run_evaluation
from m5_forecasting.train import run_training

DAG_STAGES: tuple[str, ...] = ("data", "train", "evaluate")
StageChoice = Literal["all", "data", "train", "evaluate"]


def run_pipeline(
    stage: StageChoice = "all",
    config_path: Path | str | None = None,
    project_root: Path | None = None,
) -> list[str]:
    """Execute one or all stages of the M5 DAG in strict topological order.

    Note that prior to Gate 0–2 approval, the underlying stage entrypoints raise
    ``NotImplementedError`` so no unapproved ML execution occurs on ``data_raw/``.
    """
    valid_stages = ("all", *DAG_STAGES)
    if stage not in valid_stages:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {valid_stages}")

    cfg = load_config(config_path)
    paths = M5Paths.from_root(project_root)
    seed = int(cfg.get("project", {}).get("seed", DEFAULT_SEED))
    seed_everything(seed)

    selected: tuple[str, ...] = DAG_STAGES if stage == "all" else (stage,)
    executed: list[str] = []
    for step in selected:
        if step == "data":
            prepare_dataset(paths=paths, config=cfg)
        elif step == "train":
            run_training(config=cfg, paths=paths)
        elif step == "evaluate":
            run_evaluation(config=cfg, paths=paths)
        executed.append(step)
    return executed


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the requested DAG stage(s)."""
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

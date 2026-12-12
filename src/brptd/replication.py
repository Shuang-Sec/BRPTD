"""不更改主分析的变换或估计器，按预定编号复跑传感器矩阵。"""

from __future__ import annotations

import argparse
from pathlib import Path

from brptd.evaluation.batch import execute
from brptd.evaluation.replay import frozen
from brptd.experiments.inputs import scenarios_from_data
from brptd.experiments.runner import ExperimentConfig


def design(dataset: str, repeat: int) -> ExperimentConfig:
    if dataset not in ("ibrl", "bmaq") or repeat not in range(1, 5):
        raise ValueError("需要传感器面板和 1–4 的复验序号")
    start = 202800 + 20 * (repeat - 1)
    return ExperimentConfig(
        block_length=100,
        minimum_coverage=0.7 if dataset == "ibrl" else 0.8,
        proof_mode="contract",
        ppch_config=frozen(dataset),
        trial_ids=tuple(range(start, start + 20)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--panel", choices=("ibrl", "bmaq"), required=True)
    args = parser.parse_args()
    for repeat in range(1, 5):
        cfg = design(args.panel, repeat)
        items = scenarios_from_data(dataset=args.panel, data_path=args.raw / args.panel, config=cfg, rounds=100)
        execute(items, "main", args.out / str(repeat) / ("main-" + args.panel), args.jobs)
        del items


if __name__ == "__main__":
    main()

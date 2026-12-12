"""离线批量重放入口。"""

import argparse
from pathlib import Path

from brptd.experiments.inputs import scenarios_from_data
from brptd.experiments.runner import ExperimentConfig

from .batch import execute
from .replay import frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ibrl", "bmaq", "stock"])
    parser.add_argument("suite", choices=["main", "cibp"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    d = args.dataset
    if d == "stock" and args.suite != "cibp":
        parser.error("股票只有短序列，需使用 cibp")
    length = 100 if args.suite == "main" else (16 if d == "stock" else 15)
    cfg = ExperimentConfig(
        block_length=length,
        minimum_coverage=0.7 if d == "ibrl" and length == 100 else 0.8,
        proof_mode="contract",
        ppch_config=frozen(d),
    )
    items = scenarios_from_data(dataset=d, data_path=args.raw / d, config=cfg, rounds=length)
    execute(items, args.suite, args.output, args.jobs)


if __name__ == "__main__":
    main()

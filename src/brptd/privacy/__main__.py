"""用 python -m brptd.privacy 运行。"""

import argparse
from pathlib import Path

from brptd.data import BMAQ_SPEC, IBRL_SPEC

from .run import simulate
from .summary import summarize_file


def main() -> None:
    parser = argparse.ArgumentParser(description="评估残差桶的可推断性与真值效用")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--summarize-only", action="store_true", help="读取已有 trials.csv 重新计算曲线和开发集选择")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 6))
    args = parser.parse_args()
    if not args.summarize_only and args.data is None:
        parser.error("完整重放需要 --data")
    for spec in (IBRL_SPEC, BMAQ_SPEC):
        target = args.output / spec.dataset_id
        if not args.summarize_only:
            simulate(args.data, target, spec, args.jobs)
        summarize_file(target)


if __name__ == "__main__":
    main()

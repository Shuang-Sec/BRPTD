"""从已经取得的公开数据离线运行，不联网下载。"""

from __future__ import annotations

import argparse
from pathlib import Path

from brptd.data import BMAQ_SPEC, IBRL_SPEC

from .categorical import run_binary
from .continuous import run


def main() -> None:
    parser = argparse.ArgumentParser(description="离线文献对照，至少选择一种本地输入")
    parser.add_argument("--subpac", type=Path, help="SubPac 仓库的根目录")
    parser.add_argument("--data", type=Path, help="含 ibrl 和 bmaq 的原始数据目录")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.data and not args.subpac:
        parser.error("至少传入 --subpac 或 --data")
    if args.data:
        for spec in (IBRL_SPEC, BMAQ_SPEC):
            run(args.data, args.output / spec.dataset_id, spec, args.jobs)
    if args.subpac:
        run_binary(args.subpac, args.output / "subpac", args.jobs)


if __name__ == "__main__":
    main()

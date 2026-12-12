"""按块并行，逐场景原子落盘。恢复前对完整实验条件做一致性检查。"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import platform
from pathlib import Path

import numpy as np

from brptd.experiments.inputs import InputScenario

from .matrix import Case, K, cases, check_blocks, packed, write_case

_ITEMS: tuple[InputScenario, ...] = ()


def _one(task: tuple[int, Case, Path]) -> tuple[str, str]:
    idx, case, out = task
    path = write_case(_ITEMS[idx], case, out)
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint() -> str:
    """计算直接参与数值重放的源文件摘要，不含独立的耗时和隐私度量。"""
    root = Path(__file__).parents[1]
    h = hashlib.sha256()
    for name in ("evaluation", "numeric", "simulation", "robustness", "experiments", "baselines", "data"):
        for p in sorted((root / name).glob("**/*.py")):
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def execute(items: tuple[InputScenario, ...], suite: str, out: Path, jobs: int) -> None:
    global _ITEMS
    if jobs < 1 or not items:
        raise ValueError("需要有效的输入与并行数")
    check_blocks(items)
    out.mkdir(parents=True, exist_ok=True)
    spec = packed(
        {
            "suite": suite,
            "dataset": items[0].base.dataset,
            "K": K,
            "source": fingerprint(),
            "proof_mode": "contract",
            "init": "training_origin_or_stock_calibration",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "inputs": [dict(i.metadata) for i in items],
        }
    )
    path = out / "manifest.json"
    if path.exists() and path.read_bytes() != spec:
        raise ValueError("清单不同，不能混用输出目录")
    if not path.exists():
        if any(out.iterdir()):
            raise ValueError("无清单的非空目录")
        path.write_bytes(spec)
    tasks = [(i, c, out) for c in cases(suite) for i in range(len(items))]
    if len({i.trial_id for i in items}) != len(items):
        raise ValueError("试验索引不唯一")
    done: dict[str, str] = {}
    _ITEMS = items
    try:
        if jobs == 1:
            done = dict(map(_one, tasks))
        else:
            # fork 共享只读训练面板，避免在每个任务中复制大型公开上下文。
            with mp.get_context("fork").Pool(jobs) as pool:
                for j, (name, sha) in enumerate(pool.imap_unordered(_one, tasks), 1):
                    done[name] = sha
                    if j % 10 == 0 or j == len(tasks):
                        print(f"{j}/{len(tasks)} {name}", flush=True)
    finally:
        _ITEMS = ()
    if len(done) != len(tasks):
        raise ArithmeticError("场景数量错误")
    index = out / "sha256.json"
    content = packed(done)
    if index.exists() and index.read_bytes() != content:
        raise ValueError("已完成结果的校验值改变")
    index.write_bytes(content)
    print(f"COMPLETE {len(done)}", flush=True)

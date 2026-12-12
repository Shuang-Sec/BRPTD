"""每块与每个规模使用共同输入，按场景并行。"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path

from brptd.evaluation.batch import fingerprint
from brptd.evaluation.matrix import check_blocks, packed
from brptd.evaluation.replay import frozen
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.experiments.runner import ExperimentConfig

from .design import Spec, expand, plan, trial

_ITEMS: tuple[InputScenario, ...] = ()


def run(args: tuple[int, Spec, Path]) -> tuple[str, str]:
    i, spec, folder = args
    item = _ITEMS[i]
    dest = folder / str(item.trial_id)
    dest.mkdir(exist_ok=True)
    path = trial(expand(item.base, spec.n), spec, dest)
    return path.relative_to(folder).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    global _ITEMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ibrl", "bmaq"])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    cfg = ExperimentConfig(
        block_length=100,
        minimum_coverage=0.7 if a.dataset == "ibrl" else 0.8,
        proof_mode="contract",
        ppch_config=frozen(a.dataset),
    )
    _ITEMS = scenarios_from_data(dataset=a.dataset, data_path=a.raw / a.dataset, config=cfg, rounds=100)
    check_blocks(_ITEMS)
    a.output.mkdir(parents=True, exist_ok=True)
    tasks = [(i, s, a.output) for s in plan() for i in range(len(_ITEMS))]
    spec = packed(
        {
            "inputs": [dict(i.metadata) for i in _ITEMS],
            "plan": [asdict(s) for s in plan()],
            "source": fingerprint(),
            "design": hashlib.sha256(Path(__file__).with_name("design.py").read_bytes()).hexdigest(),
            "proof_mode": "contract",
            "K": 8192,
        }
    )
    manifest = a.output / "manifest.json"
    if manifest.exists() and manifest.read_bytes() != spec:
        raise ValueError("输出目录的清单不同")
    if not manifest.exists() and any(a.output.iterdir()):
        raise ValueError("非空目录缺少清单")
    manifest.write_bytes(spec)
    done = {}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for j, (name, sha) in enumerate(pool.imap_unordered(run, tasks), 1):
            done[name] = sha
            if j % 20 == 0:
                print(f"{j}/{len(tasks)} {name}", flush=True)
    index = a.output / "sha256.json"
    if len(done) != len(tasks) or (index.exists() and index.read_bytes() != packed(done)):
        raise ValueError("文件数或校验值异常")
    index.write_bytes(packed(done))
    print(f"COMPLETE {len(done)}", flush=True)


if __name__ == "__main__":
    main()

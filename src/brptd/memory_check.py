"""在已有输入上配对复验历史贡献的改动。只读时间和输入指纹，不用开发选择。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np

from brptd.analysis import Doc, write
from brptd.evaluation.matrix import Case, K, cases, check_blocks, initial, packed, reports_for
from brptd.evaluation.replay import frozen
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHStages
from brptd.stream import online
from brptd.transfer import config, digest, excluded_times, redraw

_ITEMS: tuple[InputScenario, ...] = ()


def evaluate(item: InputScenario, case: Case, out: Path) -> Doc:
    b = item.base
    x = reports_for(item, case, (case.pct * b.worker_count + 50) // 100)
    bins = ResidualBinConfig.from_standardized_domains(b.standardized_domains, K)
    data: Doc = {}
    row: Doc = dict(
        dataset=b.dataset,
        trial=item.trial_id,
        fold=item.fold,
        block=item.block,
        attack=case.attack,
        pct=case.pct,
        reports_sha256=hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest(),
    )
    for method, mix in (("full", 0.0), ("quality", 0.5)):
        cfg = replace(frozen(b.dataset), history_hampel_mix=mix)
        y, v = online(x, b.present, initial(item), bins, cfg, PPCHStages())
        data[method] = y
        data[method + "_valid"] = np.array(v)
        row[method] = float(np.linalg.norm(np.linalg.norm(y - b.truth, axis=1)))
        row[method + "_invalid"] = v.count(False)
    np.savez_compressed(out / f"{item.trial_id}-{case.attack}-{case.pct}.npz", truth=b.truth, **data)
    return row


def _job(args: tuple[int, Case, Path]) -> Doc:
    i, c, out = args
    return evaluate(_ITEMS[i], c, out)


def confirm(rows: list[Doc], path: Path) -> None:
    with path.open(encoding="utf-8") as f:
        ref = {(int(r["trial"]), r["attack"], int(r["pct"])): r for r in csv.DictReader(f) if r["method"] == "full_35"}
    if not rows or len(rows) != len(ref):
        raise ValueError("对照数量不符")
    for r in rows:
        old = ref.pop((r["trial"], r["attack"], r["pct"]))
        if (
            old["reports_sha256"] != r["reports_sha256"]
            or float(old["crse"]) != r["full"]
            or int(old["invalid"]) != r["full_invalid"]
        ):
            raise ValueError("对照报告、误差或有效位不一致")


def run(raw: Path, prior: Path, dest: Path, panel: str, split: str, jobs: int) -> None:
    global _ITEMS
    spec = config(panel, split)
    inputs = scenarios_from_data(
        dataset=panel, data_path=raw / panel, config=spec, excluded=excluded_times(prior, panel)
    )
    check_blocks(inputs)
    out = dest / f"{panel}-{split}"
    out.mkdir(parents=True, exist_ok=False)
    _ITEMS = tuple(redraw(i, i.trial_id + r * len(inputs)) for r in range(4) for i in inputs)
    try:
        tasks = [(i, c, out) for c in cases("main") for i in range(len(_ITEMS))]
        with mp.get_context("fork").Pool(jobs) as pool:
            rows = pool.map(_job, tasks, chunksize=2)
    finally:
        _ITEMS = ()
    confirm(rows, prior / "transfer" / out.name / "trials.csv")
    write(out / "trials.csv", rows)
    (out / "sha256.json").write_bytes(packed({p.name: digest(p) for p in out.iterdir()}))
    print(panel, split, "MATCH", len(rows), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "prior", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("panel", choices=("ibrl", "bmaq"))
    p.add_argument("split", choices=("long", "short"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    run(a.raw, a.prior, a.out, a.panel, a.split, a.jobs)


if __name__ == "__main__":
    main()

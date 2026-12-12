"""对两种原批方法做因果前缀重算；任何时刻均丢弃旧时刻的重估值。"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from brptd.analysis import Doc, write
from brptd.baselines import run_baseline
from brptd.evaluation.matrix import packed
from brptd.experiments.round_core import BoolArray, FloatArray
from brptd.stream import BATCH
from brptd.transfer import digest


def prefixes(name: str, x: FloatArray, present: BoolArray, x0: FloatArray) -> tuple[FloatArray, BoolArray]:
    if name not in BATCH or not len(x):
        raise ValueError("需要批处理基线和非空数据")
    y = np.empty((len(x), len(x0)))
    ok = np.empty(len(x), bool)
    for t in range(1, len(x) + 1):
        result = run_baseline(name, x[:t], present[:t], x0)
        y[t - 1] = result.estimates[-1]
        ok[t - 1] = result.valid_updates[-1]
    return y, ok


def compute(args: tuple[Path, Path, str, int, FloatArray, str]) -> list[Doc]:
    path, out, expected, fold, x0, ds = args
    if digest(path) != expected:
        raise ValueError("归档输入已改变")
    trial, background, mode = path.stem.split("-")
    rows = []
    with np.load(path) as z:
        values: Doc = {}
        for method in BATCH:
            y, valid = prefixes(method, z["reports"], z["present"], x0)
            anchor = list(z["methods"]).index(method)
            np.testing.assert_array_equal(y[-1], z["estimates"][anchor, -1])
            values[method] = y
            values[method + "_valid"] = valid
            d = np.linalg.norm(y - z["truth"], axis=1)
            rows.append(
                dict(
                    dataset=ds,
                    fold=fold,
                    trial=int(trial),
                    background=background,
                    mode=mode,
                    method=method,
                    crse=float(np.linalg.norm(d)),
                    q95=float(np.percentile(d, 95)),
                    invalid=int((~valid).sum()),
                    source=expected,
                )
            )
        np.savez_compressed(out / path.name, **values)
    return rows


def run(source: Path, dest: Path, ds: str, jobs: int) -> None:
    root = source / ds
    hashes = json.loads((root / "sha256.json").read_bytes())
    if digest(root / "manifest.json") != hashes["manifest.json"]:
        raise ValueError("清单已改变")
    doc = json.loads((root / "manifest.json").read_bytes())
    tasks = []
    out = dest / ds
    for name, h in sorted(hashes.items()):
        if name.endswith("-equal-switch.npz") or name.endswith("-equal-clean.npz"):
            trial = int(name.partition("-")[0])
            item = doc["inputs"][(trial - doc["inputs"][0]["trial_id"]) % len(doc["inputs"])]
            lo, hi = np.asarray(item["domains"]).T
            tasks.append((root / name, out, h, item["fold"], np.clip(np.zeros(len(lo)), lo, hi), ds))
    if len(tasks) != 2 * len(doc["inputs"]) * doc["repeats"]:
        raise ValueError("缺少配对输入")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with mp.get_context("fork").Pool(jobs) as pool:
        for n, pair in enumerate(pool.imap(compute, tasks), 1):
            rows.extend(pair)
            if n % 8 == 0:
                print(ds, n, len(tasks), flush=True)
    write(out / "trials.csv", rows)
    (out / "sha256.json").write_bytes(packed({p.name: digest(p) for p in out.iterdir()}))
    print(ds, "COMPLETE", len(rows), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("panel", choices=("ibrl", "bmaq"))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    run(a.source, a.dest, a.panel, a.jobs)


if __name__ == "__main__":
    main()

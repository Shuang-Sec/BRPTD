"""逐份重算一致声明档案，比较固定方法的跨类型风险与筛选样例的复验表现。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from brptd.analysis import FULL, Doc, data_rows, draws, load_archive, write
from brptd.evaluation.matrix import cases
from brptd.experiments.round_core import FloatArray

METHODS = (
    FULL,
    "mean",
    "median",
    "trim05",
    "trim10",
    "trim20",
    "opttf",
    "tdadp",
    "eptd",
    "blind",
    "rctd",
    "tgtd",
    "iptd",
)
PANELS = ("ibrl", "bmaq")
FAMILIES = ("bias", "drift", "spike", "flip", "fang")
PCTS = (10, 20, 30, 40, 50)
GRID = [(case.attack, case.pct) for case in cases("main")]
INDEX = np.array([[GRID.index((name, p)) for name in FAMILIES] for p in PCTS])
CHANGING = {"trial_id", "seeds", "attack_report_seeds"}


def manifest_check(original: Doc, current: Doc, panel: str, repeat: int) -> None:
    """重复实验只允许试验编号和随机流改变。"""
    if any(current.get(k) != v for k, v in original.items() if k != "inputs"):
        raise ValueError("算法、数据集或运行环境变更")
    if current["dataset"] != panel or len(current["inputs"]) != 20:
        raise ValueError("面板或块数错误")
    for i, (old, new) in enumerate(zip(original["inputs"], current["inputs"], strict=True)):
        expected = 202600 + i if not repeat else 202800 + (repeat - 1) * 20 + i
        if new["trial_id"] != expected or (new["fold"], new["block"]) != divmod(i, 5):
            raise ValueError("试验编号与时间分组不符")
        if set(old) != set(new) or any(old[k] != new[k] for k in set(old) - CHANGING):
            raise ValueError("训练、出勤或评价时段发生变化")
        if repeat and any(old["seeds"][k] == new["seeds"][k] for k in old["seeds"]):
            raise ValueError("复验意外沿用原随机流")


def collect(original: Path, repeats: Path, dest: Path) -> FloatArray:
    """返回面板、重复、时间折、工况、方法五个轴，各折内五块等权。"""
    cube = np.full((2, 5, 4, 5, len(GRID), len(METHODS)), np.nan)
    columns = ("trial", "fold", "block", "dataset", "attack", "pct", "method", "crse", "invalid", "reports_sha256")
    for d, name in enumerate(PANELS):
        ref = json.loads((original / ("main-" + name) / "manifest.json").read_bytes())
        seeds: set[int] = set()
        for rep in range(5):
            folder = (repeats / str(rep) if rep else original) / ("main-" + name)
            manifest = json.loads((folder / "manifest.json").read_bytes())
            manifest_check(ref, manifest, name, rep)
            for block in manifest["inputs"]:
                for seed in block["seeds"].values():
                    if seed in seeds:
                        raise ValueError("随机流重复")
                    seeds.add(seed)
            batch: list[Doc] = []
            for doc in load_archive(folder):
                f, b = doc["fold"], doc["block"]
                trial = manifest["inputs"][f * 5 + b]
                if doc["trial"] != trial["trial_id"] or doc["dataset"] != name or doc["K"] != 8192 or doc["t"] != 100:
                    raise ValueError("归档与预定实验不符")
                j = GRID.index((doc["case"]["attack"], doc["case"]["pct"]))
                if np.isfinite(cube[d, rep, f, b, j]).any():
                    raise ValueError("同一时间块同一工况重复出现")
                rows, _ = data_rows(doc, "main")
                for row in rows:
                    batch.append({k: row[k] for k in columns})
                    if row["method"] in METHODS:
                        cube[d, rep, f, b, j, METHODS.index(row["method"])] = row["crse"]
            if not np.isfinite(cube[d, rep]).all():
                raise ValueError("不完整的配对矩阵")
            write(dest / f"{name}-{rep}.csv", batch)
            print(name, rep, len(batch), flush=True)
    folds: FloatArray = cube.mean(axis=3)
    return folds


def contrast(samples: FloatArray) -> Doc:
    """第 0 行为原均值，其余各行各自重选最优外部对照。"""
    full = samples[:, 0]
    best = samples[:, 1:].min(axis=1)
    if not np.isfinite(samples).all() or np.any(best <= 0) or np.any(full < 0):
        raise ValueError("非有限或无相对比较意义的误差")
    delta = best - full
    ratio = 100 * (1 - full / best)
    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
    rl, rh = np.percentile(ratio[1:], [2.5, 97.5])
    return dict(
        ppch=full[0],
        baseline=METHODS[1 + np.argmin(samples[0, 1:])],
        external=best[0],
        delta=delta[0],
        lo=lo,
        hi=hi,
        gain=ratio[0],
        gain_lo=rl,
        gain_hi=rh,
    )


def compare(cube: FloatArray, dest: Path) -> None:
    """聚合顺序：重复与时间块、类型内均值、最大类型均值、最优外部方法。"""
    cells: list[Doc] = []
    risk: list[Doc] = []
    profile: list[Doc] = []
    errors: list[Doc] = []
    for rep in range(6):
        tag = "pooled" if rep == 5 else str(rep)
        scores = cube[:, 1:].mean(axis=1) if rep == 5 else cube[:, rep]
        for d, name in enumerate(PANELS):
            folds = scores[d]
            means = folds.mean(axis=0)
            boot = np.concatenate([means[None], folds[draws(4)].mean(axis=1)], axis=0)
            for j, (attack, pct) in enumerate(GRID):
                dev = cube[d, 0, :, j].mean(axis=0)
                pick = 0 < pct <= 40 and dev[0] <= 0.95 * dev[1:].min()
                cells.append(
                    dict(repeat=tag, dataset=name, attack=attack, pct=pct, selected=int(pick), **contrast(boot[:, j]))
                )
                errors.extend(
                    dict(repeat=tag, dataset=name, attack=attack, pct=pct, method=method, crse=v)
                    for method, v in zip(METHODS, means[j], strict=True)
                )
            worst = boot[:, INDEX].max(axis=2)
            for j, pct in enumerate(PCTS):
                risk.append(dict(repeat=tag, dataset=name, pct=pct, **contrast(worst[:, j])))
        m = scores.mean(axis=1)[:, INDEX].reshape(-1, len(METHODS))
        ranks = rankdata(m, method="average", axis=1)
        near = m <= 1.05 * m.min(axis=1, keepdims=True)
        for k, method in enumerate(METHODS):
            profile.append(
                dict(
                    repeat=tag,
                    method=method,
                    mean_rank=ranks[:, k].mean(),
                    near=near[:, k].sum(),
                    lowest=(m[:, k] == m.min(axis=1)).sum(),
                )
            )
    write(dest / "cells.csv", cells)
    write(dest / "risk.csv", risk)
    write(dest / "profile.csv", profile)
    write(dest / "means.csv", errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeats", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    compare(collect(args.original, args.repeats, args.output), args.output)


if __name__ == "__main__":
    main()

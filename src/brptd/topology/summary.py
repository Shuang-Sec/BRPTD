"""从节点原始数组独立合成每轮分母，按时间折估计布局差的抽样区间。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from brptd.analysis import consolidate, write
from brptd.experiments.round_core import FloatArray

from .design import POLICIES, Spec, plan


def finite_mean(x: FloatArray) -> float | None:
    v = x[np.isfinite(x)]
    return float(v.mean()) if v.size else None


def inspect_trial(path: Path, spec: Spec, dataset: str, fold: int, trial: int) -> list[dict[str, Any]]:
    """区分配额、准入与筛选后本地占比，任何分母为零的比例均留空。"""
    with np.load(path, allow_pickle=False) as f:
        x = f["estimates"]
        truth = f["truth"]
        t = len(truth)
        a = f["nodes"]
        r = f["rounds"]
        ids = f["groups"]
        mask = f["malicious"]
        if (
            mask.sum() != (spec.n * spec.pct + 50) // 100
            or ids.shape != (3, spec.n)
            or a.shape[:3] != (3, t, spec.fns)
            or list(f["policies"]) != list(POLICIES)
            or not np.isfinite(x).all()
        ):
            raise ValueError("节点数据契约不符")
        nodes = {k: a[..., j] for j, k in enumerate(f["node_keys"])}
        rounds = {k: r[..., j] for j, k in enumerate(f["round_keys"])}
    if not np.all(nodes["b_assigned"] + nodes["h_assigned"] == spec.n // spec.fns):
        raise ValueError("节点名额不守恒")
    if not np.all(nodes["b_assigned"].sum(axis=2) == mask.sum()):
        raise ValueError("身份变化")
    b = nodes["b_verified"]
    h = nodes["h_verified"]
    n = h + b
    for key in ("b", "h"):
        if not np.array_equal(
            nodes[key + "_verified"],
            sum(nodes[key + "_" + s] for s in ("positive", "cook", "hampel_zero", "history_zero")),
        ):
            raise ValueError("筛除原因不守恒")
    local = np.divide(b, n, where=n > 0, out=np.full_like(b, np.nan))
    bh = nodes["b_weight"]
    hh = nodes["h_weight"]
    mass = (bh + hh).sum(axis=2)
    mu = np.divide(bh.sum(axis=2), mass, where=mass > 0, out=np.full_like(mass, np.nan))
    eb = np.divide(nodes["eb_num"].sum(axis=2), mass, where=mass > 0, out=np.full_like(mass, np.nan))
    for name, y in (("mu", mu), ("eb", eb)):
        if not np.allclose(rounds[name], y, atol=1e-11, rtol=1e-11, equal_nan=True):
            raise ValueError("分子分母复算不一致")
        if np.any(y > rounds[name + "_bound"] + 1e-10):
            raise ValueError("条件界不成立")
    crse = np.sqrt(((x - truth) ** 2).sum(axis=(1, 2)))
    out = []
    for k, policy in enumerate(POLICIES):
        if not np.array_equal(np.bincount(ids[k, mask], minlength=spec.fns), nodes["b_assigned"][k, 0]):
            raise ValueError("身份分配与记录不匹配")
        eligible = np.isfinite(rounds["eb_bound"][k])
        strict = eligible & (rounds["same_prior"][k] > 0)
        cap = rounds["eb_bound"][k, strict]
        survivors = b[k] + h[k] - nodes["h_cook"][k] - nodes["b_cook"][k]
        bad_surv = b[k] - nodes["b_cook"][k]
        out.append(
            dict(
                dataset=dataset,
                fold=fold,
                trial=trial,
                n=spec.n,
                fns=spec.fns,
                layout=policy,
                attack=spec.attack,
                pct=spec.pct,
                actual=float(mask.mean()),
                crse=float(crse[k]),
                rmse=float(crse[k] / np.sqrt(truth.size)),
                paired_spread=float(crse[k] - crse[0]),
                invalid=float((mass[k] == 0).mean()),
                no_global_honest=float((hh[k].sum(axis=1) == 0).mean()),
                no_local_honest=float((hh[k] == 0).mean()),
                masking=float(((h[k] > 0) & (hh[k] == 0)).mean()),
                assigned_peak=float(nodes["b_assigned"][k].max() * spec.fns / spec.n),
                local_peak=finite_mean(np.nanmax(local[k], axis=1)),
                majority_lost=float(((b[k] >= h[k]) & (n[k] > 0)).any(axis=1).mean()),
                survivor_lost=float(((bad_surv * 2 >= survivors) & (survivors > 0)).any(axis=1).mean()),
                positive_lost=float(
                    ((nodes["b_positive"][k] >= nodes["h_positive"][k]) & (hh[k] + bh[k] > 0)).any(axis=1).mean()
                ),
                mu=finite_mean(mu[k]),
                eb=finite_mean(eb[k]),
                weight_h=float(hh[k].sum(axis=1).mean()),
                h_zero_rate=float(1 - nodes["h_positive"][k].sum() / h[k].sum()),
                eligible=float(eligible.mean()),
                same_prior_ratio=finite_mean(cap / rounds["same_prior"][k, strict]),
                tighter_actual=finite_mean((cap < rounds["generic"][k, strict] - 1e-10).astype(float)),
            )
        )
    return out


def summarize(root: Path, out: Path) -> None:
    rows = []
    for dataset in ("ibrl", "bmaq"):
        folder = root / dataset
        mapping = json.loads((folder / "sha256.json").read_bytes())
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if len(mapping) != len(plan()) * 20:
            raise ValueError("结果数错误")
        for entry in manifest["inputs"]:
            for spec in plan():
                trial = entry["trial_id"]
                name = f"{trial}/n{spec.n}-j{spec.fns}-{spec.attack}-{spec.pct:02d}.npz"
                path = folder / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != mapping[name]:
                    raise ValueError("原始记录摘要不一致")
                rows.extend(inspect_trial(path, spec, dataset, entry["fold"], trial))
        print(dataset, len(rows), flush=True)
    table = consolidate(
        rows,
        ("dataset", "n", "fns", "attack", "pct", "layout"),
        ("crse", "paired_spread", "rmse", "mu", "local_peak", "majority_lost", "eligible"),
    )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "layouts.csv", table)
    write(out / "layout_trials.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)

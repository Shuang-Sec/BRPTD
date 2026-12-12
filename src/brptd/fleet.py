"""精度差异与身份连续性对照：按时间切分后重放同一批向量。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np

from brptd.analysis import consolidate, write
from brptd.baselines import BASELINE_NAMES, run_baseline
from brptd.evaluation.matrix import check_blocks, initial, packed
from brptd.evaluation.replay import Panel, classical, frozen, replay
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.experiments.round_core import BoolArray, FloatArray, IntArray
from brptd.experiments.runner import ExperimentConfig
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHStages
from brptd.simulation import stable_seed

Row = dict[str, Any]
Case = tuple[str, float, int]
_ITEMS: tuple[InputScenario, ...] = ()


def conditions() -> list[Case]:
    return [("clean", 0.0, 0), *itertools.product(("pulse", "persistent"), (0.45, 1.8), (10, 20, 30, 40, 50))]


def design(mode: str) -> BoolArray:
    t = np.arange(1, 26)
    if mode == "clean":
        return np.zeros(25, bool)
    if mode == "persistent":
        return t >= 6
    if mode == "pulse":
        return ((t >= 6) & (t <= 10)) | ((t >= 16) & (t <= 20))
    raise ValueError("未定义的时序")


def factors(training: FloatArray, sigma: FloatArray, seed: int) -> dict[str, FloatArray]:
    """校准只接收训练张量。缺乏有效偏差时退回全员中性因子。"""
    n = training.shape[1]
    active = training[np.any(np.all(np.isfinite(training), axis=2), axis=1)]
    trained: FloatArray = np.ones(n)
    if len(active):
        deviation = np.abs(active - np.nanmedian(active, axis=1, keepdims=True)) / sigma
        for i in range(n):
            v = deviation[:, i]
            if np.isfinite(v).any():
                trained[i] = np.nanmedian(v)
        center = float(np.median(trained))
        trained = np.clip(trained / center, 0.25, 4) if center > 0 else np.ones(n)
    fleet = np.ones(n)
    fleet[np.random.default_rng(seed).permutation(n)[: (n + 1) // 3]] = 4
    levels = {"equal": np.ones(n), "trained": trained, "fleet": fleet}
    return {k: v / np.sqrt(np.mean(v**2)) for k, v in levels.items()}


def permuted(x: FloatArray, present: BoolArray, seed: int) -> tuple[FloatArray, IntArray]:
    """只在当轮在场者之间重排整个向量，保留向量内相关性。"""
    rng = np.random.default_rng(seed)
    order = np.tile(np.arange(x.shape[1], dtype=np.int64), (len(x), 1))
    for i, mask in enumerate(present):
        order[i, mask] = rng.permutation(np.flatnonzero(mask))
    return x[np.arange(len(x))[:, None], order], order


def compare(
    item: InputScenario, x: FloatArray, bad: BoolArray, seed: int
) -> tuple[dict[str, FloatArray], dict[str, list[bool]], IntArray]:
    b = item.base
    x0 = initial(item)
    estimates = classical(x, b.present, x0)
    valid = {name: [bool(mask.any()) for mask in b.present] for name in estimates}
    for name in BASELINE_NAMES:
        baseline = run_baseline(name, x, b.present, x0, context=item.baseline_context)
        estimates[name] = baseline.estimates
        valid[name] = list(baseline.valid_updates)
    y, order = permuted(x, b.present, seed)
    variants = {
        "full": PPCHStages(),
        "no_sw": PPCHStages(history=False),
        "no_memory": PPCHStages(history=False, leverage=False),
        "no_cook": PPCHStages(cook=False),
        "no_hampel": PPCHStages(hampel=False),
        "unlink": PPCHStages(),
    }
    for k in (8192, 256):
        cfg = ResidualBinConfig.from_standardized_domains(b.standardized_domains, k)
        panel = Panel(x, b.present, cfg)
        for label, stages in variants.items():
            unlink = label == "unlink"
            source = Panel(y, b.present, cfg) if unlink else panel
            # 打乱后不再使用固定身份做事后诊断，身份本来就不送给筛选器。
            trace = replay(source, x0, np.zeros_like(bad) if unlink else bad, frozen(b.dataset), stages=stages)
            key = f"{label}_{k}"
            estimates[key] = trace.estimates
            valid[key] = [bool(r["valid"]) for r in trace.rounds]
    return estimates, valid, order


def block(job: tuple[int, Path]) -> list[Row]:
    index, out = job
    item = _ITEMS[index]
    b = item.base
    lo, hi = np.asarray(b.standardized_domains).T
    seed = stable_seed("brptd/quality", b.dataset, item.trial_id)
    rng = np.random.default_rng(stable_seed("brptd/innovation", b.dataset, item.trial_id))
    eps = rng.normal(0.0, b.sigma_h, size=b.honest_reports.shape)
    levels = factors(item.baseline_context.training_reports, b.sigma_h, seed)
    link = stable_seed("brptd/unlink", b.dataset, item.trial_id)
    rows = []
    for regime, scale in levels.items():
        raw = b.truth[:, None, :] + eps * scale[None, :, None]
        for mode, offset, pct in conditions():
            events = design(mode)
            bad = b.malicious_mask((b.worker_count * pct + 50) // 100)
            x = np.clip(raw + offset * (events[:, None] & bad)[:, :, None], lo, hi)
            x[~b.present] = np.nan
            estimates, valid, order = compare(item, x, bad, link)
            digest = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
            tag = f"{b.dataset}-{item.trial_id}-{regime}-{mode}-{offset}-{pct}"
            np.savez_compressed(
                out / (tag + ".npz"),
                truth=b.truth,
                reports=x,
                present=b.present,
                bad=bad,
                events=events,
                scale=scale,
                order=order,
                names=list(estimates),
                estimates=np.stack(list(estimates.values())),
                valid=np.array(list(valid.values())),
            )
            e = {name: val - b.truth for name, val in estimates.items()}
            for name, error in e.items():
                ref = e["full_256" if name.endswith("_256") else "full_8192"]
                crse = float(np.linalg.norm(error))
                burst = float(np.linalg.norm(error[events])) if events.any() else None
                rows.append(
                    dict(
                        dataset=b.dataset,
                        trial=item.trial_id,
                        fold=item.fold,
                        block=item.block,
                        regime=regime,
                        mode=mode,
                        offset=offset,
                        pct=pct,
                        n_bad=int(bad.sum()),
                        method=name,
                        crse=crse,
                        difference=crse - float(np.linalg.norm(ref)),
                        burst=burst,
                        burst_difference=burst - float(np.linalg.norm(ref[events])) if burst is not None else None,
                        vs_fine=crse - float(np.linalg.norm(e["full_8192"])),
                        invalid=valid[name].count(False) / len(error),
                        reports_sha256=digest,
                    )
                )
    print(b.dataset, item.trial_id, len(rows), flush=True)
    return rows


def main() -> None:
    global _ITEMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for ds in ("ibrl", "bmaq"):
        config = ExperimentConfig(
            proof_mode="contract",
            ppch_config=frozen(ds),
            block_length=25,
            minimum_coverage=0.7 if ds == "ibrl" else 0.8,
            outer_starts=(0.5, 0.65, 0.8, 0.95),
            outer_fraction=0.05,
            trial_ids=tuple(range(202700, 202720)),
        )
        _ITEMS = scenarios_from_data(dataset=ds, data_path=args.raw / ds, config=config)
        check_blocks(_ITEMS)
        (args.out / (ds + ".json")).write_bytes(packed({"inputs": [dict(i.metadata) for i in _ITEMS]}))
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for data in pool.imap(block, [(i, args.out) for i in range(len(_ITEMS))]):
                rows.extend(data)
    write(args.out / "trials.csv", rows)
    write(
        args.out / "summary.csv",
        consolidate(
            rows,
            ("dataset", "regime", "mode", "offset", "pct", "method"),
            ("crse", "difference", "burst", "burst_difference", "vs_fine"),
        ),
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()

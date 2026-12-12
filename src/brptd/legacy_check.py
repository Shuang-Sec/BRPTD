"""旧工程 ALIE 连续读数适配的离线配对复验。只读半合成输入。"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from brptd.analysis import consolidate, write
from brptd.baselines import BASELINE_NAMES, run_baseline
from brptd.evaluation.matrix import K, check_blocks, initial, packed
from brptd.evaluation.replay import Panel, classical, frozen, replay
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.experiments.round_core import BoolArray, FloatArray
from brptd.experiments.runner import ExperimentConfig
from brptd.numeric import ResidualBinConfig
from brptd.simulation import BaseScenario


def regroup(base: BaseScenario, mask: BoolArray) -> FloatArray:
    """原工程固定 z=0.5，逐维总体标准差，完全缺席的组跳过。"""
    out = base.honest_reports.copy()
    low, high = np.array(base.standardized_domains).T
    for i, present in enumerate(base.present):
        active = mask & present
        if active.any():
            own = base.honest_reports[i, active]
            out[i, active] = np.clip(own.mean(axis=0) + 0.5 * own.std(axis=0), low, high)
    return out


def run(item: InputScenario, pct: int, out: Path) -> list[dict[str, Any]]:
    b = item.base
    n_bad = (pct * b.worker_count + 50) // 100
    mask = b.malicious_mask(n_bad)
    x = regroup(b, mask)
    digest = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
    x0 = initial(item)
    p = Panel(x, b.present, ResidualBinConfig.from_standardized_domains(b.standardized_domains, K))
    full = replay(p, x0, mask, frozen(b.dataset))
    estimates = {"brptd": full.estimates, **classical(x, b.present, x0)}
    valid = {key: [bool(m.any()) for m in b.present] for key in estimates}
    valid["brptd"] = [bool(r["valid"]) for r in full.rounds]
    for name in BASELINE_NAMES:
        trace = run_baseline(name, x, b.present, x0, context=item.baseline_context)
        estimates[name] = trace.estimates
        valid[name] = list(trace.valid_updates)
    np.savez_compressed(
        out / f"{b.dataset}-{item.trial_id}-{pct}.npz",
        truth=b.truth,
        estimates=np.stack(list(estimates.values())),
        names=list(estimates),
        valid=np.array(list(valid.values())),
        present=b.present,
        malicious=mask,
        reports=x,
    )
    errors = {name: float(np.linalg.norm(y - b.truth)) for name, y in estimates.items()}
    return [
        dict(
            dataset=b.dataset,
            trial=item.trial_id,
            fold=item.fold,
            block=item.block,
            pct=pct,
            n_bad=n_bad,
            method=key,
            crse=value,
            difference=value - errors["brptd"],
            invalid=valid[key].count(False) / b.round_count,
            reports_sha256=digest,
        )
        for key, value in errors.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for dataset in ("ibrl", "bmaq"):
        cfg = ExperimentConfig(
            proof_mode="contract",
            ppch_config=frozen(dataset),
            block_length=100,
            minimum_coverage=0.7 if dataset == "ibrl" else 0.8,
        )
        items = scenarios_from_data(dataset=dataset, data_path=a.raw / dataset, rounds=100, config=cfg)
        check_blocks(items)
        (a.out / f"{dataset}.json").write_bytes(packed({"z": 0.5, "K": K, "inputs": [dict(i.metadata) for i in items]}))
        for item in items:
            for pct in (10, 20, 30, 40, 50):
                rows.extend(run(item, pct, a.out))
            print(dataset, item.trial_id, len(rows), flush=True)
    write(a.out / "trials.csv", rows)
    write(a.out / "summary.csv", consolidate(rows, ("dataset", "pct", "method"), ("crse", "difference")))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""公开历史基准上的连续量 TD 对照，不连接任何真实服务。"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from brptd.baselines import BASELINE_NAMES, run_baseline
from brptd.data import (
    DatasetSpec,
    SparsePanel,
    build_clean_truth,
    build_fold_boundaries,
    fit_training_transform,
    load_bmaq,
    restrict_to_active_prefix,
    select_fold_blocks,
    select_training_panel,
)
from brptd.data.ibrl import _build_panel, _parse_line
from brptd.evaluation.replay import Panel, classical, frozen, replay
from brptd.experiments.inputs import InputScenario, build_baseline_context
from brptd.experiments.round_core import BoolArray
from brptd.numeric import ResidualBinConfig
from brptd.simulation import build_base_scenario, derive_trial_seeds, stable_seed

from .numeric import MAX_INNER, MAX_OUTER, TOL, huang

Record = dict[str, Any]
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)


def write(path: Path, rows: list[Record]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(source: SparsePanel, spec: DatasetSpec, coverage: float) -> Iterator[InputScenario]:
    """训练期拟合、折划分、身份排序和随机流沿用主实验。"""
    ibrl = spec.dataset_id == "ibrl"
    if ibrl:
        source = restrict_to_active_prefix(source, minimum_active_workers=35)
    for bd in build_fold_boundaries(source.round_count):
        train = bd.training_indices
        panel = select_training_panel(source, train, 50) if ibrl else source
        fold = select_fold_blocks(panel, [bd], block_length=100, minimum_coverage=coverage)[0]
        tr = fit_training_transform(panel, spec, train)
        for block in fold.blocks:
            trial = 202600 + fold.fold_id * 5 + block.block_id
            clip = panel.take_rounds(block.indices)
            base = build_base_scenario(
                dataset=panel.dataset_id,
                worker_ids=panel.worker_ids,
                truth=build_clean_truth(clip, tr),
                present=clip.present,
                standardized_domains=tr.standardized_domains,
                sigma_h=tr.sigma_h,
                seeds=derive_trial_seeds(panel.dataset_id, fold.fold_id, block.block_id, trial),
            )
            # TGTD 只用公开身份、时刻、分组数及种子，压缩传输至最近一个训练槽。
            context = build_baseline_context(
                panel, tr, training_indices=train[-1:], evaluation_indices=block.indices, fold=bd.fold_id
            )
            info = {
                **base.as_manifest_fragment(),
                "trial": trial,
                "fold": bd.fold_id,
                "block": block.block_id,
                "train_end": train[-1],
                "indices": block.indices,
                "timestamps": [t.isoformat() for t in clip.timestamps],
                "minimum_coverage": coverage,
                "seed": context.seed,
                "mean_coverage": float(base.present.mean()),
                "sigma_h": tr.sigma_h.tolist(),
                "center": tr.center.tolist(),
                "scale": tr.scale.tolist(),
            }
            yield InputScenario(base, bd.fold_id, block.block_id, trial, info, context)


def evaluate(task: tuple[InputScenario, float, Path]) -> list[Record]:
    """所有方法使用同一输入，记录分离的估计路径和收敛诊断。"""
    item, ratio, target = task
    base = item.base
    bad = base.malicious_mask(int(ratio * base.worker_count + 0.5))
    initial = np.clip(np.zeros(base.dimension), *np.asarray(base.standardized_domains).T)
    cfg = ResidualBinConfig.from_standardized_domains(base.standardized_domains, 8192)
    seed = stable_seed("brptd/huang2019", base.dataset, item.trial_id, ratio)
    numerical = huang(base.honest_reports, base.present, bad, seed=seed)
    reports = numerical.values
    trace = replay(Panel(reports, base.present, cfg), initial, bad, frozen(base.dataset))
    estimates = {"brptd": trace.estimates, **classical(reports, base.present, initial)}
    modes = {k: "online" for k in estimates}
    valid: dict[str, BoolArray] = {k: np.ones(len(reports), dtype=bool) for k in estimates}
    valid["brptd"] = np.array([bool(r["valid"]) for r in trace.rounds])
    for name in BASELINE_NAMES:
        result = run_baseline(
            name, reports, base.present, initial, context=item.baseline_context if name == "tgtd" else None
        )
        estimates[name] = result.estimates
        valid[name] = np.array(result.valid_updates, dtype=bool)
        modes[name] = result.execution_model
    errors = {k: float(np.linalg.norm(v - base.truth)) for k, v in estimates.items()}
    digest = hashlib.sha256(reports.tobytes() + base.present.tobytes()).hexdigest()
    name_file = f"trial_{item.trial_id}_ratio_{int(100 * ratio)}"
    trajectories: Record = {**estimates, **{"valid_" + k: v for k, v in valid.items()}}
    np.savez_compressed(
        target / (name_file + ".npz"),
        reports=reports,
        present=base.present,
        bad=bad,
        truth=base.truth,
        crh_shift=numerical.shift,
        iterations=numerical.iterations,
        outer_limit=numerical.unfinished,
        inner_limit=numerical.inner_limit,
        **trajectories,
    )
    return [
        dict(
            dataset=base.dataset,
            trial=item.trial_id,
            ratio=ratio,
            method=k,
            crse=score,
            difference=score - errors["brptd"],
            actual=float(bad.mean()),
            attendees=float(base.present[:, bad].sum() / base.present.sum()),
            mode=modes[k],
            invalid=int((~valid[k]).sum()),
            inner_limit=int(numerical.inner_limit.sum()),
            outer_limit=int(numerical.unfinished.sum()),
            mean_steps=float(numerical.iterations.mean()),
            source_shift=float(np.linalg.norm(numerical.shift)),
            delta=cfg.delta_bin,
            seed=seed,
            digest=digest,
        )
        for k, score in errors.items()
    ]


def summarize(rows: list[Record]) -> list[Record]:
    draw = np.array(list(product(range(4), repeat=4)))
    output = []
    for ratio, name in product(RATIOS, sorted({r["method"] for r in rows})):
        group = sorted((r for r in rows if r["ratio"] == ratio and r["method"] == name), key=lambda r: r["trial"])
        if [r["trial"] for r in group] != list(range(202600, 202620)):
            raise ValueError("试验块不完整")
        stats: Record = {"dataset": group[0]["dataset"], "ratio": ratio, "method": name, "mode": group[0]["mode"]}
        for metric in (
            "crse",
            "difference",
            "actual",
            "attendees",
            "invalid",
            "inner_limit",
            "outer_limit",
            "source_shift",
        ):
            x = np.asarray([r[metric] for r in group])
            stats[metric] = float(x.mean())
            samples = x.reshape(4, 5).mean(axis=1)[draw].mean(axis=1)
            stats[metric + "_lo"], stats[metric + "_hi"] = np.quantile(samples, [0.025, 0.975])
        output.append(stats)
    return output


def run(root: Path, target: Path, spec: DatasetSpec, jobs: int) -> None:
    target.mkdir(parents=True, exist_ok=False)
    ibrl = spec.dataset_id == "ibrl"
    files = sorted((root / spec.dataset_id).glob("*.txt" if ibrl else "*.csv"))
    if ibrl:
        if len(files) != 1:
            raise ValueError("必须提供一个 IBRL 原始文件")
        with files[0].open(encoding="utf-8", errors="replace") as f:
            source = _build_panel(row for i, line in enumerate(f, 1) if (row := _parse_line(line, i)) is not None)
    else:
        source = load_bmaq(files)
    scenarios = list(inputs(source, spec, 0.7 if ibrl else 0.8))
    del source
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for part in iter(lambda: handle.read(1 << 20), b""):
                digest.update(part)
        hashes[path.name] = digest.hexdigest()
    info = {
        "hashes": hashes,
        "K": 8192,
        "protocol": frozen(spec.dataset_id).as_manifest_fragment(),
        "outer": MAX_OUTER,
        "inner": MAX_INNER,
        "tolerance": TOL,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scenarios": [item.metadata for item in scenarios],
    }
    (target / "metadata.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tasks = [(item, ratio, target) for item in scenarios for ratio in RATIOS]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, result in enumerate(pool.map(evaluate, tasks), 1):
            rows.extend(result)
            write(target / f"block_{i:03}.csv", result)
            print(spec.dataset_id, i, flush=True)
    write(target / "trials.csv", rows)
    write(target / "summary.csv", summarize(rows))

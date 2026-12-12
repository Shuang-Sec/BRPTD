"""固定开发选参，在未用于前三组评价的连续时段重放同一组读数。"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np

from brptd.analysis import Doc, write
from brptd.baselines import BASELINE_NAMES, run_baseline
from brptd.baselines.iptd import IPTDParameters, run_iptd
from brptd.evaluation.batch import fingerprint
from brptd.evaluation.matrix import Case, K, cases, check_blocks, initial, packed, reports_for
from brptd.evaluation.replay import Panel, classical, frozen
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.experiments.round_core import FloatArray, weighted_update
from brptd.experiments.runner import ExperimentConfig
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHConfig, PPCHStages, PPCHState
from brptd.simulation import build_base_scenario, derive_trial_seeds

STAGES = {
    "full": PPCHStages(),
    "no_cook": PPCHStages(cook=False),
    "no_hampel": PPCHStages(hampel=False),
    "no_sw": PPCHStages(history=False),
    "no_memory": PPCHStages(history=False, leverage=False),
}
GRIDS = {
    "trim": (5, 10, 20, 30, 40),
    "iptd": (5, 10, 15, 20, 30),
    **{k: (15, 25, 35, 50, 70) for k in STAGES},
}
FIXED = ("mean", "median", *(k for k in BASELINE_NAMES if k != "iptd"))
EXTERNAL = (*FIXED, *(f"{family}_{v}" for family in ("trim", "iptd") for v in GRIDS[family]))
SPLITS = {
    "dev": (203000, (0.08,), 0.10, 5, 100),
    "long": (203100, (0.18, 0.23, 0.28, 0.33), 0.05, 2, 100),
    "short": (203200, (0.4, 0.55, 0.7, 0.85), 0.15, 3, 25),
}
_ITEMS: tuple[InputScenario, ...] = ()


def config(panel: str, split: str) -> ExperimentConfig:
    offset, starts, fraction, n, t = SPLITS[split]
    return ExperimentConfig(
        proof_mode="contract",
        block_length=t,
        minimum_coverage=0.7 if panel == "ibrl" else 0.8,
        blocks_per_fold=n,
        outer_starts=starts,
        outer_fraction=fraction,
        ppch_config=frozen(panel),
        trial_ids=tuple(range(offset, offset + n * len(starts))),
    )


def redraw(item: InputScenario, trial: int) -> InputScenario:
    b = item.base
    fresh = build_base_scenario(
        dataset=b.dataset,
        worker_ids=b.worker_ids,
        truth=b.truth,
        present=b.present,
        standardized_domains=b.standardized_domains,
        sigma_h=b.sigma_h,
        seeds=derive_trial_seeds(b.dataset, item.fold, item.block, trial),
    )
    meta = dict(item.metadata, trial_id=trial, **fresh.as_manifest_fragment())
    meta["attack_report_seeds"] = {k: fresh.attack_seed(k) for k in item.metadata["attack_report_seeds"]}
    return replace(item, trial_id=trial, base=fresh, metadata=meta)


def trajectory(
    p: Panel, x0: FloatArray, cfg: PPCHConfig, name: str, local: bool
) -> dict[str, tuple[FloatArray, list[bool]]]:
    """每个反事实共享完整决策前的状态，只提交一次实际决策。"""
    state = PPCHState(p.present.shape[1], cfg, stages=STAGES[name])
    ref = x0.copy()
    outputs: dict[str, tuple[FloatArray, list[bool]]] = {name: (np.empty((len(p.present), len(ref))), [])}
    alternatives = ("no_cook", "no_hampel", "no_sw") if local else ()
    for alt in alternatives:
        outputs["step_" + alt] = (np.empty_like(outputs[name][0]), [])
    for t, mask in enumerate(p.present):
        scores = p.scores(t, ref)[1].tolist()
        active = mask.tolist()
        for alt in alternatives:
            d = state.preview(scores, active, active, stages=STAGES[alt])
            trace, valid = outputs["step_" + alt]
            trace[t] = weighted_update(p.reports[t], mask, d.raw_weights, ref)
            valid.append(d.valid_update)
        d = state.update(scores, active, active)
        ref = weighted_update(p.reports[t], mask, d.raw_weights, ref)
        outputs[name][0][t] = ref
        outputs[name][1].append(d.valid_update)
    return outputs


def evaluate(item: InputScenario, case: Case, selected: dict[str, int]) -> list[Doc]:
    b = item.base
    n_bad = (b.worker_count * case.pct + 50) // 100
    x = reports_for(item, case, n_bad)
    x0 = initial(item)
    p = Panel(x, b.present, ResidualBinConfig.from_standardized_domains(b.standardized_domains, K))
    valid = [bool(mask.any()) for mask in b.present]
    predictions: dict[str, tuple[FloatArray, list[bool]]] = {
        (f"trim_{int(k[4:])}" if k.startswith("trim") else k): (y, valid)
        for k, y in classical(x, b.present, x0).items()
    }
    for tau in (30, 40):
        y = np.empty_like(b.truth)
        for t, mask in enumerate(b.present):
            ordered = np.sort(x[t, mask], axis=0)
            g = len(ordered) * tau // 100
            y[t] = ordered[g : len(ordered) - g].mean(axis=0) if len(ordered) else (y[t - 1] if t else x0)
        predictions[f"trim_{tau}"] = (y, valid)
    for key in FIXED[2:]:
        baseline = run_baseline(key, x, b.present, x0, context=item.baseline_context)
        predictions[key] = (baseline.estimates, list(baseline.valid_updates))
    for steps in GRIDS["iptd"]:
        baseline = run_iptd(x, b.present, x0, parameters=IPTDParameters(steps))
        predictions[f"iptd_{steps}"] = (baseline.estimates, list(baseline.valid_updates))
    for name in STAGES:
        for scale in GRIDS[name]:
            if selected and scale not in (35, selected[name]):
                continue
            cfg = replace(frozen(b.dataset), minimum_scale=scale / 100)
            traces = trajectory(p, x0, cfg, name, local=bool(selected) and name == "full" and scale == 35)
            predictions[f"{name}_{scale}"] = traces.pop(name)
            predictions.update(traces)
    digest = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
    rows = []
    for method, (estimates, accepted) in predictions.items():
        err = np.linalg.norm(estimates - b.truth, axis=1)
        if estimates.shape != b.truth.shape or not np.isfinite(err).all() or len(accepted) != len(err):
            raise ValueError("输出维数、数值或有效标记不合法")
        rows.append(
            dict(
                dataset=b.dataset,
                trial=item.trial_id,
                fold=item.fold,
                block=item.block,
                attack=case.attack,
                pct=case.pct,
                n_bad=n_bad,
                method=method,
                crse=float(np.linalg.norm(err)),
                invalid=accepted.count(False),
                reports_sha256=digest,
                errors=err.tolist(),
                valid=accepted,
                estimates=estimates.tolist(),
            )
        )
    return rows


def choose(rows: list[Doc]) -> Doc:
    """每个方法按开发块、工况等权；不接受验证轨迹混入。"""
    grid = {(i, c.attack, c.pct) for i in range(203000, 203005) for c in cases("main") if 0 < c.pct < 50}
    values: dict[str, dict[tuple[int, str, int], float]] = {}
    if len({r["dataset"] for r in rows}) != 1:
        raise ValueError("应按面板独立选择")
    for r in rows:
        if r["trial"] not in range(203000, 203005):
            raise ValueError("非开发样本")
        if r["pct"] in (0, 50):
            continue
        key = (r["trial"], r["attack"], r["pct"])
        scores = values.setdefault(r["method"], {})
        if key in scores or not np.isfinite(r["crse"]) or r["crse"] < 0:
            raise ValueError("重复或非法开发记录")
        scores[key] = r["crse"]
    all_names = set(FIXED) | {f"{f}_{v}" for f, grid_values in GRIDS.items() for v in grid_values}
    if set(values) != all_names or any(set(v) != grid for v in values.values()):
        raise ValueError("候选或开发工况不全")
    means = {k: float(np.mean([s[i] for i in sorted(grid)])) for k, s in values.items()}
    selected = {f: min((means[f"{f}_{v}"], v) for v in opts)[1] for f, opts in GRIDS.items()}
    return dict(selected=selected, external=min(EXTERNAL, key=means.__getitem__), scores=means)


def _run(job: tuple[int, Case, Path, dict[str, int]]) -> list[Doc]:
    idx, case, out, selected = job
    item = _ITEMS[idx]
    rows = evaluate(item, case, selected)
    name = f"{item.trial_id}-{case.attack}-{case.pct}.npz"
    np.savez_compressed(
        out / name,
        truth=item.base.truth,
        present=item.base.present,
        methods=[r["method"] for r in rows],
        estimates=np.stack([r.pop("estimates") for r in rows]),
        valid=np.stack([r.pop("valid") for r in rows]),
        errors=np.stack([r.pop("errors") for r in rows]),
    )
    return rows


def execute(items: tuple[InputScenario, ...], out: Path, selected: dict[str, int], jobs: int) -> list[Doc]:
    global _ITEMS
    _ITEMS = items
    tasks = [(i, c, out, selected) for c in cases("main") for i in range(len(items))]
    rows = []
    try:
        with mp.get_context("fork").Pool(jobs) as pool:
            for j, part in enumerate(pool.imap(_run, tasks), 1):
                rows.extend(part)
                if j % 50 == 0 or j == len(tasks):
                    print(out.name, j, len(tasks), flush=True)
    finally:
        _ITEMS = ()
    write(out / "trials.csv", rows)
    return rows


def excluded_times(root: Path, panel: str) -> frozenset[int]:
    old = [root / "matrix" / (s + "-" + panel) / "manifest.json" for s in ("main", "cibp")]
    old.append(root / "fleet" / (panel + ".json"))
    indices: set[int] = set()
    for path, count in zip(old, (100, 15, 25), strict=True):
        entries = json.loads(path.read_bytes())["inputs"]
        if len(entries) != 20 or any(i["dataset"] != panel or len(i["observation_indices"]) != count for i in entries):
            raise ValueError("旧面板与时间块不匹配")
        indices.update(t for i in entries for t in i["observation_indices"])
    return frozenset(indices)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(raw: Path, root: Path, dest: Path, panel: str, split: str, jobs: int) -> None:
    out = dest / f"{panel}-{split}"
    spec = config(panel, split)
    excluded = excluded_times(root, panel)
    source = dict(core=fingerprint(), study=digest(Path(__file__)))
    selection: Doc = {}
    if split != "dev":
        dev = dest / f"{panel}-dev"
        if digest(dev / "selection.json") != json.loads((dev / "sha256.json").read_bytes())["selection.json"]:
            raise ValueError("选参表已变化")
        selection = json.loads((dev / "selection.json").read_bytes())
        if selection["source"] != source or selection["trials"] != digest(dev / "trials.csv"):
            raise ValueError("开发集与验证版本不一致")
    initial_items = scenarios_from_data(dataset=panel, data_path=raw / panel, config=spec, excluded=excluded)
    check_blocks(initial_items)
    blocks = len(initial_items)
    items = tuple(
        redraw(i, i.trial_id + rep * blocks) for rep in range(1 if split == "dev" else 4) for i in initial_items
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_bytes(
        packed(dict(source=source, split=split, K=K, selection=selection, inputs=[dict(i.metadata) for i in items]))
    )
    rows = execute(items, out, selection.get("selected", {}), jobs)
    if split == "dev":
        choice = choose(rows)
        print(choice["selected"], choice["external"], flush=True)
        (out / "selection.json").write_bytes(packed(dict(source=source, trials=digest(out / "trials.csv"), **choice)))
    (out / "sha256.json").write_bytes(packed({p.name: digest(p) for p in out.iterdir()}))
    print(panel, split, "COMPLETE", len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "prior", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("panel", choices=("ibrl", "bmaq"))
    parser.add_argument("split", choices=tuple(SPLITS))
    parser.add_argument("--jobs", type=int, default=4)
    a = parser.parse_args()
    run(a.raw, a.prior, a.out, a.panel, a.split, a.jobs)


if __name__ == "__main__":
    main()

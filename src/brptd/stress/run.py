"""按块并行运行固定参数的重尾与恢复试验，保留每轮诊断。"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brptd.evaluation.replay import Panel, Row, classical, frozen, replay
from brptd.experiments.round_core import FloatArray
from brptd.robustness import PPCHStages
from brptd.simulation import BaseScenario

from .design import COUNTS, NOISES, Trial, diagnostics, groups, recovery, simulate
from .prepare import restore

Setting = tuple[str, str, str, int, int, str]
KEYS = ("dataset", "trial", "fold", "block", "study", "noise", "scenario", "bad", "shift", "layout", "method")
EXTRA = ("h_weight", "b_weight", "mu", "b_arrived", "b_positive")


def settings(n: int) -> Iterator[Setting]:
    for kind in NOISES:
        yield "tail", kind, "clean", 0, 0, "single"
        for condition in ("bias", "staged"):
            for pct in (10, 30, 50):
                yield "tail", kind, condition, round(n * pct / 100), 0, "single"
    count = round(n * 0.3)
    for bad, layout in ((0, "spread"), (count, "spread"), (count, "concentrated")):
        for shift in (0, -1, 1, -3, 3, -5, 5):
            yield "recovery", "gaussian", "initial", bad, shift, layout
        yield "recovery", "gaussian", "step", bad, 3, layout
        if bad:
            yield "recovery", "gaussian", "hold", bad, 3, layout
            yield "recovery", "gaussian", "attack_only", bad, 3, layout


def _hold(trial: Trial, public_reference: FloatArray) -> Panel:
    """将受控工人第 41 轮以后的报告固定为本分支第 40 轮公开输出。"""
    data = trial.panel.reports.copy()
    data[trial.start :, trial.bad] = public_reference
    data[~trial.panel.present] = np.nan
    return Panel(data, trial.panel.present, trial.panel.cfg)


def _rows(estimates: FloatArray, trial: Trial, audit: list[Row] | None = None) -> list[Row]:
    # 同一轮更新输出对应当期真值，统计量的单位为逐坐标均方根误差。
    error = np.sqrt(np.mean((estimates - trial.truth) ** 2, axis=1))
    records = []
    for t, err in enumerate(error):
        r: Row = {"t": t + 1, "error": float(err), "valid": int(trial.panel.present[t].any())}
        if audit is not None:
            for key in (*COUNTS, *EXTRA, "valid"):
                r[key] = audit[t][key]
            r.update(diagnostics(r))
        records.append(r)
    return records


def arms(base: BaseScenario, trial: Trial, scenario: str, layout: str) -> Iterator[tuple[str, list[Row]]]:
    """各方法重算自己的分箱。仅旧参考跟随场景按各自第 40 轮输出构造后续报告。"""
    panel = trial.panel
    partition = groups(base.identity_permutation, layout)
    prior = trial.initial
    for name, stages in (
        ("full", PPCHStages()),
        ("no_window", PPCHStages(history=False)),
        ("no_history", PPCHStages(history=False, leverage=False)),
    ):
        cfg = frozen(base.dataset)
        if scenario == "hold":
            prefix = Panel(panel.reports[: trial.start], panel.present[: trial.start], panel.cfg)
            ref = replay(prefix, prior, trial.bad, cfg, groups=partition, stages=stages).estimates[-1]
            panel = _hold(trial, ref)
        trace = replay(panel, prior, trial.bad, cfg, groups=partition, stages=stages)
        yield name, _rows(trace.estimates, trial, trace.rounds)
    classic = classical(trial.panel.reports, trial.panel.present, prior)
    for name, estimates in classic.items():
        if scenario == "hold":
            held = _hold(trial, estimates[trial.start - 1])
            estimates = classical(held.reports, held.present, prior)[name]
        yield name, _rows(estimates, trial)


def summarize(rows: list[Row], start: int, threshold: float, dimension: int) -> Row:
    errors = np.asarray([row["error"] for row in rows], dtype=float)
    valid = np.asarray([row["valid"] for row in rows], dtype=bool)
    result: Row = {
        "crse": float(np.linalg.norm(errors) * np.sqrt(dimension)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "post_crse": float(np.linalg.norm(errors[start:]) * np.sqrt(dimension)),
        "valid": int(valid.sum()),
        "valid_rate": float(valid.mean()),
        "threshold": threshold,
        **recovery(errors, valid, start, threshold),
    }
    if "h_arrived" in rows[0]:
        for key in (*COUNTS, "b_arrived", "b_positive"):
            result[key] = sum(float(row[key] or 0) for row in rows)
        for key in ("h_weight", "b_weight", "mu"):
            values = [float(row[key] or 0) for row in rows if row[key] is not None]
            result[key] = float(np.mean(values)) if values else None
        result.update(diagnostics(result))
    else:
        result.update(dict.fromkeys((*COUNTS, *EXTRA, *diagnostics(dict.fromkeys(COUNTS, 0)))))
    return result


def execute(job: tuple[Path, Path]) -> str:
    source, target = job
    base, fold, block, trial_id, threshold = restore(source)
    stem = f"{base.dataset}-{trial_id}"
    with (
        gzip.open(target / f"{stem}.csv.gz", mode="wt", encoding="utf-8", newline="", compresslevel=2) as detail,
        (target / f"{stem}.csv").open("w", encoding="utf-8", newline="") as totals,
    ):
        rounds = csv.DictWriter(
            detail, fieldnames=(*KEYS, "t", "error", "valid", *COUNTS, *EXTRA, *diagnostics(dict.fromkeys(COUNTS, 0)))
        )
        rounds.writeheader()
        first = True
        for setting in settings(base.worker_count):
            _, kind, condition, count, shift, layout = setting
            trial = simulate(base, kind, condition, count, shift)
            for method, rows in arms(base, trial, condition, layout):
                key = dict(zip(KEYS, (base.dataset, trial_id, fold, block, *setting, method), strict=True))
                rounds.writerows({**key, **row} for row in rows)
                result = summarize(rows, trial.start, threshold, base.dimension)
                record = {
                    **key,
                    "n": base.worker_count,
                    "m": base.dimension,
                    "start": trial.start + 1,
                    **trial.stats,
                    **result,
                }
                if first:
                    writer = csv.DictWriter(totals, fieldnames=list(record))
                    writer.writeheader()
                    first = False
                writer.writerow(record)
    return stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    sources = sorted(args.input.glob("*/*.json"))
    if len(sources) != 40:
        raise ValueError("预期两个数据集各 20 个输入块")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = [json.loads(path.read_text(encoding="utf-8")) for path in sources]
    (args.output / "blocks.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for finished in pool.map(execute, [(path, args.output) for path in sources]):
            print(finished, flush=True)


if __name__ == "__main__":
    main()

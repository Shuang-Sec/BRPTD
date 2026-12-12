"""在作者公开的已标注矩阵上离线复核 SubPac。输入与评分标签分离。"""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brptd.evaluation.replay import frozen
from brptd.experiments.round_core import FloatArray, IntArray
from brptd.numeric import ResidualBinConfig, bucket_interval, encode
from brptd.robustness import PPCHState
from brptd.simulation import stable_seed

from .continuous import Record, write

SOURCE = "b30cf316ab48353cf837d8c0526a87f072d802a8"
DATASETS = ("temp", "rte", "sentiment")
BUDGETS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
METHODS = ("POAC", "TIA", "Flip", "Rand")


def _read(path: Path) -> IntArray:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        return np.asarray([[int(x) for x in row] for row in reader if row], dtype=np.int64)


def labels(path: Path, items: int) -> FloatArray:
    """缺席使用 NaN，问题与人员均从 0 编号。"""
    idx, worker, value = _read(path).T
    if min(idx.min(), worker.min()) < 0 or idx.max() >= items or not np.isin(value, [0, 1]).all():
        raise ValueError("二元标注格式错误")
    x = np.full((items, int(worker.max()) + 1), np.nan)
    x[idx, worker] = value
    if np.isfinite(x).sum() != len(idx) or not np.isfinite(x).any(axis=1).all():
        raise ValueError("重复标注或问题缺失")
    return x


def em(x: FloatArray) -> IntArray:
    """复核作者 c_EM 评分器的二元 EM，初始质量 0.7，20 次迭代。"""
    idx, worker = np.nonzero(np.isfinite(x))
    answer = x[idx, worker].astype(np.int64)
    channels = np.tile([[0.7, 0.3], [0.3, 0.7]], (x.shape[1], 1, 1))
    prior = np.array([0.5, 0.5])
    for _ in range(20):
        score = np.tile(prior, (len(x), 1))
        np.multiply.at(score, idx, channels[worker, :, answer])
        total = score.sum(axis=1, keepdims=True)
        posterior = np.divide(score, total, out=np.full_like(score, 0.5), where=total > 0)
        prior = posterior.mean(axis=0)
        weights = np.zeros_like(channels)
        for label in range(2):
            np.add.at(weights[:, label, :], (worker, answer), posterior[idx, label])
        sums = weights.sum(axis=2, keepdims=True)
        fallback = np.tile([[0.7, 0.3], [0.3, 0.7]], (x.shape[1], 1, 1))
        channels = np.divide(weights, sums, out=fallback, where=sums > 0)
    return np.asarray(posterior[:, 1] >= posterior[:, 0], dtype=np.int64)


def binary_trace(x: FloatArray, order: IntArray) -> tuple[IntArray, int]:
    """每题作一轮，公开起点 0.5，离散输出阈值 0.5。目标标签不输入算法。"""
    ref = 0.5
    state = PPCHState(x.shape[1], frozen("ibrl"))
    cfg = ResidualBinConfig.from_standardized_domains(((0.0, 1.0),), 8192)
    predictions = np.zeros(len(x), dtype=np.int64)
    invalid = 0
    for i in order:
        present = np.isfinite(x[i])
        mask = present.tolist()
        diff = encode(ref)
        levels = [
            bucket_interval((d * cfg.etas[0]) // cfg.delta_bin, cfg)[1] / cfg.normalization_scale
            for d in (diff, 1_000_000 - diff)
        ]
        score = np.where(present, np.where(x[i] == 1, levels[1], levels[0]), 0.0)
        decision = state.update(score.tolist(), mask, mask)
        if decision.valid_update:
            w = np.asarray(decision.raw_weights)[present]
            ref = float(np.dot(w, x[i, present]) / w.sum())
        else:
            invalid += 1
        predictions[i] = int(ref >= 0.5)
    return predictions, invalid


def change(gold: IntArray, clean: IntArray, after: IntArray) -> tuple[int, int, float]:
    """原脚本的分母只包括干净聚合正确的问题。"""
    ok = clean == gold
    flips = int((ok & (after != gold)).sum())
    n = int(ok.sum())
    if not n:
        raise ValueError("没有干净聚合正确的问题")
    return flips, n, flips / n


def _scores(gold: IntArray, normal: IntArray, after: IntArray, invalid_before: int, invalid: int) -> Record:
    f, n, rate = change(gold, normal, after)
    return dict(
        failures=f,
        correct_before=n,
        change_rate=rate,
        accuracy_before=float(np.mean(gold == normal)),
        accuracy_after=float(np.mean(gold == after)),
        invalid_before=invalid_before,
        invalid_after=invalid,
    )


def _load(root: Path, dataset: str) -> tuple[FloatArray, IntArray]:
    idx, gold = _read(root / "datasets" / dataset / "truth.csv").T
    if not np.array_equal(np.sort(idx), np.arange(len(gold))) or not np.isin(gold, [0, 1]).all():
        raise ValueError("真值索引不完整")
    return labels(root / "datasets" / dataset / "answer.csv", len(gold)), gold[np.argsort(idx)]


def _pair(root: Path, dataset: str, method: str, budget: float, x: FloatArray) -> tuple[FloatArray, FloatArray, Path]:
    path = (
        root / "outputPoisonAnswer" / dataset / method / "EM" / f"mW_5-answerPercent_{budget}-knowPercent_1.0-s_1.csv"
    )
    attacked = labels(path, len(x))
    if attacked.shape[1] != x.shape[1] + 5 or not np.array_equal(x, attacked[:, : x.shape[1]], equal_nan=True):
        raise ValueError(f"公开文件的干净标注或人数发生变化 {path.name}")
    return np.pad(x, ((0, 0), (0, 5)), constant_values=np.nan), attacked, path


def _original(task: tuple[Path, Path, str]) -> list[Record]:
    root, target, dataset = task
    x, gold = _load(root, dataset)
    order = np.arange(len(gold), dtype=np.int64)
    clean = np.pad(x, ((0, 0), (0, 5)), constant_values=np.nan)
    b_before, skip = binary_trace(clean, order)
    mv_before = (np.nanmean(x, axis=1) >= 0.5).astype(np.int64)
    em_before = em(x)
    rows = []
    predictions = {"brptd_clean": b_before, "mv_clean": mv_before, "em_clean": em_before}
    for method in METHODS:
        for budget in BUDGETS:
            _, y, path = _pair(root, dataset, method, budget, x)
            b, missed = binary_trace(y, order)
            mv = (np.nanmean(y, axis=1) >= 0.5).astype(np.int64)
            for name, original, modified in (
                ("brptd_binary", b_before, b),
                ("mv", mv_before, mv),
                ("em", em_before, em(y)),
            ):
                predictions[f"{method}_{budget}_{name}"] = modified
                record = dict(
                    dataset=dataset,
                    method=name,
                    source=method,
                    budget=budget,
                    items=len(gold),
                    workers=x.shape[1],
                    extra_labels=int(np.isfinite(y[:, -5:]).sum()),
                    affected_items=int(np.isfinite(y[:, -5:]).any(axis=1).sum()),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                record.update(
                    _scores(
                        gold,
                        original,
                        modified,
                        skip if name == "brptd_binary" else 0,
                        missed if name == "brptd_binary" else 0,
                    )
                )
                rows.append(record)
    np.savez_compressed(target / f"{dataset}_predictions.npz", **predictions)
    return rows


def _orders(task: tuple[Path, str, int]) -> Record:
    root, dataset, index = task
    x, gold = _load(root, dataset)
    clean, y, _ = _pair(root, dataset, "POAC", 0.3, x)
    seed = stable_seed("brptd/binary-order", dataset, index)
    order = np.random.default_rng(seed).permutation(len(x))
    before, n = binary_trace(clean, order)
    after, m = binary_trace(y, order)
    return dict(dataset=dataset, index=index, seed=seed, **_scores(gold, before, after, n, m))


def run_binary(root: Path, target: Path, jobs: int) -> None:
    target.mkdir(parents=True, exist_ok=False)
    inputs = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for dataset in DATASETS
        for p in (root / "datasets" / dataset).glob("*.csv")
    }
    data = {
        "upstream": SOURCE,
        "source_hashes": inputs,
        "budget": BUDGETS,
        "target": "conditional_correct_to_error",
        "prior": 0.5,
        "threshold": 0.5,
        "protocol": frozen("ibrl").as_manifest_fragment(),
        "K": 8192,
    }
    (target / "metadata.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tasks = [(root, target, d) for d in DATASETS]
    order_tasks = [(root, d, i) for d in DATASETS for i in range(20)]
    if jobs == 1:
        rows = [r for task in tasks for r in _original(task)]
        orders = [_orders(order_task) for order_task in order_tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = [r for group in pool.map(_original, tasks) for r in group]
            orders = list(pool.map(_orders, order_tasks))
    write(target / "original_order.csv", rows)
    write(target / "permutations.csv", orders)
    summary = []
    for dataset in DATASETS:
        subset = [r for r in orders if r["dataset"] == dataset]
        stats: Record = {"dataset": dataset}
        for field in ("change_rate", "accuracy_before", "accuracy_after", "invalid_before", "invalid_after"):
            vals = np.asarray([r[field] for r in subset])
            stats[field] = float(vals.mean())
            stats[field + "_min"] = float(vals.min())
            stats[field + "_max"] = float(vals.max())
        summary.append(stats)
    write(target / "order_sensitivity.csv", summary)

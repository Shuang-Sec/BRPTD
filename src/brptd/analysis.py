"""独立复算数值归档，生成逐块结果、按折配对区间、验证贡献和局部条件诊断。"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

Doc = dict[str, Any]
FULL = "C1H1S1"


@lru_cache(maxsize=8)
def draws(n: int) -> npt.NDArray[np.int64]:
    if n <= 5:
        return np.array(list(itertools.product(range(n), repeat=n)), dtype=np.int64)
    return np.random.default_rng(20261212).integers(0, n, (10000, n), dtype=np.int64)


def interval(values: npt.ArrayLike, folds: npt.ArrayLike) -> tuple[float, float, float]:
    """等大小时间折整簇穷举。股票按标的抽样，所有方案在同一抽样上配对。"""
    v = np.asarray(values, dtype=float)
    ids = np.asarray(folds)
    if v.ndim != 1 or v.shape != ids.shape or not len(v) or not np.isfinite(v).all():
        raise ValueError("配对样本不完整")
    unique, counts = np.unique(ids, return_counts=True)
    if counts.min() != counts.max():
        raise ValueError("折大小必须相同")
    clusters = np.array([v[ids == k].mean() for k in unique]) if len(unique) > 1 else v
    lo, hi = np.percentile(clusters[draws(len(clusters))].mean(axis=1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def load_archive(folder: Path) -> Iterator[Doc]:
    hashes = json.loads((folder / "sha256.json").read_bytes())
    if set(hashes) != {p.name for p in folder.glob("*.json.gz")}:
        raise ValueError("文件集合与摘要表不一致")
    for name, sha in sorted(hashes.items()):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"SHA-256 失败 {name}")
        yield json.loads(gzip.decompress(data))


def avg(vals: Sequence[float]) -> float | None:
    return math.fsum(vals) / len(vals) if len(vals) else None


def audit_rounds(rows: Sequence[Doc]) -> Doc:
    """按块报告真实到报分母和互斥零权路径，条件不成立的轮次不当作零误差。"""
    out: Doc = {}
    for k in ("h", "b"):
        for r in rows:
            if r[k + "_verified"] != sum(r[k + "_" + x] for x in ("positive", "cook", "hampel_zero", "history_zero")):
                raise ValueError("筛除分解不守恒")
        total = sum(r[k + "_arrived"] for r in rows)
        out[k + "_arrived"] = total
        for col in ("positive", "cook", "hampel_zero", "partial", "history_zero", "false", "verified"):
            out[f"{k}_{col}_rate"] = sum(r[k + "_" + col] for r in rows) / total if total else None
        out[k + "_zero_rate"] = 1 - out[k + "_positive_rate"] if total else None
    for k in ("mu", "eb", "h_weight", "b_weight", "no_honest"):
        out[k] = avg([r[k] for r in rows if r[k] is not None])
    eligible = [r for r in rows if r["mu_bound"] is not None]
    strict = [r for r in eligible if r["same_prior"] > 0]
    if any(r["mu"] > r["mu_bound"] + 1e-10 or r["eb"] > r["eb_bound"] + 1e-10 for r in eligible):
        raise ValueError("条件界复核失败")
    out.update(
        bound_available=len(eligible) / len(rows),
        eligible_rounds=len(eligible),
        tighter_same_prior=avg([float(r["eb_bound"] < r["same_prior"] - 1e-10) for r in strict]),
        tighter_actual=avg([float(r["eb_bound"] < r["generic"] - 1e-10) for r in strict]),
        cap_ratio=avg([r["eb_bound"] / r["same_prior"] for r in strict]),
        mu_cap=avg([r["mu_bound"] for r in eligible]),
        eb_cap=avg([r["eb_bound"] for r in eligible]),
    )
    return out


def write(path: Path, rows: list[Doc]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        sink = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        sink.writeheader()
        sink.writerows(rows)


def consolidate(rows: list[Doc], keys: tuple[str, ...], paired: tuple[str, ...]) -> list[Doc]:
    groups: dict[tuple[Any, ...], list[Doc]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary: list[Doc] = []
    for key, data in sorted(groups.items()):
        if len(data) != 20 or len({r["trial"] for r in data}) != 20:
            raise ValueError("需要 20 个不同块")
        out = dict(zip(keys, key, strict=True))
        out["blocks"] = len(data)
        folds = [r["fold"] for r in data]
        for name in data[0]:
            if name in (*keys, "trial", "fold", "block", "reports_sha256"):
                continue
            values = [r[name] for r in data if r[name] is not None]
            out[name] = avg(values)
            if len(values) == len(data) and name in paired:
                _, out[name + "_lo"], out[name + "_hi"] = interval(values, folds)
        summary.append(out)
    return summary


def data_rows(d: Doc, suite: str) -> tuple[list[Doc], Doc]:
    truth = np.array(d["truth"])
    trial = {
        k: d[k] for k in ("dataset", "trial", "fold", "block", "n", "n_bad", "m", "t", "delta", "max", "reports_sha256")
    }
    trial.update(d["case"], suite=suite)
    methods = d["methods"]
    rows = []
    burst = 5 if d["case"]["attack"].startswith("cibp_") else 0
    if len(methods) != (27 if burst else 23) or methods["unchecked"]["estimates"] != methods[FULL]["estimates"]:
        raise ValueError("方法缺失或一致分箱开关改变结果")
    for name, y in methods.items():
        errors = np.linalg.norm(np.asarray(y["estimates"]) - truth, axis=1)
        crse = float(np.linalg.norm(errors))
        if not np.allclose(errors, y["errors"], rtol=1e-12, atol=1e-12) or not math.isclose(
            crse, y["crse"], abs_tol=1e-12
        ):
            raise ValueError("估计与逐轮误差不一致")
        if burst and not math.isclose(float(np.linalg.norm(errors[burst:])), y["burst_crse"], abs_tol=1e-12):
            raise ValueError("爆发段误差不一致")
        row = dict(
            trial,
            method=name,
            crse=crse,
            rmse=y["rmse"],
            invalid=1 - sum(y["valid"]) / len(errors),
            burst=y["burst_crse"],
            difference=crse - methods[FULL]["crse"],
            burst_difference=y["burst_crse"] - methods[FULL]["burst_crse"] if burst else None,
        )
        if "rounds" in y:
            row.update(audit_rounds(y["rounds"]))
            if burst:
                row.update({"burst_" + k: v for k, v in audit_rounds(y["rounds"][burst:]).items()})
        rows.append(row)
    f = {k: v["crse"] for k, v in methods.items()}
    effects = dict(
        trial,
        cook=f["C0H1S1"] - f[FULL],
        hampel=f["C1H0S1"] - f[FULL],
        sliding=f["C1H1S0"] - f[FULL],
        all_memory=f["no_memory"] - f[FULL],
        interaction=f[FULL] - f["C0H1S1"] - f["C1H0S1"] + f["C0H0S1"],
        bin_loss=f[FULL] - f["exact"],
        valid_verification=f["unchecked"] - f[FULL],
        false_verification=None,
        false_verification_mean=None,
        burst_false_verification=None,
    )
    if burst:
        effects.update(
            false_verification=f["accept_false"] - f["reject_false"],
            false_verification_mean=f["accept_false_mean"] - f["reject_false_mean"],
            burst_false_verification=methods["accept_false"]["burst_crse"] - methods["reject_false"]["burst_crse"],
        )
    return rows, effects


def matrix(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=True, parents=True)
    trials = []
    effects = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        suite, dataset = folder.name.split("-")
        for doc in load_archive(folder):
            if doc["dataset"] != dataset:
                raise ValueError("目录与数据集不符")
            rows, effect = data_rows(doc, suite)
            trials.extend(rows)
            effects.append(effect)
        print(folder.name, len(effects), flush=True)
    if len(effects) != 1700:
        raise ValueError("矩阵未跑全")
    keys = ("dataset", "suite", "attack", "pct")
    write(out / "trials.csv", trials)
    write(out / "effects.csv", effects)
    write(
        out / "methods.csv",
        consolidate(
            trials,
            (*keys, "method"),
            ("crse", "rmse", "burst", "difference", "burst_difference", "h_zero_rate", "mu", "bound_available"),
        ),
    )
    write(out / "contrasts.csv", consolidate(effects, keys, tuple(list(effects[0])[list(effects[0]).index("cook") :])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    matrix(args.root, args.out)

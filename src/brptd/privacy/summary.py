"""对子组内配对块计算时间折聚类区间，只用开发集筛选候选箱数。"""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .replay import Record
from .run import RATIOS, save

# 四个时间折作为整簇。穷举所有有放回重采样，无蒙特卡洛误差。
DRAW = np.array(list(product(range(4), repeat=4)))
KEY = ("dataset", "split", "nominal_ratio", "dimensions", "K", "side")


def _curve(data: list[Record]) -> list[Record]:
    groups: dict[tuple[str, ...], dict[int, Record]] = defaultdict(dict)
    for row in data:
        key = tuple(str(row[k]) for k in KEY)
        trial = int(row["trial"])
        if trial in groups[key]:
            raise ValueError("重复的配对块")
        groups[key][trial] = row
    result = []
    metrics = [name for name in data[0] if name not in (*KEY, "trial")]
    for key, rows in sorted(groups.items()):
        if len(rows) != 20 or sorted(rows) != list(range(min(rows), min(rows) + 20)):
            raise ValueError("配对时间块不完整")
        matrix = np.asarray([[float(rows[i][m]) for m in metrics] for i in sorted(rows)])
        means = matrix.mean(axis=0)
        clusters = matrix.reshape(4, 5, len(metrics)).mean(axis=1)
        ci = np.quantile(clusters[DRAW].mean(axis=1), [0.025, 0.975], axis=0)
        curve: Record = dict(zip(KEY, key, strict=True))
        for j, name in enumerate(metrics):
            curve[name] = float(means[j])
            curve[name + "_lo"] = float(ci[0, j])
            curve[name + "_hi"] = float(ci[1, j])
        result.append(curve)
    return result


def summarize(data: list[Record], target: Path) -> list[Record]:
    curve = _curve(data)
    save(target / "curve.csv", curve)
    dev = [r for r in curve if r["split"] == "dev" and int(r["K"]) > 0]
    selected: list[Record] = []
    screen: list[Record] = []
    for m, side in sorted({(int(r["dimensions"]), str(r["side"])) for r in dev}):
        for rate in ("two_guess_rate", "static_last_two_guess_rate"):
            choice = None
            for k in sorted({int(row["K"]) for row in dev}):
                subset = [r for r in dev if int(r["dimensions"]) == m and r["side"] == side and int(r["K"]) == k]
                if sorted(float(r["nominal_ratio"]) for r in subset) != list(RATIOS):
                    raise ValueError("开发集情景缺失，不能配对")
                utility = max(float(r["crse_ratio_hi"]) for r in subset)
                risk = max(float(r[rate + "_hi"]) for r in subset)
                valid = all(float(r["invalid"]) == 0 for r in subset)
                feasible = valid and utility <= 1.05 and risk <= 0.10
                prefix: Record = dict(dataset=dev[0]["dataset"], dimensions=m, side=side, criterion=rate)
                screen.append(
                    dict(
                        prefix,
                        K=k,
                        crse_ratio_limit=1.05,
                        risk_limit=0.10,
                        dev_max_ratio_hi=utility,
                        dev_max_risk_hi=risk,
                        no_invalid=int(valid),
                        feasible=int(feasible),
                    )
                )
                if choice is None and feasible:
                    choice = k
            selected.append(dict(prefix, selected_K=choice if choice is not None else "none"))
    save(target / "screen.csv", screen)
    save(target / "selection.csv", selected)
    return selected


def summarize_file(target: Path) -> list[Record]:
    with (target / "trials.csv").open(encoding="utf-8", newline="") as source:
        rows: list[Record] = [dict(row) for row in csv.DictReader(source)]
    return summarize(rows, target)

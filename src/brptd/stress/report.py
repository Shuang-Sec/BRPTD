"""只用标准库复核逐轮明细并合并 4 折、每折 5 个块的结果。"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from itertools import islice
from pathlib import Path
from statistics import mean, median

Record = dict[str, str]
KEYS = ("dataset", "study", "noise", "scenario", "bad", "shift", "layout", "method")
COUNTS = ("h_arrived", "h_verified", "h_cook", "h_hampel_zero", "h_partial", "h_history_zero", "h_positive")
RATES = ("reject_rate", "cook_rate", "hampel_zero_rate", "partial_rate", "history_zero_rate", "excluded_rate")


@lru_cache(maxsize=2)
def _draws(n: int) -> list[list[int]]:
    rng = random.Random(20260901)
    return [[5 * (i // 5) + rng.randrange(5) for i in range(20)] for _ in range(n)]


def paired_interval(values: list[float], repeats: int) -> tuple[float, float]:
    """同一数据集分折有放回抽取配对块，返回经验最近秩百分位。"""
    if len(values) != 20:
        raise ValueError("每个比较须保留 4 折各 5 块")
    ordered = sorted(sum(map(values.__getitem__, draw)) / 20 for draw in _draws(repeats))
    return ordered[math.ceil(0.025 * repeats) - 1], ordered[math.ceil(0.975 * repeats) - 1]


def check_record(summary: Record, errors: list[float], valid: list[int]) -> None:
    """从轮误差独立重算 cRSE、事件后 cRSE 和三轮连续确认时间。"""
    start = int(summary["start"]) - 1
    threshold = float(summary["threshold"])
    dim = int(summary["m"])
    streak = 0
    confirmation = ""
    for index in range(start, len(errors)):
        streak = streak + 1 if valid[index] and errors[index] < threshold else 0
        if streak == 3:
            confirmation = str(index - start + 1)
            break
    if confirmation != summary["confirmation"] or sum(valid) != int(summary["valid"]):
        raise ValueError("恢复时间或有效轮数量不一致")
    for key, offset in (("crse", 0), ("post_crse", start)):
        measured = math.sqrt(dim * sum(x * x for x in errors[offset:]))
        if not math.isclose(measured, float(summary[key]), rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("逐轮重算误差不一致")


def _check_fractions(row: Record, counts: list[float]) -> None:
    a, v, c, z, p, h, positive = counts
    if v - c - z - h != positive or p > v - c - z or a < v:
        raise ValueError("到报、筛除和贡献计数不守恒")
    pairs = ((a - v, a), (c, v), (z, v - c), (p, v - c), (h, v - c - z), (a - positive, a))
    for key, (num, den) in zip(RATES, pairs, strict=True):
        if (den == 0 and row[key]) or (den and not math.isclose(num / den, float(row[key]), abs_tol=1e-12)):
            raise ValueError(f"条件分母不一致 {key}")


def _verify(path: Path) -> list[Record]:
    with path.open(encoding="utf-8", newline="") as totals:
        rows = list(csv.DictReader(totals))
    if len(rows) != 392:
        raise ValueError("每块须包含 49 个条件和 8 个方法")
    with gzip.open(path.with_suffix(".csv.gz"), mode="rt", encoding="utf-8", newline="") as source:
        detail = csv.reader(source)
        header = next(detail)
        keys = header[:11]
        if header[11:14] != ["t", "error", "valid"] or tuple(header[14:21]) != COUNTS:
            raise ValueError("逐轮字段不一致")
        for total in rows:
            key = [total[f] for f in keys]
            records = list(islice(detail, 100))
            if len(records) != 100 or any(r[:11] != key or int(r[11]) != t for t, r in enumerate(records, 1)):
                raise ValueError("明细缺轮或分组不一致")
            check_record(total, [float(r[12]) for r in records], [int(r[13]) for r in records])
            if total["h_arrived"]:
                counts = [sum(float(r[i]) for r in records) for i in range(14, 21)]
                if counts != [float(total[name]) for name in COUNTS]:
                    raise ValueError("逐轮报告计数不符")
                _check_fractions(total, counts)
        if next(detail, None) is not None:
            raise ValueError("存在额外轮次")
    return rows


def report(raw: Path, output: Path, repeats: int = 10000) -> None:
    blocks = json.loads((raw / "blocks.json").read_text(encoding="utf-8"))
    if len(blocks) != 40:
        raise ValueError("需要 40 个时间块")
    groups: dict[tuple[str, ...], list[Record]] = defaultdict(list)
    seen: dict[str, set[int]] = defaultdict(set)
    for item in blocks:
        dataset = item["dataset"]
        size = 100
        slots = set(range(item["start_index"], item["start_index"] + size))
        if slots & seen[dataset] or item["calibration_n"] != 495:
            raise ValueError("时间块重叠或训练校准数量不一致")
        seen[dataset].update(slots)
        if item["interval"]["training"]["time_end"] >= item["interval"]["block"]["time_start"]:
            raise ValueError("校准期越界")
        for row in _verify(raw / f"{dataset}-{item['trial']}.csv"):
            if any(str(item[k]) != row[k] for k in ("dataset", "trial", "fold", "block", "threshold")):
                raise ValueError("结果和输入块不对应")
            groups[tuple(row[k] for k in KEYS)].append(row)
    if len(groups) != 784:
        raise ValueError("预期每个数据集各 392 组")
    output.mkdir(parents=True, exist_ok=True)
    fields = (
        "crse",
        "rmse",
        "post_crse",
        "peak",
        "excess",
        "valid_rate",
        "h_weight",
        "mu",
        "std_before",
        "std_after",
        "prior_clipping",
        "truth_clipping",
        "prior_error",
        *RATES,
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                *KEYS,
                "blocks",
                "failed",
                "median_confirmation_success",
                *fields,
                "honest_clipped_fraction",
                *COUNTS,
                "delta_crse_vs_full",
                "ci_low",
                "ci_high",
            )
        )
        for key, rows in sorted(groups.items()):
            if [(int(r["fold"]), int(r["block"])) for r in rows] != [divmod(i, 5) for i in range(20)]:
                raise ValueError("时间块缺失或乱序")
            reference = groups[(*key[:-1], "full")]
            diffs = [float(x["crse"]) - float(y["crse"]) for x, y in zip(rows, reference, strict=True)]
            ci = paired_interval(diffs, repeats) if any(diffs) else (0.0, 0.0)
            confirmations = [int(r["confirmation"]) for r in rows if r["confirmation"]]
            values = [[float(r[name]) for r in rows if r[name]] for name in fields]
            totals = [sum(float(r[name]) for r in rows) if rows[0][name] else None for name in COUNTS]
            clipped = sum(int(r["honest_clipped"]) for r in rows) / sum(int(r["honest_values"]) for r in rows)
            writer.writerow(
                (
                    *key,
                    len(rows),
                    len(rows) - len(confirmations),
                    median(confirmations) if confirmations else None,
                    *(mean(v) if v else None for v in values),
                    clipped,
                    *totals,
                    mean(diffs),
                    *ci,
                )
            )
    print(f"通过 {len(blocks)} 个时间块、{len(groups)} 组条件与方法、{sum(map(len, groups.values()))} 条配对轨迹的核对")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.raw, args.output)


if __name__ == "__main__":
    main()

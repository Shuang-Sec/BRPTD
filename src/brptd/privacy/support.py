"""在公开定点网格上精确计算单个目标坐标的可行集合。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeAlias

Segment: TypeAlias = tuple[int, int]
Support: TypeAlias = tuple[Segment, ...]


def _merge(parts: Iterable[Segment]) -> Support:
    merged: list[Segment] = []
    for left, right in sorted(parts):
        if left > right:
            continue
        if merged and left <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(merged[-1][1], right)
        else:
            merged.append((left, right))
    return tuple(merged)


def size(parts: Support) -> int:
    return sum(right - left + 1 for left, right in parts)


def project(
    domain: Segment,
    center: int,
    band: Segment,
    eta: int,
    known: int = 0,
    capacity: int = 0,
) -> Support:
    """等系数坐标投影。已知贡献与未知容量用测量整数单位，band 用残差整数单位。"""
    left, right = domain
    lo, hi = band
    if eta <= 0 or min(lo, known, capacity) < 0 or hi < lo or not left <= center <= right:
        raise ValueError("公开域、距离区间或系数不合法")
    # 各未知维度的距离可取 0 到其容量之间的任一整数，故总和也没有间隙。
    lower = (lo + eta - 1) // eta
    if lower > hi // eta:
        return ()
    low = max(0, lower - known - capacity)
    high = hi // eta - known
    return _merge(
        (
            (max(left, center - high), min(right, center - low)),
            (max(left, center + low), min(right, center + high)),
        )
    )


def reachable(previous: Support, current: Support, budget: int) -> Support:
    """只使用前缀。budget=0 对应完全静态。不可行历史不悄悄重置。"""
    if budget < 0:
        raise ValueError("变化上限不能为负")
    return _merge(
        (max(left - budget, start), min(right + budget, end)) for left, right in previous for start, end in current
    )


def guesses(parts: Support, tolerance: int) -> int:
    """每次允许绝对误差 tolerance，覆盖全部可行值所需的最少猜测数。"""
    if tolerance < 0:
        raise ValueError("容差不能为负")
    width = 2 * tolerance + 1
    count = 0
    # 每次把区间左边界放在尚未覆盖的最左点，其右端点不劣于任何其他选择。
    cursor = parts[0][0] if parts else 0
    for left, right in parts:
        start = max(left, cursor)
        if right >= start:
            additional = (right - start) // width + 1
            count += additional
            cursor = start + additional * width
    return count

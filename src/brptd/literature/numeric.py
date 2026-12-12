"""按 Huang 等（GLOBECOM 2019）算法 1、2 和式 (3b) 构造配对数值对照。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brptd.experiments.round_core import BoolArray, FloatArray, IntArray

MAX_INNER = 150
MAX_OUTER = 16384
TOL = 1e-7


@dataclass
class NumericalReplay:
    values: FloatArray
    shift: FloatArray
    iterations: IntArray
    unfinished: BoolArray
    inner_limit: BoolArray


def _batch(values: FloatArray, mask: BoolArray) -> tuple[FloatArray, FloatArray, IntArray]:
    """矩阵化后各轮仍独立求解，缺席位置不参与距离和权重分母。"""
    if not np.all(mask.any(axis=1)):
        raise ValueError("必须有诚实到报")
    w = mask.astype(float)
    mu = np.zeros((len(values), values.shape[2]))
    steps = np.zeros(len(values), dtype=np.int64)
    for i in range(1, MAX_INNER + 1):
        pos = np.flatnonzero(steps == 0)
        x = values[pos]
        new = np.einsum("ij,ijk->ik", w[pos], x) / w[pos].sum(axis=1, keepdims=True)
        d = x - new[:, None, :]
        costs = np.maximum(np.einsum("ijk,ijk->ij", d, d), 1e-12) * mask[pos]
        ratios = costs.sum(axis=1, keepdims=True) / np.maximum(costs, 1e-12)
        w[pos] = np.where(mask[pos], np.log(ratios), 0.0)
        # 单一到场者的 log(1) 为零，直接使用唯一报告。
        single = mask[pos].sum(axis=1) == 1
        w[pos[single]] = mask[pos[single]]
        if i > 1:
            done = np.max(np.abs(new - mu[pos]), axis=1) < TOL
            steps[pos[done]] = i
        mu[pos] = new
        if steps.all():
            break
    return mu, w, steps


def crh(values: FloatArray) -> tuple[FloatArray, FloatArray, int]:
    """单轮等初权 CRH；步数 0 表示达到迭代上限。"""
    center, weights, steps = _batch(values[None], np.ones((1, len(values)), dtype=bool))
    return center[0], weights[0], int(steps[0])


def huang(values: FloatArray, present: BoolArray, bad: BoolArray, *, seed: int) -> NumericalReplay:
    """每轮将对象序列映射为同一时刻的特征向量。固定输入，不访问真实标签。"""
    good = present & ~bad
    altered = present & bad
    x = np.where(present[:, :, None], values, 0.0)
    clean, _, steps = _batch(x, good)
    limit = steps == 0
    low = np.where(good[:, :, None], x, np.inf).min(axis=1)
    high = np.where(good[:, :, None], x, -np.inf).max(axis=1)
    rng = np.random.default_rng(seed)
    x = np.where(altered[:, :, None], rng.uniform(low[:, None], high[:, None], size=x.shape), x)
    active = np.asarray(altered.any(axis=1), dtype=np.bool_)
    iterations = np.zeros(len(x), dtype=np.int64)
    for i in range(1, MAX_OUTER + 1):
        if not active.any():
            break
        pos = np.flatnonzero(active)
        current, w, steps = _batch(x[pos], present[pos])
        limit[pos] |= steps == 0
        increment = 2 * (current - clean[pos])[:, None, :] * (w / w.sum(axis=1, keepdims=True))[:, :, None]
        updated = np.clip(x[pos] + increment, low[pos, None], high[pos, None])
        new = np.where(altered[pos, :, None], updated, x[pos])
        done = np.max(np.abs(new - x[pos]), axis=(1, 2)) < TOL
        active[pos[done]] = False
        iterations[pos] = i
        x[pos] = new
    final, _, steps = _batch(x, present)
    x[~present] = np.nan
    return NumericalReplay(x, final - clean, iterations, active, limit | (steps == 0))

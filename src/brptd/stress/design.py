"""统一裁剪、身份分组、误筛分母和恢复条件。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from brptd.evaluation.replay import Panel
from brptd.experiments.round_core import BoolArray, FloatArray, IntArray
from brptd.numeric import ResidualBinConfig
from brptd.simulation import BaseScenario

NOISES = ("gaussian", "student3", "laplace")
COUNTS = ("h_arrived", "h_verified", "h_cook", "h_hampel_zero", "h_partial", "h_history_zero", "h_positive")


def groups(order: tuple[int, ...], layout: str) -> IntArray:
    """保持三个节点容量不变，重排同一身份前缀的分布。"""
    if layout == "single":
        return np.zeros(len(order), dtype=np.int64)
    labels = np.arange(len(order), dtype=np.int64) % 3
    result = np.empty_like(labels)
    result[list(order)] = np.sort(labels) if layout == "concentrated" else labels
    return result


def noise(kind: str, seed: int, sigma: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """截断前方差为 sigma²。不同分布按块共用随机种子。"""
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return np.asarray(rng.normal(0.0, sigma, size=shape))
    if kind == "student3":
        return np.asarray(rng.standard_t(3, size=shape) * (sigma / np.sqrt(3)))
    if kind == "laplace":
        return np.asarray(rng.laplace(0.0, sigma / np.sqrt(2), size=shape))
    raise ValueError("未知诚实噪声")


def recovery(errors: FloatArray, valid: BoolArray, start: int, threshold: float) -> dict[str, float | None]:
    """从事件首轮开始计数。首次三轮连中取首轮为恢复起点、第三轮为确认轮。"""
    window = errors[start:]
    below = (window < threshold) & valid[start:]
    runs = np.flatnonzero(below[:-2] & below[1:-1] & below[2:])
    return {
        "recovery_start": int(runs[0]) + 1 if runs.size else None,
        "confirmation": int(runs[0]) + 3 if runs.size else None,
        "failed": int(not runs.size),
        "peak": float(window.max()),
        "excess": float(np.maximum(window - threshold, 0).sum()),
    }


def diagnostics(counts: Mapping[str, float | None]) -> dict[str, float | None]:
    """仅以对应阶段有资格的诚实报告为分母，空分母保留缺失值。"""
    arrived, verified, cook, zero, partial, history, positive = (float(counts[k] or 0) for k in COUNTS)
    survivors = verified - cook
    pos_h = survivors - zero
    if pos_h != positive + history:
        raise ArithmeticError("诚实报告数量不守恒")
    return {
        "reject_rate": (arrived - verified) / arrived if arrived else None,
        "cook_rate": cook / verified if verified else None,
        "hampel_zero_rate": zero / survivors if survivors else None,
        "partial_rate": partial / survivors if survivors else None,
        "history_zero_rate": history / pos_h if pos_h else None,
        "excluded_rate": (arrived - positive) / arrived if arrived else None,
    }


@dataclass
class Trial:
    panel: Panel
    truth: FloatArray
    bad: BoolArray
    initial: FloatArray
    start: int
    stats: dict[str, float]


def simulate(base: BaseScenario, kind: str, condition: str, count: int, shift: int = 0) -> Trial:
    """在同一面板、出席掩码和外生随机流上替换处理条件。"""
    bad = base.malicious_mask(count)
    lo, hi = np.asarray(base.standardized_domains).T
    truth = base.truth.copy()
    initial = np.zeros(base.dimension)
    eps = noise(kind, base.seeds.honest_noise_seed, base.sigma_h, base.honest_reports.shape)
    raw = truth[:, None, :] + eps
    start = 0
    if condition in ("bias", "staged", "initial"):
        if condition == "initial":
            initial[:] = shift
        start = 5 if condition == "staged" else 0
        malicious = np.random.default_rng(base.attack_seed("bias")).normal(0.0, base.sigma_m, size=raw.shape)
        raw[start:, bad] = truth[start:, None, :] + 1.8 + malicious[start:, bad]
    elif condition in ("step", "hold", "attack_only"):
        start = 40
        if condition == "attack_only":
            raw[start:, bad] += shift
        else:
            truth[start:] += shift
            raw[start:, ~bad] += shift
    elif condition != "clean":
        raise ValueError("未知压力条件")
    clipped_truth = np.clip(truth, lo, hi)
    clipped_initial = np.clip(initial, lo, hi)
    # 保留原始无噪声轨迹和裁剪后轨迹之间的差异，用于量化边界效应。
    present = base.present
    honest = present & ~bad
    reports = np.clip(raw, lo, hi)
    reports[~present] = np.nan
    pre = (eps[honest] / base.sigma_h).ravel()
    post = ((reports - clipped_truth[:, None, :])[honest] / base.sigma_h).ravel()
    stats = {
        "prior_clipping": float(np.mean(initial != clipped_initial)),
        "truth_clipping": float(np.mean(truth[start:] != clipped_truth[start:])),
        "prior_error": float(np.linalg.norm(clipped_initial - clipped_truth[0]) / np.sqrt(base.dimension)),
        "honest_clipped": int(np.count_nonzero(raw[honest] != reports[honest])),
        "honest_values": int(pre.size),
        "std_before": float(pre.std()),
        "std_after": float(post.std()),
        "malicious_clipped": int(np.count_nonzero(reports[present & bad] != raw[present & bad])),
        "malicious_values": int(np.count_nonzero(present & bad)) * base.dimension,
    }
    cfg = ResidualBinConfig.from_standardized_domains(base.standardized_domains, bin_count=8192)
    return Trial(Panel(reports, present, cfg), clipped_truth, bad, clipped_initial, start, stats)

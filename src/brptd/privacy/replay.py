"""独立重放各箱宽的公开估计路径，推断排除隐藏的评估标签。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

from brptd.experiments.round_core import compute_residual_scores, weighted_update
from brptd.numeric import ResidualBinConfig, bucket_interval, encode
from brptd.robustness import PPCHConfig, PPCHState
from brptd.simulation import build_cibp_scenario

from .inputs import Trial
from .support import Segment, Support, guesses, project, reachable, size

Sink: TypeAlias = Callable[[tuple[object, ...]], object]
Record: TypeAlias = dict[str, float | int | str]
KEYS = ("dataset", "split", "trial", "nominal_ratio", "dimensions", "K")
ROUND_FIELDS = (
    *KEYS,
    "round",
    "public_reference",
    "updated_estimate",
    "reference_truth",
    "valid",
    "present",
    "malicious_present",
    "round_squared_error",
)
REPORT_FIELDS = (
    *KEYS,
    "side",
    "round",
    "worker",
    "x",
    "reference",
    "residual_lo",
    "residual_hi",
    "other_known",
    "other_capacity",
    "candidates",
    "min_guesses",
    "prior",
    "prediction",
    "absolute_prior",
    "absolute_prediction",
    "fixed_x",
    "fixed_lo",
    "fixed_hi",
    "fixed_candidates",
    "gap",
    "dynamic_candidates",
    "dynamic_contains_x",
    "dynamic_empty",
    "drift_broken_prefix",
)


def protocol(dataset: str) -> PPCHConfig:
    return PPCHConfig(
        cook_k=4.5 if dataset == "ibrl" else 6.0, beta=1.25 if dataset == "ibrl" else 1.0, minimum_scale=0.35
    )


@dataclass
class Path:
    fixed: int
    static: Support
    dynamic: Support
    last_step: int
    previous: int
    broken: bool = False


def _interval(residual: int, config: ResidualBinConfig, exact: bool) -> Segment:
    if exact:
        return residual, residual
    return bucket_interval(residual // config.delta_bin, config)


def _observation(
    path: Path,
    target: int,
    center: int,
    band: Segment,
    config: ResidualBinConfig,
    exact: bool,
    fixed_band: Segment,
    known: int,
    capacity: int,
    share: float,
    shift: int,
    prior_magnitude: int,
    step: int,
    drift: int,
    tolerance: int,
) -> tuple[tuple[object, ...], tuple[float, ...]]:
    domain, eta = config.domains[0], config.etas[0]
    current = project(domain, center, band, eta, known, capacity)
    count = size(current)
    if not any(left <= target <= right for left, right in current):
        raise ArithmeticError("投影不含真实值")
    needed = guesses(current, tolerance)
    # 静态探针只固定首坐标，其他坐标保持当期值，不参与估计。始终按其实际贡献生成标签。
    fixed_current = project(domain, center, fixed_band, eta, known, capacity)
    path.static = reachable(path.static, fixed_current, 0)
    if not any(left <= path.fixed <= right for left, right in path.static):
        raise ArithmeticError("静态探针被排除")
    gap = step - path.last_step
    path.broken |= abs(target - path.previous) > drift * gap
    path.dynamic = reachable(path.dynamic, current, drift * gap)
    path.last_step, path.previous = step, target
    dynamic_count = size(path.dynamic)
    contains = any(left <= target <= right for left, right in path.dynamic)
    if not contains and not path.broken:
        raise ArithmeticError("变化假设成立时真实值不可丢失")
    # 推断器只读取公开参考、分箱、同一训练摘要及显式给定的其他维度贡献。
    lower, upper = domain
    prior = min(upper, max(lower, center + shift))
    estimate = round(share * max(0, (band[0] + band[1]) / (2 * eta) - known))
    sign = 1 if shift >= 0 else -1
    prediction = min(upper, max(lower, center + sign * estimate))
    fixed_count = size(path.static)
    absolute = abs(target - center)
    raw = (
        target,
        center,
        *band,
        known,
        capacity,
        count,
        needed,
        prior,
        prediction,
        prior_magnitude,
        estimate,
        path.fixed,
        *fixed_band,
        fixed_count,
        gap,
        dynamic_count,
        int(contains),
        int(not path.dynamic),
        int(path.broken),
    )
    metrics = (
        count,
        needed <= 2,
        count == 1,
        count <= 2,
        absolute,
        abs(prior - target),
        abs(prediction - target),
        abs(prior - target) <= tolerance,
        abs(prediction - target) <= tolerance,
        abs(prior_magnitude - absolute),
        abs(estimate - absolute),
        dynamic_count,
        contains,
        not path.dynamic,
        path.broken,
        fixed_count,
        abs(prior - target) - abs(prediction - target),
        abs(prior_magnitude - absolute) - abs(estimate - absolute),
        absolute <= tolerance,
    )
    return raw, metrics


def _summary(observations: list[tuple[float, ...]], paths: dict[int, Path], factor: float, tolerance: int) -> Record:
    a = np.asarray(observations, dtype=np.float64)
    last = np.asarray([size(p.static) for p in paths.values()])
    eligible = a[:, 12] > 0
    return {
        "reports": len(observations),
        "workers": len(paths),
        "mean_candidates": float(a[:, 0].mean()),
        "median_candidates": float(np.median(a[:, 0])),
        "max_candidates": int(a[:, 0].max()),
        "two_guess_rate": float(a[:, 1].mean()),
        "unique_rate": float(a[:, 2].mean()),
        "at_most_two_rate": float(a[:, 3].mean()),
        "reference_mae": float(a[:, 4].mean()) * factor,
        "prior_mae": float(a[:, 5].mean()) * factor,
        "prediction_mae": float(a[:, 6].mean()) * factor,
        "prior_hit": float(a[:, 7].mean()),
        "prediction_hit": float(a[:, 8].mean()),
        "distance_prior_mae": float(a[:, 9].mean()) * factor,
        "distance_prediction_mae": float(a[:, 10].mean()) * factor,
        "dynamic_mean_with_truth": float(a[eligible, 11].mean()),
        "dynamic_contains_rate": float(a[:, 12].mean()),
        "dynamic_empty_rate": float(a[:, 13].mean()),
        "drift_broken_prefix_rate": float(a[:, 14].mean()),
        "static_mean_candidates": float(a[:, 15].mean()),
        "static_last_candidates": float(last.mean()),
        "static_last_unique_rate": float((last == 1).mean()),
        "static_last_two_guess_rate": float(np.mean([guesses(p.static, tolerance) <= 2 for p in paths.values()])),
        "mae_gain": float(a[:, 16].mean()) * factor,
        "distance_mae_gain": float(a[:, 17].mean()) * factor,
        "reference_hit": float(a[:, 18].mean()),
        "dynamic_gain_with_truth": float((a[eligible, 0] - a[eligible, 11]).mean()),
    }


def replay(
    trial: Trial,
    ratio: float,
    dimensions: int,
    bins: tuple[int, ...],
    reports_sink: Sink,
    rounds_sink: Sink,
) -> list[Record]:
    """共用报告、掩码和初值，评估只统计诚实且到场的报告。K=0 表示精确残差。"""
    base = trial.base
    count = int(ratio * base.worker_count + 0.5)
    if not bins or bins[0] != 0 or dimensions not in (1, base.dimension) or not 0 <= ratio < 1:
        raise ValueError("先计算精确残差，维度应为一或全部维度，比例应在 [0,1) 内")
    reports = (build_cibp_scenario(base, "cibp_bias", count).reports if ratio else trial.raw)[:, :, :dimensions]
    malicious = base.malicious_mask(count)
    side_cases = ("none", "others") if dimensions > 1 else ("none",)
    domains = base.standardized_domains[:dimensions]
    protocol_config = protocol(base.dataset)
    output = []
    exact_crse = 0.0
    for k in bins:
        config = ResidualBinConfig.from_standardized_domains(domains, k or 1)
        eta = config.etas[0]
        if len(set(config.etas)) != 1:
            raise ValueError("未知坐标距离和的精确投影需要等系数")
        keys = (base.dataset, trial.split, trial.trial, ratio, dimensions, k)
        state = PPCHState(base.worker_count, protocol_config)
        lower, upper = np.asarray(domains).T
        reference = np.clip(np.zeros(dimensions), lower, upper)
        observations: dict[str, list[tuple[float, ...]]] = {s: [] for s in side_cases}
        tracks: dict[str, dict[int, Path]] = {s: {} for s in side_cases}
        squared = 0.0
        invalid = 0
        seen_labels: set[int] = set()
        for t, (values, present) in enumerate(zip(reports, base.present, strict=True)):
            exact, proxy, labels = compute_residual_scores(values, present, reference, config)
            mask = present.tolist()
            decision = state.update((proxy if k else exact).tolist(), mask, mask)
            updated = weighted_update(values, present, decision.final_weights, reference)
            error = float(np.sum((updated - base.truth[t, :dimensions]) ** 2))
            squared += error
            invalid += int(not decision.valid_update)
            rounds_sink(
                (
                    *keys,
                    t + 1,
                    reference.tolist(),
                    updated.tolist(),
                    base.truth[t, :dimensions].tolist(),
                    int(decision.valid_update),
                    int(present.sum()),
                    int((present & malicious).sum()),
                    error,
                )
            )
            centers = tuple(encode(float(x)) for x in reference)
            capacity = sum(
                max(c - left, right - c) for c, (left, right) in zip(centers[1:], config.domains[1:], strict=True)
            )
            for idx in np.flatnonzero(present & ~malicious):
                worker = int(idx)
                readings = tuple(encode(float(x)) for x in values[worker])
                other = sum(abs(x - c) for x, c in zip(readings[1:], centers[1:], strict=True))
                residual = eta * (abs(readings[0] - centers[0]) + other)
                band = _interval(residual, config, k == 0)
                if not band[0] <= residual <= band[1] or (k and residual // config.delta_bin != labels[idx]):
                    raise ArithmeticError("泄漏区间与协议标签不一致")
                seen_labels.add(int(labels[idx]) if k else residual)
                for side in side_cases:
                    if worker not in tracks[side]:
                        whole = (config.domains[0],)
                        tracks[side][worker] = Path(readings[0], whole, whole, trial.time_steps[t], readings[0])
                    track = tracks[side][worker]
                    fixed_band = _interval(eta * (abs(track.fixed - centers[0]) + other), config, k == 0)
                    mags = trial.magnitude[worker, :dimensions]
                    raw, scores = _observation(
                        track,
                        readings[0],
                        centers[0],
                        band,
                        config,
                        k == 0,
                        fixed_band,
                        other if side == "others" else 0,
                        0 if side == "others" else capacity,
                        1.0 if side == "others" else float(mags[0] / mags.sum()),
                        encode(float(trial.signed[worker, 0])),
                        encode(float(mags[0])),
                        trial.time_steps[t],
                        trial.drift,
                        trial.tolerance,
                    )
                    reports_sink((*keys, side, t + 1, worker, *raw))
                    observations[side].append(scores)
            reference = updated
        if k == 0:
            exact_crse = squared**0.5
        if exact_crse <= 0:
            raise ValueError("精确残差对照误差为零，无法定义比值")
        for side in side_cases:
            record: Record = dict(zip(KEYS, keys, strict=True))
            record.update(
                side=side,
                actual_ratio=count / base.worker_count,
                crse=squared**0.5,
                crse_ratio=squared**0.5 / exact_crse,
                invalid=invalid,
                occupied=len(seen_labels),
                delta=config.delta_bin if k else 1,
                err_max=config.err_max,
                nominal_intervals=config.actual_bin_count if k else 0,
                grid_size=config.domains[0][1] - config.domains[0][0] + 1,
            )
            record.update(
                _summary(observations[side], tracks[side], float(trial.scale[0]) / 1_000_000, trial.tolerance)
            )
            output.append(record)
    return output

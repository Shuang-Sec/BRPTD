"""五个外部真值发现数值基线的缺失感知实现。"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from .contracts import BaselineTrace, BoolArray, ExecutionModel, FloatArray

EPSILON = 1e-12
MAXIMUM_ITERATIONS = 20
CONVERGENCE_TOLERANCE = 1e-6


def _float_array(value: npt.ArrayLike) -> FloatArray:
    return np.asarray(value, dtype=np.float64)


def _normalised_weights(values: FloatArray) -> FloatArray:
    weights = _float_array(values)
    total = float(np.sum(weights, dtype=np.float64))
    if total <= EPSILON:
        return _float_array(np.full(weights.shape[0], 1.0 / weights.shape[0], dtype=np.float64))
    return _float_array(weights / total)


def _weighted_mean(values: FloatArray, weights: FloatArray) -> FloatArray:
    normalised = _normalised_weights(weights)
    return _float_array(np.sum(values * normalised[:, None], axis=0, dtype=np.float64))


def _l1_distance(values: FloatArray, reference: FloatArray) -> FloatArray:
    return _float_array(np.mean(np.abs(values - reference[None, :]), axis=1, dtype=np.float64))


def _squared_distance(values: FloatArray, reference: FloatArray) -> FloatArray:
    return _float_array(np.mean(np.square(values - reference[None, :]), axis=1, dtype=np.float64))


def _full_weights(worker_count: int, active: BoolArray, values: FloatArray) -> FloatArray:
    output = np.zeros(worker_count, dtype=np.float64)
    output[active] = _normalised_weights(values)
    return output


def _empty_weights(worker_count: int) -> FloatArray:
    return np.zeros(worker_count, dtype=np.float64)


def _trace(
    estimates: Sequence[FloatArray],
    round_weights: Sequence[FloatArray | None],
    valid_updates: Sequence[bool],
    execution_model: ExecutionModel,
    worker_count: int,
) -> BaselineTrace:
    return BaselineTrace(
        estimates=_float_array(estimates),
        round_weights=tuple(round_weights),
        valid_updates=tuple(valid_updates),
        execution_model=execution_model,
        worker_count=worker_count,
    )


def _converged(updated: FloatArray, previous: FloatArray) -> bool:
    scale = float(np.max(np.abs(previous))) + 1.0
    return float(np.max(np.abs(updated - previous))) <= CONVERGENCE_TOLERANCE * scale


def _robust_scale(values: FloatArray, floor: float = 1.0) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return max(1.4826 * mad, floor)


def _crh_estimate(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """在一个活动 Worker 集合上执行确定性的 CRH 更新。"""

    estimate: FloatArray = _float_array(np.mean(values, axis=0, dtype=np.float64))
    weights: FloatArray = _float_array(np.ones(values.shape[0], dtype=np.float64))
    for _ in range(10):
        distance = _float_array(_squared_distance(values, estimate) + EPSILON)
        weights = _float_array(np.log((float(np.sum(distance, dtype=np.float64)) + EPSILON) / distance))
        weights[~np.isfinite(weights)] = 0.0
        weights = _float_array(np.clip(weights, 0.0, None))
        if float(np.sum(weights, dtype=np.float64)) <= EPSILON:
            weights = _float_array(np.ones(values.shape[0], dtype=np.float64))
        updated = _weighted_mean(values, weights)
        if _converged(updated, estimate):
            estimate = updated
            break
        estimate = updated
    return estimate, _normalised_weights(weights)


def run_opttf(reports: FloatArray, present: BoolArray, initial_reference: FloatArray) -> BaselineTrace:
    """运行缺失感知的 Optimized TruthFinder 风格基线。"""

    _ = initial_reference
    round_count, worker_count, _dimension_count = reports.shape
    previous_weights = np.full(worker_count, 1.0 / worker_count, dtype=np.float64)
    estimates: list[FloatArray] = []
    weights_by_round: list[FloatArray] = []
    valid_updates: list[bool] = []
    reference = np.array(initial_reference, dtype=np.float64, copy=True)
    for round_index in range(round_count):
        active = present[round_index]
        if not np.any(active):
            estimates.append(np.array(reference, dtype=np.float64, copy=True))
            weights_by_round.append(_empty_weights(worker_count))
            valid_updates.append(False)
            continue
        values = reports[round_index, active, :]
        weights = _normalised_weights(previous_weights[active])
        estimate = _weighted_mean(values, weights)
        for _ in range(MAXIMUM_ITERATIONS):
            estimate = _weighted_mean(values, weights)
            distance = _l1_distance(values, estimate) + EPSILON
            updated_weights = np.sqrt((float(np.sum(distance, dtype=np.float64)) + EPSILON) / distance)
            updated_weights = _normalised_weights(np.maximum(updated_weights, EPSILON))
            if float(np.max(np.abs(updated_weights - weights))) < CONVERGENCE_TOLERANCE:
                weights = updated_weights
                break
            weights = updated_weights
        distance = _l1_distance(values, estimate)
        mean_distance = float(np.mean(distance, dtype=np.float64))
        denominator = (distance + abs(mean_distance)) * 6.0
        adjustment = np.divide(
            2.0 * (distance - mean_distance),
            denominator,
            out=np.zeros_like(distance),
            where=denominator > 0.0,
        )
        final_weights = _normalised_weights(np.clip(weights - weights * adjustment, 0.0, None))
        reference = _weighted_mean(values, final_weights)
        full_weights = _full_weights(worker_count, active, final_weights)
        previous_weights[active] = final_weights
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights_by_round.append(full_weights)
        valid_updates.append(True)
    return _trace(estimates, weights_by_round, valid_updates, "online", worker_count)


def _tdadp_keep_mask(reports: FloatArray, present: BoolArray) -> BoolArray:
    """以有效跨轮观测估计 TDADP 风格的全局风险筛选掩码。"""

    _round_count, worker_count, dimension_count = reports.shape
    worker_means = np.full((worker_count, dimension_count), np.nan, dtype=np.float64)
    observed = np.any(present, axis=0)
    for worker_index in np.flatnonzero(observed):
        worker_means[worker_index] = _float_array(np.mean(reports[present[:, worker_index], worker_index, :], axis=0))
    if not np.any(observed):
        return np.zeros(worker_count, dtype=np.bool_)
    grand_mean = _float_array(np.mean(worker_means[observed], axis=0, dtype=np.float64))
    bias = np.full(worker_count, np.inf, dtype=np.float64)
    bias[observed] = _float_array(np.mean(np.square(worker_means[observed] - grand_mean[None, :]), axis=1))
    pairwise: list[list[float]] = [[] for _ in range(worker_count)]
    for left in range(worker_count):
        for right in range(left + 1, worker_count):
            overlap = present[:, left] & present[:, right]
            if not np.any(overlap):
                continue
            difference = reports[overlap, left, :] - reports[overlap, right, :]
            value = float(np.mean(np.square(difference), dtype=np.float64))
            pairwise[left].append(value)
            pairwise[right].append(value)
    mean_pairwise = np.full(worker_count, np.inf, dtype=np.float64)
    for worker_index, values in enumerate(pairwise):
        if values:
            mean_pairwise[worker_index] = float(np.mean(values, dtype=np.float64))
    finite_pairwise = np.isfinite(mean_pairwise)
    if not np.any(finite_pairwise):
        return np.array(observed, dtype=np.bool_, copy=True)
    pairwise_center = float(np.mean(mean_pairwise[finite_pairwise], dtype=np.float64))
    variance = np.zeros(worker_count, dtype=np.float64)
    variance[finite_pairwise] = np.maximum(mean_pairwise[finite_pairwise] - pairwise_center, 0.0)
    risk = np.full(worker_count, np.inf, dtype=np.float64)
    finite_risk = observed & finite_pairwise
    risk[finite_risk] = np.square(bias[finite_risk]) + variance[finite_risk]
    if not np.any(finite_risk):
        return np.array(observed, dtype=np.bool_, copy=True)
    threshold = float(np.percentile(risk[finite_risk], 75.0))
    keep = finite_risk & (risk < threshold)
    return keep if np.any(keep) else np.array(observed, dtype=np.bool_, copy=True)


def run_tdadp(reports: FloatArray, present: BoolArray, initial_reference: FloatArray) -> BaselineTrace:
    """运行带有效观测筛选的 Huang19 和 TDADP 风格批处理基线。"""

    round_count, worker_count, _dimension_count = reports.shape
    keep = _tdadp_keep_mask(reports, present)
    reference = np.array(initial_reference, dtype=np.float64, copy=True)
    estimates: list[FloatArray] = []
    weights_by_round: list[FloatArray] = []
    valid_updates: list[bool] = []
    for round_index in range(round_count):
        active = present[round_index] & keep
        if not np.any(active):
            estimates.append(np.array(reference, dtype=np.float64, copy=True))
            weights_by_round.append(_empty_weights(worker_count))
            valid_updates.append(False)
            continue
        reference, weights = _crh_estimate(reports[round_index, active, :])
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights_by_round.append(_full_weights(worker_count, active, weights))
        valid_updates.append(True)
    return _trace(estimates, weights_by_round, valid_updates, "legacy_batch", worker_count)


def _kmeans_1d(values: FloatArray, cluster_count: int) -> tuple[FloatArray, npt.NDArray[np.int64]]:
    """对一维分数执行固定初值的确定性 k-means。"""

    effective_clusters = min(cluster_count, values.shape[0])
    centroids: FloatArray = _float_array(np.percentile(values, np.linspace(0.0, 100.0, effective_clusters + 2)[1:-1]))
    labels = np.zeros(values.shape[0], dtype=np.int64)
    for _ in range(MAXIMUM_ITERATIONS):
        distance = np.abs(values[:, None] - centroids[None, :])
        labels = np.argmin(distance, axis=1).astype(np.int64)
        updated = np.empty(effective_clusters, dtype=np.float64)
        for cluster_index in range(effective_clusters):
            group = values[labels == cluster_index]
            if group.size:
                updated[cluster_index] = float(np.mean(group, dtype=np.float64))
            else:
                farthest = int(np.argmax(np.min(distance, axis=1)))
                updated[cluster_index] = values[farthest]
        if float(np.max(np.abs(updated - centroids))) < CONVERGENCE_TOLERANCE:
            centroids = updated
            break
        centroids = updated
    return centroids, labels


def run_blind(reports: FloatArray, present: BoolArray, initial_reference: FloatArray) -> BaselineTrace:
    """运行按轮主簇估计的 BLIND 风格基线。"""

    round_count, worker_count, _dimension_count = reports.shape
    reference = np.array(initial_reference, dtype=np.float64, copy=True)
    estimates: list[FloatArray] = []
    weights_by_round: list[None] = []
    valid_updates: list[bool] = []
    for round_index in range(round_count):
        active = present[round_index]
        if not np.any(active):
            estimates.append(np.array(reference, dtype=np.float64, copy=True))
            weights_by_round.append(None)
            valid_updates.append(False)
            continue
        values = reports[round_index, active, :]
        scores = _float_array(np.mean(values, axis=1, dtype=np.float64))
        centroids, labels = _kmeans_1d(scores, cluster_count=2)
        distance = np.abs(scores - centroids[labels])
        mean_distance = float(np.mean(distance, dtype=np.float64))
        keep = distance <= mean_distance if mean_distance > 0.0 else np.ones(values.shape[0], dtype=np.bool_)
        if not np.any(keep):
            reference = _float_array(np.mean(values, axis=0, dtype=np.float64))
        else:
            kept_values = values[keep]
            kept_labels = labels[keep]
            cluster_means: list[FloatArray] = []
            counts: list[int] = []
            for cluster_index in range(centroids.shape[0]):
                group = kept_values[kept_labels == cluster_index]
                if group.size:
                    cluster_means.append(np.mean(group, axis=0, dtype=np.float64))
                    counts.append(group.shape[0])
            reference = (
                np.array(cluster_means[int(np.argmax(counts))], dtype=np.float64, copy=True)
                if cluster_means
                else _float_array(np.mean(values, axis=0, dtype=np.float64))
            )
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights_by_round.append(None)
        valid_updates.append(True)
    return _trace(estimates, weights_by_round, valid_updates, "online", worker_count)


def run_eptd(reports: FloatArray, present: BoolArray, initial_reference: FloatArray) -> BaselineTrace:
    """运行融合历史与当前残差的 EPTD 风格基线。"""

    round_count, worker_count, _dimension_count = reports.shape
    reference = np.array(initial_reference, dtype=np.float64, copy=True)
    history = np.zeros(worker_count, dtype=np.float64)
    estimates: list[FloatArray] = []
    weights_by_round: list[FloatArray] = []
    valid_updates: list[bool] = []
    for round_index in range(round_count):
        active = present[round_index]
        if not np.any(active):
            estimates.append(np.array(reference, dtype=np.float64, copy=True))
            weights_by_round.append(_empty_weights(worker_count))
            valid_updates.append(False)
            continue
        values = reports[round_index, active, :]
        active_history = history[active]
        weights: FloatArray = _float_array(np.ones(values.shape[0], dtype=np.float64))
        for _ in range(MAXIMUM_ITERATIONS):
            distance = _float_array(_squared_distance(values, reference) + EPSILON)
            effective_distance = _float_array(0.7 * active_history + 0.3 * distance)
            weights = _float_array(
                np.log((float(np.sum(effective_distance, dtype=np.float64)) + EPSILON) / effective_distance)
            )
            weights[~np.isfinite(weights)] = 0.0
            weights = _float_array(np.clip(weights, 0.0, None))
            if float(np.sum(weights, dtype=np.float64)) <= EPSILON:
                weights = _float_array(np.ones(values.shape[0], dtype=np.float64))
            updated = _weighted_mean(values, weights)
            if _converged(updated, reference):
                reference = updated
                break
            reference = updated
        history[active] = _squared_distance(values, reference) + EPSILON
        normalised = _normalised_weights(weights)
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights_by_round.append(_full_weights(worker_count, active, normalised))
        valid_updates.append(True)
    return _trace(estimates, weights_by_round, valid_updates, "online", worker_count)


def _wilson_lower_bound(success_count: float, trial_count: int) -> float:
    if trial_count <= 0:
        return 0.0
    z_score = 0.67448975
    observed = success_count / trial_count
    denominator = 1.0 + (z_score * z_score) / trial_count
    center = observed + (z_score * z_score) / (2.0 * trial_count)
    margin = z_score * math.sqrt(
        (observed * (1.0 - observed) + (z_score * z_score) / (4.0 * trial_count)) / trial_count
    )
    return max((center - margin) / denominator, 0.0)


def _percentile_rank_desc(values: FloatArray) -> FloatArray:
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, values.shape[0] + 1, dtype=np.float64)
    return ranks / values.shape[0]


def _rctd_reputation_ranks(reports: FloatArray, present: BoolArray) -> FloatArray:
    """按有效轮次计算 RC TD 风格的可信度排名。"""

    _round_count, worker_count, _dimension_count = reports.shape
    pass_count = np.zeros(worker_count, dtype=np.float64)
    observation_count = np.zeros(worker_count, dtype=np.int64)
    for round_index in range(reports.shape[0]):
        active = present[round_index]
        if not np.any(active):
            continue
        values = reports[round_index, active, :]
        median = np.median(values, axis=0)
        distance = _l1_distance(values, median)
        scale = _robust_scale(distance, floor=1.0)
        pass_count[active] += (distance <= 1.5 * scale).astype(np.float64)
        observation_count[active] += 1
    observed = observation_count > 0
    ranks = np.ones(worker_count, dtype=np.float64)
    if not np.any(observed):
        return ranks
    reputation = np.zeros(worker_count, dtype=np.float64)
    for worker_index in np.flatnonzero(observed):
        reputation[worker_index] = _wilson_lower_bound(
            float(pass_count[worker_index]), int(observation_count[worker_index])
        )
    active_reputation = reputation[observed]
    if float(np.max(active_reputation)) > float(np.min(active_reputation)):
        active_reputation = _float_array(
            (active_reputation - np.min(active_reputation)) / (np.max(active_reputation) - np.min(active_reputation))
        )
    ranks[observed] = _percentile_rank_desc(active_reputation)
    return ranks


def run_rctd(reports: FloatArray, present: BoolArray, initial_reference: FloatArray) -> BaselineTrace:
    """运行带有效观测信誉统计的 RC TD 风格批处理基线。"""

    round_count, worker_count, _dimension_count = reports.shape
    reputation_ranks = _rctd_reputation_ranks(reports, present)
    reference = np.array(initial_reference, dtype=np.float64, copy=True)
    estimates: list[FloatArray] = []
    weights_by_round: list[FloatArray] = []
    valid_updates: list[bool] = []
    for round_index in range(round_count):
        active = present[round_index]
        if not np.any(active):
            estimates.append(np.array(reference, dtype=np.float64, copy=True))
            weights_by_round.append(_empty_weights(worker_count))
            valid_updates.append(False)
            continue
        values = reports[round_index, active, :]
        rank_a = reputation_ranks[active]
        weights: FloatArray = _float_array(np.ones(values.shape[0], dtype=np.float64))
        for _ in range(MAXIMUM_ITERATIONS):
            distance = _l1_distance(values, reference)
            scale = _robust_scale(distance, floor=1.0)
            base = _float_array(np.exp(-distance / scale) + EPSILON)
            rank_w = _percentile_rank_desc(base)
            weights = _normalised_weights(base * np.exp(0.6 * (rank_a - rank_w)))
            updated = _weighted_mean(values, weights)
            if _converged(updated, reference):
                reference = updated
                break
            reference = updated
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights_by_round.append(_full_weights(worker_count, active, weights))
        valid_updates.append(True)
    return _trace(estimates, weights_by_round, valid_updates, "legacy_batch", worker_count)

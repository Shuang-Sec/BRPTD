"""基于 TGTD 原文公式 10 至 15 的逐维两层 iCRH 流式基线。

原文 DOI 为 10.1371/journal.pone.0330656。当前适配使用均匀可信先验，
缺失节点和空组冻结状态，当前报告产生的信誉仅用于下一轮估计。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from brptd.simulation.scenario import stable_seed

from .context import BaselineContext
from .contracts import BaselineError, BaselineTrace, FloatArray, validate_inputs

DEFAULT_GROUP_COUNTS = {"ibrl": 5, "bmaq": 3}
DEFAULT_DECAY = 0.8
DISTANCE_RATIO_FLOOR = 1e-12


@dataclass(frozen=True)
class TGTDDiagnostics:
    """逐维真实系数和更新后的内部状态，仅供诊断与公式审计。

    dimension_weights 的形状为 [轮, Worker, 维度]，可重构有效轮的估计；
    source_weights 与 group_weights 保存本轮结束后供下一轮使用的信誉。
    空组的 group_estimates 为 NaN，其距离和信誉保持此前状态。
    """

    group_ids: tuple[int, ...]
    dimension_weights: FloatArray
    group_estimates: FloatArray
    source_distances: FloatArray
    group_distances: FloatArray
    source_weights: FloatArray
    group_weights: FloatArray


def assign_tgtd_groups(worker_ids: tuple[str, ...], group_count: int, *, seed: int) -> tuple[int, ...]:
    """按稳定身份和独立种子均衡分组，完全不接收攻击标签或测量值。"""

    if not worker_ids or len(set(worker_ids)) != len(worker_ids):
        raise BaselineError("TGTD worker_ids 必须非空且唯一")
    if isinstance(group_count, bool) or not isinstance(group_count, int) or group_count <= 0:
        raise BaselineError("tgtd_group_count 必须是正整数")
    canonical_indices = np.asarray(sorted(range(len(worker_ids)), key=worker_ids.__getitem__), dtype=np.int64)
    rng = np.random.default_rng(stable_seed("brptd/tgtd/group-assignment", seed))
    permutation = rng.permutation(canonical_indices)
    assignment = np.empty(len(worker_ids), dtype=np.int64)
    assignment[permutation] = np.arange(len(worker_ids), dtype=np.int64) % group_count
    return tuple(int(value) for value in assignment)


def _parameters(context: BaselineContext) -> tuple[int, float]:
    count = context.parameters.get("tgtd_group_count", DEFAULT_GROUP_COUNTS.get(context.dataset))
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise BaselineError("tgtd_group_count 必须是正整数；未配置默认组数的数据集须显式提供")
    decay = context.parameters.get("tgtd_decay", DEFAULT_DECAY)
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay):
        raise BaselineError("tgtd_decay 必须是 [0, 1] 内的有限实数")
    if not 0.0 <= decay <= 1.0:
        raise BaselineError("tgtd_decay 必须位于 [0, 1]")
    return count, float(decay)


def _normalise_columns(weights: FloatArray) -> FloatArray:
    """逐维归一化；单参与者或零权重和退化时采用均匀系数。"""

    total = np.sum(weights, axis=0, dtype=np.float64)
    uniform = np.full_like(weights, 1.0 / weights.shape[0])
    return np.divide(weights, total, out=uniform, where=total > 0.0)


def _distance_weights(distances: FloatArray) -> FloatArray:
    """实现 log(距离和/距离)，对接近零的相对距离设置数值下界。

    每列总距离为零时返回相同正信誉。先按列最大值缩放可避免对有限
    距离求和时溢出，比例与原式相同；对数底数不影响后续归一化系数。
    """

    if np.any(~np.isfinite(distances)) or np.any(distances < 0.0):
        raise BaselineError("TGTD 累计距离必须是非负有限值")
    peak = np.max(distances, axis=0)
    scaled = np.divide(distances, peak, out=np.zeros_like(distances), where=peak > 0.0)
    total = np.sum(scaled, axis=0, dtype=np.float64)
    ratio = np.divide(scaled, total, out=np.ones_like(scaled), where=total > 0.0)
    weights = np.asarray(-np.log(np.maximum(ratio, DISTANCE_RATIO_FLOOR)), dtype=np.float64)
    weights[:, peak == 0.0] = 1.0
    return weights


def run_tgtd_detailed(
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    context: BaselineContext,
) -> tuple[BaselineTrace, TGTDDiagnostics]:
    """从同正值先验扫描当前试验块，返回轨迹及两层逐维诊断。"""

    report_array, present_array, reference = validate_inputs(reports, present, initial_reference)
    rounds, workers, dimensions = report_array.shape
    if len(context.worker_ids) != workers or len(context.features) != dimensions or len(context.timestamps) != rounds:
        raise BaselineError("TGTD 上下文身份、特征或时刻与报告形状不匹配")
    group_count, decay = _parameters(context)
    group_ids = assign_tgtd_groups(context.worker_ids, group_count, seed=context.seed)
    assignments = np.asarray(group_ids, dtype=np.int64)
    members = tuple(np.flatnonzero(assignments == group) for group in range(group_count))
    source_weights = np.ones((workers, dimensions), dtype=np.float64)
    group_weights = np.ones((group_count, dimensions), dtype=np.float64)
    source_distances = np.zeros_like(source_weights)
    group_distances = np.zeros_like(group_weights)
    estimates = np.empty((rounds, dimensions), dtype=np.float64)
    coefficients = np.zeros_like(report_array)
    group_estimates = np.full((rounds, group_count, dimensions), np.nan, dtype=np.float64)
    source_distance_trace = np.empty_like(report_array)
    source_weight_trace = np.empty_like(report_array)
    group_distance_trace = np.empty_like(group_estimates)
    group_weight_trace = np.empty_like(group_estimates)
    valid_updates: list[bool] = []

    for round_index in range(rounds):
        active_members = tuple(indices[present_array[round_index, indices]] for indices in members)
        active_groups = np.asarray([group for group, indices in enumerate(active_members) if indices.size])
        valid = bool(active_groups.size)
        if valid:
            # 两层估计先固定使用 t−1 信誉；本轮残差只能影响下一轮。
            for group in active_groups:
                indices = active_members[group]
                local_coefficients = _normalise_columns(source_weights[indices])
                coefficients[round_index, indices] = local_coefficients
                group_estimates[round_index, group] = np.sum(
                    report_array[round_index, indices] * local_coefficients, axis=0, dtype=np.float64
                )
            upper_coefficients = _normalise_columns(group_weights[active_groups])
            reference = np.sum(
                group_estimates[round_index, active_groups] * upper_coefficients, axis=0, dtype=np.float64
            )
            for active_index, group in enumerate(active_groups):
                indices = active_members[group]
                coefficients[round_index, indices] *= upper_coefficients[active_index]
                residual = report_array[round_index, indices] - group_estimates[round_index, group]
                source_distances[indices] = decay * source_distances[indices] + np.square(residual)
                source_weights[indices] = _distance_weights(source_distances[indices])
            group_residual = group_estimates[round_index, active_groups] - reference
            group_distances[active_groups] = decay * group_distances[active_groups] + np.square(group_residual)
            group_weights[active_groups] = _distance_weights(group_distances[active_groups])

        # 缺失节点和空组不构造伪残差；全缺失轮保留参考值并冻结两层状态。
        estimates[round_index] = reference
        source_distance_trace[round_index] = source_distances
        source_weight_trace[round_index] = source_weights
        group_distance_trace[round_index] = group_distances
        group_weight_trace[round_index] = group_weights
        valid_updates.append(valid)

    trace = BaselineTrace(
        estimates=estimates,
        round_weights=(None,) * rounds,
        valid_updates=tuple(valid_updates),
        execution_model="online",
        worker_count=workers,
    )
    diagnostics = TGTDDiagnostics(
        group_ids=group_ids,
        dimension_weights=coefficients,
        group_estimates=group_estimates,
        source_distances=source_distance_trace,
        group_distances=group_distance_trace,
        source_weights=source_weight_trace,
        group_weights=group_weight_trace,
    )
    return trace, diagnostics


def run_tgtd(
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    context: BaselineContext,
) -> BaselineTrace:
    """统一基线入口；多维信誉不冒充单个全局聚合权重向量。"""

    trace, _diagnostics = run_tgtd_detailed(reports, present, initial_reference, context=context)
    return trace

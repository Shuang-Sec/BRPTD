"""依据 AAAI 2023《Frustratingly Easy Truth Discovery》附录 G 的 IP-TD。

原文 Algorithm 2 固定来源两两距离，并迭代 ``max(D @ omega) - D @ omega``。
这里的因果适配在每轮只比较当前到场来源，距离为截至当前的共同观测坐标
（时间乘维度）上的均方差；每个前缀重新从均匀信誉开始。缺失报告不填零，
公开初始参考仅用于尚无有效估计的空轮回退，不参与距离或权重计算。

来源：https://arxiv.org/pdf/1905.00629，附录 G，Algorithm 2。
这是依据论文编写的实现；当前适配不等同于作者原始批处理实验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .contracts import BaselineError, BaselineTrace, FloatArray, validate_inputs


@dataclass(frozen=True)
class IPTDParameters:
    """算法迭代次数；正式 CIBP 比较统一使用原文的 15 次。"""

    iterations: int = 15

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int) or self.iterations <= 0:
            raise BaselineError("IP-TD iterations 必须为正整数")


def _iterate_weights(distances: FloatArray, iterations: int) -> tuple[FloatArray, int, str | None, float]:
    """执行固定次数的原文迭代，公共正比例归一化不改变最终权重。"""

    worker_count = distances.shape[0]
    weights: FloatArray = np.full(worker_count, 1.0 / worker_count, dtype=np.float64)
    fallbacks = 0
    fallback_reason: str | None = None
    final_change = 0.0
    zero_distances = not np.any(distances)
    for _ in range(iterations):
        proxies = distances @ weights
        updated = np.max(proxies) - proxies
        total = float(np.sum(updated))
        if total == 0.0:
            # 完全一致或对称距离导致所有原文权重为零；保留均匀聚合作为退化规则。
            updated.fill(1.0 / worker_count)
            fallbacks += 1
            if fallback_reason is None:
                fallback_reason = "zero_distances" if zero_distances else "equal_proxies"
        else:
            updated /= total
        final_change = float(np.sum(np.abs(updated - weights)))
        weights = updated
    # Algorithm 2 末尾由最后一次 pi 生成 w，正好就是此次循环产生的 omega。
    return weights, fallbacks, fallback_reason, final_change


def run_iptd_detailed(
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    parameters: IPTDParameters | None = None,
) -> tuple[BaselineTrace, dict[str, Any]]:
    """返回因果估计、当前轮归一化来源权重及可直接 JSON 序列化的诊断。"""

    report_array, present_array, reference = validate_inputs(reports, present, initial_reference)
    selected = IPTDParameters() if parameters is None else parameters
    if not isinstance(selected, IPTDParameters):
        raise BaselineError("parameters 必须为 IPTDParameters")
    rounds, workers, dimensions = report_array.shape
    # 用扩展浮点累加可避免大幅度有限输入的平方在 float64 中溢出；进入
    # 迭代前统一除以距离最大值，得到与原文相差一个公共正比例的矩阵。
    square_sums = np.zeros((workers, workers), dtype=np.longdouble)
    shared_coordinates = np.zeros((workers, workers), dtype=np.int64)
    estimates = np.empty((rounds, dimensions), dtype=np.float64)
    round_weights: list[FloatArray] = []
    valid_updates: list[bool] = []
    round_details: list[dict[str, Any]] = []
    fallback_total = 0

    for round_index in range(rounds):
        active = np.flatnonzero(present_array[round_index])
        count = int(active.size)
        weights = np.zeros(workers, dtype=np.float64)
        details: dict[str, Any] = {
            "round_index": round_index,
            "active_count": count,
            "prefix_round_count": round_index + 1,
            "min_shared_coordinates": None,
            "uniform_fallback_count": 0,
            "uniform_fallback_reason": None,
            "final_weight_change": 0.0,
            "iterations": 0,
        }
        if count:
            values = np.asarray(report_array[round_index, active], dtype=np.longdouble)
            indices = np.ix_(active, active)
            differences = values[:, np.newaxis, :] - values[np.newaxis, :, :]
            square_sums[indices] += np.sum(np.square(differences), axis=2)
            shared_coordinates[indices] += dimensions
            if count == 1:
                local_weights: FloatArray = np.ones(1, dtype=np.float64)
            else:
                counts = shared_coordinates[indices]
                distances = square_sums[indices] / counts
                peak = np.max(distances)
                if not np.isfinite(peak):
                    raise BaselineError("IP-TD 历史距离超出当前平台浮点范围")
                scaled = np.asarray(distances / peak if peak > 0 else distances, dtype=np.float64)
                local_weights, fallbacks, reason, change = _iterate_weights(scaled, selected.iterations)
                details.update(
                    min_shared_coordinates=int(np.min(counts[~np.eye(count, dtype=np.bool_)])),
                    uniform_fallback_count=fallbacks,
                    uniform_fallback_reason=reason,
                    final_weight_change=change,
                    iterations=selected.iterations,
                )
                fallback_total += fallbacks
            weights[active] = local_weights
            reference = np.asarray(np.sum(values * local_weights[:, np.newaxis], axis=0), dtype=np.float64)
        estimates[round_index] = reference
        round_weights.append(weights)
        valid_updates.append(count > 0)
        round_details.append(details)

    trace = BaselineTrace(
        estimates=estimates,
        round_weights=tuple(round_weights),
        valid_updates=tuple(valid_updates),
        execution_model="online",
        worker_count=workers,
    )
    diagnostics: dict[str, Any] = {
        "adaptation": "causal_prefix_current_active",
        "iterations": selected.iterations,
        "uniform_fallback_count": fallback_total,
        "rounds": round_details,
    }
    return trace, diagnostics


def run_iptd(
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    parameters: IPTDParameters | None = None,
) -> BaselineTrace:
    """只返回统一基线轨迹的 IP-TD 入口。"""

    trace, _diagnostics = run_iptd_detailed(reports, present, initial_reference, parameters=parameters)
    return trace

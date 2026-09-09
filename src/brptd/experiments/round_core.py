"""主攻击、CIBP 和对比实验共享的单轮数值运算。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from brptd.numeric import ResidualBinConfig, compute_residual_bin, decode, encode, exact_residual

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]


def compute_residual_scores(
    reports: FloatArray,
    present: BoolArray,
    reference: FloatArray,
    config: ResidualBinConfig,
) -> tuple[FloatArray, FloatArray, IntArray]:
    """按统一整数契约计算精确残差、桶代理和唯一桶标签。"""

    exact = np.zeros(reports.shape[0], dtype=np.float64)
    proxy = np.zeros(reports.shape[0], dtype=np.float64)
    labels = np.zeros(reports.shape[0], dtype=np.int64)
    encoded_truth = tuple(encode(float(value)) for value in reference)
    for index in np.flatnonzero(present):
        encoded = tuple(encode(float(value)) for value in reports[index])
        residual = exact_residual(encoded, encoded_truth, config)
        bucket = compute_residual_bin(residual, config)
        exact[index] = float(decode(residual, config.normalization_scale))
        proxy[index] = float(bucket.proxy)
        labels[index] = bucket.label
    return exact, proxy, labels


def weighted_update(
    reports: FloatArray,
    present: BoolArray,
    weights: Sequence[float],
    fallback: FloatArray,
) -> FloatArray:
    """用存在且为正的权重聚合报告，全零时返回上一轮真值副本。"""

    weight_array = np.asarray(weights, dtype=np.float64)
    active = present & (weight_array > 0.0)
    total = float(np.sum(weight_array[active], dtype=np.float64))
    if total <= 0.0:
        return np.array(fallback, dtype=np.float64, copy=True)
    updated = np.sum(reports[active] * weight_array[active, None], axis=0, dtype=np.float64) / total
    return np.asarray(updated, dtype=np.float64)


def initial_reference(reports: FloatArray, present: BoolArray, fallback: FloatArray) -> FloatArray:
    """以首轮全部存在报告的逐维中位数初始化公开真值。"""

    available = reports[present]
    return np.median(available, axis=0) if available.size else np.array(fallback, dtype=np.float64, copy=True)


__all__ = ["compute_residual_scores", "initial_reference", "weighted_update"]

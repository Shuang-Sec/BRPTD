"""新增基线的公开训练与历史上下文，不携带评估真值或攻击标签。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from .contracts import BaselineError, BoolArray, FloatArray


def _times(values: tuple[datetime, ...], label: str, *, empty: bool = False) -> tuple[datetime, ...]:
    result = tuple(values)
    if (not result and not empty) or any(not isinstance(value, datetime) for value in result):
        raise BaselineError(f"{label}必须包含 datetime 时间戳")
    if any(left >= right for left, right in pairwise(result)):
        raise BaselineError(f"{label}必须严格递增")
    return result


def _reports(
    values: npt.ArrayLike, mask: npt.ArrayLike, shape: tuple[int, int, int], label: str
) -> tuple[FloatArray, BoolArray]:
    array = np.array(values, dtype=np.float64, copy=True)
    present = np.array(mask, dtype=np.bool_, copy=True)
    if array.shape != shape or present.shape != shape[:2]:
        raise BaselineError(f"{label}报告与掩码形状不符")
    if not np.all(np.isfinite(array[present])) or not np.all(np.isnan(array[~present])):
        raise BaselineError(f"{label}有效报告必须有限，缺席位置必须为 NaN")
    array.setflags(write=False)
    present.setflags(write=False)
    return array, present


@dataclass(frozen=True)
class BaselineContext:
    """只读公共信息，报告统一处于当前折的标准化坐标。

    训练数据用于拟合；历史数据仅允许作为预测上下文。二者均必须严格早于
    本次评估开始。assets 只保存冻结模型或已拟合状态，不参与训练指纹。
    """

    dataset: str
    features: tuple[str, ...]
    worker_ids: tuple[str, ...]
    timestamps: tuple[datetime, ...]
    training_timestamps: tuple[datetime, ...]
    training_reports: FloatArray
    training_present: BoolArray
    training_synthetic_reports: FloatArray
    raw_center: FloatArray
    raw_scale: FloatArray
    standardized_domains: tuple[tuple[float, float], ...]
    seed: int
    history_timestamps: tuple[datetime, ...] = ()
    history_reports: FloatArray | None = None
    history_present: BoolArray | None = None
    assets: Mapping[str, object] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset:
            raise BaselineError("dataset 必须为非空字符串")
        features, workers = tuple(self.features), tuple(self.worker_ids)
        if not features or len(set(features)) != len(features) or any(not value for value in features):
            raise BaselineError("features 必须为非空且无重复的标识")
        if not workers or len(set(workers)) != len(workers) or any(not value for value in workers):
            raise BaselineError("worker_ids 必须非空且无重复")
        timestamps = _times(self.timestamps, "评估时间")
        training = _times(self.training_timestamps, "训练时间")
        history = _times(self.history_timestamps, "历史时间", empty=True)
        if training[-1] >= timestamps[0]:
            raise BaselineError("训练区必须严格早于评估区")
        if history and history[-1] >= timestamps[0]:
            raise BaselineError("历史上下文必须严格早于评估区")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise BaselineError("seed 必须为非负整数")
        shape = (len(training), len(workers), len(features))
        reports, mask = _reports(self.training_reports, self.training_present, shape, "训练")
        synthetic, _ = _reports(self.training_synthetic_reports, mask, shape, "训练半合成")
        history_shape = (len(history), len(workers), len(features))
        history_values = np.empty(history_shape) if self.history_reports is None else self.history_reports
        history_mask = (
            np.empty(history_shape[:2], dtype=np.bool_) if self.history_present is None else self.history_present
        )
        if history and (self.history_reports is None or self.history_present is None):
            raise BaselineError("历史时间存在时必须提供历史报告与掩码")
        past, past_mask = _reports(history_values, history_mask, history_shape, "历史")
        for name in ("raw_center", "raw_scale"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if value.shape != (len(features),) or not np.all(np.isfinite(value)):
                raise BaselineError(f"{name}必须是每维有限向量")
            if name == "raw_scale" and np.any(value <= 0):
                raise BaselineError("raw_scale 必须为正")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        domains = tuple(tuple(domain) for domain in self.standardized_domains)
        if len(domains) != len(features) or any(
            len(domain) != 2 or not np.all(np.isfinite(domain)) or domain[0] >= domain[1] for domain in domains
        ):
            raise BaselineError("standardized_domains 必须与特征一致且有限递增")
        for attribute_name, attribute_value in (
            ("features", features),
            ("worker_ids", workers),
            ("timestamps", timestamps),
            ("training_timestamps", training),
            ("history_timestamps", history),
            ("training_reports", reports),
            ("training_present", mask),
            ("training_synthetic_reports", synthetic),
            ("history_reports", past),
            ("history_present", past_mask),
            ("standardized_domains", domains),
            ("assets", MappingProxyType(dict(self.assets))),
            ("parameters", MappingProxyType(dict(self.parameters))),
        ):
            object.__setattr__(self, attribute_name, attribute_value)

    def to_raw(self, reports: npt.ArrayLike) -> FloatArray:
        """恢复原始物理单位，保留稀疏 NaN。"""
        values = np.asarray(reports, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != len(self.features):
            raise BaselineError("待逆变换报告的特征维度错误")
        return np.asarray(values * self.raw_scale + self.raw_center, dtype=np.float64)

    def __reduce__(self) -> tuple[type[BaselineContext], tuple[object, ...]]:
        """进程间只序列化公开字段，重建时重新执行边界检查与冻结。"""
        return (
            BaselineContext,
            (
                self.dataset,
                self.features,
                self.worker_ids,
                self.timestamps,
                self.training_timestamps,
                self.training_reports,
                self.training_present,
                self.training_synthetic_reports,
                self.raw_center,
                self.raw_scale,
                self.standardized_domains,
                self.seed,
                self.history_timestamps,
                self.history_reports,
                self.history_present,
                dict(self.assets),
                dict(self.parameters),
            ),
        )

    def training_fingerprint(self) -> str:
        """训练指纹排除评估时间、历史上下文和运行期资产，允许跨攻击复用。"""
        metadata = {
            "dataset": self.dataset,
            "features": self.features,
            "worker_ids": self.worker_ids,
            "training_timestamps": [value.isoformat() for value in self.training_timestamps],
            "domains": self.standardized_domains,
            "seed": self.seed,
            "parameters": dict(self.parameters),
        }
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False, default=str).encode())
        for array in (
            self.training_reports,
            self.training_present,
            self.training_synthetic_reports,
            self.raw_center,
            self.raw_scale,
        ):
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()

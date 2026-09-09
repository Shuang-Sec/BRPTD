"""外部基线共用的输入验证和结果轨迹契约。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
ExecutionModel = Literal["online", "legacy_batch"]


class BaselineError(ValueError):
    """基线输入、参数或输出不满足对比实验契约。"""


def active_indices(present: npt.ArrayLike) -> tuple[int, ...]:
    """返回当前轮有效 Worker 的稳定索引。"""

    mask = np.asarray(present, dtype=np.bool_)
    if mask.ndim != 1:
        raise BaselineError("present 必须是一维布尔掩码")
    return tuple(int(index) for index in np.flatnonzero(mask))


def validate_inputs(
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
) -> tuple[FloatArray, BoolArray, FloatArray]:
    """验证报告张量和掩码，并返回防御性副本。"""

    report_array = np.array(reports, dtype=np.float64, copy=True)
    present_array = np.array(present, dtype=np.bool_, copy=True)
    reference_array = np.array(initial_reference, dtype=np.float64, copy=True)
    if report_array.ndim != 3 or report_array.shape[0] == 0 or report_array.shape[1] == 0 or report_array.shape[2] == 0:
        raise BaselineError("reports 必须是非空三维数组")
    if present_array.ndim != 2 or present_array.shape != report_array.shape[:2]:
        raise BaselineError("present 必须与 reports 的前两维一致")
    if reference_array.ndim != 1 or reference_array.shape[0] != report_array.shape[2]:
        raise BaselineError("initial_reference 必须是与报告维度一致的一维向量")
    if not np.all(np.isfinite(reference_array)):
        raise BaselineError("initial_reference 必须全部有限")
    present_reports = report_array[present_array]
    if present_reports.size and not np.all(np.isfinite(present_reports)):
        raise BaselineError("有效报告必须全部有限")
    return report_array, present_array, reference_array


@dataclass(frozen=True)
class BaselineTrace:
    """一个外部基线在完整试验块上生成的估计和权重轨迹。"""

    estimates: FloatArray
    round_weights: tuple[FloatArray | None, ...]
    valid_updates: tuple[bool, ...]
    execution_model: ExecutionModel
    worker_count: int

    def __post_init__(self) -> None:
        estimates = np.asarray(self.estimates, dtype=np.float64)
        if estimates.ndim != 2 or estimates.shape[0] == 0 or estimates.shape[1] == 0:
            raise BaselineError("估计轨迹必须是非空二维数组")
        if not np.all(np.isfinite(estimates)):
            raise BaselineError("估计轨迹必须全部有限")
        if isinstance(self.worker_count, bool) or not isinstance(self.worker_count, int) or self.worker_count <= 0:
            raise BaselineError("worker_count 必须为正整数")
        round_count = estimates.shape[0]
        if len(self.round_weights) != round_count or len(self.valid_updates) != round_count:
            raise BaselineError("权重和有效更新标志必须与估计轮数一致")
        if self.execution_model not in ("online", "legacy_batch"):
            raise BaselineError("execution_model 必须为 online 或 legacy_batch")
        copied_weights: list[FloatArray | None] = []
        for weights in self.round_weights:
            if weights is None:
                copied_weights.append(None)
                continue
            array = np.array(weights, dtype=np.float64, copy=True)
            if array.ndim != 1 or array.shape[0] != self.worker_count:
                raise BaselineError("每轮权重必须与 worker_count 一致")
            if not np.all(np.isfinite(array)) or np.any(array < 0.0):
                raise BaselineError("每轮权重必须是非负有限值")
            copied_weights.append(array)
        if any(not isinstance(value, bool) for value in self.valid_updates):
            raise BaselineError("valid_updates 必须全部为布尔值")
        object.__setattr__(self, "estimates", np.array(estimates, dtype=np.float64, copy=True))
        object.__setattr__(self, "round_weights", tuple(copied_weights))

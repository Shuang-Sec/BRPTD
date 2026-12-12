"""公开中心混合与首轮分数初始化，不读取评估真值或历史结果。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from brptd.robustness import PPCHConfig, PPCHDecision, PPCHStages, PPCHState


def initialization_policy(center_mix: float = 0.0, cold_first_score: bool = False) -> dict[str, Any]:
    """校验混合系数和首轮分数开关。"""
    if isinstance(center_mix, bool) or not isinstance(center_mix, (int, float)):
        raise TypeError("center_mix 必须为 [0,1] 内的有限实数")
    if not math.isfinite(center_mix) or not 0.0 <= center_mix <= 1.0:
        raise ValueError("center_mix 必须为 [0,1] 内的有限实数")
    if type(cold_first_score) is not bool:
        raise TypeError("cold_first_score 必须为 bool")
    return {"center_mix": float(center_mix), "cold_first_score": cold_first_score}


class FirstScoreState(PPCHState):
    """首轮以当前已验证分数形成历史因子，后续沿用标准提交逻辑。"""

    def __init__(self, worker_count: int, config: PPCHConfig | None = None) -> None:
        super().__init__(worker_count, config)
        self._first_factors: tuple[float, ...] | None = None

    def _sliding_weights(self) -> tuple[float, ...]:
        if not self.history and self._first_factors is not None:
            return self._first_factors
        return super()._sliding_weights()

    def _preview_validated(
        self,
        scores: tuple[float, ...],
        present: tuple[bool, ...],
        verified: tuple[bool, ...],
        *,
        stages: PPCHStages | None = None,
    ) -> PPCHDecision:
        previous = self._first_factors
        if not self.history:
            self._first_factors = tuple(
                1.0 / (1.0 + score) if arrived and accepted else 0.0
                for score, arrived, accepted in zip(scores, present, verified, strict=True)
            )
        try:
            return super()._preview_validated(scores, present, verified, stages=stages)
        finally:
            self._first_factors = previous


def mixed_initial_reference(
    reports: npt.NDArray[np.float64],
    present: npt.NDArray[np.bool_],
    domains: tuple[tuple[float, float], ...],
    center_mix: float,
) -> npt.NDArray[np.float64]:
    """以报告中位数和公开标准化原点混合，缺席时回退公开原点。"""
    initialization_policy(center_mix)
    lower, upper = np.asarray(domains, dtype=np.float64).T
    anchor = np.clip(np.zeros(len(domains), dtype=np.float64), lower, upper)
    median = np.median(reports[present], axis=0) if np.any(present) else anchor
    return np.asarray((1.0 - center_mix) * median + center_mix * anchor, dtype=np.float64)

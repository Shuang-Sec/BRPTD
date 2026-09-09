"""CIBP 五轮伪装与两类爆发载荷的确定性场景生成。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .scenario import BaseScenario, BoolArray, FloatArray, ScenarioError, _readonly_bool, _readonly_float

CIBP_PAYLOADS = ("cibp_bias", "cibp_spike")
CIBP_PHASES = ("camouflage", "burst")


@dataclass(frozen=True)
class CIBPParameters:
    """论文 CIBP 场景使用的冻结阶段和载荷参数。"""

    camouflage_rounds: int = 5
    bias_offset: float = 1.8
    drift_per_burst_round: float = 0.13
    spike_upper_probability: float = 0.85

    def __post_init__(self) -> None:
        if isinstance(self.camouflage_rounds, bool) or not isinstance(self.camouflage_rounds, int):
            raise ScenarioError("camouflage_rounds 必须是正整数")
        if self.camouflage_rounds <= 0:
            raise ScenarioError("camouflage_rounds 必须是正整数")
        for name, value in (
            ("bias_offset", self.bias_offset),
            ("drift_per_burst_round", self.drift_per_burst_round),
            ("spike_upper_probability", self.spike_upper_probability),
        ):
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(float(value)):
                raise ScenarioError(f"{name} 必须是有限实数")
        if self.bias_offset < 0.0 or self.drift_per_burst_round < 0.0:
            raise ScenarioError("偏置和爆发漂移参数必须非负")
        if not 0.0 <= self.spike_upper_probability <= 1.0:
            raise ScenarioError("spike_upper_probability 必须位于 [0, 1]")

    def as_manifest_fragment(self) -> dict[str, float | int]:
        """返回影响 CIBP 报告的完整参数。"""

        return {
            "camouflage_rounds": self.camouflage_rounds,
            "bias_offset": float(self.bias_offset),
            "drift_per_burst_round": float(self.drift_per_burst_round),
            "spike_upper_probability": float(self.spike_upper_probability),
        }


DEFAULT_CIBP_PARAMETERS = CIBPParameters()


@dataclass(frozen=True)
class CIBPScenario:
    """固定身份、掩护报告、阶段和投毒测量的不可变 CIBP 场景。"""

    base: BaseScenario
    payload: str
    malicious_mask: BoolArray
    cover_reports: FloatArray
    reports: FloatArray
    phases: tuple[str, ...]
    parameters: CIBPParameters

    def __post_init__(self) -> None:
        if self.payload not in CIBP_PAYLOADS:
            raise ScenarioError(f"不支持 CIBP 载荷：{self.payload}")
        if not isinstance(self.parameters, CIBPParameters):
            raise ScenarioError("parameters 必须是 CIBPParameters")
        mask = _readonly_bool(self.malicious_mask, "malicious_mask")
        cover = _readonly_float(self.cover_reports, "cover_reports")
        reports = _readonly_float(self.reports, "reports")
        if mask.shape != (self.base.worker_count,):
            raise ScenarioError("CIBP 恶意身份掩码形状不匹配")
        if cover.shape != self.base.honest_reports.shape or reports.shape != cover.shape:
            raise ScenarioError("CIBP 报告张量形状不匹配")
        if len(self.phases) != self.base.round_count or any(phase not in CIBP_PHASES for phase in self.phases):
            raise ScenarioError("CIBP 阶段标签无效")
        expected_phases = ("camouflage",) * self.parameters.camouflage_rounds + ("burst",) * (
            self.base.round_count - self.parameters.camouflage_rounds
        )
        if self.phases != expected_phases:
            raise ScenarioError("CIBP 阶段边界与参数不一致")
        if not np.array_equal(cover, self.base.honest_reports, equal_nan=True):
            raise ScenarioError("CIBP 掩护报告必须等于未投毒本地读数")
        if not np.array_equal(
            reports[: self.parameters.camouflage_rounds],
            cover[: self.parameters.camouflage_rounds],
            equal_nan=True,
        ):
            raise ScenarioError("CIBP 伪装阶段不得修改报告")
        if np.any(~np.isfinite(reports[self.base.present])) or np.any(~np.isnan(reports[~self.base.present])):
            raise ScenarioError("CIBP 报告必须保留稀疏缺失语义")
        lower = np.asarray([domain[0] for domain in self.base.standardized_domains])
        upper = np.asarray([domain[1] for domain in self.base.standardized_domains])
        if np.any(reports[self.base.present] < np.broadcast_to(lower, reports.shape)[self.base.present]):
            raise ScenarioError("CIBP 报告低于公开标准化域")
        if np.any(reports[self.base.present] > np.broadcast_to(upper, reports.shape)[self.base.present]):
            raise ScenarioError("CIBP 报告高于公开标准化域")
        object.__setattr__(self, "malicious_mask", mask)
        object.__setattr__(self, "cover_reports", cover)
        object.__setattr__(self, "reports", reports)

    def as_manifest_fragment(self) -> dict[str, Any]:
        """输出场景定义和恶意随机流以供审计。"""

        return {
            "payload": self.payload,
            "phases": list(self.phases),
            "parameters": self.parameters.as_manifest_fragment(),
            "malicious_report_seed": self.base.attack_seed(self.payload),
        }


def _project(values: FloatArray, base: BaseScenario) -> FloatArray:
    lower = np.asarray([domain[0] for domain in base.standardized_domains])
    upper = np.asarray([domain[1] for domain in base.standardized_domains])
    return np.clip(values, lower, upper).astype(np.float64, copy=False)


def build_cibp_scenario(
    base: BaseScenario,
    payload: str,
    malicious_count: int,
    *,
    parameters: CIBPParameters = DEFAULT_CIBP_PARAMETERS,
) -> CIBPScenario:
    """基于同一干净场景生成固定五轮伪装的 CIBP 报告。"""

    if payload not in CIBP_PAYLOADS:
        raise ScenarioError(f"不支持 CIBP 载荷：{payload}")
    if not isinstance(parameters, CIBPParameters):
        raise ScenarioError("parameters 必须是 CIBPParameters")
    if base.round_count <= parameters.camouflage_rounds:
        raise ScenarioError("CIBP 场景必须同时包含伪装阶段和爆发阶段")
    mask = base.malicious_mask(malicious_count)
    reports = np.array(base.honest_reports, dtype=np.float64, copy=True)
    rng = np.random.default_rng(base.attack_seed(payload))
    if payload == "cibp_bias":
        noise = rng.normal(0.0, base.sigma_m, size=reports.shape)
        burst_index = np.maximum(
            np.arange(base.round_count, dtype=np.float64) - parameters.camouflage_rounds,
            0.0,
        )[:, None, None]
        candidate = reports + parameters.bias_offset + parameters.drift_per_burst_round * burst_index + noise
    else:
        lower = np.asarray([domain[0] for domain in base.standardized_domains])
        upper = np.asarray([domain[1] for domain in base.standardized_domains])
        candidate = np.where(rng.random(reports.shape) < parameters.spike_upper_probability, upper, lower)
    candidate = _project(np.asarray(candidate, dtype=np.float64), base)
    burst_round = np.arange(base.round_count) >= parameters.camouflage_rounds
    active = burst_round[:, None, None] & np.broadcast_to(mask[None, :, None], reports.shape)
    reports[active] = candidate[active]
    reports[~base.present] = np.nan
    phases = ("camouflage",) * parameters.camouflage_rounds + ("burst",) * (
        base.round_count - parameters.camouflage_rounds
    )
    return CIBPScenario(
        base=base,
        payload=payload,
        malicious_mask=mask,
        cover_reports=base.honest_reports,
        reports=reports,
        phases=phases,
        parameters=parameters,
    )


__all__ = [
    "CIBP_PAYLOADS",
    "CIBP_PHASES",
    "DEFAULT_CIBP_PARAMETERS",
    "CIBPParameters",
    "CIBPScenario",
    "build_cibp_scenario",
]

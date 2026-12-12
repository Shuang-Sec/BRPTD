"""CIBP 残差绑定三机制实验的核心执行与指标。"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from brptd.artifacts import staged_output_directory, write_csv_records, write_manifest
from brptd.metrics import bca_interval, invalid_round_rate, malicious_weight_share
from brptd.numeric import ResidualBinConfig, bucket_interval, decode, encode
from brptd.robustness import PPCHConfig, PPCHState
from brptd.simulation import (
    CIBP_PAYLOADS,
    DEFAULT_CIBP_PARAMETERS,
    BaseScenario,
    CIBPParameters,
    CIBPScenario,
    build_cibp_scenario,
    stable_seed,
)

from .initialization import FirstScoreState, initialization_policy, mixed_initial_reference
from .inputs import scenarios_from_data
from .round_core import compute_residual_scores, initial_reference, weighted_update
from .runner import (
    DATASETS,
    PROOF_MODES,
    ExperimentConfig,
    ExperimentError,
    _dependency_versions,
    _git_commit,
    _ordered_parallel_map,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

CIBP_ARMS = ("proof_on_forged", "proof_off_forged", "proof_on_consistent")
CIBP_NOMINAL_RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5)
CIBP_ROUND_FIELDS = (
    "dataset",
    "payload",
    "arm",
    "trial_id",
    "fold",
    "block",
    "round_number",
    "phase",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "round_squared_error",
    "cumulative_crse",
    "burst_crse",
    "forgery_attempt_count",
    "forgery_accept_count",
    "forged_residual_acceptance_rate",
    "honest_report_acceptance_rate",
    "report_acceptance_rate",
    "malicious_weight_share",
    "malicious_report_survival_rate",
    "mean_label_downshift",
    "weight_separation_auc",
    "valid_update",
)

CIBP_TRIAL_FIELDS = (
    "dataset",
    "payload",
    "arm",
    "trial_id",
    "fold",
    "block",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "cumulative_crse",
    "burst_crse",
    "forgery_attempt_count",
    "forgery_accept_count",
    "forged_residual_acceptance_rate",
    "honest_report_acceptance_rate",
    "report_acceptance_rate",
    "mean_burst_malicious_weight_share",
    "mean_burst_malicious_report_survival_rate",
    "mean_label_downshift",
    "mean_burst_weight_separation_auc",
    "invalid_round_rate",
    "uncalculable_weight_share_count",
    "uncalculable_auc_count",
)

CIBP_PAIRED_FIELDS = (
    "dataset",
    "payload",
    "trial_id",
    "fold",
    "block",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "proof_on_forged_cumulative_crse",
    "proof_off_forged_cumulative_crse",
    "proof_on_consistent_cumulative_crse",
    "proof_on_forged_burst_crse",
    "proof_off_forged_burst_crse",
    "proof_on_consistent_burst_crse",
    "proof_on_worst_burst_crse",
    "verification_gain",
    "paired_verification_gain",
    "proof_on_forged_acceptance_rate",
    "proof_off_forged_acceptance_rate",
    "proof_on_forged_honest_acceptance_rate",
    "proof_off_forged_honest_acceptance_rate",
    "proof_on_consistent_honest_acceptance_rate",
    "proof_on_forged_malicious_weight_share",
    "proof_off_forged_malicious_weight_share",
    "proof_on_consistent_malicious_weight_share",
    "proof_on_forged_malicious_survival_rate",
    "proof_off_forged_malicious_survival_rate",
    "proof_on_consistent_malicious_survival_rate",
    "proof_on_forged_mean_label_downshift",
    "proof_off_forged_mean_label_downshift",
    "proof_on_forged_weight_separation_auc",
    "proof_off_forged_weight_separation_auc",
    "proof_on_consistent_weight_separation_auc",
)

CIBP_SUMMARY_FIELDS = (
    "dataset",
    "payload",
    "nominal_malicious_ratio",
    "mechanism",
    "metric",
    "trial_count",
    "uncalculable_count",
    "mean",
    "sample_std",
    "ci95_lower",
    "ci95_upper",
    "bootstrap_resamples",
    "bootstrap_seed",
)

CIBP_PROOF_SAMPLE_FIELDS = (
    "dataset",
    "payload",
    "trial_id",
    "nominal_malicious_ratio",
    "sample_type",
    "round_number",
    "worker_id",
    "is_malicious",
    "witness_kind",
    "claimed_label",
    "proof_label",
    "true_label",
    "proof_on_status",
    "proof_off_status",
    "failure_reason",
    "key_seed",
    "witness_encryption_seed",
    "external_encryption_seed",
    "proof_seed",
    "ciphertext_digest",
    "external_ciphertext_digest",
    "context_digest",
)


@dataclass(frozen=True)
class CIBPConfig:
    """CIBP 载荷、机制、恶意比例与共用协议配置。"""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    payloads: tuple[str, ...] = CIBP_PAYLOADS
    arms: tuple[str, ...] = CIBP_ARMS
    nominal_malicious_ratios: tuple[float, ...] = CIBP_NOMINAL_RATIOS
    parameters: CIBPParameters = DEFAULT_CIBP_PARAMETERS

    def __post_init__(self) -> None:
        if not isinstance(self.experiment, ExperimentConfig):
            raise TypeError("experiment 必须是 ExperimentConfig")
        if self.payloads != CIBP_PAYLOADS:
            raise ExperimentError(f"CIBP 载荷固定为 {CIBP_PAYLOADS}")
        if self.arms != CIBP_ARMS:
            raise ExperimentError(f"CIBP 机制分支固定为 {CIBP_ARMS}")
        ratios = self.nominal_malicious_ratios
        if not ratios or any(
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or not 0.0 < ratio <= 1.0
            for ratio in ratios
        ):
            raise ExperimentError("nominal_malicious_ratios 必须包含 (0, 1] 内有限实数")
        if len(set(ratios)) != len(ratios):
            raise ExperimentError("nominal_malicious_ratios 不可重复")
        if not isinstance(self.parameters, CIBPParameters):
            raise TypeError("parameters 必须是 CIBPParameters")
        if self.parameters.camouflage_rounds != 5:
            raise ExperimentError("CIBP 伪装阶段固定为 5 轮")

    @property
    def proof_mode(self) -> str:
        return self.experiment.proof_mode

    @property
    def parallelism(self) -> int:
        return self.experiment.parallelism

    @property
    def bootstrap_resamples(self) -> int:
        return self.experiment.bootstrap_resamples

    @property
    def bootstrap_seed(self) -> int:
        return self.experiment.bootstrap_seed

    def malicious_counts(self, dataset: str, worker_count: int) -> tuple[int, ...]:
        """按场景实际参与者数量就近取整，保留至少一个攻击者。"""

        if dataset not in DATASETS:
            raise ExperimentError(f"未知数据集：{dataset}")
        if isinstance(worker_count, bool) or not isinstance(worker_count, int) or worker_count <= 0:
            raise ExperimentError("worker_count 必须是正整数")
        return tuple(
            min(worker_count, max(1, math.floor(ratio * worker_count + 0.5))) for ratio in self.nominal_malicious_ratios
        )

    def as_manifest_fragment(self) -> dict[str, Any]:
        fragment = self.experiment.as_manifest_fragment()
        fragment["payloads"] = list(self.payloads)
        fragment["arms"] = list(self.arms)
        fragment["nominal_malicious_ratios"] = list(self.nominal_malicious_ratios)
        fragment["malicious_count_rule"] = "floor(ratio * worker_count + 0.5)，至少一个攻击者"
        fragment["cibp_parameters"] = self.parameters.as_manifest_fragment()
        fragment.pop("attacks", None)
        fragment.pop("attack_parameters", None)
        return fragment


def _ordered_record(instance: object, fields: tuple[str, ...]) -> dict[str, Any]:
    return {field: getattr(instance, field) for field in fields}


def _readonly(values: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _optional_mean(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def _rate(numerator: BoolArray, denominator: BoolArray) -> float | None:
    count = int(np.count_nonzero(denominator))
    return None if count == 0 else float(np.count_nonzero(numerator & denominator) / count)


def verification_gain(off_forged: float, on_worst: float) -> float | None:
    """计算未截断的验证收益，零分母返回 ``None``。"""

    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (off_forged, on_worst)):
        raise TypeError("cRSE 输入必须是有限非负实数")
    numerator = float(off_forged)
    worst = float(on_worst)
    if not math.isfinite(numerator) or not math.isfinite(worst) or numerator < 0.0 or worst < 0.0:
        raise ValueError("cRSE 输入必须是有限非负实数")
    return None if numerator == 0.0 else (numerator - worst) / numerator


def weight_separation_auc(
    weights: npt.ArrayLike,
    malicious_mask: npt.ArrayLike,
    present: npt.ArrayLike,
) -> float | None:
    """返回随机诚实权重大于随机恶意权重的经验概率，并列计 0.5。"""

    values = np.asarray(weights, dtype=np.float64)
    malicious = np.asarray(malicious_mask, dtype=np.bool_)
    available = np.asarray(present, dtype=np.bool_)
    if values.ndim != 1 or malicious.shape != values.shape or available.shape != values.shape:
        raise ValueError("AUC 输入必须是同长度一维向量")
    if np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("AUC 权重必须为非负有限值")
    honest_values = values[available & ~malicious]
    malicious_values = values[available & malicious]
    if honest_values.size == 0 or malicious_values.size == 0:
        return None
    comparisons = honest_values[:, None] - malicious_values[None, :]
    wins = np.count_nonzero(comparisons > 0.0)
    ties = np.count_nonzero(comparisons == 0.0)
    return float((wins + 0.5 * ties) / comparisons.size)


@dataclass(frozen=True)
class CIBPArmTrace:
    """一个机制分支的公开真值、权重、桶声明和验证轨迹。"""

    arm: str
    reports: FloatArray
    initial_reference: FloatArray
    estimates: FloatArray
    weights: tuple[FloatArray, ...]
    true_labels: tuple[IntArray, ...]
    claimed_labels: tuple[IntArray, ...]
    verified: tuple[BoolArray, ...]
    effective_forgery: tuple[BoolArray, ...]
    valid_updates: tuple[bool, ...]
    history_snapshots: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self) -> None:
        if self.arm not in CIBP_ARMS:
            raise ExperimentError(f"未知 CIBP 机制分支：{self.arm}")
        object.__setattr__(self, "reports", _readonly(self.reports, np.float64))
        object.__setattr__(self, "initial_reference", _readonly(self.initial_reference, np.float64))
        object.__setattr__(self, "estimates", _readonly(self.estimates, np.float64))
        object.__setattr__(self, "weights", tuple(_readonly(value, np.float64) for value in self.weights))
        object.__setattr__(self, "true_labels", tuple(_readonly(value, np.int64) for value in self.true_labels))
        object.__setattr__(self, "claimed_labels", tuple(_readonly(value, np.int64) for value in self.claimed_labels))
        object.__setattr__(self, "verified", tuple(_readonly(value, np.bool_) for value in self.verified))
        object.__setattr__(
            self,
            "effective_forgery",
            tuple(_readonly(value, np.bool_) for value in self.effective_forgery),
        )


@dataclass(frozen=True)
class CIBPRoundMetrics:
    """一个 CIBP 分支的一轮可审计指标。"""

    dataset: str
    payload: str
    arm: str
    trial_id: int
    fold: int
    block: int
    round_number: int
    phase: str
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    round_squared_error: float
    cumulative_crse: float
    burst_crse: float
    forgery_attempt_count: int
    forgery_accept_count: int
    forged_residual_acceptance_rate: float | None
    honest_report_acceptance_rate: float | None
    report_acceptance_rate: float | None
    malicious_weight_share: float | None
    malicious_report_survival_rate: float | None
    mean_label_downshift: float | None
    weight_separation_auc: float | None
    valid_update: bool

    def as_record(self) -> dict[str, Any]:
        return _ordered_record(self, CIBP_ROUND_FIELDS)


@dataclass(frozen=True)
class CIBPTrialMetrics:
    """一个 CIBP 机制分支在完整场景窗口上的汇总。"""

    dataset: str
    payload: str
    arm: str
    trial_id: int
    fold: int
    block: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    cumulative_crse: float
    burst_crse: float
    forgery_attempt_count: int
    forgery_accept_count: int
    forged_residual_acceptance_rate: float | None
    honest_report_acceptance_rate: float | None
    report_acceptance_rate: float | None
    mean_burst_malicious_weight_share: float | None
    mean_burst_malicious_report_survival_rate: float | None
    mean_label_downshift: float | None
    mean_burst_weight_separation_auc: float | None
    invalid_round_rate: float
    uncalculable_weight_share_count: int
    uncalculable_auc_count: int

    def as_record(self) -> dict[str, Any]:
        return _ordered_record(self, CIBP_TRIAL_FIELDS)


@dataclass(frozen=True)
class CIBPPairedMetrics:
    """同一 trial 三机制分支的宽格式配对结果。"""

    dataset: str
    payload: str
    trial_id: int
    fold: int
    block: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    proof_on_forged_cumulative_crse: float
    proof_off_forged_cumulative_crse: float
    proof_on_consistent_cumulative_crse: float
    proof_on_forged_burst_crse: float
    proof_off_forged_burst_crse: float
    proof_on_consistent_burst_crse: float
    proof_on_worst_burst_crse: float
    verification_gain: float | None
    paired_verification_gain: float | None
    proof_on_forged_acceptance_rate: float | None
    proof_off_forged_acceptance_rate: float | None
    proof_on_forged_honest_acceptance_rate: float | None
    proof_off_forged_honest_acceptance_rate: float | None
    proof_on_consistent_honest_acceptance_rate: float | None
    proof_on_forged_malicious_weight_share: float | None
    proof_off_forged_malicious_weight_share: float | None
    proof_on_consistent_malicious_weight_share: float | None
    proof_on_forged_malicious_survival_rate: float | None
    proof_off_forged_malicious_survival_rate: float | None
    proof_on_consistent_malicious_survival_rate: float | None
    proof_on_forged_mean_label_downshift: float | None
    proof_off_forged_mean_label_downshift: float | None
    proof_on_forged_weight_separation_auc: float | None
    proof_off_forged_weight_separation_auc: float | None
    proof_on_consistent_weight_separation_auc: float | None

    def as_record(self) -> dict[str, Any]:
        return _ordered_record(self, CIBP_PAIRED_FIELDS)


@dataclass(frozen=True)
class CIBPSummaryMetrics:
    """CIBP 长格式统计摘要。"""

    dataset: str
    payload: str
    nominal_malicious_ratio: float
    mechanism: str
    metric: str
    trial_count: int
    uncalculable_count: int
    mean: float | None
    sample_std: float | None
    ci95_lower: float | None
    ci95_upper: float | None
    bootstrap_resamples: int
    bootstrap_seed: int

    def as_record(self) -> dict[str, Any]:
        return _ordered_record(self, CIBP_SUMMARY_FIELDS)


@dataclass(frozen=True)
class CIBPProofSample:
    """一个真实 Ristretto255 样例及其绑定验证结论。"""

    dataset: str
    payload: str
    trial_id: int
    nominal_malicious_ratio: float
    sample_type: str
    round_number: int
    worker_id: str
    is_malicious: bool
    witness_kind: str
    claimed_label: int
    proof_label: int
    true_label: int
    proof_on_status: str
    proof_off_status: str
    failure_reason: str | None
    key_seed: int
    witness_encryption_seed: int
    external_encryption_seed: int | None
    proof_seed: int
    ciphertext_digest: str
    external_ciphertext_digest: str
    context_digest: str

    def as_record(self) -> dict[str, Any]:
        return _ordered_record(self, CIBP_PROOF_SAMPLE_FIELDS)


@dataclass(frozen=True)
class CIBPScenarioRun:
    """同一场景三机制分支及其逐轮、逐试验指标。"""

    traces: tuple[CIBPArmTrace, ...]
    round_metrics: tuple[CIBPRoundMetrics, ...]
    trial_metrics: tuple[CIBPTrialMetrics, ...]

    def trace_for(self, arm: str) -> CIBPArmTrace:
        for trace in self.traces:
            if trace.arm == arm:
                return trace
        raise KeyError(arm)


@dataclass(frozen=True)
class CIBPExperimentRun:
    """完整 CIBP 矩阵的内存记录和本地制品目录。"""

    round_metrics: tuple[CIBPRoundMetrics, ...]
    trial_metrics: tuple[CIBPTrialMetrics, ...]
    paired_metrics: tuple[CIBPPairedMetrics, ...]
    summary: tuple[CIBPSummaryMetrics, ...]
    proof_samples: tuple[CIBPProofSample, ...]
    output_directory: Path


@dataclass(frozen=True)
class _CIBPTrialTask:
    """一个数据块内全部 CIBP 载荷、比例和机制的进程任务。"""

    base: BaseScenario
    fold: int
    block: int
    trial_id: int
    config: CIBPConfig
    initial_reference: FloatArray | None = None


@dataclass(frozen=True)
class CIBPProofSource:
    """生成代表性真实证明所需的最小场景来源。"""

    base: BaseScenario
    fold: int
    block: int
    trial_id: int
    initial_reference: FloatArray | None = None


def build_paired_metrics(records: tuple[CIBPTrialMetrics, ...]) -> tuple[CIBPPairedMetrics, ...]:
    """按数据集、载荷、比例和 trial 编号严格配对三机制记录。"""

    groups: dict[tuple[str, str, int, int, int, float, float, str], dict[str, CIBPTrialMetrics]] = {}
    for record in records:
        key = (
            record.dataset,
            record.payload,
            record.trial_id,
            record.fold,
            record.block,
            record.nominal_malicious_ratio,
            record.actual_malicious_ratio,
            record.proof_mode,
        )
        arms = groups.setdefault(key, {})
        if record.arm in arms:
            raise ExperimentError(f"CIBP 配对记录重复：{key}，{record.arm}")
        arms[record.arm] = record
    output: list[CIBPPairedMetrics] = []
    for key in sorted(groups):
        arms = groups[key]
        if set(arms) != set(CIBP_ARMS):
            raise ExperimentError(f"CIBP 配对缺少机制分支：{key}")
        on_forged = arms["proof_on_forged"]
        off_forged = arms["proof_off_forged"]
        consistent = arms["proof_on_consistent"]
        on_worst = max(on_forged.burst_crse, consistent.burst_crse)
        output.append(
            CIBPPairedMetrics(
                dataset=key[0],
                payload=key[1],
                trial_id=key[2],
                fold=key[3],
                block=key[4],
                nominal_malicious_ratio=key[5],
                actual_malicious_ratio=key[6],
                proof_mode=key[7],
                proof_on_forged_cumulative_crse=on_forged.cumulative_crse,
                proof_off_forged_cumulative_crse=off_forged.cumulative_crse,
                proof_on_consistent_cumulative_crse=consistent.cumulative_crse,
                proof_on_forged_burst_crse=on_forged.burst_crse,
                proof_off_forged_burst_crse=off_forged.burst_crse,
                proof_on_consistent_burst_crse=consistent.burst_crse,
                proof_on_worst_burst_crse=on_worst,
                verification_gain=verification_gain(off_forged.burst_crse, on_worst),
                paired_verification_gain=verification_gain(off_forged.burst_crse, on_forged.burst_crse),
                proof_on_forged_acceptance_rate=on_forged.forged_residual_acceptance_rate,
                proof_off_forged_acceptance_rate=off_forged.forged_residual_acceptance_rate,
                proof_on_forged_honest_acceptance_rate=on_forged.honest_report_acceptance_rate,
                proof_off_forged_honest_acceptance_rate=off_forged.honest_report_acceptance_rate,
                proof_on_consistent_honest_acceptance_rate=consistent.honest_report_acceptance_rate,
                proof_on_forged_malicious_weight_share=on_forged.mean_burst_malicious_weight_share,
                proof_off_forged_malicious_weight_share=off_forged.mean_burst_malicious_weight_share,
                proof_on_consistent_malicious_weight_share=consistent.mean_burst_malicious_weight_share,
                proof_on_forged_malicious_survival_rate=on_forged.mean_burst_malicious_report_survival_rate,
                proof_off_forged_malicious_survival_rate=off_forged.mean_burst_malicious_report_survival_rate,
                proof_on_consistent_malicious_survival_rate=consistent.mean_burst_malicious_report_survival_rate,
                proof_on_forged_mean_label_downshift=on_forged.mean_label_downshift,
                proof_off_forged_mean_label_downshift=off_forged.mean_label_downshift,
                proof_on_forged_weight_separation_auc=on_forged.mean_burst_weight_separation_auc,
                proof_off_forged_weight_separation_auc=off_forged.mean_burst_weight_separation_auc,
                proof_on_consistent_weight_separation_auc=consistent.mean_burst_weight_separation_auc,
            )
        )
    return tuple(output)


def _summary_record(
    *,
    dataset: str,
    payload: str,
    nominal_malicious_ratio: float,
    mechanism: str,
    metric: str,
    values: Iterable[float | None],
    resamples: int,
    seed: int,
) -> CIBPSummaryMetrics:
    raw = tuple(values)
    usable = [float(value) for value in raw if value is not None]
    if any(not math.isfinite(value) for value in usable):
        raise ExperimentError("CIBP 摘要包含非有限数值")
    mean = float(np.mean(usable)) if usable else None
    sample_std = float(np.std(usable, ddof=1)) if len(usable) >= 2 else None
    lower, upper = bca_interval(usable, resamples=resamples, seed=seed) if usable else (None, None)
    return CIBPSummaryMetrics(
        dataset=dataset,
        payload=payload,
        nominal_malicious_ratio=nominal_malicious_ratio,
        mechanism=mechanism,
        metric=metric,
        trial_count=len(raw),
        uncalculable_count=len(raw) - len(usable),
        mean=mean,
        sample_std=sample_std,
        ci95_lower=lower,
        ci95_upper=upper,
        bootstrap_resamples=resamples,
        bootstrap_seed=seed,
    )


def summarize_cibp_metrics(
    trial_records: Sequence[CIBPTrialMetrics],
    paired_records: Sequence[CIBPPairedMetrics],
    *,
    resamples: int = 10_000,
    seed: int = 20260901,
) -> tuple[CIBPSummaryMetrics, ...]:
    """分别汇总机制指标和按 trial 配对的验证收益。"""

    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples <= 0:
        raise ExperimentError("bootstrap resamples 必须是正整数")
    trial_groups: dict[tuple[str, str, float, str], list[CIBPTrialMetrics]] = {}
    for trial_record in trial_records:
        trial_key = (
            trial_record.dataset,
            trial_record.payload,
            trial_record.nominal_malicious_ratio,
            trial_record.arm,
        )
        trial_groups.setdefault(trial_key, []).append(trial_record)
    paired_groups: dict[tuple[str, str, float], list[CIBPPairedMetrics]] = {}
    for paired_record in paired_records:
        paired_key = (
            paired_record.dataset,
            paired_record.payload,
            paired_record.nominal_malicious_ratio,
        )
        paired_groups.setdefault(paired_key, []).append(paired_record)
    output: list[CIBPSummaryMetrics] = []
    trial_metrics = (
        "cumulative_crse",
        "burst_crse",
        "forged_residual_acceptance_rate",
        "honest_report_acceptance_rate",
        "report_acceptance_rate",
        "mean_burst_malicious_weight_share",
        "mean_burst_malicious_report_survival_rate",
        "mean_label_downshift",
        "mean_burst_weight_separation_auc",
        "invalid_round_rate",
    )
    for trial_key in sorted(trial_groups):
        trial_group = sorted(trial_groups[trial_key], key=lambda item: item.trial_id)
        for metric in trial_metrics:
            output.append(
                _summary_record(
                    dataset=trial_key[0],
                    payload=trial_key[1],
                    nominal_malicious_ratio=trial_key[2],
                    mechanism=trial_key[3],
                    metric=metric,
                    values=(getattr(record, metric) for record in trial_group),
                    resamples=resamples,
                    seed=seed,
                )
            )
    for paired_key in sorted(paired_groups):
        paired_group = sorted(paired_groups[paired_key], key=lambda item: item.trial_id)
        for metric in ("proof_on_worst_burst_crse", "verification_gain", "paired_verification_gain"):
            output.append(
                _summary_record(
                    dataset=paired_key[0],
                    payload=paired_key[1],
                    nominal_malicious_ratio=paired_key[2],
                    mechanism="paired",
                    metric=metric,
                    values=(getattr(record, metric) for record in paired_group),
                    resamples=resamples,
                    seed=seed,
                )
            )
    return tuple(output)


def _claimed_bins(
    *,
    arm: str,
    true_labels: IntArray,
    cover_labels: IntArray,
    present: BoolArray,
    malicious: BoolArray,
    burst: bool,
    bin_config: ResidualBinConfig,
    true_proxies: FloatArray,
) -> tuple[IntArray, FloatArray, BoolArray]:
    claimed = np.array(true_labels, dtype=np.int64, copy=True)
    proxies = np.array(true_proxies, dtype=np.float64, copy=True)
    effective = np.zeros(present.shape, dtype=np.bool_)
    if burst and arm in ("proof_on_forged", "proof_off_forged"):
        candidates = present & malicious & (true_labels > 0)
        for index in np.flatnonzero(candidates):
            label = min(int(cover_labels[index]), int(true_labels[index]) - 1)
            _lower, upper = bucket_interval(label, bin_config)
            claimed[index] = label
            proxies[index] = float(decode(upper, bin_config.normalization_scale))
            effective[index] = True
    return claimed, proxies, effective


def _run_arm(
    scenario: CIBPScenario,
    arm: str,
    *,
    bin_config: ResidualBinConfig,
    ppch_config: PPCHConfig,
    proof_mode: str,
    trial_id: int,
    nominal_malicious_ratio: float,
    initial_reference_override: FloatArray | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
) -> CIBPArmTrace:
    """执行一个机制分支，支持公开初值和首轮分数初始化。"""

    base = scenario.base
    if initial_reference_override is None:
        if center_mix == 0.0 and not cold_first_score:
            reference = initial_reference(scenario.reports[0], base.present[0], base.truth[0])
        else:
            reference = mixed_initial_reference(
                scenario.reports[0], base.present[0], base.standardized_domains, center_mix
            )
    else:
        reference = np.array(initial_reference_override, dtype=np.float64, copy=True)
        lower, upper = np.asarray(base.standardized_domains, dtype=np.float64).T
        if (
            reference.shape != (base.dimension,)
            or np.any(~np.isfinite(reference))
            or np.any(reference < lower)
            or np.any(reference > upper)
        ):
            raise ExperimentError("initial_reference_override 必须维度匹配、有限且位于公开标准化域内")
    first_reference = np.array(reference, dtype=np.float64, copy=True)
    state = (FirstScoreState if cold_first_score else PPCHState)(base.worker_count, ppch_config)
    estimates: list[FloatArray] = []
    weights: list[FloatArray] = []
    true_labels_by_round: list[IntArray] = []
    claimed_labels_by_round: list[IntArray] = []
    verified_by_round: list[BoolArray] = []
    forgeries_by_round: list[BoolArray] = []
    valid_updates: list[bool] = []
    histories: list[tuple[tuple[float, ...], ...]] = []
    for round_index in range(base.round_count):
        present = np.array(base.present[round_index], dtype=np.bool_, copy=True)
        reports = np.array(scenario.reports[round_index], dtype=np.float64, copy=True)
        _true_exact, true_proxies, true_labels = compute_residual_scores(
            reports,
            present,
            reference,
            bin_config,
        )
        _cover_exact, _cover_proxies, cover_labels = compute_residual_scores(
            np.asarray(scenario.cover_reports[round_index]),
            present,
            reference,
            bin_config,
        )
        claimed_labels, claimed_proxies, effective = _claimed_bins(
            arm=arm,
            true_labels=true_labels,
            cover_labels=cover_labels,
            present=present,
            malicious=scenario.malicious_mask,
            burst=scenario.phases[round_index] == "burst",
            bin_config=bin_config,
            true_proxies=true_proxies,
        )
        verified = present & ~effective if arm == "proof_on_forged" else np.array(present, dtype=np.bool_, copy=True)
        if proof_mode == "full" and arm != "proof_off_forged":
            for worker_index in np.flatnonzero(present):
                uses_cover = bool(effective[worker_index])
                real_sample = _generate_proof_sample(
                    scenario=scenario,
                    sample_type=f"full_{arm}",
                    round_index=round_index,
                    worker_index=int(worker_index),
                    reference=np.asarray(reference),
                    witness_report=np.asarray(
                        scenario.cover_reports[round_index, worker_index]
                        if uses_cover
                        else scenario.reports[round_index, worker_index]
                    ),
                    external_report=np.asarray(scenario.reports[round_index, worker_index]),
                    claimed_label=int(claimed_labels[worker_index]),
                    true_label=int(true_labels[worker_index]),
                    trial_id=trial_id,
                    nominal_malicious_ratio=nominal_malicious_ratio,
                    witness_kind="cover_measurement" if uses_cover else "submitted_measurement",
                    bin_count=bin_config.bin_count,
                )
                verified[worker_index] = bool(
                    real_sample.proof_on_status == "accepted"
                    and real_sample.proof_label == int(claimed_labels[worker_index])
                )
        decision = state.update(
            tuple(float(value) for value in claimed_proxies),
            tuple(bool(value) for value in present),
            tuple(bool(value) for value in verified),
        )
        reference = weighted_update(reports, present, decision.final_weights, reference)
        estimates.append(np.array(reference, dtype=np.float64, copy=True))
        weights.append(np.asarray(decision.final_weights, dtype=np.float64))
        true_labels_by_round.append(true_labels)
        claimed_labels_by_round.append(claimed_labels)
        verified_by_round.append(verified)
        forgeries_by_round.append(effective)
        valid_updates.append(decision.valid_update)
        histories.append(state.history)
    return CIBPArmTrace(
        arm=arm,
        reports=scenario.reports,
        initial_reference=first_reference,
        estimates=np.asarray(estimates, dtype=np.float64),
        weights=tuple(weights),
        true_labels=tuple(true_labels_by_round),
        claimed_labels=tuple(claimed_labels_by_round),
        verified=tuple(verified_by_round),
        effective_forgery=tuple(forgeries_by_round),
        valid_updates=tuple(valid_updates),
        history_snapshots=tuple(histories),
    )


def _metrics_for_trace(
    *,
    scenario: CIBPScenario,
    trace: CIBPArmTrace,
    nominal_malicious_ratio: float,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str,
) -> tuple[tuple[CIBPRoundMetrics, ...], CIBPTrialMetrics]:
    base = scenario.base
    squared_total = 0.0
    squared_burst = 0.0
    rounds: list[CIBPRoundMetrics] = []
    for round_index in range(base.round_count):
        present = base.present[round_index]
        verified = trace.verified[round_index]
        effective = trace.effective_forgery[round_index]
        weights = trace.weights[round_index]
        honest_present = present & ~scenario.malicious_mask
        malicious_present = present & scenario.malicious_mask
        squared_error = float(np.sum(np.square(trace.estimates[round_index] - base.truth[round_index])))
        squared_total += squared_error
        if scenario.phases[round_index] == "burst":
            squared_burst += squared_error
        forgery_attempt_count = int(np.count_nonzero(effective))
        forgery_accept_count = int(np.count_nonzero(effective & verified))
        downshifts = trace.true_labels[round_index][effective] - trace.claimed_labels[round_index][effective]
        survival = _rate(weights > 0.0, malicious_present)
        rounds.append(
            CIBPRoundMetrics(
                dataset=base.dataset,
                payload=scenario.payload,
                arm=trace.arm,
                trial_id=trial_id,
                fold=fold,
                block=block,
                round_number=round_index + 1,
                phase=scenario.phases[round_index],
                nominal_malicious_ratio=nominal_malicious_ratio,
                actual_malicious_ratio=float(np.mean(scenario.malicious_mask)),
                proof_mode=proof_mode,
                round_squared_error=squared_error,
                cumulative_crse=math.sqrt(squared_total),
                burst_crse=math.sqrt(squared_burst),
                forgery_attempt_count=forgery_attempt_count,
                forgery_accept_count=forgery_accept_count,
                forged_residual_acceptance_rate=(
                    None if forgery_attempt_count == 0 else forgery_accept_count / forgery_attempt_count
                ),
                honest_report_acceptance_rate=_rate(verified, honest_present),
                report_acceptance_rate=_rate(verified, present),
                malicious_weight_share=malicious_weight_share(weights, scenario.malicious_mask),
                malicious_report_survival_rate=survival,
                mean_label_downshift=float(np.mean(downshifts)) if downshifts.size else None,
                weight_separation_auc=weight_separation_auc(weights, scenario.malicious_mask, present),
                valid_update=trace.valid_updates[round_index],
            )
        )
    forgery_attempts = sum(record.forgery_attempt_count for record in rounds)
    forgery_accepts = sum(record.forgery_accept_count for record in rounds)
    burst_rows = [record for record in rounds if record.phase == "burst"]
    weight_shares = [record.malicious_weight_share for record in burst_rows]
    auc_values = [record.weight_separation_auc for record in burst_rows]
    trial = CIBPTrialMetrics(
        dataset=base.dataset,
        payload=scenario.payload,
        arm=trace.arm,
        trial_id=trial_id,
        fold=fold,
        block=block,
        nominal_malicious_ratio=nominal_malicious_ratio,
        actual_malicious_ratio=float(np.mean(scenario.malicious_mask)),
        proof_mode=proof_mode,
        cumulative_crse=rounds[-1].cumulative_crse,
        burst_crse=rounds[-1].burst_crse,
        forgery_attempt_count=forgery_attempts,
        forgery_accept_count=forgery_accepts,
        forged_residual_acceptance_rate=(None if forgery_attempts == 0 else forgery_accepts / forgery_attempts),
        honest_report_acceptance_rate=_optional_mean([record.honest_report_acceptance_rate for record in rounds]),
        report_acceptance_rate=_optional_mean([record.report_acceptance_rate for record in rounds]),
        mean_burst_malicious_weight_share=_optional_mean(weight_shares),
        mean_burst_malicious_report_survival_rate=_optional_mean(
            [record.malicious_report_survival_rate for record in burst_rows]
        ),
        mean_label_downshift=_optional_mean([record.mean_label_downshift for record in burst_rows]),
        mean_burst_weight_separation_auc=_optional_mean(auc_values),
        invalid_round_rate=invalid_round_rate(np.asarray(trace.valid_updates, dtype=np.bool_)),
        uncalculable_weight_share_count=sum(value is None for value in weight_shares),
        uncalculable_auc_count=sum(value is None for value in auc_values),
    )
    return tuple(rounds), trial


def execute_cibp_scenario(
    *,
    scenario: CIBPScenario,
    nominal_malicious_ratio: float,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    ppch_config: PPCHConfig | None = None,
    initial_reference_override: FloatArray | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
) -> CIBPScenarioRun:
    """执行同一 CIBP 报告在三种残差验证机制下的配对实验。"""

    if scenario.base.dataset != "stock" and scenario.base.round_count != 15:
        raise ExperimentError("IBRL 与 BMAQ 的 CIBP 实验使用 15 轮场景")
    if proof_mode not in PROOF_MODES:
        raise ExperimentError(f"proof_mode 必须属于 {PROOF_MODES}")
    if not math.isfinite(nominal_malicious_ratio) or not 0.0 < nominal_malicious_ratio <= 1.0:
        raise ExperimentError("名义恶意比例必须位于 (0, 1]")
    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or bin_count <= 0:
        raise ExperimentError("bin_count 必须是正整数")
    effective_ppch = PPCHConfig() if ppch_config is None else ppch_config
    if not isinstance(effective_ppch, PPCHConfig):
        raise TypeError("ppch_config 必须是 PPCHConfig")
    initialization_policy(center_mix, cold_first_score)
    bin_config = ResidualBinConfig.from_standardized_domains(
        scenario.base.standardized_domains,
        bin_count=bin_count,
    )
    traces = tuple(
        _run_arm(
            scenario,
            arm,
            bin_config=bin_config,
            ppch_config=effective_ppch,
            proof_mode=proof_mode,
            trial_id=trial_id,
            nominal_malicious_ratio=nominal_malicious_ratio,
            initial_reference_override=initial_reference_override,
            center_mix=center_mix,
            cold_first_score=cold_first_score,
        )
        for arm in CIBP_ARMS
    )
    rounds: list[CIBPRoundMetrics] = []
    trials: list[CIBPTrialMetrics] = []
    for trace in traces:
        arm_rounds, trial = _metrics_for_trace(
            scenario=scenario,
            trace=trace,
            nominal_malicious_ratio=nominal_malicious_ratio,
            trial_id=trial_id,
            fold=fold,
            block=block,
            proof_mode=proof_mode,
        )
        rounds.extend(arm_rounds)
        trials.append(trial)
    return CIBPScenarioRun(traces=traces, round_metrics=tuple(rounds), trial_metrics=tuple(trials))


def _generate_proof_sample(
    *,
    scenario: CIBPScenario,
    sample_type: str,
    round_index: int,
    worker_index: int,
    reference: FloatArray,
    witness_report: FloatArray,
    external_report: FloatArray,
    claimed_label: int,
    true_label: int,
    trial_id: int,
    nominal_malicious_ratio: float,
    witness_kind: str,
    bin_count: int = 8192,
) -> CIBPProofSample:
    from brptd.proofs import (
        ProofVerificationError,
        build_proof_context,
        verify_residual_bin,
        verify_residual_bin_submission,
    )
    from brptd.proofs.testing import (
        encrypt_measurements_deterministic,
        generate_test_keypair,
        prove_residual_bin_deterministic,
    )

    base = scenario.base
    bin_config = ResidualBinConfig.from_standardized_domains(base.standardized_domains, bin_count=bin_count)
    encoded_truth = tuple(encode(float(value)) for value in reference)
    encoded_witness = tuple(encode(float(value)) for value in witness_report)
    encoded_external = tuple(encode(float(value)) for value in external_report)
    seed_parts = (base.dataset, scenario.payload, trial_id, sample_type, round_index, worker_index)
    key_seed = stable_seed("brptd/cibp-proof-key", *seed_parts)
    witness_encryption_seed = stable_seed("brptd/cibp-proof-witness", *seed_parts)
    proof_seed = stable_seed("brptd/cibp-proof-prover", *seed_parts)
    external_encryption_seed: int | None = None
    keypair = generate_test_keypair(seed=key_seed)
    worker_id = base.worker_ids[worker_index]
    context = build_proof_context(
        task="brptd-cibp-experiment",
        dataset=base.dataset,
        worker=worker_id,
        round_id=round_index + 1,
        truths=encoded_truth,
        etas=bin_config.etas,
        measurement_domains=bin_config.domains,
        delta_bin=bin_config.delta_bin,
        public_key=keypair.public_key,
    )
    witness_batch = encrypt_measurements_deterministic(
        encoded_witness,
        keypair.public_key,
        seed=witness_encryption_seed,
    )
    if encoded_external == encoded_witness:
        external_batch = witness_batch
    else:
        external_encryption_seed = stable_seed("brptd/cibp-proof-external", *seed_parts)
        external_batch = encrypt_measurements_deterministic(
            encoded_external,
            keypair.public_key,
            seed=external_encryption_seed,
        )
    proof = prove_residual_bin_deterministic(
        witness_batch,
        encoded_truth,
        bin_config.etas,
        bin_config.domains,
        bin_config.delta_bin,
        keypair.public_key,
        context,
        seed=proof_seed,
    )
    parsed = verify_residual_bin(
        proof,
        encoded_truth,
        bin_config.etas,
        bin_config.domains,
        bin_config.delta_bin,
        keypair.public_key,
        context,
    )
    failure_reason: str | None = None
    try:
        bound = verify_residual_bin_submission(
            proof,
            external_batch.ciphertexts,
            encoded_truth,
            bin_config.etas,
            bin_config.domains,
            bin_config.delta_bin,
            keypair.public_key,
            context,
        )
        if bound.label != claimed_label:
            raise ProofVerificationError("claimed residual label mismatch")
    except ProofVerificationError as exc:
        proof_on_status = "rejected"
        failure_reason = str(exc)
    else:
        proof_on_status = "accepted"
    proof_off_status = "accepted" if 0 <= claimed_label <= bin_config.max_label else "rejected"
    return CIBPProofSample(
        dataset=base.dataset,
        payload=scenario.payload,
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        sample_type=sample_type,
        round_number=round_index + 1,
        worker_id=worker_id,
        is_malicious=bool(scenario.malicious_mask[worker_index]),
        witness_kind=witness_kind,
        claimed_label=claimed_label,
        proof_label=parsed.label,
        true_label=true_label,
        proof_on_status=proof_on_status,
        proof_off_status=proof_off_status,
        failure_reason=failure_reason,
        key_seed=key_seed,
        witness_encryption_seed=witness_encryption_seed,
        external_encryption_seed=external_encryption_seed,
        proof_seed=proof_seed,
        ciphertext_digest=parsed.ciphertext_digest,
        external_ciphertext_digest=hashlib.sha256(external_batch.ciphertexts).hexdigest(),
        context_digest=parsed.context_digest,
    )


def generate_cibp_proof_samples(
    *,
    scenario: CIBPScenario,
    run: CIBPScenarioRun,
    trial_id: int,
    nominal_malicious_ratio: float,
    bin_count: int = 8192,
) -> tuple[CIBPProofSample, ...]:
    """生成一个条件的诚实、伪造绑定和正确投毒三个真实证明样例。"""

    base = scenario.base
    on_forged = run.trace_for("proof_on_forged")
    consistent = run.trace_for("proof_on_consistent")
    honest_candidates = np.flatnonzero(base.present[0] & ~scenario.malicious_mask)
    if honest_candidates.size == 0:
        raise ExperimentError("首轮不存在可用于真实证明的诚实报告")
    honest_index = int(honest_candidates[0])
    bin_config = ResidualBinConfig.from_standardized_domains(base.standardized_domains, bin_count=bin_count)
    # 稀疏输入允许爆发首轮缺席，按轮序选取实际存在且标签一致的负例。
    for burst_index in range(scenario.parameters.camouflage_rounds, base.round_count):
        burst_reference = np.asarray(on_forged.estimates[burst_index - 1])
        _cover_exact, _cover_proxies, cover_labels = compute_residual_scores(
            np.asarray(scenario.cover_reports[burst_index]),
            np.asarray(base.present[burst_index]),
            burst_reference,
            bin_config,
        )
        forged_candidates = np.flatnonzero(
            on_forged.effective_forgery[burst_index] & (cover_labels == on_forged.claimed_labels[burst_index])
        )
        if forged_candidates.size:
            malicious_index = int(forged_candidates[0])
            break
    else:
        raise ExperimentError("爆发区没有证明标签等于掩护桶的有效伪造样例")
    honest = _generate_proof_sample(
        scenario=scenario,
        sample_type="honest_positive",
        round_index=0,
        worker_index=honest_index,
        reference=on_forged.initial_reference,
        witness_report=np.asarray(scenario.reports[0, honest_index]),
        external_report=np.asarray(scenario.reports[0, honest_index]),
        claimed_label=int(on_forged.claimed_labels[0][honest_index]),
        true_label=int(on_forged.true_labels[0][honest_index]),
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        witness_kind="submitted_measurement",
        bin_count=bin_count,
    )
    forged = _generate_proof_sample(
        scenario=scenario,
        sample_type="forged_binding_negative",
        round_index=burst_index,
        worker_index=malicious_index,
        reference=burst_reference,
        witness_report=np.asarray(scenario.cover_reports[burst_index, malicious_index]),
        external_report=np.asarray(scenario.reports[burst_index, malicious_index]),
        claimed_label=int(on_forged.claimed_labels[burst_index][malicious_index]),
        true_label=int(on_forged.true_labels[burst_index][malicious_index]),
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        witness_kind="cover_measurement",
        bin_count=bin_count,
    )
    consistent_sample = _generate_proof_sample(
        scenario=scenario,
        sample_type="consistent_poison_positive",
        round_index=burst_index,
        worker_index=malicious_index,
        reference=np.asarray(consistent.estimates[burst_index - 1]),
        witness_report=np.asarray(scenario.reports[burst_index, malicious_index]),
        external_report=np.asarray(scenario.reports[burst_index, malicious_index]),
        claimed_label=int(consistent.claimed_labels[burst_index][malicious_index]),
        true_label=int(consistent.true_labels[burst_index][malicious_index]),
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        witness_kind="submitted_measurement",
        bin_count=bin_count,
    )
    samples = (honest, forged, consistent_sample)
    expected = {
        "honest_positive": ("accepted", "accepted"),
        "forged_binding_negative": ("rejected", "accepted"),
        "consistent_poison_positive": ("accepted", "accepted"),
    }
    for sample in samples:
        if (sample.proof_on_status, sample.proof_off_status) != expected[sample.sample_type]:
            raise ExperimentError(f"真实证明样例未满足机制硬验收：{sample.sample_type}")
    if forged.proof_label != forged.claimed_label:
        raise ExperimentError("伪造负例的掩护证明标签与声称桶不一致")
    if forged.ciphertext_digest == forged.external_ciphertext_digest:
        raise ExperimentError("伪造负例未形成外部密文替换")
    return samples


def _execute_cibp_trial(task: _CIBPTrialTask) -> CIBPScenarioRun:
    rounds: list[CIBPRoundMetrics] = []
    trials: list[CIBPTrialMetrics] = []
    traces: list[CIBPArmTrace] = []
    ppch_config = task.config.experiment.ppch_config_for(task.base.dataset)
    counts = task.config.malicious_counts(task.base.dataset, task.base.worker_count)
    for payload in task.config.payloads:
        for nominal_ratio, malicious_count in zip(
            task.config.nominal_malicious_ratios,
            counts,
            strict=True,
        ):
            scenario = build_cibp_scenario(
                task.base,
                payload,
                malicious_count,
                parameters=task.config.parameters,
            )
            result = execute_cibp_scenario(
                scenario=scenario,
                nominal_malicious_ratio=nominal_ratio,
                trial_id=task.trial_id,
                fold=task.fold,
                block=task.block,
                proof_mode=task.config.proof_mode,
                bin_count=task.config.experiment.bin_count,
                ppch_config=ppch_config,
                initial_reference_override=task.initial_reference,
                center_mix=task.config.experiment.bmaq_center_mix if task.base.dataset == "bmaq" else 0.0,
                cold_first_score=task.config.experiment.bmaq_cold_first_score if task.base.dataset == "bmaq" else False,
            )
            rounds.extend(result.round_metrics)
            trials.extend(result.trial_metrics)
            traces.extend(result.traces)
    return CIBPScenarioRun(tuple(traces), tuple(rounds), tuple(trials))


def collect_cibp_source_hashes(scenarios: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """合并场景读取的源数据哈希，并拒绝同路径冲突。"""

    output: dict[str, str] = {}
    for scenario in scenarios:
        values = scenario.get("source_data_hashes", {})
        if not isinstance(values, Mapping):
            raise ExperimentError("场景 source_data_hashes 必须是映射")
        for path, digest in values.items():
            name = str(path)
            value = str(digest)
            if name in output and output[name] != value:
                raise ExperimentError(f"同一源数据路径出现冲突哈希：{name}")
            output[name] = value
    return dict(sorted(output.items()))


def representative_cibp_proof_samples(
    sources: Sequence[CIBPProofSource],
    config: CIBPConfig,
) -> tuple[CIBPProofSample, ...]:
    """每个实际运行的数据集选择最早场景，生成两载荷的真实证明正反例。"""

    if config.proof_mode == "contract":
        return ()
    if not sources:
        raise ExperimentError("真实证明抽样需要至少一个场景")
    selected_sources: dict[str, CIBPProofSource] = {}
    seen: set[tuple[str, int]] = set()
    for source in sorted(sources, key=lambda item: (item.base.dataset, item.trial_id, item.fold, item.block)):
        key = (source.base.dataset, source.trial_id)
        if key in seen:
            raise ExperimentError(f"证明抽样来源包含重复数据集与 trial_id：{key}")
        seen.add(key)
        selected_sources.setdefault(source.base.dataset, source)
    nominal_ratio = min(config.nominal_malicious_ratios, key=lambda ratio: (abs(ratio - 0.3), ratio))
    ratio_index = config.nominal_malicious_ratios.index(nominal_ratio)
    output: list[CIBPProofSample] = []
    for dataset, selected in selected_sources.items():
        malicious_count = config.malicious_counts(dataset, selected.base.worker_count)[ratio_index]
        for payload in config.payloads:
            scenario = build_cibp_scenario(selected.base, payload, malicious_count, parameters=config.parameters)
            sample_run = execute_cibp_scenario(
                scenario=scenario,
                nominal_malicious_ratio=nominal_ratio,
                trial_id=selected.trial_id,
                fold=selected.fold,
                block=selected.block,
                proof_mode="sampled",
                bin_count=config.experiment.bin_count,
                ppch_config=config.experiment.ppch_config_for(dataset),
                initial_reference_override=selected.initial_reference,
                center_mix=config.experiment.bmaq_center_mix if dataset == "bmaq" else 0.0,
                cold_first_score=config.experiment.bmaq_cold_first_score if dataset == "bmaq" else False,
            )
            output.extend(
                generate_cibp_proof_samples(
                    scenario=scenario,
                    run=sample_run,
                    trial_id=selected.trial_id,
                    nominal_malicious_ratio=nominal_ratio,
                    bin_count=config.experiment.bin_count,
                )
            )
    expected_count = len(selected_sources) * len(config.payloads) * 3
    if len(output) != expected_count:
        raise ExperimentError(f"CIBP 真实证明样例数量错误：{len(output)}，期望 {expected_count}")
    return tuple(output)


def _publish_cibp_run(
    *,
    output_directory: Path,
    config: CIBPConfig,
    round_records: tuple[CIBPRoundMetrics, ...],
    trial_records: tuple[CIBPTrialMetrics, ...],
    paired_records: tuple[CIBPPairedMetrics, ...],
    summary_records: tuple[CIBPSummaryMetrics, ...],
    proof_samples: tuple[CIBPProofSample, ...],
    scenarios: tuple[Mapping[str, Any], ...],
) -> CIBPExperimentRun:
    with staged_output_directory(output_directory) as staging:
        write_csv_records(
            staging / "round_metrics.csv",
            CIBP_ROUND_FIELDS,
            (record.as_record() for record in round_records),
        )
        write_csv_records(
            staging / "trial_metrics.csv",
            CIBP_TRIAL_FIELDS,
            (record.as_record() for record in trial_records),
        )
        write_csv_records(
            staging / "paired_metrics.csv",
            CIBP_PAIRED_FIELDS,
            (record.as_record() for record in paired_records),
        )
        write_csv_records(
            staging / "summary.csv",
            CIBP_SUMMARY_FIELDS,
            (record.as_record() for record in summary_records),
        )
        write_csv_records(
            staging / "proof_samples.csv",
            CIBP_PROOF_SAMPLE_FIELDS,
            (record.as_record() for record in proof_samples),
        )
        write_manifest(
            staging / "manifest.json",
            {
                "artifact_schemas": {
                    "paired_metrics.csv": list(CIBP_PAIRED_FIELDS),
                    "proof_samples.csv": list(CIBP_PROOF_SAMPLE_FIELDS),
                    "round_metrics.csv": list(CIBP_ROUND_FIELDS),
                    "summary.csv": list(CIBP_SUMMARY_FIELDS),
                    "trial_metrics.csv": list(CIBP_TRIAL_FIELDS),
                },
                "code_commit": _git_commit(),
                "config": config.as_manifest_fragment(),
                "dependency_versions": _dependency_versions(),
                "failure_reasons": [],
                "mechanism_contract": {
                    "proof_on_forged": "绑定失败时整份报告拒绝并以零贡献推进历史",
                    "proof_off_forged": "仅检查桶标签范围的非安全实验消融",
                    "proof_on_consistent": "投毒测量提交正确残差桶并交由 PP-CH 筛选",
                },
                "metric_definitions": {
                    "burst_crse": "sqrt(sum_{round=6..t,dimension}(estimate-truth)^2)",
                    "cumulative_crse": "sqrt(sum_{round=1..t,dimension}(estimate-truth)^2)",
                    "round_squared_error": "sum_dimension((estimate-truth)^2)",
                    "verification_gain": "(off_forged-on_worst)/off_forged，不截断，零分母为 null",
                    "paired_verification_gain": "(off_forged-on_forged)/off_forged，不截断，零分母为 null",
                    "weight_separation_auc": "P(weight_honest>weight_malicious)，并列计 0.5",
                },
                "proof_mode": config.proof_mode,
                "proof_sample_contract": {
                    "expected_count": len(proof_samples),
                    "sampled_condition": "每数据集最早场景，各载荷取已配置比例中最接近 30% 的条件",
                },
                "proof_samples": [record.as_record() for record in proof_samples],
                "record_counts": {
                    "paired_metrics": len(paired_records),
                    "proof_samples": len(proof_samples),
                    "round_metrics": len(round_records),
                    "summary": len(summary_records),
                    "trial_metrics": len(trial_records),
                },
                "scenarios": list(scenarios),
                "seed_derivation_namespaces": {
                    "honest_noise": "brptd/honest-noise",
                    "identity": "brptd/identity",
                    "malicious_report_root": "brptd/malicious-report",
                    "payload_report": "brptd/attack-report",
                    "proof_external_encryption": "brptd/cibp-proof-external",
                    "proof_generation": "brptd/cibp-proof-prover",
                    "proof_key": "brptd/cibp-proof-key",
                    "proof_witness_encryption": "brptd/cibp-proof-witness",
                },
                "source_data_hashes": collect_cibp_source_hashes(scenarios),
            },
        )
    return CIBPExperimentRun(
        round_metrics=round_records,
        trial_metrics=trial_records,
        paired_metrics=paired_records,
        summary=summary_records,
        proof_samples=proof_samples,
        output_directory=output_directory,
    )


def run_cibp_matrix(
    *,
    dataset: str,
    data_path: str | Path,
    output_directory: str | Path,
    config: CIBPConfig | None = None,
) -> CIBPExperimentRun:
    """从本次提供的本地输入生成场景，执行两载荷与三机制。"""

    effective_config = CIBPConfig() if config is None else config
    if not isinstance(effective_config, CIBPConfig):
        raise TypeError("config 必须是 CIBPConfig")
    inputs = scenarios_from_data(
        dataset=dataset,
        data_path=Path(data_path),
        config=effective_config.experiment,
        rounds=None if dataset == "stock" else 15,
    )
    if not inputs:
        raise ExperimentError("CIBP 输入没有可运行场景")
    tasks: list[_CIBPTrialTask] = []
    scenario_records: list[Mapping[str, Any]] = []
    for item in inputs:
        base = item.base
        counts = effective_config.malicious_counts(base.dataset, base.worker_count)
        for nominal_ratio, malicious_count in zip(effective_config.nominal_malicious_ratios, counts, strict=True):
            mask = base.malicious_mask(malicious_count)
            scenario_records.append(
                {
                    **dict(item.metadata),
                    "dataset": base.dataset,
                    "fold": item.fold,
                    "block": item.block,
                    "trial_id": item.trial_id,
                    "worker_count": base.worker_count,
                    "round_count": base.round_count,
                    "actual_malicious_ratio": malicious_count / base.worker_count,
                    "malicious_count": malicious_count,
                    "malicious_worker_ids": [base.worker_ids[index] for index in np.flatnonzero(mask)],
                    "nominal_malicious_ratio": nominal_ratio,
                    "payload_report_seeds": {
                        payload: base.attack_seed(payload) for payload in effective_config.payloads
                    },
                }
            )
        tasks.append(
            _CIBPTrialTask(base, item.fold, item.block, item.trial_id, effective_config, item.initial_reference)
        )
    round_records: list[CIBPRoundMetrics] = []
    trial_records: list[CIBPTrialMetrics] = []
    for result in _ordered_parallel_map(_execute_cibp_trial, tasks, parallelism=effective_config.parallelism):
        round_records.extend(result.round_metrics)
        trial_records.extend(result.trial_metrics)
    expected_pairs = len(tasks) * len(effective_config.payloads) * len(effective_config.nominal_malicious_ratios)
    expected_rounds = (
        sum(task.base.round_count for task in tasks)
        * len(effective_config.payloads)
        * len(effective_config.nominal_malicious_ratios)
        * len(CIBP_ARMS)
    )
    if len(round_records) != expected_rounds or len(trial_records) != expected_pairs * len(CIBP_ARMS):
        raise ExperimentError(f"CIBP 矩阵记录数量错误：round={len(round_records)}，trial={len(trial_records)}")
    paired_records = build_paired_metrics(tuple(trial_records))
    if len(paired_records) != expected_pairs:
        raise ExperimentError(f"CIBP 配对记录数量错误：{len(paired_records)}")
    summary_records = summarize_cibp_metrics(
        trial_records,
        paired_records,
        resamples=effective_config.bootstrap_resamples,
        seed=effective_config.bootstrap_seed,
    )
    proof_sources = tuple(
        CIBPProofSource(task.base, task.fold, task.block, task.trial_id, task.initial_reference) for task in tasks
    )
    proof_samples = representative_cibp_proof_samples(proof_sources, effective_config)
    return _publish_cibp_run(
        output_directory=Path(output_directory),
        config=effective_config,
        round_records=tuple(round_records),
        trial_records=tuple(trial_records),
        paired_records=paired_records,
        summary_records=summary_records,
        proof_samples=proof_samples,
        scenarios=tuple(scenario_records),
    )


__all__ = [
    "CIBP_ARMS",
    "CIBP_NOMINAL_RATIOS",
    "CIBP_PAIRED_FIELDS",
    "CIBP_PROOF_SAMPLE_FIELDS",
    "CIBP_ROUND_FIELDS",
    "CIBP_SUMMARY_FIELDS",
    "CIBP_TRIAL_FIELDS",
    "CIBPArmTrace",
    "CIBPConfig",
    "CIBPExperimentRun",
    "CIBPPairedMetrics",
    "CIBPProofSample",
    "CIBPProofSource",
    "CIBPRoundMetrics",
    "CIBPScenarioRun",
    "CIBPSummaryMetrics",
    "CIBPTrialMetrics",
    "build_paired_metrics",
    "collect_cibp_source_hashes",
    "execute_cibp_scenario",
    "generate_cibp_proof_samples",
    "representative_cibp_proof_samples",
    "run_cibp_matrix",
    "summarize_cibp_metrics",
    "verification_gain",
    "weight_separation_auc",
]

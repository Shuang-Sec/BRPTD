"""CIBP 十方案共享场景执行与输入一致性审计。"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from brptd.artifacts import staged_output_directory, write_csv_records, write_manifest
from brptd.baselines import BASELINE_NAMES, BaselineContext, BaselineTrace, run_baseline
from brptd.cibp_comparison_metrics import (
    BASELINE_SUMMARY_METRICS,
    CIBP_BASELINE_PAIRED_FIELDS,
    CIBP_COMPARISON_ROUND_FIELDS,
    CIBP_COMPARISON_SCHEMES,
    CIBP_COMPARISON_SUMMARY_FIELDS,
    CIBP_COMPARISON_TRIAL_FIELDS,
    EXECUTION_MODEL_BY_SCHEME,
    SCHEME_SUMMARY_METRICS,
    VALIDATION_SUMMARY_METRICS,
    CIBPBaselinePairedMetrics,
    CIBPComparisonRoundMetrics,
    CIBPComparisonSummaryMetrics,
    CIBPComparisonTrialMetrics,
    ValidationPairRecord,
    build_baseline_paired_metrics,
    crse_prefixes,
    summarize_cibp_comparison,
)
from brptd.metrics import invalid_round_rate, malicious_weight_share
from brptd.robustness import PPCHConfig
from brptd.simulation import CIBP_PAYLOADS, BaseScenario, CIBPScenario, build_cibp_scenario

from .cibp import (
    CIBP_PAIRED_FIELDS,
    CIBP_PROOF_SAMPLE_FIELDS,
    CIBPConfig,
    CIBPPairedMetrics,
    CIBPProofSample,
    CIBPProofSource,
    CIBPRoundMetrics,
    CIBPTrialMetrics,
    build_paired_metrics,
    collect_cibp_source_hashes,
    execute_cibp_scenario,
    representative_cibp_proof_samples,
    weight_separation_auc,
)
from .inputs import scenarios_from_data
from .runner import (
    ExperimentError,
    _dependency_versions,
    _git_commit,
    _ordered_parallel_map,
)

_DATASETS = ("ibrl", "bmaq", "stock")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_CAMOUFLAGE_ROUNDS = 5
_BASELINE_INPUTS_EXCLUDE = ("truth", "malicious_mask", "payload", "claimed_bins", "proofs")
_BASELINE_PARAMETER_SUMMARY: Mapping[str, Mapping[str, Any]] = {
    "opttf": {"eta": 20, "eps": 6.0, "tol": 1e-6},
    "tdadp": {"risk_threshold_percentile": 75},
    "eptd": {"alpha": 0.7, "iterations": 20},
    "blind": {"clusters": 2, "outlier_threshold": 1.0, "iterations": 20},
    "rctd": {"lambda": 0.6, "iterations": 20},
    "tgtd": {"group_count": "baseline_context.parameters", "decay": "baseline_context.parameters"},
    "iptd": {"execution": "causal_prefix"},
}


@dataclass(frozen=True)
class CIBPComparisonConfig:
    """复用 CIBP 配置并锁定完整十方案集合。"""

    cibp: CIBPConfig = field(default_factory=CIBPConfig)
    schemes: tuple[str, ...] = CIBP_COMPARISON_SCHEMES

    def __post_init__(self) -> None:
        if not isinstance(self.cibp, CIBPConfig):
            raise TypeError("cibp 必须是 CIBPConfig")
        if self.schemes != CIBP_COMPARISON_SCHEMES:
            raise ExperimentError("CIBP 完整对比固定使用三个 BRPTD 机制和七个外部基线")

    @property
    def proof_mode(self) -> str:
        return self.cibp.proof_mode

    @property
    def parallelism(self) -> int:
        return self.cibp.parallelism

    @property
    def bootstrap_resamples(self) -> int:
        return self.cibp.bootstrap_resamples

    @property
    def bootstrap_seed(self) -> int:
        return self.cibp.bootstrap_seed

    def as_manifest_fragment(self) -> dict[str, Any]:
        """在新的 CIBP 清单片段上附加固定方案顺序。"""

        fragment = self.cibp.as_manifest_fragment()
        fragment["schemes"] = list(self.schemes)
        return fragment


@dataclass(frozen=True)
class CIBPScenarioInputAudit:
    """记录十方案执行期间持续核验的共享输入摘要。"""

    dataset: str
    payload: str
    trial_id: int
    nominal_malicious_ratio: float
    malicious_count: int
    reports_digest: str
    present_digest: str
    initial_reference_digest: str
    checked_schemes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.dataset not in _DATASETS:
            raise ExperimentError(f"dataset 必须属于 {_DATASETS}")
        if self.payload not in CIBP_PAYLOADS:
            raise ExperimentError(f"payload 必须属于 {CIBP_PAYLOADS}")
        if isinstance(self.trial_id, bool) or not isinstance(self.trial_id, int) or self.trial_id < 0:
            raise ExperimentError("trial_id 必须是非负整数")
        ratio = self.nominal_malicious_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(float(ratio))
            or not 0.0 < float(ratio) <= 1.0
        ):
            raise ExperimentError("nominal_malicious_ratio 必须是位于 (0, 1] 的有限实数")
        if (
            isinstance(self.malicious_count, bool)
            or not isinstance(self.malicious_count, int)
            or self.malicious_count <= 0
        ):
            raise ExperimentError("malicious_count 必须是正整数")
        for name, digest in (
            ("reports_digest", self.reports_digest),
            ("present_digest", self.present_digest),
            ("initial_reference_digest", self.initial_reference_digest),
        ):
            if not isinstance(digest, str) or _SHA256_PATTERN.fullmatch(digest) is None:
                raise ExperimentError(f"{name} 必须是 64 位小写十六进制 SHA256")
        if self.checked_schemes != CIBP_COMPARISON_SCHEMES:
            raise ExperimentError("checked_schemes 必须精确包含固定十方案")

    def as_record(self) -> dict[str, Any]:
        """按固定字段顺序返回可序列化审计记录。"""

        return {
            "dataset": self.dataset,
            "payload": self.payload,
            "trial_id": self.trial_id,
            "nominal_malicious_ratio": self.nominal_malicious_ratio,
            "malicious_count": self.malicious_count,
            "reports_digest": self.reports_digest,
            "present_digest": self.present_digest,
            "initial_reference_digest": self.initial_reference_digest,
            "checked_schemes": list(self.checked_schemes),
        }


@dataclass(frozen=True)
class CIBPComparisonScenarioRun:
    """一个共享 CIBP 场景的十方案指标与配对结果。"""

    round_metrics: tuple[CIBPComparisonRoundMetrics, ...]
    trial_metrics: tuple[CIBPComparisonTrialMetrics, ...]
    validation_paired_metrics: tuple[CIBPPairedMetrics, ...]
    baseline_paired_metrics: tuple[CIBPBaselinePairedMetrics, ...]
    input_audit: CIBPScenarioInputAudit


@dataclass(frozen=True)
class CIBPComparisonExperimentRun:
    """完整 CIBP 十方案矩阵的内存记录与已发布目录。"""

    round_metrics: tuple[CIBPComparisonRoundMetrics, ...]
    trial_metrics: tuple[CIBPComparisonTrialMetrics, ...]
    validation_paired_metrics: tuple[CIBPPairedMetrics, ...]
    baseline_paired_metrics: tuple[CIBPBaselinePairedMetrics, ...]
    summary: tuple[CIBPComparisonSummaryMetrics, ...]
    proof_samples: tuple[CIBPProofSample, ...]
    output_directory: Path


@dataclass(frozen=True)
class _CIBPComparisonTrialTask:
    """一个真实数据块内全部载荷和比例的可序列化进程任务。"""

    base: BaseScenario
    fold: int
    block: int
    trial_id: int
    source_manifest: Mapping[str, Any]
    config: CIBPComparisonConfig
    baseline_context: BaselineContext | None = None
    initial_reference: npt.NDArray[np.float64] | None = None


@dataclass(frozen=True)
class _CIBPComparisonTaskRun:
    """单个数据块内各载荷和恶意比例的对比记录。"""

    round_metrics: tuple[CIBPComparisonRoundMetrics, ...]
    trial_metrics: tuple[CIBPComparisonTrialMetrics, ...]
    validation_paired_metrics: tuple[CIBPPairedMetrics, ...]
    baseline_paired_metrics: tuple[CIBPBaselinePairedMetrics, ...]
    input_audits: tuple[CIBPScenarioInputAudit, ...]


def _readonly(values: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    """返回具有独立存储且禁止写入的指定类型数组。"""

    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _array_digest(values: npt.ArrayLike) -> str:
    """计算同时绑定数据类型、形状与 C 序字节的 SHA256。"""

    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _run_external_baseline(
    name: str,
    reports: npt.ArrayLike,
    present: npt.ArrayLike,
    initial_reference: npt.ArrayLike,
    *,
    context: BaselineContext | None = None,
) -> BaselineTrace:
    """通过不含任何评估信息的固定边界运行外部基线。"""

    return run_baseline(name, reports, present, initial_reference, context=context)


def _optional_mean(values: Sequence[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def _map_brptd_round(record: CIBPRoundMetrics) -> CIBPComparisonRoundMetrics:
    """逐项保真映射一条现有 BRPTD 轮次记录。"""

    return CIBPComparisonRoundMetrics(
        dataset=record.dataset,
        payload=record.payload,
        scheme=f"brptd_{record.arm}",
        trial_id=record.trial_id,
        fold=record.fold,
        block=record.block,
        round_number=record.round_number,
        phase=record.phase,
        nominal_malicious_ratio=record.nominal_malicious_ratio,
        actual_malicious_ratio=record.actual_malicious_ratio,
        proof_mode=record.proof_mode,
        execution_model="online",
        round_squared_error=record.round_squared_error,
        cumulative_crse=record.cumulative_crse,
        burst_crse=record.burst_crse,
        forgery_attempt_count=record.forgery_attempt_count,
        forgery_accept_count=record.forgery_accept_count,
        forged_residual_acceptance_rate=record.forged_residual_acceptance_rate,
        honest_report_acceptance_rate=record.honest_report_acceptance_rate,
        report_acceptance_rate=record.report_acceptance_rate,
        malicious_weight_share=record.malicious_weight_share,
        malicious_report_survival_rate=record.malicious_report_survival_rate,
        mean_label_downshift=record.mean_label_downshift,
        weight_separation_auc=record.weight_separation_auc,
        valid_update=record.valid_update,
    )


def _map_brptd_trial(record: CIBPTrialMetrics) -> CIBPComparisonTrialMetrics:
    """逐项保真映射一条现有 BRPTD 试验记录。"""

    return CIBPComparisonTrialMetrics(
        dataset=record.dataset,
        payload=record.payload,
        scheme=f"brptd_{record.arm}",
        trial_id=record.trial_id,
        fold=record.fold,
        block=record.block,
        nominal_malicious_ratio=record.nominal_malicious_ratio,
        actual_malicious_ratio=record.actual_malicious_ratio,
        proof_mode=record.proof_mode,
        execution_model="online",
        cumulative_crse=record.cumulative_crse,
        burst_crse=record.burst_crse,
        forgery_attempt_count=record.forgery_attempt_count,
        forgery_accept_count=record.forgery_accept_count,
        forged_residual_acceptance_rate=record.forged_residual_acceptance_rate,
        honest_report_acceptance_rate=record.honest_report_acceptance_rate,
        report_acceptance_rate=record.report_acceptance_rate,
        mean_burst_malicious_weight_share=record.mean_burst_malicious_weight_share,
        mean_burst_malicious_report_survival_rate=record.mean_burst_malicious_report_survival_rate,
        mean_label_downshift=record.mean_label_downshift,
        mean_burst_weight_separation_auc=record.mean_burst_weight_separation_auc,
        invalid_round_rate=record.invalid_round_rate,
        uncalculable_weight_share_count=record.uncalculable_weight_share_count,
        uncalculable_auc_count=record.uncalculable_auc_count,
    )


def _baseline_metrics(
    *,
    name: str,
    trace: BaselineTrace,
    scenario: CIBPScenario,
    nominal_malicious_ratio: float,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str,
) -> tuple[tuple[CIBPComparisonRoundMetrics, ...], CIBPComparisonTrialMetrics]:
    """仅在基线运行结束后用真值和恶意身份生成评估指标。"""

    expected_execution_model = EXECUTION_MODEL_BY_SCHEME[name]
    if trace.execution_model != expected_execution_model:
        raise ExperimentError(
            f"基线 {name} 的 execution_model 必须为 {expected_execution_model}，实际为 {trace.execution_model}"
        )
    squared_errors, cumulative_crse, burst_crse = crse_prefixes(
        trace.estimates,
        scenario.base.truth,
        camouflage_rounds=_CAMOUFLAGE_ROUNDS,
    )
    actual_ratio = float(np.mean(scenario.malicious_mask))
    rounds: list[CIBPComparisonRoundMetrics] = []
    for round_index, (
        squared_error,
        cumulative,
        burst,
        weights,
        valid_update,
    ) in enumerate(
        zip(
            squared_errors,
            cumulative_crse,
            burst_crse,
            trace.round_weights,
            trace.valid_updates,
            strict=True,
        )
    ):
        present = scenario.base.present[round_index]
        share = None if weights is None else malicious_weight_share(weights, scenario.malicious_mask)
        auc = None if weights is None else weight_separation_auc(weights, scenario.malicious_mask, present)
        rounds.append(
            CIBPComparisonRoundMetrics(
                dataset=scenario.base.dataset,
                payload=scenario.payload,
                scheme=name,
                trial_id=trial_id,
                fold=fold,
                block=block,
                round_number=round_index + 1,
                phase=scenario.phases[round_index],
                nominal_malicious_ratio=nominal_malicious_ratio,
                actual_malicious_ratio=actual_ratio,
                proof_mode=proof_mode,
                execution_model=trace.execution_model,
                round_squared_error=squared_error,
                cumulative_crse=cumulative,
                burst_crse=burst,
                forgery_attempt_count=None,
                forgery_accept_count=None,
                forged_residual_acceptance_rate=None,
                honest_report_acceptance_rate=None,
                report_acceptance_rate=None,
                malicious_weight_share=share,
                malicious_report_survival_rate=None,
                mean_label_downshift=None,
                weight_separation_auc=auc,
                valid_update=valid_update,
            )
        )
    burst_rows = rounds[_CAMOUFLAGE_ROUNDS:]
    burst_weight_shares = [row.malicious_weight_share for row in burst_rows]
    burst_aucs = [row.weight_separation_auc for row in burst_rows]
    trial = CIBPComparisonTrialMetrics(
        dataset=scenario.base.dataset,
        payload=scenario.payload,
        scheme=name,
        trial_id=trial_id,
        fold=fold,
        block=block,
        nominal_malicious_ratio=nominal_malicious_ratio,
        actual_malicious_ratio=actual_ratio,
        proof_mode=proof_mode,
        execution_model=trace.execution_model,
        cumulative_crse=rounds[-1].cumulative_crse,
        burst_crse=rounds[-1].burst_crse,
        forgery_attempt_count=None,
        forgery_accept_count=None,
        forged_residual_acceptance_rate=None,
        honest_report_acceptance_rate=None,
        report_acceptance_rate=None,
        mean_burst_malicious_weight_share=_optional_mean(burst_weight_shares),
        mean_burst_malicious_report_survival_rate=None,
        mean_label_downshift=None,
        mean_burst_weight_separation_auc=_optional_mean(burst_aucs),
        invalid_round_rate=invalid_round_rate(trace.valid_updates),
        uncalculable_weight_share_count=sum(value is None for value in burst_weight_shares),
        uncalculable_auc_count=sum(value is None for value in burst_aucs),
    )
    return tuple(rounds), trial


def _scenario_source_digests(scenario: CIBPScenario) -> tuple[str, str]:
    return (
        _array_digest(scenario.reports),
        _array_digest(scenario.base.present),
    )


def _shared_input_digests(
    scenario: CIBPScenario,
    initial_reference: npt.ArrayLike,
) -> tuple[str, str, str]:
    reports_digest, present_digest = _scenario_source_digests(scenario)
    return (
        reports_digest,
        present_digest,
        _array_digest(initial_reference),
    )


def _require_unchanged_shared_inputs(
    *,
    scenario: CIBPScenario,
    initial_reference: npt.ArrayLike,
    expected: tuple[str, str, str],
    boundary: str,
) -> None:
    if _shared_input_digests(scenario, initial_reference) != expected:
        raise ExperimentError(f"{boundary}检测到 CIBP 共享输入发生变化")


def _validate_scenario_result_sizes(
    *,
    round_count: int,
    round_metrics: Sequence[CIBPComparisonRoundMetrics],
    trial_metrics: Sequence[CIBPComparisonTrialMetrics],
    validation_pairs: Sequence[CIBPPairedMetrics],
    baseline_pairs: Sequence[CIBPBaselinePairedMetrics],
) -> None:
    actual = (
        len(round_metrics),
        len(trial_metrics),
        len(validation_pairs),
        len(baseline_pairs),
    )
    expected = (round_count * len(CIBP_COMPARISON_SCHEMES), len(CIBP_COMPARISON_SCHEMES), 1, len(BASELINE_NAMES))
    if actual != expected:
        raise ExperimentError(
            f"单个 CIBP 对比场景记录规模必须为 round/trial/validation_pair/baseline_pair={expected}，实际为 {actual}"
        )


def execute_cibp_comparison_scenario(
    *,
    scenario: CIBPScenario,
    nominal_malicious_ratio: float,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    ppch_config: PPCHConfig | None = None,
    schemes: tuple[str, ...] = CIBP_COMPARISON_SCHEMES,
    baseline_context: BaselineContext | None = None,
    initial_reference_override: npt.NDArray[np.float64] | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
) -> CIBPComparisonScenarioRun:
    """让三种 BRPTD 机制和七个外部基线消费同一冻结场景。"""

    if schemes != CIBP_COMPARISON_SCHEMES:
        raise ExperimentError("CIBP 完整对比固定使用十方案且顺序不可替换")
    if scenario.parameters.camouflage_rounds != _CAMOUFLAGE_ROUNDS:
        raise ExperimentError("CIBP 完整对比伪装阶段固定为 5 轮")
    source_digests = _scenario_source_digests(scenario)
    try:
        cibp_run = execute_cibp_scenario(
            scenario=scenario,
            nominal_malicious_ratio=nominal_malicious_ratio,
            trial_id=trial_id,
            fold=fold,
            block=block,
            proof_mode=proof_mode,
            bin_count=bin_count,
            ppch_config=ppch_config,
            initial_reference_override=initial_reference_override,
            center_mix=center_mix,
            cold_first_score=cold_first_score,
        )
    finally:
        if _scenario_source_digests(scenario) != source_digests:
            raise ExperimentError("BRPTD 执行期间检测到 CIBP 共享输入发生变化")
    round_metrics = [_map_brptd_round(record) for record in cibp_run.round_metrics]
    trial_metrics = [_map_brptd_trial(record) for record in cibp_run.trial_metrics]
    validation_pairs = build_paired_metrics(cibp_run.trial_metrics)

    initial_reference = cibp_run.trace_for("proof_on_forged").initial_reference
    expected_digests = _shared_input_digests(scenario, initial_reference)
    for name in BASELINE_NAMES:
        _require_unchanged_shared_inputs(
            scenario=scenario,
            initial_reference=initial_reference,
            expected=expected_digests,
            boundary=f"运行基线 {name} 前",
        )
        try:
            trace = _run_external_baseline(
                name,
                _readonly(scenario.reports, np.float64),
                _readonly(scenario.base.present, np.bool_),
                _readonly(initial_reference, np.float64),
                context=baseline_context,
            )
        finally:
            _require_unchanged_shared_inputs(
                scenario=scenario,
                initial_reference=initial_reference,
                expected=expected_digests,
                boundary=f"运行基线 {name} 后",
            )
        baseline_rounds, baseline_trial = _baseline_metrics(
            name=name,
            trace=trace,
            scenario=scenario,
            nominal_malicious_ratio=nominal_malicious_ratio,
            trial_id=trial_id,
            fold=fold,
            block=block,
            proof_mode=proof_mode,
        )
        round_metrics.extend(baseline_rounds)
        trial_metrics.append(baseline_trial)

    baseline_pairs = build_baseline_paired_metrics(trial_metrics)
    _validate_scenario_result_sizes(
        round_count=scenario.base.round_count,
        round_metrics=round_metrics,
        trial_metrics=trial_metrics,
        validation_pairs=validation_pairs,
        baseline_pairs=baseline_pairs,
    )
    audit = CIBPScenarioInputAudit(
        dataset=scenario.base.dataset,
        payload=scenario.payload,
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        malicious_count=int(np.count_nonzero(scenario.malicious_mask)),
        reports_digest=expected_digests[0],
        present_digest=expected_digests[1],
        initial_reference_digest=expected_digests[2],
        checked_schemes=CIBP_COMPARISON_SCHEMES,
    )
    return CIBPComparisonScenarioRun(
        round_metrics=tuple(round_metrics),
        trial_metrics=tuple(trial_metrics),
        validation_paired_metrics=validation_pairs,
        baseline_paired_metrics=baseline_pairs,
        input_audit=audit,
    )


def _execute_cibp_comparison_trial(task: _CIBPComparisonTrialTask) -> _CIBPComparisonTaskRun:
    """执行一个数据块内两个载荷与各配置恶意比例。"""

    rounds: list[CIBPComparisonRoundMetrics] = []
    trials: list[CIBPComparisonTrialMetrics] = []
    validation_pairs: list[CIBPPairedMetrics] = []
    baseline_pairs: list[CIBPBaselinePairedMetrics] = []
    audits: list[CIBPScenarioInputAudit] = []
    cibp_config = task.config.cibp
    malicious_counts = cibp_config.malicious_counts(task.base.dataset, task.base.worker_count)
    ppch_config = cibp_config.experiment.ppch_config_for(task.base.dataset)
    for payload in cibp_config.payloads:
        for nominal_ratio, malicious_count in zip(
            cibp_config.nominal_malicious_ratios,
            malicious_counts,
            strict=True,
        ):
            scenario = build_cibp_scenario(
                task.base,
                payload,
                malicious_count,
                parameters=cibp_config.parameters,
            )
            result = execute_cibp_comparison_scenario(
                scenario=scenario,
                nominal_malicious_ratio=nominal_ratio,
                trial_id=task.trial_id,
                fold=task.fold,
                block=task.block,
                proof_mode=task.config.proof_mode,
                bin_count=cibp_config.experiment.bin_count,
                ppch_config=ppch_config,
                schemes=task.config.schemes,
                baseline_context=task.baseline_context,
                initial_reference_override=task.initial_reference,
                center_mix=cibp_config.experiment.bmaq_center_mix if task.base.dataset == "bmaq" else 0.0,
                cold_first_score=cibp_config.experiment.bmaq_cold_first_score if task.base.dataset == "bmaq" else False,
            )
            rounds.extend(result.round_metrics)
            trials.extend(result.trial_metrics)
            validation_pairs.extend(result.validation_paired_metrics)
            baseline_pairs.extend(result.baseline_paired_metrics)
            audits.append(result.input_audit)

    actual = (
        len(rounds),
        len(trials),
        len(validation_pairs),
        len(baseline_pairs),
        len(audits),
    )
    scene_count = len(cibp_config.payloads) * len(cibp_config.nominal_malicious_ratios)
    expected = (
        scene_count * task.base.round_count * len(CIBP_COMPARISON_SCHEMES),
        scene_count * len(CIBP_COMPARISON_SCHEMES),
        scene_count,
        scene_count * len(BASELINE_NAMES),
        scene_count,
    )
    if actual != expected:
        raise ExperimentError(
            "单个 CIBP 对比数据块记录规模必须为 "
            f"round/trial/validation_pair/baseline_pair/audit={expected}，实际为 {actual}"
        )
    return _CIBPComparisonTaskRun(
        round_metrics=tuple(rounds),
        trial_metrics=tuple(trials),
        validation_paired_metrics=tuple(validation_pairs),
        baseline_paired_metrics=tuple(baseline_pairs),
        input_audits=tuple(audits),
    )


_ScenarioKey = tuple[str, str, float, int]


class _ScenarioKeyRecord(Protocol):
    @property
    def dataset(self) -> str: ...

    @property
    def payload(self) -> str: ...

    @property
    def nominal_malicious_ratio(self) -> float: ...

    @property
    def trial_id(self) -> int: ...


class _ScenarioMetadataRecord(_ScenarioKeyRecord, Protocol):
    @property
    def fold(self) -> int: ...

    @property
    def block(self) -> int: ...

    @property
    def actual_malicious_ratio(self) -> float: ...


@dataclass(frozen=True)
class _ScenarioContract:
    fold: int
    block: int
    actual_malicious_ratio: float
    malicious_count: int
    round_count: int


def _record_scenario_key(record: _ScenarioKeyRecord) -> _ScenarioKey:
    return (
        str(record.dataset),
        str(record.payload),
        float(record.nominal_malicious_ratio),
        int(record.trial_id),
    )


def _require_exact_keys(
    label: str,
    keys: Sequence[tuple[Any, ...]],
    expected: set[tuple[Any, ...]],
) -> None:
    actual = set(keys)
    if len(keys) == len(expected) and actual == expected:
        return
    duplicate_count = len(keys) - len(actual)
    missing = len(expected - actual)
    extra = len(actual - expected)
    raise ExperimentError(f"{label} 键集合不完整：duplicate={duplicate_count}，missing={missing}，extra={extra}")


def _scenario_contracts(
    scenarios: Sequence[Mapping[str, Any]],
    config: CIBPComparisonConfig,
) -> dict[_ScenarioKey, _ScenarioContract]:
    """用本次输入场景验证比例、人数及各载荷的完整组合。"""

    contracts: dict[_ScenarioKey, _ScenarioContract] = {}
    blocks: dict[tuple[str, int], tuple[int, int, int, int]] = {}
    for scenario in scenarios:
        try:
            key = (
                str(scenario["dataset"]),
                str(scenario["payload"]),
                float(scenario["nominal_malicious_ratio"]),
                int(scenario["trial_id"]),
            )
            worker_count = int(scenario["worker_count"])
            contract = _ScenarioContract(
                fold=int(scenario["fold"]),
                block=int(scenario["block"]),
                actual_malicious_ratio=float(scenario["actual_malicious_ratio"]),
                malicious_count=int(scenario["malicious_count"]),
                round_count=int(scenario["round_count"]),
            )
            ratio_index = config.cibp.nominal_malicious_ratios.index(key[2])
            expected_count = config.cibp.malicious_counts(key[0], worker_count)[ratio_index]
        except (KeyError, TypeError, ValueError, ExperimentError) as exc:
            raise ExperimentError("CIBP 对比场景清单缺少有效契约字段") from exc
        if key in contracts:
            raise ExperimentError(f"scenario 键集合包含重复项：{key}")
        if key[1] not in config.cibp.payloads or key[3] < 0 or contract.fold < 0 or contract.block < 0:
            raise ExperimentError(f"场景清单的载荷、trial 或分块无效：{key}")
        if contract.round_count <= _CAMOUFLAGE_ROUNDS:
            raise ExperimentError(f"场景清单必须包含爆发阶段：{key}")
        if contract.malicious_count != expected_count:
            raise ExperimentError(f"场景清单的恶意人数与配置比例不一致：{key}")
        if not math.isclose(contract.actual_malicious_ratio, expected_count / worker_count, rel_tol=0.0, abs_tol=1e-15):
            raise ExperimentError(f"场景清单的实际恶意比例与人数不一致：{key}")
        block_key = (key[0], key[3])
        block_metadata = (contract.fold, contract.block, worker_count, contract.round_count)
        if block_key in blocks and blocks[block_key] != block_metadata:
            raise ExperimentError(f"同一场景的分块或参与者数量不一致：{block_key}")
        blocks[block_key] = block_metadata
        contracts[key] = contract
    if not contracts:
        raise ExperimentError("CIBP 对比场景清单不能为空")
    expected_keys: set[tuple[Any, ...]] = {
        (dataset, payload, ratio, trial_id)
        for dataset, trial_id in blocks
        for payload in config.cibp.payloads
        for ratio in config.cibp.nominal_malicious_ratios
    }
    _require_exact_keys("scenario", tuple(contracts), expected_keys)
    return contracts


def _require_matching_scenario_metadata(
    label: str,
    record: _ScenarioMetadataRecord,
    contract: _ScenarioContract,
) -> None:
    if int(record.fold) != contract.fold or int(record.block) != contract.block:
        raise ExperimentError(f"{label} 的 fold 或 block 与场景清单不一致")
    actual_ratio = float(record.actual_malicious_ratio)
    if not math.isclose(actual_ratio, contract.actual_malicious_ratio, rel_tol=0.0, abs_tol=1e-15):
        raise ExperimentError(f"{label} 的实际恶意比例与场景清单不一致")


def _validate_matrix_contract(
    *,
    config: CIBPComparisonConfig,
    scenarios: Sequence[Mapping[str, Any]],
    round_records: Sequence[CIBPComparisonRoundMetrics],
    trial_records: Sequence[CIBPComparisonTrialMetrics],
    validation_records: Sequence[CIBPPairedMetrics],
    baseline_records: Sequence[CIBPBaselinePairedMetrics],
    input_audits: Sequence[CIBPScenarioInputAudit],
) -> dict[_ScenarioKey, _ScenarioContract]:
    """验证正式矩阵的完整笛卡尔键集合及其场景元数据。"""

    contracts = _scenario_contracts(scenarios, config)
    scenario_keys = set(contracts)
    expected_round_keys: set[tuple[Any, ...]] = {
        (*key, scheme, round_number)
        for key in scenario_keys
        for scheme in CIBP_COMPARISON_SCHEMES
        for round_number in range(1, contracts[key].round_count + 1)
    }
    round_keys = tuple((*_record_scenario_key(record), record.scheme, record.round_number) for record in round_records)
    _require_exact_keys("round", round_keys, expected_round_keys)

    expected_trial_keys: set[tuple[Any, ...]] = {
        (*key, scheme) for key in scenario_keys for scheme in CIBP_COMPARISON_SCHEMES
    }
    trial_keys = tuple((*_record_scenario_key(record), record.scheme) for record in trial_records)
    _require_exact_keys("trial", trial_keys, expected_trial_keys)

    validation_keys = tuple(_record_scenario_key(record) for record in validation_records)
    _require_exact_keys("validation pair", validation_keys, set(scenario_keys))

    expected_baseline_keys: set[tuple[Any, ...]] = {
        (*key, baseline) for key in scenario_keys for baseline in BASELINE_NAMES
    }
    baseline_keys = tuple((*_record_scenario_key(record), record.baseline) for record in baseline_records)
    _require_exact_keys("baseline pair", baseline_keys, expected_baseline_keys)

    audit_keys = tuple(_record_scenario_key(record) for record in input_audits)
    _require_exact_keys("input audit", audit_keys, set(scenario_keys))

    for label, records in (
        ("round", round_records),
        ("trial", trial_records),
        ("validation pair", validation_records),
        ("baseline pair", baseline_records),
    ):
        for record in records:
            key = _record_scenario_key(record)
            _require_matching_scenario_metadata(label, record, contracts[key])
    for audit in input_audits:
        contract = contracts[_record_scenario_key(audit)]
        if audit.malicious_count != contract.malicious_count:
            raise ExperimentError("input audit 的恶意人数与场景清单不一致")
    return contracts


def _validate_summary_contract(
    summary: Sequence[CIBPComparisonSummaryMetrics],
    config: CIBPComparisonConfig,
    *,
    datasets: Sequence[str],
) -> None:
    expected: set[tuple[Any, ...]] = set()
    for dataset in datasets:
        for payload in config.cibp.payloads:
            for ratio in config.cibp.nominal_malicious_ratios:
                expected.update(
                    ("scheme", dataset, payload, ratio, scheme, metric)
                    for scheme in CIBP_COMPARISON_SCHEMES
                    for metric in SCHEME_SUMMARY_METRICS
                )
                expected.update(
                    ("validation_pair", dataset, payload, ratio, "brptd_validation", metric)
                    for metric in VALIDATION_SUMMARY_METRICS
                )
                expected.update(
                    ("baseline_pair", dataset, payload, ratio, baseline, metric)
                    for baseline in BASELINE_NAMES
                    for metric in BASELINE_SUMMARY_METRICS
                )
    keys = tuple(
        (
            record.comparison_scope,
            record.dataset,
            record.payload,
            record.nominal_malicious_ratio,
            record.subject,
            record.metric,
        )
        for record in summary
    )
    _require_exact_keys("summary", keys, expected)


def _scenario_manifests(
    tasks: Sequence[_CIBPComparisonTrialTask],
) -> tuple[Mapping[str, Any], ...]:
    output: list[Mapping[str, Any]] = []
    for task in tasks:
        source = dict(task.source_manifest)
        source.pop("attack_report_seeds", None)
        counts = task.config.cibp.malicious_counts(task.base.dataset, task.base.worker_count)
        for payload in task.config.cibp.payloads:
            for nominal_ratio, malicious_count in zip(
                task.config.cibp.nominal_malicious_ratios,
                counts,
                strict=True,
            ):
                malicious_mask = task.base.malicious_mask(malicious_count)
                output.append(
                    {
                        **source,
                        "dataset": task.base.dataset,
                        "worker_count": task.base.worker_count,
                        "round_count": task.base.round_count,
                        "baseline_context_fingerprint": (
                            None if task.baseline_context is None else task.baseline_context.training_fingerprint()
                        ),
                        "baseline_context_parameters": (
                            {} if task.baseline_context is None else dict(task.baseline_context.parameters)
                        ),
                        "actual_malicious_ratio": malicious_count / task.base.worker_count,
                        "block": task.block,
                        "fold": task.fold,
                        "malicious_count": malicious_count,
                        "malicious_worker_ids": [
                            task.base.worker_ids[index] for index in np.flatnonzero(malicious_mask)
                        ],
                        "nominal_malicious_ratio": nominal_ratio,
                        "payload": payload,
                        "payload_report_seed": task.base.attack_seed(payload),
                        "schemes": list(task.config.schemes),
                        "trial_id": task.trial_id,
                    }
                )
    return tuple(output)


def _validate_proof_contract(
    proof_samples: Sequence[CIBPProofSample],
    config: CIBPComparisonConfig,
    *,
    datasets: Sequence[str],
) -> None:
    expected_count = 0 if config.proof_mode == "contract" else len(datasets) * len(config.cibp.payloads) * 3
    if len(proof_samples) != expected_count:
        raise ExperimentError(f"CIBP 对比真实证明样例数量错误：{len(proof_samples)}")
    if expected_count == 0:
        return
    expected: set[tuple[Any, ...]] = {
        (dataset, payload, sample_type)
        for dataset in datasets
        for payload in config.cibp.payloads
        for sample_type in (
            "honest_positive",
            "forged_binding_negative",
            "consistent_poison_positive",
        )
    }
    keys = tuple((record.dataset, record.payload, record.sample_type) for record in proof_samples)
    _require_exact_keys("proof", keys, expected)
    expected_statuses = {
        "honest_positive": ("accepted", "accepted"),
        "forged_binding_negative": ("rejected", "accepted"),
        "consistent_poison_positive": ("accepted", "accepted"),
    }
    for record in proof_samples:
        actual_statuses = (record.proof_on_status, record.proof_off_status)
        if actual_statuses != expected_statuses[record.sample_type]:
            raise ExperimentError(f"真实证明样例未满足机制硬验收：{record.sample_type}")
        if record.sample_type == "forged_binding_negative":
            if record.ciphertext_digest == record.external_ciphertext_digest:
                raise ExperimentError("伪造负例未形成外部密文替换")
            if record.proof_label != record.claimed_label:
                raise ExperimentError("伪造负例的掩护证明标签与声称桶不一致")


def _publish_cibp_comparison_run(
    *,
    output_directory: Path,
    config: CIBPComparisonConfig,
    round_records: Sequence[CIBPComparisonRoundMetrics],
    trial_records: Sequence[CIBPComparisonTrialMetrics],
    validation_records: Sequence[CIBPPairedMetrics],
    baseline_records: Sequence[CIBPBaselinePairedMetrics],
    input_audits: Sequence[CIBPScenarioInputAudit],
    proof_samples: Sequence[CIBPProofSample],
    scenarios: Sequence[Mapping[str, Any]],
) -> CIBPComparisonExperimentRun:
    """验证本次矩阵后，在新目录原子发布通用 CSV 与运行清单。"""

    contracts = _validate_matrix_contract(
        config=config,
        scenarios=scenarios,
        round_records=round_records,
        trial_records=trial_records,
        validation_records=validation_records,
        baseline_records=baseline_records,
        input_audits=input_audits,
    )
    datasets = tuple(sorted({str(scenario["dataset"]) for scenario in scenarios}))
    _validate_proof_contract(proof_samples, config, datasets=datasets)

    ordered_rounds = tuple(
        sorted(
            round_records,
            key=lambda record: (
                record.dataset,
                record.payload,
                record.nominal_malicious_ratio,
                record.trial_id,
                record.scheme,
                record.round_number,
            ),
        )
    )
    ordered_trials = tuple(
        sorted(
            trial_records,
            key=lambda record: (
                record.dataset,
                record.payload,
                record.nominal_malicious_ratio,
                record.trial_id,
                record.scheme,
            ),
        )
    )
    ordered_validation = tuple(
        sorted(
            validation_records,
            key=lambda record: (
                record.dataset,
                record.payload,
                record.nominal_malicious_ratio,
                record.trial_id,
            ),
        )
    )
    ordered_baselines = tuple(
        sorted(
            baseline_records,
            key=lambda record: (
                record.dataset,
                record.payload,
                record.nominal_malicious_ratio,
                record.trial_id,
                record.baseline,
            ),
        )
    )
    summary = summarize_cibp_comparison(
        ordered_trials,
        cast(Sequence[ValidationPairRecord], ordered_validation),
        ordered_baselines,
        resamples=config.bootstrap_resamples,
        seed=config.bootstrap_seed,
    )
    _validate_summary_contract(summary, config, datasets=datasets)
    ordered_proofs = tuple(
        sorted(
            proof_samples,
            key=lambda record: (record.dataset, record.payload, record.sample_type),
        )
    )
    ordered_audits = tuple(
        sorted(
            input_audits,
            key=lambda record: (
                record.dataset,
                record.payload,
                record.nominal_malicious_ratio,
                record.trial_id,
            ),
        )
    )
    ordered_scenarios = tuple(
        sorted(
            scenarios,
            key=lambda record: (
                str(record["dataset"]),
                str(record["payload"]),
                float(record["nominal_malicious_ratio"]),
                int(record["trial_id"]),
            ),
        )
    )

    artifact_schemas = {
        "baseline_paired_metrics.csv": list(CIBP_BASELINE_PAIRED_FIELDS),
        "proof_samples.csv": list(CIBP_PROOF_SAMPLE_FIELDS),
        "round_metrics.csv": list(CIBP_COMPARISON_ROUND_FIELDS),
        "summary.csv": list(CIBP_COMPARISON_SUMMARY_FIELDS),
        "trial_metrics.csv": list(CIBP_COMPARISON_TRIAL_FIELDS),
        "validation_paired_metrics.csv": list(CIBP_PAIRED_FIELDS),
    }
    scene_count = len(ordered_scenarios)
    group_count = len(datasets) * len(config.cibp.payloads) * len(config.cibp.nominal_malicious_ratios)
    expected_counts = {
        "baseline_paired_metrics": scene_count * len(BASELINE_NAMES),
        "input_audits": scene_count,
        "proof_samples": 0 if config.proof_mode == "contract" else len(datasets) * len(config.cibp.payloads) * 3,
        "round_metrics": sum(contract.round_count for contract in contracts.values()) * len(CIBP_COMPARISON_SCHEMES),
        "scenarios": scene_count,
        "summary": group_count
        * (
            len(CIBP_COMPARISON_SCHEMES) * len(SCHEME_SUMMARY_METRICS)
            + len(VALIDATION_SUMMARY_METRICS)
            + len(BASELINE_NAMES) * len(BASELINE_SUMMARY_METRICS)
        ),
        "trial_metrics": scene_count * len(CIBP_COMPARISON_SCHEMES),
        "validation_paired_metrics": scene_count,
    }
    actual_counts = {
        "baseline_paired_metrics": len(ordered_baselines),
        "input_audits": len(ordered_audits),
        "proof_samples": len(ordered_proofs),
        "round_metrics": len(ordered_rounds),
        "scenarios": len(ordered_scenarios),
        "summary": len(summary),
        "trial_metrics": len(ordered_trials),
        "validation_paired_metrics": len(ordered_validation),
    }
    if actual_counts != expected_counts:
        raise ExperimentError(f"CIBP 对比矩阵记录数量错误：{actual_counts}")

    manifest = {
        "artifact_schemas": artifact_schemas,
        "baseline_inputs_exclude": list(_BASELINE_INPUTS_EXCLUDE),
        "baseline_parameters": _BASELINE_PARAMETER_SUMMARY,
        "code_commit": _git_commit(),
        "config": config.as_manifest_fragment(),
        "dependency_versions": _dependency_versions(),
        "execution_models": dict(EXECUTION_MODEL_BY_SCHEME),
        "failure_reasons": [],
        "input_audits": [record.as_record() for record in ordered_audits],
        "metric_definitions": {
            "burst_crse": "sqrt(sum_{round=6..t,dimension}(estimate-truth)^2)",
            "burst_crse_difference": "baseline_burst_crse-secure_brptd_burst_crse",
            "cumulative_crse": "sqrt(sum_{round=1..t,dimension}(estimate-truth)^2)",
            "round_squared_error": "sum_dimension((estimate-truth)^2)",
            "secure_brptd_reduction": "(baseline-secure_brptd)/baseline，零分母为 null",
            "verification_gain": "(off_forged-on_worst)/off_forged，不截断，零分母为 null",
            "paired_verification_gain": "(off_forged-on_forged)/off_forged，不截断，零分母为 null",
            "weight_separation_auc": "P(weight_honest>weight_malicious)，并列计 0.5",
        },
        "proof_mode": config.proof_mode,
        "proof_samples": [record.as_record() for record in ordered_proofs],
        "record_count_contract": expected_counts,
        "record_counts": actual_counts,
        "scenarios": list(ordered_scenarios),
        "source_data_hashes": collect_cibp_source_hashes(ordered_scenarios),
    }
    with staged_output_directory(output_directory) as staging:
        write_csv_records(
            staging / "round_metrics.csv",
            CIBP_COMPARISON_ROUND_FIELDS,
            (record.as_record() for record in ordered_rounds),
        )
        write_csv_records(
            staging / "trial_metrics.csv",
            CIBP_COMPARISON_TRIAL_FIELDS,
            (record.as_record() for record in ordered_trials),
        )
        write_csv_records(
            staging / "validation_paired_metrics.csv",
            CIBP_PAIRED_FIELDS,
            (record.as_record() for record in ordered_validation),
        )
        write_csv_records(
            staging / "baseline_paired_metrics.csv",
            CIBP_BASELINE_PAIRED_FIELDS,
            (record.as_record() for record in ordered_baselines),
        )
        write_csv_records(
            staging / "summary.csv",
            CIBP_COMPARISON_SUMMARY_FIELDS,
            (record.as_record() for record in summary),
        )
        write_csv_records(
            staging / "proof_samples.csv",
            CIBP_PROOF_SAMPLE_FIELDS,
            (record.as_record() for record in ordered_proofs),
        )
        write_manifest(staging / "manifest.json", manifest)
    return CIBPComparisonExperimentRun(
        round_metrics=ordered_rounds,
        trial_metrics=ordered_trials,
        validation_paired_metrics=ordered_validation,
        baseline_paired_metrics=ordered_baselines,
        summary=summary,
        proof_samples=ordered_proofs,
        output_directory=output_directory,
    )


def run_cibp_comparison_matrix(
    *,
    dataset: str,
    data_path: str | Path,
    output_directory: str | Path,
    config: CIBPComparisonConfig | None = None,
) -> CIBPComparisonExperimentRun:
    """从本次提供的本地输入运行两载荷、三机制与七外部基线。"""

    effective_config = CIBPComparisonConfig() if config is None else config
    if not isinstance(effective_config, CIBPComparisonConfig):
        raise TypeError("config 必须是 CIBPComparisonConfig")
    inputs = scenarios_from_data(
        dataset=dataset,
        data_path=Path(data_path),
        config=effective_config.cibp.experiment,
        rounds=None if dataset == "stock" else 15,
    )
    if not inputs:
        raise ExperimentError("CIBP 对比输入没有可运行场景")
    tasks = [
        _CIBPComparisonTrialTask(
            base=item.base,
            fold=item.fold,
            block=item.block,
            trial_id=item.trial_id,
            source_manifest=item.metadata,
            config=effective_config,
            baseline_context=item.baseline_context,
            initial_reference=item.initial_reference,
        )
        for item in inputs
    ]
    scenarios = _scenario_manifests(tasks)
    round_records: list[CIBPComparisonRoundMetrics] = []
    trial_records: list[CIBPComparisonTrialMetrics] = []
    validation_records: list[CIBPPairedMetrics] = []
    baseline_records: list[CIBPBaselinePairedMetrics] = []
    input_audits: list[CIBPScenarioInputAudit] = []
    for result in _ordered_parallel_map(
        _execute_cibp_comparison_trial, tasks, parallelism=effective_config.parallelism
    ):
        round_records.extend(result.round_metrics)
        trial_records.extend(result.trial_metrics)
        validation_records.extend(result.validation_paired_metrics)
        baseline_records.extend(result.baseline_paired_metrics)
        input_audits.extend(result.input_audits)
    proof_sources = tuple(
        CIBPProofSource(task.base, task.fold, task.block, task.trial_id, task.initial_reference) for task in tasks
    )
    proof_samples = representative_cibp_proof_samples(proof_sources, effective_config.cibp)
    return _publish_cibp_comparison_run(
        output_directory=Path(output_directory),
        config=effective_config,
        round_records=round_records,
        trial_records=trial_records,
        validation_records=validation_records,
        baseline_records=baseline_records,
        input_audits=input_audits,
        proof_samples=proof_samples,
        scenarios=scenarios,
    )


__all__ = [
    "CIBPComparisonConfig",
    "CIBPComparisonExperimentRun",
    "CIBPComparisonScenarioRun",
    "CIBPScenarioInputAudit",
    "execute_cibp_comparison_scenario",
    "run_cibp_comparison_matrix",
]

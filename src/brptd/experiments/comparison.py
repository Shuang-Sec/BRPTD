"""当前 BRPTD 与迁移外部基线的统一对比实验编排。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from brptd.artifacts import write_csv_records, write_manifest
from brptd.baselines import (
    BASELINE_NAMES,
    CONTEXT_BASELINE_NAMES,
    BaselineContext,
    BaselineTrace,
    run_baseline,
)
from brptd.comparison_metrics import (
    COMPARISON_ROUND_METRIC_FIELDS,
    COMPARISON_SUMMARY_FIELDS,
    COMPARISON_TRIAL_METRIC_FIELDS,
    ComparisonRoundMetrics,
    ComparisonTrialMetrics,
    cumulative_crse_prefix,
    summarize_comparison_trial_metrics,
)
from brptd.metrics import invalid_round_rate, malicious_weight_share, standardized_crse
from brptd.robustness import PPCHConfig
from brptd.simulation import DEFAULT_ATTACK_PARAMETERS, AttackParameters, BaseScenario

from .inputs import InputScenario, scenarios_from_data
from .runner import (
    BRPTDTrace,
    ExperimentConfig,
    ExperimentError,
    _dependency_versions,
    _git_commit,
    _ordered_parallel_map,
    run_brptd_trace,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

COMPARISON_SCHEMES = ("brptd", *BASELINE_NAMES)
ATTACK_TARGET = "brptd_bucket"


def _validate_schemes(schemes: tuple[str, ...]) -> None:
    """检查方案集合完整有效，并保留调用方指定的稳定输出顺序。"""

    if not schemes or "brptd" not in schemes:
        raise ExperimentError("对比方案 schemes 必须非空且包含 brptd")
    if len(set(schemes)) != len(schemes):
        raise ExperimentError("对比方案 schemes 不可重复")
    unknown = tuple(scheme for scheme in schemes if scheme != "brptd" and scheme not in BASELINE_NAMES)
    if unknown:
        raise ExperimentError(f"对比方案 schemes 包含未知名称：{unknown}")


@dataclass(frozen=True)
class ComparisonConfig:
    """主实验参数与方案集合，默认运行 BRPTD 和七个外部基线。"""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    schemes: tuple[str, ...] = COMPARISON_SCHEMES
    attack_target: str = ATTACK_TARGET

    def __post_init__(self) -> None:
        if not isinstance(self.experiment, ExperimentConfig):
            raise ExperimentError("comparison experiment 必须是 ExperimentConfig")
        _validate_schemes(self.schemes)
        if self.attack_target != ATTACK_TARGET:
            raise ExperimentError("对比攻击目标必须为 brptd_bucket")

    def as_manifest_fragment(self) -> dict[str, Any]:
        return {
            "attack_target": self.attack_target,
            "experiment": self.experiment.as_manifest_fragment(),
            "schemes": list(self.schemes),
        }


@dataclass(frozen=True)
class ComparisonRun:
    """一次对比运行产生的内存记录和已发布目录。"""

    round_metrics: tuple[ComparisonRoundMetrics, ...]
    trial_metrics: tuple[ComparisonTrialMetrics, ...]
    proof_failures: tuple[str, ...]
    output_directory: Path | None = None


@dataclass(frozen=True)
class _SchemeTrace:
    estimates: FloatArray
    round_weights: tuple[FloatArray | None, ...]
    valid_updates: tuple[bool, ...]
    execution_model: str
    proof_acceptance_rates: tuple[float | None, ...]


def _brptd_scheme_trace(trace: BRPTDTrace) -> _SchemeTrace:
    return _SchemeTrace(
        estimates=np.array(trace.bucket_estimates, dtype=np.float64, copy=True),
        round_weights=tuple(np.array(weights, dtype=np.float64, copy=True) for weights in trace.bucket_weights),
        valid_updates=trace.valid_updates,
        execution_model="online",
        proof_acceptance_rates=tuple(float(value) for value in trace.proof_acceptance_rates),
    )


def _baseline_scheme_trace(trace: BaselineTrace) -> _SchemeTrace:
    return _SchemeTrace(
        estimates=np.array(trace.estimates, dtype=np.float64, copy=True),
        round_weights=tuple(
            None if weights is None else np.array(weights, dtype=np.float64, copy=True)
            for weights in trace.round_weights
        ),
        valid_updates=trace.valid_updates,
        execution_model=trace.execution_model,
        proof_acceptance_rates=tuple(None for _ in trace.valid_updates),
    )


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    usable = tuple(float(value) for value in values if value is not None)
    return float(np.mean(usable)) if usable else None


def execute_comparison_scenario(
    *,
    base: BaseScenario,
    attack: str,
    malicious_count: int,
    trial_id: int,
    fold: int,
    block: int,
    proof_mode: str = "contract",
    bin_count: int = 8192,
    sample_real_proofs: bool = False,
    attack_parameters: AttackParameters = DEFAULT_ATTACK_PARAMETERS,
    ppch_config: PPCHConfig | None = None,
    schemes: tuple[str, ...] = COMPARISON_SCHEMES,
    baseline_context: BaselineContext | None = None,
    center_mix: float = 0.0,
    cold_first_score: bool = False,
    initial_reference_override: FloatArray | None = None,
) -> ComparisonRun:
    """让选中的方案消费同一攻击报告，按配置顺序生成累计指标。"""

    _validate_schemes(schemes)
    if any(scheme in CONTEXT_BASELINE_NAMES for scheme in schemes) and not isinstance(
        baseline_context, BaselineContext
    ):
        raise ExperimentError("TGTD 需要 baseline_context 为 BaselineContext")
    brptd_trace = run_brptd_trace(
        base=base,
        attack=attack,
        malicious_count=malicious_count,
        trial_id=trial_id,
        fold=fold,
        block=block,
        proof_mode=proof_mode,
        bin_count=bin_count,
        sample_real_proofs=sample_real_proofs,
        attack_parameters=attack_parameters,
        ppch_config=ppch_config,
        center_mix=center_mix,
        cold_first_score=cold_first_score,
        initial_reference_override=initial_reference_override,
    )
    scheme_traces: dict[str, _SchemeTrace] = {"brptd": _brptd_scheme_trace(brptd_trace)}
    for scheme in schemes:
        if scheme == "brptd":
            continue
        baseline_arguments = (
            scheme,
            np.array(brptd_trace.reports, dtype=np.float64, copy=True),
            np.array(base.present, dtype=np.bool_, copy=True),
            np.array(brptd_trace.initial_reference, dtype=np.float64, copy=True),
        )
        baseline = (
            run_baseline(*baseline_arguments, context=baseline_context)
            if scheme in CONTEXT_BASELINE_NAMES
            else run_baseline(*baseline_arguments)
        )
        scheme_traces[scheme] = _baseline_scheme_trace(baseline)

    brptd_final_crse = cumulative_crse_prefix(scheme_traces["brptd"].estimates, base.truth)[-1]
    nominal_ratio = malicious_count / base.worker_count
    actual_ratio = float(np.mean(brptd_trace.malicious_mask))
    round_records: list[ComparisonRoundMetrics] = []
    trial_records: list[ComparisonTrialMetrics] = []
    for scheme in schemes:
        scheme_trace = scheme_traces[scheme]
        cumulative = cumulative_crse_prefix(scheme_trace.estimates, base.truth)
        shares: list[float | None] = []
        for round_index in range(base.round_count):
            weights = scheme_trace.round_weights[round_index]
            share = None if weights is None else malicious_weight_share(weights, brptd_trace.malicious_mask)
            shares.append(share)
            round_records.append(
                ComparisonRoundMetrics(
                    dataset=base.dataset,
                    attack=attack,
                    scheme=scheme,
                    trial_id=trial_id,
                    fold=fold,
                    block=block,
                    round_index=round_index,
                    nominal_malicious_ratio=nominal_ratio,
                    actual_malicious_ratio=actual_ratio,
                    proof_mode=proof_mode,
                    execution_model=scheme_trace.execution_model,
                    round_error=standardized_crse(scheme_trace.estimates[round_index], base.truth[round_index]),
                    cumulative_crse=cumulative[round_index],
                    malicious_weight_share=share,
                    proof_acceptance_rate=scheme_trace.proof_acceptance_rates[round_index],
                    valid_update=scheme_trace.valid_updates[round_index],
                )
            )
        final_crse = cumulative[-1]
        proof_rate = _mean_or_none(scheme_trace.proof_acceptance_rates)
        trial_records.append(
            ComparisonTrialMetrics(
                dataset=base.dataset,
                attack=attack,
                scheme=scheme,
                trial_id=trial_id,
                fold=fold,
                block=block,
                nominal_malicious_ratio=nominal_ratio,
                actual_malicious_ratio=actual_ratio,
                proof_mode=proof_mode,
                execution_model=scheme_trace.execution_model,
                cumulative_crse=final_crse,
                relative_cumulative_crse_to_brptd=(None if brptd_final_crse == 0.0 else final_crse / brptd_final_crse),
                mean_malicious_weight_share=_mean_or_none(shares),
                proof_acceptance_rate=proof_rate,
                invalid_round_rate=invalid_round_rate(np.asarray(scheme_trace.valid_updates, dtype=np.bool_)),
            )
        )
    return ComparisonRun(tuple(round_records), tuple(trial_records), brptd_trace.proof_failures)


@dataclass(frozen=True)
class _ComparisonTrialTask:
    """同一场景的上下文由输入阶段构造，所有攻击共享公开训练信息。"""

    scenario: InputScenario
    config: ComparisonConfig
    sample_real_proofs: bool = False


def _execute_comparison_trial(task: _ComparisonTrialTask) -> ComparisonRun:
    round_records: list[ComparisonRoundMetrics] = []
    trial_records: list[ComparisonTrialMetrics] = []
    proof_failures: list[str] = []
    experiment, item = task.config.experiment, task.scenario
    for attack in experiment.attacks:
        result = execute_comparison_scenario(
            base=item.base,
            attack=attack,
            malicious_count=experiment.malicious_count_for(item.base.dataset),
            trial_id=item.trial_id,
            fold=item.fold,
            block=item.block,
            proof_mode=experiment.proof_mode,
            bin_count=experiment.bin_count,
            sample_real_proofs=task.sample_real_proofs,
            attack_parameters=experiment.attack_parameters,
            ppch_config=experiment.ppch_config_for(item.base.dataset),
            schemes=task.config.schemes,
            baseline_context=item.baseline_context,
            center_mix=experiment.bmaq_center_mix if item.base.dataset == "bmaq" else 0.0,
            cold_first_score=experiment.bmaq_cold_first_score if item.base.dataset == "bmaq" else False,
            initial_reference_override=item.initial_reference,
        )
        round_records.extend(result.round_metrics)
        trial_records.extend(result.trial_metrics)
        proof_failures.extend(result.proof_failures)
    return ComparisonRun(tuple(round_records), tuple(trial_records), tuple(proof_failures))


def _publish_comparison_run(
    *,
    output_directory: Path,
    config: ComparisonConfig,
    round_records: Sequence[ComparisonRoundMetrics],
    trial_records: Sequence[ComparisonTrialMetrics],
    proof_failures: Sequence[str],
    scenario_manifest: Sequence[Mapping[str, Any]],
) -> ComparisonRun:
    """以现有原子写入工具发布对比 CSV、JSON 和统计摘要。"""

    output_directory.mkdir(parents=True, exist_ok=True)
    summary = summarize_comparison_trial_metrics(
        trial_records,
        resamples=config.experiment.bootstrap_resamples,
        seed=config.experiment.bootstrap_seed,
    )
    write_csv_records(
        output_directory / "round_metrics.csv",
        COMPARISON_ROUND_METRIC_FIELDS,
        (record.as_record() for record in round_records),
    )
    write_csv_records(
        output_directory / "trial_metrics.csv",
        COMPARISON_TRIAL_METRIC_FIELDS,
        (record.as_record() for record in trial_records),
    )
    write_csv_records(
        output_directory / "summary.csv",
        COMPARISON_SUMMARY_FIELDS,
        (record.as_record() for record in summary),
    )
    manifest = {
        "attack_target": config.attack_target,
        "code_commit": _git_commit(),
        "config": config.as_manifest_fragment(),
        "dependency_versions": _dependency_versions(),
        "failure_reasons": list(proof_failures),
        "proof_mode": config.experiment.proof_mode,
        "scenarios": list(scenario_manifest),
        "source_data_hashes": {
            str(scenario["dataset"]): scenario["source_data_hashes"]
            for scenario in scenario_manifest
            if isinstance(scenario.get("dataset"), str) and isinstance(scenario.get("source_data_hashes"), Mapping)
        },
    }
    write_manifest(output_directory / "manifest.json", manifest)
    return ComparisonRun(tuple(round_records), tuple(trial_records), tuple(proof_failures), output_directory)


def run_comparison_matrix(
    *,
    dataset: str,
    data_path: str | Path,
    output_directory: str | Path,
    config: ComparisonConfig,
) -> ComparisonRun:
    """从显式本地数据执行全部方案，上下文与输入在本次运行生成。"""

    inputs = scenarios_from_data(dataset=dataset, data_path=Path(data_path), config=config.experiment)
    if not inputs:
        raise ExperimentError("输入未产生任何场景")
    malicious_count = config.experiment.malicious_count_for(dataset)
    scenario_manifest = [
        {
            **item.metadata,
            "actual_malicious_ratio": malicious_count / item.base.worker_count,
            "attack_target": config.attack_target,
            "malicious_count": malicious_count,
            "schemes": list(config.schemes),
        }
        for item in inputs
    ]
    tasks = [_ComparisonTrialTask(item, config, index == 0) for index, item in enumerate(inputs)]
    round_records: list[ComparisonRoundMetrics] = []
    trial_records: list[ComparisonTrialMetrics] = []
    proof_failures: list[str] = []
    for result in _ordered_parallel_map(_execute_comparison_trial, tasks, parallelism=config.experiment.parallelism):
        round_records.extend(result.round_metrics)
        trial_records.extend(result.trial_metrics)
        proof_failures.extend(result.proof_failures)
    expected_trials = len(inputs) * len(config.experiment.attacks) * len(config.schemes)
    expected_rounds = (
        sum(item.base.round_count for item in inputs) * len(config.experiment.attacks) * len(config.schemes)
    )
    if len(trial_records) != expected_trials or len(round_records) != expected_rounds:
        raise ExperimentError(
            f"对比矩阵记录数量错误：trial={len(trial_records)}/{expected_trials}，"
            f"round={len(round_records)}/{expected_rounds}"
        )
    return _publish_comparison_run(
        output_directory=Path(output_directory),
        config=config,
        round_records=round_records,
        trial_records=trial_records,
        proof_failures=proof_failures,
        scenario_manifest=scenario_manifest,
    )

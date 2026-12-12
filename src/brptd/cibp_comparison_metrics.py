"""CIBP 十方案完整对比实验的指标、CSV 模式与记录契约。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from brptd.baselines import BASELINE_NAMES
from brptd.metrics import bca_interval
from brptd.simulation.cibp import CIBP_PAYLOADS, CIBP_PHASES

FloatArray = npt.NDArray[np.float64]
TrialKey = tuple[str, str, int, int, int, float, float, str]

BRPTD_CIBP_SCHEMES = (
    "brptd_proof_on_forged",
    "brptd_proof_off_forged",
    "brptd_proof_on_consistent",
)
CIBP_COMPARISON_SCHEMES = (*BRPTD_CIBP_SCHEMES, *BASELINE_NAMES)
EXECUTION_MODEL_BY_SCHEME = {
    "brptd_proof_on_forged": "online",
    "brptd_proof_off_forged": "online",
    "brptd_proof_on_consistent": "online",
    "opttf": "online",
    "tdadp": "legacy_batch",
    "eptd": "online",
    "blind": "online",
    "rctd": "legacy_batch",
    "tgtd": "online",
    "iptd": "online",
}

SCHEME_SUMMARY_METRICS = (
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
VALIDATION_SUMMARY_METRICS = ("proof_on_worst_burst_crse", "verification_gain", "paired_verification_gain")
BASELINE_SUMMARY_METRICS = ("burst_crse_difference", "secure_brptd_reduction")


class ValidationPairRecord(Protocol):
    """验证配对汇总所需的最小结构协议。"""

    dataset: str
    payload: str
    trial_id: int
    nominal_malicious_ratio: float
    proof_on_worst_burst_crse: float
    verification_gain: float | None
    paired_verification_gain: float | None


CIBP_COMPARISON_ROUND_FIELDS = (
    "dataset",
    "payload",
    "scheme",
    "trial_id",
    "fold",
    "block",
    "round_number",
    "phase",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "execution_model",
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

CIBP_COMPARISON_TRIAL_FIELDS = (
    "dataset",
    "payload",
    "scheme",
    "trial_id",
    "fold",
    "block",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "execution_model",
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

CIBP_BASELINE_PAIRED_FIELDS = (
    "dataset",
    "payload",
    "baseline",
    "baseline_execution_model",
    "trial_id",
    "fold",
    "block",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "secure_brptd_burst_crse",
    "baseline_burst_crse",
    "burst_crse_difference",
    "secure_brptd_reduction",
)

CIBP_COMPARISON_SUMMARY_FIELDS = (
    "comparison_scope",
    "dataset",
    "payload",
    "nominal_malicious_ratio",
    "subject",
    "execution_model",
    "metric",
    "trial_count",
    "calculable_count",
    "uncalculable_count",
    "mean",
    "sample_std",
    "ci95_lower",
    "ci95_upper",
    "bootstrap_resamples",
    "bootstrap_seed",
)

_EXECUTION_MODELS = ("online", "legacy_batch")
_COMPARISON_SCOPES = ("scheme", "validation_pair", "baseline_pair")
_SUMMARY_METRICS_BY_SCOPE = {
    "scheme": SCHEME_SUMMARY_METRICS,
    "validation_pair": VALIDATION_SUMMARY_METRICS,
    "baseline_pair": BASELINE_SUMMARY_METRICS,
}
_DATASETS = ("ibrl", "bmaq", "stock")
_PROOF_MODES = ("contract", "sampled", "full")
_ROUND_PROOF_FIELDS = (
    "forgery_attempt_count",
    "forgery_accept_count",
    "forged_residual_acceptance_rate",
    "honest_report_acceptance_rate",
    "report_acceptance_rate",
    "malicious_report_survival_rate",
    "mean_label_downshift",
)
_TRIAL_PROOF_FIELDS = (
    "forgery_attempt_count",
    "forgery_accept_count",
    "forged_residual_acceptance_rate",
    "honest_report_acceptance_rate",
    "report_acceptance_rate",
    "mean_burst_malicious_report_survival_rate",
    "mean_label_downshift",
)


class CIBPComparisonMetricError(ValueError):
    """CIBP 完整对比指标违反固定实验契约。"""


def _is_close(actual: int | float, expected: int | float) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)


def _validate_finite(
    value: object,
    name: str,
    *,
    allow_none: bool = False,
    nonnegative: bool = False,
) -> None:
    if value is None:
        if allow_none:
            return
        raise CIBPComparisonMetricError(f"{name} 必须是有限实数")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CIBPComparisonMetricError(f"{name} 必须是有限实数")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = "有限非负实数" if nonnegative else "有限实数"
        raise CIBPComparisonMetricError(f"{name} 必须是{qualifier}")


def _validate_ratio(value: object, name: str, *, allow_none: bool = False) -> None:
    _validate_finite(value, name, allow_none=allow_none, nonnegative=True)
    if value is not None:
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
    if value is not None and float(value) > 1.0:
        raise CIBPComparisonMetricError(f"{name} 必须位于 [0, 1]")


def _validate_count(
    value: object,
    name: str,
    *,
    allow_none: bool = False,
    positive: bool = False,
) -> None:
    if value is None:
        if allow_none:
            return
        raise CIBPComparisonMetricError(f"{name} 必须是非负整数")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CIBPComparisonMetricError(f"{name} 必须是非负整数")
    if positive and value == 0:
        raise CIBPComparisonMetricError(f"{name} 必须是正整数")


def _validate_nonempty_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise CIBPComparisonMetricError(f"{name} 必须是非空字符串")


def _validate_choice(value: object, name: str, choices: tuple[str, ...]) -> None:
    if not isinstance(value, str) or value not in choices:
        raise CIBPComparisonMetricError(f"{name} 必须属于 {choices}")


def _validate_common_trial_fields(
    *,
    dataset: object,
    payload: object,
    trial_id: object,
    fold: object,
    block: object,
    nominal_malicious_ratio: object,
    actual_malicious_ratio: object,
    proof_mode: object,
) -> None:
    _validate_choice(dataset, "dataset", _DATASETS)
    _validate_choice(payload, "payload", CIBP_PAYLOADS)
    _validate_count(trial_id, "trial_id")
    _validate_count(fold, "fold")
    _validate_count(block, "block")
    _validate_ratio(nominal_malicious_ratio, "nominal_malicious_ratio")
    _validate_ratio(actual_malicious_ratio, "actual_malicious_ratio")
    _validate_choice(proof_mode, "proof_mode", _PROOF_MODES)


def _validate_scheme_execution(scheme: object, execution_model: object) -> None:
    _validate_choice(scheme, "scheme", CIBP_COMPARISON_SCHEMES)
    _validate_choice(execution_model, "execution_model", _EXECUTION_MODELS)
    assert isinstance(scheme, str)
    if execution_model != EXECUTION_MODEL_BY_SCHEME[scheme]:
        raise CIBPComparisonMetricError(f"{scheme} 的 execution_model 必须为 {EXECUTION_MODEL_BY_SCHEME[scheme]}")


def _validate_baseline_execution(baseline: object, execution_model: object) -> None:
    _validate_choice(baseline, "baseline", BASELINE_NAMES)
    _validate_choice(execution_model, "baseline_execution_model", _EXECUTION_MODELS)
    assert isinstance(baseline, str)
    if execution_model != EXECUTION_MODEL_BY_SCHEME[baseline]:
        raise CIBPComparisonMetricError(
            f"{baseline} 的 baseline_execution_model 必须为 {EXECUTION_MODEL_BY_SCHEME[baseline]}"
        )


def _validate_forgery_metrics(
    attempt_count: object,
    accept_count: object,
    acceptance_rate: object,
) -> None:
    _validate_count(attempt_count, "forgery_attempt_count", allow_none=True)
    _validate_count(accept_count, "forgery_accept_count", allow_none=True)
    _validate_ratio(acceptance_rate, "forged_residual_acceptance_rate", allow_none=True)
    if (attempt_count is None) != (accept_count is None):
        raise CIBPComparisonMetricError("伪造尝试数和接纳数必须同时有值或同时为空")
    if attempt_count is None:
        if acceptance_rate is not None:
            raise CIBPComparisonMetricError("伪造计数为空时接纳率也必须为空")
        return
    assert isinstance(attempt_count, int) and isinstance(accept_count, int)
    if accept_count > attempt_count:
        raise CIBPComparisonMetricError("forgery_accept_count 不可超过 forgery_attempt_count")
    if attempt_count == 0 and acceptance_rate is not None:
        raise CIBPComparisonMetricError("无伪造尝试时 forged_residual_acceptance_rate 必须为空")
    if attempt_count > 0 and acceptance_rate is None:
        raise CIBPComparisonMetricError("存在伪造尝试时 forged_residual_acceptance_rate 不能为空")
    if attempt_count > 0:
        assert isinstance(acceptance_rate, (int, float)) and not isinstance(acceptance_rate, bool)
        expected_rate = accept_count / attempt_count
        if not _is_close(acceptance_rate, expected_rate):
            raise CIBPComparisonMetricError(
                "forged_residual_acceptance_rate 必须等于 forgery_accept_count / forgery_attempt_count"
            )


def _validate_external_proof_fields(instance: object, scheme: str, fields: tuple[str, ...]) -> None:
    if scheme not in BASELINE_NAMES:
        return
    populated = tuple(field for field in fields if getattr(instance, field) is not None)
    if populated:
        raise CIBPComparisonMetricError(f"外部方案 {scheme} 的证明专属字段必须为空：{populated}")


def _validate_blind_fields(instance: object, scheme: str, fields: tuple[str, ...]) -> None:
    if scheme != "blind":
        return
    populated = tuple(field for field in fields if getattr(instance, field) is not None)
    if populated:
        raise CIBPComparisonMetricError(f"blind 不提供 Worker 权重或 AUC：{populated}")


def _ordered_record(instance: object, fields: tuple[str, ...]) -> dict[str, Any]:
    return {field: getattr(instance, field) for field in fields}


def _finite_matrix(value: npt.ArrayLike, name: str) -> FloatArray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CIBPComparisonMetricError(f"{name} 必须是非空二维有限数组") from exc
    if array.ndim != 2 or array.size == 0 or not np.all(np.isfinite(array)):
        raise CIBPComparisonMetricError(f"{name} 必须是非空二维有限数组")
    return array


def secure_brptd_reduction(
    baseline_burst_crse: float,
    secure_brptd_burst_crse: float,
) -> float | None:
    """返回安全 BRPTD 相对基线的带符号爆发 cRSE 降低比例。"""

    _validate_finite(baseline_burst_crse, "baseline_burst_crse", nonnegative=True)
    _validate_finite(secure_brptd_burst_crse, "secure_brptd_burst_crse", nonnegative=True)
    baseline = float(baseline_burst_crse)
    secure = float(secure_brptd_burst_crse)
    return None if baseline == 0.0 else (baseline - secure) / baseline


def crse_prefixes(
    estimates: npt.ArrayLike,
    truths: npt.ArrayLike,
    *,
    camouflage_rounds: int = 5,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """返回逐轮平方误差、全程 cRSE 前缀和爆发阶段 cRSE 前缀。"""

    estimate_array = _finite_matrix(estimates, "estimates")
    truth_array = _finite_matrix(truths, "truths")
    if estimate_array.shape != truth_array.shape:
        raise CIBPComparisonMetricError("estimates 和 truths 的形状必须一致")
    if isinstance(camouflage_rounds, bool) or not isinstance(camouflage_rounds, int):
        raise CIBPComparisonMetricError("camouflage_rounds 必须是整数")
    if not 0 < camouflage_rounds < estimate_array.shape[0]:
        raise CIBPComparisonMetricError("camouflage_rounds 必须位于有效轮次内部")
    with np.errstate(over="ignore", invalid="ignore"):
        squared = np.asarray(
            np.sum(np.square(estimate_array - truth_array), axis=1, dtype=np.float64),
            dtype=np.float64,
        )
        cumulative = np.sqrt(np.cumsum(squared, dtype=np.float64))
        burst_terms = np.array(squared, copy=True)
        burst_terms[:camouflage_rounds] = 0.0
        burst = np.sqrt(np.cumsum(burst_terms, dtype=np.float64))
    if not np.all(np.isfinite(squared)) or not np.all(np.isfinite(cumulative)) or not np.all(np.isfinite(burst)):
        raise CIBPComparisonMetricError("cRSE 计算结果必须有限")
    return tuple(map(float, squared)), tuple(map(float, cumulative)), tuple(map(float, burst))


@dataclass(frozen=True)
class CIBPComparisonRoundMetrics:
    """一个方案在一个 CIBP 试验轮次上的可审计指标。"""

    dataset: str
    payload: str
    scheme: str
    trial_id: int
    fold: int
    block: int
    round_number: int
    phase: str
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    execution_model: str
    round_squared_error: float
    cumulative_crse: float
    burst_crse: float
    forgery_attempt_count: int | None
    forgery_accept_count: int | None
    forged_residual_acceptance_rate: float | None
    honest_report_acceptance_rate: float | None
    report_acceptance_rate: float | None
    malicious_weight_share: float | None
    malicious_report_survival_rate: float | None
    mean_label_downshift: float | None
    weight_separation_auc: float | None
    valid_update: bool

    def __post_init__(self) -> None:
        _validate_common_trial_fields(
            dataset=self.dataset,
            payload=self.payload,
            trial_id=self.trial_id,
            fold=self.fold,
            block=self.block,
            nominal_malicious_ratio=self.nominal_malicious_ratio,
            actual_malicious_ratio=self.actual_malicious_ratio,
            proof_mode=self.proof_mode,
        )
        _validate_scheme_execution(self.scheme, self.execution_model)
        _validate_count(self.round_number, "round_number", positive=True)
        _validate_choice(self.phase, "phase", CIBP_PHASES)
        _validate_finite(self.round_squared_error, "round_squared_error", nonnegative=True)
        _validate_finite(self.cumulative_crse, "cumulative_crse", nonnegative=True)
        _validate_finite(self.burst_crse, "burst_crse", nonnegative=True)
        _validate_forgery_metrics(
            self.forgery_attempt_count,
            self.forgery_accept_count,
            self.forged_residual_acceptance_rate,
        )
        for name in (
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "malicious_weight_share",
            "malicious_report_survival_rate",
            "weight_separation_auc",
        ):
            _validate_ratio(getattr(self, name), name, allow_none=True)
        _validate_finite(self.mean_label_downshift, "mean_label_downshift", allow_none=True, nonnegative=True)
        if not isinstance(self.valid_update, bool):
            raise CIBPComparisonMetricError("valid_update 必须是布尔值")
        _validate_external_proof_fields(self, self.scheme, _ROUND_PROOF_FIELDS)
        _validate_blind_fields(self, self.scheme, ("malicious_weight_share", "weight_separation_auc"))

    def as_record(self) -> dict[str, Any]:
        """按固定 CSV 字段顺序返回当前轮次记录。"""

        return _ordered_record(self, CIBP_COMPARISON_ROUND_FIELDS)


@dataclass(frozen=True)
class CIBPComparisonTrialMetrics:
    """一个方案在完整 CIBP 试验块上的汇总指标。"""

    dataset: str
    payload: str
    scheme: str
    trial_id: int
    fold: int
    block: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    execution_model: str
    cumulative_crse: float
    burst_crse: float
    forgery_attempt_count: int | None
    forgery_accept_count: int | None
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

    def __post_init__(self) -> None:
        _validate_common_trial_fields(
            dataset=self.dataset,
            payload=self.payload,
            trial_id=self.trial_id,
            fold=self.fold,
            block=self.block,
            nominal_malicious_ratio=self.nominal_malicious_ratio,
            actual_malicious_ratio=self.actual_malicious_ratio,
            proof_mode=self.proof_mode,
        )
        _validate_scheme_execution(self.scheme, self.execution_model)
        _validate_finite(self.cumulative_crse, "cumulative_crse", nonnegative=True)
        _validate_finite(self.burst_crse, "burst_crse", nonnegative=True)
        _validate_forgery_metrics(
            self.forgery_attempt_count,
            self.forgery_accept_count,
            self.forged_residual_acceptance_rate,
        )
        for name in (
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "mean_burst_malicious_weight_share",
            "mean_burst_malicious_report_survival_rate",
            "mean_burst_weight_separation_auc",
            "invalid_round_rate",
        ):
            _validate_ratio(getattr(self, name), name, allow_none=name != "invalid_round_rate")
        _validate_finite(self.mean_label_downshift, "mean_label_downshift", allow_none=True, nonnegative=True)
        _validate_count(self.uncalculable_weight_share_count, "uncalculable_weight_share_count")
        _validate_count(self.uncalculable_auc_count, "uncalculable_auc_count")
        _validate_external_proof_fields(self, self.scheme, _TRIAL_PROOF_FIELDS)
        _validate_blind_fields(
            self,
            self.scheme,
            ("mean_burst_malicious_weight_share", "mean_burst_weight_separation_auc"),
        )

    def as_record(self) -> dict[str, Any]:
        """按固定 CSV 字段顺序返回当前试验记录。"""

        return _ordered_record(self, CIBP_COMPARISON_TRIAL_FIELDS)


@dataclass(frozen=True)
class CIBPBaselinePairedMetrics:
    """安全 BRPTD 与一个外部基线的同试验配对指标。"""

    dataset: str
    payload: str
    baseline: str
    baseline_execution_model: str
    trial_id: int
    fold: int
    block: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    secure_brptd_burst_crse: float
    baseline_burst_crse: float
    burst_crse_difference: float
    secure_brptd_reduction: float | None

    def __post_init__(self) -> None:
        _validate_common_trial_fields(
            dataset=self.dataset,
            payload=self.payload,
            trial_id=self.trial_id,
            fold=self.fold,
            block=self.block,
            nominal_malicious_ratio=self.nominal_malicious_ratio,
            actual_malicious_ratio=self.actual_malicious_ratio,
            proof_mode=self.proof_mode,
        )
        _validate_baseline_execution(self.baseline, self.baseline_execution_model)
        _validate_finite(self.secure_brptd_burst_crse, "secure_brptd_burst_crse", nonnegative=True)
        _validate_finite(self.baseline_burst_crse, "baseline_burst_crse", nonnegative=True)
        _validate_finite(self.burst_crse_difference, "burst_crse_difference")
        _validate_finite(self.secure_brptd_reduction, "secure_brptd_reduction", allow_none=True)
        if self.secure_brptd_reduction is not None and self.secure_brptd_reduction > 1.0:
            raise CIBPComparisonMetricError("secure_brptd_reduction 不可超过 1")
        expected_difference = self.baseline_burst_crse - self.secure_brptd_burst_crse
        if not _is_close(self.burst_crse_difference, expected_difference):
            raise CIBPComparisonMetricError(
                "burst_crse_difference 必须等于 baseline_burst_crse - secure_brptd_burst_crse"
            )
        expected_reduction = secure_brptd_reduction(
            self.baseline_burst_crse,
            self.secure_brptd_burst_crse,
        )
        if expected_reduction is None:
            if self.secure_brptd_reduction is not None:
                raise CIBPComparisonMetricError("baseline_burst_crse 为零时 secure_brptd_reduction 必须为空")
        elif self.secure_brptd_reduction is None:
            raise CIBPComparisonMetricError("baseline_burst_crse 为正时 secure_brptd_reduction 不能为空")
        elif not _is_close(self.secure_brptd_reduction, expected_reduction):
            raise CIBPComparisonMetricError("secure_brptd_reduction 与安全 BRPTD 降低比例不一致")

    def as_record(self) -> dict[str, Any]:
        """按固定 CSV 字段顺序返回基线配对记录。"""

        return _ordered_record(self, CIBP_BASELINE_PAIRED_FIELDS)


@dataclass(frozen=True)
class CIBPComparisonSummaryMetrics:
    """方案或同试验配对指标的长格式统计摘要。"""

    comparison_scope: str
    dataset: str
    payload: str
    nominal_malicious_ratio: float
    subject: str
    execution_model: str
    metric: str
    trial_count: int
    calculable_count: int
    uncalculable_count: int
    mean: float | None
    sample_std: float | None
    ci95_lower: float | None
    ci95_upper: float | None
    bootstrap_resamples: int
    bootstrap_seed: int

    def __post_init__(self) -> None:
        _validate_choice(self.comparison_scope, "comparison_scope", _COMPARISON_SCOPES)
        _validate_choice(self.dataset, "dataset", _DATASETS)
        _validate_choice(self.payload, "payload", CIBP_PAYLOADS)
        _validate_ratio(self.nominal_malicious_ratio, "nominal_malicious_ratio")
        _validate_nonempty_string(self.subject, "subject")
        _validate_choice(
            self.metric,
            "metric",
            _SUMMARY_METRICS_BY_SCOPE[self.comparison_scope],
        )
        self._validate_subject_execution()
        for name in ("trial_count", "calculable_count", "uncalculable_count", "bootstrap_seed"):
            _validate_count(getattr(self, name), name)
        _validate_count(self.bootstrap_resamples, "bootstrap_resamples", positive=True)
        if self.calculable_count + self.uncalculable_count != self.trial_count:
            raise CIBPComparisonMetricError("calculable_count 与 uncalculable_count 之和必须等于 trial_count")
        _validate_finite(self.mean, "mean", allow_none=True)
        _validate_finite(self.sample_std, "sample_std", allow_none=True, nonnegative=True)
        _validate_finite(self.ci95_lower, "ci95_lower", allow_none=True)
        _validate_finite(self.ci95_upper, "ci95_upper", allow_none=True)
        self._validate_statistics_presence()

    def _validate_subject_execution(self) -> None:
        if self.comparison_scope == "scheme":
            _validate_scheme_execution(self.subject, self.execution_model)
            return
        if self.comparison_scope == "validation_pair":
            if self.subject != "brptd_validation" or self.execution_model != "online":
                raise CIBPComparisonMetricError("validation_pair 必须使用 brptd_validation 和 online")
            return
        _validate_baseline_execution(self.subject, self.execution_model)

    def _validate_statistics_presence(self) -> None:
        statistics = (self.mean, self.sample_std, self.ci95_lower, self.ci95_upper)
        if self.calculable_count == 0:
            if any(value is not None for value in statistics):
                raise CIBPComparisonMetricError("无可计算试验时统计量必须全部为空")
            return
        if self.mean is None:
            raise CIBPComparisonMetricError("存在可计算试验时 mean 不能为空")
        if self.calculable_count == 1:
            if any(value is not None for value in statistics[1:]):
                raise CIBPComparisonMetricError("仅一个可计算试验时样本标准差和区间必须为空")
            return
        if any(value is None for value in statistics[1:]):
            raise CIBPComparisonMetricError("至少两个可计算试验时样本标准差和区间不能为空")
        assert self.ci95_lower is not None and self.ci95_upper is not None
        if self.ci95_lower > self.ci95_upper:
            raise CIBPComparisonMetricError("ci95_lower 不可超过 ci95_upper")

    def as_record(self) -> dict[str, Any]:
        """按固定 CSV 字段顺序返回长格式摘要记录。"""

        return _ordered_record(self, CIBP_COMPARISON_SUMMARY_FIELDS)


def _trial_key(record: CIBPComparisonTrialMetrics) -> TrialKey:
    return (
        record.dataset,
        record.payload,
        record.trial_id,
        record.fold,
        record.block,
        record.nominal_malicious_ratio,
        record.actual_malicious_ratio,
        record.proof_mode,
    )


def _strict_scheme_groups(
    records: Sequence[CIBPComparisonTrialMetrics],
) -> dict[TrialKey, dict[str, CIBPComparisonTrialMetrics]]:
    """按完整试验键分组，并要求每组恰好包含固定十方案。"""

    groups: dict[TrialKey, dict[str, CIBPComparisonTrialMetrics]] = {}
    for record in records:
        key = _trial_key(record)
        if record.scheme not in CIBP_COMPARISON_SCHEMES:
            raise CIBPComparisonMetricError(f"试验组包含未知方案：{record.scheme}")
        group = groups.setdefault(key, {})
        if record.scheme in group:
            raise CIBPComparisonMetricError(f"同一试验组的方案 {record.scheme} 重复：{key}")
        group[record.scheme] = record

    expected = set(CIBP_COMPARISON_SCHEMES)
    for key, group in groups.items():
        actual = set(group)
        if actual != expected:
            missing = tuple(scheme for scheme in CIBP_COMPARISON_SCHEMES if scheme not in actual)
            extra = tuple(sorted(actual - expected))
            raise CIBPComparisonMetricError(
                f"试验组必须恰好包含固定十方案：key={key}, missing={missing}, extra={extra}"
            )
    return groups


def build_baseline_paired_metrics(
    records: Sequence[CIBPComparisonTrialMetrics],
) -> tuple[CIBPBaselinePairedMetrics, ...]:
    """从严格十方案试验组构建安全 BRPTD 对五基线的配对记录。"""

    groups = _strict_scheme_groups(records)
    output: list[CIBPBaselinePairedMetrics] = []
    for key in sorted(groups):
        group = groups[key]
        secure = group["brptd_proof_on_forged"]
        for baseline_name in BASELINE_NAMES:
            baseline = group[baseline_name]
            output.append(
                CIBPBaselinePairedMetrics(
                    dataset=secure.dataset,
                    payload=secure.payload,
                    baseline=baseline_name,
                    baseline_execution_model=baseline.execution_model,
                    trial_id=secure.trial_id,
                    fold=secure.fold,
                    block=secure.block,
                    nominal_malicious_ratio=secure.nominal_malicious_ratio,
                    actual_malicious_ratio=secure.actual_malicious_ratio,
                    proof_mode=secure.proof_mode,
                    secure_brptd_burst_crse=secure.burst_crse,
                    baseline_burst_crse=baseline.burst_crse,
                    burst_crse_difference=baseline.burst_crse - secure.burst_crse,
                    secure_brptd_reduction=secure_brptd_reduction(
                        baseline.burst_crse,
                        secure.burst_crse,
                    ),
                )
            )
    return tuple(output)


def _validate_bootstrap_arguments(resamples: object, seed: object) -> None:
    _validate_count(resamples, "resamples", positive=True)
    _validate_count(seed, "seed")


def _summarize_values(
    *,
    comparison_scope: str,
    dataset: str,
    payload: str,
    nominal_malicious_ratio: float,
    subject: str,
    execution_model: str,
    metric: str,
    values: Sequence[tuple[int, float | None]],
    resamples: int,
    seed: int,
) -> CIBPComparisonSummaryMetrics:
    """按 trial_id 稳定排序并汇总一个长格式指标。"""

    _validate_bootstrap_arguments(resamples, seed)
    ordered = sorted(values, key=lambda item: item[0])
    seen_trial_ids: set[int] = set()
    usable: list[float] = []
    for trial_id, value in ordered:
        _validate_count(trial_id, "trial_id")
        if trial_id in seen_trial_ids:
            raise CIBPComparisonMetricError(f"{comparison_scope}/{subject}/{metric} 包含重复 trial_id：{trial_id}")
        seen_trial_ids.add(trial_id)
        _validate_finite(value, metric, allow_none=True)
        if value is not None:
            usable.append(float(value))

    mean = float(np.mean(usable)) if usable else None
    sample_std = float(np.std(usable, ddof=1)) if len(usable) >= 2 else None
    ci95_lower, ci95_upper = bca_interval(usable, resamples=resamples, seed=seed) if usable else (None, None)
    trial_count = len(ordered)
    calculable_count = len(usable)
    return CIBPComparisonSummaryMetrics(
        comparison_scope=comparison_scope,
        dataset=dataset,
        payload=payload,
        nominal_malicious_ratio=nominal_malicious_ratio,
        subject=subject,
        execution_model=execution_model,
        metric=metric,
        trial_count=trial_count,
        calculable_count=calculable_count,
        uncalculable_count=trial_count - calculable_count,
        mean=mean,
        sample_std=sample_std,
        ci95_lower=ci95_lower,
        ci95_upper=ci95_upper,
        bootstrap_resamples=resamples,
        bootstrap_seed=seed,
    )


def summarize_cibp_comparison(
    trial_records: Sequence[CIBPComparisonTrialMetrics],
    validation_records: Sequence[ValidationPairRecord],
    baseline_records: Sequence[CIBPBaselinePairedMetrics],
    *,
    resamples: int = 10_000,
    seed: int = 20260901,
) -> tuple[CIBPComparisonSummaryMetrics, ...]:
    """按方案、验证配对和基线配对生成确定性 BCa 长格式摘要。"""

    _validate_bootstrap_arguments(resamples, seed)
    trial_groups: dict[tuple[str, str, float, str], list[CIBPComparisonTrialMetrics]] = {}
    for trial_record in trial_records:
        trial_key = (
            trial_record.dataset,
            trial_record.payload,
            trial_record.nominal_malicious_ratio,
            trial_record.scheme,
        )
        trial_groups.setdefault(trial_key, []).append(trial_record)

    validation_groups: dict[tuple[str, str, float], list[ValidationPairRecord]] = {}
    for validation_record in validation_records:
        validation_key = (
            validation_record.dataset,
            validation_record.payload,
            validation_record.nominal_malicious_ratio,
        )
        validation_groups.setdefault(validation_key, []).append(validation_record)

    baseline_groups: dict[tuple[str, str, float, str], list[CIBPBaselinePairedMetrics]] = {}
    for baseline_record in baseline_records:
        baseline_key = (
            baseline_record.dataset,
            baseline_record.payload,
            baseline_record.nominal_malicious_ratio,
            baseline_record.baseline,
        )
        baseline_groups.setdefault(baseline_key, []).append(baseline_record)

    output: list[CIBPComparisonSummaryMetrics] = []
    derived_seed = seed
    for trial_key in sorted(trial_groups):
        trial_group = trial_groups[trial_key]
        execution_models = {record.execution_model for record in trial_group}
        if len(execution_models) != 1:
            raise CIBPComparisonMetricError(f"方案摘要组 execution_model 不一致：{trial_key}")
        execution_model = next(iter(execution_models))
        for metric in SCHEME_SUMMARY_METRICS:
            output.append(
                _summarize_values(
                    comparison_scope="scheme",
                    dataset=trial_key[0],
                    payload=trial_key[1],
                    nominal_malicious_ratio=trial_key[2],
                    subject=trial_key[3],
                    execution_model=execution_model,
                    metric=metric,
                    values=tuple((record.trial_id, getattr(record, metric)) for record in trial_group),
                    resamples=resamples,
                    seed=derived_seed,
                )
            )
            derived_seed += 1

    for validation_key in sorted(validation_groups):
        validation_group = validation_groups[validation_key]
        for metric in VALIDATION_SUMMARY_METRICS:
            output.append(
                _summarize_values(
                    comparison_scope="validation_pair",
                    dataset=validation_key[0],
                    payload=validation_key[1],
                    nominal_malicious_ratio=validation_key[2],
                    subject="brptd_validation",
                    execution_model="online",
                    metric=metric,
                    values=tuple((record.trial_id, getattr(record, metric)) for record in validation_group),
                    resamples=resamples,
                    seed=derived_seed,
                )
            )
            derived_seed += 1

    for baseline_key in sorted(baseline_groups):
        baseline_group = baseline_groups[baseline_key]
        baseline_execution_models = {record.baseline_execution_model for record in baseline_group}
        if len(baseline_execution_models) != 1:
            raise CIBPComparisonMetricError(f"基线摘要组 execution_model 不一致：{baseline_key}")
        baseline_execution_model = next(iter(baseline_execution_models))
        for metric in BASELINE_SUMMARY_METRICS:
            output.append(
                _summarize_values(
                    comparison_scope="baseline_pair",
                    dataset=baseline_key[0],
                    payload=baseline_key[1],
                    nominal_malicious_ratio=baseline_key[2],
                    subject=baseline_key[3],
                    execution_model=baseline_execution_model,
                    metric=metric,
                    values=tuple((record.trial_id, getattr(record, metric)) for record in baseline_group),
                    resamples=resamples,
                    seed=derived_seed,
                )
            )
            derived_seed += 1

    output.sort(
        key=lambda record: (
            record.comparison_scope,
            record.dataset,
            record.payload,
            record.nominal_malicious_ratio,
            record.subject,
            record.metric,
        )
    )
    return tuple(output)


__all__ = [
    "BASELINE_SUMMARY_METRICS",
    "BRPTD_CIBP_SCHEMES",
    "CIBP_BASELINE_PAIRED_FIELDS",
    "CIBP_COMPARISON_ROUND_FIELDS",
    "CIBP_COMPARISON_SCHEMES",
    "CIBP_COMPARISON_SUMMARY_FIELDS",
    "CIBP_COMPARISON_TRIAL_FIELDS",
    "EXECUTION_MODEL_BY_SCHEME",
    "SCHEME_SUMMARY_METRICS",
    "VALIDATION_SUMMARY_METRICS",
    "CIBPBaselinePairedMetrics",
    "CIBPComparisonMetricError",
    "CIBPComparisonRoundMetrics",
    "CIBPComparisonSummaryMetrics",
    "CIBPComparisonTrialMetrics",
    "TrialKey",
    "ValidationPairRecord",
    "build_baseline_paired_metrics",
    "crse_prefixes",
    "secure_brptd_reduction",
    "summarize_cibp_comparison",
]

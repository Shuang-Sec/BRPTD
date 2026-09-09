"""外部基线对比实验的指标计算。"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from brptd.metrics import bca_interval

FloatArray = npt.NDArray[np.float64]

COMPARISON_ROUND_METRIC_FIELDS = (
    "dataset",
    "attack",
    "scheme",
    "trial_id",
    "fold",
    "block",
    "round_index",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "execution_model",
    "round_error",
    "cumulative_crse",
    "malicious_weight_share",
    "proof_acceptance_rate",
    "valid_update",
)
COMPARISON_TRIAL_METRIC_FIELDS = (
    "dataset",
    "attack",
    "scheme",
    "trial_id",
    "fold",
    "block",
    "nominal_malicious_ratio",
    "actual_malicious_ratio",
    "proof_mode",
    "execution_model",
    "cumulative_crse",
    "relative_cumulative_crse_to_brptd",
    "mean_malicious_weight_share",
    "proof_acceptance_rate",
    "invalid_round_rate",
)
COMPARISON_SUMMARY_FIELDS = (
    "dataset",
    "attack",
    "scheme",
    "nominal_malicious_ratio",
    "proof_mode",
    "execution_model",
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


class ComparisonMetricError(ValueError):
    """对比指标输入违反固定实验契约。"""


def _finite_nonnegative(value: float | int | None, name: str, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ComparisonMetricError(f"{name} 必须是有限数值")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ComparisonMetricError(f"{name} 必须是非负有限数值")
    return result


def _validate_identifier(value: str, name: str) -> None:
    if not value:
        raise ComparisonMetricError(f"{name} 不能为空")


def _validate_ratio(value: float, name: str) -> None:
    checked = _finite_nonnegative(value, name)
    assert checked is not None
    if checked > 1.0:
        raise ComparisonMetricError(f"{name} 必须位于 [0, 1]")


def _validate_execution_model(value: str) -> None:
    if value not in ("online", "legacy_batch"):
        raise ComparisonMetricError("execution_model 必须为 online 或 legacy_batch")


def _validate_trial_coordinates(trial_id: int, fold: int, block: int) -> None:
    for name, value in (("trial_id", trial_id), ("fold", fold), ("block", block)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ComparisonMetricError(f"{name} 必须是非负整数")


@dataclass(frozen=True)
class ComparisonRoundMetrics:
    """一个方案在一个试验轮次上的即时误差与前缀累计 cRSE。"""

    dataset: str
    attack: str
    scheme: str
    trial_id: int
    fold: int
    block: int
    round_index: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    execution_model: str
    round_error: float
    cumulative_crse: float
    malicious_weight_share: float | None
    proof_acceptance_rate: float | None
    valid_update: bool

    def __post_init__(self) -> None:
        for name in ("dataset", "attack", "scheme", "proof_mode"):
            _validate_identifier(str(getattr(self, name)), name)
        _validate_execution_model(self.execution_model)
        _validate_trial_coordinates(self.trial_id, self.fold, self.block)
        if isinstance(self.round_index, bool) or not isinstance(self.round_index, int) or self.round_index < 0:
            raise ComparisonMetricError("round_index 必须是非负整数")
        _validate_ratio(self.nominal_malicious_ratio, "nominal_malicious_ratio")
        _validate_ratio(self.actual_malicious_ratio, "actual_malicious_ratio")
        _finite_nonnegative(self.round_error, "round_error")
        _finite_nonnegative(self.cumulative_crse, "cumulative_crse")
        malicious_share = _finite_nonnegative(self.malicious_weight_share, "malicious_weight_share", allow_none=True)
        proof_rate = _finite_nonnegative(self.proof_acceptance_rate, "proof_acceptance_rate", allow_none=True)
        if malicious_share is not None and malicious_share > 1.0:
            raise ComparisonMetricError("malicious_weight_share 必须位于 [0, 1]")
        if proof_rate is not None and proof_rate > 1.0:
            raise ComparisonMetricError("proof_acceptance_rate 必须位于 [0, 1]")
        if not isinstance(self.valid_update, bool):
            raise ComparisonMetricError("valid_update 必须为布尔值")

    def as_record(self) -> dict[str, Any]:
        """返回固定字段顺序的 CSV 记录。"""

        raw = asdict(self)
        return {field: raw[field] for field in COMPARISON_ROUND_METRIC_FIELDS}


@dataclass(frozen=True)
class ComparisonTrialMetrics:
    """一个方案在完整 15 轮试验块上的对比指标。"""

    dataset: str
    attack: str
    scheme: str
    trial_id: int
    fold: int
    block: int
    nominal_malicious_ratio: float
    actual_malicious_ratio: float
    proof_mode: str
    execution_model: str
    cumulative_crse: float
    relative_cumulative_crse_to_brptd: float | None
    mean_malicious_weight_share: float | None
    proof_acceptance_rate: float | None
    invalid_round_rate: float

    def __post_init__(self) -> None:
        for name in ("dataset", "attack", "scheme", "proof_mode"):
            _validate_identifier(str(getattr(self, name)), name)
        _validate_execution_model(self.execution_model)
        _validate_trial_coordinates(self.trial_id, self.fold, self.block)
        _validate_ratio(self.nominal_malicious_ratio, "nominal_malicious_ratio")
        _validate_ratio(self.actual_malicious_ratio, "actual_malicious_ratio")
        _finite_nonnegative(self.cumulative_crse, "cumulative_crse")
        for name in (
            "relative_cumulative_crse_to_brptd",
            "mean_malicious_weight_share",
            "proof_acceptance_rate",
        ):
            value = _finite_nonnegative(getattr(self, name), name, allow_none=True)
            if value is not None and name != "relative_cumulative_crse_to_brptd" and value > 1.0:
                raise ComparisonMetricError(f"{name} 必须位于 [0, 1]")
        _validate_ratio(self.invalid_round_rate, "invalid_round_rate")

    def as_record(self) -> dict[str, Any]:
        """返回固定字段顺序的 CSV 记录。"""

        raw = asdict(self)
        return {field: raw[field] for field in COMPARISON_TRIAL_METRIC_FIELDS}


@dataclass(frozen=True)
class ComparisonSummaryMetrics:
    """一个方案指标在 20 个配对试验上的统计摘要。"""

    dataset: str
    attack: str
    scheme: str
    nominal_malicious_ratio: float
    proof_mode: str
    execution_model: str
    metric: str
    trial_count: int
    uncalculable_count: int
    mean: float | None
    sample_std: float | None
    ci95_lower: float | None
    ci95_upper: float | None
    bootstrap_resamples: int
    bootstrap_seed: int

    def __post_init__(self) -> None:
        for name in ("dataset", "attack", "scheme", "proof_mode", "metric"):
            _validate_identifier(str(getattr(self, name)), name)
        _validate_execution_model(self.execution_model)
        _validate_ratio(self.nominal_malicious_ratio, "nominal_malicious_ratio")
        for name in ("trial_count", "uncalculable_count", "bootstrap_resamples", "bootstrap_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ComparisonMetricError(f"{name} 必须是非负整数")
        if self.bootstrap_resamples == 0:
            raise ComparisonMetricError("bootstrap_resamples 必须为正整数")
        if self.uncalculable_count > self.trial_count:
            raise ComparisonMetricError("uncalculable_count 不可超过 trial_count")
        for name in ("mean", "sample_std", "ci95_lower", "ci95_upper"):
            _finite_nonnegative(getattr(self, name), name, allow_none=True)

    def as_record(self) -> dict[str, Any]:
        """返回固定字段顺序的 CSV 记录。"""

        raw = asdict(self)
        return {field: raw[field] for field in COMPARISON_SUMMARY_FIELDS}


def _summarize_values(
    *,
    dataset: str,
    attack: str,
    scheme: str,
    nominal_malicious_ratio: float,
    proof_mode: str,
    execution_model: str,
    metric: str,
    values: Iterable[float | None],
    resamples: int,
    seed: int,
) -> ComparisonSummaryMetrics:
    raw = tuple(values)
    usable = tuple(float(value) for value in raw if value is not None)
    if any(not math.isfinite(value) for value in usable):
        raise ComparisonMetricError("汇总值包含非有限数")
    if usable:
        mean = float(np.mean(usable))
        sample_std = float(np.std(usable, ddof=1)) if len(usable) >= 2 else None
        ci95_lower, ci95_upper = bca_interval(usable, resamples=resamples, seed=seed)
    else:
        mean = None
        sample_std = None
        ci95_lower = None
        ci95_upper = None
    return ComparisonSummaryMetrics(
        dataset=dataset,
        attack=attack,
        scheme=scheme,
        nominal_malicious_ratio=nominal_malicious_ratio,
        proof_mode=proof_mode,
        execution_model=execution_model,
        metric=metric,
        trial_count=len(raw),
        uncalculable_count=len(raw) - len(usable),
        mean=mean,
        sample_std=sample_std,
        ci95_lower=ci95_lower,
        ci95_upper=ci95_upper,
        bootstrap_resamples=resamples,
        bootstrap_seed=seed,
    )


def summarize_comparison_trial_metrics(
    records: Sequence[ComparisonTrialMetrics], *, resamples: int = 10_000, seed: int = 20260901
) -> tuple[ComparisonSummaryMetrics, ...]:
    """按数据集、攻击、方案和证明模式汇总对比试验记录。"""

    groups: dict[tuple[str, str, str, float, str, str], list[ComparisonTrialMetrics]] = {}
    for record in records:
        key = (
            record.dataset,
            record.attack,
            record.scheme,
            record.nominal_malicious_ratio,
            record.proof_mode,
            record.execution_model,
        )
        groups.setdefault(key, []).append(record)
    fields = (
        "cumulative_crse",
        "relative_cumulative_crse_to_brptd",
        "mean_malicious_weight_share",
        "proof_acceptance_rate",
        "invalid_round_rate",
    )
    summary: list[ComparisonSummaryMetrics] = []
    for group_index, key in enumerate(sorted(groups)):
        group = sorted(groups[key], key=lambda record: record.trial_id)
        for field_index, field in enumerate(fields):
            summary.append(
                _summarize_values(
                    dataset=key[0],
                    attack=key[1],
                    scheme=key[2],
                    nominal_malicious_ratio=key[3],
                    proof_mode=key[4],
                    execution_model=key[5],
                    metric=field,
                    values=(getattr(record, field) for record in group),
                    resamples=resamples,
                    seed=seed + group_index * len(fields) + field_index,
                )
            )
    return tuple(summary)


def _finite_matrix(value: npt.ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.all(np.isfinite(array)):
        raise ComparisonMetricError(f"{name} 必须是非空二维有限数组")
    return array


def cumulative_crse_prefix(estimates: npt.ArrayLike, truths: npt.ArrayLike) -> tuple[float, ...]:
    """返回每个前缀轮次的累计 cRSE。"""

    estimate_array = _finite_matrix(estimates, "estimates")
    truth_array = _finite_matrix(truths, "truths")
    if estimate_array.shape != truth_array.shape:
        raise ComparisonMetricError("estimates 和 truths 的形状必须一致")
    round_squares = np.sum(np.square(estimate_array - truth_array), axis=1, dtype=np.float64)
    return tuple(float(value) for value in np.sqrt(np.cumsum(round_squares, dtype=np.float64)))

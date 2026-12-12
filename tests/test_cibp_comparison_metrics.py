"""CIBP 十方案完整对比指标契约的回归测试。"""

from __future__ import annotations

import dataclasses
import math
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from brptd.baselines import BASELINE_NAMES
from brptd.cibp_comparison_metrics import (
    BASELINE_SUMMARY_METRICS,
    BRPTD_CIBP_SCHEMES,
    CIBP_BASELINE_PAIRED_FIELDS,
    CIBP_COMPARISON_ROUND_FIELDS,
    CIBP_COMPARISON_SCHEMES,
    CIBP_COMPARISON_SUMMARY_FIELDS,
    CIBP_COMPARISON_TRIAL_FIELDS,
    EXECUTION_MODEL_BY_SCHEME,
    SCHEME_SUMMARY_METRICS,
    VALIDATION_SUMMARY_METRICS,
    CIBPBaselinePairedMetrics,
    CIBPComparisonMetricError,
    CIBPComparisonRoundMetrics,
    CIBPComparisonSummaryMetrics,
    CIBPComparisonTrialMetrics,
    ValidationPairRecord,
    build_baseline_paired_metrics,
    crse_prefixes,
    secure_brptd_reduction,
    summarize_cibp_comparison,
)


def _replace(record: Any, **changes: Any) -> Any:
    """以动态字段构造同类型记录，用于集中覆盖通用边界。"""

    return dataclasses.replace(record, **changes)


def _namespace_record(record: Any, **changes: Any) -> Any:
    """复制完整记录后改写指定字段，用于越过冻结类型测试防御性校验。"""

    values = record.as_record()
    values.update(changes)
    return SimpleNamespace(**values)


def _round_metrics(
    scheme: str = "brptd_proof_on_forged",
    **overrides: Any,
) -> CIBPComparisonRoundMetrics:
    is_brptd = scheme in BRPTD_CIBP_SCHEMES
    values: dict[str, Any] = {
        "dataset": "ibrl",
        "payload": "cibp_bias",
        "scheme": scheme,
        "trial_id": 202600,
        "fold": 0,
        "block": 0,
        "round_number": 1,
        "phase": "camouflage",
        "nominal_malicious_ratio": 0.3,
        "actual_malicious_ratio": 0.3,
        "proof_mode": "contract",
        "execution_model": EXECUTION_MODEL_BY_SCHEME[scheme],
        "round_squared_error": 1.0,
        "cumulative_crse": 1.0,
        "burst_crse": 0.0,
        "forgery_attempt_count": 0 if is_brptd else None,
        "forgery_accept_count": 0 if is_brptd else None,
        "forged_residual_acceptance_rate": None,
        "honest_report_acceptance_rate": 1.0 if is_brptd else None,
        "report_acceptance_rate": 1.0 if is_brptd else None,
        "malicious_weight_share": None if scheme == "blind" else 0.2,
        "malicious_report_survival_rate": 1.0 if is_brptd else None,
        "mean_label_downshift": None,
        "weight_separation_auc": None if scheme == "blind" else 0.8,
        "valid_update": True,
    }
    values.update(overrides)
    return CIBPComparisonRoundMetrics(**values)


def _trial_metrics(
    scheme: str = "brptd_proof_on_forged",
    **overrides: Any,
) -> CIBPComparisonTrialMetrics:
    is_brptd = scheme in BRPTD_CIBP_SCHEMES
    forgery_profile: dict[str, tuple[int | None, int | None, float | None]] = {
        "brptd_proof_on_forged": (10, 0, 0.0),
        "brptd_proof_off_forged": (10, 10, 1.0),
        "brptd_proof_on_consistent": (0, 0, None),
    }
    attempts, accepts, acceptance_rate = forgery_profile.get(scheme, (None, None, None))
    values: dict[str, Any] = {
        "dataset": "ibrl",
        "payload": "cibp_bias",
        "scheme": scheme,
        "trial_id": 202600,
        "fold": 0,
        "block": 0,
        "nominal_malicious_ratio": 0.3,
        "actual_malicious_ratio": 0.3,
        "proof_mode": "contract",
        "execution_model": EXECUTION_MODEL_BY_SCHEME[scheme],
        "cumulative_crse": 3.0,
        "burst_crse": 2.0,
        "forgery_attempt_count": attempts,
        "forgery_accept_count": accepts,
        "forged_residual_acceptance_rate": acceptance_rate,
        "honest_report_acceptance_rate": 1.0 if is_brptd else None,
        "report_acceptance_rate": 0.8 if is_brptd else None,
        "mean_burst_malicious_weight_share": None if scheme == "blind" else 0.2,
        "mean_burst_malicious_report_survival_rate": 0.0 if is_brptd else None,
        "mean_label_downshift": 5.0 if is_brptd else None,
        "mean_burst_weight_separation_auc": None if scheme == "blind" else 0.8,
        "invalid_round_rate": 0.0,
        "uncalculable_weight_share_count": 10 if scheme == "blind" else 0,
        "uncalculable_auc_count": 10 if scheme == "blind" else 0,
    }
    values.update(overrides)
    return CIBPComparisonTrialMetrics(**values)


def _paired_metrics(**overrides: Any) -> CIBPBaselinePairedMetrics:
    values: dict[str, Any] = {
        "dataset": "ibrl",
        "payload": "cibp_bias",
        "baseline": "opttf",
        "baseline_execution_model": "online",
        "trial_id": 202600,
        "fold": 0,
        "block": 0,
        "nominal_malicious_ratio": 0.3,
        "actual_malicious_ratio": 0.3,
        "proof_mode": "contract",
        "secure_brptd_burst_crse": 2.0,
        "baseline_burst_crse": 4.0,
        "burst_crse_difference": 2.0,
        "secure_brptd_reduction": 0.5,
    }
    values.update(overrides)
    return CIBPBaselinePairedMetrics(**values)


def _summary_metrics(**overrides: Any) -> CIBPComparisonSummaryMetrics:
    values: dict[str, Any] = {
        "comparison_scope": "scheme",
        "dataset": "ibrl",
        "payload": "cibp_bias",
        "nominal_malicious_ratio": 0.3,
        "subject": "brptd_proof_on_forged",
        "execution_model": "online",
        "metric": "burst_crse",
        "trial_count": 20,
        "calculable_count": 20,
        "uncalculable_count": 0,
        "mean": 2.0,
        "sample_std": 0.5,
        "ci95_lower": 1.5,
        "ci95_upper": 2.5,
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": 20260901,
    }
    values.update(overrides)
    return CIBPComparisonSummaryMetrics(**values)


def _comparison_trial_group(
    *,
    trial_id: int = 202600,
    dataset: str = "ibrl",
    payload: str = "cibp_bias",
    nominal_malicious_ratio: float = 0.3,
    actual_malicious_ratio: float = 0.3,
    proof_mode: str = "contract",
    burst_crse_by_scheme: dict[str, float] | None = None,
) -> tuple[CIBPComparisonTrialMetrics, ...]:
    """构造同一试验下满足严格证明字段契约的十方案记录。"""

    burst_values = {
        "brptd_proof_on_forged": 2.0,
        "brptd_proof_off_forged": 2.5,
        "brptd_proof_on_consistent": 3.0,
        "opttf": 4.0,
        "tdadp": 1.0,
        "eptd": 0.0,
        "blind": 3.5,
        "rctd": 5.0,
        "tgtd": 3.0,
        "iptd": 2.0,
    }
    if burst_crse_by_scheme is not None:
        burst_values.update(burst_crse_by_scheme)
    return tuple(
        _trial_metrics(
            scheme,
            dataset=dataset,
            payload=payload,
            trial_id=trial_id,
            nominal_malicious_ratio=nominal_malicious_ratio,
            actual_malicious_ratio=actual_malicious_ratio,
            proof_mode=proof_mode,
            burst_crse=burst_values[scheme],
        )
        for scheme in CIBP_COMPARISON_SCHEMES
    )


def _validation_pair(
    *,
    trial_id: int = 202600,
    dataset: str = "ibrl",
    payload: str = "cibp_bias",
    nominal_malicious_ratio: float = 0.3,
    proof_on_worst_burst_crse: float = 2.0,
    verification_gain: float | None = 0.5,
) -> ValidationPairRecord:
    """以结构协议构造验证配对记录，不依赖实验模块的具体类型。"""

    return SimpleNamespace(
        dataset=dataset,
        payload=payload,
        trial_id=trial_id,
        nominal_malicious_ratio=nominal_malicious_ratio,
        proof_on_worst_burst_crse=proof_on_worst_burst_crse,
        verification_gain=verification_gain,
        paired_verification_gain=0.75,
    )


class CIBPComparisonFormulaTests(unittest.TestCase):
    """锁定逐轮 cRSE 与带符号降低公式。"""

    def test_sixteenth_stock_day_is_part_of_full_and_burst_crse(self) -> None:
        estimates = np.zeros((16, 2))
        truths = np.zeros_like(estimates)
        truths[-1] = (3.0, 4.0)

        squared, cumulative, burst = crse_prefixes(estimates, truths)

        self.assertEqual(16, len(squared))
        self.assertEqual((0.0,) * 15 + (25.0,), squared)
        self.assertEqual((0.0,) * 15 + (5.0,), cumulative)
        self.assertEqual(cumulative, burst)

    def test_crse_prefixes_follow_formula_and_burst_boundary(self) -> None:
        truths = np.zeros((7, 2), dtype=np.float64)
        estimates = np.array([[3.0, 4.0]] * 7, dtype=np.float64)

        squared, cumulative, burst = crse_prefixes(estimates, truths, camouflage_rounds=5)

        self.assertEqual((25.0,) * 7, squared)
        np.testing.assert_allclose(cumulative, 5.0 * np.sqrt(np.arange(1, 8)))
        np.testing.assert_allclose(burst, (0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0 * math.sqrt(2.0)))

    def test_secure_brptd_reduction_is_unclipped_and_zero_safe(self) -> None:
        self.assertEqual(0.75, secure_brptd_reduction(4.0, 1.0))
        self.assertEqual(-0.5, secure_brptd_reduction(2.0, 3.0))
        self.assertIsNone(secure_brptd_reduction(0.0, 0.0))

    def test_crse_prefixes_reject_invalid_arrays(self) -> None:
        valid = np.zeros((7, 2), dtype=np.float64)
        invalid_pairs = (
            (np.zeros(7), valid),
            (np.zeros((1, 1, 1)), valid),
            (np.empty((0, 2)), np.empty((0, 2))),
            (np.empty((2, 0)), np.empty((2, 0))),
            (np.zeros((7, 1)), valid),
            (np.full((7, 2), np.nan), valid),
            (valid, np.full((7, 2), np.inf)),
            ([["非法"]], [[0.0]]),
        )

        for estimates, truths in invalid_pairs:
            with self.subTest(estimates=np.shape(estimates), truths=np.shape(truths)):
                with self.assertRaises(CIBPComparisonMetricError):
                    crse_prefixes(estimates, truths)

    def test_crse_prefixes_reject_invalid_camouflage_rounds(self) -> None:
        matrix = np.zeros((7, 2), dtype=np.float64)

        for camouflage_rounds in (True, 1.0, 0, -1, 7, 8):
            with self.subTest(camouflage_rounds=camouflage_rounds):
                with self.assertRaises(CIBPComparisonMetricError):
                    crse_prefixes(matrix, matrix, camouflage_rounds=camouflage_rounds)  # type: ignore[arg-type]

    def test_secure_brptd_reduction_rejects_invalid_scalars(self) -> None:
        invalid_values = (True, False, "1", None, -1, math.inf, -math.inf, math.nan)

        for value in invalid_values:
            with self.subTest(position="baseline", value=value):
                with self.assertRaises(CIBPComparisonMetricError):
                    secure_brptd_reduction(value, 1.0)  # type: ignore[arg-type]
            with self.subTest(position="secure", value=value):
                with self.assertRaises(CIBPComparisonMetricError):
                    secure_brptd_reduction(1.0, value)  # type: ignore[arg-type]


class CIBPComparisonSchemaTests(unittest.TestCase):
    """锁定十方案标识、执行模型和四个 CSV 的字段顺序。"""

    def test_fixed_scheme_order_execution_models_and_round_schema(self) -> None:
        self.assertEqual(
            (
                "brptd_proof_on_forged",
                "brptd_proof_off_forged",
                "brptd_proof_on_consistent",
                "opttf",
                "tdadp",
                "eptd",
                "blind",
                "rctd",
                "tgtd",
                "iptd",
            ),
            CIBP_COMPARISON_SCHEMES,
        )
        self.assertEqual(CIBP_COMPARISON_SCHEMES[:3], BRPTD_CIBP_SCHEMES)
        self.assertEqual(
            {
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
            },
            EXECUTION_MODEL_BY_SCHEME,
        )
        self.assertEqual("scheme", CIBP_COMPARISON_ROUND_FIELDS[2])
        self.assertIn("round_squared_error", CIBP_COMPARISON_ROUND_FIELDS)
        self.assertIn("burst_crse", CIBP_COMPARISON_ROUND_FIELDS)

    def test_all_record_types_are_frozen_and_emit_only_fixed_fields(self) -> None:
        records_and_fields = (
            (_round_metrics(), CIBP_COMPARISON_ROUND_FIELDS),
            (_trial_metrics(), CIBP_COMPARISON_TRIAL_FIELDS),
            (_paired_metrics(), CIBP_BASELINE_PAIRED_FIELDS),
            (_summary_metrics(), CIBP_COMPARISON_SUMMARY_FIELDS),
        )

        for record, fields in records_and_fields:
            with self.subTest(record_type=type(record).__name__):
                self.assertEqual(fields, tuple(record.as_record()))
                self.assertEqual(len(fields), len(record.as_record()))
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    record.dataset = "bmaq"  # type: ignore[misc]


class CIBPComparisonRecordValidationTests(unittest.TestCase):
    """覆盖四类冻结记录的类型、范围和跨字段约束。"""

    def test_scheme_and_execution_model_must_match_fixed_contract(self) -> None:
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_round_metrics(), scheme="unknown")
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_trial_metrics("tdadp"), execution_model="online")
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_paired_metrics(), baseline="unknown")
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(
                _paired_metrics(baseline="tdadp", baseline_execution_model="legacy_batch"),
                baseline_execution_model="online",
            )

    def test_fixed_identifiers_reject_empty_and_unknown_values(self) -> None:
        replacements = (
            {"dataset": ""},
            {"dataset": "unknown"},
            {"payload": ""},
            {"payload": "bias"},
            {"phase": ""},
            {"phase": "attack"},
            {"proof_mode": ""},
            {"proof_mode": "unknown"},
        )

        for replacement in replacements:
            with self.subTest(replacement=replacement):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_round_metrics(), **replacement)

        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_summary_metrics(), comparison_scope="unknown")
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_summary_metrics(), subject="")
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_summary_metrics(), metric="")

    def test_nonnegative_metrics_and_ratios_reject_invalid_values(self) -> None:
        for field in ("round_squared_error", "cumulative_crse", "burst_crse"):
            for value in (-1.0, math.nan, math.inf, True, "1"):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(CIBPComparisonMetricError):
                        _replace(_round_metrics(), **{field: value})

        for field in (
            "nominal_malicious_ratio",
            "actual_malicious_ratio",
            "forged_residual_acceptance_rate",
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "malicious_weight_share",
            "malicious_report_survival_rate",
            "weight_separation_auc",
        ):
            with self.subTest(field=field):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_round_metrics(), **{field: 1.01})

    def test_counts_reject_negative_and_boolean_values(self) -> None:
        for field in ("trial_id", "fold", "block", "round_number", "forgery_attempt_count"):
            for value in (-1, True):
                with self.subTest(record="round", field=field, value=value):
                    with self.assertRaises(CIBPComparisonMetricError):
                        _replace(_round_metrics(), **{field: value})

        for field in ("uncalculable_weight_share_count", "uncalculable_auc_count"):
            for value in (-1, False):
                with self.subTest(record="trial", field=field, value=value):
                    with self.assertRaises(CIBPComparisonMetricError):
                        _replace(_trial_metrics(), **{field: value})

        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(_summary_metrics(), bootstrap_resamples=0)

    def test_valid_update_requires_a_boolean(self) -> None:
        for value in (0, 1, None, "true"):
            with self.subTest(value=value):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_round_metrics(), valid_update=value)

    def test_external_schemes_reject_all_proof_specific_fields(self) -> None:
        round_fields = (
            "forgery_attempt_count",
            "forgery_accept_count",
            "forged_residual_acceptance_rate",
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "malicious_report_survival_rate",
            "mean_label_downshift",
        )
        trial_fields = (
            "forgery_attempt_count",
            "forgery_accept_count",
            "forged_residual_acceptance_rate",
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "mean_burst_malicious_report_survival_rate",
            "mean_label_downshift",
        )

        for field in round_fields:
            with self.subTest(record="round", field=field):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_round_metrics("opttf"), **{field: 0})
        for field in trial_fields:
            with self.subTest(record="trial", field=field):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_trial_metrics("opttf"), **{field: 0})

    def test_blind_rejects_weight_and_auc_values(self) -> None:
        for field in ("malicious_weight_share", "weight_separation_auc"):
            with self.subTest(record="round", field=field):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_round_metrics("blind"), **{field: 0.0})
        for field in ("mean_burst_malicious_weight_share", "mean_burst_weight_separation_auc"):
            with self.subTest(record="trial", field=field):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_trial_metrics("blind"), **{field: 0.0})

    def test_signed_pair_and_summary_values_remain_unclipped(self) -> None:
        pair = _paired_metrics(
            secure_brptd_burst_crse=3.0,
            baseline_burst_crse=2.0,
            burst_crse_difference=-1.0,
            secure_brptd_reduction=-0.5,
        )
        summary = _summary_metrics(mean=-0.5, ci95_lower=-0.75, ci95_upper=-0.25)

        self.assertEqual(-1.0, pair.burst_crse_difference)
        self.assertEqual(-0.5, pair.secure_brptd_reduction)
        self.assertEqual(-0.5, summary.mean)

        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(pair, secure_brptd_reduction=1.01)
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(pair, burst_crse_difference=math.nan)
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(summary, sample_std=-0.1)

    def test_paired_metrics_reject_inconsistent_derived_values(self) -> None:
        invalid_derived_values = (
            {"burst_crse_difference": 2.1},
            {"secure_brptd_reduction": 0.4},
        )

        for replacement in invalid_derived_values:
            with self.subTest(replacement=replacement):
                with self.assertRaises(CIBPComparisonMetricError):
                    _paired_metrics(**replacement)

    def test_paired_metrics_enforce_reduction_presence_by_baseline(self) -> None:
        invalid_reduction_presence = (
            {
                "secure_brptd_burst_crse": 0.0,
                "baseline_burst_crse": 0.0,
                "burst_crse_difference": 0.0,
                "secure_brptd_reduction": 0.0,
            },
            {"secure_brptd_reduction": None},
        )

        for replacement in invalid_reduction_presence:
            with self.subTest(replacement=replacement):
                with self.assertRaises(CIBPComparisonMetricError):
                    _paired_metrics(**replacement)

    def test_paired_metrics_accept_close_derived_values_and_negative_reduction(self) -> None:
        close = _paired_metrics(
            secure_brptd_burst_crse=2.0,
            baseline_burst_crse=3.0,
            burst_crse_difference=1.0 + 5e-13,
            secure_brptd_reduction=(1.0 / 3.0) + 5e-13,
        )
        negative = _paired_metrics(
            secure_brptd_burst_crse=3.0,
            baseline_burst_crse=2.0,
            burst_crse_difference=-1.0,
            secure_brptd_reduction=-0.5,
        )

        self.assertGreater(close.secure_brptd_reduction or 0.0, 0.0)
        self.assertEqual(-0.5, negative.secure_brptd_reduction)

    def test_round_and_trial_reject_inconsistent_forgery_acceptance_rate(self) -> None:
        factories = (_round_metrics, _trial_metrics)

        for factory in factories:
            with self.subTest(record_type=factory.__name__):
                with self.assertRaises(CIBPComparisonMetricError):
                    factory(
                        forgery_attempt_count=3,
                        forgery_accept_count=1,
                        forged_residual_acceptance_rate=0.5,
                    )

    def test_round_and_trial_accept_consistent_noninteger_forgery_rate(self) -> None:
        round_metrics = _round_metrics(
            forgery_attempt_count=3,
            forgery_accept_count=1,
            forged_residual_acceptance_rate=1.0 / 3.0,
        )
        trial_metrics = _trial_metrics(
            forgery_attempt_count=3,
            forgery_accept_count=1,
            forged_residual_acceptance_rate=1.0 / 3.0,
        )

        self.assertEqual(1.0 / 3.0, round_metrics.forged_residual_acceptance_rate)
        self.assertEqual(1.0 / 3.0, trial_metrics.forged_residual_acceptance_rate)

    def test_summary_counts_and_statistics_are_consistent(self) -> None:
        empty = _summary_metrics(
            trial_count=20,
            calculable_count=0,
            uncalculable_count=20,
            mean=None,
            sample_std=None,
            ci95_lower=None,
            ci95_upper=None,
        )
        one = _summary_metrics(
            trial_count=1,
            calculable_count=1,
            uncalculable_count=0,
            mean=2.0,
            sample_std=None,
            ci95_lower=None,
            ci95_upper=None,
        )

        self.assertIsNone(empty.mean)
        self.assertEqual(2.0, one.mean)
        invalid_replacements = (
            {"calculable_count": 19},
            {"calculable_count": True},
            {"uncalculable_count": -1},
            {"mean": None},
            {"ci95_lower": None},
            {"ci95_upper": None},
        )
        for replacement in invalid_replacements:
            with self.subTest(replacement=replacement):
                with self.assertRaises(CIBPComparisonMetricError):
                    _replace(_summary_metrics(), **replacement)
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(empty, mean=0.0)
        with self.assertRaises(CIBPComparisonMetricError):
            dataclasses.replace(one, sample_std=0.0)


class CIBPBaselinePairingTests(unittest.TestCase):
    """锁定同一试验十方案分组和七基线配对口径。"""

    def test_builds_fixed_baseline_order_against_secure_brptd(self) -> None:
        records = tuple(reversed(_comparison_trial_group()))

        pairs = build_baseline_paired_metrics(records)

        self.assertEqual(BASELINE_NAMES, tuple(record.baseline for record in pairs))
        self.assertEqual((2.0,) * len(BASELINE_NAMES), tuple(record.secure_brptd_burst_crse for record in pairs))
        self.assertEqual(
            tuple(EXECUTION_MODEL_BY_SCHEME[name] for name in BASELINE_NAMES),
            tuple(record.baseline_execution_model for record in pairs),
        )
        by_baseline = {record.baseline: record for record in pairs}
        self.assertEqual(2.0, by_baseline["opttf"].burst_crse_difference)
        self.assertEqual(0.5, by_baseline["opttf"].secure_brptd_reduction)
        self.assertEqual(-1.0, by_baseline["tdadp"].burst_crse_difference)
        self.assertEqual(-1.0, by_baseline["tdadp"].secure_brptd_reduction)
        self.assertEqual(-2.0, by_baseline["eptd"].burst_crse_difference)
        self.assertIsNone(by_baseline["eptd"].secure_brptd_reduction)

    def test_rejects_missing_duplicate_or_cross_key_scheme_records(self) -> None:
        complete = _comparison_trial_group()
        invalid_groups = (
            complete[:-1],
            (*complete, complete[0]),
            (_replace(complete[0], block=1), *complete[1:]),
        )

        for records in invalid_groups:
            with self.subTest(record_count=len(records)):
                with self.assertRaises(CIBPComparisonMetricError):
                    build_baseline_paired_metrics(records)

    def test_empty_pairing_input_returns_empty_tuple(self) -> None:
        self.assertEqual((), build_baseline_paired_metrics(()))


class CIBPComparisonSummaryTests(unittest.TestCase):
    """覆盖长格式 BCa 汇总、配对试验去重和指标枚举。"""

    def test_summary_metric_enumerations_match_each_scope(self) -> None:
        self.assertEqual(
            (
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
            ),
            SCHEME_SUMMARY_METRICS,
        )
        self.assertEqual(
            ("proof_on_worst_burst_crse", "verification_gain", "paired_verification_gain"), VALIDATION_SUMMARY_METRICS
        )
        self.assertEqual(("burst_crse_difference", "secure_brptd_reduction"), BASELINE_SUMMARY_METRICS)

        valid = (
            _summary_metrics(metric=SCHEME_SUMMARY_METRICS[0]),
            _summary_metrics(
                comparison_scope="validation_pair",
                subject="brptd_validation",
                execution_model="online",
                metric=VALIDATION_SUMMARY_METRICS[0],
            ),
            _summary_metrics(
                comparison_scope="baseline_pair",
                subject="opttf",
                execution_model="online",
                metric=BASELINE_SUMMARY_METRICS[0],
            ),
        )
        self.assertEqual(3, len(valid))

        invalid = (
            {"metric": "burst_crsee"},
            {
                "comparison_scope": "validation_pair",
                "subject": "brptd_validation",
                "execution_model": "online",
                "metric": "burst_crse",
            },
            {
                "comparison_scope": "baseline_pair",
                "subject": "opttf",
                "execution_model": "online",
                "metric": "verification_gain",
            },
            {"metric": "secure_brptd_reduction"},
        )
        for overrides in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaises(CIBPComparisonMetricError):
                    _summary_metrics(**overrides)

    def test_summarizes_twenty_trials_deterministically_in_stable_order(self) -> None:
        trial_records: list[CIBPComparisonTrialMetrics] = []
        validation_records: list[ValidationPairRecord] = []
        for offset, trial_id in enumerate(range(202600, 202620)):
            secure_error = 2.0 + (offset / 100.0)
            trial_records.extend(
                _comparison_trial_group(
                    trial_id=trial_id,
                    burst_crse_by_scheme={
                        "brptd_proof_on_forged": secure_error,
                        "tdadp": 1.0,
                        "eptd": 0.0,
                    },
                )
            )
            validation_records.append(
                _validation_pair(
                    trial_id=trial_id,
                    proof_on_worst_burst_crse=secure_error,
                    verification_gain=None if offset % 4 == 0 else 0.25 + (offset / 100.0),
                )
            )
        baseline_records = build_baseline_paired_metrics(trial_records)

        first = summarize_cibp_comparison(
            trial_records,
            validation_records,
            baseline_records,
            resamples=64,
            seed=20260901,
        )
        second = summarize_cibp_comparison(
            tuple(reversed(trial_records)),
            tuple(reversed(validation_records)),
            tuple(reversed(baseline_records)),
            resamples=64,
            seed=20260901,
        )

        self.assertEqual(first, second)
        self.assertEqual(117, len(first))
        self.assertEqual(next(row.mean for row in first if row.metric == "paired_verification_gain"), 0.75)
        ordering = tuple(
            (
                row.comparison_scope,
                row.dataset,
                row.payload,
                row.nominal_malicious_ratio,
                row.subject,
                row.metric,
            )
            for row in first
        )
        self.assertEqual(tuple(sorted(ordering)), ordering)

        blind_auc = next(
            row
            for row in first
            if row.comparison_scope == "scheme"
            and row.subject == "blind"
            and row.metric == "mean_burst_weight_separation_auc"
        )
        self.assertEqual((20, 0, 20), (blind_auc.trial_count, blind_auc.calculable_count, blind_auc.uncalculable_count))
        self.assertEqual(
            (None, None, None, None), (blind_auc.mean, blind_auc.sample_std, blind_auc.ci95_lower, blind_auc.ci95_upper)
        )

        negative_reduction = next(
            row
            for row in first
            if row.comparison_scope == "baseline_pair"
            and row.subject == "tdadp"
            and row.metric == "secure_brptd_reduction"
        )
        self.assertIsNotNone(negative_reduction.mean)
        self.assertLess(negative_reduction.mean or 0.0, 0.0)

        zero_denominator = next(
            row
            for row in first
            if row.comparison_scope == "baseline_pair"
            and row.subject == "eptd"
            and row.metric == "secure_brptd_reduction"
        )
        self.assertEqual(
            (20, 0, 20),
            (zero_denominator.trial_count, zero_denominator.calculable_count, zero_denominator.uncalculable_count),
        )
        self.assertEqual(
            (None, None, None, None),
            (
                zero_denominator.mean,
                zero_denominator.sample_std,
                zero_denominator.ci95_lower,
                zero_denominator.ci95_upper,
            ),
        )

        verification_gain = next(
            row for row in first if row.comparison_scope == "validation_pair" and row.metric == "verification_gain"
        )
        self.assertEqual(
            (20, 15, 5),
            (verification_gain.trial_count, verification_gain.calculable_count, verification_gain.uncalculable_count),
        )

    def test_single_calculable_trial_has_only_a_mean(self) -> None:
        summaries = summarize_cibp_comparison((_trial_metrics(),), (), (), resamples=8, seed=7)
        burst = next(row for row in summaries if row.metric == "burst_crse")

        self.assertEqual(1, burst.trial_count)
        self.assertEqual(2.0, burst.mean)
        self.assertEqual((None, None, None), (burst.sample_std, burst.ci95_lower, burst.ci95_upper))

    def test_rejects_duplicate_trial_ids_in_every_scope(self) -> None:
        duplicate_trial = _trial_metrics()
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((duplicate_trial, duplicate_trial), (), (), resamples=8)

        duplicate_validation = _validation_pair()
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((), (duplicate_validation, duplicate_validation), (), resamples=8)

        duplicate_baseline = _paired_metrics()
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((), (), (duplicate_baseline, duplicate_baseline), resamples=8)

    def test_rejects_invalid_bootstrap_arguments_and_nonfinite_values(self) -> None:
        self.assertEqual((), summarize_cibp_comparison((), (), ()))
        for resamples in (True, 0, -1, 1.5):
            with self.subTest(resamples=resamples):
                with self.assertRaises(CIBPComparisonMetricError):
                    summarize_cibp_comparison((), (), (), resamples=resamples)  # type: ignore[arg-type]
        for seed in (True, -1, 1.5):
            with self.subTest(seed=seed):
                with self.assertRaises(CIBPComparisonMetricError):
                    summarize_cibp_comparison((), (), (), seed=seed)  # type: ignore[arg-type]

        invalid_value = _validation_pair(verification_gain=math.nan)
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((), (invalid_value,), (), resamples=8)

    def test_rejects_inconsistent_execution_models_inside_summary_groups(self) -> None:
        trial = _trial_metrics()
        inconsistent_trial = _namespace_record(trial, trial_id=202601, execution_model="legacy_batch")
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((trial, inconsistent_trial), (), (), resamples=8)

        baseline = _paired_metrics()
        inconsistent_baseline = _namespace_record(
            baseline,
            trial_id=202601,
            baseline_execution_model="legacy_batch",
        )
        with self.assertRaises(CIBPComparisonMetricError):
            summarize_cibp_comparison((), (), (baseline, inconsistent_baseline), resamples=8)


if __name__ == "__main__":
    unittest.main()

"""外部基线对比指标的回归测试。"""

from __future__ import annotations

import unittest

import numpy as np

from brptd.comparison_metrics import (
    COMPARISON_ROUND_METRIC_FIELDS,
    ComparisonRoundMetrics,
    ComparisonTrialMetrics,
    cumulative_crse_prefix,
    summarize_comparison_trial_metrics,
)


class ComparisonMetricTests(unittest.TestCase):
    """验证前缀累计 cRSE 的计算口径。"""

    def test_cumulative_crse_prefix_uses_all_previous_rounds(self) -> None:
        estimates = np.array(
            [[1.0, 0.0], [0.0, 2.0 * 2.0**0.5], [0.0, 0.0]],
            dtype=np.float64,
        )
        truths = np.zeros((3, 2), dtype=np.float64)

        result = cumulative_crse_prefix(estimates, truths)

        np.testing.assert_allclose(result, (1.0, 3.0, 3.0))

    def test_cumulative_crse_prefix_is_monotone(self) -> None:
        values = cumulative_crse_prefix([[0.0], [3.0]], [[0.0], [0.0]])

        self.assertEqual((0.0, 3.0), values)
        self.assertGreaterEqual(values[1], values[0])

    def test_round_record_uses_fixed_field_order(self) -> None:
        record = ComparisonRoundMetrics(
            dataset="ibrl",
            attack="bias",
            scheme="brptd",
            trial_id=202600,
            fold=0,
            block=0,
            round_index=0,
            nominal_malicious_ratio=0.3,
            actual_malicious_ratio=0.3,
            proof_mode="contract",
            execution_model="online",
            round_error=1.0,
            cumulative_crse=1.0,
            malicious_weight_share=0.0,
            proof_acceptance_rate=1.0,
            valid_update=True,
        )

        self.assertEqual(COMPARISON_ROUND_METRIC_FIELDS, tuple(record.as_record()))

    def test_summary_groups_trials_by_scheme_and_preserves_nulls(self) -> None:
        first = ComparisonTrialMetrics(
            dataset="ibrl",
            attack="bias",
            scheme="opttf",
            trial_id=202600,
            fold=0,
            block=0,
            nominal_malicious_ratio=0.3,
            actual_malicious_ratio=0.3,
            proof_mode="contract",
            execution_model="online",
            cumulative_crse=2.0,
            relative_cumulative_crse_to_brptd=2.0,
            mean_malicious_weight_share=0.4,
            proof_acceptance_rate=None,
            invalid_round_rate=0.0,
        )
        second = ComparisonTrialMetrics(
            dataset="ibrl",
            attack="bias",
            scheme="opttf",
            trial_id=202601,
            fold=0,
            block=1,
            nominal_malicious_ratio=0.3,
            actual_malicious_ratio=0.3,
            proof_mode="contract",
            execution_model="online",
            cumulative_crse=4.0,
            relative_cumulative_crse_to_brptd=4.0,
            mean_malicious_weight_share=0.6,
            proof_acceptance_rate=None,
            invalid_round_rate=0.2,
        )

        summary = summarize_comparison_trial_metrics((first, second), resamples=10, seed=3)
        indexed = {record.metric: record for record in summary}

        self.assertEqual("opttf", indexed["cumulative_crse"].scheme)
        self.assertEqual(3.0, indexed["cumulative_crse"].mean)
        self.assertEqual(2, indexed["proof_acceptance_rate"].uncalculable_count)
        self.assertIsNone(indexed["proof_acceptance_rate"].mean)


if __name__ == "__main__":
    unittest.main()

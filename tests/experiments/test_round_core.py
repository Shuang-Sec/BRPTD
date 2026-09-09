"""实验运行器公共轮次运算的回归测试。"""

from __future__ import annotations

import unittest

import numpy as np

from brptd.experiments.round_core import compute_residual_scores, initial_reference, weighted_update
from brptd.numeric import ResidualBinConfig


class RoundCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ResidualBinConfig.from_standardized_domains(((-5.0, 5.0), (-5.0, 5.0)), bin_count=8)

    def test_initial_reference_uses_only_present_reports(self) -> None:
        reports = np.array([[1.0, 3.0], [9.0, 9.0], [3.0, 1.0]])
        result = initial_reference(reports, np.array([True, False, True]), np.array([-1.0, -1.0]))

        np.testing.assert_array_equal(result, np.array([2.0, 2.0]))

    def test_initial_reference_copies_fallback_when_all_reports_are_missing(self) -> None:
        fallback = np.array([4.0, 5.0])
        result = initial_reference(np.full((2, 2), np.nan), np.zeros(2, dtype=bool), fallback)

        result[0] = 99.0
        np.testing.assert_array_equal(fallback, np.array([4.0, 5.0]))

    def test_residual_scores_match_numeric_bucket_contract(self) -> None:
        reports = np.array([[1.0, -1.0], [99.0, 99.0], [0.0, 0.0]])
        exact, proxy, labels = compute_residual_scores(
            reports,
            np.array([True, False, True]),
            np.array([0.0, 0.0]),
            self.config,
        )

        self.assertGreater(exact[0], 0.0)
        self.assertGreaterEqual(proxy[0], exact[0])
        self.assertEqual(0.0, exact[1])
        self.assertEqual(0.0, proxy[1])
        self.assertEqual(0, labels[1])
        self.assertEqual(0.0, exact[2])

    def test_weighted_update_ignores_missing_and_zero_weight_reports(self) -> None:
        reports = np.array([[1.0, 2.0], [100.0, 100.0], [3.0, 4.0]])
        result = weighted_update(
            reports,
            np.array([True, False, True]),
            (0.25, 0.75, 0.75),
            np.array([-1.0, -1.0]),
        )

        np.testing.assert_allclose(result, np.array([2.5, 3.5]))

    def test_weighted_update_uses_fallback_when_weight_sum_is_zero(self) -> None:
        fallback = np.array([7.0, 8.0])
        result = weighted_update(
            np.zeros((2, 2)),
            np.ones(2, dtype=bool),
            (0.0, 0.0),
            fallback,
        )

        np.testing.assert_array_equal(result, fallback)
        self.assertIsNot(result, fallback)


if __name__ == "__main__":
    unittest.main()

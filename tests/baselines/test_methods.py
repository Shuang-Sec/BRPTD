"""五个迁移外部基线的数值行为测试。"""

from __future__ import annotations

import unittest

import numpy as np

from brptd.baselines import BaselineError, run_baseline


class BaselineMethodTests(unittest.TestCase):
    """确保所有方案共享统一输入且不会使用缺失报告。"""

    def test_opttf_keeps_missing_worker_out_of_round_weights(self) -> None:
        reports = np.array([[[0.0], [10.0], [np.nan]]], dtype=np.float64)
        present = np.array([[True, True, False]], dtype=bool)

        trace = run_baseline("opttf", reports, present, np.array([0.0], dtype=np.float64))

        self.assertIsNotNone(trace.round_weights[0])
        weights = trace.round_weights[0]
        assert weights is not None
        self.assertEqual(0.0, weights[2])
        self.assertAlmostEqual(1.0, float(np.sum(weights)))

    def test_eptd_carries_reference_through_an_empty_round(self) -> None:
        reports = np.array([[[2.0]], [[np.nan]]], dtype=np.float64)
        present = np.array([[True], [False]], dtype=bool)

        trace = run_baseline("eptd", reports, present, np.array([0.0], dtype=np.float64))

        self.assertEqual((True, False), trace.valid_updates)
        self.assertEqual(float(trace.estimates[0, 0]), float(trace.estimates[1, 0]))
        second_weights = trace.round_weights[1]
        assert second_weights is not None
        self.assertEqual(0.0, float(np.sum(second_weights)))

    def test_every_method_returns_finite_trace_without_mutating_reports(self) -> None:
        base = np.array([[[0.0], [1.0], [9.0]]], dtype=np.float64)
        reports = np.repeat(base, repeats=15, axis=0)
        original = reports.copy()
        present = np.ones((15, 3), dtype=bool)
        expected_models = {
            "opttf": "online",
            "tdadp": "legacy_batch",
            "eptd": "online",
            "blind": "online",
            "rctd": "legacy_batch",
        }

        for name, execution_model in expected_models.items():
            with self.subTest(name=name):
                trace = run_baseline(name, reports, present, np.array([0.0], dtype=np.float64))

                self.assertEqual((15, 1), trace.estimates.shape)
                self.assertTrue(np.all(np.isfinite(trace.estimates)))
                self.assertEqual(execution_model, trace.execution_model)
                self.assertEqual((True,) * 15, trace.valid_updates)
                for weights in trace.round_weights:
                    if weights is not None:
                        self.assertAlmostEqual(1.0, float(np.sum(weights)))
                        self.assertTrue(np.all(weights >= 0.0))
        np.testing.assert_array_equal(original, reports)

    def test_blind_has_no_worker_weight_semantics(self) -> None:
        trace = run_baseline(
            "blind",
            np.array([[[0.0], [1.0]]], dtype=np.float64),
            np.ones((1, 2), dtype=bool),
            np.array([0.0], dtype=np.float64),
        )

        self.assertEqual((None,), trace.round_weights)

    def test_unknown_baseline_is_rejected(self) -> None:
        with self.assertRaisesRegex(BaselineError, "未知"):
            run_baseline(
                "unknown",
                np.array([[[0.0]]], dtype=np.float64),
                np.ones((1, 1), dtype=bool),
                np.array([0.0], dtype=np.float64),
            )


if __name__ == "__main__":
    unittest.main()

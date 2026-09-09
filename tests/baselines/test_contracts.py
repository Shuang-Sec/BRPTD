"""外部基线共用输入契约的测试。"""

from __future__ import annotations

import unittest

import numpy as np

from brptd.baselines.contracts import BaselineError, BaselineTrace, active_indices, validate_inputs


class BaselineContractTests(unittest.TestCase):
    """验证缺失报告与轨迹元数据不能被静默误用。"""

    def test_validate_inputs_rejects_present_report_with_nan(self) -> None:
        reports = np.array([[[np.nan]]], dtype=np.float64)
        present = np.array([[True]], dtype=bool)

        with self.assertRaisesRegex(BaselineError, "有限"):
            validate_inputs(reports, present, np.array([0.0], dtype=np.float64))

    def test_validate_inputs_keeps_missing_nan_and_exposes_active_indices(self) -> None:
        reports, present, reference = validate_inputs(
            np.array([[[1.0], [np.nan], [3.0]]], dtype=np.float64),
            np.array([[True, False, True]], dtype=bool),
            np.array([0.0], dtype=np.float64),
        )

        self.assertEqual((0, 2), active_indices(present[0]))
        self.assertTrue(np.isnan(reports[0, 1, 0]))
        np.testing.assert_array_equal(reference, np.array([0.0], dtype=np.float64))

    def test_baseline_trace_rejects_weight_shape_mismatch(self) -> None:
        with self.assertRaisesRegex(BaselineError, "权重"):
            BaselineTrace(
                estimates=np.zeros((2, 1), dtype=np.float64),
                round_weights=(np.zeros(2, dtype=np.float64), np.zeros(3, dtype=np.float64)),
                valid_updates=(True, True),
                execution_model="online",
                worker_count=2,
            )


if __name__ == "__main__":
    unittest.main()

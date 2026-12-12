"""确认遗留对照只依赖当轮出席的受控样本，单人群体不引入虚构方差。"""

import numpy as np

from brptd.legacy_check import regroup
from brptd.simulation import build_base_scenario, derive_trial_seeds


def test_only_present_group_enters_center_and_spread() -> None:
    b = build_base_scenario(
        dataset="ibrl",
        worker_ids=["a", "b", "c", "d"],
        truth=np.zeros((3, 1)),
        present=np.array([[True, True, True, True], [True, False, True, True], [False, False, True, True]]),
        standardized_domains=[(-2, 2)],
        sigma_h=[0.5],
        seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
    )
    result = regroup(b, np.array([True, True, False, False]))
    low, high = sorted(b.honest_reports[0, :2, 0])
    np.testing.assert_allclose(result[0, :2, 0], (low + 3 * high) / 4)
    np.testing.assert_array_equal(result[1:], b.honest_reports[1:])
    np.testing.assert_array_equal(result[:, 2:], b.honest_reports[:, 2:])

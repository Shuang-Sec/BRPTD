"""重尾、事件时间和恢复阈值的确定性示例。"""

import numpy as np
import pytest

from brptd.simulation import build_base_scenario, derive_trial_seeds
from brptd.stress.design import diagnostics, groups, noise, recovery, simulate


def test_recovery_requires_three_valid_updates_and_preserves_censoring() -> None:
    good = np.array([True] * 8)
    good[4] = False
    errors = np.array([0, 0, 0, 1.5, 0, 0, 0, 0], dtype=float)
    out = recovery(errors, good, 3, 1.0)
    assert out["confirmation"] == 5 and out["recovery_start"] == 3
    assert out["peak"] == 1.5 and out["excess"] == 0.5
    good[-1] = False
    assert recovery(errors, good, 3, 1.0)["confirmation"] is None
    assert recovery(errors, good, 3, 1.0)["failed"] == 1
    assert recovery(np.ones(8), good, 3, 1.0)["failed"] == 1


def test_conditional_denominators_and_missing() -> None:
    row = diagnostics(
        dict(h_arrived=101, h_verified=100, h_cook=10, h_hampel_zero=9, h_partial=18, h_history_zero=4, h_positive=77)
    )
    assert row["reject_rate"] == 1 / 101
    assert row["cook_rate"] == 0.1
    assert row["hampel_zero_rate"] == 0.1 and row["partial_rate"] == 0.2
    assert row["history_zero_rate"] == 4 / 81
    assert row["excluded_rate"] == 24 / 101
    assert (
        diagnostics(
            dict.fromkeys(
                ("h_arrived", "h_verified", "h_cook", "h_hampel_zero", "h_partial", "h_history_zero", "h_positive"), 0
            )
        )["excluded_rate"]
        is None
    )


def test_honest_variance_and_grouping() -> None:
    sigma = np.array([1.0, 0.5])
    for kind in ("gaussian", "student3", "laplace"):
        values = noise(kind, 1, sigma, (4000, 100, 2))
        np.testing.assert_allclose(values.std(axis=(0, 1)), sigma, rtol=0.07)
    order = tuple(range(50))
    spread = groups(order, "spread")
    concentrated = groups(order, "concentrated")
    np.testing.assert_array_equal(np.bincount(spread[:15]), [5, 5, 5])
    assert np.all(concentrated[:15] == 0)
    np.testing.assert_array_equal(np.bincount(spread), np.bincount(concentrated))


def test_comparisons_share_the_event_and_noise() -> None:
    base = build_base_scenario(
        dataset="bmaq",
        worker_ids=tuple(map(str, range(12))),
        truth=np.zeros((100, 2)),
        present=np.ones((100, 12), dtype=bool),
        standardized_domains=((-10, 10), (-10, 10)),
        sigma_h=[0.05, 0.1],
        seeds=derive_trial_seeds("bmaq", 0, 0, 202600),
    )
    trial = simulate(base, "gaussian", "step", 4, 3)
    np.testing.assert_array_equal(trial.truth[:40], 0)
    np.testing.assert_array_equal(trial.truth[40:], 3)
    np.testing.assert_array_equal(trial.panel.reports[:, trial.bad], base.honest_reports[:, trial.bad])
    np.testing.assert_allclose(trial.panel.reports[40:, ~trial.bad], base.honest_reports[40:, ~trial.bad] + 3)
    no_step = simulate(base, "gaussian", "attack_only", 4, 3)
    np.testing.assert_array_equal(no_step.truth, 0)
    np.testing.assert_array_equal(no_step.panel.reports[:, ~trial.bad], base.honest_reports[:, ~trial.bad])
    assert no_step.start == 40
    with pytest.raises(ValueError):
        simulate(base, "gaussian", "unknown", 4, 3)

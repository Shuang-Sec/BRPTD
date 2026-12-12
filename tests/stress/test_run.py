"""配对场景组合与逐轮分母对照。"""

import numpy as np

from brptd.simulation import build_base_scenario, derive_trial_seeds
from brptd.stress.design import simulate
from brptd.stress.run import arms, settings, summarize


def test_grid_includes_clean_attack_only_and_reference_follower() -> None:
    grid = list(settings(12))
    assert len(grid) == len(set(grid))
    assert ("tail", "student3", "bias", 4, 0, "single") in grid
    assert ("tail", "laplace", "clean", 0, 0, "single") in grid
    assert ("recovery", "gaussian", "initial", 4, -5, "spread") in grid
    assert ("recovery", "gaussian", "hold", 4, 3, "concentrated") in grid
    assert ("recovery", "gaussian", "attack_only", 4, 3, "spread") in grid
    assert ("recovery", "gaussian", "step", 0, 3, "spread") in grid


def test_numeric_trace_and_classical_share_prefix_and_valid_denominator() -> None:
    base = build_base_scenario(
        dataset="bmaq",
        worker_ids=tuple(map(str, range(12))),
        truth=np.zeros((100, 2)),
        present=np.ones((100, 12), dtype=bool),
        standardized_domains=((-10, 10), (-10, 10)),
        sigma_h=[0.05, 0.1],
        seeds=derive_trial_seeds("bmaq", 0, 0, 202600),
    )
    trial = simulate(base, "gaussian", "hold", 4, 3)
    result = dict(arms(base, trial, "hold", "spread"))
    assert set(result) == {"mean", "median", "trim05", "trim10", "trim20", "full", "no_window", "no_history"}
    for method, rows in result.items():
        assert len(rows) == 100
        totals = summarize(rows, 40, 0.25, 2)
        assert totals["valid"] == 100
        whole, post = totals["crse"], totals["post_crse"]
        assert whole is not None and post is not None and whole >= post
        if method == "full":
            assert totals["h_arrived"] == 800
            assert totals["h_verified"] == 800
            cook = totals["h_cook"]
            assert cook is not None and cook >= 0
        if method == "median":
            assert totals["mu"] is None
            assert totals["h_cook"] is None

"""同一人群的重新分组不应篡改测量、恶意身份或节点容量。"""

from pathlib import Path

import numpy as np
import pytest

from brptd.simulation import build_base_scenario, derive_trial_seeds
from brptd.topology.design import Spec, expand, layout, plan, trial


def test_capacity_and_counts() -> None:
    bad = np.arange(50) < 13
    for policy in ("concentrated", "spread", "random"):
        ids = layout(bad, 5, policy, 11)
        np.testing.assert_array_equal(np.bincount(ids), [10] * 5)
        np.testing.assert_array_equal(ids, layout(bad, 5, policy, 11))
        b = np.bincount(ids[bad], minlength=5)
        if policy == "concentrated":
            np.testing.assert_array_equal(sorted(b), [0, 0, 0, 3, 10])
        elif policy == "spread":
            np.testing.assert_array_equal(sorted(b), [2, 2, 3, 3, 3])
    with pytest.raises(ValueError):
        layout(bad, 4, "spread", 1)
    with pytest.raises(ValueError):
        layout(bad, 5, "invalid", 1)


def test_nested_sampling_and_audited_summaries(tmp_path: Path) -> None:
    from brptd.topology.summary import inspect_trial

    base = build_base_scenario(
        dataset="ibrl",
        worker_ids=["0", "1", "2", "3"],
        truth=np.zeros((7, 1)),
        present=np.array([[True, False, True, True]] * 7),
        standardized_domains=[(-4, 4)],
        sigma_h=[0.1],
        seeds=derive_trial_seeds("ibrl", 1, 1, 202600),
    )
    x = expand(base, 20)
    assert x.worker_count == 20
    np.testing.assert_array_equal(x.honest_reports, expand(base, 20).honest_reports)
    assert len(np.unique(x.honest_reports[0, x.present[0], 0])) > 4
    np.testing.assert_array_equal(x.present.sum(axis=1), 15)
    spec = Spec(20, 2, "bias", 30)
    file = trial(x, spec, tmp_path)
    with np.load(file, allow_pickle=False) as arrays:
        assert arrays["groups"].shape == (3, 20)
        assert arrays["rounds"].shape[:2] == (3, 7)
        assert arrays["nodes"].shape[:3] == (3, 7, 2)
        idx = arrays["node_keys"].tolist().index("b_assigned")
        assert arrays["nodes"][2, 0, :, idx].max() == 6
        assert arrays["nodes"][0, 0, :, idx].max() == 3
        assert np.isfinite(arrays["estimates"]).all()
    assert trial(x, spec, tmp_path) == file
    rows = inspect_trial(file, spec, "ibrl", 0, 1)
    assert len(rows) == 3
    assert rows[2]["assigned_peak"] == 0.6
    assert rows[0]["assigned_peak"] == 0.3
    assert rows[0]["paired_spread"] == 0
    assert rows[0]["invalid"] == 0
    with pytest.raises(ValueError):
        inspect_trial(file, Spec(20, 2, "bias", 10), "ibrl", 0, 1)
    assert len(plan()) == len(set(plan()))
    assert all(s.n % s.fns == 0 for s in plan())
    assert {s.n for s in plan()} == {50, 200, 500, 1000}
    assert {s.pct for s in plan()} >= {0, 10, 20, 25, 30, 40, 45, 50, 55}

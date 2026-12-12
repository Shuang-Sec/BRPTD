"""验证数值评估与规范代码一致，并覆盖零权、错报、分组和经典对照。"""

import numpy as np
import pytest

from brptd.evaluation.replay import Panel, classical, frozen, replay
from brptd.experiments.round_core import compute_residual_scores
from brptd.numeric import ResidualBinConfig
from brptd.robustness import PPCHStages, PPCHState


def test_strict_binning_half_ties_and_absence() -> None:
    cfg = ResidualBinConfig.from_standardized_domains([(-2, 2), (-3, 2)], 31, etas=(1.5, 0.74))
    x = np.random.default_rng(1).uniform(-2, 2, (4, 1000, 2))
    x[0, :4] = [[-0.0000005, 0.0000005], [-1.2345645, 1.2345645], [2.0, 2.0], [-2.0, -3.0]]
    x[:, -1] = np.nan
    present = np.isfinite(x[:, :, 0])
    panel = Panel(x, present, cfg)
    ref = np.array([2.0, -0.0000005])
    for t in range(len(x)):
        oracle = compute_residual_scores(x[t], present[t], ref, cfg)
        for y, z in zip(panel.scores(t, ref), oracle, strict=True):
            np.testing.assert_array_equal(y, z)
    with pytest.raises(ValueError):
        Panel(x + 2, present, cfg)
    with pytest.raises(ValueError):
        panel.scores(0, np.array([0.0, 5.0]))


def test_classical_trimming_is_coordinatewise_and_preserves_gaps() -> None:
    x = np.array([[[0, 9], [2, 8], [2, -9], [-3, 7], [100, 6]], [[np.nan, np.nan]] * 5], dtype=float)
    out = classical(x, np.isfinite(x[:, :, 0]), np.zeros(2))
    np.testing.assert_array_equal(out["median"], [[2, 7], [2, 7]])
    np.testing.assert_allclose(out["trim20"], [[4 / 3, 7]] * 2)
    np.testing.assert_array_equal(out["trim10"], out["mean"])
    assert out["mean"][0, 0] == 20.2


def test_merge_before_normalization_and_no_proof_effect_on_valid_bins() -> None:
    x = np.array([[[1.0], [1.0], [1.0], [5.0]], [[np.nan]] * 4])
    p = Panel(x, np.isfinite(x[:, :, 0]), ResidualBinConfig.from_standardized_domains([(0, 10)]))
    bad = np.array([False, False, False, True])
    stages = PPCHStages(False, False, False)
    args = (p, np.zeros(1), bad, frozen("bmaq"))
    y = replay(*args, stages=stages, groups=np.array([0, 0, 0, 1]))
    z = replay(*args, stages=stages, verify=False)
    np.testing.assert_array_equal(y.estimates, [[2.0], [2.0]])
    np.testing.assert_array_equal(y.estimates, z.estimates)
    assert y.rounds[0]["mu"] == 0.25
    assert y.rounds[1]["mu"] is None and y.rounds[1]["valid"] == 0
    assert y.nodes[1]["h_weight"] == 0
    with pytest.raises(ValueError):
        replay(*args, groups=np.array([0, 2, 0, 2]))


def test_false_bins_rejected_only_when_they_differ() -> None:
    x = np.array([[[0.0], [0.0]], [[1.0], [5.0]], [[1.0], [0.0]]])
    mask = np.ones(x.shape[:2], dtype=bool)
    cfg = ResidualBinConfig.from_standardized_domains([(0, 10)])
    p = Panel(x, mask, cfg)
    cover = Panel(np.zeros_like(x), mask, cfg)
    args = (p, np.zeros(1), np.array([False, True]), frozen("stock"))
    stages = PPCHStages(False, False, False)
    a = replay(*args, stages=stages, cover=cover, start=1)
    b = replay(*args, stages=stages, cover=cover, start=1, verify=False)
    assert a.rounds[0]["b_false"] == 0 and a.rounds[1]["b_false"] == 1
    assert a.rounds[1]["b_verified"] == 0 and b.rounds[1]["b_verified"] == 1
    assert a.estimates[1, 0] == 1 and b.estimates[1, 0] == 3
    assert a.rounds[2]["b_false"] == 1
    assert b.rounds[1]["eb_bound"] is None
    assert replay(*args, cover=cover, start=0).rounds[0]["b_false"] == 0


def test_local_majority_can_disappear_after_two_stages() -> None:
    y = PPCHState(9, frozen("ibrl")).update([0] * 3 + [2] * 2 + [100] * 4, [True] * 9, [True] * 9)
    assert sum(y.survivors) == 5
    assert y.stage1_center == 2 and y.stage1_scale == pytest.approx(2.9652)
    assert sum(y.final_weights[3:]) == 0
    assert sum(y.final_weights[:3]) == pytest.approx(1)

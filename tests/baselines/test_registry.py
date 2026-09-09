"""七项公开基线的统一入口、上下文边界与数值一致性回归。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pytest

import brptd.baselines as baselines
from brptd.baselines import BaselineContext, BaselineError, run_baseline
from brptd.baselines.iptd import run_iptd
from brptd.baselines.tgtd import run_tgtd

PUBLISHED_BASELINES = ("opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd")


@pytest.fixture
def context() -> BaselineContext:
    start = datetime(2020, 1, 1)
    return BaselineContext(
        dataset="synthetic",
        features=("measurement",),
        worker_ids=("worker_a", "worker_b", "worker_c"),
        timestamps=(start + timedelta(hours=3), start + timedelta(hours=4)),
        training_timestamps=(start,),
        training_reports=np.zeros((1, 3, 1)),
        training_present=np.ones((1, 3), dtype=np.bool_),
        training_synthetic_reports=np.zeros((1, 3, 1)),
        raw_center=np.zeros(1),
        raw_scale=np.ones(1),
        standardized_domains=((-100.0, 100.0),),
        seed=7,
        parameters={"tgtd_group_count": 2},
    )


def test_default_registration_exposes_all_seven_external_baselines() -> None:
    assert baselines.BASELINE_NAMES == PUBLISHED_BASELINES
    assert getattr(baselines, "CONTEXT_BASELINE_NAMES", ()) == ("tgtd",)


@pytest.mark.parametrize("name", PUBLISHED_BASELINES)
def test_registered_methods_share_input_contract_without_mutating_reports(context: BaselineContext, name: str) -> None:
    reports = np.array([[[0.0], [1.0], [9.0]], [[1.0], [np.nan], [10.0]]])
    present = np.isfinite(reports[:, :, 0])
    reference = np.array([2.0])
    originals = reports.copy(), present.copy(), reference.copy()

    trace = run_baseline(name, reports, present, reference, context=context if name == "tgtd" else None)

    assert trace.estimates.shape == (2, 1)
    assert trace.valid_updates == (True, True)
    assert np.all(np.isfinite(trace.estimates))
    assert trace.execution_model == ("legacy_batch" if name in ("tdadp", "rctd") else "online")
    if name in ("blind", "tgtd"):
        assert trace.round_weights == (None, None)
    else:
        second_weights = trace.round_weights[1]
        assert second_weights is not None
        assert second_weights[1] == 0.0
        assert np.sum(second_weights) == pytest.approx(1.0)
    for actual, original in zip((reports, present, reference), originals, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("context", (None, object()))
def test_tgtd_requires_a_valid_public_context(context: Any) -> None:
    with pytest.raises(BaselineError, match=r"tgtd.*BaselineContext"):
        run_baseline("tgtd", np.ones((2, 3, 1)), np.ones((2, 3), dtype=np.bool_), [0.0], context=context)


def test_registered_tgtd_preserves_dimension_weight_semantics(context: BaselineContext) -> None:
    reports = np.array([[[0.0], [1.0], [9.0]], [[2.0], [3.0], [10.0]]])
    present = np.ones((2, 3), dtype=np.bool_)
    expected = run_tgtd(reports, present, [0.0], context=context)
    actual = run_baseline("tgtd", reports, present, [0.0], context=context)
    np.testing.assert_array_equal(actual.estimates, expected.estimates)
    assert actual.round_weights == expected.round_weights == (None, None)


def test_registered_iptd_uses_only_evaluation_prefixes(context: BaselineContext) -> None:
    """统一调度不可把上下文训练读数或未来读数加入 IP-TD 的距离。"""

    reports = np.array([[[10.0], [1.0], [3.0]], [[0.0], [1.0], [3.0]]])
    present = np.ones((2, 3), dtype=np.bool_)
    start = context.training_timestamps[0]
    unrelated_context = replace(
        context,
        training_reports=np.array([[[1000.0], [-1000.0], [0.0]]]),
        history_timestamps=(start + timedelta(hours=1),),
        history_reports=np.array([[[900.0], [0.0], [-900.0]]]),
        history_present=np.ones((1, 3), dtype=np.bool_),
    )
    expected = run_iptd(reports, present, [0.0])
    plain = run_baseline("iptd", reports, present, [0.0])
    contextual = run_baseline("iptd", reports, present, [0.0], context=unrelated_context)

    np.testing.assert_array_equal(plain.estimates, expected.estimates)
    np.testing.assert_array_equal(contextual.estimates, expected.estimates)
    np.testing.assert_array_equal(contextual.round_weights, expected.round_weights)
    assert expected.estimates[-1, 0] == pytest.approx(2.0, abs=1e-12)
    changed = reports.copy()
    changed[1] = np.array([[100.0], [-10.0], [-100.0]])
    alternate = run_baseline("iptd", changed, present, [0.0])
    np.testing.assert_array_equal(alternate.estimates[:1], plain.estimates[:1])


def test_registered_tgtd_rejects_context_shape_mismatch(context: BaselineContext) -> None:
    with pytest.raises(BaselineError, match=r"上下文.*形状"):
        run_baseline("tgtd", np.ones((1, 3, 1)), np.ones((1, 3), dtype=np.bool_), [0.0], context=context)


@pytest.mark.parametrize("name", PUBLISHED_BASELINES)
def test_all_missing_rounds_preserve_the_public_reference(context: BaselineContext, name: str) -> None:
    """全缺失输入不可构造伪报告或将不存在的参与者计入权重。"""

    trace = run_baseline(
        name,
        np.full((2, 3, 1), np.nan),
        np.zeros((2, 3), dtype=np.bool_),
        [7.0],
        context=context if name == "tgtd" else None,
    )
    np.testing.assert_array_equal(trace.estimates, [[7.0], [7.0]])
    assert trace.valid_updates == (False, False)
    for weights in trace.round_weights:
        if weights is not None:
            np.testing.assert_array_equal(weights, [0.0, 0.0, 0.0])

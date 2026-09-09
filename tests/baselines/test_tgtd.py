"""两层 iCRH 的手算、维度隔离、时间因果性和稀疏边界回归。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest

from brptd.baselines.context import BaselineContext
from brptd.baselines.contracts import BaselineError, BaselineTrace, BoolArray, FloatArray

if TYPE_CHECKING:
    from brptd.baselines.tgtd import TGTDDiagnostics


def _context(
    reports: FloatArray,
    *,
    dataset: str = "bmaq",
    seed: int = 17,
    parameters: dict[str, object] | None = None,
) -> BaselineContext:
    rounds, workers, dimensions = reports.shape
    start = datetime(2020, 1, 1)
    return BaselineContext(
        dataset=dataset,
        features=tuple(f"f{index}" for index in range(dimensions)),
        worker_ids=tuple(f"w{index:02d}" for index in range(workers)),
        timestamps=tuple(start + timedelta(hours=index + 2) for index in range(rounds)),
        training_timestamps=(start,),
        training_reports=np.zeros((1, workers, dimensions), dtype=np.float64),
        training_present=np.ones((1, workers), dtype=np.bool_),
        training_synthetic_reports=np.zeros((1, workers, dimensions), dtype=np.float64),
        raw_center=np.zeros(dimensions, dtype=np.float64),
        raw_scale=np.ones(dimensions, dtype=np.float64),
        standardized_domains=tuple((-100.0, 100.0) for _ in range(dimensions)),
        seed=seed,
        parameters={} if parameters is None else parameters,
    )


def _detailed(
    reports: FloatArray,
    present: BoolArray,
    reference: FloatArray,
    context: BaselineContext,
) -> tuple[BaselineTrace, TGTDDiagnostics]:
    from brptd.baselines.tgtd import run_tgtd_detailed

    return run_tgtd_detailed(reports, present, reference, context=context)


def test_two_layer_estimates_and_next_round_weights_match_hand_calculation() -> None:
    from brptd.baselines.tgtd import assign_tgtd_groups

    reports = np.zeros((3, 9, 2), dtype=np.float64)
    context = _context(reports)
    groups = np.asarray(assign_tgtd_groups(context.worker_ids, 3, seed=context.seed))
    first = np.array(
        [[[-4, 4], [-1, 5], [5, 9]], [[1, 4], [2, 7], [6, 13]], [[6, 13], [9, 14], [15, 18]]],
        dtype=np.float64,
    )
    second = first + np.array([[1.0, -2.0], [2.0, 1.0], [-1.0, 3.0]])
    for group in range(3):
        reports[0, groups == group] = first[group]
        reports[1, groups == group] = second[group]
        reports[2, groups == group] = first[group] + 1.0
    trace, details = _detailed(reports, np.ones((3, 9), dtype=np.bool_), np.zeros(2), context)

    local0 = np.array([[0.0, 6.0], [3.0, 8.0], [10.0, 15.0]])
    global0 = np.array([13.0 / 3.0, 29.0 / 3.0])
    np.testing.assert_allclose(trace.estimates[0], global0)
    np.testing.assert_allclose(details.group_estimates[0], local0)
    source_distances0 = np.square(first - local0[:, None, :])
    source_weights0 = np.log(np.sum(source_distances0, axis=1)[:, None, :] / source_distances0)
    group_distances0 = np.array([[169.0, 121.0], [16.0, 25.0], [289.0, 256.0]]) / 9.0
    group_weights0 = np.log(np.array([474.0, 402.0])[None, :] / (9.0 * group_distances0))
    local1 = np.sum(second * source_weights0, axis=1) / np.sum(source_weights0, axis=1)
    global1 = np.sum(local1 * group_weights0, axis=0) / np.sum(group_weights0, axis=0)
    np.testing.assert_allclose(trace.estimates[1], global1)
    np.testing.assert_allclose(details.group_estimates[1], local1)
    for group in range(3):
        np.testing.assert_allclose(details.source_weights[0, groups == group], source_weights0[group])
        np.testing.assert_allclose(
            details.source_distances[1, groups == group],
            0.8 * source_distances0[group] + np.square(second[group] - local1[group]),
        )
    np.testing.assert_allclose(details.group_weights[0], group_weights0)
    np.testing.assert_allclose(details.group_distances[1], 0.8 * group_distances0 + np.square(local1 - global1))
    reconstructed = np.sum(details.dimension_weights * reports, axis=1)
    np.testing.assert_allclose(reconstructed, trace.estimates)
    assert not np.allclose(details.dimension_weights[1, :, 0], details.dimension_weights[1, :, 1])
    assert trace.round_weights == (None, None, None)
    assert trace.valid_updates == (True, True, True)
    assert trace.execution_model == "online"


def test_tgtd_public_entrypoint_returns_trace_with_matching_diagnostics() -> None:
    from brptd.baselines.tgtd import run_tgtd

    reports = np.arange(24, dtype=np.float64).reshape(2, 6, 2)
    context = _context(reports)
    present = np.ones((2, 6), dtype=np.bool_)
    trace = run_tgtd(reports, present, np.zeros(2), context=context)
    detailed, _ = _detailed(reports, present, np.zeros(2), context)
    assert isinstance(trace, BaselineTrace)
    np.testing.assert_array_equal(trace.estimates, detailed.estimates)


@pytest.mark.parametrize(("dataset", "workers", "expected_groups"), [("ibrl", 13, 5), ("bmaq", 13, 3)])
def test_default_groups_are_balanced_and_reproducible(dataset: str, workers: int, expected_groups: int) -> None:
    from brptd.baselines.tgtd import assign_tgtd_groups

    reports = np.ones((1, workers, 1), dtype=np.float64)
    context = _context(reports, dataset=dataset)
    _, details = _detailed(reports, np.ones((1, workers), dtype=np.bool_), np.zeros(1), context)
    assert len(set(details.group_ids)) == expected_groups
    counts = np.bincount(details.group_ids, minlength=expected_groups)
    assert int(np.max(counts) - np.min(counts)) <= 1
    assert details.group_ids == assign_tgtd_groups(context.worker_ids, expected_groups, seed=context.seed)
    shuffled = context.worker_ids[::-1]
    reordered_groups = assign_tgtd_groups(shuffled, expected_groups, seed=context.seed)
    assert dict(zip(shuffled, reordered_groups, strict=True)) == dict(
        zip(context.worker_ids, details.group_ids, strict=True)
    )


def test_no_lookahead_or_training_truth_prior_is_used() -> None:
    reports = np.arange(54, dtype=np.float64).reshape(3, 9, 2) / 4.0
    context = _context(reports)
    present = np.ones((3, 9), dtype=np.bool_)
    first, details = _detailed(reports, present, np.zeros(2), context)
    changed = reports.copy()
    changed[2] *= -4.0
    second, changed_details = _detailed(
        changed,
        present,
        np.array([33.0, -44.0]),
        replace(context, training_reports=context.training_reports + 80.0, assets={"truth": object()}),
    )
    np.testing.assert_array_equal(first.estimates[:2], second.estimates[:2])
    np.testing.assert_array_equal(details.dimension_weights[:2], changed_details.dimension_weights[:2])
    assert details.group_ids == changed_details.group_ids


def test_missing_round_holds_reference_and_empty_groups_are_ignored() -> None:
    reports = np.array([[[np.nan], [np.nan]], [[2.0], [np.nan]], [[np.nan], [np.nan]], [[2.0], [4.0]]])
    present = np.isfinite(reports[:, :, 0])
    context = _context(reports, dataset="ibrl")
    trace, details = _detailed(reports, present, np.array([8.0]), context)
    np.testing.assert_array_equal(trace.estimates[:, 0], [8.0, 2.0, 2.0, 3.0])
    assert trace.valid_updates == (False, True, False, True)
    assert details.group_estimates.shape == (4, 5, 1)
    assert np.count_nonzero(np.isfinite(details.group_estimates[1])) == 1
    assert np.all(details.dimension_weights[~present] == 0.0)
    np.testing.assert_array_equal(details.source_distances[1], details.source_distances[2])
    np.testing.assert_array_equal(details.group_distances[1], details.group_distances[2])


@pytest.mark.parametrize("workers", [1, 9])
def test_single_worker_and_constant_stream_use_uniform_zero_distance_weights(workers: int) -> None:
    reports = np.full((3, workers, 2), 6.0, dtype=np.float64)
    trace, details = _detailed(reports, np.ones((3, workers), dtype=np.bool_), np.zeros(2), _context(reports))
    np.testing.assert_array_equal(trace.estimates, np.full((3, 2), 6.0))
    np.testing.assert_array_equal(details.source_distances, np.zeros_like(details.source_distances))
    np.testing.assert_array_equal(details.group_distances, np.zeros_like(details.group_distances))
    assert np.all(np.isfinite(details.source_weights))
    assert np.all(np.isfinite(details.group_weights))
    np.testing.assert_allclose(details.dimension_weights, np.full((3, workers, 2), 1.0 / workers))


def test_individual_zero_distance_is_finite_and_preserves_dimension_symmetry() -> None:
    reports = np.array([[[-1.0], [0.0], [1.0]], [[-1.0], [0.0], [1.0]]])
    context = _context(reports, parameters={"tgtd_group_count": 1})
    trace, details = _detailed(reports, np.ones((2, 3), dtype=np.bool_), np.zeros(1), context)
    np.testing.assert_allclose(trace.estimates, np.zeros((2, 1)), atol=1e-15)
    assert details.dimension_weights[1, 1, 0] > details.dimension_weights[1, 0, 0]
    assert np.all(np.isfinite(details.source_weights))


@pytest.mark.parametrize(
    "parameters",
    [{"tgtd_group_count": 0}, {"tgtd_group_count": True}, {"tgtd_decay": np.nan}, {"tgtd_decay": 1.1}],
)
def test_tgtd_rejects_invalid_parameters(parameters: dict[str, object]) -> None:
    reports = np.ones((1, 2, 1), dtype=np.float64)
    with pytest.raises(BaselineError):
        _detailed(reports, np.ones((1, 2), dtype=np.bool_), np.zeros(1), _context(reports, parameters=parameters))

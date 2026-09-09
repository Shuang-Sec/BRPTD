"""IP-TD 原文标量复算、因果适配及缺失报告边界测试。"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from brptd.baselines.contracts import BaselineError, BaselineTrace, BoolArray, FloatArray


def _run(
    reports: FloatArray,
    present: BoolArray | None = None,
    reference: FloatArray | None = None,
) -> tuple[BaselineTrace, dict[str, Any]]:
    from brptd.baselines.iptd import run_iptd_detailed

    return run_iptd_detailed(
        reports,
        np.ones(reports.shape[:2], dtype=np.bool_) if present is None else present,
        np.zeros(reports.shape[2]) if reference is None else reference,
    )


def _scalar_reference(
    reports: FloatArray, present: BoolArray, reference: FloatArray, *, iterations: int = 15
) -> tuple[FloatArray, FloatArray]:
    """直接按原文逐项求和，不使用生产距离或矩阵更新函数。"""

    round_count, worker_count, dimensions = reports.shape
    estimates = np.empty((round_count, dimensions))
    all_weights = np.zeros((round_count, worker_count))
    previous = reference.tolist()
    for current_round in range(round_count):
        active = [worker for worker in range(worker_count) if present[current_round, worker]]
        distances = [[0.0 for _ in active] for _ in active]
        for i, worker_i in enumerate(active):
            for j, worker_j in enumerate(active):
                squares = [
                    (float(reports[t, worker_i, d]) - float(reports[t, worker_j, d])) ** 2
                    for t in range(current_round + 1)
                    if present[t, worker_i] and present[t, worker_j]
                    for d in range(dimensions)
                ]
                distances[i][j] = sum(squares) / len(squares)
        if active:
            omega = [1.0 for _ in active]
            for _ in range(iterations):
                proxies = [sum(distances[i][j] * omega[j] for j in range(len(active))) for i in range(len(active))]
                peak = max(proxies)
                omega = [peak - value for value in proxies]
                if sum(omega) == 0.0:
                    omega = [1.0 for _ in active]
            weights = [value / sum(omega) for value in omega]
            previous = [
                sum(weights[i] * float(reports[current_round, worker, d]) for i, worker in enumerate(active))
                for d in range(dimensions)
            ]
            for i, worker in enumerate(active):
                all_weights[current_round, worker] = weights[i]
        estimates[current_round] = previous
    return estimates, all_weights


def _weight_matrix(trace: BaselineTrace) -> FloatArray:
    assert all(weights is not None for weights in trace.round_weights)
    return np.asarray(trace.round_weights, dtype=np.float64)


def test_original_algorithm_matches_independent_scalar_reference() -> None:
    rng = np.random.default_rng(130)
    reports = rng.normal(size=(7, 6, 3))
    present = rng.random(size=(7, 6)) > 0.3
    present[0] = False
    reports[~present] = np.nan
    initial = np.array([3.0, -2.0, 5.0])
    expected, expected_weights = _scalar_reference(reports, present, initial)
    actual, details = _run(reports, present, initial)
    np.testing.assert_allclose(actual.estimates, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(_weight_matrix(actual), expected_weights, atol=1e-12, rtol=1e-12)
    assert actual.execution_model == "online"
    assert details["adaptation"] == "causal_prefix_current_active"
    assert details["iterations"] == 15
    assert len(details["rounds"]) == 7
    json.dumps(details, allow_nan=False)


def test_hand_calculation_rejects_single_distant_source() -> None:
    trace, details = _run(np.array([[[0.0], [0.0], [10.0]]]))
    np.testing.assert_array_equal(trace.estimates, [[0.0]])
    np.testing.assert_array_equal(_weight_matrix(trace), [[0.5, 0.5, 0.0]])
    assert details["rounds"][0]["min_shared_coordinates"] == 1
    assert details["rounds"][0]["iterations"] == 15
    assert details["rounds"][0]["uniform_fallback_count"] == 0


def test_exact_fifteen_updates_match_fraction_reference_and_not_inverse_variance() -> None:
    reports = np.array([[[7.0, 0.0, 0.0], [0.0, np.sqrt(50.0), 0.0], [0.0, 0.0, np.sqrt(51.0)]]])
    trace, _ = _run(reports)
    expected = np.array(
        [14667472604964500528002 / 23885950164577599188417, 9218477559613098660415 / 23885950164577599188417, 0.0]
    )
    np.testing.assert_allclose(_weight_matrix(trace)[0], expected, atol=1e-12)
    assert abs(expected[0] - 0.6172490357693612) > 0.003


@pytest.mark.parametrize("worker_count", [2, 5])
def test_identical_sources_use_explicit_uniform_fallback(worker_count: int) -> None:
    reports = np.full((3, worker_count, 2), 8.0)
    trace, details = _run(reports)
    np.testing.assert_allclose(trace.estimates, 8.0)
    np.testing.assert_allclose(_weight_matrix(trace), 1.0 / worker_count)
    assert trace.valid_updates == (True, True, True)
    for item in details["rounds"]:
        assert item["uniform_fallback_count"] == 15
        assert item["uniform_fallback_reason"] == "zero_distances"
        assert item["final_weight_change"] == 0.0


def test_two_distinct_sources_are_symmetric_and_use_uniform_fallback() -> None:
    trace, details = _run(np.array([[[2.0], [8.0]], [[1.0], [11.0]]]))
    np.testing.assert_array_equal(trace.estimates[:, 0], [5.0, 6.0])
    np.testing.assert_array_equal(_weight_matrix(trace), [[0.5, 0.5], [0.5, 0.5]])
    assert all(item["uniform_fallback_count"] == 15 for item in details["rounds"])
    assert all(item["uniform_fallback_reason"] == "equal_proxies" for item in details["rounds"])


def test_all_missing_rounds_hold_previous_estimate_and_single_source_is_direct() -> None:
    reports = np.array([[[np.nan], [np.nan]], [[4.0], [np.nan]], [[np.nan], [np.nan]], [[np.nan], [7.0]]])
    trace, details = _run(reports, np.isfinite(reports[:, :, 0]), np.array([12.0]))
    np.testing.assert_array_equal(trace.estimates[:, 0], [12.0, 4.0, 4.0, 7.0])
    np.testing.assert_array_equal(_weight_matrix(trace), [[0, 0], [1, 0], [0, 0], [0, 1]])
    assert trace.valid_updates == (False, True, False, True)
    assert [item["active_count"] for item in details["rounds"]] == [0, 1, 0, 1]
    assert [item["prefix_round_count"] for item in details["rounds"]] == [1, 2, 3, 4]
    assert all(item["min_shared_coordinates"] is None for item in details["rounds"])
    assert all(item["iterations"] == 0 for item in details["rounds"])


def test_only_historical_joint_observations_enter_distances() -> None:
    reports = np.array([[[100.0], [np.nan], [100.0]], [[0.0], [1.0], [3.0]]])
    present = np.isfinite(reports[:, :, 0])
    trace, details = _run(reports, present)
    expected, expected_weights = _scalar_reference(reports, present, np.zeros(1))
    np.testing.assert_allclose(trace.estimates, expected, atol=1e-12)
    np.testing.assert_allclose(_weight_matrix(trace), expected_weights, atol=1e-12)
    assert trace.estimates[-1, 0] == pytest.approx(0.5000000000000218, abs=1e-12)
    filled, _ = _run(np.nan_to_num(reports))
    assert filled.estimates[-1, 0] == pytest.approx(1.5, abs=1e-12)
    assert details["rounds"][-1]["min_shared_coordinates"] == 1
    changed_missing = reports.copy()
    changed_missing[~present] = 1e200
    alternate, _ = _run(changed_missing, present)
    np.testing.assert_array_equal(alternate.estimates, trace.estimates)
    np.testing.assert_array_equal(_weight_matrix(alternate), _weight_matrix(trace))


def test_history_changes_result_relative_to_current_round_only() -> None:
    reports = np.array([[[10.0], [1.0], [3.0]], [[0.0], [1.0], [3.0]]])
    trace, _ = _run(reports)
    current_only, _ = _run(reports[-1:])
    assert trace.estimates[-1, 0] == pytest.approx(2.0, abs=1e-12)
    assert current_only.estimates[-1, 0] == pytest.approx(0.5, abs=1e-12)


def test_no_future_reports_masks_or_initial_truth_can_change_active_prefix() -> None:
    rng = np.random.default_rng(23)
    reports = rng.normal(size=(6, 5, 2))
    present = rng.random(size=(6, 5)) > 0.2
    present[:, 0] = True
    trace, _ = _run(reports, present)
    changed = reports.copy()
    changed[3:] += 1e4
    changed_present = present.copy()
    changed_present[3:] = False
    altered, _ = _run(changed, changed_present, np.array([9999.0, -9999.0]))
    np.testing.assert_array_equal(altered.estimates[:3], trace.estimates[:3])
    np.testing.assert_array_equal(_weight_matrix(altered)[:3], _weight_matrix(trace)[:3])
    for cutoff in range(1, 7):
        prefix, _ = _run(reports[:cutoff], present[:cutoff])
        np.testing.assert_array_equal(prefix.estimates, trace.estimates[:cutoff])


def test_source_permutation_is_equivariant() -> None:
    rng = np.random.default_rng(93)
    reports = rng.normal(size=(5, 8, 3))
    present = rng.random(size=(5, 8)) > 0.25
    permutation = np.array([7, 4, 2, 1, 5, 0, 6, 3])
    original, _ = _run(reports, present)
    reordered, _ = _run(reports[:, permutation], present[:, permutation])
    np.testing.assert_allclose(reordered.estimates, original.estimates, atol=1e-12)
    np.testing.assert_allclose(_weight_matrix(reordered), _weight_matrix(original)[:, permutation], atol=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1e-100, -3.0, 1e100, 1e200])
def test_common_coordinate_scaling_preserves_weights(scale: float) -> None:
    rng = np.random.default_rng(37)
    reports = rng.normal(size=(3, 5, 2))
    original, _ = _run(reports)
    transformed, _ = _run(reports * scale)
    np.testing.assert_allclose(_weight_matrix(transformed), _weight_matrix(original), atol=1e-12)
    np.testing.assert_allclose(transformed.estimates / scale, original.estimates, atol=1e-12)


def test_coordinatewise_translation_preserves_weights() -> None:
    reports = np.array([[[1.0, 4.0], [3.0, 7.0], [8.0, 9.0]], [[2.0, 5.0], [4.0, 6.0], [10.0, 12.0]]])
    shift = np.array([10.0, -30.0])
    original, _ = _run(reports)
    translated, _ = _run(reports + shift)
    np.testing.assert_allclose(_weight_matrix(translated), _weight_matrix(original), atol=1e-12)
    np.testing.assert_allclose(translated.estimates, original.estimates + shift, atol=1e-12)


def test_wrapper_matches_detailed_and_inputs_are_unchanged() -> None:
    from brptd.baselines.iptd import IPTDParameters, run_iptd

    reports = np.array([[[1.0], [np.nan], [8.0]], [[2.0], [4.0], [12.0]]])
    present = np.isfinite(reports[:, :, 0])
    reference = np.array([9.0])
    snapshots = reports.copy(), present.copy(), reference.copy()
    trace = run_iptd(reports, present, reference, parameters=IPTDParameters())
    detailed, _ = _run(reports, present, reference)
    np.testing.assert_array_equal(trace.estimates, detailed.estimates)
    for actual, expected in zip((reports, present, reference), snapshots, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("iterations", [0, -1, True, 1.5, np.nan, "15"])
def test_invalid_iterations_are_rejected(iterations: Any) -> None:
    from brptd.baselines.iptd import IPTDParameters

    with pytest.raises(BaselineError, match="iterations"):
        IPTDParameters(iterations=iterations)


def test_invalid_parameter_object_is_rejected() -> None:
    from brptd.baselines.iptd import run_iptd

    invalid: Any = {"iterations": 15}
    with pytest.raises(BaselineError, match="IPTDParameters"):
        run_iptd(np.ones((1, 2, 1)), [[True, True]], [0.0], parameters=invalid)


@pytest.mark.parametrize("invalid_case", ["reports", "present", "reference", "nonfinite"])
def test_shared_input_validation_rejects_invalid_data(invalid_case: str) -> None:
    reports = np.ones((2, 3, 1))
    present: BoolArray = np.ones((2, 3), dtype=np.bool_)
    reference = np.zeros(1)
    if invalid_case == "reports":
        reports = reports[0]
    elif invalid_case == "present":
        present = present[:1]
    elif invalid_case == "reference":
        reference = np.zeros(2)
    else:
        reports[0, 0, 0] = np.inf
    with pytest.raises(BaselineError):
        _run(reports, present, reference)

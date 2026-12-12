"""按真实出席归一历史质量，明确缺席与证明失败的不同统计语义。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from random import Random
from typing import Any

import pytest

from brptd.robustness import PPCHConfig, PPCHState


def _state(worker_count: int = 3, **kwargs: Any) -> PPCHState:
    return PPCHState(worker_count, PPCHConfig(normalize_history_by_presence=True, **kwargs))


@pytest.mark.parametrize("invalid", [0, 1, 0.0, 1.0, "true", "false", None, [], {}])
def test_presence_switch_rejects_implicit_boolean_values(invalid: Any) -> None:
    with pytest.raises(TypeError, match="normalize_history_by_presence"):
        PPCHConfig(normalize_history_by_presence=invalid)


def test_presence_switch_is_bound_only_when_enabled() -> None:
    default = PPCHConfig()
    explicit = PPCHConfig(normalize_history_by_presence=False)
    enabled = PPCHConfig(normalize_history_by_presence=True)
    assert default.normalize_history_by_presence is False
    assert default.as_manifest_fragment() == explicit.as_manifest_fragment()
    assert "normalize_history_by_presence" not in default.as_manifest_fragment()
    assert enabled.as_manifest_fragment()["normalize_history_by_presence"] is True


def test_legacy_path_matches_snapshot_from_before_presence_change() -> None:
    """旧实现先冻结的逐元素摘要覆盖缺席、无效轮和已有非默认筛选字段。"""

    rng = Random(20260908)
    configs = [
        PPCHConfig(),
        PPCHConfig(window_length=3, decay=0.5, history_hampel_mix=0.8),
        PPCHConfig(
            window_length=2,
            lower_tail_strength=1.0,
            lower_tail_min_support=0.5,
            lower_tail_support_radius=0.1,
        ),
    ]
    records = []
    for config in configs:
        state = PPCHState(5, config, legacy_zero_history=True)
        for step in range(35):
            scores = [rng.random() * (1000 if step % 7 == 0 else 3) for _ in range(5)]
            present = [rng.random() < 0.75 for _ in range(5)]
            verified = [rng.random() < 0.9 for _ in range(5)]
            if step % 13 == 0:
                present = [False] * 5
            decision = state.update(scores, present, verified)
            records.append([asdict(decision), state.history, state.previous_weights, state.round_count])
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == "2a9ac376ac32a6c3f55046436d2776177b5f19c3a56c09efa6d7e6c6a5649f55"


def test_equal_observed_quality_remains_equal_with_different_availability() -> None:
    state = _state(decay=0.5)
    scores = [1.0] * 3
    verified = [True] * 3
    state.update(scores, [True, False, False], verified)
    state.update(scores, [True, True, False], verified)

    decision = state.preview(scores, [True] * 3, verified)

    assert decision.sliding_weights == (0.5, 0.5, state.config.cold_start)
    assert decision.final_weights[0] == decision.final_weights[1]
    assert state.history == ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0))


def test_verification_failure_still_counts_as_zero_quality_presence() -> None:
    state = _state(decay=0.5)
    state.update([1.0] * 3, [True] * 3, [True] * 3)
    state.update([1.0] * 3, [True] * 3, [True, False, True])

    decision = state.preview([1.0] * 3, [True] * 3, [True] * 3)

    assert decision.sliding_weights == pytest.approx((0.5, 1.0 / 6.0, 0.5))
    assert state.history[-1] == (0.5, 0.0, 0.5)


@pytest.mark.parametrize("mix, expected", [(0.0, 1.0 / 11.0), (0.5, 1.0 / 22.0), (1.0, 0.0)])
def test_statistical_rejection_keeps_existing_hampel_mix_semantics(mix: float, expected: float) -> None:
    state = _state(4, history_hampel_mix=mix)
    mask = [True] * 4
    rejected = state.update([0.0, 0.0, 0.0, 10.0], mask, mask)
    assert rejected.survivors[-1] is False
    assert state.history[-1][-1] == expected
    assert state.preview([0.0] * 4, mask, mask).sliding_weights[-1] == expected


@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_absent_or_unverified_current_workers_never_receive_weight(mix: float) -> None:
    state = _state(history_hampel_mix=mix)
    state.update([0.0] * 3, [True] * 3, [True] * 3)
    decision = state.update([0.0] * 3, [True, False, True], [True, True, False])
    assert decision.final_weights == (1.0, 0.0, 0.0)
    assert state.history[-1] == (1.0, 0.0, 0.0)


def test_all_absent_rounds_advance_time_without_diluting_quality() -> None:
    state = _state(window_length=3, decay=0.5)
    state.update([1.0] * 3, [True] * 3, [True] * 3)
    previous = state.previous_weights
    decision = state.update([0.0] * 3, [False] * 3, [True] * 3)
    assert not decision.valid_update
    assert state.history[-1] == (0.0,) * 3
    assert state.previous_weights == previous
    assert state.round_count == 2
    assert state.preview([0.0] * 3, [True] * 3, [True] * 3).sliding_weights == (0.5,) * 3


def test_global_invalid_round_counts_present_workers_in_denominator() -> None:
    state = _state(decay=0.5)
    state.update([1.0] * 3, [True] * 3, [True] * 3)
    previous = state.previous_weights
    decision = state.update([0.0] * 3, [True, False, True], [False] * 3)
    assert not decision.valid_update
    assert state.previous_weights == previous
    assert state.history[-1] == (0.0,) * 3
    assert state.preview([0.0] * 3, [True] * 3, [True] * 3).sliding_weights == pytest.approx(
        (1.0 / 6.0, 0.5, 1.0 / 6.0)
    )


def test_all_present_statistical_rejection_commits_zero_quality() -> None:
    state = _state(2, lower_tail_strength=1.0, cook_k=0.01)
    mask = [True] * 2
    rejected = state.update([0.0, 10.0], mask, mask)
    assert not rejected.valid_update
    assert rejected.survivors == (False, False)
    assert state.history == ((0.0, 0.0),)
    assert state.preview([0.0] * 2, mask, mask).sliding_weights == (0.0, 0.0)


def test_absent_only_history_uses_cold_start_and_can_reenter() -> None:
    state = _state(1, cold_start=0.4)
    assert state.preview([0.0], [True], [True]).sliding_weights == (0.4,)
    for _ in range(7):
        state.update([0.0], [False], [False])
    decision = state.update([1.0], [True], [True])
    assert decision.sliding_weights == (0.4,)
    assert decision.final_weights == (1.0,)
    assert state.preview([0.0], [True], [True]).sliding_weights == (0.5,)


def test_window_eviction_keeps_presence_and_quality_slots_aligned() -> None:
    state = _state(2, window_length=2, decay=0.5, cold_start=0.4)
    mask = [True] * 2
    state.update([0.0, 0.0], mask, mask)
    state.update([1.0, 0.0], [True, False], mask)
    state.update([3.0, 0.0], [True, False], mask)
    assert len(state.history) == 2
    decision = state.preview([0.0] * 2, mask, mask)
    assert decision.sliding_weights == pytest.approx((1.0 / 3.0, 0.4))


def test_missing_round_retains_elapsed_time_decay_between_observations() -> None:
    state = _state(2, window_length=4, decay=0.5)
    state.update([1.0, 1.0], [True, True], [True, True])
    state.update([0.0, 1.0], [False, True], [True, True])
    state.update([3.0, 1.0], [True, True], [True, True])
    decision = state.preview([0.0] * 2, [True] * 2, [True] * 2)
    assert decision.sliding_weights == pytest.approx((0.3, 0.5))


def test_preview_and_fang_clone_do_not_mutate_presence_history() -> None:
    state = _state(2, window_length=2, decay=0.5)
    mask = [True] * 2
    state.update([1.0, 1.0], [True, False], mask)
    before = (state.round_count, state.history, state.previous_weights)
    preview = state.preview([1.0, 1.0], mask, mask)
    assert state.preview([0.0, 0.0], [False, True], mask).valid_update
    assert state.preview([1.0, 1.0], mask, mask) == preview
    assert (state.round_count, state.history, state.previous_weights) == before

    clone = state.clone()
    clone.commit([1.0, 1.0], mask, mask, preview)
    clone.update([0.0, 0.0], mask, mask)
    assert state.preview([1.0, 1.0], mask, mask) == preview
    state.commit([1.0, 1.0], mask, mask, preview)
    assert state.preview([1.0, 1.0], mask, mask).sliding_weights == (0.5, 0.5)
    assert clone.preview([1.0, 1.0], mask, mask).sliding_weights == pytest.approx((5.0 / 6.0,) * 2)


@pytest.mark.parametrize("decay", [1e-200, 5e-324])
def test_extreme_decay_preserves_observed_quality_after_absence(decay: float) -> None:
    state = _state(2, window_length=4, decay=decay)
    mask = [True] * 2
    state.update([1.0, 1.0], mask, mask)
    for _ in range(2):
        state.update([1.0, 1.0], [False, True], mask)
        assert state.preview([0.0] * 2, mask, mask).sliding_weights == (0.5, 0.5)
    decision = state.preview([0.0] * 2, mask, mask)
    assert decision.sliding_weights == (0.5, 0.5)

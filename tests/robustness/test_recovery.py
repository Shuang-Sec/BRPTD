"""失联、拒绝及恢复时，按验证贡献和上一轮估计分别推进状态。"""

import pytest

from brptd.robustness import PPCHConfig, PPCHState


@pytest.mark.parametrize("gap", [1, 5, 7])
def test_return_after_empty_history_is_not_permanently_locked(gap: int) -> None:
    state = PPCHState(2, PPCHConfig(window_length=5))
    before = state.previous_weights
    for _ in range(gap):
        assert not state.update([0.0, 0.0], [False, True], [False, False]).valid_update
    first = state.update([1.0, 0.0], [True, True], [True, False])
    assert not first.valid_update
    assert state.previous_weights == before
    assert state.history[-1] == (0.5, 0.0)
    recovered = state.update([1.0, 0.0], [True, True], [True, True])
    assert recovered.valid_update
    assert recovered.final_weights == (1.0, 0.0)

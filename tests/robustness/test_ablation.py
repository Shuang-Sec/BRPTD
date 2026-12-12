"""单独干预历史、筛选和历史杠杆，所有分支保留验证入场门槛。"""

import pytest

from brptd.robustness import PPCHStages, PPCHState


def test_mean_with_all_stages_disabled_still_excludes_invalid() -> None:
    state = PPCHState(4, stages=PPCHStages(cook=False, hampel=False, history=False, leverage=False))
    state.update([0, 0, 0, 0], [True] * 4, [True, False, False, True])
    out = state.update([0, 900, 0, 0], [True, True, True, False], [True, True, False, True])
    assert out.raw_weights == pytest.approx([1, 1, 0, 0])
    assert out.final_weights == pytest.approx([0.5, 0.5, 0, 0])


@pytest.mark.parametrize("cook,hampel", [(False, False), (False, True), (True, False), (True, True)])
def test_removing_sw_does_not_silently_disable_leverage(cook: bool, hampel: bool) -> None:
    decisions = []
    for leverage in (True, False):
        s = PPCHState(10, stages=PPCHStages(cook=cook, hampel=hampel, history=False, leverage=leverage))
        first = s.update([0] * 9 + [100], [True] * 10, [True] * 10)
        out = s.update([0] * 9 + [10], [True] * 10, [True] * 10)
        assert first.survivors[-1] == (not cook)
        assert out.sliding_weights == (1.0,) * 10
        if not cook:
            assert out.hampel_weights[-1] == (0.0 if hampel else 1.0)
        decisions.append(out)
    if cook or hampel:
        assert decisions[0].leverage[-1] < decisions[1].leverage[-1]
    assert decisions[1].leverage == pytest.approx([0.06] * 10)


def test_invalid_stage_flags() -> None:
    with pytest.raises(TypeError):
        PPCHStages(cook=1)  # type: ignore[arg-type]

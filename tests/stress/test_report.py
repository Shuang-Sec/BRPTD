"""时间块内统计、配对区间和异常检查。"""

import pytest

from brptd.stress.report import check_record, paired_interval


def test_paired_block_bootstrap_keeps_strata() -> None:
    assert paired_interval([float(i) for i in range(4) for _ in range(5)], 20) == (1.5, 1.5)
    with pytest.raises(ValueError):
        paired_interval([0.0] * 10, 20)


def test_confirmation_counted_from_event_and_invalid_rounds_break_runs() -> None:
    record = dict(start="2", m="1", threshold="1.5", valid="4", crse="3", post_crse="2", confirmation="4")
    check_record(record, [5**0.5, 1, 1, 1, 1], [1, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        check_record({**record, "confirmation": "3"}, [5**0.5, 1, 1, 1, 1], [1, 0, 1, 1, 1])

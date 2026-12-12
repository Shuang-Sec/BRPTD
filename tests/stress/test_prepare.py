"""训练阈值使用独立的洁净训练段。"""

import numpy as np
import pytest

from brptd.stress.prepare import calibrate, load


def test_calibration_requires_observations_and_valid_rounds() -> None:
    rng = np.random.default_rng(4)
    reports = rng.normal(size=(120, 12, 1))
    present = np.ones((120, 12), dtype=bool)
    present[2] = False
    reports[2] = np.nan
    threshold, n = calibrate("bmaq", reports, reports, present, ((-10.0, 10.0),))
    assert 0 < threshold < 2 and n == 115
    with pytest.raises(ValueError):
        calibrate("bmaq", reports[:2], reports[:2], present[:2], ((-10.0, 10.0),))
    with pytest.raises(ValueError):
        load("stock", None)  # type: ignore[arg-type]

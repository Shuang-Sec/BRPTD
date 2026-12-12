"""小规模公开算法公式和冻结数据的回归测试。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from brptd.data import IBRL_SPEC, SparsePanel
from brptd.literature.continuous import RATIOS, evaluate, inputs, summarize
from brptd.literature.numeric import crh, huang


def test_crh_and_bounded_replay() -> None:
    x = np.array(
        [[[0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [1.5, 1.0]], [[0.0, 2.0], [1.0, 2.0], [np.nan, np.nan], [0.5, 2.0]]]
    )
    present = np.isfinite(x[:, :, 0])
    bad = np.array([False, False, False, True])
    y, w, steps = crh(x[0, :3])
    assert y == pytest.approx([0.5, 1.0])
    assert w[1] > w[0]
    assert steps > 0
    result = huang(x, present, bad, seed=12)
    assert np.allclose(result.values[:, :3], x[:, :3], equal_nan=True)
    assert np.all(result.values[:, 3, 0] >= 0)
    assert np.all(result.values[:, 3, 0] <= 1)
    assert np.allclose(result.values[:, 3, 1], [1.0, 2.0])
    assert np.array_equal(result.values, huang(x, present, bad, seed=12).values, equal_nan=True)
    assert np.isfinite(result.shift).all()
    assert result.iterations.shape == (2,)
    assert not np.shares_memory(x, result.values)


def test_paired_trace_metadata_and_frozen_inputs(tmp_path: Path) -> None:
    x = np.random.default_rng(7).uniform(size=(3500, 50, 4)) * np.array([10.0, 10.0, 500.0, 1.0]) + np.array(
        [20, 30, 10, 2]
    )
    panel = SparsePanel(
        "ibrl",
        tuple(datetime(2004, 3, 1) + timedelta(minutes=5 * t) for t in range(len(x))),
        tuple(map(str, range(50))),
        IBRL_SPEC.features,
        x,
        np.ones(x.shape[:2], dtype=bool),
    )
    item = next(inputs(panel, IBRL_SPEC, 0.7))
    rows = evaluate((item, 0.5, tmp_path))
    assert len(rows) == 13
    assert all(r["crse"] > 0 for r in rows)
    assert len({r["method"] for r in rows}) == 13
    assert rows[0]["method"] == "brptd"
    assert rows[0]["difference"] == 0
    assert len(list(tmp_path.glob("*.npz"))) == 1
    synthetic = [dict(row, trial=t, ratio=ratio) for row in rows for t in range(202600, 202620) for ratio in RATIOS]
    estimates = summarize(synthetic)
    assert len(estimates) == 65
    assert all(row["difference_lo"] == pytest.approx(row["difference_hi"]) for row in estimates)
    with pytest.raises(ValueError, match="不完整"):
        summarize(synthetic[:-1])

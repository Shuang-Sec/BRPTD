"""验证估计器先固定后评估最差类型，重抽时允许外部最优者改变。"""

import csv
from pathlib import Path

import numpy as np
import pytest

from brptd.risk_profile import GRID, METHODS, compare, contrast, manifest_check


def test_external_minimum_is_reselected_within_draws() -> None:
    v = contrast(np.array([[3.0, 4.0, 6.0], [3.0, 4.0, 2.0], [3.0, 4.0, 2.0]]))
    assert v["baseline"] == "mean"
    assert v["gain"] == 25
    assert v["hi"] == -1
    with pytest.raises(ValueError):
        contrast(np.array([[2.0, 0.0], [1.0, 1.0]]))


def test_pooling_excludes_original_and_does_not_switch_methods(tmp_path: Path) -> None:
    v = np.full((2, 5, 4, len(GRID), len(METHODS)), 10.0)
    v[:, 0, :, :, 0] = 0.01
    v[:, 1:, :, :, 0] = 3.0
    v[:, 1:, :, :, 1:3] = 1.0
    v[:, 1:, :, GRID.index(("bias", 10)), 1] = 4.0
    v[:, 1:, :, GRID.index(("flip", 10)), 2] = 5.0
    compare(v, tmp_path)
    with (tmp_path / "risk.csv").open() as source:
        row = next(r for r in csv.DictReader(source) if r["repeat"] == "pooled" and r["pct"] == "10")
    assert float(row["gain"]) == 25
    assert row["baseline"] == "mean"


def test_changed_time_axis_is_rejected() -> None:
    blocks = [
        dict(fold=i // 5, block=i % 5, trial_id=202600 + i, seeds={"a": i}, observation_indices=[i]) for i in range(20)
    ]
    old = dict(dataset="ibrl", inputs=blocks)
    new = dict(dataset="ibrl", inputs=[dict(b, trial_id=202800 + i, seeds={"a": i + 20}) for i, b in enumerate(blocks)])
    manifest_check(old, new, "ibrl", 1)
    shifted = [
        dict(b, trial_id=202800 + i, seeds={"a": i + 20}, observation_indices=[100]) for i, b in enumerate(blocks)
    ]
    new = dict(dataset="ibrl", inputs=shifted)
    with pytest.raises(ValueError):
        manifest_check(old, new, "ibrl", 1)

"""设备精度和身份对照不得改变每轮样本集合或测试时序。"""

import numpy as np
import pytest

from brptd.fleet import conditions, design, factors, permuted


def test_same_variance_budget_and_training_order() -> None:
    training = np.array([[[0], [1], [2], [3], [10], [15]], [[0], [1], [2], [3], [10], [np.nan]]], float)
    levels = factors(training, np.array([1.0]), 17)
    for x in levels.values():
        assert np.mean(x**2) == pytest.approx(1)
    fixed = levels["fleet"]
    assert np.sum(fixed == fixed.max()) == 2
    assert fixed.max() == pytest.approx(4 * fixed.min())
    assert levels["trained"][5] > levels["trained"][2]
    assert np.all(factors(np.zeros_like(training), np.ones(1), 17)["trained"] == 1)


def test_unlinking_preserves_arrivals_and_vectors() -> None:
    x = np.arange(60, dtype=float).reshape(5, 6, 2)
    present = np.ones((5, 6), bool)
    present[1, :5] = False
    present[3] = False
    x[~present] = np.nan
    y, order = permuted(x, present, 1)
    assert np.any(y[present] != x[present])
    np.testing.assert_array_equal(y, x[np.arange(5)[:, None], order])
    np.testing.assert_array_equal(np.isnan(y), np.isnan(x))
    for a, b, mask in zip(x, y, present, strict=True):
        assert sorted(map(tuple, a[mask])) == sorted(map(tuple, b[mask]))


def test_pairing_and_change_times() -> None:
    assert len(set(conditions())) == 21
    assert np.flatnonzero(design("pulse")).tolist() == [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
    assert design("persistent").sum() == 20
    assert not design("clean").any()
    with pytest.raises(ValueError):
        design("mistake")

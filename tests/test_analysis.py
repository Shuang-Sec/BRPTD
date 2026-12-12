"""检验配对差、折内相关、组口径及归档校验。"""

from pathlib import Path

import numpy as np
import pytest

from brptd.analysis import audit_rounds, interval, load_archive


def test_interval_clusters_folds() -> None:
    v = np.repeat(np.arange(4), 5)
    mean, low, high = interval(v, v)
    np.testing.assert_allclose([mean, low, high], [1.5, 0.5, 2.5])
    np.testing.assert_allclose(interval(v - v, v), [0, 0, 0])
    np.testing.assert_allclose(interval(np.ones(20), np.zeros(20)), [1, 1, 1])
    with pytest.raises(ValueError):
        interval(np.ones(10), np.zeros(9))


def test_audit_counts_and_undefined_rounds() -> None:
    row = {
        "valid": 1,
        "mu": 0.1,
        "eb": 0.4,
        "mu_bound": 0.3,
        "eb_bound": 0.5,
        "same_prior": 1.2,
        "generic": 0.41,
        "h_weight": 9,
        "b_weight": 1,
        "no_honest": 0,
    }
    for k, n in (("h", 10), ("b", 1)):
        row.update(
            {
                f"{k}_{s}": v
                for s, v in zip(
                    ["arrived", "verified", "positive", "cook", "hampel_zero", "partial", "history_zero", "false"],
                    [n, n, n, 0, 0, 0, 0, 0],
                    strict=True,
                )
            }
        )
    r = audit_rounds([row])
    assert r["bound_available"] == 1 and r["tighter_same_prior"] == 1 and r["tighter_actual"] == 0
    assert r["b_positive_rate"] == 1 and r["h_zero_rate"] == 0
    with pytest.raises(ValueError):
        audit_rounds([dict(row, h_cook=1)])
    with pytest.raises(ValueError):
        audit_rounds([dict(row, mu_bound=0.01)])


def test_corrupt_archive(tmp_path: Path) -> None:
    (tmp_path / "sha256.json").write_text('{"x.json.gz":"bad"}')
    (tmp_path / "x.json.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA"):
        list(load_archive(tmp_path))

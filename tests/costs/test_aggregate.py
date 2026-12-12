"""验收权重乘加批次及部分解密、合成、明文对照。"""

from ctypes.util import find_library

import pytest

pytest.importorskip("brptd_ristretto_backend")
pytestmark = pytest.mark.skipif(not find_library("sodium"), reason="需要 libsodium")


def test_weighted_batches() -> None:
    from brptd.costs.batch import benchmark

    rows = benchmark(5, 2)
    assert len(rows) == 3
    for i, row in enumerate(rows):
        assert row["batch"] == i and row["count"] == 5
        assert row["error"] == 0
        assert all(row[k] > 0 for k in ["agg_ns", "weighted_ns", "partial1_ns", "combine_ns", "search_ns"])
    with pytest.raises(ValueError):
        benchmark(0, 1)

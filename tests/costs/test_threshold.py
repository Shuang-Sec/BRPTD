"""验证实际 Ristretto 密文、两组门限子集、整数搜索边界。"""

from ctypes.util import find_library
from itertools import combinations

import pytest

from brptd.costs.group import Committee, SignedSearch, combine, message, weighted
from brptd.proofs import encrypt_measurements

pytestmark = pytest.mark.skipif(not find_library("sodium"), reason="需要带 Ristretto 的 libsodium")


def test_search_boundaries() -> None:
    with pytest.raises(ValueError):
        SignedSearch(-1)
    for bound in (0, 1, 14, 129, 1024):
        search = SignedSearch(bound)
        for val in {-bound, -bound // 2 if bound > 1 else 0, 0, bound // 2, bound}:
            assert search.recover(message(val)) == val
        for val in [-bound - 1, bound + 1]:
            with pytest.raises(ValueError):
                search.recover(message(val))


def test_native_threshold_all_quorums() -> None:
    pytest.importorskip("brptd_ristretto_backend")
    committee = Committee(3, 5)
    clear = [(-3, 0, 15), (7, -8, 3), (0, 6, -7)]
    labels = [2, 1, 4]
    packets = [encrypt_measurements(row, committee.public_key).ciphertexts for row in clear]
    local = [weighted(packets[:2], labels[:2]), weighted(packets[2:], labels[2:])]
    total = weighted(local, [1, 1])
    estimates = tuple(sum(w * r[i] for w, r in zip(labels, clear, strict=True)) for i in range(3))
    shares = {i: committee.partial(i, total) for i in range(1, 6)}
    search = SignedSearch(256)
    for indices in combinations(shares, 3):
        points = combine(total, {i: shares[i] for i in indices}, 3)
        assert tuple(map(search.recover, points)) == estimates
    with pytest.raises(ValueError):
        combine(total, {1: shares[1], 2: shares[2]}, 3)

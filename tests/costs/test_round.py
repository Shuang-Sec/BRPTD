"""真实签名与双域证明的跨层测试。"""

from ctypes.util import find_library

import pytest

pytest.importorskip("charm")
pytest.importorskip("brptd_ristretto_backend")
pytestmark = pytest.mark.skipif(not find_library("sodium"), reason="需要 libsodium")


def test_signature_cover_context() -> None:
    from brptd.costs.round_costs import Signers

    ring = Signers(2)
    packet = b"test-record"
    sig = ring.sign(0, packet)
    assert len(sig) > 0 and ring.verify(0, packet, sig)
    assert not ring.verify(0, packet + b"*", sig)
    assert not ring.verify(1, packet, sig)


@pytest.mark.parametrize("mode", ["full", "no_zk"])
def test_one_round_counts(mode: str) -> None:
    from brptd.costs.round_costs import Experiment

    run = Experiment(6, 2, 2, mode)
    row, workers, fogs = run.execute(1)
    assert len(workers) == 6 and len(fogs) == 2
    assert row["worker_bytes"] == sum(r["bytes"] for r in workers)
    assert row["verified_proofs"] == (6 if mode == "full" else 0)
    assert row["verified_signatures"] == 8
    assert row["max_integer_error"] == 0 and row["total_ns"] >= sum(r["prove_ns"] for r in workers)
    assert row["total_ns"] >= row["covered_ns"]
    assert row["participants"] == 6

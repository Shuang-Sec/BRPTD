"""核对签名计时单位、搜索边界、原始数据与异常分支。"""

from __future__ import annotations

import csv
import json
import sys
from ctypes.util import find_library
from pathlib import Path

import pytest

pytest.importorskip("charm")
pytest.importorskip("brptd_ristretto_backend")
pytestmark = pytest.mark.skipif(not find_library("sodium"), reason="需要 libsodium")


def test_micro_work_counts() -> None:
    from brptd.costs.micro import batch_signatures, bounds

    batches, rows = batch_signatures(3, 2)
    assert len(batches) == 3 and len(rows) == 9
    for i, batch in enumerate(batches):
        assert batch["batch"] == i
        data = [r for r in rows if r["batch"] == i]
        assert batch["sign_ns"] >= sum(r["sign_ns"] for r in data) > 0
        assert batch["verify_ns"] >= sum(r["verify_ns"] for r in data) > 0
        assert {r["id"] for r in data} == {0, 1, 2}
        assert all(r["verified"] == 1 for r in data)
    edges = bounds(11, 10, 100, 4)
    assert len(edges) == 5
    for edge in edges:
        assert edge["bound"] == 44000
        assert edge["accepted"] == int(abs(edge["input"]) <= 44000)


def test_cli_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from brptd.costs import micro, round_costs

    direct = tmp_path / "chain"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cost", "--n", "6", "--m", "2", "--fog", "2", "--mode", "no_zk", "--repeats", "2", "--output", str(direct)],
    )
    round_costs.main()
    meta = json.loads((direct / "manifest.json").read_text())
    assert meta["complete"] and meta["rounds"] == 2
    with (direct / "workers.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 12
    with pytest.raises(FileExistsError):
        round_costs.run(direct, 6, 2, 2, "no_zk", 2)
    with pytest.raises(ValueError):
        round_costs.run(direct, 6, 2, 2, "no_zk", 0)
    with pytest.raises(ValueError):
        round_costs.Experiment(3, 2, 2, "full")
    microdir = tmp_path / "unit"
    monkeypatch.setattr(
        sys, "argv", ["bench", "--batch", "2", "--repeats", "1", "--participants", "1", "--output", str(microdir)]
    )
    micro.main()
    assert {p.stem for p in microdir.iterdir()} == {"signatures", "batches", "bounds"}
    with pytest.raises(ValueError):
        micro.batch_signatures(0, 1)

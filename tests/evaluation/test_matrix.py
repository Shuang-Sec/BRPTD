"""所有方法共享输入，保留错报开关、清洁基线和分块重放证据。"""

import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from brptd.baselines import BASELINE_NAMES, BaselineContext
from brptd.evaluation.matrix import Case, cases, check_blocks, evaluate, write_case
from brptd.experiments.inputs import InputScenario
from brptd.simulation import build_base_scenario, derive_trial_seeds


def demo() -> InputScenario:
    b = build_base_scenario(
        dataset="ibrl",
        worker_ids=[str(i) for i in range(10)],
        truth=np.zeros((8, 1)),
        present=np.ones((8, 10), bool),
        standardized_domains=[[-8, 8]],
        sigma_h=[0.1],
        seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
    )
    dates = tuple(datetime(2020, 1, 1) + timedelta(i) for i in range(16))
    c = BaselineContext(
        "ibrl",
        ("x",),
        b.worker_ids,
        dates[8:],
        dates[:8],
        b.honest_reports,
        b.present,
        b.honest_reports,
        np.zeros(1),
        np.ones(1),
        b.standardized_domains,
        1,
        parameters={"group_count": 2},
    )
    return InputScenario(b, 0, 0, 202600, {"observation_indices": list(range(8))}, c)


def test_case_grids_and_overlaps() -> None:
    assert len(cases("main")) == 26 and len(cases("cibp")) == 11
    check_blocks((demo(),))
    with pytest.raises(ValueError, match="重叠"):
        check_blocks((demo(), demo()))


@pytest.mark.parametrize("attack", ["bias", "fang", "cibp_bias", "clean"])
def test_common_inputs_and_burst(attack: str) -> None:
    doc = evaluate(demo(), Case(attack, 0 if attack == "clean" else 30))
    methods = doc["methods"]
    assert all(k in methods for k in BASELINE_NAMES)
    assert methods["C0H0S0"]["crse"] == pytest.approx(methods["mean"]["crse"])
    assert methods["C1H1S1"]["errors"] == methods["unchecked"]["errors"]
    assert len(methods["C1H1S1"]["rounds"]) == 8
    if attack == "cibp_bias":
        assert methods["reject_false"]["burst_crse"] == pytest.approx(
            np.linalg.norm(methods["reject_false"]["errors"][5:])
        )
        assert methods["accept_false"]["rounds"][-1]["b_false"] > 0
        assert methods["reject_false"]["rounds"][-1]["b_verified"] == 0


def test_write_and_validate_case(tmp_path: Path) -> None:
    case = Case("drift", 10)
    p = write_case(demo(), case, tmp_path)
    assert json.loads(gzip.decompress(p.read_bytes()))["n_bad"] == 1
    assert write_case(demo(), case, tmp_path) == p
    p.write_bytes(b"invalid")
    with pytest.raises(gzip.BadGzipFile):
        write_case(demo(), case, tmp_path)


def test_manifest_disallows_mixed_protocol(tmp_path: Path) -> None:
    from brptd.evaluation.batch import execute

    items = (demo(),)
    execute(items, "cibp", tmp_path, 1)
    assert len(list(tmp_path.glob("*.json.gz"))) == 11
    execute(items, "cibp", tmp_path, 1)
    with pytest.raises(ValueError, match="清单"):
        execute(items, "main", tmp_path, 1)


def test_independent_archive_metrics_and_paired_differences(tmp_path: Path) -> None:
    from brptd.analysis import consolidate, data_rows, load_archive, write
    from brptd.evaluation.batch import execute

    execute((demo(),), "cibp", tmp_path, 1)
    doc = next(d for d in load_archive(tmp_path) if d["case"]["attack"] == "cibp_bias")
    rows, effect = data_rows(doc, "cibp")
    assert len(rows) == 27
    assert effect["valid_verification"] == 0
    full = next(x for x in rows if x["method"] == "C1H1S1")
    archive = [dict(full, trial=i, fold=i // 5) for i in range(20)]
    keys = ("dataset", "suite", "attack", "pct", "method")
    table = consolidate(archive, keys, ("crse", "difference"))
    assert table[0]["difference_hi"] == 0
    assert table[0]["crse_lo"] == pytest.approx(full["crse"])
    write(tmp_path / "out.csv", table)
    with pytest.raises(ValueError):
        consolidate(archive[1:], ("method",), ("crse",))
    doc["methods"]["mean"]["crse"] = -1
    with pytest.raises(ValueError):
        data_rows(doc, "cibp")

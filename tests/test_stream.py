"""用小样本验证时间隔离、历史反事实、配对归档与前缀重估。"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from brptd import memory_check, prefix_check, stream
from brptd.data import SparsePanel
from brptd.evaluation.matrix import Case, evaluate
from brptd.simulation import build_base_scenario
from brptd.transfer import redraw
from tests.evaluation.test_matrix import demo


def test_causal_prefix_and_memory(tmp_path: Path) -> None:
    sample = demo()
    old = evaluate(sample, Case("bias", 30))
    row = memory_check.evaluate(sample, Case("bias", 30), tmp_path)
    assert row["full"] == old["methods"]["C1H1S1"]["crse"]
    with np.load(next(tmp_path.glob("*.npz"))) as z:
        np.testing.assert_array_equal(z["full"][0], z["quality"][0])
    b = sample.base
    for name in stream.BATCH:
        y, v = prefix_check.prefixes(name, b.honest_reports, b.present, np.zeros(1))
        x = b.honest_reports.copy()
        x[4:, :, 0] += np.arange(10) / 2
        changed, _ = prefix_check.prefixes(name, x, b.present, np.zeros(1))
        np.testing.assert_array_equal(y[:4], changed[:4])
        assert v.all() and not np.array_equal(y[4:], changed[4:])
    with pytest.raises(ValueError):
        prefix_check.prefixes("opttf", b.honest_reports, b.present, np.zeros(1))


def test_all_paths_on_fresh_observations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    item = demo()
    b, c = item.base, item.baseline_context
    b = build_base_scenario(
        dataset="ibrl",
        worker_ids=b.worker_ids,
        truth=np.zeros((100, 1)),
        present=np.ones((100, 10), bool),
        standardized_domains=b.standardized_domains,
        sigma_h=b.sigma_h,
        seeds=b.seeds,
    )
    c = replace(c, timestamps=tuple(c.timestamps[0] + timedelta(days=i) for i in range(100)))
    meta = dict(
        dataset="ibrl",
        fold=0,
        trial_id=205000,
        attack_report_seeds={"bias": 0},
        observation_indices=list(range(100)),
        domains=b.standardized_domains,
    )
    item = replace(item, base=b, baseline_context=c, metadata=meta, trial_id=205000)
    panel = SparsePanel("ibrl", c.timestamps, c.worker_ids, c.features, np.zeros((100, 10, 1)), b.present)
    monkeypatch.setattr(stream, "excluded_times", lambda *_: frozenset({101}))
    monkeypatch.setattr(stream, "scenarios_from_data", lambda **kw: (item,))
    monkeypatch.setattr(stream, "_load_panel", lambda *_: (panel, ()))
    monkeypatch.setattr(stream, "REPEATS", 1)
    for part, n in (("dev", 5), ("short", 48), ("long", 32)):
        path = tmp_path / "transfer" / ("ibrl-" + part)
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(
            json.dumps(dict(inputs=[dict(dataset="ibrl", observation_indices=[101])] * n))
        )
    monkeypatch.setattr(sys, "argv", ["stream", str(tmp_path), str(tmp_path), str(tmp_path), "ibrl", "--jobs", "1"])
    stream.main()
    # 子进程之外逐轮复查原始到报与字段，确保不会把分组标签传给赋权器。
    pair = stream.collect(tmp_path, tmp_path, "ibrl")[0]
    monkeypatch.setattr(stream, "_POOL", [pair])
    scratch = tmp_path / "inspect"
    scratch.mkdir()
    for background in stream.BACKGROUNDS:
        direct = stream.block((0, 0, background, scratch))
        assert len(direct) == 4 * 19
        original = tmp_path / "ibrl" / f"205000-{background}-switch.npz"
        with np.load(original) as a, np.load(scratch / original.name) as h:
            np.testing.assert_array_equal(a["estimates"], h["estimates"])
            np.testing.assert_array_equal(a["reports"], h["reports"])
            plan = json.loads(str(h["plan"]))
            assert len(set(plan["ratios"])) == 3
            assert len(set(plan["styles"])) == 3
    with pytest.raises(ValueError, match="百轮"):
        stream.streams(item, pair[1][:5], "equal")
    loc = tmp_path / "ibrl"
    filename = "205000-equal-switch.npz"
    expected = json.loads((loc / "sha256.json").read_bytes())[filename]
    with pytest.raises(ValueError, match="改变"):
        prefix_check.compute((loc / filename, scratch, "broken", 0, np.zeros(1), "ibrl"))
    checked = prefix_check.compute((loc / filename, scratch, expected, 0, np.zeros(1), "ibrl"))
    assert {r["method"] for r in checked} == {"tdadp", "rctd"}
    assert all(np.isfinite(r["crse"]) for r in checked)
    with (tmp_path / "ibrl" / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 228
    assert all(float(r["prefix"]) == 0 for r in rows if r["method"] not in stream.BATCH)
    for mode in stream.MODES:
        with np.load(tmp_path / "ibrl" / f"205000-observed-{mode}.npz") as z:
            assert np.count_nonzero(z["reports"][-10:]) == 0
            assert bool(np.count_nonzero(z["reports"])) == (mode != "clean")
    monkeypatch.setattr(sys, "argv", ["prefix", str(tmp_path), str(tmp_path / "causal"), "ibrl", "--jobs", "2"])
    prefix_check.main()
    with (
        np.load(tmp_path / "causal/ibrl/205000-equal-switch.npz") as a,
        np.load(tmp_path / "causal/ibrl/205000-equal-clean.npz") as h,
    ):
        for key in stream.BATCH:
            np.testing.assert_array_equal(a[key][:8], h[key][:8])
    monkeypatch.setattr(stream, "excluded_times", lambda *_: frozenset({30}))
    with pytest.raises(ValueError, match="错位"):
        stream.collect(tmp_path, tmp_path, "ibrl")


def test_unpaired_memory_rejected(tmp_path: Path) -> None:
    p = tmp_path / "old.csv"
    p.write_text("method,trial,attack,pct,crse,invalid,reports_sha256\nfull_35,1,bias,10,1,0,correct\n")
    row = dict(trial=1, attack="bias", pct=10, full=1.0, full_invalid=0, reports_sha256="correct")
    memory_check.confirm([row], p)
    with pytest.raises(ValueError, match="不一致"):
        memory_check.confirm([dict(row, reports_sha256="changed")], p)
    with pytest.raises(ValueError, match="数量"):
        memory_check.confirm([], p)


def test_memory_cli_against_paired_estimates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    item = replace(
        demo(), trial_id=203100, metadata=dict(attack_report_seeds={"bias": 1}, observation_indices=list(range(8)))
    )
    monkeypatch.setattr(memory_check, "excluded_times", lambda *_: frozenset())
    monkeypatch.setattr(memory_check, "scenarios_from_data", lambda **kw: (item,))
    case = Case("bias", 30)
    monkeypatch.setattr(memory_check, "cases", lambda suite: [case])
    prior = tmp_path / "transfer" / "ibrl-long"
    prior.mkdir(parents=True)
    with (prior / "trials.csv").open("w") as f:
        sink = csv.writer(f)
        sink.writerow(["method", "trial", "attack", "pct", "crse", "invalid", "reports_sha256"])
        for i in range(203100, 203104):
            result = evaluate(redraw(item, i), case)
            full = result["methods"]["C1H1S1"]
            sink.writerow(
                ["full_35", i, "bias", 30, full["crse"], full["valid"].count(False), result["reports_sha256"]]
            )
    monkeypatch.setattr(
        sys, "argv", ["memory", str(tmp_path), str(tmp_path), str(tmp_path), "ibrl", "long", "--jobs", "1"]
    )
    memory_check.main()
    directory = tmp_path / "ibrl-long"
    assert len(json.loads((directory / "sha256.json").read_bytes())) == 5
    with pytest.raises(FileExistsError):
        memory_check.main()

"""验证真实轨迹、标准化、配对及统计口径。"""

import csv
import gzip
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from brptd.data import IBRL_SPEC, SparsePanel
from brptd.privacy.inputs import blocks, load_panel
from brptd.privacy.replay import replay
from brptd.privacy.run import run_trial


def fixture() -> SparsePanel:
    times = tuple(datetime(2020, 1, 1) + timedelta(minutes=5 * i) for i in range(1900))
    x = np.random.default_rng(12).uniform(size=(1900, 50, 4)) + np.array([20, 30, 5, 2])
    mask = np.ones(x.shape[:2], dtype=bool)
    mask[::4, 3] = False
    x[~mask] = np.nan
    return SparsePanel("ibrl", times, tuple(map(str, range(50))), IBRL_SPEC.features, x, mask)


def test_splits_have_no_overlap_and_each_uses_only_past_training() -> None:
    source = fixture()
    items = list(blocks(source, IBRL_SPEC))
    assert len(items) == 40
    earlier = [b for b in items if b.split == "dev"]
    later = [b for b in items if b.split == "eval"]
    assert len(earlier) == len(later) == 20
    assert max(x.indices[-1] for x in earlier) < min(x.indices[0] for x in later)
    assert len({t for b in items for t in b.indices}) == 600
    for item in items:
        assert item.training_end + 15 < item.indices[0]
        assert item.base.present.shape == (15, 50)
        assert item.raw.shape == (15, 50, 4)
        assert item.time_steps[0] == 0
        assert item.tolerance > 0
        assert item.drift > 0


def test_exact_and_coarse_reports_replay_on_paired_values() -> None:
    item = next(blocks(fixture(), IBRL_SPEC))
    report_rows: list[tuple[object, ...]] = []
    rounds: list[tuple[object, ...]] = []
    results = replay(item, 0.3, 1, (0, 8, 8192), report_rows.append, rounds.append)
    assert len(results) == 3
    exact, coarse, fine = results
    assert float(exact["max_candidates"]) <= 2
    assert exact["two_guess_rate"] == 1
    assert float(exact["static_last_candidates"]) <= 2
    assert exact["crse_ratio"] == 1
    assert float(coarse["mean_candidates"]) > float(fine["mean_candidates"])
    assert len(rounds) == 45
    assert len(report_rows) == int(exact["reports"]) * 3
    multi = replay(item, 0.0, 4, (0, 8192), report_rows.append, rounds.append)
    assert len(multi) == 4
    assert float(multi[0]["mean_candidates"]) > float(multi[1]["mean_candidates"])
    assert float(multi[1]["max_candidates"]) <= 2
    assert multi[2]["crse"] == multi[3]["crse"]


def test_auditable_trial_output(tmp_path: Path) -> None:
    item = next(blocks(fixture(), IBRL_SPEC))
    target = tmp_path / "part"
    records = run_trial((item, target, (0, 8), (0.3,)))
    assert len(records) == 6
    for name in ("reports", "rounds"):
        with gzip.open(target / f"{name}.csv.gz", "rt") as source:
            data = list(csv.reader(source))
            assert len(data) > 1
            assert all(len(row) == len(data[0]) for row in data)
    assert (target / "input.json").is_file()


def test_streaming_preserves_panel_and_hash(tmp_path: Path) -> None:
    folder = tmp_path / "ibrl"
    folder.mkdir()
    source = folder / "observed.txt"
    source.write_text("".join(f"2004-03-01 00:00:01 0 {i} 22 50 300 2.8\n" for i in range(1, 51)), encoding="utf-8")
    panel, hashes = load_panel(tmp_path, IBRL_SPEC)
    assert panel.present.sum() == 50
    assert len(hashes["observed.txt"]) == 64
    assert panel.values[0, 1, 0] == 22

"""使用小型固定输入贯穿输出与复核，测试不依赖原始数据文件。"""

import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from brptd.simulation import build_base_scenario, derive_trial_seeds
from brptd.stress import prepare, report, run


def test_small_pipeline(tmp_path: Path) -> None:
    base = build_base_scenario(
        dataset="bmaq",
        worker_ids=tuple(map(str, range(12))),
        truth=np.zeros((100, 1)),
        present=np.ones((100, 12), dtype=bool),
        standardized_domains=((-10, 10),),
        sigma_h=[0.1],
        seeds=derive_trial_seeds("bmaq", 0, 0, 202600),
    )
    context = SimpleNamespace(
        training_reports=base.honest_reports,
        training_synthetic_reports=base.honest_reports,
        training_present=base.present,
    )
    inputs = SimpleNamespace(
        fold=0,
        block=0,
        trial_id=202600,
        base=base,
        baseline_context=context,
        metadata={"physical_time": {}, "observation_indices": [100], "source_data_hashes": {}},
    )
    with patch.object(prepare, "scenarios_from_data", return_value=(inputs,)):
        with patch.object(
            sys, "argv", ["prepare", "--data", str(tmp_path), "--output", str(tmp_path), "--dataset", "bmaq"]
        ):
            prepare.main()
    source = tmp_path / "bmaq" / "202600.json"
    configurations = [("tail", "gaussian", "clean", 0, 0, "single")]
    with patch.object(run, "settings", return_value=configurations):
        stem = run.execute((source, tmp_path))
    path = tmp_path / f"{stem}.csv"
    with pytest.raises(ValueError):
        report._verify(path)
    # 扩展同一组固定测试行，覆盖逐轮计数与配对检查路径。
    text = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text(text[0] + "".join(text[1:]) * 49, encoding="utf-8")
    with gzip.open(path.with_suffix(".csv.gz"), "rt", encoding="utf-8") as f:
        text = f.readlines()
    with gzip.open(path.with_suffix(".csv.gz"), "wt", encoding="utf-8") as f:
        f.write(text[0] + "".join(text[1:]) * 49)
    rows = report._verify(path)
    assert len(rows) == 392
    item = json.loads(source.read_text(encoding="utf-8"))
    items = [
        {
            "dataset": dataset,
            "fold": i // 5,
            "block": i % 5,
            "trial": 202600 + i,
            "threshold": item["threshold"],
            "start_index": 100 * i,
            "calibration_n": 495,
            "interval": {"training": {"time_end": "1"}, "block": {"time_start": "2"}},
        }
        for dataset in ("bmaq", "ibrl")
        for i in range(20)
    ]
    (tmp_path / "blocks.json").write_text(json.dumps(items), encoding="utf-8")

    def fixture(path: Path) -> list[dict[str, str]]:
        dataset, trial = path.stem.split("-")
        i = int(trial) - 202600
        return [
            {**r, "dataset": dataset, "trial": trial, "fold": str(i // 5), "block": str(i % 5), "scenario": str(j // 8)}
            for j, r in enumerate(rows)
        ]

    with patch.object(report, "_verify", side_effect=fixture):
        report.report(tmp_path, tmp_path, repeats=10)
    with (tmp_path / "summary.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 784
    with patch.object(sys, "argv", ["run", "--input", str(tmp_path), "--output", str(tmp_path / "out")]):
        with pytest.raises(ValueError):
            run.main()

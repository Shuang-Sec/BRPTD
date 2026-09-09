"""通过真实 CLI 子进程验证合成本地输入到 CSV、JSON 的完整链路。"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from brptd.data.bmaq import BMAQ_FEATURES, BMAQ_STATIONS
from brptd.data.stock import STOCK_DATES

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = {"brptd", "opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd"}
ARMS = {"proof_on_forged", "proof_off_forged", "proof_on_consistent"}


def _write_config(directory: Path, command: str) -> Path:
    """只缩减任务数量与数据规模，保留发布配置中的协议数值。"""

    cibp = command.startswith("cibp")
    source = (ROOT / "configs" / ("cibp.toml" if cibp else "attacks.toml")).read_text(encoding="utf-8")
    replacements = {
        "proof_mode": '"contract"',
        "bootstrap_resamples": "8",
        "ids": "[202600]",
        "outer_starts": "[0.5]",
        "outer_fraction": "0.4",
        "embargo_rounds": "1",
        "blocks_per_fold": "1",
        "worker_count": "6",
        "split_size": "1",
        "malicious_count": "1",
        "tgtd_group_count": "2",
    }
    lines = []
    for line in source.splitlines():
        key, separator, _ = line.partition(" = ")
        lines.append(f"{key} = {replacements[key]}" if separator and key in replacements else line)
        if cibp and key == "worker_count":
            # 通用配置保留恶意人数上界检查；CIBP 实际人数另由比例计算。
            lines.append("malicious_count = 1")
    path = directory / "run.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_ibrl(directory: Path) -> Path:
    path = directory / "ibrl.txt"
    lines = []
    for index in range(120):
        timestamp = datetime(2020, 1, 1) + timedelta(minutes=5 * index)
        for worker in range(1, 7):
            values = (
                20 + 0.05 * (index % 11) + 0.2 * worker,
                40 + 0.1 * (index % 7) + 0.1 * worker,
                100 + (index % 13) + worker,
                2.4 + 0.001 * index + 0.004 * worker,
            )
            lines.append(f"{timestamp:%Y-%m-%d %H:%M:%S} 1 {worker} " + " ".join(map(str, values)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_bmaq(directory: Path) -> Path:
    path = directory / "bmaq"
    path.mkdir()
    initial = (20.0, 35.0, 4.0, 8.0, 700.0, 10.0, 15.0, 1000.0, 4.0, 2.0)
    for worker, station in enumerate(BMAQ_STATIONS):
        with (path / f"PRSA_{station}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("No", "year", "month", "day", "hour", *BMAQ_FEATURES, "station"))
            for index in range(120):
                timestamp = datetime(2020, 1, 1) + timedelta(hours=index)
                values = [value + 0.02 * worker + 0.03 * (index % 11) for value in initial]
                writer.writerow(
                    (index + 1, timestamp.year, timestamp.month, timestamp.day, timestamp.hour, *values, station)
                )
    return path


def _write_stock(directory: Path) -> Path:
    path = directory / "stock"
    path.mkdir()
    with (
        zipfile.ZipFile(path / "clean_stock.zip", "w") as reports,
        zipfile.ZipFile(path / "nasdaq_truth.zip", "w") as reference,
    ):
        for day, date in enumerate(STOCK_DATES):
            report_rows = []
            truth_rows = []
            for ticker, level in (("alpha", 10.0), ("beta", 25.0)):
                value = level + 0.2 * math.sin(day) + 0.01 * day
                truth_fields = [""] * 18
                truth_fields[0], truth_fields[2] = ticker, str(value)
                truth_rows.append("\t".join(truth_fields))
                for worker in range(6):
                    fields = [""] * 19
                    fields[0], fields[1], fields[3] = f"source{worker}", ticker, str(value + 0.01 * worker)
                    report_rows.append("\t".join(fields))
            reports.writestr(f"clean_stock/stock-{date}.txt", "\n".join(report_rows) + "\n")
            reference.writestr(f"nasdaq_truth/stock-{date}-nasdaq-com.txt", "\n".join(truth_rows) + "\n")
    return path


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("dataset", ("ibrl", "bmaq", "stock"))
@pytest.mark.parametrize("command", ("attacks", "compare", "cibp", "cibp-compare"))
def test_cli_executes_local_files_without_existing_results(tmp_path: Path, dataset: str, command: str) -> None:
    inputs = {"ibrl": _write_ibrl, "bmaq": _write_bmaq, "stock": _write_stock}
    data_path = inputs[dataset](tmp_path)
    config_path = _write_config(tmp_path, command)
    output = tmp_path / "output"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "brptd.cli",
            "experiment",
            command,
            "--dataset",
            dataset,
            "--config",
            str(config_path),
            "--data-path",
            str(data_path),
            "--output-path",
            str(output),
            "--parallelism",
            "2",
            "--proof-mode",
            "contract",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=55,
    )
    assert completed.returncode == 0, completed.stderr
    counts = json.loads(completed.stdout)
    rounds = _csv(output / "round_metrics.csv")
    trials = _csv(output / "trial_metrics.csv")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert counts["round_records"] == len(rounds) > 0
    assert counts["trial_records"] == len(trials) > 0
    assert _csv(output / "summary.csv")
    assert {row["dataset"] for row in rounds} == {dataset}
    assert {row["proof_mode"] for row in rounds} == {"contract"}
    assert manifest["proof_mode"] == "contract"
    assert manifest["failure_reasons"] == []
    assert all(path.suffix in {".csv", ".json"} for path in output.iterdir())
    if command in {"attacks", "compare"}:
        assert {row["attack"] for row in trials} == {"bias", "drift", "spike", "flip", "fang"}
    else:
        assert {row["payload"] for row in trials} == {"cibp_bias", "cibp_spike"}
        assert counts["proof_samples"] == 0
    if command == "compare":
        assert {row["scheme"] for row in trials} == SCHEMES
    elif command == "cibp":
        assert {row["arm"] for row in trials} == ARMS
        assert _csv(output / "paired_metrics.csv")
    elif command == "cibp-compare":
        assert {row["scheme"] for row in trials} == (SCHEMES - {"brptd"}) | {f"brptd_{arm}" for arm in ARMS}
        assert _csv(output / "validation_paired_metrics.csv")
        assert _csv(output / "baseline_paired_metrics.csv")


def test_proof_cli_writes_real_positive_and_tamper_results(tmp_path: Path) -> None:
    output = tmp_path / "proof.json"
    completed = subprocess.run(
        [sys.executable, "-m", "brptd.cli", "proof", "validate", "--output-path", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=55,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["positive_status"] == "verified"
    assert result["tamper_status"] == "rejected"
    assert len(result["context_digest"]) == 64

"""逐块并行执行与可追溯制品。"""

from __future__ import annotations

import csv
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from brptd.data import DatasetSpec

from .inputs import Trial, blocks, load_panel
from .replay import REPORT_FIELDS, ROUND_FIELDS, Record, protocol, replay

BINS = (0, *(2**i for i in range(3, 14)))
RATIOS = (0.0, 0.1, 0.3, 0.5)


def dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def save(path: Path, data: list[Record]) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def run_trial(task: tuple[Trial, Path, tuple[int, ...], tuple[float, ...]]) -> list[Record]:
    trial, target, bins, ratios = task
    target.mkdir(parents=True, exist_ok=False)
    base = trial.base
    dump(
        target / "input.json",
        {
            **base.as_manifest_fragment(),
            "split": trial.split,
            "trial": trial.trial,
            "fold": trial.fold,
            "block": trial.block,
            "timestamps": trial.timestamps,
            "time_steps": trial.time_steps,
            "training_end": trial.training_end,
            "indices": trial.indices,
            "sigma_h": base.sigma_h.tolist(),
            "center": trial.center.tolist(),
            "scale": trial.scale.tolist(),
            "signed_prior": trial.signed.tolist(),
            "magnitude_prior": trial.magnitude.tolist(),
            "drift": trial.drift,
            "tolerance": trial.tolerance,
            "identity_permutation": base.identity_permutation,
            "present": base.present.tolist(),
            "cibp_seed": base.attack_seed("cibp_bias"),
        },
    )
    results = []
    with (
        gzip.open(target / "reports.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=3) as reports,
        gzip.open(target / "rounds.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=3) as rounds,
    ):
        obs = csv.writer(reports)
        updates = csv.writer(rounds)
        obs.writerow(REPORT_FIELDS)
        updates.writerow(ROUND_FIELDS)
        for ratio in ratios:
            for m in (1, base.dimension):
                results.extend(replay(trial, ratio, m, bins, obs.writerow, updates.writerow))
    save(target / "metrics.csv", results)
    return results


def simulate(root: Path, target: Path, spec: DatasetSpec, jobs: int) -> list[Record]:
    target.mkdir(parents=True, exist_ok=False)
    panel, hashes = load_panel(root, spec)
    tasks = [(trial, target / f"{trial.split}_{trial.trial}", BINS, RATIOS) for trial in blocks(panel, spec)]
    del panel
    dump(
        target / "manifest.json",
        {
            "dataset": spec.dataset_id,
            "features": spec.features,
            "resolutions": spec.resolutions,
            "sha256": hashes,
            "bins": BINS,
            "nominal_ratios": RATIOS,
            "protocol": protocol(spec.dataset_id).as_manifest_fragment(),
            "initial_reference": "training_center_clipped",
            "proof_mode": "consistent_labels_numerical_replay",
            "measurement_scale": 1_000_000,
            "coefficient_scale": 1_000_000,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    )
    data = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, result in enumerate(pool.map(run_trial, tasks), 1):
            data.extend(result)
            print(spec.dataset_id, i, "/", len(tasks), flush=True)
    save(target / "trials.csv", data)
    return data

"""从显式输入准备相互隔离的训练校准和外层压力测试块。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brptd.evaluation.replay import Panel, frozen, replay
from brptd.experiments.inputs import InputScenario, scenarios_from_data
from brptd.experiments.round_core import BoolArray, FloatArray
from brptd.experiments.runner import ExperimentConfig
from brptd.numeric import ResidualBinConfig
from brptd.simulation import BaseScenario, build_base_scenario, derive_trial_seeds

from .design import groups


def load(dataset: str, data_path: Path) -> tuple[InputScenario, ...]:
    if dataset not in ("ibrl", "bmaq"):
        raise ValueError("仅支持 IBRL 与 BMAQ")
    config = ExperimentConfig(
        proof_mode="contract",
        minimum_coverage=0.7 if dataset == "ibrl" else 0.8,
        block_length=100,
        ppch_config=frozen(dataset),
    )
    return scenarios_from_data(dataset=dataset, data_path=data_path, config=config, rounds=100)


def calibrate(
    dataset: str,
    observed: FloatArray,
    synthetic: FloatArray,
    present: BoolArray,
    domains: tuple[tuple[float, float], ...],
) -> tuple[float, int]:
    """最后 500 个训练槽，剔除预热及无效轮，只从完整 PP-CH 确定共同阈值。"""
    mask = present[-500:]
    n = mask.shape[1]
    cfg = ResidualBinConfig.from_standardized_domains(domains, bin_count=8192)
    trace = replay(
        Panel(synthetic[-500:], mask, cfg),
        np.zeros(len(domains)),
        np.zeros(n, dtype=bool),
        frozen(dataset),
        groups=groups(tuple(range(n)), "spread"),
    )
    use = np.array([bool(r["valid"]) for r in trace.rounds]) & mask.any(axis=1)
    use[:5] = False
    if not use.any():
        raise ValueError("训练期无可用校准轮")
    truth = np.nanmedian(np.where(mask[use, :, None], observed[-500:][use], np.nan), axis=1)
    errors = np.sqrt(np.mean((trace.estimates[use] - truth) ** 2, axis=1))
    return float(np.quantile(errors, 0.95)), len(errors)


def prepare(dataset: str, data_path: Path, output: Path) -> None:
    trials = load(dataset, data_path)
    folder = output / dataset
    folder.mkdir(parents=True, exist_ok=False)
    calibration: dict[int, tuple[float, int]] = {}
    for case in trials:
        base, ctx = case.base, case.baseline_context
        if case.fold not in calibration:
            calibration[case.fold] = calibrate(
                dataset,
                ctx.training_reports,
                ctx.training_synthetic_reports,
                ctx.training_present,
                base.standardized_domains,
            )
        threshold, n = calibration[case.fold]
        target = folder / str(case.trial_id)
        np.savez_compressed(target.with_suffix(".npz"), truth=base.truth, present=base.present)
        info = {
            "dataset": dataset,
            "trial": case.trial_id,
            "fold": case.fold,
            "block": case.block,
            "interval": case.metadata["physical_time"],
            "start_index": case.metadata["observation_indices"][0],
            "sigma_h": base.sigma_h.tolist(),
            "domains": [[float(a), float(b)] for a, b in base.standardized_domains],
            "source_sha256": case.metadata["source_data_hashes"],
            "threshold": threshold,
            "calibration_n": n,
            "min_coverage": float(base.present.mean(axis=1).min()),
            "seeds": base.seeds.as_manifest_fragment(),
        }
        target.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(dataset, len(trials), calibration, flush=True)


def restore(path: Path) -> tuple[BaseScenario, int, int, int, float]:
    info = json.loads(path.read_text(encoding="utf-8"))
    dataset = info["dataset"]
    fold, block, trial = info["fold"], info["block"], info["trial"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        base = build_base_scenario(
            dataset=dataset,
            worker_ids=tuple(map(str, range(arrays["present"].shape[1]))),
            truth=arrays["truth"],
            present=arrays["present"],
            standardized_domains=info["domains"],
            sigma_h=info["sigma_h"],
            seeds=derive_trial_seeds(dataset, fold, block, trial),
        )
    return base, fold, block, trial, info["threshold"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", choices=("ibrl", "bmaq"), required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.data, args.output)


if __name__ == "__main__":
    main()

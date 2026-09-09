"""公开输入入口仅依赖本地文件，训练上下文与评估观测保持隔离。"""

from __future__ import annotations

import importlib
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brptd.data import IBRL_SPEC, SparsePanel, fit_training_transform
from brptd.experiments.runner import ExperimentConfig


def small_config(**changes: Any) -> ExperimentConfig:
    """缩小运行规模，保持真实的数据读取、分折及算法路径。"""
    values: dict[str, Any] = dict(
        trial_ids=(7,),
        outer_starts=(0.5,),
        outer_fraction=0.4,
        embargo_rounds=2,
        blocks_per_fold=1,
        block_length=3,
        ibrl_worker_count=5,
        ibrl_malicious_count=2,
        proof_mode="contract",
        bin_count=16,
        bootstrap_resamples=2,
    )
    values.update(changes)
    return ExperimentConfig(**values)


def write_ibrl(path: Path, rounds: int = 40) -> None:
    """按 IBRL 原格式即时生成观测；不依赖任何真实文件。"""
    start = datetime(2020, 1, 1)
    rows = []
    for step in range(rounds):
        stamp = start + timedelta(minutes=5 * step)
        for worker in range(1, 6):
            temperature = 20.0 + step * 0.02 + worker * 0.1
            rows.append(f"{stamp:%Y-%m-%d %H:%M:%S} {step} {worker} {temperature} 50 100 2.5\n")
    path.write_text("".join(rows), encoding="utf-8")


def test_config_accepts_explicit_small_trial_and_worker_collections() -> None:
    config = small_config()
    assert config.trial_ids == (7,)
    assert config.block_length == 3


def test_local_file_builds_scenarios_and_public_training_context(tmp_path: Path) -> None:
    module = importlib.import_module("brptd.experiments.inputs")
    path = tmp_path / "observations.txt"
    write_ibrl(path)
    records = module.scenarios_from_data(dataset="ibrl", data_path=path, config=small_config())
    assert len(records) == 1
    record = records[0]
    assert (record.fold, record.block, record.trial_id) == (0, 0, 7)
    assert record.base.honest_reports.shape == (3, 5, 4)
    assert record.baseline_context.worker_ids == record.base.worker_ids
    assert record.baseline_context.training_timestamps[-1] < record.baseline_context.timestamps[0]
    assert record.baseline_context.history_timestamps[-1] < record.baseline_context.timestamps[0]
    assert record.baseline_context.parameters["tgtd_group_count"] == 5
    assert record.metadata["source_data_hashes"].keys() == {path.name}


def test_context_never_uses_evaluation_values() -> None:
    module = importlib.import_module("brptd.experiments.inputs")
    times = tuple(datetime(2020, 1, 1) + timedelta(minutes=5 * i) for i in range(20))
    values = np.full((20, 3, 4), (20.0, 50.0, 100.0, 2.5))
    panel = SparsePanel("ibrl", times, ("1", "2", "3"), IBRL_SPEC.features, values, np.ones((20, 3), dtype=bool))
    transform = fit_training_transform(panel, IBRL_SPEC, tuple(range(8)))
    first = module.build_baseline_context(
        panel, transform, training_indices=range(8), evaluation_indices=range(10, 15), fold=0
    )
    changed = values.copy()
    changed[10:] *= 2
    second = module.build_baseline_context(
        replace(panel, values=changed), transform, training_indices=range(8), evaluation_indices=range(10, 15), fold=0
    )
    np.testing.assert_array_equal(first.training_reports, second.training_reports)
    np.testing.assert_array_equal(first.training_synthetic_reports, second.training_synthetic_reports)
    np.testing.assert_array_equal(first.history_reports, second.history_reports)


def test_stock_scenario_carries_calibration_without_reference_labels() -> None:
    from brptd.data.stock import STOCK_DATES, build_stock_scenario

    reports = 10.0 + np.arange(21)[:, None] * 0.1 + np.arange(5)[None, :] * 0.05
    scenario = build_stock_scenario(
        ticker="synthetic",
        split="test",
        trial_id=7,
        index=0,
        dates=STOCK_DATES,
        worker_ids=tuple(f"w{i}" for i in range(5)),
        reports=reports,
        reference=np.full(21, 10.0),
        source_hashes={},
    )
    assert hasattr(scenario, "training_panel"), "Stock 上下文需保留校准观测，不能从评估报告回填训练"
    assert hasattr(scenario, "training_transform")
    np.testing.assert_array_equal(scenario.training_panel.values[:, :, 0], reports[:5])
    assert scenario.training_transform.training_indices == tuple(range(5))


def test_comparison_matrix_builds_context_from_local_training_and_runs_all_schemes(tmp_path: Path) -> None:
    from brptd.experiments.comparison import COMPARISON_SCHEMES, ComparisonConfig, run_comparison_matrix
    from brptd.simulation import AttackParameters

    path = tmp_path / "observations.txt"
    write_ibrl(path)
    config = ComparisonConfig(experiment=small_config(attack_parameters=AttackParameters(fang_maximum_steps=1)))
    result = run_comparison_matrix(dataset="ibrl", data_path=path, output_directory=tmp_path / "output", config=config)
    assert len(result.trial_metrics) == 5 * 8
    assert len(result.round_metrics) == 5 * 8 * 3
    assert {record.scheme for record in result.trial_metrics} == set(COMPARISON_SCHEMES)
    assert {record.attack for record in result.trial_metrics} == {"bias", "drift", "spike", "flip", "fang"}


def test_bmaq_initialization_uses_public_center_without_truth_fallback() -> None:
    from brptd.experiments.runner import run_brptd_trace
    from brptd.simulation import build_base_scenario, derive_trial_seeds

    present = np.ones((3, 5), dtype=bool)
    present[0] = False
    base = build_base_scenario(
        dataset="bmaq",
        worker_ids=tuple(f"w{i}" for i in range(5)),
        truth=np.full((3, 1), 4.0),
        present=present,
        standardized_domains=((-10.0, 10.0),),
        sigma_h=np.array([0.1]),
        seeds=derive_trial_seeds("bmaq", 0, 0, 7),
    )
    trace = run_brptd_trace(
        base=base,
        attack="bias",
        malicious_count=2,
        trial_id=7,
        fold=0,
        block=0,
        bin_count=16,
        center_mix=1.0,
        cold_first_score=True,
    )
    assert trace.initial_reference == pytest.approx([0.0])
    assert trace.bucket_estimates[0] == pytest.approx([0.0])


def test_bmaq_full_panel_keeps_original_station_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from brptd.data import BMAQ_SPEC
    from brptd.experiments import inputs

    stamps = tuple(datetime(2020, 1, 1) + timedelta(hours=i) for i in range(40))
    values = np.full((40, 12, 10), (20.0, 40.0, 5.0, 10.0, 500.0, 20.0, 20.0, 1000.0, 10.0, 1.0))
    present = np.ones((40, 12), dtype=bool)
    present[:5, 0] = False
    values[~present] = np.nan
    names = tuple(f"station{i:02d}" for i in range(12))
    panel = SparsePanel("bmaq", stamps, names, BMAQ_SPEC.features, values, present)
    monkeypatch.setattr(inputs, "_load_panel", lambda *args: (panel, ()))
    records = inputs.scenarios_from_data(dataset="bmaq", data_path=tmp_path, config=small_config())
    assert records[0].base.worker_ids == names
    assert records[0].baseline_context.worker_ids == names


def test_stock_explicit_prefix_keeps_dates_context_and_rounds_aligned(tmp_path: Path) -> None:
    from brptd.experiments.inputs import scenarios_from_data
    from tests.data.test_stock import _archives

    _archives(tmp_path, complete=True)
    config = small_config(stock_worker_count=3, stock_malicious_count=1, stock_split_size=1)
    full = scenarios_from_data(dataset="stock", data_path=tmp_path, config=config)[0]
    prefix = scenarios_from_data(dataset="stock", data_path=tmp_path, config=config, rounds=7)[0]
    assert full.base.round_count == len(full.metadata["evaluation_dates"]) == 16
    assert prefix.base.round_count == len(prefix.metadata["evaluation_dates"]) == 7
    assert prefix.baseline_context.timestamps == full.baseline_context.timestamps[:7]
    np.testing.assert_array_equal(prefix.base.honest_reports, full.base.honest_reports[:7])


def test_default_initialization_preserves_existing_empty_first_round_fallback() -> None:
    from brptd.experiments.runner import run_brptd_trace
    from brptd.simulation import build_base_scenario, derive_trial_seeds

    present = np.ones((3, 5), dtype=bool)
    present[0] = False
    base = build_base_scenario(
        dataset="ibrl",
        worker_ids=tuple(f"w{i}" for i in range(5)),
        truth=np.full((3, 1), 4.0),
        present=present,
        standardized_domains=((-10.0, 10.0),),
        sigma_h=np.array([0.1]),
        seeds=derive_trial_seeds("ibrl", 0, 0, 7),
    )
    trace = run_brptd_trace(base=base, attack="bias", malicious_count=2, trial_id=7, fold=0, block=0, bin_count=16)
    assert trace.initial_reference == pytest.approx(base.truth[0])
    assert trace.bucket_estimates[0] == pytest.approx(base.truth[0])

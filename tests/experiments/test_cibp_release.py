"""用即时合成输入验证 CIBP 的独立发布入口。"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from brptd.baselines.context import BaselineContext
from brptd.experiments import cibp as cibp_module
from brptd.experiments import cibp_comparison as comparison_module
from brptd.experiments.cibp import (
    CIBPConfig,
    CIBPExperimentRun,
    execute_cibp_scenario,
    generate_cibp_proof_samples,
)
from brptd.experiments.cibp_comparison import (
    CIBPComparisonConfig,
    CIBPComparisonExperimentRun,
    execute_cibp_comparison_scenario,
)
from brptd.experiments.runner import ExperimentConfig
from brptd.simulation import BaseScenario, build_base_scenario, build_cibp_scenario, derive_trial_seeds

EXTERNAL_METHODS = ("opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd")


def synthetic_input(dataset: str = "ibrl", round_count: int = 15) -> tuple[BaseScenario, BaselineContext]:
    """每次生成评估场景和严格早于评估的公开训练报告。"""

    truth = np.column_stack((np.linspace(0.0, 1.4, round_count), np.linspace(1.0, 2.4, round_count)))
    base = build_base_scenario(
        dataset=dataset,
        worker_ids=tuple(f"w{index}" for index in range(8)),
        truth=truth,
        present=np.ones((round_count, 8), dtype=np.bool_),
        standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
        sigma_h=np.array([0.08, 0.12]),
        seeds=derive_trial_seeds(dataset, 0, 0, 11),
    )
    training = np.random.default_rng(7).normal(0.0, 0.1, (6, 8, 2))
    start = datetime(2020, 1, 1)
    context = BaselineContext(
        dataset=dataset,
        features=("a", "b"),
        worker_ids=base.worker_ids,
        timestamps=tuple(start + timedelta(hours=index + 6) for index in range(round_count)),
        training_timestamps=tuple(start + timedelta(hours=index) for index in range(6)),
        training_reports=training,
        training_present=np.ones((6, 8), dtype=np.bool_),
        training_synthetic_reports=training,
        raw_center=np.zeros(2),
        raw_scale=np.ones(2),
        standardized_domains=base.standardized_domains,
        seed=7,
        parameters={"tgtd_group_count": 2},
    )
    return base, context


@pytest.mark.parametrize("dataset", ("ibrl", "bmaq", "stock"))
def test_all_seven_baselines_run_from_shared_generated_reports(dataset: str) -> None:
    base, context = synthetic_input(dataset)
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    before = scenario.reports.tobytes()

    result = execute_cibp_comparison_scenario(
        scenario=scenario,
        nominal_malicious_ratio=0.25,
        trial_id=11,
        fold=0,
        block=0,
        baseline_context=context,
    )

    assert tuple(row.baseline for row in result.baseline_paired_metrics) == EXTERNAL_METHODS
    assert len(result.round_metrics) == 150
    assert len(result.trial_metrics) == 10
    assert scenario.reports.tobytes() == before
    assert result.input_audit.checked_schemes[-7:] == EXTERNAL_METHODS
    assert all(np.isfinite(row.cumulative_crse) for row in result.trial_metrics)


def test_initial_reference_is_shared_by_three_mechanisms() -> None:
    base, _context = synthetic_input("stock")
    scenario = build_cibp_scenario(base, "cibp_spike", 2)
    reference = np.array([0.2, 0.3])

    result = execute_cibp_scenario(
        scenario=scenario,
        nominal_malicious_ratio=0.25,
        trial_id=11,
        fold=0,
        block=0,
        initial_reference_override=reference,
    )

    for trace in result.traces:
        np.testing.assert_array_equal(trace.initial_reference, reference)
    assert not reference.flags.writeable or np.array_equal(reference, [0.2, 0.3])


@pytest.mark.parametrize("center_mix,cold_first_score", ((float("nan"), False), (0.0, "yes")))
def test_initialization_rejects_invalid_policy(center_mix: Any, cold_first_score: Any) -> None:
    base, _context = synthetic_input("bmaq")
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    with pytest.raises((ValueError, TypeError)):
        execute_cibp_scenario(
            scenario=scenario,
            nominal_malicious_ratio=0.25,
            trial_id=11,
            fold=0,
            block=0,
            center_mix=center_mix,
            cold_first_score=cold_first_score,
        )


def test_bmaq_center_and_first_score_policy_reaches_all_arms() -> None:
    base, _context = synthetic_input("bmaq")
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    plain = execute_cibp_scenario(
        scenario=scenario, nominal_malicious_ratio=0.25, trial_id=11, fold=0, block=0, center_mix=1.0
    )
    initialized = execute_cibp_scenario(
        scenario=scenario,
        nominal_malicious_ratio=0.25,
        trial_id=11,
        fold=0,
        block=0,
        center_mix=1.0,
        cold_first_score=True,
    )
    for standard, first_score in zip(plain.traces, initialized.traces, strict=True):
        np.testing.assert_array_equal(first_score.initial_reference, np.zeros(2))
        assert not np.array_equal(standard.weights[0], first_score.weights[0])
        assert len(first_score.history_snapshots[0]) == 1


def test_default_empty_first_round_preserves_source_initial_reference() -> None:
    base, _context = synthetic_input("bmaq")
    present = np.array(base.present, copy=True)
    present[0] = False
    reports = np.array(base.honest_reports, copy=True)
    epsilon = np.array(base.honest_epsilon, copy=True)
    reports[~present] = np.nan
    epsilon[~present] = np.nan
    base = dataclasses.replace(base, present=present, honest_reports=reports, honest_epsilon=epsilon)
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    run = execute_cibp_scenario(scenario=scenario, nominal_malicious_ratio=0.25, trial_id=11, fold=0, block=0)

    for trace in run.traces:
        np.testing.assert_array_equal(trace.initial_reference, base.truth[0])
        np.testing.assert_array_equal(trace.estimates[0], base.truth[0])


@pytest.mark.parametrize("bin_count", (512, 8192))
def test_real_proof_samples_accept_explicit_trial_ratio_and_bin_count(bin_count: int) -> None:
    base, _context = synthetic_input()
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    run = execute_cibp_scenario(
        scenario=scenario, nominal_malicious_ratio=0.25, trial_id=11, fold=0, block=0, bin_count=bin_count
    )
    samples = generate_cibp_proof_samples(
        scenario=scenario, run=run, trial_id=11, nominal_malicious_ratio=0.25, bin_count=bin_count
    )
    assert tuple((sample.sample_type, sample.proof_on_status, sample.proof_off_status) for sample in samples) == (
        ("honest_positive", "accepted", "accepted"),
        ("forged_binding_negative", "rejected", "accepted"),
        ("consistent_poison_positive", "accepted", "accepted"),
    )
    assert samples[1].ciphertext_digest != samples[1].external_ciphertext_digest
    assert all(sample.trial_id == 11 and sample.nominal_malicious_ratio == 0.25 for sample in samples)


def test_real_proof_sampling_uses_available_burst_report_after_missing_round() -> None:
    base, _context = synthetic_input()
    present = np.array(base.present, copy=True)
    present[5, base.malicious_mask(2)] = False
    reports = np.array(base.honest_reports, copy=True)
    epsilon = np.array(base.honest_epsilon, copy=True)
    reports[~present] = np.nan
    epsilon[~present] = np.nan
    base = dataclasses.replace(base, present=present, honest_reports=reports, honest_epsilon=epsilon)
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    run = execute_cibp_scenario(scenario=scenario, nominal_malicious_ratio=0.25, trial_id=11, fold=0, block=0)

    samples = generate_cibp_proof_samples(scenario=scenario, run=run, trial_id=11, nominal_malicious_ratio=0.25)

    assert samples[1].round_number > 6
    assert samples[1].proof_on_status == "rejected"
    assert samples[2].round_number == samples[1].round_number


@pytest.mark.parametrize("compare", (False, True))
def test_matrix_uses_only_supplied_inputs_and_writes_generic_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compare: bool
) -> None:
    base, context = synthetic_input()
    config = CIBPConfig(
        experiment=ExperimentConfig(proof_mode="contract", bootstrap_resamples=10),
        nominal_malicious_ratios=(0.25,),
    )
    record = SimpleNamespace(
        base=base,
        fold=0,
        block=0,
        trial_id=11,
        metadata={"dataset": base.dataset, "source_data_hashes": {}},
        baseline_context=context,
        initial_reference=None,
    )
    module = comparison_module if compare else cibp_module
    monkeypatch.setattr(module, "scenarios_from_data", lambda **_kwargs: (record,), raising=False)
    supplied = tmp_path / "input"
    supplied.mkdir()
    output = tmp_path / "output"

    result: CIBPExperimentRun | CIBPComparisonExperimentRun
    if compare:
        result = comparison_module.run_cibp_comparison_matrix(
            dataset="ibrl", data_path=supplied, output_directory=output, config=CIBPComparisonConfig(cibp=config)
        )
    else:
        result = cibp_module.run_cibp_matrix(dataset="ibrl", data_path=supplied, output_directory=output, config=config)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["record_counts"]["trial_metrics"] == len(result.trial_metrics)
    assert all(path.suffix in (".csv", ".json") for path in output.iterdir())
    assert not (output / "paper_table.csv").exists()
    assert "paper_table" not in {field.name for field in dataclasses.fields(result)}
    assert {path.name for path in tmp_path.iterdir()} == {"input", "output"}


@pytest.mark.parametrize("compare", (False, True))
def test_local_generated_file_runs_without_existing_results(tmp_path: Path, compare: bool) -> None:
    start = datetime(2020, 1, 1)
    rows = []
    for step in range(80):
        stamp = start + timedelta(minutes=5 * step)
        for worker in range(1, 6):
            temperature = 20.0 + step * 0.02 + worker * 0.1
            rows.append(f"{stamp:%Y-%m-%d %H:%M:%S} {step} {worker} {temperature} 50 100 2.5\n")
    source = tmp_path / "observations.txt"
    source.write_text("".join(rows), encoding="utf-8")
    config = CIBPConfig(
        experiment=ExperimentConfig(
            trial_ids=(7,),
            outer_starts=(0.5,),
            outer_fraction=0.4,
            embargo_rounds=2,
            blocks_per_fold=1,
            block_length=15,
            ibrl_worker_count=5,
            ibrl_malicious_count=2,
            proof_mode="contract",
            bootstrap_resamples=2,
        ),
        nominal_malicious_ratios=(0.3,),
    )
    result: CIBPExperimentRun | CIBPComparisonExperimentRun
    if compare:
        result = comparison_module.run_cibp_comparison_matrix(
            dataset="ibrl", data_path=source, output_directory=tmp_path / "output", config=CIBPComparisonConfig(config)
        )
    else:
        result = cibp_module.run_cibp_matrix(
            dataset="ibrl", data_path=source, output_directory=tmp_path / "output", config=config
        )
    assert len(result.trial_metrics) == 2 * (10 if compare else 3)
    assert {record.trial_id for record in result.trial_metrics} == {7}
    manifest = json.loads((result.output_directory / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["source_data_hashes"]) == {source.name}
    assert {path.name for path in tmp_path.iterdir()} == {"observations.txt", "output"}


def test_stock_sixteenth_round_contributes_to_every_method_and_burst_summary() -> None:
    base, context = synthetic_input("stock", round_count=16)
    scenario = build_cibp_scenario(base, "cibp_bias", 2)
    result = execute_cibp_comparison_scenario(
        scenario=scenario, nominal_malicious_ratio=0.25, trial_id=11, fold=0, block=0, baseline_context=context
    )

    assert len(result.round_metrics) == 16 * 10
    for trial in result.trial_metrics:
        rows = [row for row in result.round_metrics if row.scheme == trial.scheme]
        burst = [row for row in rows if row.phase == "burst"]
        assert len(rows) == 16
        assert len(burst) == 11
        assert rows[-1].round_number == 16
        assert trial.cumulative_crse == pytest.approx(np.sqrt(sum(row.round_squared_error for row in rows)))
        assert trial.burst_crse == pytest.approx(np.sqrt(sum(row.round_squared_error for row in burst)))
        shares = [row.malicious_weight_share for row in burst if row.malicious_weight_share is not None]
        assert trial.uncalculable_weight_share_count == 11 - len(shares)
        if shares:
            assert trial.mean_burst_malicious_weight_share == pytest.approx(np.mean(shares))


@pytest.mark.parametrize("compare", (False, True))
def test_stock_matrix_requests_and_preserves_complete_sixteen_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compare: bool
) -> None:
    base, context = synthetic_input("stock", round_count=16)
    dates = [stamp.isoformat() for stamp in context.timestamps]
    record = SimpleNamespace(
        base=base,
        fold=0,
        block=0,
        trial_id=11,
        metadata={"dataset": "stock", "source_data_hashes": {}, "evaluation_dates": dates},
        baseline_context=context,
        initial_reference=np.zeros(base.dimension),
    )

    def complete_input(**options: Any) -> tuple[SimpleNamespace, ...]:
        assert options["rounds"] is None, "Stock 应使用完整评估日期"
        return (record,)

    module = comparison_module if compare else cibp_module
    monkeypatch.setattr(module, "scenarios_from_data", complete_input)
    config = CIBPConfig(
        experiment=ExperimentConfig(proof_mode="contract", bootstrap_resamples=2),
        nominal_malicious_ratios=(0.25,),
    )
    result: CIBPExperimentRun | CIBPComparisonExperimentRun
    if compare:
        result = comparison_module.run_cibp_comparison_matrix(
            dataset="stock",
            data_path=tmp_path,
            output_directory=tmp_path / "output",
            config=CIBPComparisonConfig(config),
        )
    else:
        result = cibp_module.run_cibp_matrix(
            dataset="stock", data_path=tmp_path, output_directory=tmp_path / "output", config=config
        )

    assert len(result.round_metrics) == 2 * (10 if compare else 3) * 16
    manifest = json.loads((result.output_directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["record_counts"]["round_metrics"] == len(result.round_metrics)
    for source in manifest["scenarios"]:
        assert source["round_count"] == 16
        assert source["evaluation_dates"] == dates

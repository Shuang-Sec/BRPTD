"""完整八方案选择、同一攻击报告复用及确定性输出回归。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import brptd.experiments.comparison as comparison
from brptd.baselines import BASELINE_NAMES, BaselineContext, BaselineTrace, run_baseline
from brptd.baselines.contracts import BoolArray, FloatArray
from brptd.experiments.comparison import COMPARISON_SCHEMES, ComparisonConfig
from brptd.experiments.runner import ExperimentError, run_brptd_trace
from brptd.simulation import ATTACKS, AttackParameters
from tests.experiments.test_comparison import _context, _scenario
from tests.experiments.test_public_inputs import small_config, write_ibrl


def test_default_registry_and_selection_order() -> None:
    assert COMPARISON_SCHEMES == ("brptd", "opttf", "tdadp", "eptd", "blind", "rctd", "tgtd", "iptd")
    assert ComparisonConfig().experiment.attacks == ATTACKS
    selected = ("tgtd", "brptd", "iptd")
    assert ComparisonConfig(schemes=selected).as_manifest_fragment()["schemes"] == list(selected)


@pytest.mark.parametrize("schemes", ((), ("opttf",), ("brptd", "brptd"), ("brptd", "missing")))
def test_invalid_selection_is_rejected(schemes: tuple[str, ...]) -> None:
    with pytest.raises(ExperimentError):
        ComparisonConfig(schemes=schemes)


def test_scenario_runs_only_selected_baselines_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    requested = []

    def selected_only(name: str, reports: FloatArray, present: BoolArray, initial: FloatArray) -> BaselineTrace:
        requested.append(name)
        return run_baseline(name, reports, present, initial)

    monkeypatch.setattr(comparison, "run_baseline", selected_only)
    result = comparison.execute_comparison_scenario(
        base=_scenario(),
        attack="bias",
        malicious_count=2,
        trial_id=202600,
        fold=0,
        block=0,
        bin_count=8,
        schemes=("iptd", "blind", "brptd"),
    )
    assert requested == ["iptd", "blind"]
    assert tuple(record.scheme for record in result.trial_metrics) == ("iptd", "blind", "brptd")


def test_tgtd_missing_context_fails_before_attack_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(**kwargs: Any) -> None:
        pytest.fail("缺少 TGTD 上下文时不能开始生成攻击")

    monkeypatch.setattr(comparison, "run_brptd_trace", unexpected)
    with pytest.raises(ExperimentError, match="baseline_context"):
        comparison.execute_comparison_scenario(
            base=_scenario(), attack="bias", malicious_count=2, trial_id=7, fold=0, block=0, schemes=("brptd", "tgtd")
        )


@pytest.mark.parametrize("attack", ATTACKS)
def test_all_baselines_receive_one_shared_attack_realization(attack: str, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _scenario()
    original = run_brptd_trace
    traces = []
    received: dict[str, FloatArray] = {}

    def record_trace(**kwargs: Any) -> Any:
        trace = original(**kwargs)
        traces.append(trace)
        return trace

    def record_baseline(
        name: str,
        reports: FloatArray,
        present: BoolArray,
        initial: FloatArray,
        *,
        context: BaselineContext | None = None,
    ) -> BaselineTrace:
        received[name] = reports.copy()
        return run_baseline(name, reports, present, initial, context=context)

    monkeypatch.setattr(comparison, "run_brptd_trace", record_trace)
    monkeypatch.setattr(comparison, "run_baseline", record_baseline)
    result = comparison.execute_comparison_scenario(
        base=base,
        attack=attack,
        malicious_count=2,
        trial_id=202600,
        fold=0,
        block=0,
        bin_count=16,
        attack_parameters=AttackParameters(fang_maximum_steps=1),
        baseline_context=_context(base),
    )
    assert len(traces) == 1
    assert tuple(received) == BASELINE_NAMES
    for reports in received.values():
        np.testing.assert_array_equal(reports, traces[0].reports)
    assert len(result.trial_metrics) == 8


def test_comparison_matrix_serial_and_parallel_outputs_match(tmp_path: Path) -> None:
    path = tmp_path / "observations.txt"
    write_ibrl(path)
    experiment = small_config(attacks=("bias", "spike"), trial_ids=(7, 8), blocks_per_fold=2)
    first, second = tmp_path / "serial", tmp_path / "parallel"
    comparison.run_comparison_matrix(
        dataset="ibrl", data_path=path, output_directory=first, config=ComparisonConfig(experiment=experiment)
    )
    comparison.run_comparison_matrix(
        dataset="ibrl",
        data_path=path,
        output_directory=second,
        config=ComparisonConfig(experiment=replace(experiment, parallelism=2)),
    )
    for name in ("round_metrics.csv", "trial_metrics.csv", "summary.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    left = json.loads((first / "manifest.json").read_text())
    right = json.loads((second / "manifest.json").read_text())
    right["config"]["experiment"]["parallelism"] = 1
    assert left == right


def test_matrix_rejects_no_input_scenarios(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(comparison, "scenarios_from_data", lambda **kwargs: ())
    with pytest.raises(ExperimentError, match="场景"):
        comparison.run_comparison_matrix(
            dataset="ibrl", data_path=tmp_path, output_directory=tmp_path, config=ComparisonConfig()
        )

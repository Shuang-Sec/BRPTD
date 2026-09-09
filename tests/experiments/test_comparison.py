"""外部基线对比运行器的制品和指标测试。"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brptd.baselines import BaselineContext
from brptd.experiments import run_comparison_matrix
from brptd.experiments.comparison import (
    COMPARISON_SCHEMES,
    ComparisonConfig,
    _publish_comparison_run,
    execute_comparison_scenario,
)
from brptd.experiments.runner import ExperimentConfig
from brptd.simulation import BaseScenario, build_base_scenario, derive_trial_seeds


def _scenario(dataset: str = "ibrl") -> BaseScenario:
    truth = np.column_stack((np.linspace(0.0, 1.4, 15), np.linspace(1.0, 2.4, 15)))
    return build_base_scenario(
        dataset=dataset,
        worker_ids=("w0", "w1", "w2", "w3", "w4"),
        truth=truth,
        present=np.ones((15, 5), dtype=bool),
        standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
        sigma_h=np.array([0.1, 0.1]),
        seeds=derive_trial_seeds(dataset, 0, 0, 202600),
    )


def _context(base: BaseScenario) -> BaselineContext:
    """用独立训练期观测构造算法上下文。"""
    start = datetime(2020, 1, 1)
    training = np.ones((2, base.worker_count, base.dimension))
    return BaselineContext(
        dataset=base.dataset,
        features=tuple(f"feature{index}" for index in range(base.dimension)),
        worker_ids=base.worker_ids,
        timestamps=tuple(start + timedelta(hours=index + 3) for index in range(base.round_count)),
        training_timestamps=(start, start + timedelta(hours=1)),
        training_reports=training,
        training_present=np.ones(training.shape[:2], dtype=np.bool_),
        training_synthetic_reports=training,
        raw_center=np.zeros(base.dimension),
        raw_scale=np.ones(base.dimension),
        standardized_domains=base.standardized_domains,
        seed=7,
        parameters={"tgtd_group_count": 3},
    )


class ComparisonRunnerTests(unittest.TestCase):
    """验证所有方案在一份攻击报告上产生可审计结果。"""

    def test_comparison_matrix_is_exposed_from_experiments_package(self) -> None:
        self.assertTrue(callable(run_comparison_matrix))

    def test_comparison_runs_brptd_and_seven_baselines(self) -> None:
        result = execute_comparison_scenario(
            base=_scenario(),
            attack="bias",
            malicious_count=2,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8,
            baseline_context=_context(_scenario()),
        )

        self.assertEqual(set(COMPARISON_SCHEMES), {record.scheme for record in result.trial_metrics})
        self.assertEqual(8, len(result.trial_metrics))
        self.assertEqual(120, len(result.round_metrics))
        for scheme in COMPARISON_SCHEMES:
            values = tuple(record.cumulative_crse for record in result.round_metrics if record.scheme == scheme)
            self.assertEqual(tuple(sorted(values)), values)
        brptd_rates = {record.proof_acceptance_rate for record in result.round_metrics if record.scheme == "brptd"}
        baseline_rates = {record.proof_acceptance_rate for record in result.round_metrics if record.scheme != "brptd"}
        self.assertEqual({1.0}, brptd_rates)
        self.assertEqual({None}, baseline_rates)

    def test_publish_comparison_writes_only_json_and_csv(self) -> None:
        config = ComparisonConfig(experiment=ExperimentConfig(bootstrap_resamples=10))
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            result = _publish_comparison_run(
                output_directory=output_directory,
                config=config,
                round_records=(),
                trial_records=(),
                proof_failures=(),
                scenario_manifest=(),
            )

            self.assertEqual(output_directory, result.output_directory)
            self.assertEqual(
                {"manifest.json", "round_metrics.csv", "summary.csv", "trial_metrics.csv"},
                {path.name for path in output_directory.iterdir()},
            )


if __name__ == "__main__":
    unittest.main()

"""核心实验运行器的可恢复记录与证明模式契约测试。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import brptd.experiments.runner as runner_module
from brptd.experiments import execute_attack_scenario, run_attack_matrix, run_brptd_trace
from brptd.experiments.runner import (
    ExperimentConfig,
    ExperimentError,
    _publish_run,
)
from brptd.metrics import TrialMetrics
from brptd.robustness import PPCHConfig
from brptd.simulation import BaseScenario, build_base_scenario, derive_trial_seeds


def _scenario(
    dataset: str = "ibrl",
    worker_count: int = 5,
    trial_id: int = 202600,
    fold: int = 0,
    block: int = 0,
) -> BaseScenario:
    truth = np.column_stack((np.linspace(0.0, 1.4, 15), np.linspace(1.0, 2.4, 15)))
    return build_base_scenario(
        dataset=dataset,
        worker_ids=tuple(f"w{index}" for index in range(worker_count)),
        truth=truth,
        present=np.ones((15, worker_count), dtype=bool),
        standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
        sigma_h=np.array([0.1, 0.1]),
        seeds=derive_trial_seeds(dataset, fold, block, trial_id),
    )


def _scale_sensitive_scenario() -> BaseScenario:
    worker_count = 10
    truth = np.zeros((15, 4), dtype=np.float64)
    return build_base_scenario(
        dataset="ibrl",
        worker_ids=tuple(f"w{index}" for index in range(worker_count)),
        truth=truth,
        present=np.ones((15, worker_count), dtype=bool),
        standardized_domains=((-10.0, 10.0),) * 4,
        sigma_h=np.full(4, 0.1, dtype=np.float64),
        seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
    )


class ExperimentRunnerTests(unittest.TestCase):
    def test_ordered_parallel_map_preserves_input_order(self) -> None:
        results = runner_module._ordered_parallel_map(abs, (-3, -1, -2), parallelism=2)

        self.assertEqual((3, 1, 2), tuple(results))

    def test_dataset_protocol_profiles_are_resolved_and_manifested(self) -> None:
        default = PPCHConfig(minimum_scale=0.5)
        ibrl = PPCHConfig(beta=1.25, cook_k=4.5, minimum_scale=0.35)
        config = ExperimentConfig(
            ppch_config=default,
            dataset_ppch_configs=(("ibrl", ibrl),),
        )

        self.assertEqual(ibrl, config.ppch_config_for("ibrl"))
        self.assertEqual(default, config.ppch_config_for("bmaq"))
        manifest = config.as_manifest_fragment()
        self.assertEqual(0.5, manifest["protocol"]["minimum_scale"])
        self.assertEqual(0.35, manifest["protocol_by_dataset"]["ibrl"]["minimum_scale"])
        self.assertEqual(0.5, manifest["protocol_by_dataset"]["bmaq"]["minimum_scale"])

        with self.assertRaises(ExperimentError):
            config.ppch_config_for("unknown")

    def test_dataset_protocol_profiles_reject_unknown_duplicate_or_invalid_entries(self) -> None:
        profile = PPCHConfig(minimum_scale=0.35)
        invalid_cases = (
            (("unknown", profile),),
            (("ibrl", profile), ("ibrl", profile)),
            (("ibrl", object()),),
        )

        for profiles in invalid_cases:
            with self.subTest(profiles=profiles), self.assertRaises((ExperimentError, TypeError)):
                ExperimentConfig(dataset_ppch_configs=profiles)  # type: ignore[arg-type]

    def test_brptd_trace_exposes_reports_and_bucket_estimates(self) -> None:
        trace = run_brptd_trace(
            base=_scenario(),
            attack="bias",
            malicious_count=2,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8,
        )

        self.assertEqual((15, 5, 2), trace.reports.shape)
        self.assertEqual((15, 2), trace.bucket_estimates.shape)
        self.assertEqual(15, len(trace.bucket_weights))

    def test_brptd_trace_uses_explicit_ppch_config(self) -> None:
        base = _scale_sensitive_scenario()
        tuned = run_brptd_trace(
            base=base,
            attack="bias",
            malicious_count=3,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8192,
            ppch_config=PPCHConfig(minimum_scale=0.5),
        )
        loose = run_brptd_trace(
            base=base,
            attack="bias",
            malicious_count=3,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8192,
            ppch_config=PPCHConfig(minimum_scale=1.5),
        )

        self.assertFalse(np.allclose(tuned.bucket_estimates, loose.bucket_estimates))

    def test_publish_run_writes_only_data_artifacts(self) -> None:
        record = TrialMetrics(
            dataset="ibrl",
            attack="bias",
            trial_id=202600,
            fold=0,
            block=0,
            nominal_malicious_ratio=0.3,
            actual_malicious_ratio=0.3,
            proof_mode="contract",
            exact_crse=1.0,
            bucket_crse=1.1,
            crse_ratio=1.1,
            mean_spearman=1.0,
            malicious_weight_share=0.1,
            proof_acceptance_rate=1.0,
            invalid_round_rate=0.0,
            uncalculable_spearman_count=0,
            uncalculable_ratio_count=0,
        )
        with TemporaryDirectory() as temporary_directory:
            _publish_run(
                output_directory=Path(temporary_directory),
                config=ExperimentConfig(bootstrap_resamples=10),
                round_records=(),
                trial_records=(record,),
                proof_failures=(),
                scenario_manifest=(),
            )
            self.assertEqual(
                {"manifest.json", "round_metrics.csv", "summary.csv", "trial_metrics.csv"},
                {path.name for path in Path(temporary_directory).iterdir()},
            )

    def test_manifest_records_effective_ppch_config(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            _publish_run(
                output_directory=output_directory,
                config=ExperimentConfig(
                    bootstrap_resamples=10,
                    ppch_config=PPCHConfig(minimum_scale=0.5),
                ),
                round_records=(),
                trial_records=(),
                proof_failures=(),
                scenario_manifest=(),
            )

            manifest = json.loads((output_directory / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(0.5, manifest["config"]["protocol"]["minimum_scale"])

    def test_contract_mode_creates_fifteen_round_records_and_one_trial_record(self) -> None:
        result = execute_attack_scenario(
            base=_scenario(),
            attack="bias",
            malicious_count=2,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8,
        )
        self.assertEqual(15, len(result.round_metrics))
        self.assertEqual(1, len(result.trial_metrics))
        self.assertEqual("contract", result.trial_metrics[0].proof_mode)
        self.assertTrue(all(record.proof_acceptance_rate == 1.0 for record in result.round_metrics))

    def test_fang_runs_without_attack_label_in_aggregation_api(self) -> None:
        result = execute_attack_scenario(
            base=_scenario(),
            attack="fang",
            malicious_count=2,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=16,
        )
        self.assertEqual(15, len(result.round_metrics))
        self.assertEqual(1, len(result.trial_metrics))


if __name__ == "__main__":
    unittest.main()


def test_attack_matrix_serial_and_parallel_publications_are_byte_identical(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.experiments.test_public_inputs import small_config, write_ibrl

    path = tmp_path / "observations.txt"
    write_ibrl(path)
    config = small_config(attacks=("bias", "spike"), trial_ids=(7, 8), blocks_per_fold=2)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    run_attack_matrix(dataset="ibrl", data_path=path, output_directory=serial, config=config)
    run_attack_matrix(dataset="ibrl", data_path=path, output_directory=parallel, config=replace(config, parallelism=2))
    for name in ("round_metrics.csv", "trial_metrics.csv", "summary.csv"):
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()
    first = json.loads((serial / "manifest.json").read_text())
    second = json.loads((parallel / "manifest.json").read_text())
    second["config"]["parallelism"] = 1
    assert first == second

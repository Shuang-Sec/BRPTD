"""CIBP 三机制分支、累计指标和配对公式测试。"""

from __future__ import annotations

import dataclasses
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from brptd.experiments.cibp import (
    CIBP_ARMS,
    CIBPConfig,
    CIBPProofSource,
    CIBPTrialMetrics,
    _CIBPTrialTask,
    _execute_cibp_trial,
    build_paired_metrics,
    collect_cibp_source_hashes,
    execute_cibp_scenario,
    generate_cibp_proof_samples,
    representative_cibp_proof_samples,
    summarize_cibp_metrics,
    verification_gain,
    weight_separation_auc,
)
from brptd.experiments.runner import ExperimentConfig, ExperimentError, _ordered_parallel_map
from brptd.simulation import BaseScenario, build_base_scenario, build_cibp_scenario, derive_trial_seeds


def _base(worker_count: int = 8) -> BaseScenario:
    rounds = 15
    truth = np.column_stack((np.linspace(0.0, 1.4, rounds), np.linspace(1.0, 2.4, rounds)))
    present = np.ones((rounds, worker_count), dtype=np.bool_)
    present[9, worker_count - 1] = False
    return build_base_scenario(
        dataset="ibrl",
        worker_ids=tuple(f"w{index}" for index in range(worker_count)),
        truth=truth,
        present=present,
        standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
        sigma_h=np.array([0.08, 0.12]),
        seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
    )


class CIBPMetricsTests(unittest.TestCase):
    def test_weight_separation_auc_counts_ties_as_half(self) -> None:
        weights = np.array([0.4, 0.2, 0.2, 0.1])
        malicious = np.array([False, False, True, True])

        self.assertEqual(0.875, weight_separation_auc(weights, malicious, np.ones(4, dtype=bool)))
        self.assertIsNone(weight_separation_auc(weights, np.ones(4, dtype=bool), np.ones(4, dtype=bool)))

    def test_verification_gain_is_unclipped_and_handles_zero_denominator(self) -> None:
        self.assertEqual(0.75, verification_gain(4.0, 1.0))
        self.assertEqual(-0.5, verification_gain(2.0, 3.0))
        self.assertIsNone(verification_gain(0.0, 0.0))


class CIBPExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base()
        self.scenario = build_cibp_scenario(self.base, "cibp_bias", 3)
        self.execution = execute_cibp_scenario(
            scenario=self.scenario,
            nominal_malicious_ratio=0.3,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
            bin_count=8192,
        )

    def test_all_arms_share_camouflage_state_and_burst_measurements(self) -> None:
        self.assertEqual(CIBP_ARMS, tuple(trace.arm for trace in self.execution.traces))
        first = self.execution.traces[0]
        for trace in self.execution.traces[1:]:
            self.assertEqual(first.reports.tobytes(), trace.reports.tobytes())
            self.assertEqual(first.estimates[:5].tobytes(), trace.estimates[:5].tobytes())
            for round_index in range(5):
                self.assertEqual(first.weights[round_index].tobytes(), trace.weights[round_index].tobytes())
                self.assertEqual(
                    first.claimed_labels[round_index].tobytes(),
                    trace.claimed_labels[round_index].tobytes(),
                )
                self.assertEqual(
                    first.verified[round_index].tobytes(),
                    trace.verified[round_index].tobytes(),
                )

    def test_effective_forgery_is_rejected_on_and_accepted_off(self) -> None:
        on_forged = self.execution.trace_for("proof_on_forged")
        off_forged = self.execution.trace_for("proof_off_forged")
        consistent = self.execution.trace_for("proof_on_consistent")
        active = on_forged.effective_forgery[5]

        self.assertTrue(np.any(active))
        self.assertTrue(np.all(on_forged.claimed_labels[5][active] < on_forged.true_labels[5][active]))
        self.assertTrue(np.all(~on_forged.verified[5][active]))
        self.assertTrue(np.all(off_forged.verified[5][active]))
        self.assertTrue(np.all(consistent.verified[5][active]))
        self.assertTrue(np.all(on_forged.weights[5][active] == 0.0))

    def test_rejected_reports_advance_zero_history_contributions(self) -> None:
        trace = self.execution.trace_for("proof_on_forged")
        active = trace.effective_forgery[5]
        latest_slot = trace.history_snapshots[5][-1]

        self.assertTrue(all(latest_slot[index] == 0.0 for index in np.flatnonzero(active)))

    def test_round_and_trial_metrics_use_monotone_cumulative_crse(self) -> None:
        self.assertEqual(45, len(self.execution.round_metrics))
        self.assertEqual(3, len(self.execution.trial_metrics))
        for arm in CIBP_ARMS:
            rows = [record for record in self.execution.round_metrics if record.arm == arm]
            cumulative = np.asarray([record.cumulative_crse for record in rows])
            burst = np.asarray([record.burst_crse for record in rows])
            self.assertTrue(np.all(np.diff(cumulative) >= 0.0))
            self.assertTrue(np.all(burst[:5] == 0.0))
            self.assertTrue(np.all(np.diff(burst) >= 0.0))
            self.assertTrue(np.all(np.asarray([record.round_squared_error for record in rows]) >= 0.0))
            trial = next(record for record in self.execution.trial_metrics if record.arm == arm)
            self.assertEqual(cumulative[-1], trial.cumulative_crse)
            self.assertEqual(burst[-1], trial.burst_crse)

    def test_honest_reports_are_never_rejected_by_contract_layer(self) -> None:
        honest = ~self.scenario.malicious_mask
        for trace in self.execution.traces:
            for round_index, verified in enumerate(trace.verified):
                present_honest = honest & self.base.present[round_index]
                self.assertTrue(np.all(verified[present_honest]))

    def test_full_mode_runs_real_proof_for_every_present_report_in_proof_on_arms(self) -> None:
        def sample(**arguments: object) -> object:
            rejected = arguments["witness_kind"] == "cover_measurement"
            return SimpleNamespace(
                proof_on_status="rejected" if rejected else "accepted",
                proof_label=arguments["claimed_label"],
                failure_reason="ciphertext binding mismatch" if rejected else None,
            )

        with patch("brptd.experiments.cibp._generate_proof_sample", side_effect=sample) as generator:
            run = execute_cibp_scenario(
                scenario=self.scenario,
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
                proof_mode="full",
            )

        self.assertEqual(2 * int(np.count_nonzero(self.base.present)), generator.call_count)
        self.assertTrue(np.all(~run.trace_for("proof_on_forged").verified[5][self.scenario.malicious_mask]))
        self.assertTrue(np.all(run.trace_for("proof_off_forged").verified[5][self.scenario.malicious_mask]))

    def test_paired_verification_keeps_the_declaration_fixed(self) -> None:
        error = {"proof_off_forged": 4.0, "proof_on_forged": 1.0, "proof_on_consistent": 3.0}
        trials = tuple(dataclasses.replace(t, burst_crse=error[t.arm]) for t in self.execution.trial_metrics)
        record = build_paired_metrics(trials)[0]
        self.assertEqual(record.verification_gain, 0.25)
        self.assertEqual(record.as_record()["paired_verification_gain"], 0.75)

    def test_paired_record_uses_worst_evaluated_verification_on_outcome(self) -> None:
        paired = build_paired_metrics(self.execution.trial_metrics)

        self.assertEqual(1, len(paired))
        record = paired[0]
        expected_worst = max(record.proof_on_forged_burst_crse, record.proof_on_consistent_burst_crse)
        self.assertEqual(expected_worst, record.proof_on_worst_burst_crse)
        self.assertEqual(
            verification_gain(record.proof_off_forged_burst_crse, expected_worst),
            record.verification_gain,
        )

    @unittest.skipUnless(
        importlib.util.find_spec("brptd_ristretto_backend") is not None,
        "需要先构建 Ristretto255 扩展",
    )
    def test_real_samples_bind_external_ciphertexts_and_meet_hard_acceptance_contract(self) -> None:
        samples = generate_cibp_proof_samples(
            scenario=self.scenario,
            run=self.execution,
            trial_id=202600,
            nominal_malicious_ratio=0.3,
        )

        self.assertEqual(3, len(samples))
        honest, forged, consistent = samples
        self.assertEqual(("accepted", "accepted"), (honest.proof_on_status, honest.proof_off_status))
        self.assertEqual(("rejected", "accepted"), (forged.proof_on_status, forged.proof_off_status))
        self.assertEqual("ciphertext binding mismatch", forged.failure_reason)
        self.assertEqual(forged.claimed_label, forged.proof_label)
        self.assertLess(forged.claimed_label, forged.true_label)
        self.assertNotEqual(forged.ciphertext_digest, forged.external_ciphertext_digest)
        self.assertIsInstance(forged.key_seed, int)
        self.assertIsInstance(forged.witness_encryption_seed, int)
        self.assertIsInstance(forged.external_encryption_seed, int)
        self.assertIsInstance(forged.proof_seed, int)
        self.assertEqual(
            ("accepted", "accepted"),
            (consistent.proof_on_status, consistent.proof_off_status),
        )
        self.assertEqual(consistent.ciphertext_digest, consistent.external_ciphertext_digest)


class CIBPConfigTests(unittest.TestCase):
    def test_default_config_locks_protocol_matrix(self) -> None:
        config = CIBPConfig(experiment=ExperimentConfig(proof_mode="contract"))

        self.assertEqual(("cibp_bias", "cibp_spike"), config.payloads)
        self.assertEqual(CIBP_ARMS, config.arms)
        self.assertEqual((0.1, 0.2, 0.3, 0.4, 0.5), config.nominal_malicious_ratios)
        self.assertEqual((5, 10, 15, 20, 25), config.malicious_counts("ibrl", 50))
        self.assertEqual((1, 2, 4, 5, 6), config.malicious_counts("bmaq", 12))

    def test_config_accepts_explicit_ratios_and_bin_count(self) -> None:
        config = CIBPConfig(
            experiment=ExperimentConfig(proof_mode="contract", bin_count=64),
            nominal_malicious_ratios=(0.25,),
        )
        self.assertEqual((2,), config.malicious_counts("stock", 9))
        self.assertEqual(64, config.experiment.bin_count)
        with self.assertRaises(ExperimentError):
            dataclasses.replace(config, nominal_malicious_ratios=(0.0,))
        with self.assertRaises(ExperimentError):
            dataclasses.replace(config, nominal_malicious_ratios=(0.25, 0.25))


class CIBPPublicProofHelperTests(unittest.TestCase):
    """锁定完整对比实验复用的窄公共证明与数据哈希接口。"""

    def test_representative_proof_samples_contract_mode_never_calls_backend(self) -> None:
        config = CIBPConfig(experiment=ExperimentConfig(proof_mode="contract"))
        source = CIBPProofSource(base=_base(), fold=0, block=0, trial_id=202600)

        with (
            patch("brptd.experiments.cibp.build_cibp_scenario") as build,
            patch("brptd.experiments.cibp.generate_cibp_proof_samples") as generate,
        ):
            result = representative_cibp_proof_samples((source,), config)

        self.assertEqual((), result)
        build.assert_not_called()
        generate.assert_not_called()

    def test_collect_cibp_source_hashes_merges_sorted_values_and_rejects_conflicts(self) -> None:
        first = {"source_data_hashes": {"z.csv": "a" * 64}}
        second = {"source_data_hashes": {"a.csv": "b" * 64}}

        self.assertEqual(
            {"a.csv": "b" * 64, "z.csv": "a" * 64},
            collect_cibp_source_hashes((first, second)),
        )
        with self.assertRaises(RuntimeError):
            collect_cibp_source_hashes((first, {"source_data_hashes": {"z.csv": "c" * 64}}))

    def test_representative_proof_samples_emit_twelve_for_sampled_and_full_modes(self) -> None:
        sources = (
            CIBPProofSource(CIBPMatrixTests._base("ibrl", 50, 202600, 0, 0), 0, 0, 202600),
            CIBPProofSource(CIBPMatrixTests._base("bmaq", 12, 202600, 0, 0), 0, 0, 202600),
        )
        sample_triplet = (SimpleNamespace(), SimpleNamespace(), SimpleNamespace())

        for proof_mode in ("sampled", "full"):
            with self.subTest(proof_mode=proof_mode):
                config = CIBPConfig(experiment=ExperimentConfig(proof_mode=proof_mode))
                with (
                    patch("brptd.experiments.cibp.build_cibp_scenario", return_value=SimpleNamespace()) as build,
                    patch("brptd.experiments.cibp.execute_cibp_scenario", return_value=SimpleNamespace()) as execute,
                    patch(
                        "brptd.experiments.cibp.generate_cibp_proof_samples",
                        return_value=sample_triplet,
                    ) as generate,
                ):
                    result = representative_cibp_proof_samples(sources, config)

                self.assertEqual(12, len(result))
                self.assertEqual(4, build.call_count)
                self.assertEqual(4, execute.call_count)
                self.assertEqual(4, generate.call_count)

    def test_representative_proof_samples_reject_duplicate_dataset_source(self) -> None:
        config = CIBPConfig(experiment=ExperimentConfig(proof_mode="sampled"))
        sources = (
            CIBPProofSource(CIBPMatrixTests._base("ibrl", 50, 202600, 0, 0), 0, 0, 202600),
            CIBPProofSource(CIBPMatrixTests._base("ibrl", 50, 202600, 1, 0), 1, 0, 202600),
            CIBPProofSource(CIBPMatrixTests._base("bmaq", 12, 202600, 0, 0), 0, 0, 202600),
        )
        sample_triplet = (SimpleNamespace(), SimpleNamespace(), SimpleNamespace())

        with (
            patch("brptd.experiments.cibp.build_cibp_scenario", return_value=SimpleNamespace()) as build,
            patch("brptd.experiments.cibp.execute_cibp_scenario", return_value=SimpleNamespace()),
            patch(
                "brptd.experiments.cibp.generate_cibp_proof_samples",
                return_value=sample_triplet,
            ) as generate,
            self.assertRaisesRegex(ExperimentError, "重复数据集与 trial_id"),
        ):
            representative_cibp_proof_samples(sources, config)

        build.assert_not_called()
        generate.assert_not_called()


class CIBPSummaryTests(unittest.TestCase):
    template_trials: tuple[CIBPTrialMetrics, ...]

    @classmethod
    def setUpClass(cls) -> None:
        base = _base()
        scenario = build_cibp_scenario(base, "cibp_bias", 3)
        run = execute_cibp_scenario(
            scenario=scenario,
            nominal_malicious_ratio=0.3,
            trial_id=202600,
            fold=0,
            block=0,
            proof_mode="contract",
        )
        cls.template_trials = run.trial_metrics

    def _trials(self) -> tuple[CIBPTrialMetrics, ...]:
        records: list[CIBPTrialMetrics] = []
        for offset in range(20):
            for record in self.template_trials:
                records.append(
                    dataclasses.replace(
                        record,
                        trial_id=202600 + offset,
                        burst_crse=record.burst_crse + offset * 0.01,
                    )
                )
        return tuple(records)

    def test_summary_is_deterministic_and_counts_null_values(self) -> None:
        trials = self._trials()
        paired = build_paired_metrics(trials)

        first = summarize_cibp_metrics(trials, paired, resamples=50, seed=91)
        second = summarize_cibp_metrics(trials, paired, resamples=50, seed=91)

        self.assertEqual(first, second)
        consistent_forgery = next(
            row
            for row in first
            if row.mechanism == "proof_on_consistent" and row.metric == "forged_residual_acceptance_rate"
        )
        self.assertEqual(20, consistent_forgery.trial_count)
        self.assertEqual(20, consistent_forgery.uncalculable_count)
        self.assertIsNone(consistent_forgery.mean)
        gain = next(row for row in first if row.mechanism == "paired" and row.metric == "verification_gain")
        self.assertEqual(20, gain.trial_count)
        self.assertEqual(50, gain.bootstrap_resamples)
        self.assertEqual(91, gain.bootstrap_seed)


class CIBPMatrixTests(unittest.TestCase):
    @staticmethod
    def _base(dataset: str, worker_count: int, trial_id: int, fold: int, block: int) -> BaseScenario:
        rounds = 15
        truth = np.column_stack((np.linspace(0.0, 1.4, rounds), np.linspace(1.0, 2.4, rounds)))
        return build_base_scenario(
            dataset=dataset,
            worker_ids=tuple(f"w{index}" for index in range(worker_count)),
            truth=truth,
            present=np.ones((rounds, worker_count), dtype=np.bool_),
            standardized_domains=((-10.0, 10.0), (-10.0, 10.0)),
            sigma_h=np.array([0.08, 0.12]),
            seeds=derive_trial_seeds(dataset, fold, block, trial_id),
        )

    def test_serial_and_process_parallel_tasks_are_numerically_identical(self) -> None:
        config = CIBPConfig(
            experiment=ExperimentConfig(
                proof_mode="contract",
                bootstrap_resamples=10,
            )
        )
        tasks = tuple(
            _CIBPTrialTask(
                self._base("ibrl", 50, 202600 + index, 0, index),
                0,
                index,
                202600 + index,
                config,
            )
            for index in range(2)
        )

        serial = tuple(_ordered_parallel_map(_execute_cibp_trial, tasks, parallelism=1))
        parallel = tuple(_ordered_parallel_map(_execute_cibp_trial, tasks, parallelism=2))

        serial_trials = tuple(record for result in serial for record in result.trial_metrics)
        parallel_trials = tuple(record for result in parallel for record in result.trial_metrics)
        self.assertEqual(
            tuple(record.as_record() for result in serial for record in result.round_metrics),
            tuple(record.as_record() for result in parallel for record in result.round_metrics),
        )
        self.assertEqual(
            tuple(record.as_record() for record in serial_trials),
            tuple(record.as_record() for record in parallel_trials),
        )
        self.assertEqual(build_paired_metrics(serial_trials), build_paired_metrics(parallel_trials))
        self.assertEqual(
            summarize_cibp_metrics(
                serial_trials,
                build_paired_metrics(serial_trials),
                resamples=10,
                seed=7,
            ),
            summarize_cibp_metrics(
                parallel_trials,
                build_paired_metrics(parallel_trials),
                resamples=10,
                seed=7,
            ),
        )


if __name__ == "__main__":
    unittest.main()

"""CIBP 十方案共享场景执行契约测试。"""

from __future__ import annotations

import dataclasses
import inspect
import math
import unittest
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, ClassVar, cast
from unittest.mock import patch

import numpy as np
import numpy.typing as npt

from brptd.baselines import BASELINE_NAMES, BaselineContext, BaselineTrace, run_baseline
from brptd.cibp_comparison_metrics import (
    CIBP_COMPARISON_SCHEMES,
    EXECUTION_MODEL_BY_SCHEME,
    summarize_cibp_comparison,
)
from brptd.experiments.cibp import (
    CIBPConfig,
    CIBPProofSample,
    CIBPScenarioRun,
    execute_cibp_scenario,
    weight_separation_auc,
)
from brptd.experiments.cibp_comparison import (
    CIBPComparisonConfig,
    CIBPComparisonScenarioRun,
    CIBPScenarioInputAudit,
    _array_digest,
    _CIBPComparisonTaskRun,
    _CIBPComparisonTrialTask,
    _execute_cibp_comparison_trial,
    _run_external_baseline,
    _scenario_contracts,
    _scenario_manifests,
    _validate_matrix_contract,
    _validate_proof_contract,
    _validate_summary_contract,
    execute_cibp_comparison_scenario,
)
from brptd.experiments.runner import ExperimentConfig, ExperimentError, _ordered_parallel_map
from brptd.metrics import invalid_round_rate, malicious_weight_share
from brptd.robustness import PPCHConfig
from brptd.simulation import (
    BaseScenario,
    CIBPParameters,
    CIBPScenario,
    build_base_scenario,
    build_cibp_scenario,
    derive_trial_seeds,
)

REAL_EXECUTE_CIBP_SCENARIO = execute_cibp_scenario
REAL_RUN_BASELINE = run_baseline


def _set_attribute(instance: object, name: str, value: object) -> None:
    """触发冻结数据类的公开赋值边界。"""

    setattr(instance, name, value)


def _base(worker_count: int = 8) -> BaseScenario:
    """构造快速且同时包含缺失报告的确定性场景。"""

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


def _context(base: BaseScenario) -> BaselineContext:
    """生成与场景维度对齐且严格早于评估区的训练报告。"""

    start = datetime(2020, 1, 1)
    reports = np.random.default_rng(7).normal(0.0, 0.1, (6, base.worker_count, base.dimension))
    return BaselineContext(
        dataset=base.dataset,
        features=tuple(f"f{index}" for index in range(base.dimension)),
        worker_ids=base.worker_ids,
        timestamps=tuple(start + timedelta(hours=index + 6) for index in range(base.round_count)),
        training_timestamps=tuple(start + timedelta(hours=index) for index in range(6)),
        training_reports=reports,
        training_present=np.ones(reports.shape[:2], dtype=np.bool_),
        training_synthetic_reports=reports,
        raw_center=np.zeros(base.dimension),
        raw_scale=np.ones(base.dimension),
        standardized_domains=base.standardized_domains,
        seed=7,
        parameters={"tgtd_group_count": 2},
    )


@dataclass(frozen=True)
class _CapturedBaselineInput:
    """保留基线边界处的输入数组强引用。"""

    name: str
    reports: npt.NDArray[Any]
    present: npt.NDArray[Any]
    initial_reference: npt.NDArray[Any]


class CIBPComparisonContractTests(unittest.TestCase):
    """锁定配置、审计记录和无评估信息的外部边界。"""

    def test_config_locks_all_ten_schemes_and_proxies_cibp_settings(self) -> None:
        cibp = CIBPConfig(
            experiment=ExperimentConfig(
                proof_mode="contract",
                parallelism=2,
                bootstrap_resamples=17,
                bootstrap_seed=23,
            )
        )
        config = CIBPComparisonConfig(cibp=cibp)

        self.assertEqual(CIBP_COMPARISON_SCHEMES, config.schemes)
        self.assertIs(cibp, config.cibp)
        self.assertEqual("contract", config.proof_mode)
        self.assertEqual(2, config.parallelism)
        self.assertEqual(17, config.bootstrap_resamples)
        self.assertEqual(23, config.bootstrap_seed)
        with self.assertRaises(ExperimentError):
            dataclasses.replace(config, schemes=config.schemes[:-1])
        with self.assertRaises(TypeError):
            CIBPComparisonConfig(cibp=cast(CIBPConfig, object()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _set_attribute(config, "schemes", ())

    def test_config_manifest_extends_a_fresh_cibp_fragment(self) -> None:
        cibp = CIBPConfig(experiment=ExperimentConfig(proof_mode="contract"))
        config = CIBPComparisonConfig(cibp=cibp)
        nested_before = cibp.as_manifest_fragment()

        manifest = config.as_manifest_fragment()

        self.assertEqual(list(CIBP_COMPARISON_SCHEMES), manifest.pop("schemes"))
        self.assertEqual(nested_before, manifest)
        self.assertEqual(nested_before, cibp.as_manifest_fragment())

    def test_external_baseline_boundaries_exclude_evaluation_information(self) -> None:
        expected = ("name", "reports", "present", "initial_reference")

        parameters = inspect.signature(run_baseline).parameters
        self.assertEqual((*expected, "context"), tuple(parameters))
        self.assertEqual(inspect.Parameter.KEYWORD_ONLY, parameters["context"].kind)
        self.assertIsNone(parameters["context"].default)
        self.assertEqual((*expected, "context"), tuple(inspect.signature(_run_external_baseline).parameters))

    def test_array_digest_binds_dtype_shape_and_c_order_bytes(self) -> None:
        values = np.arange(4, dtype=np.uint8)

        self.assertEqual(_array_digest(values), _array_digest(np.ascontiguousarray(values)))
        self.assertNotEqual(_array_digest(values), _array_digest(values.reshape(2, 2)))
        self.assertNotEqual(_array_digest(values), _array_digest(values.view(np.int8)))

    def test_input_audit_has_fixed_record_order_and_frozen_values(self) -> None:
        audit = CIBPScenarioInputAudit(
            dataset="ibrl",
            payload="cibp_bias",
            trial_id=202600,
            nominal_malicious_ratio=0.3,
            malicious_count=3,
            reports_digest="a" * 64,
            present_digest="b" * 64,
            initial_reference_digest="c" * 64,
            checked_schemes=CIBP_COMPARISON_SCHEMES,
        )

        self.assertEqual(
            (
                "dataset",
                "payload",
                "trial_id",
                "nominal_malicious_ratio",
                "malicious_count",
                "reports_digest",
                "present_digest",
                "initial_reference_digest",
                "checked_schemes",
            ),
            tuple(audit.as_record()),
        )
        self.assertEqual(list(CIBP_COMPARISON_SCHEMES), audit.as_record()["checked_schemes"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _set_attribute(audit, "trial_id", 1)

    def test_input_audit_rejects_every_invalid_contract_dimension(self) -> None:
        audit = CIBPScenarioInputAudit(
            dataset="ibrl",
            payload="cibp_bias",
            trial_id=202600,
            nominal_malicious_ratio=0.3,
            malicious_count=3,
            reports_digest="a" * 64,
            present_digest="b" * 64,
            initial_reference_digest="c" * 64,
            checked_schemes=CIBP_COMPARISON_SCHEMES,
        )
        invalid_factories: tuple[tuple[str, Callable[[], CIBPScenarioInputAudit]], ...] = (
            ("dataset", lambda: dataclasses.replace(audit, dataset="unknown")),
            ("payload", lambda: dataclasses.replace(audit, payload="unknown")),
            ("negative trial", lambda: dataclasses.replace(audit, trial_id=-1)),
            ("boolean trial", lambda: dataclasses.replace(audit, trial_id=cast(int, True))),
            ("zero ratio", lambda: dataclasses.replace(audit, nominal_malicious_ratio=0.0)),
            ("large ratio", lambda: dataclasses.replace(audit, nominal_malicious_ratio=1.01)),
            ("nan ratio", lambda: dataclasses.replace(audit, nominal_malicious_ratio=math.nan)),
            ("boolean ratio", lambda: dataclasses.replace(audit, nominal_malicious_ratio=cast(float, True))),
            ("zero count", lambda: dataclasses.replace(audit, malicious_count=0)),
            ("boolean count", lambda: dataclasses.replace(audit, malicious_count=cast(int, True))),
            ("short digest", lambda: dataclasses.replace(audit, reports_digest="a" * 63)),
            ("uppercase digest", lambda: dataclasses.replace(audit, present_digest="B" * 64)),
            ("nonhex digest", lambda: dataclasses.replace(audit, initial_reference_digest="z" * 64)),
            ("schemes", lambda: dataclasses.replace(audit, checked_schemes=CIBP_COMPARISON_SCHEMES[:-1])),
        )

        for label, factory in invalid_factories:
            with self.subTest(label=label), self.assertRaises(ExperimentError):
                factory()


class CIBPComparisonScenarioTests(unittest.TestCase):
    """验证十方案共享一份冻结输入并统一生成事后指标。"""

    scenario: ClassVar[CIBPScenario]
    result: ClassVar[CIBPComparisonScenarioRun]
    cibp_run: ClassVar[CIBPScenarioRun]
    captured: ClassVar[tuple[_CapturedBaselineInput, ...]]
    baseline_traces: ClassVar[dict[str, BaselineTrace]]
    cibp_call_count: ClassVar[int]
    original_reports: ClassVar[bytes]
    original_present: ClassVar[bytes]

    @classmethod
    def setUpClass(cls) -> None:
        cls.scenario = build_cibp_scenario(_base(), "cibp_bias", 3)
        cls.original_reports = cls.scenario.reports.tobytes(order="C")
        cls.original_present = cls.scenario.base.present.tobytes(order="C")
        cibp_runs: list[CIBPScenarioRun] = []
        captured: list[_CapturedBaselineInput] = []
        baseline_traces: dict[str, BaselineTrace] = {}

        def capture_cibp(
            *,
            scenario: CIBPScenario,
            nominal_malicious_ratio: float,
            trial_id: int,
            fold: int,
            block: int,
            proof_mode: str = "contract",
            bin_count: int = 8192,
            ppch_config: PPCHConfig | None = None,
            **options: Any,
        ) -> CIBPScenarioRun:
            run = REAL_EXECUTE_CIBP_SCENARIO(
                scenario=scenario,
                nominal_malicious_ratio=nominal_malicious_ratio,
                trial_id=trial_id,
                fold=fold,
                block=block,
                proof_mode=proof_mode,
                bin_count=bin_count,
                ppch_config=ppch_config,
                **options,
            )
            cibp_runs.append(run)
            return run

        def capture_baseline(
            name: str,
            reports: npt.ArrayLike,
            present: npt.ArrayLike,
            initial_reference: npt.ArrayLike,
            *,
            context: BaselineContext | None = None,
        ) -> BaselineTrace:
            report_array = np.asarray(reports)
            present_array = np.asarray(present)
            reference_array = np.asarray(initial_reference)
            captured.append(
                _CapturedBaselineInput(
                    name=name,
                    reports=report_array,
                    present=present_array,
                    initial_reference=reference_array,
                )
            )
            trace = REAL_RUN_BASELINE(name, reports, present, initial_reference, context=context)
            baseline_traces[name] = trace
            return trace

        with (
            patch(
                "brptd.experiments.cibp_comparison.execute_cibp_scenario",
                side_effect=capture_cibp,
            ) as execute_mock,
            patch(
                "brptd.experiments.cibp_comparison.run_baseline",
                side_effect=capture_baseline,
            ),
        ):
            cls.result = execute_cibp_comparison_scenario(
                scenario=cls.scenario,
                baseline_context=_context(cls.scenario.base),
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
                proof_mode="contract",
            )
            cls.cibp_call_count = execute_mock.call_count

        cls.cibp_run = cibp_runs[0]
        cls.captured = tuple(captured)
        cls.baseline_traces = baseline_traces

    def test_cibp_executes_once_and_all_fixed_rows_are_emitted_in_scheme_order(self) -> None:
        self.assertEqual(1, self.cibp_call_count)
        self.assertEqual(150, len(self.result.round_metrics))
        self.assertEqual(10, len(self.result.trial_metrics))
        self.assertEqual(1, len(self.result.validation_paired_metrics))
        self.assertEqual(7, len(self.result.baseline_paired_metrics))
        self.assertEqual(CIBP_COMPARISON_SCHEMES, tuple(row.scheme for row in self.result.trial_metrics))
        self.assertEqual(
            tuple(scheme for scheme in CIBP_COMPARISON_SCHEMES for _ in range(15)),
            tuple(row.scheme for row in self.result.round_metrics),
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _set_attribute(self.result, "trial_metrics", ())

    def test_external_baselines_receive_independent_readonly_shared_bytes(self) -> None:
        expected_reference = self.cibp_run.trace_for("proof_on_forged").initial_reference

        self.assertEqual(tuple(BASELINE_NAMES), tuple(item.name for item in self.captured))
        self.assertEqual(
            {self.original_reports},
            {item.reports.tobytes(order="C") for item in self.captured},
        )
        self.assertEqual(
            {self.original_present},
            {item.present.tobytes(order="C") for item in self.captured},
        )
        self.assertEqual(
            {expected_reference.tobytes(order="C")},
            {item.initial_reference.tobytes(order="C") for item in self.captured},
        )
        self.assertTrue(all(not item.reports.flags.writeable for item in self.captured))
        self.assertTrue(all(not item.present.flags.writeable for item in self.captured))
        self.assertTrue(all(not item.initial_reference.flags.writeable for item in self.captured))
        self.assertTrue(all(not np.shares_memory(item.reports, self.scenario.reports) for item in self.captured))
        self.assertTrue(all(not np.shares_memory(item.present, self.scenario.base.present) for item in self.captured))
        self.assertTrue(all(not np.shares_memory(item.initial_reference, expected_reference) for item in self.captured))
        for index, left in enumerate(self.captured):
            for right in self.captured[index + 1 :]:
                self.assertFalse(np.shares_memory(left.reports, right.reports))
                self.assertFalse(np.shares_memory(left.present, right.present))
                self.assertFalse(np.shares_memory(left.initial_reference, right.initial_reference))
        self.assertEqual(self.original_reports, self.scenario.reports.tobytes(order="C"))
        self.assertEqual(self.original_present, self.scenario.base.present.tobytes(order="C"))

    def test_brptd_round_and_trial_records_preserve_existing_metrics(self) -> None:
        brptd_rounds = self.result.round_metrics[:45]
        brptd_trials = self.result.trial_metrics[:3]

        for round_source, round_target in zip(self.cibp_run.round_metrics, brptd_rounds, strict=True):
            expected = {key: value for key, value in round_source.as_record().items() if key != "arm"}
            expected["scheme"] = f"brptd_{round_source.arm}"
            expected["execution_model"] = "online"
            self.assertEqual(expected, round_target.as_record())
        for trial_source, trial_target in zip(self.cibp_run.trial_metrics, brptd_trials, strict=True):
            expected = {key: value for key, value in trial_source.as_record().items() if key != "arm"}
            expected["scheme"] = f"brptd_{trial_source.arm}"
            expected["execution_model"] = "online"
            self.assertEqual(expected, trial_target.as_record())

    def test_brptd_branches_share_all_camouflage_state_and_round_six_measurements(self) -> None:
        first = self.cibp_run.traces[0]

        for trace in self.cibp_run.traces[1:]:
            self.assertEqual(_array_digest(first.initial_reference), _array_digest(trace.initial_reference))
            for round_index in range(5):
                for field in (
                    "reports",
                    "estimates",
                    "weights",
                    "true_labels",
                    "claimed_labels",
                    "verified",
                    "effective_forgery",
                ):
                    with self.subTest(arm=trace.arm, round_number=round_index + 1, field=field):
                        left = getattr(first, field)[round_index]
                        right = getattr(trace, field)[round_index]
                        self.assertEqual(_array_digest(left), _array_digest(right))
                self.assertEqual(first.valid_updates[round_index], trace.valid_updates[round_index])
                self.assertEqual(first.history_snapshots[round_index], trace.history_snapshots[round_index])

            # 爆发首轮只锁定相同投毒测量，验证状态和权重允许按机制分化。
            self.assertEqual(_array_digest(first.reports[5]), _array_digest(trace.reports[5]))

    def test_external_metrics_are_post_evaluated_without_proof_semantics(self) -> None:
        round_proof_fields = (
            "forgery_attempt_count",
            "forgery_accept_count",
            "forged_residual_acceptance_rate",
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "malicious_report_survival_rate",
            "mean_label_downshift",
        )
        trial_proof_fields = (
            "forgery_attempt_count",
            "forgery_accept_count",
            "forged_residual_acceptance_rate",
            "honest_report_acceptance_rate",
            "report_acceptance_rate",
            "mean_burst_malicious_report_survival_rate",
            "mean_label_downshift",
        )

        for scheme in BASELINE_NAMES:
            rows = [row for row in self.result.round_metrics if row.scheme == scheme]
            trial = next(row for row in self.result.trial_metrics if row.scheme == scheme)
            trace = self.baseline_traces[scheme]
            self.assertEqual(EXECUTION_MODEL_BY_SCHEME[scheme], trial.execution_model)
            self.assertEqual(trace.valid_updates, tuple(row.valid_update for row in rows))
            self.assertEqual(invalid_round_rate(trace.valid_updates), trial.invalid_round_rate)
            for row in rows:
                self.assertTrue(all(getattr(row, field) is None for field in round_proof_fields))
            self.assertTrue(all(getattr(trial, field) is None for field in trial_proof_fields))

            if scheme in ("blind", "tgtd"):
                self.assertTrue(all(row.malicious_weight_share is None for row in rows))
                self.assertTrue(all(row.weight_separation_auc is None for row in rows))
                self.assertIsNone(trial.mean_burst_malicious_weight_share)
                self.assertIsNone(trial.mean_burst_weight_separation_auc)
                self.assertEqual(10, trial.uncalculable_weight_share_count)
                self.assertEqual(10, trial.uncalculable_auc_count)
                continue

            expected_shares: list[float | None] = []
            expected_aucs: list[float | None] = []
            for round_index, (row, weights) in enumerate(zip(rows, trace.round_weights, strict=True)):
                assert weights is not None
                expected_share = malicious_weight_share(weights, self.scenario.malicious_mask)
                expected_auc = weight_separation_auc(
                    weights,
                    self.scenario.malicious_mask,
                    self.scenario.base.present[round_index],
                )
                self.assertEqual(expected_share, row.malicious_weight_share)
                self.assertEqual(expected_auc, row.weight_separation_auc)
                expected_shares.append(expected_share)
                expected_aucs.append(expected_auc)
            burst_shares = [value for value in expected_shares[5:] if value is not None]
            burst_aucs = [value for value in expected_aucs[5:] if value is not None]
            assert trial.mean_burst_malicious_weight_share is not None
            assert trial.mean_burst_weight_separation_auc is not None
            self.assertAlmostEqual(float(np.mean(burst_shares)), trial.mean_burst_malicious_weight_share)
            self.assertAlmostEqual(float(np.mean(burst_aucs)), trial.mean_burst_weight_separation_auc)
            self.assertEqual(10 - len(burst_shares), trial.uncalculable_weight_share_count)
            self.assertEqual(10 - len(burst_aucs), trial.uncalculable_auc_count)

    def test_all_schemes_have_monotone_crse_and_fixed_execution_models(self) -> None:
        for scheme in CIBP_COMPARISON_SCHEMES:
            rows = [row for row in self.result.round_metrics if row.scheme == scheme]
            trial = next(row for row in self.result.trial_metrics if row.scheme == scheme)
            cumulative = np.asarray([row.cumulative_crse for row in rows])
            burst = np.asarray([row.burst_crse for row in rows])
            self.assertTrue(np.all(np.diff(cumulative) >= 0.0))
            self.assertTrue(np.all(burst[:5] == 0.0))
            self.assertTrue(np.all(np.diff(burst) >= 0.0))
            self.assertEqual(EXECUTION_MODEL_BY_SCHEME[scheme], trial.execution_model)
            self.assertTrue(all(row.execution_model == trial.execution_model for row in rows))
            self.assertEqual(cumulative[-1], trial.cumulative_crse)
            self.assertEqual(burst[-1], trial.burst_crse)

    def test_input_audit_records_all_three_verified_sha256_values(self) -> None:
        expected_reference = self.cibp_run.trace_for("proof_on_forged").initial_reference
        audit = self.result.input_audit

        self.assertEqual(_array_digest(self.scenario.reports), audit.reports_digest)
        self.assertEqual(_array_digest(self.scenario.base.present), audit.present_digest)
        self.assertEqual(_array_digest(expected_reference), audit.initial_reference_digest)
        self.assertEqual(3, audit.malicious_count)
        self.assertEqual(CIBP_COMPARISON_SCHEMES, audit.checked_schemes)
        for digest in (
            audit.reports_digest,
            audit.present_digest,
            audit.initial_reference_digest,
        ):
            self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")

    def _assert_shared_input_mutation_rejected(self, target: str) -> None:
        scenario = build_cibp_scenario(_base(), "cibp_bias", 3)
        cibp_runs: list[CIBPScenarioRun] = []

        def capture_cibp(
            *,
            scenario: CIBPScenario,
            nominal_malicious_ratio: float,
            trial_id: int,
            fold: int,
            block: int,
            proof_mode: str = "contract",
            bin_count: int = 8192,
            ppch_config: PPCHConfig | None = None,
            **options: Any,
        ) -> CIBPScenarioRun:
            run = REAL_EXECUTE_CIBP_SCENARIO(
                scenario=scenario,
                nominal_malicious_ratio=nominal_malicious_ratio,
                trial_id=trial_id,
                fold=fold,
                block=block,
                proof_mode=proof_mode,
                bin_count=bin_count,
                ppch_config=ppch_config,
                **options,
            )
            cibp_runs.append(run)
            return run

        def mutate_source(
            name: str,
            reports: npt.ArrayLike,
            present: npt.ArrayLike,
            initial_reference: npt.ArrayLike,
            *,
            context: BaselineContext | None = None,
        ) -> BaselineTrace:
            if target == "reports":
                scenario.reports.setflags(write=True)
                scenario.reports[0, 0, 0] += 0.25
                scenario.reports.setflags(write=False)
            elif target == "present":
                scenario.base.present.setflags(write=True)
                scenario.base.present[0, 0] = not scenario.base.present[0, 0]
                scenario.base.present.setflags(write=False)
            else:
                reference = cibp_runs[0].trace_for("proof_on_forged").initial_reference
                reference.setflags(write=True)
                reference[0] += 0.25
                reference.setflags(write=False)
            return REAL_RUN_BASELINE(name, reports, present, initial_reference, context=context)

        with (
            patch(
                "brptd.experiments.cibp_comparison.execute_cibp_scenario",
                side_effect=capture_cibp,
            ),
            patch(
                "brptd.experiments.cibp_comparison.run_baseline",
                side_effect=mutate_source,
            ),
            self.assertRaisesRegex(ExperimentError, "共享输入"),
        ):
            execute_cibp_comparison_scenario(
                scenario=scenario,
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
                proof_mode="contract",
            )

    def test_shared_input_digest_rejects_mutation_of_each_source(self) -> None:
        for target in ("reports", "present", "initial_reference"):
            with self.subTest(target=target):
                self._assert_shared_input_mutation_rejected(target)

    def test_replacing_fixed_scheme_set_is_rejected_before_execution(self) -> None:
        scenario = build_cibp_scenario(_base(), "cibp_bias", 3)

        with (
            patch("brptd.experiments.cibp_comparison.execute_cibp_scenario") as execute_mock,
            self.assertRaises(ExperimentError),
        ):
            execute_cibp_comparison_scenario(
                scenario=scenario,
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
                schemes=CIBP_COMPARISON_SCHEMES[:-1],
            )
        execute_mock.assert_not_called()

    def test_non_five_round_camouflage_is_rejected_before_any_scheme_runs(self) -> None:
        scenario = build_cibp_scenario(
            _base(),
            "cibp_bias",
            3,
            parameters=CIBPParameters(camouflage_rounds=4),
        )

        with (
            patch("brptd.experiments.cibp_comparison.execute_cibp_scenario") as cibp_mock,
            patch("brptd.experiments.cibp_comparison._run_external_baseline") as baseline_mock,
            self.assertRaisesRegex(ExperimentError, "伪装阶段固定为 5 轮"),
        ):
            execute_cibp_comparison_scenario(
                scenario=scenario,
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
            )
        cibp_mock.assert_not_called()
        baseline_mock.assert_not_called()

    def _assert_brptd_source_mutation_rejected(self, target: str) -> None:
        scenario = build_cibp_scenario(_base(), "cibp_bias", 3)

        def mutate_after_cibp(
            *,
            scenario: CIBPScenario,
            nominal_malicious_ratio: float,
            trial_id: int,
            fold: int,
            block: int,
            proof_mode: str = "contract",
            bin_count: int = 8192,
            ppch_config: PPCHConfig | None = None,
            **options: Any,
        ) -> CIBPScenarioRun:
            run = REAL_EXECUTE_CIBP_SCENARIO(
                scenario=scenario,
                nominal_malicious_ratio=nominal_malicious_ratio,
                trial_id=trial_id,
                fold=fold,
                block=block,
                proof_mode=proof_mode,
                bin_count=bin_count,
                ppch_config=ppch_config,
                **options,
            )
            if target == "reports":
                scenario.reports.setflags(write=True)
                scenario.reports[0, 0, 0] += 0.25
                scenario.reports.setflags(write=False)
            else:
                scenario.base.present.setflags(write=True)
                scenario.base.present[0, 0] = not scenario.base.present[0, 0]
                scenario.base.present.setflags(write=False)
            return run

        with (
            patch(
                "brptd.experiments.cibp_comparison.execute_cibp_scenario",
                side_effect=mutate_after_cibp,
            ),
            patch("brptd.experiments.cibp_comparison._run_external_baseline") as baseline_mock,
            self.assertRaisesRegex(ExperimentError, "BRPTD.*共享输入"),
        ):
            execute_cibp_comparison_scenario(
                scenario=scenario,
                nominal_malicious_ratio=0.3,
                trial_id=202600,
                fold=0,
                block=0,
            )
        baseline_mock.assert_not_called()

    def test_brptd_source_digest_rejects_reports_and_present_mutation(self) -> None:
        for target in ("reports", "present"):
            with self.subTest(target=target):
                self._assert_brptd_source_mutation_rejected(target)


class CIBPComparisonMatrixTests(unittest.TestCase):
    """由本轮合成场景检验矩阵完整性和进程间一致性。"""

    config: ClassVar[CIBPComparisonConfig]
    tasks: ClassVar[tuple[_CIBPComparisonTrialTask, ...]]
    runs: ClassVar[tuple[_CIBPComparisonTaskRun, ...]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = CIBPComparisonConfig(
            cibp=CIBPConfig(
                experiment=ExperimentConfig(proof_mode="contract", bootstrap_resamples=10),
                nominal_malicious_ratios=(0.25,),
            )
        )
        cls.tasks = tuple(
            _CIBPComparisonTrialTask(
                base=_base(),
                fold=0,
                block=index,
                trial_id=11 + index,
                source_manifest={"source_data_hashes": {}},
                config=cls.config,
                baseline_context=_context(_base()),
            )
            for index in range(2)
        )
        cls.runs = tuple(_execute_cibp_comparison_trial(task) for task in cls.tasks)

    @classmethod
    def _records(cls) -> dict[str, Any]:
        return {
            "config": cls.config,
            "scenarios": _scenario_manifests(cls.tasks),
            "round_records": tuple(record for run in cls.runs for record in run.round_metrics),
            "trial_records": tuple(record for run in cls.runs for record in run.trial_metrics),
            "validation_records": tuple(record for run in cls.runs for record in run.validation_paired_metrics),
            "baseline_records": tuple(record for run in cls.runs for record in run.baseline_paired_metrics),
            "input_audits": tuple(record for run in cls.runs for record in run.input_audits),
        }

    def test_all_payloads_and_methods_have_complete_records(self) -> None:
        records = self._records()
        contracts = _validate_matrix_contract(**records)
        self.assertEqual(4, len(contracts))
        self.assertEqual(600, len(records["round_records"]))
        self.assertEqual(40, len(records["trial_records"]))
        self.assertEqual(28, len(records["baseline_records"]))

    def test_matrix_rejects_missing_duplicate_and_changed_metadata(self) -> None:
        records = self._records()
        for key in ("round_records", "trial_records", "validation_records", "baseline_records", "input_audits"):
            values = records[key]
            for changed in (values[1:], (values[0], *values[:-1])):
                with self.subTest(key=key), self.assertRaises(ExperimentError):
                    _validate_matrix_contract(**{**records, key: changed})
        for key in ("round_records", "trial_records", "validation_records", "baseline_records"):
            values = records[key]
            changed = (dataclasses.replace(values[0], fold=values[0].fold + 1), *values[1:])
            with self.subTest(key=key), self.assertRaisesRegex(ExperimentError, "fold 或 block"):
                _validate_matrix_contract(**{**records, key: changed})

    def test_scenario_contract_uses_actual_worker_count_and_configured_ratio(self) -> None:
        scenarios = list(_scenario_manifests(self.tasks))
        broken = dict(scenarios[0], malicious_count=7)
        with self.assertRaisesRegex(ExperimentError, "恶意人数"):
            _scenario_contracts((broken, *scenarios[1:]), self.config)
        with self.assertRaisesRegex(ExperimentError, "重复"):
            _scenario_contracts((scenarios[0], *scenarios), self.config)
        with self.assertRaisesRegex(ExperimentError, "不能为空"):
            _scenario_contracts((), self.config)

    def test_summary_keys_are_checked_for_the_actual_dataset(self) -> None:
        records = self._records()
        summary = summarize_cibp_comparison(
            records["trial_records"], records["validation_records"], records["baseline_records"], resamples=10, seed=7
        )
        _validate_summary_contract(summary, self.config, datasets=("ibrl",))
        with self.assertRaisesRegex(ExperimentError, "summary"):
            _validate_summary_contract(summary[1:], self.config, datasets=("ibrl",))

    def test_process_parallel_execution_preserves_numerical_records(self) -> None:
        parallel = tuple(_ordered_parallel_map(_execute_cibp_comparison_trial, self.tasks, parallelism=2))
        for serial, child in zip(self.runs, parallel, strict=True):
            self.assertEqual(serial, child)

    def test_contract_proof_mode_rejects_unexpected_samples(self) -> None:
        _validate_proof_contract((), self.config, datasets=("ibrl",))
        with self.assertRaisesRegex(ExperimentError, "样例数量"):
            _validate_proof_contract(cast(Sequence[CIBPProofSample], (object(),)), self.config, datasets=("ibrl",))


if __name__ == "__main__":
    unittest.main()

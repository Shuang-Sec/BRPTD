"""CIBP 阶段边界、载荷公式和随机流契约测试。"""

from __future__ import annotations

import unittest

import numpy as np

from brptd.simulation import (
    CIBP_PAYLOADS,
    BaseScenario,
    CIBPParameters,
    build_base_scenario,
    build_cibp_scenario,
    derive_trial_seeds,
)


def _base() -> BaseScenario:
    rounds = 15
    truth = np.column_stack(
        (
            np.linspace(-0.5, 0.5, rounds),
            np.linspace(0.5, 1.5, rounds),
        )
    )
    present = np.ones((rounds, 4), dtype=np.bool_)
    present[7, 2] = False
    return build_base_scenario(
        dataset="ibrl",
        worker_ids=("w0", "w1", "w2", "w3"),
        truth=truth,
        present=present,
        standardized_domains=((-20.0, 20.0), (-20.0, 20.0)),
        sigma_h=np.array([0.1, 0.2]),
        seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
    )


class CIBPScenarioTests(unittest.TestCase):
    def test_parameters_and_scenario_are_frozen(self) -> None:
        parameters = CIBPParameters()
        scenario = build_cibp_scenario(_base(), "cibp_bias", 2, parameters=parameters)

        self.assertEqual(parameters.camouflage_rounds, 5)
        self.assertEqual(parameters.bias_offset, 1.8)
        self.assertEqual(parameters.drift_per_burst_round, 0.13)
        self.assertEqual(parameters.spike_upper_probability, 0.85)
        self.assertIsNot(CIBPParameters.__setattr__, object.__setattr__)
        with self.assertRaises(ValueError):
            scenario.reports[0, 0, 0] = 9.0

    def test_first_five_rounds_are_identical_and_phase_boundary_is_explicit(self) -> None:
        base = _base()
        scenarios = [build_cibp_scenario(base, payload, 2) for payload in CIBP_PAYLOADS]

        self.assertEqual(scenarios[0].phases, ("camouflage",) * 5 + ("burst",) * 10)
        for scenario in scenarios:
            np.testing.assert_array_equal(scenario.reports[:5], base.honest_reports[:5])
            np.testing.assert_array_equal(scenario.cover_reports, base.honest_reports)

    def test_bias_uses_clean_local_reading_and_burst_relative_time(self) -> None:
        base = _base()
        scenario = build_cibp_scenario(base, "cibp_bias", 1)
        worker = int(np.flatnonzero(scenario.malicious_mask)[0])
        noise = np.random.default_rng(base.attack_seed("cibp_bias")).normal(
            0.0,
            base.sigma_m,
            size=base.honest_reports.shape,
        )

        np.testing.assert_allclose(
            scenario.reports[5, worker],
            base.honest_reports[5, worker] + 1.8 + noise[5, worker],
        )
        np.testing.assert_allclose(
            scenario.reports[14, worker],
            base.honest_reports[14, worker] + 1.8 + 0.13 * 9 + noise[14, worker],
        )

    def test_spike_uses_public_domain_endpoints_and_keeps_missing_reports(self) -> None:
        base = _base()
        scenario = build_cibp_scenario(base, "cibp_spike", 4)

        self.assertTrue(np.all(np.isin(scenario.reports[5:][base.present[5:]], (-20.0, 20.0))))
        self.assertTrue(np.all(np.isnan(scenario.reports[7, 2])))

    def test_honest_workers_never_change_and_malicious_prefixes_are_nested(self) -> None:
        base = _base()
        one = build_cibp_scenario(base, "cibp_bias", 1)
        three = build_cibp_scenario(base, "cibp_bias", 3)

        np.testing.assert_array_equal(one.malicious_mask | three.malicious_mask, three.malicious_mask)
        honest = ~three.malicious_mask
        np.testing.assert_array_equal(three.reports[:, honest], base.honest_reports[:, honest])

    def test_payload_random_streams_are_isolated_and_repeated_runs_are_identical(self) -> None:
        base = _base()
        first = build_cibp_scenario(base, "cibp_bias", 2)
        repeated = build_cibp_scenario(base, "cibp_bias", 2)
        spike = build_cibp_scenario(base, "cibp_spike", 2)

        self.assertNotEqual(base.attack_seed("cibp_bias"), base.attack_seed("cibp_spike"))
        self.assertEqual(first.reports.tobytes(), repeated.reports.tobytes())
        self.assertNotEqual(first.reports[5:].tobytes(), spike.reports[5:].tobytes())

    def test_invalid_parameters_payload_and_short_scenario_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CIBPParameters(camouflage_rounds=0)
        with self.assertRaises(ValueError):
            CIBPParameters(spike_upper_probability=1.1)
        with self.assertRaises(ValueError):
            build_cibp_scenario(_base(), "unknown", 1)

        short = build_base_scenario(
            dataset="ibrl",
            worker_ids=("w0",),
            truth=np.zeros((5, 1)),
            present=np.ones((5, 1), dtype=np.bool_),
            standardized_domains=((-2.0, 2.0),),
            sigma_h=np.ones(1),
            seeds=derive_trial_seeds("ibrl", 0, 0, 202600),
        )
        with self.assertRaises(ValueError):
            build_cibp_scenario(short, "cibp_bias", 1)


if __name__ == "__main__":
    unittest.main()

"""验证支持度半径与筛选尺度解耦，同时保留默认分桶残差规则。"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from dataclasses import replace

from brptd.robustness import PPCHConfig, PPCHState


class PPCHSupportRadiusConfigTests(unittest.TestCase):
    def test_zero_radius_preserves_frozen_default_manifest(self) -> None:
        expected = "0a2cabd426cee4667ec5a4a28512ed5e903d0e3c0b32b13eeb4d3f8ccd56aef7"
        for config in (PPCHConfig(), PPCHConfig(lower_tail_support_radius=0.0)):
            self.assertEqual(config.lower_tail_support_radius, 0.0)
            fragment = config.as_manifest_fragment()
            self.assertNotIn("lower_tail_support_radius", fragment)
            serialized = json.dumps(fragment, separators=(",", ":"), allow_nan=False)
            self.assertEqual(hashlib.sha256(serialized.encode()).hexdigest(), expected)

    def test_nonzero_radius_is_bound_and_can_restore_the_complete_configuration(self) -> None:
        config = PPCHConfig(
            lower_tail_support_radius=0.45,
            lower_tail_min_support=0.55,
            lower_tail_strength=1.0,
            minimum_scale=0.01,
            history_hampel_mix=1.0,
        )

        fragment = config.as_manifest_fragment()

        self.assertEqual(fragment["lower_tail_support_radius"], 0.45)
        self.assertEqual(PPCHConfig(**fragment), config)  # type: ignore[arg-type]
        self.assertEqual(PPCHConfig(lower_tail_support_radius=1e300).lower_tail_support_radius, 1e300)

    def test_radius_must_be_finite_nonnegative_and_not_boolean(self) -> None:
        for value in (-0.01, math.inf, -math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PPCHConfig(lower_tail_support_radius=value)
        for value in (True, False):
            with self.subTest(value=value), self.assertRaises(TypeError):
                PPCHConfig(lower_tail_support_radius=value)


class PPCHSupportRadiusDecisionTests(unittest.TestCase):
    def test_explicit_old_radius_matches_default_decisions_and_history(self) -> None:
        for scale in (0.5, 0.01):
            with self.subTest(scale=scale):
                config = PPCHConfig(
                    minimum_scale=scale,
                    lower_tail_strength=1.0,
                    lower_tail_min_support=0.55,
                    history_hampel_mix=0.8,
                )
                implicit = PPCHState(6, config)
                explicit = PPCHState(6, replace(config, lower_tail_support_radius=config.hampel_a * scale))
                masks = [True] * 6
                for scores in ([0.0, 1.0, 1.02, 1.04, 1.06, 1.08], [0.0] + [10.0] * 5, [1.0] * 6):
                    self.assertEqual(implicit.update(scores, masks, masks), explicit.update(scores, masks, masks))
                    self.assertEqual(implicit.history, explicit.history)
                    self.assertEqual(implicit.previous_weights, explicit.previous_weights)

    def test_fixed_support_radius_enables_both_sides_without_widening_screening_scale(self) -> None:
        scores = [0.0, 1.0, 1.02, 1.04, 1.06, 1.08]
        masks = [True] * 6
        config = PPCHConfig(minimum_scale=0.01, lower_tail_strength=1.0, lower_tail_min_support=0.55)
        implicit = PPCHState(6, config).preview(scores, masks, masks)
        fixed_config = replace(config, lower_tail_support_radius=0.2)
        fixed = PPCHState(6, fixed_config).preview(scores, masks, masks)

        self.assertTrue(implicit.survivors[0])
        self.assertGreater(implicit.final_weights[0], 0.0)
        self.assertFalse(fixed.survivors[0])
        self.assertEqual(fixed.final_weights[0], 0.0)
        self.assertEqual(fixed.stage1_scale, implicit.stage1_scale)
        self.assertAlmostEqual(fixed.stage1_scale, 1.4826 * 0.03)  # type: ignore[arg-type]
        self.assertAlmostEqual(fixed.stage2_scale, 1.4826 * 0.02)  # type: ignore[arg-type]
        self.assertEqual(fixed_config.minimum_scale, 0.01)

    def test_support_denominator_excludes_absent_and_unverified_reports(self) -> None:
        config = PPCHConfig(
            minimum_scale=0.01,
            lower_tail_strength=1.0,
            lower_tail_min_support=0.75,
            lower_tail_support_radius=0.1,
        )
        decision = PPCHState(6, config).preview(
            [0.0, 1.0, 1.02, 1.04, 0.0, 0.0],
            [True, True, True, True, False, True],
            [True, True, True, True, True, False],
        )

        self.assertEqual(decision.survivors, (False, True, True, True, False, False))
        self.assertEqual(decision.final_weights, (0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0))

    def test_closed_support_gate_stays_closed_in_the_second_stage(self) -> None:
        scores = [0.0] + [10.0] * 3 + [30.0] * 2
        masks = [True] * 6
        config = PPCHConfig(cook_k=0.1, minimum_scale=0.5)
        single = PPCHState(6, config).preview(scores, masks, masks)
        guarded = PPCHState(
            6,
            replace(config, lower_tail_strength=1.0, lower_tail_min_support=0.6, lower_tail_support_radius=0.5),
        ).preview(scores, masks, masks)

        self.assertEqual(guarded, single)
        self.assertTrue(guarded.survivors[0])
        self.assertFalse(any(guarded.survivors[-2:]))

    def test_radius_does_not_change_a_disabled_gate_or_single_sided_rule(self) -> None:
        masks = [True] * 6
        scores = [0.0, 1.0, 1.02, 1.04, 1.06, 1.08]
        for config in (
            PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.0),
            PPCHConfig(lower_tail_strength=0.0, lower_tail_min_support=0.55),
        ):
            implicit = PPCHState(6, config).preview(scores, masks, masks)
            fixed = PPCHState(6, replace(config, lower_tail_support_radius=0.001)).preview(scores, masks, masks)
            self.assertEqual(implicit, fixed)

    def test_preview_and_clone_preserve_parameters_and_source_history(self) -> None:
        config = PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.55, lower_tail_support_radius=0.45)
        state = PPCHState(4, config)
        masks = [True] * 4
        state.update([0.0, 10.0, 10.0, 10.0], masks, masks)
        before = (state.round_count, state.history, state.previous_weights)

        decision = state.preview([1.0] * 4, masks, masks)
        clone = state.clone()
        clone.commit([1.0] * 4, masks, masks, decision)

        self.assertIs(state.config, config)
        self.assertEqual(clone.config, config)
        self.assertEqual((state.round_count, state.history, state.previous_weights), before)
        self.assertEqual(clone.round_count, state.round_count + 1)

"""验证统计筛选反馈到历史质量，同时保留默认历史与状态机语义。"""

from __future__ import annotations

import json
import math
import unittest

from brptd.robustness import PPCHConfig, PPCHState


class PPCHHistoryConfigTests(unittest.TestCase):
    def test_default_manifest_remains_byte_identical(self) -> None:
        expected = (
            '{"window_length": 5, "decay": 0.8, "alpha": 1, "beta": 1, '
            '"cold_start": 0.2, "cook_k": 6, "minimum_scale": 0.5, '
            '"effective_parameter_ratio": 0.6, "minimum_leverage": 0.01, '
            '"maximum_leverage": 0.25, "leverage_exponent": 1, "epsilon": 1e-06, '
            '"hampel_z_max": 12, "hampel_a": 1.5, "hampel_b": 3, "hampel_c": 4.5}'
        )
        default = PPCHConfig()
        explicit = PPCHConfig(history_hampel_mix=0.0)

        self.assertEqual(default.history_hampel_mix, 0.0)
        self.assertEqual(json.dumps(default.as_manifest_fragment()), expected)
        self.assertEqual(json.dumps(explicit.as_manifest_fragment()), expected)

    def test_enabled_mix_is_bound_in_the_manifest(self) -> None:
        for mix in (0.2, 0.8, 1.0):
            with self.subTest(mix=mix):
                config = PPCHConfig(history_hampel_mix=mix)
                self.assertEqual(config.as_manifest_fragment()["history_hampel_mix"], mix)

    def test_nonfinite_or_out_of_range_mix_is_rejected(self) -> None:
        for mix in (-0.01, 1.01, math.inf, -math.inf, math.nan):
            with self.subTest(mix=mix), self.assertRaises(ValueError):
                PPCHConfig(history_hampel_mix=mix)
        with self.assertRaises(TypeError):
            PPCHConfig(history_hampel_mix=True)


class PPCHHistoryContributionTests(unittest.TestCase):
    def test_zero_mix_preserves_legacy_contributions_and_decisions(self) -> None:
        default = PPCHState(4)
        explicit = PPCHState(4, PPCHConfig(history_hampel_mix=0.0))
        masks = [True] * 4
        for scores in ([0.0, 1.0, 10.0, 1e50], [0.0, 0.0, 0.0, 10.0], [0.0] * 4):
            with self.subTest(scores=scores):
                first = default.update(scores, masks, masks)
                second = explicit.update(scores, masks, masks)
                self.assertEqual(first, second)
                self.assertEqual(default.history, explicit.history)
                self.assertEqual(default.previous_weights, explicit.previous_weights)
                self.assertEqual(default.history[-1], tuple(1.0 / (1.0 + score) for score in scores))

    def test_full_mix_does_not_reward_a_cook_rejected_report(self) -> None:
        state = PPCHState(4, PPCHConfig(history_hampel_mix=1.0))
        masks = [True] * 4

        decision = state.update([0.0, 0.0, 0.0, 10.0], masks, masks)

        self.assertFalse(decision.survivors[-1])
        self.assertEqual(decision.hampel_weights[-1], 0.0)
        self.assertEqual(state.history[-1], (1.0, 1.0, 1.0, 0.0))
        self.assertEqual(state.previous_weights, decision.final_weights)

    def test_full_mix_does_not_reward_a_hampel_rejected_report(self) -> None:
        config = PPCHConfig(cook_k=1_000_000, minimum_scale=1.0, history_hampel_mix=1.0)
        state = PPCHState(4, config)
        masks = [True] * 4

        decision = state.update([0.0, 0.0, 0.0, 5.0], masks, masks)

        self.assertTrue(decision.survivors[-1])
        self.assertEqual(decision.hampel_weights[-1], 0.0)
        self.assertEqual(state.history[-1], (1.0, 1.0, 1.0, 0.0))

    def test_soft_mix_keeps_proportional_quality_for_partial_and_zero_hampel_weights(self) -> None:
        config = PPCHConfig(cook_k=1_000_000, minimum_scale=1.0, history_hampel_mix=0.8)
        state = PPCHState(8, config)
        masks = [True] * 8

        decision = state.update([0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 5.0], masks, masks)

        self.assertEqual(decision.hampel_weights[5:], (0.75, 0.125, 0.0))
        self.assertEqual(state.history[-1][:5], (1.0,) * 5)
        self.assertAlmostEqual(state.history[-1][5], 4.0 / 15.0)
        self.assertAlmostEqual(state.history[-1][6], 0.06)
        self.assertAlmostEqual(state.history[-1][7], 1.0 / 30.0)

    def test_absent_or_rejected_reports_still_have_zero_quality(self) -> None:
        for mix in (0.0, 0.8, 1.0):
            with self.subTest(mix=mix):
                state = PPCHState(4, PPCHConfig(history_hampel_mix=mix))
                decision = state.update(
                    [0.0, 0.0, 0.0, 0.0],
                    [True, False, True, True],
                    [True, True, False, True],
                )
                self.assertTrue(decision.valid_update)
                self.assertEqual(state.history[-1], (1.0, 0.0, 0.0, 1.0))


class PPCHHistoryTransitionTests(unittest.TestCase):
    def test_preview_does_not_commit_quality_and_clone_can_advance_independently(self) -> None:
        state = PPCHState(4, PPCHConfig(history_hampel_mix=0.8))
        masks = [True] * 4
        state.update([0.0, 0.0, 0.0, 10.0], masks, masks)
        before = (state.round_count, state.history, state.previous_weights)

        preview = state.preview([0.0] * 4, masks, masks)
        clone = state.clone()
        clone.commit([0.0] * 4, masks, masks, preview)

        self.assertEqual((state.round_count, state.history, state.previous_weights), before)
        self.assertEqual(clone.history[-1], (1.0,) * 4)
        self.assertEqual(clone.round_count, state.round_count + 1)
        self.assertNotEqual(clone.history, state.history)

    def test_invalid_update_preserves_previous_weights_and_appends_zero_slot(self) -> None:
        state = PPCHState(4, PPCHConfig(history_hampel_mix=0.8))
        masks = [True] * 4
        state.update([0.0] * 4, masks, masks)
        previous = state.previous_weights

        decision = state.update([0.0] * 4, masks, [False] * 4)

        self.assertFalse(decision.valid_update)
        self.assertEqual(state.previous_weights, previous)
        self.assertEqual(state.history[-1], (0.0,) * 4)
        self.assertEqual(state.round_count, 2)

    def test_quality_still_uses_the_existing_window_and_decay(self) -> None:
        config = PPCHConfig(window_length=2, decay=0.5, history_hampel_mix=1.0)
        state = PPCHState(4, config)
        masks = [True] * 4
        state.update([0.0] * 4, masks, masks)
        state.update([0.0, 0.0, 0.0, 10.0], masks, masks)
        state.update([0.0] * 4, masks, masks)

        decision = state.preview([0.0] * 4, masks, masks)

        self.assertEqual(len(state.history), 2)
        self.assertEqual(state.history[0][-1], 0.0)
        self.assertEqual(state.history[1][-1], 1.0)
        self.assertAlmostEqual(decision.sliding_weights[-1], 2.0 / 3.0)

    def test_full_mix_allows_reentry_after_a_complete_zero_quality_window(self) -> None:
        config = PPCHConfig(window_length=2, history_hampel_mix=1.0)
        state = PPCHState(4, config)
        masks = [True] * 4
        for _ in range(config.window_length + 1):
            rejected = state.update([0.0, 0.0, 0.0, 10.0], masks, masks)
            self.assertEqual(rejected.hampel_weights[-1], 0.0)
        self.assertTrue(all(slot[-1] == 0.0 for slot in state.history))

        # 当前仍因过去质量为零而没有聚合权重，但正常报告能写回正历史贡献。
        recovered = state.update([0.0] * 4, masks, masks)
        self.assertTrue(recovered.valid_update)
        self.assertEqual(recovered.sliding_weights[-1], 0.0)
        self.assertEqual(recovered.final_weights[-1], 0.0)
        self.assertEqual(recovered.hampel_weights[-1], 1.0)
        self.assertEqual(state.history[-1][-1], 1.0)

        following = state.update([0.0] * 4, masks, masks)
        self.assertGreater(following.sliding_weights[-1], 0.0)
        self.assertGreater(following.final_weights[-1], 0.0)

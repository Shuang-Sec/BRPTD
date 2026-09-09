"""已验证残差左侧偏离惩罚的回归与旧结果兼容性测试。"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from dataclasses import asdict

from brptd.robustness import PPCHConfig, PPCHState


def _digest(value: object, *, sort_keys: bool = True) -> str:
    payload = json.dumps(value, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PPCHLowerTailConfigurationTests(unittest.TestCase):
    def test_zero_strength_retains_frozen_manifest_bytes(self) -> None:
        # 摘要在加入新参数之前从原实现采集，保留原字段顺序和数值类型。
        expected = "0a2cabd426cee4667ec5a4a28512ed5e903d0e3c0b32b13eeb4d3f8ccd56aef7"
        for config in (PPCHConfig(), PPCHConfig(lower_tail_strength=0.0)):
            self.assertEqual(config.lower_tail_strength, 0.0)
            self.assertNotIn("lower_tail_strength", config.as_manifest_fragment())
            self.assertEqual(_digest(config.as_manifest_fragment(), sort_keys=False), expected)

    def test_nonzero_strength_is_bound_to_candidate_manifest(self) -> None:
        configurations = [PPCHConfig(lower_tail_strength=value) for value in (0.0, 0.25, 1.0)]
        fragments = [config.as_manifest_fragment() for config in configurations]

        self.assertEqual(len({_digest(fragment) for fragment in fragments}), 3)
        self.assertEqual(fragments[1]["lower_tail_strength"], 0.25)
        self.assertEqual(fragments[2]["lower_tail_strength"], 1.0)
        for fragment in fragments:
            self.assertEqual(PPCHConfig(**fragment).as_manifest_fragment(), fragment)  # type: ignore[arg-type]

    def test_invalid_strength_is_rejected(self) -> None:
        for value in (-0.01, 1.01, math.inf, -math.inf, math.nan, True, False, "0.5", None):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                PPCHConfig(lower_tail_strength=value)  # type: ignore[arg-type]

    def test_support_threshold_is_optional_and_bound_when_nonzero(self) -> None:
        original = PPCHConfig(lower_tail_strength=1.0)
        zero = PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.0)
        guarded = PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.6)

        self.assertEqual(original.lower_tail_min_support, 0.0)
        self.assertEqual(original.as_manifest_fragment(), zero.as_manifest_fragment())
        self.assertNotIn("lower_tail_min_support", zero.as_manifest_fragment())
        self.assertEqual(guarded.as_manifest_fragment()["lower_tail_min_support"], 0.6)
        self.assertNotEqual(_digest(original.as_manifest_fragment()), _digest(guarded.as_manifest_fragment()))

    def test_invalid_support_threshold_is_rejected(self) -> None:
        for value in (-0.01, 1.01, math.inf, -math.inf, math.nan, True, False, "0.6", None):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                PPCHConfig(lower_tail_min_support=value)  # type: ignore[arg-type]


class PPCHLowerTailDecisionTests(unittest.TestCase):
    def test_zero_strength_retains_frozen_multiround_decisions(self) -> None:
        # 固定序列覆盖左侧异常、右侧异常、缺席、拒绝及历史窗口推进。
        rounds = (
            ([0.0, 10.0, 10.0, 10.0, 50.0], [True] * 5, [True] * 5),
            (
                [8.0, 8.0, 9.0, 200.0, 12.0],
                [True, True, True, False, True],
                [True, True, False, True, True],
            ),
            ([3.0, 4.0, 5.0, 6.0, 7.0], [True] * 5, [False] * 5),
            ([0.0] * 5, [True] * 5, [True] * 5),
        )
        expected = "a223588bfb6268f8ee71689345098eb3f3e67832e28cd52da250a014b25e08cf"
        for config in (PPCHConfig(), PPCHConfig(lower_tail_strength=0.0)):
            state = PPCHState(5, config)
            trace = []
            for scores, present, verified in rounds:
                decision = state.update(scores, present, verified)
                trace.append(
                    {
                        "decision": asdict(decision),
                        "history": state.history,
                        "previous_weights": state.previous_weights,
                        "round_count": state.round_count,
                    }
                )
            self.assertEqual(_digest(trace), expected)

    def test_zero_strength_preserves_extreme_finite_left_tail(self) -> None:
        # 有限输入标准化后可为负无穷，原单侧规则仍应将该侧偏离截为零。
        scores = [0.0, 1e308, 1e308, 1e308, 1e308]
        masks = [True] * 5
        for config in (PPCHConfig(), PPCHConfig(lower_tail_strength=0.0)):
            decision = PPCHState(5, config).preview(scores, masks, masks)

            self.assertEqual(decision.final_weights, (0.2,) * 5)
            self.assertEqual(decision.cook_distances, (0.0,) * 5)
            self.assertEqual(decision.hampel_weights, (1.0,) * 5)
            self.assertTrue(all(decision.survivors))

    def test_stale_low_residual_is_excluded_after_consensus_moves(self) -> None:
        # 公开参考为零，多数真实报告移至十，单个陈旧报告仍贴近旧参考。
        scores = [0.0] + [10.0] * 49
        masks = [True] * 50
        original = PPCHState(50).preview(scores, masks, masks)
        repaired = PPCHState(50, PPCHConfig(lower_tail_strength=1.0)).preview(scores, masks, masks)

        self.assertGreater(original.final_weights[0], 0.0)
        self.assertFalse(repaired.survivors[0])
        self.assertEqual(repaired.final_weights[0], 0.0)
        self.assertTrue(all(repaired.survivors[1:]))
        self.assertTrue(all(math.isclose(weight, 1.0 / 49.0) for weight in repaired.final_weights[1:]))

    def test_hampel_suppresses_low_outlier_when_cook_allows_it(self) -> None:
        config = PPCHConfig(cook_k=1_000_000.0, minimum_scale=1.0, lower_tail_strength=1.0)
        masks = [True] * 5
        decision = PPCHState(5, config).preview([0.0, 10.0, 10.0, 10.0, 10.0], masks, masks)

        self.assertTrue(all(decision.survivors))
        self.assertEqual(decision.hampel_weights, (0.0, 1.0, 1.0, 1.0, 1.0))
        self.assertEqual(decision.final_weights, (0.0, 0.25, 0.25, 0.25, 0.25))

    def test_partial_strength_reduces_lower_tail_without_changing_upper_tail(self) -> None:
        masks = [True] * 6
        lower_weights = []
        upper_weights = []
        for strength in (0.1, 0.2, 0.4, 1.0):
            config = PPCHConfig(cook_k=1_000_000.0, minimum_scale=1.0, lower_tail_strength=strength)
            decision = PPCHState(6, config).preview([0.0, 10.0, 10.0, 10.0, 10.0, 11.0], masks, masks)
            lower_weights.append(decision.hampel_weights[0])
            upper_weights.append(decision.hampel_weights[-1])

        self.assertEqual(lower_weights, [1.0, 0.75, 0.125, 0.0])
        self.assertEqual(upper_weights, [1.0] * 4)

    def test_screening_is_invariant_to_a_common_residual_shift(self) -> None:
        masks = [True] * 6
        scores = [0.0, 10.0, 10.0, 10.0, 12.0, 30.0]
        for strength in (0.25, 1.0):
            state = PPCHState(6, PPCHConfig(lower_tail_strength=strength))
            original = state.preview(scores, masks, masks)
            shifted = state.preview([value + 100.0 for value in scores], masks, masks)

            self.assertEqual(original.final_weights, shifted.final_weights)
            self.assertEqual(original.cook_distances, shifted.cook_distances)
            self.assertEqual(original.hampel_weights, shifted.hampel_weights)
            self.assertEqual(original.survivors, shifted.survivors)
            self.assertEqual(original.stage1_scale, shifted.stage1_scale)
            self.assertEqual(original.stage2_scale, shifted.stage2_scale)
            self.assertEqual(state.history, ())

    def test_invalid_and_missing_scores_do_not_move_the_accepted_center(self) -> None:
        state = PPCHState(5, PPCHConfig(lower_tail_strength=1.0))
        decision = state.preview(
            [10.0, 10.0, 10.0, 0.0, 1_000_000.0],
            [True, True, True, True, False],
            [True, True, True, False, True],
        )

        self.assertEqual(decision.stage1_center, 10.0)
        self.assertEqual(decision.stage2_center, 10.0)
        self.assertEqual(decision.final_weights, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0))
        self.assertEqual(decision.survivors, (True, True, True, False, False))

    def test_all_rejected_reports_advance_zero_history_without_update(self) -> None:
        state = PPCHState(3, PPCHConfig(lower_tail_strength=1.0))
        state.update([1.0] * 3, [True] * 3, [True] * 3)
        previous = state.previous_weights
        decision = state.update([0.0, 100.0, 1000.0], [True] * 3, [False] * 3)

        self.assertFalse(decision.valid_update)
        self.assertEqual(decision.final_weights, (0.0,) * 3)
        self.assertIsNone(decision.stage1_center)
        self.assertIsNone(decision.stage2_center)
        self.assertEqual(state.previous_weights, previous)
        self.assertEqual(state.history[-1], (0.0,) * 3)
        self.assertEqual(state.round_count, 2)

    def test_two_sided_screening_preserves_verified_history_semantics(self) -> None:
        state = PPCHState(5, PPCHConfig(lower_tail_strength=1.0))
        masks = [True] * 5
        decision = state.update([0.0, 10.0, 10.0, 10.0, 10.0], masks, masks)

        self.assertFalse(decision.survivors[0])
        self.assertEqual(state.history[0], (1.0, 1.0 / 11.0, 1.0 / 11.0, 1.0 / 11.0, 1.0 / 11.0))


class PPCHLowerTailSupportTests(unittest.TestCase):
    def test_split_residual_groups_fall_back_to_single_sided_screening(self) -> None:
        # 模拟到场者中的近半低残差簇，以及两个相近但互不紧密的高残差簇。
        scores = [1.0] * 4 + [50.0] + [52.0] * 4
        masks = [True] * len(scores)
        single = PPCHState(len(scores)).preview(scores, masks, masks)
        two_sided = PPCHState(len(scores), PPCHConfig(lower_tail_strength=1.0)).preview(scores, masks, masks)
        guarded = PPCHState(len(scores), PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.6)).preview(
            scores, masks, masks
        )

        self.assertFalse(any(two_sided.survivors[:4]))
        self.assertTrue(all(single.survivors[:4]))
        self.assertEqual(guarded, single)

    def test_tight_majority_retains_two_sided_suppression(self) -> None:
        scores = [0.0] + [10.0] * 4
        masks = [True] * 5
        expected = PPCHState(5, PPCHConfig(lower_tail_strength=1.0)).preview(scores, masks, masks)
        guarded = PPCHState(5, PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.8)).preview(
            scores, masks, masks
        )

        self.assertEqual(guarded, expected)
        self.assertEqual(guarded.final_weights[0], 0.0)

    def test_support_fraction_uses_only_present_and_verified_reports(self) -> None:
        # 拒绝或缺席的低残差不得进入支持度分母，有效同簇报告支持度为三分之四。
        scores = [0.0, 10.0, 10.0, 10.0, 0.0, 0.0]
        state = PPCHState(6, PPCHConfig(lower_tail_strength=1.0, lower_tail_min_support=0.75))
        decision = state.preview(
            scores,
            [True, True, True, True, True, False],
            [True, True, True, True, False, True],
        )

        self.assertEqual(decision.final_weights, (0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0))
        self.assertEqual(decision.stage1_center, 10.0)

    def test_support_gate_is_shared_with_second_stage_after_hard_filtering(self) -> None:
        # 首阶段剔除高侧大值后幸存簇变紧，也不能重开已关闭的低侧惩罚。
        scores = [0.0] + [10.0] * 3 + [30.0] * 2
        masks = [True] * 6
        config = PPCHConfig(cook_k=0.1, minimum_scale=0.5)
        single = PPCHState(6, config).preview(scores, masks, masks)
        guarded = PPCHState(
            6,
            PPCHConfig(cook_k=0.1, minimum_scale=0.5, lower_tail_strength=1.0, lower_tail_min_support=0.6),
        ).preview(scores, masks, masks)

        self.assertTrue(single.survivors[0])
        self.assertFalse(any(single.survivors[-2:]))
        self.assertEqual(guarded, single)

    def test_gate_does_not_change_original_single_sided_rule(self) -> None:
        scores = [1.0] * 4 + [50.0] + [52.0] * 4
        masks = [True] * len(scores)
        expected = PPCHState(len(scores)).preview(scores, masks, masks)
        guarded = PPCHState(len(scores), PPCHConfig(lower_tail_min_support=1.0)).preview(scores, masks, masks)

        self.assertEqual(guarded, expected)

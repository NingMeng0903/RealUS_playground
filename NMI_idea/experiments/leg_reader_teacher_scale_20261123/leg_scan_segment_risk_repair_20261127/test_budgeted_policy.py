"""Synthetic regression tests for the bounded v15 policy primitives."""

from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
import budgeted_policy as bp


@dataclass(frozen=True)
class _Path:
    ticks: int
    distance_mm: float


@dataclass(frozen=True)
class _Action:
    key: tuple
    path: _Path


class BudgetedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.spec = bp.BudgetSpec(10.0, 100.0, reserve_time_s=2.0, reserve_distance_mm=20.0)

    def test_actual_cost_and_public_budget_features(self):
        state = bp.BudgetState(self.spec, elapsed_s=2.0, distance_mm=10.0)
        self.assertEqual(len(state.public_features()), len(state.FEATURE_NAMES))
        self.assertAlmostEqual(state.public_feature_dict()["remaining_time_s_ratio"], .8)
        cost = bp.actual_execution_cost({"start_tick": 20, "end_tick": 25, "travel_mm": 12.5})
        self.assertTrue(cost.observed)
        self.assertAlmostEqual(cost.time_s, .5)
        self.assertAlmostEqual(state.consume(cost).elapsed_s, 2.5)
        with self.assertRaises(ValueError):
            state.consume(bp.ActionCost(.1, 1.))
        with self.assertRaises(ValueError):
            bp.actual_execution_cost({"path": _Path(1, 2.)})

    def test_screen_menu_uses_reserve_and_physical_callback(self):
        actions = (_Action((1, "short"), _Path(10, 10.)),
                   _Action((2, "too_long"), _Path(90, 10.)),
                   _Action((3, "bad_pose"), _Path(1, 1.)))
        admitted, rejected = bp.screen_action_menu(
            (None, *actions), bp.BudgetState(self.spec),
            cost_fn=lambda action: bp.ActionCost(1., 1.) if action is None else bp.planned_action_cost(action),
            legal_fn=lambda action: action is None or action.key != (3, "bad_pose"),
        )
        self.assertEqual([x.key for x in admitted], [(0, "continue_or_submit"), (1, "short")])
        self.assertEqual({x.key for x in rejected}, {(2, "too_long"), (3, "bad_pose")})
        self.assertEqual(rejected[0].reason, "budget_reserve_guard")

    def test_v15_controller_adapter_preserves_public_vectors(self):
        actions = (_Action((1, "a"), _Path(2, 2.)), _Action((2, "b"), _Path(4, 4.)))

        class Controller:
            def menu(self, live, read, seen):
                return actions

            def vectors(self, live, read, choices):
                return np.arange(len(choices) * 3, dtype=np.float32).reshape(len(choices), 3)

        result = bp.screen_v15_menu(
            Controller(), object(), object(), (), bp.BudgetState(self.spec),
            continue_cost=bp.ActionCost(.5, 1.),
        )
        self.assertEqual(result.actions, (None, *actions))
        np.testing.assert_array_equal(result.action_features[0], [0., 1., 2.])
        self.assertEqual(result.budget_features.shape, (len(bp.BudgetState.FEATURE_NAMES),))

    def test_hard_budget_terminal_score_is_finite_and_strict(self):
        grade = {"completed_legal": True, "strict": True, "selected_ids": [0, 0, 0, 0, 0, 0]}
        score = bp.hard_budget_terminal_score(grade, elapsed_s=9.9, distance_mm=99., budget=self.spec)
        self.assertTrue(score.strict)
        self.assertEqual(score.reason, "strict_within_hard_budget")
        late = bp.hard_budget_terminal_score(grade, elapsed_s=10.1, distance_mm=1., budget=self.spec)
        self.assertFalse(late.strict)
        self.assertEqual(late.reason, "time_budget_exceeded")
        malformed = bp.hard_budget_terminal_score(grade, elapsed_s=np.nan, distance_mm=1., budget=self.spec)
        self.assertFalse(malformed.strict)
        self.assertEqual(malformed.utility, -np.inf)
        wrong_grade = {"completed_legal": True, "strict": True, "selected_ids": [0, 1]}
        self.assertFalse(bp.hard_budget_terminal_score(
            wrong_grade, elapsed_s=1., distance_mm=1., budget=self.spec).strict)

    def test_paired_advantages_aggregate_before_weighting(self):
        rows = []
        features = np.array([.3, .7], dtype=np.float32)
        for noise, reference, first, second in (("n0", 0., .8, .2), ("n1", 0., .4, .6)):
            rows.extend((
                bp.PairedOutcome("h", "continue", noise, reference, features),
                bp.PairedOutcome("h", "a", noise, first, features),
                bp.PairedOutcome("h", "b", noise, second, features),
            ))
        labels = bp.aggregate_paired_advantages(rows, expected_action_ids={"h": ("continue", "a", "b")})
        by_action = {row.action_id: row for row in labels}
        self.assertAlmostEqual(by_action["a"].advantage, .6)
        self.assertAlmostEqual(by_action["b"].advantage, .4)
        self.assertIn("continue", by_action)
        self.assertAlmostEqual(sum(row.weight for row in labels), 1.)
        self.assertEqual(bp.rank_public_actions(labels, "h", ("a", "b")), "a")
        targets = bp.masked_soft_targets([[0., .6, .4], [0., 1., -1.]],
                                         mask=np.array([[True, True, True], [True, False, True]]))
        np.testing.assert_allclose(targets.sum(axis=1), 1.)
        self.assertEqual(targets[1, 1], 0.)
        changed = list(rows)
        changed[-1] = bp.PairedOutcome("h", "b", "n1", .6, np.array([.3, .8], dtype=np.float32))
        with self.assertRaises(ValueError):
            bp.aggregate_paired_advantages(changed)
        missing = rows[:-1]
        with self.assertRaises(ValueError):
            bp.aggregate_paired_advantages(missing)

    def test_asymmetric_actor_critic_has_no_cross_gradients(self):
        if bp.torch is None:
            self.skipTest("torch unavailable")
        torch = bp.torch
        model = bp.AsymmetricHistoryActorCritic(5, 3, 2, action_feature_dim=4, hidden=16)
        public = torch.randn(4, 5)
        actions = torch.randn(4, 3, 4)
        privileged = torch.randn(4, 2)
        result = model.gradient_separation_check(public, actions, torch.tensor([0, 1, 2, 0]), privileged,
                                                  torch.randn(4))
        self.assertEqual(result, {"critic_does_not_update_actor": True, "actor_does_not_update_critic": True})
        target = torch.softmax(torch.randn(4, 3), dim=1)
        self.assertTrue(torch.isfinite(model.actor_soft_target_loss(public, actions, target)).item())
        actor_a = model.actor_logits(public, actions)
        actor_b = model.actor_logits(public, actions)
        torch.testing.assert_close(actor_a, actor_b)


if __name__ == "__main__":
    unittest.main()

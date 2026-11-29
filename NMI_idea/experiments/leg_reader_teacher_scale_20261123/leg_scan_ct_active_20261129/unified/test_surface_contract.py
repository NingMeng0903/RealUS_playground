"""Synthetic regressions for capture and calibrated scoring boundaries."""
from types import SimpleNamespace
import unittest

import numpy as np

from .capture import advance_common, finish_route, review_forks
from .policy_env import (
    ACTIONS, FRAME_SHAPE, K, ROLE_SIDE, ROLE_TARGET, SITES, SurfaceEpisode,
)
from .reader_data import stop_failed_cue_histories


class SurfaceContractTest(unittest.TestCase):
    def setUp(self):
        self.episode = SurfaceEpisode.__new__(SurfaceEpisode)
        self.episode.case = SimpleNamespace(task="full")
        self.episode.done = False
        self.episode.side_enabled = True
        self.episode.side_present = True
        self.episode.query_site = 0
        self.shape = (*FRAME_SHAPE, K)
        self.episode.public = {"valid": np.zeros(self.shape, dtype=bool)}
        self.episode.private = {
            "error_mm": np.zeros(self.shape),
            "target_mask": np.zeros(self.shape, dtype=bool),
            "side_target": np.zeros(self.shape, dtype=bool),
            "near_query_junction": np.zeros(self.shape, dtype=bool),
        }

    def test_terminal_capture_has_no_legal_followup(self):
        self.episode.done = True
        self.episode._plan_cache = (object(),) * len(ACTIONS)
        self.assertEqual(self.episode.plans(), (None,) * len(ACTIONS))
        advance_common(self.episode, None, diversify=True)
        self.assertIsNone(review_forks(self.episode, None))
        finish_route(self.episode)

    def test_two_side_frames_must_both_be_near_the_junction(self):
        e = self.episode
        e.order = np.zeros(self.shape[:2], dtype=int)
        e.order[0, 0] = 1
        key = (0, 0, slice(2), 0)
        e.public["valid"][key] = True
        e.private["side_target"][key] = True
        e.private["near_query_junction"][0, 0, 0, 0] = True
        output = {
            "accepted": np.ones((1, SITES, 2), dtype=bool),
            "address": np.tile([0, K], (1, SITES, 2, 1)),
        }
        self.assertEqual(e.side_delivery(output), (False, True, "delivery"))
        e.private["near_query_junction"][key] = True
        self.assertEqual(e.side_delivery(output), (True, False, "delivery"))

    def test_potential_does_not_average_over_clutter(self):
        e = self.episode
        width = int(np.prod(self.shape[1:]))
        posterior = np.zeros((1, SITES, 2, width + 1))
        visible = np.zeros((1, SITES, width), dtype=bool)
        e.prediction = lambda: SimpleNamespace(hypothesis_probability=posterior, visible=visible)
        e.public["valid"][0, 0, 0, :2] = True
        e.private["near_query_junction"][0, 0, 0, 1] = True
        e.private["target_mask"][0, 0, 0, 0] = True
        e.private["side_target"][0, 0, 0, 1] = True
        posterior[0, 0, ROLE_TARGET, 0] = .7
        posterior[0, 0, ROLE_SIDE, 1] = .5
        visible[0, 0, :2] = True
        potential = e.potential()
        self.assertAlmostEqual(potential, 1.2 / 7)
        e.public["valid"][0, 0, 0, 2:] = True
        visible[0, 0, 2:K] = True
        self.assertAlmostEqual(e.potential(), potential)
        e.done = True
        self.assertEqual(e.potential(), 0.)

    def test_legacy_failed_handoff_drops_post_terminal_ranks(self):
        ranks = np.zeros((3, *self.shape[:2]), dtype=int)
        ranks[:, 0, 0] = 1
        ranks[:, 1, 0] = 2
        source = {
            "anchor_valid": np.array([False, False, True]),
            "cue_offered": np.array([True, False, True]),
        }
        order = {"active_order": ranks.copy(), "repeat_order": ranks.copy()}
        matched = np.ones(3, dtype=bool)
        partners = np.array([1, -1, 0])
        stop_failed_cue_histories(source, order, matched, partners)
        for history in order.values():
            np.testing.assert_array_equal(history[:, 0, 0], [1, 1, 1])
            np.testing.assert_array_equal(history[:, 1, 0], [0, 2, 2])
        np.testing.assert_array_equal(matched, [False, True, True])
        np.testing.assert_array_equal(partners, [-1, -1, -1])

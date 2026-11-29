"""Synthetic regressions for capture and calibrated scoring boundaries."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .capture import advance_common, finish_route, review_forks
from .reader import FRAMES, PROGRAMS, ROLES, SITES, candidate_evidence
from .reader_geometry import kirchhoff_spectrum, plausible_chart
from .policy_env import (
    ACTIONS, FRAME_SHAPE, K, ROLE_SIDE, ROLE_TARGET, SurfaceEpisode,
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

    def test_proximal_chart_extension_covers_st0_and_matches_jacobian(self):
        class FakeChart:
            world_vertices_mm = np.asarray([
                [-10., -580.1, -10.], [10., -580.1, -10.],
                [-10., -580.1, 10.], [10., -580.1, 10.],
                [-10., -600.1, -10.], [10., -600.1, -10.],
                [-10., -600.1, 10.], [10., -600.1, 10.],
            ])
            _base_world = world_vertices_mm.copy()
            _base_label = np.asarray([
                [-2.356, -5.801, .4], [-0.785, -5.801, .4],
                [2.356, -5.801, .4], [0.785, -5.801, .4],
                [-2.356, -6.001, .4], [-0.785, -6.001, .4],
                [2.356, -6.001, .4], [0.785, -6.001, .4],
            ])
            _jacobian = np.broadcast_to(np.diag([1., .01, 1.]), (8, 3, 3)).copy()

            def encode(self, points):
                points = np.asarray(points)
                labels = np.zeros((*points.shape[:-1], 3), np.float64)
                jac = np.zeros((*points.shape[:-1], 3, 3), np.float64)
                support = (
                    (points[..., 1] <= -580.1) & (points[..., 1] >= -600.1)
                    & (np.abs(points[..., 0]) <= 10.) & (np.abs(points[..., 2]) <= 10.)
                )
                radius = np.linalg.norm(points[..., (0, 2)], axis=-1)
                jac[..., 0, 0] = -points[..., 2] / radius ** 2
                jac[..., 0, 2] = points[..., 0] / radius ** 2
                jac[..., 1, 1] = .01
                jac[..., 2, 0] = points[..., 0] / (10. * radius)
                jac[..., 2, 2] = points[..., 2] / (10. * radius)
                labels[..., 0] = np.arctan2(points[..., 2], points[..., 0])
                labels[..., 1] = points[..., 1] / 100.
                labels[..., 2] = radius / 10.
                return labels, jac, support

        points = np.asarray([[7., -580.1, 7.], [7., -580.1 + 1.e-5, 7.],
                             [7., -565., 7.], [7., -515., 7.]])
        with patch("unified.reader_geometry.shaft_chart", return_value=FakeChart()):
            labels, jac, support, extension = plausible_chart(
                points[None], np.ones((1, 4), bool), return_extrapolated=True,
            )
            for point, expected in zip(points[2:], jac[0, 2:], strict=True):
                basis = .01 * np.eye(3)
                plus, _, _ = plausible_chart(point + basis, np.ones(3, bool))
                minus, _, _ = plausible_chart(point - basis, np.ones(3, bool))
                np.testing.assert_allclose((plus - minus).T / .02, expected, atol=4.e-5)
        self.assertEqual(support.shape, (1, 4))
        self.assertTrue(support.all())
        np.testing.assert_array_equal(extension[0], [False, True, True, True])
        np.testing.assert_allclose(labels[0, 0], labels[0, 1], atol=2.e-6)

    def test_side_candidate_prefers_junction_supported_pair(self):
        rows = PROGRAMS * FRAMES
        probabilities = torch.zeros((1, SITES, rows, len(ROLES)))
        junction = torch.zeros((1, SITES, rows))
        # Program 2 has higher identity probability but weak junction support.
        first_pair = [2 * FRAMES + i for i in (0, 1)]
        probabilities[0, 0, first_pair, 1] = .90
        junction[0, 0, first_pair] = .10
        # Program 3 is the physically supported side pair.
        second_pair = [3 * FRAMES + i for i in (0, 1)]
        probabilities[0, 0, second_pair, 1] = .72
        junction[0, 0, second_pair] = .95
        prediction = SimpleNamespace(
            probabilities=probabilities,
            junction_probability=junction,
            request=torch.ones((1, SITES, 2)),
            hypothesis_probability=torch.zeros((1, SITES, 2, rows + 1)),
        )
        score, address = candidate_evidence(prediction)
        self.assertEqual(int(address[0, 0, 1, 0]) // FRAMES, 3)
        self.assertGreater(float(score[0, 0, 1]), 0.)

    def test_kirchhoff_sparse_isolated_vertices_are_finite_and_zero(self):
        conductance = torch.zeros((16, 64, 64))
        length = torch.ones_like(conductance)
        features, diffusion = kirchhoff_spectrum(conductance, length)
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue(torch.isfinite(diffusion).all())
        self.assertEqual(float(features[..., 0].sum()), 0.)
        self.assertEqual(float(diffusion.abs().sum()), 0.)

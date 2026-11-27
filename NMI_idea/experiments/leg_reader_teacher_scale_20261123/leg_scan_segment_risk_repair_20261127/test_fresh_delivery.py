import tempfile
import unittest
from pathlib import Path

import numpy as np

from fresh_delivery import (DESIGN_WIDTH, HarmonicTetraField, _ipe, _registered_ipe,
                            features, per_pulse_support, pulse_assignment)


class FreshDeliveryTests(unittest.TestCase):
    def test_dense_pulse_cannot_buy_multiple_votes(self):
        locations = np.array([[0., 0., 0.], [1., 0., 0.], [1.2, 0., 0.]])
        support, _ = per_pulse_support(locations, np.array([0, 1, 1]), 3)
        same, _ = per_pulse_support(locations[:2], np.array([0, 1]), 3)
        self.assertAlmostEqual(support[0], same[0])

    def test_partial_assignment_has_finite_track_capacity_and_clutter(self):
        logits = np.array([[0., -10., -8.], [0., -10., -8.], [-20., -20., -20.], [-1., -1., 0.]])
        transport = pulse_assignment(logits)
        np.testing.assert_allclose(transport.sum(axis=1), np.ones(4), atol=2.e-4)
        self.assertTrue(np.all(transport[:, :3].sum(axis=0) <= 1. + 1.e-12))
        self.assertGreater(transport[2, 3], .99)
        self.assertGreater(transport[3, 2], transport[3, 0])

    def test_real_tetra_inverse_wraps_periodic_labels_and_masks_outside(self):
        world = np.diag([.01, .01, .01])
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / 'tet.npz'
            np.savez(asset, harmonic_vertices=np.r_[np.zeros((1, 3)), world], harmonic_tets=[[0, 1, 2, 3]],
                     harmonic_theta=[2. * np.pi - .1, .1, 2. * np.pi - .1, 2. * np.pi - .1],
                     harmonic_h=[.1, .1, .9, .1], harmonic_d=[0., 0., 0., .8])
            chart = HarmonicTetraField(asset)
        theta, h, d = [2. * np.pi - .06, .26, .16]
        xi, jac = chart.encode(np.array([2., 2., 2.]))
        np.testing.assert_allclose(xi, [theta, h, d])
        np.testing.assert_allclose(jac, np.diag([.02, .08, .08]))
        self.assertIsNone(chart.encode(np.array([5., 5., 5.])))
        low = _registered_ipe((xi, jac), (xi, jac), np.eye(3), np.eye(3))
        high = _registered_ipe((xi, jac), (xi, jac), np.eye(3) * 4, np.eye(3))
        self.assertEqual(low[0], 1.)
        self.assertLess(np.linalg.norm(high[1:]), np.linalg.norm(low[1:]))

    def test_delivery_positions_are_relative_and_width_stable(self):
        plane = np.eye(3)
        image = [[0.1, 10.], [4.5, 10.]]
        packet = {'origin_mm': [0., 0., 0.], 'station': 100, 'sector': 0, 'material_contact': None,
                  'frames': [{'image_mm': image, 'quality': .8, 'plane': plane} for _ in range(2)]}
        belief = {'objects': [('A', 1), ('B', 1)], 'weights': [.6, .3],
                  'centers': [[0., 0., 10.], [4., 0., 10.]], 'tangents': [[0., 1., 0.], [0., 1., 0.]],
                  'probabilities': [.6, .3, .1]}
        original = features(packet, belief, [], plane)
        shift = np.array([17., -225., 43.])
        translated = features(dict(packet, origin_mm=shift), dict(belief, centers=belief['centers'] + shift), [], plane)
        self.assertEqual(original.features.shape[-1], DESIGN_WIDTH)
        self.assertFalse(original.material_supported.any())
        np.testing.assert_allclose(original.features, translated.features)
        np.testing.assert_allclose(_ipe(np.zeros(3), np.zeros((3, 3)))[:9], np.zeros(9))


if __name__ == '__main__':
    unittest.main()

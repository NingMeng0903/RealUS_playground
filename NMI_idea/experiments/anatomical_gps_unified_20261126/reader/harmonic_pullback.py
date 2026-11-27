"""Strict inverse of the neutral material harmonic atlas.

The reader uses the material chart as a gauge-fixed coordinate system.  This
module provides the small, explicit bridge needed by diagnostics that start
with a neutral ``SMPL-X beta=0`` world point.  It evaluates the sealed shaft
tetrahedra after the same neutral-shape LBS extension used by
``SMPLXLegKinematics`` and inverts only containing, non-folded tetrahedra.

The inverse is deliberately conservative.  A point outside the registered
shaft, on a degenerate cell, or in two cells with incompatible material
addresses is returned as unsupported.  No nearest-vertex snap or extrapolation
is performed.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from sim.smplx_dynamic_atlas import SMPLXLegKinematics, _TAU, _skin_stencil

from .belief_ipe import wrap_angle


_BARY_TOL = 2.0e-9
_LABEL_TOL = 2.0e-8
_VOLUME_REL_TOL = 1.0e-12


def _edges(vertices):
    return np.swapaxes(vertices[:, 1:] - vertices[:, :1], -1, -2)


class HarmonicPullback:
    """Map neutral beta-zero world points back into native harmonic labels.

    Parameters
    ----------
    kinematics:
        An initialized :class:`SMPLXLegKinematics`.  Its sealed atlas and
        attachment arrays are used directly, so the coordinate convention is
        exactly the one used by the simulator.

    Notes
    -----
    The precomputation is performed at ``q=(0,0,0,0)`` and neutral
    ``beta=0``.  Returned Jacobians have rows ``(theta, h, d)`` and columns
    world ``(x, y, z)`` in millimetres.
    """

    def __init__(self, kinematics: SMPLXLegKinematics):
        reference_points = kinematics._atlas_points_m
        tets = kinematics.atlas.harmonic_tets
        # This is the exact interior-shape extension used in
        # SMPLXLegKinematics.forward_pose(material_coordinates=...).
        neighbors, stencil = _skin_stencil(kinematics._reference.skin_tree, reference_points)
        displacement = (kinematics._neutral.vertices_m[neighbors]
                        - kinematics._reference.vertices_m[neighbors])
        neutral_points = reference_points + np.einsum("nk,nkc->nc", stencil, displacement)
        transforms, _ = kinematics._joint_transforms(np.zeros(4, dtype=np.float64),
                                                      kinematics._neutral.joints_m)
        world_m, _, _ = kinematics._skin(neutral_points, kinematics._atlas_weights, transforms)
        self.world_vertices_mm = world_m * 1000.
        world = self.world_vertices_mm[tets]
        world_edges = _edges(world)
        reference_volume = np.linalg.det(_edges(reference_points[tets] * 1000.))
        world_volume = np.linalg.det(world_edges)
        scale = max(float(np.median(np.abs(reference_volume))), np.finfo(float).tiny)
        floor = max(_VOLUME_REL_TOL * scale, 1.0e-12)
        orientation_ok = (np.isfinite(reference_volume) & np.isfinite(world_volume)
                          & (np.abs(reference_volume) > floor)
                          & (np.abs(world_volume) > floor)
                          & (np.sign(reference_volume) == np.sign(world_volume)))

        # Build one affine inverse per orientation-preserving cell.  Labels
        # are unwrapped independently per cell to make seam-crossing maps
        # linear.  The KD-tree radius is conservative: every cell containing
        # a query has its centroid within its farthest-vertex radius.
        self.valid_tet_ids = np.flatnonzero(orientation_ok)
        if not len(self.valid_tet_ids):
            raise ValueError("neutral beta-zero atlas has no valid oriented tetrahedra")
        accepted = world[orientation_ok]
        labels = kinematics._labels[tets[orientation_ok]]
        labels[:, 1:, 0] = labels[:, :1, 0] + wrap_angle(labels[:, 1:, 0] - labels[:, :1, 0])
        self._base_label = labels[:, 0].copy()
        self._base_world = accepted[:, 0].copy()
        self._inverse = np.linalg.inv(world_edges[orientation_ok])
        self._jacobian = _edges(labels) @ self._inverse
        self._centroids = accepted.mean(axis=1)
        self._radii = np.linalg.norm(accepted - self._centroids[:, None], axis=-1).max(axis=1)
        self._tree = cKDTree(self._centroids)
        self._query_radius = float(self._radii.max()) + _BARY_TOL
        self.scope = {
            "coordinate_frame": "SMPL-X neutral beta=0 world XYZ in millimetres",
            "label_order": ("theta_rad", "h_unitless", "d_unitless"),
            "vertex_count": int(len(reference_points)),
            "tet_count": int(len(tets)),
            "accepted_tet_count": int(len(self.valid_tet_ids)),
            "reference_volume_floor": float(floor),
            "query_radius_mm": self._query_radius,
        }

    def encode(self, points_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(labels, dlabels_dXYZ, valid)`` for arbitrary point batches.

        Unsupported points retain their input batch shape with NaN labels and
        Jacobians and ``False`` validity.  A point lying in a shared face is
        accepted deterministically when adjacent tetrahedra agree on its
        continuous material address.  Geometric overlaps with incompatible
        addresses are masked as unsupported.
        """

        points = np.asarray(points_mm, dtype=np.float64)
        if points.ndim == 0 or points.shape[-1] != 3:
            raise ValueError("points_mm must have shape (..., 3)")
        flat = points.reshape(-1, 3)
        labels = np.full((len(flat), 3), np.nan, dtype=np.float64)
        jacobians = np.full((len(flat), 3, 3), np.nan, dtype=np.float64)
        valid = np.zeros(len(flat), dtype=bool)

        finite = np.flatnonzero(np.isfinite(flat).all(axis=1))
        nearby = self._tree.query_ball_point(flat[finite], self._query_radius, return_sorted=True)
        for index, group in zip(finite, nearby, strict=True):
            point = flat[index]
            candidates = np.asarray(group, dtype=np.intp)
            radius_ok = np.linalg.norm(point - self._centroids[candidates], axis=1) <= self._radii[candidates] + _BARY_TOL
            candidates = candidates[radius_ok]
            delta = point - self._base_world[candidates]
            tail = np.einsum('nij,nj->ni', self._inverse[candidates], delta)
            contains = (tail >= -_BARY_TOL).all(axis=1) & (tail.sum(axis=1) <= 1. + _BARY_TOL)
            ids = candidates[contains]
            if not ids.size:
                continue
            local_labels = self._base_label[ids] + np.einsum('nij,nj->ni', self._jacobian[ids], delta[contains])
            differences = local_labels - local_labels[:1]
            differences[:, 0] = wrap_angle(differences[:, 0])
            if (np.abs(differences) > _LABEL_TOL).any():
                # Distinct material addresses overlap in the deformed atlas.
                continue
            labels[index] = local_labels[0]
            labels[index, 0] %= _TAU
            jacobians[index] = self._jacobian[ids[0]]
            valid[index] = True

        return labels.reshape(points.shape), jacobians.reshape(points.shape[:-1] + (3, 3)), valid.reshape(points.shape[:-1])


__all__ = ["HarmonicPullback"]

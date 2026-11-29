"""Large, smooth vascular deformations inside the neutral leg skin envelope.

This challenge deforms the vessels relative to skin and bone before applying
SMPL-X shape and pose. All endpoints of a junction move through the same map.
No policy scores enter the map or the choice of the held-out parents.
"""
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


Y_GRID = np.arange(-1370., -422., 4.)
ANGLES = np.linspace(-np.pi, np.pi, 145)


@lru_cache(maxsize=1)
def skin_profile(rig):
    from ct_capture import aperture, point_at_height, section

    mesh = (rig.neutral.vertices_m[rig.skin_ids] * 1000.)[rig.skin_faces]
    low, high = mesh[:, :, 1].min(1), mesh[:, :, 1].max(1)
    radii = np.empty((len(Y_GRID), len(ANGLES)))
    origin = np.zeros(2)
    outward = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
    for row, height in enumerate(Y_GRID):
        center = point_at_height(rig.joints, height)
        edges = section(mesh[(low <= height + .001) & (high >= height - .001)],
                        center, np.eye(3))
        radii[row] = [aperture(origin, direction, edges) for direction in outward]
        radii[row, -1] = radii[row, 0]
    # The grid extends past the distal end of the asset. Fill unavailable
    # grid points by axial interpolation on the same ray, not another vessel.
    for column in range(len(ANGLES)):
        finite = np.isfinite(radii[:, column]) & (radii[:, column] > 1.)
        if finite.sum() < 2:
            raise RuntimeError('Insufficient sampled skin intersections')
        radii[:, column] = np.interp(Y_GRID, Y_GRID[finite], radii[finite, column])
    return RegularGridInterpolator((Y_GRID, ANGLES), radii, bounds_error=True)


def warp_held_geometry(geometry, rig, variant, *, train_geometry_smoke=False, development_split=None):
    splits = json.loads(Path(__file__).with_name('split_manifest.json').read_text())
    if development_split not in (None, 'train', 'tune', 'calibration', 'validate'):
        raise ValueError('Unknown CT development or validation partition')
    if train_geometry_smoke and development_split not in (None, 'train'):
        raise ValueError('Smoke geometries must come from training parents')
    split = 'train' if train_geometry_smoke else development_split or 'stress_test'
    permitted = splits[split]
    if geometry.parent not in permitted:
        raise ValueError('Stress warp and parent allocation disagree')
    q = geometry.xyz.astype(float)
    radius_at = skin_profile(rig)
    joints = rig.joints[np.argsort(rig.joints[:, 1])]

    def axis(y):
        return np.column_stack([np.interp(y, joints[:, 1], joints[:, k]) for k in (0, 2)])

    def surface_radius(y, angle):
        az = (angle + np.pi) % (2. * np.pi) - np.pi
        return radius_at(np.column_stack((np.clip(y, Y_GRID[0], Y_GRID[-1]), az)))

    rng = np.random.default_rng([274031, geometry.parent, geometry.scene, variant])
    sign = rng.choice([-1., 1.], 3)
    phase = rng.uniform(-np.pi, np.pi, 2)
    old_y = q[:, 1]
    u = np.clip((old_y + 1350.) / 925., 0., 1.)
    y1, y2 = sign[:2] * rng.uniform([22., 7.], [36., 15.])
    new_y = old_y + y1 * np.sin(np.pi * u) + y2 * np.sin(2. * np.pi * u)
    offset = q[:, [0, 2]] - axis(old_y)
    raw = offset[:, 0] + 1j * offset[:, 1]
    z = raw / surface_radius(old_y, np.angle(raw))
    # Slice-wise disk automorphism, followed by a slowly varying twist.
    # The denominator is bounded away from zero on the closed unit disk.
    shift = rng.uniform(.16, .26) * np.exp(1j * (phase[0] + .70 * np.sin(2. * np.pi * u)))
    turn = sign[2] * np.deg2rad(rng.uniform(31., 48.)) + .23 * np.sin(2. * np.pi * u + phase[1])
    mapped = np.exp(1j * turn) * (z + shift) / (1. + np.conj(shift) * z)
    new_offset = mapped * surface_radius(new_y, np.angle(mapped))
    out = q.copy()
    out[:, [0, 2]] = np.column_stack((new_offset.real, new_offset.imag)) + axis(new_y)
    out[:, 1] = new_y
    old_len = np.linalg.norm(q[geometry.edges[:, 1]] - q[geometry.edges[:, 0]], axis=1)
    new_len = np.linalg.norm(out[geometry.edges[:, 1]] - out[geometry.edges[:, 0]], axis=1)
    if not np.isfinite(out).all() or np.any(new_len[old_len > .05] < .01):
        raise ValueError('Nonfinite geometry or collapsed inherited edge')
    transverse = np.linalg.norm(out[:, [0, 2]] - q[:, [0, 2]], axis=1)
    stats = dict(parent=geometry.parent, scene=geometry.scene, variant=int(variant),
                 transverse_displacement_median_mm=float(np.median(transverse)),
                 transverse_displacement_p95_mm=float(np.percentile(transverse, 95)),
                 longitudinal_displacement_p95_mm=float(np.percentile(np.abs(new_y - old_y), 95)),
                 node_outside_radial_skin_before=int(np.sum(np.abs(z) > 1.)),
                 node_outside_radial_skin_after=int(np.sum(np.abs(mapped) > 1.)),
                 axial_derivative_lower_bound=float(1. - np.pi * (abs(y1) + 2. * abs(y2)) / 925.),
                 rotation_median_deg=float(np.rad2deg(np.median(turn))))
    return replace(geometry, xyz=out), stats


if __name__ == "__main__":
    from ct_capture import Geometry, KinematicCapture

    base = Path(__file__).resolve().parent
    parent = json.loads((base / "split_manifest.json").read_text())["train"][0]
    anatomy = next(g for g in Geometry.load() if g.parent == parent)
    rig = KinematicCapture()
    examples = []
    for variant_id in (1, 2):
        deformed, diagnostic = warp_held_geometry(anatomy, rig, variant_id, train_geometry_smoke=True)
        assert np.array_equal(anatomy.edges, deformed.edges)
        examples.append(diagnostic)
    result = {"domain": "train parent only", "node_count": len(anatomy.xyz),
              "edges_unchanged": int(len(anatomy.edges)), "examples": examples}
    (base / "stress_warp_train_smoke.json").write_text(json.dumps(result, indent=2) + "\n")

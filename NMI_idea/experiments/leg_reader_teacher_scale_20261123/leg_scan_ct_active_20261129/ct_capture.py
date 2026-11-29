"""Pose measured, short-axis CT vessel-graph echo capture for the active leg task.

Each episode contains six fixed anatomical route sites, five acquisition programs,
and three frame times per program. A paired acquisition block shares its patient,
tracker, probe plan, physical noise, and acquisition seed across the four modes.
Ground truth is written to a separate grading file.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
WORKTREE = HERE.parents[3]
GEOMETRY_DIR = (HERE.parent / "leg_scan_segment_risk_repair_20261127" / "topology_review_20261128"
                / "longitudinal_junction_gt_20261128")
JUNCTION_FILE = GEOMETRY_DIR / "junction_geometry.npz"
BONE_FILE = GEOMETRY_DIR.parent / "bone_conditioned_gt_20261128/bone_reference.npz"
SKIN_FILE = Path("/media/camp/PEI_T7/SMPLX_Vascular_Probability_Cloud/neutral_smplx_surface_mm.npz")
UNIFIED = EXPERIMENTS / "anatomical_gps_unified_20261126"
sys.path[:0] = [str(GEOMETRY_DIR), str(UNIFIED), str(WORKTREE)]

from ct_topology import SIDE_NODE, trunk_paths
from sim.smplx_dynamic_atlas import DEFAULT_MODEL_PATH, SMPLXLegKinematics, _skin_stencil

ACTIONS = ("initial", "repeat", "window_plus", "window_minus", "trace")
MODES = ("intact", "occluded", "target_absent", "other_absent")
SITE_Y = np.array([-529., -650., -758., -838., -982., -1232.])
# Medial/anterior groin and thigh, posteromedial distal thigh, posterior
# popliteal fossa, and posteromedial calf. These are independent of the graph.
SITE_AZIMUTH = np.array([70., 48., -39., -117., -70., -50.])
ANGLE_OFFSET = np.array([
    [0., 2., 20., -25., 0.],
    [0., 2., 38., -38., 0.],
    [0., 2., 46., -46., 0.],
    [0., 2., 30., -29., 0.],
    [0., 2., 39., -45., 0.],
    [0., 2., 42., -43., 0.],
])
FRAME_ANGLES = np.array([-2.5, 0., 2.5])
FRAME_OFFSET = np.array([1.6, 0., -1.6])
TRACE_OFFSET = np.array([22., 0., -22.])
QUERY_NAMES = ("Great_saphenous_vein.r", "Small_saphenous_vein.r", "Deep_femoral_vein.r")
QUERY_NODES = (941, 942, 940)
QUERY_SITE = np.array([0, 3, 0])
OTHER_QUERY = (2, 0, 0)
K = 16
# The width expands from the near field to the lateral field stop.
# The deeper preset admits proximal windows through a larger cross-section.
MAX_LATERAL = 41.
MIN_DEPTH = 3.
MAX_DEPTH = 112.
MIN_LATERAL = 11.
BEAM_ANGLE = np.deg2rad(41.)
FRAME_SHAPE = (len(SITE_Y), len(ACTIONS), 3)
CUE_ANGLES = np.array([48., 78., 22., -8., 108.])
ACTION_COST = np.array([0., 1., 1.38, 1.38, 1.62], dtype=np.float32)
FRAME_TIME_S = np.array([[.0, .6, 1.2]] + [[1.5, 2.1, 2.7]] * 4, dtype=np.float32)
ACTION_DURATION_S = np.array([1.3, 2.8, 2.8, 2.8, 2.8], dtype=np.float32)
CONTACT_PRESSURE = np.array([.24, .24, .90], dtype=np.float32)
REPEATS_PER_PARENT = {"train": 76, "tune": 32, "calibration": 24, "validate": 24, "stress_test": 32}


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def relative_angle(a, b):
    return (a - b + 180.) % 360. - 180.


def route_basis(axis):
    lateral = np.array([1., 0., 0.])
    lateral = unit(lateral - axis * np.dot(lateral, axis))
    forward = np.cross(lateral, axis)
    return np.column_stack((lateral, axis, forward))


def point_at_height(joints, height):
    return np.array([np.interp(height, joints[::-1, 1], joints[::-1, axis]) for axis in range(3)])


def resting_site(joints, height):
    hip, knee, ankle = joints
    upper, lower = unit(hip - knee), unit(knee - ankle)
    blend = np.clip((height - knee[1] + 24.) / 48., 0., 1.)
    center = point_at_height(joints, height)
    return center, route_basis(unit(blend * upper + (1. - blend) * lower))


@njit(cache=True)
def section(triangles, center, basis):
    """Triangle intersections with a plane in local lateral/anterior coordinates."""
    segments = np.empty((len(triangles), 2, 2), np.float64)
    n = 0
    for triangle in triangles:
        d = np.empty(3)
        for i in range(3):
            d[i] = (triangle[i, 0] - center[0]) * basis[0, 1]
            d[i] += (triangle[i, 1] - center[1]) * basis[1, 1]
            d[i] += (triangle[i, 2] - center[2]) * basis[2, 1] - 1e-7
        if (d[0] > 0. and d[1] > 0. and d[2] > 0.) or (d[0] < 0. and d[1] < 0. and d[2] < 0.):
            continue
        hits = 0
        for i in range(3):
            j = (i + 1) % 3
            if (d[i] > 0.) == (d[j] > 0.):
                continue
            f = d[i] / (d[i] - d[j])
            for k in range(2):
                col = 2 * k
                value = 0.
                for axis in range(3):
                    v = (1. - f) * triangle[i, axis] + f * triangle[j, axis] - center[axis]
                    value += v * basis[axis, col]
                segments[n, hits, k] = value
            hits += 1
        if hits == 2:
            n += 1
    return segments[:n]


@njit(cache=True)
def ray_distances(origin, direction, segments):
    distances = np.full(len(segments), np.inf)
    for i, segment in enumerate(segments):
        ax, ay = segment[0] - origin
        bx, by = segment[1] - segment[0]
        dx, dy = direction
        det = dx * by - dy * bx
        if abs(det) < 1.e-10:
            continue
        t = (ax * by - ay * bx) / det
        u = (ax * dy - ay * dx) / det
        if t > 1.e-6 and -1.e-8 <= u <= 1. + 1.e-8:
            distances[i] = t
    return distances


@njit(cache=True)
def aperture(center, normal, skin):
    """Ray from the morphological axis exits the actual skin contour."""
    hits = np.sort(ray_distances(center, normal, skin))
    previous, count = -np.inf, 0
    for hit in hits:
        if not np.isfinite(hit):
            break
        if hit > previous + 1.e-5:
            count += 1
            previous = hit
    if count == 0:
        return np.nan
    # A rare axis outside the section has an entry followed by an exit.
    if count % 2 == 0:
        for hit in hits:
            if hit > hits[0] + 1.e-5 and np.isfinite(hit):
                return hit
    return hits[0]


@njit(cache=True)
def occlusion(origin, positions, bone):
    result = np.zeros(len(positions), np.bool_)
    for i in range(len(positions)):
        hits = ray_distances(origin, positions[i] - origin, bone)
        result[i] = np.any(hits < 1. - 1.e-6)
    return result


def graph_ids(edges, edge_names, paths):
    """Group vessel edges by connected continuations and side-junction cuts."""
    ids = np.full(len(edges), -1, np.int16)
    main = np.isin(edges, paths[0]).all(axis=1)
    arterial = np.isin(edges, paths[1]).all(axis=1)
    ids[main] = 0
    ids[arterial] = 1
    adjacency = [[] for _ in range(int(edges.max()) + 1)]
    for i, (a, b) in enumerate(edges):
        adjacency[a].append((b, i))
        adjacency[b].append((a, i))
    name = {
        0: "Common femoral–femoral–popliteal–posterior tibial venous trunk",
        1: "Common femoral–femoral–popliteal–posterior tibial arterial trunk",
    }
    branch_group = {}
    for junction, side in SIDE_NODE.items():
        if junction == 948:
            # The 948→241 source seam is part of the arterial continuation.
            continue
        label = len(name)
        branch_group[junction] = label
        stack = [(junction, side)]
        while stack:
            a, b = stack.pop()
            edge = next(i for c, i in adjacency[a] if c == b)
            if ids[edge] != -1:
                raise ValueError(f"side branch {junction} overlaps labeled edge {edge}")
            ids[edge] = label
            if a == junction:
                name[label] = str(edge_names[edge])
            stack.extend((b, c) for c, _ in adjacency[b] if c != a)
    # Complete disconnected, named graph components without leaking raw signs.
    for initial in np.flatnonzero(ids < 0):
        if ids[initial] >= 0:
            continue
        label = len(name)
        name[label] = str(edge_names[initial])
        ids[initial] = label
        stack = list(edges[initial])
        while stack:
            a = stack.pop()
            for b, edge in adjacency[a]:
                if ids[edge] == -1:
                    ids[edge] = label
                    stack.append(b)
    return ids, name, branch_group


@dataclass
class Geometry:
    parent: int
    scene: int
    xyz: np.ndarray
    edges: np.ndarray
    radius: np.ndarray
    edge_kind: np.ndarray
    continuation: np.ndarray
    names: dict
    query_labels: np.ndarray

    @classmethod
    def load(cls, parents=None):
        """Select parent families before computing any geometry-dependent quantities."""
        with np.load(JUNCTION_FILE, allow_pickle=False) as data:
            population = data["parent_seeds"]
            if parents is None:
                selected = np.arange(len(population))
            else:
                requested = set(map(int, parents))
                if not requested or requested.difference(map(int, population)):
                    raise ValueError("Expected a nonempty set of known CT parent IDs")
                selected = np.flatnonzero(np.isin(population, sorted(requested)))
            worlds = data["xyz_mm"][selected].astype(np.float64)
            radii = data["node_radius_mm"][selected]
            parents = population[selected]
            scenes = data["seeds"][selected]
            edges = data["edges"]
            names = data["edge_mesh_name"]
            kinds = data["edge_kind"]
        paths = trunk_paths(worlds[0], edges)
        continuation, names, branches = graph_ids(edges, names, paths)
        labels = np.array([branches[i] for i in QUERY_NODES], dtype=np.int16)
        return [
            cls(int(p), int(s), w, edges, r, kinds, continuation, names, labels)
            for p, s, w, r in zip(parents, scenes, worlds, radii)
        ]


@dataclass
class Frame:
    origin: np.ndarray
    axes: np.ndarray
    origin_neutral: np.ndarray
    neutral_rotation: np.ndarray
    points: np.ndarray
    local: np.ndarray
    diameter: np.ndarray
    label: np.ndarray
    edge: np.ndarray
    shadow: np.ndarray
    main: np.ndarray
    tangent: np.ndarray
    fallback: bool


class KinematicCapture:
    def __init__(self):
        self.kin = SMPLXLegKinematics()
        self.neutral = self.kin._neutral
        self.joints = self.neutral.joints_m[[2, 5, 8]] * 1000.
        with np.load(SKIN_FILE, allow_pickle=False) as skin:
            v, f = skin["vertices"].astype(np.float64), skin["triangles"]
        distance, indices = cKDTree(self.neutral.vertices_m * 1000.).query(v)
        if distance.max() > .002:
            raise ValueError("SMPL-X neutral skin registration failed")
        footprint = v[f, 1].min(axis=1) < -426.
        self.skin_ids = indices
        self.skin_faces = f[footprint]
        with np.load(BONE_FILE, allow_pickle=False) as bones:
            self.bone_points = bones["vertices"].astype(np.float64)
            self.bone_faces = np.concatenate([
                bones["triangles"][i:j] + start
                for i, j, start in zip(bones["triangle_offsets"][:-1], bones["triangle_offsets"][1:],
                                       bones["vertex_offsets"][:-1])
            ])
        footprint = (self.bone_points[self.bone_faces, 1].max(axis=1) > -1315.)
        self.bone_faces = self.bone_faces[footprint]
        self.bone_weights = self.attachment(self.bone_points)

    def attachment(self, points):
        close, stencil = _skin_stencil(self.neutral.skin_tree, points / 1000.)
        weights = np.einsum("nk,nkj->nj", stencil, self.kin._weights[close])
        return close, stencil, weights / weights.sum(axis=1, keepdims=True)

    def transport(self, points, attachment, shape, transforms):
        neighbors, stencil, weights = attachment
        rest = points / 1000.
        displacement = shape.vertices_m[neighbors] - self.neutral.vertices_m[neighbors]
        rest += np.einsum("nk,nkc->nc", stencil, displacement)
        rotation, translation = transforms[:2]
        linear = (weights @ rotation.reshape(55, 9)).reshape(-1, 3, 3)
        return (np.einsum("nij,nj->ni", linear, rest) + weights @ translation) * 1000.

    def scene(self, geometry, variant, *, severe=False, development_split=None):
        stress_info = None
        if severe:
            from stress_geometry import warp_held_geometry
            geometry, stress_info = warp_held_geometry(geometry, self, variant, development_split=development_split)
        rng = np.random.default_rng([geometry.parent, geometry.scene, variant, 19961])
        beta = np.clip(rng.normal(0., [.50, .55, .32]), -.95, .95)
        q = np.deg2rad([
            rng.uniform(3., 17.), rng.uniform(-4., 6.), rng.uniform(-10., 10.), rng.uniform(6., 25.)
        ])
        if severe:
            beta = np.clip(1.55 * beta, -1.35, 1.35)
            q += np.deg2rad([9., rng.choice([-5., 5.]), rng.choice([-9., 9.]), 13.])
        shape = self.kin._shape(beta)
        transforms, _ = self.kin._joint_transforms(q, shape.joints_m)
        displacements = (transforms[1] + np.einsum("nij,nj->ni", transforms[0], shape.joints_m))
        pose_joints = displacements[[2, 5, 8]] * 1000.
        skin, _ = self.kin.forward_vertices(beta, q, self.skin_ids)
        bone = self.transport(self.bone_points, self.bone_weights, shape, transforms)
        vessel = self.transport(geometry.xyz, self.attachment(geometry.xyz), shape, transforms)
        return Sweeper(
            self.joints, pose_joints, skin[self.skin_faces], bone[self.bone_faces], vessel,
            geometry, beta, q, stress_info,
        )


class Sweeper:
    def __init__(self, neutral_joints, pose_joints, skin, bone, vessel, geometry, beta, pose_q, stress_info):
        self.neutral_joints = neutral_joints
        self.pose_joints = pose_joints
        self.skin = skin
        self.bone = bone
        self.vessel = vessel
        self.geometry = geometry
        self.beta = beta
        self.pose_q = pose_q
        self.stress_info = stress_info
        self.start, self.end = vessel[geometry.edges].transpose(1, 0, 2)
        self.radius_start, self.radius_end = geometry.radius[geometry.edges].T
        self.skin_nominal_y = skin[:, :, 1].mean(axis=1)
        self.bone_nominal_y = bone[:, :, 1].mean(axis=1)
        self.pose_axes = np.stack([self.route_at(y)[1][:, 1] for y in SITE_Y])

    def route_at(self, height):
        neutral, rest_basis = resting_site(self.neutral_joints, height)
        hip, knee, ankle = self.neutral_joints
        j = 0 if height >= knee[1] else 1
        f = (hip[1] - height) / (hip[1] - knee[1]) if j == 0 else (knee[1] - height) / (knee[1] - ankle[1])
        center = (1. - f) * self.pose_joints[j] + f * self.pose_joints[j + 1]
        p_hip, p_knee, p_ankle = self.pose_joints
        upper, lower = unit(p_hip - p_knee), unit(p_knee - p_ankle)
        blend = np.clip((height - knee[1] + 24.) / 48., 0., 1.)
        basis = route_basis(unit(blend * upper + (1. - blend) * lower))
        return center, basis, neutral, rest_basis

    def frame(self, height, angle):
        center, basis, neutral, rest_basis = self.route_at(height)
        # Broad posed-Y bound is only a triangle acceleration filter. The true
        # intersections, including the knee, use the complete tilted plane.
        skin = self.skin[np.abs(self.skin_nominal_y - center[1]) < 125.]
        bone = self.bone[np.abs(self.bone_nominal_y - center[1]) < 125.]
        skin_slice = section(skin, center, basis)
        bone_slice = section(bone, center, basis)
        theta = np.deg2rad(angle)
        outward = np.array([np.cos(theta), np.sin(theta)])
        across = np.array([-outward[1], outward[0]])
        contact = aperture(np.zeros(2), outward, skin_slice)
        no_contact = not np.isfinite(contact)
        if no_contact:
            contact = 1.
        xy_origin = outward * (contact + .45)
        probe = center + basis[:, [0, 2]] @ xy_origin
        lateral = basis[:, [0, 2]] @ across
        depth = -basis[:, [0, 2]] @ outward
        axes = np.column_stack((lateral, basis[:, 1], depth))
        inv = rest_basis @ basis.T
        a = (self.start - center) @ basis[:, 1]
        b = (self.end - center) @ basis[:, 1]
        edge = np.flatnonzero((a > 0.) != (b > 0.))
        t = a[edge] / (a[edge] - b[edge])
        tangent = self.end[edge] - self.start[edge]
        points = self.start[edge] + t[:, None] * tangent
        label = self.geometry.continuation[edge]
        radius = (1. - t) * self.radius_start[edge] + t * self.radius_end[edge]
        cos_incidence = np.abs(unit(tangent) @ basis[:, 1])
        apparent = 2. * radius / np.sqrt(np.maximum(.58, cos_incidence))
        local = (points - probe) @ axes[:, [0, 2]]
        width = np.minimum(MAX_LATERAL, MIN_LATERAL + local[:, 1] * np.tan(BEAM_ANGLE))
        inside = (np.abs(local[:, 0]) <= width) & (local[:, 1] >= MIN_DEPTH) & (local[:, 1] <= MAX_DEPTH)
        inside &= not no_contact
        shadow = occlusion(xy_origin, (points[inside] - center) @ basis[:, [0, 2]], bone_slice)
        main = np.flatnonzero(label == 0)
        if len(main):
            i = main[np.linalg.norm((points[main] - center) @ basis[:, [0, 2]], axis=1).argmin()]
            main_xyz, main_tangent = points[i], unit(tangent[i])
            if np.dot(main_tangent, basis[:, 1]) > 0.:
                main_tangent = -main_tangent
        else:
            main_xyz = main_tangent = np.full(3, np.nan)
        return Frame(
            probe, axes, neutral + inv @ (probe - center), inv, points[inside],
            local[inside], apparent[inside], label[inside], edge[inside], shadow,
            main_xyz, main_tangent, no_contact,
        )

    def query_junction(self, query):
        return self.vessel[QUERY_NODES[query]]

    def acquisition(self, variant):
        rng = np.random.default_rng([self.geometry.parent, self.geometry.scene, variant, 933])
        # Operator-to-operator placement perturbation depends only on route and markers.
        angle_bias = rng.normal(0., 8., len(SITE_Y))
        height_bias = rng.normal(0., 2.0, len(SITE_Y))
        frames = []
        for site, action, tick in np.ndindex(FRAME_SHAPE):
            offset = TRACE_OFFSET[tick] if action == 4 else FRAME_OFFSET[tick]
            trace_direction = 1. if site in (0, 3) else -1.
            tilt = trace_direction * offset if action == 4 else offset
            angle = SITE_AZIMUTH[site] + angle_bias[site] + ANGLE_OFFSET[site, action] + FRAME_ANGLES[tick]
            if action == 4:
                # As the probe translates, a small fixed heel/toe correction
                # follows the skin contour without following individual structures.
                angle += 6. * (tick - 1)
            frames.append(self.frame(SITE_Y[site] + height_bias[site] + tilt, angle))
        cue = [self.frame(SITE_Y[0] + 2., angle) for angle in CUE_ANGLES]
        site_center = np.stack([self.route_at(y)[0] for y in SITE_Y])
        site_center_neutral = np.stack([self.route_at(y)[2] for y in SITE_Y])
        neutral_rotation = np.stack([self.route_at(y)[3] @ self.route_at(y)[1].T for y in SITE_Y])
        return frames, cue, site_center, site_center_neutral, neutral_rotation


@njit(cache=True)
def observe(local, points, diameter, labels, edges, shadows, probe, axes, neutral_probe, inv,
            compressibility, pulsation, noise, sample, clutter, phase, drop_label, gain, transmission,
            pressure, clutter_rate, blur, caution):
    """Signal extraction uses physical measurements and an anonymous PSF merge."""
    echoes = np.zeros((K, 8), np.float32)
    neutral = np.zeros((K, 3), np.float32)
    latent = np.zeros((K, 3), np.float32)
    truth = np.full(K, -9, np.int16)
    edge_ids = np.full(K, -1, np.int16)
    error = np.full(K, np.inf, np.float32)
    candidates = np.empty((len(local) + 2, 5), np.float64)
    positions = np.zeros((len(local) + 2, 3), np.float64)
    ids = np.full(len(candidates), -1, np.int16)
    graphs = np.full(len(candidates), -1, np.int16)
    priorities = np.empty(len(candidates), np.float64)
    n = 0
    for i in range(len(local)):
        label = labels[i]
        if label == drop_label or shadows[i]:
            continue
        x, depth = local[i]
        # Round-trip attenuation, lateral beam falloff, small-lumen SNR and
        # coupling quality reduce the probability of a segmented return.
        beam_limit = min(MAX_LATERAL, MIN_LATERAL + depth * np.tan(BEAM_ANGLE))
        beam = 1. - .29 * (abs(x) / beam_limit)**2
        attenuation = np.exp(-.009 * max(0., depth - 28.))
        caliber = min(1., .70 + .051 * diameter[i])
        detection = min(.995, .985 * beam * caliber * (attenuation + .14) * gain * transmission[i])
        if sample[i, 0] >= detection:
            continue
        comp, pulse = compressibility[label], pulsation[label]
        size = diameter[i] * (1. - pressure * .40 * comp) * (1. + pulse * .38 * np.sin(phase))
        sigma = .72 + .014 * depth + .60 * blur + .37 * caution
        candidates[n, 0] = x + sigma * noise[i, 0]
        candidates[n, 1] = depth + .79 * sigma * noise[i, 1]
        candidates[n, 2] = max(.75, size + (.24 + .25 * blur + .16 * caution) * noise[i, 2])
        candidates[n, 3] = candidates[n, 4] = 0.
        priorities[n] = sample[i, 1]
        positions[n] = points[i]
        ids[n], graphs[n] = label, edges[i]
        n += 1
    # Suppressed, ambiguous resolution can fuse the closest two lumen returns.
    if n > 1:
        best, a, b = np.inf, 0, 1
        for i in range(n - 1):
            for j in range(i + 1, n):
                depth = .5 * (candidates[i, 1] + candidates[j, 1])
                dx = (candidates[i, 0] - candidates[j, 0]) / (2.0 + .035 * depth + 2.9 * blur)
                dz = (candidates[i, 1] - candidates[j, 1]) / (1.8 + .020 * depth + 2.4 * blur)
                scaled_distance = dx * dx + dz * dz
                if scaled_distance < best:
                    best, a, b = scaled_distance, i, j
        if clutter[0] < (.66 + .24 * blur) * np.exp(-.5 * best):
            f = .31 + .38 * clutter[1]
            candidates[a] = (1. - f) * candidates[a] + f * candidates[b]
            candidates[a, 2] *= 1.14
            ids[a], graphs[a] = -2, -1
            candidates[b] = candidates[n - 1]
            priorities[b], positions[b] = priorities[n - 1], positions[n - 1]
            ids[b], graphs[b] = ids[n - 1], graphs[n - 1]
            n -= 1
    # Soft-tissue and near-field artifacts have broad physical measurement
    # priors and are independent of which branch was deleted.
    for j in range(2):
        base = 2 + 8 * j
        if clutter[base] >= clutter_rate * (1. if j == 0 else .27):
            continue
        depth = 7. + 66. * clutter[base + 2]
        half_width = min(MAX_LATERAL, MIN_LATERAL + depth * np.tan(BEAM_ANGLE))
        candidates[n, 0] = .87 * half_width * (2. * clutter[base + 1] - 1.)
        candidates[n, 1] = depth
        candidates[n, 2] = 1.65 + 7.85 * clutter[base + 3]
        candidates[n, 3] = candidates[n, 4] = 0.
        priorities[n] = clutter[base + 6]
        ids[n], graphs[n] = -1, -1
        n += 1
    order = np.argsort(priorities[:n])
    n_keep = 0
    for i in order:
        x, depth = candidates[i, :2]
        half_width = min(MAX_LATERAL, MIN_LATERAL + depth * np.tan(BEAM_ANGLE))
        if abs(x) > half_width or depth < MIN_DEPTH or depth > MAX_DEPTH:
            continue
        world = probe + x * axes[:, 0] + depth * axes[:, 2]
        echoes[n_keep, :3] = world
        echoes[n_keep, 3:] = candidates[i]
        neutral[n_keep] = neutral_probe + inv @ (world - probe)
        truth[n_keep] = ids[i]
        edge_ids[n_keep] = graphs[i]
        if ids[i] >= 0:
            latent[n_keep] = positions[i]
            error[n_keep] = np.linalg.norm(world - positions[i])
        n_keep += 1
        if n_keep == K:
            break
    return echoes, neutral, truth, edge_ids, latent, error


@njit(cache=True)
def nearest_observed(a, a_valid, b, b_valid):
    """Mutually nearest echo locations across frames, with an ambiguity gate."""
    match = np.full(len(a), -1, np.int16)
    for i in range(len(a)):
        if not a_valid[i]:
            continue
        best, runner_up, best_index = np.inf, np.inf, -1
        for j in range(len(b)):
            if not b_valid[j]:
                continue
            distance = np.linalg.norm(a[i, :3] - b[j, :3])
            if distance < best:
                runner_up, best, best_index = best, distance, j
            elif distance < runner_up:
                runner_up = distance
        if best > 7.4 or runner_up < best + .75:
            continue
        reciprocal = True
        for k in range(len(a)):
            if k != i and a_valid[k] and np.linalg.norm(a[k, :3] - b[best_index, :3]) < best:
                reciprocal = False
        if reciprocal:
            match[i] = best_index
    return match


@njit(cache=True)
def causal_response(echo, valid):
    """Extract pressure and temporal responses from observed echo geometry.

    Frame 0 has no physical history. The first two frames have equal prescribed
    pressure. At the third frame, higher pressure estimates fractional collapse.
    Missing matches are zero-masked. Moving trace sections usually fail the
    spatial gate and do not masquerade as temporal response.
    """
    measured = np.zeros((3, K, 2), np.bool_)
    equal_pair = nearest_observed(echo[1], valid[1], echo[0], valid[0])
    for j in range(K):
        i = equal_pair[j]
        if i >= 0:
            first, current = echo[0, i, 5], echo[1, j, 5]
            echo[1, j, 7] = min(.75, abs(current - first) / max(1., .5 * (current + first)))
            measured[1, j, 1] = True
    high_pair = nearest_observed(echo[2], valid[2], echo[1], valid[1])
    for k in range(K):
        j = high_pair[k]
        if j < 0:
            continue
        i = equal_pair[j]
        if i >= 0:
            baseline = .5 * (echo[0, i, 5] + echo[1, j, 5])
            echo[2, k, 7] = echo[1, j, 7]
            measured[2, k, 1] = True
        else:
            baseline = echo[1, j, 5]
        if baseline >= 1.:
            echo[2, k, 6] = max(0., min(1., (baseline - echo[2, k, 5]) / baseline))
            measured[2, k, 0] = True
    return measured


PUBLIC_FIELDS = {
    "echo": (FRAME_SHAPE + (K, 8), np.float32),
    "valid": (FRAME_SHAPE + (K,), np.bool_),
    "response_valid": (FRAME_SHAPE + (K, 2), np.bool_),
    "pose": (FRAME_SHAPE + (3,), np.float32),
    "axes": (FRAME_SHAPE + (3, 3), np.float32),
    "neutral_xyz": (FRAME_SHAPE + (K, 3), np.float32),
    "anchor": ((3,), np.float32),
    "anchor_neutral": ((3,), np.float32),
    "anchor_valid": ((), np.bool_),
    "query_id": ((), np.int8),
    "query_site": ((), np.int8),
    "site_center": ((len(SITE_Y), 3), np.float32),
    "site_axis": ((len(SITE_Y), 3), np.float32),
    "site_center_neutral": ((len(SITE_Y), 3), np.float32),
    "neutral_rotation": ((len(SITE_Y), 3, 3), np.float32),
    "motion_mm": ((len(SITE_Y), len(ACTIONS)), np.float32),
    "episode_id": ((), np.int64),
}
PRIVATE_FIELDS = {
    "truth": (FRAME_SHAPE + (K,), np.int16),
    "edge_id": (FRAME_SHAPE + (K,), np.int16),
    "latent_xyz": (FRAME_SHAPE + (K, 3), np.float32),
    "error_mm": (FRAME_SHAPE + (K,), np.float32),
    "side_target": (FRAME_SHAPE + (K,), np.bool_),
    "main_xyz": (FRAME_SHAPE + (3,), np.float32),
    "main_tangent": (FRAME_SHAPE + (3,), np.float32),
    "main_valid": (FRAME_SHAPE, np.bool_),
    "query_present": ((), np.bool_),
    "query_junction_xyz": ((3,), np.float32),
    "near_query_junction": (FRAME_SHAPE + (K,), np.bool_),
    "mode": ((), "U13"),
    "parent_seed": ((), np.int64),
    "scene_seed": ((), np.int64),
    "episode_id": ((), np.int64),
    "pair_id": ((), np.int64),
    "variant": ((), np.int16),
    "patch_site": ((), np.int8),
    "structural_dropout": ((), np.bool_),
    "anatomical_branch_deleted": ((), np.bool_),
    "deleted_semantic_id": ((), np.int16),
    "matched_prefix": ((), np.bool_),
    "matched_prefix_candidate": ((), np.bool_),
    "ungated_control": ((), np.bool_),
    "bone_shadow": (FRAME_SHAPE, np.int16),
    "main_in_sector": (FRAME_SHAPE, np.bool_),
    "main_bone_shadow": (FRAME_SHAPE, np.bool_),
    "has_skin_contact": (FRAME_SHAPE, np.bool_),
    "shape_beta": ((3,), np.float32),
    "pose_q_rad": ((4,), np.float32),
}


def output_arrays(fields, n):
    return {name: np.empty((n,) + shape, dtype=kind) for name, (shape, kind) in fields.items()}


def vessel_physics(geometry, rng):
    classes = np.array(["arter" in name.lower() for name in geometry.names.values()])
    compressibility = np.clip(rng.normal(np.where(classes, .17, .55), np.where(classes, .09, .16)), .035, .91)
    pulsation = np.clip(rng.normal(np.where(classes, .27, .079), np.where(classes, .079, .046)), .015, .54)
    return compressibility, pulsation


def stable_noise(rng, edge, physical_noise):
    """A persistent component indexed by raw physical edge, never output order."""
    independent = rng.normal(0., 1., (len(edge), 5))
    return .66 * independent + .75 * physical_noise[edge]


def packet_motion(poses):
    within = np.linalg.norm(np.diff(poses, axis=2), axis=-1).sum(axis=2)
    relocation = np.linalg.norm(poses[:, :, 0] - poses[:, :1, -1], axis=-1)
    relocation[:, 0] = 0.
    return (within + relocation).astype(np.float32)


def marker_frame(frame, rotation_bias, shift):
    # The external marker tracker shares calibration bias over the local burst.
    # The neutral prediction uses its estimated, rather than latent, rigid fit.
    pose = frame.origin + shift
    axes = rotation_bias @ frame.axes
    inv = frame.neutral_rotation @ rotation_bias.T
    neutral = frame.origin_neutral + inv @ shift
    return pose, axes, neutral, inv


def sample_block(sweeper, acquisition, block, variant, modes, public, private, start, severe, *, query_id=None):
    geometry = sweeper.geometry
    frames, cue_frames, center, neutral_center, neutral_rotation = acquisition
    seed = [geometry.parent, geometry.scene, block, 610293]
    rng = np.random.default_rng(seed)
    query = (block + geometry.parent) % len(QUERY_NAMES) if query_id is None else query_id
    query_site = int(QUERY_SITE[query])
    target_label = geometry.query_labels[query]
    other_label = geometry.query_labels[OTHER_QUERY[query]]
    junction = sweeper.query_junction(query)
    pair_id = geometry.parent * 10000 + block
    # A prespecified subset shares a completely corrupted initial packet at
    # the query site even when a side branch differs. This is independent of
    # branch geometry. Other occluded episodes also carry a corrupted window.
    matched = len(modes) == len(MODES) and rng.random() < (.25 if not severe else .50)
    ungated = not severe and not matched and "occluded" not in modes and rng.random() < .23
    patch_center = rng.uniform(-10., 10.)
    patch_width = rng.uniform(15., 31.)
    patch_site = query_site if matched or rng.random() < .60 else int(rng.integers(len(SITE_Y)))
    compression, pulsation = vessel_physics(geometry, rng)
    physical_noise = rng.normal(0., 1., (len(geometry.edges), 5))
    common_pose = rng.normal(0., .55 if not severe else .94, (len(SITE_Y), 3))
    common_rot = Rotation.from_rotvec(rng.normal(0., np.deg2rad(.75 if not severe else 1.45),
                                                 (len(SITE_Y), 3))).as_matrix()
    tracker_rotation = neutral_rotation @ common_rot.transpose(0, 2, 1)
    tracker_center = center + common_pose
    tracker_axis = np.einsum("nij,nj->ni", common_rot, sweeper.pose_axes)
    channel_gain = rng.uniform(.82, 1.15, FRAME_SHAPE)
    bad_contact = rng.random(FRAME_SHAPE)
    clutter_baseline = rng.uniform(.15, .43) + (.16 if severe else 0.)
    pulse_phase = rng.uniform(0., 2. * np.pi)
    cue = np.zeros(3, np.float32)
    cue_neutral = np.zeros(3, np.float32)
    cue_valid = False
    # Separate pretask sweep, fixed skin sectors, first usable human-cued
    # observed trunk return. No active acquisition is chosen by its truth.
    for frame in cue_frames:
        pose, axes, origin_neutral, inv = marker_frame(frame, common_rot[0], common_pose[0])
        n = len(frame.label)
        e, neutral, truth, _, _, _ = observe(
            frame.local, frame.points, frame.diameter, frame.label, frame.edge, frame.shadow,
            pose, axes, origin_neutral, inv, compression, pulsation,
            stable_noise(rng, frame.edge, physical_noise), rng.random((n, 2)), rng.random(18),
            pulse_phase, -99, 1.26, np.ones(n), .37, .12, .01, float(severe),
        )
        row = np.flatnonzero(truth == 0)
        if len(row):
            cue, cue_neutral, cue_valid = e[row[0], :3], neutral[row[0]], True
            break
    group = slice(start, start + len(modes))
    poses = np.empty(FRAME_SHAPE + (3,), np.float32)
    for flat, (site, action, tick) in enumerate(np.ndindex(FRAME_SHAPE)):
        frame = frames[flat]
        address = (group, site, action, tick)
        pose_shift = common_pose[site] + rng.normal(0., .22, 3)
        pose, axes, origin_neutral, inv = marker_frame(frame, common_rot[site], pose_shift)
        poses[site, action, tick] = pose
        public["pose"][address] = pose
        public["axes"][address] = axes
        private["main_xyz"][address] = frame.main
        private["main_tangent"][address] = frame.tangent
        private["main_valid"][address] = np.isfinite(frame.main).all()
        private["bone_shadow"][address] = frame.shadow.sum()
        private["main_in_sector"][address] = (frame.label == 0).any()
        private["main_bone_shadow"][address] = ((frame.label == 0) & frame.shadow).any()
        private["has_skin_contact"][address] = not frame.fallback
        noise = stable_noise(rng, frame.edge, physical_noise)
        sample = rng.random((len(frame.label), 2))
        artifact = rng.random(18)
        phase = pulse_phase + .64 * tick + .87 * action + 1.64 * site
        pressure = CONTACT_PRESSURE[tick] + rng.normal(0., .023)
        light_dropout = .043 if not severe else .122
        gain = 1.17 * channel_gain[site, action, tick]
        if not ungated and bad_contact[site, action, tick] < light_dropout:
            gain *= .16
        gain *= .92 if severe else 1.
        nominal_transmission = np.ones(len(frame.label))
        lateral, depth = frame.local.T
        local_gate = np.exp(-.5 * ((lateral - patch_center) / patch_width)**2)
        for row, mode in enumerate(modes):
            occluded = matched or mode == "occluded"
            patch = occluded and site == patch_site
            transmission = nominal_transmission
            blur = .13 + .17 * float(severe)
            if patch:
                if action == 0 and matched:
                    # Irregular coupling leaves peripheral shallow rays
                    # available. Whether an omitted branch was actually
                    # hidden is checked over the entire acquired prefix.
                    transmission = np.where((np.abs(lateral) <= 26.) | (depth > 70.), 0., 1.)
                    blur = .87
                elif action == 0:
                    transmission = 1. - .98 * local_gate
                    blur = .79
                elif action == 1:
                    transmission = 1. - (.93 - .065 * tick) * local_gate
                    blur = .70
                elif action == 4 and tick == 1:
                    transmission = 1. - .83 * local_gate
                    blur = .66
            drop_label = target_label if mode == "target_absent" else other_label if mode == "other_absent" else -99
            e, neutral, truth, edge, xyz, error = observe(
                frame.local, frame.points, frame.diameter, frame.label, frame.edge, frame.shadow, pose, axes,
                origin_neutral, inv, compression, pulsation, noise, sample, artifact, phase, drop_label,
                gain, transmission, pressure, clutter_baseline, blur, float(severe),
            )
            ix = (start + row, site, action, tick)
            public["echo"][ix], public["neutral_xyz"][ix] = e, neutral
            public["valid"][ix] = truth != -9
            private["truth"][ix], private["edge_id"][ix], private["error_mm"][ix] = truth, edge, error
            private["latent_xyz"][ix], private["side_target"][ix] = xyz, truth == target_label
            candidate = (truth == 0) | (truth == target_label)
            near_junction = np.linalg.norm(xyz - junction, axis=-1) < 24.
            private["near_query_junction"][ix] = candidate & near_junction & (mode != "target_absent")
    for i in range(start, group.stop):
        for site, action in np.ndindex(FRAME_SHAPE[:2]):
            ix = (i, site, action)
            public["response_valid"][ix] = causal_response(public["echo"][ix], public["valid"][ix])
    public["motion_mm"][group] = packet_motion(poses)
    public["anchor"][group], public["anchor_neutral"][group], public["anchor_valid"][group] = cue, cue_neutral, cue_valid
    public["query_id"][group], public["query_site"][group] = query, query_site
    public["site_center"][group], public["site_center_neutral"][group] = tracker_center, neutral_center
    public["site_axis"][group], public["neutral_rotation"][group] = tracker_axis, tracker_rotation
    id_rng = np.random.default_rng([geometry.parent, geometry.scene, block, 2178467])
    episode_ids = id_rng.integers(1, np.iinfo(np.int64).max, len(modes), dtype=np.int64)
    public["episode_id"][group] = episode_ids
    private["episode_id"][group] = episode_ids
    private["parent_seed"][group], private["scene_seed"][group] = geometry.parent, geometry.scene
    private["pair_id"][group], private["variant"][group] = pair_id, variant
    private["mode"][group] = modes
    present = np.array([m != "target_absent" for m in modes])
    private["query_present"][group] = present
    private["query_junction_xyz"][group] = np.where(present[:, None], junction, np.nan)
    structural = np.array([matched or mode == "occluded" for mode in modes])
    private["structural_dropout"][group] = structural
    deleted = np.array([target_label if m == "target_absent" else other_label if m == "other_absent" else -1
                        for m in modes])
    private["anatomical_branch_deleted"][group] = deleted >= 0
    private["deleted_semantic_id"][group] = deleted
    private["patch_site"][group] = np.where(structural, patch_site, -1)
    private["matched_prefix_candidate"][group] = matched
    private["matched_prefix"][group] = matched and equal_query_prefix(public, group, query_site)
    private["ungated_control"][group] = ungated
    private["shape_beta"][group], private["pose_q_rad"][group] = sweeper.beta, sweeper.pose_q


def equal_query_prefix(public, group, query_site):
    start = group.start if isinstance(group, slice) else group[0]
    # Prior acquisitions are the initial packets for each traversed site.
    # Alternatives are counterfactual actions and are excluded from the
    # acquired prefix. Opaque file join IDs differ between siblings.
    for key in ("echo", "valid", "response_valid", "pose", "axes", "neutral_xyz"):
        acquired = public[key][group, :query_site + 1, 0]
        if not np.all(acquired == acquired[:1]):
            return False
    for key in ("anchor", "anchor_neutral", "anchor_valid", "query_id", "query_site",
                "site_center", "site_axis", "site_center_neutral", "neutral_rotation", "motion_mm"):
        if not np.all(public[key][group] == public[key][start]):
            return False
    return True


def per_site(array):
    return np.round(array.mean(axis=0), 4).tolist()


def summarize(public, private, elapsed):
    truth = private["truth"]
    in_sector = private["main_in_sector"]
    blocked = private["main_bone_shadow"]
    clean = (truth == 0) & (private["error_mm"] < 6.)
    seen = clean.any(axis=-1)
    support = seen.sum(axis=-1) >= 2
    side_seen = private["side_target"].any(axis=-1)
    query_sites = public["query_site"]
    query_seen = side_seen[np.arange(len(side_seen)), query_sites].any(axis=-1)
    query_present = private["query_present"]
    matched = private["matched_prefix"]
    patch = private["structural_dropout"]
    patch_rows = np.flatnonzero(patch)
    reroute = support[patch_rows, private["patch_site"][patch_rows]]
    unique_modes = Counter(private["mode"].tolist())
    psite = private["patch_site"][np.flatnonzero(matched)[::len(MODES)]]
    matched_groups = np.flatnonzero(matched)[::len(MODES)]
    prefix_equal = sum(equal_query_prefix(public, slice(g, g + len(MODES)), site)
                       for g, site in zip(matched_groups, psite))
    prefix_with_rival = sum(np.any(truth[g, site, 0] > 0) for g, site in zip(matched_groups, psite))
    clean_positive = private["error_mm"][truth >= 0]
    return {
        "episodes": len(truth),
        "parents": len(np.unique(private["parent_seed"])),
        "scene_seeds": len(np.unique(private["scene_seed"])),
        "mode_counts": dict(unique_modes),
        "episodes_by_query": np.bincount(public["query_id"], minlength=len(QUERY_NAMES)).tolist(),
        "query_present_by_id": np.bincount(public["query_id"][query_present], minlength=len(QUERY_NAMES)).tolist(),
        "structural_dropout_fraction": float(patch.mean()),
        "anatomical_branch_deleted_fraction": float(private["anatomical_branch_deleted"].mean()),
        "ungated_control_fraction": float(private["ungated_control"].mean()),
        "matched_query_prefix_candidates": int(private["matched_prefix_candidate"].sum() // len(MODES)),
        "matched_query_prefix_blocks": len(matched_groups),
        "matched_query_prefix_exact": int(prefix_equal),
        "matched_query_prefix_exact_with_visible_rival": int(prefix_with_rival),
        "response_valid_echo_fraction": np.round(public["response_valid"].sum(axis=(0, 1, 2, 3, 4)) /
                                                     max(1, public["valid"].sum()), 4).tolist(),
        "cue_observed_fraction": float(public["anchor_valid"].mean()),
        "physical_main_section_by_site": per_site(private["main_valid"].all(axis=(2, 3))),
        "skin_contact_fraction": float(private["has_skin_contact"].mean()),
        "bone_shadow_candidate_count": int(private["bone_shadow"].sum()),
        "main_shadow_of_in_sector": float(blocked.sum() / max(1, in_sector.sum())),
        "main_geometric_in_sector_by_site_action": per_site(in_sector.mean(axis=-1)),
        "main_geometric_visible_by_site_action": per_site((in_sector & ~blocked).mean(axis=-1)),
        "main_2of3_clean_by_site_action": per_site(support),
        "initial_all_six_2of3": float(support[:, :, 0].all(axis=1).mean()),
        "any_action_all_six_2of3": float(support.any(axis=2).all(axis=1).mean()),
        "all_actions_fused_all_six_2frames": float((seen.sum(axis=(2, 3)) >= 2).all(axis=1).mean()),
        "patch_initial_2of3": float(reroute[:, 0].mean()) if len(reroute) else None,
        "patch_other_action_2of3": float(reroute[:, 1:].any(axis=1).mean()) if len(reroute) else None,
        "query_seen_at_site_by_id_action": [
            per_site(query_seen[query_present & (public["query_id"] == i)]) for i in range(len(QUERY_NAMES))
        ],
        "absent_query_echo_count": int(private["side_target"][~query_present].sum()),
        "echo_rows": int(public["valid"].sum()),
        "merged_echo_rows": int((truth == -2).sum()),
        "clutter_echo_rows": int((truth == -1).sum()),
        "position_error_mm_quantiles": np.quantile(clean_positive, [.5, .9, .99]).round(4).tolist(),
        "motion_mm_mean_by_action": public["motion_mm"].mean(axis=(0, 1)).round(4).tolist(),
        "elapsed_s": round(elapsed, 2),
    }


def manifest_splits(path):
    manifest = json.loads(path.read_text())
    seen = set()
    for name in REPEATS_PER_PARENT:
        parents = manifest[name]
        if len(set(parents)) != len(parents) or seen.intersection(parents):
            raise ValueError(f"parent split {name} contains repeated anatomy")
        seen.update(parents)
    return manifest


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_npz(path, values):
    tmp = path.with_suffix(".writing.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def write_split(name, parents, geometries, kinematics, out, repetitions, offset=0):
    started = time.monotonic()
    severe = name == "stress_test"
    sealed = name in ("validate", "stress_test")
    public = output_arrays(PUBLIC_FIELDS, len(parents) * repetitions)
    private = output_arrays(PRIVATE_FIELDS, len(parents) * repetitions)
    index = 0
    stress_info = []
    n_paired = min(repetitions // len(MODES), int(np.floor(.15 * repetitions + .5)))
    n_controls = repetitions - len(MODES) * n_paired
    for n_parent, parent in enumerate(parents):
        cases = geometries[parent]
        cache = {}
        controls = [("occluded",) if (j + parent) % 5 == 0 else ("intact",) for j in range(n_controls)]
        for local_block, modes in enumerate([MODES] * n_paired + controls):
            block = local_block + offset
            variant = (block // 4) % 4 + offset
            if variant not in cache:
                scene = kinematics.scene(cases[variant % len(cases)], variant, severe=severe)
                cache[variant] = scene, scene.acquisition(variant)
                if severe:
                    stress_info.append(scene.stress_info)
            scene, acquisition = cache[variant]
            sample_block(scene, acquisition, block, variant, modes, public, private, index, severe)
            index += len(modes)
        if (n_parent + 1) % 5 == 0 or n_parent + 1 == len(parents):
            print(f"{name}: {n_parent + 1}/{len(parents)} anatomy parents, {index} episodes, "
                  f"{time.monotonic() - started:.1f} s", flush=True)
    public["action_names"] = np.asarray(ACTIONS)
    public["action_cost"] = ACTION_COST
    public["frame_time_s"] = FRAME_TIME_S
    public["pressure_program_fraction"] = CONTACT_PRESSURE
    public["action_duration_s"] = ACTION_DURATION_S
    public["query_names"] = np.asarray(QUERY_NAMES)
    public["site_nominal_y_mm"] = SITE_Y.astype(np.float32)
    public["capture_schema"] = np.array("ct_active_echo_v2")
    private["semantic_names"] = np.array(list(scene.geometry.names.values()))
    private["query_truth_labels"] = scene.geometry.query_labels
    private["graph_edges"] = scene.geometry.edges.astype(np.int16)
    private["graph_edge_continuation"] = scene.geometry.continuation
    private["graph_edge_kind"] = scene.geometry.edge_kind
    private["graph_edge_clinical_name"] = np.load(JUNCTION_FILE, allow_pickle=False)["edge_mesh_name"]
    path = out / f"ct_{name}.npz"
    truth_path = out / f"ct_{name}_private.npz"
    n_episodes = len(public["echo"])
    report = None if sealed else summarize(public, private, time.monotonic() - started)
    permutation = np.random.default_rng([844201, int(parents[0]), offset]).permutation(n_episodes)
    assert len(np.unique(public["episode_id"])) == n_episodes
    for key in PUBLIC_FIELDS:
        public[key] = public[key][permutation]
    for key in PRIVATE_FIELDS:
        private[key] = private[key][permutation]
    atomic_npz(path, public)
    atomic_npz(truth_path, private)
    if sealed:
        seal = {
            "split": name,
            "episodes": n_episodes,
            "parents": len(parents),
            "capture_sha256": sha256(path),
            "grade_sha256": sha256(truth_path),
            "capture_schema": "ct_active_echo_v2",
        }
        (out / f"ct_{name}_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
        if severe:
            (out / "stress_geometry_private.json").write_text(json.dumps(stress_info, indent=2) + "\n")
        print(f"Sealed {name} capture files with {n_episodes} episodes at {out}", flush=True)
        return
    report.update({
        "elapsed_s": round(time.monotonic() - started, 2),
        "split": name,
        "capture_sha256": sha256(path),
        "grade_sha256": sha256(truth_path),
        "junction_source_sha256": sha256(JUNCTION_FILE),
        "bone_source_sha256": sha256(BONE_FILE),
        "site_nominal_y_mm": SITE_Y.tolist(),
        "actions": list(ACTIONS),
        "query_choices": list(QUERY_NAMES),
        "nominal_frame_budget_by_action": [3] * len(ACTIONS),
        "action_duration_s": ACTION_DURATION_S.tolist(),
    })
    (out / f"ct_{name}_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name}: {report['episodes']} episodes, {report['elapsed_s']:.1f} s, "
          f"{100 * report['cue_observed_fraction']:.1f}% cue coverage, "
          f"{100 * report['any_action_all_six_2of3']:.1f}% six-site observational ceiling", flush=True)


def audit_counterfactual_pairs(directory):
    requirements = {
        "target_absent_vs_occluded": ("target_absent", "occluded"),
        "unrelated_deletion_vs_intact": ("other_absent", "intact"),
    }
    report = {
        "schema": "ct_counterfactual_prefix_v1",
        "prefix": "All public initial packets through the fixed query site and shared start cue/marker metadata.",
        "rival": "A private positive semantic lumen other than the deleted structure, visible at the query site.",
        "revealed": "A localized return (<6 mm) of the deleted structure, in a later local allowed action in the present sibling.",
        "splits": {},
    }
    for split in ("train", "tune", "calibration"):
        with np.load(directory / f"ct_{split}.npz", allow_pickle=False) as data:
            public = {key: data[key] for key in PUBLIC_FIELDS}
        with np.load(directory / f"ct_{split}_private.npz", allow_pickle=False) as data:
            keys = ("pair_id", "matched_prefix", "mode", "truth", "error_mm", "deleted_semantic_id")
            private = {key: data[key] for key in keys}
        pair_ids, mode, truth = [private[key] for key in ("pair_id", "mode", "truth")]
        clean = private["error_mm"] < 6.
        split_report = {key: Counter() for key in requirements}
        query_report = {key: [Counter() for _ in QUERY_NAMES] for key in requirements}
        quartets = Counter()
        for group_id in np.unique(pair_ids):
            rows = np.flatnonzero(pair_ids == group_id)
            if len(rows) != len(MODES):
                continue
            lookup = {mode[i]: i for i in rows}
            site = int(public["query_site"][rows[0]])
            query = int(public["query_id"][rows[0]])
            if private["matched_prefix"][rows].all():
                prefix = truth[rows[0], site, 0]
                quartets["exact_full_prefix"] += 1
                quartets["empty_query_initial"] += bool(np.all(prefix == -9))
                quartets["clutter_or_merge_only_query_initial"] += bool(np.any(prefix != -9) and np.all(prefix < 0))
                quartets["has_anatomical_query_initial"] += bool(np.any(prefix >= 0))
            for name, (absent_mode, present_mode) in requirements.items():
                absent, present = lookup[absent_mode], lookup[present_mode]
                identity = private["deleted_semantic_id"][absent]
                group = np.array([absent, present])
                same = equal_query_prefix(public, group, site)
                initial = truth[present, site, 0]
                rival = np.any((initial > 0) & (initial != identity))
                any_anatomical = np.any(initial >= 0)
                visible_in_present = (truth[present, site, 1:] == identity) & clean[present, site, 1:]
                visible_in_absent = (truth[absent, site, 1:] == identity) & clean[absent, site, 1:]
                assert not visible_in_absent.any()
                any_return = visible_in_present.any(axis=-1).sum(axis=-1)
                conditions = {
                    "all_pairs": True,
                    "exact_full_prefix": same,
                    "exact_full_prefix_empty_query_initial": same and np.all(initial == -9),
                    "exact_full_prefix_no_anatomical_query_initial": same and not any_anatomical,
                    "exact_full_prefix_retains_rival": same and rival,
                    "exact_full_prefix_revealed_any_action_1frame": same and np.any(any_return > 0),
                    "exact_full_prefix_revealed_any_action_2frames": same and np.any(any_return >= 2),
                    "exact_rival_revealed_any_action_1frame": same and rival and np.any(any_return > 0),
                    "exact_rival_revealed_any_action_2frames": same and rival and np.any(any_return >= 2),
                }
                for index, action in enumerate(ACTIONS[1:]):
                    conditions[f"exact_rival_revealed_{action}_1frame"] = same and rival and any_return[index] > 0
                    conditions[f"exact_rival_revealed_{action}_2frames"] = same and rival and any_return[index] >= 2
                for key, condition in conditions.items():
                    split_report[name][key] += bool(condition)
                    query_report[name][query][key] += bool(condition)
        report["splits"][split] = {
            "quartets": dict(quartets),
            "pairs": {key: dict(counts) for key, counts in split_report.items()},
            "pairs_by_query": {key: dict(zip(QUERY_NAMES, query_report[key])) for key in requirements},
        }
    path = directory / "ct_prefix_pair_audit.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "split_manifest.json")
    parser.add_argument("--splits", nargs="+", choices=REPEATS_PER_PARENT, default=["train", "tune", "calibration"])
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument("--episodes-per-parent", type=int)
    parser.add_argument("--parent-limit", type=int)
    parser.add_argument("--block-offset", type=int, default=0)
    parser.add_argument("--allow-validation", action="store_true")
    parser.add_argument("--allow-stress", action="store_true")
    parser.add_argument("--audit-pairs", action="store_true")
    args = parser.parse_args()
    if args.audit_pairs:
        audit_counterfactual_pairs(args.out_dir)
        return
    if "validate" in args.splits and (not args.allow_validation or args.out_dir.resolve() == HERE):
        parser.error("validation capture requires --allow-validation and a distinct --out-dir")
    if "stress_test" in args.splits and (not args.allow_stress or args.out_dir.resolve() == HERE):
        parser.error("stress capture requires --allow-stress and a distinct --out-dir")
    if args.episodes_per_parent is not None and (args.episodes_per_parent <= 0 or args.episodes_per_parent % len(MODES)):
        parser.error("episodes per parent must be a positive multiple of four")
    if not 0 <= args.block_offset < 9000:
        parser.error("block offset out of range")
    manifest = manifest_splits(args.manifest)
    geometries = {}
    for geometry in Geometry.load():
        geometries.setdefault(geometry.parent, []).append(geometry)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        kinematics = KinematicCapture()
        for split in args.splits:
            write_split(split, manifest[split][:args.parent_limit], geometries, kinematics, args.out_dir,
                        args.episodes_per_parent or REPEATS_PER_PARENT[split], args.block_offset)


if __name__ == "__main__":
    main()

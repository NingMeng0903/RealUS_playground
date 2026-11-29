"""Physical CT acquisition programs with body-space shadows and gated burst timing."""
from __future__ import annotations

import argparse
import hashlib
import inspect
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
sys.path.insert(0, str(EXPERIMENT))

from ct_capture import (
    ACTIONS, ACTION_COST, ACTION_DURATION_S, BEAM_ANGLE, CUE_ANGLES, FRAME_SHAPE, FRAME_TIME_S,
    JUNCTION_FILE, K, MAX_DEPTH, MAX_LATERAL, MIN_DEPTH, MIN_LATERAL, MODES, OTHER_QUERY,
    PRIVATE_FIELDS, PUBLIC_FIELDS, QUERY_NAMES, QUERY_SITE, REPEATS_PER_PARENT, SITE_AZIMUTH, SITE_Y,
    Frame, Geometry, KinematicCapture, aperture, atomic_npz, equal_query_prefix, manifest_splits,
    marker_frame, nearest_observed, observe, occlusion, output_arrays, packet_motion, section, sha256,
    summarize, unit, vessel_physics,
)

PROGRAMS = (
    "fixed transverse contact, baseline pressure sequence",
    "fixed original transverse contact, fresh three-frame pressure sequence",
    "nearby circumferential contact with 22-degree heel-toe about the local skin tangent",
    "fixed original transverse contact, three-step differential pressure",
    "short axial sweep from one adjacent section to two pressure frames at the original contact",
)
PLUS_AZIMUTH_DEG = np.array([20., 32., 36., 29., 33., 35.])
HEEL_TOE_DEG = 22.
TRACE_HEIGHT_MM = np.array([18., 18., -18., 18., -18., -18.])
PRESSURE = np.tile([.24, .24, .90], (len(ACTIONS), 1))
PRESSURE[3] = [.18, .56, .94]
PRESSURE = PRESSURE.astype(np.float32)
ROTATION_SPEED_DEG_S = 120.
TRANSLATION_SPEED_MM_S = 85.
GATE_WAIT_LIMIT_S = 1.03
FIELDS = {
    **PUBLIC_FIELDS,
    "motion_rotation_deg": ((len(SITE_Y), len(ACTIONS)), np.float32),
    "cardiac_period_s": ((), np.float32),
    "ecg_gate_epoch_s": ((), np.float32),
}
GRADES = {
    **PRIVATE_FIELDS,
    "shadow_optical_depth_main": (FRAME_SHAPE, np.float32),
    "cardiac_period_s": ((), np.float32),
    "patch_center_mm": ((3,), np.float32),
}
# One gated review burst per site or an independent gated review trial with
# the same menu. Sources produce each alternative at the same scheduled time.
CLOCK = "Each initial or review packet starts on the next public ECG phase after arrival and placement. Same-phase events share a sensing field across candidate reviews."
EXTRA_TIME = "Times are relative to the ECG gate. Charge measured placement time, actual wait to the next ECG gate, and packet dwell for every program."


def ecg_wait(now, period, epoch):
    wait = (epoch - now) % period
    return 0. if wait < 1.e-7 or period - wait < 1.e-7 else float(wait)


def physics_signature():
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for operator in (observe, marker_frame, section, aperture, occlusion, nearest_observed):
        digest.update(inspect.getsource(getattr(operator, "py_func", operator)).encode())
    return digest.hexdigest()


def public_physics_metadata():
    return {
        "action_names": np.asarray(ACTIONS),
        "action_cost": ACTION_COST,
        "program_descriptions": np.asarray(PROGRAMS),
        "frame_time_s": FRAME_TIME_S,
        "action_duration_s": ACTION_DURATION_S,
        "pressure_program_fraction": PRESSURE,
        "clock_model": np.array(CLOCK),
        "clock_budget_scope": np.array(EXTRA_TIME),
        "gate_wait_budget_s": np.array(GATE_WAIT_LIMIT_S, dtype=np.float32),
        "query_names": np.asarray(QUERY_NAMES),
        "site_nominal_y_mm": SITE_Y.astype(np.float32),
        "capture_schema": np.array("ct_active_echo_physical_v3"),
        "physics_signature": np.array(physics_signature()),
    }


@dataclass(frozen=True)
class Contact:
    aperture: np.ndarray
    axes: np.ndarray
    touch: np.ndarray
    skin_tangent: np.ndarray
    route_center: np.ndarray
    neutral_center: np.ndarray
    world_to_neutral: np.ndarray
    missing: bool


def tilt_contact(contact, angle_deg):
    rotation = Rotation.from_rotvec(np.deg2rad(angle_deg) * contact.skin_tangent).as_matrix()
    axes = rotation @ contact.axes
    # The aperture sits 0.45 mm outside the contact; the skin pivot stays put.
    return Contact(
        contact.touch - .45 * axes[:, 2], axes, contact.touch, contact.skin_tangent,
        contact.route_center, contact.neutral_center, contact.world_to_neutral, contact.missing,
    )


class PhysicalGeometry:
    """Intersect each lumen centerline and bone triangle in the true probe plane."""

    def __init__(self, sweeper):
        self.sweeper = sweeper

    def contact(self, height, angle):
        world = self.sweeper
        center, basis, neutral, rest_basis = world.route_at(height)
        scan_skin = world.skin[np.abs(world.skin_nominal_y - center[1]) < 125.]
        skin_cut = section(scan_skin, center, basis)
        theta = np.deg2rad(angle)
        outward = np.array([np.cos(theta), np.sin(theta)])
        across = np.array([-outward[1], outward[0]])
        span = aperture(np.zeros(2), outward, skin_cut)
        missing = not np.isfinite(span)
        distance = 0. if missing else span
        uv = outward * distance
        in_plane = basis[:, [0, 2]]
        touch = center + in_plane @ uv
        if not missing:
            segment = skin_cut[:, 1] - skin_cut[:, 0]
            fraction = ((uv - skin_cut[:, 0]) * segment).sum(axis=1)
            fraction /= np.maximum(1.e-12, (segment * segment).sum(axis=1))
            foot = skin_cut[:, 0] + np.clip(fraction, 0., 1.)[:, None] * segment
            closest = np.linalg.norm(foot - uv, axis=1).argmin()
            selected = segment[closest]
            if np.linalg.norm(selected) > 1.e-9:
                tangent = unit(selected)
                if np.dot(tangent, across) < 0.:
                    tangent = -tangent
                across = tangent
        along = in_plane @ across
        depth = np.cross(along, basis[:, 1])
        if np.dot(depth, in_plane @ outward) > 0.:
            along, depth = -along, -depth
        axes = np.column_stack((along, basis[:, 1], depth))
        return Contact(touch - .45 * depth, axes, touch, along, center, neutral,
                       rest_basis @ basis.T, missing)

    def frame(self, contact):
        world = self.sweeper
        probe, axes = contact.aperture, contact.axes
        a = (world.start - probe) @ axes[:, 1]
        b = (world.end - probe) @ axes[:, 1]
        edges = np.flatnonzero((a > 0.) != (b > 0.))
        fraction = a[edges] / (a[edges] - b[edges])
        tangent = unit(world.end[edges] - world.start[edges])
        points = world.start[edges] + fraction[:, None] * (world.end[edges] - world.start[edges])
        label = world.geometry.continuation[edges]
        radius = (1. - fraction) * world.radius_start[edges] + fraction * world.radius_end[edges]
        diameter = 2. * radius / np.sqrt(np.maximum(.58, np.abs(tangent @ axes[:, 1])))
        local = (points - probe) @ axes[:, [0, 2]]
        width = np.minimum(MAX_LATERAL, MIN_LATERAL + local[:, 1] * np.tan(BEAM_ANGLE))
        inside = (np.abs(local[:, 0]) <= width) & (local[:, 1] >= MIN_DEPTH) & (local[:, 1] <= MAX_DEPTH)
        inside &= not contact.missing
        # With heel-toe the far/deep side of a cut can shift axially by ~45 mm.
        # The exact plane and 2D ray test remain valid beyond that acceleration bound.
        bone_nearby = world.bone[np.abs(world.bone_nominal_y - probe[1]) < 155.]
        bone_cut = section(bone_nearby, probe, axes)
        blocked = occlusion(np.zeros(2), local[inside], bone_cut)
        main = np.flatnonzero(label == 0)
        if len(main):
            selected = main[np.linalg.norm(points[main] - contact.route_center, axis=1).argmin()]
            main_xyz, main_tangent = points[selected], tangent[selected]
            if np.dot(main_tangent, axes[:, 1]) > 0.:
                main_tangent = -main_tangent
        else:
            main_xyz = main_tangent = np.full(3, np.nan)
        inv = contact.world_to_neutral
        neutral_probe = contact.neutral_center + inv @ (probe - contact.route_center)
        return Frame(probe, axes, neutral_probe, inv, points[inside], local[inside], diameter[inside],
                     label[inside], edges[inside], blocked, main_xyz, main_tangent, contact.missing)

    def acquisition(self, variant):
        world = self.sweeper
        rng = np.random.default_rng([world.geometry.parent, world.geometry.scene, variant, 69233])
        angle_error = rng.normal(0., 4.8, len(SITE_Y))
        height_error = rng.normal(0., 1.6, len(SITE_Y))
        frames = []
        references = []
        for site, nominal in enumerate(SITE_Y):
            site_y = nominal + height_error[site]
            angle = SITE_AZIMUTH[site] + angle_error[site]
            fixed = self.contact(site_y, angle)
            alternate = self.contact(site_y, angle + PLUS_AZIMUTH_DEG[site])
            plus = self.frame(tilt_contact(alternate, HEEL_TOE_DEG))
            trace = self.frame(self.contact(site_y + TRACE_HEIGHT_MM[site], angle))
            original = self.frame(fixed)
            references.append(fixed)
            frames.append(((original,) * 3, (original,) * 3, (plus,) * 3,
                           (original,) * 3, (trace, original, original)))
        cue = [self.frame(self.contact(SITE_Y[0] + 2., azimuth)) for azimuth in CUE_ANGLES]
        site_centers = np.stack([world.route_at(y)[0] for y in SITE_Y])
        neutral_centers = np.stack([world.route_at(y)[2] for y in SITE_Y])
        neutral_rotations = np.stack([world.route_at(y)[3] @ world.route_at(y)[1].T for y in SITE_Y])
        return frames, references, cue, site_centers, neutral_centers, neutral_rotations


@dataclass(frozen=True)
class ShadowPatch:
    center: np.ndarray
    axes: np.ndarray
    scale: np.ndarray
    opacity: float


def ray_optical_depth(probe, points, patch):
    """Integrate a smooth anisotropic body-fixed absorber along each acoustic ray."""
    if patch is None:
        return np.zeros(len(points))
    rel = points - probe
    ray_length = np.linalg.norm(rel, axis=1)
    origin = ((probe - patch.center) @ patch.axes) / patch.scale
    direction = ((rel @ patch.axes) / patch.scale) / np.maximum(1.e-6, ray_length[:, None])
    length = np.minimum(38., ray_length)
    # Eight midpoints over the segment near the skin where this patch exists.
    sample_t = length[:, None] * ((np.arange(8) + .5) / 8.)
    at = origin + sample_t[..., None] * direction[:, None]
    density = np.exp(-.5 * (at * at).sum(axis=-1))
    return patch.opacity * length * density.mean(axis=1)


class Tape:
    """A single patient, clock, and sensor field shared by every counterfactual."""

    def __init__(self, rng, geometry):
        self.field_key = int(rng.integers(1, 2147483647))
        self.period = float(rng.uniform(.69, GATE_WAIT_LIMIT_S))
        self.epoch = float(rng.uniform(0., self.period))
        self.gate = float(rng.uniform(-.50, .50))
        self.phase_drift = rng.normal(0., .045, len(SITE_Y))
        self.compression, self.pulse = vessel_physics(geometry, rng)
        self.edge_jitter = rng.normal(0., 1., (len(geometry.edges), 5))
        self.pose_bias = rng.normal(0., .47, (len(SITE_Y), 3))
        self.rotation_bias = Rotation.from_rotvec(rng.normal(0., np.deg2rad(.68), (len(SITE_Y), 3))).as_matrix()
        self.clutter_rate = float(rng.uniform(.17, .42))
        self.contact_gain = float(rng.uniform(.98, 1.25))
        self.events = {}

    def event(self, site, t):
        key = (site, int(round(float(t) * 1000.)))
        if key not in self.events:
            rng = np.random.default_rng([self.field_key, site, key[1] % (2**32)])
            shape = self.edge_jitter.shape
            jitter = .74 * self.edge_jitter + .67 * rng.normal(0., 1., shape)
            draws = rng.random((shape[0], 2))
            artifact = rng.random(18)
            gain = self.contact_gain * (1. + .09 * np.sin(3. * t + .30 * site + self.gate))
            gain *= .18 if rng.random() < .035 else 1.
            pressure_error = rng.normal(0., .018)
            tracker = self.pose_bias[site] + rng.normal(0., .18, 3)
            phase = self.gate + self.phase_drift[site] + 2. * np.pi * t / self.period
            self.events[key] = jitter, draws, artifact, gain, pressure_error, tracker, phase
        return self.events[key]

    def capture(self, frame, site, t, pressure, patch, removed=-99):
        jitter, draws, artifact, gain, pressure_error, tracker, phase = self.event(site, t)
        pose, axes, neutral_plane, inv = marker_frame(frame, self.rotation_bias[site], tracker)
        tau = ray_optical_depth(frame.origin, frame.points, patch)
        beams = frame.origin + 32. * frame.axes[:, 2] + np.array([-12., 0., 12.])[:, None] * frame.axes[:, 0]
        scatter = 1. - np.exp(-ray_optical_depth(frame.origin, beams, patch).max(initial=0.))
        result = observe(
            frame.local, frame.points, frame.diameter, frame.label, frame.edge, frame.shadow, pose, axes,
            neutral_plane, inv, self.compression, self.pulse, jitter[frame.edge], draws[frame.edge],
            artifact, phase, removed, gain, np.exp(-tau), pressure + pressure_error,
            self.clutter_rate, .13 + .53 * scatter, 0.,
        )
        main_points = frame.points[frame.label == 0]
        main_tau = ray_optical_depth(frame.origin, main_points, patch)
        return result, pose, axes, main_tau.max(initial=0.)


@njit(cache=True)
def physical_response(echo, valid, pressure, can_compare):
    mask = np.zeros((3, K, 2), np.bool_)
    prior = np.full(K, -1, np.int16)
    for tick in range(1, 3):
        if not can_compare[tick - 1]:
            continue
        previous = tick - 1
        match = nearest_observed(echo[tick], valid[tick], echo[previous], valid[previous])
        delta_pressure = pressure[tick] - pressure[previous]
        for row in range(K):
            item = match[row]
            if item < 0:
                continue
            earlier = echo[previous, item, 5]
            current = echo[tick, row, 5]
            if abs(delta_pressure) < .05:
                average = max(1., .5 * (earlier + current))
                echo[tick, row, 7] = min(.75, abs(current - earlier) / average)
                mask[tick, row, 1] = True
            elif delta_pressure > .11 and earlier >= 1.:
                if tick == 2 and prior[item] >= 0:
                    original = echo[0, prior[item], 5]
                    if abs(pressure[0] - pressure[1]) < .05:
                        earlier = .5 * (earlier + original)
                    elif pressure[0] < pressure[1] and original >= 1.:
                        earlier = original
                        delta = pressure[tick] - pressure[0]
                        echo[tick, row, 6] = max(0., min(1., .66 * (earlier - current) / (earlier * delta)))
                        mask[tick, row, 0] = True
                        continue
                echo[tick, row, 6] = max(0., min(1., .66 * (earlier - current) / (earlier * delta_pressure)))
                mask[tick, row, 0] = True
                if mask[previous, item, 1]:
                    echo[tick, row, 7] = echo[previous, item, 7]
                    mask[tick, row, 1] = True
        prior = match
    return mask


def angular_steps(axes):
    within = np.einsum("...ij,...ij->...", axes[:, :, 1:], axes[:, :, :-1])
    relocation = np.einsum("...ij,...ij->...", axes[:, :, 0], axes[:, :1, -1])
    within = np.rad2deg(np.arccos(np.clip((within - 1.) / 2., -1., 1.))).sum(axis=2)
    relocation = np.rad2deg(np.arccos(np.clip((relocation - 1.) / 2., -1., 1.)))
    relocation[:, 0] = 0.
    return within + relocation


def annotate_junction(latent, labels, side, junction):
    near = np.linalg.norm(latent - junction, axis=1) < 24.
    return ((labels == 0) | side) & near


def draw_patch(rng, contact):
    axes = contact.axes
    center = contact.touch + axes @ np.array([rng.uniform(-12., 12.), rng.uniform(-8., 8.), rng.uniform(7., 12.)])
    scale = np.array([rng.uniform(9., 15.), rng.uniform(10., 20.), rng.uniform(4.8, 8.5)])
    return ShadowPatch(center, axes, scale, float(rng.uniform(.31, .58)))


def sample(sweeper, acquisition, block, variant, modes, public, private, start, *, query_id=None):
    frames, references, seed_frames, center, neutral, neutral_rotation = acquisition
    geometry = sweeper.geometry
    rng = np.random.default_rng([geometry.parent, geometry.scene, block, 2063821])
    tape = Tape(rng, geometry)
    site_inputs = rng.random(len(SITE_Y))
    query = (block + geometry.parent) % len(QUERY_NAMES) if query_id is None else query_id
    site = int(QUERY_SITE[query])
    target = geometry.query_labels[query]
    other = geometry.query_labels[OTHER_QUERY[query]]
    junction = sweeper.query_junction(query)
    candidate = len(modes) == len(MODES) and rng.random() < .25
    patch_site = site if candidate or rng.random() < .65 else int(rng.integers(len(SITE_Y)))
    if references[patch_site].missing:
        patch_site = int(np.argmin(np.where([c.missing for c in references], np.inf, site_inputs)))
    patch = draw_patch(rng, references[patch_site])
    structural = np.array([candidate or mode == "occluded" for mode in modes])
    ends = slice(start, start + len(modes))
    ids = rng.integers(1, np.iinfo(np.int64).max, len(modes), dtype=np.int64)
    cue = cue_neutral = np.zeros(3, np.float32)
    has_cue = False
    for j, frame in enumerate(seed_frames):
        (echo, echo_neutral, labels, *_), *_ = tape.capture(frame, 0, -.1 - .8 * j, .25, None)
        hit = np.flatnonzero(labels == 0)
        if len(hit):
            cue, cue_neutral = echo[hit[0], :3], echo_neutral[hit[0]]
            has_cue = True
            break
    public["anchor"][ends] = cue
    public["anchor_neutral"][ends] = cue_neutral
    public["anchor_valid"][ends] = has_cue
    public["query_id"][ends], public["query_site"][ends] = query, site
    public["site_center"][ends] = center + tape.pose_bias
    public["site_center_neutral"][ends] = neutral
    public["neutral_rotation"][ends] = neutral_rotation @ tape.rotation_bias.transpose(0, 2, 1)
    public["site_axis"][ends] = np.einsum("nij,nj->ni", tape.rotation_bias, sweeper.pose_axes)
    public["episode_id"][ends], private["episode_id"][ends] = ids, ids
    private["parent_seed"][ends], private["scene_seed"][ends] = geometry.parent, geometry.scene
    private["pair_id"][ends], private["variant"][ends] = geometry.parent * 10000 + block, variant
    private["mode"][ends], private["structural_dropout"][ends] = modes, structural
    removed = [target if m == "target_absent" else other if m == "other_absent" else -1 for m in modes]
    private["deleted_semantic_id"][ends] = removed
    private["anatomical_branch_deleted"][ends] = np.array(removed) >= 0
    private["query_present"][ends] = np.array(modes) != "target_absent"
    private["query_junction_xyz"][ends] = np.where(private["query_present"][ends, None], junction, np.nan)
    private["patch_site"][ends] = np.where(structural, patch_site, -1)
    private["patch_center_mm"][ends] = np.where(structural[:, None], patch.center, np.nan)
    private["matched_prefix_candidate"][ends] = candidate
    private["ungated_control"][ends] = False
    private["shape_beta"][ends], private["pose_q_rad"][ends] = sweeper.beta, sweeper.pose_q
    private["cardiac_period_s"][ends] = tape.period
    public["cardiac_period_s"][ends], public["ecg_gate_epoch_s"][ends] = tape.period, tape.epoch

    for station, action, tick in np.ndindex(FRAME_SHAPE):
        source = frames[station][action][tick]
        address = (ends, station, action, tick)
        private["main_xyz"][address], private["main_tangent"][address] = source.main, source.tangent
        private["main_valid"][address] = np.isfinite(source.main).all()
        private["main_in_sector"][address] = (source.label == 0).any()
        private["main_bone_shadow"][address] = ((source.label == 0) & source.shadow).any()
        private["bone_shadow"][address] = source.shadow.sum()
        private["has_skin_contact"][address] = not source.fallback

        t, p = FRAME_TIME_S[action, tick], PRESSURE[action, tick]
        for i, m in enumerate(modes):
            index = (start + i, station, action, tick)
            deleted = removed[i] if removed[i] >= 0 else -99
            result, pose, axes, tau = tape.capture(source, station, float(t), float(p),
                                                   patch if structural[i] else None, deleted)
            echoes, neutral_echoes, labels, edge, latent, error = result
            public["echo"][index], public["neutral_xyz"][index] = echoes, neutral_echoes
            public["valid"][index] = labels != -9
            public["pose"][index], public["axes"][index] = pose, axes
            private["truth"][index], private["edge_id"][index] = labels, edge
            private["error_mm"][index], private["latent_xyz"][index] = error, latent
            side = labels == target
            private["side_target"][index] = side
            private["near_query_junction"][index] = annotate_junction(latent, labels, side, junction) & (m != "target_absent")
            private["shadow_optical_depth_main"][index] = tau

    for i in range(start, ends.stop):
        public["motion_mm"][i] = packet_motion(public["pose"][i])
        public["motion_rotation_deg"][i] = angular_steps(public["axes"][i].astype(float))
        for station, action in np.ndindex(FRAME_SHAPE[:2]):
            address = (i, station, action)
            when = frames[station][action]
            # Only the same physical contact supports a temporal pressure/phase estimate.
            can_compare = np.array([when[j] is when[j + 1] for j in range(2)])
            public["response_valid"][address] = physical_response(
                public["echo"][address], public["valid"][address], PRESSURE[action], can_compare,
            )
    private["matched_prefix"][ends] = candidate and equal_query_prefix(public, ends, site)


def angle_between(a, b):
    return np.rad2deg(np.arccos(np.clip(np.einsum("...i,...i->...", a, b), -1., 1.)))


def physics_summary(public, private):
    axes = public["axes"].astype(float)
    normals = angle_between(axes[:, :, :1, 0, :, 1], axes[:, :, :, 0, :, 1])
    poses = public["pose"].astype(float)
    jump = np.linalg.norm(poses[:, :, 1:, 0] - poses[:, :, :1, -1], axis=-1)
    angles = np.einsum("...ij,...ij->...", axes[:, :, 1:, 0], axes[:, :, :1, -1])
    yaw = np.rad2deg(np.arccos(np.clip((angles - 1.) / 2., -1., 1.)))
    reposition = jump / TRANSLATION_SPEED_MM_S + yaw / ROTATION_SPEED_DEG_S
    # Rotation and translation timing margins are scanner feasibility checks.
    inter_frame = np.linalg.norm(np.diff(poses, axis=3), axis=-1) / TRANSLATION_SPEED_MM_S
    inter_frame += angle_between(axes[:, :, :, 1:, :, 1], axes[:, :, :, :-1, :, 1]) / ROTATION_SPEED_DEG_S
    response = public["response_valid"].sum(axis=(0, 1, 3, 4))
    denominator = np.maximum(1, public["valid"].sum(axis=(0, 1, 3, 4)))
    return {
        "oblique_angle_deg_min_median_max": np.quantile(normals[:, :, 2], [0., .5, 1.]).round(4).tolist(),
        "repeat_normal_error_deg_max": float(normals[:, :, 1].max()),
        "review_move_time_first_frame_s_max": np.max(reposition, axis=(0, 1)).round(4).tolist(),
        "review_setup_time_first_frame_available_s": float(FRAME_TIME_S[1, 0]),
        "within_packet_step_time_s_max": np.max(inter_frame, axis=(0, 1, 3)).round(4).tolist(),
        "within_packet_step_time_s_available": .6,
        "response_valid_by_program_compression_pulse": (response / denominator[:, None]).round(4).tolist(),
        "skin_contact_fraction": float(private["has_skin_contact"].mean()),
    }


def write_split(split, parents, anatomies, kinematics, repeat, out):
    started = time.monotonic()
    count = repeat * len(parents)
    public, private = output_arrays(FIELDS, count), output_arrays(GRADES, count)
    paired = min(repeat // 4, int(np.floor(.15 * repeat + .5)))
    cursor = 0
    for j, parent in enumerate(parents):
        assets = anatomies[parent]
        cache = {}
        controls = [("occluded",) if (i + parent) % 5 == 0 else ("intact",) for i in range(repeat - 4 * paired)]
        for block, modes in enumerate([MODES] * paired + controls):
            variant = (block // 4) % 4
            if variant not in cache:
                sweeper = kinematics.scene(assets[variant % len(assets)], variant)
                cache[variant] = sweeper, PhysicalGeometry(sweeper).acquisition(variant)
            sweeper, acquisition = cache[variant]
            sample(sweeper, acquisition, block, variant, modes, public, private, cursor)
            cursor += len(modes)
        if (j + 1) % 5 == 0 or j + 1 == len(parents):
            print(f"{split}: {j + 1}/{len(parents)} parents; {cursor} episodes; {time.monotonic() - started:.1f}s", flush=True)

    geometry = sweeper.geometry
    report = summarize(public, private, time.monotonic() - started)
    report.update(physics_summary(public, private))
    public.update(public_physics_metadata())
    with np.load(JUNCTION_FILE, allow_pickle=False) as archive:
        private.update(
            semantic_names=np.array(list(geometry.names.values())), query_truth_labels=geometry.query_labels,
            graph_edges=geometry.edges.astype(np.int16), graph_edge_continuation=geometry.continuation,
            graph_edge_kind=geometry.edge_kind, graph_edge_clinical_name=archive["edge_mesh_name"],
        )
    order = np.random.default_rng([98473, parents[0]]).permutation(count)
    for key in FIELDS:
        public[key] = public[key][order]
    for key in GRADES:
        private[key] = private[key][order]
    a, b = out / f"ct_{split}.npz", out / f"ct_{split}_private.npz"
    atomic_npz(a, public)
    atomic_npz(b, private)
    report.update(
        split=split, capture_sha256=sha256(a), grade_sha256=sha256(b), source_sha256=sha256(JUNCTION_FILE),
        capture_code_sha256=sha256(Path(__file__)), physics_signature=physics_signature(),
        clock=CLOCK, clock_budget_scope=EXTRA_TIME,
        programs=dict(zip(ACTIONS, PROGRAMS)), elapsed_s=round(time.monotonic() - started, 2),
    )
    (out / f"ct_{split}_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{split}: saved {count} episodes and manifest", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--splits", nargs="+", default=["train", "tune"], choices=["train", "tune", "calibration"])
    cli.add_argument("--calibration-lock", type=Path)
    cli.add_argument("--out-dir", type=Path, default=HERE)
    cli.add_argument("--episodes-per-parent", type=int)
    cli.add_argument("--parent-limit", type=int)
    args = cli.parse_args()
    if "calibration" in args.splits and (args.calibration_lock is None or not args.calibration_lock.is_file()):
        cli.error("calibration capture requires the reader's frozen selection manifest")
    if args.out_dir.resolve() == EXPERIMENT:
        cli.error("physical_v3 output must use a directory separate from v2")
    if args.episodes_per_parent is not None and (args.episodes_per_parent < 4 or args.episodes_per_parent % 4):
        cli.error("episodes per parent must be a multiple of four")
    split = manifest_splits(EXPERIMENT / "split_manifest.json")
    anatomies = {}
    for anatomy in Geometry.load():
        anatomies.setdefault(anatomy.parent, []).append(anatomy)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        kin = KinematicCapture()
        for name in args.splits:
            parents = split[name][:args.parent_limit]
            write_split(name, parents, anatomies, kin, args.episodes_per_parent or REPEATS_PER_PARENT[name], args.out_dir)


if __name__ == "__main__":
    main()

"""Capture contiguous, clinician-cued local scans with the physical CT renderer."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "physical_v3"))
from capture_physical import (
    ACTIONS, PRESSURE as CONTACT_PRESSURE, FIELDS, FRAME_SHAPE, FRAME_TIME_S, GRADES, HEEL_TOE_DEG,
    JUNCTION_FILE, Geometry, KinematicCapture, PhysicalGeometry, Tape,
    angular_steps, annotate_junction, atomic_npz, draw_patch, ecg_wait, manifest_splits,
    output_arrays, packet_motion, physical_response, physics_signature, public_physics_metadata,
    ray_optical_depth, sha256, tilt_contact, unit,
)

STEP_MM = 6.5
REFERENCE_Y = np.array([-622., -831., -1065.])
CORRIDOR_NAMES = ("proximal_thigh", "knee", "calf")
VASCULAR_ROLES = ("deep_venous_trunk", "arterial_trunk")
PRESCAN_AZIMUTH = np.array([
    [48., 73., 23., -4., 99.],
    [-117., -144., -88., -166., -58.],
    [-65., -95., -33., -132., 3.],
])
PLUS_SHIFT = np.array([24., 28., 32.])
# A predeclared axial lead counteracts the heel-toe section shift at a typical
# 35-mm depth. This is a public corridor rule with no lumen-dependent offset.
OBLIQUE_LEAD_MM = 13.
TRACE_LEAD_MM = 6.5
PRESCAN_DWELL_S = .24
MODES = ("intact", "occluded", "side_absent", "other_absent")
SIDE_QUERY = (0, 1, 0)
OTHER_QUERY = (2, 0, 1)
PUBLIC_V4 = {
    **FIELDS,
    "cue_address": ((4,), np.int8),
    "cue_valid": ((), np.bool_),
    "cue_role": ((), np.int8),
    "corridor_id": ((), np.int8),
    "station_arc_mm": ((6,), np.float32),
    "station_nominal_y_mm": ((6,), np.float32),
    "prescan_seconds": ((), np.float32),
    "prescan_distance_mm": ((), np.float32),
    "prescan_attempts": ((), np.int8),
}
PRIVATE_V4 = {
    **GRADES,
    "target_mask": (FRAME_SHAPE + (16,), np.bool_),
    "target_xyz": (FRAME_SHAPE + (3,), np.float32),
    "target_tangent": (FRAME_SHAPE + (3,), np.float32),
    "target_valid": (FRAME_SHAPE, np.bool_),
    "target_bone_shadow": (FRAME_SHAPE, np.bool_),
    "target_in_sector": (FRAME_SHAPE, np.bool_),
    "target_role": ((), np.int8),
    "context_side_present": ((), np.bool_),
    "context_side_query_id": ((), np.int8),
}
DURATIONS = {"train": 32, "tune": 32}


@dataclass(frozen=True)
class Shot:
    frame: object
    center: np.ndarray
    tangent: np.ndarray


def measure_truth_section(sweeper, pose):
    """Independent continuum target grading at the actual physical probe plane."""
    probe, axis = pose.aperture, pose.axes[:, 1]
    alpha = (sweeper.start - probe) @ axis
    beta = (sweeper.end - probe) @ axis
    cuts = np.flatnonzero((alpha > 0.) != (beta > 0.))
    pct = alpha[cuts] / (alpha[cuts] - beta[cuts])
    delta = sweeper.end[cuts] - sweeper.start[cuts]
    points = sweeper.start[cuts] + pct[:, None] * delta
    group = sweeper.geometry.continuation[cuts]
    centers = np.full((2, 3), np.nan)
    tangents = centers.copy()
    for role in range(2):
        present = np.flatnonzero(group == role)
        if len(present):
            i = present[np.linalg.norm(points[present] - pose.route_center, axis=1).argmin()]
            centers[role] = points[i]
            d = unit(delta[i])
            tangents[role] = d if np.dot(d, axis) < 0. else -d
    return centers, tangents


class LocalTrajectory:
    def __init__(self, sweeper, corridor, variant):
        self.sweeper = sweeper
        self.corridor = corridor
        self.engine = PhysicalGeometry(sweeper)
        seed = [sweeper.geometry.parent, sweeper.geometry.scene, variant, corridor, 713291]
        rng = np.random.default_rng(seed)
        self.azimuth = PRESCAN_AZIMUTH[corridor] + rng.normal(0., 3.)
        self.height = REFERENCE_Y[corridor] + rng.uniform(-8., 8.) - np.arange(6) * STEP_MM

        self.references = [self.engine.contact(h, self.azimuth[0]) for h in self.height]
        self.prescan = [self.shot(self.engine.contact(self.height[0], angle)) for angle in self.azimuth]
        self.marker = np.stack([sweeper.route_at(h)[0] for h in self.height])
        self.neutral = np.stack([sweeper.route_at(h)[2] for h in self.height])
        self.basis = np.stack([sweeper.route_at(h)[1] for h in self.height])
        self.neutral_rotation = np.stack([sweeper.route_at(h)[3] @ b.T for h, b in zip(self.height, self.basis)])
        self.cache = {}

    def shot(self, contact):
        center, tangent = measure_truth_section(self.sweeper, contact)
        return Shot(self.engine.frame(contact), center, tangent)

    def programs(self, prescan_index):
        if prescan_index in self.cache:
            return self.cache[prescan_index]
        azimuth = self.azimuth[prescan_index]
        result = []
        for site, y in enumerate(self.height):
            fixed = self.prescan[prescan_index] if site == 0 else self.shot(self.engine.contact(y, azimuth))
            side = self.engine.contact(y + OBLIQUE_LEAD_MM, azimuth + PLUS_SHIFT[self.corridor])
            oblique = self.shot(tilt_contact(side, HEEL_TOE_DEG))
            shifted = self.shot(self.engine.contact(y + TRACE_LEAD_MM, azimuth))
            result.append(((fixed,) * 3, (fixed,) * 3, (oblique,) * 3, (fixed,) * 3, (shifted, fixed, fixed)))
        self.cache[prescan_index] = result
        return result


def rotation_degrees(a, b):
    return np.rad2deg(np.arccos(np.clip((np.sum(a * b) - 1.) / 2., -1., 1.)))


def find_click(tape, route, patch, deleted, target_role):
    """Fixed seeker order. Identification occurs only during the t0 handoff."""
    elapsed, traveled = 0., 0.
    current = None
    attempts = 0
    for ix, shot in enumerate(route.prescan):
        if shot.frame.fallback:
            continue
        result, pose, axes, _ = tape.capture(shot.frame, 0, 0., float(CONTACT_PRESSURE[0, 0]), patch, deleted)
        if current is not None:
            length = np.linalg.norm(pose - current[0])
            elapsed += length / 85. + rotation_degrees(axes, current[1]) / 120.
            traveled += length
        elapsed += ecg_wait(elapsed, tape.period, tape.epoch) + PRESCAN_DWELL_S
        current = pose, axes
        attempts += 1
        echo, neutral, label, edge, latent, error = result
        choices = np.flatnonzero((label == target_role) & (error < 6.))
        if len(choices):
            selected = choices[np.argmin(error[choices])]
            return ix, int(selected), result, elapsed, traveled, attempts
    return 0, -1, None, elapsed, traveled, attempts


def capture_episode(route, block, variant, modes, public, private, start):
    sweeper, corridor = route.sweeper, route.corridor
    geometry = sweeper.geometry
    rng = np.random.default_rng([geometry.parent, geometry.scene, block, corridor, 1094387])
    tape = Tape(rng, geometry)
    target_role = (block // 3 + geometry.parent) % 2
    context = SIDE_QUERY[corridor]
    sibling = OTHER_QUERY[corridor]
    side_label = geometry.query_labels[context]
    sibling_label = geometry.query_labels[sibling]
    junction = sweeper.query_junction(context)
    candidate = len(modes) == len(MODES) and rng.random() < .25
    patch_site = int(rng.integers(6)) if rng.random() < .78 else 0
    patch = draw_patch(rng, route.references[patch_site])
    ids = rng.integers(1, np.iinfo(np.int64).max, len(modes), dtype=np.int64)
    for i, mode in enumerate(modes):
        e = start + i
        deletion = side_label if mode == "side_absent" else sibling_label if mode == "other_absent" else -99
        optical_patch = patch if candidate or mode == "occluded" else None
        prescan_id, cue, witness, pre_s, pre_mm, tries = find_click(tape, route, optical_patch, deletion, target_role)
        acquisition = route.programs(prescan_id)
        public["cue_valid"][e] = public["anchor_valid"][e] = cue >= 0
        public["cue_address"][e] = [0,0,0,cue] if cue >= 0 else [-1,-1,-1,-1]
        public["cue_role"][e] = target_role if cue >= 0 else -1
        public["corridor_id"][e] = corridor
        public["site_center"][e] = route.marker + tape.pose_bias
        public["site_axis"][e] = np.einsum("nij,nj->ni", tape.rotation_bias, route.basis[:, :, 1])
        public["site_center_neutral"][e] = route.neutral
        public["neutral_rotation"][e] = route.neutral_rotation @ tape.rotation_bias.transpose(0, 2, 1)
        public["station_arc_mm"][e] = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route.marker, axis=0), axis=1))]
        public["station_nominal_y_mm"][e] = route.height
        public["cardiac_period_s"][e] = tape.period
        # t0 is the ECG-gated click, so subsequent scan gates are relative to it.
        public["ecg_gate_epoch_s"][e] = 0.
        public["prescan_seconds"][e] = pre_s
        public["prescan_distance_mm"][e] = pre_mm
        public["prescan_attempts"][e] = tries
        public["query_id"][e] = public["query_site"][e] = 0
        public["episode_id"][e] = private["episode_id"][e] = ids[i]
        private["parent_seed"][e], private["scene_seed"][e] = geometry.parent, geometry.scene
        private["pair_id"][e], private["variant"][e] = geometry.parent * 10000 + block, variant
        private["mode"][e] = mode
        private["shape_beta"][e], private["pose_q_rad"][e] = sweeper.beta, sweeper.pose_q
        private["cardiac_period_s"][e] = tape.period
        private["target_role"][e], private["context_side_query_id"][e] = target_role, context
        private["query_present"][e] = True
        private["context_side_present"][e] = mode != "side_absent"
        private["query_junction_xyz"][e] = junction if mode != "side_absent" else np.nan
        private["anatomical_branch_deleted"][e] = deletion >= 0
        private["deleted_semantic_id"][e] = deletion if deletion >= 0 else -1
        private["structural_dropout"][e] = optical_patch is not None
        private["patch_center_mm"][e] = patch.center if optical_patch is not None else np.nan
        private["patch_site"][e] = patch_site if optical_patch is not None else -1
        private["matched_prefix_candidate"][e] = False
        private["matched_prefix"][e] = False
        private["ungated_control"][e] = False
        for site, program, tick in np.ndindex(FRAME_SHAPE):
            item = acquisition[site][program][tick]
            frame = item.frame
            address = (e,site,program,tick)
            t = float(FRAME_TIME_S[program, tick])
            pressure = float(CONTACT_PRESSURE[program, tick])
            result, pose, axes, tau = tape.capture(frame, site, t, pressure, optical_patch, deletion)
            echo, neutral_echo, labels, edges, latent, error = result
            public["pose"][address], public["axes"][address] = pose, axes
            public["echo"][address], public["neutral_xyz"][address] = echo, neutral_echo
            public["valid"][address] = labels != -9
            private["truth"][address], private["edge_id"][address] = labels, edges
            private["latent_xyz"][address], private["error_mm"][address] = latent, error
            private["target_mask"][address] = labels == target_role
            side = labels == side_label
            private["side_target"][address] = side
            private["near_query_junction"][address] = annotate_junction(latent, labels, side, junction) & (mode != "side_absent")
            private["main_xyz"][address], private["main_tangent"][address] = item.center[0], item.tangent[0]
            private["main_valid"][address] = np.isfinite(item.center[0]).all()
            private["main_in_sector"][address] = (frame.label == 0).any()
            private["main_bone_shadow"][address] = ((frame.label == 0) & frame.shadow).any()
            private["bone_shadow"][address] = frame.shadow.sum()
            private["has_skin_contact"][address] = not frame.fallback
            center, tangent = item.center[target_role], item.tangent[target_role]
            private["target_xyz"][address], private["target_tangent"][address] = center, tangent
            private["target_valid"][address] = np.isfinite(center).all()
            private["target_in_sector"][address] = (frame.label == target_role).any()
            private["target_bone_shadow"][address] = ((frame.label == target_role) & frame.shadow).any()
            private["shadow_optical_depth_main"][address] = tau
            if cue >= 0 and site == program == tick == 0:
                if not np.array_equal(echo, witness[0]) or not np.array_equal(labels, witness[2]):
                    raise AssertionError("Click frame is not the genuine handoff capture")
                public["anchor"][e] = echo[cue, :3]
                public["anchor_neutral"][e] = neutral_echo[cue]
        if cue < 0:
            public["anchor"][e] = public["anchor_neutral"][e] = 0.
        public["motion_mm"][e] = packet_motion(public["pose"][e])
        public["motion_rotation_deg"][e] = angular_steps(public["axes"][e].astype(float))
        for site, program in np.ndindex(FRAME_SHAPE[:2]):
            packets = acquisition[site][program]
            same = np.array([packets[j] is packets[j+1] for j in range(2)])
            ix = (e,site,program)
            public["response_valid"][ix] = physical_response(public["echo"][ix], public["valid"][ix],
                                                               CONTACT_PRESSURE[program], same)


def cue_audit(public, grade):
    complete = public["cue_valid"]
    clicked = np.flatnonzero(complete)
    slot = public["cue_address"][clicked, 3]
    if not np.all(public["cue_address"][clicked,:3] == 0):
        raise AssertionError("One cue must point into the first frame")
    if not np.array_equal(public["anchor"][clicked], public["echo"][clicked,0,0,0,slot,:3]):
        raise AssertionError("Cue position differs from the visible original row")
    if not np.all(grade["target_mask"][clicked,0,0,0,slot] & (grade["error_mm"][clicked,0,0,0,slot] < 6.)):
        raise AssertionError("Cue is not a clean observed target")
    if not np.all(public["cue_role"][~complete] == -1):
        raise AssertionError("Unseen identities must never be handed off")
    visibility = grade["target_mask"] & (grade["error_mm"] < 6.)
    old = visibility[:,:,0].any(axis=-1).sum(axis=-1) >= 2
    all_bursts = (visibility.any(axis=-1).sum(axis=-1) >= 2).any(axis=-1)
    cells = {}
    for corridor, name in enumerate(CORRIDOR_NAMES):
        table = {}
        for role, vessel in enumerate(VASCULAR_ROLES):
            mask = (public["corridor_id"] == corridor) & (grade["target_role"] == role)
            found = mask & complete
            table[vessel] = {
                "assigned_before_prescan": int(mask.sum()), "started_with_actual_clean_clicked_return": int(found.sum()),
                "failed_to_start": int((mask & ~complete).sum()),
                "prescan_seconds_mean": float(public["prescan_seconds"][mask].mean()) if mask.any() else None,
                "prescan_distance_mm_mean": float(public["prescan_distance_mm"][mask].mean()) if mask.any() else None,
                "all_nominal_sites_initial_two_clean_frames": int((found & old.all(axis=1)).sum()),
                "all_nominal_sites_any_burst_two_clean_frames": int((found & all_bursts.all(axis=1)).sum()),
            }
        cells[name] = table
    return {
        "cases": len(complete), "started": int(complete.sum()), "failed_to_start": int((~complete).sum()),
        "failure_rate": float((~complete).mean()), "by_corridor_and_assigned_target": cells,
        "public_marker_station_gap_mm": np.quantile(np.diff(public["station_arc_mm"],axis=1),[0.,.5,1.]).tolist(),
        "structural_context_branch_deleted_fraction": float(grade["anatomical_branch_deleted"].mean()),
        "continuous_acoustic_shadow_fraction": float(grade["structural_dropout"].mean()),
        "is_region_task": True,
    }


def capture(split, parents, geometry, kin, count, block_offset, variant_offset, out):
    started = time.monotonic()
    n = len(parents) * count
    a, b = output_arrays(PUBLIC_V4,n), output_arrays(PRIVATE_V4,n)
    cursor = 0
    for j, parent in enumerate(parents):
        access = geometry[parent]
        cache = {}
        paired = min(count//4, round(.15 * count))
        controls = [("occluded",) if (i+parent)%5 == 0 else ("intact",) for i in range(count - paired*4)]
        for local, modes in enumerate([MODES]*paired + controls):
            block = local + block_offset
            variant = variant_offset + (local//6)%2
            corridor = (block+parent)%3
            key = (variant,corridor)
            if key not in cache:
                if variant not in cache:
                    cache[variant] = kin.scene(access[variant%len(access)],variant)
                cache[key] = LocalTrajectory(cache[variant],corridor,variant)
            route = cache[key]
            capture_episode(route,block,variant,modes,a,b,cursor)
            cursor += len(modes)
        if (j+1)%5 == 0 or j+1 == len(parents):
            print(f"{split} {j+1}/{len(parents)} parents {cursor} episodes {time.monotonic()-started:.1f}s",flush=True)
    audit = cue_audit(a,b)
    signature = sha256(Path(__file__))
    a.update(public_physics_metadata())
    a.update(
        capture_schema=np.array("ct_active_local_cued_v4"),
        cue_schema=np.array("one human-confirmed observed vascular identity at [0,0,0,slot]"),
        corridor_names=np.asarray(CORRIDOR_NAMES),
        primary_role_names=np.asarray(VASCULAR_ROLES),
        clock_budget_scope=np.array("Post-click time begins at frame zero; physical acquisition/ECG only after t0. Prescan recorded independently."),
        physical_kernel_signature=np.array(physics_signature()),
        physics_signature=np.array(signature),
        program_descriptions=np.array((
            "initial contiguous transverse contact, 3 frames",
            "fixed original transverse repeat, 3 frames",
            "neighbor contact with 22 degree heel-toe and fixed axial lead, 3 frames",
            "registered original-contact differential pressure, 3 frames",
            "one adjacent 6.5 mm slice and two terminal pressure frames, 3 frames",
        )),
    )
    a.pop("site_nominal_y_mm",None)
    a.pop("query_names",None)
    ref = route.sweeper.geometry
    with np.load(JUNCTION_FILE,allow_pickle=False) as source:
        b.update(graph_edges=ref.edges,graph_edge_continuation=ref.continuation,
                 graph_edge_clinical_name=source["edge_mesh_name"],semantic_names=np.asarray(list(ref.names.values())))
    order = np.random.default_rng([820174,parents[0],block_offset]).permutation(n)
    for name in PUBLIC_V4:
        a[name] = a[name][order]
    for name in PRIVATE_V4:
        b[name] = b[name][order]
    p, q = out/f"ct_{split}.npz", out/f"ct_{split}_private.npz"
    if p.exists() or q.exists():
        raise FileExistsError(f"Existing v4 capture at {out}")
    atomic_npz(p,a)
    atomic_npz(q,b)
    audit.update(
        split=split, parents=len(parents), source_sha256=sha256(JUNCTION_FILE),
        capture_sha256=sha256(p),grade_sha256=sha256(q),physics_signature=signature,
        physical_kernel_signature=physics_signature(), elapsed_s=time.monotonic()-started,
        public_target_published_at_time_zero_once=True,
    )
    (out/f"ct_{split}_capture_diagnostics.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(f"{split}: started {audit['started']}/{n} local routes at {out}; signature {signature}",flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--splits",nargs="+",choices=DURATIONS,default=["train","tune"])
    cli.add_argument("--out-dir",type=Path,default=HERE)
    cli.add_argument("--episodes-per-parent",type=int)
    cli.add_argument("--parent-limit",type=int)
    cli.add_argument("--block-offset",type=int,default=0)
    cli.add_argument("--geometry-offset",type=int,default=0)
    opt = cli.parse_args()
    if opt.out_dir.resolve() in (BASE,BASE/"physical_v3"):
        cli.error("v4 capture must use a dedicated output directory")
    if opt.block_offset < 0 or opt.block_offset > 9900:
        cli.error("block offset must fit its parent namespace")
    parents = manifest_splits(BASE/"split_manifest.json")
    use = set(p for split in opt.splits for p in parents[split][:opt.parent_limit])
    geometry = {}
    for item in Geometry.load():
        if item.parent in use:
            geometry.setdefault(item.parent,[]).append(item)
    opt.out_dir.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        k = KinematicCapture()
        for split in opt.splits:
            n = opt.episodes_per_parent or DURATIONS[split]
            if n < 4 or n%4:
                cli.error("episode count per parent must be a positive multiple of four")
            capture(split,parents[split][:opt.parent_limit],geometry,k,n,opt.block_offset,opt.geometry_offset,opt.out_dir)


if __name__ == "__main__":
    main()

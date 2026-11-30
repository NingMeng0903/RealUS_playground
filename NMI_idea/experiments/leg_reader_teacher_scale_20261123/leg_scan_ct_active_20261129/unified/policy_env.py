"""Causal closed-loop acquisition on CT centerlines and posed SMPL-X skin."""
from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from physical_v3.capture_physical import (
    FIELDS, FRAME_SHAPE, GRADES, K, JUNCTION_FILE, Geometry, KinematicCapture,
    PhysicalGeometry, Tape, ROTATION_SPEED_DEG_S, TRANSLATION_SPEED_MM_S, annotate_junction,
    draw_patch, ecg_wait, manifest_splits, physical_response, physics_signature, tilt_contact,
)
from ct_capture import OTHER_QUERY, QUERY_SITE, SITE_AZIMUTH, SITE_Y
from physical_v4_cued.capture_local import PRESCAN_AZIMUTH, REFERENCE_Y, SIDE_QUERY, OTHER_QUERY as LOCAL_OTHER, STEP_MM

SITES, PACKETS, FRAMES = FRAME_SHAPE
MAX_STEPS = SITES * PACKETS
STANDARD_FORCE = (.24, .24, .90)
GRADED_FORCE = (.18, .56, .94)
FRAME_OFFSETS = (0., .25, .50)
PACKET_END = .60
TRUE_ROLE_COUNT = 5
PRIV_DIM = 36
ROLE_TARGET, ROLE_SIDE, ROLE_RIVAL, ROLE_DUSTBIN, ROLE_MERGE = range(TRUE_ROLE_COUNT)


@dataclass(frozen=True)
class Budget:
    seconds: float = 90.
    distance_mm: float = 3200.

    def __post_init__(self):
        if not np.isfinite([self.seconds, self.distance_mm]).all() or min(self.seconds, self.distance_mm) <= 0:
            raise ValueError("Acquisition caps must be finite and positive")


@dataclass(frozen=True)
class Action:
    name: str
    site_mode: str
    height_mm: float = 0.
    azimuth_deg: float = 0.
    tilt_deg: float = 0.
    force: tuple[float, float, float] = STANDARD_FORCE

    @property
    def vector(self):
        site_mode = {"current": 0., "advance": 1., "previous": -1., "commit": 0.}
        return np.array([site_mode[self.site_mode], self.height_mm / 20., self.azimuth_deg / 40.,
                         self.tilt_deg / 30., *self.force], dtype=np.float32)


# Every material offset or force profile here is sent to the forward model. A
# current-site measurement is relative to that site's last executed contact.
# Window offsets are matched to the 5.0 cm linear transducer footprint.
ACTIONS = (
    Action("commit", "commit"),
    Action("advance", "advance"),
    Action("repeat", "current"),
    Action("compress", "current", force=GRADED_FORCE),
    Action("window_minus_14", "current", azimuth_deg=-9., tilt_deg=-6.),
    Action("window_plus_14", "current", azimuth_deg=9., tilt_deg=6.),
    Action("window_minus_30", "current", azimuth_deg=-18., tilt_deg=-12.),
    Action("window_plus_30", "current", azimuth_deg=18., tilt_deg=12.),
    Action("trace_proximal_5", "current", height_mm=6.),
    Action("trace_distal_5", "current", height_mm=-6.),
    Action("trace_proximal_12", "current", height_mm=18.),
    Action("trace_distal_12", "current", height_mm=-18.),
    Action("tilt_minus", "current", tilt_deg=-8.),
    Action("tilt_plus", "current", tilt_deg=8.),
    Action("revisit", "previous"),
    Action("revisit_minus", "previous", azimuth_deg=-9., tilt_deg=-6.),
    Action("revisit_plus", "previous", azimuth_deg=9., tilt_deg=6.),
)
STOP, ADVANCE, REPEAT, COMPRESS = range(4)
PRESCAN_OFFSETS = (
    (5, 16., 8.),    # window_plus_14
    (4, -16., -8.),  # window_minus_14
    (7, 34., 14.),   # window_plus_30
    (6, -34., -14.), # window_minus_30
)
ACTION_VECTORS = np.stack([command.vector for command in ACTIONS])


@dataclass(frozen=True)
class Case:
    parent: int
    specimen: int
    shape: int
    tape: int
    task: str
    mode: str
    corridor: int
    request: int
    severe: bool = False

    @property
    def uid(self):
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).digest()
        return int.from_bytes(digest[:8], "little") & (2**63 - 1)


class SurfaceSource:
    """Generate independent acquisition tapes and cache only deterministic geometry."""

    def __init__(self, manifest: Path = BASE / "split_manifest.json", scene_cache=4):
        self.manifest_path = Path(manifest)
        self.groups = manifest_splits(self.manifest_path)
        self.group_of = {parent: name for name in ("train", "tune", "calibration", "validate", "stress_test")
                         for parent in self.groups[name]}
        self.by_parent = {}
        self._kinematics = None
        self._scene_cache = max(1, scene_cache)
        self._scenes = OrderedDict()

    def cases(self, split, task, seed, *, per_parent=1, parent_limit=None, severe=None, parents=None):
        if task not in ("full", "cued") or seed < 0 or per_parent < 1 or (parent_limit is not None and parent_limit < 1):
            raise ValueError("Use a supported task, a nonnegative seed and a positive case count")
        if severe is None:
            severe = split == "stress_test"
        split_parents = self.groups[split]
        if parents is not None and not set(parents).issubset(split_parents):
            raise ValueError("A scan parent belongs to a different source split")
        allowed = set(split_parents if parents is None else parents)
        parents = [parent for parent in split_parents if parent in allowed][:parent_limit]
        cases = []
        for parent in parents:
            rng = np.random.default_rng([seed, parent, 17889])
            specimens = len(self.groups["case_seeds_by_parent"][str(parent)])
            for index in range(per_parent):
                tape = int(rng.integers(0, 2**32, dtype=np.uint64))
                cases.append(Case(parent, index % specimens, int(rng.integers(100, 400)), tape,
                                  task, ("intact", "occluded", "target_absent", "other_absent")[(index + parent) % 4],
                                  (index + parent) % 3, (parent // 3 + index) % (3 if task == "full" else 2), severe))
        if not cases:
            raise ValueError(f"No anatomy parents for {split}")
        return list(np.random.default_rng([seed, 33119]).permutation(cases))

    def scene(self, case):
        key = case.parent, case.specimen, case.shape, case.severe
        if key not in self._scenes:
            if self._kinematics is None:
                self._kinematics = KinematicCapture()
            if case.parent not in self.by_parent:
                self.by_parent[case.parent] = Geometry.load(parents={case.parent})
            geometry = self.by_parent[case.parent][case.specimen]
            split = self.group_of[case.parent]
            self._scenes[key] = self._kinematics.scene(
                geometry, case.shape, severe=case.severe, development_split=None if split == "stress_test" else split)
        self._scenes.move_to_end(key)
        if len(self._scenes) > self._scene_cache:
            self._scenes.popitem(last=False)
        return self._scenes[key]

    def start(self, case, reader, budget, *, cue):
        from .capture import structural_ct_engine

        sweeper = self.scene(case)
        return SurfaceEpisode(case, sweeper, reader, budget, offer_cue=cue, engine=structural_ct_engine(case, sweeper))


@dataclass(frozen=True)
class Plan:
    site: int
    material: tuple[float, float, float]
    contact: object
    elapsed: float
    distance: float
    gate: float
    force: tuple[float, float, float]
    path: tuple


@dataclass(frozen=True)
class PublicState:
    common: np.ndarray
    hypotheses: np.ndarray
    represented: np.ndarray
    legal: np.ndarray
    action_cost: np.ndarray
    site: int
    entropy: float
    vacancy: float
    accepted: int
    has_cue: bool
    expected_information: np.ndarray


@dataclass(frozen=True)
class Reward:
    base: float
    shaping: float
    discount: float
    seconds: float
    distance_mm: float

    @property
    def total(self):
        return self.base + self.shaping


def blank(fields):
    return {name: np.zeros(shape, dtype) for name, (shape, dtype) in fields.items()}


def angle_between(a, b):
    cosine = (np.sum(a * b) - 1.) / 2.
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def information_proxy(world, addresses, weights, plans, current):
    """Binary visibility disagreement across observed target hypotheses."""
    candidates = addresses[:, 0]
    known = (candidates >= 0) & (candidates < len(world)) & (weights > 0.)
    proxy = np.zeros((len(ACTIONS), 2), np.float32)
    if known.sum() < 2:
        return proxy
    distribution = weights[known] / weights[known].sum()
    positions = world[candidates[known]]

    def entropy(p):
        p = np.clip(p, 1.e-6, 1. - 1.e-6)
        return -p * np.log(p) - (1. - p) * np.log1p(-p)

    for action, plan in enumerate(plans):
        if plan is None or plan.site != current:
            continue
        local = (positions - plan.contact.aperture) @ plan.contact.axes
        lateral, axial, depth = local.T
        width = 25.
        aperture = np.clip((width - abs(lateral)) / 10., -8., 8.)
        probability = np.exp(-.5 * (axial / 12.) ** 2) / (1. + np.exp(-aperture))
        probability *= (depth >= 3.) & (depth <= 75.)
        proxy[action, 0] = max(0., entropy(distribution @ probability) - distribution @ entropy(probability))
        proxy[action, 1] = np.ptp(probability)
    return proxy


def semi_markov_potential(rho, seconds, before, after, *, terminal, weight=.35):
    discount = float(np.exp(-rho * seconds))
    return discount, weight * (discount * (0. if terminal else after) - before)


def side_parameters(case, geometry):
    if case.task == "full":
        return (int(case.request), int(QUERY_SITE[case.request]), 0,
                int(geometry.query_labels[case.request]), int(geometry.query_labels[OTHER_QUERY[case.request]]))
    return (SIDE_QUERY[case.corridor], 0, int(case.request), int(geometry.query_labels[SIDE_QUERY[case.corridor]]),
            int(geometry.query_labels[LOCAL_OTHER[case.corridor]]))


def action_contract(budget):
    return dict(renderer=physics_signature(), surface_schema="material_surface_v1",
                actions=[json.loads(json.dumps(asdict(action))) for action in ACTIONS],
                budget=asdict(budget), frame_offsets=list(FRAME_OFFSETS), packet_end=PACKET_END)


class SurfaceEpisode:
    """The renderer and grade are private. A policy receives only PublicState."""

    def __init__(self, case, sweeper, reader, budget, *, offer_cue, engine=None, side_enabled=True):
        self.case = case
        self.sweeper = sweeper
        self.engine = PhysicalGeometry(sweeper) if engine is None else engine
        self.reader = reader
        self.budget = budget
        self.offer_cue = bool(offer_cue)
        rng = np.random.default_rng([case.parent, case.specimen, case.tape, 663107])
        make_tape = getattr(self.engine, "make_tape", None)
        self.tape = Tape(rng, sweeper.geometry) if make_tape is None else make_tape(rng)
        self.side_enabled = side_enabled
        if side_enabled:
            query, self.query_site, self.target, self.side, other = side_parameters(case, sweeper.geometry)
        else:
            query, self.query_site, self.target, self.side, other = 0, 0, case.request, -100, -101
        self.side_present = side_enabled and case.mode != "target_absent"
        self.removed = self.side if not self.side_present else other if case.mode == "other_absent" else -99
        self.junction = sweeper.query_junction(query) if self.side_present else np.full(3, np.nan)
        if case.task == "full":
            self.heights = SITE_Y + rng.uniform(-1.6, 1.6, SITES)
            self.azimuths = SITE_AZIMUTH + rng.normal(0., 3., SITES)
        else:
            self.heights = REFERENCE_Y[case.corridor] + rng.uniform(-8., 8.) - np.arange(SITES) * STEP_MM
            self.azimuths = np.full(SITES, PRESCAN_AZIMUTH[case.corridor, 0] + rng.normal(0., 3.))
        patch_site = self.query_site if rng.random() < .65 else int(rng.integers(0, SITES))
        patch_contact = self.engine.contact(self.heights[patch_site], self.azimuths[patch_site])
        self.patch = draw_patch(rng, patch_contact) if case.mode == "occluded" and not patch_contact.missing else None
        self.public, self.private = blank(FIELDS), blank(GRADES)
        self.public.update(cue_address=np.full(4, -1, dtype=np.int8), cue_valid=np.array(False),
                           cue_offered=np.array(self.offer_cue),
                           cue_role=np.array(-1, dtype=np.int8), corridor_id=np.array(case.corridor, dtype=np.int8),
                           frame_material=np.zeros(FRAME_SHAPE + (4,), dtype=np.float32),
                           program_kind=np.zeros((SITES, PACKETS), dtype=np.int8),
                           station_nominal_y_mm=self.heights.astype(np.float32))
        # A fixed task query predates acquisition. The separate cue label identifies
        # an observed return once and is the only identity annotation at the handoff.
        self.public["requested_role"] = np.array(self.target, np.int8)
        for site, height in enumerate(self.heights):
            center, basis, neutral, rest_basis = sweeper.route_at(height)
            self.public["site_center"][site] = center + self.tape.pose_bias[site]
            self.public["site_axis"][site] = self.tape.rotation_bias[site] @ basis[:, 1]
            self.public["site_center_neutral"][site] = neutral
            self.public["neutral_rotation"][site] = rest_basis @ basis.T @ self.tape.rotation_bias[site].T
        self.public["station_arc_mm"] = np.r_[0., np.cumsum(np.linalg.norm(
            np.diff(self.public["site_center_neutral"], axis=0), axis=1))].astype(np.float32)
        self.public["query_id"][...] = query if case.task == "full" else 0
        self.public["query_site"][...] = self.query_site
        self.public["cardiac_period_s"][...] = self.tape.period
        self.public["ecg_gate_epoch_s"][...] = self.tape.epoch
        self.public["episode_id"][...] = case.uid
        self.private["truth"].fill(-9)
        self.private["edge_id"].fill(-1)
        for key in ("error_mm", "latent_xyz", "main_xyz", "main_tangent"):
            self.private[key].fill(np.nan)
        self.private.update(target_mask=np.zeros_like(self.public["valid"]), target_role=np.array(self.target, np.int8),
                            context_side_present=np.array(self.side_present),
                            context_side_query_id=np.array(query, np.int8), query_truth_label=np.array(self.side, np.int16))
        for key, value in dict(query_present=self.side_present, query_junction_xyz=self.junction, mode=case.mode,
                               parent_seed=case.parent, scene_seed=sweeper.geometry.scene, episode_id=case.uid,
                               pair_id=case.uid, variant=case.shape, patch_site=patch_site if self.patch else -1,
                               structural_dropout=self.patch is not None, anatomical_branch_deleted=self.removed != -99,
                               deleted_semantic_id=self.removed, shape_beta=sweeper.beta, pose_q_rad=sweeper.pose_q,
                               cardiac_period_s=self.tape.period,
                               patch_center_mm=self.patch.center if self.patch is not None else np.full(3, np.nan)).items():
            self.private[key][...] = value
        self.elapsed = 0.
        self.distance = 0.
        self.farthest = -1
        self.location = -1
        self.material = None
        self.contact = None
        self.latest = {}
        self.history = []
        self.actions = []
        self.physical_log = []
        self.order = np.zeros((SITES, PACKETS), dtype=np.int16)
        self._contacts = {}
        self._plan_cache = None
        self._prediction = None
        self._state = None
        self.done = False
        self._execute(ADVANCE, initial=True)
        if self.offer_cue and not self.public["cue_valid"] and not self.done:
            # Bounded public circumferential prescan at station 0 for one-click
            # clinical handoff: every sweep step pays real travel, rotation,
            # and ECG budget, stopping on the first acquired frame where the
            # handoff click lands. Blind-start episodes never run this sweep.
            h0, az0 = float(self.heights[0]), float(self.azimuths[0])
            for action_idx, daz, dtilt in PRESCAN_OFFSETS:
                if self.public["cue_valid"] or self.done:
                    break
                if np.count_nonzero(self.order[0]) >= PACKETS:
                    break
                self._execute(action_idx, initial=True, target_material=(h0, az0 + daz, dtilt))
        if self.offer_cue and not self.public["cue_valid"]:
            self.done = True

    def _contact(self, material):
        if material not in self._contacts:
            height, theta, tilt = material
            contact = self.engine.contact(height, theta)
            self._contacts[material] = tilt_contact(contact, tilt) if tilt else contact
        return self._contacts[material]

    def _plan(self, action, *, target_material=None):
        command = ACTIONS[action]
        if action == STOP:
            return None
        if command.site_mode == "advance":
            site = self.farthest + 1
            if site >= SITES:
                return None
            origin = (float(self.heights[site]), float(self.azimuths[site]), 0.)
        else:
            site = self.location if command.site_mode == "current" else self.location - 1
            if site not in self.latest or np.count_nonzero(self.order[site]) == PACKETS:
                return None
            origin = self.latest[site]
        h, theta, tilt = origin
        if target_material is not None:
            destination = tuple(float(v) for v in target_material)
        else:
            destination = (h + command.height_mm, theta + command.azimuth_deg, tilt + command.tilt_deg)
        if (abs(destination[0] - self.heights[site]) > 40.
                or abs(destination[1] - self.azimuths[site]) > 66. or abs(destination[2]) > 32.):
            return None
        stop = self._contact(destination)
        if stop.missing:
            return None
        path = [stop]
        if self.contact is not None and self.material != destination:
            start = np.array(self.material)
            delta = np.asarray(destination) - start
            delta[1] = (delta[1] + 180.) % 360. - 180.
            n = max(1, int(np.ceil(max(abs(delta[0]) / 8., abs(delta[1]) / 12., abs(delta[2]) / 10.))))
            path = [self._contact(tuple(start + t * delta / n)) for t in range(1, n)] + [stop]
            if any(pose.missing for pose in path):
                return None
        chain = [self.contact] + path if self.contact is not None else path
        distance = sum(float(np.linalg.norm(second.touch - first.touch)) for first, second in zip(chain, chain[1:]))
        rotate = sum(angle_between(first.axes, second.axes) for first, second in zip(chain, chain[1:]))
        placed = self.elapsed + distance / TRANSLATION_SPEED_MM_S + rotate / ROTATION_SPEED_DEG_S
        gate = placed + ecg_wait(placed, self.tape.period, self.tape.epoch)
        end = gate + PACKET_END
        if end > self.budget.seconds + 1.e-6 or self.distance + distance > self.budget.distance_mm + 1.e-6:
            return None
        return Plan(site, destination, stop, end, distance, gate, command.force, tuple(path))

    def plans(self):
        if self.done:
            return (None,) * len(ACTIONS)
        if self._plan_cache is None:
            distinct = set()
            plans = [None]
            for action in range(1, len(ACTIONS)):
                plan = self._plan(action)
                if plan is not None:
                    signature = (plan.site, plan.material, plan.force)
                    if signature in distinct:
                        plan = None
                    else:
                        distinct.add(signature)
                plans.append(plan)
            self._plan_cache = tuple(plans)
        return self._plan_cache

    def _execute(self, action, *, initial=False, synchronized_gate=None, target_material=None):
        plan = self._plan(action, target_material=target_material) if target_material is not None else self.plans()[action]
        if plan is None:
            if initial:
                if target_material is None:
                    self.done = True
                return
            raise ValueError("Action was not legal in the public motion plan")
        if synchronized_gate is not None:
            elapsed = synchronized_gate + PACKET_END
            if synchronized_gate + 1.e-7 < plan.gate or elapsed > self.budget.seconds + 1.e-6:
                raise ValueError("A synchronized read must start after placement and within budget")
            plan = replace(plan, gate=synchronized_gate, elapsed=elapsed)
        site = plan.site
        slot = int(np.count_nonzero(self.order[site]))
        raw = self.engine.frame(plan.contact)
        for tick, offset in enumerate(FRAME_OFFSETS):
            key = site, slot, tick
            force = plan.force[tick]
            (echo, neutral, label, edge, xyz, error), pose, axes, tau = self.tape.capture(
                raw, site, plan.gate + offset, force, self.patch, self.removed)
            self.public["echo"][key], self.public["neutral_xyz"][key] = echo, neutral
            self.public["pose"][key], self.public["axes"][key] = pose, axes
            self.public["valid"][key] = label != -9
            self.public["frame_material"][key] = (*plan.material, force)
            self.private["truth"][key], self.private["edge_id"][key] = label, edge
            self.private["target_mask"][key] = label == self.target
            self.private["latent_xyz"][key], self.private["error_mm"][key] = xyz, error
            self.private["side_target"][key] = (label == self.side) & self.side_present
            self.private["near_query_junction"][key] = annotate_junction(
                xyz, label, self.private["side_target"][key], self.junction) if self.side_present else False
            self.private["main_xyz"][key], self.private["main_tangent"][key] = raw.main, raw.tangent
            self.private["main_valid"][key] = np.isfinite(raw.main).all()
            self.private["main_in_sector"][key] = (raw.label == self.target).any()
            self.private["main_bone_shadow"][key] = ((raw.label == self.target) & raw.shadow).any()
            self.private["bone_shadow"][key] = raw.shadow.sum()
            self.private["has_skin_contact"][key] = not raw.fallback
            self.private["shadow_optical_depth_main"][key] = tau
        index = site, slot
        self.public["response_valid"][index] = physical_response(
            self.public["echo"][index], self.public["valid"][index], np.asarray(plan.force, np.float32),
            np.ones(FRAMES - 1, dtype=np.bool_))
        self.order[index] = len(self.history) + 1
        intent = ACTIONS[action].name
        if action == ADVANCE:
            kind = 0
        elif action == COMPRESS:
            kind = 3
        elif intent.startswith("trace"):
            kind = 4
        elif ACTIONS[action].azimuth_deg or ACTIONS[action].tilt_deg:
            kind = 2
        else:
            kind = 1
        self.public["program_kind"][index] = kind
        self.history.append(index)
        self.actions.append(action)
        self.physical_log.append(dict(action=ACTIONS[action].name, station=site, packet=slot,
                                      material=list(plan.material), pressure=list(plan.force), seconds=plan.elapsed,
                                      distance_mm=plan.distance, material_path=[item.touch.tolist() for item in plan.path],
                                      bone_shadow=bool(((raw.label == self.target) & raw.shadow).any()),
                                      target_in_sector=bool((raw.label == self.target).any()),
                                      has_contact=not raw.fallback))
        self.elapsed = plan.elapsed
        self.distance += plan.distance
        self.farthest = max(site, self.farthest)
        self.location, self.contact, self.material = site, plan.contact, plan.material
        self.latest[site] = plan.material
        self.public["motion_mm"][index] = plan.distance
        self._prediction = self._state = self._plan_cache = None
        if initial and self.offer_cue and not self.public["cue_valid"]:
            key = site, slot, 0
            found = np.flatnonzero(self.private["target_mask"][key] & (self.private["error_mm"][key] < 6.))
            if len(found):
                pick = int(found[np.argmin(self.private["error_mm"][key][found])])
                self.public["cue_valid"][...] = self.public["anchor_valid"][...] = True
                self.public["cue_address"][:] = (*key, pick)
                self.public["cue_role"][...] = self.target
                self.public["anchor"][:] = self.public["echo"][(*key, pick)][:3]
                self.public["anchor_neutral"][:] = self.public["neutral_xyz"][(*key, pick)]

    def prediction(self):
        if self._prediction is None:
            self._prediction = self.reader.predict(self.public, self.history, task=self.case.task)
        return self._prediction

    def clear_read(self):
        self._prediction = self._state = None

    def observe(self):
        if self.done:
            return self._state
        if self._state is not None:
            return self._state
        out = self.prediction()
        at = self.location
        joint = as_numpy(out.joint_probability)[0, at]
        addresses = as_numpy(out.joint_address)[0, at]
        node = as_numpy(out.embedding)[0, at]
        role = as_numpy(out.probabilities)[0, at]
        vacancy = as_numpy(out.vacancy)[0, at]
        alpha = as_numpy(out.presence_alpha)[0]
        existence = alpha[..., 0] / np.maximum(alpha.sum(-1), 1.e-6)
        omitted = max(0., float(1. - joint.sum()))
        entropy = float(-(joint * np.log(np.maximum(joint, 1.e-8))).sum() - omitted * np.log(max(1.e-8, omitted)))
        valid_address = (addresses >= 0) & (addresses < len(node))
        safe_idx = addresses.clip(0, len(node) - 1)
        embedded = node[safe_idx] * valid_address[..., None]
        probability = role[safe_idx] * valid_address[..., None]
        # Retain separate hypotheses and their candidate-relative material
        # locations. No grade, hidden scene key, or unacquired frame is encoded.
        coords = self.public["neutral_xyz"][at].reshape(-1, 3)
        center = self.public["site_center_neutral"][at]
        relative = ((coords[safe_idx] - center) / 60.) * valid_address[..., None]
        tokens = np.concatenate((joint[:, None], valid_address, embedded.reshape(len(joint), -1),
                                 probability.reshape(len(joint), -1), relative.reshape(len(joint), -1)), axis=-1)
        plans = self.plans()
        observation_world = self.public["echo"][at].reshape(-1, 8)[:, :3]
        expected_information = information_proxy(observation_world, addresses, joint, plans, at)
        eligible = np.asarray([True] + [plan is not None for plan in plans[1:]], dtype=bool)
        cost = np.array([(0., 0.) if plan is None else (plan.elapsed - self.elapsed, plan.distance)
                         for plan in plans], dtype=np.float32)
        remaining = np.array([1. - self.elapsed / self.budget.seconds, 1. - self.distance / self.budget.distance_mm])
        margin = np.sort(joint)[-2:]
        top_margin = margin[-1] - margin[0] if len(margin) > 1 else margin[-1]
        h, theta, tilt = self.material
        past = np.eye(len(ACTIONS), dtype=np.float32)[self.actions[-1]]
        cues = float(self.public["cue_valid"])
        role_request = float(self.case.request)
        decision = self.reader.decision(out)
        accepted = int(as_numpy(decision["accepted"])[0, :, 0].sum())
        common = np.concatenate((
            np.eye(SITES)[at], np.eye(SITES)[self.farthest], (self.order > 0).sum(-1) / PACKETS,
            existence.ravel(), as_numpy(out.vacancy)[0].ravel(), past, remaining,
            cost.ravel() / np.tile([self.budget.seconds, self.budget.distance_mm], len(ACTIONS)),
            eligible.astype(float),
            [entropy, top_margin, *vacancy, cues, role_request / 2., float(self.case.task == "cued"),
             h / 1250., np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta)), tilt / 32.,
             self.tape.period, self.tape.epoch, accepted / SITES],
            expected_information.ravel(), [omitted],
        ))
        self._state = PublicState(common.astype(np.float32), tokens.astype(np.float32), joint > 0.,
                                  eligible, cost, at, entropy, float(vacancy[0]), accepted, bool(cues),
                                  expected_information)
        return self._state

    def privilege(self):
        if not self.history:
            return np.zeros(PRIV_DIM, dtype=np.float32)
        acquired = self.order > 0
        target = self.private["target_mask"] & (self.private["error_mm"] < 6.)
        captures = (target.any(axis=-1).sum(axis=-1) >= 2) & acquired
        shadow = np.any(self.private["main_bone_shadow"] & acquired[..., None], axis=(1, 2))
        at = self.location
        center = self.public["site_center"][at]
        axis = self.public["site_axis"][at]
        direction = np.nan_to_num((self.junction - center) / 100.)
        label_error = np.zeros(SITES, np.float32)
        decoded = self.reader.decision(self.prediction())
        selected = as_numpy(decoded["address"])[0, :, 0, 0]
        for site in range(SITES):
            item = int(selected[site])
            if 0 <= item < PACKETS * FRAMES * K:
                index = site, *np.unravel_index(item, (PACKETS, FRAMES, K))
                label_error[site] = float(self.private["truth"][index] != self.target)
        # Training-only station-local geometric direction from current probe to
        # the target vessel and side junction (never exposed to public Actor).
        h_cur, az_cur, _ = self.material
        main_dh, main_sin, main_cos = 0., 0., 1.
        vessel_edges = self.sweeper.geometry.edges[self.sweeper.geometry.continuation == self.target]
        if len(vessel_edges):
            pts = self.sweeper.vessel[np.unique(vessel_edges)]
            nearest = pts[np.argmin(np.abs(pts[:, 1] - h_cur))]
            route_c, basis, _, _ = self.sweeper.route_at(h_cur)
            rel = nearest - route_c
            x_r = float(np.dot(rel, basis[:, 0]))
            z_r = float(np.dot(rel, basis[:, 2]))
            target_az = float(np.rad2deg(np.arctan2(z_r, x_r)))
            daz = np.deg2rad((target_az - az_cur + 180.) % 360. - 180.)
            main_dh = float(np.clip((nearest[1] - h_cur) / 40., -1., 1.))
            main_sin, main_cos = float(np.sin(daz)), float(np.cos(daz))
        junc_dh, junc_sin, junc_cos = 0., 0., 1.
        if self.side_present and np.isfinite(self.junction).all():
            j_rel = self.junction - center
            junc_dh = float(np.clip(np.dot(j_rel, axis) / 40., -1., 1.))
            route_c, basis, _, _ = self.sweeper.route_at(h_cur)
            jr = self.junction - route_c
            j_az = float(np.rad2deg(np.arctan2(float(np.dot(jr, basis[:, 2])), float(np.dot(jr, basis[:, 0])))))
            jdaz = np.deg2rad((j_az - az_cur + 180.) % 360. - 180.)
            junc_sin, junc_cos = float(np.sin(jdaz)), float(np.cos(jdaz))
        has_clean_main_here = float(captures[at].any())
        has_clean_side_here = 0.
        if self.case.task == "full" and self.side_present:
            qs = self.query_site
            scand = (self.private["side_target"][qs] & self.private["near_query_junction"][qs]
                     & (self.private["error_mm"][qs] < 6.) & self.public["valid"][qs])
            has_clean_side_here = float(((scand.any(-1).sum(-1) >= 2) & acquired[qs]).any())
        vector = np.r_[captures.any(-1), shadow, label_error, direction, self.side_present,
                       self.removed != -99, self.patch is not None, self.sweeper.beta[:3], self.offer_cue,
                       main_dh, main_sin, main_cos, has_clean_main_here, has_clean_side_here,
                       junc_dh, junc_sin, junc_cos]
        return vector.astype(np.float32)

    def potential(self):
        """Belief in the fixed task targets, using training-only echo grades."""
        if self.done:
            return 0.
        output = self.prediction()
        marginals = as_numpy(output.hypothesis_probability)[0, :, :, :-1]
        clean = (self.public["valid"].reshape(SITES, -1) & as_numpy(output.visible)[0]
                 & (self.private["error_mm"].reshape(SITES, -1) < 6.))
        main = clean & self.private["target_mask"].reshape(SITES, -1)
        total = np.where(main, marginals[:, ROLE_TARGET], 0.).sum()
        terms = SITES
        if self.case.task == "full" and self.side_enabled:
            terms += 1
            query = self.query_site
            if self.side_present:
                side = (clean[query] & self.private["side_target"][query].reshape(-1)
                        & self.private["near_query_junction"][query].reshape(-1))
                total += np.where(side, marginals[query, ROLE_SIDE], 0.).sum()
            elif as_numpy(output.observed)[0, query]:
                evidence = as_numpy(output.presence_alpha)[0, query, ROLE_SIDE]
                # The uninformative Dirichlet prior contributes zero reward.
                total += max(0., 2. * evidence[1] / evidence.sum() - 1.)
        return float(np.clip(total / terms, 0., 1.))

    def deliveries(self):
        prediction = self.prediction()
        output = self.reader.decision(prediction)
        addresses = as_numpy(output["address"])[0, :, 0]
        accepted = as_numpy(output["accepted"])[0, :, 0].astype(bool)
        restricted = as_numpy(prediction.visible)[0]
        strict = np.zeros(SITES, bool)
        attempted = np.zeros(SITES, bool)
        wrong_named = np.zeros(SITES, bool)
        merged = np.zeros(SITES, bool)
        position = np.full(SITES, np.nan, dtype=float)
        witness = np.full((SITES, 2), -1, dtype=np.int16)
        packet_shape = (PACKETS, FRAMES, K)
        for site in np.flatnonzero(accepted):
            best, sibling = (int(i) for i in addresses[site])
            if not 0 <= best < PACKETS * FRAMES * K:
                continue
            packet, frame, slot = np.unravel_index(best, packet_shape)
            key = site, packet, frame, slot
            if not self.order[key[:2]] or not self.public["valid"][key] or not restricted[site, best]:
                continue
            attempted[site] = True
            witness[site, 0] = best
            first = self.private["truth"][key]
            wrong_named[site], merged[site] = first >= 0 and first != self.target, first == -2
            if not 0 <= sibling < PACKETS * FRAMES * K or not restricted[site, sibling]:
                continue
            sibling_packet, sibling_frame, sibling_slot = np.unravel_index(sibling, packet_shape)
            if sibling_packet != packet or sibling_frame == frame:
                continue
            companion = site, sibling_packet, sibling_frame, sibling_slot
            if not self.public["valid"][companion]:
                continue
            witness[site, 1] = sibling
            pair = np.asarray([self.private["truth"][key], self.private["truth"][companion]])
            errors = np.asarray([self.private["error_mm"][key], self.private["error_mm"][companion]])
            strict[site] = bool((pair == self.target).all() and (errors < 6.).all())
            wrong_named[site] = bool(((pair >= 0) & (pair != self.target)).any())
            merged[site] = bool((pair == -2).any())
            position[site] = self.public["neutral_xyz"][key][1]
        conditional_start = bool(self.public["cue_valid"])
        requested = np.ones(SITES, bool)
        if self.case.task == "cued" and conditional_start:
            key = tuple(self.public["cue_address"])
            strict[0] = True
            attempted[0] = wrong_named[0] = merged[0] = requested[0] = False
            position[0] = self.public["neutral_xyz"][key][1]
        verified = strict[:-1] & strict[1:]
        prefix_mm = later_mm = 0.
        if self.case.task == "cued":
            y = self.public["site_center_neutral"][:, 1]
            nominal = np.diff(y)
            gap = np.diff(position) * np.sign(nominal)
            verified &= np.isfinite(gap) & (gap > 0.) & (gap <= 12.)
            length = np.where(verified, np.minimum(np.abs(nominal), gap), 0.)
            contiguous = np.logical_and.accumulate(verified)
            prefix_mm, later_mm = float(length[contiguous].sum()), float(length[~contiguous].sum())
        contiguous_sites = int(np.logical_and.accumulate(strict).sum())
        right_side, wrong_side, side_decision = self.side_delivery(output)
        wrong = attempted & ~strict
        return dict(attempted=attempted, strict=strict, wrong=wrong, wrong_named=wrong_named, merged=merged,
                    requested=requested, prefix_mm=prefix_mm, later_mm=later_mm, contiguous_sites=contiguous_sites,
                    side_correct=right_side, side_wrong=wrong_side, side_decision=side_decision, witness=witness,
                    available=np.any((self.private["target_mask"] & (self.private["error_mm"] < 6.)).any(-1).sum(-1) >= 2, axis=-1))

    def side_delivery(self, output):
        """A separately calibrated side decision never substitutes for a target echo."""
        if self.case.task == "cued" or not self.side_enabled:
            return False, False, "abstain"
        absent = output.get("absent_accepted")
        if absent is not None and as_numpy(absent)[0, self.query_site, 1]:
            return not self.side_present, self.side_present, "absent"
        if not bool(as_numpy(output["accepted"])[0, self.query_site, 1]):
            return False, False, "abstain"
        addresses = as_numpy(output["address"])[0, self.query_site, 1].astype(int)
        if not ((addresses >= 0) & (addresses < PACKETS * FRAMES * K)).all():
            return False, True, "delivery"
        packets, frames, slots = np.unravel_index(addresses, (PACKETS, FRAMES, K))
        key = self.query_site, packets, frames, slots
        delivered = bool(packets[0] == packets[1] and frames[0] != frames[1]
                         and self.order[self.query_site, packets[0]] > 0 and self.public["valid"][key].all()
                         and self.private["side_target"][key].all() and (self.private["error_mm"][key] < 6.).all()
                         and self.private["near_query_junction"][key].all())
        return delivered, not delivered, "delivery"

    def step(self, action, *, rho=.025, potential_weight=.55, synchronized_gate=None):
        state = self.observe()
        if self.done or not isinstance(action, (int, np.integer)) or not 0 <= action < len(ACTIONS) or not state.legal[action]:
            raise ValueError("An active episode requires an authorized surface action")
        previous_time, previous_distance = self.elapsed, self.distance
        previous_site = self.location
        previous_material = self.material
        previous_actions_here = sum(
            1 for entry in self.physical_log
            if entry["station"] == previous_site and entry["action"] == ACTIONS[action].name
            and tuple(entry["material"]) == tuple(previous_material)
        ) if previous_material is not None else 0
        same_action_here = sum(
            1 for entry in self.physical_log
            if entry["station"] == previous_site and entry["action"] == ACTIONS[action].name
        )
        previous = self.deliveries()
        prev_side_phys = 0.
        if self.case.task == "full" and self.side_enabled and self.side_present:
            qs = self.query_site
            sc0 = (self.private["side_target"][qs] & self.private["near_query_junction"][qs]
                   & (self.private["error_mm"][qs] < 6.) & self.public["valid"][qs])
            prev_side_phys = float(((sc0.any(-1).sum(-1) >= 2) & (self.order[qs] > 0)).any())
        phi0 = self.potential()
        if action == STOP:
            self.done = True
        else:
            self._execute(action, synchronized_gate=synchronized_gate)
            if not any(plan is not None for plan in self.plans()[1:]):
                self.done = True
        seconds, distance = self.elapsed - previous_time, self.distance - previous_distance
        current = self.deliveries()
        curr_side_phys = 0.
        if self.case.task == "full" and self.side_enabled and self.side_present:
            qs = self.query_site
            sc1 = (self.private["side_target"][qs] & self.private["near_query_junction"][qs]
                   & (self.private["error_mm"][qs] < 6.) & self.public["valid"][qs])
            curr_side_phys = float(((sc1.any(-1).sum(-1) >= 2) & (self.order[qs] > 0)).any())
        quality = "prefix_mm" if self.case.task == "cued" else "contiguous_sites"
        progress = (current[quality] - previous[quality]) / (STEP_MM if self.case.task == "cued" else 1.)
        later_progress = ((current["later_mm"] - previous["later_mm"]) / STEP_MM) if self.case.task == "cued" else 0.
        site_progress = float(current["strict"].sum() - previous["strict"].sum())
        side_progress = float(current["side_correct"]) - float(previous["side_correct"])
        phys_main_progress = float(current["available"].sum() - previous["available"].sum())
        phys_side_progress = curr_side_phys - prev_side_phys
        if self.case.task == "cued":
            redundant_spam = .25 if (ACTIONS[action].site_mode == "current" and same_action_here >= 1) else 0.
            # On 6.5 mm cued corridors, ±12° tilts (window_±30) and ±18 mm traces
            # shift the beam intersection >6.5 mm axially and break contiguous prefix.
            if action in (6, 7, 10, 11):
                redundant_spam += .22
        else:
            redundant_spam = (.10 if (action in (REPEAT, COMPRESS) and previous_actions_here >= 1)
                              else (.10 if (ACTIONS[action].site_mode == "current" and same_action_here >= 2) else 0.))
        # Focus primarily on task success: ordered contiguous prefix on cued
        # corridors (so large tilts never break 0 < gap <= 12 mm ordering) and
        # 6-station main + side delivery on full-leg scans.
        if self.case.task == "cued":
            raw = (.90 * progress + .25 * later_progress + .20 * site_progress
                   + .12 * phys_main_progress - .002 * seconds - .00005 * distance - redundant_spam)
        else:
            raw = (.35 * progress + .45 * site_progress + .75 * side_progress
                   + .18 * phys_main_progress + .40 * phys_side_progress
                   - .002 * seconds - .00005 * distance - redundant_spam)
        if self.done:
            if self.case.task == "cued":
                raw += .30 * current["strict"].sum() + 1.80 * (current["prefix_mm"] / 32.5)
            else:
                raw += .50 * current["strict"].sum()
            raw += 1.20 * current["side_correct"] - .70 * current["side_wrong"]
            raw -= .60 * current["wrong"].sum() + .35 * current["wrong_named"].sum()
            if self.case.task == "full" and self.side_enabled:
                raw += 1.50 * bool(current["strict"].all() and current["side_correct"])
        gamma, shaping = semi_markov_potential(rho, seconds, phi0, self.potential(),
                                                terminal=self.done, weight=potential_weight)
        return Reward(float(raw), float(shaping), gamma, seconds, distance)

    def state_record(self):
        if not self.history:
            return dict(case_key=self.case.uid, case=asdict(self.case), parent=self.case.parent, task=self.case.task, mode=self.case.mode,
                        corridor=self.case.corridor, request=self.case.request,
                        arm="with_cue" if self.offer_cue else "without_cue", started=False, has_cue=False,
                        prefix_mm=0., later_mm=0., contiguous_sites=0, correct_sites=0, all_stations=False,
                        strict_joint=False if self.side_enabled and self.case.task == "full" else None,
                        requested=SITES, accepted=0, wrong=0, wrong_named=0, merged=0,
                        physically_observed=0, elapsed_s=0., distance_mm=0., side_correct=False,
                        side_wrong=False, side_adjudicable=self.side_enabled and self.case.task == "full",
                        side_decision="abstain", side_visible_correct=False, side_present=self.side_present,
                        physical_actions=[], actions=[])
        d = self.deliveries()
        offered_no_cue = self.offer_cue and not bool(self.public["cue_valid"])
        adjudicable = self.side_enabled and self.case.task == "full"
        # Keep offered-click failures in the denominator and do not credit a
        # fallback blind scan to the conditional handoff arm.
        return dict(case_key=self.case.uid, case=asdict(self.case), parent=self.case.parent, task=self.case.task, mode=self.case.mode,
                    corridor=self.case.corridor, request=self.case.request, arm="with_cue" if self.offer_cue else "without_cue",
                    started=not offered_no_cue, has_cue=bool(self.public["cue_valid"]),
                    prefix_mm=0. if offered_no_cue else d["prefix_mm"],
                    later_mm=0. if offered_no_cue else d["later_mm"],
                    contiguous_sites=0 if offered_no_cue else d["contiguous_sites"],
                    correct_sites=0 if offered_no_cue else int(d["strict"].sum()),
                    all_stations=bool(not offered_no_cue and d["strict"].all()),
                    strict_joint=bool(not offered_no_cue and d["strict"].all() and d["side_correct"]) if adjudicable else None,
                    requested=int(d["requested"].sum()), accepted=0 if offered_no_cue else int(d["attempted"].sum()),
                    wrong=0 if offered_no_cue else int(d["wrong"].sum()),
                    wrong_named=0 if offered_no_cue else int(d["wrong_named"].sum()),
                    merged=0 if offered_no_cue else int(d["merged"].sum()),
                    physically_observed=int(d["available"].sum()), elapsed_s=self.elapsed, distance_mm=self.distance,
                    side_correct=bool(not offered_no_cue and d["side_correct"]), side_wrong=bool(not offered_no_cue and d["side_wrong"]),
                    side_adjudicable=adjudicable,
                    side_decision=d["side_decision"] if not offered_no_cue else "abstain", side_present=self.side_present,
                    side_visible_correct=bool(not offered_no_cue and d["side_correct"] and d["side_decision"] == "delivery"),
                    physical_actions=self.physical_log, actions=[ACTIONS[i].name for i in self.actions])

    def fork(self):
        """Branch an executed prefix on the identical geometry and sensor field."""
        branch = copy(self)
        branch.public = {key: value.copy() for key, value in self.public.items()}
        branch.private = {key: value.copy() for key, value in self.private.items()}
        branch.history = self.history.copy()
        branch.actions = self.actions.copy()
        branch.physical_log = self.physical_log.copy()
        branch.latest = self.latest.copy()
        branch.order = self.order.copy()
        return branch

    def export(self):
        public = {**self.public, "order": self.order}
        living = np.ones(len(self.sweeper.geometry.edges), dtype=bool)
        if hasattr(self.engine, "live_edges"):
            living[:] = False
            living[self.engine.live_edges] = True
        private = {**self.private, "stress": np.asarray(self.case.severe),
                   "graph_xyz_mm": np.asarray(self.sweeper.vessel, dtype=np.float32),
                   "graph_edge_active": living}
        return public, private

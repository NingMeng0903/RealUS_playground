"""Generate causal CT development archives with paired, executed review packets."""

from __future__ import annotations

import argparse
from copy import copy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from . import policy_env as env
from ct_capture import MODES, Geometry, KinematicCapture, atomic_npz, manifest_splits, sha256

BASE = Path(__file__).resolve().parents[1]
TASKS = ("full", "cued")
ARM_NAMES = ("blind", "cue_offered")
DEVELOPMENT_SPLITS = ("fit", "tune", "calibration", "calibration_stage3", "reader_gate", "stress_dev")
DEFAULT_SEEDS = dict(zip(DEVELOPMENT_SPLITS, range(826401, 826407), strict=True))
DEFAULT_SEVERE_FRACTION = {
    "fit": .30,
    "tune": .20,
    "calibration": 0.,
    "calibration_stage3": 0.,
    "reader_gate": 0.,
    "stress_dev": 1.,
}
ACTIONS_BY_NAME = {action.name: index for index, action in enumerate(env.ACTIONS)}
REVIEW_NAMES = (
    "window_minus_14", "window_plus_14", "window_minus_30", "window_plus_30",
    "trace_proximal_5", "trace_distal_5", "trace_proximal_12", "trace_distal_12",
    "compress", "tilt_minus", "tilt_plus",
)


class StructuralCTGeometry(env.PhysicalGeometry):
    """Remove the entire selected subtree before acoustic sectioning.

    Rendered edge addresses are restored to the original CT indices so each
    retained vessel continues to sample precisely the same exogenous tape.
    """

    def __init__(self, sweeper, removed):
        geometry = sweeper.geometry
        self.live_edges = np.flatnonzero(geometry.continuation != removed)
        if len(self.live_edges) == len(geometry.edges):
            raise ValueError("Selected CT deletion label has no edges")
        world = copy(sweeper)
        world.geometry = replace(
            geometry, edges=geometry.edges[self.live_edges],
            edge_kind=geometry.edge_kind[self.live_edges],
            continuation=geometry.continuation[self.live_edges],
        )
        for name in ("start", "end", "radius_start", "radius_end"):
            setattr(world, name, getattr(sweeper, name)[self.live_edges])
        super().__init__(world)

    def frame(self, contact):
        observed = super().frame(contact)
        return replace(observed, edge=self.live_edges[observed.edge].astype(observed.edge.dtype))


def structural_ct_engine(case, sweeper):
    """Build the common renderer for an intact, shadowed, or cut CT case."""
    if case.mode not in ("target_absent", "other_absent"):
        return env.PhysicalGeometry(sweeper)
    _, _, _, side, neighbor = env.side_parameters(case, sweeper.geometry)
    removed = side if case.mode == "target_absent" else neighbor
    return StructuralCTGeometry(sweeper, removed)


def development_partitions(manifest):
    """Partition complete training families prospectively for stress development."""
    path = Path(manifest)
    original = BASE / "split_manifest.json"
    if sha256(path) != sha256(original):
        raise ValueError("Development requires the original prospective CT split manifest")
    groups = manifest_splits(path)
    training = np.asarray(sorted(groups["train"]))
    stress_count = max(1, len(training) // 5)
    held = set(np.random.default_rng(742771).permutation(training)[:stress_count].tolist())
    calibration = sorted(groups["calibration"])
    split = len(calibration) // 2
    parts = {
        "fit": [int(parent) for parent in training if parent not in held],
        "stress_dev": sorted(held),
        "tune": sorted(groups["tune"]),
        "reader_gate": sorted(held),
        "calibration": calibration[:split],
        "calibration_stage3": calibration[split:],
    }
    if not all(parts.values()):
        raise ValueError("Every development partition must contain at least one parent")
    return parts


def capture_cases(geometries, parents, blocks, seed, *, task, severe_fraction=None, severe=None):
    """Cross quiet/shadowed and both structural interventions on each tape."""
    if severe_fraction is None:
        if severe is None:
            raise ValueError("Provide severe_fraction or the legacy severe flag")
        severe_fraction = float(bool(severe))
    elif severe is not None:
        raise ValueError("Provide only severe_fraction, not both severe and severe_fraction")
    if not 0. <= severe_fraction <= 1.:
        raise ValueError("severe_fraction must be in [0, 1]")
    # Assign severity across whole physical blocks before drawing tapes.
    # The requested mix is exact up to the nearest indivisible block.
    block_count = len(parents) * blocks
    severe_mask = np.zeros(block_count, dtype=bool)
    severity_rng = np.random.default_rng([seed, 90237])
    severe_mask[severity_rng.choice(block_count, size=round(block_count * severe_fraction), replace=False)] = True
    for index, parent in enumerate(parents):
        rng = np.random.default_rng([seed, parent, 74183])
        for block in range(blocks):
            specimen = block % len(geometries[parent])
            shape = int(rng.integers(100, 400))
            tape = int(rng.integers(0, 2**32, dtype=np.uint64))
            severe = bool(severe_mask[index * blocks + block])
            corridor = (block + parent) % 3
            request = (block + parent // 3) % (3 if task == "full" else 2)
            yield [
                env.Case(parent, specimen, shape, tape, task, mode, corridor, request, severe)
                for mode in MODES
            ]


def ambiguous_view(episode):
    """Measure overlap among anonymous echoes from the last acquired burst."""
    site, packet = episode.history[-1]
    valid = episode.public["valid"][site, packet, 0]
    points = episode.public["echo"][site, packet, 0, valid, 3:5]
    if len(points) < 2:
        return True
    first, second = np.triu_indices(len(points), 1)
    return bool(np.any(np.linalg.norm(points[first] - points[second], axis=-1) < 8.))


def advance_common(episode, rng, *, diversify):
    """Stop for review by a public site schedule and observed echo overlap."""
    if episode.done:
        return
    scheduled = int(rng.integers(env.SITES))
    if episode.case.task == "full" and rng.random() < .40:
        scheduled = episode.query_site
    for _ in range(env.SITES):
        if episode.location < 0:
            return
        can_review = np.count_nonzero(episode.order[episode.location]) <= env.PACKETS - 2
        eligible_site = episode.location >= scheduled - 1 and ambiguous_view(episode)
        if can_review and (eligible_site or episode.location == scheduled):
            return
        # This choice can use the motion menu and a seeded schedule only.
        if diversify and episode.location < env.SITES - 1:
            is_query = (episode.case.task == "full" and episode.location == episode.query_site)
            sparse_view = ambiguous_view(episode)
            # Perform public exploratory sweeps at the queried bifurcation site
            # and ambiguous/sparse stations so Stage 1 training observes rich
            # multi-window and ±18 mm trace evidence (including clean side pairs
            # and multi-view absence proof), using zero private truth.
            n_extra = 2 if is_query else (1 if (sparse_view or rng.random() < .45) else 0)
            pool = (
                ("trace_proximal_12", "trace_distal_12", "window_plus_14", "window_minus_14",
                 "window_plus_30", "window_minus_30")
                if is_query else REVIEW_NAMES
            )
            for _ in range(n_extra):
                if np.count_nonzero(episode.order[episode.location]) >= env.PACKETS - 1:
                    break
                for name in rng.permutation(pool):
                    action = ACTIONS_BY_NAME[str(name)]
                    if episode.plans()[action] is not None:
                        episode._execute(action)
                        break
        if episode.plans()[env.ADVANCE] is None:
            break
        episode._execute(env.ADVANCE)


def review_forks(episode, rng):
    """Capture one new view and one gated repeat from a shared prefix."""
    if (episode.done or episode.location < 0
            or np.count_nonzero(episode.order[episode.location]) > env.PACKETS - 2):
        return None
    plans = episode.plans()
    repeat = plans[env.REPEAT]
    if repeat is None:
        return None
    window, other = REVIEW_NAMES[:4], REVIEW_NAMES[4:]
    group, fallback = (window, other) if ambiguous_view(episode) else (other, window)
    eligible = [
        ACTIONS_BY_NAME[str(name)]
        for name in (*rng.permutation(group), *rng.permutation(fallback))
        if plans[ACTIONS_BY_NAME[str(name)]] is not None
    ]
    if not eligible:
        return None
    action = eligible[0]
    active = plans[action]
    gate = max(repeat.gate, active.gate)
    left, right = episode.fork(), episode.fork()
    left._execute(env.REPEAT, synchronized_gate=gate)
    right._execute(action, synchronized_gate=gate)
    return left, right


def finish_route(episode):
    while episode.plans()[env.ADVANCE] is not None:
        episode._execute(env.ADVANCE)


def row_id(case, cue):
    encoded = json.dumps([case.uid, bool(cue)], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little") & (2**63 - 1)


def copy_packet(destination, source, old, new):
    for key, values in source.items():
        if values.ndim >= 2 and values.shape[:2] == (env.SITES, env.PACKETS):
            destination[key][new] = values[old]


def paired_row(episode, *, diversify):
    rng = np.random.default_rng([episode.case.tape, 245201])
    advance_common(episode, rng, diversify=diversify)
    common = episode.order.copy()
    history_length = len(episode.history)
    branches = review_forks(episode, rng)
    public, private = episode.public, episode.private
    before = common.copy()
    repeat, active = common.copy(), common.copy()
    repeat_review, active_review = common.copy(), common.copy()
    filled = common > 0
    elapsed, costs = np.zeros(2, np.float32), np.zeros(2, np.float32)
    stages = np.repeat(np.array([[episode.elapsed, episode.distance]], np.float32), 3, axis=0)
    review_actions = np.full(2, -1, np.int16)
    if branches is not None:
        for index, (branch, order, review_order) in enumerate(
            zip(branches, (repeat, active), (repeat_review, active_review))
        ):
            elapsed[index] = branch.elapsed - episode.elapsed
            costs[index] = branch.distance - episode.distance
            review_actions[index] = branch.actions[-1]
            finish_route(branch)
            for step, (site, packet) in enumerate(branch.history[history_length:]):
                archived = (site, int(np.flatnonzero(~filled[site])[0]))
                filled[archived] = True
                copy_packet(public, branch.public, (site, packet), archived)
                copy_packet(private, branch.private, (site, packet), archived)
                order[archived] = branch.order[site, packet]
                if step == 0:
                    review_order[archived] = order[archived]
            stages[index + 1] = (branch.elapsed, branch.distance)
    elif episode.history:
        finish_route(episode)
        repeat = active = episode.order.copy()
        stages[1:] = (episode.elapsed, episode.distance)
    # Both forks are stored for matched comparisons. Every consumer must use
    # the order for the selected prefix, including when building chart features.
    uid = np.asarray(row_id(episode.case, episode.offer_cue), np.int64)
    public.update(episode_id=uid, cue_offered=np.asarray(episode.offer_cue),
                  order=active, before_order=before, repeat_order=repeat, active_order=active,
                  review_order_repeat=repeat_review, review_order_active=active_review,
                  review_seconds=elapsed, review_eligible=np.asarray(branches is not None))
    scene = episode.sweeper
    live = np.ones(len(scene.geometry.edges), bool)
    if isinstance(episode.engine, StructuralCTGeometry):
        live.fill(False)
        live[episode.engine.live_edges] = True
    private.update(
        episode_id=uid.copy(), stress=np.asarray(episode.case.severe),
        review_distance_mm=costs, review_action=review_actions, stage_costs=stages,
        graph_xyz_mm=np.asarray(scene.vessel, np.float32), graph_edge_active=live,
        tape_seed=np.asarray(episode.case.tape, np.uint64),
        case_specimen=np.asarray(episode.case.specimen, np.int16),
        case_corridor=np.asarray(episode.case.corridor, np.int8),
        case_request=np.asarray(episode.case.request, np.int8),
    )
    private["matched_prefix"][...] = branches is not None
    return public, private


def archive_task(geometries, rig, parents, args, task):
    private, public, diagnostics = [], [], []
    reference = geometries[parents[0]][0].edges
    severe_fraction = args.severe_fraction
    for modes in capture_cases(
            geometries, parents, args.blocks, args.seed, task=task,
            severe_fraction=severe_fraction):
        case = modes[0]
        source = geometries[case.parent][case.specimen]
        if not np.array_equal(source.edges, reference):
            raise ValueError("CT capture requires consistent original edge addresses")
        severe = case.severe
        development_split = "tune" if args.split == "tune" else "train"
        scene = rig.scene(source, case.shape, severe=severe,
                          development_split=development_split if severe else None)
        if severe:
            diagnostics.append(scene.stress_info)
        for case in modes:
            engine = structural_ct_engine(case, scene)
            for offer in (False, True):
                episode = env.SurfaceEpisode(case, scene, None, args.budget, offer_cue=offer, engine=engine)
                observed, grade = paired_row(episode, diversify=args.split == "fit")
                public.append(observed)
                private.append(grade)
    observed = {key: np.stack([row[key] for row in public]) for key in public[0]}
    grade = {key: np.stack([row[key] for row in private]) for key in private[0]}
    grade["graph_edges"] = reference
    grade["source_geometry_sha256"] = np.asarray(args.geometry_sha256)
    grade["capture_split"] = np.asarray(args.split)
    if len(np.unique(observed["episode_id"])) != len(public):
        raise ValueError("Capture episode IDs collided")
    name = args.out_dir / f"capture_{task}.npz"
    result = args.out_dir / f"capture_{task}_private.npz"
    atomic_npz(name, observed)
    atomic_npz(result, grade)
    return dict(rows=len(public), public_file=name.name, private_file=result.name,
                public_sha256=sha256(name), private_sha256=sha256(result),
                nonempty_paired_review=int(observed["review_eligible"].sum()),
                cue_handoff_count=int(observed["cue_valid"].sum()),
                severe_fraction=float(severe_fraction),
                severe_cases=int(np.asarray([row["stress"] for row in private]).sum()),
                warp_diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=DEVELOPMENT_SPLITS)
    parser.add_argument("--manifest", type=Path, default=BASE / "split_manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Default is fixed per split. Use fresh seeds for Stage 3 reader gates.")
    parser.add_argument("--blocks", type=int, help="Blocks per parent, default 6 for fit and 4 for other splits.")
    parser.add_argument(
        "--severe-fraction", type=float,
        help="Fraction of blocks with held smooth deformation. Defaults are .30 fit, .20 tune, "
             "0 for calibration/gates, and 1 for stress_dev.",
    )
    parser.add_argument("--seconds", type=float, default=env.Budget.seconds)
    parser.add_argument("--distance-mm", type=float, default=env.Budget.distance_mm)
    args = parser.parse_args()
    args.seed = DEFAULT_SEEDS[args.split] if args.seed is None else args.seed
    if args.blocks is None:
        args.blocks = 6 if args.split == "fit" else 4
    if args.severe_fraction is None:
        args.severe_fraction = DEFAULT_SEVERE_FRACTION[args.split]
    if args.blocks < 1 or args.seed < 0 or not 0. <= args.severe_fraction <= 1.:
        parser.error("Use positive blocks, a nonnegative seed, and severe_fraction in [0, 1]")
    if args.split not in ("fit", "tune") and args.severe_fraction != DEFAULT_SEVERE_FRACTION[args.split]:
        parser.error("Calibration and gate splits use the predefined deformation fractions")
    parts = development_partitions(args.manifest)
    parents = parts[args.split]
    args.budget = env.Budget(args.seconds, args.distance_mm)
    args.geometry_sha256 = sha256(env.JUNCTION_FILE)
    if manifest_splits(args.manifest).get("geometry_sha256") != args.geometry_sha256:
        parser.error("The CT geometry archive must match the split manifest")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    geometries = {parent: [] for parent in parents}
    for geometry in Geometry.load(parents=parents):
        geometries[geometry.parent].append(geometry)
    rig = KinematicCapture()
    results = {task: archive_task(geometries, rig, parents, args, task) for task in TASKS}
    manifest = {
        "format": "unified_paired_ct_capture_v1",
        "partition": args.split,
        "partition_parents": parts,
        "parents": parents,
        "split_manifest_sha256": sha256(args.manifest),
        "ct_archive_sha256": args.geometry_sha256,
        "blocks_per_parent": args.blocks,
        "severe_fraction": float(args.severe_fraction),
        "seed": args.seed,
        "budget": asdict(args.budget),
        "action_contract": env.action_contract(args.budget),
        "capture_modes": list(MODES),
        "cue_arms": list(ARM_NAMES),
        "archives": results,
    }
    (args.out_dir / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

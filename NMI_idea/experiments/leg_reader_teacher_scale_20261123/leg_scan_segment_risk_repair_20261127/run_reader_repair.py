"""Fresh closed-loop v15 reader repair data, fit, and disjoint evaluation.

This runner is deliberately separate from historical v15 ``run/`` roots.  It
uses the frozen v15 Controller with the frozen v13 actor to collect public
snapshots and legal exploratory switches, then fits the opt-in revised reader
into a caller-owned output directory.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import hashlib
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
V15 = ROOT.parent / "leg_scan_shared_belief_20261126_v15"
sys.path.insert(0, str(V15))

import data_v15 as data
import identity_v15 as identity
import trajectory_v13 as tr
import run_v11
from control_v15 import Controller
from environment import Case
from reader_v13 import _adjust, deployment
from study_worlds import truth_at


ASSET_ARCHIVE_NAME = "leg_scan_cli_handoff"
FROZEN_READER = "leg_scan_shared_belief_20261126_v15"
LEGAL_SWITCHES = frozenset(("repeat", "trace_a", "trace_b", "window"))
DEFAULT_FIT = 64
DEFAULT_CAL = 24
DEFAULT_DEV = 24
SEEDS = {"fit": 8_618_270_100_000_000,
         "cal": 8_618_270_200_000_000,
         "dev": 8_618_270_300_000_000}

_CONTROLLER = None
_ACTOR = None


def _atlas(assets):
    return Path(assets) / "leg_scan_target_routes_20261123_v2" / "atlas_routes.npz"


def _initialize(assets):
    """Point sealed reads at the explicit archive, never at historical run/roots."""
    global _CONTROLLER, _ACTOR
    assets = Path(assets)
    data.OLD = assets / data.V13.name / "run"
    # trajectory_v13 imports the older v12/v11 modules with checkout-local
    # defaults.  Redirect only their sealed model/data reads to the explicit
    # archive, matching the established v16 locator convention.
    tr.RUN12 = assets / tr.V12.name / "run"
    run_v11.V10_RUN = assets / run_v11.V10.name / "run"
    legacy_reader = run_v11.V10_RUN / "adapted_reader" / "reader_bundle.json"
    tr.READER = tr.data_v12.READER = legacy_reader
    atlas = _atlas(assets)
    data.init_base(atlas=atlas)
    frozen = assets / FROZEN_READER / "run" / "models" / "reader.json"
    if not frozen.exists():
        raise FileNotFoundError(f"Frozen v15 reader is missing: {frozen}")
    _CONTROLLER = Controller(identity.load_reader(frozen), data.policy_v13.READER,
                             data.policy_v13.MODE)
    _ACTOR = data.old_actor()


def _cases(stage, count):
    root = SEEDS[stage]
    shapes = (0, 1, 2, 5)
    profiles = ("ordinary", "stress")
    for i in range(int(count)):
        seed = root + 83 * i
        yield Case(f"reader_repair_{stage}_{i:05d}", "v15_reader_fit", 2,
                   shapes[(i // 2) % len(shapes)], "groin_to_distal_calf",
                   profiles[i % len(profiles)], seed, seed + 1, seed + 2, 0, False)


def _snapshot_online(live, read):
    """Make the existing data_v15 public schema from the v15 online read."""
    p = read.public
    x = tr.observation(read)
    prior = _adjust(data.policy_v13.READER, x, tr.old_logits(read)) if len(x) else np.empty(0, np.float32)
    truth = truth_at(live.scan.node, p, live.scan.tape)
    # The shared v15 read is used for public x/roles/tracks, but the baseline
    # field is explicitly the frozen v13 deployment.  Keeping these separate
    # matters because the downstream evaluator treats ``baseline_ids`` as its
    # v13 reference when it constructs the same-trajectory comparison.
    raw = tr.ENGINE.read(live)
    base_v13 = deployment(raw, data.policy_v13.READER, data.policy_v13.MODE)
    selected = live.scan.grade(p, base_v13)[0]["selected_ids"]
    selected_v15 = live.scan.grade(p, read.decision)[0]["selected_ids"]
    result = {
        "x": x.astype(np.float16, copy=False), "prior": prior.astype(np.float32, copy=False),
        "roles": np.asarray(read.decision["role_posterior"], dtype=np.float32),
        "track": np.asarray(read.decision["track_id"], dtype=np.int32),
        "frame": np.asarray(p["frames"], dtype=np.int32),
        "slot": np.asarray(p["slots"], dtype=np.int8),
        "region": np.asarray(p["regions"], dtype=np.int8),
        "station": np.asarray(p["stations"], dtype=np.float32),
        "sector": np.asarray(p["sectors"], dtype=np.float32),
        "xy": np.asarray(p["points"], dtype=np.float32),
        "quality": np.asarray(p["quality"], dtype=np.float32),
        "label": truth["labels"].astype(np.int8),
        "instance": truth["instance"].astype(np.int32),
        "baseline_ids": np.asarray(selected, dtype=np.int8),
        "v15_baseline_ids": np.asarray(selected_v15, dtype=np.int8),
    }
    if result["x"].ndim != 2 or result["x"].shape[1] != 177 or len(result["x"]) != len(p["frames"]):
        raise RuntimeError("Incomplete public embedding in fresh v15 online snapshot")
    return result


def _pair_online(live, before, after, action, captured, detail):
    """Reuse data_v15._pair bookkeeping while replacing its post-read snapshot."""
    if captured is None:
        return None
    # _pair performs the frozen address/truth invariant and preserves keys,
    # program, and action clock fields.  Its own post snapshot uses the v13
    # deployment, so replace only that public record with the v15 read below.
    result = data._pair(live, before, after, action, captured, detail)
    if result is None:
        return None
    result["after"] = _snapshot_online(live, after)
    lookup = {(int(f), int(s)): int(y)
              for f, s, y in zip(result["after"]["frame"], result["after"]["slot"],
                                 result["after"]["label"], strict=True)}
    if any(lookup.get((int(f), int(s))) != int(y)
           for f, s, y in zip(captured["frame"], captured["slot"], captured["label"], strict=True)):
        raise RuntimeError("A fresh v15 online pair changed an old address or truth")
    return result


def _exploratory_chooser(case):
    """Use v13 actor choices, with deterministic legal switch exploration."""
    reference = _CONTROLLER.chooser(_ACTOR, data.OLD_RULE)
    ordinal = int(case.identifier.rsplit("_", 1)[-1])

    def choose(live, read, choices):
        selected = reference(live, read, choices)
        legal = [item for item in choices if item.name in LEGAL_SWITCHES]
        # Every fourth case explores a legal alternative if one exists; the
        # rule uses only public menu names and deterministic roster order.
        if ordinal % 4 == 0 and legal:
            if selected is None or selected not in legal:
                return legal[0]
            return legal[(legal.index(selected) + 1) % len(legal)]
        return selected

    return choose


def _collect(case):
    pairs = {}
    wanted = 3 + int(case.world_seed % 3)

    def before(live, read, action):
        if action.region in pairs or (pairs and action.region != wanted):
            return None
        return _snapshot_online(live, read)

    def after(live, previous, current, action, captured, detail):
        if captured is not None:
            pair = _pair_online(live, previous, current, action, captured, detail)
            if pair is not None:
                pairs[action.region] = pair

    start = data.tr.live_case(case)
    result = _CONTROLLER.roll(start, _exploratory_chooser(case), before_action=before,
                              after_action=after)
    terminal = _snapshot_online(result.live, result.read)
    chosen = [pairs[wanted]] if wanted in pairs else list(pairs.values())
    grade = _CONTROLLER.grade(result)
    if not grade["completed_legal"]:
        raise RuntimeError(f"Fresh v15 reference produced an illegal route for {case.identifier}")
    return {"case": asdict(case), "terminal": terminal, "pairs": chosen,
            "layout_id": result.live.scan.tape.layout.identifier,
            "relative": bool(result.live.scan.tape.layout.metadata.get("v13_relative", False)),
            "acoustic": result.live.scan.tape.window is not None,
            "collection": {"reference": "frozen_v15_controller_v13_actor",
                            "exploratory_switches": sorted(LEGAL_SWITCHES),
                            "case_ordinal": int(case.world_seed % 4)}}


def _collect_job(args):
    case, root = args
    return data.save_case(Path(root), _collect(case))


def _collect_stage(stage, count, root, assets, workers):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cases = list(_cases(stage, count))
    if not cases:
        raise ValueError(f"Empty fresh {stage} roster")
    jobs = [(case, root) for case in cases]
    if workers <= 1:
        _initialize(assets)
        rows = [_collect_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_initialize, initargs=(assets,)) as pool:
            rows = list(pool.map(_collect_job, jobs))
    return rows


def _load_stage(root):
    root = Path(root)
    markers = sorted(root.glob("*/commit.json"))
    return [data.load_case(root, marker) for marker in markers]


def _comparison(legacy, revised):
    paired_gains = paired_losses = 0
    for old_case, new_case in zip(legacy.get("cases", ()), revised.get("cases", ())):
        if new_case["v15"] != old_case["v15"]:
            old_ok = all(value == 0 for value in old_case["v15"])
            new_ok = all(value == 0 for value in new_case["v15"])
            paired_gains += int(new_ok and not old_ok)
            paired_losses += int(old_ok and not new_ok)
    return {
        "legacy_v15": legacy["v15"], "revised_v15": revised["v15"],
        "v13_baseline_on_same_trajectory": revised["v13"],
        "strict_gain": revised["v15"]["strict"] - legacy["v15"]["strict"],
        "wrong_change": revised["v15"]["wrong"] - legacy["v15"]["wrong"],
        "joint_strict_gain": revised["v15"]["strict"] - revised["v13"]["strict"],
        "same_trajectory_terminal_paired": {"gains": paired_gains, "losses": paired_losses},
        "paired": revised.get("paired", {}),
    }


_AUDIT_PUBLIC_KEYS = ("x", "prior", "roles", "track", "frame", "slot", "region",
                      "station", "sector", "xy", "quality")


def _public_digest(snapshot):
    """Hash only fields available to the reader, excluding truth/baselines."""
    digest = hashlib.sha256()
    for key in _AUDIT_PUBLIC_KEYS:
        value = np.ascontiguousarray(np.asarray(snapshot[key]))
        digest.update(key.encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _audit_public_case(old, replayed):
    if len(old.get("pairs", ())) != len(replayed.get("pairs", ())):
        raise RuntimeError(f"Pair count changed for {old['case']['identifier']}")
    stages = [{"name": "terminal", "old": old["terminal"], "new": replayed["terminal"]}]
    for i, (before, after) in enumerate(zip(old.get("pairs", ()), replayed.get("pairs", ()), strict=True)):
        stages.extend((
            {"name": f"pair_{i}_before", "old": before["before"], "new": after["before"]},
            {"name": f"pair_{i}_after", "old": before["after"], "new": after["after"]},
        ))
    rows = []
    for stage in stages:
        old_hash, new_hash = _public_digest(stage["old"]), _public_digest(stage["new"])
        rows.append({"stage": stage["name"], "old_public_sha256": old_hash,
                     "replayed_public_sha256": new_hash, "same_public": old_hash == new_hash,
                     "old_keys": int(len(stage["old"]["frame"])),
                     "replayed_keys": int(len(stage["new"]["frame"]))})
    old_baseline = np.asarray(old["terminal"]["baseline_ids"], dtype=int)
    v13_baseline = np.asarray(replayed["terminal"]["baseline_ids"], dtype=int)
    v15_baseline = np.asarray(replayed["terminal"].get("v15_baseline_ids", old_baseline), dtype=int)
    return {
        "case": old["case"]["identifier"],
        "layout_id": old.get("layout_id"),
        "same_layout_id": old.get("layout_id") == replayed.get("layout_id"),
        "public_stages": rows,
        "all_public_same": all(row["same_public"] for row in rows),
        "old_baseline_ids": old_baseline.tolist(),
        "replayed_v13_baseline_ids": v13_baseline.tolist(),
        "replayed_frozen_v15_baseline_ids": v15_baseline.tolist(),
        "old_baseline_matches_replayed_v15": bool(np.array_equal(old_baseline, v15_baseline)),
        "old_baseline_matches_replayed_v13": bool(np.array_equal(old_baseline, v13_baseline)),
        "late_baseline_diff_v15_vs_v13": int(np.sum(v15_baseline[3:] != v13_baseline[3:])),
    }


def _audit_replay_job(case):
    return _collect(case)


def _audit_v13(args):
    """Replay existing dev cases only; never fit or overwrite their records."""
    import reader_fit_v15 as fit

    out = Path(args.out)
    old_dev = _load_stage(out / "fresh_data" / "dev")
    if len(old_dev) != int(args.dev_count):
        raise RuntimeError(f"Expected {args.dev_count} existing dev layouts, found {len(old_dev)}")
    cases = [Case(**row["case"]) for row in old_dev]
    print(f"Auditing v13 deployment on {len(cases)} existing dev layouts", flush=True)
    if args.audit_workers <= 1:
        _initialize(args.assets)
        replayed = [_audit_replay_job(case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=args.audit_workers, mp_context=get_context("spawn"),
                                 initializer=_initialize, initargs=(args.assets,)) as pool:
            replayed = list(pool.map(_audit_replay_job, cases))
    per_case = [_audit_public_case(old, new) for old, new in zip(old_dev, replayed, strict=True)]

    # The generated evaluation used the historical baseline_ids field, which
    # was v15 on the late regions.  Re-evaluate old and replayed public data
    # with both frozen readers, without fitting or selecting any parameter.
    frozen_path = args.assets / FROZEN_READER / "run" / "models" / "reader.json"
    revised_path = out / "revised_model" / "reader.json"
    frozen = identity.load_reader(frozen_path)
    revised = identity.load_revised_reader(revised_path)
    old_legacy = fit.evaluate_reader(frozen, old_dev, include_pairs=False)
    old_revised = fit.evaluate_reader_revised(revised, old_dev, include_pairs=False)
    replay_legacy = fit.evaluate_reader(frozen, replayed, include_pairs=False)
    replay_revised = fit.evaluate_reader_revised(revised, replayed, include_pairs=False)
    historical = data.read_json(out / "evaluation.json") if (out / "evaluation.json").exists() else {}
    report = {
        "audit": "v13_deployment_same_public_replay",
        "fit_or_hyperparameter_selection": False,
        "source_result_untouched": True,
        "layouts": len(per_case),
        "public_same_cases": sum(row["all_public_same"] for row in per_case),
        "layout_id_same_cases": sum(row["same_layout_id"] for row in per_case),
        "old_baseline_matches_replayed_v15": sum(row["old_baseline_matches_replayed_v15"] for row in per_case),
        "old_baseline_matches_replayed_v13": sum(row["old_baseline_matches_replayed_v13"] for row in per_case),
        "late_baseline_diff_total": sum(row["late_baseline_diff_v15_vs_v13"] for row in per_case),
        "historical_evaluation_v15": {
            "legacy": historical.get("legacy_v15"), "revised": historical.get("revised_v15")},
        "same_trajectory_old_data": {
            "legacy_v15": old_legacy["v15"], "revised_v15": old_revised["v15"],
        },
        "same_trajectory_replayed_v13_baseline": {
            "legacy_v15": replay_legacy["v15"], "revised_v15": replay_revised["v15"],
            "v13_baseline": replay_revised["v13"],
        },
        "frozen_v15_vs_revised_unchanged": {
            "old_data_v15_equal_replay_v15": bool(old_legacy["v15"] == replay_legacy["v15"] and
                                                   old_revised["v15"] == replay_revised["v15"]),
            "legacy_vs_revised_strict_gain_old_data": old_revised["v15"]["strict"] - old_legacy["v15"]["strict"],
            "legacy_vs_revised_strict_gain_replayed": replay_revised["v15"]["strict"] - replay_legacy["v15"]["strict"],
        },
        "cases": per_case,
    }
    data.atomic_json(out / "v13_baseline_audit.json", report)
    print(f"Wrote {out / 'v13_baseline_audit.json'}", flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True,
                        help="Explicit archive root containing frozen v13/v15 assets")
    parser.add_argument("--out", type=Path, required=True,
                        help="New repair output root; must not be a historical run root")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit-count", type=int, default=DEFAULT_FIT)
    parser.add_argument("--cal-count", type=int, default=DEFAULT_CAL)
    parser.add_argument("--dev-count", type=int, default=DEFAULT_DEV)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=8_618_270_777)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--audit-v13", action="store_true",
                        help="Replay the existing dev cohort for v13 baseline audit only")
    parser.add_argument("--audit-workers", type=int, default=6)
    args = parser.parse_args(argv)
    if "AGPS_EVAL_HOLDOUT_ALLOWED" in os.environ:
        parser.error("unset AGPS_EVAL_HOLDOUT_ALLOWED for reader development")
    if args.audit_v13:
        if not args.out.exists():
            parser.error("--audit-v13 requires an existing --out result root")
        if args.audit_workers < 1:
            parser.error("--audit-workers must be positive")
        _audit_v13(args)
        return
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("repair output exists and is non-empty; choose a new root")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("fit", "cal", "dev"):
        if (args.out / "fresh_data" / name).exists():
            parser.error(f"fresh data root already exists: {name}")

    counts = {"fit": args.fit_count, "cal": args.cal_count, "dev": args.dev_count}
    data.atomic_json(args.out / "protocol.json", {
        "reader_mode": "revised", "historical_fit_excluded": True,
        "lineage": "frozen v15 Controller + v13 actor baseline; fresh legal exploration",
        "assets_root": str(args.assets), "frozen_reader": FROZEN_READER,
        "frozen_reader_sha256": data.digest(args.assets / FROZEN_READER / "run/models/reader.json"),
        "atlas_sha256": data.digest(_atlas(args.assets)), "counts": counts,
        "seeds": SEEDS, "runner_sha256": data.digest(Path(__file__)),
        "legal_exploratory_switches": sorted(LEGAL_SWITCHES),
        "old_roots_excluded": ["leg_scan_shared_belief_20261126_v15/run/reader_data",
                               "blind", "confirm", "held_open3d", "Blender", "PPO"],
        "evaluation": "same fresh trajectory: v13 baseline, frozen legacy-v15, revised-v15",
    })
    rows = {}
    for stage in ("fit", "cal", "dev"):
        target = args.out / "fresh_data" / stage
        print(f"Collecting fresh {stage}: {counts[stage]} layouts", flush=True)
        rows[stage] = _collect_stage(stage, counts[stage], target, args.assets, args.workers)
        print(f"Collected {len(rows[stage])}/{counts[stage]} {stage}", flush=True)
    if args.collect_only:
        data.atomic_json(args.out / "collection_summary.json",
                         {stage: len(value) for stage, value in rows.items()})
        return

    import reader_fit_v15 as fit
    splits = {stage: _load_stage(args.out / "fresh_data" / stage)
              for stage in ("fit", "cal", "dev")}
    model_root = args.out / "revised_model"
    report = fit.fit_reader_revised(splits, model_root, args.seed,
                                    epochs=args.epochs, batch_size=args.batch_size)
    revised = identity.load_revised_reader(model_root / "reader.json")
    legacy = identity.load_reader(args.assets / FROZEN_READER / "run/models/reader.json")
    legacy_eval = fit.evaluate_reader(legacy, splits["dev"])
    revised_eval = fit.evaluate_reader_revised(revised, splits["dev"])
    comparison = _comparison(legacy_eval, revised_eval)
    data.atomic_json(args.out / "evaluation.json", {
        "sample_sizes": {stage: len(value) for stage, value in splits.items()},
        "legacy_v15": legacy_eval, "revised_v15": revised_eval,
        "comparison": comparison, "reader_training": report,
    })
    print(f"Wrote {args.out / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    main()

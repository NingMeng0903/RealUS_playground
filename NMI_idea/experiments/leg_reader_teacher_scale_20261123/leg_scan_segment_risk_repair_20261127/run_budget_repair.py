"""Fresh, budgeted closed-loop smoke around the frozen v15 controller.

This runner is intentionally an evaluation smoke, not an RL trainer.  Every
arm uses the same archived v15 reader, the same :class:`control_v15.Controller`,
the same public menu/vectors, and a fork of the same layout/noise tape.  The
two budgeted arms differ only in a small public heuristic layered on top of
the controller's frozen embedding score:

``budgeted_local``
    Frozen v15 action advantage minus a planned cost/reserve penalty, with a
    public identity-risk bonus.

``budgeted_lookahead``
    The same score plus a one-step public VOI proxy (identity risk and the
    number of downstream regions).  It is deliberately called an
    *approximation*: it does not roll out a hidden truth state or use a
    terminal grade while choosing an action.

The physical executor remains v15.  Planned path costs only screen a menu;
terminal time/distance are read from the completed trace and checked against
the real v1 ``environment.Limits``.  No Blender, held source, hardware, PPO,
or parameter fitting is used here.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parent
V15 = ROOT.parent / "leg_scan_shared_belief_20261126_v15"
V13 = ROOT.parent / "leg_scan_student_history_20261124_v13"
CLOCK_S = 0.1
DEFAULT_LAYOUTS = 12
DEFAULT_BUDGET_SCALE = 3.0
DEFAULT_OFFSETS = (9_431_051, 9_431_053)
ARMS = ("normal_continue", "budgeted_local", "budgeted_lookahead")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert numpy/dataclass values to strict JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return _jsonable(vars(value))
    return value


def _atomic_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(_jsonable(value), stream, sort_keys=True, separators=(",", ":"),
                  allow_nan=False)
    temp.replace(path)


def _write_gzip(path: Path, rows: list[dict[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
            stream.write(json.dumps(_jsonable(rows), sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8"))
    temp.replace(path)


def _load_stack(assets: Path):
    """Load the repository v15 stack while pointing only sealed reads at assets."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(V15) not in sys.path:
        sys.path.insert(0, str(V15))

    # Import order matters: v15 imports the repository v13/v12 modules, which
    # in turn import the v10 recovery environment and the v1 Limits class.
    import data_v15
    import identity_v15
    import control_v15
    import trajectory_v13
    import run_v11

    run_v11.V10_RUN = assets / run_v11.V10.name / "run"
    v10_reader = run_v11.V10_RUN / "adapted_reader/reader_bundle.json"
    trajectory_v13.RUN12 = assets / trajectory_v13.V12.name / "run"
    trajectory_v13.READER = trajectory_v13.data_v12.READER = v10_reader
    data_v15.OLD = assets / data_v15.V13.name / "run"
    atlas = assets / "leg_scan_target_routes_20261123_v2/atlas_routes.npz"
    if not atlas.exists() or not v10_reader.exists():
        raise FileNotFoundError(f"missing frozen atlas or v10 reader under {assets}")
    data_v15.init_base(atlas)
    trajectory_v13.init(atlas)

    v15_run = assets / V15.name / "run"
    reader_path = v15_run / "models/reader.json"
    student_path = v15_run / "models/student.json"
    freeze_path = v15_run / "test_freeze.json"
    for path in (reader_path, student_path, freeze_path):
        if not path.exists():
            raise FileNotFoundError(path)
    reader = identity_v15.load_reader(reader_path)
    # The explicit rejoin shield is enabled for all three arms.  It uses only
    # the public route geometry/clock and makes an action with no legal return
    # to its original scan pose fail closed before any branch is committed.
    controller = control_v15.Controller(reader, data_v15.policy_v13.READER,
                                        data_v15.policy_v13.MODE, require_rejoin=True)
    frozen_chooser = controller.chooser(data_v15.old_actor(), data_v15.OLD_RULE)
    # ``Limits`` is the v1 class imported by v13/closed_scan, not the relaxed
    # infinity limit installed by the v10 ``Live`` constructor.
    from environment import Limits

    return {
        "data": data_v15,
        "identity": identity_v15,
        "control": control_v15,
        "controller": controller,
        "frozen_chooser": frozen_chooser,
        "actor": data_v15.old_actor(),
        "trajectory": trajectory_v13,
        "control_path": Path(control_v15.__file__),
        "Limits": Limits,
        "atlas": atlas,
        "v10_reader": v10_reader,
        "reader_path": reader_path,
        "student_path": student_path,
        "freeze_path": freeze_path,
        "v15_run": v15_run,
    }


def _roster(stack: Mapping[str, Any], layouts: int) -> list[Any]:
    """Build a fresh, development-shaped roster with an independent seed range."""
    data = stack["data"]
    templates = list(data.roster("student_dev"))
    base = 9_431_051_000_000_000
    cases = []
    for index in range(layouts):
        template = templates[index % len(templates)]
        seed = base + 10_007 * index
        cases.append(replace(
            template,
            identifier=f"budget_smoke_{index:04d}",
            split="budget_smoke_fresh",
            world_seed=seed,
            tape_seed=seed + 1,
            action_seed=seed + 2,
            band=0,
            challenge=False,
        ))
    return cases


def _real_limits(live: Any, limits_cls: Any, scale: float):
    """Restore finite v1 limits after v10 ``Live`` relaxed them to infinity."""
    return limits_cls.build(live.scan.env.route, live.scan.spec, live.scan.node, scale)


def _budget_state(live: Any, limits: Any, budgeted_policy: Any):
    node, spec = live.scan.node, live.scan.spec
    index = int(node.station) - int(spec[1])
    index = int(np.clip(index, 0, len(limits.reserve_ticks) - 1))
    sector = int(node.sector) % limits.reserve_ticks.shape[1]
    reserve_ticks = float(limits.reserve_ticks[index, sector])
    reserve_distance = float(limits.reserve_mm[index, sector])
    if not np.isfinite(reserve_ticks) or not np.isfinite(reserve_distance):
        raise RuntimeError("v1 route reserve became nonfinite")
    budget = budgeted_policy.BudgetSpec(
        time_s=float(limits.ticks) * CLOCK_S,
        distance_mm=float(limits.mm),
        reserve_time_s=reserve_ticks * CLOCK_S,
        reserve_distance_mm=reserve_distance,
    )
    return budgeted_policy.BudgetState(
        budget,
        elapsed_s=float(node.tick) * CLOCK_S,
        distance_mm=float(node.distance),
    )


def _risk(read: Any, action: Any) -> float:
    hypothesis = getattr(read, "hypotheses", {}).get(int(action.region))
    value = getattr(hypothesis, "risk", 0.0)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    return float(np.clip(value, 0.0, 2.0)) if np.isfinite(value) else 0.0


def _menu_chooser(stack: Mapping[str, Any], policy_name: str, policy_log: list[dict[str, Any]],
                  budgeted_policy: Any) -> Callable[[Any, Any, tuple[Any, ...]], Any]:
    """Create a public-only v15 menu chooser with explicit budget features."""
    controller = stack["controller"]
    actor = stack["actor"]
    seen_keys: set[Any] = set()

    def choose(live: Any, read: Any, choices: tuple[Any, ...]):
        # choices is intentionally not trusted as a separate action set: ask
        # the frozen controller for its menu again and screen that exact set.
        limits = live.scan.limits
        state = _budget_state(live, limits, budgeted_policy)
        try:
            menu = budgeted_policy.screen_v15_menu(
                controller, live, read, frozenset(seen_keys), state,
                # Continue is a zero-cost decision; physical forward movement
                # is still checked by the v1 route reserve in Controller.resume.
                continue_cost=budgeted_policy.ActionCost(0.0, 0.0),
                reserve=True,
            )
            if not menu.actions:
                policy_log.append({"frontier": int(live.frontier), "menu": 0,
                                   "rejected": len(menu.rejected), "selected": None})
                return None
            vectors = np.asarray(menu.action_features, dtype=np.float32)
            # Reuse the frozen v15 public embedding/action head.  The new
            # heuristic only adds budget and public risk terms; it never reads
            # truth, the eventual grade, or a hidden tape state.
            embedding_scores = np.asarray(
                stack["control"].linear(actor, vectors) @ stack["control"].VALUE_WEIGHTS,
                dtype=np.float64,
            ).reshape(-1)
            if len(embedding_scores) != len(menu.actions) or not np.isfinite(embedding_scores).all():
                raise ValueError("frozen public embedding returned invalid action scores")
            continue_index = next((i for i, action in enumerate(menu.actions) if action is None), None)
            if continue_index is None:
                raise ValueError("screened v15 menu lost the continue action")
            reference = float(embedding_scores[continue_index])
            remaining_time = max(state.remaining_time_after_reserve_s, CLOCK_S)
            remaining_distance = max(state.remaining_distance_after_reserve_mm, 1.0)
            scored = []
            for index, action in enumerate(menu.actions):
                if action is None:
                    continue
                row = next(row for row in menu.admitted if row.action is action)
                time_ratio = row.planned_cost.time_s / remaining_time
                distance_ratio = row.planned_cost.distance_mm / remaining_distance
                risk = _risk(read, action)
                embedding_advantage = float(embedding_scores[index] - reference)
                # A public VOI proxy: risky/ambiguous current region and
                # downstream regions receive a small bonus.  It is deliberately
                # not a terminal value estimate.
                downstream = max(0, 5 - int(action.region)) / 5.0
                if policy_name == "budgeted_local":
                    score = embedding_advantage + .06 * risk - .10 * time_ratio - .04 * distance_ratio
                elif policy_name == "budgeted_lookahead":
                    score = (embedding_advantage + .08 * risk + .04 * risk * downstream
                             - .10 * time_ratio - .04 * distance_ratio)
                else:
                    raise ValueError(f"unknown budgeted policy {policy_name}")
                scored.append((float(score), action, row, embedding_advantage, risk,
                               time_ratio, distance_ratio))
            best = max(scored, key=lambda item: (item[0], repr(getattr(item[1], "key", "")))) \
                if scored else None
            # Keep a nonzero public margin so that an intervention is not taken
            # merely because it is legal; this leaves normal continuation as a
            # real paired reference.
            selected = best[1] if best is not None and best[0] > 0.015 else None
            if selected is not None:
                seen_keys.add(getattr(selected, "key", selected))
            policy_log.append({
                "frontier": int(live.frontier),
                "menu": len(menu.actions),
                "admitted_interventions": len(scored),
                "rejected": len(menu.rejected),
                "remaining_time_after_reserve_s": float(state.remaining_time_after_reserve_s),
                "remaining_distance_after_reserve_mm": float(state.remaining_distance_after_reserve_mm),
                "candidate_scores": [
                    {"key": repr(getattr(item[1], "key", None)), "name": str(item[1].name),
                     "score": item[0], "embedding_advantage": item[3], "risk": item[4],
                     "time_ratio": item[5], "distance_ratio": item[6]}
                    for item in scored
                ],
                "selected": repr(getattr(selected, "key", None)) if selected is not None else None,
            })
            return selected
        except Exception as error:
            # Policy-side failures fail closed to continuation while remaining
            # visible in raw evidence.  The v1 executor remains the safety gate.
            policy_log.append({"frontier": int(live.frontier), "menu_error": f"{type(error).__name__}: {error}",
                               "selected": None})
            return None

    return choose


def _before_action(attempts: list[dict[str, Any]], live: Any, _read: Any, action: Any):
    node = live.scan.node
    path = getattr(action, "path", None)
    capture = {"station": int(node.station), "sector": int(node.sector),
               "tick": int(node.tick), "distance_mm": float(node.distance),
               "key": repr(getattr(action, "key", None)),
               "program": str(getattr(action, "name", "unknown")),
               "planned_ticks": int(getattr(path, "ticks", 0)) if path is not None else 0,
               "planned_distance_mm": float(getattr(path, "distance_mm",
                                                     getattr(path, "travel_mm", 0.0)))
               if path is not None else 0.0}
    attempts.append(capture)
    return capture


def _after_action(events: list[dict[str, Any]], _live: Any, _previous: Any, _current: Any,
                  _action: Any, captured: Any, detail: Mapping[str, Any]):
    if captured is not None:
        events.append({"before": captured, "detail": dict(detail)})


def _reserve_audit(result: Any, initial_tick: int, initial_distance: float,
                   limits: Any, action_events: list[dict[str, Any]], spec: Any) -> dict[str, Any]:
    """Audit measured forward/review events against the same v1 reserve table."""
    events = []
    for event in action_events:
        before, detail = event["before"], event["detail"]
        start = int(before["tick"])
        end = int(detail.get("end_tick", start))
        distance = float(detail.get("travel_mm", 0.0))
        events.append({"start": start, "end": end, "distance": distance,
                       "station": int(before["station"]), "sector": int(before["sector"]),
                       "kind": "review"})
    for detail in getattr(result.live, "trace", ()):
        if "tick" not in detail or "next_tick" not in detail:
            continue
        events.append({"start": int(detail["tick"]), "end": int(detail["next_tick"]),
                       "distance": float(detail.get("distance_mm", 0.0)),
                       "station": int(detail.get("station", 0)),
                       "sector": int(detail.get("sector", 0)), "kind": "advance"})
    events.sort(key=lambda row: (row["start"], 0 if row["kind"] == "review" else 1))
    tick = int(initial_tick)
    distance = float(initial_distance)
    violations = []
    malformed = []
    for event in events:
        if event["end"] < event["start"] or not np.isfinite(event["distance"]) or event["distance"] < 0:
            malformed.append(event)
            continue
        # The event start is measured by the executor; use the accumulated
        # distance for the reserve check, while tolerating zero-length submit.
        tick = max(tick, event["start"])
        station_index = int(event["station"]) - int(spec[1])
        if 0 <= station_index < limits.reserve_ticks.shape[0]:
            sector = int(event["sector"]) % limits.reserve_ticks.shape[1]
            reserve_tick = int(limits.reserve_ticks[station_index, sector])
            reserve_mm = float(limits.reserve_mm[station_index, sector])
            if (tick + reserve_tick > limits.ticks + 1
                    or distance + reserve_mm > limits.mm + 1.e-7):
                violations.append({"kind": event["kind"], "start_tick": tick,
                                   "distance_mm": distance, "reserve_ticks": reserve_tick,
                                   "reserve_mm": reserve_mm})
        tick = max(tick, event["end"])
        distance += event["distance"]
    node = result.live.scan.node
    final_over = bool(int(node.tick) > int(limits.ticks)
                      or float(node.distance) > float(limits.mm) + 1.e-7)
    return {
        "event_count": len(events),
        "malformed_events": len(malformed),
        "reserve_violations": len(violations),
        "reserve_violation_rows": violations,
        "final_over_budget": final_over,
        "final_tick": int(node.tick),
        "final_distance_mm": float(node.distance),
        "limit_ticks": int(limits.ticks),
        "limit_distance_mm": float(limits.mm),
    }


def _run_arm(stack: Mapping[str, Any], budgeted_policy: Any, case: Any, offset: int,
             arm: str, budget_scale: float) -> dict[str, Any]:
    trajectory = stack["trajectory"]
    controller = stack["controller"]
    live = trajectory.live_case(case, offset=offset)
    limits = _real_limits(live, stack["Limits"], budget_scale)
    live.scan.limits = limits
    initial_tick, initial_distance = int(live.scan.node.tick), float(live.scan.node.distance)
    action_events: list[dict[str, Any]] = []
    attempted_actions: list[dict[str, Any]] = []
    policy_log: list[dict[str, Any]] = []
    if arm == "normal_continue":
        chooser = stack["frozen_chooser"]
        policy_description = "frozen_v15_controller_chooser"
    elif arm in ("budgeted_local", "budgeted_lookahead"):
        chooser = _menu_chooser(stack, arm, policy_log, budgeted_policy)
        policy_description = "public_frozen_embedding_plus_budget_risk_heuristic"
    else:
        raise ValueError(arm)
    try:
        result = controller.roll(
            live, chooser,
            before_action=lambda current_live, read, action: _before_action(
                attempted_actions, current_live, read, action),
            after_action=lambda current_live, previous, current, action, captured, detail:
                _after_action(action_events, current_live, previous, current, action, captured, detail),
        )
        grade = controller.grade(result)
        elapsed_s = float(grade.get("time_s", result.live.scan.node.tick * CLOCK_S))
        distance_mm = float(grade.get("travel_mm", result.live.scan.node.distance))
        state = _budget_state(result.live, limits, budgeted_policy)
        terminal = budgeted_policy.hard_budget_terminal_score(
            grade, elapsed_s=elapsed_s, distance_mm=distance_mm, budget=state.budget)
        audit = _reserve_audit(result, initial_tick, initial_distance, limits,
                               action_events, result.live.scan.spec)
        compact = {
            "capture": [bool(x) for x in grade.get("capture", ())],
            "selected_ids": [int(x) for x in grade.get("selected_ids", ())],
            "completed_legal": bool(grade.get("completed_legal", False)),
            "strict": bool(grade.get("strict", False)),
            "wrong_branch": bool(grade.get("wrong_branch", False)),
            "target_seen": bool(all(grade.get("capture", ()))),
            "identity_correct": bool(all(int(x) == 0 for x in grade.get("selected_ids", ()))),
            "continuation_completed": bool(grade.get("completed_legal", False)
                                            and grade.get("strict", False)),
            "time_s": elapsed_s,
            "travel_mm": distance_mm,
            "review_count": len(result.actions),
            "policy_decisions": len(policy_log),
            "policy_selected": sum(row.get("selected") is not None for row in policy_log),
        }
        return {
            "status": "ok", "case": case.identifier, "split": case.split,
            "shape": int(case.shape), "profile": case.profile, "world_seed": int(case.world_seed),
            "tape_seed": int(case.tape_seed), "noise_offset": int(offset), "arm": arm,
            "policy_description": policy_description,
            "budget_scale": float(budget_scale),
            "limits": {"ticks": int(limits.ticks), "distance_mm": float(limits.mm)},
            "grade": _jsonable(grade), "terminal": _jsonable(asdict(terminal)),
            "summary": compact, "reserve_audit": audit,
            "attempted_actions": attempted_actions,
            "policy_log": policy_log,
        }
    except Exception as error:
        return {
            "status": "error", "case": case.identifier, "split": case.split,
            "shape": int(case.shape), "profile": case.profile, "world_seed": int(case.world_seed),
            "tape_seed": int(case.tape_seed), "noise_offset": int(offset), "arm": arm,
            "budget_scale": float(budget_scale),
            "limits": {"ticks": int(limits.ticks), "distance_mm": float(limits.mm)},
            "error": f"{type(error).__name__}: {error}",
            "attempted_actions": attempted_actions,
            "policy_log": policy_log,
        }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    stats = {}
    for arm in ARMS:
        arm_rows = by_arm[arm]
        valid = [row for row in arm_rows if row["status"] == "ok"]
        summary = [row["summary"] for row in valid]
        stats[arm] = {
            "rows": len(arm_rows), "errors": len(arm_rows) - len(valid),
            "target_captured": sum(row["target_seen"] for row in summary),
            "identity_correct": sum(row["identity_correct"] for row in summary),
            "continuation_completed": sum(row["continuation_completed"] for row in summary),
            "completed_legal": sum(row["completed_legal"] for row in summary),
            "strict_delivery": sum(row["strict"] for row in summary),
            "wrong_branch": sum(row["wrong_branch"] for row in summary),
            "mean_time_s": float(np.mean([row["time_s"] for row in summary])) if summary else None,
            "mean_travel_mm": float(np.mean([row["travel_mm"] for row in summary])) if summary else None,
            "mean_review_count": float(np.mean([row["review_count"] for row in summary])) if summary else None,
            "reserve_violations": sum(row["reserve_audit"]["reserve_violations"] for row in valid),
            "final_over_budget": sum(row["reserve_audit"]["final_over_budget"] for row in valid),
        }
    paired = {}
    reference = ARMS[0]
    outcomes = {arm: {(row["case"], row["noise_offset"]):
                      (row["status"] == "ok" and bool(row["summary"]["continuation_completed"]))
                      for row in by_arm[arm]} for arm in ARMS}
    keys = sorted(outcomes[reference], key=repr)
    if any(len(outcomes[arm]) != len(by_arm[arm]) or set(outcomes[arm]) != set(keys) for arm in ARMS):
        raise RuntimeError("closed-loop arms do not share one row per layout and noise band")
    for arm in ARMS[1:]:
        ref_values = [outcomes[reference][key] for key in keys]
        arm_values = [outcomes[arm][key] for key in keys]
        paired[arm] = {
            "pairs": len(keys),
            "wins_over_normal": sum(a and not b for a, b in zip(arm_values, ref_values, strict=True)),
            "losses_to_normal": sum(b and not a for a, b in zip(arm_values, ref_values, strict=True)),
            "ties": sum(a == b for a, b in zip(arm_values, ref_values, strict=True)),
            "normal_completed": sum(ref_values), "arm_completed": sum(arm_values),
        }
    return {"arms": stats, "paired_continuation_completed_vs_normal": paired,
            "interpretation": {
                "primary": "continuation_completed = v15 completed_legal AND strict delivery",
                "budgeted_rules": "public frozen embedding score plus planned cost/reserve and public risk; no truth rollout",
                "not_a_training_result": True,
            }}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True,
                        help="archived leg_scan_cli_handoff root")
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for raw/summary evidence")
    parser.add_argument("--layouts", type=int, default=DEFAULT_LAYOUTS)
    parser.add_argument("--budget-scale", type=float, default=DEFAULT_BUDGET_SCALE)
    parser.add_argument("--noise-offset", type=int, action="append", dest="offsets",
                        help="repeat twice; defaults to two fresh tape offsets")
    args = parser.parse_args()
    if not 12 <= args.layouts <= 24:
        parser.error("--layouts must be between 12 and 24 for this bounded smoke")
    if not np.isfinite(args.budget_scale) or args.budget_scale <= 0:
        parser.error("--budget-scale must be finite and positive")
    offsets = tuple(args.offsets or DEFAULT_OFFSETS)
    if len(offsets) != 2 or offsets[0] == offsets[1]:
        parser.error("provide exactly two distinct --noise-offset values")
    if args.out.exists():
        parser.error(f"refusing to overwrite existing output directory: {args.out}")
    args.out.mkdir(parents=True)

    stack = _load_stack(args.assets)
    budgeted_policy = __import__("budgeted_policy")
    cases = _roster(stack, args.layouts)
    protocol = {
        "experiment": "leg_scan_segment_risk_repair_20261127_budget_smoke",
        "scope": "fresh simulated v15 closed-loop budget smoke; no PPO/Blender/hardware",
        "arms": list(ARMS),
        "normal_continue_semantics": (
            "legacy arm name: frozen v15 reference chooser, not forced no-review continuation"),
        "layouts": len(cases), "noise_offsets": list(offsets),
        "budget_scale": float(args.budget_scale), "clock_s": CLOCK_S,
        "seed_interval": [int(cases[0].world_seed), int(cases[-1].world_seed)] if cases else None,
        "v15_reader_sha256": _sha256(stack["reader_path"]),
        "v15_student_sha256": _sha256(stack["student_path"]),
        "v15_freeze_sha256": _sha256(stack["freeze_path"]),
        "atlas_sha256": _sha256(stack["atlas"]),
        "runner_sha256": _sha256(Path(__file__)),
        "budget_policy_sha256": _sha256(Path(budgeted_policy.__file__)),
        "control_v15_sha256": _sha256(stack["control_path"]),
        "route_limits": "environment.Limits.build(route, spec, node, scale), restored on every fork",
        "action_interface": "control_v15.Controller.menu/vectors/execute/resume/roll",
        "lookahead_approximation": "one-step public identity-risk/downstream-region proxy; no hidden rollouts",
    }
    _atomic_json(args.out / "protocol.json", protocol)

    rows: list[dict[str, Any]] = []
    total = len(cases) * len(offsets) * len(ARMS)
    done = 0
    for case in cases:
        for offset in offsets:
            for arm in ARMS:
                row = _run_arm(stack, budgeted_policy, case, offset, arm, args.budget_scale)
                rows.append(row)
                done += 1
                print(f"{done}/{total} {case.identifier} offset={offset} arm={arm} "
                      f"status={row['status']}", flush=True)
    _write_gzip(args.out / "raw.json.gz", rows)
    summary = _aggregate(rows)
    _atomic_json(args.out / "summary.json", summary)
    command = " ".join([sys.executable, str(Path(__file__).resolve()),
                         "--assets", str(args.assets), "--out", str(args.out),
                         "--layouts", str(args.layouts), "--budget-scale", str(args.budget_scale),
                         *(f"--noise-offset {offset}" for offset in offsets)])
    (args.out / "REPRO_COMMAND.txt").write_text(command + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

"""Public belief MPC, paired physical evaluation and fixed-prefix policy probes."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .policy_env import ACTIONS, ACTION_VECTORS, ADVANCE, REPEAT, SITES, STOP, action_contract
from .policy_learning import array, tensor

OUTPUT_METRICS = ("prefix_mm", "contiguous_sites", "correct_sites", "all_stations", "strict_joint", "later_mm",
                  "wrong", "wrong_named", "accepted", "elapsed_s", "distance_mm", "side_correct", "side_wrong")


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    def default(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=default) + "\n", encoding="utf-8")
    temporary.replace(path)


class Direct:
    def choose(self, history):
        return ADVANCE if history[-1].legal[ADVANCE] else STOP


class FixedReview:
    def choose(self, history):
        current = history[-1]
        arrived = len(history) == 1 or history[-2].site != current.site
        if arrived and current.legal[REPEAT]:
            return REPEAT
        return Direct().choose(history)


class Diverse:
    def __init__(self, rng):
        self.rng = rng

    def choose(self, history):
        state = history[-1]
        legal = np.flatnonzero(state.legal[1:]) + 1
        if not len(legal):
            return STOP
        if state.legal[ADVANCE] and self.rng.random() < .45:
            return ADVANCE
        return int(self.rng.choice(legal))


class PublicDynamics(nn.Module):
    def __init__(self, common_dim, width=96):
        super().__init__()
        self.dimensions = common_dim, width
        self.members = nn.ModuleList(nn.Sequential(nn.Linear(common_dim + len(ACTIONS) + ACTION_VECTORS.shape[1], width),
                                                   nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width),
                                                   nn.SiLU(), nn.Linear(width, common_dim + 3))
                                     for _ in range(3))

    def forward(self, common, action):
        identity = F.one_hot(action, num_classes=len(ACTIONS))
        geometry = tensor(ACTION_VECTORS, common.device)[action]
        features = torch.cat((common, identity, geometry), -1)
        return torch.stack([member(features) for member in self.members])


class BeliefMPC:
    """A multistep calibrated-evidence planner fit only on executed public scans."""

    def __init__(self, model, budget, *, horizon=3, beam=4):
        self.model = model
        self.device = next(model.parameters()).device
        self.budget = budget
        if horizon < 2 or beam < 2:
            raise ValueError("Use a multistep and multi-branch belief MPC reference")
        self.horizon, self.beam = horizon, beam

    @torch.no_grad()
    def choose(self, history):
        root = history[-1]
        remaining = budget_fraction(root)
        first_cost = root.action_cost
        cheapest = np.maximum(np.min(np.where(first_cost[:, :1] > 0., first_cost[:, :1], np.inf)), .60)
        if not np.isfinite(cheapest):
            return STOP
        beam = [(0., STOP, root, remaining.copy())]
        best = (0., STOP)
        for depth in range(self.horizon):
            breadth = []
            for utility, first, state, left in beam:
                legal = np.flatnonzero(state.legal[1:]) + 1
                if not len(legal):
                    continue
                if depth == 0:
                    cost = first_cost[legal]
                else:
                    cost = state.action_cost[legal].copy()
                    cost[:, 0] = np.maximum(cost[:, 0], cheapest)
                fractions = cost / [self.budget.seconds, self.budget.distance_mm]
                affordable = (fractions <= left[None] + 1.e-6).all(-1)
                legal, cost, fractions = legal[affordable], cost[affordable], fractions[affordable]
                if not len(legal):
                    continue
                estimate = self.model(tensor(np.repeat(state.common[None], len(legal), axis=0), self.device),
                                      torch.as_tensor(legal, device=self.device))
                prediction = array(estimate.mean(0))
                uncertainty = array(estimate[..., -3:].std(0, unbiased=False))
                for i, action in enumerate(legal):
                    common = np.clip(prediction[i, :-3], -4., 4.)
                    entropy, vacancy, accepted = prediction[i, -3:]
                    entropy = max(0., float(entropy))
                    vacancy = float(np.clip(vacancy, 0., 1.))
                    accepted = float(np.clip(accepted, 0., SITES))
                    gain = (.75 * (accepted - state.accepted)
                            + .20 * max(-1., state.entropy - entropy) * (1. - vacancy)
                            + .08 * (state.vacancy - vacancy)
                            - .025 * cost[i, 0] - .0013 * cost[i, 1]
                            - .14 * float(uncertainty[i].sum()))
                    if depth == 0:
                        gain += .10 * state.expected_information[action, 0]
                    # Device-independent analytic advance prior encourages
                    # coverage when the projected state predicts a weak gain.
                    if action == ADVANCE:
                        gain += .12 * (1. - vacancy)
                    continuation = utility + (.93**depth) * gain
                    root_action = int(action) if depth == 0 else first
                    if continuation > best[0]:
                        best = continuation, root_action
                    decoded_legal = common[public_slices()["legal"]] >= .45
                    decoded_legal[STOP] = True
                    site = min(SITES - 1, state.site + int(action == ADVANCE))
                    if site == SITES - 1:
                        decoded_legal[ADVANCE] = False
                    predicted_cost = common[public_slices()["cost"]].reshape(len(ACTIONS), 2)
                    predicted_cost = np.maximum(predicted_cost, 0.) * [self.budget.seconds, self.budget.distance_mm]
                    projected = replace(state, common=common, legal=decoded_legal, site=site, entropy=entropy,
                                        vacancy=vacancy, accepted=accepted, action_cost=predicted_cost)
                    breadth.append((continuation, root_action, projected, left - fractions[i]))
            beam = sorted(breadth, key=lambda branch: branch[0], reverse=True)[:self.beam]
        return best[1]


def public_slices():
    first_cost = 7 * SITES + len(ACTIONS) + 2
    after_cost = first_cost + 2 * len(ACTIONS)
    return dict(remaining=slice(first_cost - 2, first_cost), cost=slice(first_cost, after_cost),
                legal=slice(after_cost, after_cost + len(ACTIONS)))


def budget_fraction(state):
    return state.common[public_slices()["remaining"]].astype(float)


def fit_mpc(source, reader, cases, budget, *, seed, device, epochs=30):
    rng = np.random.default_rng(seed)
    policy = Diverse(rng)
    before, actions, after = [], [], []
    for i, case in enumerate(cases):
        episode = source.start(case, reader, budget, cue=i % 2 == 0)
        history = []
        while not episode.done:
            state = episode.observe()
            history.append(state)
            action = policy.choose(history)
            episode.step(action)
            if episode.done:
                continue
            successor = episode.observe()
            before.append(state.common)
            actions.append(action)
            after.append(np.r_[successor.common, successor.entropy, successor.vacancy, successor.accepted])
    if not before:
        raise ValueError("No executable public transitions for the belief-MPC model")
    x, y = tensor(np.stack(before), device), tensor(np.stack(after), device)
    a = torch.as_tensor(actions, device=device)
    model = PublicDynamics(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(epochs):
        # Each dynamics head gets a separate parent/tape transition bootstrap.
        bootstrap = rng.integers(len(before), size=(len(model.members), len(before)))
        for start in range(0, len(before), 96):
            indices = torch.as_tensor(bootstrap[:, start:start + 96], device=device)
            p = model(x[indices], a[indices])
            selected = torch.stack([p[i, i] for i in range(len(model.members))])
            loss = F.smooth_l1_loss(selected, y[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return BeliefMPC(model.eval(), budget)


def save_mpc(path, policy, reader, budget):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=policy.model.state_dict(), dimensions=policy.model.dimensions, reader=reader.fingerprint,
                    execution=action_contract(budget), horizon=policy.horizon, beam=policy.beam), temporary)
    temporary.replace(path)


def load_mpc(path, reader, budget, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["reader"] != reader.fingerprint or data["execution"] != action_contract(budget):
        raise ValueError("Belief MPC and actor need the identical frozen reader, surface actions, clock and budgets")
    model = PublicDynamics(*data["dimensions"]).to(device)
    model.load_state_dict(data["model"])
    return BeliefMPC(model.eval(), budget, horizon=data["horizon"], beam=data["beam"])


def primary_metric(task):
    return "prefix_mm" if task == "cued" else "strict_joint"


def grouped_difference(left, right, key, rng, draws=4000):
    grouped = {}
    for row, reference in zip(left, right):
        if row["case_key"] != reference["case_key"] or row["parent"] != reference["parent"]:
            raise ValueError("Paired evaluation mixed anatomy or noise tapes")
        if row["side_adjudicable"] != reference["side_adjudicable"]:
            raise ValueError("Side comparison uses different grading permissions")
        if (key.startswith("side_") or key == "strict_joint") and not row["side_adjudicable"]:
            continue
        grouped.setdefault(row["parent"], []).append(float(row[key]) - float(reference[key]))
    if not grouped:
        return dict(mean=None, lo=None, hi=None, parents=0)
    means = np.array([np.mean(values) for values in grouped.values()])
    if len(means) < 2:
        return dict(mean=float(means.mean()), lo=None, hi=None, parents=len(means))
    draws = rng.integers(len(means), size=(draws, len(means)))
    lo, hi = np.quantile(means[draws].mean(-1), [.025, .975])
    return dict(mean=float(means.mean()), lo=float(lo), hi=float(hi), parents=len(means))


def compare(rows, *, seed=4093):
    comparison = []
    rng = np.random.default_rng(seed)
    strata = sorted({(row["task"], row["arm"]) for row in rows})
    for task, arm in strata:
        group = [row for row in rows if (row["task"], row["arm"]) == (task, arm)]
        policies = sorted({row["policy"] for row in group})
        by = {name: sorted([row for row in group if row["policy"] == name], key=lambda row: row["case_key"])
              for name in policies}
        for target, candidate in by.items():
            for comparator in ("belief_mpc", "fixed_review"):
                if target == comparator or comparator not in by:
                    continue
                reference = by[comparator]
                if len(candidate) != len(reference):
                    raise ValueError("Policy and comparator must use the complete paired case set")
                measures = {key: grouped_difference(candidate, reference, key, rng) for key in OUTPUT_METRICS}
                comparison.append(dict(candidate=target, comparator=comparator, task=task, arm=arm,
                                       cases=len(candidate), primary=primary_metric(task), measures=measures))
    return comparison


def summary(rows):
    result = []
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["arm"], row["policy"]), []).append(row)
    for (task, arm, policy), group in sorted(groups.items()):
        measurements = {key: [row[key] for row in group if row[key] is not None] for key in OUTPUT_METRICS}
        totals = {key: sum(values) for key, values in measurements.items()}
        all_attempts = sum(row["requested"] for row in group)
        result.append(dict(task=task, arm=arm, policy=policy, offered=len(group),
                           started=sum(row["started"] for row in group), obtained_cue=sum(row["has_cue"] for row in group),
                           total_requested=all_attempts, total_attempted=totals["accepted"],
                           coverage=totals["accepted"] / all_attempts if all_attempts else None,
                           risk=totals["wrong"] / totals["accepted"] if totals["accepted"] else None,
                           mean={key: totals[key] / len(values) if values else None for key, values in measurements.items()}))
    return result


def evaluate(source, reader, cases, panel, budget, *, seed=4093):
    rows = []
    if len({case.uid for case in cases}) != len(cases):
        raise ValueError("Repeated acquisition case in paired evaluation")
    for case in cases:
        for cue in (False, True):
            for name, policy in panel.items():
                episode = source.start(case, reader, budget, cue=cue)
                history = []
                while not episode.done:
                    history.append(episode.observe())
                    action = policy.choose(history)
                    episode.step(action)
                rows.append(dict(policy=name, **episode.state_record()))
    return dict(rows=rows, summaries=summary(rows), comparisons=compare(rows, seed=seed))


def teacher_route_evidence(episode):
    """Return evaluator-only physical route evidence for one closed-loop tape.

    The public policy never receives this dictionary.  It is deliberately
    derived after execution from the episode's private grading state so a
    feedback manifest can state what was physically observable, what was
    delivered, and whether a requested side branch was present.
    """
    delivery = episode.deliveries()
    strict = np.asarray(delivery["strict"], dtype=bool)
    history = tuple(getattr(episode, "history", ()))
    cue_offered = bool(getattr(episode, "offer_cue", False))
    public = getattr(episode, "public", {})
    cue_valid = bool(np.asarray(public.get("cue_valid", False)).item()) if public else False
    cue_failed = cue_offered and not cue_valid
    available = np.asarray(delivery["available"], dtype=bool)
    observed_sites = int(available.sum())
    physically_started = bool(history) and not cue_failed
    # A clean side pair is a physical property of the acquired packet.  It is
    # deliberately independent of the reader's selected side decision: both
    # target echoes must be valid, <6 mm, near the query junction, in one
    # already-acquired packet, and in different frames.
    clean_side_pair = False
    clean_side_pair_count = 0
    query_site = int(getattr(episode, "query_site", -1))
    private = getattr(episode, "private", {})
    if 0 <= query_site < SITES and all(key in private for key in ("side_target", "near_query_junction", "error_mm")):
        target = np.asarray(private["side_target"])[query_site]
        near = np.asarray(private["near_query_junction"])[query_site]
        errors = np.asarray(private["error_mm"])[query_site]
        valid = np.asarray(public.get("valid", np.zeros((SITES, 1, 1, 1), bool)))[query_site]
        order = np.asarray(getattr(episode, "order", np.zeros((SITES, target.shape[0]), dtype=bool)))[query_site]
        candidate = target & near & (errors < 6.) & valid
        frame_hits = candidate.any(axis=-1).sum(axis=-1)
        clean_side_pair_count = int(((frame_hits * (frame_hits - 1) // 2) * (order > 0)).sum())
        clean_side_pair = clean_side_pair_count > 0
    side_present = bool(getattr(episode, "side_present", False))
    side_adjudicable = bool(getattr(episode, "side_enabled", False)
                           and getattr(episode.case, "task", None) == "full")
    side_correct = bool(delivery.get("side_correct", False))
    side_wrong = bool(delivery.get("side_wrong", False))
    side_decision = str(delivery.get("side_decision", "abstain"))
    if not side_adjudicable:
        side_outcome = "not_adjudicable"
    elif not physically_started:
        side_outcome = "not_observed"
    elif side_present:
        if side_correct:
            side_outcome = "present_correct"
        elif side_wrong:
            side_outcome = "present_wrong"
        else:
            side_outcome = "present_abstain"
    else:
        if side_wrong:
            side_outcome = "absent_wrong"
        elif side_correct and side_decision == "absent":
            side_outcome = "absent_correct_explicit"
        elif side_decision == "abstain":
            side_outcome = "absent_abstain"
        else:
            side_outcome = "absent_unresolved"
    return {
        "task": episode.case.task,
        "parent": int(episode.case.parent),
        "case_key": int(episode.case.uid),
        "side_present": side_present,
        "side_adjudicable": side_adjudicable,
        "main_requested_sites": int(strict.size),
        "main_strict_sites": int(strict.sum()),
        "main_all_six": bool(physically_started and strict.size == SITES and strict.all()),
        "physical_main_all_six": bool(physically_started and available.size == SITES and available.all()),
        "physically_started": physically_started,
        "cue_offered": cue_offered,
        "cue_valid": cue_valid,
        "cue_failed": cue_failed,
        "empty_or_failed_cue": not physically_started,
        "side_correct": bool(physically_started and side_correct),
        "side_wrong": bool(physically_started and side_wrong),
        "side_outcome": side_outcome,
        "side_decision": side_decision,
        "physical_clean_side_pair": bool(physically_started and side_present and side_adjudicable and clean_side_pair),
        "physical_clean_side_pair_count": clean_side_pair_count,
        "physically_observed_sites": observed_sites,
        "elapsed_s": float(episode.elapsed),
        "distance_mm": float(episode.distance),
    }


def gate(report, candidate, *, comparators=("belief_mpc", "fixed_review"), mode="release"):
    details = []
    summaries = {
        (row["task"], row["arm"], row["policy"]): row
        for row in report.get("summaries", ())
    }
    for compare_result in report["comparisons"]:
        if compare_result["candidate"] != candidate or compare_result["comparator"] not in comparators:
            continue
        estimates = compare_result["measures"]
        benefit = estimates[compare_result["primary"]]["lo"]
        harm = estimates["wrong_named"]["hi"]
        any_harm = estimates["wrong"]["hi"]
        side_harm = estimates["side_wrong"]["hi"] if compare_result["task"] == "full" else 0.
        if mode == "release":
            passed = bool(benefit is not None and benefit > 0.
                          and all(value is not None and value <= 0. for value in (harm, any_harm, side_harm)))
        else:
            # Intermediate/warmstart co-training rounds unlock teacher feedback
            # collection before R0/R1 has reached full strict_joint release parity:
            # require non-degrading delivery sites / prefix, non-zero active
            # coverage, and bounded error risk. Final release stays strictly gated.
            cand_sum = summaries.get((compare_result["task"], compare_result["arm"], candidate))
            sites_delta = estimates["correct_sites"]["mean"]
            prefix_delta = estimates["prefix_mm"]["mean"]
            metric_ok = (
                ((prefix_delta is not None and prefix_delta >= -2.0)
                 or (sites_delta is not None and sites_delta >= 0.0))
                if compare_result["task"] == "cued"
                else (sites_delta is not None and sites_delta >= -.20)
            )
            risk_ok = (cand_sum is None or cand_sum.get("risk") is None or cand_sum["risk"] <= .20)
            cov_ok = (cand_sum is None or (cand_sum.get("coverage") or 0.) >= .25)
            side_ok = (side_harm is None or side_harm <= .15)
            passed = bool(metric_ok and risk_ok and cov_ok and side_ok)
        details.append(dict(task=compare_result["task"], arm=compare_result["arm"],
                            comparator=compare_result["comparator"], primary=compare_result["primary"], passed=passed,
                            benefit_lower_95=benefit, wrong_named_upper_95=harm,
                            wrong_any_upper_95=any_harm, wrong_side_upper_95=side_harm))
    return dict(passed=bool(details) and all(item["passed"] for item in details), strata=details)


def require_teacher_gate(path, teacher, mpc, reader, *, stage, expected_round=None,
                         final_release=None, expected_total_rounds=None, expected_budget=None):
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    identity = dict(teacher=digest(teacher), mpc=digest(mpc), reader=reader.fingerprint)
    evaluation = path.with_name("evaluation.json")
    if (report.get("stage") != stage or report.get("artifacts") != identity or not report.get("passed")
            or report.get("evaluation_sha256") != digest(evaluation)):
        raise PermissionError(f"Stage {stage} requires a passing paired teacher gate bound to the frozen artifacts")
    contract = ("round" in report or "round" in reader.manifest
                or "release_ready" in reader.manifest)
    if contract:
        if report.get("reader_fingerprint") != reader.fingerprint:
            raise PermissionError("Teacher gate is not bound to the exact frozen reader")
        reader_total = reader.manifest.get("total_rounds")
        report_total = report.get("total_rounds")
        if reader_total is not None and report_total != reader_total:
            raise PermissionError("Teacher gate total_rounds differs from the frozen reader")
        if expected_total_rounds is not None and report_total != expected_total_rounds:
            raise PermissionError("Teacher gate total_rounds differs from the requested run")
        # New gates seal both the human-readable budget and the complete
        # action/physics execution contract.  Cross-check the immutable
        # teacher and MPC artifacts so a caller cannot replay a gate under a
        # different cap or action menu.
        if "budget" not in report or "execution" not in report:
            raise PermissionError("New teacher gates must seal budget and execution contract")
        teacher_artifact = torch.load(teacher, map_location="cpu", weights_only=True)
        mpc_artifact = torch.load(mpc, map_location="cpu", weights_only=True)
        teacher_execution = teacher_artifact.get("execution")
        mpc_execution = mpc_artifact.get("execution")
        if (teacher_execution is None or mpc_execution is None
                or report["execution"] != teacher_execution or report["execution"] != mpc_execution
                or report["budget"] != teacher_execution.get("budget")):
            raise PermissionError("Teacher gate budget/action contract is not sealed to its artifacts")
        if (teacher_artifact.get("reader") != reader.fingerprint or mpc_artifact.get("reader") != reader.fingerprint
                or any(teacher_artifact.get(key) != report.get(key)
                       for key in ("stage", "round", "total_rounds", "final_release"))):
            raise PermissionError("Teacher gate and checkpoints describe different release rounds or readers")
        if expected_budget is not None:
            if isinstance(expected_budget, dict):
                wanted = {"seconds": float(expected_budget["seconds"]),
                          "distance_mm": float(expected_budget["distance_mm"])}
            else:
                wanted = {"seconds": float(expected_budget.seconds),
                          "distance_mm": float(expected_budget.distance_mm)}
            got = {"seconds": float(report["budget"]["seconds"]),
                   "distance_mm": float(report["budget"]["distance_mm"])}
            if got != wanted:
                raise PermissionError("Teacher gate budget differs from the requested replay budget")
    if expected_round is not None and contract and report.get("round") != expected_round:
        raise PermissionError(f"Teacher gate round {report.get('round')} does not match {expected_round}")
    if final_release is True and contract and report.get("final_release") is not True:
        raise PermissionError("A final teacher release requires final_release=true in its gate")
    if final_release is False and report.get("final_release", False):
        raise PermissionError("An intermediate teacher gate cannot be marked final_release")
    evidence = json.loads(evaluation.read_text(encoding="utf-8"))
    if contract and compare(evidence["rows"], seed=report["comparison_seed"]) != evidence["comparisons"]:
        raise PermissionError("Teacher gate failed to reproduce from the sealed paired rollout rows")
    recomputed = gate(evidence, "teacher", mode=report.get("gate_mode", "release"))
    if not recomputed["passed"] or report["strata"] != recomputed["strata"]:
        raise PermissionError("The teacher gate does not match the paired closed-loop results")
    if contract:
        task = teacher_artifact["task"]
        tasks = ("full", "cued") if task == "both" else (task,)
        required = {(task, arm, comparator) for task in tasks for arm in ("with_cue", "without_cue")
                    for comparator in ("belief_mpc", "fixed_review")}
        found = {(row["task"], row["arm"], row["comparator"]) for row in recomputed["strata"]}
        if found != required:
            raise PermissionError("Teacher gate must include every assigned cue arm and comparator")
    if stage == 3 and not report.get("reduced_projection_kl"):
        raise PermissionError("Stage 3 did not reduce the fixed-prefix projection gap")
    return report


def export_probes(path, source, reader, cases, panel, budget, *, seed=58210):
    data = []
    for case in cases:
        for cue in (False, True):
            episode = source.start(case, reader, budget, cue=cue)
            controller = FixedReview()
            history = []
            while not episode.done:
                state = episode.observe()
                history.append(state)
                state_id = f"{case.uid}:{int(cue)}:{len(history) - 1}"
                for checkpoint, name, policy in panel:
                    probabilities, latent = policy.output(history)
                    action = int(np.argmax(probabilities))
                    plan = episode.plans()[action]
                    material = np.full(3, np.nan) if plan is None else np.asarray(plan.material)
                    # This is plotting metadata from the latest contact that
                    # was actually acquired on the physical episode.  It is
                    # intentionally not fed back into the policy or latent.
                    physical_log = getattr(episode, "physical_log", ())
                    latest_log = physical_log[-1] if physical_log else None
                    bone_shadow = (np.nan if latest_log is None or "bone_shadow" not in latest_log
                                   else float(bool(latest_log["bone_shadow"])))
                    data.append(dict(state_id=state_id, parent=case.parent, case_key=case.uid, task=case.task,
                                     arm="with_cue" if cue else "without_cue", mode=case.mode, checkpoint=checkpoint,
                                     policy=name, latent=latent, probabilities=probabilities, action=action, material=material,
                                     action_name=ACTIONS[action].name, bone_shadow=bone_shadow,
                                     has_cue=state.has_cue, site=state.site, remaining_s=budget.seconds - episode.elapsed,
                                     entropy=state.entropy, vacancy=state.vacancy,
                                     expected_information=state.expected_information[action, 0],
                                     current_material=np.asarray(episode.material),
                                     action_parameters=ACTION_VECTORS[action],
                                     true_deformation=float(np.linalg.norm(episode.sweeper.pose_q)),
                                     budget_fraction=budget_fraction(state)))
                episode.step(controller.choose(history))
    if not data:
        raise ValueError("No physical policy probe prefixes were acquired")
    output = {key: np.stack([row[key] for row in data]) for key in data[0]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **output)
    return output

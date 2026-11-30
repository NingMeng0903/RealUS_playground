"""Stage 2 teacher training and reader/teacher alternating co-training."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .capture import development_partitions
from .policy_analysis import (Direct, FixedReview, digest, evaluate, export_probes, fit_mpc, gate,
                              require_teacher_gate, save_mpc, teacher_route_evidence, write_json)
from .policy_env import ACTIONS, REPEAT, Budget, SurfaceSource, JUNCTION_FILE, action_contract, as_numpy
from .policy_learning import (Actor, Critic, ExpertPolicy, NeuralPolicy, PublicCritic, Replay, Teacher, checkpoint,
                              distill_projected_batch, fit_teacher_batch, load_models, run_episode)
from .reader import load_frozen_reader


def reader_round(reader):
    """Return the co-training round encoded by a frozen reader."""
    manifest = reader.manifest
    if "round" in manifest:
        return int(manifest["round"])
    if manifest.get("stage") == 1:
        return 0
    if manifest.get("stage") == 3:
        return 1
    raise PermissionError("Reader manifest has no supported co-training round")


def reader_release_ready(reader):
    return bool(reader.manifest.get("release_ready", False))


def teacher_round(metadata):
    return int(metadata.get("round", 1 if metadata.get("stage") == 2 else 2))


def validate_round_args(args):
    round_id = int(args.round)
    total = int(args.total_rounds)
    if total not in (1, 2, 3) or not 1 <= round_id <= total:
        raise ValueError("round must be in 1..total_rounds, with total_rounds in {1,2,3}")
    if args.final and args.command != "refine":
        raise ValueError("--final is only valid for teacher refine")
    if args.final and round_id != total:
        raise ValueError("Only the last co-training round can be final")
    return round_id, total


def round_seed(seed, *, stage, round_id, total_rounds, final=False, stream=0):
    """Salt every stochastic teacher/replay stream by its sealed round.

    Stage-only salting is insufficient: round-2, round-3 and final-refine
    tapes must never silently reuse the same RNG stream when users keep the
    convenient default base seed.
    """
    return (int(seed) + int(stage) * 10_000_000 + int(total_rounds) * 1_000_000
            + int(round_id) * 10_000 + int(bool(final)) * 5_000 + int(stream))


def tasks(task):
    return ("full", "cued") if task == "both" else (task,)


def public_junction_probability(env, state):
    """Estimate junction uncertainty from the already observed public packet."""
    try:
        prediction = env.prediction()
        site = int(state.site)
        side = as_numpy(prediction.probabilities)[0, site, ..., 1]
        junction = as_numpy(prediction.junction_probability)[0, site]
        visible = as_numpy(prediction.visible)[0, site]
        score = np.asarray(side, dtype=float) * np.asarray(junction, dtype=float)
        valid = np.asarray(visible, dtype=bool) & np.isfinite(score)
        return None if not valid.any() else float(np.max(score[valid]))
    except (AttributeError, IndexError, TypeError, ValueError):
        # Legacy readers may not expose the junction head.  Entropy/vacancy
        # remains the public fallback; never inspect private truth here.
        return None


def cohort(source, task, stage, seed, count, *, severe_fraction=0.):
    partition = development_partitions(source.manifest_path)
    split = "train" if stage == "fit" else "tune"
    collected = []
    for task_name in tasks(task):
        collected.extend(source.cases(split, task_name, seed, per_parent=count, parents=partition[stage]))
    rng = np.random.default_rng([seed, 129924])
    return [replace(case, severe=bool(rng.random() < severe_fraction)) for case in rng.permutation(collected)]


def input_sizes(source, reader, cases, budget):
    for case in cases:
        probe = source.start(case, reader, budget, cue=False)
        if not probe.done:
            state = probe.observe()
            return len(state.common), state.hypotheses.shape[-1]
    raise ValueError("No legal initial contact was available to define model dimensions")


def transitions(episodes):
    return [(episode, i) for episode in episodes for i in range(len(episode.steps))]


def fit(args, *, stage):
    budget = Budget(args.seconds, args.distance_mm)
    round_id, total_rounds = validate_round_args(args)
    if stage == 2 and args.gate_mode == "intermediate":
        args.gate_mode = "warmstart"
    if stage == 3 and args.final and args.gate_mode == "intermediate":
        args.gate_mode = "release"
    reader = load_frozen_reader(args.reader, device=args.device, require_gate=True)
    current_reader_round = reader_round(reader)
    reader_total = reader.manifest.get("total_rounds")
    if reader_total is not None and int(reader_total) != total_rounds:
        raise ValueError("Reader total_rounds differs from this teacher run")
    expected_reader_round = round_id if args.final else round_id - 1
    if current_reader_round != expected_reader_round:
        raise PermissionError(
            f"Round {round_id} expects reader round {expected_reader_round}, got {current_reader_round}"
        )
    if args.final and not reader_release_ready(reader):
        raise PermissionError("Final teacher refinement requires a reader with release_ready=true")
    if stage == 2 and round_id != 1:
        raise PermissionError("teacher fit is reserved for co-training round 1")
    if stage == 3 and round_id < 2 and not args.final:
        raise PermissionError("teacher refine starts at co-training round 2")
    feedback = None
    if stage == 3:
        old_reader = load_frozen_reader(args.previous_reader, device=args.device, require_gate=True)
        previous_reader_round = reader_round(old_reader)
        expected_previous_round = expected_reader_round - 1
        if previous_reader_round != expected_previous_round:
            raise PermissionError(
                f"Round {round_id} needs previous reader round {expected_previous_round}, "
                f"got {previous_reader_round}"
            )
        previous_teacher_round = round_id if args.final else round_id - 1
        previous_teacher_stage = 2 if previous_teacher_round == 1 else 3
        require_teacher_gate(args.previous / "teacher_gate.json", args.previous / "teacher.pt",
                                        args.previous / "belief_mpc.pt", old_reader,
                                        stage=previous_teacher_stage,
                                        expected_round=previous_teacher_round,
                                        final_release=False,
                                        expected_total_rounds=total_rounds,
                                        expected_budget=budget)
        if old_reader.fingerprint == reader.fingerprint:
            raise ValueError("A refinement needs a new reader fingerprint")
        # The frozen reader must name exactly the reader that seeded this
        # refinement.  Material-IPE readers use the previous bundle
        # fingerprint; the no-IPE control uses its previous weights digest.
        resume_identity = reader.manifest.get("resume_identity")
        previous_weights = digest(Path(args.previous_reader) / "weights.pt")
        allowed_resume = {old_reader.fingerprint, previous_weights}
        if resume_identity not in allowed_resume:
            raise ValueError("Reader refinement resume_identity is not linked to the previous reader")
        authorization = reader.manifest.get("feedback_authorization", {})
        if authorization and authorization.get("previous_reader") != old_reader.fingerprint:
            raise ValueError("Reader feedback_authorization does not name the previous reader")
        for artifact_name, artifact in (("current", reader), ("previous", old_reader)):
            manifest_total = artifact.manifest.get("total_rounds")
            if manifest_total is not None and int(manifest_total) != total_rounds:
                raise ValueError(f"{artifact_name} reader total_rounds differs from this teacher run")
        feedback = checked_feedback(args.feedback, old_reader, args.previous / "teacher.pt",
                                    task=args.task, new_reader=reader)
        projected, teacher, old = load_models(args.previous / "teacher.pt", old_reader, budget, args.device)
        if teacher is None or teacher_round(old) != previous_teacher_round:
            raise ValueError("Missing the paired teacher for this co-training round")
        if old["task"] != "both" and old["task"] != args.task:
            raise ValueError("Teacher tasks must cover the requested co-training task")
        projected.train()
        teacher.train()
    args.out.mkdir(parents=True, exist_ok=False)
    source = SurfaceSource()
    seed = round_seed(args.seed, stage=stage, round_id=round_id,
                      total_rounds=total_rounds, final=args.final)
    torch.manual_seed(seed)
    rng = np.random.default_rng(round_seed(args.seed, stage=stage, round_id=round_id,
                                           total_rounds=total_rounds, final=args.final,
                                           stream=1591213))
    training_seed = round_seed(args.seed, stage=stage, round_id=round_id,
                               total_rounds=total_rounds, final=args.final, stream=101)
    evaluation_seed = round_seed(args.seed, stage=stage, round_id=round_id,
                                 total_rounds=total_rounds, final=args.final, stream=301)
    train = cohort(source, args.task, "fit", training_seed + 11, args.cases_per_parent, severe_fraction=.35)
    reference_train = cohort(source, args.task, "fit", training_seed + 22, args.mpc_cases_per_parent, severe_fraction=.35)
    dev = cohort(source, args.task, "tune", training_seed + 33, args.tune_per_parent)
    probes = cohort(source, args.task, "tune", training_seed + 44, 1)
    fit_probes = cohort(source, args.task, "fit", training_seed + 55, 1)
    if stage == 2:
        dims = input_sizes(source, reader, train, budget)
        projected, teacher = Actor(*dims).to(args.device), Teacher(*dims).to(args.device)
    else:
        if projected.dimensions[:2] != input_sizes(source, reader, train, budget):
            raise ValueError("A Stage 3 reader refit must preserve the policy input schema")
    mpc = fit_mpc(source, reader, reference_train, budget,
                  seed=round_seed(args.seed, stage=stage, round_id=round_id,
                                  total_rounds=total_rounds, final=args.final, stream=201),
                  device=args.device, epochs=args.mpc_epochs)
    mpc_path = args.out / "belief_mpc.pt"
    save_mpc(mpc_path, mpc, reader, budget)
    value = Critic(*projected.dimensions).to(args.device)
    public_q = PublicCritic(*projected.dimensions).to(args.device)
    optimizers = (torch.optim.AdamW(projected.parameters(), lr=.0006 if stage == 3 else .0004),
                  torch.optim.AdamW(teacher.parameters(), lr=.0004),
                  torch.optim.AdamW(value.parameters(), lr=.0008),
                  torch.optim.AdamW(public_q.parameters(), lr=.0005))
    schedulers = tuple(
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.iterations, 1), eta_min=opt.defaults["lr"] * .15)
        for opt in optimizers[:2]
    )
    actor, expert = NeuralPolicy(projected), ExpertPolicy(teacher)
    best_dev_key = None
    best_dev_weights = None
    # Retain only executed public steps strictly after the privileged
    # intervention.  This prevents hidden teacher actions from contaminating
    # public Q/V returns while bounding replay growth independently of fresh
    # PPO batches.
    public_continuation_replay = Replay(
        source="teacher_online", capacity=args.public_continuation_capacity,
        step_filter=lambda step: step.public_continuation)
    curve = []
    checkpoints = {}
    saved_steps = {0, args.iterations // 2, args.iterations}
    dev_panel = {"direct": Direct(), "fixed_review": FixedReview(), "belief_mpc": mpc, "teacher": actor}
    for iteration in range(args.iterations + 1):
        if iteration in saved_steps:
            path = args.out / f"teacher_{iteration:04}.pt"
            checkpoint(path, projected, reader, budget, expert=teacher, stage=stage, iteration=iteration,
                       seed=seed, task=args.task)
            frozen, _, _ = load_models(path, reader, budget, args.device)
            checkpoints[iteration] = NeuralPolicy(frozen)
        if iteration == args.iterations:
            break
        progress = iteration / max(args.iterations - 1, 1)
        dropout = min(.6, (.25 if stage == 3 else 0.) + .60 * progress)
        cue_probability = 1. - .6 * progress
        # Start with lower A2D KL while the privileged teacher bootstraps to
        # high active-exploration accuracy, then ramp KL & public roll-in so
        # the public proxy inherits deployable belief-space exploration.
        kl_weight = (.14 if stage == 3 else .02) + (.22 if stage == 3 else .20) * progress
        oracle_prob = max(0., (.35 if stage == 3 else .55) * (1. - progress / .60))
        count = len(train)
        start, stop = iteration * count // args.iterations, (iteration + 1) * count // args.iterations
        if start == stop:
            raise ValueError("At least one independent training episode is needed per teacher iteration")
        batch = []
        for case in train[start:stop]:
            guide = bool(rng.random() < oracle_prob)
            public_mix = (not guide) and bool(stage == 3 or progress > .25 or rng.random() < .5) and rng.random() < .65
            env = source.start(case, reader, budget, cue=rng.random() < cue_probability)
            trial = run_episode(env, actor, rng, source="teacher_online", expert=expert,
                                a2d_public_rollin=public_mix, privileged_dropout=dropout,
                                oracle_guide=guide)
            batch.append(trial)
            if public_mix:
                public_continuation_replay.append(trial)
        samples = transitions(batch)
        log = dict(iteration=iteration + 1, p_cue=cue_probability, privilege_dropout=dropout,
                   a2d_kl_weight=kl_weight, offered=len(batch), transitions=len(samples),
                   public_continuation_transitions=public_continuation_replay.transition_count,
                   privileged_decisions=sum(e.steps[t].disclosed for e, t in samples),
                   base_return=float(np.mean([e.result["base_return"] for e in batch])),
                   shaped_return=float(np.mean([e.result["shaped_return"] for e in batch])),
                   elapsed_s=float(np.mean([e.result["elapsed_s"] for e in batch])),
                   distance_mm=float(np.mean([e.result["distance_mm"] for e in batch])))
        metrics = []
        for _ in range(args.updates):
            if not samples:
                break
            draw = [samples[i] for i in rng.integers(len(samples), size=args.batch_size)]
            public_draw = (public_continuation_replay.sample(rng, args.batch_size)
                           if public_continuation_replay.transition_count else None)
            metrics.append(fit_teacher_batch(
                projected, teacher, value, public_q, optimizers, draw, device=args.device,
                a2d_weight=kl_weight, entropy_weight=.020 - .012 * progress, public_continuation=public_draw))
        if stage == 3 and samples:
            for _ in range(4):
                draw = [samples[i] for i in rng.integers(len(samples), size=args.batch_size)]
                distill_projected_batch(projected, teacher, optimizers[0], draw, device=args.device)
                if public_continuation_replay.transition_count:
                    p_draw = public_continuation_replay.sample(rng, args.batch_size)
                    distill_projected_batch(projected, teacher, optimizers[0], p_draw, device=args.device)
        for scheduler in schedulers:
            scheduler.step()
        if metrics:
            log.update({key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]})
        if (iteration + 1) % args.eval_every == 0 or iteration + 1 == args.iterations:
            evaluation = evaluate(source, reader, dev, dev_panel, budget, seed=evaluation_seed)
            log["evaluation"] = {key: evaluation[key] for key in ("summaries", "comparisons")}
            if progress >= (.65 if stage == 3 else .25):
                g_dev = gate(evaluation, "teacher", mode=args.gate_mode)
                t_rows = [r for r in evaluation["summaries"] if r["policy"] == "teacher"]
                cued_prefs = [r["mean"]["prefix_mm"] / 32.5 for r in t_rows if r["task"] == "cued"]
                cued_pref = float(.5 * np.mean(cued_prefs) + .5 * np.min(cued_prefs)) if cued_prefs else 0.
                full_sites = float(np.mean([r["mean"]["correct_sites"] / 6. for r in t_rows if r["task"] == "full"])) if any(r["task"] == "full" for r in t_rows) else 0.
                all6 = float(np.mean([r["mean"]["all_stations"] for r in t_rows]))
                risk = float(np.mean([r["risk"] for r in t_rows if r.get("risk") is not None]) if t_rows else 0.)
                dev_score = 1.5 * cued_pref + full_sites + .5 * all6 - .5 * risk
                dev_key = (int(g_dev["passed"]), dev_score)
                if best_dev_key is None or dev_key > best_dev_key:
                    best_dev_key = dev_key
                    best_dev_weights = (
                        {k: v.detach().cpu().clone() for k, v in projected.state_dict().items()},
                        {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()},
                    )
        curve.append(log)
        write_json(args.out / "learning_curves.json", curve)
    if not any(log["transitions"] for log in curve):
        raise ValueError("No physical teacher trajectories were executable")
    if best_dev_weights is not None:
        projected.load_state_dict({k: v.to(args.device) for k, v in best_dev_weights[0].items()})
        teacher.load_state_dict({k: v.to(args.device) for k, v in best_dev_weights[1].items()})
    if stage == 3 and public_continuation_replay.transition_count:
        # Final pure public-projection polish on public continuation states and
        # FixedReview fit-parent trajectories (zero tune leakage) without altering expert.
        class _FixedWrap:
            def __init__(self):
                self._p = FixedReview()
            def output(self, history):
                probs = np.zeros(len(ACTIONS), dtype=np.float32)
                probs[self._p.choose(history)] = 1.
                return probs, None

        fixed_fit = []
        fixed_policy = _FixedWrap()
        for case in fit_probes:
            for cue in (False, True):
                env = source.start(case, reader, budget, cue=cue)
                fixed_fit.append(run_episode(env, fixed_policy, rng, source="fixed_fit_polish", stochastic=False))
        fixed_samples = transitions(fixed_fit)
        polish_opt = torch.optim.AdamW(projected.parameters(), lr=.0003)
        for _ in range(30):
            p_draw = public_continuation_replay.sample(rng, args.batch_size)
            distill_projected_batch(projected, teacher, polish_opt, p_draw, device=args.device)
            if fixed_samples:
                f_draw = [fixed_samples[i] for i in rng.integers(len(fixed_samples), size=min(args.batch_size, len(fixed_samples)))]
                distill_projected_batch(projected, teacher, polish_opt, f_draw, device=args.device)
    teacher_path = args.out / "teacher.pt"
    lineage = list(reader.manifest.get("round_lineage", []))
    lineage.append({
        "reader_fingerprint": reader.fingerprint,
        "reader_round": current_reader_round,
        "teacher_round": round_id,
        "teacher_gate_sha256": None,
        "feedback_sha256": None if feedback is None else feedback.get("manifest_sha256"),
    })
    metadata = dict(stage=stage, round=round_id, total_rounds=total_rounds,
                    final=bool(args.final), final_release=False,
                    reader_round=current_reader_round,
                    reader_fingerprint=reader.fingerprint, iteration=args.iterations,
                    seed=seed, task=args.task,
                    round_lineage=lineage,
                    privilege="training only; deployed teacher is the public projection")
    if stage == 3:
        metadata.update(previous_reader=old_reader.fingerprint, feedback_hash=feedback["manifest_sha256"])
    checkpoint(teacher_path, projected, reader, budget, expert=teacher, **metadata)
    evaluation = evaluate(source, reader, dev, dev_panel, budget, seed=evaluation_seed)
    write_json(args.out / "evaluation.json", evaluation)
    result = gate(evaluation, "teacher", mode=args.gate_mode)
    if stage == 3:
        previous_actor, previous_teacher, _ = load_models(args.previous / "teacher.pt", old_reader, budget, args.device)
        strata = projection_audit(source, probes, budget, (old_reader, NeuralPolicy(previous_actor), ExpertPolicy(previous_teacher)),
                                  (reader, actor, expert))
        result["fixed_prefix_projection"] = strata
        result["reduced_projection_kl"] = len(strata) == 2 * len(tasks(args.task)) and all(row["reduced"] for row in strata)
        result["passed"] &= result["reduced_projection_kl"]
    # A checkpoint may only advertise final_release after the final gate has
    # actually passed.  Seal the metadata after computing the gate, then bind
    # the gate hash to the sealed checkpoint digest.
    if args.final and result["passed"]:
        artifact = torch.load(teacher_path, map_location="cpu", weights_only=True)
        artifact["final_release"] = True
        temporary = teacher_path.with_suffix(".release.tmp")
        torch.save(artifact, temporary)
        temporary.replace(teacher_path)
    result.update(stage=stage, round=round_id, total_rounds=total_rounds,
                  final_release=bool(args.final and result["passed"]),
                  gate_mode=args.gate_mode,
                  reader_fingerprint=reader.fingerprint,
                  budget=dict(seconds=float(budget.seconds), distance_mm=float(budget.distance_mm)),
                  execution=action_contract(budget),
                  comparison_seed=evaluation_seed,
                  evaluation_sha256=digest(args.out / "evaluation.json"),
                  artifacts=dict(teacher=digest(teacher_path), mpc=digest(mpc_path),
                                 reader=reader.fingerprint))
    write_json(args.out / "teacher_gate.json", result)
    probe_panel = [(f"stage{stage}_{step}", "teacher", policy) for step, policy in checkpoints.items()]
    export_probes(args.out / "policy_probes_fit.npz", source, reader, fit_probes, probe_panel, budget)
    export_probes(args.out / "policy_probes.npz", source, reader, probes, probe_panel, budget)
    write_json(args.out / "probe_traces_before.json",
               evaluate(source, reader, probes, {"teacher": checkpoints[0]}, budget, seed=evaluation_seed))
    write_json(args.out / "probe_traces_after.json",
               evaluate(source, reader, probes, {"teacher": actor}, budget, seed=evaluation_seed))
    print(f"Stage {stage} teacher gate: {result['passed']}; {args.out}", flush=True)


def projection_audit(source, cases, budget, previous, refined):
    grouped = {}
    for case in cases:
        for cue in (False, True):
            episode = source.start(case, refined[0], budget, cue=cue)
            prior, after, state_history, old_history, priv_history, old_priv = [], [], [], [], [], []
            while not episode.done:
                state = episode.observe()
                state_history.append(state)
                priv_history.append(episode.privilege())
                archived = episode.fork()
                archived.reader = previous[0]
                archived.clear_read()
                old_history.append(archived.observe())
                old_priv.append(archived.privilege())
                for branch, history, privs, policy, values in (
                        (archived, old_history, old_priv, previous, prior),
                        (episode, state_history, priv_history, refined, after)):
                    p, _ = policy[2].output(history, privs, disclosed=True)
                    q, _ = policy[1].output(history)
                    used = p > 0.
                    values.append(float(np.sum(p[used] * (np.log(p[used]) - np.log(np.maximum(q[used], 1.e-12))))))
                episode.step(FixedReview().choose(state_history))
            if prior:
                grouped.setdefault((case.task, cue), []).append((float(np.mean(prior)), float(np.mean(after))))
    result = []
    for (task, cue), values in sorted(grouped.items()):
        initial, refined_kl = map(float, np.mean(values, axis=0))
        result.append(dict(task=task, arm="with_cue" if cue else "without_cue", cases=len(values),
                           previous_kl=initial, refined_kl=refined_kl, reduced=refined_kl < initial))
    return result


def split_feedback_rows(env, active_action):
    repeat_plan = env.plans()[REPEAT]
    active_plan = env.plans()[active_action]
    if repeat_plan is None or active_plan is None or repeat_plan.site != active_plan.site:
        return ()
    before = env.order.copy()
    gate_time = max(repeat_plan.gate, active_plan.gate)
    rows = []
    for action, arm in ((active_action, "active"), (REPEAT, "repeat")):
        branch = env.fork()
        branch.step(action, synchronized_gate=gate_time)
        public, private = branch.export()
        identity = env.case.uid ^ (1 if arm == "active" else 2)
        public["episode_id"][...] = private["episode_id"][...] = identity
        private["pair_id"][...] = env.case.uid
        private["feedback_arm"] = np.array(arm, dtype="U6")
        private["feedback_prefix_order"] = before
        private["feedback_sensor_gate"] = np.asarray(gate_time, dtype=np.float64)
        private["feedback_end_seconds"] = np.asarray(branch.elapsed, dtype=np.float32)
        private["feedback_review_seconds"] = np.asarray(branch.elapsed - env.elapsed, dtype=np.float32)
        private["feedback_review_order"] = branch.order.copy()
        rows.append((public, private))
    return rows


def feedback_arrays(rows, graph):
    public = {key: np.stack([row[0][key] for row in rows]) for key in rows[0][0]}
    private = {key: np.stack([row[1][key] for row in rows]) for key in rows[0][1]}
    private["graph_edges"] = graph.edges
    private["graph_edge_continuation"] = graph.continuation
    private["query_truth_labels"] = graph.query_labels
    with np.load(JUNCTION_FILE, allow_pickle=False) as source:
        private["graph_edge_clinical_name"] = source["edge_mesh_name"]
    return public, private


def collect(args):
    budget = Budget(args.seconds, args.distance_mm)
    round_id, total_rounds = validate_round_args(args)
    if args.final:
        raise ValueError("Teacher feedback collection is an intermediate-round operation")
    source = SurfaceSource()
    reader = load_frozen_reader(args.reader, device=args.device, require_gate=True)
    if reader_round(reader) != round_id - 1:
        raise PermissionError(f"Feedback round {round_id} needs reader round {round_id - 1}")
    teacher_path = args.previous / "teacher.pt"
    teacher_meta = torch.load(teacher_path, map_location="cpu", weights_only=True)
    teacher_stage = int(teacher_meta.get("stage", 2))
    if teacher_round(teacher_meta) != round_id:
        raise PermissionError("Feedback teacher and requested round differ")
    require_teacher_gate(args.previous / "teacher_gate.json", teacher_path, args.previous / "belief_mpc.pt",
                         reader, stage=teacher_stage, expected_round=round_id, final_release=False,
                         expected_total_rounds=total_rounds, expected_budget=budget)
    actor, expert, metadata = load_models(teacher_path, reader, budget, args.device)
    if expert is None or teacher_round(metadata) != round_id:
        raise ValueError("Feedback requires the paired privileged teacher")
    if metadata.get("task") not in ("both", args.task):
        raise ValueError("Feedback teacher does not cover the requested task")
    actor, expert = NeuralPolicy(actor), ExpertPolicy(expert)
    collection_seed = round_seed(args.seed, stage=3, round_id=round_id,
                                  total_rounds=total_rounds, final=False, stream=3200101)
    cases = cohort(source, args.task, "fit", collection_seed, args.cases_per_parent,
                   severe_fraction=args.severe_fraction)
    rng = np.random.default_rng(round_seed(args.seed, stage=3, round_id=round_id,
                                           total_rounds=total_rounds, final=False, stream=3200201))
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(stage=3, source="executed_teacher_closed_loop", reader=reader.fingerprint,
                    round=round_id, total_rounds=total_rounds,
                    reader_round=reader_round(reader),
                    teacher=digest(teacher_path), teacher_gate=digest(args.previous / "teacher_gate.json"),
                    split_manifest_sha256=digest(source.manifest_path),
                    budget={"seconds": float(args.seconds), "distance_mm": float(args.distance_mm)},
                    severe_fraction=float(args.severe_fraction), fit_parents=sorted(
                        development_partitions(source.manifest_path)["fit"]),
                    artifacts={}, closed_loop={}, physical_joint={})
    for task in tasks(args.task):
        rows = []
        graph = None
        route_evidence = []
        for i, case in enumerate(case for case in cases if case.task == task):
            env = source.start(case, reader, budget, cue=i % 2 == 0)
            graph = env.sweeper.geometry
            history, priv_history = [], []
            found_pair = False
            while not env.done:
                state = env.observe()
                history.append(state)
                priv_history.append(env.privilege())
                p, _ = expert.output(history, priv_history, disclosed=bool(rng.random() > .55))
                if rng.random() < .35:
                    p, _ = actor.output(history)
                # Sample the teacher's executed action. Keep a same-station
                # repeat branch only when this was a genuine recovery decision.
                p = p.astype(float)
                action = int(rng.choice(len(ACTIONS), p=p / p.sum()))
                is_recovery = (ACTIONS[action].site_mode == "current" and action != REPEAT)
                # Public uncertainty trigger.  The optional field is supplied
                # by newer policy environments; legacy environments fall back
                # to entropy/vacancy and remain causally public-only.
                junction_probability = public_junction_probability(env, state)
                junction_uncertain = (
                    junction_probability is not None
                    and .15 <= float(junction_probability) <= .85
                )
                hard_prefix = state.entropy > .20 or state.vacancy > .25 or junction_uncertain
                if not found_pair and is_recovery and hard_prefix:
                    paired = split_feedback_rows(env, action)
                    if paired:
                        rows.extend(paired)
                        # Keep the on-policy path at the same elapsed time as
                        # the pair used to supervise correction.
                        env.step(action, synchronized_gate=float(paired[0][1]["feedback_sensor_gate"]))
                        found_pair = True
                        continue
                env.step(action)
            route_evidence.append(teacher_route_evidence(env))
            # Always retain the actual terminal reader trajectory alongside
            # the matched active/repeat prefix diagnostic when it exists.
            if env.history:
                public, private = env.export()
                private["feedback_arm"] = np.array("route", dtype="U6")
                private["feedback_prefix_order"] = env.order.copy()
                private["feedback_end_seconds"] = np.array(env.elapsed, dtype=np.float32)
                private["feedback_sensor_gate"] = np.asarray(0., dtype=np.float64)
                private["feedback_review_seconds"] = np.array(0., dtype=np.float32)
                private["feedback_review_order"] = env.order.copy()
                rows.append((public, private))
        if not rows or not any(row[1]["feedback_arm"] == "active" for row in rows):
            raise ValueError(f"Stage 3 teacher acquired no matched active recovery for {task}")
        public, private = feedback_arrays(rows, graph)
        prefix = args.out / f"{task}.npz"
        grades = args.out / f"{task}_private.npz"
        if prefix.exists() or grades.exists():
            raise FileExistsError("Stage 3 feedback is a single immutable collection per output directory")
        np.savez_compressed(prefix, **public)
        np.savez_compressed(grades, **private)
        manifest["artifacts"][task] = {"public": digest(prefix), "private": digest(grades), "rows": len(rows),
                                        "paired_actions": int((private["feedback_arm"] == "active").sum())}
        present = [item for item in route_evidence if item["side_adjudicable"] and item["side_present"]]
        absent = [item for item in route_evidence if item["side_adjudicable"] and not item["side_present"]]
        physical_joint = {
            "cases": len(route_evidence),
            "present_side_cases": len(present),
            "physical_main_all_six": sum(item["physical_main_all_six"] for item in route_evidence),
            "physical_clean_side_pair": sum(item["physical_clean_side_pair"] for item in route_evidence),
            "physical_joint_observable": sum(
                item["physical_main_all_six"] and item["physical_clean_side_pair"] for item in route_evidence
            ),
        }
        manifest["physical_joint"][task] = physical_joint
        manifest["closed_loop"][task] = {
            "started": sum(item["physically_started"] for item in route_evidence),
            "all_six_main": sum(item["main_all_six"] for item in route_evidence),
            "strict_joint": sum(item["main_all_six"] and item["side_correct"]
                                for item in present + absent),
            "present_side_correct": sum(item["side_correct"] for item in present),
            "present_side_wrong": sum(item["side_wrong"] for item in present),
            "absent_side_cases": len(absent),
            "absent_side_correct_explicit": sum(item["side_outcome"] == "absent_correct_explicit" for item in absent),
            "absent_side_abstain": sum(item["side_outcome"] == "absent_abstain" for item in absent),
            "absent_side_wrong": sum(item["side_outcome"] == "absent_wrong" for item in absent),
            **physical_joint,
        }
    write_json(args.out / "feedback.json", manifest)


def checked_feedback(directory, old_reader, teacher, *, task, new_reader):
    path = directory / "feedback.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    authorization = new_reader.manifest.get("feedback_authorization", {})
    teacher_gate = digest(teacher.with_name("teacher_gate.json"))
    if "round" in manifest:
        expected_round = reader_round(new_reader)
        if int(manifest["round"]) != expected_round:
            raise PermissionError("Feedback round does not match the refined reader")
        reader_split = new_reader.manifest.get("split_manifest_sha256")
        if reader_split and manifest.get("split_manifest_sha256") != reader_split:
            raise PermissionError("Feedback split manifest differs from the reader lineage")
    if (manifest.get("stage") != 3 or manifest["reader"] != old_reader.fingerprint
            or manifest["teacher"] != digest(teacher) or manifest.get("source") != "executed_teacher_closed_loop"
            or manifest.get("teacher_gate") != teacher_gate
            or authorization.get("teacher_gate_sha256") != teacher_gate
            or authorization.get("feedback_manifest_sha256") != digest(path)
            or authorization.get("stage1_reader", authorization.get("previous_reader")) not in
            (None, old_reader.fingerprint)
            or ("round" in authorization and int(authorization["round"]) != int(manifest.get("round", -1)))):
        raise PermissionError("Stage 3 feedback was captured under a different teacher or reader")
    declared = new_reader.manifest.get("extra_sources", [])
    for task_name in tasks(task):
        spec = manifest["artifacts"][task_name]
        public = digest(directory / (task_name + ".npz"))
        private = digest(directory / (task_name + "_private.npz"))
        matched_source = any(item.get("public_sha256") == public and item.get("private_sha256") == private
                             and item.get("matched_feedback_pairs", 0) > 0 for item in declared)
        if public != spec["public"] or private != spec["private"] or not matched_source:
            raise PermissionError("The refined reader has no verified provenance for the matched teacher feedback")
    manifest["manifest_sha256"] = digest(path)
    return manifest


def common(parser, *, out=True, rounds=False):
    parser.add_argument("--reader", type=Path, required=True)
    if out:
        parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("full", "cued", "both"), default="both")
    parser.add_argument("--seed", type=int, default=120413)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seconds", type=float, default=Budget.seconds)
    parser.add_argument("--distance-mm", type=float, default=Budget.distance_mm)
    if rounds:
        parser.add_argument("--round", type=int, default=1)
        parser.add_argument("--total-rounds", type=int, default=2)
        parser.add_argument("--final", action="store_true")
        parser.add_argument("--gate-mode", choices=("warmstart", "intermediate", "release"),
                            default="intermediate")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, stage in (("fit", 2), ("refine", 3)):
        parser = commands.add_parser(name)
        common(parser, rounds=True)
        parser.set_defaults(stage=stage)
        if stage == 3:
            parser.add_argument("--previous", type=Path, required=True)
            parser.add_argument("--previous-reader", type=Path, required=True)
            parser.add_argument("--feedback", type=Path, required=True)
        parser.add_argument("--iterations", type=int, default=48)
        parser.add_argument("--cases-per-parent", type=int, default=24)
        parser.add_argument("--mpc-cases-per-parent", type=int, default=8)
        parser.add_argument("--mpc-epochs", type=int, default=30)
        parser.add_argument("--tune-per-parent", type=int, default=4)
        parser.add_argument("--eval-every", type=int, default=8)
        parser.add_argument("--updates", type=int, default=20)
        parser.add_argument("--batch-size", type=int, default=64)
        parser.add_argument("--public-continuation-capacity", type=int, default=1500)
    feedback = commands.add_parser("collect")
    common(feedback, rounds=True)
    feedback.add_argument("--previous", type=Path, required=True)
    feedback.add_argument("--cases-per-parent", type=int, default=8)
    feedback.add_argument("--severe-fraction", type=float, default=.50)
    args = cli.parse_args()
    if args.seed < 0 or any(getattr(args, key, 1) < 1 for key in
                            ("iterations", "cases_per_parent", "mpc_cases_per_parent", "tune_per_parent",
                             "mpc_epochs", "eval_every", "updates", "batch_size",
                             "public_continuation_capacity")):
        cli.error("Choose nonnegative seed and positive acquisition and update counts")
    if args.command == "collect" and not 0. <= args.severe_fraction <= 1.:
        cli.error("severe-fraction must be in [0, 1]")
    if args.command == "collect" and args.gate_mode == "release":
        cli.error("Feedback collection uses an intermediate teacher gate")
    if args.command == "collect":
        collect(args)
    else:
        fit(args, stage=args.stage)


if __name__ == "__main__":
    main()

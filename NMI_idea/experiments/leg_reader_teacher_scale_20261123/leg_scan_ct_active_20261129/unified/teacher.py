"""Stage 2 teacher training and the single Stage 3 reader feedback cycle."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from .capture import development_partitions
from .policy_analysis import (Direct, FixedReview, digest, evaluate, export_probes, fit_mpc, gate, require_teacher_gate,
                              save_mpc, write_json)
from .policy_env import ACTIONS, REPEAT, Budget, SurfaceSource, JUNCTION_FILE, as_numpy
from .policy_learning import (Actor, Critic, ExpertPolicy, NeuralPolicy, PublicCritic, Replay, Teacher, checkpoint,
                              fit_teacher_batch, load_models, run_episode)
from .reader import load_frozen_reader


def tasks(task):
    return ("full", "cued") if task == "both" else (task,)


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
    reader = load_frozen_reader(args.reader, device=args.device, require_gate=True)
    if reader.manifest.get("stage") != (1 if stage == 2 else 3):
        raise PermissionError(f"Stage {stage} needs a frozen Stage {1 if stage == 2 else 3} reader")
    if stage == 3:
        old_reader = load_frozen_reader(args.previous_reader, device=args.device, require_gate=True)
        if old_reader.manifest.get("stage") != 1:
            raise PermissionError("The previous reader must be the Stage 1 release")
        expected = require_teacher_gate(args.previous / "teacher_gate.json", args.previous / "teacher.pt",
                                        args.previous / "belief_mpc.pt", old_reader, stage=2)
        if old_reader.fingerprint == reader.fingerprint or reader.manifest.get("resume_identity") != old_reader.fingerprint:
            raise ValueError("Stage 3 requires a newly fitted reader resumed from this exact Stage 1 release")
        feedback = checked_feedback(args.feedback, old_reader, args.previous / "teacher.pt",
                                    task=args.task, new_reader=reader)
        projected, teacher, old = load_models(args.previous / "teacher.pt", old_reader, budget, args.device)
        if teacher is None or old["stage"] != expected["stage"]:
            raise ValueError("Missing the paired Stage 2 privileged teacher")
        if old["task"] != "both" and old["task"] != args.task:
            raise ValueError("Stage 3 tasks must already be covered by Stage 2")
        projected.train()
        teacher.train()
    args.out.mkdir(parents=True, exist_ok=False)
    source = SurfaceSource()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, stage, 1591213])
    training_seed = args.seed + stage * 1_000_000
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
    mpc = fit_mpc(source, reader, reference_train, budget, seed=args.seed + 1, device=args.device, epochs=args.mpc_epochs)
    mpc_path = args.out / "belief_mpc.pt"
    save_mpc(mpc_path, mpc, reader, budget)
    value = Critic(*projected.dimensions).to(args.device)
    public_q = PublicCritic(*projected.dimensions).to(args.device)
    optimizers = (torch.optim.AdamW(projected.parameters(), lr=.0004),
                  torch.optim.AdamW(teacher.parameters(), lr=.0004),
                  torch.optim.AdamW(value.parameters(), lr=.0008),
                  torch.optim.AdamW(public_q.parameters(), lr=.0005))
    actor, expert = NeuralPolicy(projected), ExpertPolicy(teacher)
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
                       seed=args.seed, task=args.task)
            frozen, _, _ = load_models(path, reader, budget, args.device)
            checkpoints[iteration] = NeuralPolicy(frozen)
        if iteration == args.iterations:
            break
        progress = iteration / max(args.iterations - 1, 1)
        dropout = min(.6, (.25 if stage == 3 else 0.) + .60 * progress)
        cue_probability = 1. - .7 * progress
        kl_weight = (.25 if stage == 3 else .04) + (.25 if stage == 3 else .16) * progress
        count = len(train)
        start, stop = iteration * count // args.iterations, (iteration + 1) * count // args.iterations
        if start == stop:
            raise ValueError("At least one independent training episode is needed per teacher iteration")
        batch = []
        for case in train[start:stop]:
            public_mix = bool(stage == 3 or rng.random() < .5) and rng.random() < .65
            env = source.start(case, reader, budget, cue=rng.random() < cue_probability)
            trial = run_episode(env, actor, rng, source="teacher_online", expert=expert,
                                a2d_public_rollin=public_mix, privileged_dropout=dropout)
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
                a2d_weight=kl_weight, entropy_weight=.015 - .013 * progress, public_continuation=public_draw))
        if metrics:
            log.update({key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]})
        if (iteration + 1) % args.eval_every == 0 or iteration + 1 == args.iterations:
            evaluation = evaluate(source, reader, dev, dev_panel, budget, seed=args.seed)
            log["evaluation"] = {key: evaluation[key] for key in ("summaries", "comparisons")}
        curve.append(log)
        write_json(args.out / "learning_curves.json", curve)
    if not any(log["transitions"] for log in curve):
        raise ValueError("No physical teacher trajectories were executable")
    teacher_path = args.out / "teacher.pt"
    metadata = dict(stage=stage, iteration=args.iterations, seed=args.seed, task=args.task,
                    privilege="training only; deployed teacher is the public projection")
    if stage == 3:
        metadata.update(previous_reader=old_reader.fingerprint, feedback_hash=feedback["manifest_sha256"])
    checkpoint(teacher_path, projected, reader, budget, expert=teacher, **metadata)
    evaluation = evaluate(source, reader, dev, dev_panel, budget, seed=args.seed)
    write_json(args.out / "evaluation.json", evaluation)
    result = gate(evaluation, "teacher")
    if stage == 3:
        previous_actor, previous_teacher, _ = load_models(args.previous / "teacher.pt", old_reader, budget, args.device)
        strata = projection_audit(source, probes, budget, (old_reader, NeuralPolicy(previous_actor), ExpertPolicy(previous_teacher)),
                                  (reader, actor, expert))
        result["fixed_prefix_projection"] = strata
        result["reduced_projection_kl"] = len(strata) == 2 * len(tasks(args.task)) and all(row["reduced"] for row in strata)
        result["passed"] &= result["reduced_projection_kl"]
    result.update(stage=stage, evaluation_sha256=digest(args.out / "evaluation.json"),
                  artifacts=dict(teacher=digest(teacher_path), mpc=digest(mpc_path), reader=reader.fingerprint))
    write_json(args.out / "teacher_gate.json", result)
    probe_panel = [(f"stage{stage}_{step}", "teacher", policy) for step, policy in checkpoints.items()]
    export_probes(args.out / "policy_probes_fit.npz", source, reader, fit_probes, probe_panel, budget)
    export_probes(args.out / "policy_probes.npz", source, reader, probes, probe_panel, budget)
    write_json(args.out / "probe_traces_before.json",
               evaluate(source, reader, probes, {"teacher": checkpoints[0]}, budget, seed=args.seed))
    write_json(args.out / "probe_traces_after.json",
               evaluate(source, reader, probes, {"teacher": actor}, budget, seed=args.seed))
    print(f"Stage {stage} teacher gate: {result['passed']}; {args.out}", flush=True)


def projection_audit(source, cases, budget, previous, refined):
    grouped = {}
    for case in cases:
        for cue in (False, True):
            episode = source.start(case, refined[0], budget, cue=cue)
            prior, after, state_history, old_history = [], [], [], []
            while not episode.done:
                state = episode.observe()
                state_history.append(state)
                archived = episode.fork()
                archived.reader = previous[0]
                archived.clear_read()
                old_history.append(archived.observe())
                for branch, history, policy, values in (
                        (archived, old_history, previous, prior), (episode, state_history, refined, after)):
                    p, _ = policy[2].output(history, branch.privilege(), disclosed=True)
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
    source = SurfaceSource()
    reader = load_frozen_reader(args.reader, device=args.device, require_gate=True)
    teacher_path = args.previous / "teacher.pt"
    require_teacher_gate(args.previous / "teacher_gate.json", teacher_path, args.previous / "belief_mpc.pt", reader, stage=2)
    actor, expert, metadata = load_models(teacher_path, reader, budget, args.device)
    if expert is None or metadata["stage"] != 2:
        raise ValueError("Stage 3 feedback requires the gated Stage 2 teacher")
    actor, expert = NeuralPolicy(actor), ExpertPolicy(expert)
    cases = cohort(source, args.task, "fit", args.seed + 3200101, args.cases_per_parent, severe_fraction=.5)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(stage=3, source="executed_teacher_closed_loop", reader=reader.fingerprint,
                    teacher=digest(teacher_path), teacher_gate=digest(args.previous / "teacher_gate.json"),
                    artifacts={})
    for task in tasks(args.task):
        rows = []
        graph = None
        for i, case in enumerate(case for case in cases if case.task == task):
            env = source.start(case, reader, budget, cue=i % 2 == 0)
            graph = env.sweeper.geometry
            history = []
            found_pair = False
            while not env.done:
                state = env.observe()
                history.append(state)
                p, _ = expert.output(history, env.privilege(), disclosed=bool(rng.random() > .55))
                if rng.random() < .35:
                    p, _ = actor.output(history)
                # Sample the teacher's executed action. Keep a same-station
                # repeat branch only when this was a genuine recovery decision.
                p = p.astype(float)
                action = int(rng.choice(len(ACTIONS), p=p / p.sum()))
                is_recovery = (ACTIONS[action].site_mode == "current" and action != REPEAT)
                hard_prefix = state.entropy > .20 or state.vacancy > .25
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
    write_json(args.out / "feedback.json", manifest)


def checked_feedback(directory, old_reader, teacher, *, task, new_reader):
    path = directory / "feedback.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    authorization = new_reader.manifest.get("feedback_authorization", {})
    teacher_gate = digest(teacher.with_name("teacher_gate.json"))
    if (manifest.get("stage") != 3 or manifest["reader"] != old_reader.fingerprint
            or manifest["teacher"] != digest(teacher) or manifest.get("source") != "executed_teacher_closed_loop"
            or manifest.get("teacher_gate") != teacher_gate
            or authorization.get("teacher_gate_sha256") != teacher_gate
            or authorization.get("feedback_manifest_sha256") != digest(path)
            or authorization.get("stage1_reader") != old_reader.fingerprint):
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


def common(parser, *, out=True):
    parser.add_argument("--reader", type=Path, required=True)
    if out:
        parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("full", "cued", "both"), default="both")
    parser.add_argument("--seed", type=int, default=120413)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seconds", type=float, default=Budget.seconds)
    parser.add_argument("--distance-mm", type=float, default=Budget.distance_mm)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, stage in (("fit", 2), ("refine", 3)):
        parser = commands.add_parser(name)
        common(parser)
        parser.set_defaults(stage=stage)
        if stage == 3:
            parser.add_argument("--previous", type=Path, required=True)
            parser.add_argument("--previous-reader", type=Path, required=True)
            parser.add_argument("--feedback", type=Path, required=True)
        parser.add_argument("--iterations", type=int, default=24)
        parser.add_argument("--cases-per-parent", type=int, default=16)
        parser.add_argument("--mpc-cases-per-parent", type=int, default=8)
        parser.add_argument("--mpc-epochs", type=int, default=30)
        parser.add_argument("--tune-per-parent", type=int, default=4)
        parser.add_argument("--eval-every", type=int, default=6)
        parser.add_argument("--updates", type=int, default=12)
        parser.add_argument("--batch-size", type=int, default=48)
        parser.add_argument("--public-continuation-capacity", type=int, default=750)
    feedback = commands.add_parser("collect")
    common(feedback)
    feedback.add_argument("--previous", type=Path, required=True)
    feedback.add_argument("--cases-per-parent", type=int, default=8)
    args = cli.parse_args()
    if args.seed < 0 or any(getattr(args, key, 1) < 1 for key in
                            ("iterations", "cases_per_parent", "mpc_cases_per_parent", "tune_per_parent",
                             "mpc_epochs", "eval_every", "updates", "batch_size",
                             "public_continuation_capacity")):
        cli.error("Choose nonnegative seed and positive acquisition and update counts")
    if args.command == "collect":
        collect(args)
    else:
        fit(args, stage=args.stage)


if __name__ == "__main__":
    main()

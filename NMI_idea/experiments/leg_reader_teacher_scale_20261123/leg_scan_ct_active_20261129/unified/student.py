"""Stage 4 AAWR warm start and off-policy RLPD on freshly executed CT scans."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .capture import development_partitions
from .policy_analysis import Direct, FixedReview, digest, evaluate, export_probes, gate, load_mpc, require_teacher_gate, write_json
from .policy_env import Budget, SurfaceSource
from .policy_learning import (DEFAULT_EXPECTILE, Actor, Critic, NeuralPolicy, Replay, aawr_batch, checkpoint,
                              load_models, run_episode)
from .reader import load_frozen_reader
from .teacher import cohort, common, reader_release_ready, reader_round, teacher_round


def training_batch(teacher, online, rng, batch_size):
    """Mix true executed demonstrations and new student acquisitions 1:1."""
    if batch_size < 2 or batch_size % 2:
        raise ValueError("Mixed replay requires a positive even batch size")
    if teacher.keys.intersection(online.keys):
        raise ValueError("Offline and online acquisition tapes must be disjoint")
    half = batch_size // 2
    rows = teacher.sample(rng, half) + online.sample(rng, half)
    return [rows[i] for i in rng.permutation(len(rows))]


def optimize(actor, critics, targets, optimizers, samples, args, *, warm):
    return aawr_batch(actor, critics, targets, optimizers[0], optimizers[1], samples,
                      device=args.device, beta=args.aawr_beta, max_weight=args.max_weight, warm=warm,
                      expectile=args.expectile)


def fit(args):
    budget = Budget(args.seconds, args.distance_mm)
    reader = load_frozen_reader(args.reader, device=args.device, require_gate=True)
    has_round_contract = "round" in reader.manifest or "release_ready" in reader.manifest
    if has_round_contract:
        if not reader_release_ready(reader):
            raise PermissionError("Stage 4 requires a reader that passed the release gate")
    elif reader.manifest.get("stage") != 3:
        raise PermissionError("Stage 4 requires the final Stage 3 reader")
    teacher_path = args.teacher / "teacher.pt"
    mpc_path = args.teacher / "belief_mpc.pt"
    gate_path = args.teacher / "teacher_gate.json"
    release_round = reader_round(reader)
    require_teacher_gate(gate_path, teacher_path, mpc_path, reader, stage=3,
                         expected_round=release_round, final_release=True,
                         expected_total_rounds=reader.manifest.get("total_rounds"),
                         expected_budget=budget)
    frozen_actor, _, meta = load_models(teacher_path, reader, budget, args.device)
    if (meta["stage"] != 3
            or (has_round_contract and teacher_round(meta) != release_round)
            or (has_round_contract and not meta.get("final_release", False))):
        raise ValueError("Student training requires the Stage 3 projected teacher")
    if not (meta["task"] == "both" or args.task == meta["task"]):
        raise ValueError("A student can only train tasks covered by its frozen teacher")
    mpc = load_mpc(mpc_path, reader, budget, device=args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    teacher_policy = NeuralPolicy(frozen_actor)
    source = SurfaceSource()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 4201033])
    train_seed = args.seed + 4_000_000
    demonstrations = cohort(source, args.task, "fit", train_seed + 11, args.teacher_per_parent, severe_fraction=.4)
    interaction = cohort(source, args.task, "fit", train_seed + 22, args.online_per_parent, severe_fraction=.5)
    dev = cohort(source, args.task, "tune", train_seed + 33, args.tune_per_parent)
    probes = cohort(source, args.task, "tune", train_seed + 44, 1)
    fit_probes = cohort(source, args.task, "fit", train_seed + 55, 1)
    offline = Replay(source="teacher_frozen")
    for index, case in enumerate(demonstrations):
        env = source.start(case, reader, budget, cue=bool(index % 2))
        offline.append(run_episode(env, teacher_policy, rng, source="teacher_frozen"))
    online = Replay(source="student_physical_online", capacity=args.online_capacity)
    actor = Actor(*frozen_actor.dimensions).to(args.device)
    critics = nn.ModuleList(Critic(*frozen_actor.dimensions) for _ in range(2)).to(args.device)
    targets = deepcopy(critics).eval().requires_grad_(False)
    optimizers = torch.optim.AdamW(actor.parameters(), lr=.00035), [
        torch.optim.AdamW(critic.parameters(), lr=.0007) for critic in critics]
    student = NeuralPolicy(actor)
    teacher_hash = digest(teacher_path)
    mpc_hash = digest(mpc_path)
    fit_parents = development_partitions(source.manifest_path)["fit"]
    pinned = dict(stage=4, task=args.task, round=release_round,
                  teacher_hash=teacher_hash, mpc_hash=mpc_hash,
                  teacher_gate=digest(gate_path), seed=args.seed, fit_parents=fit_parents)
    checkpoints = []
    curve = []
    path = args.out / "student_initial.pt"
    checkpoint(path, actor, reader, budget, iteration=0, phase="initial", **pinned)
    initial, _, _ = load_models(path, reader, budget, args.device)
    checkpoints.append(("initial", "student", NeuralPolicy(initial)))
    for update in range(args.warm_updates):
        metrics = optimize(actor, critics, targets, optimizers, offline.sample(rng, args.batch_size), args, warm=True)
        if (update + 1) % args.eval_every == 0 or update + 1 == args.warm_updates:
            curve.append(dict(phase="warm", update=update + 1, teacher_samples=args.batch_size, online_samples=0, **metrics))
    path = args.out / "student_warm.pt"
    checkpoint(path, actor, reader, budget, iteration=0, phase="warm", **pinned)
    warm, _, _ = load_models(path, reader, budget, args.device)
    checkpoints.append(("warm", "student", NeuralPolicy(warm)))
    panel = dict(direct=Direct(), fixed_review=FixedReview(), belief_mpc=mpc, teacher=teacher_policy, student=student)
    teacher_probe_weights = {}
    previous_probe_weights = {}
    last_shapes = set()
    updates = 0
    for iteration in range(args.iterations):
        progress = iteration / max(args.iterations - 1, 1)
        p_cue = 1. - .7 * progress
        count = len(interaction)
        start, stop = iteration * count // args.iterations, (iteration + 1) * count // args.iterations
        if start == stop:
            raise ValueError("Every online iteration needs independent CT acquisition cases")
        fresh = []
        for case in interaction[start:stop]:
            env = source.start(case, reader, budget, cue=bool(rng.random() < p_cue))
            realized = run_episode(env, student, rng, source="student_physical_online")
            fresh.append(realized)
            online.append(realized)
            last_shapes.add((case.parent, case.shape))
        metrics = []
        for _ in range(args.updates):
            if not online.episodes:
                break
            rows = training_batch(offline, online, rng, args.batch_size)
            metrics.append(optimize(actor, critics, targets, optimizers, rows, args, warm=False))
            updates += 1
        log = dict(phase="online", iteration=iteration + 1, p_cue=p_cue, updates=updates,
                   fresh_episodes=len(fresh), actual_executed_transitions=sum(len(item.steps) for item in fresh),
                   teacher_samples=args.batch_size // 2 if metrics else 0,
                   online_samples=args.batch_size // 2 if metrics else 0, total_online_tapes=len(online.keys),
                   total_online_shapes=len(last_shapes), unique_teacher_tapes=len(offline.keys),
                   received_cues=sum(item.result["has_cue"] for item in fresh),
                   elapsed_s=float(np.mean([item.result["elapsed_s"] for item in fresh])),
                   distance_mm=float(np.mean([item.result["distance_mm"] for item in fresh])),
                   base_return=float(np.mean([item.result["base_return"] for item in fresh])),
                   shaped_return=float(np.mean([item.result["shaped_return"] for item in fresh])))
        if metrics:
            log.update({key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]})
        if (iteration + 1) % args.eval_every == 0 or iteration + 1 == args.iterations:
            report = evaluate(source, reader, dev, panel, budget, seed=args.seed)
            log["evaluation"] = {key: report[key] for key in ("summaries", "comparisons")}
            # Every checkpoint uses the same executed fixed-review prefixes.
            diagnostics = export_probes(args.out / "latest_fixed_probe.npz", source, reader, probes,
                                        [("reference", "teacher", teacher_policy), ("latest", "student", student)], budget)
            log.update(probe_diagnostics(diagnostics, teacher_probe_weights, previous_probe_weights))
        curve.append(log)
        write_json(args.out / "learning_curves.json", curve)
        if iteration + 1 in (max(1, args.iterations // 2), args.iterations):
            name = f"stage4_{iteration + 1:04}"
            path = args.out / f"student_{name}.pt"
            checkpoint(path, actor, reader, budget, iteration=iteration + 1, phase="online", **pinned)
            frozen, _, _ = load_models(path, reader, budget, args.device)
            checkpoints.append((name, "student", NeuralPolicy(frozen)))
    if updates == 0:
        raise ValueError("No real online transitions reached RLPD")
    evaluation = evaluate(source, reader, dev, panel, budget, seed=args.seed)
    write_json(args.out / "evaluation.json", evaluation)
    path = args.out / "student.pt"
    checkpoint(path, actor, reader, budget, iteration=args.iterations, phase="online",
               offline_tapes=len(offline.keys), fresh_tapes=len(online.keys), updates=updates, **pinned)
    result = gate(evaluation, "student", comparators=("belief_mpc",))
    result.update(stage=4, source="tune_development", fit_parents=fit_parents,
                  artifacts=dict(student=digest(path), reader=reader.fingerprint, teacher=teacher_hash, mpc=mpc_hash,
                                 teacher_gate=digest(gate_path), evaluation=digest(args.out / "evaluation.json")))
    write_json(args.out / "student_gate.json", result)
    probe_panel = [("stage3_final", "teacher", teacher_policy), *checkpoints]
    export_probes(args.out / "policy_probes_fit.npz", source, reader, fit_probes, probe_panel, budget)
    export_probes(args.out / "policy_probes.npz", source, reader, probes, probe_panel, budget)
    write_json(args.out / "probe_traces_before.json",
               evaluate(source, reader, probes, {"student": NeuralPolicy(warm)}, budget, seed=args.seed))
    write_json(args.out / "probe_traces_after.json",
               evaluate(source, reader, probes, {"student": student}, budget, seed=args.seed))
    print(f"Stage 4 development gate: {result['passed']}; {args.out}", flush=True)


def probe_diagnostics(records, reference, previous):
    distances, changes = [], []
    for i in np.flatnonzero(records["policy"] == "teacher"):
        key = str(records["state_id"][i])
        reference[key] = records["probabilities"][i]
    for i in np.flatnonzero(records["policy"] == "student"):
        key = str(records["state_id"][i])
        p, q = records["probabilities"][i], reference[key]
        positive = p > 0.
        distances.append(float(np.sum(p[positive] * (np.log(p[positive]) - np.log(np.maximum(q[positive], 1.e-12))))))
        action = int(records["action"][i])
        if key in previous:
            changes.append(action != previous[key])
        previous[key] = action
    return dict(probe_kl_to_teacher=float(np.mean(distances)), probe_greedy_action_change_rate=float(np.mean(changes)) if changes else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    common(cli)
    cli.add_argument("--teacher", type=Path, required=True)
    cli.add_argument("--teacher-per-parent", type=int, default=16)
    cli.add_argument("--online-per-parent", type=int, default=32)
    cli.add_argument("--online-capacity", type=int, default=750)
    cli.add_argument("--tune-per-parent", type=int, default=4)
    cli.add_argument("--warm-updates", type=int, default=240)
    cli.add_argument("--iterations", type=int, default=24)
    cli.add_argument("--updates", type=int, default=20)
    cli.add_argument("--eval-every", type=int, default=6)
    cli.add_argument("--batch-size", type=int, default=48)
    cli.add_argument("--aawr-beta", type=float, default=.35)
    cli.add_argument("--max-weight", type=float, default=20.)
    cli.add_argument("--expectile", type=float, default=DEFAULT_EXPECTILE)
    args = cli.parse_args()
    if (args.seed < 0 or any(getattr(args, key) < 1 for key in ("teacher_per_parent", "online_per_parent", "online_capacity",
            "tune_per_parent", "warm_updates", "iterations", "updates", "eval_every"))
            or args.batch_size < 2 or args.batch_size % 2 or not np.isfinite([args.aawr_beta, args.max_weight]).all()
            or args.aawr_beta <= 0 or args.max_weight < 1 or not np.isfinite(args.expectile)
            or not 0. < args.expectile < 1.):
        cli.error("Use positive counts, an even batch size, a positive AAWR temperature, an expectile in (0, 1), and max weight of at least 1")
    fit(args)


if __name__ == "__main__":
    main()

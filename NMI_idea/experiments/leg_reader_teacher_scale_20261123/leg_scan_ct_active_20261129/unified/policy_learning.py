"""Independent public actors, privileged history-state critics, A2D and AAWR."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .policy_env import ACTIONS, ACTION_VECTORS, MAX_STEPS, PRIV_DIM, STOP, action_contract

ACTION_COUNT = len(ACTIONS)
WIDTH = 96
DEFAULT_EXPECTILE = .7
ADVANTAGE_STD_FLOOR = .25


def tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def array(value):
    return value.detach().cpu().numpy()


def masked_logits(logits, legal):
    return logits.masked_fill(~legal, -1.e9)


class HistoryEncoder(nn.Module):
    def __init__(self, common_dim, token_dim, width=WIDTH):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(common_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.token = nn.Sequential(nn.Linear(token_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.history = nn.GRU(2 * width, width, batch_first=True)
        self.out = nn.LayerNorm(width)

    def forward(self, common, hypothesis, represented):
        base = self.common(common)
        n, times, width = base.shape
        tokens = self.token(hypothesis).flatten(0, 1)
        mask = represented.flatten(0, 1).clone()
        mask[~mask.any(-1), 0] = True
        context, _ = self.attention(base.reshape(n * times, 1, width), tokens, tokens,
                                    key_padding_mask=~mask, need_weights=False)
        steps = torch.cat((base, context.reshape(n, times, width)), -1)
        output, _ = self.history(steps)
        return self.out(output)


class Actor(nn.Module):
    def __init__(self, common_dim, token_dim, width=WIDTH):
        super().__init__()
        self.history = HistoryEncoder(common_dim, token_dim, width)
        self.policy = nn.Linear(width, ACTION_COUNT)
        self.dimensions = (common_dim, token_dim, width)

    def forward(self, common, hypothesis, represented):
        latent = self.history(common, hypothesis, represented)
        return self.policy(latent), latent


class Teacher(nn.Module):
    def __init__(self, common_dim, token_dim, width=WIDTH):
        super().__init__()
        self.history = HistoryEncoder(common_dim, token_dim, width)
        self.public = nn.Linear(width, ACTION_COUNT)
        self.expert = nn.Sequential(nn.Linear(width + PRIV_DIM + 1, width), nn.LayerNorm(width),
                                    nn.SiLU(), nn.Linear(width, ACTION_COUNT))

    def forward(self, common, hypothesis, represented, privilege, disclosed):
        latent = self.history(common, hypothesis, represented)
        disclosed = disclosed.to(latent.dtype).unsqueeze(-1)
        residual = self.expert(torch.cat((latent, privilege * disclosed, disclosed), -1))
        return self.public(latent) + disclosed * residual, latent


class Critic(nn.Module):
    """An independent history-state critic. Each ensemble member owns a GRU."""

    def __init__(self, common_dim, token_dim, width=WIDTH):
        super().__init__()
        self.history = HistoryEncoder(common_dim, token_dim, width)
        self.values = nn.Sequential(nn.Linear(width + PRIV_DIM, width), nn.LayerNorm(width),
                                    nn.SiLU(), nn.Linear(width, ACTION_COUNT))
        self.v = nn.Sequential(nn.Linear(width + PRIV_DIM, width), nn.LayerNorm(width),
                               nn.SiLU(), nn.Linear(width, 1))

    def forward(self, common, hypothesis, represented, privilege):
        history = self.history(common, hypothesis, represented)
        features = torch.cat((history, privilege), -1)
        return self.values(features), self.v(features).squeeze(-1)


class PublicCritic(nn.Module):
    """A public-history Q/V model with no privileged input or parameters."""

    def __init__(self, common_dim, token_dim, width=WIDTH):
        super().__init__()
        self.history = HistoryEncoder(common_dim, token_dim, width)
        self.values = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                    nn.SiLU(), nn.Linear(width, ACTION_COUNT))
        self.v = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                               nn.SiLU(), nn.Linear(width, 1))
        self.dimensions = (common_dim, token_dim, width)

    def forward(self, common, hypothesis, represented):
        history = self.history(common, hypothesis, represented)
        return self.values(history), self.v(history).squeeze(-1)


# A descriptive alias keeps call sites readable when the model is used only as
# the public continuation Q estimator.
PublicQ = PublicCritic


@dataclass
class Step:
    observation: object
    privilege: np.ndarray
    action: int
    reward: object
    log_probability: float
    teacher_decision: bool
    disclosed: bool
    public_continuation: bool = False
    oracle_guided: bool = False


@dataclass
class Episode:
    steps: list[Step]
    result: dict
    source: str

    def __post_init__(self):
        if not self.source:
            raise ValueError("A replay episode requires an acquisition source")

    def returns(self):
        future = 0.
        values = []
        for step in reversed(self.steps):
            future = step.reward.total + step.reward.discount * future
            values.append(future)
        return list(reversed(values))


def state_tensors(states, device):
    values = [tensor(np.stack([getattr(state, field) for state in states]), device)[None]
              for field in ("common", "hypotheses")]
    represented = torch.as_tensor(np.stack([state.represented for state in states])[None],
                                  dtype=torch.bool, device=device)
    return (*values, represented)


class NeuralPolicy:
    """Deployment entry point requiring only publicly acquired history."""

    def __init__(self, actor):
        self.actor = actor
        self.device = next(actor.parameters()).device

    @torch.no_grad()
    def output(self, history):
        state = history[-1]
        raw, latent = self.actor(*state_tensors(history, self.device))
        legal = torch.as_tensor(state.legal, device=self.device)
        logits = masked_logits(raw[0, -1], legal)
        return array(logits.softmax(-1)), array(latent[0, -1])

    def choose(self, history):
        return int(np.argmax(self.output(history)[0]))


class ExpertPolicy:
    """Training-only policy. Privilege is never passed to NeuralPolicy."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def output(self, history, privilege, disclosed):
        flags = torch.full((1, len(history)), disclosed, device=self.device, dtype=torch.bool)
        if isinstance(privilege, (list, tuple)):
            privileged = np.stack(privilege, axis=0)[None].astype(np.float32)
        elif np.asarray(privilege).ndim == 2:
            privileged = np.asarray(privilege, dtype=np.float32)[None]
        else:
            privileged = np.zeros((1, len(history), PRIV_DIM), dtype=np.float32)
            privileged[0, -1] = privilege
        logits, latent = self.model(*state_tensors(history, self.device), tensor(privileged, self.device), flags)
        legal = torch.as_tensor(history[-1].legal, device=self.device)
        probability = masked_logits(logits[0, -1], legal).softmax(-1)
        return array(probability), array(latent[0, -1])


def privileged_active_action(env, state):
    """Training-only 100%-legal active-search guide over the 17 public actions.

    Never teleports or bypasses contact physics.  Used only to warm-start the
    privileged Teacher in early Stage 2 iterations before A2D distillation.
    """
    from .policy_env import ADVANCE, COMPRESS, PACKETS, REPEAT

    plans = env.plans()
    at = env.location
    priv = env.privilege()
    # Unpack appended station-local geometric offsets (last 8 entries of PRIV_DIM=36).
    main_dh, main_sin, main_cos, has_main, has_side, junc_dh, junc_sin, junc_cos = priv[-8:]
    visited = {tuple(np.round(entry["material"], 1)) for entry in env.physical_log if entry["station"] == at}
    compressed_here = any(entry["station"] == at and entry["action"] == "compress" for entry in env.physical_log)
    packets_here = int(np.count_nonzero(env.order[at]))
    h_cur, az_cur, _ = env.material

    def pick_best_physical(*, want_side=False, target_dh_mm=0., target_daz_deg=0.):
        best_act, best_key = None, None
        # On 6.5 mm cued corridors, avoid axial jumps (±6/±18 mm) and large
        # elevation tilts (±8°/±12°) that shift y past adjacent stations and
        # break the contiguous 0 < gap <= 12 mm prefix ordering.
        candidates = (4, 5) if env.case.task == "cued" else range(4, 14)
        for idx in candidates:  # window, trace, tilt (all legal current-site moves)
            plan = plans[idx]
            if plan is None:
                continue
            mat_key = tuple(np.round(plan.material, 1))
            if mat_key in visited:
                continue
            raw = env.engine.frame(plan.contact)
            if want_side:
                is_s = (raw.label == env.side) & (~raw.shadow)
                near = np.linalg.norm(raw.points - env.junction, axis=1) < 24. if len(raw.points) else np.zeros(0, bool)
                hit = int((is_s & near).any())
                # Prefer actions that both hit the side junction cleanly and move closer axially/angularly.
                dh_after = (env.heights[at] + target_dh_mm) - plan.material[0]
                az_after = ((az_cur + target_daz_deg) - plan.material[1] + 180.) % 360. - 180.
                dist = (dh_after / 18.) ** 2 + (az_after / 18.) ** 2
                key = (hit, -dist)
            else:
                is_m = (raw.label == env.target) & (~raw.shadow)
                hit = int(is_m.any())
                lat_pen = float(np.abs(raw.local[is_m, 0]).min()) / 25. if hit else 2.0
                if env.case.task == "cued" and hit:
                    # Keep the beam's target echo aligned with the station's nominal y.
                    nominal_y = float(env.public["site_center_neutral"][at, 1])
                    y_drift = float(np.abs(raw.points[is_m, 1] - nominal_y).min())
                    in_order = int(y_drift <= 4.5)
                    key = (hit, in_order, -y_drift / 6.5, -lat_pen)
                else:
                    dh_after = (h_cur + target_dh_mm) - plan.material[0]
                    az_after = ((az_cur + target_daz_deg) - plan.material[1] + 180.) % 360. - 180.
                    dist = (dh_after / 18.) ** 2 + (az_after / 16.) ** 2
                    key = (hit, -lat_pen, -dist)
            if best_key is None or key > best_key:
                best_key, best_act = key, idx
        return best_act

    # 1. If current station lacks a clean main pair, steer toward the main vessel.
    if has_main < .5 and packets_here < PACKETS:
        daz_deg = float(np.rad2deg(np.arctan2(main_sin, main_cos)))
        choice = pick_best_physical(want_side=False, target_dh_mm=float(main_dh) * 40., target_daz_deg=daz_deg)
        if choice is not None:
            return choice

    # 2. At query_site on full-leg tasks, actively seek the side junction or
    #    acquire a second distinct view to verify structural absence.
    if env.case.task == "full" and env.side_enabled and at == env.query_site and packets_here < PACKETS:
        if env.side_present and has_side < .5:
            jdaz_deg = float(np.rad2deg(np.arctan2(junc_sin, junc_cos)))
            choice = pick_best_physical(want_side=True, target_dh_mm=float(junc_dh) * 40., target_daz_deg=jdaz_deg)
            if choice is not None:
                return choice
        elif not env.side_present and packets_here < 2:
            for idx in (10, 11, 5, 4):  # trace ±18 mm, window ±9°
                if plans[idx] is not None and tuple(np.round(plans[idx].material, 1)) not in visited:
                    return idx

    # 3. If clean main exists physically but reader is still unsure, run zero-drift
    #    compression/repeat first (preserving ordered prefix on 6.5 mm cued
    #    corridors), and only tilt/window if still unresolved.
    dec = env.reader.decision(env.prediction())
    main_accepted = bool(dec["accepted"][0, at, 0].item())
    main_prob = float(dec["probability"][0, at, 0].item())
    repeated_here = any(entry["station"] == at and entry["action"] == "repeat" for entry in env.physical_log)
    if has_main >= .5 and (not main_accepted or (env.case.task == "full" and main_prob < .80)) and packets_here < min(PACKETS, 3):
        if env.case.task == "cued":
            if not repeated_here and plans[REPEAT] is not None:
                return REPEAT
        else:
            if not compressed_here and plans[COMPRESS] is not None:
                return COMPRESS
            for idx in (5, 4, 12, 13):
                if plans[idx] is not None and tuple(np.round(plans[idx].material, 1)) not in visited:
                    return idx

    # 4. Otherwise advance down the leg, or stop when all six stations are covered.
    if plans[ADVANCE] is not None:
        return ADVANCE
    return STOP


def run_episode(env, actor, rng, *, source, expert=None, a2d_public_rollin=False,
                privileged_dropout=0., stochastic=True, oracle_guide=False):
    history, priv_history, steps = [], [], []
    # A single privileged intervention can seed a post-intervention public
    # continuation. Other teacher episodes train the full teacher.
    intervention = min(MAX_STEPS - 1, int(rng.geometric(.25)) - 1) if a2d_public_rollin else -1
    intervention_seen = False
    while not env.done:
        state = env.observe()
        privilege = env.privilege()
        history.append(state)
        priv_history.append(privilege)
        teacher_decision = expert is not None and (not a2d_public_rollin or len(steps) == intervention)
        disclosed = bool(teacher_decision and (oracle_guide or rng.random() >= privileged_dropout))
        # Only steps strictly after the privileged intervention are public
        # continuations.  Their future return therefore contains no hidden
        # intervention, making the public Q/V replay portable and supported.
        public_continuation = bool(a2d_public_rollin and intervention_seen and not teacher_decision)
        guided = False
        if teacher_decision:
            intervention_seen = True
            probabilities, _ = expert.output(history, priv_history, disclosed)
            if oracle_guide and state.legal[privileged_active_action(env, state)]:
                action = int(privileged_active_action(env, state))
                guided = True
            else:
                probabilities = probabilities.astype(np.float64)
                probabilities /= probabilities.sum()
                action = int(rng.choice(ACTION_COUNT, p=probabilities)) if stochastic else int(np.argmax(probabilities))
        else:
            probabilities, _ = actor.output(history)
            probabilities = probabilities.astype(np.float64)
            probabilities /= probabilities.sum()
            action = int(rng.choice(ACTION_COUNT, p=probabilities)) if stochastic else int(np.argmax(probabilities))
        prob_a = float(probabilities[action]) if not guided else float(max(probabilities[action], 1.e-6))
        reward = env.step(action)
        steps.append(Step(state, privilege, action, reward, math.log(max(prob_a, 1.e-12)),
                          teacher_decision, disclosed, public_continuation, guided))
    result = env.state_record()
    result["base_return"] = float(sum(step.reward.base for step in steps))
    result["shaped_return"] = float(sum(step.reward.total for step in steps))
    result["discounted_shaped_return"] = float(Episode(steps, result, source).returns()[0] if steps else 0.)
    return Episode(steps, result, source)


class Replay:
    def __init__(self, episodes=(), *, source, capacity=None, step_filter=None):
        self.source = source
        self.capacity = capacity
        self.step_filter = step_filter
        self.episodes = []
        self.keys = set()
        for episode in episodes:
            self.append(episode)

    def eligible_indices(self, episode):
        if self.step_filter is None:
            return list(range(len(episode.steps)))
        return [index for index, step in enumerate(episode.steps) if self.step_filter(step)]

    @property
    def transition_count(self):
        return sum(len(self.eligible_indices(episode)) for episode in self.episodes)

    def append(self, episode):
        if episode.source != self.source:
            raise ValueError(f"{self.source} replay cannot use {episode.source} transitions")
        key = episode.result["case_key"]
        if key in self.keys:
            raise ValueError("An acquisition tape was reused in the replay bank")
        self.keys.add(key)
        if episode.steps and (self.step_filter is None or self.eligible_indices(episode)):
            self.episodes.append(episode)
            if self.capacity is not None and len(self.episodes) > self.capacity:
                self.episodes.pop(0)

    def sample(self, rng, n):
        eligible = [self.eligible_indices(episode) for episode in self.episodes]
        counts = np.asarray([len(indices) for indices in eligible], dtype=int)
        if not len(counts):
            raise ValueError(f"Empty {self.source} replay after attempted acquisitions")
        episodes = rng.choice(len(counts), n, p=counts / counts.sum())
        return [(self.episodes[i], int(eligible[i][rng.integers(counts[i])])) for i in episodes]


def pack(transitions, device):
    n = len(transitions)
    length = max(len(episode.steps) for episode, _ in transitions)
    first = transitions[0][0].steps[0].observation
    common = np.zeros((n, length, *first.common.shape), np.float32)
    hypothesis = np.zeros((n, length, *first.hypotheses.shape), np.float32)
    represented = np.zeros((n, length, *first.represented.shape), bool)
    legal = np.zeros((n, length, ACTION_COUNT), bool)
    legal[..., STOP] = True
    privilege = np.zeros((n, length, PRIV_DIM), np.float32)
    disclosed = np.zeros((n, length), bool)
    actions, rewards, discount, terminal, old, teacher, future, selection, oracle = ([] for _ in range(9))
    for row, (episode, step_index) in enumerate(transitions):
        for time, step in enumerate(episode.steps[:step_index + 2]):
            observation = step.observation
            common[row, time] = observation.common
            hypothesis[row, time] = observation.hypotheses
            represented[row, time] = observation.represented
            legal[row, time] = observation.legal
            privilege[row, time] = step.privilege
            disclosed[row, time] = step.disclosed
        step = episode.steps[step_index]
        actions.append(step.action)
        rewards.append(step.reward.total)
        discount.append(step.reward.discount)
        terminal.append(step_index + 1 == len(episode.steps))
        old.append(step.log_probability)
        teacher.append(step.teacher_decision)
        future.append(episode.returns()[step_index])
        selection.append(step_index)
        oracle.append(getattr(step, "oracle_guided", False))
    inputs = tensor(common, device), tensor(hypothesis, device), torch.tensor(represented, device=device)
    return (inputs, torch.tensor(legal, device=device), tensor(privilege, device), torch.tensor(disclosed, device=device),
            torch.tensor(actions, device=device), tensor(rewards, device), tensor(discount, device),
            torch.tensor(terminal, device=device), tensor(old, device), torch.tensor(teacher, device=device),
            tensor(future, device), torch.arange(n, device=device), torch.tensor(selection, device=device),
            torch.tensor(oracle, device=device))


def kl_divergence(first, second):
    log_first, log_second = first.log_softmax(-1), second.log_softmax(-1)
    return (log_first.exp() * (log_first - log_second)).sum(-1)


def expectile_loss(value, target, expectile=DEFAULT_EXPECTILE):
    """IQL expectile regression, with a detached target supplied by callers."""
    error = target - value
    weight = torch.where(error >= 0., expectile, 1. - expectile)
    return (weight * error.square()).mean()


def conservative_executed_q(q_ensemble, actions):
    """Conservative ensemble Q restricted to the executed action per row."""
    if q_ensemble.ndim != 3:
        raise ValueError("q_ensemble must have shape [ensemble, batch, action]")
    gather_index = actions[None, :, None].expand(q_ensemble.shape[0], -1, 1)
    selected = q_ensemble.gather(-1, gather_index).squeeze(-1)
    return selected.amin(0)


def smdp_bootstrap_target(reward, gamma, terminal, next_v):
    """Semi-MDP target using the logged duration discount and terminal mask."""
    terminal = terminal.bool()
    # torch.where avoids 0 * inf/NaN contaminating a terminal target.
    return torch.where(terminal, reward, reward + gamma * next_v)


def clip_step(loss, optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 2.)
    optimizer.step()


def fit_teacher_batch(projected, expert, critic, projected_q, optimizers, records, *, device,
                      a2d_weight, entropy_weight, public_continuation=None):
    inputs, legal, privilege, disclosed, actions, _, _, _, old, expert_mask, future, rows, times, oracle_mask = pack(records, device)
    opt_public, opt_teacher, opt_v, opt_public_q = optimizers
    advantage_critic = critic(*inputs, privilege)[1][rows, times]
    clip_step(F.smooth_l1_loss(advantage_critic, future), opt_v, critic)
    advantage = future - advantage_critic.detach()
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(ADVANTAGE_STD_FLOOR)
    teach, _ = expert(*inputs, privilege, disclosed)
    teach = masked_logits(teach[rows, times], legal[rows, times])
    public, _ = projected(*inputs)
    public = masked_logits(public[rows, times], legal[rows, times])
    teach_kl = kl_divergence(teach, public.detach())
    distill = kl_divergence(teach.detach(), public)
    batch = torch.arange(len(rows), device=device)

    # PPO on self-generated expert steps + supervised imitation on early
    # privileged-explorer warm-start steps (strictly legal public actions).
    guided = expert_mask.bool() & oracle_mask.bool()
    active = expert_mask.bool() & ~guided
    if active.any():
        expert_distribution = torch.distributions.Categorical(logits=teach[active])
        ratio = torch.exp(expert_distribution.log_prob(actions[active]) - old[active])
        expert_advantage = advantage[active]
        actor_loss = -torch.min(ratio * expert_advantage,
                                ratio.clamp(.8, 1.2) * expert_advantage).mean()
        teacher_entropy = expert_distribution.entropy().mean()
    else:
        actor_loss = teach.sum() * 0.
        teacher_entropy = teach.sum() * 0.
    if guided.any():
        guide_nll = F.cross_entropy(teach[guided], actions[guided])
        actor_loss = actor_loss + 1.25 * guide_nll

    # Public continuation Q/V is trained only on executed public actions.  The
    # V head is action-independent and has no privileged input.
    a2d_loss = teach.sum() * 0.
    public_q_loss = teach.sum() * 0.
    public_v_loss = teach.sum() * 0.
    public_advantage = teach.sum() * 0.
    public_advantage_std = teach.sum() * 0.
    public_behavior_ratio = teach.sum() * 0.
    if public_continuation:
        public_batch = pack(public_continuation, device)
        p_inputs, p_legal, p_privilege, p_disclosed, p_actions, _, _, _, p_old, _, p_future, p_rows, p_times, _ = public_batch
        p_q_all, p_v_all = projected_q(*p_inputs)
        p_q = p_q_all[p_rows, p_times]
        p_v = p_v_all[p_rows, p_times]
        p_selected = p_q.gather(-1, p_actions[:, None]).squeeze(-1)
        public_q_loss = F.smooth_l1_loss(p_selected, p_future)
        public_v_loss = F.smooth_l1_loss(p_v, p_future)
        clip_step(public_q_loss + public_v_loss, opt_public_q, projected_q)

        # Detached normalized public advantages make the teacher improvement
        # estimate portable across stale replay entries.  Every estimate is
        # supported by a logged public action and its behavior probability.
        public_advantage = p_selected.detach() - p_v.detach()
        public_advantage = public_advantage - public_advantage.mean()
        public_advantage_std = public_advantage.std(unbiased=False).clamp_min(ADVANTAGE_STD_FLOOR)
        public_advantage = public_advantage / public_advantage_std
        # Public behavior remains undisclosed, but the privileged teacher is
        # evaluated counterfactually with its current-step disclosure so its
        # improvement estimate can use the expert residual.  The public Q/V
        # model above still receives no privilege.
        p_teacher_disclosed = torch.ones_like(p_disclosed, dtype=torch.bool)
        p_teacher_all, _ = expert(*p_inputs, p_privilege, p_teacher_disclosed)
        p_teacher = masked_logits(p_teacher_all[p_rows, p_times], p_legal[p_rows, p_times])
        p_log_probability = p_teacher.log_softmax(-1).gather(-1, p_actions[:, None]).squeeze(-1)
        public_behavior_ratio = torch.exp((p_log_probability - p_old).clamp(-20., 20.))
        # Sign-aware clipped importance weighting prevents stale public replay
        # from becoming an unsupported optimistic all-action estimate.
        importance = public_behavior_ratio * public_advantage.detach()
        clipped_importance = public_behavior_ratio.clamp(.8, 1.2) * public_advantage.detach()
        a2d_loss = -torch.minimum(importance, clipped_importance).mean()

    teacher_loss = actor_loss + a2d_weight * (teach_kl.mean() + a2d_loss) - entropy_weight * teacher_entropy
    clip_step(teacher_loss, opt_teacher, expert)
    log_public = public.log_softmax(-1)
    actor_public = ~expert_mask.bool()
    projected_loss = distill.mean()
    if guided.any():
        projected_loss = projected_loss + .40 * F.cross_entropy(public[guided], actions[guided])
    if actor_public.any():
        projected_loss -= (advantage[actor_public] * log_public[batch[actor_public], actions[actor_public]]).mean() * .25
    clip_step(projected_loss, opt_public, projected)
    explained = 1. - (future - advantage_critic.detach()).var(unbiased=False) / future.var(unbiased=False).clamp_min(1.e-6)
    return dict(teacher_objective=float(teacher_loss.detach()), teacher_projection_kl=float(teach_kl.mean().detach()),
                projected_loss=float(projected_loss.detach()), teacher_entropy=float(teacher_entropy.detach()),
                critic_explained_variance=float(explained.detach()), public_continuation_objective=float(a2d_loss.detach()),
                public_continuation_q_loss=float(public_q_loss.detach()),
                public_continuation_v_loss=float(public_v_loss.detach()),
                public_continuation_advantage_mean=float(public_advantage.mean().detach()),
                public_continuation_advantage_std=float(public_advantage_std.detach()),
                public_behavior_ratio=float(public_behavior_ratio.mean().detach()))


def distill_projected_batch(projected, expert, opt_public, records, *, device):
    """Pure public-projection distillation step: align projected to frozen expert."""
    inputs, legal, privilege, _, _, _, _, _, _, _, _, rows, times, _ = pack(records, device)
    with torch.no_grad():
        all_disclosed = torch.ones((legal.shape[0], legal.shape[1]), dtype=torch.bool, device=device)
        teach, _ = expert(*inputs, privilege, all_disclosed)
        teach = masked_logits(teach[rows, times], legal[rows, times])
    public, _ = projected(*inputs)
    public = masked_logits(public[rows, times], legal[rows, times])
    loss = kl_divergence(teach, public).mean()
    clip_step(loss, opt_public, projected)
    return float(loss.detach())


def polyak(target, network, amount=.008):
    with torch.no_grad():
        for slow, current in zip(target.parameters(), network.parameters()):
            slow.lerp_(current, amount)


def aawr_batch(actor, critics, targets, opt_actor, opt_critics, records, *, device, beta=.35,
               max_weight=20., warm=False, expectile=DEFAULT_EXPECTILE):
    inputs, legal, privilege, _, action, reward, gamma, terminal, _, _, future, rows, times, _ = pack(records, device)
    next_t = torch.minimum(times + 1, torch.full_like(times, legal.shape[1] - 1))
    regressions = []

    # Target Q is conservative and detached.  It is gathered at the executed
    # action only; unexecuted legal-action values never enter V or AAWR.
    with torch.no_grad():
        target_q_ensemble = torch.stack([
            target(*inputs, privilege)[0][rows, times] for target in targets
        ])
        target_q = conservative_executed_q(target_q_ensemble, action)
        next_v = torch.stack([
            target(*inputs, privilege)[1][rows, next_t] for target in targets
        ]).mean(0)
        q_target = future if warm else smdp_bootstrap_target(reward, gamma, terminal, next_v)

    # Each critic has an independent history encoder.  Q regression is on the
    # executed action and V follows IQL expectile regression toward detached
    # conservative target Q(a).
    for critic, optimizer in zip(critics, opt_critics):
        all_q, all_value = critic(*inputs, privilege)
        q, v = all_q[rows, times], all_value[rows, times]
        chosen_q = q.gather(-1, action[:, None]).squeeze(-1)
        loss_q = F.smooth_l1_loss(chosen_q, q_target)
        loss_v = expectile_loss(v, target_q, expectile)
        loss = loss_q + .5 * loss_v
        clip_step(loss, optimizer, critic)
        regressions.append(float(loss.detach()))

    # Use the lagged conservative Q(a) with the current action-independent V
    # only through detached weights.  This is the IQL advantage sign: positive
    # Q-V raises the probability of the executed action.
    with torch.no_grad():
        current_v = torch.stack([
            critic(*inputs, privilege)[1][rows, times] for critic in critics
        ]).mean(0)
        advantage = target_q - current_v
        weights = (advantage / beta).clamp(min=-20., max=math.log(max_weight)).exp()
    logits = masked_logits(actor(*inputs)[0][rows, times], legal[rows, times])
    selected_log_probability = logits.log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
    supervised = -(weights * selected_log_probability).mean()
    clip_step(supervised, opt_actor, actor)
    for target, critic in zip(targets, critics):
        polyak(target, critic)
    explained = 1. - (q_target - target_q).var(unbiased=False) / q_target.var(unbiased=False).clamp_min(1.e-6)
    return dict(actor_aawr_loss=float(supervised.detach()), critic_loss=float(np.mean(regressions)),
                critic_explained_variance=float(explained), mean_aawr_weight=float(weights.mean()),
                actor_entropy=float(torch.distributions.Categorical(logits=logits).entropy().mean().detach()),
                target_q_mean=float(target_q.mean()), target_q_std=float(target_q.std(unbiased=False)),
                next_v_mean=float(next_v.mean()), q_target_mean=float(q_target.mean()),
                q_target_std=float(q_target.std(unbiased=False)),
                expectile=float(expectile), expectile_loss=float(loss_v.detach()),
                expectile_positive_fraction=float((target_q >= current_v).to(torch.float32).mean()),
                advantage_mean=float(advantage.mean()), advantage_std=float(advantage.std(unbiased=False)),
                positive_advantage_fraction=float((advantage > 0.).to(torch.float32).mean()))


def checkpoint(path, actor, reader, budget, *, expert=None, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = dict(dimensions=actor.dimensions, reader=reader.fingerprint, execution=action_contract(budget),
                    actor=actor.state_dict(), expert=None if expert is None else expert.state_dict(), **metadata)
    temporary = path.with_suffix(".tmp")
    torch.save(artifact, temporary)
    temporary.replace(path)


def load_models(path, reader, budget, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["reader"] != reader.fingerprint or data["execution"] != action_contract(budget):
        raise ValueError("The policy checkpoint was frozen for a different reader or execution contract")
    actor = Actor(*data["dimensions"]).to(device).eval()
    actor.load_state_dict(data.pop("actor"))
    teacher = None
    expert_weights = data.pop("expert")
    if expert_weights is not None:
        teacher = Teacher(*data["dimensions"]).to(device).eval()
        teacher.load_state_dict(expert_weights)
    return actor, teacher, data

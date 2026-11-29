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


@dataclass
class Step:
    observation: object
    privilege: np.ndarray
    action: int
    reward: object
    log_probability: float
    teacher_decision: bool
    disclosed: bool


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
        privileged = np.zeros((1, len(history), PRIV_DIM), dtype=np.float32)
        privileged[0, -1] = privilege
        logits, latent = self.model(*state_tensors(history, self.device), tensor(privileged, self.device), flags)
        legal = torch.as_tensor(history[-1].legal, device=self.device)
        probability = masked_logits(logits[0, -1], legal).softmax(-1)
        return array(probability), array(latent[0, -1])


def run_episode(env, actor, rng, *, source, expert=None, a2d_public_rollin=False, privileged_dropout=0., stochastic=True):
    history, steps = [], []
    # A single privileged intervention creates a real return under the public
    # policy before and after it. Other teacher episodes train the full teacher.
    intervention = min(MAX_STEPS - 1, int(rng.geometric(.25)) - 1) if a2d_public_rollin else -1
    while not env.done:
        state = env.observe()
        privilege = env.privilege()
        history.append(state)
        teacher_decision = expert is not None and (not a2d_public_rollin or len(steps) == intervention)
        disclosed = bool(teacher_decision and rng.random() >= privileged_dropout)
        if teacher_decision:
            probabilities, _ = expert.output(history, privilege, disclosed)
        else:
            probabilities, _ = actor.output(history)
        probabilities = probabilities.astype(np.float64)
        probabilities /= probabilities.sum()
        action = int(rng.choice(ACTION_COUNT, p=probabilities)) if stochastic else int(np.argmax(probabilities))
        reward = env.step(action)
        steps.append(Step(state, privilege, action, reward, math.log(max(probabilities[action], 1.e-12)),
                          teacher_decision, disclosed))
    result = env.state_record()
    result["base_return"] = float(sum(step.reward.base for step in steps))
    result["shaped_return"] = float(sum(step.reward.total for step in steps))
    result["discounted_shaped_return"] = float(Episode(steps, result, source).returns()[0] if steps else 0.)
    return Episode(steps, result, source)


class Replay:
    def __init__(self, episodes=(), *, source, capacity=None):
        self.source = source
        self.capacity = capacity
        self.episodes = []
        self.keys = set()
        for episode in episodes:
            self.append(episode)

    def append(self, episode):
        if episode.source != self.source:
            raise ValueError(f"{self.source} replay cannot use {episode.source} transitions")
        key = episode.result["case_key"]
        if key in self.keys:
            raise ValueError("An acquisition tape was reused in the replay bank")
        self.keys.add(key)
        if episode.steps:
            self.episodes.append(episode)
            if self.capacity is not None and len(self.episodes) > self.capacity:
                self.episodes.pop(0)

    def sample(self, rng, n):
        counts = np.asarray([len(e.steps) for e in self.episodes], dtype=int)
        if not len(counts):
            raise ValueError(f"Empty {self.source} replay after attempted acquisitions")
        episodes = rng.choice(len(counts), n, p=counts / counts.sum())
        return [(self.episodes[i], int(rng.integers(counts[i]))) for i in episodes]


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
    actions, rewards, discount, terminal, old, teacher, future, selection = ([] for _ in range(8))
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
    inputs = tensor(common, device), tensor(hypothesis, device), torch.tensor(represented, device=device)
    return (inputs, torch.tensor(legal, device=device), tensor(privilege, device), torch.tensor(disclosed, device=device),
            torch.tensor(actions, device=device), tensor(rewards, device), tensor(discount, device),
            torch.tensor(terminal, device=device), tensor(old, device), torch.tensor(teacher, device=device),
            tensor(future, device), torch.arange(n, device=device), torch.tensor(selection, device=device))


def kl_divergence(first, second):
    log_first, log_second = first.log_softmax(-1), second.log_softmax(-1)
    return (log_first.exp() * (log_first - log_second)).sum(-1)


def clip_step(loss, optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 2.)
    optimizer.step()


def fit_teacher_batch(projected, expert, critic, projected_q, optimizers, records, *, device,
                      a2d_weight, entropy_weight, public_continuation=None):
    inputs, legal, privilege, disclosed, actions, _, _, _, old, expert_mask, future, rows, times = pack(records, device)
    opt_public, opt_teacher, opt_v, opt_public_q = optimizers
    advantage_critic = critic(*inputs, privilege)[1][rows, times]
    clip_step(F.smooth_l1_loss(advantage_critic, future), opt_v, critic)
    advantage = future - advantage_critic.detach()
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(.25)
    teach, _ = expert(*inputs, privilege, disclosed)
    teach = masked_logits(teach[rows, times], legal[rows, times])
    public, _ = projected(*inputs)
    public = masked_logits(public[rows, times], legal[rows, times])
    distribution = torch.distributions.Categorical(logits=teach)
    teach_kl = kl_divergence(teach, public.detach())
    distill = kl_divergence(teach.detach(), public)
    batch = torch.arange(len(rows), device=device)
    ratio = torch.exp(distribution.log_prob(actions) - old)
    active = expert_mask.to(torch.float32)
    actor_loss = -(active * torch.min(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)).sum() / active.sum().clamp_min(1.)
    # The public action-value regression is trained only from real public
    # roll-in/continuation returns. Its estimate marginalizes hidden state with
    # a public history encoder, before providing a teacher update.
    public_q, _ = projected_q(*inputs)
    public_q = public_q[rows, times]
    a2d_loss = teach.sum() * 0.
    if public_continuation is not None:
        public_batch = pack(public_continuation, device)
        p_inputs, _, _, _, p_actions, _, _, _, _, _, p_future, p_rows, p_times = public_batch
        p_q, _ = projected_q(*p_inputs)
        p_selected = p_q[p_rows, p_times, p_actions]
        clip_step(F.smooth_l1_loss(p_selected, p_future), opt_public_q, projected_q)
        a2d_loss = -(teach.softmax(-1) * public_q.detach()).sum(-1).mean()
    teacher_loss = actor_loss + a2d_weight * (teach_kl.mean() + a2d_loss) - entropy_weight * distribution.entropy().mean()
    clip_step(teacher_loss, opt_teacher, expert)
    log_public = public.log_softmax(-1)
    actor_public = ~expert_mask
    projected_loss = distill.mean()
    if actor_public.any():
        projected_loss -= (advantage[actor_public] * log_public[batch[actor_public], actions[actor_public]]).mean() * .25
    clip_step(projected_loss, opt_public, projected)
    explained = 1. - (future - advantage_critic.detach()).var(unbiased=False) / future.var(unbiased=False).clamp_min(1.e-6)
    return dict(teacher_objective=float(teacher_loss.detach()), teacher_projection_kl=float(teach_kl.mean().detach()),
                projected_loss=float(projected_loss.detach()), teacher_entropy=float(distribution.entropy().mean().detach()),
                critic_explained_variance=float(explained.detach()), public_continuation_objective=float(a2d_loss.detach()))


def polyak(target, network, amount=.008):
    with torch.no_grad():
        for slow, current in zip(target.parameters(), network.parameters()):
            slow.lerp_(current, amount)


def aawr_batch(actor, critics, targets, opt_actor, opt_critics, records, *, device, beta=.35, max_weight=20., warm=False):
    inputs, legal, privilege, _, action, reward, gamma, terminal, _, _, future, rows, times = pack(records, device)
    next_t = torch.minimum(times + 1, torch.full_like(times, legal.shape[1] - 1))
    q_values = []
    regressions = []
    with torch.no_grad():
        next_logits = masked_logits(actor(*inputs)[0][rows, next_t], legal[rows, next_t])
        next_policy = next_logits.softmax(-1)
        next_q = torch.stack([target(*inputs, privilege)[0][rows, next_t] for target in targets]).amin(0)
        q_target = future if warm else reward + (~terminal) * gamma * (next_policy * next_q).sum(-1)
    for critic, optimizer in zip(critics, opt_critics):
        all_q, all_value = critic(*inputs, privilege)
        q, v = all_q[rows, times], all_value[rows, times]
        with torch.no_grad():
            public = masked_logits(actor(*inputs)[0][rows, times], legal[rows, times]).softmax(-1)
            v_target = (q.detach() * public).sum(-1)
        chosen_q = q.gather(-1, action[:, None]).squeeze(-1)
        loss = F.smooth_l1_loss(chosen_q, q_target) + .5 * F.smooth_l1_loss(v, v_target)
        clip_step(loss, optimizer, critic)
        regressions.append(float(loss.detach()))
        q_values.append((chosen_q.detach(), v.detach()))
    with torch.no_grad():
        conservative = torch.stack([q for q, _ in q_values]).amin(0)
        value = torch.stack([v for _, v in q_values]).mean(0)
        weights = ((conservative - value) / beta).clamp(min=-20., max=math.log(max_weight)).exp()
    logits = masked_logits(actor(*inputs)[0][rows, times], legal[rows, times])
    supervised = -(weights * logits.log_softmax(-1)[rows, action]).mean()
    clip_step(supervised, opt_actor, actor)
    for target, critic in zip(targets, critics):
        polyak(target, critic)
    explained = 1. - (q_target - conservative).var(unbiased=False) / q_target.var(unbiased=False).clamp_min(1.e-6)
    return dict(actor_aawr_loss=float(supervised.detach()), critic_loss=float(np.mean(regressions)),
                critic_explained_variance=float(explained), mean_aawr_weight=float(weights.mean()),
                actor_entropy=float(torch.distributions.Categorical(logits=logits).entropy().mean().detach()))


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

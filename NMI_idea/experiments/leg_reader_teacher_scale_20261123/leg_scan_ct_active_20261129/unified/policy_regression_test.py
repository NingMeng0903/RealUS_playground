"""Small regressions for SMDP shaping, replay provenance and model separation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .policy_env import semi_markov_potential
from .policy_learning import (Actor, Critic, Episode, Replay, conservative_executed_q,
                              smdp_bootstrap_target)
from .student import training_batch


def test_smdp_potential_telescopes_through_terminal():
    first_discount, first = semi_markov_potential(.03, 2.4, -1.2, -.7, terminal=False)
    second_discount, last = semi_markov_potential(.03, .6, -.7, -40., terminal=True)
    assert first_discount < second_discount < 1.
    assert last == pytest.approx(.35 * .7)
    assert first + first_discount * last == pytest.approx(.35 * 1.2)


def test_mixed_replay_provenance_and_exact_batch_balance():
    teacher = Replay([Episode([object()], {"case_key": 17}, "teacher_frozen")], source="teacher_frozen")
    online = Replay([Episode([object()], {"case_key": 18}, "student_physical_online")],
                    source="student_physical_online")
    batch = training_batch(teacher, online, np.random.default_rng(4), 8)
    assert sum(episode.source == "teacher_frozen" for episode, _ in batch) == 4
    assert sum(episode.source == "student_physical_online" for episode, _ in batch) == 4
    with pytest.raises(ValueError, match="disjoint"):
        training_batch(teacher, SimpleNamespace(keys={17}), np.random.default_rng(4), 8)


def test_privileged_critics_own_distinct_parameters():
    actor = Actor(11, 13)
    first, second = Critic(11, 13), Critic(11, 13)
    parameter_ids = [{id(parameter) for parameter in model.parameters()} for model in (actor, first, second)]
    assert not parameter_ids[0] & parameter_ids[1]
    assert not parameter_ids[0] & parameter_ids[2]
    assert not parameter_ids[1] & parameter_ids[2]


def test_smdp_target_masks_lagged_next_value_at_terminal():
    reward = torch.tensor([1., 2.])
    gamma = torch.tensor([.25, .5])
    terminal = torch.tensor([True, False])
    next_v = torch.tensor([float("nan"), 3.])
    target = smdp_bootstrap_target(reward, gamma, terminal, next_v)
    assert target.tolist() == pytest.approx([1., 3.5])


def test_conservative_q_ignores_unexecuted_action_values():
    q = torch.tensor([
        [[1., 2., 3.], [4., 5., 6.]],
        [[.5, 20., 30.], [3., 50., 60.]],
    ])
    actions = torch.tensor([0, 2])
    baseline = conservative_executed_q(q, actions)
    changed = q.clone()
    changed[:, 0, 1:] += 1.e6
    changed[:, 1, :2] += 1.e6
    assert torch.equal(conservative_executed_q(changed, actions), baseline)


def test_public_continuation_replay_is_bounded_and_action_filtered():
    from types import SimpleNamespace

    def step(public):
        return SimpleNamespace(public_continuation=public)

    first = Episode([step(False), step(True)], {"case_key": 31}, "teacher_online")
    second = Episode([step(True)], {"case_key": 32}, "teacher_online")
    replay = Replay(source="teacher_online", capacity=1,
                    step_filter=lambda item: item.public_continuation)
    replay.append(first)
    assert replay.transition_count == 1
    assert all(index == 1 for _, index in replay.sample(np.random.default_rng(2), 8))
    replay.append(second)
    assert len(replay.episodes) == 1
    assert replay.transition_count == 1

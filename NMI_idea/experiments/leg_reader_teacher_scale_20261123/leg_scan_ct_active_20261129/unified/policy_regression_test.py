"""Small regressions for SMDP shaping, replay provenance and model separation."""
from types import SimpleNamespace

import numpy as np
import pytest

from .policy_env import semi_markov_potential
from .policy_learning import Actor, Critic, Episode, Replay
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

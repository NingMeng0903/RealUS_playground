"""Exercise the actual v15 Read schema used by the repaired planner."""
import json
from types import SimpleNamespace

import numpy as np

import run_repair  # Adds the frozen runner to the import path.
import belief_repair as repair
import segment_v16 as segment


def _fixture(conflict=False):
    surface = SimpleNamespace(y=-900. - 5. * np.arange(20), priors=np.zeros((2, 20, 6, 2)),
                              reference_links=None)
    read = SimpleNamespace(public={'frames': np.arange(4), 'slots': np.zeros(4, dtype=int),
                                   'stations': np.array([9., 10., 11., 12.]), 'sectors': np.zeros(4),
                                   'regions': np.full(4, 3), 'quality': np.full(4, .95),
                                   'points': np.array([[0., 0.], [8. if conflict else 1., 0.], [0., 0.], [15., 0.]])},
                           decision={'object_id': np.array([15, 15, 15, 31]),
                                     'candidate_probability': np.array([.6, .6, .6, .1]),
                                     'role_posterior': np.eye(8)[[0, int(conflict), 0, 1]]})
    live = SimpleNamespace(scan=SimpleNamespace(env=SimpleNamespace(scanner=SimpleNamespace(surface=surface)),
                                                 node=SimpleNamespace(reader=SimpleNamespace(w=np.ones((2, 1))))))
    t = np.array([0., 1., 0.])
    reference = [(np.array([0., surface.y[10], 0.]), t),
                 (np.array([8. if conflict else 1., surface.y[10], 0.]), t)]
    return read, live, 10, ((0, 0), (1, 0)), reference


def test_shared_anchors_keep_readers_probability_once():
    belief = repair.repair_belief(*_fixture())
    assert belief.anchor_audit['merged_anchors'] == ['B']
    np.testing.assert_allclose(belief.base.probabilities, [.6, 0., .4])
    assert belief.base.objects == (('A', 2),)
    assert all(len(ids) == 1 for ids in belief.evidence_objects)
    assert belief.n_effective[0] < 3.
    assert belief.center_covariance[0, 1, 1] < 1.  # Axial travel is not measurement error.
    json.dumps(belief.as_dict(), allow_nan=False)


def test_conflicting_anchors_are_kept_as_two_uncertain_modes():
    belief = repair.repair_belief(*_fixture(conflict=True))
    assert belief.anchor_audit['conflicting_anchors']
    assert [name for name, _ in belief.base.objects] == ['A', 'B']
    np.testing.assert_allclose(belief.base.probabilities, [.3, .3, .4])


def test_ar1_keeps_less_than_an_independent_frames_worth_of_evidence():
    ticks = np.arange(7.)
    w = np.full(7, 1. / 7.)
    assert np.isclose(1. / (w @ repair._correlation(ticks, 0.) @ w), 7.)
    assert 1. < 1. / (w @ repair._correlation(ticks) @ w) < 3.


def test_geometry_uncertainty_and_merge_penalty_are_separate():
    sweep = segment.Sweep(0, 'axial', segment.base_frame(0))
    origin = np.array([20., 0., 0.])
    base = segment.Belief(np.array([[0., 0., 0.]]), np.array([[0., 1., 0.]]), np.array([.9]),
                          (('A', 1),), (.9, 0., .1))
    rivals = ({'object_id': 3, 'center': [0., 0., 1.5], 'tangent': [0., 1., 0.], 'lumen_probability': 1.},)
    good = repair.RepairedBelief(base, np.zeros((1, 3, 3)), np.zeros((1, 3, 3)), (4.,), ((1,),), rivals, {})
    noisy = repair.RepairedBelief(base, np.eye(3)[None] * 16., np.zeros((1, 3, 3)), (1.,), ((1,),), rivals, {})
    surface = SimpleNamespace(world=lambda station, sector: origin)
    approaches = {0: SimpleNamespace(travel_ticks=2)}
    _, scores = repair.choose_repaired(surface, 0, [sweep], approaches, good)
    _, risky = repair.choose_repaired(surface, 0, [sweep], approaches, noisy)
    assert 0. < scores[0]['joint_lower'] < scores[0]['lower']
    assert risky[0]['lower'] == 0. and not risky[0]['certified']
    assert risky[0]['planning_fallback']
    json.dumps(risky, allow_nan=False)

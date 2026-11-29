from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from reader.dynamic_factor_graph import _Branch
from reader.fixed_interval_reassociation import _fuse, _null_support, fixed_interval_at_cutoff


def _branch(precision, information, tissue_var, tissue_mean, path):
    matrix = sparse.csc_matrix([[precision]])
    return _Branch(matrix, splu(matrix), np.array([information]), np.array([information / precision]), 0.,
                   np.array([tissue_mean]), np.array([[tissue_var]]), path)


def test_two_messages_remove_the_common_prior_once_and_keep_tissue_history():
    prior = _branch(2., 1., 1., 0., None)
    reader = SimpleNamespace(_initial_precision=prior.precision, _initial_factor=prior.factor,
                             _initial_information=prior.information, _ou_initial_cov=prior.ou_cov,
                             prior=SimpleNamespace(mean=prior.mean), max_branches=5)
    earlier = _branch(4., 3., .5, .5, 'earlier path')
    later = _branch(6., 6., .25, .25, 'later path')
    result, = _fuse(reader, [earlier], [later])
    np.testing.assert_allclose(result.precision.toarray(), [[8.]])
    np.testing.assert_allclose(result.information, [8.])
    np.testing.assert_allclose(result.mean, [1.])
    np.testing.assert_allclose(result.ou_cov, [[.2]])
    np.testing.assert_allclose(result.ou_mean, [.4])
    assert result.path == earlier.path
    assert result.log_weight == 0.


def test_additional_acquisitions_cannot_enter_the_fixed_interval():
    with np.testing.assert_raises_regex(ValueError, 'exactly eight'):
        fixed_interval_at_cutoff(None, (None,) * 9, (None,) * 9, None)


def test_null_support_needs_two_usable_novel_frames(monkeypatch):
    point = np.array([[0., 0., 20.]])
    monkeypatch.setattr('reader.fixed_interval_reassociation._neutral_echoes',
                        lambda reader, frame: (point, np.eye(3)[None], np.ones(1, dtype=bool)))
    skin = SimpleNamespace(deform=lambda points, transforms, **kwargs: (points, None, None))
    reader = SimpleNamespace(_skin=skin)
    a = np.deg2rad(45.)
    rotation = np.array([[np.cos(a), 0., np.sin(a)], [0., 1., 0.], [-np.sin(a), 0., np.cos(a)]])
    first = SimpleNamespace(echoes=np.array([[0., 20.]]), probe=SimpleNamespace(rotation=np.eye(3)))

    def later(echoes, force=2.4):
        return SimpleNamespace(echoes=np.asarray(echoes).reshape(-1, 2), transforms=None, force=force,
                               probe=SimpleNamespace(rotation=rotation, origin_mm=np.zeros(3)))

    novel_empty = later([])
    novel_match = later((point @ rotation)[:, [0, 2]])
    np.testing.assert_allclose(_null_support(reader, first, [novel_empty, later([], 4.5)]), [0.])
    np.testing.assert_allclose(_null_support(reader, first, [novel_empty, novel_match]), [0.])
    np.testing.assert_allclose(_null_support(reader, first, [novel_empty, novel_empty]), [np.log(2.)])

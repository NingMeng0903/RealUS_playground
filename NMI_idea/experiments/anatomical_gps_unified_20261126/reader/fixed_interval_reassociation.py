"""Bidirectional, leave-one-frame-out reassociation on a bounded public interval."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import splu
from scipy.special import logsumexp

from .belief_ipe import ROLE_COUNT
from .cutoff_reassociation import _neutral_echoes, _relative_geometry
from .dynamic_factor_graph import _Branch
from .split_prior import RECHECK_FRAMES, RECHECK_PREFIX_FRAMES


_SIDE_BEAMS = 3


def _propagate(reader, branches, dt):
    decay, noise = reader._ou.ou_transition(dt)
    process = np.kron(np.eye(ROLE_COUNT), noise)
    return [replace(b, ou_mean=decay * b.ou_mean, ou_cov=decay**2 * b.ou_cov + process) for b in branches]


def _gaussian_integral(factor, information, mean):
    return .5 * (information @ mean - np.log(np.abs(factor.U.diagonal())).sum())


def _ou_natural(branch):
    precision = np.linalg.inv(branch.ou_cov)
    information = precision @ branch.ou_mean
    integral = .5 * (information @ branch.ou_mean - np.linalg.slogdet(precision)[1])
    return precision, information, integral


def _fuse(reader, left, right):
    """Multiply independent sides and remove one copy of the common prior.

    The filter approximates the anatomy and stationary tissue state as
    conditionally independent within a branch. The finite mixtures and
    nonlinear linearizations make this a fixed-interval approximation.
    """
    base = reader._initial_precision
    eta = reader._initial_information
    prior_logz = _gaussian_integral(reader._initial_factor, eta, reader.prior.mean)
    ou_prior = np.linalg.inv(reader._ou_initial_cov)
    ou_prior_logz = -.5 * np.linalg.slogdet(ou_prior)[1]

    def state(branch):
        return (_gaussian_integral(splu(branch.precision), branch.information, branch.mean),
                _ou_natural(branch))

    left = sorted(left, key=lambda b: -b.log_weight)[:_SIDE_BEAMS]
    right = sorted(right, key=lambda b: -b.log_weight)[:_SIDE_BEAMS]
    left_states, right_states = list(map(state, left)), list(map(state, right))
    fused = []
    for a, (za, (pa, ha, oa)) in zip(left, left_states, strict=True):
        for b, (zb, (pb, hb, ob)) in zip(right, right_states, strict=True):
            precision = (a.precision + b.precision - base).tocsc()
            factor = splu(precision)
            information = a.information + b.information - eta
            mean = factor.solve(information)
            zp = pa + pb - ou_prior
            zh = ha + hb
            covariance_z = np.linalg.inv(zp)
            mean_z = covariance_z @ zh
            zo = .5 * (zh @ mean_z - np.linalg.slogdet(zp)[1])
            weight = (a.log_weight + b.log_weight + _gaussian_integral(factor, information, mean)
                      - za - zb + prior_logz + zo - oa - ob + ou_prior_logz)
            fused.append(_Branch(precision, factor, information, mean, weight, mean_z, covariance_z, a.path))
    chosen = sorted(fused, key=lambda b: -b.log_weight)[:reader.max_branches]
    norm = logsumexp([b.log_weight for b in chosen])
    return [replace(branch, log_weight=branch.log_weight - norm) for branch in chosen]


def _compression_axis(reader, frame):
    neutral = reader._skin.invert_point(frame.probe.origin_mm, frame.transforms)
    _, jacobian, _ = reader._skin.deform(neutral[None], frame.transforms, pose_jacobian=False)
    axis = np.linalg.solve(jacobian[0], frame.probe.rotation[:, 2])
    return axis / np.linalg.norm(axis)


def _null_support(reader, frame, future):
    """Mild NULL preference where an old echo is repeatedly absent in a new view.

    Treat evidence as correlated with the backward message. Require viable
    projected visibility and cap the likelihood ratio rather than excluding
    a possible lumen on the basis of one miss.
    """
    if not len(frame.echoes):
        return None
    neutral, _, valid = _neutral_echoes(reader, frame)
    opportunities = np.zeros(len(neutral), dtype=int)
    seen = np.zeros(len(neutral), dtype=bool)
    for later in future:
        if (frame.probe.rotation[:, 2] @ later.probe.rotation[:, 2] > np.cos(np.deg2rad(25.))
                or later.force > 2.5):
            continue
        world, _, _ = reader._skin.deform(neutral, later.transforms, pose_jacobian=False)
        local = (world - later.probe.origin_mm) @ later.probe.rotation
        visible = (valid & (abs(local[:, 0]) < 20.) & (abs(local[:, 1]) < 2.5)
                   & (local[:, 2] > 8.) & (local[:, 2] < 67.))
        opportunities += visible
        if len(later.echoes):
            delta = local[:, None, [0, 2]] - later.echoes[None, :, :2]
            seen |= visible & (np.linalg.norm(delta, axis=-1).min(axis=1) <= 6.)
    return np.log(2.) * ((opportunities >= 2) & ~seen)


def fixed_interval_at_cutoff(reader, inputs, history, pullback):
    """Use all eight public acquisitions and reopen each of four submitted frames.

    The forward and time-reversed messages exclude the queried measurement.
    Both diffuse OU states to its actual acquisition time. Only the ensuing
    update uses the queried measurement.
    """
    if len(inputs) != RECHECK_FRAMES or len(history) != RECHECK_FRAMES:
        raise ValueError('fixed-interval recheck requires exactly eight acquisitions up to the cutoff')
    frames = tuple(frame for frame, _ in history)
    reader._compression_axis_neutral = _compression_axis(reader, frames[0])
    try:
        reader.reset()
        forward = []
        for public in inputs[:RECHECK_PREFIX_FRAMES - 1]:
            reader.step(*public)
            forward.append((reader._branches, reader._station_window))

        reader.reset()
        backward = {}
        for i in range(RECHECK_FRAMES - 1, 0, -1):
            dt = inputs[i + 1][-1] if i + 1 < len(inputs) else 0.
            reader.step(*inputs[i][:-1], dt)
            if i <= RECHECK_PREFIX_FRAMES:
                backward[i - 1] = _propagate(reader, reader._branches, inputs[i][-1])

        output = []
        for i in range(RECHECK_PREFIX_FRAMES):
            reader.reset()
            frame, public = frames[i], inputs[i]
            if i:
                before, station_window = forward[i - 1]
                branches = _fuse(reader, _propagate(reader, before, public[-1]), backward[i])
                reader._previous = frames[i - 1]
                reader._station_window = station_window
            else:
                branches = [replace(b, path=None) for b in backward[i]]
            reader._branches = branches
            reader._seeded = any(len(other.echoes) for j, other in enumerate(frames) if j != i)
            reader._null_log_boost = _null_support(reader, frame, frames[i + 1:])
            estimate = reader.step(*public[:-1], 0.)
            reader._null_log_boost = None
            output.append(_relative_geometry(reader, frame, estimate, branches, pullback))
        return tuple(output)
    finally:
        reader.reset()
        reader._compression_axis_neutral = None
        reader._null_log_boost = None

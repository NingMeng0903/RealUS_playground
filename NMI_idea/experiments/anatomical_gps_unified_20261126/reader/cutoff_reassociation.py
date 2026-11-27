"""Train-source diagnostic for reassociating submitted echoes at the decision deadline."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .belief_ipe import FREQUENCIES, ROLE_COUNT, gaussian_fourier, wrap_angle
from .dynamic_factor_graph import (
    FrameEstimate, _IDENTITY_MARGINAL, _MASK_MEMBERS, _SENSOR_VARIANCE,
    _mixture_moments, _world_and_chart_jacobian,
)


RESIDUAL_MODES = (
    'xyz_raw', 'xyz_ipe', 'harmonic_raw', 'harmonic_ipe',
    'material_raw', 'material_ipe',
)
_XYZ_SCALE = np.full(3, .05)
_HARMONIC_SCALE = np.array([1., 10., 2.])
# The continuous chart stores world longitudinal position in mm.  Twenty mm
# is one feature unit, matching the h-frequency normalization used by the
# existing Belief-IPE.  Depth is the chart's normalized skin-to-bone fraction.
_MATERIAL_SCALE = np.array([1., .05, 2.])
_FOURIER_FREQUENCIES = FREQUENCIES * np.array([1., 20., 1.])
# FREQUENCIES acts on (theta, h_mm, d).  Convert it for the scaled material
# feature vector before evaluating the Gaussian characteristic function.
_MATERIAL_FOURIER_FREQUENCIES = FREQUENCIES / _MATERIAL_SCALE
_SET_WEIGHTS = _MASK_MEMBERS / np.maximum(1, _MASK_MEMBERS.sum(axis=1, keepdims=True))
_IS_LUMEN = _MASK_MEMBERS.any(axis=1)
_L2 = .05
_LOGIT_CAP = 3.


@dataclass(frozen=True)
class CutoffFrame:
    estimate: FrameEstimate
    xyz_delta: np.ndarray
    xyz_covariance: np.ndarray
    harmonic_delta: np.ndarray
    harmonic_covariance: np.ndarray
    geometry_valid: np.ndarray
    harmonic_valid: np.ndarray
    # Optional continuous-chart pair features.  Defaults preserve the old
    # seven-argument constructor used by the archived reader tests.
    material_delta: np.ndarray | None = None
    material_covariance: np.ndarray | None = None
    material_valid: np.ndarray | None = None
    xyz_pair_valid: np.ndarray | None = None

    def features(self, mode):
        if mode not in RESIDUAL_MODES:
            raise ValueError(f'unknown reassociation feature mode: {mode}')
        material_delta = (self.material_delta if self.material_delta is not None
                          else np.zeros_like(self.xyz_delta))
        material_covariance = (self.material_covariance if self.material_covariance is not None
                               else np.zeros_like(self.xyz_covariance))
        material_valid = (self.material_valid if self.material_valid is not None
                          else np.zeros_like(self.harmonic_valid))
        if mode.startswith('material'):
            # New hybrid modes choose the sealed map first, then the
            # continuous chart, independently for each echo/role pair.
            harmonic = self.harmonic_valid
            material = material_valid & ~harmonic
            mean = np.where(harmonic[..., None], self.harmonic_delta,
                            np.where(material[..., None], material_delta, self.xyz_delta))
            covariance = np.where(harmonic[..., None, None], self.harmonic_covariance,
                                  np.where(material[..., None, None], material_covariance,
                                           self.xyz_covariance))
            source_code = np.where(harmonic, 1., np.where(material, .5, 0.))
        else:
            harmonic = self.harmonic_valid if mode.startswith('harmonic') else np.zeros_like(self.harmonic_valid)
            mean = np.where(harmonic[..., None], self.harmonic_delta, self.xyz_delta)
            covariance = np.where(harmonic[..., None, None], self.harmonic_covariance, self.xyz_covariance)
            source_code = harmonic.astype(float)
        active = self.geometry_valid[..., None]
        mean = np.where(active, mean, 0.)
        covariance = np.where(active[..., None], covariance, 0.)
        std = np.sqrt(np.maximum(0., np.diagonal(covariance, axis1=-2, axis2=-1)))
        # Raw relative geometry and its uncertainty remain available in each arm.
        raw = np.concatenate((mean, np.minimum(mean**2, 25.), np.log1p(std), source_code[..., None]), axis=-1)
        if mode.endswith('_ipe'):
            if mode.startswith('material'):
                # Harmonic, continuous-material, and XYZ pairs can coexist in
                # a frame.  Their coordinates are scaled differently, so use
                # the matching frequency basis per pair instead of mixing
                # charts before the Fourier expectation.
                harmonic_i = gaussian_fourier(mean, covariance, _FOURIER_FREQUENCIES)
                material_i = gaussian_fourier(mean, covariance, _MATERIAL_FOURIER_FREQUENCIES)
                integrated = np.where(harmonic[..., None, None], harmonic_i, material_i)
                xyz = (~harmonic & ~material_valid)[..., None, None]
                # XYZ fallback retains the historical IPE basis exactly.
                integrated = np.where(xyz, harmonic_i, integrated)
            else:
                integrated = gaussian_fourier(mean, covariance, _FOURIER_FREQUENCIES)
            raw = np.concatenate((raw, integrated.reshape(*mean.shape[:-1], 2 * len(FREQUENCIES))), axis=-1)
        return np.where(active, raw, 0.)


def _continuous_material_encode(points_mm, chart):
    """Strict inverse for the continuous skin-to-bone material chart.

    ``RightLegMaterialChart.world_to_xi`` uses the same neutral beta-zero
    world frame as the sealed atlas, but it is a continuous guarded annular
    chart rather than the sealed harmonic tetra map.  Invalid height, corridor,
    depth, or singular inverse-Jacobian rows remain unsupported.
    """

    points = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    labels = np.full_like(points, np.nan)
    jacobians = np.full((len(points), 3, 3), np.nan, dtype=float)
    valid = np.zeros(len(points), dtype=bool)
    finite = np.isfinite(points).all(axis=1)
    lo, hi = chart.h_bounds_mm
    candidates = np.flatnonzero(finite & (points[:, 1] >= lo) & (points[:, 1] <= hi))
    if not len(candidates):
        return labels, jacobians, valid
    try:
        xi = chart.world_to_xi(points[candidates])
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        # Keep the rows that can be evaluated independently.  The chart's
        # vectorized domain guard may reject a mixed batch containing an
        # out-of-range row.
        for row in candidates.tolist():
            try:
                one = chart.world_to_xi(points[row:row + 1])[0]
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            labels[row] = one
            candidates = np.asarray([*candidates], dtype=np.intp)
        # The per-row fallback above already populated labels.  Recompute the
        # validity and Jacobians below from all finite label rows.
        candidates = np.flatnonzero(np.isfinite(labels).all(axis=1))
        xi = labels[candidates]
    labels[candidates] = xi
    theta, h, depth = xi.T
    inside = ((chart.d_min <= depth) & (depth <= chart.d_max)
              & chart.corridor_supported(theta, h))
    if not inside.any():
        labels[:] = np.where(valid[:, None], labels, np.nan)
        return labels, jacobians, valid
    selected = candidates[inside]
    xi_selected = xi[inside]
    try:
        world_jacobian = chart.dworld_dxi(xi_selected).reshape(-1, 3, 3)
        determinant = np.linalg.det(world_jacobian)
        good = np.isfinite(world_jacobian).all(axis=(1, 2)) & (np.abs(determinant) > 1.e-8)
        jacobians[selected[good]] = np.linalg.inv(world_jacobian[good])
        valid[selected[good]] = True
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        # Individual rows are rare and the strict per-row path below avoids
        # ever treating an ill-conditioned chart as a usable fallback.
        for row, address in zip(selected.tolist(), xi_selected, strict=True):
            try:
                world_jacobian = np.asarray(chart.dworld_dxi(address[None])[0], dtype=float)
                determinant = float(np.linalg.det(world_jacobian))
                if np.isfinite(world_jacobian).all() and abs(determinant) > 1.e-8:
                    jacobians[row] = np.linalg.inv(world_jacobian)
                    valid[row] = True
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
    labels[~valid] = np.nan
    jacobians[~valid] = np.nan
    return labels, jacobians, valid


def _neutral_echoes(reader, frame):
    """Pull image-plane echoes into neutral XYZ using only the public tracker."""
    probe = frame.probe
    plane = probe.rotation[:, [0, 2]]
    world = probe.origin_mm + frame.echoes[:, :2] @ plane.T
    points = np.stack([reader._skin.invert_point(target, frame.transforms) for target in world])
    posed, gradient, jac_q = reader._skin.deform(points, frame.transforms)
    valid = (np.linalg.norm(posed - world, axis=1) <= .05) & (abs(np.linalg.det(gradient)) > 1.e-6)
    inv = np.zeros_like(gradient)
    inv[valid] = np.linalg.inv(gradient[valid])
    image_noise = _SENSOR_VARIANCE + np.array([(probe.speed_mm_s * .06)**2 / 12., 0.])
    noise = (plane * image_noise) @ plane.T + jac_q @ frame.pose_cov @ jac_q.swapaxes(-1, -2)
    return points, inv @ noise @ inv.swapaxes(-1, -2), valid


def _neutral_roles(reader, design, branches):
    """Suffix-only anatomy, moment matched before using any submitted echo."""
    chart = reader.prior.chart
    weights = softmax([branch.log_weight for branch in branches])
    means, covariances = [], []
    for branch in branches:
        material = design.nominal + design.operator @ branch.mean[design.cols]
        dh, dtheta = reader.prior._transport_height(material, chart)
        xyz, jacobian = _world_and_chart_jacobian(chart, material)
        jacobian[..., 0] += jacobian[..., 1] * dtheta[:, None]
        jacobian[..., 1] *= dh[:, None]
        operator = (jacobian @ design.operator).reshape(3 * len(design.roles), -1)
        covariance = reader._project_belief(branch.factor, operator, design.cols)
        xyz_rows = np.arange(len(operator)).reshape(-1, 3)
        covariances.append(covariance[xyz_rows[:, :, None], xyz_rows[:, None, :]])
        means.append(xyz)
    return _mixture_moments(weights, means, covariances)


def _relative_geometry(reader, frame, estimate, branches, pullback):
    n_echoes = len(frame.echoes)
    shape = (n_echoes, ROLE_COUNT)
    xyz = np.zeros((*shape, 3))
    xyz_cov = np.zeros((*shape, 3, 3))
    harmonic, harmonic_cov = np.zeros_like(xyz), np.zeros_like(xyz_cov)
    material, material_cov = np.zeros_like(xyz), np.zeros_like(xyz_cov)
    usable = np.zeros(shape, dtype=bool)
    harmonic_usable = np.zeros_like(usable)
    material_usable = np.zeros_like(usable)
    xyz_usable = np.zeros_like(usable)
    design = reader._design(frame.h)
    roles = design.roles
    if not n_echoes or not len(roles):
        return CutoffFrame(estimate, xyz, xyz_cov, harmonic, harmonic_cov, usable, harmonic_usable,
                           material, material_cov, material_usable, xyz_usable)

    echo, echo_cov, echo_valid = _neutral_echoes(reader, frame)
    center, center_cov = _neutral_roles(reader, design, branches)
    usable[:, roles] = echo_valid[:, None]
    xyz[:, roles] = (echo[:, None] - center) * _XYZ_SCALE
    xyz_cov[:, roles] = (echo_cov[:, None] + center_cov) * np.outer(_XYZ_SCALE, _XYZ_SCALE)

    # First-order pushforward through actual containing harmonic tetrahedra.
    # The beta=0 shape extension has separate scope from the full material GP.
    labels, jacobian, supported = pullback.encode(np.concatenate((echo, center)))
    harmonic_valid = echo_valid[:, None] & supported[:n_echoes, None] & supported[n_echoes:]
    harmonic_usable[:, roles] = harmonic_valid
    left, right = jacobian[:n_echoes], jacobian[n_echoes:]
    delta = labels[:n_echoes, None] - labels[n_echoes:]
    delta[..., 0] = wrap_angle(delta[..., 0])
    covariance = (left @ echo_cov @ left.swapaxes(-1, -2))[:, None] + right @ center_cov @ right.swapaxes(-1, -2)
    harmonic[:, roles] = np.where(harmonic_valid[..., None], delta * _HARMONIC_SCALE, 0.)
    harmonic_cov[:, roles] = np.where(harmonic_valid[..., None, None],
                                     covariance * np.outer(_HARMONIC_SCALE, _HARMONIC_SCALE), 0.)

    # Continuous material fallback.  Each endpoint is inverted independently,
    # then a pair is admitted only when both endpoints have a valid chart
    # inverse.  The pair never combines harmonic and continuous coordinates.
    material_labels, material_jacobian, material_supported = _continuous_material_encode(
        np.concatenate((echo, center)), reader.prior.chart)
    material_valid = (echo_valid[:, None] & material_supported[:n_echoes, None]
                      & material_supported[n_echoes:] & ~harmonic_valid)
    material_left, material_right = material_jacobian[:n_echoes], material_jacobian[n_echoes:]
    material_delta_unscaled = material_labels[:n_echoes, None] - material_labels[n_echoes:]
    material_delta_unscaled[..., 0] = wrap_angle(material_delta_unscaled[..., 0])
    material_covariance = ((material_left @ echo_cov @ material_left.swapaxes(-1, -2))[:, None]
                           + material_right @ center_cov @ material_right.swapaxes(-1, -2))
    material[:, roles] = np.where(material_valid[..., None],
                                  material_delta_unscaled * _MATERIAL_SCALE, 0.)
    material_cov[:, roles] = np.where(material_valid[..., None, None],
                                      material_covariance * np.outer(_MATERIAL_SCALE, _MATERIAL_SCALE), 0.)
    material_usable[:, roles] = material_valid

    # XYZ remains the final pair-wise fallback and preserves the old feature
    # behavior.  Exposing its mask makes chart coverage auditable.
    xyz_usable[:, roles] = usable[:, roles] & ~harmonic_valid & ~material_valid
    return CutoffFrame(estimate, xyz, xyz_cov, harmonic, harmonic_cov, usable, harmonic_usable,
                       material, material_cov, material_usable, xyz_usable)


def reassociate_at_cutoff(reader, prefix_inputs, prefix_history, recheck_inputs, pullback):
    """Reopen old assignments against a suffix-only anatomical posterior.

    The caller supplies only acquisitions available at the cutoff. Each old
    observation is assimilated once into an independent copy of the suffix
    posterior. Use a stationary tissue lag at the old timestamp, since the
    online filter does not retain a cross-time anatomy/tissue covariance.
    """
    if not prefix_inputs or not recheck_inputs:
        raise ValueError('reassociation needs a submitted prefix and a nonempty recheck')
    reader.reset()
    for public in recheck_inputs:
        reader.step(*public)
    branches = [replace(b, path=None, ou_mean=np.zeros_like(b.ou_mean), ou_cov=reader._ou_initial_cov)
                for b in reader._branches]
    seeded = reader._seeded
    results = []
    for public, (frame, _) in zip(prefix_inputs, prefix_history, strict=True):
        reader.reset()
        reader._branches = branches
        reader._seeded = seeded
        estimate = reader.step(*public)
        results.append(_relative_geometry(reader, frame, estimate, branches, pullback))
    return tuple(results)


def _design(frame, mode):
    # Map shared role evidence to all exact sets, including multi-role merges.
    features = frame.features(mode)
    by_set = np.einsum('sr,nrf->nsf', _SET_WEIGHTS, features)
    intercept = np.broadcast_to(_IS_LUMEN[None, :, None], (*by_set.shape[:2], 1))
    return np.concatenate((by_set, intercept), axis=-1)


def _log_probabilities(estimate):
    # The frozen scorer already gives every exact set positive reference mass.
    return np.log(np.maximum(estimate.identity_probabilities, np.finfo(float).tiny))


def _residual_logits(design, weights):
    return _LOGIT_CAP * np.tanh((design @ weights) / _LOGIT_CAP)


@dataclass(frozen=True)
class IdentityResidual:
    mode: str
    weights: np.ndarray

    def apply(self, frame):
        estimate = frame.estimate
        logits = _log_probabilities(estimate) + _residual_logits(_design(frame, self.mode), self.weights)
        exact = softmax(logits, axis=1)
        return replace(estimate, identity_probabilities=exact, role_probabilities=exact @ _IDENTITY_MARGINAL)

    @classmethod
    def fit(cls, mode, training):
        """Fit on training echo labels. Calibration and audit never enter the objective."""
        design = np.concatenate([_design(frame, mode) for frame, _ in training], axis=0)
        base = np.concatenate([_log_probabilities(frame.estimate) for frame, _ in training])
        truth = np.concatenate([mask for _, mask in training])
        if not len(truth):
            raise ValueError('residual fit requires anonymous echoes with offline contributor masks')
        rows = np.arange(len(truth))

        def objective(weights):
            delta = _residual_logits(design, weights)
            logits = base + delta
            nll = np.mean(logsumexp(logits, axis=1) - logits[rows, truth])
            probability = softmax(logits, axis=1)
            probability[rows, truth] -= 1.
            derivative = probability * (1. - (delta / _LOGIT_CAP)**2)
            grad = np.einsum('ns,nsf->f', derivative, design) / len(truth)
            return nll + .5 * _L2 * (weights @ weights), grad + _L2 * weights

        result = minimize(objective, np.zeros(design.shape[-1]), method='L-BFGS-B', jac=True)
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f'{mode} identity residual fit failed: {result.message}')
        result.x.setflags(write=False)
        return cls(mode, result.x)

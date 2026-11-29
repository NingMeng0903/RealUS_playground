"""Public shaft pullback and Kirchhoff spectral features for anonymous echoes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch


# Integer angular harmonics are continuous across the chart seam. The low
# frequency axial terms cover routes that cross the proximal extension.
FREQUENCIES = np.asarray((
    (1., 0., 0.), (2., 0., 0.),
    (0., 1., 0.), (0., 2., 0.), (0., 4., 0.), (0., 8., 0.),
    (0., 0., 1.), (0., 0., 2.),
), dtype=np.float32)
LEGACY_FREQUENCIES = np.asarray((
    (1., 0., 0.), (2., 0., 0.),
    (0., 8., 0.), (0., 16., 0.),
    (0., 0., 1.), (0., 0., 2.),
), dtype=np.float32)
IPE_WIDTH = 1 + 2 * len(FREQUENCIES)
LEGACY_IPE_WIDTH = 1 + 2 * len(LEGACY_FREQUENCIES)
SPECTRAL_WIDTH = 6
EXTENSION_MAX_Y_MM = -485.
EXTENSION_SIGMA_MM = 2.
# Echo centres may sit outside the neutral surface because of the public
# measurement/noise model.  Keep that envelope public-neutral and bounded;
# never widen it from private case truth.
EXTENSION_ENVELOPE_MARGIN_MM = 30.
BOUNDARY_BLEND_MM = 20.
GEOMETRY_VERSION = 'v2'


@lru_cache(maxsize=1)
def shaft_chart():
    base = Path(__file__).resolve().parents[1]
    for folder in (base.parents[3], base.parents[1] / 'anatomical_gps_unified_20261126'):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    from NMI_idea.experiments.anatomical_gps_unified_20261126.reader.harmonic_pullback import HarmonicPullback
    from sim.smplx_dynamic_atlas import SMPLXLegKinematics

    # This is the neutral SMPL-X material atlas, with no vascular graph or case truth.
    kinematics = SMPLXLegKinematics()
    chart = HarmonicPullback(kinematics)
    # Keep the actual neutral right-leg skin vertices beside the volume chart.  The
    # extension envelope is fit from this public surface, not from private
    # vascular/case data or from a synthetic point cloud.
    chart.neutral_surface_mm = kinematics._neutral.vertices_m * 1000.
    return chart


@dataclass(frozen=True)
class ProximalChart:
    top: float
    centre: np.ndarray
    axis_slope: np.ndarray
    radial_limit: float
    radius0: float
    low: np.ndarray
    high: np.ndarray
    theta0: float
    angular_sign: float
    h0: float
    h_slope: float
    depth0: float
    depth_slope: float

    def radial(self, points):
        return points[..., (0, 2)] - self.centre - (points[..., 1] - self.top)[..., None] * self.axis_slope

    def ramp(self, points, extended):
        axial = (points[..., 1] - self.top) / (EXTENSION_MAX_Y_MM - self.top)
        radius = np.linalg.norm(self.radial(points), axis=-1)
        outside = np.maximum(self.low - points[..., (0, 2)], points[..., (0, 2)] - self.high).max(axis=-1)
        excess = np.maximum(radius - self.radial_limit, outside) / EXTENSION_ENVELOPE_MARGIN_MM
        return np.where(extended, np.clip(np.maximum(axial, excess), 0., 1.), 0.).astype(np.float32)


def _extension_parameters(chart):
    """Fit one angular gauge, axial slope and depth scale from the neutral top ring."""
    cached = getattr(chart, '_proximal_chart', None)
    if cached is not None:
        return cached
    volume = np.asarray(chart.world_vertices_mm, dtype=np.float64)
    top = float(volume[:, 1].max())
    surface = np.asarray(getattr(chart, 'neutral_surface_mm', volume), dtype=np.float64)
    if hasattr(chart, 'neutral_surface_mm'):
        surface = surface[surface[:, 0] <= 0.]
    belt = surface[(surface[:, 1] >= top - 20.) & (surface[:, 1] <= EXTENSION_MAX_Y_MM)]
    ring = belt[np.abs(belt[:, 1] - top) <= 18.]
    if len(ring) < 4:
        ring = volume[volume[:, 1] >= top - 18.]
    if len(belt) < 4:
        belt = ring
    centre = np.median(ring[:, (0, 2)], axis=0)
    # Each section contributes one centre so a densely tessellated skin patch
    # cannot pull the fitted axis toward a particular contact window.
    levels, centres = [], []
    for height in np.arange(top, EXTENSION_MAX_Y_MM + 1., 15.):
        section = belt[np.abs(belt[:, 1] - height) <= 9., :][:, (0, 2)]
        if len(section) >= 4:
            levels.append(height - top)
            centres.append(.5 * (section.min(0) + section.max(0)))
    axis = (np.linalg.lstsq(np.column_stack((np.ones(len(levels)), levels)), centres, rcond=None)[0][1]
            if len(levels) >= 2 else np.zeros(2))
    radius0 = max(1., float(np.linalg.norm(ring[:, (0, 2)] - centre, axis=-1).mean()))
    radial_limit = float(np.linalg.norm(belt[:, (0, 2)] - centre
                                       - (belt[:, 1] - top)[:, None] * axis, axis=-1).max())

    points = np.asarray(chart._base_world)
    top_cells = points[:, 1] >= top - 20.
    if not top_cells.any():
        top_cells[points[:, 1].argmax()] = True
    points = points[top_cells]
    labels = np.asarray(chart._base_label)[top_cells]
    ds = np.asarray(chart._jacobian)[top_cells]
    dy = points[:, 1] - top
    radial = points[:, (0, 2)] - centre - dy[:, None] * axis
    angle = np.arctan2(radial[:, 1], radial[:, 0])
    gauges = [np.exp(1j * (labels[:, 0] - sign * angle)).mean() for sign in (1., -1.)]
    orientation = int(np.argmax(np.abs(gauges)))
    along = np.array([-axis[0], 1., -axis[1]])
    h_slope = float(np.median(ds[:, 1] @ along))
    radius_delta = np.linalg.norm(radial, axis=-1) - radius0
    depth0, depth_slope = np.linalg.lstsq(
        np.column_stack((np.ones(len(radius_delta)), radius_delta)), labels[:, 2], rcond=None,
    )[0]
    fitted = ProximalChart(top, centre, axis, max(radial_limit, radius0), radius0,
                          belt[:, (0, 2)].min(0), belt[:, (0, 2)].max(0),
                          float(np.angle(gauges[orientation])), (1., -1.)[orientation],
                          float(np.median(labels[:, 1] - dy * h_slope)), h_slope,
                          float(depth0), float(depth_slope))
    chart._proximal_chart = fitted
    return fitted


def _extend_labels(chart, extension, points):
    radial = extension.radial(points)
    radius = np.linalg.norm(radial, axis=-1)
    dy = points[:, 1] - extension.top
    theta = extension.theta0 + extension.angular_sign * np.arctan2(radial[:, 1], radial[:, 0])
    label = np.column_stack((theta, extension.h0 + dy * extension.h_slope,
                             extension.depth0 + extension.depth_slope * (radius - extension.radius0)))
    derivative = np.zeros((len(points), 3, 3), dtype=np.float64)
    derivative[:, 0, 0] = -extension.angular_sign * radial[:, 1] / radius ** 2
    derivative[:, 0, 2] = extension.angular_sign * radial[:, 0] / radius ** 2
    derivative[:, 2, 0] = extension.depth_slope * radial[:, 0] / radius
    derivative[:, 2, 2] = extension.depth_slope * radial[:, 1] / radius
    derivative[:, :, 1] = -derivative[:, :, (0, 2)] @ extension.axis_slope
    derivative[:, 1, 1] = extension.h_slope

    # Where the transported point meets the true atlas cap, keep its exact
    # value at the stitch and blend into the fitted cylinder over the first
    # 20 mm. Most echoes lie above this matching belt and use the single
    # smooth gauge directly. A strict tetrahedron hit is never overwritten.
    close = np.flatnonzero(dy < BOUNDARY_BLEND_MM)
    if not len(close):
        return label, derivative
    cap = points[close].copy()
    cap[:, (0, 2)] -= dy[close, None] * extension.axis_slope
    cap[:, 1] = extension.top
    strict_label, strict_jac, valid = chart.encode(cap)
    ids = close[valid]
    if len(ids):
        jac = strict_jac[valid].copy()
        jac[:, :, 1] -= jac[:, :, (0, 2)] @ extension.axis_slope
        angle_delta = strict_label[valid] + dy[ids, None] * strict_jac[valid, :, 1] - label[ids]
        angle_delta[:, 0] = (angle_delta[:, 0] + np.pi) % (2. * np.pi) - np.pi
        fraction = dy[ids] / BOUNDARY_BLEND_MM
        weight = 1. - fraction ** 2 * (3. - 2. * fraction)
        slope = -6. * fraction * (1. - fraction) / BOUNDARY_BLEND_MM
        label[ids] += weight[:, None] * angle_delta
        derivative[ids] += weight[:, None, None] * (jac - derivative[ids])
        derivative[ids, :, 1] += slope[:, None] * angle_delta
    return label, derivative


def plausible_chart(points, valid, *, return_extrapolated=False, allow_extension=True):
    """Evaluate the neutral chart and its smooth proximal continuation.

    The default three-value return preserves the original helper API.  The
    optional fourth mask identifies extension points for uncertainty inflation.
    """
    points = np.asarray(points)
    labels = np.zeros(points.shape, np.float32)
    jacobian = np.zeros((*points.shape, 3), np.float32)
    supported = np.zeros(points.shape[:-1], bool)
    extrapolated = np.zeros(points.shape[:-1], bool)
    chart = shaft_chart()
    low = chart.world_vertices_mm.min(axis=0)
    high = chart.world_vertices_mm.max(axis=0)
    eligible = valid & np.isfinite(points).all(-1) & ((points >= low) & (points <= high)).all(-1)
    flat = np.flatnonzero(eligible)
    source = points.reshape(-1, 3)
    for offset in range(0, len(flat), 4096):
        ids = flat[offset:offset + 4096]
        label, derivative, support = chart.encode(source[ids])
        good = ids[support]
        labels.reshape(-1, 3)[good] = label[support]
        jacobian.reshape(-1, 3, 3)[good] = derivative[support]
        supported.reshape(-1)[good] = True
    if not allow_extension:
        if return_extrapolated:
            return labels, jacobian, supported, extrapolated
        return labels, jacobian, supported
    # The continuation uses only the public neutral chart top ring.
    proximal = _extension_parameters(chart)
    flat_valid = np.isfinite(source).all(-1) & np.asarray(valid).reshape(-1)
    extension = (
        flat_valid & ~supported.reshape(-1)
        & (source[:, 1] > proximal.top)
        & (source[:, 1] <= EXTENSION_MAX_Y_MM)
    )
    radius = np.linalg.norm(proximal.radial(source), axis=1)
    # Use the public-neutral cylindrical hip envelope around the fitted proximal
    # axis so strongly rotated/abducted medial thigh echoes inside radial_limit
    # are not artificially clipped by the sagittal X=0 midline.
    extension &= (radius <= proximal.radial_limit + EXTENSION_ENVELOPE_MARGIN_MM) & (radius >= 1.)
    extension_ids = np.flatnonzero(extension)
    if len(extension_ids):
        extended_label, extended_jac = _extend_labels(chart, proximal, source[extension_ids])
        labels.reshape(-1, 3)[extension_ids] = extended_label
        jacobian.reshape(-1, 3, 3)[extension_ids] = extended_jac
        supported.reshape(-1)[extension_ids] = True
        extrapolated.reshape(-1)[extension_ids] = True
    if return_extrapolated:
        return labels, jacobian, supported, extrapolated
    return labels, jacobian, supported


def projected_shaft(public, valid, *, geometry_version=GEOMETRY_VERSION):
    """Cache strict chart phases and projected measurement covariance per return."""
    if geometry_version not in ('v1', GEOMETRY_VERSION):
        raise ValueError(f'Unsupported reader geometry version: {geometry_version}')
    frequencies = FREQUENCIES if geometry_version == GEOMETRY_VERSION else LEGACY_FREQUENCIES
    echo = public['echo']
    source = np.asarray(public['neutral_xyz'])
    label, jacobian, support, extrapolated = plausible_chart(
        source, valid, return_extrapolated=True, allow_extension=geometry_version == GEOMETRY_VERSION,
    )
    jac = np.einsum('li,...ij->...lj', frequencies, jacobian, optimize=True).astype(np.float32)
    pose_basis = np.einsum('bsij,bsafjk->bsafik', public['neutral_rotation'], public['axes'],
                           optimize=True).astype(np.float32)
    beam_jac = np.einsum('...klj,...ji->...kli', jac, pose_basis, optimize=True)
    depth = np.clip(echo[..., 4], 0., 75.) / 75.
    quality = np.clip(1. - np.abs(echo[..., 3]) / 25., 0., 1.)
    # Declared observation error varies with depth and visibility. Common registration
    # error is handled separately at the pair level, only after acquiring a prefix.
    sigma = np.stack((1.4 + .8 * depth, .9 + .8 * depth, 1.2 + 1.2 * depth), axis=-1)
    sigma *= 1. + .5 * (1. - quality[..., None])
    variance = (beam_jac ** 2 * sigma[..., None, :] ** 2).sum(-1)
    # The extension uncertainty is an uncertainty in the public world point,
    # not a fixed phase variance.  Propagate it through every material phase
    # gradient and ramp it from zero at the strict chart boundary.  This keeps
    # the covariance continuous as a point leaves the supported atlas.
    if geometry_version == GEOMETRY_VERSION:
        proximal = _extension_parameters(shaft_chart())
        echo_ramp = proximal.ramp(source, extrapolated)
    else:
        echo_ramp = np.zeros_like(extrapolated, dtype=np.float32)
    # Legacy bundles retain the strict chart covariance and frequency basis;
    # their extrapolation mask is always false because v1 never exposed the
    # proximal continuation.  New v2 bundles receive the propagated ramp.
    if geometry_version == GEOMETRY_VERSION:
        variance += (EXTENSION_SIGMA_MM * echo_ramp[..., None]) ** 2 * np.square(jac).sum(-1)
    anchor_label, anchor_jacobian, anchor_support, anchor_extrapolated = plausible_chart(
        np.asarray(public['anchor_neutral']), np.asarray(public['anchor_valid'], bool),
        return_extrapolated=True, allow_extension=geometry_version == GEOMETRY_VERSION,
    )
    anchor_jac = np.einsum('li,bik->blk', frequencies, anchor_jacobian, optimize=True)
    if geometry_version == GEOMETRY_VERSION:
        anchor_ramp = proximal.ramp(np.asarray(public['anchor_neutral']), anchor_extrapolated)
    else:
        anchor_ramp = np.zeros_like(anchor_extrapolated, dtype=np.float32)
    return (
        (label @ frequencies.T).astype(np.float32), jac, variance.astype(np.float32), support,
        (anchor_label @ frequencies.T).astype(np.float32), anchor_jac.astype(np.float32), anchor_support,
        extrapolated.astype(bool), anchor_extrapolated.astype(bool),
        echo_ramp, anchor_ramp,
    )


def relative_ipe(phase_a, phase_b, jac_a, jac_b, variance_a, variance_b,
                 support, sigma_a, sigma_b, shared):
    """Gaussian relative Fourier moments with shared registration cross terms.

    Registration is a public smooth residual model. The isotropic local
    covariance is sigma squared and two endpoints share an exponentially
    decaying fraction of it. In contrast to adding marginal variances, this
    cancels common drift for identical local maps in the same physical frame.
    """
    reg_a = jac_a * sigma_a[..., None, None]
    reg_b = jac_b * torch.as_tensor(sigma_b, dtype=jac_b.dtype, device=jac_b.device)[..., None, None]
    variance = variance_a + variance_b
    variance = variance + reg_a.square().sum(-1) + reg_b.square().sum(-1)
    variance = variance - 2. * shared[..., None] * (reg_a * reg_b).sum(-1)
    attenuation = torch.exp(-.5 * variance.clamp_min(0.)) * support[..., None]
    phase = phase_a - phase_b
    return torch.cat((support[..., None], attenuation * phase.sin(), attenuation * phase.cos()), dim=-1)


def absolute_ipe(phase, jacobian, variance, support, residual):
    """Material Fourier moments for one echo in the neutral chart."""
    attenuation = torch.exp(
        -.5 * (variance + jacobian.square().sum(-1) * residual[..., None].square()).clamp_min(0.),
    ) * support[..., None]
    return torch.cat((support[..., None], attenuation * phase.sin(), attenuation * phase.cos()), dim=-1)


def kirchhoff_spectrum(conductance, length):
    """Heat and diffusion features from the metric-graph FEM eigenproblem.

    Each positive public edge contributes the two-node stiffness divided by
    length and half its weighted length to each endpoint mass. Vertices share
    a single value across incident edges, yielding Kirchhoff flux balance.
    Diagonals of spectral heat kernels are invariant to sign and any basis
    rotation in a repeated eigenspace. Off-diagonal diffusion is used for
    association and is zero on isolated vertices.
    """
    with torch.no_grad():
        stiffness_edge = conductance / length.clamp_min(1.)
        degree = stiffness_edge.sum(-1)
        support = degree > 1.e-7
        mass = (.5 * conductance * length).sum(-1).clamp_min(1.e-5)
        inverse_root = mass.rsqrt()
        normalized = (
            torch.diag_embed(degree) - stiffness_edge
        ) * inverse_root[..., :, None] * inverse_root[..., None, :]
        n = normalized.shape[-1]
        identity = torch.eye(n, dtype=normalized.dtype, device=normalized.device)
        isolated = ~support
        normalized = normalized.masked_fill(isolated[..., :, None], 0.)
        normalized = normalized.masked_fill(isolated[..., None, :], 0.)
        pad = 10. + 1.e-3 * torch.arange(n, dtype=normalized.dtype, device=normalized.device)
        normalized = normalized + torch.diag_embed(isolated * pad)
        normalized = normalized + identity * 1.e-6
        # mm^-2 to cm^-2 keeps the heat scales inspectable.
        eigenvalue, eigenvector = torch.linalg.eigh(normalized.float() * 100.)
        scales = normalized.new_tensor([.04, .16, .64, 2.56, 10.24])
        heat = torch.exp(-eigenvalue.clamp_min(0.)[..., None] * scales)
        diagonal = (eigenvector.square() @ heat) * support[..., None]
        diffusion = (eigenvector * heat[..., 2].unsqueeze(-2)) @ eigenvector.transpose(-1, -2)
        diffusion = diffusion * support[..., :, None] * support[..., None, :]
        return torch.cat((support[..., None], diagonal.to(conductance)), dim=-1), diffusion.to(conductance)

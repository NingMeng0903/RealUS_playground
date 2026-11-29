"""Public shaft pullback and Kirchhoff spectral features for anonymous echoes."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch


# Integer angular harmonics are continuous across the chart seam. Both other
# harmonic coordinates are dimensionless.
FREQUENCIES = np.repeat(np.eye(3), 2, axis=0) * np.asarray([1., 2., 8., 16., 1., 2.])[:, None]
IPE_WIDTH = 1 + 2 * len(FREQUENCIES)
SPECTRAL_WIDTH = 6


@lru_cache(maxsize=1)
def shaft_chart():
    base = Path(__file__).resolve().parents[1]
    for folder in (base.parents[3], base.parents[1] / 'anatomical_gps_unified_20261126'):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    from NMI_idea.experiments.anatomical_gps_unified_20261126.reader.harmonic_pullback import HarmonicPullback
    from sim.smplx_dynamic_atlas import SMPLXLegKinematics

    # This is the neutral SMPL-X material atlas, with no vascular graph or case truth.
    return HarmonicPullback(SMPLXLegKinematics())


def plausible_chart(points, valid):
    """Evaluate the strict inverse only for finite points inside the atlas bounds."""
    points = np.asarray(points)
    labels = np.zeros(points.shape, np.float32)
    jacobian = np.zeros((*points.shape, 3), np.float32)
    supported = np.zeros(points.shape[:-1], bool)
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
    return labels, jacobian, supported


def projected_shaft(public, valid):
    """Cache strict chart phases and projected measurement covariance per return."""
    echo = public['echo']
    source = np.asarray(public['neutral_xyz'])
    label, jacobian, support = plausible_chart(source, valid)
    jac = np.einsum('li,...ij->...lj', FREQUENCIES, jacobian, optimize=True).astype(np.float32)
    pose_basis = np.einsum('bsij,bsafjk->bsafik', public['neutral_rotation'], public['axes'],
                           optimize=True).astype(np.float32)
    beam_jac = np.einsum('...klj,...ji->...kli', jac, pose_basis, optimize=True)
    depth = np.clip(echo[..., 4], 0., 65.) / 65.
    quality = np.clip(1. - np.abs(echo[..., 3]) / 27., 0., 1.)
    # Declared observation error varies with depth and visibility. Common registration
    # error is handled separately at the pair level, only after acquiring a prefix.
    sigma = np.stack((1.4 + .8 * depth, .9 + .8 * depth, 1.2 + 1.2 * depth), axis=-1)
    sigma *= 1. + .5 * (1. - quality[..., None])
    variance = (beam_jac ** 2 * sigma[..., None, :] ** 2).sum(-1)
    anchor_label, anchor_jacobian, anchor_support = plausible_chart(
        np.asarray(public['anchor_neutral']), np.asarray(public['anchor_valid'], bool)
    )
    anchor_jac = np.einsum('li,bik->blk', FREQUENCIES, anchor_jacobian, optimize=True)
    return (
        (label @ FREQUENCIES.T).astype(np.float32), jac, variance.astype(np.float32), support,
        (anchor_label @ FREQUENCIES.T).astype(np.float32), anchor_jac.astype(np.float32), anchor_support,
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
        # mm^-2 to cm^-2 keeps the heat scales inspectable.
        eigenvalue, eigenvector = torch.linalg.eigh(normalized.float() * 100.)
        scales = normalized.new_tensor([.04, .16, .64, 2.56, 10.24])
        heat = torch.exp(-eigenvalue.clamp_min(0.)[..., None] * scales)
        diagonal = (eigenvector.square() @ heat) * support[..., None]
        diffusion = (eigenvector * heat[..., 2].unsqueeze(-2)) @ eigenvector.transpose(-1, -2)
        diffusion = diffusion * support[..., :, None] * support[..., None, :]
        return torch.cat((support[..., None], diagonal.to(conductance)), dim=-1), diffusion.to(conductance)

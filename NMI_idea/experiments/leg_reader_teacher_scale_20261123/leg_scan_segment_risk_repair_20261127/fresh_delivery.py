"""Public final-pulse association and material-relative delivery features."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
import torch
from torch import nn


PHYSICAL_SCALES = np.array([5., 12., 5.])
FREQUENCIES = (np.eye(3)[:, None, :] * np.array([1., 2., 4.])[None, :, None]).reshape(-1, 3)
MEASUREMENT_COV = np.diag([2.3 ** 2, 1.8 ** 2])
CLASSES = ('target', 'other_vessel', 'merged', 'clutter')
RELATIVE_WIDTH = 44
DESIGN_WIDTH = 13 + 2 * RELATIVE_WIDTH + 5


@dataclass(frozen=True)
class Echoes:
    addresses: np.ndarray
    features: np.ndarray
    prior: np.ndarray
    per_pulse_score: np.ndarray
    support: np.ndarray
    material_supported: np.ndarray


class HarmonicTetraField:
    """Inverse and local Jacobian of the sealed neutral shaft tetrahedra.

    The public leg simulator and canonical asset share the neutral template
    axes. This is a simulator material prior, with no patient registration.
    Queries outside the tetrahedra carry a missing feature mask.
    """

    def __init__(self, asset):
        with np.load(asset, allow_pickle=False) as data:
            tets = data['harmonic_tets']
            world = data['harmonic_vertices'][tets].astype(np.float64) * 1000.
            labels = np.column_stack((data['harmonic_theta'], data['harmonic_h'], data['harmonic_d']))[tets].astype(float)
        labels[:, :, 0] = labels[:, :1, 0] + _angles(labels[:, :, 0] - labels[:, :1, 0])
        origin = world[:, 0]
        matrix = (world[:, 1:] - origin[:, None]).transpose(0, 2, 1)
        volume = np.linalg.det(matrix)
        if not np.isfinite(volume).all() or np.any(volume <= 1.e-10):
            raise ValueError('shaft atlas contains nonpositive or degenerate tetrahedra')
        self.origin = origin
        self.inverse = np.linalg.inv(matrix)
        self.labels = labels[:, 0].copy()
        self.jacobians = (labels[:, 1:] - labels[:, :1]).transpose(0, 2, 1) @ self.inverse
        self.lower = world.min(axis=1)
        self.upper = world.max(axis=1)
        centers = world.mean(axis=1)
        # The maximum vertex radius also bounds the distance of every
        # convex combination to its tet center.
        self.radius = float(np.linalg.norm(world - centers[:, None], axis=-1).max()) + 1.e-6
        self.search = cKDTree(centers)

    def encode(self, point):
        indices = np.asarray(self.search.query_ball_point(point, self.radius, return_sorted=True), dtype=int)
        valid = np.all((point >= self.lower[indices] - 1.e-6) & (point <= self.upper[indices] + 1.e-6), axis=1)
        indices = indices[valid]
        if not len(indices):
            return None
        offsets = point - self.origin[indices]
        tail = np.einsum('nij,nj->ni', self.inverse[indices], offsets)
        bary = np.column_stack((1. - tail.sum(axis=1), tail))
        margin = bary.min(axis=1)
        inside = margin >= -1.e-7
        if not inside.any():
            return None
        ids = indices[inside]
        labels = self.labels[ids] + np.einsum('nij,nj->ni', self.jacobians[ids], offsets[inside])
        discrepancy = labels - labels[:1]
        discrepancy[:, 0] = _angles(discrepancy[:, 0])
        if np.any(abs(discrepancy) > 1.e-7):
            return None
        best = int(np.argmax(margin[inside]))
        return labels[best], self.jacobians[ids[best]]


def pulse_assignment(logits, dustbin=-2.0):
    """Partial Sinkhorn on one pulse, with capacity one per track or merge.

    Dustbin has enough mass for all unmatched echoes. Scores are soft
    correspondences used as features, with no contributor labels in the API.
    """
    n, k = logits.shape
    if n == 0:
        return np.empty((0, k + 1))
    costs = np.full((n + 1, k + 1), dustbin, dtype=float)
    costs[:n, :k] = logits
    rows = np.log([*np.ones(n), k])
    cols = np.log([*np.ones(k), n])
    v = np.zeros(k + 1)
    for _ in range(48):
        u = rows - logsumexp(costs + v, axis=1)
        v = cols - logsumexp(costs + u[:, None], axis=0)
    return np.exp(costs + u[:, None] + v)[:n]


def per_pulse_support(world, pulses, count):
    differences = world[:, None] - world[None]
    score = np.exp(-.5 * np.sum(differences ** 2, axis=-1) / 3.5 ** 2)
    score *= pulses[:, None] != pulses
    by_pulse = np.stack([score[:, pulses == pulse].max(axis=1, initial=0.) for pulse in range(count)], axis=1)
    return by_pulse.sum(axis=1) / max(count - 1, 1), by_pulse.max(axis=1)


def _mixture(belief, anchors):
    """Keep spatial covariance within each track, including atlas-mode spread."""
    hypotheses = {}
    offset = 0
    counts = belief.get('objects', ())
    covariances = belief.get('center_covariance')
    tangent_covariance = belief.get('tangent_covariance')
    for name, count in counts:
        part = slice(offset, offset + count)
        offset += count
        weights = np.asarray(belief['weights'][part], dtype=float)
        if weights.sum() <= 1.e-12:
            continue
        weights /= weights.sum()
        means = np.asarray(belief['centers'][part], dtype=float)
        center = weights @ means
        tangent = weights @ np.asarray(belief['tangents'][part], dtype=float)
        cov = (means - center).T @ ((means - center) * weights[:, None])
        cov += (np.diag([3.5 ** 2, .5 ** 2, 3.5 ** 2]) if covariances is None
                else np.einsum('n,nij->ij', weights, np.asarray(covariances[part])))
        directions = np.asarray(belief['tangents'][part], dtype=float) - tangent
        tc = directions.T @ (directions * weights[:, None])
        if tangent_covariance is not None:
            tc += np.einsum('n,nij->ij', weights, np.asarray(tangent_covariance[part]))
        hypotheses[name] = (center, tangent, cov, tc)
    for name, anchor in zip(('A', 'B'), anchors):
        if name in belief.get('merged_anchors', ()):
            continue
        hypotheses.setdefault(name, (np.asarray(anchor['center']), np.asarray(anchor['tangent']),
                                      np.diag([5. ** 2, .5 ** 2, 5. ** 2]), np.zeros((3, 3))))
    if 'A' in hypotheses and 'B' not in hypotheses and belief.get('rivals'):
        center = hypotheses['A'][0]
        rival = min(belief['rivals'], key=lambda r: np.linalg.norm(r['center'] - center))
        hypotheses['B'] = (np.asarray(rival['center']), np.asarray(rival['tangent']),
                           np.diag([5. ** 2, .5 ** 2, 5. ** 2]), np.zeros((3, 3)))
    return hypotheses


def _intersect(track, origin, plane):
    center, tangent, covariance, tangent_cov = track
    normal = plane[:, 1]
    rate = tangent @ normal
    if abs(rate) < .20:
        return None
    project = np.eye(3) - np.outer(tangent, normal) / rate
    cut = project @ (center - origin)
    distance = ((center - origin) @ normal) / rate
    return cut, project @ (covariance + distance ** 2 * tangent_cov) @ project.T


def _angles(theta):
    return (theta + np.pi) % (2. * np.pi) - np.pi


def _ipe(mean, covariance):
    phase = FREQUENCIES @ mean
    variance = np.einsum('fi,ij,fj->f', FREQUENCIES, covariance, FREQUENCIES)
    attenuation = np.exp(-.5 * np.maximum(variance, 0.))
    return np.r_[attenuation * np.sin(phase), attenuation * np.cos(phase)]


def _harmonic(chart, contact, echo, projected, echo_cov, track_cov, neutral):
    """Transport endpoint noise through the strict shaft-chart query."""
    if chart is None or contact is None:
        return np.zeros(19)
    basis = np.asarray(contact['basis'])
    # The virtual TCP basis flips the depth axis on this atlas. Use the
    # simulator's inward normal for signed physical depth.
    transform = np.column_stack((basis[:, 0], basis[:, 1], neutral[:, 2]))
    center = np.r_[contact['xy_mm'], 0.]
    delta = .1 * np.eye(3)
    points = center + np.stack((echo, projected)) @ transform
    queries = (points[:, None] + np.r_[np.zeros((1, 3)), delta, -delta]).reshape(-1, 3)
    try:
        coordinates = chart.xi(queries)
        chart.world_from_xi(coordinates)
    except ValueError:
        return np.zeros(19)
    coords = coordinates.reshape(2, 7, 3)
    gradient = coords[:, 1:4] - coords[:, 4:7]
    gradient[..., 0] = _angles(gradient[..., 0])
    gradient = gradient.transpose(0, 2, 1) @ transform.T / .2
    mean = coords[0, 0] - coords[1, 0]
    mean[0] = _angles(mean[0])
    covariance = (gradient[0] @ echo_cov @ gradient[0].T
                  + gradient[1] @ track_cov @ gradient[1].T)
    return np.r_[1., _ipe(mean * [1., 8., 2.], covariance * np.outer([1., 8., 2.], [1., 8., 2.]))]


def _registered_ipe(echo_chart, track_chart, echo_cov, track_cov):
    if echo_chart is None or track_chart is None:
        return np.zeros(19)
    echo_xi, jac_echo = echo_chart
    track_xi, jac_track = track_chart
    scale = np.array([4., 24., 3.])
    mean = echo_xi - track_xi
    mean[0] = _angles(mean[0])
    covariance = jac_echo @ echo_cov @ jac_echo.T + jac_track @ track_cov @ jac_track.T
    return np.r_[1., _ipe(mean * scale, covariance * np.outer(scale, scale))]


def _relative(echo, projected, track_cov, echo_cov, neutral, registered):
    transform = neutral / PHYSICAL_SCALES
    delta = (echo - projected) @ transform
    covariance = transform.T @ (echo_cov + track_cov) @ transform
    feature = np.r_[1., delta, np.sqrt(np.diag(covariance).clip(min=0.)), _ipe(delta, covariance), registered]
    return feature, bool(registered[0])


def _echo_inputs(plane, xy, origin, tracks):
    axes = plane[:, (0, 2)]
    projected = [_intersect(tracks[name], origin, plane) if name in tracks else None for name in ('A', 'B')]
    logits = np.full((len(xy), 3), -24.)
    for index, track in enumerate(projected):
        if track is None:
            continue
        center, cov = track
        residual = xy - center @ axes
        plane_cov = MEASUREMENT_COV + axes.T @ cov @ axes
        logits[:, index] = -.5 * np.einsum('ni,ij,nj->n', residual, np.linalg.inv(plane_cov), residual)
        logits[:, index] -= .5 * np.linalg.slogdet(plane_cov / 9.)[1]
    separation = 30.
    if all(track is not None for track in projected):
        a, b = [track[0] @ axes for track in projected]
        separation = np.linalg.norm(a - b)
        if separation <= 7.:
            midpoint = xy - (a + b) / 2.
            logits[:, 2] = -.5 * (np.sum(midpoint ** 2, axis=1) / 3.5 ** 2 + (separation / 4.7) ** 2)
    return projected, logits, separation


def features(packet, belief, anchors, neutral, chart=None):
    """Construct candidates using only the submitted public echo packet."""
    frames = packet['frames']
    origin = np.asarray(packet['origin_mm'])
    contact = packet['material_contact']
    tracks = _mixture(belief, anchors)
    probabilities = np.asarray(belief.get('anchor_probabilities', belief['probabilities']))
    addresses, rows, priors, world, support, chart_flags, assignments = [], [], [], [], [], [], []
    for pulse, frame in enumerate(frames):
        quality = frame['quality']
        xy = np.asarray(frame['image_mm']).reshape(-1, 2)
        if not len(xy):
            continue
        plane = np.asarray(frame['plane'])
        projected, logits, separation = _echo_inputs(plane, xy, origin, tracks)
        track_charts = [chart.encode(origin + t[0]) if isinstance(chart, HarmonicTetraField) and t is not None
                        else None for t in projected]
        assignment = pulse_assignment(logits)
        axes = plane[:, (0, 2)]
        echo_cov = axes @ MEASUREMENT_COV @ axes.T
        for slot in np.flatnonzero((quality >= .35) & (np.abs(xy[:, 0]) <= 9.)):
            echo = axes @ xy[slot]
            addresses.append((pulse, slot))
            world.append(echo)
            support.append(.45 * quality - .50 * abs(xy[slot, 0]) / 9.)
            a = assignment[slot]
            assignments.append(a)
            priors.append(np.clip(a[:2] @ probabilities[:2] + .25 * probabilities[2], .01, .99))
            local = [quality, xy[slot, 0] / 9., xy[slot, 1] / 40., pulse / max(1, len(frames) - 1),
                     packet['station'] / 160., separation / 30., *probabilities, *a]
            chart_ok = False
            echo_chart = chart.encode(origin + echo) if isinstance(chart, HarmonicTetraField) else None
            for track, track_chart in zip(projected, track_charts, strict=True):
                if track is None:
                    local.extend(np.zeros(RELATIVE_WIDTH))
                    continue
                if isinstance(chart, HarmonicTetraField):
                    registered = _registered_ipe(echo_chart, track_chart, echo_cov, track[1])
                else:
                    registered = _harmonic(chart, contact, echo, track[0], echo_cov, track[1], neutral)
                rel, supported = _relative(echo, *track, echo_cov, neutral, registered)
                local.extend(rel)
                chart_ok |= supported
            rows.append(local)
            chart_flags.append(chart_ok)
    if not rows:
        return Echoes(np.empty((0, 2), dtype=int), np.empty((0, DESIGN_WIDTH)), np.empty(0), np.empty(0),
                      np.empty(0), np.empty(0, dtype=bool))
    addresses = np.asarray(addresses)
    pulses = addresses[:, 0]
    mean_support, max_support = per_pulse_support(np.asarray(world), pulses, len(frames))
    # Each pulse contributes at most one soft match to each track, before
    # normalizing across view repetitions.
    assignment = np.asarray(assignments)
    persistent = np.stack([assignment[pulses == pulse].max(axis=0, initial=0.)
                           for pulse in range(len(frames))]).mean(axis=0)[:3]
    design = np.column_stack((rows, mean_support, max_support, assignment[:, :3] * persistent))
    return Echoes(addresses, design.astype(np.float32), np.asarray(priors, dtype=np.float32),
                  np.asarray(support) + .55 * mean_support, max_support, np.asarray(chart_flags))


class DeliveryHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.12),
                                     nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, len(CLASSES)))

    def forward(self, features, prior):
        logits = self.network(features)
        shift = .5 * torch.logit(prior)
        return logits + torch.stack((shift, torch.zeros_like(shift), torch.zeros_like(shift),
                                     torch.zeros_like(shift)), dim=-1)


def classify_label(label):
    return 0 if label == 0 else 2 if label == -2 else 3 if label == -1 else 1

"""v16 public A/B association, correlated geometry, and separation-aware planning."""
from dataclasses import dataclass

import numpy as np

import run_v16 as legacy
import segment_v16 as segment


AR1_RHO = .78
IMAGE_NOISE_MM = np.array([2.3, 1.8])
MERGE_SCALE_MM = 4.7
UNCERTAINTY_SIGMA = 2.


@dataclass(frozen=True)
class RepairedBelief:
    base: segment.Belief
    center_covariance: np.ndarray
    tangent_covariance: np.ndarray
    n_effective: tuple
    evidence_objects: tuple
    rivals: tuple
    anchor_audit: dict

    def as_dict(self):
        return {'base': legacy.record_belief(self.base), 'center_covariance': self.center_covariance.tolist(),
                'tangent_covariance': self.tangent_covariance.tolist(), 'n_effective': self.n_effective,
                'evidence_objects': self.evidence_objects, 'rivals': self.rivals, 'anchor_audit': self.anchor_audit}


def _correlation(ticks, rho=AR1_RHO):
    return rho ** np.abs(ticks[:, None] - ticks[None, :])


def _fit_covariance(surface, public, rows, station, center, tangent):
    # Match the frozen fit's public address deduplication and axial weights.
    site = public['stations'][rows]
    addresses = np.c_[np.rint(2. * site), np.rint(public['sectors'][rows])]
    order = np.argsort(-public['quality'][rows], kind='stable')
    _, chosen = np.unique(addresses[order], axis=0, return_index=True)
    rows = rows[order[chosen]]
    y = np.interp(public['stations'][rows], np.arange(len(surface.y)), surface.y) - surface.y[station]
    w = (.2 + public['quality'][rows]) * np.exp(-.5 * (y / 18.) ** 2)
    w /= w.sum()
    y_bar = w @ y
    metric = _correlation(public['frames'][rows].astype(float))
    n_eff = 1. / (w @ metric @ w)
    slope_coeff = w * (y - y_bar) / (w @ (y - y_bar) ** 2 + 100.)
    center_coeff = w - y_bar * slope_coeff
    # Propagate the lateral/depth noise along each public sector's plane.
    plane = np.stack([segment.base_frame(a)[:, (0, 2)] for a in public['sectors'][rows]])
    measurement = plane * IMAGE_NOISE_MM

    def covariance(coeff):
        effects = measurement * coeff[:, None, None]
        return np.einsum('ij,imk,jnk->mn', metric, effects, effects, optimize=True)

    projected = center + y[:, None] * tangent / tangent[1]
    observed = np.column_stack((public['points'][rows, 0], y + surface.y[station], public['points'][rows, 1]))
    delta = observed - projected
    scatter = delta.T @ (w[:, None] * delta) / max(1., n_eff)
    center_cov = covariance(center_coeff) + scatter + np.diag([.8 ** 2, .4 ** 2, .8 ** 2])
    unit_jacobian = (np.eye(3) - np.outer(tangent, tangent)) * tangent[1]
    slope_cov = covariance(slope_coeff) + np.diag([.035 ** 2, 0., .035 ** 2])
    return center_cov, unit_jacobian @ slope_cov @ unit_jacobian.T, float(n_eff)


def _associate(read, surface, station, keys, reference):
    public, decision = read.public, read.decision
    anchors = legacy._lookup_rows(public, keys)
    ids = np.asarray(decision['object_id'])
    probabilities = decision['candidate_probability']
    roles = decision['role_posterior']
    region = public['regions'][anchors[0]]
    rows = np.flatnonzero((public['regions'] == region) & (abs(public['stations'] - station) <= 6.))
    centers, directions = map(np.stack, zip(*reference))
    y = np.interp(public['stations'][rows], np.arange(len(surface.y)), surface.y)
    predict = centers[None] + (y[:, None, None] - centers[:, 1:2]) * (directions / directions[:, 1:2])[None]
    distance = np.linalg.norm(public['points'][rows, None] - predict[..., (0, 2)], axis=-1)
    labels = ('A', 'B')[:len(keys)]
    group_ids = np.unique(ids[rows])
    weights = np.zeros(len(anchors))
    fits = [[] for _ in keys]
    sources = [set() for _ in keys]
    audit = {'shared_object': len(keys) == 2 and bool(ids[anchors[0]] == ids[anchors[1]]),
             'merged_anchors': [], 'conflicting_anchors': False}
    if audit['shared_object']:
        delta = centers[1] - centers[0]
        overlap = np.sqrt(roles[anchors[0]] * roles[anchors[1]]).sum()
        same_curve = (np.linalg.norm(delta - directions[0] * (delta @ directions[0])) <= 4.5
                      and directions[0] @ directions[1] >= np.cos(np.deg2rad(30.)) and overlap >= .65)
        audit.update({'role_overlap': float(overlap), 'conflicting_anchors': not bool(same_curve),
                      'merged_anchors': ['B'] if same_curve else []})
    for object_id in group_ids:
        mask = ids[rows] == object_id
        local = rows[mask]
        distances = distance[mask]
        pinned = np.flatnonzero(ids[anchors] == object_id).tolist()
        mass = float(np.max(probabilities[local]))
        if not pinned:
            score = np.average(distances, axis=0, weights=.2 + public['quality'][local])
            if audit['merged_anchors']:
                score[0] = min(score)
                score[1] = np.inf
            order = np.argsort(score, kind='stable')
            if score[order[0]] > 5.5 or (len(order) == 2 and score[order[1]] - score[order[0]] < 1.75):
                continue
            pinned = [int(order[0])]
        if len(pinned) == 2 and audit['merged_anchors']:
            partitions = [(0, distances.min(axis=1) <= 8., mass)]
        elif len(pinned) == 2:
            # Preserve two modes for a genuine conflict and charge this one
            # reader probability at most once.
            assigned = np.argmin(distances, axis=1)
            partitions = [(i, (assigned == i) & (distances[:, i] <= 8.), mass / 2.) for i in pinned]
        else:
            i = pinned[0]
            cut = distances.min(axis=1) if audit['merged_anchors'] and i == 0 else distances[:, i]
            partitions = [(i, cut <= 8., mass)]
        for i, keep, share in partitions:
            if keep.any() and share > 1.e-9:
                weights[i] += share
                fits[i].extend(local[keep])
                sources[i].add(int(object_id))
    if weights.sum() > 1. + 1.e-5:
        raise RuntimeError('one reader object entered the A/B posterior more than once')
    rivals = []
    for object_id in group_ids:
        local = rows[ids[rows] == object_id]
        plausibility = np.average(roles[local, :6].sum(axis=1), weights=.2 + public['quality'][local])
        if plausibility < .50:
            continue
        c, t = legacy._path_fit(surface, public, local, station)
        rivals.append({'object_id': int(object_id), 'center': c.mean(axis=0).tolist(),
                       'tangent': segment.unit(t.mean(axis=0)).tolist(), 'lumen_probability': float(plausibility)})
    return labels, weights, fits, sources, tuple(rivals), audit


def repair_belief(read, live, station, keys, reference):
    scan = live.scan
    surface = scan.env.scanner.surface
    labels, weights, fits, sources, rivals, audit = _associate(read, surface, station, keys, reference)
    atlas = scan.node.reader.w.reshape(len(surface.priors), -1).sum(axis=1)
    atlas = atlas / atlas.sum()
    centers, tangents, mass, groups, c_cov, t_cov, effective, source_sets = [], [], [], [], [], [], [], []
    for name, p, rows, ids in zip(labels, weights, fits, sources, strict=True):
        if not len(rows):
            continue
        rows = np.unique(rows)
        means, directions = legacy._path_fit(surface, read.public, rows, station)
        cc, tc, n_eff = _fit_covariance(surface, read.public, rows, station, atlas @ means,
                                       segment.unit(atlas @ directions))
        centers.extend(means)
        tangents.extend(directions)
        mass.extend(p * atlas)
        groups.append((name, len(atlas)))
        c_cov.extend([cc] * len(atlas))
        t_cov.extend([tc] * len(atlas))
        effective.append(n_eff)
        source_sets.extend([tuple(sorted(ids))] * len(atlas))
    probabilities = np.r_[weights, np.zeros(2 - len(weights)), max(0., 1. - weights.sum())]
    base = segment.Belief(np.asarray(centers).reshape(-1, 3), np.asarray(tangents).reshape(-1, 3),
                          np.asarray(mass), tuple(groups), tuple(probabilities.tolist()))
    return RepairedBelief(base, np.asarray(c_cov).reshape(-1, 3, 3), np.asarray(t_cov).reshape(-1, 3, 3),
                          tuple(effective), tuple(source_sets), rivals, audit)


def _sigma(covariance, axes):
    propagated = axes @ covariance @ axes.T
    return np.sqrt(np.linalg.eigvalsh(propagated)[..., -1].clip(min=0.))


def _safe_geometry(sweep, origin, belief):
    centers, tangents = belief.base.centers, belief.base.tangents
    upper, _, _, _, nominal_facing = segment._checks(sweep, origin, centers, tangents)
    nominal = (upper <= 1.) & nominal_facing
    first = sweep.frame(0.)
    linear_end = first + segment.SWEEP * np.cross(sweep.axis, first.T).T
    pc, tc = belief.center_covariance, belief.tangent_covariance
    residual_position = [_sigma(pc, f[:, :2].T / segment.SCALE[:2, None]) for f in (first, linear_end)]
    residual_tangent = [_sigma(tc, f[:, (0, 2)].T / segment.SCALE[2:, None]) for f in (first, linear_end)]
    position_radius = UNCERTAINTY_SIGMA * _sigma(pc, np.eye(3))
    tangent_radius = UNCERTAINTY_SIGMA * _sigma(tc, np.eye(3))
    remainder = .5 * segment.SWEEP ** 2 * position_radius * np.linalg.norm(1. / segment.SCALE[:2])
    extra = UNCERTAINTY_SIGMA * np.max(np.add(residual_position, residual_tangent), axis=0) + remainder
    delta = centers - origin
    depth = delta @ first[:, 2]
    depth_margin = UNCERTAINTY_SIGMA * _sigma(pc, first[:, 2:3].T)
    depth_margin += segment.SWEEP * (np.linalg.norm(delta, axis=1) + position_radius)
    facing = (depth - depth_margin >= 3.) & (depth + depth_margin <= 80.)
    facing &= (tangents @ first[:, 1] - UNCERTAINTY_SIGMA * _sigma(tc, first[:, 1:2].T)
               > segment.SWEEP * (1. + tangent_radius))
    return nominal, (upper + extra <= 1.) & facing, upper + extra, facing


def _project_lines(centers, tangents, origin, planes):
    normal = planes[:, :, 1]
    alignment = normal @ tangents.T
    distance = normal @ (centers - origin).T
    cut = centers[None] - origin - np.divide(distance, alignment, out=np.full_like(distance, np.nan),
                                             where=abs(alignment) >= .2)[..., None] * tangents
    return np.einsum('pnc,pci->pni', cut, planes[:, :, (0, 2)])


def _merge_risk(sweep, origin, belief):
    if not belief.rivals:
        return np.zeros(len(belief.base.weights))
    planes = sweep.frame(np.linspace(0., 1., segment.PULSES))
    target = _project_lines(belief.base.centers, belief.base.tangents, origin, planes)
    rivals = _project_lines(np.asarray([r['center'] for r in belief.rivals]),
                            np.asarray([r['tangent'] for r in belief.rivals]), origin, planes)
    separation = np.linalg.norm(target[:, :, None, :] - rivals[:, None, :, :], axis=-1)
    propensity = .79 * np.exp(-.5 * (separation / MERGE_SCALE_MM) ** 2)
    propensity *= np.asarray([r['lumen_probability'] for r in belief.rivals])[None, None, :]
    for k, own in enumerate(belief.evidence_objects):
        own_echo = [r['object_id'] in own for r in belief.rivals]
        propensity[:, k, own_echo] = 0.
    return np.nan_to_num(propensity).max(axis=(0, 2), initial=0.)


def choose_repaired(surface, station, menu, approaches, belief):
    weights = belief.base.weights
    known = float(weights.sum())
    scores = []
    for sweep in menu:
        origin = surface.world(station, sweep.sector)
        nominal, good, upper, facing = _safe_geometry(sweep, origin, belief)
        merge = _merge_risk(sweep, origin, belief)
        lower, joint = float(weights @ good), float(weights @ (good * (1. - merge)))
        nominal_joint = float(weights @ (nominal * (1. - merge)))
        risk = float(weights @ (upper ** 2 + 4. * ~facing) / known) if known > 0. else None
        scores.append({'lower': lower, 'joint_lower': joint, 'nominal_joint_lower': nominal_joint,
                       'certified': lower >= 1. - segment.ALPHA, 'risk': risk,
                       'merge_propensity': float(weights @ merge / known) if known > 0. else None})
    # Only fall back when no menu entry carries any usable guarded mass.
    fallback = max(s['joint_lower'] for s in scores) <= 1.e-12
    for s in scores:
        s['planning_fallback'] = fallback
        s['planning_lower'] = s['nominal_joint_lower'] if fallback else s['joint_lower']

    def rank(i):
        score = scores[i]
        return (-round(score['planning_lower'], 10), score['risk'] if score['risk'] is not None else np.inf,
                approaches[menu[i].sector].travel_ticks, i)

    return min(range(len(menu)), key=rank), scores

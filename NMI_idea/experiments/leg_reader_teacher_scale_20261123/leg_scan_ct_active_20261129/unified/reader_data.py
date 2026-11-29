"""Reader data adapters. Ground truth stays in offline training and audit code."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .reader import ACTIONS, FRAMES, PROGRAMS, PUBLIC_KEYS, SITES, digest, history_order, prepare_public
from .reader_geometry import GEOMETRY_VERSION

ORDER_KEYS = ('before_order', 'repeat_order', 'active_order')
EXTRA_PUBLIC = ('cue_address', 'cue_role', 'requested_role', 'program_kind',
                'order', 'active_repeat_order', *ORDER_KEYS, 'review_seconds',
                'review_eligible', 'cue_offered', 'episode_id', 'action_duration_s',
                'review_order_repeat', 'review_order_active', 'site_center_neutral')
REQUIRED_PRIVATE = ('episode_id', 'parent_seed', 'truth', 'edge_id', 'latent_xyz', 'error_mm',
                    'side_target', 'query_present', 'near_query_junction', 'anatomical_branch_deleted')


@dataclass
class ReaderData:
    task: str
    public: dict
    private: dict
    paths: tuple[Path, Path]
    parents: np.ndarray
    episode_ids: np.ndarray
    order: dict
    matched_pair: np.ndarray
    valid: np.ndarray
    label: np.ndarray
    topology: np.ndarray
    errors: np.ndarray
    present: np.ndarray
    stress: np.ndarray
    structural_drop: np.ndarray
    feedback_partner: np.ndarray
    prepared: object = None
    prepared_schema: tuple[bool, str] | None = None
    geodesic_samples: list | None = None
    geometry: object = None

    @classmethod
    def load(cls, public_path, task, private_path=None, *, active='window_plus'):
        if task not in ('full', 'cued'):
            raise ValueError('Task must be full or cued')
        if active not in ACTIONS[2:]:
            raise ValueError('Active counterpart requires a new physical program')
        p = Path(public_path).resolve()
        q = Path(private_path).resolve() if private_path else p.with_name(p.stem + '_private.npz')
        if p == q:
            raise ValueError('Public and private archives must be distinct')
        with np.load(p, allow_pickle=False) as archive:
            public = {key: archive[key] for key in (*PUBLIC_KEYS, *EXTRA_PUBLIC) if key in archive}
        with np.load(q, allow_pickle=False) as archive:
            private = {name: archive[name] for name in archive.files}
        required = set(PUBLIC_KEYS) | {'episode_id'}
        grade = set(REQUIRED_PRIVATE)
        if task == 'cued':
            required |= {'cue_address', 'cue_role', 'site_center_neutral'}
            grade |= {'target_mask', 'context_side_present'}
        for source, keys, path in ((public, required, p), (private, grade, q)):
            if keys.difference(source):
                raise ValueError(f'Missing archive fields {sorted(keys.difference(source))} in {path}')
        ep = public['episode_id']
        valid = np.asarray(public['valid'], bool)
        if (not np.array_equal(ep, private['episode_id']) or ep.shape != (len(valid),)
                or len(np.unique(ep)) != len(ep)):
            raise ValueError(f'Episode IDs disagree or repeat in {p} and {q}')
        if valid.shape[1:4] != (SITES, PROGRAMS, FRAMES):
            raise ValueError(f'Expected physical six-site capture in {p}')
        for key in ('truth', 'error_mm', 'side_target', 'near_query_junction', 'edge_id'):
            if private[key].shape != valid.shape:
                raise ValueError(f'Private address shape for {key} disagrees in {q}')
        truth = private['truth']
        if not np.array_equal(truth != -9, valid):
            raise ValueError('Public valid mask and private padding are misaligned')
        if private['latent_xyz'].shape != (*valid.shape, 3):
            raise ValueError('Private physical echo locations have an invalid shape')
        target = private['target_mask'] if task == 'cued' else truth == 0
        side = private['side_target']
        role = np.where(target, 0, np.where(side, 1, np.where(truth >= 0, 2,
                        np.where(truth == -2, 4, 3)))).astype(np.int8)
        np.copyto(role, -1, where=~valid)
        present = np.ones((len(ep), SITES, 2), bool)
        requested = private['context_side_present'] if task == 'cued' else private['query_present']
        present[..., 1] = requested[:, None]
        true_target = private.get('target_valid' if task == 'cued' else 'main_valid')
        if true_target is not None:
            present[..., 0] = true_target.any(axis=(2, 3))
        order, matched = paired_orders(public, active)
        partner = feedback_pairs(public, private, order)
        stop_failed_cue_histories(public, order, matched, partner)
        valid = valid.reshape(len(ep), SITES, -1)
        return cls(
            task, public, private, (p, q), private['parent_seed'], ep, order, matched, valid,
            role.reshape(valid.shape), truth.reshape(valid.shape), private['error_mm'].reshape(valid.shape),
            present, np.asarray(private.get('stress', np.zeros(len(ep), bool)), bool),
            np.asarray(private['anatomical_branch_deleted'], bool), partner,
        )

    @property
    def provenance(self):
        return {
            'task': self.task, 'public': str(self.paths[0]), 'private': str(self.paths[1]),
            'public_sha256': digest(self.paths[0]), 'private_sha256': digest(self.paths[1]),
            'parents': np.unique(self.parents).tolist(), 'cases': len(self.episode_ids),
            'stress_cases': int(self.stress.sum()), 'structural_drop_cases': int(self.structural_drop.sum()),
            'matched_feedback_pairs': int((self.feedback_partner >= 0).sum()),
        }

    def prepare(self, materials, *, geometry_version=GEOMETRY_VERSION):
        schema = (materials, geometry_version)
        if self.prepared is None or self.prepared_schema != schema:
            self.prepared = prepare_public(self.public, task=self.task, materials=materials,
                                           geometry_version=geometry_version)
            self.prepared_schema = schema
        return self.prepared


def stop_failed_cue_histories(public, order, matched, partner):
    """Keep the attempted first packet from pre-fix failed-handoff archives."""
    if 'cue_offered' not in public:
        return
    offered = np.asarray(public['cue_offered'], bool)
    known = np.asarray(public['anchor_valid'], bool)
    if offered.shape != matched.shape or known.shape != matched.shape:
        raise ValueError('Cue flags must have one entry per episode')
    failed = offered & ~known
    if not failed.any():
        return
    for name, ranks in order.items():
        order[name] = np.where(failed[:, None, None] & (ranks > 1), 0, ranks)
    matched[failed] = False
    partner[failed | ((partner >= 0) & failed[partner.clip(0)])] = -1


def paired_orders(public, active):
    n, _, _, _, slots = public['valid'].shape
    supplied = tuple(key in public for key in ORDER_KEYS)
    if any(supplied) and not all(supplied):
        raise ValueError('A paired archive requires before, repeat and active causal orders')
    if all(supplied):
        order = {key: np.asarray(public[key], np.int64) for key in ORDER_KEYS}
        if 'review_seconds' not in public or np.asarray(public['review_seconds']).shape != (n, 2):
            raise ValueError('Paired dynamic evidence requires actual repeat and active duration')
        seconds = public['review_seconds']
        if not np.isfinite(seconds).all() or (seconds < 0).any():
            raise ValueError('Non-finite or negative physical duration')
        eligible = np.asarray(public.get('review_eligible', np.ones(n, bool)), bool)
        matched = np.isclose(seconds[:, 0], seconds[:, 1], rtol=0., atol=.05) & eligible
    elif 'order' in public:
        # Stage 3 executed history trains role/association/geometry. A trajectory
        # with no equal-duration alternative is excluded from the paired loss.
        execution = np.asarray(public['order'], np.int64)
        chronological = np.sort(execution.reshape(n, -1), axis=-1)
        positive = chronological > 0
        last = np.minimum(6, positive.sum(-1))
        before = np.where((execution <= last[:, None, None]), execution, 0)
        order = dict(before_order=before, repeat_order=execution, active_order=execution)
        matched = np.zeros(n, bool)
        if 'active_repeat_order' in public and 'review_seconds' in public:
            seconds = public['review_seconds']
            order['repeat_order'] = np.asarray(public['active_repeat_order'], np.int64)
            matched = np.isclose(seconds[:, 0], seconds[:, 1], atol=.05, rtol=0.)
    else:
        baseline = [(site, 0) for site in range(SITES)]
        order = {
            key: np.broadcast_to(history_order(history), (n, SITES, PROGRAMS)).copy()
            for key, history in (
                ('before_order', baseline), ('repeat_order', baseline + [(s, 1) for s in range(SITES)]),
                ('active_order', baseline + [(s, ACTIONS.index(active)) for s in range(SITES)]),
            )
        }
        duration = np.asarray(public.get('action_duration_s', []))
        matched = np.full(n, duration.shape == (PROGRAMS,)
                          and np.isclose(duration[1], duration[ACTIONS.index(active)]))
    for arm in ('repeat', 'active'):
        key = f'review_order_{arm}'
        order[key] = np.asarray(public.get(key, order[f'{arm}_order']), np.int64)
    expected = (n, SITES, PROGRAMS)
    for values in order.values():
        if values.shape != expected or (values < 0).any() or (values > SITES * PROGRAMS).any():
            raise ValueError('Capture has invalid causal order dimensions or ranks')
        for count, ranks in zip(np.count_nonzero(values, axis=(1, 2)), values.reshape(n, -1), strict=True):
            if not np.array_equal(np.sort(ranks[ranks > 0]), np.arange(1, count + 1)):
                raise ValueError('Every causal history must use unique consecutive acquisition ranks')
    before = order['before_order']
    last = before.max(axis=(1, 2))[:, None, None]
    for alternative in (order['repeat_order'], order['active_order']):
        if not np.array_equal(np.where(alternative <= last, alternative, 0), before):
            raise ValueError('Each alternative must preserve the identical ordered before prefix')
    for arm in ('repeat', 'active'):
        review = order[f'review_order_{arm}']
        complete = order[f'{arm}_order']
        if (not np.array_equal(np.where(review <= last, review, 0), before)
                or not np.array_equal(np.where(complete <= review.max(axis=(1, 2))[:, None, None],
                                               complete, 0), review)):
            raise ValueError('Immediate review must extend the same before prefix and precede its route suffix')
    if all(supplied):
        changed = (order['repeat_order'] != order['active_order']).any(axis=(1, 2))
        # Retain no-review cases for unconditional performance, where both arms
        # agree exactly. Unmatched executed pairs must not enter the formal old-address gate.
        matched |= ~changed
    return order, matched


def feedback_pairs(public, private, order):
    """Join realized distinct trajectories using only same-prefix, equal-time pairs."""
    n = len(public['episode_id'])
    partner = np.full(n, -1, dtype=np.int64)
    if 'feedback_arm' not in private:
        return partner
    required = {'feedback_arm', 'feedback_prefix_order', 'feedback_review_seconds', 'pair_id'}
    if required.difference(private):
        raise ValueError(f'Missing dynamic feedback audit fields: {sorted(required.difference(private))}')
    arms = private['feedback_arm'].astype(str)
    prefix = np.asarray(private['feedback_prefix_order'], dtype=np.int64)
    seconds = np.asarray(private['feedback_review_seconds'], dtype=float)
    execution = order['active_order']
    last = prefix.max(axis=(1, 2))[:, None, None]
    immediate = np.asarray(private.get(
        'feedback_review_order', np.where(execution <= last + 1, execution, 0),
    ), dtype=np.int64)
    if (prefix.shape != execution.shape or immediate.shape != execution.shape
            or seconds.shape != (n,) or not np.isfinite(seconds).all() or (seconds < 0).any()
            or not np.array_equal(np.where(execution <= last, execution, 0), prefix)
            or not np.array_equal(np.where(execution <= immediate.max(axis=(1, 2))[:, None, None],
                                           execution, 0), immediate)):
        raise ValueError('Invalid paired dynamic feedback prefix, review, or observed time')
    order['feedback_prefix_order'] = prefix
    order['feedback_review_order'] = immediate
    group_id = list(zip(private['parent_seed'], private['pair_id'], strict=True))
    cases = {}
    for i, arm in enumerate(arms):
        if arm in ('active', 'repeat'):
            branch = cases.setdefault(group_id[i], {})
            if arm in branch:
                raise ValueError('Duplicate feedback counterpart in a dynamic branch pair')
            branch[arm] = i
    for pair in cases.values():
        if set(pair) != {'active', 'repeat'}:
            continue
        a, r = pair['active'], pair['repeat']
        if not np.isclose(seconds[a], seconds[r], atol=.05, rtol=0.) or seconds[a] <= 0:
            continue
        if not np.array_equal(prefix[a], prefix[r]):
            raise ValueError('Dynamic feedback counterpart changed old acquisition ranks')
        before = prefix[a] > 0
        for key in ('echo', 'valid', 'response_valid', 'pose', 'axes', 'neutral_xyz'):
            if not np.array_equal(public[key][a][before], public[key][r][before], equal_nan=True):
                raise ValueError(f'Dynamic feedback counterpart mutated old observed {key}')
        for key in ('anchor', 'anchor_valid', 'anchor_neutral', 'cue_address', 'cue_role', 'cue_offered',
                    'requested_role', 'query_id', 'query_site', 'site_center', 'neutral_rotation'):
            if key in public and not np.array_equal(public[key][a], public[key][r], equal_nan=True):
                raise ValueError(f'Dynamic feedback counterpart changed public context {key}')
        if not np.array_equal(private['truth'][a][before], private['truth'][r][before]):
            raise ValueError('Offline truth disagrees along the allegedly identical prefix')
        partner[a] = r
    return partner


class GroundTruthDistances:
    """Offline geodesics between points measured on exact private graph edges."""

    def __init__(self, data):
        self.data = data
        self.edges = data.private.get('graph_edges')
        self.recorded = data.private.get('graph_xyz_mm')
        self.graph_active = data.private.get('graph_edge_active')
        self.segments = data.private.get('graph_edge_continuation')
        self._vertices = {}
        if self.edges is None:
            raise ValueError('Graph geodesic supervision requires the private graph_edges field')
        if self.recorded is None:
            # Legacy captures did not archive the posed vertices. Reconstruct
            # the exact recorded pose for the scoped parent and scene at fit time.
            from ct_capture import Geometry, KinematicCapture

            source = Geometry.load(parents=set(map(int, data.parents)))
            self.scene = {(g.parent, g.scene): g for g in source}
            self.kinematics = KinematicCapture()

    def vertices(self, case):
        d = self.data.private
        if self.recorded is not None:
            return self.recorded if self.recorded.ndim == 2 else self.recorded[case]
        key = (int(d['parent_seed'][case]), int(d['scene_seed'][case]), int(d['variant'][case]))
        if key not in self._vertices:
            if self.data.stress[case]:
                raise ValueError('Held-deformation archive must include its exact private graph_xyz_mm')
            if key[:2] not in self.scene:
                raise ValueError(f'Private GT archive lacks the declared scene {key[:2]}')
            scene = self.scene[key[:2]]
            if not np.array_equal(scene.edges, self.edges):
                raise ValueError('Legacy archive edge IDs disagree with its reference graph')
            rig = self.kinematics
            shape = rig.kin._shape(d['shape_beta'][case])
            transform = rig.kin._joint_transforms(d['pose_q_rad'][case], shape.joints_m)
            self._vertices[key] = rig.transport(scene.xyz, rig.attachment(scene.xyz), shape, transform)
        return self._vertices[key]

    def __call__(self, case, addresses):
        """Pair matrix in mm. Infinity means truly disconnected."""
        if not len(addresses):
            return np.empty((0, 0), np.float32)
        d = self.data.private
        station, row = addresses.T
        edge = d['edge_id'].reshape(len(self.data.episode_ids), SITES, -1)[case, station, row]
        points = d['latent_xyz'].reshape(len(self.data.episode_ids), SITES, -1, 3)[case, station, row]
        if np.any(edge < 0) or not np.isfinite(points).all():
            raise ValueError('Geodesic supervision requires genuine finite edge returns')
        vertices = self.vertices(case)
        edges = self.edges
        vertex_a, vertex_b = edges.T
        start, end = vertices[vertex_a], vertices[vertex_b]
        displacement = end - start
        lengths = np.linalg.norm(displacement, axis=-1)
        active = np.isfinite(lengths) & (lengths > 1.e-6)
        if self.graph_active is not None:
            active &= self.graph_active[case]
        elif self.segments is not None and 'deleted_semantic_id' in d and d['deleted_semantic_id'][case] >= 0:
            active &= self.segments != d['deleted_semantic_id'][case]
        if not active[edge].all():
            raise ValueError('Capture references an inactive graph edge')
        fractions = np.clip(((points - start[edge]) * displacement[edge]).sum(-1) / lengths[edge] ** 2, 0., 1.)
        at = fractions * lengths[edge]
        offsets = np.column_stack((at, lengths[edge] - at))
        endpoints = edges[edge]
        index, inverse = np.unique(endpoints, return_inverse=True)
        inverse = inverse.reshape(endpoints.shape)
        a, b = vertex_a[active], vertex_b[active]
        graph = coo_matrix(
            (np.tile(lengths[active], 2), (np.r_[a, b], np.r_[b, a])),
            shape=(len(vertices), len(vertices)),
        ).tocsr()
        base = dijkstra(graph, directed=False, indices=index)[:, index]
        routes = base[inverse[:, None, :, None], inverse[None, :, None, :]]
        routes += offsets[:, None, :, None] + offsets[None, :, None, :]
        shortest = routes.min(axis=(2, 3))
        same = edge[:, None] == edge[None, :]
        direct = np.abs(at[:, None] - at[None, :])
        return np.where(same, np.minimum(shortest, direct), shortest).astype(np.float32)


def examples_for_geometry(data, *, max_rows, seed, cases=None):
    if data.geometry is None:
        data.geometry = GroundTruthDistances(data)
    examples = []
    cases = range(len(data.episode_ids)) if cases is None else cases
    s, p, f, k = data.public['valid'].shape[1:]
    for case in cases:
        visible = np.broadcast_to(data.order['active_order'][case, ..., None, None] > 0, (s, p, f, k))
        genuine = (data.private['edge_id'][case] >= 0) & visible
        eligible = np.argwhere(genuine.reshape(SITES, -1))
        random = np.random.default_rng([seed, int(data.episode_ids[case])])
        order = random.permutation(len(eligible))[:max_rows]
        address = eligible[order]
        examples.append((address, data.geometry(case, address)))
    return examples

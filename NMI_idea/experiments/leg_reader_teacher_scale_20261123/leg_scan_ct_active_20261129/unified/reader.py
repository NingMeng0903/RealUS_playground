"""Causal anonymous vascular belief reader for both full-leg and local tasks."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .reader_geometry import (
    EXTENSION_SIGMA_MM, GEOMETRY_VERSION, IPE_WIDTH, LEGACY_IPE_WIDTH, SPECTRAL_WIDTH,
    absolute_ipe, kirchhoff_spectrum, projected_shaft, relative_ipe,
)

ACTIONS = ('initial', 'repeat', 'window_plus', 'window_minus', 'trace')
ROLES = ('main', 'side', 'rival', 'dustbin', 'merge')
SITES, PROGRAMS, FRAMES = 6, len(ACTIONS), 3
FORMAT = 'leg-unified-reader-v1'
DEFAULT_CORRELATION = (1., .28, .88, .62, .90)
PUBLIC_KEYS = (
    'echo', 'valid', 'response_valid', 'pose', 'axes', 'neutral_xyz', 'neutral_rotation',
    'site_center', 'anchor', 'anchor_neutral', 'anchor_valid', 'query_site', 'query_id',
)
NODE_BASE_WIDTH = 5 + 2 + 3 + PROGRAMS + FRAMES + 3 + 2 + 2 + 1
# Self-IPE and anchor-IPE are separate channels.  The final bit marks a
# public neutral proximal extrapolation and exposes only chart uncertainty.
NODE_WIDTH = NODE_BASE_WIDTH + 2 * IPE_WIDTH + 1
LEGACY_NODE_WIDTH = NODE_BASE_WIDTH + LEGACY_IPE_WIDTH
FLOOR = -1.e4
EXP_FLOOR = -30.
UNIT_EPS = 1.e-6
EDGE_LOGIT_CAP = 4.


def _exp_decay(distance, scale):
    """Finite exponential decay for public distances and registration overlap."""
    distance = distance.clamp_min(0.)
    exponent = (-distance / distance.new_tensor(scale)).clamp_min(EXP_FLOOR)
    return exponent.exp()


def _safe_unit(value):
    """Normalize vectors without an undefined zero-vector derivative."""
    squared = value.square().sum(-1, keepdim=True)
    return value * (squared + UNIT_EPS ** 2).rsqrt()


def history_order(history):
    """Ordered (site, name or slot) list to public nonzero acquisition ranks."""
    order = np.zeros((SITES, PROGRAMS), dtype=np.int64)
    for rank, (site, action) in enumerate(history, 1):
        action = ACTIONS.index(action) if isinstance(action, str) else int(action)
        if not (0 <= site < SITES and 0 <= action < PROGRAMS) or order[site, action]:
            raise ValueError('Invalid or repeated acquisition address')
        order[site, action] = rank
    return order


@dataclass(frozen=True)
class Prepared:
    appearance: torch.Tensor
    beam: torch.Tensor
    valid: torch.Tensor
    world: torch.Tensor
    pose: torch.Tensor
    axes: torch.Tensor
    center: torch.Tensor
    anchor: torch.Tensor
    anchor_valid: torch.Tensor
    cue_address: torch.Tensor
    cue_role: torch.Tensor
    requested_role: torch.Tensor
    task: torch.Tensor
    query_site: torch.Tensor
    query_id: torch.Tensor
    kind: torch.Tensor
    phase: torch.Tensor
    jacobian: torch.Tensor
    variance: torch.Tensor
    support: torch.Tensor
    anchor_phase: torch.Tensor
    anchor_jacobian: torch.Tensor
    anchor_support: torch.Tensor
    extrapolated: torch.Tensor
    anchor_extrapolated: torch.Tensor
    extrapolation_ramp: torch.Tensor
    anchor_extrapolation_ramp: torch.Tensor

    def __len__(self):
        return len(self.valid)

    def subset(self, case_ids):
        return Prepared(*(getattr(self, field.name)[case_ids] for field in fields(self)))

    def to(self, device):
        return Prepared(*(getattr(self, field.name).to(device) for field in fields(self)))


def prepare_public(public, *, task='full', materials=True, geometry_version=GEOMETRY_VERSION, device='cpu'):
    """Whitelist public measurement fields. Row addresses remain immutable."""
    if task not in ('full', 'cued'):
        raise ValueError('Task must be full or cued')
    if geometry_version not in ('v1', GEOMETRY_VERSION):
        raise ValueError(f'Unsupported reader geometry version: {geometry_version}')
    public = {name: np.asarray(public[name]) for name in (
        *PUBLIC_KEYS, 'cue_address', 'cue_role', 'requested_role', 'program_kind',
    ) if name in public}
    if 'echo' not in public:
        raise KeyError('Missing public echo')
    if public['echo'].ndim == 5:
        public = {key: value[None] for key, value in public.items()}
    echo = public['echo']
    if echo.ndim != 6 or echo.shape[1:4] != (SITES, PROGRAMS, FRAMES) or echo.shape[-1] != 8:
        raise ValueError('Expected echo [B,6,5,3,slots,8]')
    b, _, _, _, slots = echo.shape[:-1]
    shape = echo.shape[:-1]
    valid = np.asarray(public['valid'], bool)
    if valid.shape != shape or not np.isfinite(echo[valid]).all():
        raise ValueError('Public valid mask or finite acquired echo values disagree with echo')
    world = np.nan_to_num(echo[..., :3], nan=0., posinf=0., neginf=0.)
    poses = np.nan_to_num(public['pose'], nan=0., posinf=0., neginf=0.)
    axes = np.nan_to_num(public['axes'], nan=0., posinf=0., neginf=0.)
    if np.asarray(public['response_valid']).shape != (*shape, 2):
        raise ValueError('Expected two measured-response masks per echo')
    beam = np.einsum('...ki,...ij->...kj', world - poses[..., None, :], axes, optimize=True)
    appearance = echo[..., 3:] / np.asarray([16., 35., 7., 1., 1.], np.float32)
    appearance = np.concatenate((
        appearance[..., :3], appearance[..., 3:] * public['response_valid'], public['response_valid'],
    ), axis=-1)
    cue_address = np.asarray(public.get('cue_address', np.full((b, 4), -1)), np.int64)
    cue_role = np.asarray(public.get('cue_role', np.full(b, -1)), np.int64)
    requested_role = np.asarray(public.get('requested_role', np.full(b, -1)), np.int64)
    cue_valid = (cue_address >= 0).all(-1)
    if (cue_address.shape != (b, 4) or cue_role.shape != (b,)
            or np.any(cue_address[cue_valid] >= [SITES, PROGRAMS, FRAMES, slots])
            or np.any(cue_address[~cue_valid] != -1)
            or np.any((cue_role[cue_valid] < 0) | (cue_role[cue_valid] >= 2))
            or requested_role.shape != (b,) or np.any((requested_role < -1) | (requested_role > 1))):
        raise ValueError('Malformed public click')
    query_id = np.asarray(public['query_id'], np.int64)
    query_site = np.asarray(public['query_site'], np.int64)
    if np.any((query_id < 0) | (query_id >= 3)) or np.any((query_site < 0) | (query_site >= SITES)):
        raise ValueError('Public query is outside the shared task schema')
    kind = np.asarray(public.get('program_kind', np.broadcast_to(
        np.arange(PROGRAMS), (b, SITES, PROGRAMS),
    )), np.int64)
    if kind.shape != (b, SITES, PROGRAMS) or np.any((kind < 0) | (kind >= PROGRAMS)):
        raise ValueError('Program kind must be [B,6,5] using the public action vocabulary')
    if materials:
        chart = projected_shaft(public, valid, geometry_version=geometry_version)
    else:
        n = (LEGACY_IPE_WIDTH if geometry_version == 'v1' else IPE_WIDTH - 1) // 2
        chart = (
            np.zeros((*shape, n), np.float32), np.zeros((*shape, n, 3), np.float32),
            np.zeros((*shape, n), np.float32), np.zeros(shape, bool),
            np.zeros((b, n), np.float32), np.zeros((b, n, 3), np.float32), np.zeros(b, bool),
            np.zeros(shape, bool), np.zeros(b, bool),
            np.zeros(shape, np.float32), np.zeros(b, np.float32),
        )

    def tf(x):
        x = np.asarray(x)
        if x.dtype.kind == 'f':
            x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.).astype(np.float32, copy=False)
        return torch.as_tensor(np.array(x, copy=True), device=device)

    return Prepared(*(tf(x) for x in (
        appearance, beam / np.array([36., 18., 45.]), valid, world, poses, axes,
        public['site_center'], public['anchor'], np.asarray(public['anchor_valid'], bool),
        cue_address, cue_role, requested_role, np.full(b, task == 'cued', bool), query_site, query_id, kind, *chart,
    )))


@dataclass(frozen=True)
class ReaderPrediction:
    role_logits: torch.Tensor
    probabilities: torch.Tensor
    visible: torch.Tensor
    embedding: torch.Tensor
    observed: torch.Tensor
    presence_alpha: torch.Tensor
    vacancy: torch.Tensor
    hypothesis_probability: torch.Tensor
    joint_probability: torch.Tensor
    joint_address: torch.Tensor
    joint_residual: torch.Tensor
    junction_probability: torch.Tensor
    link_logits: torch.Tensor
    link_support: torch.Tensor
    packed_address: torch.Tensor
    packed_valid: torch.Tensor
    cue_used: torch.Tensor
    task: torch.Tensor
    request: torch.Tensor
    row_quality: torch.Tensor
    model_version: str = 'v2'


def _scatter_rows(values, address, valid, rows):
    extension = (None,) * (values.ndim - valid.ndim)
    index = address[(..., *extension)].expand_as(values)
    target = values.new_zeros((*values.shape[:2], rows, *values.shape[3:]))
    return target.scatter(2, index, values * valid[(..., *extension)])


def _masked_softmax(logits, valid):
    # Keep masked logits finite and leave a normalized zero vector when a row
    # has no support. This is also the dustbin fallback for empty packets.
    probability = logits.masked_fill(~valid, FLOOR).softmax(-1) * valid
    return probability / probability.sum(-1, keepdim=True).clamp_min(1.e-8)


def _view_overlap(prepared, order):
    """Causal same-site overlap between the current and prior public views."""
    center_pose = prepared.pose[..., 0, :]
    centroid_delta = torch.cdist(center_pose, center_pose)
    # A repeat has the same beam direction (column 2) and section normal
    # (column 1). The normal alone cannot distinguish an identical view
    # from a circumferential window, whose beam direction changes.
    beam = _safe_unit(prepared.axes[..., 0, :, 2])
    normal = _safe_unit(prepared.axes[..., 0, :, 1])
    beam_alignment = (beam @ beam.transpose(-1, -2)).clamp(0., 1.)
    normal_alignment = (normal @ normal.transpose(-1, -2)).clamp(0., 1.)
    alignment = beam_alignment.pow(8) * normal_alignment.pow(8)
    # overlap[current, prior] may use only a strictly earlier acquisition;
    # future or same-rank views cannot change the current packet weight.
    previous = (order[..., None, :] > 0) & (order[..., None, :] < order[..., :, None])
    return _exp_decay(centroid_delta, 14.) * alignment * previous


class UnifiedReader(nn.Module):
    """Bidirectional, factorized multi-hypothesis inference on acquired echoes."""

    def __init__(self, width=48, hypothesis_count=8, message_steps=SITES - 1, materials=True,
                 dropout=.12, model_version='v2', geometry_version=None, spectrum=True, graph_layers=2):
        super().__init__()
        if width < 16 or hypothesis_count < 2 or message_steps < 1 or graph_layers not in (1, 2):
            raise ValueError('Reader needs nontrivial width, multiple hypotheses and evidence updates')
        if model_version not in ('v1', 'v2'):
            raise ValueError(f'Unsupported reader model version: {model_version}')
        if geometry_version is None:
            geometry_version = model_version
        if geometry_version not in ('v1', GEOMETRY_VERSION):
            raise ValueError(f'Unsupported reader geometry version: {geometry_version}')
        if model_version == 'v1' and geometry_version != 'v1':
            raise ValueError('Legacy reader model must use legacy geometry')
        self.model_version = model_version
        self.geometry_version = geometry_version
        self.ipe_width = LEGACY_IPE_WIDTH if model_version == 'v1' else IPE_WIDTH
        # Five updates let a message cross the six-site route. Explicit values
        # supplied by old weight bundles remain accepted for artifact loading.
        self.config = dict(width=width, hypothesis_count=hypothesis_count,
                           message_steps=message_steps, materials=materials, dropout=dropout,
                           model_version=model_version, geometry_version=geometry_version,
                           spectrum=bool(spectrum), graph_layers=int(graph_layers))
        node_width = LEGACY_NODE_WIDTH if model_version == 'v1' else NODE_WIDTH
        self.node = nn.Sequential(nn.Linear(node_width, width), nn.LayerNorm(width), nn.GELU(),
                                  nn.Linear(width, width))
        if model_version == 'v1':
            self.material_edge = nn.Linear(LEGACY_IPE_WIDTH, 1, bias=False)
            self.material_message = None
            self.material_gate = None
            self.graph2 = None
        else:
            self.material_edge = nn.Sequential(
                nn.Linear(IPE_WIDTH, 16), nn.GELU(), nn.Linear(16, 1),
            )
            self.material_message = nn.Sequential(
                nn.Linear(IPE_WIDTH, width, bias=False), nn.LayerNorm(width),
            )
            self.material_gate = nn.Parameter(torch.full((width,), .15))
            self.graph2 = (nn.Sequential(
                nn.Linear(2 * width + SPECTRAL_WIDTH, width), nn.LayerNorm(width), nn.GELU(),
            ) if graph_layers == 2 else None)
        self.graph = nn.Sequential(nn.Linear(2 * width + SPECTRAL_WIDTH, width), nn.LayerNorm(width), nn.GELU())
        self.graph_output = nn.Linear(width, width)
        self.link = nn.Linear(width, width // 2, bias=False)
        self.identity = nn.Linear(width, len(ROLES))
        self.competitor = nn.Linear(2 * width, 1)
        self.junction = nn.Linear(width, 1)
        self.null = nn.Parameter(torch.tensor([-.5, -.25]))
        self.presence = nn.Sequential(nn.Linear(width + 5, width // 2), nn.GELU(), nn.Linear(width // 2, 4))
        self.role_gain = nn.Parameter(torch.zeros(2))
        self.link_dustbin = nn.Parameter(torch.tensor(0.))

    def _pack(self, prepared, visible, order, cue_mask, correlation, *, stable=False):
        b, _, _, _, slots = visible.shape
        raw = visible.flatten(2)
        count = max(1, int(raw.sum(-1).max()))
        address = (~raw).to(torch.int8).argsort(dim=-1, stable=True)[..., :count]
        keep = raw.gather(2, address)
        batch = torch.arange(b, device=raw.device)[:, None, None]
        site = torch.arange(SITES, device=raw.device)[None, :, None]
        program = address // (FRAMES * slots)
        frame = (address // slots) % FRAMES
        slot = address % slots
        row = (batch, site, program, frame, slot)
        packet = (batch, site, program, frame)
        cue = prepared.cue_address
        c0, c1, c2, c3 = cue.clamp_min(0).unbind(-1)
        ids = torch.arange(b, device=raw.device)
        acquired_click = (cue >= 0).all(-1) & visible[ids, c0, c1, c2, c3]
        anchor_used = prepared.anchor_valid & cue_mask & acquired_click
        is_click = ((site == c0[:, None, None]) & (program == c1[:, None, None])
                    & (frame == c2[:, None, None]) & (slot == c3[:, None, None]))
        is_click &= anchor_used[:, None, None]
        click_role = F.one_hot(prepared.cue_role.clamp(0, 1), 2)[:, None, None, :] * is_click[..., None]
        target_role = F.one_hot(prepared.requested_role.clamp(0, 1), 2) * (prepared.requested_role >= 0)[:, None]
        phase = prepared.phase[row]
        jacobian = prepared.jacobian[row]
        variance = prepared.variance[row]
        support = prepared.support[row] & keep & self.config['materials']
        distance = (prepared.world[row] - prepared.anchor[:, None, None, :]).norm(dim=-1)
        residual = torch.where(anchor_used[:, None, None], 1.4 + .012 * distance.clamp_max(450.), 4.8)
        anchor_jacobian = prepared.anchor_jacobian[:, None, None, :, :]
        anchor_extension_sigma = (
            prepared.anchor_extrapolation_ramp[:, None, None, None] * EXTENSION_SIGMA_MM
        )
        anchor_variance = (
            2.5 ** 2 + anchor_extension_sigma.square()
        ) * anchor_jacobian.square().sum(-1)
        if self.model_version == 'v1':
            self_ipe = None
        else:
            self_residual = torch.where(
                prepared.extrapolated[row],
                phase.new_tensor(1.4) + .6 * prepared.extrapolation_ramp[row],
                phase.new_tensor(1.4),
            )
            self_ipe = absolute_ipe(phase, jacobian, variance, support, self_residual)
            if self.training and not stable and self.config['materials']:
                # Randomly drop absolute self_ipe per case during training so the
                # reader relies primarily on deformation-invariant relative IPE
                # and vascular graph topology instead of memorizing undeformed angles.
                keep_self = (torch.rand((b, 1, 1, 1), device=self_ipe.device) >= .35).to(self_ipe)
                self_ipe = self_ipe * keep_self
        anchor_ipe = relative_ipe(
            phase, prepared.anchor_phase[:, None, None, :], jacobian, anchor_jacobian,
            variance, anchor_variance, support & (anchor_used & prepared.anchor_support)[:, None, None],
            residual, 1.4, _exp_decay(distance, 180.),
        )
        kind = prepared.kind[batch, site, program]
        query = (site == prepared.query_site[:, None, None]) & ~prepared.task[:, None, None]
        query_type = F.one_hot(prepared.query_id, 3)[:, None, None, :] * query[..., None]
        features = (
            prepared.appearance[row], prepared.beam[row], F.one_hot(kind, PROGRAMS),
            F.one_hot(frame, FRAMES), query_type.expand(b, SITES, count, 3), click_role,
            target_role[:, None, None, :].expand(b, SITES, count, 2),
            prepared.task[:, None, None, None].expand(b, SITES, count, 1), anchor_ipe,
        )
        if self.model_version == 'v2':
            features = features + (
                self_ipe,
                (prepared.extrapolated[row] & self.config['materials'])[..., None].to(phase.dtype),
            )
        feature = torch.cat(features, dim=-1)
        burst_base = torch.as_tensor(correlation, dtype=phase.dtype, device=phase.device)[prepared.kind]
        # An acquired alternative remains a first look if there is no earlier packet
        # at the site. Otherwise discount using actual overlap with past acquisitions.
        overlap = _view_overlap(prepared, order)
        max_overlap = overlap.amax(-1)
        burst_weight = 1. - ((1. - burst_base) * max_overlap)
        burst_weight = burst_weight * (order > 0)
        row_weight = burst_weight[batch, site, program] * phase.new_tensor([1., .46, .74])[frame] * keep
        return dict(
            address=address, keep=keep, feature=feature, phase=phase, jacobian=jacobian, variance=variance,
            support=support, extrapolation_ramp=prepared.extrapolation_ramp[row], residual=residual,
            world=prepared.world[row], row_pose=prepared.pose[packet],
            program=program, frame=frame, observed=order.gt(0).any(-1), cue_used=anchor_used,
            is_click=is_click, row_weight=row_weight, burst_weight=burst_weight,
            cue_world_distance=distance, request=torch.stack((torch.ones_like(query[..., 0]), query[..., 0]), -1),
        )

    def _evidence_graph(self, x, prepared, hidden):
        b, _, c = x['keep'].shape
        n = SITES * c
        sites = torch.arange(SITES, device=hidden.device).repeat_interleave(c)
        endpoints = x['keep'].reshape(b, n)
        frames = (x['program'] * FRAMES + x['frame']).reshape(b, n)
        same_site = sites[:, None] == sites[None, :]
        lo, hi = torch.minimum(sites[:, None], sites[None, :]), torch.maximum(sites[:, None], sites[None, :])
        intervening = ((lo[..., None] < torch.arange(SITES, device=sites.device))
                       & (hi[..., None] > torch.arange(SITES, device=sites.device)))
        # A started station with no retained row is not a carrier. Use only
        # visible candidates for spacing the cross-site graph; endpoints still
        # require x['keep'], while x['observed'] remains the acquisition mask.
        carrier = x['keep'].any(-1) & x['observed']
        next_observed = ~(intervening[None, ...] & carrier[:, None, None, :]).any(-1)
        other_frame = frames[..., :, None] != frames[..., None, :]
        support = endpoints[..., :, None] & endpoints[..., None, :]
        support = support & ((same_site & other_frame) | (~same_site & next_observed))
        center = prepared.center[:, sites, :]
        world = x['world'].reshape(b, n, 3)
        probe = x['row_pose'].reshape(b, n, 3)
        # Only pairwise geometry is used. Cross-site tracking compares local
        # displacement from each public station rather than absolute xyz.
        cross = torch.cdist(world - center, world - center)
        within = torch.cdist(world, world)
        marker = torch.cdist(center, center)
        distance = torch.where(same_site, within, cross)
        length = torch.where(same_site, 2. + within, (marker.square() + cross.square() + 4.).sqrt())
        geometry = -torch.where(same_site, distance / 8., distance / 19.)
        geometry = geometry - .19 * torch.cdist(probe - center, probe - center) / 16.
        ipe = None
        pair_conf = None
        if self.config['materials']:
            phase = x['phase'].reshape(b, n, -1)
            jac = x['jacobian'].reshape(b, n, phase.size(-1), 3)
            var = x['variance'].reshape(b, n, -1)
            valid = x['support'].reshape(b, n)
            ramp = x['extrapolation_ramp'].reshape(b, n)
            sigma = x['residual'].reshape(b, n)
            conf = valid.to(phase) * (1. - .75 * ramp.clamp(0., 1.))
            pair_conf = conf[..., :, None] * conf[..., None, :]
            ipe = relative_ipe(
                phase[..., :, None, :], phase[..., None, :, :], jac[..., :, None, :, :],
                jac[..., None, :, :, :], var[..., :, None, :], var[..., None, :, :],
                support & valid[..., :, None] & valid[..., None, :],
                sigma[..., :, None], sigma[..., None, :], _exp_decay(marker, 180.),
            )
            geometry = geometry + self.material_edge(ipe).squeeze(-1) * pair_conf
        z = _safe_unit(self.link(hidden.reshape(b, n, -1)))
        affinity = geometry + 2. * (z @ z.transpose(-1, -2))
        affinity = .5 * (affinity + affinity.transpose(-1, -2))
        affinity = affinity.masked_fill(~support, FLOOR)
        top = affinity.topk(min(7, n), dim=-1).indices
        sparse = torch.zeros_like(support).scatter(-1, top, True) & support
        sparse = sparse | sparse.transpose(-1, -2)
        conductance = affinity.sigmoid() * sparse
        if self.config.get('spectrum', True):
            spectrum, diffusion = kirchhoff_spectrum(conductance, length)
            posterior_link = affinity + 1.5 * diffusion
        else:
            spectrum = hidden.new_zeros((b, n, SPECTRAL_WIDTH))
            posterior_link = affinity
        return posterior_link, support, spectrum.reshape(b, SITES, c, SPECTRAL_WIDTH), ipe, pair_conf

    def _multi_hypothesis(self, node_role, hidden, link, support, x):
        b, _, c, _ = node_role.shape
        n = SITES * c
        valid = x['keep']
        bin_support = torch.cat((valid, torch.ones_like(valid[..., :1])), -1)
        base = node_role[..., :2] - node_role[..., 2:].logsumexp(-1, keepdim=True)
        adjacency = torch.arange(n, device=link.device) // c
        distinct_site = adjacency[:, None] != adjacency[None, :]
        gate = support & distinct_site
        # Edge log-likelihood ratios are neutral when public evidence cannot
        # link a pair. Each station contributes its own finite null component.
        likelihood = torch.where(gate, (link - self.link_dustbin).clamp(-3., 3.).exp(), 1.)
        likelihood = likelihood.reshape(b, SITES, c, SITES, c)
        site_edges = gate.reshape(b, SITES, c, SITES, c).any(4).any(2)
        null = self.null[None, None, None, :].expand(b, SITES, 1, 2)
        unary = torch.cat((base, null), dim=2)
        row_weight = x['row_weight']
        marginal = _masked_softmax(unary.transpose(-1, -2), bin_support[..., None, :]).transpose(-1, -2)
        i = torch.arange(c + 1, device=link.device)
        exclusive = ((i[:, None] != i[None, :]) | ((i[:, None] == c) & (i[None, :] == c)))
        pair_mask = bin_support[..., :, None] & bin_support[..., None, :] & exclusive
        compatibility = self.competitor(torch.cat((
            hidden[..., :, None, :] + hidden[..., None, :, :],
            (hidden[..., :, None, :] - hidden[..., None, :, :]).abs(),
        ), dim=-1)).squeeze(-1)
        compatibility = F.pad(.25 * compatibility.tanh(), (0, 1, 0, 1))
        # We marginalize all mutually exclusive local assignments in each
        # update. Inter-station factors use leave-one-neighbor-out (cavity)
        # probabilities so immediate feedback cannot count the same evidence twice.
        cavity = marginal[:, None, ...].expand(b, SITES, SITES, c + 1, 2)
        for _ in range(self.config['message_steps']):
            weight = cavity[:, :, :, :c] * row_weight[:, None, :, :, None]
            evidence = 1. + torch.einsum('bsctj,bstjr->bsctr', likelihood - 1., weight)
            message = evidence.clamp_min(.06).log() * site_edges[:, :, None, :, None]
            delta = message.sum(3)
            fused = unary + F.pad(delta, (0, 0, 0, 1))
            joint_logits = fused[..., :, 0, None] + fused[..., None, :, 1] + compatibility
            joint = _masked_softmax(joint_logits.flatten(-2), pair_mask.flatten(-2)).reshape(b, SITES, c + 1, c + 1)
            marginal = torch.stack((joint.sum(-1), joint.sum(-2)), dim=-1)
            cavity_unary = fused[:, None, ...] - F.pad(message.permute(0, 3, 1, 2, 4), (0, 0, 0, 1))
            cavity_scores = cavity_unary[..., :, 0, None] + cavity_unary[..., None, :, 1] + compatibility[:, None]
            cavity_mask = pair_mask[:, None].expand_as(cavity_scores)
            cavity_joint = _masked_softmax(cavity_scores.flatten(-2), cavity_mask.flatten(-2)).reshape_as(cavity_scores)
            cavity = torch.stack((cavity_joint.sum(-1), cavity_joint.sum(-2)), dim=-1)
        return marginal, joint, delta

    def forward(self, prepared, order, *, correlation=DEFAULT_CORRELATION, cue_mask=None, stable=False):
        b, _, _, _, slots = prepared.valid.shape
        order = torch.as_tensor(order, dtype=torch.long, device=prepared.valid.device)
        if order.ndim == 2:
            order = order.unsqueeze(0)
        if order.shape != (b, SITES, PROGRAMS) or (order < 0).any():
            raise ValueError('Expected nonnegative history ranks [B,6,5]')
        if len(correlation) != PROGRAMS:
            raise ValueError('Expected one novelty coefficient per public program')
        if cue_mask is None:
            cue_mask = torch.ones(b, dtype=torch.bool, device=order.device)
        else:
            cue_mask = torch.as_tensor(cue_mask, dtype=torch.bool, device=order.device).broadcast_to((b,))
        visible = prepared.valid & order[..., None, None].gt(0)
        x = self._pack(prepared, visible, order, cue_mask, correlation, stable=stable)
        hidden = self.node(x['feature']) * x['keep'][..., None]
        b, s, c, h = hidden.shape
        link, support, spectrum, ipe, pair_conf = self._evidence_graph(x, prepared, hidden)
        n = s * c
        # Null residual removes the need to attach an unmatched echo to another vessel.
        values = hidden.reshape(b, n, h)
        evidence_weight = x['row_weight'].reshape(b, 1, n)
        # Use an explicit finite null logit and a smooth bounded link odds.
        # This prevents an overconfident edge from saturating the residual
        # message while retaining gradients throughout the available range.
        edge_logit = EDGE_LOGIT_CAP * torch.tanh(
            (link - self.link_dustbin) / EDGE_LOGIT_CAP,
        )
        edge_logit = edge_logit + (evidence_weight + 1.e-8).log()
        edge_logit = edge_logit.masked_fill(~support, FLOOR)
        null_logit = torch.zeros_like(edge_logit[..., :1])
        edge_probability = torch.cat((edge_logit, null_logit), dim=-1).softmax(-1)[..., :-1]
        message = (edge_probability @ values).reshape_as(hidden)
        if ipe is not None and self.material_message is not None:
            # Propagate confidence-attenuated relative material IPE vectors
            # along learned edges, bounded by a LayerNorm + learnable gate.
            pooled_ipe = torch.einsum('bij,bijk->bik', edge_probability * pair_conf, ipe)
            gated = self.material_gate.tanh() * self.material_message(pooled_ipe).reshape_as(hidden)
            message = message + gated
        graph = self.graph(torch.cat((hidden, message, spectrum), -1)) * x['keep'][..., None]
        if self.graph2 is not None:
            message2 = (edge_probability @ graph.reshape(b, n, h)).reshape_as(hidden)
            graph = (graph + self.graph2(torch.cat((graph, message2, spectrum), -1))) * x['keep'][..., None]
        embedded = F.dropout(graph, p=self.config['dropout'], training=self.training and not stable)
        embedding = self.graph_output(embedded) * x['keep'][..., None]
        role = self.identity(embedding)
        # A real human-confirmed clicked echo is a finite measurement factor.
        role = role + F.one_hot(torch.zeros_like(x['address']), len(ROLES)) * (3. * x['is_click'][..., None])
        marginal, joint, delta = self._multi_hypothesis(role, embedding, link, support, x)
        independent = _masked_softmax(
            torch.cat((role[..., :2] - role[..., 2:].logsumexp(-1, keepdim=True),
                       self.null[None, None, None, :].expand(b, s, 1, 2)), 2).transpose(-1, -2),
            torch.cat((x['keep'], torch.ones_like(x['keep'][..., :1])), -1)[:, :, None],
        ).transpose(-1, -2)
        revision = (marginal[..., :c, :].clamp_min(1.e-6).log()
                    - independent[..., :c, :].clamp_min(1.e-6).log())
        logits = torch.cat((role[..., :2] + self.role_gain.sigmoid() * (.75 * delta + revision).clamp(-3., 3.),
                            role[..., 2:]), dim=-1)
        report = prepared.appearance.reshape(b, s, -1, 7).gather(
            2, x['address'][..., None].expand(b, s, c, 7),
        )
        quality = ((1. - .65 * report[..., 0].abs()) * (1. - .5 * (report[..., 1] - .85).abs())).clamp(0., 1.)
        weight = x['row_weight'] * (.2 + .8 * quality)
        pooled = (embedding * weight[..., None]).sum(2) / weight.sum(-1, keepdim=True).clamp_min(1.)
        observed_strength = x['burst_weight'].sum(-1)
        coverage = x['keep'].sum(-1) / (FRAMES * observed_strength.clamp_min(1.))
        observability = x['burst_weight'].amax(-1) * (weight.sum(-1) / 4.).clamp(0., 1.)
        evidence_inputs = torch.cat((
            pooled, coverage[..., None], observed_strength[..., None] / PROGRAMS,
            marginal[..., -1, :], observability[..., None],
        ), dim=-1)
        evidence = F.softplus(self.presence(evidence_inputs)).reshape(b, s, 2, 2)
        evidential_roles = x['request'].clone()
        evidential_roles[..., 1] |= prepared.task[:, None]
        alpha = 1. + evidence * (observability[..., None, None] * evidential_roles[..., None])
        vacancy = 2. / alpha.sum(-1)
        rows = PROGRAMS * FRAMES * slots
        packed_address = x['address']
        keep = x['keep']
        joint_flat = joint.flatten(-2)
        k = min(self.config['hypothesis_count'] - 1, joint_flat.shape[-1] - 1)
        probability, combinations = joint_flat[..., :-1].topk(k, dim=-1)
        probability = torch.cat((probability, joint_flat[..., -1:]), -1)
        combinations = torch.cat((combinations, torch.full_like(combinations[..., :1], joint_flat.shape[-1] - 1)), -1)
        local_address = torch.cat((packed_address.masked_fill(~keep, -1), torch.full_like(packed_address[..., :1], -1)), -1)
        joint_address = torch.stack((
            local_address.gather(-1, combinations // (c + 1)), local_address.gather(-1, combinations % (c + 1)),
        ), dim=-1)
        missing_hypotheses = self.config['hypothesis_count'] - probability.shape[-1]
        probability = F.pad(probability, (0, missing_hypotheses))
        joint_address = F.pad(joint_address, (0, 0, 0, missing_hypotheses), value=-1)
        full_hypothesis = _scatter_rows(marginal[..., :c, :], packed_address, keep, rows)
        full_hypothesis = torch.cat((full_hypothesis, marginal[..., -1:, :]), dim=2).transpose(-1, -2)
        return ReaderPrediction(
            _scatter_rows(logits, packed_address, keep, rows),
            _scatter_rows(logits.softmax(-1), packed_address, keep, rows),
            visible.flatten(2), _scatter_rows(embedding, packed_address, keep, rows),
            x['observed'], alpha, vacancy, full_hypothesis, probability, joint_address,
            (1. - probability.sum(-1)).clamp_min(0.),
            _scatter_rows(self.junction(embedding).squeeze(-1).sigmoid(), packed_address, keep, rows),
            link - self.link_dustbin, support, packed_address, keep, x['cue_used'], prepared.task,
            x['request'], _scatter_rows(quality, packed_address, keep, rows), self.model_version,
        )


def candidate_evidence(prediction):
    """Best same-packet pair of distinct frames with junction-aware side score."""

    def safe_sqrt(value):
        # sqrt'(0) is infinite. The shifted form is exactly zero at zero,
        # preserves the absence mask, and has a finite slope for gradients.
        epsilon = value.new_tensor(1.e-12)
        return (value.clamp_min(0.) + epsilon).sqrt() - epsilon.sqrt()

    b, s, rows, roles = prediction.probabilities.shape
    slots = rows // (PROGRAMS * FRAMES)
    scores = prediction.probabilities[..., :2].reshape(b, s, PROGRAMS, FRAMES, slots, 2)
    junction = getattr(prediction, 'junction_probability', None)
    if junction is None:
        junction = torch.ones_like(prediction.probabilities[..., 0])
    junction = junction.reshape(b, s, PROGRAMS, FRAMES, slots)
    # A side claim is useful only when the same echo is also near a public
    # junction.  Main-vessel evidence keeps the original score.  Archived v1
    # readers were calibrated before the junction head existed; preserve their
    # published scoring semantics when an old prediction is evaluated.
    scores = scores.clone()
    if getattr(prediction, 'model_version', 'v2') != 'v1':
        scores[..., 1] = scores[..., 1] * junction
    best, slot = scores.max(dim=4)
    top, frames = best.topk(2, dim=3)
    pair_score = safe_sqrt(top.prod(dim=3))
    pair_score = pair_score * prediction.request[..., None, :]
    pair_score = pair_score * safe_sqrt(
        (1. - prediction.hypothesis_probability[..., -1]).clamp_min(0.)[..., None, :],
    )
    score, program = pair_score.max(dim=2)
    gather = program[:, :, None, None, :].expand(b, s, 1, 2, 2)
    chosen_frames = frames.gather(2, gather).squeeze(2)
    pair_slot = slot.gather(3, frames).gather(2, gather).squeeze(2)
    address = program[:, :, None, :] * (FRAMES * slots) + chosen_frames * slots + pair_slot
    address = address.transpose(-1, -2).masked_fill(~(score > 0.)[..., None], -1)
    return score, address


def decision(prediction, calibration):
    raw, address = candidate_evidence(prediction)
    risk = torch.zeros_like(raw)
    accepted = torch.zeros_like(raw, dtype=torch.bool)
    absent_accepted = torch.zeros_like(raw, dtype=torch.bool)
    absence = prediction.presence_alpha[..., 1] / prediction.presence_alpha.sum(-1)
    for task in ('full', 'cued'):
        for cue in (False, True):
            selected = ((prediction.task == (task == 'cued')) & (prediction.cue_used == cue))[:, None, None]
            rules = calibration['strata'][f'{task}:{int(cue)}']
            temp = raw.new_tensor(rules['temperature']).view(1, 1, 2)
            threshold = raw.new_tensor(rules['threshold']).view(1, 1, 2)
            bias = raw.new_tensor(rules['bias']).view(1, 1, 2)
            probability = (raw.clamp(1.e-5, 1. - 1.e-5).logit() / temp + bias).sigmoid()
            risk = torch.where(selected, probability, risk)
            accepted |= selected & (probability >= threshold)
            absence_threshold = raw.new_tensor(rules['absent_threshold']).view(1, 1, 2)
            absent_accepted |= selected & (absence >= absence_threshold)
    accepted &= prediction.observed[..., None] & prediction.request & (address[..., 0] >= 0)
    absent_accepted &= prediction.observed[..., None] & prediction.request & ~accepted & (prediction.vacancy <= .6)
    return {
        'probability': risk, 'accepted': accepted, 'address': address,
        'absence_probability': absence, 'absent_accepted': absent_accepted,
        'vacancy': prediction.vacancy, 'request': prediction.request, 'observed': prediction.observed,
    }


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


class FrozenReader:
    def __init__(self, model, calibration, manifest, fingerprint):
        self.model = model.eval().requires_grad_(False)
        self.calibration = calibration
        self.manifest = manifest
        self.fingerprint = fingerprint
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def predict(self, public, history, *, task='full', cue_mask=None):
        order = history if isinstance(history, (np.ndarray, torch.Tensor)) else history_order(history)
        prepared = prepare_public(
            public, task=task, materials=self.model.config['materials'],
            geometry_version=self.model.config.get('geometry_version', GEOMETRY_VERSION), device=self.device,
        )
        return self.model(prepared, order, correlation=self.calibration['correlation'], cue_mask=cue_mask)

    def decision(self, prediction):
        return decision(prediction, self.calibration)


def reader_config_from_weights(weights):
    """Return an explicit architecture config, including legacy descriptors.

    Pre-v2 checkpoints did not serialize a model/geometry version.  Their
    parameter shapes are unambiguous (the old node input and edge projection
    widths), so infer v1 only for that exact signature; all new checkpoints
    must carry the explicit v2 fields written by ``UnifiedReader.config``.
    """
    config = dict(weights.get('config', {}))
    if 'model_version' not in config:
        state = weights.get('state_dict', {})
        node = state.get('node.0.weight')
        edge = state.get('material_edge.weight')
        legacy = (
            node is not None and int(node.shape[-1]) == LEGACY_NODE_WIDTH
            and edge is not None and tuple(edge.shape) == (1, LEGACY_IPE_WIDTH)
        )
        config['model_version'] = 'v1' if legacy else 'v2'
    config.setdefault('geometry_version', config['model_version'])
    if 'graph_layers' not in config:
        config['graph_layers'] = 2 if 'graph2.0.weight' in weights.get('state_dict', {}) else 1
    return config


def load_frozen_reader(bundle, *, require_gate=True, device='cpu'):
    """Load an immutable reader and verify its evidence provenance."""
    bundle = Path(bundle)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest['format'] != FORMAT:
        raise ValueError('Unsupported reader manifest')
    names = ('weights.pt', 'fit.json', 'calibration.json', 'gate.json')
    for name in names:
        if digest(bundle / name) != manifest['sha256'][name]:
            raise ValueError(f'Reader artifact digest mismatch: {name}')
    gate = json.loads((bundle / 'gate.json').read_text())
    calibration = json.loads((bundle / 'calibration.json').read_text())
    fit = json.loads((bundle / 'fit.json').read_text())
    if (calibration['weights_sha256'] != manifest['sha256']['weights.pt']
            or gate['weights_sha256'] != manifest['sha256']['weights.pt']
            or fit['weights_sha256'] != manifest['sha256']['weights.pt']
            or gate['calibration_sha256'] != manifest['sha256']['calibration.json']
            or calibration['fit_sha256'] != manifest['sha256']['fit.json']
            or gate['fit_sha256'] != manifest['sha256']['fit.json']
            or manifest['extra_sources'] != fit['extra_sources']
            or manifest['feedback_authorization'] != fit['feedback_authorization']
            or manifest['resume_identity'] != fit['resume_identity']
            or len({report['stage'] for report in (manifest, fit, calibration, gate)}) != 1):
        raise ValueError('Reader gate, calibration and weights describe different models')
    if require_gate and not gate['passed']:
        raise ValueError('Reader did not meet all formal gates')
    weights = torch.load(bundle / 'weights.pt', map_location=device, weights_only=True)
    if weights.get('format') != FORMAT or weights.get('stage') != manifest['stage']:
        raise ValueError('Frozen weights format or stage differs from manifest')
    from .reader_rounds import check_bundle_round
    check_bundle_round(manifest, fit, calibration, gate, weights)
    if manifest.get('round', 0) > 0:
        rollout = manifest['sha256']['teacher_rollout.json']
        if gate['teacher_closed_loop']['sha256'] != rollout or digest(bundle / 'teacher_rollout.json') != rollout:
            raise PermissionError('Frozen reader has no matching closed-loop teacher evidence')
    model = UnifiedReader(**reader_config_from_weights(weights)).to(device)
    model.load_state_dict(weights['state_dict'])
    return FrozenReader(model, calibration, manifest, digest(bundle / 'manifest.json'))

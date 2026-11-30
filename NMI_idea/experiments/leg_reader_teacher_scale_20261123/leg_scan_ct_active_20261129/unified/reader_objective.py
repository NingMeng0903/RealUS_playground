"""Optimization losses for the unified reader. All graph targets are offline."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .reader import FLOOR, SITES

LOSS_WEIGHTS = {
    'role': 1., 'selection': .44, 'association': .24, 'junction': .55,
    'geodesic': .40, 'branch': .30, 'cross_case': .08, 'old_address': 1.10, 'evidential': .32,
}
CLASS_WEIGHTS = (1., 2.1, 1., 1.25, 1.65)
UNIT_EPS = 1.e-6


def _safe_unit(value):
    """Unit vectors with a finite zero-vector derivative."""
    squared = value.square().sum(-1, keepdim=True)
    return value * (squared + UNIT_EPS ** 2).rsqrt()


def masked_mean(values, support):
    return (values * support).sum() / support.sum().clamp_min(1)


def truth_arrays(data, ids, device):
    return {
        'label': torch.as_tensor(data.label[ids], device=device, dtype=torch.long),
        'topology': torch.as_tensor(data.topology[ids], device=device, dtype=torch.long),
        'presence': torch.as_tensor(data.present[ids], device=device),
        'junction': torch.as_tensor(
            data.private['near_query_junction'][ids].reshape(len(ids), SITES, -1), device=device,
        ),
    }


def nll(prediction, label):
    logs = prediction.role_logits.log_softmax(-1)
    return -logs.gather(-1, label.clamp_min(0)[..., None]).squeeze(-1)


def transport_loss(prediction, semantic):
    """Partial entropic transport between all acquired compatible echoes.

    Real slots compete for match mass while a finite-capacity dustbin allows
    unmatched echoes and absent tracks. Labels only define the training target
    distribution of real associations, never the correspondence graph.
    """
    b, s, c = prediction.packed_valid.shape
    n = s * c
    labels = semantic.gather(2, prediction.packed_address).reshape(b, n)
    available = prediction.packed_valid.reshape(b, n)
    link_support = prediction.link_support
    # Keep unavailable edges at a finite floor. The explicit dustbin row and
    # column then remain a stable fallback even when a packet has no rows.
    real = prediction.link_logits.masked_fill(~link_support, FLOOR)
    dust = torch.zeros_like(available, dtype=real.dtype).masked_fill(~available, FLOOR)
    score = torch.cat((F.pad(real, (0, 0, 0, 1), value=0.),
                       F.pad(dust, (0, 1), value=0.)[..., None]), dim=-1)
    score = torch.cat((score[..., :n, :], F.pad(dust, (0, 1), value=0.)[:, None, :]), dim=-2)
    count = available.sum(-1, keepdim=True)
    log_mass = torch.where(available, 0., FLOOR).to(score)
    log_mass = torch.cat((log_mass, count.clamp_min(1.).to(score).log()), dim=-1)
    log_mass = log_mass - (2. * count.clamp_min(1)).to(score).log()
    u = torch.zeros_like(log_mass)
    v = torch.zeros_like(log_mass)
    for _ in range(5):
        u = log_mass - torch.logsumexp(score + v[:, None, :], dim=-1)
        v = log_mass - torch.logsumexp(score + u[..., None], dim=-2)
    transport = (score + u[..., None] + v[:, None, :])[:, :n]
    log_conditional = transport - torch.logsumexp(transport, dim=-1, keepdim=True)
    target = link_support & (labels[..., :, None] >= 0) & (labels[..., :, None] == labels[..., None, :])
    target = torch.cat((target, ~target.any(-1, keepdim=True)), dim=-1)
    return masked_mean(-(log_conditional * target).sum(-1) / target.sum(-1), available)


def geometry_loss(prediction, data, ids):
    """Parameter-free scale-adaptive geodesic tree metric preservation.

    Normalizes each episode's vascular graph distances by its own empirical
    local (25th-percentile) and global (95th-percentile) geodesic scales via
    log(1 + d / s_loc) / log(1 + s_max / s_loc).  This adapts automatically
    between short local scans (~60 mm) and whole-leg scans (~700 mm) without
    any hardcoded mm scale constant or long-range saturation.
    """
    losses = []
    eps = 1.e-12
    for batch, case in enumerate(ids):
        address, distance = data.geodesic_samples[case]
        if len(address) < 2:
            continue
        s, r = torch.as_tensor(address.T, device=prediction.embedding.device, dtype=torch.long)
        visible = prediction.visible[batch, s, r]
        emb = _safe_unit(prediction.embedding[batch, s, r])
        # Shifted Euclidean chord distance ||z_i - z_j|| / 2 in [0, 1] with
        # finite derivative at zero (no cdist NaN).
        difference = emb[:, None, :] - emb[None, :, :]
        latent = (difference.square().sum(-1) * .25 + eps).sqrt() - eps ** .5
        mm = torch.as_tensor(distance, device=emb.device, dtype=emb.dtype)
        finite = torch.isfinite(mm)
        mm_safe = torch.where(finite, mm.clamp_min(0.), torch.zeros_like(mm))
        eye = torch.eye(len(s), dtype=torch.bool, device=s.device)
        valid_pair = visible[:, None] & visible[None, :] & ~eye
        if not valid_pair.any():
            continue
        pos = mm_safe[valid_pair & finite & (mm_safe > 0.)]
        if len(pos):
            s_loc = torch.quantile(pos, .25).clamp_min(1.e-3)
            s_max = torch.quantile(pos, .95).clamp_min(s_loc * 1.1)
            fin_target = (torch.log1p(mm_safe / s_loc) / torch.log1p(s_max / s_loc)).clamp(0., 1.)
        else:
            fin_target = torch.zeros_like(mm_safe)
        target = torch.where(finite, fin_target, torch.ones_like(fin_target))
        weights = valid_pair.to(emb)
        stress = masked_mean(F.smooth_l1_loss(latent, target, reduction='none', beta=.10), weights)
        # Scale-free Pearson correlation alignment over all observed pairs.
        lv = latent[valid_pair]
        tv = target[valid_pair]
        t_std = tv.std(unbiased=False)
        if len(lv) >= 4 and t_std > 1.e-5:
            l_centered = lv - lv.mean()
            t_centered = tv - tv.mean()
            denom = (l_centered.square().sum() * t_centered.square().sum() + eps).sqrt()
            corr_loss = .5 * (1. - (l_centered * t_centered).sum() / denom)
            stress = stress + .35 * corr_loss
        losses.append(stress)
    return torch.stack(losses).mean() if losses else prediction.embedding.sum() * 0.


def branch_contrast_loss(prediction, topology):
    """Parameter-free same-branch vs cross-branch latent tree separation.

    Uses offline branch continuation IDs (never vessel names) to separate
    distinct vascular limbs cleanly at bifurcations while keeping echoes on
    the same continuous vessel tube cohesive.
    """
    losses = []
    tau = 6.5
    b = prediction.embedding.shape[0]
    for batch in range(b):
        valid = prediction.visible[batch] & (topology[batch] >= 0)
        if int(valid.sum()) < 3:
            continue
        emb = _safe_unit(prediction.embedding[batch][valid])
        topo = topology[batch][valid]
        eye = torch.eye(len(topo), dtype=torch.bool, device=topo.device)
        same = (topo[:, None] == topo[None, :]) & ~eye
        diff = topo[:, None] != topo[None, :]
        has_both = same.any(-1) & diff.any(-1)
        if not has_both.any():
            continue
        sim = (emb @ emb.T) * tau
        same_f = same[has_both].to(emb)
        diff_f = diff[has_both].to(emb)
        sim_b = sim[has_both]
        # Class-balanced log-mean-exp contrastive ranking per anchor echo.
        pos_lse = torch.logsumexp(sim_b.masked_fill(~same[has_both], -1.e4), dim=-1) - same_f.sum(-1).log()
        neg_lse = torch.logsumexp(sim_b.masked_fill(~diff[has_both], -1.e4), dim=-1) - diff_f.sum(-1).log()
        losses.append(F.softplus(neg_lse - pos_lse).mean())
    return torch.stack(losses).mean() if losses else prediction.embedding.sum() * 0.


def cross_case_loss(prediction, label):
    """Station-stratified cross-leg alignment for main trunk and side junctions.

    Aligning per (station, role) for main and side preserves the proximal-to-
    distal S0..S5 tree trunk instead of folding all stations into one cluster,
    and avoids collapsing distinct rival branches together.
    """
    z = _safe_unit(prediction.embedding)  # (B, S, R, W)
    b, s = z.shape[:2]
    roles = F.one_hot(label.clamp_min(0), 5)[..., :2].to(z) * prediction.visible[..., None]  # (B, S, R, 2)
    counts = roles.sum(2)  # (B, S, 2)
    mean = _safe_unit(torch.einsum('bsrw,bsrc->bscw', z, roles)).reshape(b, s * 2, -1)
    counts = counts.reshape(b, s * 2)
    cosine = torch.einsum('bcw,adw->bcad', mean, mean)
    other = ~torch.eye(b, device=mean.device, dtype=torch.bool)[:, None, :, None]
    same = torch.eye(s * 2, device=mean.device, dtype=torch.bool)[None, :, None, :]
    support = (counts > 0)[:, :, None, None] & (counts > 0)[None, None, :, :] & other
    return masked_mean(torch.where(same, .25 * (1. - cosine), F.relu(cosine - .35)), support)


def evidential_loss(prediction, labels, present, rank):
    seen = (prediction.visible[..., None] & (labels[..., None] == torch.arange(2, device=labels.device))).any(2)
    # On a 5 cm linear probe, >=2 distinct packets at a station provide
    # sufficient multi-view support to supervise absence evidence.
    sufficient_observation = rank.gt(0).sum(-1) >= 2
    contextual = prediction.request.clone()
    contextual[..., 1] |= prediction.task[:, None]
    known = contextual & prediction.observed[..., None] & (
        seen | (~present & sufficient_observation[..., None])
    )
    alpha = prediction.presence_alpha
    index = (~present).long()
    class_alpha = alpha.gather(-1, index[..., None]).squeeze(-1)
    fit = torch.digamma(alpha.sum(-1)) - torch.digamma(class_alpha)
    # Penalize confident opposing evidence. A present but unobserved branch
    # remains low-evidence even if its revealed structural label is present.
    opposing = alpha.gather(-1, (1 - index)[..., None]).squeeze(-1)
    known_loss = masked_mean(fit + .015 * (opposing - 1.).square(), known)
    unclear = contextual & prediction.observed[..., None] & ~known
    return known_loss + .08 * masked_mean((alpha - 1.).square().sum(-1), unclear)


def supervised(prediction, label, truth, rank):
    valid = prediction.visible
    class_weight = prediction.role_logits.new_tensor(CLASS_WEIGHTS)[label.clamp_min(0)]
    role_loss = masked_mean(nll(prediction, label), class_weight * valid)
    role_events = (label[..., None] == torch.arange(2, device=label.device)) & valid[..., None]
    # A side-branch hypothesis is meaningful at the queried junction only.
    # Keep the public role label unchanged for identity loss, while restricting
    # selection supervision to the physical junction evidence used at eval.
    junction = truth['junction'].to(torch.bool) & valid
    role_events = role_events.clone()
    role_events[..., 1] &= junction
    event_mass = (prediction.hypothesis_probability[..., :-1] * role_events.transpose(2, 3)).sum(-1)
    event = torch.where(role_events.any(2), event_mass, prediction.hypothesis_probability[..., -1])
    selection = masked_mean(-event.clamp_min(1.e-7).log(), prediction.request & prediction.observed[..., None])
    junction = truth['junction'].float()
    junction_support = valid & (prediction.request[..., 1, None] | prediction.task[:, None, None])
    junction_weights = (1. + 2. * junction) * junction_support
    # Give side-labelled rows enough weight to learn the distinction between
    # a true query-junction witness and a geometrically similar remote side
    # echo. This multiplies both positive and negative side examples.
    junction_weights = junction_weights * torch.where(
        label == 1, label.new_tensor(2.), label.new_tensor(1.),
    )
    junction_loss = masked_mean(
        F.binary_cross_entropy(prediction.junction_probability.clamp(1.e-6, 1 - 1.e-6), junction,
                               reduction='none'), junction_weights,
    )
    return role_loss, selection, junction_loss, evidential_loss(prediction, label, truth['presence'], rank)


def paired_loss(before, repeat, active, label, matched):
    old = before.visible & repeat.visible & active.visible & matched[:, None, None]
    reference = nll(before, label).detach()
    updated = nll(active, label)
    correct = before.role_logits.argmax(-1) == label
    # Improvements target mistaken or weak old assignments. Correct confident
    # assignments are strictly protected against damage by active review views.
    target_gain = torch.where(correct, 0., .18)
    monotonic = F.relu(updated - reference + target_gain)
    repeat_nll = nll(repeat, label)
    if_repeat_improves = repeat_nll.detach()
    active_advantage = F.relu(updated - if_repeat_improves + torch.where(correct, 0., .10))
    repeat_confidence = repeat.probabilities.amax(-1)
    before_confidence = before.probabilities.detach().amax(-1)
    # Repeating a correct old address must not be rewarded for becoming more
    # confident. Only mistaken old assignments get the redundant-evidence term.
    redundant_gain = F.relu(repeat_confidence - before_confidence - .035) * (~correct)
    # Keep the repeat branch supervised. The reference is detached so this
    # protects the repeat prediction without turning it into a second actor.
    before_protect = F.relu(repeat_nll - reference + .01)
    return masked_mean(
        monotonic + 1.5 * active_advantage + .15 * redundant_gain + .20 * before_protect,
        old,
    )


def training_loss(model, data, ids, device, cue_mask, correlation):
    prepared = data.prepare(model.config['materials']).subset(ids).to(device)
    truth = truth_arrays(data, ids, device)
    histories = {
        key: torch.as_tensor(value[ids], device=device)
        for key, value in data.order.items()
    }
    order = histories['active_order']
    active = model(prepared, order, cue_mask=cue_mask, correlation=correlation)
    role, select, junction, evidential = supervised(active, truth['label'], truth, order)
    align = transport_loss(active, truth['topology'])
    geo = geometry_loss(active, data, ids)
    branch = branch_contrast_loss(active, truth['topology'])
    cross = cross_case_loss(active, truth['label'])
    matched = torch.as_tensor(data.matched_pair[ids], device=device)
    # ReaderData also marks identical no-review rows as matched so they remain
    # in unconditional scoring. They have no correction event and must not
    # receive the old-address improvement margin.
    changed = (histories['review_order_repeat'] != histories['review_order_active']).any((1, 2))
    paired_changed = matched & changed
    old = role * 0.
    if matched.any():
        before = model(prepared, histories['before_order'], cue_mask=cue_mask, correlation=correlation, stable=True)
        repeat = model(prepared, histories['review_order_repeat'], cue_mask=cue_mask, correlation=correlation,
                       stable=True)
        review = model(prepared, histories['review_order_active'], cue_mask=cue_mask, correlation=correlation,
                       stable=True)
        before_role, before_selected, _, early_evidence = supervised(
            before, truth['label'], truth, histories['before_order'],
        )
        repeat_role, repeat_selected, _, _ = supervised(
            repeat, truth['label'], truth, histories['review_order_repeat'],
        )
        evidence_from_review = supervised(review, truth['label'], truth, histories['review_order_active'])
        role = .55 * role + .15 * before_role + .15 * repeat_role + .15 * evidence_from_review[0]
        select = .70 * select + .15 * before_selected + .15 * repeat_selected
        evidential = .7 * evidential + .3 * early_evidence
        old = paired_loss(before, repeat, review, truth['label'], paired_changed)
    counterpart = data.feedback_partner[ids]
    realized = counterpart >= 0
    if realized.any():
        current = prepared.subset(realized)
        matching = data.prepare(model.config['materials']).subset(counterpart[realized]).to(device)
        cue = cue_mask[realized]
        current_cases = ids[realized]
        past = model(current, data.order['feedback_prefix_order'][current_cases], cue_mask=cue,
                     correlation=correlation, stable=True)
        retry = model(matching, data.order['feedback_review_order'][counterpart[realized]], cue_mask=cue,
                      correlation=correlation, stable=True)
        review = model(current, data.order['feedback_review_order'][current_cases], cue_mask=cue,
                       correlation=correlation, stable=True)
        paired = torch.ones(int(realized.sum()), device=device, dtype=torch.bool)
        old = old + paired_loss(past, retry, review, truth['label'][realized], paired)
    terms = dict(role=role, selection=select, association=align, junction=junction, geodesic=geo,
                 branch=branch, cross_case=cross, old_address=old, evidential=evidential)
    total = sum(LOSS_WEIGHTS[key] * value for key, value in terms.items())
    return total, {key: float(value.detach()) for key, value in terms.items()}

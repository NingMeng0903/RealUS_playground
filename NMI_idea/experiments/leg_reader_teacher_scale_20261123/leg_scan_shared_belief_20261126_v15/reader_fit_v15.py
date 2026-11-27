"""Fit and verify the shared v15 identity graph on a local CUDA device."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

import identity_v15 as ident
from study_v9 import atomic_json, digest


ROLES = {v: i for i, v in enumerate(ident.ROLE_LABELS)}
WIDTHS = {"local": 24, "shared": 20, "fused": 40}


@dataclass(frozen=True)
class Supervised:
    graph: ident.Graph
    region: np.ndarray
    label: np.ndarray
    instance: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True)
class Pair:
    before: Supervised
    after: Supervised
    first: np.ndarray
    last: np.ndarray
    evidence: np.ndarray
    proposed: np.ndarray
    keys: np.ndarray
    # 0 = no fresh evidence, 1 = same-track fresh view, 2 = track-split or
    # cross-window fresh view.  The field is optional for frozen v15 pairs.
    evidence_kind: object = None


def _supervised(snapshot, graph):
    if graph is None:
        return None
    rows = graph.rows
    region, semantic, instance = (np.asarray(snapshot[k])[rows] for k in ("region", "label", "instance"))
    labels = np.fromiter((ROLES[int(x)] for x in semantic), dtype=np.int64, count=len(rows))
    # Each simulator instance contributes comparably despite repeated views.
    # Artifact and mixed echoes have no instance; count them by role/region.
    values = np.column_stack((region, semantic, instance))
    _, inverse, count = np.unique(values, return_inverse=True, return_counts=True, axis=0)
    weight = np.sqrt(1. / count[inverse]).astype(np.float32)
    weight /= weight.mean()
    return Supervised(graph, region.astype(int) - ident.REGIONS[0], labels, instance, weight)


def _addresses(snap):
    return np.column_stack((snap["frame"], snap["slot"])).astype(np.int64)


def _match(pair, before, after):
    if before is None or after is None or int(pair["region"]) not in ident.REGIONS:
        return None
    b, a = pair["before"], pair["after"]
    bg, ag = before.graph, after.graph
    region = int(pair["region"])
    bk, ak = _addresses(b)[bg.rows], _addresses(a)[ag.rows]
    ax = {tuple(key): i for i, key in enumerate(ak)}
    named = {tuple(keys) for keys in pair.get("keys", ()) if keys is not None}
    old = np.flatnonzero(before.region == region - ident.REGIONS[0])
    merit = bg.prior[old] + .30 * b["quality"][bg.rows[old]]
    keep = np.lexsort((-merit, bg.object_of_row[old]))
    _, start = np.unique(bg.object_of_row[old][keep], return_index=True)
    first = list(dict.fromkeys([i for i in old if tuple(bk[i]) in named] + old[keep[start]].tolist()))
    if not first:
        return None
    first = np.asarray(first, dtype=int)
    last = np.asarray([ax.get(tuple(bk[i]), -1) for i in first], dtype=int)
    exists = last >= 0
    if not exists.all():
        raise ValueError("An old echo address was absent after evidence acquisition")
    if np.any(before.label[first] != after.label[last]) or np.any(before.instance[first] != after.instance[last]):
        raise ValueError("A matched echo changed its offline identity")
    old_frame = int(np.max(b["frame"], initial=-1))
    start_tick = max(int(pair.get("start_tick", old_frame + 1)), old_frame + 1)
    before_view = np.column_stack((np.rint(b["station"]), np.rint(b["sector"]) % 24)).astype(int)
    after_view = np.column_stack((np.rint(a["station"]), np.rint(a["sector"]) % 24)).astype(int)
    b_track, a_track = np.asarray(b["track"]), np.asarray(a["track"])
    new = a["frame"] >= start_tick
    a_label, a_inst = np.asarray(a["label"]), np.asarray(a["instance"])
    evidence = []
    for u, v in zip(first, last, strict=True):
        i, j = bg.rows[u], ag.rows[v]
        past = {tuple(w) for w in before_view[b_track == b_track[i]]}
        arrived = new & (a_track == a_track[j])
        if before.instance[u] >= 0:
            arrived &= a_inst == before.instance[u]
        else:
            arrived &= a_label == a_label[j]
        evidence.append(any(tuple(w) not in past for w in after_view[arrived]))
    proposed = np.asarray([tuple(bk[i]) in named for i in first], dtype=bool)
    return Pair(before, after, first, last, np.asarray(evidence, dtype=bool), proposed, bk[first])


def _match_revised(pair, before, after):
    """Match a pair while retaining fresh split/cross-window evidence.

    The frozen matcher intentionally required the post-action echo to retain
    the old public track.  A re-window can legitimately split a track, so the
    revised matcher accepts a fresh view when offline instance/semantic truth
    still agrees, regardless of track id.  This is used only to form training
    evidence; no truth field is exposed to the reader.
    """
    if before is None or after is None or int(pair["region"]) not in ident.REGIONS:
        return None
    b, a = pair["before"], pair["after"]
    bg, ag = before.graph, after.graph
    region = int(pair["region"])
    bk, ak = _addresses(b)[bg.rows], _addresses(a)[ag.rows]
    ax = {tuple(key): i for i, key in enumerate(ak)}
    named = {tuple(keys) for keys in pair.get("keys", ()) if keys is not None}
    old = np.flatnonzero(before.region == region - ident.REGIONS[0])
    merit = bg.prior[old] + .30 * b["quality"][bg.rows[old]]
    keep = np.lexsort((-merit, bg.object_of_row[old]))
    _, start = np.unique(bg.object_of_row[old][keep], return_index=True)
    first = list(dict.fromkeys([i for i in old if tuple(bk[i]) in named] + old[keep[start]].tolist()))
    if not first:
        return None
    first = np.asarray(first, dtype=int)
    last = np.asarray([ax.get(tuple(bk[i]), -1) for i in first], dtype=int)
    if not np.all(last >= 0):
        raise ValueError("An old echo address was absent after revised evidence acquisition")
    if np.any(before.label[first] != after.label[last]) or np.any(before.instance[first] != after.instance[last]):
        raise ValueError("A matched echo changed its offline identity")
    old_frame = int(np.max(b["frame"], initial=-1))
    start_tick = max(int(pair.get("start_tick", old_frame + 1)), old_frame + 1)
    before_view = np.column_stack((np.rint(b["station"]), np.rint(b["sector"]) % 24)).astype(int)
    after_view = np.column_stack((np.rint(a["station"]), np.rint(a["sector"]) % 24)).astype(int)
    b_track, a_track = np.asarray(b["track"]), np.asarray(a["track"])
    new = np.asarray(a["frame"]) >= start_tick
    a_label, a_inst = np.asarray(a["label"]), np.asarray(a["instance"])
    evidence, kind = [], []
    for u, v in zip(first, last, strict=True):
        i, j = bg.rows[u], ag.rows[v]
        past = {tuple(w) for w in before_view[b_track == b_track[i]]}
        fresh_view = np.asarray([tuple(w) not in past for w in after_view], dtype=bool)
        if before.instance[u] >= 0:
            same_truth = a_inst == before.instance[u]
        else:
            same_truth = a_label == a_label[j]
        same_track = a_track == a_track[j]
        fresh = new & fresh_view & same_truth
        same = fresh & same_track
        split = fresh & ~same_track
        evidence.append(bool(np.any(fresh)))
        kind.append(2 if np.any(split) else (1 if np.any(same) else 0))
    proposed = np.asarray([tuple(bk[i]) in named for i in first], dtype=bool)
    return Pair(before, after, first, last, np.asarray(evidence, dtype=bool), proposed, bk[first],
                np.asarray(kind, dtype=np.int8))


def _prepare(examples, include_pairs, *, revised=False):
    prepared = []
    for ex in examples:
        terminal = ex["terminal"]
        term = _supervised(terminal, ident.build_graph(terminal))
        if term is None:
            raise ValueError("A complete identity training episode has no late echoes")
        pairs = []
        if include_pairs:
            for p in ex.get("pairs", ()):
                before, after = p["before"], p["after"]
                matcher = _match_revised if revised else _match
                pair = matcher(p, _supervised(before, ident.build_graph(before)),
                               _supervised(after, ident.build_graph(after)))
                if pair is not None:
                    pairs.append(pair)
        prepared.append((term, pairs))
    return prepared


def _pack(views, torch, device):
    place = {k: [] for k in ("x", "context", "prior", "roles", "object", "view", "view_group", "view_weight",
                              "view_correlation",
                              "group", "group_region", "group_rep", "group_weight", "scene",
                              "row_region", "label", "weight")}
    row_base, group_base, object_base = 0, 0, 0
    starts = []
    for i, example in enumerate(views):
        g = example.graph
        starts.append(row_base)
        correlation = getattr(g, "view_correlation", None)
        if correlation is None:
            correlation = np.ones(len(g.view_rows), dtype=np.float32)
        part = {"x": g.x, "context": g.context, "prior": g.prior, "roles": g.roles,
                "object": g.object_of_row + object_base, "view": g.view_rows + row_base,
                "view_group": g.group_of_row[g.view_rows] + group_base,
                "view_weight": g.view_weight, "view_correlation": correlation,
                "group": g.group_of_row + group_base,
                "group_region": g.group_region + 3*i, "group_rep": g.group_rep + row_base,
                "group_weight": g.group_weight, "scene": g.scene,
                "label": example.label, "weight": example.weight, "row_region": example.region + 3*i}
        for name, array in part.items():
            place[name].append(array)
        row_base += len(g.rows)
        group_base += len(g.group_region)
        object_base += g.object_count
    result = {k: torch.as_tensor(np.concatenate(v), device=device) for k, v in place.items()}
    result["n_object"] = object_base
    result["n_group"] = group_base
    result["n_case"] = len(views)
    return result, np.asarray(starts, dtype=int)


def _norm(rows):
    z = np.concatenate(rows).astype(np.float32)
    return z.mean(axis=0), z.std(axis=0).clip(.055, None)


def _make_net(torch, norm, device, *, revised=False, dropout=.10):
    from torch import nn
    from torch.nn import functional as F

    local, shared, fused = (WIDTHS[k] for k in ("local", "shared", "fused"))

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.revised = bool(revised)
            self.dropout_p = float(dropout)
            self.encode1 = nn.Linear(ident.WIDTH, 48)
            self.encode2 = nn.Linear(48, local)
            self.scene = nn.Linear(3 * (local + ident.CASE_WIDTH), shared)
            self.fuse = nn.Linear(2 * local + shared + ident.CONTEXT_WIDTH, fused)
            self.rank = nn.Linear(fused, 1)
            self.role = nn.Linear(fused, 8)
            self.unknown1 = nn.Linear(shared + 6, 20)
            self.unknown2 = nn.Linear(20, 1)
            for name, data in norm.items():
                self.register_buffer(name, torch.as_tensor(data))
            self.register_buffer("region_eye", torch.eye(3))
            nn.init.normal_(self.rank.weight, std=.012)
            nn.init.zeros_(self.rank.bias)
            nn.init.normal_(self.role.weight, std=.012)
            nn.init.zeros_(self.role.bias)

        @staticmethod
        def weighted(values, index, weight, n):
            total = values.new_zeros((n, values.shape[-1])).index_add_(0, index, values * weight[:, None])
            denom = values.new_zeros(n).index_add_(0, index, weight)
            return total / denom[:, None].clamp(min=1.e-6)

        def forward(self, d):
            x = ((d["x"].float() - self.center) / self.scale).clamp(-6., 6.)
            u = ((d["context"] - self.context_center) / self.context_scale).clamp(-6., 6.)
            local = F.silu(self.encode2(F.silu(self.encode1(x))))
            view = d["view"]
            pooled = self.weighted(local[view], d["object"][view], d["view_weight"], d["n_object"])
            n = d["n_case"] * 3
            region = d["group_region"]
            regional = self.weighted(local[d["group_rep"]], region, d["group_weight"], n)
            shared = F.silu(self.scene(torch.cat((regional, d["scene"]), dim=1).reshape(d["n_case"], -1)))
            feature = torch.cat((local, pooled[d["object"]], u, shared[d["row_region"] // 3]), dim=1)
            h = F.silu(self.fuse(feature))
            if self.revised and self.dropout_p:
                # Dropout is only an optimization-time regularizer.  Exported
                # NumPy inference runs eval mode and therefore has no random
                # path or hidden state to reproduce.
                h = F.dropout(h, p=self.dropout_p, training=self.training)
            logits = d["prior"] + ident.RESIDUAL * torch.tanh(self.rank(h)[:, 0] / 2.)
            roles = d["roles"].clamp(.005, 1.).log() + self.role(h)
            if self.revised:
                view = d["view"]
                view_group = d["view_group"]
                count_view = logits.new_zeros(d["n_group"]).index_add_(
                    0, view_group, torch.ones_like(view_group, dtype=logits.dtype))
                weight = d["view_weight"] / (
                    1. + ident.REVISED_POOL_CORRELATION * d["view_correlation"])
                weight = weight / (
                    1. + ident.REVISED_POOL_CORRELATION * (count_view[view_group] - 1.).clamp(min=0.))
                total = logits.new_zeros(d["n_group"]).index_add_(0, view_group, weight)
                center = logits.new_zeros(d["n_group"]).index_add_(
                    0, view_group, weight * logits[view]) / total.clamp(min=1.e-6)
                residual = torch.tanh((logits[view] - center[view_group]) / 2.)
                robust = logits.new_zeros(d["n_group"]).index_add_(
                    0, view_group, weight * residual) / total.clamp(min=1.e-6)
                g = (center + ident.REVISED_POOL_CAP * robust).clamp(-10., 10.)
            else:
                g = logits.new_full(region.shape, -1.e4).scatter_reduce_(0, d["group"], logits, reduce="amax")
            top = logits.new_full((n,), -1.e4).scatter_reduce_(0, region, g, reduce="amax")
            count = logits.new_zeros(n).index_add_(0, region, torch.ones_like(g))
            mean = logits.new_zeros(n).index_add_(0, region, g) / count.clamp(min=1.)
            summary = torch.cat((shared.repeat_interleave(3, dim=0), self.region_eye.repeat(d["n_case"], 1),
                                 top[:, None].clamp(-10., 10.) / 5., mean[:, None] / 5.,
                                 count[:, None].log1p() / 5.), dim=1)
            unknown = self.unknown2(F.silu(self.unknown1(summary)))[:, 0]
            return logits, roles, g, unknown

    return Reader().to(device)


def _losses(data, outputs, torch):
    from torch.nn import functional as F

    logits, roles, group_score, unknown = outputs
    region = data["row_region"]
    positive = data["label"] == 0
    top = unknown.new_full(unknown.shape, -1.e4).scatter_reduce_(
        0, data["group_region"], group_score, reduce="amax").maximum(unknown).detach()
    all_mass = (unknown - top).exp().index_add(0, data["group_region"],
                                              (group_score - top[data["group_region"]]).exp())
    target_best = unknown.new_full(unknown.shape, -1.e4).scatter_reduce_(
        0, region, logits.masked_fill(~positive, -1.e4), reduce="amax")
    rival_best = unknown.new_full(unknown.shape, -1.e4).scatter_reduce_(
        0, region, logits.masked_fill(positive, -1.e4), reduce="amax")
    has_target = target_best > -1.e3
    target = torch.where(has_target, target_best, unknown)
    region_weights = (1. + .40 * (torch.arange(len(unknown), device=logits.device) % 3 == 2))
    rank = ((all_mass.log() + top - target) * region_weights).mean()
    hard = F.softplus(.40 + rival_best - target_best.masked_fill(~has_target, 1.e4))
    hard = (hard * region_weights).mean()
    weight = data["weight"] * (1. + .55 * positive)
    identity = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none")
    role = F.cross_entropy(roles, data["label"], reduction="none")
    return rank + .24 * hard + .15 * (identity * weight).mean() + .24 * (role * weight).mean()


def _paired_loss(pairs, torch, device, net):
    from torch.nn import functional as F

    views = [x for pair in pairs for x in (pair.before, pair.after)]
    data, starts = _pack(views, torch, device)
    logits, roles, _, _ = net(data)
    before = np.concatenate([pair.first + offset for pair, offset in zip(pairs, starts[::2], strict=True)])
    after = np.concatenate([pair.last + offset for pair, offset in zip(pairs, starts[1::2], strict=True)])
    keys = torch.as_tensor(np.column_stack((before, after)), device=device)
    evidence = torch.as_tensor(np.concatenate([p.evidence for p in pairs]), device=device)
    proposed = torch.as_tensor(np.concatenate([p.proposed for p in pairs]), device=device)
    truth = data["label"][keys[:, 1]]
    b, a = logits[keys].unbind(dim=1)
    difference = a - b.detach()
    target = (truth == 0).float()
    weight = 1. + 1.5 * proposed
    change = F.softplus(.22 - difference * (2. * target - 1.))
    stable = F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none", beta=.25)
    sem = F.cross_entropy(roles[keys[:, 1]], truth, reduction="none")
    consistency = torch.where(evidence, .60 * change, .42 * stable)
    classification = F.binary_cross_entropy_with_logits(a, target, reduction="none")
    return ((.22 * classification + .16 * sem + consistency) * weight).sum() / weight.sum()


def _paired_loss_revised(pairs, torch, device, net):
    """Train pair changes from supervised before/after targets.

    Fresh evidence is allowed to come from a split or a new window.  Both
    endpoints still receive ordinary supervised BCE/role CE; the evidence
    term is an additional, target-grounded progress term rather than an
    unconditional signed-logit push.  In the absence of new evidence the
    only change term is a separate consistency penalty.
    """
    from torch.nn import functional as F

    views = [x for pair in pairs for x in (pair.before, pair.after)]
    data, starts = _pack(views, torch, device)
    logits, roles, _, _ = net(data)
    before = np.concatenate([pair.first + offset for pair, offset in zip(pairs, starts[::2], strict=True)])
    after = np.concatenate([pair.last + offset for pair, offset in zip(pairs, starts[1::2], strict=True)])
    keys = torch.as_tensor(np.column_stack((before, after)), device=device)
    evidence = torch.as_tensor(np.concatenate([p.evidence for p in pairs]), device=device)
    proposed = torch.as_tensor(np.concatenate([p.proposed for p in pairs]), device=device)
    kinds = torch.as_tensor(np.concatenate([
        p.evidence_kind if p.evidence_kind is not None else p.evidence.astype(np.int8)
        for p in pairs]), device=device)
    b, a = logits[keys].unbind(dim=1)
    truth_b, truth_a = data["label"][keys[:, 0]], data["label"][keys[:, 1]]
    target_b, target_a = (truth_b == 0).float(), (truth_a == 0).float()
    role_b, role_a = roles[keys[:, 0]], roles[keys[:, 1]]
    # Both predictions are supervised.  This avoids rewarding a large signed
    # change merely because a pair was marked proposed.
    bce_before = F.binary_cross_entropy_with_logits(b, target_b, reduction="none")
    bce_after = F.binary_cross_entropy_with_logits(a, target_a, reduction="none")
    ce_before = F.cross_entropy(role_b, truth_b, reduction="none")
    ce_after = F.cross_entropy(role_a, truth_a, reduction="none")
    progress = (2. * target_a - 1.) * a - (2. * target_b - 1.) * b.detach()
    evidence_change = F.softplus(.22 - progress)
    delta = a - b.detach()
    role_delta = role_a - role_b.detach()
    no_evidence = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=.25)
    no_evidence = no_evidence + .10 * F.smooth_l1_loss(
        role_delta, torch.zeros_like(role_delta), reduction="none", beta=.25).mean(dim=1)
    # Track-split/cross-window evidence is not thrown away, but is capped so
    # a burst of re-window frames cannot dominate terminal supervision.
    consistency = torch.where(evidence, (.55 + .12 * (kinds == 2).float()) * evidence_change,
                              .42 * no_evidence)
    weight = (1. + 1.25 * proposed).clamp(max=2.25)
    loss = (.26 * bce_before + .34 * bce_after + .13 * ce_before + .22 * ce_after + consistency)
    return (loss * weight).sum() / weight.sum().clamp(min=1.e-6)


def _bundle(net, norm, epoch, *, revised=False):
    return dict(format=ident.REVISED_FORMAT if revised else ident.FORMAT, width=ident.WIDTH,
                widths=WIDTHS, epoch=epoch, **norm,
                **({"pool_mode": "view_dedup_correlated_bounded_v1",
                    "pool_correlation": ident.REVISED_POOL_CORRELATION,
                    "pool_cap": ident.REVISED_POOL_CAP,
                    "clean_quality": ident.REVISED_CLEAN_QUALITY,
                    "reader_mode": "revised"} if revised else {}),
                weights={k: v.detach().cpu().numpy().copy() for k, v in net.named_parameters()})


def _distribution(model, prepared, *, revised=False):
    result = []
    for terminal, _ in prepared:
        g = terminal.graph
        z, _, shared = ident.numpy_encode(model, g)
        scores, null = (ident.numpy_pool_revised(model, g, z, shared) if revised
                        else ident.numpy_pool(model, g, z, shared))
        best = np.full(len(scores), len(z), dtype=int)
        if revised:
            # Robust pooling is not a row maximum, so equality with a pooled
            # group score is neither expected nor a safe representative rule.
            # Keep this training/evaluation representative public and
            # deterministic; the online revised selector separately applies
            # its clean-frame gate.
            for group in range(len(scores)):
                members = np.flatnonzero(g.group_of_row == group)
                if len(members):
                    best[group] = int(members[np.argmax(z[members])])
        else:
            tied = np.flatnonzero(z == scores[g.group_of_row])
            np.minimum.at(best, g.group_of_row[tied], tied)
        for region in range(3):
            ix = np.flatnonzero(g.group_region == region)
            candidate = scores[ix]
            values = np.r_[candidate, null[region]]
            y = np.r_[terminal.label[best[ix]] == 0, not np.any(terminal.label[best[ix]] == 0)]
            result.append((values, y, terminal.label[best[ix]]))
    return result


def _case_metrics(labels):
    labels = np.asarray(labels)
    result = {
        "layouts": len(labels), "strict": int(np.all(labels == 0, axis=1).sum()),
        "wrong": int(np.any(labels > 0, axis=1).sum()), "correct_regions": int((labels == 0).sum()),
    }
    for r, y in enumerate(labels.T, 1):
        result |= {f"r{r}_correct": int((y == 0).sum()), f"r{r}_artery": int((y == 1).sum()),
                   f"r{r}_wrong_branch": int((y > 0).sum()), f"r{r}_reject": int((y == -99).sum()),
                   f"r{r}_artifact": int(np.isin(y, (-1, -2)).sum())}
    return result


def _baselines(examples):
    return np.asarray([e["terminal"]["baseline_ids"] for e in examples], dtype=int)


def _decisions(distributions, baselines, temperature, threshold):
    y = baselines.copy()
    for i, (logits, _, role) in enumerate(distributions):
        case, r = divmod(i, 3)
        label = -99
        if len(role):
            p = softmax(logits / temperature)
            top = int(np.argmax(p[:-1]))
            if p[top] >= max(p[-1], threshold):
                label = ident.ROLE_LABELS[int(role[top])]
        y[case, r+ident.REGIONS[0]] = label
    return y


def _criterion(metrics):
    return (metrics["strict"], -metrics["wrong"], metrics["r6_correct"],
            metrics["correct_regions"], -metrics["r6_artery"])


def _calibrate(model, edges, examples):
    predictions = _distribution(model, edges)

    def objective(t):
        terms = [logsumexp(z / t) - logsumexp((z / t)[y]) for z, y, _ in predictions]
        return float(np.mean(terms))

    t = float(minimize_scalar(objective, bounds=(.35, 4.), method="bounded").x)
    base = _baselines(examples)
    trials = [(cut, _case_metrics(_decisions(predictions, base, t, cut)))
              for cut in (.00, .035, .06, .09, .12, .16, .21, .28, .36, .46, .58, .70, .82)]
    cut, measures = max(trials, key=lambda v: (*_criterion(v[1]), v[0]))
    model |= {"temperature": t, "threshold": cut}
    return {"threshold": cut, "temperature": t, "calibration_nll": objective(t), "outcome": measures,
            "threshold_sweep": [{ "threshold": k, "strict": v["strict"], "wrong": v["wrong"]}
                                for k, v in trials]}


def _calibration_scores(predictions, temperature):
    """Return independent multiclass NLL and Brier scores."""
    nll, brier = [], []
    for logits, truth, _ in predictions:
        p = softmax(logits / temperature)
        truth = np.asarray(truth, dtype=bool)
        if not truth.any():
            truth[-1] = True
        target = truth.astype(np.float32)
        target /= target.sum()
        nll.append(-float(np.log(np.maximum((p * target).sum(), 1.e-8))))
        brier.append(float(np.mean((p - target) ** 2)))
    return {"nll": float(np.mean(nll)) if nll else float("nan"),
            "brier": float(np.mean(brier)) if brier else float("nan")}


def _fixed_pool_comparison(model, examples, *, temperature, threshold):
    """Compare revised decisions with the same model under the old max pool."""
    base = _baselines(examples)
    revised = _decisions(_distribution(model, _prepare(examples, False), revised=True),
                         base, temperature, threshold)
    legacy = _decisions(_distribution(model, _prepare(examples, False), revised=False),
                        base, temperature, threshold)
    rev_metrics, old_metrics = _case_metrics(revised), _case_metrics(legacy)
    return {
        "revised": rev_metrics, "old_pool": old_metrics,
        "strict_gain": rev_metrics["strict"] - old_metrics["strict"],
        "wrong_change": rev_metrics["wrong"] - old_metrics["wrong"],
        "correct_region_gain": rev_metrics["correct_regions"] - old_metrics["correct_regions"],
        "fixed_old_winner_changed": int(np.any(revised != legacy, axis=1).sum()),
    }


def _calibrate_revised(model, edges, examples):
    """Calibrate revised logits independently from its threshold selection."""
    predictions = _distribution(model, edges, revised=True)

    def nll(t):
        return _calibration_scores(predictions, float(t))["nll"]

    t_nll = float(minimize_scalar(nll, bounds=(.35, 4.), method="bounded").x)
    t_brier = float(minimize_scalar(
        lambda value: _calibration_scores(predictions, float(value))["brier"],
        bounds=(.35, 4.), method="bounded").x)
    # NLL is used for the single deployed temperature; Brier remains an
    # independent selection/audit metric and is reported separately.
    t = t_nll
    base = _baselines(examples)
    trials = [(cut, _case_metrics(_decisions(predictions, base, t, cut)))
              for cut in (.00, .035, .06, .09, .12, .16, .21, .28, .36, .46, .58, .70, .82)]
    cut, measures = max(trials, key=lambda v: (*_criterion(v[1]), v[0]))
    model |= {"temperature": t, "threshold": cut}
    metrics = _calibration_scores(predictions, t)
    return {"threshold": cut, "temperature": t, "temperature_nll": t_nll,
            "temperature_brier": t_brier, "calibration_nll": metrics["nll"],
            "calibration_brier": metrics["brier"], "outcome": measures,
            "threshold_sweep": [{"threshold": k, "strict": v["strict"], "wrong": v["wrong"]}
                                for k, v in trials],
            "selection_metric": "independent_nll_then_fixed_threshold_criterion"}


def _read_old_pool(before, after, output, region, model, revised):
    """Rerank the previously available echo addresses after a new observation."""
    lookup = {key: i for i, key in enumerate(zip(after["frame"], after["slot"], strict=True))}
    candidates = [lookup[(before["frame"][i], before["slot"][i])]
                  for i in np.flatnonzero(before["region"] == region)]
    if not candidates:
        return -1
    rows = np.asarray(candidates)
    ids = output["object_id"]
    p = output["candidate_probability"]
    winner = rows[np.argmax(p[rows])]
    if p[winner] < max(output["unknown_probability"][region], model.get("threshold", .30)):
        return -1
    matching = rows[ids[rows] == ids[winner]]
    score = output["identity_score"][matching].copy()
    if revised:
        quality = after["quality"][matching]
        artifact = output["role_posterior"][matching, -2:].sum(axis=1)
        clean = (quality >= model.get("clean_quality", ident.REVISED_CLEAN_QUALITY)) & (artifact < .50)
        if not clean.any():
            return -1
        score += .20 * np.log(np.maximum(quality, .02)) + .30 * np.log(np.maximum(1. - artifact, .02))
        score[~clean] = -np.inf
    return int(matching[np.argmax(score)])


def evaluate_reader(model, examples, *, include_pairs=True, revised=False):
    """Grade v13 and v15 on the identical frozen public snapshots."""
    cases, old_ids, new_ids, evidence = [], [], [], Counter()
    paired_rows = []
    pool_rows = []
    for ex, base in zip(examples, _baselines(examples), strict=True):
        term = ex["terminal"]
        score_fn = ident.score_snapshot_revised if revised else ident.score_snapshot
        result = score_fn(model, term)
        selection = base.copy()
        for region in ident.REGIONS:
            row = result["selected_rows"][region]
            selection[region] = int(term["label"][row]) if row >= 0 else -99
        case = ex["case"]["identifier"] if isinstance(ex["case"], dict) else ex["case"]
        old_ids.append(base)
        new_ids.append(selection)
        cases.append({"case": case, "v13": base.tolist(), "v15": selection.tolist(),
                      "candidate_rows": result["selected_rows"].tolist(),
                      "unknown_probability": result["unknown_probability"].tolist()})
        if not include_pairs:
            continue
        for pair in ex.get("pairs", ()):
            b, a = pair["before"], pair["after"]
            bg, ag = ident.build_graph(b), ident.build_graph(a)
            v0 = score_fn(model, b, graph=bg)
            v1 = score_fn(model, a, graph=ag)
            region = int(pair["region"])
            left = int(v0["selected_rows"][region])
            right = _read_old_pool(b, a, v1, region, model, revised)
            old_label = int(b["label"][left]) if left >= 0 else -99
            final_label = int(a["label"][right]) if right >= 0 else -99
            pool_rows.append({"case": case, "region": region + 1, "program": pair["program"],
                              "before_label": old_label, "after_old_pool_label": final_label,
                              "before_address": [int(b["frame"][left]), int(b["slot"][left])] if left >= 0 else None,
                              "after_address": [int(a["frame"][right]), int(a["slot"][right])] if right >= 0 else None})
            matcher = _match_revised if revised else _match
            m = matcher(pair, _supervised(b, bg), _supervised(a, ag))
            if m is None:
                continue
            first, last = bg.rows[m.first], ag.rows[m.last]
            old_delta = a["prior"][last] - b["prior"][first]
            new_delta = v1["identity_score"][last] - v0["identity_score"][first]
            direction = np.where(m.before.label[m.first] == 0, 1., -1.)
            evidence.update(programs=1, matched=len(first), measured=int(m.evidence.sum()),
                            proposed=int(m.proposed.sum()), v15_direction=int((m.evidence & (direction*new_delta>0)).sum()),
                            v13_direction=int((m.evidence & (direction*old_delta>0)).sum()))
            for i in np.flatnonzero(m.proposed):
                paired_rows.append({"case": case, "region": int(pair["region"])+1, "key": m.keys[i].tolist(),
                                    "label": int(b["label"][first[i]]), "new_same_instance_view": bool(m.evidence[i]),
                                    "v13_delta": float(old_delta[i]), "v15_delta": float(new_delta[i])})
    pool = {"pairs": len(pool_rows),
            "gains": sum(r["before_label"] != 0 and r["after_old_pool_label"] == 0 for r in pool_rows),
            "losses": sum(r["before_label"] == 0 and r["after_old_pool_label"] != 0 for r in pool_rows),
            "before_correct": sum(r["before_label"] == 0 for r in pool_rows),
            "after_correct": sum(r["after_old_pool_label"] == 0 for r in pool_rows), "rows": pool_rows}
    return {"v13": _case_metrics(old_ids), "v15": _case_metrics(new_ids), "cases": cases,
            "paired": dict(evidence), "paired_focus": paired_rows, "old_pool_recheck": pool}


def evaluate_reader_revised(model, examples, *, include_pairs=True):
    """Explicit opt-in name used by the repair runner."""
    return evaluate_reader(model, examples, include_pairs=include_pairs, revised=True)


def _parity(torch, device, model, reader, examples):
    data, starts = _pack(examples, torch, device)
    with torch.no_grad():
        gpu_z, gpu_role, gpu_pool, gpu_unknown = [x.detach().cpu().numpy() for x in reader(data)]
    row, role, scores, unknown = [], [], [], []
    np_start = 0
    for offset, x in zip(starts, examples, strict=True):
        z, semantic, shared = ident.numpy_encode(model, x.graph)
        p, u = ident.numpy_pool(model, x.graph, z, shared)
        row.append(np.max(np.abs(z - gpu_z[offset:offset+len(z)])))
        role.append(np.max(np.abs(semantic - gpu_role[offset:offset+len(z)])))
        scores.append(np.max(np.abs(p - gpu_pool[np_start:np_start+len(p)])))
        np_start += len(p)
        unknown.append(u)
    errors = {"identity": float(max(row)), "semantic": float(max(role)),
              "object": float(max(scores)), "unknown": float(np.max(np.abs(np.concatenate(unknown)-gpu_unknown)))}
    if max(errors.values()) > 2.e-4:
        raise RuntimeError(f"Serialized NumPy inference disagrees with CUDA: {errors}")
    return errors


def _parity_revised(torch, device, model, reader, examples):
    """Check exact CUDA/NumPy parity for the opt-in pooling mode."""
    data, starts = _pack(examples, torch, device)
    reader.eval()
    with torch.no_grad():
        gpu_z, gpu_role, gpu_pool, gpu_unknown = [x.detach().cpu().numpy() for x in reader(data)]
    row, role, scores, unknown = [], [], [], []
    np_start = 0
    for offset, x in zip(starts, examples, strict=True):
        z, semantic, shared = ident.numpy_encode(model, x.graph)
        p, u = ident.numpy_pool_revised(model, x.graph, z, shared)
        row.append(np.max(np.abs(z - gpu_z[offset:offset+len(z)])))
        role.append(np.max(np.abs(semantic - gpu_role[offset:offset+len(z)])))
        scores.append(np.max(np.abs(p - gpu_pool[np_start:np_start+len(p)])))
        np_start += len(p)
        unknown.append(u)
    errors = {"identity": float(max(row)), "semantic": float(max(role)),
              "object": float(max(scores)), "unknown": float(np.max(np.abs(np.concatenate(unknown)-gpu_unknown)))}
    if max(errors.values()) > 2.e-4:
        raise RuntimeError(f"Serialized revised NumPy inference disagrees with CUDA: {errors}")
    return errors


def fit_reader(splits, out, seed, *, epochs=18, batch_size=12):
    """Train with terminal and paired histories and commit a verified reader."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the shared identity reader")
    if min(len(splits[k]) for k in ("fit", "cal", "dev")) == 0:
        raise ValueError("The three reader cohorts must all have observations")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Reader epochs and batch size must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    rng = np.random.default_rng(seed)
    started = monotonic()
    prepared = {k: _prepare(splits[k], include_pairs=k == "fit") for k in ("fit", "cal", "dev")}
    train, cal, dev = (prepared[k] for k in ("fit", "cal", "dev"))
    center, scale = _norm([term.graph.x[::11] for term, _ in train])
    context_center, context_scale = _norm([term.graph.context[::11] for term, _ in train])
    norm = {"center": center, "scale": scale, "context_center": context_center, "context_scale": context_scale}
    reader = _make_net(torch, norm, device)
    initial = {k: b.detach().clone() for k, b in reader.named_parameters()}
    opt = torch.optim.AdamW(reader.parameters(), lr=.0017, weight_decay=.006, fused=True)
    n_batches = (len(train) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs*n_batches, eta_min=.00033)
    masses = Counter()
    history, best = [], None
    checkpoints = {1, min(3, epochs), min(6, epochs), min(10, epochs), min(14, epochs), epochs}
    dev_base = _baselines(splits["dev"])
    print("v15 shared reader prepared", {k: len(v) for k, v in prepared.items()},
          "on", torch.cuda.get_device_name(device), flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs+1):
        reader.train()
        loss_sums = torch.zeros(2, device=device)
        for ix in np.array_split(rng.permutation(len(train)), n_batches):
            terms = [train[i][0] for i in ix]
            pairs = [train[i][1][(epoch-1) % len(train[i][1])] for i in ix if train[i][1]]
            data, _ = _pack(terms, torch, device)
            terminal_loss = _losses(data, reader(data), torch)
            paired_loss = _paired_loss(pairs, torch, device, reader) if pairs else terminal_loss.new_zeros(())
            loss = terminal_loss + .55 * paired_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 3.)
            opt.step()
            schedule.step()
            loss_sums += torch.stack((terminal_loss.detach(), paired_loss.detach()))
            masses.update(steps=1, terminal_histories=len(terms), paired_histories=len(pairs),
                          terminal_echoes=len(data["label"]), fixed_address_echoes=sum(len(p.first) for p in pairs))
        if epoch not in checkpoints:
            continue
        reader.eval()
        model = _bundle(reader, norm, epoch)
        calibration = _calibrate(model, cal, splits["cal"])
        distribution = _distribution(model, dev)
        measured = _case_metrics(_decisions(distribution, dev_base, model["temperature"], model["threshold"]))
        terminal_loss, paired_loss = (loss_sums / n_batches).tolist()
        record = {"epoch": epoch, "terminal_loss": terminal_loss, "paired_loss": paired_loss,
                  "dev": measured, "calibration": calibration, "elapsed_s": monotonic()-started}
        history.append(record)
        key = _criterion(measured)
        print("v15 reader", epoch, "strict", measured["strict"], "wrong", measured["wrong"],
              "R6", measured["r6_correct"], "temperature", round(model["temperature"], 3),
              "cut", model["threshold"], flush=True)
        if best is None or key > best[0]:
            errors = _parity(torch, device, model, reader, [d[0] for d in dev[:2]])
            best = key, model, record, errors
    _, model, selected, parity = best
    changes = {k: float((b - initial[k]).abs().max().item()) for k, b in reader.named_parameters()}
    if min(changes.values()) <= 0. or not masses["paired_histories"]:
        raise RuntimeError("The shared reader needs parameter updates and matched evidence histories")
    payload = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in model.items() if k != "weights"}
    payload["weights"] = {k: v.tolist() for k, v in model["weights"].items()}
    atomic_json(out/"reader.json", payload)
    disk = ident.load_reader(out/"reader.json")
    verified = evaluate_reader(disk, splits["dev"])
    if verified["v15"] != selected["dev"]:
        raise RuntimeError("Re-loaded JSON reader changed same-history checkpoint results")
    pair_availability = Counter(len(pair.first) for _, pairs in train for pair in pairs)
    report = {
        "device": torch.cuda.get_device_name(device), "cuda_version": torch.version.cuda,
        "seed": seed, "epochs": epochs, "selected_epoch": selected["epoch"],
        "elapsed_s": monotonic()-started, "reader_sha256": digest(out/"reader.json"),
        "max_cuda_bytes": torch.cuda.max_memory_allocated(device), "weights_max_change": changes,
        "cuda_numpy_max_abs": parity, "seen": dict(masses),
        "unique_fit": {"complete_histories": len(train), "paired_histories": sum(pair_availability.values()),
                       "matched_old_echoes": sum(k*v for k, v in pair_availability.items())},
        "feature_schema": {"v13_observation_width": ident.WIDTH, "public_graph_context": ident.CONTEXT_WIDTH,
                           "case_state_per_region": ident.CASE_WIDTH, "late_regions": [4, 5, 6]},
        "history": history, "same_snapshot_development": verified,
    }
    atomic_json(out/"reader_training.json", report)
    return report


def fit_reader_revised(splits, out, seed, *, epochs=12, batch_size=12, dropout=.10):
    """Fit the opt-in correlation-pooled reader in an isolated output root.

    The frozen ``fit_reader`` implementation above is intentionally left
    untouched.  This sibling entry point uses the same public graph/features,
    but revised matching, robust view pooling, dropout regularization and a
    target-grounded pair loss.  It never overwrites historical v15 exports.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the revised shared identity reader")
    if min(len(splits[k]) for k in ("fit", "cal", "dev")) == 0:
        raise ValueError("The three reader cohorts must all have observations")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Reader epochs and batch size must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    rng = np.random.default_rng(seed)
    started = monotonic()
    prepared = {k: _prepare(splits[k], include_pairs=k == "fit", revised=True)
                for k in ("fit", "cal", "dev")}
    train, cal, dev = (prepared[k] for k in ("fit", "cal", "dev"))
    center, scale = _norm([term.graph.x[::11] for term, _ in train])
    context_center, context_scale = _norm([term.graph.context[::11] for term, _ in train])
    norm = {"center": center, "scale": scale,
            "context_center": context_center, "context_scale": context_scale}
    reader = _make_net(torch, norm, device, revised=True, dropout=dropout)
    initial = {k: b.detach().clone() for k, b in reader.named_parameters()}
    try:
        opt = torch.optim.AdamW(reader.parameters(), lr=.0017, weight_decay=.006, fused=True)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(reader.parameters(), lr=.0017, weight_decay=.006)
    n_batches = (len(train) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs*n_batches, eta_min=.00033)
    masses, history, best = Counter(), [], None
    checkpoints = {1, min(3, epochs), min(6, epochs), min(10, epochs), epochs}
    print("v15 revised reader prepared", {k: len(v) for k, v in prepared.items()},
          "on", torch.cuda.get_device_name(device), flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        reader.train()
        loss_sums = torch.zeros(2, device=device)
        for ix in np.array_split(rng.permutation(len(train)), n_batches):
            terms = [train[i][0] for i in ix]
            pairs = [train[i][1][(epoch - 1) % len(train[i][1])] for i in ix if train[i][1]]
            data, _ = _pack(terms, torch, device)
            terminal_loss = _losses(data, reader(data), torch)
            paired_loss = (_paired_loss_revised(pairs, torch, device, reader)
                           if pairs else terminal_loss.new_zeros(()))
            loss = terminal_loss + .55 * paired_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 3.)
            opt.step()
            schedule.step()
            loss_sums += torch.stack((terminal_loss.detach(), paired_loss.detach()))
            masses.update(steps=1, terminal_histories=len(terms), paired_histories=len(pairs),
                          terminal_echoes=len(data["label"]),
                          fixed_address_echoes=sum(len(p.first) for p in pairs),
                          fresh_evidence=sum(int(p.evidence.sum()) for p in pairs),
                          split_evidence=sum(int((p.evidence_kind == 2).sum())
                                             for p in pairs if p.evidence_kind is not None))
        if epoch not in checkpoints:
            continue
        reader.eval()
        model = _bundle(reader, norm, epoch, revised=True)
        calibration = _calibrate_revised(model, cal, splits["cal"])
        terminal_loss, paired_loss = (loss_sums / n_batches).tolist()
        record = {"epoch": epoch, "terminal_loss": terminal_loss, "paired_loss": paired_loss,
                  "calibration": calibration, "cal": calibration["outcome"],
                  "elapsed_s": monotonic() - started}
        history.append(record)
        # Development is never used to choose a checkpoint.  Cal is the
        # independent selection split; dev is read exactly once after the
        # selected JSON has been written and reloaded below.
        key = _criterion(calibration["outcome"])
        print("v15 revised reader", epoch, "cal strict", calibration["outcome"]["strict"],
              "wrong", calibration["outcome"]["wrong"], "R6", calibration["outcome"]["r6_correct"],
              "NLL", round(calibration["calibration_nll"], 4),
              "Brier", round(calibration["calibration_brier"], 4), flush=True)
        if best is None or key > best[0]:
            errors = _parity_revised(torch, device, model, reader, [d[0] for d in cal[:2]])
            best = key, model, record, errors
    if best is None:
        raise RuntimeError("No revised reader checkpoint was evaluated")
    _, model, selected, parity = best
    changes = {k: float((b - initial[k]).abs().max().item()) for k, b in reader.named_parameters()}
    if min(changes.values()) <= 0. or not masses["paired_histories"]:
        raise RuntimeError("The revised reader needs parameter updates and matched evidence histories")
    payload = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
               for k, v in model.items() if k != "weights"}
    payload["weights"] = {k: v.tolist() for k, v in model["weights"].items()}
    atomic_json(out / "reader.json", payload)
    disk = ident.load_revised_reader(out / "reader.json")
    verified = evaluate_reader_revised(disk, splits["dev"])
    fixed_pool = _fixed_pool_comparison(disk, splits["dev"],
                                        temperature=disk["temperature"],
                                        threshold=disk["threshold"])
    pair_availability = Counter(len(pair.first) for _, pairs in train for pair in pairs)
    report = {
        "reader_mode": "revised", "pool_mode": "view_dedup_correlated_bounded_v1",
        "dropout": float(dropout), "device": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda, "seed": seed, "epochs": epochs,
        "selected_epoch": selected["epoch"], "elapsed_s": monotonic() - started,
        "reader_sha256": digest(out / "reader.json"),
        "max_cuda_bytes": torch.cuda.max_memory_allocated(device), "weights_max_change": changes,
        "cuda_numpy_max_abs": parity, "seen": dict(masses),
        "unique_fit": {"complete_histories": len(train),
                       "paired_histories": sum(pair_availability.values()),
                       "matched_old_echoes": sum(k * v for k, v in pair_availability.items())},
        "feature_schema": {"v13_observation_width": ident.WIDTH,
                           "public_graph_context": ident.CONTEXT_WIDTH,
                           "case_state_per_region": ident.CASE_WIDTH, "late_regions": [4, 5, 6]},
        "history": history, "selected_calibration": selected["cal"],
        "same_snapshot_development": verified,
        "fixed_old_pool_comparison": fixed_pool,
        "selection": {"criterion": "strict,-wrong,r6_correct,correct_regions,-r6_artery",
                       "calibration": "independent Brier/NLL"},
    }
    atomic_json(out / "reader_training.json", report)
    return report

"""Calibration and parent-cluster reader assessment on ordered public evidence."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta, rankdata
import torch

from .reader import FRAMES, ROLES, SITES, candidate_evidence
from .reader_objective import nll

COVERAGE_FLOOR = .25
RISK_CEILING = .20
BOOTSTRAPS = 3000
SEED = 961753
PAIR_ERROR_MM = 6.
THRESHOLDS = np.r_[np.arange(.15, .81, .05), [.85, .9, .92, .94, .96, .97, .98, .99, 1.01]]


def cue_assignment(data):
    """Return randomized cue assignment, conservatively for old archives."""
    count = len(data.episode_ids)
    offered = data.public.get('cue_offered')
    if offered is None:
        address = data.public.get('cue_address')
        if address is not None:
            address = np.asarray(address)
            if address.shape == (count, 4):
                offered = (address >= 0).all(-1)
        if offered is None:
            offered = np.full(count, data.task == 'cued', dtype=bool)
    offered = np.asarray(offered, bool)
    if offered.shape != (count,):
        raise ValueError('cue_offered must be one assignment bit per episode')
    return offered


def batches(selected, size):
    return (selected[k:k + size] for k in range(0, len(selected), size))


def pair_truth(data, ids, address, visible):
    if address.shape != (len(ids), SITES, 2, 2):
        raise ValueError('Expected paired addresses per requested site and role')
    e, s, role = np.indices(address.shape[:-1])
    a = address.clip(0)
    labels = data.label[ids][e[..., None], s[..., None], a]
    error = data.errors[ids][e[..., None], s[..., None], a]
    acquired = visible[e[..., None], s[..., None], a]
    slots = data.public['valid'].shape[-1]
    program = a // (FRAMES * slots)
    frame = a // slots % FRAMES
    # A candidate is a *same-packet* (same program) pair of *different
    # frames*.  Both rows must be acquired and clean; a one-frame or
    # cross-packet witness is never a pair, even if its role score is high.
    same_packet = program[..., 0] == program[..., 1]
    different_frame = frame[..., 0] != frame[..., 1]
    eligible = (address >= 0).all(-1) & acquired.all(-1) & same_packet & different_frame
    clean = ((labels == role[..., None]) & (error < PAIR_ERROR_MM)).all(-1)
    correct = eligible & clean
    if data.task == 'full':
        near = data.private['near_query_junction'][ids].reshape(len(ids), SITES, -1)
        support = near[e[..., None], s[..., None], a]
        # The side endpoint is a junction claim: retain it only when BOTH
        # same-packet/different-frame side witnesses satisfy the junction
        # support rule.  The policy consumes this exact ``all`` convention.
        both_side_witnesses_supported = support[..., 1, :].all(-1)
        correct[..., 1] &= both_side_witnesses_supported
    return eligible, correct


@torch.inference_mode()
def collect(model, data, correlation, cues, batch, device, histories=None, *, embeddings=False, selected=None):
    model.eval()
    archive = {}
    selected = np.arange(len(data.episode_ids)) if selected is None else np.asarray(selected)
    offered = cue_assignment(data)
    prepared = data.prepare(model.config['materials'], geometry_version=model.config['geometry_version'])
    keys = ('before_order', 'review_order_repeat', 'review_order_active',
            'repeat_order', 'active_order') if histories is None else histories
    for history in keys:
        pieces = []
        for ids in batches(selected, batch):
            subset = prepared.subset(ids).to(device)
            output = model(subset, data.order[history][ids], correlation=correlation, cue_mask=cues)
            selected_score, address = candidate_evidence(output)
            cpu = lambda x: x.detach().cpu().numpy()
            visible = cpu(output.visible)
            address = cpu(address)
            pair_exists, correct = pair_truth(data, ids, address, visible)
            expected = torch.as_tensor(data.label[ids], device=device, dtype=torch.long)
            row_choice = cpu(output.role_logits.argmax(-1))
            row_nll = cpu(nll(output, expected))
            request = cpu(output.request)
            absence = output.presence_alpha[..., 1] / output.presence_alpha.sum(-1)
            cue_used = cpu(output.cue_used)
            cue_offered = offered[ids]
            values = dict(
                row_choice=row_choice, row_correct=(row_choice == data.label[ids]) & visible,
                row_nll=row_nll, visible=visible, score=cpu(selected_score), address=address,
                pair_exists=pair_exists, correct=correct, request=request, cue_used=cue_used,
                cue_offered=cue_offered, cue_eligible=(~cue_offered | cue_used),
                vacancy=cpu(output.vacancy), absence=cpu(absence),
            )
            if embeddings:
                values['embedding'] = cpu(output.embedding)
                values['chart_supported'] = cpu(subset.support.flatten(2)) & visible
            pieces.append(values)
        archive[history] = {key: np.concatenate([p[key] for p in pieces], axis=0) for key in pieces[0]}
    return archive


def reduce_parent(values, parents):
    return np.stack([values[parents == parent].sum() for parent in np.unique(parents)])


def interval(numer, denominator, parents, *, alpha=.05, upper_only=False):
    if not len(parents):
        return None
    n = reduce_parent(numer.reshape(len(parents), -1).sum(-1), parents)
    d = reduce_parent(denominator.reshape(len(parents), -1).sum(-1), parents)
    if len(n) < 2 or not d.sum():
        return None
    random = np.random.default_rng(SEED)
    sample = random.integers(len(n), size=(BOOTSTRAPS, len(n)))
    a, b = n[sample].sum(-1), d[sample].sum(-1)
    ratios = a[b > 0] / b[b > 0]
    if len(ratios) < BOOTSTRAPS * .9:
        return None
    if upper_only:
        return float(np.quantile(ratios, 1. - alpha))
    return np.quantile(ratios, [alpha / 2., 1. - alpha / 2.]).tolist()


def paired(before, after, included, parents):
    win = included & ~before & after
    loss = included & before & ~after
    count = int(included.sum())
    net = int(win.sum() - loss.sum())
    return {
        'rows': count, 'before_correct': int((before & included).sum()),
        'after_correct': int((after & included).sum()), 'wrong_to_right': int(win.sum()),
        'right_to_wrong': int(loss.sum()), 'net': net, 'delta': net / count if count else None,
        'paired_parent_ci95': interval(win.astype(int) - loss.astype(int), included, parents),
    }


def fit_probability(raw, correct):
    if not len(raw) or not correct.any() or correct.all():
        population = (correct.sum() + 1.) / (len(correct) + 2.)
        return 1., float(logit(population) - (np.mean(logit(np.clip(raw, .00001, .99999))) if len(raw) else 0.))
    score = logit(np.clip(raw, .00001, .99999))

    def objective(theta):
        x = score * np.exp(-theta[0]) + theta[1]
        return np.mean(np.logaddexp(0., x) - correct * x) + .004 * np.dot(theta, theta)

    result = minimize(objective, np.zeros(2), method='L-BFGS-B', bounds=[(-2.3, 2.3), (-6., 6.)])
    return float(np.exp(result.x[0])), float(result.x[1])


def transformed(raw, temp, bias):
    return expit(logit(np.clip(raw, .00001, .99999)) / temp + bias)


def risk_summary(accepted, correct, request, parents):
    accepted &= request
    errors = accepted & ~correct
    for_parent = reduce_parent(accepted.sum(-1), parents) if len(parents) else np.zeros(0)
    minimum_parents = max(2, int(np.ceil(.25 * len(for_parent))))
    sampled_accept, sampled_error = 0, 0
    for parent in np.unique(parents):
        choices = np.argwhere(request & (parents == parent)[:, None])
        if len(choices):
            random = np.random.default_rng([SEED, int(parent)])
            i, j = choices[random.integers(len(choices))]
            sampled_accept += int(accepted[i, j])
            sampled_error += int(errors[i, j])
    exact = None
    if sampled_accept:
        exact = 1. if sampled_error == sampled_accept else float(
            beta.ppf(.95, sampled_error + 1, sampled_accept - sampled_error)
        )
    return {
        'requested': int(request.sum()), 'accepted': int(accepted.sum()),
        'errors': int(errors.sum()), 'coverage': float(accepted.sum() / request.sum()) if request.any() else None,
        'risk': float(errors.sum() / accepted.sum()) if accepted.any() else None,
        'parent_cluster_upper95': (
            interval(errors, accepted, parents, upper_only=True)
            if (for_parent > 0).sum() >= minimum_parents else None
        ),
        'parent_count': int(len(for_parent)), 'accepted_parents': int((for_parent > 0).sum()),
        'one_per_parent_accepted': sampled_accept, 'one_per_parent_errors': sampled_error,
        'one_per_parent_exact_upper95': exact,
    }


MIN_DELIVERY_THRESHOLD = .60
CALIBRATION_MARGIN_FACTOR = .65
CALIBRATION_MARGIN_COVERAGE = .35
WARMSTART_SIDE_DIAGNOSTIC_MIN_ACCEPTED = 3
WARMSTART_SIDE_DIAGNOSTIC_RISK = .35


def fit_stratum(output, data, selected, *, risk_ceiling=RISK_CEILING,
                coverage_floors=(COVERAGE_FLOOR, COVERAGE_FLOOR),
                side_warmstart_fallback=False):
    selected = np.asarray(selected, bool) & output['cue_eligible']
    result = dict(temperature=[], bias=[], threshold=[], absent_threshold=[], risk_coverage=[], absence_risk=[])
    for role in range(2):
        role_floor = float(coverage_floors[role])
        exists = output['pair_exists'][selected, :, role]
        requested = output['request'][selected, :, role].copy()
        if data.task == 'cued':
            requested[:, 0] &= ~output['cue_used'][selected]
        actual = output['correct'][selected, :, role]
        raw = output['score'][selected, :, role]
        parents = data.parents[selected]
        fit = exists & requested
        temperature, bias = fit_probability(raw[fit], actual[fit])
        p = transformed(raw, temperature, bias)
        table = []
        conservative_threshold = 1.01
        threshold = 1.01
        fallback_cuts = []
        fallback_key = None
        margin_ceiling = CALIBRATION_MARGIN_FACTOR * risk_ceiling
        margin_floor = max(role_floor, CALIBRATION_MARGIN_COVERAGE)
        for cut in THRESHOLDS:
            risk = risk_summary(exists & (p >= cut), actual, requested, parents)
            table.append(dict(threshold=float(cut), **risk))
            if (conservative_threshold > 1. and cut >= MIN_DELIVERY_THRESHOLD - 1.e-9
                    and risk['parent_cluster_upper95'] is not None
                    and risk['parent_cluster_upper95'] <= margin_ceiling
                    and risk['coverage'] is not None and risk['coverage'] >= margin_floor):
                conservative_threshold = float(cut)
            if (threshold > 1. and cut >= MIN_DELIVERY_THRESHOLD - 1.e-9
                    and risk['parent_cluster_upper95'] is not None
                    and risk['parent_cluster_upper95'] <= risk_ceiling
                    and risk['coverage'] is not None and risk['coverage'] >= role_floor):
                threshold = float(cut)
            if (side_warmstart_fallback and role == 1
                    and cut >= .50 - 1.e-9
                    and risk['accepted'] >= WARMSTART_SIDE_DIAGNOSTIC_MIN_ACCEPTED
                    and risk['risk'] is not None and risk['risk'] <= WARMSTART_SIDE_DIAGNOSTIC_RISK):
                # Prefer lowest calibration risk, then highest coverage; among
                # tied cuts on a flat plateau, select the max-margin midpoint.
                candidate_key = (-float(risk['risk']), int(risk['accepted']))
                if fallback_key is None or candidate_key > fallback_key:
                    fallback_key = candidate_key
                    fallback_cuts = [float(cut)]
                elif candidate_key == fallback_key:
                    fallback_cuts.append(float(cut))
        if conservative_threshold <= 1.:
            threshold = conservative_threshold
        elif threshold > 1. and side_warmstart_fallback and role == 1 and fallback_cuts:
            threshold = .5 * (fallback_cuts[0] + fallback_cuts[-1])
        result['temperature'].append(temperature)
        result['bias'].append(bias)
        result['threshold'].append(threshold)
        vacancy = output['vacancy'][selected, :, role]
        absence = output['absence'][selected, :, role]
        truly_absent = ~data.present[selected, :, role]
        absence_cut = 1.01
        absence_table = []
        for cut in np.r_[np.arange(.55, .97, .05), 1.01]:
            accepted = (absence >= cut) & (vacancy <= .6) & ~(exists & (p >= threshold))
            risk = risk_summary(accepted, truly_absent, requested, parents)
            absence_table.append(dict(threshold=float(cut), **risk))
            if (absence_cut > 1. and risk['parent_cluster_upper95'] is not None
                    and risk['parent_cluster_upper95'] <= risk_ceiling):
                absence_cut = float(cut)
        result['absent_threshold'].append(absence_cut)
        result['risk_coverage'].append(table)
        result['absence_risk'].append(absence_table)
    return result


def calibration_temperature(model, data, correlation_grid, batch, device):
    scores = []
    for coefficients in correlation_grid:
        error, count = 0., 0
        for source in data:
            outputs = collect(model, source, coefficients, True, batch, device,
                              histories=('review_order_repeat', 'review_order_active'))
            for arm in outputs.values():
                # Do not let an assigned cue that failed to arrive tune the
                # genuine-blind/cued calibration stratum.  It remains in the
                # later gate denominator, but contributes no calibration fit.
                valid = arm['visible'] & arm['cue_eligible'][:, None, None]
                error += float(arm['row_nll'][valid].sum())
                count += int(valid.sum())
        scores.append({'correlation': list(coefficients), 'role_nll': error / max(count, 1)})
    best = min(scores, key=lambda result: result['role_nll'])
    return best['correlation'], scores


def old_audit(data, output, selected):
    before = output['before_order']
    repeat = output['review_order_repeat']
    active = output['review_order_active']
    mask = before['visible'] & repeat['visible'] & active['visible']
    mask &= (data.matched_pair & selected)[:, None, None]
    # Keep assigned offered-but-missing-cue episodes in the paired-address
    # denominator, but make their three endpoint decisions neutral.  This
    # prevents a legacy/bad cue from earning a correction while preserving
    # the prospective arm denominator.
    eligible_cases = (before['cue_eligible'] & repeat['cue_eligible'] & active['cue_eligible'])
    before_correct = before['row_correct'] & eligible_cases[:, None, None]
    repeat_correct = repeat['row_correct'] & eligible_cases[:, None, None]
    active_correct = active['row_correct'] & eligible_cases[:, None, None]
    return {
        'active_vs_repeat': paired(repeat_correct[selected], active_correct[selected],
                                   mask[selected], data.parents[selected]),
        'active_vs_before': paired(before_correct[selected], active_correct[selected],
                                   mask[selected], data.parents[selected]),
        'repeat_vs_before': paired(before_correct[selected], repeat_correct[selected],
                                   mask[selected], data.parents[selected]),
        'matched_episodes': int((data.matched_pair & selected).sum()),
        'eligible_episodes': int(selected.sum()),
        'cue_ineligible_episodes': int((selected & ~eligible_cases).sum()),
    }


def applied(output, rule):
    p = transformed(output['score'], np.asarray(rule['temperature']), np.asarray(rule['bias']))
    accepted = output['pair_exists'] & output['request'] & (p >= np.asarray(rule['threshold']))
    absent_accepted = ((output['absence'] >= np.asarray(rule['absent_threshold']))
                       & (output['vacancy'] <= .6) & ~accepted & output['request'])
    # An offered cue that was not actually acquired is neither a cued nor a
    # genuine-blind decision.  Leave the assigned case in denominators, but
    # make both delivery and absence outputs unavailable for it.
    unavailable = ~output.get('cue_eligible', np.ones(len(p), bool))
    accepted &= ~unavailable[:, None, None]
    absent_accepted &= ~unavailable[:, None, None]
    return accepted, absent_accepted, p


def dispatched(output, with_cue, without_cue):
    known = output['cue_used'][:, None, None]
    return tuple(np.where(known, on, off) for on, off in zip(
        applied(output, with_cue), applied(output, without_cue), strict=True,
    ))


def route_stat(data, output, accepted, selected, cue):
    """Count strict full routes or the local physically supported prefix."""
    delivered = output['correct'][..., 0] & accepted[..., 0]
    delivered &= output.get('cue_eligible', np.ones(len(delivered), bool))[:, None]
    if data.task == 'full':
        side = output['correct'][..., 1] & accepted[..., 1]
        side_at_query = (side & output['request'][..., 1]).any(-1)
        strict = delivered.all(-1)
        return dict(strict_main=int((strict & selected).sum()),
                    strict_main_and_side=int((strict & side_at_query & selected).sum())), strict.astype(float)
    n = len(data.episode_ids)
    slots = data.public['valid'].shape[-1]
    address = output['address'][..., 0, 0].clip(0)
    neutral = data.public['neutral_xyz'].reshape(n, SITES, -1, 3)
    y = np.take_along_axis(neutral[..., 1], address[..., None], axis=2).squeeze(-1)
    if cue:
        clicked = data.public['cue_address'].clip(0)
        _, prog, frame, slot = clicked.T
        y[:, 0] = neutral[np.arange(n), 0, (prog * FRAMES + frame) * slots + slot, 1]
        delivered[:, 0] = output['cue_used']
    else:
        # The blind start has to resolve the target with an acquired pair before
        # it can earn contiguous length. Site zero is not counted as a follow-up.
        delivered[:, 0] &= output['pair_exists'][:, 0, 0]
    direction = np.sign(np.diff(data.public['site_center_neutral'][..., 1], axis=1))
    gap = np.diff(y, axis=1) * direction
    good = (gap > 0.) & (gap <= 12.) & delivered[:, :-1] & delivered[:, 1:]
    prefix = np.logical_and.accumulate(good, axis=1)
    motion = np.minimum(gap, np.abs(np.diff(data.public['site_center_neutral'][..., 1], axis=1)))
    length = np.where(prefix, motion, 0.).sum(-1)
    return {
        'prefix_intervals_mean': float(prefix[selected].sum() / selected.sum()) if selected.any() else None,
        'prefix_mm_mean': float(length[selected].mean()) if selected.any() else None,
        'prefix_mm_parent_ci95': interval(length[selected], np.ones(selected.sum(), bool), data.parents[selected]),
    }, length


def _mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def tune_endpoint_metrics(data, outputs):
    """Raw, pre-threshold endpoint metrics for tune-only checkpoint choice.

    Each assigned task/cue cell contributes once to the later macro.  Offered
    but unusable cues remain in the cell denominator and have no pair, route,
    correction, delivery, or absence credit.  No held gate data or calibrated
    thresholds enter this diagnostic.
    """
    active = outputs['active_order']
    repeat = outputs['repeat_order']
    offered = active['cue_offered']
    cells = {}
    for cue in (0, 1):
        selected = offered == bool(cue)
        if not selected.any():
            continue
        key = f'{data.task}:{cue}'
        active_eligible = active['cue_eligible']
        pair_exists = active['pair_exists'] & active_eligible[:, None, None]
        pair_correct = active['correct'] & active_eligible[:, None, None]
        requested = active['request'] & selected[:, None, None]
        pair_requested = requested.sum()
        pair_accuracy = (pair_correct & requested).sum() / pair_requested if pair_requested else None
        pair_coverage = (pair_exists & requested).sum() / pair_requested if pair_requested else None
        side_requested = requested[..., 1].sum() if data.task == 'full' else 0
        side_pair_accuracy = ((pair_correct[..., 1] & requested[..., 1]).sum() / side_requested
                              if side_requested else None)
        accepted = pair_exists & requested
        route, active_values = route_stat(data, active, accepted, selected, cue)
        repeat_exists = repeat['pair_exists'] & repeat['cue_eligible'][:, None, None]
        repeat_requested = repeat['request'] & selected[:, None, None]
        repeat_route, repeat_values = route_stat(
            data, repeat, repeat_exists & repeat_requested, selected, cue,
        )
        matched = selected & data.matched_pair
        change = (active_values - repeat_values)[matched]
        old = old_audit(data, outputs, selected)
        visible = active['visible'] & active_eligible[:, None, None]
        nll = active['row_nll'][visible & selected[:, None, None]]
        if data.task == 'full':
            route_support = (route['strict_main'] / selected.sum()) if selected.any() else None
            repeat_support = (repeat_route['strict_main'] / selected.sum()) if selected.any() else None
            route_raw = dict(
                active_strict_main=int(route['strict_main']),
                active_strict_main_and_side=int(route['strict_main_and_side']),
                repeat_strict_main=int(repeat_route['strict_main']),
                repeat_strict_main_and_side=int(repeat_route['strict_main_and_side']),
                active_strict_main_fraction=float(route_support),
                repeat_strict_main_fraction=float(repeat_support),
                strict_full_main_prethreshold=int(route['strict_main']),
                strict_full_main_prethreshold_fraction=float(route_support),
                local_supported_mm=None,
                local_supported_mm_fraction=None,
            )
        else:
            expected = np.abs(np.diff(data.public['site_center_neutral'][..., 1], axis=1)).sum(-1)
            expected_mean = expected[selected].mean() if selected.any() else 0.
            route_support = route['prefix_mm_mean'] / expected_mean if expected_mean else None
            repeat_support = repeat_route['prefix_mm_mean'] / expected_mean if expected_mean else None
            route_raw = dict(
                active_strict_main=None,
                active_strict_main_and_side=None,
                repeat_strict_main=None,
                repeat_strict_main_and_side=None,
                active_strict_main_fraction=None,
                repeat_strict_main_fraction=None,
                local_supported_mm=route['prefix_mm_mean'],
                local_supported_mm_fraction=route_support,
                local_supported_mm_prethreshold=route['prefix_mm_mean'],
                local_supported_mm_prethreshold_fraction=route_support,
                repeat_local_supported_mm=repeat_route['prefix_mm_mean'],
                repeat_local_supported_mm_fraction=repeat_support,
            )
        cells[key] = dict(
            assigned_cases=int(selected.sum()),
            cue_ineligible_cases=int((selected & ~active_eligible).sum()),
            nll=_mean_or_none(nll),
            review_endpoint=dict(
                active_vs_repeat=old['active_vs_repeat'],
                active_vs_before=old['active_vs_before'],
                repeat_vs_before=old['repeat_vs_before'],
                paired_route_delta=dict(
                    net=float(change.sum()),
                    mean=float(change.mean()) if len(change) else None,
                    episodes=int(len(change)),
                ),
            ),
            review_gain_active_vs_repeat=old['active_vs_repeat']['delta'],
            review_gain_active_vs_before=old['active_vs_before']['delta'],
            review_gain_repeat_vs_before=old['repeat_vs_before']['delta'],
            pair_accuracy=float(pair_accuracy) if pair_accuracy is not None else None,
            side_pair_accuracy=float(side_pair_accuracy) if side_pair_accuracy is not None else None,
            pair_coverage=float(pair_coverage) if pair_coverage is not None else None,
            route_support=float(route_support) if route_support is not None else None,
            route=route_raw,
            active_route=route,
            repeat_route=repeat_route,
        )
    return cells


TUNE_SELECTION_METRICS = (
    ('review_active_vs_repeat', True),
    ('review_active_vs_before', True),
    ('pair_accuracy', True),
    ('side_pair_accuracy', True),
    ('route_support', True),
    ('pair_coverage', True),
    ('nll', False),
)


def _cell_metric(cell, name):
    if name == 'review_active_vs_repeat':
        return cell['review_endpoint']['active_vs_repeat']['delta']
    if name == 'review_active_vs_before':
        return cell['review_endpoint']['active_vs_before']['delta']
    return cell.get(name)


def select_tune_checkpoint(histories):
    """Select one tune checkpoint by deterministic macro rank aggregation.

    The macro gives every task-by-assigned-cue cell equal weight, then ranks
    candidate epochs separately on verified review correction in both endpoint
    comparisons, pair accuracy, raw route support, pair coverage, then NLL
    (lower is better).  The joint score is the mean normalized rank.  Exact
    component ranks in that order and earliest epoch are deterministic
    tie-breakers.  This is selection-only:
    no held calibration, stress, or reader-gate data are read here.
    """
    if not histories:
        raise ValueError('Tune checkpoint selection needs at least one history')
    candidate_rows = []
    for index, history in enumerate(histories):
        cells = {
            key: value for report in history['tune'].values()
            if isinstance(report, dict)
            for key, value in report.get('endpoint_metrics', {}).items()
        }
        macro = {}
        missing = {}
        for name, _ in TUNE_SELECTION_METRICS:
            values = [_cell_metric(cell, name) for cell in cells.values()]
            finite = [float(x) for x in values if x is not None and np.isfinite(x)]
            macro[name] = float(np.mean(finite)) if finite else (10. if name == 'nll' else 0.)
            missing[name] = len(values) - len(finite)
        candidate_rows.append(dict(epoch=int(history['epoch']), index=index, macro=macro, missing=missing,
                                   cells=sorted(cells)))
    ranks = {name: np.zeros(len(candidate_rows), dtype=float) for name, _ in TUNE_SELECTION_METRICS}
    for name, higher in TUNE_SELECTION_METRICS:
        values = np.asarray([row['macro'][name] for row in candidate_rows], float)
        # Average ranks keep tied checkpoints tied (notably when a raw route
        # endpoint is zero for every tune epoch).  The final exact-component
        # and earliest-epoch keys only resolve a genuinely tied joint score.
        ranks[name] = (rankdata(-values if higher else values, method='average') - 1.) / max(1, len(values) - 1)
    for index, row in enumerate(candidate_rows):
        components = {name: float(ranks[name][index]) for name, _ in TUNE_SELECTION_METRICS}
        row['selection_components'] = components
        row['joint_score'] = float(np.mean(list(components.values())))
        row['selection_key'] = [row['joint_score'], *[components[name] for name, _ in TUNE_SELECTION_METRICS],
                                row['epoch']]
    winner = min(candidate_rows, key=lambda row: row['selection_key'])
    return dict(
        rule='macro_task_assigned_cue_rank_mean',
        metrics=[name for name, _ in TUNE_SELECTION_METRICS],
        winner_epoch=winner['epoch'], winner_score=winner['joint_score'],
        winner_components=winner['selection_components'], candidates=candidate_rows,
    )


def reliability(probability, actual, request):
    p, y = probability[request], actual[request]
    if not len(p):
        return dict(brier=None, ece=None, bins=[])
    bins = []
    for i in range(10):
        used = np.minimum((p * 10).astype(int), 9) == i
        if used.any():
            bins.append(dict(n=int(used.sum()), confidence=float(p[used].mean()), rate=float(y[used].mean())))
    return dict(brier=float(np.mean((p - y) ** 2)),
                ece=float(sum(x['n'] * abs(x['confidence'] - x['rate']) for x in bins) / len(p)), bins=bins)


def assess_stratum(data, outputs, with_cue, without_cue, selected, cue):
    old = old_audit(data, outputs, selected)
    active, repeat = outputs['active_order'], outputs['repeat_order']
    accept, absent, confidence = dispatched(active, with_cue, without_cue)
    repeat_accept, _, _ = dispatched(repeat, with_cue, without_cue)
    risks = {}
    risk_curves = {}
    calibration = {}
    for role, name in enumerate(ROLES[:1] if data.task == 'cued' else ROLES[:2]):
        requested = active['request'][selected, :, role].copy()
        if data.task == 'cued':
            requested[:, 0] &= ~active['cue_used'][selected]
        correct = active['correct'][selected, :, role]
        p = confidence[selected, :, role]
        exists = active['pair_exists'][selected, :, role]
        group = data.parents[selected]
        calibration_request = requested & active['cue_eligible'][selected, None]
        curve_exists = exists & active['cue_eligible'][selected, None]
        risks[name] = {
            'delivery': risk_summary(accept[selected, :, role].copy(), correct, requested, group),
            'absence': risk_summary(absent[selected, :, role].copy(), ~data.present[selected, :, role],
                                    requested, group),
        }
        calibration[name] = reliability(p, correct, calibration_request & exists)
        risk_curves[name] = [
            dict(threshold=float(cut), **risk_summary(curve_exists & (p >= cut), correct, requested, group))
            for cut in THRESHOLDS
        ]
    route, active_values = route_stat(data, active, accept, selected, cue)
    repeat_route, repeat_values = route_stat(data, repeat, repeat_accept, selected, cue)
    matched = selected & data.matched_pair
    change = (active_values - repeat_values)[matched]
    delta = dict(net=float(change.sum()), mean=float(change.mean()) if len(change) else None,
                 paired_parent_ci95=interval(change, np.ones(len(change), bool), data.parents[matched]),
                 episodes=len(change))
    return dict(old_address=old, risk=risks, risk_coverage=risk_curves, calibration=calibration,
                active_routes=route, repeat_routes=repeat_route, paired_route_delta=delta,
                episodes=int(selected.sum()))


def passes_stratum(result, task):
    old = result['old_address']['active_vs_repeat']
    interval95 = old['paired_parent_ci95']
    old_pass = interval95 is not None and old['net'] > 0 and interval95[0] > 0.
    risk_pass = all(
        x['delivery']['parent_cluster_upper95'] is not None
        and x['delivery']['parent_cluster_upper95'] <= RISK_CEILING
        and x['delivery']['coverage'] is not None and x['delivery']['coverage'] >= COVERAGE_FLOOR
        for x in result['risk'].values()
    )
    route = result['paired_route_delta']
    if task == 'full':
        completion = route['net'] >= 1.
    else:
        interval95 = route['paired_parent_ci95']
        completion = interval95 is not None and interval95[0] > 0.
    return dict(old_address=old_pass, bounded_risk=risk_pass, usable_route=completion)

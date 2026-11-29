"""Fit and freeze the leg delivery readout, then audit paired pulse replays."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
import torch
from torch.nn import functional as F

import collect_delivery as collector
from fresh_delivery import CLASSES, DESIGN_WIDTH, DeliveryHead, HarmonicTetraField, classify_label, features


BASE = collector.base
V16 = collector.V16
SEED = 6112708
ARMS = ('masked_full', 'read_full')
REPAIRED = ('repair_masked', 'repair_read')
GATES = tuple((p, g) for p in (.65, .80, .90, .95) for g in (.65, .90))


@dataclass
class Segment:
    arm: str
    layout: str
    echoes: object
    labels: np.ndarray
    result: dict
    geometry_score: float
    geometry_would_certify: bool


def _public(row, arm, chart):
    chosen = row['arms'][arm]
    packet = chosen['result']['public_echo_packet']
    if arm in REPAIRED:
        repaired = row['repaired_beliefs'][arm]
        known_objects = {number for group in repaired['evidence_objects'] for number in group}
        belief = dict(repaired['base'], center_covariance=repaired['center_covariance'],
                      tangent_covariance=repaired['tangent_covariance'],
                      merged_anchors=repaired['anchor_audit']['merged_anchors'],
                      rivals=[r for r in repaired['rivals'] if r['object_id'] not in known_objects])
    else:
        belief = row['read' if arm.startswith('read') else 'masked']
    return features(packet, belief, row['anchor_geometry'], V16.segment.base_frame(packet['sector']), chart)


def _segments(rows, arms, chart):
    for row in rows:
        layout = row['case']['identifier']
        for arm in arms:
            if 'skip' in row:
                yield Segment(arm, layout, None, np.empty(0, dtype=np.int64), {}, -1., False)
                continue
            echoes = _public(row, arm, chart)
            decision = row['arms'][arm]
            result = decision['result']
            labels = np.array([result['echo_labels'][i][j] for i, j in echoes.addresses], dtype=np.int64)
            score = decision['scores'][decision['index']]
            yield Segment(arm, layout, echoes, labels, result, float(score.get('joint_lower', score['lower'])),
                          bool(score['certified']))


def _corpus(segments, device):
    nonempty = [s for s in segments if len(s.labels)]
    if not nonempty:
        raise ValueError('training corpus contains no eligible candidates')
    x = torch.as_tensor(np.concatenate([s.echoes.features for s in nonempty]), device=device)
    prior = torch.as_tensor(np.concatenate([s.echoes.prior for s in nonempty]), device=device)
    y = torch.tensor([classify_label(label) for s in nonempty for label in s.labels], device=device)
    return nonempty, x, prior, y


def _fit(segments, device, epochs):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    nonempty, x, prior, y = _corpus(segments, device)
    offsets = np.r_[0, np.cumsum([len(s.labels) for s in nonempty])]
    network = DeliveryHead(DESIGN_WIDTH).to(device)
    weights = torch.bincount(y, minlength=len(CLASSES)).clamp(min=1).float().rsqrt()
    weights /= weights.mean()
    opt = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.015)
    losses = []
    for _ in range(epochs):
        batches = np.array_split(rng.permutation(len(nonempty)), max(1, len(nonempty) // 24))
        for batch in batches:
            slots, positives, negatives = [], [], []
            for i in batch:
                segment = nonempty[i]
                index = np.arange(len(segment.labels)) + len(slots)
                slots.extend(range(offsets[i], offsets[i + 1]))
                target = index[segment.labels == 0]
                mixed = index[segment.labels == -2]
                if len(target) and len(mixed):
                    positives.extend(np.repeat(target, len(mixed)))
                    negatives.extend(np.tile(mixed, len(target)))
            site = torch.as_tensor(slots, device=device)
            logits = network(x[site], prior[site])
            loss = F.cross_entropy(logits, y[site], weight=weights)
            if positives:
                rank = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=1)
                loss = loss + .25 * F.softplus(.2 - rank[positives] + rank[negatives]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    tail = torch.stack(losses[-len(batches):]).mean().item()
    return network.eval(), {'eligible_echoes': int(len(y)), 'segments': len(nonempty), 'last_loss': tail,
                            'echo_labels': torch.bincount(y, minlength=len(CLASSES)).tolist()}


@torch.inference_mode()
def _temperature(model, segments, device):
    _, x, prior, y = _corpus(segments, device)
    logits, labels = model(x, prior).cpu().numpy(), y.cpu().numpy()
    def nll(temperature):
        scores = logits / temperature
        return float(np.mean(logsumexp(scores, axis=1) - scores[np.arange(len(y)), labels]))
    fitted = float(minimize_scalar(nll, bounds=(.3, 4.), method='bounded').x)
    return fitted, {'eligible_echoes': len(y), 'nll_raw': nll(1.), 'nll_scaled': nll(fitted)}


def _audit_pick(segment, index, confidence=None):
    label = None if index is None else int(segment.labels[index])
    pulse, slot = (None, None) if index is None else segment.echoes.addresses[index].tolist()
    return {'label': label, 'confidence': confidence, 'pulse': pulse, 'slot': slot,
            'joint': bool(label == 0 and segment.result['pass'])}


def _miss_reason(segment):
    if not segment.result:
        return 'shared_prefix_skipped'
    if not segment.result.get('target_seen'):
        return 'target_absent_from_final_pulses'
    if segment.result['target_delivered']:
        return 'target_delivered'
    if not np.any(segment.labels == 0):
        return 'target_outside_quality_or_lateral_gate'
    if np.max(segment.echoes.support[segment.labels == 0]) < .35:
        return 'target_lacked_repeat_support'
    return 'eligible_target_outscored_or_rejected'


@torch.inference_mode()
def _predict(model, segments, temperature, device):
    segments = tuple(segments)
    valid = [s for s in segments if len(s.labels)]
    if valid:
        x = torch.as_tensor(np.concatenate([s.echoes.features for s in valid]), device=device)
        prior = torch.as_tensor(np.concatenate([s.echoes.prior for s in valid]), device=device)
        probabilities = softmax(model(x, prior).cpu().numpy() / temperature, axis=1)
    else:
        probabilities = np.empty((0, len(CLASSES)))
    out, offset = [], 0
    for s in segments:
        n = len(s.labels)
        p = probabilities[offset:offset + n]
        offset += n
        best = int(np.argmax(p[:, 0])) if n else None
        baseline = int(np.argmax(s.echoes.per_pulse_score)) if n else None
        if baseline is not None and s.echoes.support[baseline] < .35:
            baseline = None
        out.append({'layout': s.layout, 'arm': s.arm, 'skip': not s.result,
                    'capture': bool(s.result.get('target_seen')), 'geometry_pass': bool(s.result.get('pass')),
                    'geometry_score': s.geometry_score, 'model_geometry_certified': s.geometry_would_certify,
                    'quality_or_support_diagnostic': _miss_reason(s),
                    'legacy': {'label': s.result.get('delivered_role'), 'joint': bool(s.result.get('joint'))},
                    'per_pulse': _audit_pick(s, baseline),
                    'head': _audit_pick(s, best, None if best is None else float(p[best, 0])),
                    'head_classes': None if best is None else p[best].tolist(),
                    'material_echoes': 0 if not n else int(s.echoes.material_supported.sum()),
                    'material_contact': bool(s.result.get('public_echo_packet', {}).get('material_contact')),
                    'program_ticks': s.result.get('program_ticks'), 'approach': s.result.get('approach')})
    return out


def _calibration(rows, arms):
    sys.path.insert(0, str(BASE.UNIFIED))
    from reader.selective_certificate import fit_risk_gates

    entries = _by_arm(rows)
    layouts = [row['layout'] for row in entries[arms[0]]]
    columns = [(arm, p, g) for arm in arms for p, g in GATES]
    if len(set(layouts)) != len(layouts) or any([row['layout'] for row in entries[a]] != layouts for a in arms):
        raise ValueError('calibration needs a consistently paired row for every independent layout')
    eligible = np.array([_accept(entries[a], p, g) for a, p, g in columns]).T
    violations = np.array([[not r['head']['joint'] for r in entries[a]] for a, _, _ in columns]).T
    calibration = fit_risk_gates(eligible, violations, alpha=.20, confidence=.95).as_dict()
    index = calibration['selected_index']
    return {'family': columns, 'decision': calibration, 'selected': None if index is None else columns[index]}


def _by_arm(rows):
    return {arm: [row for row in rows if row['arm'] == arm] for arm in dict.fromkeys(r['arm'] for r in rows)}


def _accept(rows, p, g):
    return np.array([(r['head']['confidence'] or 0.) >= p and r['geometry_score'] >= g for r in rows])


def _paired(a, arm_a, b, arm_b):
    if [r['layout'] for r in a] != [r['layout'] for r in b]:
        raise ValueError('outcomes are not paired on layouts')
    difference = np.array([int(x[arm_a]['joint']) - int(y[arm_b]['joint']) for x, y in zip(a, b, strict=True)])
    wins, losses = int((difference == 1).sum()), int((difference == -1).sum())
    rng = np.random.default_rng(SEED)
    boot = rng.choice(difference, size=(4000, len(difference))).mean(axis=1)
    return {'layout_n': len(difference), 'gains': wins, 'losses': losses, 'delta': float(difference.mean()),
            'bootstrap_ci95': np.quantile(boot, [.025, .975]).tolist(),
            'mcnemar_exact_p': 1. if wins + losses == 0 else float(binomtest(wins, wins + losses).pvalue)}


def _summary(rows, gate):
    entries = _by_arm(rows)
    aggregate = {}
    for arm, items in entries.items():
        count = {'layouts': len(items), 'skipped': sum(i['skip'] for i in items),
                 'capture': sum(i['capture'] for i in items), 'geometry': sum(i['geometry_pass'] for i in items),
                 'capture_and_geometry': sum(i['capture'] and i['geometry_pass'] for i in items),
                 'model_geometry_certified': sum(i['model_geometry_certified'] for i in items),
                 'model_geometry_violations': sum(i['model_geometry_certified'] and not i['geometry_pass'] for i in items),
                 'harmonic_contacts': sum(i['material_contact'] for i in items),
                 'harmonic_echoes': sum(i['material_echoes'] for i in items),
                 'legacy_miss': Counter(i['quality_or_support_diagnostic'] for i in items)}
        for mode in ('legacy', 'per_pulse', 'head'):
            labels = [i[mode]['label'] for i in items]
            count[mode] = {'correct': labels.count(0), 'artifact_merge': labels.count(-2),
                           'artifact_clutter': labels.count(-1), 'refusal': labels.count(None),
                           'wrong_vessel': sum(v is not None and v > 0 for v in labels),
                           'joint': sum(i[mode]['joint'] for i in items)}
        count['head_vs_legacy'] = _paired(items, 'head', items, 'legacy')
        count['per_pulse_vs_legacy'] = _paired(items, 'per_pulse', items, 'legacy')
        aggregate[arm] = count
    compare = {'old_read_vs_masked': _paired(entries['read_full'], 'legacy', entries['masked_full'], 'legacy'),
               'head_read_vs_masked': _paired(entries['read_full'], 'head', entries['masked_full'], 'head')}
    if 'repair_read' in entries:
        compare['repaired_read_vs_masked'] = _paired(entries['repair_read'], 'head', entries['repair_masked'], 'head')
        compare['repaired_vs_old_planner_same_head'] = _paired(entries['repair_read'], 'head', entries['read_full'], 'head')
    accepted = [] if gate is None else [r for r, ok in zip(entries[gate[0]], _accept(entries[gate[0]], *gate[1:])) if ok]
    return {'arms': aggregate, 'pairings': compare,
            'empirical_certification': {'accepted': len(accepted), 'violations': sum(not r['head']['joint'] for r in accepted)}}


def _read(path, stage):
    rows = V16.read_gzip(path / f'{stage}.json.gz')
    protocol = V16.data.read_json(path / 'protocol.json')
    if stage != 'replay' and [r['case']['world_seed'] for r in rows] != protocol['design'][stage]:
        raise ValueError(f'input layout sequence differs from the frozen {stage} protocol')
    return rows


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument('--readout', type=Path, required=True)
    p.add_argument('--replay', type=Path)
    p.add_argument('--planner', type=Path)
    p.add_argument('--confirmation', type=Path)
    p.add_argument('--frozen', type=Path, help='Reuse a checkpoint and its paired-readout threshold')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--coordinates', choices=('none', 'shaft', 'bridge'), default='shaft')
    p.add_argument('--harmonic-asset', type=Path)
    p.add_argument('--epochs', type=int, default=26)
    args = p.parse_args(argv)
    if 'AGPS_EVAL_HOLDOUT_ALLOWED' in os.environ or args.epochs < 1:
        p.error('unset AGPS_EVAL_HOLDOUT_ALLOWED and use positive epochs')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA was requested but is unavailable')
    sys.path.insert(0, str(BASE.ROOT.parents[1] / 'ab_leg_bifurcation_20261112'))
    from leg_chart import LegChart
    from material_assets import DEFAULT_ATLAS_PATH

    asset = DEFAULT_ATLAS_PATH if args.harmonic_asset is None else args.harmonic_asset
    if args.coordinates == 'shaft':
        chart = HarmonicTetraField(asset)
    elif args.coordinates == 'bridge':
        chart = LegChart(atlas_path=asset)
    else:
        chart = None
    device = torch.device(args.device)
    input_paths = {name: path / 'protocol.json' for name, path in
                   (('readout', args.readout), ('planner', args.planner), ('replay', args.replay),
                    ('confirmation', args.confirmation)) if path is not None}
    input_protocols = {name: V16.data.read_json(path) for name, path in input_paths.items()}
    all_seeds = [seed for protocol in input_protocols.values() for stage, seeds in protocol['design'].items()
                 if stage != 'replay' for seed in seeds]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError('development and fitting manifests overlap at a layout seed')
    summary = {'readout_protocol': input_protocols['readout'], 'device': str(device),
               'input_protocol_sha256': {name: V16.data.digest(path) for name, path in input_paths.items()},
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               'coordinate_mode': args.coordinates, 'harmonic_atlas_sha256': V16.data.digest(asset) if chart is not None else None,
               'seed': SEED, 'epochs': args.epochs, 'source_sha256': {name: V16.data.digest(Path(__file__).with_name(name))
                   for name in ('collect_delivery.py', 'fresh_delivery.py', 'run_delivery.py')}}
    if args.frozen is None:
        print('Building fit echoes', flush=True)
        fit = list(_segments(_read(args.readout, 'fit'), ARMS, chart))
        model, summary['fit'] = _fit(fit, device, args.epochs)
        print('Scaling on disjoint temperature layouts', flush=True)
        temperature, summary['temperature_fit'] = _temperature(
            model, list(_segments(_read(args.readout, 'temperature'), ARMS, chart)), device)
        cal = _predict(model, _segments(_read(args.readout, 'calibration'), ARMS, chart), temperature, device)
        summary['calibration'] = calibration = _calibration(cal, ARMS)
        V16.write_gzip(args.out / 'calibration.json.gz', cal)
        torch.save({'state_dict': model.state_dict(), 'temperature': temperature, 'calibration': calibration,
                    'coordinate_mode': args.coordinates, 'asset_sha256': summary['harmonic_atlas_sha256'],
                    'fit_input': V16.data.digest(args.readout / 'protocol.json')}, args.out / 'delivery.pt')
        checkpoint = args.out / 'delivery.pt'
    else:
        checkpoint = args.frozen
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved['fit_input'] != V16.data.digest(args.readout / 'protocol.json'):
            raise ValueError('checkpoint and readout input protocol disagree')
        if (saved['coordinate_mode'], saved['asset_sha256']) != (args.coordinates, summary['harmonic_atlas_sha256']):
            raise ValueError('checkpoint and material feature mode disagree')
        model = DeliveryHead(DESIGN_WIDTH).to(device)
        model.load_state_dict(saved['state_dict'])
        model.eval()
        temperature, calibration = saved['temperature'], saved['calibration']
        summary['calibration'] = calibration
    summary.update({'temperature': temperature, 'frozen_model_sha256': V16.data.digest(checkpoint)})
    all_evaluations = [('development', args.readout, ARMS, calibration['selected'])]
    if args.replay is not None:
        all_evaluations.append(('replay', args.replay, ARMS, calibration['selected']))
    if args.confirmation is not None:
        all_evaluations.append(('confirmation', args.confirmation, ARMS, calibration['selected']))
    if args.planner is not None:
        print('Calibrating planner choices on a separate cohort', flush=True)
        planner_arms = ARMS + REPAIRED
        cal = _predict(model, _segments(_read(args.planner, 'planner_calibration'), planner_arms, chart), temperature, device)
        summary['planner_calibration'] = _calibration(cal, planner_arms)
        V16.write_gzip(args.out / 'planner_calibration.json.gz', cal)
        all_evaluations.append(('planner_development', args.planner, planner_arms, summary['planner_calibration']['selected']))
    for stage, source, arms, gate in all_evaluations:
        print(f'Evaluating frozen delivery on {stage}', flush=True)
        result = _predict(model, _segments(_read(source, stage), arms, chart), temperature, device)
        summary[stage] = _summary(result, gate)
        V16.write_gzip(args.out / f'{stage}.json.gz', result)
        if stage == 'replay':
            for name in ('calibration', 'development'):
                part = [r for r in result if f'_repair_{name}_' in r['layout']]
                if part:
                    summary[f'historical_{name}'] = _summary(part, gate)
    V16.data.atomic_json(args.out / 'summary.json', summary)
    print(json.dumps({k: v['pairings'] for k, v in summary.items() if isinstance(v, dict) and 'pairings' in v}), flush=True)


if __name__ == '__main__':
    main()

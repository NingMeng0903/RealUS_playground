"""Fresh development continuation of v16 with the original frozen v15 stack."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
V16 = ROOT.parent / 'leg_scan_segment_risk_20261126_v16'
UNIFIED = ROOT.parents[1] / 'anatomical_gps_unified_20261126'
sys.path.insert(0, str(V16))
import run_v16 as v16
import run_v11
import trajectory_v13


DESIGN = {'calibration': (8_617_270_100_000_000, 72), 'development': (8_617_270_200_000_000, 36)}
SMOKE = {'calibration': (8_617_270_300_000_000, 4), 'development': (8_617_270_400_000_000, 4)}
GUARD_MARGIN = .02
GATES = (.50, .65, .80, .90, .95)
POLICIES = ('read_full', 'guarded')


def _atlas(assets):
    return assets / 'leg_scan_target_routes_20261123_v2/atlas_routes.npz'


def _initialize(assets):
    # Keep code in this checkout. Point only the sealed model/data reads at
    # the prior workstation archive, where the legacy hash checks still run.
    v16.V15 = assets / v16.V15.name
    v16.data.OLD = assets / v16.data.V13.name / 'run'
    trajectory_v13.RUN12 = assets / trajectory_v13.V12.name / 'run'
    run_v11.V10_RUN = assets / run_v11.V10.name / 'run'
    reader = run_v11.V10_RUN / 'adapted_reader/reader_bundle.json'
    trajectory_v13.READER = trajectory_v13.data_v12.READER = reader
    v16.initialize(_atlas(assets))


def _roster(stage, root, count):
    rng = np.random.default_rng(root)
    for i in range(count):
        region = int(rng.integers(3, 6))
        shape = int(rng.choice([3, 4, 6]))
        profile = str(rng.choice(['ordinary', 'stress']))
        seed = root + 83 * i
        case = v16.Case(f'v16_repair_{stage}_{i:04d}', f'v16_repair_{stage}', 2, shape,
                        'groin_to_distal_calf', profile, seed, seed + 1, seed + 2, 0, False)
        yield case, region, 0


def _run(job):
    return v16.job(*job)


def _select(row):
    arms = row['arms']
    before, after = arms['masked_full'], arms['read_full']
    indices = (before['index'], after['index'])
    robust_scores = [min(before['scores'][i]['lower'], after['scores'][i]['lower']) for i in indices]
    choose_after = robust_scores[1] > robust_scores[0] + GUARD_MARGIN
    choice = int(choose_after)
    return (('read_full' if choose_after else 'masked_full'), robust_scores[choice])


def _public_scores(rows):
    scores = np.full((len(rows), len(POLICIES)), -1.)
    for j, row in enumerate(rows):
        if 'skip' not in row:
            after = row['arms']['read_full']
            scores[j] = after['scores'][after['index']]['lower'], _select(row)[1]
    return scores


def _grades(rows):
    flags = {name: [] for name in ('masked_full', *POLICIES)}
    for row in rows:
        names = ('masked_full', 'read_full', _select(row)[0]) if 'skip' not in row else (None,) * 3
        for policy, which in zip(flags, names, strict=True):
            result = row['arms'][which]['result'] if which is not None else {}
            flags[policy].append({key: bool(result.get(key)) for key in ('target_seen', 'target_delivered', 'pass', 'joint')})
    return flags


def _summary(cohorts):
    sys.path.insert(0, str(UNIFIED))
    from reader.selective_certificate import fit_risk_gates

    cal, dev = cohorts['calibration'], cohorts['development']
    scores = _public_scores(cal)
    outcomes = _grades(cal)
    eligible = (scores[..., None] >= np.asarray(GATES)).reshape(len(cal), -1)
    violation = np.array([[not item['joint'] for item in outcomes[p]] for p in POLICIES]).T
    violation = np.repeat(violation, len(GATES), axis=1)
    decision = fit_risk_gates(eligible, violation, alpha=.20, confidence=.95)
    dev_scores = _public_scores(dev)
    dev_outcomes = _grades(dev)
    stats = {}
    for name, rows in dev_outcomes.items():
        stats[name] = {field: sum(row[field] for row in rows) for field in ('target_seen', 'target_delivered', 'pass', 'joint')}
    guarded = [r['joint'] for r in dev_outcomes['guarded']]
    reference = [r['joint'] for r in dev_outcomes['read_full']]
    paired = {'gains': sum(x and not y for x, y in zip(guarded, reference, strict=True)),
              'losses': sum(y and not x for x, y in zip(guarded, reference, strict=True))}
    if decision.selected_index is None:
        accepted = np.zeros(len(dev), dtype=bool)
        violations = 0
    else:
        policy, gate = divmod(decision.selected_index, len(GATES))
        accepted = dev_scores[:, policy] >= GATES[gate]
        violations = sum(bool(ok) and not row['joint']
                         for ok, row in zip(accepted, dev_outcomes[POLICIES[policy]], strict=True))
    return {'cutoff_family_order': [[p, g] for p in POLICIES for g in GATES],
            'calibration': v16.asdict(decision), 'development_layouts': len(dev),
            'development_skipped': sum('skip' in row for row in dev), 'development': stats,
            'guarded_vs_read_full_joint': paired,
            'empirically_certified': int(accepted.sum()), 'empirical_violations': int(violations),
            'model_certified_read_full': sum(
                'skip' not in row and row['arms']['read_full']['scores'][row['arms']['read_full']['index']]['certified']
                for row in dev),
            'model_certified_read_full_violations': sum(
                'skip' not in row and row['arms']['read_full']['scores'][row['arms']['read_full']['index']]['certified']
                and not row['arms']['read_full']['result']['joint'] for row in dev),
            'model_certified_read_full_geometry_violations': sum(
                'skip' not in row and row['arms']['read_full']['scores'][row['arms']['read_full']['index']]['certified']
                and not row['arms']['read_full']['result']['pass'] for row in dev)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if 'AGPS_EVAL_HOLDOUT_ALLOWED' in os.environ:
        parser.error('unset AGPS_EVAL_HOLDOUT_ALLOWED for v16 development')
    if not args.summarize:
        args.out.mkdir(parents=True, exist_ok=False)
        design = SMOKE if args.smoke else DESIGN
        freeze = args.assets / v16.V15.name / 'run/test_freeze.json'
        v16.data.atomic_json(args.out / 'protocol.json', {
            'lineage': 'Frozen v15 control and reader, archived v16 renderer/menu/exact local endpoint',
            'v16_original_commit': '5e82732af',
            'v16_sources': {p.name: v16.data.digest(p) for p in sorted(V16.glob('*.py'))},
            'v15_freeze_sha256': v16.data.digest(freeze),
            'v15_models': v16.data.read_json(freeze)['models'],
            'atlas_sha256': v16.data.digest(_atlas(args.assets)),
            'runner_sha256': v16.data.digest(Path(__file__)),
            'cohorts': design, 'guard_margin': GUARD_MARGIN, 'gates': GATES,
            'noise_bands_per_layout': 1, 'historical_blind_reused': False,
        })
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'),
                                 initializer=_initialize, initargs=(args.assets,)) as pool:
            for stage, options in design.items():
                print(f'Running v15/v16 {stage} on {options[1]} fresh layouts', flush=True)
                rows = []
                for row in pool.map(_run, _roster(stage, *options)):
                    rows.append(row)
                    if len(rows) % 6 == 0 or len(rows) == options[1]:
                        print(f'{stage}: {len(rows)}/{options[1]}', flush=True)
                v16.write_gzip(args.out / f'{stage}.json.gz', rows)
    cohorts = {stage: v16.read_gzip(args.out / f'{stage}.json.gz') for stage in DESIGN}
    if (args.out / 'audit.json').exists():
        parser.error('audit.json already exists')
    v16.data.atomic_json(args.out / 'audit.json', _summary(cohorts))
    print(f'Wrote {args.out / "audit.json"}', flush=True)


if __name__ == '__main__':
    main()

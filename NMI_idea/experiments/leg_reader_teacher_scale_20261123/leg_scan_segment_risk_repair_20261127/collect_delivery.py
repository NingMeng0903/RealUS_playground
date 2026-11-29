"""Collect anonymous v16 oblique echo packets, with truth stored for offline audit."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

import run_repair as base


V16 = base.v16
ROOT = Path(__file__).resolve().parent
COHORTS = {
    'fit': (8_617_271_100_000_000, 192),
    'temperature': (8_617_271_200_000_000, 48),
    'calibration': (8_617_271_300_000_000, 120),
    'development': (8_617_271_400_000_000, 72),
    'planner_calibration': (8_617_271_500_000_000, 120),
    'planner_development': (8_617_271_600_000_000, 72),
    'confirmation': (8_617_271_700_000_000, 96),
}


def _additional(before, live, read, branch, station, keys, reference, menu, approaches):
    from belief_repair import choose_repaired, repair_belief

    surface = live.scan.env.scanner.surface
    inputs = {'repair_masked': (before, live), 'repair_read': (read, branch)}
    choices, bundles = {}, {}
    for key, (context, actual) in inputs.items():
        belief = repair_belief(context, actual, station, keys, reference)
        index, scores = choose_repaired(surface, station, menu, approaches, belief)
        choices[key] = {'index': index, 'scores': scores}
        bundles[key] = belief.as_dict()
    return choices, bundles


def _run(inputs):
    case, region, band, planner = inputs
    return V16.job(case, region, band, echo_packets=True, additional_planner=_additional if planner else None)


def _cohort(stage, smoke):
    root, count = COHORTS[stage]
    if smoke:
        root += 50_000_000
        count = 4
    rng = np.random.default_rng(root)
    return [
        (V16.Case(f'delivery_{stage}_{i:04d}', stage, 2, int(rng.choice([3, 4, 6])),
                  'groin_to_distal_calf', str(rng.choice(['ordinary', 'stress'])),
                  root + 83 * i, root + 83 * i + 1, root + 83 * i + 2, 0, False),
         int(rng.integers(3, 6)), 0, stage.startswith('planner_'))
        for i in range(count)
    ]


def _compare_replay(old, new):
    if len(old) != len(new):
        raise RuntimeError('historical paired replay changed its layout denominator')
    for expected, actual in zip(old, new, strict=True):
        for key in ('case', 'layout_id', 'band', 'region', 'skip', 'prefix_sha256', 'post_sha256',
                    'menu_sha256', 'shared_pulse_start'):
            if actual.get(key) != expected.get(key):
                raise RuntimeError(f'frozen replay mismatch for {key} on {expected["case"]["identifier"]}')
        if 'skip' in expected:
            continue
        for arm in V16.ARMS:
            current = actual['arms'][arm]
            result = dict(current['result'])
            packet = result.pop('public_echo_packet')
            if current['index'] != expected['arms'][arm]['index'] or result != expected['arms'][arm]['result']:
                raise RuntimeError(f'frozen replay mismatch in {arm} for {expected["case"]["identifier"]}')
            for frame, labels in zip(packet['frames'], result['echo_labels'], strict=True):
                if len(frame['image_mm']) != len(labels):
                    raise RuntimeError('public pulses and truth audit have different echo addresses')


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--stage', choices=('replay', 'readout', 'planner', 'confirmation'), required=True)
    p.add_argument('--replay-from', type=Path, default=ROOT / 'results/fresh_v16')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args(argv)
    if 'AGPS_EVAL_HOLDOUT_ALLOWED' in os.environ:
        p.error('unset AGPS_EVAL_HOLDOUT_ALLOWED')
    args.out.mkdir(parents=True, exist_ok=False)

    if args.stage == 'replay':
        old = [row for cohort in ('calibration', 'development')
               for row in V16.read_gzip(args.replay_from / f'{cohort}.json.gz')]
        old = old[:4] if args.smoke else old
        cohorts = {'replay': [(V16.Case(**row['case']), row['region'] - 1, row['band'], False) for row in old]}
    else:
        wanted = {'readout': ('fit', 'temperature', 'calibration', 'development'),
                  'planner': ('planner_calibration', 'planner_development'),
                  'confirmation': ('confirmation',)}[args.stage]
        cohorts = {stage: _cohort(stage, args.smoke) for stage in wanted}
    ids = [case.world_seed for cases in cohorts.values() for case, _, _, _ in cases]
    if len(set(ids)) != len(ids):
        raise RuntimeError('cohorts share world seeds')
    V16.data.atomic_json(args.out / 'protocol.json', {
        'stage': args.stage, 'historical_fit_excluded': True,
        'design': {name: [case.world_seed for case, _, _, _ in cases] for name, cases in cohorts.items()},
        'runner_sha256': V16.data.digest(Path(__file__)),
        'v16_sources': {name: V16.data.digest(base.V16 / name)
                        for name in ('run_v16.py', 'physics_v16.py', 'segment_v16.py')},
        'atlas_sha256': V16.data.digest(base._atlas(args.assets)),
        'v15_freeze_sha256': V16.data.digest(args.assets / V16.V15.name / 'run/test_freeze.json'),
        'repaired_planner_sha256': V16.data.digest(ROOT / 'belief_repair.py') if args.stage == 'planner' else None,
    })
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'),
                             initializer=base._initialize, initargs=(args.assets,)) as pool:
        for stage, cases in cohorts.items():
            completed = []
            print(f'Collecting {stage} {len(cases)} layouts', flush=True)
            for row in pool.map(_run, cases):
                completed.append(row)
                if len(completed) % 24 == 0 or len(completed) == len(cases):
                    print(f'{stage} {len(completed)}/{len(cases)}', flush=True)
            if args.stage == 'replay':
                _compare_replay(old, completed)
                print(f'{len(completed)}/{len(completed)} replay layouts matched frozen actions and outcomes', flush=True)
            V16.write_gzip(args.out / f'{stage}.json.gz', completed)


if __name__ == '__main__':
    main()

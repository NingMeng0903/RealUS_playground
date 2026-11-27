"""Paired training-source recheck experiment, with a hard submission cutoff."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from sim.anatomy_assets import LOAO_OPEN3D, TrainingAnatomyBank

from . import dev_tracking_interventions as tracking
from . import dev_visible_continuation as visible
from .baselines import Full_AGPS_Reader
from .cutoff_reassociation import IdentityResidual, RESIDUAL_MODES, reassociate_at_cutoff
from .eval_reader import (
    ALPHA, HOLDOUT_ENV, TOLERANCE_MM, _iid_tapes, _load, _mcnemar, _sha256, _source_sha256, _station_population,
)
from .factorized_certificate import fit_factorized_certifier
from .harmonic_pullback import HarmonicPullback
from .split_prior import (
    DynamicScanSimulator, RECHECK_ARMS, RECHECK_FRAMES, RECHECK_PREFIX_FRAMES, build_split_prior,
)
from .station_classifier import STATION_IDS, _echo_label, fit_segment_certifier, make_segment_record


_CHECKPOINT_SHA = '88fbd7f90b358788ef8a77bd50a6521dba3697e5635265777e16a0742836dc21'
_SOURCES = LOAO_OPEN3D.train_source_ids
_DESIGN = {'fit': (6143201, 120), 'calibration': (6143202, 200), 'dev': (6143203, 120)}
_SMOKE = {'fit': (6143211, 3), 'calibration': (6143212, 10), 'dev': (6143213, 4)}
_MODES = ('online', 'retained_paths', 'reassociated', *RESIDUAL_MODES)
_CERTIFIERS = ('coupled', 'factorized')
_COMMIT_SECONDS = 1.80
_TRACK_MM = 6.


def _schedules(population, provenance, design):
    schedules = {name: _iid_tapes(seed, 'conformal_calibration', population, count)
                 for name, (seed, count) in design.items()}
    past = {row['seed'] for name in ('fit_tapes', 'temperature_tapes', 'calibration_tapes')
            for row in provenance[name]}
    for root, count in ((731901, 12), (731902, 8), (731903, 8)):
        past.update(t.seed for t in visible._tapes(population, root, count))
    past.update(tracking._episode_seed(root, i, j) for root in (931901, 931902)
                for i in range(len(_SOURCES)) for j in range(12))
    seeds = [tape.seed for schedule in schedules.values() for tape in schedule]
    if len(set(seeds)) != len(seeds) or past.intersection(seeds):
        raise ValueError('fit/calibration/audit cohorts collide with one another or prior tapes')
    return schedules


def _public(frame):
    return frame.obs, frame.probe_pose, frame.f_contact, frame.q_hat, frame.Sigma_q, frame.dt


def _paired_episodes(sim, tape):
    episodes = {arm: sim.episode(tape.source_id, tape.seed, station_id=tape.station_id,
                                 benchmark='retroactive', frames=RECHECK_FRAMES, recheck=arm) for arm in RECHECK_ARMS}
    prefix_hashes, timestamps = set(), set()
    for arm, episode in episodes.items():
        if (episode.source_id, episode.station_id, len(episode.frames)) != (tape.source_id, tape.station_id, RECHECK_FRAMES):
            raise ValueError(f'acquisition schedule changed for {arm}')
        times = tuple(episode.provenance['recheck_acquisition_times_s'])
        if len(times) != RECHECK_FRAMES or not np.all(np.diff(times) > 0.) or not np.isclose(
                times[-1], _COMMIT_SECONDS, atol=1.e-10, rtol=0.):
            raise ValueError(f'{arm} did not end at the predeclared submission cutoff')
        timestamps.add(times)
        prefix_hashes.add(tracking._tape_hash(replace(episode, frames=episode.frames[:RECHECK_PREFIX_FRAMES])))
    if len(prefix_hashes) != 1 or len(timestamps) != 1:
        raise ValueError('paired arms do not share the same prefix, motion times and cutoff')
    return episodes, prefix_hashes.pop()


def _read(reader, episode, pullback):
    inputs = tuple(map(_public, episode.frames))
    prefix = RECHECK_PREFIX_FRAMES
    reader.reset()
    start = perf_counter()
    snapshots = tuple(reader.step(*frame) for frame in inputs)
    online_ms = 1000. * (perf_counter() - start)
    history = tuple(reader._history[:prefix])
    start = perf_counter()
    retained = reader.relabel_history()[:prefix]
    retained_ms = 1000. * (perf_counter() - start)
    start = perf_counter()
    reassociated = reassociate_at_cutoff(reader, inputs[:prefix], history, inputs[prefix:], pullback)
    reassociation_ms = 1000. * (perf_counter() - start)
    elapsed = {'online_total_ms': online_ms, 'retained_history_ms': retained_ms,
               'reassociation_with_harmonic_features_ms': reassociation_ms}
    return snapshots[:prefix], retained, reassociated, elapsed


def _masks(frame):
    return np.asarray([_echo_label(roles) for roles in frame.echo_targets], dtype=np.intp)


def _fit(sim, reader, pullback, tapes):
    training = []
    for tape in tapes:
        episodes, _ = _paired_episodes(sim, tape)
        for episode in episodes.values():
            _, _, posterior, _ = _read(reader, episode, pullback)
            # Supervision is attached only after the public cutoff readout.
            training.extend((frame, _masks(target)) for frame, target in zip(
                posterior, episode.frames[:RECHECK_PREFIX_FRAMES], strict=True))
    return {mode: IdentityResidual.fit(mode, training) for mode in RESIDUAL_MODES}, sum(
        len(truth) for _, truth in training)


def _mode_estimates(reader, episode, pullback, models):
    online, retained, fresh, elapsed = _read(reader, episode, pullback)
    estimates = {'online': online, 'retained_paths': retained, 'reassociated': [x.estimate for x in fresh]}
    estimates.update({mode: [model.apply(x) for x in fresh] for mode, model in models.items()})
    return estimates, fresh, elapsed


def _calibrate(sim, reader, pullback, models, tapes, scorer):
    records = {(arm, mode): [] for arm in RECHECK_ARMS for mode in _MODES}
    for tape in tapes:
        episodes, _ = _paired_episodes(sim, tape)
        for arm, episode in episodes.items():
            estimates, _, _ = _mode_estimates(reader, episode, pullback, models)
            prefix = episode.frames[:RECHECK_PREFIX_FRAMES]
            for mode, result in estimates.items():
                records[arm, mode].append(make_segment_record(tape.source_id, tape.episode_id, prefix, result))
    return {key: {
        'coupled': fit_segment_certifier(rows, LOAO_OPEN3D, alpha=ALPHA, tolerance_mm=TOLERANCE_MM, scorer=scorer),
        'factorized': fit_factorized_certifier(rows, LOAO_OPEN3D, tolerance_mm=TOLERANCE_MM, scorer=scorer),
    } for key, rows in records.items()}


def _number(value):
    return float(value) if np.isfinite(value) else None


def _measure(prefix, labels, estimates, online, request):
    frames = []
    for frame, labels_at_frame, estimate, snapshot in zip(prefix, labels, estimates, online, strict=True):
        truth = _masks(frame)
        pred = estimate.identity_probabilities.argmax(axis=1)
        original = snapshot.identity_probabilities.argmax(axis=1) == truth
        correct = pred == truth
        roles = sorted({role for group in frame.echo_targets for role in group})
        errors = np.linalg.norm(estimate.centers_mm[roles] - frame.centers_mm[roles], axis=1)
        probability = estimate.identity_probabilities[np.arange(len(truth)), truth]
        frames.append({
            'expected_masks': truth.tolist(), 'predicted_masks': pred.tolist(),
            'wrong_to_right': int((~original & correct).sum()), 'initially_wrong': int((~original).sum()),
            'right_to_wrong': int((original & ~correct).sum()), 'initially_right': int(original.sum()),
            'visible_stations': visible._names(labels_at_frame.visible),
            'world_error_mm_by_rendered_role': dict(zip(map(str, roles), map(_number, errors), strict=True)),
            'echo_negative_log_likelihood': -float(np.log(np.maximum(probability, np.finfo(float).tiny)).sum()),
        })
    errors = [error for frame in frames for error in frame['world_error_mm_by_rendered_role'].values()]
    observed = sum(len(frame['expected_masks']) for frame in frames)
    return {
        'frames': frames, 'echoes': observed,
        'request_visible': bool(any(label.visible[STATION_IDS.index(request)] for label in labels)),
        'all_echo_identities_correct': bool(observed and all(x['expected_masks'] == x['predicted_masks'] for x in frames)),
        'all_rendered_centers_under_6_mm': bool(errors and all(x is not None and x < _TRACK_MM for x in errors)),
        'tracking_opportunities': len(errors), 'tracking_missing': sum(x is None for x in errors),
        'echo_negative_log_likelihood': sum(x['echo_negative_log_likelihood'] for x in frames),
        **{name: sum(x[name] for x in frames) for name in ('wrong_to_right', 'initially_wrong', 'right_to_wrong',
                                                          'initially_right')},
    }


def _evaluate(sim, reader, pullback, models, calibrators, windows, tapes):
    evaluated = []
    audit = {(arm, mode): [] for arm in RECHECK_ARMS for mode in _MODES}
    for tape in tapes:
        episodes, prefix_hash = _paired_episodes(sim, tape)
        arms = {}
        for arm, episode in episodes.items():
            estimates, fresh, elapsed = _mode_estimates(reader, episode, pullback, models)
            prefix = episode.frames[:RECHECK_PREFIX_FRAMES]
            labels = [visible.label_frame(frame.supervision, windows[tape.source_id]) for frame in prefix]
            modes = {}
            for mode, result in estimates.items():
                row = _measure(prefix, labels, result, estimates['online'], tape.station_id)
                record = make_segment_record(tape.source_id, tape.episode_id, prefix, result)
                audit[arm, mode].append(record)
                certificates = {}
                for name, cert in calibrators[arm, mode].items():
                    miscovered, false, accepted = map(bool, cert.outcomes([record])[0])
                    certificates[name] = {
                        'accepted': accepted, 'miscovered': miscovered, 'false_certificate': false,
                        'first_verifier_blocker': visible._certificate_reason(cert.predict_set(record.prediction),
                                                                               cert.tolerance_mm),
                        'valid_submitted_segment': bool(accepted and not (miscovered or false)
                                                        and row['request_visible'] and row['all_echo_identities_correct']
                                                        and row['all_rendered_centers_under_6_mm']),
                    }
                modes[mode] = {**row, 'certificates': certificates}
            acquisition = episode.provenance
            arms[arm] = {
                'tape_sha256': tracking._tape_hash(episode),
                'acquisition': {key: value for key, value in acquisition.items()
                                if key.startswith('recheck_') or key == 'echo_counts_by_rewindow'},
                'commit_s': acquisition['recheck_acquisition_times_s'][-1],
                'travel_mm': acquisition['recheck_route_travel_mm'],
                'local_runtime': elapsed,
                'harmonic_pair_support': sum(int(frame.harmonic_valid.sum()) for frame in fresh),
                'valid_xyz_pairs': sum(int(frame.geometry_valid.sum()) for frame in fresh),
                'prefix_echoes_with_harmonic_support': sum(int(frame.harmonic_valid.any(axis=1).sum()) for frame in fresh),
                'modes': modes,
            }
        evaluated.append({**asdict(tape), 'common_prefix_sha256': prefix_hash, 'arms': arms})
    return evaluated, audit


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _summarize(evaluated, audit, calibrators):
    summary = {}
    for arm in RECHECK_ARMS:
        arms = [tape['arms'][arm] for tape in evaluated]
        summary[arm] = {
            'mean_commit_s': float(np.mean([row['commit_s'] for row in arms])),
            'mean_travel_mm': float(np.mean([row['travel_mm'] for row in arms])),
            'median_runtime_ms': {key: float(np.median([row['local_runtime'][key] for row in arms]))
                                  for key in arms[0]['local_runtime']},
            'harmonic_pair_support': sum(row['harmonic_pair_support'] for row in arms),
            'valid_xyz_pairs': sum(row['valid_xyz_pairs'] for row in arms),
            'prefix_echoes_with_harmonic_support': sum(row['prefix_echoes_with_harmonic_support'] for row in arms),
            'modes': {},
        }
        for mode in _MODES:
            rows = [item['modes'][mode] for item in arms]
            totals = {key: sum(row[key] for row in rows) for key in (
                'request_visible', 'all_echo_identities_correct', 'all_rendered_centers_under_6_mm',
                'wrong_to_right', 'right_to_wrong', 'initially_wrong', 'initially_right',
                'tracking_opportunities', 'tracking_missing', 'echoes', 'echo_negative_log_likelihood',
            )}
            summary[arm]['modes'][mode] = {
                **totals, 'scheduled': len(arms),
                'mean_echo_nll': _ratio(totals['echo_negative_log_likelihood'], totals['echoes']),
                'visible_identity_and_tracking': sum(row['request_visible'] and row['all_echo_identities_correct']
                                                     and row['all_rendered_centers_under_6_mm'] for row in rows),
                'wrong_to_right_rate': _ratio(totals['wrong_to_right'], totals['initially_wrong']),
                'right_to_wrong_rate': _ratio(totals['right_to_wrong'], totals['initially_right']),
                'certificates': {name: {**calibrators[arm, mode][name].audit(audit[arm, mode]),
                                        'valid_submitted_segments': sum(
                                            row['certificates'][name]['valid_submitted_segment'] for row in rows),
                                        'first_verifier_blockers': dict(Counter(
                                            row['certificates'][name]['first_verifier_blocker'] for row in rows))}
                                 for name in _CERTIFIERS},
            }
    return summary


def _compare(evaluated, candidate, control, bootstrap):
    def rows(key):
        arm, mode = key
        return [tape['arms'][arm]['modes'][mode] for tape in evaluated]

    comparisons = {}
    left, right = rows(candidate), rows(control)
    for certificate in _CERTIFIERS:
        a, b = (np.asarray([row['certificates'][certificate]['valid_submitted_segment'] for row in arm], dtype=bool)
                for arm in (left, right))
        diff = a.astype(int) - b
        comparisons[certificate] = {
            **_mcnemar(a, b), 'net': int(diff.sum()), 'delta_pp': 100. * float(diff.mean()),
            'paired_bootstrap_95_percent_pp': (100. * np.quantile(diff[bootstrap].mean(axis=1), [.025, .975])).tolist(),
        }
    return comparisons


def _provenance():
    directory = Path(__file__).resolve().parent
    names = ('dev_material_recheck.py', 'cutoff_reassociation.py', 'factorized_certificate.py', 'harmonic_pullback.py')
    return {**_source_sha256(), **{f'reader/{name}': _sha256(directory / name) for name in names}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=visible._CHECKPOINT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='small separate seed roots, for integration only')
    args = parser.parse_args(argv)
    if HOLDOUT_ENV in os.environ:
        parser.error(f'unset {HOLDOUT_ENV} before any training-source development')
    if args.out.exists() or args.out.is_symlink():
        parser.error(f'would overwrite an existing artifact: {args.out}')
    if not args.checkpoint.is_file() or _sha256(args.checkpoint) != _CHECKPOINT_SHA:
        parser.error('provide the sealed LOAO_OPEN3D schema-6 checkpoint')
    bank = TrainingAnatomyBank.load(source_ids=_SOURCES)
    sim = DynamicScanSimulator(bank, LOAO_OPEN3D)
    population = _station_population(sim, _SOURCES, STATION_IDS)
    scorer, _, provenance = _load(argparse.Namespace(checkpoint=args.checkpoint, split='LOAO_OPEN3D'),
                                  LOAO_OPEN3D, population)
    reader = Full_AGPS_Reader(build_split_prior(bank, LOAO_OPEN3D), sim.kinematics, scorer=scorer,
                              **provenance['filter_parameters'])
    pullback = HarmonicPullback(sim.kinematics)
    windows = {source: visible.RawStationWindows.from_source(bank.source(source), sim._graph(source))
               for source in _SOURCES}
    design = _SMOKE if args.smoke else _DESIGN
    schedules = _schedules(population, provenance, design)
    print('Fitting identity residuals', flush=True)
    models, fit_echoes = _fit(sim, reader, pullback, schedules['fit'])
    print('Calibrating each action and readout', flush=True)
    certifiers = _calibrate(sim, reader, pullback, models, schedules['calibration'], scorer)
    print('Replaying independent training-source audit tapes', flush=True)
    evaluated, audited = _evaluate(sim, reader, pullback, models, certifiers, windows, schedules['dev'])
    summary = _summarize(evaluated, audited, certifiers)
    bootstrap = np.random.default_rng(6143204).integers(len(evaluated), size=(2000, len(evaluated)))
    contrasts = {
        f'active_vs_{control}/{mode}': _compare(evaluated, ('active_recheck', mode), (control, mode), bootstrap)
        for mode in _MODES for control in ('direct_continue', 'time_matched_reshoot')
    }
    for arm in RECHECK_ARMS:
        for mode in _MODES[1:]:
            contrasts[f'{arm}/{mode}_vs_online'] = _compare(evaluated, (arm, mode), (arm, 'online'), bootstrap)
    for control in ('xyz_raw', 'xyz_ipe', 'harmonic_raw', 'reassociated'):
        contrasts[f'active_recheck/harmonic_ipe_vs_{control}'] = _compare(
            evaluated, ('active_recheck', 'harmonic_ipe'), ('active_recheck', control), bootstrap)
    primary = contrasts['active_vs_time_matched_reshoot/retained_paths']['coupled']
    report = {
        'scope': 'Step 3R unpromoted training-source experiment on the original four submitted frames',
        'smoke': args.smoke, 'gate_3': 'FIX_AND_REVERIFY', 'step_4': 'HOLD',
        'next_confirmation_candidate': bool(not args.smoke and primary['net'] > 0),
        'checkpoint_sha256': _CHECKPOINT_SHA, 'source_sha256': _provenance(),
        'population': dict(population), 'cohort_roots_and_counts': design,
        'schedules': {cohort: [asdict(tape) for tape in tapes] for cohort, tapes in schedules.items()},
        'geometry_scope': pullback.scope, 'fit_echoes_across_paired_arms': fit_echoes,
        'identity_residual_weights': {mode: model.weights.tolist() for mode, model in models.items()},
        'commit_s': _COMMIT_SECONDS, 'submitted_prefix_frames': RECHECK_PREFIX_FRAMES,
        'original_image_tolerance_mm': TOLERANCE_MM, 'whole_prefix_world_error_strictly_under_mm': _TRACK_MM,
        'missing_centers_stay_in_denominator': True, 'summary': summary, 'paired': contrasts, 'tapes': evaluated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write('\n')
    print(f'Wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()

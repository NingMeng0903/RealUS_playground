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
from .fixed_interval_reassociation import fixed_interval_at_cutoff
from .harmonic_pullback import HarmonicPullback
from .selective_certificate import default_public_gate_family, fit_selective_certifier
from .split_prior import (
    DynamicScanSimulator, RECHECK_ARMS, RECHECK_FRAMES, RECHECK_PREFIX_FRAMES, build_split_prior,
)
from .station_classifier import STATION_IDS, _echo_label, fit_segment_certifier, make_segment_record


_CHECKPOINT_SHA = '88fbd7f90b358788ef8a77bd50a6521dba3697e5635265777e16a0742836dc21'
_SOURCES = LOAO_OPEN3D.train_source_ids
_DESIGN = {'fit': (6143201, 120), 'calibration': (6143202, 200), 'dev': (6143203, 120)}
_SMOKE = {'fit': (6143211, 3), 'calibration': (6143212, 10), 'dev': (6143213, 4)}
_REPAIR = {'fit': (6143301, 48), 'calibration': (6143302, 90), 'dev': (6143303, 60)}
_REPAIR_SMOKE = {'fit': (6143311, 3), 'calibration': (6143312, 10), 'dev': (6143313, 4)}
_LEGACY_RESIDUALS = tuple(mode for mode in RESIDUAL_MODES if not mode.startswith('material'))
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
    if design in (_REPAIR, _REPAIR_SMOKE):
        past.update(tape.seed for prior in (_DESIGN, _SMOKE) for seed, count in prior.values()
                    for tape in _iid_tapes(seed, 'conformal_calibration', population, count))
    seeds = [tape.seed for schedule in schedules.values() for tape in schedule]
    if len(set(seeds)) != len(seeds) or past.intersection(seeds):
        raise ValueError('fit/calibration/audit cohorts collide with one another or prior tapes')
    return schedules


def _public(frame):
    return frame.obs, frame.probe_pose, frame.f_contact, frame.q_hat, frame.Sigma_q, frame.dt


def _paired_episodes(sim, tape, *, repair=False):
    episodes = {arm: sim.episode(tape.source_id, tape.seed, station_id=tape.station_id,
                                 benchmark='retroactive', frames=RECHECK_FRAMES, recheck=arm,
                                 recheck_protocol='matched_pressure' if repair else None) for arm in RECHECK_ARMS}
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
    if repair:
        active = episodes['active_recheck'].provenance
        static = episodes['time_matched_reshoot'].provenance
        direct = episodes['direct_continue'].provenance
        same = ('recheck_force_N', 'recheck_dwell_s', 'recheck_pulse_ordinal')
        if (any(active[key] != static[key] for key in same)
                or active['recheck_dwell_s'][RECHECK_PREFIX_FRAMES] != 0.
                or any(direct['recheck_dwell_s'][RECHECK_PREFIX_FRAMES:])):
            raise ValueError('unmatched pressure or usable dwell in repaired acquisition')
    return episodes, prefix_hashes.pop()


def _read(reader, episode, pullback, *, repair=False):
    inputs = tuple(map(_public, episode.frames))
    prefix = RECHECK_PREFIX_FRAMES
    reader.reset()
    start = perf_counter()
    snapshots = tuple(reader.step(*frame) for frame in inputs)
    online_ms = 1000. * (perf_counter() - start)
    history = tuple(reader._history)
    start = perf_counter()
    retained = reader.relabel_history()[:prefix]
    retained_ms = 1000. * (perf_counter() - start)
    start = perf_counter()
    reassociated = reassociate_at_cutoff(reader, inputs[:prefix], history[:prefix], inputs[prefix:], pullback)
    reassociation_ms = 1000. * (perf_counter() - start)
    elapsed = {'online_total_ms': online_ms, 'retained_history_ms': retained_ms,
               'reassociation_with_harmonic_features_ms': reassociation_ms}
    estimates = {'online': snapshots[:prefix], 'retained_paths': retained,
                 'reassociated': [x.estimate for x in reassociated]}
    fresh = reassociated
    if repair:
        start = perf_counter()
        fresh = fixed_interval_at_cutoff(reader, inputs, history, pullback)
        elapsed['fixed_interval_ms'] = 1000. * (perf_counter() - start)
        estimates['fixed_interval'] = [x.estimate for x in fresh]
    return estimates, fresh, elapsed


def _masks(frame):
    return np.asarray([_echo_label(roles) for roles in frame.echo_targets], dtype=np.intp)


def _fit(sim, reader, pullback, tapes, *, repair):
    training = []
    for tape in tapes:
        episodes, _ = _paired_episodes(sim, tape, repair=repair)
        for episode in episodes.values():
            _, posterior, _ = _read(reader, episode, pullback, repair=repair)
            # Supervision is attached only after the public cutoff readout.
            training.extend((frame, _masks(target)) for frame, target in zip(
                posterior, episode.frames[:RECHECK_PREFIX_FRAMES], strict=True))
    modes = RESIDUAL_MODES if repair else _LEGACY_RESIDUALS
    return {mode: IdentityResidual.fit(mode, training) for mode in modes}, sum(
        len(truth) for _, truth in training)


def _mode_estimates(reader, episode, pullback, models, *, repair):
    estimates, fresh, elapsed = _read(reader, episode, pullback, repair=repair)
    estimates.update({mode: [model.apply(x) for x in fresh] for mode, model in models.items()})
    return estimates, fresh, elapsed


def _calibrate(sim, reader, pullback, models, windows, tapes, scorer, *, repair, modes):
    records = {(arm, mode): [] for arm in RECHECK_ARMS for mode in modes}
    grades = {key: [] for key in records}
    for tape in tapes:
        episodes, _ = _paired_episodes(sim, tape, repair=repair)
        for arm, episode in episodes.items():
            estimates, _, _ = _mode_estimates(reader, episode, pullback, models, repair=repair)
            prefix = episode.frames[:RECHECK_PREFIX_FRAMES]
            if repair:
                labels = [visible.label_frame(frame.supervision, windows[tape.source_id]) for frame in prefix]
            for mode, result in estimates.items():
                records[arm, mode].append(make_segment_record(tape.source_id, tape.episode_id, prefix, result))
                if repair:
                    grades[arm, mode].append(_measure(prefix, labels, result, estimates['online'], tape.station_id))
    calibrators = {key: {
        'coupled': fit_segment_certifier(rows, LOAO_OPEN3D, alpha=ALPHA, tolerance_mm=TOLERANCE_MM, scorer=scorer),
        'factorized': fit_factorized_certifier(rows, LOAO_OPEN3D, tolerance_mm=TOLERANCE_MM, scorer=scorer),
    } for key, rows in records.items()}
    if repair:
        gates = default_public_gate_family(image_bound_mm=TOLERANCE_MM)
        for key, rows in records.items():
            calibrators[key]['selective'] = fit_selective_certifier(
                rows, gates, alpha=ALPHA,
                identity_correct=np.array([r['request_visible'] and r['all_echo_identities_correct']
                                           for r in grades[key]]),
                world_strict_ok=np.array([r['all_rendered_centers_under_6_mm'] for r in grades[key]]))
    return calibrators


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


def _certificate_outcome(name, cert, record, row):
    qualifies = row['request_visible'] and row['all_echo_identities_correct'] and row['all_rendered_centers_under_6_mm']
    if name == 'selective':
        outcome = cert.audit(record, identity_correct=row['request_visible'] and row['all_echo_identities_correct'],
                             world_strict_ok=row['all_rendered_centers_under_6_mm'])
        accepted = outcome['eligible']
        reason = 'accepted' if accepted else ('no_calibrated_risk_gate' if cert.selected_gate is None else 'public_gate')
        return {'accepted': accepted, 'miscovered': None, 'false_certificate': outcome['violation'],
                'first_verifier_blocker': reason, 'valid_submitted_segment': bool(accepted and qualifies)}
    miscovered, false, accepted = map(bool, cert.outcomes([record])[0])
    return {'accepted': accepted, 'miscovered': miscovered, 'false_certificate': false,
            'first_verifier_blocker': visible._certificate_reason(cert.predict_set(record.prediction), cert.tolerance_mm),
            'valid_submitted_segment': bool(accepted and not (miscovered or false) and qualifies)}


def _evaluate(sim, reader, pullback, models, calibrators, windows, tapes, *, repair, modes):
    evaluated = []
    audit = {(arm, mode): [] for arm in RECHECK_ARMS for mode in modes}
    for tape in tapes:
        episodes, prefix_hash = _paired_episodes(sim, tape, repair=repair)
        arms = {}
        for arm, episode in episodes.items():
            estimates, fresh, elapsed = _mode_estimates(reader, episode, pullback, models, repair=repair)
            prefix = episode.frames[:RECHECK_PREFIX_FRAMES]
            labels = [visible.label_frame(frame.supervision, windows[tape.source_id]) for frame in prefix]
            readouts = {}
            for mode, result in estimates.items():
                row = _measure(prefix, labels, result, estimates['online'], tape.station_id)
                record = make_segment_record(tape.source_id, tape.episode_id, prefix, result)
                audit[arm, mode].append(record)
                certificates = {name: _certificate_outcome(name, cert, record, row)
                                for name, cert in calibrators[arm, mode].items()}
                readouts[mode] = {**row, 'certificates': certificates}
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
                'modes': readouts,
            }
            if repair:
                arms[arm].update(continuous_material_pair_support=sum(int(f.material_valid.sum()) for f in fresh),
                                 xyz_fallback_pairs=sum(int(f.xyz_pair_valid.sum()) for f in fresh))
        evaluated.append({**asdict(tape), 'common_prefix_sha256': prefix_hash, 'arms': arms})
    return evaluated, audit


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _certificate_summary(name, cert, records, rows):
    results = [row['certificates'][name] for row in rows]
    if name == 'selective':
        accepted = sum(x['accepted'] for x in results)
        failures = sum(x['false_certificate'] for x in results)
        details = {'certified_segments': accepted, 'violations': failures,
                   'observed_violation_rate': _ratio(failures, accepted),
                   'selected_gate': None if cert.selected_gate is None else asdict(cert.selected_gate),
                   'family': [asdict(gate) for gate in cert.gates], 'decision': cert.decision.as_dict()}
    else:
        details = cert.audit(records)
    return {**details, 'valid_submitted_segments': sum(x['valid_submitted_segment'] for x in results),
            'first_verifier_blockers': dict(Counter(x['first_verifier_blocker'] for x in results))}


def _summarize(evaluated, audit, calibrators, *, modes):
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
        for key in ('continuous_material_pair_support', 'xyz_fallback_pairs'):
            if key in arms[0]:
                summary[arm][key] = sum(row[key] for row in arms)
        for mode in modes:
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
                'certificates': {name: _certificate_summary(name, cert, audit[arm, mode], rows)
                                 for name, cert in calibrators[arm, mode].items()},
            }
    return summary


def _compare(evaluated, candidate, control, bootstrap):
    def rows(key):
        arm, mode = key
        return [tape['arms'][arm]['modes'][mode] for tape in evaluated]

    comparisons = {}
    left, right = rows(candidate), rows(control)
    for certificate in left[0]['certificates']:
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
    names = ('dev_material_recheck.py', 'cutoff_reassociation.py', 'factorized_certificate.py', 'harmonic_pullback.py',
             'fixed_interval_reassociation.py', 'selective_certificate.py')
    return {**_source_sha256(), **{f'reader/{name}': _sha256(directory / name) for name in names}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=visible._CHECKPOINT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='small separate seed roots, for integration only')
    parser.add_argument('--repair', action='store_true', help='matched pressure/dwell, bidirectional reader and risk gates')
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
    design = (_REPAIR_SMOKE if args.smoke else _REPAIR) if args.repair else (_SMOKE if args.smoke else _DESIGN)
    schedules = _schedules(population, provenance, design)
    print('Fitting identity residuals', flush=True)
    models, fit_echoes = _fit(sim, reader, pullback, schedules['fit'], repair=args.repair)
    modes = ('online', 'retained_paths', 'reassociated', *(('fixed_interval',) if args.repair else ()), *models)
    print('Calibrating each action and readout', flush=True)
    certifiers = _calibrate(sim, reader, pullback, models, windows, schedules['calibration'], scorer,
                            repair=args.repair, modes=modes)
    print('Replaying independent training-source audit tapes', flush=True)
    evaluated, audited = _evaluate(sim, reader, pullback, models, certifiers, windows, schedules['dev'],
                                   repair=args.repair, modes=modes)
    summary = _summarize(evaluated, audited, certifiers, modes=modes)
    bootstrap = np.random.default_rng(6143204).integers(len(evaluated), size=(2000, len(evaluated)))
    contrasts = {
        f'active_vs_{control}/{mode}': _compare(evaluated, ('active_recheck', mode), (control, mode), bootstrap)
        for mode in modes for control in ('direct_continue', 'time_matched_reshoot')
    }
    for arm in RECHECK_ARMS:
        for mode in modes[1:]:
            contrasts[f'{arm}/{mode}_vs_online'] = _compare(evaluated, (arm, mode), (arm, 'online'), bootstrap)
    for control in ('xyz_raw', 'xyz_ipe', 'harmonic_raw', 'reassociated'):
        contrasts[f'active_recheck/harmonic_ipe_vs_{control}'] = _compare(
            evaluated, ('active_recheck', 'harmonic_ipe'), ('active_recheck', control), bootstrap)
    if args.repair:
        for comparison in ('xyz_ipe', 'harmonic_ipe', 'material_raw', 'fixed_interval'):
            contrasts[f'active_recheck/material_ipe_vs_{comparison}'] = _compare(
                evaluated, ('active_recheck', 'material_ipe'), ('active_recheck', comparison), bootstrap)
        primary = contrasts['active_vs_time_matched_reshoot/material_ipe']['selective']
    else:
        primary = contrasts['active_vs_time_matched_reshoot/retained_paths']['coupled']
    report = {
        'scope': 'Step 3R unpromoted training-source experiment on the original four submitted frames',
        'smoke': args.smoke, 'repair': args.repair, 'gate_3': 'FIX_AND_REVERIFY', 'step_4': 'HOLD',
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
    payload = json.dumps(report, allow_nan=False, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')
    print(f'Wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()

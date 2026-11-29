"""Fit, recalibrate, gate and freeze the unified reader on independent parents."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .reader import ACTIONS, DEFAULT_CORRELATION, FORMAT, UnifiedReader, digest, load_frozen_reader
from .reader_data import ReaderData, examples_for_geometry
from .reader_eval import (
    COVERAGE_FLOOR, RISK_CEILING, assess_stratum, batches, calibration_temperature,
    collect, cue_assignment, dispatched, fit_stratum, interval, old_audit, paired, passes_stratum,
    select_tune_checkpoint, tune_endpoint_metrics,
)
from .reader_objective import LOSS_WEIGHTS, training_loss
from .reader_panel import export_panel, make_panel, readout_scores

TASKS = ('full', 'cued')
# Pre-registered material-IPE release cells.  ``0`` is blind and ``1`` is an
# acquired cue.  Both held-deformation conditions are required in full blind,
# full cue, and local blind; both local cells are reported, with local cue as
# the diagnostic-only cell.
MATERIAL_RELEASE_CELLS = frozenset(('full:0', 'full:1', 'cued:0'))
MATERIAL_RELEASE_CONDITIONS = frozenset(('held_deformation', 'held_deformation_with_structural_drop'))
HERE = Path(__file__).resolve().parents[1]
CORRELATION_GRID = (
    (.98, .16, .80, .52, .83),
    DEFAULT_CORRELATION,
    (1., .43, .94, .74, .95),
    (1., .62, .97, .87, .98),
)


def json_read(path):
    return json.loads(Path(path).read_text())


def _json_default(value):
    """Convert NumPy scalar diagnostics without weakening JSON validation."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def json_write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                              default=_json_default) + '\n')
    tmp.replace(path)


def check_capture(args, task, public, private, partition):
    from .capture import development_partitions

    public, private = public.resolve(), private.resolve()
    capture = json_read(public.parent / 'capture.json')
    planned = development_partitions(args.split_manifest)
    split = json_read(args.split_manifest)
    spec = capture['archives'][task]
    if (capture.get('format') != 'unified_paired_ct_capture_v1'
            or capture.get('partition') != partition
            or capture.get('partition_parents') != planned
            or capture.get('parents') != planned[partition]
            or capture.get('split_manifest_sha256') != digest(args.split_manifest)
            or capture.get('ct_archive_sha256') != split['geometry_sha256']
            or public != public.parent / spec.get('public_file', f'capture_{task}.npz')
            or private != public.parent / spec.get('private_file', f'capture_{task}_private.npz')
            or digest(public) != spec['public_sha256'] or digest(private) != spec['private_sha256']):
        raise PermissionError(f'{task} archive was not sealed for approved reader partition {partition}')
    return planned[partition], int(spec['rows'])


def data_list(args, qualifier, *, partition=None, optional=False, feedback=None):
    paths = []
    for task in TASKS:
        public = getattr(args, f'{task}_{qualifier}', None)
        private = getattr(args, f'{task}_{qualifier}_private', None)
        if public is not None:
            private = private or public.with_name(public.stem + '_private.npz')
            if partition is not None:
                expected, rows = check_capture(args, task, public, private, partition)
            else:
                if feedback is None:
                    raise PermissionError('Dynamic reader feedback requires Stage 2 authorization')
                base, manifest = feedback
                spec = manifest['artifacts'][task]
                if (public.resolve() != base / f'{task}.npz'
                        or private.resolve() != base / f'{task}_private.npz'
                        or digest(public) != spec['public'] or digest(private) != spec['private']):
                    raise PermissionError(f'{task} weights would use unverified Stage 3 feedback')
                expected, rows = None, int(spec['rows'])
            paths.append((task, public, private, expected, rows))
        elif private is not None:
            raise ValueError(f'{task} {qualifier} needs the matching public archive')
        elif not optional:
            raise ValueError(f'Missing independent {task} {qualifier} public archive')
    sources = []
    for task, public, private, expected, rows in paths:
        data = ReaderData.load(public, task, private, active=args.active)
        if len(data.episode_ids) != rows or (expected is not None and np.unique(data.parents).tolist() != expected):
            raise PermissionError(f'{task} contents disagree with the sealed reader manifest')
        if qualifier == 'extra' and int((data.feedback_partner >= 0).sum()) != feedback[1]['artifacts'][task]['paired_actions']:
            raise PermissionError(f'{task} dynamic feedback pair count differs from the executed ledger')
        sources.append(data)
    return sources


def authorize_feedback(args):
    if not (args.teacher_gate and args.feedback_manifest and args.resume):
        raise PermissionError('Stage 3 needs the passing Stage 2 gate, its feedback manifest and Stage 1 weights')
    resume = args.resume if args.resume.is_dir() else args.resume.parent
    reference = args.stage1_reader or resume
    base = load_frozen_reader(reference, device='cpu')
    if base.manifest['stage'] != 1:
        raise PermissionError('Stage 3 needs the originally frozen Stage 1 reader')
    if args.materials == 'on' and resume.resolve() != reference.resolve():
        raise PermissionError('Stage 3 primary weights must start from the exact Stage 1 reader')
    teacher_directory = args.teacher_gate.parent
    authorization = json_read(args.teacher_gate)
    teacher_identity = {
        'teacher': digest(teacher_directory / 'teacher.pt'),
        'mpc': digest(teacher_directory / 'belief_mpc.pt'),
        'reader': base.fingerprint,
    }
    feedback = json_read(args.feedback_manifest)
    if (authorization.get('stage') != 2 or not authorization.get('passed')
            or authorization.get('artifacts') != teacher_identity
            or feedback.get('stage') != 3 or feedback.get('source') != 'executed_teacher_closed_loop'
            or feedback.get('reader') != base.fingerprint or feedback.get('teacher') != teacher_identity['teacher']
            or feedback.get('teacher_gate') != digest(args.teacher_gate)
            or set(feedback.get('artifacts', {})) != set(TASKS)):
        raise PermissionError('Stage 3 feedback must link the passed teacher, its MPC and the frozen Stage 1 reader')
    return (args.feedback_manifest.parent.resolve(), feedback), {
        'teacher_gate_sha256': digest(args.teacher_gate),
        'feedback_manifest_sha256': digest(args.feedback_manifest),
        'stage1_reader': base.fingerprint,
        'stage1_gate_sha256': base.manifest['sha256']['gate.json'],
    }


def check_parents(a, b, names):
    one = {q for source in a for q in source['parents']}
    two = {q for source in b for q in source['parents']}
    overlap = sorted(one & two)
    if overlap:
        raise ValueError(f'Must split {names[0]} and {names[1]} by parent, overlap {overlap}')


def provenance(sources):
    return [source.provenance for source in sources]


def by_task(sources, task):
    return next(source for source in sources if source.task == task)


def checkpoint_load(path, device):
    value = torch.load(path, map_location=device, weights_only=True)
    if value.get('format') != FORMAT:
        raise ValueError('Wrong reader checkpoint format')
    model = UnifiedReader(**value['config']).to(device)
    model.load_state_dict(value['state_dict'])
    return model, value


def checkpoint_save(path, model, epoch, stage):
    torch.save(dict(format=FORMAT, config=model.config, state_dict=model.state_dict(), epoch=epoch, stage=stage), path)


@torch.inference_mode()
def tune_epoch(model, sources, batch, device):
    result = {}
    for data in sources:
        # Keep this round on the shared complete history set.  In particular,
        # tune_endpoint_metrics needs ``repeat_order`` in addition to the
        # before/review/active histories used by the older diagnostics.
        output = collect(model, data, DEFAULT_CORRELATION, True, batch, device)
        final = output['active_order']
        truth = final['row_correct']
        seen = final['visible'] & final['cue_eligible'][:, None, None]
        request = final['request']
        offered = cue_assignment(data)
        strata = {}
        for cue in (0, 1):
            # A missing offered cue is not a genuine blind observation.  Keep
            # it out of the blind/cued fit while retaining it in the endpoint
            # cell denominator and diagnostics.
            selection = (~offered) if cue == 0 else (offered & final['cue_used'])
            selection = np.asarray(selection, bool)
            strata[str(cue)] = old_audit(data, output, selection)
        endpoint = tune_endpoint_metrics(data, output)
        result[data.task] = dict(
            nll=float(final['row_nll'][seen].mean()) if seen.any() else 10.,
            row_accuracy=float(truth[seen].mean()) if seen.any() else None,
            candidate_pair_accuracy=(
                float(final['correct'][request & final['cue_eligible'][:, None, None]].mean())
                if (request & final['cue_eligible'][:, None, None]).any() else None
            ),
            old_address=old_audit(data, output, np.ones(len(data.episode_ids), bool)),
            realized_cue_breakdown=strata,
            junction_requested=int(request[..., 1].sum()),
            endpoint_metrics=endpoint,
        )
    return result


def fit(args):
    supplied_extra = any(getattr(args, f'{task}_extra') for task in TASKS)
    if bool(args.resume) != supplied_extra:
        raise ValueError('Stage 3 requires both a Stage 1 resume artifact and realized feedback archives')
    feedback, feedback_authorization = authorize_feedback(args) if supplied_extra else (None, None)
    primary = data_list(args, 'train', partition='fit')
    tuning = data_list(args, 'tune', partition='tune')
    extras = data_list(args, 'extra', optional=True, feedback=feedback)
    base_sources, tune_sources, extra_sources = provenance(primary), provenance(tuning), provenance(extras)
    check_parents(base_sources + extra_sources, tune_sources, ('training', 'tuning'))
    if extras and any(source['matched_feedback_pairs'] == 0 for source in extra_sources):
        raise ValueError('Every Stage 3 feedback archive needs a realized equal-duration active/repeat pair')
    if extras and {source.task for source in extras} != set(TASKS):
        raise ValueError('Stage 3 needs realized feedback from both tasks')
    if extras:
        allowed = {parent for source in base_sources for parent in source['parents']}
        if any(not set(source['parents']) <= allowed for source in extra_sources):
            raise ValueError('Stage 3 feedback parents must belong to the Stage 1 fitting population')
        base_ids = {int(x) for source in primary for x in source.episode_ids}
        if any(base_ids.intersection(map(int, source.episode_ids)) for source in extras):
            raise ValueError('Stage 3 feedback should contain fresh episodes')

    if (args.epochs < 1 or args.batch < 1 or args.panel_cases < 2 or args.panel_rows < 2
            or args.geometry_rows < 2 or args.lr <= 0. or not 0. <= args.cue_end <= args.cue_start <= 1.):
        raise ValueError('Invalid reader training, cue or visualization setting')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(args.cpu_threads)
    out = args.out
    init_hash = None
    stage = 1
    if args.resume:
        artifact = args.resume if args.resume.is_dir() else args.resume.parent
        if args.materials == 'on':
            previous = load_frozen_reader(artifact, device=args.device)
            model, value = checkpoint_load(artifact / 'weights.pt', args.device)
            init_hash = previous.fingerprint
            previous_fit = json_read(artifact / 'fit.json')
        else:
            # A preregistered no-IPE control is expected to lack the material gate.
            model, value = checkpoint_load(artifact / 'weights.pt', args.device)
            previous_fit = json_read(artifact / 'fit.json')
            init_hash = digest(artifact / 'weights.pt')
        if value['stage'] != 1 or model.config['materials'] != (args.materials == 'on'):
            raise ValueError('Only one Stage 3 update from the matching Stage 1 configuration is supported')
        def records(entries):
            return {(x['task'], x['public_sha256'], x['private_sha256']) for x in entries}
        if records(previous_fit['train_sources']) != records(base_sources):
            raise ValueError('Stage 3 must retain the same base training bank')
        stage = 3
    else:
        model = UnifiedReader(width=args.width, materials=args.materials == 'on').to(args.device)
    out.mkdir(exist_ok=False, parents=True)
    (out / 'panels').mkdir()
    (out / 'epochs').mkdir()
    model_materials = model.config['materials']
    for source in tuning:
        source.prepare(model_materials)
    for source in primary + extras:
        source.prepare(model_materials)
        source.geodesic_samples = examples_for_geometry(source, max_rows=args.geometry_rows, seed=args.seed)
    train_panel = make_panel(primary, args.panel_cases, args.panel_rows, args.seed + 213)
    calibration_fit_panel = make_panel(tuning, args.panel_cases, args.panel_rows, args.seed + 213)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.008)
    histories = []
    recipe = dict(seed=args.seed, epochs=args.epochs, batch=args.batch, lr=args.lr, width=model.config['width'],
                  geometry_rows=args.geometry_rows, cue_start=args.cue_start, cue_end=args.cue_end,
                  active=args.active, loss_weights=LOSS_WEIGHTS, default_correlation=list(DEFAULT_CORRELATION))
    for epoch in range(args.epochs + 1):
        loss = {}
        if epoch:
            model.train()
            phase = (epoch - 1) / max(args.epochs - 1, 1)
            cue_probability = args.cue_start + phase * (args.cue_end - args.cue_start)
            logged = []
            jobs = [
                (source, ids)
                for source in primary + extras
                for ids in batches(rng.permutation(len(source.episode_ids)), args.batch)
            ]
            for index in rng.permutation(len(jobs)):
                source, ids = jobs[index]
                cue_mask = torch.as_tensor(rng.random(len(ids)) < cue_probability, device=args.device)
                optimizer.zero_grad(set_to_none=True)
                value, terms = training_loss(model, source, ids, args.device, cue_mask, DEFAULT_CORRELATION)
                if not torch.isfinite(value):
                    raise FloatingPointError(f'Nonfinite reader loss at epoch {epoch} for {source.paths[0]}')
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                logged.append(dict(total=float(value.detach()), **terms))
            loss = {key: float(np.mean([case[key] for case in logged])) for key in logged[0]}
            loss['cue_probability'] = float(cue_probability)
        checkpoint = out / 'epochs' / f'reader_epoch_{epoch:04d}.pt'
        checkpoint_save(checkpoint, model, epoch, stage)
        train_projection = export_panel(model, train_panel, epoch, 'fit', checkpoint, out / 'panels',
                                        DEFAULT_CORRELATION, args.batch, args.device)
        tune_projection = export_panel(model, calibration_fit_panel, epoch, 'tune', checkpoint, out / 'panels',
                                       DEFAULT_CORRELATION, args.batch, args.device)
        latent = readout_scores(train_projection, tune_projection)
        evaluation = tune_epoch(model, tuning, args.batch, args.device)
        objective = float(np.mean([v['nll'] for v in evaluation.values()]))
        history = dict(epoch=epoch, train=loss, tune=evaluation, latent=latent, checkpoint_sha256=digest(checkpoint))
        histories.append(history)
        json_write(out / 'learning_curves.json', histories)
        print(f'Reader stage {stage} epoch {epoch:03d} tune NLL {objective:.4f}', flush=True)
    # Epoch zero is an initialization diagnostic, not a candidate checkpoint.
    # All selection inputs below are tune-only endpoint reports; calibration,
    # stress, and held reader-gate archives are not read until later stages.
    selection = select_tune_checkpoint(histories[1:] or histories)
    candidate_epochs = {int(row['epoch']) for row in selection['candidates']}
    for history in histories:
        if history['epoch'] in candidate_epochs:
            candidate = next(row for row in selection['candidates'] if row['epoch'] == history['epoch'])
            history['checkpoint_selection'] = {
                'macro': candidate['macro'], 'missing': candidate['missing'],
                'components': candidate['selection_components'],
                'joint_score': candidate['joint_score'],
            }
    winner_epoch = int(selection['winner_epoch'])
    winner_path = out / 'epochs' / f'reader_epoch_{winner_epoch:04d}.pt'
    shutil.copyfile(winner_path, out / 'weights.pt')
    winner = next(row for row in selection['candidates'] if row['epoch'] == winner_epoch)
    recipe['checkpoint_selection'] = {
        'rule': selection['rule'], 'metrics': selection['metrics'],
        'macro': 'equal weight for each task-by-assigned-cue cell with cases',
        'rank': 'average rank across tune epochs; higher verified review gain, pair accuracy, route support and coverage, then lower NLL',
        'tie_break': 'joint score, component ranks in listed metric order, earliest epoch',
    }
    json_write(out / 'learning_curves.json', histories)
    fit_info = dict(
        format=FORMAT, stage=stage, config=model.config, recipe=recipe, resume_identity=init_hash,
        split_manifest_sha256=digest(args.split_manifest), feedback_authorization=feedback_authorization,
        train_sources=base_sources, tune_sources=tune_sources, extra_sources=extra_sources,
        weights_sha256=digest(out / 'weights.pt'), best_epoch=winner_epoch,
        best_tune_nll=winner['macro']['nll'], checkpoint_selection=selection,
        panels=dict(fit=str(train_projection['sample_sha256']), tune=str(tune_projection['sample_sha256'])),
    )
    json_write(out / 'fit.json', fit_info)


def calibrate(args):
    if (args.out / 'calibration.json').exists():
        raise FileExistsError('Reader already has a sealed calibration in this run')
    info = json_read(args.out / 'fit.json')
    if args.active != info['recipe']['active']:
        raise ValueError('Calibration active schedule differs from the sealed training protocol')
    model, _ = checkpoint_load(args.out / 'weights.pt', args.device)
    weight_hash = digest(args.out / 'weights.pt')
    if info['weights_sha256'] != weight_hash:
        raise ValueError('Reader checkpoint changed since fit')
    if info['split_manifest_sha256'] != digest(args.split_manifest):
        raise ValueError('Calibration must retain the Stage 1/3 parent allocation')
    phase = 'calibration_stage3' if info['stage'] == 3 else 'calibration'
    sources = data_list(args, 'public', partition=phase)
    domains = provenance(sources)
    for keys in ('train_sources', 'tune_sources', 'extra_sources'):
        check_parents(info[keys], domains, (keys, 'calibration'))
    correlation, grid = calibration_temperature(model, sources, CORRELATION_GRID, args.batch, args.device)
    strata = {}
    for task in TASKS:
        data = by_task(sources, task)
        off = collect(model, data, correlation, False, args.batch, args.device, histories=('active_order',))['active_order']
        on = collect(model, data, correlation, True, args.batch, args.device, histories=('active_order',))['active_order']
        offered = cue_assignment(data)
        # Only explicitly unoffered cases tune the blind rule.  Offered cues
        # must be acquired to tune the cued rule; offered-but-missing cases
        # remain in later gate denominators but are not reclassified as blind.
        strata[f'{task}:0'] = fit_stratum(off, data, ~offered)
        strata[f'{task}:1'] = fit_stratum(on, data, offered & on['cue_used'])
    result = dict(
        format=FORMAT, stage=info['stage'], weights_sha256=weight_hash, fit_sha256=digest(args.out / 'fit.json'),
        sources=domains, correlation=correlation, correlation_fit=grid, strata=strata,
        coverage_floor=COVERAGE_FLOOR, risk_ceiling=RISK_CEILING,
    )
    json_write(args.out / 'calibration.json', result)


def validate_control(primary, baseline):
    if (not primary['config']['materials'] or baseline['config']['materials']
            or primary['stage'] != baseline['stage']):
        raise ValueError('The formal IPE control must be trained at the same stage with materials disabled')
    config = lambda report: {key: value for key, value in report['config'].items() if key != 'materials'}
    if config(primary) != config(baseline) or primary['recipe'] != baseline['recipe']:
        raise ValueError('IPE/control recipe differs beyond material inputs')
    if (primary['split_manifest_sha256'] != baseline['split_manifest_sha256']
            or primary['feedback_authorization'] != baseline['feedback_authorization']):
        raise ValueError('IPE/control parent allocation or Stage 3 authorization differs')
    for group in ('train_sources', 'tune_sources', 'extra_sources'):
        for a, b in zip(primary[group], baseline[group], strict=True):
            if any(a[key] != b[key] for key in ('task', 'public_sha256', 'private_sha256')):
                raise ValueError(f'IPE/control {group} provenance differs')


def material_ablation(model, control, calibration, control_cal, sources, batch, device):
    correlations = {
        'materials': list(calibration['correlation']),
        'control': list(control_cal['correlation']),
    }
    result = {}
    for data in sources:
        offered = cue_assignment(data)
        parents = np.asarray(data.parents)
        if parents.shape != (len(data.episode_ids),):
            raise ValueError('Material comparison requires one parent ID per capture episode')
        for cue in (0, 1):
            fitted = collect(model, data, calibration['correlation'], bool(cue), batch, device,
                             histories=('active_order',))['active_order']
            baseline = collect(control, data, control_cal['correlation'], bool(cue), batch, device,
                               histories=('active_order',))['active_order']
            population = offered == bool(cue)
            if not np.array_equal(fitted['visible'], baseline['visible']):
                raise ValueError('Material comparison must use identical acquired addresses')
            if not np.array_equal(fitted['cue_offered'], baseline['cue_offered']):
                raise ValueError('Material comparison must use identical cue assignments')
            parent_identity = dict(
                equal=True, ids=np.unique(parents[population]).astype(int).tolist(),
            )
            condition = {}
            for name, selected in (
                ('held_deformation', population & data.stress & ~data.structural_drop),
                ('held_deformation_with_structural_drop', population & data.stress & data.structural_drop),
            ):
                active_rows = fitted['visible'] & baseline['visible']
                eligible_cases = fitted['cue_eligible'] & baseline['cue_eligible']
                selected_rows = active_rows[selected]
                baseline_correct = baseline['row_correct'] & eligible_cases[:, None, None]
                fitted_correct = fitted['row_correct'] & eligible_cases[:, None, None]
                material_better = paired(
                    baseline_correct[selected], fitted_correct[selected],
                    selected_rows, data.parents[selected],
                )
                interval95 = material_better['paired_parent_ci95']
                # Candidate witnesses are not the pairing identity for this
                # ablation.  Record equality only as a scoped diagnostic; the
                # paired comparison above remains on the acquired ``visible``
                # rows and must not be rejected when witnesses differ.
                candidate_address_equal = np.array_equal(
                    fitted['address'][selected], baseline['address'][selected],
                )
                cell = f'{data.task}:{cue}'
                required_for_release = (
                    cell in MATERIAL_RELEASE_CELLS
                    and name in MATERIAL_RELEASE_CONDITIONS
                )
                condition[name] = dict(
                    # ``visible`` is the acquired-address identity used for
                    # pairing.  The model may legitimately choose different
                    # candidate witness addresses after IPE; retain that
                    # fact as a diagnostic rather than invalidating the arm.
                    address_identity=dict(visible=True, address=True, acquired_address=True,
                                         parents=parent_identity),
                    candidate_address_equal=candidate_address_equal,
                    paired=material_better, cases=int(selected.sum()),
                    cue_ineligible_cases=int((selected & ~eligible_cases).sum()),
                    correlations=correlations,
                    required_for_release=required_for_release,
                    passed=interval95 is not None and interval95[0] > 0.,
                )
            result[f'{data.task}:{cue}'] = condition
    return result


def gate_identity(nominal, stress):
    state = {}
    for label, sources in (('nominal', nominal), ('stress', stress)):
        for data in sources:
            if 'tape_seed' not in data.private:
                raise ValueError('Formal reader gate needs the exact simulation tape ID')
            kinds = {'episode': data.episode_ids, 'tape': data.private['tape_seed']}
            state[f'{label}:{data.task}'] = {
                kind: [hashlib.sha256(f'{kind}:{int(value)}'.encode()).hexdigest()
                       for value in np.unique(values)]
                for kind, values in kinds.items()
            }
    return state


def verify_fresh_gate(path, expected_sha256, current):
    if path is None or digest(path) != expected_sha256:
        raise PermissionError('Stage 3 needs the original Stage 1 reader gate for freshness verification')
    prior = json_read(path)
    if prior.get('stage') != 1 or not prior.get('passed') or set(prior['sample_identity']) != set(current):
        raise PermissionError('Reader gate freshness needs the original passed paired strata')
    for kind in ('episode', 'tape'):
        previous = {sample for stratum in prior['sample_identity'].values() for sample in stratum[kind]}
        present = {sample for stratum in current.values() for sample in stratum[kind]}
        if previous & present:
            raise PermissionError(f'Stage 3 reused {kind} identities from the Stage 1 gate')


def old_ledger(data, outputs, selected, cue):
    before = outputs['before_order']
    repeat = outputs['review_order_repeat']
    active = outputs['review_order_active']
    acquired = before['visible'] & repeat['visible'] & active['visible']
    eligible = acquired & (data.matched_pair & selected)[:, None, None]
    eligible &= (before['cue_eligible'] & repeat['cue_eligible'] & active['cue_eligible'])[:, None, None]
    case, station, row = np.nonzero(eligible)
    slots = data.public['valid'].shape[-1]
    key = (case, station, row)
    values = dict(
        episode_id=data.episode_ids[case], parent_seed=data.parents[case],
        task=np.full(len(case), data.task, dtype='U4'), cue_offered=np.full(len(case), cue, dtype=bool),
        cue_obtained=before['cue_used'][case], true_role=data.label[key],
        echo_address=np.column_stack((station, row // (3 * slots), row // slots % 3, row % slots)),
    )
    for name, arm in (('before', before), ('repeat', repeat), ('active', active)):
        values[name + '_role'] = arm['row_choice'][key]
        values[name + '_nll'] = arm['row_nll'][key]
    return values


def improvement_from_previous(data, current, previous_model, previous_correlation, selected, cue, batch, device):
    prior = collect(previous_model, data, previous_correlation, cue, batch, device, histories=(
        'before_order', 'review_order_repeat', 'review_order_active',
    ))
    now_before, old_before = current['before_order'], prior['before_order']
    if not np.array_equal(now_before['visible'], old_before['visible']):
        raise ValueError('Reader refinement audit requires identical acquired old addresses')
    included = now_before['visible'][selected] & data.matched_pair[selected, None, None]
    current_eligible = (
        current['review_order_active']['cue_eligible']
        & current['review_order_repeat']['cue_eligible']
        & current['before_order']['cue_eligible']
    )
    prior_eligible = (
        prior['review_order_active']['cue_eligible']
        & prior['review_order_repeat']['cue_eligible']
        & prior['before_order']['cue_eligible']
    )
    eligible = (current_eligible & prior_eligible)[selected, None, None]
    current_active = current['review_order_active']['row_correct'][selected] & eligible
    current_repeat = current['review_order_repeat']['row_correct'][selected] & eligible
    prior_active = prior['review_order_active']['row_correct'][selected] & eligible
    prior_repeat = prior['review_order_repeat']['row_correct'][selected] & eligible
    edit = (
        current_active.astype(np.int8)
        - current_repeat.astype(np.int8)
        - prior_active.astype(np.int8)
        + prior_repeat.astype(np.int8)
    ) * included
    bound = interval(edit, included, data.parents[selected])
    return dict(rows=int(included.sum()), excess_net=int(edit.sum()), paired_parent_ci95=bound,
                passed=bound is not None and bound[0] > 0.)


def gate(args):
    if (args.out / 'gate.json').exists():
        raise FileExistsError('Reader has already been assessed on the formal gate')
    info = json_read(args.out / 'fit.json')
    if args.active != info['recipe']['active']:
        raise ValueError('Gate active schedule differs from the sealed training protocol')
    calibration = json_read(args.out / 'calibration.json')
    weight_hash = digest(args.out / 'weights.pt')
    cal_hash = digest(args.out / 'calibration.json')
    if (info['weights_sha256'] != weight_hash or calibration['weights_sha256'] != weight_hash
            or calibration['fit_sha256'] != digest(args.out / 'fit.json')):
        raise ValueError('Calibration and fit were not sealed for these reader weights')
    model, _ = checkpoint_load(args.out / 'weights.pt', args.device)
    if info['split_manifest_sha256'] != digest(args.split_manifest):
        raise ValueError('Formal gate must retain the Stage 1/3 parent allocation')
    nominal = data_list(args, 'public', partition='reader_gate')
    stress = data_list(args, 'stress', partition='stress_dev')
    nominal_sources, stress_sources = provenance(nominal), provenance(stress)
    for keys in ('train_sources', 'tune_sources', 'extra_sources'):
        check_parents(info[keys], nominal_sources + stress_sources, (keys, 'reader gate'))
    check_parents(calibration['sources'], nominal_sources + stress_sources, ('reader calibration', 'reader gate'))
    if any(not source.stress.all() for source in stress):
        raise ValueError('Stress-gate input requires explicit held-deformation grades for every case')
    if any(np.intersect1d(by_task(nominal, task).episode_ids, by_task(stress, task).episode_ids).size for task in TASKS):
        raise ValueError('Stress and nominal gate archives must contain distinct capture episodes')
    identity = gate_identity(nominal, stress)
    previous_reader = None
    if info['stage'] == 3:
        authorization = info['feedback_authorization']
        verify_fresh_gate(args.prior_gate, authorization['stage1_gate_sha256'], identity)
        previous_reader = load_frozen_reader(args.prior_gate.parent, device=args.device)
        if previous_reader.fingerprint != authorization['stage1_reader']:
            raise ValueError('Prior gate must be inside the exact Stage 1 frozen reader bundle')
    baseline = json_read(args.ablation / 'fit.json')
    control, _ = checkpoint_load(args.ablation / 'weights.pt', args.device)
    validate_control(info, baseline)
    control_cal = json_read(args.ablation / 'calibration.json')
    if (baseline['weights_sha256'] != digest(args.ablation / 'weights.pt')
            or control_cal['weights_sha256'] != baseline['weights_sha256']
            or control_cal['fit_sha256'] != digest(args.ablation / 'fit.json')):
        raise ValueError('Matched no-IPE weights, fit and calibration disagree')
    for a, b in zip(calibration['sources'], control_cal['sources'], strict=True):
        if a['public_sha256'] != b['public_sha256'] or a['private_sha256'] != b['private_sha256']:
            raise ValueError('Control temperature and correlation must use the same calibration bank')
    result, primary_passed, start_flow, ledgers = {}, {}, {}, []
    for task in TASKS:
        data = by_task(nominal, task)
        on = collect(model, data, calibration['correlation'], True, args.batch, args.device)
        off = collect(model, data, calibration['correlation'], False, args.batch, args.device)
        got = on['before_order']['cue_used']
        offered = cue_assignment(data)
        start_flow[task] = dict(offered=int(offered.sum()), acquired=int((offered & got).sum()),
                                failed_to_obtain=int((offered & ~got).sum()), blind_by_design=int((~offered).sum()))
        start_flow[task]['offered_starts_with_any_correct_accepted_followup'] = 0
        for cue, observed in ((0, off), (1, on)):
            key = f'{task}:{cue}'
            mask = offered == bool(cue)
            with_cue = calibration['strata'][f'{task}:1']
            without_cue = calibration['strata'][f'{task}:0']
            result[key] = assess_stratum(data, observed, with_cue, without_cue, mask, bool(cue))
            if cue:
                result[key]['obtained_cue_conditional'] = assess_stratum(
                    data, observed, with_cue, without_cue, mask & got, True,
                )
            primary_passed[key] = passes_stratum(result[key], task)
            if previous_reader is not None:
                improvement = improvement_from_previous(
                    data, observed, previous_reader.model, previous_reader.calibration['correlation'],
                    mask, bool(cue), args.batch, args.device,
                )
                result[key]['stage3_vs_stage1_old_address'] = improvement
                primary_passed[key]['improved_after_teacher_feedback'] = improvement['passed']
            acceptance, _, _ = dispatched(observed['active_order'], with_cue, without_cue)
            ledgers.append(old_ledger(data, observed, mask, cue))
            outcome = (acceptance[:, 1:, 0] & observed['active_order']['correct'][:, 1:, 0]).any(-1)
            start_flow[task]['offered_starts_with_any_correct_accepted_followup'] += int(
                (offered & mask & outcome).sum()
            )
    independent_ipe = material_ablation(
        model, control, calibration, control_cal, stress, args.batch, args.device,
    )
    material_release_passed = all(
        independent_ipe.get(cell, {}).get(condition, {}).get('passed', False)
        for cell in MATERIAL_RELEASE_CELLS for condition in MATERIAL_RELEASE_CONDITIONS
    )
    passed = all(all(x.values()) for x in primary_passed.values()) and material_release_passed
    ledger = args.out / 'old_address_ledger.npz'
    np.savez_compressed(ledger, **{
        key: np.concatenate([part[key] for part in ledgers], axis=0) for key in ledgers[0]
    })
    report = dict(
        format=FORMAT, stage=info['stage'], passed=passed, weights_sha256=weight_hash,
        calibration_sha256=cal_hash, fit_sha256=digest(args.out / 'fit.json'),
        nominal_sources=nominal_sources, stress_sources=stress_sources, ablation_weights_sha256=baseline['weights_sha256'],
        sample_identity=identity,
        old_address_ledger_sha256=digest(ledger),
        criteria=primary_passed, results=result, independent_material_ipe=independent_ipe,
        material_ipe_criteria=dict(
            required_for_release_cells=sorted(MATERIAL_RELEASE_CELLS),
            required_conditions=sorted(MATERIAL_RELEASE_CONDITIONS),
            diagnostic_cells=['cued:1'],
            materials_correlation=list(calibration['correlation']),
            control_correlation=list(control_cal['correlation']),
            release_passed=material_release_passed,
        ),
        start_flow=start_flow,
    )
    json_write(args.out / 'gate.json', report)
    print(f'Reader gate {"passed" if passed else "failed"}; see {args.out / "gate.json"}', flush=True)


def freeze(args):
    if args.bundle.exists():
        raise FileExistsError(f'Reader bundle already exists at {args.bundle}')
    names = ('weights.pt', 'fit.json', 'calibration.json', 'gate.json')
    hashes = {name: digest(args.out / name) for name in names}
    fit_info = json_read(args.out / 'fit.json')
    calibration = json_read(args.out / 'calibration.json')
    gate_info = json_read(args.out / 'gate.json')
    if (not gate_info['passed'] or gate_info['calibration_sha256'] != hashes['calibration.json']
            or gate_info['fit_sha256'] != hashes['fit.json']
            or calibration['fit_sha256'] != hashes['fit.json']
            or any(report['weights_sha256'] != hashes['weights.pt'] for report in (fit_info, calibration, gate_info))
            or len({report['stage'] for report in (fit_info, calibration, gate_info)}) != 1):
        raise ValueError('Frozen reader requires a passed formal gate and consistent fit, weights, and calibration')
    result = dict(
        format=FORMAT, stage=fit_info['stage'], sha256=hashes, extra_sources=fit_info['extra_sources'],
        resume_identity=fit_info['resume_identity'], schema=dict(tasks=list(TASKS), actions=list(ACTIONS)),
        feedback_authorization=fit_info['feedback_authorization'],
    )
    args.bundle.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.bundle.parent, prefix='.reader-') as temporary:
        root = Path(temporary) / 'artifact'
        root.mkdir()
        for name in names:
            shutil.copyfile(args.out / name, root / name)
        json_write(root / 'manifest.json', result)
        root.rename(args.bundle)


def dataset_arguments(parser, qualifier, *, required=False):
    for task in TASKS:
        parser.add_argument(f'--{task}-{qualifier}', type=Path, required=required)
        parser.add_argument(f'--{task}-{qualifier}-private', type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, implementation in (('fit', fit), ('calibrate', calibrate), ('gate', gate), ('freeze', freeze)):
        stage = commands.add_parser(name)
        stage.set_defaults(implementation=implementation)
        stage.add_argument('--out', type=Path, required=True)
        if name != 'freeze':
            stage.add_argument('--split-manifest', type=Path, default=HERE / 'split_manifest.json')
            stage.add_argument('--active', choices=ACTIONS[2:], default='window_plus')
            stage.add_argument('--device', default='cpu')
            stage.add_argument('--batch', type=int, default=8)
        if name == 'fit':
            dataset_arguments(stage, 'train', required=True)
            dataset_arguments(stage, 'tune', required=True)
            dataset_arguments(stage, 'extra')
            stage.add_argument('--resume', type=Path)
            stage.add_argument('--stage1-reader', type=Path)
            stage.add_argument('--teacher-gate', type=Path)
            stage.add_argument('--feedback-manifest', type=Path)
            stage.add_argument('--materials', choices=('on', 'off'), default='on')
            stage.add_argument('--epochs', type=int, default=24)
            stage.add_argument('--width', type=int, default=48)
            stage.add_argument('--lr', type=float, default=.001)
            stage.add_argument('--seed', type=int, default=374329)
            stage.add_argument('--geometry-rows', type=int, default=32)
            stage.add_argument('--panel-cases', type=int, default=64)
            stage.add_argument('--panel-rows', type=int, default=30)
            stage.add_argument('--cue-start', type=float, default=1.)
            stage.add_argument('--cue-end', type=float, default=.3)
            stage.add_argument('--cpu-threads', type=int, default=4)
        elif name in ('calibrate', 'gate'):
            dataset_arguments(stage, 'public', required=True)
            if name == 'gate':
                dataset_arguments(stage, 'stress', required=True)
                stage.add_argument('--ablation', type=Path, required=True)
                stage.add_argument('--prior-gate', type=Path)
        else:
            stage.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    args.implementation(args)


if __name__ == '__main__':
    main()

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

from .reader import (
    ACTIONS, DEFAULT_CORRELATION, FORMAT, FrozenReader, UnifiedReader, digest, load_frozen_reader,
    reader_config_from_weights,
)
from .reader_data import ReaderData, examples_for_geometry
from .reader_eval import (
    COVERAGE_FLOOR, assess_stratum, batches, calibration_temperature,
    collect, cue_assignment, dispatched, fit_stratum, interval, old_audit, paired,
    select_tune_checkpoint, tune_endpoint_metrics,
)
from .reader_objective import LOSS_WEIGHTS, training_loss
from .reader_panel import export_panel, make_panel, readout_scores
from .reader_rounds import (
    CELLS, DEFAULT_ROUNDS, GATE_MODES, MATERIAL_RELEASE_CELLS, MATERIAL_RELEASE_CONDITIONS,
    TASKS, RoundPlan, check_bundle_round, material_criteria, positive_pair, reader_cell_criteria,
)

HERE = Path(__file__).resolve().parents[1]
CORRELATION_GRID = (DEFAULT_CORRELATION,) + tuple(
    (advance, repeat, window, trace, tilt)
    for advance, window, trace, tilt in ((.98, .80, .52, .83), (1., .88, .62, .90),
                                           (1., .94, .74, .95), (1., .97, .87, .98))
    for repeat in (.12, .22, .35, .50)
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


def round_plan(args, report=None):
    if report is None:
        plan = RoundPlan(0 if args.round is None else args.round,
                         DEFAULT_ROUNDS if args.total_rounds is None else args.total_rounds)
    else:
        plan = RoundPlan.sealed(report)
        if ((args.round is not None and args.round != plan.index)
                or (args.total_rounds is not None and args.total_rounds != plan.total)):
            raise PermissionError('The command must use the sealed reader round')
    if args.final_round and not plan.final:
        raise ValueError('--final-round requires --round to equal --rounds')
    if args.gate_mode and args.gate_mode != plan.mode:
        raise ValueError(f'Round {plan.index}/{plan.total} requires the {plan.mode} gate')
    return plan


def data_list(args, qualifier, *, partition):
    sources = []
    for task in TASKS:
        public = getattr(args, f'{task}_{qualifier}')
        private = getattr(args, f'{task}_{qualifier}_private') or public.with_name(public.stem + '_private.npz')
        expected, rows = check_capture(args, task, public, private, partition)
        data = ReaderData.load(public, task, private, active=args.active)
        if len(data.episode_ids) != rows or np.unique(data.parents).tolist() != expected:
            raise PermissionError(f'{task} contents disagree with the sealed reader manifest')
        if ((partition == 'stress_dev' and not data.stress.all())
                or (partition in ('calibration', 'calibration_stage3', 'reader_gate') and data.stress.any())):
            raise PermissionError(f'{partition} archive disagrees with the prescribed deformation grade')
        sources.append(data)
    return sources


def checked_round_teacher(path, previous_reader, plan):
    from .policy_analysis import require_teacher_gate

    folder = path.parent
    report = require_teacher_gate(path, folder / 'teacher.pt', folder / 'belief_mpc.pt',
                                  previous_reader, stage=2 if plan.index == 1 else 3,
                                  expected_round=plan.index, final_release=False, expected_total_rounds=plan.total)
    if (report.get('round') != plan.index or report.get('final_release') is not False
            or report.get('reader_fingerprint') != previous_reader.fingerprint):
        raise PermissionError(f'Expected the passing collection teacher for reader round {plan.index}')
    return report


def authorize_feedback(args, plan, resume, reference):
    if not (args.teacher_gate and args.feedback_manifest and resume and reference):
        raise PermissionError('Co-training needs the previous reader, passing teacher gate, and feedback manifest')
    base = load_frozen_reader(reference, device='cpu')
    RoundPlan(plan.index - 1, plan.total).check(base.manifest, 'Previous frozen reader')
    if args.materials == 'on' and resume.resolve() != reference.resolve():
        raise PermissionError('IPE weights must start from the exact previous frozen reader')
    teacher = checked_round_teacher(args.teacher_gate, base, plan)
    feedback = json_read(args.feedback_manifest)
    gate_hash, feedback_hash = digest(args.teacher_gate), digest(args.feedback_manifest)
    if (feedback.get('stage') != 3 or feedback.get('round') != plan.index or feedback.get('total_rounds') != plan.total
            or feedback.get('source') != 'executed_teacher_closed_loop'
            or feedback.get('split_manifest_sha256') != digest(args.split_manifest)
            or feedback.get('budget') != teacher['budget']
            or feedback.get('reader') != base.fingerprint or feedback.get('teacher') != teacher['artifacts']['teacher']
            or feedback.get('teacher_gate') != gate_hash
            or set(feedback.get('artifacts', {})) != set(TASKS)):
        raise PermissionError('Feedback must link the approved cohort, its passing teacher and the previous reader')
    authorization = {
        'teacher_gate_sha256': gate_hash,
        'feedback_manifest_sha256': feedback_hash,
        'previous_reader': base.fingerprint,
        'previous_gate_sha256': base.manifest['sha256']['gate.json'],
    }
    lineage = base.manifest['round_lineage'] + [
        dict(round=plan.index, reader_fingerprint=base.fingerprint,
             reader_gate_sha256=authorization['previous_gate_sha256'],
             teacher_gate_sha256=gate_hash, feedback_sha256=feedback_hash)
    ]
    return authorization, lineage


def feedback_sources(args, lineage):
    known = {entry['feedback_sha256']: entry for entry in lineage}
    manifest_path = args.feedback_manifest.resolve()
    used = {}
    sources = []
    for task in TASKS:
        archives = getattr(args, f'{task}_extra')
        private_paths = getattr(args, f'{task}_extra_private')
        if not archives or (private_paths is not None and len(private_paths) != len(archives)):
            raise ValueError(f'Supply validated {task} feedback with one private file per public file')
        if private_paths is None:
            private_paths = [path.with_name(path.stem + '_private.npz') for path in archives]
        for public, private in zip(archives, private_paths, strict=True):
            public, private = public.resolve(), private.resolve()
            path = manifest_path if public.parent == manifest_path.parent else public.parent / 'feedback.json'
            manifest_hash = digest(path)
            entry = known.get(manifest_hash)
            manifest = json_read(path)
            if (entry is None or manifest.get('round') != entry['round']
                    or manifest.get('reader') != entry['reader_fingerprint']
                    or manifest.get('teacher_gate') != entry['teacher_gate_sha256']):
                raise PermissionError(f'{task} feedback does not belong to the approved round lineage')
            spec = manifest['artifacts'][task]
            if (public != path.parent / f'{task}.npz' or private != path.parent / f'{task}_private.npz'
                    or digest(public) != spec['public'] or digest(private) != spec['private']):
                raise PermissionError(f'{task} feedback archive changed since collection')
            data = ReaderData.load(public, task, private, active=args.active)
            pairs = int((data.feedback_partner >= 0).sum())
            if len(data.episode_ids) != spec['rows'] or pairs == 0 or pairs != spec['paired_actions']:
                raise PermissionError(f'{task} feedback does not contain the sealed, executed recovery pairs')
            if task in used.setdefault(manifest_hash, set()):
                raise PermissionError('Each feedback archive can enter the training pool once')
            used[manifest_hash].add(task)
            sources.append(data)
    if digest(manifest_path) not in used:
        raise PermissionError('Both tasks must use feedback from the current co-training round')
    if any(selected != set(TASKS) for selected in used.values()):
        raise PermissionError('IPE comparisons require whole two-task feedback rounds')
    return sources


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


def proximal_chart_coverage(sources):
    data = by_task(sources, 'full')
    prepared = data.prepare(True)
    eligible = prepared.valid.numpy()[:, 0] & (data.order['active_order'][:, 0, :, None, None] > 0)
    acquired_anchors = prepared.anchor_valid.numpy() & cue_assignment(data)

    def support_summary(mask, support):
        total, supported = int(mask.sum()), int((mask & support).sum())
        return dict(eligible=total, supported=supported, fraction=supported / total if total else None)

    return {
        'st0': support_summary(eligible, prepared.support.numpy()[:, 0]),
        'anchor': support_summary(acquired_anchors, prepared.anchor_support.numpy()),
    }


def checkpoint_load(path, device):
    value = torch.load(path, map_location=device, weights_only=True)
    if value.get('format') != FORMAT:
        raise ValueError('Wrong reader checkpoint format')
    model = UnifiedReader(**reader_config_from_weights(value)).to(device)
    model.load_state_dict(value['state_dict'])
    return model, value


def checkpoint_save(path, model, epoch, plan):
    torch.save(dict(format=FORMAT, config=model.config, state_dict=model.state_dict(),
                    epoch=epoch, **plan.identity()), path)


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
    plan = round_plan(args)
    resume = args.resume if args.resume is None or args.resume.is_dir() else args.resume.parent
    previous_reader_path = args.previous_reader or (resume if args.materials == 'on' else None)
    args.lr = (.0004 if plan.index else .001) if args.lr is None else args.lr
    args.epochs = (12 if plan.index else 36) if args.epochs is None else args.epochs
    feedback_authorization, lineage = None, []
    extras = []
    if plan.index:
        feedback_authorization, lineage = authorize_feedback(args, plan, resume, previous_reader_path)
        extras = feedback_sources(args, lineage)
    elif any((resume, args.previous_reader, args.feedback_manifest, args.teacher_gate, args.full_extra,
              args.cued_extra, args.full_extra_private, args.cued_extra_private)):
        raise ValueError('Reader warm-start fits only the scripted fitting archive')
    primary = data_list(args, 'train', partition='fit')
    tuning = data_list(args, 'tune', partition='tune')
    base_sources, tune_sources, extra_sources = provenance(primary), provenance(tuning), provenance(extras)
    check_parents(base_sources + extra_sources, tune_sources, ('training', 'tuning'))
    if extras:
        allowed = {parent for source in base_sources for parent in source['parents']}
        if any(not set(source['parents']) <= allowed for source in extra_sources):
            raise PermissionError('Co-training feedback must stay inside the Stage 1 fitting families')
        used_ids = {int(x) for source in primary for x in source.episode_ids}
        for source in extras:
            episode_ids = set(map(int, source.episode_ids))
            if used_ids & episode_ids:
                raise PermissionError('Feedback episodes overlap the training pool')
            used_ids.update(episode_ids)

    if (args.epochs < 1 or args.batch < 1 or args.panel_cases < 2 or args.panel_rows < 2
            or args.geometry_rows < 2 or args.lr <= 0. or not 0. <= args.cue_end <= args.cue_start <= 1.):
        raise ValueError('Invalid reader training, cue or visualization setting')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(args.cpu_threads)
    out = args.out
    init_hash = None
    if resume:
        previous_plan = RoundPlan(plan.index - 1, plan.total)
        model, value = checkpoint_load(resume / 'weights.pt', args.device)
        previous_plan.check(value, 'Previous weights')
        previous_fit = json_read(resume / 'fit.json')
        previous_plan.check(previous_fit, 'Previous fit')
        if model.config['materials'] != (args.materials == 'on'):
            raise PermissionError('Each arm must continue from its matching reader configuration')
        if args.materials == 'on':
            init_hash = feedback_authorization['previous_reader']
        else:
            previous_gate = json_read(previous_reader_path / 'gate.json')
            init_hash = digest(resume / 'weights.pt')
            if (init_hash != previous_gate['ablation_weights_sha256']
                    or digest(resume / 'fit.json') != previous_gate['ablation_fit_sha256']):
                raise PermissionError('The no-IPE arm must resume the exact previously gated control')

        def records(entries):
            return {(x['task'], x['public_sha256'], x['private_sha256']) for x in entries}
        if (records(previous_fit['train_sources']) != records(base_sources)
                or records(previous_fit['tune_sources']) != records(tune_sources)
                or previous_fit['recipe']['active'] != args.active):
            raise PermissionError('Co-training must retain the original fitting and checkpoint-selection banks')
    else:
        model = UnifiedReader(
            width=args.width, materials=args.materials == 'on', spectrum=args.spectrum == 'on',
        ).to(args.device)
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * .15,
    )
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
            loss['lr'] = float(optimizer.param_groups[0]['lr'])
            scheduler.step()
        checkpoint = out / 'epochs' / f'reader_epoch_{epoch:04d}.pt'
        checkpoint_save(checkpoint, model, epoch, plan)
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
        print(f'Reader round {plan.index}/{plan.total} epoch {epoch:03d} tune NLL {objective:.4f}', flush=True)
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
        format=FORMAT, **plan.identity(), config=model.config, recipe=recipe, resume_identity=init_hash,
        round_lineage=lineage, release_ready=False, selected_latent=histories[winner_epoch]['latent'],
        proximal_chart=proximal_chart_coverage(primary) if model_materials else None,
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
    plan = round_plan(args, info)
    if args.active != info['recipe']['active']:
        raise ValueError('Calibration active schedule differs from the sealed training protocol')
    model, checkpoint = checkpoint_load(args.out / 'weights.pt', args.device)
    plan.check(checkpoint, 'Calibration weights')
    weight_hash = digest(args.out / 'weights.pt')
    if info['weights_sha256'] != weight_hash:
        raise ValueError('Reader checkpoint changed since fit')
    if info['split_manifest_sha256'] != digest(args.split_manifest):
        raise ValueError('Calibration must retain the approved parent allocation')
    sources = data_list(args, 'public', partition=plan.calibration_partition)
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
        strata[f'{task}:0'] = fit_stratum(off, data, ~offered, risk_ceiling=plan.risk_ceiling,
                                          side_warmstart_fallback=(not plan.final))
        strata[f'{task}:1'] = fit_stratum(on, data, offered & on['cue_used'], risk_ceiling=plan.risk_ceiling,
                                          side_warmstart_fallback=(not plan.final))
    result = dict(
        format=FORMAT, **plan.identity(), weights_sha256=weight_hash, fit_sha256=digest(args.out / 'fit.json'),
        partition=plan.calibration_partition, usage=plan.calibration_use,
        sources=domains, correlation=correlation, correlation_fit=grid, strata=strata,
        coverage_floor=COVERAGE_FLOOR, risk_ceiling=plan.risk_ceiling,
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
            or primary['feedback_authorization'] != baseline['feedback_authorization']
            or primary.get('round_lineage') != baseline.get('round_lineage')):
        raise ValueError('IPE/control parent allocation or co-training authorization differs')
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
    for kind in ('episode', 'tape'):
        nominal_ids = {value for task in TASKS for value in state[f'nominal:{task}'][kind]}
        stress_ids = {value for task in TASKS for value in state[f'stress:{task}'][kind]}
        if nominal_ids & stress_ids:
            raise PermissionError(f'Nominal and strong deformation archives share {kind} identities')
    return state


def verify_fresh_gates(paths, lineage, current, plan):
    if len(paths) != plan.index or len(lineage) != plan.index:
        raise PermissionError('Supply all previous frozen reader gates in chronological order')
    required = {f'{group}:{task}' for group in ('nominal', 'stress') for task in TASKS}
    seen = {'episode': set(), 'tape': set()}
    for index, path in enumerate(paths):
        if digest(path) != lineage[index]['reader_gate_sha256']:
            raise PermissionError(f'Prior reader gate {index} does not match the sealed lineage')
        report = json_read(path)
        RoundPlan(index, plan.total).check(report, 'Prior reader gate')
        if not report.get('passed'):
            raise PermissionError(f'Previous reader round {index} has no passing gate')
        verify_gate_samples(report['sample_identity'], seen, required)
    verify_gate_samples(current, seen, required)


def verify_gate_samples(identity, seen, required):
    if not required <= identity.keys():
        raise PermissionError('Gate freshness requires the paired nominal and stress strata')
    for kind in seen:
        if any(not stratum.get(kind) for stratum in identity.values()):
            raise PermissionError(f'Gate has no sealed {kind} identities for at least one stratum')
        samples = {sample for stratum in identity.values() for sample in stratum[kind]}
        if seen[kind] & samples:
            raise PermissionError(f'Gate reused {kind} identities from a previous round')
        seen[kind].update(samples)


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
    net = int(edit.sum())
    return dict(rows=int(included.sum()), excess_net=net, paired_parent_ci95=bound,
                passed=net > 0 and bound is not None and bound[0] > 0.)


def sealed_calibration(info, calibration, plan, weights_hash, fit_hash):
    plan.check(calibration, 'Calibration')
    if (info['weights_sha256'] != weights_hash or calibration['weights_sha256'] != weights_hash
            or calibration['fit_sha256'] != fit_hash or calibration['partition'] != plan.calibration_partition
            or calibration['usage'] != plan.calibration_use or calibration['risk_ceiling'] != plan.risk_ceiling):
        raise PermissionError('Calibration is bound to different weights, parent use, or gate thresholds')


def teacher_gate_cases(data):
    """Recover the exact nominal gate cases and keep simulator descriptors offline."""
    from .capture import row_id
    from .policy_env import Case

    private = data.private
    offered = cue_assignment(data)
    pairs = {}
    for row, parent in enumerate(data.parents):
        case = Case(int(parent), int(private['case_specimen'][row]), int(private['variant'][row]),
                    int(private['tape_seed'][row]), data.task, str(private['mode'][row]),
                    int(private['case_corridor'][row]), int(private['case_request'][row]),
                    bool(data.stress[row]))
        cue = bool(offered[row])
        if row_id(case, cue) != data.episode_ids[row]:
            raise PermissionError('Cannot reproduce the exact teacher gate case from the sealed archive')
        arms = pairs.setdefault(case, set())
        if cue in arms:
            raise PermissionError('Teacher gate case duplicates a cue arm')
        arms.add(cue)
    if any(arms != {False, True} for arms in pairs.values()):
        raise PermissionError('Teacher gate must reproduce both assigned start arms')
    return list(pairs)


def teacher_gate_rollout(path, previous_reader, model, calibration, nominal, args, plan):
    """Run one frozen public teacher with both readers on the fresh gate cases."""
    from .policy_analysis import teacher_route_evidence
    from .policy_env import Budget, SurfaceSource, action_contract
    from .policy_learning import NeuralPolicy, load_models

    report = checked_round_teacher(path, previous_reader, plan)
    budget = Budget(**report['budget'])
    for data in nominal:
        capture = json_read(data.paths[0].parent / 'capture.json')
        if capture['action_contract'] != json.loads(json.dumps(action_contract(budget))):
            raise PermissionError('Teacher gate playback requires the same actions and budgets as capture')
    actor, _, _ = load_models(path.parent / 'teacher.pt', previous_reader, budget, args.device)
    policy = NeuralPolicy(actor)
    candidate = FrozenReader(model, calibration, plan.identity(), calibration['weights_sha256'])
    source = SurfaceSource(args.split_manifest)
    cases = teacher_gate_cases(by_task(nominal, 'full'))
    rows, summary, sites_summary, physical = [], {}, {}, {}
    parents = np.asarray([case.parent for case in cases])
    for cue in (False, True):
        arms = {}
        for name, reader in (('previous', previous_reader), ('candidate', candidate)):
            executed = []
            for case in cases:
                episode = source.start(case, reader, budget, cue=cue)
                history = []
                while not episode.done:
                    history.append(episode.observe())
                    episode.step(policy.choose(history))
                record = {**episode.state_record(), **teacher_route_evidence(episode), 'reader': name}
                executed.append(record)
            arms[name] = executed
            rows.extend(executed)
        before = np.asarray([bool(row['strict_joint']) for row in arms['previous']])
        after = np.asarray([bool(row['strict_joint']) for row in arms['candidate']])
        sites_before = np.asarray([float(row['correct_sites']) for row in arms['previous']])
        sites_after = np.asarray([float(row['correct_sites']) for row in arms['candidate']])
        sites_delta = sites_after - sites_before
        key = f'full:{int(cue)}'
        summary[key] = paired(before, after, np.ones(len(cases), bool), parents)
        sites_summary[key] = dict(
            rows=len(cases),
            before_mean=float(sites_before.mean()),
            after_mean=float(sites_after.mean()),
            net=float(sites_delta.sum()),
            delta=float(sites_delta.mean()),
            paired_parent_ci95=interval(sites_delta, np.ones(len(cases), bool), parents),
        )
        physical[key] = {
            arm: dict(cases=len(entries),
                      present_side_cases=sum(row['side_present'] for row in entries),
                      six_main_pairs=sum(row['physical_main_all_six'] for row in entries),
                      six_main_and_side_pairs=sum(row['physical_main_all_six'] and row['physical_clean_side_pair']
                                                  for row in entries))
            for arm, entries in arms.items()
        }
    return dict(teacher_gate_sha256=digest(path), cases_per_cue=len(cases), paired_strict_joint=summary,
                paired_correct_sites=sites_summary, physical=physical, rows=rows)


def gate(args):
    if (args.out / 'gate.json').exists():
        raise FileExistsError('Reader has already been assessed on the formal gate')
    info = json_read(args.out / 'fit.json')
    plan = round_plan(args, info)
    prior_paths = args.prior_gates or ([] if args.prior_gate is None else [args.prior_gate])
    if args.prior_gates and args.prior_gate:
        raise ValueError('Use either --prior-gates or --prior-gate')
    if bool(args.teacher_gate) != bool(plan.index):
        raise PermissionError('Co-training gates require the sealed public collection teacher')
    if args.active != info['recipe']['active']:
        raise ValueError('Gate active schedule differs from the sealed training protocol')
    calibration = json_read(args.out / 'calibration.json')
    weight_hash = digest(args.out / 'weights.pt')
    cal_hash = digest(args.out / 'calibration.json')
    sealed_calibration(info, calibration, plan, weight_hash, digest(args.out / 'fit.json'))
    model, checkpoint = checkpoint_load(args.out / 'weights.pt', args.device)
    plan.check(checkpoint, 'Gate weights')
    if info['split_manifest_sha256'] != digest(args.split_manifest):
        raise ValueError('Formal gate must retain the Stage 1/3 parent allocation')
    nominal = data_list(args, 'public', partition='reader_gate')
    stress = data_list(args, 'stress', partition='stress_dev')
    nominal_sources, stress_sources = provenance(nominal), provenance(stress)
    for keys in ('train_sources', 'tune_sources', 'extra_sources'):
        check_parents(info[keys], nominal_sources + stress_sources, (keys, 'reader gate'))
    check_parents(calibration['sources'], nominal_sources + stress_sources, ('reader calibration', 'reader gate'))
    identity = gate_identity(nominal, stress)
    lineage = info['round_lineage']
    verify_fresh_gates(prior_paths, lineage, identity, plan)
    references = {}
    if plan.index:
        if digest(args.teacher_gate) != lineage[-1]['teacher_gate_sha256']:
            raise PermissionError('Reader gate must use the same teacher that supplied its feedback')
        references['previous'] = load_frozen_reader(prior_paths[-1].parent, device=args.device)
        if references['previous'].fingerprint != lineage[-1]['reader_fingerprint']:
            raise PermissionError('Previous gate must accompany its exact frozen reader')
        if plan.final:
            references['warmstart'] = (references['previous'] if plan.index == 1 else
                                       load_frozen_reader(prior_paths[0].parent, device=args.device))
            if references['warmstart'].fingerprint != lineage[0]['reader_fingerprint']:
                raise PermissionError('Warmstart gate must accompany its exact frozen reader')
    baseline = json_read(args.ablation / 'fit.json')
    control, control_checkpoint = checkpoint_load(args.ablation / 'weights.pt', args.device)
    plan.check(baseline, 'No-IPE fit')
    plan.check(control_checkpoint, 'No-IPE weights')
    validate_control(info, baseline)
    control_cal = json_read(args.ablation / 'calibration.json')
    sealed_calibration(baseline, control_cal, plan,
                       digest(args.ablation / 'weights.pt'), digest(args.ablation / 'fit.json'))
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
            primary_passed[key] = reader_cell_criteria(result[key], key, plan)
            for label, reader in references.items():
                audit_key = f'old_address_vs_{label}_reader'
                result[key][audit_key] = improvement_from_previous(
                    data, observed, reader.model, reader.calibration['correlation'],
                    mask, bool(cue), args.batch, args.device,
                )
                if plan.final and label == 'warmstart':
                    primary_passed[key]['improved_after_teacher_feedback'] = result[key][audit_key]['passed']
            acceptance, _, _ = dispatched(observed['active_order'], with_cue, without_cue)
            ledgers.append(old_ledger(data, observed, mask, cue))
            outcome = (acceptance[:, 1:, 0] & observed['active_order']['correct'][:, 1:, 0]).any(-1)
            start_flow[task]['offered_starts_with_any_correct_accepted_followup'] += int(
                (offered & mask & outcome).sum()
            )
    independent_ipe = material_ablation(
        model, control, calibration, control_cal, stress, args.batch, args.device,
    )
    material_check = material_criteria(independent_ipe, final=plan.final)
    requirements = {}
    rollout_record = None
    chart_support = None
    if plan.index:
        rollout = teacher_gate_rollout(args.teacher_gate, references['previous'], model, calibration,
                                       nominal, args, plan)
        rollout_path = args.out / 'teacher_rollout.json'
        json_write(rollout_path, rollout)
        closed_loop = rollout['paired_strict_joint']
        rollout_record = dict(sha256=digest(rollout_path), cases_per_cue=rollout['cases_per_cue'],
                              paired_strict_joint=closed_loop,
                              paired_correct_sites=rollout['paired_correct_sites'],
                              physical=rollout['physical'])
        if not plan.final:
            old_improvement = [result[cell]['old_address_vs_previous_reader'] for cell in CELLS]
            requirements['no_round_regression'] = (all(row['rows'] > 0 and row['excess_net'] >= 0
                                                       for row in old_improvement)
                                                   and all(row['net'] >= 0 for row in closed_loop.values()))
            requirements['co_training_improvement'] = (
                any(row['passed'] for row in old_improvement)
                or any(positive_pair(row) for row in closed_loop.values())
                or any(positive_pair(row) for row in rollout['paired_correct_sites'].values())
            )
    else:
        latent = info['selected_latent']
        rho, margin = latent.get('graph_geodesic_spearman'), latent.get('spatial_near_branch_margin')
        requirements['topology_latent'] = rho is not None and rho >= .60 and margin is not None and margin > .5
        chart_support = dict(fit=info['proximal_chart'], reader_gate=proximal_chart_coverage(nominal),
                             stress_dev=proximal_chart_coverage(stress))
        requirements['proximal_chart_coverage'] = all(
            row['fraction'] is not None and row['fraction'] >= .95
            for partition in chart_support.values() for row in partition.values()
        )
    material_required = plan.mode != 'intermediate'
    passed = (all(all(x.values()) for x in primary_passed.values())
              and (not material_required or material_check['passed']) and all(requirements.values()))
    ledger = args.out / 'old_address_ledger.npz'
    np.savez_compressed(ledger, **{
        key: np.concatenate([part[key] for part in ledgers], axis=0) for key in ledgers[0]
    })
    report = dict(
        format=FORMAT, **plan.identity(), passed=passed, release_ready=plan.final and passed, weights_sha256=weight_hash,
        calibration_sha256=cal_hash, fit_sha256=digest(args.out / 'fit.json'),
        nominal_sources=nominal_sources, stress_sources=stress_sources, ablation_weights_sha256=baseline['weights_sha256'],
        ablation_fit_sha256=digest(args.ablation / 'fit.json'), ablation_calibration_sha256=digest(args.ablation / 'calibration.json'),
        round_lineage=lineage, calibration_use=plan.calibration_use, requirements=requirements,
        risk_ceiling=plan.risk_ceiling, coverage_floor=COVERAGE_FLOOR,
        teacher_closed_loop=rollout_record, proximal_chart=chart_support,
        diagnostic_scripted_route={key: {arm: row[f'{arm}_routes'] for arm in ('active', 'repeat')}
                                   for key, row in result.items()},
        sample_identity=identity,
        old_address_ledger_sha256=digest(ledger),
        criteria=primary_passed, results=result, independent_material_ipe=independent_ipe,
        material_ipe_criteria=dict(
            required_for_release_cells=sorted(MATERIAL_RELEASE_CELLS),
            required_conditions=sorted(MATERIAL_RELEASE_CONDITIONS),
            diagnostic_cells=['cued:1'],
            materials_correlation=list(calibration['correlation']),
            control_correlation=list(control_cal['correlation']),
            required_for_gate=material_required,
            release_passed=plan.final and material_check['passed'],
            **material_check,
        ),
        start_flow=start_flow,
    )
    json_write(args.out / 'gate.json', report)
    print(f'Reader {plan.mode} gate {"passed" if passed else "failed"}; see {args.out / "gate.json"}', flush=True)


def freeze(args):
    if args.bundle.exists():
        raise FileExistsError(f'Reader bundle already exists at {args.bundle}')
    fit_info = json_read(args.out / 'fit.json')
    plan = round_plan(args, fit_info)
    calibration = json_read(args.out / 'calibration.json')
    gate_info = json_read(args.out / 'gate.json')
    plan.check(gate_info, 'Reader gate')
    names = ['weights.pt', 'fit.json', 'calibration.json', 'gate.json']
    if plan.index:
        names.append('teacher_rollout.json')
        if gate_info['teacher_closed_loop']['sha256'] != digest(args.out / names[-1]):
            raise PermissionError('The closed-loop teacher rollout changed since the reader gate')
    hashes = {name: digest(args.out / name) for name in names}
    sealed_calibration(fit_info, calibration, plan, hashes['weights.pt'], hashes['fit.json'])
    if (not gate_info['passed'] or gate_info['calibration_sha256'] != hashes['calibration.json']
            or gate_info['fit_sha256'] != hashes['fit.json']
            or gate_info['weights_sha256'] != hashes['weights.pt']
            or gate_info['round_lineage'] != fit_info['round_lineage']
            or gate_info['release_ready'] is not plan.final):
        raise ValueError('Frozen reader requires a passed formal gate and consistent fit, weights, and calibration')
    result = dict(
        format=FORMAT, **plan.identity(), sha256=hashes, extra_sources=fit_info['extra_sources'],
        split_manifest_sha256=fit_info['split_manifest_sha256'],
        round_lineage=fit_info['round_lineage'], release_ready=gate_info['release_ready'],
        resume_identity=fit_info['resume_identity'], schema=dict(tasks=list(TASKS), actions=list(ACTIONS)),
        feedback_authorization=fit_info['feedback_authorization'],
    )
    weights = torch.load(args.out / 'weights.pt', map_location='cpu', weights_only=True)
    check_bundle_round(result, fit_info, calibration, gate_info, weights)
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
        multi = {'nargs': '+'} if qualifier == 'extra' else {}
        parser.add_argument(f'--{task}-{qualifier}', type=Path, required=required, **multi)
        parser.add_argument(f'--{task}-{qualifier}-private', type=Path, **multi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, implementation in (('fit', fit), ('calibrate', calibrate), ('gate', gate), ('freeze', freeze)):
        stage = commands.add_parser(name)
        stage.set_defaults(implementation=implementation)
        stage.add_argument('--out', type=Path, required=True)
        stage.add_argument('--round', type=int, help='Reader round. 0 is Stage 1 warm-start.')
        stage.add_argument('--rounds', '--total-rounds', dest='total_rounds', type=int, choices=(1, 2, 3),
                           help='Total co-training rounds, default 2 on fit; sealed for later commands.')
        stage.add_argument('--final-round', action='store_true', help='Assert this is the configured final round.')
        stage.add_argument('--gate-mode', choices=GATE_MODES, help='Assert the gate mode for the configured round.')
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
            stage.add_argument('--previous-reader', '--stage1-reader', dest='previous_reader', type=Path)
            stage.add_argument('--teacher-gate', type=Path)
            stage.add_argument('--feedback-manifest', type=Path)
            stage.add_argument('--materials', choices=('on', 'off'), default='on')
            stage.add_argument('--spectrum', choices=('on', 'off'), default='on')
            stage.add_argument('--epochs', type=int, help='Default 36 for warm-start, 12 for co-training.')
            stage.add_argument('--width', type=int, default=64)
            stage.add_argument('--lr', type=float, help='Default .001 for warm-start, .0004 for co-training.')
            stage.add_argument('--seed', type=int, default=374329)
            stage.add_argument('--geometry-rows', type=int, default=64)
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
                stage.add_argument('--prior-gates', type=Path, nargs='+')
                stage.add_argument('--teacher-gate', type=Path)
        else:
            stage.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    args.implementation(args)


if __name__ == '__main__':
    main()

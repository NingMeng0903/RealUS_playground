"""Round gates must preserve the prospective split and artifact chain."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from . import reader_train as train
from .capture import row_id
from .policy_env import Case
from .reader import FORMAT, UnifiedReader, digest, load_frozen_reader
from .reader_rounds import (
    CELLS, MATERIAL_RELEASE_CELLS, MATERIAL_RELEASE_CONDITIONS, RoundPlan,
    material_criteria, reader_cell_criteria,
)


def test_round_modes_and_calibration_isolation():
    for total in (1, 2, 3):
        for index in range(total + 1):
            plan = RoundPlan(index, total)
            assert plan.mode == ('release' if index == total else 'intermediate' if index else 'warmstart')
            assert plan.calibration_partition == ('calibration_stage3' if index == total else 'calibration')
            assert plan.risk_ceiling == (.20 if index == total else .28)
            assert plan.calibration_use == ('final_independent' if index == total else 'dev_intermediate')
    with pytest.raises(ValueError, match='1–3'):
        RoundPlan(1, 4)
    wrong_mode = SimpleNamespace(round=1, total_rounds=2, final_round=False, gate_mode='release')
    with pytest.raises(ValueError, match='intermediate'):
        train.round_plan(wrong_mode)


def test_warmstart_protects_old_addresses_and_checks_side_coverage():
    main_role = {'delivery': {'parent_cluster_upper95': .26, 'coverage': .31, 'risk': .12}}
    side_role = {'delivery': {'parent_cluster_upper95': .66, 'coverage': .09, 'risk': .25}}
    result = dict(risk={'main': main_role, 'side': side_role},
                  old_address={'active_vs_repeat': {'net': 63, 'paired_parent_ci95': [.01, .04]},
                               'active_vs_before': {'net': -18}},
                  paired_route_delta={'net': 0, 'paired_parent_ci95': [0., 0.]})
    plan = RoundPlan()
    assert reader_cell_criteria(result, 'full:0', plan) == {
        'bounded_risk': True, 'side_warmstart_unlocked': True, 'old_address': False,
    }
    result['old_address']['active_vs_before']['net'] = 2
    assert reader_cell_criteria(result, 'full:0', plan) == {
        'bounded_risk': True, 'side_warmstart_unlocked': True, 'old_address': True,
    }
    # Final release remains strictly bound to <= 0.20 and >= 0.25 on both main and side.
    assert not reader_cell_criteria(result, 'full:0', RoundPlan(2, 2))['bounded_risk']
    result['risk']['side'] = {'delivery': {'parent_cluster_upper95': None, 'coverage': 0., 'risk': None}}
    assert not reader_cell_criteria(result, 'full:0', plan)['side_warmstart_unlocked']


def test_material_warmstart_and_release_require_their_own_evidence():
    report = {cell: {key: {'paired': {'delta': .02, 'paired_parent_ci95': [-.01, .05]}}
                     for key in MATERIAL_RELEASE_CONDITIONS}
              for cell in CELLS}
    assert material_criteria(report, final=False)['passed']
    assert not material_criteria(report, final=True)['passed']
    for cell in MATERIAL_RELEASE_CELLS:
        for item in report[cell].values():
            item['paired']['paired_parent_ci95'] = [.01, .04]
    assert material_criteria(report, final=True)['passed']
    report['full:1'][MATERIAL_RELEASE_CONDITIONS[0]]['paired']['paired_parent_ci95'] = [-.02, -.01]
    assert not material_criteria(report, final=False)['passed']


def samples(label):
    return {f'{group}:{task}': {'episode': [f'{label}-{group}-{task}'],
                               'tape': [f'{label}-{group}-noise']}
            for group in ('nominal', 'stress') for task in ('full', 'cued')}


def test_freshness_compares_all_rounds_and_both_identity_types(tmp_path):
    paths = [tmp_path / f'gate-{i}.json' for i in (0, 1)]
    for i, path in enumerate(paths):
        train.json_write(path, dict(**RoundPlan(i, 2).identity(), passed=True, sample_identity=samples(i)))
    lineage = [{'reader_gate_sha256': digest(path)} for path in paths]
    current = samples(2)
    train.verify_fresh_gates(paths, lineage, current, RoundPlan(2, 2))
    current['stress:cued']['tape'] = samples(0)['nominal:full']['tape']
    with pytest.raises(PermissionError, match='reused tape'):
        train.verify_fresh_gates(paths, lineage, current, RoundPlan(2, 2))
    current = samples(2)
    current['nominal:full']['episode'] = samples(1)['stress:cued']['episode']
    with pytest.raises(PermissionError, match='reused episode'):
        train.verify_fresh_gates(paths, lineage, current, RoundPlan(2, 2))
    with pytest.raises(PermissionError, match='all previous'):
        train.verify_fresh_gates(paths[1:], lineage[1:], samples(2), RoundPlan(2, 2))


def fit_artifacts(path, plan):
    path.mkdir()
    model = UnifiedReader(width=16, materials=False)
    train.checkpoint_save(path / 'weights.pt', model, 1, plan)
    identity = dict(format=FORMAT, **plan.identity(), weights_sha256=digest(path / 'weights.pt'))
    lineage = [dict(round=1, reader_fingerprint='reader0', reader_gate_sha256='gate0',
                    teacher_gate_sha256='teacher1', feedback_sha256='data1')] if plan.index else []
    train.json_write(path / 'fit.json', dict(**identity, config=model.config, round_lineage=lineage,
                                          extra_sources=[], resume_identity=None,
                                          split_manifest_sha256='original', feedback_authorization=None))
    fit_hash = digest(path / 'fit.json')
    train.json_write(path / 'calibration.json', dict(**identity, fit_sha256=fit_hash,
                                                    partition=plan.calibration_partition,
                                                    usage=plan.calibration_use, risk_ceiling=plan.risk_ceiling))
    rollout = None
    if plan.index:
        train.json_write(path / 'teacher_rollout.json', {'rows': []})
        rollout = {'sha256': digest(path / 'teacher_rollout.json')}
    train.json_write(path / 'gate.json', dict(**identity, fit_sha256=fit_hash, passed=True,
                     release_ready=plan.final, round_lineage=lineage, teacher_closed_loop=rollout,
                     calibration_sha256=digest(path / 'calibration.json')))


def test_frozen_intermediate_reader_cannot_be_relabelled_for_student(tmp_path):
    output, bundle = tmp_path / 'output', tmp_path / 'frozen'
    fit_artifacts(output, RoundPlan(1, 2))
    args = SimpleNamespace(out=output, bundle=bundle, total_rounds=None, round=None,
                           final_round=False, gate_mode=None)
    train.freeze(args)
    reader = load_frozen_reader(bundle)
    assert reader.manifest['round'] == 1
    assert not reader.manifest['release_ready']
    assert (bundle / 'teacher_rollout.json').is_file()
    path = bundle / 'manifest.json'
    train.json_write(path, {**reader.manifest, 'release_ready': True})
    with pytest.raises(PermissionError, match='release flag'):
        load_frozen_reader(bundle)


def test_feedback_requires_the_current_round_but_can_accumulate_verified_history(tmp_path):
    paths, lineage = [], []
    for round_id in (1, 2):
        path = tmp_path / f'feedback-{round_id}'
        path.mkdir()
        artifacts = {}
        for task in ('full', 'cued'):
            public, private = path / f'{task}.npz', path / f'{task}_private.npz'
            public.write_bytes(f'public{round_id}'.encode())
            private.write_bytes(f'private{round_id}'.encode())
            artifacts[task] = {'public': digest(public), 'private': digest(private), 'rows': 2, 'paired_actions': 1}
        manifest = path / 'feedback.json'
        entry = dict(round=round_id, reader_fingerprint=f'reader{round_id-1}', teacher_gate_sha256=f'gate{round_id}')
        train.json_write(manifest, dict(round=round_id, reader=entry['reader_fingerprint'],
                                       teacher_gate=entry['teacher_gate_sha256'], artifacts=artifacts))
        lineage.append({**entry, 'feedback_sha256': digest(manifest)})
        paths.append(path)
    args = SimpleNamespace(feedback_manifest=paths[-1] / 'feedback.json', active='window_plus',
                           full_extra=[path / 'full.npz' for path in paths], full_extra_private=None,
                           cued_extra=[path / 'cued.npz' for path in paths], cued_extra_private=None)
    data = SimpleNamespace(episode_ids=[10, 11], feedback_partner=np.array([1, -1]))
    with patch.object(train.ReaderData, 'load', return_value=data):
        assert len(train.feedback_sources(args, lineage)) == 4
        args.full_extra.pop()
        with pytest.raises(PermissionError, match='whole two-task'):
            train.feedback_sources(args, lineage)


def test_teacher_replay_reconstructs_exact_paired_gate_case():
    case = Case(11, 0, 111, 86221, 'full', 'intact', 1, 2)
    private = {key: [value, value] for key, value in dict(
        case_specimen=case.specimen, variant=case.shape, tape_seed=case.tape,
        mode=case.mode, case_corridor=case.corridor, case_request=case.request).items()}
    archive = SimpleNamespace(task='full', private=private, parents=[case.parent] * 2,
                              public={'cue_offered': [False, True]}, stress=[False, False],
                              episode_ids=[row_id(case, cue) for cue in (False, True)])
    assert train.teacher_gate_cases(archive) == [case]
    private['case_request'][1] = 0
    with pytest.raises(PermissionError, match='exact teacher gate case'):
        train.teacher_gate_cases(archive)

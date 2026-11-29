from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from reader.belief_ipe import wrap_angle
from reader.cutoff_reassociation import CutoffFrame, IdentityResidual
from reader.dev_material_recheck import _paired_episodes
from reader.dynamic_factor_graph import FrameEstimate, _IDENTITY_MARGINAL
from reader.factorized_certificate import fit_factorized_certifier
from reader.harmonic_pullback import HarmonicPullback
from reader.split_prior import DynamicScanSimulator
from reader.station_classifier import fit_segment_certifier, make_segment_record
from sim import anatomy_assets
from sim.anatomy_assets import LOAO_OPEN3D, TrainingAnatomyBank
from sim.physics_ultrasound_kernel import ProbePose
from sim.smplx_dynamic_atlas import NEUTRAL_BETA, SMPLXLegKinematics


@pytest.fixture(scope='module')
def kinematics():
    return SMPLXLegKinematics()


def test_recheck_preserves_shared_prefix_and_skips_open3d_assets(kinematics, monkeypatch, tmp_path):
    for name in ('ATLAS_SURFACES_PATH', 'OPEN3D_REGISTERED_PATH'):
        monkeypatch.setattr(anatomy_assets, name, Path(tmp_path) / name)
    source = LOAO_OPEN3D.train_source_ids[0]
    bank = TrainingAnatomyBank.load(source_ids=LOAO_OPEN3D.train_source_ids)
    assert bank.source_ids == LOAO_OPEN3D.train_source_ids
    sim = DynamicScanSimulator(bank, LOAO_OPEN3D, kinematics=kinematics)
    tape = SimpleNamespace(source_id=source, station_id='S5_POPLITEAL', seed=81741371)
    episodes, prefix_hash = _paired_episodes(sim, tape)
    assert len(prefix_hash) == 64
    direct, static, active = episodes.values()
    assert_allclose([frame.dt for frame in active.frames], [.18, .18, .18, .18, .72, .18, .18, .18])
    assert np.max([frame.probe_pose.dwell_s for frame in active.frames[:4]]) < .35
    assert len(set(direct.provenance['recheck_h_mm'][4:])) > 1
    assert len(set(static.provenance['recheck_h_mm'][3:])) == 1
    assert active.provenance['recheck_view_indices'][3] != active.provenance['recheck_view_indices'][4]
    assert active.provenance['recheck_force_N'][4:] == [4.5, 4.5, 2.4, 2.4]
    matched, _ = _paired_episodes(sim, tape, repair=True)
    direct, static, active = (e.provenance for e in matched.values())
    assert static['recheck_force_N'] == active['recheck_force_N']
    assert static['recheck_dwell_s'] == active['recheck_dwell_s']
    assert static['recheck_pulse_ordinal'] == active['recheck_pulse_ordinal']
    assert active['recheck_dwell_s'][4:] == [0., .18, .36, .54]
    assert direct['recheck_dwell_s'][4:] == [0.] * 4
    with pytest.raises(ValueError, match='training source'):
        sim.episode(LOAO_OPEN3D.test_source_ids[0], tape.seed, station_id=tape.station_id,
                    benchmark='retroactive', recheck='active_recheck')


def test_harmonic_pullback_roundtrip_seam_and_jacobian(kinematics):
    pullback = HarmonicPullback(kinematics)
    h = np.mean(kinematics._h_grid)
    addresses = np.array([[.003, h, .415], [2. * np.pi - .003, h, .415], [1.65, h + .013, .327]])
    xyz, _, _ = kinematics.forward_pose(NEUTRAL_BETA, np.zeros(4), material_coordinates=addresses)
    inverse, jacobians, valid = pullback.encode(xyz)
    assert_array_equal(valid, True)
    error = inverse - addresses
    error[:, 0] = wrap_angle(error[:, 0])
    assert_allclose(error, 0., atol=1.e-11)
    step = np.array([0.00001, 0.00003, -0.00002])
    nearby, _, valid = pullback.encode(xyz[-1] + step)
    assert valid
    assert_allclose(nearby - inverse[-1], jacobians[-1] @ step, atol=1.e-11)
    outside, axes, valid = pullback.encode([[0., -485., 0.], [np.nan, 0., 0.]])
    assert not valid.any()
    assert np.isnan(outside).all() and np.isnan(axes).all()


def _estimate():
    exact = np.zeros((1, 64))
    exact[0, [1, 2]] = [.92, .08]
    return FrameEstimate(exact @ _IDENTITY_MARGINAL, np.zeros((6, 3)), np.zeros((6, 2)),
                         np.tile(np.eye(2) * .25, (6, 1, 1)), np.zeros(5), -550.,
                         np.empty(0), np.tile(np.eye(3), (6, 1, 1)), exact)


def test_relative_harmonic_geometry_and_covariance_change_identity_logits():
    estimate = _estimate()
    xyz = np.zeros((1, 6, 3))
    harmonic = xyz.copy()
    harmonic[:, 0, 0] = np.pi / 2.
    cov = np.zeros((1, 6, 3, 3))
    valid = np.ones((1, 6), dtype=bool)
    frame = CutoffFrame(estimate, xyz, cov, harmonic, cov, valid, valid)
    mode = 'harmonic_ipe'
    weights = np.zeros(frame.features(mode).shape[-1] + 1)
    weights[10] = 2.  # sin(theta), modulated by its propagated uncertainty.
    model = IdentityResidual(mode, weights)
    no_chart = replace(frame, harmonic_valid=np.zeros_like(valid))
    uncertain = replace(frame, harmonic_covariance=np.broadcast_to(np.eye(3) * 100., cov.shape))
    assert model.apply(frame).identity_probabilities[0, 1] > .96
    assert_allclose(model.apply(no_chart).identity_probabilities, estimate.identity_probabilities, atol=1.e-15)
    assert_allclose(model.apply(uncertain).identity_probabilities, estimate.identity_probabilities, atol=1.e-15)


def test_separate_geometry_rank_cannot_expand_identity_set():
    estimate = _estimate()
    centers = np.zeros((6, 3))
    centers[0, 0] = 4.
    frame = SimpleNamespace(probe_pose=ProbePose(np.zeros(3), np.eye(3), 0., 0.),
                            echo_targets=((0,),), centers_mm=centers)
    source = LOAO_OPEN3D.train_source_ids[0]

    def record(episode_id, readout=estimate):
        return make_segment_record(source, episode_id, (frame,) * 4, (readout,) * 4)

    calibration = [record(f'cal:{i}') for i in range(20)]
    original = fit_segment_certifier(calibration, LOAO_OPEN3D, tolerance_mm=8.)
    factored = fit_factorized_certifier(calibration, LOAO_OPEN3D, tolerance_mm=8.)
    trial = record('audit')
    assert_array_equal(original.outcomes([trial]), [[False, False, False]])
    assert_array_equal(factored.outcomes([trial]), [[False, False, True]])
    assert factored.identity_cutoff == 0. and factored.geometry_cutoff == 8.
    missing = record('missing', replace(estimate, image_centers_mm=np.full((6, 2), np.nan)))
    assert not factored.outcomes([missing])[0, 2]
    with pytest.raises(ValueError, match='independent'):
        factored.outcomes(calibration[:1])

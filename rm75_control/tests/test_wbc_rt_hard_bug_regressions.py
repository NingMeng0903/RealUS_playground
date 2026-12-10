"""Regression tests for hard bugs fixed in native wbc_rt (8-DOF QP controller)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import yaml

from rm75_control.control.joint_admittance_8dof.collision_model import CollisionConfig
from rm75_control.control.joint_admittance_8dof.config import build_joint_ik_config
from rm75_control.control.joint_admittance_8dof.loop import JointIkConfig, JointIkController
from rm75_control.control.joint_admittance_8dof.model import RobotKinematics
from rm75_control.control.joint_admittance_8dof.wbc_rt.client import find_wbc_rt_binary

DT = 0.005


def _controller_from_peirastic_yaml(prefix: str) -> JointIkController:
    binary = find_wbc_rt_binary()
    if binary is None:
        pytest.skip("native wbc_rt binary not built")
    repo = Path(__file__).resolve().parents[2]
    cfg = build_joint_ik_config(
        yaml.safe_load((repo / "peirastic/configs/controller.yaml").read_text())
    )
    cfg.native_bin = str(binary)
    cfg.native_shm_prefix = f"{prefix}_{uuid4().hex}"
    kin = RobotKinematics()
    kin.apply_link7_to_tcp_offset([0.0, -0.015229, 0.12135, 0.018, 0.871, -1.548])
    return JointIkController(kin, cfg)


def test_dec01_j5_negative_roll_does_not_hit_branch_wall() -> None:
    """Replay Dec 1 fault qpik_fault_1796131708872497115_560073 (J5 = -0.909 rad)."""
    ctrl = _controller_from_peirastic_yaml("reg_dec01_j5")
    try:
        q_meas = np.array(
            [
                0.40001542653126565,
                -1.2857142531657295,
                -1.963251063463606,
                1.2531114356268158,
                1.5281230319099575,
                -0.9093514676467421,
                1.416613947065304,
                4.2286012672897675,
            ]
        )
        prev = np.array(
            [
                0.0,
                0.00150414036721358,
                -0.00404395690420678,
                0.0046172585818098355,
                0.004471777274643429,
                -0.011893281220142882,
                -0.005838718159521861,
                0.012291601099963856,
            ]
        )
        prev2 = np.array(
            [
                0.0,
                0.00150414036721358,
                -0.004253281365885542,
                0.004826583043488597,
                0.004471777274643429,
                -0.013149227990226109,
                -0.005629393697843099,
                0.01312889894668956,
            ]
        )
        prior = q_meas - DT * prev
        ctrl.reset(prior)
        ctrl.enable()
        ctrl.begin_hybrid_episode(prior, prev2)
        ctrl.set_direct_joint_ptp(True)
        seeded = ctrl.update(np.zeros(6), DT, q_meas=prior, qdot_ff=prev)
        assert not seeded.task_paused
        ctrl.set_direct_joint_ptp(False)

        step = ctrl.update(np.zeros(6), DT, q_meas=q_meas, rail_exec_vel_m_s=0.0)
        assert not step.task_paused
        assert not step.box_infeasible
        assert step.qp1_status in ("solved", "max_iter")
        assert step.box_lo[5] <= step.box_hi[5] + 1e-12
    finally:
        ctrl.close()


def test_nov26_j7_resync_lead_spike_brakes_without_p0_conflict() -> None:
    """Replay Nov 26 fault qpik_fault_1795705201586639682_266680 (J7 lead spike)."""
    ctrl = _controller_from_peirastic_yaml("reg_nov26_j7")
    try:
        q_meas = np.array(
            [
                0.4865773512175216,
                -2.0681105013824403,
                -1.7075951888251057,
                1.0755940389517855,
                1.8223855544488456,
                0.27892106682910744,
                0.9949424024466352,
                0.9766339023216403,
            ]
        )
        q_send_prev = np.array(
            [
                0.4865627093335928,
                -2.075611560243884,
                -1.7062677222965141,
                1.077553374674439,
                1.820869471294968,
                0.36564798714939256,
                0.9964060448920887,
                1.0775424280829236,
            ]
        )
        prev = np.array(
            [
                0.0032327734875860444,
                -0.006993583395558589,
                0.013162903190368828,
                0.022226505021108824,
                -0.01025729477492629,
                0.08634534850191625,
                0.0033011192357102147,
                0.1507791306948716,
            ]
        )
        prev2 = np.array(
            [
                0.0028935104678511417,
                -0.0062567947217128,
                0.013234968135372855,
                0.021391454660977,
                -0.010324885207940311,
                0.08639569799429778,
                0.004119145254136998,
                0.14974603127053757,
            ]
        )
        prior = q_send_prev - DT * prev
        ctrl.reset(prior)
        ctrl.enable()
        ctrl.begin_hybrid_episode(prior, prev2)
        ctrl.set_direct_joint_ptp(True)
        seeded = ctrl.update(np.zeros(6), DT, q_meas=prior, qdot_ff=prev)
        assert not seeded.task_paused
        ctrl.set_direct_joint_ptp(False)

        step = ctrl.update(np.zeros(6), DT, q_meas=q_meas, rail_exec_vel_m_s=float(prev[0]))
        assert not step.task_paused
        assert not step.box_infeasible
        assert step.qp1_status in ("solved", "max_iter")
        # Must brake J7 downward from prev[7] rather than crash with p0_conflict.
        assert float(step.qdot[7]) < float(prev[7])
    finally:
        ctrl.close()


def test_position_box_accounts_for_q_cmd_servo_lag_near_urdf_limit() -> None:
    """When q_cmd lags ahead of q_meas near q_hi, QP must not trip kPauseQsendPosition."""
    binary = find_wbc_rt_binary()
    if binary is None:
        pytest.skip("native wbc_rt binary not built")
    qp = build_joint_ik_config(
        yaml.safe_load(
            (Path(__file__).resolve().parents[2] / "peirastic/configs/controller.yaml").read_text()
        )
    ).qp
    cfg = JointIkConfig(
        control_frame="base",
        qp=qp,
        collision=CollisionConfig(enabled=False),
        backend="native",
        native_bin=str(binary),
        native_shm_prefix=f"reg_lag_lim_{uuid4().hex}",
        position_margin_rad=0.005236,
    )
    kin = RobotKinematics()
    ctrl = JointIkController(kin, cfg)
    try:
        # Place q_cmd 0.0005 rad below J5 upper limit (3.106), while q_meas lags 0.02 rad behind.
        q_cmd0 = np.array([0.35, -1.5, -1.5, 1.0, 1.5, 3.1055, 1.0, 1.0])
        q_meas = q_cmd0.copy()
        q_meas[5] = 3.085
        ctrl.reset(q_cmd0)
        ctrl.enable()
        # Drive in the direction of +J5 using its Jacobian column.
        twist = 0.25 * kin.jacobian(q_meas)[:, 5]
        step = ctrl.update(twist, DT, q_meas=q_meas, rail_exec_vel_m_s=0.0)
        assert not step.task_paused
        assert step.qp1_status in ("solved", "max_iter")
        assert float(step.q_send[5]) <= float(kin.q_upper[5]) + 1e-12
    finally:
        ctrl.close()


def test_jerk_viable_vmax_never_overshoots_on_sustained_acceleration() -> None:
    """Sustained max acceleration into v_max must stay jerk-viable without p0_conflict."""
    ctrl = _controller_from_peirastic_yaml("reg_vmax_jerk")
    try:
        q = np.array([0.35, -1.5, -1.5, 1.0, 1.5, 0.5, 1.0, 0.2])
        ctrl.reset(q)
        ctrl.enable()
        for _ in range(160):
            # Strong tool-Z angular twist drives J7 smoothly into its velocity cap.
            step = ctrl.update(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.0]),
                DT,
                q_meas=q,
                rail_exec_vel_m_s=0.0,
            )
            assert not step.task_paused, f"paused: {step.qp1_status} / {step.fallback_reason}"
            assert not step.box_infeasible
            q = step.q_send.copy()
    finally:
        ctrl.close()


def test_fail_qdot_decay_recovers_after_repeated_p0_conflict() -> None:
    """Repeated P0 conflicts must decay committed qdot instead of deadlocking forever."""
    binary = find_wbc_rt_binary()
    if binary is None:
        pytest.skip("native wbc_rt binary not built")
    cfg = JointIkConfig(
        control_frame="base",
        collision=CollisionConfig(enabled=False),
        backend="native",
        native_bin=str(binary),
        native_shm_prefix=f"reg_decay_{uuid4().hex}",
    )
    kin = RobotKinematics()
    ctrl = JointIkController(kin, cfg)
    try:
        q = np.array([0.30, -1.5, -1.3, 0.9, 1.4, 3.104, 1.1, 0.5])
        qd_bad = np.zeros(8)
        qd_bad[5] = 0.80  # Heading into J5 upper wall (3.106) faster than one-tick stop.
        ctrl.reset(q)
        ctrl.enable()
        ctrl.begin_hybrid_episode(q, qd_bad)
        recovered = False
        for _ in range(30):
            step = ctrl.update(np.zeros(6), DT, q_meas=q, rail_exec_vel_m_s=0.0, auto_commit=True)
            if not step.task_paused and step.qp1_status in ("solved", "max_iter"):
                recovered = True
                break
        assert recovered, "fail_qdot_decay failed to recover from frozen P0 conflict"
    finally:
        ctrl.close()


def test_srs_ik_gimbal_lock_pitch_90_deg(tmp_path) -> None:
    """rpy_xyz_from_R and srs_ik stay accurate near pitch = ±90 deg."""
    binary = find_wbc_rt_binary()
    if binary is None:
        pytest.skip("native wbc_rt binary not built")
    from scipy.spatial.transform import Rotation
    from rm75_control.control.joint_admittance_8dof.wbc_rt.config_dump import dump_wbc_config
    from rm75_control.kinematics.srs_ik import shoulder_y_from_q_rail

    kin = RobotKinematics()
    q_rail = 0.375
    y_s = float(shoulder_y_from_q_rail(q_rail))
    pose_gimbal = np.array([0.25, y_s + 0.05, 0.35, 0.0, np.pi / 2.0, 0.7])
    cmeel = "/media/camp/EXT_DRIVE/envs/rm75/lib/python3.10/site-packages/cmeel.prefix"
    env = {"LD_LIBRARY_PATH": f"{cmeel}/lib"}
    out = subprocess.check_output(
        [
            str(binary),
            "--srs-ik",
            "--pose",
            *[f"{x:.17g}" for x in pose_gimbal],
            "--psi",
            "1.0",
            "--branch",
            "0",
            "--y-shoulder",
            f"{y_s:.17g}",
        ],
        env=env,
        text=True,
    ).strip()
    assert out != "none"
    q_arm = np.fromstring(out, sep=" ")
    assert q_arm.shape == (7,) and np.all(np.isfinite(q_arm))

    # Exercise C++ rpy_xyz_from_R directly via --fk-pose on the exact gimbal-lock joint config.
    cfg = JointIkConfig(control_frame="base", collision=CollisionConfig(enabled=False))
    cfg_path = tmp_path / "wbc.cfg"
    dump_wbc_config(cfg, cfg_path, urdf_path=kin.urdf_path, kin=kin)
    q_full = np.r_[q_rail, q_arm]
    fk_out = subprocess.check_output(
        [
            str(binary),
            "--fk-pose",
            "--config",
            str(cfg_path),
            "--q",
            *[f"{x:.17g}" for x in q_full],
        ],
        env=env,
        text=True,
    ).strip()
    fk_pose = np.fromstring(fk_out, sep=" ")
    assert fk_pose.shape == (6,) and np.all(np.isfinite(fk_pose))
    R_fk_cxx = Rotation.from_euler("xyz", fk_pose[3:]).as_matrix()
    R_fk_py = kin.fk_placement(q_full).rotation
    assert np.allclose(R_fk_cxx, R_fk_py, atol=1e-6)


def test_sew_negative_psi_moves_toward_target_not_singularity() -> None:
    """When sew_psi(q) < 0, nullspace arm-angle control must move |psi| toward psi_cmd."""
    binary = find_wbc_rt_binary()
    if binary is None:
        pytest.skip("native wbc_rt binary not built")
    from rm75_control.kinematics.srs_ik import psi_from_q

    cfg = JointIkConfig(
        control_frame="base",
        collision=CollisionConfig(enabled=False),
        backend="native",
        native_bin=str(binary),
        native_shm_prefix=f"reg_neg_psi_{uuid4().hex}",
    )
    cfg.qp.branch_barrier.enabled = False
    cfg.nullspace.k_center = 0.0
    cfg.nullspace.k_limit = 0.0
    cfg.nullspace.enter_fade_s = 0.0
    cfg.arm_angle.enabled = True
    cfg.arm_angle.k_psi = 3.0
    cfg.psi_retarget.enabled = True
    cfg.psi_retarget.psi_attr_rad = 1.25
    cfg.psi_retarget.psi_rate_rad_s = 1.5
    cfg.psi_retarget.psi_accel_rad_s2 = 10.0
    kin = RobotKinematics()
    ctrl = JointIkController(kin, cfg)
    try:
        q = np.array([0.35, 0.2177, -0.7617, -0.3136, 1.1452, 0.4554, 1.6527, -0.4701])
        psi0 = float(psi_from_q(q))
        assert psi0 < -0.5, f"expected negative psi, got {psi0}"
        target_abs = abs(psi0) + 0.35
        ctrl.reset(q)
        ctrl.enable()
        ctrl.set_stroke(float(kin.fk_pose(q)[1]) - float(q[0]), target_abs)
        # Keep non-quiescent (tiny twist) so secondary nullspace stays active.
        for _ in range(120):
            step = ctrl.update(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.06]),
                DT,
                q_meas=q,
                rail_exec_vel_m_s=0.0,
            )
            assert not step.task_paused
            q = step.q_send.copy()
        psi_end = float(psi_from_q(q))
        assert abs(psi_end) > abs(psi0) + 0.02, (
            f"|psi| moved wrong direction: {abs(psi0):.4f} -> {abs(psi_end):.4f} "
            f"(target {target_abs:.4f})"
        )
    finally:
        ctrl.close()


def test_client_captures_native_stderr_tail(tmp_path) -> None:
    """NativeWbcClient must retain wbc_rt stderr output instead of dropping to DEVNULL."""
    from types import SimpleNamespace
    from rm75_control.control.joint_admittance_8dof.wbc_rt.client import NativeWbcClient

    class Owner:
        cfg = SimpleNamespace(dt=0.005, rail_refresh_dt_s=0.02)

    owner = Owner()
    client = NativeWbcClient(owner)
    err_file = tmp_path / "wbc_rt.stderr.log"
    err_file.write_text("wbc_rt: fatal test diagnostic\n", encoding="utf-8")
    client._stderr_path = err_file
    diag = client.timeout_diagnostics()
    assert "fatal test diagnostic" in diag

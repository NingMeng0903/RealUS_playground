"""Regression tests for the three Python legacy pad-hybrid fixes:

1. Non-transactional TorqueTilt anti-windup (executed omega_y feedback + theta_tilt rebase).
2. Oblique world-normal retract preservation in HybridTffOuter when tilt is frozen/capped.
3. Repeated UDP snapshot freshness guard (measurement_fresh=False) in 8-DOF loop + HybridTffOuter.
"""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
import math
from types import SimpleNamespace

import numpy as np
import pytest

from peirastic.realman8dof.force.protocol import ForceOutput
from peirastic.realman8dof.force.torque_tilt import (
    LegacyForceWithTilt,
    TorqueTilt,
    TorqueTiltConfig,
    apply_tilt_selection,
    remap_force_along_world_normal,
    rotation_from_pose,
)
from peirastic.realman8dof.modes.servo import ServoTwistOuter
from peirastic.realman8dof.modes.track import HybridTffOuter
from peirastic.realman8dof.session import ProxyOuter
from rm75_control.control.admittance_common.async_state import AsyncStateSnapshot
from rm75_control.control.admittance_common.observer import (
    CompensatedForceObserver,
    ForceObserverConfig,
)
from rm75_control.control.joint_admittance_8dof.loop import (
    JointIkStep,
    Phase,
    run_joint_admittance_phases,
)
from rm75_control.control.joint_admittance_8dof.model import RobotKinematics
from rm75_control.force.compensation.paths import LOG_DIR

DT = 0.005


class _FixedZLaw:
    def __init__(self, v_z: float = -0.08, *, contact: bool = True) -> None:
        self.v_z = float(v_z)
        self.contact = bool(contact)
        self.last_measurement_fresh: bool | None = None
        self.controller = SimpleNamespace(
            contact_present=self.contact,
            f_des_z_eff=4.0,
            v_force_z=self.v_z,
        )

    def reset(self, *, pose: np.ndarray, f_ext: np.ndarray) -> None:
        del pose, f_ext

    def update(self, **kwargs) -> ForceOutput:
        self.last_measurement_fresh = kwargs.get("measurement_fresh", True)
        v = np.zeros(6, dtype=float)
        v[2] = self.v_z
        return ForceOutput(
            v_force=v,
            v_force_z=self.v_z,
            contact_active=self.contact,
            f_des_z=4.0,
        )


def _make_hybrid(
    *,
    stick_twist: np.ndarray | None = None,
    v_z: float = -0.08,
    tilt_cfg: TorqueTiltConfig | None = None,
) -> tuple[HybridTffOuter, _FixedZLaw, TorqueTilt]:
    stick = np.zeros(6, dtype=float) if stick_twist is None else np.asarray(stick_twist, dtype=float).reshape(6)
    z_law = _FixedZLaw(v_z=v_z)
    tilt = TorqueTilt(tilt_cfg or TorqueTiltConfig())
    selection = apply_tilt_selection(None, tilt.cfg)
    pos = ServoTwistOuter(lambda: stick.copy(), control_frame="tool", euler_order="xyz", filter=False)
    outer = HybridTffOuter(
        pos,
        LegacyForceWithTilt(z_law, tilt),
        desired_force=np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0]),
        selection=selection,
        dt=DT,
    )
    return outer, z_law, tilt


def test_legacy_note_executed_twist_prevents_theta_windup_and_pulls_omega():
    cap20 = replace(TorqueTiltConfig(), theta_max_rad=math.radians(20.0), cop_stall_s=0.0)
    outer, _z, tilt = _make_hybrid(tilt_cfg=cap20)
    proxy = ProxyOuter(outer)
    pose = np.array([0.0, 0.0, 0.3, 0.0, 0.0, 0.0])
    proxy.set_origin(pose)
    wrench = np.array([0.0, 0.0, 4.0, 0.0, 0.12, 0.0])

    # Inner QPIK is heavily saturated at -0.005 rad/s while tilt wants -0.22 rad/s.
    executed_omega = -0.005
    for i in range(400):
        proxy.sample(i * DT, pose, wrench, contact=True, dt_actual=DT)
        exec_tool = np.array([0.0, 0.0, 0.0, 0.0, executed_omega, 0.0])
        proxy.note_executed_twist(exec_tool, DT)

    # Without the fix, theta_tilt wound all the way to -20 deg (-0.349 rad) and
    # latched angle_limit; with the fix it tracks executed displacement (~-0.01 rad).
    assert abs(tilt.theta_tilt - 400 * executed_omega * DT) < 1e-9
    assert not tilt.tilt_capped
    assert tilt.tilt_stop_reason != "angle_limit"
    # Anti-windup must also keep internal velocity near the executed value, not -vmax.
    assert abs(tilt._w) < 0.06
    assert outer.last_theta_tilt == pytest.approx(tilt.theta_tilt)
    assert outer.last_omega_y == pytest.approx(tilt.omega_y)


def test_transactional_commit_does_not_double_rebase_theta_tilt():
    tilt = TorqueTilt(TorqueTiltConfig())
    wrench = np.array([0.0, 0.0, 4.0, 0.0, 0.12, 0.0])
    desired = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0])
    proposed = tilt.prepare(wrench, desired, measurement_id=1, dt_s=DT, contact=True)
    assert proposed < 0.0
    tilt.commit_applied(-0.02, dt_s=DT)
    theta_after_commit = tilt.theta_tilt
    assert theta_after_commit == pytest.approx(-0.02 * DT)
    tilt.note_executed_omega(-0.001, DT)
    assert tilt.theta_tilt == pytest.approx(theta_after_commit)


def test_hybrid_tff_preserves_oblique_world_normal_retract_when_tilt_frozen():
    twisted = np.array([0.0, 0.0, 0.3, 0.0, -1.16, 0.0])
    rot = rotation_from_pose(twisted)
    wrench = np.array([0.0, 0.0, 4.0, 0.0, 0.12, 0.0])

    # Case 1: Idle stick -> full world +Z upward retract is preserved.
    outer_idle, _z1, tilt1 = _make_hybrid(stick_twist=np.zeros(6), v_z=-0.08)
    outer_idle.set_origin(twisted)
    v_idle = outer_idle.sample(0.0, twisted, wrench, contact=True, dt_actual=DT, slack_norm=0.12)
    assert tilt1.tilt_frozen
    assert v_idle[4] == 0.0
    world_v = rot @ v_idle[:3]
    np.testing.assert_allclose(world_v, [0.0, 0.0, 0.08], atol=1e-12)

    # Case 2: Active lateral stick -> stick cannot fight world-normal retract,
    # while orthogonal tangential motion is preserved.
    stick = np.array([0.05, 0.03, 0.02, 0.10, 0.25, -0.05])
    outer_move, _z2, tilt2 = _make_hybrid(stick_twist=stick, v_z=-0.08)
    outer_move.set_origin(twisted)
    v_move = outer_move.sample(0.0, twisted, wrench, contact=True, dt_actual=DT, slack_norm=0.12)
    assert tilt2.tilt_frozen
    u_press = remap_force_along_world_normal(
        np.zeros(6), rotation=rot, n_world=tilt2.n_world, v_force_z=1.0
    )[:3]
    assert float(np.dot(v_move[:3], u_press)) == pytest.approx(-0.08, abs=1e-12)
    assert float((rot @ v_move[:3])[2]) == pytest.approx(0.08, abs=1e-12)
    # Angular axes: tool-My is frozen at 0; tool-Mx/Mz remain owned by stick.
    assert v_move[4] == 0.0
    assert v_move[3] == pytest.approx(stick[3], abs=1e-12)
    assert v_move[5] == pytest.approx(stick[5], abs=1e-12)


def test_loop_passes_measurement_fresh_false_on_repeated_udp_and_feeds_executed_omega():
    kin = RobotKinematics()
    q0 = np.array([0.4, -1.5, -1.6, 1.1, 1.6, 1.5, 1.0, 1.6], dtype=float)
    q0_deg = np.degrees(q0[1:])

    obs = CompensatedForceObserver(ForceObserverConfig(phi_path=LOG_DIR / "force_id_phi.json"))
    # Spy on observer calls.
    obs_fresh_calls: list[bool] = []
    orig_obs_update = obs.update

    def spy_obs_update(*args, **kwargs):
        obs_fresh_calls.append(bool(kwargs.get("measurement_fresh", True)))
        return orig_obs_update(*args, **kwargs)

    obs.update = spy_obs_update

    leftover_calls: list[bool] = []
    orig_leftover = obs.update_leftover

    def spy_leftover(*args, **kwargs):
        leftover_calls.append(True)
        return orig_leftover(*args, **kwargs)

    obs.update_leftover = spy_leftover

    cap20 = replace(TorqueTiltConfig(), theta_max_rad=math.radians(20.0), cop_stall_s=0.0)
    outer, z_law, tilt = _make_hybrid(v_z=0.0, tilt_cfg=cap20)
    outer_fresh_seen: list[bool | None] = []
    z_fresh_seen: list[bool | None] = []
    orig_sample = outer.sample

    @wraps(orig_sample)
    def spy_sample(*args, **kwargs):
        outer_fresh_seen.append(kwargs.get("measurement_fresh"))
        out = orig_sample(*args, **kwargs)
        z_fresh_seen.append(z_law.last_measurement_fresh)
        return out

    outer.sample = spy_sample
    proxy = ProxyOuter(outer)

    # 3 ticks: seq=1 (fresh), seq=1 repeated (stale), seq=2 (fresh).
    import time

    base_t = time.monotonic()
    snaps = [
        AsyncStateSnapshot(
            ok=True,
            t_s=base_t - 0.002,
            seq=1,
            q_deg=q0_deg.copy(),
            force_raw=np.array([0.0, 0.0, -5.0, 0.0, -0.3, 0.0]),
        ),
        AsyncStateSnapshot(
            ok=True,
            t_s=base_t - 0.002,
            seq=1,
            q_deg=q0_deg.copy(),
            force_raw=np.array([0.0, 0.0, -99.0, 0.0, -9.9, 0.0]),
        ),
        AsyncStateSnapshot(
            ok=True,
            t_s=base_t - 0.001,
            seq=2,
            q_deg=q0_deg.copy(),
            force_raw=np.array([0.0, 0.0, -5.0, 0.0, -0.3, 0.0]),
        ),
    ]

    class _FakeBus:
        def __init__(self) -> None:
            self.i = 0
            self.observer = self
            self.session_id = "fake"

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def read(self):
            idx = min(self.i, len(snaps) - 1)
            return snaps[idx]

        def wait_ready(self, timeout_s: float = 1.0):
            del timeout_s
            return self.read()

        def wait_first_pose(self, timeout_s: float = 5.0):
            del timeout_s
            return kin.fk_pose(q0)

    bus = _FakeBus()

    tick_counter = {"n": 0}
    note_calls: list[tuple[np.ndarray, float]] = []
    orig_note = outer.note_executed_twist

    def spy_note(tw, dt_s):
        note_calls.append((np.asarray(tw, dtype=float).copy(), float(dt_s)))
        return orig_note(tw, dt_s)

    outer.note_executed_twist = spy_note

    class _FakeInner:
        def __init__(self) -> None:
            self.kin = kin
            self.cfg = SimpleNamespace(
                dt=DT,
                euler_order="xyz",
                control_frame="tool",
                feedback_timeout_s=1.0,
                feedback_coast_s=1.0,
                resync_err_rail_m=0.05,
                v_scale=1.0,
                rt_disable_gc=False,
                disable_cstates=False,
                control_cpu=None,
            )
            self.limits = SimpleNamespace(
                q_lower=np.full(8, -10.0),
                q_upper=np.full(8, 10.0),
            )
            self.q_cmd = q0.copy()
            self.core = SimpleNamespace(qdot_prev=np.zeros(8))
            self.rail_observer = SimpleNamespace(_initialized=False, q_hat=q0[0])
            self.execution_observer = None
            self.rail_locked = True
            self.last_slack_norm = 0.0
            self.last_v_r_ref = 0.0
            self._midrange_freeze = False
            self._direct_joint_ptp = False
            self._plan_drives_rail = False

        def reset(self, q_rad) -> None:
            self.q_cmd = np.asarray(q_rad, dtype=float).copy()

        def update(self, twist, dt=None, q_meas=None, **_kw) -> JointIkStep:
            # Advance bus snapshot index AFTER this tick's obs.update has read it.
            bus.i += 1
            step = JointIkStep(
                q_send=self.q_cmd.copy(),
                qdot=np.zeros(8, dtype=float),
                twist_base=np.zeros(6, dtype=float),
                sigma_min=0.2,
                manip=0.1,
                slack_norm=0.0,
                n_cbf_active=0,
                follow_err_rad=0.0,
            )
            step.v_tcp_estimated = np.zeros(6, dtype=float)
            step.controller_mode = "qpik"
            return step

        def commit_publication(self, qdot) -> None:
            del qdot

        def set_direct_joint_ptp(self, enabled: bool) -> None:
            self._direct_joint_ptp = bool(enabled)

        def set_plan_drives_rail(self, enabled: bool) -> None:
            self._plan_drives_rail = bool(enabled)

        def begin_hybrid_episode(self, q_meas, applied_qdot) -> None:
            del q_meas, applied_qdot

    class _FakeRobot:
        def rm_movej_canfd(self, *args, **kwargs):
            del args, kwargs
            tick_counter["n"] += 1
            return 0

    sess = SimpleNamespace(robot=_FakeRobot())
    inner = _FakeInner()

    def _stop_after_3() -> bool:
        return tick_counter["n"] >= 3

    # Warm-start bus so initial read sees snap[0] without consuming tick 0's freshness.
    # On tick 0, obs.n_samples == 0 -> fresh=True;
    # On tick 1, bus.i == 1 (same t_s/seq as snap[0]) -> fresh=False;
    # On tick 2, bus.i == 2 (new t_s/seq) -> fresh=True.
    phase = Phase(outer=proxy, label="legacy_pad_test", duration_s=None)
    res = run_joint_admittance_phases(
        sess,
        [phase],
        inner,
        dt=DT,
        force_observer=obs,
        realtime=False,
        verbose=False,
        state_bus=bus,
        stop_check=_stop_after_3,
    )
    assert res.ticks == 3
    assert obs_fresh_calls == [True, False, True]
    assert outer_fresh_seen == [True, False, True]
    assert z_fresh_seen == [True, False, True]
    # Observer only consumed the two fresh packets (not the stale repeated one).
    assert obs.n_samples == 2
    assert len(leftover_calls) == 2
    # Executed twist anti-windup was wired and called on every committed tick.
    assert len(note_calls) == 3

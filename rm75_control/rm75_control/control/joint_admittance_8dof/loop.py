"""Joint-space inner loop: Cartesian twist -> absolute joint angles (rm_movej_canfd).

``JointIkController``: hardware-free WBC slack-QP IK + safety clamp (no send-path LPF).
``run_joint_admittance_phases``: on-robot orchestration closing on FK(q_meas).
"""

from __future__ import annotations

import copy
import csv
import gc
import inspect
import json
import math
import os
import queue
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation as Rsc
from .command_power import final_command_qdot
from .command_lifecycle import CommandLifecycleTransaction

from rm75_control.control.admittance_common.async_state import arm_qdot_rad_s_from_snap
from rm75_control.control.joint_admittance_8dof.collision_model import CollisionConfig
from rm75_control.control.joint_admittance_8dof.ik_types import (
    saturate_error,
)
from rm75_control.control.joint_admittance_8dof.model import (
    RobotKinematics,
    arm_q_from_full,
    deg2rad,
    full_q_from_arm,
    max_joint_err_deg,
    pose_distance,
    mask_base_pose_error,
    pose_error,
    pose_track_error_mm_deg,
    rad2deg,
    wrap_joint_delta,
)
from rm75_control.control.joint_admittance_8dof.solver.qp_builder import QpConfig, QpIkController
from rm75_control.control.joint_admittance_8dof.solver import cpp_kernel
from rm75_control.control.joint_admittance_8dof.tasks.arm_angle import (
    ArmAngleTask,
    ArmAngleTaskConfig,
)
from rm75_control.control.joint_admittance_8dof.tasks.manipulability_task import (
    ManipulabilityTask,
    ManipulabilityTaskConfig,
)
from rm75_control.control.joint_admittance_8dof.tasks.nullspace_task import (
    JointCenteringTask,
    NullspaceTaskConfig,
)
from rm75_control.control.joint_admittance_8dof.tasks.rail_allocator import (
    MidrangingController,
    RailAllocatorConfig,
    RailReferenceModel,
    RailStateObserver,
    arm_mirror_rail_limits,
    update_leave_sign,
    wall_leave_only_sign,
)
from rm75_control.control.joint_admittance_8dof.tasks.rail_command import (
    RailCommandMixer,
    press_escape_allowed_from_flags,
    q_star_srs_valid,
)
from rm75_control.control.joint_admittance_8dof.qp_cert import (
    dual_cancel_frac,
    measure_qdot_box,
    qp_status_name,
    raised_cosine_alpha,
)
from rm75_control.control.joint_admittance_8dof.tasks.rail_extension import (
    RailExtensionConfig,
    RailExtensionTask,
)
from rm75_control.control.joint_admittance_8dof.tasks.rail_goodness import (
    CachedRailGoodness,
    SigmaMinGoodness,
)
from rm75_control.control.joint_admittance_8dof.tasks.secondary_composer import (
    SecondaryComposer,
    SecondaryRateFilter,
    max_limit_activation,
)
from rm75_control.control.joint_admittance_8dof.tasks.ird_adapter import (
    IrdConfig,
    try_load_ird,
)
from rm75_control.control.joint_admittance_8dof.tasks.psi_retarget import (
    PostureRetarget,
    PsiRetargetConfig,
    design_family_ok,
    fold_psi_to_positive,
)
from rm75_control.control.joint_admittance_8dof.tasks.rail_lock import (
    RailLockConfig,
    RailLockTask,
)
from rm75_control.control.joint_admittance_8dof.hw.rail_servo import RailCommandMode
from rm75_control.control.joint_admittance_8dof.tasks.rail_mode import (
    LockedStyle,
    RailMode,
)
from rm75_control.control.joint_admittance_8dof.filters import (
    first_order_lpf_vec,
    smoothstep01,
)
from rm75_control.control.joint_admittance_8dof.saturation_latch import (
    SaturationConfig,
    secondary_scale_from_slack,
)
from rm75_control.control.joint_admittance_8dof.utils.safety import (
    SafetyLimits,
    Watchdog,
    clamp_command_step,
)

# Pure rotation used to skip hold_setpoint (only vff[:3] was checked), so
# homotopy q* chased live IK while the stick twisted J1 to −163°.
_HOLD_ROT_THR_RAD_S = 0.05
_QUIESCENT_LIN_M_S = 0.005
_QUIESCENT_ROT_RAD_S = 0.05
_QUIESCENT_LIN_EXIT_M_S = 0.008
_QUIESCENT_ROT_EXIT_RAD_S = 0.08
_QUIESCENT_TCP_M_S = 0.010
_QUIESCENT_HOLD_S = 0.15
_RAIL_V_DRIVE_CAP_M_S = 0.40
_RAIL_PREF_WEIGHT = 64.0


def hold_setpoint_from_vel_ff(
    vel_ff: np.ndarray | None,
    *,
    lin_thr_m_s: float,
    rot_thr_rad_s: float = _HOLD_ROT_THR_RAD_S,
) -> bool:
    """True if translation or rotation FF is commanding motion."""
    if vel_ff is None:
        return False
    vff = np.asarray(vel_ff, dtype=float).reshape(-1)
    if vff.size >= 3 and float(np.linalg.norm(vff[:3])) > float(lin_thr_m_s):
        return True
    if vff.size >= 6 and float(np.linalg.norm(vff[3:6])) > float(rot_thr_rad_s):
        return True
    return False


# ---------------------------------------------------------------------------
# Inner loop (hardware-free)
# ---------------------------------------------------------------------------
@dataclass
class CartesianTrackGains:
    """Outer-loop Cartesian P gains from yaml ``cartesian_track``."""

    k_task_lin: float = 10.0
    k_task_rot: float = 2.0
    max_pos_err_m: float = 0.05
    max_rot_err_rad: float = 0.35
    # First-order LPF on k*e only.  v_ff is never filtered.  0 = off.
    fb_lpf_tau_s: float = 0.0


@dataclass
class JointIkConfig:
    dt: float = 0.005
    control_frame: str = "tool"
    euler_order: str = "xyz"
    qp: QpConfig = field(default_factory=QpConfig)
    cartesian_track: CartesianTrackGains = field(default_factory=CartesianTrackGains)
    nullspace: NullspaceTaskConfig = field(default_factory=NullspaceTaskConfig)
    manipulability: ManipulabilityTaskConfig = field(default_factory=ManipulabilityTaskConfig)
    arm_angle: ArmAngleTaskConfig = field(default_factory=ArmAngleTaskConfig)
    psi_retarget: PsiRetargetConfig = field(default_factory=PsiRetargetConfig)
    ird: IrdConfig = field(default_factory=IrdConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    rail: RailLockConfig = field(default_factory=RailLockConfig)
    rail_extension: RailExtensionConfig = field(default_factory=RailExtensionConfig)
    rail_allocator: RailAllocatorConfig = field(default_factory=RailAllocatorConfig)
    v_scale: float = 0.5
    a_max_arm_rad_s2: float = 20.0
    a_max_rail_m_s2: float = 0.60
    position_margin_rad: float = 0.017
    position_margin_rail_m: float = 0.0
    control_cpu: int | None = None
    native_cpu: int | None = None
    disable_cstates: bool = False
    resync_err_rad: float = 0.10
    resync_err_rail_m: float = 0.020
    feedback_timeout_s: float = 0.050
    # Consecutive rejected/stale feedback before the loop faults.  One
    # USB/GIL hitch must coast (FA24=0, arm holds TCP) instead of aborting.
    feedback_coast_s: float = 0.30
    rt_disable_gc: bool = True
    verbose_json: bool = False
    nullspace_d_null: float = 0.0
    nullspace_d_null_adaptive: float = 1.0
    nullspace_max_qdot_frac: float = 0.2
    saturation: SaturationConfig = field(default_factory=SaturationConfig)
    # python = in-process QPIK; native = separate wbc_rt process over SHM.
    backend: str = "python"
    native_bin: str | None = None
    execution_model_path: str | None = None
    rail_refresh_dt_s: float = 0.02
    native_shm_prefix: str = "rm75_wbc"


@dataclass
class JointIkStep:
    q_send: np.ndarray
    qdot: np.ndarray
    twist_base: np.ndarray
    sigma_min: float
    manip: float
    slack_norm: float
    n_cbf_active: int
    follow_err_rad: float
    rocking_policy_tier: int = 0
    rocking_limited: bool = False
    rocking_lower_rad_s: float = -float("inf")
    rocking_upper_rad_s: float = float("inf")
    cart_err_mm: float = 0.0
    qdot_ff_norm: float = 0.0
    vel_clamped: bool = False
    acc_clamped: bool = False
    pos_clamped: bool = False
    tcp_jump_mm: float = 0.0
    rail_vel_pin: float = float("nan")
    rail_qdot_ff: float = float("nan")
    rail_q_hat_m: float = float("nan")
    rail_goal_err_m: float = float("nan")
    plan_drives_rail: bool = False
    arm_singularity_smooth: float = 1.0
    limit_activation: float = 0.0
    rail_ext_err_m: float = 0.0
    rail_ext_weight: float = 0.0
    rail_escape_active: bool = False
    psi_deg: float = float("nan")
    psi_ref_deg: float = float("nan")
    psi_retarget_score: float = float("nan")
    d_pref_m: float = float("nan")
    elbow_margin_rad: float = float("nan")
    wrist_open_rad: float = float("nan")
    family_ok: bool = True
    physical_saturated: bool = False
    rail_contrib_m_s: float = float("nan")
    arm_contrib_m_s: float = float("nan")
    rail_motion_share: float = float("nan")
    # Rail velocity the QP actually used for affine compensation, after the
    # command/measurement blend.  rail_exec_velocity_m_s is overwritten with
    # the raw worker estimate downstream, so the blended value needs its own.
    rail_exec_for_qp_m_s: float = float("nan")
    wln_scale_rail: float = float("nan")
    wln_scale_arm_max: float = float("nan")
    waste_ratio: float = float("nan")
    rail_ff_m: float = float("nan")
    rail_posture_err_m: float = float("nan")
    d_star_m: float = float("nan")
    psi_star_deg: float = float("nan")
    homotopy_s: float = float("nan")
    minmax_margin: float = float("nan")
    controller_mode: str = "qpik"
    qp_backend: str = ""
    qp_solver_status: str = "not_run"
    qp_solver_iterations: int = 0
    qp_solver_solve_ms: float = 0.0
    qp_solver_call_count: int = 0
    qp_solver_overrun: bool = False
    qp1_status: str = "not_run"
    qp2_status: str = "not_run"
    qp1_solve_ms: float = 0.0
    qp2_solve_ms: float = 0.0
    qp_assembly_ms: float = 0.0
    qp_fallback_ms: float = 0.0
    qpik_total_ms: float = 0.0
    qp2_fallback: bool = False
    box_degenerate: bool = False
    box_infeasible: bool = False
    box_excess_max: float = 0.0
    manip_active: bool = False
    qdot_qp_vs_sent_max: float = float("nan")
    dual_cancel: float = 0.0
    secondary_alpha: float = 1.0
    rail_model_twist: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))
    arm_model_twist: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))
    task_progress: float = 1.0
    task_paused: bool = False
    task_pause_reason: str = ""
    rail_base_committed: float = float("nan")
    rail_commit_authority: float = float("nan")
    rail_base_shaped: float = float("nan")
    rail_base_raw: float = float("nan")
    rail_post_committed: float = float("nan")
    rail_total_committed: float = float("nan")
    rail_pi_xi: float = float("nan")
    rail_d_ref: float = float("nan")
    rail_ref_acceleration: float = float("nan")
    rail_preview_residual: float = float("nan")

    rail_command_rx_seq: int = 0
    rail_command_processed_seq: int = 0
    rail_command_written_seq: int = 0
    rail_drive_write_seq: int = 0
    rail_command_write_mono_s: float = float("nan")
    execution_model_hash: str = ""
    execution_observer_validated: bool = False
    execution_predicted_twist: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))
    # Coarse per-stage tick profile (ms).  The loop budgets 5.0 ms but
    # measured 6.16 ms mean with only 2.1% of ticks on time, and the log had
    # no way to attribute the overrun.
    tick_inner_ms: float = float("nan")
    tick_send_ms: float = float("nan")
    tick_log_ms: float = float("nan")
    qp_kinematics_ms: float = float("nan")
    qp_collision_ms: float = float("nan")
    qp_solve_phase_ms: float = float("nan")
    native_dispatch_ms: float = float("nan")
    native_roundtrip_ms: float = float("nan")
    native_transport_ms: float = float("nan")
    qpik_alpha: float = 1.0
    qpik_beta: float = 1.0
    qpik_authority: float = 1.0
    qpik_equality_residual_max: float = float("nan")
    qpik_hard_residual_max: float = float("nan")
    qpik_anchor_valid: bool = True
    qpik_recovery_overflow: bool = False
    qpik_protected_nominal_overflow: np.ndarray = field(default_factory=lambda: np.zeros(4))
    qpik_recovery_caps: np.ndarray = field(default_factory=lambda: np.zeros(14))
    qpik_recovery_overflow_indices: tuple[int, ...] = ()
    qpik_working_slack: np.ndarray = field(default_factory=lambda: np.zeros(8))
    qpik_collision_slack: np.ndarray = field(default_factory=lambda: np.zeros(4))
    qpik_dexterity_slack: float = 0.0
    qpik_branch_slack: float = 0.0
    rail_macro_pref_v: float = 0.0
    rail_center_pref_v: float = 0.0
    arm_risk_pref_norm: float = 0.0
    arm_risk_pref: np.ndarray = field(default_factory=lambda: np.zeros(8))
    risk_direction_cosine: float = float("nan")
    path_velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    feedback_xy_raw: np.ndarray = field(default_factory=lambda: np.zeros(2))
    feedback_xy_filtered: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rail_xy_contribution: np.ndarray = field(default_factory=lambda: np.zeros(2))
    arm_xy_contribution: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rail_task_projection: float = float("nan")
    rail_arm_cancel: float = float("nan")
    rail_decomposition_error: float = 0.0
    wrist_singularity: float = float("nan")
    hard_active_constraint_ids: tuple[str, ...] = ()
    protected_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    protected_achieved: np.ndarray = field(default_factory=lambda: np.zeros(0))
    protected_residual: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scan_target: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scan_achieved: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scan_residual: np.ndarray = field(default_factory=lambda: np.zeros(2))
    fallback_level: str = "none"
    fallback_reason: str = ""
    solver_fault_latched: bool = False
    health_state: str = "NORMAL"
    arm_health: float = float("nan")
    joint_margin_rad: float = float("nan")
    wrist_margin_rad: float = float("nan")
    accepted_reference_lag_s: float = 0.0
    pre_solve_feedback_age_s: float = float("nan")
    post_solve_feedback_age_s: float = float("nan")
    rail_sat: bool = False
    rail_exec_velocity_m_s: float = float("nan")
    rail_measured_velocity_m_s: float = float("nan")
    rail_commanded_velocity_m_s: float = float("nan")
    rail_commanded_acceleration_m_s2: float = float("nan")
    rail_feedback_age_s: float = float("nan")
    a_mirror_frac: float = float("nan")
    j_mirror_frac: float = float("nan")
    last_limit_saturated: bool = False
    keep_task_weight: bool = False
    pref_slack_scale: float = 1.0
    rail_task_vel: float = float("nan")
    v_escape: float = float("nan")
    v_reach: float = float("nan")
    v_ff_rail: float = float("nan")
    u_alloc: float = float("nan")
    u_posture: float = float("nan")
    u_mid: float = float("nan")
    v_r_ref: float = float("nan")
    u_task_raw: float = float("nan")
    u_task_feasible: float = float("nan")
    u_pi_raw: float = float("nan")
    u_mid_cmd: float = float("nan")
    u_post_raw: float = float("nan")
    u_post_feasible: float = float("nan")
    u_mid_applied: float = float("nan")
    d_star_dot_cmd: float = float("nan")
    u_escape_raw: float = float("nan")
    u_escape_feasible: float = float("nan")
    escape_active: float = float("nan")
    escape_dir: float = float("nan")
    u_base: float = float("nan")
    u_feasible: float = float("nan")
    v_r_lpf: float = float("nan")
    e_d: float = float("nan")
    V_d_proxy: float = float("nan")
    j4_design_slack: float = float("nan")
    rail_box_lo: float = float("nan")
    rail_box_hi: float = float("nan")
    rail_bind_lo: float = float("nan")
    rail_bind_hi: float = float("nan")
    rail_task_vel_used: float = float("nan")
    rail_h1: float = float("nan")
    rail_h2: float = float("nan")
    rail_qdot_prev: float = float("nan")
    rail_qdot_prev2: float = float("nan")
    P_ext_trans: float = float("nan")
    comp_projected_frac: float = 0.0
    rail_coast_active: bool = False
    rail_feedback_reject_streak_s: float = 0.0
    wall_override: bool = False
    slack_zero_feasible: bool = False
    sigma_arm: float = float("nan")
    sns_scale: float = 1.0
    qdot_meas: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    v_tcp_z_actual: float = float("nan")
    a_tcp_z_plus: float = 0.0
    feedback_age_s: float = float("nan")
    feedback_velocity_valid: bool = False
    v_cmd: np.ndarray = field(default_factory=lambda: np.zeros(6))
    path_twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    feedback_twist: np.ndarray = field(default_factory=lambda: np.zeros(6))
    comfort_slack: np.ndarray = field(default_factory=lambda: np.zeros(7))
    cbf_min_dist: float = float("nan")
    cbf_pair: str = ""
    nullspace_norm: float = float("nan")
    nullspace_centering_norm: float = float("nan")
    nullspace_manip_norm: float = float("nan")
    nullspace_arm_angle_norm: float = float("nan")
    nullspace_damping_norm: float = float("nan")
    nullspace_rail_lock_norm: float = float("nan")
    sat_scale: float = float("nan")
    sec_target_norm: float = float("nan")
    post_qp_step_clamp_enabled: bool = True
    post_step_would_clamp: bool = False
    post_step_clamp_applied: bool = False
    dt_nom_s: float = float("nan")
    dt_int_s: float = float("nan")
    box_h1_s: float = float("nan")
    box_h2_s: float = float("nan")
    qdot_raw: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    qdot_pre_commit: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    qdot_committed: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    qdot_prev_used: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    qdot_prev2_used: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    box_lo: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    box_hi: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    post_step_shadow_q: np.ndarray = field(default_factory=lambda: np.full(8, np.nan))
    arm_send_mono_ns: int = 0
    rail_target_publish_mono_ns: int = 0
    rail_fa24_write_mono_ns: int = 0
    rail_encoder_sample_mono_ns: int = 0
    v_cmd_received: np.ndarray = field(default_factory=lambda: np.zeros(6))
    v_cmd_feasible: np.ndarray = field(default_factory=lambda: np.zeros(6))
    v_tcp_estimated: np.ndarray = field(default_factory=lambda: np.zeros(6))
    e_shape: np.ndarray = field(default_factory=lambda: np.zeros(6))
    e_qp: np.ndarray = field(default_factory=lambda: np.zeros(6))
    e_exec: np.ndarray = field(default_factory=lambda: np.zeros(6))
    e_shape_norm: float = 0.0
    e_qp_norm: float = 0.0
    e_exec_norm: float = 0.0
    quiescent: bool = False
    secondary_suppressed: bool = False
    command_stale: bool = False
    joint_limited: bool = False
    rail_limited: bool = False
    wall_active: bool = False


@dataclass
class TrackerStatus:
    """Pure-velocity inner-loop report.  Input is only ``v_cmd[6]``."""

    v_cmd_received: np.ndarray
    v_cmd_feasible: np.ndarray
    v_tcp_estimated: np.ndarray
    task_residual: np.ndarray
    slack_norm: float
    joint_limited: bool = False
    rail_limited: bool = False
    wall_active: bool = False
    secondary_suppressed: bool = False
    command_stale: bool = False
    step: JointIkStep | None = None


def scale_qdot_into_box(
    qdot: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Uniform task-scaling into [lo, hi]: preserve Cartesian direction.

    Per-joint ``np.clip`` would break the twist direction (Flacco SNS vs naive
    saturation).  A single ``s ∈ [0, 1]`` is applied to the whole vector.
    """
    qdot = np.asarray(qdot, dtype=float).reshape(-1).copy()
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    if qdot.shape != lo.shape or qdot.shape != hi.shape:
        return np.clip(qdot, lo, hi) if lo.shape == qdot.shape else qdot
    s = 1.0
    eps = 1.0e-12
    for i, v in enumerate(qdot):
        if v > hi[i] + eps:
            if v > eps:
                s = min(s, float(hi[i] / v))
            else:
                s = 0.0
        elif v < lo[i] - eps:
            if v < -eps:
                s = min(s, float(lo[i] / v))
            else:
                s = 0.0
    s = float(np.clip(s, 0.0, 1.0))
    return qdot * s


class JointIkController:
    """Reusable inner loop: (q_cmd, q_meas, twist) -> next joint command (rad)."""

    def __init__(self, kin: RobotKinematics, cfg: JointIkConfig | None = None) -> None:
        self.kin = kin
        self.cfg = cfg or JointIkConfig()
        self.execution_observer = None
        if self.cfg.execution_model_path:
            from .tasks.execution_observer import ExecutionObserver
            self.execution_observer = ExecutionObserver.from_file(self.cfg.execution_model_path)
        if (
            not np.isfinite(float(self.cfg.feedback_timeout_s))
            or float(self.cfg.feedback_timeout_s) <= 0.0
        ):
            raise ValueError("feedback_timeout_s must be finite and > 0")
        self.cfg.qp.euler_order = self.cfg.euler_order
        self.cfg.qp.collision = self.cfg.collision
        self.centering_task = JointCenteringTask.from_kinematics(kin, self.cfg.nullspace)
        self.manipulability_task = (
            ManipulabilityTask(kin, self.cfg.manipulability)
            if self.cfg.manipulability.k_mu > 0.0
            else None
        )
        self.arm_task = (
            ArmAngleTask(kin, self.cfg.arm_angle) if self.cfg.arm_angle.enabled else None
        )
        self.rail_task = RailLockTask(self.cfg.rail)
        self.rail_ext_task = (
            RailExtensionTask(kin, self.cfg.rail_extension)
            if self.cfg.rail_extension.enabled
            else None
        )
        if self.rail_ext_task is not None:
            self.rail_ext_task.cfg.soft_min_m = float(self.cfg.rail.soft_min_m)
            self.rail_ext_task.cfg.soft_max_m = float(self.cfg.rail.soft_max_m)
        self.posture_retarget = (
            PostureRetarget(kin, self.cfg.psi_retarget, euler_order=self.cfg.euler_order)
            if self.cfg.psi_retarget.enabled
            else None
        )
        self._rail_ext_active = True
        ird_cfg = self.cfg.ird if self.cfg.ird is not None else IrdConfig()
        self._ird = (
            try_load_ird(ird_cfg) if bool(getattr(ird_cfg, "enabled", False)) else None
        )
        if self.posture_retarget is not None:
            self.posture_retarget._ird = self._ird
        # IRD is one-shot d* at plan_scan_stroke only.  Autograd goodness
        # on this thread caused 127 ms hitches → servo FA24=0.
        self._rail_goodness = CachedRailGoodness(
            SigmaMinGoodness(kin), period_ticks=10
        )
        self._sigma_grad_rail_cached: float = 0.0
        a_max_vec = np.full(kin.nv, float(self.cfg.a_max_arm_rad_s2))
        a_max_vec[0] = float(self.cfg.a_max_rail_m_s2)
        margin_vec = np.full(kin.nv, float(self.cfg.position_margin_rad))
        margin_vec[0] = float(self.cfg.position_margin_rail_m)
        self.limits = SafetyLimits.from_kinematics(
            kin,
            v_scale=self.cfg.v_scale,
            a_max=a_max_vec,
            position_margin=margin_vec,
        )
        if self.cfg.rail.v_max_m_s is not None:
            self.limits.v_max[0] = min(
                float(self.cfg.rail.v_max_m_s),
                _RAIL_V_DRIVE_CAP_M_S,
            )
        else:
            self.limits.v_max[0] = min(
                float(self.limits.v_max[0]), _RAIL_V_DRIVE_CAP_M_S
            )
        hard_lo = float(getattr(self.cfg.rail, "hard_min_m", 0.005))
        hard_hi = float(getattr(self.cfg.rail, "hard_max_m", 0.78))
        if not (
            np.isfinite(hard_lo)
            and np.isfinite(hard_hi)
            and float(self.kin.q_lower[0]) <= hard_lo < hard_hi
            and hard_hi <= float(self.kin.q_upper[0])
        ):
            raise ValueError(
                "invalid rail hard limits: "
                f"[{hard_lo:.6f}, {hard_hi:.6f}]"
            )
        self.limits.q_lower[0] = max(float(self.limits.q_lower[0]), hard_lo)
        self.limits.q_upper[0] = min(float(self.limits.q_upper[0]), hard_hi)
        self.limits.rail_soft_min_m = float(self.cfg.rail.soft_min_m)
        self.limits.rail_soft_max_m = float(self.cfg.rail.soft_max_m)
        self.core = QpIkController(self.kin, self.limits, self.cfg.qp)
        self.core.set_q_star(self.centering_task.q_target)
        self.core.set_q_star_signs(self.centering_task.q_target)
        self.q_cmd = np.zeros(kin.nv, dtype=float)
        self._stroke_planner_warmed = False
        self._warm_up_stroke_planner()
        self._arm_task_suppressed = False
        self._centering_suppressed = False
        self._rail_posture_frozen = False
        self._manipulability_active = False
        self._box_dt_last_t: float | None = None
        self._box_h1_last: float | None = None
        self._dq_prev: np.ndarray | None = None
        alloc_cfg = getattr(self.cfg, "rail_allocator", RailAllocatorConfig())
        self.rail_allocator_cfg = alloc_cfg
        v_rail = float(self.limits.v_max[0])
        self.rail_ref_model = RailReferenceModel(
            f_c_hz=float(alloc_cfg.f_c_hz),
            a_max=float(self.cfg.a_max_rail_m_s2),
            j_max=float(getattr(alloc_cfg, "j_max_ref_m_s3", 60.0)),
            v_max=v_rail,
            reaction_s=float(alloc_cfg.reaction_s),
            soft_min_m=float(self.cfg.rail.soft_min_m),
            soft_max_m=float(self.cfg.rail.soft_max_m),
            hard_min_m=hard_lo,
            hard_max_m=hard_hi,
        )
        self.rail_base_ref_model = copy.deepcopy(self.rail_ref_model)
        self.rail_observer = RailStateObserver(
            pos_gain=float(alloc_cfg.observer_pos_gain),
            vel_gain=float(alloc_cfg.observer_vel_gain),
            vel_lpf_hz=float(alloc_cfg.observer_vel_lpf_hz),
            v_max=v_rail,
        )
        self.last_v_r_ref = 0.0
        self.last_applied_qdot = np.zeros(int(kin.nv), dtype=float)
        self.last_u_alloc = 0.0
        self.last_u_posture = 0.0
        self.last_u_mid = 0.0
        self.last_comp_projected_frac = 0.0
        self._midrange_freeze = False
        self.midranging = MidrangingController(
            kp=float(alloc_cfg.kp_mid),
            ki=float(alloc_cfg.ki_mid),
            v_max=float(alloc_cfg.u_mid_max_m_s),
            kaw=float(getattr(alloc_cfg, "kaw_mid", 8.0)),
        )
        d_rate = float(
            getattr(getattr(self.cfg, "psi_retarget", None), "d_center_rate_m_s", 0.02)
        )
        self.rail_mixer = RailCommandMixer(
            kp=float(alloc_cfg.kp_mid),
            ki=float(alloc_cfg.ki_mid),
            u_mid_max=float(alloc_cfg.u_mid_max_m_s),
            kaw=float(getattr(alloc_cfg, "kaw_mid", 8.0)),
            d_center_rate=d_rate,
        )
        self._last_mix = None
        self._last_valid_q_star: np.ndarray | None = None
        if float(getattr(self.cfg.rail_extension, "v_lpf_fc_hz", 0.0) or 0.0) <= 0.0:
            self.cfg.rail_extension.v_lpf_fc_hz = float(alloc_cfg.f_c_hz)
        self.secondary = SecondaryComposer.from_controller_parts(
            self.centering_task,
            self.arm_task,
            self.cfg.nullspace,
            manipulability=self.manipulability_task,
            rail_lock=self.rail_task,
            d_null=self.cfg.nullspace_d_null,
            adaptive_d_null_gain=self.cfg.nullspace_d_null_adaptive,
            v_max=kin.v_max,
            max_qdot_frac=self.cfg.nullspace_max_qdot_frac,
        )
        self.last_secondary_norm: float = 0.0
        self._sec_filter = SecondaryRateFilter(int(kin.nv))
        self._enabled = True
        self._quiescent = False
        self._quiet_s = 0.0
        self._cmd_quiet_s = 0.0
        self._last_tcp_est = np.zeros(6, dtype=float)
        self._u_mid_committed = 0.0
        self._u_mid_for_sec = 0.0
        self._leave_sign = 0.0
        self.last_sigma_min: float = float(self.cfg.qp.sr_damping.sigma_ref)
        self.last_slack_norm: float = 0.0
        self._slack_hold_latched: bool = False
        self._sat_scale: float = 1.0
        self.last_sat_scale: float = 1.0
        self.last_arm_rho: float = float("nan")
        self._press_z_mark: float = float("nan")
        self._press_stall_s: float = 0.0
        self._d_star_nudge_cool_s: float = 0.0
        self._family_ok: bool = True
        self._rail_mode: RailMode = self.cfg.rail.mode
        self._locked_style: LockedStyle = self.cfg.rail.locked_style
        self._configured_rail_mode: RailMode = self.cfg.rail.mode
        self._plan_drives_rail: bool = False
        self._direct_joint_ptp: bool = False
        self._ns_enter_T: float = float(
            getattr(getattr(self.cfg, "nullspace", None), "enter_fade_s", 0.6) or 0.0
        )
        self._ns_homotopy_T: float = float(
            getattr(getattr(self.cfg, "nullspace", None), "homotopy_fade_s", 0.6)
            or 0.0
        )
        self._ns_enter_t: float = 1e9
        self._ns_homotopy_open: bool = False
        self._last_post_step: dict = {}
        self._apply_rail_mode_side_effects()
        self._native = None
        if str(getattr(self.cfg, "backend", "python")).lower() == "native":
            from rm75_control.control.joint_admittance_8dof.wbc_rt.client import (
                NativeWbcClient,
            )

            self._native = NativeWbcClient(self)
            self._native.start()

    def close(self) -> None:
        """Release native worker and solver bindings before Python teardown."""
        native = getattr(self, "_native", None)
        try:
            if native is not None:
                native.shutdown()
        finally:
            self._native = None
            core = getattr(self, "core", None)
            cache = getattr(getattr(self, "kin", None), "_qp_backend_cache", {})
            owned = (getattr(core, "backend", None), getattr(core, "_backend_qp2", None))
            for key, backend in list(cache.items()):
                if any(backend is item for item in owned):
                    del cache[key]
            self.core = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def rail_mode(self) -> RailMode:
        return self._rail_mode

    def set_plan_drives_rail(self, enabled: bool) -> None:
        self._plan_drives_rail = bool(enabled)
        if self._native is not None:
            self._native.push_flags()

    def set_direct_joint_ptp(self, enabled: bool) -> None:
        self._direct_joint_ptp = bool(enabled)
        if self._native is not None:
            self._native.push_flags()

    @property
    def configured_rail_mode(self) -> RailMode:
        return self._configured_rail_mode

    @property
    def locked_style(self) -> LockedStyle:
        return self._locked_style

    @property
    def is_locked_hold(self) -> bool:
        return (
            self._rail_mode == RailMode.LOCKED
            and self._locked_style == LockedStyle.HOLD
        )

    def set_arm_task_suppressed(self, suppressed: bool) -> None:
        self._arm_task_suppressed = bool(suppressed)
        if self._native is not None:
            self._native.push_flags()

    def set_centering_suppressed(self, suppressed: bool) -> None:
        was = bool(self._centering_suppressed)
        self._centering_suppressed = bool(suppressed)
        if was and not self._centering_suppressed:
            self.begin_nullspace_enter_fade()
        if self._native is not None:
            self._native.push_flags()

    def begin_nullspace_enter_fade(self, duration_s: float | None = None) -> None:
        """C²-fade secondary gain after a switch. Do not reset or freeze ψ/d*."""

        if duration_s is not None:
            self._ns_enter_T = max(float(duration_s), 0.0)
        self._ns_enter_t = 0.0
        self._ns_homotopy_open = True

    def _nullspace_enter_scale(self, dt: float) -> float:
        enter = float(self._ns_enter_T)
        t = float(self._ns_enter_t)
        if t < enter:
            t = min(t + max(float(dt), 0.0), enter)
            self._ns_enter_t = t
        if enter <= 1e-9:
            return 1.0
        u = min(t / enter, 1.0)
        if u >= 1.0:
            return 1.0
        return float(u * u * u * (u * (6.0 * u - 15.0) + 10.0))

    def _homotopy_enter_scale(self) -> float:
        """Reference stays live; no dt scale on homotopy."""

        return 1.0

    def _posture_hold(self) -> bool:
        """Never freeze ψ/d*. Rail idle hold uses ``_quiescent`` separately."""

        return False

    def _elbow_rescue_active(self) -> bool:
        """J4 left its band, so only a rail re-split can bring it back.

        The elbow is ``acos`` of the shoulder-wrist distance, which the arm's
        own nullspace motion leaves invariant.
        """

        rt = self.posture_retarget
        if rt is None or self._rail_mode != RailMode.COUPLED:
            return False
        if float(getattr(self.cfg.psi_retarget, "elbow_rescue_alpha", 0.0)) <= 0.0:
            return False
        return bool(getattr(rt, "elbow_rescue", False))

    def _rail_posture_alpha(self, secondary_alpha: float) -> float:
        """Slack must not fade the one channel that can unwind J4."""

        alpha = float(secondary_alpha)
        if not self._elbow_rescue_active():
            return alpha
        floor = float(
            np.clip(float(self.cfg.psi_retarget.elbow_rescue_alpha), 0.0, 1.0)
        )
        return max(alpha, floor)

    def set_manipulability_active(self, active: bool) -> None:
        self._manipulability_active = bool(active) and self.manipulability_task is not None
        if self._native is not None:
            self._native.push_flags()

    def set_rail_posture_frozen(self, frozen: bool) -> None:
        """Hold mixer d* at the pinned stroke while the contact gate is closed."""

        self._rail_posture_frozen = bool(frozen)

    def set_stroke(self, d_star: float, psi_star: float) -> None:
        """Pin the planned (d*, ψ*) without searching a new scan stroke."""

        d = float(d_star)
        psi = float(psi_star)
        if self.posture_retarget is not None and np.isfinite(d):
            self.posture_retarget._d_star = d
            self.posture_retarget.d_star_m = d
            self.posture_retarget._d_center_target = d
            self.posture_retarget._planned = True
            if np.isfinite(psi):
                self.posture_retarget._psi_cmd = psi
                self.posture_retarget._psi_star = psi
                self.posture_retarget.psi_star_rad = psi
        if self.arm_task is not None and np.isfinite(psi):
            self.arm_task.set_reference(psi)
        if self.rail_ext_task is not None and np.isfinite(d):
            self.rail_ext_task.set_d_pref(d)
        if self._native is not None:
            self._native.set_stroke(
                d if np.isfinite(d) else 0.0,
                psi if np.isfinite(psi) else 0.0,
            )

    def pin_live_stroke(self) -> None:
        """Hold the current TCP/rail split so seek cannot walk the rail."""

        pose = self.kin.fk_pose(self.q_cmd)
        d_live = float(pose[1]) - float(self.q_cmd[0])
        psi_live = float("nan")
        if self.arm_task is not None:
            psi_live = float(self.arm_task.arm_angle(self.q_cmd))
        self.set_stroke(d_live, psi_live)

    def set_rail_extension_active(self, active: bool) -> None:
        self._rail_ext_active = bool(active)
        if self._native is not None:
            self._native.push_flags()

    def set_rail_extension_mode(self, mode: str) -> None:
        if self.rail_ext_task is not None:
            self.rail_ext_task.set_mode(mode)  # type: ignore[arg-type]
        if self._native is not None:
            self._native.set_rail_extension_mode(mode)

    def set_mode(self, mode: str) -> None:
        """Alias for ``set_rail_extension_mode`` (facade contract)."""
        self.set_rail_extension_mode(mode)

    def set_rail_pose_target(self, y_rail_m: float | None) -> None:
        if self.rail_ext_task is not None:
            self.rail_ext_task.set_rail_pose_target(y_rail_m)
        if self._native is not None:
            self._native.set_rail_pose_target(y_rail_m)

    def capture_rail_extension_ref(self) -> None:
        if self.rail_ext_task is not None:
            self.rail_ext_task.capture_reference(self.q_cmd)
        if self._native is not None:
            self._native.capture_rail_extension_ref()

    def _measure_box_periods(self, dt: float) -> tuple[float, float | None]:
        """Box / collapse / analyzer clock is ``dt_nom``, not wall jitter."""
        now = time.monotonic()
        prev = self._box_dt_last_t
        prev_h1 = self._box_h1_last
        self._box_dt_last_t = now
        nominal = max(float(dt), 1.0e-6)
        self._box_h1_last = nominal
        if prev is None:
            return nominal, None
        if prev_h1 is None:
            return nominal, nominal
        return nominal, float(prev_h1)

    def _commit_command_step(
        self,
        q_prev: np.ndarray,
        dt_int: float,
        dt_nom: float,
        *, certify: bool = False, integrate_mixer: bool = True,
        commit_history: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """Project ``q_cmd`` through the post-QP step box, or only shadow it.

        When ``commit_history`` is true, writes the sent ``dq/dt_int`` into
        ``core.qdot_prev``.  Prepare mode leaves committed history unchanged.
        """
        q_desired = np.asarray(self.q_cmd, dtype=float).copy()
        q_shadow, _dq_shadow, would_clamp = clamp_command_step(
            q_prev,
            q_desired,
            self._dq_prev,
            self.limits.a_max,
            dt_int,
        )
        # Shadow-only: if the clip would change the command, keep the QP
        # result unless the shadow still satisfies the Cartesian lock.
        q_final = np.asarray(q_desired, dtype=float)
        clamp_applied = False
        if would_clamp:
            period = max(float(dt_int), 1.0e-12)
            qdot_shadow = (
                np.asarray(q_shadow, dtype=float) - np.asarray(q_prev, dtype=float)
            ) / period
            hard_s, lock_s = self.core.validate_final_qdot(qdot_shadow)
            final_tol = max(
                10.0 * float(getattr(self.cfg.qp, "eps_abs", 1.0e-6)),
                1.0e-5,
            )
            if (
                np.isfinite(hard_s)
                and np.isfinite(lock_s)
                and hard_s <= final_tol
                and lock_s <= final_tol
            ):
                q_final = np.asarray(q_shadow, dtype=float)
                clamp_applied = True
        lo = np.asarray(self.limits.q_lower, dtype=float)
        hi = np.asarray(self.limits.q_upper, dtype=float)
        if lo.shape == q_final.shape and hi.shape == q_final.shape:
            q_final = np.minimum(np.maximum(q_final, lo), hi)
        publication_rejected = False
        if certify:
            candidate = (q_final - np.asarray(q_prev, dtype=float)) / max(dt_int, 1e-12)
            self.core.relax_rocking_for_final_qdot(candidate)
            hard, lock = self.core.validate_final_qdot(candidate)
            tol = max(10.0 * float(self.cfg.qp.eps_abs), 1e-5)
            if not np.isfinite([hard, lock]).all() or max(hard, lock) > tol:
                publication_rejected = True
                q_final = np.asarray(q_prev, dtype=float).copy()
        dq_final = q_final - np.asarray(q_prev, dtype=float)
        period = max(float(dt_int), 1.0e-12)
        qdot_committed = np.asarray(dq_final, dtype=float) / period
        self._pending_pub = {
            "q_cmd": np.asarray(q_final, dtype=float).copy(),
            "qdot": qdot_committed.copy(),
            "dq": np.asarray(dq_final, dtype=float).copy(),
            "period": period,
            "integrate_mixer": integrate_mixer and not publication_rejected,
        }
        if commit_history and not publication_rejected:
            self.q_cmd = np.asarray(q_final, dtype=float).copy()
            self._dq_prev = np.asarray(dq_final, dtype=float).copy()
            self.core.qdot_prev = qdot_committed.copy()
            self._record_applied_qdot(qdot_committed)
            if self.rail_mixer.pending_commit:
                self.rail_mixer.commit_final(
                    float(qdot_committed[0]), float(self.rail_base_ref_model.state.v), period,
                    integrate=integrate_mixer and not publication_rejected,
                    total_shaped=float(self.rail_ref_model.state.v),
                    brake=float(np.clip(0, self.core.last_lo_box[0], self.core.last_hi_box[0])),
                )
                self.rail_base_ref_model.commit(float(self.rail_mixer.last.u_base_committed), period)
                self.rail_ref_model.commit(float(qdot_committed[0]), period)
            else:
                self.rail_ref_model.track(float(qdot_committed[0]), period)
                self.rail_base_ref_model.track(float(qdot_committed[0]), period)
        elif publication_rejected:
            self.q_cmd = np.asarray(q_prev, dtype=float).copy()
        self._last_post_step = {
            "publication_rejected": publication_rejected,
            "would_clamp": bool(would_clamp),
            "clamp_applied": bool(clamp_applied),
            "shadow_q": np.asarray(q_shadow, dtype=float).copy(),
            "qdot_committed": qdot_committed.copy(),
        }
        return qdot_committed, bool(clamp_applied)

    def _attach_post_qp_ab(
        self,
        step: JointIkStep,
        *,
        dt_nom: float,
        dt_int: float,
        box_h1: float | None,
        box_h2: float | None,
        qdot_raw: np.ndarray,
        qdot_pre_commit: np.ndarray,
        qdot_committed: np.ndarray,
        qdot_prev_used: np.ndarray,
        qdot_prev2_used: np.ndarray,
    ) -> JointIkStep:
        """Stamp the A/B fields that the CSV / offline box check need."""
        tel = self._last_post_step or {}
        step.post_qp_step_clamp_enabled = True
        step.post_step_would_clamp = bool(tel.get("would_clamp", False))
        step.post_step_clamp_applied = bool(tel.get("clamp_applied", False))
        step.acc_clamped = bool(tel.get("clamp_applied", step.acc_clamped))
        step.dt_nom_s = float(dt_nom)
        step.dt_int_s = float(dt_int)
        step.box_h1_s = (
            float(box_h1) if box_h1 is not None and np.isfinite(box_h1) else float("nan")
        )
        step.box_h2_s = (
            float(box_h2) if box_h2 is not None and np.isfinite(box_h2) else float("nan")
        )
        step.qdot_raw = np.asarray(qdot_raw, dtype=float).copy()
        step.qdot_pre_commit = np.asarray(qdot_pre_commit, dtype=float).copy()
        step.qdot_committed = np.asarray(qdot_committed, dtype=float).copy()
        step.qdot_prev_used = np.asarray(qdot_prev_used, dtype=float).copy()
        step.qdot_prev2_used = np.asarray(qdot_prev2_used, dtype=float).copy()
        step.box_lo = np.asarray(self.core.last_lo_box, dtype=float).copy()
        step.box_hi = np.asarray(self.core.last_hi_box, dtype=float).copy()
        shadow = tel.get("shadow_q")
        step.post_step_shadow_q = (
            np.asarray(shadow, dtype=float).copy()
            if shadow is not None
            else np.full(self.kin.nv, np.nan)
        )
        return step

    def _warm_up_stroke_planner(self) -> None:
        """Import torch / IRD on the startup thread; leave planner state unused."""
        rt = self.posture_retarget
        if rt is None:
            return
        keep = {
            key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in rt.__dict__.items()
            if key not in ("kin", "cfg", "_eval", "_ird")
        }
        n_y, n_d, n_psi = rt.cfg.n_y, rt.cfg.n_d, rt.cfg.n_psi
        try:
            rt.cfg.n_y = rt.cfg.n_d = rt.cfg.n_psi = 3
            q = np.asarray(self.centering_task.q_target, dtype=float)
            if q.size != self.kin.nv or not np.all(np.isfinite(q)):
                q = np.asarray(self.q_cmd, dtype=float)
            y_c = float(self.kin.fk_placement(q).translation[1])
            rt.plan_stroke(
                q,
                y_center_m=y_c,
                amplitude_m=0.01,
                rail_lo=float(self.limits.q_lower[0]),
                rail_hi=float(self.limits.q_upper[0]),
            )
        except Exception:
            pass
        finally:
            rt.cfg.n_y, rt.cfg.n_d, rt.cfg.n_psi = n_y, n_d, n_psi
            for key, value in keep.items():
                setattr(rt, key, value.copy() if isinstance(value, np.ndarray) else value)
            self._stroke_planner_warmed = True

    def plan_scan_stroke(
        self,
        y_center_m: float,
        amplitude_m: float,
        q_rad: np.ndarray | None = None,
        *,
        apply: bool = True,
    ) -> tuple[float, float]:
        """One-shot min-max (d*, ψ*) at scan start.  Raises if infeasible.

        ``apply=False`` computes IRD and immediately drops the pin so homotopy
        stays live. ``apply=True`` still publishes d* for offline tests only.
        """
        q = self.q_cmd if q_rad is None else np.asarray(q_rad, dtype=float)
        if self.posture_retarget is None:
            y_tcp = float(self.kin.fk_placement(q).translation[1])
            d_star = y_tcp - float(q[0])
            if apply and self.rail_ext_task is not None:
                self.rail_ext_task.set_d_pref(d_star)
            return d_star, float("nan")
        d_star, psi_star = self.posture_retarget.plan_stroke(
            q,
            y_center_m=float(y_center_m),
            amplitude_m=float(amplitude_m),
            rail_lo=float(self.limits.q_lower[0]),
            rail_hi=float(self.limits.q_upper[0]),
        )
        if apply:
            if self.arm_task is not None:
                self.arm_task.set_reference(float(psi_star))
            if self.rail_ext_task is not None:
                self.rail_ext_task.set_d_pref(float(d_star))
            if self._native is not None:
                self._native.set_stroke(float(d_star), float(psi_star))
        else:
            self.release_planned_stroke()
        return float(d_star), float(psi_star)

    def release_planned_stroke(self) -> None:
        """Drop the planned d* pin so homotopy can hold the design family."""
        if self.posture_retarget is not None:
            self.posture_retarget._planned = False
        if self._native is not None:
            self._native.set_stroke(float("nan"), float("nan"))

    def _check_design_family(self, q_meas: np.ndarray) -> None:
        qn = np.asarray(self.centering_task._q_target_default, dtype=float)
        ok = design_family_ok(q_meas, qn)
        self._family_ok = bool(ok)
        if ok:
            return
        from rm75_control.kinematics.srs_ik import branch_from_q, psi_from_q

        q = np.asarray(q_meas, dtype=float).reshape(-1)
        psi_m = math.degrees(fold_psi_to_positive(psi_from_q(q)))
        psi_n = math.degrees(fold_psi_to_positive(psi_from_q(qn)))
        msg = (
            "DESIGN FAMILY MISMATCH: measured "
            f"ψ={psi_m:.1f}° branch={int(branch_from_q(q))} "
            f"J1={math.degrees(float(q[1])):+.1f}° vs design "
            f"ψ={psi_n:.1f}° branch={int(branch_from_q(qn))} "
            f"J1={math.degrees(float(qn[1])):+.1f}°"
        )
        print(f"[joint_ik] {msg}", flush=True)
        if bool(getattr(self.cfg.psi_retarget, "require_design_family", False)):
            raise ValueError(msg)

    def _latch_attractor_from_q(self, q_meas: np.ndarray) -> None:
        """Yaml signs for the branch barrier; homotopy q* starts at live q.

        Publishing the yaml photo as q* at t=0 pinned J1 to −90° while d*
        was still the live split.  Barrier signs stay on the design family
        so a planar J1≈0 start can still fold toward −90°.
        """
        q = np.asarray(q_meas, dtype=float).reshape(-1)
        if q.size != self.kin.nv or not np.all(np.isfinite(q)):
            return
        q_nominal = np.asarray(self.centering_task._q_target_default, dtype=float)
        self.core.set_q_star_signs(q_nominal)
        q_star = q.copy()
        if self.posture_retarget is not None and self.posture_retarget.q_star_rad is not None:
            qh = np.asarray(self.posture_retarget.q_star_rad, dtype=float).reshape(-1)
            if qh.size == q.size:
                q_star = qh
        self.centering_task.set_q_target(q_star)
        self.core.set_q_star(q_star.copy())
        if self.arm_task is not None:
            self.arm_task.reset(q)
        self._check_design_family(q)

    def _publish_homotopy_centering(self) -> None:
        """Always publish last-valid SRS q*.  Yaml is signs-only, never a pin at s=1."""
        if self.posture_retarget is None:
            return
        qh = self.posture_retarget.q_star_rad
        q_lo = np.asarray(self.limits.q_lower, dtype=float)
        q_hi = np.asarray(self.limits.q_upper, dtype=float)
        if q_star_srs_valid(qh, q_lo=q_lo, q_hi=q_hi):
            q_star = np.asarray(qh, dtype=float)
            self._last_valid_q_star = q_star.copy()
        elif self._last_valid_q_star is not None:
            q_star = np.asarray(self._last_valid_q_star, dtype=float)
        else:
            q_star = np.asarray(self.centering_task.q_target, dtype=float)
        self.centering_task.set_q_target(q_star)
        self.core.set_q_star(q_star)

    def _rail_mixer_is_owner(
        self,
        *,
        locked_hold: bool,
        plan_drives_rail: bool,
        failed: bool = False,
    ) -> bool:
        if failed or bool(self._direct_joint_ptp):
            return False
        return (
            self._rail_mode == RailMode.COUPLED
            and not bool(locked_hold)
            and not bool(plan_drives_rail)
        )

    def _shadow_rail_authority(
        self,
        q: np.ndarray,
        applied_rail_vel: float,
        dt: float,
        *,
        hold_reference: bool = False,
    ) -> None:
        """Keep mixer / d*_ref / v_r,ref C¹-ready while they are not the owner."""
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        pose = self.kin.fk_pose(q_arr)
        d_live = float(pose[1]) - float(q_arr[0])
        d_target = d_live
        if self.posture_retarget is not None and np.isfinite(
            float(self.posture_retarget.d_star_m)
        ):
            d_target = float(self.posture_retarget.d_star_m)
        elif (
            self.rail_ext_task is not None
            and self.rail_ext_task.d_pref_m is not None
            and np.isfinite(float(self.rail_ext_task.d_pref_m))
        ):
            d_target = float(self.rail_ext_task.d_pref_m)
        mix = self.rail_mixer.track_applied(
            d_live=d_live,
            d_star_target=d_target,
            applied_rail_vel=float(applied_rail_vel),
            dt=float(dt),
            hold_reference=hold_reference,
        )
        if abs(float(self.rail_ref_model.state.v) - float(applied_rail_vel)) > 1e-12:
            self.rail_ref_model.track(float(applied_rail_vel), float(dt))
        # This override belongs entirely to the base path. The command has
        # already been committed above; a second track() would record zero
        # acceleration for the same interval and corrupt the next jerk box.
        self.rail_base_ref_model.state = copy.deepcopy(self.rail_ref_model.state)
        self.rail_base_ref_model.last_v_lpf = float(applied_rail_vel)
        self.rail_base_ref_model._pending_v_prev = None
        self.last_v_r_ref = float(applied_rail_vel)
        self._last_mix = mix
        self.last_u_alloc = 0.0
        self.last_u_posture = 0.0
        self.last_u_mid = 0.0
        self._u_mid_for_sec = 0.0
        self._u_mid_committed = 0.0

    def _apply_mix_telemetry(self, step: JointIkStep) -> JointIkStep:
        mix = getattr(self, "_last_mix", None)
        if mix is not None:
            step.rail_base_committed = mix.u_base_committed
            step.rail_commit_authority = mix.commit_authority
            step.rail_base_shaped = mix.u_base_shaped
            step.rail_base_raw = mix.u_base
            step.rail_post_committed = mix.u_post_committed
            step.rail_total_committed = mix.u_total_committed
            step.rail_pi_xi = mix.xi
            step.rail_d_ref = mix.d_star_ref
            step.rail_ref_acceleration = self.rail_ref_model.state.a
        step.u_alloc = float(self.last_u_alloc)
        step.u_posture = float(self.last_u_posture)
        step.u_mid = float(self.last_u_mid)
        step.v_r_ref = float(self.last_v_r_ref)
        if mix is not None:
            step.dual_cancel = dual_cancel_frac(
                float(mix.u_task_feasible), float(mix.u_post_feasible)
            )
            step.u_task_raw = float(mix.u_task_raw)
            step.u_task_feasible = float(mix.u_task_feasible)
            step.u_pi_raw = float(mix.u_pi_raw)
            step.u_mid_cmd = float(mix.u_mid_cmd)
            step.u_post_raw = float(mix.u_post_raw)
            step.u_post_feasible = float(mix.u_post_feasible)
            step.u_mid_applied = float(mix.u_mid_applied)
            step.d_star_dot_cmd = float(mix.d_star_dot_cmd)
            step.u_escape_raw = float(mix.u_escape_raw)
            step.u_escape_feasible = float(mix.u_escape_feasible)
            step.escape_active = float(mix.escape_active)
            step.escape_dir = float(mix.escape_dir)
            step.u_base = float(mix.u_base)
            step.u_feasible = float(mix.u_feasible)
            step.v_r_lpf = float(getattr(self.rail_ref_model, "last_v_lpf", 0.0))
            step.e_d = float(mix.e_d)
            step.V_d_proxy = float(mix.V_d_proxy)
            if self.rail_ext_task is not None and np.isfinite(float(mix.d_star_ref)):
                step.d_pref_m = float(mix.d_star_ref)
        if self.rail_observer._initialized:
            step.rail_q_hat_m = float(self.rail_observer.q_hat)
        return step

    def reset(self, q0_rad: np.ndarray) -> None:
        self._task_paused = False
        self.q_cmd = np.asarray(q0_rad, dtype=float).copy()
        self.core.reset()
        if self.arm_task is not None:
            self.arm_task.reset(self.q_cmd)
        if self.manipulability_task is not None:
            self.manipulability_task.reset()
        self.rail_task.reset(self.q_cmd)
        if self.rail_ext_task is not None:
            self.rail_ext_task.reset(self.q_cmd)
        if self.posture_retarget is not None:
            self.posture_retarget.reset(self.q_cmd)
            if self.rail_ext_task is not None and np.isfinite(
                self.posture_retarget.d_star_m
            ):
                self.rail_ext_task.set_d_pref(float(self.posture_retarget.d_star_m))
            if self.arm_task is not None and self.posture_retarget._psi_cmd is not None:
                self.arm_task.set_reference(float(self.posture_retarget._psi_cmd))
        self._box_dt_last_t = None
        self._box_h1_last = None
        self._dq_prev = None
        self.rail_ref_model.reset(0.0)
        self.rail_base_ref_model.reset(0.0)
        self.rail_observer.reset(float(self.q_cmd[0]), 0.0)
        self.midranging.reset()
        self.rail_mixer.reset()
        self._last_mix = None
        self._last_valid_q_star = None
        self._midrange_freeze = False
        self.last_v_r_ref = 0.0
        self.last_applied_qdot = np.zeros(int(self.kin.nv), dtype=float)
        self.last_u_alloc = 0.0
        self.last_u_posture = 0.0
        self.last_u_mid = 0.0
        self.last_comp_projected_frac = 0.0
        self._direct_joint_ptp = False
        self._plan_drives_rail = False
        self._rail_posture_frozen = False
        self._ns_enter_t = 1e9
        self._ns_homotopy_open = False
        self._press_z_mark = float("nan")
        self._press_stall_s = 0.0
        self._d_star_nudge_cool_s = 0.0
        self._last_post_step = {}
        self._pending_pub = None
        self.last_slack_norm = 0.0
        self._slack_hold_latched = False
        self._sat_scale = 1.0
        self.last_sat_scale = 1.0
        self._sec_filter.reset()
        self._quiescent = False
        self._quiet_s = 0.0
        self._cmd_quiet_s = 0.0
        self._last_tcp_est = np.zeros(6, dtype=float)
        self._u_mid_committed = 0.0
        self._u_mid_for_sec = 0.0
        self._leave_sign = 0.0
        self._enabled = True
        self._apply_rail_mode_side_effects()
        self._latch_attractor_from_q(self.q_cmd)
        self._last_q_meas = np.asarray(self.q_cmd, dtype=float).copy()
        if self._native is not None:
            self._native.reset(self.q_cmd)

    def _record_applied_qdot(self, qdot: np.ndarray) -> None:
        q = np.asarray(qdot, dtype=float).reshape(-1).copy()
        self.last_applied_qdot = q

    def commit_publication(self, qdot: np.ndarray | None = None) -> None:
        """Advance committed history after both transports accept."""
        pending = getattr(self, "_pending_pub", None)
        if self._native is not None:
            if getattr(self._native, "_inflight_seq", 0):
                # A timeout hold has no acknowledged candidate. Reading SHM
                # here races the solver and can commit an unpublished pose.
                if qdot is not None:
                    self._record_applied_qdot(qdot)
                return
            # 13f1c27 synced q_cmd on every native tick.  Prepare/commit
            # defers that until both transports accept, but MOVEJ still
            # compiles from q_cmd, so the published candidate must land here.
            published = getattr(self._native, "_published_q_cmd", None)
            if published is not None:
                self.q_cmd = np.asarray(published, dtype=float).copy()
            elif getattr(self._native, "_sync_q", None) is not None:
                self._native._sync_q()
            if qdot is not None:
                applied = np.asarray(qdot, dtype=float).copy()
                self._record_applied_qdot(applied)
                self.core.commit_applied(applied)
            self._pending_pub = None
            return
        if pending:
            q_cmd = np.asarray(pending["q_cmd"], dtype=float)
            applied = np.asarray(pending["qdot"] if qdot is None else qdot, dtype=float)
            self.q_cmd = q_cmd.copy()
            self._dq_prev = np.asarray(pending["dq"], dtype=float).copy()
            self.core.commit_applied(applied)
            self._record_applied_qdot(applied)
            if pending.get("d_star_next") is not None:
                self.rail_mixer.d_star = copy.deepcopy(pending["d_star_next"])
            if pending.get("leave_sign_next") is not None:
                self._leave_sign = float(pending["leave_sign_next"])
            period = float(pending.get("period") or self.cfg.dt)
            if self.rail_mixer.pending_commit:
                self.rail_mixer.commit_final(
                    float(applied[0]), float(self.rail_base_ref_model.state.v), period,
                    integrate=bool(pending.get("integrate_mixer", True)),
                    total_shaped=float(self.rail_ref_model.state.v),
                    brake=float(np.clip(0, self.core.last_lo_box[0], self.core.last_hi_box[0])),
                )
                self.rail_base_ref_model.commit(
                    float(self.rail_mixer.last.u_base_committed), period
                )
                self.rail_ref_model.commit(float(applied[0]), period)
        self._pending_pub = None

    def abort_publication(self) -> None:
        """Drop a prepared candidate.  Committed history stays put."""
        self._pending_pub = None
        if self._native is not None:
            self._native.abort_pending()

    def live_qdot(self) -> np.ndarray:
        """Last 8-vector actually sent. Interpolator ``q̇(0)`` is this state."""
        n = int(np.asarray(self.q_cmd, dtype=float).size)
        applied = getattr(self, "last_applied_qdot", None)
        if applied is not None:
            q = np.asarray(applied, dtype=float).reshape(-1)
            if q.size == n and bool(np.isfinite(q).all()):
                return q.copy()
        prev = getattr(getattr(self, "core", None), "qdot_prev", None)
        if prev is not None:
            p = np.asarray(prev, dtype=float).reshape(-1)
            if p.size == n and bool(np.isfinite(p).all()):
                return p.copy()
        return np.zeros(n, dtype=float)

    def begin_hybrid_episode(
        self,
        q_meas: np.ndarray,
        qdot_applied: np.ndarray | None = None,
    ) -> None:
        """Preserve velocity continuity and latch yaml branch signs.

        Homotopy ``q*`` starts at the measured pose.  Barrier signs stay on
        the yaml family so a planar start can still fold toward design J1.
        """
        applied = self.core.qdot_prev if qdot_applied is None else qdot_applied
        self.core.sync_applied(applied)
        self._latch_attractor_from_q(q_meas)
        self._slack_hold_latched = False
        if self._native is not None:
            self._native.begin_hybrid_episode(q_meas, applied)

    def set_rail_mode(
        self,
        mode: RailMode | str,
        *,
        q_ref_m: float | None = None,
        locked_style: LockedStyle | str | None = None,
    ) -> None:
        if isinstance(mode, str):
            mode = RailMode(mode)
        if locked_style is not None:
            if isinstance(locked_style, str):
                locked_style = LockedStyle(locked_style)
        else:
            locked_style = self._locked_style
        same_ref = True
        if q_ref_m is not None:
            cur = getattr(self.rail_task, "q_ref", None)
            same_ref = cur is not None and abs(float(q_ref_m) - float(cur)) <= 1e-9
        if self._rail_mode == mode and self._locked_style == locked_style and same_ref:
            return
        self._rail_mode = mode
        self._locked_style = locked_style
        if q_ref_m is not None:
            if (
                mode == RailMode.LOCKED
                and self._locked_style == LockedStyle.HOLD
                and abs(float(q_ref_m) - float(self.q_cmd[0])) > 1.0e-9
            ):
                raise ValueError(
                    "locked HOLD cannot move rail to a different reference; "
                    "use a continuous RAIL_ONLY/TCP_FIXED phase first"
                )
            self.rail_task.set_reference(q_ref_m)
        elif mode == RailMode.LOCKED and self._locked_style == LockedStyle.HOLD:
            self.rail_task.reset(self.q_cmd)
        self._apply_rail_mode_side_effects()
        if self._native is not None:
            self._native.set_rail_mode(
                self._rail_mode,
                q_ref_m=q_ref_m,
                locked_style=self._locked_style,
            )

    def set_coupled(self) -> None:
        self.set_rail_mode(RailMode.COUPLED)

    def set_locked(
        self,
        style: LockedStyle | str = LockedStyle.HOLD,
        *,
        q_ref_m: float | None = None,
    ) -> None:
        self.set_rail_mode(RailMode.LOCKED, q_ref_m=q_ref_m, locked_style=style)

    def _apply_rail_mode_side_effects(self) -> None:
        self.rail_task.cfg.mode = self._rail_mode
        self.rail_task.cfg.locked_style = self._locked_style
        self.cfg.rail.mode = self._rail_mode
        self.cfg.rail.locked_style = self._locked_style

    def _pin_rail_if_locked_hold(self) -> None:
        if not self.is_locked_hold or not self.cfg.rail.lock_hard_pin:
            return
        if self.rail_task.q_ref is None:
            return
        self.q_cmd[0] = float(self.rail_task.q_ref)

    def _twist_to_base(self, twist: np.ndarray, q_for_rot: np.ndarray) -> np.ndarray:
        twist = np.asarray(twist, dtype=float)
        if self.cfg.control_frame != "tool":
            return twist
        R = self.kin.fk_placement(q_for_rot).rotation
        out = np.zeros(6, dtype=float)
        out[:3] = R @ twist[:3]
        out[3:6] = R @ twist[3:6]
        return out

    def _secondary(
        self,
        q: np.ndarray,
        qdot_ff: np.ndarray | None,
        *,
        manipulability_active: bool | float | None = None,
        centering_sigma_fade: bool = True,
        dt_s: float | None = None,
    ) -> np.ndarray:
        slack = float(self.last_slack_norm)
        target = secondary_scale_from_slack(slack, self.cfg.saturation)
        dt = float(self.cfg.dt if dt_s is None else dt_s)
        tau = float(getattr(self.cfg.saturation, "secondary_scale_tau_s", 0.10) or 0.0)
        if tau <= 1.0e-9 or dt <= 0.0:
            sat_scale = target
        else:
            alpha = min(1.0, dt / tau)
            sat_scale = float(self._sat_scale) + alpha * (target - float(self._sat_scale))
        self._sat_scale = float(sat_scale)
        self.last_sat_scale = float(sat_scale)
        qdot0 = self.secondary.compose(
            q,
            qdot_ff,
            self.core.qdot_prev,
            arm_suppressed=self._arm_task_suppressed,
            sigma_min=self.last_sigma_min,
            sigma_ref=self.cfg.qp.sr_damping.sigma_ref,
            centering_suppressed=self._centering_suppressed,
            centering_sigma_fade=centering_sigma_fade,
            manipulability_active=(
                self._manipulability_active
                if manipulability_active is None
                else manipulability_active
            ),
            soft_scale=sat_scale,
            dt_s=dt,
        )
        qdot0 = np.asarray(qdot0, dtype=float) * self._nullspace_enter_scale(dt)
        self.last_secondary_norm = float(np.linalg.norm(qdot0))
        return qdot0

    def _clip_qdot_to_box(
        self,
        q_prev: np.ndarray,
        qdot: np.ndarray,
        dt: float,
        q_meas: np.ndarray | None,
        resync_vec: np.ndarray,
        *,
        rail_locked: bool,
        rail_vel_pin: float | None,
        box_h1: float | None = None,
        box_h2: float | None = None,
        rail_lead_exempt: bool = False,
    ) -> np.ndarray:
        qdot = np.asarray(qdot, dtype=float).reshape(-1).copy()
        if qdot.shape != q_prev.shape or not np.all(np.isfinite(qdot)):
            qdot = np.zeros_like(q_prev)
        q_geom = q_meas if q_meas is not None else q_prev
        lo, hi = self.core.constraints.bounds(
            q_geom,
            dt,
            self.core.qdot_prev,
            q_meas=q_meas,
            q_cmd=q_prev,
            resync_err=resync_vec,
            rail_locked=rail_locked,
            rail_lock_vel_eps_m_s=self.cfg.rail.lock_vel_eps_m_s,
            rail_vel_pin_m_s=rail_vel_pin,
            qdot_prev2=self.core.qdot_prev2,
            j_max=self.core._j_max,
            box_h1=box_h1,
            box_h2=box_h2,
            rail_lead_exempt=rail_lead_exempt,
        )
        return scale_qdot_into_box(qdot, lo, hi)

    def _make_step(
        self,
        *,
        qdot: np.ndarray,
        twist_base: np.ndarray,
        sigma_min: float,
        manip: float,
        slack_norm: float,
        n_cbf_active: int,
        follow_err: float,
        qdot_ff_norm: float,
        vel_clamped: bool = False,
        acc_clamped: bool = False,
        pos_clamped: bool = False,
        rail_vel_pin: float | None = None,
        rail_qdot_ff: float = float("nan"),
        plan_drives_rail: bool = False,
        rail_ext_err_m: float = 0.0,
        rail_ext_weight: float = 0.0,
        mode: str = "qpik",
        failed: bool = False,
        fallback_reason: str = "",
        rail_macro_pref_v: float = 0.0,
        rail_escape_active: bool = False,
        rail_contrib_m_s: float = float("nan"),
        arm_contrib_m_s: float = float("nan"),
        rail_motion_share: float = float("nan"),
        scan_target: np.ndarray | None = None,
        scan_achieved: np.ndarray | None = None,
        scan_residual: np.ndarray | None = None,
        physical_saturated: bool = False,
        q_send: np.ndarray | None = None,
    ) -> JointIkStep:
        slack = float(slack_norm)
        self.last_slack_norm = slack if np.isfinite(slack) else 0.0
        alpha = 0.0 if failed else float(np.clip(1.0 - slack, 0.0, 1.0))
        qp_total_ms = float(getattr(self.core, "last_qp_total_ms", 0.0))
        qp2_fallback = bool(getattr(self.core, "last_qp2_fallback", False))
        pending = getattr(self, "_pending_pub", None) or {}
        send_q = self.q_cmd if q_send is None else q_send
        if q_send is None and pending.get("q_cmd") is not None:
            send_q = pending["q_cmd"]
        return JointIkStep(
            rocking_policy_tier=int(getattr(self.core, "last_rocking_policy_tier", 0)),
            rocking_limited=bool(getattr(self.core, "last_rocking_limited", False)),
            rocking_lower_rad_s=float(getattr(self.core, "last_rocking_lower_rad_s", -float("inf"))),
            rocking_upper_rad_s=float(getattr(self.core, "last_rocking_upper_rad_s", float("inf"))),
            q_send=np.asarray(send_q, dtype=float).copy(),
            qdot=np.asarray(qdot, dtype=float).copy(),
            twist_base=np.asarray(twist_base, dtype=float).copy(),
            v_cmd=np.asarray(twist_base, dtype=float).copy(),
            sigma_min=float(sigma_min),
            manip=float(manip),
            slack_norm=slack,
            n_cbf_active=int(n_cbf_active),
            follow_err_rad=float(follow_err),
            qdot_ff_norm=float(qdot_ff_norm),
            vel_clamped=bool(vel_clamped),
            acc_clamped=bool(acc_clamped),
            pos_clamped=bool(pos_clamped),
            rail_vel_pin=(
                float(rail_vel_pin) if rail_vel_pin is not None else float("nan")
            ),
            rail_qdot_ff=float(rail_qdot_ff),
            rail_q_hat_m=(
                float(self.rail_observer.q_hat)
                if self.rail_observer._initialized
                else float("nan")
            ),
            rail_goal_err_m=(
                float(self.q_cmd[0]) - float(self._last_q_meas[0])
                if getattr(self, "_last_q_meas", None) is not None
                else float("nan")
            ),
            plan_drives_rail=bool(plan_drives_rail),
            arm_singularity_smooth=self.secondary.last_arm_smooth,
            limit_activation=self.secondary.last_limit_activation,
            rail_ext_err_m=float(rail_ext_err_m),
            rail_ext_weight=float(rail_ext_weight),
            rail_escape_active=bool(rail_escape_active),
            psi_deg=(
                float(np.degrees(self.arm_task.arm_angle(self.q_cmd)))
                if self.arm_task is not None
                else float("nan")
            ),
            psi_ref_deg=(
                float(np.degrees(self.arm_task.psi_ref))
                if self.arm_task is not None and self.arm_task.psi_ref is not None
                else float("nan")
            ),
            psi_retarget_score=(
                float(self.posture_retarget.last_psi_score)
                if self.posture_retarget is not None
                else float("nan")
            ),
            d_pref_m=(
                float(self.rail_ext_task.d_pref_m)
                if self.rail_ext_task is not None and self.rail_ext_task.d_pref_m is not None
                else float("nan")
            ),
            elbow_margin_rad=(
                float(self.posture_retarget.last_elbow_margin_rad)
                if self.posture_retarget is not None
                else float("nan")
            ),
            wrist_open_rad=(
                float(self.posture_retarget.last_wrist_open_rad)
                if self.posture_retarget is not None
                else float("nan")
            ),
            family_ok=bool(self._family_ok),
            physical_saturated=bool(physical_saturated),
            rail_contrib_m_s=float(rail_contrib_m_s),
            arm_contrib_m_s=float(arm_contrib_m_s),
            rail_motion_share=float(rail_motion_share),
            wln_scale_rail=float(self.core.last_wln_scale[0]),
            wln_scale_arm_max=float(np.max(self.core.last_wln_scale[1:])),
            waste_ratio=(
                (abs(float(rail_contrib_m_s)) + abs(float(arm_contrib_m_s)))
                / max(abs(float(rail_contrib_m_s) + float(arm_contrib_m_s)), 1.0e-9)
                if np.isfinite(rail_contrib_m_s) and np.isfinite(arm_contrib_m_s)
                else float("nan")
            ),
            rail_ff_m=(
                float(getattr(self.rail_ext_task, "last_rail_ff_m", float("nan")))
                if self.rail_ext_task is not None
                else float("nan")
            ),
            rail_posture_err_m=(
                float(getattr(self.rail_ext_task, "last_track_err_m", float("nan")))
                if self.rail_ext_task is not None
                else float("nan")
            ),
            d_star_m=(
                float(self.posture_retarget.d_star_m)
                if self.posture_retarget is not None
                else float("nan")
            ),
            psi_star_deg=(
                float(np.degrees(self.posture_retarget.psi_star_rad))
                if self.posture_retarget is not None
                and np.isfinite(self.posture_retarget.psi_star_rad)
                else float("nan")
            ),
            homotopy_s=(
                float(self.posture_retarget.homotopy_s)
                if self.posture_retarget is not None
                else float("nan")
            ),
            minmax_margin=(
                float(self.posture_retarget.last_minmax_margin)
                if self.posture_retarget is not None
                else float("nan")
            ),
            controller_mode=mode,
            qp_backend=self.core.backend_name,
            qp_solver_status=self.core.last_status if mode == "qpik" else "not_run",
            qp_solver_call_count=int(self.core.solve_count) if mode == "qpik" else 0,
            qp_solver_solve_ms=qp_total_ms if mode == "qpik" else 0.0,
            qp_solver_overrun=bool(
                mode == "qpik" and qp_total_ms > 5.0
            ),
            qp1_status=(
                str(getattr(self.core, "last_qp1_status", "not_run"))
                if mode == "qpik"
                else "not_run"
            ),
            qp2_status=(
                str(getattr(self.core, "last_qp2_status", "not_run"))
                if mode == "qpik"
                else "not_run"
            ),
            qp1_solve_ms=(
                float(getattr(self.core, "last_qp1_solve_ms", 0.0))
                if mode == "qpik"
                else 0.0
            ),
            qp2_solve_ms=(
                float(getattr(self.core, "last_qp2_solve_ms", 0.0))
                if mode == "qpik"
                else 0.0
            ),
            qp_assembly_ms=(
                max(
                    qp_total_ms
                    - float(getattr(self.core, "last_qp1_solve_ms", 0.0))
                    - float(getattr(self.core, "last_qp2_solve_ms", 0.0))
                    - float(getattr(self.core, "last_fallback_ms", 0.0)),
                    0.0,
                )
                if mode == "qpik"
                else 0.0
            ),
            qp_fallback_ms=(
                float(getattr(self.core, "last_fallback_ms", 0.0))
                if mode == "qpik"
                else 0.0
            ),
            qpik_total_ms=qp_total_ms if mode == "qpik" else 0.0,
            qp2_fallback=qp2_fallback if mode == "qpik" else False,
            qpik_alpha=alpha,
            qpik_beta=1.0,
            qpik_authority=1.0,
            qpik_hard_residual_max=0.0,
            qpik_dexterity_slack=float(getattr(self.core, "last_dexterity_slack", 0.0)),
            qpik_branch_slack=float(getattr(self.core, "last_branch_slack", 0.0)),
            rail_macro_pref_v=float(rail_macro_pref_v),
            rail_decomposition_error=0.0,
            scan_target=(
                np.asarray(scan_target, dtype=float).copy()
                if scan_target is not None
                else np.zeros(2)
            ),
            scan_achieved=(
                np.asarray(scan_achieved, dtype=float).copy()
                if scan_achieved is not None
                else np.zeros(2)
            ),
            scan_residual=(
                np.asarray(scan_residual, dtype=float).copy()
                if scan_residual is not None
                else np.zeros(2)
            ),
            fallback_level="stop" if failed else "none",
            fallback_reason=fallback_reason,
            solver_fault_latched=bool(mode == "qpik" and failed),
            arm_health=float(sigma_min),
            a_mirror_frac=float(getattr(self.core, "last_a_mirror_frac", float("nan"))),
            j_mirror_frac=float(getattr(self.core, "last_j_mirror_frac", float("nan"))),
        )

    def enable(self) -> None:
        self._enabled = True
        if self._native is not None:
            self._native.enable()

    def stop(self) -> None:
        """Communication abort: zero the next command.  Not a trajectory mode."""
        self._enabled = False
        self._quiescent = True
        self._quiet_s = _QUIESCENT_HOLD_S
        self._cmd_quiet_s = _QUIESCENT_HOLD_S
        self._sec_filter.reset()
        self.midranging.reset()
        self.rail_ref_model.reset(0.0)
        self.last_v_r_ref = 0.0
        self.last_applied_qdot = np.zeros(int(self.kin.nv), dtype=float)
        self._slack_hold_latched = False
        if self._native is not None:
            self._native.stop()

    def _update_quiescent(
        self,
        twist_base: np.ndarray,
        dt: float,
        *,
        press_escape_allowed: bool = False,
    ) -> bool:
        v = np.asarray(twist_base, dtype=float).reshape(-1)
        lin = float(np.linalg.norm(v[:3])) if v.size >= 3 else 0.0
        rot = float(np.linalg.norm(v[3:6])) if v.size >= 6 else 0.0
        tcp = np.asarray(self._last_tcp_est, dtype=float).reshape(-1)
        tcp_lin = float(np.linalg.norm(tcp[:3])) if tcp.size >= 3 else 0.0
        cmd_quiet_enter = lin < _QUIESCENT_LIN_M_S and rot < _QUIESCENT_ROT_RAD_S
        cmd_active_exit = lin > _QUIESCENT_LIN_EXIT_M_S or rot > _QUIESCENT_ROT_EXIT_RAD_S
        tcp_quiet = tcp_lin < _QUIESCENT_TCP_M_S
        dt_s = max(float(dt), 0.0)
        if cmd_quiet_enter and tcp_quiet:
            self._quiet_s += dt_s
        else:
            self._quiet_s = 0.0
        if bool(press_escape_allowed):
            self._quiescent = False
            self._cmd_quiet_s = 0.0
        elif self._quiescent:
            if cmd_active_exit:
                self._quiescent = False
                self._cmd_quiet_s = 0.0
        else:
            if cmd_quiet_enter:
                self._cmd_quiet_s += dt_s
            else:
                self._cmd_quiet_s = 0.0
            if self._cmd_quiet_s + 1.0e-12 >= _QUIESCENT_HOLD_S:
                self._quiescent = True
        return self._quiescent

    def step(
        self,
        v_cmd: np.ndarray,
        stamp: float | None = None,
        *,
        q_meas: np.ndarray | None = None,
        **kwargs,
    ) -> TrackerStatus:
        """Pure-velocity inner API: ``v_cmd[6]`` plus comms stamp."""
        if self._native is not None:
            return self._native.step(v_cmd, stamp, q_meas=q_meas, **kwargs)
        stale = False
        twist = np.asarray(v_cmd, dtype=float).reshape(-1).copy()
        if twist.size != 6:
            raise ValueError("v_cmd must be a 6-vector")
        if stamp is not None and np.isfinite(float(stamp)):
            age = time.monotonic() - float(stamp)
            if age > float(self.cfg.feedback_timeout_s):
                stale = True
                twist[:] = 0.0
        if not self._enabled:
            stale = True
            twist[:] = 0.0
        inner_step = self.update(twist, q_meas=q_meas, **kwargs)
        status = TrackerStatus(
            v_cmd_received=np.asarray(inner_step.v_cmd_received, dtype=float).copy(),
            v_cmd_feasible=np.asarray(inner_step.v_cmd_feasible, dtype=float).copy(),
            v_tcp_estimated=np.asarray(inner_step.v_tcp_estimated, dtype=float).copy(),
            task_residual=np.asarray(inner_step.protected_residual, dtype=float).copy(),
            slack_norm=float(inner_step.slack_norm),
            joint_limited=bool(inner_step.joint_limited),
            rail_limited=bool(inner_step.rail_limited),
            wall_active=bool(inner_step.wall_active or inner_step.wall_override),
            secondary_suppressed=bool(inner_step.secondary_suppressed),
            command_stale=bool(stale or inner_step.command_stale),
            step=inner_step,
        )
        return status

    def update(
        self,
        twist: np.ndarray,
        dt: float | None = None,
        q_meas: np.ndarray | None = None,
        qdot_ff: np.ndarray | None = None,
        *,
        vel_ff: np.ndarray | None = None,
        pose_d: np.ndarray | None = None,
        f_ext_z: float | None = None,
        f_des_z: float | None = None,
        contact_active: bool = False,
        task_rotation_base: np.ndarray | None = None,
        task_safety_rows: tuple = (),
        rocking_axis_base=None,
        rocking_bounds=None,
        command_power_wrench_base=None,
        command_power_min_w=None,
        command_twist_rows_base=None,
        command_twist_lower=None,
        command_twist_upper=None,
        path_twist: np.ndarray | None = None,
        feedback_twist: np.ndarray | None = None,
        v_force_z: float | None = None,
        rail_exec_vel_m_s: float | None = None,
        rail_refresh_dt_s: float | None = None,
        rail_exec_smooth_m_s: float | None = None,
        dt_wall_s: float | None = None,
        command_stale: bool = False,
        seed_q_cmd: bool = False,
        commit_history: bool = True,
        auto_commit: bool = True,
        abort_prev: bool = False,
    ) -> JointIkStep:
        if self._native is not None:
            if q_meas is not None:
                self._last_q_meas = np.asarray(q_meas, dtype=float).copy()
            return self._native.update(
                twist,
                dt=dt,
                q_meas=q_meas,
                qdot_ff=qdot_ff,
                vel_ff=vel_ff,
                pose_d=pose_d,
                f_ext_z=f_ext_z,
                f_des_z=f_des_z,
                contact_active=contact_active,
                task_rotation_base=task_rotation_base,
                task_safety_rows=task_safety_rows,
                rocking_axis_base=rocking_axis_base,
                rocking_bounds=rocking_bounds,
                command_power_wrench_base=command_power_wrench_base,
                command_power_min_w=command_power_min_w,
                command_twist_rows_base=command_twist_rows_base,
                command_twist_lower=command_twist_lower,
                command_twist_upper=command_twist_upper,
                path_twist=path_twist,
                feedback_twist=feedback_twist,
                v_force_z=v_force_z,
                rail_exec_vel_m_s=rail_exec_vel_m_s,
                rail_refresh_dt_s=rail_refresh_dt_s,
                rail_exec_smooth_m_s=rail_exec_smooth_m_s,
                dt_wall_s=dt_wall_s,
                command_stale=command_stale,
                seed_q_cmd=seed_q_cmd,
                auto_commit=auto_commit,
                abort_prev=abort_prev,
            )
        del f_ext_z, f_des_z, task_safety_rows
        path_twist_arr = (
            np.asarray(path_twist, dtype=float).reshape(6)
            if path_twist is not None
            else np.zeros(6)
        )
        feedback_twist_arr = (
            np.asarray(feedback_twist, dtype=float).reshape(6)
            if feedback_twist is not None
            else np.zeros(6)
        )
        dt_nom = self.cfg.dt if dt is None else float(dt)
        if not np.isfinite(dt_nom) or dt_nom <= 0.0:
            raise ValueError("dt must be finite and > 0")
        # Box, collapse, and integrate share T = dt_nom.  Wall jitter must
        # not stretch the command step (native InnerLoop already does this).
        # Force/proxy dynamics still see the raw wall via dt_actual_s.
        _ = dt_wall_s
        dt = dt_nom
        dt_rail = dt_nom
        dt_int = float(dt)
        qdot_prev_used = np.asarray(self.core.qdot_prev, dtype=float).copy()
        qdot_prev2_used = np.asarray(self.core._qdot_prev_seen, dtype=float).copy()
        qdot_raw = np.full(self.kin.nv, np.nan)
        qdot_pre_commit = np.full(self.kin.nv, np.nan)
        box_h1: float | None = None
        box_h2: float | None = None
        q_prev = np.asarray(self.q_cmd, dtype=float).copy()
        skip_rail_rebase = bool(self._direct_joint_ptp) and bool(
            self._plan_drives_rail
        )
        if (
            self._rail_mode == RailMode.COUPLED
            and self.rail_observer._initialized
            and self.rail_observer._last_sample_t is not None
            and not skip_rail_rebase
        ):
            q_prev[0] = float(self.rail_observer.q_hat)
            self.q_cmd[0] = float(q_prev[0])
        # Prepare must not advance committed history.  Snapshot after the
        # measurement rebase so abort/restore cannot rewind the observer pin.
        _prep_snap = {
            "q_cmd": np.asarray(self.q_cmd, dtype=float).copy(),
            "qdot_prev": np.asarray(self.core.qdot_prev, dtype=float).copy(),
            "rail_ref": copy.deepcopy(self.rail_ref_model.state),
            "rail_base": copy.deepcopy(self.rail_base_ref_model.state),
            "rail_ref_lpf": float(self.rail_ref_model.last_v_lpf),
            "rail_base_lpf": float(self.rail_base_ref_model.last_v_lpf),
            "d_star": copy.deepcopy(self.rail_mixer.d_star),
            "leave_sign": float(self._leave_sign),
            "xi": float(self.rail_mixer.xi),
        }

        def _restore_committed_history() -> None:
            if commit_history:
                return
            pending = getattr(self, "_pending_pub", None)
            if pending is not None:
                pending["d_star_next"] = copy.deepcopy(self.rail_mixer.d_star)
                pending["leave_sign_next"] = float(self._leave_sign)
            self.q_cmd = np.asarray(_prep_snap["q_cmd"], dtype=float).copy()
            self.core.qdot_prev = np.asarray(_prep_snap["qdot_prev"], dtype=float).copy()
            self.rail_ref_model.state = copy.deepcopy(_prep_snap["rail_ref"])
            self.rail_base_ref_model.state = copy.deepcopy(_prep_snap["rail_base"])
            self.rail_ref_model.last_v_lpf = float(_prep_snap["rail_ref_lpf"])
            self.rail_base_ref_model.last_v_lpf = float(_prep_snap["rail_base_lpf"])
            self.rail_mixer.d_star = copy.deepcopy(_prep_snap["d_star"])
            self._leave_sign = float(_prep_snap["leave_sign"])
            self.rail_mixer.xi = float(_prep_snap["xi"])
        if q_meas is None:
            raise ValueError("q_meas is required for every Cartesian QPIK tick")
        q_state = np.asarray(q_meas, dtype=float).copy()
        if q_state.shape != (self.kin.nv,) or not np.isfinite(q_state).all():
            raise ValueError(f"q_meas must be a finite {(self.kin.nv,)} vector")
        self._last_q_meas = q_state
        follow_err = float(np.max(np.abs(q_prev - q_state)))
        twist_task = np.asarray(twist, dtype=float).reshape(-1)
        if twist_task.size != 6 or not np.isfinite(twist_task).all():
            raise ValueError("twist must be a finite 6-vector")
        if rail_exec_vel_m_s is not None and not np.isfinite(float(rail_exec_vel_m_s)):
            raise ValueError("rail_exec_vel_m_s must be finite when supplied")
        if rail_exec_smooth_m_s is not None and not np.isfinite(
            float(rail_exec_smooth_m_s)
        ):
            raise ValueError("rail_exec_smooth_m_s must be finite when supplied")
        # Hardware supplies the time-stamped worker estimate.  Offline, or
        # before the first encoder sample, use the last committed rail
        # command.  An initialized observer with v_hat=0 and no samples
        # must not masquerade as "the rail is stopped".
        if rail_exec_vel_m_s is not None:
            rail_exec_for_qp = float(rail_exec_vel_m_s)
        elif (
            self.rail_observer._initialized
            and self.rail_observer._last_sample_t is not None
        ):
            rail_exec_for_qp = float(self.rail_observer.v_hat)
        else:
            rail_exec_for_qp = float(self.core.qdot_prev[0])

        if task_rotation_base is not None:
            rotation_base_task = np.asarray(task_rotation_base, dtype=float)
            twist_base = np.concatenate(
                (
                    rotation_base_task @ twist_task[:3],
                    rotation_base_task @ twist_task[3:],
                )
            )
        else:
            twist_base = self._twist_to_base(twist_task, q_state)

        need_mass = bool(self.cfg.qp.use_mass_weighted_reg)
        if bool(getattr(self.cfg.qp, "use_cpp_kernel", True)):
            J_pre, sigma_values_pre, mass_pre = cpp_kernel.kinematics_snapshot(
                self.kin, q_state, need_mass=need_mass
            )
        else:
            J_pre = self.kin.jacobian(q_state)
            sigma_values_pre = self.kin.singular_values(J_pre)
            mass_pre = self.kin.mass_matrix(q_state) if need_mass else None
        sigma_pre = float(sigma_values_pre.min())
        sigma_arm = float(cpp_kernel.singular_values(J_pre[:, 1:]).min())
        sigma_ref = float(self.cfg.qp.sr_damping.sigma_ref)

        locked_hold = self.is_locked_hold
        rail_only = (
            self._rail_mode == RailMode.LOCKED
            and self._locked_style == LockedStyle.RAIL_ONLY
        )
        tcp_fixed = (
            self._rail_mode == RailMode.LOCKED
            and self._locked_style == LockedStyle.TCP_FIXED
        )
        if qdot_ff is not None:
            v_lim_ff = np.asarray(self.limits.v_max, dtype=float)
            qdot_ff = np.clip(np.asarray(qdot_ff, dtype=float), -v_lim_ff, v_lim_ff)

        if self._direct_joint_ptp and qdot_ff is not None:
            qdot_cmd = np.asarray(qdot_ff, dtype=float).copy()
            if rail_only:
                qdot_cmd[1:] = 0.0
            rail_ref = None
            if locked_hold:
                # 7-DoF PTP: rail is not in the plan or the send.
                qdot_cmd[0] = 0.0
                q_ref = getattr(self.rail_task, "q_ref", None)
                if q_ref is not None and np.isfinite(float(q_ref)):
                    rail_ref = float(q_ref)
            q_next = q_prev + qdot_cmd * dt
            if locked_hold:
                q_next[0] = float(q_prev[0] if rail_ref is None else rail_ref)
            else:
                q_next[0] = float(q_prev[0]) + float(qdot_cmd[0]) * float(dt_rail)
            self.q_cmd = q_next
            if dt > 1e-9:
                applied = (self.q_cmd - q_prev) / dt
                if dt_rail > 1e-9:
                    applied[0] = (
                        float(self.q_cmd[0]) - float(q_prev[0])
                    ) / float(dt_rail)
            else:
                applied = qdot_cmd
            if locked_hold:
                applied = np.asarray(applied, dtype=float).copy()
                applied[0] = 0.0
            self.core.sync_applied(applied)
            if (
                self.posture_retarget is not None
                and self._rail_mode == RailMode.COUPLED
            ):
                psi_ref, d_pref = self.posture_retarget.follow_live(
                    self.q_cmd, float(dt)
                )
                if self.arm_task is not None:
                    self.arm_task.set_reference(float(psi_ref))
                if self.rail_ext_task is not None:
                    self.rail_ext_task.set_d_pref(float(d_pref))
                self._publish_homotopy_centering()
            qdot_raw = np.asarray(qdot_cmd, dtype=float).copy()
            qdot_pre_commit = (
                np.asarray(self.q_cmd, dtype=float) - q_prev
            ) / max(float(dt), 1.0e-12)
            applied, acc_clamped = self._commit_command_step(q_prev, dt, dt_nom)
            if locked_hold:
                pin = float(q_prev[0] if rail_ref is None else rail_ref)
                self.q_cmd[0] = pin
                applied = np.asarray(applied, dtype=float).copy()
                applied[0] = 0.0
                self.core.qdot_prev[0] = 0.0
            self._shadow_rail_authority(
                self.q_cmd, float(applied[0]), float(dt_rail)
            )
            self.last_sigma_min = sigma_pre
            J = J_pre
            sigma = sigma_values_pre
            rail_ff = 0.0 if locked_hold else float(qdot_ff[0])
            return self._apply_mix_telemetry(
                self._attach_post_qp_ab(
                    self._make_step(
                        qdot=applied,
                        twist_base=twist_base,
                        sigma_min=float(sigma.min()),
                        manip=float(np.prod(sigma)),
                        slack_norm=0.0,
                        n_cbf_active=0,
                        follow_err=follow_err,
                        qdot_ff_norm=float(np.linalg.norm(qdot_ff)),
                        rail_vel_pin=rail_ff,
                        rail_qdot_ff=rail_ff,
                        plan_drives_rail=not locked_hold,
                        acc_clamped=acc_clamped,
                        mode="direct_joint_ptp",
                    ),
                    dt_nom=dt_nom,
                    dt_int=dt_int,
                    box_h1=box_h1,
                    box_h2=box_h2,
                    qdot_raw=qdot_raw,
                    qdot_pre_commit=qdot_pre_commit,
                    qdot_committed=applied,
                    qdot_prev_used=qdot_prev_used,
                    qdot_prev2_used=qdot_prev2_used,
                )
            )

        plan_drives_rail = rail_only or tcp_fixed or bool(self._plan_drives_rail)
        qdot_ff_sec = qdot_ff
        rail_vel_pin: float | None = None
        rail_qdot_ff_val = float("nan")
        if qdot_ff is not None:
            qdot_ff_arr = np.asarray(qdot_ff, dtype=float)
            v_rail = float(qdot_ff_arr[0])
            rail_qdot_ff_val = v_rail
            qdot_ff_sec = qdot_ff_arr.copy()
            qdot_ff_sec[0] = 0.0
            if plan_drives_rail:
                rail_vel_pin = v_rail

        resync_vec = np.full(self.kin.nv, float(self.cfg.resync_err_rad))
        resync_vec[0] = float(self.cfg.resync_err_rail_m)

        pose_now = self.kin.fk_pose(q_prev)
        z_now = float(pose_now[2])
        y_tcp_d = None
        tool_y_err_m = 0.0
        if pose_d is not None:
            pose_d_arr = np.asarray(pose_d, dtype=float).reshape(-1)
            if pose_d_arr.size >= 2 and np.isfinite(pose_d_arr[1]):
                y_tcp_d = float(pose_d_arr[1])
                tool_y_err_m = y_tcp_d - float(pose_now[1])

        ext_cfg = self.rail_ext_task.cfg if self.rail_ext_task is not None else None
        v_force = (
            float(v_force_z)
            if v_force_z is not None and np.isfinite(float(v_force_z))
            else float("nan")
        )
        v_min = float(getattr(ext_cfg, "press_v_force_min_m_s", 0.02))
        dz_max = float(getattr(ext_cfg, "press_dz_max_m", 0.002))
        y_thr = float(getattr(ext_cfg, "press_y_err_m", 0.005))
        stall_need = float(getattr(ext_cfg, "press_stall_s", 0.5))
        v_z_demand = v_force
        demanding = bool(
            bool(contact_active)
            and np.isfinite(v_force)
            and abs(v_z_demand) >= v_min
        )
        # Windowed stall: |Δz| over the timer, not per 5 ms tick (2 mm/tick
        # is 400 mm/s — every real press looked "stuck").
        if demanding:
            if not np.isfinite(self._press_z_mark):
                self._press_z_mark = z_now
            z_progress = abs(z_now - self._press_z_mark)
            if z_progress > dz_max:
                self._press_z_mark = z_now
                self._press_stall_s = 0.0
                z_stuck = False
            else:
                self._press_stall_s += float(dt)
                z_stuck = True
        else:
            self._press_z_mark = float("nan")
            self._press_stall_s = 0.0
            z_stuck = False
        press_stalled_timer = self._press_stall_s + 1.0e-12 >= stall_need
        has_travel = bool(
            self.rail_ext_task is not None
            and self.rail_ext_task._rail_has_open_travel(float(q_state[0]))
        )
        policy_leave = bool(
            self.rail_ext_task is not None
            and self.rail_ext_task._in_leave_band(
                float(q_state[0]), self.rail_ext_task._policy_escape_sign(float(q_state[0]))
            )
        )
        arm_starved = bool(abs(tool_y_err_m) >= y_thr)
        comfort_m = float(self.cfg.qp.joint_comfort.m_comfort_rad)
        j4_blocked = bool(
            (float(self.limits.q_upper[4]) - float(q_prev[4])) <= comfort_m
            or (float(q_prev[4]) - float(self.limits.q_lower[4])) <= comfort_m
        )
        allow_press_escape = press_escape_allowed_from_flags(
            demanding=demanding,
            has_travel=has_travel,
            press_stalled=press_stalled_timer,
            j4_blocked=j4_blocked,
            arm_starved=arm_starved,
            policy_leave=policy_leave,
        )

        lin_thr = (
            float(self.rail_ext_task.cfg.v_ff_thr_m_s)
            if self.rail_ext_task is not None
            else 0.01
        )
        del lin_thr
        self._update_quiescent(
            twist_base,
            float(dt),
            press_escape_allowed=bool(allow_press_escape),
        )
        slack_enter = float(getattr(self.cfg.saturation, "slack_enter", 0.15))
        slack_exit = float(getattr(self.cfg.saturation, "slack_exit", 0.03))
        slack_now = float(self.last_slack_norm)
        if (not self._slack_hold_latched) and slack_now >= slack_enter:
            self._slack_hold_latched = True
        elif self._slack_hold_latched and slack_now <= slack_exit:
            self._slack_hold_latched = False
        slack_high = bool(self._slack_hold_latched)
        secondary_alpha = raised_cosine_alpha(
            slack_now,
            slack_exit,
            slack_enter,
            float(sigma_pre),
            float(getattr(self.cfg.manipulability, "sigma_fade_ref", 0.12)),
        )
        if getattr(self, "_task_paused", False):
            secondary_alpha = 0.0

        if (
            self.posture_retarget is not None
            and self._rail_mode == RailMode.COUPLED
        ):
            psi_ref, d_pref = self.posture_retarget.step(
                q_prev,
                float(dt),
                rail_lo=float(self.limits.q_lower[0]),
                rail_hi=float(self.limits.q_upper[0]),
                hold_setpoint=bool(secondary_alpha <= 1e-6),
                rate_scale=float(secondary_alpha),
            )
            if self.arm_task is not None:
                self.arm_task.set_reference(float(psi_ref))
            if self.rail_ext_task is not None:
                self.rail_ext_task.set_d_pref(float(d_pref))
            self._publish_homotopy_centering()
        rail_posture_alpha = self._rail_posture_alpha(secondary_alpha)

        if (
            press_stalled_timer
            and allow_press_escape
            and bool(contact_active)
            and np.isfinite(v_force)
            and self.posture_retarget is not None
            and self.rail_ext_task is not None
            and self._d_star_nudge_cool_s <= 0.0
        ):
            y_des = y_tcp_d if y_tcp_d is not None else float(pose_now[1])
            lo, hi = self.rail_ext_task._soft_travel()
            away = self.rail_ext_task._preferred_escape_sign(float(q_prev[0]))
            delta = -away * float(self.rail_ext_task.cfg.d_star_nudge_m)
            d_new = self.posture_retarget.nudge_d_star(
                delta, y_des_m=y_des, rail_lo=lo, rail_hi=hi, dt_s=float(dt)
            )
            if np.isfinite(d_new):
                self.rail_ext_task.set_d_pref(float(d_new))
            self._d_star_nudge_cool_s = stall_need
        else:
            self._d_star_nudge_cool_s = max(
                0.0, self._d_star_nudge_cool_s - float(dt)
            )

        rail_task_vel: float | None = None
        rail_task_weight = 0.0
        rail_ext_err = 0.0
        rail_escape_active = False
        manip_weight: float | bool = self._manipulability_active
        if (
            self.rail_ext_task is not None
            and self._rail_ext_active
            and self._rail_mode == RailMode.COUPLED
        ):
            sigma_now = float(sigma_arm)
            sig_scale = 1.0
            sigma_esc_ref = max(
                sigma_ref,
                float(self.cfg.manipulability.sigma_fade_ref),
            )
            # No artificial floor: deep singularity must raise escape authority.
            if sigma_esc_ref > 1e-9 and sigma_now < sigma_esc_ref:
                sig_scale = max(sigma_now / sigma_esc_ref, 0.0)
            _g, self._sigma_grad_rail_cached = self._rail_goodness.refresh(
                q_prev, g_hint=sigma_pre
            )
            del _g
            u_max = max_limit_activation(
                q_prev,
                self.centering_task.q_mid,
                self.centering_task.half,
                activation=self.centering_task.cfg.activation,
            )
            joint_margin_frac = float(np.clip(1.0 - u_max, 0.0, 1.0))
            stroke_planned = bool(
                self.posture_retarget is not None and self.posture_retarget.planned
            )
            homing_split = False
            if self.posture_retarget is not None and not stroke_planned:
                homing_split = float(self.posture_retarget.homotopy_s) < 1.0 - 1.0e-6
            elbow_floor = float(self.cfg.qp.branch_barrier.box_activate_rad)
            if elbow_floor <= 1.0e-9:
                elbow_floor = float(self.cfg.qp.branch_barrier.activate_rad)
            block_escape = abs(float(q_prev[4])) < elbow_floor
            unload_sign = 0.0
            if (
                has_travel
                and self.posture_retarget is not None
                and np.isfinite(float(self.posture_retarget.d_star_m))
            ):
                j4_c = float(self.posture_retarget.cfg.elbow_center_rad)
                if abs(float(q_prev[4])) > j4_c:
                    y_now = float(self.kin.fk_placement(q_prev).translation[1])
                    d_live = y_now - float(q_prev[0])
                    unload_sign = float(
                        np.sign(d_live - float(self.posture_retarget.d_star_m))
                    )
            v_ext, w_ext = self.rail_ext_task(
                q_prev,
                sigma_scale=sig_scale,
                sigma_grad_rail=self._sigma_grad_rail_cached,
                vel_ff=vel_ff,
                dt_s=float(dt),
                joint_margin_frac=joint_margin_frac,
                sigma_raw=sigma_now,
                # Mid-range e_mid = (y_tcp − d*) − y_rail. SERVO_TWIST pose_d.y
                # stays at set_origin; that latch must not become y_des.
                y_tcp_d=float(pose_now[1]),
                press_escape_allowed=allow_press_escape,
                tool_y_err_m=tool_y_err_m,
                stroke_limiters=stroke_planned,
                apply_d_band=not homing_split,
                block_escape=block_escape,
                unload_sign=unload_sign,
                jacobian=J_pre,
            )
            rail_ext_err = self.rail_ext_task.last_err_m
            rail_escape_active = bool(self.rail_ext_task._escape_active)
            # Prefer projected MotionReference FF over joint-plan rail FF.
            if np.isfinite(getattr(self.rail_ext_task, "last_v_ff", float("nan"))):
                rail_qdot_ff_val = float(self.rail_ext_task.last_v_ff)
            rail_task_weight = w_ext
            # Escape (and only escape) still comes from the extension task.
            # Cartesian mid-ranging and task-axis projection own the committed
            # rail velocity below; w_ext only sets QP2 preference strength.
            if abs(float(self.rail_ext_task.last_v_escape)) > 1.0e-4:
                rail_task_vel = v_ext
            if not self._manipulability_active and sigma_esc_ref > 1e-9:
                manip_weight = smoothstep01(
                    (sigma_esc_ref - float(sigma_now)) / sigma_esc_ref
                )

        arm_qdot_pref = None
        if self._rail_mode == RailMode.COUPLED and not locked_hold:
            # The slow task feedforward is geometric. Z/rotation must not
            # create a rail source that the mid-range integrator has to cancel.
            rail_axis = np.asarray(J_pre[:3, 0], dtype=float)
            rail_norm2 = float(rail_axis @ rail_axis)
            accepted_scale = float(np.clip(getattr(self.core, "last_progress_scale", 1.0), 0.0, 1.0))
            u_alloc = (accepted_scale * float(rail_axis @ twist_base[:3]) / rail_norm2
                       if rail_norm2 > 1e-12 else 0.0)
            u_escape = 0.0
            escape_on = False
            if self.rail_ext_task is not None:
                u_escape = float(self.rail_ext_task.last_v_escape)
                cap = max(float(self.rail_allocator_cfg.u_mid_max_m_s), 0.0)
                if cap > 0.0:
                    u_escape = float(np.clip(u_escape, -cap, cap))
                escape_on = bool(self.rail_ext_task._escape_active)
            leave_raw = wall_leave_only_sign(
                float(q_state[0]),
                hard_min_m=float(self.limits.q_lower[0]),
                hard_max_m=float(self.limits.q_upper[0]),
                band_m=float(self.cfg.qp.limit_damper_band_rail_m),
            )
            stroke_planned = bool(
                self.posture_retarget is not None and self.posture_retarget.planned
            )
            if stroke_planned and self.rail_ext_task is not None:
                y_r = float(q_state[0])
                if self.rail_ext_task._in_plus_leave(y_r):
                    leave_raw = max(float(leave_raw), 1.0)
                pol = float(self.rail_ext_task._policy_escape_sign(y_r))
                if self.rail_ext_task._in_leave_band(y_r, pol):
                    if pol > 0.0:
                        leave_raw = max(float(leave_raw), 1.0)
                    elif pol < 0.0 and float(leave_raw) <= 0.0:
                        leave_raw = min(float(leave_raw), -1.0)
            leave_sign = update_leave_sign(
                leave_raw,
                x_m=float(q_state[0]),
                hard_min_m=float(self.limits.q_lower[0]),
                hard_max_m=float(self.limits.q_upper[0]),
                band_m=float(self.cfg.qp.limit_damper_band_rail_m),
                exit_eps_m=float(
                    getattr(self.rail_allocator_cfg, "leave_exit_eps_m", 0.008)
                ),
                prev_leave=float(self._leave_sign),
            )
            self._leave_sign = float(leave_sign)
            y_tcp = float(pose_now[1])
            d_live = y_tcp - float(q_state[0])
            d_target = float("nan")
            if self.posture_retarget is not None and np.isfinite(
                float(self.posture_retarget.d_star_m)
            ):
                d_target = float(self.posture_retarget.d_star_m)
            mix = self.rail_mixer.step(
                d_live=d_live,
                d_star_target=d_target,
                u_task_raw=float(u_alloc),
                u_escape_raw=float(u_escape),
                escape_explicit=escape_on,
                dt=float(dt),
                u_max=float(self.limits.v_max[0]),
                leave_sign=float(leave_sign),
                hold_d_star=bool(
                    self._rail_posture_frozen and not self._elbow_rescue_active()
                ),
                quiescent=bool(self._quiescent),
                secondary_alpha=float(rail_posture_alpha),
                in_wall=abs(float(leave_sign)) > 0.0,
                defer_commit=True,
            )
            a_arm = np.asarray(self.limits.a_max, dtype=float).reshape(-1)[1:]
            j_max_vec = self.core._j_max
            if j_max_vec is None:
                j_arm = np.full(max(self.kin.nv - 1, 1), float(self.cfg.qp.j_max_arm_rad_s3))
            else:
                j_arm = np.asarray(j_max_vec, dtype=float).reshape(-1)
                if j_arm.size > 1:
                    j_arm = j_arm[1:]
            rho_a = float(getattr(self.rail_allocator_cfg, "rho_mirror_a", 0.50))
            rho_j = float(getattr(self.rail_allocator_cfg, "rho_mirror_j", 0.30))
            a_mir, j_mir = arm_mirror_rail_limits(
                J_pre, a_arm, j_arm, rho_a=rho_a, rho_j=rho_j
            )
            if abs(float(leave_sign)) > 0.0:
                self.rail_ref_model.project_into_wall(float(leave_sign))
            v_r_ref = self.rail_ref_model.step(
                float(mix.u_feasible),
                float(dt),
                x_m=float(q_state[0]),
                a_max=a_mir,
                j_max=j_mir,
                leave_sign=float(leave_sign),
            )
            self.rail_base_ref_model.step(
                float(mix.u_base), float(dt), x_m=float(q_state[0]),
                a_max=a_mir, j_max=j_mir, leave_sign=float(leave_sign),
            )
            rail_task_vel = float(v_r_ref)
            self.last_v_r_ref = float(v_r_ref)
            self.last_u_alloc = float(u_alloc)
            self.last_u_posture = float(u_escape)
            self.last_u_mid = float(mix.u_mid_cmd)
            self._u_mid_for_sec = 0.0
            self._u_mid_committed = float(mix.u_mid_applied)
            self._last_mix = mix
        else:
            self.last_v_r_ref = (
                float(rail_task_vel) if rail_task_vel is not None else 0.0
            )
            self.last_u_alloc = 0.0
            self.last_u_posture = (
                float(self.rail_ext_task.last_v_escape)
                if self.rail_ext_task is not None
                else 0.0
            )
            self.last_u_mid = 0.0
            self._u_mid_for_sec = 0.0
            self._last_mix = None

        rail_reg_scale = 1.0
        if self.rail_ext_task is not None:
            rail_reg_scale = float(
                getattr(self.rail_ext_task, "last_d_star_reg_scale", 1.0) or 1.0
            )

        # Hard box is 5/780 mm.  Do not freeze q0 in a leave/fade band.
        rail_sat_now = bool(
            self.rail_ext_task is not None
            and bool(getattr(self.rail_ext_task, "last_limit_saturated", False))
        )
        rail_vel_pin_eff = rail_vel_pin
        rail_task_weight_eff = rail_task_weight
        if (
            self._rail_mode == RailMode.COUPLED
            and not locked_hold
            and rail_task_vel is not None
        ):
            rail_task_weight_eff = max(float(rail_task_weight_eff), _RAIL_PREF_WEIGHT)
        keep_task_weight = False
        pref_slack_scale = 1.0

        box_h1, box_h2 = self._measure_box_periods(dt_nom)
        qdot_history_before_solve = np.asarray(self.core.qdot_prev, dtype=float).copy()
        if self.core._j_max is None:
            j_max_sec = np.full(self.kin.nv, float(self.cfg.qp.j_max_arm_rad_s3))
            j_max_sec[0] = float(self.cfg.qp.j_max_rail_m_s3)
        else:
            j_max_sec = np.asarray(self.core._j_max, dtype=float).copy()
        sec_raw = self._secondary(
            q_prev,
            qdot_ff_sec,
            manipulability_active=manip_weight,
            centering_sigma_fade=not (
                self._rail_ext_active and self._rail_mode == RailMode.COUPLED
            ),
            dt_s=float(dt),
        )
        if self._rail_mode == RailMode.COUPLED and not locked_hold:
            sec_raw = np.asarray(sec_raw, dtype=float).copy()
            sec_raw[0] = 0.0
        sec_filt = self._sec_filter.step(
            sec_raw, float(dt), j_max_sec, force_target=False
        )
        frac = float(self.cfg.nullspace_max_qdot_frac)
        if frac > 0.0:
            cap = np.asarray(self.kin.v_max, dtype=float) * frac
            if cap.size == sec_filt.size:
                cap = cap.copy()
                cap[0] = float(self.limits.v_max[0])
                sec_filt = np.clip(sec_filt, -cap, cap)
                self._sec_filter.qdot = np.asarray(sec_filt, dtype=float).copy()
        self.last_secondary_norm = float(np.linalg.norm(sec_filt))
        r = self.core.step(
            q_prev,
            twist_base,
            dt,
            secondary_qdot=sec_filt,
            rocking_axis_base=rocking_axis_base,
            rocking_bounds=rocking_bounds,
            command_power_wrench_base=command_power_wrench_base,
            command_power_min_w=command_power_min_w,
            command_twist_rows_base=command_twist_rows_base,
            command_twist_lower=command_twist_lower,
            command_twist_upper=command_twist_upper,
            q_meas=q_state,
            resync_err=resync_vec,
            rail_locked=locked_hold,
            rail_lock_reg_scale=self.cfg.rail.lock_reg_scale,
            rail_reg_scale=rail_reg_scale,
            rail_lock_vel_eps_m_s=self.cfg.rail.lock_vel_eps_m_s,
            rail_vel_pin_m_s=rail_vel_pin_eff,
            zero_secondary_rail=False,
            rail_task_vel_m_s=rail_task_vel,
            rail_task_weight=rail_task_weight_eff,
            box_dt=box_h1,
            box_h1=box_h1,
            box_h2=box_h2,
            keep_task_weight=keep_task_weight,
            pref_slack_scale=pref_slack_scale,
            rail_exec_vel_m_s=rail_exec_for_qp,
            rail_refresh_dt_s=(rail_refresh_dt_s if rail_refresh_dt_s is not None
                               else float(self.cfg.rail_refresh_dt_s)),
            rail_slow_box=(self.rail_ref_model.last_command_bounds
                           if self._rail_mixer_is_owner(
                               locked_hold=locked_hold, plan_drives_rail=plan_drives_rail)
                           else None),
            jacobian=J_pre,
            sigma=sigma_values_pre,
            mass_matrix=mass_pre,
            kinematics_ready=True,
            rail_open_travel=bool(
                self._rail_mode == RailMode.COUPLED
                and has_travel
                and not locked_hold
            ),
            arm_qdot_pref=arm_qdot_pref,
            commit_history=commit_history,
        )

        qdot_out = np.asarray(r.qdot, dtype=float).copy()
        qdot_raw = qdot_out.copy()
        failed = bool(self.core.last_failed)
        fallback_reason = "qp_failed" if failed else ""
        if qdot_out.shape != q_prev.shape or not np.all(np.isfinite(qdot_out)):
            qdot_out = np.zeros_like(q_prev)
            failed = True
            fallback_reason = "final_qdot_nonfinite_or_bad_shape"
        if failed:
            qdot_out = np.zeros_like(q_prev)
            self.q_cmd = np.asarray(q_prev, dtype=float).copy()
            self.core.qdot_prev = np.asarray(qdot_history_before_solve, dtype=float).copy()
            qdot_pre_commit = qdot_out.copy()
            acc_clamped = False
            if commit_history and not self._rail_mixer_is_owner(
                locked_hold=locked_hold,
                plan_drives_rail=plan_drives_rail,
                failed=True,
            ):
                self._shadow_rail_authority(
                    self.q_cmd, float(qdot_out[0]), float(dt_rail), hold_reference=True
                )
            step = self._apply_mix_telemetry(
                self._attach_post_qp_ab(
                    self._make_step(
                        qdot=qdot_out,
                        twist_base=twist_base,
                        sigma_min=r.sigma_min,
                        manip=r.manip,
                        slack_norm=r.slack_norm,
                        n_cbf_active=r.n_cbf_active,
                        follow_err=follow_err,
                        qdot_ff_norm=(
                            float(np.linalg.norm(qdot_ff))
                            if qdot_ff is not None
                            else 0.0
                        ),
                        rail_vel_pin=rail_vel_pin_eff,
                        rail_qdot_ff=rail_qdot_ff_val,
                        plan_drives_rail=bool(plan_drives_rail),
                        rail_ext_err_m=rail_ext_err,
                        rail_ext_weight=rail_task_weight,
                        failed=True,
                        acc_clamped=acc_clamped,
                        fallback_reason=str(getattr(self.core, "last_status", "") or "qp1_uncertified"),
                        rail_macro_pref_v=(
                            float(rail_task_vel) if rail_task_vel is not None else 0.0
                        ),
                        rail_escape_active=rail_escape_active,
                    ),
                    dt_nom=dt_nom,
                    dt_int=dt_int,
                    box_h1=box_h1,
                    box_h2=box_h2,
                    qdot_raw=qdot_raw,
                    qdot_pre_commit=qdot_pre_commit,
                    qdot_committed=qdot_out,
                    qdot_prev_used=qdot_prev_used,
                    qdot_prev2_used=qdot_prev2_used,
                )
            )
            step.secondary_alpha = float(secondary_alpha)
            step.task_progress = 0.0
            self._task_paused = True
            step.task_paused = True
            step.task_pause_reason = str(getattr(self.core, "last_status", "") or "qp1_uncertified")
            step.fallback_level = "stop"
            step.solver_fault_latched = True
            # A rejected task still has a request and a physically meaningful
            # braking contribution. Never publish empty residuals or zero
            # placeholders that look like successful tracking.
            step.v_cmd_received = np.asarray(twist_base, dtype=float).copy()
            step.v_cmd_feasible = np.zeros(6)
            step.rail_model_twist = J_pre[:, 0] * rail_exec_for_qp
            step.arm_model_twist = J_pre[:, 1:] @ qdot_out[1:]
            step.v_tcp_estimated = step.rail_model_twist + step.arm_model_twist
            step.protected_target = step.v_cmd_received.copy()
            step.protected_achieved = step.v_tcp_estimated.copy()
            step.protected_residual = step.protected_target - step.protected_achieved
            step.qpik_working_slack = step.protected_residual.copy()
            step.e_shape = step.v_cmd_received.copy()
            step.e_qp = -step.v_tcp_estimated
            step.e_exec = J_pre @ qdot_out - step.v_tcp_estimated
            step.e_shape_norm = float(np.linalg.norm(step.e_shape))
            step.e_qp_norm = float(np.linalg.norm(step.e_qp))
            step.e_exec_norm = float(np.linalg.norm(step.e_exec))
            step.rail_exec_for_qp_m_s = float(rail_exec_for_qp)
            step.rail_xy_contribution = step.rail_model_twist[:2].copy()
            step.arm_xy_contribution = step.arm_model_twist[:2].copy()
            step.qpik_equality_residual_max = float(np.max(np.abs(step.e_qp)))
            _restore_committed_history()
            return step
        else:
            qdot_certified = qdot_out.copy()
            q_candidate = q_prev + qdot_out * dt
            margin = np.asarray(self.limits.position_margin, dtype=float)
            if np.any(q_candidate < self.limits.q_lower + margin - 1.0e-9) or np.any(
                q_candidate > self.limits.q_upper - margin + 1.0e-9
            ):
                qdot_out = self._clip_qdot_to_box(
                    q_prev, qdot_out, dt, q_state, resync_vec,
                    rail_locked=locked_hold, rail_vel_pin=rail_vel_pin_eff,
                    box_h1=box_h1, box_h2=box_h2,
                    rail_lead_exempt=(
                        abs(float(q_prev[0]) - float(q_state[0]))
                        > float(self.cfg.resync_err_rail_m)
                    ),
                )
                fallback_reason = fallback_reason or "projected_into_velocity_box"

        # Do NOT shape qdot_out[0] here to "match the rail servo bandwidth".
        # Whatever is written here becomes core.qdot_prev below, which is the
        # base of the QP acceleration box and the jerk box — a first-order
        # filter therefore multiplies those limits by its own alpha instead
        # of just smoothing.
        q_next = q_prev + qdot_out * dt
        self.q_cmd = q_next
        self.core.qdot_prev = qdot_out.copy()

        # When ``dt_wall_s`` is supplied, ``dt == dt_rail`` and this is a
        # no-op.  Kept so a caller that still passes only nominal ``dt``
        # does not leave the rail one period behind the servo.
        self.q_cmd[0] = float(self.q_cmd[0]) + float(qdot_out[0]) * (
            float(dt_rail) - float(dt)
        )

        # At the command floor, refuse to jog back into the switch.
        lo0 = float(self.limits.q_lower[0])
        hi0 = float(self.limits.q_upper[0])
        self.q_cmd[0] = float(np.clip(self.q_cmd[0], lo0, hi0))
        if self.q_cmd[0] <= lo0 + 1.0e-4 and self.core.qdot_prev[0] < 0.0:
            self.q_cmd[0] = lo0
            self.core.qdot_prev[0] = 0.0
        elif self.q_cmd[0] >= hi0 - 1.0e-4 and self.core.qdot_prev[0] > 0.0:
            self.q_cmd[0] = hi0
            self.core.qdot_prev[0] = 0.0
        if plan_drives_rail and qdot_ff is not None and dt_rail > 1e-9:
            v_rail = float(np.asarray(qdot_ff)[0])
            y = float(q_prev[0] + v_rail * float(dt_rail))
            y_lo = float(self.limits.q_lower[0])
            y_hi = float(self.limits.q_upper[0])
            self.q_cmd[0] = float(np.clip(y, y_lo, y_hi))
            self.core.qdot_prev[0] = (self.q_cmd[0] - q_prev[0]) / float(dt_rail)
            if rail_only:
                self.q_cmd[1:] = q_prev[1:]
                self.core.qdot_prev[1:] = 0.0
        else:
            self._pin_rail_if_locked_hold()
        qdot_out = self.core.qdot_prev.copy()
        if plan_drives_rail and qdot_ff is not None:
            qdot_out[0] = float(np.asarray(qdot_ff)[0])
            if rail_only:
                qdot_out[1:] = 0.0

        rocking_before_rewrite = {name:getattr(self.core,name) for name in
            ('last_rocking_policy_tier','last_rocking_limited','last_rocking_lower_rad_s','last_rocking_upper_rad_s')}
        self.core.relax_rocking_for_final_qdot(qdot_out)
        final_hard_violation, final_task_lock_violation = (
            self.core.validate_final_qdot(qdot_out)
        )
        self.core.last_final_hard_violation = float(final_hard_violation)
        self.core.last_final_task_lock_violation = float(final_task_lock_violation)
        final_tol = max(
            10.0 * float(getattr(self.cfg.qp, "eps_abs", 1.0e-6)),
            1.0e-5,
        )
        if (
            not np.isfinite(final_hard_violation)
            or not np.isfinite(final_task_lock_violation)
            or final_hard_violation > final_tol
            or final_task_lock_violation > final_tol
        ):
            # A limiter/lead rewrite is not allowed to break QP1.  If this
            # tick already has a certified QP command, publish that instead
            # of stopping; stop only when no certified command exists.
            for name,value in rocking_before_rewrite.items():setattr(self.core,name,value)
            hard_qp, lock_qp = self.core.validate_final_qdot(qdot_certified)
            if (
                np.isfinite(hard_qp)
                and np.isfinite(lock_qp)
                and hard_qp <= final_tol
                and lock_qp <= final_tol
            ):
                fallback_reason = (
                    fallback_reason or "limiter_rewrite_rejected_keep_qp"
                )
                qdot_out = qdot_certified.copy()
                self.q_cmd = q_prev + qdot_out * dt
                self.core.qdot_prev = qdot_out.copy()
                self.core.last_final_hard_violation = float(hard_qp)
                self.core.last_final_task_lock_violation = float(lock_qp)
            else:
                failed = True
                fallback_reason = (
                    "final_publication_certificate_failed:"
                    f"hard={final_hard_violation:.3e},"
                    f"task_lock={final_task_lock_violation:.3e}"
                )
                self.q_cmd = q_prev.copy()
                self.core.qdot_prev = qdot_history_before_solve.copy()
                qdot_out = np.zeros_like(q_prev)
        self.last_sigma_min = r.sigma_min
        self.last_arm_rho = float(r.sigma_min)
        qdot_pre_commit = qdot_out.copy()
        qdot_out, acc_clamped = self._commit_command_step(
            q_prev, dt, dt_nom, certify=not failed, integrate_mixer=not failed,
            commit_history=commit_history,
        )
        if self._last_post_step.get("publication_rejected", False):
            failed = True
            fallback_reason = "final_publication_infeasible_coordinated_brake"
        if commit_history and not self._rail_mixer_is_owner(
            locked_hold=locked_hold,
            plan_drives_rail=plan_drives_rail,
        ):
            self._shadow_rail_authority(
                self.q_cmd, float(qdot_out[0]), float(dt_rail)
            )
        _restore_committed_history()
        # Decompose achieved linear velocity into rail vs arm along primary motion.
        J_fin = J_pre
        qdot_arr = np.asarray(qdot_out, dtype=float)
        twist_rail = J_fin[:, 0] * float(rail_exec_for_qp)
        twist_arm = J_fin[:, 1:] @ qdot_arr[1:]
        motion_dir = np.asarray(twist_base[:3], dtype=float)
        if vel_ff is not None:
            vff = np.asarray(vel_ff, dtype=float).reshape(-1)
            if vff.size >= 3 and float(np.linalg.norm(vff[:3])) > 1e-6:
                motion_dir = vff[:3].astype(float)
        n_dir = float(np.linalg.norm(motion_dir))
        if n_dir <= 1e-9:
            # Idle ticks have no commanded direction, which used to blank the
            # whole split for the entire release window — exactly where the
            # TCP leak lives.  The rail's own TCP axis is always defined and
            # is the axis the leak shows up on.
            rail_axis = np.asarray(J_fin[:3, 0], dtype=float)
            n_axis = float(np.linalg.norm(rail_axis))
            if n_axis > 1e-9:
                motion_dir = rail_axis
                n_dir = n_axis
        if n_dir > 1e-9:
            u = motion_dir / n_dir
            rail_contrib = float(np.dot(twist_rail[:3], u))
            arm_contrib = float(np.dot(twist_arm[:3], u))
            denom = abs(rail_contrib) + abs(arm_contrib)
            rail_share = (abs(rail_contrib) / denom) if denom > 1e-9 else float("nan")
        else:
            rail_contrib = float("nan")
            arm_contrib = float("nan")
            rail_share = float("nan")
        # Keep qpik_scan_* alive: primary linear motion des/achieved/residual (m).
        scan_t = np.array(
            [float(twist_base[0]), float(twist_base[1])], dtype=float
        )
        scan_a = np.array(
            [
                float(twist_rail[0] + twist_arm[0]),
                float(twist_rail[1] + twist_arm[1]),
            ],
            dtype=float,
        )
        q_now = np.asarray(self.q_cmd, dtype=float)
        near_arm_m = float(getattr(self.cfg.qp, "near_arm_margin_rad", 0.08))
        near_arm = bool(
            np.any(q_now[1:] < self.limits.q_lower[1:] + near_arm_m)
            or np.any(q_now[1:] > self.limits.q_upper[1:] - near_arm_m)
        )
        physical_saturated = bool(near_arm)
        step = self._make_step(
            qdot=qdot_out,
            twist_base=twist_base,
            sigma_min=r.sigma_min,
            manip=r.manip,
            slack_norm=r.slack_norm,
            n_cbf_active=r.n_cbf_active,
            follow_err=follow_err,
            qdot_ff_norm=float(np.linalg.norm(qdot_ff)) if qdot_ff is not None else 0.0,
            rail_vel_pin=rail_vel_pin_eff,
            rail_qdot_ff=rail_qdot_ff_val,
            plan_drives_rail=bool(plan_drives_rail),
            rail_ext_err_m=rail_ext_err,
            rail_ext_weight=rail_task_weight,
            failed=failed,
            acc_clamped=acc_clamped,
            fallback_reason=fallback_reason,
            rail_macro_pref_v=(
                float(rail_task_vel) if rail_task_vel is not None else 0.0
            ),
            rail_escape_active=rail_escape_active,
            rail_contrib_m_s=rail_contrib,
            arm_contrib_m_s=arm_contrib,
            rail_motion_share=rail_share,
            scan_target=scan_t,
            scan_achieved=scan_a,
            scan_residual=scan_t - scan_a,
            physical_saturated=physical_saturated,
        )
        actual_task_twist = twist_rail + twist_arm
        actual_task_residual = np.asarray(twist_base, dtype=float) - actual_task_twist
        step.protected_target = np.asarray(twist_base, dtype=float).copy()
        step.protected_achieved = np.asarray(actual_task_twist, dtype=float).copy()
        step.protected_residual = np.asarray(actual_task_residual, dtype=float).copy()
        step.qpik_working_slack = np.asarray(actual_task_residual, dtype=float).copy()
        step.qpik_equality_residual_max = float(
            getattr(self.core, "last_final_task_lock_violation", 0.0)
        )
        step.rail_model_twist = np.asarray(twist_rail).copy()
        step.arm_model_twist = np.asarray(twist_arm).copy()
        step.qpik_hard_residual_max = float(
            getattr(self.core, "last_final_hard_violation", 0.0)
        )
        step.rail_xy_contribution = np.asarray(twist_rail[:2], dtype=float).copy()
        step.arm_xy_contribution = np.asarray(twist_arm[:2], dtype=float).copy()
        step.rail_exec_velocity_m_s = float(rail_exec_for_qp)
        step.rail_exec_for_qp_m_s = float(rail_exec_for_qp)
        if rail_exec_vel_m_s is not None:
            step.rail_measured_velocity_m_s = float(rail_exec_vel_m_s)
        if rail_exec_smooth_m_s is not None:
            step.rail_commanded_velocity_m_s = float(rail_exec_smooth_m_s)
        step.qp_solver_overrun = bool(getattr(self.core, "last_qp_overrun", False))
        step.qp1_status = qp_status_name(
            getattr(self.core, "last_qp1_status", step.qp1_status)
        )
        step.qp2_status = qp_status_name(
            getattr(self.core, "last_qp2_status", step.qp2_status)
        )
        step.qp_solver_iterations = int(
            getattr(self.core, "last_qp1_iter", 0)
        ) + int(getattr(self.core, "last_qp2_iter", 0))
        step.qp2_fallback = bool(getattr(self.core, "last_qp2_fallback", False))
        excess, deg, inf, _subst = measure_qdot_box(
            qdot_arr,
            getattr(self.core, "last_lo_box", np.full(8, np.nan)),
            getattr(self.core, "last_hi_box", np.full(8, np.nan)),
        )
        step.box_excess_max = float(excess)
        step.box_degenerate = bool(deg)
        step.box_infeasible = bool(inf)
        step.manip_active = bool(getattr(self, "_manipulability_active", False))
        raw = np.asarray(qdot_raw, dtype=float).reshape(-1)
        sent = np.asarray(qdot_arr, dtype=float).reshape(-1)
        n = min(raw.size, sent.size)
        step.qdot_qp_vs_sent_max = (
            float(np.max(np.abs(raw[:n] - sent[:n]))) if n else 0.0
        )
        mix_now = getattr(self, "_last_mix", None)
        if mix_now is not None:
            step.dual_cancel = dual_cancel_frac(
                float(mix_now.u_task_feasible), float(mix_now.u_post_feasible)
            )
        step.secondary_alpha = float(secondary_alpha)
        step.rail_sat = bool(rail_sat_now)
        step.last_limit_saturated = bool(
            self.rail_ext_task is not None
            and self.rail_ext_task.last_limit_saturated
        )
        step.keep_task_weight = bool(keep_task_weight)
        step.pref_slack_scale = float(pref_slack_scale)
        step.rail_task_vel = (
            float(rail_task_vel) if rail_task_vel is not None else float("nan")
        )
        step.rail_box_lo = float(getattr(self.core, "last_rail_box_lo", float("nan")))
        step.rail_box_hi = float(getattr(self.core, "last_rail_box_hi", float("nan")))
        step.rail_bind_lo = float(getattr(self.core, "last_rail_bind_lo", float("nan")))
        step.rail_bind_hi = float(getattr(self.core, "last_rail_bind_hi", float("nan")))
        step.rail_task_vel_used = float(
            getattr(self.core, "last_rail_task_vel_used", step.rail_task_vel)
        )
        step.rail_h1 = float(getattr(self.core, "last_rail_h1", float("nan")))
        step.rail_h2 = float(getattr(self.core, "last_rail_h2", float("nan")))
        step.rail_qdot_prev = float(getattr(self.core, "last_rail_qdot_prev", float("nan")))
        step.rail_qdot_prev2 = float(
            getattr(self.core, "last_rail_qdot_prev2", float("nan"))
        )
        if self.rail_ext_task is not None:
            step.v_escape = float(self.rail_ext_task.last_v_escape)
            step.v_reach = float(self.rail_ext_task.last_v_reach)
            step.v_ff_rail = float(self.rail_ext_task.last_v_ff)
        step.u_alloc = float(self.last_u_alloc)
        step.u_posture = float(self.last_u_posture)
        step.u_mid = float(self.last_u_mid)
        step.v_r_ref = float(self.last_v_r_ref)
        step.comp_projected_frac = float(
            getattr(self.core, "last_comp_projected_frac", self.last_comp_projected_frac)
        )
        self.last_comp_projected_frac = float(step.comp_projected_frac)
        step.wall_override = bool(self.rail_ref_model.last_wall_override)
        step.slack_zero_feasible = bool(
            getattr(self.core, "last_zero_slack_feasible", False)
        )
        step.sigma_arm = float(sigma_arm)
        step.sns_scale = float(getattr(self.core, "last_sns_scale", 1.0))
        step.v_cmd = np.asarray(twist_base, dtype=float).reshape(6).copy()
        step.path_twist = np.asarray(path_twist_arr, dtype=float).reshape(6).copy()
        step.feedback_twist = np.asarray(
            feedback_twist_arr, dtype=float
        ).reshape(6).copy()
        comfort = getattr(self.core, "last_comfort_slack", None)
        if comfort is not None:
            step.comfort_slack = np.asarray(comfort, dtype=float).reshape(-1)[:7]
        step.cbf_min_dist = float(
            getattr(self.core, "last_cbf_min_dist", float("nan"))
        )
        step.cbf_pair = str(getattr(self.core, "last_cbf_pair", "") or "")
        step.nullspace_norm = float(self.last_secondary_norm)
        step.nullspace_centering_norm = float(self.secondary.last_centering_norm)
        step.nullspace_manip_norm = float(self.secondary.last_manip_norm)
        step.nullspace_arm_angle_norm = float(self.secondary.last_arm_angle_norm)
        step.nullspace_damping_norm = float(self.secondary.last_damping_norm)
        step.nullspace_rail_lock_norm = float(self.secondary.last_rail_lock_norm)
        step.sat_scale = float(self.last_sat_scale)
        step.sec_target_norm = float(np.linalg.norm(self._sec_filter.target))
        lock_jac = np.asarray(
            getattr(self.core, "last_lock_jacobian", J_fin), dtype=float
        )
        lock_vel = np.asarray(
            getattr(self.core, "last_lock_velocity", twist_base), dtype=float
        ).reshape(-1)
        if lock_vel.size != 6:
            lock_vel = np.asarray(twist_base, dtype=float).reshape(6)
        if lock_jac.shape == J_fin.shape:
            v_qp_lock = lock_jac @ np.asarray(qdot_arr, dtype=float)
        else:
            v_qp_lock = np.asarray(J_fin, dtype=float) @ np.asarray(qdot_arr, dtype=float)
        v_qp_cmd = np.asarray(J_fin, dtype=float) @ np.asarray(qdot_arr, dtype=float)
        v_tcp_est = np.asarray(twist_rail, dtype=float) + np.asarray(
            twist_arm, dtype=float
        )
        accepted = np.asarray(actual_task_twist, dtype=float).reshape(6)
        e_shape = np.asarray(twist_base, dtype=float) - accepted
        e_qp = lock_vel - v_qp_lock
        e_exec = v_qp_cmd - v_tcp_est
        step.v_cmd_received = np.asarray(twist_base, dtype=float).reshape(6).copy()
        step.v_cmd_feasible = accepted.reshape(6).copy()
        step.task_progress = 0.0 if failed else float(self.core.last_progress_scale)
        self._task_paused = bool(failed)
        step.task_paused = bool(failed)
        step.task_pause_reason = str(fallback_reason) if failed else ""
        if np.isfinite(self.core.last_preview_velocity).all():
            future = J_fin[:, 0] * float(qdot_out[0]) + J_fin[:, 1:] @ self.core.last_preview_velocity
            step.rail_preview_residual = float(np.max(np.abs(future - step.v_cmd_feasible)))
        step.v_tcp_estimated = v_tcp_est.reshape(6).copy()
        step.e_shape = e_shape.reshape(6).copy()
        step.e_qp = e_qp.reshape(6).copy()
        step.e_exec = e_exec.reshape(6).copy()
        step.e_shape_norm = float(np.linalg.norm(e_shape))
        step.e_qp_norm = float(np.linalg.norm(e_qp))
        step.e_exec_norm = float(np.linalg.norm(e_exec))
        step.quiescent = bool(self._quiescent)
        step.secondary_suppressed = bool(self._quiescent or slack_high)
        step.command_stale = bool(command_stale)
        lo_box = np.asarray(self.core.last_lo_box, dtype=float)
        hi_box = np.asarray(self.core.last_hi_box, dtype=float)
        qdot_chk = np.asarray(qdot_arr, dtype=float)
        if lo_box.size == qdot_chk.size and hi_box.size == qdot_chk.size:
            arm_hit = np.any(
                (qdot_chk[1:] <= lo_box[1:] + 1.0e-9)
                | (qdot_chk[1:] >= hi_box[1:] - 1.0e-9)
            )
            rail_hit = bool(
                qdot_chk[0] <= lo_box[0] + 1.0e-9 or qdot_chk[0] >= hi_box[0] - 1.0e-9
            )
            step.joint_limited = bool(arm_hit or physical_saturated)
            step.rail_limited = bool(rail_hit or rail_sat_now)
        else:
            step.joint_limited = bool(physical_saturated)
            step.rail_limited = bool(rail_sat_now)
        step.wall_active = bool(
            step.wall_override or abs(float(getattr(self, "_leave_sign", 0.0))) > 0.0
        )
        self._last_tcp_est = v_tcp_est.reshape(6).copy()
        self._apply_mix_telemetry(step)
        mix = getattr(self, "_last_mix", None)
        if mix is not None:
            self._u_mid_committed = float(mix.u_mid_applied)
            step.u_task_raw = float(mix.u_task_raw)
            step.u_task_feasible = float(mix.u_task_feasible)
            step.u_pi_raw = float(mix.u_pi_raw)
            step.u_mid_cmd = float(mix.u_mid_cmd)
            step.u_post_raw = float(mix.u_post_raw)
            step.u_post_feasible = float(mix.u_post_feasible)
            step.u_mid_applied = float(mix.u_mid_applied)
            step.d_star_dot_cmd = float(mix.d_star_dot_cmd)
            step.u_escape_raw = float(mix.u_escape_raw)
            step.u_escape_feasible = float(mix.u_escape_feasible)
            step.escape_active = float(mix.escape_active)
            step.escape_dir = float(mix.escape_dir)
            step.u_base = float(mix.u_base)
            step.u_feasible = float(mix.u_feasible)
            step.v_r_lpf = float(getattr(self.rail_ref_model, "last_v_lpf", 0.0))
            step.e_d = float(mix.e_d)
            step.V_d_proxy = float(mix.V_d_proxy)
        step.j4_design_slack = float(getattr(self.core, "last_j4_design_slack", 0.0))
        return self._attach_post_qp_ab(
            step,
            dt_nom=dt_nom,
            dt_int=dt_int,
            box_h1=box_h1,
            box_h2=box_h2,
            qdot_raw=qdot_raw,
            qdot_pre_commit=qdot_pre_commit,
            qdot_committed=qdot_out,
            qdot_prev_used=qdot_prev_used,
            qdot_prev2_used=qdot_prev2_used,
        )

# ---------------------------------------------------------------------------
# Outer loops
# ---------------------------------------------------------------------------
class OuterLoop(Protocol):
    """Task-space controller producing a Cartesian twist each tick."""

    def sample(self, t_s: float, current_pose: np.ndarray, f_ext: np.ndarray) -> np.ndarray:
        """Return a 6D twist in the inner loop's control_frame."""
        ...


class AdmittanceOuterLoop:
    """Wrap AdmittanceController + a MotionReferenceSource (force-position hybrid)."""

    def __init__(self, controller, reference_source, *, desired_force: np.ndarray | None = None):
        self.controller = controller
        self.reference = reference_source
        self.desired_force = (
            np.zeros(6) if desired_force is None else np.asarray(desired_force, dtype=float)
        )
        self.last_err_mm: float = 0.0
        self.last_track_rot_deg: float = 0.0
        self.last_vel_ff: np.ndarray | None = None
        self.last_pose_d: np.ndarray | None = None
        self.last_path_twist = np.zeros(6)
        self.last_feedback_twist = np.zeros(6)
        self._reference_override = None

    def begin_hybrid_episode(
        self,
        applied_twist_base: np.ndarray,
        current_pose: np.ndarray,
    ) -> None:
        """Reset force-task transients and seed the output from applied motion."""

        seed = np.asarray(applied_twist_base, dtype=float).reshape(6).copy()
        if self.controller.cfg.control_frame == "tool":
            rotation = Rsc.from_euler(
                self.controller.cfg.euler_order,
                np.asarray(current_pose, dtype=float)[3:6],
                degrees=False,
            ).as_matrix()
            seed[:3] = rotation.T @ seed[:3]
            seed[3:] = rotation.T @ seed[3:]
        self.controller.begin_hybrid_episode(seed)
        self.last_path_twist.fill(0.0)
        self.last_feedback_twist.fill(0.0)

    def set_reference_override(self, reference) -> None:
        self._reference_override = reference

    def set_origin(self, pose0: np.ndarray, *, t_s: float | None = None) -> None:
        if hasattr(self.reference, "set_origin"):
            self.reference.set_origin(pose0, t_s=t_s)

    def sample(
        self,
        t_s: float,
        current_pose: np.ndarray,
        f_ext: np.ndarray,
        f_ext_raw: np.ndarray | None = None,
        dt_actual: float | None = None,
        sensor_age_s: float | None = None,
        feedback_age_s: float | None = None,
        feedback_fresh_tick: bool | None = None,
        feedback_velocity_valid: bool | None = None,
        v_tcp_z_actual: float | None = None,
    ) -> np.ndarray:
        ref = self._reference_override
        self._reference_override = None
        if ref is None:
            ref = self.reference.sample(t_s)
        self.last_pose_d = np.asarray(ref.pose_d, dtype=float).copy()
        self.last_vel_ff = np.asarray(ref.vel_ff, dtype=float).copy()
        # ``feedback_fresh_tick`` is a per-cycle telemetry edge, not a
        # validity gate: when one UDP frame is missed, retain the last valid
        # velocity and let ``feedback_age_s`` decide staleness.  Before the
        # first successful finite-difference estimate, pass no velocity so
        # BEFM remains fail-closed.
        velocity_valid = (
            bool(feedback_velocity_valid)
            if feedback_velocity_valid is not None
            else v_tcp_z_actual is not None
        )
        v_actual = v_tcp_z_actual if velocity_valid else None
        command = self.controller.compute_velocity_command(
            current_pose,
            ref.pose_d,
            ref.vel_ff,
            f_ext,
            self.desired_force,
            f_ext_raw=f_ext_raw,
            dt_actual=dt_actual,
            sensor_age_s=sensor_age_s,
            feedback_age_s=feedback_age_s,
            feedback_fresh=None,
            v_tcp_z_actual=v_actual,
        )
        pose_track = np.asarray(
            getattr(self.controller, "last_pose_d_combined", ref.pose_d),
            dtype=float,
        ).reshape(-1)
        if pose_track.size != 6 or not np.isfinite(pose_track).all():
            pose_track = np.asarray(ref.pose_d, dtype=float)
        tr_mm, tr_deg = pose_track_error_mm_deg(
            pose_track,
            current_pose,
            track_axes=self.controller.cfg.track_axes,
            euler_order=self.controller.cfg.euler_order,
        )
        self.last_err_mm = tr_mm
        self.last_track_rot_deg = tr_deg
        path = np.asarray(ref.vel_ff, dtype=float).reshape(6).copy()
        if self.controller.cfg.control_frame == "tool":
            rotation = Rsc.from_euler(
                self.controller.cfg.euler_order,
                current_pose[3:6],
                degrees=False,
            ).as_matrix()
            path[:3] = rotation.T @ path[:3]
            path[3:] = rotation.T @ path[3:]
        self.last_path_twist = np.asarray(
            self.controller.last_path_twist, dtype=float
        ).copy()
        self.last_feedback_twist = np.asarray(
            self.controller.last_feedback_twist, dtype=float
        ).copy()
        return command


@dataclass
class CartesianTrackConfig:
    """PD + feedforward Cartesian tracking (no force axis)."""

    k_task: np.ndarray = field(default_factory=lambda: np.array([10.0, 10.0, 10.0, 2.0, 2.0, 2.0]))
    max_pos_err_m: float = 0.05
    max_rot_err_rad: float = 0.35
    max_lin_vel_m_s: float = 0.4
    max_ang_vel_rad_s: float = 1.5
    euler_order: str = "xyz"
    # Must match JointIkConfig.control_frame (tool twist is rotated by R @ twist).
    control_frame: str = "tool"
    path_feedforward: bool = True
    fb_lpf_tau_s: float = 0.0
    # 1 = count in PD / last_err_mm, 0 = force axis (ignored). Default: all track.
    track_axes: np.ndarray = field(default_factory=lambda: np.ones(6))
    # Rate-limit linear position feedback (m/s^2). 0 disables. Softens stale
    # rail pose jumps before they become a single-tick Cartesian step.
    feedback_accel_limit_m_s2: float = 0.0


class CartesianTrackOuterLoop:
    """PD + feedforward Cartesian tracking against measured pose (no force)."""

    def __init__(self, reference, cfg: CartesianTrackConfig | None = None) -> None:
        self.reference = reference
        self.cfg = cfg or CartesianTrackConfig()
        self.last_err_mm: float = 0.0
        self.last_rot_deg: float = 0.0
        self.last_vel_ff: np.ndarray | None = None
        self.last_pose_d: np.ndarray | None = None
        self.last_path_twist = np.zeros(6)
        self.last_feedback_twist = np.zeros(6)
        self._reference_override = None
        self._fb_lpf: np.ndarray | None = None
        self._last_t_s: float | None = None
        self._last_feedback_base: np.ndarray | None = None

    def set_reference_override(self, reference) -> None:
        self._reference_override = reference

    def set_origin(self, pose0: np.ndarray, *, t_s: float | None = None) -> None:
        if hasattr(self.reference, "set_origin"):
            self.reference.set_origin(pose0, t_s=t_s)
        self._fb_lpf = None
        self._last_t_s = None if t_s is None else float(t_s)
        self._last_feedback_base = None

    def sample(self, t_s: float, current_pose: np.ndarray, f_ext: np.ndarray) -> np.ndarray:
        del f_ext
        cfg = self.cfg
        ref = self._reference_override
        self._reference_override = None
        if ref is None:
            ref = self.reference.sample(t_s)
        self.last_pose_d = np.asarray(ref.pose_d, dtype=float).copy()
        self.last_vel_ff = np.asarray(ref.vel_ff, dtype=float).copy()
        track_axes = np.clip(
            np.asarray(cfg.track_axes, dtype=float).reshape(6), 0.0, 1.0
        )
        err = pose_error(ref.pose_d, current_pose, cfg.euler_order)
        err = mask_base_pose_error(err, current_pose, track_axes, cfg.euler_order)
        tr_mm, tr_deg = pose_track_error_mm_deg(
            ref.pose_d,
            current_pose,
            track_axes=track_axes,
            euler_order=cfg.euler_order,
        )
        self.last_err_mm = tr_mm
        self.last_rot_deg = tr_deg
        err_sat = saturate_error(err, cfg.max_pos_err_m, cfg.max_rot_err_rad)
        v_ff = np.asarray(ref.vel_ff, dtype=float)
        path_base = v_ff.copy() if cfg.path_feedforward else np.zeros(6)
        feedback_base = cfg.k_task * err_sat
        dt = 0.005
        if self._last_t_s is not None:
            raw_dt = float(t_s) - float(self._last_t_s)
            if math.isfinite(raw_dt) and raw_dt > 1.0e-4:
                dt = float(np.clip(raw_dt, 0.001, 0.05))
        self._last_t_s = float(t_s)

        def cap_twist(value: np.ndarray) -> np.ndarray:
            capped = np.asarray(value, dtype=float).copy()
            lin_norm = float(np.linalg.norm(capped[:3]))
            if cfg.max_lin_vel_m_s > 0.0 and lin_norm > cfg.max_lin_vel_m_s:
                capped[:3] *= cfg.max_lin_vel_m_s / lin_norm
            ang_norm = float(np.linalg.norm(capped[3:6]))
            if cfg.max_ang_vel_rad_s > 0.0 and ang_norm > cfg.max_ang_vel_rad_s:
                capped[3:6] *= cfg.max_ang_vel_rad_s / ang_norm
            return capped

        path_base = cap_twist(path_base)
        feedback_base = cap_twist(feedback_base)
        limit = float(getattr(cfg, "feedback_accel_limit_m_s2", 0.0) or 0.0)
        if limit > 0.0:
            if self._last_feedback_base is None:
                self._last_feedback_base = np.asarray(feedback_base[:3], dtype=float).copy()
            else:
                delta = feedback_base[:3] - self._last_feedback_base
                max_step = limit * dt
                norm = float(np.linalg.norm(delta))
                if norm > max_step > 0.0:
                    feedback_base = np.asarray(feedback_base, dtype=float).copy()
                    feedback_base[:3] = self._last_feedback_base + delta * (max_step / norm)
                self._last_feedback_base = np.asarray(feedback_base[:3], dtype=float).copy()
        tau = float(getattr(cfg, "fb_lpf_tau_s", 0.0) or 0.0)
        if self._fb_lpf is None:
            self._fb_lpf = np.asarray(feedback_base, dtype=float).copy()
        else:
            self._fb_lpf = first_order_lpf_vec(
                self._fb_lpf, feedback_base, dt, tau
            )
        feedback_base = np.asarray(self._fb_lpf, dtype=float).copy()
        v = cap_twist(path_base + feedback_base)  # base-frame legacy output

        if cfg.control_frame == "tool":
            R = Rsc.from_euler(cfg.euler_order, current_pose[3:6], degrees=False).as_matrix()
            out = np.zeros(6, dtype=float)
            out[:3] = R.T @ v[:3]
            out[3:6] = R.T @ v[3:6]
            path = np.zeros(6)
            path[:3] = R.T @ path_base[:3]
            path[3:6] = R.T @ path_base[3:6]
            feedback = np.zeros(6)
            feedback[:3] = R.T @ feedback_base[:3]
            feedback[3:6] = R.T @ feedback_base[3:6]
            self.last_path_twist = path
            self.last_feedback_twist = feedback
            return out
        self.last_path_twist = path_base
        self.last_feedback_twist = feedback_base
        return v


@dataclass
class JointTrackConfig:
    """Joint-space PD + feedforward tracking (MoveJ-like; no Cartesian stall)."""

    k_joint: float = 2.0
    max_joint_err_rad: float = 0.35
    sigma_ref: float = 0.08
    # σ-adaptive floor: k_eff = k_joint * max(σ/σ_ref, floor).
    k_joint_sigma_min_frac: float = 0.2
    control_frame: str = "tool"
    euler_order: str = "xyz"
    # Rise-only slew on k_eff (1/s); fall is immediate for singularity protection.
    k_joint_rise_per_s: float = 1.2
    # LPF on last_qdot_fb (s); damps QP dual chatter when secondary ≈ slack·W_task.
    fb_lpf_tau_s: float = 0.015
    # Scale fb secondary pull (0..1); keeps QP reg well-conditioned.
    fb_secondary_gain: float = 0.4


class JointTrackOuterLoop:
    """MoveJ-like outer loop: track joint plan via J(q)·(qdot_plan + k·q_err)."""

    def __init__(
        self,
        reference,
        kin: RobotKinematics,
        cfg: JointTrackConfig | None = None,
        *,
        v_max_rad_s: np.ndarray | None = None,
    ) -> None:
        self.reference = reference
        self.kin = kin
        self.cfg = cfg or JointTrackConfig()
        self.v_max = (
            np.asarray(v_max_rad_s, dtype=float)
            if v_max_rad_s is not None
            else np.asarray(kin.v_max, dtype=float)
        )
        self.last_err_mm: float = 0.0
        self.last_joint_err_deg: float = 0.0
        self.last_sigma_min: float = 0.0
        # Feedback-only term for QP secondary (plan ff is governor-scaled separately).
        self.last_qdot_fb: np.ndarray | None = None
        self.last_qdot_command: np.ndarray | None = None
        self._qdot_fb_lpf: np.ndarray | None = None  # LPF state, unscaled
        self._k_eff_prev: float | None = None
        self._t_prev: float | None = None

    def set_origin(self, pose0: np.ndarray) -> None:
        if hasattr(self.reference, "set_origin"):
            self.reference.set_origin(pose0)

    def sample(
        self,
        t_s: float,
        current_pose: np.ndarray,
        f_ext: np.ndarray,
        *,
        q_meas: np.ndarray | None = None,
    ) -> np.ndarray:
        del f_ext
        if q_meas is None:
            raise RuntimeError("JointTrackOuterLoop.sample requires q_meas")
        cfg = self.cfg
        q_ref, qdot_plan = self.reference.sample_q(t_s)
        q_meas = np.asarray(q_meas, dtype=float)
        q_err = np.clip(
            wrap_joint_delta(q_meas, q_ref),
            -cfg.max_joint_err_rad,
            cfg.max_joint_err_rad,
        )
        self.last_joint_err_deg = max_joint_err_deg(q_meas, q_ref)
        J = self.kin.jacobian(q_meas)
        sigma = self.kin.singular_values(J)
        sigma_min = float(sigma.min())
        self.last_sigma_min = sigma_min
        if cfg.sigma_ref > 1e-9:
            k_target = cfg.k_joint * float(
                np.clip(sigma_min / cfg.sigma_ref, cfg.k_joint_sigma_min_frac, 1.0)
            )
        else:
            k_target = cfg.k_joint
        # Rise-only slew on k_eff (fall is immediate).
        if (
            self._k_eff_prev is None
            or self._t_prev is None
            or cfg.k_joint_rise_per_s <= 0.0
            or k_target <= self._k_eff_prev
        ):
            k_eff = k_target
        else:
            dt_eff = max(0.0, t_s - self._t_prev)
            k_eff = min(k_target, self._k_eff_prev + cfg.k_joint_rise_per_s * dt_eff)
        dt_eff_lpf = 0.005 if self._t_prev is None else max(1e-4, t_s - self._t_prev)
        self._k_eff_prev = k_eff
        self._t_prev = t_s
        qdot_fb_raw = k_eff * q_err
        if self._qdot_fb_lpf is None or cfg.fb_lpf_tau_s <= 0.0:
            self._qdot_fb_lpf = qdot_fb_raw.copy()
        else:
            alpha = dt_eff_lpf / (cfg.fb_lpf_tau_s + dt_eff_lpf)
            self._qdot_fb_lpf = self._qdot_fb_lpf + alpha * (qdot_fb_raw - self._qdot_fb_lpf)
        # Scale secondary fb only; primary v_cmd still uses full qdot_fb_raw.
        self.last_qdot_fb = self._qdot_fb_lpf * float(cfg.fb_secondary_gain)
        qdot_cmd = qdot_plan + qdot_fb_raw
        v_lim = np.asarray(self.v_max, dtype=float)
        qdot_cmd = np.clip(qdot_cmd, -v_lim, v_lim)
        self.last_qdot_command = qdot_cmd.copy()
        v_base = J @ qdot_cmd
        # Soften primary twist near σ or with large residual q_err.
        q_err_deg = float(np.max(np.abs(np.rad2deg(q_err))))
        feas = 1.0
        if cfg.sigma_ref > 1e-9 and sigma_min < cfg.sigma_ref:
            feas = float(
                np.clip(sigma_min / cfg.sigma_ref, cfg.k_joint_sigma_min_frac, 1.0)
            )
        if q_err_deg > 8.0 and sigma_min < cfg.sigma_ref * 1.5:
            feas *= min(1.0, 8.0 / q_err_deg)
        if feas < 1.0:
            v_base = feas * v_base
        pose_ref = self.kin.fk_pose(q_ref)
        err = pose_error(pose_ref, current_pose, cfg.euler_order)
        self.last_err_mm = float(np.linalg.norm(err[:3]) * 1000.0)

        if cfg.control_frame == "tool":
            R = Rsc.from_euler(cfg.euler_order, current_pose[3:6], degrees=False).as_matrix()
            out = np.zeros(6, dtype=float)
            out[:3] = R.T @ v_base[:3]
            out[3:6] = R.T @ v_base[3:6]
            return out
        return v_base


# ---------------------------------------------------------------------------
# On-robot orchestration
# ---------------------------------------------------------------------------
def _set_realtime_priority(priority: int = 80) -> bool:
    """Best-effort SCHED_FIFO for the control thread (needs CAP_SYS_NICE / root)."""
    try:
        param = os.sched_param(priority)
        os.sched_setscheduler(0, os.SCHED_FIFO, param)
        return True
    except (PermissionError, OSError, AttributeError):
        return False


def _pin_control_cpu(cpu: int | None) -> bool:
    """Best-effort CPU affinity for the calling thread."""
    if cpu is None:
        return False
    try:
        os.sched_setaffinity(0, {int(cpu)})
        return True
    except (PermissionError, OSError, AttributeError, ValueError):
        return False


@contextmanager
def _control_cpu_scope(cpu: int | None):
    """Keep the control pin local to a run, including exceptional exits.

    The daemon starts on background CPUs and calls the runner repeatedly.
    Leaving it pinned after the first run makes later CSV processes inherit
    the control CPU, where their non-widening observer setup cannot move them
    away. Restore the incoming mask before the daemon starts another task.
    """
    original = None
    if cpu is not None:
        try:
            original = set(os.sched_getaffinity(0))
        except (AttributeError, OSError, ValueError):
            pass
    pinned = original is not None and _pin_control_cpu(cpu)
    try:
        yield pinned
    finally:
        if pinned:
            try:
                os.sched_setaffinity(0, original)
            except (AttributeError, OSError, ValueError):
                pass


def isolate_native_process(
    pid: int,
    *,
    cpu: int | None,
    control_cpu: int | None = None,
) -> None:
    """Apply only explicitly requested native affinity; never elevate policy."""
    del control_cpu  # No inferred adjacent core: topology/cpusets vary by host.
    if cpu is not None and int(pid) > 0:
        try:
            os.sched_setaffinity(int(pid), {int(cpu)})
        except (PermissionError, OSError, AttributeError, ValueError):
            pass


class _CStateGuard:
    """Hold ``/dev/cpu_dma_latency`` at 0 so the CPU stays out of deep C-states."""

    def __init__(self) -> None:
        self._fd = None

    def __enter__(self) -> "_CStateGuard":
        try:
            self._fd = open("/dev/cpu_dma_latency", "wb", buffering=0)
            self._fd.write(b"\x00\x00\x00\x00")
        except OSError:
            self._fd = None
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            try:
                self._fd.close()
            except OSError:
                pass
            self._fd = None

    @property
    def active(self) -> bool:
        return self._fd is not None


# Spin the last ~1 ms of the period (sleep often wakes 1–3 ms late at 200 Hz).
_SPIN_MARGIN_S = 0.001


def _wait_until(deadline: float) -> None:
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > _SPIN_MARGIN_S:
            time.sleep(remaining - _SPIN_MARGIN_S)


def _resync_late_tick(next_tick: float, now: float, dt: float) -> tuple[float, float]:
    """If we missed a whole period, jump the schedule forward instead of bursting.

    Returns ``(next_tick, late_ms)`` where ``late_ms`` is how far ``now`` was
    past the scheduled tick start (always >= 0).
    """
    late_s = now - next_tick
    if late_s > dt:
        return now, late_s * 1000.0
    return next_tick, max(0.0, late_s * 1000.0)


@dataclass
class LoopResult:
    ticks: int
    duration_s: float
    max_jitter_ms: float
    stalled: bool
    stutter_count: int = 0
    stop_reason: str = ""


def reference_time_step(dt_elapsed_s: float, scale: float) -> float:
    """Advance ``t_ref`` by the time that actually passed, not ``dt_nom``."""
    elapsed = float(dt_elapsed_s)
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        return 0.0
    return elapsed * float(scale)


@dataclass
class Phase:
    """One leg of a multi-phase on-robot run (shared inner loop / watchdog).

    ``t_ref`` advances by ``dt_wall * governor_scale`` so the reference
    plays in real time. Set ``governor_err_max_mm=0`` to disable Cartesian
    governor (typical for MoveJ-like joint moves).
    """

    outer: OuterLoop
    label: str = ""
    duration_s: float | None = None          # None -> run until wait_until (or max_duration_s)
    max_duration_s: float | None = None      # wall-clock safety cap
    wait_until: object | None = None         # Callable pose or (pose, q_meas) -> bool
    qdot_ff_provider: object | None = None   # Callable[[float], qdot_ff_rad_s] sampled at t_ref
    scale_qdot_ff_with_governor: bool = True # False keeps plan-anchor alive when t_ref frozen
    require_arrival: bool = False            # abort later phases if wait_until never fires
    arrival_plan_duration_s: float | None = None
    arrival_dwell_s: float = 0.0
    arrival_arm_speed_rad_s: float = 0.02
    arrival_rail_speed_m_s: float = 0.003
    governor_err_ok_mm: float = 5.0
    governor_err_max_mm: float = 25.0
    governor_scale_min: float = 0.25
    # Joint-space governor: enable with governor_joint_err_max_deg > 0.
    governor_joint_err_ok_deg: float = 3.0
    governor_joint_err_max_deg: float = 0.0
    governor_tau_s: float = 0.2
    governor_freeze_below: float = 0.02
    governor_release_above: float = 0.10
    soft_start_ramp_s: float = 0.0           # governor soft-start at phase entry (s)
    force_observer: object | None = None     # None -> reuse the loop-level force_observer
    on_enter: object | None = None           # Callable[[], None], fired right after set_origin
    on_exit: object | None = None            # Callable[[], None], fired when phase completes
    on_tick: object | None = None            # Callable[[float, JointIkStep, np.ndarray], None]


@dataclass
class _ArrivalDwellGate:
    """Require plan completion, geometric arrival, and settled sent velocity."""

    plan_duration_s: float | None
    dwell_required_s: float
    arm_speed_rad_s: float
    rail_speed_m_s: float
    dwell_s: float = 0.0

    def update(
        self,
        *,
        geometric_arrival: bool,
        t_ref_s: float,
        qdot_applied: np.ndarray,
        dt_s: float,
        rail_settled: bool | None = None,
    ) -> bool:
        qdot = np.asarray(qdot_applied, dtype=float).reshape(-1)
        if qdot.size != 8 or not np.all(np.isfinite(qdot)):
            self.dwell_s = 0.0
            return False
        plan_complete = bool(
            self.plan_duration_s is None
            or float(t_ref_s) >= float(self.plan_duration_s) - 1.0e-12
        )
        rail_speed_ok = (
            abs(float(qdot[0])) <= max(float(self.rail_speed_m_s), 0.0)
            if rail_settled is None
            else bool(rail_settled)
        )
        speed_ok = bool(
            rail_speed_ok
            and np.max(np.abs(qdot[1:]), initial=0.0)
            <= max(float(self.arm_speed_rad_s), 0.0)
        )
        candidate = bool(geometric_arrival and plan_complete and speed_ok)
        if candidate:
            self.dwell_s += max(float(dt_s), 0.0)
        else:
            self.dwell_s = 0.0
        return bool(candidate and (
            self.dwell_s + 1.0e-12 >= max(float(self.dwell_required_s), 0.0)
        ))


class _AsyncPrint:
    """Stdout from a sidecar thread so RT ticks never block on flush."""

    def __init__(self) -> None:
        self._q: queue.Queue[str | None] = queue.Queue(maxsize=32)
        self._worker = threading.Thread(
            target=self._run, name="admittance-print", daemon=True
        )
        self._worker.start()

    def write(self, msg: str) -> None:
        try:
            self._q.put_nowait(str(msg))
        except queue.Full:
            pass

    def _run(self) -> None:
        while True:
            msg = self._q.get()
            if msg is None:
                break
            print(msg, flush=True)


_ASYNC_PRINT = _AsyncPrint()


def _rt_print(msg: str) -> None:
    _ASYNC_PRINT.write(msg)


class _TickLogger:
    """Async per-tick CSV telemetry (background writer; no sync flush in the RT loop)."""

    _QUEUE_MAX = 80
    _FLUSH_S = 5.0
    _FILE_BUFFER = 1 << 20

    @staticmethod
    def _json_compact(value) -> str:
        """Encode structured telemetry as deterministic, strict JSON.

        CSV remains the transport for compatibility with existing replay
        tools.  Variable-length task rows/groups are kept in one compact JSON
        cell; non-finite floats become ``null`` instead of invalid JSON NaN.
        """

        def normalize(item):
            if isinstance(item, np.ndarray):
                return normalize(item.tolist())
            if isinstance(item, np.generic):
                return normalize(item.item())
            if isinstance(item, dict):
                return {
                    str(key): normalize(item[key])
                    for key in sorted(item, key=lambda key: str(key))
                }
            if isinstance(item, (tuple, list)):
                return [normalize(entry) for entry in item]
            if isinstance(item, (float, np.floating)):
                return float(item) if np.isfinite(item) else None
            if isinstance(item, (int, np.integer, bool, str)) or item is None:
                return item
            value = getattr(item, "value", None)
            if value is not None and value is not item:
                return normalize(value)
            return str(item)

        return json.dumps(
            normalize(value),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def _json_field(self, value) -> str:
        """Skip per-tick JSON dumps unless verbose telemetry is on."""

        if not self._verbose_json:
            return ""
        return self._json_compact(value)

    _HEADER = (
        ["t_wall_s", "phase", "controller_mode", "t_ref_s"]
        + [f"q_cmd_{i}" for i in range(0, 8)]
        + [f"q_meas_{i}" for i in range(0, 8)]
        + [f"pose_{a}" for a in ("x", "y", "z", "rx", "ry", "rz")]
        # twist_* = deprecated alias of twist_requested_*; achieved = J(q)qdot.
        + [f"twist_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [f"twist_requested_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [f"twist_achieved_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + ["track_err_mm", "follow_err_deg", "slack_norm", "n_cbf",
           "vel_clamped", "acc_clamped", "pos_clamped", "fx", "fy", "fz",
           "tx", "ty", "tz",
           "P_ext_trans",
           "instability_idx", "instability_idx_raw", "instability_idx_active",
           "damping_z_eff",
           "damping_ke_z", "damping_dimeas_z",
           "v_force_z", "ke_est",
           "f_des_z_eff", "v_r_z",
           "force_reference_scale_n", "force_reference_drive",
           "force_reference_gate_scale",
           "force_reference_accel_m_s2",
           "force_reference_reversal_reset",
           "force_reference_fast_clear",
           "force_fast_z",
           "retract_guard_armed", "retract_fast_hold",
           "retract_fast_stop_count", "retract_fast_rearm_count",
           "force_task_latched",
           "physical_contact_state",
           "physical_contact_acquire_event", "physical_contact_loss_event",
           "physical_contact_reacquire_event",
           "physical_contact_low_timer_s", "physical_contact_high_timer_s",
           "mass_z_eff", "takeover",
           "dt_actual_s", "deadline_slack_s", "sensor_age_s", "feedback_age_s",
           "feedback_fresh_tick",
           "fx_raw_comp", "fy_raw_comp", "fz_raw_comp",
           "tx_raw_comp", "ty_raw_comp", "tz_raw_comp",
           "vz_achieved_tool", "contact_present",
           "force_pred_z", "force_dot_z", "cap_press_z", "cap_retract_z",
           "ke_update_gated", "ke_dx_m", "ke_df_n", "ke_update_count",
           "governor_scale", "governor_scale_raw", "sigma_min",
           "qdot_norm", "qdot_max_frac_vmax",
           "qdot_ff_norm", "tcp_jump_mm",
           "rail_target_sent_m", "rail_meas_m", "rail_cmd_meas_err_m",
           "rail_vel_pin", "plan_drives_rail", "rail_qdot_ff",
           "rail_q_hat_m", "rail_goal_err_m",
           # Motion-subspace accuracy excludes force-controlled axes.
           "pose_d_x", "pose_d_y", "pose_d_z", "pose_d_rx", "pose_d_ry", "pose_d_rz",
           "pose_meas_x", "pose_meas_y", "pose_meas_z",
           "pose_meas_rx", "pose_meas_ry", "pose_meas_rz",
           "motion_err_lin_x_mm", "motion_err_lin_y_mm", "motion_err_lin_z_mm",
           "motion_err_rot_x_deg", "motion_err_rot_y_deg", "motion_err_rot_z_deg",
           "motion_err_rms_mm", "motion_axis_peak_mm",
           "vel_ff_vx", "vel_ff_vy", "vel_ff_vz", "vel_ff_wx", "vel_ff_wy", "vel_ff_wz",
           "rail_contrib_m_s", "arm_contrib_m_s", "arm_y_qdot", "rail_motion_share",
           "rail_exec_for_qp",
           # Chan-Dubey reg multipliers: rail first, then the worst arm joint.
           "wln_scale_rail", "wln_scale_arm_max",
           "waste_ratio", "rail_ff_m", "rail_posture_err_m",
           "rail_escape_active",
           "psi_deg", "psi_ref_deg", "psi_retarget_score", "d_pref_m",
           "d_star_m", "psi_star_deg", "homotopy_s", "minmax_margin",
           "elbow_margin_rad", "wrist_open_rad", "family_ok",
           "tool_y_des_m", "tool_y_err_mm",
           "contact_phase", "v_air_cmd", "ke_hat", "dob_v", "barrier_cap_floor",
           # Append-only normal-axis BEFM/audit schema.
           "flow_x_p", "flow_v_p", "flow_v_aux", "flow_x_a", "flow_v_a",
           "flow_e", "flow_edot", "flow_F_c", "flow_v_track",
           "flow_P_e", "flow_P_c", "flow_alpha_target", "flow_alpha",
           "flow_alpha_case", "flow_T", "flow_psi", "flow_S_n",
           "flow_S_r_hat", "flow_P_phys", "flow_P_mismatch",
           "flow_E_phys", "flow_E_mismatch", "flow_gamma_active",
           # Observe-mode evidence: press (m/s) the gate would have removed.
           "flow_alpha_would_gate", "flow_edot_aligned",
           "flow_sign_fault", "flow_feedback_stale", "flow_blocked_reason",
           "contact_episode_rearm_event", "contact_episode_release_s",
           "force_barrier_contact_active",
           # Fixed single-shot QPIK telemetry.
           "qpik_backend", "qpik_solver_status", "qpik_solver_iterations",
           "qpik_solver_solve_ms", "qpik_solver_call_count",
           "qpik_solver_overrun",
           "qpik_qp1_status", "qpik_qp2_status",
           "qpik_qp1_solve_ms", "qpik_qp2_solve_ms",
           "qpik_assembly_ms", "qpik_fallback_ms",
           "qpik_total_ms", "qpik_qp2_fallback",
           "tick_inner_ms", "tick_send_ms", "tick_log_ms",
           "qpik_alpha", "qpik_beta", "qpik_authority",
           "qpik_equality_residual_max", "qpik_hard_residual_max",
           "qpik_anchor_valid", "qpik_recovery_overflow",
           "qpik_protected_nominal_overflow_json",
           "qpik_recovery_caps_json",
           "qpik_recovery_overflow_indices_json",
           "qpik_hard_active_constraint_ids_json",
           "qpik_protected_target_json", "qpik_protected_achieved_json",
           "qpik_protected_residual_json",
           "qpik_scan_target_json", "qpik_scan_achieved_json",
           "qpik_scan_residual_json", "qpik_working_slack_json",
           "qpik_collision_slack_json", "qpik_dexterity_slack",
           "qpik_branch_slack", "qpik_rail_macro_pref_v",
           "qpik_rail_center_pref_v",
           "qpik_rail_final_qdot", "qpik_arm_risk_pref_norm",
           "qpik_arm_risk_pref_json", "qpik_risk_direction_cosine",
           "qpik_path_velocity_xy_json",
           "qpik_feedback_xy_raw_json", "qpik_feedback_xy_filtered_json",
           "qpik_rail_xy_contribution_json", "qpik_arm_xy_contribution_json",
           "qpik_rail_task_projection", "qpik_rail_arm_cancel",
           "qpik_rail_decomposition_error",
           "qpik_arm_rho", "qpik_joint_margin_rad",
           "qpik_wrist_margin_rad", "qpik_wrist_singularity",
           "qpik_accepted_reference_lag_s",
           "qpik_pre_solve_feedback_age_s", "qpik_post_solve_feedback_age_s",
           "qpik_q_cmd_q_meas_norm", "qpik_fallback_level",
           "qpik_fallback_reason", "qpik_solver_fault_latched",
           "qpik_final_sent_qdot_json",
           "post_qp_step_clamp_enabled",
           "post_step_would_clamp",
           "post_step_clamp_applied",
           "dt_nom_s", "dt_int_s", "box_h1_s", "box_h2_s",
           "qpik_qdot_raw_json",
           "qpik_qdot_pre_commit_json",
           "qpik_qdot_committed_json",
           "qpik_qdot_prev_used_json",
           "qpik_qdot_prev2_used_json",
           "qpik_box_lo_json",
           "qpik_box_hi_json",
           "post_step_shadow_q_json",
           "q_cmd_json",
           "arm_send_mono_ns",
           "rail_target_publish_mono_ns",
           "rail_fa24_write_mono_ns",
           "rail_encoder_sample_mono_ns",
           "arm_qdot_target_wall_json",
           "rail_sat",
           "rail_exec_velocity_m_s", "rail_measured_velocity_m_s",
           "rail_commanded_velocity_m_s", "rail_commanded_acceleration_m_s2",
           "rail_feedback_age_s", "a_mirror_frac", "j_mirror_frac",
           "last_limit_saturated", "keep_task_weight",
           "pref_slack_scale", "rail_task_vel",
           "rail_box_lo", "rail_box_hi", "rail_bind_lo", "rail_bind_hi",
           "rail_task_vel_used", "rail_h1", "rail_h2",
           "rail_qdot_prev", "rail_qdot_prev2",
           "v_escape", "v_reach", "v_ff_rail",
           "u_alloc", "u_posture", "u_mid", "v_r_ref",
           "u_task_raw", "u_task_feasible", "u_pi_raw", "u_mid_cmd",
           "u_post_raw", "u_post_feasible", "u_mid_applied", "d_star_dot_cmd",
           "u_escape_raw", "u_escape_feasible", "escape_active", "escape_dir",
           "u_base", "u_feasible", "v_r_lpf", "e_d", "V_d_proxy",
           "j4_design_slack",
           "comp_projected_frac",
           "rail_coast_active", "rail_feedback_reject_streak_s",
           "wall_override", "slack_zero_feasible",
           "sigma_arm", "sns_scale",
           "qpik_nullspace_norm",
           "qpik_nullspace_centering_norm",
           "qpik_nullspace_manip_norm",
           "qpik_nullspace_arm_angle_norm",
           "qpik_nullspace_damping_norm",
           "qpik_nullspace_rail_lock_norm",
           "qpik_sat_scale",
           "qpik_sec_target_norm",
           "cbf_min_dist", "cbf_pair",
           "e_shape_norm", "e_qp_norm", "e_exec_norm",
           "quiescent", "secondary_suppressed", "command_stale",
           "joint_limited", "rail_limited", "wall_active"]
        + [f"qdot_meas_{i}" for i in range(8)]
        + [f"v_cmd_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [f"path_twist_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [f"feedback_twist_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [f"comfort_slack_j{i}" for i in range(1, 8)]
        + [
            "pad_connected",
            "pad_lx", "pad_ly", "pad_lt", "pad_rx", "pad_ry", "pad_rt",
            "pad_lb", "pad_rb",
            "pad_vx", "pad_vy", "pad_vz",
            "pad_wx", "pad_wy", "pad_wz",
        ]
        + [f"pad_vcmd_base_{a}" for a in ("vx", "vy", "vz", "wx", "wy", "wz")]
        + [
            "v_force_cmd_z",
            "tdpa_e_obs_j",
            "tdpa_alpha",
            "tdpa_clamped",
            "tdpa_passivity_holds",
            "ke_cap_n_m",
            "overforce_escape",
            "u_nom_raw",
            "u_nom_capped",
            "u_shield_hyp",
            "u_sent",
            "lambda_obs",
            "shield_applied",
            "shield_feasible",
            "f_ub_n",
            "e_lb_j",
            "w_lb_j",
            "rho_v2_w",
            "n_stop",
            "tube_violation",
            "solver_us",
            "shield_infeasible_reason",
            "f_constraint_margin_n",
            "energy_margin_j",
            "terminal_ok",
            "aj_ok",
            "domain_ok",
            "uncertified_brake",
            "recovery_latched",
            "recontact_slow_latched",
            "v_recontact_cap",
            "qpik_box_degenerate",
            "qpik_box_infeasible",
            "qpik_box_excess_max",
            "qpik_manip_active",
            "qpik_qdot_qp_vs_sent_max",
            "qpik_dual_cancel",
            "secondary_alpha",
            "rail_base_shaped", "rail_base_raw", "rail_post_committed", "rail_total_committed", "rail_pi_xi", "rail_d_ref", "rail_ref_acceleration", "rail_preview_residual", "task_paused", "task_pause_reason",
           *[f"{prefix}_{axis}" for prefix in ("task_requested", "task_accepted", "task_model", "rail_model", "arm_model")
             for axis in ("vx", "vy", "vz", "wx", "wy", "wz")],
           "rail_base_committed", "rail_commit_authority",
           "task_progress", "rail_command_rx_seq", "rail_command_processed_seq",
            "rail_command_written_seq", "rail_drive_write_seq", "rail_command_write_mono_s",
            "execution_model_hash", "execution_observer_validated",
            "execution_predicted_vx", "execution_predicted_vy", "execution_predicted_vz",
            "execution_predicted_wx", "execution_predicted_wy", "execution_predicted_wz",
            "phi_source", "phi_sha8",
            # Per-stage QPIK/native timing (append-only telemetry fields).
            "qpik_kinematics_ms", "qpik_collision_ms", "qpik_solve_phase_ms",
               "qpik_native_dispatch_ms", "qpik_native_roundtrip_ms",
               "qpik_native_transport_ms",
               # Hybrid TFF probe/tilt telemetry.  Keep these append-only so
               # existing CSV readers retain their original column indices.
               "tilt_tau_y_nm", "tilt_tau_error_y_nm",
               "tilt_omega_y_rad_s", "tilt_theta_rad",
               "tilt_engaged", "tilt_frozen", "tilt_capped", "tilt_stalled",
               "tilt_stop_reason", "tilt_cop_x_m", "tilt_cop_r_m",
               "tilt_on_tube", "tilt_deadband_nm",
           ]
       )

    def __init__(
        self,
        path: str,
        *,
        verbose_json: bool = False,
        phi_source: str = "",
        phi_sha8: str = "",
    ) -> None:
        import multiprocessing as mp

        from rm75_control.control.joint_admittance_8dof.tick_logger_worker import (
            _RawFlag,
        )

        # ``spawn`` keeps the formatter and csv.writer out of this interpreter
        # and therefore out of the control thread's GIL schedule.  The queue
        # semaphore provides the hard bound; put_nowait is the only producer
        # operation used below.
        ctx = mp.get_context("spawn")
        self._q = ctx.Queue(maxsize=int(self._QUEUE_MAX))
        self._stop = _RawFlag(ctx.RawValue("b", 0))
        self._closed = threading.Event()
        self._failed = _RawFlag(ctx.RawValue("b", 0))
        self._verbose_json = bool(verbose_json)
        self._phi_source = str(phi_source or "")
        self._phi_sha8 = str(phi_sha8 or "")
        self._prev_arm_send_ns = 0
        self._prev_q_send_arm: np.ndarray | None = None
        # Only the child writes this raw counter; the parent owns its local
        # drop count.  Avoid a cross-process mutex on the control path.
        self._dropped_shared = ctx.RawValue("L", 0)
        self._dropped_local = 0
        self._is_child = False
        self.dropped = 0
        self._worker = None
        try:
            from rm75_control.control.joint_admittance_8dof.tick_logger_worker import (
                run_tick_logger_process,
            )

            self._worker = ctx.Process(
                target=run_tick_logger_process,
                args=(
                    path,
                    self._q,
                    self._stop,
                    self._failed,
                    self._dropped_shared,
                    tuple(self._HEADER),
                    float(self._FLUSH_S),
                    int(self._FILE_BUFFER),
                    self._verbose_json,
                    self._phi_source,
                    self._phi_sha8,
                ),
                name="joint-admittance-csv",
                daemon=True,
            )
            self._worker.start()
            try:
                # Lower priority during spawn/import startup as well as writing.
                os.setpriority(os.PRIO_PROCESS, self._worker.pid, 10)
            except (AttributeError, OSError, TypeError):
                pass
        except Exception:
            # A logger must never prevent a controller from running.  Keep the
            # failed state visible so all subsequent writes are cheap drops.
            self._failed.set()
            self._worker = None

    def _worker_alive(self) -> bool:
        worker = self._worker
        if worker is None:
            return False
        try:
            return bool(worker.is_alive())
        except Exception:
            return False

    def _run(self, path: str) -> None:
        write_header = True
        try:
            write_header = not (os.path.exists(path) and os.path.getsize(path) > 0)
        except OSError:
            write_header = True
        try:
            with open(path, "a", newline="", buffering=int(self._FILE_BUFFER)) as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(self._HEADER)
                last_flush = time.monotonic()
                while True:
                    try:
                        item = self._q.get(timeout=0.05)
                    except queue.Empty:
                        if self._stop.is_set():
                            break
                        continue
                    if item is None:
                        break
                    # Requests are ordinary tuples, so they are inspectable and
                    # picklable across this process boundary.  In particular,
                    # never enqueue a lambda closure: it retains the controller
                    # graph and cannot cross a process boundary.
                    if (
                        isinstance(item, tuple)
                        and len(item) == 2
                        and item[0] == self._REQUEST_TAG
                    ):
                        try:
                            row = self._write_impl(*item[1])
                        except Exception:
                            # Telemetry must never take down the worker or the
                            # control loop.  A malformed row is disposable.
                            self._drop()
                            continue
                    else:
                        # Keep compatibility with direct test injection of an
                        # already-built row, while refusing arbitrary callables.
                        if callable(item):
                            self._drop()
                            continue
                        row = item
                    try:
                        w.writerow(row)
                    except Exception:
                        # Disk/full/permission failures are terminal for this
                        # logger.  Producers observe _failed and drop cheaply.
                        self._failed.set()
                        self._drop()
                        break
                    now = time.monotonic()
                    if now - last_flush >= float(self._FLUSH_S):
                        try:
                            f.flush()
                        except Exception:
                            self._failed.set()
                            self._drop()
                            break
                        last_flush = now
                try:
                    f.flush()
                except Exception:
                    self._failed.set()
        except Exception:
            # open()/header writes can fail before the loop starts.  Logging is
            # best-effort; report the failure through state and return.
            self._failed.set()
        finally:
            self._stop.set()

    # A plain string survives queue pickling if this worker is split into a
    # helper process later.  Identity-based sentinels do not.
    _REQUEST_TAG = "tick"

    def _drop(self) -> None:
        if bool(getattr(self, "_is_child", False)):
            shared = getattr(self, "_dropped_shared", None)
            if shared is not None:
                # The sidecar is the sole writer of this raw counter.
                shared.value += 1
                return
        # The control process is the sole writer of its local counter.  Keeping
        # it local avoids taking a synchronized multiprocessing lock per tick.
        self._dropped_local = int(getattr(self, "_dropped_local", 0)) + 1

    @property
    def dropped(self) -> int:
        shared = getattr(self, "_dropped_shared", None)
        local = int(getattr(self, "_dropped_local", 0))
        if shared is not None:
            try:
                return local + int(shared.value)
            except Exception:
                pass
        return local

    @dropped.setter
    def dropped(self, value: int) -> None:
        shared = getattr(self, "_dropped_shared", None)
        if shared is not None:
            try:
                shared.value = 0
                self._dropped_local = int(value)
                return
            except Exception:
                pass
        self._dropped_local = int(value)

    @staticmethod
    def _fmt_pad_fields(outer) -> list[str]:
        """Stick + mapped v_cmd extras; empty when the outer loop is not a pad."""

        def _fmt_n(arr, n: int, prec: int = 6) -> list[str]:
            if arr is None:
                return [""] * n
            vals = np.asarray(arr, dtype=float).reshape(-1)
            out = []
            for i in range(n):
                if i >= vals.size or not np.isfinite(vals[i]):
                    out.append("")
                else:
                    out.append(f"{float(vals[i]):.{prec}f}")
            return out

        axes = getattr(outer, "last_pad_axes", None)
        buttons = getattr(outer, "last_pad_buttons", None)
        if axes is None and buttons is None:
            return [""] * 21
        connected = getattr(outer, "last_pad_connected", False)
        btn = (
            np.asarray(buttons, dtype=float).reshape(-1)
            if buttons is not None
            else np.zeros(8)
        )
        lb = 1 if (btn.size > 4 and float(btn[4]) > 0.5) else 0
        rb = 1 if (btn.size > 5 and float(btn[5]) > 0.5) else 0
        return (
            [str(int(bool(connected)))]
            + _fmt_n(axes, 6, 4)
            + [str(lb), str(rb)]
            + _fmt_n(getattr(outer, "last_v_world", None), 3, 6)
            + _fmt_n(getattr(outer, "last_w_tool", None), 3, 6)
            + _fmt_n(getattr(outer, "last_twist_base", None), 6, 6)
        )

    @staticmethod
    def _portable_value(value):
        """Return a small pickle-safe snapshot value for the IPC request."""

        if isinstance(value, np.ndarray):
            return np.array(value, copy=True)
        if isinstance(value, np.generic):
            return _TickLogger._portable_value(value.item())
        if isinstance(value, dict):
            return {
                str(key): _TickLogger._portable_value(item)
                for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(_TickLogger._portable_value(item) for item in value)
        if isinstance(value, list):
            return [_TickLogger._portable_value(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        enum_value = getattr(value, "value", None)
        if enum_value is not None and enum_value is not value:
            return _TickLogger._portable_value(enum_value)
        # The formatter only needs scalar diagnostics.  Stringifying an
        # unexpected object preserves a useful value without attempting to
        # pickle locks, sockets, native clients, or callbacks.
        return str(value)

    @classmethod
    def _snapshot_namespace(cls, source, names: tuple[str, ...]):
        from types import SimpleNamespace

        if source is None:
            return SimpleNamespace()
        result = {}
        for name in names:
            try:
                value = getattr(source, name)
            except Exception:
                continue
            if callable(value):
                continue
            result[name] = cls._portable_value(value)
        return SimpleNamespace(**result)

    @classmethod
    def _snapshot_outer(cls, outer):
        """Snapshot only outer/controller fields consumed by ``_write_impl``.

        Sending the live outer object through a multiprocessing queue would
        retain the hardware/controller graph and usually fail to pickle.  This
        explicit field list keeps each IPC request bounded and serializable.
        """

        from types import SimpleNamespace

        if outer is None:
            return None
        outer_names = (
            "last_pose_d", "last_vel_ff", "last_pad_axes", "last_pad_buttons",
            "last_pad_connected", "last_v_world", "last_w_tool",
            "last_twist_base",
            # Hybrid TFF probe/tilt state is deliberately copied as scalars so
            # the sidecar never receives the live outer/controller graph.
            "last_tau_y", "last_tau_error_y", "last_omega_y", "last_theta_tilt",
            "last_tilt_engaged", "last_tilt_frozen", "last_tilt_capped",
            "last_tilt_stalled", "last_tilt_stop_reason", "last_cop_x",
            "last_cop_r", "last_on_tube", "last_tilt_deadband_nm",
        )
        ctrl_names = (
            "instability_index", "instability_index_raw", "damping_z_eff",
            "damping_ke_z", "damping_dimeas_z", "v_force_z",
            "v_force_cmd_z", "tdpa_e_obs_j", "tdpa_alpha", "tdpa_clamped",
            "tdpa_passivity_holds", "ke_cap_n_m", "overforce_escape",
            "u_nom_raw_z", "u_nom_capped_z",
            "u_shield_hyp_z", "u_sent_z", "lambda_obs", "shield_applied",
            "shield_feasible", "shield_f_ub_n", "shield_e_lb_j", "shield_w_lb_j",
            "shield_rho_v2_w", "shield_n_stop", "shield_tube_violation",
            "shield_solver_us", "shield_infeasible_reason", "shield_f_constraint_margin_n",
            "shield_energy_margin_j",
            "shield_terminal_ok", "shield_aj_ok", "shield_domain_ok",
            "shield_uncertified_brake", "shield_recovery_latched",
            "recontact_slow_latched", "v_recontact_cap_m_s", "ke_est",
            "f_des_z_eff", "v_r_z", "force_reference_scale_n",
            "force_reference_drive", "force_reference_gate_scale",
            "force_reference_accel_m_s2", "force_reference_reversal_reset",
            "force_reference_fast_clear", "force_fast_z", "retract_guard_armed",
            "retract_fast_hold", "retract_fast_stop_count", "retract_fast_rearm_count",
            "force_task_latched", "physical_contact_state",
            "physical_contact_acquire_event", "physical_contact_loss_event",
            "physical_contact_reacquire_event", "physical_contact_low_timer_s",
            "physical_contact_high_timer_s", "mass_z_eff",
            "takeover_active", "contact_present", "cap_press_z", "cap_retract_z",
            "force_pred_z", "force_dot_z", "force_barrier_contact_active",
            "contact_phase", "v_air_cmd", "ke_hat", "dob_v", "barrier_cap_floor",
            "contact_episode_rearm_event",
        )
        flow_names = (
            "xp", "vp", "v_aux", "xa", "va", "e", "edot", "fc", "v_track",
            "Pe", "Pc", "alpha_raw", "alpha", "alpha_case",
            "alpha_would_gate_m_s", "tank_energy", "psi", "Sn", "Sr_hat",
            "P_phys", "P_mismatch", "energy_phys_j", "energy_mismatch_j",
            "gamma_effective", "sign_fault", "feedback_stale", "blocked_reason",
        )
        ke_names = ("update_gated", "last_dx_m", "last_df_n", "update_count")
        contact_names = ("low_timer_s", "high_timer_s")
        outer_data = {}
        try:
            source_ctrl = getattr(outer, "controller", None)
        except Exception:
            source_ctrl = None
        ctrl_snapshot = cls._snapshot_namespace(source_ctrl, ctrl_names)
        try:
            cfg = getattr(source_ctrl, "cfg", None)
        except Exception:
            cfg = None
        ctrl_snapshot.cfg = cls._snapshot_namespace(cfg, ("euler_order", "track_axes"))
        try:
            flow = getattr(source_ctrl, "bidirectional_flow", None)
        except Exception:
            flow = None
        ctrl_snapshot.bidirectional_flow = cls._snapshot_namespace(flow, flow_names)
        try:
            ke = getattr(source_ctrl, "_ke_estimator", None)
        except Exception:
            ke = None
        ctrl_snapshot._ke_estimator = cls._snapshot_namespace(ke, ke_names)
        try:
            contact = getattr(source_ctrl, "_physical_contact", None)
        except Exception:
            contact = None
        ctrl_snapshot._physical_contact = cls._snapshot_namespace(contact, contact_names)
        outer_data["controller"] = ctrl_snapshot
        for name in outer_names:
            try:
                value = getattr(outer, name)
            except Exception:
                continue
            if callable(value):
                continue
            outer_data[name] = cls._portable_value(value)
        return SimpleNamespace(**outer_data)

    def write(
        self,
        t_wall,
        label,
        t_ref,
        step: JointIkStep,
        q_meas,
        pose,
        f_ext,
        outer=None,
        *,
        governor_scale: float = float("nan"),
        governor_scale_raw: float = float("nan"),
        v_max: np.ndarray | None = None,
        rail_meas_m: float = float("nan"),
        dt_actual_s: float = float("nan"),
        sensor_age_s: float = float("nan"),
        feedback_age_s: float = float("nan"),
        feedback_fresh_tick: bool = False,
        f_ext_raw: np.ndarray | None = None,
        twist_achieved_base: np.ndarray | None = None,
        v_tcp_z_actual: float = float("nan"),
        qdot_meas: np.ndarray | None = None,
        rail_target_sent_m: float | None = None,
        deadline_slack_s: float = float("nan"),
    ) -> None:
        """Queue one telemetry request without formatting or disk I/O.

        The control loop owns the producer side of this method.  It must never
        wait for the CSV writer, so admission is a single ``put_nowait``.  A
        step snapshot copies its arrays and the explicit outer snapshot keeps
        only telemetry fields, so later controller updates cannot alter a row
        waiting in the queue.
        """

        if (self._closed.is_set() or self._failed.is_set()
                or not self._worker_alive() or self._q.full()):
            self._drop()
            return
        try:
            step_snapshot = copy.copy(step)
            for name, value in vars(step).items():
                if isinstance(value, np.ndarray):
                    setattr(step_snapshot, name, value.copy())
        except Exception:
            # A logger failure is never a control failure.  Keep the original
            # object as a last-resort request payload.
            step_snapshot = step
        try:
            outer_snapshot = self._snapshot_outer(outer)
        except Exception:
            # Missing outer telemetry is preferable to sending an unpickleable
            # controller object into the IPC feeder.
            outer_snapshot = None

        def _copy_arg(value):
            if value is None:
                return None
            try:
                return np.array(value, dtype=float, copy=True)
            except Exception:
                return value

        request_args = (
            t_wall,
            label,
            t_ref,
            step_snapshot,
            _copy_arg(q_meas),
            _copy_arg(pose),
            _copy_arg(f_ext),
            outer_snapshot,
            governor_scale,
            governor_scale_raw,
            _copy_arg(v_max),
            rail_meas_m,
            dt_actual_s,
            sensor_age_s,
            feedback_age_s,
            feedback_fresh_tick,
            _copy_arg(f_ext_raw),
            _copy_arg(twist_achieved_base),
            v_tcp_z_actual,
            _copy_arg(qdot_meas),
            rail_target_sent_m,
            deadline_slack_s,
        )
        try:
            self._q.put_nowait((self._REQUEST_TAG, request_args))
        except queue.Full:
            self._drop()
        except Exception:
            self._failed.set()
            self._drop()

    def _write_impl(
        self,
        t_wall,
        label,
        t_ref,
        step: JointIkStep,
        q_meas,
        pose,
        f_ext,
        outer=None,
        governor_scale: float = float("nan"),
        governor_scale_raw: float = float("nan"),
        v_max: np.ndarray | None = None,
        rail_meas_m: float = float("nan"),
        dt_actual_s: float = float("nan"),
        sensor_age_s: float = float("nan"),
        feedback_age_s: float = float("nan"),
        feedback_fresh_tick: bool = False,
        f_ext_raw: np.ndarray | None = None,
        twist_achieved_base: np.ndarray | None = None,
        v_tcp_z_actual: float = float("nan"),
        qdot_meas: np.ndarray | None = None,
        rail_target_sent_m: float | None = None,
        deadline_slack_s: float = float("nan"),
    ) -> list:
        qm = q_meas if q_meas is not None else np.full(8, np.nan)
        ctrl = getattr(outer, "controller", None)
        is_idx = getattr(ctrl, "instability_index", float("nan"))
        is_idx_raw = getattr(ctrl, "instability_index_raw", float("nan"))
        d_eff = getattr(ctrl, "damping_z_eff", float("nan"))
        d_ke = getattr(ctrl, "damping_ke_z", float("nan"))
        d_dimeas = getattr(ctrl, "damping_dimeas_z", float("nan"))
        v_fz = getattr(ctrl, "v_force_z", float("nan"))
        v_force_cmd_z = getattr(ctrl, "v_force_cmd_z", float("nan"))
        tdpa_e_obs_j = getattr(ctrl, "tdpa_e_obs_j", float("nan"))
        tdpa_alpha = getattr(ctrl, "tdpa_alpha", float("nan"))
        tdpa_clamped = getattr(ctrl, "tdpa_clamped", False)
        tdpa_passivity_holds = getattr(ctrl, "tdpa_passivity_holds", True)
        ke_cap_n_m = getattr(ctrl, "ke_cap_n_m", float("nan"))
        overforce_escape = getattr(ctrl, "overforce_escape", False)
        u_nom_raw = getattr(ctrl, "u_nom_raw_z", float("nan"))
        u_nom_capped = getattr(ctrl, "u_nom_capped_z", float("nan"))
        u_shield_hyp = getattr(ctrl, "u_shield_hyp_z", float("nan"))
        u_sent = getattr(ctrl, "u_sent_z", float("nan"))
        lambda_obs = getattr(ctrl, "lambda_obs", float("nan"))
        shield_applied = getattr(ctrl, "shield_applied", False)
        shield_feasible = getattr(ctrl, "shield_feasible", True)
        f_ub_n = getattr(ctrl, "shield_f_ub_n", float("nan"))
        e_lb_j = getattr(ctrl, "shield_e_lb_j", float("nan"))
        w_lb_j = getattr(ctrl, "shield_w_lb_j", float("nan"))
        rho_v2_w = getattr(ctrl, "shield_rho_v2_w", float("nan"))
        n_stop = getattr(ctrl, "shield_n_stop", 0)
        tube_violation = getattr(ctrl, "shield_tube_violation", False)
        solver_us = getattr(ctrl, "shield_solver_us", float("nan"))
        shield_infeasible_reason = getattr(ctrl, "shield_infeasible_reason", "")
        f_constraint_margin_n = getattr(
            ctrl, "shield_f_constraint_margin_n", float("nan")
        )
        energy_margin_j = getattr(ctrl, "shield_energy_margin_j", float("nan"))
        terminal_ok = getattr(ctrl, "shield_terminal_ok", False)
        aj_ok = getattr(ctrl, "shield_aj_ok", True)
        domain_ok = getattr(ctrl, "shield_domain_ok", False)
        uncertified_brake = getattr(ctrl, "shield_uncertified_brake", False)
        recovery_latched = getattr(ctrl, "shield_recovery_latched", False)
        recontact_slow_latched = getattr(ctrl, "recontact_slow_latched", False)
        v_recontact_cap = getattr(ctrl, "v_recontact_cap_m_s", float("nan"))
        ke_est = getattr(ctrl, "ke_est", float("nan"))
        f_des_eff = getattr(ctrl, "f_des_z_eff", float("nan"))
        v_r_z = getattr(ctrl, "v_r_z", float("nan"))
        force_reference_scale = getattr(
            ctrl, "force_reference_scale_n", float("nan")
        )
        force_reference_drive = getattr(
            ctrl, "force_reference_drive", float("nan")
        )
        force_reference_gate = getattr(
            ctrl, "force_reference_gate_scale", float("nan")
        )
        force_reference_accel = getattr(
            ctrl, "force_reference_accel_m_s2", float("nan")
        )
        force_reference_reversal_reset = getattr(
            ctrl, "force_reference_reversal_reset", False
        )
        force_reference_fast_clear = getattr(
            ctrl, "force_reference_fast_clear", False
        )
        force_fast_z = getattr(ctrl, "force_fast_z", float("nan"))
        retract_guard_armed = getattr(ctrl, "retract_guard_armed", False)
        retract_fast_hold = getattr(ctrl, "retract_fast_hold", False)
        retract_fast_stop_count = getattr(
            ctrl, "retract_fast_stop_count", 0
        )
        retract_fast_rearm_count = getattr(
            ctrl, "retract_fast_rearm_count", 0
        )
        force_task_latched = getattr(ctrl, "force_task_latched", False)
        physical_contact_state = getattr(
            ctrl, "physical_contact_state", ""
        )
        physical_contact_acquire_event = getattr(
            ctrl, "physical_contact_acquire_event", False
        )
        physical_contact_loss_event = getattr(
            ctrl, "physical_contact_loss_event", False
        )
        physical_contact_reacquire_event = getattr(
            ctrl, "physical_contact_reacquire_event", False
        )
        physical_contact_tracker = getattr(ctrl, "_physical_contact", None)
        physical_contact_low_timer = getattr(
            ctrl,
            "physical_contact_low_timer_s",
            getattr(physical_contact_tracker, "low_timer_s", float("nan")),
        )
        physical_contact_high_timer = getattr(
            ctrl,
            "physical_contact_high_timer_s",
            getattr(physical_contact_tracker, "high_timer_s", float("nan")),
        )
        mass_z_eff = getattr(ctrl, "mass_z_eff", float("nan"))
        takeover = getattr(ctrl, "takeover_active", False)
        contact_present = getattr(ctrl, "contact_present", False)
        cap_press_z = getattr(ctrl, "cap_press_z", float("nan"))
        cap_retract_z = getattr(ctrl, "cap_retract_z", float("nan"))
        force_pred_z = getattr(ctrl, "force_pred_z", float("nan"))
        force_dot_z = getattr(ctrl, "force_dot_z", float("nan"))
        force_barrier_contact_active = getattr(
            ctrl, "force_barrier_contact_active", False
        )
        contact_phase = getattr(ctrl, "contact_phase", "")
        v_air_cmd = getattr(ctrl, "v_air_cmd", float("nan"))
        ke_hat = getattr(ctrl, "ke_hat", getattr(ctrl, "ke_est", float("nan")))
        dob_v = getattr(ctrl, "dob_v", float("nan"))
        barrier_cap_floor = getattr(ctrl, "barrier_cap_floor", float("nan"))
        ke_tracker = getattr(ctrl, "_ke_estimator", None)
        ke_update_gated = getattr(ke_tracker, "update_gated", False)
        ke_dx_m = getattr(ke_tracker, "last_dx_m", float("nan"))
        ke_df_n = getattr(ke_tracker, "last_df_n", float("nan"))
        ke_update_count = getattr(ke_tracker, "update_count", 0)
        flow = getattr(ctrl, "bidirectional_flow", None)
        flow_xp = getattr(flow, "xp", float("nan"))
        flow_vp = getattr(flow, "vp", float("nan"))
        flow_v_aux = getattr(flow, "v_aux", float("nan"))
        flow_xa = getattr(flow, "xa", float("nan"))
        flow_va = getattr(flow, "va", float("nan"))
        flow_e = getattr(flow, "e", float("nan"))
        flow_edot = getattr(flow, "edot", float("nan"))
        flow_fc = getattr(flow, "fc", float("nan"))
        flow_v_track = getattr(flow, "v_track", float("nan"))
        flow_pe = getattr(flow, "Pe", float("nan"))
        flow_pc = getattr(flow, "Pc", float("nan"))
        flow_alpha_target = getattr(flow, "alpha_raw", float("nan"))
        flow_alpha = getattr(flow, "alpha", float("nan"))
        flow_alpha_case = getattr(flow, "alpha_case", "")
        flow_would_gate = getattr(flow, "alpha_would_gate_m_s", float("nan"))
        flow_edot_aligned = getattr(
            flow, "mismatch_velocity_aligned", float("nan")
        )
        flow_tank = getattr(flow, "tank_energy", float("nan"))
        flow_psi = getattr(flow, "psi", float("nan"))
        flow_sn = getattr(flow, "Sn", float("nan"))
        flow_sr = getattr(flow, "Sr_hat", float("nan"))
        flow_p_phys = getattr(flow, "P_phys", float("nan"))
        flow_p_mismatch = getattr(flow, "P_mismatch", float("nan"))
        flow_e_phys = getattr(flow, "energy_phys_j", float("nan"))
        flow_e_mismatch = getattr(flow, "energy_mismatch_j", float("nan"))
        flow_gamma = getattr(flow, "gamma_effective", float("nan"))
        flow_sign_fault = getattr(flow, "sign_fault", True)
        flow_stale = getattr(flow, "feedback_stale", True)
        flow_blocked = getattr(flow, "blocked_reason", "")
        episode_rearm = getattr(ctrl, "contact_episode_rearm_event", False)
        episode_release_s = getattr(
            ctrl, "contact_episode_release_s", float("nan")
        )
        raw_comp = (
            np.asarray(f_ext_raw, dtype=float)
            if f_ext_raw is not None
            else np.full(6, np.nan)
        )
        twist_achieved = (
            np.asarray(twist_achieved_base, dtype=float)
            if twist_achieved_base is not None
            else np.full(6, np.nan)
        )
        qdot_norm = float(np.linalg.norm(step.qdot))
        # Max |qdot|/v_max (1.0 = saturated on at least one joint).
        if v_max is not None and np.any(v_max > 1e-9):
            qdot_max_frac = float(np.max(np.abs(step.qdot) / np.maximum(v_max, 1e-9)))
        else:
            qdot_max_frac = float("nan")
        if rail_target_sent_m is not None and np.isfinite(float(rail_target_sent_m)):
            rail_sent = float(rail_target_sent_m)
        else:
            rail_sent = float(step.q_send[0]) if step.q_send is not None else float("nan")
        try:
            q_cmd_q_meas_norm = float(
                np.linalg.norm(np.asarray(step.q_send, dtype=float) - qm)
            )
        except (TypeError, ValueError):
            q_cmd_q_meas_norm = float("nan")

        # Desired pose + motion-subspace errors (force axes zeroed / ignored).
        pose_d = getattr(outer, "last_pose_d", None)
        pose_d_arr = (
            np.asarray(pose_d, dtype=float).reshape(-1)
            if pose_d is not None
            else np.full(6, np.nan)
        )
        if pose_d_arr.size < 6:
            pose_d_arr = np.full(6, np.nan)
        pose_meas_arr = np.asarray(pose, dtype=float).reshape(-1)
        if pose_meas_arr.size < 6:
            pose_meas_arr = np.full(6, np.nan)
        vel_ff = getattr(outer, "last_vel_ff", None)
        vel_ff_arr = (
            np.asarray(vel_ff, dtype=float).reshape(-1)
            if vel_ff is not None
            else np.full(6, np.nan)
        )
        if vel_ff_arr.size < 6:
            vel_ff_arr = np.full(6, np.nan)
        motion_err_lin_mm = np.full(3, np.nan)
        motion_err_rot_deg = np.full(3, np.nan)
        motion_err_rms_mm = float("nan")
        motion_axis_peak_mm = float("nan")
        tool_y_des_m = float("nan")
        tool_y_err_mm = float("nan")
        euler_order = "xyz"
        track_axes = np.ones(6)
        ctrl_cfg = getattr(ctrl, "cfg", None) if ctrl is not None else None
        if ctrl_cfg is not None:
            euler_order = str(getattr(ctrl_cfg, "euler_order", "xyz"))
            ta = getattr(ctrl_cfg, "track_axes", None)
            if ta is not None:
                track_axes = np.asarray(ta, dtype=float).reshape(-1)
                if track_axes.size < 6:
                    track_axes = np.ones(6)
        if np.all(np.isfinite(pose_d_arr)) and np.all(np.isfinite(pose_meas_arr)):
            err_base = pose_error(pose_d_arr, pose_meas_arr, euler_order)
            r_cur = Rsc.from_euler(
                euler_order, pose_meas_arr[3:6], degrees=False
            ).as_matrix()
            err_tool = np.zeros(6, dtype=float)
            err_tool[:3] = r_cur.T @ err_base[:3]
            err_tool[3:6] = r_cur.T @ err_base[3:6]
            ta6 = np.asarray(track_axes, dtype=float)[:6]
            # Force-axis components excluded from accuracy (NaN in per-axis cols).
            for i in range(3):
                if ta6[i] > 0.5:
                    motion_err_lin_mm[i] = float(err_tool[i] * 1000.0)
                else:
                    motion_err_lin_mm[i] = float("nan")
            for i in range(3):
                if ta6[3 + i] > 0.5:
                    motion_err_rot_deg[i] = float(np.degrees(err_tool[3 + i]))
                else:
                    motion_err_rot_deg[i] = float("nan")
            lin_tracked = motion_err_lin_mm[np.isfinite(motion_err_lin_mm)]
            if lin_tracked.size:
                motion_err_rms_mm = float(np.sqrt(np.mean(np.square(lin_tracked))))
                motion_axis_peak_mm = float(np.max(np.abs(lin_tracked)))
            # SIN fixture alias: tool-Y from general des/meas (control frame).
            tool_y_des_m = float((r_cur.T @ pose_d_arr[:3])[1])
            if np.isfinite(motion_err_lin_mm[1]):
                tool_y_err_mm = float(motion_err_lin_mm[1])
            elif ta6[1] > 0.5:
                tool_y_meas = float((r_cur.T @ pose_meas_arr[:3])[1])
                tool_y_err_mm = float((tool_y_des_m - tool_y_meas) * 1000.0)

        def _fmt6(arr: np.ndarray | None) -> list[str]:
            if arr is None:
                return [""] * 6
            vals = np.asarray(arr, dtype=float).reshape(-1)
            if vals.size < 6:
                vals = np.pad(vals, (0, 6 - int(vals.size)), constant_values=np.nan)
            return [
                f"{float(v):.6f}" if np.isfinite(v) else ""
                for v in vals[:6]
            ]

        def _fmt8(arr: np.ndarray | None) -> list[str]:
            if arr is None:
                return [""] * 8
            vals = np.asarray(arr, dtype=float).reshape(-1)
            if vals.size < 8:
                vals = np.pad(vals, (0, 8 - int(vals.size)), constant_values=np.nan)
            return [
                f"{float(v):.6f}" if np.isfinite(v) else ""
                for v in vals[:8]
            ]

        def _fmt3(arr: np.ndarray, prec: int = 4) -> list[str]:
            return [
                f"{float(v):.{prec}f}" if np.isfinite(v) else ""
                for v in np.asarray(arr, dtype=float).reshape(-1)[:3]
            ]

        comfort = np.asarray(
            getattr(step, "comfort_slack", np.zeros(7)), dtype=float
        ).reshape(-1)
        if comfort.size < 7:
            comfort = np.pad(comfort, (0, 7 - int(comfort.size)))
        comfort = comfort[:7]
        pad_fields = self._fmt_pad_fields(outer)
        controller_mode = str(getattr(step, "controller_mode", "") or "none")
        # The formatter owns the IPC snapshots; these arrays are only read here.
        qm = np.asarray(qm, dtype=float)
        pose = np.asarray(pose, dtype=float)
        f_ext = np.asarray(f_ext, dtype=float)
        if f_ext.size < 6:
            f_ext = np.pad(f_ext, (0, 6 - int(f_ext.size)), constant_values=np.nan)
        if raw_comp.size < 6:
            raw_comp = np.pad(
                raw_comp, (0, 6 - int(raw_comp.size)), constant_values=np.nan
            )
        # Translational power only (f·v).  Not full P_ext, not P_leak.
        p_ext_trans = float("nan")
        if (
            f_ext.size >= 3
            and twist_achieved.size >= 3
            and np.isfinite(f_ext[:3]).all()
            and np.isfinite(twist_achieved[:3]).all()
        ):
            p_ext_trans = float(
                f_ext[0] * twist_achieved[0]
                + f_ext[1] * twist_achieved[1]
                + f_ext[2] * twist_achieved[2]
            )
        try:
            step.P_ext_trans = float(p_ext_trans)
        except Exception:
            pass
        arm_ns = int(getattr(step, "arm_send_mono_ns", 0) or 0)
        q_send_arr = np.asarray(step.q_send, dtype=float).reshape(-1)
        arm_qdot_wall = None
        if (
            self._prev_arm_send_ns > 0
            and arm_ns > self._prev_arm_send_ns
            and q_send_arr.size >= 8
            and self._prev_q_send_arm is not None
        ):
            dt_send = (arm_ns - self._prev_arm_send_ns) * 1.0e-9
            if dt_send > 0.0:
                arm_qdot_wall = (
                    q_send_arr[1:8] - self._prev_q_send_arm
                ) / dt_send
        if arm_ns > 0 and q_send_arr.size >= 8:
            self._prev_arm_send_ns = arm_ns
            self._prev_q_send_arm = q_send_arr[1:8].copy()
        # Hybrid TFF tilt telemetry is kept on the outer object.  These values
        # have already been copied into the IPC snapshot, so formatting them
        # here cannot observe later controller mutations.
        def _fmt_outer_float(name: str, precision: int = 6) -> str:
            try:
                value = float(getattr(outer, name, float("nan")))
            except (TypeError, ValueError, OverflowError):
                return ""
            return f"{value:.{precision}f}" if np.isfinite(value) else ""

        tilt_tau_y = _fmt_outer_float("last_tau_y")
        tilt_tau_error_y = _fmt_outer_float("last_tau_error_y")
        tilt_omega_y = _fmt_outer_float("last_omega_y")
        tilt_theta = _fmt_outer_float("last_theta_tilt")
        tilt_engaged = int(bool(getattr(outer, "last_tilt_engaged", False)))
        tilt_frozen = int(bool(getattr(outer, "last_tilt_frozen", False)))
        tilt_capped = int(bool(getattr(outer, "last_tilt_capped", False)))
        tilt_stalled = int(bool(getattr(outer, "last_tilt_stalled", False)))
        tilt_stop_reason = str(getattr(outer, "last_tilt_stop_reason", "") or "")
        tilt_cop_x = _fmt_outer_float("last_cop_x", precision=9)
        tilt_cop_r = _fmt_outer_float("last_cop_r", precision=9)
        tilt_on_tube = int(bool(getattr(outer, "last_on_tube", False)))
        tilt_deadband = _fmt_outer_float("last_tilt_deadband_nm")
        twist_base_fields = [f"{v:.5f}" for v in step.twist_base]
        # Formatting is deliberately performed by the worker before its
        # csv.writer call.  The producer only queues the raw request above.
        return self._checked_row(
            [
                f"{t_wall:.4f}",
                label,
                controller_mode,
                f"{t_ref:.4f}",
            ]
            + [f"{v:.6f}" for v in step.q_send]
            + [f"{v:.6f}" for v in qm]
            + [f"{v:.6f}" for v in pose]
            + twist_base_fields
            + twist_base_fields
            + [f"{v:.5f}" for v in twist_achieved]
            + [f"{step.cart_err_mm:.3f}", f"{np.degrees(step.follow_err_rad):.4f}",
               f"{step.slack_norm:.5f}", step.n_cbf_active,
               int(step.vel_clamped), int(step.acc_clamped), int(step.pos_clamped),
               f"{f_ext[0]:.3f}", f"{f_ext[1]:.3f}", f"{f_ext[2]:.3f}",
               f"{f_ext[3]:.4f}", f"{f_ext[4]:.4f}", f"{f_ext[5]:.4f}",
               f"{p_ext_trans:.6f}" if np.isfinite(p_ext_trans) else "",
               f"{is_idx:.4f}", f"{is_idx_raw:.4f}", f"{is_idx:.4f}",
               f"{d_eff:.2f}",
               f"{d_ke:.2f}", f"{d_dimeas:.2f}",
               f"{v_fz:.5f}", f"{ke_est:.1f}",
               f"{f_des_eff:.3f}", f"{v_r_z:.5f}",
               f"{force_reference_scale:.4f}",
               f"{force_reference_drive:.6f}",
               f"{force_reference_gate:.4f}",
               f"{force_reference_accel:.6f}",
               int(bool(force_reference_reversal_reset)),
               int(bool(force_reference_fast_clear)),
               f"{force_fast_z:.3f}",
               int(bool(retract_guard_armed)),
               int(bool(retract_fast_hold)),
               int(retract_fast_stop_count),
               int(retract_fast_rearm_count),
               int(bool(force_task_latched)),
               str(physical_contact_state),
               int(bool(physical_contact_acquire_event)),
               int(bool(physical_contact_loss_event)),
               int(bool(physical_contact_reacquire_event)),
               f"{float(physical_contact_low_timer):.6f}",
               f"{float(physical_contact_high_timer):.6f}",
               f"{mass_z_eff:.4f}",
               int(bool(takeover)),
               f"{dt_actual_s:.6f}",
               (
                   f"{float(deadline_slack_s):.6f}"
                   if np.isfinite(deadline_slack_s)
                   else ""
               ),
               f"{sensor_age_s:.6f}",
               f"{feedback_age_s:.6f}", int(bool(feedback_fresh_tick)),
               f"{raw_comp[0]:.3f}", f"{raw_comp[1]:.3f}", f"{raw_comp[2]:.3f}",
               f"{raw_comp[3]:.4f}", f"{raw_comp[4]:.4f}", f"{raw_comp[5]:.4f}",
               f"{v_tcp_z_actual:.6f}", int(bool(contact_present)),
               f"{force_pred_z:.4f}", f"{force_dot_z:.4f}",
               f"{cap_press_z:.6f}", f"{cap_retract_z:.6f}",
               int(bool(ke_update_gated)), f"{ke_dx_m:.8f}", f"{ke_df_n:.5f}",
               int(ke_update_count),
               f"{governor_scale:.4f}", f"{governor_scale_raw:.4f}",
               f"{step.sigma_min:.5f}",
               f"{qdot_norm:.5f}", f"{qdot_max_frac:.4f}",
               f"{step.qdot_ff_norm:.5f}", f"{step.tcp_jump_mm:.3f}",
               f"{rail_sent:.6f}",
               f"{rail_meas_m:.6f}" if np.isfinite(rail_meas_m) else "",
               (
                   f"{float(step.q_send[0]) - float(qm[0]):.6f}"
                   if (
                       step.q_send is not None
                       and np.isfinite(float(step.q_send[0]))
                       and np.isfinite(float(qm[0]))
                   )
                   else ""
               ),
               f"{step.rail_vel_pin:.6f}" if np.isfinite(step.rail_vel_pin) else "",
               int(bool(step.plan_drives_rail)),
               f"{step.rail_qdot_ff:.6f}" if np.isfinite(step.rail_qdot_ff) else "",
               (
                   f"{float(step.rail_q_hat_m):.6f}"
                   if np.isfinite(float(getattr(step, "rail_q_hat_m", float("nan"))))
                   else ""
               ),
               (
                   f"{float(step.rail_goal_err_m):.6f}"
                   if np.isfinite(float(getattr(step, "rail_goal_err_m", float("nan"))))
                   else ""
               ),
               *_fmt6(pose_d_arr),
               *_fmt6(pose_meas_arr),
               *_fmt3(motion_err_lin_mm, prec=3),
               *_fmt3(motion_err_rot_deg, prec=4),
               f"{motion_err_rms_mm:.3f}" if np.isfinite(motion_err_rms_mm) else "",
               (
                   f"{motion_axis_peak_mm:.3f}"
                   if np.isfinite(motion_axis_peak_mm)
                   else ""
               ),
               *_fmt6(vel_ff_arr),
               (
                   f"{step.rail_contrib_m_s:.6f}"
                   if np.isfinite(step.rail_contrib_m_s)
                   else ""
               ),
               (
                   f"{step.arm_contrib_m_s:.6f}"
                   if np.isfinite(step.arm_contrib_m_s)
                   else ""
               ),
               (
                   f"{step.arm_contrib_m_s:.6f}"
                   if np.isfinite(step.arm_contrib_m_s)
                   else ""
               ),
               (
                   f"{step.rail_motion_share:.4f}"
                   if np.isfinite(step.rail_motion_share)
                   else ""
               ),
               (
                   f"{step.rail_exec_for_qp_m_s:.6f}"
                   if np.isfinite(
                       getattr(step, "rail_exec_for_qp_m_s", float("nan"))
                   )
                   else ""
               ),
               (
                   f"{step.wln_scale_rail:.4f}"
                   if np.isfinite(getattr(step, "wln_scale_rail", float("nan")))
                   else ""
               ),
               (
                   f"{step.wln_scale_arm_max:.4f}"
                   if np.isfinite(getattr(step, "wln_scale_arm_max", float("nan")))
                   else ""
               ),
               (
                   f"{step.waste_ratio:.4f}"
                   if np.isfinite(getattr(step, "waste_ratio", float("nan")))
                   else ""
               ),
               (
                   f"{step.rail_ff_m:.6f}"
                   if np.isfinite(getattr(step, "rail_ff_m", float("nan")))
                   else ""
               ),
               (
                   f"{step.rail_posture_err_m:.6f}"
                   if np.isfinite(getattr(step, "rail_posture_err_m", float("nan")))
                   else ""
               ),
               int(bool(step.rail_escape_active)),
               f"{step.psi_deg:.4f}" if np.isfinite(step.psi_deg) else "",
               f"{step.psi_ref_deg:.4f}" if np.isfinite(step.psi_ref_deg) else "",
               (
                   f"{step.psi_retarget_score:.6f}"
                   if np.isfinite(step.psi_retarget_score)
                   else ""
               ),
               f"{step.d_pref_m:.6f}" if np.isfinite(step.d_pref_m) else "",
               (
                   f"{step.d_star_m:.6f}"
                   if np.isfinite(getattr(step, "d_star_m", float("nan")))
                   else ""
               ),
               (
                   f"{step.psi_star_deg:.4f}"
                   if np.isfinite(getattr(step, "psi_star_deg", float("nan")))
                   else ""
               ),
               (
                   f"{step.homotopy_s:.6f}"
                   if np.isfinite(getattr(step, "homotopy_s", float("nan")))
                   else ""
               ),
               (
                   f"{step.minmax_margin:.6f}"
                   if np.isfinite(getattr(step, "minmax_margin", float("nan")))
                   else ""
               ),
               (
                   f"{step.elbow_margin_rad:.6f}"
                   if np.isfinite(step.elbow_margin_rad)
                   else ""
               ),
               (
                   f"{step.wrist_open_rad:.6f}"
                   if np.isfinite(step.wrist_open_rad)
                   else ""
               ),
               "1" if bool(getattr(step, "family_ok", True)) else "0",
               f"{tool_y_des_m:.6f}" if np.isfinite(tool_y_des_m) else "",
               f"{tool_y_err_mm:.3f}" if np.isfinite(tool_y_err_mm) else "",
               str(contact_phase),
               f"{float(v_air_cmd):.6f}" if np.isfinite(v_air_cmd) else "",
               f"{float(ke_hat):.4f}" if np.isfinite(ke_hat) else "",
               f"{float(dob_v):.6f}" if np.isfinite(dob_v) else "",
               (
                   f"{float(barrier_cap_floor):.6f}"
                   if np.isfinite(barrier_cap_floor)
                   else ""
               ),
               f"{flow_xp:.8f}", f"{flow_vp:.8f}", f"{flow_v_aux:.8f}",
               f"{flow_xa:.8f}", f"{flow_va:.8f}", f"{flow_e:.8f}",
               f"{flow_edot:.8f}", f"{flow_fc:.8f}", f"{flow_v_track:.8f}",
               f"{flow_pe:.8f}", f"{flow_pc:.8f}",
               f"{flow_alpha_target:.8f}", f"{flow_alpha:.8f}",
               str(flow_alpha_case), f"{flow_tank:.9f}", f"{flow_psi:.8f}",
               f"{flow_sn:.9f}", f"{flow_sr:.9f}", f"{flow_p_phys:.8f}",
               f"{flow_p_mismatch:.8f}", f"{flow_e_phys:.9f}",
               f"{flow_e_mismatch:.9f}", f"{flow_gamma:.8f}",
               f"{float(flow_would_gate):.8f}",
               f"{float(flow_edot_aligned):.8f}",
               int(bool(flow_sign_fault)), int(bool(flow_stale)),
               str(flow_blocked), int(bool(episode_rearm)),
               f"{episode_release_s:.6f}",
               int(bool(force_barrier_contact_active)),
               str(step.qp_backend), str(step.qp_solver_status),
               int(step.qp_solver_iterations),
               f"{step.qp_solver_solve_ms:.6f}",
               int(step.qp_solver_call_count),
               int(bool(step.qp_solver_overrun)),
               str(getattr(step, "qp1_status", "not_run")),
               str(getattr(step, "qp2_status", "not_run")),
               f"{float(getattr(step, 'qp1_solve_ms', 0.0)):.6f}",
               f"{float(getattr(step, 'qp2_solve_ms', 0.0)):.6f}",
               f"{float(getattr(step, 'qp_assembly_ms', 0.0)):.6f}",
               f"{float(getattr(step, 'qp_fallback_ms', 0.0)):.6f}",
               f"{float(getattr(step, 'qpik_total_ms', 0.0)):.6f}",
               int(bool(getattr(step, "qp2_fallback", False))),
               *(
                   f"{v:.4f}" if np.isfinite(v) else ""
                   for v in (
                       getattr(step, "tick_inner_ms", float("nan")),
                       getattr(step, "tick_send_ms", float("nan")),
                       getattr(step, "tick_log_ms", float("nan")),
                   )
               ),
               f"{step.qpik_alpha:.8f}", f"{step.qpik_beta:.8f}",
               f"{step.qpik_authority:.8f}",
               f"{step.qpik_equality_residual_max:.9e}",
               f"{step.qpik_hard_residual_max:.9e}",
               int(bool(step.qpik_anchor_valid)),
               int(bool(step.qpik_recovery_overflow)),
               self._json_field(step.qpik_protected_nominal_overflow),
               self._json_field(step.qpik_recovery_caps),
               self._json_field(step.qpik_recovery_overflow_indices),
               self._json_field(step.hard_active_constraint_ids),
               self._json_field(step.protected_target),
               self._json_field(step.protected_achieved),
               self._json_field(step.protected_residual),
               self._json_field(step.scan_target),
               self._json_field(step.scan_achieved),
               self._json_field(step.scan_residual),
               self._json_field(step.qpik_working_slack),
               self._json_field(step.qpik_collision_slack),
               f"{step.qpik_dexterity_slack:.9e}",
               f"{step.qpik_branch_slack:.9e}",
               f"{step.rail_macro_pref_v:.8f}",
               f"{step.rail_center_pref_v:.8f}", f"{step.qdot[0]:.8f}",
               f"{step.arm_risk_pref_norm:.8f}",
               self._json_field(step.arm_risk_pref),
               f"{step.risk_direction_cosine:.8f}",
               self._json_field(step.path_velocity_xy),
               self._json_field(step.feedback_xy_raw),
               self._json_field(step.feedback_xy_filtered),
               self._json_field(step.rail_xy_contribution),
               self._json_field(step.arm_xy_contribution),
               f"{step.rail_task_projection:.8f}",
               f"{step.rail_arm_cancel:.8f}",
               f"{step.rail_decomposition_error:.9e}",
               f"{step.arm_health:.8f}",
               f"{step.joint_margin_rad:.8f}", f"{step.wrist_margin_rad:.8f}",
               f"{step.wrist_singularity:.8f}",
               f"{step.accepted_reference_lag_s:.6f}",
               f"{step.pre_solve_feedback_age_s:.6f}",
               f"{step.post_solve_feedback_age_s:.6f}",
               f"{q_cmd_q_meas_norm:.8f}",
               str(step.fallback_level), str(step.fallback_reason),
               int(bool(step.solver_fault_latched)),
               self._json_compact(step.qdot),
               int(bool(getattr(step, "post_qp_step_clamp_enabled", True))),
               int(bool(getattr(step, "post_step_would_clamp", False))),
               int(bool(getattr(step, "post_step_clamp_applied", False))),
               (
                   f"{float(step.dt_nom_s):.9e}"
                   if np.isfinite(getattr(step, "dt_nom_s", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.dt_int_s):.9e}"
                   if np.isfinite(getattr(step, "dt_int_s", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.box_h1_s):.9e}"
                   if np.isfinite(getattr(step, "box_h1_s", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.box_h2_s):.9e}"
                   if np.isfinite(getattr(step, "box_h2_s", float("nan")))
                   else ""
               ),
               self._json_field(getattr(step, "qdot_raw", None)),
               self._json_field(getattr(step, "qdot_pre_commit", None)),
               self._json_field(getattr(step, "qdot_committed", None)),
               self._json_field(getattr(step, "qdot_prev_used", None)),
               self._json_field(getattr(step, "qdot_prev2_used", None)),
               self._json_field(getattr(step, "box_lo", None)),
               self._json_field(getattr(step, "box_hi", None)),
               self._json_field(getattr(step, "post_step_shadow_q", None)),
               self._json_compact(step.q_send),
               (
                   str(int(arm_ns))
                   if arm_ns > 0
                   else ""
               ),
               (
                   str(int(step.rail_target_publish_mono_ns))
                   if int(getattr(step, "rail_target_publish_mono_ns", 0) or 0) > 0
                   else ""
               ),
               (
                   str(int(step.rail_fa24_write_mono_ns))
                   if int(getattr(step, "rail_fa24_write_mono_ns", 0) or 0) > 0
                   else ""
               ),
               (
                   str(int(step.rail_encoder_sample_mono_ns))
                   if int(getattr(step, "rail_encoder_sample_mono_ns", 0) or 0) > 0
                   else ""
               ),
               self._json_field(arm_qdot_wall),
               int(bool(step.rail_sat)),
               (
                   f"{float(step.rail_exec_velocity_m_s):.8f}"
                   if np.isfinite(step.rail_exec_velocity_m_s) else ""
               ),
               (
                   f"{float(step.rail_measured_velocity_m_s):.8f}"
                   if np.isfinite(step.rail_measured_velocity_m_s) else ""
               ),
               (
                   f"{float(step.rail_commanded_velocity_m_s):.8f}"
                   if np.isfinite(step.rail_commanded_velocity_m_s) else ""
               ),
               (
                   f"{float(step.rail_commanded_acceleration_m_s2):.8f}"
                   if np.isfinite(step.rail_commanded_acceleration_m_s2) else ""
               ),
               (
                   f"{float(step.rail_feedback_age_s):.6f}"
                   if np.isfinite(step.rail_feedback_age_s) else ""
               ),
               (
                   f"{float(step.a_mirror_frac):.6f}"
                   if np.isfinite(step.a_mirror_frac) else ""
               ),
               (
                   f"{float(step.j_mirror_frac):.6f}"
                   if np.isfinite(step.j_mirror_frac) else ""
               ),
               int(bool(step.last_limit_saturated)),
               int(bool(step.keep_task_weight)),
               f"{float(step.pref_slack_scale):.4f}",
               (
                   f"{float(step.rail_task_vel):.6f}"
                   if np.isfinite(step.rail_task_vel)
                   else ""
               ),
               (
                   f"{float(step.rail_box_lo):.8f}"
                   if np.isfinite(getattr(step, "rail_box_lo", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_box_hi):.8f}"
                   if np.isfinite(getattr(step, "rail_box_hi", float("nan")))
                   else ""
               ),
               (
                   str(int(step.rail_bind_lo))
                   if np.isfinite(getattr(step, "rail_bind_lo", float("nan")))
                   else ""
               ),
               (
                   str(int(step.rail_bind_hi))
                   if np.isfinite(getattr(step, "rail_bind_hi", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_task_vel_used):.8f}"
                   if np.isfinite(getattr(step, "rail_task_vel_used", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_h1):.9e}"
                   if np.isfinite(getattr(step, "rail_h1", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_h2):.9e}"
                   if np.isfinite(getattr(step, "rail_h2", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_qdot_prev):.8f}"
                   if np.isfinite(getattr(step, "rail_qdot_prev", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.rail_qdot_prev2):.8f}"
                   if np.isfinite(getattr(step, "rail_qdot_prev2", float("nan")))
                   else ""
               ),
               f"{float(step.v_escape):.6f}" if np.isfinite(step.v_escape) else "",
               f"{float(step.v_reach):.6f}" if np.isfinite(step.v_reach) else "",
               f"{float(step.v_ff_rail):.6f}" if np.isfinite(step.v_ff_rail) else "",
               f"{float(step.u_alloc):.6f}" if np.isfinite(step.u_alloc) else "",
               f"{float(step.u_posture):.6f}" if np.isfinite(step.u_posture) else "",
               f"{float(getattr(step, 'u_mid', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_mid", float("nan"))) else "",
               f"{float(step.v_r_ref):.6f}" if np.isfinite(step.v_r_ref) else "",
               f"{float(getattr(step, 'u_task_raw', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_task_raw", float("nan"))) else "",
               f"{float(getattr(step, 'u_task_feasible', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_task_feasible", float("nan"))) else "",
               f"{float(getattr(step, 'u_pi_raw', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_pi_raw", float("nan"))) else "",
               f"{float(getattr(step, 'u_mid_cmd', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_mid_cmd", float("nan"))) else "",
               f"{float(getattr(step, 'u_post_raw', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_post_raw", float("nan"))) else "",
               f"{float(getattr(step, 'u_post_feasible', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_post_feasible", float("nan"))) else "",
               f"{float(getattr(step, 'u_mid_applied', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_mid_applied", float("nan"))) else "",
               f"{float(getattr(step, 'd_star_dot_cmd', float('nan'))):.6f}" if np.isfinite(getattr(step, "d_star_dot_cmd", float("nan"))) else "",
               f"{float(getattr(step, 'u_escape_raw', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_escape_raw", float("nan"))) else "",
               f"{float(getattr(step, 'u_escape_feasible', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_escape_feasible", float("nan"))) else "",
               f"{float(getattr(step, 'escape_active', float('nan'))):.6f}" if np.isfinite(getattr(step, "escape_active", float("nan"))) else "",
               f"{float(getattr(step, 'escape_dir', float('nan'))):.6f}" if np.isfinite(getattr(step, "escape_dir", float("nan"))) else "",
               f"{float(getattr(step, 'u_base', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_base", float("nan"))) else "",
               f"{float(getattr(step, 'u_feasible', float('nan'))):.6f}" if np.isfinite(getattr(step, "u_feasible", float("nan"))) else "",
               f"{float(getattr(step, 'v_r_lpf', float('nan'))):.6f}" if np.isfinite(getattr(step, "v_r_lpf", float("nan"))) else "",
               f"{float(getattr(step, 'e_d', float('nan'))):.6f}" if np.isfinite(getattr(step, "e_d", float("nan"))) else "",
               f"{float(getattr(step, 'V_d_proxy', float('nan'))):.6f}" if np.isfinite(getattr(step, "V_d_proxy", float("nan"))) else "",
               f"{float(getattr(step, 'j4_design_slack', float('nan'))):.6f}" if np.isfinite(getattr(step, "j4_design_slack", float("nan"))) else "",
               f"{float(getattr(step, 'comp_projected_frac', 0.0)):.6f}",
               int(bool(getattr(step, "rail_coast_active", False))),
               (
                   f"{float(step.rail_feedback_reject_streak_s):.6f}"
                   if np.isfinite(getattr(step, "rail_feedback_reject_streak_s", float("nan")))
                   else ""
               ),
               "1" if bool(step.wall_override) else "0",
               "1" if bool(step.slack_zero_feasible) else "0",
               f"{float(step.sigma_arm):.5f}" if np.isfinite(step.sigma_arm) else "",
               f"{float(step.sns_scale):.4f}",
               (
                   f"{float(step.nullspace_norm):.6f}"
                   if np.isfinite(step.nullspace_norm)
                   else ""
               ),
               (
                   f"{float(getattr(step, 'nullspace_centering_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "nullspace_centering_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'nullspace_manip_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "nullspace_manip_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'nullspace_arm_angle_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "nullspace_arm_angle_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'nullspace_damping_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "nullspace_damping_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'nullspace_rail_lock_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "nullspace_rail_lock_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'sat_scale', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "sat_scale", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'sec_target_norm', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "sec_target_norm", float("nan")))
                   else ""
               ),
               (
                   f"{float(step.cbf_min_dist):.6f}"
                   if np.isfinite(step.cbf_min_dist)
                   else ""
               ),
               str(step.cbf_pair),
               f"{float(getattr(step, 'e_shape_norm', 0.0)):.6f}",
               f"{float(getattr(step, 'e_qp_norm', 0.0)):.6f}",
               f"{float(getattr(step, 'e_exec_norm', 0.0)):.6f}",
               int(bool(getattr(step, "quiescent", False))),
               int(bool(getattr(step, "secondary_suppressed", False))),
               int(bool(getattr(step, "command_stale", False))),
               int(bool(getattr(step, "joint_limited", False))),
               int(bool(getattr(step, "rail_limited", False))),
               int(bool(getattr(step, "wall_active", False))),
               *_fmt8(
                   qdot_meas
                   if qdot_meas is not None
                   else getattr(step, "qdot_meas", None)
               ),
               *_fmt6(getattr(step, "v_cmd", step.twist_base)),
               *_fmt6(getattr(step, "path_twist", None)),
               *_fmt6(getattr(step, "feedback_twist", None)),
               *(f"{float(v):.9e}" for v in comfort),
               *pad_fields,
               (
                   f"{float(v_force_cmd_z):.6f}"
                   if np.isfinite(float(v_force_cmd_z))
                   else ""
               ),
               (
                   f"{float(tdpa_e_obs_j):.8f}"
                   if np.isfinite(float(tdpa_e_obs_j))
                   else ""
               ),
               (
                   f"{float(tdpa_alpha):.4f}"
                   if np.isfinite(float(tdpa_alpha))
                   else ""
               ),
               int(bool(tdpa_clamped)),
               int(bool(tdpa_passivity_holds)),
               f"{float(ke_cap_n_m):.4f}" if np.isfinite(float(ke_cap_n_m)) else "",
               int(bool(overforce_escape)),
               f"{float(u_nom_raw):.6f}" if np.isfinite(float(u_nom_raw)) else "",
               f"{float(u_nom_capped):.6f}" if np.isfinite(float(u_nom_capped)) else "",
               f"{float(u_shield_hyp):.6f}" if np.isfinite(float(u_shield_hyp)) else "",
               f"{float(u_sent):.6f}" if np.isfinite(float(u_sent)) else "",
               f"{float(lambda_obs):.6f}" if np.isfinite(float(lambda_obs)) else "",
               int(bool(shield_applied)),
               int(bool(shield_feasible)),
               f"{float(f_ub_n):.6f}" if np.isfinite(float(f_ub_n)) else "",
               f"{float(e_lb_j):.8f}" if np.isfinite(float(e_lb_j)) else "",
               f"{float(w_lb_j):.8f}" if np.isfinite(float(w_lb_j)) else "",
               f"{float(rho_v2_w):.8f}" if np.isfinite(float(rho_v2_w)) else "",
               int(n_stop),
               int(bool(tube_violation)),
               f"{float(solver_us):.2f}" if np.isfinite(float(solver_us)) else "",
               str(shield_infeasible_reason or ""),
               (
                   f"{float(f_constraint_margin_n):.6f}"
                   if np.isfinite(float(f_constraint_margin_n))
                   else ""
               ),
               (
                   f"{float(energy_margin_j):.8f}"
                   if np.isfinite(float(energy_margin_j))
                   else ""
               ),
               int(bool(terminal_ok)),
               int(bool(aj_ok)),
               int(bool(domain_ok)),
               int(bool(uncertified_brake)),
               int(bool(recovery_latched)),
               int(bool(recontact_slow_latched)),
               (
                   f"{float(v_recontact_cap):.6f}"
                   if np.isfinite(float(v_recontact_cap))
                   else ""
               ),
               int(bool(getattr(step, "box_degenerate", False))),
               int(bool(getattr(step, "box_infeasible", False))),
               (
                   f"{float(getattr(step, 'box_excess_max', float('nan'))):.9e}"
                   if np.isfinite(getattr(step, "box_excess_max", float("nan")))
                   else ""
               ),
               int(bool(getattr(step, "manip_active", False))),
               (
                   f"{float(getattr(step, 'qdot_qp_vs_sent_max', float('nan'))):.9e}"
                   if np.isfinite(getattr(step, "qdot_qp_vs_sent_max", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'dual_cancel', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "dual_cancel", float("nan")))
                   else ""
               ),
               (
                   f"{float(getattr(step, 'secondary_alpha', float('nan'))):.6f}"
                   if np.isfinite(getattr(step, "secondary_alpha", float("nan")))
                   else ""
               ),
               *[float(getattr(step, name)) for name in ['rail_base_shaped', 'rail_base_raw', 'rail_post_committed', 'rail_total_committed', 'rail_pi_xi', 'rail_d_ref', 'rail_ref_acceleration', 'rail_preview_residual']],
            int(step.task_paused), str(step.task_pause_reason),
               *[float(x) for values in (step.v_cmd_received, step.v_cmd_feasible, step.v_tcp_estimated,
                                         step.rail_model_twist, step.arm_model_twist) for x in values],
               float(step.rail_base_committed), float(step.rail_commit_authority),
               float(step.task_progress), int(step.rail_command_rx_seq),
               int(step.rail_command_processed_seq), int(step.rail_command_written_seq),
               int(step.rail_drive_write_seq), float(step.rail_command_write_mono_s),
               step.execution_model_hash, int(step.execution_observer_validated),
               *np.asarray(step.execution_predicted_twist, dtype=float).reshape(6).tolist(),
               self._phi_source, self._phi_sha8,
               f"{float(getattr(step, 'qp_kinematics_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "qp_kinematics_ms", float("nan")))
               else "",
               f"{float(getattr(step, 'qp_collision_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "qp_collision_ms", float("nan")))
               else "",
               f"{float(getattr(step, 'qp_solve_phase_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "qp_solve_phase_ms", float("nan")))
               else "",
               f"{float(getattr(step, 'native_dispatch_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "native_dispatch_ms", float("nan")))
               else "",
               f"{float(getattr(step, 'native_roundtrip_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "native_roundtrip_ms", float("nan")))
               else "",
               f"{float(getattr(step, 'native_transport_ms', float('nan'))):.6f}"
               if np.isfinite(getattr(step, "native_transport_ms", float("nan")))
               else "",
               tilt_tau_y, tilt_tau_error_y, tilt_omega_y, tilt_theta,
               tilt_engaged, tilt_frozen, tilt_capped, tilt_stalled,
               tilt_stop_reason, tilt_cop_x, tilt_cop_r, tilt_on_tube,
               tilt_deadband,
               ]
        )

    def _checked_row(self, row: list) -> list:
        assert len(row) == len(self._HEADER), (len(row), len(self._HEADER))
        return row

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._stop.set()
        if self._worker_alive():
            try:
                self._q.put_nowait(None)
            except queue.Full:
                # The stop event is sufficient: _run exits once the bounded
                # queue has drained, without ever blocking the caller here.
                pass
            except Exception:
                pass
        worker = self._worker
        try:
            if worker is not None:
                worker.join(timeout=1.0)
                if worker.is_alive():
                    # A blocked filesystem can outlive the controller.  Do
                    # not retain a daemon process or a feeder thread forever.
                    worker.terminate()
                    worker.join(timeout=1.0)
        except Exception:
            pass
        try:
            self._q.cancel_join_thread()
            self._q.close()
        except Exception:
            pass


def _record_execution_observation(inner, step, rail_bridge, q_meas) -> None:
    """Snapshot worker provenance; optional predictor cannot modify commands."""
    try:
        observer = getattr(inner, "execution_observer", None)
        if rail_bridge is not None and getattr(rail_bridge, "enabled", False):
            sample = rail_bridge.execution_feedback
            step.rail_command_rx_seq = int(sample.command_rx_seq)
            step.rail_command_processed_seq = int(sample.command_processed_seq)
            step.rail_command_written_seq = int(sample.command_written_seq)
            step.rail_drive_write_seq = int(sample.drive_write_seq)
            step.rail_command_write_mono_s = float(sample.command_write_mono_s)
            if observer is not None and np.isfinite(sample.command_write_mono_s):
                observer.record_rail_write(sample.command_write_mono_s,
                                           sample.drive_write_seq, sample.v_cmd_m_s)
        if observer is not None:
            observer.record_arm_send(step.arm_send_mono_ns * 1e-9, step.q_send)
            step.execution_predicted_twist = observer.sample(
                time.monotonic(), inner.kin.jacobian(q_meas))
            step.execution_model_hash = observer.model_hash
            step.execution_observer_validated = observer.validated
    except (ValueError, TypeError, AttributeError, FloatingPointError):
        step.execution_predicted_twist = np.full(6, np.nan)
        step.execution_observer_validated = False


def _expand_q_meas(q_deg_or_rad: np.ndarray, rail_m: float) -> np.ndarray:
    """Realman feedback is 7 arm joints; prepend rail position for 8-DOF FK."""
    q = np.asarray(q_deg_or_rad, dtype=float)
    if q.size >= 8:
        return q[:8]
    if q.size == 7:
        return full_q_from_arm(q, rail_m)
    raise ValueError(f"expected 7 or 8 joint values, got {q.size}")


def _rail_qdot_m_s(
    rail_bridge,
    q_new: np.ndarray,
    last_q: np.ndarray | None,
    dt_feedback: float | None,
) -> float | None:
    """Rail is not in the RealMan UDP frame; use FA24 speed, else Δq0/Δt."""
    meas = getattr(rail_bridge, "measured_speed_m_s", None)
    if meas is not None:
        try:
            v_rail = float(meas)
        except (TypeError, ValueError):
            v_rail = float("nan")
        if np.isfinite(v_rail):
            return v_rail
    if (
        last_q is not None
        and dt_feedback is not None
        and 0.001 <= float(dt_feedback) <= 0.050
    ):
        return float(q_new[0] - last_q[0]) / float(dt_feedback)
    return None


@dataclass
class RailExecutionEstimate:
    position_m: float
    velocity_m_s: float
    measured_velocity_m_s: float
    commanded_velocity_m_s: float
    commanded_acceleration_m_s2: float
    sample_mono_s: float
    age_s: float
    extrapolation_age_s: float
    command_mode: str
    rejected: bool = False
    reason: str = ""


def accumulate_feedback_coast(
    streak_s: float,
    dt_s: float,
    *,
    bad: bool,
    limit_s: float,
) -> tuple[float, bool, bool]:
    """Accumulate a rejected/stale streak.

    Returns ``(new_streak_s, coast_active, should_fault)``.  A single bad
    tick coasts; only a sustained streak past ``limit_s`` is a fault.
    """

    if not bad:
        return 0.0, False, False
    new = float(streak_s) + max(float(dt_s), 0.0)
    limit = max(float(limit_s), 0.0)
    return new, True, bool(new > limit)


def _rail_execution_velocity_estimate(
    rail_bridge,
    *,
    now_s: float | None = None,
    freshness_s: float,
    feedback=None,
    require_fresh: bool = True,
    observer: RailStateObserver | None = None,
    v_r_ref: float | None = None,
    dt_s: float | None = None,
) -> RailExecutionEstimate | None:
    """Bounded rail execution estimate for strict QPIK affine compensation.

    Between two FA24 samples the measured velocity is propagated with the
    worker's latest commanded acceleration over the true sample age, but
    never farther than two configured rail polls.  A sample older than
    ``freshness_s`` still coasts on that last reading (USB jitter must not
    kill the task).  Missing or non-finite feedback is a fault only when
    ``require_fresh`` is true.  Before the first sample the caller should
    pass ``require_fresh=False`` so a cold Modbus poll can finish; the QP
    then uses its existing command-velocity ZOH.
    """
    if rail_bridge is None or not getattr(rail_bridge, "enabled", False):
        return None
    now = time.monotonic() if now_s is None else float(now_s)
    try:
        if feedback is None:
            feedback = rail_bridge.execution_feedback
        position = float(feedback.position_m)
        sample_t = float(feedback.sample_mono_s)
        v_meas = float(feedback.v_meas_m_s)
        v_cmd = float(feedback.v_cmd_m_s)
        a_cmd = float(feedback.a_cmd_m_s2)
        feedback_valid = bool(getattr(feedback, "valid", True))
        mode_obj = feedback.command_mode
    except Exception as exc:
        if not require_fresh:
            return None
        return RailExecutionEstimate(
            position_m=float("nan"),
            velocity_m_s=0.0,
            measured_velocity_m_s=0.0,
            commanded_velocity_m_s=0.0,
            commanded_acceleration_m_s2=0.0,
            sample_mono_s=float("nan"),
            age_s=float("inf"),
            extrapolation_age_s=0.0,
            command_mode="",
            rejected=True,
            reason=f"unavailable:{exc}",
        )
    values = (now, position, sample_t, v_meas, v_cmd, a_cmd)
    if not all(np.isfinite(value) for value in values):
        if not require_fresh:
            return None
        return RailExecutionEstimate(
            position_m=position if np.isfinite(position) else float("nan"),
            velocity_m_s=0.0,
            measured_velocity_m_s=v_meas if np.isfinite(v_meas) else 0.0,
            commanded_velocity_m_s=v_cmd if np.isfinite(v_cmd) else 0.0,
            commanded_acceleration_m_s2=a_cmd if np.isfinite(a_cmd) else 0.0,
            sample_mono_s=sample_t if np.isfinite(sample_t) else float("nan"),
            age_s=float("inf"),
            extrapolation_age_s=0.0,
            command_mode=str(getattr(mode_obj, "value", mode_obj) or ""),
            rejected=True,
            reason="non_finite",
        )
    if not feedback_valid:
        if not require_fresh:
            return None
        return RailExecutionEstimate(
            position_m=position,
            velocity_m_s=0.0,
            measured_velocity_m_s=v_meas,
            commanded_velocity_m_s=0.0,
            commanded_acceleration_m_s2=0.0,
            sample_mono_s=sample_t,
            age_s=max(0.0, now - sample_t),
            extrapolation_age_s=0.0,
            command_mode=str(getattr(mode_obj, "value", mode_obj) or ""),
            rejected=True,
            reason="encoder_gate",
        )
    age = max(0.0, now - sample_t)
    # freshness_s is the call-site budget; stale age coasts instead of
    # raising.  One USB hiccup (age 83 ms vs 80 ms) must not stop QPIK.
    # Worker still hard-holds FA24 after 3 Modbus fails.
    _ = max(float(freshness_s), 0.0)
    cfg = getattr(rail_bridge, "config", None)
    poll_hz = max(float(getattr(cfg, "poll_hz", 50.0)), 1.0)
    extrap_age = min(age, 2.0 / poll_hz)
    if observer is not None:
        q_hat, v_est = observer.update(
            now_s=now,
            dt_s=float(dt_s) if dt_s is not None else max(age, 1.0e-3),
            v_r_ref=float(v_r_ref) if v_r_ref is not None else float(v_cmd),
            v_written=float(v_cmd) if np.isfinite(float(v_cmd)) else None,
            q_meas=position,
            sample_t=sample_t,
            v_meas=v_meas,
        )
        position = float(q_hat)
    else:
        v_est = v_meas + a_cmd * extrap_age
    v_cap = abs(float(getattr(cfg, "vel_max_m_s", float("inf"))))
    if np.isfinite(v_cap):
        v_est = float(np.clip(v_est, -v_cap, v_cap))
    mode = str(getattr(mode_obj, "value", mode_obj) or "")
    return RailExecutionEstimate(
        position_m=position,
        velocity_m_s=float(v_est),
        measured_velocity_m_s=v_meas,
        commanded_velocity_m_s=v_cmd,
        commanded_acceleration_m_s2=a_cmd,
        sample_mono_s=sample_t,
        age_s=age,
        extrapolation_age_s=extrap_age,
        command_mode=mode,
    )


class _FullMeasuredTwistTracker:
    """Raw measurement derivative/FK, separate from rail execution prediction.

    Rail speed is a difference of two accepted encoder samples. Arm speed is
    SDK feedback, or a difference of measured arm positions. Independent
    source times and derivative intervals remain visible; this asynchronous
    diagnostic is not a verified, wrench-aligned physical power port.
    """

    def __init__(self):
        self.arm_previous = None
        self.arm_velocity = None
        self.rail_previous = None
        self.rail_velocity = None
        self.last_pair = None

    def update(self, snap, rail_feedback, kin, *, now_s, freshness_s, max_skew_s):
        metadata = {"port_verified": False, "reason": "unavailable"}
        result = dict(measured_twist_base=None, measured_twist_valid=False,
                      measured_twist_fresh=False, measurement_time_s=None,
                      measurement_id=int(getattr(snap, "seq", 0)),
                      measured_twist_metadata=metadata)

        def unavailable(reason):
            metadata["reason"] = reason
            return result

        try:
            now, budget, skew_budget = float(now_s), float(freshness_s), float(max_skew_s)
            arm_t = float(snap.t_s)
            arm_seq = int(snap.seq)
            arm_q = np.deg2rad(np.asarray(snap.q_deg, dtype=float).reshape(7))
            if not bool(snap.ok) or not np.isfinite(arm_q).all():
                return unavailable("arm_invalid")
            if not all(math.isfinite(v) for v in (now, budget, skew_budget, arm_t)):
                return unavailable("time_invalid")
            if budget <= 0 or skew_budget < 0 or arm_t <= 0 or not 0 <= now - arm_t <= budget:
                return unavailable("arm_stale_or_future")
            metadata["arm_position_time_s"] = arm_t
            previous = self.arm_previous
            arm_new = previous is None or arm_t > previous[1]
            if not arm_new and arm_t != previous[1]:
                return unavailable("arm_out_of_order")
            if not arm_new and not np.array_equal(arm_q, previous[2]):
                return unavailable("arm_identity_changed")
            arm_speed = arm_qdot_rad_s_from_snap(snap)
            arm_start = arm_t
            arm_source = "sdk_joint_speed"
            if arm_speed is None:
                arm_source = "measured_joint_difference"
                if arm_new and previous is not None and 1e-6 < arm_t - previous[1] <= budget:
                    arm_start = previous[1]
                    delta = (arm_q - previous[2] + np.pi) % (2.0 * np.pi) - np.pi
                    arm_speed = delta / (arm_t - arm_start)
                elif not arm_new and self.arm_velocity is not None:
                    arm_speed, arm_start = self.arm_velocity
            if arm_new:
                self.arm_previous = (arm_seq, arm_t, arm_q.copy())
                self.arm_velocity = None if arm_speed is None else (arm_speed.copy(), arm_start)
                self._arm_velocity_source=arm_source
            elif self.arm_velocity is not None:
                arm_speed,arm_start=self.arm_velocity
                arm_source=self._arm_velocity_source
            # Even if arm derivative startup is incomplete, seed the raw rail
            # history below; neither source may be replaced by a command.
            if rail_feedback is None or not bool(rail_feedback.valid):
                return unavailable("rail_invalid_or_unavailable")
            rail_t = float(rail_feedback.sample_mono_s)
            rail_seq = int(rail_feedback.motion_seq)
            rail_q = float(rail_feedback.position_m)
            metadata["rail_position_time_s"] = rail_t
            if not all(math.isfinite(v) for v in (rail_t, rail_q)):
                return unavailable("rail_nonfinite")
            if rail_t <= 0 or not 0 <= now - rail_t <= budget:
                return unavailable("rail_stale_or_future")
            previous = self.rail_previous
            rail_new = previous is None or (rail_seq > previous[0] and rail_t > previous[1])
            if not rail_new and (rail_seq, rail_t) != previous[:2]:
                return unavailable("rail_out_of_order")
            if not rail_new and rail_q != previous[2]:
                return unavailable("rail_identity_changed")
            if rail_new:
                self.rail_velocity = None
                if previous is not None and 1e-6 < rail_t - previous[1] <= budget:
                    self.rail_velocity = ((rail_q - previous[2]) / (rail_t - previous[1]),
                                          previous[1], rail_t)
                self.rail_previous = (rail_seq, rail_t, rail_q)
            if arm_speed is None or self.rail_velocity is None:
                return unavailable("derivative_startup_or_gap")
            rail_speed, rail_start, rail_end = self.rail_velocity
            arm_time = 0.5 * (arm_start + arm_t)
            rail_time = 0.5 * (rail_start + rail_end)
            skew = abs(arm_time - rail_time)
            pose_skew = abs(arm_t - rail_t)
            metadata.update(arm_velocity_interval_s=(arm_start, arm_t),
                            rail_velocity_interval_s=(rail_start, rail_end),
                            arm_velocity_source=arm_source,
                            rail_velocity_source="raw_encoder_difference",
                            arm_sequence=arm_seq, rail_sequence=rail_seq,
                            time_skew_s=skew, pose_time_skew_s=pose_skew,
                            max_time_skew_s=skew_budget)
            if now - min(arm_start, rail_start) > budget:
                return unavailable("derivative_interval_stale")
            if max(skew, pose_skew) > skew_budget:
                return unavailable("measurement_time_skew")
            raw_q = np.concatenate(([rail_q], arm_q))
            raw_qdot = np.concatenate(([rail_speed], arm_speed))
            twist = np.asarray(kin.jacobian(raw_q), dtype=float) @ raw_qdot
            if twist.shape != (6,) or not np.isfinite(twist).all():
                return unavailable("measured_fk_invalid")
            pair = (arm_t, rail_seq, rail_t)
            result.update(measured_twist_base=twist.copy(), measured_twist_valid=True,
                          measured_twist_fresh=pair != self.last_pair,
                          measurement_time_s=min(arm_time, rail_time))
            self.last_pair = pair
            metadata["reason"] = ""
            return result
        except (AttributeError, TypeError, ValueError, OverflowError, RuntimeError):
            return unavailable("measurement_fields_unavailable")


def _qdot_meas_8dof(
    q_new: np.ndarray,
    last_q: np.ndarray | None,
    dt_feedback: float | None,
    snap,
    rail_bridge=None,
    rail_velocity_m_s: float | None = None,
) -> np.ndarray | None:
    """8-vector qdot: SDK arm speed + rail encoder/servo. Finite-diff only as fallback."""
    arm = arm_qdot_rad_s_from_snap(snap)
    if arm is not None:
        qdot = np.zeros(8, dtype=float)
        qdot[1:] = arm
        v_rail = (
            float(rail_velocity_m_s)
            if rail_velocity_m_s is not None
            and np.isfinite(float(rail_velocity_m_s))
            else _rail_qdot_m_s(rail_bridge, q_new, last_q, dt_feedback)
        )
        if v_rail is not None:
            qdot[0] = v_rail
        return qdot
    if last_q is None or dt_feedback is None:
        return None
    if not (0.001 <= float(dt_feedback) <= 0.050):
        return None
    qdot = wrap_joint_delta(last_q, q_new) / float(dt_feedback)
    if rail_velocity_m_s is not None and np.isfinite(float(rail_velocity_m_s)):
        qdot[0] = float(rail_velocity_m_s)
    return qdot


def _rail_m_for_init(rail_bridge, inner: JointIkController) -> float:
    """Seed WBC ``q_cmd[0]`` from encoder so the first set_target is near reality."""
    if rail_bridge is not None and rail_bridge.enabled:
        return float(rail_bridge.measured_m)
    return float(inner.q_cmd[0])


def _rail_m_for_feedback(rail_bridge, inner: JointIkController) -> float:
    """Return measured rail position; enabled-rail faults must stop 8D QPIK."""
    if rail_bridge is None or not getattr(rail_bridge, "enabled", False):
        return float(inner.q_cmd[0])
    try:
        meas = float(rail_bridge.measured_m)
    except Exception as exc:
        raise RuntimeError(f"rail feedback unavailable: {exc}") from exc
    sane = getattr(rail_bridge, "_encoder_sane", None)
    if callable(sane):
        if not sane(meas):
            raise RuntimeError(f"rail encoder value is invalid: {meas!r}")
    elif not (np.isfinite(meas)):
        raise RuntimeError(f"rail encoder value is non-finite: {meas!r}")
    return meas


def _rail_settled_for_arrival(
    rail_bridge,
    *,
    speed_limit_m_s: float,
    now_s: float,
    freshness_s: float,
    pos_err_m: float | None = None,
    pos_tol_m: float = 5.0e-4,
) -> bool | None:
    """Return worker-aligned rail standstill, or None when no rail is active."""

    if rail_bridge is None or not getattr(rail_bridge, "enabled", False):
        return None
    try:
        sample = rail_bridge.servo_sample
        sample_time = float(sample.sample_mono_s)
        v_cmd = float(sample.v_cmd_m_s)
        v_meas = float(sample.v_meas_m_s)
    except Exception:
        return False
    if not all(np.isfinite(value) for value in (sample_time, v_cmd, v_meas)):
        return False
    if max(0.0, float(now_s) - sample_time) > max(float(freshness_s), 0.0):
        return False
    err_m = pos_err_m
    if err_m is None:
        try:
            x_goal = float(sample.x_goal_m)
            x_meas = float(sample.x_meas_m)
        except Exception:
            x_goal = float("nan")
            x_meas = float("nan")
        if np.isfinite(x_goal) and np.isfinite(x_meas):
            err_m = x_goal - x_meas
    if err_m is not None and np.isfinite(float(err_m)):
        if abs(float(err_m)) > max(float(pos_tol_m), 0.0):
            return False
    limit = max(float(speed_limit_m_s), 0.0)
    return bool(abs(v_cmd) <= limit and abs(v_meas) <= limit)


def _qpik_rail_v_ff_m_s(qdot0: float) -> float:
    """Servo ``v_ff`` is the QPIK rail velocity, never a pad/path bypass."""
    v = float(qdot0)
    if not math.isfinite(v):
        return 0.0
    return v


def _guard_uncertified_brake_before_inner(
    outer,
    fault_stop,
) -> tuple[bool, str]:
    """Stop this tick before IK, rail target, or arm CANFD publication."""
    controller = getattr(outer, "controller", None)
    if controller is None or not bool(
        getattr(controller, "shield_uncertified_brake", False)
    ):
        return True, ""
    reason = "uncertified_brake"
    fault_stop(reason)
    return False, reason


def _wall_clock_rail_target(
    q_send0: float,
    qdot0: float,
    dt_wall: float,
    dt_nom: float,
    *,
    soft_lo: float,
    soft_hi: float,
    meas_m: float | None = None,
    lead_max_m: float = 0.0,
) -> float:
    """Publish QPIK ``q_send[0]``; the rail already integrated on wall time.

    Soft limits and the ±``lead_max_m`` command-lead clamp stay here.
    Do not add ``qdot * (dt_wall - dt_nom)`` — that would double-count.
    Clamp against measured position even when idle so a parked command
    cannot wander tens of centimetres off the encoder.
    """
    del dt_wall, dt_nom, qdot0
    x = float(q_send0)
    lo = float(soft_lo)
    hi = float(soft_hi)
    if hi < lo:
        lo, hi = hi, lo
    x = max(lo, min(hi, x))
    lead = max(float(lead_max_m), 0.0)
    if lead > 0.0 and meas_m is not None and math.isfinite(float(meas_m)):
        meas = float(meas_m)
        x = max(meas - lead, min(meas + lead, x))
    return x


def _reserve_rail_target(
    rail_bridge,
    target_m: float,
    fault_stop,
    v_ff_m_s: float | None = None,
    mode: RailCommandMode | str | None = None,
) -> tuple[bool, str]:
    """Hold a rail command the worker cannot see until arm send succeeds."""

    if rail_bridge is None or not getattr(rail_bridge, "enabled", False):
        return True, ""
    if not bool(getattr(rail_bridge, "calibrated", False)):
        reason = "rail_target_rejected:not_calibrated"
    elif bool(getattr(rail_bridge, "panicked", False)):
        detail = str(getattr(rail_bridge, "panic_reason", "") or "panic")
        reason = (
            f"rail_target_rejected:{detail}; "
            "restart Window A to re-arm (panic latches)"
        )
    elif not bool(getattr(rail_bridge, "armed", False)):
        reason = "rail_target_rejected:not_armed; restart Window A to re-arm"
    else:
        reserve = getattr(rail_bridge, "reserve_target_m", None)
        try:
            accepted = (
                reserve(float(target_m), v_ff_m_s=v_ff_m_s, mode=mode)
                if callable(reserve)
                else rail_bridge.set_target_m(
                    float(target_m), v_ff_m_s=v_ff_m_s, mode=mode
                )
            )
        except Exception as exc:
            reason = f"rail_target_exception:{type(exc).__name__}:{exc}"
        else:
            if accepted is True:
                return True, ""
            reason = "rail_target_rejected:bridge_declined"
    fault_stop(reason)
    return False, reason


def _joint_plan_err_deg(outer: OuterLoop, t_ref: float, q_meas: np.ndarray) -> float | None:
    """Max |q_ref(t_ref) - q_meas| in deg from the outer loop's joint reference."""
    ref = getattr(outer, "reference", None)
    if ref is None or not hasattr(ref, "sample_q"):
        return None
    q_ref, _ = ref.sample_q(t_ref)
    return max_joint_err_deg(q_meas, q_ref)


def _reference_governor_scale(
    phase: Phase,
    *,
    outer_err_mm: float | None,
    joint_err_deg: float | None,
    physical_saturated: bool = False,
) -> float:
    """Raw governor scale in [0, 1] (min of active bands); filter in GovernorFilter.

    Cartesian error only slows the clock when a joint/rail is physically
    saturated; otherwise tracking lag from a bad IK posture must not crawl
    the reference to ~4% speed.  A floor (``governor_scale_min``) still
    applies whenever a band is active.
    """
    scales: list[float] = []
    floor = float(getattr(phase, "governor_scale_min", 0.0) or 0.0)

    if phase.governor_joint_err_max_deg > 0.0 and joint_err_deg is not None:
        e0, e1 = phase.governor_joint_err_ok_deg, phase.governor_joint_err_max_deg
        if e1 > e0:
            scales.append(float(np.clip((e1 - joint_err_deg) / (e1 - e0), 0.0, 1.0)))
        else:
            scales.append(1.0)

    if phase.governor_err_max_mm > 0.0 and outer_err_mm is not None:
        if physical_saturated:
            e0, e1 = phase.governor_err_ok_mm, phase.governor_err_max_mm
            if e1 > e0:
                scales.append(float(np.clip((e1 - outer_err_mm) / (e1 - e0), 0.0, 1.0)))
        else:
            scales.append(1.0)

    if not scales:
        return 1.0
    return max(float(min(scales)), floor)


class GovernorFilter:
    """First-order LPF + freeze hysteresis on the governor scale."""

    def __init__(
        self,
        tau_s: float = 0.2,
        freeze_below: float = 0.02,
        release_above: float = 0.10,
        scale_min: float = 0.0,
    ) -> None:
        self.tau_s = float(tau_s)
        self.freeze_below = float(freeze_below)
        self.release_above = float(release_above)
        self.scale_min = float(scale_min)
        self.scale = 1.0
        self.frozen = False

    def update(self, raw: float, dt: float) -> float:
        floor = float(getattr(self, "scale_min", 0.0) or 0.0)
        raw = float(np.clip(raw, floor, 1.0))
        alpha = 1.0 if self.tau_s <= 0.0 else min(1.0, dt / self.tau_s)
        self.scale += alpha * (raw - self.scale)
        freeze_below = float(self.freeze_below)
        if floor >= freeze_below:
            self.frozen = False
            return float(np.clip(self.scale, floor, 1.0))
        if self.frozen:
            if raw >= self.release_above and self.scale >= self.release_above:
                self.frozen = False
        elif self.scale <= freeze_below:
            self.frozen = True
        if self.frozen:
            return 0.0
        return float(np.clip(self.scale, floor, 1.0))


def _stretch_joint_plan_to_live(phase, ref, inner, q_live: np.ndarray) -> None:
    """Keep MOVEJ peak speed legal after an encoder reseed.

    Compile may have used a stale ``q_cmd`` near the target, so ``T`` is
    ~1 s.  Reseeding start from encoders without stretching ``T`` slams.
    Never shrink a caller-planned duration.
    """
    q_tgt = getattr(ref, "q_target", None)
    if q_tgt is None or not hasattr(ref, "duration_s"):
        return
    q_tgt = np.asarray(q_tgt, dtype=float).reshape(-1)
    q0 = np.asarray(q_live, dtype=float).reshape(-1)
    if q_tgt.size != q0.size:
        return
    from rm75_control.control.joint_admittance_8dof.reference import (
        srs_move_duration_s,
    )

    limits = getattr(inner, "limits", None)
    v_max = np.asarray(
        getattr(limits, "v_max", inner.kin.v_max), dtype=float
    )
    t_need = srs_move_duration_s(
        q0,
        q_tgt,
        max_qdot_rad_s=v_max,
        peak_v_frac=0.80,
        duration_min_s=float(ref.duration_s),
        q_lower=getattr(inner.kin, "q_lower", None),
        q_upper=getattr(inner.kin, "q_upper", None),
    )
    if t_need <= float(ref.duration_s) + 1.0e-9:
        return
    ref.duration_s = float(t_need)
    if getattr(phase, "duration_s", None) is not None:
        phase.duration_s = float(t_need)
    if getattr(phase, "arrival_plan_duration_s", None) is not None:
        phase.arrival_plan_duration_s = float(t_need)
    if getattr(phase, "max_duration_s", None) is not None:
        phase.max_duration_s = 2.5 * float(t_need) + 15.0


def _send_joint_canfd_cmd(robot, q_deg, follow: bool, canfd_proxy=None) -> None:
    from rm75_control.motion.canfd import send_joint_canfd

    q = np.asarray(q_deg, dtype=float).reshape(-1)[:7]
    if canfd_proxy is not None:
        canfd_proxy.write(q, follow=follow)
        return
    if robot is None:
        raise RuntimeError("no robot handle and no CANFD proxy configured")
    send_joint_canfd(robot, list(q), follow=follow)


def path_reference_should_freeze(step: JointIkStep) -> bool:
    return str(getattr(step, "fallback_reason", "")) == "native_timeout_coast"


def _hard_qpik_rejection(step: JointIkStep) -> str:
    if qp_status_name(getattr(step, "qp1_status", "")) == "p0_conflict":
        return "qpik_fault:uncertified_qp1:p0_conflict"
    if getattr(step, "task_pause_reason", "") == "qsend_position":
        return "qpik_fault:stop:qsend_position"
    return ""


def pad_inner_should_hold_without_send(step: JointIkStep) -> bool:
    """Retry a transient publication miss only if the native hard guards allow it."""
    return (getattr(step, "fallback_reason", "") == "publication_infeasible"
            and not _hard_qpik_rejection(step))


def _save_stopped_qpik_fault(inner, step, q_meas, phase, reason) -> None:
    """Persist the rejected tick after the arm/rail stop requests were issued."""
    from rm75_control.control.joint_admittance_8dof.fault_diagnostics import (
        save_qpik_fault_snapshot,
    )

    path = save_qpik_fault_snapshot(
        step, reason=reason, phase=phase.label,
        q_meas=q_meas, q_command=inner.q_cmd,
        q_lower=inner.limits.q_lower, q_upper=inner.limits.q_upper,
        position_margin=inner.limits.position_margin,
        metadata={
            "urdf": str(inner.kin.urdf_path),
            "tcp_offset_pose": inner.kin.tcp_offset_pose,
            "session_dof": getattr(inner, "_peirastic_dof", None),
            "rail_mode": str(inner._rail_mode),
            "rail_locked_style": str(inner._locked_style),
            "control_frame": inner.cfg.control_frame,
            "joint_ik_config": inner.cfg,
        },
    )
    print(f"[WARN] QPIK snapshot: {path}", flush=True)


def _guard_qpik_step_before_send(step: JointIkStep, fault_stop, *, fault_record=None) -> tuple[bool, str]:
    """Allow bounded timeout holds; reject uncertified solver commands."""
    def reject(reason: str) -> tuple[bool, str]:
        fault_stop(reason)
        # Only format/print diagnostics after both stop requests have been
        # issued; terminal or filesystem latency must not delay braking.
        try:
            from rm75_control.control.joint_admittance_8dof.fault_diagnostics import (
                format_qpik_fault_details,
            )
            print(f"[WARN] QPIK {format_qpik_fault_details(step)}", flush=True)
        except Exception:
            pass  # Diagnostics cannot replace or interrupt a latched stop.
        if fault_record is not None:
            try:
                fault_record(reason)
            except Exception as exc:
                try:
                    print(f"[WARN] QPIK snapshot unavailable: {exc}", flush=True)
                except Exception:
                    pass
        return False, reason

    hard_rejection = _hard_qpik_rejection(step)
    if hard_rejection:
        return reject(hard_rejection)
    if str(getattr(step, "controller_mode", "")) == "direct_joint_ptp":
        if bool(step.solver_fault_latched) and str(step.fallback_reason) == "native_timeout":
            reason = f"qpik_fault:{step.fallback_level}:{step.fallback_reason}"
            return reject(reason)
        return True, ""
    if bool(step.solver_fault_latched) or str(step.fallback_level) == "stop":
        reason = f"qpik_fault:{step.fallback_level}:{step.fallback_reason}"
        return reject(reason)
    qp1 = qp_status_name(getattr(step, "qp1_status", ""))
    if qp1 in ("failed", "primal_infeasible", "dual_infeasible",
               "closest_primal", "timeout"):
        reason = f"qpik_fault:uncertified_qp1:{qp1}"
        return reject(reason)
    if bool(getattr(step, "task_paused", False)) and str(
        getattr(step, "task_pause_reason", "")
    ) not in ("", "qp2_fallback"):
        reason = f"qpik_fault:task_pause:{step.task_pause_reason}"
        return reject(reason)
    return True, ""


def run_joint_admittance_phases(
    session,
    phases: list[Phase],
    inner: JointIkController,
    *,
    q_start_deg: np.ndarray | None = None,
    dt: float | None = None,
    force_observer=None,
    follow: bool = True,
    move_speed: int = 20,
    realtime: bool = False,
    watchdog_timeout_s: float = 0.1,
    on_step=None,
    on_force_sample=None,
    on_control_state=None,
    log_csv: str | None = None,
    verbose: bool = True,
    state_bus=None,
    canfd_proxy=None,
    stop_check=None,
    preserve_controller_state: bool = False,
    rail_bridge=None,
) -> LoopResult:
    """Run ``Phase`` objects on the robot as one continuous CANFD stream."""
    from rm75_control.control.admittance_common.state_bus import RobotStateBus

    dt = inner.cfg.dt if dt is None else dt
    robot = session.robot

    if q_start_deg is not None:
        if robot is None:
            raise RuntimeError("q_start_deg move_j requires a local robot session")
        session.move_joints(list(np.asarray(q_start_deg, dtype=float)), velocity_percent=move_speed, block=1)
        time.sleep(0.5)

    own_bus = state_bus is None
    if own_bus:
        state_bus = RobotStateBus(robot, session.config, robot_ip=session.ip)
        state_bus.start()
    async_obs = state_bus.observer
    if verbose and own_bus:
        print(
            f"  feedback: UDP push {async_obs.push_period_ms:.0f}ms "
            f"port={async_obs.config.port} ip={async_obs._target_ip}",
            flush=True,
        )
    ticks = 0
    max_jitter_ms = 0.0
    stutter_count = 0
    stalled = False
    total_t0 = time.perf_counter()
    _phi_source = ""
    _phi_sha8 = ""
    if force_observer is not None:
        _phi_source = str(getattr(getattr(force_observer, "cfg", None), "phi_source", "") or "")
        sha_fn = getattr(force_observer, "phi_sha8", None)
        if callable(sha_fn):
            try:
                _phi_sha8 = str(sha_fn() or "")
            except (OSError, TypeError, ValueError):
                _phi_sha8 = str(getattr(force_observer, "model_revision", "") or "")[:8]
        else:
            _phi_sha8 = str(getattr(force_observer, "model_revision", "") or "")[:8]
    logger = (
        _TickLogger(
            log_csv,
            verbose_json=bool(getattr(inner.cfg, "verbose_json", False)),
            phi_source=_phi_source,
            phi_sha8=_phi_sha8,
        )
        if log_csv
        else None
    )
    cstate = (
        _CStateGuard()
        if realtime and bool(getattr(inner.cfg, "disable_cstates", False))
        else None
    )
    if cstate is not None:
        cstate.__enter__()
        if verbose and not cstate.active:
            print("  (/dev/cpu_dma_latency unavailable — C-states not held)", flush=True)
    runtime_resources = ExitStack()
    try:
        _pose0_rm = async_obs.wait_first_pose(timeout_s=5.0)
        snap0 = async_obs.read()
        if snap0.q_deg is None:
            raise RuntimeError("no joint feedback from robot")
        q0_rad = _expand_q_meas(
            deg2rad(snap0.q_deg),
            _rail_m_for_init(rail_bridge, inner),
        )
        # Cartesian loop uses Pinocchio TCP (may differ from RealMan FK).
        pose0 = inner.kin.fk_pose(q0_rad)
        if not preserve_controller_state:
            inner.reset(q0_rad)
            if inner.execution_observer is not None:
                inner.execution_observer.reset(time.monotonic(), q0_rad)

        if realtime:
            if not _set_realtime_priority():
                if verbose:
                    print("  (SCHED_FIFO unavailable - running at normal priority)", flush=True)
        if runtime_resources.enter_context(
            _control_cpu_scope(getattr(inner.cfg, "control_cpu", None))
        ):
            if verbose:
                print(
                    f"  control thread pinned to CPU {inner.cfg.control_cpu}",
                    flush=True,
                )
        elif verbose and getattr(inner.cfg, "control_cpu", None) is not None:
            print("  (CPU affinity unavailable)", flush=True)

        gc_frozen = False
        if bool(getattr(inner.cfg, "rt_disable_gc", True)):
            gc.collect()
            gc.freeze()
            gc.disable()
            gc_frozen = True

        fault_epoch = [0]

        def _watchdog_trip() -> None:
            fault_epoch[0] += 1

        wd = Watchdog(watchdog_timeout_s, _watchdog_trip)
        wd.start()

        fault_notifications = queue.SimpleQueue()
        def _notify_faults():
            while True:
                reason = fault_notifications.get()
                if reason is None: return
                try: on_control_state("fault", reason)
                except Exception: pass
        if on_control_state is not None:
            notification_thread = threading.Thread(target=_notify_faults, daemon=True,
                                                   name="control-fault-status")
            notification_thread.start()
            def _close_fault_notifications():
                fault_notifications.put_nowait(None)
                notification_thread.join(timeout=.1)
            runtime_resources.callback(_close_fault_notifications)

        def _fault_stop(reason: str) -> None:
            """Stop both axes without publishing another trajectory target."""

            if on_control_state is not None:
                fault_notifications.put_nowait(reason)
            if verbose:
                print(f"  QPIK SAFETY STOP: {reason}", flush=True)
            if rail_bridge is not None and getattr(rail_bridge, "enabled", False):
                try:
                    rail_bridge.hold_current()
                except Exception:
                    try:
                        rail_bridge.kill_motion()
                    except Exception:
                        pass
            if robot is not None:
                try:
                    robot.rm_set_arm_slow_stop()
                except Exception:
                    pass

        def _recover_unsent(owner, reason):
            if wd.fired or fault_epoch[0] or (stop_check is not None and stop_check()):
                return False
            abort_rail = getattr(rail_bridge, "abort_reservation", None)
            if callable(abort_rail): abort_rail()
            abort_inner = getattr(inner, "abort_publication", None)
            if callable(abort_inner): abort_inner()
            owner._publication_rejection_reason = reason
            owner.publication_abort(reason, definitely_not_sent=True)
            if wd.fired or fault_epoch[0] or (stop_check is not None and stop_check()):
                return False
            if not owner.retry_unsent_publication(): return False
            if on_control_state is not None: on_control_state("recovering", reason)
            return True

        try:
            pose_rm = _pose0_rm
            q_meas = q0_rad
            pose_pin = pose0
            jump_warn_t = 0.0
            phase_stopped = False
            stop_reason = ""
            rail_feedback_ready = False
            command_transaction = None
            try:
                for phase_idx, phase in enumerate(phases):
                    if command_transaction is not None:
                        command_transaction.abort("phase_transition")
                    command_owner = getattr(phase.outer, "command_lifecycle", None)
                    command_transaction = (
                        CommandLifecycleTransaction(command_owner)
                        if command_owner is not None else None
                    )
                    if command_owner is not None and getattr(phase.outer, "publication_owner", None) is not None:
                        raise RuntimeError("only one command publication owner may be active")
                    if stop_check is not None and stop_check():
                        phase_stopped = True
                        if verbose:
                            extra = (
                                " before first tick (stop during pad/program init)"
                                if ticks == 0
                                else ""
                            )
                            print(f"  stopped by external request{extra}", flush=True)
                        break
                    if verbose:
                        print(f"-- phase: {phase.label or phase.outer.__class__.__name__} --", flush=True)
                    # Phase origin from encoders (never from the command integrator).
                    snap = async_obs.read()
                    if snap.q_deg is not None:
                        rail_seed = _rail_m_for_init(rail_bridge, inner)
                        q_meas = _expand_q_meas(deg2rad(snap.q_deg), rail_seed)
                    pose_pin = inner.kin.fk_pose(q_meas)
                    # Soft-start: reseed plan from live encoders (no tick-0 lurch).
                    ref = getattr(phase.outer, "reference", None)
                    if ref is not None:
                        try:
                            q_live = np.asarray(q_meas, dtype=float).reshape(-1)
                            qdot_live = inner.live_qdot()
                            if hasattr(ref, "reseed_start"):
                                ref.reseed_start(q_live, qdot0_rad_s=qdot_live)
                            elif hasattr(ref, "q_start") and hasattr(ref, "q_target"):
                                if q_live.size == int(np.asarray(ref.q_start).size):
                                    ref.q_start = q_live.copy()
                                    if qdot_live is not None and hasattr(ref, "qdot0"):
                                        if int(qdot_live.size) == int(q_live.size):
                                            ref.qdot0 = qdot_live.copy()
                            _stretch_joint_plan_to_live(phase, ref, inner, q_live)
                        except Exception:
                            pass
                    if hasattr(phase.outer, "set_origin"):
                        phase.outer.set_origin(pose_pin)
                    if phase.on_enter is not None:
                        phase.on_enter()
                    if hasattr(phase.outer, "begin_hybrid_episode"):
                        applied_qdot = inner.core.qdot_prev
                        applied_twist = inner.kin.jacobian(q_meas) @ applied_qdot
                        inner.begin_hybrid_episode(q_meas, applied_qdot)
                        phase.outer.begin_hybrid_episode(applied_twist, pose_pin)

                    obs = phase.force_observer if phase.force_observer is not None else force_observer
                    # Rebind only at the stopped phase boundary. Held source samples
                    # retain observer state while command integration runs every tick.
                    source_owner = getattr(phase.outer, "publication_owner", None)
                    if obs is not None and hasattr(obs, "configure_source_period"):
                        obs.configure_source_period(
                            source_owner.source_clock.period_s if source_owner is not None else None,
                            variable_dt=bool(source_owner is not None and source_owner.source_clock.timebase=="variable_step_bilinear_v1"),
                            max_interval_s=source_owner.source_clock.max_interval_s if source_owner is not None else None,
                            new_epoch=source_owner is not None,
                            gap_policy=source_owner.source_clock.gap_policy if source_owner is not None else "strict_v1",
                            max_recovery_interval_s=source_owner.source_clock.max_recovery_interval_s if source_owner is not None else None,
                        )
                    phase_t0 = time.perf_counter()
                    next_tick = phase_t0
                    last_tick_time = phase_t0
                    t_ref = 0.0
                    gov_filter = GovernorFilter(
                        tau_s=phase.governor_tau_s,
                        freeze_below=phase.governor_freeze_below,
                        release_above=phase.governor_release_above,
                        scale_min=float(getattr(phase, "governor_scale_min", 0.25)),
                    )
                    scale = 1.0
                    phase_arrived = False
                    arrival_gate = _ArrivalDwellGate(
                        plan_duration_s=phase.arrival_plan_duration_s,
                        dwell_required_s=phase.arrival_dwell_s,
                        arm_speed_rad_s=phase.arrival_arm_speed_rad_s,
                        rail_speed_m_s=phase.arrival_rail_speed_m_s,
                    )
                    prev_pose_cmd = inner.kin.fk_pose(inner.q_cmd)
                    # TCP velocity from SDK joint_speed (rail from servo / Δq0).
                    last_feedback_seq = int(getattr(snap, "seq", 0))
                    last_feedback_t = float(getattr(snap, "t_s", 0.0))
                    last_feedback_q = np.asarray(q_meas, dtype=float).copy()
                    last_obs_seq: int | None = None
                    # ``feedback_age_s`` tracks the last sample from which a
                    # finite-difference TCP velocity was actually computed;
                    # sensor transport age is a separate diagnostic.
                    last_feedback_velocity_t = last_feedback_t
                    twist_achieved_base = np.full(6, np.nan)
                    full_measured_tracker = _FullMeasuredTwistTracker()
                    qdot_meas = None
                    v_tcp_z_actual = 0.0
                    last_v_tcp_z = None
                    feedback_velocity_valid = False
                    feedback_fresh_tick = False
                    first_tick = True
                    last_log_ms = float("nan")
                    rail_reject_streak_s = 0.0
                    sensor_stale_streak_s = 0.0
                    rail_coast_active = False
                    study_termination_reason = ''
                    wd.arm()
                    while True:
                        if stop_check is not None and stop_check():
                            study_termination_reason = 'stop_requested'
                            phase_stopped = True
                            break
                        if wd.fired or fault_epoch[0] > 0:
                            phase_stopped = True
                            stop_reason = "watchdog_latched"
                            _fault_stop(stop_reason)
                            break
                        now = time.perf_counter()
                        dt_raw = now - last_tick_time
                        last_tick_time = now
                        # The first phase tick occurs immediately after setup;
                        # subsequent wall periods are only sanity-clamped so
                        # >15 ms stalls remain visible to the force/proxy
                        # dynamics.  ``update()`` integrates arm and rail on
                        # this wall period when ``dt_wall_s`` is passed.
                        if first_tick:
                            dt_wall_actual = float(dt)
                            first_tick = False
                        else:
                            dt_wall_actual = float(
                                np.clip(
                                    dt_raw if np.isfinite(dt_raw) else dt,
                                    1.0e-4,
                                    0.10,
                                )
                            )
                        next_tick, late_ms = _resync_late_tick(next_tick, now, dt)
                        if late_ms > dt * 1000.0:
                            stutter_count += 1
                        max_jitter_ms = max(max_jitter_ms, late_ms)
                        t_wall = now - phase_t0
                        if (
                            phase.duration_s is not None
                            and phase.wait_until is None
                            and t_ref >= phase.duration_s
                        ):
                            break
                        if phase.max_duration_s is not None and t_wall >= phase.max_duration_s:
                            study_termination_reason = 'max_duration_reached'
                            break
    
                        feedback_fresh_tick = False
                        snap = async_obs.read()
                        coast_limit_s = float(
                            getattr(inner.cfg, "feedback_coast_s", 0.30)
                        )
                        try:
                            rail_exec_estimate = _rail_execution_velocity_estimate(
                                rail_bridge,
                                now_s=time.monotonic(),
                                freshness_s=float(inner.cfg.feedback_timeout_s),
                                require_fresh=rail_feedback_ready,
                                observer=inner.rail_observer,
                                v_r_ref=float(inner.last_v_r_ref),
                                dt_s=float(dt_wall_actual),
                            )
                        except RuntimeError as exc:
                            rail_exec_estimate = RailExecutionEstimate(
                                position_m=float("nan"),
                                velocity_m_s=0.0,
                                measured_velocity_m_s=0.0,
                                commanded_velocity_m_s=0.0,
                                commanded_acceleration_m_s2=0.0,
                                sample_mono_s=float("nan"),
                                age_s=float("inf"),
                                extrapolation_age_s=0.0,
                                command_mode="",
                                rejected=True,
                                reason=str(exc),
                            )
                        rail_rejected = bool(
                            rail_exec_estimate is not None
                            and getattr(rail_exec_estimate, "rejected", False)
                        )
                        rail_reject_reason = (
                            str(getattr(rail_exec_estimate, "reason", "") or "")
                            if rail_rejected
                            else ""
                        )
                        (
                            rail_reject_streak_s,
                            rail_coast_active,
                            rail_coast_fault,
                        ) = accumulate_feedback_coast(
                            rail_reject_streak_s,
                            dt_wall_actual,
                            bad=rail_rejected,
                            limit_s=coast_limit_s,
                        )
                        if rail_coast_fault:
                            phase_stopped = True
                            stop_reason = (
                                "rail_feedback_fault:"
                                f"{rail_reject_reason or 'rejected'}"
                                f":streak={rail_reject_streak_s:.3f}s"
                            )
                            _fault_stop(stop_reason)
                            break
                        if rail_exec_estimate is not None and not rail_rejected:
                            rail_feedback_ready = True
                        inner._midrange_freeze = bool(rail_coast_active)
                        if rail_coast_active:
                            inner.last_v_r_ref = 0.0
                            try:
                                inner.rail_ref_model.reset(0.0)
                                inner.rail_base_ref_model.reset(0.0)
                            except Exception:
                                pass
                            if rail_bridge is not None and getattr(
                                rail_bridge, "enabled", False
                            ):
                                try:
                                    rail_bridge.hold_current()
                                except Exception:
                                    pass
                        if snap.pose is not None:
                            pose_rm = snap.pose
                        if snap.q_deg is not None:
                            try:
                                if (
                                    rail_exec_estimate is not None
                                    and np.isfinite(float(rail_exec_estimate.position_m))
                                ):
                                    rail_measured_m = float(
                                        rail_exec_estimate.position_m
                                    )
                                else:
                                    rail_measured_m = float(q_meas[0])
                            except Exception:
                                rail_measured_m = float(q_meas[0])
                            q_new = _expand_q_meas(
                                deg2rad(snap.q_deg), rail_measured_m
                            )
                            snap_seq = int(getattr(snap, "seq", 0))
                            snap_t = float(getattr(snap, "t_s", 0.0))
                            if (
                                snap_seq != last_feedback_seq
                                and snap_t > last_feedback_t
                            ):
                                dt_feedback = snap_t - last_feedback_t
                                qdot_meas = _qdot_meas_8dof(
                                    q_new,
                                    last_feedback_q,
                                    dt_feedback,
                                    snap,
                                    rail_bridge,
                                    rail_velocity_m_s=(
                                        rail_exec_estimate.velocity_m_s
                                        if rail_exec_estimate is not None
                                        else None
                                    ),
                                )
                                if qdot_meas is not None:
                                    twist_achieved_base = (
                                        inner.kin.jacobian(q_new) @ qdot_meas
                                    )
                                    pose_for_velocity = inner.kin.fk_pose(q_new)
                                    r_velocity = Rsc.from_euler(
                                        inner.cfg.euler_order,
                                        pose_for_velocity[3:6],
                                        degrees=False,
                                    ).as_matrix()
                                    v_tcp_z_actual = float(
                                        (r_velocity.T @ twist_achieved_base[:3])[2]
                                    )
                                    feedback_fresh_tick = True
                                    feedback_velocity_valid = True
                                    last_feedback_velocity_t = snap_t
                                last_feedback_seq = snap_seq
                                last_feedback_t = snap_t
                                last_feedback_q = q_new.copy()
                            q_meas = q_new
                            pose_pin = inner.kin.fk_pose(q_meas)

                        sensor_age_s = (
                            max(0.0, time.monotonic() - float(snap.t_s))
                            if float(getattr(snap, "t_s", 0.0)) > 0.0
                            else float("inf")
                        )
                        feedback_age_s = (
                            max(0.0, time.monotonic() - last_feedback_velocity_t)
                            if last_feedback_velocity_t > 0.0
                            else float("inf")
                        )

                        sensor_stale_now = (
                            not np.isfinite(sensor_age_s)
                            or sensor_age_s > float(inner.cfg.feedback_timeout_s)
                        )
                        (
                            sensor_stale_streak_s,
                            sensor_coast_active,
                            sensor_coast_fault,
                        ) = accumulate_feedback_coast(
                            sensor_stale_streak_s,
                            dt_wall_actual,
                            bad=sensor_stale_now,
                            limit_s=coast_limit_s,
                        )
                        if sensor_coast_fault:
                            phase_stopped = True
                            stop_reason = (
                                "feedback_stale: "
                                f"age={sensor_age_s:.6f}s > "
                                f"{inner.cfg.feedback_timeout_s:.6f}s"
                                f":streak={sensor_stale_streak_s:.3f}s"
                            )
                            _fault_stop(stop_reason)
                            break
                        if sensor_coast_active:
                            if rail_bridge is not None and getattr(
                                rail_bridge, "enabled", False
                            ):
                                try:
                                    rail_bridge.hold_current()
                                except Exception:
                                    pass
                            ticks += 1
                            next_tick += dt
                            _wait_until(next_tick)
                            continue

                        # Capture the actual child before callbacks can swap the proxy.
                        publication_owner = getattr(phase.outer, "publication_owner", None)
                        next_command_owner = getattr(phase.outer, "command_lifecycle", None)
                        if next_command_owner is not command_owner:
                            if command_transaction is not None:
                                command_transaction.abort("outer_changed")
                            command_owner = next_command_owner
                            command_transaction = (CommandLifecycleTransaction(command_owner)
                                if command_owner is not None else None)
                        if command_owner is not None and publication_owner is not None:
                            raise RuntimeError("only one command publication owner may be active")
                        active_source = None
                        if publication_owner is not None:
                            wait_for_source = getattr(publication_owner, "waiting_for_retry_source", None)
                            if callable(wait_for_source):
                                try:
                                    waiting = wait_for_source(
                                        float(getattr(snap, "t_s", float("nan"))), now_s=time.monotonic(),
                                    )
                                except Exception as exc:
                                    from peirastic.contact_qp.execution import ProposalDeferred
                                    if not isinstance(exc, ProposalDeferred) or not _recover_unsent(publication_owner, str(exc)):
                                        raise
                                    ticks += 1
                                    next_tick += dt
                                    _wait_until(next_tick)
                                    continue
                                if waiting:
                                    ticks += 1
                                    next_tick += dt
                                    _wait_until(next_tick)
                                    continue
                            try:
                                active_source = publication_owner.prepare_source(
                                    f"{id(obs)}:{getattr(state_bus, 'session_id', 'direct')}",
                                    float(getattr(snap, "t_s", float("nan"))),
                                    int(getattr(snap, "wall_time_ns", 0)), now_s=time.monotonic(),
                                )
                            except Exception as exc:
                                from peirastic.contact_qp.execution import ProposalDeferred
                                if not isinstance(exc, ProposalDeferred) or not _recover_unsent(publication_owner, str(exc)):
                                    raise
                                ticks += 1
                                next_tick += dt
                                _wait_until(next_tick)
                                continue
                            if (obs is not None and hasattr(publication_owner, "take_source_epoch_reset")
                                    and publication_owner.take_source_epoch_reset()
                                    and hasattr(obs, "configure_source_period")):
                                clock = publication_owner.source_clock
                                obs.configure_source_period(
                                    clock.period_s,
                                    variable_dt=clock.timebase=="variable_step_bilinear_v1",
                                    max_interval_s=clock.max_interval_s,
                                    new_epoch=True,
                                    gap_policy=clock.gap_policy,
                                    max_recovery_interval_s=clock.max_recovery_interval_s,
                                )
                        f_ext = np.zeros(6)
                        f_ext_raw = None
                        obs_measurement_fresh = True
                        if obs is not None:
                            pose_l7 = inner.kin.frame_pose(q_meas, "link_7")
                            snap_t_raw = getattr(snap, "t_s", None)
                            snap_t_obs = (
                                float(snap_t_raw)
                                if snap_t_raw is not None
                                else float(now - total_t0)
                            )
                            snap_obs_seq = int(getattr(snap, "seq", 0) or 0)
                            rail_locked_now = bool(
                                getattr(inner, "rail_locked", False)
                            ) or (
                                str(getattr(getattr(inner, "rail_mode", None), "value", ""))
                                == "locked"
                            )
                            observer_kwargs = {}
                            if active_source is not None:
                                # Preserve the shared observer watermark on hot entry.
                                obs_measurement_fresh = bool(
                                    active_source.fresh and snap_t_obs != getattr(obs, "last_t_s", None)
                                )
                                observer_kwargs["measurement_fresh"] = obs_measurement_fresh
                                observer_kwargs["source_id"] = active_source.source_id
                                observer_kwargs["gap_context"] = active_source.gap_context
                                if publication_owner.source_clock.timebase=="variable_step_bilinear_v1":
                                    observer_kwargs["source_dt_s"]=active_source.source_dt_s
                            else:
                                prev_obs_t = getattr(obs, "last_t_s", float("nan"))
                                obs_n_samples = int(getattr(obs, "n_samples", 0) or 0)
                                if (
                                    obs_n_samples > 0
                                    and snap_t_raw is not None
                                    and np.isfinite(snap_t_obs)
                                    and snap_t_obs > 0.0
                                    and np.isfinite(prev_obs_t)
                                    and snap_t_obs == float(prev_obs_t)
                                    and (
                                        snap_obs_seq == 0
                                        or last_obs_seq is None
                                        or snap_obs_seq == last_obs_seq
                                    )
                                ):
                                    obs_measurement_fresh = False
                                    observer_kwargs["measurement_fresh"] = False
                            _signed, f_ext = obs.update(
                                snap_t_obs,
                                pose_l7,
                                snap.force_raw,
                                q_meas=q_meas,
                                qdot_sdk=qdot_meas,
                                rail_locked=rail_locked_now,
                                sensor_age_s=sensor_age_s,
                                wall_time_ns=getattr(snap, "wall_time_ns", 0),
                                **observer_kwargs,
                            )
                            if obs_measurement_fresh and snap_obs_seq > 0:
                                last_obs_seq = snap_obs_seq
                            epoch_reset=getattr(obs,"source_filter_epoch_reset",None)
                            if publication_owner is not None and epoch_reset is not None:
                                publication_owner.sink.emit("source_filter_epoch_reset",**epoch_reset)
                                obs.source_filter_epoch_reset=None
                            f_ext_raw = getattr(obs, "f_ext_raw_last", None)
                            f_ext = inner.kin.wrench_link7_to_tcp(f_ext)
                            if f_ext_raw is not None:
                                f_ext_raw = inner.kin.wrench_link7_to_tcp(f_ext_raw)
    
                        if on_force_sample is not None:
                            on_force_sample(f_ext)
                        q_prev = inner.q_cmd.copy()
                        sample_params = getattr(phase.outer, "_sample_params", None)
                        if sample_params is None:
                            sample_params = inspect.signature(phase.outer.sample).parameters
                            try:
                                phase.outer._sample_params = sample_params
                            except Exception:
                                pass
                        sample_kwargs: dict = {}
                        # Source timestamps identify wrench samples; relay seq
                        # can advance while repeating the same physical sample.
                        study_source = dict(wrench_source_time_s=float(getattr(snap,"t_s",float("nan"))),
                            wrench_source_wall_time_ns=int(getattr(snap,"wall_time_ns",0)),
                            wrench_source_id=f"{id(obs)}:{getattr(state_bus,'session_id','direct')}")
                        for key,value in study_source.items():
                            if key in sample_params:sample_kwargs[key]=value
                        if "q_meas" in sample_params:
                            sample_kwargs["q_meas"] = q_meas
                        if "f_ext_raw" in sample_params and f_ext_raw is not None:
                            # Unfiltered wrench for Dimeas (LPF hides the band).
                            sample_kwargs["f_ext_raw"] = f_ext_raw
                        if "dt_actual" in sample_params:
                            sample_kwargs["dt_actual"] = dt_wall_actual
                        if "v_tcp_z_actual" in sample_params:
                            sample_kwargs["v_tcp_z_actual"] = v_tcp_z_actual
                        if "sensor_age_s" in sample_params:
                            sample_kwargs["sensor_age_s"] = sensor_age_s
                        if "feedback_age_s" in sample_params:
                            sample_kwargs["feedback_age_s"] = feedback_age_s
                        if "feedback_fresh_tick" in sample_params:
                            sample_kwargs["feedback_fresh_tick"] = feedback_fresh_tick
                        if "measurement_fresh" in sample_params:
                            sample_kwargs["measurement_fresh"] = bool(
                                obs_measurement_fresh
                            )
                        if "feedback_velocity_valid" in sample_params:
                            sample_kwargs["feedback_velocity_valid"] = (
                                feedback_velocity_valid
                            )
                        # Existing scalar feedback uses the rail execution
                        # predictor. The full measured channel must instead
                        # use raw encoder samples, with joint source metadata.
                        try:
                            raw_rail_feedback = (
                                rail_bridge.execution_feedback
                                if rail_bridge is not None and getattr(rail_bridge, "enabled", False)
                                else None
                            )
                        except Exception:
                            raw_rail_feedback = None
                        if publication_owner is not None:
                            publication_owner.observe_measured_port(
                                snap, raw_rail_feedback, f_ext_raw, inner.kin,
                                now_s=time.monotonic(), source_id=study_source['wrench_source_id'],
                            )
                        full_measurement = full_measured_tracker.update(
                            snap, raw_rail_feedback, inner.kin,
                            now_s=time.monotonic(),
                            freshness_s=float(inner.cfg.feedback_timeout_s),
                            max_skew_s=min(float(inner.cfg.feedback_timeout_s), 0.020),
                        )
                        for key, value in full_measurement.items():
                            if key in sample_params:
                                sample_kwargs[key] = value
                        if "slack_norm" in sample_params:
                            sample_kwargs["slack_norm"] = float(
                                getattr(inner, "last_slack_norm", 0.0) or 0.0
                            )
                        if command_transaction is not None:
                            command_transaction.begin_candidate()
                        try:
                            twist = np.asarray(
                                phase.outer.sample(t_ref, pose_pin, f_ext, **sample_kwargs),
                                dtype=float,
                            )
                        except Exception as exc:
                            if publication_owner is None: raise
                            from peirastic.contact_qp.execution import ProposalDeferred
                            if not isinstance(exc, ProposalDeferred) or not _recover_unsent(publication_owner, str(exc)):
                                raise
                            ticks += 1
                            next_tick += dt
                            _wait_until(next_tick)
                            continue
                        leftover_fn = (
                            getattr(obs, "update_leftover", None)
                            if obs is not None
                            else None
                        )
                        if (
                            callable(leftover_fn)
                            and obs_measurement_fresh
                            and (active_source is None or active_source.fresh)
                        ):
                            ctrl = getattr(phase.outer, "controller", None)
                            if ctrl is None:
                                ctrl = getattr(
                                    getattr(phase.outer, "force_law", None),
                                    "controller",
                                    None,
                                )
                            contact_now = bool(
                                getattr(ctrl, "contact_present", False)
                            )
                            qdot_now = (
                                qdot_meas
                                if qdot_meas is not None
                                else getattr(
                                    getattr(inner, "core", None), "qdot_prev", None
                                )
                            )
                            still_now = True
                            if qdot_now is not None:
                                qv = np.asarray(qdot_now, dtype=float).reshape(-1)
                                still_now = bool(
                                    np.isfinite(qv).all()
                                    and float(np.linalg.norm(qv)) < 0.03
                                )
                            leftover_fn(
                                f_ext,
                                contact=contact_now,
                                still=still_now,
                                dt_s=float(dt_wall_actual),
                            )
                        tick_sendable, brake_reason = (
                            _guard_uncertified_brake_before_inner(
                                phase.outer,
                                _fault_stop,
                            )
                        )
                        if not tick_sendable:
                            phase_stopped = True
                            stop_reason = brake_reason
                            break
                        qdot_ff = (
                            phase.qdot_ff_provider(t_ref)
                            if phase.qdot_ff_provider is not None
                            else None
                        )
                        qdot_command = getattr(
                            phase.outer, "last_qdot_command", None
                        )
                        if qdot_command is not None:
                            qdot_ff = np.asarray(qdot_command, dtype=float).copy()
                        if qdot_ff is not None:
                            qdot_ff = np.asarray(qdot_ff, dtype=float)
                            if phase.scale_qdot_ff_with_governor:
                                qdot_ff = qdot_ff * scale
                        # Additive joint fb (not governor-scaled) closes nullspace q_err.
                        qdot_fb = getattr(phase.outer, "last_qdot_fb", None)
                        if qdot_fb is not None and qdot_command is None:
                            qdot_fb = np.asarray(qdot_fb, dtype=float)
                            qdot_ff = qdot_fb if qdot_ff is None else (qdot_ff + qdot_fb)
                        vel_ff_ref = getattr(phase.outer, "last_vel_ff", None)
                        pose_d_ref = getattr(phase.outer, "last_pose_d", None)
                        path_twist = getattr(phase.outer, "last_path_twist", None)
                        feedback_twist = getattr(
                            phase.outer, "last_feedback_twist", None
                        )
                        # Scan Lissajous and pad hybrid share the 5 ms command
                        # hold. Wall time is diagnostic only (dt_wall_s).
                        # Integrating pad on the rail-worker period dropped
                        # handheld force from 200 Hz to ~50 Hz.
                        control_dt = dt
                        ctrl = getattr(phase.outer, "controller", None)
                        f_des_z = float(
                            getattr(ctrl, "f_des_z_eff", float("nan"))
                        ) if ctrl is not None else float("nan")
                        f_ext_z = (
                            float(f_ext[2])
                            if f_ext is not None and len(f_ext) > 2
                            else float("nan")
                        )
                        _t_inner0 = time.perf_counter()
                        rocking_kwargs = {}
                        if publication_owner is not None:
                            rocking_kwargs = publication_owner.rocking_constraints()
                            rocking_kwargs.update(publication_owner.command_power_constraints())
                        if command_transaction is not None:
                            rocking_kwargs.update(command_transaction.owner.command_constraints())
                        step = inner.update(
                            twist,
                            control_dt,
                            q_meas=q_meas,
                            qdot_ff=qdot_ff,
                            vel_ff=vel_ff_ref,
                            pose_d=pose_d_ref,
                            f_ext_z=f_ext_z if math.isfinite(f_ext_z) else None,
                            f_des_z=f_des_z if math.isfinite(f_des_z) else None,
                            contact_active=bool(
                                getattr(ctrl, "contact_present", False)
                                if ctrl is not None
                                else False
                            ),
                            path_twist=path_twist,
                            feedback_twist=feedback_twist,
                            commit_history=False,
                            auto_commit=False,
                            v_force_z=(
                                float(getattr(ctrl, "v_force_z", float("nan")))
                                if ctrl is not None
                                else None
                            ),
                            rail_exec_vel_m_s=(
                                rail_exec_estimate.velocity_m_s
                                if rail_exec_estimate is not None
                                and not rail_coast_active
                                else None
                            ),
                            rail_exec_smooth_m_s=(
                                rail_exec_estimate.commanded_velocity_m_s
                                if rail_exec_estimate is not None
                                and not rail_coast_active
                                else None
                            ),
                            rail_refresh_dt_s=(1.0 / max(float(rail_bridge.config.poll_hz), 1.0)
                                               if rail_bridge is not None else dt),
                            dt_wall_s=dt_wall_actual,
                            **rocking_kwargs,
                        )
                        step.rail_goal_err_m = float(step.q_send[0]) - float(
                            q_meas[0]
                        )
                        if inner.rail_observer._initialized:
                            step.rail_q_hat_m = float(inner.rail_observer.q_hat)
                        step.rail_coast_active = bool(rail_coast_active)
                        step.rail_feedback_reject_streak_s = float(
                            rail_reject_streak_s
                        )
                        if rail_exec_estimate is not None:
                            step.rail_exec_velocity_m_s = float(
                                rail_exec_estimate.velocity_m_s
                            )
                            step.rail_measured_velocity_m_s = float(
                                rail_exec_estimate.measured_velocity_m_s
                            )
                            step.rail_commanded_velocity_m_s = float(
                                rail_exec_estimate.commanded_velocity_m_s
                            )
                            step.rail_commanded_acceleration_m_s2 = float(
                                rail_exec_estimate.commanded_acceleration_m_s2
                            )
                            step.rail_feedback_age_s = float(rail_exec_estimate.age_s)
                        step.tick_inner_ms = (
                            time.perf_counter() - _t_inner0
                        ) * 1000.0
                        step.pre_solve_feedback_age_s = sensor_age_s
                        if (
                            command_transaction is not None
                            and pad_inner_should_hold_without_send(step)
                        ):
                            # A transient miss leaves both outputs uncommitted.
                            command_transaction.abort(
                                str(step.fallback_reason),
                                definitely_not_sent=True,
                                latch=False,
                            )
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub):
                                abort_pub()
                            last_hold = float(getattr(inner, "_pad_hold_warn_t", -1.0))
                            if last_hold < 0.0 or now - last_hold >= 0.050:
                                inner._pad_hold_warn_t = now
                                _rt_print(
                                    f"[WARN] pad inner hold {step.fallback_reason} "
                                    f"qp1={qp_status_name(getattr(step, 'qp1_status', ''))} "
                                    f"solve_ms={float(getattr(step, 'qp_solver_solve_ms', float('nan'))):.2f}"
                                )
                            ticks += 1
                            next_tick += dt
                            _wait_until(next_tick)
                            continue
                        # A hard-construction/final-validation fault is acted on before the
                        # rail target or CANFD joint command can be published.
                        sendable, qpik_stop_reason = _guard_qpik_step_before_send(
                            step, _fault_stop,
                            fault_record=lambda reason: _save_stopped_qpik_fault(
                                inner, step, q_meas, phase, reason,
                            ),
                        )
                        if command_transaction is not None and str(getattr(step, "fallback_reason", "")) == "native_timeout_coast":
                            # A single missed native wakeup is a hold, same as
                            # scan. ESTOP only on a latched native_timeout.
                            command_transaction.abort(
                                "native_timeout_coast",
                                definitely_not_sent=True,
                                latch=False,
                            )
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub):
                                abort_pub()
                            ticks += 1
                            next_tick += dt
                            _wait_until(next_tick)
                            continue
                        if publication_owner is not None and str(getattr(step, "fallback_reason", "")) == "native_timeout_coast":
                            if _recover_unsent(publication_owner, "native_timeout"):
                                ticks += 1
                                next_tick += dt
                                _wait_until(next_tick)
                                continue
                            phase_stopped = True
                            stop_reason = "contact_qp_native_timeout"
                            _fault_stop(stop_reason)
                            break
                        if str(getattr(step, "fallback_reason", "")) == "native_timeout_coast":
                            native = getattr(inner, "_native", None)
                            wait_s = float(
                                getattr(native, "_last_wait_s", float("nan"))
                            )
                            last_warn = float(
                                getattr(native, "_coast_warn_age_s", -1.0)
                            )
                            if last_warn < 0.0 or wait_s - last_warn >= 0.050:
                                native._coast_warn_age_s = wait_s
                                limit_s = float(
                                    getattr(native, "timeout_s", float("nan"))
                                )
                                _rt_print(
                                    f"[WARN] native_timeout coast hold "
                                    f"wait={wait_s * 1000.0:.1f}ms "
                                    f"limit={limit_s * 1000.0:.1f}ms "
                                    f"soft_miss={int(getattr(native, '_timeout_streak', 0))} "
                                    f"age={wait_s * 1000.0:.1f}ms "
                                    f"inflight={int(getattr(native, '_inflight_seq', 0))}/"
                                    f"{int(getattr(native, '_seq', 0))} "
                                    f"last_completed_solve_ms={float(getattr(native, '_last_completed_solve_ms', float('nan'))):.2f} "
                                    f"qp1={float(getattr(native, '_last_completed_qp1_ms', float('nan'))):.2f} "
                                    f"qp2={float(getattr(native, '_last_completed_qp2_ms', float('nan'))):.2f} "
                                    f"asm={float(getattr(native, '_last_completed_assembly_ms', float('nan'))):.2f} "
                                    f"cbf={int(getattr(native, '_last_completed_n_cbf', 0))} "
                                    f"{native.timeout_diagnostics()}"
                                )
                        if (
                            not sendable
                            and "native_timeout" in str(qpik_stop_reason)
                        ):
                            native = getattr(inner, "_native", None)
                            wait_s = float(
                                getattr(native, "_last_wait_s", float("nan"))
                            )
                            limit_s = float(
                                getattr(native, "timeout_s", float("nan"))
                            )
                            drive = (
                                getattr(rail_bridge, "_drive", None)
                                if rail_bridge is not None
                                else None
                            )
                            if rail_bridge is None or not getattr(
                                rail_bridge, "enabled", False
                            ):
                                rail_s = "off"
                            elif drive is None:
                                rail_s = "disconnected"
                            else:
                                rail_s = (
                                    "connected armed="
                                    f"{int(bool(getattr(rail_bridge, 'armed', False)))}"
                                )
                            _rt_print(
                                f"[WARN] native_timeout wait={wait_s * 1000.0:.1f}ms "
                                f"limit={limit_s * 1000.0:.1f}ms "
                                f"solve_ms={float(step.qp_solver_solve_ms):.2f} "
                                f"last_completed_solve_ms={float(getattr(native, '_last_completed_solve_ms', float('nan'))):.2f} "
                                f"qp1={float(getattr(native, '_last_completed_qp1_ms', float('nan'))):.2f} "
                                f"qp2={float(getattr(native, '_last_completed_qp2_ms', float('nan'))):.2f} "
                                f"asm={float(getattr(native, '_last_completed_assembly_ms', float('nan'))):.2f} "
                                f"cbf={int(getattr(native, '_last_completed_n_cbf', 0))} "
                                f"reply_seq={int(getattr(native, '_last_reply_seq', 0))}/"
                                f"{int(getattr(native, '_seq', 0))} "
                                f"cause={getattr(native, '_last_wait_reason', '')} "
                                f"rail={rail_s} {native.timeout_diagnostics()}"
                            )
                        if not sendable:
                            phase_stopped = True
                            stop_reason = qpik_stop_reason
                            if logger is not None:
                                rail_meas = float("nan")
                                if (
                                    rail_bridge is not None
                                    and rail_bridge.enabled
                                ):
                                    try:
                                        rail_meas = float(rail_bridge.measured_m)
                                    except Exception:
                                        rail_meas = float("nan")
                                step.tick_log_ms = last_log_ms
                                logger.write(
                                    now - total_t0,
                                    phase.label,
                                    t_ref,
                                    step,
                                    q_meas,
                                    pose_pin,
                                    f_ext,
                                    outer=phase.outer,
                                    rail_meas_m=rail_meas,
                                    dt_actual_s=dt_wall_actual,
                                    sensor_age_s=sensor_age_s,
                                    feedback_age_s=feedback_age_s,
                                    feedback_fresh_tick=feedback_fresh_tick,
                                    f_ext_raw=f_ext_raw,
                                    twist_achieved_base=twist_achieved_base,
                                    v_tcp_z_actual=v_tcp_z_actual,
                                    qdot_meas=qdot_meas,
                                )
                            break
                        outer_err_mm = getattr(phase.outer, "last_err_mm", None)
                        if outer_err_mm is not None:
                            step.cart_err_mm = outer_err_mm
                        pose_cmd = inner.kin.fk_pose(step.q_send)
                        step.tcp_jump_mm = float(
                            np.linalg.norm(pose_cmd[:3] - prev_pose_cmd[:3]) * 1000.0
                        )
                        if verbose and step.tcp_jump_mm > 8.0 and now - jump_warn_t >= 1.0:
                            jump_warn_t = now
                            _rt_print(
                                f"  warn: TCP jump {step.tcp_jump_mm:.1f}mm/tick"
                            )
                        prev_pose_cmd = pose_cmd
                        publication_reason = ""
                        if stop_check is not None and stop_check():
                            publication_reason = "external_stop_before_send"
                        elif wd.fired:
                            publication_reason = "watchdog_fired_before_send"
                        else:
                            publish_snap = async_obs.read()
                            snap_time = float(getattr(publish_snap, "t_s", 0.0))
                            post_solve_sensor_age_s = (
                                max(0.0, time.monotonic() - snap_time)
                                if snap_time > 0.0
                                else float("inf")
                            )
                            step.post_solve_feedback_age_s = post_solve_sensor_age_s
                            post_stale = (
                                not np.isfinite(post_solve_sensor_age_s)
                                or post_solve_sensor_age_s
                                > float(inner.cfg.feedback_timeout_s)
                            )
                            if post_stale:
                                (
                                    sensor_stale_streak_s,
                                    _post_coast,
                                    post_fault,
                                ) = accumulate_feedback_coast(
                                    sensor_stale_streak_s,
                                    dt_wall_actual,
                                    bad=True,
                                    limit_s=coast_limit_s,
                                )
                                if post_fault:
                                    publication_reason = (
                                        "feedback_stale_before_send:"
                                        f"age={post_solve_sensor_age_s:.6f}s"
                                        f":streak={sensor_stale_streak_s:.3f}s"
                                    )
                            elif wd.fired or fault_epoch[0] > 0:
                                publication_reason = "watchdog_latched_before_send"
                        if publication_reason:
                            phase_stopped = True
                            stop_reason = publication_reason
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub):
                                abort_pub()
                            _fault_stop(stop_reason)
                            break
                        _t_send0 = time.perf_counter()
                        qdot0_pub = _qpik_rail_v_ff_m_s(
                            float(np.asarray(step.qdot, dtype=float).reshape(-1)[0])
                        )
                        rail_meas_pub = float("nan")
                        if rail_bridge is not None and getattr(rail_bridge, "enabled", False):
                            try:
                                rail_meas_pub = float(rail_bridge.measured_m)
                            except Exception:
                                rail_meas_pub = float("nan")
                        rail_pub_m = _wall_clock_rail_target(
                            float(step.q_send[0]),
                            qdot0_pub,
                            dt_wall_actual,
                            float(inner.cfg.dt),
                            soft_lo=float(inner.limits.q_lower[0]),
                            soft_hi=float(inner.limits.q_upper[0]),
                            meas_m=rail_meas_pub,
                            lead_max_m=float(inner.cfg.resync_err_rail_m),
                        )
                        if publication_owner is not None and (
                            rail_coast_active or (rail_bridge is not None and getattr(rail_bridge, "enabled", False)
                            and not callable(getattr(rail_bridge, "reserve_target_m", None)))
                        ):
                            publication_owner.publication_abort("rail_transaction_unavailable", definitely_not_sent=True)
                            phase_stopped = True
                            stop_reason = "contact_qp_rail_transaction_unavailable"
                            _fault_stop(stop_reason)
                            break
                        if command_transaction is not None and (
                            rail_coast_active or (rail_bridge is not None and getattr(rail_bridge, "enabled", False)
                            and not callable(getattr(rail_bridge, "reserve_target_m", None)))
                        ):
                            phase_stopped = True
                            stop_reason = "pad_rail_transaction_unavailable"
                            _fault_stop(stop_reason)
                            command_transaction.abort(stop_reason, definitely_not_sent=True)
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub): abort_pub()
                            break
                        if rail_coast_active:
                            qdot0_pub = 0.0
                            step.v_r_ref = 0.0
                            if rail_bridge is not None and getattr(
                                rail_bridge, "enabled", False
                            ):
                                try:
                                    rail_bridge.hold_current()
                                except Exception:
                                    pass
                            rail_ok, rail_reason = True, ""
                        else:
                            step.rail_target_publish_mono_ns = time.monotonic_ns()
                            rail_mode = None
                            if bool(inner._direct_joint_ptp) and bool(
                                inner._plan_drives_rail
                            ):
                                rail_mode = RailCommandMode.TRACKED_POSITION
                            rail_ok, rail_reason = _reserve_rail_target(
                                rail_bridge,
                                float(rail_pub_m),
                                _fault_stop,
                                v_ff_m_s=qdot0_pub,
                                mode=rail_mode,
                            )
                        if not rail_ok:
                            phase_stopped = True
                            stop_reason = rail_reason
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub):
                                abort_pub()
                            break
                        if command_transaction is not None:
                            dispatch_wait = getattr(command_transaction.owner, 'dispatch_wait_s', None)
                            if callable(dispatch_wait):
                                delay = float(dispatch_wait(time.monotonic()))
                                if delay > 0.:
                                    _wait_until(time.perf_counter()+delay)
                            if not command_transaction.review(
                                step, published_rail_m=rail_pub_m, dt_s=control_dt,
                                now_s=time.monotonic(),
                            ):
                                phase_stopped = True
                                stop_reason = "pad_final_review_rejected"
                                detail = getattr(command_transaction.owner, 'last_review_reason', None)
                                if detail:
                                    stop_reason += ':'+str(detail)
                                _fault_stop(stop_reason)
                                abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                                if callable(abort_reservation): abort_reservation()
                                command_transaction.abort(stop_reason, definitely_not_sent=True)
                                abort_pub = getattr(inner, "abort_publication", None)
                                if callable(abort_pub): abort_pub()
                                break
                        final_tool = None
                        proposal_id = None
                        if publication_owner is not None:
                            proposal_id = publication_owner.pending_id
                            final_qdot = final_command_qdot(step.qdot,
                                proposed_rail_m=float(step.q_send[0]),
                                published_rail_m=float(rail_pub_m), dt_s=float(inner.cfg.dt))
                            if rail_coast_active: final_qdot[0] = 0.0
                            if rail_coast_active:
                                review_qdot = np.asarray(step.qdot, dtype=float).copy()
                                review_qdot[0] = 0.0
                                final_base = inner.kin.jacobian(q_meas) @ review_qdot
                            else:
                                final_base = np.asarray(
                                    step.v_tcp_estimated, dtype=float
                                ).reshape(6)
                            rotation = publication_owner.pending_rotation_base_tcp
                            final_tool = np.r_[rotation.T @ final_base[:3], rotation.T @ final_base[3:]]
                            if not publication_owner.publication_review(
                                proposal_id, final_tool, now_s=time.monotonic(),
                                facts={"rail_target_m": float(rail_pub_m), "rail_coast": bool(rail_coast_active),
                                    "velocity_model": "arm_plus_measured_rail_v1",
                                    "command_qdot": final_qdot.tolist(),
                                    "rail_proposal_m": float(step.q_send[0]),
                                    "rail_model_rate_m_s": float(final_qdot[0]),
                                    "rail_execution_rate_m_s": float(step.rail_exec_for_qp_m_s),
                                    "rocking_policy_tier": step.rocking_policy_tier,
                                    "rocking_limited": step.rocking_limited,
                                    "rocking_lower_rad_s": step.rocking_lower_rad_s,
                                    "rocking_upper_rad_s": step.rocking_upper_rad_s,
                                    "rocking_tolerance_rad_s": max(10.0*float(getattr(getattr(inner.cfg,"qp",None),"eps_abs",1e-6)),1e-5)},
                            ):
                                abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                                if callable(abort_reservation): abort_reservation()
                                publication_owner.publication_abort("final_review_rejected", definitely_not_sent=True)
                                abort_pub = getattr(inner, "abort_publication", None)
                                if callable(abort_pub): abort_pub()
                                retry_unsent = getattr(publication_owner, "retry_unsent_publication", None)
                                if (not wd.fired and not fault_epoch[0] and
                                        not (stop_check is not None and stop_check()) and
                                        callable(retry_unsent) and retry_unsent()):
                                    if on_control_state is not None: on_control_state("recovering", publication_owner._publication_rejection_reason)
                                    # No transport succeeded. Preserve committed history,
                                    # watchdog age and reference; recompute next paced tick.
                                    ticks += 1
                                    next_tick += dt
                                    _wait_until(next_tick)
                                    continue
                                phase_stopped = True
                                stop_reason = "contact_qp_final_review_rejected:" + str(
                                    getattr(publication_owner, "_publication_rejection_reason", None) or "unknown")
                                _fault_stop(stop_reason)
                                break
                        if rail_bridge is not None:
                            step.rail_fa24_write_mono_ns = int(
                                getattr(rail_bridge, "last_fa24_write_mono_ns", 0) or 0
                            )
                            step.rail_encoder_sample_mono_ns = int(
                                getattr(rail_bridge, "last_encoder_sample_mono_ns", 0)
                                or 0
                            )
                        if publication_owner is not None:
                            if not publication_owner.publication_started(proposal_id):
                                abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                                if callable(abort_reservation): abort_reservation()
                                publication_owner.publication_abort("dispatch_rejected", definitely_not_sent=True)
                                abort_pub = getattr(inner, "abort_publication", None)
                                if callable(abort_pub): abort_pub()
                                retry_unsent = getattr(publication_owner, "retry_unsent_publication", None)
                                if (not wd.fired and not fault_epoch[0] and
                                        not (stop_check is not None and stop_check()) and
                                        callable(retry_unsent) and retry_unsent()):
                                    if on_control_state is not None: on_control_state("recovering", publication_owner._publication_rejection_reason)
                                    ticks += 1
                                    next_tick += dt
                                    _wait_until(next_tick)
                                    continue
                                phase_stopped = True
                                stop_reason = "contact_qp_dispatch_rejected"
                                _fault_stop(stop_reason)
                                break
                        if command_transaction is not None and (
                            wd.fired or fault_epoch[0] > 0 or (stop_check is not None and stop_check())
                        ):
                            phase_stopped = True
                            stop_reason = "pad_stop_before_dispatch"
                            _fault_stop(stop_reason)
                            break
                        if command_transaction is not None and canfd_proxy is not None:
                            raise RuntimeError('pad contact requires acknowledged direct arm transport')
                        if command_transaction is not None and not command_transaction.started():
                            phase_stopped = True
                            stop_reason = "pad_dispatch_rejected"
                            _fault_stop(stop_reason)
                            abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                            if callable(abort_reservation): abort_reservation()
                            command_transaction.abort(stop_reason, definitely_not_sent=True)
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub): abort_pub()
                            break
                        try:
                            arm_command_deg = rad2deg(arm_q_from_full(step.q_send))
                            dispatch_s = time.monotonic()
                            if command_transaction is not None and not command_transaction.arm_dispatch(now_s=dispatch_s):
                                phase_stopped = True
                                stop_reason = 'pad_arm_dispatch_expired'
                                _fault_stop(stop_reason)
                                command_transaction.abort(stop_reason, definitely_not_sent=True)
                                abort_pub = getattr(inner, 'abort_publication', None)
                                if callable(abort_pub): abort_pub()
                                break
                            step.arm_send_mono_ns = int(dispatch_s*1e9)
                            _send_joint_canfd_cmd(
                                robot,
                                arm_command_deg,
                                follow,
                                canfd_proxy,
                            )
                        except Exception as exc:
                            abort = getattr(rail_bridge, "abort_reservation", None)
                            if callable(abort):
                                try:
                                    abort()
                                except Exception:
                                    pass
                            phase_stopped = True
                            if command_transaction is not None:
                                _fault_stop("pad_arm_send_unknown")
                                command_transaction.abort("arm_send_unknown", definitely_not_sent=False,
                                    facts={"arm": "unknown", "rail": "not_committed"})
                            if publication_owner is not None:
                                publication_owner.publication_abort("arm_send_unknown", facts={"arm": "unknown", "rail": "not_committed"})
                            stop_reason = (
                                "arm_send_fault:"
                                f"{type(exc).__name__}:{exc}"
                            )
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub):
                                abort_pub()
                            _fault_stop(stop_reason)
                            break
                        if command_transaction is not None and (
                            wd.fired or fault_epoch[0] > 0 or (stop_check is not None and stop_check())
                        ):
                            phase_stopped = True
                            stop_reason = "pad_stop_after_arm"
                            _fault_stop(stop_reason)
                            command_transaction.abort(stop_reason, definitely_not_sent=False,
                                facts={"arm": "sent", "rail": "not_committed"})
                            break
                        if (
                            rail_bridge is not None
                            and getattr(rail_bridge, "enabled", False)
                            and not rail_coast_active
                        ):
                            commit = getattr(rail_bridge, "commit_reservation", None)
                            if command_transaction is not None:
                                try:
                                    # Enqueue like scan. Waiting 40 ms for the
                                    # 50 Hz rail worker drops the force loop
                                    # to ~37 ms and limit-cycles ±15 mm/s.
                                    rail_committed = bool(callable(commit) and commit())
                                    command_transaction.facts['rail_receipt'] = getattr(
                                        rail_bridge, 'last_publication_receipt', None)
                                except Exception:
                                    _fault_stop("pad_partial_publish")
                                    command_transaction.abort("partial_publish", definitely_not_sent=False,
                                        facts={"arm": "sent", "rail": "failed_or_unknown"})
                                    raise
                            else:
                                rail_committed = not callable(commit) or bool(commit())
                            if not rail_committed:
                                phase_stopped = True
                                stop_reason = "PARTIAL_ARM:rail_commit_failed"
                                if command_transaction is not None:
                                    _fault_stop(stop_reason)
                                    command_transaction.abort("partial_publish", definitely_not_sent=False,
                                        facts={"arm": "sent", "rail": "failed_or_unknown"})
                                if publication_owner is not None:
                                    publication_owner.publication_abort("partial_publish", facts={"arm": "sent", "rail": "failed_or_unknown"})
                                abort_pub = getattr(inner, "abort_publication", None)
                                if callable(abort_pub):
                                    abort_pub()
                                _fault_stop(stop_reason)
                                break
                        if command_transaction is not None and (
                            wd.fired or fault_epoch[0] > 0 or (stop_check is not None and stop_check())
                        ):
                            phase_stopped = True
                            stop_reason = "pad_stop_during_transport"
                            _fault_stop(stop_reason)
                            command_transaction.abort(stop_reason, definitely_not_sent=False,
                                facts={"arm": "sent", "rail": "acknowledged_then_stopped"})
                            abort_pub = getattr(inner, "abort_publication", None)
                            if callable(abort_pub): abort_pub()
                            break
                        commit_pub = getattr(inner, "commit_publication", None)
                        if callable(commit_pub):
                            commit_pub(step.qdot)
                        if publication_owner is not None:
                            if rail_coast_active:
                                publication_owner.publication_abort("rail_coast_partial", facts={"arm": "sent", "rail": "holding"})
                            else:
                                publication_owner.publication_commit(proposal_id, final_tool, now_s=time.monotonic(),
                                    facts={"arm": "sent", "rail": "sent" if rail_bridge is not None and rail_bridge.enabled else "disabled"})
                        if command_transaction is not None:
                            command_transaction.commit(now_s=time.monotonic(),
                                rail_enabled=rail_bridge is not None and bool(rail_bridge.enabled))
                        if not wd.fired:
                            wd.beat()
                        step.tick_send_ms = (
                            time.perf_counter() - _t_send0
                        ) * 1000.0
                        _record_execution_observation(inner, step, rail_bridge, q_meas)
                        if publication_owner is None and command_transaction is None:
                            note_exec = getattr(phase.outer, "note_executed_twist", None)
                            if callable(note_exec):
                                exec_base = getattr(step, "v_tcp_estimated", None)
                                exec_arr = (
                                    np.asarray(exec_base, dtype=float).reshape(-1)
                                    if exec_base is not None
                                    else np.empty(0, dtype=float)
                                )
                                if exec_arr.size < 6 or not np.all(np.isfinite(exec_arr[:6])):
                                    try:
                                        exec_arr = np.asarray(
                                            inner.kin.jacobian(q_meas)
                                            @ np.asarray(step.qdot, dtype=float),
                                            dtype=float,
                                        ).reshape(6)
                                    except Exception:
                                        exec_arr = np.empty(0, dtype=float)
                                if exec_arr.size >= 6 and np.all(np.isfinite(exec_arr[:6])):
                                    rot_exec = Rsc.from_euler(
                                        inner.cfg.euler_order,
                                        pose_pin[3:6],
                                        degrees=False,
                                    ).as_matrix()
                                    exec_tool = np.concatenate(
                                        [
                                            rot_exec.T @ exec_arr[:3],
                                            rot_exec.T @ exec_arr[3:6],
                                        ]
                                    )
                                    note_exec(exec_tool, float(dt_wall_actual))
    
                        joint_err_deg = getattr(
                            phase.outer, "last_joint_err_deg", None
                        )
                        if joint_err_deg is None:
                            joint_err_deg = _joint_plan_err_deg(
                                phase.outer, t_ref, q_meas
                            )
                        raw_scale = _reference_governor_scale(
                            phase,
                            outer_err_mm=outer_err_mm,
                            joint_err_deg=joint_err_deg,
                            physical_saturated=bool(step.physical_saturated),
                        )
                        scale = gov_filter.update(raw_scale, control_dt)
                        # Soft-start ramp: first ~0.3s cannot command near-vmax.
                        ramp_s = float(getattr(phase, "soft_start_ramp_s", 0.0) or 0.0)
                        if ramp_s > 1e-6 and step.controller_mode != "direct_joint_ptp":
                            scale *= float(np.clip(t_wall / ramp_s, 0.0, 1.0))
                        if path_reference_should_freeze(step):
                            scale = 0.0
                        if publication_owner is not None:
                            t_ref = publication_owner.reference_time_s
                            scale = 1.0
                        else:
                            t_ref += reference_time_step(dt_wall_actual, scale)
                        step.accepted_reference_lag_s = max(0.0, t_wall - t_ref)
    
                        if phase.on_tick is not None:
                            if getattr(phase.outer,'contact_study_enabled',False):
                                step.study_rail_target_m=float(rail_pub_m) if rail_bridge is not None and rail_bridge.enabled and not rail_coast_active else None
                                step.study_rail_velocity_m_s=float(qdot0_pub) if rail_bridge is not None and rail_bridge.enabled else None
                                step.study_rail_coast=bool(rail_coast_active)
                                step.study_rail_target_modified=bool(step.study_rail_target_m is not None and
                                    step.study_rail_target_m!=float(step.q_send[0]))
                            phase.on_tick(t_ref, step, q_meas)
    
                        dq_deg = np.abs(rad2deg(step.q_send - q_prev))
                        if verbose and now - jump_warn_t >= 1.0 and np.any(dq_deg > 1.5):
                            jump_warn_t = now
                            j = int(np.argmax(dq_deg)) + 1
                            _rt_print(
                                f"  warn: joint jump J{j} {dq_deg.max():.2f}deg/tick "
                                f"(>{1.5:.1f} @ {dt*1000:.0f}ms)"
                            )
    
                        if logger is not None:
                            rail_meas = float("nan")
                            if rail_bridge is not None and rail_bridge.enabled:
                                try:
                                    rail_meas = float(rail_bridge.measured_m)
                                except Exception:
                                    rail_meas = float("nan")
                            # The write cannot time itself into its own row, so
                            # carry the previous tick's cost; over a run the
                            # statistics are the same.
                            step.tick_log_ms = last_log_ms
                            _t_log0 = time.perf_counter()
                            deadline_slack_s = (next_tick + dt) - time.perf_counter()
                            logger.write(
                                now - total_t0, phase.label, t_ref, step, q_meas, pose_pin, f_ext,
                                outer=phase.outer,
                                governor_scale=scale,
                                governor_scale_raw=raw_scale,
                                v_max=inner.limits.v_max,
                                rail_meas_m=rail_meas,
                                rail_target_sent_m=rail_pub_m,
                                dt_actual_s=dt_wall_actual,
                                deadline_slack_s=deadline_slack_s,
                                sensor_age_s=sensor_age_s,
                                feedback_age_s=feedback_age_s,
                                feedback_fresh_tick=feedback_fresh_tick,
                                f_ext_raw=f_ext_raw,
                                twist_achieved_base=twist_achieved_base,
                                v_tcp_z_actual=v_tcp_z_actual,
                                qdot_meas=qdot_meas,
                            )
                            last_log_ms = (
                                time.perf_counter() - _t_log0
                            ) * 1000.0
                        step.v_tcp_z_actual = float(v_tcp_z_actual)
                        if (
                            last_v_tcp_z is not None
                            and math.isfinite(float(v_tcp_z_actual))
                            and float(dt_wall_actual) > 1e-4
                        ):
                            step.a_tcp_z_plus = max(
                                (float(v_tcp_z_actual) - float(last_v_tcp_z))
                                / float(dt_wall_actual),
                                0.0,
                            )
                        else:
                            step.a_tcp_z_plus = 0.0
                        step.feedback_age_s = float(feedback_age_s)
                        step.feedback_velocity_valid = bool(feedback_velocity_valid)
                        if feedback_velocity_valid and math.isfinite(float(v_tcp_z_actual)):
                            last_v_tcp_z = float(v_tcp_z_actual)
                        if on_step is not None:
                            on_step(phase.label, t_ref, step, pose_pin, f_ext, t_wall)

                        if phase.wait_until is not None:
                            n_wait = len(inspect.signature(phase.wait_until).parameters)
                            if n_wait >= 2:
                                phase_arrived = bool(phase.wait_until(pose_pin, q_meas))
                            else:
                                phase_arrived = bool(phase.wait_until(pose_pin))
                            if arrival_gate.update(
                                geometric_arrival=phase_arrived,
                                t_ref_s=t_ref,
                                qdot_applied=step.qdot,
                                dt_s=control_dt,
                                rail_settled=_rail_settled_for_arrival(
                                    rail_bridge,
                                    speed_limit_m_s=phase.arrival_rail_speed_m_s,
                                    now_s=time.monotonic(),
                                    freshness_s=inner.cfg.feedback_timeout_s,
                                    pos_err_m=float(inner.q_cmd[0]) - float(q_meas[0]),
                                ),
                            ):
                                phase_arrived = True
                                if publication_owner is not None:
                                    publication_owner.arrival_confirmed = True
                                break
                            phase_arrived = False
    
                        ticks += 1
                        next_tick += dt
                        _wait_until(next_tick)

                    if command_transaction is not None:
                        command_transaction.abort(stop_reason or "phase_exit")
                        abort_pub = getattr(inner, "abort_publication", None)
                        if callable(abort_pub): abort_pub()
                    if getattr(phase.outer, 'contact_study_enabled', False):
                        study_reason = stop_reason or study_termination_reason or (
                            f'arrival_timeout:{phase.label or phase_idx}'
                            if phase.require_arrival and not phase_arrived else 'phase_complete')
                        phase.outer.record_stop(study_reason)
                    if phase.on_exit is not None:
                        phase.on_exit()

                    if phase_stopped:
                        break

                    if phase.require_arrival and not phase_arrived:
                        stop_reason = f"arrival_timeout:{phase.label or phase_idx}"
                        phase_stopped = True
                        _fault_stop(stop_reason)
                        err_mm = getattr(phase.outer, "last_err_mm", float("nan"))
                        jq = getattr(phase.outer, "last_joint_err_deg", float("nan"))
                        d_mm = d_deg = float("nan")
                        try:
                            pt = getattr(phase, "pose_target", None)
                            if pt is None:
                                ref = getattr(phase.outer, "reference", None)
                                pt = getattr(ref, "pose_d", None) or getattr(ref, "pose_target", None)
                            if pt is not None and q_meas is not None:
                                d_mm, d_deg = pose_distance(
                                    pose_pin, pt, inner.cfg.euler_order
                                )
                        except Exception:
                            pass
                        print(
                            f"  ERROR: phase {phase.label!r} did not reach target "
                            f"(t_ref={t_ref:.2f}s, wall={t_wall:.1f}s, "
                            f"track={err_mm:.0f}mm, poseΔ={d_mm:.1f}mm/{d_deg:.1f}deg, "
                            f"jq={jq:.1f}deg) "
                            f"— safety stop",
                            flush=True,
                        )
                        break
            except Exception as exc:
                active_owner = getattr(getattr(locals().get("phase"), "outer", None), "publication_owner", None)
                if active_owner is None and command_transaction is None:
                    raise
                prefix = "pad" if command_transaction is not None else "contact_qp"
                stop_reason = f"{prefix}_exception:{type(exc).__name__}:{exc}"
                phase_stopped = True
                # Stop FIRST: logging or proposal cleanup must never postpone it.
                _fault_stop(stop_reason)
                abort_inner = getattr(inner, "abort_publication", None)
                if callable(abort_inner):
                    try: abort_inner()
                    except Exception: pass
                if command_transaction is not None:
                    try: command_transaction.abort(stop_reason)
                    except Exception: pass
                    abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                    if callable(abort_reservation):
                        try: abort_reservation()
                        except Exception: pass
                if active_owner is not None:
                    try: active_owner.publication_abort(stop_reason)
                    except Exception: pass
            except KeyboardInterrupt:
                active_owner = getattr(getattr(locals().get("phase"), "outer", None), "publication_owner", None)
                if active_owner is not None or command_transaction is not None:
                    stop_reason = "pad_interrupted" if command_transaction is not None else "contact_qp_interrupted"
                    _fault_stop(stop_reason)
                if verbose:
                    print("\nStopped.", flush=True)
        finally:
            if locals().get("command_transaction") is not None:
                try: command_transaction.abort(locals().get("stop_reason") or "runner_exit")
                except Exception: pass
                abort_pub = getattr(inner, "abort_publication", None)
                if callable(abort_pub):
                    try: abort_pub()
                    except Exception: pass
                abort_reservation = getattr(rail_bridge, "abort_reservation", None)
                if callable(abort_reservation):
                    try: abort_reservation()
                    except Exception: pass
            current_phase=locals().get("phase")
            current_outer=getattr(current_phase,"outer",None)
            if bool(getattr(current_outer,"contact_study_enabled",False)):
                current_outer.record_stop(locals().get("stop_reason") or "runner_exit")
                current_outer.close(wait=False)
            inner.set_direct_joint_ptp(False)
            inner.set_plan_drives_rail(False)
            wd.stop()
            stalled = wd.fired
    finally:
        runtime_resources.close()
        if own_bus:
            state_bus.stop()
        if logger is not None:
            logger.close()
        if cstate is not None:
            cstate.__exit__(None, None, None)
        if locals().get("gc_frozen"):
            gc.enable()
            gc.unfreeze()

    total_s = time.perf_counter() - total_t0
    if verbose:
        stutter_note = f", {stutter_count} stutter(s)" if stutter_count else ""
        print(
            f"  joint-admittance loop: {ticks} ticks, {total_s:.1f}s, "
            f"max jitter {max_jitter_ms:.2f} ms{stutter_note}"
            f"{' [WATCHDOG FIRED]' if stalled else ''}",
            flush=True,
        )
    return LoopResult(
        ticks=ticks,
        duration_s=total_s,
        max_jitter_ms=max_jitter_ms,
        stalled=stalled,
        stutter_count=stutter_count,
        stop_reason=stop_reason,
    )


def run_joint_admittance_loop(
    session,
    outer: OuterLoop,
    inner: JointIkController,
    *,
    q_start_deg: np.ndarray | None = None,
    duration_s: float = 10.0,
    dt: float | None = None,
    force_observer=None,
    follow: bool = True,
    move_speed: int = 20,
    realtime: bool = False,
    watchdog_timeout_s: float = 0.1,
    on_step=None,
    log_csv: str | None = None,
    verbose: bool = True,
    state_bus=None,
    rail_bridge=None,
) -> LoopResult:
    """Single-phase convenience wrapper around ``run_joint_admittance_phases``."""
    phase = Phase(
        outer=outer,
        label="run",
        duration_s=duration_s,
    )
    on_step_1 = None if on_step is None else (lambda label, t, step, pose, f_ext: on_step(t, step, pose, f_ext))
    return run_joint_admittance_phases(
        session,
        [phase],
        inner,
        q_start_deg=q_start_deg,
        dt=dt,
        force_observer=force_observer,
        follow=follow,
        move_speed=move_speed,
        realtime=realtime,
        watchdog_timeout_s=watchdog_timeout_s,
        on_step=on_step_1,
        log_csv=log_csv,
        verbose=verbose,
        state_bus=state_bus,
        rail_bridge=rail_bridge,
    )

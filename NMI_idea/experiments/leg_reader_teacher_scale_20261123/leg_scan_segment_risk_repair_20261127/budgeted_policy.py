"""Budget-safe public teacher labels and asymmetric policy primitives.

This module is deliberately a small policy layer around the frozen v15
``Controller``.  It does not import, mutate, or replace the v15 reader.  The
adapter :func:`screen_v15_menu` consumes the controller's public menu and
vectors, while execution costs are measured later from the controller's
actual trace details.  A planned path is therefore sufficient for screening
but can never make a terminal result strict by itself.

The teacher interface follows ``teacher_v15``'s semantics: every candidate
and the ``None``/continue reference are run from one public prefix on the
same continuation policy and on paired noise tapes.  Labels are aggregated
by public history *before* an action is ranked or weighted.  They are
advantages, not oracle action imitation labels; hidden terminal outcomes are
used only to construct training targets.

The optional torch class at the end keeps actor and privileged critic
encoders completely disjoint.  The actor receives only public history and
public action features.  The critic may receive a training-only privileged
state, and its parameters cannot receive actor gradients (or vice versa).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

import numpy as np


_EPS = 1.0e-9


def _finite_nonnegative(value: Any, name: str) -> float:
    """Convert a measured scalar and reject missing/nonphysical values."""
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite nonnegative scalar") from error
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return value


@dataclass(frozen=True)
class BudgetSpec:
    """Hard route limits and the public reserve required for continuation.

    ``time_s`` and ``distance_mm`` are total route budgets.  Reserve values
    are *not* added to the total budget; they are held back when screening a
    nonterminal action so that an action cannot consume the budget needed to
    submit/finish the current route.  Terminal scoring checks only the hard
    total limits and never accepts a nonfinite cost.
    """

    time_s: float
    distance_mm: float
    reserve_time_s: float = 0.0
    reserve_distance_mm: float = 0.0
    tolerance_s: float = 1.0e-9
    tolerance_mm: float = 1.0e-9

    def __post_init__(self) -> None:
        for name in ("time_s", "distance_mm", "reserve_time_s", "reserve_distance_mm",
                     "tolerance_s", "tolerance_mm"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.time_s <= 0.0 or self.distance_mm <= 0.0:
            raise ValueError("total time and distance budgets must be positive")
        if self.reserve_time_s > self.time_s + self.tolerance_s:
            raise ValueError("time reserve exceeds total time budget")
        if self.reserve_distance_mm > self.distance_mm + self.tolerance_mm:
            raise ValueError("distance reserve exceeds total distance budget")


@dataclass(frozen=True)
class ActionCost:
    """A measured or planned cost pair.

    ``observed`` is false for a path estimate used only to screen a menu.  A
    terminal score must be built from ``observed=True`` data (or directly
    supplied finite totals), which prevents a planned ``path.ticks`` from
    masquerading as a measured execution result.
    """

    time_s: float
    distance_mm: float
    observed: bool = False

    def __post_init__(self) -> None:
        _finite_nonnegative(self.time_s, "time_s")
        _finite_nonnegative(self.distance_mm, "distance_mm")

    def as_array(self) -> np.ndarray:
        return np.asarray([self.time_s, self.distance_mm], dtype=np.float64)


@dataclass(frozen=True)
class BudgetState:
    """Public route state used by both the frozen-controller adapter and actor."""

    budget: BudgetSpec
    elapsed_s: float = 0.0
    distance_mm: float = 0.0

    FEATURE_NAMES = (
        "remaining_time_s_ratio",
        "remaining_distance_mm_ratio",
        "remaining_time_after_reserve_ratio",
        "remaining_distance_after_reserve_ratio",
        "elapsed_time_ratio",
        "travel_distance_ratio",
        "reserve_time_available",
        "reserve_distance_available",
    )

    def __post_init__(self) -> None:
        _finite_nonnegative(self.elapsed_s, "elapsed_s")
        _finite_nonnegative(self.distance_mm, "distance_mm")

    @property
    def remaining_time_s(self) -> float:
        return self.budget.time_s - self.elapsed_s

    @property
    def remaining_distance_mm(self) -> float:
        return self.budget.distance_mm - self.distance_mm

    @property
    def remaining_time_after_reserve_s(self) -> float:
        return self.remaining_time_s - self.budget.reserve_time_s

    @property
    def remaining_distance_after_reserve_mm(self) -> float:
        return self.remaining_distance_mm - self.budget.reserve_distance_mm

    def can_afford(self, cost: ActionCost, *, reserve: bool = True) -> bool:
        """Return whether ``cost`` fits without violating the selected guard."""
        if not isinstance(cost, ActionCost):
            raise TypeError("cost must be an ActionCost")
        time_limit = self.budget.time_s - (self.budget.reserve_time_s if reserve else 0.0)
        distance_limit = self.budget.distance_mm - (
            self.budget.reserve_distance_mm if reserve else 0.0)
        return (self.elapsed_s + cost.time_s <= time_limit + self.budget.tolerance_s
                and self.distance_mm + cost.distance_mm <= distance_limit + self.budget.tolerance_mm)

    def consume(self, cost: ActionCost) -> "BudgetState":
        """Advance from an actually observed execution cost."""
        if not isinstance(cost, ActionCost) or not cost.observed:
            raise ValueError("consume requires an observed execution cost")
        return BudgetState(self.budget, self.elapsed_s + cost.time_s,
                           self.distance_mm + cost.distance_mm)

    def public_features(self) -> np.ndarray:
        """Explicit finite features available to a policy at decision time."""
        b = self.budget
        values = np.asarray((
            self.remaining_time_s / b.time_s,
            self.remaining_distance_mm / b.distance_mm,
            self.remaining_time_after_reserve_s / b.time_s,
            self.remaining_distance_after_reserve_mm / b.distance_mm,
            self.elapsed_s / b.time_s,
            self.distance_mm / b.distance_mm,
            float(self.remaining_time_after_reserve_s >= -b.tolerance_s),
            float(self.remaining_distance_after_reserve_mm >= -b.tolerance_mm),
        ), dtype=np.float32)
        if not np.isfinite(values).all():
            raise RuntimeError("budget features became nonfinite")
        return values

    def public_feature_dict(self) -> dict[str, float]:
        return dict(zip(self.FEATURE_NAMES, self.public_features().astype(float), strict=True))


def actual_execution_cost(detail: Mapping[str, Any], *, clock_s: float = 0.1) -> ActionCost:
    """Extract an observed v15 trace cost from an executed detail mapping.

    v15 emits either ``start_tick``/``end_tick`` (review programs) or
    ``tick``/``next_tick`` (normal advances), plus ``travel_mm`` or
    ``distance_mm``.  ``time_s`` is accepted when an upstream executor has
    already measured the elapsed wall/clock time.  No planned path object is
    inspected.  Missing or nonfinite values fail closed.
    """
    if not isinstance(detail, Mapping):
        raise TypeError("detail must be a mapping from an executed trace")
    clock_s = _finite_nonnegative(clock_s, "clock_s")
    if clock_s <= 0.0:
        raise ValueError("clock_s must be positive")

    if "time_s" in detail:
        time_s = _finite_nonnegative(detail["time_s"], "time_s")
    elif "start_tick" in detail and "end_tick" in detail:
        start, end = int(detail["start_tick"]), int(detail["end_tick"])
        if end < start:
            raise ValueError("executed trace moved backward in time")
        time_s = (end - start) * clock_s
    elif "tick" in detail and "next_tick" in detail:
        start, end = int(detail["tick"]), int(detail["next_tick"])
        if end < start:
            raise ValueError("executed trace moved backward in time")
        time_s = (end - start) * clock_s
    elif "ticks" in detail:
        time_s = _finite_nonnegative(detail["ticks"], "ticks") * clock_s
    else:
        raise ValueError("executed detail has no measured time field")

    if "travel_mm" in detail:
        distance_mm = _finite_nonnegative(detail["travel_mm"], "travel_mm")
    elif "distance_mm" in detail:
        distance_mm = _finite_nonnegative(detail["distance_mm"], "distance_mm")
    else:
        raise ValueError("executed detail has no measured distance field")
    return ActionCost(time_s, distance_mm, observed=True)


def planned_action_cost(action: Any, *, clock_s: float = 0.1) -> ActionCost:
    """Read a v15 ``Program.path`` estimate for menu screening only."""
    if action is None:
        raise ValueError("continue/resume has no safe default planned cost")
    path = getattr(action, "path", None)
    if path is None:
        raise ValueError("action has no physically executable path")
    if not hasattr(path, "ticks"):
        raise ValueError("action path has no planned tick count")
    if hasattr(path, "distance_mm"):
        distance = path.distance_mm
    elif hasattr(path, "travel_mm"):
        distance = path.travel_mm
    else:
        raise ValueError("action path has no planned distance")
    return ActionCost(_finite_nonnegative(path.ticks, "path.ticks") * _finite_nonnegative(clock_s, "clock_s"),
                      _finite_nonnegative(distance, "path.distance_mm"), observed=False)


@dataclass(frozen=True)
class ScreenedAction:
    action: Any
    key: Hashable
    planned_cost: ActionCost
    legal: bool
    reason: str


def _action_key(action: Any) -> Hashable:
    if action is None:
        return (0, "continue_or_submit")
    key = getattr(action, "key", None)
    if key is not None:
        return key
    try:
        hash(action)
    except TypeError:
        return (type(action).__name__, repr(action))
    return action


def screen_action_menu(actions: Iterable[Any], state: BudgetState, *,
                       cost_fn: Callable[[Any], ActionCost] | None = None,
                       legal_fn: Callable[[Any], bool] | None = None,
                       reserve: bool = True) -> tuple[tuple[ScreenedAction, ...], tuple[ScreenedAction, ...]]:
    """Screen one shared, physically legal public menu with reserve guards.

    Returns ``(admitted, rejected)``.  ``cost_fn`` is mandatory for a
    ``None``/continue entry and optional for ordinary v15 programs.  All
    admitted rows carry *planned* costs, while :func:`actual_execution_cost`
    must be called after execution to update the budget and terminal score.
    Duplicate public action keys are rejected rather than silently merged.
    """
    if not isinstance(state, BudgetState):
        raise TypeError("state must be a BudgetState")
    admitted, rejected = [], []
    seen: set[Hashable] = set()
    for action in tuple(actions):
        key = _action_key(action)
        if key in seen:
            rejected.append(ScreenedAction(action, key, ActionCost(0., 0.), False, "duplicate_key"))
            continue
        seen.add(key)
        cost = None
        try:
            cost = cost_fn(action) if cost_fn is not None else planned_action_cost(action)
            if not isinstance(cost, ActionCost):
                raise TypeError("cost_fn must return ActionCost")
            if legal_fn is not None and not bool(legal_fn(action)):
                raise ValueError("physical_legality_callback_rejected")
            if not state.can_afford(cost, reserve=reserve):
                raise ValueError("budget_reserve_guard")
        except (TypeError, ValueError) as error:
            fallback = cost if isinstance(cost, ActionCost) else ActionCost(0., 0.)
            rejected.append(ScreenedAction(action, key, fallback, False, str(error)))
        else:
            admitted.append(ScreenedAction(action, key, cost, True, "admitted"))
    return tuple(admitted), tuple(rejected)


@dataclass(frozen=True)
class PublicActionMenu:
    """Controller menu plus public actor features and screen diagnostics."""

    actions: tuple[Any, ...]
    action_features: np.ndarray
    budget_features: np.ndarray
    admitted: tuple[ScreenedAction, ...]
    rejected: tuple[ScreenedAction, ...]

    def __post_init__(self) -> None:
        features = np.asarray(self.action_features)
        budget = np.asarray(self.budget_features)
        if features.ndim != 2 or len(features) != len(self.actions):
            raise ValueError("action_features must be (number_of_actions, feature_dim)")
        if budget.ndim != 1 or not np.isfinite(features).all() or not np.isfinite(budget).all():
            raise ValueError("public menu features must be finite")

    @property
    def legal_actions(self) -> tuple[Any, ...]:
        return tuple(row.action for row in self.admitted)


def screen_v15_menu(controller: Any, live: Any, read: Any, seen: Iterable[Any],
                    state: BudgetState, *,
                    continue_cost: ActionCost | None = None,
                    legal_fn: Callable[[Any], bool] | None = None,
                    reserve: bool = True) -> PublicActionMenu:
    """Get and screen the exact menu emitted by a frozen v15 Controller.

    The vectors are computed once for ``[None, *choices]`` and then aligned by
    public action key.  The resulting menu is the common physically screened
    interface for teacher and student; no truth or terminal grade enters it.
    """
    choices = tuple(controller.menu(live, read, frozenset(seen)))
    all_actions = (None, *choices)
    vectors = np.asarray(controller.vectors(live, read, all_actions), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(all_actions) or not np.isfinite(vectors).all():
        raise ValueError("controller.vectors returned invalid public action features")
    keys = tuple(_action_key(action) for action in all_actions)
    if len(set(keys)) != len(keys):
        raise ValueError("controller.menu/vectors contains duplicate public action keys")
    by_key = dict(zip(keys, vectors, strict=True))

    def cost(action: Any) -> ActionCost:
        if action is None:
            if continue_cost is None:
                raise ValueError("continue/resume requires an explicit planned cost")
            return continue_cost
        return planned_action_cost(action)

    admitted, rejected = screen_action_menu(all_actions, state, cost_fn=cost,
                                            legal_fn=legal_fn, reserve=reserve)
    # Keep the controller's original order, including None when admitted.
    selected = tuple(row.action for row in admitted)
    features = np.stack([by_key[_action_key(action)] for action in selected], axis=0) if selected else np.empty(
        (0, vectors.shape[1]), dtype=np.float32)
    return PublicActionMenu(selected, features, state.public_features(), admitted, rejected)


@dataclass(frozen=True)
class TerminalScore:
    """Hard-budget terminal outcome and finite scalar training utility."""

    strict: bool
    completed_legal: bool
    observed_strict: bool
    finite_cost: bool
    within_time: bool
    within_distance: bool
    time_s: float
    distance_mm: float
    utility: float
    reason: str


def hard_budget_terminal_score(grade: Mapping[str, Any], *, elapsed_s: float,
                               distance_mm: float, budget: BudgetSpec,
                               strict_reward: float = 1.0,
                               failure_reward: float = -1.0,
                               time_penalty: float = 0.0,
                               distance_penalty: float = 0.0) -> TerminalScore:
    """Score a true terminal grade under hard finite time/distance limits.

    ``grade`` is expected to be the frozen v15 ``Controller.grade`` output.
    A missing/nonfinite cost, an incomplete legal route, or an over-budget
    route is never strict.  If ``selected_ids`` is present it is cross-checked
    against ``grade['strict']`` so a malformed terminal record cannot pass.
    """
    if not isinstance(grade, Mapping):
        raise TypeError("grade must be a mapping")
    if not isinstance(budget, BudgetSpec):
        raise TypeError("budget must be a BudgetSpec")
    try:
        time_s, distance = float(elapsed_s), float(distance_mm)
    except (TypeError, ValueError):
        time_s, distance = math.nan, math.nan
    finite = bool(np.isfinite(time_s) and np.isfinite(distance) and time_s >= 0. and distance >= 0.)
    completed = bool(grade.get("completed_legal", False))
    observed = bool(grade.get("strict", False))
    if "selected_ids" in grade:
        ids = np.asarray(grade["selected_ids"])
        observed = observed and ids.ndim == 1 and len(ids) > 0 and bool(np.all(ids == 0))
    within_time = finite and time_s <= budget.time_s + budget.tolerance_s
    within_distance = finite and distance <= budget.distance_mm + budget.tolerance_mm
    strict = bool(finite and completed and observed and within_time and within_distance)
    if strict:
        reason = "strict_within_hard_budget"
    elif not finite:
        reason = "nonfinite_terminal_cost"
    elif not completed:
        reason = "incomplete_legal_route"
    elif not observed:
        reason = "terminal_identity_or_geometry_failure"
    elif not within_time:
        reason = "time_budget_exceeded"
    else:
        reason = "distance_budget_exceeded"
    base = float(strict_reward if strict else failure_reward)
    if finite:
        utility = base - float(time_penalty) * time_s - float(distance_penalty) * distance
    else:
        utility = float("-inf")
    return TerminalScore(strict, completed, observed, finite, within_time, within_distance,
                         time_s, distance, utility, reason)


@dataclass(frozen=True)
class PairedOutcome:
    """One action's terminal outcome from one public prefix/noise tape."""

    history_id: Hashable
    action_id: Hashable
    noise_id: Hashable
    utility: float
    public_features: np.ndarray
    terminal: TerminalScore | None = None

    def __post_init__(self) -> None:
        features = np.asarray(self.public_features, dtype=np.float32)
        if features.ndim != 1 or not np.isfinite(features).all():
            raise ValueError("public_features must be a finite one-dimensional vector")
        if not np.isfinite(float(self.utility)):
            raise ValueError("paired utility must be finite")

    @classmethod
    def from_terminal(cls, history_id: Hashable, action_id: Hashable, noise_id: Hashable,
                      terminal: TerminalScore, public_features: Sequence[float]) -> "PairedOutcome":
        """Build a training row from a hard-budget terminal score."""
        if not isinstance(terminal, TerminalScore):
            raise TypeError("terminal must be a TerminalScore")
        return cls(history_id, action_id, noise_id, terminal.utility,
                   np.asarray(public_features, dtype=np.float32), terminal)


@dataclass(frozen=True)
class AdvantageLabel:
    """Public-history-conditioned paired advantage, not an oracle action label."""

    history_id: Hashable
    action_id: Hashable
    reference_action_id: Hashable
    public_features: np.ndarray
    advantage: float
    dispersion: float
    noise_count: int
    weight: float


def masked_soft_targets(advantages: Sequence[Sequence[float]], *,
                        mask: np.ndarray | None = None, temperature: float = 0.2) -> np.ndarray:
    """Build masked soft action targets while retaining the continue column.

    ``advantages`` includes every public action, including the frozen
    controller's continue/reference action (normally advantage zero).  A
    false mask removes an unavailable action before normalization; an all
    false row is rejected.  This is the explicit masked-soft-target contract
    for an AAWR-style actor smoke, rather than renormalizing over only
    intervention actions.
    """
    values = np.asarray(advantages, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("advantages must be a finite two-dimensional array")
    if not np.isfinite(float(temperature)) or float(temperature) <= 0.:
        raise ValueError("temperature must be positive and finite")
    if mask is None:
        legal = np.ones(values.shape, dtype=bool)
    else:
        legal = np.asarray(mask, dtype=bool)
        if legal.shape != values.shape:
            raise ValueError("mask must have the same shape as advantages")
    if np.any(legal.sum(axis=1) == 0):
        raise ValueError("each row needs at least one legal action")
    logits = np.where(legal, values / float(temperature), -np.inf)
    maxima = np.max(logits, axis=1, keepdims=True)
    weights = np.where(legal, np.exp(logits - maxima), 0.)
    totals = weights.sum(axis=1, keepdims=True)
    if not np.isfinite(totals).all() or np.any(totals <= 0.):
        raise ValueError("masked soft targets could not be normalized")
    return (weights / totals).astype(np.float32)


def aggregate_paired_advantages(rows: Sequence[PairedOutcome], *,
                                reference_action_id: Hashable = "continue",
                                temperature: float = 0.2,
                                expected_action_ids: Mapping[Hashable, Sequence[Hashable]] | None = None,
                                min_noise: int = 1) -> tuple[AdvantageLabel, ...]:
    """Aggregate matched-noise action deltas under each public history.

    Every history/noise pair must contain the reference and the same complete
    public action set.  This prevents a missing hard-budget rollout from
    silently becoming a good label.  The returned softmax weights are formed
    only *after* mean advantages are computed across noise tapes.  The
    reference action is included as an explicit zero-advantage row, so its
    probability remains in the actor normalization.  No terminal truth is
    passed to an actor; ``utility`` is a training-only outcome.
    """
    if not rows:
        return ()
    if not np.isfinite(float(temperature)) or float(temperature) <= 0.:
        raise ValueError("temperature must be positive and finite")
    if int(min_noise) <= 0:
        raise ValueError("min_noise must be positive")
    groups: dict[tuple[Hashable, Hashable], dict[Hashable, PairedOutcome]] = defaultdict(dict)
    history_features: dict[Hashable, np.ndarray] = {}
    for row in rows:
        if not isinstance(row, PairedOutcome):
            raise TypeError("rows must contain PairedOutcome values")
        key = (row.history_id, row.noise_id)
        if row.action_id in groups[key]:
            raise ValueError("duplicate action for one public history/noise pair")
        features = np.asarray(row.public_features, dtype=np.float32)
        prior = history_features.setdefault(row.history_id, features.copy())
        if prior.shape != features.shape or not np.array_equal(prior, features):
            raise ValueError("public features changed across paired noise tapes")
        groups[key][row.action_id] = row

    by_history: dict[Hashable, dict[Hashable, list[float]]] = defaultdict(lambda: defaultdict(list))
    inferred_actions: dict[Hashable, set[Hashable]] = {}
    noise_ids_by_history: dict[Hashable, set[Hashable]] = defaultdict(set)
    for (history_id, _noise_id), actions in groups.items():
        noise_ids_by_history[history_id].add(_noise_id)
        if reference_action_id not in actions:
            raise ValueError("each paired noise tape needs the continue/reference outcome")
        if expected_action_ids is not None and history_id in expected_action_ids:
            expected = set(expected_action_ids[history_id])
        else:
            expected = inferred_actions.setdefault(history_id, set(actions))
        if set(actions) != expected:
            raise ValueError("paired noise tape has an incomplete or changed public action menu")
        reference = actions[reference_action_id].utility
        for action_id, outcome in actions.items():
            if action_id != reference_action_id:
                by_history[history_id][action_id].append(float(outcome.utility - reference))

    labels: list[AdvantageLabel] = []
    for history_id in sorted(noise_ids_by_history, key=repr):
        action_set = set(inferred_actions.get(history_id, ()))
        if expected_action_ids is not None and history_id in expected_action_ids:
            action_set = set(expected_action_ids[history_id])
        action_set.add(reference_action_id)
        for action_id in sorted(action_set, key=repr):
            deltas = (np.zeros(len(noise_ids_by_history[history_id]), dtype=np.float64)
                      if action_id == reference_action_id else
                      np.asarray(by_history[history_id][action_id], dtype=np.float64))
            if len(deltas) < min_noise:
                continue
            labels.append(AdvantageLabel(
                history_id=history_id,
                action_id=action_id,
                reference_action_id=reference_action_id,
                public_features=history_features[history_id].copy(),
                advantage=float(deltas.mean()),
                dispersion=float(deltas.std(ddof=0)),
                noise_count=int(len(deltas)),
                weight=0.0,
            ))
    grouped_labels: dict[Hashable, list[AdvantageLabel]] = defaultdict(list)
    for label in labels:
        grouped_labels[label.history_id].append(label)
    weighted: list[AdvantageLabel] = []
    for history_id in sorted(grouped_labels, key=repr):
        group = grouped_labels[history_id]
        raw = np.exp(np.clip(np.asarray([x.advantage for x in group]) / float(temperature), -60., 60.))
        raw /= max(float(raw.sum()), _EPS)
        weighted.extend(label.__class__(**{**label.__dict__, "weight": float(weight)})
                       for label, weight in zip(group, raw, strict=True))
    return tuple(weighted)


def rank_public_actions(labels: Sequence[AdvantageLabel], history_id: Hashable, candidates: Iterable[Hashable], *,
                        min_advantage: float = -np.inf) -> Hashable | None:
    """Rank already-aggregated training labels for one public menu.

    This is a deterministic label consumer, not an oracle at deployment.  A
    deployment actor must use only public features and learned parameters.
    """
    allowed = set(candidates)
    options = [row for row in labels if row.history_id == history_id and row.action_id in allowed
               and row.advantage >= float(min_advantage)]
    if not options:
        return None
    return min(options, key=lambda row: (-row.advantage, -row.weight, repr(row.action_id))).action_id


def public_budget_history(base_features: Sequence[float], state: BudgetState) -> np.ndarray:
    """Append explicit budget features to a public v15 history embedding."""
    base = np.asarray(base_features, dtype=np.float32)
    if base.ndim != 1 or not np.isfinite(base).all():
        raise ValueError("base_features must be a finite one-dimensional vector")
    return np.concatenate((base, state.public_features())).astype(np.float32, copy=False)


try:  # Torch is optional for readout-only environments.
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - exercised only on minimal installs.
    torch = None
    nn = None
    F = None


if nn is not None:
    class AsymmetricHistoryActorCritic(nn.Module):
        """Disjoint public actor and training-only privileged critic."""

        def __init__(self, public_dim: int, action_dim: int, privileged_dim: int,
                     *, action_feature_dim: int = 0, hidden: int = 64) -> None:
            super().__init__()
            if min(int(public_dim), int(action_dim), int(privileged_dim), int(hidden)) <= 0:
                raise ValueError("network dimensions must be positive")
            if int(action_feature_dim) < 0:
                raise ValueError("action_feature_dim must be nonnegative")
            self.public_dim = int(public_dim)
            self.action_dim = int(action_dim)
            self.privileged_dim = int(privileged_dim)
            self.action_feature_dim = int(action_feature_dim)
            self.actor_history = nn.Sequential(nn.Linear(public_dim, hidden), nn.Tanh())
            self.actor_head = nn.Sequential(nn.Linear(hidden + action_feature_dim, hidden), nn.Tanh(),
                                            nn.Linear(hidden, 1 if action_feature_dim else action_dim))
            self.critic_history = nn.Sequential(nn.Linear(public_dim, hidden), nn.Tanh())
            self.critic_head = nn.Sequential(nn.Linear(hidden + privileged_dim, hidden), nn.Tanh(),
                                             nn.Linear(hidden, 1))

        def actor_logits(self, public_history: "torch.Tensor", action_features: "torch.Tensor | None" = None):
            device = next(self.parameters()).device
            public_history = torch.as_tensor(public_history, dtype=torch.float32, device=device)
            if public_history.ndim != 2 or public_history.shape[1] != self.public_dim:
                raise ValueError("public_history has the wrong shape")
            hidden = self.actor_history(public_history)
            if self.action_feature_dim:
                if action_features is None:
                    raise ValueError("action_features are required")
                action_features = torch.as_tensor(action_features, dtype=hidden.dtype, device=hidden.device)
                if action_features.ndim != 3 or action_features.shape[0] != len(hidden) \
                        or action_features.shape[1] != self.action_dim \
                        or action_features.shape[2] != self.action_feature_dim:
                    raise ValueError("action_features has the wrong shape")
                hidden = hidden[:, None, :].expand(-1, action_features.shape[1], -1)
                hidden = torch.cat((hidden, action_features), dim=-1)
                return self.actor_head(hidden).squeeze(-1)
            return self.actor_head(hidden)

        def critic_value(self, public_history: "torch.Tensor", privileged_state: "torch.Tensor"):
            device = next(self.parameters()).device
            public_history = torch.as_tensor(public_history, dtype=torch.float32, device=device)
            privileged_state = torch.as_tensor(privileged_state, dtype=torch.float32, device=public_history.device)
            if public_history.ndim != 2 or public_history.shape[1] != self.public_dim:
                raise ValueError("public_history has the wrong shape")
            if privileged_state.ndim != 2 or privileged_state.shape != (len(public_history), self.privileged_dim):
                raise ValueError("privileged_state has the wrong shape")
            hidden = self.critic_history(public_history)
            return self.critic_head(torch.cat((hidden, privileged_state), dim=-1)).squeeze(-1)

        def actor_loss(self, public_history, action_features, action_index, weights=None):
            logits = self.actor_logits(public_history, action_features)
            action_index = torch.as_tensor(action_index, dtype=torch.long, device=logits.device)
            if logits.ndim not in (2, 3) or action_index.shape != (len(logits),):
                raise ValueError("action_index has the wrong shape")
            if logits.ndim == 3:
                if logits.shape[1] != self.action_dim:
                    raise ValueError("actor action dimension does not match the public menu")
                loss = F.cross_entropy(logits, action_index, reduction="none")
            else:
                loss = F.cross_entropy(logits, action_index, reduction="none")
            if weights is not None:
                w = torch.as_tensor(weights, dtype=loss.dtype, device=loss.device)
                if w.shape != loss.shape or not torch.isfinite(w).all():
                    raise ValueError("actor weights have the wrong shape")
                loss = loss * w
            return loss.mean()

        def actor_soft_target_loss(self, public_history, action_features, target_probs):
            """Masked soft-target loss; ``target_probs`` must include continue."""
            logits = self.actor_logits(public_history, action_features)
            if logits.ndim != 2:
                raise ValueError("soft-target actor loss requires one logit per public action")
            target_probs = torch.as_tensor(target_probs, dtype=logits.dtype, device=logits.device)
            if target_probs.shape != logits.shape or not torch.isfinite(target_probs).all():
                raise ValueError("target_probs has the wrong shape")
            if torch.any(target_probs < 0.) or not torch.allclose(target_probs.sum(dim=1),
                                                                    torch.ones(len(target_probs), device=logits.device)):
                raise ValueError("target_probs must be nonnegative and normalized across all legal actions")
            return -(target_probs * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

        def critic_loss(self, public_history, privileged_state, target):
            value = self.critic_value(public_history, privileged_state)
            target = torch.as_tensor(target, dtype=value.dtype, device=value.device)
            if target.shape != value.shape or not torch.isfinite(target).all():
                raise ValueError("critic target has the wrong shape")
            return F.smooth_l1_loss(value, target)

        def gradient_separation_check(self, public_history, action_features, action_index,
                                      privileged_state, target) -> dict[str, bool]:
            """Verify critic and actor backward passes do not cross gradients."""
            self.zero_grad(set_to_none=True)
            self.critic_loss(public_history, privileged_state, target).backward()
            critic_only = all(parameter.grad is None or not torch.any(parameter.grad != 0)
                              for parameter in self.actor_parameters())
            self.zero_grad(set_to_none=True)
            self.actor_loss(public_history, action_features, action_index).backward()
            actor_only = all(parameter.grad is None or not torch.any(parameter.grad != 0)
                             for parameter in self.critic_parameters())
            self.zero_grad(set_to_none=True)
            return {"critic_does_not_update_actor": critic_only,
                    "actor_does_not_update_critic": actor_only}

        def actor_parameters(self):
            return tuple(self.actor_history.parameters()) + tuple(self.actor_head.parameters())

        def critic_parameters(self):
            return tuple(self.critic_history.parameters()) + tuple(self.critic_head.parameters())
else:
    class AsymmetricHistoryActorCritic:  # pragma: no cover - simple import-time fallback.
        def __init__(self, *args, **kwargs):
            raise ImportError("AsymmetricHistoryActorCritic requires PyTorch")


__all__ = [
    "BudgetSpec", "ActionCost", "BudgetState", "actual_execution_cost", "planned_action_cost",
    "ScreenedAction", "screen_action_menu", "PublicActionMenu", "screen_v15_menu",
    "TerminalScore", "hard_budget_terminal_score", "PairedOutcome", "AdvantageLabel",
    "aggregate_paired_advantages", "masked_soft_targets", "rank_public_actions", "public_budget_history",
    "AsymmetricHistoryActorCritic",
]

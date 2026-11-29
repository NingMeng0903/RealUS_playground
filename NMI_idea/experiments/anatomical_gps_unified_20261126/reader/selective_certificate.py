"""Selective empirical segment-risk gates for independent calibration.

This module is a small policy layer around the existing exact contributor-set
reader outputs.  A public gate uses only submitted frames, the exact 64-way
identity posterior, and the image-plane covariance.  Calibration then uses
independent truth audits to decide which gate, if any, has an empirical
joint-risk upper bound no larger than the requested value.

The main reusable primitive is :func:`fit_risk_gates`.  It applies an exact
one-sided Clopper--Pearson bound to each finite candidate family member and
Bonferroni-adjusts the confidence level across candidates.  Empty or
underpowered accepted sets fail closed.  This module does not alter the
existing split-conformal certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.stats import beta

from .station_classifier import (
    SegmentRecord,
    _episode_key,
    _identity_nonconformity,
    _visible_roles,
)


PUBLIC_IMAGE_BOUND_MM = 8.0
DEFAULT_MARGIN_THRESHOLDS = (0.05, 0.25, 0.5, 1.0, 2.0, 3.0)
DEFAULT_RADIUS_MULTIPLIERS = (1.0, 1.5, 2.0, 2.5, 3.0)


def _cp_upper(failures: int, trials: int, confidence: float) -> float | None:
    """Exact one-sided binomial upper confidence bound."""
    if trials <= 0:
        return None
    if not 0 <= failures <= trials:
        raise ValueError("failures must lie between zero and trials")
    if failures == trials:
        return 1.0
    return float(beta.ppf(confidence, failures + 1, trials - failures))


@dataclass(frozen=True)
class RiskGateDecision:
    """Result returned by :func:`fit_risk_gates`.

    ``eligible_counts[j]`` is the number of independent calibration rows
    accepted by candidate ``j``.  ``violation_counts[j]`` counts the supplied
    violations among those accepted rows.  ``upper_bounds[j]`` is the
    Bonferroni-adjusted one-sided Clopper--Pearson upper bound, or ``None`` for
    an empty accepted set.  ``passing[j]`` is true only when the bound is at
    most ``alpha`` and the candidate has at least one accepted calibration
    row.  ``selected_index`` is the highest-coverage passing candidate, or
    ``None`` when the procedure fails closed.
    """

    selected_index: int | None
    selected_coverage: int
    selected_coverage_rate: float | None
    selected_violations: int
    selected_trials: int
    selected_upper_bound: float | None
    eligible_counts: tuple[int, ...]
    violation_counts: tuple[int, ...]
    upper_bounds: tuple[float | None, ...]
    passing: tuple[bool, ...]
    alpha: float
    confidence: float
    family_confidence: float
    calibration_samples: int
    reason: str

    @property
    def gate_index(self) -> int | None:
        """Alias for callers that use gate terminology."""
        return self.selected_index

    @property
    def coverage(self) -> int:
        """Selected accepted-row count."""
        return self.selected_coverage

    @property
    def upper_bound(self) -> float | None:
        """Selected gate's adjusted risk bound."""
        return self.selected_upper_bound

    def as_dict(self) -> dict:
        return {
            "selected_index": self.selected_index,
            "selected_coverage": self.selected_coverage,
            "selected_coverage_rate": self.selected_coverage_rate,
            "selected_violations": self.selected_violations,
            "selected_trials": self.selected_trials,
            "selected_upper_bound": self.selected_upper_bound,
            "eligible_counts": list(self.eligible_counts),
            "violation_counts": list(self.violation_counts),
            "upper_bounds": list(self.upper_bounds),
            "passing": list(self.passing),
            "alpha": self.alpha,
            "confidence": self.confidence,
            "family_confidence": self.family_confidence,
            "calibration_samples": self.calibration_samples,
            "reason": self.reason,
        }


def fit_risk_gates(eligible: np.ndarray, violations: np.ndarray, *, alpha: float = 0.20,
                   confidence: float = 0.95) -> RiskGateDecision:
    """Select the highest-coverage candidate with a certified empirical risk.

    Parameters
    ----------
    eligible:
        Boolean array of shape ``(n, k)``.  Row ``i`` is an independent
        calibration segment and column ``j`` is a finite public gate.
    violations:
        Boolean array of the same shape.  A true value is a truth-audit
        violation.  Only ``violations & eligible`` contributes to a candidate
        failure count.  This permits a truth violation signal defined for all
        rows without leaking it into public eligibility.
    alpha:
        Maximum permitted joint segment-risk bound.
    confidence:
        Family confidence before Bonferroni adjustment.  Candidate ``j`` uses
        ``1 - (1-confidence)/k`` as its Clopper--Pearson confidence level.

    Returns
    -------
    RiskGateDecision
        Includes per-candidate counts and bounds, the selected index, and a
        fail-closed reason.  A candidate with no accepted calibration rows is
        never selected, even when it has zero observed violations.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be strictly between zero and one")
    eligible = np.asarray(eligible)
    violations = np.asarray(violations)
    if eligible.ndim != 2 or violations.shape != eligible.shape:
        raise ValueError("eligible and violations must have the same shape (n, k)")
    if eligible.shape[1] == 0:
        raise ValueError("the candidate family must contain at least one gate")
    if eligible.dtype != np.bool_ or violations.dtype != np.bool_:
        raise TypeError("eligible and violations must be boolean arrays")
    n, k = eligible.shape
    if n == 0:
        counts = (0,) * k
        return RiskGateDecision(None, 0, None, 0, 0, None, counts, counts,
                                (None,) * k, (False,) * k, float(alpha), float(confidence),
                                float(confidence), 0, "no independent calibration samples")

    # Bonferroni applies to the family-wide confidence failure probability.
    family_confidence = 1.0 - (1.0 - float(confidence)) / k
    accepted = eligible.sum(axis=0).astype(int)
    failed = (eligible & violations).sum(axis=0).astype(int)
    bounds = tuple(_cp_upper(int(f), int(t), family_confidence) for f, t in zip(failed, accepted, strict=True))
    passing = tuple(bool(t > 0 and bound is not None and bound <= float(alpha))
                    for t, bound in zip(accepted, bounds, strict=True))
    passing_indices = np.flatnonzero(np.asarray(passing, dtype=bool))
    if not len(passing_indices):
        reason = "no candidate has a nonempty accepted calibration set within the risk bound"
        return RiskGateDecision(None, 0, 0.0, 0, 0, None, tuple(accepted.tolist()), tuple(failed.tolist()),
                                bounds, passing, float(alpha), float(confidence), family_confidence,
                                int(n), reason)

    # Coverage is the primary objective.  Lower adjusted risk then smaller
    # index make ties deterministic without using any held-out evidence.
    selected = min(passing_indices.tolist(), key=lambda index: (-int(accepted[index]), bounds[index], index))
    trials = int(accepted[selected])
    return RiskGateDecision(
        int(selected), trials, trials / n, int(failed[selected]), trials, bounds[selected],
        tuple(accepted.tolist()), tuple(failed.tolist()), bounds, passing,
        float(alpha), float(confidence), family_confidence, int(n), "selected highest-coverage passing gate",
    )


@dataclass(frozen=True)
class PublicRiskGate:
    """One public gate in the finite family.

    ``min_exact_margin`` is the minimum exact-set top-two log-odds gap over
    every submitted echo in every frame.  ``radius_multiplier`` multiplies
    the public image covariance major axis and must remain within the fixed
    ``image_bound_mm`` acceptance envelope.
    """

    min_exact_margin: float
    radius_multiplier: float
    image_bound_mm: float = PUBLIC_IMAGE_BOUND_MM

    def __post_init__(self):
        if not np.isfinite(self.min_exact_margin) or self.min_exact_margin < 0.0:
            raise ValueError("min_exact_margin must be finite and nonnegative")
        if not np.isfinite(self.radius_multiplier) or self.radius_multiplier <= 0.0:
            raise ValueError("radius_multiplier must be finite and positive")
        if not np.isfinite(self.image_bound_mm) or self.image_bound_mm <= 0.0:
            raise ValueError("image_bound_mm must be finite and positive")


def default_public_gate_family(*, image_bound_mm: float = PUBLIC_IMAGE_BOUND_MM) -> tuple[PublicRiskGate, ...]:
    """Return the predeclared finite family used by the adapter."""
    return tuple(PublicRiskGate(margin, radius, image_bound_mm)
                 for margin in DEFAULT_MARGIN_THRESHOLDS
                 for radius in DEFAULT_RADIUS_MULTIPLIERS)


def segment_public_features(record: SegmentRecord, *, ellipse_multiplier: float = 1.0) -> tuple[float, float]:
    """Extract public gate features from every frame of a segment.

    Returns ``(minimum_exact_top_two_margin, maximum_image_ellipse_radius)``.
    The exact-set posterior includes all 64 contributor masks, including NULL
    and merged masks.  Empty frames or a missing geometry for a predicted
    lumen produce a fail-closed feature value.  No simulator truth enters
    these features.
    """
    if not isinstance(record, SegmentRecord) or not record.prediction.frames:
        raise ValueError("record must contain a nonempty SegmentPrediction")
    if not np.isfinite(ellipse_multiplier) or ellipse_multiplier <= 0.0:
        raise ValueError("ellipse_multiplier must be finite and positive")
    min_margin = math.inf
    max_radius = 0.0
    saw_lumen = False
    for frame in record.prediction.frames:
        scores = np.asarray(frame.identity_scores, dtype=float)
        if scores.ndim != 2 or scores.shape[1] != 64:
            raise ValueError("identity_scores must have shape (echoes, 64)")
        if not len(scores):
            min_margin = -math.inf
            continue
        for row in scores:
            values = row[np.isfinite(row)]
            if not len(values):
                min_margin = -math.inf
                continue
            ordered = np.sort(values)
            # A top-two margin requires two finite exact-set hypotheses.  A
            # missing second hypothesis is treated as unavailable evidence,
            # rather than as an infinitely confident successful segment.
            margin = -math.inf if len(ordered) < 2 else float(ordered[1] - ordered[0])
            min_margin = min(min_margin, margin)
        row_finite = np.isfinite(scores).any(axis=1)
        if not row_finite.all():
            min_margin = -math.inf
            max_radius = math.inf
            continue
        labels = np.argmin(np.where(np.isfinite(scores), scores, np.inf), axis=1)
        roles = _visible_roles(labels)
        if not len(roles):
            continue
        saw_lumen = True
        valid = np.asarray(frame.valid_geometry, dtype=bool)
        scales = np.asarray(frame.scales_mm, dtype=float)
        if (not valid[roles].all() or not np.isfinite(scales[roles]).all()
                or (scales[roles] <= 0.0).any()):
            max_radius = math.inf
            continue
        max_radius = max(max_radius, float(ellipse_multiplier * np.max(scales[roles])))
    if not saw_lumen:
        max_radius = math.inf
    return float(min_margin), float(max_radius)


def public_gate_arrays(records: Sequence[SegmentRecord], gates: Sequence[PublicRiskGate], *,
                      identity_correct: np.ndarray | None = None,
                      world_strict_ok: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build public eligibility and independent truth-violation matrices.

    ``identity_correct`` and ``world_strict_ok`` are optional independent
    runner audits with one value per segment. If both are omitted, every
    eligible row is conservatively marked as a violation.
    """
    records = tuple(records)
    gates = tuple(gates)
    if not records:
        raise ValueError("records must be nonempty")
    if not gates:
        raise ValueError("gates must be nonempty")
    keys = {_episode_key(record.source_id, record.episode_id) for record in records}
    if len(keys) != len(records):
        raise ValueError("records must have unique source and episode IDs")
    if identity_correct is None:
        identity = None
    else:
        identity = np.asarray(identity_correct, dtype=bool)
        if identity.shape != (len(records),):
            raise ValueError("identity_correct must have one value per record")
    if world_strict_ok is None:
        world = None
    else:
        world = np.asarray(world_strict_ok, dtype=bool)
        if world.shape != (len(records),):
            raise ValueError("world_strict_ok must have one value per record")
    features = np.asarray([segment_public_features(record) for record in records], dtype=float)
    eligible = np.zeros((len(records), len(gates)), dtype=bool)
    for index, gate in enumerate(gates):
        margin_ok = features[:, 0] >= gate.min_exact_margin
        radius_ok = features[:, 1] * gate.radius_multiplier <= gate.image_bound_mm
        eligible[:, index] = margin_ok & radius_ok
    if identity is None and world is None:
        # Missing truth audits are unknown, so every accepted row is treated
        # as a violation.  This preserves fail-closed behaviour instead of
        # turning an absent audit into an assumption of zero risk.
        violations = eligible.copy()
    else:
        if identity is None or world is None:
            raise ValueError("identity_correct and world_strict_ok must be supplied together")
        violations = np.broadcast_to((~identity | ~world)[:, None], eligible.shape).copy()
    return eligible, violations


@dataclass(frozen=True)
class SelectiveSegmentRiskCertifier:
    """Selected public gate plus its independent empirical risk decision."""

    gates: tuple[PublicRiskGate, ...]
    decision: RiskGateDecision

    @property
    def selected_gate(self) -> PublicRiskGate | None:
        return None if self.decision.selected_index is None else self.gates[self.decision.selected_index]

    def eligible(self, record: SegmentRecord) -> bool:
        gate = self.selected_gate
        if gate is None:
            return False
        margin, radius = segment_public_features(record)
        return margin >= gate.min_exact_margin and radius * gate.radius_multiplier <= gate.image_bound_mm

    def audit(self, record: SegmentRecord, *, identity_correct: bool, world_strict_ok: bool) -> dict:
        """Evaluate one independent row with a separately supplied truth audit."""
        accepted = self.eligible(record)
        violation = bool((not identity_correct) or (not world_strict_ok))
        return {"eligible": accepted, "violation": accepted and violation,
                "identity_correct": bool(identity_correct), "world_strict_ok": bool(world_strict_ok)}


def fit_selective_certifier(records: Sequence[SegmentRecord], gates: Sequence[PublicRiskGate], *,
                            identity_correct: np.ndarray, world_strict_ok: np.ndarray,
                            alpha: float = 0.20, confidence: float = 0.95) -> SelectiveSegmentRiskCertifier:
    """Fit the finite public gate family from independent train-source audits."""
    gates = tuple(gates)
    eligible, violations = public_gate_arrays(records, gates, identity_correct=identity_correct,
                                              world_strict_ok=world_strict_ok)
    return SelectiveSegmentRiskCertifier(gates, fit_risk_gates(eligible, violations,
                                                                alpha=alpha, confidence=confidence))


__all__ = [
    "PUBLIC_IMAGE_BOUND_MM", "DEFAULT_MARGIN_THRESHOLDS", "DEFAULT_RADIUS_MULTIPLIERS",
    "RiskGateDecision", "fit_risk_gates", "PublicRiskGate", "default_public_gate_family",
    "segment_public_features", "public_gate_arrays", "SelectiveSegmentRiskCertifier",
    "fit_selective_certifier",
]

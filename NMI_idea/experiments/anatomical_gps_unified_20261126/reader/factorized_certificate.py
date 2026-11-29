"""Factorized whole-segment conformal certification for Step 3R.

The frozen reader certificate combines identity and geometry into one maximum
score.  This optional certificate keeps two independently calibrated channels
instead.  The identity channel is the maximum exact contributor-set
``log(p_MAP / p_set)`` over a segment.  The geometry channel is the maximum
standardized image-ellipse radius over the roles represented by the rendered
echoes.  Both channels are calibrated on the same pooled training-source
segments, with separate ten-percent rank budgets.

This module is deliberately independent of the frozen checkpoint schema.  It
does not change the reader, the renderer, or the existing verifier.  The
calibration guarantee is only for exchangeable training-source segments and
is not conditional on a segment being accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from sim.anatomy_assets import AnatomySplit

from .station_classifier import (
    ECHO_IDENTITIES,
    FramePredictiveSet,
    SegmentPredictiveSet,
    SegmentPrediction,
    SegmentRecord,
    _authority,
    _episode_key,
    _identity_nonconformity,
    _rank_violation_bound,
    _risk,
    _training_episodes,
    _visible_roles,
    conformal_rank_cutoff,
)


IDENTITY_ALPHA = 0.10
GEOMETRY_ALPHA = 0.10


def _finite_positive_tolerance(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("tolerance_mm must be finite and positive")
    return value


def _checked_identity_score(frame, identities: np.ndarray) -> float:
    """Return the worst exact contributor-set score for one frame."""
    scores = np.asarray(frame.identity_scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(ECHO_IDENTITIES):
        raise ValueError("identity_scores must have shape (echoes, 64)")
    if len(identities) != len(scores):
        raise ValueError("prediction and truth echo counts differ")
    if len(identities) == 0:
        return 0.0
    labels = np.asarray(identities)
    if not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any() or (labels >= len(ECHO_IDENTITIES)).any():
        raise ValueError("truth identities must be exact contributor masks in [0, 64)")
    values = _identity_nonconformity(frame, nominal=False)[np.arange(len(labels)), labels]
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return math.inf
    return float(values.max(initial=0.0))


def _frame_geometry_score(frame, truth_identities: np.ndarray, truth_centers: np.ndarray) -> tuple[float, bool]:
    """Return max standardized radius and whether this frame has a lumen.

    This follows the frozen verifier's geometry score.  Rendered truth centers
    must be finite.  Roles whose predicted geometry is unavailable contribute
    no radius to calibration and remain an unrestricted plane in the
    predictive set.  The public verifier rejects such a role if its predicted
    identity uses it.
    """
    roles = _visible_roles(np.asarray(truth_identities, dtype=np.intp))
    if len(roles) == 0:
        return 0.0, False

    centers = np.asarray(truth_centers, dtype=float)
    if centers.shape != (len(frame.valid_geometry), 2):
        raise ValueError("truth centers must have shape (roles, 2)")
    valid = np.asarray(frame.valid_geometry, dtype=bool)
    axes = np.asarray(frame.axes, dtype=float)
    scales = np.asarray(frame.scales_mm, dtype=float)
    predicted = np.asarray(frame.centers_mm, dtype=float)
    # ``valid_geometry`` is six roles in the current reader.  Keep this check
    # descriptive while allowing a future reader to expose another role count
    # as long as all geometry arrays agree.
    if (valid.ndim != 1 or axes.shape != (len(valid), 2, 2)
            or scales.shape != (len(valid), 2) or predicted.shape != (len(valid), 2)):
        raise ValueError("frame geometry arrays have inconsistent shapes")
    if not np.isfinite(centers[roles]).all():
        raise ValueError("observed lumen has no finite supervised center")
    role_valid = valid[roles]
    role_valid &= np.isfinite(predicted[roles]).all(axis=1)
    role_valid &= np.isfinite(axes[roles]).all(axis=(1, 2))
    role_valid &= np.isfinite(scales[roles]).all(axis=1)
    role_valid &= (scales[roles] > 0.0).all(axis=1)
    usable = roles[role_valid]
    if not len(usable):
        return 0.0, True
    delta = centers[usable] - predicted[usable]
    standardized = np.einsum("ni,nij->nj", delta, axes[usable]) / scales[usable]
    if not np.isfinite(standardized).all():
        return 0.0, True
    return float(np.hypot(standardized[:, 0], standardized[:, 1]).max(initial=0.0)), True


def _record_scores(record: SegmentRecord) -> dict[str, Any]:
    if not isinstance(record, SegmentRecord):
        raise TypeError("scores require a SegmentRecord")
    if len(record.prediction.frames) != len(record.truth) or not record.prediction.frames:
        raise ValueError("segment prediction and truth must have the same nonzero frame count")
    identity = 0.0
    geometry = 0.0
    has_lumen = False
    for frame, truth in zip(record.prediction.frames, record.truth, strict=True):
        identity = max(identity, _checked_identity_score(frame, truth.identities))
        frame_geometry, frame_has_lumen = _frame_geometry_score(frame, truth.identities, truth.centers_mm)
        geometry = max(geometry, frame_geometry)
        has_lumen |= frame_has_lumen
    return {
        "identity": float(identity),
        "geometry": float(geometry),
        "has_lumen": bool(has_lumen),
        "identity_finite": bool(np.isfinite(identity)),
        "geometry_finite": bool(np.isfinite(geometry)),
    }


@dataclass(frozen=True)
class FactorizedSegmentCertifier:
    """Frozen two-channel certificate fitted on independent train segments."""

    identity_cutoff: float
    geometry_cutoff: float
    tolerance_mm: float
    identity_alpha: float
    geometry_alpha: float
    identity_rank: int
    geometry_rank: int
    calibration_segments: int
    _authority: tuple | None
    _calibration_episodes: frozenset[str]

    def __post_init__(self):
        _finite_positive_tolerance(self.tolerance_mm)
        for value, name in ((self.identity_alpha, "identity_alpha"), (self.geometry_alpha, "geometry_alpha")):
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"{name} must be strictly between zero and one")
        if self.calibration_segments <= 0:
            raise ValueError("calibration_segments must be positive")
        if self.identity_rank <= 0 or self.geometry_rank <= 0:
            raise ValueError("conformal ranks must be positive")

    @property
    def cutoff(self) -> float:
        """Compatibility summary of the stricter channel cutoff."""
        return float(max(self.identity_cutoff, self.geometry_cutoff))

    @property
    def alpha(self) -> float:
        """Total channel budget used by this certificate."""
        return float(self.identity_alpha + self.geometry_alpha)

    def scores(self, record: SegmentRecord) -> dict[str, Any]:
        """Return the two whole-segment nonconformity scores."""
        return _record_scores(record)

    def predict_set(self, prediction: SegmentPrediction) -> SegmentPredictiveSet:
        if not isinstance(prediction, SegmentPrediction) or not prediction.frames:
            raise ValueError("prediction must contain at least one frame")
        identity_unbounded = math.isinf(self.identity_cutoff)
        geometry_unbounded = math.isinf(self.geometry_cutoff)
        unbounded = identity_unbounded or geometry_unbounded
        frames = []
        for frame in prediction.frames:
            identity_scores = _identity_nonconformity(frame, nominal=False)
            candidates = identity_scores <= self.identity_cutoff
            scales = np.asarray(frame.scales_mm, dtype=float)
            valid = np.asarray(frame.valid_geometry, dtype=bool)
            radii = np.full_like(scales, np.inf, dtype=float)
            finite = valid[:, None] & np.isfinite(scales) & (scales >= 0.0)
            radii[finite] = self.geometry_cutoff * scales[finite]
            frames.append(FramePredictiveSet(
                np.asarray(candidates, dtype=bool),
                np.asarray(frame.centers_mm, dtype=float),
                np.asarray(frame.axes, dtype=float),
                radii,
                valid,
            ))
        return SegmentPredictiveSet(tuple(frames), bool(unbounded))

    def verify(self, predicted_set: SegmentPredictiveSet) -> bool:
        """Check only the public predictive set, with no simulator truth."""
        if not isinstance(predicted_set, SegmentPredictiveSet) or predicted_set.unbounded:
            return False
        has_lumen = False
        for frame in predicted_set.frames:
            possible = np.asarray(frame.echo_candidates, dtype=bool)
            if possible.ndim != 2 or possible.shape[1] != len(ECHO_IDENTITIES):
                raise ValueError("echo_candidates must have shape (echoes, 64)")
            if np.any(possible.sum(axis=1) != 1):
                return False
            masks = possible.argmax(axis=1)
            roles = _visible_roles(masks)
            if len(roles):
                has_lumen = True
                valid = np.asarray(frame.valid_geometry, dtype=bool)
                radii = np.asarray(frame.ellipse_radii_mm, dtype=float)
                if (not valid[roles].all() or not np.isfinite(radii[roles]).all()
                        or np.any(radii[roles] > self.tolerance_mm)):
                    return False
        return has_lumen

    def _check_audit_records(self, records) -> tuple[SegmentRecord, ...]:
        records = tuple(records)
        keys = {_episode_key(record.source_id, record.episode_id) for record in records}
        if len(keys) != len(records) or keys & self._calibration_episodes:
            raise ValueError("audit units must be unique and independent of calibration units")
        if self._authority is not None:
            train = set(self._authority[0])
            if any(record.source_id not in train for record in records):
                raise ValueError("factorized certificate audit accepts only its training-source authority")
        return records

    def outcomes(self, records) -> np.ndarray:
        """Return columns ``miscovered``, ``false_certified``, ``certified``."""
        records = self._check_audit_records(records)
        outcomes = np.zeros((len(records), 3), dtype=bool)
        for index, record in enumerate(records):
            scores = self.scores(record)
            miscovered = (scores["identity"] > self.identity_cutoff
                          or scores["geometry"] > self.geometry_cutoff)
            predicted = self.predict_set(record.prediction)
            certified = self.verify(predicted)
            false_certified = False
            if certified:
                for frame, truth in zip(predicted.frames, record.truth, strict=True):
                    labels = np.asarray(truth.identities, dtype=np.intp)
                    if len(labels) != len(frame.echo_candidates):
                        raise ValueError("prediction and truth echo counts differ")
                    if not frame.echo_candidates[np.arange(len(labels)), labels].all():
                        false_certified = True
                        break
                    roles = _visible_roles(labels)
                    if len(roles):
                        centers = np.asarray(truth.centers_mm, dtype=float)
                        predicted_centers = np.asarray(frame.centers_mm, dtype=float)
                        if (not np.isfinite(centers[roles]).all() or not np.isfinite(predicted_centers[roles]).all()
                                or np.any(np.linalg.norm(centers[roles] - predicted_centers[roles], axis=-1)
                                          > self.tolerance_mm)):
                            false_certified = True
                            break
            outcomes[index] = bool(miscovered), bool(false_certified), bool(certified)
        return outcomes

    def audit(self, records) -> dict[str, Any]:
        """Audit independent tapes and report channel-specific risk counts."""
        records = self._check_audit_records(records)
        outcomes = self.outcomes(records)
        scores = [self.scores(record) for record in records]
        id_failures = sum(score["identity"] > self.identity_cutoff for score in scores)
        geo_failures = sum(score["geometry"] > self.geometry_cutoff for score in scores)
        accepted = int(outcomes[:, 2].sum())
        false_certified = int(outcomes[:, 1].sum())
        n = len(records)
        return {
            "identity": {
                "alpha": self.identity_alpha,
                "cutoff": None if math.isinf(self.identity_cutoff) else self.identity_cutoff,
                "cutoff_unbounded": math.isinf(self.identity_cutoff),
                "rank": self.identity_rank,
                "calibration_segments": self.calibration_segments,
                "rank_violation_bound": _rank_violation_bound(self.calibration_segments, self.identity_rank),
                "miscoverage": _risk(id_failures, n, .95),
            },
            "geometry": {
                "alpha": self.geometry_alpha,
                "cutoff": None if math.isinf(self.geometry_cutoff) else self.geometry_cutoff,
                "cutoff_unbounded": math.isinf(self.geometry_cutoff),
                "rank": self.geometry_rank,
                "calibration_segments": self.calibration_segments,
                "rank_violation_bound": _rank_violation_bound(self.calibration_segments, self.geometry_rank),
                "miscoverage": _risk(geo_failures, n, .95),
            },
            "cutoff": None if math.isinf(self.cutoff) else self.cutoff,
            "cutoff_unbounded": math.isinf(self.identity_cutoff) or math.isinf(self.geometry_cutoff),
            "identity_alpha": self.identity_alpha,
            "geometry_alpha": self.geometry_alpha,
            "tolerance_mm": self.tolerance_mm,
            "audit_segments": n,
            "certified_segments": accepted,
            "acceptance_rate": accepted / n if n else None,
            "miscoverage": _risk(int(outcomes[:, 0].sum()), n, .95),
            "false_certification": _risk(false_certified, n, .95),
            "conditional_failure": _risk(false_certified, accepted, .95),
            "audit_unit": "independent scan segment, not independent anatomy",
            "certification_scope": "exact contributor identities and image geometry of rendered echoes, not target capture",
            "rank_coverage_scope": "pooled exchangeable training-source segments, not conditional on acceptance or held-out shift",
        }


def fit_factorized_certifier(records, split: AnatomySplit, *, tolerance_mm: float,
                             scorer=None) -> FactorizedSegmentCertifier:
    """Fit independent identity and geometry conformal cutoffs.

    Calibration records must be disjoint training-source segments.  If a
    scorer is supplied, its source authority and fitted episode IDs are also
    checked to prevent fitting a certificate on the scorer's fit partition.
    """
    records = tuple(records)
    if not records:
        raise ValueError("factorized conformal calibration requires at least one segment")
    tolerance_mm = _finite_positive_tolerance(tolerance_mm)
    authority = _authority(split)
    episodes = _training_episodes(records, authority[0])
    if len(episodes) != len(records):
        raise ValueError("calibration records must be distinct segments")
    if scorer is not None:
        scorer_authority = getattr(scorer, "_authority", None)
        scorer_episodes = getattr(scorer, "_fitted_episodes", frozenset())
        if scorer_authority != authority or episodes & set(scorer_episodes):
            raise ValueError("factorized calibration overlaps scorer authority or fit episodes")
    scores = [_record_scores(record) for record in records]
    identity_rank, identity_cutoff = conformal_rank_cutoff(
        (score["identity"] for score in scores), alpha=IDENTITY_ALPHA)
    geometry_rank, geometry_cutoff = conformal_rank_cutoff(
        (score["geometry"] for score in scores), alpha=GEOMETRY_ALPHA)
    return FactorizedSegmentCertifier(
        identity_cutoff=float(identity_cutoff), geometry_cutoff=float(geometry_cutoff),
        tolerance_mm=tolerance_mm, identity_alpha=IDENTITY_ALPHA, geometry_alpha=GEOMETRY_ALPHA,
        identity_rank=identity_rank, geometry_rank=geometry_rank,
        calibration_segments=len(records), _authority=authority,
        _calibration_episodes=frozenset(episodes),
    )


__all__ = [
    "IDENTITY_ALPHA", "GEOMETRY_ALPHA", "FactorizedSegmentCertifier",
    "fit_factorized_certifier",
]

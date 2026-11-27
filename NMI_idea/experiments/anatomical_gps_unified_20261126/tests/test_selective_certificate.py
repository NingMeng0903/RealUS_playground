import numpy as np

from reader.selective_certificate import fit_risk_gates


def test_risk_gate_fails_closed_on_empty_or_underpowered_calibration():
    eligible = np.zeros((2, 2), dtype=bool)
    eligible[:, 0] = True
    decision = fit_risk_gates(eligible, np.zeros_like(eligible))
    assert decision.selected_index is None
    assert decision.upper_bounds[0] is not None
    assert decision.upper_bounds[0] > .20
    assert decision.upper_bounds[1] is None


def test_risk_gate_applies_family_adjustment_and_selects_coverage():
    eligible = np.ones((100, 2), dtype=bool)
    violations = np.zeros_like(eligible)
    violations[:15, 1] = True
    decision = fit_risk_gates(eligible, violations)
    assert decision.selected_index == 0
    assert decision.passing == (True, False)
    assert decision.selected_coverage == 100
    assert decision.violation_counts == (0, 15)


def test_missing_truth_is_not_zero_risk():
    eligible = np.ones((100, 1), dtype=bool)
    unknown = np.ones_like(eligible)
    decision = fit_risk_gates(eligible, unknown)
    assert decision.selected_index is None
    assert decision.upper_bounds == (1.0,)

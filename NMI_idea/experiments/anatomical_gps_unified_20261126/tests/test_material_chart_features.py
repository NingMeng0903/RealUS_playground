import numpy as np
from numpy.testing import assert_allclose

from reader.cutoff_reassociation import CutoffFrame, _continuous_material_encode
from sim.material_chart import RightLegMaterialChart


def _proximal_supported_address(chart):
    for h in np.linspace(-560.0, -500.0, 25):
        theta = np.linspace(-np.pi, np.pi, 144, endpoint=False)
        supported = chart.corridor_supported(theta, np.full_like(theta, h))
        if supported.any():
            return np.array([theta[np.flatnonzero(supported)[0]], h, .5])
    raise AssertionError("no supported proximal material-chart ray")


def test_continuous_material_chart_roundtrip_and_domain_mask():
    chart = RightLegMaterialChart()
    address = _proximal_supported_address(chart)
    point = chart.xi_to_world(address)
    labels, jacobian, valid = _continuous_material_encode(point[None], chart)
    assert valid.tolist() == [True]
    delta = labels[0] - address
    delta[0] = (delta[0] + np.pi) % (2. * np.pi) - np.pi
    assert_allclose(delta, 0., atol=1.e-9)
    assert np.isfinite(jacobian[0]).all()

    outside = np.array([[point[0], chart.h_bounds_mm[1] + 1., point[2]],
                        [np.nan, point[1], point[2]]])
    _, axes, supported = _continuous_material_encode(outside, chart)
    assert not supported.any()
    assert np.isnan(axes).all()


def test_material_mode_selects_pairwise_hybrid_source():
    shape = (1, 6)
    zeros = np.zeros((*shape, 3))
    cov = np.zeros((*shape, 3, 3))
    harmonic_valid = np.zeros(shape, dtype=bool)
    material_valid = np.zeros(shape, dtype=bool)
    material_valid[0, 0] = True
    material = zeros.copy()
    material[0, 0] = [1.0, 2.0, 3.0]
    frame = CutoffFrame(None, zeros, cov, zeros.copy(), cov.copy(),
                        np.ones(shape, dtype=bool), harmonic_valid,
                        material, cov.copy(), material_valid,
                        np.zeros(shape, dtype=bool))
    features = frame.features('material_raw')
    assert_allclose(features[0, 0, :3], material[0, 0])
    assert_allclose(features[0, 1, :3], 0.)

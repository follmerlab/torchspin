"""Tests for multi-start esfit (FitOptions.n_starts) and FitResult.alternatives."""

import warnings

import numpy as np
import pytest

from torchspin import esfit, FitOptions, FitResult
from torchspin.esfit import _cluster_endpoints, _sobol_starts

X = np.linspace(-5, 5, 201)
_NOISE = 0.01 * np.random.default_rng(0).standard_normal(X.size)


def gauss(x, c, w):
    return np.exp(-0.5 * ((x - c) / w) ** 2)


def line_model(p):
    return gauss(X, p[0], p[1])


def double_well_model(p):
    """Depends on p[0] only through p[0]**2: +p and -p fit equally well."""
    return gauss(X, p[0] ** 2, p[1])


DATA = 3.0 * line_model([0.5, 1.2]) + _NOISE
DW_DATA = 3.0 * double_well_model([1.0, 1.2]) + _NOISE

_FIELDS = ('pfit', 'pstd', 'cov', 'rmsd', 'fit', 'residuals', 'n_evaluations', 'n_iterations', 'message')


def _same(a, b):
    if isinstance(a, (str, int)):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


@pytest.mark.parametrize('method', ['simplex', 'levmar', 'trf', 'lbfgsb', 'powell'])
def test_one_start_is_bit_identical(method):
    kw = dict(method=method, seed=3, max_iter=300)
    a = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(**kw))
    b = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(n_starts=1, **kw))
    for name in _FIELDS:
        assert _same(getattr(a, name), getattr(b, name)), name
    assert a.alternatives is None and b.alternatives is None


@pytest.mark.parametrize('method', ['levmar', 'simplex', 'trf'])
def test_double_well_reports_both_minima(method):
    res = esfit(DW_DATA, double_well_model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0],
                options=FitOptions(method=method, n_starts=8, seed=0, max_iter=1000))
    assert abs(abs(res.pfit[0]) - 1.0) < 1e-2
    assert res.pstd is not None
    mirror = [a for a in res.alternatives if abs(a['pfit'][0] + res.pfit[0]) < 2e-2]
    assert len(mirror) == 1, res.alternatives
    alt = mirror[0]
    np.testing.assert_allclose(alt['pfit'][1], res.pfit[1], rtol=1e-2)
    assert alt['rmsd'] >= res.rmsd * (1 - 1e-12)
    assert abs(alt['delta_chi2']) < 1e-2          # same depth within optimizer tolerance
    assert alt['delta_ssr'] >= -1e-12
    assert alt['n_hits'] >= 1
    assert sorted(a['rmsd'] for a in res.alternatives) == [a['rmsd'] for a in res.alternatives]
    # every start is accounted for
    assert sum(a['n_hits'] for a in res.alternatives) < 8
    assert 'multi-start: 8 starts' in res.message


def test_start_zero_is_p0_and_single_minimum_has_no_alternatives():
    res = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5],
                options=FitOptions(method='levmar', n_starts=4, seed=0))
    np.testing.assert_allclose(res.pfit, [0.5, 1.2], atol=5e-3)
    assert res.alternatives == []
    np.testing.assert_array_equal(res.p_start, [0.0, 1.0])
    assert 'distinct minima' in res.message and '4 hit(s)' in res.message


def test_deterministic_with_seed():
    opt = FitOptions(method='levmar', n_starts=6, seed=11)
    a = esfit(DW_DATA, double_well_model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0], options=opt)
    b = esfit(DW_DATA, double_well_model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0], options=opt)
    np.testing.assert_array_equal(a.pfit, b.pfit)
    assert len(a.alternatives) == len(b.alternatives)
    for x, y in zip(a.alternatives, b.alternatives):
        np.testing.assert_array_equal(x['pfit'], y['pfit'])
        assert x['rmsd'] == y['rmsd'] and x['n_hits'] == y['n_hits']


def test_sobol_starts_seeded_and_within_bounds():
    lb, ub = np.array([-1.0, 0.1]), np.array([2.0, 0.2])
    s1 = _sobol_starts(lb, ub, 5, seed=4)
    assert s1.shape == (5, 2) and np.all(s1 > lb) and np.all(s1 < ub)
    np.testing.assert_array_equal(s1, _sobol_starts(lb, ub, 5, seed=4))
    assert not np.array_equal(s1, _sobol_starts(lb, ub, 5, seed=5))


def test_cluster_endpoints_tolerance():
    lb, ub = np.zeros(2), np.ones(2)
    X = np.array([[0.5, 0.5], [0.501, 0.5], [0.9, 0.5], [0.5, 0.5002]])
    F = np.array([1.0, 0.9, 2.0, 1.1])
    cl = _cluster_endpoints(X, F, lb, ub, tol=1e-2)
    assert cl == [(1, [1, 0, 3]), (2, [2])]
    cl = _cluster_endpoints(X, F, lb, ub, tol=1e-3)     # 0.002 apart in [-1, 1] units
    assert [c[0] for c in cl] == [1, 0, 2]


def test_works_with_transforms():
    # the width is positive and spans a factor 4: fit it in log coordinates
    res = esfit(DW_DATA, double_well_model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0],
                options=FitOptions(method='levmar', n_starts=8, seed=0, transforms={'p1': 'log'}))
    assert abs(abs(res.pfit[0]) - 1.0) < 1e-2
    np.testing.assert_allclose(res.pfit[1], 1.2, rtol=1e-2)   # physical units
    mirror = [a for a in res.alternatives if abs(a['pfit'][0] + res.pfit[0]) < 2e-2]
    assert len(mirror) == 1
    np.testing.assert_allclose(mirror[0]['pfit'][1], 1.2, rtol=1e-2)  # physical, not log10
    assert abs(mirror[0]['delta_chi2']) < 1e-2


def test_global_fit_with_multistart():
    data = [DW_DATA, 2.0 * double_well_model([1.0, 1.2])[::2]]
    model = lambda p: [double_well_model(p), double_well_model(p)[::2]]
    res = esfit(data, model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0],
                options=FitOptions(method='levmar', n_starts=6, seed=0))
    assert abs(abs(res.pfit[0]) - 1.0) < 1e-2
    assert any(abs(a['pfit'][0] + res.pfit[0]) < 2e-2 for a in res.alternatives)
    assert len(res.rmsd_blocks) == 2


def test_infinite_bounds_raise():
    with pytest.raises(ValueError, match='finite bounds'):
        esfit(DATA, line_model, [0.0, 1.0], lb=[-np.inf, 0.5], ub=[np.inf, 2.0],
              options=FitOptions(method='lbfgsb', n_starts=3))


def test_bad_n_starts_raises():
    with pytest.raises(ValueError, match='n_starts'):
        esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(n_starts=0))


def test_population_method_warns():
    with pytest.warns(UserWarning, match='population method'):
        esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5],
              options=FitOptions(method='grid', grid_points=4, n_starts=2, seed=0))


def test_alternatives_round_trip(tmp_path):
    res = esfit(DW_DATA, double_well_model, [0.6, 1.0], lb=[-2.0, 0.5], ub=[2.0, 2.0],
                options=FitOptions(method='levmar', n_starts=6, seed=0))
    path = tmp_path / 'fit.json'
    res.save(path)
    back = FitResult.load(path)
    assert len(back.alternatives) == len(res.alternatives)
    for x, y in zip(back.alternatives, res.alternatives):
        np.testing.assert_array_equal(x['pfit'], y['pfit'])
        assert x['rmsd'] == y['rmsd'] and x['delta_chi2'] == y['delta_chi2']

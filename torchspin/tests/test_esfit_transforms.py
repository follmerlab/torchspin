"""Tests for FitOptions.transforms (optimizer coordinates u = f(p)) in esfit."""

import warnings

import numpy as np
import pytest

from torchspin import Options, esfit, FitOptions, SpinSystem, Experiment, garlic
from torchspin import Options, _fit_transforms as ft

# cheap models ---------------------------------------------------------------
X = np.linspace(-5, 5, 101)
_RNG = np.random.default_rng(0)


def gauss_model(p):
    return np.exp(-0.5 * ((X - p[0]) / p[1]) ** 2) + 0.1 * p[2] * X


GAUSS_DATA = 2.0 * gauss_model([0.3, 1.1, 0.5]) + 0.01 * _RNG.standard_normal(X.size)

T = np.logspace(-3, 3, 120)


def decay_model(p):
    return np.exp(-T / p[0])


DECAY_DATA = 2.0 * np.exp(-T / 50.0) + 0.01 * np.random.default_rng(1).standard_normal(T.size)

_FAST = dict(seed=1, max_iter=200, grid_points=5, mc_samples=50, ga_population=12, swarm_size=8)
_FIELDS = ('pfit', 'p_start', 'pstd', 'ci95', 'cov', 'corr', 'rmsd', 'fit', 'residuals', 'n_evaluations')


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


# identity ---------------------------------------------------------------------
@pytest.mark.parametrize('method', ['simplex', 'levmar', 'trf', 'lbfgsb', 'powell',
                                    'swarm', 'genetic', 'montecarlo', 'grid', 'global'])
def test_linear_transforms_bit_identical(method):
    """All-'linear' transforms go through the transformed handler and must not
    change a single bit; None and {} skip it entirely."""
    kw = dict(p0=[0.0, 1.0, 0.4], lb=[-1, 0.5, 0.4], ub=[1, 2, 0.6])
    ref = esfit(GAUSS_DATA, gauss_model, options=FitOptions(method=method, **_FAST), **kw)
    for tf in ({}, {'p0': 'linear', 'p1': 'linear', 'p2': 'linear'}):
        r = esfit(GAUSS_DATA, gauss_model, options=FitOptions(method=method, transforms=tf, **_FAST), **kw)
        for f in _FIELDS:
            assert _same(getattr(ref, f), getattr(r, f)), (method, tf, f)
    assert ref.transforms is None


# transform maps -----------------------------------------------------------------
@pytest.mark.parametrize('kind', ['linear', 'log', 'softplus'])
def test_maps_inverse_and_derivative(kind):
    p = np.array([1e-3, 0.3, 2.0, 40.0, 800.0])
    kinds = [kind] * p.size
    u = ft.forward(kinds, p)
    np.testing.assert_allclose(ft.inverse(kinds, u), p, rtol=1e-12)
    h = 1e-6
    fd = (ft.inverse(kinds, u + h) - ft.inverse(kinds, u - h)) / (2 * h)
    np.testing.assert_allclose(ft.dp_du(kinds, p), fd, rtol=1e-6)


def test_log_matches_ml_paramspec_semantics():
    import torch
    from torchspin.ml import ParamSpec
    spec = ParamSpec({'tcorr': [(1e-3, 1e3)]}, transforms={'tcorr': 'log'})
    v = torch.tensor(37.0, dtype=torch.float64)
    assert float(spec._fwd('tcorr', v)) == pytest.approx(float(ft.forward(['log'], [37.0])[0]), rel=1e-15)
    spec = ParamSpec({'lw': [(0.1, 3)]}, transforms={'lw': 'softplus'})
    assert float(spec._fwd('lw', v)) == pytest.approx(float(ft.forward(['softplus'], [37.0])[0]), rel=1e-12)


# convergence and uncertainties ------------------------------------------------------
@pytest.mark.parametrize('method', ['levmar', 'simplex', 'trf'])
def test_log_transform_converges_over_decades(method):
    """T = 50 from a start at 0.05 with bounds over six decades."""
    r = esfit(DECAY_DATA, decay_model, [0.05], lb=[1e-3], ub=[1e3],
              options=FitOptions(method=method, transforms={'p0': 'log'}))
    assert r.pfit[0] == pytest.approx(50.0, rel=0.01)
    assert r.p_start[0] == pytest.approx(0.05)
    assert r.transforms == {'p0': 'log'}
    # ci95 is the log-normal interval: asymmetric, contains pfit
    lo, hi = r.ci95[0]
    assert lo < r.pfit[0] < hi
    assert np.log10(r.pfit[0]) - np.log10(lo) == pytest.approx(np.log10(hi) - np.log10(r.pfit[0]), rel=1e-9)


def test_delta_method_pstd_matches_untransformed_fit():
    """The HC1 covariance is invariant to reparametrization to first order, so
    the delta-method pstd of a log fit equals the pstd of a linear fit at the
    same optimum (up to the finite-difference error)."""
    opt = dict(method='levmar', tol_x=1e-12, lm_gradient_tol=1e-12)
    lin = esfit(DECAY_DATA, decay_model, [40.0], lb=[1e-3], ub=[1e3], options=FitOptions(**opt))
    log = esfit(DECAY_DATA, decay_model, [40.0], lb=[1e-3], ub=[1e3],
                options=FitOptions(transforms={'p0': 'log'}, **opt))
    assert log.pfit[0] == pytest.approx(lin.pfit[0], rel=1e-5)
    assert log.pstd[0] == pytest.approx(lin.pstd[0], rel=1e-3)
    assert log.cov[0, 0] == pytest.approx(log.pstd[0] ** 2, rel=1e-12)

    # and the direct check: pstd_p = (dp/du) * sigma_u, sigma_u from a
    # finite-difference Jacobian of the residuals in u = log10(p)
    from torchspin.esfit import compute_residuals, ModelWrapper, ParameterHandler
    h = ParameterHandler(np.array([40.0]), lb=np.array([1e-3]), ub=np.array([1e3]))
    mw = ModelWrapper(decay_model, np.array([40.0]), DECAY_DATA.size)
    opts = FitOptions(target='fcn')
    u = np.log10(log.pfit[0])

    def res(uu):
        return compute_residuals(np.array([10.0 ** uu]), DECAY_DATA, mw, h, opts)[0]
    du = 1e-6
    J = ((res(u + du) - res(u - du)) / (2 * du))[:, None]
    r = res(u)
    n = r.size
    JtJi = np.linalg.inv(J.T @ J)
    cov_u = JtJi @ ((J.T * r ** 2) @ J) @ JtJi * n / (n - 1)
    pstd_fd = np.sqrt(cov_u[0, 0]) * log.pfit[0] * np.log(10.0)
    assert log.pstd[0] == pytest.approx(pstd_fd, rel=1e-3)


def test_softplus_on_dict_style_garlic():
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=128)
    # the accumulation the fit uses, so the optimum is the true width
    _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp, Options(AccumMethod='linear'))
    data = np.asarray(data)
    data = data + 1e-3 * np.abs(data).max() * np.random.default_rng(0).standard_normal(data.size)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.3]), 'Exp': exp}
    bounds = dict(lb={'Sys': {'lw': [0.0, 0.05]}}, ub={'Sys': {'lw': [0.0, 2.0]}})
    ref = esfit(data, garlic, p0, options=FitOptions(method='levmar'), **bounds)
    r = esfit(data, garlic, p0, options=FitOptions(method='levmar', transforms={'Sys.lw[1]': 'softplus'}),
              **bounds)
    assert r.pnames == ['Sys.lw[1]']
    assert r.pfit[0] == pytest.approx(0.5, rel=2e-3)
    assert r.pfit[0] == pytest.approx(ref.pfit[0], rel=1e-5)
    assert r.pstd[0] == pytest.approx(ref.pstd[0], rel=1e-3)
    assert r.p_full.tolist()[0] == 0.0


# errors ----------------------------------------------------------------------
@pytest.mark.parametrize('lb', [0.0, -1.0, -np.inf])
@pytest.mark.parametrize('kind', ['log', 'softplus'])
def test_positive_transform_needs_positive_lower_bound(lb, kind):
    with pytest.raises(ValueError, match='positive lower bound'):
        esfit(DECAY_DATA, decay_model, [10.0], lb=[lb], ub=[1e3],
              options=FitOptions(method='levmar', transforms={'p0': kind}))


def test_log_on_vary_clipped_field_raises():
    """A dict-style vary on a non-negative field clips lb at 0: error, not clamp."""
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=64)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.3]), 'Exp': exp}
    with pytest.raises(ValueError, match="'Sys.lw\\[1\\]'.*positive lower bound"):
        esfit(np.zeros(64), garlic, p0, vary={'Sys': {'lw': [0.0, 0.5]}},
              options=FitOptions(transforms={'Sys.lw[1]': 'log'}))


def test_unknown_name_or_kind_raises():
    with pytest.raises(ValueError, match='unknown parameter'):
        esfit(DECAY_DATA, decay_model, [10.0], lb=[1e-3], ub=[1e3],
              options=FitOptions(transforms={'tcorr': 'log'}))
    with pytest.raises(ValueError, match='use one of'):
        esfit(DECAY_DATA, decay_model, [10.0], lb=[1e-3], ub=[1e3],
              options=FitOptions(transforms={'p0': 'exp'}))

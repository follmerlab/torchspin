"""Exact Jacobian of pepper spectra (torchspin._jacobian) and its use in esfit."""
import sys

import numpy as np
import pytest
import torch

from torchspin import Experiment, FitOptions, Options, SpinSystem, esfit, garlic, pepper
from torchspin._jacobian import jacobian

E = sys.modules['torchspin.esfit']
OPT = Options(Verbosity=0, GridSize=[8, 3])
X = Experiment(mwFreq=9.5, Range=[325, 355], nPoints=256)
CASES = {
    'nitroxide': (dict(S=0.5, g=[2.009, 2.006, 2.002], Nucs='14N', A=[17, 19, 95], lw=[0.5, 0.2]), X,
                  dict(g=[[.003] * 3], A=[[8, 8, 15]], lw=[.2, .1])),
    'axial': (dict(S=0.5, g=[2.01, 2.01, 2.002], lw=[0.8, 0.0]), X, dict(g=[[.003] * 3], lw=[.2, 0.])),
    'hstrain': (dict(S=0.5, g=[2.03, 2.01, 2.0], HStrain=[20, 30, 25]), X, dict(g=[[.003] * 3], HStrain=[8, 8, 8])),
    'gstrain': (dict(S=0.5, g=[2.03, 2.01, 2.0], gStrain=[.004, .003, .005], lw=[0.3, 0]), X,
                dict(g=[[.003] * 3], gStrain=[[.001] * 3])),
    'triplet, 5 K': (dict(S=1, g=2.0, D=[-100., -200., 300.], lw=[1.0, 0]),
                     Experiment(mwFreq=9.5, Range=[310, 370], nPoints=256, Temperature=5.0), dict(D=[20., 20., 20.])),
}


def _setup(name):
    kw, exp, vary = CASES[name]
    s = SpinSystem(**kw)
    vary = {f: np.asarray(v, float).reshape(np.shape(getattr(s, f))) for f, v in vary.items()}
    p0 = {'Sys': s, 'Exp': exp, 'Opt': OPT}
    h = E.ParameterHandler(p0, vary={'Sys': vary})
    return p0, vary, h, E.ModelWrapper(pepper, p0, exp.nPoints)


@pytest.mark.parametrize('name', list(CASES))
def test_jacobian_matches_finite_differences(name):
    _, _, h, wrap = _setup(name)
    lb, ub = h.get_bounds()
    p = 0.5 * (lb + ub) + 0.013 * (ub - lb) * (1 + np.arange(lb.size))      # no accidental symmetry
    y, J = E._exact_model_jacobian(p, wrap, h)
    y0 = wrap(p, h)
    assert np.abs(y - y0).max() <= 1e-9 * np.abs(y0).max()
    for i in range(p.size):
        d = np.zeros(p.size)
        d[i] = 1e-4 * (ub - lb)[i]
        fd = (wrap(p + d, h) - wrap(p - d, h)) / (2 * d[i])
        assert np.abs(J[:, i] - fd).max() <= 1e-4 * np.abs(fd).max(), h.get_names()[i]


def test_jacobian_function_and_constant_output():
    p = torch.tensor([0.3, 1.2], dtype=torch.float64)
    x = torch.linspace(-1, 1, 7, dtype=torch.float64)
    y, J = jacobian(lambda q: torch.exp(-(x - q[0]) ** 2 * q[1]), p)
    ref = torch.autograd.functional.jacobian(lambda q: torch.exp(-(x - q[0]) ** 2 * q[1]), p)
    torch.testing.assert_close(J, ref, rtol=1e-13, atol=1e-15)
    assert float(jacobian(lambda q: x, p)[1].abs().max()) == 0.0


@pytest.mark.parametrize('target,baseline', [('fcn', -1), ('fcn', 1), ('int', 0), ('diff', -1)])
def test_residual_jacobian_matches_finite_differences(target, baseline):
    _, _, h, wrap = _setup('axial')
    p = h.p0_active * (1 + 1e-4 * np.arange(1, h.n_active + 1))
    data = 3.0 * wrap(h.p0_active, h) + 0.01 * np.linspace(-1, 1, 256)
    o = FitOptions(target=target, baseline=baseline)
    r, J = E._exact_residual_jacobian(p, data, wrap, h, o)
    fn = lambda q: E._residuals_of_model(wrap(q, h), data, o)[0]
    np.testing.assert_allclose(r, fn(p), atol=1e-8 * np.abs(data).max())
    fd = E._jacobian_finite_diff(fn, p, eps=1e-6)
    assert (np.abs(J - fd).max(axis=0) <= 1e-3 * np.abs(fd).max(axis=0)).all()


def test_default_fit_uses_it_and_matches_finite_difference_fit(monkeypatch):
    p0, vary, h, wrap = _setup('nitroxide')
    y = wrap(h.p0_active + 0.3 * (h.ub_active - h.p0_active), h)
    y = y + np.random.default_rng(1).normal(0, 0.01 * np.abs(y).max(), y.size)
    fit = esfit(y, pepper, p0, vary={'Sys': vary})
    assert fit.algorithm == 'lm' and fit.success
    monkeypatch.setattr(E, '_use_exact_jacobian', lambda *a, **k: False)
    ref = esfit(y, pepper, p0, vary={'Sys': vary}, options=FitOptions(method='lm'))
    assert fit.rmsd <= ref.rmsd * (1 + 1e-6)
    assert fit.n_evaluations < 0.5 * ref.n_evaluations
    assert (np.abs(fit.pfit - ref.pfit) <= 0.02 * ref.pstd).all()
    np.testing.assert_allclose(fit.pstd, ref.pstd, rtol=1e-2)


@pytest.mark.parametrize('g0', [[2.01, 2.01, 2.002], [2.007, 2.007, 2.007]])
def test_fit_started_at_an_accidental_symmetry(g0):
    """gx == gy at the start, both varied: spectrum and derivative use different powder grids there."""
    _, y = pepper(SpinSystem(S=0.5, g=[2.012, 2.007, 2.003], lw=[0.8, 0]), X, OPT)
    p0 = {'Sys': SpinSystem(S=0.5, g=g0, lw=[0.9, 0]), 'Exp': X, 'Opt': OPT}
    fit = esfit(y, pepper, p0, vary={'Sys': {'g': [[.01] * 3], 'lw': [.4, 0]}})
    assert fit.algorithm == 'lm'
    np.testing.assert_allclose(np.sort(fit.pfit[:3]), [2.003, 2.007, 2.012], atol=1e-5)


def test_fit_started_with_axial_g_and_a_finds_the_rhombic_pairing():
    """Both tensors tied: g_x > g_y with A_x < A_y is not equivalent to A_x > A_y."""
    kw = dict(S=0.5, Nucs='14N', lw=[0.4, 0])
    for a in ([10., 30., 90.], [30., 10., 90.]):
        _, y = pepper(SpinSystem(g=[2.012, 2.007, 2.003], A=a, **kw), X, OPT)
        p0 = {'Sys': SpinSystem(g=[2.0095, 2.0095, 2.0025], A=[20., 20., 85.], **kw), 'Exp': X, 'Opt': OPT}
        fit = esfit(y, pepper, p0, vary={'Sys': {'g': [[.01] * 3], 'A': [[15., 15., 15.]]}})
        assert fit.rmsd < 1e-5 * np.abs(y).max()


def test_fit_leaves_a_zero_gaussian_width():
    _, y = pepper(SpinSystem(S=0.5, g=[2.012, 2.007, 2.003], lw=[0.6, 0.3]), X, OPT)
    p0 = {'Sys': SpinSystem(S=0.5, g=[2.012, 2.007, 2.003], lw=[0.0, 0.5]), 'Exp': X, 'Opt': OPT}
    fit = esfit(y, pepper, p0, vary={'Sys': {'lw': [1.0, 0.5]}})
    np.testing.assert_allclose(fit.pfit, [0.6, 0.3], atol=1e-4)


def test_other_models_keep_the_simplex():
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=128)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]), 'Exp': exp}
    _, y = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
    o = FitOptions(max_iter=15, compute_uncertainties=False)
    assert esfit(y, garlic, p0, vary={'Sys': {'lw': [0.0, 0.3]}}, options=o).algorithm == 'simplex'
    exp_h = E.ParameterHandler({'Sys': SpinSystem(S=0.5, g=2.0, lw=[1.0, 0]), 'Exp': X},
                               vary={'Exp': {'mwFreq': 0.01}})
    assert not E._use_exact_jacobian(exp_h.p0_active, E.ModelWrapper(pepper, exp_h._handler.p0_dict, 256), exp_h)


def test_wrong_jacobian_is_rejected(monkeypatch):
    _, _, h, wrap = _setup('axial')
    real = E._exact_model_jacobian

    def missing_column(*a):
        y, J = real(*a)
        J = J.copy()
        J[:, 0] = 0.0
        return y, J
    monkeypatch.setattr(E, '_exact_model_jacobian', missing_column)
    assert not E._use_exact_jacobian(h.p0_active, wrap, h)


def test_second_derivatives_still_available():
    def f(g):
        s = SpinSystem(S=0.5, g=2.0, lw=[1.5, 0])
        s.g = torch.stack([g[0], g[0], g[1]]).reshape(1, 3)
        return pepper(s, X, OPT)[1]
    p = torch.tensor([2.01, 2.002], dtype=torch.float64)
    w = torch.sin(torch.arange(256, dtype=torch.float64) / 9)
    q = p.clone().requires_grad_()
    g, = torch.autograd.grad((f(q) * w).sum(), q, create_graph=True)
    assert g.requires_grad and torch.isfinite(torch.autograd.grad(g.sum(), q)[0]).all()
    jacobian(f, p)                                       # must not switch second derivatives off afterwards
    g, = torch.autograd.grad((f(q) * w).sum(), q, create_graph=True)
    assert torch.isfinite(torch.autograd.grad(g.sum(), q)[0]).all()


def test_bounded_lm_on_active_bounds_and_plain_models():
    from scipy.optimize import least_squares

    from torchspin._lm import bounded_lm
    t = np.linspace(0, 3, 60)
    y = 2.0 * np.exp(-1.3 * t) + 0.4
    f = lambda p: p[0] * np.exp(-p[1] * t) + p[2] - y
    J = lambda p: np.column_stack([np.exp(-p[1] * t), -p[0] * t * np.exp(-p[1] * t), np.ones_like(t)])
    for lb, ub in (([0, 0, 0], [5, 5, 5]), ([0, 0, 0], [1.7, 5, 5]), ([0, 0, .5], [1.7, 5, 5])):
        fit = bounded_lm(f, [1., 1., 1.], J, (lb, ub))
        ref = least_squares(f, np.clip([1., 1., 1.], lb, ub), J, bounds=(lb, ub), ftol=1e-15, xtol=1e-15, gtol=1e-15)
        assert fit.success and fit.nfev < 25
        assert fit.cost <= ref.cost * (1 + 1e-6) + 1e-16
        assert (fit.x >= lb).all() and (fit.x <= ub).all()
    fit = esfit(y, lambda p: np.exp(-p[0] * t), p0=[1.0], vary=[1.0], options=FitOptions(method='lm', baseline=0))
    assert fit.success and abs(fit.pfit[0] - 1.3) < 1e-5

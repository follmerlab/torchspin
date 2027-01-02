"""B192: with ``target='diff'`` the first data point carries every offset, baseline or broad
component of the model.  The fit is pinned to that point, its residual is near zero whatever
the noise, and the sandwich estimator reported such a parameter as almost exact (pstd 400
times too small, 95 % intervals covering 0 to 4 %).  Points the fit is pinned to now enter
with the mean squared noise of their block.  Truths here: the analytic covariance of the
linear estimator, and the scatter of the fitted parameters over noise realizations."""
import sys

import numpy as np
import pytest

from torchspin import esfit, FitOptions

esfit_mod = sys.modules['torchspin.esfit']        # `torchspin.esfit` itself is the function

N = 400
X = np.linspace(0, 1, N)


def _dlor(c, w, x=X):
    return -2 * (x - c) / w / (1 + ((x - c) / w) ** 2) ** 2


def _opt(target, **kw):
    return FitOptions(method='levmar', autoscale='none', target=target, verbosity=0, **kw)


def _analytic_sd(design, target, sigma):
    n = len(design)
    T = np.tril(np.ones((n, n))) if target == 'int' else np.eye(n) - np.eye(n, k=-1)
    TX = T @ design
    P = np.linalg.inv(TX.T @ TX) @ TX.T @ T
    return sigma * np.sqrt(np.diag(P @ P.T))


def test_linear_model_with_a_slow_component_matches_the_analytic_error_bar():
    # was: pstd [0.048, 0.0005] against [0.062, 0.201]
    design = np.column_stack([np.sin(7 * X), np.exp(-3 * X)])
    y = design @ [1.0, -2.0] + 0.2 * np.random.default_rng(5).standard_normal(N)
    r = esfit(y, lambda p: design @ np.asarray(p), [0.5, -1.0], vary=[5.0, 5.0],
              options=_opt('diff', correlated_noise=False))
    assert r.pstd / _analytic_sd(design, 'diff', 0.2) == pytest.approx([1.0, 1.0], abs=0.15)


@pytest.mark.parametrize('extra', ['offset', 'slope', 'broad'])
def test_line_with_a_slow_term_covers_the_truth(extra):
    # was: coverage of the slow term 0.003 to 0.01 (300 sets), pstd 140 to 260 times too small
    slow = {'offset': np.ones(N), 'slope': X - 0.5, 'broad': np.exp(-0.5 * (X / 0.5) ** 2)}[extra]
    model = lambda p: _dlor(p[0], p[1]) + p[2] * slow
    true = np.array([0.5, 0.05, 0.4])
    rng = np.random.default_rng(11)
    fits = []
    for _ in range(80):
        y = model(true) + 0.1 * rng.standard_normal(N)
        r = esfit(y, model, [0.49, 0.06, 0.2], vary=[0.1, 0.04, 2.0], options=_opt('diff'))
        fits.append((r.pfit, r.pstd))
    p, s = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
    cover = np.mean(np.abs(p - true) <= 1.96 * s, axis=0)
    assert cover[2] > 0.85                                  # binomial: 0.95 +- 0.024 at 80 sets
    assert 0.8 < np.median(s[:, 2]) / p[:, 2].std(ddof=1) < 1.35
    assert np.all(cover[:2] > 0.85)                         # the line parameters stay covered


def test_global_fit_with_an_offset_in_each_block():
    xa, xb = X, np.linspace(0, 1, 250)
    model = lambda p: [_dlor(p[0], p[1]) + p[2], 3 * _dlor(p[0], p[1], xb) + p[3]]
    true = np.array([0.5, 0.05, 0.3, -0.6])
    rng = np.random.default_rng(3)
    p, s = [], []
    for _ in range(60):
        d = [model(true)[0] + 0.1 * rng.standard_normal(xa.size), model(true)[1] + 0.3 * rng.standard_normal(xb.size)]
        r = esfit(d, model, [0.49, 0.06, 0.1, -0.3], vary=[0.1, 0.04, 2.0, 2.0],
                  options=FitOptions(method='levmar', target='diff', verbosity=0))
        p.append(r.pfit)
        s.append(r.pstd)
    p, s = np.array(p), np.array(s)
    ratio = np.median(s[:, 2:], axis=0) / p[:, 2:].std(axis=0, ddof=1)      # was about 0.004
    assert np.all((ratio > 0.7) & (ratio < 1.5)), ratio


@pytest.mark.parametrize('target', ['fcn', 'int', 'diff'])
def test_fits_without_a_pinned_point_keep_their_error_bars(target, monkeypatch):
    # a line that vanishes at both ends of the sweep: no point carries a parameter alone,
    # so the result is the plain sandwich, bit for bit (the correction switched off)
    model = lambda p: _dlor(p[0], p[1])
    y = model([0.5, 0.05]) + 0.1 * np.random.default_rng(2).standard_normal(N)
    fit = lambda: esfit(y, model, [0.49, 0.06], vary=[0.1, 0.04], options=_opt(target))
    new = fit()
    monkeypatch.setattr(esfit_mod, '_LEVERAGE_C_MIN', -np.inf)
    old = fit()
    assert np.array_equal(new.pfit, old.pfit) and np.array_equal(new.pstd, old.pstd)


def test_int_target_is_not_affected():
    design = np.column_stack([np.sin(7 * X), np.exp(-3 * X)])
    y = design @ [1.0, -2.0] + 0.2 * np.random.default_rng(5).standard_normal(N)
    r = esfit(y, lambda p: design @ np.asarray(p), [0.5, -1.0], vary=[5.0, 5.0],
              options=_opt('int', correlated_noise=False))
    assert r.pstd / _analytic_sd(design, 'int', 0.2) == pytest.approx([1.0, 1.0], abs=0.15)

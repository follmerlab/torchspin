"""Tests for torchspin.fitstats (post-fit uncertainty analysis).

All models are cheap analytic functions (linear, exponential, Gaussian line),
so the default tests run in seconds. The coverage study is marked ``slow`` and
additionally runs only when selected (``-m slow``) or with
``TORCHSPIN_RUN_SLOW=1``.
"""

import os
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from torchspin import FitOptions, esfit
from torchspin.fitstats import (
    correlation_corrected,
    effective_sample_size,
    mcmc,
    profile_likelihood,
    residual_bootstrap,
)
from torchspin.fitstats import _politis_white_block_length


@pytest.fixture
def slow_selected(request):
    markexpr = request.config.getoption('-m') or ''
    selected = 'slow' in markexpr and 'not slow' not in markexpr
    if not (selected or os.environ.get('TORCHSPIN_RUN_SLOW')):
        pytest.skip("coverage study: run with -m slow or TORCHSPIN_RUN_SLOW=1")


def _ar1(n, rho, sigma, rng):
    """Stationary AR(1) noise with marginal standard deviation ``sigma``."""
    w = rng.standard_normal(n) * sigma * np.sqrt(1.0 - rho ** 2)
    e = np.empty(n)
    e[0] = rng.standard_normal() * sigma
    for i in range(1, n):
        e[i] = rho * e[i - 1] + w[i]
    return e


# -- linear model --------------------------------------------------------------

X_LIN = np.linspace(0.0, 1.0, 200)
OPT_LIN = FitOptions(method='levmar', autoscale='none', target='fcn')


def _linear_model(p):
    return p[0] + p[1] * X_LIN


@pytest.fixture(scope='module')
def linear_fit():
    rng = np.random.default_rng(1)
    y = 1.0 + 2.0 * X_LIN + 0.1 * rng.standard_normal(X_LIN.size)
    p0, vary = [0.5, 1.5], [2.0, 2.0]
    res = esfit(y, _linear_model, p0, vary=vary, options=OPT_LIN)
    A = np.column_stack([np.ones_like(X_LIN), X_LIN])
    beta, rss, _, _ = np.linalg.lstsq(A, y, rcond=None)
    dof = y.size - 2
    se = np.sqrt(rss[0] / dof * np.diag(np.linalg.inv(A.T @ A)))
    return dict(y=y, res=res, p0=p0, vary=vary, beta=beta, se=se, dof=dof)


def test_profile_linear_matches_wald_and_t_interval(linear_fit):
    f = linear_fit
    prof = profile_likelihood(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                              options=OPT_LIN)
    beta, se = f['beta'], f['se']
    # For a linear model the profile chi2 is exactly quadratic, so the profile
    # interval with delta = chi2_{1,.95} s^2 equals beta +/- z_.975 * se (classical
    # se) up to the optimizer tolerance and interpolation (quadratic: exact).
    z = stats.norm.ppf(0.975)
    wald = np.column_stack([beta - z * se, beta + z * se])
    np.testing.assert_allclose(prof.ci, wald, rtol=0, atol=1e-3 * se.max())
    for p in prof.profiles.values():
        assert p.status == ('closed', 'closed')
        assert not p.better_minimum
    # t-interval: t_{.975,198}/z = 1.006, so the half-widths agree to 1 %.
    t = stats.t.ppf(0.975, f['dof'])
    half_prof = 0.5 * (prof.ci[:, 1] - prof.ci[:, 0])
    np.testing.assert_allclose(half_prof, t * se, rtol=0.01)
    # esfit's ci95 uses the HC1 sandwich se, which for homoscedastic noise
    # estimates the same quantity with O(1/sqrt(N)) sampling error: 15 %.
    half_esfit = 0.5 * (f['res'].ci95[:, 1] - f['res'].ci95[:, 0])
    np.testing.assert_allclose(half_prof, half_esfit, rtol=0.15)
    assert prof.n_data == 200 and prof.n_active == 2
    np.testing.assert_allclose(prof.delta_chi2, stats.chi2.ppf(0.95, 1) * prof.s2)


def test_profile_select_and_full_grid(linear_fit):
    f = linear_fit
    prof = profile_likelihood(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                              options=OPT_LIN, params='p1', n_points=11, full_grid=True)
    assert prof.pnames == ['p1'] and prof.ci.shape == (1, 2)
    p = prof.profiles['p1']
    assert p.grid.size == 11 and np.all(np.diff(p.grid) > 0)
    assert np.argmin(p.chi2) == 5 and p.grid[5] == pytest.approx(p.pfit)
    with pytest.raises(ValueError):
        profile_likelihood(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                           options=OPT_LIN, params='nope')


def test_profile_open_interval_at_bound(linear_fit):
    f = linear_fit
    beta, se = f['beta'], f['se']
    lb = [beta[0] - 2.0, beta[1] - 2.0]
    ub = [beta[0] + 2.0, beta[1] + 0.5 * se[1]]        # cuts the slope's upper limit
    res = esfit(f['y'], _linear_model, f['p0'], lb=lb, ub=ub, options=OPT_LIN)
    prof = profile_likelihood(res, f['y'], _linear_model, f['p0'], lb=lb, ub=ub,
                              options=OPT_LIN, params='p1')
    p = prof.profiles['p1']
    assert p.status == ('closed', 'bound')
    assert p.ci[1] == np.inf and prof.ci[0, 1] == np.inf
    assert p.is_open
    assert p.grid.max() == pytest.approx(ub[1])                # walked to the bound
    assert np.isfinite(p.ci[0]) and p.ci[0] == pytest.approx(beta[1] - 1.96 * se[1], abs=1e-3 * se[1])


def test_profile_open_interval_practical_nonidentifiability():
    """Decay time much longer than the window: the profile flattens as tau -> inf
    (Raue et al. 2009) and the upper end must be reported open, not invented."""
    x = np.linspace(0.0, 1.0, 30)
    model = lambda p: np.exp(-x / p[0])
    opt = FitOptions(method='levmar', autoscale='none', target='fcn')
    y = model([5.0]) + 0.3 * np.random.default_rng(3).standard_normal(x.size)
    lb, ub = [0.2], [1e3]
    res = esfit(y, model, [5.0], lb=lb, ub=ub, options=opt)
    prof = profile_likelihood(res, y, model, [5.0], lb=lb, ub=ub, options=opt,
                              n_points=11, span=4.0, extend=3.0)
    p = prof.profiles['p0']
    assert p.ci[1] == np.inf and p.status[1] in ('bound', 'span')
    assert np.all(p.chi2[p.grid > res.pfit[0]] < prof.chi2_min + prof.delta_chi2)
    assert p.status[0] == 'closed' and 0.2 < p.ci[0] < res.pfit[0]


# -- nonlinear one-parameter model: asymmetric interval -----------------------

def test_profile_asymmetric_nonlinear_matches_brute_force():
    x = np.linspace(0.0, 1.0, 30)
    model = lambda p: np.exp(-x / p[0])
    opt = FitOptions(method='levmar', autoscale='none', target='fcn')
    y = model([2.0]) + 0.2 * np.random.default_rng(0).standard_normal(x.size)
    lb, ub = [0.1], [100.0]
    res = esfit(y, model, [2.0], lb=lb, ub=ub, options=opt)
    prof = profile_likelihood(res, y, model, [2.0], lb=lb, ub=ub, options=opt)
    lo, hi = prof.ci[0]
    tau = res.pfit[0]
    assert prof.profiles['p0'].status == ('closed', 'closed')
    # asymmetric: the upper arm is longer (the decay flattens as tau grows)
    assert (hi - tau) / (tau - lo) > 1.3
    # Wald is symmetric by construction and misses the shape
    w_lo, w_hi = res.ci95[0]
    assert (w_hi - tau) == pytest.approx(tau - w_lo, rel=1e-9)
    assert abs(lo - w_lo) > 0.05 and abs(hi - w_hi) > 0.05
    # Brute force: dense scan of the exact chi2 and its threshold crossings
    grid = np.linspace(0.8, 4.0, 64001)
    chi2 = np.array([np.sum((model([t]) - y) ** 2) for t in grid])
    cmin = chi2.min()
    thr = cmin + stats.chi2.ppf(0.95, 1) * cmin / (x.size - 1)
    inside = grid[chi2 <= thr]
    assert lo == pytest.approx(inside.min(), abs=2e-3)
    assert hi == pytest.approx(inside.max(), abs=2e-3)


def test_profile_invariant_under_log_transform():
    """The profile interval is invariant under reparametrization: a log10
    transform of the width gives the same physical interval."""
    x = np.linspace(-10.0, 10.0, 300)
    model = lambda p: np.exp(-0.5 * ((x - p[0]) / p[1]) ** 2)
    y = 2.0 * model([0.3, 1.5]) + 0.05 * np.random.default_rng(5).standard_normal(x.size)
    p0, lb, ub = [0.0, 1.4], [-3.0, 0.2], [3.0, 10.0]
    opt = FitOptions(method='levmar', target='fcn')
    opt_log = FitOptions(method='levmar', target='fcn', transforms={'p1': 'log'})
    r1 = esfit(y, model, p0, lb=lb, ub=ub, options=opt)
    r2 = esfit(y, model, p0, lb=lb, ub=ub, options=opt_log)
    pr1 = profile_likelihood(r1, y, model, p0, lb=lb, ub=ub, options=opt)
    pr2 = profile_likelihood(r2, y, model, p0, lb=lb, ub=ub, options=opt_log)
    half = 0.5 * (pr1.ci[:, 1] - pr1.ci[:, 0])
    np.testing.assert_allclose(pr2.ci, pr1.ci, atol=0.01 * half.max())
    p = pr2.profiles['p1']
    np.testing.assert_allclose(10.0 ** p.grid_u, p.grid)


def test_profile_dict_style_with_garlic():
    from torchspin import Experiment, SpinSystem, garlic
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=256)
    _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
    data = np.asarray(data)
    data = data + 0.02 * np.abs(data).max() * np.random.default_rng(0).standard_normal(data.size)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]),
          'Exp': Experiment(mwFreq=9.5, Range=[335, 343], nPoints=256)}
    vary = {'Sys': {'lw': [0.0, 0.3]}, 'Exp': {'mwFreq': 0.01}}
    opt = FitOptions(method='levmar')
    res = esfit(data, garlic, p0, vary=vary, options=opt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        prof = profile_likelihood(res, data, garlic, p0, vary=vary, options=opt,
                                  params='Sys.lw[1]')
    lo, hi = prof.ci[0]
    w_lo, w_hi = res.ci95[0]
    assert prof.profiles['Sys.lw[1]'].status == ('closed', 'closed')
    assert lo < res.pfit[0] < hi
    # nearly linear in the width at this noise level: within 30 % of the Wald half-width
    assert (hi - lo) == pytest.approx(w_hi - w_lo, rel=0.3)


def test_profile_rejects_mismatched_call(linear_fit):
    f = linear_fit
    with pytest.raises(ValueError, match='do not match'):
        profile_likelihood(f['res'], f['y'], _linear_model, f['p0'], vary=[2.0, 0.0],
                           options=OPT_LIN)


# -- effective sample size ------------------------------------------------------

def test_effective_sample_size_white_noise():
    rng = np.random.default_rng(0)
    for n in (2000, 10000):
        neff = effective_sample_size(rng.standard_normal(n))
        assert 0.8 * n <= neff <= n


@pytest.mark.parametrize('rho', [0.5, 0.8])
def test_effective_sample_size_ar1(rho):
    n = 20000
    e = _ar1(n, rho, 1.0, np.random.default_rng(int(10 * rho)))
    expected = n * (1 - rho) / (1 + rho)
    assert effective_sample_size(e) == pytest.approx(expected, rel=0.2)


def test_effective_sample_size_anticorrelated_is_capped():
    e = _ar1(5000, -0.5, 1.0, np.random.default_rng(2))
    assert effective_sample_size(e) == 5000


def test_correlation_corrected_scales_wald(linear_fit):
    res = linear_fit['res']
    res = correlation_corrected(res, n_eff=res.n_data)        # independent residuals
    out = correlation_corrected(res, n_eff=res.n_data / 4.0)
    np.testing.assert_allclose(out.pstd, 2.0 * res.pstd)
    np.testing.assert_allclose(out.cov, 4.0 * res.cov)
    np.testing.assert_allclose(out.ci95, np.column_stack([res.pfit - 3.92 * res.pstd,
                                                          res.pfit + 3.92 * res.pstd]))
    assert res.pstd is not out.pstd           # a copy; the input is untouched
    # estimated from white residuals the factor is close to 1
    est = correlation_corrected(res)
    assert np.all(est.pstd >= res.pstd) and np.all(est.pstd < 1.15 * res.pstd)


# -- moving-block bootstrap -------------------------------------------------------

def test_block_length_rule():
    rng = np.random.default_rng(1)
    white = [_politis_white_block_length(rng.standard_normal(200)) for _ in range(30)]
    assert max(white) <= 3
    L = _politis_white_block_length(_ar1(400, 0.8, 1.0, rng))
    assert 8 <= L <= 60


def test_bootstrap_iid_matches_wald(linear_fit):
    f = linear_fit
    boot = residual_bootstrap(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                              options=OPT_LIN, n_boot=300, seed=0)
    assert boot.n_failed == 0 and boot.samples.shape == (300, 2)
    assert boot.block_length <= 3                      # white residuals -> (near) iid
    # percentile half-widths vs 1.96 * classical se: 300 replicates give a
    # 2.5/97.5 % quantile with ~10 % relative error -> 20 % tolerance
    half = 0.5 * (boot.ci[:, 1] - boot.ci[:, 0])
    np.testing.assert_allclose(half, 1.96 * f['se'], rtol=0.2)
    np.testing.assert_allclose(boot.pstd, f['se'], rtol=0.2)
    assert np.all(boot.ci[:, 0] < f['res'].pfit) and np.all(boot.ci[:, 1] > f['res'].pfit)


X_G = np.linspace(-10.0, 10.0, 400)
OPT_G = FitOptions(method='levmar', target='fcn')
TRUE_G = np.array([0.3, 1.5])


def _gauss(p):
    return np.exp(-0.5 * ((X_G - p[0]) / p[1]) ** 2)


def _ar1_dataset(rng, rho=0.8, sigma=0.05):
    return 2.0 * _gauss(TRUE_G) + _ar1(X_G.size, rho, sigma, rng)


def test_block_bootstrap_ar1_wider_than_iid_and_close_to_truth():
    p0, vary = [0.0, 1.4], [2.0, 1.0]
    rng = np.random.default_rng(11)
    y = _ar1_dataset(rng)
    res = esfit(y, _gauss, p0, vary=vary, options=OPT_G)
    block = residual_bootstrap(res, y, _gauss, p0, vary=vary, options=OPT_G, n_boot=200, seed=1)
    iid = residual_bootstrap(res, y, _gauss, p0, vary=vary, options=OPT_G, n_boot=200, seed=1,
                             block_length=1)
    assert block.block_length > 5 and iid.block_length == 1
    # true sampling spread: refits of independent noise realizations
    fits = []
    for _ in range(200):
        yk = _ar1_dataset(rng)
        fits.append(esfit(yk, _gauss, p0, vary=vary,
                          options=FitOptions(method='levmar', target='fcn',
                                             compute_uncertainties=False)).pfit)
    true_sd = np.std(fits, axis=0, ddof=1)
    w_block = block.ci[:, 1] - block.ci[:, 0]
    w_iid = iid.ci[:, 1] - iid.ci[:, 0]
    assert np.all(w_block > 1.5 * w_iid)
    err_block = np.abs(np.log(block.pstd / true_sd))
    err_iid = np.abs(np.log(iid.pstd / true_sd))
    assert np.all(err_block < err_iid)
    # within a factor 1.6 of the truth (one data set; block variance estimates
    # have ~L/N relative variance), while iid is off by > 2x
    assert np.all(err_block < np.log(1.6)) and np.all(err_iid > np.log(2.0))


def test_bootstrap_validates_input(linear_fit):
    f = linear_fit
    with pytest.raises(ValueError):
        residual_bootstrap(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                           options=OPT_LIN, n_boot=1)
    with pytest.raises(ValueError):
        residual_bootstrap(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'],
                           options=OPT_LIN, n_boot=10, block_length=0)


# -- MCMC ---------------------------------------------------------------------

def test_mcmc_linear_matches_analytic_posterior(linear_fit):
    pytest.importorskip('emcee')
    f = linear_fit
    out = mcmc(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'], options=OPT_LIN,
               n_steps=1500, seed=0)
    assert out.chain.shape == (1500, 16, 2) and out.samples.shape == (1125 * 16, 2)
    assert 0.2 < out.acceptance_fraction.mean() < 0.9
    assert np.all(np.isfinite(out.autocorr_time)) and np.all(out.autocorr_time > 1)
    # flat prior x Gaussian likelihood with sigma^2 = s^2: posterior N(beta, s^2 (A'A)^-1)
    np.testing.assert_allclose(out.median, f['beta'], atol=0.15 * f['se'].max())
    half = 0.5 * (out.ci[:, 1] - out.ci[:, 0])
    np.testing.assert_allclose(half, 1.96 * f['se'], rtol=0.15)
    assert out.sigma == pytest.approx(np.sqrt(np.sum(f['res'].residuals ** 2) / f['dof']))


def test_mcmc_missing_emcee_message(monkeypatch, linear_fit):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'emcee':
            raise ImportError('no emcee')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    f = linear_fit
    with pytest.raises(ImportError, match='pip install emcee'):
        mcmc(f['res'], f['y'], _linear_model, f['p0'], vary=f['vary'], options=OPT_LIN,
             n_steps=10)


# -- coverage study (slow) ----------------------------------------------------------

@pytest.mark.slow
def test_coverage_study_ar1(slow_selected):
    """Coverage of nominal 95 % intervals over synthetic AR(1) data sets
    (rho = 0.8, Gaussian line with lsq amplitude, N = 400).

    Wald without and with esfit's default correction, and profile (raw and N_eff-
    corrected) on 200 data sets; moving-block bootstrap (200 replicates) on
    the first 100. Coverage per parameter (center, width) is printed.

    The moving-block bootstrap is held to a lower floor (0.70) than the
    N_eff-corrected methods (0.85). At N = 400 and rho = 0.8 (N_eff ~ 45) it
    under-covers for two measured, finite-sample reasons: the Bartlett bias
    of block variance estimates, ``1 - 2 sum k rho^k / (tau L)`` (~0.72 of
    the variance at the automatic L ~ 16), and residual depletion (fitted
    residuals lack the noise component in the span of the Jacobian, which
    for correlated noise is the low-frequency part that drives the
    parameter variance). In a linearized check its standard deviation was
    ~0.79 of the true spread (0.017 vs 0.021).
    """
    p0, vary = [0.0, 1.4], [2.0, 1.0]
    rng = np.random.default_rng(2026)
    n_sets, n_boot_sets = 200, 100
    hits = {k: [] for k in ('wald', 'wald_neff', 'profile', 'profile_neff', 'bootstrap')}

    def covered(ci):
        ci = np.asarray(ci, dtype=float)
        return (ci[:, 0] <= TRUE_G) & (TRUE_G <= ci[:, 1])

    for k in range(n_sets):
        y = _ar1_dataset(rng)
        res = esfit(y, _gauss, p0, vary=vary, options=OPT_G)
        neff = effective_sample_size(res.residuals)
        iid = esfit(y, _gauss, p0, vary=vary, options=replace(OPT_G, correlated_noise=False))
        hits['wald'].append(covered(iid.ci95))
        hits['wald_neff'].append(covered(res.ci95))             # esfit's default
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            hits['profile'].append(covered(
                profile_likelihood(res, y, _gauss, p0, vary=vary, options=OPT_G).ci))
            hits['profile_neff'].append(covered(
                profile_likelihood(res, y, _gauss, p0, vary=vary, options=OPT_G, n_eff=neff).ci))
            if k < n_boot_sets:
                hits['bootstrap'].append(covered(
                    residual_bootstrap(res, y, _gauss, p0, vary=vary, options=OPT_G,
                                       n_boot=200, seed=k).ci))
    cov = {m: np.mean(np.array(v), axis=0) for m, v in hits.items()}
    print("\ncoverage of nominal 95% intervals, AR(1) rho=0.8, [center, width]:")
    for m, c in cov.items():
        print(f"  {m:13s} n={len(hits[m]):3d}  center={c[0]:.3f}  width={c[1]:.3f}")
    # uncorrected iid methods under-cover badly
    assert np.all(cov['wald'] < 0.8) and np.all(cov['profile'] < 0.8)
    for m in ('wald_neff', 'profile_neff'):
        assert np.all((cov[m] >= 0.85) & (cov[m] <= 0.99)), (m, cov[m])
    assert np.all((cov['bootstrap'] >= 0.70) & (cov['bootstrap'] <= 0.99)), cov['bootstrap']
    # the block bootstrap must beat the uncorrected iid intervals clearly
    assert np.all(cov['bootstrap'] > cov['wald'] + 0.15)

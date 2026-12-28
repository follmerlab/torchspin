"""B182, B183, B184: non-finite values in fits, simplex on a bound, fitstats for
target='int'/'diff' and global fits.

Every expectation is an independent truth: the known minimum of a noise-free
objective, the analytic covariance of a linear least-squares estimator, or
Monte Carlo coverage over noise realizations.
"""
import warnings

import numpy as np
import pytest

from torchspin import FitOptions, esfit
from torchspin.fitstats import mcmc, profile_likelihood, residual_bootstrap

X = np.linspace(-6, 6, 301)


def _gauss(p):
    return np.exp(-0.5 * ((X - p[0]) / p[1]) ** 2)


def _own_rmsd(model, p, d):
    """RMSD with a non-negative least-squares scale, written out independently of esfit."""
    s = model(p)
    a = max(float(s @ d) / float(s @ s), 0.0)
    return float(np.sqrt(np.mean((a * s - d) ** 2)))


# ---------------------------------------------------------------------------------------
# B182: NaN and Inf
# ---------------------------------------------------------------------------------------

TRUE_G = np.array([0.4, 1.1])


def _gauss_data(seed=3):
    return 2.0 * _gauss(TRUE_G) + 0.02 * np.random.default_rng(seed).standard_normal(X.size)


@pytest.mark.parametrize('method', ['auto', 'lm', 'simplex', 'levmar', 'trf', 'swarm', 'genetic',
                                    'montecarlo', 'grid', 'global'])
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_b182_nonfinite_data_is_rejected(method, bad):
    # was: the start point returned as the fit (lm and the population methods with success=True)
    d = _gauss_data()
    d[7] = bad
    opt = FitOptions(method=method, seed=1, max_iter=40, grid_points=5, mc_samples=30)
    with pytest.raises(ValueError, match=r'data contains 1 non-finite value.*index 7'):
        esfit(d, _gauss, [-0.5, 1.6], vary=[2.5, 1.0], options=opt)


def test_b182_nonfinite_data_block_is_named():
    d = [_gauss_data(), _gauss_data(4)[:200].copy()]
    d[1][11] = np.nan
    model = lambda p: [_gauss(p), _gauss(p)[:200]]
    with pytest.raises(ValueError, match=r'block 1 at flat index 11'):
        esfit(d, model, [0.0, 1.5], vary=[2.0, 1.0], options=FitOptions(method='levmar'))


def _nan_beyond(p):
    """NaN (no exception) for p[0] > 1.2; the true parameters and the start are finite."""
    return _gauss(p) if p[0] < 1.2 else np.full(X.size, np.nan)


@pytest.mark.parametrize('method', ['swarm', 'global', 'grid', 'montecarlo', 'genetic'])
def test_b182_model_nan_is_a_failed_evaluation(method):
    # was: np.argmin took the first NaN for the best point; swarm and global returned a NaN
    # fit, grid returned the start point, all with success=True and n_failed_evals=0
    d = _gauss_data()
    p0 = [-0.5, 1.6]
    opt = FitOptions(method=method, seed=1, max_iter=100, grid_points=9, mc_samples=100)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = esfit(d, _nan_beyond, p0, vary=[2.5, 1.0], options=opt)
    assert r.n_failed_evals > 0
    assert np.isfinite(r.rmsd) and np.all(np.isfinite(r.fit))
    assert r.pfit[0] < 1.2                                   # not in the NaN region
    assert r.rmsd < 0.5 * _own_rmsd(_gauss, p0, d)           # better than the start (0.40)
    assert r.rmsd == pytest.approx(_own_rmsd(_gauss, r.pfit, d), rel=1e-9)
    if method in ('swarm', 'global'):
        # the minimum is where the data were made, within a few standard errors (0.0022)
        np.testing.assert_allclose(r.pfit, TRUE_G, atol=0.02)


def test_b182_model_nan_warns_once():
    d = _gauss_data()
    with pytest.warns(RuntimeWarning, match='non-finite'):
        esfit(d, _nan_beyond, [-0.5, 1.6], vary=[2.5, 1.0],
              options=FitOptions(method='grid', grid_points=9))


@pytest.mark.parametrize('method', ['simplex', 'lm', 'swarm', 'grid', 'montecarlo', 'genetic', 'global'])
def test_b182_model_always_nan_raises(method):
    # was: success=True with pfit = p0 and rmsd = nan (population methods, lm)
    d = _gauss_data()
    opt = FitOptions(method=method, seed=1, max_iter=20, grid_points=4, mc_samples=20)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='not finite'):
            esfit(d, lambda p: np.full(X.size, np.nan), [-0.5, 1.6], vary=[2.5, 1.0], options=opt)


# ---------------------------------------------------------------------------------------
# B183: simplex on a bound that is not a minimum
# ---------------------------------------------------------------------------------------

XS = np.linspace(-10, 10, 401)


def _dgauss(p):
    u = (XS - p[0]) / p[1]
    return -u * np.exp(-u * u / 2)


TRUE_D = np.array([0.7, 1.3])
DATA_D = 3.0 * _dgauss(TRUE_D)           # noise-free: the minimum is RMSD = 0 at TRUE_D


@pytest.mark.parametrize('method', ['simplex', 'auto'])
@pytest.mark.parametrize('start', [[2.515, 2.996], [-1.034, 2.891], [2.506, 2.942]])
def test_b183_simplex_leaves_a_bound_that_is_not_a_minimum(method, start):
    # was: [0.7004, 3.0] with RMSD 0.562 and success=True, although the RMSD falls going
    # into the box (slope -0.12 per unit width)
    r = esfit(DATA_D, _dgauss, start, lb=[-2.0, 0.5], ub=[3.0, 3.0],
              options=FitOptions(method=method, compute_uncertainties=False))
    assert r.algorithm == 'simplex'
    assert r.success
    np.testing.assert_allclose(r.pfit, TRUE_D, atol=2e-3)
    assert r.rmsd < 1e-3
    assert 'restart' in r.message


def test_b183_minimum_on_a_bound_is_kept():
    # the best position lies beyond the box (0.7 > 0.5): the constrained minimum has p0 on
    # its bound and the width at the minimum of the one-dimensional cut (independent search)
    from scipy.optimize import minimize_scalar
    lb, ub = [-2.0, 0.5], [0.5, 3.0]
    cut = minimize_scalar(lambda w: _own_rmsd(_dgauss, [0.5, w], DATA_D), bounds=(0.5, 3.0),
                          method='bounded', options={'xatol': 1e-10})
    for start in ([-1.853, 2.843], [-1.39, 2.769], [0.0, 1.0]):
        # was (first two starts): [0.5, 3.0], RMSD 0.564, success=True
        r = esfit(DATA_D, _dgauss, start, lb=lb, ub=ub,
                  options=FitOptions(method='simplex', compute_uncertainties=False))
        assert r.success
        np.testing.assert_allclose(r.pfit, [0.5, cut.x], atol=2e-3)
        assert r.rmsd == pytest.approx(cut.fun, abs=1e-4)


def test_b183_interior_fit_is_not_restarted():
    # a fit that ends inside the box takes the path it always took: one Nelder-Mead run,
    # counted independently here with SciPy on the same simplex
    from scipy.optimize import minimize
    lb, ub = np.array([-2.0, 0.5]), np.array([3.0, 3.0])
    start = np.array([0.2, 1.0])
    r = esfit(DATA_D, _dgauss, start, lb=lb, ub=ub,
              options=FitOptions(method='simplex', compute_uncertainties=False))
    np.testing.assert_allclose(r.pfit, TRUE_D, atol=2e-3)
    assert 'restart' not in r.message
    s0 = 2 * (start - lb) / (ub - lb) - 1
    simplex = np.array([s0, s0 + [0.2, 0.0], s0 + [0.0, 0.2]])
    ref = minimize(lambda s: _own_rmsd(_dgauss, np.clip(lb + (ub - lb) * (s + 1) / 2, lb, ub), DATA_D),
                   s0, method='Nelder-Mead',
                   options={'xatol': 1e-4, 'fatol': FitOptions().tol_fun, 'adaptive': True,
                            'initial_simplex': simplex, 'maxiter': FitOptions().max_iter})
    # esfit adds the start evaluation and the final one (served from memory or not)
    assert ref.nfev <= r.n_evaluations <= ref.nfev + 2


# ---------------------------------------------------------------------------------------
# B184: fitstats with target='int'/'diff' and global fits
# ---------------------------------------------------------------------------------------

XL = np.linspace(-8, 8, 161)


def _dlor(p, c=0.0, x=XL):
    u = (x - p[0] - c) / p[1]
    return -2 * u / (1 + u * u) ** 2


TRUE_L = np.array([0.5, 1.4])
P0_L, VARY_L = [0.3, 1.7], [2.0, 1.0]


def _target_matrix(n, target):
    """The linear map of the target transformation, written out as a matrix."""
    if target == 'int':
        return np.tril(np.ones((n, n)))                     # cumulative sum
    return np.eye(n) - np.eye(n, k=-1)                      # first difference, r[-1] = 0


@pytest.mark.parametrize('target', ['int', 'diff'])
def test_b184_profile_linear_model_matches_analytic_interval(target):
    # y = X b + noise, fitted by minimizing |T (X b - y)|^2: b_hat = (X'T'TX)^-1 X'T'T y, so
    # cov(b_hat) = sigma^2 A^-1 X'T'(TT')TX A^-1 exactly. The profile interval of a linear
    # model must be b_hat +/- 1.96 sd. Was: 0.03 to 0.3 of that ('int'), unbounded ('diff').
    n, sigma = 400, 0.2
    x = np.linspace(0, 1, n)
    Xd = np.column_stack([np.sin(7 * x), np.exp(-3 * x)])
    b_true = np.array([1.0, -2.0])
    y = Xd @ b_true + sigma * np.random.default_rng(5).standard_normal(n)
    T = _target_matrix(n, target)
    TX = T @ Xd
    A_inv = np.linalg.inv(TX.T @ TX)
    b_hat = A_inv @ TX.T @ (T @ y)
    sd = np.sqrt(np.diag(sigma ** 2 * A_inv @ TX.T @ (T @ T.T) @ TX @ A_inv))

    opt = FitOptions(method='levmar', autoscale='none', target=target)
    model = lambda p: Xd @ np.asarray(p)
    r = esfit(y, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt)
    np.testing.assert_allclose(r.pfit, b_hat, atol=1e-4 * sd.min())
    prof = profile_likelihood(r, y, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt)
    assert np.all(np.isfinite(prof.ci))
    half = (prof.ci[:, 1] - prof.ci[:, 0]) / 2
    center = prof.ci.mean(axis=1)
    # the noise level is estimated from 400 points (3.5 % standard error)
    np.testing.assert_allclose(half / (1.96 * sd), 1.0, atol=0.13)
    np.testing.assert_allclose(center, b_hat, atol=0.05 * sd.min())


def _coverage(make_data, model, opt, n_sets, seed):
    rng = np.random.default_rng(seed)
    hit = np.zeros(2)
    widths, fits = [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _ in range(n_sets):
            d = make_data(rng)
            r = esfit(d, model, P0_L, vary=VARY_L, options=opt)
            q = profile_likelihood(r, d, model, P0_L, vary=VARY_L, options=opt)
            hit += (q.ci[:, 0] < TRUE_L) & (TRUE_L < q.ci[:, 1])
            widths.append(q.ci[:, 1] - q.ci[:, 0])
            fits.append(r.pfit)
    sd = np.std(fits, axis=0, ddof=1)                # Monte Carlo scatter of the fitted values
    return hit / n_sets, np.mean(widths, axis=0) / (2 * 1.96 * sd)


def _assert_calibrated(cover, rel_width, n_sets):
    # 95 % intervals: the binomial standard error at 150 sets is 0.018
    assert np.all(cover >= 0.88), cover
    assert np.all(cover < 1.0) or n_sets < 100, cover
    # mean width against 2 * 1.96 * the scatter of the fitted values (7 % Monte Carlo error)
    assert np.all((rel_width > 0.75) & (rel_width < 1.3)), rel_width


@pytest.mark.parametrize('target', ['int', 'diff'])
def test_b184_profile_coverage_int_diff(target):
    # was: 'int' covered 34 % and 2 % (width 0.29 and 0.03 of the right one);
    # 'diff' 100 %, with intervals open on both sides
    opt = FitOptions(method='levmar', target=target)
    make = lambda rng: 2.5 * _dlor(TRUE_L) + 0.1 * rng.standard_normal(XL.size)
    cover, rel_width = _coverage(make, _dlor, opt, 150, seed=21)
    _assert_calibrated(cover, rel_width, 150)


X2 = np.linspace(-8, 8, 97)


@pytest.mark.parametrize('case', ['unequal', 'equal', 'weighted'])
def test_b184_profile_coverage_global_fit(case):
    # two spectra with amplitudes 1 and 30 and noise 0.05 and 1.0
    # was: equal lengths were read as one data set with one scale (open intervals);
    # unequal lengths raised NumPy's "inhomogeneous shape" error
    x2 = X2 if case == 'unequal' else XL
    model = lambda p: [_dlor(p), _dlor(p, 1.0, x2)]
    opt = FitOptions(method='levmar', weights=[1.0, 0.05] if case == 'weighted' else None)
    make = lambda rng: [_dlor(TRUE_L) + 0.05 * rng.standard_normal(XL.size),
                        30 * _dlor(TRUE_L, 1.0, x2) + 1.0 * rng.standard_normal(x2.size)]
    cover, rel_width = _coverage(make, model, opt, 150, seed=22)
    _assert_calibrated(cover, rel_width, 150)


@pytest.mark.parametrize('case', ['unequal', 'equal'])
def test_b184_bootstrap_global_fit(case):
    # was: 16 times too wide for equal lengths (one common scale), an error for unequal ones
    x2 = X2 if case == 'unequal' else XL
    model = lambda p: [_dlor(p), _dlor(p, 1.0, x2)]
    opt = FitOptions(method='levmar', weights=[1.0, 0.05])
    make = lambda rng: [_dlor(TRUE_L) + 0.05 * rng.standard_normal(XL.size),
                        30 * _dlor(TRUE_L, 1.0, x2) + 1.0 * rng.standard_normal(x2.size)]
    rng = np.random.default_rng(23)
    fits = [esfit(make(rng), model, P0_L, vary=VARY_L,
                  options=FitOptions(method='levmar', weights=[1.0, 0.05], compute_uncertainties=False)).pfit
            for _ in range(200)]
    sd = np.std(fits, axis=0, ddof=1)                # truth: scatter over 200 noise realizations
    d = make(rng)
    r = esfit(d, model, P0_L, vary=VARY_L, options=opt)
    boot = residual_bootstrap(r, d, model, P0_L, vary=VARY_L, options=opt, n_boot=300, seed=1)
    assert boot.n_failed == 0
    np.testing.assert_allclose(boot.pstd / sd, 1.0, atol=0.3)
    assert np.all((boot.ci[:, 0] < r.pfit) & (r.pfit < boot.ci[:, 1]))


def test_b184_mcmc_int_target_samples_the_white_noise_posterior():
    # linear model, known sigma, flat prior: the posterior is Gaussian with the ordinary
    # least-squares mean and covariance sigma^2 (X'X)^-1, whatever target the fit used.
    # was: the sum of squares of the integrated residuals as -2 log L (sd 4 to 30 times off)
    pytest.importorskip('emcee')
    n, sigma = 200, 0.2
    x = np.linspace(0, 1, n)
    Xd = np.column_stack([np.sin(7 * x), np.exp(-3 * x)])
    y = Xd @ np.array([1.0, -2.0]) + sigma * np.random.default_rng(8).standard_normal(n)
    cov = sigma ** 2 * np.linalg.inv(Xd.T @ Xd)
    b_ols = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)
    sd = np.sqrt(np.diag(cov))
    opt = FitOptions(method='levmar', autoscale='none', target='int')
    model = lambda p: Xd @ np.asarray(p)
    r = esfit(y, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = mcmc(r, y, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt, sigma=sigma,
                   n_steps=1500, seed=2)
    np.testing.assert_allclose(res.samples.std(axis=0) / sd, 1.0, atol=0.15)
    np.testing.assert_allclose(res.median, b_ols, atol=0.3 * sd.min())
    # and with sigma estimated from the fit (7 % standard error of sigma at 200 points, x 3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = mcmc(r, y, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt, n_steps=1500, seed=2)
    assert res.sigma == pytest.approx(sigma, rel=0.2)
    np.testing.assert_allclose(res.samples.std(axis=0) / sd, 1.0, atol=0.3)


def test_b184_mcmc_global_fit_uses_each_blocks_noise():
    # two blocks, linear in b, noise 0.05 and 2.0: the posterior is Gaussian with the
    # weighted-least-squares mean and covariance (sum_b X_b'X_b / sigma_b^2)^-1
    # was: the blocks were read as one data set (equal lengths) or raised (unequal lengths)
    pytest.importorskip('emcee')
    rng = np.random.default_rng(9)
    xa, xb = np.linspace(0, 1, 150), np.linspace(0, 1, 90)
    Xa = np.column_stack([np.sin(7 * xa), np.exp(-3 * xa)])
    Xb = np.column_stack([np.cos(5 * xb), xb])
    sig = np.array([0.05, 2.0])
    b_true = np.array([1.0, -2.0])
    d = [Xa @ b_true + sig[0] * rng.standard_normal(xa.size),
         Xb @ b_true + sig[1] * rng.standard_normal(xb.size)]
    H = Xa.T @ Xa / sig[0] ** 2 + Xb.T @ Xb / sig[1] ** 2
    b_wls = np.linalg.solve(H, Xa.T @ d[0] / sig[0] ** 2 + Xb.T @ d[1] / sig[1] ** 2)
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    opt = FitOptions(method='levmar', autoscale='none')
    model = lambda p: [Xa @ np.asarray(p), Xb @ np.asarray(p)]
    r = esfit(d, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = mcmc(r, d, model, [0.5, -1.0], vary=[5.0, 5.0], options=opt, n_steps=1500, seed=3)
    np.testing.assert_allclose(res.sigma, sig, rtol=0.25)
    np.testing.assert_allclose(res.samples.std(axis=0) / sd, 1.0, atol=0.3)
    np.testing.assert_allclose(res.median, b_wls, atol=0.5 * sd.min())


def test_b184_global_result_needs_the_block_data():
    model = lambda p: [_dlor(p), _dlor(p, 1.0)]
    rng = np.random.default_rng(1)
    d = [_dlor(TRUE_L) + 0.05 * rng.standard_normal(XL.size),
         _dlor(TRUE_L, 1.0) + 0.05 * rng.standard_normal(XL.size)]
    r = esfit(d, model, P0_L, vary=VARY_L, options=FitOptions(method='levmar'))
    with pytest.raises(ValueError, match='global fit'):
        profile_likelihood(r, np.array(d), model, P0_L, vary=VARY_L, options=FitOptions(method='levmar'))


def test_b184_plain_fit_keeps_the_classical_threshold():
    # single data set, target='fcn': nothing is calibrated, and a linear model gives the
    # classical interval b_hat +/- z * s * sqrt([(X'X)^-1]_jj) exactly, as before
    n = 120
    x = np.linspace(0, 1, n)
    Xd = np.column_stack([np.ones(n), x])
    y = Xd @ np.array([1.0, 2.0]) + 0.1 * np.random.default_rng(1).standard_normal(n)
    b = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)
    s2 = float(np.sum((Xd @ b - y) ** 2)) / (n - 2)
    se = np.sqrt(s2 * np.diag(np.linalg.inv(Xd.T @ Xd)))
    opt = FitOptions(method='levmar', autoscale='none', target='fcn')
    model = lambda p: Xd @ np.asarray(p)
    r = esfit(y, model, [0.5, 1.5], vary=[2.0, 2.0], options=opt)
    prof = profile_likelihood(r, y, model, [0.5, 1.5], vary=[2.0, 2.0], options=opt)
    if getattr(prof, 'calibration', None) is not None:       # field added with B184
        np.testing.assert_array_equal(prof.calibration, [1.0, 1.0])
    from scipy.stats import chi2
    z = np.sqrt(chi2.ppf(0.95, 1))
    np.testing.assert_allclose(prof.ci, np.column_stack([b - z * se, b + z * se]), rtol=2e-3)


# ---------------------------------------------------------------------------------------
# R4-15: autoscale='maxabs' is a biased estimator on noisy data (documented, warned)
# ---------------------------------------------------------------------------------------

def test_r4_15_maxabs_bias_is_in_the_estimator_and_is_warned():
    # the same 120 data sets fitted with both scalings; truth: the parameters they were made with
    rng = np.random.default_rng(7)
    x = np.linspace(-10, 10, 201)

    def model(p):
        u = (x - p[0]) / p[1]
        return -u * np.exp(-u * u / 2)

    true = np.array([0.7, 1.3])
    sets = [model(true) + 0.1 * rng.standard_normal(x.size) for _ in range(120)]
    fits = {}
    for auto in ('lsq', 'maxabs'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = [esfit(d, model, [0.6, 1.4], vary=[2.0, 1.0],
                         options=FitOptions(method='levmar', autoscale=auto)) for d in sets]
        p = np.array([r.pfit for r in res])
        fits[auto] = ((p.mean(axis=0) - true) / p.std(axis=0, ddof=1),
                      np.mean([r.scale for r in res]),
                      np.mean([(r.ci95[1, 0] < true[1]) & (true[1] < r.ci95[1, 1]) for r in res]))
    z_lsq, scale_lsq, cover_lsq = fits['lsq']
    z_max, scale_max, cover_max = fits['maxabs']
    assert np.all(np.abs(z_lsq) < 0.4) and abs(scale_lsq - 1) < 0.02 and cover_lsq > 0.88
    # maxabs: scale 28 % too large, width 2.5 standard deviations too small, position unbiased
    assert scale_max > 1.15
    assert z_max[1] < -1.5 and abs(z_max[0]) < 0.4
    assert cover_max < 0.85
    # so a fit that reports uncertainties with it says so (was: silent) ...
    with pytest.warns(UserWarning, match="autoscale='maxabs' takes the scale"):
        esfit(sets[0], model, [0.6, 1.4], vary=[2.0, 1.0],
              options=FitOptions(method='levmar', autoscale='maxabs'))
    # ... and the default scaling does not warn
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        esfit(sets[0], model, [0.6, 1.4], vary=[2.0, 1.0], options=FitOptions(method='levmar'))

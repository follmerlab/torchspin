"""Exact derivatives together with parameter transforms, multi-start and global fits, and the
default correction of the error bars for correlated noise."""
import sys
from dataclasses import replace

import numpy as np
import pytest

from torchspin import Experiment, FitOptions, FitResult, Options, SpinSystem, esfit, pepper


from torchspin.fitstats import correlation_corrected, effective_sample_size

E = sys.modules['torchspin.esfit']
X = np.linspace(-5, 5, 400)


def _gauss(p):
    return np.exp(-0.5 * ((X - p[0]) / p[1]) ** 2)


def _ar1(n, rho, rng, sd=0.05):
    e = rng.standard_normal(n + 200)
    for i in range(1, e.size):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho ** 2) * e[i]
    return sd * e[200:]


@pytest.fixture(scope='module')
def cu():
    exp = Experiment(mwFreq=9.5, Range=[280, 350], nPoints=300, Harmonic=1)
    opt = Options(GridSize=[11, 3])
    _, y = pepper(SpinSystem(S=0.5, g=[2.05, 2.05, 2.25], lwpp=[1.5, 0.0]), exp, opt)
    y = np.asarray(y)
    y = y + 0.01 * np.abs(y).max() * np.random.default_rng(0).standard_normal(y.size)
    p0 = {'Sys': SpinSystem(S=0.5, g=[2.05, 2.05, 2.24], lwpp=[2.0, 0.0]), 'Exp': exp, 'Opt': opt}
    lb = {'Sys': {'g': [[2.05, 2.05, 2.20]], 'lwpp': [0.5, 0.0]}}
    ub = {'Sys': {'g': [[2.05, 2.05, 2.30]], 'lwpp': [4.0, 0.0]}}
    return y, p0, lb, ub


@pytest.mark.parametrize('kind', ['log', 'softplus'])
def test_exact_jacobian_in_transformed_coordinates(cu, kind):
    y, p0, lb, ub = cu
    from torchspin._fit_transforms import TransformedParameterHandler
    h = TransformedParameterHandler(E.ParameterHandler(p0, lb=lb, ub=ub), {'Sys.lwpp[0]': kind})
    w = E.ModelWrapper(pepper, p0, y.size)
    u = h.to_vector(p0)
    assert E._use_exact_jacobian(u, w, h)
    s, J = E._exact_model_jacobian(u, w, h)
    np.testing.assert_allclose(s, w(u, h), atol=1e-9 * np.abs(s).max())
    for i in range(u.size):
        d = np.zeros(u.size)
        d[i] = 1e-5
        fd = (w(u + d, h) - w(u - d, h)) / 2e-5
        np.testing.assert_allclose(J[:, i], fd, atol=2e-4 * np.abs(fd).max())


@pytest.mark.filterwarnings('ignore:esfit .lm.. the residuals do not change')      # far Sobol starts
def test_lm_with_transform_and_multistart_reaches_the_plain_minimum(cu):
    y, p0, lb, ub = cu
    plain = esfit(y, pepper, p0, lb=lb, ub=ub)
    assert plain.algorithm == 'lm'
    for opt in (FitOptions(transforms={'Sys.lwpp[0]': 'log'}), FitOptions(n_starts=3, seed=1)):
        res = esfit(y, pepper, p0, lb=lb, ub=ub, options=opt)
        assert res.algorithm == 'lm' and np.isfinite(res.pstd).all()
        np.testing.assert_allclose(res.pfit, plain.pfit, rtol=1e-4)
        np.testing.assert_allclose(res.pstd, plain.pstd, rtol=0.02)


def test_global_fit_auto_and_lm():
    rng = np.random.default_rng(3)
    data = [2.0 * _gauss([0.5, 1.2]) + 0.01 * rng.standard_normal(X.size),
            (0.7 * _gauss([0.5, 1.2]) + 0.01 * rng.standard_normal(X.size)).reshape(4, 100)]

    def model(p):
        return [_gauss(p), _gauss(p).reshape(4, 100)]
    for method in ('auto', 'lm'):
        res = esfit(data, model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(method=method))
        np.testing.assert_allclose(res.pfit, [0.5, 1.2], atol=0.01)


@pytest.mark.parametrize('target', ['fcn', 'int', 'diff'])
def test_block_target_adjoint(target):
    rng = np.random.default_rng(0)
    r, v = rng.standard_normal(12), rng.standard_normal(12)
    for shape in ((12,), (3, 4)):
        Tr = E._apply_target_transform_rows(r, target, shape)
        Tv = E._target_transform_adjoint_rows(v[:, None], target, shape)[:, 0]
        assert np.dot(Tr, v) == pytest.approx(np.dot(r, Tv))
        np.testing.assert_allclose(E._undo_target_transform_rows(Tr[:, None], target, shape)[:, 0], r, atol=1e-13)


@pytest.mark.parametrize('target', ['fcn', 'int'])
def test_global_uncertainty_equals_single_fit_of_the_same_data(target):
    """One block is the plain fit; a block with weight 0 adds no information."""
    y = _gauss([0.5, 1.2]) + 0.02 * np.random.default_rng(5).standard_normal(X.size)
    opt = FitOptions(method='levmar', autoscale='none', target=target)
    one = esfit(y, _gauss, [0.4, 1.1], vary=[1.0, 0.5], options=opt)
    blk = esfit([y], lambda p: [_gauss(p)], [0.4, 1.1], vary=[1.0, 0.5], options=opt)
    np.testing.assert_allclose(blk.pstd, one.pstd, rtol=1e-6)
    assert blk.n_eff == pytest.approx(one.n_eff)


def test_correlated_noise_is_the_default_and_covers():
    rng = np.random.default_rng(11)
    opt = FitOptions(method='levmar')
    hit, hit_iid = [], []
    for _ in range(60):
        y = _gauss([0.3, 1.0]) + _ar1(X.size, 0.8, rng)
        res = esfit(y, _gauss, [0.2, 1.1], vary=[1.0, 0.5], options=opt)
        iid = esfit(y, _gauss, [0.2, 1.1], vary=[1.0, 0.5], options=replace(opt, correlated_noise=False))
        np.testing.assert_array_equal(res.pfit, iid.pfit)
        assert iid.n_eff == y.size and res.n_eff == pytest.approx(effective_sample_size(res.residuals))
        np.testing.assert_allclose(res.pstd, iid.pstd * np.sqrt(y.size / res.n_eff))
        np.testing.assert_allclose(correlation_corrected(iid).pstd, res.pstd)
        np.testing.assert_allclose(correlation_corrected(res).pstd, res.pstd)      # not twice
        for r, h in ((res, hit), (iid, hit_iid)):
            h.append((r.ci95[:, 0] <= [0.3, 1.0]) & ([0.3, 1.0] <= r.ci95[:, 1]))
    assert np.mean(hit) > 0.8 and np.mean(hit_iid) < 0.7


def test_white_noise_error_bars_hardly_change():
    y = _gauss([0.3, 1.0]) + 0.05 * np.random.default_rng(2).standard_normal(X.size)
    res = esfit(y, _gauss, [0.2, 1.1], vary=[1.0, 0.5], options=FitOptions(method='levmar'))
    assert 0.7 * y.size < res.n_eff <= y.size


def test_n_eff_survives_save_and_load(tmp_path):
    y = _gauss([0.3, 1.0]) + _ar1(X.size, 0.8, np.random.default_rng(4))
    res = esfit(y, _gauss, [0.2, 1.1], vary=[1.0, 0.5], options=FitOptions(method='levmar'))
    res.save(tmp_path / 'r.json')
    assert FitResult.load(tmp_path / 'r.json').n_eff == res.n_eff

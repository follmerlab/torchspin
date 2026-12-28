"""Fits must not depend on the units of the parameters or of the data (B157, B158, B159)."""
import warnings

import numpy as np
import pytest

from torchspin.esfit import FitOptions, esfit

T = np.linspace(0., 1., 300)
NOISE = 0.01 * np.random.default_rng(3).standard_normal(300)
DATA = np.exp(-((T - 0.5) / 0.1) ** 2) + NOISE


def _fit(width_unit=1.0, data_unit=1.0, model_unit=1.0, start=(0.46, 0.14), y=DATA, **kw):
    """Gaussian of center p0 and width p1 * width_unit; returns values and errors in units of 1."""
    def model(p):
        return model_unit * np.exp(-((T - p[0]) / (p[1] / width_unit)) ** 2)
    u = np.array([1.0, width_unit])
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*ended on a bound.*')
        r = esfit(data_unit * y, model, np.array(start) * u, lb=np.array([0.3, 0.02]) * u, ub=np.array([0.7, 0.3]) * u,
                  options=FitOptions(**kw))
    return r, r.pfit / u, r.pstd / u


@pytest.mark.parametrize('unit', [1e-9, 1e-5, 1e5, 1e8, 1e12])
def test_error_bars_do_not_depend_on_parameter_units(unit):
    ref = _fit()
    r, p, sd = _fit(width_unit=unit)
    assert np.allclose(p, ref[1], rtol=1e-3)
    assert np.allclose(sd, ref[2], rtol=1e-2)
    assert np.allclose(r.corr, ref[0].corr, atol=1e-2)


@pytest.mark.parametrize('method', ['lm', 'simplex', 'levmar', 'trf', 'lbfgsb', 'powell'])
@pytest.mark.parametrize('unit', [1e-9, 1e8])
def test_every_local_method_fits_small_and_large_parameters(method, unit):
    ref = _fit(method='lm')
    r, p, sd = _fit(width_unit=unit, method=method)
    assert r.success
    assert np.allclose(p, ref[1], rtol=2e-3)
    assert np.allclose(sd, ref[2], rtol=2e-2)


@pytest.mark.parametrize('method', ['lm', 'simplex', 'levmar', 'trf', 'lbfgsb', 'powell', 'swarm'])
@pytest.mark.parametrize('autoscale', ['lsq', 'maxabs', 'none'])
def test_every_method_fits_small_data(method, autoscale):
    kw = dict(method=method, autoscale=autoscale, seed=1)
    model_unit = 1e-6 if autoscale == 'none' else 1.0
    ref = _fit(**kw)
    r, p, sd = _fit(data_unit=1e-6, model_unit=model_unit, **kw)
    assert np.allclose(p, ref[1], rtol=2e-3)
    assert np.allclose(sd, ref[2], rtol=2e-2)
    assert r.scale == pytest.approx(ref[0].scale * 1e-6 / model_unit, rel=2e-3)


@pytest.mark.parametrize('autoscale', ['lsq', 'maxabs'])
def test_autoscale_of_a_model_with_a_small_amplitude(autoscale):
    y = np.exp(-((T - 0.5) / 0.1) ** 2)
    r, p, _ = _fit(data_unit=1e-7, model_unit=1e-7, y=y, autoscale=autoscale)
    assert r.scale == pytest.approx(1.0, rel=1e-5)
    assert np.allclose(p, [0.5, 0.1], rtol=1e-5)


def test_scaled_error_bars_match_the_scatter_of_repeated_fits():
    """Independent of any formula: a rate of 1e8 next to a parameter of order 1."""
    rng = np.random.default_rng(0)
    y0 = np.exp(-((T - 0.5) / 0.1) ** 2)
    fits = [_fit(width_unit=1e8, y=y0 + 0.01 * rng.standard_normal(300), method='trf') for _ in range(60)]
    scatter = np.std([f[1] for f in fits], axis=0, ddof=1)
    assert np.allclose(np.mean([f[2] for f in fits], axis=0), scatter, rtol=0.3)


def test_parameters_on_a_bound_are_still_reported():
    y = np.exp(-((T - 0.5) / 0.1) ** 2) + NOISE
    with pytest.warns(UserWarning, match='ended on a bound'):
        r = esfit(y, lambda p: np.exp(-((T - p[0]) / (p[1] * 1e9)) ** 2), np.array([0.48, 5e-11]),
                  lb=np.array([0.3, 2e-11]), ub=np.array([0.7, 8e-11]), options=FitOptions(method='trf'))
    assert np.isnan(r.pstd[1]) and np.isfinite(r.pstd[0])


def test_undetermined_combination_is_nan_not_zero():
    """Only p1 + p2 is determined: neither has an error bar, p0 keeps its own."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = esfit(DATA, lambda p: np.exp(-((T - p[0]) / (p[1] + p[2])) ** 2), np.array([0.48, 0.05, 0.05]),
                  lb=np.array([0.3, 0.01, 0.01]), ub=np.array([0.7, 0.2, 0.2]), options=FitOptions(method='trf'))
    from torchspin._lm import scaled_inverse
    J = np.column_stack([np.sin(T), T, 1e8 * T])
    inv = scaled_inverse(J)
    assert np.isfinite(inv[0, 0]) and np.isnan(inv[1:, 1:]).all()
    assert np.isfinite(r.pstd[0])
    assert not np.any(r.pstd[1:] < 1e-3)


def test_joint_fit_errors_do_not_depend_on_energy_units():
    from torchspin._lm import scaled_inverse
    rng = np.random.default_rng(5)
    J = rng.standard_normal((50, 3)) @ np.array([[1, .5, 0], [0, 1, .9], [0, 0, 1.]])
    unit = np.array([1.0, 3e4, 1e-9])
    ref = np.linalg.inv(J.T @ J)
    assert np.allclose(scaled_inverse(J * unit) * np.outer(unit, unit), ref, rtol=1e-9)

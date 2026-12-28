"""Tests for global (multi-dataset) fits in esfit: data and model as lists of blocks."""

import warnings

import numpy as np
import pytest
import torch

from torchspin import esfit, FitOptions, FitResult

# cheap analytic models --------------------------------------------------------
X = np.linspace(-5, 5, 201)
_NOISE = 0.01 * np.random.default_rng(0).standard_normal(X.size)


def gauss(x, c, w):
    return np.exp(-0.5 * ((x - c) / w) ** 2)


def line_model(p):
    return gauss(X, p[0], p[1])


DATA = 3.0 * line_model([0.5, 1.2]) + _NOISE

_FIELDS = ('pfit', 'pstd', 'ci95', 'cov', 'corr', 'rmsd', 'ssr', 'scale',
           'fit', 'fit_raw', 'residuals', 'baseline', 'n_evaluations', 'r_squared')


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list):
        a = a[0] if len(a) == 1 else a
    if isinstance(b, list):
        b = b[0] if len(b) == 1 else b
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# single block -------------------------------------------------------------------

@pytest.mark.parametrize('method', ['levmar', 'simplex', 'trf'])
@pytest.mark.parametrize('baseline', [-1, 1])
def test_single_block_list_matches_single_array_bitwise(method, baseline):
    opt = FitOptions(method=method, baseline=baseline, max_iter=300)
    ref = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=opt)
    res = esfit([DATA], lambda p: [line_model(p)], [0.0, 1.0], vary=[2.0, 0.5], options=opt)
    for name in _FIELDS:
        assert _same(getattr(ref, name), getattr(res, name)), name
    assert ref.rmsd_blocks is None
    assert res.rmsd_blocks == [res.rmsd]


def test_plain_list_of_numbers_is_one_array():
    ref = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(method='levmar'))
    res = esfit(DATA.tolist(), line_model, [0.0, 1.0], vary=[2.0, 0.5],
                options=FitOptions(method='levmar'))
    assert np.array_equal(ref.pfit, res.pfit)
    assert res.rmsd_blocks is None and isinstance(res.fit, np.ndarray)


# duplicated block: same fit, twice the information ------------------------------

@pytest.mark.parametrize('method', ['levmar', 'trf'])
def test_duplicate_block_reduces_pstd_by_sqrt2(method):
    opt = FitOptions(method=method)
    one = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=opt)
    two = esfit([DATA, DATA], lambda p: [line_model(p), line_model(p)], [0.0, 1.0],
                vary=[2.0, 0.5], options=opt)
    np.testing.assert_allclose(two.pfit, one.pfit, rtol=1e-9)
    np.testing.assert_allclose(two.rmsd, one.rmsd, rtol=1e-9)
    # HC1: cov = (J'J)^-1 J' diag(r^2) J (J'J)^-1 * n / (n - p); doubling the
    # rows halves the sandwich and changes the dof factor n / (n - p)
    n, k = DATA.size, 2
    hc1 = np.sqrt((2 * n / (2 * n - k)) / (n / (n - k)))
    np.testing.assert_allclose(two.pstd, one.pstd / np.sqrt(2) * hc1, rtol=1e-6)
    assert len(two.fit) == 2 and two.fit[0].shape == DATA.shape


# two blocks: shared and per-block parameters, per-block scale and baseline -------

X1 = np.linspace(300, 360, 241)        # "X-band" field axis
X2 = np.linspace(1150, 1250, 301)      # "Q-band" field axis
H1, H2 = 9.0 * 35.7, 34.0 * 35.7       # line position = h nu / g (arbitrary units)


def two_freq_model(p):
    g, w1, w2 = p
    return [gauss(X1, H1 / g, w1), gauss(X2, H2 / g, w2)]


TRUE = np.array([0.98, 2.0, 5.0])
TWO_DATA = [2.0 * two_freq_model(TRUE)[0] + 0.3,
            7.0 * two_freq_model(TRUE)[1] - 1.0 + 0.5 * np.linspace(0, 1, X2.size)]


@pytest.mark.parametrize('method', ['levmar', 'simplex'])
def test_two_blocks_recover_shared_and_block_parameters(method):
    res = esfit(TWO_DATA, two_freq_model, [0.975, 2.5, 4.0], lb=[0.96, 0.5, 1.0], ub=[1.0, 5.0, 10.0],
                options=FitOptions(method=method, baseline=1, max_iter=2000, tol_fun=1e-12))
    np.testing.assert_allclose(res.pfit, TRUE, rtol=1e-5)
    np.testing.assert_allclose(res.scale, [2.0, 7.0], rtol=1e-5)
    np.testing.assert_allclose(res.baseline[0], 0.3, atol=1e-5)
    np.testing.assert_allclose(res.baseline[1], -1.0 + 0.5 * np.linspace(0, 1, X2.size), atol=1e-5)
    assert res.rmsd < 1e-5 and len(res.rmsd_blocks) == 2
    assert [r.shape for r in res.residuals] == [X1.shape, X2.shape]
    assert res.n_data == X1.size + X2.size


def test_weights_scale_invariant_and_zero_weight_equals_other_block_alone():
    other = 3.0 * line_model([-1.0, 0.8]) + _NOISE[::-1]       # inconsistent second data set
    model2 = lambda p: [line_model(p), line_model(p)]
    opt = dict(method='levmar')
    alone = esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(**opt))
    zero = esfit([DATA, other], model2, [0.0, 1.0], vary=[2.0, 0.5],
                 options=FitOptions(weights=[1.0, 0.0], **opt))
    np.testing.assert_allclose(zero.pfit, alone.pfit, rtol=1e-7)
    np.testing.assert_allclose(zero.rmsd, alone.rmsd, rtol=1e-9)
    np.testing.assert_allclose(zero.rmsd_blocks[0], alone.rmsd, rtol=1e-9)
    # only the ratios of the weights matter
    a = esfit([DATA, other], model2, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(weights=[1.0, 0.5], **opt))
    b = esfit([DATA, other], model2, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(weights=[4.0, 2.0], **opt))
    np.testing.assert_allclose(a.pfit, b.pfit, rtol=1e-8)
    np.testing.assert_allclose(a.rmsd, b.rmsd, rtol=1e-10)
    # the weighted fit lies between the two single-block fits
    assert alone.pfit[0] > a.pfit[0] > -1.0


# 2-D block --------------------------------------------------------------------

T = np.linspace(0.0, 5.0, 30)
XF = np.linspace(-4, 4, 40)


def map_model(p):
    c, w, tau = p
    field_time = gauss(XF[:, None], c, w) * np.exp(-T[None, :] / tau)       # (40, 30)
    return [field_time, torch.as_tensor(gauss(X, c, w))]


def test_2d_block_with_1d_block():
    truth = [0.4, 1.1, 1.7]
    d = map_model(truth)
    data = [5.0 * d[0], 2.0 * d[1].numpy()]
    res = esfit(data, map_model, [0.0, 1.0, 1.0], lb=[-2.0, 0.5, 0.2], ub=[2.0, 2.0, 5.0],
                options=FitOptions(method='levmar', target='fcn'))
    np.testing.assert_allclose(res.pfit, truth, rtol=1e-6)
    assert res.fit[0].shape == (40, 30) and res.fit[1].shape == X.shape
    np.testing.assert_allclose(res.scale, [5.0, 2.0], rtol=1e-6)


def test_2d_block_integral_target_acts_per_row():
    truth = [0.4, 1.1, 1.7]
    d = map_model(truth)
    res = esfit([5.0 * d[0]], lambda p: [map_model(p)[0]], [0.2, 1.0, 1.5], lb=[-2.0, 0.5, 0.2],
                ub=[2.0, 2.0, 5.0], options=FitOptions(method='levmar', target='int'))
    np.testing.assert_allclose(res.pfit, truth, rtol=1e-6)


# errors -------------------------------------------------------------------------

def test_wrong_number_of_model_blocks_raises():
    with pytest.raises(ValueError, match='returned 1 block'):
        esfit(TWO_DATA, lambda p: [two_freq_model(p)[0]], [0.98, 2.0, 5.0],
              lb=[0.96, 0.5, 1.0], ub=[1.0, 5.0, 10.0], options=FitOptions(method='levmar'))


def test_wrong_block_shape_raises():
    with pytest.raises(ValueError, match='model block 1 has shape'):
        esfit(TWO_DATA, lambda p: [two_freq_model(p)[0], two_freq_model(p)[1][:-1]], [0.98, 2.0, 5.0],
              lb=[0.96, 0.5, 1.0], ub=[1.0, 5.0, 10.0], options=FitOptions(method='levmar'))


def test_model_returning_array_for_blocks_raises():
    with pytest.raises(ValueError, match='must return a list or tuple'):
        esfit([DATA, DATA], line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(method='levmar'))


@pytest.mark.parametrize('weights', [[1.0], [1.0, 1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [1.0, np.nan]])
def test_bad_weights_raise(weights):
    with pytest.raises(ValueError, match='weights'):
        esfit([DATA, DATA], lambda p: [line_model(p)] * 2, [0.0, 1.0], vary=[2.0, 0.5],
              options=FitOptions(method='levmar', weights=weights))


def test_weights_with_single_array_raise():
    with pytest.raises(ValueError, match='single array'):
        esfit(DATA, line_model, [0.0, 1.0], vary=[2.0, 0.5], options=FitOptions(weights=[1.0, 2.0]))


# persistence ----------------------------------------------------------------------

def test_block_result_round_trips(tmp_path):
    res = esfit(TWO_DATA, two_freq_model, [0.975, 2.5, 4.0], lb=[0.96, 0.5, 1.0], ub=[1.0, 5.0, 10.0],
                options=FitOptions(method='levmar', baseline=1))
    path = tmp_path / 'fit.json'
    res.save(path)
    back = FitResult.load(path)
    for name in ('fit', 'residuals', 'baseline', 'fit_raw'):
        assert all(np.array_equal(a, b) for a, b in zip(getattr(res, name), getattr(back, name)))
    assert back.scale == res.scale and back.rmsd_blocks == res.rmsd_blocks
    np.testing.assert_array_equal(back.pfit, res.pfit)

"""Tests for FitResult persistence, trial history, resume and reduce_bounds."""

import dataclasses
import json
import warnings

import numpy as np
import pytest

from torchspin import esfit, FitOptions, FitResult, reduce_bounds, SpinSystem, Experiment, garlic

X = np.linspace(-5, 5, 151)


def model(p):
    return np.exp(-0.5 * ((X - p[0]) / p[1]) ** 2)


DATA = 3.0 * model([0.5, 1.2]) + 0.01 * np.random.default_rng(0).standard_normal(X.size)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


def _assert_equal_results(a: FitResult, b: FitResult):
    for f in dataclasses.fields(FitResult):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name == 'history':
            assert (va is None) == (vb is None)
            if va is not None:
                assert len(va) == len(vb)
                for (pa, ca), (pb, cb) in zip(va, vb):
                    assert np.array_equal(pa, pb) and ca == cb
        elif isinstance(va, np.ndarray):
            assert isinstance(vb, np.ndarray), f.name
            assert va.dtype == vb.dtype and va.shape == vb.shape, f.name
            assert np.array_equal(va, vb, equal_nan=True), f.name
        else:
            assert va == vb or (va != va and vb != vb), f.name


def test_save_load_round_trip_array_style(tmp_path):
    res = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
                options=FitOptions(method='levmar', keep_history=True, transforms={'p1': 'log'}))
    path = tmp_path / 'fit.json'
    res.save(path)
    back = FitResult.load(path)
    _assert_equal_results(res, back)
    json.loads(path.read_text())          # plain JSON, no pickle


def test_round_trip_dict_style_with_nan_and_fixed(tmp_path):
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=96)
    _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]), 'Exp': exp}
    res = esfit(data, garlic, p0, vary={'Sys': {'lw': [0.0, 0.3]}},
                options=FitOptions(method='levmar'))
    res.pstd = np.array([np.nan])          # nan must survive as well
    d = res.to_dict()
    back = FitResult.from_dict(json.loads(json.dumps(d)))
    _assert_equal_results(res, back)
    assert back.pnames_full == ['Sys.lw[0]', 'Sys.lw[1]']
    assert back.p_fixed.dtype == bool


def test_from_dict_rejects_foreign_dict():
    with pytest.raises(ValueError, match='not a serialized'):
        FitResult.from_dict({'pfit': [1.0]})


def test_history_off_by_default_and_complete_when_on():
    opt = dict(method='simplex', max_iter=60)
    a = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0], options=FitOptions(**opt))
    b = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
              options=FitOptions(keep_history=True, **opt))
    assert a.history is None
    assert np.array_equal(a.pfit, b.pfit) and a.n_evaluations == b.n_evaluations
    assert len(b.history) == b.n_evaluations
    p_first, f_first = b.history[0]
    np.testing.assert_array_equal(p_first, [0.0, 1.0])
    assert min(f for _, f in b.history) <= b.rmsd + 1e-12


def test_history_is_physical_with_transform():
    r = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
              options=FitOptions(method='levmar', keep_history=True, transforms={'p1': 'log'}))
    P = np.array([p for p, _ in r.history])
    assert P[0, 1] == pytest.approx(1.0)
    assert np.all((P[:, 1] >= 0.5 - 1e-12) & (P[:, 1] <= 2.0 + 1e-12))


def test_history_with_population_method():
    r = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
              options=FitOptions(method='swarm', swarm_size=6, max_iter=5, seed=0, keep_history=True))
    assert len(r.history) == r.n_evaluations


def test_resume_reaches_same_optimum_with_fewer_evaluations(tmp_path):
    opt = FitOptions(method='levmar')
    first = esfit(DATA, model, [-0.8, 0.7], lb=[-1.0, 0.5], ub=[1.0, 2.0], options=opt)
    first.save(tmp_path / 'f.json')
    again = esfit(DATA, model, [-0.8, 0.7], lb=[-1.0, 0.5], ub=[1.0, 2.0], options=opt,
                  resume=FitResult.load(tmp_path / 'f.json'))
    np.testing.assert_allclose(again.p_start, first.pfit, rtol=0, atol=0)
    np.testing.assert_allclose(again.pfit, first.pfit, rtol=1e-6)
    assert again.n_evaluations <= first.n_evaluations


def test_resume_dict_style_recenters_vary():
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=96)
    _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]), 'Exp': exp}
    vary = {'Sys': {'lw': [0.0, 0.3]}}
    first = esfit(data, garlic, p0, vary=vary, options=FitOptions(method='levmar'))
    again = esfit(data, garlic, p0, vary=vary, options=FitOptions(method='levmar'), resume=first)
    assert again.p_start[0] == first.pfit[0]
    assert again.lb[1] == pytest.approx(first.pfit[0] - 0.3)
    assert again.pfit[0] == pytest.approx(first.pfit[0], rel=1e-6)


def test_resume_name_mismatch_raises():
    r = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
              options=FitOptions(method='levmar', compute_uncertainties=False))
    # an active parameter of the new fit is not in the resumed result
    with pytest.raises(ValueError, match='not in the resumed'):
        esfit(DATA, lambda p: model(p[:2]) + 0 * p[2], [0.0, 1.0, 0.0],
              lb=[-1.0, 0.5, -1.0], ub=[1.0, 2.0, 1.0], resume=r)
    # the resumed result names a parameter the new p0 does not have
    with pytest.raises(ValueError, match='outside p0'):
        esfit(DATA, lambda p: model([p[0], 1.2]), [0.0], lb=[-1.0], ub=[1.0], resume=r)
    # style mismatch
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=151)
    with pytest.raises(ValueError, match='array-style'):
        esfit(DATA, garlic, {'Sys': SpinSystem(S=0.5, g=2.0, lw=[0.0, 0.4]), 'Exp': exp},
              vary={'Sys': {'lw': [0.0, 0.3]}}, resume=r)
    # resumed value outside explicit bounds
    with pytest.raises(ValueError, match='outside the bounds'):
        esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[0.1, 2.0], resume=r)


def test_reduce_bounds_array_style():
    res = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
                options=FitOptions(method='levmar'))
    lb, ub = reduce_bounds(res, k=3.0)
    assert np.all(lb >= res.lb) and np.all(ub <= res.ub)
    assert np.all(lb <= res.pfit) and np.all(res.pfit <= ub)
    np.testing.assert_allclose(ub - res.pfit, 3.0 * res.pstd, rtol=1e-12)
    # plugs back into esfit
    res2 = esfit(DATA, model, [0.0, 1.0], lb=lb, ub=ub, resume=res, options=FitOptions(method='levmar'))
    np.testing.assert_allclose(res2.pfit, res.pfit, rtol=1e-6)
    # a huge k is clipped to the original bounds
    lb, ub = reduce_bounds(res, k=1e9)
    np.testing.assert_array_equal(lb, res.lb)
    np.testing.assert_array_equal(ub, res.ub)


def test_reduce_bounds_fixed_and_transformed_and_dict_style():
    exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=96)
    _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
    data = np.asarray(data, dtype=float)
    data = data + 0.01 * np.max(np.abs(data)) * np.random.default_rng(3).standard_normal(data.size)
    p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]), 'Exp': exp}
    res = esfit(data, garlic, p0, lb={'Sys': {'lw': [0.0, 0.05]}}, ub={'Sys': {'lw': [0.0, 2.0]}},
                options=FitOptions(method='levmar', transforms={'Sys.lw[1]': 'log'}))
    lb, ub = reduce_bounds(res, k=3.0)
    assert set(lb) == {'Sys'} and set(lb['Sys']) == {'lw'}
    assert lb['Sys']['lw'][0] == ub['Sys']['lw'][0] == 0.0          # fixed element kept
    lo, hi = lb['Sys']['lw'][1], ub['Sys']['lw'][1]
    assert 0.05 <= lo < res.pfit[0] < hi <= 2.0
    # log interval: symmetric in log10
    assert np.log10(res.pfit[0] / lo) == pytest.approx(np.log10(hi / res.pfit[0]), rel=1e-9)
    res2 = esfit(data, garlic, p0, lb=lb, ub=ub, resume=res,
                 options=FitOptions(method='levmar', transforms={'Sys.lw[1]': 'log'}))
    assert res2.pfit[0] == pytest.approx(res.pfit[0], rel=1e-5)


def test_reduce_bounds_errors():
    res = esfit(DATA, model, [0.0, 1.0], lb=[-1.0, 0.5], ub=[1.0, 2.0],
                options=FitOptions(method='levmar', compute_uncertainties=False))
    with pytest.raises(ValueError, match='no pstd'):
        reduce_bounds(res)
    with pytest.raises(ValueError, match='k must be'):
        reduce_bounds(res, k=0)

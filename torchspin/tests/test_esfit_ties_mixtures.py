"""Tied parameters, short-form ranges, mixtures and exact derivatives of a user's model."""
import sys
import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch

from torchspin import (Experiment, FitOptions, FitResult, Options, SpinSystem, esfit, garlic, pepper,
                       profile_likelihood, reduce_bounds)

E = sys.modules['torchspin.esfit']
X = np.linspace(-5, 5, 300)
XT = torch.as_tensor(X)
EXP = Experiment(mwFreq=9.5, Range=[280, 350], nPoints=300, Harmonic=1)
OPT = Options(GridSize=[13, 3])
quiet = pytest.mark.filterwarnings('ignore:pepper. the powder grid')
pytestmark = quiet


def _noisy(y, rel=0.01, seed=0):
    y = np.asarray(y)
    return y + rel * np.abs(y).max() * np.random.default_rng(seed).standard_normal(y.size)


def _gauss_np(p):
    return np.exp(-0.5 * ((X - p[0]) / p[1]) ** 2)


def _gauss_torch(p):
    return torch.exp(-0.5 * ((XT - p[0]) / p[1]) ** 2)


def _fd_check(p0, vary, model, tie=None, n=None, tol=1e-4):
    """The exact Jacobian is used and equals central differences."""
    h = E.ParameterHandler(p0, vary=vary, tie=tie)
    x = h.p0_active.astype(float)
    y = np.asarray(model(p0['Sys'], p0['Exp'], p0['Opt'])[1]) if n is None else None
    w = E.ModelWrapper(model, p0, n or y.size)
    assert E._use_exact_jacobian(x, w, h)
    _, J = E._exact_model_jacobian(x, w, h)
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = 1e-5
        fd = (w(x + d, h) - w(x - d, h)) / 2e-5
        np.testing.assert_allclose(J[:, i], fd, atol=tol * np.abs(fd).max())
    return h


# -- ties --------------------------------------------------------------------------

def test_axial_tie_exact_and_fit():
    y = _noisy(pepper(SpinSystem(S=0.5, g=[2.05, 2.05, 2.25], lwpp=[1.5, 0]), EXP, OPT)[1])
    p0 = {'Sys': SpinSystem(S=0.5, g=[2.06, 2.10, 2.24], lwpp=[2.0, 0]), 'Exp': EXP, 'Opt': OPT}
    vary = {'Sys': {'g': 0.04, 'lwpp': [1.0, 0]}}
    tie = {'Sys.g[1]': 'Sys.g[0]'}
    h = _fd_check(p0, vary, pepper, tie, tol=1e-3)
    assert h.get_names() == ['Sys.g[0,0]', 'Sys.g[0,2]', 'Sys.lwpp[0]']
    d = h._handler.to_dict(np.array([2.01, 2.2, 1.0]))
    np.testing.assert_allclose(np.asarray(d['Sys'].g), [[2.01, 2.01, 2.2]])
    res = esfit(y, pepper, p0, vary=vary, options=FitOptions(tie=tie))
    assert res.algorithm == 'lm'
    assert np.all(np.abs(res.pfit - [2.05, 2.25, 1.5]) < [5e-4, 1e-3, 0.05]), res.pfit
    full = dict(zip(res.pnames_full, res.p_full))
    assert full['Sys.g[0,1]'] == full['Sys.g[0,0]']


def test_tie_factor_offset_and_field_not_in_vary():
    sys0 = SpinSystem(S=0.5, g=[2.0, 2.0, 2.2], Nucs='63Cu', A=[50, 50, 500], lwpp=[1.0, 0.5])
    p0 = {'Sys': sys0, 'Exp': EXP}
    h = E.ParameterHandler(p0, vary={'Sys': {'g': [[0.1, 0.1, 0.1]]}},
                           tie={'Sys.lwpp[1]': ('Sys.g[0,0]', 2.0, -3.0), 'Sys.g[1]': ('Sys.g[0]', 1.0, 0.01)})
    d = h._handler.to_dict(np.array([2.05, 2.3]))['Sys']
    np.testing.assert_allclose(np.asarray(d.g), [[2.05, 2.06, 2.3]])
    np.testing.assert_allclose(np.asarray(d.lwpp, dtype=float), [1.0, 1.1])
    g = h.to_graph(torch.tensor([2.05, 2.3], dtype=torch.float64))['Sys']
    np.testing.assert_allclose(torch.as_tensor(g.g).numpy(), [[2.05, 2.06, 2.3]])


def test_array_style_tie_and_result_roundtrip(tmp_path):
    def model(p):
        return _gauss_np(p[:2]) + p[2] * _gauss_np([p[0] + 2, p[3]])
    y = _noisy(model([0.5, 0.8, 0.5, 0.8]))
    opt = FitOptions(method='levmar', tie={'p3': 'p1'})
    res = esfit(y, model, [0.3, 1.0, 0.4, 5.0], vary=[1, .5, .4, 0], options=opt)
    assert res.pnames == ['p0', 'p1', 'p2'] and res.p_full[3] == res.p_full[1]
    np.testing.assert_allclose(res.pfit, [0.5, 0.8, 0.5], atol=0.03)
    back = FitResult.load(res.save(tmp_path / 'r.json') or tmp_path / 'r.json')
    assert back.tie == {'p3': 'p1'}
    lb, ub = reduce_bounds(res)
    again = esfit(y, model, [0.3, 1.0, 0.4, 5.0], lb=lb, ub=ub, resume=res, options=opt)
    np.testing.assert_allclose(again.pfit, res.pfit, rtol=1e-4)
    # the re-fits of the profile keep the tie, also when it is not passed again
    prof = profile_likelihood(res, y, model, [0.3, 1.0, 0.4, 5.0], vary=[1, .5, .4, 0], params='p1',
                              options=FitOptions(method='levmar'))
    assert prof.ci[0, 0] < 0.8 < prof.ci[0, 1] and prof.ci[0, 1] - prof.ci[0, 0] < 0.05


@pytest.mark.parametrize('tie,match', [
    ({'Sys.g[1]': 'Sys.D'}, 'Sys.D'),
    ({'Sys.g[1]': 'Sys.lwpp[0]'}, 'not a parameter of this fit'),
    ({'Sys.g[1]': 'Sys.g[0]', 'Sys.g[2]': 'Sys.g[1]'}, 'itself tied'),
    ({'Sys.g[7]': 'Sys.g[0]'}, 'outside'),
    ({'Sys.nope': 'Sys.g[0]'}, 'no field'),
    ({'Sys.g[1]': ('Sys.g[0]', 1, 2, 3)}, 'must be'),
    ({'Sys.g[1]': 'Sys.g[1]'}, 'itself tied'),
])
def test_tie_errors(tie, match):
    p0 = {'Sys': SpinSystem(S=0.5, g=[2, 2.1, 2.2], lwpp=1.0), 'Exp': EXP}
    with pytest.raises(ValueError, match=match):
        E.ParameterHandler(p0, vary={'Sys': {'g': 0.1}}, tie=tie)


# -- short form --------------------------------------------------------------------

def test_short_form_ranges():
    p0 = {'Sys': SpinSystem(S=0.5, g=[2, 2.1, 2.2], Nucs='14N,14N', A=[[20, 20, 90], [1, 2, 3]], lwpp=1.0),
          'Exp': EXP}
    full = E.ParameterHandler(p0, vary={'Sys': {'g': [[.1, .1, .1]]}})
    for short in ([.1, .1, .1], .1, np.array([.1, .1, .1])):
        h = E.ParameterHandler(p0, vary={'Sys': {'g': short}})
        np.testing.assert_array_equal(h.lb, full.lb)
        np.testing.assert_array_equal(h.ub, full.ub)
    h = E.ParameterHandler(p0, lb={'Sys': {'g': 1.9}}, ub={'Sys': {'g': [2.3, 2.3, 2.4]}})
    assert h.lb.tolist() == [1.9] * 3 and h.ub.tolist() == [2.3, 2.3, 2.4]
    for bad in ([.1, .1], [[1, 1], [1, 1], [1, 1]], [1, 1, 1]):      # A has shape (2, 3)
        with pytest.raises(ValueError, match='shape'):
            E.ParameterHandler(p0, vary={'Sys': {'A': bad}})


# -- mixtures ----------------------------------------------------------------------

def _mixture():
    a = SpinSystem(S=0.5, g=[2.0, 2.05, 2.1], lwpp=[1.5, 0], weight=1.0)
    b = SpinSystem(S=0.5, g=[2.15, 2.15, 2.3], lwpp=[1.5, 0], weight=0.6)
    return a, b


def test_mixture_exact_jacobian_with_shared_width():
    a, b = _mixture()
    p0 = {'Sys': [a, b], 'Exp': EXP, 'Opt': OPT}
    h = _fd_check(p0, {'Sys': [{'g': 0.02, 'lwpp': [0.5, 0]}, {'weight': 0.4}]}, pepper,
                  {'Sys[1].lwpp': 'Sys[0].lwpp'}, tol=1e-3)
    assert h.get_names() == ['Sys[0].g[0,0]', 'Sys[0].g[0,1]', 'Sys[0].g[0,2]', 'Sys[0].lwpp[0]', 'Sys[1].weight']


def test_mixture_fit_recovers_weight_and_keeps_p0():
    a, b = _mixture()
    y = _noisy(pepper([a, b], EXP, OPT)[1], 0.005)
    b0 = SpinSystem(S=0.5, g=[2.15, 2.15, 2.3], lwpp=[2.0, 0], weight=1.0)
    p0 = {'Sys': [SpinSystem(S=0.5, g=[2.005, 2.055, 2.095], lwpp=[2.0, 0]), b0], 'Exp': EXP, 'Opt': OPT}
    opt = FitOptions(tie={'Sys[1].lwpp[0]': 'Sys[0].lwpp[0]'})
    res = esfit(y, pepper, p0, vary={'Sys': [{'g': 0.03, 'lwpp': [1.2, 0]}, {'weight': 0.9}]}, options=opt)
    v = dict(zip(res.pnames, res.pfit))
    assert res.algorithm == 'lm'
    assert v['Sys[1].weight'] == pytest.approx(0.6, abs=0.03)
    assert v['Sys[0].lwpp[0]'] == pytest.approx(1.5, abs=0.05)
    assert b0.weight == 1.0
    lb, ub = reduce_bounds(res)
    assert set(lb) == {'Sys[0]', 'Sys[1]'}
    esfit(y, pepper, p0, lb=lb, ub=ub, resume=res, options=opt)


def test_mixture_garlic():
    exp = Experiment(mwFreq=9.5, Range=[332, 344], nPoints=400)
    a, b = SpinSystem(S=0.5, g=2.003, lwpp=[0, 0.2]), SpinSystem(S=0.5, g=2.02, lwpp=[0, 0.2], weight=0.5)
    y = garlic([a, b], exp, Options(AccumMethod='linear'))[1]
    p0 = {'Sys': [a, SpinSystem(S=0.5, g=2.02, lwpp=[0, 0.2], weight=0.9)], 'Exp': exp}
    res = esfit(y, garlic, p0, vary={'Sys[1]': {'weight': 0.6}}, options=FitOptions(method='levmar'))
    assert res.pfit[0] == pytest.approx(0.5, rel=1e-3)


@pytest.mark.parametrize('vary,match', [
    ({'Sys': {'g': 0.1}}, 'list of 2 components'),
    ({'Sys': [{'g': 0.1}]}, 'as many components'),
    ({'Sys[2]': {'g': 0.1}}, 'no component 2'),
])
def test_mixture_errors(vary, match):
    with pytest.raises(ValueError, match=match):
        E.ParameterHandler({'Sys': list(_mixture()), 'Exp': EXP}, vary=vary)


# -- a user's model ----------------------------------------------------------------

def test_torch_model_gets_exact_derivatives_and_numpy_model_keeps_the_simplex():
    y = _noisy(_gauss_np([0.5, 1.2]))
    t = esfit(y, _gauss_torch, [0.0, 1.0], vary=[2.0, 0.5])
    n = esfit(y, _gauss_np, [0.0, 1.0], vary=[2.0, 0.5])
    assert (t.algorithm, n.algorithm) == ('lm', 'simplex')
    np.testing.assert_allclose(t.pfit, n.pfit, atol=1e-4)
    np.testing.assert_allclose(t.pstd, n.pstd, rtol=1e-3)
    assert t.n_evaluations < n.n_evaluations / 2


def test_model_that_detaches_a_parameter_falls_back():
    def model(p):
        w = float(p[1])                              # not on the graph
        return torch.exp(-0.5 * ((XT - p[0]) / w) ** 2)
    y = _noisy(_gauss_np([0.5, 1.2]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        res = esfit(y, model, [0.0, 1.0], vary=[2.0, 0.5])
    assert res.algorithm == 'simplex'
    np.testing.assert_allclose(res.pfit, [0.5, 1.2], atol=0.02)


def test_global_torch_model_with_shared_and_tied_parameters():
    def model(p):
        return [_gauss_torch(p[:2]), _gauss_torch(p[2:]).reshape(3, 100)]
    data = [_noisy(_gauss_np([0.5, 1.2])), _noisy(_gauss_np([-0.5, 2.4]), seed=1).reshape(3, 100)]
    res = esfit(data, model, [0.2, 1.0, 9.0, 9.0], vary=[1, .5, 0, 0],
                options=FitOptions(tie={'p2': ('p0', -1.0), 'p3': ('p1', 2.0)}))
    assert res.algorithm == 'lm'
    np.testing.assert_allclose(res.pfit, [0.5, 1.2], atol=0.01)


def test_two_frequency_pepper_model():
    """The usual global fit: one spin system, two microwave frequencies."""
    exps = [replace(EXP, nPoints=200), Experiment(mwFreq=34.0, Range=[1050, 1230], nPoints=200)]

    def model(p):
        s = SpinSystem(S=0.5, g=[p[0], p[0], p[1]], lwpp=[p[2], 0.0])
        return [pepper(s, e, OPT)[1] for e in exps]
    data = [_noisy(b, seed=i) for i, b in enumerate(model([2.05, 2.25, 2.0]))]
    res = esfit(data, model, [2.06, 2.24, 2.5], vary=[0.03, 0.03, 1.0])
    assert res.algorithm == 'lm'
    assert np.all(np.abs(res.pfit - [2.05, 2.25, 2.0]) < [5e-4, 5e-4, 0.05]), res.pfit

"""Options(GridSize='adaptive')."""
import warnings

import numpy as np
import pytest
import torch

from torchspin import (Experiment, FitOptions, Options, SpinSystem, adaptive_grid_size, esfit, garlic,
                       grid_convergence, pepper, salt)

EXP = Experiment(mwFreq=9.5, Range=[240, 360], nPoints=1024)
AD = Options(GridSize='adaptive')


def easy(**kw):
    return SpinSystem(**{**dict(S=0.5, g=[2.05, 2.05, 2.25], lwpp=2.0), **kw})


def hard(**kw):
    return SpinSystem(**{**dict(S=0.5, g=[2.05, 2.05, 2.25], Nucs='63Cu', A=[50, 50, 600], lwpp=0.4), **kw})


def _err(y, ref):
    return float((y - ref).abs().max() / ref.abs().max())


def test_easy_system_is_the_default_spectrum():
    torch.testing.assert_close(pepper(easy(), EXP, AD)[1], pepper(easy(), EXP)[1], rtol=0, atol=0)


def test_hard_system_is_refined():
    ref = pepper(hard(), EXP, Options(GridSize=[361, 4]))[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert _err(pepper(hard(), EXP)[1], ref) > 0.05
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        y = pepper(hard(), EXP, AD)[1]
    assert _err(y, ref) < 0.015
    N = adaptive_grid_size(hard(), EXP)
    assert N[0] > 19 and N[1] == 4
    torch.testing.assert_close(pepper(hard(), EXP, Options(GridSize=N))[1], y, rtol=0, atol=0)


def test_mixture_uses_the_finest_grid_any_component_needs():
    assert adaptive_grid_size([easy(), hard()], EXP) == adaptive_grid_size(hard(), EXP)
    y = pepper([easy(), hard()], EXP, AD)[1]
    torch.testing.assert_close(y, pepper(easy(), EXP, AD)[1] + pepper(hard(), EXP, AD)[1])


def test_unresolvable_system_warns():
    s = SpinSystem(S=2.5, g=2.0, D=[9000, 0], lwpp=0.5)
    with pytest.warns(UserWarning, match="GridSize='adaptive' stopped"):
        pepper(s, Experiment(mwFreq=9.5, Range=[20, 700], nPoints=1024), AD)


@pytest.mark.parametrize('kw', [dict(Method='perturb2'), dict(GridSymmetry='D2h'), dict(separate='transitions')])
def test_other_options(kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        y = pepper(hard(), EXP, Options(GridSize='adaptive', **kw))[1]
        ref = pepper(hard(), EXP, Options(GridSize=[121, 4], **kw))[1]
    assert y.shape == ref.shape and _err(y, ref) < 0.03


def test_isotropic_and_crystal_have_no_grid_to_refine():
    assert adaptive_grid_size(SpinSystem(S=0.5, g=2.0, lwpp=0.5), EXP) == [19, 4]
    exp = Experiment(mwFreq=9.5, Range=[240, 360], nPoints=512, SampleFrame=[0.1, 0.2, 0.3], MolFrame=[0, 0, 0])
    torch.testing.assert_close(pepper(hard(), exp, AD)[1], pepper(hard(), exp)[1])


def test_gradient_uses_the_same_grid():
    p = torch.tensor([2.05, 2.25], dtype=torch.float64, requires_grad=True)

    def system():
        return hard(g=[p[0], p[0], p[1]], A=[20, 20, 200], lwpp=0.5)
    N = adaptive_grid_size(system(), EXP)
    assert N == [31, 4]
    grads = []
    for opt in (AD, Options(GridSize=N)):
        y = pepper(system(), EXP, opt)[1]
        grads.append(torch.autograd.grad((y ** 2).sum(), p)[0])
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)


def test_only_pepper_and_only_this_word():
    with pytest.raises(ValueError, match='adaptive'):
        Options(GridSize='auto')
    with pytest.raises(ValueError, match='pepper only'):
        salt(SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[1, 1, 3], lwEndor=0.1),
             Experiment(Field=326.5, mwFreq=9.7, Range=[10, 20], nPoints=64), AD)
    assert grid_convergence(hard(), EXP, AD, refine=2).grid_size == adaptive_grid_size(hard(), EXP)


def test_fit_keeps_the_grid_and_refines_it_at_the_result():
    """Starts broad (default grid is enough) and ends narrow (it is not)."""
    def system(lw):
        return hard(A=[20, 20, 200], lwpp=[lw, 0])
    y = np.asarray(pepper(system(0.5), EXP, Options(GridSize=[181, 4]))[1])
    y = y + 0.01 * np.abs(y).max() * np.random.default_rng(0).standard_normal(y.size)
    p0 = {'Sys': system(2.5), 'Exp': EXP, 'Opt': Options(GridSize='adaptive')}
    assert adaptive_grid_size(p0['Sys'], EXP) == [19, 4]
    res = esfit(y, pepper, p0, vary={'Sys': {'lwpp': [2.2, 0]}}, options=FitOptions())
    final = adaptive_grid_size(system(0.5), EXP)
    assert final[0] > 19 and f'powder grid {final}' in res.message
    assert res.pfit[0] == pytest.approx(0.5, abs=0.01)
    assert p0['Opt'].GridSize == 'adaptive' and res.lb[0] == pytest.approx(0.3) and res.p_start[0] == 2.5

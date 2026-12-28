"""Transition pre-selection on the powder knots (B135): no intensity is lost where nuclear levels reorder."""
import numpy as np
import pytest
import torch

from torchspin import Experiment, Options, SpinSystem, pepper

EXP = dict(mwFreq=9.5, Range=[250, 360], nPoints=1024, Harmonic=1)
CU_N = dict(S=0.5, g=[2.05, 2.05, 2.25], Nucs='63Cu,14N', A=[[50, 50, 500], [40, 40, 40]], lwpp=[1.0, 0])
CASES = {
    'axial Cu + N': (CU_N, 61, EXP),
    'Cu + 2 equivalent N': (dict(CU_N, Nucs='63Cu,14N,14N', A=[[30, 30, 500], [40, 40, 40], [40, 40, 40]]), 31, EXP),
    'tilted Cu + N': (dict(CU_N, g=[2.03, 2.07, 2.23], A=[[20, 60, 520], [40, 34, 48]], AFrame=[[0, .3, 0], [.5, .9, .2]]), 7, EXP),
    'frequency sweep': (dict(CU_N, lwpp=[30.0, 0]), 31, dict(Field=330, mwRange=[9, 11], nPoints=1024)),
    'triplet + N': (dict(S=1, g=2.0, D=[600, 60], Nucs='14N', A=[10, 10, 60], lwpp=[1.0, 0]), 11, dict(EXP, Range=[280, 400])),
}


def diff(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize('name', CASES)
def test_default_selection_keeps_every_transition_that_matters(name):
    kw, n, exp = CASES[name]
    exp = Experiment(**exp)
    ref = pepper(SpinSystem(**kw), exp, Options(GridSize=[n, 4], Threshold=0.0))[1]
    assert diff(pepper(SpinSystem(**kw), exp, Options(GridSize=[n, 4]))[1], ref) < 1e-3


def test_easyspin_grid_loses_intensity_and_is_available():
    exp, s = Experiment(**EXP), SpinSystem(**CU_N)
    ref = pepper(s, exp, Options(GridSize=[61, 4], Threshold=0.0))[1]
    assert diff(pepper(s, exp, Options(GridSize=[61, 4], TransitionGrid='easyspin'))[1], ref) > 0.1
    with pytest.raises(ValueError, match='TransitionGrid'):
        Options(TransitionGrid='fine')


def test_converges_with_the_grid():
    exp, s = Experiment(**EXP), SpinSystem(**CU_N)
    y = [pepper(s, exp, Options(GridSize=[n, 4]))[1] for n in (61, 121)]
    assert diff(y[0], y[1]) < 5e-3


def test_differentiable_route_keeps_every_transition_that_matters():
    """Compared with itself: on coarse grids this route interpolates differently from the default one."""
    g = torch.tensor(CU_N['g'], dtype=torch.float64, requires_grad=True)
    s = SpinSystem(**dict(CU_N, g=g))

    def run(**kw):
        y = pepper(s, Experiment(**EXP), Options(GridSize=[61, 4], **kw))[1]
        assert y.requires_grad
        return y.detach()
    ref = run(Threshold=0.0)
    assert diff(run(), ref) < 1e-3
    assert diff(run(TransitionGrid='easyspin'), ref) > 0.1


def test_levels_that_reorder_between_the_center_field_and_the_resonance():
    """Cu + 2 equivalent N at 25 knots: selecting at the center field alone loses 8 % of the maximum."""
    kw, _, exp = CASES['Cu + 2 equivalent N']
    ref = pepper(SpinSystem(**kw), Experiment(**exp), Options(GridSize=[25, 4], Threshold=0.0))[1]
    assert diff(pepper(SpinSystem(**kw), Experiment(**exp), Options(GridSize=[25, 4]))[1], ref) < 1e-3


def test_no_large_steps_along_a_smooth_parameter_path():
    """With EasySpin's grid the same path has a step above 20 % of the maximum."""
    def path(**kw):
        Y = np.array([pepper(SpinSystem(S=0.5, g=[2.05, 2.05, 2.245 + .005 * x], Nucs='63Cu,14N', lwpp=[.5, 0],
                                        A=[[50, 50, 490 + 10 * x], [36 + 4 * x] * 3]), Experiment(**EXP),
                             Options(GridSize=[31, 4], **kw))[1].numpy() for x in np.linspace(0, 1, 25)])
        return np.abs(np.diff(Y, 2, axis=0)).max() / np.abs(Y).max()
    assert path() < 0.1
    assert path(TransitionGrid='easyspin') > 0.2

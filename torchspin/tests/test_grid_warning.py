"""pepper warns about a powder grid that is clearly too coarse (B144)."""
import warnings

import pytest

from torchspin import Experiment, Options, SpinSystem, pepper


def _warned(sys, exp, opt=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pepper(sys, exp, opt or Options())
    return [str(m.message) for m in w if 'powder grid' in str(m.message)]


CU = Experiment(mwFreq=9.5, Range=[240, 360], nPoints=1024)


def _cu(a_perp, a_par, lwpp, **kw):
    return SpinSystem(S=0.5, g=[2.05, 2.05, 2.25], Nucs='63Cu', A=[a_perp, a_perp, a_par], lwpp=[lwpp, 0], **kw)


def test_unconverged_copper_warns_and_a_finer_grid_does_not():
    sys = _cu(15, 647, 0.5)                                    # default grid: 57 % of the maximum wrong
    (msg,) = _warned(sys, CU)
    assert '[37, 4]' in msg and 'grid_convergence' in msg
    assert not _warned(sys, CU, Options(GridSize=[181, 4]))


@pytest.mark.parametrize('sys, exp', [
    (_cu(200, 560, 0.5), CU),
    (_cu(15, 647, 0.5, gStrain=[0.05, 0.05, 0.05]), CU),       # broad through strain
    (SpinSystem(S=0.5, g=[2.009, 2.006, 2.002], Nucs='14N', A=[15, 20, 95], lwpp=[0.2, 0]),
     Experiment(mwFreq=9.5, Range=[330, 346], nPoints=1024)),
    (SpinSystem(S=0.5, g=[1.9, 2.1, 2.4], lwpp=[1, 0]), CU),
    (SpinSystem(S=0.5, g=2.0, lwpp=[1, 0]), CU),
])
def test_adequate_grids_are_silent(sys, exp):
    assert not _warned(sys, exp)


def test_the_text_is_the_same_along_a_fit():
    assert _warned(_cu(15, 647, 0.5), CU) == _warned(_cu(16, 640, 0.6), CU)


def test_other_resonances_and_grids_without_interpolation_run():
    for opt in (Options(GridSize=19), Options(GridSize=[2, 4]), Options(GridSize=[4, 4]), Options(GridSize=[24, 4])):
        _warned(_cu(15, 647, 0.5), CU, opt)

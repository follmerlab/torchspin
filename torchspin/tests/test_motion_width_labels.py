"""Motional widths: line assignment for A < 0 (B156) and mT -> MHz away from g = 2 (B166)."""
import numpy as np
import pytest

from torchspin import Experiment, SpinSystem, chili, garlic
from torchspin.chili import ChiliOptions

G = [2.0088, 2.0061, 2.0027]
EXP = Experiment(mwFreq=9.5, Range=[334., 342.], nPoints=4001, Harmonic=1)


def _nitroxide(sign, nuc='15N', **kw):
    k = sign * (1.403 if nuc == '15N' else 1.0)
    return SpinSystem(S=0.5, g=G, Nucs=nuc, A=[16. * k, 16. * k, 95. * k], **kw)


def _height_ratio(x, y, middle):
    x, y = np.asarray(x), np.abs(np.asarray(y))
    return y[x < middle].max() / y[x > middle].max()


@pytest.mark.parametrize('nuc', ['14N', '15N'])
@pytest.mark.parametrize('tcorr', [5e-11, 3e-10])
def test_garlic_spectrum_does_not_depend_on_the_sign_of_A(nuc, tcorr):
    """Only the nuclear Zeeman term tells A from -A, far below the line width here."""
    y = [np.asarray(garlic(_nitroxide(s, nuc, tcorr=tcorr, lw=[0., 0.05]), EXP)[1]) for s in (1, -1)]
    assert np.abs(y[0] - y[1]).max() < 1e-3 * np.abs(y[0]).max()


@pytest.mark.parametrize('sign', [1, -1])
def test_garlic_line_heights_match_chili(sign):
    sys = _nitroxide(sign, tcorr=3e-10, lw=[0., 0.02])
    ratio_g = _height_ratio(*garlic(sys, EXP), 338.1)
    ratio_c = _height_ratio(*chili(sys, EXP, ChiliOptions(Verbosity=0)), 338.1)
    assert ratio_g == pytest.approx(ratio_c, rel=0.05)
    assert ratio_c > 2                                   # the two lines do differ


def test_garlic_two_nuclei_with_opposite_signs():
    """Flipping one sign relabels that nucleus only; with collinear tensors the cross term of
    the widths changes sign with mI, so the spectrum is unchanged."""
    def spec(s1, s2):
        sys = SpinSystem(S=0.5, g=G, Nucs='15N,1H', tcorr=2e-10, lw=[0., 0.03],
                         A=[[22. * s1, 22. * s1, 133. * s1], [4. * s2, 4. * s2, 20. * s2]])
        return np.asarray(garlic(sys, EXP)[1])
    ref = spec(1, 1)
    for signs in ((-1, 1), (1, -1), (-1, -1)):
        assert np.abs(spec(*signs) - ref).max() < 5e-3 * np.abs(ref).max()


def _fwhm(x, y):
    x, y = np.asarray(x), np.asarray(y)
    i = np.nonzero(y >= y.max() / 2)[0]
    h = y.max() / 2
    lo = np.interp(h, [y[i[0] - 1], y[i[0]]], [x[i[0] - 1], x[i[0]]])
    hi = np.interp(h, [y[i[-1] + 1], y[i[-1]]], [x[i[-1] + 1], x[i[-1]]])
    return hi - lo


@pytest.mark.parametrize('g', [1.95, 2.0, 2.3, 4.3])
def test_chili_lorentzian_width_in_mT(g):
    from torchspin.constants import BMAGN, PLANCK
    center = PLANCK * 9.5e9 / (g * BMAGN) * 1e3
    exp = Experiment(mwFreq=9.5, Range=[center - 10, center + 10], nPoints=4001, Harmonic=0)
    sys = SpinSystem(S=0.5, g=[g - 1e-4, g, g + 1e-4], tcorr=1e-9, lw=[0., 1.0])
    assert _fwhm(*chili(sys, exp, ChiliOptions(Verbosity=0))) == pytest.approx(1.0, abs=5e-3)

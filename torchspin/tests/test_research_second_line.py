"""Level pairs that leave the field range and, further out, resonate a second time.

The search for the missing knots widens the field window.  A second resonance of the same pair
that appears only there, far outside the range, says nothing about the first one: the first one
must still be found, or the whole transition falls back to linear interpolation of the coarse
grid.  References are calculated without interpolation on a dense grid.
"""
import warnings

import numpy as np
import pytest
import torch

from torchspin import Experiment, Options, SpinSystem, pepper

CM = 29979.2458                   # MHz per cm^-1


def _ferric(D, grid, E_D=0.23911, rng=(50.0, 450.0), **opt):
    sys = SpinSystem(S=2.5, g=[2.0, 2.0, 2.0], D=[D * CM, D * CM * E_D], lw=[2.72, 0.877])
    exp = Experiment(mwFreq=9.4, Range=list(rng), nPoints=1024, Harmonic=1, Temperature=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(pepper(sys, exp, Options(GridSize=grid, **opt))[1])


@pytest.mark.parametrize('D', [0.9919, 1.012])
def test_a_second_resonance_far_outside_does_not_hide_the_first(D):
    ref = _ferric(D, [181, 1])
    assert np.abs(_ferric(D, [31, 4]) - ref).max() < 0.015 * np.ptp(ref)     # was 0.085


def test_the_spectrum_changes_smoothly_with_D():
    """Between D = 1.012 and 1.014 cm^-1 the first resonance came within reach of the search."""
    a, b, c = (_ferric(D, [31, 4]) for D in (1.010, 1.012, 1.014))
    assert np.abs(c - b).max() < 3 * np.abs(b - a).max()                     # was 73 times


def test_pepper_autograd_finds_the_same_lines():
    from torchspin.pepper_autograd import pepper_autograd
    sys = SpinSystem(S=2.5, g=[2.0, 2.0, 2.0], D=[0.9919 * CM, 0.9919 * CM * 0.23911], lw=[2.72, 0.877])
    exp = Experiment(mwFreq=9.4, Range=[50.0, 450.0], nPoints=1024, Harmonic=1, Temperature=10.0)
    y = pepper_autograd(sys, exp, Options(GridSize=[31, 4]))[1].detach().numpy()
    ref = _ferric(0.9919, [31, 4])
    assert np.abs(y - ref).max() < 1e-8 * np.ptp(ref)


def _lists(fields):
    """Line lists of one level pair: its resonance fields at every knot."""
    f = [torch.tensor(b, dtype=torch.float64) for b in fields]
    return f, [torch.ones_like(b) for b in f], [None] * len(f), [torch.tensor([[0, 1]] * b.numel()).reshape(-1, 2) for b in f]


def _searched(fields, theta):
    """Re-search over 0 to 100 mT of one pair that resonates at ``fields`` at the knots ``theta``."""
    import importlib
    pep = importlib.import_module('torchspin.pepper')
    within = lambda lo, hi: _lists([[b for b in f if lo <= b <= hi] for f in fields])
    out = pep._research_missing_knots(within(0.0, 100.0), (0.0, 100.0), lambda window, pairs: within(*window),
                                      knots=(torch.zeros(len(theta)), torch.tensor(theta)))
    return [b.tolist() for b in out[0]]


THETA = [0.1 * i for i in range(10)]


def test_the_first_resonance_is_kept_where_it_continues():
    first = [60.0 + 9 * i for i in range(10)]                              # 60 to 141 mT
    fields = [[b] + ([190.0 - i] if i > 5 else []) for i, b in enumerate(first)]
    assert _searched(fields, THETA) == [[b] for b in first]


def test_a_line_behind_the_merging_of_two_is_not_taken_for_the_first():
    """The first two resonances approach each other and vanish; only the third is left."""
    fields = [[60.0 + 8 * i, 160.0 - 6 * i, 195.0] for i in range(7)] + [[195.0]] * 3
    found = _searched(fields, THETA)
    assert all(b == [] for b in found[7:]) and found[0] == [60.0]

"""salt: a frequency range without any ENDOR line gives a spectrum of zeros, for every grid symmetry."""
import numpy as np
import pytest
import torch

import torchspin as ts

AXIAL = dict(S=0.5, g=[2.0, 2.0, 2.2], Nucs='1H', A=[[3.0, 3.0, 5.0]])
RHOMBIC = dict(S=0.5, g=[2.0, 2.1, 2.2], Nucs='1H', A=[[3.0, 4.0, 5.0]])
ISOTROPIC = dict(S=0.5, g=[2.0, 2.0, 2.0], Nucs='1H', A=[[3.0, 3.0, 3.0]])
VANADIUM = dict(S=0.5, g=[1.98, 1.98, 1.94], Nucs='51V', A=[[190.0, 190.0, 500.0]], HStrain=[30.0, 30.0, 30.0])


def spectrum(system, freq_range, lw=0.1, **options):
    exp = ts.Experiment(Field=340.0, mwFreq=9.5, ExciteWidth=1000.0)
    opt = ts.Options(GridSize=[9, 3], Verbosity=0, **options)
    return ts.salt(ts.SpinSystem(**system), exp, opt, freq_range=freq_range, n_points=51, lw_mhz=lw)


@pytest.mark.parametrize('system, freq_range, options', [
    (AXIAL, (60.0, 70.0), {'Transitions': 'all'}),
    (RHOMBIC, (60.0, 70.0), {'Transitions': 'all'}),
    (ISOTROPIC, (60.0, 70.0), {'Transitions': 'all'}),
    (ISOTROPIC, (60.0, 70.0), {}),
    (VANADIUM, (5.0, 8.0), {}),          # second-order lines: the matrix path by itself
    (AXIAL, (60.0, 70.0), {}),
])
@pytest.mark.parametrize('lw', [0.0, 0.1])
def test_a_range_without_lines_gives_zeros(system, freq_range, options, lw):
    freq, spec = spectrum(system, freq_range, lw, **options)
    assert freq.shape == spec.shape == (51,)
    assert torch.equal(spec, torch.zeros_like(spec))


def test_the_same_axial_system_has_lines_where_they_belong():
    """14.5 MHz is the proton Larmor frequency at 340 mT; the lines lie within A/2 of it."""
    freq, spec = spectrum(AXIAL, (8.0, 20.0), Transitions='all')
    assert spec.max() > 0
    seen = freq[spec > 1e-3 * spec.max()]
    assert 11.5 < float(seen.min()) and float(seen.max()) < 17.5


def test_a_range_without_lines_gives_zero_gradients():
    A = torch.tensor([[3.0, 3.0, 5.0]], dtype=torch.float64, requires_grad=True)
    _, spec = spectrum({**AXIAL, 'A': A}, (60.0, 70.0), Transitions='all')
    (spec ** 2).sum().backward()
    np.testing.assert_array_equal(A.grad.numpy(), 0.0)

"""CW results that were wrong at default settings: equivalent nuclei and many nuclei in perturbation
theory (B161, B162), low-field frequency sweeps (B163), grids with initState (B164), gStrain widths (B165)."""
import warnings

import numpy as np
import pytest
import torch

from torchspin import Experiment, Options, SpinSystem, pepper
from torchspin.ham import ham
from torchspin.resfields_batch import resfields_batch
from torchspin.resfields_perturb import resfields_perturb
from torchspin.resfreqs_perturb import resfreqs_perturb

F64 = torch.float64


def _spec(sys, exp, **opt):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(pepper(sys, exp, Options(**opt))[1])


def _dev(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


# ---- equivalent nuclei --------------------------------------------------------------------------
XBAND = Experiment(mwFreq=9.5, Range=[322., 356.], nPoints=1024, Harmonic=0)


@pytest.mark.parametrize('method', ['perturb1', 'perturb2'])
@pytest.mark.parametrize('nuc,n', [('14N', 2), ('1H', 3), ('14N', 3)])
def test_equivalent_nuclei_equal_the_nuclei_written_out(method, nuc, n):
    base = dict(S=0.5, g=[2.0, 2.0, 2.01], lwpp=0.3)
    A = [30., 30., 45.]
    one = _spec(SpinSystem(Nucs=nuc, n=[n], A=A, **base), XBAND, Method=method)
    all_ = _spec(SpinSystem(Nucs=','.join([nuc] * n), A=[A] * n, **base), XBAND, Method=method)
    assert _dev(one, all_) < 1e-12


@pytest.mark.parametrize('T', [None, 3.0])
def test_equivalent_nuclei_match_the_matrix_method(T):
    sys = SpinSystem(S=0.5, g=[2.0, 2.0, 2.01], Nucs='14N', n=[2], A=[50., 50., 55.], lwpp=0.3)
    exp = Experiment(mwFreq=9.5, Range=[322., 356.], nPoints=1024, Harmonic=0, Temperature=T)
    assert _dev(_spec(sys, exp, Method='perturb2'), _spec(sys, exp, Method='matrix')) < 0.01


def test_equivalent_sets_mixed_with_single_nuclei_and_strains():
    A, B = [30., 30., 45.], [8., 9., 12.]
    kw = dict(S=0.5, g=[2.0, 2.02, 2.06], HStrain=[10., 10., 20.], gStrain=[0.002, 0.002, 0.004], AStrain=[2., 2., 5.])
    sets = _spec(SpinSystem(Nucs='14N,1H', n=[2, 3], A=[A, B], **kw), XBAND, Method='perturb2')
    full = _spec(SpinSystem(Nucs='14N,14N,1H,1H,1H', A=[A, A, B, B, B], **kw), XBAND, Method='perturb2')
    assert _dev(sets, full) < 1e-12


def test_equivalent_nuclei_single_orientation_solvers():
    A = [30., 30., 45.]
    sets, full = SpinSystem(S=0.5, g=2.0, Nucs='14N', n=[2], A=A), SpinSystem(S=0.5, g=2.0, Nucs='14N,14N', A=[A, A])

    def histogram(x, w):
        order = torch.argsort(x)
        x, w = x[order], w[order]
        starts = torch.cat([torch.tensor([True]), torch.diff(x) > 1e-9])
        idx = torch.cumsum(starts, 0) - 1
        return x[starts], torch.zeros(int(starts.sum()), dtype=F64).index_add(0, idx, w)
    exp = Experiment(mwFreq=9.5, Range=[300., 380.])
    for (x1, w1), (x2, w2) in (
            (resfields_perturb(sets, 0.3, 0.7, exp), resfields_perturb(full, 0.3, 0.7, exp)),
            (resfreqs_perturb(sets, 0.3, 0.7, Experiment(Field=340.)), resfreqs_perturb(full, 0.3, 0.7, Experiment(Field=340.)))):
        a, b = histogram(x1, w1), histogram(x2, w2)
        assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])


def test_equivalent_nuclei_gradient_raises():
    A = torch.tensor([[30., 32., 45.]], dtype=F64, requires_grad=True)
    with pytest.raises(NotImplementedError, match='equivalent nuclei'):
        pepper(SpinSystem(S=0.5, g=2.0, Nucs='14N', n=[2], A=A, lwpp=0.5), XBAND, Options(Method='perturb2'))


def test_many_nuclei_do_not_give_an_empty_spectrum():
    """The lines of a system with many nuclear states are weak, not forbidden: same integral as
    without nuclei.  (10 protons and a high Threshold; at the default Threshold this happened
    from about 3e5 nuclear states, 63Cu + 4x14N + 8x1H.)"""
    kw = dict(S=0.5, g=[2.0, 2.0, 2.01], lwpp=0.5)
    bare = _spec(SpinSystem(**kw), XBAND, Method='perturb2').sum()
    sys = SpinSystem(Nucs=','.join(['1H'] * 10), A=[[5., 5., 8.]] * 10, **kw)
    assert _spec(sys, XBAND, Method='perturb2', Threshold=0.1).sum() == pytest.approx(bare, rel=1e-3)


# ---- frequency sweeps ---------------------------------------------------------------------------
@pytest.mark.parametrize('field', [1., 5., 20., 340.])
def test_frequency_sweep_keeps_every_transition(field):
    sys = SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[1400., 1420., 1440.], lw=10.)
    exp = Experiment(Field=field, mwRange=[0.05, 12.], nPoints=2048, Harmonic=0)
    default, everything = _spec(sys, exp), _spec(sys, exp, Threshold=0)
    assert _dev(default, everything) < 1e-3
    assert default.sum() == pytest.approx(everything.sum(), rel=1e-3)


# ---- non-equilibrium states ---------------------------------------------------------------------
def _tilted_state(pops, angles):
    from torchspin.rotations import erot
    from torchspin.spinops import sop
    S = [sop([1.0], [[1, c]]).numpy().astype(complex) for c in (1, 2, 3)]
    R = np.asarray(erot(angles))
    rho = np.zeros((3, 3), complex)
    for p, axis in zip(pops, R):                     # T_u is the null vector of S along u
        op = sum(a * s for a, s in zip(axis, S))
        rho += p * (np.eye(3) - op @ op)
    return rho


TRIPLET = Experiment(mwFreq=9.5, Range=[270., 410.], nPoints=700, Harmonic=0)


@pytest.mark.parametrize('case', ['tilted density', 'tilted D', 'uncoupled', 'aligned', 'zero field'])
def test_automatic_grid_symmetry_with_initial_state(case):
    kw = dict(S=1, g=2.0, D=[1000., 150.], lwpp=2.0)
    if case == 'tilted density':
        kw['initState'] = _tilted_state([0.7, 0.2, 0.1], [0.5, 0.9, 0.2])
    elif case == 'tilted D':
        kw |= dict(D=[1000., 0.], DFrame=[0.7, 0., 0.], g=[2., 2., 2.03], initState=([0.7, 0.2, 0.1], 'xyz'))
    elif case == 'uncoupled':
        kw['initState'] = ([0.7, 0.2, 0.1], 'uncoupled')
    elif case == 'aligned':
        kw['initState'] = ([0.7, 0.2, 0.1], 'xyz')
    else:
        kw['initState'] = ([0.7, 0.2, 0.1], 'zerofield')
    sys = SpinSystem(**kw)
    assert _dev(_spec(sys, TRIPLET, GridSize=[31, 4]), _spec(sys, TRIPLET, GridSize=[31, 4], GridSymmetry='C1')) < 0.05


def test_symmetric_initial_states_keep_the_small_grid():
    from torchspin.hamsymm import grid_symmetry
    from torchspin.initstate import state_grid_symmetry
    for state in (([0.7, 0.2, 0.1], 'xyz'), ([0.7, 0.2, 0.1], 'zerofield')):
        sys = SpinSystem(S=1, g=2.0, D=[1000., 150.], initState=state)
        assert state_grid_symmetry(sys, *grid_symmetry(sys))[0] == 'D2h'


# ---- g strain -----------------------------------------------------------------------------------
def _lines(sys, theta, phi=0.0):
    exp = Experiment(mwFreq=9.5, Range=[50., 800.])
    B, _, W = resfields_batch(*ham(sys), torch.tensor([phi], dtype=F64), torch.tensor([theta], dtype=F64), exp,
                              Options(Threshold=1e-2), sys)
    return B[0], W[0]


@pytest.mark.parametrize('S,D,theta', [(1, 5000., 0.), (1, 2000., 0.), (1, 5000., 1.2), (1.5, 3e5, 1.57), (2.5, 3000., 0.)])
def test_g_strain_width_is_the_derivative_of_the_field(S, D, theta):
    """Isotropic g and strain: FWHM(B) = FWHM(g) |dB/dg|, from the solver's own fields."""
    d, strain = 1e-5, 0.02
    width = _lines(SpinSystem(S=S, g=2.0, D=[D, 0.], gStrain=[strain] * 3), theta)[1]
    up, down = (_lines(SpinSystem(S=S, g=2.0 + k * d, D=[D, 0.]), theta)[0] for k in (1, -1))
    assert torch.allclose(width, strain * (up - down).abs() / (2 * d), rtol=1e-3)


@pytest.mark.parametrize('J', [0., 3e3, 1e6])
def test_g_strain_of_two_coupled_electrons(J):
    """Independent distributions of the two g values add in quadrature."""
    d, strain = 1e-5, [0.02, 0.01]
    g = [2.0, 2.05]

    def make(shift=(0., 0.), **kw):
        return SpinSystem(S=[0.5, 0.5], g=[[a + b] * 3 for a, b in zip(g, shift)], ee=[J] * 3, **kw)
    width = _lines(make(gStrain=[[v] * 3 for v in strain]), 0.4)[1]
    expected = 0.
    for e in range(2):
        up, down = (_lines(make([k * d * (i == e) for i in range(2)]), 0.4)[0] for k in (1, -1))
        expected = expected + (strain[e] * (up - down) / (2 * d)) ** 2
    assert torch.allclose(width, torch.sqrt(expected), rtol=1e-2)


def test_g_strain_unchanged_for_one_electron_without_zero_field_splitting():
    """EasySpin's width, gStrain/g times the microwave frequency, is kept for S = 1/2."""
    B, W = _lines(SpinSystem(S=0.5, g=2.0, Nucs='63Cu', A=[60., 60., 560.], gStrain=[0.02] * 3), 0.)
    from torchspin.constants import BMAGN, PLANCK
    assert torch.allclose(W, torch.full_like(W, 0.01 * 9.5e9 * PLANCK / (2.0 * BMAGN) * 1e3), rtol=2e-2)


def test_g_strain_gradient_with_zero_field_splitting():
    exp = Experiment(mwFreq=9.5, Range=[50., 650.], nPoints=600, Harmonic=0)
    w = torch.linspace(-1., 1., 600, dtype=F64)
    p0 = torch.tensor([2.0, 5000., 0.03], dtype=F64)

    def loss(p):
        sys = SpinSystem(S=1, g=torch.stack([p[0]] * 3), D=torch.stack([p[1], 0.1 * p[1]]), gStrain=torch.stack([p[2]] * 3))
        return (torch.as_tensor(pepper(sys, exp, Options(GridSymmetry='D2h', GridSize=[31, 2]))[1]) * w).sum()
    p = p0.clone().requires_grad_()
    grad = torch.autograd.grad(loss(p), p)[0]
    step = torch.tensor([1e-5, 1e-1, 1e-5], dtype=F64)
    fd = torch.stack([(loss(p0 + h) - loss(p0 - h)) / (2 * h.sum()) for h in torch.diag(step)])
    assert torch.allclose(grad, fd, rtol=2e-2, atol=0)

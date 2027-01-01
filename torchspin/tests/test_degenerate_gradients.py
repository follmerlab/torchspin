"""Gradients and sums of lines where energy levels coincide.

Physical cases: equivalent nuclei, no field, zero coupling, axial D, uncoupled electrons.
References: central differences, exp(-2 pi i H t) from the matrix exponential, and the
spectrum of one electron.  ``basis='scrambled'`` puts a random basis into every degenerate
level, which a solver is free to return: no result may depend on it.
"""
import numpy as np
import pytest
import torch

import torchspin._linalg as L
from torchspin import Experiment, Options, SpinSystem, pepper
from torchspin.autograd import _broadband_spectrum
from torchspin.curry import curry
from torchspin.endorfrq import endorfrq
from torchspin.orisel import OriselOptions, orisel
from torchspin.pepper_autograd import pepper_autograd
from torchspin.saffron import PulseExperiment, SaffronOptions, saffron
from torchspin.salt import salt

F64 = torch.float64
G = [2.0, 2.03, 2.07]
SEQUENCES = ('2pESEEM', '3pESEEM', '4pESEEM', 'HYSCORE')


@pytest.fixture(params=['solver', 'scrambled'])
def basis(request, monkeypatch):
    if request.param == 'solver':
        return
    solve, rng = L._safe_eigh, np.random.default_rng(5)

    def scrambled(H):
        E, V = solve(H)
        V = V.clone().reshape(-1, *H.shape[-2:])
        for b, e in enumerate(E.reshape(V.shape[0], -1)):
            for block in np.split(np.arange(len(e)), np.where(np.diff(e.numpy()) > 1e-9 * float(e.abs().max()))[0] + 1):
                k = len(block)
                if k > 1:
                    q = np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))[0]
                    V[b][:, block] = V[b][:, block] @ torch.tensor(q, dtype=V.dtype)
        return E, V.reshape(H.shape)
    monkeypatch.setattr(L, '_native_eigh', lambda H: None)
    monkeypatch.setattr(L, '_safe_eigh', scrambled)


def check(f, x0, h, tol, zero=False):
    """Gradient of two smooth functionals of f(x) against central differences.  ``tol`` is
    relative to the largest derivative; with ``zero`` (all of them vanish by symmetry) to the
    functionals, per unit of x."""
    x0 = torch.tensor(x0, dtype=F64)

    def functionals(x):
        y = torch.as_tensor(f(x)).reshape(-1)
        y = torch.view_as_real(y).reshape(-1) if y.is_complex() else y
        n = y.numel()
        w = [np.convolve(np.random.default_rng(s).normal(size=n + 20), np.ones(21) / 21, 'valid')[:n] for s in (0, 1)]
        return torch.stack([(torch.tensor(v) * y).sum() for v in w])
    with torch.no_grad():
        size = float(functionals(x0).abs().max())
    x = x0.clone().requires_grad_()
    J = torch.stack([torch.autograd.grad(v, x, retain_graph=True)[0].reshape(-1) for v in functionals(x)])
    fd = torch.zeros_like(J)
    with torch.no_grad():
        for i in range(x0.numel()):
            d = torch.zeros(x0.numel(), dtype=F64)
            d[i] = h
            d = d.reshape(x0.shape)
            fd[:, i] = (functionals(x0 + d) - functionals(x0 - d)) / (2 * h)
    if zero:
        assert fd.abs().max() < 1e-5 * size
    else:
        size = float(fd.abs().max())
        assert size > 0
    assert torch.isfinite(J).all()
    np.testing.assert_allclose(J, fd, rtol=0, atol=tol * size)


# --- propagators -----------------------------------------------------------------------

def test_propagators_value_and_gradients():
    gen = torch.Generator().manual_seed(1)
    A = torch.randn(2, 4, 4, 2, dtype=F64, generator=gen)
    A = torch.view_as_complex(A)
    H = A + A.mH
    H[1] = torch.diag(torch.tensor([1.0, 1.0, 1.0, -2.0], dtype=F64))          # a triple level
    t = torch.tensor([0.0, 0.1, 0.7], dtype=F64)
    ref = torch.linalg.matrix_exp(-2j * np.pi * H.unsqueeze(1) * t.reshape(-1, 1, 1))
    torch.testing.assert_close(L.propagators(H, t), ref, rtol=0, atol=1e-13)

    def f(X):
        return torch.view_as_real(L.propagators((X + X.mH) / 2, t))
    assert torch.autograd.gradcheck(f, H.clone().requires_grad_())
    assert torch.autograd.gradgradcheck(f, H[:1].clone().requires_grad_())


# --- saffron ---------------------------------------------------------------------------

def _pulse(make, seq='2pESEEM', field=350.0, product=False, grid=5, S1=False, **custom):
    n = [12, 10] if seq == 'HYSCORE' else 24
    sel = dict(mwFreq=9.8, ExciteWidth=166.5) if S1 else {}      # the FWHM of what 100 meant before B188
    exp = PulseExperiment(Field=field, Sequence=seq, dt=0.03, **{'nPoints': n, 'tau': 0.12, 'T': 0.05, **sel, **custom})
    opt = SaffronOptions(GridSize=grid, GridSymmetry='D2h', TimeDomain=True, ProductRule=product)
    return lambda x: saffron(make(x), exp, opt)[1]


def two_protons(x):
    return SpinSystem(S=0.5, g=G, Nucs='1H,1H', A=x.reshape(2, 3))


@pytest.mark.parametrize('product', [False, True])
@pytest.mark.parametrize('seq', SEQUENCES)
def test_saffron_equivalent_protons(seq, product, basis):
    check(_pulse(two_protons, seq, product=product), [2.0, 3.0, 8.0] * 2, 1e-3, 1e-5)


def test_saffron_equivalent_nitrogens(basis):
    def make(x):
        return SpinSystem(S=0.5, g=G, Nucs='14N,14N', A=x[:6].reshape(2, 3), Q=x[6:].reshape(2, 3))
    check(_pulse(make, '3pESEEM', grid=3), [3.0, 2.0, 6.0] * 2 + [-0.6, -0.4, 1.0] * 2, 1e-3, 1e-5)


@pytest.mark.parametrize('Inc,Flip,t,n', [([1, 1], [1, 2], [0.1, 0.1], 24), ([0, 1, 0], [1, 1, 1], [0.1, 0.05, 0.1], 24),
                                          ([0, 1, 2, 0], [1, 1, 2, 1], [0.1, 0.05, 0.05, 0.1], [10, 8]),
                                          ([1, 2, 1], [1, 1, 1], [0.1, 0.05, 0.1], [10, 8]),
                                          ([1, 1, 2, 2], [1, 2, 1, 2], [0.1, 0.1, 0.05, 0.05], [8, 7])])
def test_saffron_custom_sequences(Inc, Flip, t, n):
    f = _pulse(two_protons, 'custom', grid=3, Inc=Inc, Flip=Flip, t=t, nPoints=n)
    check(f, [2.0, 3.0, 8.0] * 2, 1e-3, 1e-5)
    x = torch.tensor([2.0, 3.0, 8.0] * 2, dtype=F64)
    on = f(x.clone().requires_grad_()).detach()
    np.testing.assert_allclose(on, f(x), rtol=0, atol=1e-12 * np.abs(f(x)).max())


@pytest.mark.parametrize('D', [[-300.0, -300.0, 600.0], [0.0, 0.0, 0.0]])
def test_saffron_spin_one_zero_field_splitting(D):
    """The transition weights depend on D (they were cut from the graph)."""
    def make(x):
        return SpinSystem(S=1, g=[2, 2, 2], D=x.reshape(1, 3), Nucs='1H', A=[[2, 3, 8]])
    check(_pulse(make, '3pESEEM', S1=True), D, 0.1, 1e-5)


@pytest.mark.parametrize('seq', SEQUENCES)
def test_saffron_value_on_the_graph(seq):
    """Two equal protons and a 14N: some orientations by propagators, or all of them."""
    for make, x in ((two_protons, [2.0, 3.0, 8.0] * 2),
                    (lambda a: SpinSystem(S=0.5, g=G, Nucs='14N,1H', A=a.reshape(2, 3),
                                          Q=[[-0.6, -0.4, 1.0], [0, 0, 0]]), [3.0, 2.0, 6.0, 0.0, 0.0, 0.0])):
        f, x = _pulse(make, seq), torch.tensor(x, dtype=F64)
        np.testing.assert_allclose(f(x.clone().requires_grad_()).detach(), f(x), rtol=0,
                                   atol=1e-12 * np.abs(f(x)).max())


# --- salt, orisel, endorfrq --------------------------------------------------------------

def test_salt_quadrupole_starting_at_zero():
    """The first-order path was taken for a parameter Q = 0: its gradient was exactly 0."""
    exp = Experiment(Field=338.0, mwFreq=9.6)
    opt = Options(GridSize=[8, 2], GridSymmetry='D2h')

    def f(q):
        s = SpinSystem(S=0.5, g=G, Nucs='14N', A=[[20, 24, 30]], Q=q.reshape(1, 3))
        return salt(s, exp, opt, freq_range=(2, 25), n_points=300, lw_mhz=0.5)[1]
    check(f, [0.0, 0.0, 0.0], 1e-3, 1e-3)


def uncoupled(x):
    return SpinSystem(S=[0.5, 0.5], g=[[2, 2.05, 2.1]] * 2, ee=x.reshape(1, 3), lw=[0.0, 1.0])


def test_orisel_uncoupled_electrons(basis):
    exp = Experiment(Field=338.0, mwFreq=9.6, ExciteWidth=300.0)
    check(lambda x: orisel(uncoupled(x), exp, OriselOptions(GridSize=5, GridSymmetry='D2h'))[0], [0.0] * 3, 1e-2, 1e-6,
          zero=True)


def test_endorfrq_gradient_is_finite():
    x = torch.zeros(6, dtype=F64, requires_grad=True)
    nu, inten, _ = endorfrq(SpinSystem(S=0.5, g=G, Nucs='1H,1H', A=x.reshape(2, 3)), 338.0, 0.3, 0.7)[:3]
    assert torch.isfinite(torch.autograd.grad((nu * inten).sum(), x)[0]).all()


# --- curry -----------------------------------------------------------------------------

@pytest.mark.parametrize('B', [[0.0], [100.0, 1000.0]])
@pytest.mark.parametrize('S,D', [(1, [-3e4, -3e4, 6e4]), (1.5, [-3e4, -3e4, 6e4]), (1, [0.0, 0.0, 0.0])])
def test_curry_zero_field_splitting(S, D, B, basis):
    check(lambda x: torch.stack(curry(SpinSystem(S=S, g=[2, 2, 2], D=x.reshape(1, 3)), B, [2.0, 10.0], grid_size=4)),
          D, 10.0, 1e-4)


# --- spectra of uncoupled electrons -------------------------------------------------------

EXP = dict(mwFreq=9.5, Range=[315, 350], nPoints=400, Harmonic=0)
OPT = dict(Method='matrix', GridSize=[10, 2], GridSymmetry='D2h')


@pytest.mark.parametrize('J', [0.0, 1e-9, 1e-6, 1e-4])
@pytest.mark.parametrize('n', [2, 3])
def test_pepper_uncoupled_equal_electrons(n, J, basis):
    """n uncoupled electrons give n 2^(n-1) times the spectrum of one."""
    one = pepper(SpinSystem(S=0.5, g=[2, 2.05, 2.1], lw=[0, 1.0]), Experiment(**EXP), Options(**OPT))[1]
    s = SpinSystem(S=[0.5] * n, g=[[2, 2.05, 2.1]] * n, ee=[[J] * 3] * (n * (n - 1) // 2), lw=[0, 1.0])
    y = pepper(s, Experiment(**EXP), Options(**OPT))[1]
    ref = n * 2 ** (n - 1) * np.asarray(one)
    np.testing.assert_allclose(np.asarray(y), ref, rtol=0, atol=1e-6 * ref.max())


def test_pepper_uncoupled_electrons_gradient(basis):
    """2 K; the tolerance is the interpolation between orientations on this grid."""
    exp = Experiment(**EXP, Temperature=2.0)
    check(lambda x: pepper_autograd(uncoupled(x), exp, Options(**OPT))[1], [0.0] * 3, 1e-2, 3e-3)


@pytest.mark.parametrize('T', [None, 2.0])
def test_broadband_uncoupled_electrons_gradient(T, basis):
    check(lambda x: _broadband_spectrum(uncoupled(x), 9.5, (315, 350), 60, 0, 1.0, 3, 'D2h', T, 'cpu', F64)[1],
          [0.0] * 3, 1e-2, 1e-5 if T else 1e-6, zero=T is None)

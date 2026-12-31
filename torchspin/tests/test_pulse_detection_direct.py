"""Detected signals of the pulse code against Tr(D rho) from explicit matrix products.

Every comparison is of signed complex signals with detectors and start matrices that have no
symmetry, so a transposed operator, a conjugated phase or a wrong element order fails.
"""
import types

import numpy as np
import pytest
import torch
from scipy.linalg import expm

from torchspin.saffron_batch import sf_evolve_batch, sf_peaks_batch
from torchspin.saffron_peaks import sf_evolve, sf_peaks
from torchspin.spidyan import _propagate_delay, _propagate_pulse

N = 3
NPTS = [16, 8]
DT = [0.05, 0.08]
# scheme id: (dimension, sign) of every free evolution
SCHEMES = {1: [(0, 1)], 2: [(0, 1), (0, 1)], 3: [(0, 1), (0, -1)], 11: [(0, 1), (1, 1)],
           12: [(0, 1), (1, 1), (0, 1)], 14: [(0, 1), (0, 1), (1, 1)],
           15: [(0, 1), (1, 1), (1, 1), (0, 1)], 17: [(0, 1), (0, 1), (1, 1), (1, 1)]}


def _inputs(scheme, seed=0):
    rng = np.random.default_rng(seed)
    c = lambda: rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    # energies on a common grid of both DFTs, so that peaks fall exactly on bins
    step = 1.0 / (NPTS[0] * DT[0]), 1.0 / (NPTS[1] * DT[1])
    assert step[1] / step[0] == pytest.approx(1.25)
    Ea, Eb = (rng.integers(-3, 4, N) * 5 * step[0] for _ in range(2))
    m = len(SCHEMES[scheme])
    fl, fr = rng.integers(1, 3, m).tolist(), rng.integers(1, 3, m).tolist()
    return Ea, Eb, c(), c(), [c() for _ in range(2 * (m - 1))], fl, fr


def _reference(scheme, Ea, Eb, G, D, mix, fl, fr):
    """rho -> P rho Q with P = exp(-2 pi i E_left t), Q = exp(+2 pi i E_right t), and
    rho -> Tl rho Tr between the evolutions."""
    E, ev = (Ea, Eb), SCHEMES[scheme]
    two = any(d for d, _ in ev)
    out = np.zeros(NPTS if two else (NPTS[0], 1), dtype=complex)
    for k in np.ndindex(out.shape):
        rho = G
        for a, (d, s) in enumerate(ev):
            t = s * k[d] * DT[d]
            rho = (np.diag(np.exp(-2j * np.pi * t * E[fl[a] - 1])) @ rho
                   @ np.diag(np.exp(2j * np.pi * t * E[fr[a] - 1])))
            if a < len(ev) - 1:
                rho = mix[2 * a] @ rho @ mix[2 * a + 1]
        out[k] = np.trace(D @ rho)
    return out if two else out[:, 0]


def _t(x):
    return torch.as_tensor(x)


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('seed', [0, 1])
def test_saffron_kernels(scheme, seed):
    Ea, Eb, G, D, mix, fl, fr = _inputs(scheme, seed)
    ref = _reference(scheme, Ea, Eb, G, D, mix, fl, fr)
    n = NPTS if ref.ndim == 2 else NPTS[:1]
    args = (_t(Ea), _t(Eb), _t(G), _t(D), *map(_t, mix))
    atol = 1e-11 * np.abs(ref).max()
    np.testing.assert_allclose(sf_evolve(scheme, n, DT, fl, fr, *args), ref, rtol=0, atol=atol)
    re, im = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
    # _dft_bin truncates; the slightly longer step keeps round-off from moving a peak one bin down
    sf_peaks(scheme, re, im, [d * (1 + 1e-9) for d in DT], fl, fr, *args)
    np.testing.assert_allclose(np.fft.ifftn(re + 1j * im) * re.numel(), ref, rtol=0, atol=atol)
    if scheme not in (1, 2, 3, 11):
        return
    two = [torch.stack([a, 0.5 * a if i == 2 else a]) for i, a in enumerate(args)]      # G halved
    np.testing.assert_allclose(sf_evolve_batch(scheme, n, DT, fl, fr, *two), 1.5 * ref, rtol=0, atol=2 * atol)
    re.zero_(), im.zero_()
    sf_peaks_batch(scheme, re, im, [d * (1 + 1e-9) for d in DT], fl, fr, *two)
    np.testing.assert_allclose(np.fft.ifftn(re + 1j * im) * re.numel(), 1.5 * ref, rtol=0, atol=2 * atol)


def _event(**kw):
    base = dict(Detection=True, StateTrajectories=False, Relaxation=False, TimeStep=0.01, Propagation={},
                PhaseCycle=np.array([[0.0, 1.0]]), t=0.01 * np.arange(1, 13))
    return types.SimpleNamespace(**{**base, **kw})


def _spidyan_system(seed=0, n=4):
    rng = np.random.default_rng(seed)
    c = lambda: rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    H = [(m + m.conj().T) * 10 for m in (c(), c())]
    rho = c()
    return H, rho @ rho.conj().T, [c(), c()]


def _expect(D, rho):
    """spidyan divides every detector by its squared norm, as EasySpin does."""
    return np.trace(D @ rho) / np.sum(np.abs(D) ** 2)


@pytest.mark.parametrize('steps', [3, 12])          # below and above the closed form's minimum
@pytest.mark.parametrize('relaxation', [False, True])
def test_spidyan_delay(steps, relaxation):
    (H, _), rho, dets = _spidyan_system()
    relax = types.SimpleNamespace(Gamma=np.zeros((16, 16)), equilibriumState=np.zeros((4, 4))) if relaxation else None
    if relaxation:
        relax.Gamma = 0.7 * np.eye(16)              # every element decays with exp(-0.7 t)
    end, sig, t, _ = _propagate_delay(rho, _event(Relaxation=relaxation), steps * 0.01, H, dets, 2, relax, 0.0)
    for k in range(steps + 1):
        U = expm(-1j * H * k * 0.01)
        r = np.exp(-0.7 * k * 0.01 * relaxation) * U @ rho @ U.conj().T
        np.testing.assert_allclose(sig[:, k], [_expect(D, r) for D in dets], rtol=0, atol=1e-11)
    np.testing.assert_allclose(end, r, rtol=0, atol=1e-10)


def test_spidyan_pulse():
    Hs, rho, dets = _spidyan_system()
    U = [expm(-1j * H * 0.01) for H in Hs]
    _, sig, *_ = _propagate_pulse(rho, _event(Propagation={'Utotal': [U]}, t=0.01 * np.arange(1, 3)), dets, 2, 0.0)
    for k, P in enumerate([np.eye(4), U[0], U[1] @ U[0]]):
        np.testing.assert_allclose(sig[:, k], [_expect(D, P @ rho @ P.conj().T) for D in dets], rtol=0, atol=1e-12)


def test_exciteprofile_components_have_signs():
    from torchspin.exciteprofile import exciteprofile
    from torchspin.spinops import sop
    S = [np.asarray(sop([0.5], c)) for c in 'xyz']
    t = np.linspace(0, 0.03, 7)
    IQ = (8.0 + 3.0j) * np.exp(1j * 40 * t) * (1 + 10 * t)
    offs = np.array([-7.0, 0.0, 4.0])
    _, mag = exciteprofile(t, IQ, offs)
    for i, nu in enumerate(offs):
        rho = -S[2]
        for v in IQ[:-1]:
            U = expm(-2j * np.pi * (t[1] - t[0]) * (v.real * S[0] + v.imag * S[1] + nu * S[2]))
            rho = U @ rho @ U.conj().T
        np.testing.assert_allclose(mag[:, i], [-2 * np.trace(s @ rho).real for s in S], atol=1e-12)

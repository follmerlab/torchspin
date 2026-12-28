"""B190 (review of 2026-12-28), minor findings in the rigid-limit CW solvers and utilities.

Every test compares with a reference that does not use the code under test: a
Hamiltonian built here from spin matrices and diagonalized, an analytic
derivative, a rotation matrix rebuilt from the returned axis, or a closed form.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from scipy.optimize import brentq

from torchspin import Experiment, Options, SpinSystem
from torchspin.constants import BMAGN, NMAGN, PLANCK
from torchspin.nucdata import nucgval

_BE = BMAGN * 1e-3 / PLANCK / 1e6          # MHz/mT


def _spin_ops(S):
    m = np.arange(S, -S - 1, -1)
    n = len(m)
    Sp = np.zeros((n, n), complex)
    for i in range(1, n):
        Sp[i - 1, i] = math.sqrt(S * (S + 1) - m[i] * (m[i] + 1))
    return [(Sp + Sp.T.conj()) / 2, (Sp - Sp.T.conj()) / 2j, np.diag(m).astype(complex)]


def _hamiltonian(S, g, D=None, I=None, A=None, nuc=None, Q=None):
    """H(B vector in mT) in MHz: muB B.g.S + S.D.S + S.A.I + I.Q.I - gn muN B.I (S first)."""
    nI = 1 if I is None else int(2 * I + 1)
    Sop = [np.kron(o, np.eye(nI)) for o in _spin_ops(S)]
    g = np.diag(g) if np.ndim(g) == 1 else np.asarray(g, float)
    H0 = np.zeros_like(Sop[0])
    if D is not None:
        H0 = H0 + sum(D[i] * Sop[i] @ Sop[i] for i in range(3))
    Iop, bn = None, 0.0
    if I is not None:
        Iop = [np.kron(np.eye(int(2 * S + 1)), o) for o in _spin_ops(I)]
        A = np.diag(A) if np.ndim(A) == 1 else np.asarray(A, float)
        H0 = H0 + sum(A[i, j] * Sop[i] @ Iop[j] for i in range(3) for j in range(3))
        bn = NMAGN * 1e-3 / PLANCK / 1e6 * nucgval(nuc)
        if Q is not None:
            H0 = H0 + sum(Q[i] * Iop[i] @ Iop[i] for i in range(3))

    def H(Bv):
        out = H0 + _BE * sum(Bv[i] * g[i, j] * Sop[j] for i in range(3) for j in range(3))
        if Iop is not None:
            out = out - bn * sum(Bv[i] * Iop[i] for i in range(3))
        return out

    return H, Sop


def _unit(phi, theta):
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi),
                     math.cos(theta)])


def _allowed(H, Sop, Bv, n_lines):
    """The n_lines strongest EPR transitions (level pairs, frequencies) at field Bv."""
    w, v = np.linalg.eigh(H(Bv))
    tr = [(sum(abs(v[:, a].conj() @ o @ v[:, b]) ** 2 for o in Sop[:2]), a, b)
          for a in range(len(w)) for b in range(a + 1, len(w))]
    tr = sorted(tr, reverse=True)[:n_lines]
    return [(a, b) for _, a, b in tr], np.sort([w[b] - w[a] for _, a, b in tr])


def _exact_fields(H, Sop, n, mw_mhz, n_lines, B_guess, lo, hi):
    pairs, _ = _allowed(H, Sop, B_guess * n, n_lines)

    def gap(B, a, b):
        w = np.linalg.eigvalsh(H(B * n))
        return w[b] - w[a] - mw_mhz

    return np.sort([brentq(gap, lo, hi, args=p, xtol=1e-10) for p in pairs])


def _t(x):
    return torch.tensor([x], dtype=torch.float64)


# ── New in this round: second-order zero-field terms of the perturbation solvers ──

@pytest.mark.parametrize('S', [1.0, 1.5, 2.5])
def test_resfields_perturb_second_order_zfs_matches_exact(S):
    """D1^2 = |Du|^2 - (uDu)^2 (not tr(D^2) - (uDu)^2): second order was worse than first."""
    from torchspin.resfields_perturb import resfields_perturb_batch
    g, D, (phi, theta) = [2.0, 2.05, 2.1], [-30.0, -50.0, 80.0], (0.7, 1.1)
    H, Sop = _hamiltonian(S, g, D=D)
    exact = _exact_fields(H, Sop, _unit(phi, theta), 9500.0, int(2 * S), 330.0, 250.0, 450.0)
    sys = SpinSystem(S=S, g=g, D=D)
    exp = Experiment(mwFreq=9.5, Range=[100, 600])
    err = {o: np.abs(np.sort(resfields_perturb_batch(sys, _t(phi), _t(theta), exp, order=o)[0][0]
                             .numpy()) - exact).max() for o in (1, 2)}
    # old code: 0.013 (S=1), 0.159 (S=3/2), 0.852 mT (S=5/2) at second order
    assert err[2] < 0.01, err
    assert err[2] < 0.2 * err[1], err


def test_resfreqs_perturb_zfs_hyperfine_cross_term_sign():
    """The D-A cross term of resfreqs_perturb had the sign opposite to resfields_perturb."""
    from torchspin.resfreqs_perturb import resfreqs_perturb
    g, D, (phi, theta) = [2.0, 2.05, 2.1], [-30.0, -50.0, 80.0], (0.7, 1.1)
    A = np.array([[48.0, 8.0, 24.0], [8.0, 96.0, 22.0], [24.0, 22.0, 160.0]])
    H, Sop = _hamiltonian(1.5, g, D=D, I=1.5, A=A, nuc='63Cu')
    _, exact = _allowed(H, Sop, 340.0 * _unit(phi, theta), 12)
    sys = SpinSystem(S=1.5, g=g, D=D, Nucs='63Cu', A=A.tolist())
    nu = np.sort(resfreqs_perturb(sys, phi, theta, Experiment(Field=340.0), order=2)[0].numpy()) * 1e3
    assert nu.shape == exact.shape
    # old code: 7.86 MHz; fixed: 0.06 MHz (the nuclear Zeeman term, which the solver omits)
    assert np.abs(nu - exact).max() < 0.3


# ── R1-6: a non-symmetric full hyperfine matrix in the perturbation solvers ──

_A_NONSYM = 3.0 * np.array([[6.0, 3.0, -2.0], [-1.0, 12.0, 5.0], [8.0, 0.5, 20.0]])
_G_RHOMBIC = [2.0, 2.05, 2.1]


def test_full_A_convention_is_S_A_I():
    """The reference of the tests below: ham() builds S.A.I from a full A matrix."""
    from torchspin.ham import ham
    sys = SpinSystem(S=0.5, g=_G_RHOMBIC, Nucs='15N', A=_A_NONSYM.tolist())
    Bv = np.array([30.0, -50.0, 320.0])
    H, _ = _hamiltonian(0.5, _G_RHOMBIC, I=0.5, A=_A_NONSYM, nuc='15N')
    assert np.abs(np.asarray(ham(sys, Bv.tolist())) - H(Bv)).max() < 1e-9


@pytest.mark.parametrize('phi,theta', [(0.7, 1.1), (2.0, 0.4), (4.0, 2.2)])
def test_resfields_perturb_nonsymmetric_A_matches_exact(phi, theta):
    from torchspin.resfields_perturb import resfields_perturb_batch
    H, Sop = _hamiltonian(0.5, _G_RHOMBIC, I=0.5, A=_A_NONSYM, nuc='15N')
    exact = _exact_fields(H, Sop, _unit(phi, theta), 9500.0, 2, 330.0, 250.0, 450.0)
    sys = SpinSystem(S=0.5, g=_G_RHOMBIC, Nucs='15N', A=_A_NONSYM.tolist())
    B = np.sort(resfields_perturb_batch(sys, _t(phi), _t(theta),
                                        Experiment(mwFreq=9.5, Range=[200, 500]))[0][0].numpy())
    # old code (A used as its transpose): 0.105, 0.111, 0.064 mT; fixed: at most 0.0002 mT
    assert np.abs(B - exact).max() < 2e-3


@pytest.mark.parametrize('phi,theta', [(0.7, 1.1), (2.0, 0.4), (4.0, 2.2)])
def test_resfreqs_perturb_nonsymmetric_A_matches_exact(phi, theta):
    from torchspin.resfreqs_perturb import resfreqs_perturb
    H, Sop = _hamiltonian(0.5, _G_RHOMBIC, I=0.5, A=_A_NONSYM, nuc='15N')
    _, exact = _allowed(H, Sop, 340.0 * _unit(phi, theta), 2)
    sys = SpinSystem(S=0.5, g=_G_RHOMBIC, Nucs='15N', A=_A_NONSYM.tolist())
    nu = np.sort(resfreqs_perturb(sys, phi, theta, Experiment(Field=340.0))[0].numpy()) * 1e3
    err = np.abs(nu - exact).max()
    assert err < 0.1, err


def test_perturb_nonsymmetric_A_second_order_with_zfs():
    """Second order (tr(A'A), adj(A), the D-A term) with a large non-symmetric A and D."""
    from torchspin.resfields_perturb import resfields_perturb_batch
    D, (phi, theta) = [-30.0, -50.0, 80.0], (0.7, 1.1)
    A = 8.0 / 3.0 * _A_NONSYM
    H, Sop = _hamiltonian(1.5, _G_RHOMBIC, D=D, I=1.5, A=A, nuc='63Cu')
    exact = _exact_fields(H, Sop, _unit(phi, theta), 9500.0, 12, 340.0, 280.0, 400.0)
    sys = SpinSystem(S=1.5, g=_G_RHOMBIC, D=D, Nucs='63Cu', A=A.tolist())
    B = np.sort(resfields_perturb_batch(sys, _t(phi), _t(theta),
                                        Experiment(mwFreq=9.5, Range=[100, 600]))[0][0].numpy())
    err = np.abs(B - exact).max()
    assert err < 0.02, err      # A used as its transpose: 0.87 mT; fixed: 0.005 mT


def test_perturb_symmetric_A_unchanged_by_transpose():
    """A symmetric full A and the same tensor as principal values + AFrame agree."""
    from torchspin.resfields_perturb import resfields_perturb_batch
    from torchspin.rotations import erot
    ang = [0.3, 0.8, -0.5]
    R = np.asarray(erot(ang)).T
    Afull = R @ np.diag([20.0, 40.0, 110.0]) @ R.T
    exp = Experiment(mwFreq=9.5, Range=[200, 500])
    a = resfields_perturb_batch(SpinSystem(S=0.5, g=_G_RHOMBIC, Nucs='14N', A=Afull.tolist()),
                                _t(0.7), _t(1.1), exp)[0][0]
    b = resfields_perturb_batch(SpinSystem(S=0.5, g=_G_RHOMBIC, Nucs='14N', A=[20.0, 40.0, 110.0],
                                           AFrame=ang), _t(0.7), _t(1.1), exp)[0][0]
    assert torch.allclose(a, b, atol=1e-9, rtol=0)


# ── P15 and neighbors: endorfrq_perturb at second order ──

def _exact_endor(S, g, I, A, nuc, B, phi, theta, D=None, Q=None):
    """Nuclear transition frequencies within each mS manifold (Zeeman >> everything else)."""
    H, _ = _hamiltonian(S, g, D=D, I=I, A=A, nuc=nuc, Q=Q)
    w = np.linalg.eigvalsh(H(B * _unit(phi, theta)))
    return np.sort(np.diff(w.reshape(int(2 * S + 1), int(2 * I + 1)), axis=1).ravel())


def _endor_err(B, phi, theta, order=2, **kw):
    from torchspin.endorfrq_perturb import endorfrq_perturb
    A = kw['A']
    sys_kw = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()
              if k not in ('I', 'nuc')}
    sys = SpinSystem(Nucs=kw['nuc'], **sys_kw)
    exact = _exact_endor(kw['S'], kw['g'], kw['I'], A, kw['nuc'], B, phi, theta,
                         D=kw.get('D'), Q=kw.get('Q'))
    f = np.sort(endorfrq_perturb(sys, B, phi, theta, order=order)[0].numpy())
    assert f.shape == exact.shape
    return np.abs(f - exact).max()


@pytest.mark.parametrize('A', [[60.0, 70.0, 90.0], [-60.0, -70.0, -90.0]])
@pytest.mark.parametrize('phi,theta', [(0.6, 0.8), (1.0, 1.2)])
def test_endorfrq_perturb_strong_coupling_with_zfs(A, phi, theta):
    """P15: S = 3/2 with D and a strongly coupled 1H; the D-A term had the wrong relative sign."""
    kw = dict(S=1.5, g=[2.0, 2.0, 2.0], D=[-100.0, -200.0, 300.0], I=0.5, nuc='1H', A=A)
    e1, e2 = (_endor_err(1200.0, phi, theta, order=o, **kw) for o in (1, 2))
    # old code, second order: 0.84, 0.35, 1.34, 0.63 MHz (worse than first order); fixed: <= 0.06
    assert e2 < 0.1, (e1, e2)
    assert e2 < 0.2 * e1, (e1, e2)


def test_endorfrq_perturb_zfs_term_is_second_order_accurate():
    """Halving D and A must cut the error about eightfold (third-order remainder)."""
    full = _endor_err(1200.0, 0.6, 0.8, S=1.5, g=[2.0, 2.05, 2.2], D=[-100.0, -200.0, 300.0],
                      I=1.0, nuc='14N', A=[60.0, 70.0, 90.0])
    half = _endor_err(1200.0, 0.6, 0.8, S=1.5, g=[2.0, 2.05, 2.2], D=[-50.0, -100.0, 150.0],
                      I=1.0, nuc='14N', A=[30.0, 35.0, 45.0])
    assert full < 0.05 and half < full / 5, (full, half)     # old code: 0.91 and 0.22 MHz


@pytest.mark.parametrize('label,B,A', [('strong', 340.0, [20.0, 30.0, 40.0]),
                                       ('strong, A < 0', 340.0, [-20.0, -30.0, -40.0]),
                                       ('weak', 3400.0, [0.5, 0.7, 1.5])])
@pytest.mark.parametrize('phi,theta', [(0.6, 0.8), (1.0, 1.2), (2.5, 2.0)])
def test_endorfrq_perturb_second_order_quadrupole(label, B, A, phi, theta):
    """14N with Q: tr(Q^2) in the second-order term, and its sign at strong coupling."""
    kw = dict(S=0.5, g=[2.0, 2.05, 2.2], I=1.0, nuc='14N', A=A, Q=[-0.4, -0.6, 1.0])
    e1, e2 = (_endor_err(B, phi, theta, order=o, **kw) for o in (1, 2))
    # old code: 0.025 to 0.064 MHz at second order (no better than first order); fixed: <= 0.006
    assert e2 < 0.01, (label, e1, e2)
    assert e2 < 0.3 * e1, (label, e1, e2)


@pytest.mark.parametrize('phi,theta', [(0.6, 0.8), (1.0, 1.2)])
def test_endorfrq_perturb_nonsymmetric_A_matches_exact(phi, theta):
    """A non-symmetric full A (S.A.I) was used as its transpose: 6.5 and 2.0 MHz off."""
    err = _endor_err(340.0, phi, theta, S=0.5, g=[2.0, 2.05, 2.2], I=0.5, nuc='1H',
                     A=4.0 / 3.0 * _A_NONSYM)
    assert err < 0.01, err


# ── R1-7: single-orientation solvers vs their batch versions ──

def _freq_sweep_intensity_sum(S, g, B, phi, theta, T, I=None, A=None, nuc=None, window=(8e3, 11e3)):
    """Sum over transitions in the window of (chi-averaged perpendicular rate) x
    (population difference), from a Hamiltonian built here."""
    from torchspin.constants import BOLTZMANN
    H, Sop = _hamiltonian(S, g, I=I, A=A, nuc=nuc)
    n = _unit(phi, theta)
    mu = [-_BE * g[i] * Sop[i] for i in range(3)]
    if I is not None:
        Iop = [np.kron(np.eye(int(2 * S + 1)), o) for o in _spin_ops(I)]
        bn = NMAGN * 1e-3 / PLANCK / 1e6 * nucgval(nuc)
        mu = [mu[i] + bn * Iop[i] for i in range(3)]
    w, v = np.linalg.eigh(H(B * n))
    N = len(w)
    if T is None:
        nuc_states = 1 if I is None else int(2 * I + 1)
        pol = lambda a, b: 1.0 / nuc_states
    else:
        p = np.exp(-PLANCK * 1e6 * (w - w[0]) / BOLTZMANN / T)
        p = p / p.sum()
        pol = lambda a, b: p[a] - p[b]
    total = 0.0
    for a in range(N):
        for b in range(a + 1, N):
            if window[0] <= w[b] - w[a] <= window[1]:
                m = np.array([v[:, a].conj() @ M @ v[:, b] for M in mu])
                total += ((abs(m) ** 2).sum() - abs(m @ n) ** 2) / 2 * pol(a, b)
    return total


@pytest.mark.parametrize('T', [None, 4.0, 300.0])
def test_resfreqs_matrix_temperature_not_divided_by_nuclear_states(T):
    """With Temperature the populations already cover the nuclear sublevels."""
    from torchspin.resfreqs_matrix import resfreqs_matrix
    g, A, (phi, theta), B = [2.05, 2.06, 2.2], [60.0, 80.0, 500.0], (0.7, 1.1), 330.0
    sys = SpinSystem(S=0.5, g=g, Nucs='63Cu', A=A)
    exp = Experiment(Field=B, mwRange=[8, 11], **({} if T is None else {'Temperature': T}))
    got = float(resfreqs_matrix(sys, phi, theta, B, (8.0, 11.0), 0.0, exp=exp,
                                opt=Options(Threshold=0))[1].sum())
    ref = _freq_sweep_intensity_sum(0.5, g, B, phi, theta, T, I=1.5, A=A, nuc='63Cu')
    # old code at 300 K: 0.0421 instead of 0.1683 (a factor 2I+1 = 4); 4 K: 3.152 instead of 12.610
    assert got == pytest.approx(ref, rel=1e-8)
    # and the hyperfine lines together carry the intensity of the line without the nucleus
    bare = _freq_sweep_intensity_sum(0.5, g, B, phi, theta, T)
    assert got == pytest.approx(bare, rel=5e-3)


def test_resfields_perturb_single_matches_batch_with_temperature():
    """The single-orientation solver applies Boltzmann populations like the batch solver."""
    from torchspin.resfields_perturb import resfields_perturb, resfields_perturb_batch
    sys = SpinSystem(S=0.5, g=[2.05, 2.06, 2.2], Nucs='63Cu', A=[60.0, 80.0, 500.0])
    exp = Experiment(mwFreq=9.5, Range=[250, 400], Temperature=4.0)
    B1, I1 = resfields_perturb(sys, 0.7, 1.1, exp)
    Bb, Ib = resfields_perturb_batch(sys, _t(0.7), _t(1.1), exp)
    assert torch.allclose(B1, Bb[0]) and torch.allclose(I1, Ib[0], rtol=1e-6)
    hot = resfields_perturb(sys, 0.7, 1.1, Experiment(mwFreq=9.5, Range=[250, 400]))[1]
    # S = 1/2 at 9.5 GHz and 4 K: polarization tanh(h nu / 2kT) = 0.0569
    from torchspin.constants import BOLTZMANN
    pol = math.tanh(PLANCK * 9.5e9 / (2 * BOLTZMANN * 4.0))
    assert float(I1.sum() / hot.sum()) == pytest.approx(pol, rel=2e-2)


def test_perturbation_theory_refuses_parallel_mode():
    """Parallel mode gave all-zero intensities without a word (matrix: 0.3 % of perpendicular)."""
    from torchspin.resfields_perturb import resfields_perturb, resfields_perturb_batch
    from torchspin import pepper
    sys = SpinSystem(S=0.5, g=[2.05, 2.06, 2.2], Nucs='63Cu', A=[60.0, 80.0, 500.0], lw=2.0)
    exp = Experiment(mwFreq=9.5, Range=[250, 400], Mode='parallel')
    # the truth is not zero: parallel-mode rate |<a|n.mu|b>|^2 of the allowed lines
    H, Sop = _hamiltonian(0.5, [2.05, 2.06, 2.2], I=1.5, A=[60.0, 80.0, 500.0], nuc='63Cu')
    n = _unit(0.7, 1.1)
    w, v = np.linalg.eigh(H(330.0 * n))
    muz = sum(-_BE * g * n[i] * Sop[i] for i, g in enumerate([2.05, 2.06, 2.2]))
    assert max(abs(v[:, a].conj() @ muz @ v[:, 7 - a]) ** 2 for a in range(4)) > 1e-3
    with pytest.raises(ValueError, match='parallel'):
        resfields_perturb(sys, 0.7, 1.1, exp)
    with pytest.raises(ValueError, match='parallel'):
        resfields_perturb_batch(sys, _t(0.7), _t(1.1), exp)
    with pytest.raises(ValueError, match='parallel'):
        pepper(sys, exp, Options(Method='perturb', GridSize=[10, 2]))
    # a tilted linear mode keeps working
    tilted = Experiment(mwFreq=9.5, Range=[250, 400], mwMode=('y', -math.pi / 4))
    assert float(resfields_perturb(sys, 0.7, 1.1, tilted)[1].sum()) > 0


def test_resfreqs_perturb_refuses_what_it_ignores():
    from torchspin.resfreqs_perturb import resfreqs_perturb
    sys = SpinSystem(S=0.5, g=[2.05, 2.06, 2.2], Nucs='63Cu', A=[60.0, 80.0, 500.0])
    assert resfreqs_perturb(sys, 0.7, 1.1, Experiment(Field=330.0))[0].numel() == 4
    with pytest.raises(ValueError, match='Boltzmann'):
        resfreqs_perturb(sys, 0.7, 1.1, Experiment(Field=330.0, Temperature=4.0))
    with pytest.raises(ValueError, match='perpendicular'):
        resfreqs_perturb(sys, 0.7, 1.1, Experiment(Field=330.0, Mode='parallel'))


# ── R2-11: utilities ──

def _rodrigues(n, rho):
    """Rotation matrix of rotmat2axi's (passive) convention: n ~ (R23-R32, R31-R13, R12-R21)."""
    n = np.asarray(n, float)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return math.cos(rho) * np.eye(3) + (1 - math.cos(rho)) * np.outer(n, n) - math.sin(rho) * K


@pytest.mark.parametrize('axis', [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 1], [0, 1, -1],
                                  [1, 1, 0], [1, -2, 3], [0, 1e-3, 1]])
@pytest.mark.parametrize('rho', [math.pi, math.pi - 1e-9, math.pi - 1e-5, 2.0, 1e-4])
def test_rotmat2axi_round_trip(axis, rho):
    """The returned axis and angle rebuild the matrix, also at a rotation by pi."""
    from torchspin.rotutils import rotmat2axi
    n0 = np.asarray(axis, float) / np.linalg.norm(axis)
    R = _rodrigues(n0, rho)
    n, r = rotmat2axi(R)
    assert abs(np.linalg.norm(n) - 1) < 1e-12
    # old code: axis z for a pi rotation about y or about (0,1,1), rebuilt matrix off by 2
    assert np.abs(_rodrigues(n, r) - R).max() < 1e-7
    if rho < math.pi - 1e-6:
        assert np.abs(n - n0).max() < 1e-6        # away from pi the sign of the axis is fixed


def test_rotmat2axi_identity():
    from torchspin.rotutils import rotmat2axi
    n, r = rotmat2axi(np.eye(3))
    assert r == 0.0 and np.allclose(n, [0, 0, 1])


@pytest.mark.parametrize('deg', [60.0, -60.0, 150.0, -120.0, 5.0])
def test_dihedral_angle_has_iupac_sign(deg):
    """Looking along p2 -> p3 (+z), p4 rotated clockwise from p1 is a positive dihedral.

    Seen from the viewer at -z, a counterclockwise rotation about +z is clockwise."""
    from torchspin.mdload import _dihedral_angle
    a = math.radians(deg)
    p1, p2, p3 = np.array([1.0, 0, 0]), np.zeros(3), np.array([0, 0, 1.5])
    p4 = np.array([math.cos(a), math.sin(a), 1.5])
    # independent closed form: atan2(|b2| b1.(b2 x b3), (b1 x b2).(b2 x b3))
    b1, b2, b3 = p2 - p1, p3 - p2, p4 - p3
    ref = math.atan2(np.linalg.norm(b2) * b1 @ np.cross(b2, b3), np.cross(b1, b2) @ np.cross(b2, b3))
    assert ref == pytest.approx(a, abs=1e-12)
    assert float(_dihedral_angle(p1, p2, p3, p4)) == pytest.approx(a, abs=1e-12)   # old code: -a
    # trajectory layout (3, nSteps), as mdload calls it
    stack = lambda p: np.stack([p, p], axis=1)
    out = _dihedral_angle(stack(p1), stack(p2), stack(p3), stack(p4))
    assert out.shape == (2,) and np.allclose(out, a)


def test_mdload_dihedrals_sign_of_gauche_plus_side_chain():
    """chi1 of an R1 side chain built with a +60 degree N-CA-CB-SG dihedral."""
    from torchspin.mdload import _calc_dihedrals
    a = math.radians(60.0)
    atoms = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1.5], [math.cos(a), math.sin(a), 1.5]])
    xyz = np.repeat(atoms.T[None], 3, axis=0)                 # (nFrames, 3, nAtoms)
    topo = {'idx_N': 0, 'idx_CA': 1, 'idx_CB': 2, 'idx_SG': 3}
    chi = _calc_dihedrals(xyz, topo, 'R1')
    assert chi.shape == (1, 3) and np.allclose(chi, a)


@pytest.mark.parametrize('deriv,poly_order', [(0, 2), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4)])
def test_datasmooth_savgol_derivative_is_the_derivative(deriv, poly_order):
    """A polynomial of degree <= poly_order is differentiated exactly (unit point spacing)."""
    from torchspin.utils import datasmooth
    x = np.arange(60, dtype=float)
    coef = [0.5, -1.0, 0.3, 0.02, -0.001][:poly_order + 1]
    y = np.polynomial.polynomial.polyval(x, coef)
    ref = np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(coef, deriv)
                                           if deriv else coef)
    out = datasmooth(y, 4, method='savgol', poly_order=poly_order, deriv=deriv)
    # old code: half the second derivative (x^2 gave 1), a sixth of the third
    assert np.allclose(out[8:-8], ref[8:-8], rtol=1e-9, atol=1e-9)


def test_datasmooth_savgol_second_derivative_of_x_squared():
    from torchspin.utils import datasmooth
    x = np.arange(40, dtype=float)
    out = datasmooth(x ** 2, 3, method='savgol', poly_order=2, deriv=2)
    assert np.allclose(out[6:-6], 2.0)
    # with an axis of spacing dx the derivative is out / dx**2
    dx = 0.25
    out = datasmooth((dx * x) ** 2, 3, method='savgol', poly_order=2, deriv=2) / dx ** 2
    assert np.allclose(out[6:-6], 2.0)


@pytest.mark.parametrize('L,M', [(1, 1), (1, -1), (2, 1), (2, -1), (3, 1), (3, 3), (3, -3),
                                 (2, 2), (2, -2), (4, 3), (5, -5), (2, 0)])
def test_real_spherharm_nonnegative_near_pole_and_matches_cartesian(L, M):
    """Real harmonics carry no Condon-Shortley phase (EasySpin, Blanco et al. 1997)."""
    from torchspin.angmom import spherharm
    assert spherharm(L, M, 0.05, 0.05, kind='r') > 0          # old code: < 0 for odd M
    # closed Cartesian forms of the unsigned real harmonics
    th, ph = 0.7, 0.4
    x, y, z = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)
    known = {(1, 1): math.sqrt(3 / (4 * math.pi)) * x,
             (1, -1): math.sqrt(3 / (4 * math.pi)) * y,
             (2, 1): math.sqrt(15 / (4 * math.pi)) * x * z,
             (2, -1): math.sqrt(15 / (4 * math.pi)) * y * z,
             (2, 2): math.sqrt(15 / (16 * math.pi)) * (x * x - y * y),
             (2, -2): math.sqrt(15 / (4 * math.pi)) * x * y,
             (2, 0): math.sqrt(5 / (16 * math.pi)) * (3 * z * z - 1),
             (3, 3): math.sqrt(35 / (32 * math.pi)) * x * (x * x - 3 * y * y),
             (3, -3): math.sqrt(35 / (32 * math.pi)) * y * (3 * x * x - y * y)}
    if (L, M) in known:
        assert spherharm(L, M, th, ph, kind='r') == pytest.approx(known[(L, M)], rel=1e-12)


def test_complex_spherharm_keeps_condon_shortley_phase():
    from torchspin.angmom import spherharm
    th, ph = 0.7, 0.4
    ref = -math.sqrt(3 / (8 * math.pi)) * math.sin(th) * complex(math.cos(ph), math.sin(ph))
    assert spherharm(1, 1, th, ph) == pytest.approx(ref, rel=1e-12)


# ── P18: resonator() with a time axis that does not start at zero ──

def _gaussian_pulse():
    t = np.linspace(0, 0.1, 1001)
    return t, np.exp(-4 * math.log(2) * (t - 0.05) ** 2 / 0.03 ** 2)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
@pytest.mark.parametrize('offset', [0.0, 0.1, -0.05])
def test_resonator_time_axis_offset(offset):
    """An on-resonance RLC resonator is a first-order low pass with tau = QL/(pi nu0)."""
    from torchspin.resonator import resonator
    t, g = _gaussian_pulse()
    tau = 100 / (math.pi * 9500.0)                                  # µs
    tt = np.linspace(0, 0.2, 200001)
    gg = np.exp(-4 * math.log(2) * (tt - 0.05) ** 2 / 0.03 ** 2) * (tt <= 0.1)
    brute = np.convolve(gg, np.exp(-tt / tau) / tau)[:len(tt)] * (tt[1] - tt[0])
    t_out, s_out = resonator(t + offset, g, 9.5, nu0=9.5, QL=100)
    # old code, axis starting at 0.1 µs: peak 1.255 at 0.008 µs (at 0.5 µs: 206)
    assert abs(s_out).max() == pytest.approx(brute.max(), rel=5e-3)                 # 0.9698
    assert t_out[np.argmax(abs(s_out))] - offset == pytest.approx(tt[np.argmax(brute)], abs=5e-4)
    assert t_out[0] == pytest.approx(offset, abs=1e-12)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
@pytest.mark.parametrize('option', ['simulate', 'compensate'])
def test_resonator_is_time_shift_invariant(option):
    from torchspin.resonator import resonator
    t, g = _gaussian_pulse()
    t_a, s_a = resonator(t, g, 9.5, nu0=9.5, QL=100, option=option)
    t_b, s_b = resonator(t + 0.25, g, 9.5, nu0=9.5, QL=100, option=option)
    assert t_a.shape == t_b.shape
    assert np.allclose(t_b - 0.25, t_a, atol=1e-12)
    assert np.allclose(s_b, s_a, rtol=1e-6, atol=1e-9 * abs(s_a).max())


# ── R1-8: phi-dependent Ordering callables at the phi = 2 pi -> 0 border and the pole ──

def _p2(c):
    return (3 * c * c - 1) / 2


def _order_along_x(alpha, beta, gamma):
    """exp(3 P2) about the molecular x axis: peaked on the phi border of the Ci grid.
    (-sin b cos g, sin b sin g, cos b) is the sample z axis in the molecular frame."""
    return np.exp(3 * _p2(-np.sin(beta) * np.cos(gamma)))


def _sphere_quadrature(nt, nphi):
    c, wc = np.polynomial.legendre.leggauss(nt)
    phi = (np.arange(nphi) + 0.5) * 2 * math.pi / nphi
    C, PH = np.meshgrid(c, phi, indexing='ij')
    st = np.sqrt(1 - C.ravel() ** 2)
    n = np.stack([st * np.cos(PH.ravel()), st * np.sin(PH.ravel()), C.ravel()], axis=1)
    return n, np.repeat(wc[:, None], nphi, axis=1).ravel()


@pytest.mark.parametrize('N', [10, 19])
def test_ordering_facet_weights_have_the_moments_of_the_distribution(N):
    """<x^2>, <y^2>, <z^2> of the facet weights vs a quadrature of the same function."""
    from torchspin.pepper import _facets
    from torchspin.sphgrid import sphgrid
    tri, w = _facets('Ci', N, None, ordering=(_order_along_x, np.eye(3)))
    phi, theta, _, _ = sphgrid('Ci', N)
    phi, theta = phi.numpy(), theta.numpy()
    v = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1)
    c = v[tri].mean(axis=1)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    got = np.array([(w * c[:, i] ** 2).sum() / w.sum() for i in range(3)])
    n, wq = _sphere_quadrature(200, 400)
    f = np.exp(3 * _p2(n[:, 0])) * wq
    ref = np.array([(f * n[:, i] ** 2).sum() / f.sum() for i in range(3)])     # 0.7367 0.1316 0.1316
    assert np.abs(got - ref).max() < 3e-3, (got, ref)


def test_ordering_callable_peaked_on_phi_border_matches_brute_force():
    """S = 1/2 powder with rhombic g, weights exp(3 P2(n_x)); reference: analytic resonance
    fields on a dense quadrature grid."""
    from torchspin import pepper
    g, lw = np.array([1.95, 2.08, 2.25]), 3.0
    x = np.linspace(280, 360, 601)
    n, wq = _sphere_quadrature(200, 400)
    geff = np.linalg.norm(n * g, axis=1)
    u = n * g / geff[:, None]
    B = PLANCK * 9.5e9 / (BMAGN * geff) * 1e3
    amp = ((g ** 2).sum() - ((u * g) ** 2).sum(axis=1)) / geff * wq * np.exp(3 * _p2(n[:, 0]))
    sig = lw / math.sqrt(8 * math.log(2))
    ref = np.zeros_like(x)
    for k in range(0, len(n), 20000):
        ref += (amp[k:k + 20000, None]
                * np.exp(-(x[None, :] - B[k:k + 20000, None]) ** 2 / (2 * sig ** 2))).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        y = pepper(SpinSystem(S=0.5, g=g.tolist(), lw=lw),
                   Experiment(mwFreq=9.5, Range=[280, 360], nPoints=601, Harmonic=0,
                              Ordering=_order_along_x),
                   Options(GridSize=[19, 4]))[1].numpy()
    dev = np.abs(y / y.sum() - ref / ref.sum()).max() / (ref / ref.sum()).max()
    assert dev < 5e-3, dev          # old code: 0.0118; fixed: 0.0024


def test_ordering_of_beta_alone_does_not_depend_on_the_phi_repair():
    """Scalar lambda and the same function as a callable of beta give identical facet weights."""
    from torchspin.ordering import ordering_function
    from torchspin.pepper import _facets
    a = _facets('Ci', 19, None, ordering=(ordering_function(3.0), np.eye(3)))[1]
    b = _facets('Ci', 19, None, ordering=(lambda al, be, ga: np.exp(3 * _p2(np.cos(be))),
                                          np.eye(3)))[1]
    assert np.allclose(a, b, rtol=1e-12)
    assert a.sum() == pytest.approx(4 * math.pi, rel=1e-12)


# ── R1-9: integrated intensity with looping transitions (documented, not fixed) ──

def _field_sweep_integral_brute(S, D, E, nu_mhz, B, nt=64, sig=120.0):
    """Integral over the field axis B (mT) of a powder field sweep, isotropic g = 2, without
    a resonance search: at every field, sum over level pairs and orientations of
    (chi-averaged perpendicular rate) x Gaussian(nu_ij - nu).  Integrating over B turns each
    Gaussian into rate/|d nu_ij/dB| at its resonances, looping transitions included.
    pepper's integral is 8 pi^2 times this orientation average."""
    Sop = [torch.tensor(o) for o in _spin_ops(S)]
    Dt = [-D / 3 + E, -D / 3 - E, 2 * D / 3]
    H0 = sum(Dt[i] * Sop[i] @ Sop[i] for i in range(3))
    c, wc = np.polynomial.legendre.leggauss(nt)
    c, wc = (c + 1) / 2, wc / 2                                    # one octant (D2h)
    phi = (np.arange(nt) + 0.5) * (math.pi / 2) / nt
    C, PH = (a.ravel() for a in np.meshgrid(c, phi, indexing='ij'))
    w = torch.tensor(np.repeat(wc, nt) / nt)
    st = np.sqrt(1 - C ** 2)
    zl = np.stack([st * np.cos(PH), st * np.sin(PH), C], axis=1)
    xl = np.stack([C * np.cos(PH), C * np.sin(PH), -st], axis=1)
    yl = np.cross(zl, xl)
    op = lambda v: _BE * 2.0 * sum(torch.tensor(v[:, i])[:, None, None] * Sop[i] for i in range(3))
    Mz, Mx, My = op(zl), op(xl), op(yl)
    iu, ju = np.triu_indices(H0.shape[0], 1)
    total = 0.0
    for b in B:
        Ev, V = torch.linalg.eigh(H0[None] + b * Mz)
        rate = ((V.mH @ Mx @ V).abs() ** 2 + (V.mH @ My @ V).abs() ** 2) / 2
        f = Ev[:, ju] - Ev[:, iu]
        total += float((w[:, None] * rate[:, iu, ju]
                        * torch.exp(-(f - nu_mhz) ** 2 / (2 * sig ** 2))).sum())
    return total / (sig * math.sqrt(2 * math.pi)) * (B[1] - B[0])


def _pepper_integral(S, D, E, rng, lw, grid, n=401):
    from torchspin import pepper
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        x, y = pepper(SpinSystem(S=S, g=2.0, D=[D, E], lw=lw),
                      Experiment(mwFreq=9.5, Range=list(rng), nPoints=n, Harmonic=0),
                      Options(GridSize=grid))
    return float(y.sum() * (x[1] - x[0]))


def test_integrated_intensity_without_looping_transitions_is_exact():
    """S = 1, D = 300 MHz: no looping transitions; pepper's integral is 8 pi^2 x brute force."""
    B = np.linspace(250, 430, 401)
    ref = 8 * math.pi ** 2 * _field_sweep_integral_brute(1.0, 300.0, 30.0, 9500.0, B, sig=40.0)
    assert _pepper_integral(1.0, 300.0, 30.0, (250, 430), 3.0, [19, 4]) == pytest.approx(ref, rel=2e-3)


def test_looping_transitions_lose_a_documented_share_of_the_intensity():
    """KNOWN_LIMITATIONS, 'Looping transitions': S = 2, D = 6000, E = 600 MHz at 9.5 GHz keeps
    0.90 of the integrated intensity at GridSize [19, 4] and 0.94 at [61, 4] (facets with a
    knot where the transition does not resonate are dropped).  This test documents the size
    of the loss; raise the lower bounds if partial facets are ever integrated."""
    B = np.linspace(0, 900, 401)
    ref = 8 * math.pi ** 2 * _field_sweep_integral_brute(2.0, 6000.0, 600.0, 9500.0, B)
    r19 = _pepper_integral(2.0, 6000.0, 600.0, (0, 900), 15.0, [19, 4]) / ref
    r61 = _pepper_integral(2.0, 6000.0, 600.0, (0, 900), 15.0, [61, 4]) / ref
    assert 0.88 < r19 < 0.92, r19
    assert 0.92 < r61 < 0.96, r61
    assert r61 > r19

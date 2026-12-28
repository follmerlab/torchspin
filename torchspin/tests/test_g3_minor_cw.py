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

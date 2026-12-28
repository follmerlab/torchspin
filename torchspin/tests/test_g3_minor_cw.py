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


def _hamiltonian(S, g, D=None, I=None, A=None, nuc=None):
    """H(B vector in mT) in MHz: muB B.g.S + S.D.S + S.A.I - gn muN B.I (S first)."""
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

"""
Stochastic Liouville equation solver for slow-motion CW EPR — port of
EasySpin's ``chili`` (general Liouvillian method).

Mirrors, function by function, EasySpin's ``chili.m`` and its private helpers
``generateoribasis``, ``jjjsymbol``, ``magint``, ``rbos``, ``hil2liouv``,
``liouvhamiltonian``, ``diffsuperop``, ``chili_xlmk``, ``chili_eqpopvec``,
``chili_lanczos``/``chili_contfracspec`` and the surrounding field-sweep and
output-scaling logic.  The spin Liouville space uses MATLAB's column-major
``vec`` convention throughout so that indices, ``pq`` ordering and the
detection vector coincide with EasySpin's.

Public entry point: :func:`chili_sle` (called by :func:`torchspin.chili`).
"""
from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from torchspin.constants import BMAGN, PLANCK, NMAGN, BOLTZMANN
from torchspin.angmom import wigner3j, wignerd
from torchspin.spinops import sop
from torchspin.rotations import erot
from torchspin.sphgrid import sphgrid
from torchspin.convspec import convspec
from torchspin.dataproc import fieldmod

__all__ = ['ChiliSLEOptions', 'chili_sle']


# =============================================================================
# Options
# =============================================================================

@dataclass
class ChiliSLEOptions:
    """Options for :func:`chili_sle` (EasySpin ``Opt`` fields of chili)."""
    LLMK: list = field(default_factory=lambda: [14, 7, 2, 6])
    jKmin: Optional[int] = None          # -1 or +1; auto from tensor collinearity
    evenK: Optional[bool] = None         # auto: no beta tilts
    highField: bool = False              # pSmin = +1
    pImax: Optional[list] = None
    pImaxall: Optional[int] = None
    MpSymm: Optional[bool] = None        # None = prune whenever the M-pS-pI symmetry holds
    Solver: str = ''                     # 'L' (Lanczos), '\\' (direct), 'E' (eigen); '' = auto
    FieldSweepMethod: str = ''           # 'approxlin' (default), 'approxinv', 'explicit'
    GridSize: int = 19                   # powder grid (only with an orienting potential)
    GridSymmetry: str = 'Dinfh'
    Rescale: bool = True
    Threshold: float = 1e-6
    Lentz: bool = True
    IncludeNZI: bool = True
    PostConvNucs: list = field(default_factory=list)
    useStartvecSelectionRules: bool = True
    PeqTol: Optional[list] = None
    Verbosity: int = 0


# =============================================================================
# Orientational basis (generateoribasis.m, processbasis in chili.m)
# =============================================================================

@dataclass
class Basis:
    LLMK: list
    evenLmax: int = 0
    oddLmax: int = 0
    Mmax: int = 0
    Kmax: int = 0
    jKmin: Optional[int] = None
    evenK: Optional[bool] = None
    pSmin: int = -1
    pImax: Optional[np.ndarray] = None
    pImaxall: float = 0.0
    MpSymm: bool = False
    L: Optional[np.ndarray] = None
    jK: Optional[np.ndarray] = None
    K: Optional[np.ndarray] = None
    M: Optional[np.ndarray] = None
    DirTilt: bool = False


def processbasis(basis: Basis, max_potential_K: Optional[int], I: list, symmetry: dict) -> Basis:
    """EasySpin chili.m ``processbasis``."""
    nNuclei = len(I)
    basis.evenLmax, basis.oddLmax, basis.Mmax, basis.Kmax = [int(v) for v in basis.LLMK]
    if basis.jKmin is None:
        basis.jKmin = +1 if symmetry['tensorsCollinear'] else -1
    if basis.evenK is None:
        basis.evenK = bool(symmetry['nobetatilts'])
    # NOTE: EasySpin's chili.m contains a block (commented out in the shipped
    # version) that would set oddLmax = Kmax = 0 for axial systems; it is not
    # active, so it is not reproduced here.
    I = np.asarray(I, dtype=float)
    if nNuclei == 0:
        basis.pImax = np.zeros(0)
        basis.pImaxall = 0.0
    else:
        if basis.pImax is None:
            basis.pImax = 2 * I
        pI = np.asarray(basis.pImax, dtype=float)
        if pI.size == 1 and nNuclei > 1:
            pI = np.full(nNuclei, float(pI))
        basis.pImax = np.minimum(pI, 2 * I)
        if basis.pImaxall is None:
            basis.pImaxall = float(np.sum(basis.pImax))
        basis.pImaxall = min(float(basis.pImaxall), float(np.sum(2 * I)))
    return basis


def generateoribasis(basis: Basis) -> Basis:
    """EasySpin ``generateoribasis`` — LjKKM basis (L-ordered)."""
    Leven = list(range(0, basis.evenLmax + 1, 2))
    Lodd = list(range(1, basis.oddLmax + 1, 2))
    Llist = sorted(Leven + Lodd)
    Kmax = basis.Kmax
    if basis.evenK:
        Kmax = (Kmax // 2) * 2
    Mmax = basis.Mmax
    deltaK = 2 if basis.evenK else 1
    rows = []
    for L in Llist:
        Lparity = +1 if L % 2 == 0 else -1
        for jK in range(basis.jKmin, 2, 2):
            Kmx = min(L, Kmax)
            for K in range(0, Kmx + 1, deltaK):
                if K == 0 and Lparity != jK:
                    continue
                Mmx = min(L, Mmax)
                for M in range(-Mmx, Mmx + 1):
                    rows.append((L, jK, K, M))
    arr = np.array(rows, dtype=int).reshape(-1, 4)
    basis.L, basis.jK, basis.K, basis.M = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    return basis


# =============================================================================
# 3j-symbol tables (jjjsymbol.m)
# =============================================================================

@functools.lru_cache(maxsize=4)
def jjjsymbol(evenLmax: int, oddLmax: int, compute_rank1: bool):
    """Tables indexed by ``L*L + (L - MK)`` (0-based), MK = L..-L."""
    Ls = sorted(list(range(0, evenLmax + 1, 2)) + list(range(1, oddLmax + 1, 2)))
    nBasis = (max(Ls) + 1) ** 2
    jjj0 = np.zeros((nBasis, nBasis))
    jjj1 = np.zeros((nBasis, nBasis)) if compute_rank1 else None
    jjj2 = np.zeros((nBasis, nBasis))
    for L1 in Ls:
        for MK1 in range(L1, -L1 - 1, -1):
            i1 = L1 * L1 + (L1 - MK1)
            for L2 in Ls:
                for MK2 in range(L2, -L2 - 1, -1):
                    i2 = L2 * L2 + (L2 - MK2)
                    if L1 == L2 or MK1 == -MK2:
                        jjj0[i1, i2] = wigner3j(L1, 0, L2, MK1, 0, MK2)
                    if compute_rank1 and abs(-MK1 - MK2) <= 1 and abs(L1 - L2) <= 1:
                        jjj1[i1, i2] = wigner3j(L1, 1, L2, MK1, -MK2 - MK1, MK2)
                    if abs(-MK1 - MK2) <= 2 and abs(L1 - L2) <= 2:
                        jjj2[i1, i2] = wigner3j(L1, 2, L2, MK1, -MK2 - MK1, MK2)
    for table in (jjj0, jjj1, jjj2):                 # shared by every call with this basis
        if table is not None:
            table.setflags(write=False)
    return jjj0, jjj1, jjj2


# =============================================================================
# Spin part: ISTO coefficients (istotensor.m, tensor_cart2sph.m, magint.m)
# =============================================================================

def istotensor(a, b):
    """EasySpin ``istotensor``: a, b are 3-vectors of numbers or of matrices."""
    ax, ay, az = a
    bx, by, bz = b
    T0 = -(1 / math.sqrt(3)) * (_mul(ax, bx) + _mul(ay, by) + _mul(az, bz))
    T1 = [
        -0.5 * ((_mul(ax, bz) - _mul(az, bx)) + 1j * (_mul(ay, bz) - _mul(az, by))),
        -(1j / math.sqrt(2)) * (_mul(ay, bx) - _mul(ax, by)),
        -0.5 * ((_mul(ax, bz) - _mul(az, bx)) - 1j * (_mul(ay, bz) - _mul(az, by))),
    ]
    T2 = [
        0.5 * ((_mul(ax, bx) - _mul(ay, by)) + 1j * (_mul(ax, by) + _mul(ay, bx))),
        -0.5 * ((_mul(ax, bz) + _mul(az, bx)) + 1j * (_mul(ay, bz) + _mul(az, by))),
        math.sqrt(2 / 3) * (_mul(az, bz) - 0.5 * (_mul(ax, bx) + _mul(ay, by))),
        0.5 * ((_mul(ax, bz) + _mul(az, bx)) - 1j * (_mul(ay, bz) + _mul(az, by))),
        0.5 * ((_mul(ax, bx) - _mul(ay, by)) - 1j * (_mul(ax, by) + _mul(ay, bx))),
    ]
    return T0, T1, T2


def _mul(a, b):
    """Product of two factors that may be scalars or sparse matrices."""
    if sp.issparse(a) and sp.issparse(b):
        return a @ b
    return a * b


def tensor_cart2sph(Tc: np.ndarray):
    """EasySpin ``tensor_cart2sph``: (T0, T1[3], T2[5]) with q = +k..-k ordering."""
    Tc = np.asarray(Tc, dtype=float)
    T1 = np.zeros(3, dtype=complex)
    T2 = np.zeros(5, dtype=complex)
    if Tc.size == 1:
        T0 = -math.sqrt(1 / 3) * 3 * float(Tc)
    elif Tc.size == 3:
        T0 = -math.sqrt(1 / 3) * (Tc[0] + Tc[1] + Tc[2])
        T2[0] = 0.5 * (Tc[0] - Tc[1]); T2[4] = T2[0]
        T2[2] = math.sqrt(2 / 3) * (Tc[2] - 0.5 * (Tc[0] + Tc[1]))
    else:
        x, y, z = 0, 1, 2
        T0 = -math.sqrt(1 / 3) * (Tc[x, x] + Tc[y, y] + Tc[z, z])
        T1[0] = -0.5 * (Tc[z, x] - Tc[x, z] + 1j * (Tc[z, y] - Tc[y, z]))
        T1[2] = -0.5 * (Tc[z, x] - Tc[x, z] - 1j * (Tc[z, y] - Tc[y, z]))
        T1[1] = -(1j / math.sqrt(2)) * (Tc[x, y] - Tc[y, x])
        T2[0] = 0.5 * ((Tc[x, x] - Tc[y, y]) + 1j * (Tc[x, y] + Tc[y, x]))
        T2[4] = 0.5 * ((Tc[x, x] - Tc[y, y]) - 1j * (Tc[x, y] + Tc[y, x]))
        T2[1] = -0.5 * ((Tc[x, z] + Tc[z, x]) + 1j * (Tc[y, z] + Tc[z, y]))
        T2[3] = +0.5 * ((Tc[x, z] + Tc[z, x]) - 1j * (Tc[y, z] + Tc[z, y]))
        T2[2] = math.sqrt(2 / 3) * (Tc[z, z] - 0.5 * (Tc[x, x] + Tc[y, y]))
    return T0, T1, T2


def _spin_ops(spins):
    """Sparse Sx, Sy, Sz for every spin in the full product space."""
    ops = []
    for i in range(len(spins)):
        ops.append([sp.csr_matrix(sop(spins, [i + 1, c]).numpy()) for c in (1, 2, 3)])
    return ops


def _frame_rotate(T: np.ndarray, angles) -> np.ndarray:
    """R_X2M T R_X2M' with R_X2M = erot(angles).' (frame X -> molecular)."""
    angles = np.asarray(angles, dtype=float)
    if not np.any(angles):
        return T
    R = erot(angles.tolist()).numpy().T
    return R @ T @ R.T


def magint(sys, spin_ops, center_field_mT: float, include_NZI: bool, explicit_field_sweep: bool):
    """EasySpin ``magint`` (general-Liouvillian branch)."""
    nEl = sys.nElectrons
    nNuc = sys.nNuclei
    S = list(sys.S)
    T0, T1, T2, F0, F1, F2, fielddep = [], [], [], [], [], [], []
    B0 = [0.0, 0.0, 1.0] if explicit_field_sweep else [0.0, 0.0, center_field_mT / 1e3]

    def add(a, b, Tc, isfd):
        t0, t1, t2 = istotensor(a, b)
        f0, f1, f2 = tensor_cart2sph(Tc)
        T0.append(t0); T1.append(t1); T2.append(t2)
        F0.append(f0); F1.append(f1); F2.append(f2); fielddep.append(isfd)

    g_all = sys.g.numpy()
    for e in range(nEl):
        g = g_all[3 * e:3 * e + 3, :] if sys.fullg else np.diag(g_all[e, :])
        if not sys.fullg and sys.gFrame is not None:
            g = _frame_rotate(g, sys.gFrame[e].numpy())
        add(B0, spin_ops[e], g * BMAGN / PLANCK, True)
    if nNuc > 0:
        A_all = sys.A.numpy()
        for e in range(nEl):
            for n in range(nNuc):
                if sys.fullA:
                    A_ = A_all[3 * n:3 * n + 3, 3 * e:3 * e + 3] * 1e6
                else:
                    A_ = np.diag(A_all[n, 3 * e:3 * e + 3]) * 1e6
                    if sys.AFrame is not None:
                        A_ = _frame_rotate(A_, sys.AFrame[n, 3 * e:3 * e + 3].numpy())
                add(spin_ops[e], spin_ops[nEl + n], A_, False)
    if any(s > 0.5 for s in S) and sys.D is not None:
        D_all = sys.D.numpy()
        for e in range(nEl):
            if S[e] < 1:
                continue
            D_ = D_all[3 * e:3 * e + 3, :] if sys.fullD else np.diag(D_all[e, :])
            D_ = D_ * 1e6
            if not sys.fullD and sys.DFrame is not None:
                D_ = _frame_rotate(D_, sys.DFrame[e].numpy())
            add(spin_ops[e], spin_ops[e], D_, False)
    if nEl > 1 and sys.ee is not None:
        ee = sys.ee.numpy()
        c = 0
        for e1 in range(nEl):
            for e2 in range(e1 + 1, nEl):
                J_ = ee[3 * c:3 * c + 3, :] if sys.fullee else np.diag(ee[c, :])
                if not sys.fullee and sys.eeFrame is not None:
                    J_ = _frame_rotate(J_, sys.eeFrame[c].numpy())
                add(spin_ops[e1], spin_ops[e2], J_ * 1e6, False)
                c += 1
    if include_NZI:
        gn = np.asarray(sys.gn, dtype=float)
        gnscale = np.asarray(sys.gnscale, dtype=float).reshape(-1)
        for n in range(nNuc):
            add(B0, spin_ops[nEl + n], np.array(-gn[n] * gnscale[n] * NMAGN / PLANCK), True)
    F0 = np.array(F0, dtype=complex); F1 = np.array(F1, dtype=complex).reshape(-1, 3); F2 = np.array(F2, dtype=complex).reshape(-1, 5)
    symmetry = {
        'nobetatilts': bool(np.allclose(F2[:, [1, 3]], 0)),
        'tensorsCollinear': bool(np.all(np.isreal(F2))) and bool(np.allclose(F2.imag, 0)),
        'axialSystem': bool(np.allclose(F2[:, 0], 0)),
    }
    return {'T0': T0, 'T1': T1, 'T2': T2}, {'F0': F0, 'F1': F1, 'F2': F2}, symmetry, np.array(fielddep, dtype=bool)


# =============================================================================
# Rotational basis operators (rbos.m) and Hilbert -> Liouville (hil2liouv.m)
# =============================================================================

def hil2liouv(H):
    """kron(I, H) - kron(H.', I)  (MATLAB column-major vec convention)."""
    n = H.shape[0]
    if H.nnz == 0:
        return sp.csr_matrix((n * n, n * n), dtype=complex)
    I = sp.identity(n, format='csr')
    return (sp.kron(I, H, format='csr') - sp.kron(H.T, I, format='csr')).tocsr()


# orientations from which chili builds _OrientedLiouvillian pieces (B7)
_ORIENTED_PIECES_MIN = 8


def rbos(T, F, angles, fielddep):
    """EasySpin ``rbos``: (Q0B, Q1B, Q2B, Q0G, Q1G, Q2G) in Liouville space.

    ``B`` = field-dependent terms, ``G`` = field-independent terms.
    """
    D1 = wignerd(1, angles[0], angles[1], angles[2])
    D2 = wignerd(2, angles[0], angles[1], angles[2])
    F0, F1, F2 = F['F0'], F['F1'], F['F2']
    n = T['T0'][0].shape[0]
    Z = sp.csr_matrix((n, n), dtype=complex)
    nTerms = F0.size
    Q0B, Q0G = Z.copy(), Z.copy()
    for t in range(nTerms):
        if fielddep[t]:
            Q0B = Q0B + np.conj(F0[t]) * T['T0'][t]
        else:
            Q0G = Q0G + np.conj(F0[t]) * T['T0'][t]
    have1 = bool(np.any(F1))
    Q1B = Q1G = None
    if have1:
        Q1B = [[Z.copy() for _ in range(3)] for _ in range(3)]
        Q1G = [[Z.copy() for _ in range(3)] for _ in range(3)]
        for mp in range(3):
            for mq in range(3):
                for m in range(3):
                    for t in range(nTerms):
                        term = D1[m, mp] * (-1) * np.conj(F1[t, mq]) * T['T1'][t][m]
                        if fielddep[t]:
                            Q1B[mp][mq] = Q1B[mp][mq] + term
                        else:
                            Q1G[mp][mq] = Q1G[mp][mq] + term
    Q2B = [[Z.copy() for _ in range(5)] for _ in range(5)]
    Q2G = [[Z.copy() for _ in range(5)] for _ in range(5)]
    for mp in range(5):
        for mq in range(5):
            for m in range(5):
                for t in range(nTerms):
                    if F2[t, mq] == 0:
                        continue
                    term = D2[m, mp] * np.conj(F2[t, mq]) * T['T2'][t][m]
                    if fielddep[t]:
                        Q2B[mp][mq] = Q2B[mp][mq] + term
                    else:
                        Q2G[mp][mq] = Q2G[mp][mq] + term
    conv = lambda M: hil2liouv(sp.csr_matrix(M))
    Q0B, Q0G = conv(Q0B), conv(Q0G)
    if have1:
        Q1B = [[conv(Q1B[i][j]) for j in range(3)] for i in range(3)]
        Q1G = [[conv(Q1G[i][j]) for j in range(3)] for i in range(3)]
    Q2B = [[conv(Q2B[i][j]) for j in range(5)] for i in range(5)]
    Q2G = [[conv(Q2G[i][j]) for j in range(5)] for i in range(5)]
    return Q0B, Q1B, Q2B, Q0G, Q1G, Q2G


# =============================================================================
# Liouville Hamiltonian in the LjKKM basis (liouvhamiltonian.m)
# =============================================================================

def _liouvhamiltonian_loop(basis: Basis, Q0, Q1, Q2, jjj0, jjj1, jjj2):
    """Reference port of ``liouvhamiltonian.m`` (Python loops over basis pairs)."""
    L, M, K, jK = basis.L, basis.M, basis.K, basis.jK
    nSpin = Q0.shape[0]
    nOri = L.size
    nTot = nOri * nSpin
    rows, cols, vals = [], [], []

    # --- rank 0 ---
    Q0c = Q0.tocoo()
    r0, c0, v0 = Q0c.row, Q0c.col, Q0c.data
    for ib in range(nOri):
        L_, M_, K_ = int(L[ib]), int(M[ib]), int(K[ib])
        idx0 = ib * nSpin
        jjjM = jjj0[L_ * L_ + L_ + M_, L_ * L_ + L_ - M_]
        jjjK = jjj0[L_ * L_ + L_ + K_, L_ * L_ + L_ - K_]
        f = (-1) ** (K_ - M_) * (2 * L_ + 1) * jjjM * jjjK
        rows.append(idx0 + r0); cols.append(idx0 + c0); vals.append(f * v0)
    H0 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nTot, nTot))

    # --- rank 1 ---
    H1 = sp.csr_matrix((nTot, nTot), dtype=complex)
    if Q1 is not None:
        rows, cols, vals = [], [], []
        for ib in range(nOri):
            L1, M1, K1, jK1 = int(L[ib]), int(M[ib]), int(K[ib]), int(jK[ib])
            idx1 = ib * nSpin
            K1zero = K1 == 0
            for jb in range(nOri):
                L2 = int(L[jb])
                if abs(L1 - L2) > 1:
                    continue
                M2 = int(M[jb])
                if abs(M1 - M2) > 1:
                    continue
                K2 = int(K[jb])
                if abs(K1 - K2) > 1:
                    continue
                jK2 = int(jK[jb])
                idx2 = jb * nSpin
                NL = math.sqrt((2 * L1 + 1) * (2 * L2 + 1))
                jjjM = jjj1[L1 * L1 + L1 - M1, L2 * L2 + L2 - M2]
                jjjKa = jjj1[L1 * L1 + L1 - K1, L2 * L2 + L2 - K2]
                K2zero = K2 == 0
                idxM = 1 - (M1 - M2)
                idxKa = 1 - (K1 - K2)
                idxKb = 1 - (-K1 + K2)
                pref = (1 / (2 * math.sqrt((1 + K1zero) * (1 + K2zero)))) * np.conj(np.sqrt(complex(jK1))) * np.sqrt(complex(jK2)) * NL * jjjM
                block = pref * jjjKa * ((-1) ** (K1 - M1) * Q1[idxM][idxKa] + jK1 * jK2 * (-1) ** (K2 - M1) * Q1[idxM][idxKb])
                if K1 + K2 <= 1:
                    jjjKb = jjj1[L1 * L1 + L1 - K1, L2 * L2 + L2 + K2]
                    idxKc = 1 - (-K1 - K2)
                    idxKd = 1 - (K1 + K2)
                    block = block + pref * jjjKb * (jK1 * (-1) ** (L2 - M1) * Q1[idxM][idxKc] + jK2 * (-1) ** (L2 + K1 + K2 - M1) * Q1[idxM][idxKd])
                bc = block.tocoo()
                rows.append(bc.row + idx1); cols.append(bc.col + idx2); vals.append(bc.data)
        if rows:
            H1 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nTot, nTot))
            H1 = H1 + sp.triu(H1, 1).T

    # --- rank 2 ---
    rows, cols, vals = [], [], []
    for ib in range(nOri):
        L1, M1, K1, jK1 = int(L[ib]), int(M[ib]), int(K[ib]), int(jK[ib])
        idx1 = ib * nSpin
        K1zero = K1 == 0
        for jb in range(ib, nOri):
            L2 = int(L[jb])
            if abs(L1 - L2) > 2:
                break
            M2 = int(M[jb])
            if abs(M1 - M2) > 2:
                continue
            K2 = int(K[jb])
            if abs(K1 - K2) > 2:
                continue
            jK2 = int(jK[jb])
            idx2 = jb * nSpin
            NL = math.sqrt((2 * L1 + 1) * (2 * L2 + 1))
            jjjM = jjj2[L1 * L1 + L1 - M1, L2 * L2 + L2 + M2]
            jjjKa = jjj2[L1 * L1 + L1 - K1, L2 * L2 + L2 + K2]
            K2zero = K2 == 0
            idxM = 2 - (M1 - M2)
            idxKa = 2 - (K1 - K2)
            idxKb = 2 - (-K1 + K2)
            pref = (1 / (2 * math.sqrt((1 + K1zero) * (1 + K2zero)))) * np.conj(np.sqrt(complex(jK1))) * np.sqrt(complex(jK2)) * NL * jjjM
            block = pref * jjjKa * ((-1) ** (K1 - M1) * Q2[idxM][idxKa] + jK1 * jK2 * (-1) ** (K2 - M1) * Q2[idxM][idxKb])
            if K1 + K2 <= 2:
                jjjKb = jjj2[L1 * L1 + L1 - K1, L2 * L2 + L2 - K2]
                idxKc = 2 - (-K1 - K2)
                idxKd = 2 - (K1 + K2)
                block = block + pref * jjjKb * (jK1 * (-1) ** (L2 - M1) * Q2[idxM][idxKc] + jK2 * (-1) ** (L2 + K1 + K2 - M1) * Q2[idxM][idxKd])
            bc = block.tocoo()
            rows.append(bc.row + idx1); cols.append(bc.col + idx2); vals.append(bc.data)
    H2 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nTot, nTot))
    H2 = sp.triu(H2)
    H2 = H2 + sp.triu(H2, 1).T
    return (H0 + H1 + H2).tocsr()


def _sign(n: np.ndarray) -> np.ndarray:
    """(-1)**n for integer arrays."""
    return np.where(np.asarray(n) % 2 == 0, 1.0, -1.0)


def _pairs_within(L, M, K, dmax: int, upper: bool, chunk: int = 512):
    """Index pairs (ib, jb) with |ΔL|, |ΔM|, |ΔK| ≤ dmax; ``upper`` restricts to jb ≥ ib.

    Vectorised in row chunks; the basis is L-ordered, so the loop version's
    ``break`` on |ΔL| > dmax (rank 2) selects exactly the same pairs.
    """
    n = L.size
    ibs, jbs = [], []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ok = (np.abs(L[s:e, None] - L[None, :]) <= dmax)
        ok &= (np.abs(M[s:e, None] - M[None, :]) <= dmax)
        ok &= (np.abs(K[s:e, None] - K[None, :]) <= dmax)
        if upper:
            ok &= (np.arange(s, e)[:, None] <= np.arange(n)[None, :])
        i, j = np.nonzero(ok)
        ibs.append(i + s); jbs.append(j)
    return np.concatenate(ibs), np.concatenate(jbs)


def _kron_blocks(nOri, nSpin, ib, jb, idxM, idxK, coef, Q):
    """Σ_{m,k} kron(C_mk, Q[m][k]) with C_mk[ib, jb] = Σ coef over the entries tagged (m, k)."""
    nTot = nOri * nSpin
    H = sp.csr_matrix((nTot, nTot), dtype=complex)
    nb = len(Q)
    tag = idxM * nb + idxK
    for m in range(nb):
        for k in range(nb):
            blk = Q[m][k]
            if blk is None or (hasattr(blk, 'nnz') and blk.nnz == 0):
                continue
            sel = tag == m * nb + k
            if not sel.any():
                continue
            C = sp.csr_matrix((coef[sel], (ib[sel], jb[sel])), shape=(nOri, nOri))
            H = H + sp.kron(C, sp.csr_matrix(blk), format='csr')
    return H


def liouvhamiltonian(basis: Basis, Q0, Q1, Q2, jjj0, jjj1, jjj2):
    """EasySpin ``liouvhamiltonian.m`` — vectorised over basis-function pairs.

    Every (ib, jb) pair contributes ``coef × Q[idxM][idxK]`` blocks; the
    Hamiltonian is assembled as Σ kron(C_mk, Q[m][k]) over the 5×5 (rank 2)
    and 3×3 (rank 1) block types, which reproduces
    :func:`_liouvhamiltonian_loop` entry by entry (PERF_PLAN §2.5).
    """
    L = np.asarray(basis.L, dtype=int); M = np.asarray(basis.M, dtype=int)
    K = np.asarray(basis.K, dtype=int); jK = np.asarray(basis.jK, dtype=int)
    nOri = L.size
    if nOri > 1 and np.any(np.diff(L) < 0):
        return _liouvhamiltonian_loop(basis, Q0, Q1, Q2, jjj0, jjj1, jjj2)
    nSpin = Q0.shape[0]
    nTot = nOri * nSpin
    iL = L * L + L
    sq_jK = np.sqrt(jK.astype(complex))

    # --- rank 0 ---
    f0 = _sign(K - M) * (2 * L + 1) * jjj0[iL + M, iL - M] * jjj0[iL + K, iL - K]
    H0 = sp.kron(sp.diags(f0, 0, format='csr'), sp.csr_matrix(Q0), format='csr')

    # --- rank 1 ---
    H1 = sp.csr_matrix((nTot, nTot), dtype=complex)
    if Q1 is not None:
        ib, jb = _pairs_within(L, M, K, 1, upper=False)
        if ib.size:
            L1, M1, K1, jK1 = L[ib], M[ib], K[ib], jK[ib]
            L2, M2, K2, jK2 = L[jb], M[jb], K[jb], jK[jb]
            i1, i2 = iL[ib], iL[jb]
            NL = np.sqrt((2 * L1 + 1) * (2 * L2 + 1))
            jjjM = jjj1[i1 - M1, i2 - M2]
            jjjKa = jjj1[i1 - K1, i2 - K2]
            pref = (1 / (2 * np.sqrt((1 + (K1 == 0)) * (1 + (K2 == 0))))) * np.conj(sq_jK[ib]) * sq_jK[jb] * NL * jjjM
            idxM = 1 - (M1 - M2)
            ibs = [ib, ib]; jbs = [jb, jb]; ms = [idxM, idxM]
            ks = [1 - (K1 - K2), 1 - (-K1 + K2)]
            cs = [pref * jjjKa * _sign(K1 - M1), pref * jjjKa * jK1 * jK2 * _sign(K2 - M1)]
            c = K1 + K2 <= 1
            if c.any():
                jjjKb = jjj1[i1[c] - K1[c], i2[c] + K2[c]]
                ibs += [ib[c], ib[c]]; jbs += [jb[c], jb[c]]; ms += [idxM[c], idxM[c]]
                ks += [1 - (-K1[c] - K2[c]), 1 - (K1[c] + K2[c])]
                cs += [pref[c] * jjjKb * jK1[c] * _sign(L2[c] - M1[c]),
                       pref[c] * jjjKb * jK2[c] * _sign(L2[c] + K1[c] + K2[c] - M1[c])]
            H1 = _kron_blocks(nOri, nSpin, np.concatenate(ibs), np.concatenate(jbs), np.concatenate(ms),
                              np.concatenate(ks), np.concatenate(cs), Q1)
            H1 = H1 + sp.triu(H1, 1).T

    # --- rank 2 ---
    ib, jb = _pairs_within(L, M, K, 2, upper=True)
    H2 = sp.csr_matrix((nTot, nTot), dtype=complex)
    if ib.size:
        L1, M1, K1, jK1 = L[ib], M[ib], K[ib], jK[ib]
        L2, M2, K2, jK2 = L[jb], M[jb], K[jb], jK[jb]
        i1, i2 = iL[ib], iL[jb]
        NL = np.sqrt((2 * L1 + 1) * (2 * L2 + 1))
        jjjM = jjj2[i1 - M1, i2 + M2]
        jjjKa = jjj2[i1 - K1, i2 + K2]
        pref = (1 / (2 * np.sqrt((1 + (K1 == 0)) * (1 + (K2 == 0))))) * np.conj(sq_jK[ib]) * sq_jK[jb] * NL * jjjM
        idxM = 2 - (M1 - M2)
        ibs = [ib, ib]; jbs = [jb, jb]; ms = [idxM, idxM]
        ks = [2 - (K1 - K2), 2 - (-K1 + K2)]
        cs = [pref * jjjKa * _sign(K1 - M1), pref * jjjKa * jK1 * jK2 * _sign(K2 - M1)]
        c = K1 + K2 <= 2
        if c.any():
            jjjKb = jjj2[i1[c] - K1[c], i2[c] - K2[c]]
            ibs += [ib[c], ib[c]]; jbs += [jb[c], jb[c]]; ms += [idxM[c], idxM[c]]
            ks += [2 - (-K1[c] - K2[c]), 2 - (K1[c] + K2[c])]
            cs += [pref[c] * jjjKb * jK1[c] * _sign(L2[c] - M1[c]),
                   pref[c] * jjjKb * jK2[c] * _sign(L2[c] + K1[c] + K2[c] - M1[c])]
        H2 = _kron_blocks(nOri, nSpin, np.concatenate(ibs), np.concatenate(jbs), np.concatenate(ms),
                          np.concatenate(ks), np.concatenate(cs), Q2)
        H2 = sp.triu(H2)
        H2 = H2 + sp.triu(H2, 1).T
    return (H0 + H1 + H2).tocsr()


class _OrientedLiouvillian:
    """B7: the orientation-dependent Liouville Hamiltonian as a weighted sum of fixed pieces.

    ``rbos`` gives Q1[mp][mq] = Σ_m D1[m, mp]·S1[m][mq] and Q2[mp][mq] = Σ_m D2[m, mp]·S2[m][mq]
    with orientation-independent S (Q0 does not depend on the orientation), and
    ``liouvhamiltonian`` is linear in (Q0, Q1, Q2).  So
        H(angles) = H0 + Σ_{m,mp} D1[m, mp]·H1_{m,mp} + Σ_{m,mp} D2[m, mp]·H2_{m,mp},
    with up to 1 + 9 + 25 pieces built once (``keep`` applied).  Every orientation is then
    one weighted sum on the union sparsity pattern instead of 50 Hilbert-to-Liouville
    conversions and 25 Kronecker products.  Same matrix up to roundoff (summation order).
    ``part``: 'B' field-dependent terms, 'G' the others, None all.
    """

    def __init__(self, basis, T, F, fielddep, jjj, keep, part=None):
        jjj0, jjj1, jjj2 = jjj
        F0, F1, F2 = F['F0'], F['F1'], F['F2']
        n = T['T0'][0].shape[0]
        terms = [t for t in range(F0.size)
                 if part is None or (bool(fielddep[t]) == (part == 'B'))]
        Zh = sp.csr_matrix((n, n), dtype=complex)
        conv = lambda M: hil2liouv(sp.csr_matrix(M))
        Q0 = Zh.copy()
        for t in terms:
            Q0 = Q0 + np.conj(F0[t]) * T['T0'][t]
        nL = n * n
        ZL = sp.csr_matrix((nL, nL), dtype=complex)
        Z2 = [[ZL] * 5 for _ in range(5)]
        pieces, tags = [], []
        H0 = liouvhamiltonian(basis, conv(Q0), None, Z2, jjj0, jjj1, jjj2)
        pieces.append(H0); tags.append((0, 0, 0))
        if bool(np.any(F1)):
            for m in range(3):
                S = []
                for mq in range(3):
                    acc = Zh.copy()
                    for t in terms:
                        acc = acc + (-1) * np.conj(F1[t, mq]) * T['T1'][t][m]
                    S.append(conv(acc))
                if all(x.nnz == 0 for x in S):
                    continue
                for mp in range(3):
                    Q1 = [[S[mq] if r == mp else ZL for mq in range(3)] for r in range(3)]
                    pieces.append(liouvhamiltonian(basis, ZL, Q1, Z2, jjj0, jjj1, jjj2)); tags.append((1, m, mp))
        for m in range(5):
            S = []
            for mq in range(5):
                acc = Zh.copy()
                for t in terms:
                    if F2[t, mq] != 0:
                        acc = acc + np.conj(F2[t, mq]) * T['T2'][t][m]
                S.append(conv(acc))
            if all(x.nnz == 0 for x in S):
                continue
            for mp in range(5):
                Q2 = [[S[mq] if r == mp else ZL for mq in range(5)] for r in range(5)]
                pieces.append(liouvhamiltonian(basis, ZL, None, Q2, jjj0, jjj1, jjj2)); tags.append((2, m, mp))
        rows, cols, data, pid = [], [], [], []
        for i, P in enumerate(pieces):
            P = P[keep][:, keep].tocoo()
            rows.append(P.row); cols.append(P.col); data.append(P.data)
            pid.append(np.full(P.nnz, i, dtype=np.int64))
        self.n = int(np.count_nonzero(keep))
        r = np.concatenate(rows).astype(np.int64); c = np.concatenate(cols).astype(np.int64)
        key = r * self.n + c
        uniq, self._inv = np.unique(key, return_inverse=True)
        self._data = np.concatenate(data)
        self._pid = np.concatenate(pid)
        self._indices = (uniq % self.n).astype(np.int32)
        self._indptr = np.searchsorted(uniq // self.n, np.arange(self.n + 1)).astype(np.int32)
        self._nu = uniq.size
        self._tags = tags

    def __call__(self, angles):
        D1 = wignerd(1, angles[0], angles[1], angles[2])
        D2 = wignerd(2, angles[0], angles[1], angles[2])
        w = np.array([1.0 if r == 0 else (D1[m, mp] if r == 1 else D2[m, mp]) for r, m, mp in self._tags],
                     dtype=complex)
        v = self._data * w[self._pid]
        vals = (np.bincount(self._inv, weights=v.real, minlength=self._nu)
                + 1j * np.bincount(self._inv, weights=v.imag, minlength=self._nu))
        return sp.csr_matrix((vals, self._indices, self._indptr), shape=(self.n, self.n))


# =============================================================================
# Diffusion superoperator (diffsuperop.m) and potential expansion (chili_xlmk.m)
# =============================================================================

def chili_xlmk(potential: dict, R):
    """X^L_{MK} coefficients of the potential-dependent part of the diffusion operator."""
    lam = np.asarray(potential['lambda'], dtype=complex).reshape(-1)
    Lp = np.asarray(potential['L'], dtype=int).reshape(-1)
    Mp = np.asarray(potential['M'], dtype=int).reshape(-1)
    Kp = np.asarray(potential['K'], dtype=int).reshape(-1)
    if lam.size == 0 or np.all(lam == 0):
        return []
    keep = lam != 0
    lam, Lp, Mp, Kp = lam[keep], Lp[keep], Mp[keep], Kp[keep]
    idx = (Mp != 0) | (Kp != 0)
    lam = np.concatenate([lam, np.conj(lam[idx]) * (-1.0) ** (Kp[idx] - Mp[idx])])
    Lp = np.concatenate([Lp, Lp[idx]]); Mp = np.concatenate([Mp, -Mp[idx]]); Kp = np.concatenate([Kp, -Kp[idx]])
    nP = lam.size
    maxLpot = int(Lp.max())
    allMzero = bool(np.all(Mp == 0))
    lam_ = [np.zeros((2 * L + 1, 2 * L + 1), dtype=complex) for L in range(maxLpot + 1)]
    for p in range(nP):
        lam_[Lp[p]][Mp[p] + Lp[p], Kp[p] + Lp[p]] = lam[p]

    def lamf(L, M, K):
        return lam_[L][M + L, K + L]

    R = np.asarray(R, dtype=float).reshape(-1)
    if R.size == 1:
        R = np.repeat(R, 3)
    Rz = R[2]; Rp = (R[0] + R[1]) / 2; Rd = (R[0] - R[1]) / 4
    maxLx = 2 * maxLpot
    X = [np.zeros((2 * L + 1, 2 * L + 1), dtype=complex) for L in range(maxLx + 1)]
    cm = lambda L, K: math.sqrt(max(L * (L + 1) - K * (K - 1), 0.0))
    cp = lambda L, K: math.sqrt(max(L * (L + 1) - K * (K + 1), 0.0))
    for L in range(maxLx + 1):
        Mrange = [0] if allMzero else range(-L, L + 1)
        for M in Mrange:
            for K in range(-L, L + 1):
                A = 0.0
                if L <= maxLpot:
                    if Rd != 0:
                        if K + 2 <= L:
                            A += Rd * cm(L, K + 1) * cm(L, K + 2) * lamf(L, M, K + 2)
                        if K - 2 >= -L:
                            A += Rd * cp(L, K - 1) * cp(L, K - 2) * lamf(L, M, K - 2)
                    A += lamf(L, M, K) * (Rp * (L * (L + 1) - K * K) + Rz * K * K)
                B = 0.0
                for p1 in range(nP):
                    lam1 = lam[p1]
                    if lam1 == 0:
                        continue
                    L1, M1, K1 = int(Lp[p1]), int(Mp[p1]), int(Kp[p1])
                    for p2 in range(nP):
                        lam2 = lam[p2]
                        if lam2 == 0:
                            continue
                        L2, M2, K2 = int(Lp[p2]), int(Mp[p2]), int(Kp[p2])
                        if M1 - M + M2 != 0:
                            continue
                        if abs(L1 - L2) > L or L > L1 + L2:
                            continue
                        if M1 == 0 and M2 == 0 and M == 0 and (L1 + L2 + L) % 2:
                            continue
                        B_ = 0.0
                        if Rd != 0:
                            if K1 - K + K2 + 2 == 0 and abs(K1 + 1) <= L1 and abs(K2 + 1) <= L2:
                                cpp = cp(L1, K1) * cp(L2, K2)
                                if cpp != 0:
                                    B_ += Rd * cpp * wigner3j(L1, L, L2, K1 + 1, -K, K2 + 1)
                            if K1 - K + K2 - 2 == 0 and abs(K1 - 1) <= L1 and abs(K2 - 1) <= L2:
                                cmm = cm(L1, K1) * cm(L2, K2)
                                if cmm != 0:
                                    B_ += Rd * cmm * wigner3j(L1, L, L2, K1 - 1, -K, K2 - 1)
                        if K1 - K + K2 == 0:
                            if Rz != 0 and K1 != 0 and K2 != 0:
                                B_ += Rz * K1 * K2 * wigner3j(L1, L, L2, K1, -K, K2)
                            if Rp != 0 and abs(K1 + 1) <= L1 and abs(K2 - 1) <= L2:
                                cpm = cp(L1, K1) * cm(L2, K2)
                                if cpm != 0:
                                    B_ += Rp * cpm * wigner3j(L1, L, L2, K1 + 1, -K, K2 - 1)
                        if B_ == 0:
                            continue
                        B += lam1 * lam2 * wigner3j(L1, L, L2, M1, -M, M2) * B_
                X[L][M + L, K + L] = -0.5 * A - (2 * L + 1) / 4 * (-1.0) ** (K - M) * B
    return X


def diffsuperop(basis: Basis, R, XLMK, potential: Optional[dict]):
    """EasySpin ``diffsuperop`` (K-symmetrized LjKKM basis)."""
    L, M, K, jK = basis.L, basis.M, basis.K, basis.jK
    n = L.size
    R = np.asarray(R, dtype=float).reshape(-1)
    if R.size == 1:
        R = np.repeat(R, 3)
    Rz = R[2]; Rp = (R[0] + R[1]) / 2; Rd = (R[0] - R[1]) / 4
    include_pot = XLMK is not None and len(XLMK) > 0
    if not include_pot and Rd == 0:
        diag = Rp * (L * (L + 1) - K ** 2) + Rz * K ** 2
        return sp.diags(diag.astype(float), 0, format='csr')
    Np = lambda L_, K_: math.sqrt(max((L_ * (L_ + 1) - K_ * (K_ + 1)) * (L_ * (L_ + 1) - (K_ + 1) * (K_ + 2)), 0.0))
    Nm = lambda L_, K_: math.sqrt(max((L_ * (L_ + 1) - K_ * (K_ - 1)) * (L_ * (L_ + 1) - (K_ - 1) * (K_ - 2)), 0.0))
    rows, cols, vals = [], [], []
    for b1 in range(n):
        L1, M1, K1, jK1 = int(L[b1]), int(M[b1]), int(K[b1]), int(jK[b1])
        for b2 in range(b1, n):
            if int(L[b2]) != L1 or int(M[b2]) != M1 or int(jK[b2]) != jK1:
                continue
            K2 = int(K[b2])
            if K1 != K2 and K1 != K2 + 2 and K1 != K2 - 2:
                continue
            val = Rp * L1 * (L1 + 1) + (Rz - Rp) * K2 * K2 if K1 == K2 else 0.0
            val2 = Np(L1, K2) * (K1 == K2 + 2) + Nm(L1, K2) * ((K1 == K2 - 2) + jK1 * (-1) ** (L1 + K1) * (-K1 == K2 - 2))
            val += Rd * val2 / math.sqrt((1 + (K1 == 0)) * (1 + (K2 == 0)))
            if val == 0:
                continue
            rows.append(b1); cols.append(b2); vals.append(val)
            if b1 != b2:
                rows.append(b2); cols.append(b1); vals.append(np.conj(val))
    Gamma = sp.csr_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(n, n))
    if not include_pot:
        return Gamma
    Lxmax = len(XLMK) - 1
    allMzero = bool(np.all(np.asarray(potential['M']) == 0))
    X = lambda L_, M_, K_: XLMK[L_][M_ + L_, K_ + L_]
    rows, cols, vals = [], [], []
    for b1 in range(n):
        L1, M1, K1, jK1 = int(L[b1]), int(M[b1]), int(K[b1]), int(jK[b1])
        for b2 in range(b1, n):
            L2, M2, K2, jK2 = int(L[b2]), int(M[b2]), int(K[b2]), int(jK[b2])
            if allMzero and M1 != M2:
                continue
            val = 0.0
            for Lx in range(abs(L1 - L2), min(Lxmax, L1 + L2) + 1):
                if abs(M1 - M2) > Lx:
                    continue
                v = 0.0
                if abs(K1 - K2) <= Lx:
                    X1 = X(Lx, M1 - M2, K1 - K2) + X(Lx, M1 - M2, -K1 + K2) * jK1 * jK2 * (-1) ** (Lx + K1 + K2)
                    if X1 != 0:
                        v += X1 * wigner3j(L1, Lx, L2, -K1, K1 - K2, K2)
                if abs(K1 + K2) <= Lx:
                    X2 = X(Lx, M1 - M2, -K1 - K2) * jK1 * (-1) ** (K1 + Lx + L2) + X(Lx, M1 - M2, K1 + K2) * jK2 * (-1) ** (L2 + K2)
                    if X2 != 0:
                        v += X2 * wigner3j(L1, Lx, L2, -K1, K1 + K2, -K2)
                if v == 0:
                    continue
                val += wigner3j(L1, Lx, L2, -M1, M1 - M2, M2) * v
            if val == 0:
                continue
            prefjK = np.conj(np.sqrt(complex(jK1))) * np.sqrt(complex(jK2)) / 2 / math.sqrt((1 + (K1 == 0)) * (1 + (K2 == 0)))
            prefL = math.sqrt((2 * L1 + 1) * (2 * L2 + 1))
            val = (-1) ** (K1 - M1) * prefL * prefjK * val
            rows.append(b1); cols.append(b2); vals.append(val)
            if b1 != b2:
                rows.append(b2); cols.append(b1); vals.append(np.conj(val))
    return (Gamma + sp.csr_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(n, n))).tocsr()


# =============================================================================
# Equilibrium population vector (chili_eqpopvec.m)
# =============================================================================

def chili_eqpopvec(basis: Basis, potential: Optional[dict], use_selection_rules=True, tol=None):
    from scipy import integrate
    tol = tol or [1e-6, 1e-4, 1e-4]
    thr, abstol, reltol = tol
    L, M, K, jK = basis.L, basis.M, basis.K, basis.jK
    n = L.size
    if potential is None or np.asarray(potential['lambda']).size == 0 or not np.any(np.asarray(potential['lambda'])):
        idx0 = np.where((L == 0) & (M == 0) & (K == 0))[0]
        if idx0.size != 1:
            raise ValueError("Exactly one orientational basis function with L=M=K=0 is allowed.")
        v = np.zeros(n); v[idx0[0]] = 1.0
        return v
    Lp = np.asarray(potential['L'], dtype=int); Mp = np.asarray(potential['M'], dtype=int)
    Kp = np.asarray(potential['K'], dtype=int); lam = np.asarray(potential['lambda'], dtype=complex)
    keep = (lam != 0) & ~((Lp == 0) & (Mp == 0) & (Kp == 0))
    Lp, Mp, Kp, lam = Lp[keep], Mp[keep], Kp[keep], lam[keep]

    def U(a, b, c):
        u = 0.0
        for p in range(lam.size):
            if Kp[p] == 0 and Mp[p] == 0:
                u = u - wignerd([Lp[p], Mp[p], Kp[p]], b) * lam[p].real
            else:
                u = u - 2 * (wignerd([Lp[p], Mp[p], Kp[p]], a, b, c) * lam[p]).real
        return u

    zeroMp, zeroKp = bool(np.all(Mp == 0)), bool(np.all(Kp == 0))
    evenLp = bool(np.all(Lp % 2 == 0)); evenMp = bool(np.all(Mp % 2 == 0)); evenKp = bool(np.all(Kp % 2 == 0))
    q1 = lambda f: integrate.quad(f, 0, math.pi, epsabs=abstol, epsrel=reltol, limit=200)[0]
    q_bc = lambda f: integrate.dblquad(lambda c, b: f(b, c), 0, math.pi, 0, 2 * math.pi, epsabs=abstol, epsrel=reltol)[0]
    q_ab = lambda f: integrate.dblquad(lambda b, a: f(a, b), 0, 2 * math.pi, 0, math.pi, epsabs=abstol, epsrel=reltol)[0]
    q_abc = lambda f: integrate.tplquad(lambda c, b, a: f(a, b, c), 0, 2 * math.pi, 0, math.pi, 0, 2 * math.pi, epsabs=abstol, epsrel=reltol)[0]
    if zeroMp and zeroKp:
        Z = (2 * math.pi) ** 2 * q1(lambda b: math.exp(-U(0, b, 0)) * math.sin(b))
    elif zeroMp:
        Z = 2 * math.pi * q_bc(lambda b, c: math.exp(-U(0, b, c)) * math.sin(b))
    elif zeroKp:
        Z = 2 * math.pi * q_ab(lambda a, b: math.exp(-U(a, b, 0)) * math.sin(b))
    else:
        Z = q_abc(lambda a, b, c: math.exp(-U(a, b, c)) * math.sin(b))
    sqrtZ = math.sqrt(Z)
    out = np.zeros(n, dtype=complex)
    for b_ in range(n):
        L_, M_, K_, jK_ = int(L[b_]), int(M[b_]), int(K[b_]), int(jK[b_])
        if use_selection_rules:
            if zeroMp:
                if M_ != 0 or (evenLp and L_ % 2) or (evenKp and K_ % 2) or jK_ != 1:
                    continue
                if zeroKp:
                    if K_ != 0:
                        continue
                    Int = (2 * math.pi) ** 2 * q1(lambda b: wignerd([L_, 0, 0], b) * math.exp(-U(0, b, 0) / 2) / sqrtZ * math.sin(b))
                else:
                    Int = 2 * math.pi * q_bc(lambda b, c: math.cos(K_ * c) * wignerd([L_, 0, K_], b) * math.exp(-U(0, b, c) / 2) / sqrtZ * math.sin(b))
            elif zeroKp:
                if K_ != 0 or (evenLp and L_ % 2) or (evenMp and M_ % 2):
                    continue
                Int = 2 * math.pi * q_ab(lambda a, b: math.cos(M_ * a) * wignerd([L_, M_, 0], b) * math.exp(-U(a, b, 0) / 2) / sqrtZ * math.sin(b))
            else:
                Int = _complex_tplquad(lambda a, b, c: np.conj(wignerd([L_, M_, K_], a, b, c)) * math.exp(-U(a, b, c) / 2) / sqrtZ * math.sin(b), abstol, reltol)
        else:
            Int = _complex_tplquad(lambda a, b, c: np.conj(wignerd([L_, M_, K_], a, b, c)) * math.exp(-U(a, b, c) / 2) / sqrtZ * math.sin(b), abstol, reltol)
        Int = complex(Int)
        if Int.real != 0 and abs(Int.imag / Int.real) < 1e-5:
            Int = Int.real
        Int = math.sqrt((2 * L_ + 1) / (8 * math.pi ** 2)) * Int
        Int = math.sqrt(2 / (1 + (K_ == 0))) * Int
        if abs(Int) >= thr:
            out[b_] = Int
    return out


def _complex_tplquad(f, abstol, reltol):
    from scipy import integrate
    re = integrate.tplquad(lambda c, b, a: f(a, b, c).real, 0, 2 * math.pi, 0, math.pi, 0, 2 * math.pi, epsabs=abstol, epsrel=reltol)[0]
    im = integrate.tplquad(lambda c, b, a: f(a, b, c).imag, 0, 2 * math.pi, 0, math.pi, 0, 2 * math.pi, epsabs=abstol, epsrel=reltol)[0]
    return re + 1j * im


# =============================================================================
# pq ordering of the spin Liouville basis (pqorder.m)
# =============================================================================

def pqorder(spins):
    spins = [float(s) for s in spins]
    nStates = [int(round(2 * s + 1)) for s in spins]
    N = int(np.prod(nStates))
    n1, n2 = N, 1
    m = np.zeros((N, len(spins)))
    for i, s in enumerate(spins):
        n1 //= nStates[i]
        m_ = np.tile(np.arange(s, -s - 1, -1.0).reshape(1, -1), (n1, n2))
        m[:, i] = m_.flatten(order='F')
        n2 *= nStates[i]
    pq = np.zeros((N * N, 2 * len(spins)))
    for i in range(len(spins)):
        m1 = np.tile(m[:, i:i + 1], (1, N))
        m2 = m1.T
        pq[:, 2 * i] = (m1 - m2).flatten(order='F')
        pq[:, 2 * i + 1] = (m1 + m2).flatten(order='F')
    return pq


# =============================================================================
# Pseudo-norm Lanczos recursion (chili_lanczos.m), spectrum from the solution vector
# =============================================================================

# The recursion stops when |b - (A + z) x| / |b| is below LANCZOS_RESIDUAL_FACTOR * Threshold for
# every z.  The spectrum's error relative to its maximum was then below Threshold in all test cases.
LANCZOS_RESIDUAL_FACTOR = 10.0
_LANCZOS_RESIDUAL_FLOOR = 1e-12

# Nonzeros from which the Lanczos mat-vec is split over row blocks in a thread pool
# (scipy's CSR mat-vec releases the GIL; below this the pool overhead wins).
_MATVEC_POOL_NNZ = 200_000


def _row_block_matvec(A):
    """``q -> A @ q`` for a CSR matrix, split over row blocks in a thread pool when
    the matrix is large and more than one thread is allowed.  Every row is computed
    by the same scipy kernel in the same order, so the result is identical to
    ``A @ q``."""
    from torchspin.parallel import inner_threads
    w = inner_threads()
    if w <= 1 or getattr(A, 'format', None) != 'csr' or A.nnz < _MATVEC_POOL_NNZ:
        return lambda q: A @ q
    from torchspin._linalg import _executor
    n = A.shape[0]
    cuts = np.searchsorted(A.indptr, np.linspace(0, A.nnz, w + 1)[1:-1])   # equal nonzeros per block
    bounds = [0] + sorted(set(int(c) for c in cuts if 0 < c < n)) + [n]
    blocks = [(r0, r1, A[r0:r1]) for r0, r1 in zip(bounds[:-1], bounds[1:])]
    ex = _executor(len(blocks))

    def matvec(q):
        y = np.empty(n, dtype=np.result_type(A.dtype, q.dtype))

        def _blk(t):
            r0, r1, Ab = t
            y[r0:r1] = Ab @ q
        list(ex.map(_blk, blocks))
        return y
    return matvec


def chili_lanczos(A, b, z, threshold: float, max_steps: Optional[int] = None):
    """Spectrum s(z) = b'(A + z)^-1 b / b'b for a complex-symmetric A (pseudo-norm Lanczos).

    Returns ``(spec, converged, steps)``.  The three-term recursion is EasySpin's
    (chili_lanczos.m); the evaluation and the stopping rule are not (B153).

    Evaluation.  EasySpin's continued fraction is the first component of ``y`` in
    ``(T + z) y = |b| e1`` and equals ``b'x`` only while the Lanczos vectors stay
    (pseudo-)orthogonal, which roundoff destroys: with an orienting potential it could
    settle on a value 2 % off, at any threshold.  The solution ``x = Q y`` itself needs only
    the recursion, which holds to roundoff, so ``b'x`` is accumulated from the actual
    products ``b'q_k``.  With ``x_k = x_(k-1) + zeta_k p_k`` and
    ``p_k = (q_k - beta_(k-1) p_(k-1)) / D_k`` only the numbers ``b'p_k`` are needed, no
    stored vectors.

    Stopping rule.  The residual ``b - (A + z) x_k = -zeta_k beta_k q_(k+1)`` is known at every
    step; iteration ends when it is below ``LANCZOS_RESIDUAL_FACTOR * threshold`` relative
    to ``|b|`` for all ``z``.  EasySpin stops when one step changes the continued fraction by
    less than ``threshold``, which can be far from convergence (B116, B153).

    Without orthogonality the recursion may need more steps than A has rows, so ``max_steps``
    defaults to ``3 N``.  ``converged`` is False when it runs out, or on a breakdown (a
    residual vector with zero pseudo-norm).
    """
    N = b.size
    if max_steps is None:
        max_steps = 3 * N
    tol = max(LANCZOS_RESIDUAL_FACTOR * threshold, _LANCZOS_RESIDUAL_FLOOR)
    tiny = 1e-300
    norm_b = np.sqrt(b @ b)
    q = (b / norm_b).astype(complex)
    bq = 0.0
    beta = 0.0
    spec = np.zeros(z.shape, dtype=complex)
    D = np.ones_like(spec); bp = np.zeros_like(spec)       # pivots of T + z; b'p_k
    zeta = np.full(z.shape, -norm_b, dtype=complex)
    matvec = _row_block_matvec(A)
    k_done = 0
    for k in range(int(max_steps)):
        y = matvec(q)
        alpha = q @ y
        y = y - alpha * q - bq
        m = beta / D
        D = alpha + z - beta * m
        D[D == 0] = tiny
        zeta = -zeta / D if k == 0 else -beta * zeta / D
        bp = (b @ q) - m * bp
        spec = spec + zeta * bp
        beta = np.sqrt(y @ y)
        k_done = k + 1
        if beta == 0 or k % 5 == 4 or k_done in (N, max_steps):
            res = np.max(np.abs(zeta)) * np.linalg.norm(y) / abs(norm_b)
            if res < tol:
                return spec / (b @ b), True, k_done
            if beta == 0 or not np.isfinite(res):
                break
        bq = beta * q
        q = y / beta
    return spec / (b @ b), False, k_done


# Largest |residual| / |b| of (A + z) x = b at which the Krylov solutions x(z) are accurate enough
# for derivatives (their error is first order in it, that of the spectrum itself second order)
KRYLOV_RESIDUAL = 1e-6
_KRYLOV_MAX_BYTES = 4e9


def krylov_derivatives(A, b, z, dA, dz, db, residual: float = KRYLOV_RESIDUAL):
    """``s(z) = b' (A + z)^-1 b`` and its derivatives for a complex-symmetric ``A``.

    With ``x(z) = (A + z)^-1 b`` the derivative is ``ds = 2 x'db - x'(dA + dz) x``.  The Lanczos
    recursion of :func:`chili_lanczos` gives ``x = Q y`` for all ``z`` at once, ``(T + z) y = |b| e1``,
    with the residual ``beta_k y_k q_{k+1}``; it runs until that is small for every ``z``.  This
    uses only the three-term recursion, not the (pseudo-)orthogonality of Q, which is lost.

    ``dA``: list of symmetric sparse matrices or None; ``dz``: list of arrays like ``z`` or None;
    ``db``: list of vectors or None.  Returns ``(s, ds)`` with ``ds[j, i]`` for ``z[j]``, direction ``i``.
    """
    N = b.size
    norm_b = np.sqrt(b @ b)
    cap = min(N, 256)
    Q = np.empty((N, cap), dtype=complex, order='F')
    alpha, beta = [], []
    q = (b / norm_b).astype(complex)
    bq = 0.0
    D = None
    last = np.full(z.shape, norm_b, dtype=complex)          # last component of y, up to its sign
    matvec = _row_block_matvec(A)
    for k in range(N):
        if k == cap:
            cap = min(N, 2 * cap)
            if 16.0 * N * cap > _KRYLOV_MAX_BYTES:
                raise NotImplementedError("chili: the derivatives need too much memory for this basis (LLMK).")
            Qn = np.empty((N, cap), dtype=complex, order='F')
            Qn[:, :k] = Q[:, :k]
            Q = Qn
        Q[:, k] = q
        y = matvec(q)
        a = q @ y
        y = y - a * q - bq
        bk = np.sqrt(y @ y)
        alpha.append(a)
        D = a + z if k == 0 else a + z - beta[-1] ** 2 / D
        last = last / D if k == 0 else last * beta[-1] / D
        beta.append(bk)
        if bk == 0 or (k % 5 == 4 and np.max(np.abs(last)) * np.linalg.norm(y) < residual * abs(norm_b)):
            break
        bq = bk * q
        q = y / bk
    else:
        if np.max(np.abs(last)) * np.linalg.norm(y) > 1e-3 * abs(norm_b):
            raise NotImplementedError("chili: the Lanczos recursion did not converge well enough for derivatives.")
    n = len(alpha)
    Q = Q[:, :n]
    # (T + z) Y = |b| e1, all z together
    piv = np.empty((n, z.size), dtype=complex)
    rhs = np.empty((n, z.size), dtype=complex)
    piv[0] = alpha[0] + z
    rhs[0] = norm_b
    for k in range(1, n):
        m = beta[k - 1] / piv[k - 1]
        piv[k] = alpha[k] + z - m * beta[k - 1]
        rhs[k] = -m * rhs[k - 1]
    Y = rhs
    Y[n - 1] /= piv[n - 1]
    for k in range(n - 2, -1, -1):
        Y[k] = (Y[k] - beta[k] * Y[k + 1]) / piv[k]
    s = (b @ Q) @ Y                    # not |b| Y[0], which needs orthogonal vectors (B153)
    ds = np.zeros((z.size, len(dA)), dtype=complex)
    xx = None
    for i in range(len(dA)):
        if dA[i] is not None and dA[i].nnz:
            W = Q.T @ (dA[i] @ Q)
            ds[:, i] -= np.einsum('kj,kj->j', Y, W @ Y)
        if dz[i] is not None:
            if xx is None:
                xx = np.einsum('kj,kj->j', Y, (Q.T @ Q) @ Y)
            ds[:, i] -= dz[i] * xx
        if db[i] is not None:
            ds[:, i] += 2.0 * ((db[i] @ Q) @ Y)
    return s, ds


def _any_tensor(d) -> bool:
    return any(np.any(v) for v in d.values())


def _diffusion_tensor(sys) -> np.ndarray:
    """Principal values of the rotational diffusion tensor in 1/s from Diff, logDiff, tcorr or logtcorr."""
    if getattr(sys, 'Diff', None) is not None:
        R = np.asarray(sys.Diff, dtype=float).reshape(-1)
    elif getattr(sys, 'logDiff', None) is not None:
        R = 10.0 ** np.asarray(sys.logDiff, dtype=float).reshape(-1)
    elif getattr(sys, 'tcorr', None) is not None:
        R = 1.0 / 6.0 / np.asarray(sys.tcorr, dtype=float).reshape(-1)
    elif getattr(sys, 'logtcorr', None) is not None:
        R = 1.0 / 6.0 / 10.0 ** np.asarray(sys.logtcorr, dtype=float).reshape(-1)
    else:
        raise ValueError("You must specify a rotational correlation time or a diffusion tensor (tcorr, logtcorr, Diff or logDiff).")
    if R.size == 1:
        R = np.repeat(R, 3)
    elif R.size == 2:
        R = np.array([R[0], R[0], R[1]])
    return R


# =============================================================================
# Main
# =============================================================================

def chili_sle(sys, exp, opt: Optional[ChiliSLEOptions] = None, variations=None):
    """Slow-motion CW EPR spectrum by the stochastic Liouville equation (EasySpin chili).

    ``variations``: list of ``(sys_plus, sys_minus, step)``, copies of ``sys`` with one parameter
    (or a direction in parameter space) moved by ``+step`` and ``-step``; the return value is then
    ``(x, spectrum, J)`` with one derivative column per entry.  Only the inputs of the Liouville
    problem (tensor components, diffusion rates, axis, line width) are differenced, which is
    accurate to about 1e-10; the solution itself is differentiated exactly
    (:func:`krylov_derivatives`).  Used by :mod:`torchspin.chili_grad`.
    """
    if opt is None:
        opt = ChiliSLEOptions()
    verbose = opt.Verbosity >= 1

    # ---- system checks ------------------------------------------------------
    from torchspin.spinsystem import _reject_h0extra
    _reject_h0extra(sys, 'chili')
    # chili builds the Zeeman term from Sys.g only (B54); EasySpin's chili
    # rejects every Sys.Ham* (chili.m:160).
    if getattr(sys, 'Ham', None):
        raise ValueError("chili does not support Sys.Ham* parameters.")
    if getattr(sys, 'n', None) is not None and any(v > 1 for v in sys.n) and not opt.PostConvNucs:
        raise ValueError("chili cannot handle sets of equivalent nuclei (Sys.n > 1) unless treated by post-convolution (Opt.PostConvNucs).")
    if getattr(sys, 'nn', None) is not None and bool(torch.any(torch.as_tensor(sys.nn) != 0)):
        raise ValueError("chili does not support nuclear-nuclear couplings (Sys.nn).")
    for name in ('HStrain', 'gStrain', 'AStrain', 'DStrain'):
        v = getattr(sys, name, None)
        if v is not None and bool(torch.any(torch.as_tensor(v) != 0)):
            raise ValueError("chili does not support strains (HStrain, gStrain, AStrain, DStrain).")

    # post-convolution nuclei: remove them from the SLE system
    full_sys = sys
    pc_nucs = sorted(set(int(k) for k in opt.PostConvNucs)) if opt.PostConvNucs else []
    if pc_nucs:
        from torchspin.spinsystem import SpinSystem
        keep_nuc = [i for i in range(sys.nNuclei) if (i + 1) not in pc_nucs]
        kw = {'S': list(sys.S), 'g': sys.g.tolist(), 'lw': list(sys.get_lw())}
        if not sys.fullg:
            kw['gFrame'] = sys.gFrame.tolist()
        if keep_nuc:
            kw['Nucs'] = ','.join(sys.Nucs[i] for i in keep_nuc)
            if sys.fullA:
                # full hyperfine matrices are stacked 3 rows per nucleus (B181)
                kw['A'] = torch.cat([sys.A[3 * i:3 * i + 3] for i in keep_nuc]).tolist()
            else:
                kw['A'] = sys.A[keep_nuc].tolist(); kw['AFrame'] = sys.AFrame[keep_nuc].tolist()
        for name in ('D', 'DFrame', 'ee', 'eeFrame', 'tcorr', 'logtcorr', 'Diff', 'logDiff', 'Potential'):
            v = getattr(sys, name, None)
            if v is not None:
                kw[name] = v.tolist() if isinstance(v, torch.Tensor) else v
        sys = SpinSystem(**kw)

    lw = list(sys.get_lw())
    convolution_broadening = lw[0] > 0

    # ---- potential ----------------------------------------------------------
    pot = getattr(sys, 'Potential', None)
    potential = None
    if pot is not None:
        P = np.asarray(pot.numpy() if isinstance(pot, torch.Tensor) else pot, dtype=complex).reshape(-1, 4)
        rmv = (P[:, 3] == 0) | ((P[:, 0] == 0) & (P[:, 1] == 0) & (P[:, 2] == 0))
        P = P[~rmv]
        if P.shape[0] > 0:
            potential = {'L': P[:, 0].real.astype(int), 'M': P[:, 1].real.astype(int), 'K': P[:, 2].real.astype(int), 'lambda': P[:, 3]}
            if np.any(potential['K'] < 0) or np.any(potential['M'][potential['K'] == 0] < 0):
                raise ValueError("Potential terms must have K >= 0 (and M >= 0 for K = 0).")
    use_potential = potential is not None

    # ---- experiment ---------------------------------------------------------
    from torchspin.experiment import require_positive_field
    require_positive_field(exp)          # Field = 0 is a pepper/salt-only option
    field_sweep = not exp.is_freq_swept
    nPoints = int(exp.nPoints)
    if field_sweep:
        if exp.mwFreq is None or exp.Range is None:
            raise ValueError("chili: field sweep needs exp.mwFreq and exp.Range/CenterSweep.")
        center_field = 0.5 * (exp.Range[0] + exp.Range[1])
        x_axis = np.linspace(exp.Range[0], exp.Range[1], nPoints)
        harmonic = int(exp.Harmonic) if exp.Harmonic is not None else 1
    else:
        center_field = float(exp.Field)
        x_axis = np.linspace(exp.mwRange[0], exp.mwRange[1], nPoints)
        harmonic = int(exp.Harmonic) if exp.Harmonic is not None else 0
    mod_amp = float(getattr(exp, 'ModAmp', 0.0) or 0.0)
    if mod_amp > 0:
        if not field_sweep:
            raise ValueError("Exp.ModAmp cannot be used with frequency sweeps.")
        if harmonic < 1:
            raise ValueError("With field modulation (Exp.ModAmp), Exp.Harmonic=0 does not work.")
        mod_harmonic, conv_harmonic, deriv_harmonic = harmonic, 0, 0
    else:
        mod_harmonic = 0
        conv_harmonic, deriv_harmonic = (harmonic, 0) if convolution_broadening else (0, harmonic)
    mw_phase = float(getattr(exp, 'mwPhase', 0.0) or 0.0)
    sample_frame = getattr(exp, 'SampleFrame', None)
    integrate_over_grid = (sample_frame is None) and use_potential

    # ---- dynamics (processdynamics) ------------------------------------------
    R = _diffusion_tensor(sys)

    def relaxation_rate(sys_):
        """1/T2 from the Lorentzian width."""
        w = float(sys_.get_lw()[1])
        if w <= 0:
            return 0.0
        # Hz. Field sweeps: mT -> MHz at the mean g of the system (EasySpin uses 28 MHz/mT,
        # g = 2.0006, for every g, which makes the lines too narrow for g > 2; B166)
        lorentz_fwhm = w * (mean_g(sys_) * BMAGN / PLANCK * 1e-3 if field_sweep else 1e6)
        T2 = 1.0 / lorentz_fwhm / math.pi
        return 1 / T2

    # ---- method / solver ------------------------------------------------------
    fsm = opt.FieldSweepMethod or 'approxlin'
    explicit = field_sweep and fsm == 'explicit'
    solver = opt.Solver or ('\\' if explicit else 'L')
    if explicit and solver != '\\':
        raise ValueError("For an explicit field sweep, use Opt.Solver='\\\\'.")
    if variations is not None:
        if solver != 'L' or pc_nucs:
            raise NotImplementedError("chili: derivatives need Solver='L' without FieldSweepMethod='explicit' and PostConvNucs.")

    # ---- spin part -------------------------------------------------------------
    spins = list(sys.Spins)
    spin_ops = _spin_ops(spins)
    nStates = int(np.prod([int(round(2 * s + 1)) for s in spins]))
    Sdet = sp.csr_matrix((nStates, nStates), dtype=complex)
    for e in range(sys.nElectrons):
        Sdet = Sdet + spin_ops[e][0]
    T, F, symmetry, fielddep = magint(sys, spin_ops, center_field, opt.IncludeNZI, explicit)
    dF = []
    for plus, minus, h in variations or ():
        # tensor components along the direction; the basis must hold for the varied systems too
        Fp, Fm = (magint(v, spin_ops, center_field, opt.IncludeNZI, explicit) for v in (plus, minus))
        dF.append({k: (Fp[1][k] - Fm[1][k]) / (2 * h) for k in F})
        symmetry = {k: symmetry[k] and Fp[2][k] and Fm[2][k] for k in symmetry}
    if np.all(F['F1'] == 0) and np.all(F['F2'] == 0):
        raise ValueError("This is an isotropic spin system. chili cannot calculate a slow-motion spectrum.")

    # M-pS-pI (Meirovitch) symmetry, J. Chem. Phys. 77, 3915 (1982), Eq. (A47): without
    # director tilt, and with a potential that has only M = 0 terms, the Liouvillian
    # conserves pS + pI - M.  The Sx starting vector then splits into two decoupled
    # halves, pS + pI - M = +1 and -1 (with highField, pSmin = +1, only the +1 half).
    # Pruning keeps the +1 block (about 6x fewer functions) and adds the -1 block's
    # response exactly from the +1 block (mirror term, see the starting vector below),
    # so MpSymm = None/True/False give the same spectrum.  None prunes whenever the
    # symmetry holds; True raises where it does not.  EasySpin's general method prunes
    # without the -1 half (2x amplitude) and without a tilt check; its fast builder
    # skips the pruning under tilt.  The decision needs the orientation grid (director
    # tilt), so it is made below.
    mp_symm_opt = opt.MpSymm
    pot_M_zero = (not use_potential) or bool(np.all(potential['M'] == 0))
    basis = Basis(LLMK=list(opt.LLMK), jKmin=opt.jKmin, evenK=opt.evenK, pSmin=+1 if opt.highField else -1,
                  pImax=None if opt.pImax is None else np.asarray(opt.pImax, dtype=float),
                  pImaxall=opt.pImaxall, MpSymm=False)
    basis = processbasis(basis, int(np.max(potential['K'])) if use_potential else None, list(sys.I), symmetry)

    def mean_g(sys_):
        g_np = sys_.g.numpy()
        if sys_.fullg:
            return float(np.mean([np.mean(np.linalg.eigvals(g_np[3 * e:3 * e + 3, :]).real) for e in range(sys_.nElectrons)]))
        return float(np.mean(g_np))

    # ---- field / frequency axis, omega --------------------------------------
    B0 = x_axis if explicit else np.array([center_field])

    def angular_frequency(sys_):
        """Complex angular frequency at every point of the axis."""
        if not field_sweep:
            nu = x_axis
        elif explicit:
            nu = np.full(nPoints, float(exp.mwFreq))
        elif fsm == 'approxinv':
            nu = float(exp.mwFreq) * center_field / x_axis
        else:
            nu = float(exp.mwFreq) - (x_axis - center_field) * mean_g(sys_) * BMAGN / PLANCK * 1e-3 / 1e9
        return 2 * math.pi * nu * 1e9 + 1j * relaxation_rate(sys_)
    B0_T = B0 / 1e3
    omega0 = angular_frequency(sys)
    domega = [(angular_frequency(p) - angular_frequency(m)) / (2 * h) for p, m, h in variations or ()]

    # ---- orientations -----------------------------------------------------------
    if integrate_over_grid:
        if int(opt.GridSize) == 1:
            phi = np.array([0.0]); theta = np.array([0.0]); weights = np.array([4 * math.pi])
        else:
            p_, t_, w_, _ = sphgrid(opt.GridSymmetry, int(opt.GridSize))
            phi, theta, weights = p_.numpy(), t_.numpy(), w_.numpy()
    else:
        if sample_frame is not None:
            sf = np.asarray(sample_frame, dtype=float).reshape(-1)
            phi = np.array([-sf[2]]); theta = np.array([-sf[1]])
        else:
            phi = np.array([0.0]); theta = np.array([0.0])
        weights = np.array([4 * math.pi])
    weights = 4 * math.pi * weights / weights.sum()
    basis.DirTilt = bool(np.any(theta != 0))
    mp_symm_valid = (not basis.DirTilt) and pot_M_zero
    if mp_symm_opt is None:
        mp_symm = mp_symm_valid
    elif mp_symm_opt and not mp_symm_valid:
        why = ("the director is tilted (powder grid with an orienting potential, or a tilted "
               "Exp.SampleFrame)" if basis.DirTilt else "Sys.Potential has terms with M != 0")
        raise ValueError(f"Opt.MpSymm=True: the M-pS-pI symmetry does not hold because {why}; "
                         "the pruned basis would give a wrong spectrum. Use MpSymm=None (automatic) "
                         "or MpSymm=False.")
    else:
        mp_symm = bool(mp_symm_opt)
    basis.MpSymm = mp_symm

    # ---- orientational basis and spin-basis pruning -----------------------------
    basis = generateoribasis(basis)
    nOri = basis.L.size
    nSpin = nStates ** 2
    pq = pqorder(spins)
    keep = np.ones(nSpin, dtype=bool)
    for e in range(sys.nElectrons):
        keep &= pq[:, 2 * e] >= basis.pSmin
    pIsum = np.zeros(nSpin)
    for n in range(sys.nNuclei):
        pI = pq[:, 2 * sys.nElectrons + 2 * n]
        pIsum += pI
        keep &= np.abs(pI) <= basis.pImax[n]
    keep &= np.abs(pIsum) <= basis.pImaxall
    keep_full = np.tile(keep, nOri)
    keep_nomp = keep_full.copy()
    if mp_symm:
        psum = pq[:, 0::2].sum(axis=1)
        keep_full &= (psum[None, :] - basis.M[:, None] == 1).reshape(-1)
    if verbose:
        print(f"chili: basis {nOri} orientational × {nSpin} spin functions, {int(keep_full.sum())} kept")

    compute_rank1 = bool(np.any(F['F1'])) or any(np.any(d['F1']) for d in dF)
    jjj0, jjj1, jjj2 = jjjsymbol(basis.evenLmax, basis.oddLmax, compute_rank1)
    XLMK = chili_xlmk(potential, R) if use_potential else []
    Gamma = diffsuperop(basis, R, XLMK, potential)
    Gamma = sp.kron(Gamma, sp.identity(nSpin, format='csr'), format='csr')
    Gamma = Gamma[keep_full][:, keep_full]
    dGamma = []
    for plus, minus, h in variations or ():
        Rp, Rm = _diffusion_tensor(plus), _diffusion_tensor(minus)
        ratio = (Rp - Rm) / (2 * h * R)
        if np.ptp(ratio) <= 1e-9 * np.abs(ratio).max():              # Gamma is linear in R
            dGamma.append(Gamma * ratio[0] if ratio[0] else None)
            continue
        dG = diffsuperop(basis, (Rp - Rm) / (2 * h), chili_xlmk(potential, (Rp - Rm) / (2 * h)) if use_potential else [],
                         potential)
        dGamma.append(sp.kron(dG, sp.identity(nSpin, format='csr'), format='csr')[keep_full][:, keep_full])

    # ---- starting vector --------------------------------------------------------
    sqrtPeq = chili_eqpopvec(basis, potential, opt.useStartvecSelectionRules, opt.PeqTol)
    sdet_vec = Sdet.toarray().flatten(order='F')
    sdet_vec = sdet_vec / np.linalg.norm(sdet_vec)
    start_all = np.kron(sqrtPeq, sdet_vec)
    start = start_all[keep_full]
    # With MpSymm the dropped pS + pI - M = -1 block (present when pSmin = -1) is the
    # complex-conjugate mirror of the kept +1 block: transposing the spin coherences
    # (p -> -p) and M -> -M maps one onto the other and conjugates the Liouvillian, and
    # each block holds half of the (real) starting vector.  Its response at z = -i*omega
    # is conj(I+(conj z)), so the plain-basis spectrum is recovered exactly as
    #   I(z) = 1/2 [I+(z) + conj(I+(conj z))],
    # i.e. by also evaluating the pruned block at omega' = -conj(omega).
    mirror = mp_symm and basis.pSmin == -1
    if mp_symm:
        w_kept = float(np.vdot(start, start).real / np.vdot(start_all[keep_nomp], start_all[keep_nomp]).real)
        if abs(w_kept - (0.5 if mirror else 1.0)) > 1e-10:
            raise RuntimeError(f"chili: MpSymm starting-vector weight {w_kept!r} is inconsistent with the symmetry.")
    norm_peq = float(np.linalg.norm(sqrtPeq) ** 2)
    if use_potential and norm_peq < 0.99 and verbose:
        print(f"chili: norm of equilibrium population vector {norm_peq:.3g} (<1: basis may be too small)")
    start = start / np.linalg.norm(start)
    basis_size = start.size

    # ---- orientation loop --------------------------------------------------------
    spec = np.zeros(nPoints, dtype=complex)
    warned_fallback = False
    # B7: with many orientations, build the orientation-independent pieces once
    # (about five orientations' worth of work) and sum them per orientation
    pieces = None
    d_pieces = []
    dspec = np.zeros((nPoints, len(dF)), dtype=complex)
    if phi.size >= _ORIENTED_PIECES_MIN:
        jjj = (jjj0, jjj1, jjj2)
        pieces = ((_OrientedLiouvillian(basis, T, F, fielddep, jjj, keep_full, 'B'),
                   _OrientedLiouvillian(basis, T, F, fielddep, jjj, keep_full, 'G')) if explicit
                  else _OrientedLiouvillian(basis, T, F, fielddep, jjj, keep_full))
        d_pieces = [_OrientedLiouvillian(basis, T, d, fielddep, jjj, keep_full) if _any_tensor(d) else None for d in dF]

    def hamiltonian(F_, ang):
        Q0B, Q1B, Q2B, Q0G, Q1G, Q2G = rbos(T, F_, ang, fielddep)
        Q0 = Q0B + Q0G
        Q1 = None if Q1B is None else [[Q1B[i][j] + Q1G[i][j] for j in range(3)] for i in range(3)]
        Q2 = [[Q2B[i][j] + Q2G[i][j] for j in range(5)] for i in range(5)]
        return liouvhamiltonian(basis, Q0, Q1, Q2, jjj0, jjj1, jjj2)[keep_full][:, keep_full]
    for iOri in range(phi.size):
        ang = [phi[iOri], theta[iOri], 0.0]
        if pieces is not None:
            if explicit:
                HB, HG = pieces[0](ang), pieces[1](ang)
            else:
                H = pieces(ang)
        elif explicit:
            Q0B, Q1B, Q2B, Q0G, Q1G, Q2G = rbos(T, F, ang, fielddep)
            HB = liouvhamiltonian(basis, Q0B, Q1B, Q2B, jjj0, jjj1, jjj2)[keep_full][:, keep_full]
            HG = liouvhamiltonian(basis, Q0G, Q1G, Q2G, jjj0, jjj1, jjj2)[keep_full][:, keep_full]
        else:
            H = hamiltonian(F, ang)
        thisspec = np.zeros(nPoints, dtype=complex)
        for iB in range(B0_T.size):
            if explicit:
                H = B0_T[iB] * HB + HG
            Lm = (2j * math.pi * H + Gamma).tocsr()
            if Lm.shape[0] != basis_size:
                raise RuntimeError("Liouvillian size inconsistent with basis size.")
            if opt.Rescale:
                scale = float(np.abs(Lm.data).max()) if Lm.nnz else 1.0
                Lm = Lm / scale
                omega = omega0 / scale
            else:
                scale = 1.0
                omega = omega0
            omega_eval = np.concatenate([omega, -np.conj(omega)]) if mirror else omega
            if variations is not None:
                dL = []
                for i, d in enumerate(dF):
                    dH = None if not _any_tensor(d) else d_pieces[i](ang) if pieces is not None else hamiltonian(d, ang)
                    M = dGamma[i] if dH is None else 2j * math.pi * dH if dGamma[i] is None else 2j * math.pi * dH + dGamma[i]
                    dL.append(None if M is None else sp.csr_matrix(M / scale))
                dz = [None if not np.any(d) else -1j * np.concatenate([d, -np.conj(d)] if mirror else [d]) / scale
                      for d in domega]
                s_, ds_ = krylov_derivatives(Lm, start, -1j * omega_eval, dL, dz, [None] * len(dF))
                if mirror:
                    s_ = 0.5 * (s_[:nPoints] + np.conj(s_[nPoints:]))
                    ds_ = 0.5 * (ds_[:nPoints] + np.conj(ds_[nPoints:]))
                thisspec = s_ / scale
                dspec += ds_ / scale * weights[iOri]
                continue
            use_direct = solver == '\\'
            if solver == 'L':
                s_, converged, steps = chili_lanczos(Lm, start, -1j * omega_eval, opt.Threshold)
                if converged:
                    if verbose:
                        print(f"chili: Lanczos converged after {steps} steps (basis {basis_size})")
                    thisspec_i = s_
                else:
                    # EasySpin returns ones(nPoints) here; solve directly instead.
                    if not warned_fallback:
                        warnings.warn(f"chili: Lanczos did not converge to Opt.Threshold={opt.Threshold:g} "
                                      f"after {steps} steps (basis {basis_size}); using the direct solver.",
                                      RuntimeWarning, stacklevel=3)
                        warned_fallback = True
                    use_direct = True
            if use_direct:
                I = sp.identity(basis_size, format='csc')
                Lc = Lm.tocsc()
                if explicit:
                    om = [omega[iB], -np.conj(omega[iB])] if mirror else [omega[iB]]
                    r = [np.vdot(start, spla.spsolve(Lc - 1j * o * I, start)) for o in om]
                    thisspec[iB] = (0.5 * (r[0] + np.conj(r[1])) if mirror else r[0]) / scale
                    continue
                thisspec_i = np.empty(omega_eval.size, dtype=complex)
                for k in range(omega_eval.size):
                    u = spla.spsolve(Lc - 1j * omega_eval[k] * I, start)
                    thisspec_i[k] = np.vdot(start, u)
            elif solver == 'E':
                Ld = Lm.toarray()
                Lam, U = np.linalg.eig(Ld)
                amp = (np.conj(start) @ U) * np.linalg.solve(U, start)
                thisspec_i = np.sum(amp[:, None] / (Lam[:, None] - 1j * omega_eval[None, :]), axis=0)
            elif solver != 'L':
                raise ValueError(f"Unknown Opt.Solver '{solver}'. Use 'L', '\\\\' or 'E'.")
            if not explicit:
                thisspec = (0.5 * (thisspec_i[:nPoints] + np.conj(thisspec_i[nPoints:])) if mirror
                            else thisspec_i) / scale
        spec = spec + thisspec * weights[iOri]

    def finish(spec, sys_):
        """Real output spectrum from the complex one: scaling, convolution, derivative, modulation."""
        # ---- output scaling (chili.m) -------------------------------------------------
        # B129: each solve is undone with its own scale (above).  EasySpin's chili.m divides
        # the whole powder sum by the scale of the LAST orientation (and, for an explicit
        # field sweep, of the last field point), which weights every other orientation by
        # scale_i / scale_last: a deliberate deviation.
        spec = spec * 1e10 / 2
        if opt.highField:
            spec = spec / 2
        if not field_sweep:
            spec = spec * 1e3
        spec = np.real(np.exp(1j * (mw_phase if field_sweep else -mw_phase)) * spec)

        # ---- post-convolution nuclei (garlic) ----------------------------------------
        if pc_nucs:
            from torchspin.garlic import garlic
            from torchspin.spinsystem import SpinSystem
            from torchspin.experiment import Experiment
            idx = [k - 1 for k in pc_nucs]
            A_full = full_sys.A.numpy()
            # isotropic values: the mean principal value, or trace/3 of a full 3x3 matrix
            # (B181; EasySpin's chili.m takes mean(g(:)) and mean(A(k,:)), which for full
            # matrices are g_iso/3 and the mean of one matrix row)
            if full_sys.fullA:
                A_iso = [float(np.trace(A_full[3 * i:3 * i + 3, :3])) / 3 for i in idx]
            else:
                A_iso = [float(np.mean(A_full[i, :3])) for i in idx]
            pc_kw = {'S': [0.5], 'g': mean_g(full_sys),
                     'Nucs': ','.join(full_sys.Nucs[i] for i in idx),
                     'A': A_iso}
            if getattr(full_sys, 'n', None) is not None:
                pc_kw['n'] = [int(full_sys.n[i]) for i in idx]
            dx = (x_axis[-1] - x_axis[0]) / (nPoints - 1) * (1.0 if field_sweep else 1e3)
            pc_kw['lw'] = [dx / 12, 0.0]
            # The kernel is the isotropic multiplet of the post-convolved nuclei, simulated on
            # the output axis with its center on the grid point i_c.  With an even number of
            # points the middle of the axis lies between two points, and a kernel centered
            # there (as in EasySpin's chili.m) shifts the spectrum by half a point; in a
            # frequency sweep EasySpin centers the kernel on the resonance at Exp.Field, which
            # shifts the spectrum by the distance of that resonance from the middle of
            # Exp.mwRange.
            i_c = nPoints // 2
            x_c = float(np.mean(x_axis)) if nPoints % 2 else float(x_axis[i_c])
            if field_sweep:
                pc_exp = Experiment(mwFreq=x_c * pc_kw['g'] * BMAGN / PLANCK * 1e-3 / 1e9,
                                    Range=[float(x_axis[0]), float(x_axis[-1])], Harmonic=0, nPoints=nPoints)
            else:
                pc_exp = Experiment(Field=x_c * 1e9 * PLANCK / (pc_kw['g'] * BMAGN) * 1e3,
                                    mwRange=[float(x_axis[0]), float(x_axis[-1])], Harmonic=0, nPoints=nPoints)
            _, spc_pc = garlic(SpinSystem(**pc_kw), pc_exp)
            spc_pc = spc_pc.numpy()
            spc_pc = spc_pc / spc_pc.sum()
            spec = np.convolve(spec, spc_pc, mode='full')[i_c:i_c + nPoints]

        # ---- temperature ------------------------------------------------------------
        if exp.Temperature is not None and np.isfinite(exp.Temperature):
            dE = PLANCK * float(exp.mwFreq) * 1e9 if field_sweep else BMAGN * mean_g(sys_) * float(exp.Field) * 1e-3
            e_ = math.exp(-dE / BOLTZMANN / float(exp.Temperature))
            spec = spec * (1 - e_) / (1 + e_)

        # ---- Gaussian convolution, derivative, modulation ------------------------------
        dx_axis = x_axis[1] - x_axis[0]
        fwhmG = float(sys_.get_lw()[0]) if field_sweep else float(sys_.get_lw()[0]) / 1e3
        spec_t = torch.tensor(spec, dtype=torch.float64)
        if fwhmG > 0 and convolution_broadening:
            spec_t = convspec(spec_t, dx_axis, fwhm_g=fwhmG, fwhm_l=0.0, deriv=conv_harmonic)
        for _ in range(deriv_harmonic):
            d = torch.zeros_like(spec_t)
            d[1:-1] = (spec_t[2:] - spec_t[:-2]) / (2 * dx_axis); d[0] = (spec_t[1] - spec_t[0]) / dx_axis; d[-1] = (spec_t[-1] - spec_t[-2]) / dx_axis
            spec_t = d
        if mod_harmonic > 0:
            spec_t = torch.tensor(fieldmod(x_axis, spec_t.numpy(), mod_amp, mod_harmonic), dtype=torch.float64)
        return spec_t

    x_out = torch.tensor(x_axis, dtype=torch.float64)
    if variations is None:
        return x_out, finish(spec, sys)
    J = torch.empty((nPoints, len(dF)), dtype=torch.float64)
    for i, (plus, minus, h) in enumerate(variations):
        J[:, i] = (finish(spec + h * dspec[:, i], plus) - finish(spec - h * dspec[:, i], minus)) / (2 * h)
    return x_out, finish(spec, sys), J

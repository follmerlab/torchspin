"""saffron_batch — predefined S = 1/2 sequences for all orientations at once.

``saffron``'s fast (ideal-pulse) algorithm treats every orientation of the
powder grid independently: two nuclear Hamiltonians (one per electron spin
manifold), their eigenvectors, the overlap matrix ``M = Va' Vb``, and from
those the coherence, detection and mixing matrices of each pathway.  The
matrices are tiny (2 x 2 for one I = 1/2 nucleus), so a Python loop over a
few thousand orientations spends its time in call overhead, not in any kernel.

This module does the same arithmetic on tensors with a leading orientation
dimension, for the predefined sequences (2pESEEM, 3pESEEM, 4pESEEM, HYSCORE)
of an S = 1/2 system without the product rule.  ``saffron`` keeps its
per-orientation loop for everything else (S > 1/2, ProductRule, Mims ENDOR,
custom sequences).

The operations of the loop are kept in the same order, so the nuclear
Hamiltonians and what follows agree with it to rounding.

Time domain (``Opt.TimeDomain``, the route gradients take): a 2D signal is a
sum over orientations of low-rank terms, ``signal[k1, k2] = sum_c L[k1, c]
R[c, k2]`` with a few columns ``c`` per orientation.  The columns of a chunk
of orientations are stacked and multiplied once, instead of one small product
and one full-size addition per orientation; nothing is modified in place, so
the result stays on the autograd graph.  Orientations at which nuclear levels coincide
take the propagator route of ``_saffron_grad`` when a gradient is wanted.
"""
from __future__ import annotations

import math

import torch

from torchspin import _saffron_grad
from torchspin._linalg import close_levels
from torchspin.saffron_peaks import _dft_bin


def _eigh(H):
    from torchspin.saffron import _eigh as _saffron_eigh
    return _saffron_eigh(H)


__all__ = ['manifold_hamiltonians', 'manifolds', 'pathways', 'sf_peaks_batch', 'accumulate_peaks',
           'sf_evolve_batch', 'accumulate_td']

# False restores saffron's per-orientation loop for every simulation (the two
# agree to rounding; the switch is there for tests and for debugging).
ENABLED = True

# Elements per chunk of orientations (amplitude tensors of 16 bytes each).
_CHUNK_ELEMENTS = 1 << 21


def manifold_hamiltonians(sub, field: float, zLab: torch.Tensor, quant: torch.Tensor) -> tuple:
    """Nuclear Hamiltonians of both electron manifolds for a batch of orientations.

    Parameters
    ----------
    sub:
        Nuclear subspace (``Hnzx/y/z`` per mT, ``Hhfx/y/z`` per unit <S>, ``Hnq``).
    field:
        Static field (mT).
    zLab, quant:
        ``(K, 3)``: lab z axis and electron quantization axis, molecular frame.

    Returns
    -------
    ``(Ha, Hb)``, ``(K, N, N)`` in MHz: the upper (<S> = +quant/2) and lower manifold.
    """
    z = [zLab[:, c].reshape(-1, 1, 1) for c in range(3)]
    Hc = field * (z[0] * sub.Hnzx + z[1] * sub.Hnzy + z[2] * sub.Hnzz) + sub.Hnq
    out = []
    for sign in (+0.5, -0.5):
        S = sign * quant
        H = (Hc + S[:, 0].reshape(-1, 1, 1) * sub.Hhfx
             + S[:, 1].reshape(-1, 1, 1) * sub.Hhfy
             + S[:, 2].reshape(-1, 1, 1) * sub.Hhfz)
        out.append((H + H.conj().transpose(-1, -2)) / 2)
    return tuple(out)


def manifolds(Ha: torch.Tensor, Hb: torch.Tensor):
    """``(Ea, Eb, M)`` of the Hamiltonians of the upper and lower manifold: energies
    ``(K, N)`` and overlap ``M = Va' Vb``, ``(K, N, N)``."""
    (Ea, Va), (Eb, Vb) = _eigh(Ha), _eigh(Hb)      # degeneracy-safe backward on the graph (B179)
    return Ea.real, Eb.real, Va.conj().transpose(-1, -2) @ Vb


def _sandwich(E: torch.Tensor, t: float, X: torch.Tensor, sign: float) -> torch.Tensor:
    """``q X q'`` with ``q = diag(exp(sign 2 pi i t E))``, batched."""
    q = torch.exp((sign * 2j * math.pi * t) * E)
    return (q.unsqueeze(-1) * q.unsqueeze(-2).conj()) * X


def pathways(exp_id: int, exp, amp, Ea: torch.Tensor, Eb: torch.Tensor, M: torch.Tensor) -> list:
    """Pathway matrices of a predefined sequence, batched over orientations.

    ``amp`` is the weight of each orientation, ``(K,)`` (or a float).  Returns a
    list of ``(G, D, mixing, free_l, free_r)``: start coherence and detection
    matrices ``(K, N, N)``, the mixing matrices, and the manifold (1 = alpha,
    2 = beta) of each free evolution on the left and right, as ``sf_peaks`` and
    ``sf_evolve`` take them.
    """
    Mt = M.conj().transpose(-1, -2)
    a = amp.reshape(-1, 1, 1) if torch.is_tensor(amp) else amp
    Q = (torch.exp(-2j * math.pi * Ea * exp.tau).unsqueeze(-1)
         * torch.exp(+2j * math.pi * Eb * exp.tau).unsqueeze(-2))

    if exp_id == 1:                                   # 2pESEEM
        G, D = a * M, M
        if exp.tau > 0:
            G, D = Q * G, Q.conj() * D
        return [(G, D, (Mt, Mt), [1, 2], [2, 1])]

    G_ = a * Q * M
    D_ = Q.conj() * M
    if exp_id == 2:                                   # 3pESEEM
        G1, D1 = G_ @ Mt, D_ @ Mt
        G2, D2 = Mt @ G_, Mt @ D_
        if exp.T != 0:
            G1 = _sandwich(Ea, exp.T, G1, -1.0)
            G2 = _sandwich(Eb, exp.T, G2, -1.0)
        return [(G1, D1, (), [1], [1]), (G2, D2, (), [2], [2])]

    if exp_id in (3, 4):                              # 4pESEEM, HYSCORE
        G1, D1 = G_ @ Mt, Mt @ D_
        G2, D2 = Mt @ G_, D_ @ Mt
        t_g, t_d = (exp.T, exp.T) if exp_id == 3 else (exp.t1, exp.t2)
        if t_g != 0:
            G1 = _sandwich(Ea, t_g, G1, -1.0)
            G2 = _sandwich(Eb, t_g, G2, -1.0)
        if t_d != 0:
            D1 = _sandwich(Eb, t_d, D1, +1.0)
            D2 = _sandwich(Ea, t_d, D2, +1.0)
        return [(G1, D1, (Mt, M), [1, 2], [1, 2]), (G2, D2, (M, Mt), [2, 1], [2, 1])]

    raise NotImplementedError(f"saffron_batch: no batched pathways for experiment {exp_id}.")


def sf_peaks_batch(inc_scheme_id: int, buff_re: torch.Tensor, buff_im: torch.Tensor,
                   dt: list, free_l: list, free_r: list,
                   Ea: torch.Tensor, Eb: torch.Tensor, G: torch.Tensor, D: torch.Tensor,
                   *mixing_mats: torch.Tensor) -> None:
    """``saffron_peaks.sf_peaks`` for a batch of orientations (in-place).

    All of ``Ea``, ``Eb`` (``(K, N)``) and the matrices (``(K, N, N)``) carry a
    leading orientation dimension; the peaks of every orientation go into the
    same buffer in one ``scatter_add_``.  Schemes 1, 2, 3 (1D) and 11 (2D).
    """
    E = [Ea, Eb]
    K, N = Ea.shape
    E1l, E1r = E[free_l[0] - 1], E[free_r[0] - 1]

    if inc_scheme_id == 1:
        nu = E1l.unsqueeze(2) - E1r.unsqueeze(1)                     # (K, j, k)
        flat_idx = _dft_bin(nu, dt[0], buff_re.shape[0])
        amp = D.transpose(-1, -2) * G

    elif inc_scheme_id in (2, 3, 11):
        T1l, T1r = mixing_mats[0], mixing_mats[1]
        E2l, E2r = E[free_l[1] - 1], E[free_r[1] - 1]
        # amp[i, j, k, l] = T1l[i, j] G[j, k] T1r[k, l] D[l, i]
        amp = torch.einsum('bij,bjk,bkl,bli->bijkl', T1l, G, T1r, D)
        if inc_scheme_id == 11:
            n1, n2 = buff_re.shape
            idx1 = _dft_bin(E1l.unsqueeze(2) - E1r.unsqueeze(1), dt[0], n1)   # (K, j, k)
            idx2 = _dft_bin(E2l.unsqueeze(2) - E2r.unsqueeze(1), dt[1], n2)   # (K, i, l)
            flat_idx = (idx1.reshape(K, 1, N, N, 1) * n2
                        + idx2.reshape(K, N, 1, 1, N)).expand(K, N, N, N, N)
        else:
            s2 = 1.0 if inc_scheme_id == 2 else -1.0
            nu = (s2 * (E2l.reshape(K, N, 1, 1, 1) - E2r.reshape(K, 1, 1, 1, N))
                  + (E1l.reshape(K, 1, N, 1, 1) - E1r.reshape(K, 1, 1, N, 1)))
            flat_idx = _dft_bin(nu, dt[0], buff_re.shape[0])
    else:
        raise NotImplementedError(f"sf_peaks_batch: IncSchemeID={inc_scheme_id} is not batched.")

    flat_idx = flat_idx.reshape(-1)
    buff_re.reshape(-1).scatter_add_(0, flat_idx, amp.real.reshape(-1))
    buff_im.reshape(-1).scatter_add_(0, flat_idx, amp.imag.reshape(-1))


def _chunks(n_orient: int, per_orientation: int):
    step = max(1, _CHUNK_ELEMENTS // max(1, per_orientation))
    return [slice(s0, min(n_orient, s0 + step)) for s0 in range(0, n_orient, step)]


def accumulate_peaks(exp_id: int, inc_scheme_id: int, exp, pf0: float,
                     zLab: torch.Tensor, quant: torch.Tensor, weight: torch.Tensor,
                     subspaces: list, buff_re: torch.Tensor, buff_im: torch.Tensor) -> None:
    """Frequency-domain peaks of all orientations into ``buff_re``/``buff_im``.

    ``zLab``, ``quant`` ``(K, 3)`` and ``weight`` ``(K,)`` describe the
    orientations that survived orientation selection; ``weight`` is the grid
    weight times the excitation weight.
    """
    for sub in subspaces:
        N = sub.Hnq.shape[0]
        for sl in _chunks(zLab.shape[0], N ** 4):
            Ea, Eb, M = manifolds(*manifold_hamiltonians(sub, exp.Field, zLab[sl], quant[sl]))
            for G, D, mix, fl, fr in pathways(exp_id, exp, pf0 * weight[sl], Ea, Eb, M):
                sf_peaks_batch(inc_scheme_id, buff_re, buff_im, exp.dt, fl, fr, Ea, Eb, G, D, *mix)


def _steps(E: torch.Tensor, n: int, dt: float, cache: dict, key) -> torch.Tensor:
    """``exp(-2 pi i dt k E)`` for k = 0..n-1: ``(K, n, N)``, cached per manifold and axis."""
    if key not in cache:
        k = torch.arange(n, dtype=torch.float64, device=E.device).reshape(1, -1, 1)
        cache[key] = torch.exp((-2j * math.pi * dt) * (k * E.unsqueeze(1)))
    return cache[key]


def sf_evolve_batch(inc_scheme_id: int, n_points: list, dt: list, free_l: list, free_r: list,
                    Ea: torch.Tensor, Eb: torch.Tensor, G: torch.Tensor, D: torch.Tensor,
                    *mixing_mats: torch.Tensor, cache=None) -> torch.Tensor:
    """``saffron_peaks.sf_evolve`` summed over a batch of orientations.

    ``Ea``, ``Eb`` ``(K, N)`` and the matrices ``(K, N, N)`` carry a leading
    orientation dimension.  Returns the summed signal, ``(nPoints,)`` or
    ``(nPoints1, nPoints2)``.  Schemes 1, 2, 3 (1D) and 11 (2D).  ``cache``
    (a dict) shares the step phases between the pathways of one chunk.
    """
    E = [Ea, Eb]
    K, N = Ea.shape
    cache = {} if cache is None else cache
    DT = D.transpose(-1, -2)
    l0, r0 = free_l[0] - 1, free_r[0] - 1
    n1 = int(n_points[0])
    u1l = _steps(E[l0], n1, dt[0], cache, (l0, 0))                    # (K, n1, N)
    u1r = _steps(E[r0], n1, dt[0], cache, (r0, 0))

    if inc_scheme_id == 1:
        # signal[k] = sum_jk exp(-2 pi i dt k (E1l[j] - E1r[k'])) D[k', j] G[j, k']
        return torch.einsum('bkj,bkm,bjm->k', u1l, u1r.conj(), DT * G)

    T1l, T1r = mixing_mats[0], mixing_mats[1]
    l1, r1 = free_l[1] - 1, free_r[1] - 1

    if inc_scheme_id in (2, 3):
        # fd[k] = (P2 T1l P1) G (Q1 T1r Q2), P = diag(exp(-/+ 2 pi i E t)); scheme 3
        # decrements the second evolution
        u2l = _steps(E[l1], n1, dt[0], cache, (l1, 0))
        u2r = _steps(E[r1], n1, dt[0], cache, (r1, 0))
        if inc_scheme_id == 3:
            u2l, u2r = u2l.conj(), u2r.conj()
        L = (u2l.unsqueeze(-1) * T1l.unsqueeze(1)) * u1l.unsqueeze(-2)        # (K, n, N, N)
        R = (u1r.conj().unsqueeze(-1) * T1r.unsqueeze(1)) * u2r.conj().unsqueeze(-2)
        fd = L @ G.unsqueeze(1) @ R
        return (fd * DT.unsqueeze(1)).sum(dim=(0, 2, 3))

    if inc_scheme_id == 11:
        # signal[k1, k2] = sum_{a,c} D[c, a] p2[k2, a, c] sum_{j,m} T1l[a, j] p1[k1, j, m] G[j, m] T1r[m, c]
        n2 = int(n_points[1])
        u2l = _steps(E[l1], n2, dt[1], cache, (l1, 1))                 # (K, n2, N)
        u2r = _steps(E[r1], n2, dt[1], cache, (r1, 1))
        W = torch.einsum('bca,baj,bjm,bmc->bacjm', D, T1l, G, T1r).reshape(K, N * N, N * N)
        p1 = (u1l.unsqueeze(-1) * u1r.conj().unsqueeze(-2)).reshape(K, n1, N * N)
        Lb = p1 @ W.transpose(1, 2)                                    # (K, n1, (a, c))
        if l1 == r1:
            # a = c: the second evolution carries no phase, so those columns are one
            # rank-one term, constant along dimension 2
            diag = torch.arange(N, device=Ea.device) * (N + 1)
            off = torch.ones(N * N, dtype=torch.bool, device=Ea.device)
            off[diag] = False
            const = Lb[:, :, diag].sum(dim=(0, 2))                     # (n1,)
            Lb = Lb[:, :, off]
            a_idx, c_idx = torch.nonzero(off.reshape(N, N), as_tuple=True)
        else:
            const = None
            a_idx, c_idx = torch.nonzero(torch.ones(N, N, dtype=torch.bool, device=Ea.device), as_tuple=True)
        signal = None
        if a_idx.numel():
            Rb = u2l[:, :, a_idx] * u2r[:, :, c_idx].conj()            # (K, n2, cols)
            n_col = K * a_idx.numel()
            signal = Lb.permute(1, 0, 2).reshape(n1, n_col) @ Rb.permute(0, 2, 1).reshape(n_col, n2)
        if const is not None:
            rank1 = const.unsqueeze(1).expand(n1, n2)
            signal = rank1 if signal is None else signal + rank1
        return signal

    raise NotImplementedError(f"sf_evolve_batch: IncSchemeID={inc_scheme_id} is not batched.")


def accumulate_td(exp_id: int, inc_scheme_id: int, exp, pf0: float,
                  zLab: torch.Tensor, quant: torch.Tensor, weight: torch.Tensor,
                  subspaces: list, total_td: torch.Tensor) -> torch.Tensor:
    """Time-domain signal of all orientations, added to ``total_td`` (not in place)."""
    n_max = max(int(n) for n in exp.nPoints)
    parts = []
    for sub in subspaces:
        N = sub.Hnq.shape[0]
        for sl in _chunks(zLab.shape[0], n_max * N * N):
            Ha, Hb = manifold_hamiltonians(sub, exp.Field, zLab[sl], quant[sl])
            Ea, Eb, M = manifolds(Ha, Hb)
            amp = pf0 * weight[sl]
            if Ha.requires_grad or Hb.requires_grad:
                # derivatives at close levels need the propagators
                close = close_levels(Ea) | close_levels(Eb)
                if bool(close.any()):
                    for sc in _chunks(int(close.sum()), n_max * N ** 3):
                        k = torch.nonzero(close).squeeze(1)[sc]
                        parts += _saffron_grad.predefined(exp_id, inc_scheme_id, exp, amp[k], Ha[k], Hb[k])
                    Ea, Eb, M, amp = Ea[~close], Eb[~close], M[~close], amp[~close]
                    if amp.numel() == 0:
                        continue
            cache: dict = {}
            for G, D, mix, fl, fr in pathways(exp_id, exp, amp, Ea, Eb, M):
                parts.append(sf_evolve_batch(inc_scheme_id, exp.nPoints, exp.dt, fl, fr,
                                             Ea, Eb, G, D, *mix, cache=cache))
    if not parts:
        return total_td
    return total_td + torch.stack(parts).sum(dim=0)

"""ENDOR powder spectrum simulator for torchspin.

Port of EasySpin's ``salt.m``.

For each SOPHE powder-grid orientation, finds the EPR resonance field(s)
via ``resfields_batch``, then calls ``endorfrq`` to get the nuclear transition
frequencies.  Accumulates a frequency-domain ENDOR spectrum.

GPU acceleration
----------------
Set ``opt.device = 'cuda'`` to move all Hamiltonians to GPU.  The EPR
resonance-field search (``resfields_batch``) is fully vectorized over
orientations; each ``endorfrq`` call uses the device'd operators for its
eigh diagonalization.  Operators are built once and reused across the loop.

Pipeline::

    ham(sys)           → H0, mux, muy, muz          (built once, on device)
    ham_nz(sys)        → snmux, snmuy, snmuz         (built once, on device)
    sphgrid(...)       → phi, theta, weights
    resfields_batch(…) → B_res[k], intens_epr[k]     (batched over all k)
    for each orientation k:
        for each B_res:
            endorfrq(…, _H0=H0, …)  → freqs, intens  (reuses device operators)
            bin freqs into freq_axis
    _lw_convolve(...)   → Gaussian broadening (skipped at <= 2 increments; range
                          padding with Options.PaddingMultiplier, salt.m:858-882)
    return freq_axis, spec
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torchspin._coupling import absent
from torchspin._linalg import eigh as _eigh, line_positions


from torchspin.endorfrq import endorfrq
from torchspin.endorfrq import (TPS_GRID_SIZE as _TPS_GRID_SIZE, TPS_GRID_SYMM as _TPS_GRID_SYMM,
                                _endor_tps_select, _n_electron_states, _tps_keep, _tps_option,
                                _tps_rates)
from torchspin.experiment import Experiment, Options
from torchspin.ham import ham
from torchspin.ham_nz import ham_nz
from torchspin.orisel import _orisel_weights
from torchspin.hamsymm import grid_symmetry
from torchspin.resfields_perturb import resfields_perturb, resfields_perturb_batch
from torchspin.sphgrid import sphgrid
from torchspin.spinsystem import SpinSystem

# Euler-angle fields of SpinSystem; the field-swept mode is not differentiable
# in them either.
_FRAME_FIELDS = ('gFrame', 'AFrame', 'DFrame', 'QFrame', 'eeFrame', 'nnFrame', 'sigmaFrame')


# Entries (orientation, resonance field) per batched eigh in the field-swept
# matrix path (memory permitting).  Module constant so that tests can check
# that the spectrum does not depend on it.
_ENDOR_BATCH_CAP = 512
# Fields spanning the resonance fields of a field sweep at which the level
# pairs are selected (union).
_FIELD_SWEPT_TPS_FIELDS = 5


def _salt_user_pairs(opt: Options, n_states: int) -> Optional[list]:
    """0-based level pairs from ``Options.Transitions``, ``None`` if not given."""
    if getattr(opt, 'Transitions', None) is None:
        return None
    from torchspin.pepper import _user_transitions
    return _user_transitions(opt.Transitions, n_states)[0]


def _fixed_field_transitions(
    sys: SpinSystem,
    ops: tuple,
    phi_arr: torch.Tensor,
    theta_arr: torch.Tensor,
    field_mT: float,
    orisel_w: torch.Tensor,
    f_lo: float,
    f_hi: float,
    threshold: float,
    use_perturb: bool,
    zero_field: bool = False,
    enhancement: bool = False,
    user_pairs: Optional[list] = None,
    tps: tuple = (_TPS_GRID_SYMM, _TPS_GRID_SIZE),
) -> tuple[torch.Tensor, torch.Tensor]:
    """ENDOR transition positions/intensities on the orientation grid.

    Returns ``(Pdat, Idat)`` as ``(n_trans, n_orient)`` tensors on the autograd
    graph when the spin system carries tensors that require grad — the
    layout of EasySpin's ``endorfrq`` output that ``salt.m`` feeds into grid
    interpolation and triangle/zone projection.  Each row is one transition
    followed smoothly across orientations: a ``(nucleus, mS)`` pair for the
    first-order perturbation path, an energy-level pair for the matrix path.
    ``Idat`` already carries the orientation-selection weight ``orisel_w``.
    Intensities are |<i|mu_perp|j>|^2 in (MHz/mT)^2 on both paths: the matrix
    path from the eigenvectors, the first-order path from EasySpin
    ``endorfrq_perturb.m``'s closed form summed over the row's 2I coinciding
    mI transitions (:func:`_first_order_weights`).

    ``zero_field`` (``field_mT = 0``, Options.ZeroField): H0 is diagonalized
    once and every row is a pair of degenerate level clusters, with the rate
    summed over its level pairs (basis invariant) and the position the
    difference of the cluster mean energies; intra-cluster pairs are dropped.
    ``enhancement`` (matrix path only; the caller never combines it with
    ``use_perturb``): intensities from the total moment ``mux/muy/muz``
    (hyperfine enhancement, EasySpin ``Opt.Enhancement``).

    Matrix paths: the level pairs are selected once, as in EasySpin endorfrq
    (``torchspin.endorfrq._endor_tps_select``: nuclear-moment rates summed
    over the coarse ``tps = (TPSGridSymm, TPSGridSize)`` grid, electronic pairs
    removed, rate ``> threshold * max``), independent of the orientation grid
    (0.9.14).  ``user_pairs`` (0-based, from ``Options.Transitions``) replaces
    the selection.  At zero field the same rule acts on the cluster pairs,
    without the electronic-pair removal (the levels are not grouped by
    electron spin at B = 0).
    """
    H0, mux, muy, muz, snmux, snmuy, snmuz = ops
    device = H0.device
    dt64 = torch.float64
    n_orient = phi_arr.shape[0]
    sin_t, cos_t = torch.sin(theta_arr), torch.cos(theta_arr)
    sin_p, cos_p = torch.sin(phi_arr), torch.cos(phi_arr)
    h_all = torch.stack([sin_t * cos_p, sin_t * sin_p, cos_t], dim=1)  # (M, 3)

    if use_perturb:
        # First-order perturbation theory (EasySpin Opt.Method='perturb1'):
        # freq = |mS * A@u + nuI * h|; each row carries the summed transition
        # moment of its 2I degenerate mI transitions (_first_order_weights).
        from torchspin.rotations import erot as _erot
        from torchspin.constants import NMAGN as _NMAGN, PLANCK as _PLANCK
        if sys.fullg:
            g_mat = sys.g[:3, :].to(dtype=dt64, device=device)
        else:
            g_diag = torch.diag(sys.g[0, :].to(dtype=dt64, device=device))
            Rg = torch.as_tensor(_erot(sys.gFrame[0, :]).T,
                                 dtype=dt64, device=device)
            g_mat = Rg @ g_diag @ Rg.T
        gn_all = h_all @ g_mat
        u_all = gn_all / gn_all.norm(dim=1, keepdim=True).clamp(min=1e-30)
        S_val = float(sys.S[0])
        mS_vals = torch.arange(S_val, -S_val - 0.5, -1.0, dtype=dt64, device=device)
        rows, row_w = [], []
        nuc_w = _first_order_weights(sys)
        for iNuc in range(sys.nNuclei):
            gn_i = float(sys.gn[iNuc])
            nuI = -gn_i * _NMAGN * (field_mT * 1e-3) / _PLANCK * 1e-6  # MHz
            if sys.fullA:
                A_i = sys.A[3 * iNuc: 3 * iNuc + 3, :].to(dtype=dt64, device=device)
            else:
                A_diag = torch.diag(sys.A[iNuc, :].to(dtype=dt64, device=device))
                R_A = torch.as_tensor(_erot(sys.AFrame[iNuc, :]).T,
                                      dtype=dt64, device=device)
                A_i = R_A @ A_diag @ R_A.T
            Ah = u_all @ A_i.T                                     # (M, 3)
            for mS_val in mS_vals.tolist():
                K = mS_val * Ah + nuI * h_all
                rows.append(K.norm(dim=1))
                row_w.append(nuc_w[iNuc])
        Pdat = torch.stack(rows, dim=0)                            # (T, M)
        w_rows = torch.tensor(row_w, dtype=dt64, device=device).unsqueeze(1)
        Idat = w_rows * orisel_w.to(dt64).unsqueeze(0)
    elif zero_field:
        # B = 0: one Hamiltonian, levels grouped into degenerate clusters
        from torchspin._zerofield import level_clusters, cluster_means
        E0, V0 = _eigh(H0)
        labels, first, onehot = level_clusters(E0)
        K = first.numel()
        ca, cb = torch.triu_indices(K, K, offset=1, device=device)
        Ebar = cluster_means(E0, onehot)
        P_c = (Ebar[cb] - Ebar[ca]).abs()                             # (nCP,)
        oh = onehot.to(device=device)
        nx = torch.stack([cos_t * cos_p, cos_t * sin_p, -sin_t], dim=1)
        ny = torch.stack([-sin_p, cos_p, torch.zeros_like(cos_p)], dim=1)
        V0h = V0.conj().T
        # operators in the eigenbasis (same basis for every orientation)
        sx_e = [V0h @ op @ V0 for op in (snmux, snmuy, snmuz)]
        mx = sum(nx[:, k].view(-1, 1, 1) * sx_e[k] for k in range(3))
        my = sum(ny[:, k].view(-1, 1, 1) * sx_e[k] for k in range(2))
        rate = ((mx.abs() ** 2 + my.abs() ** 2) / 2.0).real.to(dt64)  # (M, n, n)
        rate_c = oh.T.unsqueeze(0) @ rate @ oh.unsqueeze(0)            # (M, K, K) summed over clusters
        I_rows = rate_c[:, ca, cb]                                     # (M, nCP)
        Pdat = P_c.unsqueeze(1).expand(-1, n_orient).contiguous()
        Idat = I_rows.T.contiguous() * orisel_w.to(dt64).unsqueeze(0)
        # EasySpin endorfrq selection on the TPS grid, on cluster pairs
        tps_r = _tps_rates(ops, 0.0, *tps)[0]
        oh_c = oh.detach().to(dt64).cpu()
        rc = oh_c.T @ tps_r @ oh_c                                       # (K, K)
        Pm = torch.zeros(K, K, dtype=dt64)
        Pm[ca.cpu(), cb.cpu()] = P_c.detach().to(dt64).cpu()
        keep = _tps_keep(rc, Pm, Pm, (f_lo, f_hi), threshold, None)[ca.cpu(), cb.cpu()].to(device)
        Pdat, Idat = Pdat[keep], Idat[keep]
    else:
        # Matrix diagonalization: one row per selected level pair, selected
        # once as in EasySpin endorfrq (independent of the orientation grid).
        dim = H0.shape[0]
        if user_pairs is not None:
            pi_all = torch.tensor([p[0] for p in user_pairs], dtype=torch.long, device=device)
            pj_all = torch.tensor([p[1] for p in user_pairs], dtype=torch.long, device=device)
        else:
            sel = _endor_tps_select(ops, field_mT, freq_range=(f_lo, f_hi), threshold=threshold,
                                    n_electron_states=_n_electron_states(sys),
                                    grid_symm=tps[0], grid_size=tps[1])
            pi_all, pj_all = (t.to(device) for t in torch.nonzero(sel, as_tuple=True))
        n_pairs = pi_all.numel()
        bytes_per_entry = dim * dim * dim * 16 * 3
        batch = max(1, min(512, (100 * 1024 * 1024) // bytes_per_entry))
        P_rows = torch.empty((n_orient, n_pairs), dtype=dt64, device=device)
        I_rows = torch.empty((n_orient, n_pairs), dtype=dt64, device=device)
        for s in range(0, n_orient, batch):
            e = min(s + batch, n_orient)
            hz = h_all[s:e]
            nx = torch.stack([cos_t[s:e] * cos_p[s:e], cos_t[s:e] * sin_p[s:e], -sin_t[s:e]], dim=1)
            ny = torch.stack([-sin_p[s:e], cos_p[s:e], torch.zeros_like(cos_p[s:e])], dim=1)
            muzL = (hz[:, 0].view(-1, 1, 1) * mux + hz[:, 1].view(-1, 1, 1) * muy
                    + hz[:, 2].view(-1, 1, 1) * muz)
            if enhancement:
                # Total moment perpendicular to the field (hyperfine enhancement)
                ox, oy, oz = mux, muy, muz
            else:
                ox, oy, oz = snmux, snmuy, snmuz
            opx = (nx[:, 0].view(-1, 1, 1) * ox + nx[:, 1].view(-1, 1, 1) * oy
                   + nx[:, 2].view(-1, 1, 1) * oz)
            opy = ny[:, 0].view(-1, 1, 1) * ox + ny[:, 1].view(-1, 1, 1) * oy
            H_B = H0.unsqueeze(0) - field_mT * muzL
            E_b, V_b = _eigh(H_B)
            Vh = V_b.conj().transpose(1, 2)
            mx = torch.bmm(Vh, torch.bmm(opx, V_b))
            my = torch.bmm(Vh, torch.bmm(opy, V_b))
            P_rows[s:e] = line_positions(H_B, E_b, V_b, [mx, my])[:, pi_all, pj_all].abs()
            I_rows[s:e] = ((mx.abs() ** 2 + my.abs() ** 2) / 2.0)[:, pi_all, pj_all].real.to(dt64)
        Pdat = P_rows.T.contiguous()
        Idat = I_rows.T.contiguous() * orisel_w.to(dt64).unsqueeze(0)
        # Rows that never enter the window project to nothing (EasySpin keeps
        # them); dropping them only saves work.
        inwin = ((Pdat.detach() >= f_lo) & (Pdat.detach() <= f_hi)).any(dim=1)
        Pdat, Idat = Pdat[inwin], Idat[inwin]

    return Pdat, Idat



def _o3_lines(Pdat: torch.Tensor, Idat: torch.Tensor, weights: torch.Tensor, total_weight: float,
              freq_axis: torch.Tensor, df: float, lw_mhz) -> torch.Tensor:
    """Fixed-field spectrum of an isotropic system (one orientation, B86) or a single
    crystal (one orientation per site): every line
    (entry of ``Pdat``/``Idat``, NaN = outside the window) with amplitude
    ``I · w / sum(w)`` (the per-bin, orientation-averaged scale of the other paths).
    ``lw_mhz > 0``: bin-integrated Gaussian of FWHM ``lw_mhz`` at the exact position
    (EasySpin lisum1i template, min width df/100); ``lw_mhz = 0``: the line is split
    linearly between the two nearest points (centered bins, B85).  Differentiable in
    the positions, intensities and ``lw_mhz``."""
    from torchspin._projection import hat_points_t
    from torchspin.pepper_autograd import gaussian_bins_t
    n = freq_axis.shape[0]
    pos = Pdat.reshape(-1)
    amp = (Idat.reshape(Idat.shape[0], weights.numel()) * (weights / total_weight)).reshape(-1)
    ok = ~torch.isnan(pos.detach())
    pos, amp = pos[ok], amp[ok]
    lw = torch.as_tensor(lw_mhz, dtype=torch.float64, device=pos.device)
    if float(lw.detach()) > 0.0:
        return gaussian_bins_t(freq_axis, pos, lw * torch.ones_like(pos), amp, df / 100.0)
    f0 = float(freq_axis[0])
    return hat_points_t(n, (pos - f0) / df, amp)


def _has_zfs(sys: SpinSystem) -> bool:
    """S > 1/2 with D or Stevens terms (or a D that gradients are wanted for)."""
    if all(float(v) < 1.0 for v in sys.S):
        return False
    terms = [sys.D, *(sys.B if isinstance(sys.B, (list, tuple)) else [sys.B])]
    return any(t is not None and (t.requires_grad or bool(torch.any(t != 0)))
               for t in (torch.as_tensor(v) if v is not None else None for v in terms))


# largest Hilbert space that is sent to diagonalization because of a large hyperfine coupling
_MAX_SECOND_ORDER_DIM = 64
_MAX_SECOND_ORDER_SHIFT = 0.02   # MHz


def _second_order_matters(sys: SpinSystem, exp) -> bool:
    """Whether the second-order hyperfine shift of an ENDOR line, about
    ``A^2 / (4 nu_e)``, exceeds ``_MAX_SECOND_ORDER_SHIFT`` (A of about 28 MHz at X band).
    The line width plays no part, so changing it never changes the method.
    Spin systems too large to diagonalize quickly keep first order, with a warning."""
    from torchspin.constants import BMAGN, PLANCK
    if sys.nElectrons != 1 or sys.nNuclei == 0 or sys.A is None:
        return False
    A = torch.as_tensor(sys.A).detach().to(torch.float64)
    A_max = float(torch.linalg.matrix_norm(A.reshape(-1, 3, 3), ord=2).max()) if sys.fullA else float(A.abs().max())
    if getattr(exp, 'is_fixed_field', False):
        g = torch.as_tensor(sys.g).detach().to(torch.float64)
        g_min = float(torch.linalg.svdvals(g).min()) if sys.fullg else float(g.abs().min())
        nu_e = g_min * BMAGN * float(exp.Field) * 1e-3 / PLANCK / 1e6
    else:
        nu_e = float(exp.mwFreq) * 1e3
    shift = A_max ** 2 / (4.0 * nu_e) if nu_e > 0 else 0.0
    if shift <= _MAX_SECOND_ORDER_SHIFT:
        return False
    dim = math.prod(int(round(2 * float(v) + 1)) for v in [*sys.S, *sys.I])
    if dim <= _MAX_SECOND_ORDER_DIM:
        return True
    if shift > 0.1:
        import warnings
        warnings.warn(f'salt: first-order ENDOR theory misplaces lines by up to about {shift:.2g} MHz for this '
                      "hyperfine coupling. Options.Transitions='all' diagonalizes the Hamiltonian instead (slow for "
                      'this many nuclei); or leave out the nuclei whose lines are outside the range.',
                      UserWarning, stacklevel=3)
    return False


def _first_order_weights(sys: SpinSystem) -> list[float]:
    """Per-nucleus ENDOR intensity of one first-order ``(nucleus, mS)`` row.

    EasySpin ``endorfrq_perturb.m`` gives the transition mI-1 <-> mI of nucleus
    i (lower level index m = 1..2I) the intensity
    ``(pre_i * sqrt(m (2I+1-m)) / 2)^2 / (2I+1) * prod(2I+1)`` with
    ``pre_i = gn_i * nmagn / planck * 1e-9`` (MHz/mT), the same
    |<i|mu_perp|j>|^2 (MHz/mT)^2 scale as the matrix path.  At first order
    without Q these 2I transitions coincide, so one row carries their sum,
    ``pre_i^2 / 4 * 2 I (I+1) / 3 * prod(2I+1)``.  As in EasySpin's
    perturbation code, ``gnscale`` is not applied (nor is it to the Larmor
    frequencies of this path).
    """
    from torchspin.constants import NMAGN, PLANCK
    I_all = [float(v) for v in sys.I]
    n_states = math.prod(2.0 * i + 1.0 for i in I_all)
    out = []
    for gn_i, I_i in zip(sys.gn, I_all):
        pre = float(gn_i) * NMAGN / PLANCK * 1e-9                  # MHz/mT
        out.append(pre ** 2 / 4.0 * 2.0 * I_i * (I_i + 1.0) / 3.0 * n_states)
    return out


def _project_powder(
    Pdat: torch.Tensor,
    Idat: torch.Tensor,
    grid_sym: str,
    N_coarse: int,
    N_interp: int,
    theta_sym: torch.Tensor,
    x_lo: float,
    dx: float,
    n_points: int,
    verbosity: int = 0,
) -> torch.Tensor:
    """Powder average by grid interpolation and triangle/zone projection.

    Port of the disordered-sample branch of EasySpin ``salt.m``: each
    transition slot is (optionally) interpolated from the ``N_coarse`` grid
    to ``(N_coarse-1)*N_interp+1`` knots, then projected onto the frequency
    axis with ``projecttriangles`` (``projectzones`` for axial grids).  As in
    EasySpin, interpolation is switched off when any slot has a missing
    orientation (NaN).  All stages are the torch implementations shared with
    :mod:`torchspin.pepper_autograd`, so the result stays on the autograd
    graph.  Returns a spectral density (per MHz).
    """
    from torchspin.pepper import _facets
    from torchspin.pepper_autograd import _interp_slots_t, projecttriangles_t, projectzones_t

    n_trans, n_orient = Pdat.shape
    dev = Pdat.device
    any_nan = bool(torch.isnan(Pdat.detach()).any())
    do_interp = (N_interp > 1) and (not any_nan) and (n_orient > 1)
    if do_interp:
        nfKnots = (N_coarse - 1) * N_interp + 1
        _, theta_f, _, _ = sphgrid(grid_sym, nfKnots)
        N_final, theta_final = nfKnots, theta_f
        P_f = _interp_slots_t(Pdat, grid_sym, N_coarse, nfKnots, 'pos')
        I_f = _interp_slots_t(Idat, grid_sym, N_coarse, nfKnots, 'val')
    else:
        N_final, theta_final = N_coarse, theta_sym
        P_f, I_f = Pdat, Idat
    I_f = torch.where(I_f < 0.0, torch.zeros_like(I_f), I_f)   # interpolation underswing (EasySpin)
    tri_idx, facet_w = _facets(grid_sym, N_final, theta_final)
    if verbosity >= 1:
        kind = 'segments' if tri_idx is None else 'triangles'
        n_fac = len(facet_w) if tri_idx is None else len(tri_idx)
        print(f"  salt: {kind} projection, {n_fac} facets, {n_trans} transitions"
              f"{f', interpolation factor {N_interp}' if do_interp else ''}")
    facet_w_t = torch.as_tensor(np.asarray(facet_w, dtype=float), dtype=torch.float64, device=dev)
    if tri_idx is None:
        return projectzones_t(P_f, I_f, facet_w_t, x_lo, dx, n_points)
    return projecttriangles_t(torch.as_tensor(np.asarray(tri_idx), dtype=torch.long, device=dev), facet_w_t,
                              P_f, I_f, x_lo, dx, n_points)


def salt(
    sys: SpinSystem,
    exp: Experiment,
    opt: Optional[Options] = None,
    freq_range: Optional[tuple[float, float]] = None,
    n_points: int = 512,
    lw_mhz: float | torch.Tensor = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Field-swept ENDOR powder spectrum (frequency domain).

    Parameters
    ----------
    sys:
        Spin system.  Must contain at least one nucleus.
    exp:
        Experimental parameters.  ``exp.mwFreq`` (GHz) and ``exp.Range``
        (mT, EPR sweep range) are used to locate EPR resonance fields.
    opt:
        Computational options.  Defaults to ``Options()``.
        ``GridSize`` is an int ``N`` or ``[N, Ninterp]`` as in EasySpin: in
        fixed-field mode the transitions are followed across the ``N``-knot
        grid, interpolated ``Ninterp``-fold and projected onto the frequency
        axis (``projecttriangles``/``projectzones``), so coarse grids give
        smooth powder patterns.  Set ``opt.device='cuda'`` for GPU acceleration.
        On the matrix paths the level pairs are selected once, as in EasySpin
        endorfrq (``Threshold`` on the nuclear-moment rates summed over the
        ``TPSGridSymm``/``TPSGridSize`` grid, electronic pairs removed; at 5
        fields spanning the sweep in field-swept mode), independent of
        ``GridSize``; ``Transitions`` replaces the selection (0.9.14).
    freq_range:
        ``(f_lo, f_hi)`` in MHz for the ENDOR frequency axis.  If ``None``,
        the range is set to ``[0, 2 * mwFreq * 1e3]`` (i.e. 0 to 2× the
        microwave frequency).
    n_points:
        Number of points in the frequency axis.  Default 512.
    lw_mhz:
        Gaussian FWHM (MHz) for the ENDOR lineshape convolution.  Default 0.1.
        As in EasySpin (salt.m:899-911), a width of at most two frequency
        increments is not convolved: the spectrum is returned unbroadened.

    Returns
    -------
    freq_axis:
        Frequency axis in MHz, shape ``(n_points,)``.
    spec:
        ENDOR spectrum, shape ``(n_points,)``.  Line intensities are
        ``abs(<i|mu_perp|j>)**2`` in (MHz/mT)^2 on every path (first-order perturbation
        theory for one electron with small A and without Q or D, matrix diagonalization
        otherwise).
        In fixed-field mode this is the per-bin, orientation-averaged amplitude,
        EasySpin's ``salt`` output times ``dx / (8 pi^2)`` (``dx`` = bin width, MHz).

    Raises
    ------
    ValueError
        If the spin system contains no nuclei, a set of equivalent
        nuclei (``Sys.n > 1``) or orbital angular momenta (``Sys.L``), as in
        EasySpin; or if ``Sys.Ham`` is combined with an explicit perturbation
        method (``Options.Method='perturb'``, ``'perturb1'``, ``'perturb2'``).

    Notes
    -----
    **Deliberate deviation (Sys.Ham).** EasySpin's salt rejects every
    ``Sys.Ham*`` term (salt.m:132).  torchspin simulates them: a spin system
    with any ``Sys.Ham`` entry is always sent to the matrix paths (resonance
    fields by ``resfields_batch`` in the field-swept mode, ENDOR transitions by
    diagonalizing ``ham()``), which include the zero-field (lB = 0) and
    linear-in-field (lB = 1, e.g. ``Ham110``/``Ham112``) terms exactly.  The
    first-order perturbation paths build the Zeeman term from ``Sys.g`` alone,
    which is zero when the linear Zeeman term is given as ``Ham110``/``Ham112``.
    Field-quadratic and cubic terms (lB >= 2) are dropped, as in
    :func:`pepper` with the default ``Options.QuadraticZeeman=False``
    (``QuadraticZeeman=True`` raises).  See KNOWN_LIMITATIONS.md.
    """
    from torchspin.autograd import inputs_to_cpu
    sys, exp = inputs_to_cpu(sys), inputs_to_cpu(exp)
    if sys.nNuclei == 0:
        raise ValueError("salt: spin system must contain at least one nucleus.")
    # EasySpin salt.m:135-136 rejects sets of equivalent nuclei; the ENDOR
    # paths below treat every entry of Nucs as a single nucleus.
    if any(int(k) > 1 for k in (sys.n or [])):
        raise ValueError(
            "salt does not support sets of equivalent nuclei (Sys.n>1).")
    # EasySpin salt.m:133 rejects orbital angular momenta. The first-order
    # path ignores Sys.L entirely (B45), and the matrix ENDOR path is not
    # validated for spin-orbit systems.
    if sys.L is not None and any(float(l) != 0.0 for l in sys.L):
        raise ValueError("salt does not support Sys.L.")
    # Higher-order Zeeman terms (Sys.Ham, EasySpin's MO_present: any Ham entry
    # given). EasySpin salt.m:132 rejects them; torchspin routes such systems to
    # the matrix paths, which use ham() (zero-field and linear-in-B Ham terms
    # included). The first-order ENDOR path and the field-swept perturbation
    # resonance search build the Zeeman term from Sys.g only, which is zero
    # when Ham110/Ham112 carry it (B35), so they are bypassed.
    ham_present = bool(sys.Ham)
    if ham_present and str(getattr(opt, 'Method', 'matrix')).startswith('perturb'):
        raise ValueError(
            f"salt: Options.Method='{opt.Method}' cannot treat Sys.Ham terms (perturbation "
            "theory uses Sys.g only); use the default Method='matrix'.")
    # salt treats single-electron systems without quadrupole coupling by
    # perturbation theory (EPR fields and ENDOR), built from the tensors.
    if (getattr(sys, 'H0Extra', None) is not None and sys.nElectrons == 1):
        from torchspin.spinsystem import _reject_h0extra
        _reject_h0extra(sys, 'salt (single-electron perturbation path)')

    if opt is None:
        opt = Options()
    from torchspin.experiment import require_positive_field
    # Exp.Field = 0 (Options.ZeroField): zero-field ENDOR, degenerate levels summed in clusters
    zero_field = require_positive_field(exp, opt)
    # Hyperfine enhancement needs the matrix ENDOR path: it bypasses the
    # automatic first-order perturbation shortcut below.
    enhancement = bool(getattr(opt, 'Enhancement', False))
    # Options.Transitions (EasySpin Opt.Transitions, passed on to endorfrq):
    # user level pairs replace the automatic selection; matrix paths only.
    use_user_pairs = getattr(opt, 'Transitions', None) is not None
    tps = (_tps_option(opt, 'TPSGridSymm'), _tps_option(opt, 'TPSGridSize'))

    from torchspin.ham_ezho import check_quadratic_zeeman_unsupported
    check_quadratic_zeeman_unsupported(sys, opt, 'salt')

    # ── Frequency axis ─────────────────────────────────────────────────────
    if freq_range is None:
        f_lo, f_hi = 0.0, 2.0 * exp.mwFreq * 1e3  # MHz
    else:
        f_lo, f_hi = float(freq_range[0]), float(freq_range[1])

    device = torch.device(opt.device)
    freq_axis = torch.linspace(f_lo, f_hi, n_points, dtype=torch.float64, device=device)
    spec = torch.zeros(n_points, dtype=torch.float64, device=device)
    df = (f_hi - f_lo) / (n_points - 1)  # MHz per point

    # ── ENDOR method ───────────────────────────────────────────────────────
    # First-order theory leaves out the zero-field splitting, which tilts and mixes the
    # electron states for S > 1/2, and the second-order hyperfine shift (B169).
    zfs_present = _has_zfs(sys)
    first_order_ok = (sys.nElectrons == 1
                      and absent(sys.Q)
                      and not enhancement and not ham_present and not use_user_pairs
                      and not zfs_present
                      and not _second_order_matters(sys, exp))

    # ── Sample type ────────────────────────────────────────────────────────
    crystal = getattr(exp, 'CrystalSymmetry', None) is not None or getattr(exp, 'MolFrame', None) is not None
    for name in ('Ordering', 'Orientations'):
        if getattr(exp, name, None) is not None:
            raise NotImplementedError(f'salt does not support Experiment.{name}.')
    if getattr(exp, 'SampleFrame', None) is not None and not crystal:
        import warnings
        warnings.warn("salt: Experiment.SampleFrame has no effect on a powder. For a single crystal, set "
                      "Experiment.CrystalSymmetry (e.g. 'P1') or Experiment.MolFrame.", UserWarning, stacklevel=2)
    if crystal and zero_field:
        raise NotImplementedError('salt: Options.ZeroField is not supported for single crystals.')

    # ── Grid symmetry ──────────────────────────────────────────────────────
    grid_sym = opt.GridSymmetry
    R_sym2mol = torch.eye(3, dtype=torch.float64)
    if grid_sym in ('auto', ''):
        # grid valid along the differentiated parameterization (B1)
        grid_sym, R_sym2mol = grid_symmetry(sys)
    if zero_field and grid_sym == 'O3':
        # no one-orientation shortcut at zero field: average B1 over a real grid
        grid_sym, R_sym2mol = 'D2h', torch.eye(3, dtype=torch.float64)
    # GridSize: int N → compute + project at N knots; [N1, Ni] → compute at
    # N1 knots, interpolate to (N1-1)*Ni+1 knots before projection (EasySpin).
    N_coarse = opt.grid_size_coarse
    N_interp = opt.grid_size_interp
    phi_arr, theta_arr, weights_arr, vecs_sym_c = sphgrid(grid_sym, N_coarse)
    theta_sym = theta_arr.clone()          # symmetry-frame polar angles
    if vecs_sym_c.shape[0] != 3:
        vecs_sym_c = vecs_sym_c.T          # (3, n_orient), symmetry frame

    # Apply symmetry-frame rotation if needed
    if not torch.allclose(R_sym2mol, torch.eye(3, dtype=torch.float64), atol=1e-10):
        sin_t = torch.sin(theta_arr)
        v_sym = torch.stack(
            [sin_t * torch.cos(phi_arr), sin_t * torch.sin(phi_arr), torch.cos(theta_arr)],
            dim=1,
        )
        v_mol = (R_sym2mol.T @ v_sym.T).T
        theta_arr = torch.acos(v_mol[:, 2].clamp(-1.0, 1.0))
        phi_arr   = torch.atan2(v_mol[:, 1], v_mol[:, 0])

    if crystal:
        # one orientation per symmetry-related site (and sample orientation), averaged as in
        # pepper; the grid above is not used (B170)
        from torchspin.sitetransforms import crystal_orientations
        angles = torch.as_tensor(crystal_orientations(exp.SampleFrame, exp.CrystalSymmetry, exp.MolFrame),
                                 dtype=torch.float64)
        phi_arr, theta_arr = angles[:, 0], angles[:, 1]
        weights_arr = torch.full_like(phi_arr, 4.0 * math.pi / phi_arr.shape[0])

    n_orient = phi_arr.shape[0]
    total_weight = weights_arr.sum().item()

    # ── Build operators once and move to target device ─────────────────────
    H0, mux, muy, muz = ham(sys, B0=None)
    snmux, snmuy, snmuz = ham_nz(sys, B0=None)

    H0    = H0.to(device)
    mux   = mux.to(device)
    muy   = muy.to(device)
    muz   = muz.to(device)
    snmux = snmux.to(device)
    snmuy = snmuy.to(device)
    snmuz = snmuz.to(device)

    phi_arr     = phi_arr.to(device)
    theta_arr   = theta_arr.to(device)
    weights_arr = weights_arr.to(device)

    if opt.Verbosity >= 1:
        print(f"salt: {n_orient} orientations, device={opt.device}, "
              f"freq=[{f_lo:.1f},{f_hi:.1f}] MHz")

    # ── Phase 1: EPR resonance fields via vectorized perturbation theory ────
    # Fixed-field mode (EasySpin salt semantics): every orientation
    # contributes at exp.Field; optional orientation selection via
    # exp.ExciteWidth + exp.mwFreq (Gaussian weight on the offset between
    # the effective EPR frequency and the spectrometer frequency).
    fixed_field_mode = getattr(exp, 'is_fixed_field', False)
    if fixed_field_mode:
        B_fixed = torch.tensor([float(exp.Field)], dtype=torch.float64,
                               device=device)
        excite_w = getattr(exp, 'ExciteWidth', None)
        if excite_w is not None and exp.mwFreq is not None:
            # Exact orientation selection, EasySpin orisel.m (shared with
            # torchspin.orisel): diagonalize H(Field) per orientation, weight
            # each level pair by TransitionRate * exp(-2*xi^2) with
            # xi = (freq - mwFreq) / GammaWidth,
            # GammaWidth^2 = (HStrain_proj^2 + ExciteWidth^2) / (2 log2).
            W_os, E_b, u_idx, v_idx = _orisel_weights(
                H0, mux, muy, muz, phi_arr, theta_arr, float(exp.Field),
                exp.mwFreq * 1e3, float(excite_w), HStrain=sys.HStrain)
            if zero_field:
                # pairs inside a degenerate cluster have no basis-independent
                # rate (and zero frequency): leave them out; the sum over the
                # pairs between two clusters is basis invariant
                from torchspin._zerofield import level_clusters
                _lab = level_clusters(E_b[0])[0]
                W_os = W_os * (_lab[u_idx] != _lab[v_idx]).to(W_os.dtype)
            orisel_w = W_os.sum(dim=1)  # (M,)
        else:
            orisel_w = torch.ones(n_orient, dtype=torch.float64,
                                  device=device)
        # ── Powder average by interpolation + projection (EasySpin salt.m) ──
        # Every orientation contributes at the same field, so transitions can
        # be followed across the grid and projected as tents/segments instead
        # of being binned as sticks.  Isotropic (single-orientation) systems take
        # exact-position line templates (_o3_lines, B86); stick binning is kept for
        # the field-swept mode below.
        if zero_field and not (grid_sym != 'O3' and n_orient > 2):
            raise ValueError('salt: Options.ZeroField needs a powder grid with more than two '
                             'orientations (increase Options.GridSize).')
        if grid_sym != 'O3' and n_orient > 2 and not crystal:
            _perturb_ok = first_order_ok
            if zero_field:
                if enhancement:
                    raise NotImplementedError(
                        "salt: Options.Enhancement=True is not supported together with "
                        "Options.ZeroField=True (zero-field ENDOR uses the nuclear-only rates).")
                if use_user_pairs:
                    raise NotImplementedError(
                        "salt: Options.Transitions is not supported together with "
                        "Options.ZeroField=True (zero-field lines are pairs of degenerate clusters).")
                # first-order ENDOR theory needs a quantizing field
                Pdat, Idat = _fixed_field_transitions(
                    sys, (H0, mux, muy, muz, snmux, snmuy, snmuz),
                    phi_arr, theta_arr, 0.0, orisel_w,
                    f_lo, f_hi, float(opt.Threshold), False, zero_field=True, tps=tps,
                )
            else:
                Pdat, Idat = _fixed_field_transitions(
                    sys, (H0, mux, muy, muz, snmux, snmuy, snmuz),
                    phi_arr, theta_arr, float(exp.Field), orisel_w,
                    f_lo, f_hi, float(opt.Threshold), _perturb_ok,
                    enhancement=enhancement, user_pairs=_salt_user_pairs(opt, H0.shape[0]), tps=tps,
                )
            # EasySpin Opt.OriThreshold: orientations outside the excitation
            # window are not computed (NaN), which also disables interpolation.
            if excite_w is not None and exp.mwFreq is not None:
                w_d = orisel_w.detach()
                ori_thr = float(getattr(opt, 'OriThreshold', 1e-4))
                if float(w_d.max()) > 0 and ori_thr > 0:
                    drop = ((w_d / w_d.max()) < ori_thr).unsqueeze(0).expand_as(Pdat)
                    Pdat = torch.where(drop, torch.full_like(Pdat, float('nan')), Pdat)
            if zero_field:
                dens = _project_powder(
                    Pdat, Idat, grid_sym, N_coarse, N_interp, theta_sym,
                    f_lo, df, n_points, verbosity=opt.Verbosity,
                )
            else:
                dens = _project_powder(
                    Pdat, Idat, grid_sym, N_coarse, N_interp, theta_sym,
                    f_lo, df, n_points, verbosity=opt.Verbosity,
                )
            # Density (per MHz, solid angle 4π) → per-bin, orientation-averaged
            # amplitude, the same scale as the stick-binning path.
            spec = dens * (df / (4.0 * math.pi))
            if float(torch.as_tensor(lw_mhz).detach()) > 0.0:
                # salt.m:899-911: a Gaussian of at most two increments with
                # harmonic 0 is not convolved (a skipped tensor width stays in
                # the graph with zero gradient)
                from torchspin.pepper import _lw_convolve
                from torchspin.pepper_autograd import _conv_t
                spec = _lw_convolve(spec, df, lw_mhz, 0.0, 0, conv=_conv_t,
                                    pad_multiplier=opt.PaddingMultiplier)
            # B77: exact +0.0 on every differentiable grad input, so that no
            # ENDOR line in freq_range gives zero gradients instead of a
            # detached spectrum (the Euler frames are on the graph since 0.9.17,
            # B3; gnscale, Exp.Field/mwFreq/ExciteWidth are read as floats and
            # are not connected: they still raise)
            from torchspin.autograd import connect_inputs
            spec = connect_inputs(spec, sys, ('g', 'A', 'A_', 'Q', 'sigma', 'HStrain') + _FRAME_FIELDS, lw_mhz)
            return freq_axis.cpu(), spec.cpu()

        # Isotropic (O3: one orientation) fixed-field systems (B86, 0.9.36): the
        # transitions at the single orientation are computed on the graph and every
        # line enters as a bin-integrated Gaussian of width lw at its exact position
        # (pepper's O3 template path); lw = 0 splits each line linearly between the
        # two nearest points (the centered convention of the projection, B85).  Before,
        # they went through the stick paths below (.item(), nearest-bin rounding):
        # not differentiable, and a stick spectrum convolved afterwards.
        if grid_sym == 'O3' or crystal:
            _perturb_ok = first_order_ok
            Pdat, Idat = _fixed_field_transitions(
                sys, (H0, mux, muy, muz, snmux, snmuy, snmuz),
                phi_arr, theta_arr, float(exp.Field), orisel_w,
                f_lo, f_hi, float(opt.Threshold), _perturb_ok,
                enhancement=enhancement, user_pairs=_salt_user_pairs(opt, H0.shape[0]), tps=tps,
            )
            spec = _o3_lines(Pdat, Idat, weights_arr, total_weight, freq_axis, df, lw_mhz)
            from torchspin.autograd import connect_inputs
            spec = connect_inputs(spec, sys, ('g', 'A', 'A_', 'Q', 'sigma', 'HStrain') + _FRAME_FIELDS, lw_mhz)
            return freq_axis.cpu(), spec.cpu()
        B_res_all  = [B_fixed] * n_orient
        intens_all = [orisel_w[k:k + 1] for k in range(n_orient)]
    elif any(t is not None and torch.is_tensor(t) and t.requires_grad
             for t in (sys.g, sys.A, sys.D, sys.Q, getattr(sys, 'ee', None),
                       *(sys.Ham or {}).values(),
                       *(getattr(sys, f, None) for f in _FRAME_FIELDS))):
        # Sys.Ham coefficients count too: a Ham system takes this path (B35)
        # and would otherwise return a silently partial gradient.
        raise NotImplementedError('salt: the field-swept (Experiment.Range) ENDOR mode bins sticks and is not '
                                  'differentiable; use the fixed-field mode (Experiment.Field) for gradients.')
    elif sys.nElectrons == 1 and not ham_present and not zfs_present:
        B_res_all, intens_all = resfields_perturb_batch(
            sys, phi_arr, theta_arr, exp, opt
        )
    else:
        from torchspin.resfields_batch import resfields_batch
        from torchspin.experiment import auto_batch_size
        batch_size = auto_batch_size(opt.BatchSize, H0.shape[0], n_orient)
        B_res_all  = [None] * n_orient
        intens_all = [None] * n_orient
        # Infinite temperature: the polarization is shared among the nuclear
        # sublevels, 1/prod(2I+1), as in EasySpin (resfields.m:1265-1266) and in
        # resfields_perturb_batch (B44).  resfields_batch applies it only when
        # given sys, which would also compute (and validate) strain widths that
        # salt does not use, so it is applied here.  At finite temperature the
        # Boltzmann populations over the full space already include it.
        if exp.Temperature is not None and exp.Temperature > 0:
            nuc_pol = 1.0
        else:
            nuc_pol = 1.0
            for I in getattr(sys, 'I', []):
                nuc_pol /= (2 * I + 1)  # 1/prod(2I+1)
        for batch_idx in range((n_orient + batch_size - 1) // batch_size):
            s = batch_idx * batch_size
            e = min(s + batch_size, n_orient)
            B_list, I_list, _ = resfields_batch(
                H0, mux, muy, muz, phi_arr[s:e], theta_arr[s:e], exp, opt, sys=None
            )
            for j, (B_res, intens_epr) in enumerate(zip(B_list, I_list)):
                B_res_all[s + j]  = B_res
                intens_all[s + j] = (intens_epr * nuc_pol
                                     if intens_epr is not None else None)

    # ── Phase 2: ENDOR computation ─────────────────────────────────────────
    # For single-electron systems without quadrupole coupling, use fast
    # first-order perturbation theory (matching MATLAB Opt.Method='perturb1'):
    #   freq = |K_i(mS)| where K_i = mS * A_i@u + nuI_i * h   [vectorized]
    #   intensity = EasySpin perturb1 transition moment summed over the
    #               mI manifold (_first_order_weights), (MHz/mT)^2
    # This replaces batched eigh on the full Hilbert space.
    _use_perturb_endor = first_order_ok

    if _use_perturb_endor:
        # Fully vectorized first-order perturbation theory ENDOR.
        # Matches MATLAB Opt.Method='perturb1': freq = |K_i(mS)|, intensity
        # from _first_order_weights (same scale as the matrix path).
        # No eigh — all ops are O(N_flat × n_nuc × n_mS).
        from torchspin.rotations import erot as _erot
        from torchspin.constants import NMAGN as _NMAGN, PLANCK as _PLANCK
        dt64 = torch.float64
        dev = device

        # g matrix (3×3)
        if sys.fullg:
            g_mat = sys.g[:3, :].to(dtype=dt64, device=dev)
        else:
            g_diag = torch.diag(sys.g[0, :].to(dtype=dt64, device=dev))
            Rg = torch.as_tensor(
                _erot(sys.gFrame[0, :]).T, dtype=dt64, device=dev
            )
            g_mat = Rg @ g_diag @ Rg.T

        # Field direction vectors for all orientations: (M, 3)
        sin_t = torch.sin(theta_arr.to(dtype=dt64, device=dev))
        cos_t = torch.cos(theta_arr.to(dtype=dt64, device=dev))
        h_all = torch.stack([
            sin_t * torch.cos(phi_arr.to(dtype=dt64, device=dev)),
            sin_t * torch.sin(phi_arr.to(dtype=dt64, device=dev)),
            cos_t,
        ], dim=1)
        # Effective g direction: u = g^T h / |g^T h|
        gn_all  = h_all @ g_mat
        u_all   = gn_all / gn_all.norm(dim=1, keepdim=True).clamp(min=1e-30)

        S_val = float(sys.S[0])
        mS_vals = torch.arange(
            S_val, -S_val - 0.5, -1.0, dtype=dt64, device=dev
        )  # (n_mS,)

        # Flatten valid (orientation, B_res) pairs into arrays
        _flat_idx  = []   # orientation index
        _flat_B    = []   # EPR field (mT)
        _flat_wamp = []   # w_k * amp_epr
        for k in range(n_orient):
            B_res = B_res_all[k]
            if B_res is None or B_res.numel() == 0:
                continue
            w_k   = weights_arr[k].item()
            I_epr = intens_all[k]
            for b_idx in range(B_res.numel()):
                amp = float(I_epr[b_idx].item())
                if amp > 0.0:
                    _flat_idx.append(k)
                    _flat_B.append(float(B_res[b_idx].item()))
                    _flat_wamp.append(w_k * amp)

        if _flat_B:
            idx_t  = torch.tensor(_flat_idx, dtype=torch.long, device=dev)
            B_flat = torch.tensor(_flat_B, dtype=dt64, device=dev)       # (N,)
            w_flat = torch.tensor(_flat_wamp, dtype=dt64, device=dev)    # (N,)
            N_flat = idx_t.shape[0]
            h_flat = h_all[idx_t]   # (N, 3) — field direction
            u_flat = u_all[idx_t]   # (N, 3) — effective g direction

            # Per-nucleus vectorized accumulation
            nuc_w = _first_order_weights(sys)
            for iNuc in range(sys.nNuclei):
                gn_i = float(sys.gn[iNuc])
                # Nuclear Larmor (MHz): nuI = -gn * NMAGN * B[T] / PLANCK * 1e-6
                nuI_flat = -gn_i * _NMAGN * (B_flat * 1e-3) / _PLANCK * 1e-6  # (N,)

                # A tensor for nucleus i
                if sys.fullA:
                    A_i = sys.A[3*iNuc: 3*iNuc+3, :].to(dtype=dt64, device=dev)
                else:
                    A_diag = torch.diag(sys.A[iNuc, :].to(dtype=dt64, device=dev))
                    R_A = torch.as_tensor(
                        _erot(sys.AFrame[iNuc, :]).T,
                        dtype=dt64,
                        device=dev,
                    )
                    A_i = R_A @ A_diag @ R_A.T

                # Hyperfine field vector: Ah[n] = A_i @ u[n]  (N, 3)
                Ah_flat = u_flat @ A_i.T   # (N, 3)

                for mS_val in mS_vals.tolist():
                    # K = mS * A@u + nuI * h  (N, 3)
                    K_flat = (mS_val * Ah_flat
                              + nuI_flat.unsqueeze(1) * h_flat)  # (N, 3)
                    freq_flat = K_flat.norm(dim=1)               # (N,) MHz

                    # Scatter into frequency axis
                    mask = (freq_flat >= f_lo) & (freq_flat <= f_hi)
                    if mask.any():
                        bins = ((freq_flat[mask] - f_lo) / df
                                ).round().long().clamp(0, n_points - 1)
                        spec.scatter_add_(0, bins, nuc_w[iNuc] * w_flat[mask])

        if opt.Verbosity >= 2:
            print(f"  salt: {N_flat} (orientation, B) pairs, perturb1 ENDOR")
    else:
        # Matrix diagonalization path: batched eigh on full Hilbert space.
        # Adaptive batch size: target ~100 MB per bmm
        dim = H0.shape[0]
        n_pairs_est = dim * (dim - 1) // 2
        bytes_per_entry = dim * max(n_pairs_est, 1) * 16 * 2
        _BATCH_ENDOR = max(1, min(_ENDOR_BATCH_CAP, (100 * 1024 * 1024) // bytes_per_entry))

    # Build flat lists (used only by the matrix-diagonalization path below)
    flat_phi   = []
    flat_theta = []
    flat_B     = []
    flat_w_amp = []   # w_k * amp_epr (orientation weight × EPR intensity)

    if not _use_perturb_endor:
        for k in range(n_orient):
            B_res = B_res_all[k]
            if B_res is None or B_res.numel() == 0:
                continue
            w_k   = weights_arr[k].item()
            phi_k = phi_arr[k].item()
            th_k  = theta_arr[k].item()
            I_epr = intens_all[k]
            for b_idx in range(B_res.numel()):
                amp = I_epr[b_idx].item()
                if amp > 0.0:
                    flat_phi.append(phi_k)
                    flat_theta.append(th_k)
                    flat_B.append(B_res[b_idx].item())
                    flat_w_amp.append(w_k * amp)

    if flat_B and not _use_perturb_endor:
        flat_phi_t = torch.tensor(flat_phi, dtype=torch.float64, device=device)
        flat_theta_t = torch.tensor(flat_theta, dtype=torch.float64, device=device)
        flat_B_t = torch.tensor(flat_B, dtype=torch.float64, device=device)
        flat_w_amp_t = torch.tensor(flat_w_amp, dtype=torch.float64, device=device)
        N_flat = flat_B_t.shape[0]

        # Level pairs, selected once per sweep (same for every entry) as in
        # EasySpin endorfrq, at fields spanning the resonance fields: a pair
        # is kept if it is selected at any of them (0.9.14).  Before, the
        # threshold was applied per (entry, pair) relative to the maximum of
        # each memory-sized batch, so the spectrum depended on the batch size.
        user_pairs = _salt_user_pairs(opt, dim)
        if user_pairs is not None:
            pi_all = torch.tensor([p[0] for p in user_pairs], dtype=torch.long, device=device)
            pj_all = torch.tensor([p[1] for p in user_pairs], dtype=torch.long, device=device)
        else:
            B_lo, B_hi = float(flat_B_t.min()), float(flat_B_t.max())
            sel = torch.zeros(dim, dim, dtype=torch.bool)
            for B_k in sorted(set(np.linspace(B_lo, B_hi, _FIELD_SWEPT_TPS_FIELDS).tolist())):
                sel |= _endor_tps_select((H0, mux, muy, muz, snmux, snmuy, snmuz), B_k,
                                         freq_range=(f_lo, f_hi), threshold=float(opt.Threshold),
                                         n_electron_states=_n_electron_states(sys),
                                         grid_symm=tps[0], grid_size=tps[1])
            pi_all, pj_all = (t.to(device) for t in torch.nonzero(sel, as_tuple=True))

        for b_start in range(0, N_flat, _BATCH_ENDOR):
            b_end = min(b_start + _BATCH_ENDOR, N_flat)
            Mb = b_end - b_start

            phi_b   = flat_phi_t[b_start:b_end]
            theta_b = flat_theta_t[b_start:b_end]
            B_b     = flat_B_t[b_start:b_end]
            w_b     = flat_w_amp_t[b_start:b_end]

            # Build muzL[Mb, dim, dim] and snm_perp operators
            sin_th = torch.sin(theta_b)
            cos_th = torch.cos(theta_b)
            cos_ph = torch.cos(phi_b)
            sin_ph = torch.sin(phi_b)
            nz_x = (sin_th * cos_ph).view(Mb, 1, 1)
            nz_y = (sin_th * sin_ph).view(Mb, 1, 1)
            nz_z = cos_th.view(Mb, 1, 1)
            nx_x = (cos_th * cos_ph).view(Mb, 1, 1)
            nx_y = (cos_th * sin_ph).view(Mb, 1, 1)
            nx_z = (-sin_th).view(Mb, 1, 1)
            ny_x = (-sin_ph).view(Mb, 1, 1)
            ny_y = cos_ph.view(Mb, 1, 1)

            muzL_b = nz_x * mux + nz_y * muy + nz_z * muz          # (Mb, dim, dim)
            snmux_perp = nx_x * snmux + nx_y * snmuy + nx_z * snmuz
            snmuy_perp = ny_x * snmux + ny_y * snmuy                  # ny_z=0

            # Batched Hamiltonian and eigensystem
            H_B = H0.unsqueeze(0) - B_b.view(Mb, 1, 1) * muzL_b     # (Mb, dim, dim)
            E_b, V_b = _eigh(H_B)                         # (Mb, dim), (Mb, dim, dim)

            # All transition frequencies: (Mb, n_pairs) — cheap, just eigenvalue diffs
            freqs_all = (E_b[:, pj_all] - E_b[:, pi_all]).abs()

            # Frequency range filter FIRST (before expensive matrix elements)
            mask_f = (freqs_all >= f_lo) & (freqs_all <= f_hi)
            if not mask_f.any():
                continue
            mb_idx, pair_idx = torch.where(mask_f)  # (n_surv,)

            # Compute matrix elements only for surviving combos.
            # snmux_perp_m @ V_b[m] → (Mb, dim, dim); then index surviving pairs.
            snmux_V = torch.bmm(snmux_perp, V_b)  # (Mb, dim, dim)
            snmuy_V = torch.bmm(snmuy_perp, V_b)  # (Mb, dim, dim)

            pi_surv = pi_all[pair_idx]   # (n_surv,)
            pj_surv = pj_all[pair_idx]   # (n_surv,)
            # psi_i[k] = V_b[mb_idx[k], :, pi_surv[k]] → (n_surv, dim)
            psi_i_s = V_b[mb_idx, :, pi_surv]           # (n_surv, dim)
            # snmux_V[mb_idx[k], :, pj_surv[k]] → (n_surv, dim)
            op_x_s = snmux_V[mb_idx, :, pj_surv]        # (n_surv, dim)
            op_y_s = snmuy_V[mb_idx, :, pj_surv]        # (n_surv, dim)
            me_x = (psi_i_s.conj() * op_x_s).sum(dim=1) # (n_surv,)
            me_y = (psi_i_s.conj() * op_y_s).sum(dim=1) # (n_surv,)

            intens_surv = ((me_x.abs() ** 2 + me_y.abs() ** 2) / 2.0).real  # (n_surv,)
            if enhancement:
                # Total moment perpendicular to the field (hyperfine
                # enhancement)
                ex_V = torch.bmm(nx_x * mux + nx_y * muy + nx_z * muz, V_b)
                ey_V = torch.bmm(ny_x * mux + ny_y * muy, V_b)
                me_ex = (psi_i_s.conj() * ex_V[mb_idx, :, pj_surv]).sum(dim=1)
                me_ey = (psi_i_s.conj() * ey_V[mb_idx, :, pj_surv]).sum(dim=1)
                intens_enh = ((me_ex.abs() ** 2 + me_ey.abs() ** 2) / 2.0).real

            freqs_flat = freqs_all[mb_idx, pair_idx]
            if enhancement:
                intens_surv = intens_enh
            amps_flat  = w_b[mb_idx] * intens_surv

            bins = ((freqs_flat - f_lo) / df).round().long()
            mask_bins = (bins >= 0) & (bins < n_points)
            spec.scatter_add_(0, bins[mask_bins], amps_flat[mask_bins])

        if opt.Verbosity >= 2:
            print(f"  salt: {N_flat} total (orientation, B_epr) ENDOR computations")

    # ── Normalize ──────────────────────────────────────────────────────────
    if total_weight > 0:
        spec = spec / total_weight

    # ── Lineshape broadening ───────────────────────────────────────────────
    if lw_mhz > 0.0:
        # skip a Gaussian of at most two increments, as in the fixed-field mode
        from torchspin.pepper import _lw_convolve
        spec = _lw_convolve(spec, df, lw_mhz, 0.0, 0, pad_multiplier=opt.PaddingMultiplier)

    return freq_axis.cpu(), spec.cpu()

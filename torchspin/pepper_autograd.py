"""Differentiable ``pepper``: pepper's forward path on the autograd graph.

``pepper_autograd(sys, exp, opt)`` computes the same rigid-limit powder spectrum as
:func:`torchspin.pepper` for the matrix-diagonalization path without strain,
using the *same* stages -- resonance-field search with transition tracking
(``torchspin.resfields_batch.resfields_batch``), EasySpin grid interpolation,
SOPHE triangle/zone projection (centered hat bins, ``torchspin._projection``),
and EasySpin's sampled-kernel convolution and
harmonic -- but with every stage after the search written in torch, so that
``torch.autograd`` propagates gradients from the spectrum to the spin-system
tensors (``sys.g``, ``sys.A``, ``sys.D``, ``sys.lw`` ...) that ``requires_grad``.

Gradients through the resonance-field search (B14): the search itself runs off the
graph (which fields are candidates is piecewise constant in the parameters).  Each
candidate is diagonalized once without the graph, and the graph is attached by
first-order perturbation theory: the resonance field gets the implicit-function
derivative dB_res/dθ = −(∂f/∂θ)/(∂f/∂B), the level energies their Hellmann–Feynman
derivatives and the two transition eigenvectors the sum-over-states derivative, the
derivative ``eigh``'s own backward gives (same degeneracy rule).  Values are those of the
forward-only search; the backward pass costs O(dim²) per line instead of replaying every
diagonalization (Cu(II) + 2 ¹⁴N, GridSize [10 4]: forward + backward 19 → 10 s at 1 thread,
14 → 4.8 s at 8 threads).

Differences to ``torchspin.autograd.differentiable_spectrum``'s broadband path (a
separate forward model that sums a Gaussian per orientation and transition): the
powder average here is smooth at the same GridSize as pepper, the forward output
equals pepper's to rounding, and the harmonic/line shape are EasySpin's.

Supported: field sweeps, ``Opt.Method='matrix'`` and ``'perturb*'`` (pepper's
perturbation route: single electron, no strain), every grid symmetry (O3, i.e. isotropic
systems: per-line templates as in pepper), ``GridSize`` int or ``[N, Ninterp]``,
``Harmonic`` 0-2, global ``lw``/``lwpp`` (Gaussian and/or Lorentzian, tensors
allowed), ``Temperature``, strains, ``Opt.Transitions`` (matrix route only).  Strains (HStrain, gStrain, AStrain on the graph; DStrain magnitudes are
constants) use the summation branch.  ``ModAmp`` (pseudo-modulation, torch).  Not yet: ``mwPhase``, ordering,
photoselection, crystals, frequency sweeps (these raise ``NotImplementedError``).

Grid symmetry (``GridSymmetry='auto'``): ``torchspin.hamsymm.grid_symmetry``, which
is ``hamsymm`` unless a symmetry input (tensor, frame, high-order term, strain) requires
grad.  Then the grid has the symmetry of the differentiated *parameterization* (B1):
the autograd leaves behind those inputs get a generic perturbation and each input moves
along ``J @ dp``.  A scalar g keeps O3, ``[g_perp, g_perp, g_par]`` built from two
leaves keeps Dinfh, but an axial g given as three independent numbers gets D2h, an
isotropic one D2h, a differentiated frame Ci -- otherwise the gradient along the
symmetry-breaking directions would be wrong.  Such a run's spectrum then differs from the
forward-only spectrum (grad-free inputs) by the grid discretization error: 0.1 % for a
Cu(II) case at GridSize [31, 4]; for an isotropic system, whose lines the projection
splits linearly between two axis points where O3 draws exact templates, 2-3 % at
dx/sigma = 0.28 and 2-5e-4 at dx/sigma = 0.035 (up to 34 % before the centered bins of
0.9.35, B85, which also give the isotropic-direction gradient: before, sub-bin facets were
truncated into one bin and had no position derivative).  Set ``Options.GridSymmetry`` explicitly
to compare a gradient run with a forward-only one, or parameterize the symmetry you mean
(a scalar g, shared leaves).
"""
from __future__ import annotations

import math
from dataclasses import replace as _dc_replace
from functools import lru_cache
from typing import Optional

import numpy as np
import torch

from torchspin.experiment import Experiment, Options, auto_batch_size
from torchspin.ham import ham
from torchspin.hamsymm import grid_symmetry
from torchspin.resfields_batch import resfields_batch
from torchspin.sphgrid import sphgrid
from torchspin.spinsystem import SpinSystem
import importlib as _importlib
import warnings


def _warn_perturb_fallback(opt, use_perturb: bool, sys, strain_present: bool) -> None:
    """Say so when Opt.Method='perturb*' is solved by the matrix solver instead."""
    if use_perturb or not str(opt.Method).startswith('perturb'):
        return
    if sys.nElectrons != 1:
        why = f"it has {sys.nElectrons} electron spins"
    elif float(sys.S[0]) > 0.5 and sys.D is not None:
        why = "it has S > 1/2 with a zero-field splitting"
    elif strain_present:
        why = ("it has strain broadening, which the differentiable perturbation route does not "
               "compute yet (pepper without grad inputs does)")
    else:
        why = "of its configuration"
    warnings.warn(
        f"pepper_autograd: Options.Method='{opt.Method}' is not available for this simulation "
        f"because {why}; the matrix solver (full diagonalization) is used instead, which can be "
        f"much slower. Use Method='matrix' to choose it explicitly.", stacklevel=3)
_pep = _importlib.import_module("torchspin.pepper")   # the module, not the exported function

__all__ = ['pepper_autograd', 'convspec_t', 'projecttriangles_t', 'projectzones_t']

_F64 = torch.float64


# =============================================================================
# Line shapes and EasySpin convolution in torch
# =============================================================================

def _gaussian_t(x: torch.Tensor, x0: float, fwhm, deriv: int) -> torch.Tensor:
    """Area-normalized Gaussian (absorption) and its derivatives, torch port of
    :func:`torchspin.gaussian` (phase 0)."""
    fwhm = torch.as_tensor(fwhm, dtype=x.dtype, device=x.device)
    sig = fwhm / math.sqrt(8.0 * math.log(2.0))
    k = (x - x0) / (sig * math.sqrt(2.0))
    n = int(deriv)
    if n == 0:
        herm = torch.ones_like(k)
    elif n == 1:
        herm = 2.0 * k
    elif n == 2:
        herm = 4.0 * k * k - 2.0
    else:
        raise ValueError('deriv must be 0, 1 or 2')
    prefactor = math.sqrt(2.0 / math.pi) / (2.0 * sig)
    deriv_factor = (-1.0 / sig) ** n * 2.0 ** (-n / 2.0)
    return prefactor * deriv_factor * herm * torch.exp(-k * k)


def _lorentzian_t(x: torch.Tensor, x0: float, fwhm, deriv: int) -> torch.Tensor:
    """Area-normalized Lorentzian (absorption) and derivatives, torch port of
    :func:`torchspin.lorentzian` (phase 0)."""
    fwhm = torch.as_tensor(fwhm, dtype=x.dtype, device=x.device)
    gamma = fwhm / math.sqrt(3.0)
    pre = 2.0 / (math.pi * math.sqrt(3.0))
    z = (x - x0) / gamma
    denom = 1.0 + (4.0 / 3.0) * z * z
    if deriv == 0:
        return pre / gamma / denom
    if deriv == 1:
        return -8.0 / 3.0 * pre / gamma ** 2 * z / denom ** 2
    if deriv == 2:
        return 8.0 / 3.0 * pre / gamma ** 3 * (4.0 * z * z - 1.0) / denom ** 3
    raise ValueError('deriv must be 0, 1 or 2')


def _es_convolve_t(spec: torch.Tensor, dx: float, fwhm, deriv: int, alpha: float) -> torch.Tensor:
    """Torch port of ``convspec._es_convolve`` (EasySpin ``convspec``, one line shape):
    the kernel is *sampled* on the 2N+1 extended grid in units of the increment,
    then applied by FFT.  ``fwhm`` may be a tensor that requires grad."""
    n = spec.shape[0]
    NN = 2 * n + 1
    mid = int(math.floor(NN / 2 + 0.5)) + 1
    x = torch.arange(1, NN + 1, dtype=_F64, device=spec.device)
    fw = torch.as_tensor(fwhm, dtype=_F64, device=spec.device) / dx
    line = torch.zeros(NN, dtype=_F64, device=spec.device)
    if alpha != 0:
        line = line + alpha * _gaussian_t(x, float(mid), fw, deriv)
    if alpha != 1:
        line = line + (1.0 - alpha) * _lorentzian_t(x, float(mid), fw, deriv)
    line_shift = torch.cat([line[mid - 1:], line[:mid - 1]])
    decay = torch.fft.ifft(line_shift.to(torch.complex128))
    out = torch.fft.fft(torch.fft.ifft(spec.to(torch.complex128), n=NN) * decay)
    out = (NN / dx ** deriv) * out
    return out[:n].real


def _pos(v) -> bool:
    return float(torch.as_tensor(v).detach()) > 0.0


def convspec_t(spec: torch.Tensor, dx: float, fwhm_g=0.0, fwhm_l=0.0, deriv: int = 0) -> torch.Tensor:
    """Differentiable :func:`torchspin.convspec` (phase 0): Gaussian then
    Lorentzian sampled kernels; with both widths zero the derivative is taken
    spectrally.  Same numbers as the numpy implementation to rounding."""
    from torchspin.convspec import _fft_convolve
    N = spec.shape[0]
    if N < 2:
        return spec
    spec = spec.to(_F64)
    if not _pos(fwhm_g) and not _pos(fwhm_l):
        return _fft_convolve(spec, N, dx, 0.0, 0.0, deriv) if deriv > 0 else spec
    deriv_left = deriv
    if _pos(fwhm_g):
        spec = _es_convolve_t(spec, dx, fwhm_g, deriv, 1.0)
        deriv_left = 0
    if _pos(fwhm_l):
        spec = _es_convolve_t(spec, dx, fwhm_l, deriv_left, 0.0)
    return spec


def _conv_t(spec, dx, fwhm_g, fwhm_l, deriv, phase):
    """:func:`convspec_t` in the ``conv`` signature of ``pepper._lw_convolve``
    (``Exp.mwPhase`` is rejected up front, so ``phase`` is always 0 here)."""
    return convspec_t(spec, dx, fwhm_g, fwhm_l, deriv)


# =============================================================================
# SOPHE projection in torch (EasySpin projecttriangles.c / projectzones.c)
# =============================================================================

# The projection (centered hat bins, continuous for every facet width; B85, 0.9.35) lives
# in torchspin._projection and is shared with pepper's numpy front ends.
from torchspin._projection import projecttriangles_t, projectzones_t  # noqa: E402,F401


# =============================================================================
# Grid interpolation as linear maps (+ torch L3 for axial intensities)
# =============================================================================

def _numpy_interp(vals: np.ndarray, symmetry: str, N_c: int, N_f: int, mode: str, linear: bool) -> np.ndarray:
    """The numpy interpolation pepper applies to one slot (positions ``mode='pos'``
    with EasySpin G3, or values/linear)."""
    _, _, _, vecs_c = sphgrid(symmetry, N_c)
    _, _, _, vecs_f = sphgrid(symmetry, N_f)
    vecs_c = vecs_c if vecs_c.shape[0] == 3 else vecs_c.T
    vecs_f = vecs_f if vecs_f.shape[0] == 3 else vecs_f.T
    if linear or mode == 'val':
        return _pep._interp_grid(vals, symmetry, N_c, N_f, linear=True)
    if symmetry in _pep._CLOSEDPHI_1OCT or symmetry == 'Dinfh':
        return _pep._interp_sph(vecs_c, vecs_f, vals)
    return _pep._interp_grid(vals, symmetry, N_c, N_f)


@lru_cache(maxsize=32)
def _interp_matrix(symmetry: str, N_c: int, N_f: int, mode: str, linear: bool) -> np.ndarray:
    """``(n_fine, n_coarse)`` matrix of the (linear) interpolation scheme, built by
    interpolating the columns of the identity."""
    n_c = sphgrid(symmetry, N_c)[0].numel()
    n_f = sphgrid(symmetry, N_f)[0].numel()
    if (not linear and mode != 'val' and symmetry in _pep._CLOSEDPHI_1OCT
            and n_c == N_c * (N_c + 1) // 2 and n_f == N_f * (N_f + 1) // 2
            and n_c * n_f <= _pep._INTERP_MATRIX_MAX):
        # G3 positions on the triangular one-octant grid: _interp_sph applies this
        # very matrix to the values, so its columns are the matrix itself (building
        # them by interpolating the identity column by column took ~2 s at [31 4])
        return _pep._d2h_interp_matrix(N_c, N_f).copy()
    M = np.zeros((n_f, n_c))
    eye = np.eye(n_c)
    for j in range(n_c):
        M[:, j] = _numpy_interp(eye[:, j], symmetry, N_c, N_f, mode, linear)
    return M


@lru_cache(maxsize=32)
def _grid_interp_ops(symmetry: str, N_c: int, N_f: int, linear: bool):
    """Small operators of ``pepper._interp_grid`` (EasySpin gridinterp G3 / L1 on
    the rectified (θ row × φ column) array), so that it can be applied to many
    slots on the graph without a dense ``(n_fine, n_coarse)`` matrix (29041 × 1861,
    432 MB and ~9 s to build by columns for Ci at [31 4]).

    Returns ``(rows, fine)``: ``rows[r] = (idx, B)`` gives row ``r`` of the
    rectified array as ``values[idx] @ B.T`` (φ resampling with the cubic or linear
    row interpolation of ``_interp_grid``); ``fine`` is ``('cubic', Lx, Ly)`` with
    the not-a-knot cubic interpolation weights in θ-row and φ-column index
    (FITPACK's ``s = 0`` bicubic of ``RectBivariateSpline`` is that tensor-product
    spline, as in ``pepper._d2h_interp_matrix``), or ``('linear', r0, c0, fr, fc)``
    for the bilinear evaluation.  Returns None where the dense route must be kept
    (fewer than 4 rows or columns for the cubic)."""
    from scipy.interpolate import CubicSpline
    maxPhi, closedPhi, nOct = _pep.gridparam(symmetry)
    periodic = not closedPhi
    full = nOct == 8
    dlen = 4 if full else nOct
    nr = 2 * N_c - 1 if full else N_c
    nc = dlen * (N_c - 1) + 1
    cubic = not linear
    if cubic and (nr < 4 or nc < 4):
        return None

    def row_op(m, is_periodic, reverse=False):
        E = np.eye(m)
        if is_periodic:
            E = np.vstack([E, E[:1]])
        n = E.shape[0]
        xx = np.linspace(1.0, float(n), nc)
        if cubic:
            S = CubicSpline(np.arange(1, n + 1), E, axis=0,
                            bc_type='periodic' if is_periodic else 'clamped')(xx)
        else:
            k = np.minimum(np.maximum(np.floor(xx - 1).astype(int), 0), n - 2)
            S = E[k] + (xx - (k + 1))[:, None] * (E[k + 1] - E[k])
        return S[:, ::-1].copy() if reverse else S

    rows = [(np.array([0]), np.ones((nc, 1)))]
    idx = 1
    ln = dlen + 1 - int(periodic)
    for _ in range(1, N_c - 1):
        rows.append((np.arange(idx, idx + ln), row_op(ln, periodic)))
        idx += ln
        ln += dlen
    eq = np.eye(ln)
    rows.append((np.arange(idx, idx + ln), np.vstack([eq, eq[:1]]) if periodic else eq))
    if full:
        idx += ln
        ln -= dlen
        for _ in range(N_c, 2 * N_c - 2):
            rows.append((np.arange(idx, idx + ln), row_op(ln, periodic, reverse=True)))
            idx += ln
            ln -= dlen
        rows.append((np.array([idx]), np.ones((nc, 1))))
    assert len(rows) == nr and all(B.shape[0] == nc for _, B in rows)

    phi_f, theta_f, _, _ = sphgrid(symmetry, N_f)
    phi_f = phi_f.numpy(); theta_f = theta_f.numpy()
    if full:
        iphi = (1 + 4 * (N_c - 1) * (phi_f / maxPhi)) - 1
        ithe = (1 + 2 * (N_c - 1) * (theta_f / math.pi)) - 1
    else:
        iphi = (1 + nOct * (N_c - 1) * (phi_f / maxPhi)) - 1
        ithe = (1 + (N_c - 1) * (theta_f / (math.pi / 2))) - 1
    iphi = np.clip(iphi, 0, nc - 1); ithe = np.clip(ithe, 0, nr - 1)
    if cubic:
        Lx = CubicSpline(np.arange(nr), np.eye(nr), axis=0)(ithe)      # (n_f, nr)
        Ly = CubicSpline(np.arange(nc), np.eye(nc), axis=0)(iphi)      # (n_f, nc)
        return rows, ('cubic', Lx, Ly)
    r0 = np.minimum(np.floor(ithe).astype(int), nr - 2); c0 = np.minimum(np.floor(iphi).astype(int), nc - 2)
    return rows, ('linear', r0, c0, ithe - r0, iphi - c0)


def _grid_interp_apply_t(vals: torch.Tensor, ops) -> torch.Tensor:
    """Apply :func:`_grid_interp_ops` to ``(n_slots, n_coarse)`` finite values."""
    dev = vals.device
    rows, fine = ops
    Z = torch.stack([vals[:, torch.as_tensor(idx, device=dev)] @ torch.as_tensor(B, dtype=_F64, device=dev).T
                     for idx, B in rows], dim=1)                               # (S, nr, nc)
    if fine[0] == 'cubic':
        Lx = torch.as_tensor(fine[1], dtype=_F64, device=dev)
        Ly = torch.as_tensor(fine[2], dtype=_F64, device=dev)
        return ((Z @ Ly.T) * Lx.T.unsqueeze(0)).sum(dim=1)
    r0, c0, fr, fc = (torch.as_tensor(a, device=dev) for a in fine[1:])
    fr = fr.to(_F64); fc = fc.to(_F64)
    return ((1 - fr) * (1 - fc) * Z[:, r0, c0] + (1 - fr) * fc * Z[:, r0, c0 + 1]
            + fr * (1 - fc) * Z[:, r0 + 1, c0] + fr * fc * Z[:, r0 + 1, c0 + 1])


def _interp_l3_t(y: torch.Tensor, N_f: int) -> torch.Tensor:
    """Torch port of ``pepper._interp_l3`` (EasySpin gridinterp 'L3', axial grids)
    for a batch of slots ``y`` ``(n_slots, n)``; NaNs propagate."""
    n = y.shape[1]
    factor = int(round((N_f - 1) / (n - 1)))
    x = torch.arange(factor, dtype=_F64, device=y.device) / factor
    X = torch.stack([x ** 3, x ** 2, x, torch.ones_like(x)], dim=1)          # (factor, 4)
    H = torch.tensor([[2, -2, 1, 1], [-3, 3, -2, -1], [0, 0, 1, 0], [1, 0, 0, 0]], dtype=_F64, device=y.device)
    d = y[:, 1:] - y[:, :-1]                                                 # (S, n-1)
    T = torch.zeros_like(y)
    if n > 2:
        d0, d1 = d[:, :n - 2], d[:, 1:n - 1]
        same = (torch.sign(d0.detach()) * torch.sign(d1.detach())) > 0
        # Replace the unselected differences (which may be NaN for slots missing
        # at some orientations) before any arithmetic: torch.where's backward
        # multiplies the unselected branch's local gradient by 0, and 0·NaN = NaN.
        one = torch.ones_like(d0)
        d0, d1 = torch.where(same, d0, one), torch.where(same, d1, one)
        dmax = torch.maximum(d0.abs(), d1.abs()); dmin = torch.minimum(d0.abs(), d1.abs())
        Tin = torch.where(same, 2 * dmin * dmax / (d0 + d1), torch.zeros_like(d0))
        T = torch.cat([torch.zeros_like(y[:, :1]), Tin, torch.zeros_like(y[:, :1])], dim=1)
    C = torch.stack([y[:, :-1], y[:, 1:], T[:, :-1], T[:, 1:]], dim=1)      # (S, 4, n-1)
    yii = torch.einsum('fk,kl,slm->sfm', X, H, C)                            # (S, factor, n-1)
    fine = yii.permute(0, 2, 1).reshape(y.shape[0], yii.shape[1] * yii.shape[2])      # column-major flatten; no -1, which fails without slots
    return torch.cat([fine, y[:, -1:]], dim=1)


def _interp_slots_t(vals: torch.Tensor, symmetry: str, N_c: int, N_f: int, mode: str) -> torch.Tensor:
    """Interpolate ``(n_slots, n_coarse)`` slot values to the fine grid exactly as
    ``pepper._interp_slot`` does per slot, on the autograd graph.  NaN patterns of
    the fine knots are taken from the numpy implementation (detached).

    Positions (``mode='pos'``) of a slot with missing knots go linear (``L3`` on
    axial grids, ``L1`` otherwise); the other slots keep the global cubic
    ``G3``.  This is decided per slot, as in ``pepper._interp_slot`` (B88)."""
    if mode == 'pos':
        rows_nan = torch.isnan(vals.detach()).any(dim=1)
        if bool(rows_nan.any()) and not bool(rows_nan.all()):
            idx_nan = torch.nonzero(rows_nan).flatten()
            idx_ok = torch.nonzero(~rows_nan).flatten()
            out = torch.cat([_interp_rows_t(vals[idx_ok], symmetry, N_c, N_f, mode, False),
                             _interp_rows_t(vals[idx_nan], symmetry, N_c, N_f, mode, True)], dim=0)
            perm = torch.cat([idx_ok, idx_nan])
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(perm.numel(), device=perm.device)
            return out[inv]
        return _interp_rows_t(vals, symmetry, N_c, N_f, mode, bool(rows_nan.any()))
    return _interp_rows_t(vals, symmetry, N_c, N_f, mode, True)


def _dense_size(symmetry: str, N_c: int, N_f: int) -> int:
    """Entries of the dense ``(n_fine, n_coarse)`` interpolation matrix."""
    return sphgrid(symmetry, N_c)[0].numel() * sphgrid(symmetry, N_f)[0].numel()


def _interp_rows_t(vals: torch.Tensor, symmetry: str, N_c: int, N_f: int, mode: str, linear: bool) -> torch.Tensor:
    """One interpolation scheme for every row: linear (``L3`` axial / ``L1``)
    or, for positions without missing knots, the global cubic ``G3``."""
    dev = vals.device
    if symmetry == 'Dinfh' and linear:
        return _interp_l3_t(vals, N_f)
    lin = linear or mode == 'val'
    # Separable operators, except where pepper itself applies a small dense matrix: axial grids and
    # the cubic on small one-octant grids.  A dense matrix is large and slow to build (B154).
    small = symmetry in _pep._CLOSEDPHI_1OCT and _dense_size(symmetry, N_c, N_f) <= _pep._INTERP_MATRIX_MAX
    dense = symmetry == 'Dinfh' or (not lin and small)
    ops = None if dense else _grid_interp_ops(symmetry, N_c, N_f, lin)
    if ops is not None:
        apply = lambda v: _grid_interp_apply_t(v, ops)              # noqa: E731
    else:
        M = torch.as_tensor(_interp_matrix(symmetry, N_c, N_f, mode, linear), dtype=_F64, device=dev)
        apply = lambda v: v @ M.T                                     # noqa: E731
    nan_c = torch.isnan(vals.detach())
    if not bool(nan_c.any()):
        return apply(vals)
    out = apply(torch.nan_to_num(vals, nan=0.0))
    vnp = vals.detach().cpu().numpy()
    mask = np.stack([np.isnan(_numpy_interp(vnp[s], symmetry, N_c, N_f, mode, linear)) for s in range(vals.shape[0])])
    return torch.where(torch.as_tensor(mask, device=dev), torch.full_like(out, float('nan')), out)


# =============================================================================
# Transition slots on the graph
# =============================================================================

def _cat_lines(parts: list) -> torch.Tensor:
    """Concatenate the per-orientation lines.  When they are the consecutive pieces of one
    tensor (``resfields_batch`` splits its line list by orientation), that tensor itself,
    which keeps one graph node per orientation out of every backward pass."""
    parts = [p for p in parts if p is not None and p.numel()]
    base = parts[0]._base if parts else None
    if base is not None and base.ndim == 1 and base.dtype == parts[0].dtype:
        pos = base.storage_offset()
        for p in parts:
            if p._base is not base or p.ndim != 1 or p.storage_offset() != pos or (p.numel() > 1 and p.stride(0) != 1):
                break
            pos += p.numel()
        else:
            if pos == base.storage_offset() + base.numel() and base.is_contiguous():
                return base
    return torch.cat(parts)


def _slots_t(all_B: list, all_I: list, all_pairs: list, n_orient: int, threshold: float, all_W: Optional[list] = None):
    """Gather per-orientation resonances into ``(n_slots, n_orient)`` tensors of
    positions and intensities (NaN = no resonance), following
    ``pepper._transition_slots`` (slot = level pair + occurrence index) and
    ``pepper._filter_slots`` (EasySpin transition pre-selection)."""
    B_flat = _cat_lines(all_B)
    I_flat = _cat_lines(all_I)
    have_W = all_W is not None and any(w is not None and w.numel() for w in all_W)
    W_flat = _cat_lines(all_W) if have_W else None
    dev = B_flat.device
    o_idx, f_idx, s_idx, keys, _ = _pep._slot_layout(all_B, all_pairs, n_orient, unpaired='index')
    n_slots = len(keys)
    s_t = torch.as_tensor(s_idx, dtype=torch.long, device=dev)
    o_t = torch.as_tensor(o_idx, dtype=torch.long, device=dev)
    f_t = torch.as_tensor(f_idx, dtype=torch.long, device=dev)
    nan = torch.full((n_slots, n_orient), float('nan'), dtype=_F64, device=dev)
    B_s = nan.index_put((s_t, o_t), B_flat.to(_F64)[f_t])
    I_s = nan.index_put((s_t, o_t), I_flat.to(_F64)[f_t])
    W_s = nan.index_put((s_t, o_t), W_flat.to(_F64)[f_t]) if have_W else None
    if threshold > 0 and n_slots:
        with torch.no_grad():
            smax = torch.nan_to_num(I_s.abs(), nan=0.0).max(dim=1).values
            keep = smax >= threshold * smax.max()
        B_s, I_s = B_s[keep], I_s[keep]
        W_s = W_s[keep] if W_s is not None else None
    if all_W is not None:
        return B_s, I_s, W_s
    return B_s, I_s


# =============================================================================
# Strain accumulation: bin-integrated Gaussians (EasySpin lisum1i, Gaussian template)
# =============================================================================

def gaussian_bins_t(x: torch.Tensor, pos: torch.Tensor, fwhm: torch.Tensor, amp: torch.Tensor,
                    min_fwhm: float, chunk: int = 256) -> torch.Tensor:
    """Sum of bin-integrated Gaussians, the torch counterpart of ``pepper._gaussian_bins``
    (same kernel, ``pepper._gauss_bin_chunk``): each line contributes
    ``amp × [Φ(upper bin edge) − Φ(lower bin edge)]`` (its sum over the axis equals
    ``amp``); widths below ``min_fwhm`` are clipped (lisum1i).  Differentiable in
    ``pos``, ``fwhm`` and ``amp``.  Lines are sorted by width and every chunk is
    evaluated over a ±7σ√2 window (erfc(7) ≈ 4e-23: the bins left out are zero to
    double precision); up to 0.9.38 every line was evaluated over the whole axis.
    Lines broad against the bin width (σ ≥ 3 bins) are summed by
    ``pepper._gauss_bins_fft`` instead: the same values and gradients to rounding,
    with a graph of a few tens of elements per line rather than one per bin of the
    window."""
    n = x.shape[0]
    dev = pos.device
    if pos.numel() == 0:
        return torch.zeros(n, dtype=_F64, device=dev)
    dx = float(x[1] - x[0])
    x0 = float(x[0])
    sig = torch.clamp(fwhm, min=min_fwhm) / math.sqrt(8.0 * math.log(2.0))
    broad_sum = None
    if _pep._GAUSS_FFT and dx > 0 and pos.numel() >= _pep._GAUSS_FFT_MIN_LINES:
        broad, on_axis = _pep._gauss_fft_mask(pos, sig, x0, dx, n)
        if int(broad.sum()) >= _pep._GAUSS_FFT_MIN_LINES:
            if bool(on_axis.any()):
                broad_sum = _pep._gauss_bins_fft(pos[on_axis], sig[on_axis], amp[on_axis], x0, dx, n)
            else:
                broad_sum = torch.zeros(n, dtype=_F64, device=dev)
            rest = ~broad
            if not bool(rest.any()):
                return broad_sum
            pos, sig, amp = pos[rest], sig[rest], amp[rest]
    sg = sig * math.sqrt(2.0)
    order = torch.argsort(sg.detach(), stable=True)
    pos, sg, amp = pos[order], sg[order], amp[order]
    half = 7.0 * sg.detach()
    nw_all = ((2.0 * half / dx).ceil().to(torch.long) + 3).cpu().numpy()
    out = torch.zeros(n, dtype=_F64, device=dev)
    for k0 in range(0, pos.numel(), chunk):
        sl = slice(k0, k0 + chunk)
        out = out + _pep._gauss_bin_chunk(pos[sl, None], sg[sl, None], amp[sl, None], half[sl, None],
                                          int(nw_all[sl].max()), x0, dx, n)
    return out if broad_sum is None else out + broad_sum


# =============================================================================
# Main
# =============================================================================

def _check_supported(sys: SpinSystem, exp: Experiment, opt: Options) -> None:
    def _nz(t):
        return t is not None and bool(torch.any(torch.as_tensor(t) != 0))
    if getattr(exp, 'Orientations', None) is not None:
        _pep._check_user_orientations(exp, opt)     # same ValueErrors as pepper
    if getattr(exp, 'Range', None) is None or getattr(exp, 'mwFreq', None) is None:
        raise NotImplementedError('pepper_autograd: field sweeps only (Experiment.mwFreq and Range).')
    if getattr(exp, 'Field', None) is not None and getattr(exp, 'mwRange', None) is not None:
        raise NotImplementedError('pepper_autograd: frequency sweeps are not supported.')
    mod_amp = getattr(exp, 'ModAmp', 0.0)
    if mod_amp is not None and float(torch.as_tensor(mod_amp).detach()) > 0 and int(exp.Harmonic) < 1:
        raise ValueError('With field modulation (Exp.ModAmp), Exp.Harmonic=0 does not work.')
    if torch.is_tensor(mod_amp) and mod_amp.requires_grad and float(mod_amp.detach()) <= 0:
        # ModAmp = 0 switches from pseudo-modulation to the plain field-derivative
        # harmonic: the spectrum is discontinuous there, so no gradient exists (B92)
        raise ValueError('pepper_autograd: Exp.ModAmp requires grad but is <= 0; the spectrum is not '
                         'differentiable in ModAmp there (ModAmp = 0 switches off field modulation).')
    if float(getattr(exp, 'mwPhase', 0.0) or 0.0) != 0.0:
        raise NotImplementedError('pepper_autograd: Exp.mwPhase (dispersion) is not supported.')
    for name in ('Ordering', 'lightBeam', 'SampleFrame', 'CrystalSymmetry', 'MolFrame'):
        v = getattr(exp, name, None)
        if v is not None and v != '' and not (isinstance(v, (list, tuple)) and len(v) == 0):
            raise NotImplementedError(f'pepper_autograd: Experiment.{name} is not supported.')
    if getattr(sys, 'initState', None) is not None:
        raise NotImplementedError('pepper_autograd: Sys.initState is not supported.')
    # As in pepper: perturbation theory reads Sys.g only and drops Sys.Ham.
    _method = str(getattr(opt, 'Method', 'matrix'))
    if _method.startswith('perturb'):
        from torchspin.spinsystem import _reject_ham
        _reject_ham(sys, f"pepper_autograd with Options.Method='{_method}'",
                    "Options(Method='matrix')")
    # Without this the matrix branch would silently run below, giving the exact
    # spectrum of the whole system instead of the hybrid one — a different
    # forward model from pepper(Method='hybrid'), not just a missing gradient.
    if str(getattr(opt, 'Method', 'matrix')) == 'hybrid':
        raise NotImplementedError("pepper_autograd: Options.Method='hybrid' is not "
                                  "differentiable yet; use 'matrix' or 'perturb'.")
    if any(v > 1 for v in (getattr(sys, 'n', None) or [])):
        raise NotImplementedError('pepper_autograd: sets of equivalent nuclei '
                                  '(SpinSystem.n > 1) are not supported; list each '
                                  'nucleus separately in Nucs.')
    if int(exp.Harmonic) not in (0, 1, 2):
        raise ValueError('Harmonic must be 0, 1 or 2.')


def _check_facets(grid_sym, N, n_orient, tri, facet_w) -> None:
    """Refuse an empty or non-finite triangulation (B66).  Projecting onto no
    facets gives an all-zero spectrum with zero gradient, which is
    indistinguishable from "no resonance in range"; every grid that reaches the
    projection has orientations, so an empty set of facets is always a bug."""
    w = np.asarray(facet_w, dtype=float)
    n_fac = w.size if tri is None else int(np.asarray(tri).reshape(-1, 3).shape[0])
    if n_fac == 0 or w.size != n_fac or not np.all(np.isfinite(w)) or not np.any(w > 0):
        raise RuntimeError(
            f"pepper_autograd: the '{grid_sym}' grid with GridSize {N} ({n_orient} "
            f"orientations) has no usable facets for the powder projection "
            f"({n_fac} facets, weights {w.tolist()[:4]}); refusing to return an all-zero spectrum.")


def pepper_autograd(sys_or_list, exp: Experiment, opt: Optional[Options] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rigid-limit powder CW EPR spectrum, identical to :func:`torchspin.pepper`
    (matrix method, no strain) and differentiable with respect to every spin-system
    tensor that ``requires_grad`` (``g``, ``A``, ``D``, ``lw``/``lwpp`` ...).

    Accepts a single :class:`SpinSystem` or a list of components. As in
    ``pepper``, every component is expanded into its isotopologues (natural
    abundance for element names such as ``'Zr'``, or ``Sys.Abund``) and the
    spectra are summed with weight ``Sys.weight`` × abundance. The abundances
    are constants, so the sum stays on the graph. :func:`torchspin.pepper`
    calls this function itself when any input requires grad.

    Returns ``(B, spec)``: field axis (mT) and spectrum on the autograd graph.
    """
    from torchspin.autograd import inputs_to_cpu
    from torchspin.isotopologues import expand_components
    sys_or_list, exp = inputs_to_cpu(sys_or_list), inputs_to_cpu(exp)
    opt = opt if opt is not None else Options()
    if str(getattr(opt, 'separate', '') or ''):
        raise NotImplementedError("pepper_autograd: Options.separate is not supported.")
    components = expand_components(sys_or_list, getattr(opt, 'IsoCutoff', 1e-4))
    for c in components:
        _check_supported(c, exp, opt)
    x, total = None, None
    for c in components:
        x, spec = _pepper_autograd_single(c, exp, opt)
        w = getattr(c, 'weight', 1.0)
        spec = spec * (w if torch.is_tensor(w) else float(w))
        total = spec if total is None else total + spec
    # B77: an exact +0.0 that depends on every differentiable grad input, so that
    # an input whose lines are all outside Exp.Range (early return, empty
    # component) gets a zero gradient instead of a detached spectrum or an
    # unused-tensor error. Only inputs kept on the graph are listed: the
    # spin-system Euler frames are on it since 0.9.17 (B3) and Exp.ModAmp since
    # 0.9.27 (B92); gnscale, DStrain, Exp.Range/CenterSweep,
    # Exp.lightScatter and the Experiment frames are read as floats, and a grad
    # tensor there still raises "does not require grad" instead of getting a
    # silent zero (Stevens B and BFrame: not verified, not listed).
    from torchspin.autograd import connect_inputs
    total = connect_inputs(total, sys_or_list, (
        'g', 'A', 'A_', 'D', 'D_', 'Q', 'ee', 'nn', 'sigma', 'lw', 'lwpp',
        'HStrain', 'HStrainL', 'gStrain', 'AStrain', 'gAStrainCorr', 'weight',
        'gFrame', 'AFrame', 'DFrame', 'QFrame', 'eeFrame', 'nnFrame', 'sigmaFrame'))
    return x, connect_inputs(total, exp, ('mwFreq', 'Temperature', 'Orientations', 'OrientationWeights',
                                          'ModAmp'))


def _pepper_autograd_single(sys: SpinSystem, exp: Experiment, opt: Options) -> tuple[torch.Tensor, torch.Tensor]:
    """pepper_autograd for one isotopologue (no weight applied)."""
    # Sys.HStrainL: HStrain widths drawn as Lorentzian lines (see pepper)
    from torchspin.strainwidth import lorentzian_strain_system
    sys, strain_lorentz = lorentzian_strain_system(sys)
    device = torch.device(opt.device)
    nPoints = int(exp.nPoints)
    B_lo, B_hi = float(exp.Range[0]), float(exp.Range[1])
    x = torch.linspace(B_lo, B_hi, nPoints, dtype=_F64)
    dx = (B_hi - B_lo) / (nPoints - 1)

    # Hamiltonian operators (on the graph when sys tensors require grad)
    H0, mux, muy, muz = ham(sys)
    H0, mux, muy, muz = H0.to(device), mux.to(device), muy.to(device), muz.to(device)

    # Options.QuadraticZeeman: lB = 2, 3 Sys.Ham terms in the matrix search (the
    # implicit-function gradient at the Newton step then uses the full slope).
    # Both this and Opt.Transitions apply to the powder and the Exp.Orientations
    # paths, as in pepper's _resonances.
    zho = None
    if bool(getattr(opt, 'QuadraticZeeman', False)):
        from torchspin.ham_ezho import field_nonlinear_zeeman_ops, has_field_nonlinear_zeeman
        if has_field_nonlinear_zeeman(sys):
            if str(opt.Method).startswith('perturb'):
                raise NotImplementedError(
                    f"pepper_autograd: Options.Method='{opt.Method}' does not support "
                    f"Options.QuadraticZeeman=True with field-quadratic/cubic Sys.Ham terms; "
                    f"use Method='matrix'.")
            zho = tuple(None if g is None else g.to(device) for g in field_nonlinear_zeeman_ops(sys))
    # Opt.Transitions (as in pepper): user level pairs replace the pre-selection;
    # 'all' also switches the intensity post-selection off
    user_tr = getattr(opt, 'Transitions', None)
    if user_tr is not None and str(opt.Method).startswith('perturb'):
        raise ValueError("Options.Transitions cannot be used with perturbation theory "
                         f"(Options.Method='{opt.Method}'); use Method='matrix'.")
    user_pairs, trans_all = _pep._user_transitions(user_tr, H0.shape[0]) if user_tr is not None else (None, False)

    user_ori = _pep._user_orientations(exp)
    if user_ori is not None:
        return _orientations_single(sys, exp, opt, x, dx, H0, mux, muy, muz, user_ori,
                                    strain_lorentz=strain_lorentz, zeeman_ho=zho,
                                    pairs=user_pairs, trans_all=trans_all)

    # Grid symmetry and knots (discrete; detached)
    grid_sym = opt.GridSymmetry
    R_sym2mol = torch.eye(3, dtype=_F64)
    if grid_sym in ('auto', '', None):
        # grid valid along the differentiated parameterization (B1)
        grid_sym, R_sym2mol = grid_symmetry(sys)
    N_coarse, N_interp = opt.grid_size_coarse, opt.grid_size_interp
    nfKnots = (N_coarse - 1) * N_interp + 1 if N_interp > 1 else N_coarse
    phi_arr, theta_arr, _, _ = sphgrid(grid_sym, N_coarse)
    theta_sym = theta_arr.clone()
    if not torch.allclose(R_sym2mol, torch.eye(3, dtype=_F64), atol=1e-10):
        sin_t = torch.sin(theta_arr)
        v_sym = torch.stack([sin_t * torch.cos(phi_arr), sin_t * torch.sin(phi_arr), torch.cos(theta_arr)], dim=1)
        v_mol = (R_sym2mol.T @ v_sym.T).T
        theta_arr = torch.acos(v_mol[:, 2].clamp(-1.0, 1.0))
        phi_arr = torch.atan2(v_mol[:, 1], v_mol[:, 0])
    phi_arr, theta_arr = phi_arr.to(device), theta_arr.to(device)
    n_orient = phi_arr.shape[0]

    # Resonances: pepper's perturbation route (single electron, no strain, no
    # ZFS+Boltzmann) when Opt.Method='perturb*', otherwise the matrix search with
    # pepper's transition pre-selection (detached) and Threshold 0 in the search
    def _nz(t):
        return t is not None and bool(torch.any(torch.as_tensor(t).detach() != 0))
    strain_present = any(_nz(getattr(sys, k, None)) for k in ('HStrain', 'gStrain', 'AStrain', 'DStrain'))
    needs_exact_boltz = (float(sys.S[0]) > 0.5 and sys.D is not None)
    use_perturb = (str(opt.Method).startswith('perturb') and sys.nElectrons == 1
                   and not strain_present and not needs_exact_boltz)
    _warn_perturb_fallback(opt, use_perturb, sys, strain_present)
    all_B, all_I, all_P, all_Wl = [None] * n_orient, [None] * n_orient, [None] * n_orient, [None] * n_orient
    post_thr = 0.0 if trans_all else float(opt.Threshold)

    if grid_sym == 'O3':
        # Isotropic system, one orientation (pepper's O3 branch, EasySpin
        # ~anisotropicSpectrum): a sphere has no facets to project, so every line
        # gets an exact template at its exact position.  That is the
        # Exp.Orientations stick sum with the single O3 orientation (weight 4π,
        # i.e. w = 1), with the same resonance search, templates and harmonic.
        w_o3 = torch.ones(n_orient, dtype=_F64, device=device)
        return _orientations_single(sys, exp, opt, x, dx, H0, mux, muy, muz, (phi_arr, theta_arr, w_o3),
                                    strain_lorentz=strain_lorentz, zeeman_ho=zho,
                                    pairs=user_pairs, trans_all=trans_all)
    if use_perturb:
        from torchspin.resfields_perturb import resfields_perturb_batch
        _w = B_hi - B_lo
        exp_search = _dc_replace(exp, Range=[max(0.0, B_lo - 0.2 * _w), B_hi + 0.2 * _w], CenterSweep=None)
        B_list, I_list = resfields_perturb_batch(sys, phi_arr, theta_arr, exp_search, opt,
                                                 order=_pep.PEPPER_PERTURB_ORDER.get(str(opt.Method), 2),
                                                 return_full=True)
        for j in range(n_orient):
            all_B[j], all_I[j] = B_list[j], I_list[j]          # index-matched slots, no level pairs
    else:
        if user_pairs is not None:
            pairs = user_pairs
        else:
            with torch.no_grad():
                pairs = _pep._preselect_pairs(H0.detach().cpu(), mux.detach().cpu(), muy.detach().cpu(), muz.detach().cpu(),
                                              sys, exp, opt, 0.5 * (B_lo + B_hi),
                                              zeeman_ho=None if zho is None else tuple(None if g is None else g.cpu() for g in zho),
                                              knots=(phi_arr.detach().cpu(), theta_arr.detach().cpu()),
                                              fields=_pep._selection_fields((B_lo, B_hi)))
        opt_rf = _dc_replace(opt, Threshold=0.0)
        batch = auto_batch_size(opt.BatchSize, H0.shape[0], n_orient)
        for s in range(0, n_orient, batch):
            e = min(s + batch, n_orient)
            B_list, I_list, W_list, P_list = resfields_batch(H0, mux, muy, muz, phi_arr[s:e], theta_arr[s:e], exp, opt_rf,
                                                             sys=sys, return_pairs=True, pairs=pairs,
                                                             **({'zeeman_ho': zho} if zho is not None else {}))
            for j in range(e - s):
                all_B[s + j], all_I[s + j], all_P[s + j], all_Wl[s + j] = B_list[j], I_list[j], P_list[j], W_list[j]

        # Level pairs that leave Exp.Range at some orientations: search them
        # again over a padded window, as pepper does (B88, B75)
        def _search(window, pairs_):
            exp_w = _dc_replace(exp, Range=list(window), CenterSweep=None)
            out = ([None] * n_orient, [None] * n_orient, [None] * n_orient, [None] * n_orient)
            for s0 in range(0, n_orient, batch):
                e0 = min(s0 + batch, n_orient)
                res = resfields_batch(H0, mux, muy, muz, phi_arr[s0:e0], theta_arr[s0:e0], exp_w, opt_rf,
                                      sys=sys, return_pairs=True, pairs=pairs_,
                                      **({'zeeman_ho': zho} if zho is not None else {}))
                for col, vals in zip(out, res):
                    col[s0:e0] = list(vals)
            return out
        all_B, all_I, all_Wl, all_P = _pep._research_missing_knots(
            (all_B, all_I, all_Wl, all_P), (B_lo, B_hi), _search, verbose=opt.Verbosity >= 1,
            knots=(phi_arr, theta_arr))
    if all(b is None or b.numel() == 0 for b in all_B):
        return x, torch.zeros(nPoints, dtype=_F64)
    has_strain = any(w is not None and w.numel() > 0 for w in all_Wl)
    if has_strain:
        B_c, I_c, W_c = _slots_t(all_B, all_I, all_P, n_orient, post_thr, all_W=all_Wl)
    else:
        B_c, I_c = _slots_t(all_B, all_I, all_P, n_orient, post_thr)
        W_c = None
    if opt.Verbosity >= 1:
        print(f'pepper_autograd: {n_orient} orientations, {B_c.shape[0]} transition slots, grid {grid_sym}')

    # Interpolation to the fine grid
    do_interp = N_interp > 1 and n_orient > 1
    if do_interp:
        B_f = _interp_slots_t(B_c, grid_sym, N_coarse, nfKnots, 'pos')
        I_f = _interp_slots_t(I_c, grid_sym, N_coarse, nfKnots, 'val')
        W_f = _interp_slots_t(W_c, grid_sym, N_coarse, nfKnots, 'val') if W_c is not None else None
        _, theta_fine, _, _ = sphgrid(grid_sym, nfKnots)
        theta_final, N_final = theta_fine, nfKnots
    else:
        B_f, I_f, W_f, theta_final, N_final = B_c, I_c, W_c, theta_sym, N_coarse

    tri, facet_w = _pep._facets(grid_sym, N_final, theta_final)
    _check_facets(grid_sym, N_final, n_orient, tri, facet_w)
    facet_w_t = torch.as_tensor(np.asarray(facet_w, dtype=float), dtype=_F64, device=device)
    if not has_strain:
        # Projection (density) and χ integral
        if tri is None:
            dens = projectzones_t(B_f, I_f, facet_w_t, B_lo, dx, nPoints)
        else:
            dens = projecttriangles_t(torch.as_tensor(np.asarray(tri), dtype=torch.long, device=device), facet_w_t,
                                      B_f, I_f, B_lo, dx, nPoints)
        spec = dens * (2.0 * math.pi)
    else:
        # Strain: per-facet Gaussian lines (EasySpin pepper.m summation branch):
        # facet center position, mean intensity × solid angle, mean width smoothed
        # by the facet's field spread (Opt.Smoothing = 2), accumulated as
        # bin-integrated Gaussians (lisum1i).
        if tri is None:
            fPosC = 0.5 * (B_f[:, :-1] + B_f[:, 1:])
            fSpread = (B_f[:, 1:] - B_f[:, :-1]).abs()
            fIntC = facet_w_t.unsqueeze(0) * 0.5 * (I_f[:, :-1] + I_f[:, 1:])
            fWidM = 0.5 * (W_f[:, :-1] + W_f[:, 1:])
            c1, c2 = 1.57246, 18.6348
        else:
            tri_t = torch.as_tensor(np.asarray(tri), dtype=torch.long, device=device)
            Bv = B_f[:, tri_t]                                   # (S, nTri, 3)
            fPosC = Bv.mean(dim=2)
            fSpread = Bv.max(dim=2).values - Bv.min(dim=2).values
            fIntC = facet_w_t.unsqueeze(0) * I_f[:, tri_t].mean(dim=2)
            fWidM = W_f[:, tri_t].mean(dim=2)
            c1, c2 = 2.8269, 42.6843
        fPosC, fSpread, fIntC, fWidM = fPosC.reshape(-1), fSpread.reshape(-1), fIntC.reshape(-1), fWidM.reshape(-1)
        with torch.no_grad():
            ok = torch.isfinite(fPosC) & torch.isfinite(fIntC) & torch.isfinite(fWidM) & (fIntC > 0)
        fPosC, fSpread, fIntC, fWidM = fPosC[ok], fSpread[ok], fIntC[ok], fWidM[ok]
        pos_spread = fSpread.detach() > 0
        Lambda = torch.where(pos_spread, fWidM / torch.where(pos_spread, fSpread, torch.ones_like(fSpread)),
                             torch.full_like(fSpread, float('inf')))
        # Lambda = 0 (a facet whose mean width is exactly zero) gives gam = inf in
        # EasySpin, which sets it to 0 (pepper.py does the same); the double
        # where keeps the value and its gradient finite (0 * inf was NaN).
        pos_l = pos_spread & (Lambda.detach() > 0)
        Ls = torch.where(pos_l, Lambda, torch.ones_like(Lambda))
        gam = torch.where(pos_l, 1.0 / torch.sqrt(c1 * Ls ** 2 + c2 * Ls ** 4), torch.zeros_like(Lambda))
        fWidC = fWidM * (1.0 + 2.0 * gam)                        # Opt.Smoothing = 2
        _bins = _lorentzian_bins_t if strain_lorentz else gaussian_bins_t
        spec = _bins(x, fPosC, fWidC, fIntC, dx / 100.0)
        spec = spec / dx * (2.0 * math.pi)

    # Global line width and harmonic (EasySpin convspec; with strain the harmonic
    # of an unbroadened spectrum is taken by finite differences, as pepper does)
    lw = sys.get_lw()
    fwhm_g, fwhm_l = lw[0], lw[1]
    mod_amp = getattr(exp, 'ModAmp', 0.0)
    use_mod = mod_amp is not None and float(torch.as_tensor(mod_amp).detach()) > 0
    H = 0 if use_mod else int(exp.Harmonic)       # with modulation: convolve the absorption
    if has_strain and not _pos(fwhm_g) and not _pos(fwhm_l):
        for _ in range(H):
            spec = _pep._central_difference(spec, dx)
    elif _pos(fwhm_g) or _pos(fwhm_l):
        spec = _pep._lw_convolve(spec, dx, fwhm_g, fwhm_l, H, conv=_conv_t,
                                   pad_multiplier=opt.PaddingMultiplier)
    else:
        spec = convspec_t(spec, dx, fwhm_g, fwhm_l, deriv=H)
    if use_mod:
        from torchspin.dataproc import fieldmod_t
        spec = fieldmod_t(x, spec, mod_amp, int(exp.Harmonic))   # pseudo-modulation (Exp.ModAmp)
    return x, spec.cpu() if spec.device.type != 'cpu' else spec


def _lorentzian_bins_t(x: torch.Tensor, pos: torch.Tensor, fwhm: torch.Tensor, amp: torch.Tensor,
                       min_fwhm: float, chunk: int = 256) -> torch.Tensor:
    """Sum of bin-integrated Lorentzians (absorption), torch port of
    ``pepper._lorentzian_bins`` with phase 0; differentiable in ``pos``,
    ``fwhm`` and ``amp``."""
    n = x.shape[0]
    dev = pos.device
    out = torch.zeros(n, dtype=_F64, device=dev)
    if pos.numel() == 0:
        return out
    dx = float(x[1] - x[0])
    xr = x.to(dev)
    hw = torch.clamp(fwhm, min=min_fwhm) / 2.0
    for k0 in range(0, pos.numel(), chunk):
        p = pos[k0:k0 + chunk, None]; g = hw[k0:k0 + chunk, None]; a = amp[k0:k0 + chunk, None]
        hi = torch.atan((xr[None, :] + 0.5 * dx - p) / g)
        lo = torch.atan((xr[None, :] - 0.5 * dx - p) / g)
        out = out + (a * (hi - lo) / math.pi).sum(dim=0)
    return out


def _orientations_single(sys, exp, opt, x, dx, H0, mux, muy, muz, user_ori, strain_lorentz=False,
                         zeeman_ho=None, pairs=None, trans_all=False):
    """``Exp.Orientations`` on the graph: the stick sum of
    ``pepper._pepper_single``'s orientation branch — χ-averaged resonances at the
    given molecular-frame field directions, amplitude I·4π·w, per-line templates
    (strain width or Sys.lw(1) Gaussian, else Sys.lw(2) Lorentzian), the rest of
    Sys.lw convolved, harmonic as in pepper.  ``zeeman_ho`` (Options.QuadraticZeeman)
    and ``pairs`` (Opt.Transitions; ``trans_all``: 'all', Threshold 0) go to the
    resonance search as in pepper.  Differentiable in the spin-system tensors,
    Sys.lw and the orientation weights."""
    device = H0.device
    nPoints = x.shape[0]
    phi, theta, w = user_ori
    phi, theta, w = phi.to(device), theta.to(device), w.to(device)
    n_orient = phi.shape[0]

    def _nz(t):
        return t is not None and bool(torch.any(torch.as_tensor(t).detach() != 0))
    strain_present = any(_nz(getattr(sys, k, None)) for k in ('HStrain', 'gStrain', 'AStrain', 'DStrain'))
    use_perturb = (str(opt.Method).startswith('perturb') and sys.nElectrons == 1 and not strain_present
                   and not (float(sys.S[0]) > 0.5 and sys.D is not None))
    _warn_perturb_fallback(opt, use_perturb, sys, strain_present)
    Bs, Is, Ws, ks = [], [], [], []
    if use_perturb:
        from torchspin.resfields_perturb import resfields_perturb_batch
        B_lo, B_hi = float(exp.Range[0]), float(exp.Range[1])
        _w = B_hi - B_lo
        exp_search = _dc_replace(exp, Range=[max(0.0, B_lo - 0.2 * _w), B_hi + 0.2 * _w], CenterSweep=None)
        B_list, I_list = resfields_perturb_batch(sys, phi, theta, exp_search, opt,
                                                 order=_pep.PEPPER_PERTURB_ORDER.get(str(opt.Method), 2),
                                                 return_full=True)
        for k in range(n_orient):
            keep = (torch.isfinite(B_list[k]) & (I_list[k] != 0)).detach()
            Bs.append(B_list[k][keep]); Is.append(I_list[k][keep])
            ks.append(torch.full((int(keep.sum()),), k, dtype=torch.long, device=device))
    else:
        opt_rf = _dc_replace(opt, Threshold=0.0) if trans_all and opt.Threshold != 0 else opt
        batch = auto_batch_size(opt.BatchSize, H0.shape[0], n_orient)
        for s0 in range(0, n_orient, batch):
            e0 = min(s0 + batch, n_orient)
            B_list, I_list, W_list = resfields_batch(H0, mux, muy, muz, phi[s0:e0], theta[s0:e0], exp, opt_rf, sys=sys,
                                                     pairs=pairs, zeeman_ho=zeeman_ho)
            for j in range(e0 - s0):
                b = B_list[j]
                if b is None or b.numel() == 0:
                    continue
                Bs.append(b.to(_F64)); Is.append(I_list[j].to(_F64))
                if W_list[j] is not None and W_list[j].numel() == b.numel():
                    Ws.append(W_list[j].to(_F64))
                ks.append(torch.full((b.numel(),), s0 + j, dtype=torch.long, device=device))
    lw = sys.get_lw()
    fwhm_g, fwhm_l = lw[0], lw[1]
    has_strain = strain_present and len(Ws) == len(Bs) and len(Ws) > 0
    min_fwhm = dx / 100.0
    if Bs:
        B_all = torch.cat(Bs); k_all = torch.cat(ks)
        amp = torch.cat(Is) * (4.0 * math.pi) * w[k_all]
        if has_strain:
            _bins = _lorentzian_bins_t if strain_lorentz else gaussian_bins_t
            spec = _bins(x, B_all, torch.cat(Ws), amp, min_fwhm)
        elif _pos(fwhm_g):
            spec = gaussian_bins_t(x, B_all, torch.as_tensor(fwhm_g, dtype=_F64) * torch.ones_like(B_all), amp, min_fwhm)
        elif _pos(fwhm_l):
            spec = _lorentzian_bins_t(x, B_all, torch.as_tensor(fwhm_l, dtype=_F64) * torch.ones_like(B_all), amp, min_fwhm)
        else:
            spec = gaussian_bins_t(x, B_all, torch.zeros_like(B_all), amp, min_fwhm)
    else:
        spec = torch.zeros(nPoints, dtype=_F64, device=device) * w.sum()
    spec = spec / dx * (2.0 * math.pi)
    if has_strain:
        g_rem, l_rem = fwhm_g, fwhm_l
    elif _pos(fwhm_g):
        g_rem, l_rem = 0.0, fwhm_l
    else:
        g_rem, l_rem = 0.0, 0.0
    mod_amp = getattr(exp, 'ModAmp', 0.0)
    use_mod = mod_amp is not None and float(torch.as_tensor(mod_amp).detach()) > 0
    H = 0 if use_mod else int(exp.Harmonic)
    if not has_strain and not _pos(fwhm_g) and not _pos(fwhm_l):
        H = 0          # pepper's auto-harmonic: no broadening at all → stick absorption spectrum
        if use_mod:
            raise ValueError("With field modulation (Exp.ModAmp), Exp.Harmonic=0 does not work.")
    if _pos(g_rem) or _pos(l_rem):
        spec = _pep._lw_convolve(spec, dx, g_rem, l_rem, H, conv=_conv_t,
                                   pad_multiplier=opt.PaddingMultiplier)
    else:
        for _ in range(H):
            spec = _pep._central_difference(spec, dx)
    if use_mod:
        from torchspin.dataproc import fieldmod_t
        spec = fieldmod_t(x, spec, mod_amp, int(exp.Harmonic))
    return x, spec.cpu() if spec.device.type != 'cpu' else spec

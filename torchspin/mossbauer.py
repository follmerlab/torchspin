"""57Fe Mossbauer spectra from the same spin system as the EPR simulators.

The absorber nucleus has I = 1/2 in the ground state and I = 3/2 in the 14.4 keV state.  In
both, it feels the applied field, the hyperfine coupling to the electron spins and, in the
excited state only, the electric field gradient (EFG)::

    H_g = H_el + S.A.I_g             - mu_N g_g B.I_g
    H_e = H_el + (g_e/g_g) S.A.I_e   - mu_N g_e B.I_e  + H_Q + shift
    H_Q = (eQVzz/12) [3 Iz^2 - I(I+1) + eta (Ix^2 - Iy^2)]

``A`` (MHz) is the ground-state coupling that EPR and ENDOR measure.  Everything is written in
torch: gradients reach every tensor of the spin system, and of the experiment ``Shift``, ``Relaxation``
and ``PhononRate``.  Second derivatives are right except with ``PhononRate``.

Three methods.  ``'full'`` diagonalizes electrons and nucleus together.  ``'decoupled'``
diagonalizes the electrons alone and puts the nucleus of every electron level in the field of
its spin expectation value, ``B.I - <S>.A.I``; it fails for Kramers doublets in weak fields.
``'auto'`` diagonalizes the electrons, treats levels that the hyperfine coupling mixes together
with the nucleus, and adds the coupling to all other levels in second order.  It is about as
accurate as ``'full'`` and much faster for coupled spins.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Union

import numpy as np
import torch

from torchspin._jacobian import add_parts
from torchspin._linalg import eigh as _eigh
from torchspin.constants import AMU, BOLTZMANN, EVOLT, NMAGN, PLANCK
from torchspin.ham import ham
from torchspin.rotations import erot
from torchspin.spinops import sop
from torchspin.sphgrid import sphgrid
from torchspin.spinsystem import SpinSystem, nucspinkeep

__all__ = ['mossbauer', 'MossbauerExperiment', 'MossbauerOptions', 'mms2mhz', 'kg2mhz']

_C, _F = torch.complex128, torch.float64

# 57Fe.  Transition energy: Mossbauer Effect Data Center, 14.412497(3) keV.
# Moments (nuclear magnetons): IAEA nuclear moments database, ground +0.09044(7)
# (Phys. Rev. 139, A991), 14.4 keV state -0.1549(2) (Phys. Rev. 140, A875), the latter measured
# against the former.  The IAEA's recommended pair (+0.09020(4), -0.15531(18)) is corrected for
# shielding; the uncorrected pair is the one that goes with the g value in isotopedata.txt.
_EGAMMA_EV = 14412.497
_MU_G, _MU_E = 0.09044, -0.1549
_G_RATIO = (_MU_E / 1.5) / (_MU_G / 0.5)          # g_e / g_g
_CM_TO_MHZ = 29979.2458
_MMS_TO_MHZ = _EGAMMA_EV * EVOLT / PLANCK / 299792458.0 * 1e-9
_MODES = ('perpendicular', 'parallel', 'difference')


def mms2mhz(v):
    """Energy in MHz of a Doppler velocity in mm/s for the 14.4 keV line of 57Fe.

    Examples
    --------
    >>> from torchspin import mms2mhz
    >>> round(mms2mhz(1.0), 3)
    11.624
    """
    return v * _MMS_TO_MHZ


def kg2mhz(A):
    """57Fe hyperfine coupling in MHz from ``A/(g_n beta_n)`` in kG, the unit of the
    Mossbauer literature (multiply tesla by 10 first).  The sign is kept.

    Examples
    --------
    >>> from torchspin import kg2mhz
    >>> round(kg2mhz(-210.0), 2)
    -28.96
    """
    from torchspin.nucdata import nucgval
    return A * 0.1 * float(nucgval('57Fe')) * NMAGN / PLANCK * 1e-6


def doppler_shift(T, theta, mass: float = 57.0) -> torch.Tensor:
    """Second-order Doppler shift (mm/s) in the Debye model, zero-point motion included.

    Add it to :attr:`MossbauerExperiment.Shift` in fits of several temperatures; only its
    change with temperature can be measured, the rest is part of the isomer shift.

    Parameters
    ----------
    T : float
        Temperature (K).
    theta : float or torch.Tensor
        Mossbauer Debye temperature (K); gradients pass.
    mass : float, default 57.0
        Effective vibrating mass (u).

    Examples
    --------
    >>> from torchspin import doppler_shift
    >>> print(round(float(doppler_shift(300.0, 200.0) - doppler_shift(4.2, 200.0)), 3))
    -0.169
    """
    theta = torch.as_tensor(theta, dtype=_F)
    u, wu = np.polynomial.legendre.leggauss(60)
    u, wu = torch.as_tensor((u + 1) / 2, dtype=_F), torch.as_tensor(wu / 2, dtype=_F)
    # energy per atom / (k theta) = 9/8 + 9 (T/theta)^4 int_0^{theta/T} x^3/(e^x - 1) dx, with x = u theta/T
    x = (u * (theta / T)).clamp(max=700.0)                       # beyond: no contribution
    energy = 9 / 8 + 9 * (wu * u ** 3 / torch.expm1(x)).sum()
    return -BOLTZMANN * theta * energy / (2 * mass * AMU * 299792458.0) * 1e3


@dataclass
class MossbauerExperiment:
    """Settings of a Mossbauer measurement for :func:`mossbauer`.

    Parameters
    ----------
    Range : sequence of 2 floats, optional
        First and last velocity (mm/s) of an axis with ``nPoints`` points.
    nPoints : int, default 512
        Number of points of that axis.
    Velocity : array_like, optional
        The velocity axis itself (mm/s), e.g. that of folded data.  Give this or ``Range``.
    Field : float, default 0.0
        Applied field (mT).
    Temperature : float
        Sample temperature (K).  Required.
    Mode : {'perpendicular', 'parallel', 'difference'}
        Direction of the gamma rays relative to the field.  ``'difference'`` is perpendicular
        minus parallel.
    Relaxation : {'slow', 'fast'} or float or torch.Tensor
        Electron spin relaxation relative to the nuclear precession.  A number is a rate (1/s):
        at this rate the electrons return to thermal equilibrium from any state (strong
        collisions, one rate for all levels).  Between about 1e6 and 1e10 it shapes the spectrum;
        fit its logarithm.  ``'slow'``: every
        electron level gives its own spectrum.  ``'fast'``: the nucleus sees the thermal
        average of the spin.
    PhononRate : float or torch.Tensor, optional
        Relaxation by phonons, on top of ``Relaxation`` ('slow' or a rate).  The electrons go from
        level a to level b at ``PhononRate`` times ``|<b|(Si Sj + Sj Si)/2|a>|^2 gap^3 / (1 - exp(-gap/kT))``,
        summed over i, j = x, y, z (of every spin), with the gap ``E_a - E_b`` in 1/cm.  One constant (1/s, for a gap of
        1/cm) describes all fields and temperatures; fit its logarithm.  Other nuclei are left out, and S = 1/2 does
        not relax this way (the operators are constants).
    Shift : float or torch.Tensor, default 0.0
        Added to the isomer shift of every site (mm/s): the second-order Doppler shift, which
        depends on temperature, or an error of the velocity zero.
    """
    Range: Optional[list] = None
    nPoints: int = 512
    Velocity: Optional[object] = None
    Field: float = 0.0
    Temperature: Optional[float] = None
    Mode: str = 'perpendicular'
    Relaxation: Union[str, float, torch.Tensor] = 'slow'
    PhononRate: Union[None, float, torch.Tensor] = None
    Shift: Union[float, torch.Tensor] = 0.0


@dataclass
class MossbauerOptions:
    """Numerical settings for :func:`mossbauer`.

    Parameters
    ----------
    Method : {'auto', 'full', 'decoupled'}
        See :mod:`torchspin.mossbauer`.  ``'full'`` and ``'decoupled'`` are for comparison.
        Fast relaxation is always decoupled.
    GridSize : int, default 64
        Powder grid, knots per quarter meridian.  For iron(III) with 0.3 mm/s lines in 50 mT, 32
        leaves an error of up to 4 % of the maximum, 64 of 0.7 %.  Start fits of coupled pairs with
        12 to 24 and finish with a finer grid.
    GridSymmetry : str, default 'Ci'
        Symmetry of the powder grid.  ``'Ci'`` is right for every system; ``'D2h'`` is four
        times faster and right only if all tensors (EFG included) share their axes.
    OtherNuclei : bool, default True
        Whether the other nuclei of the system are included.  Each multiplies the number of
        states by 2I+1 in ``'full'``; ``'auto'`` includes them only where they matter.
        ``'decoupled'`` never includes them.
    DecoupledLimit : float, default 0.02
        ``'auto'`` treats levels together when hyperfine coupling / level distance is larger.
    PopulationCutoff : float, default 1e-6
        Levels with a smaller share of the population are left out.
    IntensityCutoff : float, default 1e-6
        Lines weaker than this fraction of the strongest are left out.
    """
    Method: str = 'auto'
    GridSize: int = 64
    GridSymmetry: str = 'Ci'
    OtherNuclei: bool = True
    DecoupledLimit: float = 0.02
    PopulationCutoff: float = 1e-6
    IntensityCutoff: float = 1e-6


# ---------------------------------------------------------------------------
# Nucleus
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _nuclear_operators():
    """``(I_g, I_e, M)``: spin operators of both states, and the M1 transition operator
    ``M[c, m_e, m_g]`` for c = x, y, z (Clebsch-Gordan coefficients <1/2 m_g 1 q|3/2 m_e>)."""
    Ig = torch.stack([sop([0.5], [[1, c]]) for c in (1, 2, 3)]).to(_C)
    Ie = torch.stack([sop([1.5], [[1, c]]) for c in (1, 2, 3)]).to(_C)
    a, b = math.sqrt(1 / 3), math.sqrt(2 / 3)
    plus, zero, minus = (torch.zeros(4, 2, dtype=_C) for _ in range(3))
    plus[0, 0], plus[1, 1] = 1.0, a
    zero[1, 0], zero[2, 1] = b, b
    minus[2, 0], minus[3, 1] = a, 1.0
    s = 1 / math.sqrt(2)
    return Ig, Ie, torch.stack([s * (minus - plus), 1j * s * (minus + plus), zero])


def _quadrupole(sys: SpinSystem, i: int, Ie) -> torch.Tensor:
    """Quadrupole Hamiltonian (MHz) of the excited state in the molecular frame."""
    if sys.QuadSplit is None:
        return torch.zeros(4, 4, dtype=_C)
    eta = torch.zeros((), dtype=_F) if sys.EFGeta is None else sys.EFGeta[i]
    c = mms2mhz(sys.QuadSplit[i]) / torch.sqrt(1 + eta ** 2 / 3) / 6      # eQVzz/12
    P = torch.diag(torch.stack([c * (eta - 1), -c * (eta + 1), 2 * c]))
    if sys.EFGFrame is not None:
        R = erot(sys.EFGFrame[i]).to(_F)                                  # molecule -> EFG
        P = R.T @ P @ R
    return torch.einsum('ab,aij,bjk->ik', P.to(_C), Ie, Ie)


def _hyperfine(sys: SpinSystem, i: int) -> list:
    """Molecular-frame ``A`` (MHz) of nucleus ``i`` with every electron spin."""
    out = []
    for e in range(sys.nElectrons):
        cols = slice(3 * e, 3 * e + 3)
        if sys.A is None:
            out.append(torch.zeros(3, 3, dtype=_F))
            continue
        A = sys.A[3 * i:3 * i + 3, cols] if sys.fullA else torch.diag(sys.A[i, cols])
        R = erot(sys.AFrame[i, cols]).to(_F)
        out.append(R.T @ A.to(_F) @ R)
    return out


def _polarization(n: torch.Tensor, mode: str) -> torch.Tensor:
    """Weight matrices for ``M_c* M_d``: unpolarized gamma rays along the field, or averaged
    over the directions perpendicular to it."""
    nn, one = n[:, :, None] * n[:, None, :], torch.eye(3, dtype=_F)
    par, perp = one - nn, 0.5 * (one + nn)
    return {'parallel': par, 'perpendicular': perp, 'difference': perp - par}[mode].to(_C)


# ---------------------------------------------------------------------------
# Line shape
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _weideman(N: int = 40):
    """Coefficients of Weideman's rational approximation of the Faddeeva function
    (SIAM J. Numer. Anal. 31, 1497 (1994))."""
    M = 2 * N
    L = math.sqrt(N / math.sqrt(2))
    t = L * np.tan(np.arange(-M + 1, M) * np.pi / M / 2)
    f = np.concatenate([[0.0], np.exp(-t ** 2) * (L ** 2 + t ** 2)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * M)
    return L, [float(x) for x in a[1:N + 1][::-1]]


def _faddeeva(z: torch.Tensor) -> torch.Tensor:
    L, a = _weideman()
    d = L - 1j * z
    Z = (L + 1j * z) / d
    p = torch.full_like(Z, a[0])
    for c in a[1:]:
        p = p * Z + c
    return 2 * p / d ** 2 + 1 / math.sqrt(math.pi) / d


def _voigt(x: torch.Tensor, lw: torch.Tensor) -> torch.Tensor:
    """Area-normalized line of FWHM ``lw = [Gaussian, Lorentzian]``."""
    if float(lw[0].detach()) == 0.0:             # even in the Gaussian width: zero gradient there
        h = lw[1] / 2
        return h / math.pi / (x ** 2 + h ** 2) + 0.0 * lw[0]
    s = lw[0] / math.sqrt(8 * math.log(2)) * math.sqrt(2)
    return _faddeeva(torch.complex(x / s, (lw[1] / 2 / s).expand_as(x))).real / (s * math.sqrt(math.pi))


def _draw(v, pos, amp, lw) -> torch.Tensor:
    out = torch.zeros_like(v)
    step = max(1, 4_000_000 // max(v.numel(), 1))
    for k in range(0, pos.numel(), step):
        out = out + _voigt(v[:, None] - pos[None, k:k + step], lw) @ amp[k:k + step]
    return out


def _share(x, amp, n: int) -> torch.Tensor:
    """Collect ``amp[line, ...]`` at positions ``x`` (in steps, 0 <= x < n - 3) on ``n`` points;
    point ``k`` is at ``k - 1``.  Each value is shared among four points with cubic Lagrange
    weights, which stay differentiable in ``x``."""
    k = torch.floor(x.detach())
    t = (x - k)[:, None]
    k = k.to(torch.long)
    out = torch.zeros((n, *amp.shape[1:]), dtype=_F)
    for m, w in enumerate((-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2,
                           -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6)):
        out = out.index_add(0, k + m, w * amp)
    return out


def _sum_lines(v, pos, amp, lw, cutoff: float, shifts=(0.0,), direct: int = 2000,
               density: int = 200) -> list:
    """Spectra of lines at ``pos`` (mm/s): one for each column of the areas ``amp`` and the
    displacement in ``shifts``.

    Up to ``direct`` lines are drawn one by one.  More are first collected (:func:`_share`), once
    for all spectra: lines within ten widths of the velocity range on an axis with at least
    ``density`` points per width (errors below 1e-8 of the maximum, about 2e-6 in the derivative
    by the position), and lines farther out, of which only smooth tails are seen, by the logarithm
    of their distance.  If the velocities are evenly spaced, the first part is one convolution
    with the line shape, which carries the displacement.
    """
    size = amp.detach().abs()
    keep = (size > cutoff * size.amax(0)).any(-1)
    centre = sum(float(torch.as_tensor(x).detach()) for x in shifts) / len(shifts)
    pos, amp = pos[keep] + centre, amp[keep]
    shifts = [x - centre for x in shifts]
    if pos.numel() <= direct:
        return [_draw(v - x, pos, a, lw) for x, a in zip(shifts, amp.unbind(-1))]
    width = float(lw.detach().max())
    first, last = float(v.min()), float(v.max())
    dx = width / density
    dv = float(v[-1] - v[0]) / max(v.numel() - 1, 1)
    even = v.numel() > 1 and dv > 0 and bool(((v[1:] - v[:-1]) - dv).abs().max() < 1e-9 * dv)
    if even:                                                    # velocities fall on points
        stride = int(np.ceil(dv / dx))
        dx = dv / stride
    margin = 10 * density + int(np.ceil(max(abs(float(torch.as_tensor(x).detach())) for x in shifts) / dx))
    lo = first - margin * dx
    n = int(np.ceil((last - first) / dx)) + 2 * margin + 5
    x = (pos - lo) / dx
    low, high = x.detach() < 0, x.detach() >= n - 4
    near = ~(low | high)
    if bool(near.all()):
        h = _share(x, amp, n)
    else:
        h = _share(x[near], amp[near], n)
    if even:                                                    # v[i] is point margin + 1 + i * stride
        axis = dx * torch.arange(-n, n, dtype=_F)
        shape = torch.stack([_voigt(axis - d, lw) for d in shifts], -1)
        full = torch.fft.irfft(torch.fft.rfft(h, 2 * n, 0) * torch.fft.rfft(torch.roll(shape, -n, 0), 2 * n, 0),
                               2 * n, 0)
        out = list(full[margin + 1 + stride * torch.arange(v.numel())].unbind(-1))
    else:
        grid = lo + dx * (torch.arange(n, dtype=_F) - 1)
        out = [_draw(v - d, grid, a, lw) for d, a in zip(shifts, h.unbind(-1))]
    for far, edge, sign in ((low, first, -1.0), (high, last, 1.0)):
        if bool(far.any()):
            u = torch.log(sign * (pos[far] - edge)) / 0.02
            u0 = float(torch.floor(u.detach().min()))
            m = int(float(u.detach().max()) - u0) + 5
            at = edge + sign * torch.exp(0.02 * (u0 - 1 + torch.arange(m, dtype=_F)))
            tail = _share(u - u0, amp[far], m)
            out = [y + _draw(v - d, at, a, lw) for y, d, a in zip(out, shifts, tail.unbind(-1))]
    return out


# ---------------------------------------------------------------------------
# Electrons and methods
# ---------------------------------------------------------------------------

def _along(ops, n):
    return torch.einsum('nc,cij->nij', n.to(_C), torch.stack(list(ops)))


def _electron_spins(sys: SpinSystem) -> torch.Tensor:
    """``S[e, c]`` in the space of ``sys``."""
    return torch.stack([torch.stack([sop(sys.Spins, [[e + 1, c]]) for c in (1, 2, 3)])
                        for e in range(sys.nElectrons)]).to(_C)


def _decoupled(site, el, n, w, exp, opt):
    H, S = el
    beta = 1e6 * PLANCK / (BOLTZMANN * exp.Temperature)
    if _is(exp, 'fast'):
        # Tr(S exp(-beta H))/Z needs no eigenvectors: smooth at level crossings
        E0 = torch.linalg.eigvalsh(H.detach())[:, 0]
        one = torch.eye(H.shape[-1], dtype=_C)
        rho = torch.linalg.matrix_exp(-beta * (H - E0[:, None, None] * one))
        rho = rho / torch.einsum('nii->n', rho)[:, None, None]
        s = torch.einsum('ecij,nji->nec', S, rho).real[:, None]
        p = torch.ones(len(w), 1, dtype=_F)
    else:
        E, V = _eigh(H)
        p = torch.softmax(-beta * (E - E[:, :1]), -1)
        k = p.detach().amax(0) > opt.PopulationCutoff
        p, V = p[:, k], V[:, :, k]
        s = torch.einsum('nia,ecij,nja->naec', V.conj(), S, V).real
    Ig, Ie, M = _nuclear_operators()
    a = torch.einsum('naec,eck->nak', s, torch.stack(site['A']))          # MHz, along I
    b = site['gB'] * n[:, None, :]
    Hg = torch.einsum('nak,kij->naij', (a - b).to(_C), Ig)
    He = torch.einsum('nak,kij->naij', (_G_RATIO * (a - b)).to(_C), Ie) + site['HQ']
    Eg, Vg = _eigh(Hg.reshape(-1, 2, 2))
    Ee, Ve = _eigh(He.reshape(-1, 4, 4))
    rep = p.shape[1]
    t = torch.einsum('nxi,cxy,nyj->ncij', Ve.conj(), M, Vg)
    R = _polarization(n, exp.Mode).repeat_interleave(rep, 0)
    amp = torch.einsum('ncd,ncij,ndij->nij', R, t.conj(), t).real
    amp = amp * (w[:, None] * p).reshape(-1)[:, None, None] * (3 / 8)     # area 1
    return Ee[:, :, None] - Eg[:, None, :], amp


def _full(site, el, n, w, exp, opt):
    H, S = el
    Ig, Ie, M = _nuclear_operators()
    d = H.shape[-1]
    one = torch.eye(d, dtype=_C)
    X = torch.einsum('eck,ecij->kij', torch.stack(site['A']).to(_C), S)

    def total(Hx, I, scale, extra):
        q = I.shape[-1]
        hf = sum(torch.kron(X[k], I[k]) for k in range(3))
        fixed = scale * hf + (0 if extra is None else torch.kron(one, extra))
        z = scale * site['gB'] * _along([torch.kron(one, i) for i in I], n_)
        return torch.einsum('nij,kl->nikjl', Hx, torch.eye(q, dtype=_C)).reshape(-1, d * q, d * q) + fixed - z

    beta = 1e6 * PLANCK / (BOLTZMANN * exp.Temperature)
    pos, amp = [], []
    step = max(1, 2_000_000 // (4 * d) ** 2)
    for k in range(0, len(w), step):
        n_ = n[k:k + step]
        Eg, Vg = _eigh(total(H[k:k + step], Ig, 1.0, None))
        Ee, Ve = _eigh(total(H[k:k + step], Ie, _G_RATIO, site['HQ']))
        p = torch.softmax(-beta * (Eg - Eg[:, :1]), -1)
        keep = p.detach().amax(0) > opt.PopulationCutoff
        p, Eg, Vg = p[:, keep], Eg[:, keep], Vg[:, :, keep]
        t = torch.einsum('nxai,cab,nxbj->ncij', Ve.reshape(-1, d, 4, 4 * d).conj(), M,
                         Vg.reshape(-1, d, 2, Vg.shape[-1]))
        a = torch.einsum('ncd,ncij,ndij->nij', _polarization(n_, exp.Mode), t.conj(), t).real
        amp.append((a * p[:, None, :] * w[k:k + step, None, None] * (3 / 4)).reshape(-1))
        pos.append((Ee[:, :, None] - Eg[:, None, :]).reshape(-1))
    return torch.cat(pos), torch.cat(amp)


def _levels(E, V, X, m: int, limit: float, rates=()):
    """Hyperfine matrix elements ``T[n, u, a, b]`` of the operators ``X[u]`` between the lowest
    ``m`` electron levels and all levels, the block of every level, and the weights of the
    second-order correction.

    Levels whose coupling exceeds ``limit`` times their distance, at that orientation, go into
    one block with everything between them.  With relaxation at ``rates`` (MHz), so do levels whose
    mixing would broaden the lines by more than 0.004 mm/s, ``t^2 rate / (distance^2 + rate^2)``.
    """
    T = torch.einsum('nia,uij,njb->nuab', V[:, :, :m].conj(), X, V)
    gap = E[:, None, :] - E[:, :m, None]
    with torch.no_grad():
        size = gap.abs().clamp_min(1e-6)
        size.diagonal(dim1=1, dim2=2).fill_(math.inf)
        t = T.abs().pow(2).reshape(T.shape[0], -1, 3, *T.shape[2:]).sum(2).amax(1).sqrt()
        linked = (0.87 * t / size > limit) | (size < 1e-3)       # 3/2 |g_e/g_g| = 0.86; equal levels
        for rate in rates:
            linked = linked | ((0.87 * t) ** 2 * rate / (size ** 2 + rate ** 2) > 0.004 * _MMS_TO_MHZ)
        index = torch.arange(m)
        reach = torch.where(linked[:, :, :m], index, -1).amax(-1)
        reach = torch.maximum(reach, index).cummax(-1).values    # last level tied to 0..k
        first = torch.ones_like(reach, dtype=torch.bool)
        first[:, 1:] = reach[:, :-1] < index[1:]
        block = first.cumsum(-1)
        apart = ~linked & (size > 1e-3)                          # equal levels that do not couple
        apart[:, :, :m] &= block[:, :, None] != block[:, None, :]
        apart.diagonal(dim1=1, dim2=2).fill_(False)
    inverse = torch.where(apart, 1.0 / torch.where(apart, gap, 1.0), 0.0)
    return T, first, inverse


def _nuclear_space(core, site, others: list, n):
    """Nuclear operators in the space (other nuclei) x 57Fe, for both states of 57Fe:
    ``(O, OO, H1)`` with the spins that couple to the electrons, their products, and the
    Hamiltonian of the nuclei alone at every orientation; and the transition operators."""
    Ig, Ie, M = _nuclear_operators()
    r, own, spins = 1, None, []
    if others:
        sub = nucspinkeep(core, others)
        H0, *mu = ham(sub)
        r = math.prod(int(round(2 * float(x) + 1)) for x in sub.I)
        d = H0.shape[-1] // r
        # the part of the Hamiltonian without electron operators: trace over the electrons
        part = [torch.einsum('iaib->ab', o.reshape(d, r, d, r)) / d for o in (H0, *mu)]
        part = [o - torch.eye(r, dtype=_C) * torch.trace(o) / r for o in part]
        own = part[0] - site['B'] * _along(part[1:], n)
        spins = [sop([float(x) for x in sub.I], [[k + 1, c]]).to(_C) for k in range(len(others)) for c in (1, 2, 3)]
    one = torch.eye(r, dtype=_C)
    states = []
    for I, scale, HQ in ((Ig, 1.0, None), (Ie, _G_RATIO, site['HQ'])):
        unit = torch.eye(I.shape[-1], dtype=_C)
        O = torch.stack([scale * torch.kron(one, i) for i in I] + [torch.kron(o, unit) for o in spins])
        H1 = -site['gB'] * _along(O[:3], n)
        if HQ is not None:
            H1 = H1 + torch.kron(one, HQ)
        if own is not None:
            H1 = H1 + torch.einsum('nab,xy->naxby', own, unit).reshape(H1.shape)
        states.append((O, torch.einsum('uxy,vyz->uvxz', O, O), H1))
    return states, torch.stack([torch.kron(one, c) for c in M]), r


def _blocks(sites, core, rest, el, n, w, temperatures, modes, opt, rates=(None,)):
    """Lines of every site for slow relaxation, exact within blocks of electron levels.

    The hyperfine coupling to levels outside a block enters in second order, so the error is of
    third order in coupling / distance.  Returns ``[(pos, amp[line, measurement])]``.
    ``core`` is the spin system, ``rest`` lists for every site the other nuclei to include.
    For measurements with a relaxation rate in ``rates`` (None: slow), ``amp`` is replaced by
    what :func:`_relaxing` needs.
    """
    H, S = el
    moving = any(x is not None for x in rates)
    beta = [1e6 * PLANCK / (BOLTZMANN * t) for t in temperatures]
    E, V = _eigh(H)
    p = torch.softmax(-min(beta) * (E - E[:, :1]).detach(), -1)
    m = max(1, int((p.amax(0) > opt.PopulationCutoff).sum()))
    nuclei = sorted({s['i'] for s in sites}.union(*rest))
    X = torch.cat([torch.einsum('eck,ecij->kij', torch.stack(_hyperfine(core, j)).to(_C), S) for j in nuclei])
    T, first, inverse = _levels(E, V, X, m, opt.DecoupledLimit,
                                [float(torch.as_tensor(x).detach()) / (2e6 * math.pi) for x in rates if x is not None])

    # blocks of equal size, from all orientations, are one batch
    o, start = torch.nonzero(first, as_tuple=True)
    end = torch.where(torch.roll(o, -1) == o, torch.roll(start, -1), m)
    end[-1] = m
    spaces, found, coherence = {}, [[] for _ in sites], [[] for _ in sites]
    W = V[:, :, :m].mH @ H @ V[:, :, :m]        # E, and for equal levels the derivative that couples them
    level_p = [torch.softmax(-b * (E[:, :m] - E[:, :1]), -1) for b in beta] if moving else []

    def solve(s, others, q, a, near, second):
        """Energies and transition amplitudes of site ``s`` in blocks ``a`` at orientations ``q``."""
        key = (s, *others)
        if key not in spaces:
            spaces[key] = _nuclear_space(core, sites[s], others, n)
        states, M, r = spaces[key]
        z = a.shape[1]
        u = [3 * nuclei.index(j) + x for j in (sites[s]['i'], *others) for x in range(3)]
        levels = W[q[:, None, None], a[:, :, None], a[:, None, :]]
        levels = (levels + levels.mH) / 2
        level = []
        for O, OO, H1 in states:
            x = O.shape[-1]
            h = (torch.einsum('bac,xy->baxcy', levels, torch.eye(x, dtype=_C))
                 + torch.einsum('buac,uxy->baxcy', near[:, u], O)
                 + torch.einsum('buavc,uvxy->baxcy', second[:, u][:, :, :, u], OO)
                 + torch.einsum('ac,bxy->baxcy', torch.eye(z, dtype=_C), H1[q]))
            level.append(_eigh(h.reshape(-1, z * x, z * x)))
        (Eg, Vg), (Ee, Ve) = level
        t = None
        if None in rates:
            t = torch.einsum('cay,bxyj->bcxaj', M, Vg.reshape(-1, z, 2 * r, 2 * r * z))
            t = torch.einsum('bxai,bcxaj->bcij', Ve.reshape(-1, z, 4 * r, 4 * r * z).conj(), t)
        found[s].append((q, Eg, Ee, t, r))
        if moving:
            # <e|<g| part of every line's coherence, summed over electron levels and other nuclei,
            # and the same for its start from thermal equilibrium at each temperature
            e, g = (x.reshape(-1, z * r, k, x.shape[-1]).transpose(1, 2).flatten(0, 1) for x, k in ((Ve, 4), (Vg, 2)))

            def lines(weight):
                x = e if weight is None else e * weight.repeat_interleave(r, 1).repeat_interleave(4, 0)[:, :, None]
                x = x.reshape(-1, 4, z * r, 4 * r * z)[:, :, None].transpose(-1, -2)
                y = g.reshape(-1, 1, 2, z * r, 2 * r * z)
                c = (x @ y.conj()).flatten(1, 2).flatten(2)                # (block, 8, line)
                return c.transpose(1, 2).reshape(-1, 8)

            coherence[s].append((lines(None), [None if rate is None else lines((lp[q[:, None], a] / r).to(_C)).conj()
                                               for lp, rate in zip(level_p, rates)]))

    states = max(math.prod(int(round(2 * float(core.I[j]) + 1)) for j in others) for others in rest)
    for z in torch.unique(end - start).tolist():
        pick = torch.nonzero(end - start == z).reshape(-1)
        step = max(1, 40_000_000 // (T.shape[1] * z * T.shape[3] + (8 * z * states) ** 2))
        for c in range(0, len(pick), step):
            k = pick[c:c + step]
            q, a = o[k], start[k][:, None] + torch.arange(z)
            row = T[q[:, None], :, a].transpose(1, 2)                      # (block, u, z, level)
            near = torch.gather(row, 3, a[:, None, None, :].expand(-1, row.shape[1], z, -1))
            nu = row.shape[1]
            left = (row * inverse[q[:, None], a][:, None]).reshape(len(k), nu * z, -1)
            second = (left @ row.reshape(len(k), nu * z, -1).mH).reshape(len(k), nu, z, nu, z)
            second = -0.5 * (second + second.reshape(len(k), nu * z, nu * z).mH.reshape(second.shape))
            for s, (site, others) in enumerate(zip(sites, rest)):
                if z > 1 or not others:
                    solve(s, others, q, a, near, second)
                    continue
                # single levels: other nuclei matter only through the second-order cross term;
                # below 0.1 MHz (0.01 mm/s) they are left out
                at = 3 * nuclei.index(site['i'])
                cross = [second.detach()[:, at:at + 3, :, 3 * nuclei.index(j):3 * nuclei.index(j) + 3]
                         .abs().amax((1, 2, 3, 4)) > 0.1 for j in others]
                code = sum(x.to(torch.long) << b for b, x in enumerate(cross))
                for value in torch.unique(code).tolist():
                    g = torch.nonzero(code == value).reshape(-1)
                    solve(s, [j for b, j in enumerate(others) if value >> b & 1], q[g], a[g], near[g], second[g])

    base = E[:, 0].detach()
    out = []
    for part in found:
        shares = []
        for b, rate in zip(beta, rates):
            if rate is not None:
                shares.append(None)
                continue
            f = [torch.exp(-b * (Eg - base[q, None])) / r for q, Eg, _, _, r in part]
            Z = torch.zeros(len(w), dtype=_F)
            for (q, *_), x in zip(part, f):
                Z = Z.index_add(0, q, x.sum(-1))
            shares.append([w[q, None] * x / Z[q, None] for (q, *_), x in zip(part, f)])
        strength = {}
        for mode in dict.fromkeys(mode for mode, rate in zip(modes, rates) if rate is None):
            R = _polarization(n, mode)
            strength[mode] = [(torch.einsum('bcd,bcij->bdij', R[q], t.conj()) * t).sum(1).real * (3 / 4)
                              for q, _, _, t, _ in part]
        pos = torch.cat([(Ee[:, :, None] - Eg[:, None, :]).reshape(-1) for _, Eg, Ee, _, _ in part])
        slow = [torch.cat([(x * f[:, None, :]).reshape(-1) for x, f in zip(strength[mode], share)])
                for mode, share in zip(modes, shares) if share is not None]
        out.append((pos, torch.stack(slow, -1) if slow else None))
    if not moving:
        return out

    # lines of one orientation in one row, for every site
    dense = []
    for (pos, _), part, parts in zip(out, found, coherence):
        q = torch.cat([q[:, None].expand(-1, Ee.shape[1] * Eg.shape[1]).reshape(-1) for q, Eg, Ee, _, _ in part])
        u = torch.cat([x for x, _ in parts])
        start = [None if rate is None else torch.cat([x[k] for _, x in parts]) for k, rate in enumerate(rates)]
        # lines left out here are lumped together in _relaxing; weak ones can carry a derivative
        size = sum(x.detach().abs().amax(-1) for x in start if x is not None) * u.detach().abs().amax(-1)
        strong = torch.nonzero(size > (1e-14 if states == 1 else 1e-9)).reshape(-1)
        order = strong[torch.argsort(q[strong], stable=True)]
        count = torch.bincount(q[order], minlength=len(w))
        slot = torch.arange(len(order)) - (count.cumsum(0) - count)[q[order]]

        def fill(x):                                            # (line, ...) -> (orientation, slot, ...)
            return torch.zeros((len(w), int(count.max()), *x.shape[1:]), dtype=x.dtype).index_put(
                (q[order], slot), x[order])

        dense.append((fill(pos), fill(u), [None if x is None else fill(x) for x in start]))
    return [(pos, amp, x) for (pos, amp), x in zip(out, dense)]


def _gauss_nodes(lw, half: float):
    """Displacements (mm/s, on the graph) and weights that average a Lorentzian of half width at least
    ``half`` over the Gaussian width ``lw[0]``, within 0.1 % of the maximum."""
    sigma = float(lw[0].detach()) / math.sqrt(8 * math.log(2))
    if sigma == 0:
        return [(0.0, 1.0)]
    n = math.ceil(4.5 / min(0.9, 0.8 * half / sigma))
    if n > 500:
        raise ValueError('mossbauer: with a relaxation rate, the Lorentzian width lwMoss[1] must not be so much smaller '
                         'than the Gaussian width lwMoss[0]; the natural width is about 0.2 mm/s.')
    x = np.linspace(-4.5, 4.5, 2 * n + 1)
    a = np.exp(-x ** 2 / 2)
    return [(lw[0] / math.sqrt(8 * math.log(2)) * float(xi), float(ai)) for xi, ai in zip(x, a / a.sum())]


def _relaxing(v, pos, u, start, rate, lw, n, w, mode) -> torch.Tensor:
    """Spectrum with electron relaxation at ``rate`` (mm/s), for lines ``pos[n, line]`` (mm/s).

    Strong collisions: at random times the electrons (and other nuclei) return to thermal
    equilibrium, whatever state they were in, and the coherence of 57Fe survives.  With the
    resolvent without returns, ``g = sum_line u start / (width/2 + rate + i (v - pos))`` (8 x 8),
    the sum over any number of returns is ``g (1 - rate g)^-1``.
    """
    M = _nuclear_operators()[2].reshape(3, 8)
    half = lw[1] / 2 + rate
    nodes = _gauss_nodes(lw, float(torch.as_tensor(half).detach()))
    K = (u[:, :, :, None] * start[:, :, None, :]).flatten(2)    # (n, line, 64)
    # all lines together are the identity: what is missing (weak lines) goes to velocity 0, so that
    # returns conserve the area at any rate
    K = torch.cat([K, torch.eye(8, dtype=_C).reshape(-1) - K.sum(1, keepdim=True)], 1)
    pos = torch.cat([pos, torch.zeros(len(pos), 1, dtype=_F)], 1)
    R = _polarization(n, mode)
    left = torch.einsum('n,ncd,cx->ndx', w.to(_C), R, M.conj())
    one = torch.eye(8, dtype=_C)
    out = torch.zeros_like(v)
    for shift, a in nodes:
        d = (v + shift)[None, :, None] - pos[:, None, :]
        size = half ** 2 + d ** 2
        g = torch.bmm(torch.complex(half / size, -d / size), K).unflatten(2, (8, 8))
        y = torch.linalg.solve(one - rate * g, M.T.expand(*g.shape[:2], 8, 3))
        out = out + a * torch.einsum('ndx,nvxy,nvyd->v', left, g, y).real
    return out * 3 / (8 * math.pi)


def _jumps(E, V, S, T: float) -> torch.Tensor:
    """Phonon operators ``J[n, k, b, a]`` between electron levels for ``PhononRate = 1``:
    ``sum_k |J[k, b, a]|^2`` is the rate (1/s) from a to b."""
    S = S.reshape(-1, 3, *S.shape[-2:])
    Q = torch.einsum('eiab,ejbc->eijac', S, S)
    Q = ((Q + Q.transpose(1, 2)) / 2).flatten(0, 2)
    gap = (E[:, None, :] - E[:, :, None]) / _CM_TO_MHZ
    kT = BOLTZMANN * T / PLANCK * 1e-6 / _CM_TO_MHZ
    x = gap / kT
    near = x.abs() < 1e-6
    safe = torch.where(near, 1.0, x)
    size = gap * torch.sqrt(kT * torch.where(near, 1 + x / 2, safe / -torch.expm1(-safe)))
    return torch.einsum('nib,kij,nja->nkba', V.conj(), Q, V) * size[:, None]


def _phonons(v, site, core, el, n, w, T: float, rate, constant, lw, mode, opt) -> torch.Tensor:
    """Spectrum with phonon relaxation (``constant``) and strong collisions at ``rate`` (both 1/s).

    The coherence between the two states of 57Fe is a matrix in the electron levels; elements
    within the blocks of :func:`_levels` are kept.  Its equation of motion, with the phonon operators
    in Lindblad form, is solved at every velocity from one diagonalization for each orientation.
    """
    H, S = el
    full = _eigh(H)
    E, V = full
    p = torch.softmax(-1e6 * PLANCK / (BOLTZMANN * T) * (E - E[:, :1]), -1)
    m = max(1, int((p.detach().amax(0) > opt.PopulationCutoff).sum()))
    unit = 1 / (2e6 * math.pi)                                  # 1/s -> MHz
    with torch.no_grad():       # empty levels count too where relaxation passes through them (Orbach): above 0.001 mm/s
        reached = (_jumps(E, V, S, T).abs().pow(2).sum(1).amax(0) * float(torch.as_tensor(constant)) * unit
                   > 1e-3 * _MMS_TO_MHZ)                       # [to, from]
        while m < E.shape[1]:
            far = torch.nonzero(reached[m:, :m].any(1)).reshape(-1)
            if not len(far):
                break
            m += int(far[-1]) + 1
    E, V, p = E[:, :m], V[:, :, :m], p[:, :m] / p[:, :m].sum(-1, keepdim=True)
    W = V.mH @ H @ V                            # E, and for equal levels the derivative that couples them
    W = (W + W.mH) / 2
    J, strength = _jumps(E, V, S, T), torch.as_tensor(constant, dtype=_F) * unit
    loss = strength * torch.einsum('nkba,nkbc->nac', J.conj(), J)
    X = torch.einsum('eck,ecij->kij', torch.stack(_hyperfine(core, site['i'])).to(_C), S)
    leave = loss.detach().diagonal(dim1=1, dim2=2).real + float(torch.as_tensor(rate).detach()) * unit
    coupling, first, inverse = _levels(*full, X, m, opt.DecoupledLimit, [leave[:, :, None]])
    states, M, _ = _nuclear_space(core, site, [], n)
    left = coupling * inverse[:, None]
    second = -0.5 * torch.einsum('nuab,nvcb->nuavc', left, coupling.conj())
    second = second + torch.einsum('nuavc->nvcua', second).conj()
    near = coupling[..., :m]
    M = M.reshape(3, 8)
    end = torch.einsum('ncd,cx->ndx', _polarization(n, mode), M.conj())
    nodes = _gauss_nodes(lw, float(lw[1].detach()) / 2)
    at = torch.cat([v + shift for shift, _ in nodes])            # mm/s
    out = torch.zeros_like(at)
    codes, which = torch.unique(first, dim=0, return_inverse=True)
    for c, code in enumerate(codes):
        q = torch.nonzero(which == c).reshape(-1)
        block = code.to(torch.long).cumsum(0)
        i, j = torch.nonzero(block[:, None] == block[None, :], as_tuple=True)
        h = []
        for O, OO, H1 in states:                                # one operator for each pair of levels
            h.append(torch.einsum('nup,uxy->npxy', near[q][:, :, i, j], O)
                     + torch.einsum('nuvp,uvxy->npxy', second[q].transpose(2, 3)[:, :, :, i, j], OO)
                     + (i == j).to(_C)[None, :, None, None] * H1[q][:, None]
                     + W[q][:, i, j][:, :, None, None] * torch.eye(O.shape[-1], dtype=_C))
        P = len(i)
        same_i, same_j = i[:, None] == i[None], j[:, None] == j[None]
        pair = torch.full((m, m), -1)
        pair[i, j] = torch.arange(P)
        I4 = torch.eye(4, dtype=_C)
        pick = lambda a, b: pair[a[:, None], b[None, :]].clamp_min(0)
        # d rho/dt = -i (He rho - rho Hg) - (loss rho + rho loss) / 2 + sum_k J rho J+
        L = (torch.einsum('npqxy,gh->npxgqyh', h[1][:, pick(i, i)] * same_j[None, :, :, None, None], I4[:2, :2])
             - torch.einsum('npqhg,xy->npxgqyh', h[0][:, pick(j, j).T] * same_i[None, :, :, None, None], I4))
        K = 1j * -L.reshape(len(q), 8 * P, 8 * P)
        G = loss[q]
        move = (0.5 * (G[:, i[:, None], i[None]] * same_j + G[:, j[None], j[:, None]] * same_i)
                - strength * torch.einsum('nkpq,nkpq->npq', J[q][:, :, i[:, None], i[None]], J[q][:, :, j[:, None], j[None]].conj()))
        level = (i == j).to(_C)
        start = p[q][:, i] * level
        gone = torch.as_tensor(rate, dtype=_F) * unit
        move = move + gone * (torch.eye(P, dtype=_C) - start[:, :, None] * level[None, None, :])
        K = (K + torch.einsum('npq,xy->npxqy', move, torch.eye(8, dtype=_C)).reshape(K.shape)) / _MMS_TO_MHZ
        K = K + lw[1] / 2 * torch.eye(8 * P, dtype=_C)
        b = torch.einsum('np,dx->npxd', start, M).reshape(len(q), 8 * P, 3)
        f = torch.einsum('n,p,ndx->ndpx', w[q].to(_C), level, end[q]).reshape(len(q), 3, 8 * P)
        out = out.index_add(0, torch.arange(len(at)), _resolvent(at, K, b, f))
    out = sum(a * y for (_, a), y in zip(nodes, out.split(len(v))))
    return out * 3 / (8 * math.pi)


def _resolvent(v, K, b, f) -> torch.Tensor:
    """``Re sum_n trace f (K + i v)^-1 b`` at every ``v``.  The solutions come from the eigenvectors of ``K``,
    outside the graph: with them the last line is exact to second order, and so is its derivative."""
    with torch.no_grad():
        k, U = torch.linalg.eig(K)
        d = 1 / (k[:, None, :] + 1j * v[None, :, None])         # (n, v, state)
        right = torch.linalg.solve(U, b)
        x = ((d[..., None] * right[:, None]).permute(0, 1, 3, 2).flatten(1, 2) @ U.mT).unflatten(1, (-1, 3)).mT
        y = ((d[:, :, None] * (f @ U)[:, None]).flatten(1, 2) @ torch.linalg.inv(U)).unflatten(1, (-1, 3))
        check = K @ x[:, 0] + 1j * v[0] * x[:, 0] - b
        bad = torch.nonzero(~(check.abs().amax((1, 2)) < 1e-6 * b.abs().amax((1, 2)))).reshape(-1)
        for n in bad.tolist():                                  # nearly defective: solve at every velocity
            A = K[n] + 1j * v[:, None, None] * torch.eye(K.shape[-1], dtype=_C)
            x[n] = torch.linalg.solve(A, b[n].expand(len(v), -1, -1))
            y[n] = torch.linalg.solve(A.mT, f[n].mT.expand(len(v), -1, -1)).mT
    direct = torch.einsum('ndi,nvid->v', f, x) + torch.einsum('nvdi,nid->v', y, b)
    turned = 1j * v * torch.einsum('nvdi,nvid->v', y, x)
    Kx = (x.mT.flatten(1, 2) @ K.mT).unflatten(1, (-1, 3))
    return (direct - turned - torch.einsum('nvdi,nvdi->v', y, Kx)).real


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def _velocity_axis(exp: MossbauerExperiment) -> torch.Tensor:
    if (exp.Velocity is None) == (exp.Range is None):
        raise ValueError('mossbauer: give either MossbauerExperiment.Range or Velocity (mm/s).')
    if exp.Velocity is not None:
        v = torch.as_tensor(exp.Velocity, dtype=_F).reshape(-1)
        if not len(v) or not bool(torch.isfinite(v).all()):
            raise ValueError('mossbauer: Velocity must hold at least one value, all finite.')
        return v
    lo, hi = (float(x) for x in exp.Range)
    if not lo < hi:
        raise ValueError(f'mossbauer: Range must increase, got {exp.Range}.')
    if int(exp.nPoints) < 1:
        raise ValueError('mossbauer: nPoints must be at least 1.')
    return torch.linspace(lo, hi, int(exp.nPoints), dtype=_F)


def _is(exp: MossbauerExperiment, name: str) -> bool:
    return isinstance(exp.Relaxation, str) and exp.Relaxation == name


def _check(sys: SpinSystem, exp: MossbauerExperiment, opt: MossbauerOptions) -> list:
    if exp.Temperature is None or not float(exp.Temperature) > 0:
        raise ValueError('mossbauer: MossbauerExperiment.Temperature (K) is required and must be positive.')
    for name, value in (('Temperature', exp.Temperature), ('Field', exp.Field)):
        if torch.is_tensor(value) and value.requires_grad:
            raise NotImplementedError(f'mossbauer: no gradients with respect to {name}; pass a number.')
        if not math.isfinite(float(value)):
            raise ValueError(f'mossbauer: {name} must be finite.')
    for name, value, known in (('Mode', exp.Mode, _MODES),
                               ('Relaxation', exp.Relaxation if isinstance(exp.Relaxation, str) else 'slow', ('slow', 'fast')),
                               ('Method', opt.Method, ('auto', 'full', 'decoupled'))):
        if value not in known:
            raise ValueError(f'mossbauer: {name} must be one of {known}, got {value!r}.')
    if exp.PhononRate is not None and _is(exp, 'fast'):
        raise ValueError("mossbauer: PhononRate cannot be combined with Relaxation='fast'.")
    if not isinstance(exp.Relaxation, str) or exp.PhononRate is not None:
        for x in (exp.Relaxation, exp.PhononRate):
            if x is not None and not isinstance(x, str) and not 0 <= float(torch.as_tensor(x).detach()) < math.inf:
                raise ValueError('mossbauer: a relaxation rate (1/s) must be finite and not negative.')
        if opt.Method != 'auto':
            raise ValueError("mossbauer: a relaxation rate needs Method='auto'.")
        if sys.lwMoss is not None and bool((sys.lwMoss[..., 1].detach() <= 0).any()):
            raise ValueError('mossbauer: a relaxation rate needs a Lorentzian width, lwMoss[1] > 0.')
    if exp.PhononRate is not None and all(float(x) <= 0.5 for x in sys.S):
        warnings.warn('mossbauer: PhononRate has no effect on S = 1/2; give Relaxation a rate.', stacklevel=4)
    if _is(exp, 'fast') and opt.Method == 'full':
        raise ValueError("mossbauer: Method='full' describes slow relaxation only; "
                         "use 'decoupled' or 'auto' with Relaxation='fast'.")
    iron = [i for i, nuc in enumerate(sys.Nucs) if nuc == '57Fe']
    if not iron:
        hint = " Name the isotope: '57Fe' instead of 'Fe'." if any('Fe' in nuc for nuc in sys.Nucs) else ''
        raise ValueError("mossbauer: the spin system has no '57Fe' nucleus." + hint)
    if any(k != 1 for k in sys.n):
        raise ValueError('mossbauer: list equivalent nuclei one by one (SpinSystem.n must be 1).')
    if sys.lwMoss is None:
        raise ValueError('mossbauer: SpinSystem.lwMoss = [Gaussian, Lorentzian] FWHM (mm/s) is required.')
    for i in iron:
        if bool((sys.lwMoss[i] < 0).any()) or not float(sys.lwMoss[i].detach().sum()) > 0:
            raise ValueError('mossbauer: SpinSystem.lwMoss must not be negative, and one width must be positive.')
        if float(sys.gnscale[i]) != 1.0 or sys.fullsigma or bool((sys.sigma[i] != 1).any()):
            raise NotImplementedError('mossbauer: gnscale and sigma of 57Fe are not supported.')
    return iron


def mossbauer(sys: Union[SpinSystem, list], exp: Union[MossbauerExperiment, list],
              opt: Optional[MossbauerOptions] = None) -> tuple:
    """57Fe Mossbauer powder spectrum in the thin-absorber limit.

    Every ``'57Fe'`` in ``sys.Nucs`` absorbs.  Its parameters are fields of the spin system, one
    row per nucleus: ``IsomerShift``, ``QuadSplit``, ``EFGeta``, ``EFGFrame``, ``lwMoss`` and
    ``MossWeight``, with ``A`` and ``AFrame`` as in EPR.

    Parameters
    ----------
    sys : SpinSystem or list of SpinSystem
        The spin system; a list is a mixture whose spectra are added with ``SpinSystem.weight``.
        ``S=[0]`` is a diamagnetic site.
    exp : MossbauerExperiment or list of MossbauerExperiment
        Velocity axis, field, temperature, gamma-ray direction, relaxation limit.  With a list,
        both results are lists; experiments in the same field share the diagonalization, so
        several temperatures cost little more than the highest one.
    opt : MossbauerOptions, optional
        Method and powder grid.

    Returns
    -------
    velocity : torch.Tensor, shape (nPoints,)
        Velocity axis (mm/s).
    spec : torch.Tensor, shape (nPoints,)
        Absorption, positive.  Each site has the area ``sys.weight * MossWeight`` over all
        velocities (0 for ``Mode='difference'``).  Fit it to ``1 - transmission``,
        not to the transmission: ``esfit`` does not take negative scales.

    Notes
    -----
    ``QuadSplit`` is the full splitting ``(eQVzz/2) sqrt(1 + eta^2/3)`` with the sign of
    ``Vzz``.  Not included: recoil-free fractions (put them in ``MossWeight``), thick absorbers,
    strains (``DStrain`` and the like are ignored), texture and single crystals.  Coupled nuclei with many
    states (three or more 14N) are slow in weak fields; ``MossbauerOptions(OtherNuclei=False)`` leaves them out.

    See Also
    --------
    kg2mhz : hyperfine couplings from kG to MHz.
    torchspin.pepper : the EPR spectrum of the same spin system.

    Examples
    --------
    High-spin iron(III) in 50 mT at 4.2 K:

    >>> from torchspin import SpinSystem, mossbauer, MossbauerExperiment, kg2mhz
    >>> sys = SpinSystem(S=2.5, g=2.0, D=[30e3, 3e3], Nucs='57Fe', A=kg2mhz(-210.0),
    ...                  IsomerShift=0.45, QuadSplit=0.6, lwMoss=[0, 0.3])
    >>> exp = MossbauerExperiment(Range=[-10, 10], nPoints=400, Field=50.0, Temperature=4.2)
    >>> v, spec = mossbauer(sys, exp)
    >>> spec.shape
    torch.Size([400])
    """
    from torchspin.autograd import inputs_to_cpu
    sys, exp = inputs_to_cpu(sys), inputs_to_cpu(exp)
    opt = MossbauerOptions() if opt is None else opt
    several = isinstance(exp, (list, tuple))
    exps = list(exp) if several else [exp]
    if not exps:
        raise ValueError('mossbauer: the list of experiments is empty.')
    v = [_velocity_axis(e) for e in exps]
    if isinstance(sys, (list, tuple)):
        if not sys:
            raise ValueError('mossbauer: the list of spin systems is empty.')
        parts = [_spectra(s, exps, v, opt) for s in sys]
        spec = [sum(y) for y in zip(*parts)]
    else:
        spec = _spectra(sys, exps, v, opt)
    return (v, spec) if several else (v[0], spec[0])


def _other_nuclei(sys, i: int, A_all, opt) -> list:
    """Other nuclei to include for site ``i``: those with a hyperfine coupling above 0.1 MHz
    (0.01 mm/s)."""
    if not opt.OtherNuclei:
        return []
    return [j for j in range(sys.nNuclei) if j != i
            and max(float(a.detach().abs().max()) for a in A_all[j]) > 0.1]


def _spectra(sys: SpinSystem, exps: list, axes: list, opt: MossbauerOptions) -> list:
    """Spectrum of one spin system in every experiment."""
    for exp in exps:
        iron = _check(sys, exp, opt)
    A_all = [_hyperfine(sys, i) for i in range(sys.nNuclei)]
    HQ = [_quadrupole(sys, i, _nuclear_operators()[1]) for i in iron]
    core = nucspinkeep(sys, [])
    H0, *mu = ham(core)
    S = _electron_spins(core)
    HQ_iron = list(zip(iron, HQ))

    def lines_of(field, group, n, w):
        """``(experiments, nucleus, positions, areas)`` at the orientations ``n``."""
        el = H0 - field * _along(mu, n), S
        sites = [{'i': i, 'A': A_all[i], 'HQ': q, 'B': field,
                  'gB': sys.gn[i] * NMAGN / PLANCK * 1e-9 * field} for i, q in HQ_iron]                  # MHz
        shared = [k for k in group if not _is(exps[k], 'fast') and exps[k].PhononRate is None] if opt.Method == 'auto' else []
        if shared:
            rest = [_other_nuclei(sys, i, A_all, opt) for i in iron]
            rates = [None if _is(exps[k], 'slow') else exps[k].Relaxation for k in shared]
            found = _blocks(sites, sys, rest, el, n, w, [float(exps[k].Temperature) for k in shared],
                            [exps[k].Mode for k in shared], opt, rates)
            slow = [k for k, rate in zip(shared, rates) if rate is None]
            for i, (pos, amp, *moving) in zip(iron, found):
                if slow:
                    yield slow, i, pos, amp
                for x in moving:
                    yield [(k, rate, c) for c, (k, rate) in enumerate(zip(shared, rates)) if rate is not None], i, x, None
        for k in group:
            if k in shared or exps[k].PhononRate is not None:
                continue
            for i, site in zip(iron, sites):
                if opt.Method == 'full':
                    rest = [j for j in range(sys.nNuclei) if j != i] if opt.OtherNuclei else []
                    ex = el
                    if rest:
                        sub = nucspinkeep(sys, rest)
                        G0, *nu = ham(sub)
                        ex = G0 - field * _along(nu, n), _electron_spins(sub)
                    pos, amp = _full(site, ex, n, w, exps[k], opt)
                else:
                    pos, amp = _decoupled(site, el, n, w, exps[k], opt)
                yield [k], i, pos, amp

    def part(field, group, n, w):
        """Spectra of the experiments ``group`` from the orientations ``n``, one after the other."""
        specs = {k: torch.zeros_like(axes[k]) for k in group}
        for ks, i, pos, amp in lines_of(field, group, n, w):
            iso = 0.0 if sys.IsomerShift is None else sys.IsomerShift[i]
            weight = sys.weight * (1.0 if sys.MossWeight is None else sys.MossWeight[i])
            if amp is None:                                   # relaxation at a finite rate
                rows, u, start = pos
                for k, rate, c in ks:
                    y = _relaxing(axes[k] - iso - exps[k].Shift, rows / _MMS_TO_MHZ, u, start[c],
                                  rate / (2e6 * math.pi * _MMS_TO_MHZ), sys.lwMoss[i], n, w, exps[k].Mode)
                    specs[k] = specs[k] + weight * y
                continue
            pos, amp = pos.reshape(-1) / _MMS_TO_MHZ, amp.reshape(-1, len(ks))
            todo = list(range(len(ks)))
            while todo:                                       # one pass for each velocity axis
                v = axes[ks[todo[0]]]
                same = [c for c in todo if torch.equal(axes[ks[c]], v)]
                todo = [c for c in todo if c not in same]
                ys = _sum_lines(v, pos, amp if len(same) == len(ks) else amp[:, same], sys.lwMoss[i],
                                opt.IntensityCutoff, [iso + exps[ks[c]].Shift for c in same])
                for c, y in zip(same, ys):
                    specs[ks[c]] = specs[ks[c]] + weight * y
        for k in group:
            if exps[k].PhononRate is None:
                continue
            el = H0 - field * _along(mu, n), S
            for i, q in HQ_iron:
                site = {'i': i, 'A': A_all[i], 'HQ': q, 'B': field, 'gB': sys.gn[i] * NMAGN / PLANCK * 1e-9 * field}
                iso = 0.0 if sys.IsomerShift is None else sys.IsomerShift[i]
                weight = sys.weight * (1.0 if sys.MossWeight is None else sys.MossWeight[i])
                specs[k] = specs[k] + weight * _phonons(
                    axes[k] - iso - exps[k].Shift, site, sys, el, n, w, float(exps[k].Temperature),
                    0.0 if _is(exps[k], 'slow') else exps[k].Relaxation, exps[k].PhononRate, sys.lwMoss[i], exps[k].Mode, opt)
        return torch.cat([specs[k] for k in group])

    out = [None] * len(exps)
    # orientations per part: about 1 GB with derivatives
    size = max(32, 500_000 // (max(1, sys.nNuclei) * H0.shape[-1] ** 2))
    if any(not isinstance(e.Relaxation, str) or e.PhononRate is not None for e in exps):   # a matrix for every velocity
        size = min(size, max(8, 100_000 // (max(len(v) for v in axes) * (4 + H0.shape[-1] // 4))))
        lines = max(len(_gauss_nodes(sys.lwMoss[i], float(sys.lwMoss[i, 1].detach()) / 2)) for i in iron)
        size = max(1, size // max(1, lines // 3))              # more velocities for the Gaussian part
    if opt.Method == 'auto':                                   # coupled nuclei multiply the lines
        states = max(math.prod(int(round(2 * float(sys.I[j]) + 1)) for j in _other_nuclei(sys, i, A_all, opt)) for i in iron)
        size = min(size, max(1, 20_000_000 // (8 * (H0.shape[-1] * states) ** 2)))
    for field in dict.fromkeys(float(e.Field) for e in exps):
        group = [k for k, e in enumerate(exps) if float(e.Field) == field]
        if field == 0:                 # energies do not depend on the direction: x, y and z give the average
            n, w = torch.eye(3, dtype=_F), torch.full((3,), 1 / 3, dtype=_F)
        else:
            _, _, w, vecs = sphgrid(opt.GridSymmetry, int(opt.GridSize))
            n, w = vecs.T.to(_F), (w / w.sum()).to(_F)
        y = add_parts([lambda k=k: part(field, group, n[k:k + size], w[k:k + size]) for k in range(0, len(w), size)])
        for k, piece in zip(group, torch.split(y, [axes[k].numel() for k in group])):
            out[k] = piece
    return out

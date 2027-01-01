"""Brownian rotational diffusion trajectory generator.

Port of MATLAB EasySpin's ``stochtraj_diffusion.m`` and
``stochtraj_proprottraj.m``.  Generates stochastic rotational trajectories
via Euler-Maruyama integration of the Langevin equation in quaternion space.

References
----------
[1] Sezer et al., J. Chem. Phys. 128, 165106 (2008)
    https://doi.org/10.1063/1.2908075
[2] Leimkuhler, Appl. Math. Res. Express 2013, 34 (2013)
    https://doi.org/10.1093/amrx/abs010
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from torchspin._rng import draw, traj_generators
from torchspin.rotutils import euler2quat, quat2rotmat, quatmult


# ---------------------------------------------------------------------------
# Dataclass for diffusion parameters
# ---------------------------------------------------------------------------

@dataclass
class DiffusionPar:
    """Parameters for ``stochtraj_diffusion``.

    Attributes
    ----------
    seed:
        Optional seed for the random number generator.  When set, the
        generated trajectory is bit-reproducible across runs.  When ``None``
        (default), a fresh non-deterministic generator is used.  A sequence
        of ``B`` seeds splits the ``nTraj`` trajectories into ``B`` equal
        consecutive blocks with independent streams, so a block draws the
        same numbers whether it is generated alone or together with others
        (used by cardamom to keep seeded results independent of how
        orientations are grouped).
    """
    dt: Optional[float] = None        # time step (s)
    nSteps: Optional[int] = None      # number of steps
    nTraj: int = 1                     # number of trajectories
    tMax: Optional[float] = None      # total simulation time (s)
    OriStart: Optional[np.ndarray] = None  # (3, nTraj) Euler angles; default: spiral grid, or Boltzmann-distributed with a potential
    Integrator: str = 'Euler-Maruyama'     # or 'Leimkuhler-Matthews'
    seed: object = None                    # int, SeedSequence, or a sequence of per-block seeds (None = non-deterministic)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def stochtraj_diffusion(
    Diff: np.ndarray,
    par: DiffusionPar,
    *,
    Potential: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Brownian rotational diffusion trajectories.

    Parameters
    ----------
    Diff:
        Rotational diffusion tensor principal values (s⁻¹).
        Shape ``(3,)`` (rhombic), ``(2,)`` (axial → [Dperp, Dpar]),
        or scalar (isotropic).
    par:
        Simulation parameters (time step, number of steps, trajectories).
    Potential:
        Optional orienting potential U/kT.  If a 2D array with 4 columns,
        interpreted as ``[L, M, K, lambda]`` rows of the Wigner function
        expansion ``U = -sum lambda D^L_MK(alpha, beta, gamma)`` used by
        chili: K >= 0 (M >= 0 for K = 0), lambda real for M = K = 0, and a
        term with M or K nonzero stands for itself plus its complex
        conjugate.  If a 3D array, interpreted as U on an (alpha, beta,
        gamma) grid, alpha and gamma from 0 to 2 pi (ends included), beta
        between 0 and pi without the poles.  The Euler angles are those of
        the returned rotation matrices, ``R = Rz(alpha) Ry(beta) Rz(gamma)``
        (columns: molecular axes in the frame of the potential).  With a
        potential and no ``par.OriStart``, the trajectories start from the
        equilibrium (Boltzmann) distribution.

    Returns
    -------
    t:
        Time axis, shape ``(nSteps,)``.
    RTraj:
        Rotation matrix trajectories, shape ``(3, 3, nSteps, nTraj)``.
    qTraj:
        Quaternion trajectories, shape ``(4, nSteps, nTraj)``.
    """
    # --- Normalize diffusion tensor to (3,) ---
    Diff = np.atleast_1d(np.asarray(Diff, dtype=np.float64)).ravel()
    if Diff.size == 1:
        Diff = np.full(3, Diff[0])
    elif Diff.size == 2:
        Diff = np.array([Diff[0], Diff[0], Diff[1]])
    elif Diff.size != 3:
        raise ValueError("Diff must have 1, 2, or 3 elements.")

    tcorr = 1.0 / (6.0 * Diff)

    nSteps = par.nSteps
    dt = par.dt
    nTraj = par.nTraj

    # --- Seeded RNG (reproducibility per DiffusionPar.seed) ---
    _gens = traj_generators(par.seed, nTraj)

    # --- Resolve time parameters ---
    if dt is None and par.tMax is not None and nSteps is not None:
        dt = par.tMax / nSteps
    elif dt is None:
        dt = float(np.min(tcorr)) / 10.0
    if nSteps is None:
        if par.tMax is not None:
            nSteps = int(np.ceil(par.tMax / dt))
        else:
            nSteps = int(np.ceil(200.0 * np.max(tcorr) / dt))

    # --- Parse potential ---
    LMK = None
    lam = None
    interpGrad = None

    if Potential is not None:
        Potential = np.asarray(Potential)
        if Potential.ndim == 2 and Potential.shape[1] == 4:
            # Wigner function expansion [L, M, K, lambda]
            LMK, lam = _check_wigner_potential(Potential)
            if LMK.shape[0] == 0:
                LMK = lam = Potential = None
        elif Potential.ndim == 3:
            # Numerical potential on grid — compute gradient interpolant
            if not np.all(np.isfinite(Potential)):
                raise ValueError("The Potential grid contains NaN or Inf.")
            interpGrad = _build_numeric_gradient(Potential)
        else:
            raise ValueError(
                "Potential must be an (N,4) array of [L,M,K,lambda] rows "
                "or a 3D grid array."
            )

    # --- Starting orientations ---
    if par.OriStart is not None:
        OriStart = np.asarray(par.OriStart, dtype=np.float64)
        if OriStart.ndim == 1:
            OriStart = OriStart[:, np.newaxis]
        if OriStart.shape[1] == 1 and nTraj > 1:
            OriStart = np.tile(OriStart, (1, nTraj))
    else:
        if Potential is None:
            # Spiral grid starting orientations
            pts = np.linspace(-1, 1, nTraj)
            gridTheta = np.arccos(pts)
            gridPhi = np.sqrt(np.pi * nTraj) * np.arcsin(pts)
            gridPsi = np.sqrt(np.pi * nTraj) * np.arcsin(pts)
            OriStart = np.stack([gridPhi, gridTheta, gridPsi], axis=0)
        elif LMK is not None:
            # Equilibrium (Boltzmann) starting orientations, p ~ exp(-U) on the
            # rotation group, so that the trajectories are stationary from step 0
            Umin = _wigner_potential_min(LMK, lam)
            OriStart = draw(_gens, lambda g, n: _boltzmann_starts_wigner(g, n, LMK, lam, Umin), axis=1)
        else:
            OriStart = draw(_gens, lambda g, n: _boltzmann_starts_grid(g, n, Potential), axis=1)

    # Convert starting Euler angles → quaternions
    q0 = np.zeros((4, nTraj), dtype=np.float64)
    for k in range(nTraj):
        alpha, beta, gamma = OriStart[:, k]
        q0[:, k] = _euler2quat_active(alpha, beta, gamma)

    # --- Initialize quaternion trajectories ---
    qTraj = np.zeros((4, nTraj, nSteps), dtype=np.float64)
    qTraj[:, :, 0] = q0

    # --- Propagate ---
    qTraj = _propagate(qTraj, Diff, dt, nSteps, nTraj,
                       par.Integrator, LMK, lam, interpGrad, gens=_gens)

    # Permute to (4, nSteps, nTraj) — matches MATLAB output convention
    qTraj = np.transpose(qTraj, (0, 2, 1))  # (4, nSteps, nTraj)

    # Convert to rotation matrices
    t = np.linspace(0, nSteps * dt, nSteps)
    RTraj = _quat_to_rotmat_batch(qTraj)  # (3, 3, nSteps, nTraj)

    return t, RTraj, qTraj


# ---------------------------------------------------------------------------
# Core propagation kernel  (port of stochtraj_proprottraj.m)
# ---------------------------------------------------------------------------

def _propagate(
    q: np.ndarray,        # (4, nTraj, nSteps)
    Diff: np.ndarray,     # (3,)
    dt: float,
    nSteps: int,
    nTraj: int,
    integrator: str,
    LMK: np.ndarray | None,
    lam: np.ndarray | None,
    interpGrad: object | None,
    rng: Optional[np.random.Generator] = None,
    gens: Optional[list] = None,
) -> np.ndarray:
    """Euler-Maruyama quaternion propagation (Eq. 61 in Sezer 2008)."""
    # Pre-compute random angular steps (seeded via rng if provided)
    if gens is None:
        gens = [(rng if rng is not None else np.random.default_rng(), nTraj)]
    randns = draw(gens, lambda g, n: g.standard_normal((3, n, nSteps)), axis=1)
    scale = np.sqrt(2.0 * Diff * dt)[:, np.newaxis, np.newaxis]

    if integrator == 'Leimkuhler-Matthews':
        rand_steps = scale * (randns[:, :, :-1] + randns[:, :, 1:]) / 2.0
        # Pad last step (not used — loop ends at nSteps-1)
        rand_steps = np.concatenate(
            [rand_steps, np.zeros((3, nTraj, 1))], axis=2
        )
    else:
        rand_steps = scale * randns

    has_wigner_pot = LMK is not None and lam is not None
    has_numeric_pot = interpGrad is not None

    if not (has_wigner_pot or has_numeric_pot):
        return _propagate_free(q, rand_steps, nSteps)

    for iStep in range(1, nSteps):
        qLast = q[:, :, iStep - 1]  # (4, nTraj)
        curr_rand = rand_steps[:, :, iStep]  # (3, nTraj)

        if has_wigner_pot:
            torque = _calc_aniso_torque(LMK, lam, qLast)
            ang_step = torque * (Diff[:, np.newaxis] * dt) + curr_rand
        elif has_numeric_pot:
            alpha, beta, gamma = _quat2euler_active(qLast)
            grad = interpGrad(alpha, beta, gamma)  # (3, nTraj), body-frame x, y, z
            torque = -grad
            ang_step = torque * (Diff[:, np.newaxis] * dt) + curr_rand
        else:
            ang_step = curr_rand

        # Angular step → quaternion increment (Eq. 48 in Sezer 2008)
        theta = np.sqrt(np.sum(ang_step**2, axis=0, keepdims=True))  # (1, nTraj)
        theta_safe = np.where(theta < 1e-30, 1e-30, theta)
        ux = ang_step[0:1] / theta_safe
        uy = ang_step[1:2] / theta_safe
        uz = ang_step[2:3] / theta_safe

        st = np.sin(theta / 2.0)
        ct = np.cos(theta / 2.0)

        q1, q2, q3, q4 = qLast[0:1], qLast[1:2], qLast[2:3], qLast[3:4]

        q[0, :, iStep] = (q1 * ct - q2 * ux * st - q3 * uy * st - q4 * uz * st).ravel()
        q[1, :, iStep] = (q2 * ct + q1 * ux * st - q4 * uy * st + q3 * uz * st).ravel()
        q[2, :, iStep] = (q3 * ct + q4 * ux * st + q1 * uy * st - q2 * uz * st).ravel()
        q[3, :, iStep] = (q4 * ct - q3 * ux * st + q2 * uy * st + q1 * uz * st).ravel()

    return q


def _propagate_free(q: np.ndarray, rand_steps: np.ndarray, nSteps: int) -> np.ndarray:
    """:func:`_propagate` without an ordering potential.

    The angular steps are then the pre-drawn random steps, so their rotation
    angles, axes and half-angle sines/cosines are computed for all steps at once;
    only the quaternion recursion runs step by step, on a contiguous
    ``(nSteps, 4, nTraj)`` buffer.  Every value is formed by the same expression as
    in the step loop of :func:`_propagate`, so the trajectories are identical."""
    theta = np.sqrt(np.sum(rand_steps ** 2, axis=0, keepdims=True))      # (1, nTraj, nSteps)
    theta_safe = np.where(theta < 1e-30, 1e-30, theta)
    U = np.ascontiguousarray((rand_steps / theta_safe).transpose(2, 0, 1))   # (nSteps, 3, nTraj)
    st = np.ascontiguousarray(np.sin(theta / 2.0).transpose(2, 0, 1))      # (nSteps, 1, nTraj)
    ct = np.ascontiguousarray(np.cos(theta / 2.0).transpose(2, 0, 1))
    qs = np.empty((nSteps,) + q.shape[:2], dtype=q.dtype)
    qs[0] = q[:, :, 0]
    for iStep in range(1, nSteps):
        q1, q2, q3, q4 = qs[iStep - 1, 0:1], qs[iStep - 1, 1:2], qs[iStep - 1, 2:3], qs[iStep - 1, 3:4]
        ux, uy, uz = U[iStep, 0:1], U[iStep, 1:2], U[iStep, 2:3]
        s_, c_ = st[iStep], ct[iStep]
        out = qs[iStep]
        out[0] = (q1 * c_ - q2 * ux * s_ - q3 * uy * s_ - q4 * uz * s_).ravel()
        out[1] = (q2 * c_ + q1 * ux * s_ - q4 * uy * s_ + q3 * uz * s_).ravel()
        out[2] = (q3 * c_ + q4 * ux * s_ + q1 * uy * s_ - q2 * uz * s_).ravel()
        out[3] = (q4 * c_ - q3 * ux * s_ + q2 * uy * s_ + q1 * uz * s_).ravel()
    q[:, :, 1:] = qs[1:].transpose(1, 2, 0)
    return q


# ---------------------------------------------------------------------------
# Wigner-function potential: energy, torque, equilibrium starts
# (port of stochtraj_calcanistorque.m and stochtraj_wignerdquat.m)
# ---------------------------------------------------------------------------
#
# Conventions.  A trajectory quaternion q = euler2quat(alpha, beta, gamma)
# ('active') gives R(q) = Rz(alpha) Ry(beta) Rz(gamma), whose columns are the
# molecular axes in the frame of the potential (the director frame).  One
# propagation step is q -> q (x) dq, i.e. R -> R Rot(dq): a rotation about
# the *molecular* (body) axes.  The potential is, as in chili,
#
#     U(q)/kT = - sum_i w_i Re[ lambda_i D^{L_i}_{M_i K_i}(alpha, beta, gamma) ],
#
# with D^L_MK = exp(-i M alpha) d^L_MK(beta) exp(-i K gamma), w = 1 for
# M = K = 0 and w = 2 otherwise (the term and its complex-conjugate partner
# (L, -M, -K)).  The drift that makes exp(-U) the stationary distribution of
# the body-frame steps is D_k dt times the body-frame torque
#
#     torque_k = - d/d(eps) U(q (x) dq_k(eps)) at eps = 0,   k = x, y, z,
#
# which acts on the K index of the Wigner functions (Sezer 2008, Eqs. 58-60).
# Derivatives of U with respect to the Euler angles are *not* these
# components (B171).

def _check_wigner_potential(Potential: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate ``[L, M, K, lambda]`` rows; return ``(LMK, lam)`` without zero terms."""
    P = np.asarray(Potential, dtype=complex)
    LMKf = P[:, :3]
    if np.any(LMKf.imag != 0) or np.any(LMKf.real != np.round(LMKf.real)):
        raise ValueError("In Potential, L, M and K must be integers.")
    LMK = LMKf.real.astype(int)
    lam = P[:, 3]
    if not np.all(np.isfinite(lam)):
        raise ValueError("In Potential, the lambda coefficients must be finite.")
    L, M, K = LMK[:, 0], LMK[:, 1], LMK[:, 2]
    if np.any(L < 0) or np.any(np.abs(M) > L) or np.any(np.abs(K) > L):
        raise ValueError("In Potential, each row [L, M, K, lambda] needs L >= 0, |M| <= L and |K| <= L.")
    # same rule as chili: the partner term (L, -M, -K) is implied, so it must not be given
    if np.any(K < 0) or np.any(M[K == 0] < 0):
        raise ValueError("Potential terms must have K >= 0 (and M >= 0 for K = 0).")
    m0k0 = (M == 0) & (K == 0)
    if np.any(lam[m0k0].imag != 0):
        raise ValueError("In Potential, lambda must be real for terms with M = K = 0.")
    keep = (lam != 0) & (L > 0)     # L = 0 is a constant
    return LMK[keep], lam[keep]


def _quat_powers(q: np.ndarray, nmax: int) -> list:
    """Powers 0..nmax of the four complex combinations of q that the Wigner
    functions are polynomials of; ``[j][n]`` has the shape of ``q[0]``."""
    Q = (q[0] - 1j * q[3], -1j * q[1] - q[2], -1j * q[1] + q[2], q[0] + 1j * q[3])
    out = []
    for Qj in Q:
        pw = [np.ones_like(Qj)]
        for _ in range(nmax):
            pw.append(pw[-1] * Qj)
        out.append(pw)
    return out


def _wignerd_quat(L: int, M: int, K: int, q: np.ndarray, _pw: list | None = None) -> np.ndarray:
    """Wigner function D^L_{MK} of the rotation given by the unit quaternion(s) ``q``
    (shape ``(4, ...)``).

    Equal to ``exp(-i M alpha) d^L_MK(beta) exp(-i K gamma)`` for
    ``q = _euler2quat_active(alpha, beta, gamma)``, but a polynomial in the
    components of q, so regular at the poles beta = 0 and pi.  Zero for
    ``|M| > L`` or ``|K| > L``.
    """
    from math import factorial
    if abs(M) > L or abs(K) > L:
        return np.zeros(np.shape(q)[1:], dtype=complex)
    pw = _quat_powers(q, 2 * L) if _pw is None else _pw
    pref = np.sqrt(float(factorial(L + M) * factorial(L - M) * factorial(L + K) * factorial(L - K)))
    out = 0.0
    for s in range(max(0, K - M), min(L + K, L - M) + 1):
        denom = factorial(L + K - s) * factorial(M - K + s) * factorial(s) * factorial(L - M - s)
        out = out + pw[0][L + K - s] * pw[1][M - K + s] * pw[2][s] * pw[3][L - M - s] / denom
    return pref * out


def _wigner_potential_energy(LMK: np.ndarray, lam: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Potential energy U/kT at the quaternion(s) ``q`` (shape ``(4, ...)``)."""
    pw = _quat_powers(q, 2 * int(np.max(LMK[:, 0])))
    U = np.zeros(np.shape(q)[1:], dtype=np.float64)
    for (L, M, K), lam_i in zip(LMK, lam):
        L, M, K = int(L), int(M), int(K)
        w = 1.0 if (M == 0 and K == 0) else 2.0
        U -= w * np.real(lam_i * _wignerd_quat(L, M, K, q, pw))
    return U


def _calc_aniso_torque(
    LMK: np.ndarray,
    lam: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """Body-frame torque of a Wigner-function potential, in units of kT.

    ``torque[k] = -dU/d(eps)`` for a rotation by eps about the molecular axis
    k (q -> q (x) dq_k(eps)), for any L, M, K (see the conventions above).

    Parameters
    ----------
    LMK:
        Array of shape ``(nTerms, 3)`` with L, M, K values.
    lam:
        Complex lambda coefficients, shape ``(nTerms,)``.
    q:
        Quaternions, shape ``(4, nTraj)``.

    Returns
    -------
    torque:
        Torque vector, shape ``(3, nTraj)``.
    """
    torque = np.zeros((3,) + np.shape(q)[1:], dtype=np.float64)
    pw = _quat_powers(q, 2 * int(np.max(LMK[:, 0])))
    for (L, M, K), lam_i in zip(LMK, lam):
        L, M, K = int(L), int(M), int(K)
        w = 1.0 if (M == 0 and K == 0) else 2.0
        cp = np.sqrt(L * (L + 1) - K * (K + 1))
        cm = np.sqrt(L * (L + 1) - K * (K - 1))
        Dp = cp * _wignerd_quat(L, M, K + 1, q, pw) if cp else 0.0
        Dm = cm * _wignerd_quat(L, M, K - 1, q, pw) if cm else 0.0
        # dU/d(eps) = i J_k U, with J_k acting on the body index K
        torque[0] -= w * np.real(0.5j * lam_i * (Dp + Dm))
        torque[1] -= w * np.real(0.5 * lam_i * (Dp - Dm))
        if K:
            torque[2] -= w * np.real(1j * K * lam_i * _wignerd_quat(L, M, K, q, pw))
    return torque


def _euler2quat_batch(alpha: np.ndarray, beta: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """:func:`_euler2quat_active` for arrays of angles; returns ``(4, ...)``."""
    return np.stack(_euler2quat_active(np.asarray(alpha), np.asarray(beta), np.asarray(gamma)), axis=0)


def _wigner_potential_min(LMK: np.ndarray, lam: np.ndarray) -> float:
    """Global minimum of U/kT (grid search, then local refinement)."""
    from scipy.optimize import minimize
    na = 1 if np.all(LMK[:, 1] == 0) else 49      # U depends on alpha only through M
    ng = 1 if np.all(LMK[:, 2] == 0) else 49
    a = np.linspace(0, 2 * np.pi, na, endpoint=na == 1)
    b = np.linspace(0, np.pi, 91)
    g = np.linspace(0, 2 * np.pi, ng, endpoint=ng == 1)
    Ag, Bg, Gg = np.meshgrid(a, b, g, indexing='ij')
    U = _wigner_potential_energy(LMK, lam, _euler2quat_batch(Ag, Bg, Gg)).ravel()
    fun = lambda x: float(_wigner_potential_energy(LMK, lam, _euler2quat_batch(x[0], x[1], x[2])))
    Umin = float(U.min())
    for i in np.argsort(U)[:8]:
        x0 = np.array([Ag.ravel()[i], Bg.ravel()[i], Gg.ravel()[i]])
        Umin = min(Umin, float(minimize(fun, x0, method='Nelder-Mead',
                                        options={'xatol': 1e-7, 'fatol': 1e-12}).fun))
    return Umin


def _boltzmann_starts_wigner(gen: np.random.Generator, n: int, LMK: np.ndarray, lam: np.ndarray,
                             Umin: float) -> np.ndarray:
    """``n`` Euler-angle triples ``(3, n)`` drawn from p ~ exp(-U) on the rotation
    group (uniform proposals, rejection)."""
    out = np.empty((3, n), dtype=np.float64)
    have = 0
    for _ in range(100000):
        m = max(4 * (n - have), 4096)
        prop = np.stack([gen.uniform(0, 2 * np.pi, m), np.arccos(gen.uniform(-1, 1, m)),
                         gen.uniform(0, 2 * np.pi, m)], axis=0)
        U = _wigner_potential_energy(LMK, lam, _euler2quat_batch(*prop))
        acc = prop[:, gen.uniform(0, 1, m) < np.exp(-(U - Umin))]
        take = min(acc.shape[1], n - have)
        out[:, have:have + take] = acc[:, :take]
        have += take
        if have == n:
            return out
    raise RuntimeError("Could not draw equilibrium starting orientations for this Potential (it is too "
                       "strongly peaked for rejection sampling); give the starting orientations in OriStart.")


def _boltzmann_starts_grid(gen: np.random.Generator, n: int, potential_grid: np.ndarray) -> np.ndarray:
    """``n`` Euler-angle triples ``(3, n)`` for a potential given on a grid: grid
    points drawn with p ~ exp(-U) sin(beta), moved uniformly within their cell."""
    alpha_grid, beta_grid, gamma_grid = _numeric_grid_axes(potential_grid.shape)
    U = np.asarray(potential_grid, dtype=np.float64)
    w = np.exp(-(U - U.min())) * np.sin(beta_grid)[None, :, None]
    # the end points of the periodic axes are half cells
    for ax, grid in ((0, alpha_grid), (2, gamma_grid)):
        if grid.size > 1:
            edge = np.ones(grid.size); edge[0] = edge[-1] = 0.5
            w = w * edge.reshape([-1 if i == ax else 1 for i in range(3)])
    idx = gen.choice(w.size, size=n, p=w.ravel() / w.sum())
    ia, ib, ig = np.unravel_index(idx, w.shape)
    out = np.empty((3, n), dtype=np.float64)
    for row, (grid, i, period) in enumerate(((alpha_grid, ia, 2 * np.pi), (beta_grid, ib, None),
                                             (gamma_grid, ig, 2 * np.pi))):
        step = grid[1] - grid[0] if grid.size > 1 else 0.0
        x = grid[i] + step * gen.uniform(-0.5, 0.5, n)
        out[row] = np.mod(x, period) if period else np.clip(x, 1e-6, np.pi - 1e-6)
    return out


# ---------------------------------------------------------------------------
# Numerical potential gradient
# ---------------------------------------------------------------------------

def _numeric_grid_axes(shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Euler-angle axes of a potential grid of the given shape: alpha and gamma
    from 0 to 2 pi (both ends included), beta between 0 and pi without the poles."""
    na, nb, ng = shape
    return (np.linspace(0, 2 * np.pi, na), np.linspace(0, np.pi, nb + 2)[1:-1],
            np.linspace(0, 2 * np.pi, ng))


def _build_numeric_gradient(potential_grid: np.ndarray):
    """Build the interpolant of the body-frame gradient of a 3D potential grid.

    Parameters
    ----------
    potential_grid:
        3D array of shape ``(n_alpha, n_beta, n_gamma)`` defining the
        orienting potential U/kT over Euler angles.

    Returns
    -------
    interp_fn:
        Callable ``(alpha, beta, gamma) -> (3, N)``: the derivatives of U for
        rotations about the molecular x, y and z axes (minus the torque).
    """
    from scipy.interpolate import RegularGridInterpolator

    potential_grid = np.asarray(potential_grid, dtype=np.float64)
    if min(potential_grid.shape) < 2:
        raise ValueError("A Potential grid needs at least 2 points along alpha, beta and gamma.")
    alpha_grid, beta_grid, gamma_grid = _numeric_grid_axes(potential_grid.shape)

    # derivatives with respect to the Euler angles (second order, also at the edges)
    eo = 2 if min(potential_grid.shape) >= 3 else 1
    da = np.gradient(potential_grid, alpha_grid, axis=0, edge_order=eo)
    db = np.gradient(potential_grid, beta_grid, axis=1, edge_order=eo)
    dg = np.gradient(potential_grid, gamma_grid, axis=2, edge_order=eo)

    # ... converted to derivatives for rotations about the body axes x, y, z
    # (EasySpin stochtraj_diffusion.m, gradient_euler): with R = Rz(a) Ry(b) Rz(g),
    # a unit rotation rate about body x changes the angles at the rates
    # (-cos g / sin b, sin g, cos g cot b), about body y at (sin g / sin b, cos g, -sin g cot b).
    B = beta_grid[None, :, None]
    G = gamma_grid[None, None, :]
    dx = -np.cos(G) / np.sin(B) * da + np.sin(G) * db + np.cos(G) / np.tan(B) * dg
    dy = np.sin(G) / np.sin(B) * da + np.cos(G) * db - np.sin(G) / np.tan(B) * dg
    dz = dg

    interps = [RegularGridInterpolator((alpha_grid, beta_grid, gamma_grid), d, method='linear')
               for d in (dx, dy, dz)]

    def grad_fn(alpha, beta, gamma):
        # alpha and gamma are periodic; beta beyond the first/last grid point (next
        # to the poles) uses the nearest grid value
        pts = np.stack([np.mod(alpha, 2 * np.pi), np.clip(beta, beta_grid[0], beta_grid[-1]),
                        np.mod(gamma, 2 * np.pi)], axis=-1)
        return np.stack([f(pts) for f in interps], axis=0)

    return grad_fn


# ---------------------------------------------------------------------------
# Quaternion ↔ Euler conversion (active convention, matching MATLAB)
# ---------------------------------------------------------------------------

def _euler2quat_active(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Convert Euler angles (z-y'-z'') to quaternion (active convention)."""
    ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
    cb, sb = np.cos(beta / 2), np.sin(beta / 2)
    cg, sg = np.cos(gamma / 2), np.sin(gamma / 2)

    q = np.array([
        ca * cb * cg - sa * cb * sg,
        ca * sb * sg - sa * sb * cg,
        ca * sb * cg + sa * sb * sg,
        ca * cb * sg + sa * cb * cg,
    ])
    return q


def _quat2euler_active(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert quaternion(s) to Euler angles (active, z-y'-z''); the inverse of
    :func:`_euler2quat_active`.

    Parameters
    ----------
    q:
        Quaternions, shape ``(4,)`` or ``(4, N)``.

    Returns
    -------
    alpha, beta, gamma:
        Euler angles in radians (alpha and gamma in (-pi, pi]).  At the poles
        (beta = 0 or pi) only one combination of alpha and gamma is defined;
        gamma is then set to zero.
    """
    if q.ndim == 1:
        q = q[:, np.newaxis]

    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

    # with s = (alpha+gamma)/2 and d = (gamma-alpha)/2:
    #   q0 = cos(beta/2) cos s, q3 = cos(beta/2) sin s, q1 = sin(beta/2) sin d, q2 = sin(beta/2) cos d
    cosb = q0**2 - q1**2 - q2**2 + q3**2
    sb = 2.0 * np.sqrt((q1**2 + q2**2) * (q0**2 + q3**2))    # sin(beta) >= 0, accurate near the poles
    beta = np.arctan2(sb, cosb)
    safe = sb > 1e-10

    # pole: R = Rz(alpha) for beta = 0, Rz(alpha) Ry(pi) for beta = pi
    pole_sign = np.where(cosb >= 0, 1.0, -1.0)
    alpha = np.where(
        safe,
        np.arctan2(q2 * q3 - q0 * q1, q1 * q3 + q0 * q2),
        np.arctan2(pole_sign * 2 * (q0 * q3 + q1 * q2), pole_sign * (q0**2 + q1**2 - q2**2 - q3**2)),
    )
    gamma = np.where(
        safe,
        np.arctan2(q2 * q3 + q0 * q1, -q1 * q3 + q0 * q2),
        0.0,
    )

    return alpha, beta, gamma


# ---------------------------------------------------------------------------
# Batch quaternion → rotation matrix
# ---------------------------------------------------------------------------

def _quat_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    """Convert quaternion trajectories to rotation matrices.

    Parameters
    ----------
    q:
        Quaternion array, shape ``(4, nSteps, nTraj)``.

    Returns
    -------
    R:
        Rotation matrices, shape ``(3, 3, nSteps, nTraj)``.
    """
    import torch
    qt = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float64))
    q0, q1, q2, q3 = qt[0], qt[1], qt[2], qt[3]
    R = torch.empty((3, 3) + tuple(q0.shape), dtype=torch.float64)
    R[0, 0] = 1 - 2 * (q2 * q2 + q3 * q3)
    R[0, 1] = 2 * (q1 * q2 - q0 * q3)
    R[0, 2] = 2 * (q1 * q3 + q0 * q2)
    R[1, 0] = 2 * (q1 * q2 + q0 * q3)
    R[1, 1] = 1 - 2 * (q1 * q1 + q3 * q3)
    R[1, 2] = 2 * (q2 * q3 - q0 * q1)
    R[2, 0] = 2 * (q1 * q3 - q0 * q2)
    R[2, 1] = 2 * (q2 * q3 + q0 * q1)
    R[2, 2] = 1 - 2 * (q1 * q1 + q2 * q2)
    return R.numpy()

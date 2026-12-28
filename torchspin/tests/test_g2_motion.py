"""Regression tests for the motional-regime review fixes B171-B173, B180, B181, B185.

Every expected value is an independent truth (Boltzmann statistics, an exact
symmetry, two-site exchange theory, an analytical line shape, linearity in the
weight, or a different exact code path), not the output of the fixed code.
Stochastic tests are seeded; their tolerances are five or more standard errors.
"""
import importlib
import math
import warnings

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from torchspin import (SpinSystem, Experiment, Options, cardamom, CardamomPar, chili,
                       ChiliOptions, garlic, pepper)
from torchspin.angmom import wignerd
from torchspin.cardamom import CardamomOptions
from torchspin.constants import BMAGN, PLANCK
from torchspin.stochtraj_diffusion import stochtraj_diffusion, DiffusionPar
from torchspin.stochtraj_jump import stochtraj_jump, JumpPar

# the module (torchspin.stochtraj_diffusion as an attribute is the function of that name)
sd = importlib.import_module('torchspin.stochtraj_diffusion')


# ---------------------------------------------------------------------------
# helpers (independent of the code under test)
# ---------------------------------------------------------------------------

def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _R_euler(a, b, g):
    """Active rotation matrix Rz(a) Ry(b) Rz(g): the columns are the molecular axes."""
    return _rz(a) @ _ry(b) @ _rz(g)


def _euler_of_R(R):
    """(alpha, beta, gamma) of R = Rz(alpha) Ry(beta) Rz(gamma), away from the poles."""
    return math.atan2(R[1, 2], R[0, 2]), math.acos(max(-1.0, min(1.0, R[2, 2]))), math.atan2(R[2, 1], -R[2, 0])


def _U_euler(P, a, b, g):
    """U/kT = -sum w Re[lambda D^L_MK(a, b, g)], w = 1 for M = K = 0 and 2 otherwise
    (the convention of chili), from the library's Euler-angle Wigner function."""
    u = 0.0
    for L, M, K, lam in P:
        L, M, K = int(np.real(L)), int(np.real(M)), int(np.real(K))
        u -= (1.0 if (M == 0 and K == 0) else 2.0) * np.real(lam * wignerd([L, M, K], a, b, g))
    return float(u)


def _boltzmann_averages(P, observables, n=36, nb=32):
    """Averages of f(a, b, g) over p ~ exp(-U) sin(b) by quadrature."""
    P = np.asarray(P, dtype=complex)
    a = (np.arange(n) + 0.5) * 2 * np.pi / n
    x, wx = np.polynomial.legendre.leggauss(nb)
    b = np.arccos(x)
    num = np.zeros(len(observables))
    den = 0.0
    for ai in a:
        for bi, wi in zip(b, wx):
            for gi in a:
                w = wi * math.exp(-_U_euler(P, ai, bi, gi))
                den += w
                for k, f in enumerate(observables):
                    num[k] += w * f(ai, bi, gi)
    return num / den


def _p2_boltzmann(lam):
    w = lambda u: np.exp(lam * (1.5 * u * u - 0.5))
    return quad(lambda u: (1.5 * u * u - 0.5) * w(u), -1, 1)[0] / quad(w, -1, 1)[0]


def _uniform_starts(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(0, 2 * np.pi, n), np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n)])


def _cos(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


# ---------------------------------------------------------------------------
# B171: orienting potential in stochtraj_diffusion / cardamom
# ---------------------------------------------------------------------------

class TestB171PotentialTorque:

    def test_quat2euler_inverts_euler2quat(self):
        """(alpha, beta, gamma) -> q -> (alpha, beta, gamma); alpha and gamma were swapped."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            a, b, g = rng.uniform(-3, 3), rng.uniform(0.05, 3.09), rng.uniform(-3, 3)
            q = np.asarray(sd._euler2quat_active(a, b, g))[:, None]
            a2, b2, g2 = sd._quat2euler_active(q)
            assert abs(b2[0] - b) < 1e-10
            assert abs(np.angle(np.exp(1j * (a2[0] - a)))) < 1e-9
            assert abs(np.angle(np.exp(1j * (g2[0] - g)))) < 1e-9

    @pytest.mark.parametrize("beta", [0.0, np.pi])
    def test_quat2euler_at_the_poles_gives_the_same_rotation(self, beta):
        q = np.asarray(sd._euler2quat_active(0.4, beta, 0.9))[:, None]
        a2, b2, g2 = sd._quat2euler_active(q)
        np.testing.assert_allclose(_R_euler(a2[0], b2[0], g2[0]), _R_euler(0.4, beta, 0.9), atol=1e-12)

    def test_quaternion_is_Rz_Ry_Rz(self):
        """The trajectory rotation matrix of euler2quat(a, b, g) is Rz(a) Ry(b) Rz(g)."""
        q = np.asarray(sd._euler2quat_active(0.3, 0.7, 1.1))
        R = sd._quat_to_rotmat_batch(q[:, None, None])[:, :, 0, 0]
        np.testing.assert_allclose(R, _R_euler(0.3, 0.7, 1.1), atol=1e-12)

    def test_wigner_function_of_quaternion(self):
        """D^L_MK(q) equals exp(-i M alpha) d^L_MK(beta) exp(-i K gamma) (angmom.wignerd)."""
        rng = np.random.default_rng(1)
        for _ in range(100):
            a, b, g = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
            L = int(rng.integers(1, 5)); M = int(rng.integers(-L, L + 1)); K = int(rng.integers(-L, L + 1))
            q = np.asarray(sd._euler2quat_active(a, b, g))[:, None]
            assert abs(sd._wignerd_quat(L, M, K, q)[0] - wignerd([L, M, K], a, b, g)) < 1e-12

    def test_torque_is_the_body_frame_derivative_of_the_potential(self):
        """torque_k = -dU/d(eps) for a rotation by eps about the molecular axis k
        (R -> R Rot_k(eps), the step the propagator takes).  U is evaluated
        independently, from Euler angles of the rotated matrix.  The old code
        returned -dU/d(alpha, beta, gamma) instead."""
        P = np.array([[2, 0, 0, 1.3], [2, 0, 2, -0.7 + 0.2j], [4, 1, 3, 0.4 - 0.9j], [2, 2, 1, 0.5j], [3, 1, 0, 0.8]],
                     dtype=complex)
        LMK, lam = P[:, :3].real.astype(int), P[:, 3]
        rng = np.random.default_rng(2)
        eps = 1e-5
        rot = [lambda e: _R_euler(0, 0, 0) @ np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]]),
               _ry, _rz]
        for _ in range(12):
            a, b, g = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 2.8), rng.uniform(0, 2 * np.pi)
            q = np.asarray(sd._euler2quat_active(a, b, g))[:, None]
            torque = sd._calc_aniso_torque(LMK, lam, q)[:, 0]
            R = _R_euler(a, b, g)
            for k in range(3):
                Up = _U_euler(P, *_euler_of_R(R @ rot[k](eps)))
                Um = _U_euler(P, *_euler_of_R(R @ rot[k](-eps)))
                assert abs(torque[k] + (Up - Um) / (2 * eps)) < 1e-6, (k, torque[k], -(Up - Um) / (2 * eps))

    @pytest.mark.parametrize("lam", [2.0, -2.0, 4.0])
    def test_axial_potential_gives_the_boltzmann_order_parameter(self, lam):
        """<P2(cos beta)> after equilibration from uniform starts (old code: -0.14 for
        lambda = +2, where Boltzmann gives +0.439)."""
        nT = 2000
        _, R, _ = stochtraj_diffusion(1e8, DiffusionPar(dt=1e-11, nSteps=1500, nTraj=nT, seed=11,
                                                        OriStart=_uniform_starts(nT, 3)),
                                      Potential=np.array([[2, 0, 0, lam]]))
        P2 = (1.5 * R[2, 2] ** 2 - 0.5)
        assert abs(P2[0].mean()) < 0.05                       # starts are uniform
        late = P2[1000:].mean(axis=0)                         # 10-15 ns, tcorr = 1.7 ns
        sem = late.std() / np.sqrt(nT)
        assert sem < 0.008
        assert abs(late.mean() - _p2_boltzmann(lam)) < 0.035, (late.mean(), _p2_boltzmann(lam))

    def test_default_starts_are_boltzmann_distributed(self):
        """Without OriStart the trajectories start in equilibrium (old code: uniform)."""
        _, R, _ = stochtraj_diffusion(1e8, DiffusionPar(dt=1e-11, nSteps=2, nTraj=20000, seed=4),
                                      Potential=np.array([[2, 0, 0, 2.0]]))
        P2 = 1.5 * R[2, 2, 0] ** 2 - 0.5
        assert abs(P2.mean() - _p2_boltzmann(2.0)) < 0.02      # standard error 0.003

    def test_general_potential_and_anisotropic_diffusion(self):
        """Terms with K != 0 and a rhombic diffusion tensor: the equilibrium averages
        do not depend on the diffusion tensor and equal the Boltzmann averages."""
        P = [[2, 0, 0, 1.0], [2, 0, 2, 1.2]]
        obs = [lambda a, b, g: 1.5 * math.cos(b) ** 2 - 0.5,
               lambda a, b, g: math.sin(b) ** 2 * math.cos(2 * g)]      # (z_lab.x_mol)^2 - (z_lab.y_mol)^2
        exact = _boltzmann_averages(P, obs)
        assert exact[1] > 0.2                                           # the K = 2 term orders
        nT = 4000
        _, R, _ = stochtraj_diffusion([3e7, 1e8, 3e8], DiffusionPar(dt=1e-11, nSteps=800, nTraj=nT, seed=5),
                                      Potential=np.array(P))
        sim = [(1.5 * R[2, 2] ** 2 - 0.5), R[2, 0] ** 2 - R[2, 1] ** 2]
        for o, ex in zip(sim, exact):
            assert abs(o[0].mean() - ex) < 0.03, ('start', o[0].mean(), ex)        # standard error 0.006
            assert abs(o[300:].mean() - ex) < 0.03, ('late', o[300:].mean(), ex)

    def test_complex_M_K_potential(self):
        P = np.array([[2, 0, 0, -1.0], [2, 1, 2, 0.8 - 0.5j], [4, 2, 0, 0.6]], dtype=complex)
        obs = [lambda a, b, g: 1.5 * math.cos(b) ** 2 - 0.5,
               lambda a, b, g: (math.cos(a) * math.sin(b)) ** 2]        # (x_lab.z_mol)^2
        exact = _boltzmann_averages(P, obs)
        nT = 4000
        _, R, _ = stochtraj_diffusion(1e8, DiffusionPar(dt=1e-11, nSteps=800, nTraj=nT, seed=9), Potential=P)
        sim = [(1.5 * R[2, 2] ** 2 - 0.5), R[0, 2] ** 2]
        for o, ex in zip(sim, exact):
            assert abs(o[0].mean() - ex) < 0.03, ('start', o[0].mean(), ex)
            assert abs(o[300:].mean() - ex) < 0.03, ('late', o[300:].mean(), ex)

    def test_potential_on_a_grid(self):
        """The same axial potential given as a 3D grid (old code: <P2> about -0.02)."""
        na, nb, ng = 25, 60, 25
        beta = np.linspace(0, np.pi, nb + 2)[1:-1]
        U = np.broadcast_to((-2.0 * (1.5 * np.cos(beta) ** 2 - 0.5))[None, :, None], (na, nb, ng)).copy()
        nT = 3000
        _, R, _ = stochtraj_diffusion(1e8, DiffusionPar(dt=1e-11, nSteps=1500, nTraj=nT, seed=6,
                                                        OriStart=_uniform_starts(nT, 8)), Potential=U)
        P2 = 1.5 * R[2, 2] ** 2 - 0.5
        assert abs(P2[1000:].mean() - _p2_boltzmann(2.0)) < 0.04
        _, R, _ = stochtraj_diffusion(1e8, DiffusionPar(dt=1e-11, nSteps=2, nTraj=20000, seed=6), Potential=U)
        assert abs((1.5 * R[2, 2, 0] ** 2 - 0.5).mean() - _p2_boltzmann(2.0)) < 0.03    # equilibrium starts

    def test_seeded_potential_trajectories_are_reproducible(self):
        par = DiffusionPar(dt=1e-10, nSteps=20, nTraj=6, seed=3)
        a = stochtraj_diffusion(1e8, par, Potential=np.array([[2, 0, 2, 1.0]]))[2]
        b = stochtraj_diffusion(1e8, par, Potential=np.array([[2, 0, 2, 1.0]]))[2]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.sum(a ** 2, axis=0), 1.0, atol=1e-12)

    @pytest.mark.parametrize("row, msg", [
        ([2, 0, -2, 1.0], "K >= 0"),
        ([2, -1, 0, 1.0], "K >= 0"),
        ([2, 3, 0, 1.0], r"\|M\| <= L"),
        ([2, 0, 0, 1.0 + 1.0j], "real"),
        ([2.5, 0, 0, 1.0], "integers"),
    ])
    def test_invalid_potential_terms_raise(self, row, msg):
        with pytest.raises(ValueError, match=msg):
            stochtraj_diffusion(1e8, DiffusionPar(dt=1e-10, nSteps=5, nTraj=2), Potential=np.array([row]))

    def test_zero_potential_equals_no_potential(self):
        par = DiffusionPar(dt=1e-10, nSteps=30, nTraj=7, seed=2)
        a = stochtraj_diffusion(1e8, par)[2]
        b = stochtraj_diffusion(1e8, par, Potential=np.array([[2, 0, 0, 0.0]]))[2]
        np.testing.assert_array_equal(a, b)

    @pytest.mark.slow
    def test_cardamom_with_potential_matches_chili(self):
        """End to end against chili, which shares no trajectory code (old code: cosine 0.81)."""
        exp = Experiment(mwFreq=9.5, Range=[334, 343], nPoints=400, Harmonic=1)
        sys = SpinSystem(S=0.5, g=[2.009, 2.006, 2.002], lw=[0, 0.15], tcorr=5e-9, Potential=[[2, 0, 0, 2.0]])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            c = chili(sys, exp, ChiliOptions(LLMK=[14, 7, 6, 2], GridSize=9))[1].numpy()
            y = cardamom(sys, exp, CardamomPar(Model='diffusion', dtSpin=1e-9, dtSpatial=1e-10, nSteps=350,
                                               nTraj=80, nOrients=100, seed=1))[1]
        assert _cos(y, c) > 0.99, _cos(y, c)


# ---------------------------------------------------------------------------
# B172: cardamom line width from lwpp, tilted g and A frames
# ---------------------------------------------------------------------------

class TestB172CardamomInputs:
    PAR = dict(Model='diffusion', dtSpin=1e-9, nSteps=300, nTraj=20, nOrients=12, seed=1)

    @pytest.mark.parametrize("lwpp", [[0.0, 0.3], [0.3, 0.0]])
    def test_lwpp_is_the_peak_to_peak_width(self, lwpp):
        """One isotropic line: its derivative peak-to-peak width is lwpp (old code: no
        broadening at all, 0.02 mT from the FID length)."""
        exp = Experiment(mwFreq=9.5, Range=[336, 342], nPoints=3001, Harmonic=1)
        B, y, _, _ = cardamom(SpinSystem(S=0.5, g=2.005, tcorr=1e-9, lwpp=lwpp), exp,
                              CardamomPar(Model='diffusion', dtSpin=1e-9, nSteps=2000, nTraj=2, nOrients=2, seed=1))
        assert abs((B[np.argmin(y)] - B[np.argmax(y)]) - 0.3) < 0.01

    @pytest.mark.parametrize("frame", [[0.0, np.pi / 2, 0.0], [np.pi / 2, 0.0, 0.0], [np.pi / 2, np.pi / 2, 0.0]])
    def test_tilted_frames_equal_permuted_principal_values(self, frame):
        """Euler angles that map axes onto axes: the tilted tensor is a permutation of
        the principal values, R^T diag R with R = Ry(beta) Rz(alpha) (passive, the
        EasySpin convention), so the spectrum must equal that of the permuted,
        untilted system with the same seed (old code: frames ignored)."""
        g, A = np.array([2.009, 2.006, 2.002]), np.array([20.0, 25.0, 100.0])
        ca, sa, cb, sb = math.cos(frame[0]), math.sin(frame[0]), math.cos(frame[1]), math.sin(frame[1])
        R = np.array([[cb, 0, -sb], [0, 1, 0], [sb, 0, cb]]) @ np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])
        gM, AM = R.T @ np.diag(g) @ R, R.T @ np.diag(A) @ R
        assert np.allclose(gM, np.diag(np.diag(gM)), atol=1e-12)
        assert not np.allclose(np.diag(gM), g)
        exp = Experiment(mwFreq=9.5, Range=[334, 343], nPoints=400, Harmonic=1)
        base = dict(S=0.5, tcorr=5e-9, lw=[0, 0.15], Nucs='15N')
        par = CardamomPar(**self.PAR)
        y_tilt = cardamom(SpinSystem(g=g.tolist(), A=A.tolist(), gFrame=frame, AFrame=frame, **base), exp, par)[1]
        y_perm = cardamom(SpinSystem(g=np.diag(gM).tolist(), A=np.diag(AM).tolist(), **base), exp, par)[1]
        y_flat = cardamom(SpinSystem(g=g.tolist(), A=A.tolist(), **base), exp, par)[1]
        scale = np.abs(y_perm).max()
        assert np.abs(y_tilt - y_perm).max() < 1e-9 * scale
        assert np.abs(y_tilt - y_flat).max() > 1e-3 * scale

    def test_only_gframe_tilted_differs_from_untilted(self):
        exp = Experiment(mwFreq=9.5, Range=[334, 343], nPoints=400, Harmonic=1)
        base = dict(S=0.5, g=[2.009, 2.006, 2.002], tcorr=5e-9, lw=[0, 0.15], Nucs='15N', A=[20.0, 20.0, 100.0])
        par = CardamomPar(**self.PAR)
        y0 = cardamom(SpinSystem(**base), exp, par)[1]
        y1 = cardamom(SpinSystem(gFrame=[0.4, np.pi / 3, 0.9], **base), exp, par)[1]
        assert np.abs(y1 - y0).max() > 1e-2 * np.abs(y0).max()

    @pytest.mark.slow
    def test_general_gframe_matches_chili(self):
        """Three nonzero Euler angles against chili (old code: cosine 0.62)."""
        exp = Experiment(mwFreq=9.5, Range=[334, 343], nPoints=400, Harmonic=1)
        sys = SpinSystem(S=0.5, g=[2.009, 2.006, 2.002], tcorr=5e-9, lw=[0, 0.15], Nucs='15N',
                         A=[-20.0, -20.0, -100.0], gFrame=[0.4, np.pi / 3, 0.9])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            c = chili(sys, exp, ChiliOptions(LLMK=[14, 7, 6, 2]))[1].numpy()
            y = cardamom(sys, exp, CardamomPar(Model='diffusion', dtSpin=1e-9, nSteps=350, nTraj=80,
                                               nOrients=120, seed=1))[1]
        assert _cos(y, c) > 0.99, _cos(y, c)

    def test_istos_with_tilted_frame_raises(self):
        exp = Experiment(mwFreq=9.5, Range=[334, 343], nPoints=400, Harmonic=1)
        sys = SpinSystem(S=0.5, g=[2.009, 2.006, 2.002], tcorr=5e-9, lw=[0, 0.15], gFrame=[0, np.pi / 3, 0])
        with pytest.raises(ValueError, match="tilted tensor frames"):
            cardamom(sys, exp, CardamomPar(Model='diffusion', dtSpin=1e-9, nSteps=20, nTraj=2, nOrients=2, seed=1),
                     CardamomOptions(Method='ISTOs'))


# ---------------------------------------------------------------------------
# B173: jump trajectories start from the equilibrium populations
# ---------------------------------------------------------------------------

def _two_site_exchange(B, k12, k21, lw_mT, g1, g2, nu):
    """First-derivative field-swept spectrum of two exchanging sites (McConnell)."""
    p = np.array([k21, k12]) / (k12 + k21)
    K = np.array([[-k12, k21], [k12, -k21]])                    # dp/dt = K p
    R2 = np.pi * lw_mT * 1e-3 * 0.5 * (g1 + g2) * BMAGN / PLANCK    # Lorentzian FWHM -> 1/T2
    out = []
    for b in B:
        w = 2 * np.pi * (np.array([g1, g2]) * BMAGN * b * 1e-3 / PLANCK - nu)
        out.append(np.linalg.solve(np.diag(1j * w + R2) - K, p.astype(complex)).sum().real)
    return np.gradient(np.array(out), B)


class TestB173JumpStarts:

    def test_two_state_start_populations(self):
        """Rates 1 -> 2 of 1e5 /s and 2 -> 1 of 9e5 /s: 90 % in state 1 from the first
        step on (old code: 50 % at the start)."""
        k12, k21 = 1e5, 9e5
        _, st = stochtraj_jump(TransRates=np.array([[-k12, k12], [k21, -k21]]),
                               par=JumpPar(dt=1e-9, nSteps=40, nTraj=20000, seed=1), statesOnly=True)
        assert abs((st[0] == 1).mean() - 0.9) < 0.012           # standard error 0.002
        assert abs((st[-1] == 1).mean() - 0.9) < 0.012

    def test_three_state_start_populations(self):
        T = np.array([[-3.0, 1.0, 2.0], [4.0, -5.0, 1.0], [0.5, 2.0, -2.5]]) * 1e6
        w, v = np.linalg.eig(T.T)
        p = np.real(v[:, np.argmin(np.abs(w))]); p /= p.sum()    # p T = 0
        _, st = stochtraj_jump(TransRates=T, par=JumpPar(dt=1e-9, nSteps=3, nTraj=30000, seed=2), statesOnly=True)
        for k in range(3):
            assert abs((st[0] == k + 1).mean() - p[k]) < 0.015   # standard error 0.003

    def test_transprob_start_populations(self):
        TPM = np.array([[0.98, 0.02], [0.06, 0.94]])             # stationary 0.75 : 0.25
        _, st = stochtraj_jump(TransProb=TPM, par=JumpPar(dt=1e-9, nSteps=3, nTraj=20000, seed=3), statesOnly=True)
        assert abs((st[0] == 1).mean() - 0.75) < 0.016

    def test_states_start_is_honored_and_checked(self):
        T = np.array([[-1e5, 1e5], [9e5, -9e5]])
        _, st = stochtraj_jump(TransRates=T, par=JumpPar(dt=1e-9, nSteps=3, nTraj=50, seed=1, StatesStart=2),
                               statesOnly=True)
        assert np.all(st[0] == 2)
        with pytest.raises(ValueError, match="StatesStart"):
            stochtraj_jump(TransRates=T, par=JumpPar(dt=1e-9, nSteps=3, nTraj=5, StatesStart=3), statesOnly=True)

    def test_cardamom_jump_line_ratio_matches_two_site_exchange(self):
        """Slow 90:10 exchange between g = 2.002 and g = 2.009: peak-to-peak ratio of
        the two lines 10.6 (old code: 1.17)."""
        k12, k21 = 1e5, 9e5
        sys = SpinSystem(S=0.5, g=[2.009, 2.009, 2.002], lw=[0, 0.1], TransRates=[[-k12, k12], [k21, -k21]],
                         Orientations=np.array([[0, 0, 0], [0, np.pi / 2, 0]]))
        B, y, _, _ = cardamom(sys, Experiment(mwFreq=9.5, Range=[336, 341], nPoints=800, Harmonic=1),
                              CardamomPar(Model='jump', dtSpin=1e-9, nSteps=1000, nTraj=1500,
                                          Orients=np.array([[0.0, 0.0]]), seed=2))
        ref = _two_site_exchange(B, k12, k21, 0.1, 2.002, 2.009, 9.5e9)
        hi = B > 338.5
        ratio = lambda v: np.ptp(v[hi]) / np.ptp(v[~hi])
        assert 10.0 < ratio(ref) < 11.0
        # 150 +- 12 of the 1500 trajectories start in the minor state: 8 % standard error
        assert abs(ratio(y) / ratio(ref) - 1.0) < 0.3, (ratio(y), ratio(ref))


# ---------------------------------------------------------------------------
# B180: gradient with respect to the component weight
# ---------------------------------------------------------------------------

class TestB180WeightGradient:
    EXP = dict(mwFreq=9.5, Range=[332, 344], nPoints=300, Harmonic=0)

    @pytest.mark.parametrize("sim, nucs, extra", [
        (garlic, '14N', {}),
        (garlic, 'N', {}),              # natural isotope mixture
        (chili, 'N', {'tcorr': 1e-9}),
        (pepper, 'N', {}),
    ])
    def test_weight_gradient_is_the_unit_weight_spectrum(self, sim, nucs, extra):
        """The spectrum is linear in the weight: d(sum spec)/d(weight) = sum of the
        spectrum at weight 1 (old code: no gradient, or 0)."""
        kw = dict(S=0.5, g=[2.009, 2.006, 2.002], lw=[0, 0.2], Nucs=nucs, A=[16.0, 16.0, 95.0], **extra)
        exp = Experiment(**self.EXP)
        w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y = sim(SpinSystem(weight=w, **kw), exp)[1]
            unit = sim(SpinSystem(weight=1.0, **kw), exp)[1]
        assert y.requires_grad
        y.sum().backward()
        assert w.grad is not None
        np.testing.assert_allclose(float(w.grad), float(unit.sum()), rtol=1e-6)
        np.testing.assert_allclose(y.detach().numpy(), 0.5 * unit.detach().numpy(), rtol=1e-9,
                                   atol=1e-12 * float(unit.abs().max()))

    def test_isotopologue_weights_keep_the_graph(self):
        from torchspin.isotopologues import isotopologues
        w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        iso = isotopologues(SpinSystem(S=0.5, g=2.0, Nucs='N', A=[16.0, 16.0, 95.0], weight=w))
        assert len(iso) == 2
        total = sum(s.weight for s in iso)
        assert torch.is_tensor(total) and total.requires_grad
        np.testing.assert_allclose(float(total.detach()), 0.5, rtol=1e-9)

    def test_float_weight_is_unchanged(self):
        from torchspin.isotopologues import isotopologues
        iso = isotopologues(SpinSystem(S=0.5, g=2.0, Nucs='N', A=[16.0, 16.0, 95.0], weight=0.5))
        assert all(isinstance(s.weight, float) for s in iso)
        np.testing.assert_allclose(sum(s.weight for s in iso), 0.5, rtol=1e-12)


# ---------------------------------------------------------------------------
# B181: chili PostConvNucs with full 3x3 g and A matrices
# ---------------------------------------------------------------------------

class TestB181PostConvFullTensors:
    G = [2.0088, 2.0061, 2.0027]
    A = [[16.0, 16.0, 95.0], [8.0, 10.0, 12.0]]
    BASE = dict(S=0.5, Nucs='14N,1H', tcorr=1e-9, lw=[0, 0.1])

    def _run(self, pc, **kw):
        exp = Experiment(mwFreq=9.5, Range=[331, 346], nPoints=601, Harmonic=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return chili(SpinSystem(**kw), exp, ChiliOptions(LLMK=[6, 3, 2, 2], PostConvNucs=pc))[1].numpy()

    @pytest.mark.parametrize("full_g, full_A", [(True, False), (False, True), (True, True)])
    def test_diagonal_full_matrices_equal_principal_values(self, full_g, full_A):
        """diag(g) and diag(A) as 3x3 matrices are the same spin system as the
        principal values (old code: 1.3x and 11.5x of the peak off)."""
        ref = self._run([2], g=self.G, A=self.A, **self.BASE)
        g = np.diag(self.G).tolist() if full_g else self.G
        A = np.vstack([np.diag(a) for a in self.A]).tolist() if full_A else self.A
        y = self._run([2], g=g, A=A, **self.BASE)
        assert np.abs(y - ref).max() < 1e-6 * np.abs(ref).max()

    def test_kept_nucleus_gets_its_own_block(self):
        """Post-convolving nucleus 1 leaves nucleus 2 in the SLE with rows 3..5 of A."""
        base = dict(S=0.5, Nucs='1H,14N', tcorr=1e-9, lw=[0, 0.1])
        A = [self.A[1], self.A[0]]
        ref = self._run([1], g=self.G, A=A, **base)
        y = self._run([1], g=self.G, A=np.vstack([np.diag(a) for a in A]).tolist(), **base)
        assert np.abs(y - ref).max() < 1e-6 * np.abs(ref).max()

    def test_rotated_full_matrices_equal_principal_values_with_frames(self):
        from torchspin import erot
        ang = [0.3, 0.8, 1.1]
        R = erot(ang).numpy()
        full = lambda v: R.T @ np.diag(v) @ R
        ref = self._run([2], g=self.G, gFrame=ang, A=self.A, AFrame=[ang, ang], **self.BASE)
        y = self._run([2], g=full(self.G).tolist(), A=np.vstack([full(a) for a in self.A]).tolist(), **self.BASE)
        assert np.abs(y - ref).max() < 1e-6 * np.abs(ref).max()

    def test_post_convolution_close_to_full_treatment(self):
        """Sanity: with full matrices the post-convolved spectrum is still within the
        accuracy of the approximation of the spectrum with both nuclei in the SLE."""
        exact = self._run([], g=self.G, A=self.A, **self.BASE)
        y = self._run([2], g=np.diag(self.G).tolist(), A=np.vstack([np.diag(a) for a in self.A]).tolist(), **self.BASE)
        assert np.abs(y - exact).max() < 0.1 * np.abs(exact).max()


# ---------------------------------------------------------------------------
# B185: garlic evaluates Lorentzian lines on the output axis
# ---------------------------------------------------------------------------

class TestB185GarlicNarrowLines:
    R = [332.0, 346.0]

    def _fast(self, tcorr, n, lw=(0.0, 0.0), harmonic=1):
        sys = SpinSystem(S=0.5, g=[2.0088, 2.0061, 2.0027], Nucs='14N', A=[16.0, 16.0, 95.0], tcorr=tcorr, lw=list(lw))
        return garlic(sys, Experiment(mwFreq=9.5, Range=self.R, nPoints=n, Harmonic=harmonic))[1].numpy()

    @pytest.mark.parametrize("harmonic", [0, 1])
    def test_single_lorentzian_is_exact_at_the_output_points(self, harmonic):
        """One line, Lorentzian FWHM 0.1 mT on a 0.027 mT axis: the analytical
        Lorentzian at the axis points (old code: about 2 % off from interpolation)."""
        g, lw, n = 2.0023, 0.1, 512
        x0 = PLANCK * 9.5e9 / (g * BMAGN) * 1e3
        x, y = garlic(SpinSystem(S=0.5, g=g, lw=[0.0, lw]), Experiment(mwFreq=9.5, Range=self.R, nPoints=n, Harmonic=harmonic),
                      Options(AccumMethod='explicit'))
        x, y = x.numpy(), y.numpy()
        u = (x - x0) / (lw / 2)
        ref = 1 / (1 + u ** 2) if harmonic == 0 else -2 * u / (1 + u ** 2) ** 2
        # compare shapes through the least-squares scale (the absolute scale is not at issue)
        scale = (y @ ref) / (ref @ ref)
        assert np.abs(y - scale * ref).max() < 1e-8 * np.abs(y).max()

    def test_voigt_line_is_exact_at_the_output_points(self):
        """Gaussian 0.05 mT with Lorentzian 0.1 mT against scipy's Voigt profile."""
        from scipy.special import voigt_profile
        g, n = 2.0023, 512
        x0 = PLANCK * 9.5e9 / (g * BMAGN) * 1e3
        x, y = garlic(SpinSystem(S=0.5, g=g, lw=[0.05, 0.1]), Experiment(mwFreq=9.5, Range=self.R, nPoints=n, Harmonic=0),
                      Options(AccumMethod='explicit'))
        x, y = x.numpy(), y.numpy()
        ref = voigt_profile(x - x0, 0.05 / (2 * math.sqrt(2 * math.log(2))), 0.05)
        scale = (y @ ref) / (ref @ ref)
        assert np.abs(y - scale * ref).max() < 2e-4 * np.abs(y).max()

    @pytest.mark.parametrize("lw", [(0.0, 0.0), (0.0, 0.02), (0.05, 0.0)])
    @pytest.mark.parametrize("tcorr", [1e-10, 1.98e-10])
    def test_fast_motion_spectrum_does_not_depend_on_the_axis_density(self, tcorr, lw):
        """The same field points from a 16 times denser axis (old code: 2-9 % different)."""
        n = 512
        a = self._fast(tcorr, n, lw)
        b = self._fast(tcorr, (n - 1) * 16 + 1, lw)[::16]
        assert np.linalg.norm(a - b) < 1e-5 * np.linalg.norm(b)

    def test_fast_motion_amplitude_is_smooth_in_tcorr(self):
        """0.2 % steps in tcorr change the peak-to-peak amplitude by well under 1 %
        (old code: jumps of up to 8.5 %)."""
        ts = 1.9e-10 * 1.002 ** np.arange(30)
        pp = np.array([np.ptp(self._fast(t, 512)) for t in ts])
        assert np.abs(np.diff(pp) / pp[:-1]).max() < 0.01

    def test_fast_motion_gradient_matches_finite_differences(self):
        """Still differentiable in tcorr (through logtcorr)."""
        exp = Experiment(mwFreq=9.5, Range=self.R, nPoints=256, Harmonic=1)
        def f(lt):
            return garlic(SpinSystem(S=0.5, g=[2.0088, 2.0061, 2.0027], Nucs='14N', A=[16.0, 16.0, 95.0],
                                     logtcorr=lt, lw=[0.0, 0.02]), exp)[1]
        lt = torch.tensor(-9.7, dtype=torch.float64, requires_grad=True)
        y = f(lt)
        (y ** 2).sum().backward()
        h = 1e-5
        fd = (float((f(torch.tensor(-9.7 + h, dtype=torch.float64)) ** 2).sum())
              - float((f(torch.tensor(-9.7 - h, dtype=torch.float64)) ** 2).sum())) / (2 * h)
        np.testing.assert_allclose(float(lt.grad), fd, rtol=1e-5)


# ---------------------------------------------------------------------------
# Follow-up (reviewer 2, R2-9 and R2-10): post-convolution kernel position,
# inputs that were dropped without a message
# ---------------------------------------------------------------------------

def _first_moment(x, y):
    return float((x * y).sum() / y.sum())


class TestPostConvolutionKernelPosition:
    """chili PostConvNucs against the same system with both nuclei in the SLE
    (isotropic 1H coupling, where post-convolution is accurate)."""
    KW = dict(S=0.5, g=[2.0088, 2.0061, 2.0027], Nucs='14N,1H', A=[[16.0, 16.0, 95.0], [10.0, 10.0, 10.0]], tcorr=1e-9)

    def _pair(self, exp, lw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sys = SpinSystem(lw=lw, **self.KW)
            x, a = chili(sys, exp, ChiliOptions(LLMK=[6, 3, 2, 2], PostConvNucs=[2]))
            _, b = chili(sys, exp, ChiliOptions(LLMK=[6, 3, 2, 2]))
        return x.numpy(), a.numpy(), b.numpy()

    @pytest.mark.parametrize("n", [400, 401, 1024])
    def test_field_sweep_is_not_shifted(self, n):
        """Old code: +0.50 points for an even number of points (the default 1024)."""
        x, a, b = self._pair(Experiment(mwFreq=9.5, Range=[331, 346], nPoints=n, Harmonic=0), [0, 0.1])
        shift = (_first_moment(x, a) - _first_moment(x, b)) / (x[1] - x[0])
        assert abs(shift) < 0.05, shift

    @pytest.mark.parametrize("n, rng", [(1000, [9.3, 9.7]), (1000, [9.35, 9.75]), (1001, [9.35, 9.75])])
    def test_frequency_sweep_is_not_shifted(self, n, rng):
        """Old code: shifted by the distance of the resonance from the middle of
        mwRange (3.4 MHz for [9.3, 9.7], -45.5 MHz for [9.35, 9.75]).  What remains
        is the nearest-point binning of the kernel lines, at most half a point
        (0.2 MHz) each."""
        x, a, b = self._pair(Experiment(Field=338.5, mwRange=rng, nPoints=n, Harmonic=0), [0, 3.0])
        shift_MHz = (_first_moment(x, a) - _first_moment(x, b)) * 1e3
        assert abs(shift_MHz) < 0.3, shift_MHz
        assert np.abs(a - b).max() < 0.05 * b.max()


class TestDroppedInputsRaise:

    def test_chili_rejects_quadrupole_coupling(self):
        """chili has no quadrupole term; nonzero Sys.Q used to be ignored silently."""
        exp = Experiment(mwFreq=9.5, Range=[331, 346], nPoints=200, Harmonic=1)
        kw = dict(S=0.5, g=[2.0088, 2.0061, 2.0027], Nucs='14N', A=[16.0, 16.0, 95.0], lw=[0, 0.1], tcorr=1e-9)
        with pytest.raises(ValueError, match="quadrupole"):
            chili(SpinSystem(Q=[-1.0, -1.0, 2.0], **kw), exp, ChiliOptions(LLMK=[4, 0, 2, 2]))
        with pytest.raises(ValueError, match="quadrupole"):
            chili([SpinSystem(**kw), SpinSystem(Q=[-1.0, -1.0, 2.0], **kw)], exp, ChiliOptions(LLMK=[4, 0, 2, 2]))
        # zero or absent Q still runs, with the same result
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y0 = chili(SpinSystem(**kw), exp, ChiliOptions(LLMK=[4, 0, 2, 2]))[1]
            y1 = chili(SpinSystem(Q=[0.0, 0.0, 0.0], **kw), exp, ChiliOptions(LLMK=[4, 0, 2, 2]))[1]
        assert torch.equal(y0, y1)

    def _md_case(self):
        from torchspin.cardamom import MDInput
        _, R, _ = stochtraj_diffusion(1 / (6 * 3e-9), DiffusionPar(dt=1e-9, nSteps=60, nTraj=6, seed=1))
        sys = SpinSystem(S=0.5, g=[2.009, 2.006, 2.002], lw=[0, 0.1])
        exp = Experiment(mwFreq=9.5, Range=[332, 345], nPoints=200, Harmonic=1)
        par = CardamomPar(Model='MD-direct', dtSpin=1e-9, nSteps=60, nTraj=6, nOrients=4)
        return MDInput, R, sys, exp, par

    def test_cardamom_md_default_and_remove_global_false_run_unchanged(self):
        MDInput, R, sys, exp, par = self._md_case()
        y0 = cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9))[1]
        y1 = cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9, removeGlobal=False))[1]
        y2 = cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9, removeGlobal=False, FrameTrajwrtProt=R))[1]
        np.testing.assert_array_equal(y0, y1)
        np.testing.assert_array_equal(y0, y2)
        assert np.abs(y0).max() > 0

    def test_cardamom_md_frametrajwrtprot_is_not_silently_dropped(self):
        """EasySpin would simulate FrameTrajwrtProt (removeGlobal defaults to true);
        torchspin simulated FrameTraj without a message."""
        MDInput, R, sys, exp, par = self._md_case()
        with pytest.raises(ValueError, match="FrameTrajwrtProt"):
            cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9, FrameTrajwrtProt=R))

    def test_cardamom_md_diffglobal_is_not_silently_dropped(self):
        MDInput, R, sys, exp, par = self._md_case()
        with pytest.raises(ValueError, match="Sys.DiffGlobal"):
            cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9, DiffGlobal=1e8))

    def test_cardamom_md_taur_warns(self):
        MDInput, R, sys, exp, par = self._md_case()
        y0 = cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9))[1]
        with pytest.warns(UserWarning, match="tauR is not used"):
            y1 = cardamom(sys, exp, par, None, MDInput(FrameTraj=R, dt=1e-9, tauR=1e-9))[1]
        np.testing.assert_array_equal(y0, y1)

"""Pulse EPR fixes B174-B179 and B188 (spidyan, evolve, saffron).

Every test compares with a truth that does not come from the code under test:
explicit phase cycles and explicit per-point sequences (spidyan), brute-force
matrix exponentials in the nuclear subspace (saffron ESEEM), closed-form decay
and line-shape factors, and central finite differences (gradients).
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest
import scipy.linalg as la
import torch

from torchspin.constants import BMAGN, NMAGN, PLANCK
from torchspin.evolve import evolve
from torchspin.nucdata import nucgval
from torchspin.rotations import erot
from torchspin.saffron import PulseExperiment, SaffronOptions, saffron
from torchspin.spidyan import SpidyanOptions, spidyan
from torchspin.spinsystem import SpinSystem

F64 = torch.float64
# resonance field of g = 2.0023 at 9.5 GHz (mT)
B_RES = 9.5e9 * PLANCK / (2.0023 * BMAGN) * 1e3
P90 = {'tp': 0.01, 'Flip': np.pi / 2}
P180 = {'tp': 0.02, 'Flip': np.pi}


def _rel(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


# ---------------------------------------------------------------------------
# B174: PhaseCycle with relaxation
# ---------------------------------------------------------------------------

def _stimulated_echo(T, T1=5.0, T2=1.0, tau=0.1):
    """(PhaseCycle result, explicit four-step cycle) of a 3-pulse echo."""
    s = SpinSystem(S=[.5], g=[2.0033] * 3, T1=T1, T2=T2)
    k = dict(Field=B_RES, mwFreq=9.5, DetWindow=0)
    pc = np.array([[0, 1], [np.pi, -1]])

    def seq(a, b):
        return [dict(P90, Phase=a), tau, dict(P90), T, dict(P90, Phase=b), tau]

    cycled = np.ravel(spidyan(s, dict(k, Sequence=seq(0, 0), PhaseCycle={0: pc, 2: pc}))[1])[0]
    explicit = sum(
        (1 if a == 0 else -1) * (1 if b == 0 else -1)
        * np.ravel(spidyan(s, dict(k, Sequence=seq(a, b)))[1])[0]
        for a in (0, np.pi) for b in (0, np.pi)) / 4
    return cycled, explicit


@pytest.mark.parametrize('T', [0.5, 2.0, 5.0])
def test_b174_phasecycle_with_relaxation_matches_explicit_cycle(T):
    cycled, explicit = _stimulated_echo(T)
    assert abs(cycled - explicit) < 1e-9 * abs(explicit), (abs(cycled), abs(explicit))


def test_b174_stimulated_echo_decays_with_T1():
    """|V(T)| of the phase-cycled stimulated echo falls as exp(-T/T1)."""
    v1 = abs(_stimulated_echo(0.5)[0])
    v2 = abs(_stimulated_echo(5.0)[0])
    assert v2 / v1 == pytest.approx(math.exp(-4.5 / 5.0), rel=0.02), (v1, v2)


def test_b174_complex_weights_and_two_step_cycle():
    """One cycled pulse followed by relaxing evolution, weights (+1, -1)."""
    s = SpinSystem(S=[.5], g=[2.0033] * 3, T1=0.3, T2=0.3)

    def run(ph, pcyc=None):
        e = dict(Field=B_RES, mwFreq=9.5, DetWindow=0,
                 Sequence=[dict(P90, Phase=ph), .2, dict(P90), .05])
        if pcyc is not None:
            e['PhaseCycle'] = {0: pcyc}
        return np.ravel(spidyan(s, e)[1])[0]

    cycled = run(0, np.array([[0, 1], [np.pi, -1]]))
    explicit = (run(0) - run(np.pi)) / 2
    assert abs(cycled - explicit) < 1e-9 * max(abs(explicit), 1e-3), (cycled, explicit)


# ---------------------------------------------------------------------------
# B175: state leaks, full g, decremented delays
# ---------------------------------------------------------------------------

def test_b175_spidyan_does_not_modify_exp():
    s = SpinSystem(S=[.5], g=[2.0023] * 3, Nucs=['1H'], A=[[3., 3., 8.]], AFrame=[[0, .7, 0]])
    e = dict(Field=B_RES, mwFreq=9.5, Sequence='2pESEEM', tau=.1, dt=.01, nPoints=4)
    before = dict(e)
    spidyan(s, e)
    assert e == before                       # still the predefined name, no new keys
    e['tau'] = .3
    reused = spidyan(s, e)[1]
    fresh = spidyan(s, dict(Field=B_RES, mwFreq=9.5, Sequence='2pESEEM', tau=.3, dt=.01, nPoints=4))[1]
    assert _rel(reused, fresh) < 1e-12


def test_b175_spidyan_does_not_modify_opt():
    s = SpinSystem(S=[.5], g=[2.0023] * 3, T1=5., T2=1.)
    o = SpidyanOptions()
    e = dict(Field=B_RES, mwFreq=9.5, Sequence=[P90, .05], DetWindow=0)
    first = np.ravel(spidyan(s, e, o)[1])
    spidyan(s, {**e, 'DetOperator': ['z1']}, o)
    assert o.DetOperator is None and o.Relaxation is None
    again = np.ravel(spidyan(s, e, o)[1])
    assert np.allclose(again, first, rtol=0, atol=1e-14)
    # the S+ signal after a pi/2 pulse is transverse, the z1 one is not
    assert abs(again[0]) > 0.1


def _evolve_case(scheme, hermitian_det, seed=1):
    """(evolve arguments, brute-force signal) for a random 3-level problem."""
    rng = np.random.default_rng(seed)
    N = 3

    def herm():
        a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        return (a + a.conj().T) / 2

    H, Sig, det_h = herm(), herm(), herm()
    det_n = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    M1, M2 = la.expm(-1j * herm()), la.expm(-1j * herm())
    Det = det_h if hermitian_det else det_n
    n, dt, ny, dty = 5, .07, 4, .05

    def U(t):
        return la.expm(-2j * np.pi * H * t)

    def tr(P):
        return np.trace(Det @ P @ Sig @ P.conj().T)

    x, y = range(n), range(ny)
    truth = {
        (1,): lambda: [tr(U(k * dt)) for k in x],
        (1, 1): lambda: [tr(U(k * dt) @ M1 @ U(k * dt)) for k in x],
        (1, -1): lambda: [tr(U((n - k) * dt) @ M1 @ U(k * dt)) for k in x],
        (1, 2): lambda: [[tr(U(j * dty) @ M1 @ U(k * dt)) for j in y] for k in x],
        (1, 1, 2): lambda: [[tr(U(j * dty) @ M2 @ U(k * dt) @ M1 @ U(k * dt)) for j in y] for k in x],
        (1, -1, 2): lambda: [[tr(U(j * dty) @ M2 @ U((n - k) * dt) @ M1 @ U(k * dt)) for j in y] for k in x],
    }[tuple(scheme)]()
    two = max(abs(v) for v in scheme) == 2
    args = (Sig, Det, H, [n, ny] if two else n, [dt, dty] if two else dt, list(scheme))
    return args, [M1, M2][:len(scheme) - 1], np.array(truth)


@pytest.mark.parametrize('hermitian_det', [True, False], ids=['hermitian', 'general'])
@pytest.mark.parametrize('scheme', [[1], [1, 1], [1, -1], [1, 2], [1, 1, 2], [1, -1, 2]])
def test_b175_evolve_matches_explicit_propagation(scheme, hermitian_det):
    """Tr(Det P Sig P') with P built from matrix exponentials, every scheme.

    Before the fix only scheme [1] with a real symmetric detector was right:
    the detector was vectorized transposed (S+ detection returned the complex
    conjugate signal) and U*Mix*U was applied as U^2*Mix.
    """
    args, mix, truth = _evolve_case(scheme, hermitian_det)
    assert _rel(evolve(*args, list(mix)), truth) < 1e-12


def test_b175_evolve_does_not_modify_mix():
    args, mix, truth = _evolve_case([1, 1], True)
    keep = [m.copy() for m in mix]
    a = evolve(*args, mix)
    assert all(np.array_equal(m, k) for m, k in zip(mix, keep))
    b = evolve(*args, mix)                    # the same list again
    assert _rel(a, truth) < 1e-12
    assert _rel(b, truth) < 1e-12
    # two Hamiltonians (2D): the other branch that wrote into Mix
    H = args[2]
    args2, mix2, truth2 = _evolve_case([1, 2], True)
    args2 = args2[:2] + ([H, H],) + args2[3:]
    keep = [m.copy() for m in mix2]
    assert _rel(evolve(*args2, mix2), truth2) < 1e-12
    assert all(np.array_equal(m, k) for m, k in zip(mix2, keep))
    assert _rel(evolve(*args2, mix2), truth2) < 1e-12


def test_b175_evolve_fid_with_s_plus_detection():
    """rho = Sx under H = nu Sz: <S+>(t) = exp(+2 pi i nu t) / 2."""
    sx = np.array([[0, 1], [1, 0]]) / 2
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    sz = np.diag([.5, -.5])
    nu, dt, n = 3., .02, 16
    sig = evolve(sx, sx + 1j * sy, nu * sz, n, dt)
    # U Sx U' = Sx cos + Sy sin (angle 2 pi nu t); Tr(S+ .) = (cos + i sin)/2
    t = np.arange(n) * dt
    assert _rel(sig, .5 * np.exp(+2j * np.pi * nu * t)) < 1e-12


def test_b175_full_g_matrix_in_simulation_frame():
    """A full 3x3 g gives the same signal as its principal values and frame."""
    gp = torch.tensor([2.0023, 2.0030, 2.0040], dtype=F64)
    frame = torch.tensor([0.4, 0.9, -0.3], dtype=F64)
    R = erot(frame)
    g_full = R.T @ torch.diag(gp) @ R
    assert float((g_full - torch.diag(torch.diag(g_full))).abs().max()) > 1e-4

    def e():
        return dict(Field=B_RES, mwFreq=9.5, Sequence=[P90, .05], DetWindow=[0, .05], DetFreq=9.5)

    ref = spidyan(SpinSystem(S=[.5], g=gp.reshape(1, 3), gFrame=frame.reshape(1, 3)), e())[1]
    full = spidyan(SpinSystem(S=[.5], g=g_full), e())[1]
    assert _rel(full, ref) < 1e-9
    # and with a diagonal full matrix
    ref_d = spidyan(SpinSystem(S=[.5], g=gp.reshape(1, 3)), e())[1]
    full_d = spidyan(SpinSystem(S=[.5], g=torch.diag(gp)), e())[1]
    assert _rel(full_d, ref_d) < 1e-9


def _explicit_two_pulse(s, d1, d2):
    return np.ravel(spidyan(s, dict(Field=B_RES, mwFreq=9.5, DetWindow=0,
                                    Sequence=[P90, d1, P180, d2]))[1])[0]


def test_b175_spidyan_decremented_delay():
    s = SpinSystem(S=[.5], g=[2.0033] * 3)
    base = dict(Field=B_RES, mwFreq=9.5, DetWindow=0, nPoints=4, Sequence=[P90, .1, P180, .3])
    truth = [_explicit_two_pulse(s, .1 + .02 * k, .3 - .02 * k) for k in range(4)]
    got = np.ravel(spidyan(s, dict(base, Dim1=['d1,-d2', .02]))[1])
    assert _rel(got, truth) < 1e-9
    # the incremented control
    truth_inc = [_explicit_two_pulse(s, .1 + .02 * k, .3 + .02 * k) for k in range(4)]
    got_inc = np.ravel(spidyan(s, dict(base, Dim1=['d1,d2', .02]))[1])
    assert _rel(got_inc, truth_inc) < 1e-9
    assert _rel(got, truth_inc) > 0.1


@pytest.mark.parametrize('spec', ['d7', 'd1,x2', 'd1,-d9', 'q1', 'd0'])
def test_b175_spidyan_unknown_dim_token_raises(spec):
    s = SpinSystem(S=[.5], g=[2.0033] * 3)
    base = dict(Field=B_RES, mwFreq=9.5, DetWindow=0, nPoints=4, Sequence=[P90, .1, P180, .3])
    with pytest.raises(ValueError, match='Dim1'):
        spidyan(s, dict(base, Dim1=[spec, .02]))


def test_b175_thyme_decremented_delay():
    """saffron's Exp.Inc = [1, -1] with real pulses decrements the second delay."""
    s = SpinSystem(S=[.5], g=[2.0033] * 3)
    o = SaffronOptions(GridSize=2, SimulationMode='thyme')
    k = dict(Field=B_RES, mwFreq=9.5, Sequence='custom', Flip=[1, 2], t=[.1, .3],
             tp=[.01, .02], dt=.02, DetWindow=0)
    got = saffron(s, PulseExperiment(**k, Inc=[1, -1], nPoints=4), o)[1]
    truth = [np.ravel(saffron(s, PulseExperiment(**dict(k, t=[.1 + .02 * j, .3 - .02 * j])), o)[1])[0]
             for j in range(4)]
    assert _rel(got, truth) < 1e-9
    same_sign = saffron(s, PulseExperiment(**k, Inc=[1, 1], nPoints=4), o)[1]
    assert _rel(got, same_sign) > 0.1


# ---------------------------------------------------------------------------
# Brute-force two-pulse ESEEM of an S = 1/2 at one crystal orientation
# ---------------------------------------------------------------------------

def _spinops(I):
    m = np.arange(I, -I - 1, -1)
    n = len(m)
    Ip = np.zeros((n, n), complex)
    for k in range(n - 1):
        Ip[k, k + 1] = np.sqrt(I * (I + 1) - m[k + 1] * (m[k + 1] + 1))
    return (Ip + Ip.T) / 2, (Ip - Ip.T) / 2j, np.diag(m).astype(complex)


def _embed(ops, k, dims):
    out = np.eye(1, dtype=complex)
    for j, d in enumerate(dims):
        out = np.kron(out, ops if j == k else np.eye(d))
    return out


def _brute_2p(times, field, nuclei, nn=None):
    """V(t) = Re Tr[Ua' Ub' Ua Ub] / N for B along the molecular z axis, isotropic g.

    ``nuclei``: list of (isotope, A (3x3, MHz), gnscale, sigma (3x3)); ``nn``:
    {(i, j): J (3x3, MHz)}.  Matrix exponentials, no eigenvectors.
    """
    dims = [2] * len(nuclei)
    N = int(np.prod(dims))
    Hc = np.zeros((N, N), complex)
    Hhf = np.zeros((N, N), complex)
    ops = []
    for k, (iso, A, gns, sig) in enumerate(nuclei):
        I3 = [_embed(o, k, dims) for o in _spinops(.5)]
        ops.append(I3)
        nu_n = nucgval(iso) * gns * NMAGN * field * 1e-3 / PLANCK / 1e6       # MHz
        Hc = Hc - nu_n * sum(sig[2, c] * I3[c] for c in range(3))
        Hhf = Hhf + sum(A[2, c] * I3[c] for c in range(3))
    for (i, j), J in (nn or {}).items():
        Hc = Hc + sum(J[a, b] * ops[i][a] @ ops[j][b] for a in range(3) for b in range(3))
    out = []
    for t in times:
        Ua = la.expm(-2j * np.pi * (Hc + .5 * Hhf) * t)
        Ub = la.expm(-2j * np.pi * (Hc - .5 * Hhf) * t)
        out.append(np.trace(Ua.conj().T @ Ub.conj().T @ Ua @ Ub).real / N)
    return np.array(out)


A1 = np.array([[2., .5, .3], [.5, 3., 1.2], [.3, 1.2, 6.]])
A2 = np.array([[1., -.4, .8], [-.4, 2., .6], [.8, .6, -3.]])
EYE = np.eye(3)
CRYSTAL = dict(Field=350., Sequence='2pESEEM', dt=.02, nPoints=24, tau=.1,
               CrystalSymmetry='P1', MolFrame=[0, 0, 0])
TD = SaffronOptions(TimeDomain=True)


def _sim(sys, opt=TD, **kw):
    x, y, _ = saffron(sys, PulseExperiment(**{**CRYSTAL, **kw}), opt)
    return np.asarray(x), np.asarray(y) / (4 * np.pi)


def test_brute_force_reference_matches_plain_system():
    """The reference itself, on a case no fix touches."""
    x, y = _sim(SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2])))
    assert _rel(y.real, _brute_2p(x, 350., [('1H', A1, 1., EYE), ('1H', A2, 1., EYE)])) < 1e-10


# ---------------------------------------------------------------------------
# B176: inputs that saffron ignored
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('opt', [SaffronOptions(TimeDomain=True),
                                 SaffronOptions(TimeDomain=True, ProductRule=True),
                                 SaffronOptions(), SaffronOptions(ProductRule=True)],
                         ids=['td', 'td-product', 'binned', 'binned-product'])
def test_b176_equivalent_nuclei(opt):
    s_n = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=A1, n=[2])
    s_two = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A1]))
    x, y = _sim(s_n, opt)
    assert _rel(y, _sim(s_two, opt)[1]) < 1e-12
    truth = _brute_2p(x, 350., [('1H', A1, 1., EYE)]) ** 2
    tol = 1e-10 if opt.TimeDomain else 2e-3          # binned: frequencies moved to a grid
    assert _rel(y.real, truth) < tol


def test_b176_equivalent_nuclei_mixed_and_powder():
    """n = [2, 1] in a powder: the same numbers as three explicit nuclei."""
    e = dict(CrystalSymmetry=None, MolFrame=None)
    o = SaffronOptions(TimeDomain=True, GridSize=7)
    y = _sim(SpinSystem(S=[.5], g=[2, 2.1, 2.2], Nucs=['1H', '13C'], A=[[2, 3, 6.], [1, 1, 4.]], n=[2, 1]), o, **e)[1]
    ref = _sim(SpinSystem(S=[.5], g=[2, 2.1, 2.2], Nucs=['1H', '1H', '13C'],
                          A=[[2, 3, 6.], [2, 3, 6.], [1, 1, 4.]]), o, **e)[1]
    assert _rel(y, ref) < 1e-12


def test_b176_equivalent_nuclei_mims_endor():
    e = dict(Sequence='MimsENDOR', tau=.12, Range=[10, 20], nPoints=400, dt=None)
    o = SaffronOptions(GridSize=5, EndorMethod=1)
    mk = lambda **k: SpinSystem(S=[.5], g=[2, 2, 2], A=[3., 3., 5.] if 'n' in k else [[3., 3., 5.]] * 2,
                                lwEndor=.2, **k)
    y_n = saffron(mk(Nucs=['1H'], n=[2]), PulseExperiment(**{**CRYSTAL, **e}), o)[1]
    y_2 = saffron(mk(Nucs=['1H', '1H']), PulseExperiment(**{**CRYSTAL, **e}), o)[1]
    assert np.abs(y_2).max() > 0
    assert _rel(y_n, y_2) < 1e-12


def test_b176_gnscale():
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2]), gnscale=[.5, 1.3])
    x, y = _sim(s)
    assert _rel(y.real, _brute_2p(x, 350., [('1H', A1, .5, EYE), ('1H', A2, 1.3, EYE)])) < 1e-10
    yp = _sim(s, SaffronOptions(TimeDomain=True, ProductRule=True))[1]
    assert _rel(yp, y) < 1e-10


def test_b176_sigma():
    """torchspin's sigma multiplies the nuclear Zeeman term (1 = no shielding)."""
    sig = np.diag([.7, .9, 1.4])
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=A1, sigma=[[.7, .9, 1.4]])
    x, y = _sim(s)
    assert _rel(y.real, _brute_2p(x, 350., [('1H', A1, 1., sig)])) < 1e-10
    # with a frame: sigma is no longer diagonal in the molecular frame
    frame = [.3, .8, -.5]
    R = erot(torch.tensor(frame, dtype=F64)).numpy()
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=A1, sigma=[[.7, .9, 1.4]], sigmaFrame=[frame])
    y = _sim(s)[1]
    truth = _brute_2p(x, 350., [('1H', A1, 1., R.T @ sig @ R)])
    assert _rel(y.real, truth) < 1e-10
    assert _rel(_sim(s, SaffronOptions(TimeDomain=True, ProductRule=True))[1], y) < 1e-10


def test_b176_nuclear_nuclear_coupling():
    Jp = np.array([1.5, -.8, 2.5])
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2]), nn=[Jp.tolist()])
    x, y = _sim(s)
    truth = _brute_2p(x, 350., [('1H', A1, 1., EYE), ('1H', A2, 1., EYE)], nn={(0, 1): np.diag(Jp)})
    assert _rel(y.real, truth) < 1e-10
    no_nn = _brute_2p(x, 350., [('1H', A1, 1., EYE), ('1H', A2, 1., EYE)])
    assert _rel(no_nn, truth) > 1e-3                 # the coupling matters here
    frame = [.3, .8, -.5]
    R = erot(torch.tensor(frame, dtype=F64)).numpy()
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2]), nn=[Jp.tolist()],
                   nnFrame=[frame])
    truth = _brute_2p(x, 350., [('1H', A1, 1., EYE), ('1H', A2, 1., EYE)], nn={(0, 1): R.T @ np.diag(Jp) @ R})
    assert _rel(_sim(s)[1].real, truth) < 1e-10


def test_b176_nuclear_nuclear_coupling_three_nuclei_pair_order():
    """Pairs are (1,2), (1,3), (2,3), as in ham_nn."""
    A3 = np.diag([1., 2., 5.])
    J = [np.diag(v) for v in ([1.5, -.8, 2.5], [0., 0., 0.], [-.6, .9, 1.1])]
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H', '1H'], A=np.vstack([A1, A2, A3]),
                   nn=[np.diag(j).tolist() for j in J])
    x, y = _sim(s)
    truth = _brute_2p(x, 350., [('1H', A1, 1., EYE), ('1H', A2, 1., EYE), ('1H', A3, 1., EYE)],
                      nn={(0, 1): J[0], (0, 2): J[1], (1, 2): J[2]})
    assert _rel(y.real, truth) < 1e-10


def test_b176_nn_rejected_where_it_cannot_be_honored():
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2]), nn=[[1.5, -.8, 2.5]])
    with pytest.raises(ValueError, match='nn'):
        saffron(s, PulseExperiment(**CRYSTAL), SaffronOptions(ProductRule=True))
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H', '1H'], A=np.vstack([A1, A2]), nn=[[1.5, -.8, 2.5]],
                   n=[2, 1])
    with pytest.raises(ValueError, match='nn'):
        saffron(s, PulseExperiment(**CRYSTAL), TD)


ONE = dict(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[2., 2., 6.]])
POWDER = dict(Field=350., dt=.02, nPoints=32, tau=.1)


def _ratio(seq, relax, opt=None, **kw):
    opt = opt or SaffronOptions(GridSize=9, TimeDomain=True)
    e = PulseExperiment(Sequence=seq, **{**POWDER, **kw})
    x, y, _ = saffron(SpinSystem(**ONE, **relax), e, opt)
    y0 = saffron(SpinSystem(**ONE), e, opt)[1]
    return x, np.asarray(y) / np.asarray(y0)


def test_b176_relaxation_4pESEEM():
    """tau periods decay with T2; the two incremented periods (length t) with T1."""
    t, r = _ratio('4pESEEM', dict(T1=1., T2=.5), T=.1)
    assert np.allclose(r, math.exp(-2 * .1 / .5) * np.exp(-2 * t / 1.), rtol=1e-12)
    t, r = _ratio('4pESEEM', dict(T2=.5), T=.1)
    assert np.allclose(r, math.exp(-2 * .1 / .5), rtol=1e-12)
    t, r = _ratio('4pESEEM', dict(T1=1.), T=.1, opt=SaffronOptions(GridSize=9))
    assert np.allclose(r, np.exp(-2 * t / 1.), rtol=1e-12)


def test_b176_relaxation_T2_alone_3pESEEM_and_HYSCORE():
    t, r = _ratio('3pESEEM', dict(T2=.5), T=.05)
    assert np.allclose(r, math.exp(-2 * .1 / .5), rtol=1e-12)
    t, r = _ratio('HYSCORE', dict(T2=.5), nPoints=8)
    assert np.allclose(r, math.exp(-2 * .1 / .5), rtol=1e-12)
    # unchanged: both given
    t, r = _ratio('3pESEEM', dict(T1=1., T2=.5), T=.05)
    assert np.allclose(r, math.exp(-2 * .1 / .5) * np.exp(-t / 1.), rtol=1e-12)
    t, r = _ratio('2pESEEM', dict(T2=.5))
    assert np.allclose(r, np.exp(-2 * t / .5), rtol=1e-12)


def test_b176_relaxation_custom_sequence_raises():
    c = dict(Sequence='custom', Flip=[1, 2], Inc=[1, 1], t=[.1, .1], **POWDER)
    saffron(SpinSystem(**ONE), PulseExperiment(**c), SaffronOptions(GridSize=5))
    for relax in (dict(T1=1.), dict(T2=.5), dict(T1=1., T2=.5)):
        with pytest.raises(NotImplementedError, match='T1'):
            saffron(SpinSystem(**ONE, **relax), PulseExperiment(**c), SaffronOptions(GridSize=5))


def test_b176_relaxation_mims_endor_warns():
    e = PulseExperiment(Field=350., Sequence='MimsENDOR', tau=.12, Range=[10, 20], nPoints=200)
    s = SpinSystem(**ONE, lwEndor=.2, T2=.5)
    with pytest.warns(UserWarning, match='T1'):
        saffron(s, e, SaffronOptions(GridSize=5))


def test_b176_real_pulse_engines_reject_equivalent_nuclei():
    s = SpinSystem(S=[.5], g=[2.0023] * 3, Nucs=['1H'], A=[[3., 3., 8.]], n=[2])
    with pytest.raises(ValueError, match=r'Sys\.n'):
        spidyan(s, dict(Field=B_RES, mwFreq=9.5, Sequence=[P90, .05], DetWindow=0))
    with pytest.raises(ValueError, match=r'Sys\.n'):
        saffron(s, PulseExperiment(Field=B_RES, mwFreq=9.5, Sequence=[dict(P90), .05], DetWindow=0),
                SaffronOptions(GridSize=2, SimulationMode='thyme'))


# ---------------------------------------------------------------------------
# B177: component weights
# ---------------------------------------------------------------------------

def test_b177_component_weight_zero():
    a = SpinSystem(**ONE)
    z = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[5., 5., 9.]], weight=0.0)
    e = PulseExperiment(Sequence='2pESEEM', **POWDER)
    o = SaffronOptions(GridSize=9)
    ya, info_a = saffron(a, e, o)[1:]
    yz = saffron(z, e, o)[1]
    y, info = saffron([a, z], e, o)[1:]
    assert _rel(y, ya) < 1e-14
    assert _rel(info['fd'], info_a['fd']) < 1e-14
    # and a general pair of weights
    y = saffron([dataclasses.replace(a, weight=.25), dataclasses.replace(z, weight=3.)], e, o)[1]
    assert _rel(y, .25 * ya + 3. * yz) < 1e-14
    sep = saffron([a, z], e, dataclasses.replace(o, separate='components'))[1]
    assert np.abs(sep[1]).max() == 0.0


# ---------------------------------------------------------------------------
# B178: Mims ENDOR line width, EndorMethod = 1
# ---------------------------------------------------------------------------

def _fwhm(x, y):
    i = int(np.argmax(y))
    h = y[i] / 2
    l = i
    while y[l] > h:
        l -= 1
    r = i
    while y[r] > h:
        r += 1
    return (np.interp(h, [y[r], y[r - 1]], [x[r], x[r - 1]])
            - np.interp(h, [y[l], y[l + 1]], [x[l], x[l + 1]]))


MIMS = dict(Field=350., Sequence='MimsENDOR', tau=.12, Range=[12, 18], nPoints=6001)


@pytest.mark.parametrize('nucs, opt', [
    (1, dict(EndorMethod=0)), (1, dict(EndorMethod=1)),
    (2, dict(EndorMethod=1)), (2, dict()), (2, dict(EndorMethod=0, ProductRule=True)),
], ids=['1H-method0', '1H-method1', '2x1H-method1', '2x1H-default', '2x1H-method0-product'])
def test_b178_mims_endor_linewidth_is_lwEndor(nucs, opt):
    """Sys.lwEndor is the FWHM of the ENDOR line, whatever the method."""
    A = [[3.] * 3, [.6] * 3][:nucs]
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'] * nucs, A=A, lwEndor=.1)
    x, y, _ = saffron(s, PulseExperiment(**MIMS), SaffronOptions(GridSize=5, **opt))
    k = x > 15.6                                   # the isolated line at nu_I + A/2
    assert _fwhm(x[k], y[k]) == pytest.approx(.1, rel=2e-3)


def test_b178_mims_endor_methods_agree_for_one_nucleus():
    """One I = 1/2 nucleus has one transition per manifold, and the selective
    rf pi pulse of method 1 swaps its two populations as method 0 does: the
    two spectra are the same, area included."""
    s = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[3.] * 3], lwEndor=.1)
    x, y0, _ = saffron(s, PulseExperiment(**MIMS), SaffronOptions(GridSize=5, EndorMethod=0))
    y1 = saffron(s, PulseExperiment(**MIMS), SaffronOptions(GridSize=5, EndorMethod=1))[1]
    assert np.trapezoid(y1, x) == pytest.approx(np.trapezoid(y0, x), rel=1e-9)
    assert _rel(y1, y0) < 1e-9


# ---------------------------------------------------------------------------
# B179: gradients against central differences
# ---------------------------------------------------------------------------

def _grad_check(make, p0, exp, opt, h=1e-5, exact_opt=None):
    """(autograd, central differences of the exact time-domain signal)."""
    def loss(p, o):
        y = torch.as_tensor(saffron(make(p), exp, o)[1])
        w = torch.linspace(.3, 1., y.numel(), dtype=F64).reshape(y.shape)
        return (w * y.real).sum()

    p = torch.tensor(p0, dtype=F64, requires_grad=True)
    L = loss(p, opt)
    assert L.requires_grad, 'the signal is not on the autograd graph'
    ad = torch.autograd.grad(L, p)[0].numpy()
    exact_opt = exact_opt or dataclasses.replace(opt, TimeDomain=True)
    fd = []
    for i in range(len(p0)):
        a = torch.tensor(p0, dtype=F64)
        b = a.clone()
        a[i] += h
        b[i] -= h
        fd.append(float((loss(a, exact_opt) - loss(b, exact_opt)) / (2 * h)))
    return ad, np.array(fd)


def _assert_grad(ad, fd, rtol=1e-5):
    assert np.all(np.isfinite(ad)), ad
    assert np.linalg.norm(fd) > 1e-6, fd
    assert np.linalg.norm(ad - fd) < rtol * np.linalg.norm(fd), (ad, fd)


G3 = [2., 2.1, 2.2]
E2 = PulseExperiment(Sequence='2pESEEM', **POWDER)
OG = SaffronOptions(GridSize=9, GridSymmetry='Ci')


@pytest.mark.parametrize('opt', [SaffronOptions(GridSize=9, GridSymmetry='Ci', ProductRule=True),
                                 SaffronOptions(GridSize=9, GridSymmetry='Ci')],
                         ids=['product-rule', 'default'])
def test_b179_gradient_at_default_time_domain_option(opt):
    """With tensors that require grad saffron evolves in the time domain,
    with or without the product rule."""
    mk = lambda p: SpinSystem(S=[.5], g=[G3], Nucs=['1H'], A=p.reshape(1, 3))
    _assert_grad(*_grad_check(mk, [2., 3., 6.], E2, opt))


def test_b179_gradient_product_rule_crystal():
    e = PulseExperiment(Field=350., CrystalSymmetry='P1', MolFrame=[.3, .8, 0], dt=.02, tau=.1, nPoints=64)
    mk = lambda p: SpinSystem(S=[.5], g=[G3], Nucs=['1H', '13C'], A=torch.cat([p, p.flip(0)]).reshape(2, 3))
    _assert_grad(*_grad_check(mk, [2., 3., 6.], e, SaffronOptions(ProductRule=True)))


@pytest.mark.parametrize('orisel', [False, True], ids=['all', 'orisel'])
def test_b179_gradient_zero_field_splitting(orisel):
    """S = 1: dL/dD includes the transition weights."""
    e = dataclasses.replace(E2, mwFreq=9.8, ExciteWidth=500.) if orisel else E2
    mk = lambda p: SpinSystem(S=[1.], g=[2., 2., 2.], D=p.reshape(1, 3), Nucs=['1H'], A=[[2., 2., 6.]])
    _assert_grad(*_grad_check(mk, [-300., -500., 800.], e, OG, h=1e-3), rtol=1e-4)


def test_b179_gradient_S1_hyperfine_still_right():
    mk = lambda p: SpinSystem(S=[1.], g=[2., 2., 2.], D=[-300., -500., 800.], Nucs=['1H'], A=p.reshape(1, 3))
    _assert_grad(*_grad_check(mk, [2., 3., 6.], E2, OG))


@pytest.mark.parametrize('product', [False, True], ids=['batched', 'loop'])
def test_b179_gradient_hstrain_alone(product):
    e = dataclasses.replace(E2, mwFreq=10.3, ExciteWidth=300.)
    mk = lambda p: SpinSystem(S=[.5], g=[G3], HStrain=p, Nucs=['1H'], A=[[2., 2., 6.]])
    _assert_grad(*_grad_check(mk, [100., 200., 300.], e, dataclasses.replace(OG, ProductRule=product), h=1e-3))


@pytest.mark.parametrize('seq, p0, kw', [
    ('2pESEEM', [1.2], {}),
    ('3pESEEM', [.9, 1.2], dict(T=.05)),
    ('4pESEEM', [.9, 1.2], dict(T=.05)),
    ('HYSCORE', [.9, 1.2], dict(nPoints=6)),
])
def test_b179_gradient_relaxation_times_alone(seq, p0, kw):
    e = PulseExperiment(Sequence=seq, **{**POWDER, **kw})

    def mk(p):
        relax = dict(T2=p[0]) if len(p0) == 1 else dict(T1=p[0], T2=p[1])
        return SpinSystem(S=[.5], g=[G3], Nucs=['1H'], A=[[2., 2., 6.]], **relax)

    _assert_grad(*_grad_check(mk, p0, e, OG))


def test_b179_gradient_two_identical_nuclei_is_finite_and_right():
    """Degenerate nuclear levels: eigh's own backward returns NaN."""
    mk = lambda p: SpinSystem(S=[.5], g=[2., 2., 2.], Nucs=['1H', '1H'], A=p.reshape(2, 3))
    _assert_grad(*_grad_check(mk, [2., 2., 6., 2., 2., 6.], E2, OG))
    # S > 1/2 goes through the per-orientation loop
    mk = lambda p: SpinSystem(S=[1.], g=[2., 2., 2.], D=[-300., -500., 800.], Nucs=['1H', '1H'],
                              A=p.reshape(2, 3))
    _assert_grad(*_grad_check(mk, [2., 2., 6., 2., 2., 6.], E2, OG))


def test_b179_gradient_component_weight():
    def mk(p):
        return [SpinSystem(S=[.5], g=[G3], Nucs=['1H'], A=[[2., 2., 6.]], weight=p[0]),
                SpinSystem(S=[.5], g=[G3], Nucs=['1H'], A=[[1., 4., 5.]], weight=p[1])]

    _assert_grad(*_grad_check(mk, [1.5, .5], E2, OG))


def test_b179_gradient_gnscale():
    mk = lambda p: SpinSystem(S=[.5], g=[G3], Nucs=['1H'], A=[[2., 2., 6.]], gnscale=p)
    _assert_grad(*_grad_check(mk, [.8], E2, OG))


# ---------------------------------------------------------------------------
# B188: Exp.ExciteWidth is a FWHM
# ---------------------------------------------------------------------------

NU0 = 2 * BMAGN * .35 / PLANCK / 1e9          # GHz, g = 2 at 350 mT


def _excite_ratio(offset, width, S=.5, hstrain=None, opt=None):
    """Signal with the microwave frequency ``offset`` MHz off resonance, over on resonance."""
    kw = dict(HStrain=hstrain) if hstrain is not None else {}
    s = SpinSystem(S=[S], g=[2., 2., 2.], Nucs=['1H'], A=[[1., 1., 1.]], **kw)
    opt = opt or SaffronOptions(GridSize=3, TimeDomain=True, OriThreshold=0.)

    def f(off):
        e = PulseExperiment(Field=350., mwFreq=NU0 + off * 1e-3, ExciteWidth=width, nPoints=2, tau=.1, dt=.02)
        return abs(saffron(s, e, opt)[1][0])

    return f(offset) / f(0.)


SITES = [(.5, SaffronOptions(GridSize=3, TimeDomain=True, OriThreshold=0.)),
         (.5, SaffronOptions(GridSize=3, TimeDomain=True, OriThreshold=0., ProductRule=True)),
         (1., SaffronOptions(GridSize=3, TimeDomain=True, OriThreshold=0.))]
SITE_IDS = ['S=1/2 batched', 'S=1/2 loop', 'S=1']


@pytest.mark.parametrize('S, opt', SITES, ids=SITE_IDS)
def test_b188_excitewidth_is_fwhm(S, opt):
    assert _excite_ratio(50., 100., S=S, opt=opt) == pytest.approx(.5, rel=1e-6)
    assert _excite_ratio(100., 100., S=S, opt=opt) == pytest.approx(1 / 16, rel=1e-6)
    assert _excite_ratio(-30., 100., S=S, opt=opt) == pytest.approx(2. ** (-4 * .3 ** 2), rel=1e-6)


@pytest.mark.parametrize('S, opt', SITES, ids=SITE_IDS)
def test_b188_hstrain_adds_in_quadrature_as_fwhm(S, opt):
    """HStrain (FWHM) and ExciteWidth (FWHM) add in quadrature at all three sites."""
    r = _excite_ratio(50., 60., S=S, hstrain=[80., 80., 80.], opt=opt)
    assert r == pytest.approx(.5, rel=1e-6)                       # sqrt(60^2 + 80^2) = 100
    r = _excite_ratio(70., 60., S=S, hstrain=[80., 80., 80.], opt=opt)
    assert r == pytest.approx(2. ** (-4 * .7 ** 2), rel=1e-6)


def test_b188_same_profile_as_orisel():
    """saffron's excitation weight is the Gaussian factor of orisel's."""
    from torchspin import Experiment, orisel
    from torchspin.orisel import OriselOptions
    s = SpinSystem(S=[.5], g=[2., 2., 2.], HStrain=[40., 40., 40.])
    w = {}
    for off in (0., 35.):
        e = Experiment(Field=350., mwFreq=NU0 + off * 1e-3, ExciteWidth=75.)
        w[off] = float(torch.as_tensor(orisel(s, e, OriselOptions(GridSize=4))[0]).sum())
    r = _excite_ratio(35., 75., hstrain=[40., 40., 40.])
    assert r == pytest.approx(w[35.] / w[0.], rel=1e-6)


def test_b188_warns_when_selection_leaves_nothing():
    s = SpinSystem(S=[.5], g=[2., 2., 2.], Nucs=['1H'], A=[[1., 1., 1.]])
    e = PulseExperiment(Field=350., mwFreq=NU0 + .5, ExciteWidth=100., nPoints=4, tau=.1, dt=.02)
    with pytest.warns(UserWarning, match='orientation selection left nothing'):
        y = saffron(s, e, SaffronOptions(GridSize=3))[1]
    assert np.abs(y).max() == 0.0
    s1 = SpinSystem(S=[1.], g=[2., 2., 2.], Nucs=['1H'], A=[[1., 1., 1.]])
    with pytest.warns(UserWarning, match='orientation selection left nothing'):
        saffron(s1, e, SaffronOptions(GridSize=3))


def test_b188_easyspin_width_convention_conversion():
    """EasySpin's saffron uses exp(-(dnu / W)^2): W_easyspin = FWHM / (2 sqrt(ln 2))."""
    c = 2 * math.sqrt(math.log(2))
    for off in (20., 60., 110.):
        assert _excite_ratio(off, 100. * c) == pytest.approx(math.exp(-(off / 100.) ** 2), rel=1e-6)


# ---------------------------------------------------------------------------
# P19 (reviewer 3, minor): no nuclei, custom sequence with the product rule,
# odd-length frequency axis
# ---------------------------------------------------------------------------

_P19_OPTS = [dict(), dict(TimeDomain=True), dict(ProductRule=True), dict(ProductRule=True, TimeDomain=True)]
_P19_IDS = ['binned', 'td', 'binned-product', 'td-product']
_P19_SEQS = [('2pESEEM', {}), ('3pESEEM', dict(T=.05)), ('4pESEEM', dict(T=.05)), ('HYSCORE', dict(nPoints=4)),
             ('custom', dict(Flip=[1, 2], Inc=[1, 1], t=[.1, .1], tau=0.))]


@pytest.mark.parametrize('opt', _P19_OPTS, ids=_P19_IDS)
@pytest.mark.parametrize('seq, kw', _P19_SEQS, ids=[s for s, _ in _P19_SEQS])
def test_p19_no_nuclei_gives_the_unmodulated_echo(seq, kw, opt):
    """Without nuclei nothing modulates the echo: 1 per orientation, 4 pi for a
    powder, which is also the limit of a vanishing hyperfine coupling."""
    e = PulseExperiment(Sequence=seq, **{**dict(Field=350., dt=.02, nPoints=8, tau=.1), **kw})
    o = SaffronOptions(GridSize=5, **opt)
    y = np.asarray(saffron(SpinSystem(S=[.5], g=[2, 2, 2]), e, o)[1])
    assert np.allclose(y, 4 * np.pi, rtol=1e-12, atol=0), y.ravel()[:2]
    weak = np.asarray(saffron(SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[1e-7] * 3]), e, o)[1])
    assert np.allclose(weak, 4 * np.pi, rtol=1e-9, atol=0)


def test_p19_no_nuclei_high_spin_and_endor():
    e = PulseExperiment(Sequence='2pESEEM', Field=350., dt=.02, nPoints=8, tau=.1)
    o = SaffronOptions(GridSize=5, TimeDomain=True)
    y = np.asarray(saffron(SpinSystem(S=[1.], g=[2, 2, 2], D=[[100, 0]]), e, o)[1])
    weak = np.asarray(saffron(SpinSystem(S=[1.], g=[2, 2, 2], D=[[100, 0]], Nucs=['1H'], A=[[1e-7] * 3]), e, o)[1])
    assert np.abs(weak).min() > 1.
    assert _rel(y, weak) < 1e-9
    # Mims ENDOR without nuclei has no lines
    e = PulseExperiment(Sequence='MimsENDOR', Field=350., tau=.1, Range=[10, 20], nPoints=50)
    x, spc, _ = saffron(SpinSystem(S=[.5], g=[2, 2, 2], lwEndor=.1), e, SaffronOptions(GridSize=5))
    assert spc.shape == (50,) and np.abs(spc).max() == 0.


_P19_TWO = dict(S=[.5], g=[2, 2.1, 2.2], Nucs=['1H', '13C'], A=[[2, 3, 6.], [1, 1, 4.]])


@pytest.mark.parametrize('custom', [
    dict(Flip=[1, 2], Inc=[1, 1], t=[.1, .1], dt=.02, nPoints=16),
    dict(Flip=[1, 1, 2, 1], Inc=[0, 1, 2, 0], t=[.08, 0, 0, .08], dt=[.02, .02], nPoints=[6, 6]),
], ids=['two-pulse', 'hyscore-like'])
def test_p19_custom_sequence_with_product_rule(custom):
    """Without nucleus-nucleus couplings the product rule is exact for every
    pathway: the same signal as the full nuclear space."""
    e = PulseExperiment(Sequence='custom', Field=350., **custom)
    s = SpinSystem(**_P19_TWO)
    full = saffron(s, e, SaffronOptions(GridSize=7, TimeDomain=True))[1]
    prod = saffron(s, e, SaffronOptions(GridSize=7, TimeDomain=True, ProductRule=True))[1]
    assert _rel(prod, full) < 1e-12
    binned = saffron(s, e, SaffronOptions(GridSize=7, ProductRule=True))[1]      # frequencies on a grid
    assert _rel(binned, full) < 2e-2
    # one nucleus and S > 1/2 as well
    s1 = SpinSystem(S=[1.], g=[2, 2, 2], D=[[100, 0]], Nucs=['1H', '13C'], A=[[2, 3, 6.], [1, 1, 4.]])
    full = saffron(s1, e, SaffronOptions(GridSize=5, TimeDomain=True))[1]
    prod = saffron(s1, e, SaffronOptions(GridSize=5, TimeDomain=True, ProductRule=True))[1]
    assert _rel(prod, full) < 1e-12


@pytest.mark.parametrize('n, zff', [(65, 1), (33, 3), (64, 1), (65, 2), (32, 3)])
def test_p19_frequency_axis_is_the_fft_axis(n, zff):
    one = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[2, 2, 6.]])
    dt = .02
    info = saffron(one, PulseExperiment(Sequence='2pESEEM', Field=350., dt=dt, nPoints=n, tau=.1),
                   SaffronOptions(GridSize=5, ZeroFillFactor=zff))[2]
    N = n * zff
    f = np.asarray(info['f'])
    assert f.shape == (N,) == np.asarray(info['fd']).shape
    ref = np.fft.fftshift(np.fft.fftfreq(N, dt))            # also EasySpin fdaxis: (k - fix(N/2))/(N dt)
    assert np.abs(f - ref).max() < 1e-9 / (N * dt)          # old, odd N: half a bin, 0.5 / (N dt)
    assert f[N // 2] == 0.0
    if N % 2 == 0:                                           # even axes are unchanged, bit for bit
        assert np.array_equal(f, np.linspace(-0.5 / dt, 0.5 / dt, N, endpoint=False))


def test_p19_frequency_axis_2d_odd():
    one = SpinSystem(S=[.5], g=[2, 2, 2], Nucs=['1H'], A=[[2, 2, 6.]])
    info = saffron(one, PulseExperiment(Sequence='HYSCORE', Field=350., dt=[.02, .03], nPoints=[9, 8], tau=.1),
                   SaffronOptions(GridSize=3, ZeroFillFactor=1))[2]
    assert np.allclose(info['f1'], np.fft.fftshift(np.fft.fftfreq(9, .02)), rtol=0, atol=1e-12)
    assert np.allclose(info['f2'], np.fft.fftshift(np.fft.fftfreq(8, .03)), rtol=0, atol=1e-12)

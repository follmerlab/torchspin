"""57Fe Mossbauer spectra against closed-form results, and their gradients."""
import math

import numpy as np
import pytest
import torch

from torchspin import (Experiment, FitOptions, MossbauerExperiment, MossbauerOptions, Options, SpinSystem, erot,
                       esfit, isotopologues, kg2mhz, mossbauer, nucspinadd, nucspinrmv, pepper, sphgrid)
from torchspin.constants import NMAGN, PLANCK
from torchspin.spinops import sop
from torchspin.mossbauer import _G_RATIO, _MMS_TO_MHZ, _sum_lines, _voigt

F = torch.float64
GG = 0.1809


def _peaks(v, y, frac=0.02):
    v, y = v.numpy(), y.numpy()
    i = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > frac * y.max())) + 1
    return v[i], y[i]


def _iron(**kw):
    base = dict(S=2.5, g=2.0, D=[36e3, 5e3], Nucs='57Fe', A=[[-28.0, -29.0, -31.0]], IsomerShift=0.45,
                QuadSplit=-1.1, EFGeta=0.3, lwMoss=[0.0, 0.35])
    return SpinSystem(**{**base, **kw})


# --- line positions and intensities ----------------------------------------

@pytest.mark.parametrize('method', ['full', 'decoupled'])
@pytest.mark.parametrize('mode,ratio', [('perpendicular', [3, 4, 1, 1, 4, 3]), ('parallel', [3, 1, 1, 3])])
def test_diamagnetic_sextet(method, mode, ratio):
    B = 33000.0
    sys = SpinSystem(S=0, g=2.0, Nucs='57Fe', IsomerShift=0.1, lwMoss=[0, 0.04])
    v, y = mossbauer(sys, MossbauerExperiment(Range=[-7, 7], nPoints=7001, Field=B, Temperature=4.2, Mode=mode),
                     MossbauerOptions(Method=method, GridSize=4))
    z = GG * NMAGN / PLANCK * 1e-9 * B / _MMS_TO_MHZ                       # ground-state splitting, mm/s
    # E = -g B m: transitions m_g -> m_e with |dm| <= 1 (dm = 0 not seen along the field)
    lines = sorted(0.1 + z * (mg - _G_RATIO * me) for mg in (-.5, .5) for me in (-1.5, -.5, .5, 1.5)
                   if abs(me - mg) <= 1 and (mode == 'perpendicular' or me != mg))
    pos, height = _peaks(v, y)
    assert np.allclose(pos, lines, atol=0.0021)
    assert np.allclose(height / height.sum() * sum(ratio), ratio, atol=0.05)


def test_known_field_splitting():
    """The outer lines at 33 T are 10.6 mm/s apart (alpha-iron calibration)."""
    sys = SpinSystem(S=0, g=2.0, Nucs='57Fe', lwMoss=[0, 0.05])
    v, y = mossbauer(sys, MossbauerExperiment(Range=[-7, 7], nPoints=7001, Field=33000.0, Temperature=300.0))
    pos, _ = _peaks(v, y)
    assert abs((pos[-1] - pos[0]) - 10.6) < 0.1


@pytest.mark.parametrize('eta', [0.0, 0.6, 1.0])
@pytest.mark.parametrize('dEQ', [1.5, -1.5])
def test_quadrupole_doublet(dEQ, eta):
    """The full splitting is |QuadSplit| for every eta, and a powder has two equal lines."""
    sys = SpinSystem(S=0, g=2.0, Nucs='57Fe', IsomerShift=0.3, QuadSplit=dEQ, EFGeta=eta, lwMoss=[0, 0.05])
    v, y = mossbauer(sys, MossbauerExperiment(Range=[-2, 2], nPoints=4001, Temperature=77.0))
    pos, height = _peaks(v, y)
    assert np.allclose(pos, [0.3 - 0.75, 0.3 + 0.75], atol=0.0021)
    assert abs(height[0] / height[1] - 1) < 0.01


@pytest.mark.parametrize('dEQ', [0.4, -0.4])
def test_sign_of_quadrupole_splitting(dEQ):
    """In a strong field along Vzz the outer lines (m_e = +-3/2) shift by +dEQ/2."""
    B = 33000.0
    shift = []
    for q in (0.0, dEQ):
        # one crystal direction, so the energies are exact
        from torchspin.mossbauer import _decoupled, _hyperfine, _nuclear_operators, _quadrupole
        sys = SpinSystem(S=0, g=2.0, Nucs='57Fe', QuadSplit=q, lwMoss=[0, 0.1])
        site = {'A': _hyperfine(sys, 0), 'HQ': _quadrupole(sys, 0, _nuclear_operators()[1]),
                'gB': GG * NMAGN / PLANCK * 1e-9 * B}
        el = torch.zeros(1, 1, 1, dtype=torch.complex128), torch.zeros(1, 3, 1, 1, dtype=torch.complex128)
        pos, amp = _decoupled(site, el, torch.tensor([[0.0, 0.0, 1.0]], dtype=F), torch.ones(1, dtype=F),
                              MossbauerExperiment(Temperature=4.2), MossbauerOptions())
        p = pos[amp > 1e-9] / _MMS_TO_MHZ
        shift.append(float(p.max() + p.min()) / 2)
    assert shift[1] - shift[0] == pytest.approx(dEQ / 2, abs=1e-9)


def test_zero_field_isotropic_hyperfine():
    """S = 1/2 with isotropic A in zero field: levels A/2 [F(F+1) - S(S+1) - I(I+1)]."""
    A = 60.0
    sys = SpinSystem(S=0.5, g=2.0, Nucs='57Fe', A=A, lwMoss=[0, 0.05])
    v, y = mossbauer(sys, MossbauerExperiment(Range=[-9, 9], nPoints=9001, Temperature=4.2))
    ground = {f: A / 2 * (f * (f + 1) - 1.5) for f in (0, 1)}
    excited = {f: A * _G_RATIO / 2 * (f * (f + 1) - 4.5) for f in (1, 2)}
    lines = sorted((excited[e] - ground[g]) / _MMS_TO_MHZ for g in ground for e in excited if (g, e) != (0, 2))
    pos, height = _peaks(v, y)
    assert np.allclose(pos, lines, atol=0.0021)
    # The nuclear M1 operator is a vector and leaves S alone: areas 6j (0,1):(1,1):(1,2) = 2:1:5
    area = dict(zip(np.round(pos, 3), height / height.sum() * 8))
    want = {(0, 1): 2, (1, 1): 1, (1, 2): 5}
    for (g, e), w in want.items():
        x = (excited[e] - ground[g]) / _MMS_TO_MHZ
        assert area[min(area, key=lambda k: abs(k - x))] == pytest.approx(w, abs=0.06)


# --- methods, relaxation, areas --------------------------------------------

def test_methods_agree_in_a_strong_field_and_auto_picks():
    sys = _iron()
    for B, same in ((7000.0, True), (0.1, False)):
        exp = MossbauerExperiment(Range=[-10, 10], nPoints=300, Field=B, Temperature=4.2)
        full, dec, auto = (mossbauer(sys, exp, MossbauerOptions(Method=m, GridSize=6))[1]
                           for m in ('full', 'decoupled', 'auto'))
        dev = float((full - dec).abs().max() / full.max())
        assert (dev < 0.01) == same
        assert float((full - auto).abs().max() / full.max()) < 1e-3


def test_auto_is_close_to_full_at_every_field():
    sys = SpinSystem(S=0.5, g=[2.5, 2.2, 1.9], Nucs='57Fe', A=[[-48.0, -14.0, 34.0]], IsomerShift=0.25,
                     QuadSplit=2.2, EFGeta=0.2, lwMoss=[0, 0.3])
    for B in (0.0, 1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 500.0, 2000.0):
        exp = MossbauerExperiment(Range=[-8, 8], nPoints=300, Field=B, Temperature=4.2)
        full, auto = (mossbauer(sys, exp, MossbauerOptions(Method=m, GridSize=8))[1] for m in ('full', 'auto'))
        assert float((full - auto).abs().max() / full.max()) < 0.005, B


def test_fast_relaxation_limits():
    """Fast relaxation collapses to the doublet when the thermal spin vanishes, and equals slow
    relaxation when one level is populated."""
    exp = dict(Range=[-10, 10], nPoints=300)
    doublet = mossbauer(_iron(A=None), MossbauerExperiment(**exp, Temperature=4.2))[1]
    fast = mossbauer(_iron(), MossbauerExperiment(**exp, Temperature=4.2, Relaxation='fast'))[1]
    assert torch.allclose(fast, doublet, atol=1e-9)
    cold = [mossbauer(_iron(), MossbauerExperiment(**exp, Field=7000.0, Temperature=0.2, Relaxation=r),
                      MossbauerOptions(Method='decoupled'))[1] for r in ('slow', 'fast')]
    assert torch.allclose(cold[0], cold[1], atol=1e-5)


def test_area_modes_and_weights():
    exp = lambda **k: MossbauerExperiment(Range=[-400, 400], nPoints=40001, Field=500.0, Temperature=4.2, **k)
    opt = MossbauerOptions(GridSize=4)
    v, perp = mossbauer(_iron(), exp(), opt)
    par = mossbauer(_iron(), exp(Mode='parallel'), opt)[1]
    assert float(torch.trapezoid(perp, v)) == pytest.approx(1.0, abs=2e-3)
    assert float(torch.trapezoid(par, v)) == pytest.approx(1.0, abs=2e-3)
    assert torch.allclose(mossbauer(_iron(), exp(Mode='difference'), opt)[1], perp - par, atol=1e-6)
    two = mossbauer([_iron(weight=0.25), _iron(MossWeight=0.5)], exp(), opt)[1]
    assert torch.allclose(two, 0.75 * perp, atol=1e-9)


def test_exchange_coupled_pair_has_two_sites():
    """Two antiferromagnetically coupled irons with a singlet ground state: two doublets."""
    sys = SpinSystem(S=[2.5, 2.5], g=[2.0, 2.0], ee=3e6, Nucs=['57Fe', '57Fe'],
                     A=[[-29.0] * 3 + [0.0] * 3, [0.0] * 3 + [-29.0] * 3], IsomerShift=[0.4, 0.6],
                     QuadSplit=[1.0, 2.0], lwMoss=[0, 0.05], MossWeight=[1.0, 0.5])
    v, y = mossbauer(sys, MossbauerExperiment(Range=[-2, 2], nPoints=4001, Temperature=4.2), MossbauerOptions(GridSize=4))
    pos, height = _peaks(v, y, 0.2)
    assert np.allclose(pos, [-0.4, -0.1, 0.9, 1.6], atol=0.003)
    assert height[0] / height[1] == pytest.approx(0.5, abs=0.05)


def test_common_rotation_leaves_the_powder_spectrum():
    """D, A and EFG tensors rotated together (given through their frames) give the same powder."""
    from torchspin import eulang
    exp = MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=3000.0, Temperature=4.2)
    opt = MossbauerOptions(GridSize=48)          # the two spectra converge to each other with the grid
    R = erot([0.4, 0.9, -0.3])
    frames = {'DFrame': [0.2, 0.5, 0.1], 'AFrame': [-0.7, 0.3, 0.0], 'EFGFrame': [0.1, 1.1, 0.6]}
    turned = {k: [np.asarray(eulang(erot(a) @ R)).tolist()] for k, a in frames.items()}
    a = mossbauer(_iron(**{k: [f] for k, f in frames.items()}, lwMoss=[0, .6]), exp, opt)[1]
    b = mossbauer(_iron(**turned, lwMoss=[0, .6]), exp, opt)[1]
    assert float((a - b).abs().max() / a.max()) < 1e-3
    c = mossbauer(_iron(lwMoss=[0, .6]), exp, opt)[1]
    assert float((a - c).abs().max() / a.max()) > 0.02              # the frames do matter


def test_voigt_matches_scipy():
    from scipy.special import voigt_profile
    x = torch.linspace(-15, 15, 401, dtype=F)
    for g, l in ((0.3, 0.2), (0.01, 0.3), (0.5, 0.0), (0.0, 0.3), (1.0, 1e-3)):
        y = _voigt(x, torch.tensor([g, l], dtype=F)).numpy()
        ref = voigt_profile(x.numpy(), g / math.sqrt(8 * math.log(2)), l / 2)
        assert np.abs(y - ref).max() < 1e-10 * ref.max()


@pytest.mark.parametrize('lw', [[0.0, 0.3], [0.2, 0.1], [0.25, 0.0]])
@pytest.mark.parametrize('even', [True, False])
def test_collected_lines_equal_lines_drawn_one_by_one(lw, even):
    """Values and gradients in position, area and width, with lines inside, at the edges of and
    outside the velocity range."""
    g = torch.Generator().manual_seed(0)
    v = torch.linspace(-4, 4, 257, dtype=F)
    if not even:
        v = v + 0.01 * torch.sin(v)
    x = torch.rand(3000, dtype=F, generator=g) * 12 - 6
    x[::3] = x[::3] * torch.logspace(0, 4, 1000, dtype=F)       # some far outside
    x.requires_grad_()
    a = torch.rand(3000, dtype=F, generator=g).requires_grad_()
    w = torch.tensor(lw, dtype=F, requires_grad=True)
    u = torch.randn(257, dtype=F, generator=g)
    res = []
    for direct in (10, 10 ** 6):
        y, = _sum_lines(v, x, a[:, None], w, 0.0, direct=direct)
        res.append((y.detach(), *torch.autograd.grad(y @ u, (x, a, w))))
    for one, ref, tol in zip(*res, (1e-8, 1e-5, 1e-7, 1e-6)):
        assert float((one - ref).abs().max()) < tol * float(ref.abs().max())


# --- gradients --------------------------------------------------------------

@pytest.mark.parametrize('field,opt,relax', [(3000.0, {}, 'slow'), (50.0, {'Method': 'full'}, 'slow'),
                                             (0.0, {'Method': 'full'}, 'slow'), (3000.0, {}, 'fast')])
def test_gradients(field, opt, relax):
    exp = MossbauerExperiment(Range=[-9, 9], nPoints=60, Field=field, Temperature=4.2, Relaxation=relax)
    o = MossbauerOptions(GridSize=3, IntensityCutoff=0.0, PopulationCutoff=0.0, **opt)
    p0 = torch.tensor([2.05, 1.98, 2.0, 36.0, 5.0, -28., -29., -31., .45, -1.1, .3, .2, .35, .9,
                       .3, .5, .2, .1, .7, .4], dtype=F)

    def f(p):
        sys = SpinSystem(S=2.5, g=p[None, 0:3], D=1e3 * p[None, 3:5], Nucs='57Fe', A=p[None, 5:8],
                         IsomerShift=p[8:9], QuadSplit=p[9:10], EFGeta=p[10:11], lwMoss=p[None, 11:13],
                         MossWeight=p[13:14], AFrame=p[None, 14:17], EFGFrame=p[None, 17:20])
        return mossbauer(sys, exp, o)[1]
    J = torch.autograd.functional.jacobian(f, p0)
    top = float(J.norm(dim=0).max())
    for i in range(p0.numel()):
        e = torch.zeros_like(p0)
        e[i] = 3e-4            # smaller steps are dominated by round-off (D: 2e-5 at 1e-5)
        fd = (f(p0 + e) - f(p0 - e)) / 6e-4
        assert float((J[:, i] - fd).norm()) < 1e-5 * float(fd.norm()) + 1e-8 * top, i


def test_esfit_uses_exact_derivatives():
    exp = MossbauerExperiment(Range=[-5, 5], nPoints=200, Field=50.0, Temperature=77.0)
    true = SpinSystem(S=0, g=2.0, Nucs='57Fe', IsomerShift=0.40, QuadSplit=1.50, lwMoss=[0, 0.30])
    y = mossbauer(true, exp)[1].numpy()
    start = SpinSystem(S=0, g=2.0, Nucs='57Fe', IsomerShift=0.50, QuadSplit=1.30, lwMoss=[0, 0.40])
    r = esfit(y, mossbauer, {'Sys': start, 'Exp': exp},
              vary={'Sys': {'IsomerShift': [0.3], 'QuadSplit': [0.5], 'lwMoss': [[0, 0.2]]}})
    assert r.algorithm == 'lm'
    assert np.allclose(r.pfit, [0.40, 1.50, 0.30], atol=1e-5)


def test_joint_epr_and_mossbauer_fit():
    """One spin system, one EPR and two Mossbauer spectra, exact derivatives throughout."""
    epr = Experiment(mwFreq=9.5, Range=[240, 400], nPoints=300)
    eo = Options(GridSize=[15, 4], GridSymmetry='D2h')
    moss = [MossbauerExperiment(Range=[-8, 8], nPoints=150, Field=B, Temperature=4.2) for B in (50.0, 7000.0)]
    mo = MossbauerOptions(Method='decoupled', GridSize=6)
    calls = []

    def spectra(p):
        p = torch.as_tensor(p, dtype=F)
        calls.append(p.requires_grad)
        sys = SpinSystem(S=0.5, g=p[None, :3], Nucs='57Fe', A=p[None, 3:6], lw=[1.0, 0.0], IsomerShift=p[6:7],
                         QuadSplit=p[7:8], EFGeta=0.3, lwMoss=[0, 0.3])
        return [pepper(sys, epr, eo)[1]] + [mossbauer(sys, m, mo)[1] for m in moss]
    true = np.array([2.45, 2.20, 1.93, -52.0, -17.0, 30.0, 0.25, 2.1])
    data = [np.asarray(torch.as_tensor(y)) for y in spectra(true)]
    start = true + np.array([-.01, .01, .01, 6, -5, 6, .05, -.2])
    r = esfit(data, spectra, start, vary=np.array([.05, .05, .05, 15, 15, 15, .3, .6]),
              options=FitOptions(weights=[1 / np.abs(d).max() for d in data]))
    assert any(calls) and r.algorithm == 'lm'
    assert np.allclose(r.pfit, true, rtol=1e-3)


# --- spin system fields -----------------------------------------------------

def test_fields_follow_the_nuclei():
    sys = SpinSystem(S=0.5, Nucs=['14N', '57Fe'], A=[[40.0] * 3, [20.0] * 3], IsomerShift=[0, .5], lwMoss=[0, .3])
    assert sys.lwMoss.shape == (2, 2)
    assert nucspinrmv(sys, 0).IsomerShift.tolist() == [0.5]
    assert nucspinrmv(sys, [0, 1]).lwMoss is None
    more = nucspinadd(sys, '1H', 5.0)
    assert more.IsomerShift.tolist() == [0, .5, 0] and more.lwMoss.shape == (3, 2)
    with pytest.raises(ValueError, match='IsomerShift'):
        SpinSystem(S=0.5, Nucs=['14N', '57Fe'], IsomerShift=[1, 2, 3])


def test_epr_ignores_the_mossbauer_fields():
    kw = dict(S=0.5, g=[2.1, 2.05, 2.0], Nucs='Fe,14N', A=[[20.0] * 3, [40.0] * 3], lw=1.0)
    exp = Experiment(mwFreq=9.5, Range=[300, 350], nPoints=300)
    a = pepper(SpinSystem(**kw), exp)[1]
    b = pepper(SpinSystem(**kw, IsomerShift=0.4, QuadSplit=1.0, lwMoss=[0, .3]), exp)[1]
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert len(isotopologues(SpinSystem(**kw, lwMoss=[0, .3]))) > 1


@pytest.mark.parametrize('sys,exp,opt,match', [
    (dict(Nucs='Fe'), {}, {}, "'57Fe' instead"),
    (dict(lwMoss=None), {}, {}, 'lwMoss'),
    (dict(lwMoss=[0, 0]), {}, {}, 'lwMoss'),
    ({}, dict(Temperature=None), {}, 'Temperature'),
    ({}, dict(Mode='sideways'), {}, 'Mode'),
    ({}, dict(Range=None), {}, 'Range or Velocity'),
    ({}, dict(Relaxation='fast'), dict(Method='full'), 'slow relaxation'),
])
def test_errors(sys, exp, opt, match):
    e = {**dict(Range=[-5, 5], Temperature=4.2), **exp}
    with pytest.raises(ValueError, match=match):
        mossbauer(_iron(**sys), MossbauerExperiment(**e), MossbauerOptions(**opt))


def test_kg2mhz():
    assert kg2mhz(10.0) == pytest.approx(GG * NMAGN / PLANCK * 1e-6)      # 10 kG = 1 T


# --- coupled pairs, several experiments --------------------------------------

def _pair(J, **kw):
    cm = 29979.2458
    return SpinSystem(**{**dict(S=[1.5, 1.0], g=[2.0, 2.05], D=[[1.2 * cm, 0.2 * cm], [-2.0 * cm, -0.3 * cm]], ee=J * cm,
                                Nucs='57Fe,57Fe', A=[[-40.0] * 3 + [0.0] * 3, [0.0] * 3 + [30.0, 25.0, 20.0]],
                                IsomerShift=[0.46, 0.9], QuadSplit=[1.15, 2.2], EFGFrame=[[0, 0.3, 0], [0.2, 0.5, 0]],
                                lwMoss=[0, 0.3]), **kw})


@pytest.mark.parametrize('J', [30.0, -15.0, 0.5])
def test_auto_equals_full_for_coupled_pairs(J):
    for B, T in ((0.0, 4.2), (20.0, 4.2), (50.0, 100.0), (7000.0, 4.2)):
        exp = MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=B, Temperature=T)
        full, auto = (mossbauer(_pair(J), exp, MossbauerOptions(Method=m, GridSize=4))[1] for m in ('full', 'auto'))
        assert float((full - auto).abs().max() / full.max()) < 0.003, (B, T)


def test_list_of_experiments_equals_single_ones():
    exps = [MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=50.0, Temperature=4.2),
            MossbauerExperiment(Range=[-8, 8], nPoints=150, Field=50.0, Temperature=80.0, Mode='parallel', Shift=0.1),
            MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=3000.0, Temperature=4.2),
            MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=50.0, Temperature=80.0, Relaxation='fast'),
            MossbauerExperiment(Range=[-10, 10], nPoints=200, Field=50.0, Temperature=30.0, Shift=-0.2)]
    opt = MossbauerOptions(GridSize=5)
    v, y = mossbauer([_pair(5.0), _iron(S=0, A=None, D=None)], exps, opt)
    for e, vi, yi in zip(exps, v, y):
        v1, y1 = mossbauer([_pair(5.0), _iron(S=0, A=None, D=None)], e, opt)
        assert torch.equal(vi, v1)
        assert float((yi - y1).abs().max() / y1.max()) < 1e-4


def test_shift_moves_the_spectrum():
    v = torch.linspace(-6, 6, 241, dtype=F)
    a = mossbauer(_iron(), MossbauerExperiment(Velocity=v, Field=50.0, Temperature=4.2, Shift=0.3))[1]
    b = mossbauer(_iron(), MossbauerExperiment(Velocity=v - 0.3, Field=50.0, Temperature=4.2))[1]
    assert float((a - b).abs().max() / b.max()) < 1e-6


def test_derivatives_by_parts_equal_plain_backward():
    """Inside jacobian() the orientations are differentiated part by part."""
    from torchspin._jacobian import jacobian
    exps = [MossbauerExperiment(Range=[-10, 10], nPoints=100, Field=B, Temperature=T, Shift=0.0)
            for B in (50.0, 3000.0) for T in (4.2, 60.0)]
    opt = MossbauerOptions(GridSize=16)           # more than one part for this system

    def f(p):
        z = p[0] * 0
        return torch.cat(mossbauer(_pair(1.0, ee=p[:1] * 1e6, A=torch.stack([
            torch.stack([p[1], p[1], p[2], z, z, z]), torch.stack([z, z, z, p[3], p[3], p[3]])]), IsomerShift=p[4:6]),
            exps, opt)[1])
    p = torch.tensor([0.6, -40.0, -35.0, 25.0, 0.4, 0.9], dtype=F)
    y, J = jacobian(f, p)
    q = p.clone().requires_grad_()
    g = torch.randn(len(y), dtype=F, generator=torch.Generator().manual_seed(0))
    back, = torch.autograd.grad(f(q) @ g, q)
    assert torch.allclose(J.T @ g, back, rtol=1e-8)


def test_esfit_takes_a_list_of_experiments():
    true = _iron(D=[30e3, 3e3], A=-28.0)
    exps = [MossbauerExperiment(Range=[-10, 10], nPoints=150, Field=B, Temperature=4.2) for B in (50.0, 5000.0)]
    opt = MossbauerOptions(GridSize=6)
    data = [y.numpy() for y in mossbauer(true, exps, opt)[1]]

    def model(p):
        p = torch.as_tensor(p, dtype=F)
        return mossbauer(_iron(D=[30e3, 3e3], A=p[:1].expand(3)[None], IsomerShift=p[1:2]), exps, opt)[1]
    t = [float(true.A[0, 0]), float(true.IsomerShift[0])]
    res = esfit(data, model, np.array([t[0] + 3, t[1] + 0.1]), vary=np.array([6.0, 0.3]))
    assert res.pfit == pytest.approx(t, abs=1e-3)


def test_doppler_shift_matches_the_debye_integral():
    from scipy import constants as sc
    from scipy.integrate import quad
    from torchspin import doppler_shift
    for T, theta in ((4.2, 200.0), (77.0, 150.0), (300.0, 250.0)):
        integral = quad(lambda x: x ** 3 / np.expm1(x) if x else 0.0, 0, theta / T)[0]
        ref = -9 * sc.k * theta / (16 * 57 * sc.u * sc.c) * (1 + 8 * (T / theta) ** 4 * integral) * 1e3
        assert float(doppler_shift(T, theta)) == pytest.approx(ref, rel=1e-6)


# --- relaxation at a finite rate ---------------------------------------------

def _q(a, b):
    return float((a - b).abs().max() / b.max())


@pytest.mark.parametrize('field', [0.5, 50.0, 7000.0])
@pytest.mark.parametrize('make', [_iron, lambda: _pair(5.0)])
def test_relaxation_rate_limits(make, field):
    e = dict(Range=[-10, 10], nPoints=121, Field=field, Temperature=10.0)
    opt = MossbauerOptions(GridSize=4)
    slow, fast, none, high = (mossbauer(make(), MossbauerExperiment(**e, Relaxation=r), opt)[1]
                              for r in ('slow', 'fast', 0.0, 1e14))
    assert _q(none, slow) < 1e-3
    assert _q(high, fast) < 0.01


def test_relaxation_equals_the_full_liouville_matrix():
    """One orientation and every rate: the resolvent of the whole Liouville space (electrons x both
    nuclear states), built here without any block or eigenvector."""
    from torchspin.ham import ham
    from torchspin.mossbauer import _hyperfine, _nuclear_operators, _quadrupole
    from torchspin.constants import BOLTZMANN
    B, T, lw = 40.0, 5.0, 0.3
    s = SpinSystem(S=0.5, g=[2.5, 2.2, 1.9], Nucs='57Fe', A=[[-48.0, -14.0, 34.0]], IsomerShift=0.0, QuadSplit=1.0,
                   EFGeta=0.3, EFGFrame=[[0.3, 0.6, 0.2]], lwMoss=[0, lw])
    C = torch.complex128
    H0, *mu = ham(nucspinrmv(s, [0]))
    Ig, Ie, M = _nuclear_operators()
    from torchspin.spinops import sop
    Se = [sop([0.5], [[1, c]]).to(C) for c in (1, 2, 3)]
    A = _hyperfine(s, 0)[0]
    gB = float(s.gn[0]) * NMAGN / PLANCK * 1e-9 * B
    v = torch.linspace(-6, 6, 25, dtype=F)
    n, w = sphgrid('Ci', 3)[3].T.to(F), sphgrid('Ci', 3)[2]
    w = (w / w.sum()).to(F)
    for rate in (0.1, 3.0, 40.0):                               # mm/s
        y = torch.zeros_like(v)
        for ni, wi in zip(n, w):
            He = H0 - B * sum(x * m for x, m in zip(ni, mu))
            rho = torch.linalg.matrix_exp(-1e6 * PLANCK / (BOLTZMANN * T) * He)
            rho = rho / torch.trace(rho)

            def total(I, scale):
                q = torch.eye(I.shape[-1], dtype=C)
                return (torch.kron(He, q) + scale * sum(A[k, l] * torch.kron(Se[l], I[k]) for k in range(3) for l in range(3))
                        - scale * gB * sum(ni[k] * torch.kron(torch.eye(2, dtype=C), I[k]) for k in range(3)))
            Hg = total(Ig, 1.0)
            Hx = total(Ie, _G_RATIO) + torch.kron(torch.eye(2, dtype=C), _quadrupole(s, 0, Ie))
            # coherence matrix X (8 x 4), row-major vector; dX/dt = -i (Hx X - X Hg) - rate (X - rho x Tr_e X)
            L = (torch.kron(Hx, torch.eye(4, dtype=C)) - torch.kron(torch.eye(8, dtype=C), Hg.T.contiguous())) / _MMS_TO_MHZ
            back = torch.zeros(32, 32, dtype=C)
            for col in range(32):
                X = torch.zeros(32, dtype=C)
                X[col] = 1
                nuc = torch.einsum('aeag->eg', X.reshape(2, 4, 2, 2))
                back[:, col] = torch.einsum('ab,eg->aebg', rho, nuc).reshape(-1)
            start = torch.stack([torch.einsum('ab,eg->aebg', rho, m).reshape(-1) for m in M], 1)
            stop = torch.stack([torch.einsum('ab,eg->aebg', torch.eye(2, dtype=C), m).reshape(-1) for m in M], 1)
            R = 0.5 * (torch.eye(3, dtype=F) + torch.outer(ni, ni))
            for k, x in enumerate(v):
                res = torch.linalg.solve((lw / 2 + rate + 1j * x) * torch.eye(32, dtype=C) - 1j * L - rate * back, start)
                y[k] += wi * torch.einsum('cd,xc,xd->', R.to(C), stop.conj(), res).real * 3 / (8 * math.pi)
        exp = MossbauerExperiment(Velocity=v, Field=B, Temperature=T, Relaxation=rate * 2e6 * math.pi * _MMS_TO_MHZ)
        assert _q(mossbauer(s, exp, MossbauerOptions(GridSize=3))[1], y) < 0.01, rate


def test_relaxation_rate_gradient_and_gaussian_width():
    e = dict(Range=[-8, 8], nPoints=81, Field=3000.0, Temperature=20.0)
    opt = MossbauerOptions(GridSize=4)

    def f(p):
        return mossbauer(_iron(A=p[1:2].expand(3)[None]), MossbauerExperiment(**e, Relaxation=10 ** p[0]), opt)[1]
    p = torch.tensor([8.5, -29.0], dtype=F)
    J = torch.autograd.functional.jacobian(f, p)
    for i in range(2):
        d = torch.zeros(2, dtype=F)
        d[i] = 1e-4
        assert float(((f(p + d) - f(p - d)) / 2e-4 - J[:, i]).norm()) < 1e-3 * float(J[:, i].norm())
    a, b = (mossbauer(_iron(lwMoss=[0.2, 0.2]), MossbauerExperiment(**e, Relaxation=r), opt)[1] for r in ('slow', 0.0))
    assert _q(b, a) < 3e-3


# ---------------------------------------------------------------------------
# Relaxation that depends on the electron level
# ---------------------------------------------------------------------------
def _phonon_case(field=1000.0, T=4.2, velocity=np.linspace(-12, 12, 200), **kw):
    s = SpinSystem(S=2.5, g=2.0, D=[[4.5 * 29979.2458, 0.1 * 29979.2458]], Nucs='57Fe',
                   A=kg2mhz(torch.tensor([[-202.0, -212.0, -190.0]])), IsomerShift=[0.42], QuadSplit=[0.75], lwMoss=[[0.0, 0.35]])
    return mossbauer(s, MossbauerExperiment(Velocity=velocity, Field=field, Temperature=T, **kw),
                     MossbauerOptions(GridSize=6, GridSymmetry='D2h'))[1]


@pytest.mark.parametrize('field', [20.0, 1000.0])
@pytest.mark.parametrize('rate', [0.0, 2e7, 1e9])
def test_without_phonons_the_full_equation_gives_the_other_solution(rate, field):
    one = _phonon_case(field=field, Relaxation=rate)
    assert (one - _phonon_case(field=field, Relaxation=rate, PhononRate=0.0)).abs().max() < 2e-3 * one.max()


def test_phonon_rate_limits_and_area():
    slow, fast = _phonon_case(), _phonon_case(T=60.0, Relaxation='fast')
    assert (_phonon_case(PhononRate=1e-3) - slow).abs().max() < 1e-3 * slow.max()
    assert (_phonon_case(T=60.0, PhononRate=1e12) - fast).abs().max() < 1e-3 * fast.max()
    v = np.linspace(-400, 400, 8001)
    for c in (1e4, 1e6):
        assert abs(float(torch.trapezoid(_phonon_case(T=20.0, velocity=v, PhononRate=c), torch.tensor(v))) - 1) < 2e-3


def test_phonon_rates_keep_equilibrium_and_follow_the_gap():
    import sys
    from torchspin.constants import BOLTZMANN, PLANCK
    S = torch.stack([torch.as_tensor(sop([1.0], [[1, c]])) for c in (1, 2, 3)]).to(torch.complex128)[None]
    gap, T = 6.0, 5.0
    E = torch.tensor([[0.0, gap * 29979.2458, gap * 29979.2458]], dtype=torch.float64)
    J = sys.modules['torchspin.mossbauer']._jumps(E, torch.eye(3, dtype=torch.complex128)[None], S, T)[0]
    rate = J.abs().pow(2).sum(0)                                                # [to, from]
    Q = [(S[0, i] @ S[0, j] + S[0, j] @ S[0, i]) / 2 for i in range(3) for j in range(3)]
    m2 = float(sum(abs(q[0, 1]) ** 2 for q in Q))
    x = gap * 29979.2458e6 * PLANCK / (BOLTZMANN * T)
    assert float(rate[1, 0]) == pytest.approx(m2 * gap ** 3 / (math.exp(x) - 1), rel=1e-9)
    assert float(rate[0, 1]) == pytest.approx(m2 * gap ** 3 / (1 - math.exp(-x)), rel=1e-9)
    assert float(rate[1, 2]) == 0.0


def test_phonon_rate_gradient_and_errors():
    x = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    w = torch.cos(torch.linspace(-12, 12, 200, dtype=torch.float64))

    def f(z):
        return (_phonon_case(PhononRate=10 ** z) * w).sum()
    f(x).backward()
    with torch.no_grad():
        assert float(x.grad) == pytest.approx(float(f(x + 1e-4) - f(x - 1e-4)) / 2e-4, rel=1e-6)
    with pytest.raises(ValueError, match='negative'):
        _phonon_case(PhononRate=-1.0)
    with pytest.raises(ValueError, match='fast'):
        _phonon_case(PhononRate=1.0, Relaxation='fast')


def test_relaxation_through_empty_levels():
    """Orbach process: the excited doublets are empty at 11 K, but the electrons relax through them."""
    s = SpinSystem(S=2.5, g=2.0, D=[[50 * 29979.2458, 8.5 * 29979.2458]], Nucs='57Fe', A=[[-30.0] * 3], lwMoss=[[0, 0.3]])
    e = dict(Range=[-10, 10], nPoints=200, Field=50.0, Temperature=11.0, PhononRate=1e7)
    slow, default, every = (mossbauer(s, MossbauerExperiment(**{**e, **k}), MossbauerOptions(GridSize=6, GridSymmetry='D2h', PopulationCutoff=c))[1]
                            for k, c in ((dict(PhononRate=None), 1e-6), ({}, 1e-6), ({}, 1e-14)))
    assert (every - slow).abs().max() > 0.2 * slow.max()
    assert (every - default).abs().max() < 0.01 * slow.max()


@pytest.mark.parametrize('kw', [dict(Relaxation=1e3), dict(PhononRate=1e-3)])
@pytest.mark.parametrize('lw', [[0.3, 0.1], [0.3, 0.03]])
def test_gaussian_width_with_a_rate(lw, kw):
    e = dict(Range=[-10, 10], nPoints=200, Field=50.0, Temperature=4.2)
    a, b = (mossbauer(_iron(lwMoss=lw), MossbauerExperiment(**e, **k), MossbauerOptions(GridSize=4))[1] for k in ({}, kw))
    assert (a - b).abs().max() < 3e-3 * a.max()


@pytest.mark.parametrize('kw', [{}, dict(Relaxation=2e6), dict(PhononRate=0.5)])
def test_gradient_that_lifts_a_degeneracy(kw):
    w = torch.cos(torch.linspace(-9, 9, 200, dtype=F))

    def f(E):
        s = SpinSystem(S=2, g=2.0, D=torch.stack([torch.tensor(9e4, dtype=F), E])[None], Nucs='57Fe',
                       A=[[-20.0, -21.0, -28.0]], IsomerShift=0.4, QuadSplit=1.0, lwMoss=[0, 0.3])
        return (w * mossbauer(s, MossbauerExperiment(Range=[-9, 9], nPoints=200, Field=0.0, Temperature=20.0, **kw),
                              MossbauerOptions(IntensityCutoff=0.0, PopulationCutoff=0.0))[1]).sum()
    E = torch.zeros((), dtype=F, requires_grad=True)
    f(E).backward()
    with torch.no_grad():
        d = float(f(E + 0.5) - f(E - 0.5))
    assert abs(d) > 1e-6 and float(E.grad) == pytest.approx(d, rel=0.02)


def test_inputs_that_cannot_work_say_so():
    e = dict(Range=[-5, 5], nPoints=20, Temperature=4.2)
    for bad in (dict(Field=math.nan), dict(Relaxation=math.inf), dict(Range=None, Velocity=[0.0, math.nan]), dict(nPoints=0)):
        with pytest.raises(ValueError, match='finite|nPoints'):
            mossbauer(_iron(), MossbauerExperiment(**{**e, **bad}))
    with pytest.raises(NotImplementedError, match='Temperature'):
        mossbauer(_iron(), MossbauerExperiment(**{**e, 'Temperature': torch.tensor(4.2, requires_grad=True)}))
    with pytest.raises(ValueError, match='Lorentzian'):
        mossbauer(_iron(lwMoss=[1.0, 1e-3]), MossbauerExperiment(**e, Relaxation=0.0))
    with pytest.warns(UserWarning, match='S = 1/2'):
        mossbauer(SpinSystem(S=0.5, g=2.0, Nucs='57Fe', A=-28.0, lwMoss=[0, 0.3]), MossbauerExperiment(**e, PhononRate=1.0))
    rate = torch.zeros((), dtype=F, requires_grad=True)
    mossbauer(_iron(), MossbauerExperiment(**e, PhononRate=rate), MossbauerOptions(GridSize=4))[1][5].backward()
    assert bool(torch.isfinite(rate.grad))

"""chili on the autograd graph: exact derivatives of slow-motion spectra."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from torchspin import ChiliOptions, Experiment, FitOptions, SpinSystem, chili, esfit
from torchspin._jacobian import jacobian
from torchspin.chili_sle import krylov_derivatives

D = torch.float64
EXP = Experiment(mwFreq=9.5, Range=[332, 344], nPoints=256)
SMALL = dict(LLMK=[8, 5, 2, 4])


def st(*a):
    return torch.stack([torch.as_tensor(v, dtype=D) for v in a])


def nitroxide(p, **kw):
    return SpinSystem(S=0.5, g=st(p[0], p[0] - 0.002, p[1]), Nucs='14N', A=st(p[2], p[2] + 2, p[3]), logtcorr=p[4],
                      lw=[p[6], p[5]], **kw)


P0 = [2.008, 2.002, 16., 95., -8.7, .05, .1]
CASES = {
    'nitroxide': (nitroxide, P0, EXP, {}),
    'slow, large basis': (nitroxide, P0[:4] + [-7.5, .1, .1], EXP, dict(LLMK=[14, 7, 2, 6])),
    'plain basis': (nitroxide, P0, EXP, dict(MpSymm=False)),
    'tilted A': (lambda p: nitroxide(p, AFrame=st(0., p[7], .3)), P0 + [.4], EXP, {}),
    'anisotropic diffusion': (lambda p: SpinSystem(S=.5, g=[2.008, 2.006, 2.002], Nucs='14N', A=[16, 18, 95],
                                                   Diff=1e8 * st(p[0], p[1], p[2]), lw=[0, .1]), [1., 1.5, 4.], EXP, {}),
    'orienting potential': (lambda p: SpinSystem(S=.5, g=[2.008, 2.006, 2.002], Nucs='14N', A=st(p[0], 18., 95.),
                                                 logtcorr=p[1], lw=[.4, .1], Potential=[[2, 0, 0, 1.]]), [16., -8.7],
                            Experiment(mwFreq=9.5, Range=[337.4, 338.8], nPoints=8), dict(LLMK=[4, 3, 2, 2], GridSize=2)),
    'frequency sweep': (lambda p: SpinSystem(S=.5, g=st(p[0], p[0], p[1]), tcorr=p[2] * 1e-9, lw=[0., p[3]]),
                        [2.01, 2.002, 3., 2.], Experiment(Field=339, mwRange=[9.45, 9.55], nPoints=256), {}),
    'temperature, modulation': (nitroxide, P0, Experiment(mwFreq=9.5, Range=[332, 344], nPoints=256, Temperature=10.,
                                                          ModAmp=0.1), {}),
}


@pytest.mark.parametrize('name', CASES)
def test_jacobian_matches_differences(name):
    f, p, exp, kw = CASES[name]
    kw = {**SMALL, **kw}
    p = torch.tensor(p, dtype=D)
    y, J = jacobian(lambda q: chili(f(q), exp, ChiliOptions(**kw))[1], p)

    def tight(q):
        # with a potential the Lanczos spectra jitter by a few 1e-6, too much for small differences
        solver = '\\' if 'potential' in name else 'L'
        return chili(f(q), exp, ChiliOptions(**{**kw, 'Threshold': 1e-10, 'Solver': solver}))[1]
    # With the potential the Lanczos solver itself is 7e-6 (torch 2.10) to 2.4e-5 (torch 2.16) from the direct one,
    # without gradients too and in 1.0.0.
    limit = 5e-5 if 'potential' in name else 2e-5
    torch.testing.assert_close(y, tight(p), rtol=0, atol=limit * float(y.abs().max()))
    for i in range(p.numel()):
        assert J[:, i].abs().max() > 0
        errors = []
        for r in (5e-5, 1e-3, 1e-5):                  # small steps are limited by the solver's roundoff
            h = torch.zeros_like(p)
            h[i] = r * max(abs(float(p[i])), .1)
            fd = (8 * (tight(p + h) - tight(p - h)) - (tight(p + 2 * h) - tight(p - 2 * h))) / (12 * h[i])
            errors.append(float((J[:, i] - fd).abs().max() / fd.abs().max()))
            if errors[-1] < 1e-4:
                break
        assert min(errors) < 1e-4, (i, errors)


def test_krylov_derivatives_match_direct_solves():
    rng = np.random.default_rng(0)
    n = 120

    def sym(scale):
        M = sp.random(n, n, 0.05, random_state=rng, format='csr')
        return sp.csr_matrix(scale * (M + M.T))
    A = sym(1j) + sp.diags(rng.uniform(0.2, 2, n)).tocsr()
    b, db = rng.standard_normal(n), rng.standard_normal(n)
    z, dz = 0.3 - 1j * np.linspace(-2, 2, 17), rng.standard_normal(17) + 0j
    dA = sym(1.0 + 0.5j)
    s, ds = krylov_derivatives(A, b, z, [dA, None, None], [None, dz, None], [None, None, db], residual=1e-10)
    for j in range(z.size):
        x = spla.spsolve((A + z[j] * sp.identity(n)).tocsc(), b.astype(complex))
        ref = [-(x @ (dA @ x)), -dz[j] * (x @ x), 2 * (x @ db)]
        assert abs(s[j] - b @ x) < 1e-8 * abs(b @ x)
        np.testing.assert_allclose(ds[j], ref, rtol=1e-7)


def test_backward_mixture_weight_and_tied_elements():
    p = torch.tensor([2.006, 2.002, .3], dtype=D, requires_grad=True)

    def f(q):
        a = SpinSystem(S=.5, g=st(q[0], q[0], q[1]), tcorr=2e-9, lw=[0, .1])
        b = SpinSystem(S=.5, g=[2.01, 2.01, 2.003], tcorr=5e-9, lw=[0, .1], weight=q[2])
        return (chili([a, b], EXP, ChiliOptions(**SMALL, Threshold=1e-10))[1] ** 2).sum()
    g, = torch.autograd.grad(f(p), p)
    for i, h0 in enumerate((1e-5, 1e-5, 1e-4)):
        h = torch.zeros(3, dtype=D)
        h[i] = h0
        fd = (f(p.detach() + h) - f(p.detach() - h)) / (2 * h0)
        assert float(g[i]) == pytest.approx(float(fd), rel=1e-3)


def test_second_derivatives_are_not_silently_zero():
    p = torch.tensor(2.006, dtype=D, requires_grad=True)
    y = chili(SpinSystem(S=.5, g=st(p, p, 2.002), tcorr=2e-9, lw=[0, .1]), EXP, ChiliOptions(**SMALL))[1]
    g, = torch.autograd.grad((y ** 2).sum(), p, create_graph=True)
    assert torch.isnan(torch.autograd.grad(g, p)[0])


def test_unsupported_inputs_raise():
    lam = torch.tensor(1.0, dtype=D, requires_grad=True)
    p = torch.tensor(P0, dtype=D, requires_grad=True)
    with pytest.raises(NotImplementedError, match='Potential'):
        chili(SpinSystem(S=.5, g=[2.01, 2.01, 2.002], tcorr=1e-9, lw=[0, .1], Potential=st(2., 0., 0., lam).reshape(1, 4)),
              EXP, ChiliOptions(**SMALL))
    for kw in (dict(Solver='\\'), dict(PostConvNucs=[1])):
        with pytest.raises(NotImplementedError, match='derivatives need'):
            chili(nitroxide(p), EXP, ChiliOptions(**SMALL, **kw))


def test_fit_uses_exact_derivatives():
    opt = ChiliOptions(**SMALL)
    true = SpinSystem(S=.5, g=[2.008, 2.006, 2.002], Nucs='14N', A=[16, 18, 95], logtcorr=-8.6, lw=[0, .1])
    y = np.asarray(chili(true, EXP, opt)[1])
    y = y + .005 * np.abs(y).max() * np.random.default_rng(0).standard_normal(y.size)
    p0 = {'Sys': SpinSystem(S=.5, g=[2.0085, 2.006, 2.002], Nucs='14N', A=[16, 18, 92], logtcorr=-8.8, lw=[0, .15]),
          'Exp': EXP, 'Opt': opt}
    vary = {'Sys': {'g': [.002, 0, 0], 'A': [0, 0, 8], 'logtcorr': .5, 'lw': [0, .1]}}
    res = esfit(y, chili, p0, vary=vary)
    assert res.algorithm == 'lm' and res.n_evaluations < 60
    assert np.all(np.abs(res.pfit - [2.008, 95, -8.6, .1]) < [1e-4, .5, .03, .01]), res.pfit
    assert np.all(np.isfinite(res.pstd))
    ref = esfit(y, chili, p0, vary=vary, options=FitOptions(method='levmar'))
    assert res.rmsd <= ref.rmsd * (1 + 1e-4)

"""Compiled kernels (torchspin._native) against their torch references: values, first and
second derivatives, torch.func / forward-mode fallbacks, thread independence."""
import numpy as np
import pytest
import torch

from torchspin import Experiment, Options, SpinSystem, _native, pepper
from torchspin import _projection as proj
from torchspin.pepper_autograd import pepper_autograd

F64 = torch.float64
pytestmark = pytest.mark.skipif(not _native.available(), reason='compiled kernels not built')


@pytest.fixture
def torch_only(monkeypatch):
    def off():
        monkeypatch.setattr(_native, 'ENABLED', False)

    def on():
        monkeypatch.setattr(_native, 'ENABLED', True)
    return off, on


def _inputs(scale, seed=0, S=3, K=40, T=60, n=64):
    r = np.random.default_rng(seed)
    pos = r.uniform(-4, n + 4, (S, 1)) + scale * r.normal(size=(S, K))
    pos[0, 3] = np.nan
    pos[1, :10] = np.floor(pos[1, :10])               # vertices exactly on axis points
    pos[2, 5] = pos[2, 6]
    tri = np.stack([r.permutation(K)[:3] for _ in range(T)])
    return (torch.from_numpy(tri), torch.from_numpy(r.random(T)), torch.from_numpy(pos),
            torch.from_numpy(r.normal(size=(S, K))), torch.from_numpy(r.random(K - 1)),
            torch.from_numpy(r.normal(size=n)), n)


def _vjp(fn, args, g):
    leaves = [a.clone().requires_grad_() for a in args]
    y = fn(*leaves)
    return y.detach(), torch.autograd.grad(y, leaves, g)


@pytest.mark.parametrize('scale', [1e-9, 1e-3, 0.3, 3.0, 40.0, 1000.0])
@pytest.mark.parametrize('kind', ['triangles', 'zones', 'zones_const'])
def test_projection_values_and_gradients(scale, kind):
    tri, areas, pos, amp, w, g, n = _inputs(scale)
    if kind == 'triangles':
        args = (pos, amp, areas)
        a = lambda p, A, W: proj.projecttriangles_t(tri, W, p, A, 0.7, 1.1, n)          # noqa: E731
        b = lambda p, A, W: proj._projecttriangles_torch(tri, W, p, A, 0.7, 1.1, n)     # noqa: E731
    else:
        args = (pos, amp[:, :1] if kind == 'zones_const' else amp, w)
        a = lambda p, A, W: proj.projectzones_t(p, A, W, 0.7, 1.1, n)                   # noqa: E731
        b = lambda p, A, W: proj._projectzones_torch(p, A, W, 0.7, 1.1, n)              # noqa: E731
    ya, ga = _vjp(a, args, g)
    yb, gb = _vjp(b, args, g)
    assert (ya - yb).abs().max() <= 1e-12 * yb.abs().max()
    # narrow facets straddling an axis point: both backwards lose digits as eps / width
    tol = max(1e-10, 1e-14 / scale)
    for x, y in zip(ga, gb):
        assert (x - y).abs().max() <= tol * y.abs().max()


@pytest.mark.parametrize('native', [True, False])
@pytest.mark.parametrize('pos', [(5., 7.3), (5., 6.), (4.7, 6.), (5., 12.), (8., 5.), (5., 5., 7.), (7., 5., 7.),
                                 (4.6, 6., 7.3)])
def test_gradient_at_bin_boundaries(pos, native, torch_only):
    """B140: the spectrum is C1 in the vertex positions, also with a vertex on an axis point."""
    if not native:
        torch_only[0]()
    n = 20
    g = torch.from_numpy(np.random.default_rng(1).normal(size=n))
    F = torch.tensor([pos], dtype=F64)
    A, one = torch.ones_like(F), torch.ones(1, dtype=F64)
    if len(pos) == 2:
        f = lambda p: proj.projectzones_t(p, A, one, 0.0, 1.0, n) @ g                                 # noqa: E731
    else:
        f = lambda p: proj.projecttriangles_t(torch.tensor([[0, 1, 2]]), one, p, A, 0.0, 1.0, n) @ g  # noqa: E731
    x = F.clone().requires_grad_()
    grad, = torch.autograd.grad(f(x), x)
    for k in range(F.shape[1]):
        e = torch.zeros_like(F)
        e[0, k] = 1e-6
        for s in (1, -1):
            fd = (f(F + s * e) - f(F)) / (s * 1e-6)
            assert abs(fd - grad[0, k]) < 3e-6


def test_gradgradcheck_and_func_transforms():
    _, areas, _, amp, w, _, n = _inputs(2.7, K=7, T=5, n=12)
    pos = torch.tensor([[2.31, 4.77, 7.12, 5.58, 3.94, 8.41]], dtype=F64)
    tri = torch.tensor([[0, 1, 2], [3, 4, 5], [1, 3, 5]])
    areas, amp = areas[:3], amp[:1, :6]
    ft = lambda p, a, z: proj.projecttriangles_t(tri, z, p, a, 0.0, 1.0, n)   # noqa: E731
    fz = lambda p, a, z: proj.projectzones_t(p, a, z, 0.0, 1.0, n)            # noqa: E731
    for f, z in ((ft, areas), (fz, w[:5])):
        args = tuple(t.clone().requires_grad_() for t in (pos, amp, z))
        assert torch.autograd.gradcheck(f, args)
        assert torch.autograd.gradgradcheck(f, args)
        t = torch.ones_like(pos)
        _, jv = torch.func.jvp(lambda p: f(p, amp, z), (pos,), (t,))
        J = torch.autograd.functional.jacobian(lambda p: f(p, amp, z), pos)
        assert torch.allclose(jv, (J * t).sum((-1, -2)), atol=1e-12)
        assert torch.allclose(torch.func.jacrev(lambda p: f(p, amp, z))(pos), J, atol=1e-12)


@pytest.mark.parametrize('n', [2, 3, 6, 8, 12, 16, 36, 48])
def test_eigh_random_and_degenerate(n):
    r = np.random.default_rng(n)
    X = r.normal(size=(50, n, n)) + 1j * r.normal(size=(50, n, n))
    H = X + X.conj().transpose(0, 2, 1)
    Q = np.linalg.qr(X)[0]
    H[10:20] = (Q * np.repeat([1.0, -2.0], [n // 2, n - n // 2]))[10:20] @ Q[10:20].conj().transpose(0, 2, 1)
    H[20] = np.eye(n)
    H[21] = 0
    H[22] = np.diag(np.arange(n)[::-1])
    H[23] = np.diag(np.full(n - 1, 1j), 1) + np.diag(np.full(n - 1, -1j), -1)
    H[24:30] *= 1e8
    H[30:36] *= 1e-8
    H = torch.from_numpy((H + H.conj().transpose(0, 2, 1)) / 2)
    E, V = _native.eigh(H)
    s = H.abs().amax((-1, -2)).clamp(min=1e-300) * n
    assert ((E - torch.linalg.eigvalsh(H)).abs().amax(-1) <= 1e-14 * s).all()
    assert ((H @ V - V * E.unsqueeze(1)).abs().amax((-1, -2)) <= 1e-14 * s).all()
    assert (V.mH @ V - torch.eye(n)).abs().max() < 1e-13
    assert (E.diff(dim=-1) >= 0).all()


def test_eigh_nonfinite_returns_none():
    H = torch.eye(4, dtype=torch.complex128).repeat(3, 1, 1)
    H[1, 2, 1] = H[1, 1, 2] = float('nan')
    assert _native.eigh(H) is None


def _systems():
    e = Experiment(mwFreq=9.5, Range=[330, 350], nPoints=256)
    nit = dict(S=[0.5], g=[2.008, 2.006, 2.003], Nucs='14N', A=[[20, 22, 85]], lwpp=[0.3, 0])
    return {'nitroxide': (nit, e, dict(GridSize=[10, 4])),
            'axial': (dict(S=[0.5], g=[2.05, 2.05, 2.25], Nucs='63Cu', A=[[30, 30, 500]], lwpp=[1, 0]),
                      Experiment(mwFreq=9.5, Range=[260, 360], nPoints=256), dict(GridSize=[19, 4])),
            'S1': (dict(S=[1.0], g=2.0, D=[[600, 50]], lwpp=[1, 0]),
                   Experiment(mwFreq=9.5, Range=[280, 400], nPoints=256), dict(GridSize=[15, 4]))}


@pytest.mark.parametrize('name', ['nitroxide', 'axial', 'S1'])
@pytest.mark.parametrize('sim', [pepper, pepper_autograd])
def test_spectra_match_torch_path_at_every_thread_count(name, sim, torch_only):
    s, e, o = _systems()[name]
    run = lambda: torch.as_tensor(sim(SpinSystem(**s), e, Options(Verbosity=0, **o))[1])   # noqa: E731
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        y1 = run()
        torch.set_num_threads(4)
        y4 = run()
    finally:
        torch.set_num_threads(prev)
    torch_only[0]()
    y0 = run()
    assert (y1 - y0).abs().max() <= 1e-10 * y0.abs().max()
    assert (y1 - y4).abs().max() <= 1e-12 * y0.abs().max()


def test_pepper_autograd_gradient_and_hessian_vector_product(torch_only):
    _, e, o = _systems()['nitroxide']
    v = torch.tensor([0.3, -0.5, 0.8], dtype=F64)

    def run():
        g = torch.tensor([2.008, 2.006, 2.003], dtype=F64, requires_grad=True)
        y = pepper_autograd(SpinSystem(S=[0.5], g=g, Nucs='14N', A=[[20, 22, 85]], lwpp=[0.3, 0]), e,
                            Options(Verbosity=0, **o))[1]
        g1, = torch.autograd.grad((y ** 2).sum(), g, create_graph=True)
        g2, = torch.autograd.grad(g1 @ v, g)
        return g1.detach(), g2
    a = run()
    torch_only[0]()
    b = run()
    assert torch.allclose(a[0], b[0], rtol=1e-9)
    assert torch.allclose(a[1], b[1], rtol=1e-7)

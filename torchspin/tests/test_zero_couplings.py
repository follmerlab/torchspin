"""Couplings that are zero: absent, constant zero, and a parameter whose value is zero.

The derivative of H with respect to an element of a coupling tensor is an operator that does
not depend on the value, so it is the same at zero as elsewhere.  It is built here with
``numpy.kron`` and compared with the derivative from autograd.
"""
import sys

import numpy as np
import pytest
import torch
from torch.autograd import forward_ad

from torchspin import SpinSystem
from torchspin.ham import ham as full_ham
from torchspin.ham_cf import ham_cf
from torchspin.ham_ee import ham_ee
from torchspin.ham_hf import ham_hf
from torchspin.ham_nn import ham_nn
from torchspin.ham_nq import ham_nq
from torchspin.ham_so import ham_so
from torchspin.ham_zf import ham_zf

F64 = torch.float64
# electrons 1 and 1/2, nuclei 14N (1), 1H (1/2), 2H (1)
BASE = dict(S=[1, 0.5], g=[2.0, 2.1], Nucs='14N,1H,2H', A=np.zeros((3, 6)), ee=[0.0, 0.0, 0.0])
SPINS = [1, 0.5, 1, 0.5, 1]


def _s(j, axis):
    m = np.arange(j, -j - 1, -1)
    up = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return {'x': (up + up.T) / 2, 'y': (up - up.T) / 2j, 'z': np.diag(m)}[axis].astype(complex)


def _pair(i, a, j, b):
    """Hermitian part of S_i,a S_j,b (spins counted from 0)."""
    O = np.eye(1)
    for k, s in enumerate(SPINS):
        f = np.eye(int(2 * s + 1), dtype=complex)
        if k == i:
            f = f @ _s(s, 'xyz'[a])
        if k == j:
            f = f @ _s(s, 'xyz'[b])
        O = np.kron(O, f)
    return (O + O.conj().T) / 2


# field: constructor, shape of the diagonal form, [(row, first column, spin i, spin j)]
E1, E2, N1, N2, N3 = range(5)
CASES = {
    'nn': (ham_nn, (3, 3), [(0, 0, N1, N2), (1, 0, N1, N3), (2, 0, N2, N3)]),
    'ee': (ham_ee, (1, 3), [(0, 0, E1, E2)]),
    'A': (ham_hf, (3, 6), [(n, 3 * e, e, N1 + n) for n in range(3) for e in range(2)]),
    'Q': (ham_nq, (3, 3), [(0, 0, N1, N1), (2, 0, N3, N3)]),
    'D': (ham_zf, (2, 3), [(0, 0, E1, E1), (1, 0, E2, E2)]),
}


def _symmetric(v):
    """Symmetric 3x3 blocks (needed for D and Q), for a field in the full form."""
    return np.block([[(b + b.T) / 2 for b in np.hsplit(row, row.shape[1] // 3)]
                     for row in np.vsplit(v, v.shape[0] // 3)])


def _value(shape, kind, full):
    """All zero, close to zero with both signs, or a zero tensor next to a nonzero one."""
    v = np.zeros((3 * shape[0], shape[1]) if full else shape)
    if kind == 'tiny':
        v += 1e-9 * np.where(np.arange(v.size).reshape(v.shape) % 2, 1, -1)
        return _symmetric(v) if full else v
    if kind == 'mixed':
        if full:
            v[-3:, -3:] = np.diag([1.0, 2.0, -3.0])
        else:
            v[-1, -3:] = [1.0, 2.0, -3.0]
    return v


def _projections(n):
    rng = np.random.default_rng(3)
    return [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3)]


def _gradient(build, x, M):
    """d Re(sum M * H) / dx by reverse mode."""
    x = x.clone().requires_grad_()
    H = build(x)
    assert H.requires_grad
    return torch.autograd.grad((torch.as_tensor(M) * H).sum().real, x)[0].numpy()


def _system(field, value):
    return SpinSystem(**{**BASE, field: value})


@pytest.mark.parametrize('kind', ['zero', 'tiny', 'mixed'])
@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('field', CASES)
def test_derivative_is_the_coupling_operator(field, full, kind):
    build, shape, blocks = CASES[field]
    x = torch.tensor(_value(shape, kind, full), dtype=F64)
    ops = np.zeros((*x.shape, 108, 108), dtype=complex)      # dH/dx
    for row, col, i, j in blocks:
        for a in range(3):
            if full:
                for b in range(3):
                    ops[3 * row + a, col + b] = _pair(i, a, j, b)
            else:
                ops[row, col + a] = _pair(i, a, j, a)
    for M in _projections(108):
        np.testing.assert_allclose(_gradient(lambda v: build(_system(field, v)), x, M),
                                   np.einsum('ij,rcij->rc', M, ops).real, rtol=0, atol=1e-10)
    # H is linear in the coupling, so a finite step is exact
    d = np.random.default_rng(1).normal(size=x.shape)
    d = torch.tensor(_symmetric(d) if full else d, dtype=F64)
    dH = (build(_system(field, x + d)) - build(_system(field, x - d))) / 2
    np.testing.assert_allclose(np.einsum('rc,rcij->ij', d.numpy(), ops), dH.numpy(), rtol=0, atol=1e-11)


@pytest.mark.parametrize('field', CASES)
def test_forward_mode(field):
    build, shape, _ = CASES[field]
    t = torch.ones(shape, dtype=F64)
    with forward_ad.dual_level():
        H = build(_system(field, forward_ad.make_dual(torch.zeros(shape, dtype=F64), t)))
        tangent = forward_ad.unpack_dual(H).tangent
        assert tangent is not None
        tangent = tangent.clone()
    np.testing.assert_allclose(tangent.numpy(), build(_system(field, t)).numpy(), atol=1e-13)


@pytest.mark.parametrize('field', CASES)
def test_absent_and_constant_zero_build_no_operator(field, monkeypatch):
    build, shape, _ = CASES[field]
    monkeypatch.setattr(sys.modules[build.__module__], 'sop',
                        lambda *a, **k: pytest.fail('operator built for a zero coupling'))
    for v in [torch.zeros(shape, dtype=F64)] + ([None] if field in ('nn', 'Q', 'D') else []):
        H = build(_system(field, v))
        assert not H.requires_grad and not bool(H.any())


@pytest.mark.parametrize('field', CASES)
@pytest.mark.parametrize('dtype', [torch.complex128, torch.complex64])
def test_dtype_and_device(field, dtype):
    build, shape, _ = CASES[field]
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        x = torch.zeros(shape, dtype=F64, requires_grad=True)
        H = build(_system(field, x), dtype=dtype, device=device)
        assert H.dtype == dtype and H.device.type == device and not bool(H.detach().any())
        (gx,) = torch.autograd.grad((H * torch.ones_like(H)).real.sum(), x)
        assert gx.dtype == F64 and gx.device.type == 'cpu'


# fields in which H is linear: name -> (number of coefficients, constructor)
LINEAR = {
    'ee2': (1, lambda v: ham_ee(SpinSystem(S=[1, 1], g=[2, 2], ee=[0, 0, 0], ee2=v))),
    'soc': (2, lambda v: ham_so(SpinSystem(S=1, g=2, L=1, soc=v.reshape(1, 2)))),
    'CF2': (5, lambda v: ham_cf(SpinSystem(S=1, g=2, L=1, soc=[[1.0]], CF2=v.reshape(1, 5)))),
    'B4': (9, lambda v: ham_zf(SpinSystem(S=2, g=2, B=[None, v.reshape(1, 9)]))),
    'Ham134': (9, lambda v: full_ham(SpinSystem(S=1.5, g=2, Ham={'134': v.reshape(1, 9)}), [10.0, 20.0, 300.0])),
}


@pytest.mark.parametrize('value', [0.0, 0.7])
@pytest.mark.parametrize('name', LINEAR)
def test_other_couplings(name, value):
    """Biquadratic exchange, spin-orbit, crystal-field, high-order ZFS and Zeeman terms."""
    n, build = LINEAR[name]
    x = torch.full((n,), value, dtype=F64)
    fd = [((build(x + e) - build(x - e)) / 2).numpy() for e in torch.eye(n, dtype=F64)]
    assert all(np.any(d) for d in fd)
    for M in _projections(fd[0].shape[0]):
        expected = np.array([np.sum(M * d).real for d in fd])
        np.testing.assert_allclose(_gradient(build, x, M), expected, rtol=0, atol=1e-10 * np.abs(expected).max())

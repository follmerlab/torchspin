"""AILFT import and the spin Hamiltonian of the ground multiplet."""
from pathlib import Path

import numpy as np
import pytest
import torch

from torchspin import SpinSystem, lft
from torchspin.constants import BMAGN, PLANCK

DATA = Path(__file__).parent / 'data' / 'ailft'
MUB = BMAGN * 1e-3 / PLANCK / 1e6                          # MHz/mT
CM = 29979.2458                                            # MHz per cm^-1

# low-symmetry ligand field (cm^-1), order x2-y2, xy, xz, yz, z2
V = np.diag([5200., -3900., -4500., -2600., 5800.])
V[0, 4] = V[4, 0] = 700.
V[1, 2] = V[2, 1] = 500.
V[0, 3] = V[3, 0] = -650.
V[2, 4] = V[4, 2] = 900.
K = (0.85, 0.8, 0.9)
# d^n with S = 1/2 (d9), 1 (d8), 3/2 (d3), 2 (high-spin d4), 5/2 (high-spin d5)
IONS = {9: (0.5, V), 8: (1.0, V), 3: (1.5, V), 4: (2.0, V), 5: (2.5, 0.5 * V)}


def params(n, **kw):
    return {**dict(B=900., C=3600., zeta=300., V=torch.tensor(IONS[n][1])), **kw}


@pytest.mark.parametrize('n', IONS)
def test_spin_system_has_the_levels_of_the_full_model(n):
    """Through dn2sys and torchspin's own Hamiltonian, at zero field and at 1 mT."""
    from torchspin import ham_ez, ham_zf
    sys, sh = lft.dn2sys(n, dict(params(n), k=K), units='cm^-1', spin='ground')
    assert sh.S == IONS[n][0] == float(sys.S[0]) and sh.purity > 0.97
    m = int(2 * sh.S + 1)
    H0 = ham_zf(sys)
    if sh.S < 2:
        assert sh.residual < 1e-8                          # S.D.S is exact up to S = 3/2
    full = {k: v * CM for k, v in params(n).items()}
    d = np.array([1., 2., -3.]) / np.sqrt(14)
    for B, tol in ((0.0, 1e-6), (1.0, 0.03 * MUB)):
        e = torch.linalg.eigvalsh(H0 + ham_ez(sys, torch.tensor(B * d)))
        want = lft.ddn.levels(n, units='MHz', field=torch.tensor(B * d), k=K, **full)[:m]
        dev = ((want - want.mean()) - (e - e.mean())).abs().max()
        assert dev < tol + 1.001 * sh.residual * CM + 1e-4, (B, float(dev), sh.residual * CM)


@pytest.mark.parametrize('n', [9, 8, 3])
def test_field_dependence_of_the_levels(n):
    """Levels at a low field: independent of any basis, so it fixes the convention of g and D together."""
    sh = lft.ddn.spin_hamiltonian(n, units='cm^-1', k=K, **params(n))
    m = int(2 * sh.S + 1)
    S = _spin(sh.S)
    B = 1.0                                               # mT
    worst = {'g': 0.0, 'g.T': 0.0}
    for d in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, -1], [1, 2, 3]):
        d = np.array(d, float) / np.linalg.norm(d)
        full = [lft.ddn.levels(n, relative=False, units='MHz', field=torch.tensor(s * B * d), k=K,
                               **{k: v * CM for k, v in params(n).items()})[:m].numpy() for s in (1, 0)]
        full = [f - f.mean() for f in full]
        for name, g in (('g', sh.g.numpy()), ('g.T', sh.g.numpy().T)):
            H = [np.einsum('ab,aij,bjk->ik', sh.D.numpy() * CM, S, S) + s * MUB * B * np.einsum('a,ab,bij->ij', d, g, S)
                 for s in (1, 0)]
            e = [np.linalg.eigvalsh(h) for h in H]
            e = [x - x.mean() for x in e]
            worst[name] = max(worst[name], np.abs((full[0] - full[1]) - (e[0] - e[1])).max() / (MUB * B))
    assert worst['g'] < (2e-4 if sh.S < 1.5 else 2e-2), worst
    if n == 8:                                            # g is not symmetric here: the transpose is wrong
        assert worst['g.T'] > 3 * worst['g'], worst


def _spin(S):
    M = np.arange(S, -S - 1, -1.0)
    up = np.diag(np.sqrt(S * (S + 1) - M[1:] * (M[1:] + 1)), 1)
    return np.array([(up + up.T) / 2, (up - up.T) / 2j, np.diag(M)])


def test_doublet_g_agrees_with_g_tensor():
    a = lft.ddn.spin_hamiltonian(9, units='cm^-1', k=K, **params(9))
    b = lft.ddn.g_tensor(9, units='cm^-1', k=K, **params(9))
    torch.testing.assert_close(a.g @ a.g.T, b.ggT, atol=1e-10, rtol=0)
    assert float(a.D.abs().max()) == 0


@pytest.mark.parametrize('n', [8, 3])
def test_gradients(n):
    def f(x):
        W = torch.tensor(V).clone()
        E = torch.zeros(5, 5, dtype=torch.float64)
        E[0, 0], E[2, 4], E[4, 2] = 1., 1., 1.
        sh = lft.ddn.spin_hamiltonian(n, B=900. + x[0], C=3600., zeta=300. + x[1], V=W + x[2] * E, k=K, units='cm^-1')
        return torch.cat([sh.g.reshape(-1), sh.D.reshape(-1)])
    x = torch.zeros(3, dtype=torch.float64)
    J = torch.autograd.functional.jacobian(f, x)
    for i in range(3):
        h = torch.zeros(3, dtype=torch.float64)
        h[i] = 1.0
        fd = (8 * (f(x + h) - f(x - h)) - (f(x + 2 * h) - f(x - 2 * h))) / 12
        torch.testing.assert_close(J[:, i], fd, atol=1e-7, rtol=1e-5)


def test_ailft_file():
    a = lft.read_ailft(DATA / 'cof2.out', 'casscf')
    assert (a.n, a.method, a.methods) == (7, 'CASSCF', ('CASSCF', 'NEVPT2'))
    assert (a.B, a.C) == pytest.approx((1169.1, 4434.9), abs=0.06) and a.zeta == pytest.approx(510.3)
    au = 219474.6313632
    assert a.V[0, 4] == pytest.approx(-0.015068 * au) and a.V[2, 3] == pytest.approx(-0.000864 * au)
    assert a.V[0, 0] - a.V[1, 1] == pytest.approx((-5.859241 + 5.854690) * au)
    np.testing.assert_allclose(a.V, a.V.T)
    assert abs(np.trace(a.V)) < 1e-8
    assert lft.read_ailft(DATA / 'nif2.out').method == 'NEVPT2'
    assert lft.read_ailft(DATA / 'nif2.out').n == 8


def test_ailft_gives_orcas_own_tensors():
    """CoF2 (bent, off-axis geometry): D and g of ORCA's effective Hamiltonian (CASSCF energies).

    ORCA's come from the CASSCF states, ours from the ligand-field fit to them (rms error 366 cm^-1)."""
    a = lft.read_ailft(DATA / 'cof2.out', 'CASSCF')
    sh = lft.ddn.spin_hamiltonian(a.n, units='cm^-1', **a.params)
    raw = np.array([[-69.714164, 6.493849, -52.990711], [6.493849, 126.097048, 1.769589], [-52.990711, 1.769589, 112.109037]])
    np.testing.assert_allclose(sh.D.numpy(), raw - np.eye(3) * np.trace(raw) / 3, atol=2.5)
    g = np.array([[4.027061, -0.080821, 0.755951], [-0.080446, 1.491480, -0.037624], [0.756011, -0.036328, 1.430978]])
    np.testing.assert_allclose(sh.g.numpy(), g, atol=0.06)
    assert sh.purity < 0.6                                 # close to orbital degeneracy, and it says so


def test_errors(tmp_path):
    f = tmp_path / 'x.out'
    f.write_text('nothing here\n')
    with pytest.raises(ValueError, match='actorbs dorbs'):
        lft.read_ailft(f)
    t = (DATA / 'cof2.out').read_text()
    f.write_text(t.replace('AILFT MATRIX ELEMENTS (NEVPT2)', 'x'))
    with pytest.raises(ValueError, match='not NEVPT2'):
        lft.read_ailft(f, 'NEVPT2')
    f.write_text(t.replace('dx2-y2', 'f0'))
    with pytest.raises(ValueError, match='only d shells'):
        lft.read_ailft(f)
    kw = dict(B=900., C=3600., zeta=300., units='cm^-1')
    with pytest.raises(ValueError, match='orbitally degenerate'):       # octahedral d7: 4T1g
        lft.ddn.spin_hamiltonian(7, V=lft.crystal_field(900., 0., 0.), **kw)
    with pytest.raises(ValueError, match='singlet'):                    # low-spin d6
        lft.ddn.spin_hamiltonian(6, V=lft.crystal_field(3500., 0., 0.), **kw)
    with pytest.raises(TypeError, match="'D'"):
        lft.dn2sys(8, params(8), units='cm^-1', spin='ground', D=100.)
    with pytest.raises(ValueError, match='min_gap'):
        lft.dn2sys(8, params(8), units='cm^-1', spin='ground', min_gap=1e6)


def test_spin_system_for_pepper():
    from torchspin import Experiment, pepper
    z = torch.tensor(60., dtype=torch.float64, requires_grad=True)
    sys, sh = lft.dn2sys(3, dict(params(3), zeta=z), units='cm^-1', spin='ground', lw=[0, 3.0])
    assert isinstance(sys, SpinSystem) and float(sys.S[0]) == 1.5
    y = pepper(sys, Experiment(mwFreq=34., Range=[800, 1600], nPoints=256))[1]
    assert float(y.detach().abs().max()) > 0
    g, = torch.autograd.grad((y ** 2).sum(), z)
    assert torch.isfinite(g) and float(g) != 0

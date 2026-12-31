"""evolve() against direct matrix propagation, as signed complex signals.

The reference multiplies matrix exponentials and takes ``Tr(D rho)`` for every point; it
shares no code with ``evolve``.  Magnitudes or peak positions are never compared: a detector
in the wrong element order leaves many of them unchanged.
"""
import numpy as np
import pytest
from scipy.linalg import block_diag, expm

from torchspin.evolve import evolve
from torchspin.spinops import sop

N1, N2, DT1, DT2 = 6, 5, 0.013, 0.021


def _hermitian(rng, n, scale=20.0):
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * (M + M.conj().T) / 2


def _system(kind, seed=0, n=4):
    """(Sig, Det, Ham_x, Ham_y, propagators): a complex Hermitian state, a detector
    without symmetry, and mixing propagators that connect all levels."""
    rng = np.random.default_rng(seed)
    Sig = _hermitian(rng, n, 1.0)
    Det = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    if kind == 'diagonal':
        Hx, Hy = (np.diag(rng.normal(size=n) * 20) for _ in range(2))
    elif kind == 'block':
        Hx, Hy = (block_diag(_hermitian(rng, n // 2), _hermitian(rng, n - n // 2)) for _ in range(2))
    elif kind == 'degenerate':
        Hx, Hy = (V @ np.diag([-7.0, 3.0, 3.0, 11.0]) @ V.conj().T
                  for V in (expm(-1j * _hermitian(rng, n, 1.0)) for _ in range(2)))
    else:
        Hx, Hy = (_hermitian(rng, n) for _ in range(2))
    return Sig, Det, Hx, Hy, [expm(-1j * _hermitian(rng, n, 1.0)) for _ in range(2)]


def _direct(Sig, Det, Hx, Hy, scheme, mix):
    """Point (i, j): each +-1 (+-2) period lasts i*DT1 (j*DT2); a decremented period
    starts at N*DT and gets shorter."""
    def U(s, i, j):
        k, n, dt, H = (i, N1, DT1, Hx) if abs(s) == 1 else (j, N2, DT2, Hy)
        return expm(-2j * np.pi * H * dt * (k if s > 0 else n - k))
    two = max(map(abs, scheme)) == 2
    out = np.zeros((N1, N2 if two else 1), dtype=complex)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            P = U(scheme[0], i, j)
            for m, s in zip(mix, scheme[1:]):
                P = U(s, i, j) @ m @ P
            out[i, j] = np.trace(Det @ P @ Sig @ P.conj().T)
    return out if two else out[:, 0]


SCHEMES = [[1], [1, 1], [1, -1], [1, 2], [1, 1, 2], [1, -1, 2]]


@pytest.mark.parametrize('kind', ['general', 'block', 'diagonal', 'degenerate'])
@pytest.mark.parametrize('scheme', SCHEMES, ids=str)
@pytest.mark.parametrize('two_hams', [False, True])
def test_equals_direct_propagation(scheme, kind, two_hams):
    two = max(map(abs, scheme)) == 2
    if two_hams and not two:
        pytest.skip('one dimension has one Hamiltonian')
    Sig, Det, Hx, Hy, mix = _system(kind)
    if not two_hams:
        Hy = Hx
    mix = mix[:len(scheme) - 1]
    got = evolve(Sig, Det, [Hx, Hy] if two_hams else Hx, [N1, N2] if two else N1,
                 [DT1, DT2] if two else DT1, scheme, mix)
    np.testing.assert_allclose(got, _direct(Sig, Det, Hx, Hy, scheme, mix), rtol=0, atol=1e-12)


def test_free_precession_has_the_sign_of_the_closed_form():
    """H = nu*Iz turns Ix into Ix cos + Iy sin, so I+ detects (cos + i sin)/2."""
    Ix, Iz, Ip = (np.asarray(sop([0.5], c)) for c in ('x', 'z', '+'))
    t = 0.25 * np.arange(8)
    np.testing.assert_allclose(evolve(Ix, Ip, Iz, 8, 0.25), 0.5 * np.exp(2j * np.pi * t), atol=1e-14)
    np.testing.assert_allclose(evolve(Ix, Ip.conj().T, Iz, 8, 0.25), 0.5 * np.exp(-2j * np.pi * t), atol=1e-14)


def test_the_callers_mixing_list_is_not_changed():
    Sig, Det, H, _, mix = _system('general')
    before = [m.copy() for m in mix]
    first = evolve(Sig, Det, H, [N1, N2], [DT1, DT2], [1, 1, 2], mix)
    for m, b in zip(mix, before):
        np.testing.assert_array_equal(m, b)
    np.testing.assert_array_equal(evolve(Sig, Det, H, [N1, N2], [DT1, DT2], [1, 1, 2], mix), first)

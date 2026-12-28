"""cardamom: nuclear spin, trajectory time steps and MD input (B141-B143, B146, B147)."""
import numpy as np
import pytest
import torch

from torchspin import Experiment, SpinSystem
from torchspin._cardamom_propagatedm import _build_hf_propagator, propagate_fast, propagate_istos
from torchspin.cardamom import CardamomOptions, CardamomPar, MDInput, _rotmat_to_quat, cardamom
from torchspin.spinops import sop
from torchspin.stochtraj_diffusion import DiffusionPar, _quat_to_rotmat_batch, stochtraj_diffusion

G = np.array([2.009, 2.006, 2.002])
A = np.array([20.0, 25.0, 95.0])
OM = 2 * np.pi * 9.5e9
EXP = Experiment(mwFreq=9.5, Range=[330, 350], nPoints=256)


def _traj(n=60, nt=4, D=2e8, dt=1e-9):
    _, R, q = stochtraj_diffusion(np.array([D] * 3), DiffusionPar(nTraj=nt, nSteps=n, dt=dt, seed=3))
    return R, q


def _sys(nuc='14N', a=(20.0, 25.0, 95.0)):
    return SpinSystem(S=0.5, g=G.tolist(), Nucs=nuc, A=list(a), tcorr=2e-9, lw=[0.1, 0])


@pytest.mark.parametrize('spin', [0.5, 1.0])
def test_hyperfine_propagator_is_the_matrix_exponential(spin):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3, 2, 3)) * 5e8
    U = _build_hf_propagator(a, torch.ones(2, 3, dtype=torch.complex128), 1e-9, spin)
    ops = [sop([spin], [1, k]).to(torch.complex128) for k in (1, 2, 3)]
    for i in range(2):
        for j in range(3):
            H = sum(a[k, 2, i, j] * ops[k] for k in range(3))
            torch.testing.assert_close(U[i, j], torch.linalg.matrix_exp(-0.5j * 1e-9 * H), rtol=0, atol=1e-13)


def test_nitrogen_isotopes_differ_and_15N_is_a_doublet():
    par = CardamomPar(nTraj=8, nSteps=128, dtSpin=1e-9, nOrients=6, seed=5)
    s14, s15 = (cardamom(_sys(n), EXP, par)[2] for n in ('14N', '15N'))
    assert np.abs(s14 - s15).max() > 0.05 * np.abs(s14).max()
    # frozen along z: the FID is the sum over m_I, here cos(theta) against 1 + 2 cos(theta)
    R = np.broadcast_to(np.eye(3)[:, :, None, None], (3, 3, 50, 1))
    n = np.arange(50)
    phase = np.exp(-1j * 1e-9 * OM * (G[2] - G.mean()) / 2.00231930436256 * n)
    th = 1e-9 * 2 * np.pi * 95e6 * n
    for spin, ref in ((0.5, np.cos(th / 2)), (1.0, 0.5 + np.cos(th))):
        sig = propagate_fast(G, R, OM, 1e-9, 50, 1, A=A, nuc_spin=spin)
        np.testing.assert_allclose(sig, ref * phase, atol=1e-9)


def test_unsupported_nuclei_raise():
    par = CardamomPar(nTraj=2, nSteps=16, nOrients=2)
    two = SpinSystem(S=0.5, g=G.tolist(), Nucs='14N,1H', A=[[20, 20, 90], [5, 5, 5]], tcorr=1e-9)
    for method in ('fast', 'ISTOs'):
        with pytest.raises(ValueError, match='more than one nucleus'):
            cardamom(two, EXP, par, CardamomOptions(Method=method))
    with pytest.raises(ValueError, match='63Cu'):
        cardamom(_sys('63Cu'), EXP, par)


def test_rotation_matrix_to_quaternion():
    R, _ = _traj(200, 5, 1e9)
    np.testing.assert_allclose(_quat_to_rotmat_batch(_rotmat_to_quat(R)), R, atol=1e-13)
    half = np.stack([np.diag(d) for d in ([1., -1, -1], [-1., 1, -1], [-1., -1, 1], [1., 1, 1])], axis=-1)[..., None]
    np.testing.assert_allclose(_quat_to_rotmat_batch(_rotmat_to_quat(half)), half, atol=1e-15)


@pytest.mark.parametrize('method', ['fast', 'ISTOs'])
def test_repeating_every_trajectory_step_changes_nothing(method):
    """r copies of every step with dt = dtSpin / r describe the same motion."""
    R, _ = _traj()
    out = [cardamom(_sys(), EXP, CardamomPar(Model='MD-direct', nTraj=4, nSteps=60, dtSpin=1e-9, nOrients=3),
                    CardamomOptions(Method=method), md=MDInput(FrameTraj=np.repeat(R, r, axis=2), dt=1e-9 / r))[2]
           for r in (1, 3)]
    np.testing.assert_allclose(out[1], out[0], atol=1e-12 * np.abs(out[0]).max())


def test_finer_spatial_step_keeps_the_correlation_time():
    """dtSpatial < dtSpin must not slow the tumbling down (it did, by dtSpin/dtSpatial)."""
    par = dict(nTraj=400, nSteps=100, dtSpin=1e-9, nOrients=10, seed=1)
    fid = {r: np.abs(cardamom(_sys(), EXP, CardamomPar(dtSpatial=1e-9 / r, **par))[2]) for r in (1, 5)}
    slow = np.abs(cardamom(SpinSystem(S=0.5, g=G.tolist(), Nucs='14N', A=A.tolist(), tcorr=1e-8, lw=[0.1, 0]),
                           EXP, CardamomPar(**par))[2])
    same = np.abs(fid[5] - fid[1])[:60].mean()
    assert same < 0.25 * np.abs(slow - fid[1])[:60].mean()


def test_md_trajectory_reaches_istos_and_agrees_with_fast():
    par = dict(Model='MD-direct', nTraj=30, nSteps=60, dtSpin=1e-9, nOrients=6)
    out = {}
    for D in (1e6, 1e9):
        md = MDInput(FrameTraj=_traj(60, 30, D)[0], dt=1e-9)
        for m in ('fast', 'ISTOs'):
            f = np.abs(cardamom(_sys(), EXP, CardamomPar(**par), CardamomOptions(Method=m), md=md)[2])
            out[D, m] = f / f[0]
    assert np.abs(out[1e6, 'ISTOs'] - out[1e9, 'ISTOs']).max() > 0.1
    for D in (1e6, 1e9):
        assert np.abs(out[D, 'ISTOs'] - out[D, 'fast']).max() < 0.05


def test_block_length_advances_the_full_time():
    """Motionless spins: averaging blocks of steps must only thin out the FID."""
    q = np.zeros((4, 60, 1))
    q[0] = 1
    full, thin = (propagate_istos([0.5], G, None, q, OM, 1e-9, 60, 1, 339.0, block_length=b) for b in (1, 4))
    np.testing.assert_allclose(thin, full[::4], atol=1e-10)


def test_time_steps_and_md_shape_are_checked():
    R, _ = _traj()
    par = dict(nTraj=4, nSteps=60, dtSpin=1e-9, nOrients=2)
    with pytest.raises(ValueError, match='multiple'):
        cardamom(_sys(), EXP, CardamomPar(dtSpatial=0.7e-9, **par))
    for md, kw, match in ((MDInput(FrameTraj=R), {}, 'dt must be given'),
                          (MDInput(FrameTraj=R, dt=2e-9), {}, 'multiple'),
                          (MDInput(FrameTraj=R, dt=5e-10), {}, 'nSteps >= 120'),
                          (MDInput(FrameTraj=R, dt=1e-9), {'dtSpatial': 1e-9}, 'not allowed')):
        with pytest.raises(ValueError, match=match):
            cardamom(_sys(), EXP, CardamomPar(Model='MD-direct', **par, **kw), md=md)
    with pytest.raises(ValueError, match='BlockLength'):
        cardamom(_sys(), EXP, CardamomPar(BlockLength=2, **par))

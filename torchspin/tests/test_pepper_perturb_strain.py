"""pepper with ``Method='perturb*'`` and strain broadening.

Up to 0.9.41 every perturbation branch of ``pepper`` required a system without
strain, so ``Method='perturb'`` with ``HStrain``/``gStrain``/``AStrain`` ran the
matrix solver on the full Hilbert space, over every level pair, without saying
so: four spin-1/2 nuclei took 12 s instead of 0.2 s.  Strained systems now stay
in perturbation theory, with the widths of EasySpin's ``resfields_perturb.m``.

Reference: ``tests/data/ref_pepper_perturb_strain.mat`` from
``tests/data/generate_pepper_perturb_strain_refs.m`` (EasySpin, first and second
order).  Scored by the relative L2 error, which sees amplitude as well as shape.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import loadmat

from torchspin import Experiment, Options, SpinSystem, pepper
from torchspin.resfields_perturb import perturb_strain_widths, resfields_perturb_batch

REF_FILE = Path(__file__).parent.parent.parent / "tests" / "data" / "ref_pepper_perturb_strain.mat"

_SYS_H = dict(S=0.5, g=[1.96, 2.01, 2.05], Nucs="31P,31P,57Fe,57Fe",
              A=[[5, 3.5, 2.5], [0.4, 0.5, 0.6], [15, 24, 20], [50, 45, 32]],
              AFrame=[[-0.2, 0.9, -0.3], [-0.35, -0.45, 0], [-0.4, 0.4, 0.6], [1.3, -0.5, -1.1]],
              HStrain=[40, 20, 25], lw=[1, 0.2])
_EXP_H = dict(mwFreq=9.64, Range=[325, 362], nPoints=1480, Harmonic=1)
_SYS_HG = dict(S=0.5, g=[2.00, 2.06, 2.20], Nucs="1H,13C,31P",
               A=[[12, 14, 20], [30, 32, 45], [60, 70, 95]],
               AFrame=[[0, 0, 0], [0.3, 0.5, 0], [-0.6, 0.2, 1.0]],
               HStrain=[15, 25, 40], gStrain=[0.004, 0.006, 0.015])
_EXP_HG = dict(mwFreq=9.5, Range=[295, 350], nPoints=2048, Harmonic=0)
_SYS_CU = dict(S=0.5, g=[2.05, 2.05, 2.25], Nucs="63Cu,14N", A=[[40, 40, 480], [38, 38, 45]],
               gStrain=[0.004, 0.004, 0.02], AStrain=[8, 8, 40], lw=0.3)
_EXP_CU = dict(mwFreq=9.5, Range=[255, 355], nPoints=2048, Harmonic=1)
_SYS_A = dict(S=0.5, g=[2.05, 2.05, 2.25], Nucs="63Cu", A=[[40, 40, 480]],
              AStrain=[10, 10, 60], lw=0.2)

# name -> (SpinSystem kwargs, Experiment kwargs, GridSize, Method); mirrors the generator
CASES = {
    'hstrain_4nuc_perturb1': (_SYS_H, _EXP_H, [19, 4], 'perturb1'),
    'hstrain_4nuc_perturb2': (_SYS_H, _EXP_H, [19, 4], 'perturb2'),
    'hstrain_4nuc_absorption': (_SYS_H, {**_EXP_H, 'Harmonic': 0}, [19, 4], 'perturb'),
    'hg_strain_3nuc_perturb2': (_SYS_HG, _EXP_HG, [31, 3], 'perturb2'),
    'cu_gastrain_corr_perturb1': ({**_SYS_CU, 'gAStrainCorr': 1.0}, _EXP_CU, [31, 4], 'perturb1'),
    'cu_gastrain_corr_perturb2': ({**_SYS_CU, 'gAStrainCorr': 1.0}, _EXP_CU, [31, 4], 'perturb2'),
    'cu_gastrain_anticorr_perturb1': ({**_SYS_CU, 'gAStrainCorr': -1.0}, _EXP_CU, [31, 4], 'perturb1'),
    'cu_gastrain_anticorr_perturb2': ({**_SYS_CU, 'gAStrainCorr': -1.0}, _EXP_CU, [31, 4], 'perturb2'),
    'cu_astrain_perturb2': (_SYS_A, _EXP_CU, [31, 4], 'perturb2'),
}


def _run(sys_kw, exp_kw, grid, method, **opt_kw):
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # a matrix fallback would warn
        B, spc = pepper(SpinSystem(**sys_kw), Experiment(**exp_kw),
                        Options(GridSize=grid, Verbosity=0, Method=method, **opt_kw))
    return B.numpy(), spc.numpy()


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module")
def refs():
    if not REF_FILE.exists():
        pytest.skip(f"Reference data not found: {REF_FILE}")
    data = loadmat(str(REF_FILE), squeeze_me=True, struct_as_record=False)
    return {str(c.name): c for c in np.atleast_1d(data['cases'])}


@pytest.mark.parametrize('name', sorted(CASES))
def test_matches_easyspin(refs, name):
    B, spc = _run(*CASES[name])
    ref = refs[name]
    assert np.allclose(B, np.asarray(ref.B, dtype=float), rtol=0, atol=1e-9)
    assert _rel(spc, np.asarray(ref.spc, dtype=float)) < 2e-3


def test_generator_covers_every_case(refs):
    assert set(refs) == set(CASES)


def test_orders_differ_with_strain(refs):
    """perturb1 stays first order with strain: a strained Cu spectrum must match its
    own order's reference and miss the other one by far more than the tolerance."""
    for tag in ('corr', 'anticorr'):
        _, s1 = _run(*CASES[f'cu_gastrain_{tag}_perturb1'])
        _, s2 = _run(*CASES[f'cu_gastrain_{tag}_perturb2'])
        r1 = np.asarray(refs[f'cu_gastrain_{tag}_perturb1'].spc, dtype=float)
        r2 = np.asarray(refs[f'cu_gastrain_{tag}_perturb2'].spc, dtype=float)
        assert _rel(s1, r2) > 0.2 and _rel(s2, r1) > 0.2
        assert _rel(s1, r1) < 2e-3 and _rel(s2, r2) < 2e-3


def test_perturb_is_perturb2():
    _, a = _run(_SYS_H, _EXP_H, [19, 4], 'perturb')
    _, b = _run(_SYS_H, _EXP_H, [19, 4], 'perturb2')
    assert np.array_equal(a, b)


def test_close_to_matrix_and_fast():
    """Weak couplings: second order equals the exact solver (the output before the
    fix), in a small fraction of its time."""
    t0 = time.perf_counter()
    _, pt = _run(_SYS_H, _EXP_H, [19, 4], 'perturb')
    t_pt = time.perf_counter() - t0
    sys_small = {**_SYS_H, 'Nucs': '31P,57Fe', 'A': [_SYS_H['A'][0], _SYS_H['A'][3]],
                 'AFrame': [_SYS_H['AFrame'][0], _SYS_H['AFrame'][3]]}
    _, pt_small = _run(sys_small, _EXP_H, [19, 4], 'perturb')
    _, mx_small = _run(sys_small, _EXP_H, [19, 4], 'matrix', Threshold=0)
    assert _rel(pt_small, mx_small) < 5e-3
    assert t_pt < 5.0          # was 12 s; 0.2 s on a laptop core


def test_strain_widths_match_matrix_solver():
    """HStrain + gStrain + AStrain widths of the perturbation lines equal the matrix
    solver's for an untilted Cu system, line by line (same model, exact mI)."""
    from torchspin.ham import ham
    from torchspin.resfields import resfields
    sys_ = SpinSystem(S=0.5, g=[2.05, 2.08, 2.25], Nucs="63Cu", A=[[40, 50, 480]],
                      HStrain=[20, 30, 50], gStrain=[0.004, 0.006, 0.02], AStrain=[8, 12, 40])
    exp = Experiment(mwFreq=9.5, Range=[200, 400], nPoints=1024)
    phi = torch.tensor([0.3, 1.1, 0.0, 2.0], dtype=torch.float64)
    theta = torch.tensor([0.2, 0.9, 1.5707, 1.2], dtype=torch.float64)
    Bl, _ = resfields_perturb_batch(sys_, phi, theta, exp, Options(), order=2, return_full=True)
    W = perturb_strain_widths(sys_, phi, theta, exp)
    assert W.shape == (4, 4)
    ops = ham(sys_, B0=None)
    for k in range(4):
        out = resfields(*ops, float(phi[k]), float(theta[k]), exp, Options(Threshold=0), sys_)
        Bm, Im, Wm = out[0].numpy(), out[1].numpy(), out[2].numpy()
        allowed = np.argsort(-Im)[:4]
        order_m = allowed[np.argsort(Bm[allowed])]
        order_p = np.argsort(Bl[k].numpy())
        assert np.allclose(Bl[k].numpy()[order_p], Bm[order_m], atol=0.3)
        assert np.allclose(W[k].numpy()[order_p], Wm[order_m], rtol=2e-2)


def test_no_strain_no_widths_change():
    """Unstrained perturbation spectra do not go through the strain summation."""
    sys_kw = {k: v for k, v in _SYS_H.items() if k != 'HStrain'}
    _, a = _run(sys_kw, _EXP_H, [19, 4], 'perturb1')
    _, b = _run(sys_kw, _EXP_H, [19, 4], 'perturb2')
    assert 0 < _rel(a, b) < 0.05


@pytest.mark.parametrize('sys_kw, exp_kw, why', [
    (dict(S=1, g=2.0, D=[300, 30], HStrain=[20, 20, 20]), dict(mwFreq=9.5, Range=[280, 400]), 'zero-field'),
    (dict(S=1, g=2.0, D=[300, 30], lw=1.0), dict(mwFreq=9.5, Range=[280, 400]), 'zero-field'),
    (dict(S=0.5, g=[2.0, 2.1, 2.2], Nucs='1H', A=[[10, 10, 20]], lw=0.5),
     dict(mwFreq=9.5, Range=[300, 350], MolFrame=[0.1, 0.2, 0.3]), 'crystal'),
    (dict(S=0.5, g=[2.0, 2.1, 2.2], Nucs='1H', A=[[10, 10, 20]], lw=10.0),
     dict(Field=330.0, mwRange=[9.0, 10.0]), 'frequency sweep'),
])
def test_matrix_fallback_warns(sys_kw, exp_kw, why):
    """Whatever Method='perturb' cannot do is solved by the matrix solver, and says so."""
    with pytest.warns(UserWarning, match=f"matrix solver.*") as rec:
        pepper(SpinSystem(**sys_kw), Experiment(nPoints=256, **exp_kw),
               Options(GridSize=[7, 2], Verbosity=0, Method='perturb'))
    assert any(why in str(w.message) for w in rec)


def test_user_orientations_and_isotropic_strain():
    """Exp.Orientations and the one-orientation O3 path carry the strain widths too."""
    sys_kw = dict(S=0.5, g=[2.0, 2.05, 2.2], Nucs='1H,31P', A=[[10, 12, 20], [40, 45, 60]],
                  HStrain=[30, 20, 40])
    exp_kw = dict(mwFreq=9.5, Range=[300, 345], nPoints=1024, Harmonic=0,
                  Orientations=[[0.2, 0.7], [1.0, 1.3]])
    _, pt = _run(sys_kw, exp_kw, [7, 2], 'perturb')
    _, mx = _run(sys_kw, exp_kw, [7, 2], 'matrix', Threshold=0)
    assert _rel(pt, mx) < 1e-2
    iso = dict(S=0.5, g=2.05, Nucs='1H,31P', A=[[14, 14, 14], [50, 50, 50]], HStrain=[30, 30, 30])
    exp_iso = dict(mwFreq=9.5, Range=[320, 342], nPoints=1024, Harmonic=0)
    _, pt = _run(iso, exp_iso, [7, 2], 'perturb')
    _, mx = _run(iso, exp_iso, [7, 2], 'matrix', Threshold=0)
    assert _rel(pt, mx) < 1e-2


def test_differentiable_route_warns_for_strain():
    """pepper_autograd has no perturbative strain widths yet: it uses the matrix solver
    for a strained ``perturb`` simulation, and says so; without strain it stays silent."""
    A = torch.tensor([[10.0, 12.0, 30.0]], dtype=torch.float64, requires_grad=True)
    exp = Experiment(mwFreq=9.5, Range=[300, 345], nPoints=256)
    opt = Options(GridSize=[7, 2], Verbosity=0, Method='perturb')
    with pytest.warns(UserWarning, match="pepper_autograd.*strain broadening"):
        pepper(SpinSystem(S=0.5, g=[2.0, 2.05, 2.2], Nucs='1H', A=A, HStrain=[30, 30, 30]), exp, opt)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        pepper(SpinSystem(S=0.5, g=[2.0, 2.05, 2.2], Nucs='1H', A=A, lw=1.0), exp, opt)

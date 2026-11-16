"""EasySpin .mat interoperability (torchspin.easyspin_io) and to_dict/from_dict."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import loadmat, savemat

from torchspin import Experiment, Options, SpinSystem, ham, pepper
from torchspin.easyspin_io import (load_easyspin, save_easyspin, sys_from_easyspin,
                                   exp_from_easyspin, opt_from_easyspin)

REF_FILE = Path(__file__).parent.parent.parent / "tests" / "data" / "ref_pepper_ext.mat"


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def _cu_2n():
    return SpinSystem(
        S=0.5, g=[2.05, 2.06, 2.25], gFrame=[0.1, 0.2, 0.3],
        Nucs='63Cu,14N,14N',
        A=[[50.0, 60.0, 550.0], [40.0, 42.0, 50.0], [41.0, 43.0, 52.0]],
        AFrame=[[0.0, 0.1, 0.0], [0.5, 0.3, 0.2], [1.2, 0.4, -0.3]],
        Q=[[-2.0, 0.3], [1.0, 0.1], [1.1, 0.2]], lw=[0.4, 0.1])


def _triplet():
    return SpinSystem(S=1, g=2.003, D=[900.0, 120.0], DFrame=[0.3, 0.5, 0.0],
                      DStrain=[30.0, 10.0], DStrainCorr=0.3, lwpp=1.2)


def _two_electrons():
    return SpinSystem(S=[0.5, 0.5], g=[[2.00, 2.01, 2.02], [2.05, 2.05, 2.10]],
                      gFrame=[[0, 0, 0], [0.2, 0.4, 0.6]], ee=[-30.0, -30.0, 60.0],
                      eeFrame=[0.1, 0.2, 0.3], ee2=0.5, Nucs='1H',
                      A=[[5.0, 6.0, 7.0, 1.0, 1.0, 2.0]],
                      AFrame=[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], lw=0.8)


def _strains():
    return SpinSystem(S=0.5, g=[2.0, 2.1, 2.2], gStrain=[0.01, 0.02, 0.03],
                      HStrain=[10.0, 20.0, 30.0], Nucs='1H', A=[10.0, 20.0, 30.0],
                      AStrain=[1.0, 2.0, 3.0], gAStrainCorr=-1.0, lw=[0.3, 0.2],
                      weight=0.7)


def _equivalent():
    return SpinSystem(S=0.5, g=2.0, Nucs='1H,14N', n=[4, 2], A=[[5.0], [14.0]],
                      lw=[0.1, 0.0])


def _stevens_misc():
    return SpinSystem(S=2.5, g=2.0, D=[300.0, 30.0],
                      B=[None, [[1.0, 0, 0, 0, 2.0, 0, 0, 0, 0]]],
                      BFrame=[None, [[0.1, 0.2, 0.3]]],
                      tcorr=1e-9, T1=2.0, T2=0.5, lwEndor=0.2)


def _torchspin_only():
    op = torch.diag(torch.tensor([0.5, -0.5], dtype=torch.complex128))
    return SpinSystem(S=0.5, g=2.0, H0Extra=[(3.0, op)], HStrainL=[1.0, 2.0, 3.0])


SYSTEMS = {
    'cu_2n_frames': _cu_2n,
    'triplet_D_E': _triplet,
    'two_electrons_ee': _two_electrons,
    'strains': _strains,
    'equivalent_nuclei': _equivalent,
    'stevens_dynamics': _stevens_misc,
    'torchspin_only': _torchspin_only,
}


def _assert_same_fields(a, b):
    """Every stored field of a equals the one of b (tensors exactly)."""
    da, db = a.to_dict(), b.to_dict()
    assert da == db
    for name in da:
        va, vb = getattr(a, name), getattr(b, name)
        if torch.is_tensor(va):
            assert torch.is_tensor(vb) and va.shape == vb.shape and torch.equal(va, vb), name


def _assert_same_ham(a, b):
    if a.H0Extra is not None or (a.n is not None and any(k > 1 for k in a.n)):
        # torchspin.ham handles these, but the equivalence check is per field above
        pass
    Ha, Hb = ham(a), ham(b)
    for x, y in zip(Ha, Hb):
        assert torch.allclose(x, y, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# to_dict / from_dict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(SYSTEMS))
def test_sys_dict_round_trip(name):
    sys = SYSTEMS[name]()
    d = sys.to_dict()
    d = json.loads(json.dumps(d))           # plain JSON
    back = SpinSystem.from_dict(d)
    _assert_same_fields(sys, back)
    if name != 'equivalent_nuclei':          # ham() needs n = 1
        _assert_same_ham(sys, back)


def test_sys_dict_alternative_fields():
    sys = SpinSystem(S=1, D_=[[600.0, 0.1]], Nucs='1H', A_=[[3.0, 1.0]])
    d = sys.to_dict()
    assert 'D' not in d and 'A' not in d
    _assert_same_fields(sys, SpinSystem.from_dict(d))


def test_sys_dict_detaches_grad():
    g = torch.tensor([2.0, 2.0, 2.1], dtype=torch.float64, requires_grad=True)
    sys = SpinSystem(S=0.5, g=g)
    assert sys.to_dict()['g'] == [[2.0, 2.0, 2.1]]


def test_exp_dict_round_trip():
    exp = Experiment(mwFreq=9.5, CenterSweep=[330.0, 40.0], nPoints=512, ModAmp=0.1,
                     Temperature=10.0, Mode='parallel', SampleFrame=[0.1, 0.2, 0.3],
                     SampleRotation=('x', [0.0, 0.5]))
    d = json.loads(json.dumps(exp.to_dict()))
    assert 'Range' not in d
    back = Experiment.from_dict(d)
    assert back.to_dict() == exp.to_dict()
    assert back.Range == exp.Range


def test_exp_dict_callable_ordering_raises():
    exp = Experiment(mwFreq=9.5, Range=[300, 350], Ordering=lambda b: np.ones_like(b))
    with pytest.raises(TypeError):
        exp.to_dict()


# ---------------------------------------------------------------------------
# .mat round trip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', list(SYSTEMS))
def test_mat_round_trip(tmp_path, name):
    sys = SYSTEMS[name]()
    path = tmp_path / f'{name}.mat'
    save_easyspin(path, Sys=sys)
    out = load_easyspin(path)
    _assert_same_fields(sys, out['Sys'])
    if name != 'equivalent_nuclei':
        _assert_same_ham(sys, out['Sys'])
    assert out['passthrough']['Sys'] == {}


def test_mat_uses_easyspin_conventions(tmp_path):
    path = tmp_path / 'cu.mat'
    save_easyspin(path, Sys=_cu_2n(), Exp=Experiment(mwFreq=9.4, Range=[250, 380], Mode='parallel'),
                  Opt=Options(GridSize=[31, 4], Transitions=[(1, 2), (3, 4)], device='cpu',
                              QuadraticZeeman=True))
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)
    S, E, O = raw['Sys'], raw['Exp'], raw['Opt']
    assert S.Nucs == '63Cu,14N,14N'
    assert np.shape(S.A) == (3, 3) and np.shape(S.AFrame) == (3, 3)
    assert np.shape(S.Q) == (3, 3)
    np.testing.assert_allclose(S.g, [2.05, 2.06, 2.25])
    assert E.mwMode == 'parallel' and E.mwFreq == 9.4
    np.testing.assert_array_equal(O.Transitions, [[1, 2], [3, 4]])   # 1-based, N x 2
    assert 'QuadraticZeeman' not in O._fieldnames                       # torchspin-only
    assert raw['torchspin_extra'].Opt.QuadraticZeeman == 1
    out = load_easyspin(path)
    assert out['Opt'].QuadraticZeeman is True
    assert out['Opt'].Transitions == [(1, 2), (3, 4)]
    assert out['Opt'].GridSize == [31, 4]
    assert out['Exp'].Mode == 'parallel'
    assert out['Exp'].Range == [250.0, 380.0]


def test_mat_stevens_and_ham_fields(tmp_path):
    path = tmp_path / 'b.mat'
    sys = SpinSystem(S=1, Ham={'110': [[1.0, 2.0, 3.0]]})
    save_easyspin(path, Sys=[_stevens_misc(), sys])
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)
    s0, s1 = raw['Sys']
    assert 'B4' in s0._fieldnames and 'B4Frame' in s0._fieldnames and 'B' not in s0._fieldnames
    assert 'Ham110' in s1._fieldnames and 'g' not in s1._fieldnames
    out = load_easyspin(path)
    assert isinstance(out['Sys'], list) and len(out['Sys']) == 2
    _assert_same_fields(_stevens_misc(), out['Sys'][0])
    _assert_same_fields(sys, out['Sys'][1])


def test_load_matlab_style_struct_with_unknown_fields(tmp_path):
    """A struct as MATLAB writes it: EasySpin-only fields go to passthrough."""
    path = tmp_path / 'ml.mat'
    savemat(path, {
        'Sys': {'g': np.array([[2.0, 2.2]]), 'Nucs': '14N', 'A': np.array([[20.0, 95.0]]),
                'J': 5.0, 'B4': np.array([[7.0]]), 'B3': np.array([[1, 2, 3, 4, 5, 6, 7.0]]),
                'lw': np.array([[1.0]])},
        'Exp': {'mwFreq': 9.5, 'Range': np.array([[300.0, 360.0]]), 'nPoints': np.uint16(2048),
                'DerivHarmonic': 1.0},
        'Opt': {'GridSize': 31.0, 'Method': 'perturb', 'Verbosity': 1.0, 'Solver': 'L'},
        'data': np.arange(4.0),
    })
    with pytest.warns(UserWarning, match='passthrough'):
        out = load_easyspin(path)
    s = out['Sys']
    assert s.S == [0.5]
    assert s.g.tolist() == [[2.0, 2.0, 2.2]]
    assert s.A.tolist() == [[20.0, 20.0, 95.0]]
    assert s.B[1].tolist() == [[0, 0, 0, 0, 7.0, 0, 0, 0, 0]]  # one-column B4 -> q = 0
    assert set(out['passthrough']['Sys']) == {'J', 'B3'}
    assert out['passthrough']['Exp'] == {'DerivHarmonic': 1.0}
    assert set(out['passthrough']['Opt']) == {'Solver'}
    assert out['Exp'].nPoints == 2048 and isinstance(out['Exp'].nPoints, int)
    assert out['Opt'].GridSize == 31 and out['Opt'].Method == 'perturb'
    assert out['data'] == [0.0, 1.0, 2.0, 3.0]


def test_pepper_identical_after_round_trip(tmp_path):
    sys = SpinSystem(S=0.5, g=[2.0, 2.05, 2.2], gFrame=[0.2, 0.3, 0.1],
                     Nucs='1H', A=[[10.0, 15.0, 40.0]], AFrame=[0.0, 0.5, 0.0], lw=[0.8, 0.2])
    exp = Experiment(mwFreq=9.5, Range=[300.0, 345.0], nPoints=256)
    opt = Options(GridSize=[10, 2])
    path = tmp_path / 'p.mat'
    save_easyspin(path, Sys=sys, Exp=exp, Opt=opt)
    out = load_easyspin(path)
    B0, s0 = pepper(sys, exp, opt)
    B1, s1 = pepper(out['Sys'], out['Exp'], out['Opt'])
    assert torch.equal(torch.as_tensor(B0), torch.as_tensor(B1))
    assert torch.equal(torch.as_tensor(s0), torch.as_tensor(s1))


# ---------------------------------------------------------------------------
# MATLAB-generated reference
# ---------------------------------------------------------------------------

def test_matlab_reference_case_matches_validation_builder():
    """ref_pepper_ext.mat (MATLAB) case 'frame_axial_g_perp_A': the system,
    experiment and options built by easyspin_io match the ones the existing
    validation test builds, and pepper reproduces EasySpin's spectrum."""
    if not REF_FILE.exists():
        pytest.skip(f"Reference data not found: {REF_FILE}")
    from torchspin.tests.test_pepper_matlab_validation_ext import (
        sys_from_mat, exp_from_mat, opt_from_mat)
    sq = loadmat(REF_FILE, squeeze_me=True, struct_as_record=False)
    case = {str(c.name): c for c in np.atleast_1d(sq['cases'])}['frame_axial_g_perp_A']
    raw = loadmat(REF_FILE, squeeze_me=False, struct_as_record=False)
    items = [c.reshape(-1)[0] if isinstance(c, np.ndarray) else c for c in raw['cases'].reshape(-1)]
    rcase = [c for c in items if str(c.name[0]) == 'frame_axial_g_perp_A'][0]
    sys, pt = sys_from_easyspin(rcase.Sys[0, 0])
    exp, _ = exp_from_easyspin(rcase.Exp[0, 0])
    opt, _ = opt_from_easyspin(rcase.Opt[0, 0])
    assert pt == {}
    ref_sys = sys_from_mat(case.Sys)
    _assert_same_ham(sys, ref_sys)
    assert torch.equal(sys.AFrame, ref_sys.AFrame) and sys.lw == ref_sys.lw
    ref_exp = exp_from_mat(case.Exp)
    assert exp.Range == ref_exp.Range and exp.nPoints == ref_exp.nPoints
    assert exp.mwFreq == ref_exp.mwFreq
    # squeeze_me structs (as the validation tests load them) work too
    sys_sq, _ = sys_from_easyspin(case.Sys)
    _assert_same_ham(sys_sq, ref_sys)
    _, spc = pepper(sys, exp, opt_from_mat(case.Opt))
    spc = np.asarray(spc, dtype=float)
    ref = np.asarray(case.spc, dtype=float)
    cos = float(spc @ ref / (np.linalg.norm(spc) * np.linalg.norm(ref)))
    assert cos > 0.998

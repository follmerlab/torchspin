"""eprsave names (B160), saffron batches (B167), ml templates (B168), salt with D, large A and crystals (B169, B170)."""
import warnings

import numpy as np
import pytest
import torch

from torchspin import Experiment, Options, SpinSystem, eprload, eprsave, pepper, salt
from torchspin import ml
from torchspin.endorfrq import endorfrq


# ---- eprsave --------------------------------------------------------------------------------
def test_eprsave_keeps_dots_in_names(tmp_path):
    x = np.linspace(300., 350., 32)
    for k, name in enumerate(('cu_4.2K', 'cu_4.9K')):
        eprsave(tmp_path / name, x, np.full(32, k + 1.0))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['cu_4.2K.DSC', 'cu_4.2K.DTA', 'cu_4.9K.DSC', 'cu_4.9K.DTA']
    for k, name in enumerate(('cu_4.2K', 'cu_4.9K')):
        assert np.allclose(eprload(str(tmp_path / f'{name}.DTA'))[1], k + 1.0)


@pytest.mark.parametrize('ext', ['.DTA', '.dsc'])
def test_eprsave_replaces_its_own_extensions(tmp_path, ext):
    eprsave(tmp_path / f'a.b{ext}', np.linspace(0., 1., 4), np.ones(4))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['a.b.DSC', 'a.b.DTA']


# ---- batch ----------------------------------------------------------------------------------
def test_batch_saffron_weights():
    """saffron does not apply Sys.weight to a single system; the sum must still use it once."""
    from torchspin.batch import batch_simulate
    from torchspin.saffron import PulseExperiment, SaffronOptions, saffron
    exp = PulseExperiment(Sequence='2pESEEM', Field=350., dt=0.01, nPoints=32, tau=0.1)
    opt = SaffronOptions(GridSize=7)
    mk = lambda a, **k: SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[a, a, 3 * a], **k)
    total = batch_simulate('saffron', [mk(2.), mk(4., weight=3.)], exp, opt, return_individual=False)[1]
    y = [torch.as_tensor(saffron(mk(a), exp, opt)[1]) for a in (2., 4.)]
    assert torch.allclose(torch.as_tensor(total).to(torch.complex128), (y[0] + 3 * y[1]).to(torch.complex128))


# ---- ml -------------------------------------------------------------------------------------
@pytest.mark.parametrize('extra', [
    dict(S=1, D=[900., 60.], initState=([0.7, 0.2, 0.1], 'xyz')),
    dict(S=0.5, Nucs='1H', A=[10., 10., 40.], gnscale=[0.5]),
    dict(S=0.5, gStrain=[0.01, 0.01, 0.02]),
])
def test_simulate_batch_keeps_every_template_field(extra):
    template = SpinSystem(g=[2.0, 2.01, 2.03], lwpp=1.0, **extra)
    exp = Experiment(mwFreq=9.5, Range=[280., 400.], nPoints=256)
    opt = Options(GridSize=[15, 2])
    spec = ml.ParamSpec({'g': [(1.9, 2.1)] * 3})
    y = ml.simulate_batch('pepper_nograd', template, exp, opt, spec, spec.pack(template).unsqueeze(0))[1]
    ref = torch.as_tensor(pepper(template, exp, opt)[1])
    assert torch.allclose(y[0], ref, rtol=0, atol=1e-10 * float(ref.abs().max()))


def test_template_kwargs_rebuild_alternative_fields():
    template = SpinSystem(S=1, g=2.0, D_=[900., 0.1], lwpp=1.0)
    rebuilt = SpinSystem(**ml._template_kwargs(template))
    assert torch.equal(rebuilt.D, template.D)


# ---- salt -----------------------------------------------------------------------------------
def _salt(sys, exp=None, **kw):
    kw = dict(freq_range=(2., 40.), n_points=1901, lw_mhz=0.2) | kw
    opt = kw.pop('opt', None) or Options(GridSize=[19, 3])
    return tuple(np.asarray(v) for v in salt(sys, exp or Experiment(Field=340., mwFreq=9.5), opt, **kw))


@pytest.mark.parametrize('S,D', [(1, 200.), (1, 2000.), (1.5, 500.), (2.5, 30000.)])
def test_salt_includes_the_zero_field_splitting(S, D):
    sys = SpinSystem(S=S, g=2.0, D=[D, 0.], Nucs='1H', A=[3., 3., 9.])
    y = _salt(sys)[1]
    exact = _salt(sys, opt=Options(GridSize=[19, 3], Enhancement=False, Transitions='all'))[1]
    assert np.abs(y).max() > 0
    assert np.abs(y - exact).max() < 0.02 * np.abs(exact).max()


def test_salt_large_hyperfine_line_positions():
    """13C with A = 210 MHz: the second-order shift is about 1 MHz."""
    sys = SpinSystem(S=0.5, g=2.0, Nucs='13C', A=[210., 210., 210.])
    x, y = _salt(sys, freq_range=(90., 120.), n_points=6001, lw_mhz=0.05)
    lines = np.asarray(endorfrq(sys, 340., 0., 0.)[0])
    for f in lines[(lines > 91) & (lines < 119)]:
        near = np.abs(x - f) < 0.02
        assert y[near].max() > 0.3 * y.max()


def test_salt_method_does_not_depend_on_the_line_width():
    sys = SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[5., 8., 12.])
    y = [_salt(sys, lw_mhz=lw, n_points=1901)[1] for lw in (0., 0.03)]     # both below two increments
    assert np.array_equal(y[0], y[1])


@pytest.mark.parametrize('mol_frame', [[0., 0., 0.], [0.3, 0.8, 0.2]])
def test_salt_single_crystal(mol_frame):
    from torchspin.sitetransforms import crystal_orientations
    sys = SpinSystem(S=0.5, g=[2.0, 2.05, 2.1], Nucs='1H', A=[2., 3., 6.])
    exp = Experiment(Field=340., mwFreq=9.5, CrystalSymmetry='P212121', MolFrame=mol_frame)
    x, y = _salt(sys, exp, freq_range=(8., 22.), n_points=7001, lw_mhz=0.02)
    lines = []
    for phi, theta, _ in crystal_orientations(None, 'P212121', mol_frame):
        lines += list(np.asarray(endorfrq(sys, 340., phi, theta)[0]))
    lines = np.array(lines)
    assert all(y[np.abs(x - f) < 0.006].max() > 0.1 * y.max() for f in lines)
    away = np.abs(x[:, None] - lines[None, :]).min(axis=1) > 0.05
    assert np.abs(y[away]).max() < 1e-6 * y.max()


def test_salt_crystal_average_over_directions_is_the_powder():
    from torchspin import sphgrid
    sys = SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[2., 2., 6.])
    theta = np.arccos((np.arange(400) + 0.5) / 400)
    frames = [[0., t, 0.] for t in theta]
    crystal = _salt(sys, Experiment(Field=340., mwFreq=9.5, CrystalSymmetry='P1', SampleFrame=frames),
                    freq_range=(8., 22.), n_points=701, lw_mhz=0.3)[1]
    powder = _salt(sys, freq_range=(8., 22.), n_points=701, lw_mhz=0.3, opt=Options(GridSize=[61, 3]))[1]
    assert np.abs(crystal - powder).max() < 0.01 * powder.max()


def test_salt_crystal_gradient():
    exp = Experiment(Field=340., mwFreq=9.5, MolFrame=[0.3, 0.8, 0.2])
    w = torch.linspace(-1., 1., 701, dtype=torch.float64)

    def loss(a):
        return (salt(SpinSystem(S=0.5, g=2.0, Nucs='1H', A=a), exp, Options(), freq_range=(8., 22.), n_points=701,
                     lw_mhz=0.4)[1] * w).sum()
    a0 = torch.tensor([[2., 3., 6.]], dtype=torch.float64)
    a = a0.clone().requires_grad_()
    grad = torch.autograd.grad(loss(a), a)[0]
    fd = torch.tensor([float(loss(a0 + h) - loss(a0 - h)) / 2e-4 for h in 1e-4 * torch.eye(3, dtype=torch.float64)[:, None]])
    assert torch.allclose(grad[0], fd.to(grad), rtol=1e-4, atol=1e-6 * float(fd.abs().max()))


def test_salt_unsupported_sample_inputs():
    sys = SpinSystem(S=0.5, g=2.0, Nucs='1H', A=[2., 2., 6.])
    with pytest.raises(NotImplementedError, match='Ordering'):
        salt(sys, Experiment(Field=340., mwFreq=9.5, Ordering=1.0))
    with pytest.warns(UserWarning, match='SampleFrame has no effect'):
        _salt(sys, Experiment(Field=340., mwFreq=9.5, SampleFrame=[0., 1., 0.]))

"""Parameters given as CUDA tensors (B155): same spectra and gradients as from the CPU.

The simulators failed with "Expected all tensors to be on the same device". CI has no GPU: there only the
helper is tested; run this file on a CUDA machine for the rest.
"""
import pytest
import torch

from torchspin import (Experiment, Options, SpinSystem, chili, differentiable_spectrum, garlic, pepper,
                       pepper_autograd, salt)
from torchspin.autograd import inputs_to_cpu
from torchspin.saffron import PulseExperiment, SaffronOptions, saffron

D = torch.float64
G, A = [2.049, 2.081, 2.248], [50., 70., 515.]
CU = dict(S=0.5, Nucs='63Cu')
X = Experiment(mwFreq=9.5, Range=[260, 360], nPoints=512)
S1 = Experiment(mwFreq=9.5, Range=[260, 420], nPoints=512)


def _powder(params, fixed, exp=X, sim=pepper, **opt):
    return params, lambda p, dev: sim(SpinSystem(**p, **fixed), exp,
                                      Options(GridSize=[21, 4], Verbosity=0, device=dev, **opt))[1]


def _two(p, dev):
    return pepper([SpinSystem(S=0.5, g=p['g1'], lwpp=2.), SpinSystem(S=0.5, g=p['g2'], lwpp=1., weight=p['w'])],
                  Experiment(mwFreq=9.5, Range=[290, 350], nPoints=512),
                  Options(GridSize=[21, 4], Verbosity=0, device=dev))[1]


CASES = {
    'g-A-lwpp': _powder(dict(g=G, A=A, lwpp=[2., 0.]), CU),
    'pepper_autograd': _powder(dict(g=G, A=A, lwpp=[2., 0.]), CU, sim=pepper_autograd),
    'HStrain': _powder(dict(g=G, A=A, HStrain=[65., 65., 85.]), CU),
    'gStrain-AStrain': _powder(dict(g=G, A=A, gStrain=[.005, .005, .01], AStrain=[5., 5., 20.]), dict(CU, lwpp=2.)),
    'frames': _powder(dict(g=G, A=A, gFrame=[.1, .2, .3], AFrame=[.1, .3, .2]), dict(CU, lwpp=2.)),
    'D-DFrame': _powder(dict(g=[2., 2.01, 2.02], D=[1500., 200.], DFrame=[.1, .3, .2]), dict(S=1, lwpp=1.5), S1),
    'Q': _powder(dict(g=[2., 2.01, 2.02], A=[20., 30., 90.], Q=[-1., -.5, 1.5]), dict(S=0.5, Nucs='14N', lwpp=.5)),
    'isotopologues': _powder(dict(g=G, A=A), dict(S=0.5, Nucs='Cu', lwpp=2.)),
    'perturb2': _powder(dict(g=G, A=A, lwpp=[2., 0.]), CU, Method='perturb2'),
    'components': (dict(g1=G, g2=[2.009, 2.006, 2.002], w=.3), _two),
    'garlic': (dict(g=2.006, A=44., lwpp=[.1, 0.]), lambda p, dev: garlic(
        SpinSystem(S=0.5, Nucs='14N', **p), Experiment(mwFreq=9.5, Range=[334, 344], nPoints=512),
        Options(device=dev))[1]),
    'chili': (dict(g=[2.008, 2.006, 2.002], A=[16., 16., 95.]), lambda p, dev: chili(
        SpinSystem(S=0.5, Nucs='14N', tcorr=3e-9, lw=.1, **p),
        Experiment(mwFreq=9.5, Range=[330, 346], nPoints=256), Options(Verbosity=0, device=dev))[1]),
    'salt': (dict(g=[2., 2.01, 2.02], A=[2., 3., 8.]), lambda p, dev: salt(
        SpinSystem(S=0.5, Nucs='1H', lwEndor=.2, **p), Experiment(mwFreq=9.5, Field=339., nPoints=256),
        Options(GridSize=[21, 4], Verbosity=0, device=dev), freq_range=(8, 21))[1]),
    'saffron': (dict(A=[2., 2., 6.]), lambda p, dev: saffron(
        SpinSystem(S=0.5, Nucs='1H', g=torch.tensor([2., 2., 2.], dtype=D, device=p['A'].device), **p),
        PulseExperiment(Sequence='2pESEEM', Field=350., dt=.01, nPoints=128, tau=.1),
        SaffronOptions(GridSize=15, device=dev))[1].real),
    'differentiable_spectrum': (dict(g=[2.009, 2.006, 2.002]), lambda p, dev: differentiable_spectrum(
        p['g'], mwFreq_GHz=9.5, B_range=(330, 350), nPoints=256, lw_mT=1.0, GridSize=21, device=dev)[1]),
}


def _run(case, where, dev, grad):
    params, sim = CASES[case]
    p = {k: torch.tensor(v, dtype=D, device=where, requires_grad=grad) for k, v in params.items()}
    y = torch.as_tensor(sim(p, dev))        # saffron returns NumPy without grad
    if grad:
        n = y.numel()
        v = torch.linspace(-1, 1, n, dtype=D).cos() * torch.arange(n).remainder(7)
        (y.flatten() * v.to(y.device)).sum().backward()
        assert all(t.grad.device == t.device for t in p.values())
    return y.detach().cpu(), {k: t.grad.cpu() for k, t in p.items()} if grad else {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('dev', ['cuda', 'cpu'])
@pytest.mark.parametrize('grad', [False, True], ids=['value', 'grad'])
@pytest.mark.parametrize('case', CASES)
def test_cuda_parameters_equal_cpu_parameters(case, grad, dev):
    y0, g0 = _run(case, 'cpu', 'cpu', grad)
    y1, g1 = _run(case, 'cuda', dev, grad)
    assert float(y0.abs().max()) > 0
    assert (y1 - y0).abs().max() <= 1e-9 * y0.abs().max()
    for k in g0:
        assert (g1[k] - g0[k]).abs().max() <= 1e-7 * g0[k].abs().max(), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_grid_symmetry_keeps_the_parameterization_on_cuda():
    from torchspin.hamsymm import grid_symmetry
    for dev in ('cpu', 'cuda'):
        gp, gz = (torch.tensor(v, dtype=D, device=dev, requires_grad=True) for v in (2.05, 2.25))
        sym, R = grid_symmetry(SpinSystem(S=0.5, g=torch.stack([gp, gp, gz])))
        assert sym == 'Dinfh' and R.device.type == 'cpu'


def test_inputs_on_the_cpu_are_returned_as_they_are():
    s = SpinSystem(g=torch.tensor(G, dtype=D, requires_grad=True), A=A, **CU)
    assert inputs_to_cpu(s) is s and inputs_to_cpu(X) is X
    lst = [s, s]
    assert inputs_to_cpu(lst) is lst and inputs_to_cpu(None) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_inputs_to_cpu_copies_and_keeps_the_graph():
    g = torch.tensor(G, dtype=D, device='cuda', requires_grad=True)
    s = SpinSystem(g=g, A=A, **CU)
    c = inputs_to_cpu(s)
    assert c is not s and s.g.device.type == 'cuda' and c.g.device.type == 'cpu'
    c.g.sum().backward()
    assert torch.equal(g.grad, torch.ones_like(g))

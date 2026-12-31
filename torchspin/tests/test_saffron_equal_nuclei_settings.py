"""Two equal nuclei take a propagator route when a gradient is wanted.  It has to respect every
setting that the ordinary route does: the same signal, and the derivative of that signal."""
import pytest
import torch

import torchspin as ts

W = torch.float64
SETTINGS = {
    'plain': {}, 'relaxation': dict(T1=2.0, T2=1.0), 'gnscale': dict(gnscale=[1.1, 1.1]),
    'HStrain': dict(HStrain=[30.0, 30.0, 60.0]), 'weight': dict(weight=0.5),
    'shielding': dict(sigma=[[0.9, 0.9, 1.1]] * 2), 'equivalent': dict(Nucs='1H', n=[2]),
    'together': dict(T1=2.0, T2=1.0, gnscale=[1.1, 1.1], HStrain=[30.0, 30.0, 60.0], weight=0.5),
}
SEQUENCES = {'2pESEEM': dict(nPoints=24), '3pESEEM': dict(nPoints=24, T=0.1),
             'HYSCORE': dict(nPoints=[10, 10], t1=0.1, t2=0.1)}


def signal(scale, name, sequence, product):
    system = {'Nucs': '1H,1H', **SETTINGS[name]}
    A = torch.tensor([[2.0, 3.0, 8.0]] * (1 if name == 'equivalent' else 2), dtype=W) * scale
    exp = ts.PulseExperiment(Field=340.0, Sequence=sequence, dt=0.02, tau=0.12, mwFreq=9.7, ExciteWidth=60.0,
                             **SEQUENCES[sequence])
    options = ts.SaffronOptions(GridSize=6, TimeDomain=True, ProductRule=product)
    return torch.as_tensor(ts.saffron(ts.SpinSystem(S=0.5, g=[2.0, 2.05, 2.2], A=A, **system), exp, options)[1])


@pytest.mark.parametrize('product', [False, True])
@pytest.mark.parametrize('sequence', SEQUENCES)
@pytest.mark.parametrize('name', SETTINGS)
def test_gradient_route_has_the_same_signal_and_its_derivative(name, sequence, product):
    p = torch.tensor(1.0, dtype=W, requires_grad=True)
    y = signal(p, name, sequence, product)
    plain = signal(torch.tensor(1.0, dtype=W), name, sequence, product)
    assert torch.allclose(y.detach(), plain, rtol=0, atol=1e-11 * float(plain.abs().max()))

    w = torch.linspace(1, 2, y.numel(), dtype=W).reshape(y.shape)
    (y.real * w).sum().backward()
    h = 1e-5
    up, down = ((signal(torch.tensor(1.0 + d, dtype=W), name, sequence, product).real * w).sum() for d in (h, -h))
    assert float(p.grad) == pytest.approx(float(up - down) / (2 * h), rel=1e-6)

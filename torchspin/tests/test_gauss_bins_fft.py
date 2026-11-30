"""Fourier route for broad bin-integrated Gaussians (``pepper._gauss_bins_fft``):
same values and gradients as the erf kernel it replaces for strain-broadened lines."""
import math
import sys

import numpy as np
import pytest
import torch

import torchspin.pepper  # noqa: F401  (the name ``torchspin.pepper`` is rebound to the function)
from torchspin.pepper_autograd import gaussian_bins_t

P = sys.modules['torchspin.pepper']
_FWHM = math.sqrt(8.0 * math.log(2.0))


@pytest.fixture
def erf_only():
    """Call a function with the Fourier route switched off (erf kernel only)."""
    def _run(fn, *a, **k):
        prev = P._GAUSS_FFT
        P._GAUSS_FFT = False
        try:
            return fn(*a, **k)
        finally:
            P._GAUSS_FFT = prev
    return _run


def _lines(n_lines, n, dx, lo_bins, hi_bins, seed=0, margin=0.3):
    rng = np.random.default_rng(seed)
    x = torch.arange(n, dtype=torch.float64) * dx + 300.0
    span = (n - 1) * dx
    pos = 300.0 + rng.uniform(-margin * span, (1 + margin) * span, n_lines)   # some lines off the axis
    fwhm = np.exp(rng.uniform(np.log(lo_bins), np.log(hi_bins), n_lines)) * dx * _FWHM
    amp = rng.normal(size=n_lines)                                            # both signs (emissive lines)
    return x, pos, fwhm, amp


@pytest.mark.parametrize('n,dx,lo,hi,n_lines', [
    (4224, 0.0405, 15.0, 95.0, 5000),     # strained Cu(II) powder: σ of 15-95 bins
    (1024, 0.1, 3.0, 100.0, 3000),        # down to the narrowest lines the route takes
    (512, 0.02, 0.2, 60.0, 2000),         # mixed with lines that stay on the erf kernel
    (300, 1.0, 20.0, 20.0, 40),           # one width only (a single class)
    (257, 0.5, 5.0, 40.0, 33),            # just above the minimum number of lines
])
def test_matches_erf_kernel(erf_only, n, dx, lo, hi, n_lines):
    x, pos, fwhm, amp = _lines(n_lines, n, dx, lo, hi)
    y = P._gaussian_bins(x, pos, fwhm, amp, dx / 100)
    ref = erf_only(P._gaussian_bins, x, pos, fwhm, amp, dx / 100)
    assert float((y - ref).abs().max() / ref.abs().max()) < 1e-11


def test_route_is_taken_and_area_is_conserved(monkeypatch):
    calls = []
    orig = P._gauss_bins_fft
    monkeypatch.setattr(P, '_gauss_bins_fft', lambda *a, **k: calls.append(a[0].numel()) or orig(*a, **k))
    n, dx = 2000, 0.05
    x = torch.arange(n, dtype=torch.float64) * dx + 300.0
    rng = np.random.default_rng(1)
    pos = 300.0 + rng.uniform(0.45, 0.55, 500) * (n - 1) * dx      # well inside the axis
    fwhm = rng.uniform(10, 30, 500) * dx
    amp = rng.uniform(0.5, 1.5, 500)
    y = P._gaussian_bins(x, pos, fwhm, amp, dx / 100)
    assert calls == [500]
    assert abs(float(y.sum()) - amp.sum()) < 1e-12 * amp.sum()


def test_lines_off_the_axis_and_very_broad_lines(erf_only):
    """Lines whose window misses the axis add nothing; lines broader than the axis
    (window longer than the axis) stay on the erf kernel."""
    n, dx = 400, 0.1
    x = torch.arange(n, dtype=torch.float64) * dx + 300.0
    rng = np.random.default_rng(2)
    pos = np.concatenate([rng.uniform(310, 330, 100), np.full(50, 900.0), rng.uniform(300, 340, 20)])
    fwhm = np.concatenate([rng.uniform(1, 3, 100), np.full(50, 2.0), np.full(20, 400.0)])
    amp = np.ones(170)
    y = P._gaussian_bins(x, pos, fwhm, amp, dx / 100)
    ref = erf_only(P._gaussian_bins, x, pos, fwhm, amp, dx / 100)
    assert float((y - ref).abs().max() / ref.abs().max()) < 1e-11


def test_gradients_match_erf_kernel(erf_only):
    x, pos, fwhm, amp = _lines(400, 600, 0.05, 2.0, 60.0, seed=3)
    w = torch.from_numpy(np.random.default_rng(4).normal(size=600))

    def grads():
        t = [torch.tensor(v, requires_grad=True) for v in (pos, fwhm, amp)]
        (gaussian_bins_t(x, *t, 0.05 / 100) * w).sum().backward()
        return [v.grad for v in t]
    for g, g_ref in zip(grads(), erf_only(grads)):
        assert float((g - g_ref).abs().max() / g_ref.abs().max()) < 1e-10


def test_gradcheck_and_second_derivatives():
    rng = np.random.default_rng(5)
    x = torch.arange(120, dtype=torch.float64) * 0.1 + 300.0
    pos = torch.tensor(rng.uniform(302, 310, 40), requires_grad=True)
    fwhm = torch.tensor(rng.uniform(1.0, 4.0, 40), requires_grad=True)
    amp = torch.tensor(rng.normal(size=40), requires_grad=True)

    def f(p, fw, a):
        return gaussian_bins_t(x, p, fw, a, 1e-3)
    assert torch.autograd.gradcheck(f, (pos, fwhm, amp), eps=1e-6, atol=1e-7, rtol=1e-6)
    assert torch.autograd.gradgradcheck(f, (pos, fwhm, amp), eps=1e-6, atol=1e-6, rtol=1e-5)

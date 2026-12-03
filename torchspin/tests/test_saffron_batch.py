"""saffron: the batched orientation path equals the per-orientation loop.

Predefined sequences of an S = 1/2 system without the product rule are computed
for all orientations at once (``torchspin.saffron_batch``).  The loop it replaces
is still the reference implementation (and serves S > 1/2, ProductRule, ENDOR
and custom sequences), so every case here runs both and compares the whole
time-domain signal.
"""
import time

import numpy as np
import pytest
import torch

from torchspin import PulseExperiment, SaffronOptions, SpinSystem, saffron
from torchspin import saffron_batch

_FE = dict(S=0.5, g=[1.96, 2.01, 2.05], HStrain=[150., 90., 100.], Nucs="57Fe",
           A=[[6, -4.2, 4.2]], AFrame=[[-0.35, 1.05, 0.52]])
_N14 = dict(S=0.5, g=[2.0, 2.05, 2.2], Nucs="14N", A=[[3.0, 3.5, 5.0]],
            Q=[[-0.4, -0.6, 1.0]], QFrame=[[0.2, 0.4, 0.0]])
_TWO = dict(S=0.5, g=[2.0, 2.02, 2.1], Nucs="1H,14N", A=[[2.0, 2.5, 6.0], [1.0, 1.2, 2.0]],
            AFrame=[[0.1, 0.6, 0.0], [0.0, 0.3, 0.2]], Q=[[0, 0, 0], [-0.3, -0.5, 0.8]])

_HYSCORE = dict(Sequence="HYSCORE", tau=0.1, dt=0.012, nPoints=48, t1=0.04, t2=0.04)

CASES = {
    'hyscore': (_FE, dict(Field=1211.6, **_HYSCORE), dict(GridSize=19)),
    'hyscore_orisel': (_FE, dict(Field=1211.6, mwFreq=34.142, ExciteWidth=1000 / 12, **_HYSCORE),
                       dict(GridSize=19)),
    'hyscore_orisel_narrow': ({**_FE, 'HStrain': [10., 10., 10.]},
                              dict(Field=1211.6, mwFreq=34.142, ExciteWidth=20.0, **_HYSCORE),
                              dict(GridSize=19)),
    'hyscore_14N': (_N14, dict(Field=345.0, **{**_HYSCORE, 't1': 0.0, 't2': 0.0, 'nPoints': [40, 32],
                                                 'dt': [0.016, 0.020]}), dict(GridSize=11)),
    'hyscore_two_nuclei': (_TWO, dict(Field=345.0, **{**_HYSCORE, 'nPoints': 32}), dict(GridSize=9)),
    'hyscore_expand0': (_FE, dict(Field=1211.6, **_HYSCORE), dict(GridSize=11, Expand=0)),
    '2p': (_N14, dict(Field=345.0, Sequence="2pESEEM", dt=0.010, nPoints=128), dict(GridSize=15)),
    '2p_tau': (_N14, dict(Field=345.0, Sequence="2pESEEM", dt=0.010, nPoints=128, tau=0.12),
               dict(GridSize=15)),
    '3p': (_N14, dict(Field=345.0, Sequence="3pESEEM", dt=0.010, nPoints=128, tau=0.136),
           dict(GridSize=15)),
    '3p_T': (_TWO, dict(Field=345.0, Sequence="3pESEEM", dt=0.010, nPoints=128, tau=0.136, T=0.08),
             dict(GridSize=9)),
    '4p': (_N14, dict(Field=345.0, Sequence="4pESEEM", dt=0.010, nPoints=128, tau=0.136),
           dict(GridSize=15)),
    '4p_T': (_FE, dict(Field=1211.6, Sequence="4pESEEM", dt=0.010, nPoints=128, tau=0.136, T=0.05,
                       mwFreq=34.142, ExciteWidth=100.0), dict(GridSize=15)),
    'crystal': (_N14, dict(Field=345.0, Sequence="3pESEEM", dt=0.010, nPoints=64, tau=0.136,
                           CrystalSymmetry='P212121', MolFrame=[0.2, 0.5, 0.9]), dict()),
    'no_nuclei': (dict(S=0.5, g=[2.0, 2.1, 2.2]),
                  dict(Field=345.0, Sequence="3pESEEM", dt=0.010, nPoints=32, tau=0.136), dict(GridSize=7)),
}


def _both(sys_kw, exp_kw, opt_kw, monkeypatch):
    out = []
    for enabled in (True, False):
        monkeypatch.setattr(saffron_batch, 'ENABLED', enabled)
        _, sig, info = saffron(SpinSystem(**sys_kw), PulseExperiment(**exp_kw), SaffronOptions(**opt_kw))
        out.append((np.asarray(sig), np.asarray(info['fd'])))
    return out


@pytest.mark.parametrize('name', sorted(CASES))
def test_batch_equals_loop(name, monkeypatch):
    (td_b, fd_b), (td_l, fd_l) = _both(*CASES[name], monkeypatch)
    assert td_b.shape == td_l.shape
    scale = np.abs(td_l).max()
    if name == 'no_nuclei':
        assert scale == 0 and np.abs(td_b).max() == 0
        return
    assert scale > 0
    assert np.abs(td_b - td_l).max() <= 1e-10 * scale
    assert np.abs(fd_b - fd_l).max() <= 1e-10 * np.abs(fd_l).max()


def test_orientation_selection_skips_orientations():
    """A narrow excitation band leaves most of the grid out; the batch has to drop the
    same orientations as the loop (the weights differ by many orders otherwise)."""
    sys_kw, exp_kw, _ = CASES['hyscore_orisel_narrow']
    sys_ = SpinSystem(**sys_kw)
    _, wide, _ = saffron(sys_, PulseExperiment(**{**exp_kw, 'ExciteWidth': 1e6}), SaffronOptions(GridSize=19))
    _, narrow, _ = saffron(sys_, PulseExperiment(**exp_kw), SaffronOptions(GridSize=19))
    assert 0 < np.abs(narrow).max() < 0.5 * np.abs(wide).max()


def test_small_chunks_give_the_same_signal(monkeypatch):
    sys_kw, exp_kw, opt_kw = CASES['hyscore_two_nuclei']
    ref = saffron(SpinSystem(**sys_kw), PulseExperiment(**exp_kw), SaffronOptions(**opt_kw))[1]
    monkeypatch.setattr(saffron_batch, '_CHUNK_ELEMENTS', 6 ** 4 * 3)      # three orientations per chunk
    out = saffron(SpinSystem(**sys_kw), PulseExperiment(**exp_kw), SaffronOptions(**opt_kw))[1]
    assert np.abs(out - ref).max() <= 1e-12 * np.abs(ref).max()


def test_loop_still_serves_the_other_paths(monkeypatch):
    """ProductRule and S > 1/2 do not enter the batch: disabling it changes nothing."""
    cases = [(_TWO, dict(Field=345.0, Sequence="3pESEEM", dt=0.010, nPoints=64, tau=0.136),
              dict(GridSize=7, ProductRule=True)),
             (dict(S=1, g=2.0, D=[300., 30.], Nucs="1H", A=[[2.0, 2.0, 5.0]]),
              dict(Field=345.0, Sequence="2pESEEM", dt=0.010, nPoints=64, mwFreq=9.7, ExciteWidth=200.0),
              dict(GridSize=7))]
    for case in cases:
        (td_b, _), (td_l, _) = _both(*case, monkeypatch)
        assert np.array_equal(td_b, td_l)


def test_batch_is_faster_than_loop(monkeypatch):
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        sys_ = SpinSystem(**_FE)
        pe = PulseExperiment(Field=1211.6, mwFreq=34.142, ExciteWidth=1000 / 12, **{**_HYSCORE, 'nPoints': 128})
        times = {}
        for enabled in (True, False):
            monkeypatch.setattr(saffron_batch, 'ENABLED', enabled)
            best = float('inf')
            for _ in range(2):
                t0 = time.perf_counter()
                saffron(sys_, pe, SaffronOptions(GridSize=31))
                best = min(best, time.perf_counter() - t0)
            times[enabled] = best
    finally:
        torch.set_num_threads(torch_threads)
    assert times[True] * 3 < times[False]

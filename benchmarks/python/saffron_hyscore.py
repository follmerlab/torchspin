"""saffron, predefined sequences in the default (frequency-binned) mode.

Up to torchspin 0.9.41 the fast algorithm looped over the orientations of the
powder grid in Python: two 2 x 2 eigendecompositions, a handful of small matrix
products and one peak accumulation per orientation and pathway.  A HYSCORE
simulation of one 57Fe on a 1891-orientation grid took 0.9 s, independent of
the number of points.  ``torchspin.saffron_batch`` does the same arithmetic for
all orientations at once.

The per-orientation loop is still in the code (``saffron_batch.ENABLED = False``),
so this script times both and reports their difference.

Usage::

    python benchmarks/python/saffron_hyscore.py
    python benchmarks/python/saffron_hyscore.py --threads 8 --grid 91
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torchspin
from torchspin import PulseExperiment, SaffronOptions, SpinSystem, saffron, saffron_batch

SYS_FE = dict(S=0.5, g=[1.96, 2.01, 2.05], HStrain=[150., 90., 100.], Nucs='57Fe',
              A=[[6, -4.2, 4.2]], AFrame=[[-0.35, 1.05, 0.52]])
SYS_N = dict(S=0.5, g=[2.0, 2.05, 2.2], Nucs='14N', A=[[3.0, 3.5, 5.0]], Q=[[-0.4, -0.6, 1.0]])
Q_BAND = dict(Field=1211.6, mwFreq=34.142, ExciteWidth=1000 / 12)

CASES = [
    ('HYSCORE 57Fe, 128 x 128', SYS_FE, dict(Sequence='HYSCORE', tau=0.1, dt=0.012, nPoints=128, t1=0.04, t2=0.04, **Q_BAND)),
    ('HYSCORE 57Fe, 350 x 350', SYS_FE, dict(Sequence='HYSCORE', tau=0.1, dt=0.012, nPoints=350, t1=0.04, t2=0.04, **Q_BAND)),
    ('HYSCORE 14N, 256 x 256', SYS_N, dict(Sequence='HYSCORE', tau=0.136, dt=0.016, nPoints=256, Field=345.0)),
    ('2pESEEM 14N, 512', SYS_N, dict(Sequence='2pESEEM', dt=0.010, nPoints=512, Field=345.0)),
    ('3pESEEM 14N, 512', SYS_N, dict(Sequence='3pESEEM', tau=0.136, dt=0.010, nPoints=512, Field=345.0)),
    ('4pESEEM 14N, 512', SYS_N, dict(Sequence='4pESEEM', tau=0.136, dt=0.010, nPoints=512, Field=345.0)),
]


def _run(sys_kw, exp_kw, opt_kw, enabled: bool, repeats: int):
    saffron_batch.ENABLED = enabled
    try:
        best, sig = float('inf'), None
        for _ in range(repeats):
            t0 = time.perf_counter()
            _, sig, _ = saffron(SpinSystem(**sys_kw), PulseExperiment(**exp_kw), SaffronOptions(**opt_kw))
            best = min(best, time.perf_counter() - t0)
        return best, np.asarray(sig)
    finally:
        saffron_batch.ENABLED = True


def main(time_domain: bool = False) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--grid', type=int, default=61)
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    opt_kw = dict(GridSize=args.grid, TimeDomain=time_domain)
    print(f'torchspin {torchspin.__version__}, torch {torch.__version__}, {args.threads} thread(s), '
          f'GridSize={args.grid}, TimeDomain={time_domain}')
    print(f'{"case":<26} {"loop (s)":>9} {"batch (s)":>10} {"speedup":>8} {"max rel. diff":>14}')
    for name, sys_kw, exp_kw in CASES:
        t_loop, y_loop = _run(sys_kw, exp_kw, opt_kw, False, args.repeats)
        t_batch, y_batch = _run(sys_kw, exp_kw, opt_kw, True, args.repeats)
        diff = float(np.abs(y_batch - y_loop).max() / np.abs(y_loop).max())
        print(f'{name:<26} {t_loop:9.3f} {t_batch:10.3f} {t_loop / t_batch:7.1f}x {diff:14.1e}')


if __name__ == '__main__':
    main()

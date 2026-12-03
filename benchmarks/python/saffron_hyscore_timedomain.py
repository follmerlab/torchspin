"""saffron, predefined sequences with ``Opt.TimeDomain = True`` (the mode gradients use).

Up to torchspin 0.9.41 every orientation and pathway of a 2D sequence made its
own ``(n1 x N^2) @ (N^2 x n2)`` product and was added to the total as a full
``n1 x n2`` complex array: 4.9 s for a 350 x 350 HYSCORE of one 57Fe on one
laptop core, and slower with more threads.  ``torchspin.saffron_batch`` stacks
the factors of a chunk of orientations into one product.

Times the per-orientation loop (``saffron_batch.ENABLED = False``) against the
batch at each requested thread count.

Usage::

    python benchmarks/python/saffron_hyscore_timedomain.py
    python benchmarks/python/saffron_hyscore_timedomain.py --threads 1 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saffron_hyscore import CASES, _run   # noqa: E402  (also puts the checkout on sys.path)

import torchspin   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 8])
    ap.add_argument('--grid', type=int, default=61)
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    opt_kw = dict(GridSize=args.grid, TimeDomain=True)
    print(f'torchspin {torchspin.__version__}, torch {torch.__version__}, GridSize={args.grid}, TimeDomain=True')
    print(f'{"case":<26} {"threads":>7} {"loop (s)":>9} {"batch (s)":>10} {"speedup":>8} {"max rel. diff":>14}')
    for name, sys_kw, exp_kw in CASES:
        for nt in args.threads:
            torch.set_num_threads(nt)
            t_loop, y_loop = _run(sys_kw, exp_kw, opt_kw, False, 1 if t_loop_slow(exp_kw) else args.repeats)
            t_batch, y_batch = _run(sys_kw, exp_kw, opt_kw, True, args.repeats)
            diff = float(np.abs(y_batch - y_loop).max() / np.abs(y_loop).max())
            print(f'{name:<26} {nt:>7} {t_loop:9.3f} {t_batch:10.3f} {t_loop / t_batch:7.1f}x {diff:14.1e}')


def t_loop_slow(exp_kw) -> bool:
    """The loop takes seconds for the large 2D cases: time it once."""
    n = exp_kw['nPoints']
    return exp_kw['Sequence'] == 'HYSCORE' and (n if isinstance(n, int) else max(n)) >= 256


if __name__ == '__main__':
    main()

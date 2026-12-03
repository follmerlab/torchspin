"""pepper, ``Method='perturb'`` with strain broadening: cost and agreement.

Up to torchspin 0.9.41 a strained system with ``Method='perturb'`` was solved by
the matrix solver on the full Hilbert space, over every level pair, without a
warning: as slow as ``Method='matrix'`` with ``Threshold=0``.  This script times
the perturbation, hybrid and (optionally) matrix solvers on S = 1/2 systems with
several spin-1/2 nuclei and ``HStrain``, and reports how far the spectra are
apart.

Usage::

    python benchmarks/python/perturb_strain.py              # perturb and hybrid
    python benchmarks/python/perturb_strain.py --matrix     # also matrix, Threshold=0 (slow)
    python benchmarks/python/perturb_strain.py --threads 8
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
from torchspin import Experiment, Options, SpinSystem, pepper

A = [[5, 3.5, 2.5], [0.4, 0.5, 0.6], [15, 24, 20], [50, 45, 32], [8, 9, 12]]
A_FRAME = [[-0.2, 0.9, -0.3], [-0.35, -0.45, 0], [-0.4, 0.4, 0.6], [1.3, -0.5, -1.1], [0.5, 0.2, 0.0]]
NUCS = ['31P', '31P', '57Fe', '57Fe', '1H']
EXP = dict(mwFreq=9.64, Range=[325, 362], nPoints=1480, Harmonic=1)


def _system(n_nuc: int, strain: bool) -> SpinSystem:
    kw = dict(HStrain=[40, 20, 25], lw=[1, 0.2]) if strain else dict(lw=[1.5, 0.2])
    return SpinSystem(S=0.5, g=[1.96, 2.01, 2.05], Nucs=','.join(NUCS[:n_nuc]),
                      A=A[:n_nuc], AFrame=A_FRAME[:n_nuc], **kw)


def _time(sys_, opt, repeats: int):
    best, spc = float('inf'), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        _, spc = pepper(sys_, Experiment(**EXP), opt)
        best = min(best, time.perf_counter() - t0)
    return best, np.asarray(spc, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--matrix', action='store_true', help="also run Method='matrix', Threshold=0")
    ap.add_argument('--max-nuclei', type=int, default=5, choices=(3, 4, 5))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    print(f'torchspin {torchspin.__version__}, torch {torch.__version__}, {args.threads} thread(s), '
          f'GridSize=[19, 4], {EXP["nPoints"]} points')
    print(f'{"nuclei":>6} {"broadening":>10} {"method":>16} {"seconds":>9} {"rel. L2 vs hybrid":>18}')
    for n_nuc in range(3, args.max_nuclei + 1):
        for strain in (False, True):
            sys_ = _system(n_nuc, strain)
            methods = [('hybrid', dict(Method='hybrid')), ('perturb1', dict(Method='perturb1')),
                       ('perturb', dict(Method='perturb'))]
            if args.matrix and n_nuc <= 4:
                methods.append(('matrix, Thr=0', dict(Method='matrix', Threshold=0)))
            ref = None
            for name, kw in methods:
                dt, spc = _time(sys_, Options(GridSize=[19, 4], Verbosity=0, **kw), 1 if 'matrix' in name else 3)
                ref = spc if ref is None else ref
                err = float(np.linalg.norm(spc - ref) / np.linalg.norm(ref))
                print(f'{n_nuc:>6} {"HStrain" if strain else "lw only":>10} {name:>16} {dt:9.3f} {err:18.2e}')


if __name__ == '__main__':
    main()

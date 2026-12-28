"""Text report of a fit (:meth:`torchspin.FitResult.report`)."""
from __future__ import annotations

import math
import re

import numpy as np

_MHZ = ('A', 'A_', 'D', 'E', 'ee', 'ee2', 'J', 'dvec', 'Q', 'nn', 'HStrain', 'HStrainL', 'AStrain', 'DStrain', 'lwEndor',
        'soc')
_UNITS = {**dict.fromkeys(_MHZ, 'MHz'), 'tcorr': 's', 'logtcorr': 'log10(s)', 'Diff': '1/s', 'logDiff': 'log10(1/s)'}
_EXP_UNITS = {'mwFreq': 'GHz', 'Range': 'mT', 'CenterSweep': 'mT', 'Field': 'mT', 'ModAmp': 'mT', 'mwRange': 'GHz',
              'mwCenterSweep': 'GHz', 'mwPhase': 'rad', 'Temperature': 'K', 'ExciteWidth': 'MHz', 'SampleFrame': 'rad',
              'MolFrame': 'rad'}


def parameter_units(names, p0) -> list:
    """Unit of each parameter ('' if it has none or it is not known)."""
    exp = p0.get('Exp') if isinstance(p0, dict) else None
    exps = exp if isinstance(exp, (list, tuple)) else [exp]
    swept = {bool(getattr(e, 'is_freq_swept', False)) for e in exps}
    width = 'MHz' if swept == {True} else 'mT' if swept == {False} else ''
    out = []
    for name in names:
        m = re.match(r'(Sys|Exp)(?:\[\d+\])?\.(\w+)', name)
        if m is None:
            out.append('')
        elif m[1] == 'Exp':
            out.append(_EXP_UNITS.get(m[2], ''))
        elif m[2] in ('lw', 'lwpp'):
            out.append(width)
        else:
            out.append('rad' if m[2].endswith('Frame') else _UNITS.get(m[2], ''))
    return out


def _digits(v: float, s) -> tuple:
    """(format spec, exponent) that shows ``v`` to two digits of its error ``s``."""
    if v == 0 or not math.isfinite(v):
        e = 0
    else:
        e = math.floor(math.log10(abs(v)))
    e = e if e < -3 or e > 6 else 0
    if s is None or not math.isfinite(s) or s <= 0:
        lead = 0 if v == 0 or not math.isfinite(v) else math.floor(math.log10(abs(v))) - e
        return f'.{max(0, 5 - lead)}f', e
    return f'.{min(12, max(0, 1 - math.floor(math.log10(s / 10.0 ** e))))}f', e


def _show(v: float, spec: str, e: int) -> str:
    if not math.isfinite(v):
        return '-'
    return format(v / 10.0 ** e, spec) + (f'e{e:d}' if e else '')


def report(res) -> str:
    """See :meth:`torchspin.FitResult.report`."""
    n = len(res.pnames)
    units = res.punits if res.punits is not None else [''] * n
    std = res.pstd if res.pstd is not None else np.full(n, np.nan)
    ci = res.ci95 if res.ci95 is not None else np.full((n, 2), np.nan)
    active = ~np.asarray(res.p_fixed, dtype=bool)
    lb = ub = None
    if res.lb is not None and active.sum() == n:
        lb, ub = np.asarray(res.lb)[active], np.asarray(res.ub)[active]
    rows, at_bound = [('parameter', 'value', 'std. error', '95 % interval', 'unit', 'start')], []
    for i, name in enumerate(res.pnames):
        v, s = float(res.pfit[i]), float(std[i])
        spec, e = _digits(v, s)
        known = math.isfinite(s)
        rows.append((name, _show(v, spec, e), _show(s, spec, e) if known else '-',
                     f'{_show(float(ci[i][0]), spec, e)} to {_show(float(ci[i][1]), spec, e)}' if known else '-',
                     units[i], _show(float(res.p_start[i]), spec, e)))
        if lb is not None:
            tol = 1e-6 * (ub[i] - lb[i])
            if v - lb[i] <= tol or ub[i] - v <= tol:
                at_bound.append(name)
    width = [max(len(r[c]) for r in rows) for c in range(6)]
    left = (0, 4)
    lines = ['  '.join(r[c].ljust(width[c]) if c in left else r[c].rjust(width[c]) for c in range(6)).rstrip() for r in rows]
    lines.insert(1, '-' * max(len(x) for x in lines))
    state = 'converged' if res.success else 'interrupted' if res.interrupted else 'NOT converged'
    head = [f"Fit with '{res.algorithm}': {state}"
            + (f', {res.n_evaluations} evaluations' if res.n_evaluations is not None else '')
            + (f', {res.elapsed_s:.3g} s' if res.elapsed_s is not None else ''),
            f'RMSD {res.rmsd:.4g}' + (f', R^2 {res.r_squared:.5f}' if res.r_squared is not None else '')
            + f'; {res.n_data} points, {n} parameters']
    if res.rmsd_blocks is not None:
        head.append('RMSD of each data set: ' + ', '.join(f'{v:.4g}' for v in res.rmsd_blocks))
    notes = []
    if not res.success:
        notes.append(f'the optimizer stopped with: {res.message}')
    if at_bound:
        notes.append(f"at a bound, so without an error estimate: {', '.join(at_bound)}. Widen the bounds or fix the parameter")
    dead = [m for i, m in enumerate(res.pnames) if res.pstd is not None and not math.isfinite(std[i]) and m not in at_bound]
    if dead:
        notes.append(f"no effect on the fit: {', '.join(dead)}")
    if res.corr is not None:
        c = np.asarray(res.corr)
        pairs = sorted(((abs(c[i, j]), i, j) for i in range(n) for j in range(i) if abs(c[i, j]) > 0.95), reverse=True)
        for _, i, j in pairs[:5]:
            notes.append(f'{res.pnames[j]} and {res.pnames[i]} are strongly correlated ({c[i, j]:+.3f}): '
                         'the data fix a combination of them better than either one')
    if res.tie:
        notes.append('tied: ' + ', '.join(f"{k} to {v if isinstance(v, str) else v[0]}" for k, v in res.tie.items()))
    if res.n_eff is not None and res.n_eff < 0.7 * res.n_data:
        notes.append(f'the residuals are correlated from point to point: {res.n_data} points count as about '
                     f'{res.n_eff:.0f} in the errors. Noise filtering or a model that misses something can cause this')
    if res.pstd is None:
        notes.append('no error estimates')
    close = [a for a in res.alternatives or [] if a.get('delta_chi2', math.inf) < 10]
    if close:
        notes.append(f'{len(close)} other minimum(s) fit about as well; see alternatives')
    if res.n_failed_evals:
        notes.append(f'the model failed at {res.n_failed_evals} evaluations')
    return '\n'.join(head + [''] + lines + ([''] + [f'note: {t}' for t in notes] if notes else []))

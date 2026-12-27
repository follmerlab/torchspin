"""CW field sweeps ready for fitting: :func:`load_cw`."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from torchspin.eprload import eprload
from torchspin.experiment import Experiment

__all__ = ['CWData', 'load_cw']


@dataclass
class CWData:
    """A CW spectrum in torchspin's units, from :func:`load_cw`.

    Attributes
    ----------
    B : numpy.ndarray
        Magnetic field in mT, evenly spaced.
    y : numpy.ndarray
        Real spectrum, same length.
    exp : Experiment
        Frequency (GHz), range (mT), number of points, harmonic and, where
        known, the temperature: simulations with it have the points of ``B``.
    info : dict
        What the file says: ``'mwPower_mW'``, ``'ModAmp_mT'`` (peak to peak),
        ``'Temperature_K'``, ``'title'``; ``None`` where the file is silent.
    params : dict
        All header entries, as :func:`eprload` returns them.
    notes : list of str
        Assumptions made while loading.
    """
    B: np.ndarray
    y: np.ndarray
    exp: Experiment
    info: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict, repr=False)
    notes: list = field(default_factory=list)

    def __str__(self) -> str:
        e = self.exp
        g = 71.44773 * e.mwFreq / self.B[[0, -1]] if self.B[0] > 0 else None
        out = [f"{self.info.get('title') or 'CW spectrum'}: {self.B.size} points, {self.B[0]:.2f} to {self.B[-1]:.2f} mT"
               + (f" (g {g[0]:.3f} to {g[1]:.3f})" if g is not None else ''),
               f"  frequency {e.mwFreq:.6g} GHz, harmonic {e.Harmonic}, temperature "
               + (f"{e.Temperature:g} K" if e.Temperature is not None else 'not set')]
        for key, name, unit in (('mwPower_mW', 'power', 'mW'), ('ModAmp_mT', 'modulation', 'mT peak to peak')):
            if self.info.get(key) is not None:
                out.append(f"  {name} {self.info[key]:.4g} {unit}")
        return '\n'.join(out + [f"  note: {n}" for n in self.notes])


def _number(params: dict, *names) -> Optional[float]:
    """First header entry among ``names`` that starts with a number (``'3.000 G'`` -> 3.0)."""
    for name in names:
        m = re.match(r'\s*([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)', str(params.get(name, '')))
        if m:
            return float(m.group(1))
    return None


def _bruker_header(params: dict, bes3t: bool) -> dict:
    """Frequency (GHz), power (mW), modulation (mT), temperature (K), harmonic of a Bruker file."""
    def scaled(v, factor):
        return None if v is None else v * factor
    if bes3t:
        mod = scaled(_number(params, 'B0MA'), 1e3)                       # T
        if mod is None:
            mod = scaled(_number(params, 'ModAmp'), 0.1)                 # '3.000 G'
        return dict(mwFreq=scaled(_number(params, 'MWFQ'), 1e-9), mwPower_mW=scaled(_number(params, 'MWPW'), 1e3),
                    ModAmp_mT=mod, Temperature_K=_number(params, 'STMP', 'Temperature'),
                    Harmonic=_number(params, 'Harmonic', 'RCHM'), title=params.get('TITL') or None)
    return dict(mwFreq=_number(params, 'MF'), mwPower_mW=_number(params, 'MP'), ModAmp_mT=scaled(_number(params, 'RMA'), 0.1),
                Temperature_K=_number(params, 'TE'), Harmonic=None, title=None)


def load_cw(filename: Union[str, Path], Range=None, average: int = 1, *, mwFreq: Optional[float] = None,
            Temperature: Any = 'file', Harmonic: Optional[int] = None, modulation: bool = False) -> CWData:
    """Load a Bruker CW field sweep with its :class:`Experiment`, ready for :func:`esfit`.

    :func:`eprload` returns what the file holds, in the file's units.  This
    function converts to torchspin's (gauss to mT, Hz to GHz), takes the real
    part, and builds the matching ``Experiment``.

    Parameters
    ----------
    filename : str or Path
        Bruker BES3T (.DSC/.DTA) or ESP/WinEPR (.par/.spc) file with a
        one-dimensional field sweep.
    Range : sequence of 2 floats, optional
        Keep only this field range (mT).
    average : int, default 1
        Replace every ``average`` neighboring points by their mean.  Fits get
        faster and white noise lower; keep several points per line width.
    mwFreq : float, optional
        Microwave frequency (GHz), instead of the file's.
    Temperature : float or None, default 'file'
        Sample temperature (K), instead of the file's.  ``None`` for equal
        populations.  Many files record no temperature; it matters for spins
        above 1/2 at low temperature.
    Harmonic : int, optional
        Detection harmonic, instead of the file's (1 if the file is silent).
    modulation : bool, default False
        Put the file's modulation amplitude into ``Experiment.ModAmp``, so
        that simulations include its broadening.  Needed when it is not small
        against the line width.

    Returns
    -------
    CWData
        ``B`` (mT), ``y``, ``exp``, ``info``, ``params``, ``notes``.

    Raises
    ------
    ValueError
        For other file formats, data that are not a one-dimensional field
        sweep, a file without a frequency (give ``mwFreq``), or a ``Range``
        with too few points.

    Examples
    --------
    ::

        d = load_cw('cu.DSC', Range=[250, 360], average=2)
        print(d)
        res = esfit(d.y, pepper, {'Sys': sys0, 'Exp': d.exp}, vary=vary)
        print(res.report())
    """
    path = Path(filename)
    ext = path.suffix.upper()
    if ext not in ('.DSC', '.DTA', '.PAR', '.SPC'):
        raise ValueError(f"load_cw reads Bruker files (.DSC/.DTA, .par/.spc), not '{path.suffix}'; use eprload and build "
                         "the Experiment yourself (fields in mT, frequency in GHz).")
    bes3t = ext in ('.DSC', '.DTA')
    x, y, params = eprload(path)
    if isinstance(y, list):
        raise ValueError(f"{path.name} holds {len(y)} data sets; use eprload and pick one.")
    y = np.asarray(y)
    if isinstance(x, list) or y.ndim != 1:
        raise ValueError(f"{path.name} is not one-dimensional (shape {y.shape}); use eprload and pick a slice.")
    x = np.asarray(x, dtype=float)
    if bes3t:
        unit, what = str(params.get('XUNI', '')).strip("'\" "), str(params.get('XNAM', '')).strip("'\" ")
    else:
        unit, what = str(params.get('JUN', 'G')).strip(), str(params.get('JEX', 'field-sweep')).strip()
    to_mT = {'G': 0.1, 'MT': 1.0, 'T': 1e3, 'KG': 100.0}.get(unit.upper())
    if to_mT is None or (not bes3t and what != 'field-sweep'):
        raise ValueError(f"{path.name} is not a field sweep (axis '{what}' in '{unit}').")
    notes = []
    head = _bruker_header(params, bes3t)
    B = x * to_mT
    if np.iscomplexobj(y):
        notes.append('the file holds both quadrature channels; the real one is used')
        y = y.real
    y = y.astype(float)
    if B[0] > B[-1]:
        B, y = B[::-1], y[::-1]
    if Range is not None:
        lo, hi = (float(v) for v in Range)
        keep = (B >= lo) & (B <= hi)
        if not keep.any():
            raise ValueError(f"Range [{lo:g}, {hi:g}] mT has no data: the file covers {B[0]:.2f} to {B[-1]:.2f} mT.")
        B, y = B[keep], y[keep]
    if average != int(average) or average < 1:
        raise ValueError("average must be a positive integer.")
    if average > 1:
        n = B.size // int(average)
        B, y = (v[:n * int(average)].reshape(n, int(average)).mean(axis=1) for v in (B, y))
    if B.size < 10:
        raise ValueError(f"Only {B.size} points are left; widen Range or reduce average.")
    steps = np.diff(B)
    if np.ptp(steps) > 1e-3 * abs(steps.mean()):
        grid = np.linspace(B[0], B[-1], B.size)
        B, y = grid, np.interp(grid, B, y)
        notes.append('the field axis was uneven; the data were interpolated to even steps')
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{path.name} contains NaN or infinite values.")

    freq = head['mwFreq'] if mwFreq is None else float(mwFreq)
    if not freq:
        raise ValueError(f"{path.name} records no microwave frequency; pass mwFreq (GHz).")
    if Harmonic is None:
        Harmonic = head['Harmonic']
        if Harmonic is None:
            notes.append('the file does not say which harmonic was detected; assumed 1')
            Harmonic = 1
    if isinstance(Temperature, str):
        if Temperature != 'file':
            raise ValueError("Temperature must be a number (K), None or 'file'.")
        T = head['Temperature_K']
        T = T if T is not None and T > 0 else None
        if T is None:
            notes.append('the file records no temperature: equal populations are assumed; '
                         'pass Temperature for spins above 1/2 at low temperature')
    else:
        T = None if Temperature is None else float(Temperature)
    kw = {}
    if modulation:
        if not head['ModAmp_mT']:
            raise ValueError(f"{path.name} records no modulation amplitude; set Experiment.ModAmp (mT) yourself.")
        kw['ModAmp'] = head['ModAmp_mT']
    elif head['ModAmp_mT'] and head['ModAmp_mT'] > 0:
        notes.append(f"the modulation ({head['ModAmp_mT']:.3g} mT) is not simulated (modulation=True does)")
    exp = Experiment(mwFreq=freq, Range=[float(B[0]), float(B[-1])], nPoints=int(B.size), Harmonic=int(Harmonic),
                     Temperature=T, **kw)
    info = {k: head[k] for k in ('mwPower_mW', 'ModAmp_mT', 'Temperature_K')}
    info['title'] = str(head['title'] or path.stem).strip("'\"")
    return CWData(B=B, y=y, exp=exp, info=info, params=params, notes=notes)

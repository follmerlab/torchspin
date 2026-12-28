"""EasySpin ``.mat`` interoperability: save and load ``Sys``/``Exp``/``Opt``.

:func:`save_easyspin` writes torchspin objects as MATLAB v5 ``.mat`` structs
with EasySpin field names and conventions, so that in MATLAB::

    load('file.mat');  pepper(Sys, Exp, Opt)

runs the same simulation.  :func:`load_easyspin` reads such a file (written
by torchspin or by MATLAB) back into :class:`~torchspin.SpinSystem`,
:class:`~torchspin.Experiment` and :class:`~torchspin.Options` objects.

Field mapping
-------------
torchspin already uses EasySpin's field names and units (MHz, mT, GHz,
radians, 1-based indices in ``Opt.Transitions``/``Opt.Sites``), so most
fields are copied one to one.  The exceptions:

* ``Sys.Nucs`` is written as a comma-separated string (``'63Cu,14N'``).
* ``SpinSystem.B`` (list, entry ``i`` is rank ``2(i+1)``) and
  ``SpinSystem.BFrame`` become ``Sys.B2``, ``Sys.B4``, ... and
  ``Sys.B2Frame``, ...; EasySpin's one-column form (``q = 0`` only) is
  expanded on load.  Odd-rank ``Sys.B1``, ``Sys.B3``, ... are not supported
  by torchspin and are kept in the passthrough dict.
* ``SpinSystem.Ham`` (dict keyed ``'110'`` ...) becomes ``Sys.Ham110`` ...;
  ``g`` is not written when a linear term is present (EasySpin rejects both).
* ``Experiment.Mode`` is written as ``Exp.mwMode``; a string ``Exp.mwMode``
  is read back into ``Experiment.Mode``.
* Cell arrays: ``Sys.Abund``, ``Sys.initState = {pops, basis}`` and
  ``Exp.SampleRotation = {axis, rho}`` are written as MATLAB cells.
* ``Opt.Transitions`` (list of 1-based ``(u, v)`` pairs) is an ``N x 2``
  matrix.
* Fields that exist only in torchspin (``Sys.H0Extra``, ``Sys.HStrainL``,
  ``Opt.device``, ``Opt.BatchSize``, ``Opt.QuadraticZeeman``,
  ``Opt.ZeroField``) are written to a separate variable ``torchspin_extra``
  (a struct with ``Sys``/``Exp``/``Opt`` members) so the EasySpin structs
  stay clean; :func:`load_easyspin` merges them back.

Fields equal to their torchspin default are not written (``S`` and ``g``
always are).  Unknown fields found on load are never dropped: they are
collected in ``result['passthrough']`` and reported with a warning.
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
import warnings
from typing import Any, Optional

import numpy as np
import torch

__all__ = [
    'save_easyspin', 'load_easyspin',
    'sys_to_easyspin', 'exp_to_easyspin', 'opt_to_easyspin',
    'sys_from_easyspin', 'exp_from_easyspin', 'opt_from_easyspin',
]

# torchspin-only fields, stored in the ``torchspin_extra`` variable.
_SYS_TORCHSPIN_ONLY = ('H0Extra', 'HStrainL')
_EXP_TORCHSPIN_ONLY: tuple = ()
_OPT_TORCHSPIN_ONLY = ('device', 'BatchSize', 'QuadraticZeeman', 'ZeroField')

# Fields read as 2-D matrices even when MATLAB holds a single row.
_SYS_KEEP_2D = {'Potential', 'TransRates', 'TransProb', 'Orientations'}

_EXTRA_VAR = 'torchspin_extra'


# ---------------------------------------------------------------------------
# JSON encoding (used by SpinSystem.to_dict / Experiment.to_dict)
# ---------------------------------------------------------------------------

def _jsonify(v: Any) -> Any:
    """Convert *v* to plain JSON types (dict/list/str/float/int/bool/None).

    Tensors and arrays become nested lists (detached, on CPU); complex arrays
    become ``{"__complex__": {"real": ..., "imag": ...}}`` and tuples
    ``{"__tuple__": [...]}`` so that :func:`_unjsonify` restores them.
    """
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, np.generic):
        return v.item() if not np.iscomplexobj(v) else _jsonify(np.asarray(v))
    if torch.is_tensor(v):
        v = v.detach().cpu().resolve_conj().numpy()
    if isinstance(v, np.ndarray):
        if np.iscomplexobj(v):
            return {'__complex__': {'real': v.real.tolist(), 'imag': v.imag.tolist()}}
        if v.dtype == object:
            return [_jsonify(x) for x in v.tolist()]
        return v.tolist()
    if isinstance(v, tuple):
        return {'__tuple__': [_jsonify(x) for x in v]}
    if isinstance(v, list):
        return [_jsonify(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonify(x) for k, x in v.items()}
    if isinstance(v, complex):
        return {'__complex__': {'real': v.real, 'imag': v.imag}}
    if callable(v):
        raise TypeError(f"cannot serialize a callable ({v!r}); give the value numerically.")
    raise TypeError(f"cannot serialize a value of type {type(v).__name__}.")


def _unjsonify(v: Any) -> Any:
    """Inverse of :func:`_jsonify` (complex arrays come back as complex128 tensors)."""
    if isinstance(v, list):
        return [_unjsonify(x) for x in v]
    if isinstance(v, dict):
        if set(v) == {'__tuple__'}:
            return tuple(_unjsonify(x) for x in v['__tuple__'])
        if set(v) == {'__complex__'}:
            c = v['__complex__']
            arr = np.asarray(c['real'], dtype=float) + 1j * np.asarray(c['imag'], dtype=float)
            return torch.as_tensor(arr, dtype=torch.complex128)
        return {k: _unjsonify(x) for k, x in v.items()}
    return v


# ---------------------------------------------------------------------------
# MATLAB value conversion
# ---------------------------------------------------------------------------

def _to_mat(v: Any) -> Any:
    """Plain Python value (from :func:`_jsonify` output) -> savemat value."""
    v = _unjsonify(v) if isinstance(v, (dict, list)) else v
    if v is None:
        return np.zeros((0, 0))
    if torch.is_tensor(v):
        return v.detach().cpu().resolve_conj().numpy()
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, (int, float, complex, str, np.ndarray, np.generic)):
        return v
    if isinstance(v, tuple):
        return _cell([_to_mat(x) for x in v])
    if isinstance(v, dict):
        return {k: _to_mat(x) for k, x in v.items()}
    if isinstance(v, list):
        try:
            arr = np.asarray(v)
        except ValueError:          # ragged
            arr = None
        if arr is not None and arr.dtype != object and arr.dtype.kind in 'biufc':
            return arr.astype(complex if arr.dtype.kind == 'c' else float)
        if all(isinstance(x, str) for x in v):
            return _cell(list(v))
        return _cell([_to_mat(x) for x in v])
    raise TypeError(f"cannot write a value of type {type(v).__name__} to .mat.")


def _cell(items: list) -> np.ndarray:
    out = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        out[0, i] = x
    return out


def _is_struct(v) -> bool:
    from scipy.io.matlab import mat_struct
    return isinstance(v, mat_struct) or (isinstance(v, np.ndarray) and v.dtype.names is not None)


def _struct_fields(s) -> dict:
    """mat_struct / record array / dict -> ordered dict of raw field values."""
    if isinstance(s, dict):
        return dict(s)
    if isinstance(s, np.ndarray) and s.dtype.names is not None:
        rec = s.reshape(-1)[0]
        return {n: rec[n] for n in s.dtype.names}
    return {n: getattr(s, n) for n in s._fieldnames}


def _from_mat(v: Any, keep_2d: bool = False) -> Any:
    """loadmat value -> plain Python value.

    Numeric scalars become ``float`` (or ``complex``), empty arrays ``None``,
    row vectors flat lists (EasySpin reads a row vector by ``numel``, as the
    torchspin constructor does with flat lists), other matrices nested lists;
    char arrays become ``str``, cell arrays lists, structs dicts.
    """
    from scipy.io.matlab import mat_struct
    if isinstance(v, mat_struct):
        return {k: _from_mat(x) for k, x in _struct_fields(v).items()}
    if isinstance(v, dict):
        return {k: _from_mat(x) for k, x in v.items()}
    if isinstance(v, str):
        return v
    if isinstance(v, (np.generic, int, float, complex)):
        v = np.asarray(v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in 'US':
            return ''.join(str(x) for x in v.reshape(-1)) if v.size else ''
        if v.dtype.names is not None:
            if v.size == 1:
                return {k: _from_mat(x) for k, x in _struct_fields(v).items()}
            return [_from_mat(x) for x in v.reshape(-1, order='F')]
        if v.dtype == object:
            items = [_from_mat(x) for x in v.reshape(-1, order='F')]
            if v.size == 1 and _is_struct(v.reshape(-1)[0]):
                return items[0]
            return items
        if v.size == 0:
            return None
        if v.dtype.kind == 'c':
            v = v.astype(complex)
            if np.all(v.imag == 0):
                v = v.real
        elif v.dtype.kind == 'b':
            v = v.astype(bool)
        else:
            v = v.astype(float)
        if v.size == 1 and not keep_2d:
            return v.reshape(-1)[0].item()
        if keep_2d:
            return np.atleast_2d(v).tolist()
        if v.ndim == 1 or (v.ndim == 2 and v.shape[0] == 1):
            return v.reshape(-1).tolist()
        return v.tolist()
    return v


def _scalar_or_list(v):
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return v[0]
    return v


def _warn_passthrough(where: str, fields: dict) -> None:
    if fields:
        warnings.warn(
            f"{where}: fields not supported by torchspin were kept in the passthrough "
            f"dict and not applied: {sorted(fields)}.", UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Sys
# ---------------------------------------------------------------------------

def _sys_baseline(sys) -> dict:
    """to_dict of the default system with the same spins (to omit defaults)."""
    from torchspin.spinsystem import SpinSystem
    kw = {'S': sys.S, 'Nucs': list(sys.Nucs)}
    if sys.L is not None:
        kw['L'] = list(sys.L)
    try:
        return SpinSystem(**kw).to_dict()
    except Exception:  # pragma: no cover - defensive
        return {}


def sys_to_easyspin(sys) -> tuple[dict, dict]:
    """Convert a :class:`~torchspin.SpinSystem` to an EasySpin ``Sys`` dict.

    Parameters
    ----------
    sys : SpinSystem
        The spin system.

    Returns
    -------
    es : dict
        ``Sys`` fields with EasySpin names, values ready for
        :func:`scipy.io.savemat`.
    extra : dict
        torchspin-only fields (``H0Extra``, ``HStrainL``), for the
        ``torchspin_extra`` variable.
    """
    d = sys.to_dict()
    base = _sys_baseline(sys)
    es: dict = {}
    extra: dict = {}
    ham_linear = bool(sys.Ham) and any(
        str(k).replace('Ham', '') in ('110', '112') for k in sys.Ham)
    for name, val in d.items():
        if name in _SYS_TORCHSPIN_ONLY:
            extra[name] = _to_mat(val)
            continue
        if name not in ('S', 'g', 'Nucs', 'n') and name in base and base[name] == val:
            continue
        if name == 'g' and ham_linear:
            continue
        if name == 'S':
            es['S'] = _to_mat(_scalar_or_list(val))
        elif name == 'Nucs':
            if val:
                es['Nucs'] = ','.join(val)
        elif name == 'n':
            es['n'] = _to_mat(_scalar_or_list(val))
        elif name == 'B':
            for i, Bk in enumerate(val):
                if Bk is not None:
                    es[f'B{2 * (i + 1)}'] = _to_mat(Bk)
        elif name == 'BFrame':
            for i, Fk in enumerate(val):
                if Fk is not None:
                    es[f'B{2 * (i + 1)}Frame'] = _to_mat(Fk)
        elif name == 'Ham':
            for k, coeffs in val.items():
                key = k if str(k).startswith('Ham') else f'Ham{k}'
                es[key] = _to_mat(coeffs)
        elif name == 'Abund':
            items = val if isinstance(val, list) else [val]
            if items and all(isinstance(x, (int, float)) for x in items):
                es['Abund'] = _to_mat(items)
            else:
                es['Abund'] = _cell([_to_mat(x) for x in items])
        elif name == 'DStrainCorr':
            es[name] = _to_mat(_scalar_or_list(val))
        else:
            es[name] = _to_mat(val)
    return es, extra


def sys_from_easyspin(S, extra: Optional[dict] = None) -> tuple:
    """Build a :class:`~torchspin.SpinSystem` from an EasySpin ``Sys`` struct.

    Parameters
    ----------
    S : scipy.io.matlab.mat_struct or dict
        A ``Sys`` struct as returned by :func:`scipy.io.loadmat` (with or
        without ``squeeze_me``; ``struct_as_record=False``), or a dict of
        its fields.
    extra : dict, optional
        torchspin-only fields (from the ``torchspin_extra`` variable).

    Returns
    -------
    sys : SpinSystem
        The spin system.  A missing ``S`` is ``1/2`` (EasySpin default).
    passthrough : dict
        Fields torchspin does not support (e.g. ``J``, ``dip``, ``dvec``,
        ``g_``, odd-rank ``B1``/``B3``/...), kept unconverted.
    """
    from torchspin.spinsystem import SpinSystem, _INIT_FIELDS
    raw = _struct_fields(S) if not isinstance(S, dict) else dict(S)
    kw: dict = {}
    passthrough: dict = {}
    B: dict = {}
    BFrame: dict = {}
    ham: dict = {}
    for name, rv in raw.items():
        v = _from_mat(rv, keep_2d=(name in _SYS_KEEP_2D or re.fullmatch(r'(B\d+|CF\d+)(Frame)?', name) is not None))
        mB = re.fullmatch(r'B(\d+)(Frame)?', name)
        if mB:
            k = int(mB.group(1))
            if k % 2 == 1 or k == 0:
                passthrough[name] = v
            elif mB.group(2):
                BFrame[k] = v
            else:
                B[k] = v
            continue
        if re.fullmatch(r'Ham\d{3}', name):
            ham[name[3:]] = v
            continue
        if name == 'Nucs':
            kw['Nucs'] = v if isinstance(v, str) else ','.join(v) if v else []
            continue
        if name == 'Abund':
            kw['Abund'] = v
            continue
        if name == 'initState':
            kw['initState'] = tuple(v) if isinstance(v, list) and len(v) == 2 and isinstance(v[1], str) else v
            continue
        if name in _INIT_FIELDS and name not in ('B', 'BFrame', 'Ham'):
            if v is None:
                continue
            kw[name] = v
        else:
            passthrough[name] = v
    for k in sorted(B):
        Bk = np.atleast_2d(np.asarray(B[k], dtype=float))
        if Bk.shape[1] == 1:   # EasySpin: one column = the q = 0 coefficient
            Bk = np.hstack([np.zeros((Bk.shape[0], k)), Bk, np.zeros((Bk.shape[0], k))])
        B[k] = Bk.tolist()
    if B or BFrame:
        n_rank = max(list(B) + list(BFrame)) // 2
        if B:
            kw['B'] = [B.get(2 * (i + 1)) for i in range(n_rank)]
        if BFrame:
            kw['BFrame'] = [BFrame.get(2 * (i + 1)) for i in range(n_rank)]
    if ham:
        kw['Ham'] = ham
    if extra:
        for name, rv in extra.items():
            kw[name] = _restore_extra(name, rv)
    if 'S' not in kw:
        kw['S'] = 0.5
    _warn_passthrough('load Sys', passthrough)
    return SpinSystem(**kw), passthrough


def _restore_extra(name: str, rv):
    v = _from_mat(rv)
    if name == 'H0Extra':
        # cell of {coeff, op} cells
        terms = []
        items = v if isinstance(v, list) else [v]
        if len(items) == 2 and not isinstance(items[0], list):
            items = [items]
        for t in items:
            coeff, op = t
            terms.append((float(coeff), torch.as_tensor(np.asarray(op), dtype=torch.complex128)))
        return terms
    return v


# ---------------------------------------------------------------------------
# Exp
# ---------------------------------------------------------------------------

def exp_to_easyspin(exp) -> tuple[dict, dict]:
    """Convert an :class:`~torchspin.Experiment` to an EasySpin ``Exp`` dict.

    Parameters
    ----------
    exp : Experiment
        The experiment.

    Returns
    -------
    es : dict
        ``Exp`` fields (GHz, mT, radians), non-default values only;
        ``mwFreq``, ``nPoints`` and ``Harmonic`` are always written.
    extra : dict
        torchspin-only fields (currently none).
    """
    from torchspin.experiment import Experiment
    d = exp.to_dict()
    defaults = {f.name: f.default for f in dataclasses.fields(Experiment)
                if f.default is not dataclasses.MISSING}
    es: dict = {}
    for name, val in d.items():
        if name not in ('mwFreq', 'nPoints', 'Harmonic') and name in defaults and defaults[name] == val:
            continue
        if name == 'Mode':
            if d.get('mwMode') is None:
                es['mwMode'] = val
            continue
        if name == 'SampleRotation':
            es[name] = _cell([_to_mat(x) for x in _unjsonify(val)])
            continue
        es[name] = _to_mat(val)
    return es, {}


def exp_from_easyspin(E, extra: Optional[dict] = None) -> tuple:
    """Build an :class:`~torchspin.Experiment` from an EasySpin ``Exp`` struct.

    Parameters
    ----------
    E : scipy.io.matlab.mat_struct or dict
        An ``Exp`` struct from :func:`scipy.io.loadmat`, or a dict.
    extra : dict, optional
        torchspin-only fields.

    Returns
    -------
    exp : Experiment
    passthrough : dict
        Unsupported fields (e.g. ``DerivHarmonic``, ``ConvHarmonic``).
    """
    from torchspin.experiment import Experiment
    names = {f.name for f in dataclasses.fields(Experiment)}
    raw = _struct_fields(E) if not isinstance(E, dict) else dict(E)
    kw: dict = {}
    passthrough: dict = {}
    for name, rv in raw.items():
        v = _from_mat(rv, keep_2d=name in ('Orientations',))
        if name == 'mwMode':
            if isinstance(v, str) and v in ('perpendicular', 'parallel'):
                kw['Mode'] = v
            elif v is not None:
                kw['mwMode'] = tuple(v) if isinstance(v, list) else v
            continue
        if name == 'SampleRotation' and isinstance(v, list):
            v = tuple(v)
        if name in ('nPoints', 'Harmonic') and v is not None:
            v = int(round(float(v)))
        if name in ('Range', 'CenterSweep', 'mwRange', 'mwCenterSweep', 'SampleFrame', 'MolFrame') \
                and isinstance(v, (int, float)):
            v = [v]
        if name in names:
            if v is not None:
                kw[name] = v
        else:
            passthrough[name] = v
    for name, rv in (extra or {}).items():
        kw[name] = _from_mat(rv)
    _warn_passthrough('load Exp', passthrough)
    return Experiment(**kw), passthrough


# ---------------------------------------------------------------------------
# Opt
# ---------------------------------------------------------------------------

def opt_to_easyspin(opt) -> tuple[dict, dict]:
    """Convert an :class:`~torchspin.Options` to an EasySpin ``Opt`` dict.

    Only fields that differ from the torchspin defaults are written, except
    ``GridSize`` and ``Method``, which are always written.  torchspin-only
    options go to the second return value.

    Parameters
    ----------
    opt : Options
        The options.

    Returns
    -------
    es, extra : dict
    """
    from torchspin.experiment import Options
    ref = Options()
    es: dict = {}
    extra: dict = {}
    for f in dataclasses.fields(opt):
        val = getattr(opt, f.name)
        if f.name not in ('GridSize', 'Method') and val == getattr(ref, f.name):
            continue
        if val is None:
            continue
        target = extra if f.name in _OPT_TORCHSPIN_ONLY else es
        if f.name == 'Transitions' and not isinstance(val, str):
            target[f.name] = np.asarray(val, dtype=float).reshape(-1, 2)
        else:
            target[f.name] = _to_mat(_jsonify(val))
    return es, extra


def opt_from_easyspin(O, extra: Optional[dict] = None) -> tuple:
    """Build an :class:`~torchspin.Options` from an EasySpin ``Opt`` struct.

    Parameters
    ----------
    O : scipy.io.matlab.mat_struct or dict
        An ``Opt`` struct, or a dict.
    extra : dict, optional
        torchspin-only options.

    Returns
    -------
    opt : Options
    passthrough : dict
        Options not known to :class:`~torchspin.Options` (e.g. chili or
        saffron options), unconverted.
    """
    from torchspin.experiment import Options
    fields = {f.name: f for f in dataclasses.fields(Options)}
    raw = _struct_fields(O) if not isinstance(O, dict) else dict(O)
    raw.update(extra or {})
    kw: dict = {}
    passthrough: dict = {}
    for name, rv in raw.items():
        v = _from_mat(rv, keep_2d=(name == 'Transitions'))
        if name not in fields:
            passthrough[name] = v
            continue
        if v is None:
            continue
        default = getattr(Options(), name)
        if name == 'GridSize':
            g = [int(round(x)) for x in np.atleast_1d(v)]
            v = g if len(g) > 1 else g[0]
        elif name == 'Transitions' and not isinstance(v, str):
            v = [tuple(int(round(x)) for x in row) for row in v]
        elif name in ('Sites',) or name == 'HybridCoreNuclei':
            v = [int(round(x)) for x in np.atleast_1d(v)]
            if name == 'HybridCoreNuclei' and len(v) == 1:
                v = v[0]
        elif isinstance(default, bool):
            v = bool(v)
        elif isinstance(default, int) and isinstance(v, float) and float(v).is_integer():
            v = int(v)
        kw[name] = v
    _warn_passthrough('load Opt', passthrough)
    return Options(**kw), passthrough


# ---------------------------------------------------------------------------
# Public file API
# ---------------------------------------------------------------------------

def _sys_list(Sys) -> list:
    return list(Sys) if isinstance(Sys, (list, tuple)) else [Sys]


def save_easyspin(path, Sys=None, Exp=None, Opt=None, **extra) -> None:
    """Write torchspin objects as EasySpin structs to a MATLAB v5 ``.mat`` file.

    Parameters
    ----------
    path : str or os.PathLike
        Output file (``.mat``).
    Sys : SpinSystem or list of SpinSystem, optional
        Written as the struct ``Sys`` (a list becomes a cell array
        ``{Sys1, Sys2, ...}``, EasySpin's multi-component form).
    Exp : Experiment, optional
        Written as the struct ``Exp``.
    Opt : Options, optional
        Written as the struct ``Opt``.
    **extra
        Further variables (arrays, numbers, strings, dicts as structs).

    Notes
    -----
    torchspin-only fields are written to a separate struct
    ``torchspin_extra`` (see the module docstring).  ``Experiment.Ordering``
    given as a Python callable cannot be written and raises ``TypeError``.

    Examples
    --------
    >>> from torchspin import SpinSystem, Experiment
    >>> from torchspin.easyspin_io import save_easyspin, load_easyspin
    >>> sys = SpinSystem(S=0.5, g=[2.0, 2.0, 2.2], Nucs='63Cu', A=[50, 50, 500])
    >>> exp = Experiment(mwFreq=9.5, Range=[250, 350])
    >>> save_easyspin('cu.mat', Sys=sys, Exp=exp)        # doctest: +SKIP
    >>> load_easyspin('cu.mat')['Sys'].A.tolist()          # doctest: +SKIP
    [[50.0, 50.0, 500.0]]
    """
    from scipy.io import savemat
    mdict: dict = {}
    tsx: dict = {}
    if Sys is not None:
        items = _sys_list(Sys)
        conv = [sys_to_easyspin(s) for s in items]
        if isinstance(Sys, (list, tuple)):
            mdict['Sys'] = _cell([c[0] for c in conv])
            if any(c[1] for c in conv):
                tsx['Sys'] = _cell([c[1] for c in conv])
        else:
            mdict['Sys'] = conv[0][0]
            if conv[0][1]:
                tsx['Sys'] = conv[0][1]
    if Exp is not None:
        mdict['Exp'], x = exp_to_easyspin(Exp)
        if x:
            tsx['Exp'] = x
    if Opt is not None:
        mdict['Opt'], x = opt_to_easyspin(Opt)
        if x:
            tsx['Opt'] = x
    for name, val in extra.items():
        if name in ('Sys', 'Exp', 'Opt', _EXTRA_VAR):
            raise ValueError(f"extra variable name {name!r} is reserved.")
        mdict[name] = _to_mat(_jsonify(val))
    if tsx:
        mdict[_EXTRA_VAR] = tsx
    savemat(os.fspath(path), mdict, format='5', oned_as='row', long_field_names=True)


def load_easyspin(path) -> dict:
    """Read EasySpin ``Sys``/``Exp``/``Opt`` structs from a ``.mat`` file.

    Parameters
    ----------
    path : str or os.PathLike
        A MATLAB v5/v7 ``.mat`` file written by MATLAB (``save``) or by
        :func:`save_easyspin`.

    Returns
    -------
    dict
        ``'Sys'``: :class:`~torchspin.SpinSystem` (a list for a cell or struct
        array of systems) or ``None``; ``'Exp'``: :class:`~torchspin.Experiment`
        or ``None``; ``'Opt'``: :class:`~torchspin.Options` or ``None``;
        ``'passthrough'``: dict with keys ``'Sys'``, ``'Exp'``, ``'Opt'`` of
        fields torchspin does not support (a list of dicts for several
        systems), each reported with a ``UserWarning``; every other variable
        in the file under its own name, converted to Python values.
    """
    from scipy.io import loadmat
    raw = loadmat(os.fspath(path), squeeze_me=False, struct_as_record=False)
    raw = {k: v for k, v in raw.items() if not k.startswith('__')}
    tsx_raw = raw.pop(_EXTRA_VAR, None)
    tsx = {}
    if tsx_raw is not None:
        tsx = _struct_fields(tsx_raw.reshape(-1)[0] if isinstance(tsx_raw, np.ndarray) else tsx_raw)

    def _one(v):
        return v.reshape(-1)[0] if isinstance(v, np.ndarray) and v.dtype == object and v.size == 1 else v

    out: dict = {'Sys': None, 'Exp': None, 'Opt': None,
                 'passthrough': {'Sys': {}, 'Exp': {}, 'Opt': {}}}
    if 'Sys' in raw:
        S = raw.pop('Sys')
        xs = tsx.get('Sys')
        if isinstance(S, np.ndarray) and S.size > 1 or (
                isinstance(S, np.ndarray) and S.dtype == object and S.size == 1
                and isinstance(S.reshape(-1)[0], np.ndarray) and S.reshape(-1)[0].dtype == object):
            items = [_one(x) for x in S.reshape(-1, order='F')]
            xitems = ([_struct_fields(_one(x)) if _is_struct(_one(x)) else {}
                       for x in xs.reshape(-1, order='F')] if xs is not None else [{}] * len(items))
            res = [sys_from_easyspin(s, x) for s, x in zip(items, xitems)]
            out['Sys'] = [r[0] for r in res]
            out['passthrough']['Sys'] = [r[1] for r in res]
        else:
            x = _struct_fields(_one(xs)) if xs is not None else None
            out['Sys'], out['passthrough']['Sys'] = sys_from_easyspin(_one(S), x)
    if 'Exp' in raw:
        xe = tsx.get('Exp')
        out['Exp'], out['passthrough']['Exp'] = exp_from_easyspin(
            _one(raw.pop('Exp')), _struct_fields(_one(xe)) if xe is not None else None)
    if 'Opt' in raw:
        xo = tsx.get('Opt')
        out['Opt'], out['passthrough']['Opt'] = opt_from_easyspin(
            _one(raw.pop('Opt')), _struct_fields(_one(xo)) if xo is not None else None)
    for k, v in raw.items():
        out[k] = _from_mat(v)
    return out

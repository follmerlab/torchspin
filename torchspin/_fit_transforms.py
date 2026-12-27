"""Parameter transforms and persistence helpers for :func:`torchspin.esfit`.

The optimizer of :func:`~torchspin.esfit` can work in transformed coordinates
``u = f(p)`` (``FitOptions.transforms``) while the model always receives the
physical values ``p``. The transforms have the semantics of
:class:`torchspin.ml.ParamSpec`:

- ``'linear'``: ``u = p``.
- ``'log'``: ``u = log10(p)``, ``p = 10**u``; for positive quantities that
  span decades (correlation times, relaxation times).
- ``'softplus'``: ``u = log(expm1(p))``, ``p = log(1 + exp(u))``; for positive
  widths.

This module is private; :func:`torchspin.esfit.reduce_bounds` and the
:class:`~torchspin.esfit.FitResult` persistence methods are the public API.
"""

import re
from typing import Optional

import numpy as np

_LN10 = np.log(10.0)
TRANSFORMS = ('linear', 'log', 'softplus')


# -----------------------------------------------------------------------------
# Elementwise maps (vectorized over a per-parameter list of kinds)
# -----------------------------------------------------------------------------

def _fwd1(kind: str, p):
    p = np.asarray(p, dtype=float)
    if kind == 'linear':
        return p
    with np.errstate(divide='ignore', invalid='ignore'):
        if kind == 'log':
            return np.log10(p)
        if kind == 'softplus':
            # log(expm1(p)) written so it does not overflow for large p
            return p + np.log(-np.expm1(-p))
    raise ValueError(f"unknown transform {kind!r}; use one of {TRANSFORMS}")


def _inv1(kind: str, u):
    u = np.asarray(u, dtype=float)
    if kind == 'linear':
        return u
    if kind == 'log':
        return 10.0 ** u
    if kind == 'softplus':
        return np.logaddexp(0.0, u)
    raise ValueError(f"unknown transform {kind!r}; use one of {TRANSFORMS}")


def _dpdu1(kind: str, p):
    """dp/du as a function of the physical value p."""
    p = np.asarray(p, dtype=float)
    if kind == 'linear':
        return np.ones_like(p)
    if kind == 'log':
        return p * _LN10
    if kind == 'softplus':
        return -np.expm1(-p)          # sigmoid(u) = 1 - exp(-p)
    raise ValueError(f"unknown transform {kind!r}; use one of {TRANSFORMS}")


def forward(kinds, p) -> np.ndarray:
    """``u = f(p)`` elementwise with one transform kind per entry."""
    p = np.asarray(p, dtype=float)
    return np.array([_fwd1(k, v) for k, v in zip(kinds, p)], dtype=float).reshape(p.shape)


def inverse(kinds, u) -> np.ndarray:
    """``p = f^-1(u)`` elementwise."""
    u = np.asarray(u, dtype=float)
    return np.array([_inv1(k, v) for k, v in zip(kinds, u)], dtype=float).reshape(u.shape)


def dp_du(kinds, p) -> np.ndarray:
    """Diagonal of the Jacobian ``dp/du`` at the physical point ``p``."""
    p = np.asarray(p, dtype=float)
    return np.array([_dpdu1(k, v) for k, v in zip(kinds, p)], dtype=float).reshape(p.shape)


# -----------------------------------------------------------------------------
# Parameter handler working in transformed coordinates
# -----------------------------------------------------------------------------

class _TransformedDictView:
    """Stands in for ``ParameterHandler._handler`` (dict style): maps the
    optimizer's ``u`` vector to physical values before building the dict."""

    def __init__(self, owner: 'TransformedParameterHandler'):
        self._owner = owner

    def to_dict(self, u_active: np.ndarray) -> dict:
        return self._owner.inner._handler.to_dict(self._owner.to_physical(u_active))

    def __getattr__(self, name):
        if name.startswith('__') or name == '_owner':
            raise AttributeError(name)
        return getattr(self._owner.inner._handler, name)


class TransformedParameterHandler:
    """Wraps an esfit ``ParameterHandler`` so that the active vector, bounds and
    start point are in transformed coordinates ``u`` while every conversion to
    model input (``to_full``, ``_handler.to_dict``) yields physical values.

    Picklable (module-level, plain attributes), so it travels to the worker
    pool inside the objective partials like the plain handler does.
    """

    def __init__(self, inner, transforms: dict):
        self.inner = inner
        unknown = sorted(set(transforms) - set(inner.pnames))
        if unknown:
            raise ValueError(
                f"FitOptions.transforms names unknown parameter(s) {unknown}; the parameters "
                f"of this fit are {list(inner.pnames)}")
        for name, kind in transforms.items():
            if kind not in TRANSFORMS:
                raise ValueError(
                    f"FitOptions.transforms[{name!r}] = {kind!r}; use one of {TRANSFORMS}")
        self.transforms = dict(transforms)
        names = inner.get_names()
        self.kinds = [self.transforms.get(n, 'linear') for n in names]
        lb_p, ub_p = inner.get_bounds()
        p0_p = np.asarray(inner.p0_active, dtype=float)
        for n, k, lo, v in zip(names, self.kinds, lb_p, p0_p):
            if k == 'linear':
                continue
            if not (np.isfinite(lo) and lo > 0):
                raise ValueError(
                    f"transform {k!r} for parameter {n!r} needs a finite, positive lower bound "
                    f"(got lb = {lo!r}). Give explicit lb/ub with lb > 0; vary-style bounds of "
                    "non-negative fields are clipped at 0, which a log/softplus transform cannot "
                    "represent.")
            if not v > 0:
                raise ValueError(
                    f"transform {k!r} for parameter {n!r} needs a positive start value (got {v!r})")
        self.lb_u = forward(self.kinds, lb_p)
        self.ub_u = forward(self.kinds, ub_p)
        self._handler = _TransformedDictView(self) if inner.is_dict_style else None

    # -- the ParameterHandler interface esfit uses -------------------------------
    def __getattr__(self, name):
        # n_params, n_active, fixed_mask, active_mask, pnames, is_dict_style, ...
        if name == 'inner' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def to_physical(self, u_active) -> np.ndarray:
        return inverse(self.kinds, u_active)

    def to_transformed(self, p_active) -> np.ndarray:
        return forward(self.kinds, p_active)

    def to_vector(self, params) -> np.ndarray:
        return self.to_transformed(self.inner.to_vector(params))

    def to_full(self, u_active) -> np.ndarray:
        return self.inner.to_full(self.to_physical(u_active))

    def get_bounds(self):
        return self.lb_u, self.ub_u

    def get_names(self):
        return self.inner.get_names()

    # -- results back to physical units ------------------------------------------
    def uncertainties_to_physical(self, u_fit: np.ndarray, unc: dict) -> dict:
        """Delta method: ``C_p = D C_u D`` with ``D = diag(dp/du)`` at the fit;
        ``ci95`` is ``u +/- 1.96 sigma_u`` mapped through ``f^-1`` (asymmetric
        in ``p`` for nonlinear transforms); ``corr`` is unchanged by the
        positive diagonal rescaling."""
        if unc.get('pstd') is None:
            return unc
        p_fit = self.to_physical(u_fit)
        d = dp_du(self.kinds, p_fit)
        pstd_u = unc['pstd']
        out = dict(unc)
        out['pstd'] = d * pstd_u
        out['cov'] = unc['cov'] * np.outer(d, d)
        lo = self.to_physical(u_fit - 1.96 * pstd_u)
        hi = self.to_physical(u_fit + 1.96 * pstd_u)
        out['ci95'] = np.column_stack([lo, hi])
        return out


# -----------------------------------------------------------------------------
# Parameter names <-> locations
# -----------------------------------------------------------------------------

_NAME_RE = re.compile(r'^([^.\[\]]+)\.([^.\[\]]+)(?:\[([0-9, ]+)\])?$')
_ARRAY_NAME_RE = re.compile(r'^p([0-9]+)$')


def parse_dict_name(name: str):
    """``'Sys.g[0,2]'`` -> ``('Sys', 'g', (0, 2))``; ``'Sys.tcorr'`` -> ``('Sys', 'tcorr', None)``."""
    m = _NAME_RE.match(name)
    if m is None:
        raise ValueError(f"cannot parse esfit parameter name {name!r}")
    key, field, idx = m.groups()
    index = None if idx is None else tuple(int(s) for s in idx.split(','))
    return key, field, index


def parse_array_name(name: str) -> int:
    m = _ARRAY_NAME_RE.match(name)
    if m is None:
        raise ValueError(f"cannot parse esfit parameter name {name!r} (array style: 'p<i>')")
    return int(m.group(1))


def is_dict_style_names(names) -> bool:
    return any('.' in n for n in names)


def names_to_nested(names, values) -> dict:
    """Rebuild a dict-style ``{key: {field: value}}`` specification (the layout
    of esfit's ``vary``/``lb``/``ub``) from full parameter names and values.
    Array fields are returned as nested lists whose shape is inferred from the
    largest index of each dimension."""
    groups: dict = {}
    for name, v in zip(names, values):
        key, field, index = parse_dict_name(name)
        groups.setdefault(key, {}).setdefault(field, []).append((index, float(v)))
    out: dict = {}
    for key, fields in groups.items():
        out[key] = {}
        for field, entries in fields.items():
            if entries[0][0] is None:
                out[key][field] = entries[0][1]
                continue
            shape = tuple(max(ix[d] for ix, _ in entries) + 1 for d in range(len(entries[0][0])))
            arr = np.zeros(shape)
            for ix, v in entries:
                arr[ix] = v
            out[key][field] = arr.tolist()
    return out


def set_field_element(obj, field: str, index, value: float) -> None:
    """Set ``obj.field`` (or one element of it) to ``value``, keeping the field's
    type (tensor dtype/device, list, array, float); as esfit's handler does."""
    import torch
    original = getattr(obj, field)
    if index is not None:
        if isinstance(original, torch.Tensor):
            arr = original.detach().cpu().numpy().copy()
            arr[index] = value
            setattr(obj, field, torch.tensor(arr, dtype=original.dtype, device=original.device))
        else:
            arr = np.array(original, dtype=float)
            arr[index] = value
            setattr(obj, field, arr.tolist() if isinstance(original, list) else arr)
    else:
        if isinstance(original, torch.Tensor):
            setattr(obj, field, torch.tensor(float(value), dtype=original.dtype, device=original.device))
        else:
            setattr(obj, field, float(value))


def seed_p0(p0, names, values):
    """A copy of ``p0`` with the named parameters set to ``values``.

    Raises ``ValueError`` for a name that does not address a parameter of ``p0``.
    """
    import copy
    if isinstance(p0, dict):
        if not is_dict_style_names(names):
            raise ValueError(
                f"resume holds array-style parameters {list(names)}, but p0 is a dict")
        new = copy.deepcopy(p0)
        for name, v in zip(names, values):
            key, field, index = parse_dict_name(name)
            if key not in new:
                raise ValueError(f"resume parameter {name!r}: key {key!r} not in p0")
            if not hasattr(new[key], field):
                raise ValueError(f"resume parameter {name!r}: p0[{key!r}] has no field {field!r}")
            cur = getattr(new[key], field)
            if index is not None:
                try:
                    import torch
                    shape = tuple(cur.shape) if isinstance(cur, torch.Tensor) else np.shape(cur)
                except Exception:
                    shape = np.shape(cur)
                if len(index) != len(shape) or any(i >= s for i, s in zip(index, shape)):
                    raise ValueError(
                        f"resume parameter {name!r}: index {index} outside {key}.{field} "
                        f"of shape {shape}")
            elif np.ndim(cur) != 0:
                raise ValueError(f"resume parameter {name!r}: {key}.{field} is not a scalar")
            set_field_element(new[key], field, index, v)
        return new
    p = np.array(p0, dtype=float, copy=True)
    for name, v in zip(names, values):
        if '.' in name:
            raise ValueError(
                f"resume holds dict-style parameter {name!r}, but p0 is an array")
        i = parse_array_name(name)
        if i >= p.size:
            raise ValueError(f"resume parameter {name!r} outside p0 of length {p.size}")
        p[i] = v
    return p

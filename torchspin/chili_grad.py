"""chili on the autograd graph: exact first derivatives of slow-motion spectra.

The stochastic Liouville problem is solved with sparse SciPy matrices, off the graph.  Its
derivative along any direction in parameter space costs one more sparse product per Krylov
vector (:func:`torchspin.chili_sle.krylov_derivatives`), so the Jacobian with respect to all
parameters that require grad is computed together with the spectrum, and :class:`_Linear` puts both
on the graph.  First derivatives and the double backward of :func:`torchspin._jacobian.jacobian`
work; second derivatives of the spectrum are not available and come out as NaN.
"""
from __future__ import annotations

import copy

import torch

from torchspin.hamsymm import _grad_tensors, _replaced

__all__ = ['chili_on_graph']

# Sys fields chili depends on smoothly
_FIELDS = ('g', 'gFrame', 'A', 'AFrame', 'D', 'DFrame', 'ee', 'eeFrame', 'lw', 'lwpp', 'gnscale',
           'tcorr', 'logtcorr', 'Diff', 'logDiff')


class _Linear(torch.autograd.Function):
    """``y`` as a function of ``v`` with the given Jacobian ``J`` (dy/dv)."""

    @staticmethod
    def forward(ctx, v, y, J):
        ctx.save_for_backward(v, J)
        return y.clone()

    @staticmethod
    def backward(ctx, u):
        v, J = ctx.saved_tensors
        return _VJP.apply(u, v, J), None, None


class _VJP(torch.autograd.Function):
    """``J' u``: linear in ``u``; how ``J`` depends on ``v`` is not known (NaN, not zero)."""

    @staticmethod
    def forward(ctx, u, v, J):
        ctx.save_for_backward(v, J)
        return J.T @ u

    @staticmethod
    def backward(ctx, w):
        v, J = ctx.saved_tensors
        return J @ w, torch.full_like(v, float('nan')), None


def _groups(v: torch.Tensor) -> list:
    """Elements of ``v`` that move together, as index lists: constants are left out, and elements
    that depend on the parameters in the same way (tied values) need one direction only."""
    from torchspin.hamsymm import _leaves
    leaves = _leaves([v])
    try:
        u = torch.zeros_like(v, requires_grad=True)
        grads = torch.autograd.grad(v, leaves, u, create_graph=True, allow_unused=True)
        g = torch.cat([x.reshape(-1).to(torch.float64) for x in grads if x is not None])
        rows = torch.stack([torch.autograd.grad(x, u, retain_graph=True)[0] for x in g], dim=1)   # dv_i/dleaf_j
    except RuntimeError:
        return [[i] for i in range(v.numel())]
    out: dict = {}
    for i, row in enumerate(rows.tolist()):
        if any(row):
            out.setdefault(tuple(row), []).append(i)
    return list(out.values())


def chili_on_graph(sys, exp, opt):
    """``(x, spectrum)`` of one component, with the spectrum on the graph of the tensors in
    ``sys`` that require grad (``opt``: ChiliSLEOptions)."""
    from torchspin.autograd import inputs_require_grad
    from torchspin.chili_sle import chili_sle
    from torchspin.pepper import _detached
    if inputs_require_grad(exp):
        raise NotImplementedError("chili is differentiable with respect to the spin system only, not the experiment.")
    items = [(name, path, t) for name in vars(sys) if name != 'weight' for path, t in _grad_tensors(getattr(sys, name))]
    bad = sorted({name for name, _, _ in items} - set(_FIELDS))
    if bad:
        raise NotImplementedError(f"chili has no derivatives with respect to Sys.{', Sys.'.join(bad)}.")
    base = _detached(sys)
    if not items:                                          # e.g. a component with only its weight varied
        return chili_sle(base, exp, opt)
    v = torch.cat([t.reshape(-1).to(torch.float64) for _, _, t in items])
    v0 = v.detach()
    where = [(k, j) for k, (_, _, t) in enumerate(items) for j in range(t.numel())]

    def moved(group, h):
        new: dict = {}
        for i in group:
            k, j = where[i]
            new.setdefault(k, items[k][2].detach().clone().reshape(-1))[j] += h
        out, fields = copy.copy(base), {}
        for k, flat in new.items():
            name, path, t = items[k]
            fields[name] = _replaced(fields.get(name, getattr(base, name)), path, flat.reshape(t.shape))
        for name, value in fields.items():
            object.__setattr__(out, name, value)
        return out
    groups, variations = [], []
    for group in _groups(v):
        name = items[where[group[0]][0]][0]
        x = float(v0[group].abs().max())
        if name in ('lw', 'lwpp') and x == 0 and items[where[group[0]][0]][1][-1:] == (0,):
            continue                                       # a Gaussian width has no first-order effect at 0
        h = 1e-5 * x if x > 0 else 1e-5
        groups.append(group)
        variations.append((moved(group, h), moved(group, -h), h))
    if not variations:
        x, y = chili_sle(base, exp, opt)
        return x, y + 0.0 * v.sum()
    x, y, J = chili_sle(base, exp, opt, variations)
    return x, _Linear.apply(v[[g[0] for g in groups]], y, J)

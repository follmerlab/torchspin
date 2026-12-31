"""Exact Jacobian of a spectrum with respect to a few parameters.

``jacobian(f, p)`` runs ``f`` once on the autograd graph and gets one column per parameter
by double backward: the vector-Jacobian product ``g(u) = J^T u`` is linear in the cotangent
``u``, so the derivative of ``g_i`` with respect to ``u`` is column ``i`` of ``J``.  In
``pepper_autograd`` the graph starts at the resonances (first-order perturbation theory at
the diagonalizations the search has done anyway), so a column costs a small part of a
simulation, where a finite difference costs one or two.

A simulator whose result is a sum of independent parts (orientations) hands them to
:func:`add_parts`.  Inside ``jacobian`` the derivatives of each part are then taken at once and
its graph is freed, so the memory does not grow with the number of parts.  A function ``f`` that takes
derivatives of such a result itself (``autograd.grad`` inside ``f``) therefore cannot be used here.
"""
from __future__ import annotations

import threading

import torch

from torchspin import _native
from torchspin._linalg import pool_map

__all__ = ['jacobian']


_local = threading.local()


def _derivatives(y, p):
    """``dy/dp`` by double backward, or None where ``y`` does not depend on ``p``."""
    with torch.enable_grad():
        u = torch.zeros_like(y, requires_grad=True)
        g, = torch.autograd.grad(y, p, u, create_graph=True, allow_unused=True)
    if g is None:
        return None
    J = torch.zeros(y.numel(), p.numel(), dtype=y.dtype)
    if g.requires_grad:
        def column(i):
            with _native.cotangent_only():                     # thread-local
                return torch.autograd.grad(g.reshape(-1)[i], u, retain_graph=True, allow_unused=True)[0]
        # independent backward passes over one retained graph, one per core
        for i, col in enumerate(pool_map(column, list(range(p.numel())))):
            if col is not None:
                J[:, i] = col
    return J


def add_parts(parts):
    """Sum of the 1-D tensors returned by the functions ``parts``.  Inside :func:`jacobian` the
    result carries its first derivatives by the parameters instead of the graph of every part."""
    p = getattr(_local, 'p', None)
    total, J = 0.0, None
    for part in parts:
        y = part()
        Jy = _derivatives(y, p) if p is not None and torch.is_grad_enabled() and y.requires_grad else None
        if Jy is not None:
            J = Jy if J is None else J + Jy
            y = y.detach()
        total = total + y
    return total if J is None else total + J @ (p - p.detach()).reshape(-1).to(J.dtype)


def jacobian(f, p: torch.Tensor):
    """``(y, J)`` with ``y = f(p)`` (1-D, detached) and ``J[:, i] = dy/dp_i``."""
    p = p.detach().clone().requires_grad_()
    before = getattr(_local, 'p', None)
    _local.p = p
    try:
        with torch.enable_grad():
            y = f(p).reshape(-1)
    finally:
        _local.p = before
    J = _derivatives(y, p) if y.requires_grad else None
    return y.detach(), torch.zeros(y.numel(), p.numel(), dtype=y.dtype) if J is None else J

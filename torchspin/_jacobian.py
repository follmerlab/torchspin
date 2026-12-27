"""Exact Jacobian of a spectrum with respect to a few parameters.

``jacobian(f, p)`` runs ``f`` once on the autograd graph and gets one column per parameter
by double backward: the vector-Jacobian product ``g(u) = J^T u`` is linear in the cotangent
``u``, so the derivative of ``g_i`` with respect to ``u`` is column ``i`` of ``J``.  In
``pepper_autograd`` the graph starts at the resonances (first-order perturbation theory at
the diagonalizations the search has done anyway), so a column costs a small part of a
simulation, where a finite difference costs one or two.
"""
from __future__ import annotations

import torch

from torchspin import _native
from torchspin._linalg import pool_map

__all__ = ['jacobian']


def jacobian(f, p: torch.Tensor):
    """``(y, J)`` with ``y = f(p)`` (1-D, detached) and ``J[:, i] = dy/dp_i``."""
    p = p.detach().clone().requires_grad_()
    with torch.enable_grad():
        y = f(p).reshape(-1)
        J = torch.zeros(y.numel(), p.numel(), dtype=y.dtype)
        if not y.requires_grad:
            return y.detach(), J
        u = torch.zeros_like(y, requires_grad=True)
        g, = torch.autograd.grad(y, p, u, create_graph=True)
    if g.requires_grad:
        def column(i):
            with _native.cotangent_only():                     # thread-local
                return torch.autograd.grad(g.reshape(-1)[i], u, retain_graph=True, allow_unused=True)[0]
        # independent backward passes over one retained graph, one per core
        for i, col in enumerate(pool_map(column, list(range(p.numel())))):
            if col is not None:
                J[:, i] = col
    return y.detach(), J

"""Levenberg-Marquardt least squares with simple bounds, for models with an exact Jacobian.

A parameter on a bound whose gradient points outward is held there and the damped step is
solved for the others, so a fit that ends on a bound converges as fast as one that does not
(SciPy's ``'trf'`` stays strictly inside the bounds and creeps toward them).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import OptimizeResult

__all__ = ['bounded_lm']


def _damped_step(x, g, H, damping, free, lb, ub):
    """Solve ``(H + diag(damping)) s = -g`` over ``free``; a parameter that would cross a
    bound is stopped there and the rest is solved again."""
    free = free.copy()
    s = np.zeros_like(x)
    while free.any():
        f, b = np.flatnonzero(free), np.flatnonzero(~free)
        A = H[np.ix_(f, f)] + np.diag(damping[f])
        s[f] = np.linalg.solve(A, -(g[f] + H[np.ix_(f, b)] @ s[b]))
        out = free & ((x + s < lb) | (x + s > ub))
        if not out.any():
            break
        s[out] = np.clip(x[out] + s[out], lb[out], ub[out]) - x[out]
        free &= ~out
    return np.clip(x + s, lb, ub) - x


def scaled_inverse(J: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """``(J' J)^-1`` with the columns of ``J`` scaled to unit length for the inversion.

    Without the scaling, parameters of very different size (a rate of 1e8 next to a g value)
    make ``J' J`` numerically singular and a pseudo-inverse drops the variance of one of them.
    A parameter that takes part in a direction the data do not determine (singular value
    below ``rtol`` times the largest) gets NaN in its row and column."""
    n = J.shape[1]
    norms = np.linalg.norm(J, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    _, s, vt = np.linalg.svd(J / norms, full_matrices=True)
    s = np.concatenate([s, np.zeros(n - len(s))])
    ok = s > rtol * max(s.max(initial=0.0), 1e-300)
    inv = (vt[ok].T / s[ok] ** 2) @ vt[ok]
    lost = np.any(np.abs(vt[~ok]) > 1e-3, axis=0)
    inv[lost, :] = np.nan
    inv[:, lost] = np.nan
    return inv / np.outer(norms, norms)


def bounded_lm(fun, x0, jac, bounds, max_nfev: int = 100, ftol: float = 1e-8, xtol: float = 1e-8,
               gtol: float = 1e-8) -> OptimizeResult:
    """Minimize ``0.5 * sum(fun(x)**2)`` within ``bounds``.

    ``jac(x)`` is called only at accepted points, ``fun`` once per trial step (at most
    ``max_nfev`` times).  Steps are scaled by the largest column norms met so far (Moré), the
    damping follows Nielsen's rule.  Tolerances are relative: reduction of the cost
    (``ftol``), scaled step (``xtol``), cosine between the residuals and a column (``gtol``).
    """
    lb, ub = (np.asarray(b, dtype=float) for b in bounds)
    x = np.clip(np.asarray(x0, dtype=float), lb, ub)
    r = fun(x)
    J = jac(x)
    nfev = njev = 1
    F = 0.5 * float(r @ r)
    scale = np.zeros(x.size)
    mu, nu = 1e-3, 2.0
    messages = {0: 'The maximum number of function evaluations is exceeded.',
                1: '`gtol` termination condition is satisfied.',
                2: '`ftol` termination condition is satisfied.',
                3: '`xtol` termination condition is satisfied.'}
    status = 0
    while status == 0:
        g, H = J.T @ r, J.T @ J
        scale = np.maximum(scale, np.sqrt(np.diag(H)))
        D = np.where(scale > 0, scale, 1.0)
        free = ~(((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0)))
        if not free.any() or np.max(np.abs(g[free]) / D[free]) <= gtol * np.sqrt(2.0 * F):
            status = 1
            break
        accepted = False
        while not accepted and status == 0 and nfev < max_nfev:
            s = _damped_step(x, g, H, mu * D ** 2, free, lb, ub)
            predicted = -float(g @ s + 0.5 * s @ H @ s)
            small = np.linalg.norm(D * s) <= xtol * (xtol + np.linalg.norm(D * x))
            if small:
                status = 3
            if predicted > 0:
                r_new = fun(x + s)
                nfev += 1
                F_new = 0.5 * float(r_new @ r_new)
                actual = F - F_new
                if predicted <= ftol * F and abs(actual) <= ftol * F:
                    status = 2
                if actual > 0:
                    x, r, F, accepted = np.clip(x + s, lb, ub), r_new, F_new, True
                    mu = max(mu * max(1.0 / 3.0, 1.0 - (2.0 * actual / predicted - 1.0) ** 3), 1e-15)
                    nu = 2.0
            if not accepted:
                mu, nu = mu * nu, 2.0 * nu
        if not accepted or nfev >= max_nfev:
            break
        if status == 0:
            J = jac(x)
            njev += 1
    return OptimizeResult(x=x, fun=r, jac=J, cost=F, nfev=nfev, njev=njev, success=status > 0,
                          status=status, message=messages[status])

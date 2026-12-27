"""Bridge to the compiled kernels (``torchspin/_ckernels.c``).

Every kernel has a torch implementation that remains the reference and the fallback: when
the extension was not built, on CUDA, for other dtypes, or with ``ENABLED = False``
(environment ``TORCHSPIN_NATIVE=0``), the callers run the torch code.

Differentiability: a kernel that can sit on the autograd graph has a compiled backward, and
a compiled forward derivative for Jacobians.  True second derivatives, forward-mode AD and
``torch.func`` transforms use the torch implementation, so every derivative the torch code
offers stays available.

Threads: ctypes releases the GIL, so batches are split over a thread pool.  Each matrix is
handled on its own, so results do not depend on the number of threads.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from torchspin.parallel import inner_threads

__all__ = ['ENABLED', 'available', 'usable', 'eigh', 'levels', 'triangles', 'zones']

ENABLED = os.environ.get('TORCHSPIN_NATIVE', '1').strip().lower() not in ('0', 'false', 'off', 'no')

_F64, _C128 = torch.float64, torch.complex128
_D, _I = ctypes.c_double, ctypes.c_int64
_P = ctypes.c_void_p

#: Largest matrix diagonalized by the compiled solver (LAPACK beyond it).
EIGH_MAX_DIM = 48
# Below this estimated work (matrices x dim^3) the pool costs more than it saves.
_POOL_MIN_WORK = 2.0e5


def _load():
    try:
        from torchspin import _ckernels
        lib = ctypes.CDLL(_ckernels.__file__)
        for name, args, res in (
                ('ts_triangles', [_I, _P, _P, _I, _I, _P, _P, _D, _D, _I, _P], None),
                ('ts_triangles_vjp', [_I, _P, _P, _I, _I, _P, _P, _D, _D, _I, _P, _P, _P, _P], None),
                ('ts_zones', [_I, _I, _I, _I, _P, _P, _P, _D, _D, _I, _P], None),
                ('ts_zones_vjp', [_I, _I, _I, _I, _P, _P, _P, _D, _D, _I, _P, _P, _P, _P], None),
                ('ts_triangles_jvp', [_I, _P, _P, _I, _I, _P, _P, _D, _D, _I, _P, _P, _P, _P], None),
                ('ts_zones_jvp', [_I, _I, _I, _I, _P, _P, _P, _D, _D, _I, _P, _P, _P, _P], None),
                ('ts_eigh', [_I, _I, _P, _P, _P], _I),
                ('ts_levels', [_I, _I, _I, _P, _P, _P, _P, _P, _P], _I)):
            f = getattr(lib, name)
            f.argtypes, f.restype = args, res
        return lib
    except (ImportError, OSError, AttributeError):
        return None


_lib = _load()
_executors: dict = {}


def available() -> bool:
    """True when the compiled kernels are built and enabled."""
    return _lib is not None and ENABLED


def usable(*tensors) -> bool:
    """Compiled kernels apply: plain CPU tensors outside ``torch.func`` transforms and
    forward-mode AD."""
    if _lib is None or not ENABLED:
        return False
    if torch._C._functorch.peek_interpreter_stack() is not None:
        return False
    if torch.autograd.forward_ad._current_level >= 0:
        return False
    return all(type(t) in (torch.Tensor, torch.nn.Parameter) and t.device.type == 'cpu' and not t.is_conj()
               and not t.is_neg() for t in tensors)


def _run(fn, n_items: int, work: float) -> list:
    """``fn(start, stop)`` over ``n_items``, in the pool when the work pays for it."""
    w = min(inner_threads(), n_items)
    if w <= 1 or work < _POOL_MIN_WORK:
        return [fn(0, n_items)]
    ex = _executors.get(w)
    if ex is None:
        ex = _executors[w] = ThreadPoolExecutor(w, thread_name_prefix='torchspin-native')
    parts = min(n_items, 3 * w)                      # more parts than workers: cores differ in speed
    cuts = [n_items * k // parts for k in range(parts + 1)]
    return list(ex.map(lambda ab: fn(*ab), zip(cuts[:-1], cuts[1:])))


def eigh(H: torch.Tensor):
    """``(E, V)`` of a batch of complex Hermitian matrices, or None if one did not converge."""
    n = H.shape[-1]
    A = H.detach().reshape(-1, n, n).contiguous()
    nb = A.shape[0]
    E = torch.empty(nb, n, dtype=_F64)
    V = torch.empty(nb, n, n, dtype=_C128)
    a, e, v = A.data_ptr(), E.data_ptr(), V.data_ptr()
    s = 16 * n * n
    rc = _run(lambda i, j: _lib.ts_eigh(j - i, n, a + i * s, e + 8 * n * i, v + i * s), nb, nb * n ** 3)
    if any(rc):
        return None
    return E.reshape(H.shape[:-1]), V.reshape(H.shape)


def levels(H0, mu, nvec, B):
    """Energies and slopes dE/dB, ``(M, nB, n)`` each, of ``H0 - B nvec[m].mu`` for all
    orientations and fields; None if a diagonalization did not converge.  No autograd."""
    H0 = H0.detach().to(_C128).contiguous()
    mu = mu.detach().to(_C128).contiguous()
    nvec = nvec.detach().to(_F64).contiguous()
    B = B.detach().to(_F64).contiguous()
    M, nB, n = nvec.shape[0], B.numel(), H0.shape[0]
    E = torch.empty(M, nB, n, dtype=_F64)
    D = torch.empty(M, nB, n, dtype=_F64)
    h, u, x, b, e, d = (t.data_ptr() for t in (H0, mu, nvec, B, E, D))
    s = 8 * nB * n
    rc = _run(lambda i, j: _lib.ts_levels(j - i, nB, n, h, u, x + 24 * i, b, e + s * i, d + s * i),
              M, M * nB * n ** 3)
    return None if any(rc) else (E, D)


def _dense(*ts):
    return tuple(t.detach().contiguous() for t in ts)


def _any(t, like):
    return torch.zeros_like(like) if t is None else t.detach().contiguous()


class _Kernel:
    """One projection: its compiled value, VJP and JVP, and the torch reference.

    ``x`` = (positions, amplitudes, weights) are the differentiable inputs, ``c`` =
    (tri or None, x0, delta, n) the constants."""

    def __init__(self, name):
        self.name = name

    def _head(self, x, c):
        p, a, w = x
        if self.name == 'triangles':
            return (c[0].shape[0], c[0].data_ptr(), w.data_ptr(), p.shape[0], p.shape[1], p.data_ptr(),
                    a.data_ptr(), *c[1:])
        return (p.shape[0], p.shape[1], a.shape[1], w.shape[0], p.data_ptr(), a.data_ptr(), w.data_ptr(), *c[1:])

    def value(self, x, c):
        x = _dense(*x)
        spec = torch.zeros(c[3], dtype=_F64)
        getattr(_lib, f'ts_{self.name}')(*self._head(x, c), spec.data_ptr())
        return spec

    def vjp(self, x, g, c):
        x = _dense(*x)
        g = g.detach().contiguous()
        out = tuple(torch.zeros_like(t) for t in x)
        getattr(_lib, f'ts_{self.name}_vjp')(*self._head(x, c), g.data_ptr(), *(t.data_ptr() for t in out))
        return out

    def jvp(self, x, dx, c):
        x = _dense(*x)
        dx = [_any(d, t) for d, t in zip(dx, x)]
        spec = torch.zeros(c[3], dtype=_F64)
        getattr(_lib, f'ts_{self.name}_jvp')(*self._head(x, c), *(d.data_ptr() for d in dx), spec.data_ptr())
        return spec

    def reference(self, x, c):
        from torchspin import _projection as pj
        if self.name == 'triangles':
            return pj._projecttriangles_torch(c[0], x[2], x[0], x[1], *c[1:])
        return pj._projectzones_torch(*x, *c[1:])


_KERNELS = {k: _Kernel(k) for k in ('triangles', 'zones')}


_mode = threading.local()


@contextlib.contextmanager
def cotangent_only():
    """Inside, a double backward differentiates the projection's VJP with respect to the
    cotangent only (:func:`torchspin._jacobian.jacobian`, which asks for nothing else).
    torch marks every input of a custom function as needed whatever ``inputs=`` says, so
    the second derivatives would otherwise be computed and thrown away."""
    prev = getattr(_mode, 'cotangent_only', False)
    _mode.cotangent_only = True
    try:
        yield
    finally:
        _mode.cotangent_only = prev


class _Project(torch.autograd.Function):
    """Projection on the graph.  Backward: :class:`_ProjectVJP`, itself differentiable."""

    @staticmethod
    def forward(ctx, p, a, w, kernel, tri, x0, delta, n):
        ctx.save_for_backward(p, a, w, tri)
        ctx.par = (kernel, x0, delta, n)
        return kernel.value((p, a, w), (tri, x0, delta, n))

    @staticmethod
    def backward(ctx, g):
        p, a, w, tri = ctx.saved_tensors
        kernel, *c = ctx.par
        return (*_ProjectVJP.apply(p, a, w, g, kernel, tri, *c), None, None, None, None, None)


class _ProjectVJP(torch.autograd.Function):
    """The compiled VJP as a function of the inputs and the cotangent ``g``.  Its derivative
    with respect to ``g`` is the compiled JVP (Jacobians by double backward,
    :mod:`torchspin._jacobian`); second derivatives with respect to the positions,
    amplitudes and weights, and everything beyond, go through the torch reference."""

    @staticmethod
    def forward(ctx, p, a, w, g, kernel, tri, x0, delta, n):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(p, a, w, g, tri)
        ctx.par = (kernel, x0, delta, n)
        return kernel.vjp((p, a, w), g, (tri, x0, delta, n))

    @staticmethod
    def backward(ctx, *u):
        *x, g, tri = ctx.saved_tensors
        kernel, *c = ctx.par
        c = (tri, *c)
        need = ctx.needs_input_grad[:4]
        none = (None,) * 5
        if all(t is None for t in u) or not any(need):
            return (None,) * 4 + none
        if (getattr(_mode, 'cotangent_only', False) or not any(need[:3])) and not torch.is_grad_enabled():
            return (None, None, None, kernel.jvp(x, u, c)) + none
        again = torch.is_grad_enabled()
        with torch.enable_grad():
            # aliases: a gradient with respect to one must not run through the history of another
            v = [t.view_as(t) if t.requires_grad else t.detach().requires_grad_() for t in (*x, g)]
            first = torch.autograd.grad(kernel.reference(v[:3], c), v[:3], v[3], create_graph=True,
                                        allow_unused=True)
            pairs = [(f, t) for f, t in zip(first, u) if f is not None and t is not None and f.requires_grad]
            act = [t for t, k in zip(v, need) if k]
            res = iter(torch.autograd.grad([f for f, _ in pairs], act, [t for _, t in pairs], create_graph=again,
                                           allow_unused=True)) if pairs else iter([None] * len(act))
        return tuple(next(res) if k else None for k in need) + none


def triangles(tri, areas, fun, amp, x0: float, delta: float, n: int) -> torch.Tensor:
    """Compiled :func:`torchspin._projection.projecttriangles_t`."""
    return _Project.apply(fun, amp, areas, _KERNELS['triangles'], tri.contiguous(), float(x0), float(delta), int(n))


def zones(pos, amp, w, x0: float, delta: float, n: int) -> torch.Tensor:
    """Compiled :func:`torchspin._projection.projectzones_t`."""
    return _Project.apply(pos, amp, w, _KERNELS['zones'], None, float(x0), float(delta), int(n))

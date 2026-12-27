"""Bridge to the compiled kernels (``torchspin/_ckernels.c``).

Every kernel has a torch implementation that remains the reference and the fallback: when
the extension was not built, on CUDA, for other dtypes, or with ``ENABLED = False``
(environment ``TORCHSPIN_NATIVE=0``), the callers run the torch code.

Differentiability: a kernel that can sit on the autograd graph has a compiled backward.  A
backward that must itself be differentiable (``create_graph=True``), forward-mode AD and
``torch.func`` transforms use the torch implementation, so every derivative the torch code
offers stays available.

Threads: ctypes releases the GIL, so batches are split over a thread pool.  Each matrix is
handled on its own, so results do not depend on the number of threads.
"""
from __future__ import annotations

import ctypes
import os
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


def _torch_vjp(ref, inputs, needs, g):
    """Differentiable backward: the VJP of the torch reference, kept on the graph."""
    act = [t for t, k in zip(inputs, needs) if k]
    with torch.enable_grad():
        out = ref(*inputs)
        gr = iter(torch.autograd.grad(out, act, g, create_graph=True, allow_unused=True))
    return tuple(next(gr) if k else None for k in needs)


class _Triangles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fun, amp, areas, tri, x0, delta, n):
        ctx.save_for_backward(fun, amp, areas, tri)
        ctx.par = (x0, delta, n)
        f, a, w, t = _dense(fun, amp, areas, tri)
        spec = torch.zeros(n, dtype=_F64)
        _lib.ts_triangles(t.shape[0], t.data_ptr(), w.data_ptr(), f.shape[0], f.shape[1], f.data_ptr(),
                          a.data_ptr(), x0, delta, n, spec.data_ptr())
        return spec

    @staticmethod
    def backward(ctx, g):
        fun, amp, areas, tri = ctx.saved_tensors
        x0, delta, n = ctx.par
        if torch.is_grad_enabled():
            from torchspin._projection import _projecttriangles_torch as ref
            return _torch_vjp(lambda f, a, w: ref(tri, w, f, a, x0, delta, n), (fun, amp, areas),
                              ctx.needs_input_grad[:3], g) + (None,) * 4
        f, a, w, t, g = _dense(fun, amp, areas, tri, g)
        gf, ga, gw = torch.zeros_like(f), torch.zeros_like(a), torch.zeros_like(w)
        _lib.ts_triangles_vjp(t.shape[0], t.data_ptr(), w.data_ptr(), f.shape[0], f.shape[1], f.data_ptr(),
                              a.data_ptr(), x0, delta, n, g.data_ptr(), gf.data_ptr(), ga.data_ptr(),
                              gw.data_ptr())
        return gf, ga, gw, None, None, None, None


class _Zones(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos, amp, w, x0, delta, n):
        ctx.save_for_backward(pos, amp, w)
        ctx.par = (x0, delta, n)
        p, a, z = _dense(pos, amp, w)
        spec = torch.zeros(n, dtype=_F64)
        _lib.ts_zones(p.shape[0], p.shape[1], a.shape[1], z.shape[0], p.data_ptr(), a.data_ptr(), z.data_ptr(),
                      x0, delta, n, spec.data_ptr())
        return spec

    @staticmethod
    def backward(ctx, g):
        pos, amp, w = ctx.saved_tensors
        x0, delta, n = ctx.par
        if torch.is_grad_enabled():
            from torchspin._projection import _projectzones_torch as ref
            return _torch_vjp(lambda p, a, z: ref(p, a, z, x0, delta, n), (pos, amp, w),
                              ctx.needs_input_grad[:3], g) + (None,) * 3
        p, a, z, g = _dense(pos, amp, w, g)
        gp, ga, gz = torch.zeros_like(p), torch.zeros_like(a), torch.zeros_like(z)
        _lib.ts_zones_vjp(p.shape[0], p.shape[1], a.shape[1], z.shape[0], p.data_ptr(), a.data_ptr(),
                          z.data_ptr(), x0, delta, n, g.data_ptr(), gp.data_ptr(), ga.data_ptr(), gz.data_ptr())
        return gp, ga, gz, None, None, None


def triangles(tri, areas, fun, amp, x0: float, delta: float, n: int) -> torch.Tensor:
    """Compiled :func:`torchspin._projection.projecttriangles_t`."""
    return _Triangles.apply(fun, amp, areas, tri, float(x0), float(delta), int(n))


def zones(pos, amp, w, x0: float, delta: float, n: int) -> torch.Tensor:
    """Compiled :func:`torchspin._projection.projectzones_t`."""
    return _Zones.apply(pos, amp, w, float(x0), float(delta), int(n))

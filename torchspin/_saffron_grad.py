"""Time-domain signals of saffron's ideal-pulse algorithm for gradients at equal levels.

:mod:`torchspin.saffron_batch` works with the levels and states of the nuclear
Hamiltonians.  Their derivatives do not exist where levels coincide (equivalent nuclei,
no field, no coupling), although the signal itself is smooth there.  Here the same
pathways are written with propagators ``exp(-2 pi i H t)`` in the product basis; the
overlap matrix of the two manifolds is then the identity.  The derivative of the
propagator (:func:`torchspin._linalg.propagators`) has no denominators that can vanish.
It costs two to eight times as much, so orientations without close levels do not use it.
"""
from __future__ import annotations


import torch

from torchspin._linalg import propagators

# (dimension, sign) of every incremented free evolution, by incrementation scheme id
SCHEMES = {1: [(0, 1)], 2: [(0, 1), (0, 1)], 3: [(0, 1), (0, -1)], 11: [(0, 1), (1, 1)],
           12: [(0, 1), (1, 1), (0, 1)], 14: [(0, 1), (0, 1), (1, 1)],
           15: [(0, 1), (1, 1), (1, 1), (0, 1)], 17: [(0, 1), (0, 1), (1, 1), (1, 1)]}



def _adj(X: torch.Tensor) -> torch.Tensor:
    return X.conj().transpose(-1, -2)


def _delay(H: torch.Tensor, t: float) -> torch.Tensor:
    return propagators(H, torch.tensor([t], dtype=torch.float64, device=H.device))[..., 0, :, :]


def pathways(exp_id: int, exp, Ha: torch.Tensor, Hb: torch.Tensor) -> list:
    """``(G, D, free_l, free_r)`` of a predefined sequence, as ``saffron_batch.pathways``
    without the prefactor: start and detection matrices ``(K, N, N)`` and the manifold
    (1 = alpha, 2 = beta) left and right of every incremented evolution."""
    Pa, Pb = _delay(Ha, exp.tau), _delay(Hb, exp.tau)
    G, D = Pa @ _adj(Pb), _adj(Pa) @ Pb
    if exp_id == 1:                                                   # 2pESEEM
        return [(G, D, [1, 2], [2, 1])]
    t_g, t_d = {2: (exp.T, 0.0), 3: (exp.T, exp.T), 4: (exp.t1, exp.t2)}[exp_id]
    out = []
    for first, second, (H1, H2) in ((1, 2, (Ha, Hb)), (2, 1, (Hb, Ha))):
        G_, D_ = G, D
        if t_g != 0:
            U = _delay(H1, t_g)
            G_ = U @ G_ @ _adj(U)
        if t_d != 0:
            U = _delay(H2, t_d)
            D_ = _adj(U) @ D_ @ U
        free = [first] if exp_id == 2 else [first, second]
        out.append((G_, D_, free, free))
    return out


def custom_pathway(exp, free_l, free_r, H: tuple) -> tuple:
    """``(G, D, mixing)`` of one pathway of a custom sequence: the delays before the first
    incremented one, after the last one, and between two of them."""
    eye = torch.eye(H[0].shape[-1], dtype=H[0].dtype, device=H[0].device).expand_as(H[0])
    blocks, left, right = [], eye, eye
    for i, inc in enumerate(exp.Inc):
        if exp.t[i] > 0:
            left = _delay(H[free_l[i] - 1], exp.t[i]) @ left
            right = right @ _adj(_delay(H[free_r[i] - 1], exp.t[i]))
        if inc != 0:
            blocks.append((left, right))
            left, right = eye, eye
    return blocks[0][0] @ blocks[0][1], right @ left, blocks[1:]


class Steps:
    """Propagators of the incremented delays, made once per manifold and dimension."""

    def __init__(self, H: tuple, n_points, dt):
        self.H, self.cache = H, {}
        self.t = [torch.arange(int(n), dtype=torch.float64, device=H[0].device) * d for n, d in zip(n_points, dt)]

    def __call__(self, manifold: int, dim: int) -> torch.Tensor:
        key = (manifold, dim)
        if key not in self.cache:
            self.cache[key] = propagators(self.H[manifold - 1], self.t[dim])
        return self.cache[key]


def signal(scheme_id: int, steps: Steps, free_l, free_r, G: torch.Tensor, D: torch.Tensor,
           mixing=()) -> torch.Tensor:
    """Signal summed over the K orientations, ``(n,)`` or ``(n1, n2)``:
    ``Tr(D P_m L_m-1 ... P_1 G Q_1 ... R_m-1 Q_m)`` with ``P = U(t)``, ``Q = U(t)^+`` of the
    incremented delays and the mixing pairs ``(L, R)`` between them."""
    evolutions = [(d, *((steps(l, d), _adj(steps(r, d))) if s > 0 else (_adj(steps(l, d)), steps(r, d))))
                  for (d, s), l, r in zip(SCHEMES[scheme_id], free_l, free_r)]
    two = any(d for d, *_ in evolutions)
    # a last evolution in a dimension of its own acts on the detector: the two factors
    # then depend on one dimension each
    split = two and all(d != evolutions[-1][0] for d, *_ in evolutions[:-1])
    K, N = G.shape[0], G.shape[-1]
    M = G.reshape(K, 1, 1, N, N)
    for a, (d, P, Q) in enumerate(evolutions[:-1] if split else evolutions):
        axis = 2 if d == 0 else 1                                     # the other dimension
        M = P.unsqueeze(axis) @ M @ Q.unsqueeze(axis)
        if a < len(mixing):
            L, R = mixing[a]
            M = L.reshape(K, 1, 1, N, N) @ M @ R.reshape(K, 1, 1, N, N)
    if split:
        _, P, Q = evolutions[-1]
        Dk = Q @ D.unsqueeze(1) @ P                                   # (K, n2, N, N)
        M = M.squeeze(2)                                              # (K, n1, N, N)
        return (M.permute(1, 0, 2, 3).reshape(M.shape[1], -1)
                @ Dk.permute(0, 3, 2, 1).reshape(-1, Dk.shape[1]))
    out = (M * D.transpose(-1, -2).reshape(K, 1, 1, N, N)).sum(dim=(0, 3, 4))
    return out if two else out[:, 0]


def predefined(exp_id: int, scheme_id: int, exp, amp: torch.Tensor, Ha: torch.Tensor, Hb: torch.Tensor) -> list:
    """Signals of the pathways of a predefined sequence, summed over the orientations of
    ``Ha``, ``Hb`` ``(K, N, N)`` with the weights ``amp`` ``(K,)``."""
    steps = Steps((Ha, Hb), exp.nPoints, exp.dt)
    return [signal(scheme_id, steps, fl, fr, amp.reshape(-1, 1, 1) * G, D)
            for G, D, fl, fr in pathways(exp_id, exp, Ha, Hb)]

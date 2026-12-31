"""When a coupling may be left out of a Hamiltonian."""
from __future__ import annotations

import torch
from torch.autograd import forward_ad


def absent(t) -> bool:
    """True if the coupling *t* contributes neither a value nor a derivative.

    That holds for a missing coupling (``None``) and for a constant zero.  A zero that is a
    parameter (it requires a gradient, or carries a forward-mode tangent) is not absent: the
    Hamiltonian does not depend on its value now, but its derivative is the coupling operator.
    """
    if t is None:
        return True
    if not torch.is_tensor(t):
        t = torch.as_tensor(t)
    if t.requires_grad or forward_ad.unpack_dual(t).tangent is not None:
        return False
    return not bool(t.any())

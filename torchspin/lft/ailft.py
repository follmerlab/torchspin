"""Ligand-field parameters from ORCA's ab initio ligand field theory (AILFT) output.

:func:`read_ailft` reads the one-electron ligand-field matrix, the Racah parameters and the
spin-orbit constant that ORCA fits to a CASSCF or NEVPT2 calculation of a d^n ion
(``%casscf ... actorbs dorbs end``), in the conventions of :mod:`torchspin.lft.ddn`: use them as
they are, or as the start of a fit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["AILFT", "read_ailft"]

HARTREE_CM = 219474.6313632
_ORDER = ("dx2-y2", "dxy", "dxz", "dyz", "dz2")
_NUM = r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class AILFT:
    """AILFT parameters of a d^n ion (cm^-1), from :func:`read_ailft`.

    Attributes
    ----------
    n : int
        Number of d electrons.
    V : numpy.ndarray, shape (5, 5)
        Ligand-field matrix in the order of :mod:`torchspin.lft` (x2-y2, xy, xz, yz, z2), traceless,
        in the axes of the ORCA geometry.  ORCA prints it to 1e-6 hartree (0.2 cm^-1).
    B, C : float
        Racah parameters.
    zeta : float or None
        One-electron spin-orbit constant (``None`` if the output has none).
    method : str
        ``'CASSCF'`` or ``'NEVPT2'``: the energies the parameters were fitted to.
    methods : tuple of str
        The parameter sets in the file.
    """

    n: int
    V: np.ndarray
    B: float
    C: float
    zeta: float | None
    method: str
    methods: tuple

    @property
    def params(self) -> dict:
        """Keywords for :func:`torchspin.lft.dn2sys` and the functions of ``lft.ddn`` (``units='cm^-1'``)."""
        if self.zeta is None:
            raise ValueError("the output has no spin-orbit constant; build the parameters with your own zeta")
        return dict(B=self.B, C=self.C, zeta=self.zeta, V=self.V.copy())


def read_ailft(filename: str | Path, method: str | None = None) -> AILFT:
    """Read AILFT parameters from an ORCA output file.

    Parameters
    ----------
    filename : str or Path
        Main ORCA output (ORCA 5 or 6) of a CASSCF calculation with ``actorbs dorbs``.
    method : {'NEVPT2', 'CASSCF'}, optional
        Which fit to read.  Default: NEVPT2 if the file has it, else CASSCF; ``result.method`` tells.

    Returns
    -------
    AILFT

    Raises
    ------
    ValueError
        If the file has no AILFT section, not the requested one, or an f shell.

    Notes
    -----
    If the file holds several AILFT runs (e.g. an optimization), the last one is read.

    Examples
    --------
    ::

        lf = lft.read_ailft('cof2.out')
        sys, sh = lft.dn2sys(lf.n, lf.params, units='cm^-1', spin='ground')
    """
    lines = Path(filename).read_text(encoding="utf-8", errors="replace").splitlines()
    heads = [(m[1].upper(), i) for i, x in enumerate(lines) if (m := re.search(r"AILFT MATRIX ELEMENTS \((.+?)\)", x))]
    if not heads:
        raise ValueError(f"{Path(filename).name} has no AILFT section: run ORCA's CASSCF with 'actorbs dorbs'")
    found = tuple(dict.fromkeys(h for h, _ in heads))
    want = method.upper() if method else "NEVPT2" if "NEVPT2" in found else found[0]
    if want not in found:
        raise ValueError(f"{Path(filename).name} has AILFT parameters for {', '.join(found)}, not {want}")
    start = [i for h, i in heads if h == want][-1]
    stop = min([i for _, i in heads if i > start], default=len(lines))
    head = next((i for i in range(start, stop) if lines[i].split()[:1] == ["Orbital"]), None)
    if head is None:
        raise ValueError(f"{Path(filename).name}: the AILFT matrix could not be found")
    names = lines[head].split()[1:]
    if sorted(names) != sorted(_ORDER):
        raise ValueError(f"only d shells are supported, the file has the orbitals {', '.join(names)}")
    rows = [lines[head + 1 + i].split() for i in range(5)]
    if [r[0] for r in rows] != names or any(len(r) != 6 for r in rows):
        raise ValueError(f"{Path(filename).name}: the AILFT matrix is not in a known format")
    V = np.array([[float(v) for v in r[1:]] for r in rows]) * HARTREE_CM
    p = [names.index(o) for o in _ORDER]
    V = V[np.ix_(p, p)]
    V = 0.5 * (V + V.T)
    V -= np.eye(5) * np.trace(V) / 5

    def value(pattern, lo, hi):
        """Hartree value (more digits) or the cm^-1 value of the first line that matches."""
        for x in lines[lo:hi]:
            if re.match(pattern, x):
                if m := re.search(rf"({_NUM}) a\.u\.", x):
                    return float(m[1]) * HARTREE_CM
                if m := re.search(rf"({_NUM}) cm", x):
                    return float(m[1])
        return None
    B, C = value(r"\s*B\s+=", start, stop), value(r"\s*C\s+=", start, stop)
    if B is None or C is None:
        raise ValueError(f"{Path(filename).name}: no Racah parameters in the AILFT section")
    nel = [int(m[1]) for x in lines[:start] if (m := re.match(r"\s*Number of active electrons\s+\.*\s+(\d+)", x))]
    if not nel:
        raise ValueError(f"{Path(filename).name}: the number of active electrons could not be found")
    return AILFT(n=nel[-1], V=V, B=B, C=C, zeta=value(r"\s*SOC constant zeta", start, len(lines)), method=want, methods=found)

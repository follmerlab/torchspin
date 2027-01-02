"""orca2torchspin — Import spin Hamiltonian parameters from ORCA output files.

Port of EasySpin's ``orca2easyspin.m``.  Reads ORCA quantum-chemistry output
and returns a :class:`~torchspin.spinsystem.SpinSystem` (or list thereof for
multi-structure files such as relaxed scans).

Supported file formats (auto-detected):

* Main text output (``.out`` or any text) — all ORCA versions
* Binary property file (``.prop``) — ORCA versions < 5
* Text property file (``_property.txt``) — ORCA 5
* Text property file (``.property.txt``) — ORCA 6

Which tensors are used
----------------------
A file can hold several g and D tensors.  The last level of theory wins (relaxed MP2 density
after SCF in a double-hybrid run, NEVPT2 and then QD-NEVPT2 after CASSCF).  From a multireference run come the
g and D of the *effective Hamiltonian*, which belong to the true spin; the g matrices of single
Kramers doublets belong to an effective spin 1/2 and are listed in ``OrcaData.kramers_g``.
``OrcaData.g_source`` and ``D_source`` say what was used.

Isotopes, multiplicity and jobs
-------------------------------
A and Q are the tensors of the isotope the ORCA calculation used, and the nucleus is labeled with
that isotope (``2H``, ``15N``, ...) in all text formats.  Binary ``.prop`` files do not record it;
there the most abundant magnetic isotope is assumed.  The spin comes from the multiplicity in the
file; where a file does not state it, pass ``multiplicity=``.  From a main output with several
``$new_job`` jobs one job is read (``job=``, default the last).

Usage
-----
::

    from torchspin.orca2torchspin import orca2torchspin

    sys, data = orca2torchspin('nitroxide.out')
    sys, data = orca2torchspin('nitroxide.out', hf_cutoff=0.5)  # MHz

Units
-----
* g-tensor: dimensionless (eigenvalues of symmetrized g·gᵀ)
* D-tensor: MHz (converted from cm⁻¹)
* A-tensor: MHz (read directly)
* Q-tensor: MHz (converted from EFG in atomic units)
* Coordinates: Ångström
* Euler angles: radians (z-y'-z'' passive, same as EasySpin)
"""
from __future__ import annotations

import math
import re
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from scipy.linalg import sqrtm

from torchspin.nucdata import nucdata, nucspin, nucqmom
from torchspin.rotutils import eulang
from torchspin.spinsystem import SpinSystem

__all__ = ['orca2torchspin', 'OrcaData']


# ---------------------------------------------------------------------------
# Physical constants — must match MATLAB EasySpin exactly
# ---------------------------------------------------------------------------
_CLIGHT_CGS = 2.99792458e10     # speed of light in cm/s
_HARTREE = 4.3597447222071e-18  # Hartree energy in J
_BOHR_RADIUS = 5.2917721e-11    # Bohr radius in m
_ECHARGE = 1.60217663e-19       # elementary charge in C
_PLANCK = 6.62607015e-34        # Planck constant in J·s
_BARN = 1e-28                   # barn in m²

# D-tensor conversion: cm⁻¹ → MHz
# 1 cm⁻¹ = c [cm/s] Hz = 2.99792458e10 Hz = 29979.2458 MHz
_CM1_TO_MHZ = _CLIGHT_CGS / 1e6  # = 29979.2458

# EFG conversion: atomic units (Eh/e/a₀²) → V/m²
# MATLAB: efg_SI = efg_au * hartree / echarge / bohrrad^2
_EFG_AU_TO_SI = _HARTREE / _ECHARGE / _BOHR_RADIUS**2

# Coordinates: Bohr → Ångström
_BOHR_TO_ANGSTROM = _BOHR_RADIUS / 1e-10


# ---------------------------------------------------------------------------
# Element symbol ↔ atomic number tables
# ---------------------------------------------------------------------------
_ELEMENTS = [
    'H', 'He',
    'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
    'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt',
    'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf',
    'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og',
]

_ELEMENT_TO_Z = {sym: i + 1 for i, sym in enumerate(_ELEMENTS)}


def _element_to_number(symbol: str) -> int:
    """Convert element symbol to atomic number.  'Cu' → 29."""
    sym = symbol.strip().capitalize()
    # Handle two-letter symbols where second letter might be uppercase
    if len(sym) >= 2:
        sym = sym[0] + sym[1:].lower()
    if sym not in _ELEMENT_TO_Z:
        raise ValueError(f"Unknown element symbol '{symbol}'")
    return _ELEMENT_TO_Z[sym]


def _number_to_element(Z: int) -> str:
    """Convert atomic number to element symbol.  29 → 'Cu'."""
    if Z < 1 or Z > len(_ELEMENTS):
        raise ValueError(f"Atomic number {Z} out of range 1..{len(_ELEMENTS)}")
    return _ELEMENTS[Z - 1]


# ---------------------------------------------------------------------------
# Quadrupole reference isotope table — from MATLAB orca2easyspin_propbin.m
# Most naturally abundant isotope with I > 1/2, by element number (1-indexed).
# 0 means no such isotope exists.
# ---------------------------------------------------------------------------
_QREF_MASS_NO = [
    2, 0, 7, 9, 11, 0, 14, 17, 0, 21,      # 1-10
    23, 25, 27, 0, 0, 33, 35, 0, 39, 43,    # 11-20
    45, 47, 51, 53, 55, 0, 59, 61, 63, 67,  # 21-30
    69, 73, 75, 0, 79, 83, 85, 87, 0, 91,   # 31-40
    93, 95, 0, 101, 0, 105, 0, 0, 115, 0,   # 41-50
    121, 0, 127, 131, 133, 137, 139, 0, 141, 143,  # 51-60
    0, 147, 153, 157, 159, 163, 165, 167, 0, 173,  # 61-70
    175, 177, 181, 0, 187, 189, 193, 0, 197, 201,  # 71-80
    0, 0, 209, 0, 0, 0, 0, 0, 227, 0,       # 81-90
    0, 235, 237, 0, 243, 0, 0, 0, 0, 0,     # 91-100
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,           # 101-110
    0, 0, 0, 0, 0, 0, 0, 0,                 # 111-118
]


# ---------------------------------------------------------------------------
# Reference isotope lookup
# ---------------------------------------------------------------------------
def _reference_isotope(element: str) -> Optional[str]:
    """Return the reference isotope string for HFC (most abundant with I >= 1/2).

    E.g., 'H' → '1H', 'N' → '14N', 'Cu' → '63Cu'.
    Returns None if no isotope with I >= 1/2 exists for this element.
    """
    # Get all isotopes of this element from the database
    db = nucdata(None)
    el_clean = element.strip()

    best_symbol = None
    best_abund = -1.0

    for i, sym in enumerate(db['symbols']):
        # Extract element part from isotope symbol (e.g., '14N' → 'N')
        el_part = ''.join(c for c in sym if c.isalpha())
        if el_part != el_clean:
            continue
        if db['spins'][i] < 0.5:
            continue
        if db['abundances'][i] > best_abund:
            best_abund = db['abundances'][i]
            best_symbol = sym

    return best_symbol


def _reference_q_isotope(element: str) -> Optional[tuple]:
    """Return (isotope_symbol, I, qm) for the most abundant I >= 1 isotope.

    Uses the hardcoded MATLAB table for consistency. Returns None if no
    quadrupole reference isotope exists.
    """
    Z = _element_to_number(element)
    if Z < 1 or Z > len(_QREF_MASS_NO):
        return None
    mass_no = _QREF_MASS_NO[Z - 1]
    if mass_no == 0:
        return None
    iso_symbol = f"{mass_no}{_number_to_element(Z)}"
    try:
        I = float(nucspin(iso_symbol))
        qm = float(nucqmom(iso_symbol))  # in barn
    except (ValueError, KeyError):
        return None
    return (iso_symbol, I, qm)


# ---------------------------------------------------------------------------
# Tensor processing utilities
# ---------------------------------------------------------------------------
def _symmetrize_g(g_raw: np.ndarray, field_first: bool = False) -> np.ndarray:
    """Symmetrize a raw g-matrix: ``sqrt(g^T g)``, or ``sqrt(g g^T)`` with ``field_first``
    (ORCA >= 5, ``B g S`` convention).  Both have the same principal values; the axes in the
    molecular frame differ when g is not symmetric, strongly so for a Kramers doublet."""
    g2 = g_raw @ g_raw.T if field_first else g_raw.T @ g_raw
    g_sym = np.real(sqrtm(g2))
    return (g_sym + g_sym.T) / 2


def _ensure_righthanded(V: np.ndarray) -> np.ndarray:
    """Flip first eigenvector if det(V) < 0 to enforce right-handed frame."""
    if np.linalg.det(V) < 0:
        V = V.copy()
        V[:, 0] = -V[:, 0]
    return V


def _diag_and_frame(M: np.ndarray) -> tuple:
    """Diagonalize a real symmetric 3×3 matrix.

    Returns (eigenvalues[3], euler_angles[3]).
    Enforces right-handed eigenvector frame.
    """
    vals, vecs = np.linalg.eigh(M)
    vecs = _ensure_righthanded(vecs)
    angles = eulang(vecs.T)
    return vals, angles


def _use_g(d: dict, g_raw: np.ndarray, field_first: bool) -> None:
    """Store a g-matrix with its principal values and frame in the result dict."""
    g_sym = _symmetrize_g(g_raw, field_first)
    d['g_raw'], d['g_sym'] = g_raw, g_sym
    d['g_vals'], d['g_frame'] = _diag_and_frame(g_sym)


def _use_D(d: dict, D_cm1: np.ndarray) -> None:
    """Store a D-matrix (cm^-1) with its principal values and frame (MHz) in the result dict."""
    vals, d['D_frame'] = _diag_and_frame(D_cm1)
    d['D_raw'], d['D_vals'] = D_cm1 * _CM1_TO_MHZ, vals * _CM1_TO_MHZ


def _select_tensors(d: dict, g_list: list, D_list: list, notes: dict) -> None:
    """Choose g and D among all those of one structure (see the module docstring).

    ``g_list`` entries: ``kind`` ('density', 'heff', 'kramers'), ``source``, ``matrix``,
    ``field_first``, ``mult``, ``pair``.  ``D_list`` entries: ``kind`` ('density', 'heff',
    '2nd'), ``source``, ``matrix`` (cm^-1).
    """
    d['kramers_g'] = [{'source': g['source'], 'pair': g['pair'], 'g_raw': g['matrix'],
                       'g': _diag_and_frame(_symmetrize_g(g['matrix'], g['field_first']))[0]}
                      for g in g_list if g['kind'] == 'kramers']
    last = {k: next((t for t in reversed(g_list) if t['kind'] == k), None) for k in ('heff', 'density')}
    g = last['heff'] or last['density']
    if g is not None and g['kind'] == 'heff' and g.get('mult'):
        d['multiplicity'] = g['mult']
        d['S'] = (g['mult'] - 1) / 2.0
    if g is None and d['S'] == 0.5:
        g = next((t for t in reversed(g_list) if t['kind'] == 'kramers' and t['pair'] == 1), None)
    if g is not None:
        _use_g(d, g['matrix'], g['field_first'])
        d['g_source'] = g['source']
    elif d['kramers_g']:
        warnings.warn(
            f"orca2torchspin: the file gives g only for single Kramers doublets (effective spin 1/2), not for S = "
            f"{d['S']:g}, so g is left at the free-electron value. The doublet values are in OrcaData.kramers_g.",
            stacklevel=5)
    if d['S'] >= 1 and D_list:
        by_kind = {k: next((t for t in reversed(D_list) if t['kind'] == k), None) for k in ('heff', 'density', '2nd')}
        D = by_kind['heff'] or by_kind['density'] or by_kind['2nd']
        M = np.array(D['matrix'], dtype=float)
        _use_D(d, M)
        if D['kind'] != 'density':                           # the trace only shifts all levels together
            d['D_vals'] = d['D_vals'] - d['D_vals'].mean()
        d['D_source'] = D['source']
    if notes.get('degenerate') and not (d.get('D_vals') is not None):
        warnings.warn("orca2torchspin: ORCA reports an orbitally degenerate ground state and gives no D tensor; a spin "
                      "Hamiltonian of the ground multiplet does not describe this molecule.", stacklevel=5)
    norm = notes.get('norm')
    if norm is not None and norm < 0.8 and d.get('D_source', d.get('g_source', '')).endswith('effective Hamiltonian'):
        warnings.warn(f"orca2torchspin: the effective Hamiltonian describes the ground multiplet poorly (smallest norm of a "
                      f"projected state {norm:.2f}, ideally 1); treat g and D with care.", stacklevel=5)


def _efg_to_qtensor(efg_au: np.ndarray, element: str, isotope: Optional[str] = None) -> Optional[tuple]:
    """Convert 3×3 EFG matrix (atomic units) → Q principal values (MHz) + Euler angles.

    Uses ``isotope`` when it has a quadrupole moment, otherwise the reference isotope of the
    element.  Returns None if there is neither.
    """
    qref = _reference_q_isotope(element)
    if isotope is not None and float(nucspin(isotope)) >= 1:
        qref = (isotope, float(nucspin(isotope)), float(nucqmom(isotope)))
    if qref is None:
        return None

    _iso_symbol, I, qm_barn = qref

    # Convert EFG to SI (V/m²)
    efg_si = efg_au * _EFG_AU_TO_SI

    # Diagonalize
    eq_vals, R = np.linalg.eigh(efg_si)

    # Sort by |eigenvalue| (standard EFG convention)
    idx = np.argsort(np.abs(eq_vals))
    eq_vals = eq_vals[idx]
    R = R[:, idx]
    R = _ensure_righthanded(R)

    # Quadrupole tensor principal values
    eQ = _ECHARGE * qm_barn * _BARN  # nuclear electric quadrupole moment (C·m²)
    e2qQh = _ECHARGE * qm_barn * _BARN * eq_vals[2] / _PLANCK / 1e6  # MHz
    K = e2qQh / (4.0 * I) / (2.0 * I - 1.0)
    eta = (eq_vals[0] - eq_vals[1]) / eq_vals[2] if abs(eq_vals[2]) > 0 else 0.0
    Q_vals = np.array([-(1 - eta), -(1 + eta), 2.0]) * K
    Q_frame = eulang(R.T)
    return Q_vals, Q_frame


def _efg_pv_to_qtensor(efg_pv_si: np.ndarray, element_Z: int) -> np.ndarray:
    """Convert EFG principal values (SI, V/m²) to Q tensor principal values (MHz).

    Used by the binary property parser where EFG is already diagonalized.
    Matches MATLAB's ``efg2Q`` function.
    """
    if element_Z < 1 or element_Z > len(_QREF_MASS_NO):
        return np.zeros(3)
    mass_no = _QREF_MASS_NO[element_Z - 1]
    if mass_no == 0:
        return np.zeros(3)

    iso_symbol = f"{mass_no}{_number_to_element(element_Z)}"
    try:
        eQ = _ECHARGE * float(nucqmom(iso_symbol)) * _BARN
        I = float(nucspin(iso_symbol))
    except (ValueError, KeyError):
        return np.zeros(3)

    # Q principal values in SI (J), then convert to MHz
    Q_si = eQ / (2.0 * I) / (2.0 * I - 1.0) * efg_pv_si
    Q_mhz = Q_si / _PLANCK / 1e6
    return Q_mhz


# ---------------------------------------------------------------------------
# Line-level parsing helpers
# ---------------------------------------------------------------------------
def _readmatrix(lines: list, start_col: int = 0) -> np.ndarray:
    """Read a 3×3 matrix from 3 consecutive text lines."""
    M = np.zeros((3, 3))
    for i in range(3):
        text = lines[i] if start_col == 0 else lines[i][start_col:]
        vals = [float(x) for x in text.split()]
        # Take last 3 values (skip row index if present)
        M[i, :] = vals[-3:]
    return M


def _readmatrix_proptxt(lines: list) -> np.ndarray:
    """Read 3×3 matrix from property.txt format (has row index in col 0)."""
    M = np.zeros((3, 3))
    for i in range(3):
        vals = [float(x) for x in lines[i].split()]
        M[i, :] = vals[1:]  # skip row index
    return M


def _findheader(header: str, lines: list, krange: range) -> Optional[int]:
    """Find line index starting with ``header`` in the given range."""
    for k in krange:
        if lines[k].startswith(header):
            return k
    return None


def _version_in(lines) -> str:
    """``x.y.z`` from the "Program Version" line, wherever a batch system put its own output."""
    for line in lines:
        m = re.search(r'Program Version\s+(\d+(?:\.\d+)+)', line)
        if m:
            return '.'.join(m.group(1).split('.')[:3])
    return ''


def _known_isotope(mass, element: str) -> Optional[str]:
    """``'63Cu'`` for (63, 'Cu') if it is a magnetic isotope in the database, else None."""
    label = f"{int(round(float(mass)))}{element}"
    try:
        if float(nucspin(label)) > 0:
            return label
    except (ValueError, KeyError):
        pass
    warnings.warn(
        f"The ORCA file gives isotope {label}, which is not a magnetic isotope in torchspin's table. "
        f"The nucleus is labeled {_reference_isotope(element) or element} instead, but its A and Q values "
        f"are the ones ORCA calculated for {label}: check them before use.", stacklevel=2)
    return None


def _isotope_proptxt(lines: list, i: int, element: str) -> Optional[str]:
    """Isotope of the nucleus block that starts at line ``i`` of an ORCA 5 property file
    (``Nucleus: 1 H`` / ``Isotope: 2`` / ``Nuclear Spin:  1.0``), or None if it is not given."""
    m = re.match(r'\s*Isotope:\s*(\d+)', lines[i + 1]) if i + 1 < len(lines) else None
    if not m:
        return None
    isotope = _known_isotope(m.group(1), element)
    m = re.match(r'\s*Nuclear Spin:\s*([\d.]+)', lines[i + 2]) if i + 2 < len(lines) else None
    if isotope is not None and m and abs(float(m.group(1)) - float(nucspin(isotope))) > 1e-6:
        warnings.warn(
            f"The ORCA file gives nuclear spin {m.group(1)} for {isotope}; torchspin uses "
            f"{float(nucspin(isotope)):g}. Check the isotope settings of the calculation.", stacklevel=2)
    return isotope


def _set_multiplicity(d: dict, given: Optional[int], kind: str) -> None:
    """Set ``d['multiplicity']`` and ``d['S']`` from what the file states (``d['multiplicity']``,
    None if nothing) and what the caller passed (``given``).  A file that does not state the
    multiplicity is never read as a singlet or doublet without saying so."""
    found = d.get('multiplicity')
    if found is not None and given is not None and int(given) != int(found):
        raise ValueError(f"multiplicity={given} was passed, but the ORCA file states multiplicity {found}. "
                         "Leave multiplicity out to use the file's value.")
    if found is None and given is not None:
        found = int(given)
    if found is None and kind == 'propbin':
        has_D = d.get('D_vals') is not None
        warnings.warn(
            "This .prop file does not record the spin multiplicity, so S = 1/2 is assumed"
            + (", although the file holds a D tensor, which only exists for S >= 1" if has_D else "")
            + ". Pass multiplicity=2S+1 (for example multiplicity=3 for a triplet), or read the main output file.",
            stacklevel=4)
        found = 2
    if found is None:
        raise ValueError(
            "The ORCA file does not state the spin multiplicity. Pass it, for example "
            "orca2torchspin(filename, multiplicity=2) for a doublet, or read the main output file.")
    d['multiplicity'] = int(found)
    d['S'] = (int(found) - 1) / 2.0


def _jobs_in(lines: list) -> list:
    """Line indices of the ``$$$$  JOB NUMBER  n $$$$`` banners of a ``$new_job`` output."""
    return [i for i, l in enumerate(lines) if re.match(r'\s*\$\$+\s*JOB NUMBER\s+\d+\s*\$\$+\s*$', l)]


def _get_orca_version(filepath: Path) -> str:
    """Extract the ORCA version string from the head of a main output file."""
    if not filepath.exists():
        return ''
    with open(filepath, 'r', errors='replace') as f:
        return _version_in(line for _, line in zip(range(500), f))


# ---------------------------------------------------------------------------
# OrcaData — metadata container
# ---------------------------------------------------------------------------
@dataclass
class OrcaData:
    """Metadata from ORCA calculation (raw tensors, coordinates, charges)."""
    graw: Optional[np.ndarray] = None
    g_sym: Optional[np.ndarray] = None
    Draw: Optional[np.ndarray] = None
    hfc: Optional[list] = None
    efg: Optional[list] = None
    xyz: Optional[np.ndarray] = None
    elements: Optional[list] = None
    atom_numbers: Optional[list] = None
    charge: Optional[int] = None
    multiplicity: Optional[int] = None
    mulliken_charge: Optional[np.ndarray] = None
    mulliken_spin: Optional[np.ndarray] = None
    orca_version: str = ''
    input_file: str = ''
    nucs_idx: Optional[list] = None
    g_source: str = ''                       # level of theory of g and D
    D_source: str = ''
    kramers_g: Optional[list] = None         # g of single Kramers doublets (effective spin 1/2)


# ---------------------------------------------------------------------------
# Main output parser
# ---------------------------------------------------------------------------
def _scan_g_and_D(lines: list, krange: range) -> tuple:
    """All g and D tensors of one structure in a main output, in file order, and remarks:
    ``(g_list, D_list, notes)`` for :func:`_select_tensors`."""
    g_list, D_list, notes = [], [], {}
    level, pair, density = '', None, ''
    end = krange.stop

    def matrix_after(k, pattern, span):
        for j in range(k + 1, min(k + span, end - 3)):
            if re.match(pattern, lines[j]):
                j += 1
                if '.' not in lines[j]:                      # column numbers (ORCA >= 6.1)
                    j += 1
                return _readmatrix(lines[j: j + 3]), j
        return None, k

    for k in krange:
        text = lines[k].strip()
        m = re.match(r'QDPT WITH (\S+) (?:DIAGONAL )?ENERGIES', text)      # the level is CASSCF, NEVPT2 or QD-NEVPT2
        if m:
            level, pair = m.group(1), None
            notes.pop('norm', None)
        elif re.match(r'KRAMERS PAIR\s+\d+', text):
            pair = int(text.split()[-1])
        elif text.startswith(('Method   ', 'Type of density')):
            value = text.split(':', 1)[-1].strip()
            density = value if text.startswith('M') else f'{density}, {value}'
        elif text in ('ELECTRONIC G-MATRIX', 'ELECTRONIC G-MATRIX FROM EFFECTIVE HAMILTONIAN'):
            M, j = matrix_after(k, r'\s*(The |total )?g-matrix\s*:', 20)
            if M is None:
                continue
            kind = 'heff' if text.endswith('HAMILTONIAN') else 'kramers' if level and pair else 'density'
            mult = next((int(l.split('=')[1]) for l in lines[k:j] if l.strip().startswith('Spin multiplicity =')), None)
            note = ' '.join(lines[j + 3: min(j + 45, end)])
            pos = {c: note.find(f'eigenvalues of {c}') for c in ('g*gT', 'gT*g')}
            first = min((c for c in pos if pos[c] >= 0), key=pos.get, default='gT*g')
            g_list.append(dict(kind=kind, matrix=M, mult=mult, pair=pair if kind == 'kramers' else None,
                               field_first=first == 'g*gT',
                               source={'heff': f'{level} effective Hamiltonian', 'kramers': f'{level} Kramers pair {pair}',
                                       'density': density or 'SCF'}[kind]))
        elif text == 'ZERO-FIELD-SPLITTING TENSOR':
            M, _ = matrix_after(k, r'\s*raw-matrix', 10)
            if M is not None:
                D_list.append(dict(kind='density', matrix=M, source=density or 'SCF'))
        elif text == 'ZERO-FIELD SPLITTING' and k + 1 < end:
            head = lines[k + 1].strip(' (')
            kind = 'heff' if head.startswith('EFFECTIVE HAMILTONIAN') else '2nd' if head.startswith('2ND ORDER') else None
            if kind:
                stop = next((j for j in range(k + 1, min(k + 120, end)) if lines[j].strip() == 'ZERO-FIELD SPLITTING'),
                            min(k + 120, end))
                M, _ = matrix_after(k, r'Raw matrix \(cm-1\)', stop - k)
                if M is not None:
                    name = 'effective Hamiltonian' if kind == 'heff' else 'second-order perturbation theory'
                    D_list.append(dict(kind=kind, matrix=M, source=f'{level} {name}'))
        elif text.startswith('# The ground state is orbitally degenerate'):
            notes['degenerate'] = True
        elif text.startswith('Norm of projected state'):
            notes['norm'] = min(notes.get('norm', 1.0), float(text.split(':')[-1]))
    return g_list, D_list, notes


def _parse_mainoutput(filepath: Path, job: Optional[int] = None, multiplicity: Optional[int] = None) -> list:
    """Parse main ORCA text output file (.out).

    Returns list of dicts (one per structure), each containing parsed tensors.  Of a file with
    several ``$new_job`` jobs, only job ``job`` (1-based; default: the last) is read.
    """
    # Try UTF-8 first, then UTF-16 (some .oof files are UTF-16-LE)
    raw = filepath.read_bytes()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16', errors='replace')
    else:
        text = raw.decode('utf-8', errors='replace')
    all_lines = text.splitlines()

    # Remove empty / single-char lines (match MATLAB behavior)
    lines = [l for l in all_lines if len(l.strip()) > 1]

    # Assert ORCA output
    is_orca = any('O   R   C   A' in l for l in lines[:500])
    if not is_orca:
        raise ValueError("This is not an ORCA output file.")

    # Several ORCA runs appended to one file (for example a restarted batch job): one run only
    runs = [i for i, l in enumerate(lines) if re.match(r'\s*\*\s*O   R   C   A\s*\*\s*$', l)]
    if len(runs) > 1:
        warnings.warn(
            f"{filepath.name} holds the output of {len(runs)} ORCA runs. Only the last run is read. "
            "To read an earlier one, cut it out into its own file.", stacklevel=3)
        lines = lines[runs[-1]:]

    # Several jobs in one run ($new_job): one job only, never a mix of them
    banners = _jobs_in(lines)
    nJobs = max(len(banners), 1)
    if job is not None and not (isinstance(job, (int, np.integer)) and 1 <= job <= nJobs):
        raise ValueError(f"job={job!r}: {filepath.name} has {nJobs} job{'s' if nJobs > 1 else ''}; "
                         f"job must be an integer from 1 to {nJobs}.")
    if nJobs > 1:
        if job is None:
            job = nJobs
            warnings.warn(
                f"{filepath.name} holds {nJobs} ORCA jobs ($new_job). Only the last one (job {nJobs}) is read. "
                f"Pass job=1..{nJobs} to choose the job (this also silences this warning).", stacklevel=3)
        stop = banners[job] if job < nJobs else len(lines)
        lines = lines[:banners[0]] + lines[banners[job - 1]:stop]
    nLines = len(lines)

    # ORCA version
    orca_version = _version_in(lines[:500])

    # Extract input file contents
    input_file = ''
    k = 0
    while k < nLines and not lines[k].startswith('|'):
        k += 1
    start_input = k
    while k < nLines and lines[k].startswith('|'):
        k += 1
    if start_input < k:
        input_lines = lines[start_input:k]
        input_file = '\n'.join(re.sub(r'^\|\s*\d+>\s+', '', l) for l in input_lines)

    # Determine run type (single vs multi-structure)
    run_types = [
        ('* Single Point Calculation *', ''),
        ('* Geometry Optimization Run *', ''),
        ('* Energy+Gradient Calculation *', ''),
        ('* Multiple XYZ Scan Calculation *', 'MULTIPLE XYZ STEP'),
        ('* Parameter Scan Calculation *', 'TRAJECTORY STEP'),
        ('*    Relaxed Surface Scan    *', 'RELAXED SURFACE SCAN STEP'),
    ]

    run_type = -1
    while k < nLines and run_type < 0:
        for i, (header, _step) in enumerate(run_types):
            if header in lines[k]:
                run_type = i
                break
        k += 1

    if run_type < 0:
        raise ValueError("Could not determine run type from ORCA output file.")

    # Find structure boundaries
    _step_marker = run_types[run_type][1]
    if not _step_marker:  # one structure (the last geometry of an optimization)
        start_indices = [k]
    else:
        start_indices = [i for i in range(nLines) if _step_marker in lines[i]]

    nStructures = len(start_indices)
    results = []

    for iStruct in range(nStructures):
        k_start = start_indices[iStruct]
        k_end = start_indices[iStruct + 1] if iStruct < nStructures - 1 else nLines
        krange = range(k_start, k_end)

        d = {
            'orca_version': orca_version,
            'input_file': input_file,
        }

        # --- Cartesian coordinates ---
        k = _findheader('CARTESIAN COORDINATES (ANGSTROEM)', lines, range(k_end - 1, k_start - 1, -1))
        if k is not None:
            k += 2  # skip header and dash line
            xyz_list = []
            elements = []
            while k < k_end and not lines[k].startswith('-'):
                parts = lines[k].split()
                if len(parts) >= 4:
                    elements.append(parts[0])
                    xyz_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                k += 1
            d['xyz'] = np.array(xyz_list) if xyz_list else np.empty((0, 3))
            d['elements'] = elements
            d['atom_numbers'] = [_element_to_number(e) for e in elements]
            d['nAtoms'] = len(elements)
        else:
            d['xyz'] = np.empty((0, 3))
            d['elements'] = []
            d['atom_numbers'] = []
            d['nAtoms'] = 0

        nAtoms = d['nAtoms']

        # --- Total charge ---
        d['charge'] = 0
        for ki in krange:
            if re.match(r'^\s*Total Charge', lines[ki]):
                m = re.search(r'([-+]?\d+)\s*$', lines[ki])
                if m:
                    d['charge'] = int(m.group(1))
                break

        # --- Multiplicity (None if the file does not give it; see _set_multiplicity) ---
        d['multiplicity'] = None
        for ki in krange:
            if re.match(r'^\s*Multiplicity', lines[ki]):
                m = re.search(r'(\d+)\s*$', lines[ki])
                if m:
                    d['multiplicity'] = int(m.group(1))
                break
        _set_multiplicity(d, multiplicity, 'mainout')

        # --- Mulliken charges and spin populations ---
        mulliken_titles = [
            'MULLIKEN ATOMIC CHARGES AND SPIN DENSITIES',
            'MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS',
        ]
        mulliken_k = None
        for ki in reversed(krange):
            for title in mulliken_titles:
                if lines[ki].strip() == title:
                    mulliken_k = ki
                    break
            if mulliken_k is not None:
                break

        if mulliken_k is not None and nAtoms > 0:
            mk = mulliken_k + 2  # skip header + blank/dash line
            mull_charge = np.zeros(nAtoms)
            mull_spin = np.zeros(nAtoms)
            for iAtom in range(nAtoms):
                if mk + iAtom >= k_end:
                    break
                line = lines[mk + iAtom]
                # Format: "   0 N  :   -0.276959    0.549162" (col 8+)
                vals = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line[8:])
                if len(vals) >= 2:
                    mull_charge[iAtom] = float(vals[0])
                    mull_spin[iAtom] = float(vals[1])
            d['mulliken_charge'] = mull_charge
            d['mulliken_spin'] = mull_spin
        else:
            d['mulliken_charge'] = np.zeros(0)
            d['mulliken_spin'] = np.zeros(0)

        # --- g-matrix and zero-field splitting ---
        for key in ('g_raw', 'g_sym', 'g_vals', 'g_frame', 'D_raw', 'D_vals', 'D_frame'):
            d[key] = None
        _select_tensors(d, *_scan_g_and_D(lines, krange))

        # --- Hyperfine and EFG ---
        A_data = [None] * nAtoms     # per-atom A principal values
        AFrame_data = [None] * nAtoms
        Araw_data = [None] * nAtoms
        efg_data = [None] * nAtoms   # per-atom raw EFG matrix (au)
        Q_data = [None] * nAtoms
        QFrame_data = [None] * nAtoms
        iso_data = [None] * nAtoms

        k = _findheader('ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE', lines, krange)
        if k is not None:
            current_atom = -1
            current_element = ''
            ki = k
            while ki < k_end:
                line = lines[ki]

                # Detect nucleus block
                if re.match(r'^\s*Nucleus\s+', line):
                    # Extract atom index (0-based in ORCA)
                    m = re.search(r'Nucleus\s+(\d+)', line)
                    if m:
                        current_atom = int(m.group(1))  # 0-based
                        current_element = d['elements'][current_atom] if current_atom < nAtoms else ''
                        m = re.search(r'A\s*:\s*(?:ISTP|Isotope)=\s*(\d+)', line)
                        if m and current_atom < nAtoms:
                            iso_data[current_atom] = _known_isotope(m.group(1), current_element)

                # Raw HFC matrix
                elif re.match(r'^\s*(Raw HFC matrix|Total HFC matrix)', line):
                    # Check if next line is dashes
                    idx = ki + 1
                    if idx < k_end and '---' in lines[idx][:6]:
                        idx += 1
                    hfc_matrix = _readmatrix(lines[idx: idx + 3])
                    Araw_data[current_atom] = hfc_matrix

                    # Find A(Tot) line
                    aidx = idx + 3
                    while aidx < k_end and ' A(Tot)' not in lines[aidx][:8]:
                        aidx += 1

                    if aidx < k_end:
                        # Parse principal values from A(Tot) line (after initial label)
                        a_text = lines[aidx][12:]  # skip " A(Tot)     "
                        a_vals = [float(x) for x in re.findall(
                            r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', a_text)][:3]
                        A_data[current_atom] = np.array(a_vals)

                        # Orientation matrix: 2 lines down from A(Tot)
                        # "Orientation:" header, then X, Y, Z rows
                        oidx = aidx + 2
                        R = np.zeros((3, 3))
                        for row in range(3):
                            if oidx + row < k_end:
                                ovals = [float(x) for x in re.findall(
                                    r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?',
                                    lines[oidx + row])]
                                if len(ovals) >= 3:
                                    R[row, :] = ovals[:3]
                        AFrame_data[current_atom] = eulang(R.T)

                # Raw EFG matrix
                elif re.match(r'^\s*Raw EFG matrix', line):
                    idx = ki + 1
                    if idx < k_end and '---' in lines[idx][:6]:
                        idx += 1
                    efg_matrix = _readmatrix(lines[idx: idx + 3])
                    efg_data[current_atom] = efg_matrix

                    # Convert to Q tensor
                    result = _efg_to_qtensor(efg_matrix, current_element, iso_data[current_atom])
                    if result is not None:
                        Q_data[current_atom] = result[0]
                        QFrame_data[current_atom] = result[1]

                ki += 1

        d['A'] = A_data
        d['AFrame'] = AFrame_data
        d['Araw'] = Araw_data
        d['efg'] = efg_data
        d['Q'] = Q_data
        d['QFrame'] = QFrame_data
        d['isotopes'] = iso_data

        results.append(d)

    return results


# ---------------------------------------------------------------------------
# Binary property parser
# ---------------------------------------------------------------------------
def _parse_propbin(filepath: Path, multiplicity: Optional[int] = None) -> list:
    """Parse ORCA binary .prop file (ORCA < v5).

    Returns list with single dict of parsed data.
    """
    data = filepath.read_bytes()
    if len(data) < 4:
        raise ValueError(f"Binary property file {filepath} is too small.")

    # Detect endianness
    first_id = struct.unpack_from('<i', data, 0)[0]
    if first_id == -1:
        return []  # empty file
    max_id = 53
    if first_id < 0 or first_id > max_id:
        endian = '>'  # big-endian
    else:
        endian = '<'  # little-endian

    offset = 0
    S = None
    xyz = None
    charge = None
    gpv = None
    g_frame = None
    Dpv = None
    D_frame = None
    Apv = {}     # atom_index → [3] principal values
    AFrame = {}  # atom_index → [3] Euler angles
    efg = {}     # atom_index → [3] EFG principal values (SI)
    efgFrame = {}
    atoms = None

    while offset < len(data) - 4:
        prop_id = struct.unpack_from(f'{endian}i', data, offset)[0]
        offset += 4

        if prop_id == -1:
            break
        if prop_id < 0 or prop_id > max_id:
            raise ValueError(f"Unknown property ID {prop_id} in binary file.")

        nRows = struct.unpack_from(f'{endian}i', data, offset)[0]
        offset += 4
        nCols = struct.unpack_from(f'{endian}i', data, offset)[0]
        offset += 4

        nElements = nRows * nCols
        values = np.array(struct.unpack_from(f'{endian}{nElements}d', data, offset))
        offset += nElements * 8

        # MATLAB: data = reshape(data, nColumns, nRows) — fills column-major
        # Python equivalent: Fortran order to match MATLAB's column-major fill
        block = values.reshape(nCols, nRows, order='F')

        # --- Charge (ID 40) ---
        if prop_id == 40:
            charge = int(block[0, 0])

        # --- Spin multiplicity (ID 41) ---
        elif prop_id == 41:
            S = (block[0, 0] - 1) / 2.0

        # --- Coordinates (IDs 17, 42) ---
        elif prop_id in (17, 42):
            xyz = values.reshape((3, -1), order='F').T  # EasySpin: reshape(data,3,[]).' (Bohr)
            xyz = xyz * _BOHR_TO_ANGSTROM

        # --- Atom numbers (IDs 18, 43) ---
        elif prop_id in (18, 43):
            atoms = block.flatten().astype(int)

        # --- g-tensor (IDs 5, 14, 23, 30, 27) ---
        elif prop_id in (5, 14, 23, 30, 27):
            col0 = block[:, 0] if block.ndim == 2 else block
            gpv = col0[:3]
            if np.all(gpv == 0):
                g_frame = np.zeros(3)
            else:
                R = col0[3:12].reshape(3, 3, order='F')   # MATLAB reshape(data(4:12),3,3): column-major
                g_frame = eulang(R.T)

        # --- D-tensor (IDs 4, 13, 22, 29, 36) ---
        elif prop_id in (4, 13, 22, 29, 36):
            col0 = block[:, 0] if block.ndim == 2 else block
            Dpv = col0[2:5] * _CM1_TO_MHZ  # cm⁻¹ → MHz
            R = col0[5:14].reshape(3, 3, order='F')   # column-major, as EasySpin orca2easyspin_propbin
            D_frame = eulang(R.T)

        # --- A-tensors (IDs 6, 15, 24, 31, 38) ---
        elif prop_id in (6, 15, 24, 31, 38):
            nNucs = block.shape[1] if block.ndim == 2 else 1
            for iNuc in range(nNucs):
                col = block[:, iNuc] if block.ndim == 2 else block
                atom_idx = int(col[0])  # 0-based in ORCA
                Apv[atom_idx] = col[2:5]
                M = col[5:14].reshape(3, 3, order='F')   # EasySpin: R = reshape(data(6:14),3,3).'; AFrame = eulang(R.')
                AFrame[atom_idx] = eulang(M)

        # --- EFG tensors (IDs 7, 16, 25, 32, 39) ---
        elif prop_id in (7, 16, 25, 32, 39):
            nNucs = block.shape[1] if block.ndim == 2 else 1
            for iNuc in range(nNucs):
                col = block[:, iNuc] if block.ndim == 2 else block
                atom_idx = int(col[0])
                efg_au = col[1:4]  # atomic units
                efg_si = efg_au * _EFG_AU_TO_SI
                efg[atom_idx] = efg_si
                M = col[4:13].reshape(3, 3, order='F')   # EasySpin: R = reshape(data(5:13),3,3).'; efgFrame = eulang(R.')
                efgFrame[atom_idx] = eulang(M)

    # Assemble result dict
    nAtoms = len(atoms) if atoms is not None else 0
    d = {
        'orca_version': '',
        'input_file': '',
        'multiplicity': int(round(2 * S + 1)) if S is not None else None,
        'charge': charge if charge is not None else 0,
        'xyz': xyz if xyz is not None else np.empty((0, 3)),
        'elements': [_number_to_element(int(a)) for a in atoms] if atoms is not None else [],
        'atom_numbers': list(atoms) if atoms is not None else [],
        'nAtoms': nAtoms,
        'mulliken_charge': np.zeros(0),
        'mulliken_spin': np.zeros(0),
    }

    # g-tensor
    if gpv is not None:
        d['g_vals'] = gpv
        d['g_frame'] = g_frame
        d['g_raw'] = None
        d['g_sym'] = None
    else:
        d['g_vals'] = None
        d['g_frame'] = None
        d['g_raw'] = None
        d['g_sym'] = None

    # D-tensor
    if Dpv is not None:
        d['D_vals'] = Dpv
        d['D_frame'] = D_frame
        d['D_raw'] = None
    else:
        d['D_vals'] = None
        d['D_frame'] = None
        d['D_raw'] = None

    # A-tensor (pad with None for atoms without HFC)
    A_list = [None] * nAtoms
    AFrame_list = [None] * nAtoms
    for idx, vals in Apv.items():
        if idx < nAtoms:
            A_list[idx] = vals
    for idx, vals in AFrame.items():
        if idx < nAtoms:
            AFrame_list[idx] = vals

    # Q-tensor from EFG
    Q_list = [None] * nAtoms
    QFrame_list = [None] * nAtoms
    efg_list = [None] * nAtoms

    if atoms is not None:
        # Build padded arrays matching MATLAB behavior
        nAtoms_A = max(Apv.keys()) + 1 if Apv else 0
        nAtoms_efg = max(efg.keys()) + 1 if efg else 0

        if nAtoms_A > 0:
            Apv_array = np.zeros((max(nAtoms, nAtoms_A), 3))
            AFrame_array = np.zeros((max(nAtoms, nAtoms_A), 3))
            for idx, vals in Apv.items():
                Apv_array[idx] = vals
            for idx, vals in AFrame.items():
                AFrame_array[idx] = vals

        for idx in range(nAtoms):
            if idx in efg:
                efg_list[idx] = efg[idx]
                Q_pv = _efg_pv_to_qtensor(efg[idx], int(atoms[idx]))
                if not np.all(Q_pv == 0):
                    Q_list[idx] = Q_pv
                    QFrame_list[idx] = efgFrame.get(idx, np.zeros(3))

    d['A'] = A_list
    d['AFrame'] = AFrame_list
    d['Araw'] = [None] * nAtoms
    d['efg'] = efg_list
    d['Q'] = Q_list
    d['QFrame'] = QFrame_list
    _set_multiplicity(d, multiplicity, 'propbin')

    return [d]


# ---------------------------------------------------------------------------
# Text property parser
# ---------------------------------------------------------------------------
def _parse_proptxt(filepath: Path, multiplicity: Optional[int] = None) -> list:
    """Parse ORCA text property file (_property.txt, ORCA >= v5).

    Returns list of dicts (one per structure).
    """
    with open(filepath, 'r', errors='replace') as f:
        all_lines = f.readlines()
    lines = [l.rstrip('\n').rstrip('\r') for l in all_lines]

    if len(lines) >= 3 and re.search(r'\*\s*ORCA\s+\d', lines[1]):
        return _parse_proptxt6(lines, multiplicity)
    if len(lines) < 3 or '!PROPERTIES!' not in lines[1]:
        raise ValueError("This is not a valid ORCA text property file.")

    # Read geometries
    geom_indices = [i for i, l in enumerate(lines) if '!GEOMETRY!' in l and '!GEOMETRIES!' not in l]
    nStructures = len(geom_indices)

    data_list = []
    for gs in range(nStructures):
        idx0 = geom_indices[gs]
        # nAtoms from next line
        nAtoms_line = lines[idx0 + 1]
        nAtoms = int(nAtoms_line.split(':')[-1].strip()) if ':' in nAtoms_line else int(nAtoms_line.strip())

        d = {
            'orca_version': '',
            'input_file': '',
            'nAtoms': nAtoms,
            'xyz': np.zeros((nAtoms, 3)),
            'elements': [],
            'atom_numbers': [],
            'charge': 0,
            'multiplicity': None,
            'tensor_mult': [],      # "Spin multiplicity" lines of this structure's tensor sections
            'isotopes': [None] * nAtoms,
            'mulliken_charge': np.zeros(0),
            'mulliken_spin': np.zeros(0),
            'g_raw': None, 'g_sym': None, 'g_vals': None, 'g_frame': None,
            'D_raw': None, 'D_vals': None, 'D_frame': None,
            'A': [None] * nAtoms,
            'AFrame': [None] * nAtoms,
            'Araw': [None] * nAtoms,
            'efg': [None] * nAtoms,
            'Q': [None] * nAtoms,
            'QFrame': [None] * nAtoms,
        }

        # Parse atom coordinates
        idx = idx0 + 3
        for iAtom in range(nAtoms):
            idx += 1
            if idx >= len(lines):
                break
            line = lines[idx]
            # Format: " 0   N      0.000000    0.000000    0.000000"
            tok = re.match(r'\s*(\d+)\s+([a-zA-Z]+)\s+(.*)', line)
            if tok:
                d['elements'].append(tok.group(2))
                coords = [float(x) for x in tok.group(3).split()][:3]
                d['xyz'][iAtom] = coords

        d['atom_numbers'] = [_element_to_number(e) for e in d['elements']]
        data_list.append(d)

    # Parse sections
    section_indices = [i for i, l in enumerate(lines) if l.startswith('$')]

    for si in section_indices:
        title = lines[si].strip()

        # Determine which structure this section belongs to
        # ORCA uses 1-based "geom. index" — convert to 0-based
        if si + 2 < len(lines):
            m = re.search(r'(\d+)\s*$', lines[si + 2])
            iStruct = int(m.group(1)) - 1 if m else 0  # 1-based → 0-based
        else:
            iStruct = 0
        if iStruct < 0 or iStruct >= nStructures:
            continue

        d = data_list[iStruct]
        nAtoms = d['nAtoms']

        if title.startswith('$ EPRNMR_'):
            # scan files have no $ Calculation_Info; every tensor section states the multiplicity
            for line in lines[si + 3: si + 9]:
                m = re.match(r'\s*Spin multiplicity:\s*(\d+)', line)
                if m:
                    d['tensor_mult'].append(int(m.group(1)))
                    break

        if title == '$ Calculation_Info':
            if si + 4 < len(lines):
                mult_line = lines[si + 4]
                mult_val = mult_line.split(':')[-1].strip() if ':' in mult_line else mult_line.strip()
                d['multiplicity'] = int(float(mult_val))
            if si + 5 < len(lines):
                charge_line = lines[si + 5]
                charge_val = charge_line.split(':')[-1].strip() if ':' in charge_line else charge_line.strip()
                d['charge'] = int(float(charge_val))

        elif title == '$ EPRNMR_GTensor':
            _use_g(d, _readmatrix_proptxt(lines[si + 8: si + 11]), field_first=True)

        elif title == '$ EPRNMR_DTensor':
            _use_D(d, _readmatrix_proptxt(lines[si + 8: si + 11]))

        elif title == '$ EPRNMR_ATensor':
            # Number of stored nuclei
            val_str = re.search(r'\d+\s*$', lines[si + 4])
            nStored = int(val_str.group()) if val_str else 0

            i = si + 7
            for n in range(nStored):
                if i >= len(lines):
                    break
                # MATLAB: regexp(line, '(\d+)\W+(\w+)\W*$', 'tokens')
                m = re.search(r'(\d+)\W+(\w+)\W*$', lines[i])
                if not m:
                    break
                atom_idx = int(m.group(1))  # 0-based
                # the tensor in the file is the one of this isotope (2H, 15N, 57Fe, ...)
                d['isotopes'][atom_idx] = _isotope_proptxt(lines, i, d['elements'][atom_idx])

                A_raw = _readmatrix_proptxt(lines[i + 6: i + 9])
                A_vecs = _readmatrix_proptxt(lines[i + 11: i + 14])
                # A vals from line i+16 (skip row index in col 0-8)
                a_text = lines[i + 16][8:] if i + 16 < len(lines) else ''
                a_vals = [float(x) for x in a_text.split()][:3]

                d['Araw'][atom_idx] = A_raw
                d['A'][atom_idx] = np.array(a_vals) if len(a_vals) == 3 else None

                if not np.all(A_vecs == 0):
                    d['AFrame'][atom_idx] = eulang(A_vecs.T)
                else:
                    d['AFrame'][atom_idx] = np.zeros(3)

                i += 18

        elif title == '$ EPRNMR_EFGTensor':
            val_str = re.search(r'\d+\s*$', lines[si + 4])
            nStored = int(val_str.group()) if val_str else 0

            # Check if rho is present
            rho_present = 'true' in lines[si + 7].lower() if si + 7 < len(lines) else False
            step = 19 if rho_present else 18

            i = si + 8
            for n in range(nStored):
                if i >= len(lines):
                    break
                m = re.search(r'(\d+)\W+(\w+)\W*$', lines[i])
                if not m:
                    break
                atom_idx = int(m.group(1))
                if d['isotopes'][atom_idx] is None:
                    d['isotopes'][atom_idx] = _isotope_proptxt(lines, i, d['elements'][atom_idx])

                efg = _readmatrix_proptxt(lines[i + 6: i + 9])
                d['efg'][atom_idx] = efg
                q = _efg_to_qtensor(efg, d['elements'][atom_idx], d['isotopes'][atom_idx])
                if q is not None:
                    d['Q'][atom_idx], d['QFrame'][atom_idx] = q

                i += step

        elif title == '$ EPRNMR_QTensor':
            warnings.warn(
                "EPRNMR_QTensor not supported for property.txt files. "
                "Use the main output file instead.",
                stacklevel=2
            )

    # Multiplicity: $ Calculation_Info, else the tensor sections of the structure, else (a scan is one
    # calculation) the single value that the rest of the file agrees on
    known = set()
    for d in data_list:
        stated = set(d.pop('tensor_mult'))
        if d['multiplicity'] is None and len(stated) == 1:
            d['multiplicity'] = stated.pop()
        elif d['multiplicity'] is not None and stated - {d['multiplicity']}:
            warnings.warn(
                f"The property file gives multiplicity {d['multiplicity']} for the calculation but "
                f"{sorted(stated)} in its tensor sections. {d['multiplicity']} is used.", stacklevel=3)
        if d['multiplicity'] is not None:
            known.add(d['multiplicity'])
    if len(known) == 1:
        for d in data_list:
            if d['multiplicity'] is None:
                d['multiplicity'] = next(iter(known))
    for d in data_list:
        _set_multiplicity(d, multiplicity, 'proptxt')

    return data_list


def _read_property_blocks(lines: list) -> list:
    """ORCA 6 property file -> ``[(block name, {component: [values]}), ...]``.  A component
    that occurs once per nucleus has one value per occurrence; arrays are NumPy arrays."""
    blocks, k, n = [], 0, len(lines)
    while k < n:
        if not lines[k].startswith('$') or lines[k].startswith('$End'):
            k += 1
            continue
        name, comp = lines[k][1:].strip(), {}
        k += 1
        while k < n and not lines[k].startswith('$End'):
            m = re.match(r'\s*&(\w+)\s*(?:\[(.*?)\])?\s*(.*)$', lines[k])
            k += 1
            if not m:
                continue
            key, info, rest = m.group(1), m.group(2) or '', m.group(3)
            kind = re.search(r'&Type\s+"(\w+)"', info)
            kind = kind.group(1) if kind else 'Integer'
            body = []
            while k < n and not re.match(r'\s*&\w|\$', lines[k]):
                body.append(lines[k])
                k += 1
            if kind == 'Coordinates':
                value = [ln.split() for ln in body if ln.strip()]
                units = re.search(r'&Units\s+"(.*?)"', info)
                comp.setdefault(key + 'Units', []).append(units.group(1) if units else 'Bohr')
            elif kind == 'String':
                value = rest.strip().strip('"')
            elif kind in ('ArrayOfDoubles', 'ArrayOfIntegers'):
                dim = re.search(r'&Dim\s*\((\d+)\s*,\s*(\d+)\)', info)
                value, cols = np.zeros((int(dim.group(1)), int(dim.group(2)))), []
                for ln in body:
                    tok = ln.split()
                    if tok and ln.lstrip() != ln and all(t.isdigit() for t in tok):
                        cols = [int(t) for t in tok]
                    elif tok:
                        value[int(tok[0]), cols] = [float(t) for t in tok[1:]]
            elif kind in ('Integer', 'Double') and rest:
                value = float(rest.split()[0]) if kind == 'Double' else int(rest.split()[0])
            else:
                continue
            comp.setdefault(key, []).append(value)
        blocks.append((name, comp))
    return blocks


def _multireference_level(block: dict, name: str) -> str:
    """Level of theory of a multireference tensor.  ORCA 6.1 files those of QD-NEVPT2 under the block
    names of CASSCF (g) and NEVPT2 (D); only their ``Method`` tells."""
    return 'QD-NEVPT2' if 'QD-NEVPT2' in str(block.get('Method', [''])[0]) else name


def _parse_proptxt6(lines: list, multiplicity: Optional[int] = None) -> list:
    """Parse an ORCA 6 property file (``name.property.txt``): one dict per geometry."""
    blocks = _read_property_blocks(lines)
    version = ''
    m = re.search(r'ORCA\s+(\d+(?:\.\d+)+)', '\n'.join(lines[:3]))
    for name, c in blocks:
        if name == 'Calculation_Status' and 'version' in c:
            version = c['version'][0]
    version = version or (m.group(1) if m else '')
    general = next((c for name, c in blocks if name == 'Calculation_Info'), {})
    mult, charge = general.get('Mult', [None])[0], general.get('Charge', [0])[0]
    if mult is None:      # no $Calculation_Info: the multiplicity that the tensor blocks agree on
        stated = {c['Mult'][0] for name, c in blocks if name.endswith('_Tensor') and 'Mult' in c}
        mult = stated.pop() if len(stated) == 1 else None

    results = []
    for index in [c['GeometryIndex'][0] for name, c in blocks if name == 'Geometry']:
        mine = [(name, c) for name, c in blocks if c.get('GeometryIndex', [None])[0] == index]
        geom = next(c for name, c in mine if name == 'Geometry')
        rows = geom['CartesianCoordinates'][0]
        scale = _BOHR_TO_ANGSTROM if geom['CartesianCoordinatesUnits'][0].lower() == 'bohr' else 1.0
        nAtoms = len(rows)
        d = {'orca_version': version, 'input_file': '', 'nAtoms': nAtoms, 'charge': charge, 'multiplicity': mult,
             'elements': [r[0] for r in rows],
             'xyz': np.array([[float(v) for v in r[1:4]] for r in rows]).reshape(-1, 3) * scale,
             'mulliken_charge': np.zeros(0), 'mulliken_spin': np.zeros(0)}
        d['atom_numbers'] = [_element_to_number(e) for e in d['elements']]
        _set_multiplicity(d, multiplicity, 'proptxt')
        for key in ('g_raw', 'g_sym', 'g_vals', 'g_frame', 'D_raw', 'D_vals', 'D_frame'):
            d[key] = None
        for key in ('A', 'AFrame', 'Araw', 'efg', 'Q', 'QFrame', 'isotopes'):
            d[key] = [None] * nAtoms

        g_list, D_list, n_multiref = [], [], {}
        for name, c in mine:
            if name.endswith('G_Tensor') and 'g_matrix' in c:
                method = name[:-len('_G_Tensor')]
                source = f"{c.get('Method', [method])[0]}, {c.get('Level', [''])[0]}"
                kind = 'density'
                if method in ('CASSCF', 'CASPT2'):
                    method = _multireference_level(c, method.replace('CASPT2', 'NEVPT2'))
                    n_multiref[method] = n_multiref.get(method, 0) + 1
                    kind, source = 'multireference', method
                g_list.append(dict(kind=kind, matrix=c['g_matrix'][0], mult=None, pair=None, field_first=True,
                                   source=source, method=method, mult_=c.get('Mult', [d['multiplicity']])[0]))
            elif name.startswith('D_Tensor_') and 'd_raw' in c:
                _, _, level, kind = name.split('_', 3)
                level = _multireference_level(c, level)
                heff = kind.lower() == 'heff'
                D_list.append(dict(kind='heff' if heff else '2nd', matrix=c['d_raw'][0],
                                   source=f"{level} {'effective Hamiltonian' if heff else 'second-order perturbation theory'}"))
            elif name.endswith('D_Tensor') and 'd_raw' in c:
                D_list.append(dict(kind='density', matrix=c['d_raw'][0],
                                   source=f"{c.get('Method', [''])[0]}, {c.get('Level', [''])[0]}"))
            elif name.endswith('A_Tensor') and 'ARaw' in c:
                for i, atom in enumerate(c['NUC']):
                    d['Araw'][atom] = c['ARaw'][i]
                    d['A'][atom] = c['AEigenvalues'][i].ravel()
                    d['AFrame'][atom] = eulang(c['Orientation' if 'Orientation' in c else 'orientation'][i].T)
                    d['isotopes'][atom] = _known_isotope(c['Isotope'][i], d['elements'][atom])
            elif name.endswith('EFG_Tensor') and 'V' in c:
                for i, atom in enumerate(c['NUC']):
                    d['efg'][atom] = c['V'][i]
        # one entry of a multireference method is the effective Hamiltonian's, the others are
        # Kramers doublets in order: it comes first in ORCA >= 6.1 and last before
        first = tuple(int(v) for v in version.split('.')[:2]) >= (6, 1) if version else True
        seen = {}
        for g in g_list:
            if g['kind'] == 'multireference':
                i = seen[g['method']] = seen.get(g['method'], 0) + 1
                if i == (1 if first else n_multiref[g['method']]):
                    g.update(kind='heff', mult=g['mult_'], source=g['source'] + ' effective Hamiltonian')
                else:
                    g.update(kind='kramers', pair=i - 1 if first else i)
                    g['source'] += f" Kramers pair {g['pair']}"
        _select_tensors(d, g_list, D_list, {})
        for atom, efg in enumerate(d['efg']):
            if efg is not None:
                q = _efg_to_qtensor(efg, d['elements'][atom], d['isotopes'][atom])
                if q is not None:
                    d['Q'][atom], d['QFrame'][atom] = q
        results.append(d)
    return results


# ---------------------------------------------------------------------------
# SpinSystem assembly
# ---------------------------------------------------------------------------
def _build_spinsystem(d: dict, hf_cutoff: float = 0.0) -> tuple:
    """Convert parsed data dict into a SpinSystem + OrcaData pair."""
    nAtoms = d['nAtoms']
    S = d['S']

    # g-tensor
    g_vals = d.get('g_vals')
    g_frame = d.get('g_frame')

    # D-tensor
    D_vals = d.get('D_vals')
    D_frame = d.get('D_frame')

    # Compile nuclear data: only atoms with A or Q data
    nuc_symbols = []
    nuc_indices = []  # 1-based atom indices
    A_rows = []
    AFrame_rows = []
    Q_rows = []
    QFrame_rows = []

    for iAtom in range(nAtoms):
        has_A = d['A'][iAtom] is not None
        has_Q = d['Q'][iAtom] is not None
        if has_A or has_Q:
            element = d['elements'][iAtom]
            ref_iso = (d.get('isotopes') or [None] * nAtoms)[iAtom] or _reference_isotope(element)
            if ref_iso is None:
                ref_iso = element  # fallback
            nuc_symbols.append(ref_iso)
            nuc_indices.append(iAtom + 1)  # 1-based

            if has_A:
                A_rows.append(d['A'][iAtom])
                AFrame_rows.append(d['AFrame'][iAtom] if d['AFrame'][iAtom] is not None else np.zeros(3))
            else:
                A_rows.append(np.zeros(3))
                AFrame_rows.append(np.zeros(3))

            if has_Q:
                Q_rows.append(d['Q'][iAtom])
                QFrame_rows.append(d['QFrame'][iAtom] if d['QFrame'][iAtom] is not None else np.zeros(3))
            else:
                Q_rows.append(np.zeros(3))
                QFrame_rows.append(np.zeros(3))

    # Apply hyperfine cutoff
    if hf_cutoff > 0 and A_rows:
        keep = []
        for i, a in enumerate(A_rows):
            if np.max(np.abs(a)) > abs(hf_cutoff):
                keep.append(i)
        nuc_symbols = [nuc_symbols[i] for i in keep]
        nuc_indices = [nuc_indices[i] for i in keep]
        A_rows = [A_rows[i] for i in keep]
        AFrame_rows = [AFrame_rows[i] for i in keep]
        Q_rows = [Q_rows[i] for i in keep]
        QFrame_rows = [QFrame_rows[i] for i in keep]

    # Build SpinSystem kwargs
    kwargs = {'S': [S]}

    if g_vals is not None:
        kwargs['g'] = g_vals.tolist()
        if g_frame is not None:
            kwargs['gFrame'] = g_frame.tolist()

    if D_vals is not None:
        kwargs['D'] = D_vals.tolist()
        if D_frame is not None:
            kwargs['DFrame'] = D_frame.tolist()

    if nuc_symbols:
        kwargs['Nucs'] = nuc_symbols
        kwargs['A'] = np.array(A_rows)
        kwargs['AFrame'] = np.array(AFrame_rows)
        if any(not np.all(q == 0) for q in Q_rows):
            kwargs['Q'] = np.array(Q_rows)
            kwargs['QFrame'] = np.array(QFrame_rows)

    sys = SpinSystem(**kwargs)

    # Build OrcaData
    metadata = OrcaData(
        graw=d.get('g_raw'),
        g_sym=d.get('g_sym'),
        Draw=d.get('D_raw'),
        hfc=d.get('Araw', []),
        efg=d.get('efg', []),
        xyz=d.get('xyz'),
        elements=d.get('elements', []),
        atom_numbers=d.get('atom_numbers', []),
        charge=d.get('charge', 0),
        multiplicity=d.get('multiplicity', 1),
        mulliken_charge=d.get('mulliken_charge', np.zeros(0)),
        mulliken_spin=d.get('mulliken_spin', np.zeros(0)),
        orca_version=d.get('orca_version', ''),
        input_file=d.get('input_file', ''),
        nucs_idx=nuc_indices,
        g_source=d.get('g_source', ''),
        D_source=d.get('D_source', ''),
        kramers_g=d.get('kramers_g', []),
    )

    return sys, metadata


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def orca2torchspin(
    filename: Union[str, Path],
    hf_cutoff: float = 0.0,
    *,
    multiplicity: Optional[int] = None,
    job: Optional[int] = None,
) -> tuple["SpinSystem", "OrcaData"] | list[tuple["SpinSystem", "OrcaData"]]:
    """Load ORCA calculation output → torchspin SpinSystem.

    Parameters
    ----------
    filename : str or Path
        Path to ORCA output file (``.out``, ``.prop``, ``_property.txt``, or
        ``.property.txt``).
    hf_cutoff : float, optional
        Hyperfine coupling cutoff in MHz. Nuclei with ``max(|A|) <= cutoff``
        are excluded.  Default: 0 (include all nuclei with non-zero HFC).
    multiplicity : int, optional
        Spin multiplicity 2S+1, for files that do not state it (binary ``.prop`` files of
        old ORCA versions; property files cut down to the tensors).  Such a ``.prop`` file
        is read as S = 1/2 with a warning when this is not given; a text file raises.  A
        value that contradicts the file raises.
    job : int, optional
        Which job (1-based) to read from a main output file that holds several jobs
        (``$new_job``).  Default: the last job, with a warning.  The jobs are never mixed.

    Returns
    -------
    (SpinSystem, OrcaData) for single-structure files, or
    list of (SpinSystem, OrcaData) for multi-structure files (scans).
    """
    filepath = Path(filename)
    if not filepath.exists():
        raise FileNotFoundError(f"Cannot find ORCA output file: {filepath}")
    if multiplicity is not None and not (isinstance(multiplicity, (int, np.integer)) and multiplicity >= 1):
        raise ValueError(f"multiplicity={multiplicity!r}: must be a positive integer, 2S+1.")

    # Detect file type
    name = filepath.name
    ext = filepath.suffix.lower()

    if ext == '.prop':
        readmode = 'propbin'
    elif name.endswith(('_property.txt', '.property.txt')):
        readmode = 'proptxt'
    else:
        readmode = 'mainout'

    # Version guard for buggy ORCA 5.0.0-5.0.3 property files
    if readmode == 'proptxt':
        # Try to find the main output file to check version
        main_path = filepath.parent / re.sub(r'[._]property\.txt$', '', filepath.name)
        # Try common extensions
        for ext_try in ['', '.out', '.log']:
            candidate = Path(str(main_path) + ext_try)
            if candidate.exists():
                version = _get_orca_version(candidate)
                if version in ('5.0.0', '5.0.1', '5.0.2', '5.0.3'):
                    raise ValueError(
                        f"Cannot read property file for ORCA version {version}. "
                        "Use main output file instead."
                    )
                break

    # Parse
    if job is not None and readmode != 'mainout':
        raise ValueError("job= applies to main output files only: ORCA writes one property file per job "
                         "(name_job2_property.txt, ...), so read the file of the job you want.")
    if readmode == 'mainout':
        parsed_list = _parse_mainoutput(filepath, job, multiplicity)
    elif readmode == 'propbin':
        parsed_list = _parse_propbin(filepath, multiplicity)
    elif readmode == 'proptxt':
        parsed_list = _parse_proptxt(filepath, multiplicity)
    else:
        raise ValueError(f"Unknown read mode: {readmode}")

    if not parsed_list:
        raise ValueError(f"No data found in ORCA file: {filepath}")

    # Build SpinSystems
    results = []
    for d in parsed_list:
        sys, data = _build_spinsystem(d, hf_cutoff)
        results.append((sys, data))

    if len(results) == 1:
        return results[0]
    return results

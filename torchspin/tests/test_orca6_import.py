"""ORCA 6 outputs and property files, and which g and D are read (B148-B152).

The ``*_v611`` files are ORCA 6.1.1 runs of small molecules in tilted orientations (cof2, cof2qd,
cuf2 and ohscan are cut down to the parts that hold the tensors)."""
import warnings
from pathlib import Path

import numpy as np
import pytest

from torchspin.orca2torchspin import _version_in, orca2torchspin
from torchspin.rotations import erot

ORCA = Path(__file__).resolve().parents[2] / 'tests' / 'orca'
pytestmark = pytest.mark.skipif(not (ORCA / 'methyl_v611.out').exists(), reason='tests/orca not available')


def _load(name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return orca2torchspin(ORCA / name)


def _mol(values, frame):
    R = erot([float(v) for v in frame]).numpy()
    return R.T @ np.diag(np.asarray(values, dtype=float)) @ R


def _tensors(sys):
    out = {k: _mol(getattr(sys, k).ravel(), getattr(sys, k + 'Frame').ravel())
           for k in ('g', 'D') if getattr(sys, k) is not None}
    for k in ('A', 'Q'):
        if sys.Nucs and getattr(sys, k) is not None:
            for i, nuc in enumerate(sys.Nucs):
                out[f'{k}{i}{nuc}'] = _mol(getattr(sys, k)[i], getattr(sys, k + 'Frame')[i])
    return out


@pytest.mark.parametrize('name, S, charge', [('methyl', 0.5, 0), ('nhtriplet', 1.0, 0), ('bh3anion', 0.5, -1),
                                             ('oh_dh', 0.5, 0), ('cof2', 1.5, 0), ('cof2qd', 1.5, 0)])
def test_main_output_and_property_file_agree(name, S, charge):
    (s1, d1), (s2, d2) = _load(name + '_v611.out'), _load(name + '_v611.property.txt')
    assert d1.orca_version == d2.orca_version == '6.1.1'
    assert d1.charge == d2.charge == charge
    assert float(s1.S[0]) == float(s2.S[0]) == S
    assert s1.Nucs == s2.Nucs
    np.testing.assert_allclose(d1.xyz, d2.xyz, atol=1e-6)
    t1, t2 = _tensors(s1), _tensors(s2)
    assert t1.keys() == t2.keys() and 'g' in t1
    for k in t1:
        np.testing.assert_allclose(t1[k], t2[k], atol=2e-6 * max(1.0, np.abs(t1[k]).max()), err_msg=k)


def test_methyl_equals_the_orca5_calculation():
    new, old = _tensors(_load('methyl_v611.out')[0]), _tensors(_load('methyl_tilted_all.oof')[0])
    assert new.keys() == old.keys()
    for k in new:                                              # different integration grids: 0.2 MHz in A(13C)
        np.testing.assert_allclose(new[k], old[k], atol=2e-3 * np.abs(old[k]).max(), err_msg=k)


def test_orca5_property_file_gives_Q_in_MHz():
    a, b = _tensors(_load('methyl_tilted_all_property.txt')[0]), _tensors(_load('methyl_tilted_all.oof')[0])
    assert any(k.startswith('Q') for k in a)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-4 * np.abs(b[k]).max(), err_msg=k)


def test_double_hybrid_uses_the_relaxed_mp2_density_for_g_and_A():
    sys, data = _load('oh_dh_v611.out')                        # SCF, unrelaxed MP2 and relaxed MP2 in the file
    assert 'MP2' in data.g_source
    text = (ORCA / 'oh_dh_v611.out').read_text().split('ELECTRONIC G-MATRIX')
    values = [[float(v) for v in part.split('g(tot)')[1].split()[:3]] for part in text[1:]]
    assert len(values) == 3 and np.abs(np.subtract(values[0], values[2])).max() > 1e-3
    np.testing.assert_allclose(np.sort(sys.g.numpy().ravel()), np.sort(values[2]), atol=2e-6)
    np.testing.assert_allclose(np.sort(sys.A[1].numpy()), np.sort([18.9505, -92.7639, -143.1711]), atol=1e-3)


@pytest.mark.parametrize('ending', ['.out', '.property.txt'])
def test_multireference_reads_the_effective_hamiltonian_not_a_doublet(ending):
    sys, data = _load('cof2_v611' + ending)
    assert data.g_source == data.D_source == 'NEVPT2 effective Hamiltonian'
    np.testing.assert_allclose(np.sort(sys.g.numpy().ravel()), [1.1879986, 1.6090605, 4.2114470], atol=2e-6)
    assert abs(float(sys.D.sum())) < 1e-6 * float(sys.D.abs().max())
    assert [(k['pair'], round(k['g'][2], 3)) for k in data.kramers_g] == [(1, 11.548), (1, 11.513)]


@pytest.mark.parametrize('ending', ['.out', '.property.txt'])
def test_quasi_degenerate_nevpt2_is_the_last_level_and_is_named(ending):
    """ORCA writes its g matrices to the property file under the name of CASSCF, after those of NEVPT2.  The
    numbers are the g-factors that ORCA prints below "QDPT WITH QD-NEVPT2 ENERGIES AND CI-VECTORS"."""
    sys, data = _load('cof2qd_v611' + ending)
    assert data.g_source == data.D_source == 'QD-NEVPT2 effective Hamiltonian'
    printed = (ORCA / 'cof2qd_v611.out').read_text().split('QDPT WITH QD-NEVPT2')[1].split('g-factors:')[1].split()[:3]
    np.testing.assert_allclose(np.sort(sys.g.numpy().ravel()), np.sort(np.array(printed, dtype=float)), atol=2e-6)
    assert [(k['source'], k['pair']) for k in data.kramers_g] == [
        (f'{level} Kramers pair {n}', n) for level in ('CASSCF', 'NEVPT2', 'QD-NEVPT2') for n in (1, 2)]


def test_multireference_doublet_and_poor_projection_warning():
    sys, data = _load('cuf2_v611.property.txt')
    assert float(sys.S[0]) == 0.5 and sys.D is None and data.g_source.endswith('effective Hamiltonian')
    with pytest.warns(UserWarning, match='describes the ground multiplet poorly'):
        orca2torchspin(ORCA / 'cof2_v611.out')


def test_principal_axes_follow_the_convention_in_the_file(tmp_path):
    """The eigenvectors printed by ORCA belong to g g^T (B g S)."""
    sys, data = _load('cof2_v611.out')
    text = (ORCA / 'cof2_v611.out').read_text().split('FROM EFFECTIVE HAMILTONIAN')[2]
    rows = [ln.split() for ln in text.split('Orientation:')[1].splitlines()[1:4]]
    R = np.array([[float(v) for v in r[1:]] for r in rows])
    printed = R @ np.diag([1.1879986, 1.6090605, 4.2114470]) @ R.T
    np.testing.assert_allclose(_tensors(sys)['g'], printed, atol=5e-6)
    # an older file with the other convention
    old = tmp_path / 'old.out'
    old.write_text((ORCA / 'cof2_v611.out').read_text().replace('eigenvalues of g*gT', 'eigenvalues of gT*g'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g = _tensors(orca2torchspin(old)[0])['g']
    np.testing.assert_allclose(g @ g, data.graw.T @ data.graw, atol=1e-5)
    assert np.abs(g - printed).max() > 1e-4


def test_scan_gives_one_system_per_geometry():
    out = _load('ohscan_v611.property.txt')
    r = [np.linalg.norm(d.xyz[1] - d.xyz[0]) for _, d in out]
    np.testing.assert_allclose(r, [0.95, 1.05], atol=1e-5)
    assert abs(float(out[0][0].A[0].min() - out[1][0].A[0].min())) > 1


def test_only_doublet_g_values_are_not_given_to_the_true_spin(tmp_path):
    text = (ORCA / 'cof2_v611.out').read_text().replace('ELECTRONIC G-MATRIX FROM EFFECTIVE HAMILTONIAN', 'CUT')
    f = tmp_path / 'doublets.out'
    f.write_text(text)
    with pytest.warns(UserWarning, match='single Kramers doublets'):
        sys, data = orca2torchspin(f)
    assert data.graw is None and len(data.kramers_g) == 2


def test_isotope_of_the_file_and_text_before_the_banner(tmp_path):
    text = (ORCA / 'nhtriplet_v611.out').read_text()
    assert 'Isotope=   14' in text
    f = tmp_path / 'n15.out'
    f.write_text('Linux node 3.10.0-1160 #1 SMP\n' + 'module loaded\n' * 20 + text.replace('Isotope=   14', 'Isotope=   15'))
    sys, data = orca2torchspin(f)
    assert sys.Nucs[0] == '15N' and data.orca_version == '6.1.1'


def test_version_line():
    assert _version_in(['Linux 3.10.0-1160', '   Program Version 5.0.1 -  RELEASE  -']) == '5.0.1'
    assert _version_in(['nothing']) == ''

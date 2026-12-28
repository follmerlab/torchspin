"""ORCA import: isotopes in ORCA 5 property files (B186); multiplicity and jobs (B187).

All inputs are the sample files in ``tests/orca`` or edits of them made in ``tmp_path``.  An edit
keeps the line layout of the real file and changes only the fields named in the test.  The
multi-job output is put together from two ORCA 6.1.1 samples in the layout of a real ``$new_job``
output (ORCA 4.1.2: the input echo, a "THERE ARE n JOBS" box, then one
``$$$$  JOB NUMBER  n $$$$`` banner in front of each job).
"""
import warnings
from pathlib import Path

import numpy as np
import pytest

from torchspin.nucdata import nucqmom, nucspin
from torchspin.orca2torchspin import orca2torchspin

ORCA = Path(__file__).resolve().parents[2] / 'tests' / 'orca'
pytestmark = pytest.mark.skipif(not (ORCA / 'hydroxyl_parascan_property.txt').exists(),
                                reason='tests/orca not available')

# e^2 q Q / h in MHz for Q = 1 barn and an electric field gradient of 1 atomic unit
MHZ_PER_BARN_AU = 234.96478


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return orca2torchspin(*args, **kwargs)


def _strict(*args, **kwargs):
    """Read with every warning turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        return orca2torchspin(*args, **kwargs)


def _edited(tmp_path, source, *replacements, name='edited_property.txt'):
    text = (ORCA / source).read_text()
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    f = tmp_path / name
    f.write_text(text)
    return f


# ----------------------------------------------------------------------------------------------
# B186: the isotope of an ORCA 5 property file
# ----------------------------------------------------------------------------------------------
DEUTERATED = (('Isotope: 1 ', 'Isotope: 2 '), ('Nuclear Spin:  0.5', 'Nuclear Spin:  1.0'))


def test_orca5_property_file_labels_A_with_the_isotope_of_the_calculation(tmp_path):
    """The A tensor in the file is the one ORCA calculated for that isotope: it is not rescaled,
    and the nucleus must carry the isotope's name."""
    f = _edited(tmp_path, 'hydroxyl_098_v503_property.txt', *DEUTERATED)
    sys, _ = _quiet(f)
    assert sys.Nucs == ['2H']
    np.testing.assert_allclose(sys.A.numpy(), [[21.955989, -102.479432, -140.839259]], rtol=0, atol=1e-6)
    # the file as ORCA wrote it is read as before
    sys, _ = _quiet(ORCA / 'hydroxyl_098_v503_property.txt')
    assert sys.Nucs == ['1H']


def test_orca5_scan_property_file_labels_every_structure(tmp_path):
    f = _edited(tmp_path, 'hydroxyl_parascan_property.txt', *DEUTERATED)
    for (sys, _), (ref, _) in zip(_strict(f), _quiet(ORCA / 'hydroxyl_parascan_property.txt')):
        assert sys.Nucs == ['17O', '2H'] and ref.Nucs == ['17O', '1H']
        np.testing.assert_array_equal(sys.A.numpy(), ref.A.numpy())


def test_orca5_property_file_Q_uses_the_quadrupole_moment_of_the_isotope(tmp_path):
    """35Cl and 37Cl both have I = 3/2 but different quadrupole moments.  The second atom of the
    scan sample is renamed to chlorine-37 (an edit for the reader's sake; the numbers stay those
    of the hydroxyl hydrogen).  Q follows from the field gradient printed in the file."""
    f = _edited(tmp_path, 'hydroxyl_parascan_property.txt',
                ('Nucleus: 1 H ', 'Nucleus: 1 Cl '), (' 1 H  ', ' 1 Cl '),
                ('Isotope: 1 ', 'Isotope: 37 '), ('Nuclear Spin:  0.5', 'Nuclear Spin:  1.5'))
    sys, data = _strict(f)[0]
    assert sys.Nucs == ['17O', '37Cl'] and data.elements == ['O', 'Cl']
    V = np.array([-0.167764, -0.237507, 0.405271])          # "EFG Eigenvalues (atomic units)", first structure
    I = 1.5
    K = MHZ_PER_BARN_AU * float(nucqmom('37Cl')) * V[2] / (4 * I * (2 * I - 1))
    eta = (V[0] - V[1]) / V[2]
    expected = K * np.array([-(1 - eta), -(1 + eta), 2.0])
    np.testing.assert_allclose(sys.Q[1].numpy(), expected, rtol=2e-5)
    # with the moment of 35Cl (most abundant) every value would be 27 % larger
    assert float(nucqmom('35Cl')) / float(nucqmom('37Cl')) == pytest.approx(1.2686, abs=1e-3)


def test_orca5_property_file_isotope_that_torchspin_does_not_know_warns(tmp_path):
    f = _edited(tmp_path, 'hydroxyl_parascan_property.txt', ('Isotope: 1 ', 'Isotope: 4 '))
    with pytest.warns(UserWarning, match='isotope 4H.*labeled 1H'):
        out = orca2torchspin(f)
    assert out[0][0].Nucs == ['17O', '1H']


def test_orca5_property_file_nuclear_spin_that_contradicts_the_isotope_warns(tmp_path):
    f = _edited(tmp_path, 'hydroxyl_parascan_property.txt', ('Isotope: 1 ', 'Isotope: 2 '))
    with pytest.warns(UserWarning, match='nuclear spin 0.5 for 2H'):
        out = orca2torchspin(f)
    assert out[0][0].Nucs == ['17O', '2H'] and float(nucspin('2H')) == 1.0


# ----------------------------------------------------------------------------------------------
# B187 (a): ORCA 5 scan property files have no $ Calculation_Info
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name, n', [('hydroxyl_parascan', 4), ('hydroxyl_optscan', 8)])
def test_orca5_scan_property_file_is_a_doublet(name, n):
    out = _strict(ORCA / f'{name}_property.txt')
    assert len(out) == n and '$ Calculation_Info' not in (ORCA / f'{name}_property.txt').read_text()
    assert [(float(s.S[0]), d.multiplicity) for s, d in out] == [(0.5, 2)] * n
    main = _quiet(ORCA / f'{name}.oof')
    assert {float(s.S[0]) for s, _ in main} == {0.5}


def test_orca5_property_file_without_any_multiplicity_raises_and_takes_it_from_the_caller(tmp_path):
    f = _edited(tmp_path, 'hydroxyl_parascan_property.txt', (' Spin multiplicity: 2 \n', ' Spin multiplicity: \n'))
    with pytest.raises(ValueError, match=r'multiplicity=2'):
        orca2torchspin(f)
    out = _strict(f, multiplicity=2)
    assert [float(s.S[0]) for s, _ in out] == [0.5] * 4


def test_multiplicity_that_contradicts_the_file_raises():
    with pytest.raises(ValueError, match='states multiplicity 2'):
        orca2torchspin(ORCA / 'hydroxyl_parascan_property.txt', multiplicity=4)
    with pytest.raises(ValueError, match='states multiplicity 3'):
        orca2torchspin(ORCA / 'dioxygen_gD_v400.prop', multiplicity=2)
    with pytest.raises(ValueError, match='positive integer'):
        orca2torchspin(ORCA / 'hydroxyl_parascan_property.txt', multiplicity=0)
    sys, data = _strict(ORCA / 'methyl_v611.out', multiplicity=2)
    assert float(sys.S[0]) == 0.5 and data.multiplicity == 2


def test_orca5_property_file_with_calculation_info_is_unchanged():
    sys, data = _strict(ORCA / 'dioxygen_singlepoint_property.txt')
    assert float(sys.S[0]) == 1.0 and data.multiplicity == 3
    sys, data = _strict(ORCA / 'water_property.txt')
    assert float(sys.S[0]) == 0.0 and data.multiplicity == 1


# ----------------------------------------------------------------------------------------------
# B187 (b): binary .prop files of old ORCA versions without a multiplicity record
# ----------------------------------------------------------------------------------------------
def test_prop_file_without_multiplicity_warns_instead_of_silently_giving_a_doublet():
    """dioxygen_gD.prop is triplet O2 (dioxygen_gD.oof: S = 1) and holds a D tensor."""
    with pytest.warns(UserWarning, match=r'does not record the spin multiplicity.*D tensor.*multiplicity='):
        sys, data = orca2torchspin(ORCA / 'dioxygen_gD.prop')
    assert float(sys.S[0]) == 0.5 and data.multiplicity == 2          # the old default, now announced
    with pytest.warns(UserWarning, match=r'does not record the spin multiplicity.*multiplicity='):
        orca2torchspin(ORCA / 'hydroxyl_g.prop')


def test_prop_file_takes_the_multiplicity_from_the_caller():
    sys, data = _strict(ORCA / 'dioxygen_gD.prop', multiplicity=3)
    ref, _ = _quiet(ORCA / 'dioxygen_gD.oof')
    assert float(sys.S[0]) == float(ref.S[0]) == 1.0 and data.multiplicity == 3
    np.testing.assert_allclose(np.sort(sys.D.numpy().ravel()), np.sort(ref.D.numpy().ravel()), rtol=1e-4, atol=1)


def test_prop_file_with_a_multiplicity_record_does_not_warn():
    sys, data = _strict(ORCA / 'dioxygen_gD_v400.prop')
    assert float(sys.S[0]) == 1.0 and data.multiplicity == 3


# ----------------------------------------------------------------------------------------------
# B187 (c): several jobs in one main output
# ----------------------------------------------------------------------------------------------
def _job_body(name):
    """(header up to the end of the input echo, the rest) of a single-job sample."""
    lines = (ORCA / name).read_text().splitlines(keepends=True)
    k = next(i for i, l in enumerate(lines) if '****END OF INPUT****' in l) + 2
    return lines[:k], lines[k:]


@pytest.fixture
def two_jobs(tmp_path):
    """Job 1: NH triplet (S = 1, D, one 14N).  Job 2: methyl radical (S = 1/2, no D, 13C + 3 1H)."""
    head, nh = _job_body('nhtriplet_v611.out')
    _, methyl = _job_body('methyl_v611.out')
    pad = ' ' * 17
    box = ['\n', '\n', pad + '$' * 46 + ' \n', pad + '$ THERE ARE  2 JOBS TO BE PROCESSED THIS RUN $\n',
           pad + '$' * 46 + ' \n', '\n', '\n', '\n', '\n']

    def banner(n):
        return [pad + f'$$$$$$$$$$$$$$$$  JOB NUMBER  {n} $$$$$$$$$$$$$$\n', '\n', '\n']

    f = tmp_path / 'two_jobs.out'
    f.write_text(''.join(head + box + banner(1) + nh + ['\n', '\n'] + banner(2) + methyl))
    return f


def _same(a, b):
    (s1, d1), (s2, d2) = a, b
    assert float(s1.S[0]) == float(s2.S[0]) and d1.multiplicity == d2.multiplicity and d1.charge == d2.charge
    assert s1.Nucs == s2.Nucs and d1.elements == d2.elements
    np.testing.assert_array_equal(d1.xyz, d2.xyz)
    for key in ('g', 'D', 'A', 'Q'):
        v1, v2 = getattr(s1, key), getattr(s2, key)
        assert (v1 is None) == (v2 is None), key
        if v1 is not None:
            np.testing.assert_array_equal(v1.numpy(), v2.numpy())


def test_multi_job_output_reads_the_last_job_only_and_says_so(two_jobs):
    with pytest.warns(UserWarning, match=r'holds 2 ORCA jobs.*job=1\.\.2'):
        out = orca2torchspin(two_jobs)
    sys, data = out
    assert float(sys.S[0]) == 0.5 and data.multiplicity == 2 and sys.D is None       # not S = 1 and the D of NH
    assert sys.Nucs == ['13C', '1H', '1H', '1H']
    _same(out, _quiet(ORCA / 'methyl_v611.out'))


def test_multi_job_output_job_argument(two_jobs):
    _same(_strict(two_jobs, job=1), _quiet(ORCA / 'nhtriplet_v611.out'))
    _same(_strict(two_jobs, job=2), _quiet(ORCA / 'methyl_v611.out'))
    assert float(_strict(two_jobs, job=1)[0].S[0]) == 1.0
    for bad in (0, 3, 1.5):
        with pytest.raises(ValueError, match='has 2 jobs'):
            orca2torchspin(two_jobs, job=bad)
    with pytest.raises(ValueError, match='has 1 job;'):
        orca2torchspin(ORCA / 'methyl_v611.out', job=2)
    _same(_strict(ORCA / 'methyl_v611.out', job=1), _quiet(ORCA / 'methyl_v611.out'))
    with pytest.raises(ValueError, match='main output files only'):
        orca2torchspin(ORCA / 'methyl_v611.property.txt', job=1)


def test_two_runs_appended_to_one_file_are_not_mixed(tmp_path):
    f = tmp_path / 'appended.out'
    f.write_text((ORCA / 'nhtriplet_v611.out').read_text() + '\n\n' + (ORCA / 'methyl_v611.out').read_text())
    with pytest.warns(UserWarning, match='output of 2 ORCA runs'):
        out = orca2torchspin(f)
    assert float(out[0].S[0]) == 0.5 and out[0].D is None
    _same(out, _quiet(ORCA / 'methyl_v611.out'))

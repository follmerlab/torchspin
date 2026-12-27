"""load_cw, FitResult.report and the unit warnings of Experiment."""
import warnings

import numpy as np
import pytest

from torchspin import Experiment, FitOptions, FitResult, SpinSystem, esfit, load_cw, pepper


def bes3t(path, B_G, y, cplx=False, **header):
    h = dict(BSEQ='BIG', IKKF='CPLX' if cplx else 'REAL', XTYP='IDX', IRFMT='D', XPTS=len(B_G), XMIN=B_G[0],
             XWID=B_G[-1] - B_G[0], XNAM="'Field'", XUNI="'G'", MWFQ='9.505e+09', MWPW='0.02', B0MA='0.0003',
             Harmonic=1, TITL="'sample'")
    h.update(header)
    path.with_suffix('.DSC').write_text('#DESC\t1.2\n' + ''.join(f'{k}\t{v}\n' for k, v in h.items() if v is not None))
    np.asarray(np.column_stack([y, 0 * y]).ravel() if cplx else y, dtype='>f8').tofile(path.with_suffix('.DTA'))
    return path.with_suffix('.DSC')


B = np.linspace(3000., 3600., 601)
Y = np.exp(-((B - 3300) / 40) ** 2)


@pytest.mark.parametrize('cplx', [False, True])
def test_units_and_header(tmp_path, cplx):
    d = load_cw(bes3t(tmp_path / 'a', B, Y, cplx=cplx, STMP='77.0'))
    np.testing.assert_allclose(d.B, B / 10)
    np.testing.assert_allclose(d.y, Y)
    assert not np.iscomplexobj(d.y)
    e = d.exp
    assert (e.mwFreq, e.Range, e.nPoints, e.Harmonic, e.Temperature, e.ModAmp) == \
        (pytest.approx(9.505), pytest.approx([300, 360]), 601, 1, 77.0, 0.0)
    assert d.info['mwPower_mW'] == pytest.approx(20) and d.info['ModAmp_mT'] == pytest.approx(0.3)
    text = str(d)
    assert 'sample' in text and '9.505 GHz' in text and '77 K' in text and 'not simulated' in text


def test_esp_file(tmp_path):
    (tmp_path / 'b.par').write_text('DOS  Format\nANZ 601\nJSS 0\nGST 3000.0\nGSI 600.0\nJUN G\nJEX field-sweep\nRES 601\n'
                                    'HCF 3300\nHSW 600\nRMA 5.0\nMF 9.396753\nMP 1.002e+000\n')
    Y.astype('<f4').tofile(tmp_path / 'b.spc')
    d = load_cw(tmp_path / 'b.spc', modulation=True)
    assert d.exp.mwFreq == pytest.approx(9.396753) and d.exp.ModAmp == pytest.approx(0.5) and d.exp.Temperature is None
    np.testing.assert_allclose(d.B, B / 10)
    assert any('harmonic' in n for n in d.notes) and any('temperature' in n for n in d.notes)


def test_range_average_and_overrides(tmp_path):
    f = bes3t(tmp_path / 'a', B, Y)
    d = load_cw(f, Range=[310, 350], average=4, mwFreq=9.4, Temperature=5, Harmonic=2)
    assert d.B.size == 100 and d.B[0] == pytest.approx(310.15) and d.exp.nPoints == 100
    np.testing.assert_allclose(np.linspace(*d.exp.Range, d.exp.nPoints), d.B)
    np.testing.assert_allclose(d.y, Y[100:500].reshape(100, 4).mean(axis=1))
    assert (d.exp.mwFreq, d.exp.Temperature, d.exp.Harmonic) == (9.4, 5.0, 2)


def test_clear_errors(tmp_path):
    f = bes3t(tmp_path / 'a', B, Y)
    with pytest.raises(ValueError, match='covers 300.00 to 360.00 mT'):
        load_cw(f, Range=[3000, 3600])
    with pytest.raises(ValueError, match='pass mwFreq'):
        load_cw(bes3t(tmp_path / 'c', B, Y, MWFQ=None))
    with pytest.raises(ValueError, match='not a field sweep'):
        load_cw(bes3t(tmp_path / 'd', B, Y, XNAM="'Time'", XUNI="'s'"))
    with pytest.raises(ValueError, match='not one-dimensional'):
        load_cw(bes3t(tmp_path / 'e', B[:300], Y[:600], YPTS=2, YTYP='IDX', YMIN=0, YWID=1))
    with pytest.raises(ValueError, match='Bruker'):
        load_cw(tmp_path / 'x.xml')
    with pytest.raises(ValueError, match='no modulation'):
        load_cw(bes3t(tmp_path / 'g', B, Y, B0MA=None), modulation=True)


def test_from_file_to_report(tmp_path):
    exp = Experiment(mwFreq=9.505, Range=[300, 360], nPoints=601)
    true = SpinSystem(S=0.5, g=[2.0, 2.05, 2.1], lw=[0, 1.5])
    y = pepper(true, exp)[1].numpy()
    y = y + 0.01 * np.abs(y).max() * np.random.default_rng(1).standard_normal(y.size)
    d = load_cw(bes3t(tmp_path / 'a', B, y))
    res = esfit(d.y, pepper, {'Sys': SpinSystem(S=0.5, g=[2.002, 2.05, 2.1], lw=[0, 1.2]), 'Exp': d.exp},
                vary={'Sys': {'g': [0.01, 0, 0], 'lw': [0, 1.0]}})
    assert res.punits == ['', 'mT']
    text = res.report()
    assert text == str(res)
    row = next(x for x in text.splitlines() if x.startswith('Sys.lw[1]'))
    assert 'mT' in row and ' to ' in row and row.split()[-1].startswith('1.2')
    assert 'converged' in text and 'RMSD' in text
    res.save(tmp_path / 'r.json')
    assert FitResult.load(tmp_path / 'r.json').report() == text


def test_report_notes():
    x = np.linspace(-3, 3, 201)
    y = np.exp(-x ** 2) + 0.01 * np.random.default_rng(0).standard_normal(x.size)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = esfit(y, lambda p: np.exp(-(x - p[0]) ** 2 / p[1] ** 2), [0.3, 1.5], lb=[0.2, 0.5], ub=[1, 2],
                    options=FitOptions(method='levmar'))
    text = res.report()
    assert 'at a bound' in text and 'p0' in text.split('at a bound')[1]
    res = esfit(y, lambda p: np.exp(-(x - p[0] - p[1] + 1e-3 * p[1] * x) ** 2), [0.1, 0.1], vary=[1, 1],
                options=FitOptions(method='levmar'))
    assert 'strongly correlated' in res.report()
    res = esfit(y, lambda p: np.exp(-(x - p[0]) ** 2), [0.1], vary=[1],
                options=FitOptions(method='levmar', compute_uncertainties=False))
    assert 'no error estimates' in res.report()


def test_small_values_keep_their_digits():
    from torchspin._fit_report import _digits, _show
    assert _show(2.3456e-9, *_digits(2.3456e-9, 1.2e-11)) == '2.346e-9'
    assert _show(2.00234, *_digits(2.00234, 0.00012)) == '2.00234'
    assert _show(560.0, *_digits(560.0, 37.0)) == '560'
    assert _show(0.0, *_digits(0.0, float('nan'))) == '0.00000'


def test_unit_warnings():
    with pytest.warns(UserWarning, match='gauss'):
        Experiment(mwFreq=9.5, Range=[3000, 3600])
    with pytest.warns(UserWarning, match='GHz'):
        Experiment(mwFreq=9.5e9, Range=[300, 360])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for f, r in ((9.5, [0, 1000]), (9.5, [50, 1500]), (263, [9300, 9500]), (1.0, [20, 60]), (34, [900, 1300])):
            Experiment(mwFreq=f, Range=r)

"""B190, data-handling and test-gap findings of the 2026-12-28 review.

Each test compares with a truth that does not come from the code under test:
a direct average over the modulation cycle, known signal poles, known g values,
a write-then-read round trip, a file written byte by byte, an analytic formula.

* R4-11 ``rescaledata('lsq')``: what the scale is (documentation fix).
* R4-12 ``mlpsvd(method2d='stack')``: common poles of several spectra.
* R4-13 ``estimate_parameters``: rhombic g values.
* R4-14 ``fieldmod(harmonic=0)`` and the negative-frequency cutoff.
* R5-7/8 ``eprsave``: non-uniform axis, parameters of a 2D file.
* R5-9 SpecMan ``.exp`` input and missing ``.exp``.
* R5-10 multi-dimensional ``.eco``/``.d00``: EasySpin's order, with a warning.
* R6-5 behavior that no test pinned (surviving mutants of the review).
"""
import math
import re
import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.linalg import expm
from scipy.special import jv

from torchspin import Experiment, Options, SpinSystem, chili, eprload, pepper
from torchspin.autoguess import estimate_parameters
from torchspin.dataproc import fieldmod, fieldmod_t, rescaledata
from torchspin.eprsave import eprsave
from torchspin.mlpsvd import mlpsvd

EPR_DIR = Path(__file__).resolve().parents[2] / 'tests' / 'eprfiles'
needs_eprfiles = pytest.mark.skipif(not EPR_DIR.exists(), reason="tests/eprfiles/ not found")


# ---------------------------------------------------------------------------
# R4-11  rescaledata(mode='lsq')
# ---------------------------------------------------------------------------

def test_rescaledata_lsq_fits_reference_to_data():
    """The scale is 1/b with b the least-squares fit of b*yref to y (EasySpin),
    which stays near the true scale when y is noisy; the scale that minimizes
    |a*y - yref|^2 does not.  (Documentation fix: the code did not change.)"""
    rng = np.random.default_rng(0)
    r = np.exp(-np.linspace(-4, 4, 400) ** 2)
    y = 2 * r + 0.8 * rng.standard_normal(400)            # true scale y -> r: 0.5
    yscaled, scale = rescaledata(y, r, 'lsq')
    assert scale == pytest.approx((r @ r) / (r @ y), rel=1e-12)
    assert scale == pytest.approx(0.5, rel=0.1)           # 0.524
    assert (y @ r) / (y @ y) < 0.3                        # literal a*y ~ yref: 0.248
    np.testing.assert_allclose(yscaled, y * scale)
    # noise-free: both definitions agree
    assert rescaledata(2 * r, r, 'lsq')[1] == pytest.approx(0.5, rel=1e-12)
    doc = rescaledata.__doc__
    assert 'reference' in doc and 'a·y ≈ yref' not in doc


# ---------------------------------------------------------------------------
# R4-12  mlpsvd(method2d='stack')
# ---------------------------------------------------------------------------

def _two_decays(noise, seed=0):
    t = np.linspace(0, 0.5, 128, endpoint=False)
    rng = np.random.default_rng(seed)

    def comp(A, ph, f, k):
        return A * np.exp(1j * ph) * np.exp(t * (2j * np.pi * f - k))

    def nz():
        return noise * (rng.standard_normal(128) + 1j * rng.standard_normal(128))

    s1 = comp(1.5, 0.7, 50, 5) + comp(0.8, 0.3, -20, 8) + nz()
    s2 = comp(0.5, 0.2, 50, 5) + comp(1.8, 0.9, -20, 8) + nz()
    return t, np.array([s1, s2])


@pytest.mark.parametrize('method', ['ss', 'tls', 'kt'])
def test_mlpsvd_stack_recovers_common_poles(method):
    """Two spectra with the same two poles (f = -20, 50; damping 8, 5) and
    different amplitudes.  Old code: 'ss' damping [7.41, 6.27], 'tls'
    [1.03, 5.11], 'kt' raised."""
    t, data = _two_decays(0.0)
    y, p = mlpsvd(data, t, method, 2, 'stack')
    np.testing.assert_allclose(p.frequency, [-20.0, 50.0], atol=1e-6)
    np.testing.assert_allclose(p.damping, [8.0, 5.0], atol=1e-6)
    assert np.linalg.norm(y - data) / np.linalg.norm(data) < 1e-9
    np.testing.assert_allclose(np.abs(p.amplitude), [[0.8, 1.5], [1.8, 0.5]], atol=1e-6)


@pytest.mark.parametrize('method', ['ss', 'tls', 'kt'])
def test_mlpsvd_stack_with_noise(method):
    t, data = _two_decays(0.01)
    _, p = mlpsvd(data, t, method, 2, 'stack')
    np.testing.assert_allclose(p.frequency, [-20.0, 50.0], atol=0.02)
    np.testing.assert_allclose(p.damping, [8.0, 5.0], atol=0.1)


def test_mlpsvd_stack_matches_sum_for_one_spectrum():
    """With a single spectrum 'stack' and 'sum' are the same problem."""
    t, data = _two_decays(0.01)
    for method in ('ss', 'tls', 'kt'):
        _, ps = mlpsvd(data[0], t, method, 2, 'sum')
        _, pk = mlpsvd(data[0], t, method, 2, 'stack')
        np.testing.assert_allclose(pk.frequency, ps.frequency, atol=1e-8)
        np.testing.assert_allclose(pk.damping, ps.damping, atol=1e-8)


# ---------------------------------------------------------------------------
# R4-13  estimate_parameters, rhombic g
# ---------------------------------------------------------------------------

def _powder_derivative(g, mw_ghz, B, lwpp):
    """First-derivative powder spectrum of an S=1/2 with principal g values *g*,
    by direct summation over orientations (no torchspin simulator)."""
    h_over_muB = 71.44773  # mT/GHz: B = h*nu/(g*muB)
    ct = np.linspace(0, 1, 400)[:, None]
    ph = np.linspace(0, np.pi / 2, 400)[None, :]
    st2 = 1 - ct ** 2
    geff = np.sqrt(g[0] ** 2 * st2 * np.cos(ph) ** 2 + g[1] ** 2 * st2 * np.sin(ph) ** 2
                   + g[2] ** 2 * ct ** 2)
    Bres = (h_over_muB * mw_ghz / geff).ravel()
    dB = B[1] - B[0]
    hist, _ = np.histogram(Bres, bins=len(B), range=(B[0] - dB / 2, B[-1] + dB / 2))
    sigma = lwpp / 2 / dB                                   # Gaussian: lwpp = 2 sigma
    k = np.arange(-int(6 * sigma), int(6 * sigma) + 1)
    absorption = np.convolve(hist.astype(float), np.exp(-k ** 2 / (2 * sigma ** 2)), mode='same')
    return np.gradient(absorption, dB)


@pytest.mark.parametrize('g_true', [[2.15, 2.05, 1.95], [2.30, 2.10, 2.00]])
def test_estimate_parameters_rhombic_g(g_true):
    """Three well-separated features: one g value per feature.  Old code took
    the first three peaks: [2.150, 2.141, 2.052] for g = [2.15, 2.05, 1.95]."""
    B = np.linspace(280, 360, 4096)
    spc = _powder_derivative(g_true, 9.5, B, lwpp=0.6)
    est = estimate_parameters(B, spc, 9.5)
    np.testing.assert_allclose(est['g'], g_true, atol=0.012)
    assert est['giso'] == pytest.approx(np.mean(g_true), abs=0.008)


# ---------------------------------------------------------------------------
# R4-14  fieldmod
# ---------------------------------------------------------------------------

def _cycle_average(B, mod_amp, harmonic, f=lambda b: np.exp(-b ** 2)):
    """mean over one modulation cycle of f(B + mod_amp/2 cos th) cos(harmonic th)."""
    th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    return np.mean(f(B[:, None] + mod_amp / 2 * np.cos(th)[None, :]) * np.cos(harmonic * th)[None, :],
                   axis=1)


@pytest.mark.parametrize('mod_amp', [1e-3, 0.5, 2.0])
def test_fieldmod_harmonic0_is_cycle_average(mod_amp):
    """Harmonic 0 = the spectrum averaged over the modulation cycle.  Old code:
    half of it plus an offset (unit Gaussian, small amplitude: max 0.511, wing
    0.011 in place of 1, 0)."""
    B = np.linspace(-20, 20, 801)
    g = np.exp(-B ** 2)
    truth = _cycle_average(B, mod_amp, 0)
    out = fieldmod(B, g, mod_amp, 0)
    np.testing.assert_allclose(out, truth, atol=1e-10)
    assert abs(out[0]) < 1e-12                               # no offset in the wing
    if mod_amp == 1e-3:
        np.testing.assert_allclose(out, g, atol=1e-6)        # small amplitude: the spectrum
    out_t = fieldmod_t(torch.tensor(B), torch.tensor(g), mod_amp, 0).numpy()
    np.testing.assert_allclose(out_t, truth, atol=1e-7)


def test_fieldmod_harmonic0_keeps_integral():
    B = np.linspace(-20, 20, 801)
    g = np.exp(-B ** 2)
    assert fieldmod(B, g, 2.0, 0).sum() == pytest.approx(g.sum(), rel=1e-10)


@pytest.mark.parametrize('harmonic', [1, 2])
def test_fieldmod_higher_harmonics_keep_easyspin_scale(harmonic):
    """Harmonics >= 1 are unchanged: half the Fourier cosine coefficient."""
    B = np.linspace(-20, 20, 801)
    g = np.exp(-B ** 2)
    truth = 0.5 * _cycle_average(B, 2.0, harmonic)
    np.testing.assert_allclose(fieldmod(B, g, 2.0, harmonic), truth, atol=1e-10)
    np.testing.assert_allclose(
        fieldmod_t(torch.tensor(B), torch.tensor(g), 2.0, harmonic).numpy(), truth, atol=1e-7)


@pytest.mark.parametrize('harmonic', [1, 2])
def test_fieldmod_of_a_noisy_trace_is_the_modulated_sine_series(harmonic):
    """A noisy trace holds every frequency up to the highest one.  The reference
    has no complex FFT: a straight line through the end points plus a sine series
    (scipy's DST), each term modulated analytically.  With a cos(t) added to j,
    sin(w j) has the harmonics J_1(w a) cos(w j) and -J_2(w a) sin(w j), here times
    1/2, EasySpin's convention."""
    from scipy.fft import dst
    rng = np.random.default_rng(1)
    B = np.linspace(-20, 20, 801)
    y = np.exp(-B ** 2) + 0.05 * rng.standard_normal(B.size)
    n, j = B.size, np.arange(B.size)
    a = 0.5 / 2 / (B[1] - B[0])                              # base to peak, in points
    slope = (y[-1] - y[0]) / (n - 1)
    b = dst((y - y[0] - slope * j)[1:-1], type=1) / (n - 1)
    w = np.pi * np.arange(1, n - 1) / (n - 1)
    if harmonic == 1:
        ref = (np.cos(np.outer(j, w)) @ (b * jv(1, w * a)) + slope * a / 2) / 2
    else:
        ref = -np.sin(np.outer(j, w)) @ (b * jv(2, w * a)) / 2
    scale = np.abs(ref).max()
    np.testing.assert_allclose(fieldmod(B, y, 0.5, harmonic), ref, atol=1e-11 * scale)
    np.testing.assert_allclose(fieldmod_t(torch.tensor(B), torch.tensor(y), 0.5, harmonic).numpy(),
                               ref, atol=1e-5 * scale)   # torch Bessel: ~1e-7 (KNOWN_LIMITATIONS)


# ---------------------------------------------------------------------------
# R5-7, R5-8  eprsave
# ---------------------------------------------------------------------------

def test_eprsave_refuses_nonuniform_axis(tmp_path):
    """Old code wrote a linear axis: x[25] = 33.9 was read back as 510.7."""
    x = np.geomspace(1, 1000, 50)
    with pytest.raises(ValueError, match='not uniformly spaced'):
        eprsave(tmp_path / 't1', x, np.exp(-x / 100))
    assert not (tmp_path / 't1.DTA').exists() and not (tmp_path / 't1.DSC').exists()
    with pytest.raises(ValueError, match='NaN or infinite'):
        eprsave(tmp_path / 't2', np.array([1.0, np.nan, 3.0]), np.ones(3))


@pytest.mark.parametrize('x', [
    np.linspace(3300.0, 3400.0, 1024),
    np.linspace(3300.0, 3400.0, 1024).astype(np.float32).astype(float),   # float32 rounding
    np.linspace(350.0, 330.0, 201),                                       # decreasing
    np.arange(0, 2048) * 8e-9,
])
def test_eprsave_uniform_axis_round_trip(tmp_path, x):
    y = np.cos(np.arange(x.size) / 7.0)
    eprsave(tmp_path / 'u', x, y)
    X, Y, _ = eprload(tmp_path / 'u.DTA')
    np.testing.assert_allclose(X, x, rtol=1e-7, atol=1e-3 * abs(x[1] - x[0]))
    np.testing.assert_array_equal(Y, y)


@needs_eprfiles
def test_eprsave_slice_of_2d_file_with_its_params(tmp_path):
    """params of a 2D file carry YPTS; old code wrote it, and eprload of the
    saved slice raised 'cannot reshape array of size 400 into shape (400,400)'."""
    xx, yy, pp = eprload(EPR_DIR / 'hys_2640G_100ns.DSC')
    yy = np.asarray(yy)
    assert yy.ndim == 2 and int(pp['YPTS']) == yy.shape[1]
    eprsave(tmp_path / 'slice', xx[0], yy[:, 3], params=pp, xunit='ns')
    X, Y, P = eprload(tmp_path / 'slice.DTA')
    np.testing.assert_allclose(X, xx[0], rtol=1e-9)
    np.testing.assert_array_equal(Y, yy[:, 3])
    text = (tmp_path / 'slice.DSC').read_text(encoding='latin-1')
    for key in ('YPTS', 'YMIN', 'YWID', 'YNAM', 'YUNI', 'ZPTS'):
        assert not re.search(rf'^{key}\s', text, re.M), key
    assert re.search(r'^YTYP\s+NODATA', text, re.M)
    assert 'MWFQ' in P                                       # other parameters are kept


# ---------------------------------------------------------------------------
# R5-9  SpecMan .exp
# ---------------------------------------------------------------------------

def _same(a, b):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(np.array_equal(p, q) for p, q in zip(a, b))
    return np.array_equal(a, b)


@needs_eprfiles
@pytest.mark.parametrize('name', ['specman_cw', 'specman_2pfs', 'T1_BDPA_dtol_95K'])
def test_eprload_specman_exp_loads_the_d01(name):
    """'.exp' is documented as an input.  Old code: 'Unsupported file extension'."""
    xd, yd, pd_ = eprload(EPR_DIR / 'specman' / f'{name}.d01')
    xe, ye, pe = eprload(EPR_DIR / 'specman' / f'{name}.exp')
    assert _same(xe, xd) and np.array_equal(ye, yd)
    assert set(pe) == set(pd_)


@needs_eprfiles
def test_eprload_exp_of_d00_and_orphan_exp(tmp_path):
    _, yd, _ = eprload(EPR_DIR / '03060101.d00')
    _, ye, _ = eprload(EPR_DIR / '03060101.exp')
    assert np.array_equal(ye, yd)
    shutil.copy(EPR_DIR / '03060101.exp', tmp_path / 'alone.exp')
    with pytest.raises(FileNotFoundError, match='alone.d01'):
        eprload(tmp_path / 'alone.exp')


@needs_eprfiles
def test_eprload_specman_without_exp_warns(tmp_path):
    """Old code returned the index axis 0, 1, 2, ... without a word."""
    shutil.copy(EPR_DIR / 'specman' / 'specman_cw.d01', tmp_path / 'a.d01')
    with pytest.warns(UserWarning, match="parameter file 'a.exp' not found"):
        x, y, p = eprload(tmp_path / 'a.d01')
    np.testing.assert_array_equal(x, np.arange(np.shape(y)[0], dtype=float))
    assert p == {}
    _, y_ref, _ = eprload(EPR_DIR / 'specman' / 'specman_cw.d01')
    np.testing.assert_array_equal(y, y_ref)
    shutil.copy(EPR_DIR / 'specman' / 'specman_cw.exp', tmp_path / 'a.exp')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        x2, _, p2 = eprload(tmp_path / 'a.d01')              # with its .exp: no warning
    assert isinstance(x2, list) and p2


# ---------------------------------------------------------------------------
# R5-10  multi-dimensional .eco / .d00
# ---------------------------------------------------------------------------

def test_eprload_eco_2d_first_index_fastest(tmp_path):
    """EasySpin eprload_qeseETH.m: Data = reshape(Data,Dims), column-major, so
    value number k (0-based) is element (k % nx, k // nx).  Old code used
    row-major order: element (k // ny, k % ny)."""
    nx, ny = 3, 4
    f = tmp_path / 'm.eco'
    f.write_text(f'{nx} {ny} 0\n' + '\n'.join(str(k) for k in range(nx * ny)) + '\n')
    with pytest.warns(UserWarning, match='has not been checked against a real'):
        x, y, _ = eprload(f)
    assert y.shape == (nx, ny)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    np.testing.assert_array_equal(y, i + nx * j)

    fc = tmp_path / 'c.eco'                                   # complex: re, im pairs
    fc.write_text(f'{nx} {ny} 1\n' + '\n'.join(f'{k} {-k}' for k in range(nx * ny)) + '\n')
    with pytest.warns(UserWarning, match='first index running fastest'):
        _, yc, _ = eprload(fc)
    np.testing.assert_array_equal(yc, (i + nx * j) * (1 - 1j))


def test_eprload_d00_2d_first_index_fastest(tmp_path):
    """EasySpin eprload_d00WISETH.m: three int16 sizes, then (re, im) doubles,
    Data = reshape(Data,Dims)."""
    nx, ny = 3, 4
    k = np.arange(nx * ny, dtype=float)
    f = tmp_path / 'm.d00'
    with open(f, 'wb') as fh:
        fh.write(struct.pack('<3h', nx, ny, 1))
        fh.write(np.column_stack([k, -k]).astype('<f8').tobytes())
    with pytest.warns(UserWarning, match='has not been checked against a real'):
        _, y, _ = eprload(f)
    assert y.shape == (nx, ny, 1)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    np.testing.assert_array_equal(y[:, :, 0], (i + nx * j) * (1 - 1j))


@needs_eprfiles
@pytest.mark.parametrize('name', ['strong1.eco', 'strong1esp.eco', '03060101.d00'])
def test_eprload_eco_d00_1d_files_unchanged_and_silent(name):
    """One-dimensional files: no order question, no warning, values in file order."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _, y, _ = eprload(EPR_DIR / name)
    y = np.asarray(y)
    assert sum(d > 1 for d in y.shape) == 1
    if name.endswith('.eco'):
        first = [float(v) for v in (EPR_DIR / name).read_text().split()[3:8]]
        np.testing.assert_allclose(y.ravel()[:5], first)
    else:
        raw = np.fromfile(EPR_DIR / name, dtype='<f8', offset=6)
        np.testing.assert_array_equal(y.ravel(), raw[0::2] + 1j * raw[1::2])


# ---------------------------------------------------------------------------
# R6-5  behavior no test pinned (surviving mutants)
# ---------------------------------------------------------------------------

@needs_eprfiles
@pytest.mark.parametrize('name', ['calib_10dB_RT_9370-9440mT_lin_1G.DSC', '99090211.dsc'])
def test_eprload_scaling_c_bes3t_divides_by_milliseconds(name):
    """scaling='c' divides by the conversion time in ms; BES3T stores SPTP in s.
    Mutant: dropping the factor 1000."""
    path = EPR_DIR / name
    sptp_s = float(re.search(r'^SPTP\s+(\S+)', path.read_text(errors='ignore'), re.M).group(1))
    _, y, _ = eprload(path)
    _, yc, _ = eprload(path, scaling='c')
    y, yc = np.asarray(y), np.asarray(yc)
    assert np.abs(y).max() > 0
    np.testing.assert_allclose(yc * (sptp_s * 1000.0), y, rtol=1e-12)


def test_chili_axial_diff_is_perp_par():
    """Sys.Diff = [Dperp, Dpar] means [Dperp, Dperp, Dpar] (EasySpin: [Dxy Dzz]).
    Mutant: [Dperp, Dpar, Dpar]."""
    exp = Experiment(mwFreq=9.5, Range=[330, 350], nPoints=512)
    k = dict(S=0.5, g=[2.009, 2.006, 2.002], Nucs='14N', A=[20, 20, 95], lw=[0.1, 0.0])

    def spc(diff):
        return np.asarray(chili(SpinSystem(**k, Diff=diff), exp)[1])

    y2 = spc([1e8, 1e9])
    y_right = spc([1e8, 1e8, 1e9])
    y_wrong = spc([1e8, 1e9, 1e9])
    assert np.linalg.norm(y2 - y_right) <= 1e-12 * np.linalg.norm(y_right)
    assert np.linalg.norm(y2 - y_wrong) > 0.1 * np.linalg.norm(y_wrong)     # 0.86


def test_stochtraj_axial_diff_is_perp_par():
    """Free axial diffusion, Diff = [Dperp, Dpar]: the body z axis reorients by
    rotations about x and y only, so its P2 autocorrelation decays as
    exp(-6 Dperp t), whatever Dpar is.  Mutant [Dperp, Dpar, Dpar]: 2.8e9 /s
    in place of 6e8 /s."""
    from torchspin.stochtraj_diffusion import DiffusionPar, stochtraj_diffusion

    def run(diff):
        return stochtraj_diffusion(np.array(diff, dtype=float),
                                   DiffusionPar(dt=2e-11, nSteps=60, nTraj=4000, seed=1))

    t, R, _ = run([1e8, 1e9])
    assert R.shape == (3, 3, 60, 4000)
    np.testing.assert_array_equal(R, run([1e8, 1e8, 1e9])[1])
    z = R[:, 2, :, :]                                        # body z axis in the lab frame
    c = np.einsum('itn,in->tn', z, z[:, 0, :])
    p2 = (1.5 * c ** 2 - 0.5).mean(axis=1)
    rate = -np.polyfit(t[:40], np.log(p2[:40]), 1)[0]
    assert rate == pytest.approx(6 * 1e8, rel=0.08)          # 6.04e8


def test_hybrid_equivalent_nuclei_with_temperature_keeps_intensity():
    """Hybrid method, 63Cu (matrix) + two equivalent 14N (perturbation): the
    integrated intensity equals that of the full matrix calculation, with and
    without Exp.Temperature.  Mutant: the high-temperature population divisor
    counts the equivalent nuclei once, (2I+1) in place of (2I+1)^n."""
    def integral(method, T, n):
        sys = SpinSystem(S=0.5, g=[2.05, 2.05, 2.25], Nucs=['63Cu', '14N'], n=[1, n],
                         A=[[50, 50, 520], [20, 20, 30]], lw=[1.5, 0.0])
        exp = Experiment(mwFreq=9.5, Range=[240, 380], Harmonic=0, nPoints=2048, Temperature=T)
        return float(np.asarray(pepper(sys, exp, Options(Method=method))[1]).sum())

    for n in (1, 2):
        for T in (None, 5.0):
            ratio = integral('hybrid', T, n) / integral('matrix', T, n)
            assert ratio == pytest.approx(1.0, abs=0.015), (n, T, ratio)     # 0.994


def _spin_matrices(L):
    m = np.arange(L, -L - 1, -1.0)                           # index 0 <-> M = +L
    Jp = np.zeros((2 * L + 1, 2 * L + 1))
    for i in range(1, 2 * L + 1):
        Jp[i - 1, i] = math.sqrt(L * (L + 1) - m[i] * (m[i] + 1))
    return (Jp + Jp.T) / 2, (Jp - Jp.T) / 2j, np.diag(m)


def _wigner_D(L, a, b, c):
    """D^L_{MK}(a, b, c) = <L M| exp(-i a Jz) exp(-i b Jy) exp(-i c Jz) |L K>."""
    _, Jy, Jz = _spin_matrices(L)
    return expm(-1j * a * Jz) @ expm(-1j * b * Jy) @ expm(-1j * c * Jz)


@pytest.mark.parametrize('R', [[1.0, 1.0, 3.0], [1.0, 2.0, 3.0]])
@pytest.mark.parametrize('pot', [
    [(2, 0, 0, 1.2)],
    [(2, 0, 0, 1.2), (2, 0, 2, 0.5)],
    [(2, 0, 0, 1.2), (2, 0, 1, 0.5)],                        # K - M odd
    [(2, 0, 0, 1.2), (2, 1, 0, 0.4)],                        # K - M odd
    [(2, 0, 0, 1.2), (2, 0, 1, 0.5), (4, 0, 2, -0.3), (2, 1, 2, 0.25), (1, 0, 1, 0.2)],
])
def test_chili_xlmk_against_wigner_functions(pot, R):
    """chili_xlmk returns the expansion X^L_MK of the potential-dependent term
    of the symmetrized diffusion operator,

        f(Omega) = sum_i R_i [ (d_i u)^2 / 4 - (d_i^2 u) / 2 ],
        u = U/kT = -sum lambda^L_MK D^L_MK(Omega)   (real),

    with d_i the rotations about the body axes, which act on the K index:
    d_i D^L = D^L (-i J_i).  Both sides are evaluated at a few orientations
    with Wigner matrices built here from spin matrices; nothing of chili's
    3j-symbol algebra is used.  Mutant: dropping (-1)^(K-M) in X (changes the
    terms with odd K - M)."""
    from torchspin.chili_sle import chili_xlmk

    lam = {}
    for L, M, K, val in pot:
        lam[(L, M, K)] = val
        if M != 0 or K != 0:                                 # the term that makes u real
            lam[(L, -M, -K)] = np.conj(val) * (-1.0) ** (K - M)
    X = chili_xlmk({'L': np.array([q[0] for q in pot]), 'M': np.array([q[1] for q in pot]),
                    'K': np.array([q[2] for q in pot]), 'lambda': np.array([q[3] for q in pot])},
                   np.array(R))
    rng = np.random.default_rng(0)
    for _ in range(4):
        om = rng.uniform(0, 2 * np.pi, 3)
        u, du, d2u = 0.0, [0.0] * 3, [0.0] * 3
        for (L, M, K), val in lam.items():
            D = _wigner_D(L, *om)
            J = _spin_matrices(L)
            u = u - val * D[L - M, L - K]
            for i in range(3):
                du[i] = du[i] - val * (D @ (-1j * J[i]))[L - M, L - K]
                d2u[i] = d2u[i] - val * (D @ (-J[i] @ J[i]))[L - M, L - K]
        assert abs(np.imag(u)) < 1e-12
        f_true = sum(R[i] * (du[i] ** 2 / 4 - d2u[i] / 2) for i in range(3))
        f_code = 0.0
        for L in range(len(X)):
            D = _wigner_D(L, *om)
            for M in range(-L, L + 1):
                for K in range(-L, L + 1):
                    f_code = f_code + X[L][M + L, K + L] * D[L - M, L - K]
        assert abs(f_code - f_true) < 1e-11, (om, f_code, f_true)

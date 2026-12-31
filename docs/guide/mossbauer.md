# Mössbauer spectra

`mossbauer` simulates <sup>57</sup>Fe spectra from the spin system you already use for EPR. The iron nucleus
gets a few extra values: isomer shift, quadrupole splitting and line width.

```python
from torchspin import SpinSystem, mossbauer, MossbauerExperiment, kg2mhz

sys = SpinSystem(
    S=2.5, g=2.0, D=[30e3, 3e3],      # MHz
    Nucs='57Fe', A=kg2mhz(-210.0),    # A/(g_n beta_n) = -210 kG
    IsomerShift=0.45,                 # mm/s
    QuadSplit=0.6, EFGeta=0.2,        # mm/s; full splitting with the sign of Vzz
    lwMoss=[0, 0.3],                  # mm/s FWHM, [Gaussian, Lorentzian]
)
exp = MossbauerExperiment(Range=[-10, 10], nPoints=512, Field=50.0, Temperature=4.2)   # mT, K
v, absorption = mossbauer(sys, exp)
```

The result is absorption, so it points up. Fit it to `1 - transmission`.

## Choices

| Setting | Values |
|---|---|
| `Mode` | `'perpendicular'`, `'parallel'` (gamma rays along the field), `'difference'` |
| `Relaxation` | `'slow'`, `'fast'`, or a rate in 1/s |
| `PhononRate` | relaxation that depends on the electron levels, 1/s for a gap of 1 cm-1 |
| `MossbauerOptions.Method` | `'auto'` (use this); `'full'` and `'decoupled'` for comparison |

A diamagnetic site
has `S=0`. For a mixture, pass a list of spin systems with their `weight`.

## Fit EPR and Mössbauer together

Write one function that returns all spectra. Built from tensors, it gives `esfit` exact derivatives.

```python
import torch
from torchspin import pepper, esfit

def spectra(p):
    p = torch.as_tensor(p, dtype=torch.float64)
    sys = SpinSystem(S=0.5, g=p[None, :3], Nucs='57Fe', A=p[None, 3:6], lw=[1.0, 0.0],
                     IsomerShift=p[6:7], QuadSplit=p[7:8], lwMoss=[0, 0.3])
    return [pepper(sys, epr)[1], mossbauer(sys, weak_field)[1], mossbauer(sys, strong_field)[1]]

result = esfit([epr_data, weak_data, strong_data], spectra, start, vary=ranges)
```

## Several fields and temperatures, coupled pairs

Pass a list of experiments. Those in the same field share the expensive step.

```python
from torchspin import MossbauerOptions, doppler_shift

cm = 29979.2458                                   # MHz per cm-1
pair = SpinSystem(S=[2.5, 2.5], g=[2.0, 2.0], ee=60 * cm, Nucs='57Fe,57Fe',      # +J S1.S2
                  A=[[-29, -29, -29, 0, 0, 0], [0, 0, 0, -29, -29, -29]],
                  IsomerShift=[0.46, 0.51], QuadSplit=[1.2, 1.8], lwMoss=[0, 0.3])
exps = [MossbauerExperiment(Range=[-10, 10], Field=B, Temperature=T, Shift=doppler_shift(T, 200.0))
        for B in (50.0, 7000.0) for T in (4.2, 50.0, 150.0)]
velocities, spectra = mossbauer(pair, exps, MossbauerOptions(GridSize=24))
```

Return `spectra` from the fit function and give `esfit` the measured spectra in the same order. The isomer
shift changes with temperature: use `doppler_shift`, or fit one `Shift` per temperature. Fit coupled pairs
with `GridSize` 12 first, then continue from the result with 24 or more.

## Relaxation between slow and fast

*Experimental: compared with other calculations, not yet with measured warm spectra.*

Give `Relaxation` a number: the rate (1/s) at which the electrons return to thermal equilibrium. It shapes the
spectrum between about 1e6 and 1e10. Fit its logarithm, one value per temperature, together with spectra at low
temperature, because the rate, the line width and `A` can replace each other.

```python
exp = MossbauerExperiment(Range=[-10, 10], Field=50.0, Temperature=60.0, Relaxation=10**log_rate)
```

This costs more than `'slow'` or `'fast'`; use those where they apply.

One rate for all electron levels is a rough description. `PhononRate` computes the rate between every pair of
levels from their distance, the temperature and the spin operators, so one constant serves all fields and
temperatures:

```python
exps = [MossbauerExperiment(Range=[-10, 10], Field=B, Temperature=T, PhononRate=10**log_constant)
        for B, T in [(50.0, 4.2), (50.0, 60.0), (7000.0, 30.0)]]
```

It covers emission and absorption of one phonon with the same coupling in all directions, not Raman processes or
spin-spin relaxation; add a `Relaxation` rate for those. Other magnetic nuclei are left out. The cost grows quickly with
the number of populated levels and with `GridSize`: iron(III) at 60 K takes about 2 s with `GridSize=12`, 8 s with 24 and a minute
with the default 64. Start fits with 12. Second derivatives are not available with `PhononRate`.

What is not simulated: see [Known limitations](../known_limitations.md).

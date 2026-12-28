# Fitting spectra

[`esfit`](../api/esfit.rst) adjusts simulation parameters until the simulated
spectrum matches your data, by least squares.  Give it the data, a model (a
torchspin simulator or any function), start values and how far each
parameter may move.

## Fit a simulator directly

Pass the simulator and a dictionary of start objects.  Here the Lorentzian
line width of a solution spectrum is fitted; `vary` gives the allowed change
of each field in the field's own shape (`lw = [Gaussian, Lorentzian]`, and
`0` fixes the Gaussian part):

```pycon
>>> from torchspin import SpinSystem, Experiment, garlic, esfit, FitOptions
>>> exp = Experiment(mwFreq=9.5, Range=[335, 343], nPoints=256)
>>> _, data = garlic(SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.5]), exp)
>>> p0 = {'Sys': SpinSystem(S=0.5, g=2.003, lw=[0.0, 0.4]), 'Exp': exp}
>>> res = esfit(data, garlic, p0, vary={'Sys': {'lw': [0.0, 0.3]}},
...             options=FitOptions(method='levmar'))
>>> res.pnames, round(float(res.pfit[0]), 2)
(['Sys.lw[1]'], 0.5)
```

The result, a [`FitResult`](../api/esfit.rst), holds the fitted parameters
(`pfit`, `pnames`), the fitted curve (`fit`), `residuals`, `rmsd`, and the
uncertainties `pstd`, `ci95`, `cov` and `corr`.

`print(res)` (or `res.report()`) shows the parameters with units, errors and
95 % intervals, and notes on what limits the result: parameters at a bound,
strong correlations, correlated residuals, other minima.

## From a Bruker file to g and A

`load_cw` reads a CW field sweep (`.DSC`/`.DTA`, `.par`/`.spc`) in torchspin's
units and builds the matching `Experiment`; `print(d)` shows what the file
says and what had to be assumed.

```python
from torchspin import SpinSystem, FitOptions, esfit, load_cw, pepper

d = load_cw('cu.DSC', Range=[260, 360], average=3)   # mT; mean of every 3 points
print(d)

start = SpinSystem(S=0.5, g=[2.05, 2.05, 2.20], Nucs='63Cu', A=[50, 50, 560], lwpp=[2.0, 0.0])
vary = {'Sys': {'g': [0.03, 0, 0.05], 'A': [40, 0, 80], 'lwpp': [1.5, 0]}}
res = esfit(d.y, pepper, {'Sys': start, 'Exp': d.exp}, vary=vary,
            options=FitOptions(baseline=1, tie={'Sys.g[0,1]': 'Sys.g[0,0]', 'Sys.A[0,1]': 'Sys.A[0,0]'}))
print(res)
```

- Temperature: many files record none. Give it (`Temperature=5`) for spins
  above 1/2 at low temperature.
- Modulation: if its amplitude is not small against the line width, load with
  `modulation=True`, so the simulation includes it.
- Start values matter more than the method: compare a simulation of `start`
  with the data first, or use `FitOptions(n_starts=8)`.

## Fit your own model

Any function of a parameter vector works.  The amplitude never needs to be a
parameter: the model is scaled to the data by least squares
(`FitOptions.autoscale='lsq'`), and a polynomial baseline can be added
(`baseline=0` constant, `1` linear, ...).

```pycon
>>> import numpy as np
>>> x = np.linspace(-5, 5, 201)
>>> def model(p):
...     return np.exp(-0.5 * ((x - p[0]) / p[1]) ** 2)
>>> data = 3.0 * model([0.5, 1.2])
>>> res = esfit(data, model, p0=[0.0, 1.0], vary=[2.0, 0.5],
...             options=FitOptions(method='levmar'))
>>> np.round(res.pfit, 3).tolist(), round(res.scale, 3)
([0.5, 1.2], 3.0)
```

Instead of `vary` you can give explicit bounds `lb`, `ub`; `lb == ub` fixes a
parameter.

## Choosing a method

| `FitOptions(method=...)` | Kind | Use when |
|---|---|---|
| `'auto'` (default) | local | `'lm'` with exact derivatives for `pepper` and `chili` fits of a spin system (`p0={'Sys': ..., 'Exp': ...}`), `'simplex'` otherwise |
| `'lm'` | local, Levenberg–Marquardt with active bounds | smooth models; exact derivatives where available, finite differences otherwise |
| `'simplex'` | local, derivative-free (Nelder–Mead) | models that are not smooth in their parameters |
| `'levmar'` | local, Levenberg–Marquardt | smooth models, fast convergence near the minimum |
| `'trf'` | local, trust-region least squares (SciPy) | bounded problems, many data points |
| `'lbfgsb'`, `'powell'` | local | alternatives when the above stall |
| `'global'` | particle swarm, then simplex polish | rugged loss landscapes, poor start values (derivative spectra) |
| `'swarm'`, `'genetic'`, `'montecarlo'`, `'grid'` | global | exploring the parameter space |

Derivative (field-modulated) spectra have many local minima.
`FitOptions(target='int')` (or `'auto'`, which picks `'int'` for
derivative-like data) compares the integrated residuals, which smooths the
landscape and helps a poor start converge.  It also weights the noise as a
random walk, so its parameters scatter more than those of the default
`target='fcn'` (the maximum-likelihood fit for white noise, and EasySpin's
default).  For the final parameters and uncertainties, finish with `'fcn'`
started from the `'int'` result.  The tutorials
[real-world fitting](../tutorials/05_fitting_real_world.ipynb) and
[blue copper](../tutorials/06_blue_copper_fitting.ipynb) compare the methods
on hard cases.

**Metal centers with ligand nuclei** (for example Cu(II) with 14N) need a finer powder grid than the
default: use about `Options(GridSize=[61, 4])`, or `'adaptive'`.  On a coarse grid the simulated spectrum
changes in small steps with the parameters, and a fit can stop above the noise level.  In a synthetic
Cu(II) + 14N example with noise 0.010, the fit ended at RMSD 0.010 with 61 knots and at 0.015 with 31.
Compare the final RMSD with the noise in your data.  Versions before 1.1.0 also lost
transitions of such systems on every grid, so refit older results.  See
[known limitations](../known_limitations.md) (matrix method, spectra with several nuclei).

## Uncertainties

After a successful fit, esfit takes the Jacobian of the (target-transformed)
residuals with respect to the varied parameters (exact where the model has
exact derivatives, central differences otherwise) and computes the HC1 sandwich covariance,
`(J'J)^-1 J' diag(r^2) J (J'J)^-1 · n_data / (n_data - n_active)`, with `r`
the residuals before the target transformation `T`.  For `'int'` and
`'diff'` the middle term is `J' T diag(r^2) T' J`, which accounts for the
correlation the transformation gives the noise.
`pstd` are the square roots of its diagonal, `ci95` is `pfit ± 1.96 pstd`,
and `corr` shows which parameters trade off against each other.  A parameter
that does not change the residuals gets `nan` and a warning.  So does a
parameter that ends on a bound: the curvature does not define an error bar
there, so it is held fixed in the covariance of the others.  The probes stay
inside the bounds (one-sided differences at a bound), so a model is never
evaluated at a value it may reject.
`FitOptions(compute_uncertainties=False)` skips this (it costs up to
2 × n_active extra simulations).

Noise in EPR spectra is usually correlated between neighboring points
(filtering, oversampling, baseline drift), so a spectrum holds less
information than its number of points suggests.  esfit estimates the number of
independent points, `FitResult.n_eff`, from the residuals and multiplies the
covariance by `n_data / n_eff`.  A small `n_eff` can also mean that the model
does not describe the data: look at the residuals.
`FitOptions(correlated_noise=False)` treats all points as independent.

For a closer look at one parameter use `profile_likelihood` (pass
`n_eff=result.n_eff`; the interval can be asymmetric) or
`residual_bootstrap`.
Both work for `target='int'`/`'diff'` and for global fits (pass the same
list of data blocks and the same `FitOptions`).

## Several data sets, several minima, saved fits

- **Global fit:** pass `data` as a list of arrays and return a list of the same
  shapes from the model.  Every block gets its own scale and baseline;
  `FitOptions.weights` weights them.
- **Other minima:** `FitOptions(n_starts=8, seed=0)` repeats the fit from points
  spread over the bounds and lists the other minima in `FitResult.alternatives`.
- **Mixtures:** `p0 = {'Sys': [sys_a, sys_b], 'Exp': exp}` with
  `vary = {'Sys': [{'g': 0.01}, {'weight': 0.5}]}`; keep one weight fixed.
- **Tied parameters:** `FitOptions(tie={'Sys.g[1]': 'Sys.g[0]'})` keeps g axial;
  `{'Sys[1].lwpp': 'Sys[0].lwpp'}` gives two components one line width;
  `{'p2': ('p0', 1.5)}` keeps a ratio.  The number of free parameters, the
  fit time and the uncertainties all follow.
- **Powder grid:** with `p0['Opt'] = Options(GridSize='adaptive')` esfit chooses
  a grid that resolves the spectrum, keeps it during the fit and checks it at
  the result.  In your own model use a fixed grid; `adaptive_grid_size(sys, exp)`
  finds one.
- **Your own model:** if it computes with torch operations (or calls `pepper`)
  and returns a tensor, esfit uses exact derivatives for it as well.
- **Quantities that span decades:** `FitOptions(transforms={'Sys.tcorr': 'log'})`.
- **Save and resume:** `result.save('fit.json')`, `FitResult.load('fit.json')`,
  `esfit(..., resume=result)`; `reduce_bounds(result)` narrows the bounds.

## Budgets and stopping

- `max_iter` bounds the work.  For `'trf'` it is SciPy's `max_nfev`, the
  number of step evaluations; the finite-difference Jacobian probes (about
  one per varied parameter per iteration) do not count against it but do
  count in `FitResult.n_evaluations`.  An exhausted budget returns
  `success=False`.
- `max_time` (seconds), `stop_when`, or interrupting the kernel stop the fit
  and return the best parameters so far, with `interrupted=True`.
- `progress='text'` prints progress; `n_workers='auto'` runs population-based
  methods in parallel processes.

## Before you fit

- The model must be smooth in its parameters, for exact derivatives and for the
  finite differences used elsewhere: in a custom model that wraps garlic, pass
  `Options(AccumMethod='linear')`.
- With `autoscale='lsq'` the scale cannot be negative, so the model must have
  the sign of the data.
- More in [Pitfalls](../pitfalls.md).  For an interactive panel with sliders,
  see the [fit GUI tutorial](../tutorials/09_fit_gui.ipynb).

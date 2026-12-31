# torchspin

**Simulate and fit EPR/ESR spectra in Python — differentiable, GPU-capable, and validated against [EasySpin](https://easyspin.org).**

[![PyPI](https://img.shields.io/pypi/v/torchspin)](https://pypi.org/project/torchspin/)
[![Python](https://img.shields.io/pypi/pyversions/torchspin)](https://pypi.org/project/torchspin/)
[![Tests](https://github.com/follmerlab/torchspin/actions/workflows/python-tests.yml/badge.svg)](https://github.com/follmerlab/torchspin/actions/workflows/python-tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)

torchspin reimplements the core physics engine of EasySpin (MATLAB) in
Python/PyTorch. You get the simulators you already know — `pepper`, `garlic`,
`chili`, `salt`, `saffron`, `curry`, `cardamom`, `esfit` — with the same units
and conventions, plus three things MATLAB cannot give you:

- **Gradients.** Spectra are differentiable end to end, so you can fit with
  gradient descent, propagate uncertainty, or put a simulator inside a neural
  network.
- **A Python workflow.** NumPy and torch tensors in and out, no license server,
  installable with `pip`.
- **Optional GPU.** `Options(device='cuda')` for batched and gradient-based
  work.

torchspin is a reimplementation, not a drop-in replacement for every EasySpin
feature. Before relying on it for published results, read
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — it states per simulator what is
validated against MATLAB and what is not.

---

## Installation

```bash
pip install torchspin                 # core
pip install "torchspin[plot]"         # + matplotlib for the plotting helpers
pip install "torchspin[gui]"          # + the interactive fitting panel (torchspin.fitgui)
pip install "torchspin[notebooks]"    # + Jupyter and everything the tutorials need
```

torchspin cannot choose the PyTorch build for you. Install the build you want first, and torchspin keeps
it:

```bash
# CPU only (on Linux this avoids several GB of CUDA packages)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torchspin

# NVIDIA GPU on Windows, or a specific CUDA version on Linux (pick the cuXXX for your driver)
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install torchspin

# uv
uv pip install torchspin --torch-backend=cpu      # or auto, or cu130
```

On Linux, plain `pip install torchspin` already installs a CUDA build of PyTorch. On macOS torchspin runs
on the CPU (MPS lacks float64). Intel Macs are not supported, because the last PyTorch for them is 2.2.
Requires Python 3.10+, PyTorch 2.3+, NumPy 1.23+, SciPy 1.10+. Run the pip commands in a virtual environment
you have created and activated (`python -m venv .venv`). `uv pip` needs one made with `uv venv`.

**[docs/installation.md](docs/installation.md)** covers the details: per-platform notes, keeping an
existing PyTorch, uv projects, the extras, and what package metadata can and cannot enforce.

---

## Documentation

**https://follmerlab.github.io/torchspin/** has a user guide, the tutorials
below, and an API reference for every public function and class with the
parameters it accepts. Its sources are in [docs/](docs/index.md); CI builds it
on every change and publishes it from `main`. To build it locally:

```bash
pip install -e ".[docs]"
make -C docs html          # then open docs/_build/html/index.html
```

---

## Tutorials

Start with `01_torchspin_quickstart.ipynb`, then branch to autograd or fitting
depending on what you need. Full index: [docs/index.md](docs/index.md).

| Notebook | What it covers |
|---|---|
| `01_torchspin_quickstart` | Core API: spin systems, Hamiltonians, powder and solution spectra |
| `02_gpu_and_autograd` | GPU execution and differentiable spectra |
| `03_spectral_fitting` | Parameter recovery with `esfit` |
| `04_benchmarks` | Timings against MATLAB/EasySpin |
| `05_fitting_real_world` | Bad starting guesses, loss landscapes, global vs local search |
| `06_blue_copper_fitting` | End-to-end Cu(II) case study |
| `07_easyspin_parity` | Overlays against stored EasySpin references |
| `08_pepper_playground` | Simulate, add noise, fit with every `esfit` method |
| `09_fit_gui` | Interactive fitting panel: sliders, live fit, RMSD trace |

They live in `examples/notebooks/`, with scripted equivalents of EasySpin's
example collection in `examples/{solidstate,liquids,slowmotion,endor,fitting,magnetometry}`.

---

## Quick start

### CW powder spectrum (`pepper`)

```python
from torchspin import SpinSystem, Experiment, Options, pepper

sys = SpinSystem(
    S=[0.5],
    g=[[2.009, 2.006, 2.002]],
    Nucs=['14N'],
    A=[[10.0, 10.0, 95.0]],   # MHz
    lw=[1.0, 0.0],            # Gaussian FWHM (mT)
)
exp = Experiment(mwFreq=9.5, Range=[330, 350], nPoints=1024, Harmonic=1)
B, spec = pepper(sys, exp, Options(GridSize=50))
```

### Mössbauer (`mossbauer`), alone or together with EPR

```python
from torchspin import SpinSystem, MossbauerExperiment, kg2mhz, mossbauer

sys = SpinSystem(S=2.5, g=2.0, D=[30e3, 3e3], Nucs='57Fe', A=kg2mhz(-210.0),
                 IsomerShift=0.45, QuadSplit=0.6, lwMoss=[0, 0.3])          # mm/s
v, absorption = mossbauer(sys, MossbauerExperiment(Range=[-10, 10], Field=50.0, Temperature=4.2))
```

See the [Mössbauer guide](docs/guide/mossbauer.md) for joint fits.

### Solution EPR (`garlic`)

```python
from torchspin import SpinSystem, Experiment, garlic

sys = SpinSystem(S=[0.5], g=2.003, Nucs='1H', A=10.0, lw=[0.2, 0.0])
exp = Experiment(mwFreq=9.5, Range=[336, 342], nPoints=512, Harmonic=1)
B, spec = garlic(sys, exp)
```

### Fitting (`esfit`)

Load a Bruker CW file, give a start and how far each parameter may move, and fit:

```python
from torchspin import SpinSystem, esfit, load_cw, pepper

d = load_cw('sample.DSC')          # field in mT, frequency in GHz, matching Experiment in d.exp
start = SpinSystem(S=0.5, g=[2.00, 2.10, 2.20], lwpp=[1.0, 0.0])

result = esfit(d.y, pepper, {'Sys': start, 'Exp': d.exp},
               vary={'Sys': {'g': [0.02, 0.02, 0.02], 'lwpp': [0.8, 0]}})
print(result)                      # values, errors, 95 % intervals and notes on the fit
```

By default (`method='auto'`), `pepper` and `chili` fits of a spin system use Levenberg–Marquardt with exact
derivatives, and other models use the simplex. From a poor start, search first with
`FitOptions(method='global', progress='text')`. Any function that returns a spectrum can be the model; see the
[fitting guide](docs/guide/fitting.md).

`progress='text'` prints RMSD, evaluation count and ETA as it runs, and
interrupting the kernel returns the best fit so far.

With `FitOptions(n_workers='auto')`, model evaluations run in parallel worker
processes: each generation of the population methods (swarm, genetic, grid,
montecarlo, global), and the finite-difference probes of each levmar, trf and
lbfgsb Jacobian (1.5–3× faster for a 4-parameter pepper fit). This is off by default. Each worker is a separate Python process with its own torch
(about 0.3–0.5 GB), so `'auto'` uses the cores you were allocated, at most 32, and
no more workers than fit in half the free memory. A script that uses it needs the
usual `if __name__ == '__main__':` guard around the code that runs the fit.

### Interactive fitting panel (`torchspin.fitgui`)

In JupyterLab (`pip install "torchspin[gui]"`), the same kind of fit runs in a panel
with parameter sliders, fix boxes, method controls, Start/Stop and a live plot of the
fit, residual and RMSD:

```python
%matplotlib widget
import numpy as np
from torchspin import SpinSystem, Experiment, Options, pepper
from torchspin.esfit import FitOptions
from torchspin.fitgui import FitSession, FitPanel

exp = Experiment(mwFreq=9.5, Range=[330, 350], nPoints=1024, Harmonic=1)

def model(p):  # p = [gx, gy, gz, Az (MHz), lwpp (mT)]
    sys = SpinSystem(S=[0.5], g=p[:3], Nucs='14N', A=[[18, 18, p[3]]], lwpp=[p[4], 0])
    return pepper(sys, exp, Options(GridSize=[31, 4], Verbosity=0))[1].numpy()

B = np.linspace(330, 350, 1024)
data = model([2.0085, 2.0060, 2.0025, 92.0, 0.35])          # or your measured spectrum
data = data + 0.02 * np.abs(data).max() * np.random.default_rng(1).standard_normal(data.size)

session = FitSession(data, model, p0=[2.011, 2.0085, 2.005, 101.0, 0.5],
                     vary=[0.004, 0.004, 0.004, 15.0, 0.25],
                     names=['gx', 'gy', 'gz', 'Az', 'lwpp'],
                     options=FitOptions(method='global', max_iter=100))
FitPanel(session, x=B, xlabel='B (mT)').show()
```

Press **Start** to fit; **Stop** returns the best fit so far, and `session.result`
holds the result afterwards. The panel's `n_workers` box accepts `auto` for parallel
population fits. The full walkthrough is
[`examples/notebooks/09_fit_gui.ipynb`](examples/notebooks/09_fit_gui.ipynb).

### Differentiable spectrum

```python
import torch
from torchspin import differentiable_spectrum

g = torch.tensor([2.0, 2.1, 2.2], dtype=torch.float64, requires_grad=True)
B, spec = differentiable_spectrum(g, mwFreq_GHz=9.5, B_range=(300, 380),
                                  nPoints=512, lw_mT=1.0)
loss = ((spec - target_spec) ** 2).sum()
loss.backward()
print('dL/dg:', g.grad)
```

---

## Units and conventions

These match EasySpin, so parameters transfer directly:

| | |
|---|---|
| Energy | MHz |
| Magnetic field | mT |
| Euler angles | radians, z-y'-z'' **passive** rotation |
| Basis ordering | m = S, S−1, …, −S (descending) |
| Default dtype | `torch.complex128` |

---

## What's included

| Category | Modules |
|----------|---------|
| CW EPR | `pepper` (powder; `matrix`, `perturb` and `hybrid` resonance solvers, `grid_convergence` to check `GridSize`), `garlic` (solution), `chili` (slow-motion), `salt` (ENDOR) |
| Mössbauer | `mossbauer` (<sup>57</sup>Fe powder spectra from the same spin system; coupled spins in strong fields and finite relaxation rates are experimental) |
| Pulse EPR | `saffron` (ESEEM/HYSCORE), `spidyan` (arbitrary sequences), `saffron_thyme` (real pulses) |
| Trajectory | `cardamom` (MD/diffusion/jump), `mdload`, `mdhmm` |
| Magnetometry | `curry` (susceptibility, magnetization) |
| Fitting | `esfit` — 11 methods (Levenberg–Marquardt with exact derivatives or finite differences, simplex, L-BFGS-B, Powell, trust-region reflective, grid, Monte Carlo, genetic, swarm, and `global` = swarm + simplex polish); `torchspin.fitgui` interactive panel |
| Autograd | `differentiable_spectrum`; `pepper`, `garlic`, `chili`, `salt`, `saffron` and `curry` are differentiable |
| Machine learning | `torchspin.ml` — parameter packing, batched simulation, datasets, differentiable losses |
| Data I/O | `load_cw` (Bruker CW file to data and `Experiment`), `eprload` (14 vendor formats), `save_easyspin`/`load_easyspin` (`.mat`), `eprsave` (BES3T), `orca2torchspin` |
| Batch / GPU | `batch_pepper`, `batch_simulate`; `Options(device='cuda')` |

---

## Accuracy and performance

Every simulator with an EasySpin counterpart is checked against stored MATLAB
reference output on every push and pull request to main (the full-suite CI job).
`pepper` and `garlic` agree at cosine ≥ 0.999 (most 0.9999–1.0000); `salt` at
≥ 0.999, or > 0.99 with orientation selection; `curry` within 0.5–1 % of the
maximum; absolute intensities are matched where EasySpin defines them. The pulse-EPR routes
(`saffron`, `saffron_thyme`, `spidyan`) are held to a stricter metric — the
relative L2 error on the raw *and* the mean-centered signal, 1e-16..1e-7 —
because a cosine is scale-invariant and dominated by a pulse-EPR trace's DC
offset.
`chili` and the stochastic `cardamom` have documented caveats. Where EasySpin
and an objective check (a closed form, a converged grid, a rotation invariance)
disagree, torchspin follows the objective check: strain widths in tilted frames
are rotation covariant (0.9.33), and projected `pepper`/`salt` spectra use
centered bins instead of EasySpin's half-bin offset (0.9.35), and `pepper` keeps transitions of systems with
several nuclei that EasySpin's selection drops (1.1.0). The EasySpin
comparisons those changes move are kept as strict expected failures with
their measured numbers. Details per simulator, with the evidence:
[physics and validation](https://follmerlab.github.io/torchspin/physics_validation.html)
and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

On speed, version 1.1.0 adds compiled kernels for the main steps of `pepper`. Before and after them, on an
8-core laptop: nitroxide powder 67 → 23 ms, Cu(II) powder 61 → 18 ms, nitroxide gradient 130 → 35 ms, a
Levenberg–Marquardt fit 522 → 230 ms.

The last audited comparison with EasySpin is older (nine workloads, torchspin 0.2.2) and does not include
these changes. There torchspin beat EasySpin on six — most strongly on
slow-motion `chili` (7.3×) and trajectory `cardamom` (2.0×) — and was slower on
three, including matrix-method Cu(II) powders (0.34×). The GPU path pays off
for batched and gradient-based work, not for single simulations. Numbers,
replicates and a per-workload device audit:
[BENCHMARK_VERIFICATION.md](benchmarks/results/workstation_20260904_verified/BENCHMARK_VERIFICATION.md).

---

## Citation

If you use torchspin in published work, please cite both:

- **TorchSpin** — Follmer, A.H. *arXiv:2610.18924* (2026) https://arxiv.org/abs/2610.18924.
- **EasySpin**, the MATLAB toolbox this port is based on —
  Stoll, S. & Schweiger, A. *J. Magn. Reson.* **178** (2006) 42–55.


---

## Contributing

Bug reports, documentation fixes and pull requests are welcome. Development
install and the test layout are in [CONTRIBUTING.md](CONTRIBUTING.md):

```bash
git clone https://github.com/follmerlab/torchspin.git
cd torchspin
pip install -e ".[dev]"
pytest -q -m "not slow" -k "not matlab_validation"   # fast pass, ~4 min
```

The MATLAB reference data ships in the repository but not in the PyPI package,
so the cross-validation suite only runs from a checkout.

---

## Related

- [EasySpin](https://easyspin.org) — the MATLAB reference implementation
- [PyTorch](https://pytorch.org) — the autograd engine

## Acknowledgments

torchspin was developed with help from Claude (Anthropic).

## License

MIT — see [LICENSE.md](LICENSE.md). torchspin is derived from EasySpin, which is
also MIT licensed; both copyrights are reproduced there.

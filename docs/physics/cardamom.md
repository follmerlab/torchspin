# cardamom: trajectory-based CW EPR

`cardamom` simulates CW EPR of spin labels from orientation trajectories. The trajectories can be
stochastic rotational diffusion, jump models, or molecular dynamics. Use it when the motion is not
simple Brownian diffusion, or when you have an MD trajectory. Pass `CardamomPar.seed` for
reproducible results.

**How well it is validated.** Three EasySpin references agree at cosine > 0.97 (measured
0.9992–0.9998 for diffusion) and amplitude ±10 %. The comparison is statistical: the MATLAB and NumPy
random streams cannot be matched. Seeded runs are reproducible and independent of the thread count.

Test files are in `torchspin/tests/`.

## Model

Each trajectory $\Omega(t)$ evolves its own density matrix:

$$
\rho_{n+1}=e^{-i\hat H(\Omega_n)\Delta t}\rho_n e^{+i\hat H(\Omega_n)\Delta t}
$$

The FID is $\langle\hat S_+\rangle(t)$, averaged over the ensemble. The spectrum is the imaginary
part of its FFT, mapped to field. The ISTOs variant propagates in an irreducible spherical tensor
operator basis.

## Validation

**Against stored EasySpin output:** `test_cardamom_matlab_validation.py` has three cases: diffusion
(fast), jump (fast) and diffusion (ISTOs). The MATLAB side is seeded (`rng(42)`). The torchspin side
of this test is unseeded, so each run is a new realization.

**Consistency:** `test_cardamom_seeding.py::test_seeded_spectrum_independent_of_thread_count` and
`test_cardamom_seed.py`.

**Motional narrowing:** `test_cardamom.py::test_fast_motion` compares the fast-motion line with `chili`
and `garlic` (peak-to-peak 0.255 mT at Q band, tcorr 1 ns). The FID must cover several T2 for this.

**Against independent results** (`test_g2_motion.py`): Boltzmann averages for orienting potentials,
`chili` for a potential and for a tilted g frame, two-site exchange theory for the jump model.

## Limitations

**Approximations**
([§ Cardamom](../../KNOWN_LIMITATIONS.md#cardamom--validated-against-easyspin-2026-09-02)):

- finite ensemble and time step;
- the ISTOs method does not apply `SzFilter`;
- a potential given on a grid is as accurate as the grid.

**Orienting potentials.** `Sys.Potential` rows `[L, M, K, λ]` mean the same as in `chili`. The torque
is the analytical derivative of the potential for rotations about the molecular axes, for any L, M, K,
and the trajectories start from the Boltzmann distribution. The equilibrium averages match Boltzmann
statistics (`test_g2_motion.py`), and with λ = 2 cardamom agrees with chili at cosine 0.997. Versions
up to 1.1.0 stated here that the torque was exact for axial L = 2 potentials; it was not, and potentials
ordered the wrong way (B171, fixed in 1.1.1).

**Jump models** start from the equilibrium populations of the rate matrix (EasySpin starts all states
with equal probability). **Tilted frames:** `Method='fast'` uses `gFrame` and `AFrame`; `Method='ISTOs'`
raises for them.

**Weak or missing checks:**

- `TestCardamomMATLABRef` in `test_cardamom.py` only loads Python-generated files.
- `test_tier3e.py::test_istos_vs_fast_qualitative` compares nothing.
- The MD-driven modes have smoke tests only. `MDInput.FrameTraj` is used as given: `FrameTrajwrtProt`
  (with `removeGlobal=True`) and `MDInput.DiffGlobal` raise instead of being ignored.

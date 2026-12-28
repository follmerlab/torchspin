# Is my orientation grid fine enough?

A powder spectrum is an average over orientations.  pepper computes resonance
fields at the knots of an orientation grid (`Options.GridSize`, default `[19, 4]`: 19
orientations from the z axis to the xy plane, refined four-fold by
interpolation) and integrates between them.  For broad lines that is plenty.  For a narrow line on a large
anisotropic coupling, the turning points of the powder pattern can still move
when the grid is refined, and nothing in a single spectrum shows it.

[`grid_convergence`](../api/grid_convergence.rst) answers the question
directly: it simulates the spectrum again on a finer grid (four times finer by
default) and compares the two.

```pycon
>>> from torchspin import SpinSystem, Experiment, Options, grid_convergence
>>> cu = SpinSystem(S=0.5, g=[2.06, 2.06, 2.27], Nucs='63Cu',
...                 A=[60, 60, 647], lw=0.54)
>>> exp = Experiment(mwFreq=9.5, Range=[250, 350], nPoints=2048)
>>> check = grid_convergence(cu, exp)
>>> check.converged
False
>>> print(check)
GridSize=[19, 4] vs [76, 4]: NOT converged (cosine 0.98954, amplitude ratio 1.0011)
```

The default grid is not enough here.  Use the grid it suggests, and check
again:

```pycon
>>> check = grid_convergence(cu, exp, Options(GridSize=[91, 4]))
>>> check.converged
True
```

`check.report()` gives the same result as a sentence with a recommendation.
The criteria are a cosine similarity of at least 0.9999 and a peak amplitude
within 1 % (`cosine_tol`, `amplitude_tol`); the amplitude usually moves
first, because the derivative extremum at a turning point is the most
grid-sensitive number in a powder spectrum.

## Let pepper choose the grid

`GridSize='adaptive'` starts from the default and refines until the grid resolves the spectrum, or warns
that it could not.  Simple spectra cost the same as before; high-spin systems typically take 4 to 10 times
as long.  `adaptive_grid_size` returns the grid it chooses:

```pycon
>>> from torchspin import adaptive_grid_size, pepper
>>> B, spc = pepper(cu, exp, Options(GridSize='adaptive'))
>>> adaptive_grid_size(cu, exp)
[61, 4]
```

In a fit, keep the grid fixed: [`esfit`](fitting.md) does so when `p0['Opt']` is
`Options(GridSize='adaptive')`, and in your own model you can pass the grid from `adaptive_grid_size`.

## Metal centers with ligand nuclei

With several nuclei, energy levels can change order between neighboring orientations, and the grid has to
follow them.  For Cu(II) with one 14N the default grid is about 6 % of the maximum off, and `[61, 4]` about
0.3 %:

```pycon
>>> cu_n = SpinSystem(S=0.5, g=[2.05, 2.05, 2.25], Nucs='63Cu,14N',
...                   A=[[50, 50, 500], [40, 40, 40]], lwpp=1.0)
>>> exp_n = Experiment(mwFreq=9.5, Range=[260, 360], nPoints=1024)
>>> grid_convergence(cu_n, exp_n, Options(GridSize=[31, 4])).converged
False
>>> grid_convergence(cu_n, exp_n, Options(GridSize=[61, 4])).converged
True
```

pepper also tests at every knot which transitions to keep, where EasySpin uses a few fixed orientations and
can lose some of them.  To compare with EasySpin, `Options(TransitionGrid='easyspin')` gives its selection.

## Why not a rule of thumb?

A heuristic on the field step between neighboring grid knots looks appealing
but does not work: pepper integrates analytically over each grid segment, so a
large field step per knot is normal and harmless, and such a rule flags many
simulations that are already converged.  Refining and comparing is the
reliable test, at the cost of one extra simulation.  Do it once per spin
system and field range, not inside a fit.

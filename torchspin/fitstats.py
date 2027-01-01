"""Post-fit uncertainty analysis for :func:`torchspin.esfit`.

:func:`~torchspin.esfit` reports Wald-type uncertainties: a finite-difference
Jacobian and the HC1 sandwich covariance at the optimum, with the normal
interval ``pfit +/- 1.96 * pstd``. Those are local (they assume the residuals
are linear in the parameters over the interval), and noise correlated between
neighboring points enters only through one factor, ``n_data / n_eff``
(``FitOptions.correlated_noise``). This module adds four checks that relax one or both assumptions:

- :func:`profile_likelihood`: profile chi-square confidence intervals (each
  parameter pinned on a grid, the others re-minimized); exact for nonlinear
  models in the sense of the likelihood-ratio test, and asymmetric where the
  model is.
- :func:`residual_bootstrap`: moving-block residual bootstrap, which keeps the
  serial correlation of the residuals that CW EPR spectra (oversampled lines,
  baseline drift, filtered noise) nearly always have.
- :func:`effective_sample_size` and :func:`correlation_corrected`: the
  number of effectively independent residuals and an approximate inflation of
  the Wald uncertainties for correlated residuals.
- :func:`mcmc`: affine-invariant ensemble sampling of the parameter posterior
  (optional dependency ``emcee``).

All functions take the :class:`~torchspin.esfit.FitResult` together with the
arguments of the :func:`~torchspin.esfit` call that produced it (``data``,
``model_fn``, ``p0`` and ``vary`` or ``lb``/``ub``, ``options``), so that the
re-fits minimize exactly the objective the original fit minimized: the same
autoscale, baseline and ``target`` transformation, and the same parameter
transforms.

References
----------
.. [Venzon1988] D. J. Venzon and S. H. Moolgavkar, "A method for computing
   profile-likelihood-based confidence intervals," Appl. Stat. 37, 87-94
   (1988).
.. [Raue2009] A. Raue et al., "Structural and practical identifiability
   analysis of partially observed dynamical models by exploiting the profile
   likelihood," Bioinformatics 25, 1923-1929 (2009).
.. [Kunsch1989] H. R. Kuensch, "The jackknife and the bootstrap for general
   stationary observations," Ann. Stat. 17, 1217-1241 (1989).
.. [Politis2004] D. N. Politis and H. White, "Automatic block-length
   selection for the dependent bootstrap," Econometric Rev. 23, 53-70
   (2004); correction: A. Patton, D. N. Politis and H. White, Econometric
   Rev. 28, 372-375 (2009).
.. [Davison1997] A. C. Davison and D. V. Hinkley, *Bootstrap Methods and
   their Application*, Cambridge University Press (1997), ch. 6.
.. [Geyer1992] C. J. Geyer, "Practical Markov chain Monte Carlo," Stat.
   Sci. 7, 473-483 (1992).
.. [Goodman2010] J. Goodman and J. Weare, "Ensemble samplers with affine
   invariance," Commun. Appl. Math. Comput. Sci. 5, 65-80 (2010).
.. [ForemanMackey2013] D. Foreman-Mackey, D. W. Hogg, D. Lang and J.
   Goodman, "emcee: The MCMC Hammer," PASP 125, 306-312 (2013).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Union

import numpy as np

__all__ = [
    'ParameterProfile',
    'ProfileLikelihoodResult',
    'BootstrapResult',
    'MCMCResult',
    'profile_likelihood',
    'residual_bootstrap',
    'effective_sample_size',
    'correlation_corrected',
    'mcmc',
]


# -----------------------------------------------------------------------------
# Shared setup: the objective of the original fit, re-fits with pinned params
# -----------------------------------------------------------------------------

def _applied_inflation(result) -> float:
    """The factor ``n_data / n_eff`` esfit already applied to ``result.cov``."""
    n_eff = getattr(result, 'n_eff', None)
    return 1.0 if not n_eff else max(float(result.n_data) / float(n_eff), 1.0)


def _resolve_target(data: np.ndarray, options, blocks=None):
    """``FitOptions`` with ``target='auto'`` resolved exactly as esfit does,
    so bootstrap data sets (and pinned re-fits) keep the original choice
    (global fit: ``'int'`` only when every block is derivative-like)."""
    if options.target != 'auto':
        return options
    parts = [data] if blocks is None else blocks.split(data)
    is_derivative_like = all(
        float(np.std(b)) > 0 and float(np.abs(np.mean(b))) < 0.1 * float(np.std(b)) for b in parts)
    return replace(options, target='int' if is_derivative_like else 'fcn')


class _FitProblem:
    """The objective of an esfit call, in the optimizer coordinates ``u``.

    Holds the base (physical) parameter handler, the possibly transformed
    handler the optimizer used, and helpers to evaluate the target-transformed
    sum of squares and to re-run esfit with some parameters pinned.

    ``data`` given as a list of blocks is a global fit, as in esfit: the
    blocks keep their own scale, baseline, target transformation and weight
    (``blocks`` is then the :class:`~torchspin.esfit._DataBlocks` layout and
    ``data`` the concatenated vector).
    """

    def __init__(self, result, data, model_fn, p0, vary, lb, ub, options):
        from torchspin.esfit import (FitOptions, ModelWrapper, ParameterHandler, _BlockModel,
                                     _check_finite_data, _DataBlocks, _is_block_list)
        from torchspin import _fit_transforms as ft

        options = FitOptions() if options is None else options
        self.blocks = None
        if _is_block_list(data):
            # B184: flattening the list gave equal-length blocks one common scale and
            # no weights, and unequal-length blocks a NumPy shape error
            self.blocks = _DataBlocks(data, options.weights)
            self.data = self.blocks.data
        else:
            self.data = np.asarray(data, dtype=float).ravel()
        _check_finite_data(self.data, self.blocks)
        if (getattr(result, 'rmsd_blocks', None) is not None) != (self.blocks is not None):
            raise ValueError(
                "the fit result and data do not match: one is a global fit (a list of blocks), "
                "the other a single data set; pass the data of the original esfit call")
        tf = options.transforms if options.transforms else (result.transforms or None)
        options = _resolve_target(self.data, options, self.blocks)
        tie = options.tie if options.tie else (result.tie or None)
        self.options = replace(options, transforms=tf, tie=tie)
        # options for the internal re-fits: quiet, no uncertainty step
        self.fit_options = replace(
            self.options, compute_uncertainties=False, verbosity=0, progress=None,
            callback=None, stop_when=None, keep_history=False)
        self.model_fn = model_fn
        self.p0 = p0
        self.base = ParameterHandler(p0, vary=vary, lb=lb, ub=ub, tie=tie)
        names = list(self.base.get_names())
        if names != list(result.pnames):
            raise ValueError(
                f"the active parameters of this call {names} do not match the fit result "
                f"{list(result.pnames)}; pass the p0/vary/lb/ub of the original esfit call")
        self.names = names
        self.n_active = len(names)
        self.n_data = self.data.size
        self.dict_style = isinstance(p0, dict)
        self.active_idx = np.flatnonzero(self.base.active_mask)
        self.pnames_full = list(self.base.pnames)
        self.lb_full = np.array(self.base.lb, dtype=float)
        self.ub_full = np.array(self.base.ub, dtype=float)
        self.transforms = dict(tf) if tf else {}
        self.kinds = [self.transforms.get(n, 'linear') for n in names]
        if self.transforms:
            self.handler = ft.TransformedParameterHandler(self.base, self.transforms)
        else:
            self.handler = self.base
        self.lb_u, self.ub_u = (np.asarray(b, dtype=float) for b in self.handler.get_bounds())
        if self.blocks is None:
            self.model_wrapper = ModelWrapper(model_fn, p0, self.n_data)
        else:                                    # as esfit wraps the model of a global fit
            self.model_wrapper = ModelWrapper(_BlockModel(model_fn, self.blocks), p0, self.n_data)
            self.model_wrapper.is_torchspin = False
            self.model_wrapper.blocks = self.blocks
        self._noise = None
        self.p_fit = np.asarray(result.pfit, dtype=float).ravel().copy()
        self.u_fit = ft.forward(self.kinds, self.p_fit)
        # standard deviations in optimizer coordinates (nan when unavailable)
        if result.pstd is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                self.sigma_u = np.asarray(result.pstd, dtype=float) / ft.dp_du(self.kinds, self.p_fit)
            # for independent residuals, which is what the step sizes here refer to
            self.sigma_u = self.sigma_u / np.sqrt(_applied_inflation(result))
        else:
            self.sigma_u = np.full(self.n_active, np.nan)

    # -- conversions ---------------------------------------------------------
    def to_physical(self, u):
        """Physical values of optimizer coordinates ``u`` (last axis = parameters)."""
        from torchspin import _fit_transforms as ft
        u = np.asarray(u, dtype=float)
        out = np.empty_like(u)
        for i, k in enumerate(self.kinds):
            out[..., i] = ft._inv1(k, u[..., i])
        return out

    # -- objective -----------------------------------------------------------
    def evaluate(self, u, data=None):
        """``(ssr, info)`` at optimizer coordinates ``u`` (clipped to the
        bounds): the sum of squares of the target-transformed residuals, the
        quantity esfit minimizes (``FitResult.ssr``)."""
        from torchspin.esfit import compute_residuals
        d = self.data if data is None else data
        uc = np.clip(np.asarray(u, dtype=float), self.lb_u, self.ub_u)
        r, _, info = compute_residuals(uc, d, self.model_wrapper, self.handler, self.options)
        return float(np.sum(r ** 2)), info

    def ssr(self, u, data=None) -> float:
        return self.evaluate(u, data)[0]

    # -- re-fits -------------------------------------------------------------
    def _spec(self, values_full, lb_full, ub_full):
        """``p0``, ``lb``, ``ub`` in the form esfit takes, for full physical vectors."""
        from torchspin import _fit_transforms as ft
        if self.dict_style:
            p0 = ft.seed_p0(self.p0, self.pnames_full, values_full)
            return (p0, ft.names_to_nested(self.pnames_full, lb_full),
                    ft.names_to_nested(self.pnames_full, ub_full))
        return np.asarray(values_full, dtype=float), lb_full, ub_full

    def refit(self, p_start_active, data=None, pin: Optional[int] = None,
              pin_value: Optional[float] = None):
        """Run esfit from ``p_start_active`` (physical, active order). With
        ``pin`` the active parameter of that index is fixed (``lb == ub``) at
        the physical value ``pin_value``. Returns the :class:`FitResult`."""
        from torchspin.esfit import esfit
        lb_full = self.lb_full.copy()
        ub_full = self.ub_full.copy()
        start = np.asarray(p_start_active, dtype=float).copy()
        opts = self.fit_options
        if pin is not None:
            k = self.active_idx[pin]
            lb_full[k] = ub_full[k] = float(pin_value)
            start[pin] = float(pin_value)
            if self.names[pin] in self.transforms:
                tf = {n: t for n, t in self.transforms.items() if n != self.names[pin]}
                opts = replace(opts, transforms=tf or None)
        values_full = np.asarray(self.base.to_full(start), dtype=float)
        values_full = np.clip(values_full, lb_full, ub_full)
        p0, lb, ub = self._spec(values_full, lb_full, ub_full)
        d = self.data if data is None else data
        if self.blocks is not None:
            d = self.blocks.split(d)
        return esfit(d, self.model_fn, p0, lb=lb, ub=ub, options=opts)

    # -- noise model ---------------------------------------------------------
    @property
    def plain(self) -> bool:
        """``True`` for a single data set with ``target='fcn'``: the residuals
        esfit minimizes are then the plain residuals ``fit - data``, and their
        sum of squares is the chi-square of independent noise up to one
        variance."""
        return self.blocks is None and self.options.target == 'fcn'

    def layout(self):
        """``(slices, shapes, normalized weights)`` of the data blocks (one
        block for a single data set)."""
        if self.blocks is None:
            return [slice(0, self.n_data)], [(self.n_data,)], np.ones(1)
        return self.blocks.slices, self.blocks.shapes, self.blocks.norm_weights

    def _linear_design(self, sim_b: np.ndarray):
        """Columns that autoscale and the baseline fit to one block by least
        squares on the plain residuals (``None`` without any)."""
        from torchspin.esfit import _baseline_design
        cols = []
        if self.options.autoscale == 'lsq':
            cols.append(np.asarray(sim_b, dtype=float)[:, None])
        if self.options.baseline >= 0:
            cols.append(_baseline_design(len(sim_b), self.options.baseline))
        return np.column_stack(cols) if cols else None

    def noise_model(self) -> dict:
        """What the fit says about the noise, for fits whose minimized sum of
        squares is not a chi-square (``target='int'``/``'diff'``, global fits).

        The model is independent noise on the plain residuals ``fit - data``
        with one variance per data block, the model behind esfit's own
        uncertainties. Returns

        - ``'sigma2'``: variance of each block, from its plain residuals after
          removing, block by block, what the parameters can still explain
          (the integral and the derivative target, and a block with a small
          weight, do not minimize the plain residuals);
        - ``'noise'``: those residuals (``fit - data`` convention);
        - ``'lam'``: per active parameter, the variance ``V_jj`` of the fitted
          value divided by ``[(J'J)^-1]_jj``, with ``J`` the Jacobian of the
          residuals ``w T r`` esfit minimizes (optimizer coordinates) and ``V
          = (J'J)^-1 J' Sigma J (J'J)^-1`` the covariance for the noise
          covariance ``Sigma = w T (I - P) sigma^2 (I - P)' T' w`` of those
          residuals (``P`` projects on the scale and baseline columns). An
          increase of the profile sum of squares by ``q * lam_j`` is what
          moving parameter ``j`` by ``sqrt(q)`` standard deviations costs.
          ``nan`` for a parameter on a bound or without effect;
        - ``'sd'``: ``sqrt(V_jj)``, in optimizer coordinates.
        """
        if self._noise is not None:
            return self._noise
        import functools
        import importlib
        ef = importlib.import_module('torchspin.esfit')    # torchspin.esfit is the function
        fn = functools.partial(ef._plain_residuals, data=self.data, model_wrapper=self.model_wrapper,
                               param_handler=self.handler, options=self.fit_options)
        J = ef._jacobian_finite_diff(fn, self.u_fit, lb=self.lb_u, ub=self.ub_u)
        _, info = self.evaluate(self.u_fit)
        r = np.asarray(info['residuals_raw'], dtype=float)
        sim = np.asarray(info['sim'], dtype=float)
        target = self.options.target
        slices, shapes, weights = self.layout()
        sizes = ef._parameter_sizes(self.u_fit, self.lb_u, self.ub_u)
        live = ~(ef._dead_jacobian_columns(J, size=sizes) | ef._at_bounds(self.u_fit, self.lb_u, self.ub_u))
        lam = np.full(self.n_active, np.nan)
        sd = np.full(self.n_active, np.nan)
        noise = r.copy()
        sigma2 = np.full(len(slices), np.nan)
        n_lin = (1 if self.options.autoscale == 'lsq' else 0) + max(self.options.baseline + 1, 0)
        if live.any():
            Jl = J[:, live]
            J_plain = np.zeros_like(Jl)       # Jacobian of the plain residuals
            M = np.zeros_like(Jl)             # (I - P) T' w J: maps plain noise to J' (w T r)
            for sl, shape, w in zip(slices, shapes, weights):
                if not w > 0:
                    continue
                J_plain[sl] = ef._undo_target_transform_rows(Jl[sl] / w, target, shape)
                M[sl] = w * ef._target_transform_adjoint_rows(Jl[sl], target, shape)
                S = self._linear_design(sim[sl])
                if S is not None:
                    M[sl] -= S @ np.linalg.lstsq(S, M[sl], rcond=None)[0]
            if not self.plain:
                # block by block: a block with little weight in the fit keeps a misfit
                # much larger than its noise, which a joint projection would leave in
                for sl in slices:
                    noise[sl] = r[sl] - J_plain[sl] @ np.linalg.lstsq(J_plain[sl], r[sl], rcond=None)[0]
        n_live = int(live.sum())
        for b, sl in enumerate(slices):
            dof_b = (sl.stop - sl.start) - n_lin - n_live
            sigma2[b] = float(np.sum(noise[sl] ** 2)) / max(dof_b, 1.0)
        if live.any():
            col = np.linalg.norm(Jl, axis=0)
            Jn, Mn = Jl / col, M / col
            try:
                A_inv = np.linalg.inv(Jn.T @ Jn)
                B = sum(s2 * (Mn[sl].T @ Mn[sl]) for s2, sl in zip(sigma2, slices))
                V = A_inv @ B @ A_inv
                with np.errstate(divide='ignore', invalid='ignore'):
                    lam[live] = np.diag(V) / np.diag(A_inv)
                    sd[live] = np.sqrt(np.diag(V)) / col
            except np.linalg.LinAlgError:
                pass
        bad = ~(np.isfinite(lam) & (lam > 0))
        lam[bad] = np.nan
        sd[bad] = np.nan
        self._noise = {'sigma2': sigma2, 'noise': noise, 'lam': lam, 'sd': sd}
        return self._noise

    def active_from(self, res) -> np.ndarray:
        """Physical active parameters (this problem's order) of a re-fit result."""
        return np.asarray(res.p_full, dtype=float)[self.active_idx]


def _select(names: Sequence[str], params) -> list[int]:
    if params is None:
        return list(range(len(names)))
    if isinstance(params, (str, int, np.integer)):
        params = [params]
    out = []
    for p in params:
        if isinstance(p, (int, np.integer)):
            if not 0 <= int(p) < len(names):
                raise ValueError(f"parameter index {p} out of range for {list(names)}")
            out.append(int(p))
        else:
            if p not in names:
                raise ValueError(f"unknown parameter {p!r}; active parameters are {list(names)}")
            out.append(names.index(p))
    return out


# -----------------------------------------------------------------------------
# Profile likelihood
# -----------------------------------------------------------------------------

@dataclass
class ParameterProfile:
    """Profile of the sum of squares for one parameter.

    Parameters
    ----------
    name : str
        Parameter name (as in ``FitResult.pnames``).
    pfit : float
        Best-fit value (physical units).
    grid : numpy.ndarray
        Pinned values in physical units, sorted ascending (``pfit`` included).
    grid_u : numpy.ndarray
        The same values in optimizer coordinates (equal to ``grid`` without a
        transform).
    chi2 : numpy.ndarray
        Profile sum of squares at each grid value (``nan`` where the re-fit
        failed).
    ci : tuple of float
        ``(lo, hi)`` confidence limits in physical units. An end without a
        threshold crossing is ``-inf``/``+inf``; see ``status``.
    ci_u : tuple of float
        The limits in optimizer coordinates.
    status : tuple of str
        Per end (``lo``, ``hi``): ``'closed'`` (crossing found and
        interpolated), ``'bound'`` (the profile reached the parameter bound
        below the threshold: the interval is open there), ``'span'`` (the
        walk ended at its maximum span below the threshold: open, widen
        ``span``), ``'failed'`` (every re-fit in that direction failed).
    better_minimum : bool
        ``True`` when a pinned re-fit reached a lower sum of squares than the
        original fit by more than 1 % of the threshold increment: the original fit was
        not at the minimum, and the profile was referenced to the lower value.
    n_failed : int
        Grid points whose re-fit raised.
    """
    name: str
    pfit: float
    grid: np.ndarray
    grid_u: np.ndarray
    chi2: np.ndarray
    ci: tuple
    ci_u: tuple
    status: tuple
    better_minimum: bool = False
    n_failed: int = 0

    @property
    def is_open(self) -> bool:
        """``True`` when at least one end of the interval is open."""
        return any(s != 'closed' for s in self.status)


@dataclass
class ProfileLikelihoodResult:
    """Result of :func:`profile_likelihood`.

    Parameters
    ----------
    profiles : dict of str to ParameterProfile
        One profile per selected parameter.
    pnames : list of str
        Selected parameters, in the order of ``ci``.
    ci : numpy.ndarray, shape (n_selected, 2)
        Confidence limits in physical units; ``-inf``/``+inf`` for open ends.
    level : float
        Confidence level.
    chi2_min : float
        Reference minimum sum of squares (the lowest value seen).
    s2 : float
        Residual variance ``chi2_min / (n_data - n_active)``.
    delta_chi2 : float
        Threshold increment ``chi2.ppf(level, 1) * s2 * inflation`` (before
        ``calibration``).
    inflation : float
        Correlation inflation ``n_data / n_eff`` (1 without ``n_eff``).
    n_data, n_active : int
    calibration : numpy.ndarray, shape (n_selected,), optional
        Factor on ``delta_chi2`` for each selected parameter: its threshold
        is ``chi2_min + delta_chi2 * calibration``. All 1 for a single data
        set with ``target='fcn'``; see the Notes of
        :func:`profile_likelihood` for ``'int'``, ``'diff'`` and global fits.
    """
    profiles: dict
    pnames: list
    ci: np.ndarray
    level: float
    chi2_min: float
    s2: float
    delta_chi2: float
    inflation: float
    n_data: int
    n_active: int
    calibration: Optional[np.ndarray] = None


def _crossing(us, cs, threshold):
    """First upward crossing of ``threshold`` walking outward along ``us``
    (``us[0]`` the fit). Quadratic interpolation through the bracketing point
    and its inner neighbor when the root lies in the bracket, else linear.
    ``None`` when the profile stays below the threshold."""
    us = np.asarray(us, dtype=float)
    cs = np.asarray(cs, dtype=float)
    ok = np.isfinite(cs)
    us, cs = us[ok], cs[ok]
    for k in range(1, len(cs)):
        if cs[k] >= threshold:
            if cs[k - 1] >= threshold:       # only possible at k = 1 when the
                return us[k - 1]             # fit itself sits above (degenerate)
            u0, u1, c0, c1 = us[k - 1], us[k], cs[k - 1], cs[k]
            lin = u0 + (threshold - c0) / (c1 - c0) * (u1 - u0)
            if k >= 2 and len(np.unique(us[k - 2:k + 1])) == 3:
                a, b, c = np.polyfit(us[k - 2:k + 1], cs[k - 2:k + 1], 2)
                roots = np.roots([a, b, c - threshold])
                lo, hi = min(u0, u1), max(u0, u1)
                roots = [float(r.real) for r in roots
                         if abs(r.imag) < 1e-12 and lo <= r.real <= hi]
                if roots:
                    return min(roots, key=lambda r: abs(r - lin))
            return lin
    return None


def profile_likelihood(
    result,
    data,
    model_fn: Callable,
    p0,
    vary=None,
    lb=None,
    ub=None,
    options=None,
    params=None,
    n_points: int = 21,
    span: float = 4.0,
    level: float = 0.95,
    extend: float = 2.0,
    full_grid: bool = False,
    n_eff: Optional[float] = None,
) -> ProfileLikelihoodResult:
    """Profile-likelihood confidence intervals for the parameters of an esfit fit.

    For each selected parameter ``theta_j`` the profile ``chi2_j(t) =
    min over the other parameters of chi2(theta_j = t, ...)`` is computed on
    a grid by re-running :func:`~torchspin.esfit` with ``theta_j`` pinned
    (``lb == ub``), and the confidence interval is the set where the profile
    stays below ``chi2_min + delta_chi2`` [Venzon1988]_, [Raue2009]_.

    Parameters
    ----------
    result : FitResult
        The fit to analyze.
    data, model_fn, p0, vary, lb, ub, options
        The arguments of the :func:`~torchspin.esfit` call that produced
        ``result`` (``p0`` and ``vary``/``lb``/``ub`` as given to esfit, so
        the bounds and parameter names are the same). The re-fits use the same
        objective (autoscale, baseline, ``target``, method, transforms of
        ``result``), with ``compute_uncertainties=False`` and no output.
    params : str, int or sequence of them, optional
        Parameters to profile (names from ``result.pnames`` or indices into
        them). Default: all active parameters.
    n_points : int, default 21
        Grid points across ``pfit +/- span * pstd`` (both directions, the fit
        included), i.e. ``(n_points - 1) // 2`` steps per direction.
    span : float, default 4.0
        Half-width of the grid in units of ``pstd``. The grid is laid out in
        the optimizer coordinates ``u`` when ``result.transforms`` names the
        parameter (``sigma_u = pstd / (dp/du)``), and is cut at the bounds.
        Without a usable ``pstd`` the step is the distance to the farther
        finite bound divided by the steps per direction, else
        ``0.05 * max(|u|, 1)``.
    level : float, default 0.95
        Confidence level.
    extend : float, default 2.0
        When the profile has not crossed the threshold at ``span``, the walk
        continues up to ``extend * span`` before the end is reported open
        (status ``'span'``).
    full_grid : bool, default False
        Walk the full ``span`` in each direction even after the crossing (for
        plotting). By default each direction stops at the first grid point
        above the threshold, which saves re-fits.
    n_eff : float, optional
        Effective number of independent residuals (see
        :func:`effective_sample_size`). When given, ``delta_chi2`` is
        multiplied by ``n_data / n_eff``: the same approximate correction for
        correlated residuals as :func:`correlation_corrected`.

    Returns
    -------
    ProfileLikelihoodResult
        Per-parameter grids, profiles, intervals and status flags.

    Notes
    -----
    The profiled quantity is ``chi2 = sum(r**2)`` of the residuals esfit
    minimizes (``FitResult.ssr``: after autoscale, baseline and the
    ``target`` transformation; the scale and baseline are re-solved at every
    point, so they are profiled out). The noise level is not known, so the
    threshold uses the residual variance estimated from the fit,

    ``delta_chi2 = chi2_{1, level} * s2``,  ``s2 = chi2_min / (n_data - n_active)``,

    with ``chi2_{1, level}`` the ``level`` quantile of the chi-square
    distribution with one degree of freedom (3.84 for 95 %). This is the
    likelihood-ratio interval of a Gaussian model with the noise variance
    fixed at its estimate [Venzon1988]_, [Raue2009]_; for a linear model it
    reproduces the Wald interval ``pfit +/- z * se`` with the classical
    (homoscedastic) standard error exactly. It assumes independent residuals:
    for correlated residuals pass ``n_eff``.

    With ``target='int'`` or ``'diff'``, and in a global fit (``data`` a list
    of blocks, given here exactly as to esfit, with the same
    ``FitOptions.weights``), the minimized residuals are not independent
    with one variance: integration turns white noise into a random walk,
    differentiation anti-correlates neighbors, and blocks differ in their
    noise. The profile is still that of the sum of squares esfit minimized
    (so its minimum is the fit), but the threshold of each parameter is
    calibrated: the profile of parameter ``j`` rises by ``(t - pfit_j)^2 /
    [(J'J)^-1]_jj`` near the fit, and the fitted value has the variance
    ``V_jj`` of the sandwich covariance ``V = (J'J)^-1 J' Sigma J (J'J)^-1``,
    so the increment that corresponds to the confidence level is

    ``delta_chi2_j = chi2_{1, level} * V_jj / [(J'J)^-1]_jj``,

    reported as ``calibration[j] = delta_chi2_j / delta_chi2``. ``Sigma`` is
    the covariance that independent noise in the plain residuals ``fit -
    data`` (one variance per block, estimated from the fit) has after the
    scale and baseline solve, the target transformation and the weights.
    For a model linear in its parameters this reproduces ``pfit +/- z *
    sqrt(V_jj)`` exactly; for a single data set with ``target='fcn'`` the
    factor is 1 and nothing changes. A parameter that sits on a bound, or
    has no effect on the residuals, has no ``V_jj``: its threshold stays
    uncalibrated and a warning says so. The grid of a calibrated parameter is
    laid out in units of ``sqrt(V_jj)`` instead of ``pstd``.

    Each direction is walked outward from ``pfit``; every re-fit starts from
    the solution at the previous grid point (warm start). The crossing is
    refined by quadratic interpolation through the last three points (linear
    if the parabola's root is not in the bracketing interval). An end where
    the profile stays below the threshold up to the parameter bound (or the
    maximum span) is reported as ``-inf``/``+inf`` with status ``'bound'``
    (or ``'span'``): the data do not bound the parameter there, and no limit
    is invented.

    For a fit with a single active parameter the pinned points need no
    re-fit; the objective is evaluated directly.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspin import esfit, FitOptions
    >>> from torchspin.fitstats import profile_likelihood
    >>> x = np.linspace(0, 1, 50)
    >>> rng = np.random.default_rng(1)
    >>> data = 1.0 + 2.0 * x + 0.1 * rng.standard_normal(x.size)
    >>> opt = FitOptions(method='levmar', autoscale='none', target='fcn')
    >>> model = lambda p: p[0] + p[1] * x
    >>> res = esfit(data, model, [0.5, 1.5], vary=[2.0, 2.0], options=opt)
    >>> prof = profile_likelihood(res, data, model, [0.5, 1.5], vary=[2.0, 2.0], options=opt)
    >>> prof.ci.shape
    (2, 2)
    """
    from scipy.stats import chi2 as _chi2

    if n_points < 3:
        raise ValueError(f"n_points must be >= 3, got {n_points}")
    if not span > 0:
        raise ValueError(f"span must be > 0, got {span}")
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    prob = _FitProblem(result, data, model_fn, p0, vary, lb, ub, options)
    sel = _select(prob.names, params)
    dof = max(prob.n_data - prob.n_active, 1)
    q = float(_chi2.ppf(level, 1))
    inflation = 1.0
    if n_eff is not None:
        if not n_eff > 0:
            raise ValueError(f"n_eff must be > 0, got {n_eff}")
        inflation = max(prob.n_data / float(n_eff), 1.0)
    chi2_fit = prob.ssr(prob.u_fit)
    half = (n_points - 1) // 2
    max_steps = int(np.ceil(half * max(extend, 1.0)))
    # B184: the sum of squares of integrated, differentiated or block-weighted
    # residuals is not sigma^2 chi-square; calibrate the increment per parameter
    lam = None if prob.plain else prob.noise_model()['lam']
    sd_cal = None if prob.plain else prob.noise_model()['sd']
    if lam is not None and not np.all(np.isfinite(lam[sel])):
        warnings.warn(
            "profile_likelihood: no calibrated threshold for "
            f"{[prob.names[j] for j in sel if not np.isfinite(lam[j])]} (on a bound, or without "
            "effect on the residuals); the uncalibrated threshold chi2_min * (1 + q / dof) is "
            "used for them, which is not a confidence level for "
            + ("a global fit" if prob.blocks is not None else f"target={prob.options.target!r}") + ".",
            RuntimeWarning, stacklevel=2)

    def threshold(cmin, j=None):
        if lam is not None and j is not None and np.isfinite(lam[j]):
            return cmin + q * lam[j] * inflation
        return cmin + q * (cmin / dof) * inflation

    walks = {}
    chi2_ref = chi2_fit
    for j in sel:
        sig = prob.sigma_u[j]
        if sd_cal is not None and np.isfinite(sd_cal[j]):
            sig = sd_cal[j]                    # the step that belongs to the calibrated threshold
        lo_b, hi_b = prob.lb_u[j], prob.ub_u[j]
        if np.isfinite(sig) and sig > 0:
            h = span * sig / half
        else:
            reach = [d for d in (hi_b - prob.u_fit[j], prob.u_fit[j] - lo_b) if np.isfinite(d) and d > 0]
            h = max(reach) / half if reach else 0.05 * max(abs(prob.u_fit[j]), 1.0)
        per_dir = {}
        for direction in (-1, +1):
            us, cs = [prob.u_fit[j]], [chi2_fit]
            prev = prob.p_fit.copy()
            n_failed = 0
            hit_bound = False
            for k in range(1, max_steps + 1):
                u = prob.u_fit[j] + direction * k * h
                if direction > 0 and u >= hi_b:
                    u, hit_bound = hi_b, True
                elif direction < 0 and u <= lo_b:
                    u, hit_bound = lo_b, True
                if u == us[-1]:
                    break                      # fit already sits at the bound
                p_pin = float(prob.to_physical(_set(prob.u_fit, j, u))[j])
                try:
                    if prob.n_active == 1:
                        c = prob.ssr(_set(prob.u_fit, j, u))
                    else:
                        r = prob.refit(prev, pin=j, pin_value=p_pin)
                        c = float(r.ssr)
                        prev = prob.active_from(r)
                except Exception:              # a model failure ends nothing: record it
                    c = np.nan
                    n_failed += 1
                us.append(u)
                cs.append(c)
                if np.isfinite(c):
                    chi2_ref = min(chi2_ref, c)
                crossed = np.isfinite(c) and c >= threshold(chi2_ref, j)
                if hit_bound:
                    break
                if crossed and (not full_grid or k >= half):
                    break
            per_dir[direction] = (np.array(us), np.array(cs), n_failed, hit_bound)
        walks[j] = per_dir

    # Reference minimum: the lowest value seen anywhere (the fit, unless a
    # pinned re-fit found a better point); threshold from it.
    chi2_min = chi2_ref
    s2 = chi2_min / dof
    thr0 = threshold(chi2_min)
    profiles = {}
    ci = np.empty((len(sel), 2))
    calibration = np.ones(len(sel))
    for row, j in enumerate(sel):
        name = prob.names[j]
        thr = threshold(chi2_min, j)
        tol = 1e-2 * (thr - chi2_min)
        if thr0 > chi2_min:
            calibration[row] = (thr - chi2_min) / (thr0 - chi2_min)
        ends_u, ends_p, status = [], [], []
        better = False
        n_failed = 0
        for direction in (-1, +1):
            us, cs, nf, hit_bound = walks[j][direction]
            n_failed += nf
            if np.any(cs[np.isfinite(cs)] < chi2_fit - tol):
                better = True
            uc = _crossing(us, cs, thr)
            if uc is not None:
                ends_u.append(uc)
                ends_p.append(float(prob.to_physical(_set(prob.u_fit, j, uc))[j]))
                status.append('closed')
            else:
                inf = direction * np.inf
                ends_u.append(inf)
                ends_p.append(inf)
                if len(us) > 1 and not np.isfinite(cs[1:]).any():
                    status.append('failed')
                elif hit_bound or len(us) == 1:
                    status.append('bound')
                else:
                    status.append('span')
        u_all = np.concatenate([walks[j][-1][0][::-1], walks[j][+1][0][1:]])
        c_all = np.concatenate([walks[j][-1][1][::-1], walks[j][+1][1][1:]])
        order = np.argsort(u_all, kind='stable')
        u_all, c_all = u_all[order], c_all[order]
        p_all = np.array([prob.to_physical(_set(prob.u_fit, j, u))[j] for u in u_all])
        if better:
            warnings.warn(
                f"profile_likelihood: a pinned re-fit of {name!r} found a lower sum of squares "
                f"than the fit ({chi2_min:.6g} < {chi2_fit:.6g}); the fit was not at the "
                "minimum. Intervals are referenced to the lower value; re-fit and repeat.",
                RuntimeWarning, stacklevel=2)
        profiles[name] = ParameterProfile(
            name=name, pfit=float(prob.p_fit[j]), grid=p_all, grid_u=u_all, chi2=c_all,
            ci=(ends_p[0], ends_p[1]), ci_u=(ends_u[0], ends_u[1]),
            status=(status[0], status[1]), better_minimum=better, n_failed=n_failed)
        ci[row] = ends_p
    return ProfileLikelihoodResult(
        profiles=profiles, pnames=[prob.names[j] for j in sel], ci=ci, level=level,
        chi2_min=chi2_min, s2=s2, delta_chi2=thr0 - chi2_min, inflation=inflation,
        n_data=prob.n_data, n_active=prob.n_active, calibration=calibration)


def _set(u, j, value):
    v = np.array(u, dtype=float, copy=True)
    v[j] = value
    return v


# -----------------------------------------------------------------------------
# Autocorrelation, effective sample size, block length
# -----------------------------------------------------------------------------

def _acf(x: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """Sample autocorrelation ``rho_k``, ``k = 0..max_lag`` (biased
    estimator, normalized by ``N`` and ``rho_0 = 1``), by FFT."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    x = x - x.mean()
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n] / n
    if acov[0] <= 0:
        out = np.zeros(n)
        out[0] = 1.0
    else:
        out = acov / acov[0]
    return out if max_lag is None else out[:max_lag + 1]


def effective_sample_size(residuals) -> float:
    """Effective number of independent residuals.

    ``N_eff = N / tau`` with the integrated autocorrelation time ``tau = 1 +
    2 * sum_{k>=1} rho_k``, estimated with Geyer's initial positive sequence
    [Geyer1992]_: the sums of adjacent pairs ``Gamma_m = rho_{2m} +
    rho_{2m+1}`` are accumulated while positive, which truncates the noisy
    tail of the sample autocorrelation without a tuning constant.

    Parameters
    ----------
    residuals : array_like
        Residuals (any shape; flattened in C order, so for 2-D data the
        autocorrelation runs along the last axis and across row ends).

    Returns
    -------
    float
        ``N_eff``, clipped to ``[1, N]``. ``N`` for white noise; about
        ``N (1 - rho) / (1 + rho)`` for AR(1) residuals with lag-1
        correlation ``rho``. Anti-correlated residuals (``tau < 1``) give
        ``N``: the correction never shrinks uncertainties.

    Examples
    --------
    >>> import numpy as np
    >>> from torchspin.fitstats import effective_sample_size
    >>> e = np.random.default_rng(0).standard_normal(4000)
    >>> 0.8 < effective_sample_size(e) / 4000 <= 1.0
    True
    """
    x = np.asarray(residuals, dtype=float).ravel()
    n = x.size
    if n < 4:
        return float(n)
    rho = _acf(x)
    tau = -1.0                                # tau = -rho_0 + 2 sum_m Gamma_m
    for m in range((n - 1) // 2):
        g = rho[2 * m] + rho[2 * m + 1]
        if g <= 0:
            break
        tau += 2.0 * g
    tau = max(tau, 1.0)
    return float(min(max(n / tau, 1.0), n))


def _politis_white_block_length(x: np.ndarray) -> int:
    """Automatic moving/circular block length of Politis & White (2004) with
    the Patton-Politis-White (2009) correction [Politis2004]_."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 8:
        return 1
    kn = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    b_max = int(np.ceil(min(3.0 * np.sqrt(n), n / 3.0)))
    c = 2.0
    rho = _acf(x, min(m_max, n - 1))
    acov0 = np.var(x)
    thresh = c * np.sqrt(np.log10(n) / n)
    insig = np.abs(rho[1:]) < thresh        # insig[k-1] for lag k
    m_hat = None
    for m in range(0, len(insig) - kn + 1):
        if insig[m:m + kn].all():
            m_hat = m
            break
    if m_hat is None:
        sig = np.flatnonzero(~insig)
        m_hat = int(sig.max()) + 1 if sig.size else 1
    if m_hat == 0:
        return 1                              # no significant autocorrelation at any lag
    M = min(2 * m_hat, len(rho) - 1)
    k = np.arange(-M, M + 1)
    t = np.abs(k) / M
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))
    R = acov0 * rho[np.abs(k)]
    G = np.sum(lam * np.abs(k) * R)
    g0 = np.sum(lam * R)
    D = (4.0 / 3.0) * g0 ** 2
    if D <= 0 or G == 0 or g0 <= acov0:
        # no positive persistence (long-run variance <= marginal variance):
        # iid resampling is then exact or conservative, and blocks only add noise
        return 1
    b = (2.0 * G ** 2 / D) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return int(max(1, min(int(np.ceil(b)), b_max)))


def _efold_block_length(x: np.ndarray) -> int:
    """``2 *`` the smallest lag at which the autocorrelation drops below 1/e."""
    rho = _acf(x)
    below = np.flatnonzero(rho[1:] < np.exp(-1.0))
    k = int(below[0]) + 1 if below.size else len(rho) // 2
    return max(1, 2 * k)


# -----------------------------------------------------------------------------
# Wald correction for correlated residuals
# -----------------------------------------------------------------------------

def correlation_corrected(result, residuals=None, n_eff: Optional[float] = None):
    """Wald uncertainties of an esfit result inflated for correlated residuals.

    Returns a copy of ``result`` whose ``cov`` is multiplied by ``N / N_eff``
    and whose ``pstd`` is multiplied by ``sqrt(N / N_eff)``, with ``ci95``
    rebuilt the way esfit builds it (``pfit +/- 1.96 * pstd``, in the
    optimizer coordinates and mapped back when ``result.transforms`` names
    the parameter). ``corr`` is unchanged.

    :func:`~torchspin.esfit` applies this correction itself unless
    ``FitOptions.correlated_noise=False``. The factor it applied is replaced,
    not applied twice, so this function is needed only for a fit made without
    it, or to use another ``n_eff``.

    Parameters
    ----------
    result : FitResult
        A fit with uncertainties (``pstd`` not ``None``).
    residuals : array_like, optional
        Residuals to estimate ``N_eff`` from. Default: ``result.residuals``
        (``fit - data``, whatever ``FitOptions.target`` was: the covariance
        already accounts for the correlation the target introduces).
    n_eff : float, optional
        Use this ``N_eff`` instead of estimating it.

    Returns
    -------
    FitResult
        A copy with ``pstd``, ``cov``, ``ci95`` and ``n_eff`` updated.

    Notes
    -----
    For residuals with autocorrelation ``rho_k`` the variance of a
    least-squares estimate is ``(J'J)^-1 J' Sigma J (J'J)^-1``. When the
    columns of ``J`` vary slowly over the correlation length, ``J' Sigma J
    ~= tau * sigma^2 J'J`` with ``tau = N / N_eff`` the integrated
    autocorrelation time, so the iid covariance is too small by the factor
    ``tau``. This is an approximation: it is accurate for broad lines sampled
    densely and overcorrects for parameters whose Jacobian columns oscillate
    on the scale of the correlation length. The moving-block bootstrap
    (:func:`residual_bootstrap`) does not need the assumption.
    """
    from torchspin import _fit_transforms as ft
    if result.pstd is None or result.cov is None:
        raise ValueError("result has no uncertainties; fit with compute_uncertainties=True")
    applied = _applied_inflation(result)
    if n_eff is None and residuals is None and isinstance(result.residuals, list):
        if applied > 1.0:
            return replace(result)               # corrected per block by esfit
        raise ValueError("correlation_corrected: for a global fit use FitOptions(correlated_noise=True) "
                         "or pass n_eff")
    if n_eff is None:
        r = np.asarray(result.residuals if residuals is None else residuals, dtype=float).ravel()
        n = r.size
        n_eff = effective_sample_size(r)
    else:
        n = int(result.n_data)
    n_eff = min(float(n_eff), float(n))
    factor = n / n_eff / applied
    out = replace(result, n_eff=float(result.n_data) * n_eff / n)
    out.pstd = np.asarray(result.pstd, dtype=float) * np.sqrt(factor)
    out.cov = np.asarray(result.cov, dtype=float) * factor
    tf = result.transforms or {}
    kinds = [tf.get(nm, 'linear') for nm in result.pnames]
    pfit = np.asarray(result.pfit, dtype=float)
    u = ft.forward(kinds, pfit)
    with np.errstate(divide='ignore', invalid='ignore'):
        su = out.pstd / ft.dp_du(kinds, pfit)
    out.ci95 = np.column_stack([ft.inverse(kinds, u - 1.96 * su), ft.inverse(kinds, u + 1.96 * su)])
    return out


# -----------------------------------------------------------------------------
# Moving-block residual bootstrap
# -----------------------------------------------------------------------------

@dataclass
class BootstrapResult:
    """Result of :func:`residual_bootstrap`.

    Parameters
    ----------
    pnames : list of str
        Active parameter names.
    samples : numpy.ndarray, shape (n_ok, n_active)
        Refitted parameters (physical units) of the successful replicates.
    ci : numpy.ndarray, shape (n_active, 2)
        Percentile confidence limits at ``level``.
    cov : numpy.ndarray, shape (n_active, n_active)
        Bootstrap covariance of ``samples``.
    pstd : numpy.ndarray, shape (n_active,)
        Square root of the diagonal of ``cov``.
    n_boot, n_failed : int
        Replicates requested; replicates whose re-fit raised or returned
        non-finite parameters (excluded from ``samples``).
    block_length : int
        Block length used (global fit: the longest of the data blocks').
    level : float
    """
    pnames: list
    samples: np.ndarray
    ci: np.ndarray
    cov: np.ndarray
    pstd: np.ndarray
    n_boot: int
    n_failed: int
    block_length: int
    level: float


def residual_bootstrap(
    result,
    data,
    model_fn: Callable,
    p0,
    vary=None,
    lb=None,
    ub=None,
    options=None,
    n_boot: int = 200,
    block_length: Union[None, int, str] = None,
    seed: Optional[int] = 0,
    level: float = 0.95,
) -> BootstrapResult:
    """Moving-block residual bootstrap of an esfit fit.

    Each replicate adds a block-resampled copy of the fit residuals to the
    fitted curve and re-fits it from ``pfit`` with the options of the
    original fit; the spread of the refitted parameters estimates their
    sampling distribution [Kunsch1989]_, [Davison1997]_.

    Parameters
    ----------
    result : FitResult
        The fit to analyze.
    data, model_fn, p0, vary, lb, ub, options
        The arguments of the :func:`~torchspin.esfit` call that produced
        ``result``. ``target='auto'`` is resolved once from the original data
        and kept for all replicates.
    n_boot : int, default 200
        Number of replicates.
    block_length : int, 'auto', 'efold' or None, default None
        Length of the resampled residual blocks. ``None``/``'auto'``: the
        automatic block length of Politis & White (2004, corrected 2009)
        [Politis2004]_ from the residual autocorrelation. ``'efold'``: twice
        the smallest lag at which the residual autocorrelation drops below
        ``1/e``. An int: that length; ``1`` is the iid residual bootstrap
        (for comparison only: it ignores serial correlation).
    seed : int or None, default 0
        Seed of the resampling generator.
    level : float, default 0.95
        Level of the percentile intervals.

    Returns
    -------
    BootstrapResult

    Notes
    -----
    Residuals ``e = data - fit`` are centered and scaled by ``sqrt(N / (N -
    n_active))`` (to undo the shrinkage of fitted residuals, [Davison1997]_
    sec. 6.2.3). A replicate is ``fit + e*`` with ``e*`` the concatenation of
    ``ceil(N / L)`` blocks ``e[s:s+L]`` with start ``s`` uniform on ``0..N-L``
    (moving blocks [Kunsch1989]_), cut to ``N`` points. Blocks keep the
    serial correlation of the residuals within lag ``L``; iid pointwise
    resampling (``L = 1``) destroys it and, for the correlated residuals of
    CW EPR spectra, gives intervals that are too narrow.

    The Politis-White rule picks ``L ~ (2 G^2 / D)^(1/3) N^(1/3)`` from a
    flat-top lag-window estimate of the residual spectrum, and ``L = 1`` when
    no autocorrelation of the residuals is significant (``|rho_k| < 2
    sqrt(log10(N) / N)`` for the first ``max(5, sqrt(log10 N))`` lags):
    long blocks on white residuals only add variance to the bootstrap
    estimate (the moving-block variance estimator has variance ``~ L / N``).
    It also gives ``L = 1`` when the lag-window long-run variance does not
    exceed the marginal variance (net negative autocorrelation), where the
    iid bootstrap is conservative and the rule's ``1 / D`` term would blow up.
    For AR(1)
    residuals with ``rho = 0.8`` and ``N = 400`` it gives ``L ~ 20``. The
    simpler ``'efold'`` rule gives ``L ~ 10`` there, which by the Bartlett
    bias of block variance estimates recovers only about 60 % of the
    variance of a sum of such residuals.

    Multi-dimensional data are flattened by esfit (C order), and blocks are
    taken along the flattened vector, i.e. along the last axis; a block can
    run across the end of one row into the next.

    With ``target='int'`` or ``'diff'`` the plain residuals are not what the
    fit minimized, so they still hold what a small change of the parameters
    could explain; that part is projected out before resampling (linearized
    at the fit), and the replicates are re-fitted with the same target.

    Global fits (``data`` a list of blocks, given exactly as to esfit, with
    the same ``FitOptions.weights``): the residuals of each data block are
    centered and resampled within that block, with its own automatic block
    length, so every replicate keeps each block's noise level, scale and
    baseline; ``block_length`` in the result is the longest one.

    Percentile intervals are invariant under the parameter transforms. The
    re-fits run sequentially.
    """
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2, got {n_boot}")
    prob = _FitProblem(result, data, model_fn, p0, vary, lb, ub, options)
    _, info = prob.evaluate(prob.u_fit)
    fit = np.asarray(info['fit'], dtype=float)
    if prob.plain:
        e = -np.asarray(info['residuals_raw'], dtype=float)     # data - fit
    else:
        # B184: with 'int'/'diff' (and block weights) the plain residuals are not
        # minimized and keep what the parameters could still explain; that is not noise
        e = -prob.noise_model()['noise']
    if not isinstance(block_length, (str, type(None))) and int(block_length) < 1:
        raise ValueError(f"block_length must be >= 1, got {block_length}")
    # one segment per data block (a single one without a global fit): residuals are
    # centered and resampled within their own block, which keeps each block's noise level
    segments = []
    for sl in prob.layout()[0]:
        e_b = e[sl]
        n_b = e_b.size
        e_b = (e_b - e_b.mean()) * np.sqrt(n_b / max(n_b - prob.n_active, 1))
        if block_length is None or block_length == 'auto':
            L_b = _politis_white_block_length(e_b)
        elif block_length == 'efold':
            L_b = _efold_block_length(e_b)
        else:
            L_b = int(block_length)
        L_b = min(L_b, n_b)
        segments.append((e_b, n_b, L_b, int(np.ceil(n_b / L_b))))
    L = max(seg[2] for seg in segments)
    rng = np.random.default_rng(seed)
    samples = []
    n_failed = 0
    for _ in range(n_boot):
        parts = []
        for e_b, n_b, L_b, n_blocks in segments:
            starts = rng.integers(0, n_b - L_b + 1, size=n_blocks)
            idx = (starts[:, None] + np.arange(L_b)[None, :]).ravel()[:n_b]
            parts.append(e_b[idx])
        y = fit + np.concatenate(parts)
        try:
            r = prob.refit(prob.p_fit, data=y)
            p = np.asarray(r.pfit, dtype=float)
            if not np.all(np.isfinite(p)):
                raise ValueError("non-finite parameters")
            samples.append(p)
        except Exception:
            n_failed += 1
    samples = np.array(samples).reshape(-1, prob.n_active)
    alpha = 1.0 - level
    if samples.shape[0] >= 2:
        ci = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0).T
        cov = np.atleast_2d(np.cov(samples.T))
    else:
        ci = np.full((prob.n_active, 2), np.nan)
        cov = np.full((prob.n_active, prob.n_active), np.nan)
    if n_failed:
        warnings.warn(f"residual_bootstrap: {n_failed} of {n_boot} re-fits failed",
                      RuntimeWarning, stacklevel=2)
    return BootstrapResult(
        pnames=list(prob.names), samples=samples, ci=ci, cov=cov,
        pstd=np.sqrt(np.maximum(np.diag(cov), 0.0)), n_boot=n_boot, n_failed=n_failed,
        block_length=L, level=level)


# -----------------------------------------------------------------------------
# MCMC (optional emcee)
# -----------------------------------------------------------------------------

@dataclass
class MCMCResult:
    """Result of :func:`mcmc`.

    Parameters
    ----------
    pnames : list of str
    chain : numpy.ndarray, shape (n_steps, n_walkers, n_active)
        Full chain in physical units (burn-in included).
    chain_u : numpy.ndarray
        The chain in optimizer coordinates (what the sampler moved in).
    log_prob : numpy.ndarray, shape (n_steps, n_walkers)
    samples : numpy.ndarray, shape (n_samples, n_active)
        Flattened post-burn-in (thinned) samples in physical units.
    acceptance_fraction : numpy.ndarray, shape (n_walkers,)
    autocorr_time : numpy.ndarray, shape (n_active,)
        Integrated autocorrelation time per parameter in steps (emcee's
        ``get_autocorr_time(quiet=True)`` after burn-in); emcee warns when the
        chain is shorter than 50 of them, and the estimate is then unreliable.
    ci : numpy.ndarray, shape (n_active, 2)
        Equal-tailed percentile intervals at ``level``.
    median : numpy.ndarray, shape (n_active,)
    sigma : float or numpy.ndarray
        Noise standard deviation of the likelihood (global fit: one per data
        block).
    burn, thin : int
    level : float
    """
    pnames: list
    chain: np.ndarray
    chain_u: np.ndarray
    log_prob: np.ndarray
    samples: np.ndarray
    acceptance_fraction: np.ndarray
    autocorr_time: np.ndarray
    ci: np.ndarray
    median: np.ndarray
    sigma: float
    burn: int
    thin: int
    level: float


class _LogProb:
    """Log-likelihood of independent Gaussian noise.

    ``sigma2`` a float: ``-ssr(u) / (2 sigma2)`` with the sum of squares esfit
    minimizes (single data set, ``target='fcn'``). ``sigma2`` an array (one
    variance per data block): ``-sum_b |r_b|^2 / (2 sigma2_b)`` over the plain
    residuals ``fit - data`` of the blocks with a positive weight (B184).
    """

    def __init__(self, prob: _FitProblem, sigma2):
        self.prob = prob
        self.sigma2 = sigma2
        self.per_block = np.ndim(sigma2) > 0

    def __call__(self, u):
        p = self.prob
        if np.any(u < p.lb_u) or np.any(u > p.ub_u) or not np.all(np.isfinite(u)):
            return -np.inf
        try:
            if self.per_block:
                r = np.asarray(p.evaluate(u)[1]['residuals_raw'], dtype=float)
                slices, _, weights = p.layout()
                s = sum(float(np.sum(r[sl] ** 2)) / s2
                        for sl, w, s2 in zip(slices, weights, self.sigma2) if w > 0)
                return -0.5 * s if np.isfinite(s) else -np.inf
            s = p.ssr(u)
        except Exception:
            return -np.inf
        return -0.5 * s / self.sigma2 if np.isfinite(s) else -np.inf


def mcmc(
    result,
    data,
    model_fn: Callable,
    p0,
    vary=None,
    lb=None,
    ub=None,
    options=None,
    sigma: Optional[float] = None,
    n_walkers: Optional[int] = None,
    n_steps: int = 2000,
    burn: Optional[int] = None,
    thin: int = 1,
    seed: Optional[int] = 0,
    level: float = 0.95,
    init_scale: float = 0.1,
    progress: bool = False,
) -> MCMCResult:
    """Sample the parameter posterior of an esfit fit with emcee.

    Uses the affine-invariant ensemble sampler of Goodman & Weare
    [Goodman2010]_ as implemented in ``emcee`` [ForemanMackey2013]_ (an
    optional dependency: ``pip install emcee``).

    Parameters
    ----------
    result, data, model_fn, p0, vary, lb, ub, options
        The fit and the arguments of the :func:`~torchspin.esfit` call that
        produced it.
    sigma : float or sequence of float, optional
        Noise standard deviation of the residuals ``fit - data`` (before any
        ``target`` transformation); for a global fit one value per data block,
        or one for all. Default: ``s = sqrt(ssr / (N - n_active))`` estimated
        from the fit (with ``target='int'``/``'diff'`` and for a global fit:
        from the plain residuals of each block, see Notes).
    n_walkers : int, optional
        Number of walkers; default ``max(16, 2 * n_active + 2)`` rounded up
        to even.
    n_steps : int, default 2000
        Steps per walker.
    burn : int, optional
        Steps discarded as burn-in; default ``n_steps // 4``.
    thin : int, default 1
        Keep every ``thin``-th post-burn-in step in ``samples``.
    seed : int or None, default 0
        Seed of the walker initialization and of the sampler.
    level : float, default 0.95
        Level of the percentile intervals.
    init_scale : float, default 0.1
        Walkers start at ``u_fit + init_scale * sigma_u * N(0, 1)``
        (``sigma_u`` from ``result.pstd``; ``1e-3 * max(|u|, 1)`` without it),
        clipped inside the bounds.
    progress : bool, default False
        emcee's progress bar.

    Returns
    -------
    MCMCResult

    Raises
    ------
    ImportError
        If ``emcee`` is not installed.

    Notes
    -----
    Log-likelihood ``-ssr(u) / (2 sigma^2)``, with ``ssr`` the sum of squares
    esfit minimizes (autoscale and baseline re-solved at each point, i.e.
    profiled, not marginalized). Prior: flat inside the bounds in the
    optimizer coordinates ``u`` (so flat in ``log10 p`` for a ``'log'``
    transform), zero outside; infinite bounds give an improper flat prior.
    With the default ``sigma`` the likelihood assumes independent residuals
    with the variance estimated from the fit; for correlated residuals the
    posterior is too narrow, by about ``sqrt(N / N_eff)``
    (:func:`effective_sample_size`); pass ``sigma`` scaled accordingly.

    With ``target='int'`` or ``'diff'``, and for a global fit (``data`` a
    list of blocks, given exactly as to esfit), the sum of squares esfit
    minimizes is not a log-likelihood: integrated or differentiated noise is
    correlated, and blocks differ in their noise. The likelihood is then
    that of the noise model itself, independent noise on the plain residuals
    with one variance per block: ``-sum_b |fit_b - data_b|^2 / (2
    sigma_b^2)`` over the blocks with a positive weight (scale and baseline
    per block, as in the fit). ``sigma_b`` is estimated from the plain
    residuals of the fit after removing what the parameters can still
    explain, and ``MCMCResult.sigma`` holds one value per block for a global
    fit. The posterior does not depend on ``target`` or on the weights, which
    only choose the point estimate: it is centered on the optimum of
    ``target='fcn'`` with inverse-variance weights, close to ``pfit`` on the
    scale of the uncertainties but not equal to it.
    """
    try:
        import emcee
    except ImportError as exc:     # pragma: no cover - depends on the environment
        raise ImportError(
            "torchspin.fitstats.mcmc needs the optional dependency 'emcee' "
            "(pip install emcee)") from exc
    prob = _FitProblem(result, data, model_fn, p0, vary, lb, ub, options)
    ndim = prob.n_active
    n_seg = len(prob.layout()[0])
    if sigma is not None and np.ndim(sigma) > 0 and np.size(sigma) != n_seg:
        raise ValueError(f"sigma must be one number or one per data block ({n_seg}), got {np.size(sigma)}")
    if prob.plain:
        if sigma is None:
            sigma2 = prob.ssr(prob.u_fit) / max(prob.n_data - ndim, 1)
        else:
            sigma2 = float(np.ravel(sigma)[0]) ** 2
    elif sigma is None:
        sigma2 = np.array(prob.noise_model()['sigma2'], dtype=float)
    else:
        sigma2 = np.broadcast_to(np.asarray(sigma, dtype=float).ravel() ** 2, (n_seg,)).copy()
    if not np.all(np.asarray(sigma2) > 0):
        raise ValueError("noise variance is zero; pass sigma explicitly")
    if n_walkers is None:
        n_walkers = max(16, 2 * ndim + 2)
    n_walkers = int(n_walkers) + (int(n_walkers) % 2)
    if n_walkers < 2 * ndim:
        raise ValueError(f"n_walkers must be >= 2 * n_active = {2 * ndim}")
    if burn is None:
        burn = n_steps // 4
    if not 0 <= burn < n_steps:
        raise ValueError(f"burn must be in [0, n_steps), got {burn}")
    rng = np.random.default_rng(seed)
    su = np.where(np.isfinite(prob.sigma_u) & (prob.sigma_u > 0), prob.sigma_u,
                  1e-3 * np.maximum(np.abs(prob.u_fit), 1.0))
    start = prob.u_fit + init_scale * su * rng.standard_normal((n_walkers, ndim))
    span = prob.ub_u - prob.lb_u
    margin = np.where(np.isfinite(span), 1e-9 * span, 0.0)
    start = np.clip(start, prob.lb_u + margin, prob.ub_u - margin)
    log_prob = _LogProb(prob, sigma2)
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob)
    sampler.random_state = np.random.RandomState(
        None if seed is None else int(seed)).get_state()
    sampler.run_mcmc(start, n_steps, progress=progress)
    chain_u = sampler.get_chain()
    chain = prob.to_physical(chain_u.reshape(-1, ndim)).reshape(chain_u.shape)
    flat_u = sampler.get_chain(discard=burn, thin=thin, flat=True)
    samples = prob.to_physical(flat_u)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tau = np.asarray(sampler.get_autocorr_time(discard=burn, quiet=True), dtype=float)
    alpha = 1.0 - level
    ci = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0).T
    return MCMCResult(
        pnames=list(prob.names), chain=chain, chain_u=chain_u,
        log_prob=sampler.get_log_prob(), samples=samples,
        acceptance_fraction=np.asarray(sampler.acceptance_fraction),
        autocorr_time=tau, ci=ci, median=np.median(samples, axis=0),
        sigma=(np.sqrt(sigma2) if prob.blocks is not None else float(np.sqrt(np.ravel(sigma2)[0]))),
        burn=int(burn), thin=int(thin), level=level)

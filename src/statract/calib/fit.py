"""Fit ``nll(theta)``: maximum likelihood and NUTS.

The caller writes ``nll`` in ``jax.numpy`` (usually from
:func:`statract.calib.forward_loglik`). Gradients and Hessians come from
automatic differentiation, so no step sizes for finite differences are
needed.

Work on an unconstrained scale (log rates, logit probabilities). Bounds in
:func:`fit_mle` are for safety; a standard error at a bound is not valid.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import norm

Objective = Callable[[jax.Array], jax.Array]
"""``f(theta) -> scalar`` written in ``jax.numpy``."""

Transform = Mapping[str, Callable[[np.ndarray], np.ndarray]]
"""``{name: f}`` applied to estimates and interval ends (for example ``np.exp``)."""


def _names(names: Sequence[str] | None, k: int) -> tuple[str, ...]:
    out = tuple(names) if names is not None else tuple(f"theta{i}" for i in range(k))
    if len(out) != k:
        raise ValueError(f"names has {len(out)} entries but theta has {k}")
    return out


@dataclass(frozen=True)
class MleResult:
    """Result of :func:`fit_mle`.

    Attributes:
        names: Parameter names.
        x: Estimates on the working scale.
        nll: ``nll`` at ``x``.
        hessian: Hessian of ``nll`` at ``x`` (``nan`` rows and columns for
            parameters in ``fixed``).
        cov: Inverse Hessian. Rows and columns of parameters the loss does
            not depend on are ``nan``; the rest is all ``nan`` if the Hessian
            of the other parameters is not positive definite.
        se: Standard errors, ``sqrt(diag(cov))``.
        at_bound: ``True`` where an estimate sits at a bound (its ``se`` is
            not valid).
        success: SciPy's convergence flag.
        message: SciPy's message.
        nit: Iterations.
        nfev: Evaluations of ``nll``.
    """

    names: tuple[str, ...]
    x: np.ndarray
    nll: float
    hessian: np.ndarray
    cov: np.ndarray
    se: np.ndarray
    at_bound: np.ndarray
    success: bool
    message: str
    nit: int
    nfev: int

    def table(self, *, level: float = 0.95, transform: Transform | None = None) -> pl.DataFrame:
        """Estimates with Wald intervals on the working scale, then transformed.

        Args:
            level: Interval level.
            transform: ``{name: f}``. ``f`` is applied to the estimate and to
                both interval ends, so intervals stay valid for monotone ``f``
                (``se`` stays on the working scale).
        """
        z = float(norm.ppf(0.5 + level / 2))
        lo, hi = self.x - z * self.se, self.x + z * self.se
        tf = dict(transform or {})
        est, lower, upper = [], [], []
        for i, n in enumerate(self.names):
            f = tf.get(n, lambda v: v)
            a, b = float(f(lo[i])), float(f(hi[i]))
            est.append(float(f(self.x[i])))
            lower.append(min(a, b))
            upper.append(max(a, b))
        return pl.DataFrame(
            {
                "name": list(self.names),
                "estimate": est,
                "se": self.se.tolist(),
                "lower": lower,
                "upper": upper,
                "at_bound": self.at_bound.tolist(),
            }
        )


def fit_mle(
    nll: Objective,
    x0: Sequence[float] | np.ndarray,
    *,
    names: Sequence[str] | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    method: str = "L-BFGS-B",
    options: dict | None = None,
    static: Callable[[np.ndarray], Hashable] | None = None,
    progress: str | os.PathLike | None = None,
    progress_every: float = 30.0,
    fixed: Mapping[int | str, float] | None = None,
    cache: dict | None = None,
    hessian: bool = True,
) -> MleResult:
    """Minimize ``nll`` with exact gradients; standard errors from the Hessian.

    Args:
        nll: Negative log-likelihood (or any loss) in ``jax.numpy``.
        x0: Start.
        names: Parameter names. Default ``theta0, theta1, ...``.
        bounds: Optional ``(low, high)`` per parameter, ``None`` for open.
        method: A ``scipy.optimize.minimize`` method that uses gradients.
        options: Passed to ``scipy.optimize.minimize``. For L-BFGS-B the
            default is ``{"ftol": 1e-14, "gtol": 1e-8, "maxiter": 2000}``,
            tighter than SciPy's. Exact gradients make the extra steps cheap,
            and SciPy's default can stop where the gradient is still clearly
            non-zero (a small error, but it shows in comparisons and in the
            Hessian).
        static: Optional. A host-side function of ``x`` returning a hashable
            setting (for example the ``steps`` of :func:`~statract.calib.propagate`,
            from :func:`~statract.calib.steps_for`). ``nll`` is then called as
            ``nll(x, static(x))`` and compiled once per distinct value. Use it
            when a structural choice depends on the parameters; a run-time
            switch inside ``jit`` makes gradients much slower. Runtime
            warnings from ``static`` are silenced at trial points and shown
            only for the final estimate.
        progress: Optional path of a progress file
            (:class:`statract.progress.ProgressFile`, name it
            ``<name>.progress.json``, the format ``kage progress`` reads): optimizer iterations, the best loss so far and
            the number of loss evaluations, rewritten every
            ``progress_every`` seconds. The optimizer has no known end, so
            the file has a count and no time left.
        progress_every: Seconds between writes of the progress file.
        fixed: Optional ``{name or index: value}``. These parameters are held
            at ``value`` and only the others are optimized. ``nll`` still
            takes the full vector, so the same compiled function serves fits
            with different fixed sets. Fixed parameters get ``se`` ``nan`` and
            ``nan`` rows and columns in ``hessian`` and ``cov``.
        cache: Optional dict that keeps the compiled functions between calls.
            Pass the same dict to repeated fits of the same ``nll`` (for
            example rounds of a fit done in stages) so JAX compiles once. A
            dict belongs to one ``nll``; passing it with another raises
            ``ValueError``.
        hessian: ``False`` skips the Hessian (``hessian``, ``cov`` and ``se``
            are ``nan``), for inner rounds whose standard errors are not
            used.

    Returns:
        :class:`MleResult`. ``cov`` is the inverse Hessian at the optimum.
        A parameter the loss does not depend on gets ``se`` ``nan`` and the
        others still get theirs; if the Hessian of the others is not positive
        definite, ``se`` is ``nan`` for the whole fit.
    """
    x_full = np.asarray(x0, dtype=float).copy()
    k_all = x_full.size
    labels = _names(names, k_all)
    fix_idx: dict[int, float] = {}
    for key, v in (fixed or {}).items():
        i = labels.index(key) if isinstance(key, str) else int(key)
        if not 0 <= i < k_all:
            raise ValueError(f"fixed index {key!r} is out of range")
        fix_idx[i] = float(v)
    for i, v in fix_idx.items():
        x_full[i] = v
    free = np.array([i for i in range(k_all) if i not in fix_idx], dtype=int)
    if free.size == 0:
        raise ValueError("every parameter is fixed")
    if bounds is not None:
        if len(bounds) != k_all:
            raise ValueError(f"bounds has {len(bounds)} entries but theta has {k_all}")
        bounds = [bounds[i] for i in free]
    x0 = x_full[free]
    k = free.size

    def full(x: np.ndarray) -> np.ndarray:
        out = x_full.copy()
        out[free] = x
        return out

    if cache is None:
        cache = {}
    owner = cache.setdefault("__nll__", nll)
    if owner is not nll:
        raise ValueError("cache was filled by another nll; use one cache per nll")

    def compiled(kind: str, x: np.ndarray, quiet: bool = True):
        x = full(x)
        if static is None:
            s = None
        elif quiet:
            # Trial points far from the optimum may ask for more steps than allowed (steps_for warns);
            # the line search backs off from them, so warn only about the final point below.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                s = static(x)
        else:
            s = static(x)
        if (kind, s) not in cache:
            f = nll if static is None else partial(_call_static, nll, s)
            cache[kind, s] = jax.jit(jax.value_and_grad(f) if kind == "vg" else _hvp(f))
        return cache[kind, s]

    def value_grad(x: np.ndarray):
        v, g = compiled("vg", x)(jnp.asarray(full(x)))
        return v, np.asarray(g, dtype=float)[free]

    best = [np.inf]
    nfev = [0]
    pf = None
    if progress is not None:
        from statract.progress import ProgressFile

        pf = ProgressFile(progress, total=None, job=f"MLE {method}", every=progress_every, info={"k": k})
        pf.update(0, phase="compile", force=True)

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        nfev[0] += 1
        v, g = value_grad(x)
        v = float(v)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            # A trial point where the loss breaks down (overflow, nan). SciPy's line search stops on
            # inf, so return a large finite value instead: it then backs off to a shorter step.
            ref = best[0] if np.isfinite(best[0]) else 0.0
            return ref + 1e6 * (1.0 + abs(ref)), np.zeros(k)
        best[0] = min(best[0], v)
        return v, g

    if options is None:
        options = {"ftol": 1e-14, "gtol": 1e-8, "maxiter": 2000} if method.upper() == "L-BFGS-B" else {}
    callback = None
    if pf is not None:
        it = [0]

        def callback(*_args) -> None:
            it[0] += 1
            pf.update(it[0], phase="optimize", best_loss=best[0], nfev=nfev[0])

    try:
        res = minimize(fun, x0, jac=True, method=method, bounds=bounds, options=options, callback=callback)
    except BaseException as exc:
        if pf is not None:
            pf.finish("failed", error=type(exc).__name__)
        raise
    if pf is not None:
        pf.update(int(getattr(res, "nit", 0)), phase="hessian", force=True, best_loss=float(res.fun), nfev=nfev[0])
    x = np.asarray(res.x, dtype=float)
    # Column by column (Hessian-vector products): jax.hessian pushes all k directions through the
    # backward pass at once and can run out of memory on large likelihoods.
    h, cov = np.full((k_all, k_all), np.nan), np.full((k_all, k_all), np.nan)
    se = np.full(k_all, np.nan)
    if hessian:
        hvp = compiled("hess", x, quiet=False)
        xf = jnp.asarray(full(x))
        eye = np.zeros((k, k_all))
        eye[np.arange(k), free] = 1.0
        hf = np.stack([np.asarray(hvp(xf, jnp.asarray(e)), dtype=float)[free] for e in eye], axis=1)
        hf = (hf + hf.T) / 2
        covf, sef = _inverse_hessian(hf)
        h[np.ix_(free, free)], cov[np.ix_(free, free)], se[free] = hf, covf, sef
    if pf is not None:
        pf.finish("done", best_loss=float(res.fun), nfev=nfev[0], success=bool(res.success))
    at_bound = np.zeros(k_all, dtype=bool)
    if bounds is not None:
        for j, (lo, hi) in enumerate(bounds):
            tol = 1e-8 * max(1.0, abs(x[j]))
            at_bound[free[j]] = (lo is not None and x[j] - lo <= tol) or (hi is not None and hi - x[j] <= tol)
    return MleResult(
        names=labels,
        x=full(x),
        nll=float(res.fun),
        hessian=h,
        cov=cov,
        se=se,
        at_bound=at_bound,
        success=bool(res.success),
        message=str(res.message),
        nit=int(getattr(res, "nit", -1)),
        nfev=int(getattr(res, "nfev", -1)),
    )


def _inverse_hessian(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Covariance and SE from the Hessian.

    Parameters the loss does not depend on (a zero row and column) get ``nan``
    and are left out, so the others still get standard errors. If what is left
    is not positive definite, everything is ``nan``.
    """
    k = h.shape[0]
    cov = np.full((k, k), np.nan)
    se = np.full(k, np.nan)
    scale = max(float(np.max(np.abs(h))), 1e-300)
    keep = np.max(np.abs(h), axis=1) > 1e-12 * scale
    if not keep.any():
        return cov, se
    sub = h[np.ix_(keep, keep)]
    try:
        np.linalg.cholesky(sub)
    except np.linalg.LinAlgError:
        return cov, se
    c = np.linalg.inv(sub)
    cov[np.ix_(keep, keep)] = c
    se[keep] = np.sqrt(np.diag(c))
    return cov, se


def _hvp(f: Callable) -> Callable:
    def hvp(x: jax.Array, v: jax.Array) -> jax.Array:
        return jax.jvp(jax.grad(f), (x,), (v,))[1]

    return hvp


def _nuts_stepwise(
    kernel, init: np.ndarray, seed: int, num_warmup: int, num_samples: int, progress: Path, every: float,
) -> tuple[np.ndarray, int]:
    """Run NUTS chains one iteration per Python call, writing a progress file.

    Same keys, start and kernel as ``MCMC.run`` with ``chain_method="sequential"``.
    """
    from statract.progress import ProgressFile

    num_chains, k = init.shape
    keys = jax.random.split(jax.random.PRNGKey(seed), num_chains) if num_chains > 1 else [jax.random.PRNGKey(seed)]
    per_chain = num_warmup + num_samples
    draws = np.full((num_chains, num_samples, k), np.nan)
    div = 0
    partial_path = progress.with_name(progress.name.removesuffix(".json").removesuffix(".progress") + ".partial.npz")
    last_partial = [-np.inf]

    def save_partial(c: int, n: int) -> None:
        tmp = partial_path.with_name(f".{partial_path.name}.{os.getpid()}.tmp.npz")
        np.savez(tmp, draws=draws, chain=c, n=n)
        os.replace(tmp, partial_path)
        last_partial[0] = time.time()

    job = f"NUTS {num_chains} chain(s) x {num_warmup}+{num_samples}"
    with ProgressFile(progress, total=num_chains * per_chain, job=job, every=every,
                      info={"k": k, "seed": seed, "num_warmup": num_warmup, "num_samples": num_samples}) as pf:
        step = None
        for c in range(num_chains):
            pf.update(c * per_chain, phase=f"chain {c + 1}/{num_chains} compile", force=True)
            state = kernel.init(keys[c], num_warmup, jnp.asarray(init[c]), model_args=(), model_kwargs={})
            if step is None:
                step = jax.jit(lambda s: kernel.sample(s, (), {}))
            for i in range(per_chain):
                state = step(state)
                warm = i < num_warmup
                if not warm:
                    j = i - num_warmup
                    draws[c, j] = np.asarray(state.z, dtype=float)
                    div += int(state.diverging)
                pf.update(
                    c * per_chain + i + 1,
                    phase=f"chain {c + 1}/{num_chains} {'warmup' if warm else 'sampling'}",
                    step_size=float(state.adapt_state.step_size),
                    divergences=div,
                    tree_steps=int(state.num_steps),
                )
                if not warm and time.time() - last_partial[0] >= every:
                    save_partial(c, i - num_warmup + 1)
            save_partial(c, num_samples)
    return draws, div


def _call_static(nll: Callable, s: Hashable, x: jax.Array) -> jax.Array:
    return nll(x, s)


@dataclass(frozen=True)
class NutsResult:
    """Result of :func:`fit_nuts`.

    Attributes:
        names: Parameter names.
        draws: Posterior draws on the working scale, ``(chains, draws, k)``.
        divergences: Number of divergent transitions (0 is the goal).
        extra: Reserved for extra output.
    """

    names: tuple[str, ...]
    draws: np.ndarray
    divergences: int
    extra: dict = field(default_factory=dict)

    def to_frame(self, *, transform: Transform | None = None) -> pl.DataFrame:
        """One row per draw (``chain``, ``draw``, then parameters).

        Pass the parameter columns to :func:`statract.cea.run_psa` as
        ``param_draws``.
        """
        c, d, _ = self.draws.shape
        tf = dict(transform or {})
        data: dict[str, np.ndarray] = {
            "chain": np.repeat(np.arange(c), d),
            "draw": np.tile(np.arange(d), c),
        }
        for i, n in enumerate(self.names):
            v = self.draws[:, :, i].reshape(-1)
            data[n] = np.asarray(tf[n](v)) if n in tf else v
        return pl.DataFrame(data)

    def summary(self, *, transform: Transform | None = None) -> pl.DataFrame:
        """Posterior mean, sd, 2.5 / 50 / 97.5 % quantiles, ESS and R-hat."""
        from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

        tf = dict(transform or {})
        rows = []
        for i, n in enumerate(self.names):
            raw = self.draws[:, :, i]
            v = np.asarray(tf[n](raw)) if n in tf else raw
            q = np.quantile(v, [0.025, 0.5, 0.975])
            rows.append(
                {
                    "name": n,
                    "mean": float(v.mean()),
                    "sd": float(v.std(ddof=1)),
                    "q2.5": float(q[0]),
                    "median": float(q[1]),
                    "q97.5": float(q[2]),
                    "ess": float(effective_sample_size(raw)),
                    "r_hat": float(split_gelman_rubin(raw)) if raw.shape[1] >= 4 else float("nan"),
                }
            )
        return pl.DataFrame(rows)


def fit_nuts(
    nll: Objective,
    x0: Sequence[float] | np.ndarray,
    *,
    log_prior: Objective | None = None,
    names: Sequence[str] | None = None,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    seed: int = 0,
    init_jitter: float = 0.01,
    dense_mass: bool = True,
    target_accept_prob: float = 0.8,
    progress_bar: bool = False,
    progress: str | os.PathLike | None = None,
    progress_every: float = 30.0,
) -> NutsResult:
    """Sample ``exp(-nll(theta) + log_prior(theta))`` with NUTS (NumPyro).

    ``nll`` is called with ``theta`` only. Unlike :func:`fit_mle` there is no
    ``static=``, so a model that picks ``steps`` on the host runs with its
    default ``steps`` here; check that it is accurate over the posterior.

    Args:
        nll: Negative log-likelihood in ``jax.numpy``, on an unconstrained
            scale.
        x0: Start (the MLE is a good choice).
        log_prior: Log prior density on the same scale. Default flat.
        names: Parameter names.
        num_warmup: Warm-up iterations per chain (step size and mass matrix
            adaptation).
        num_samples: Kept draws per chain.
        num_chains: Chains, run one after another.
        seed: Random seed.
        init_jitter: Standard deviation of noise added to ``x0`` for each
            chain.
        dense_mass: Adapt a full mass matrix. Good when the posterior is
            close to a (correlated) normal. On a curved ridge (for example
            a weakly identified pair) one full matrix cannot fit everywhere
            and gives divergences and a small effective sample size; then
            try ``False``.
        target_accept_prob: NUTS target acceptance.
        progress_bar: Show NumPyro's progress bar.
        progress: Optional path of a progress file
            (:class:`statract.progress.ProgressFile`, name it
            ``<name>.progress.json``, the format ``kage progress`` reads). The chains are then stepped one iteration
            at a time from Python (the same kernel, keys and start as
            without it, so the draws are the same), and every
            ``progress_every`` seconds the file gets the iteration, the
            phase (warmup / sampling), the step size and the divergences so
            far. The kept draws so far go to ``<name>.partial.npz``
            (``draws`` (chains, n, k), ``chain``, ``n``), so a run that dies
            still leaves them. Use it when an iteration takes a second or
            more; for fast models the per-iteration call adds overhead.
        progress_every: Seconds between writes of the progress file.

    Returns:
        :class:`NutsResult`. Warns (``RuntimeWarning``) when there are
        divergent transitions.
    """
    from numpyro.infer import MCMC, NUTS

    x0 = np.asarray(x0, dtype=float)
    k = x0.size
    labels = _names(names, k)

    def potential(theta: jax.Array) -> jax.Array:
        v = nll(theta)
        if log_prior is not None:
            v = v - log_prior(theta)
        return v

    kernel = NUTS(potential_fn=potential, dense_mass=dense_mass, target_accept_prob=target_accept_prob)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=progress_bar,
    )
    rng = np.random.default_rng(seed)
    init = x0 + init_jitter * rng.standard_normal((num_chains, k))
    if progress is None:
        init_params = jnp.asarray(init if num_chains > 1 else init[0])
        mcmc.run(jax.random.PRNGKey(seed), init_params=init_params, extra_fields=("diverging",))
        draws = np.asarray(mcmc.get_samples(group_by_chain=True), dtype=float).reshape(num_chains, num_samples, k)
        div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    else:
        draws, div = _nuts_stepwise(
            kernel, init, seed, num_warmup, num_samples, Path(progress), progress_every,
        )
    if div > 0:
        warnings.warn(
            f"{div} divergent transitions: the draws may be biased. Try target_accept_prob=0.95, "
            f"dense_mass={not dense_mass}, or a better scale for the parameters.",
            RuntimeWarning,
            stacklevel=2,
        )
    return NutsResult(names=labels, draws=draws, divergences=div)

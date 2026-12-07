"""Calibration of hidden multi-state models with automatic differentiation.

Modules
-------
ctmc
    Generator matrices, transition probabilities ``exp(Q t)``, and
    ``propagate`` for moving distributions with per-row rates.
hmm
    Exam matrices (detection, resection) and the forward log-likelihood of
    exam series.
sim
    Simulate exam series from known values, to check that a fit recovers
    them.
fit
    Maximum likelihood with exact gradients and Hessian standard errors, and
    Bayesian calibration with NUTS.

The disease model (states, rates, references) stays outside this package: the
caller writes ``nll(theta)`` from these building blocks and passes it to
:func:`fit_mle` or :func:`fit_nuts`.

Needs the ``calib`` extra (JAX and NumPyro). Importing this package turns on
64-bit floats in JAX (``jax_enable_x64``), because likelihoods summed over
thousands of people lose precision in 32 bits.
"""

from __future__ import annotations

try:
    import jax
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "statract.calib needs JAX. Install the extra: pip install 'statract[calib]'"
    ) from exc

jax.config.update("jax_enable_x64", True)

from statract.calib.ctmc import (
    generator,
    propagate,
    steps_for,
    transition,
    unique_times,
)
from statract.calib.fit import MleResult, NutsResult, fit_mle, fit_nuts
from statract.calib.hmm import (
    exam_matrices,
    forward_loglik,
    length_buckets,
    pad_series,
    split_gaps,
)
from statract.calib.sim import simulate_exams

__all__ = [
    "MleResult",
    "NutsResult",
    "exam_matrices",
    "fit_mle",
    "fit_nuts",
    "forward_loglik",
    "generator",
    "length_buckets",
    "pad_series",
    "propagate",
    "simulate_exams",
    "split_gaps",
    "steps_for",
    "transition",
    "unique_times",
]

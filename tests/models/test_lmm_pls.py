"""Gaussian LMM by profiled (RE)ML (engine="pls"), against lme-python and finite differences.

The R comparisons (lmer) are in tests/r_oracle/test_edge_cases.py and the STAR benchmark.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statract import fit_mixed
from statract.models import _lmm_pls


def _frame(seed: int = 0, groups: int = 60, per: int = 5) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), per)
    t = np.tile(np.arange(per, dtype=float), groups)
    x = rng.normal(size=g.size)
    w = rng.normal(size=g.size)
    b0, b1, b2 = rng.normal(0, 2, groups), rng.normal(0, 0.7, groups), rng.normal(0, 0.4, groups)
    y = 1 + 0.5 * t + x + b0[g] + b1[g] * t + b2[g] * w + rng.normal(0, 1, g.size)
    return pl.DataFrame({"y": y, "t": t, "x": x, "w": w, "g": [f"s{v:03d}" for v in g]})


@pytest.mark.parametrize("reml", [True, False])
def test_gradient_matches_finite_differences(reml: bool) -> None:
    rng = np.random.default_rng(3)
    n_groups = 50
    g = np.repeat(np.arange(n_groups), 4)
    x = np.column_stack([np.ones(g.size), rng.normal(size=(g.size, 2))])
    z = np.column_stack([np.ones(g.size), x[:, 1], rng.normal(size=g.size)])
    y = rng.normal(size=g.size)
    s = _lmm_pls._Sums(x, z, y, g, n_groups)
    theta = np.array([0.8, 0.3, -0.2, 0.5, 0.1, 0.4])
    got = _lmm_pls._gradient(theta, _lmm_pls._parts(theta, s), s, reml)
    h = 1e-6

    def dev(th):
        return _lmm_pls._deviance(_lmm_pls._parts(th, s), s, reml)

    want = np.array([(dev(theta + h * e) - dev(theta - h * e)) / (2 * h) for e in np.eye(theta.size)])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "formula",
    ["y ~ t + x + (1 | g)", "y ~ t + x + (1 + t | g)", "y ~ t + x + w + (1 + t + w | g)", "y ~ t + x + (0 + t | g)"],
)
@pytest.mark.parametrize("method", ["reml", "ml"])
def test_matches_lme_python(formula: str, method: str) -> None:
    data = _frame()
    pls = fit_mixed(data, formula, method=method)
    lme = fit_mixed(data, formula, method=method, engine="lme")
    assert pls.engine == "pls" and lme.engine == "lme"
    assert pls.names == lme.names
    # Ours reaches at least lme-python's optimum.
    assert pls.log_likelihood >= lme.log_likelihood - 1e-7
    se = np.sqrt(np.diag(lme.covariance))
    np.testing.assert_allclose(pls.coefficients, lme.coefficients, atol=1e-4 * se.max())
    np.testing.assert_allclose(np.sqrt(np.diag(pls.covariance)), se, rtol=1e-4)
    np.testing.assert_allclose(pls.group_covariance, lme.group_covariance, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(pls.residual_variance, lme.residual_variance, rtol=1e-4)
    ours = pls.random_effects().sort("group")
    theirs = lme.random_effects().sort("group")
    assert ours.columns == theirs.columns
    np.testing.assert_allclose(ours["blup"].to_numpy(), theirs["blup"].to_numpy(), atol=1e-3)


def test_group_variance_on_the_boundary() -> None:
    data = _frame(seed=1)
    # Remove the group means: the group variance is 0.
    data = data.with_columns(y=pl.col("x") + pl.col("y") - pl.col("y").mean().over("g"))
    fit = fit_mixed(data, "y ~ x + (1 | g)")
    assert fit.group_covariance[0, 0] == 0.0
    assert fit.converged


def test_engine_choice() -> None:
    data = _frame()
    with pytest.raises(ValueError, match="Gaussian"):
        fit_mixed(data, "y ~ t + (1 | g)", family="poisson", engine="pls")
    with pytest.raises(ValueError, match="engine must be"):
        fit_mixed(data, "y ~ t + (1 | g)", engine="nope")

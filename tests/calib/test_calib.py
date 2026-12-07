"""Tests for statract.calib on a three-state example with a known truth.

States: 0 normal, 1 lesion, 2 cancer (absorbing, always seen). Rates: normal
-> lesion ``lam``, lesion -> cancer ``mu`` (fixed). An exam finds a lesion
with probability ``d`` and removes it. Everyone is cancer-free at age 60
(after 10 years from an all-normal start), has exam 1 at 60 and exam 2 after
``g`` = 1..5 years. ``y2 = 2`` means cancer before exam 2.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit, logit

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")

import jax.numpy as jnp

from statract.calib import (
    exam_matrices,
    fit_mle,
    fit_nuts,
    forward_loglik,
    generator,
    pad_series,
    propagate,
    simulate_exams,
    split_gaps,
    steps_for,
    transition,
    unique_times,
)

MU, T0 = 0.01, 10.0
EDGES = [(0, 1), (1, 2)]


# ---------- closed-form reference (numpy) ----------
def _p00(lam, t):
    return np.exp(-lam * t)


def _p01(lam, mu, t):
    x = (lam - mu) * t
    return lam * t * np.exp(-mu * t) * (-np.expm1(-x) / x)


def _p11(mu, t):
    return np.exp(-mu * t)


def _loglik_closed(lam, d, y1, y2, g, mu=MU):
    a, b = _p00(lam, T0), _p01(lam, mu, T0)
    pi = b / (a + b)
    pr1 = d * pi
    q = (1 - y1) * pi * (1 - d) / (1 - pi * d)
    les = (1 - q) * _p01(lam, mu, g) + q * _p11(mu, g)
    can = 1 - (1 - q) * (_p00(lam, g) + _p01(lam, mu, g)) - q * _p11(mu, g)
    f2 = d * les
    l1 = y1 * np.log(pr1) + (1 - y1) * np.log(1 - pr1)
    e1, e2 = (y2 == 1) * 1.0, (y2 == 2) * 1.0
    return l1 + e1 * np.log(f2) + e2 * np.log(can) + (1 - e1 - e2) * np.log(1 - f2 - can)


def _simulate(n=3000, lam=0.02, d=0.6, mu=MU, seed=10):
    rng = np.random.default_rng(seed)
    g = rng.integers(1, 6, n).astype(float)
    a, b = _p00(lam, T0), _p01(lam, mu, T0)
    les = rng.random(n) < b / (a + b)
    y1 = les & (rng.random(n) < d)
    les = les & ~y1
    t_onset = np.where(les, 0.0, rng.exponential(1 / lam, n))
    t_cancer = t_onset + rng.exponential(1 / mu, n)
    cancer = t_cancer < g
    found2 = (t_onset < g) & ~cancer & (rng.random(n) < d)
    y2 = np.where(cancer, 2, found2.astype(int))
    return y1.astype(int), y2, g


# ---------- the same model with statract.calib ----------
def _model_nll(data):
    y1, y2, g = data
    y = jnp.asarray(np.stack([y1, y2], axis=1))
    gap_values, gap_index = unique_times(np.stack([np.zeros_like(g), g], axis=1))

    def loglik(theta):
        lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
        q = generator(3, EDGES, jnp.stack([lam, jnp.asarray(MU)]))
        start = transition(q, T0)[0]
        p0 = start.at[2].set(0.0)  # cancer-free at 60
        trans = transition(q, gap_values)[gap_index]  # (N, 2, 3, 3); gap 0 gives the identity
        em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})
        return forward_loglik(p0, trans, em, y, reset=rs)

    return loglik, lambda theta: -loglik(theta).sum()


def test_generator_and_transition_match_scipy() -> None:
    q = generator(3, EDGES, jnp.array([0.02, 0.01]))
    np.testing.assert_allclose(np.asarray(q).sum(axis=1), 0.0, atol=1e-15)
    ref = expm(np.asarray(q) * 7.5)
    np.testing.assert_allclose(np.asarray(transition(q, 7.5)), ref, rtol=1e-12)
    batch = transition(q, jnp.array([[1.0, 2.0], [3.0, 0.0]]))
    assert batch.shape == (2, 2, 3, 3)
    np.testing.assert_allclose(np.asarray(batch[1, 1]), np.eye(3), atol=1e-15)
    np.testing.assert_allclose(np.asarray(batch[0, 1]), expm(np.asarray(q) * 2.0), rtol=1e-12)


def test_transition_methods_and_propagate() -> None:
    rng = np.random.default_rng(0)
    edges = [(0, 1), (0, 4), (1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6)]
    rates = jnp.asarray(rng.uniform(0, 0.4, (50, 8)))
    q = generator(7, edges, rates)
    t = jnp.asarray(rng.uniform(0.1, 3.0, 50))
    pade = transition(q, t, method="pade")
    np.testing.assert_allclose(np.asarray(transition(q, t)), np.asarray(pade), atol=1e-13)
    # Large norm: many squarings.
    big = transition(q, 200.0)
    np.testing.assert_allclose(np.asarray(big), np.asarray(transition(q, 200.0, method="pade")), atol=1e-10)
    p = jnp.asarray(rng.dirichlet(np.ones(7), 50))
    ref = jnp.einsum("bs,bst->bt", p, transition(q, 0.8, method="pade"))
    np.testing.assert_allclose(np.asarray(propagate(p, 7, edges, rates, 0.8)), np.asarray(ref), atol=1e-14)
    # Large rates: split into steps_for(...) steps; accurate, and the gradient is finite.
    big_rates = rates.at[3, 0].set(25.0).at[7, 2].set(4.6)
    ref = jnp.einsum("bs,bst->bt", p, transition(generator(7, edges, big_rates), 1.0, method="pade"))
    n = steps_for(big_rates, 1.0, edges)
    assert n == 32 and steps_for(rates, 1.0, edges) == 1
    got = propagate(p, 7, edges, big_rates, 1.0, order=14, steps=n)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-12)
    g = jax.grad(lambda r: propagate(p, 7, edges, r, 1.0, order=14, steps=n)[:, 3].sum())(big_rates)
    assert np.isfinite(np.asarray(g)).all()


def test_unique_times() -> None:
    t = np.array([[0.0, 2.0004], [2.0, 0.0]])
    values, index = unique_times(t, decimals=3)
    np.testing.assert_allclose(values, [0.0, 2.0])
    np.testing.assert_array_equal(index, [[0, 1], [1, 0]])


def test_exam_matrices() -> None:
    em, rs = exam_matrices(3, {1: (0.6, 1)}, certain={2: 2})
    np.testing.assert_allclose(np.asarray(em), [[1, 0, 0], [0.4, 0.6, 0], [0, 0, 1]])
    np.testing.assert_allclose(np.asarray(rs[1]), [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(np.asarray(rs[0]), np.eye(3))
    with pytest.raises(ValueError):
        exam_matrices(3, {1: (0.5, 0)})


def test_forward_matches_closed_form() -> None:
    data = _simulate(n=400, seed=3)
    loglik, _ = _model_nll(data)
    for lam, d in [(0.02, 0.6), (0.05, 0.3), (0.008, 0.9)]:
        got = np.asarray(loglik(jnp.array([np.log(lam), logit(d)])))
        np.testing.assert_allclose(got, _loglik_closed(lam, d, *data), rtol=1e-10)


def test_mask_and_weight() -> None:
    data = _simulate(n=50, seed=4)
    loglik, _ = _model_nll(data)
    theta = jnp.array([np.log(0.02), logit(0.6)])
    full = np.asarray(loglik(theta))
    y1, y2, g = data
    lam, d = 0.02, 0.6
    q = generator(3, EDGES, jnp.array([lam, MU]))
    p0 = transition(q, T0)[0].at[2].set(0.0)
    em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})
    # Pad a third exam that must change nothing.
    y = jnp.asarray(np.stack([y1, y2, np.full_like(y1, 7)], axis=1))
    gap = jnp.asarray(np.stack([np.zeros_like(g), g, np.ones_like(g)], axis=1))
    mask = np.ones(y.shape, dtype=bool)
    mask[:, 2] = False
    padded = forward_loglik(p0, transition(q, gap), em, y, reset=rs, mask=mask)
    np.testing.assert_allclose(np.asarray(padded), full, rtol=1e-12)
    # Weight 0 on exam 1 leaves only log P(y2 | y1).
    w = np.ones(y.shape)
    w[:, 0] = 0.0
    # A function that moves the distributions gives the same result.
    tr = transition(q, gap)

    def move(alpha, k):
        return jnp.einsum("ns,nst->nt", alpha, tr[:, k])

    np.testing.assert_allclose(
        np.asarray(forward_loglik(p0, move, em, y, reset=rs, mask=mask)), full, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(
            forward_loglik(p0, lambda a, t: jnp.einsum("ns,nst->nt", a, t), em, y, reset=rs, mask=mask, trans_xs=tr)
        ),
        full,
        rtol=1e-12,
    )
    # Per-person, per-exam emission and reset arrays give the same result.
    em_nk = jnp.broadcast_to(em, (*y.shape, *em.shape))
    rs_nk = jnp.broadcast_to(rs, (*y.shape, *rs.shape))
    np.testing.assert_allclose(
        np.asarray(forward_loglik(p0, transition(q, gap), em_nk, y, reset=rs_nk, mask=mask)), full, rtol=1e-12
    )
    part = forward_loglik(p0, transition(q, gap), em, y, reset=rs, mask=mask, weight=w)
    l1 = np.asarray(forward_loglik(p0, transition(q, gap[:, :1]), em, y[:, :1], reset=rs))
    np.testing.assert_allclose(np.asarray(part), full - l1, rtol=1e-10, atol=1e-12)


def test_pad_series() -> None:
    frame = pl.DataFrame(
        {"pid": [2, 1, 2, 1, 1], "age": [61.0, 60.0, 60.0, 63.0, 66.5], "y": [1, 0, 0, 1, 2], "entry": [50.0] * 5}
    )
    out = pad_series(frame, id="pid", time="age", obs="y", entry="entry")
    assert out["id"].tolist() == [1, 2]
    np.testing.assert_array_equal(out["y"], [[0, 1, 2], [0, 1, 0]])
    np.testing.assert_allclose(out["gap"], [[10.0, 3.0, 3.5], [10.0, 1.0, 0.0]])
    np.testing.assert_array_equal(out["mask"], [[True, True, True], [True, True, False]])


def test_fit_mle_matches_closed_form_fit() -> None:
    data = _simulate()
    _, nll = _model_nll(data)
    start = [np.log(0.035), logit(0.35)]
    res = fit_mle(nll, start, names=["log_lam", "logit_d"])
    assert res.success

    def ref_nll(th):
        return -_loglik_closed(np.exp(th[0]), expit(th[1]), *data).sum()

    ref = minimize(ref_nll, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 5000})
    np.testing.assert_allclose(res.x, ref.x, atol=1e-5)
    assert abs(res.nll - ref.fun) < 1e-6
    # Hessian SE against a finite-difference Hessian of the closed form.
    h, eps = np.zeros((2, 2)), 1e-4
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * eps, np.eye(2)[j] * eps
            h[i, j] = (
                ref_nll(res.x + ei + ej) - ref_nll(res.x + ei - ej) - ref_nll(res.x - ei + ej) + ref_nll(res.x - ei - ej)
            ) / (4 * eps * eps)
    np.testing.assert_allclose(res.se, np.sqrt(np.diag(np.linalg.inv(h))), rtol=1e-3)
    tab = res.table(transform={"log_lam": np.exp, "logit_d": expit})
    lam_row = tab.filter(pl.col("name") == "log_lam").row(0, named=True)
    d_row = tab.filter(pl.col("name") == "logit_d").row(0, named=True)
    assert lam_row["lower"] < 0.02 < lam_row["upper"]
    assert d_row["lower"] < 0.6 < d_row["upper"]


def test_fit_nuts_agrees_with_mle() -> None:
    data = _simulate()
    _, nll = _model_nll(data)
    mle = fit_mle(nll, [np.log(0.035), logit(0.35)], names=["log_lam", "logit_d"])
    post = fit_nuts(nll, mle.x, names=mle.names, num_warmup=300, num_samples=400, num_chains=2, seed=1)
    assert post.draws.shape == (2, 400, 2)
    s = post.summary()
    # Flat prior and n = 3000: posterior close to normal around the MLE.
    np.testing.assert_allclose(s["mean"].to_numpy(), mle.x, atol=0.5 * mle.se.max())
    np.testing.assert_allclose(s["sd"].to_numpy(), mle.se, rtol=0.25)
    assert (s["r_hat"].to_numpy() < 1.05).all()
    frame = post.to_frame(transform={"log_lam": np.exp, "logit_d": expit})
    assert frame.height == 800 and set(frame.columns) == {"chain", "draw", "log_lam", "logit_d"}


def test_fit_mle_static() -> None:
    """``static`` picks a setting on the host; each value compiles once and the fit is the same."""
    seen = []

    def nll(x, s):
        seen.append(s)  # runs only while tracing
        return jnp.sum((x - 1.0) ** 2) * s

    res = fit_mle(nll, [3.0, -2.0], static=lambda x: 2 if np.max(np.abs(x)) > 2 else 1)
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-6)
    assert set(seen) == {1, 2}


def test_split_gaps() -> None:
    time = np.array([[60.0, 62.5, 0.0]])
    gap = np.array([[10.0, 2.5, 0.0]])
    out = split_gaps(time, gap, step=1.0)
    assert out["dt"].shape == (1, 3, 10)
    np.testing.assert_allclose(out["dt"].sum(axis=-1), gap)
    np.testing.assert_allclose(out["dt"][0, 1, :3], [2.5 / 3] * 3)
    np.testing.assert_allclose(out["mid"][0, 0, :2], [50.5, 51.5])
    np.testing.assert_allclose(out["mid"][0, 1, 0], 60.0 + 2.5 / 6)


def test_simulate_exams_matches_closed_form() -> None:
    """Simulated codes follow the closed-form probabilities (the simulator shares no code with forward_loglik)."""
    n, lam, d = 40000, 0.03, 0.6
    rng = np.random.default_rng(3)
    g = rng.integers(1, 6, n).astype(float)
    times = np.stack([np.full(n, 60.0), 60.0 + g], axis=1)
    df = simulate_exams(
        3, EDGES, lambda t: np.tile([lam, MU], (t.size, 1)), times, start=np.array([1.0, 0, 0]), entry=50.0,
        detect={1: (d, 1)}, certain={2: 2}, stop_codes=(2,), seed=4, step=2.5,
    )
    wide = df.pivot(on="exam", index="id", values="y").sort("id")
    keep = wide["0"].to_numpy() != 2  # cancer-free at 60, as in the closed form
    y1 = wide["0"].to_numpy()[keep]
    y2 = wide["1"].to_numpy()[keep]
    gk = g[wide["id"].to_numpy()][keep]
    for a in (0, 1):
        for b in (0, 1, 2):
            p = np.exp(_loglik_closed(lam, d, np.full(gk.size, a), np.full(gk.size, b), gk))
            obs = int(((y1 == a) & (y2 == b)).sum())
            assert abs(obs - p.sum()) < 4 * np.sqrt(p.sum()), (a, b, obs, p.sum())
    # Cancer ends the series.
    assert df.filter(pl.col("exam") == 1).height == n - int((wide["0"].to_numpy() == 2).sum())


def test_recovers_truth_with_age_rates() -> None:
    """Simulate with an age-dependent onset rate, fit with split_gaps + propagate, get the truth back."""
    b0, b1, d = np.log(0.02), 0.05, 0.6
    n = 2500
    rng = np.random.default_rng(7)
    first = rng.uniform(55, 70, n)
    times = first[:, None] + np.concatenate([np.zeros((n, 1)), np.cumsum(rng.integers(1, 6, (n, 2)), axis=1)], axis=1)
    times[rng.random(n) < 0.3, 2] = np.nan

    def rates(age):
        return np.stack([np.exp(b0 + b1 * (age - 60.0)), np.full_like(age, MU)], axis=1)

    df = simulate_exams(3, EDGES, rates, times, start=np.array([1.0, 0, 0]), entry=50.0, detect={1: (d, 1)},
                        certain={2: 2}, stop_codes=(2,), seed=8).with_columns(entry=pl.lit(50.0))
    s = pad_series(df, id="id", time="time", obs="y", entry="entry")
    sub = split_gaps(s["time"], s["gap"], step=1.0)
    y, mask = jnp.asarray(s["y"]), jnp.asarray(s["mask"])
    xs = (jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"]))

    def nll(theta, steps=1):
        em, rs = exam_matrices(3, {1: (jax.nn.sigmoid(theta[2]), 1)}, certain={2: 2})

        def move(alpha, x):
            mid, dt = x
            lam = jnp.exp(theta[0] + theta[1] * (mid - 60.0))
            r = jnp.stack([lam, jnp.full_like(lam, MU)], axis=-1) * dt[..., None]

            def one(a, r_m):
                return propagate(a, 3, EDGES, r_m, order=14, steps=steps), None

            return jax.lax.scan(one, alpha, jnp.moveaxis(r, 1, 0))[0]

        return -forward_loglik(jnp.array([1.0, 0, 0]), move, em, y, reset=rs, mask=mask, trans_xs=xs).sum()

    def static(theta):
        lam = np.exp(np.clip(theta[0] + theta[1] * (sub["mid"] - 60.0), -50, 50))
        return steps_for(np.stack([lam, np.full_like(lam, MU)], axis=-1), sub["dt"], EDGES)

    truth = np.array([b0, b1, logit(d)])
    res = fit_mle(nll, truth + np.array([0.5, -0.03, -0.5]), static=static)
    assert res.success
    z = (res.x - truth) / res.se
    assert np.all(np.abs(z) < 3.5), z


# ---------- input checks and options ----------
def test_input_errors() -> None:
    with pytest.raises(ValueError, match="different states"):
        generator(3, [(0, 0)], jnp.array([0.1]))
    with pytest.raises(ValueError, match="edges"):
        generator(3, EDGES, jnp.array([0.1]))
    q = generator(3, EDGES, jnp.array([0.02, 0.01]))
    with pytest.raises(ValueError, match="method"):
        transition(q, 1.0, method="eig")
    em, _ = exam_matrices(3, {1: (0.6, 1)}, certain={2: 2})
    with pytest.raises(ValueError, match="both"):
        exam_matrices(3, {1: (0.6, 1)}, certain={1: 2})
    with pytest.raises(ValueError, match="n_codes"):
        exam_matrices(3, {1: (0.6, 1)}, certain={2: 2}, n_codes=2)
    p0 = jnp.array([1.0, 0, 0])
    with pytest.raises(ValueError, match=r"\(N, K\)"):
        forward_loglik(p0, transition(q, 1.0), em, jnp.zeros(4, dtype=int))
    with pytest.raises(ValueError, match="emission"):
        forward_loglik(p0, transition(q, 1.0), em[None], jnp.zeros((4, 2), dtype=int))
    with pytest.raises(ValueError, match="negative"):
        split_gaps(np.array([[1.0]]), np.array([[-0.5]]))
    with pytest.raises(ValueError, match="positive"):
        split_gaps(np.array([[1.0]]), np.array([[0.5]]), step=0.0)
    with pytest.raises(ValueError, match="before entry"):
        pad_series(
            pl.DataFrame({"id": [1, 1], "age": [49.0, 52.0], "y": [0, 1], "entry": [50.0, 50.0]}),
            id="id", time="age", obs="y", entry="entry",
        )
    rates = lambda t: np.tile([0.1, MU], (t.size, 1))
    with pytest.raises(ValueError, match="before entry"):
        simulate_exams(3, EDGES, rates, np.array([[1.0]]), start=np.array([1.0, 0, 0]), entry=2.0,
                       detect={1: (0.5, 1)})
    with pytest.raises(ValueError, match="both"):
        simulate_exams(3, EDGES, rates, np.array([[1.0]]), start=np.array([1.0, 0, 0]),
                       detect={1: (0.5, 1)}, certain={1: 2})
    with pytest.raises(ValueError, match="names"):
        fit_mle(lambda x: jnp.sum(x**2), [1.0, 2.0], names=["a"])


def test_steps_for_warns_at_cap() -> None:
    assert steps_for(np.array([3.0, 1.0]), 1.0, EDGES) == 4
    assert steps_for(np.array([0.6, 0.6]), 1.0) == 1
    assert steps_for(np.array([0.6, 0.6]), 1.0, [(0, 1), (0, 2)]) == 2  # rates out of state 0 add up
    with pytest.warns(RuntimeWarning, match="max_steps"):
        assert steps_for(np.array([500.0, 1.0]), 1.0, EDGES) == 64


def test_impossible_observation_gives_minus_inf() -> None:
    """Cancer is absorbing and always seen, so cancer then 'nothing found' has probability 0."""
    q = generator(3, EDGES, jnp.array([0.1, 0.05]))
    em, rs = exam_matrices(3, {1: (0.6, 1)}, certain={2: 2})
    ll = forward_loglik(jnp.array([1.0, 0, 0]), transition(q, 1.0), em, jnp.array([[2, 0], [0, 0]]), reset=rs)
    assert np.isneginf(float(ll[0])) and np.isfinite(float(ll[1]))


def test_pad_series_weight_and_empty() -> None:
    frame = pl.DataFrame({"id": [1, 1, 2], "t": [0.0, 1.0, 0.5], "y": [0, 1, 0], "w": [0.0, 1.0, 2.0]})
    out = pad_series(frame, id="id", time="t", obs="y", weight="w")
    np.testing.assert_allclose(out["weight"], [[0.0, 1.0], [2.0, 0.0]])
    np.testing.assert_allclose(out["gap"], [[0.0, 1.0], [0.0, 0.0]])
    empty = pad_series(frame.clear(), id="id", time="t", obs="y")
    assert empty["y"].shape == (0, 0)


def test_split_gaps_exact_multiple_and_zero() -> None:
    out = split_gaps(np.array([[52.0, 52.0]]), np.array([[2.0, 0.0]]), step=1.0)
    assert out["dt"].shape == (1, 2, 2)  # 2.0 / 1.0 is exactly 2 sub-steps, not 3
    np.testing.assert_allclose(out["dt"][0, 0], [1.0, 1.0])
    np.testing.assert_allclose(out["dt"][0, 1], [0.0, 0.0])
    np.testing.assert_allclose(out["mid"][0, 0], [50.5, 51.5])


def test_simulate_exams_reset_and_per_person_start() -> None:
    """``reset`` sends a found lesion to the given state; ``start`` may differ by person."""
    times = np.array([[1.0, 1.5], [1.0, 1.5]])
    df = simulate_exams(
        3, EDGES, lambda t: np.zeros((t.size, 2)), times,
        start=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        detect={1: (1.0, 1)}, reset={1: 1}, seed=0,
    )
    # Person 0 starts with a lesion, is always found, and is reset to the lesion state again.
    assert df.filter(pl.col("id") == 0)["y"].to_list() == [1, 1]
    assert df.filter(pl.col("id") == 1)["y"].to_list() == [0, 0]
    # The default reset goes to state 0.
    df = simulate_exams(3, EDGES, lambda t: np.zeros((t.size, 2)), times[:1], start=np.array([0.0, 1.0, 0.0]),
                        detect={1: (1.0, 1)}, seed=0)
    assert df["y"].to_list() == [1, 0] and df["state"].to_list() == [1, 0]


def test_fit_mle_bounds_and_non_pd() -> None:
    res = fit_mle(lambda x: jnp.sum((x - jnp.array([2.0, 0.5])) ** 2), [0.0, 0.0], names=["a", "b"],
                  bounds=[(None, 1.0), (None, None)])
    np.testing.assert_allclose(res.x, [1.0, 0.5], atol=1e-6)
    assert res.at_bound.tolist() == [True, False]
    assert res.table()["at_bound"].to_list() == [True, False]
    # A parameter the loss ignores gets se nan; the other keeps its se (Hessian 2 -> se sqrt(1/2)).
    res = fit_mle(lambda x: (x[0] - 1.0) ** 2 + 0.0 * x[1], [0.0, 0.0])
    np.testing.assert_allclose(res.se[0], np.sqrt(0.5), rtol=1e-6)
    assert np.isnan(res.se[1]) and np.isnan(res.cov[1]).all()
    # A Hessian that is not positive definite in the remaining parameters: nan for the whole fit.
    res = fit_mle(lambda x: (x[0] - 1.0) ** 2 - 1e-3 * x[1] ** 2, [0.0, 0.0], bounds=[(None, None), (-1.0, 1.0)])
    assert np.isnan(res.se).all()
    assert res.names == ("theta0", "theta1")


def test_fit_mle_backs_off_on_non_finite() -> None:
    """A loss that is nan past a wall still converges: the line search backs off."""

    def nll(x):
        return jnp.where(x[0] < 3.0, (x[0] - 2.5) ** 2 + x[1] ** 2, jnp.nan)

    res = fit_mle(nll, [-20.0, 1.0])
    assert res.success
    np.testing.assert_allclose(res.x, [2.5, 0.0], atol=1e-6)


def test_fit_nuts_prior_and_single_chain() -> None:
    """Normal likelihood x normal prior: the posterior is normal with known mean and sd."""
    # Likelihood N(1, 1), prior N(0, 1)  ->  posterior N(0.5, 1/2).
    post = fit_nuts(
        lambda x: 0.5 * jnp.sum((x - 1.0) ** 2), [0.0], log_prior=lambda x: -0.5 * jnp.sum(x**2),
        names=["m"], num_warmup=500, num_samples=4000, num_chains=1, seed=2,
    )
    assert post.draws.shape == (1, 4000, 1) and post.divergences == 0
    s = post.summary(transform={"m": lambda v: v * 2.0})
    assert abs(s["mean"][0] - 1.0) < 0.1
    assert abs(s["sd"][0] - 2.0 * np.sqrt(0.5)) < 0.1
    frame = post.to_frame()
    assert frame.columns == ["chain", "draw", "m"] and frame["chain"].unique().to_list() == [0]


def test_fit_mle_static_warns_only_at_the_end() -> None:
    import warnings

    def static(x):
        if abs(x[0]) > 5:
            warnings.warn("too many steps", RuntimeWarning, stacklevel=1)
        return 1

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = fit_mle(lambda x, s: jnp.sum((x - 1.0) ** 2), [20.0], static=static)  # start far away: quiet
    np.testing.assert_allclose(res.x, [1.0], atol=1e-6)
    with pytest.warns(RuntimeWarning, match="too many steps"):
        fit_mle(lambda x, s: jnp.sum((x - 9.0) ** 2), [0.0], static=static)  # optimum needs more: warns


def test_fit_mle_se_with_ignored_parameter() -> None:
    """A parameter the loss ignores gets se nan; the others keep theirs."""

    def nll(x):
        return 0.5 * ((x[0] - 1.0) / 0.5) ** 2 + 0.5 * ((x[1] + 2.0) / 2.0) ** 2 + 0.0 * x[2]

    res = fit_mle(nll, [0.0, 0.0, 3.0])
    np.testing.assert_allclose(res.se[:2], [0.5, 2.0], rtol=1e-6)
    assert np.isnan(res.se[2])


def test_fit_nuts_progress_same_draws(tmp_path) -> None:
    """With a progress file the chains are stepped from Python; the draws are the same as without it."""
    import json

    nll = lambda x: 0.5 * jnp.sum(((x - jnp.array([1.0, -2.0])) / jnp.array([1.0, 0.5])) ** 2)  # noqa: E731
    kw = dict(names=["a", "b"], num_warmup=60, num_samples=80, num_chains=2, seed=3)
    plain = fit_nuts(nll, [0.0, 0.0], **kw)
    path = tmp_path / "nuts.progress.json"
    stepped = fit_nuts(nll, [0.0, 0.0], progress=path, progress_every=0.0, **kw)
    np.testing.assert_allclose(stepped.draws, plain.draws, rtol=1e-10, atol=1e-12)
    assert stepped.divergences == plain.divergences
    d = json.loads(path.read_text())
    assert d["status"] == "done" and d["done"] == d["total"] == 2 * 140
    assert d["phase"] == "chain 2/2 sampling" and "step_size" in d["extra"]
    part = np.load(path.with_name("nuts.partial.npz"))
    np.testing.assert_allclose(part["draws"], plain.draws, rtol=1e-10, atol=1e-12)
    assert int(part["n"]) == 80


def test_fit_mle_progress(tmp_path) -> None:
    import json

    path = tmp_path / "mle.progress.json"
    res = fit_mle(lambda x: jnp.sum((x - 1.0) ** 2), [3.0, -2.0], progress=path, progress_every=0.0)
    d = json.loads(path.read_text())
    assert d["status"] == "done" and d["total"] is None and d["done"] >= 1
    assert abs(d["extra"]["best_loss"] - res.nll) < 1e-12


def test_length_buckets_cover_everyone_and_keep_used_columns():
    from statract.calib import length_buckets
    mask = np.zeros((6, 8), bool)
    for i, L in enumerate([0, 1, 2, 3, 5, 8]):
        mask[i, :L] = True
    mask[2, 0] = False  # a gap inside the series still needs the later column
    groups = length_buckets(mask)
    assert sorted(np.concatenate([g for g, _ in groups]).tolist()) == list(range(6))
    for idx, width in groups:
        assert not mask[idx][:, width:].any()
    assert [w for _, w in groups] == [1, 2, 3, 6, 8]


def test_fit_mle_fixed_and_cache() -> None:
    """Fixed parameters are held; one cache compiles once across fits with different fixed sets."""
    calls = [0]

    def nll(x):
        calls[0] += 1  # counts traces, not evaluations
        a, b, c = x[0], x[1], x[2]
        return (a - 1.0) ** 2 + 2.0 * (b - a) ** 2 + 0.5 * (c + 2.0) ** 2

    cache: dict = {}
    res = fit_mle(nll, [0.0, 5.0, 0.0], names=["a", "b", "c"], fixed={"b": 3.0}, cache=cache,
                  bounds=[(None, None), (0.0, 10.0), (None, -2.5)])
    # With b = 3: a minimizes (a-1)^2 + 2(3-a)^2 -> a = 7/3; c hits its bound -2.5.
    np.testing.assert_allclose(res.x, [7 / 3, 3.0, -2.5], atol=1e-6)
    assert res.at_bound.tolist() == [False, False, True]
    np.testing.assert_allclose(res.hessian[0, 0], 6.0, rtol=1e-8)
    assert np.isnan(res.se[1]) and np.isnan(res.hessian[1]).all() and np.isnan(res.cov[:, 1]).all()
    np.testing.assert_allclose(res.se[0], np.sqrt(1 / 6), rtol=1e-6)
    traced = calls[0]
    # Same cache, other fixed set: no new trace.
    res2 = fit_mle(nll, res.x, names=["a", "b", "c"], fixed={2: -2.0}, cache=cache)
    np.testing.assert_allclose(res2.x, [1.0, 1.0, -2.0], atol=1e-6)
    assert calls[0] == traced
    # Fit with nothing fixed matches the plain call.
    plain = fit_mle(nll, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(fit_mle(nll, [0.0, 0.0, 0.0], cache=cache).se, plain.se, rtol=1e-10)
    with pytest.raises(ValueError, match="another nll"):
        fit_mle(lambda x: jnp.sum(x**2), [1.0, 1.0, 1.0], cache=cache)
    with pytest.raises(ValueError, match="every parameter"):
        fit_mle(nll, [0.0, 0.0, 0.0], fixed={0: 0.0, 1: 0.0, 2: 0.0})
    res = fit_mle(nll, [0.0, 0.0, 0.0], hessian=False)
    np.testing.assert_allclose(res.x, plain.x, atol=1e-8)
    assert np.isnan(res.se).all() and np.isnan(res.hessian).all()

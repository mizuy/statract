"""Check statract.calib on synthetic data: do the estimates come back?

Model (made up, not real data): states 0 normal, 1 lesion, 2 cancer. Onset
rate lambda(age) = exp(b0 + b1 (age - 60)); lesion -> cancer mu = 0.01/year
(fixed). An exam finds a lesion with probability d and removes it; cancer is
always seen and ends the series. Everyone is normal at 50, has a first exam
at 55-70 and up to 3 more, 1-5 years apart.

For each replicate: simulate with ``simulate_exams``, fit (b0, b1, logit d)
with ``fit_mle``, record whether each Wald 95% interval covers the truth.
Then one NUTS run on the first data set, compared with the MLE.

    uv run python tools/calib_synthetic_check.py [replicates] [people]

Prints a Markdown table (used in docs/calib/overview.md).
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, logit

from statract.calib import (
    exam_matrices,
    fit_mle,
    fit_nuts,
    forward_loglik,
    pad_series,
    propagate,
    simulate_exams,
    split_gaps,
    steps_for,
)

EDGES = [(0, 1), (1, 2)]
MU = 0.01
TRUE = {"b0": np.log(0.02), "b1": 0.04, "logit_d": logit(0.6)}
NAMES = list(TRUE)


def simulate(n: int, seed: int):
    rng = np.random.default_rng(seed)
    first = rng.uniform(55, 70, n)
    gaps = rng.integers(1, 6, (n, 3)).astype(float)
    n_exams = rng.integers(1, 5, n)
    times = np.concatenate([first[:, None], first[:, None] + np.cumsum(gaps, axis=1)], axis=1)
    times[np.arange(4)[None, :] >= n_exams[:, None]] = np.nan

    def rates(age):
        lam = np.exp(TRUE["b0"] + TRUE["b1"] * (age - 60.0))
        return np.stack([lam, np.full_like(lam, MU)], axis=1)

    df = simulate_exams(3, EDGES, rates, times, start=np.array([1.0, 0, 0]), entry=50.0,
                        detect={1: (expit(TRUE["logit_d"]), 1)}, certain={2: 2}, stop_codes=(2,), seed=seed)
    return df.with_columns(entry=50.0)


def make_nll(df):
    s = pad_series(df, id="id", time="time", obs="y", entry="entry")
    sub = split_gaps(s["time"], s["gap"], step=1.0)
    y, mask = jnp.asarray(s["y"]), jnp.asarray(s["mask"])
    mid, dt = jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"])
    p0 = jnp.array([1.0, 0.0, 0.0])

    def nll(theta, steps=1):
        b0, b1, d = theta[0], theta[1], jax.nn.sigmoid(theta[2])
        em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})

        def move(alpha, xs):  # xs = (mid, dt) for one exam: (N, M) each
            m, h = xs
            lam = jnp.exp(b0 + b1 * (m - 60.0))
            r = jnp.stack([lam, jnp.full_like(lam, MU)], axis=-1) * h[..., None]  # (N, M, 2)

            def one(a, r_m):
                return propagate(a, 3, EDGES, r_m, order=14, steps=steps), None

            out, _ = jax.lax.scan(one, alpha, jnp.moveaxis(r, 1, 0))
            return out

        return -forward_loglik(p0, move, em, y, reset=rs, mask=mask, trans_xs=(mid, dt)).sum()

    def static(theta):
        # Sub-steps per year step so that rate x step stays below 1 (a trial point can have a huge b1).
        lam = np.exp(np.clip(theta[0] + theta[1] * (sub["mid"] - 60.0), -50, 50))
        return steps_for(np.stack([lam, np.full_like(lam, MU)], axis=-1), sub["dt"], EDGES)

    return nll, static


def main() -> None:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    truth = np.array([TRUE[k] for k in NAMES])
    est, se, cover = [], [], []
    t0 = time.time()
    for r in range(reps):
        nll, static = make_nll(simulate(n, seed=1000 + r))
        res = fit_mle(nll, truth + np.array([0.5, -0.02, -0.5]), names=NAMES, static=static)
        est.append(res.x)
        se.append(res.se)
        cover.append(np.abs(res.x - truth) <= 1.96 * res.se)
    sec = (time.time() - t0) / reps
    est, se, cover = map(np.asarray, (est, se, cover))
    print(f"replicates {reps}, people {n}, {sec:.1f} s per fit (incl. compile)\n")
    print("| parameter | truth | mean estimate | SD of estimates | mean SE | 95% CI coverage |")
    print("|---|---|---|---|---|---|")
    for i, k in enumerate(NAMES):
        print(f"| {k} | {truth[i]:.3f} | {est[:, i].mean():.3f} | {est[:, i].std(ddof=1):.3f} | "
              f"{se[:, i].mean():.3f} | {cover[:, i].mean():.2f} |")

    nll, static = make_nll(simulate(n, seed=1000))
    mle = fit_mle(nll, truth, names=NAMES, static=static)
    t0 = time.time()
    post = fit_nuts(nll, mle.x, names=NAMES, num_warmup=500, num_samples=1000, num_chains=2, progress_bar=False)
    sec = time.time() - t0
    d = post.draws.reshape(-1, len(NAMES))
    print(f"\nNUTS on replicate 1 ({sec:.0f} s, divergences {post.divergences}, flat priors)\n")
    print("| parameter | MLE | SE | posterior mean | posterior SD |")
    print("|---|---|---|---|---|")
    for i, k in enumerate(NAMES):
        print(f"| {k} | {mle.x[i]:.3f} | {mle.se[i]:.3f} | {d[:, i].mean():.3f} | {d[:, i].std(ddof=1):.3f} |")


if __name__ == "__main__":
    main()

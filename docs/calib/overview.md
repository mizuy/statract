# Calibration

Disease-agnostic building blocks for **calibrating a hidden multi-state model** (natural history) to exam series. Gradients come from automatic differentiation (JAX), so maximum likelihood uses exact gradients, standard errors come straight from the Hessian, and Bayesian calibration can use NUTS.

| Layer | Module | Main functions |
|-------|--------|----------------|
| Continuous-time transitions | `statract.calib.ctmc` | `generator`, `transition`, `propagate`, `steps_for`, `unique_times` |
| Exams and the forward likelihood | `statract.calib.hmm` | `exam_matrices`, `forward_loglik`, `pad_series`, `split_gaps`, `length_buckets` |
| Synthetic data | `statract.calib.sim` | `simulate_exams` |
| Fitting | `statract.calib.fit` | `fit_mle`, `fit_nuts` |

Install the extra: `pip install "statract[calib] @ git+https://github.com/mizuy/statract"`. Importing `statract.calib` turns on 64-bit floats in JAX.

The model itself (states, how rates depend on age, external reference targets, priors) stays in your code. You write `nll(theta)` in `jax.numpy` from these blocks and pass it to the fitting functions. Posterior draws go to [`statract.cea.run_psa`](../cea/overview.md).

## Model

The true state is hidden. Between exams it moves by `P(t) = exp(Q t)`. At each exam the state gives a code (0 = nothing found, 1 = lesion found, 2 = cancer, ...): a lesion is found with probability `d`, and a found lesion is removed. `forward_loglik` runs the scaled forward algorithm over each person's exams and returns `sum_k log P(y_k | y_<k)`.

- `trans`, `emission` and `reset` may differ by person and exam (leading axes `(N, K)`, either may be 1).
- `weight = 0` keeps an exam in the update but drops its term from the likelihood (for example exams before the analysis window).
- `mask = False` marks padding.

## Example 1: constant rates, two exams

Three states (normal, lesion, cancer), rates `lam` (normal → lesion, estimated) and `mu` (lesion → cancer, fixed), detection `d` (estimated). Everyone is cancer-free at entry, has exam 1, then exam 2 after `g` years.

```python
import jax, jax.numpy as jnp, numpy as np
from scipy.special import expit
from statract.calib import exam_matrices, fit_mle, fit_nuts, forward_loglik, generator, transition, unique_times

y = jnp.asarray(np.stack([y1, y2], axis=1))  # codes at exam 1 and 2
gap_values, gap_index = unique_times(np.stack([np.zeros_like(g), g], axis=1))

def nll(theta):
    lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
    q = generator(3, [(0, 1), (1, 2)], jnp.stack([lam, 0.01]))
    p0 = transition(q, 10.0)[0].at[2].set(0.0)       # 10 years from all-normal, cancer-free
    trans = transition(q, gap_values)[gap_index]      # (N, 2, 3, 3)
    em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})
    return -forward_loglik(p0, trans, em, y, reset=rs).sum()

mle = fit_mle(nll, [np.log(0.035), 0.0], names=["log_lam", "logit_d"])
mle.table(transform={"log_lam": np.exp, "logit_d": expit})

post = fit_nuts(nll, mle.x, names=mle.names, num_warmup=500, num_samples=1000, num_chains=4)
post.summary(transform={"log_lam": np.exp, "logit_d": expit})
draws = post.to_frame(transform={"log_lam": np.exp, "logit_d": expit})  # → statract.cea.run_psa
```

## Example 2: rates that change with age, irregular exams

Same states, but the onset rate depends on age, `lam(age) = exp(b0 + b1 (age - 60))`, and each person has 1 to 4 exams at their own ages. The data come from a long table (one row per exam). `split_gaps` cuts each gap into sub-steps of at most a year; within a sub-step the rate is held at its midpoint value, and `propagate` moves the distributions. `trans_xs` hands each exam's sub-steps to `move`.

```python
from statract.calib import pad_series, propagate, split_gaps, steps_for

EDGES, MU = [(0, 1), (1, 2)], 0.01
s = pad_series(df, id="id", time="age", obs="y", entry="entry")   # df: id, age, y, entry (= 50)
sub = split_gaps(s["time"], s["gap"], step=1.0)                    # mid, dt: (N, K, M)
y, mask = jnp.asarray(s["y"]), jnp.asarray(s["mask"])
xs = (jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"]))

def nll(theta, steps=1):
    em, rs = exam_matrices(3, {1: (jax.nn.sigmoid(theta[2]), 1)}, certain={2: 2})

    def move(alpha, x):                                  # x: this exam's (mid, dt), each (N, M)
        mid, dt = x
        lam = jnp.exp(theta[0] + theta[1] * (mid - 60.0))
        r = jnp.stack([lam, jnp.full_like(lam, MU)], axis=-1) * dt[..., None]
        one = lambda a, r_m: (propagate(a, 3, EDGES, r_m, order=14, steps=steps), None)
        return jax.lax.scan(one, alpha, jnp.moveaxis(r, 1, 0))[0]

    return -forward_loglik(jnp.array([1.0, 0, 0]), move, em, y, reset=rs, mask=mask, trans_xs=xs).sum()

def static(theta):                                       # on the host: sub-steps so that rate x step <= 1
    lam = np.exp(np.clip(theta[0] + theta[1] * (sub["mid"] - 60.0), -50, 50))
    return steps_for(np.stack([lam, np.full_like(lam, MU)], axis=-1), sub["dt"], EDGES)

mle = fit_mle(nll, [np.log(0.03), 0.0, 0.0], names=["b0", "b1", "logit_d"], static=static)
```

`static` matters at trial points far from the optimum: a large `b1` makes the rate at old ages large, and one Taylor step is then inaccurate. `fit_mle` calls `static(x)` before each evaluation and compiles `nll(x, steps)` once per value of `steps` (powers of two, usually only 1).

## Check on synthetic data

Before fitting real data, simulate data from known values with `simulate_exams` and see whether the fit gets them back. The simulator is plain NumPy (exact for piecewise-constant rates) and shares no code with the likelihood, so it also checks your `nll`.

```python
from statract.calib import simulate_exams

rates = lambda age: np.stack([np.exp(b0 + b1 * (age - 60.0)), np.full_like(age, MU)], axis=1)
df = simulate_exams(3, EDGES, rates, exam_ages, start=np.array([1.0, 0, 0]), entry=50.0,
                    detect={1: (0.6, 1)}, certain={2: 2}, stop_codes=(2,), seed=1)
```

`tools/calib_synthetic_check.py` does this for Example 2 (100 data sets of 3,000 people; truth `b0 = log 0.02`, `b1 = 0.04`, `d = 0.6`; start away from the truth):

| parameter | truth | mean estimate | SD of estimates | mean SE | 95% CI coverage |
|---|---|---|---|---|---|
| b0 | -3.912 | -3.909 | 0.057 | 0.060 | 0.92 |
| b1 | 0.040 | 0.039 | 0.008 | 0.008 | 0.94 |
| logit_d | 0.405 | 0.407 | 0.173 | 0.182 | 0.96 |

About 14 s per fit including compilation.

The estimates are centred on the truth, the Hessian standard errors match the spread of the estimates, and the 95% intervals cover the truth about 95% of the time. NUTS with flat priors on the first data set:

| parameter | MLE | SE | posterior mean | posterior SD |
|---|---|---|---|---|
| b0 | -3.948 | 0.058 | -3.948 | 0.058 |
| b1 | 0.039 | 0.008 | 0.039 | 0.009 |
| logit_d | 0.481 | 0.189 | 0.481 | 0.190 |

2 chains x 1,000 draws, 0 divergences, about 17 minutes on 4 CPU cores. The posterior matches the MLE and its standard error, as expected with a near-normal likelihood and flat priors.

## Notes

- Work on an unconstrained scale (log rates, logit probabilities). An estimate at a bound has no valid standard error (`at_bound` in `table()`).
- `exp(Q t)` is the costly part. Compute it once per distinct gap with `unique_times`. In Example 1 this made one gradient about 7 times faster.
- With one matrix per person and step, use `propagate` instead of `transition`. It works on the edge list column by column and never builds `(S, S)` matrices. Batched tiny matrix products are slow in XLA on CPU, so this is several times faster.
- Pass per-exam arrays through `trans_xs`, not by indexing a closed-over array with `k` inside `trans`: indexing makes the backward pass cost grow with the square of the number of exams.
- `propagate` is accurate while exit rate x step is at most about 1. If parameters can make rates larger, choose `steps` on the host with `steps_for` and pass `static=` to `fit_mle`. Do not switch with `lax.cond` inside `jit`: reverse mode keeps both branches, and the gradient got about 4 times slower in our tests.
- When a few long series set the padded width, group people with `length_buckets(mask)` and run each group on its own trimmed width: columns after a person's last used exam do not change their likelihood. If a part of the model depends only on a few distinct values (for example the step from a common entry age to each first exam, with integer ages), compute it once per distinct value and index it per person. In one lesion-count model these two changes made the value and gradient about 9 times faster.
- If a trial point gives a non-finite loss, `fit_mle` returns a large value there so that the line search backs off, instead of stopping.
- A parameter the loss does not depend on (for example one fixed by the data setup) gets `se` `nan`; the others still get standard errors.
- To hold some parameters at fixed values, pass `fixed={name: value}`; `nll` still takes the full vector. For a fit done in stages (several rounds, each freeing a different set), pass the same `cache={}` dict to every call: JAX then compiles `nll` once for all rounds instead of once per call. `hessian=False` skips the standard errors in inner rounds.
- The Hessian is computed one column at a time (Hessian-vector products), so it needs about as much memory as one gradient.
- `fit_nuts` warns when there are divergent transitions. `dense_mass=True` (default) suits a near-normal posterior with correlated parameters. On a curved ridge (a weakly identified pair, for example one exam per person) it can give divergences and a small effective sample size; `dense_mass=False` worked better there.
- A loss that is not a pure likelihood (for example a likelihood plus weighted squared errors to published targets) can be passed too, but its "posterior" width then depends on those weights.
- `fit_nuts` needs `nll` to be smooth. A loss computed by microsimulation with random draws is not; calibrate that kind of model another way.

# Calibration

Disease-agnostic building blocks for **calibrating a hidden multi-state model** (natural history) to exam series. Gradients come from automatic differentiation (JAX), so maximum likelihood uses exact gradients and standard errors come straight from the Hessian, and Bayesian calibration can use NUTS.

| Layer | Module | Main functions |
|-------|--------|----------------|
| Continuous-time transitions | `statract.calib.ctmc` | `generator`, `transition`, `propagate`, `steps_for`, `unique_times` |
| Exams and the forward likelihood | `statract.calib.hmm` | `exam_matrices`, `forward_loglik`, `pad_series` |
| Fitting | `statract.calib.fit` | `fit_mle`, `fit_nuts` |

Install the extra: `pip install "statract[calib] @ git+https://github.com/mizuy/statract"`. Importing `statract.calib` turns on 64-bit floats in JAX.

The model itself (states, how rates depend on age, external reference targets, priors) stays in your code. You write `nll(theta)` in `jax.numpy` from these blocks and pass it to the fitting functions. Posterior draws go to [`statract.cea.run_psa`](../cea/overview.md).

## Model

The true state is hidden. Between exams it moves by `P(t) = exp(Q t)`. At each exam the state gives a code (0 = nothing found, 1 = lesion found, 2 = cancer, ...): a lesion is found with probability `d`, and a found lesion is removed. `forward_loglik` runs the scaled forward algorithm over each person's exams and returns `sum_k log P(y_k | y_<k)`.

- `trans`, `emission` and `reset` may differ by person and exam (leading axes `(N, K)`, either may be 1).
- `weight = 0` keeps an exam in the update but drops its term from the likelihood (for example exams before the analysis window).
- `mask = False` marks padding.

## Example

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

## Notes

- Work on an unconstrained scale (log rates, logit probabilities). An estimate at a bound has no valid standard error (`at_bound` in `table()`).
- `exp(Q t)` is the costly part. Compute it once per distinct gap with `unique_times`. In the example this made one gradient about 7 times faster.
- When rates change with age, split each gap into steps and pass a function as `trans` with the per-step rates in `trans_xs`; inside it, `propagate(alpha, n_states, edges, rates)` moves the distributions without building `(S, S)` matrices. Batched tiny matrix products are slow in XLA on CPU, so this is several times faster than `transition` for one matrix per person and step.
- `propagate` is accurate while exit rate x step is at most about 1. If parameters can make rates larger, choose `steps` outside `jit` with `steps_for` and pass `static=` to `fit_mle`, which compiles once per value. Do not switch with `lax.cond` inside `jit`: reverse mode keeps both branches and the gradient gets several times slower.
- A loss that is not a pure likelihood (for example a likelihood plus weighted squared errors to published targets) can be passed too, but its "posterior" width then depends on those weights.
- `fit_nuts` needs `nll` to be smooth. A loss computed by microsimulation with random draws is not; calibrate that kind of model another way.

"""Continuous-time Markov chains: generator ``Q`` and ``P(t) = exp(Q t)``.

Every function is written in ``jax.numpy`` so that gradients flow through the
rates.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm


def generator(n_states: int, edges: Sequence[tuple[int, int]], rates: jax.Array | Sequence[float]) -> jax.Array:
    """Build a generator matrix from rates on named edges.

    Args:
        n_states: Number of states ``S``.
        edges: ``(from, to)`` pairs, one per rate.
        rates: Rates per unit time, aligned with ``edges``. Shape ``(E,)`` or
            ``(..., E)`` for a batch (for example one set of rates per age).

    Returns:
        ``Q`` with shape ``(..., S, S)``. Off-diagonal entries are the rates
        and each row sums to 0.
    """
    rates = jnp.asarray(rates)
    if rates.shape[-1] != len(edges):
        raise ValueError(f"rates has {rates.shape[-1]} entries but there are {len(edges)} edges")
    src = jnp.array([a for a, _ in edges], dtype=int)
    dst = jnp.array([b for _, b in edges], dtype=int)
    if any(a == b for a, b in edges):
        raise ValueError("an edge must join two different states")
    q = jnp.zeros((*rates.shape[:-1], n_states, n_states), dtype=rates.dtype)
    q = q.at[..., src, dst].add(rates)
    return q - jnp.eye(n_states, dtype=rates.dtype) * q.sum(axis=-1, keepdims=True)


def transition(
    q: jax.Array,
    t: jax.Array | float,
    *,
    method: str = "taylor",
    order: int = 12,
    max_squarings: int = 10,
) -> jax.Array:
    """Transition probabilities ``P(t) = exp(Q t)``.

    Args:
        q: Generator ``(S, S)``, or a batch ``(..., S, S)``.
        t: Elapsed time. A scalar, or an array that broadcasts against the
            batch shape of ``q`` (for example one gap per person).
        method: ``"taylor"`` (default): scaling and squaring with a Taylor
            series, vectorized over the batch. Each matrix is scaled so its
            norm is at most 0.5, so the series error is below ``0.5 ** (order
            + 1) / (order + 1)!`` (about 1e-13 for ``order`` 12) before
            squaring. ``"pade"``: ``jax.scipy.linalg.expm``, much slower on
            large batches.
        order: Taylor order.
        max_squarings: Largest number of squarings, so ``|Q t|`` up to
            ``0.5 * 2 ** max_squarings`` (512 by default) is handled. Larger
            norms raise no error but lose accuracy.

    Returns:
        ``P`` with shape ``(*broadcast(batch, t.shape), S, S)``. Row ``i`` is
        the distribution at time ``t`` given state ``i`` at time 0.
    """
    q = jnp.asarray(q)
    t = jnp.asarray(t, dtype=q.dtype)
    a = q * t[..., None, None]
    s = a.shape[-1]
    flat = a.reshape(-1, s, s)
    if method == "pade":
        return jax.vmap(expm)(flat).reshape(a.shape)
    if method != "taylor":
        raise ValueError(f"method must be 'taylor' or 'pade', got {method!r}")
    return _expm_taylor(flat, order, max_squarings).reshape(a.shape)


def _expm_taylor(a: jax.Array, order: int, max_squarings: int) -> jax.Array:
    """Batched ``exp(a)`` for ``a`` of shape ``(B, S, S)``."""
    norm = jnp.abs(a).sum(axis=-1).max(axis=-1)  # infinity norm per matrix
    sq = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(norm, 1e-300) / 0.5)), 0, max_squarings)
    a = a / (2.0**sq)[:, None, None]
    eye = jnp.broadcast_to(jnp.eye(a.shape[-1], dtype=a.dtype), a.shape)
    out, term = eye, eye
    for k in range(1, order + 1):
        term = term @ a / k
        out = out + term

    def body(i, m):
        return jnp.where((i < sq)[:, None, None], m @ m, m)

    return jax.lax.fori_loop(0, max_squarings, body, out)


def unique_times(t: np.ndarray, *, decimals: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values of ``t`` and the index that rebuilds it.

    ``exp(Q t)`` is the costly part of a likelihood. With many people but
    few distinct gaps, compute ``transition(q, values)[index]`` instead of
    ``transition(q, t)``. Call this once on the data, outside the objective.

    Args:
        t: Times of any shape (NumPy, not traced).
        decimals: Round first (for example 3 for about a third of a day in
            years) to merge near-equal gaps.

    Returns:
        ``(values, index)`` with ``values[index] == t`` (after rounding).
    """
    a = np.asarray(t, dtype=float)
    if decimals is not None:
        a = np.round(a, decimals)
    values, index = np.unique(a, return_inverse=True)
    return values, index.reshape(a.shape)


def propagate(
    p: jax.Array,
    n_states: int,
    edges: Sequence[tuple[int, int]],
    rates: jax.Array,
    t: jax.Array | float = 1.0,
    *,
    order: int = 18,
    steps: int = 1,
) -> jax.Array:
    """Move distributions forward: ``p @ exp(Q t)`` without forming ``exp(Q t)``.

    Much faster than :func:`transition` when every row of ``p`` has its own
    rates (for example one set per person and age step), because it works
    on vectors and the sparse edge list instead of ``(S, S)`` matrices.

    Args:
        p: Distributions ``(..., S)``.
        n_states: Number of states ``S``.
        edges: ``(from, to)`` pairs.
        rates: Rates ``(..., E)`` aligned with ``edges``, broadcasting with
            ``p``'s batch shape.
        t: Elapsed time, broadcasting with the batch shape.
        order: Taylor order. Accurate when the total rate out of each state
            times ``t`` is at most about 1 (error below ``1 / (order + 1)!``).
            For larger rates, raise ``steps``.
        steps: Split ``t`` into this many equal steps (static). Each step
            needs rate x ``t / steps`` of at most about 1; with that bound
            ``order`` 14 keeps the error per step below 1e-12. When the rates
            depend on parameters, pick ``steps`` outside ``jit`` with
            :func:`steps_for` and compile once per value (a run-time switch
            inside ``jit`` makes reverse-mode keep both branches and is slow).

    Returns:
        ``(..., S)``.
    """
    p = jnp.asarray(p)
    a = jnp.asarray(rates) * (jnp.asarray(t, dtype=p.dtype) / steps)[..., None]
    a = jnp.broadcast_to(a, (*jnp.broadcast_shapes(a.shape[:-1], p.shape[:-1]), len(edges)))
    # Work column by column so XLA fuses each Taylor term into one elementwise pass.
    rate = [a[..., e] for e in range(len(edges))]
    def one(cols: list[jax.Array]) -> list[jax.Array]:
        term, out = list(cols), list(cols)
        for k in range(1, order + 1):
            flow = [rate[e] * term[a_] for e, (a_, _) in enumerate(edges)]
            nxt = [jnp.zeros_like(term[0]) for _ in range(n_states)]
            for e, (a_, b_) in enumerate(edges):
                nxt[a_] = nxt[a_] - flow[e]
                nxt[b_] = nxt[b_] + flow[e]
            term = [v / k for v in nxt]
            out = [o + v for o, v in zip(out, term, strict=True)]
        return out

    cols = [jnp.broadcast_to(p[..., i], rate[0].shape) for i in range(n_states)]
    if steps == 1:
        return jnp.stack(one(cols), axis=-1)
    out = jax.lax.fori_loop(0, steps, lambda _, c: jnp.stack(one(list(jnp.moveaxis(c, -1, 0))), axis=-1),
                            jnp.stack(cols, axis=-1))
    return out


def steps_for(rates: np.ndarray, t: np.ndarray | float = 1.0, edges: Sequence[tuple[int, int]] | None = None, *,
              max_step_rate: float = 1.0,
              max_steps: int = 64) -> int:
    """Number of equal steps for :func:`propagate` so that exit rate x step <= ``max_step_rate``.

    Runs on the host (call it outside ``jit``). Returns a power of two, so a
    jitted function keyed on ``steps`` compiles only a few times.

    Args:
        rates: Rates ``(..., E)``.
        t: Elapsed time, broadcasting with the batch shape.
        edges: ``(from, to)`` pairs. If given, rates leaving the same state are
            summed; otherwise each rate is taken alone.
        max_step_rate: Largest allowed rate x step.
        max_steps: Upper bound. If more steps are needed, warns and returns
            ``max_steps``; :func:`propagate` is then less accurate.

    Returns:
        The number of steps, a power of two between 1 and ``max_steps``.
    """
    a = np.asarray(rates, dtype=float) * np.asarray(t, dtype=float)[..., None]
    if edges is not None:
        src = np.array([e[0] for e in edges])
        a = np.stack([a[..., src == s].sum(axis=-1) for s in np.unique(src)], axis=-1)
    n = max(1.0, float(np.max(np.abs(a))) / max_step_rate) if a.size else 1.0
    need = 2 ** math.ceil(math.log2(n))
    if need > max_steps:
        warnings.warn(
            f"steps_for needs {need} steps but max_steps is {max_steps}: propagate will be inaccurate. "
            "Raise max_steps or keep the rates smaller (for example with bounds).",
            RuntimeWarning,
            stacklevel=2,
        )
    return int(min(max_steps, need))

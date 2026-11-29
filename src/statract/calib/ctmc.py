"""Continuous-time Markov chains: generator ``Q`` and ``P(t) = exp(Q t)``.

Every function is written in ``jax.numpy`` so that gradients flow through the
rates.
"""

from __future__ import annotations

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


def transition(q: jax.Array, t: jax.Array | float) -> jax.Array:
    """Transition probabilities ``P(t) = exp(Q t)``.

    Args:
        q: Generator ``(S, S)``, or a batch ``(..., S, S)``.
        t: Elapsed time. A scalar, or an array that broadcasts against the
            batch shape of ``q`` (for example one gap per person).

    Returns:
        ``P`` with shape ``(*broadcast(batch, t.shape), S, S)``. Row ``i`` is
        the distribution at time ``t`` given state ``i`` at time 0.
    """
    q = jnp.asarray(q)
    t = jnp.asarray(t, dtype=q.dtype)
    a = q * t[..., None, None]
    s = a.shape[-1]
    flat = a.reshape(-1, s, s)
    return jax.vmap(expm)(flat).reshape(a.shape)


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

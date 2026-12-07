"""Counter-based random numbers for microsimulation (splitmix64).

A value is a pure function of a 64-bit key and a counter, so it does not depend on
the order in which people, lesions or arms are simulated. Give every unit (person,
lesion) its own key; the uniform for cycle ``t`` is then the same in every arm
(common random numbers), and a simulation can drop units or run them in any order
or in parallel without changing the others' draws.

``keyed_uniform`` works on NumPy arrays. The ``*_nb`` functions are the same
generator for numba kernels: ``keyed_uniform_nb`` for one value, and a small
stream (a length-1 ``uint64`` state array) for several draws in a row.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = [
    "keyed_uniform",
    "keyed_uniform_nb",
    "new_keys",
    "splitmix64_nb",
    "stream_exponential_nb",
    "stream_normal_nb",
    "stream_poisson_nb",
    "stream_seed_nb",
    "stream_u64_nb",
    "stream_uniform_nb",
]

_G = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11, _S1 = (np.uint64(s) for s in (30, 27, 31, 11, 1))
_INV53 = 1.0 / 2.0**53


def keyed_uniform(key: np.ndarray, t: int) -> np.ndarray:
    """Uniform on ``[0, 1)`` for each key at counter ``t`` (for example the cycle).

    Args:
        key: ``uint64`` keys, one per unit.
        t: Non-negative integer counter.

    Returns:
        ``float64`` array with the shape of ``key``.
    """
    key = np.asarray(key, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = key + _G * np.uint64(t + 1)
        z = (z ^ (z >> _S30)) * _M1
        z = (z ^ (z >> _S27)) * _M2
        z = z ^ (z >> _S31)
    return (z >> _S11).astype(np.float64) * _INV53


def new_keys(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` independent keys (``uint64`` below ``2**63``) from a NumPy generator."""
    return rng.integers(0, 2**63, n, dtype=np.uint64)


@njit(cache=True)
def splitmix64_nb(z):
    """The splitmix64 finalizer (a bijection on ``uint64``)."""
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def keyed_uniform_nb(key, t):
    """Scalar :func:`keyed_uniform` for numba kernels (same values)."""
    return np.float64(splitmix64_nb(key + _G * np.uint64(t + 1)) >> _S11) * _INV53


@njit(cache=True)
def stream_seed_nb(st, key, t):
    """Start a stream for unit ``key`` at counter ``t``. ``st`` is a length-1 ``uint64`` array."""
    st[0] = splitmix64_nb(key ^ (_G * np.uint64(t + 7)))


@njit(cache=True)
def stream_uniform_nb(st):
    """Next uniform on ``[0, 1)`` from the stream ``st``."""
    st[0] += _G
    return np.float64(splitmix64_nb(st[0]) >> _S11) * _INV53


@njit(cache=True)
def stream_u64_nb(st):
    """Next key (``uint64`` below ``2**63``) from the stream, for a unit created during the run."""
    st[0] += _G
    return splitmix64_nb(st[0]) >> _S1


@njit(cache=True)
def stream_exponential_nb(st):
    """Next exponential with rate 1."""
    return -np.log(1.0 - stream_uniform_nb(st))


@njit(cache=True)
def stream_normal_nb(st):
    """Next standard normal (Box-Muller, uses two uniforms)."""
    u1 = stream_uniform_nb(st)
    u2 = stream_uniform_nb(st)
    return np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(2.0 * np.pi * u2)


@njit(cache=True)
def stream_poisson_nb(st, lam):
    """Next Poisson with mean ``lam`` (Knuth's method; meant for small means)."""
    if lam <= 0.0:
        return 0
    lim = np.exp(-lam)
    k = 0
    p = 1.0
    while True:
        p *= stream_uniform_nb(st)
        if p <= lim:
            return k
        k += 1

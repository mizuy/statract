"""statract.calib likelihoods must not change under transformations that leave the model unchanged.

Time units (rates / c, times x c), person order, splitting the data into
two halves, merging equal gaps with unique_times, splitting a gap into
sub-steps when rates are constant, and relabeling hidden states.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp

from statract.calib import (
    exam_matrices,
    forward_loglik,
    generator,
    propagate,
    split_gaps,
    transition,
    unique_times,
)

EDGES = [(0, 1), (1, 2)]
P0 = jnp.array([1.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 300
    gap = np.round(rng.uniform(0.5, 4.0, (n, 3)), 1)  # rounded: few distinct gaps
    y = rng.integers(0, 2, (n, 3))
    y[rng.random(n) < 0.1, 2] = 2
    return gap, y


def _ll(gap, y, rates=(0.1, 0.05), d=0.6, edges=EDGES, p0=P0, n_states=3, lesion=1, cancer=2):
    q = generator(n_states, edges, jnp.asarray(rates))
    em, rs = exam_matrices(n_states, {lesion: (d, 1)}, certain={cancer: 2}, reset={lesion: int(np.argmax(p0))})
    return np.asarray(forward_loglik(p0, transition(q, gap), em, jnp.asarray(y), reset=rs))


def test_time_units(data) -> None:
    gap, y = data
    np.testing.assert_allclose(_ll(gap * 12.0, y, rates=(0.1 / 12, 0.05 / 12)), _ll(gap, y), rtol=1e-12)


def test_person_order(data) -> None:
    gap, y = data
    perm = np.random.default_rng(0).permutation(len(y))
    np.testing.assert_allclose(_ll(gap[perm], y[perm]), _ll(gap, y)[perm], rtol=1e-13)


def test_split_into_halves(data) -> None:
    gap, y = data
    h = len(y) // 2
    np.testing.assert_allclose(np.r_[_ll(gap[:h], y[:h]), _ll(gap[h:], y[h:])], _ll(gap, y), rtol=1e-13)


def test_unique_times_same_as_direct(data) -> None:
    gap, y = data
    q = generator(3, EDGES, jnp.array([0.1, 0.05]))
    em, rs = exam_matrices(3, {1: (0.6, 1)}, certain={2: 2})
    values, index = unique_times(gap)
    assert values.size < gap.size
    via = forward_loglik(P0, transition(q, values)[index], em, jnp.asarray(y), reset=rs)
    np.testing.assert_allclose(np.asarray(via), _ll(gap, y), rtol=1e-13)


def test_sub_steps_with_constant_rates(data) -> None:
    """Moving by split_gaps sub-steps with propagate equals one exp(Q t) when rates are constant."""
    gap, y = data
    time = np.cumsum(gap, axis=1) + 50.0
    sub = split_gaps(time, gap, step=0.7)
    rates = jnp.array([0.1, 0.05])
    em, rs = exam_matrices(3, {1: (0.6, 1)}, certain={2: 2})

    def move(alpha, x):
        _, dt = x

        def one(a, dt_m):
            return propagate(a, 3, EDGES, rates, dt_m, order=14), None

        return jax.lax.scan(one, alpha, jnp.moveaxis(dt, 1, 0))[0]

    xs = (jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"]))
    got = forward_loglik(P0, move, em, jnp.asarray(y), reset=rs, trans_xs=xs)
    np.testing.assert_allclose(np.asarray(got), _ll(gap, y), rtol=1e-11)


def test_state_relabeling(data) -> None:
    """Numbering the hidden states 2 = normal, 0 = lesion, 1 = cancer gives the same likelihood."""
    gap, y = data
    relabeled = _ll(gap, y, edges=[(2, 0), (0, 1)], p0=jnp.array([0.0, 0.0, 1.0]), lesion=0, cancer=1)
    np.testing.assert_allclose(relabeled, _ll(gap, y), rtol=1e-12)

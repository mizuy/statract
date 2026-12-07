"""statract.cea.rng と statract.cea.weights."""

import numpy as np
from numba import njit

from statract.cea import keyed_uniform, new_keys, stratified_mean_se, subsample_by_flag
from statract.cea.rng import (
    keyed_uniform_nb,
    stream_poisson_nb,
    stream_seed_nb,
    stream_uniform_nb,
)


def test_keyed_uniform_range_and_independence():
    key = new_keys(np.random.default_rng(1), 200_000)
    u0, u1 = keyed_uniform(key, 0), keyed_uniform(key, 1)
    assert u0.min() >= 0 and u0.max() < 1
    assert abs(u0.mean() - 0.5) < 0.005 and abs(u0.var() - 1 / 12) < 0.002
    assert abs(np.corrcoef(u0, u1)[0, 1]) < 0.01
    # a value depends only on (key, t): order and subsets do not matter
    assert np.array_equal(keyed_uniform(key[::-1], 3)[::-1], keyed_uniform(key, 3))


def test_numba_matches_numpy():
    key = new_keys(np.random.default_rng(2), 100)
    assert np.array_equal(np.array([keyed_uniform_nb(k, 4) for k in key]), keyed_uniform(key, 4))


@njit
def _draws(key, n, lam):
    st = np.zeros(1, np.uint64)
    stream_seed_nb(st, key, 0)
    u = np.empty(n)
    p = np.empty(n)
    for i in range(n):
        u[i] = stream_uniform_nb(st)
        p[i] = stream_poisson_nb(st, lam)
    return u, p


def test_stream_moments():
    u, p = _draws(np.uint64(12345), 200_000, 0.3)
    assert abs(u.mean() - 0.5) < 0.005 and abs(p.mean() - 0.3) < 0.01 and abs(p.var() - 0.3) < 0.01


def test_subsample_by_flag_and_stratified_mean():
    rng = np.random.default_rng(0)
    n = 100_000
    flag = rng.random(n) < 0.2
    x = np.where(flag, rng.normal(10, 2, n), rng.normal(1, 1, n))
    keep, w = subsample_by_flag(flag, 0.1, np.random.default_rng(3))
    assert abs(w.sum() - n) < 1e-6 and flag[keep].sum() == flag.sum() and np.all(np.diff(keep) > 0)
    m, se = stratified_mean_se(x[keep], w, flag[keep])
    assert abs(m - x.mean()) < 4 * se
    # all weights 1 and one stratum: plain mean and SE
    m1, se1 = stratified_mean_se(x, np.ones(n), np.zeros(n))
    assert abs(m1 - x.mean()) < 1e-12 and abs(se1 - x.std() / np.sqrt(n)) < 1e-12

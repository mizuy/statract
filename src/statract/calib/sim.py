"""Simulate exam series from a hidden multi-state model (for checking a fit).

Fit a model to data simulated from known values and see whether the
estimates come back. The simulator is plain NumPy and shares no code with
the likelihood, so it also checks the likelihood code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import polars as pl
from scipy.linalg import expm


def simulate_exams(
    n_states: int,
    edges: Sequence[tuple[int, int]],
    rates: Callable[[np.ndarray], np.ndarray],
    exam_times: np.ndarray,
    *,
    start: np.ndarray,
    entry: np.ndarray | float = 0.0,
    detect: Mapping[int, tuple[float, int]],
    certain: Mapping[int, int] | None = None,
    reset: Mapping[int, int] | None = None,
    step: float = 1.0,
    stop_codes: Sequence[int] = (),
    seed: int = 0,
) -> pl.DataFrame:
    """Simulate people moving between hidden states and the codes their exams give.

    Rates are held constant within each step of length ``step`` (taken at the
    step's midpoint), so the result is exact for piecewise-constant rates.
    Exams follow the same rules as :func:`~statract.calib.exam_matrices`: a
    person in a ``detect`` state gives its code with probability ``d`` and is
    then moved by ``reset`` (default state 0); ``certain`` states always
    give their code.

    Args:
        n_states: Number of states ``S``.
        edges: ``(from, to)`` pairs.
        rates: ``rates(t) -> (N, E)`` given times ``t`` of shape ``(N,)``.
        exam_times: Exam times ``(N, K)``, increasing along each row, ``nan``
            for no exam.
        start: State distribution at entry, ``(S,)`` or ``(N, S)``.
        entry: Entry time, scalar or ``(N,)``. Exams must not come before it.
        detect: ``{state: (d, code)}`` with ``d`` a float.
        certain: ``{state: code}``.
        reset: ``{state: new_state}`` after a found lesion is removed.
        step: Length of the steps with constant rates.
        stop_codes: After one of these codes the person has no more exams
            (for example cancer).
        seed: Random seed.

    Returns:
        One row per exam held: ``id`` (row of ``exam_times``), ``exam``
        (column), ``time``, ``y`` (code) and ``state`` (true state just
        before the exam, for checking only).
    """
    rng = np.random.default_rng(seed)
    exam_times = np.asarray(exam_times, dtype=float)
    n, k = exam_times.shape
    entry = np.broadcast_to(np.asarray(entry, dtype=float), (n,)).copy()
    start = np.broadcast_to(np.asarray(start, dtype=float), (n, n_states))
    if np.any(exam_times < entry[:, None]):
        raise ValueError("an exam comes before entry")
    state = (rng.random(n)[:, None] > np.cumsum(start, axis=1)).sum(axis=1)
    state = np.minimum(state, n_states - 1)
    src = np.array([e[0] for e in edges])
    dst = np.array([e[1] for e in edges])
    certain = dict(certain or {})
    reset = dict(reset or {})
    if set(detect) & set(certain):
        raise ValueError("a state cannot be in both detect and certain")
    rows: list[tuple[int, int, float, int, int]] = []
    now = entry.copy()
    alive = np.ones(n, dtype=bool)
    for j in range(k):
        target = exam_times[:, j]
        todo = alive & ~np.isnan(target)
        state = _move(state, now, np.where(todo, target, now), rates, n_states, src, dst, step, rng)
        now = np.where(todo, target, now)
        u = rng.random(n)
        for i in np.flatnonzero(todo):
            s = int(state[i])
            code = 0
            if s in certain:
                code = certain[s]
            elif s in detect and u[i] < detect[s][0]:
                code = detect[s][1]
            rows.append((i, j, float(target[i]), code, s))
            if code != 0 and s in detect and s not in certain:
                state[i] = reset.get(s, 0)
            if code in stop_codes:
                alive[i] = False
    ids, cols, times, codes, states = (list(c) for c in zip(*rows, strict=True)) if rows else ([],) * 5
    return pl.DataFrame(
        {"id": ids, "exam": cols, "time": times, "y": codes, "state": states},
        schema={"id": pl.Int64, "exam": pl.Int64, "time": pl.Float64, "y": pl.Int64, "state": pl.Int64},
    )


def _move(state, t0, t1, rates, n_states, src, dst, step, rng):
    """Advance each person from ``t0`` to ``t1`` in steps of at most ``step``."""
    state = state.copy()
    t = t0.copy()
    while True:
        left = t1 - t
        go = left > 1e-12
        if not go.any():
            return state
        dt = np.where(go, np.minimum(step, left), 0.0)
        r = np.asarray(rates(t + dt / 2), dtype=float)
        idx = np.flatnonzero(go)
        q = np.zeros((idx.size, n_states, n_states))
        np.add.at(q, (slice(None), src, dst), r[idx])
        q[:, np.arange(n_states), np.arange(n_states)] = -q.sum(axis=2)
        p = expm(q * dt[idx, None, None])[np.arange(idx.size), state[idx]]  # (M, S)
        u = rng.random(idx.size)[:, None]
        state[idx] = np.minimum((u > np.cumsum(p, axis=1)).sum(axis=1), n_states - 1)
        t = t + dt

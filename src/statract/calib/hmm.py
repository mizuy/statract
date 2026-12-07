"""Forward log-likelihood of exam series under a hidden multi-state model.

The true state is hidden. At each exam the state emits a code (for example
0 = nothing found, 1 = lesion found, 2 = cancer), and a found lesion may be
removed, which moves the person to another state. Between exams the state
moves by a transition matrix, usually ``exp(Q t)`` from :mod:`statract.calib.ctmc`.

Shapes
------
``N`` people, ``K`` exams per person (padded), ``S`` states, ``Y`` codes.
Arrays that can differ by person or exam take leading axes ``(N, K)``; either
axis may be 1 to broadcast, and the leading axes may be left out when the
array is the same for everyone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl


def exam_matrices(
    n_states: int,
    detect: Mapping[int, tuple[jax.Array | float, int]],
    *,
    certain: Mapping[int, int] | None = None,
    reset: Mapping[int, int] | None = None,
    n_codes: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Emission and reset matrices for one exam.

    Code 0 always means "nothing found".

    Args:
        n_states: Number of states ``S``.
        detect: ``{state: (d, code)}``. A person in ``state`` is found with
            probability ``d`` (may be a JAX value, so gradients flow) and then
            gives ``code``; otherwise code 0.
        certain: ``{state: code}`` for states that are always seen, such as
            cancer.
        reset: ``{state: new_state}`` after a found lesion is removed. States
            in ``detect`` that are not listed here go to state 0.
        n_codes: Number of codes ``Y``. Default: largest code + 1. Must
            be larger than every code used.

    Returns:
        ``(emission, reset)`` with shapes ``(S, Y)`` and ``(Y, S, S)``.
        ``emission[s, y] = P(code y | state s)``. ``reset[y]`` is the
        transition applied to the posterior after code ``y``.
    """
    certain = dict(certain or {})
    reset_to = dict(reset or {})
    codes = [c for _, c in detect.values()] + list(certain.values())
    if any(c <= 0 for c in codes):
        raise ValueError("codes in detect and certain must be positive (0 means nothing found)")
    if set(detect) & set(certain):
        raise ValueError("a state cannot be in both detect and certain")
    y = n_codes if n_codes is not None else max(codes, default=0) + 1
    if codes and max(codes) >= y:
        raise ValueError(f"n_codes is {y} but code {max(codes)} is used")
    probs = [jnp.asarray(p, dtype=float) for p, _ in detect.values()]
    dtype = jnp.result_type(float, *probs) if probs else jnp.result_type(float)
    e = jnp.zeros((n_states, y), dtype=dtype)
    r = jnp.broadcast_to(jnp.eye(n_states, dtype=dtype), (y, n_states, n_states))
    found = set(detect) | set(certain)
    for s in range(n_states):
        if s not in found:
            e = e.at[s, 0].set(1.0)
    for s, c in certain.items():
        e = e.at[s, c].set(1.0)
    for (s, (_, c)), p in zip(detect.items(), probs, strict=True):
        e = e.at[s, c].set(p).at[s, 0].set(1.0 - p)
        to = reset_to.get(s, 0)
        r = r.at[c, s, :].set(0.0).at[c, s, to].set(1.0)
    return e, r


def _lead(x: jax.Array, core: int, name: str) -> jax.Array:
    """Return ``x`` with leading axes ``(N|1, K|1)``."""
    x = jnp.asarray(x)
    extra = x.ndim - core
    if extra == 0:
        return x[None, None]
    if extra == 2:
        return x
    raise ValueError(f"{name} must have {core} or {core + 2} axes, got shape {x.shape}")


def forward_loglik(
    p0: jax.Array,
    trans: jax.Array | Callable[[jax.Array, jax.Array], jax.Array],
    emission: jax.Array,
    y: jax.Array,
    *,
    reset: jax.Array | None = None,
    weight: jax.Array | None = None,
    mask: jax.Array | None = None,
    trans_xs: object | None = None,
) -> jax.Array:
    """Log-likelihood of each person's exam series (scaled forward algorithm).

    For each exam ``k``: move by ``trans[:, k]``, observe ``y[:, k]`` through
    ``emission``, condition on it, then apply ``reset[y]``. The person's
    log-likelihood is ``sum_k weight[k] * log P(y_k | y_<k)``.

    Args:
        p0: State distribution before the first move, ``(S,)`` or ``(N, S)``.
        trans: Transition into exam ``k``: ``(S, S)`` or ``(N|1, K|1, S, S)``.
            For a person who enters at the first exam, use the identity for
            ``k = 0``. Or a function ``trans(alpha, k) -> alpha`` that moves
            the ``(N, S)`` distributions to exam ``k`` (``k`` is a traced
            integer, or the slice of ``trans_xs``). Use it when rates change within an interval (for
            example yearly sub-steps with age-dependent rates), so the
            ``(N, K, S, S)`` array is never built.
        emission: ``P(code | state)``: ``(S, Y)`` or ``(N|1, K|1, S, Y)``.
        y: Codes, integer ``(N, K)``. Values at padded exams are ignored.
        reset: Transition after each code: ``(Y, S, S)`` or
            ``(N|1, K|1, Y, S, S)``. Default: no change.
        weight: Weight of each exam's term, ``(N, K)``. 0 keeps the exam in
            the update (conditioning and reset) but leaves its term out of
            the likelihood. Default 1.
        mask: ``False`` for padding, ``(N, K)``. A masked exam changes
            nothing. Default: all ``True``.
        trans_xs: With a function ``trans``: arrays (or a pytree of arrays)
            with axes ``(N, K, ...)``; ``trans`` then gets the ``(N, ...)``
            slice for exam ``k`` instead of ``k``. Prefer this to indexing a
            closed-over array with ``k``: it keeps the gradient cost linear
            in ``K``.

    Returns:
        Log-likelihood per person, ``(N,)``.
    """
    y = jnp.asarray(y)
    if y.ndim != 2:
        raise ValueError(f"y must be (N, K), got shape {y.shape}")
    n, k = y.shape
    emission = _lead(emission, 2, "emission")
    s, n_codes = emission.shape[-2], emission.shape[-1]
    move = trans if callable(trans) else None
    if move is None:
        trans = _lead(trans, 2, "trans")
    if reset is not None:
        reset = _lead(reset, 3, "reset")
    mask = jnp.ones((n, k), dtype=bool) if mask is None else jnp.asarray(mask, dtype=bool)
    w = jnp.ones((n, k)) if weight is None else jnp.asarray(weight, dtype=float)
    w = jnp.where(mask, w, 0.0)
    yc = jnp.clip(jnp.where(mask, y, 0), 0, n_codes - 1)
    p0 = jnp.broadcast_to(jnp.asarray(p0), (n, s))
    p0 = p0 / p0.sum(axis=-1, keepdims=True)

    # Per-exam inputs go through scan's xs (leading axis K). Indexing a closed-over (N, K, ...) array
    # with the loop counter would make the backward pass rebuild the whole array at every exam.
    def by_exam(a: jax.Array | None) -> tuple[jax.Array | None, jax.Array | None]:
        """(per-exam slices with axis K first, or None; the shared value, or None)."""
        if a is None:
            return None, None
        if a.shape[1] == 1:
            return None, a[:, 0]
        return jnp.moveaxis(a, 1, 0), None

    em_k, em_c = by_exam(emission)
    rs_k, rs_c = by_exam(reset)
    tr_k, tr_c = (None, None) if move is not None else by_exam(trans)
    xs = {
        "i": jnp.arange(k),
        "y": jax.nn.one_hot(yc.T, n_codes, dtype=p0.dtype),
        "m": mask.T,
        "w": w.T,
        "em": em_k,
        "rs": rs_k,
        "tr": tr_k,
        "tx": None if trans_xs is None else jax.tree_util.tree_map(lambda a: jnp.moveaxis(a, 1, 0), trans_xs),
    }

    def step(carry, x):
        alpha, ll = carry
        m, oh = x["m"], x["y"]
        if move is not None:
            pred = move(alpha, x["i"] if trans_xs is None else x["tx"])
        else:
            tr = x["tr"] if tr_k is not None else tr_c
            pred = jnp.einsum("ns,nst->nt", alpha, jnp.broadcast_to(tr, (n, s, s)))
        em = jnp.broadcast_to(x["em"] if em_k is not None else em_c, (n, s, n_codes))
        lik = jnp.einsum("nsy,ny->ns", em, oh)
        joint = pred * lik
        c = joint.sum(axis=-1)
        c_safe = jnp.where(m, c, 1.0)
        post = joint / c_safe[:, None]
        if reset is not None:
            rs = x["rs"] if rs_k is not None else rs_c
            if rs.shape[0] == 1:
                post = jnp.einsum("ns,yst,ny->nt", post, rs[0], oh)
            else:
                post = jnp.einsum("ns,nyst,ny->nt", post, rs, oh)
        alpha = jnp.where(m[:, None], post, alpha)
        ll = ll + x["w"] * jnp.log(c_safe)
        return (alpha, ll), None

    (_, ll), _ = jax.lax.scan(step, (p0, jnp.zeros(n, dtype=p0.dtype)), xs)
    return ll


def pad_series(
    frame: pl.DataFrame,
    *,
    id: str,
    time: str,
    obs: str,
    weight: str | None = None,
    entry: str | None = None,
) -> dict[str, np.ndarray]:
    """Turn a long table (one row per exam) into padded ``(N, K)`` arrays.

    Args:
        frame: One row per exam.
        id: Person column.
        time: Exam time column (for example age in years).
        obs: Integer code column.
        weight: Optional likelihood weight column.
        entry: Optional column with the time the person enters the model.
            ``gap[:, 0]`` is the first exam time minus this; without it,
            ``gap[:, 0]`` is 0. An exam before entry raises ``ValueError``.

    Returns:
        Dict with ``id`` ``(N,)``, ``time``, ``gap`` (time since the previous
        exam), ``y``, ``weight`` and ``mask``, each ``(N, K)``. Padded cells
        have ``mask`` False, ``y`` 0, ``gap`` 0 and ``weight`` 0.
    """
    cols = [id, time, obs] + [c for c in (weight, entry) if c is not None]
    df = frame.select(cols).sort([id, time])
    ids, starts, counts = np.unique(df[id].to_numpy(), return_index=True, return_counts=True)
    order = np.argsort(starts)
    ids, starts, counts = ids[order], starts[order], counts[order]
    n, k = len(ids), int(counts.max()) if len(ids) else 0
    row = np.repeat(np.arange(n), counts)
    col = np.arange(df.height) - np.repeat(starts, counts)
    t = df[time].to_numpy().astype(float)
    out_t = np.zeros((n, k))
    out_t[row, col] = t
    gap = np.zeros((n, k))
    prev = np.r_[np.nan, t[:-1]]
    g = np.where(col == 0, 0.0, t - prev)
    if entry is not None:
        g = np.where(col == 0, t - df[entry].to_numpy().astype(float), g)
    if np.any(g < 0):
        bad = df[id].to_numpy()[np.flatnonzero(g < 0)[0]]
        raise ValueError(f"a gap is negative (id {bad}): the first exam comes before entry")
    gap[row, col] = g
    y = np.zeros((n, k), dtype=int)
    y[row, col] = df[obs].to_numpy().astype(int)
    w = np.zeros((n, k))
    w[row, col] = df[weight].to_numpy().astype(float) if weight is not None else 1.0
    mask = np.zeros((n, k), dtype=bool)
    mask[row, col] = True
    return {"id": ids, "time": out_t, "gap": gap, "y": y, "weight": w, "mask": mask}


def length_buckets(mask: np.ndarray, edges: Sequence[int] = (1, 2, 3, 4, 6)) -> list[tuple[np.ndarray, int]]:
    """Group people by how many exam columns they need, to skip padded columns.

    In a forward pass an exam only depends on the exams before it, so columns after a
    person's last used exam (``mask`` True) can be dropped without changing that
    person's likelihood. Running each group on its own trimmed width saves most of the
    work when a few long series set the padded width.

    Args:
        mask: ``(N, K)``, True where an exam enters the likelihood.
        edges: Upper widths of the groups; ``K`` is added as the last edge. A
            person goes to the smallest edge at least as large as their need.
            People with no used exam need width 1.

    Returns:
        List of ``(index, width)``: the people in each non-empty group (sorted
        indices into the first axis) and the number of columns to keep for them
        (``x[index][:, :width]``). Every person appears exactly once.
    """
    used = np.asarray(mask) > 0
    k = used.shape[1]
    need = np.where(used.any(1), k - np.argmax(used[:, ::-1], 1), 1)
    out, lo = [], 0
    for hi in sorted({int(e) for e in edges if 0 < int(e) < k} | {k}):
        idx = np.flatnonzero((need > lo) & (need <= hi))
        if idx.size:
            out.append((idx, hi))
        lo = hi
    return out


def split_gaps(time: np.ndarray, gap: np.ndarray, *, step: float = 1.0) -> dict[str, np.ndarray]:
    """Cut each gap before an exam into equal sub-steps of at most ``step``.

    Use it when rates change with time (for example with age): hold the rates
    constant within each sub-step, taken at its midpoint, and move with
    :func:`~statract.calib.propagate` once per sub-step. Pass the result as
    ``trans_xs`` to :func:`forward_loglik`.

    Args:
        time: Exam times ``(N, K)`` (for example from :func:`pad_series`).
        gap: Time since the previous exam (or entry) ``(N, K)``, not
            negative.
        step: Longest sub-step (positive).

    Returns:
        Dict with ``mid`` (midpoint time of each sub-step) and ``dt`` (its
        length), each ``(N, K, M)`` where ``M`` is the most sub-steps any gap
        needs. Unused sub-steps have ``dt`` 0, which moves nothing.
    """
    time = np.asarray(time, dtype=float)
    gap = np.asarray(gap, dtype=float)
    if np.any(gap < 0):
        raise ValueError("gap must not be negative")
    if not step > 0:
        raise ValueError("step must be positive")
    n_sub = np.where(gap > 0, np.ceil(gap / step - 1e-9), 0).astype(int)
    m = max(int(n_sub.max(initial=0)), 1)
    j = np.arange(m)
    dt = np.where(j < n_sub[..., None], gap[..., None] / np.maximum(n_sub[..., None], 1), 0.0)
    mid = (time - gap)[..., None] + (j + 0.5) * dt
    return {"mid": mid, "dt": dt}

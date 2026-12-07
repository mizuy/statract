"""Simulate fewer people: keep every unit that matters, sample the rest, weight back.

In a microsimulation most people often never develop the condition. If those people
have the same outcome in every arm (for example no lesion: nothing to find, nothing
to treat), they add nothing to the differences between arms and only cost time.
:func:`subsample_by_flag` keeps every flagged unit and a fraction of the others with
weight ``1 / fraction``; :func:`stratified_mean_se` gives the weighted mean and its
standard error with the two groups as strata.
"""

from __future__ import annotations

import numpy as np

__all__ = ["stratified_mean_se", "subsample_by_flag"]


def subsample_by_flag(flag: np.ndarray, frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Keep every unit with ``flag`` True and ``frac`` of the others, without replacement.

    Args:
        flag: Boolean ``(N,)``.
        frac: Share of the unflagged units to keep, in ``(0, 1]``. At least one is
            kept when there are any.
        rng: NumPy generator.

    Returns:
        ``(keep, weight)``: sorted indices of the kept units, and their weights
        (1 for flagged units, ``n_unflagged / n_kept_unflagged`` for the others),
        so ``weight.sum() == N``.
    """
    flag = np.asarray(flag, dtype=bool)
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac must be in (0, 1]")
    other = np.flatnonzero(~flag)
    k = min(len(other), max(1, round(len(other) * frac))) if len(other) else 0
    pick = rng.choice(other, k, replace=False) if k else np.zeros(0, dtype=np.int64)
    keep = np.sort(np.concatenate([np.flatnonzero(flag), pick]))
    weight = np.where(flag[keep], 1.0, len(other) / k if k else 0.0)
    return keep, weight


def stratified_mean_se(x: np.ndarray, weight: np.ndarray, strata) -> tuple[float, float]:
    """Weighted mean and its standard error with sampling within strata.

    ``se**2 = sum_h (W_h / W)**2 * var_h / n_h``, where ``W_h`` is the weight and
    ``n_h`` the number of units in stratum ``h``. With all weights 1 and one stratum
    this is ``x.mean()`` and ``x.std() / sqrt(n)``.

    Args:
        x: Per-unit values ``(n,)``.
        weight: Per-unit weights ``(n,)``.
        strata: Stratum labels ``(n,)``, or a list of boolean masks (one per
            stratum; faster when called many times with the same strata).

    Returns:
        ``(mean, se)``.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(weight, dtype=float)
    total = w.sum()
    mean = float((w * x).sum() / total)
    groups = strata if isinstance(strata, list) else [np.asarray(strata) == h for h in np.unique(strata)]
    var = 0.0
    for sel in groups:
        n = int(np.count_nonzero(sel))
        if n > 1:
            var += (w[sel].sum() / total) ** 2 * x[sel].var() / n
    return mean, float(np.sqrt(var))

"""Gaussian linear mixed model with one grouping factor, by profiled (RE)ML.

The method is the penalized least squares formulation of Bates, Mächler,
Bolker and Walker (2015, J Stat Softw 67(1), section 3); see
``dev-notes/design/lmm-profiled.md``. lme4's code was not read.

With one grouping factor, ``Lambda = I_G kron T`` and ``Z'Z`` is block
diagonal, so the sparse Cholesky factor of ``Lambda' Z' Z Lambda + I`` is one
``q x q`` factor per group. Every term of the profiled deviance comes from
per-group sums (``Z_g'Z_g``, ``Z_g'X_g``, ``Z_g'y_g``) that are formed once,
so one evaluation costs ``O(G q^2 p)`` and does not touch the rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

_LOWER = 1e-5  # lower bound of the diagonal of T (relative standard deviations)


@dataclass
class LmmResult:
    coefficients: np.ndarray
    covariance: np.ndarray
    sigma2: float
    group_covariance: np.ndarray
    blups: np.ndarray  # (G, q)
    deviance: float
    theta: np.ndarray
    n_iter: int
    function_evals: int
    converged: bool


class _Sums:
    """Per-group cross products and the totals the deviance needs."""

    def __init__(self, x: np.ndarray, z: np.ndarray, y: np.ndarray, group: np.ndarray, n_groups: int) -> None:
        order = np.argsort(group, kind="stable")
        g = group[order]
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        if starts.size != n_groups:
            raise ValueError("every group level needs at least one row")
        xs, zs, ys = x[order], z[order], y[order]
        q, p = z.shape[1], x.shape[1]
        self.ztz = np.add.reduceat(zs[:, :, None] * zs[:, None, :], starts, axis=0)
        self.ztx = np.add.reduceat(zs[:, :, None] * xs[:, None, :], starts, axis=0)
        self.zty = np.add.reduceat(zs * ys[:, None], starts, axis=0)
        self.ztxy = np.concatenate([self.ztx, self.zty[:, :, None]], axis=2)
        self.xtx = x.T @ x
        self.xty = x.T @ y
        self.yty = float(y @ y)
        self.n, self.p, self.q = x.shape[0], p, q
        self.tri = np.tril_indices(q)


@dataclass
class _Parts:
    logdet_l: float
    logdet_rx: float
    r2: float
    beta: np.ndarray
    rx: np.ndarray  # lower Cholesky factor of X'X - R_ZX'R_ZX
    l_g: np.ndarray
    rzx: np.ndarray
    cu: np.ndarray


def _chol(a: np.ndarray) -> np.ndarray:
    """Lower Cholesky factors of a stack of small SPD matrices, looping over the q columns only."""
    q = a.shape[1]
    out = np.zeros_like(a)
    for j in range(q):
        d = a[:, j, j] - np.einsum("gk,gk->g", out[:, j, :j], out[:, j, :j])
        out[:, j, j] = np.sqrt(d)
        for i in range(j + 1, q):
            out[:, i, j] = (a[:, i, j] - np.einsum("gk,gk->g", out[:, i, :j], out[:, j, :j])) / out[:, j, j]
    return out


def _forward(l_g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve L_g X_g = B_g for a stack of lower-triangular L_g; B is (G, q, m)."""
    q = l_g.shape[1]
    out = np.empty_like(b)
    for i in range(q):
        acc = b[:, i, :] - np.einsum("gk,gkm->gm", l_g[:, i, :i], out[:, :i, :])
        out[:, i, :] = acc / l_g[:, i, i][:, None]
    return out


def _backward(l_g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve L_g' X_g = B_g; B is (G, q, m)."""
    q = l_g.shape[1]
    out = np.empty_like(b)
    for i in reversed(range(q)):
        acc = b[:, i, :] - np.einsum("gk,gkm->gm", l_g[:, i + 1 :, i], out[:, i + 1 :, :])
        out[:, i, :] = acc / l_g[:, i, i][:, None]
    return out


def _lambda(theta: np.ndarray, s: _Sums) -> np.ndarray:
    t = np.zeros((s.q, s.q), dtype=theta.dtype)
    t[s.tri] = theta
    return t


def _parts(theta: np.ndarray, s: _Sums) -> _Parts:
    t = _lambda(theta, s)
    a = t.T @ s.ztz @ t
    a[:, np.arange(s.q), np.arange(s.q)] += 1.0
    l_g = _chol(a)
    rhs = _forward(l_g, t.T @ s.ztxy)
    rzx, cu = rhs[:, :, :-1], rhs[:, :, -1]
    flat = rhs.reshape(-1, rhs.shape[2])
    cross = flat.T @ flat
    xtx = s.xtx - cross[:-1, :-1]
    cb = s.xty - cross[:-1, -1]
    rx = np.linalg.cholesky(xtx)
    cx = linalg.solve_triangular(rx, cb, lower=True)
    beta = linalg.solve_triangular(rx.T, cx, lower=False)
    r2 = float(s.yty - cross[-1, -1] - cx @ cx)
    diag = l_g[:, np.arange(s.q), np.arange(s.q)]
    return _Parts(
        logdet_l=2.0 * float(np.sum(np.log(diag))),
        logdet_rx=2.0 * float(np.sum(np.log(np.diag(rx)))),
        r2=r2,
        beta=beta,
        rx=rx,
        l_g=l_g,
        rzx=rzx,
        cu=cu,
    )


def _gradient(theta: np.ndarray, parts: _Parts, s: _Sums, reml: bool) -> np.ndarray:
    """d deviance / d theta from the per-group sums (see the design note).

    With ``V = I + Z Sigma Z'`` (``Sigma = T T'``) and ``P`` the REML projection,
    ``d dev / d Sigma = sum_g Z_g' P_gg Z_g - m / r2 * (Z_g' P y)(Z_g' P y)'``
    (ML: ``V^-1`` in place of ``P_gg`` and ``m = n``). Then ``d / dT = 2 M T``.
    """
    t = _lambda(theta, s)
    w = _forward(parts.l_g, t.T @ s.ztz)  # L^-1 T' Z'Z
    wt = np.swapaxes(w, 1, 2)
    zvz = s.ztz - wt @ w
    zvx = s.ztx - wt @ parts.rzx
    zvy = s.zty - (wt @ parts.cu[:, :, None])[:, :, 0]
    zpy = zvy - zvx @ parts.beta
    if reml:
        c_half = linalg.solve_triangular(parts.rx, np.eye(s.p), lower=True)  # C = c_half' c_half
        e = zvx @ c_half.T
        zpz = zvz - e @ np.swapaxes(e, 1, 2)
        m = s.n - s.p
    else:
        zpz = zvz
        m = s.n
    big_m = zpz.sum(axis=0) - (m / parts.r2) * (zpy.T @ zpy)
    return (2.0 * big_m @ t)[s.tri]


def _deviance(parts: _Parts, s: _Sums, reml: bool) -> float:
    if reml:
        m = s.n - s.p
        return parts.logdet_l + parts.logdet_rx + m * (1.0 + np.log(2.0 * np.pi * parts.r2 / m))
    return parts.logdet_l + s.n * (1.0 + np.log(2.0 * np.pi * parts.r2 / s.n))


def fit_lmm_pls(
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    *,
    reml: bool = True,
) -> LmmResult:
    """Fit ``y = X beta + Z_g b_g + e`` with ``b_g ~ N(0, Sigma)`` and one grouping factor.

    ``group`` holds integer codes ``0..G-1``. ``z`` has the ``q`` random-effect
    columns (intercept and slopes) for every row.
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    group = np.asarray(group, dtype=int)
    n_groups = int(group.max()) + 1 if group.size else 0
    # Work on the OLS residual: beta shifts by the OLS fit exactly, and y'y is
    # no longer large next to the penalized residual sum of squares.
    beta_ols, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta_ols
    s = _Sums(x, z, resid, group, n_groups)
    q = s.q
    theta0 = np.eye(q)[s.tri]
    diag_at = np.flatnonzero(s.tri[0] == s.tri[1])
    bounds = [(_LOWER, None) if i in set(diag_at.tolist()) else (None, None) for i in range(theta0.size)]
    evals = 0

    def f_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evals
        evals += 1
        parts = _parts(theta, s)
        return float(_deviance(parts, s, reml)), _gradient(theta, parts, s, reml)

    def run(start: np.ndarray) -> optimize.OptimizeResult:
        return optimize.minimize(
            f_and_grad,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            # ftol 1e-10 stops within about 1e-10 of the deviance optimum; tighter
            # settings only add line searches that do not move theta.
            options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 500},
        )

    res = run(theta0)
    n_iter = int(res.nit)
    theta = np.asarray(res.x, dtype=float)
    # The bound sits just above 0: the deviance is even in each diagonal entry
    # of T, so at exactly 0 its gradient is 0 and a step that lands there looks
    # stationary. An entry left on the bound is then set to 0 if that is no worse.
    on_bound = [i for i in diag_at if theta[i] <= _LOWER * (1 + 1e-9)]
    if on_bound:
        trial = theta.copy()
        trial[on_bound] = 0.0
        if _deviance(_parts(trial, s), s, reml) <= res.fun:
            theta = trial
    parts = _parts(theta, s)
    dev = _deviance(parts, s, reml)
    df = s.n - s.p if reml else s.n
    sigma2 = parts.r2 / df
    rx_inv = linalg.solve_triangular(parts.rx, np.eye(s.p), lower=True)
    covariance = sigma2 * (rx_inv.T @ rx_inv)
    t = _lambda(theta, s)
    beta = parts.beta + beta_ols
    # u_g solves L_g' u_g = cu_g - R_ZX,g beta (beta of the residual problem).
    rhs = parts.cu - np.einsum("gqi,i->gq", parts.rzx, parts.beta)
    u = _backward(parts.l_g, rhs[:, :, None])[:, :, 0]
    blups = u @ t.T
    return LmmResult(
        coefficients=beta,
        covariance=covariance,
        sigma2=float(sigma2),
        group_covariance=sigma2 * (t @ t.T),
        blups=blups,
        deviance=float(dev),
        theta=theta,
        n_iter=n_iter,
        function_evals=evals,
        converged=bool(res.success),
    )

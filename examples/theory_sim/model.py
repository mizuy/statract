"""テキスト全体で使う、ただ 1 つの例（作り例。実データではない）。

「見えない病変と、見逃す検査」
  状態：0 正常、1 病変、2 がん（吸収。がんはなれば必ず分かる）。
  率（1 年あたり）：正常 → 病変 λ = 0.02、病変 → がん μ = 0.01（文献値として固定）。
  検査：病変があれば確率 d = 0.6 で見つけて切除する（正常に戻る）。

例のデータ：50 歳で全員正常。60 歳の時点でがんになっていない 3,000 人が 1 回目の検査を受け、
1〜5 年後（人ごとに等確率）に 2 回目を受ける。2 回目までにがんになった人は「中間期がん」として記録する。
1 人の記録は (y1, y2, g)。y1 ∈ {0, 1}、y2 ∈ {0, 1, 2}（2 = 2 回目までにがん）、g は間隔（年）。
推定するのは λ と d。μ は固定。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit, logit

STATES = ["正常", "病変", "がん"]
TRUE = dict(lam=0.02, mu=0.01, d=0.6)
LAM, MU, D = TRUE["lam"], TRUE["mu"], TRUE["d"]
T0 = 10.0  # 50 → 60 歳
N = 3000
START = np.array([np.log(0.035), logit(0.35)])  # 推定の出発点（わざと遠く）


# ---------- 第 I 部：率の行列とコホート ----------
def generator(lam=LAM, mu=MU):
    """率の行列 Q（行の和 0）。"""
    return np.array([[-lam, lam, 0.0], [0.0, -mu, mu], [0.0, 0.0, 0.0]])


def transition(lam=LAM, mu=MU, t=1.0):
    """t 年の遷移確率行列 P(t) = exp(Q t)。"""
    return expm(generator(lam, mu) * t)


def screen(x, d=D):
    """コホートの検査：病変の割合のうち d を正常へ。返り値は (検査後, 見つかった割合)。"""
    f = x[1] * d
    return np.array([x[0] + f, x[1] - f, x[2]]), f


def cohort(lam=LAM, mu=MU, d=D, age0=50, age1=85, exams=()):
    """1 年ずつ x ← x P。exams の年齢で検査。返り値は (年齢の配列, 割合の行列, 検査の回数の期待値)。"""
    P = transition(lam, mu, 1.0)
    x = np.array([1.0, 0.0, 0.0])
    xs, n_exam = [x.copy()], 0.0
    for age in range(age0 + 1, age1 + 1):
        x = x @ P
        if age in exams:
            n_exam += x[0] + x[1]  # がんでない人が検査を受ける
            x, _ = screen(x, d)
        xs.append(x.copy())
    return np.arange(age0, age1 + 1), np.array(xs), n_exam


def microsim(lam=LAM, mu=MU, d=D, n=20000, age0=50, age1=85, exams=(), seed=0):
    """1 人ずつ 1 年ごとにさいころを振る。返り値は (年齢, 各年の状態 [年, 人], 検査の回数)。
    乱数は 1 年ごとに「遷移用」と「検査用」を必ず引く（戦略を変えても同じ人が同じ運命をたどる）。"""
    rng = np.random.default_rng(seed)
    cum = transition(lam, mu, 1.0).cumsum(axis=1)
    s = np.zeros(n, dtype=int)
    hist, n_exam = [s.copy()], 0
    for age in range(age0 + 1, age1 + 1):
        u, v = rng.random(n), rng.random(n)
        s = (u[:, None] > cum[s]).sum(axis=1)
        if age in exams:
            n_exam += (s < 2).sum()
            s = np.where((s == 1) & (v < d), 0, s)
        hist.append(s.copy())
    return np.arange(age0, age1 + 1), np.array(hist), n_exam


# ---------- 遷移確率の閉じた式（xp=numpy でも xp=jax.numpy でも動く） ----------
def p00(lam, t, xp=np):
    return xp.exp(-lam * t)


def p01(lam, mu, t, xp=np):
    """正常 → t 年後に病変（がんになっていない）。λ = μ でも割り算が壊れない形。"""
    x = (lam - mu) * t
    ratio = -xp.expm1(-x) / x
    return lam * t * xp.exp(-mu * t) * ratio


def p11(mu, t, xp=np):
    return xp.exp(-mu * t)


def prev60(lam, mu=MU, xp=np):
    """60 歳でがんになっていない人のうち、病変を持つ割合 π。"""
    a, b = p00(lam, T0, xp), p01(lam, mu, T0, xp)
    return b / (a + b)


# ---------- 例のデータ ----------
DATA_SEED = 10  # 例のデータの乱数（推定値が真の値に近い組を選んだ）


def simulate(n=N, lam=LAM, d=D, mu=MU, seed=DATA_SEED):
    """1 人ずつ連続時間でさいころを振って (y1, y2, g) を作る。"""
    rng = np.random.default_rng(seed)
    g = rng.integers(1, 6, n).astype(float)
    pi = prev60(lam, mu)
    les = rng.random(n) < pi  # 60 歳で病変（がんでない人の中で）
    y1 = les & (rng.random(n) < d)
    les = les & ~y1  # 見つけた病変は切除
    # 60 歳以降：病変のある人はがんまでの時間、ない人は病変ができるまでの時間とその後のがんまでの時間
    t_onset = np.where(les, 0.0, rng.exponential(1 / lam, n))
    t_cancer = t_onset + rng.exponential(1 / mu, n)
    cancer = t_cancer < g
    lesion_at_g = (t_onset < g) & ~cancer
    found2 = lesion_at_g & (rng.random(n) < d)
    y2 = np.where(cancer, 2, found2.astype(int))
    return y1.astype(int), y2, g


def probs(lam, d, y1, g, mu=MU, xp=np):
    """各人の P(y1=1)、P(y2=1)、P(y2=2)。"""
    pi = prev60(lam, mu, xp)
    pr1 = d * pi
    q = (1 - y1) * pi * (1 - d) / (1 - pi * d)  # 1 回目の後に病変が残っている確率
    les = (1 - q) * p01(lam, mu, g, xp) + q * p11(mu, g, xp)
    can = 1 - (1 - q) * (p00(lam, g, xp) + p01(lam, mu, g, xp)) - q * p11(mu, g, xp)
    return pr1, d * les, can


def loglik_i(lam, d, y1, y2, g, use2=True, mu=MU, xp=np):
    """1 人ずつの対数尤度 log P(y1) + log P(y2 | y1)。xp=jax.numpy にすると自動微分できる。"""
    pr1, f2, can = probs(lam, d, y1, g, mu, xp)
    l1 = y1 * xp.log(pr1) + (1 - y1) * xp.log(1 - pr1)
    if not use2:
        return l1
    e1, e2 = (y2 == 1) * 1.0, (y2 == 2) * 1.0
    return l1 + e1 * xp.log(f2) + e2 * xp.log(can) + (1 - e1 - e2) * xp.log(1 - f2 - can)


def nll(theta, data, use2=True):
    """theta = (log λ, logit d) の負の対数尤度。"""
    return -loglik_i(np.exp(theta[0]), expit(theta[1]), *data, use2=use2).sum()


def fit(data, start=START, use2=True, path=None, method="L-BFGS-B"):
    cb = None
    if path is not None:
        path.append(np.array(start, dtype=float))
        cb = lambda xk: path.append(xk.copy())  # noqa: E731
    return minimize(nll, np.array(start, dtype=float), args=(data, use2), method=method, callback=cb)


def hessian(f, x, h=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


# ---------- statract.calib で書く（第 7〜12 章） ----------
EDGES = [(0, 1), (1, 2)]  # 正常 → 病変（λ）、病変 → がん（μ）
NAMES = ["log_lam", "logit_d"]


def nll_closed(data, use2=True, mu=MU):
    """閉じた式（第 6 章）の NLL を、JAX で微分できる関数 theta -> NLL として返す。"""
    import jax
    import jax.numpy as jnp
    import statract.calib  # noqa: F401  JAX を 64 ビットの精度にする
    y1, y2, g = (jnp.asarray(v) for v in data)

    def f(theta):
        lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
        return -loglik_i(lam, d, y1, y2, g, use2=use2, mu=mu, xp=jnp).sum()
    return f


def nll_forward(data, use2=True, mu=MU):
    """同じ NLL を、率の行列と前向きアルゴリズム（第 10 章）で組み立てる。
    閉じた式を使わないので、状態や検査が増えてもこのまま書ける。"""
    import jax
    import jax.numpy as jnp
    from statract.calib import exam_matrices, forward_loglik, generator, transition, unique_times
    y1, y2, g = data
    y = jnp.asarray(np.stack([y1, y2], axis=1))
    gaps, idx = unique_times(np.stack([np.zeros_like(g), g], axis=1))  # 1 回目までは 0 年（単位行列）
    w = jnp.asarray(np.stack([np.ones_like(g), np.full_like(g, 1.0 if use2 else 0.0)], axis=1))

    def f(theta):
        lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
        Q = generator(3, EDGES, jnp.stack([lam, jnp.asarray(mu)]))
        p60 = transition(Q, T0)[0].at[2].set(0.0)  # 60 歳の状態（がんの人は検査を受けないので除く）
        P = transition(Q, gaps)[idx]  # 人ごと、検査ごとの遷移確率行列
        em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})  # 病変は d で発見→切除、がんは必ず分かる
        return -forward_loglik(p60, P, em, y, reset=rs, weight=w).sum()
    return f


def fit_calib(data, use2=True, start=START):
    """statract.calib.fit_mle で最尤推定。勾配とヘッセ行列は自動微分。"""
    from statract.calib import fit_mle
    return fit_mle(nll_closed(data, use2), start, names=NAMES)


LAM_PRIOR = (np.log(0.01), 1.0)  # log λ の事前分布の中心と SD。中心は「文献ではおよそ年 1%」という想定で、真の値（0.02）ではない


def log_prior(theta, d_prior=(2, 2), lam_prior=LAM_PRIOR):
    """第 12 章の弱い事前分布：log λ ~ 正規(log 0.01, 1)、d ~ Beta(a, b)。
    (log λ, logit d) のスケールの密度にしてある（Beta を logit に直すと a log d + b log(1−d)）。"""
    import jax
    a, b = d_prior
    m, s = lam_prior
    return (-0.5 * ((theta[0] - m) / s) ** 2
            + a * jax.nn.log_sigmoid(theta[1]) + b * jax.nn.log_sigmoid(-theta[1]))


def prior_draws(n, seed=0, d_prior=(2, 2), lam_prior=LAM_PRIOR):
    """事前分布から λ と d を引く（事前予測シミュレーション、第 12 章）。"""
    rng = np.random.default_rng(seed)
    m, s = lam_prior
    return np.exp(rng.normal(m, s, n)), rng.beta(*d_prior, n)


def nuts_calib(data, use2=True, d_prior=(2, 2), seed=0, num_chains=4, num_samples=1000, dense_mass=True,
               lam_prior=LAM_PRIOR):
    """statract.calib.fit_nuts で事後分布の標本（NUTS）。返り値の .draws は [鎖, 標本, (log λ, logit d)]。
    曲がった谷（1 回目だけのとき）では dense_mass=False のほうがよく混ざる（第 12 章）。"""
    from statract.calib import fit_nuts
    r = fit_calib(data, use2)
    return fit_nuts(nll_closed(data, use2), r.x, log_prior=lambda th: log_prior(th, d_prior, lam_prior),
                    names=NAMES, seed=seed, num_chains=num_chains, num_samples=num_samples, dense_mass=dense_mass)


# ---------- 第 IV 部：集計した目標値と、そのシミュレーション ----------
def targets(data):
    """目標 1：1 回目で見つかった割合。目標 2：2 回目を受けた人（中間期がんを除く）で見つかった割合。"""
    y1, y2, g = data
    k2 = y2 != 2
    return dict(x1=int(y1.sum()), n1=len(y1), x2=int((y2 == 1).sum()), n2=int(k2.sum()))


def draw_u(n, seed):
    return np.random.default_rng(seed).random((8, n))


def sim_targets(lam, d, u, mu=MU):
    """乱数 u（8 種類 × 人数）を固定して 50 歳から歩かせ、2 つの目標に当たる割合を返す。"""
    t_on = -np.log(u[0]) / lam
    t_ca = t_on - np.log(u[1]) / mu
    ok = t_ca >= T0  # 60 歳でがんでない人だけが検査を受ける
    les60 = (t_on < T0) & ok
    f1 = les60 & (u[2] < d)
    g = 1 + np.floor(u[3] * 5)
    # 60 歳以降。見つけた人は新しく歩き直す。見逃した人・病変のない人は続きを歩く（指数分布は記憶がない）
    on2 = np.where(f1, T0 - np.log(u[4]) / lam, t_on)
    ca2 = np.where(f1, on2 - np.log(u[5]) / mu, t_ca)
    cancer = ok & (ca2 < T0 + g)
    les2 = ok & ~cancer & (on2 < T0 + g)
    f2 = les2 & (u[6] < d)
    n1 = ok.sum()
    return f1.sum() / n1, f2.sum() / (n1 - cancer.sum())


def exact_targets(lam, d, mu=MU):
    """sim_targets の期待値（閉じた式）。g は 1〜5 年で等確率。"""
    pi = prev60(lam, mu)
    m1 = d * pi
    gs = np.arange(1, 6.0)
    f2, can = 0.0, 0.0
    for y1v, w in [(1, m1), (0, 1 - m1)]:
        _, a, b = probs(lam, d, np.full(5, y1v), gs, mu)
        f2 += w * a.mean(); can += w * b.mean()
    return m1, f2 / (1 - can)


# ---------- 第 V 部：例の CEA ----------
CEA = dict(c_exam=50_000, c_cancer=2_000_000, q_loss=2.0)
EXAMS = (60, 65, 70, 75)


def cea(lam=LAM, d=D, mu=MU, c_exam=CEA["c_exam"], c_cancer=CEA["c_cancer"], q_loss=CEA["q_loss"]):
    """検査なし vs 60〜75 歳に 5 年ごと。返り値は (増分費用, 増分 QALY, がん累積 なし, がん累積 あり)。割引なし。"""
    _, xa, _ = cohort(lam, mu, d)
    _, xb, ne = cohort(lam, mu, d, exams=EXAMS)
    ca, cb = xa[-1, 2], xb[-1, 2]
    dc = ne * c_exam + (cb - ca) * c_cancer
    dq = (ca - cb) * q_loss
    return dc, dq, ca, cb

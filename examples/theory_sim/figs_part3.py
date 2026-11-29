"""第 III 部（10〜12 章）の図と数字。python figs_part3.py → theory_sim_out/figures/ と標準出力。statract.calib（JAX、NumPyro）を使う。"""

from pathlib import Path
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, save  # noqa: E402
from model import D, LAM, MU, START, fit_calib, hessian, loglik_i, nll, nll_closed, nll_forward, nuts_calib, p00, p01, prev60, prior_draws, probs, simulate, transition  # noqa: E402

DATA = simulate()
y1, y2, g = DATA


# ---- 10 章：前向きアルゴリズム（1 人の系列） ----
def forward_one(lam, d, ages, ys, mu=MU, start_age=50.0):
    """状態 (正常, 病変, がん) の確率を、検査ごとに「進める → 所見で更新」する。"""
    p = np.array([1.0, 0.0, 0.0])
    t, trace, ll = start_age, [], 0.0
    for a, y in zip(ages, ys):
        p = p @ transition(lam, mu, a - t)                        # 進める
        trace.append(("前", a, p[1] / (p[0] + p[1])))
        e = np.array([0.0, d, 0.0]) if y else np.array([1.0, 1 - d, 0.0])  # がんでなく、この所見が出る確率
        c = p @ e
        ll += np.log(c)
        p = p * e / c                                               # 所見で更新
        if y:
            p = np.array([1.0, 0.0, 0.0])                           # 切除
        trace.append(("後", a, p[1]))
        t = a
    return trace, ll


def ch10():
    ages, ys = [60, 61, 64, 67], [0, 0, 1, 0]
    trace, ll = forward_one(LAM, D, ages, ys)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    xs = [a + (0.0 if k == "前" else 0.25) for k, a, _ in trace]
    ax.plot(xs, [p * 100 for _, _, p in trace], "-", color=GREY, lw=1)
    for (k, a, p), x in zip(trace, xs):
        ax.plot(x, p * 100, "o" if k == "前" else "s", color=C[1] if k == "前" else C[0], ms=7)
    for a, y in zip(ages, ys):
        ax.text(a + 0.12, 21.5, "所見あり" if y else "所見なし", ha="center", fontsize=9.5, color=C[1] if y else "k")
    ax.plot([], [], "o", color=C[1], label="検査の直前（時間で進めた後）")
    ax.plot([], [], "s", color=C[0], label="検査の直後（所見で更新した後）")
    ax.set_xlabel("年齢"); ax.set_ylabel("病変がある確率（%）")
    ax.set_ylim(0, 30)
    ax.set_title("1 人の系列：進める → 所見で更新、を繰り返す", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    print("ch10 例の人の対数尤度", round(ll, 3), [(k, a, round(p, 4)) for k, a, p in trace])

    # 個人差：陰性が続いた後の発見割合（3 年ごとの検査、60 歳から）
    ax = axes[1]
    rng = np.random.default_rng(4)
    n = 400000
    out = {}
    for sd, col, lab in [(0.0, C[0], "個人差なし"), (1.0, C[1], "個人差あり（λ に人ごとの倍率）")]:
        u = np.exp(sd * rng.standard_normal(n) - 0.5 * sd ** 2)
        lam = LAM * u
        has = rng.random(n) < 1 - np.exp(-lam * 10)
        alive = np.ones(n, bool)
        rates = []
        for k in range(6):
            found = has & (rng.random(n) < D)
            rates.append(found[alive].mean() * 100)
            alive &= ~found
            has = (has & ~found) | (rng.random(n) < 1 - np.exp(-lam * 3))
        out[sd] = rates
        ax.plot(range(6), rates, "-o", color=col, lw=2, label=lab)
    ax.set_xlabel("それまでに続いた「所見なし」の回数（3 年ごとの検査）")
    ax.set_ylabel("次の検査で見つかる割合（%）")
    ax.set_title("個人差があると、陰性が続くほど次の発見が減る", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, None)
    save(fig, "ch10_forward.png")
    print("ch10 個人差", {k: np.round(v, 1).tolist() for k, v in out.items()})


# ---- 11 章：計算グラフ ----
def ch11_graph():
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.2); ax.axis("off")
    N = {"t0": (0.6, 2.9, 0.9, r"$\theta_0$"), "t1": (0.6, 1.1, 0.9, r"$\theta_1$"),
         "lam": (2.4, 2.9, 1.7, r"$\lambda=e^{\theta_0}$"), "d": (2.4, 1.1, 1.7, r"$d=\sigma(\theta_1)$"),
         "a": (4.8, 2.9, 2.0, r"$\pi(\lambda)$"), "p": (7.0, 2.0, 1.5, r"$p_1=d\,\pi$"),
         "l": (9.6, 2.0, 2.9, r"$\ell=y\log p_1+(1-y)\log(1-p_1)$"), "nll": (12.2, 2.0, 1.3, r"$-\sum\ell$")}
    for x, y, w, t in N.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.32), w, 0.64, boxstyle="round,pad=0.03", fc=C[0] + "22", ec=C[0]))
        ax.text(x, y, t, ha="center", va="center", fontsize=11)
    E = [("t0", "lam", r"$\lambda$"), ("t1", "d", r"$d(1-d)$"), ("lam", "a", r"$\pi'(\lambda)$"),
         ("a", "p", r"$d$"), ("d", "p", r"$\pi$"), ("p", "l", r"$\frac{y}{p_1}-\frac{1-y}{1-p_1}$"), ("l", "nll", r"$-1$")]
    for a, b, lab in E:
        xa, ya, wa, _ = N[a]; xb, yb, wb, _ = N[b]
        p0, p1 = (xa + wa / 2, ya), (xb - wb / 2, yb)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color="k", lw=1))
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.22, lab, ha="center", fontsize=10, color=C[1])
    ax.text(6.5, 3.95, "前向き：左から右へ値を計算。逆向き：右から左へ、矢印の上の局所の微分（橙）を掛けていく", ha="center", fontsize=10.5)
    ax.text(6.5, 0.25, r"$\partial(-\sum\ell)/\partial\theta_0=(-1)\times(\frac{y}{p_1}-\frac{1-y}{1-p_1})\times d\times \pi'(\lambda)\times\lambda$" + "　（連鎖律。1 回の逆向きで θ0 も θ1 も出る）",
            ha="center", fontsize=10.5, color=C[1])
    save(fig, "ch11_graph.png")


# ---- 11 章：JAX で尤度と勾配 ----
def ch11():
    import jax
    f = nll_closed(DATA)
    fg = jax.jit(jax.value_and_grad(f))
    t0 = time.time()
    fg(START)[0].block_until_ready()
    t_compile = time.time() - t0

    def fgn(v):
        a, b = fg(v)
        return float(a), np.asarray(b)

    ts_ad, ts_nd, ts_fm = [], [], []
    for _ in range(20):
        t0 = time.time(); r_ad = minimize(fgn, START, jac=True, method="L-BFGS-B"); ts_ad.append(time.time() - t0)
        t0 = time.time(); r_nd = minimize(nll, START, args=(DATA,), method="L-BFGS-B"); ts_nd.append(time.time() - t0)
    r = fit_calib(DATA)
    print(f"ch11 compile {t_compile:.2f}s; autodiff nfev {r_ad.nfev} {np.median(ts_ad)*1000:.1f}ms est {np.exp(r_ad.x[0]):.4f} {expit(r_ad.x[1]):.3f};"
          f" numeric nfev {r_nd.nfev} {np.median(ts_nd)*1000:.1f}ms est {np.exp(r_nd.x[0]):.4f} {expit(r_nd.x[1]):.3f}")
    print("ch11 fit_mle", r.x.round(4), "se", r.se.round(4), "nit", r.nit, "\n", r.table())
    print("ch11 numpy と JAX（閉じた式）と JAX（前向き）の NLL", nll(START, DATA), float(f(START)), float(nll_forward(DATA)(START)))
    return r


# ---- 12 章：ベイズ（NUTS） ----
def draws(res):
    """NutsResult から λ と d の標本（鎖 × 標本）。"""
    return np.exp(res.draws[:, :, 0]), expit(res.draws[:, :, 1])


def ch12(r_mle):
    t0 = time.time()
    res = nuts_calib(DATA, seed=1)
    t_s = time.time() - t0
    tf = {"log_lam": np.exp, "logit_d": expit}
    print("ch12 NUTS", round(t_s, 1), "s divergences", res.divergences, "\n", res.summary(transform=tf))
    lam_c, d_c = draws(res)
    lam_s, d_s = lam_c.ravel(), d_c.ravel()
    print("ch12 2 回目も lam", np.round(np.quantile(lam_s, [0.025, 0.5, 0.975]), 4), "d", np.round(np.quantile(d_s, [0.025, 0.5, 0.975]), 3),
          "相関(log λ, logit d)", np.corrcoef(np.log(lam_s), logit(d_s))[0, 1].round(3))
    # 1 回目だけだと谷が曲がる。質量行列は対角にする（dense だと発散が出て混ざりが悪い）
    r1 = nuts_calib(DATA, use2=False, seed=2, num_samples=2000, dense_mass=False)
    r2 = nuts_calib(DATA, use2=False, d_prior=(30, 20), seed=3, num_samples=2000, dense_mass=False)
    print("ch12 1 回目だけ 発散", r1.divergences, r2.divergences, "\n", r1.summary(transform=tf), "\n", r2.summary(transform=tf))
    l1, d1 = draws(r1)
    l2, d2 = draws(r2)
    for nm, lc, dc in [("1 回目だけ", l1, d1), ("1 回目だけ＋d の事前情報", l2, d2)]:
        for v, x in [("lam", lc), ("d", dc)]:
            print("ch12", nm, v, np.round(np.quantile(x.ravel(), [0.025, 0.5, 0.975]), 4))
    print("ch12 Beta(30,20) 95%", beta_dist(30, 20).ppf([0.025, 0.975]).round(3))
    lp = prior_draws(20000, seed=4)
    print("ch12 弱い事前分布 lam 95%", np.round(np.quantile(lp[0], [0.025, 0.975]), 4))
    ch12_ridge(l1, d1, *lp)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for c in range(4):
        ax.plot(d_c[c][:300], lw=0.7, alpha=0.8)
    ax.set_xlabel("標本の番号（4 本の鎖の最初の 300 個）"); ax.set_ylabel("d")
    ax.set_title("NUTS の鎖：よく混ざっている", fontsize=10.5)
    ax = axes[1]
    ax.plot(lam_s, d_s, ".", color=C[0], ms=2, alpha=0.3, label="事後分布の標本（NUTS）")
    t = np.linspace(0, 2 * np.pi, 200)
    L = np.linalg.cholesky(r_mle.cov)
    pts = r_mle.x[:, None] + 2.45 * L @ np.vstack([np.cos(t), np.sin(t)])
    ax.plot(np.exp(pts[0]), expit(pts[1]), color=C[1], lw=1.8, label="最尤法＋ヘッセ行列の 95% 楕円")
    ax.plot(LAM, D, "*", color="k", ms=12, label="真の値")
    ax.set_xlabel("λ"); ax.set_ylabel("d")
    ax.set_title("事後分布と最尤法はほぼ一致（データが多いとき）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[2]
    bins = np.linspace(0.05, 0.98, 60)
    ax.hist(d1.ravel(), bins=bins, density=True, color=GREY, alpha=0.6, label="1 回目だけ＋弱い事前分布")
    ax.hist(d2.ravel(), bins=bins, density=True, color=C[2], alpha=0.6, label="1 回目だけ＋d の事前情報")
    ax.hist(d_s, bins=bins, density=True, color=C[0], alpha=0.6, label="2 回目も＋弱い事前分布")
    xx = np.linspace(0.01, 0.99, 200)
    ax.plot(xx, beta_dist(2, 2).pdf(xx), color=GREY, ls="--", lw=1)
    ax.plot(xx, beta_dist(30, 20).pdf(xx), color=C[2], ls="--", lw=1)
    ax.set_xlabel("d"); ax.set_ylabel("密度")
    ax.set_title("データで決まらない分は事前分布が決める\n（破線は事前分布）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "ch12_bayes.png")

    # 事後予測チェック
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(lam_s), 300)
    fig, ax = plt.subplots(figsize=(8, 4))
    nin, ntot = 0, 0
    for prev, col, lab in [(0, C[0], "前回 所見なし"), (1, C[1], "前回 所見あり")]:
        obs, lo, hi, med = [], [], [], []
        for gg in range(1, 6):
            m = (g == gg) & (y1 == prev)
            obs.append((y2[m] == 1).mean() * 100)
            reps = []
            for k in idx:
                _, f2, can = probs(lam_s[k], d_s[k], y1[m], g[m])
                u = rng.random(m.sum())
                reps.append((u < f2).mean() * 100)
            lo.append(np.quantile(reps, 0.025)); hi.append(np.quantile(reps, 0.975)); med.append(np.median(reps))
            nin += lo[-1] <= obs[-1] <= hi[-1]; ntot += 1
        xs = np.arange(1, 6) + (0.08 if prev else -0.08)
        ax.vlines(xs, lo, hi, color=col, lw=6, alpha=0.3)
        ax.plot(xs, med, "_", color=col, ms=14)
        ax.plot(xs, obs, "o", color=col, ms=6, label=lab + "（点＝観測、帯＝事後予測 95%）")
    ax.set_xlabel("1 回目からの間隔（年）"); ax.set_ylabel("2 回目で見つかった割合（%）")
    ax.set_title("事後予測チェック：観測は予測の帯に入っているか", fontsize=10.5)
    ax.set_ylim(-0.5, 16)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "ch12_ppc.png")
    print("ch12 PPC 帯に入った", nin, "/", ntot)


# ---- 12 章：事前予測シミュレーション ----
def cancer85(lam, mu=MU):
    """検査なしで、50 歳の正常から 85 歳までにがんになる割合。"""
    return 1 - p00(lam, 35.0) - p01(lam, mu, 35.0)


TIGHT = (np.log(0.01), 0.7)   # 臨床の知識で上の裾を狭めた事前分布


def ch12_prior():
    q = lambda x: np.round(np.quantile(x, [0.025, 0.5, 0.975]), 3)
    rows = []
    for nm, lp in [("弱い事前分布 SD 1", None), ("狭めた事前分布 SD 0.7", TIGHT)]:
        lam, d = prior_draws(20000, seed=4, **({} if lp is None else {"lam_prior": lp}))
        pi, c85 = prev60(lam), cancer85(lam)
        print("ch12 事前予測", nm, "lam", q(lam), "60歳の有病率", q(pi), "1回目の発見", q(d * pi), "85歳までのがん", q(c85))
        rows.append((nm, pi, c85))
    obs = y1.mean()
    print("ch12 観測の 1 回目の発見割合", round(obs, 4), "真の 60 歳有病率", round(prev60(LAM), 4), "真の 85 歳がん", round(cancer85(LAM), 4))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, k, xl, tv in [(axes[0], 1, "60 歳で病変がある割合（%）", prev60(LAM)), (axes[1], 2, "検査なしで 85 歳までにがんになる割合（%）", cancer85(LAM))]:
        bins = np.linspace(0, 70 if k == 1 else 35, 50)
        for (nm, pi, c85), col in zip(rows, [GREY, C[0]]):
            ax.hist((pi if k == 1 else c85) * 100, bins=bins, density=True, color=col, alpha=0.55, label=nm)
        ax.axvline(tv * 100, color="k", lw=1, ls=":")
        ax.set_xlabel(xl); ax.set_yticks([])
    axes[0].set_title("事前分布が言っている 60 歳の有病率", fontsize=10.5)
    axes[1].set_title("事前分布が言っている 85 歳までのがん", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, "ch12_prior_pred.png")
    # 狭めた事前分布でも、2 回の検査のデータなら事後はほとんど変わらない
    rt = nuts_calib(DATA, seed=5, lam_prior=TIGHT)
    lt, dt = draws(rt)
    print("ch12 狭めた事前分布の事後 lam", q(lt.ravel()), "d", q(dt.ravel()), "発散", rt.divergences)


# ---- 12 章：1 回目だけでも、組み合わせ d·π(λ) は決まる ----
def ch12_ridge(l1, d1, lp, dp):
    lam, d = l1.ravel(), d1.ravel()
    p1 = d * prev60(lam)
    q = lambda x: np.round(np.quantile(x, [0.025, 0.5, 0.975]), 4)
    print("ch12 1 回目だけ p1", q(p1), "lam", q(lam), "d", q(d))
    # 95% 区間の幅を中央値で割った「相対的な幅」
    rel = lambda x: (np.quantile(x, 0.975) - np.quantile(x, 0.025)) / np.median(x)
    print("ch12 相対幅 lam", round(rel(lam), 2), "d", round(rel(d), 2), "p1", round(rel(p1), 3))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(lam, d, ".", color=C[0], ms=2, alpha=0.25, label="事後分布の標本（1 回目だけ）")
    ll = np.exp(np.linspace(np.log(0.008), np.log(0.12), 200))
    dd = np.median(p1) / prev60(ll)
    ax.plot(ll, np.where(dd <= 1, dd, np.nan), color=C[1], lw=1.8, label="d·π(λ) = 観測の発見割合 の曲線")
    ax.plot(LAM, D, "*", color="k", ms=12, label="真の値")
    ax.set_xscale("log"); ax.set_ylim(0, 1)
    ax.set_xlabel("λ（対数目盛）"); ax.set_ylabel("d")
    ax.set_title("λ と d は別々には決まらず、曲線に沿って広がる", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax = axes[1]
    bins = np.linspace(0, 3, 60)
    for x, col, nm in [(lam, GREY, "λ"), (d, C[2], "d"), (p1, C[0], "d·π(λ)（1 回目で見つかる割合）")]:
        ax.hist(x / np.median(x), bins=bins, density=True, color=col, alpha=0.55, label=nm)
    ax.set_xlabel("中央値に対する比"); ax.set_yticks([])
    ax.set_title("組み合わせ d·π(λ) だけは鋭く決まる", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch12_ridge.png")


# ---- 12 章：ランダムウォークと HMC（例の事後分布の上で） ----
def ch12_walk(r_mle):
    def logp(v):  # 一様な事前分布（変換したスケール）のときの対数事後
        return -nll(v, DATA)

    def grad(v, h=1e-6):
        return np.array([(logp(v + e) - logp(v - e)) / (2 * h) for e in np.eye(2) * h])
    x0 = np.array([np.log(0.012), logit(0.85)])
    rng = np.random.default_rng(3)
    x = x0.copy(); mh = [x.copy()]; acc = 0
    for _ in range(60):
        y = x + 0.08 * rng.standard_normal(2)
        if np.log(rng.random()) < logp(y) - logp(x):
            x = y; acc += 1
        mh.append(x.copy())
    x = x0.copy(); hmc = [x.copy()]; traj = []
    eps, L = 0.12, 25
    M = r_mle.hessian  # 質量行列（地形の曲がりに合わせる）
    Minv = np.linalg.inv(M)
    Lm = np.linalg.cholesky(M)
    for _ in range(8):
        p0 = Lm @ rng.standard_normal(2)
        q, p = x.copy(), p0 + 0.5 * eps * grad(x)
        path = [q.copy()]
        for i in range(L):
            q = q + eps * Minv @ p
            path.append(q.copy())
            if i < L - 1:
                p = p + eps * grad(q)
        p = p + 0.5 * eps * grad(q)
        if np.log(rng.random()) < logp(q) - 0.5 * p @ Minv @ p - logp(x) + 0.5 * p0 @ Minv @ p0:
            x = q
        traj.append(np.array(path)); hmc.append(x.copy())
    A = np.linspace(np.log(0.008), np.log(0.045), 120); B = np.linspace(logit(0.2), logit(0.95), 120)
    AA, BB = np.meshgrid(A, B)
    Z = np.array([nll(np.array([a, b]), DATA) for a, b in zip(AA.ravel(), BB.ravel())]).reshape(AA.shape)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax in axes:
        ax.contour(AA, BB, Z - Z.min(), levels=[0.5, 2, 4.5, 8, 15, 30], colors=GREY, linewidths=0.8)
    mh = np.array(mh)
    axes[0].plot(mh[:, 0], mh[:, 1], "-o", color=C[1], ms=3, lw=1)
    axes[0].set_title(f"ランダムウォーク：60 歩とも小刻み（受け入れ {acc} 回）", fontsize=10.5)
    for p in traj:
        axes[1].plot(p[:, 0], p[:, 1], "-", color=C[0], lw=0.8, alpha=0.6)
    hmc = np.array(hmc)
    axes[1].plot(hmc[:, 0], hmc[:, 1], "o", color=C[0], ms=5)
    axes[1].set_title("HMC：8 回で谷全体を行き来する（線は転がった道）", fontsize=10.5)
    for ax in axes:
        ax.plot(*x0, "ks", ms=7)
        ax.set_xlabel("log λ")
    axes[0].set_ylabel("logit d")
    save(fig, "ch12_mh_vs_hmc.png")


if __name__ == "__main__":
    ch10(); ch11_graph()
    r = ch11()
    ch12_walk(r)
    ch12_prior()
    ch12(r)

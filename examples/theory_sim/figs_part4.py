"""第 IV 部（13〜17 章）の図と数字。例のデータを 2 つの集計値（目標）にして、尤度を使わずに解く。"""

from pathlib import Path
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, save  # noqa: E402
import model as m  # noqa: E402

DATA = m.simulate()
T = m.targets(DATA)
X1, N1, X2, N2 = T["x1"], T["n1"], T["x2"], T["n2"]
O1, O2 = X1 / N1, X2 / N2
S1, S2 = np.sqrt(O1 * (1 - O1) / N1), np.sqrt(O2 * (1 - O2) / N2)
START = m.START
MLE = m.fit(DATA)
LAM_HAT, D_HAT = float(np.exp(MLE.x[0])), float(expit(MLE.x[1]))


def th(v):
    return float(np.exp(v[0])), float(expit(v[1]))


def chi2(a, b):
    return ((a - O1) / S1) ** 2 + ((b - O2) / S2) ** 2


def chi2_exact(lam, d):
    return chi2(*m.exact_targets(lam, d))


def chi2_sim(v, u):
    return chi2(*m.sim_targets(*th(v), u))


# ---------- 13 章 ----------
def ch13_timelines():
    """8 人の道のり。見やすいように λ と μ は高め。"""
    lam, mu, d = 0.07, 0.06, 0.6
    rng = np.random.default_rng(52)
    u = rng.random((8, 8))
    fig, ax = plt.subplots(figsize=(10, 4.0))
    for i in range(8):
        y = 8 - i
        t_on = 50 - np.log(u[0, i]) / lam
        t_ca = t_on - np.log(u[1, i]) / mu
        g = 1 + int(u[3, i] * 5)
        end = 60 + g
        ax.plot([50, 66], [y, y], color=GREY, lw=1)
        if t_ca < 60:
            ax.plot([t_on, t_ca], [y, y], color=C[1], lw=4, solid_capstyle="butt")
            ax.plot(t_ca, y, "s", color="k", ms=8)
            ax.text(t_ca + 0.3, y + 0.15, "60 歳前にがん（検査の対象外）", fontsize=8, color="k")
            continue
        found1 = t_on < 60 and u[2, i] < d
        if t_on < 60:
            ax.plot([t_on, 60], [y, y], color=C[1], lw=4, solid_capstyle="butt"); ax.plot(t_on, y, "o", color=C[1], ms=6)
        if found1:
            t_on = 60 - np.log(u[4, i]) / lam
            t_ca = t_on - np.log(u[5, i]) / mu
        a = max(t_on, 60)
        if a < end:
            ax.plot([a, min(t_ca, end)], [y, y], color=C[1], lw=4, solid_capstyle="butt")
            if t_on > 60:
                ax.plot(t_on, y, "o", color=C[1], ms=6)
        les1 = t_on < 60 or found1
        mk, col = ("v", C[0]) if found1 else (("x", "k") if (t_on < 60) else ("|", GREY))
        ax.plot(60, y, mk, color=col, ms=10, mew=2)
        if t_ca < end:
            ax.plot(t_ca, y, "s", color="k", ms=8)
            ax.text(t_ca + 0.2, y + 0.15, "中間期がん", fontsize=8)
        else:
            has2 = t_on < end
            f2 = has2 and u[6, i] < d
            mk, col = ("v", C[0]) if f2 else (("x", "k") if has2 else ("|", GREY))
            ax.plot(end, y, mk, color=col, ms=10, mew=2)
        ax.text(66.2, y, f"間隔 {g} 年", va="center", fontsize=8, color=GREY)
    ax.plot([], [], color=C[1], lw=4, label="病変あり")
    ax.plot([], [], "v", color=C[0], ms=9, label="検査で発見・切除")
    ax.plot([], [], "x", color="k", ms=9, mew=2, label="検査で見逃し")
    ax.plot([], [], "s", color="k", ms=8, label="がん")
    ax.set_yticks(range(1, 9), [f"{9 - k} 人目" for k in range(1, 9)])
    ax.set_xticks([50, 55, 60, 65], ["50 歳", "55", "60（1 回目）", "65"])
    ax.set_xlim(49.5, 68.5)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    ax.set_title("マイクロシミュレーション：1 人ずつさいころを振る（見やすいように率は高め）", fontsize=10.5)
    save(fig, "ch13_timelines.png")


SETS = [((LAM_HAT, D_HAT), C[0], f"A：λ {LAM_HAT:.4f}、d {D_HAT:.2f}（最尤推定値）"),
        ((0.040, 0.325), C[1], "B：λ 0.040、d 0.33（病変が多く見逃しも多い）"),
        ((0.0125, 0.921), C[3], "C：λ 0.0125、d 0.92（病変が少なく見逃しも少ない）")]


def ch13_targets():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    ax.errorbar([0, 1], [O1 * 100, O2 * 100], yerr=[1.96 * S1 * 100, 1.96 * S2 * 100], fmt="s", color="k", ms=8,
                capsize=6, label="目標値（観測 ± 95%）")
    rows, ps = [], []
    for k, ((l, d), col, lab) in enumerate(SETS):
        p1, p2 = m.exact_targets(l, d)
        ps.append((p1 * 100, p2 * 100))
        ax.plot([0.12 + 0.08 * k, 1.12 + 0.08 * k], [p1 * 100, p2 * 100], "o", color=col, ms=8, label=lab)
        rows.append((((p1 - O1) / S1) ** 2, ((p2 - O2) / S2) ** 2))
    ax.set_xticks([0.1, 1.1], ["目標 1：1 回目の検査で\n見つかった割合", "目標 2：2 回目の検査で\n見つかった割合"])
    ax.set_xlim(-0.4, 1.6)
    ax.set_ylabel("%")
    ax.set_title("3 つのパラメータの組と、2 つの目標値", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_ylim(0, 13)
    ax = axes[1]
    rows = np.array(rows)
    x = np.arange(3)
    ax.bar(x, rows[:, 0], color=GREY, label="目標 1 のずれ²")
    ax.bar(x, rows[:, 1], bottom=rows[:, 0], color=C[2], label="目標 2 のずれ²")
    for i, r in enumerate(rows):
        ax.text(i, r.sum() + 1, f"{r.sum():.1f}", ha="center", fontsize=10)
    ax.set_xticks(x, ["A", "B", "C"])
    ax.set_ylabel("χ²（標準誤差で割ったずれの 2 乗和）")
    ax.set_title("目標 1 だけなら 3 つとも合格", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch13_targets.png")
    print("ch13 targets", X1, N1, X2, N2, f"{O1*100:.2f} {O2*100:.2f}", "SE", f"{S1*100:.2f} {S2*100:.2f}")
    for (s, _, lab), p, r in zip(SETS, ps, rows):
        print("  ", lab, "pred %.2f %.2f" % p, "chi2 %.2f + %.2f = %.2f" % (r[0], r[1], r.sum()))


# ---------- 14 章 ----------
NSIM = 20000


def ch14_noise_staircase():
    lams = np.linspace(0.012, 0.032, 201)
    d = 0.6
    exact = np.array([chi2_exact(l, d) for l in lams])
    fresh = np.array([chi2(*m.sim_targets(l, d, m.draw_u(NSIM, 1000 + k))) for k, l in enumerate(lams)])
    u = m.draw_u(NSIM, 1)
    fixed = np.array([chi2(*m.sim_targets(l, d, u)) for l in lams])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(lams, fresh, ".", color=C[1], ms=3, label="シミュレーション（毎回ちがう乱数）")
    ax.plot(lams, fixed, "-", color=C[0], lw=1.2, label="シミュレーション（乱数を固定）")
    ax.plot(lams, exact, "-", color="k", lw=2, label="閉じた式")
    ax.set_xlabel("病変ができる率 λ（d = 0.6 に固定）")
    ax.set_ylabel("観測とのずれ（χ²）")
    ax.set_title("同じ量でも、シミュレーションはでこぼこ", fontsize=11)
    ax.legend(fontsize=9, loc="upper center", framealpha=0.95, edgecolor="none")
    ax.set_ylim(0, 45); ax.set_xlim(0.0125, 0.0275)
    ax = axes[1]
    lz = np.linspace(0.02000, 0.02006, 600)
    ax.plot(lz, [chi2(*m.sim_targets(l, d, u)) for l in lz], "-", color=C[0], lw=1.2, label="乱数を固定")
    ax.plot(lz, [chi2_exact(l, d) for l in lz], "-", color="k", lw=2, label="閉じた式")
    ax.set_xlabel("λ（拡大）")
    ax.set_title("拡大すると階段：傾きはほとんどの所で 0", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch14_noise_staircase.png")
    i = np.argmin(exact)
    print("ch14 exact chi2 min at lam", lams[i].round(4), exact[i].round(2), "fixed min", lams[np.argmin(fixed)].round(4))


def ch14_neldermead():
    f = lambda v: m.nll(v, DATA)  # noqa: E731
    init = np.array([START, START + [0.4, 0], START + [0, 0.6]])
    r = minimize(f, START, method="Nelder-Mead", options=dict(initial_simplex=init, xatol=1e-4, fatol=1e-4))
    simp, simplices = init.copy(), []
    for _ in range(40):
        fs = np.array([f(s) for s in simp])
        o = np.argsort(fs); simp = simp[o]; fs = fs[o]
        simplices.append(simp.copy())
        cen = simp[:2].mean(axis=0)
        xr = cen + (cen - simp[2]); fr = f(xr)
        if fr < fs[0]:
            xe = cen + 2 * (cen - simp[2]); simp[2] = xe if f(xe) < fr else xr
        elif fr < fs[1]:
            simp[2] = xr
        else:
            xc = cen + 0.5 * (simp[2] - cen)
            if f(xc) < fs[2]:
                simp[2] = xc
            else:
                simp[1:] = simp[0] + 0.5 * (simp[1:] - simp[0])
    A = np.linspace(np.log(0.008), np.log(0.06), 120); B = np.linspace(logit(0.15), logit(0.97), 120)
    AA, BB = np.meshgrid(A, B)
    Z = np.array([f(np.array([a, b])) for a, b in zip(AA.ravel(), BB.ravel())]).reshape(AA.shape)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.contour(AA, BB, Z - Z.min(), levels=[1, 3, 10, 30, 100, 300], colors=GREY, linewidths=0.8)
    for k, s in enumerate(simplices[::2]):
        ax.fill(s[:, 0], s[:, 1], color=C[1], alpha=0.12)
        ax.plot(np.r_[s[:, 0], s[0, 0]], np.r_[s[:, 1], s[0, 1]], color=C[1], lw=0.8)
    ax.plot(*START, "s", color="k", ms=7, label="出発点")
    ax.plot(*r.x, "o", color=C[0], ms=8, label="Nelder–Mead の終点")
    ax.set_xlabel("log λ"); ax.set_ylabel("logit d")
    ax.set_title("三角形が折り返し・伸び・縮みながら谷底へ転がる", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch14_neldermead.png")
    print("ch14 NM on NLL", round(np.exp(r.x[0]), 4), round(expit(r.x[1]), 3), "nfev", r.nfev)


# ---------- 推定の比較（14〜17 章） ----------
def feats(v):
    v = np.atleast_2d(v)
    a, b = v[:, 0], v[:, 1]
    return np.c_[np.ones(len(v)), a, b, a * a, a * b, b * b, a ** 3, b ** 3, a * a * b, a * b * b]


def fits():
    rows = {}
    # 0. 集計した 2 つの目標で、閉じた式の χ²（比較用の「正解」）
    r = minimize(lambda v: chi2_exact(*th(v)), START, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6))
    rows["exact_chi2"] = (*th(r.x), r.nfev, "")
    print("集計 2 目標の閉じた式 χ² の最小点", np.round(th(r.x), 4), round(r.fun, 4))
    # A. 個人の記録の尤度
    rows["A"] = (LAM_HAT, D_HAT, MLE.nfev, "")
    u = m.draw_u(NSIM, 1)
    # B. 乱数固定＋L-BFGS-B（数値微分）
    r = minimize(chi2_sim, START, args=(u,), method="L-BFGS-B")
    rows["B"] = (*th(r.x), r.nfev, "")
    # C. 乱数固定＋Nelder–Mead、乱数の組を変えて
    opt = dict(xatol=1e-3, fatol=1e-3, initial_simplex=[START, START + [0.4, 0], START + [0, 0.6]])
    r = minimize(chi2_sim, START, args=(u,), method="Nelder-Mead", options=opt)
    alt = np.array([th(minimize(chi2_sim, START, args=(m.draw_u(NSIM, sd),), method="Nelder-Mead", options=opt).x)
                    for sd in range(2, 7)])
    rows["C"] = (*th(r.x), r.nfev, f"乱数の組 5 通りで λ {alt[:, 0].min():.4f}–{alt[:, 0].max():.4f}、d {alt[:, 1].min():.2f}–{alt[:, 1].max():.2f}")
    # D. 代理モデル
    rs = np.random.default_rng(5)
    lo, hi = np.array([np.log(0.008), logit(0.2)]), np.array([np.log(0.05), logit(0.97)])
    V = lo + (hi - lo) * rs.random((60, 2))
    Y = np.array([m.sim_targets(*th(v), m.draw_u(NSIM, 5000 + k)) for k, v in enumerate(V)])
    coef = [np.linalg.lstsq(feats(V), logit(np.clip(Y[:, k], 1e-4, 1 - 1e-4)), rcond=None)[0] for k in range(2)]

    def emu(v):
        F = feats(v)
        return expit(F @ coef[0]), expit(F @ coef[1])

    r = minimize(lambda v: float(chi2(*emu(v))[0]), START, method="L-BFGS-B")
    est_emu = r.x
    p_chk = m.sim_targets(*th(r.x), m.draw_u(200000, 77))
    rows["D"] = (*th(r.x), 60, f"答えの点で 20 万人を走らせると χ² {chi2(*p_chk):.2f}")
    # E. ABC（本物のシミュレーションを、データと同じ人数で）
    ra = np.random.default_rng(9)
    M = 60000
    lam_s = np.exp(ra.uniform(np.log(0.005), np.log(0.06), M))
    d_s = ra.uniform(0.15, 0.98, M)
    t0 = time.time()
    sims = np.array([m.sim_targets(lam_s[k], d_s[k], ra.random((8, N1))) for k in range(M)])
    el = time.time() - t0
    dist = chi2(sims[:, 0], sims[:, 1])
    keep = dist < np.quantile(dist, 0.01)
    q = lambda x, p: np.quantile(x[keep], p)  # noqa: E731
    rows["E"] = (float(np.median(lam_s[keep])), float(np.median(d_s[keep])), M,
                 f"95% λ {q(lam_s, .025):.4f}–{q(lam_s, .975):.4f}、d {q(d_s, .025):.2f}–{q(d_s, .975):.2f}（{el:.0f} 秒）")
    print("fits")
    for k, v in rows.items():
        print(f"  {k}: λ {v[0]:.4f} d {v[1]:.3f} n {v[2]} {v[3]}")
    return est_emu, (V, emu), (lam_s, d_s, dist)


def ch15_surrogate(est_emu, pack):
    V, emu = pack
    a = np.linspace(np.log(0.008), np.log(0.05), 120)
    b = np.linspace(logit(0.2), logit(0.97), 120)
    A, B = np.meshgrid(a, b)
    pts = np.c_[A.ravel(), B.ravel()]
    Ze = np.array([chi2_exact(*th(p)) for p in pts]).reshape(A.shape)
    Zs = chi2(*emu(pts)).reshape(A.shape)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    lv = [1, 3, 6, 12, 25, 50]
    for ax, Z, title in [(axes[0], Ze, "本当の地形（閉じた式）"), (axes[1], Zs, "代理モデルの地形（60 回のシミュレーションから）")]:
        ax.contour(np.exp(A), expit(B), Z - Z.min(), levels=lv, colors=GREY, linewidths=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("病変ができる率 λ")
    i = np.argmin(Ze)
    axes[0].plot(*th(pts[i]), "o", color=C[0], ms=8, label="閉じた式の谷底")
    axes[1].plot(np.exp(V[:, 0]), expit(V[:, 1]), ".", color=C[1], ms=6, label="シミュレーションした設計点")
    axes[1].plot(*th(est_emu), "o", color=C[2], ms=8, label="代理モデルの谷底")
    for ax in axes:
        ax.legend(fontsize=9, loc="upper right", framealpha=0.95, edgecolor="none")
    axes[0].set_ylabel("発見能 d")
    save(fig, "ch15_surrogate.png")


def agg_post_grid():
    L = np.linspace(0.006, 0.05, 140)
    D = np.linspace(0.2, 0.98, 140)
    LL, DD = np.meshgrid(L, D)
    P = np.array([m.exact_targets(l, d) for l, d in zip(LL.ravel(), DD.ravel())])
    p1, p2 = P[:, 0].reshape(LL.shape), P[:, 1].reshape(LL.shape)
    ll = X1 * np.log(p1) + (N1 - X1) * np.log(1 - p1) + X2 * np.log(p2) + (N2 - X2) * np.log(1 - p2)
    post = np.exp(ll - ll.max()) / LL  # λ は対数一様
    return LL, DD, post


def ch16_abc(abc):
    lam_s, d_s, dist = abc
    keep = dist < np.quantile(dist, 0.01)
    LL, DD, post = agg_post_grid()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(lam_s[keep], d_s[keep], ".", color=C[1], ms=3, alpha=0.5, label="ABC で残った標本")
    flat = np.sort(post.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    lv = [flat[np.searchsorted(cum, p)] for p in (0.95, 0.8, 0.5)]
    ax.contour(LL, DD, post, levels=lv, colors=C[0], linewidths=1.4)
    ax.plot([], [], color=C[0], label="集計値の尤度から計算した事後分布\n（50・80・95%）")
    ax.plot(LAM_HAT, D_HAT, "*", color="k", ms=12, label="個人の記録の最尤推定値")
    ax.set_xlim(0.008, 0.036); ax.set_ylim(0.25, 0.95)
    ax.set_xlabel("病変ができる率 λ"); ax.set_ylabel("発見能 d")
    ax.set_title("ABC：尤度を書かずに、事後分布をおおまかに描く", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "ch16_abc.png")
    # 集計の尤度の事後分布の 95% 区間（周辺）
    w = post / post.sum()
    def ci(G):
        v, ww = G.ravel(), w.ravel(); o = np.argsort(v); c = np.cumsum(ww[o])
        return v[o][np.searchsorted(c, 0.025)], v[o][np.searchsorted(c, 0.5)], v[o][np.searchsorted(c, 0.975)]
    print("ch16 集計尤度の事後（2.5/50/97.5%） λ", np.round(ci(LL), 4), "d", np.round(ci(DD), 3))


def ch16_tolerance(abc):
    lam_s, d_s, dist = abc
    fig, ax = plt.subplots(figsize=(7.5, 4))
    out = []
    for q, col in zip([0.2, 0.05, 0.01, 0.002], [GREY, C[2], C[1], C[0]]):
        keep = dist < np.quantile(dist, q)
        ax.hist(d_s[keep], bins=np.linspace(0.15, 0.98, 50), density=True, histtype="step", lw=2, color=col,
                label=f"近い {q * 100:g}% を残す（{keep.sum():,} 個）")
        out.append((q, keep.sum(), np.quantile(d_s[keep], [0.025, 0.975]).round(2)))
    ax.set_xlabel("d"); ax.set_ylabel("密度")
    ax.set_title("基準を厳しくするほど分布は締まるが、残る標本が減る", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch16_tolerance.png")
    print("ch16 tol", out)


# ---------- 17 章 ----------
def box(ax, xy, text, fc, w=2.2, h=1.0, fs=10):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="none"))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, text="", col="k", off=(0, 0.2), rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=col, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=9, color=col)


def ch17_design():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, (1.3, 3.2), "1 人ずつの\n検査の記録", GREY + "40")
    box(ax, (1.3, 1.2), "文献値\n（例では μ）", GREY + "40")
    box(ax, (4.3, 2.2), "自然史モデル\n尤度で推定\n（最尤・ベイズ）", C[0] + "33", w=2.4, h=1.5)
    box(ax, (7.4, 2.2), "シミュレータ\nコホート・microsim\n戦略を比べる", C[1] + "33", w=2.4, h=1.5)
    box(ax, (10.0, 3.2), "費用・QALY\nICER", C[3] + "33", w=1.6)
    box(ax, (10.0, 1.2), "外部の数字と\n比べて確かめる", C[2] + "33", w=1.6)
    arrow(ax, (2.4, 3.0), (3.1, 2.6)); arrow(ax, (2.4, 1.4), (3.1, 1.8))
    arrow(ax, (5.5, 2.2), (6.2, 2.2), "パラメータ\n（事後標本）", off=(0, 0.45))
    arrow(ax, (8.6, 2.6), (9.2, 3.0)); arrow(ax, (8.6, 1.8), (9.2, 1.4))
    arrow(ax, (10.0, 0.7), (4.3, 1.4), "合わなければ自然史モデルの構造を見直す", col=GREY, rad=-0.25, off=(0.6, -1.0), ls="--")
    ax.text(4.3, 3.6, "ここは尤度が書ける", ha="center", fontsize=9.5, color=C[0])
    ax.text(7.4, 3.6, "ここは較正しない（走らせるだけ）", ha="center", fontsize=9.5, color=C[1])
    save(fig, "ch17_design.png")


if __name__ == "__main__":
    ch13_timelines(); ch13_targets()
    ch14_noise_staircase(); ch14_neldermead()
    est_emu, pack, abc = fits()
    ch15_surrogate(est_emu, pack); ch16_abc(abc); ch16_tolerance(abc)
    ch17_design()

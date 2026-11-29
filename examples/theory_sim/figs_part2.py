"""第 II 部（5〜9 章）の図と数字。python figs_part2.py → theory_sim_out/figures/ と標準出力。"""

from pathlib import Path
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, save  # noqa: E402
from model import D, LAM, MU, START, fit, hessian, loglik_i, nll, prev60, probs, simulate  # noqa: E402

DATA = simulate()
y1, y2, g = DATA
GRID_A = np.linspace(np.log(0.006), np.log(0.06), 150)
GRID_B = np.linspace(logit(0.15), logit(0.97), 150)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, cen - half, cen + half


# 5 章：例のデータ
def ch05():
    print("ch05 n", len(y1), "1 回目陽性", y1.sum(), round(y1.mean() * 100, 1), "中間期がん", (y2 == 2).sum(),
          "2 回目受検", (y2 != 2).sum(), "2 回目陽性", (y2 == 1).sum())
    print("ch05 中間期がん 前回陰性", ((y2 == 2) & (y1 == 0)).sum(), "前回陽性", ((y2 == 2) & (y1 == 1)).sum())
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for prev, col, lab in [(0, C[0], "1 回目 所見なし"), (1, C[1], "1 回目 所見あり（切除済み）")]:
        r, lo, hi = [], [], []
        for gg in range(1, 6):
            m = (g == gg) & (y1 == prev) & (y2 != 2)
            p, a, b = wilson((y2[m] == 1).sum(), m.sum())
            r.append(p * 100); lo.append(a * 100); hi.append(b * 100)
            print(f"ch05 前回{prev} 間隔{gg} {int((y2[m]==1).sum())}/{int(m.sum())} {p*100:.1f}%")
        xs = np.arange(1, 6) + (0.08 if prev else -0.08)
        ax.errorbar(xs, r, yerr=[np.array(r) - lo, np.array(hi) - r], fmt="o", color=col, capsize=4, label=lab)
    ax.set_xlabel("1 回目から 2 回目までの間隔（年）")
    ax.set_ylabel("2 回目で見つかった割合（%）")
    ax.set_title("例のデータ（3,000 人）：点と 95% 区間", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, None)
    save(fig, "ch05_data.png")


# 6 章：尤度の形（d = 0.6 を既知として λ だけ、1 回目の検査だけ）
def ch06():
    lams = np.linspace(0.008, 0.04, 400)
    ll1 = np.array([loglik_i(l, D, y1, y2, g, use2=False).sum() for l in lams])
    k = ll1.argmax()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(lams, np.exp(ll1 - ll1.max()), color=C[0], lw=2)
    ax.axvline(lams[k], color=GREY, ls=":")
    ax.set_xlabel("病変ができる年率 λ（d = 0.6 を既知とする）")
    ax.set_ylabel("尤度（最大を 1 とした相対値）")
    ax.set_title(f"尤度：λ = {lams[k]:.4f} でデータが一番起こりやすい", fontsize=10.5)
    ax = axes[1]
    ax.plot(lams, -(ll1 - ll1.max()), color=C[1], lw=2)
    ax.axhline(1.92, color=GREY, ls=":")
    inside = lams[-(ll1 - ll1.max()) < 1.92]
    ax.axvspan(inside.min(), inside.max(), color=C[1], alpha=0.12)
    ax.text(inside.mean(), 4.2, f"95% 区間\n{inside.min():.4f}〜{inside.max():.4f}", ha="center", fontsize=9.5)
    ax.set_ylim(0, 8)
    ax.set_xlabel("λ"); ax.set_ylabel("負の対数尤度の増え方")
    ax.set_title("対数をとり符号を反転（NLL）：谷底が推定値", fontsize=10.5)
    save(fig, "ch06_likelihood.png")
    print("ch06 λ̂", lams[k].round(4), "区間", inside.min().round(4), inside.max().round(4), "NLL 最小", round(-ll1.max(), 2))
    for lam_ in (0.015, 0.02, 0.025):
        print("  ch06 λ", lam_, "π", round(prev60(lam_), 4), "p1", round(D * prev60(lam_), 4),
              "logL", round(loglik_i(lam_, D, y1, y2, g, use2=False).sum(), 2))

    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    lams = np.linspace(0.004, 0.05, 400)
    for n, col in [(100, C[3]), (300, C[1]), (3000, C[0])]:
        ll = np.array([loglik_i(l, D, y1[:n], y2[:n], g[:n], use2=False).sum() for l in lams])
        ax.plot(lams, np.exp(ll - ll.max()), color=col, lw=2, label=f"{n:,} 人")
    ax.axvline(LAM, color="k", ls=":", lw=1)
    ax.set_xlabel("λ（d = 0.6 を既知）"); ax.set_ylabel("相対尤度")
    ax.set_title("人数が増えるほど尤度の山は鋭くなる（幅は 1/√N）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, title="1 回目の検査の人数")
    save(fig, "ch06_sample_size.png")


def landscape(use2=True, data=DATA):
    AA, BB = np.meshgrid(GRID_A, GRID_B)
    Z = np.array([nll(np.array([a, b]), data, use2) for a, b in zip(AA.ravel(), BB.ravel())]).reshape(AA.shape)
    return AA, BB, Z - Z.min()


# 7 章：2 つのパラメータを勾配法で
def ch07():
    path = []
    r = fit(DATA, path=path)
    path = np.array(path)
    AA, BB, Z = landscape()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.contour(np.exp(AA), expit(BB), Z, levels=[0.5, 2, 5, 10, 20, 40, 80, 160], colors=GREY, linewidths=0.8)
    ax.plot(np.exp(path[:, 0]), expit(path[:, 1]), "-o", color=C[0], ms=4, label=f"L-BFGS-B の道のり（{len(path) - 1} 歩）")
    ax.plot(np.exp(r.x[0]), expit(r.x[1]), "o", color=C[1], ms=9, label="最尤推定値")
    ax.plot(LAM, D, "*", color="k", ms=13, label="真の値（データを作った値）")
    ax.set_xlim(0.006, 0.045)
    ax.set_xlabel("病変ができる年率 λ"); ax.set_ylabel("1 回の検査の発見能 d")
    ax.set_title("負の対数尤度の地形と、谷底までの道のり", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch07_fit_path.png")
    print("ch07 推定", np.exp(r.x[0]).round(4), expit(r.x[1]).round(3), "nfev", r.nfev, "nit", r.nit, "NLL", round(r.fun, 2))

    # 勾配降下法 vs BFGS（変換したスケール）
    f = lambda v: nll(v, DATA)
    def grad(v, h=1e-6):
        return np.array([(f(v + e) - f(v - e)) / (2 * h) for e in np.eye(2) * h])
    gd = [START.copy()]; p = START.copy()
    eta = 0.0016
    for _ in range(40):
        p = p - eta * grad(p); gd.append(p.copy())
    gd = np.array(gd)
    bf = [START.copy()]
    minimize(f, START, jac=grad, method="BFGS", callback=lambda xk: bf.append(xk.copy()))
    bf = np.array(bf)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, pts, col, title in [(axes[0], gd, C[1], f"勾配降下法（一定の歩幅）：{len(gd) - 1} 歩でもまだ途中"),
                                (axes[1], bf, C[0], f"準ニュートン法（BFGS）：{len(bf) - 1} 歩で谷底")]:
        ax.contour(AA, BB, Z, levels=[0.5, 2, 5, 10, 20, 40, 80, 160], colors=GREY, linewidths=0.7)
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=col, ms=3.5, lw=1.4)
        ax.plot(*START, "s", color="k", ms=7)
        ax.plot(*r.x, "*", color=C[2], ms=15)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("log λ")
        ax.set_xlim(np.log(0.006), np.log(0.06))
    axes[0].set_ylabel("logit d")
    axes[0].annotate("出発点", START, xytext=(START[0] + 0.25, START[1] - 0.9), fontsize=10, arrowprops=dict(arrowstyle="->"))
    fig.suptitle("例の NLL の地形（log λ、logit d のスケール）。低いほどデータに合う", fontsize=11.5)
    save(fig, "ch07_landscape.png")
    print("ch07 GD 40 歩後", np.exp(gd[-1, 0]).round(4), expit(gd[-1, 1]).round(3), "BFGS 歩数", len(bf) - 1)

    # 数値微分の誤差（基準は JAX の自動微分）
    import jax
    from model import nll_closed
    gj = jax.jit(jax.grad(nll_closed(DATA)))
    gfun = lambda v: np.asarray(gj(np.asarray(v, dtype=float)))  # noqa: E731
    x0 = START
    ref = gfun(x0)[0]
    hs = np.geomspace(1e-13, 1e-1, 200)
    e0 = np.array([1.0, 0.0])
    fwd = np.abs([(f(x0 + h * e0) - f(x0)) / h - ref for h in hs]) / abs(ref)
    ctr = np.abs([(f(x0 + h * e0) - f(x0 - h * e0)) / (2 * h) - ref for h in hs]) / abs(ref)
    print("ch07 自動微分の勾配", gfun(x0), "前進差分の最小誤差", fwd.min(), "中心差分", ctr.min())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.loglog(hs, np.maximum(fwd, 1e-17), color=C[1], lw=1.4, label="前進差分 (f(x+h)−f(x))/h")
    ax.loglog(hs, np.maximum(ctr, 1e-17), color=C[0], lw=1.4, label="中心差分 (f(x+h)−f(x−h))/2h")
    ax.axhline(1e-15, color=C[2], lw=2, label="自動微分（計算機の精度いっぱい）")
    ax.set_xlabel("ずらし幅 h"); ax.set_ylabel("勾配の相対誤差")
    ax.set_title("例の NLL を log λ で微分：数値微分の誤差", fontsize=10.5)
    ax.text(2e-13, 1e-9, "h が小さすぎ\n→ 引き算で桁落ち", fontsize=9, color=GREY)
    ax.text(2e-3, 1e-11, "h が大きすぎ\n→ 曲がりを無視", fontsize=9, color=GREY)
    ax.legend(fontsize=8, loc="upper center", frameon=False)
    ax.set_ylim(1e-17, 100)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax = axes[1]
    n = np.arange(1, 31)
    ax.plot(n, n + 1, "-", color=C[1], lw=2, label="数値微分（前進差分）：n+1 回")
    ax.plot(n, 2 * n + 1, "--", color=C[1], lw=1.4, label="数値微分（中心差分）：2n+1 回")
    ax.plot(n, np.full_like(n, 3.0), "-", color=C[2], lw=2, label="自動微分（逆向き）：約 2〜4 回分、n によらない")
    ax.axvline(2, color=C[0], lw=1, ls=":")
    ax.text(2.6, 40, "例のモデル（n = 2）", fontsize=9, color=C[0])
    ax.set_xlabel("パラメータの数 n"); ax.set_ylabel("勾配 1 回にかかる手間\n（尤度 1 回の計算 = 1）")
    ax.set_title("パラメータが増えるほど自動微分が有利", fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(0.12, 1.0))
    ax.set_ylim(0, 64)
    save(fig, "ch07_numdiff.png")

    # 局所解（一般の説明。例の地形には谷が 1 つしかない）
    gfun1 = lambda x: 0.08 * (x - 1.2) ** 2 * (x + 2.2) ** 2 + 0.35 * x + 1.0
    xs = np.linspace(-3.4, 2.6, 400)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, gfun1(xs), color="k", lw=1.6)
    for x0_, col in [(-3.1, C[0]), (-0.2, C[0]), (2.4, C[1])]:
        rr = minimize(lambda v: gfun1(v[0]), [x0_], method="L-BFGS-B")
        ax.annotate("", xy=(rr.x[0], gfun1(rr.x[0]) + 0.05), xytext=(x0_, gfun1(x0_) + 0.05),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6, connectionstyle="arc3,rad=-0.25"))
        ax.plot(x0_, gfun1(x0_), "o", color=col, ms=7)
    lo = gfun1(xs).min()
    ax.text(-2.2, lo - 0.35, "本当の最小（大域解）", fontsize=10, color=C[0], ha="center", va="top")
    ax.text(1.15, gfun1(1.15) - 0.35, "局所解（くぼみ）\n右から出ると、ここで止まる", fontsize=10, color=C[1], ha="center", va="top")
    ax.set_ylim(lo - 1.0, None)
    ax.set_xlabel("パラメータ"); ax.set_ylabel("負の対数尤度")
    ax.set_title("坂を下るだけの方法は、出発点に近いくぼみで止まる（一般の模式図）", fontsize=10.5)
    ax.set_yticks([])
    save(fig, "ch07_local_minima.png")
    return r


def profile_d(data, use2=True, ds=np.linspace(0.2, 0.99, 120)):
    best = fit(data, use2=use2)
    out = []
    a0 = best.x[0]
    for dd in ds:
        rr = minimize(lambda a: nll(np.array([a[0], logit(dd)]), data, use2), [a0], method="L-BFGS-B")
        out.append(rr.fun)
    return ds, np.array(out) - min(best.fun, min(out))


# 8 章：不確かさ
def ch08(r):
    f = lambda th: nll(th, DATA)
    H = hessian(f, r.x)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    corr = cov[0, 1] / se[0] / se[1]
    print("ch08 H", H.round(1).tolist(), "SE（変換スケール）", se.round(4), "相関", round(corr, 3))
    print("  Wald λ", np.exp(r.x[0] + np.array([-1.96, 1.96]) * se[0]).round(4),
          "d", expit(r.x[1] + np.array([-1.96, 1.96]) * se[1]).round(3))
    w, v = np.linalg.eigh(H)
    print("  固有値", w.round(1), "固有ベクトル", v.round(3).tolist())

    # 谷の鋭さ：3,000 人・300 人・1 回目だけ
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    cases = [(axes[0], DATA, True, C[0], "3,000 人・2 回の検査：鋭い谷"),
             (axes[1], tuple(x[:300] for x in DATA), True, C[1], "300 人・2 回の検査：なだらかな谷"),
             (axes[2], DATA, False, GREY, "3,000 人・1 回目だけ：平らな尾根")]
    for ax, dat, use2, col, title in cases:
        ds, pr = profile_d(dat, use2)
        ax.plot(ds, pr, color=col, lw=2)
        ax.axhline(1.92, color=GREY, lw=0.8, ls=":")
        inside = ds[pr < 1.92]
        if use2:
            ax.axvspan(inside.min(), inside.max(), color=col, alpha=0.12)
            ax.text(0.575, 4.3, f"95% 区間\n{inside.min():.2f}〜{inside.max():.2f}", ha="center", fontsize=9.5,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
        else:
            ax.text(0.575, 2.8, "どこでもほぼ同じ高さ\n→ d が決まらない", ha="center", fontsize=9.5)
        print("ch08 曲がり", title, "d 区間", inside.min().round(3), inside.max().round(3))
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("発見能 d（λ はそのつど最適化）")
        ax.set_ylim(-0.2, 6)
    axes[0].set_ylabel("負の対数尤度の増え方")
    save(fig, "ch08_curvature.png")

    ds, prof = profile_d(DATA, True, np.linspace(0.3, 0.9, 120))
    inside = ds[prof < 1.92]
    print("  プロファイル d", inside.min().round(3), inside.max().round(3))
    rng = np.random.default_rng(3)
    boots = []
    for _ in range(200):
        idx = rng.integers(0, len(y1), len(y1))
        boots.append(fit((y1[idx], y2[idx], g[idx]), start=r.x).x)
    boots = np.array(boots)
    print("  ブートストラップ SE", boots.std(axis=0).round(4))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(ds, prof, color=C[1], lw=2, label="プロファイル尤度")
    ax.plot(ds, 0.5 * ((logit(ds) - r.x[1]) / se[1]) ** 2, color=C[0], lw=1.5, ls="--", label="ヘッセ行列の放物線（logit スケール）")
    ax.axhline(1.92, color=GREY, ls=":")
    ax.set_ylim(0, 6)
    ax.set_xlabel("発見能 d"); ax.set_ylabel("負の対数尤度の増え方")
    ax.set_title("d を固定して λ を最適化：プロファイル尤度", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(np.exp(boots[:, 0]), expit(boots[:, 1]), ".", color=C[2], ms=5, alpha=0.6, label="ブートストラップ 200 回の推定値")
    t = np.linspace(0, 2 * np.pi, 200)
    L = np.linalg.cholesky(cov)
    for k, a in [(1.0, 1), (2.45, 0.6)]:
        pts = r.x[:, None] + k * L @ np.vstack([np.cos(t), np.sin(t)])
        ax.plot(np.exp(pts[0]), expit(pts[1]), color=C[0], lw=1.8, alpha=a)
    ax.plot([], [], color=C[0], label="ヘッセ行列からの楕円（1 SD と 95%）")
    ax.plot(np.exp(r.x[0]), expit(r.x[1]), "o", color=C[1], ms=8, label="最尤推定値")
    ax.set_xlabel("λ"); ax.set_ylabel("d")
    ax.set_title("2 つの方法の不確かさはほぼ重なる", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "ch08_uncertainty.png")
    return se, corr


# 9 章：識別
def ch09(r):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, use2, title in [(axes[0], False, "1 回目の検査だけ"), (axes[1], True, "2 回目の検査も（間隔 1〜5 年）")]:
        AA, BB, Z = landscape(use2)
        ax.contourf(np.exp(AA), expit(BB), np.minimum(Z, 12), levels=np.linspace(0, 12, 13), cmap="Blues_r")
        ax.contour(np.exp(AA), expit(BB), Z, levels=[3.0], colors=C[1], linewidths=1.5)
        ax.plot(LAM, D, "*", color="k", ms=12)
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("λ")
    axes[0].set_ylabel("d")
    ax = axes[2]
    est1, est2 = [], []
    for s in range(60):
        dat = simulate(seed=100 + s)
        est2.append(fit(dat).x); est1.append(fit(dat, use2=False).x)
    est1, est2 = np.array(est1), np.array(est2)
    ax.plot(np.exp(est1[:, 0]), expit(est1[:, 1]), ".", color=GREY, ms=6, label="1 回目だけで推定")
    ax.plot(np.exp(est2[:, 0]), expit(est2[:, 1]), ".", color=C[0], ms=7, label="2 回目も使って推定")
    ax.plot(LAM, D, "*", color="k", ms=13, label="真の値")
    ax.set_xlabel("λ"); ax.set_ylabel("d")
    ax.set_xlim(0.006, 0.06); ax.set_ylim(0.15, 0.97)
    ax.set_title("合成データ 60 組で真の値を取り戻せるか", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch09_identifiability.png")
    print("ch09 2 回目も：λ 中央値", np.exp(np.median(est2[:, 0])).round(4), "d", expit(np.median(est2[:, 1])).round(3),
          "λ 2.5–97.5%", np.exp(np.quantile(est2[:, 0], [.025, .975])).round(4),
          "d 2.5–97.5%", expit(np.quantile(est2[:, 1], [.025, .975])).round(3))
    print("    1 回目だけ：λ 範囲", np.exp(est1[:, 0]).min().round(4), np.exp(est1[:, 0]).max().round(4),
          "d", expit(est1[:, 1]).min().round(3), expit(est1[:, 1]).max().round(3))

    # 尾根の上の 3 点
    lh, dh = np.exp(r.x[0]), expit(r.x[1])
    p1 = dh * prev60(lh)
    sets = []
    for l_, col in [(lh, C[0]), (0.040, C[1]), (0.0125, C[3])]:
        d_ = p1 / prev60(l_)
        sets.append(((l_, d_), col, f"λ {l_:.4f}、d {d_:.2f}" + ("（最尤）" if l_ == lh else "")))
    print("ch09 尾根の 3 点", [(round(a, 4), round(b, 3)) for (a, b), _, _ in sets], "p1", round(p1, 4))
    gs = np.linspace(0.05, 6, 100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for (l_, d_), col, lab in sets:
        axes[0].bar([lab], [d_ * prev60(l_) * 100], color=col, alpha=0.8)
        pr = probs(l_, d_, np.zeros_like(gs), gs)
        axes[1].plot(gs, pr[1] / (1 - pr[2]) * 100, color=col, lw=2, label=lab)
        print("  ch09", lab, "間隔 0.05 年", round(pr[1][0] * 100, 2), "5 年", round(float(np.interp(5, gs, pr[1])) * 100, 2))
    axes[0].axhline(y1.mean() * 100, color="k", ls="--", lw=1, label="観測")
    axes[0].set_ylabel("1 回目で見つかる割合（%）")
    axes[0].set_title("1 回目：3 つとも同じ", fontsize=10.5)
    axes[0].tick_params(axis="x", labelsize=8.5)
    axes[0].legend(frameon=False, loc="lower right")
    for gg in range(1, 6):
        m = (g == gg) & (y1 == 0) & (y2 != 2)
        axes[1].plot(gg, (y2[m] == 1).mean() * 100, "ks", ms=6)
    axes[1].plot([], [], "ks", label="観測（1 回目 所見なし）")
    axes[1].set_xlabel("間隔（年）"); axes[1].set_ylabel("2 回目で見つかる割合（%）")
    axes[1].set_title("2 回目：切片（見逃し）と傾き（新規）が違う", fontsize=10.5)
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].set_ylim(0, None)
    save(fig, "ch09_why.png")


if __name__ == "__main__":
    ch05(); ch06()
    r = ch07()
    ch08(r)
    ch09(r)

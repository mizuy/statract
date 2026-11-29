"""数学補遺の図と数字。python figs_math.py → theory_sim_out/figures/ と標準出力。"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, save  # noqa: E402


def nll_binom(p, y, n):
    return -(y * np.log(p) + (n - y) * np.log(1 - p))


# 観測フィッシャー情報量：二項の例
def math_fisher():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    p = np.linspace(0.06, 0.17, 400)
    for (y, n), col in zip([(32, 300), (315, 3000)], C):
        ph = y / n
        info = n / (ph * (1 - ph))
        se = 1 / np.sqrt(info)
        print(f"N={n} y={y}: p_hat={ph:.4f} info={info:.0f} SE={se:.4f} 95%={ph-1.96*se:.4f}-{ph+1.96*se:.4f}")
        f = nll_binom(p, y, n) - nll_binom(ph, y, n)
        axes[0].plot(p, f, color=col, lw=2, label=f"N = {n:,}（実際の NLL）")
        axes[0].plot(p, 0.5 * info * (p - ph) ** 2, color=col, ls="--", lw=1.2, label=f"N = {n:,}（2 次近似、I = {info:,.0f}）")
    axes[0].axhline(1.92, color=GREY, lw=0.8)
    axes[0].text(0.15, 2.15, "谷底 + 1.92（95% 区間）", color=GREY, fontsize=9)
    axes[0].set_ylim(0, 8)
    axes[0].set_xlim(0.055, 0.185)
    axes[0].set_xlabel("見つかる割合 p")
    axes[0].set_ylabel("NLL − 最小値")
    axes[0].set_title("人数が 10 倍で、曲がり具合（情報量）も 10 倍")
    axes[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    # 2 次近似と曲がり具合 → 正規分布
    ph, n = 315 / 3000, 3000
    info = n / (ph * (1 - ph))
    se = 1 / np.sqrt(info)
    lik = np.exp(-(nll_binom(p, 315, 3000) - nll_binom(ph, 315, 3000)))
    lik /= np.trapezoid(lik, p)
    axes[1].plot(p, lik, color=C[1], lw=2, label="尤度（面積 1 に直したもの）")
    axes[1].plot(p, stats.norm.pdf(p, ph, se), color="k", ls="--", lw=1.2, label=f"正規分布（平均 {ph:.3f}、SD = 1/√I = {se:.4f}）")
    axes[1].set_xlim(0.083, 0.127)
    axes[1].set_xlabel("見つかる割合 p")
    axes[1].set_title("exp(−NLL) は、ほぼ正規分布の形")
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")
    axes[1].set_yticks([])
    axes[1].set_ylim(0, lik.max() * 1.3)
    save(fig, "math_fisher.png")


# よく出る分布
def math_dists():
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    n = np.arange(0, 13)
    mu = 2.0
    axes[0].bar(n - 0.2, stats.poisson.pmf(n, mu), width=0.4, color=C[0], label="ポアソン（個人差なし）")
    k = 1.0
    axes[0].bar(n + 0.2, stats.nbinom.pmf(n, k, k / (k + mu)), width=0.4, color=C[1], label="負の二項（k = 1）")
    axes[0].set_title("個数：平均 2 個")
    axes[0].set_xlabel("病変の個数 n")
    axes[0].legend(fontsize=8, frameon=False)
    print("P(0) poisson", stats.poisson.pmf(0, mu).round(3), "nbinom k=1", stats.nbinom.pmf(0, 1, 1 / 3).round(3))

    u = np.linspace(0.001, 4, 400)
    for kk, col in zip([0.5, 2, 10], C):
        axes[1].plot(u, stats.gamma.pdf(u, kk, scale=1 / kk), color=col, lw=2, label=f"k = {kk}（分散 {1/kk:g}）")
    axes[1].set_ylim(0, 2)
    axes[1].set_title("個人差の倍率 u：ガンマ（平均 1）")
    axes[1].set_xlabel("u")
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")

    d = np.linspace(0, 1, 400)
    for (a, b), col in zip([(1, 1), (3, 2), (30, 20)], C):
        axes[2].plot(d, stats.beta.pdf(d, a, b), color=col, lw=2, label=f"Beta({a}, {b})")
    axes[2].set_title("0〜1 の値（発見能 d）：ベータ")
    axes[2].set_xlabel("d")
    axes[2].legend(fontsize=8, frameon=False)
    print("Beta(30,20) mean", 30 / 50, "95%", stats.beta.ppf([0.025, 0.975], 30, 20).round(3))

    x = np.linspace(0.001, 0.08, 400)
    for s, col in zip([0.2, 0.5], C):
        axes[3].plot(x, stats.lognorm.pdf(x, s, scale=0.02), color=col, lw=2, label=f"log λ ~ 正規(log 0.02, {s}²)")
        print("lognormal s", s, "95%", (0.02 * np.exp(np.array([-1.96, 1.96]) * s)).round(4))
    axes[3].set_title("正の値（率 λ）：対数正規")
    axes[3].set_xlabel("λ")
    axes[3].legend(fontsize=8, frameon=False)
    for ax in axes[1:]:
        ax.set_yticks([])
        ax.set_ylim(bottom=0)
    save(fig, "math_dists.png")


def numbers():
    import model as mdl
    # 行列の指数関数：例の 3 状態（正常・病変・がん）、10 年。級数を何項で打ち切るとどれくらいか
    Q = mdl.generator()
    t = 10
    S = np.eye(3); term = np.eye(3)
    for m in range(1, 5):
        term = term @ (Q * t) / m
        S = S + term
        print(f"級数 {m} 項まで: 正常→病変 {S[0,1]:.5f} 正常→がん {S[0,2]:.5f}")
    print("expm: 正常→病変 %.5f 正常→がん %.5f" % (expm(Q * t)[0, 1], expm(Q * t)[0, 2]))
    # 第 8 章のヘッセ行列（figs_part2 の出力）
    H = np.array([[511.0, 142.1], [142.1, 57.9]])
    V = np.linalg.inv(H)
    se = np.sqrt(np.diag(V))
    print("det", round(np.linalg.det(H), 1), "V", V.round(4).tolist(), "SE", se.round(4), "corr", round(V[0, 1] / se.prod(), 3))
    w, vec = np.linalg.eigh(H)
    print("eig H", w.round(1), "vec", vec.round(3).tolist(), "1/sqrt", (1 / np.sqrt(w)).round(3))
    # デルタ法：logit d の SE → d の SE
    d = 0.607
    sd = d * (1 - d) * se[1]
    print("delta d SE", round(sd, 4), "d ± 1.96SE", round(d - 1.96 * sd, 3), round(d + 1.96 * sd, 3))


# 観測フィッシャー情報量と期待フィッシャー情報量（例のモデル）
def _expected_info(mdl, th, g):
    from scipy.special import expit
    lam, d = np.exp(th[0]), expit(th[1])
    I = np.zeros((2, 2))
    for gg in range(1, 6):
        n = (g == gg).sum()
        for y1 in (0, 1):
            pr1, f2, can = (np.ravel(v)[0] for v in mdl.probs(lam, d, np.array([y1]), np.array([float(gg)])))
            p1 = pr1 if y1 else 1 - pr1
            for y2, p2 in ((0, 1 - f2 - can), (1, f2), (2, can)):
                if p2 <= 0:
                    continue
                f = lambda v: -mdl.loglik_i(np.exp(v[0]), expit(v[1]), np.array([y1]), np.array([y2]), np.array([float(gg)]))[0]
                I += n * p1 * p2 * mdl.hessian(f, th)
    return I


def math_fisher_obs_exp(R=100):
    import model as mdl

    def se(H):
        V = np.linalg.inv(H); s = np.sqrt(np.diag(V)); return s, V[0, 1] / s.prod()
    data = mdl.simulate(); r = mdl.fit(data)
    Hobs = mdl.hessian(lambda v: mdl.nll(v, data), r.x)
    Iexp = _expected_info(mdl, r.x, data[2])
    true = np.array([np.log(mdl.LAM), np.log(mdl.D / (1 - mdl.D))])
    Itrue = _expected_info(mdl, true, data[2])
    for nm, H in [("観測（θ̂）", Hobs), ("期待（θ̂）", Iexp), ("期待（真の値）", Itrue)]:
        s, c = se(H)
        print(f"{nm}: H {H.round(1).tolist()} SE {s.round(3)} corr {c:.3f}")
    rows = []
    for k in range(R):
        dd = mdl.simulate(seed=100 + k); rr = mdl.fit(dd)
        rows.append(list(se(mdl.hessian(lambda v: mdl.nll(v, dd), rr.x))[0]) + list(rr.x))
    rows = np.array(rows)
    sd = rows[:, 2:].std(axis=0, ddof=1)
    print("観測 SE（合成データ", R, "組）log λ", np.quantile(rows[:, 0], [0, .5, 1]).round(3), "logit d", np.quantile(rows[:, 1], [0, .5, 1]).round(3),
          "推定値の実際の SD", sd.round(3))
    st, _ = se(Itrue)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, (ax, lab) in enumerate(zip(axes, ["log λ", "logit d"])):
        ax.hist(rows[:, j], bins=20, color=C[0], alpha=0.75, label=f"観測の SE（データ {R} 組それぞれ）")
        ax.axvline(st[j], color=C[1], lw=2.5, label="期待の SE（真の値、データの前に決まる）")
        ax.axvline(sd[j], color="k", lw=1.5, ls="--", label=f"推定値の実際のばらつき（{R} 組の SD）")
        ax.set_xlabel(f"{lab} の SE"); ax.set_yticks([])
        ax.set_title(f"{lab}：観測はデータごとに動き、期待は 1 つ", fontsize=10.5)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "math_fisher_obs_exp.png")


if __name__ == "__main__":
    math_fisher()
    math_dists()
    numbers()
    math_fisher_obs_exp()

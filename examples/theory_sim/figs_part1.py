"""第 I 部（1〜4 章）の図と数字。python figs_part1.py → theory_sim_out/figures/ と標準出力。"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, OUT, save  # noqa: E402
from model import D, LAM, MU, STATES, cohort, generator, microsim, prev60, probs, p01, transition  # noqa: E402

SCOL = [C[2], C[0], C[3]]  # 正常、病変、がん


def box(ax, xy, text, fc, w=1.6, h=0.7, fs=10.5, ec="none", tc="k"):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, a, b, text="", col="k", rad=0.0, fs=9.5, off=(0, 0.18), ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=col, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=fs, color=col)


# 1 章：問いからモデルへの流れ
def ch01():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(-0.2, 9.8); ax.set_ylim(0, 3.6); ax.axis("off")
    items = [(1.0, 2.6, "臨床の問い\n検査は何年ごと?\n費用に見合う?", C[0]),
             (3.4, 2.6, "モデルの構造\n正常 → 病変 → がん\n（仮定の集まり）", C[1]),
             (5.8, 2.6, "パラメータ\nλ・μ・d・費用・効用", C[2]),
             (8.4, 2.6, "結果\nがんの減少・費用・QALY\nICER", C[3]),
             (5.8, 0.8, "データ・文献\n（較正・推定）", GREY)]
    for x, y, t, c in items:
        box(ax, (x, y), t, fc=c + "33", w=2.0, h=1.15)
    arrow(ax, (2.0, 2.6), (2.4, 2.6)); arrow(ax, (4.4, 2.6), (4.8, 2.6)); arrow(ax, (6.8, 2.6), (7.4, 2.6))
    arrow(ax, (5.8, 1.38), (5.8, 2.02), "第 II〜IV 部", off=(0.75, -0.08))
    arrow(ax, (8.4, 2.02), (6.8, 0.8), "確かめる（第 V 部）", rad=-0.2, off=(1.05, -0.35), col=GREY, ls="--")
    ax.text(3.4, 1.7, "第 I 部", ha="center", fontsize=9.5)
    save(fig, "ch01_flow.png")


# 2 章：状態の図、率と確率、遷移確率行列
def ch02():
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.set_xlim(0, 9); ax.set_ylim(0, 2.4); ax.axis("off")
    xs = [1.2, 4.5, 7.8]
    for x, s, c in zip(xs, STATES, SCOL):
        box(ax, (x, 1.4), s, fc=c + "40", w=1.6, h=0.75, fs=11.5)
    arrow(ax, (xs[0] + 0.85, 1.4), (xs[1] - 0.85, 1.4), f"λ（年率 {LAM:g}）", off=(0, 0.2))
    arrow(ax, (xs[1] + 0.85, 1.4), (xs[2] - 0.85, 1.4), f"μ（年率 {MU:g}）", off=(0, 0.2))
    arrow(ax, (xs[1], 0.98), (xs[0], 0.98), f"検査で見つけて切除（確率 d = {D:g}）", rad=-0.35, col=GREY, off=(0, -0.78), ls="--")
    save(fig, "ch02_states.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    lam = np.linspace(0, 1.5, 200)
    for dt, c in [(1, C[0]), (3, C[1]), (10, C[3])]:
        ax.plot(lam, 1 - np.exp(-lam * dt), color=c, lw=2, label=f"{dt} 年")
        ax.plot(lam, np.minimum(lam * dt, 1.05), color=c, lw=1, ls=":")
    ax.set_xlabel("率 λ（1 年あたり）"); ax.set_ylabel("その期間に起きる確率"); ax.set_ylim(0, 1.05)
    ax.set_title("率と確率：p = 1 − exp(−λ × 期間)\n点線は「率 × 期間」の近似。率が小さく期間が短いときだけ合う", fontsize=10.5)
    ax.legend(frameon=False, title="期間")
    ax = axes[1]
    t = np.linspace(0, 35, 200)
    ax.plot(50 + t, np.exp(-LAM * t), color=C[2], lw=2, label="まだ一度も病変ができていない割合")
    ax.plot(50 + t, 1 - np.exp(-LAM * t), color=C[0], lw=2, label="一度は病変ができた割合")
    ax.set_xlabel("年齢"); ax.set_ylabel("割合"); ax.set_ylim(0, 1)
    ax.set_title(f"年率 {LAM:g} で病変ができるとき（50 歳で全員正常）", fontsize=10.5)
    ax.legend(frameon=False)
    save(fig, "ch02_rate_prob.png")
    print("ch02 1 年の確率", round(1 - np.exp(-LAM), 4), "85 歳で一度は病変", round(1 - np.exp(-LAM * 35), 3))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    mats = [("率の行列 Q（1 年あたり）", generator(), True)] + [(f"P({t} 年) = exp(Q × {t})", transition(t=t), False) for t in (1, 10, 35)]
    for ax, (title, M, isq) in zip(axes, mats):
        ax.imshow(np.abs(M) if isq else M, cmap="Blues", vmin=0, vmax=0.05 if isq else 1)
        for i in range(3):
            for j in range(3):
                v = M[i, j]
                v = 0.0 if abs(v) < 5e-5 else v
                ax.text(j, i, f"{v:.4f}" if abs(v) < 0.1 else f"{v:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > (0.03 if isq else 0.6) else "k")
        ax.set_xticks(range(3), STATES, fontsize=9)
        ax.set_yticks(range(3), STATES if ax is axes[0] else [""] * 3, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.spines[:].set_visible(False)
    fig.suptitle("行：今の状態、列：その期間の後の状態。期間が長いほど「正常 → がん」（2 段進む）が増える", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "ch02_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    for t in (1, 10, 35):
        P = transition(t=t)
        print(f"ch02 P({t}) 正常→正常 {P[0,0]:.4f} 正常→病変 {P[0,1]:.4f} 正常→がん {P[0,2]:.5f} 病変→がん {P[1,2]:.4f}")
    lam1, mu1 = 1 - np.exp(-LAM), 1 - np.exp(-MU)
    Pw = np.array([[1 - lam1, lam1, 0], [0, 1 - mu1, mu1], [0, 0, 1]])
    print("ch02 矢印ごとの確率で作った 1 年の行列の 正常→がん", Pw[0, 2], "；35 回掛けると",
          round(np.linalg.matrix_power(Pw, 35)[0, 2], 4), "exp(35Q)", round(transition(t=35)[0, 2], 4))


# 3 章：コホートとマイクロシミュレーション
def ch03():
    age, co, _ = cohort()
    _, co_s, ne = cohort(exams=(60,))
    print(f"ch03 コホート 60 歳 病変 {co[10,1]*100:.1f}% がん {co[10,2]*100:.2f}%；85 歳 病変 {co[-1,1]*100:.1f}% がん {co[-1,2]*100:.2f}%")
    print(f"ch03 60 歳で 1 回検査：85 歳のがん {co[-1,2]*100:.2f}% → {co_s[-1,2]*100:.2f}%（検査 {ne:.3f} 回/人）")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.stackplot(age, co.T, colors=[c + "aa" for c in SCOL], labels=STATES)
    ax.set_xlim(50, 85); ax.set_ylim(0, 1)
    ax.set_xlabel("年齢"); ax.set_ylabel("割合")
    ax.set_title("コホートモデル：集団の割合を 1 年ずつ行列で動かす（検査なし）", fontsize=11)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    save(fig, "ch03_cohort_trace.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, n in zip(axes, [100, 1000, 20000]):
        for seed in range(5):
            _, h, _ = microsim(n=n, seed=seed)
            ax.plot(age, (h >= 1).mean(axis=1) * 100, color=C[0], lw=1, alpha=0.6)
        ax.plot(age, (1 - co[:, 0]) * 100, color="k", lw=2.2)
        ax.set_title(f"マイクロシミュレーション {n:,} 人 × 5 回", fontsize=10.5)
        ax.set_xlabel("年齢")
    axes[0].set_ylabel("病変またはがんがある割合（%）")
    axes[0].plot([], [], color=C[0], label="マイクロシミュレーション")
    axes[0].plot([], [], color="k", lw=2, label="コホートモデル")
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, "ch03_microsim_vs_cohort.png")

    _, h, _ = microsim(n=12, seed=11)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    ax = axes[0]
    for i in range(12):
        for t in range(35):
            ax.barh(i, 1, left=50 + t, color=SCOL[h[t + 1, i]], height=0.8)
    ax.set_yticks(range(12), [f"{i + 1}" for i in range(12)], fontsize=8)
    ax.set_ylabel("仮想の人"); ax.set_xlabel("年齢")
    ax.set_title("microsim：1 人ずつ毎年さいころを振る（12 人分）", fontsize=10.5)
    ax.legend(handles=[Patch(color=SCOL[k], label=s) for k, s in enumerate(STATES)], ncol=3, fontsize=8.5,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    print("ch03 12 人の 85 歳の状態", h[-1].tolist(), "病変を持った人", int((h.max(axis=0) >= 1).sum()))
    ax = axes[1]
    ns = np.array([100, 300, 1000, 3000, 10000, 30000])
    p = 1 - co[-1, 0]
    sds = [np.std([(microsim(n=n, seed=s)[1][-1] >= 1).mean() for s in range(30)]) * 100 for n in ns]
    ax.loglog(ns, sds, "o", color=C[0], ms=7, label="30 回のぶれ（標準偏差）")
    ax.loglog(ns, np.sqrt(p * (1 - p) / ns) * 100, "-", color="k", lw=1.5, label=r"理論 $\sqrt{p(1-p)/N}$")
    ax.set_xlabel("人数 N"); ax.set_ylabel("85 歳の割合のぶれ（% ポイント）")
    ax.set_title("ぶれは人数の平方根に反比例する", fontsize=10.5)
    fm = plt.FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(fm); ax.yaxis.set_major_formatter(fm); ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([0.2, 0.5, 1, 2, 5])
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch03_individuals_mcerror.png")
    print("ch03 85 歳 病変またはがん p", round(p, 4), "SD 100 人", round(sds[0], 2), "3 万人", round(sds[-1], 3))


# 4 章：見えない状態と観測
def ch04():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.5); ax.axis("off")
    ax.text(0.2, 2.55, "本当の状態\n（見えない）", fontsize=10, va="center")
    ax.text(0.2, 0.75, "検査の所見\n（見える）", fontsize=10, va="center")
    seq = [("50 歳", "正常", None, 0), ("60 歳の検査", "病変", "所見なし\n（見逃し）", 1),
           ("63 歳の検査", "病変", "病変あり\n→ 切除", 1), ("（見逃し続けたら）", "がん", None, 2)]
    for i, (lab, s, o, k) in enumerate(seq):
        x = 2.6 + i * 2.1
        box(ax, (x, 2.55), s, fc=SCOL[k] + "40", w=1.5, h=0.65)
        if o:
            box(ax, (x, 0.75), o, fc="#ffffff", ec=GREY, w=1.5, h=0.75, fs=9.5)
            arrow(ax, (x, 2.2), (x, 1.15), col=GREY)
        if i < 3:
            arrow(ax, (x + 0.78, 2.55), (x + 1.32, 2.55), ls="--" if i == 2 else "-")
        ax.text(x, 3.15, lab, ha="center", fontsize=9.5, color=GREY)
    save(fig, "ch04_hidden.png")

    age, co, _ = cohort()
    alive = co[:, 0] + co[:, 1]
    true = co[:, 1] / alive * 100
    obs = true * D
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(age, true, color="k", lw=2, label="本当の病変の有病率（がんでない人の中で）")
    ax.plot(age, obs, color=C[0], lw=2, label="1 回の検査で見つかる割合（観測）")
    ax.fill_between(age, obs, true, color=C[0], alpha=0.12)
    ax.text(75, (true[25] + obs[25]) / 2, "見逃し", fontsize=10, color=C[0], ha="center")
    ax.set_xlabel("初めて検査を受けた年齢"); ax.set_ylabel("%")
    ax.set_title("観測は本当の値より低い", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, None)
    print(f"ch04 60 歳 真 {true[10]:.1f}% 観測 {obs[10]:.1f}%；70 歳 真 {true[20]:.1f}% 観測 {obs[20]:.1f}%")
    ax = axes[1]
    gaps = np.array([0.1, 0.25, 0.5, 1, 2, 3, 4, 5, 7, 10])
    pi = prev60(LAM)
    tot, new = [], []
    for gg in gaps:
        f = 0.0
        for y1v, w in [(1, D * pi), (0, 1 - D * pi)]:
            f += w * probs(LAM, D, np.array([y1v]), np.array([gg]))[1][0]
        tot.append(f * 100)
        new.append(D * p01(LAM, MU, gg) * 100)
    ax.plot(gaps, tot, "-o", color=C[1], lw=2, ms=4, label="2 回目の検査で見つかる割合")
    ax.plot(gaps, new, "--", color=GREY, lw=1.5, label="見逃しがなかった場合（新しくできた病変だけ）")
    ax.annotate("間隔が短くても\n見つかる分 = 見逃し", (gaps[0], tot[0]), xytext=(2.5, tot[0] + 2.0),
                fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("60 歳の検査からの間隔（年）"); ax.set_ylabel("%")
    ax.set_title("2 回目の検査には「見逃し」と「新規」が混ざる", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_ylim(0, None)
    save(fig, "ch04_true_vs_observed.png")
    print("ch04 2 回目", dict(zip(gaps.tolist(), np.round(tot, 2))), "新規のみ 3 年", round(new[5], 2))

    d = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for prior, col in [(0.1, C[2]), (pi, C[0]), (0.3, C[1])]:
        post = prior * (1 - d) / (1 - prior * d)
        ax.plot(d, post * 100, color=col, lw=2, label=f"検査前の有病率 {prior * 100:.0f}%")
        ax.axhline(prior * 100, color=col, lw=0.8, ls=":")
    ax.axvline(D, color=GREY, ls="--", lw=1)
    ax.set_xlabel("発見能 d"); ax.set_ylabel("所見なしの後に病変が残っている確率（%）")
    ax.set_title(r"所見なしでも 0 にはならない：$\pi(1-d)/(1-\pi d)$", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch04_posterior_negative.png")
    print(f"ch04 π {pi:.4f} 所見なし後 {pi*(1-D)/(1-pi*D):.4f}")


if __name__ == "__main__":
    ch01(); ch02(); ch03(); ch04()

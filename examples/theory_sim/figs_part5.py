"""第 V 部（18〜20 章）の図と数字。python figs_part5.py → theory_sim_out/figures/ と標準出力。

例の CEA（model.cea）：50 歳で全員正常、85 歳まで。戦略 A：検査なし。戦略 B：60・65・70・75 歳で検査。
費用：検査 5 万円（切除を含む）、がん 1 人 200 万円。がん 1 人あたり 2 QALY を失う。割引なし。
"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, GREY, save  # noqa: E402
import model as m  # noqa: E402

BASE = dict(lam=m.LAM, d=m.D, mu=m.MU, **m.CEA)


def icer(p):
    dc, dq, ca, cb = m.cea(**p)
    return dc, dq, ca, cb


def rr_one(lam=m.LAM, d=m.D, mu=m.MU):
    """60 歳で 1 回検査したときの、60〜75 歳のがんの相対リスク。"""
    _, xa, _ = m.cohort(lam, mu, d)
    _, xb, _ = m.cohort(lam, mu, d, exams=(60,))
    return (xb[25, 2] - xb[10, 2]) / (xa[25, 2] - xa[10, 2])


def ch18():
    _, xa, _ = m.cohort()
    _, xb, _ = m.cohort(exams=m.EXAMS)
    ca, cb = xa[-1, 2], xb[-1, 2]
    ms = np.array([[(m.microsim(n=20000, seed=s)[1][-1] == 2).mean(),
                    (m.microsim(n=20000, seed=s, exams=m.EXAMS)[1][-1] == 2).mean()] for s in range(20)])
    print(f"ch18 cohort A {ca*100:.2f}% B {cb*100:.2f}%; microsim A {ms[:,0].mean()*100:.2f} (SD {ms[:,0].std(ddof=1)*100:.2f}) "
          f"B {ms[:,1].mean()*100:.2f} (SD {ms[:,1].std(ddof=1)*100:.2f})")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax = axes[0]
    for k, col in enumerate([C[1], C[0]]):
        ax.plot(np.full(20, k) + np.linspace(-0.12, 0.12, 20), ms[:, k] * 100, ".", color=col, ms=7, alpha=0.7)
        ax.plot([k - 0.25, k + 0.25], [[ca, cb][k] * 100] * 2, color="k", lw=2.5)
    ax.set_xticks([0, 1], ["検査なし", "60〜75 歳に\n5 年ごと検査"])
    ax.set_ylabel("85 歳までのがんの累積（%）")
    ax.set_title("コホート（黒線）と microsim（点、2 万人 × 20 回）", fontsize=10.5)
    ax.set_xlim(-0.6, 1.6)
    ax = axes[1]
    ds = np.array([0.2, 0.3, 0.45, 0.6, 0.75, 0.9])
    rr = [rr_one(d=x) for x in ds]
    ax.axhspan(0.72, 0.92, color=GREY, alpha=0.2)
    ax.axhline(0.82, color=GREY, lw=1.5)
    ax.text(0.92, 0.83, "外部の試験（作り例）\nRR 0.82（0.72〜0.92）", fontsize=9, va="bottom", ha="right")
    ax.plot(ds, rr, "-o", color=C[0], label="モデルの予測（d を動かす）")
    ax.plot(m.D, rr_one(), "*", color="k", ms=13, label=f"推定値 d = 0.6 では {rr_one():.2f}")
    ax.set_xlabel("発見能 d")
    ax.set_ylabel("60 歳で 1 回検査したときの\n75 歳までのがんの相対リスク")
    ax.set_title("外部妥当性：較正に使っていない数字と比べる", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "ch18_validation.png")
    print("ch18 RR by d", dict(zip(ds, np.round(rr, 3))))
    # 受診率で薄めた ITT
    for u in (0.4, 0.5):
        print(f"  ITT u={u}: {1 - u * (1 - rr_one()):.3f}")
    # 試験の中央値 0.82 に合う d
    from scipy.optimize import brentq
    print("  d giving RR 0.82:", round(brentq(lambda x: rr_one(d=x) - 0.82, 0.05, 0.9), 3),
          "RR 0.92:", round(brentq(lambda x: rr_one(d=x) - 0.92, 0.01, 0.9), 3))


def posterior():
    from scipy.special import expit
    res = m.nuts_calib(m.simulate(), seed=1)
    return np.exp(res.draws[:, :, 0]).ravel(), expit(res.draws[:, :, 1]).ravel()


def ch19(lam_s, d_s):
    base_dc, base_dq, ca, cb = icer(BASE)
    base = base_dc / base_dq
    print(f"ch19 base: 増分費用 {base_dc:.0f} 円, 増分 QALY {base_dq:.4f}, ICER {base:.0f}, がん {ca*100:.2f}→{cb*100:.2f}%")
    ranges = {"病変ができる率 λ": ("lam", np.quantile(lam_s, 0.025), np.quantile(lam_s, 0.975)),
              "発見能 d": ("d", np.quantile(d_s, 0.025), np.quantile(d_s, 0.975)),
              "病変 → がんの率 μ": ("mu", 0.006, 0.015),
              "検査の費用": ("c_exam", 30000, 80000),
              "がんの費用": ("c_cancer", 1_500_000, 3_000_000)}
    rows = []
    for lab, (k, lo, hi) in ranges.items():
        v = [(lambda r: r[0] / r[1])(icer(dict(BASE, **{k: x}))) for x in (lo, hi)]
        rows.append((lab, v[0], v[1], lo, hi))
        print(f"  DSA {lab}: {lo:.4g}→{v[0]:.0f}, {hi:.4g}→{v[1]:.0f}")
    rows.sort(key=lambda r: abs(r[2] - r[1]))
    rng = np.random.default_rng(5)
    idx = rng.permutation(len(lam_s))
    joint = np.array([icer(dict(BASE, lam=l, d=dd))[:2] for l, dd in zip(lam_s, d_s)])
    indep = np.array([icer(dict(BASE, lam=l, d=dd))[:2] for l, dd in zip(lam_s, d_s[idx])])
    print("ch19 posterior corr(log λ, logit d)", np.corrcoef(np.log(lam_s), logit(d_s))[0, 1].round(3),
          "corr(λ, d)", np.corrcoef(lam_s, d_s)[0, 1].round(3))
    for nm, arr in [("joint", joint), ("indep", indep)]:
        ic = arr[:, 0] / arr[:, 1]
        print(f"ch19 PSA {nm}: dC {np.quantile(arr[:,0],[.025,.5,.975]).round(0)}, dQ {np.quantile(arr[:,1],[.025,.5,.975]).round(4)}, "
              f"ICER {np.quantile(ic,[.025,.5,.975]).round(-3)}")
    wtp = np.linspace(0, 3_000_000, 301)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    for i, (lab, a, b, lo, hi) in enumerate(rows):
        ax.barh(i, a - base, left=base, color=C[0], alpha=0.8)
        ax.barh(i, b - base, left=base, color=C[1], alpha=0.8)
        fmt = (lambda x: f"{x:.3f}") if lo < 1 else (lambda x: f"{x/10000:.0f} 万")
        ax.text(min(a, b) - 15000, i, fmt(lo if a < b else hi), ha="right", va="center", fontsize=8.5)
        ax.text(max(a, b) + 15000, i, fmt(hi if a < b else lo), ha="left", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.axvline(base, color="k", lw=1)
    ax.set_xlabel("ICER（万円 / QALY）")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 10000:.0f}"))
    ax.set_title("DSA：1 つずつ動かす（青＝下限、橙＝上限）", fontsize=10.5)
    xl = ax.get_xlim(); ax.set_xlim(xl[0] - 150000, xl[1] + 150000)
    ax = axes[1]
    ax.plot(indep[:, 1], indep[:, 0] / 10000, ".", color=GREY, ms=3, alpha=0.5, label="λ と d をばらばらに引く")
    ax.plot(joint[:, 1], joint[:, 0] / 10000, ".", color=C[0], ms=3, alpha=0.5, label="事後標本を丸ごと使う")
    ax.set_xlabel("増分 QALY（1 人あたり）"); ax.set_ylabel("増分費用（万円 / 人）")
    ax.set_title("PSA：費用効果平面", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, markerscale=3)
    ax = axes[2]
    for arr, col, lab in [(joint, C[0], "事後標本を丸ごと"), (indep, GREY, "ばらばらに引く")]:
        ax.plot(wtp / 10000, [(w * arr[:, 1] - arr[:, 0] > 0).mean() for w in wtp], color=col, lw=2, label=lab)
    ax.set_xlabel("支払い意思額（万円 / QALY）"); ax.set_ylabel("検査が費用対効果に優れる確率")
    ax.set_title("費用効果受容曲線（CEAC）", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "ch19_dsa_psa.png")
    for w in (800_000, 1_000_000, 1_200_000):
        print(f"  CEAC w={w}: joint {(w*joint[:,1]-joint[:,0]>0).mean():.2f} indep {(w*indep[:,1]-indep[:,0]>0).mean():.2f}")


if __name__ == "__main__":
    ch18()
    lam_s, d_s = posterior()
    ch19(lam_s, d_s)

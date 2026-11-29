"""図の共通設定。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "Hiragino Sans", "Noto Sans CJK JP", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

C = ["#2a78d6", "#d9622b", "#2e9e6a", "#8a4fc0", "#c9a227"]
GREY = "#8a8f96"
OUT = Path(__file__).resolve().parent / "theory_sim_out" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)

"""「シミュレーションモデルと較正」（docs/learn/sim）の図と数字をすべて作る。

    uv run python theory_sim.py

図は theory_sim_out/figures/、本文の数字は theory_sim_out/numbers.txt（各スクリプトの標準出力）に書く。
JAX と NumPyro が要る（uv sync --extra calib）。
"""

from __future__ import annotations

import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "theory_sim_out"
SCRIPTS = ["figs_part1", "figs_part2", "figs_part3", "figs_part4", "figs_part5", "figs_math"]


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(HERE))
    with open(OUT / "numbers.txt", "w", encoding="utf-8") as f, redirect_stdout(_Tee(sys.stdout, f)):
        for name in SCRIPTS:
            print(f"===== {name} =====", flush=True)
            runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")


if __name__ == "__main__":
    main()

# theory_sim

[シミュレーションモデルと較正](../../docs/learn/sim/index.md) の通しの例です。「正常 → 病変 → がん」の 3 状態モデルで、病変ができる率 λ と検査の発見能 d を、3,000 人の 2 回の検査の記録から推定します。データは作り例で、実データではありません。

- `model.py`: 例のモデルとデータのすべて（率の行列、コホート、マイクロシミュレーション、データを作る、尤度、statract.calib での推定、集計した目標、CEA）。
- `figs_part1.py`〜`figs_part5.py`、`figs_math.py`: 各部の図と本文の数字。
- `theory_sim.py`: 上の 6 本をまとめて動かし、`theory_sim_out/` に書く。

```bash
uv sync --extra calib
cd examples
task theory_sim:all
cd ..
uv run python tools/sync_example_assets.py --stem theory_sim
```

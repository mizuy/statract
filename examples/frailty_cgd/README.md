# frailty_cgd — 変量効果つき Cox（フレイルティ）

`cox_mixed` で施設と患者の変量効果を推定し、Andersen–Gill + `cluster(id)` と比べる。慢性肉芽腫症 RCT（`survival::cgd`）。

**読む:** [docs 単一ページ](../../docs/examples/frailty_cgd.md)（ギャラリー: [解析例](https://mizuy.github.io/statract/examples/frailty_cgd/)）。データ出典・図つき Results はそちら。

## 実行

リポジトリルートで `uv sync` のあと:

```bash
cd examples
task frailty_cgd:all
# または
cd frailty_cgd
uv run python build.py
uv run python frailty_cgd.py
```

完全な成果物は `frailty_cgd_out/`（git 管理外）。サイト掲載用に選んだ図・表だけが [`docs/examples/assets/frailty_cgd/`](../../docs/examples/assets/frailty_cgd/) にあります。

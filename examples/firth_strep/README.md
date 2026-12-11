# firth_strep — 分離が起きたロジスティック回帰と Firth 法

最尤の二項 GLM と `fit_firth` を並べ、完全分離での係数と profile CI の違いを見る。MRC ストレプトマイシン RCT（`medicaldata::strep_tb`）。

**読む:** [docs 単一ページ](../../docs/examples/firth_strep.md)（ギャラリー: [解析例](https://mizuy.github.io/statract/examples/firth_strep/)）。データ出典・図つき Results はそちら。

## 実行

リポジトリルートで `uv sync` のあと:

```bash
cd examples
task firth_strep:all
# または
cd firth_strep
uv run python build.py
uv run python firth_strep.py
```

完全な成果物は `firth_strep_out/`（git 管理外）。サイト掲載用に選んだ図・表だけが [`docs/examples/assets/firth_strep/`](../../docs/examples/assets/firth_strep/) にあります。

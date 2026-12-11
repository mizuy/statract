# lasso_pbc — LASSO の Cox 回帰

`cv_penalized(family="cox")` で λ を交差検証で選び、通常の Cox と係数を比べ、ブートストラップで選択の安定性を見る。`survival::pbc`。

**読む:** [docs 単一ページ](../../docs/examples/lasso_pbc.md)（ギャラリー: [解析例](https://mizuy.github.io/statract/examples/lasso_pbc/)）。データ出典・図つき Results はそちら。

## 実行

リポジトリルートで `uv sync` のあと:

```bash
cd examples
task lasso_pbc:all
# または
cd lasso_pbc
uv run python build.py
uv run python lasso_pbc.py
```

完全な成果物は `lasso_pbc_out/`（git 管理外）。サイト掲載用に選んだ図・表だけが [`docs/examples/assets/lasso_pbc/`](../../docs/examples/assets/lasso_pbc/) にあります。

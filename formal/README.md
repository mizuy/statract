# formal: Lean で解析の整合性を検査する試作

AI が書いた統計解析を、人がコードを読まずに確かめられるようにする試作です。解析の手順を Lean 4 で書き、宣言と合うことを型検査で確かめ、検査を通った手順だけを statract で計算します。

statract 本体はこのディレクトリに依存しません。

## 流れ

1. **宣言**（`Examples/Bleeding.lean` の `study`）: 研究の問い、治療、アウトカム、推定量、変数の役割、因果の図を書く。
2. **解析手順**（同じファイルの `analysis`）: 契約を組み合わせて書く。数値計算は書かない。
3. **型検査**（`lake build`）: 手順が宣言と合わなければ、ここでエラーになる。
4. **書き出し**（`lake exe export`）: 検査を通った手順を JSON にする（`plans/bleeding.json`）。
5. **実行**（`executor/run.py`）: JSON を読み、statract を呼び、データ条件を確かめ、報告を作る。

Lean は計算をしません。計算は statract がします。

## 動かす

Lean 4.24.0 が必要です。ふつうは [elan](https://github.com/leanprover/elan) で入れます。クラウドの環境では、GitHub のリリースから `lean-4.24.0-linux.tar.zst` を取って展開し、`bin` を `PATH` に足せば動きます。

```sh
formal/run_example.sh          # 検査、書き出し、実行をまとめて行う
uv run pytest tests/formal     # テスト。Lean がなければ Lean の部分は飛ばす
```

報告は `formal/out/report.md` にできます。

## 型検査が止めるもの

`wrong/` に、誤った手順を 1 つずつ置いています。どれも `lake env lean wrong/<名前>.lean` でエラーになります。

| ファイル | 誤り | エラー |
| --- | --- | --- |
| `01_att_for_ate` | 宣言は ATE、手順は ATT の重み | 型が合わない |
| `02_post_treatment` | 治療後の変数（入院日数）で調整 | 治療前の変数だけ |
| `03_missing_confounder` | 抗血栓薬を調整していない | バックドア基準を満たさない |
| `04_collider` | 合流点（高血圧）を調整し、道が開く | バックドア基準を満たさない |
| `05_classical_variance` | 重みつきの推定に通常の分散 | 通常の分散は使えない |
| `06_wrong_scale` | 宣言はリスク差、手順はオッズ比 | 型が合わない |
| `07_unknown_variable` | 宣言にない変数名 | 識別子がない |
| `08_bad_declaration` | 治療前とした変数が、図では治療の子孫 | 宣言のつじつまが合わない |

## 中身

| ファイル | 内容 |
| --- | --- |
| `StatCheck/Dag.lean` | 因果の図と、バックドア基準の判定 |
| `StatCheck/Study.lean` | 宣言の型 |
| `StatCheck/Contract.lean` | 契約。調整変数、重み、推定値、解析の型 |
| `StatCheck/Export.lean` | JSON への書き出し |
| `Examples/Bleeding.lean` | 例: クリップと後出血（Learn 第 6 章の模擬データ） |
| `Examples/BleedingChecks.lean` | バックドア基準の判定が期待どおりかの確認 |
| `executor/run.py` | 実行器 |
| `executor/demo_data.py` | 模擬データ |

## 契約

契約は「この手法は、この条件と仮定のもとで、この量を推定する」という主張です。証明はしていません。文献を根拠に、型として置いています。今あるのは 2 つです。

- `Weights.propensity`: 傾向スコアの逆確率重み。statract の `propensity_weights`。
- `Estimate.weighted`: 重みつきの群平均の対比。statract の `PropensityWeights.effect`。

1 つの契約は 4 つの部分を持ちます。

| 部分 | 確かめるもの | 報告での区分 |
| --- | --- | --- |
| 前提（治療前の変数だけ、バックドア基準、分散の種類） | Lean の型検査 | 証明済み |
| データ条件（重複なし、バランス、重みの大きさ） | 実行器 | データで確認 |
| 仮定（未測定交絡なし、正値性など） | 人 | 人が判断 |
| 結論（何を推定するか） | 型の添字 | 証明済み |

## 信頼しているもの

- Lean の検査器。
- 契約（`Contract.lean`）と、バックドア基準の判定（`Dag.lean`）。判定は例で確かめただけで、正しさの証明はしていません。
- 書き出し（`Export.lean`）と実行器（`executor/run.py`）。契約 1 つを statract の関数 1 つに対応させます。
- statract。

## まだないもの

- 宣言を計画書のように書く構文（今は Lean の構造体をそのまま書く）。
- データの加工（組み入れ条件、変数の作り方）の宣言。
- 傾向スコアの重みづけ以外の手法。
- 宣言の固定（ハッシュ）と、試した解析の履歴。

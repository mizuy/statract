# LASSO の Cox 回帰

`lasso_pbc` — LASSO の Cox 回帰（係数の経路、交差検証、選ばれる変数の安定性）

原発性胆汁性胆管炎（primary biliary cholangitis、PBC）の Mayo 試験で、17 個の候補変数から死亡の予測に使う変数を LASSO（least absolute shrinkage and selection operator）で選びます。`cv_penalized(..., family="cox")` は R の `glmnet` / `cv.glmnet` に合わせてあります。

[← ギャラリー](index.md) · [実行用ディレクトリと手順（GitHub）](https://github.com/mizuy/statract/tree/main/examples/lasso_pbc)

## 目的概説

候補が多いとき、全部を入れた Cox モデルは過学習しやすく、一つずつ p 値で選ぶ方法（ステップワイズ）は不安定です。LASSO は係数の絶対値の和に罰をつけ、小さい係数をちょうど 0 にします。罰の強さ $\lambda$ は交差検証（cross-validation、CV）で選びます。

ここでは三つを見ます。

1. $\lambda$ を変えたときの係数の経路
2. 10 分割 CV での $\lambda$ の選び方（`lambda.min` と `lambda.1se`）
3. データを少し変えると、選ばれる変数がどれだけ変わるか（ブートストラップ）

考え方は Learn の [第 11 章 正則化](../learn/11_regularization.md)（[11.2 係数の経路](../learn/11_regularization.md#path)、[11.3 λ を交差検証で選ぶ](../learn/11_regularization.md#choose-lambda)、[11.4 一回では当てにならない](../learn/11_regularization.md#unstable)）にあります。PBC と LASSO の Cox は Tibshirani（1997）の例でもあります。

## データと列の説明

| 項目 | 内容 |
|------|------|
| ソース | R `survival::pbc`（Mayo Clinic の D-ペニシラミン試験）。ライセンス LGPL (>= 2)。git 非収載 |
| 取得 | `build.py`（R があれば `data(pbc, package="survival")`、なければ Rdatasets CSV） |
| 単位 | 患者 1 行。無作為化された 312 人のうち、検査値がそろった 276 人。死亡 111 人 |

| 列 | 意味 |
|----|------|
| `time`, `death` | 登録から死亡または打ち切りまでの年。肝移植は打ち切り |
| `trt` | `D-penicillamine` / `placebo` |
| `age`, `sex` | 年齢、性 |
| `ascites`, `hepato`, `spiders`, `edema` | 腹水、肝腫大、くも状血管腫、浮腫（0、0.5、1） |
| `stage` | 組織病期（1–4、数値として） |
| `log_bili`, `log_chol`, `log_copper`, `log_alk_phos`, `log_ast`, `log_trig`, `log_protime` | ビリルビン、コレステロール、尿中銅、ALP、AST、中性脂肪、プロトロンビン時間の対数 |
| `albumin`, `platelet` | アルブミン、血小板 |

## CQ と大まかな解析方針

**CQ** — PBC 患者の死亡を予測するのに、17 個の候補のうちどれが必要か。

方針:

1. 検査値の欠測がある 36 人を除く（下の flowchart）
2. Table 1（`hue=trt`）
3. 17 変数の LASSO Cox。係数の経路と 10 分割 CV（乱数の種を固定）
4. `lambda.min` と `lambda.1se` の係数を、全変数の Cox の HR と並べる
5. 患者をブートストラップで 50 回選び直し、同じ手順で選ばれる割合を数える

## flowchart / tableone

```mermaid
flowchart TB
  classDef keep fill:#e8f5e9,stroke:#2e7d32,color:#111
  classDef drop fill:#f5f5f5,stroke:#9e9e9e,color:#333
  A["Randomized<br/>312 rows"]:::keep
  B["Analysis set<br/>276 rows"]:::keep
  X1["Missing cholesterol, copper, triglycerides or platelets<br/>excluded: 36 rows"]:::drop
  A --> B
  A -.-> X1
```

### Table 1（`hue=trt`）

=== "表"

    --8<-- "examples/assets/lasso_pbc/table1_gt.md"

    [CSV](assets/lasso_pbc/table1.csv)

=== "コード"

    ```python
    from statract import agg_category, agg_mean_sd, agg_median_iqr, tableone

    tableone(cohort, TABLEONE_PARAMS, hue="trt", add_all=True)  # 項目は lasso_pbc.py
    ```

## メインの解析方法とそのコア

LASSO の Cox は、部分尤度 $\ell(\beta)$ に罰をつけた

$$
-\frac{1}{n}\,\ell(\beta) + \lambda \sum_{j} \lvert\beta_j\rvert
$$

を最小にします。変数は標準化してから罰をつけ、係数は元の単位に戻して返します（`glmnet` の既定と同じ）。$\lambda$ を大きい方から小さい方へ動かすと、係数が一つずつ 0 から離れます（経路）。

CV では患者を 10 組に分け、9 組で当てはめて残りの 1 組の部分尤度の逸脱度（deviance）を測ります。逸脱度が最小の $\lambda$ が `lambda.min`、その最小値から 1 標準誤差の範囲で最も大きい（変数が少ない）$\lambda$ が `lambda.1se` です。

- `cv_penalized(cohort, "Surv(time, death) ~ trt + age + ...", family="cox", n_folds=10, seed=...)`
- 経路の図: `cv.fit.plot()`、CV の図: `cv.plot()`
- 係数: `cv.coef("min")`、`cv.coef("1se")`、名前は `cv.fit.coef_names`

## 結果

### 係数の経路と CV

=== "図"

    ![Lasso path and CV](assets/lasso_pbc/path_cv.png)

    破線は左から `lambda.min` と `lambda.1se` です。

=== "表"

    `lambda.min` = 0.0558（8 変数）、`lambda.1se` = 0.129（8 変数）。

    [CV の表（CSV）](assets/lasso_pbc/cv_table.csv)

=== "コード"

    ```python
    import matplotlib.pyplot as plt
    from statract import cv_penalized

    cv = cv_penalized(cohort, FORMULA, family="cox", n_folds=10, seed=20261211)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    cv.fit.plot(ax=left)
    cv.plot(ax=right)
    ```

### 選ばれた変数と HR

=== "表"

    | term | HR（lambda.min） | HR（lambda.1se） | HR（全変数の Cox） | p（全変数の Cox） |
    | --- | --- | --- | --- | --- |
    | log_bili | 1.90 | 1.77 | 1.88 | 0.0004 |
    | edema | 1.96 | 1.60 | 2.51 | 0.016 |
    | albumin | 0.63 | 0.79 | 0.54 | 0.041 |
    | log_protime | 4.11 | 1.60 | 11.5 | 0.070 |
    | ascites | 1.28 | 1.36 | 1.23 | 0.58 |
    | log_copper | 1.29 | 1.11 | 1.33 | 0.11 |
    | stage | 1.19 | 1.08 | 1.44 | 0.039 |
    | age（1 歳） | 1.018 | 1.005 | 1.031 | 0.007 |
    | ほかの 9 変数 | 1（0） | 1（0） | | |

    [CSV](assets/lasso_pbc/coefficients.csv)

=== "コード"

    ```python
    import polars as pl
    from statract import cox_ph

    coef = pl.DataFrame({"term": cv.fit.coef_names, "lambda_min": cv.coef("min"), "lambda_1se": cv.coef("1se")})
    full = cox_ph(cohort, FORMULA).tidy(exponentiate=True)
    ```

### 選ばれる変数の安定性（ブートストラップ 50 回）

=== "図"

    ![Selection stability](assets/lasso_pbc/stability.png)

=== "表"

    [CSV](assets/lasso_pbc/stability.csv)

=== "コード"

    ```python
    rng = np.random.default_rng(20261211)
    for r in range(50):
        sample = cohort[rng.integers(0, cohort.height, cohort.height).tolist()]
        again = cv_penalized(sample, FORMULA, family="cox", n_folds=10, seed=20261212 + r)
        kept_1se += again.coef("1se") != 0
    ```

## 解釈と解説

選ばれたのは、ビリルビン、浮腫、アルブミン、プロトロンビン時間、腹水、尿中銅、病期、年齢の 8 つです。治療（D-ペニシラミン）は選ばれず、全変数の Cox でも HR 1.00 でした。PBC の予後因子としてよく知られた顔ぶれです（Mayo のリスクスコアはビリルビン、アルブミン、プロトロンビン時間、浮腫、年齢）。

読み方の要点:

- **係数は縮んでいる**: LASSO の HR は全変数の Cox より 1 に近くなります。とくに `lambda.1se` では強く縮みます（プロトロンビン時間 11.5 → 1.6）。予測には役立ちますが、HR を効果の大きさとして読んではいけません。罰をつけた推定には普通の信頼区間もありません
- **`lambda.min` と `lambda.1se`**: ここではどちらも 8 変数でしたが、`lambda.1se` の方が係数が小さく、単純です
- **選ばれる変数は揺れる**: ブートストラップで選び直すと、`lambda.1se` で毎回残るのはビリルビンだけでした。年齢とプロトロンビン時間は約半分の回でしか残りません。逆に AST やくも状血管腫も時々入ります。1 回の LASSO で選ばれた変数を「本当に効く変数」と読むのは危険です（[第 11 章 11.4](../learn/11_regularization.md#unstable)）

限界:

- 欠測のある 36 人を除いた完全ケース解析です。欠測が多い研究では多重代入を考えます
- 予測性能の評価（較正や識別）はここではしていません。[`pred_support`](pred_support.md) を参照してください
- 病期は 1–4 を数値として入れています

## 実行と成果物

```bash
cd examples
task lasso_pbc:all   # ブートストラップを含め約 1–2 分
uv run python ../tools/sync_example_assets.py --stem lasso_pbc
```

サイト掲載は `assets/lasso_pbc/` のみ（`lasso_pbc_out/` からのコピー）。

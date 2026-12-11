# 変量効果つき Cox（フレイルティ）

`frailty_cgd` — 施設と患者の変量効果を持つ Cox モデル（`cox_mixed`）

13 施設で行われた慢性肉芽腫症（chronic granulomatous disease、CGD）のランダム化比較試験（randomized controlled trial、RCT）で、Cox モデルに施設や患者の変量効果（**フレイルティ**、frailty）を入れます。初回感染では施設のばらつき、繰り返す感染では患者のばらつきを見ます。

[← ギャラリー](index.md) · [実行用ディレクトリと手順（GitHub）](https://github.com/mizuy/statract/tree/main/examples/frailty_cgd)

## 目的概説

同じ施設の患者、同じ患者の繰り返しのイベントは、互いに似ます。Cox モデルでこれを扱う方法は二つあります。

- **頑健分散**（`cluster(id)`）: 係数は普通の Cox のまま、標準誤差（standard error、SE）だけを直す。[`cox_retinopathy`](cox_retinopathy.md) の方法
- **フレイルティ**（`cox_mixed` の `(1 | id)`）: 施設や患者ごとの対数ハザードのずれ $b$ を、正規分布 $N(0, \sigma^2)$ に従う変量効果としてモデルに入れる。ずれの大きさ $\sigma^2$ も推定する

フレイルティは、ロジスティック回帰の混合モデル（[`logit_indo`](logit_indo.md)）を生存時間に移したものです。考え方は Learn の [第 15 章 階層モデル](../learn/15_hierarchical.md) と [第 16 章 16.5 Cox 比例ハザードモデル](../learn/16_survival.md#cox) にあります。

## データと列の説明

| 項目 | 内容 |
|------|------|
| ソース | R `survival::cgd`（ガンマインターフェロン［rIFN-g］の多施設 RCT、Fleming と Harrington 1991）。ライセンス LGPL (>= 2)。git 非収載 |
| 取得 | `build.py`（R があれば `data(cgd, package="survival")`、なければ Rdatasets CSV） |
| 単位 | `episodes`: 感染ごとのリスク区間 1 行（計数過程の形）、203 行、感染 76 件。`first`: 患者ごとの初回の区間、128 人、初回感染 44 件。行の除外なし |

| 列 | 意味 |
|----|------|
| `id` | 患者 |
| `center` | 施設（13） |
| `treat` | `rIFN-g` / `placebo`。参照は `placebo` |
| `tstart`, `tstop`, `event` | リスク区間の始まりと終わり（日）、重い感染 |
| `time` | `first` で、初回感染または打ち切りまでの日数 |
| `age`, `sex`, `inherit`, `steroids`, `propylac`, `region` | 年齢、性、遺伝形式、入院時のステロイド、予防的抗菌薬、地域 |

## CQ と大まかな解析方針

**CQ** — rIFN-g は CGD 患者の重い感染を減らすか。施設や患者のばらつきを入れると、ハザード比（hazard ratio、HR）と SE はどう変わるか。

方針:

1. Table 1（患者単位、`hue=treat`）と施設ごとの人数
2. 初回感染の Kaplan–Meier（KM）
3. **初回感染**: Cox と、施設の変量切片 `(1 | center)` を入れた `cox_mixed`
4. **繰り返す感染**: Andersen–Gill の Cox（モデルベース SE と `cluster(id)` の頑健 SE）、患者の変量切片 `(1 | id)`、施設と患者の両方 `(1 | center) + (1 | id)`
5. 変量効果の分散が 0 かどうかの尤度比検定
6. 患者フレイルティのモデルの forest

## flowchart / tableone

除外はありません（128 人、203 区間）。

### Table 1（`hue=treat`、患者単位）

=== "表"

    --8<-- "examples/assets/frailty_cgd/table1_gt.md"

    [CSV](assets/frailty_cgd/table1.csv)

=== "コード"

    ```python
    from statract import agg_category, agg_mean_sd, tableone

    tableone(
        first,
        {
            "Age (years)": ("age", agg_mean_sd),
            "Sex": ("sex", agg_category),
            "Inheritance": ("inherit", agg_category),
            "Steroids at entry": ("steroids", agg_category),
            "Prophylactic antibiotics": ("propylac", agg_category),
            "Region": ("region", agg_category),
        },
        hue="treat",
        add_all=True,
    )
    ```

施設の人数は 4–26 人で、半分の施設は 8 人以下です（[CSV](assets/frailty_cgd/centers.csv)）。

## メインの解析方法とそのコア

患者 $i$（施設 $c$）のハザードを

$$
h_i(t) = h_0(t)\exp\bigl(x_i^\top\beta + b_{c}\bigr),\qquad b_c \sim N(0, \sigma^2_{\text{center}})
$$

とします。繰り返す感染では $b_c$ の代わりに患者の $b_i \sim N(0, \sigma^2_{\text{id}})$ を入れ、区間 $(t_{\text{start}}, t_{\text{stop}}]$ ごとにリスク集合に入れます（Andersen–Gill の計数過程）。$b$ を積分した部分尤度（Laplace 近似）を最大にして $\beta$ と $\sigma^2$ を求めます。R の `coxme` と同じ定式化です。

- Cox: `cox_ph(first, "Surv(time, event) ~ treat + age + inherit + steroids")`
- 施設フレイルティ: `cox_mixed(first, "Surv(time, event) ~ ... + (1 | center)")`
- 患者フレイルティ: `cox_mixed(episodes, "Surv(tstart, tstop, event) ~ ... + (1 | id)")`
- 分散の表: `fit.variance_table()`、係数: `fit.tidy(exponentiate=True)`

$\sigma^2 = 0$ の検定では、帰無仮説が範囲の端にあるので、尤度比統計量の p 値は自由度 1 のカイ二乗の半分にします。

## 結果

**128 人（13 施設）、初回感染 44 件。全体では 203 区間、感染 76 件**。

### 初回感染の Kaplan–Meier

=== "図"

    ![KM to first infection](assets/frailty_cgd/km_first.png)

=== "コード"

    ```python
    from statract import plot_survival

    ax = plot_survival(first, time="time", status="event", hue="treat", time_step=100)
    ax.set_xlabel("Days from randomization")
    ax.set_ylabel("Free of serious infection")
    ```

### 初回感染: 施設の変量効果

=== "表"

    | model | HR（rIFN-g） | 95% CI | SE（log HR） | p |
    | --- | --- | --- | --- | --- |
    | Cox | 0.314 | 0.161–0.613 | 0.341 | 0.00068 |
    | Cox + (1 \| center) | 0.314 | 0.161–0.613 | 0.341 | 0.00068 |

    施設の分散の推定値は 0（6×10⁻¹⁶）、尤度比検定の p = 0.50 です。

    [比較（CSV）](assets/frailty_cgd/first_compare.csv) · [分散（CSV）](assets/frailty_cgd/first_variance.csv) · [検定（CSV）](assets/frailty_cgd/first_frailty_test.csv)

=== "コード"

    ```python
    from statract import cox_mixed, cox_ph

    cox_first = cox_ph(first, "Surv(time, event) ~ treat + age + inherit + steroids")
    center = cox_mixed(first, "Surv(time, event) ~ treat + age + inherit + steroids + (1 | center)")
    center.variance_table()
    ```

### 繰り返す感染: 患者の変量効果

=== "表"

    | model | HR（rIFN-g） | 95% CI | SE（log HR） | p |
    | --- | --- | --- | --- | --- |
    | Andersen–Gill、モデルベース SE | 0.333 | 0.199–0.557 | 0.262 | 0.000028 |
    | Andersen–Gill + cluster(id) | 0.333 | 0.182–0.610 | 0.309 | 0.00038 |
    | Cox + (1 \| id) | 0.366 | 0.203–0.658 | 0.299 | 0.00078 |
    | Cox + (1 \| center) + (1 \| id) | 0.363 | 0.202–0.651 | 0.299 | 0.00069 |

    | model | group | 分散 | SD |
    | --- | --- | --- | --- |
    | Cox + (1 \| id) | id | 0.487 | 0.698 |
    | Cox + (1 \| center) + (1 \| id) | center | 0.018 | 0.136 |
    | Cox + (1 \| center) + (1 \| id) | id | 0.468 | 0.684 |

    患者の分散が 0 かの尤度比検定: 統計量 6.59、p = 0.0051。

    [比較（CSV）](assets/frailty_cgd/recurrent_compare.csv) · [分散（CSV）](assets/frailty_cgd/recurrent_variance.csv) · [検定（CSV）](assets/frailty_cgd/recurrent_frailty_test.csv)

=== "コード"

    ```python
    ag = cox_ph(episodes, "Surv(tstart, tstop, event) ~ treat + age + inherit + steroids")
    ag_robust = cox_ph(episodes, "Surv(tstart, tstop, event) ~ treat + age + inherit + steroids + cluster(id)")
    patient = cox_mixed(episodes, "Surv(tstart, tstop, event) ~ treat + age + inherit + steroids + (1 | id)")
    both = cox_mixed(
        episodes, "Surv(tstart, tstop, event) ~ treat + age + inherit + steroids + (1 | center) + (1 | id)"
    )
    ```

### 患者フレイルティのモデル（forest）

=== "図"

    ![Cox with patient frailty](assets/frailty_cgd/recurrent_forest.png)

=== "表"

    [CSV](assets/frailty_cgd/recurrent_tidy.csv)

=== "コード"

    ```python
    from statract import plot_forest

    plot_forest(patient.tidy(exponentiate=True), out / "figures" / "recurrent_forest.png",
                xlabel="Hazard ratio", ratio=True, layout="table")
    ```

## 解釈と解説

rIFN-g は重い感染のハザードを約 3 分の 1 にしました。どのモデルでも HR は 0.31–0.37 で、結論は変わりません。

- **初回感染と施設**: 施設の分散は 0 と推定され、`cox_mixed` は普通の Cox と同じ答えを返しました。施設は 13 しかなく、半分は 8 人以下なので、施設のばらつきを測る情報がほとんどありません。分散 0 は「施設差がない」の証明ではなく、「このデータでは見えない」と読みます
- **繰り返す感染と患者**: 患者の SD は約 0.7 で、感染しやすい患者がいることを示します（p = 0.005）。exp(0.7) ≈ 2 なので、患者のハザードは典型的に 2 倍程度ばらつきます
- **頑健分散とフレイルティ**: 頑健 SE（0.309）とフレイルティの SE（0.299）は近い値です。モデルベースの SE（0.262）は、同じ患者の感染を独立とみなすので小さすぎます。頑健分散は平均的な（周辺の）HR を、フレイルティは同じ患者の中での（条件付きの）HR を推定するので、HR の値も少し違います（0.333 と 0.366）
- 施設と患者の両方を入れると、施設の分散は小さく（SD 0.14）、尤度はこのあたりでほとんど平らです。R の `coxme` でも施設の分散は 0 に近く（0.0004）、どちらも「ほぼ 0」と読みます

R `coxme` との照合: 患者フレイルティのモデルで、分散は statract 0.487、coxme 0.483、HR は 0.3657 と 0.3656 でした（[Models vs R](../models/vs-r.md) の許容差の範囲）。

限界:

- 入院時ステロイドは 3 人だけで、その HR の区間はとても広い
- 繰り返すイベントは、前の感染がその後に影響しうる（状態依存）。ここでは扱っていない

## 実行と成果物

```bash
cd examples
task frailty_cgd:all
uv run python ../tools/sync_example_assets.py --stem frailty_cgd
```

サイト掲載は `assets/frailty_cgd/` のみ（`frailty_cgd_out/` からのコピー）。

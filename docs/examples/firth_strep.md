# 分離が起きたロジスティック回帰と Firth 法

`firth_strep` — 最尤推定と Firth のロジスティック回帰（プロファイル尤度区間）

イベントが少ない小さな試験で、ある群にイベントが一つもないと、ロジスティック回帰の最尤推定は無限大に逃げます（**分離**、separation）。1948 年の英国医学研究評議会（Medical Research Council、MRC）のストレプトマイシン試験で、`fit_glm` が壊れる様子と、`fit_firth` が有限の推定とプロファイル尤度の区間を返す様子を見ます。

[← ギャラリー](index.md) · [実行用ディレクトリと手順（GitHub）](https://github.com/mizuy/statract/tree/main/examples/firth_strep)

## 目的概説

ロジスティック回帰の係数は、尤度が最大になる点です。説明変数のある水準でイベントが 0 件（または全員）だと、係数を大きくするほど尤度が上がり続け、最大の点がありません。ソフトウェアは途中で止まり、とても大きな係数と、さらに大きな標準誤差（standard error、SE）を返します。Wald 検定の p 値は 1 に近くなり、「効果がない」ように見えてしまいます。

Firth の方法は尤度に小さな罰を足して、係数を有限にします。区間は Wald ではなくプロファイル尤度で作ります。理論は Learn の [第 14 章 14.8 最尤推定が無限大になるとき：分離](../learn/14_likelihood.md#separation) にあります。

## データと列の説明

| 項目 | 内容 |
|------|------|
| ソース | `medicaldata::strep_tb`（MRC 1948、肺結核のランダム化比較試験［randomized controlled trial、RCT］）。MIT ライセンス。git 非収載 |
| 取得 | `build.py`（R の `medicaldata`、なければ Rdatasets の CSV、それもなければパッケージの `.rda`） |
| 単位 | 患者 1 行。107 人。行の除外なし |

| 列 | 意味 |
|----|------|
| `arm` | `Streptomycin` / `Control`（安静のみ）。参照は `Control` |
| `condition` | 入院時の全身状態 `Good` / `Fair` / `Poor` |
| `poor` | `condition == "Poor"` |
| `death` / `death01` | 6 か月までの死亡（X 線評価 `rad_num == 1`） |
| `improved` / `improved01` | 6 か月の X 線で改善 |
| `sex`, `temp_f`, `esr`, `cavitation` | Table 1（性、体温、赤沈、空洞） |

## CQ と大まかな解析方針

**CQ** — ストレプトマイシンは 6 か月以内の死亡を減らすか。全身状態で調整したオッズ比（odds ratio、OR）はいくつか。

方針:

1. 全 107 人を使う（除外なし。flowchart は置かない）
2. Table 1 と、群 × 全身状態ごとの死亡数
3. `death01 ~ arm + poor` を最尤（`fit_glm`）と Firth（`fit_firth`）で当てはめ、係数・SE・区間を並べる
4. Firth の OR をプロファイル尤度の 95% 信頼区間（confidence interval、CI）で forest に描く
5. 副次: `improved01 ~ arm + condition` でも同じことが起きるのを確かめる

## flowchart / tableone

除外はありません（107 人）。

### Table 1（`hue=arm`）

=== "表"

    --8<-- "examples/assets/firth_strep/table1_gt.md"

    [CSV](assets/firth_strep/table1.csv)

=== "コード"

    ```python
    from statract import agg_category, tableone

    tableone(
        cohort,
        {
            "Sex": ("sex", agg_category),
            "General condition": ("condition", agg_category),
            "Temperature (F)": ("temp_f", agg_category),
            "ESR (mm/h)": ("esr", agg_category),
            "Cavitation": ("cavitation", agg_category),
            "Death by 6 months": ("death", agg_category),
            "Improved on X-ray": ("improved", agg_category),
        },
        hue="arm",
        add_all=True,
    )
    ```

### 群と全身状態ごとの死亡

全身状態が Good か Fair の 53 人には死亡が一人もいません。死亡 18 人はすべて Poor です。これが `poor` の係数を無限大にします。

| arm | condition | n | deaths | improved |
| --- | --- | --- | --- | --- |
| Control | Good | 8 | 0 | 8 |
| Control | Fair | 20 | 0 | 9 |
| Control | Poor | 24 | 14 | 0 |
| Streptomycin | Good | 8 | 0 | 8 |
| Streptomycin | Fair | 17 | 0 | 14 |
| Streptomycin | Poor | 30 | 4 | 16 |

[CSV](assets/firth_strep/crosstab.csv)

## メインの解析方法とそのコア

モデルは

$$
\operatorname{logit} P(\text{death}) = \beta_0 + \beta_1\,\text{Streptomycin} + \beta_2\,\text{poor}.
$$

最尤推定は対数尤度 $\ell(\beta)$ を最大にします。Firth の方法は Fisher 情報行列 $I(\beta)$ を使って

$$
\ell^*(\beta) = \ell(\beta) + \tfrac12 \log\lvert I(\beta)\rvert
$$

を最大にします（Firth 1993、Heinze と Schemper 2002）。罰は、ベイズで言えば Jeffreys の事前分布にあたります。分離があっても $\ell^*$ には最大の点があります。区間は、$\ell^*$ をほかの係数について最大にしたプロファイルから作ります（R の `logistf` の既定と同じ）。罰つき尤度の曲がりは対称でないので、Wald の区間は当てになりません。

- 最尤: `fit_glm(cohort, "death01 ~ arm + poor", family="binomial")`
- Firth: `fit_firth(cohort, "death01 ~ arm + poor")` → `tidy()`（プロファイル区間、尤度比 p）、`tidy(method="wald")`
- forest: `plot_forest(..., layout="table")`

## 結果

### 最尤と Firth（対数オッズ）

=== "表"

    | term | 最尤 推定 | 最尤 SE | 最尤 Wald p | Firth 推定 | Firth SE | Firth プロファイル 95% CI | Firth 尤度比 p |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | (Intercept) | −19.87 | 2262 | 0.99 | −4.13 | 1.43 | −8.97 – −2.17 | 5.4×10⁻¹⁰ |
    | Streptomycin | −2.21 | 0.68 | 0.0011 | −2.09 | 0.66 | −3.47 – −0.88 | 0.00053 |
    | poor | 20.21 | 2262 | 0.99 | 4.45 | 1.48 | 2.33–9.32 | 5.7×10⁻⁸ |

    [CSV](assets/firth_strep/death_compare.csv)

=== "コード"

    ```python
    from statract import fit_firth, fit_glm

    ml = fit_glm(cohort, "death01 ~ arm + poor", family="binomial").tidy()
    firth = fit_firth(cohort, "death01 ~ arm + poor")
    profile = firth.tidy()               # プロファイル尤度の区間と尤度比検定
    wald = firth.tidy(method="wald")
    ```

最尤の `poor` は係数 20、SE 2262、p = 0.99 です。死亡がすべて Poor にいるのに「関係なし」に見えます。係数 20 は止まった場所にすぎず、意味はありません。Firth では有限の 4.45 になり、尤度比検定の p は 5.7×10⁻⁸ です。治療の係数は、分離に関わらないので最尤とほぼ同じです。

### Firth の OR（forest）

=== "図"

    ![Firth logistic, death](assets/firth_strep/death_forest.png)

=== "表"

    | term | OR | 95% CI（プロファイル） | p |
    | --- | --- | --- | --- |
    | Streptomycin | 0.12 | 0.03–0.42 | 0.00053 |
    | poor | 85.3 | 10.2–11,184 | 5.7×10⁻⁸ |

    [CSV](assets/firth_strep/death_firth_or.csv)

=== "コード"

    ```python
    from statract import plot_forest

    table = firth.tidy(exponentiate=True).filter(pl.col("term") != "(Intercept)")
    plot_forest(table, out / "figures" / "death_forest.png", xlabel="Odds ratio", ratio=True, layout="table")
    ```

### 副次: X 線での改善

`improved01 ~ arm + condition` でも、Good は全員改善、Control の Poor は改善 0 人で、最尤の係数の絶対値は 18–20、SE は 1417 になります。Firth では有限です。

=== "図"

    ![Firth logistic, improved](assets/firth_strep/improved_forest.png)

=== "表"

    [最尤と Firth の比較（CSV）](assets/firth_strep/improved_compare.csv) · [Firth の OR（CSV）](assets/firth_strep/improved_firth_or.csv)

=== "コード"

    ```python
    improved = fit_firth(cohort, "improved01 ~ arm + condition")
    improved.tidy(exponentiate=True)
    ```

## 解釈と解説

ストレプトマイシンは、全身状態で調整して 6 か月以内の死亡のオッズを約 0.12 倍にしました（95% CI 0.03–0.42）。死亡は 18 人だけなので、区間は広いままです。

読み方の要点:

- 最尤で **係数が 10 を超え、SE がその何十倍もある**行は、分離を疑います。その p 値（ここでは 0.99）は使えません
- Firth の推定は有限になりますが、`poor` の区間 10–11,184 のように、データが少ないことは隠せません。「とても大きいが、どれだけ大きいかは分からない」と読みます
- Firth の区間はプロファイル尤度で作ります。Wald の区間（[CSV](assets/firth_strep/death_compare.csv) の `firth_wald_*`）は、`poor` の下限が対数オッズで 1.55（OR 4.7）と、プロファイルの 2.33（OR 10.2）からずれます

限界:

- 1948 年の試験で、現在の結核治療を代表しません
- 全身状態の「Poor」は死亡とほぼ同じ情報を持つので、調整の意味は限られます。教材として分離を見せるための例です

## 実行と成果物

```bash
cd examples
task firth_strep:all
uv run python ../tools/sync_example_assets.py --stem firth_strep
```

サイト掲載は `assets/firth_strep/` のみ（`firth_strep_out/` からのコピー）。

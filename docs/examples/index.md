# 解析例ギャラリー

[tableone](../tableone/overview.md)、[models](../models/overview.md)、[viz](../viz/overview.md)、[cea](../cea/overview.md) を、公開教学データで **入力 → 解析 → 図** まで通した例です。生データ CSV はリポジトリに入れていません。実行手順とコードの目次は [`examples/README.md`](https://github.com/mizuy/statract/blob/main/examples/README.md) です。統計の考え方の解説は [Learn](../learn/index.md) にあり、各例は理論を繰り返さず関係する章へリンクします（カードの「解説 →」）。

方針の正本は [ギャラリー方針](https://github.com/mizuy/statract/blob/main/docs/examples/policy.md)。各カードの**主リンクは docs 内の単一ページ**です。読み順は **目的概説 → データと列 → CQ と方針 → flowchart / tableone → メイン解析 → 結果（図/表＋コードタブ）→ 解釈**（7 節。独立のライブラリコード節は置かない）。Results の図・表は **`examples/<stem>/<stem>_out/` が正本**で、選別コピーを `docs/examples/assets/<stem>/` に載せます（別経路で再描画しない）。同期は `uv run python tools/sync_example_assets.py`。完全な `*_out/` は gitignore のままローカル再生成用です。実行はリポジトリルートで `uv sync` のあと、`examples/` で `task <stem>:all`（手順は各 README）。

## ギャラリー {#gallery}

### 基本の検定 {#htest}

<div class="grid cards" markdown>

-   __[2 群 RCT の基本検定](htest_licorice.md)__ — `htest_licorice` · 比率の差 / Clopper–Pearson / Wilcoxon / McNemar / Holm

    ---

    甘草うがいと術後咽頭痛（ランダム化比較試験［RCT］、4 時点）

    **データ** — `medicaldata::licorice_gargle`  
    **API** — `binom_test`, `prop_test`, `wilcox_test`, `t_test`, `mcnemar_test`, `p_adjust`, `plot_forest`

    [ドキュメント →](htest_licorice.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/htest_licorice) · [解説 →](../learn/01_descriptive.md)

</div>

### 生存時間 {#survival}

<div class="grid cards" markdown>

-   __[生存曲線と Cox 回帰](surv_colon.md)__ — `surv_colon` · KM / log-rank / Cox

    ---

    補助化学療法 `rx` と再発時間

    **データ** — R `survival::colon`（患者単位）  
    **API** — `plot_survival`（NAR 既定）、`cox_ph`, `proportional_hazards_test`, `write_cox_diagnostic_suite`, `plot_forest`（表一体）、`standardize_cox`（周辺生存曲線・RMST）

    [ドキュメント →](surv_colon.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/surv_colon) · [解説 →](../learn/16_survival.md)

-   __[競合リスク解析](cif_pbc.md)__ — `cif_pbc` · 競合リスク（CIF / Fine–Gray）

    ---

    D-ペニシラミンと死亡の累積発生（移植は競合）

    **データ** — R `survival::pbc`（無作為化例）  
    **API** — `survival_curve(..., kind="aalen_johansen")`, `cumulative_incidence`（Gray 検定）, `fine_gray`, 重み付き `cox_ph`, `fine_gray_regression`（crr）, `plot_forest`

    [ドキュメント →](cif_pbc.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/cif_pbc) · [解説 →](../learn/16_survival.md)

-   __[PH 検定と AFT モデル](aft_rotterdam.md)__ — `aft_rotterdam` · Cox / PH 検定 / AFT

    ---

    ホルモン療法と死亡時間（PH 検定と時間比で見る AFT）

    **データ** — R `survival::rotterdam`  
    **API** — `cox_ph`, `proportional_hazards_test`, `write_cox_diagnostic_suite`, `validate_cox`, `calibrate_cox`, `accelerated_failure`（Weibull）, `plot_forest`（表一体）

    [ドキュメント →](aft_rotterdam.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/aft_rotterdam) · [解説 →](../learn/16_survival.md)

-   __[クラスター頑健 Cox](cox_retinopathy.md)__ — `cox_retinopathy` · クラスター頑健 Cox（Lin–Wei）

    ---

    片眼レーザーと視力喪失時間（患者内クラスター）

    **データ** — R `survival::retinopathy`（眼単位、id クラスター）  
    **API** — `cox_ph(..., cluster=)` / `cluster(id)`、`plot_survival`（NAR）、`proportional_hazards_test`, `write_cox_diagnostic_suite`, `plot_forest`（表一体）、`tableone`

    [ドキュメント →](cox_retinopathy.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/cox_retinopathy) · [解説 →](../learn/15_hierarchical.md)

-   __[変量効果つき Cox（フレイルティ）](frailty_cgd.md)__ — `frailty_cgd` · coxme 型 Cox 混合 / 繰り返しイベント

    ---

    インターフェロン γ と慢性肉芽腫症の重症感染（施設と患者の変量効果）

    **データ** — R `survival::cgd`（counting process 形式）  
    **API** — `cox_mixed`（`(1|center)`、`(1|id)`、2 因子）、`cox_ph`（Andersen–Gill、`cluster(id)`）、`plot_survival`, `plot_forest`

    [ドキュメント →](frailty_cgd.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/frailty_cgd) · [解説 →](../learn/15_hierarchical.md)

</div>

### 回帰と混合モデル {#regression}

<div class="grid cards" markdown>

-   __[分離が起きたロジスティック回帰と Firth 法](firth_strep.md)__ — `firth_strep` · 完全分離 / Firth 罰則付き尤度 / profile CI

    ---

    ストレプトマイシン RCT（MRC 1948）の 6 か月死亡

    **データ** — `medicaldata::strep_tb`  
    **API** — `fit_glm` binomial（比較）、`fit_firth`, `plot_forest`

    [ドキュメント →](firth_strep.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/firth_strep) · [解説 →](../learn/14_likelihood.md#separation)

-   __[多施設 RCT の混合ロジスティック](logit_indo.md)__ — `logit_indo` · 施設 GLMM / MOR / 固定効果比較

    ---

    直腸インドメタシンと PEP（RCT）

    **データ** — `medicaldata::indo_rct`  
    **API** — `fit_mixed` binomial, `median_odds_ratio`, `glmm_random_effects`, `plot_random_effects`, `plot_forest`, `fit_glm` binomial

    [ドキュメント →](logit_indo.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/logit_indo) · [解説 →](../learn/15_hierarchical.md)

-   __[反復測定の線形混合モデル](lmm_pbcseq.md)__ — `lmm_pbcseq` · ガウス LMM / クラスタ SE / GAM

    ---

    病日・治療と対数ビリルビン（反復検査）

    **データ** — R `survival::pbcseq`  
    **API** — `fit_mixed`, `cluster_covariance`, `gam`, `smooth`, `gamm`

    [ドキュメント →](lmm_pbcseq.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/lmm_pbcseq) · [解説 →](../learn/15_hierarchical.md)

-   __[てんかん RCT の計数 GLMM](glmm_epil.md)__ — `glmm_epil` · ポアソン / 負の二項 / ar1 / ゼロ過剰 GLMM

    ---

    progabide と発作回数（59 人 × 4 回）

    **データ** — R `MASS::epil`（Thall & Vail 1990）。GPL。git 非収載  
    **API** — `fit_mixed(family="poisson" / "negative_binomial")`, `ar1(period + 0 | subject)`, `zero_inflation=True`, `glmm_random_effects`, `plot_random_effects`, `median_odds_ratio`, `plot_forest`, `fit_glm`

    [ドキュメント →](glmm_epil.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/glmm_epil) · [解説 →](../learn/15_hierarchical.md)

</div>

### 予測モデル {#prediction}

<div class="grid cards" markdown>

-   __[予測モデルの較正と DCA](pred_support.md)__ — `pred_support` · 二項 GLM / ctree / 較正 / DCA

    ---

    SUPPORT2 の 180 日死亡確率（学習データ / 分割［ホールドアウト］による検証）

    **データ** — hbiostat SUPPORT2（fetch only）  
    **API** — `fit_glm` binomial, `conditional_tree`, `plot_tree`, `roc_curve`, `roc_test`, `plot_roc`, `validate_logistic`, `calibrate_logistic`, `plot_calibration_curve`, `write_probability_artifacts`, `plot_calibration`, `plot_dca`, `binary_perf`, `threshold_tradeoff`, `plot_forest`

    [ドキュメント →](pred_support.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/pred_support) · [解説 →](../learn/09_overfitting.md)

-   __[LASSO の Cox 回帰](lasso_pbc.md)__ — `lasso_pbc` · 罰則付き Cox / 交差検証 / 選択の安定性

    ---

    原発性胆汁性胆管炎（PBC）の死亡予測に使う変数の選択

    **データ** — R `survival::pbc`（試験参加例の完全ケース）  
    **API** — `cv_penalized`（family="cox"）、`cox_ph`, ブートストラップでの選択頻度

    [ドキュメント →](lasso_pbc.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/lasso_pbc) · [解説 →](../learn/11_regularization.md)

</div>

### 因果推定 {#causal}

<div class="grid cards" markdown>

-   __[傾向スコアマッチング](psm_rhc.md)__ — `psm_rhc` · 傾向スコア最近傍マッチ → ロジスティック

    ---

    初日の右心カテーテル（RHC）と 30 日死亡（ATT）

    **データ** — Vanderbilt RHC（Connors JAMA 1996）。利用条件未確認・非再配布  
    **API** — `match_sample`, `balance` / `love_plot`, マッチ後 `fit_glm`, `plot_forest`

    [ドキュメント →](psm_rhc.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/psm_rhc) · [解説 →](../learn/05_propensity-score-matching.md)

-   __[治療の逆確率による重み付け（IPTW）](iptw_nhefs.md)__ — `iptw_nhefs` · 安定化 IPTW（ATE）

    ---

    禁煙と追跡時体重変化

    **データ** — NHEFS（fetch only）  
    **API** — 傾向スコアの `fit_glm`, 安定化重み（スクリプト内で計算。`propensity_weights` もある）, `fit_ols` + `hc_covariance`, `plot_forest`, `impute_chained` + `pool`（多重代入の感度分析）

    [ドキュメント →](iptw_nhefs.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/iptw_nhefs) · [解説 →](../learn/06_iptw.md)

</div>

### 費用対効果 {#cea}

<div class="grid cards" markdown>

-   __[Markov モデルの費用対効果分析](cea_sicksicker.md)__ — `cea_sicksicker` · cohort Markov / ICER / DSA / PSA

    ---

    仮想 Sick-Sicker の SoC・A・B・AB

    **データ** — DARTH 教学パラメータ（Alarid-Escudero et al. MDM 2023 Table 1）。仮想疾患、PHI なし  
    **API** — `simulate_cohort_markov`, `calculate_icers`, `one_way_dsa`, `run_psa`, `ce_plane`, `ceac`, `evpi`

    [ドキュメント →](cea_sicksicker.md) · [コード](https://github.com/mizuy/statract/tree/main/examples/cea_sicksicker)

</div>

## 例の詳細 {#details}

各例の本文は上のカードから開く **docs 単一ページ**（上記 7 節）にあります。サイトを離れずに読めます。実行コードと既存の付随文書は `examples/<stem>/` にあります。

| 解析 | docs ページ | 実行コード |
|----|-------------|------------|
| 2 群 RCT の基本検定 | [htest_licorice](htest_licorice.md) | [examples/htest_licorice/](https://github.com/mizuy/statract/tree/main/examples/htest_licorice) |
| 生存曲線と Cox 回帰 | [surv_colon](surv_colon.md) | [examples/surv_colon/](https://github.com/mizuy/statract/tree/main/examples/surv_colon) |
| 競合リスク解析 | [cif_pbc](cif_pbc.md) | [examples/cif_pbc/](https://github.com/mizuy/statract/tree/main/examples/cif_pbc) |
| PH 検定と AFT モデル | [aft_rotterdam](aft_rotterdam.md) | [examples/aft_rotterdam/](https://github.com/mizuy/statract/tree/main/examples/aft_rotterdam) |
| クラスター頑健 Cox | [cox_retinopathy](cox_retinopathy.md) | [examples/cox_retinopathy/](https://github.com/mizuy/statract/tree/main/examples/cox_retinopathy) |
| 変量効果つき Cox（フレイルティ） | [frailty_cgd](frailty_cgd.md) | [examples/frailty_cgd/](https://github.com/mizuy/statract/tree/main/examples/frailty_cgd) |
| 分離が起きたロジスティック回帰と Firth 法 | [firth_strep](firth_strep.md) | [examples/firth_strep/](https://github.com/mizuy/statract/tree/main/examples/firth_strep) |
| 多施設 RCT の混合ロジスティック | [logit_indo](logit_indo.md) | [examples/logit_indo/](https://github.com/mizuy/statract/tree/main/examples/logit_indo) |
| 反復測定の線形混合モデル | [lmm_pbcseq](lmm_pbcseq.md) | [examples/lmm_pbcseq/](https://github.com/mizuy/statract/tree/main/examples/lmm_pbcseq) |
| てんかん RCT の計数 GLMM | [glmm_epil](glmm_epil.md) | [examples/glmm_epil/](https://github.com/mizuy/statract/tree/main/examples/glmm_epil) |
| 傾向スコアマッチング | [psm_rhc](psm_rhc.md) | [examples/psm_rhc/](https://github.com/mizuy/statract/tree/main/examples/psm_rhc) |
| 治療の逆確率による重み付け（IPTW） | [iptw_nhefs](iptw_nhefs.md) | [examples/iptw_nhefs/](https://github.com/mizuy/statract/tree/main/examples/iptw_nhefs) |
| 予測モデルの較正と DCA | [pred_support](pred_support.md) | [examples/pred_support/](https://github.com/mizuy/statract/tree/main/examples/pred_support) |
| LASSO の Cox 回帰 | [lasso_pbc](lasso_pbc.md) | [examples/lasso_pbc/](https://github.com/mizuy/statract/tree/main/examples/lasso_pbc) |
| Markov モデルの費用対効果分析 | [cea_sicksicker](cea_sicksicker.md) | [examples/cea_sicksicker/](https://github.com/mizuy/statract/tree/main/examples/cea_sicksicker) |

## API から探す {#api-index}

| API | 例 |
|-----|-----|
| Table 1 / flowchart / `write_csv_companion` | 各スタンドアロン例 |
| `t_test` / `wilcox_test` / `mcnemar_test` / `binom_test` / `prop_test` / `p_adjust` | [`htest_licorice`](htest_licorice.md) |
| KM / log-rank / Cox / `plot_survival` | [`surv_colon`](surv_colon.md)（正本）、[`aft_rotterdam`](aft_rotterdam.md)、[`cox_retinopathy`](cox_retinopathy.md) |
| Cox `cluster=` / `cluster(id)`（Lin–Wei sandwich） | [`cox_retinopathy`](cox_retinopathy.md) |
| `cox_mixed`（Cox の変量効果、coxme 型フレイルティ） | [`frailty_cgd`](frailty_cgd.md) |
| Andersen–Gill の繰り返しイベント Cox | [`frailty_cgd`](frailty_cgd.md) |
| Aalen–Johansen / Fine–Gray | [`cif_pbc`](cif_pbc.md) |
| `cumulative_incidence`（cuminc / Gray 検定）/ `fine_gray_regression`（crr） | [`cif_pbc`](cif_pbc.md) |
| `standardize_cox`（stdReg2 の周辺生存曲線・RMST） | [`surv_colon`](surv_colon.md) |
| `validate_cox` / `calibrate_cox`（rms の bootstrap 内部検証） | [`aft_rotterdam`](aft_rotterdam.md) |
| `proportional_hazards_test` | [`aft_rotterdam`](aft_rotterdam.md)、[`surv_colon`](surv_colon.md)、[`cox_retinopathy`](cox_retinopathy.md) |
| `accelerated_failure` | [`aft_rotterdam`](aft_rotterdam.md) |
| `fit_firth`（完全分離、profile CI） | [`firth_strep`](firth_strep.md) |
| 二項 GLMM / MOR / RE plot / `fit_mixed` | [`logit_indo`](logit_indo.md) |
| `plot_forest`（HR / OR / OLS coef） | Cox・Fine–Gray・二項 GLM・IPTW OLS の各例 |
| 較正 / DCA / Brier / `binary_perf` / `threshold_tradeoff` | [`pred_support`](pred_support.md) |
| `cv_penalized` / LASSO Cox / 係数パス | [`lasso_pbc`](lasso_pbc.md) |
| `conditional_tree`（ctree）と GLM の比較 / `plot_tree` | [`pred_support`](pred_support.md) |
| `roc_curve` / `roc_test`（DeLong）/ `plot_roc` | [`pred_support`](pred_support.md) |
| `validate_logistic` / `calibrate_logistic` / `plot_calibration_curve` | [`pred_support`](pred_support.md) |
| `match_sample` nearest | [`psm_rhc`](psm_rhc.md) |
| `match_sample` CEM（バランス感度のみ） | [`iptw_nhefs`](iptw_nhefs.md) |
| `fit_mixed` / `gam` / `cluster_covariance` | [`lmm_pbcseq`](lmm_pbcseq.md) |
| `gamm`（gamm4: 平滑項 + 変量切片） | [`lmm_pbcseq`](lmm_pbcseq.md) |
| 計数 GLMM（ポアソン / 負の二項 / ゼロ過剰）/ `ar1()` | [`glmm_epil`](glmm_epil.md) |
| `impute_chained` / `pool`（MICE + Rubin） | [`iptw_nhefs`](iptw_nhefs.md) |
| `fit_ols` + `hc_covariance` / IPTW の重み（スクリプト内で計算） | [`iptw_nhefs`](iptw_nhefs.md) |
| `simulate_cohort_markov` / `calculate_icers` / DSA / PSA | [`cea_sicksicker`](cea_sicksicker.md) |

## 使わないもの {#out-of-scope}

マッチングは `match_sample`、固定効果の回帰は `fit_glm` です。R の `forest.R` は Python gallery の正本にしない（matplotlib の `plot_forest` / `glmm_forestplot` を使う）。較正 / DCA は [`pred_support`](pred_support.md)（`logit_indo` の効果推定には載せない）。

Quickstart は合成データのままです。公開データでの Python 対 R の壁時計と係数差は [Benchmarks](../models/benchmarks.md)。

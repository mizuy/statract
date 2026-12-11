# 速度と R との差

公開データで **同じ表** を Python（このライブラリ）と R に渡し、壁時計と数値差を測った結果。設計・許容差・データの引用は [benchmark-plan](https://github.com/mizuy/statract/blob/main/dev-notes/benchmark-plan.md)。R 関数の対応は [vs R](vs-r.md)。

## 計測の条件

- 計測日：2026-12-11（全 102 タスク）
- 機械：Apple M4 Max（macOS）。BLAS / OMP スレッドは 1
- Python：statract 0.1.0。ガウス LMM は statract 自前の profiled REML（`fit_mixed` の既定 `engine="pls"`）
- 回数：ウォームアップ 1 回のあと 5 回の中央値（mice は 1 回）
- データ：UCI Adult、Bike Sharing、Vanderbilt SUPPORT2、Harvard Dataverse STAR（file 666716）。実行時に取得し、リポジトリには入れない
- 出典：[`comparison.csv`](benchmarks/comparison.csv)（344 行）。表は `bench/render_tables.py`、図は `bench/plot_charts.py` が作る

R の秒はおおむね 1 ms 刻み。R 側が 0 s と記録されたタスクは比を出さない。

## 速度の倍率

軸は log2(R の壁時計 / Python の壁時計)。0 が等速で、右ほど Python が速い。目盛りは何倍かを示す。タスクごとに、大きい側（濃い青）と 1,000 行側（青緑）の棒を並べた。斜線は、数値比較が許容差の外だったという印。R のタイマーが 0 s のタスク（Wald、尤度比、t 検定、比率の検定、p 値の補正）は載せていない。

![タスクごとの速度の倍率。大きい側と 1,000 行側を並べ、等速を中心に R と Python のどちらが何倍速いかを示す](benchmarks/ratio.png)

## 表の読み方

| 列 | 意味 |
|----|------|
| 手法 | `bench` のタスク |
| n | 切ったあとの行数 |
| Python / R | そのタスクの壁時計 |
| 比 | Python ÷ R。1 未満なら Python が速い |
| vs R | 全チェックの結果。括弧の数は比べた量の数。許容差は [vs-r.md](vs-r.md)。「緩めた許容差」は benchmark-plan で緩めたタスク |

Fine–Gray は SUPPORT2 に作った競合原因（院内死亡と退院後死亡）で `crr` と比べる。

## 大きい側

SUPPORT2 の生存は完全ケース 9,103 行。STAR の変量傾きは生徒単位の別スライス（n=10,000）。

| 手法 | API | n | Python | R | 比 | vs R |
|------|-----|--:|------:|--:|---:|------|
| OLS | `fit_ols` / `lm` | 10000 | 2.34 ms | 4.00 ms | 0.586 | 一致（5） |
| OLS（重み） | `fit_ols(weights=)` / `lm` | 10000 | 2.52 ms | 4.00 ms | 0.631 | 一致（5） |
| GLM 二項 | `fit_glm(binomial)` / `glm` | 10000 | 9.07 ms | 39.00 ms | 0.233 | 一致（3） |
| GLM ガンマ | `fit_glm(gamma)` / `glm` | 10000 | 5.72 ms | 20.00 ms | 0.286 | 一致（2） |
| sandwich HC0–HC5 | `hc_covariance` / `vcovHC` | 10000 | 1.38 ms | 12.00 ms | 0.115 | 一致（6） |
| Wald | `wald_test` / `waldtest` | 10000 | 0.024 ms | 1.000 ms | 0.024 | 一致（2） |
| 尤度比 | `likelihood_ratio_test` / `lrtest` | 10000 | 0.014 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| Breusch–Pagan | `breusch_pagan_test` / `bptest` | 10000 | 1.20 ms | 6.00 ms | 0.199 | 一致（4） |
| RESET | `ramsey_reset_test` / `resettest` | 10000 | 4.46 ms | 11.00 ms | 0.406 | 一致（2） |
| 最近傍 logit | `match_sample` / `matchit` | 10000 | 38.32 ms | 79.00 ms | 0.485 | 一致（2）。16 組は共変量が同じ別の対照（タイの破り方） |
| 最近傍 マハラノビス | `distance="mahalanobis"` | 10000 | 254.4 ms | 2.067 s | 0.123 | tol 外（1/1）。組が一致しない（3247 組中 2397 組が同じ）。LAPACK のビルドに依存 |
| 完全一致 | `method="exact"` | 10000 | 2.05 ms | 2.00 ms | 1.025 | 一致（1） |
| CEM | `method="cem"` | 10000 | 8.60 ms | 13.00 ms | 0.662 | 一致（1） |
| GLM ポアソン | `fit_glm(poisson)` / `glm` | 10000 | 12.54 ms | 83.00 ms | 0.151 | 一致（3） |
| Newey–West | `newey_west_covariance` / `NeweyWest` | 10000 | 5.05 ms | 269.0 ms | 0.019 | 一致（1） |
| Durbin–Watson | `durbin_watson_test` / `dwtest` | 10000 | 7.34 ms | 50.00 ms | 0.147 | 一致（2） |
| Breusch–Godfrey | `breusch_godfrey_test` / `bgtest` | 10000 | 4.72 ms | 30.00 ms | 0.157 | 一致（4） |
| GAM k=8 | `gam` / `mgcv::gam` | 10000 | 4.02 ms | 81.00 ms | 0.050 | 一致（4） |
| GAM k=10 | 同上 | 10000 | 4.08 ms | 109.0 ms | 0.037 | 一致（4） |
| Kaplan–Meier | `survival_curve` / `survfit` | 9103 | 0.640 ms | 3.00 ms | 0.213 | 一致（3） |
| KM（群） | `survival_curve(by=)` | 9103 | 1.73 ms | 2.00 ms | 0.865 | 一致（3） |
| Nelson–Aalen | `kind="nelson_aalen"` | 9103 | 0.620 ms | 3.00 ms | 0.207 | 一致（3） |
| log-rank | `log_rank` / `survdiff` | 9103 | 1.33 ms | 3.00 ms | 0.443 | 一致（6） |
| Cox Efron | `cox_ph` / `coxph` | 9103 | 7.87 ms | 19.00 ms | 0.414 | 一致（3） |
| Cox Breslow | `ties="breslow"` | 9103 | 5.48 ms | 17.00 ms | 0.322 | 一致（3） |
| Cox 層 | `strata=` | 9103 | 8.22 ms | 22.00 ms | 0.374 | 一致（3） |
| AFT Weibull | `accelerated_failure` / `survreg` | 9103 | 8.33 ms | 20.00 ms | 0.417 | 一致（3） |
| AFT lognormal | 同上 | 9103 | 7.99 ms | 19.00 ms | 0.421 | 一致（3） |
| AFT exponential | 同上 | 9103 | 6.23 ms | 19.00 ms | 0.328 | 一致（3） |
| クラスタ 1-way | `cluster_covariance` / `vcovCL` | 10000 | 3.11 ms | 4.00 ms | 0.779 | 一致（1）。緩めた許容差 |
| クラスタ 2-way | 同上 2 列 | 10000 | 9.89 ms | 20.00 ms | 0.494 | 一致（1）。緩めた許容差 |
| LMM 変量切片 REML | `fit_mixed` / `lmer` | 10000 | 9.50 ms | 48.00 ms | 0.198 | 一致（5）。緩めた許容差 |
| LMM ML | `method="ml"` | 10000 | 8.82 ms | 49.00 ms | 0.180 | 一致（5）。緩めた許容差 |
| LMM 変量傾き | `slopes=` | 10000 | 22.74 ms | 107.0 ms | 0.213 | 一致（5）。緩めた許容差 |
| t 検定 | `t_test` / `t.test` | 9103 | 0.328 ms | 0 s | — | 一致（10）。R のタイマーが 0 |
| Wilcoxon 順位和 | `wilcox_test` / `wilcox.test` | 9103 | 21.10 ms | 193.0 ms | 0.109 | 一致（4） |
| 比率の検定 | `prop_test` / `prop.test` | 9103 | 0.055 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| p 値の補正 | `p_adjust` / `p.adjust` | 9103 | 0.004 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| ROC と DeLong | `roc_curve`, `roc_test` / pROC | 9103 | 6.61 ms | 13.00 ms | 0.508 | 一致（5） |
| validate（ロジスティック） | `validate_logistic` / `rms::validate` | 9103 | 96.20 ms | 465.0 ms | 0.207 | 一致（1） |
| calibrate（ロジスティック） | `calibrate_logistic` / `rms::calibrate` | 9103 | 124.9 ms | 490.0 ms | 0.255 | 一致（2） |
| validate（Cox） | `validate_cox` / `rms::validate` | 9103 | 190.0 ms | 379.0 ms | 0.501 | 一致（1） |
| calibrate（Cox） | `calibrate_cox` / `rms::calibrate` | 9103 | 351.5 ms | 1.011 s | 0.348 | 一致（4） |
| Cox 標準化 | `standardize_cox` / `stdReg2` | 9103 | 33.64 ms | 92.00 ms | 0.366 | 一致（2） |
| 累積発生と Gray 検定 | `cumulative_incidence` / `cuminc` | 9103 | 7.29 ms | 4.00 ms | 1.824 | 一致（6） |
| Fine–Gray（crr） | `fine_gray_regression` / `crr` | 9103 | 92.01 ms | 1.573 s | 0.058 | 一致（3） |
| GAMM | `gamm` / `gamm4` | 9103 | 470.5 ms | 6.164 s | 0.076 | 一致（4） |
| GLMM ポアソン | `fit_mixed(poisson)` / `glmmTMB` | 9103 | 206.6 ms | 386.0 ms | 0.535 | 一致（4） |
| GLMM 負の二項 | `fit_mixed(negative_binomial)` / `glmmTMB` | 9103 | 636.1 ms | 4.058 s | 0.157 | 一致（5） |
| 条件付き推論木 | `conditional_tree` / `ctree` | 9103 | 40.05 ms | 40.00 ms | 1.001 | 一致（5） |
| 多重代入と統合 | `impute_chained`, `pool` / `mice` | 9104 | 310.5 ms | 3.843 s | 0.081 | 一致（2） |

許容差の外はマハラノビスの最近傍（10,000 行側）だけ。マハラノビス距離（Rubin 1980; Stuart 2010）は群内プール共分散の（一般化）逆行列で測る。因子は全水準の指標で符号化するので、プールした共分散が特異になる。そのため同点に近い組の順が LAPACK のビルドで変わる。1,000 行側の組は一致した。

Python が R より遅いのは、累積発生（cuminc、比 1.8）、完全一致マッチング（1.03）、条件付き推論木（1.001）。どれも 50 ms 未満。変量傾きの LMM は自前エンジンで比 0.21 になった（以前は lme-python で 5.9）。

## 1,000 行側

同じタスクの小さいスライス。STAR の小さい側は生徒を切った結果 n=1,002 と n=1,001。

| 手法 | n | Python | R | 比 | vs R |
|------|--:|------:|--:|---:|------|
| OLS | 1000 | 1.13 ms | 1.00 ms | 1.131 | 一致（5） |
| OLS（重み） | 1000 | 1.02 ms | 1.000 ms | 1.015 | 一致（5） |
| GLM 二項 | 1000 | 1.69 ms | 4.00 ms | 0.422 | 一致（3） |
| GLM ガンマ | 1000 | 1.65 ms | 2.00 ms | 0.827 | 一致（2） |
| sandwich HC0–HC5 | 1000 | 0.199 ms | 2.00 ms | 0.100 | 一致（6） |
| Wald | 1000 | 0.024 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| 尤度比 | 1000 | 0.015 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| Breusch–Pagan | 1000 | 0.192 ms | 1.000 ms | 0.192 | 一致（4） |
| RESET | 1000 | 0.605 ms | 1.00 ms | 0.605 | 一致（2） |
| 最近傍 logit | 1000 | 7.49 ms | 7.00 ms | 1.070 | 一致（2） |
| 最近傍 マハラノビス | 1000 | 3.82 ms | 26.00 ms | 0.147 | 一致（1）。14 組は共変量が同じ別の対照（タイの破り方） |
| 完全一致 | 1000 | 0.336 ms | 1.000 ms | 0.336 | 一致（1） |
| CEM | 1000 | 1.39 ms | 2.00 ms | 0.697 | 一致（1） |
| GLM ポアソン | 1000 | 2.15 ms | 5.00 ms | 0.430 | 一致（3） |
| Newey–West | 1000 | 0.426 ms | 9.00 ms | 0.047 | 一致（1） |
| Durbin–Watson | 1000 | 0.583 ms | 3.00 ms | 0.194 | 一致（2） |
| Breusch–Godfrey | 1000 | 0.481 ms | 2.00 ms | 0.241 | 一致（4） |
| GAM k=8 | 1000 | 1.64 ms | 7.00 ms | 0.234 | 一致（4） |
| GAM k=10 | 1000 | 2.09 ms | 7.00 ms | 0.298 | 一致（4） |
| Kaplan–Meier | 1000 | 0.255 ms | 1.000 ms | 0.255 | 一致（3） |
| KM（群） | 1000 | 0.404 ms | 1.000 ms | 0.404 | 一致（3） |
| Nelson–Aalen | 1000 | 0.220 ms | 1.000 ms | 0.220 | 一致（3） |
| log-rank | 1000 | 0.900 ms | 1.000 ms | 0.900 | 一致（6） |
| Cox Efron | 1000 | 1.71 ms | 3.00 ms | 0.571 | 一致（3） |
| Cox Breslow | 1000 | 1.48 ms | 2.00 ms | 0.741 | 一致（3） |
| Cox 層 | 1000 | 1.75 ms | 3.00 ms | 0.583 | 一致（3） |
| AFT Weibull | 1000 | 2.00 ms | 2.00 ms | 0.998 | 一致（3） |
| AFT lognormal | 1000 | 2.15 ms | 2.00 ms | 1.075 | 一致（3） |
| AFT exponential | 1000 | 1.75 ms | 3.00 ms | 0.583 | 一致（3） |
| クラスタ 1-way | 1002 | 0.351 ms | 1.00 ms | 0.351 | 一致（1）。緩めた許容差 |
| クラスタ 2-way | 1002 | 0.991 ms | 5.00 ms | 0.198 | 一致（1）。緩めた許容差 |
| LMM 変量切片 REML | 1002 | 3.00 ms | 10.00 ms | 0.300 | 一致（5）。緩めた許容差 |
| LMM ML | 1002 | 2.65 ms | 10.00 ms | 0.265 | 一致（5）。緩めた許容差 |
| LMM 変量傾き | 1001 | 9.47 ms | 17.00 ms | 0.557 | 一致（5）。緩めた許容差 |
| t 検定 | 1000 | 0.088 ms | 0 s | — | 一致（10）。R のタイマーが 0 |
| Wilcoxon 順位和 | 1000 | 5.31 ms | 25.00 ms | 0.212 | 一致（4） |
| 比率の検定 | 1000 | 0.053 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| p 値の補正 | 1000 | 0.004 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| ROC と DeLong | 1000 | 1.55 ms | 2.00 ms | 0.774 | 一致（5） |
| validate（ロジスティック） | 1000 | 17.04 ms | 68.00 ms | 0.251 | 一致（1） |
| calibrate（ロジスティック） | 1000 | 17.42 ms | 53.00 ms | 0.329 | 一致（2） |
| validate（Cox） | 1000 | 23.13 ms | 44.00 ms | 0.526 | 一致（1） |
| calibrate（Cox） | 1000 | 37.65 ms | 135.0 ms | 0.279 | 一致（4） |
| Cox 標準化 | 1000 | 5.45 ms | 11.00 ms | 0.496 | 一致（2） |
| 累積発生と Gray 検定 | 1000 | 1.69 ms | 1.000 ms | 1.689 | 一致（6） |
| Fine–Gray（crr） | 1000 | 11.72 ms | 30.00 ms | 0.391 | 一致（3） |
| GAMM | 1000 | 56.07 ms | 716.0 ms | 0.078 | 一致（4） |
| GLMM ポアソン | 1000 | 49.16 ms | 66.00 ms | 0.745 | 一致（4） |
| GLMM 負の二項 | 1000 | 122.9 ms | 353.0 ms | 0.348 | 一致（5） |
| 条件付き推論木 | 1000 | 5.18 ms | 7.00 ms | 0.740 | 一致（5） |
| 多重代入と統合 | 1000 | 60.27 ms | 512.0 ms | 0.118 | 一致（2） |

1,000 行側で R より遅いのは、cuminc（比 1.7）、OLS（1.13）、AFT 対数正規（1.07）、最近傍 logit（1.07）、重み付き OLS（1.02）。どれも 10 ms 未満。

## 未計測

| 手法 | 理由 |
|------|------|
| `tableone` / `write_tableone_artifacts` | `bench` のタスク表に無い |
| `glmm_gpboost` | experimental extra |
| `plot_survival` など図 | 数値ベンチの対象外 |

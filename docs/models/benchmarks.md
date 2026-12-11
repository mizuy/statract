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
| OLS | `fit_ols` / `lm` | 10000 | 2.75 ms | 4.00 ms | 0.686 | 一致（5） |
| OLS（重み） | `fit_ols(weights=)` / `lm` | 10000 | 2.53 ms | 4.00 ms | 0.632 | 一致（5） |
| GLM 二項 | `fit_glm(binomial)` / `glm` | 10000 | 10.23 ms | 46.00 ms | 0.222 | 一致（3） |
| GLM ガンマ | `fit_glm(gamma)` / `glm` | 10000 | 6.47 ms | 22.00 ms | 0.294 | 一致（2） |
| sandwich HC0–HC5 | `hc_covariance` / `vcovHC` | 10000 | 1.60 ms | 12.00 ms | 0.134 | 一致（6） |
| Wald | `wald_test` / `waldtest` | 10000 | 0.025 ms | 1.000 ms | 0.025 | 一致（2） |
| 尤度比 | `likelihood_ratio_test` / `lrtest` | 10000 | 0.018 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| Breusch–Pagan | `breusch_pagan_test` / `bptest` | 10000 | 1.37 ms | 7.00 ms | 0.195 | 一致（4） |
| RESET | `ramsey_reset_test` / `resettest` | 10000 | 4.96 ms | 13.00 ms | 0.382 | 一致（2） |
| 最近傍 logit | `match_sample` / `matchit` | 10000 | 45.48 ms | 82.00 ms | 0.555 | tol 外（1/2）。smd_age rel 1.610e-02 |
| 最近傍 マハラノビス | `distance="mahalanobis"` | 10000 | 259.5 ms | 2.153 s | 0.121 | tol 外（1/1）。組が一致しない（3247 組中 2397 組が同じ）。LAPACK のビルドに依存 |
| 完全一致 | `method="exact"` | 10000 | 2.49 ms | 2.00 ms | 1.245 | 一致（1） |
| CEM | `method="cem"` | 10000 | 10.16 ms | 13.00 ms | 0.781 | tol 外（1/1）。weights rel 1.842e+12 |
| GLM ポアソン | `fit_glm(poisson)` / `glm` | 10000 | 13.23 ms | 86.00 ms | 0.154 | 一致（3） |
| Newey–West | `newey_west_covariance` / `NeweyWest` | 10000 | 5.08 ms | 281.0 ms | 0.018 | 一致（1） |
| Durbin–Watson | `durbin_watson_test` / `dwtest` | 10000 | 7.70 ms | 55.00 ms | 0.140 | 一致（2） |
| Breusch–Godfrey | `breusch_godfrey_test` / `bgtest` | 10000 | 4.68 ms | 32.00 ms | 0.146 | 一致（4） |
| GAM k=8 | `gam` / `mgcv::gam` | 10000 | 3.39 ms | 81.00 ms | 0.042 | tol 外（1/4）。coef rel 1.830e-06 |
| GAM k=10 | 同上 | 10000 | 3.59 ms | 118.0 ms | 0.030 | 一致（4） |
| Kaplan–Meier | `survival_curve` / `survfit` | 9103 | 0.659 ms | 3.00 ms | 0.220 | 一致（3） |
| KM（群） | `survival_curve(by=)` | 9103 | 1.74 ms | 2.00 ms | 0.868 | 一致（3） |
| Nelson–Aalen | `kind="nelson_aalen"` | 9103 | 0.638 ms | 3.00 ms | 0.213 | 一致（3） |
| log-rank | `log_rank` / `survdiff` | 9103 | 1.74 ms | 4.00 ms | 0.434 | 一致（6） |
| Cox Efron | `cox_ph` / `coxph` | 9103 | 8.01 ms | 19.00 ms | 0.421 | 一致（3） |
| Cox Breslow | `ties="breslow"` | 9103 | 5.67 ms | 17.00 ms | 0.333 | 一致（3） |
| Cox 層 | `strata=` | 9103 | 8.36 ms | 22.00 ms | 0.380 | 一致（3） |
| AFT Weibull | `accelerated_failure` / `survreg` | 9103 | 8.54 ms | 20.00 ms | 0.427 | 一致（3） |
| AFT lognormal | 同上 | 9103 | 7.88 ms | 19.00 ms | 0.415 | 一致（3） |
| AFT exponential | 同上 | 9103 | 6.38 ms | 21.00 ms | 0.304 | 一致（3） |
| クラスタ 1-way | `cluster_covariance` / `vcovCL` | 10000 | 3.22 ms | 4.00 ms | 0.805 | 一致（1）。緩めた許容差 |
| クラスタ 2-way | 同上 2 列 | 10000 | 9.87 ms | 19.00 ms | 0.520 | 一致（1）。緩めた許容差 |
| LMM 変量切片 REML | `fit_mixed` / `lmer` | 10000 | 9.49 ms | 45.00 ms | 0.211 | 一致（5）。緩めた許容差 |
| LMM ML | `method="ml"` | 10000 | 8.74 ms | 45.00 ms | 0.194 | 一致（5）。緩めた許容差 |
| LMM 変量傾き | `slopes=` | 10000 | 22.99 ms | 110.0 ms | 0.209 | 一致（5）。緩めた許容差 |
| t 検定 | `t_test` / `t.test` | 9103 | 0.324 ms | 0 s | — | 一致（10）。R のタイマーが 0 |
| Wilcoxon 順位和 | `wilcox_test` / `wilcox.test` | 9103 | 21.93 ms | 196.0 ms | 0.112 | 一致（4） |
| 比率の検定 | `prop_test` / `prop.test` | 9103 | 0.055 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| p 値の補正 | `p_adjust` / `p.adjust` | 9103 | 0.004 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| ROC と DeLong | `roc_curve`, `roc_test` / pROC | 9103 | 7.19 ms | 13.00 ms | 0.553 | 一致（5） |
| validate（ロジスティック） | `validate_logistic` / `rms::validate` | 9103 | 99.00 ms | 485.0 ms | 0.204 | 一致（1） |
| calibrate（ロジスティック） | `calibrate_logistic` / `rms::calibrate` | 9103 | 128.0 ms | 520.0 ms | 0.246 | 一致（2） |
| validate（Cox） | `validate_cox` / `rms::validate` | 9103 | 198.6 ms | 397.0 ms | 0.500 | 一致（1） |
| calibrate（Cox） | `calibrate_cox` / `rms::calibrate` | 9103 | 360.1 ms | 1.101 s | 0.327 | 一致（4） |
| Cox 標準化 | `standardize_cox` / `stdReg2` | 9103 | 34.35 ms | 95.00 ms | 0.362 | 一致（2） |
| 累積発生と Gray 検定 | `cumulative_incidence` / `cuminc` | 9103 | 7.45 ms | 4.00 ms | 1.862 | 一致（6） |
| Fine–Gray（crr） | `fine_gray_regression` / `crr` | 9103 | 99.57 ms | 1.600 s | 0.062 | 一致（3） |
| GAMM | `gamm` / `gamm4` | 9103 | 475.4 ms | 6.368 s | 0.075 | 一致（4） |
| GLMM ポアソン | `fit_mixed(poisson)` / `glmmTMB` | 9103 | 217.8 ms | 389.0 ms | 0.560 | 一致（4） |
| GLMM 負の二項 | `fit_mixed(negative_binomial)` / `glmmTMB` | 9103 | 670.3 ms | 4.035 s | 0.166 | 一致（5） |
| 条件付き推論木 | `conditional_tree` / `ctree` | 9103 | 40.83 ms | 41.00 ms | 0.996 | 一致（5） |
| 多重代入と統合 | `impute_chained`, `pool` / `mice` | 9104 | 321.9 ms | 3.765 s | 0.086 | 一致（2） |

許容差の外は 4 タスク。主なものはマハラノビスの最近傍（10,000 行側）。マハラノビス距離（Rubin 1980; Stuart 2010）は群内プール共分散の（一般化）逆行列で測る。因子は全水準の指標で符号化するので、プールした共分散が特異になる。そのため同点に近い組の順が LAPACK のビルドで変わる。x86-64 Linux の参照 LAPACK では組が一致し、この macOS では 10,000 行側で一致しない。ほかは最近傍 logit の `smd_age`（相対差 0.02–0.04）、CEM の重み、GAM k=8 の係数（相対差 1.8e-6）。

Python が R より遅いのは、累積発生（cuminc、比 1.9）と完全一致マッチング（比 1.2）。どちらも 10 ms 未満。変量傾きの LMM は自前エンジンで比 0.21 になった（以前は lme-python で 5.9）。

## 1,000 行側

同じタスクの小さいスライス。STAR の小さい側は生徒を切った結果 n=1,002 と n=1,001。

| 手法 | n | Python | R | 比 | vs R |
|------|--:|------:|--:|---:|------|
| OLS | 1000 | 1.27 ms | 1.000 ms | 1.265 | 一致（5） |
| OLS（重み） | 1000 | 1.21 ms | 1.000 ms | 1.210 | 一致（5） |
| GLM 二項 | 1000 | 1.89 ms | 4.00 ms | 0.471 | 一致（3） |
| GLM ガンマ | 1000 | 1.76 ms | 2.00 ms | 0.880 | 一致（2） |
| sandwich HC0–HC5 | 1000 | 0.207 ms | 2.00 ms | 0.103 | 一致（6） |
| Wald | 1000 | 0.030 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| 尤度比 | 1000 | 0.016 ms | 0 s | — | 一致（2）。R のタイマーが 0 |
| Breusch–Pagan | 1000 | 0.201 ms | 1.000 ms | 0.201 | 一致（4） |
| RESET | 1000 | 0.644 ms | 1.00 ms | 0.644 | 一致（2） |
| 最近傍 logit | 1000 | 8.25 ms | 7.00 ms | 1.178 | tol 外（1/2）。smd_age rel 4.456e-02 |
| 最近傍 マハラノビス | 1000 | 4.50 ms | 27.00 ms | 0.167 | 一致（1）。14 組は共変量が同じ別の対照（タイの破り方） |
| 完全一致 | 1000 | 0.389 ms | 1.000 ms | 0.389 | 一致（1） |
| CEM | 1000 | 1.56 ms | 2.00 ms | 0.778 | 一致（1） |
| GLM ポアソン | 1000 | 2.16 ms | 5.00 ms | 0.433 | 一致（3） |
| Newey–West | 1000 | 0.440 ms | 9.00 ms | 0.049 | 一致（1） |
| Durbin–Watson | 1000 | 0.562 ms | 3.00 ms | 0.187 | 一致（2） |
| Breusch–Godfrey | 1000 | 0.510 ms | 2.00 ms | 0.255 | 一致（4） |
| GAM k=8 | 1000 | 1.41 ms | 7.00 ms | 0.201 | 一致（4） |
| GAM k=10 | 1000 | 1.55 ms | 7.00 ms | 0.221 | 一致（4） |
| Kaplan–Meier | 1000 | 0.267 ms | 1.000 ms | 0.267 | 一致（3） |
| KM（群） | 1000 | 0.413 ms | 1.00 ms | 0.413 | 一致（3） |
| Nelson–Aalen | 1000 | 0.225 ms | 1.000 ms | 0.225 | 一致（3） |
| log-rank | 1000 | 0.939 ms | 1.000 ms | 0.939 | 一致（6） |
| Cox Efron | 1000 | 1.75 ms | 3.00 ms | 0.585 | 一致（3） |
| Cox Breslow | 1000 | 1.62 ms | 2.00 ms | 0.808 | 一致（3） |
| Cox 層 | 1000 | 2.00 ms | 4.00 ms | 0.500 | 一致（3） |
| AFT Weibull | 1000 | 2.08 ms | 2.00 ms | 1.038 | 一致（3） |
| AFT lognormal | 1000 | 2.08 ms | 2.00 ms | 1.040 | 一致（3） |
| AFT exponential | 1000 | 1.73 ms | 3.00 ms | 0.577 | 一致（3） |
| クラスタ 1-way | 1002 | 0.355 ms | 1.00 ms | 0.355 | 一致（1）。緩めた許容差 |
| クラスタ 2-way | 1002 | 0.971 ms | 4.00 ms | 0.243 | 一致（1）。緩めた許容差 |
| LMM 変量切片 REML | 1002 | 2.99 ms | 10.00 ms | 0.299 | 一致（5）。緩めた許容差 |
| LMM ML | 1002 | 2.54 ms | 10.00 ms | 0.254 | 一致（5）。緩めた許容差 |
| LMM 変量傾き | 1001 | 9.45 ms | 17.00 ms | 0.556 | 一致（5）。緩めた許容差 |
| t 検定 | 1000 | 0.093 ms | 0 s | — | 一致（10）。R のタイマーが 0 |
| Wilcoxon 順位和 | 1000 | 5.52 ms | 26.00 ms | 0.212 | 一致（4） |
| 比率の検定 | 1000 | 0.068 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| p 値の補正 | 1000 | 0.004 ms | 0 s | — | 一致（5）。R のタイマーが 0 |
| ROC と DeLong | 1000 | 1.59 ms | 2.00 ms | 0.797 | 一致（5） |
| validate（ロジスティック） | 1000 | 17.22 ms | 69.00 ms | 0.250 | 一致（1） |
| calibrate（ロジスティック） | 1000 | 18.46 ms | 54.00 ms | 0.342 | 一致（2） |
| validate（Cox） | 1000 | 26.17 ms | 45.00 ms | 0.582 | 一致（1） |
| calibrate（Cox） | 1000 | 38.91 ms | 139.0 ms | 0.280 | 一致（4） |
| Cox 標準化 | 1000 | 5.57 ms | 11.00 ms | 0.507 | 一致（2） |
| 累積発生と Gray 検定 | 1000 | 1.78 ms | 1.000 ms | 1.784 | 一致（6） |
| Fine–Gray（crr） | 1000 | 12.08 ms | 30.00 ms | 0.403 | 一致（3） |
| GAMM | 1000 | 57.29 ms | 743.0 ms | 0.077 | 一致（4） |
| GLMM ポアソン | 1000 | 51.04 ms | 67.00 ms | 0.762 | 一致（4） |
| GLMM 負の二項 | 1000 | 126.3 ms | 356.0 ms | 0.355 | 一致（5） |
| 条件付き推論木 | 1000 | 6.21 ms | 7.00 ms | 0.887 | 一致（5） |
| 多重代入と統合 | 1000 | 59.75 ms | 489.0 ms | 0.122 | 一致（2） |

1,000 行側で R より遅いのは、cuminc（比 1.8）、OLS（1.3）、重み付き OLS（1.2）、最近傍 logit（1.2）、AFT（1.04）。どれも 10 ms 未満。

## 未計測

| 手法 | 理由 |
|------|------|
| `tableone` / `write_tableone_artifacts` | `bench` のタスク表に無い |
| `glmm_gpboost` | experimental extra |
| `plot_survival` など図 | 数値ベンチの対象外 |

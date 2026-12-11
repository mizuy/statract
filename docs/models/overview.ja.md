# Models

推定です。データは Polars の `DataFrame`、結果の表も Polars です。依存は Python 側の数値ライブラリで、`import statract` は R を起動しません。

## 何ができるか

| 層 | モジュール | R での近いもの |
|----|------------|----------------|
| 設計行列 | `statract.models.design`、`model_matrix` | `model.matrix` の treatment contrast |
| 線形モデル | `statract.models.fit` | `lm` / `glm` |
| リスク比 | `statract.models.risk` | 修正ポアソン（`glm` + `sandwich`）、log-binomial |
| 順序ロジスティック | `statract.models.ordinal` | `MASS::polr`、`ordinal::clm`、Brant 検定 |
| 多項ロジスティック | `statract.models.multinom` | `nnet::multinom` |
| 共分散 | `statract.models.covariance` | sandwich |
| GLM の回帰標準化 | `statract.models.standardize` | `marginaleffects::avg_comparisons`、`stdReg2::standardize_glm` |
| 線形の検定 | `statract.models.linear_tests` | lmtest |
| 基本の検定と区間 | `statract.models.htest` | `t.test`、`wilcox.test`、`mcnemar.test`、`binom.test`、`prop.test`、`p.adjust` |
| 生存時間 | `statract.surv` | survival。RMST の 2 群比較は `survRM2::rmst2` |
| マッチング | `statract.models.matching` | MatchIt |
| 逆確率重み付け | `statract.models.weighting`、`statract.models.weighting_outcome` | WeightIt（`method="glm"`、`glm_weightit`）、cobalt の `bal.tab` と `love.plot` |
| 加法モデル | `statract.models.gam` | mgcv。gaussian / binomial / poisson / gamma、`cr` / `tp` / `cc` / `ps` / `re`、テンソル、`ti`、`by`、重み、offset |
| 条件付き推論木 | `statract.models.tree` | `partykit::ctree`。数値の応答、二次形式、Šidák 調整 |
| 線形・一般化線形混合 | `statract.models.mixed` | `lmer` / `glmer` / `glmmTMB`。ガウスは自前の profiled REML / ML、ガンマは lme-python（lme-rs）、二項・ポアソン・負の二項は自前の Laplace。ゼロ過剰とハードルも |
| 加法混合 | `statract.models.gamm` | `gamm4`。平滑と変量切片を一つの GLMM で |
| 多重代入 | `statract.models.impute` | `mice`（pmm / logreg / polyreg）と `pool` |
| 予測の評価 | `statract.models.binary`、`statract.models.probability` | 較正、Brier、決定曲線、閾値。図は [Figures](../viz/overview.md) |

公開名は `statract` からまとめて import できます。数値の対応は [R パッケージとの対応](vs-r.md)、速度と差の一覧は [Benchmarks](benchmarks.md)、実データの一連の流れは [解析例](../examples/index.md) です。

## 共通の呼び方

- 第 1 引数はデータ。説明変数は列名のリストか、結果を左辺に置いた Wilkinson 式です。
- `fit_ols`、`fit_glm`、`fit_mixed` は `y ~ x * stage`、`y ~ x + (1 | g)` を受けます。`cox_ph`、`accelerated_failure`、`fine_gray` は `Surv(time, status) ~ age + sex`、`conditional_logit` は `y ~ x + strata(set)` を受けます。文法は [Wilkinson 式](formula.md) です。
- カテゴリの最初の水準が参照です。文字列はソート順、`pl.Enum` は定義順です。論理値は `FALSE` / `TRUE` です。ダミー名は `列名 + 水準` で、切片は `(Intercept)` です。交互作用は `:` でつなぎます。
- 欠損がある行は、そのモデルが使う列についてまとめて落とします。
- 係数表 `tidy()` の列は `term`, `estimate`, `std_error`, `statistic`, `p_value`, `conf_low`, `conf_high` です。
- 予測の種類は `kind` です。グループは `by` です。

## Quickstart

```python
import polars as pl
from statract import (
    cox_ph,
    fit_glm,
    fit_ols,
    gam,
    hc_covariance,
    match_sample,
    smooth,
    survival_curve,
)
```

### 線形モデル

```python
frame = pl.DataFrame(
    {
        "y": [1.2, 0.4, 2.1, 1.7, 0.9, 2.4],
        "x": [0.0, 0.2, 0.5, 0.7, 1.0, 1.2],
        "stage": ["I", "II", "I", "III", "II", "I"],
    }
)
fit = fit_ols(frame, "y", ["x", "stage"])
print(fit.tidy())
print(hc_covariance(fit, kind="HC1"))

# 同じモデルを Wilkinson 式でも書けます。* は主効果と交互作用です。
same = fit_ols(frame, "y ~ x * stage")
print(same.tidy())
```

`stage` は文字列なので水準は I, II, III の順になり、参照は I です。係数名は `stageII` と `stageIII` です。式の展開は R の `model.matrix` に合わせています。演算子、切片、対比、`offset()`、変量効果の列名は [Wilkinson 式](formula.md) です。`model_matrix` が設計行列そのものを返します。

二値の結果は `fit_glm(..., family="binomial")` です。`predict(kind="response")` は成功確率、`kind="link"` はロジットです。ポアソンは `family="poisson"`、ガンマは `family="gamma"`（リンクは逆数）です。過分散のある件数は `family="negative_binomial"`（NB2、分散 `mu + mu^2 / theta`、対数リンク）で、`MASS::glm.nb` と同じ手順で `theta` も推定します。推定値は `fit.theta`、その SE は `fit.theta_std_error` です。`offset(log(years))` も使えます。

GLM での回帰標準化は `standardize_glm(frame, "y ~ trt * age + sex", values={"trt": [0, 1]})` です。曝露を各値に置き換えて全員の予測確率を平均します。`.tidy()` が調整リスク、`.tidy(contrast="difference", reference=0)` がリスク差です。`contrast="ratio"` はリスク比、`"odds_ratio"` はオッズ比で、`ci="log"` で対数スケールの区間になります。既定の分散は共変量を固定した delta 法で、`marginaleffects::avg_comparisons` と同じ値です。`vcov="HC3"` や `cluster="site"` で係数の分散をサンドイッチにします。`covariates="sampled"` は共変量のばらつきも含む `stdReg2::standardize_glm` 型のサンドイッチです。`weights=` は GLM の重みで、平均にも使います。ポアソンは `family="poisson"` で、`offset(log(years))` を含められます。

リスク比は `fit_risk_ratio(frame, "event ~ arm + age")` です。既定は修正ポアソン（Zou 2004）で、SE は HC0 のサンドイッチです。施設などのクラスタは `cluster="site"` です。log-binomial は `method="log-binomial"` で、収束しないときは `start=` を渡します。`tidy()` の推定値と区間はリスク比です。

事象が少ない、または分離がある二値の結果は `fit_firth(frame, "event ~ arm + age")` です（`logistf`）。既定の `tidy()` はプロファイル罰則付き尤度の区間と尤度比の p 値です。`fit_glm` の係数のプロファイル尤度区間は `profile_interval(fit)` です（`confint.glm`）。

順序のある結果（重症度など）は `ordinal_regression(frame, "grade ~ age + stage", levels=["none", "mild", "severe"])` です。`polr` と `clm` の比例オッズモデルで、`tidy(exponentiate=True)` が累積オッズ比です。比例オッズの仮定は `brant_test(fit)` で調べます。順序のない 3 水準以上の結果は `multinomial_regression(frame, "subtype ~ age + sex")` です（`nnet::multinom`）。最初の水準が基準で、`tidy(exponentiate=True)` が相対リスク比です。`offset()` は受け付けません（1 本のオフセットは水準間で打ち消し合うため）。両方とも `probabilities()` が水準ごとの予測確率を返します。

### 生存時間

```python
frame = pl.DataFrame(
    {
        "time": [0.4, 1.2, 0.8, 2.0, 1.5],
        "event": [1, 0, 1, 1, 0],
        "arm": [0, 0, 1, 1, 0],
        "x": [0.2, -0.4, 0.1, 0.5, -0.2],
    }
)
curve = survival_curve(frame, "time", "event", by="arm")
print(curve.at([1.0]))
model = cox_ph(frame, "Surv(time, event) ~ x + arm")
print(model.tidy())
# 列名でも同じモデルです。
# cox_ph(frame, "time", "event", ["x", "arm"])
```

患者と検査医のような交差する二元クラスタは `cluster_covariance(fit, ["id_patient", "e_examiner"], data=frame)` です。`sandwich::vcovCL(fit, cluster = ~ id_patient + e_examiner)` と同じ値で、係数が 1 個でも使えます。係数表は `coefficient_test(fit, cov)` です。`cox_ph(cluster=)` は 1 列の Lin–Wei（`coxph` と同じ）で、`cluster_covariance` の 1 列とは `G / (G - 1)` だけ違います。

`survival_curve` の既定は Kaplan–Meier で、信頼区間は log です。Nelson–Aalen は `kind="nelson_aalen"` です。`confidence=` は Nelson–Aalen でも生存推定 `exp(-H)` の変換で、`survfit` と同じです（`"log"` は `H ± z se`、`"log-log"` は `H exp(±z se / H)`）。`curve.quantile(0.5)` は Brookmeyer–Crowley の信頼限界つき中央値で、`quantile.survfit` と同じく各限界は帯が初めて `p` 以下になる時刻（ならなければ NaN）、`S` がちょうど `p` で平らな区間では中央値はその区間の中点です。原因が複数ある Aalen–Johansen 曲線では `cause=` を渡します。`cox_ph` はイベントが 0 なら `ValueError`、Newton–Raphson が収束しなければ警告を出します。Cox の同順位は既定で Efron、`ties="breslow"` も選べます。層は `strata(arm)` か `strata=`、重みは `weights=` です。加速故障時間は `accelerated_failure(frame, "Surv(time, event) ~ x")`、Fine–Gray の展開は `fine_gray(frame, "Surv(time, status) ~ x", cause=1)` です。変量効果（共有 frailty）つきの Cox は `cox_mixed(frame, "Surv(time, status) ~ x + (1 | hospital)")`（`coxme::coxme`）です。交差・入れ子のグループと変量傾きも書けます。frailty の分散は `fit.variance_table()`、施設ごとの BLUP は `fit.random_effects()` です。

生存の関数では、時間・開始時間・状態の NaN も null と同じく欠損として扱い、その行を落とします。Cox の `fit.predict(new, kind=...)` は、`new` のうちモデルが使える行ごとに 1 つの値を返します。共変量が欠損した行は線形予測子と同じく除かれ、`fit.survival_curve(new)` の `time` も同じ行の時間です。オフセット（`offset(...)` か `offset=`）は、その列が `new` にあれば足します。`times=` は各行の追跡時間の代わりに使い、1 つだけ渡すと全行に当てます。

競合リスクの累積発生と Gray 検定は `cumulative_incidence(frame, "time", "status", by="arm")` です（`cmprsk::cuminc`）。`.tests` が原因ごとの検定、`.at([1, 3])` が時点の値です。`crr` と同じ Fine–Gray 回帰は `fine_gray_regression(frame, "Surv(time, status) ~ x + arm", cause=1)` で、SE は打ち切り分布の推定を含むサンドイッチです。`.predict(new)` が共変量ごとの CIF を返します。

連続変数の非線形は、式に `rcs(age, 4)`（`rms::rcs`）、`ns(age, df = 3)`、`bs(age, df = 5)` と書きます。`spline_test(fit, "rcs(age, 4)")` が非線形の検定、`spline_effect(fit, data, "age", at=..., reference=60, exponentiate=True)` が基準値に対する OR や HR の曲線、`plot_spline_effect` がその図です。詳しくは [Wilkinson 式](formula.md#splines) です。

制限付き平均生存時間（RMST）の 2 群比較は `restricted_mean_survival(frame, "time", "event", by="arm", tau=5)` です（`survRM2::rmst2`）。`.arms` が群ごとの RMST と RMTL、`.contrasts` が差、RMST 比、RMTL 比です。

Cox モデルでの回帰標準化は `standardize_cox(frame, "Surv(time, status) ~ ope * age + sex", values={"ope": [0, 1]}, times=[1, 3, 5])` です（`stdReg2::standardize_coxph`）。曝露を各値に置き換えた生存の標本平均で、分散は共変量のばらつきを含むサンドイッチです。`.tidy()` が曲線、`.tidy(contrast="difference", reference=0)` が差です。`measure="rmean"` は 0/1 の曝露での制限付き平均生存時間です。R との違いは [vs R](vs-r.md) の「stdReg2 と違うところ」 にあります。

### マッチング

```python
frame = pl.DataFrame(
    {
        "treat": [1, 1, 1, 0, 0, 0],
        "x1": [0.2, 0.4, 1.0, 0.1, 0.5, 0.8],
        "x2": [1.0, 0.2, -0.4, 0.9, 0.1, -0.2],
    }
)
matched = match_sample(frame, "treat", ["x1", "x2"], method="nearest", distance="logit", order="data")
print(matched.pairs())
print(matched.balance())  # 行は distance と各共変量
```

距離は `logit` のほか `probit`、`mahalanobis`、`euclidean`、`scaled_euclidean`、`robust_mahalanobis` です。完全一致は `method="exact"`、粗化完全一致は `method="cem"` です。

### 逆確率重み付け

`propensity_weights` は二値の処置の IPTW です（`WeightIt::weightit(method = "glm")`）。傾向スコアは `fit_glm` のロジスティック回帰です。`estimand` は `ATE`、`ATT`、`ATC`、`ATO` です。

```python
from statract import cox_ph, propensity_weights, weighted_glm

ipw = propensity_weights(frame, "treat ~ age + sex + stage", estimand="ATE", stabilize=True, trim=0.99)
print(ipw.balance(threshold=0.1))  # cobalt::bal.tab と同じ行と列
print(ipw.effective_sample_size())  # Kish の有効標本サイズ
ipw.love_plot("love.png")  # cobalt::love.plot
```

- 重み: ATE は処置群 `1/e`、対照群 `1/(1-e)`。ATT は処置群 1、対照群 `e/(1-e)`。ATC は処置群 `(1-e)/e`、対照群 1。ATO は処置群 `1-e`、対照群 `e`。
- `stabilize=True` は自分の群の割合を掛けます。WeightIt と同じく ATE だけです。
- `trim` は `WeightIt::trim` です。1 未満は分位点で、上側だけを切ります。1 以上の整数は切る個数です。`trim_lower=True` で下側も切ります。ATT は処置群、ATC は対照群の重みを動かしません。`(low, high)` は固定の上下限で、これは WeightIt にありません。
- `balance()` の差は SMD です。分母は重み付け前の pooled SD `sqrt((s1² + s0²) / 2)` で、推定対象によらず、重み付け前と後で同じ値です。2 値も分散 `p(1-p)` で標準化します。cobalt の既定（2 値は割合の差、ATT は処置群の SD など）は `binary="raw"` と `sd_denominator=` で再現できます（[実装メモ](../api/models/weighting.md#smd)）。3 水準以上の因子は全水準を出します。マッチングの `matched.balance()` も同じ定義です。
- 任意の重み（マッチングの重みなど）の表は `balance_table(frame, "treat ~ ...", weights="w")` です。

アウトカムのモデルは `weighted_glm`（`WeightIt::glm_weightit`）と `effect()` です。既定の `vcov="asympt"` は傾向スコアの推定を分散に含めます（M 推定）。`"HC0"` は重みを既知とみなし、ATE では保守的です。`"bootstrap"` は毎回傾向スコアを推定し直します。切り詰めた重みでは `"asympt"` を使えません。詳しくは [weighting の API](../api/models/weighting.md) です。

```python
ipw = propensity_weights(frame, "treat ~ age + sex + stage", estimand="ATE")
ipw.effect("death", measure=["difference", "ratio"])  # 重み付きの群平均と差、比
fit = weighted_glm(ipw, "death ~ treat + age", family="binomial", cluster="site")
fit.tidy()
frame = ipw.frame()  # ps と weights の列。式で落ちた行は null
cox = cox_ph(frame, "Surv(time, status) ~ treat", weights="weights")  # 整数でない重みは頑健分散
```

`sampling_weights=` は WeightIt の `s.weights` です。傾向スコアのモデルと表に入ります。`weights` 列には入りません。`weighted_glm` と `effect()` は積を使います。`cox_ph` には積を渡します。

### 加法モデル {#additive-models}

```python
frame = pl.DataFrame(
    {
        "x": [0.0, 0.25, 0.5, 0.75, 1.0],
        "y": [0.1, 0.8, 0.2, -0.4, 0.0],
    }
)
# k は一意な x の個数以下にする
fitted = gam(frame, "y", [smooth("x", k=4)])
print(fitted.smooth_table())
print(fitted.predict())
```

この版が合わせるのは、ガウス分布、`basis="cr"`、`method="reml"`、平滑 1 本です。

`smooth("x", by="arm")` で `by` が String、Categorical、Enum、Boolean の列なら、水準ごとに中心化した平滑を 1 本ずつ当てます。3 行未満の水準には平滑を置かず、警告を出します。整数を含む数値の `by` 列は、係数が変わる項 `z * f(x)` になります。mgcv と同じく中心化しないので、`z` を `predictors` にも入れないでください（入れた場合は識別のため平滑を中心化します）。整数コードを因子として使うときは String に変換してください。`gamma=` は GCV スコアの edf に掛かり、`method="gcv"` でだけ使います。REML と ML で 1 以外を渡すとエラーです。新しいデータの `predict` は、因子の値が null の行で NaN を返し、当てはめに無かった水準ではエラーにします。

`fitted.glance()` は逸脱度、帰無逸脱度、説明率、調整済み R² を返します。`summary.gam` の `dev.expl` と `r.sq` に当たります。`compare_gams(small, large)` は `anova(m1, m2)` と同じく入れ子のモデルを比べます。逸脱度の変化、edf の変化（`df`）、カイ二乗検定（二項、ポアソン）または F 検定（ガウス、ガンマ）です。p 値は平滑化パラメータを既知として扱います。mgcv はその不確実性で補正した edf を使うので、`df` も p 値も mgcv のほうが大きくなります。

`fitted.smooth_table()` は、`summary.gam` の `s.table` と同じく、各平滑が 0 であるかを検定します（Wood 2013）。`ref_df`、`statistic`（二項とポアソンはカイ二乗、ガウスとガンマは F）、`p_value` です。`ref_df` と統計量は mgcv と一致します。p 値は論文の帰無分布にもとづき、mgcv より少し小さくなります。`glance()` は、平滑化パラメータの不確実性で補正した edf（`edf2`、Wood, Pya & Säfken 2016）と、`logLik()` と `AIC()` に当たる `log_likelihood`、`df`、`aic` も返します。`compare_gams` もこの AIC を出すので、平滑の違うモデルをこれで比べられます。

平滑と変量切片を一つのモデルにするときは `gamm` です。`gamm4(y ~ s(pre_size_mm), random = ~(1 | examiner), family = binomial)` に当たります。

```python
from statract import gamm, median_odds_ratio, smooth

fit = gamm(frame, "y", [smooth("pre_size_mm", basis="tp")], random="(1 | examiner)", family="binomial")
print(fit.tidy(), fit.smooth_table())
print(median_odds_ratio(fit.variance_table()["variance"][0]))
print(fit.partial_effect("pre_size_mm", [10, 20, 30]))
eta, se = fit.predict(frame, se=True)  # 人口平均。変量効果は 0
```

`fit.variance_table()` は各分散の `std_error`、`conf_low`、`conf_high` も返します。既定の区間は Laplace の Hessian から作る log SD の Wald 区間です。`variance_table(method="profile")` は `confint(g$mer, method = "profile")` と同じ profile 区間を返します。SD を固定して当てはめ直すので数秒かかりますが、分散が 0 に近いときはこちらを使います。MOR の区間は、両端をそれぞれ `median_odds_ratio` に渡します。`gamm(..., random=None)` は同じ Laplace 尤度で平滑だけを当てはめます。`compare_gamms(なし, 検査医あり)` が `anova(g0$mer, g1$mer)` と同じ尤度比検定、AIC、BIC を返します。分散 1 つを足す検定は境界 0 での検定なので、`p_value_boundary` は p 値を半分にした値です。

平滑を固定の零空間と iid の変量効果に分け（`mgcv::smooth2random`）、ほかの変量効果と一緒に Laplace の最尤で解きます。`gam(..., smooth("examiner", basis="re"))` は mgcv の `bs = "re"`（REML）と一致しますが、これは gamm4 とは別の近似で、合成データでは MOR が 1.8% ずれました。混合モデル形は基底の座標に依存するので、thin plate は mgcv と同じ座標（共変量の中心化、固有値で割った基底、列の二乗平均を 1）で作ります。基底は `tp`（一意な値 2000 個まで）と `cr`、分布は binomial と poisson です。

### 線形混合モデル

`fit_mixed` は変量切片（と数値の変量傾き）の混合モデルの公開入口です。ガウスは `lmer(y ~ x + (1 | g))` に相当し、`lmer` と同じく罰則付き最小二乗の profiled REML / ML で推定します（`engine="pls"`。`engine="lme"` で lme-python）。ガンマは `family=` で `glmer` 相当です。lme-python は `fit_mixed` を呼んだときに読みます。

二項（logit リンク）、ポアソン、負の二項（`family="negative_binomial"`、分散 `mu + mu^2 / theta`）は自前の Laplace 近似で推定します（`engine="laplace"`、既定）。`glmmTMB(..., family=binomial / poisson / nbinom2)` と `glmer(..., nAGQ=)` に合わせています。二項の probit などは lme-python に回ります。率のモデルは `y ~ arm + offset(log(years)) + (1 | site)`、列で書くときは `offset="log_years"` です。変量切片 1 本なら `n_agq=9` などで適応的 Gauss–Hermite 求積になります。固定効果の分散は、全パラメータの Hessian の逆行列から取ります（glmmTMB と同じ）。負の二項の `theta` は `fit.theta` です。

交差する変量切片は `y ~ x + (1 | id_patient) + (1 | e_examiner)` です。検査医ごとの年次変動は `ar1(year + 0 | e_examiner)` で、分散 `sigma^2 rho^|i - j|` の AR(1) になります（glmmTMB と同じ書き方）。複数の項では条件付きモードを疎な Newton 法でまとめて解き、一番大きい項（患者など）を消去してから残りを密に分解します。`fit.variance_table()` は項ごとの分散と ar1 の `rho`、`fit.random_effects()` は `group`、`level`、`term`、`blup` の縦長の表です。`fit.group_covariance` は最初の項の分散です。

ゼロ過剰は `zero_inflation=True`（ゼロの確率が定数）か `zero_inflation=["z"]`（列の logit モデル）です。`glmmTMB(..., ziformula = ~z)` に当たります。`hurdle=True` にするとハードル（ゼロかどうかを logit、正の値を切断ポアソンか切断負の二項）になり、`family=truncated_poisson` / `truncated_nbinom2` と `ziformula` の組に当たります。ゼロ部分の係数は `fit.zero_table()` です。`predict()` はゼロ部分を込めた応答の平均を返します。ゼロ部分は固定効果だけで、変量効果は付けられません。

```python
from statract import fit_mixed

frame = pl.DataFrame(
    {
        "y": [1.2, 1.5, 0.9, 1.1, 2.4, 2.1, 2.8, 2.0, 0.3, 0.6, 0.1, 0.8],
        "x": [0.1, 0.4, 0.2, 0.5, 0.2, 0.6, 0.3, 0.7, 0.1, 0.5, 0.2, 0.4],
        "g": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    }
)
mixed = fit_mixed(frame, "y ~ x + (1 | g)")
print(mixed.tidy())
print(mixed.variance_table())
logit = fit_mixed(frame.with_columns((pl.col("y") > 1).cast(pl.Int8).alias("z")), "z ~ x + (1 | g)", family="binomial")
print(logit.tidy(exponentiate=True))

counts = frame.with_columns((pl.col("y") * 3).round().cast(pl.Int64).alias("n"), pl.lit(2.0).alias("years"))
rate = fit_mixed(counts, "n ~ x + offset(log(years)) + (1 | g)", family="negative_binomial")
print(rate.tidy(exponentiate=True), rate.theta)
```

列で書くときは `fit_mixed(frame, "y", ["x"], groups="g")` です。変量傾きは `y ~ x + (1 + x | g)`、または `slopes=["x"]` です。`x` は固定効果にも入ります。ガウスを最尤にするときは `method="ml"`（既定は `"reml"`）です。`(x || g)` の無相関な傾きは受け付けません。`glmm_gpboost` は optional extra の実験実装で、GLMM の本体ではありません。glmmTMB の分散モデル、`nbinom1`、ゼロ部分の変量効果は対象外です。

### 多重代入 {#multiple-imputation}

`impute_chained` は連鎖方程式（MICE）で欠損を `m` 回埋めます。既定の方法は `mice` と同じで、数値は予測平均マッチング（`pmm`、ドナー 5）、2 水準は Bayes ロジスティック（`logreg`）、3 水準以上は多項ロジスティック（`polyreg`）です。各列を他の全列から `n_iter` 回まわして埋めます。論理値と `pl.Enum` は型を保ちます。`pool` は各データで当てたモデルを Rubin のルールでまとめ、自由度は Barnard–Rubin です。分散のあるパラメータはすべてまとめます。順序回帰では係数の後に閾値（項 `a|b`）、多項ロジスティックでは水準と項ごとに 1 行（`level:term`）です。`mice::pool` と `summary(pool(...), conf.int = TRUE)` に合わせています。

```python
from statract import fit_ols, impute_chained

mi = impute_chained(frame_with_nulls, m=20, n_iter=10, seed=1)
table = mi.pool(lambda d: fit_ols(d, "y ~ x1 + x2 + g"))
print(table.select("term", "estimate", "std_error", "df", "fmi", "conf_low", "conf_high"))
```

`pool` は `names`、`coefficients`、`covariance` を持つどのモデルでも使えます（`fit_glm`、`cox_ph`、`fit_mixed` など）。完全データの自由度 `dfcom` は、線形モデルと GLM が残差自由度、Cox がイベント数 − 係数の数、それ以外が n − 係数の数です（`mice` と同じ）。乱数生成器が R と違うので、埋めた値は `mice` と分布として同じで、桁までは一致しません。

### 既存の関数

`cumulative_survival_ci`、`log_rank_pvalue`、`plot_survival`、`tableone` はそのまま使えます。`sm_summary2df` は削除しました（置き換え先は `Fit.tidy`）。マッチングは `match_sample`、逆確率重み付けは `propensity_weights`、係数表は `fit_glm` / `Fit.tidy` です。

## 次に読む

- [Wilkinson 式](formula.md) — 式の文法
- [解析例ギャラリー](../examples/index.md) — Table 1 → モデル → 図の一連の流れ。リポジトリ側の目次は [`examples/`](https://github.com/mizuy/statract/tree/main/examples)
- [R パッケージとの対応](vs-r.md)、[Benchmarks](benchmarks.md)

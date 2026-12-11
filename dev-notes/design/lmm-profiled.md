# 線形混合モデルの profiled (RE)ML（グループ 1 つ）

## 1. 目的

ガウスの線形混合モデル（linear mixed model, LMM）を、グループ変数 1 つ（変量切片と数値の変量傾き、相関あり）で当てはめる。比べる相手は R の `lme4::lmer`（REML と ML）。lme4 は GPL なのでコードは読まない。下の論文の式から書き、R は出力の照合にだけ使う。
実装は `src/statract/models/_lmm_pls.py`（`fit_lmm_pls`）。`fit_mixed(..., family="gaussian")` の既定エンジン `engine="pls"` がこれを呼ぶ。`engine="lme"` で以前の lme-python も使える。

## 2. 出典

- Bates, D., Mächler, M., Bolker, B. & Walker, S. (2015). Fitting linear mixed-effects models using lme4. *J Stat Softw* 67(1):1–48. 3 節（penalized least squares と、deviance・REML 基準の profiling）。
- Harville, D. A. (1977). Maximum likelihood approaches to variance component estimation and to related problems. *JASA* 72(358):320–338（REML の勾配、P 行列）。
- Searle, S. R., Casella, G. & McCulloch, C. E. (1992). *Variance Components*. Wiley.

## 3. モデルと式

$y = X\beta + Zb + \varepsilon$、$b \sim N(0, \sigma^2 \Lambda_\theta\Lambda_\theta^\top)$、$\varepsilon \sim N(0, \sigma^2 I)$。グループ 1 つ、変量効果 $q$ 個なら $\Lambda_\theta = I_G \otimes T$。$T$ は $q \times q$ の下三角で、その要素が $\theta$。対角は 0 以上。

グループ $g$ の行を $X_g, Z_g, y_g$ とし、

$$ L_g L_g^\top = T^\top Z_g^\top Z_g T + I_q $$

（$q\times q$ の Cholesky）。$Z^\top Z$ がブロック対角なので、論文の疎な Cholesky 因子 $L_\theta$ はこの $L_g$ を並べたもの。

$$ R_{ZX,g} = L_g^{-1} T^\top Z_g^\top X_g,\quad c_{u,g} = L_g^{-1} T^\top Z_g^\top y_g $$
$$ R_X R_X^\top = X^\top X - \sum_g R_{ZX,g}^\top R_{ZX,g},\quad c_\beta = X^\top y - \sum_g R_{ZX,g}^\top c_{u,g} $$
$$ \hat\beta = (R_X R_X^\top)^{-1} c_\beta,\quad r^2 = y^\top y - \sum_g \|c_{u,g}\|^2 - \|R_X^{-1} c_\beta\|^2 $$

$r^2$ は penalized な残差平方和。profiled deviance（論文 3 節）:

$$ d_{ML}(\theta) = \log|L_\theta|^2 + n\left[1 + \log\frac{2\pi r^2}{n}\right] $$
$$ d_{REML}(\theta) = \log|L_\theta|^2 + \log|R_X|^2 + (n-p)\left[1 + \log\frac{2\pi r^2}{n-p}\right] $$

$\log|L_\theta|^2 = 2\sum_g \sum_j \log (L_g)_{jj}$。必要な量はグループごとの $Z_g^\top Z_g$、$Z_g^\top X_g$、$Z_g^\top y_g$ と $X^\top X$、$X^\top y$、$y^\top y$ だけ。最初に一度作れば、1 回の評価は $O(G q^2 p)$ で行を見ない。

最適の $\theta$ で $\sigma^2 = r^2/(n-p)$（REML）、$r^2/n$（ML）。$\mathrm{Var}(\hat\beta) = \sigma^2 (R_X R_X^\top)^{-1}$。グループの共分散は $\sigma^2 T T^\top$。BLUP は $L_g^\top u_g = c_{u,g} - R_{ZX,g}\hat\beta$ を解いて $b_g = T u_g$。対数尤度は $-d/2$（REML なら REML 基準）で、`logLik(lmer)` と同じ量。

## 4. 勾配

$\tilde V = I + Z\Sigma Z^\top$（$\Sigma = TT^\top$）、$P = \tilde V^{-1} - \tilde V^{-1}X(X^\top\tilde V^{-1}X)^{-1}X^\top\tilde V^{-1}$ とすると $r^2 = y^\top P y$、$\log|L_\theta|^2 = \log|\tilde V|$、$\log|R_X|^2 = \log|X^\top\tilde V^{-1}X|$。Harville (1977) の微分から

$$ \frac{\partial d_{REML}}{\partial \Sigma} = \sum_g Z_g^\top P_{gg} Z_g - \frac{n-p}{r^2}\sum_g (Z_g^\top P y)(Z_g^\top P y)^\top =: M $$

ML は $P_{gg}$ を $\tilde V_g^{-1}$、$n-p$ を $n$ に替える。$\partial d/\partial T = 2MT$ の下三角が $\theta$ の勾配。Woodbury で $\tilde V_g^{-1} = I - Z_g T (L_gL_g^\top)^{-1} T^\top Z_g^\top$ なので、$W_g = L_g^{-1}T^\top Z_g^\top Z_g$ を足すだけで

$$ Z_g^\top\tilde V_g^{-1}Z_g = Z_g^\top Z_g - W_g^\top W_g,\quad Z_g^\top\tilde V_g^{-1}X_g = Z_g^\top X_g - W_g^\top R_{ZX,g},\quad Z_g^\top\tilde V_g^{-1}y_g = Z_g^\top y_g - W_g^\top c_{u,g} $$

$Z_g^\top P_{gg} Z_g = Z_g^\top\tilde V_g^{-1}Z_g - (Z_g^\top\tilde V_g^{-1}X_g) C (X_g^\top\tilde V_g^{-1}Z_g)$、$C = (R_XR_X^\top)^{-1}$。$Z_g^\top P y = Z_g^\top\tilde V_g^{-1}y_g - Z_g^\top\tilde V_g^{-1}X_g\hat\beta$。テストで中心差分と比べている（`tests/models/test_lmm_pls.py`）。

## 5. 最適化

- L-BFGS-B に deviance と上の勾配を渡す。初期値は $T = I$（論文と同じ）。`ftol=1e-10`、`gtol=1e-6`。これより厳しくしても $\theta$ は動かず、直線探索が増えるだけだった。
- $d$ は $T$ の各対角要素について偶関数なので、ちょうど 0 では勾配も 0。大きな一歩で 0 に着くと停留点に見える（R oracle の境界例で起きた）。そこで対角の下限を `1e-5` にし、最後に下限に残った要素を 0 にして deviance が悪くならなければ 0 を採る。分散 0 の境界解（`isSingular`）はこれで 0 になる。
- 数値の安定: 先に OLS の残差を $y$ にする。$\beta$ は OLS の係数だけずれるので最後に足し戻す。$y^\top y$ が $r^2$ より桁違いに大きいときの打ち消しを避ける。

## 6. 範囲

- グループ変数 1 つ、相関ありの変量効果（`(1 | g)`、`(1 + x | g)`、`(0 + x | g)`）。交差や入れ子、`||` は `fit_mixed` がもともと受けない（ガウスでは）。
- 重み、offset はない（`fit_mixed` のガウスはもともとない）。
- 固定効果の計画行列がランク落ちなら `ValueError`（lmer は列を落とす）。

## 7. 照合

- `tests/r_oracle/test_edge_cases.py`（`lmer`、1 行のグループと分散 0 の境界、REML と ML）。係数 rtol 1e-5、logLik rtol 1e-7。
- STAR の公開スライス（ベンチ `lmm-ri`、`lmm-ml`、`lmm-rs`）。クラウドで lmer との最大相対差は係数 8.2e-5（変量傾き 10,000 行。lme-python は 1.2e-3）、logLik の差 7.9e-7 で R 以上。
- `tests/models/test_lmm_pls.py`: lme-python と同じ解（対数尤度は lme-python 以上）、勾配。

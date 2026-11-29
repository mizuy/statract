# 第 11 章　JAX と statract.calib での実装

**この章で学ぶこと**：例の尤度を JAX で書き、勾配と標準誤差を自動で出す手順。statract.calib の部品（率の行列、検査の行列、前向きアルゴリズム、最尤推定）で同じ尤度を組み立てる方法。パラメータが増えたときの効果。

**数学の補足**：[数学補遺](math.md#m2) の M.2（連鎖律と自動微分）。

## 11.1 方針

尤度を**一度だけ**書き、それを最尤推定（勾配法）、標準誤差（ヘッセ行列）、ベイズ（NUTS）のすべてに使う。そのためには、尤度を自動微分できる道具で書く。ここでは **JAX** を使う。numpy とほぼ同じ書き方ができ、`jax.grad` で勾配が出る。

その上に、この本の例のような「見えない状態と、見逃す検査」のモデルのための部品をまとめたのが **statract.calib** だ。

| 部品 | すること | 本の章 |
|---|---|---|
| `generator`、`transition` | 率の行列 $Q$ と、遷移確率行列 $P(t) = e^{Qt}$ | 第 2 章 |
| `exam_matrices` | 検査の行列（どの状態で、どの所見が、どの確率で出るか。見つけたら切除） | 第 6 章 |
| `forward_loglik` | 前向きアルゴリズムで、1 人ずつの検査の系列の対数尤度 | 第 10 章 |
| `fit_mle` | 最尤推定。勾配とヘッセ行列は自動微分 | 第 7〜8 章 |
| `fit_nuts` | ベイズ（NUTS） | 第 12 章 |

インストールは `pip install "statract[calib]"`（JAX と NumPyro が入る）。

## 11.2 numpy でも JAX でも動く尤度

例の尤度（`examples/theory_sim/model.py`）は、`exp` と `log` の出どころを引数 `xp` で切り替えられるように書いてある。

```python
def probs(lam, d, y1, g, mu=0.01, xp=np):
    pi = prev60(lam, mu, xp)                          # 60 歳で病変を持つ割合（第 6 章）
    pr1 = d * pi                                      # 1 回目で見つかる確率
    r = (1 - y1) * pi * (1 - d) / (1 - pi * d)        # 2 回目の直前に残っている確率
    les = (1 - r) * p01(lam, mu, g, xp) + r * p11(mu, g, xp)   # g 年後に病変
    can = 1 - (1 - r) * (p00(lam, g, xp) + p01(lam, mu, g, xp)) - r * p11(mu, g, xp)  # がん
    return pr1, d * les, can

def loglik_i(lam, d, y1, y2, g, xp=np):
    pr1, f2, can = probs(lam, d, y1, g, xp=xp)
    l1 = y1 * xp.log(pr1) + (1 - y1) * xp.log(1 - pr1)
    e1, e2 = (y2 == 1) * 1.0, (y2 == 2) * 1.0
    return l1 + e1 * xp.log(f2) + e2 * xp.log(can) + (1 - e1 - e2) * xp.log(1 - f2 - can)
```

`p00`、`p01`、`p11` は第 6 章の遷移確率の式で、中身は `xp.exp` だけでできている。

`xp=np` なら普通の数値計算、`xp=jax.numpy` なら JAX の計算になり、自動微分できる。

## 11.3 勾配をつくり、コンパイルする

```python
import jax, jax.numpy as jnp
import statract.calib                            # JAX を 64 ビットの精度にする（これを忘れると桁が足りない）

def nll(theta):                                  # theta = (log λ, logit d)
    lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
    return -loglik_i(lam, d, y1, y2, g, xp=jnp).sum()

fg = jax.jit(jax.value_and_grad(nll))            # NLL と勾配を一度に返す関数。jit でコンパイル
```

`jax.grad`（ここでは値も一緒に返す `jax.value_and_grad`）が自動微分だ。計算の手順（グラフ）を記録し、逆向きにたどって勾配を出す。`jax.jit` は、それを速く動く機械語にする。

JAX は標準では 32 ビットの小数で計算する。3,000 人分の対数尤度を足すと、32 ビットでは小数点以下 2 桁ほどしか合わない。`import statract.calib` で 64 ビットに切り替わる。

![計算グラフと逆向きの微分](../../examples/assets/theory_sim/ch11_graph.png)

図は、1 回目の検査だけの NLL の計算グラフ。前向きに値を計算したあと、右端から左へ、矢印ごとの「局所の微分」を掛けながらたどる。たとえば

$$
\frac{\partial\,\text{NLL}}{\partial \theta_0}
= \frac{\partial\,\text{NLL}}{\partial \ell}\cdot
\frac{\partial \ell}{\partial p_1}\cdot
\frac{\partial p_1}{\partial \pi}\cdot
\frac{\partial \pi}{\partial \lambda}\cdot
\frac{\partial \lambda}{\partial \theta_0}.
$$

途中の積 $\partial\,\text{NLL}/\partial p_1$ は、$\theta_0$ にも $\theta_1$ にも共通だ。逆向きにたどると、この共通部分を 1 回計算するだけで、全部のパラメータの勾配が出る。これが「パラメータが何個でも 2〜4 回分の手間」の理由だ。

## 11.4 最適化と標準誤差：fit_mle

statract.calib の `fit_mle` に NLL の関数を渡すと、勾配付きの L-BFGS-B で最小化し、谷底でのヘッセ行列から標準誤差を出す。

```python
from statract.calib import fit_mle
r = fit_mle(nll, start, names=["log_lam", "logit_d"])
r.x, r.se          # 推定値と標準誤差（log λ、logit d のスケール）
r.hessian, r.cov   # ヘッセ行列と、その逆行列（分散共分散行列、第 8 章）
r.table()          # 推定値、SE、95% 区間の表
```

中でしていることは、次の 2 つだけだ。

1. `scipy.optimize.minimize(..., jac=True, method="L-BFGS-B")` に、`jax.value_and_grad` で作った「NLL と勾配を返す関数」を渡す。
2. 谷底で `jax.hessian` を使い、2 階微分の行列を自動微分で正確に出す。逆行列が分散共分散行列（第 8 章、[A9](../math/A9_fisher-information.md#multi)）。

## 11.5 閉じた式なしで組み立てる：前向きアルゴリズム

11.2 の尤度は、第 6 章で導いた閉じた式を使っている。状態が 3 つ、検査が 2 回だから式が書けた。状態や検査が増えると、式を導くのはすぐに大変になる。

そこで、第 2 章の率の行列と、第 10 章の前向きアルゴリズムで組み立てる。statract.calib ではこう書く。

```python
from statract.calib import exam_matrices, forward_loglik, generator, transition, unique_times

EDGES = [(0, 1), (1, 2)]                          # 正常 → 病変（λ）、病変 → がん（μ）
y = jnp.asarray(np.stack([y1, y2], axis=1))       # 人 × 検査（0 なし、1 病変を発見、2 がん）
gaps, idx = unique_times(np.stack([np.zeros_like(g), g], axis=1))   # 各検査の前の間隔（1 回目は 0 年）

def nll_forward(theta):
    lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
    Q = generator(3, EDGES, jnp.stack([lam, jnp.asarray(0.01)]))     # 率の行列（第 2 章）
    p60 = transition(Q, 10.0)[0].at[2].set(0.0)   # 50 歳の正常から 10 年。がんの人は検査を受けない
    P = transition(Q, gaps)[idx]                  # 人ごと、検査ごとの遷移確率行列
    em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})  # 病変は d で見つかり切除、がんは必ず分かる
    return -forward_loglik(p60, P, em, y, reset=rs).sum()
```

- `generator` は、矢印（`EDGES`）と率から $Q$ を作る。
- `transition` は $e^{Qt}$ を計算する。間隔が 1〜5 年の 5 種類しかないので、`unique_times` で同じ間隔をまとめ、5 回だけ計算する。
- `exam_matrices` は、第 10 章の「所見の出やすさ」（状態ごとに、どの所見がどの確率で出るか）と、「見つけたら正常に戻す」行列を作る。
- `forward_loglik` は、第 10 章の「進める → 所見で更新 → 切除」を検査ごとに繰り返し、1 人ずつの対数尤度を返す。

同じ θ で、閉じた式の NLL と一致する（出発点で 1829.6777）。`fit_mle(nll_forward, start)` の推定値と SE も同じになる。

このやり方なら、状態を増やす（たとえば病変を小と大に分ける）には `EDGES` と率を足すだけ、検査を増やすには `y` の列を足すだけでよい。式を導き直す必要はない。

## 11.6 例での結果

| | numpy＋数値微分 | JAX＋自動微分 |
|---|---|---|
| 推定値 | λ 0.0196、d 0.607 | λ 0.0196、d 0.607 |
| NLL の計算回数 | 42 | 14（勾配と一緒に） |
| かかった時間 | 9 ミリ秒 | 4 ミリ秒（コンパイル 0.3 秒は別） |
| 標準誤差（log λ、logit d） | 0.079、0.233 | 0.079、0.233 |

パラメータが 2 つでは、どちらでも一瞬で終わり、差は小さい。差が大きくなるのは、**パラメータが多く、1 回の尤度計算が重いとき**だ。

## 11.7 パラメータが増えたときの効果

例のパラメータは 2 つなので、差は小さい。実際のモデルでは、パラメータが 10〜30 個、1 人あたりの検査が 10 回を超えることもある。そのとき効いてくるのは次の 3 つだ。

1. **自動微分**：勾配 1 回あたりの尤度計算が「パラメータ数 + 1 回」から「2〜4 回分」になる。15 個なら 4〜8 倍ほど速い。勾配が正確なので、最適化の歩数も減る。
2. **コンパイル**：Python のループが機械語になる。
3. **式の工夫**：個人差の積分を、数値積分から閉じた式（負の二項分布など、第 10 章）にする。

3 つを合わせると、1 回の推定が数十分から 1 秒未満になることも珍しくない。

推定が速くなると、次のことが日常的にできるようになる。

- 毎回、標準誤差を出す。
- 初期値を変えて何度も推定し、局所解でないか確かめる。
- 合成データでの確認（第 9 章）を何十回も回す。
- 構造の違うモデルをたくさん比べる。
- 同じ尤度で NUTS を回す（第 12 章）。

## 11.8 書くときの注意

- **64 ビットにする**：`import statract.calib`（または `jax.config.update("jax_enable_x64", True)`）を最初に。
- **log(0) を避ける**：確率が 0 や 1 になりうる所は、`jnp.maximum(p, 1e-300)` のように下限を付ける。
- **条件分岐は掛け算か `jnp.where` で書く**：`if y1 == 1` の代わりに `y1 * A + (1 - y1) * B`。Python の `if` は値ではなく記号を相手にするので使えない。
- **検査の繰り返しは前向きアルゴリズムに任せる**：`forward_loglik` は中で `jax.lax.scan` を使うので、検査が何十回でも計算グラフが大きくならない。人によって検査の回数が違うときは、`pad_series` で長さをそろえ、`mask` で空の検査を外す。
- **numpy 版と答えを比べる**：同じ θ で numpy 版と JAX 版の NLL が一致すること、自動微分の勾配が数値微分とほぼ一致することを、テストにしておく。statract.calib のテストには、この本の例がそのまま入っている。

## まとめ

- 尤度は一度だけ、自動微分できる形（JAX）で書く。
- `jax.value_and_grad` で勾配、`jax.jit` でコンパイル。statract.calib の `fit_mle` がこれを L-BFGS-B に渡し、ヘッセ行列から標準誤差も出す。
- 閉じた式がなくても、`generator`、`transition`、`exam_matrices`、`forward_loglik` で同じ尤度を組み立てられる。状態や検査が増えても、書き方は変わらない。
- 効果はパラメータが多く尤度が重いほど大きい。速くなると、確認作業を毎回できるようになる。

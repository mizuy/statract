# Calibration

検査の系列データに **隠れた多状態モデル**（自然史モデル）を合わせる（較正する）ための、疾患に依存しない部品です。勾配は自動微分（JAX）で求めます。最尤推定は正確な勾配を使い、標準誤差はヘッセ行列から直接出ます。ベイズ較正は NUTS で引けます。

| 層 | モジュール | 主な関数 |
|----|------------|----------|
| 連続時間の遷移 | `statract.calib.ctmc` | `generator`、`transition`、`propagate`、`steps_for`、`unique_times` |
| 検査と前向き尤度 | `statract.calib.hmm` | `exam_matrices`、`forward_loglik`、`pad_series`、`split_gaps`、`length_buckets` |
| 合成データ | `statract.calib.sim` | `simulate_exams` |
| 推定 | `statract.calib.fit` | `fit_mle`、`fit_nuts` |

extra で入れます：`pip install "statract[calib] @ git+https://github.com/mizuy/statract"`。`statract.calib` を読み込むと JAX は 64 ビット浮動小数点になります。

モデルそのもの（状態、率の年齢依存、外部の参照値、事前分布）は利用者のコードに置きます。これらの部品で `nll(theta)` を `jax.numpy` で書き、推定関数に渡します。事後分布のサンプルは [`statract.cea.run_psa`](../cea/overview.md) に渡せます。

## モデル

真の状態は見えません。検査と検査の間は `P(t) = exp(Q t)` で動きます。検査では状態に応じて所見のコード（0 = 所見なし、1 = 病変を発見、2 = がん …）が出ます。病変は確率 `d` で見つかり、見つかった病変は切除されます。`forward_loglik` は 1 人ずつ検査を順にたどる前向きアルゴリズム（スケーリングつき）で、`sum_k log P(y_k | y_<k)` を返します。

- `trans`、`emission`、`reset` は人・検査ごとに変えられます（先頭の軸 `(N, K)`、どちらも 1 にできる）。
- `weight = 0` の検査は、状態の更新には使い、尤度には入れません（解析期間より前の検査など）。
- `mask = False` は詰め物です。

## 例 1：率が一定、検査 2 回

3 状態（正常、病変、がん）。率 `lam`（正常 → 病変、推定）と `mu`（病変 → がん、固定）、発見率 `d`（推定）。全員がんなしで入り、1 回目の検査、`g` 年後に 2 回目を受けます。

```python
import jax, jax.numpy as jnp, numpy as np
from scipy.special import expit
from statract.calib import exam_matrices, fit_mle, fit_nuts, forward_loglik, generator, transition, unique_times

y = jnp.asarray(np.stack([y1, y2], axis=1))  # 1 回目と 2 回目のコード
gap_values, gap_index = unique_times(np.stack([np.zeros_like(g), g], axis=1))

def nll(theta):
    lam, d = jnp.exp(theta[0]), jax.nn.sigmoid(theta[1])
    q = generator(3, [(0, 1), (1, 2)], jnp.stack([lam, 0.01]))
    p0 = transition(q, 10.0)[0].at[2].set(0.0)       # 全員正常から 10 年、がんなし
    trans = transition(q, gap_values)[gap_index]      # (N, 2, 3, 3)
    em, rs = exam_matrices(3, {1: (d, 1)}, certain={2: 2})
    return -forward_loglik(p0, trans, em, y, reset=rs).sum()

mle = fit_mle(nll, [np.log(0.035), 0.0], names=["log_lam", "logit_d"])
mle.table(transform={"log_lam": np.exp, "logit_d": expit})

post = fit_nuts(nll, mle.x, names=mle.names, num_warmup=500, num_samples=1000, num_chains=4)
post.summary(transform={"log_lam": np.exp, "logit_d": expit})
draws = post.to_frame(transform={"log_lam": np.exp, "logit_d": expit})  # → statract.cea.run_psa
```

## 例 2：率が年齢で変わる、検査の時期が人ごとに違う

状態は同じです。発生率が年齢で変わり、`lam(age) = exp(b0 + b1 (age - 60))`、検査は 1 人 1〜4 回、年齢は人ごとに違います。データは縦長の表（1 行 = 1 検査）です。`split_gaps` で各間隔を 1 年以下の段に切り、段の中では中点の年齢の率で一定とし、`propagate` で分布を進めます。`trans_xs` で検査ごとの段を `move` に渡します。

```python
from statract.calib import pad_series, propagate, split_gaps, steps_for

EDGES, MU = [(0, 1), (1, 2)], 0.01
s = pad_series(df, id="id", time="age", obs="y", entry="entry")   # df: id, age, y, entry（= 50）
sub = split_gaps(s["time"], s["gap"], step=1.0)                    # mid, dt: (N, K, M)
y, mask = jnp.asarray(s["y"]), jnp.asarray(s["mask"])
xs = (jnp.asarray(sub["mid"]), jnp.asarray(sub["dt"]))

def nll(theta, steps=1):
    em, rs = exam_matrices(3, {1: (jax.nn.sigmoid(theta[2]), 1)}, certain={2: 2})

    def move(alpha, x):                                  # x: この検査の (mid, dt)、それぞれ (N, M)
        mid, dt = x
        lam = jnp.exp(theta[0] + theta[1] * (mid - 60.0))
        r = jnp.stack([lam, jnp.full_like(lam, MU)], axis=-1) * dt[..., None]
        one = lambda a, r_m: (propagate(a, 3, EDGES, r_m, order=14, steps=steps), None)
        return jax.lax.scan(one, alpha, jnp.moveaxis(r, 1, 0))[0]

    return -forward_loglik(jnp.array([1.0, 0, 0]), move, em, y, reset=rs, mask=mask, trans_xs=xs).sum()

def static(theta):                                       # jit の外で：率×段 ≤ 1 になる等分の数
    lam = np.exp(np.clip(theta[0] + theta[1] * (sub["mid"] - 60.0), -50, 50))
    return steps_for(np.stack([lam, np.full_like(lam, MU)], axis=-1), sub["dt"], EDGES)

mle = fit_mle(nll, [np.log(0.03), 0.0, 0.0], names=["b0", "b1", "logit_d"], static=static)
```

`static` が効くのは、最適値から遠い試しの点です。`b1` が大きいと高齢での率が大きくなり、Taylor 展開 1 回では不正確になります。`fit_mle` は評価のたびに先に `static(x)` を呼び、`steps` の値ごとに `nll(x, steps)` を 1 回だけコンパイルします（値は 2 のべき乗で、ふつうは 1 だけ）。

## 合成データで確かめる

実データに当てる前に、分かっている値から `simulate_exams` でデータを作り、推定でその値が戻るかを見ます。シミュレータは NumPy だけで書いてあり（率が区分的に一定なら正確）、尤度とコードを共有しないので、自分で書いた `nll` の確認にもなります。

```python
from statract.calib import simulate_exams

rates = lambda age: np.stack([np.exp(b0 + b1 * (age - 60.0)), np.full_like(age, MU)], axis=1)
df = simulate_exams(3, EDGES, rates, exam_ages, start=np.array([1.0, 0, 0]), entry=50.0,
                    detect={1: (0.6, 1)}, certain={2: 2}, stop_codes=(2,), seed=1)
```

`tools/calib_synthetic_check.py` で例 2 を確かめました（3,000 人のデータを 100 組。真の値 `b0 = log 0.02`、`b1 = 0.04`、`d = 0.6`。出発点は真の値から離す）。

| parameter | truth | mean estimate | SD of estimates | mean SE | 95% CI coverage |
|---|---|---|---|---|---|
| b0 | -3.912 | -3.909 | 0.057 | 0.060 | 0.92 |
| b1 | 0.040 | 0.039 | 0.008 | 0.008 | 0.94 |
| logit_d | 0.405 | 0.407 | 0.173 | 0.182 | 0.96 |

1 回の推定はコンパイル込みで約 14 秒。

推定値は真の値のまわりに集まり、ヘッセ行列の標準誤差は推定値のばらつきと一致し、95% 区間は約 95% の割合で真の値を含みます。1 組目のデータで、平らな事前分布の NUTS：

| parameter | MLE | SE | posterior mean | posterior SD |
|---|---|---|---|---|
| b0 | -3.948 | 0.058 | -3.948 | 0.058 |
| b1 | 0.039 | 0.008 | 0.039 | 0.009 |
| logit_d | 0.481 | 0.189 | 0.481 | 0.190 |

2 本 × 1,000 回、発散 0、CPU 4 コアで約 17 分。尤度が正規分布に近く事前分布が平らなので、事後分布は MLE とその標準誤差に一致します。

## 注意

- 制約のない尺度（率は log、確率は logit）で書きます。境界に張りついた推定値の標準誤差は使えません（`table()` の `at_bound`）。
- 重いのは `exp(Q t)` です。`unique_times` で異なる間隔ごとに 1 回だけ計算します。例 1 では勾配 1 回が約 7 倍速くなりました。
- 人・段ごとに行列が 1 つずつ要るときは、`transition` でなく `propagate` を使います。辺のリストで列ごとに計算し、`(S, S)` 行列を作りません。CPU の XLA は小さい行列の積をまとめて計算するのが遅いので、数倍速くなります。
- 検査ごとの配列は `trans_xs` で渡します。`trans` の中で外の配列を `k` で引くと、逆伝播の計算量が検査の数の 2 乗で増えます。
- `propagate` が正確なのは「出る率×段の長さ」がおよそ 1 以下のときです。パラメータによって率が大きくなりうるなら、`steps` を jit の外で `steps_for` で決め、`fit_mle` に `static=` を渡します。jit の中で `lax.cond` で切り替えると、逆伝播が両方の枝を持つので、手元の試験では勾配が約 4 倍遅くなりました。
- 数人の長い系列が枠の幅を決めているときは、`length_buckets(mask)` で人を分け、グループごとに幅を切って回します。最後に使う検査より後の列は、その人の尤度に効きません。モデルの一部が少ない種類の値だけで決まるとき（共通の入口の年齢から最初の検査まで進める計算で、年齢が整数のときなど）は、値ごとに 1 回だけ計算して人ごとに引きます。ある病変個数のモデルでは、この 2 つで値と勾配が約 9 倍速くなりました。
- 試しの点で損失が有限でない値になったとき、`fit_mle` は止まらずに大きな値を返し、直線探索に歩幅を縮めさせます。
- 損失に効かないパラメータ（データの組み方で固定されるものなど）は `se` が `nan` になり、ほかのパラメータの標準誤差は出ます。
- 一部のパラメータを値に固定するときは `fixed={名前: 値}` を渡します。`nll` は全部のパラメータの列を受け取ったままです。段に分けて何周も回す当てはめ（周ごとに自由にする組が違う）では、どの呼び出しにも同じ `cache={}` の辞書を渡します。JAX は `nll` を呼び出しごとでなく全体で 1 回だけコンパイルします。途中の周では `hessian=False` で標準誤差を省けます。
- ヘッセ行列は 1 列ずつ（ヘッセ行列とベクトルの積で）計算するので、メモリは勾配 1 回分ほどで済みます。
- `fit_nuts` は発散した遷移があると警告します。既定の `dense_mass=True` は、事後分布が正規分布に近く、パラメータが相関しているときに向きます。曲がった尾根（1 人 1 回の検査など、2 つのパラメータが弱くしか決まらないとき）では発散が出て有効サンプル数が小さくなることがあり、`dense_mass=False` のほうがうまくいきました。
- 純粋な尤度でない損失（尤度＋既報値との重みつき二乗誤差など）も渡せます。ただし「事後分布」の幅はその重みで変わります。
- `fit_nuts` は `nll` がなめらかである必要があります。乱数を引く microsimulation で計算した損失はなめらかでないので、別の方法で較正します。

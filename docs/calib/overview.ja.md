# Calibration

検査の系列データに **隠れた多状態モデル**（自然史モデル）を合わせる（較正する）ための、疾患に依存しない部品です。勾配は自動微分（JAX）で求めます。最尤推定は正確な勾配を使い、標準誤差はヘッセ行列から直接出ます。ベイズ較正は NUTS で引けます。

| 層 | モジュール | 主な関数 |
|----|------------|----------|
| 連続時間の遷移 | `statract.calib.ctmc` | `generator`、`transition`、`propagate`、`steps_for`、`unique_times` |
| 検査と前向き尤度 | `statract.calib.hmm` | `exam_matrices`、`forward_loglik`、`pad_series` |
| 推定 | `statract.calib.fit` | `fit_mle`、`fit_nuts` |

extra で入れます：`pip install "statract[calib] @ git+https://github.com/mizuy/statract"`。`statract.calib` を読み込むと JAX は 64 ビット浮動小数点になります。

モデルそのもの（状態、率の年齢依存、外部の参照値、事前分布）は利用者のコードに置きます。これらの部品で `nll(theta)` を `jax.numpy` で書き、推定関数に渡します。事後分布のサンプルは [`statract.cea.run_psa`](../cea/overview.md) に渡せます。

## モデル

真の状態は見えません。検査と検査の間は `P(t) = exp(Q t)` で動きます。検査では状態に応じて所見のコード（0 = 所見なし、1 = 病変を発見、2 = がん …）が出ます。病変は確率 `d` で見つかり、見つかった病変は切除されます。`forward_loglik` は 1 人ずつ検査を順にたどる前向きアルゴリズム（スケーリングつき）で、`sum_k log P(y_k | y_<k)` を返します。

- `trans`、`emission`、`reset` は人・検査ごとに変えられます（先頭の軸 `(N, K)`、どちらも 1 にできる）。
- `weight = 0` の検査は、状態の更新には使い、尤度には入れません（解析期間より前の検査など）。
- `mask = False` は詰め物です。

## 例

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

## 注意

- 制約のない尺度（率は log、確率は logit）で書きます。境界に張りついた推定値の標準誤差は使えません（`table()` の `at_bound`）。
- 重いのは `exp(Q t)` です。`unique_times` で異なる間隔ごとに 1 回だけ計算します。例では勾配 1 回が約 7 倍速くなりました。
- 率が年齢で変わるときは、間隔を細かい段に分け、`trans` に関数を、段ごとの率を `trans_xs` に渡します。関数の中では `propagate(alpha, n_states, edges, rates)` で、`(S, S)` 行列を作らずに分布を進めます。CPU の XLA は小さい行列の積をまとめて計算するのが遅いので、人・段ごとに `transition` で行列を作るより数倍速くなります。
- `propagate` が正確なのは「出る率×段の長さ」がおよそ 1 以下のときです。パラメータによって率が大きくなりうるなら、`steps` を jit の外で `steps_for` で決め、`fit_mle` に `static=` を渡します（値ごとに 1 回だけコンパイル）。jit の中で `lax.cond` で切り替えると、逆伝播が両方の枝を持つので勾配が数倍遅くなります。
- 純粋な尤度でない損失（尤度＋既報値との重みつき二乗誤差など）も渡せます。ただし「事後分布」の幅はその重みで変わります。
- `fit_nuts` は `nll` がなめらかである必要があります。乱数を引く microsimulation で計算した損失はなめらかでないので、別の方法で較正します。

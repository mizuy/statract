# Cost-effectiveness

疾患非依存の **費用対効果分析（CEA）** ユーティリティです。R の生態系に倣い、**モデル構築**と**結果の要約**を分けています。

| 層 | モジュール | R での近いもの |
|----|------------|----------------|
| cohort Markov | `statract.cea.markov` | heemod（核だけ） |
| microsimulation | `statract.cea.microsim` | hesim（個人単位の核だけ） |
| ICER / 支配 | `statract.cea.summarize` | dampack `calculate_icers` |
| DSA / PSA 後段 | `statract.cea.sensitivity` | dampack / BCEA |

**R・rpy2・heemod / dampack / BCEA / hesim には依存しません。** 実装は NumPy と Polars です。

病態・費用表・校正済み自然史は、ライブラリの外（利用者のモデル側）に置きます。

## 設計方針

```mermaid
flowchart LR
  subgraph project [利用者のモデル]
    NH[自然史校正]
    Disease[病態と介入]
    Params[費用・効用・生命表]
  end
  subgraph cea [statract.cea]
    Markov[markov]
    Sum[summarize]
    SA[sensitivity]
  end
  NH --> Disease
  Params --> Disease
  Disease --> Markov
  Markov --> Sum
  Markov --> SA
```

- **入れるもの**: 共通乱数を使う個人単位の microsimulation、名前付き状態の cohort STM、割引、イベント用 `on_cycle`、ICER 表（強支配 / 延長支配）、NMB、one-way DSA、PSA → CE plane / CEAC / EVPI
- **入れないもの（V1）**: 半サイクル補正、partitioned survival、EVPPI、TreeAge 連携、疾患固有の校正（GAM 等）

## モジュール一覧

### `markov` — cohort 核

`simulate_cohort_markov(...)` は `ages` の各要素につき 1 サイクルずつ状態分布を進め、割引済み費用・QALY・LY を返します。検査・切除などの介入は `on_cycle(age, mass) -> (mass, extra_cost, extra_qaly)` に閉じます（`extra_*` は**未割引**。割引は核が掛ける）。年齢は整数で、割引は経過年齢 `age - ages[0]` と年齢 1 単位あたりの `discount_rate` で計算します。年単位なら `range(40, 101)` で 1 年サイクル、`range(40, 101, 5)` で 5 年サイクルです。1 年より短いサイクルはサイクル番号を年齢として渡し、サイクルあたりの割引率を使います。整数でない年齢は切り捨てずに `ValueError` にします。

初期分布は、有限で非負かつ合計が正のとき 1 に正規化します。負の mass、合計が正でない初期分布、非有限または負の `discount_rate` は `ValueError` です。推移行列の各行は非負で和が 1、callable や `on_cycle` が返す mass はコホートの合計を保つ必要があります。負の mass を 0 に切り詰めて計算は続けません。

### `microsim` — 個人単位の核

`simulate_microsim(model, arms, n_trials=..., comparator=..., intervention=..., wtp=...)` は、人を NumPy の配列で持ち、1 サイクルずつ進めます。状態と遷移はモデル（`MicrosimModel`）が持ちます。モデルは `init_population`、`init_arm`、`step`、`is_done`、`outcomes`、`tallies` を用意します。

- **共通乱数**：核はサイクルごとに `n_streams` 本の一様乱数を、状態によらず全員分引きます。値は人・サイクル・流れで決まり、全アームが同じ値を使います。アームの比較には、同じ人の差をとる `result.delta` か `result.increment_table()` を使います。同じ流れをアーム間で同じ向きに使ってください（例：`u < 感度`）。向きが違うと対応が崩れます。
- **再現性**：結果は `seed` と `chunk_size` で決まります。`n_jobs` では変わりません。`n_jobs > 1` では、モデルは pickle でき、モジュールの最上位で定義されている必要があります。
- **分布**：`keep_persons=True`（既定）なら、`distribution_table(result)` が人ごとの結果の百分位を返します。`n_trials` が大きいときは `keep_persons=False` にすると、平均と標準誤差だけを持ちます。
- **層**：`init_population` が複数の `cell` を割り当てると、平均は層を等加重し、標準誤差は層内の分散から出します。

標準誤差は平均の正規近似です。少数のまれなイベントで決まる指標では小さく出ることがあるので、実行に含まれるイベント数を確かめてください。サイクルの順序は核では決めません。コホートモデルと揃うように `step` の中で守ってください。

### `summarize` — ICER 表

`calculate_icers(cost, effect, strategies)` はモデルを知りません。戦略ごとの費用・効果だけから frontier を作り、`status` に次を付けます。

| status | 意味 |
|--------|------|
| `ND` | 非支配（frontier 上） |
| `D` | 強支配 |
| `ED` | 延長支配 |

`net_monetary_benefit(cost, effect, wtp=...)` は NMB = effect × WTP − cost です。

### `rng`・`weights` — 精度を変えずに microsimulation を速くする

- `keyed_uniform(key, t)`：単位（人・病変）ごとの 64 ビットの鍵と周期 `t` だけで決まる一様乱数（splitmix64）。どの順で回しても、一部の単位だけ回しても、群の間で同じ乱数になります（共通乱数）。鍵は `new_keys(rng, n)` で作ります。`statract.cea.rng` には人ごとのループを回す numba の関数（`keyed_uniform_nb`、続けて引く `stream_*_nb`）もあります。
- `subsample_by_flag(flag, frac, rng)`：印のある単位は全部、ほかは `frac` だけ残し、重みの和が元の数になるようにします。印のない人（一生病変ができない人など）がどの群でも同じ結果になるときに使います。群の差には効かないからです。`stratified_mean_se(x, weight, strata)` で重み付きの平均と標準誤差を出します。

### `sensitivity` — 感度分析の後段

呼び出し側が「パラメータ dict → `(costs, effects)`」を渡します。

- `one_way_dsa` / `tornado_table`
- `run_psa` → `ce_plane` / `ceac` / `evpi`

`ceac` は費用か効果が非有限の draw を確率から外します。有限な draw が無いとき `prob_ce` は NaN で、先頭の戦略を最良とは数えません。

パラメータ分布（例: 費用の Gamma）は利用者側で引きます。

## Quickstart

依存は Python のみです（`numpy`, `polars`）。R は不要です。

```python
from statract.cea import (
    calculate_icers,
    one_way_dsa,
    run_psa,
    simulate_cohort_markov,
    ceac,
    evpi,
)
```

### 1. 3 状態 cohort Markov

Healthy → Sick → Dead の教科書型です。

```python
import numpy as np
from statract.cea import simulate_cohort_markov

# 行=from, 列=to
P = np.array(
    [
        [0.94, 0.05, 0.01],  # Healthy
        [0.00, 0.90, 0.10],  # Sick
        [0.00, 0.00, 1.00],  # Dead
    ]
)

res = simulate_cohort_markov(
    states=("Healthy", "Sick", "Dead"),
    initial={"Healthy": 1.0},
    ages=range(50, 81),
    transition=P,
    utility={"Healthy": 1.0, "Sick": 0.6, "Dead": 0.0},
    cost={"Healthy": 0.0, "Sick": 1000.0, "Dead": 0.0},
    discount_rate=0.03,
    record_trace=True,
)
print(res.cost, res.qaly, res.ly)
print(res.trace.head())
```

#### 介入を `on_cycle` に載せる

検査・切除など、状態報酬だけでは表せないイベントはフックに書きます。返す費用・QALY は**未割引**です。

```python
def on_cycle(age: int, mass: np.ndarray):
    if age != 55:
        return mass, 0.0, 0.0
    m = mass.copy()
    # 例: Healthy の 10% を「検診」で費用だけ計上
    return m, 5000.0 * float(m[0]), 0.0

res = simulate_cohort_markov(
    states=("Healthy", "Sick", "Dead"),
    initial=[1.0, 0.0, 0.0],
    ages=range(50, 70),
    transition=P,
    utility=[1.0, 0.5, 0.0],
    discount_rate=0.03,
    on_cycle=on_cycle,
)
```

年齢依存遷移は callable か `dict[age, matrix]` で渡せます。初期分布は合計が正なら 1 に正規化します。負の mass、行和が 1 でない推移、質量を落とす `on_cycle` は `ValueError` になります。

```python
def transition(age: int, mass: np.ndarray) -> np.ndarray:
    p_hs = min(0.02 + 0.001 * (age - 50), 0.2)
    P_age = P.copy()
    P_age[0, 0] = 1.0 - p_hs - 0.01
    P_age[0, 1] = p_hs
    return mass @ P_age
```

### 2. ICER 表（モデル非依存）

```python
from statract.cea import calculate_icers, net_monetary_benefit

icers = calculate_icers(
    cost=[10_000, 25_000, 40_000],
    effect=[5.0, 6.0, 6.2],
    strategies=["A", "B", "C"],
)
print(icers)

nmb = net_monetary_benefit(
    icers["cost"],
    icers["effect"],
    wtp=5_000_000,
)
```

`status` が `ND` / `D` / `ED` です。延長支配の例は単体テスト `tests/test_cea_summarize.py` を参照してください。

### 3. One-way DSA と PSA

```python
import numpy as np
from statract.cea import one_way_dsa, run_psa, ce_plane, ceac, evpi


def evaluate(params: dict[str, float]):
    # SOC vs INT（例）
    c0, e0 = 1000.0, 10.0
    c1 = params["c_int"]
    e1 = 10.0 + params["delta_e"]
    return [c0, c1], [e0, e1]


dsa = one_way_dsa(
    strategies=["SOC", "INT"],
    base_params={"c_int": 5000.0, "delta_e": 1.0},
    ranges={"c_int": (3000.0, 8000.0), "delta_e": (0.5, 1.5)},
    evaluate=evaluate,
    outcome="delta_nmb",
    comparator="SOC",
    wtp=50_000.0,
)
print(dsa)  # spread 降順 → tornado 用

rng = np.random.default_rng(0)
draws = {
    "c_int": rng.normal(5000.0, 500.0, size=500),
    "delta_e": rng.normal(1.0, 0.1, size=500),
}
psa = run_psa(strategies=["SOC", "INT"], param_draws=draws, evaluate=evaluate)
plane = ce_plane(psa, comparator="SOC")
ac = ceac(psa, wtp=[0, 1e4, 5e4, 1e5])
voi = evpi(psa, wtp=[0, 1e4, 5e4, 1e5])
```

`ceac` の確率は、費用と効果が有限な draw だけで計算します。全部が非有限なら `prob_ce` は NaN です。

## 次に読む

- [公開教学例 cea_sicksicker](../examples/cea_sicksicker.md) — DARTH Sick-Sicker（Markov / ICER / DSA / PSA）
- [R パッケージとの対応](vs-r.md)
- API: [markov](../api/cea/markov.md) · [summarize](../api/cea/summarize.md) · [sensitivity](../api/cea/sensitivity.md)

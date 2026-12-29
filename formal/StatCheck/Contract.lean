/-
契約。手法ごとに「どの条件と仮定のもとで、何を推定するか」を型で書く。

契約は証明しない。「ライブラリの関数は、この条件と仮定のもとでこの量を推定する」
という主張を、そのまま型として置く。根拠は各契約のコメントの文献。

1 つの契約は 4 つの部分を持つ。
- 前提: 宣言と手順だけで決まる条件。型検査が確かめる（引数の証明）。
- データ条件: データを見て確かめる条件。実行器が確かめる（`dataConditions`）。
- 仮定: 確かめられない条件。人が判断する（`assumptions`）。
- 結論: 何を推定するか（型の添字）。
-/
import StatCheck.Study

namespace StatCheck

variable {V : Type} [DecidableEq V]

/-! ## 型エラーを読みやすくするタクティク -/

macro "check_baseline" : tactic =>
  `(tactic| first
    | decide
    | fail "調整に使えるのは、宣言で治療前（baseline）とした変数だけです。")

macro "check_backdoor" : tactic =>
  `(tactic| first
    | decide
    | fail "この調整変数ではバックドア基準を満たしません。治療とアウトカムの共通の原因が残っているか、合流点を調整しています。")

macro "check_variance" : tactic =>
  `(tactic| first
    | decide
    | fail "重みつきの推定に、通常の分散は使えません。mEstimation、robust、bootstrap のどれかを使ってください。")

macro "check_primary" : tactic =>
  `(tactic| first
    | decide
    | fail "主解析の手法が、宣言の primary と違います。")

macro "check_study" : tactic =>
  `(tactic| first
    | decide
    | fail "宣言につじつまの合わない点があります。変数の役割が重なっているか、治療前とした変数が図の上で治療の子孫になっています。")

/-! ## 仮定とデータ条件 -/

/-- 人が判断する仮定。 -/
inductive Assumption (V : Type)
  /-- 条件付き交換可能性。調整変数のほかに、治療とアウトカムの共通の原因がない。 -/
  | noUnmeasuredConfounding (covs : List V)
  /-- 宣言した因果の図が正しい。 -/
  | dagCorrect
  /-- 正値性。どの背景の人にも、両方の治療を受ける可能性がある。 -/
  | positivity
  /-- 傾向スコアのモデルが正しい。 -/
  | propensityModelCorrect
  /-- 一致性。治療の中身が一通りで、他人の治療の影響を受けない。 -/
  | consistency

/-- 実行器がデータで確かめる条件。 -/
inductive DataCondition (V : Type)
  /-- 解析の単位が 1 人 1 行。 -/
  | uniqueUnit (unit : V)
  /-- 調整後の標準化差の絶対値が、すべて `maxPermille / 1000` 未満。 -/
  | balanced (covs : List V) (maxPermille : Nat)
  /-- 重みの最大が `max` 以下。 -/
  | weightsBounded (max : Nat)

/-! ## 契約 -/

/-- 調整変数。治療前の変数だけで、バックドア基準を満たすものしか作れない。 -/
structure Covariates (S : Study V) where
  vars : List V
  baselineOnly : vars.all S.baseline.contains = true := by check_baseline
  backdoor : S.dag.backdoorOK S.treatment S.outcome vars = true := by check_backdoor

/-- 分散の計算。 -/
inductive Variance
  /-- 重みを無視した通常の分散。 -/
  | classical
  /-- 傾向スコアの推定まで含めたサンドイッチ分散（M 推定）。 -/
  | mEstimation
  /-- 重みを既知とみなしたサンドイッチ分散。 -/
  | robust
  /-- 傾向スコアの推定からやり直すブートストラップ。 -/
  | bootstrap
  deriving DecidableEq, Repr

def Variance.okForWeights : Variance → Bool
  | .classical => false
  | _ => true

/-- 重み。どの効果のための重みかを型に持つ。 -/
inductive Weights (S : Study V) : Effect → Type
  /-- 契約: 傾向スコアの逆確率重み。
  ATE は治療群 `1/e`、対照群 `1/(1-e)`。ATT は治療群 1、対照群 `e/(1-e)`。
  ATC は治療群 `(1-e)/e`、対照群 1。
  文献: Rosenbaum & Rubin 1983; Hirano, Imbens & Ridder 2003; Austin & Stuart 2015。
  ライブラリ: statract `propensity_weights(estimand=...)`。 -/
  | propensity (eff : Effect) (covs : Covariates S) : Weights S eff

/-- 推定値。何を推定したかを型に持つ。数値は持たない。 -/
inductive Estimate (S : Study V) : Estimand → Type
  /-- 契約: 重みつきの群平均の対比は、重みが対象とする集団での効果を推定する。
  文献: Lunceford & Davidian 2004。
  ライブラリ: statract `PropensityWeights.effect(measure=..., vcov=...)`。 -/
  | weighted {eff : Effect} (w : Weights S eff) (scale : Scale) (v : Variance)
      (varianceOk : v.okForWeights = true := by check_variance) :
      Estimate S ⟨eff, scale⟩

namespace Weights

def covariates {S : Study V} {eff : Effect} : Weights S eff → List V
  | .propensity _ c => c.vars

def assumptions {S : Study V} {eff : Effect} : Weights S eff → List (Assumption V)
  | .propensity _ c =>
    [.noUnmeasuredConfounding c.vars, .dagCorrect, .positivity,
     .propensityModelCorrect, .consistency]

def dataConditions {S : Study V} {eff : Effect} : Weights S eff → List (DataCondition V)
  | .propensity _ c => [.uniqueUnit S.unit, .balanced c.vars 100, .weightsBounded 20]

end Weights

namespace Estimate

def method {S : Study V} {e : Estimand} : Estimate S e → Method
  | .weighted (.propensity _ _) _ _ _ => .ipw

def assumptions {S : Study V} {e : Estimand} : Estimate S e → List (Assumption V)
  | .weighted w _ _ _ => w.assumptions

def dataConditions {S : Study V} {e : Estimand} : Estimate S e → List (DataCondition V)
  | .weighted w _ _ _ => w.dataConditions

end Estimate

/-- 解析。主解析は、宣言の推定量を、宣言の手法で推定するものしか置けない。 -/
structure Analysis (S : Study V) where
  studyOk : S.wellFormed = true := by check_study
  primary : Estimate S S.estimand
  primaryMethod : primary.method = S.primary := by check_primary
  /-- 感度解析。推定量は宣言と違ってよい。 -/
  sensitivity : List ((e : Estimand) × Estimate S e) := []

end StatCheck

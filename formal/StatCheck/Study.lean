/-
宣言。研究の問いを Lean のデータとして書く。
-/
import StatCheck.Dag

namespace StatCheck

/-- 誰にとっての効果か。 -/
inductive Effect
  | ATE  -- 対象集団の全員
  | ATT  -- 治療を受けた人
  | ATC  -- 治療を受けなかった人
  deriving DecidableEq, Repr

/-- 効果の尺度。 -/
inductive Scale
  | difference
  | ratio
  | oddsRatio
  deriving DecidableEq, Repr

structure Estimand where
  effect : Effect
  scale : Scale
  deriving DecidableEq, Repr

/-- 主解析の手法。 -/
inductive Method
  | ipw
  deriving DecidableEq, Repr

/-- 宣言。`V` はその研究の変数の型。 -/
structure Study (V : Type) where
  name : String
  question : String
  population : String
  unit : V
  treatment : V
  outcome : V
  estimand : Estimand
  /-- 治療の前に決まる変数。調整に使える。 -/
  baseline : List V
  /-- 治療の後に決まる変数。調整に使えない。 -/
  postTreatment : List V
  dag : Dag V
  primary : Method
  /-- 人が読む表に出す名前。 -/
  label : V → String

namespace Study

variable {V : Type} [DecidableEq V]

/-- 宣言の中のつじつま。
治療前とした変数が、図の上で治療の子孫になっていない。役割が重なっていない。 -/
def wellFormed (S : Study V) : Bool :=
  let special := [S.unit, S.treatment, S.outcome]
  S.baseline.all (fun v => !special.contains v && !S.postTreatment.contains v)
    && S.postTreatment.all (fun v => !special.contains v)
    && S.baseline.all (fun v => !(S.dag.descendants S.treatment).contains v)

end Study
end StatCheck

/-
検査を通った解析を、実行器が読む JSON に書き出す。
-/
import Lean.Data.Json
import StatCheck.Contract

namespace StatCheck
open Lean (Json)

variable {V : Type} [DecidableEq V] [Repr V]

/-- 変数の列名。`Var.age` なら `age`。 -/
def varName (v : V) : String :=
  ((reprStr v).splitOn ".").getLast!

def Effect.name : Effect → String
  | .ATE => "ATE" | .ATT => "ATT" | .ATC => "ATC"

def Effect.text : Effect → String
  | .ATE => "対象集団の全員が治療を受けた場合と、全員が受けなかった場合の差（ATE）"
  | .ATT => "治療を受けた人での効果（ATT）"
  | .ATC => "治療を受けなかった人での効果（ATC）"

def Scale.name : Scale → String
  | .difference => "difference" | .ratio => "ratio" | .oddsRatio => "odds_ratio"

def Scale.text : Scale → String
  | .difference => "差" | .ratio => "比" | .oddsRatio => "オッズ比"

def Variance.name : Variance → String
  | .classical => "classical" | .mEstimation => "asympt"
  | .robust => "HC0" | .bootstrap => "bootstrap"

def Variance.text : Variance → String
  | .classical => "通常の分散"
  | .mEstimation => "傾向スコアの推定まで含めたサンドイッチ分散"
  | .robust => "重みを既知とみなしたサンドイッチ分散"
  | .bootstrap => "ブートストラップ"

def Method.name : Method → String
  | .ipw => "ipw"

def Method.text : Method → String
  | .ipw => "傾向スコアによる重みづけ"

def Estimand.json (e : Estimand) : Json :=
  Json.mkObj [("effect", e.effect.name), ("scale", e.scale.name),
    ("text", s!"{e.effect.text}。尺度は{e.scale.text}")]

def labels (S : Study V) (vs : List V) : String :=
  "、".intercalate (vs.map S.label)

def varJson (S : Study V) (v : V) : Json :=
  Json.mkObj [("name", varName v), ("label", S.label v)]

def Study.json (S : Study V) : Json :=
  Json.mkObj [
    ("name", S.name),
    ("question", S.question),
    ("population", S.population),
    ("unit", varJson S S.unit),
    ("treatment", varJson S S.treatment),
    ("outcome", varJson S S.outcome),
    ("estimand", S.estimand.json),
    ("baseline", Json.arr (S.baseline.map (varJson S)).toArray),
    ("post_treatment", Json.arr (S.postTreatment.map (varJson S)).toArray),
    ("dag", Json.arr (S.dag.edges.map fun (a, b) =>
      Json.arr #[varName a, varName b]).toArray),
    ("primary", Json.mkObj [("name", S.primary.name), ("text", S.primary.text)])]

def Assumption.json (S : Study V) : Assumption V → Json
  | .noUnmeasuredConfounding covs => Json.mkObj [
      ("kind", "no_unmeasured_confounding"),
      ("text", s!"{S.label S.treatment}と{S.label S.outcome}の共通の原因は、調整変数（{labels S covs}）のほかにない")]
  | .dagCorrect => Json.mkObj [
      ("kind", "dag_correct"), ("text", "宣言した因果の図が正しい")]
  | .positivity => Json.mkObj [
      ("kind", "positivity"),
      ("text", s!"どの背景の患者にも、{S.label S.treatment}ありとなしの両方の可能性がある")]
  | .propensityModelCorrect => Json.mkObj [
      ("kind", "propensity_model_correct"), ("text", "傾向スコアのモデルの形が正しい")]
  | .consistency => Json.mkObj [
      ("kind", "consistency"),
      ("text", s!"{S.label S.treatment}の中身は一通りで、ほかの患者の治療の影響を受けない")]

def DataCondition.json (S : Study V) : DataCondition V → Json
  | .uniqueUnit u => Json.mkObj [
      ("kind", "unique_unit"), ("unit", varName u),
      ("text", s!"解析の単位（{S.label u}）に重複がない")]
  | .balanced covs maxPermille => Json.mkObj [
      ("kind", "balanced"),
      ("covariates", Json.arr (covs.map (fun v => Json.str (varName v))).toArray),
      ("max_permille", maxPermille),
      ("text", s!"重みづけ後の標準化差の絶対値が、すべて {maxPermille / 1000}.{maxPermille % 1000 / 100} 未満")]
  | .weightsBounded max => Json.mkObj [
      ("kind", "weights_bounded"), ("max", max),
      ("text", s!"重みの最大が {max} 以下")]

/-- 1 つの推定を、手順、証明済みの事実、データ条件、仮定に分けて書き出す。 -/
def Estimate.json {S : Study V} {e : Estimand} (est : Estimate S e) (role : String) : Json :=
  match est with
  | .weighted (eff := eff) (.propensity _ c) scale v _ =>
    let steps : List Json := [
      Json.mkObj [("id", "w"), ("call", "propensity_weights"),
        ("treatment", varName S.treatment),
        ("covariates", Json.arr (c.vars.map (fun x => Json.str (varName x))).toArray),
        ("estimand", eff.name)],
      Json.mkObj [("id", "estimate"), ("call", "weighted_effect"),
        ("weights", "w"), ("outcome", varName S.outcome),
        ("measure", scale.name), ("vcov", v.name)]]
    let target :=
      if role == "primary" then
        s!"この解析は、宣言した量を推定する: {eff.text}。尺度は{scale.text}"
      else
        s!"この解析が推定する量: {eff.text}。尺度は{scale.text}"
    let proved : List String := [
      target,
      s!"調整変数（{labels S c.vars}）は、すべて治療前の変数",
      "調整変数は、因果の図のバックドア基準を満たす",
      s!"重みは {eff.name} のためのもので、推定する量と合っている",
      s!"分散の計算（{v.text}）は、重みつきの推定に使える"]
    Json.mkObj [
      ("role", role),
      ("estimand", (⟨eff, scale⟩ : Estimand).json),
      ("steps", Json.arr steps.toArray),
      ("proved", Json.arr (proved.map Json.str).toArray),
      ("data_conditions", Json.arr (est.dataConditions.map (DataCondition.json S)).toArray),
      ("assumptions", Json.arr (est.assumptions.map (Assumption.json S)).toArray)]

def Analysis.json {S : Study V} (a : Analysis S) : Json :=
  let primaryProved : List Json := [
    "宣言の中のつじつまが合っている（変数の役割と因果の図）",
    s!"主解析の手法は、宣言どおり（{S.primary.text}）"]
  Json.mkObj [
    ("format", "statcheck/0"),
    ("study", S.json),
    ("study_proved", Json.arr primaryProved.toArray),
    ("analyses", Json.arr
      ((a.primary.json "primary") ::
        a.sensitivity.map (fun ⟨_, est⟩ => est.json "sensitivity")).toArray)]

end StatCheck

/-
例: 大腸ポリープ切除後のクリップは、後出血を減らすか。
Learn 第 6 章（IPTW）の模擬データと同じ図を使う。
-/
import StatCheck.Contract

namespace Examples.Bleeding
open StatCheck

inductive Var
  | patient_id | age | male | antithrombotic | hypertension | size_mm | proximal
  | clip | bleed | hospital_days
  deriving DecidableEq, Repr

open Var

def label : Var → String
  | patient_id => "患者 ID"
  | age => "年齢"
  | male => "男性"
  | antithrombotic => "抗血栓薬"
  | hypertension => "高血圧"
  | size_mm => "病変径"
  | proximal => "近位結腸"
  | clip => "クリップ"
  | bleed => "後出血"
  | hospital_days => "入院日数"

def study : Study Var where
  name := "clip_bleeding"
  question := "予防的クリップは、大腸ポリープ切除後の後出血を減らすか"
  population := "大腸ポリープの内視鏡的切除を受けた患者"
  unit := patient_id
  treatment := clip
  outcome := bleed
  estimand := ⟨.ATE, .difference⟩
  baseline := [age, male, antithrombotic, hypertension, size_mm, proximal]
  postTreatment := [hospital_days]
  dag := ⟨[
    (age, antithrombotic), (age, hypertension), (age, bleed),
    (antithrombotic, hypertension), (antithrombotic, clip), (antithrombotic, bleed),
    (size_mm, clip), (size_mm, bleed),
    (proximal, clip), (proximal, bleed),
    (clip, bleed),
    (clip, hospital_days), (bleed, hospital_days)]⟩
  primary := .ipw
  label := label

/-- 調整変数。 -/
def covs : Covariates study := { vars := [age, antithrombotic, size_mm, proximal] }

/-- 主解析: 傾向スコアの重みで ATE をリスク差として推定する。 -/
def analysis : Analysis study where
  primary := .weighted (.propensity .ATE covs) .difference .mEstimation
  sensitivity := [
    ⟨_, .weighted (.propensity .ATE covs) .difference .bootstrap⟩,
    ⟨_, .weighted (.propensity .ATT covs) .difference .mEstimation⟩]

end Examples.Bleeding

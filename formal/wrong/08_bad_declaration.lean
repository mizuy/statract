import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 宣言の誤り: 入院日数を治療前の変数としているが、図ではクリップの子孫。
def badStudy : Study Var :=
  { study with baseline := hospital_days :: study.baseline, postTreatment := [] }

def bad : Analysis badStudy where
  primary := .weighted (.propensity .ATE { vars := [antithrombotic, size_mm, proximal] })
    .difference .mEstimation

import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 治療後の変数（入院日数）で調整している。
def bad : Covariates study :=
  { vars := [age, antithrombotic, size_mm, proximal, hospital_days] }

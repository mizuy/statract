import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 宣言は ATE。ATT の重みを主解析に使っている。
def bad : Analysis study where
  primary := .weighted (.propensity .ATT covs) .difference .mEstimation

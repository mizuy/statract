import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 宣言はリスク差。オッズ比を主解析にしている。
def bad : Analysis study where
  primary := .weighted (.propensity .ATE covs) .oddsRatio .mEstimation

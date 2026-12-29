import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 重みつきの推定に通常の分散を使っている。
def bad : Estimate study ⟨.ATE, .difference⟩ :=
  .weighted (.propensity .ATE covs) .difference .classical

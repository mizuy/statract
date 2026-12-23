import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 抗血栓薬を調整していない。クリップと出血の共通の原因が残る。
def bad : Covariates study := { vars := [size_mm, proximal] }

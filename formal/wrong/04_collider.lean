import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 高血圧は年齢と抗血栓薬の合流点。抗血栓薬の代わりに調整すると道が開く。
def bad : Covariates study := { vars := [hypertension, size_mm, proximal] }

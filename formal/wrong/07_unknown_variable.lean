import Examples.Bleeding
open StatCheck Examples.Bleeding Examples.Bleeding.Var

-- 宣言にない変数名を使っている。
def bad : Covariates study := { vars := [age, antithrombotic, size, proximal] }

/-
バックドア基準の判定が、この図で期待どおりに動くことの確認。ビルド時に検査される。
-/
import Examples.Bleeding

namespace Examples.Bleeding
open StatCheck Var

private def ok (z : List Var) : Bool := study.dag.backdoorOK clip bleed z

-- 通るもの
example : ok [antithrombotic, size_mm, proximal] = true := by decide
example : ok [age, antithrombotic, size_mm, proximal] = true := by decide
example : ok [age, male, antithrombotic, hypertension, size_mm, proximal] = true := by decide

-- 通らないもの
example : ok [] = false := by decide
example : ok [size_mm, proximal] = false := by decide
example : ok [age, size_mm, proximal] = false := by decide
-- 合流点（高血圧）だけを調整すると、年齢を通る道が開く
example : ok [hypertension, size_mm, proximal] = false := by decide
-- 治療の子孫
example : ok [antithrombotic, size_mm, proximal, hospital_days] = false := by decide

example : study.dag.descendants clip = [bleed, hospital_days] := by decide
example : study.wellFormed = true := by decide

end Examples.Bleeding

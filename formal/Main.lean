import StatCheck.Export
import Examples.Bleeding

/-- 検査を通った解析を JSON で出す。このファイルがビルドできること自体が、検査を通った証拠。 -/
def main : IO Unit :=
  IO.println (Examples.Bleeding.analysis.json).pretty

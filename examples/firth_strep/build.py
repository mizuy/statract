from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Fetch medicaldata::strep_tb (MRC streptomycin trial, 1948) and cache the analysis frame."""


import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import polars as pl
from support import ProjectPath, cache, snapshot_cache

project = ProjectPath(__file__)

RDATASETS_CSV = "https://vincentarelbundock.github.io/Rdatasets/csv/medicaldata/strep_tb.csv"
GITHUB_RDA = "https://raw.githubusercontent.com/higgi13425/medicaldata/master/data/strep_tb.rda"

ARM_ENUM = pl.Enum(["Control", "Streptomycin"])
CONDITION_ENUM = pl.Enum(["Good", "Fair", "Poor"])
TEMP_ENUM = pl.Enum(["98-98.9F", "99-99.9F", "100-100.9F", "100F+"])
ESR_ENUM = pl.Enum(["0-10", "11-20", "21-50", "51+"])


def _drop_rownames(df: pl.DataFrame) -> pl.DataFrame:
    first = df.columns[0]
    if first in {"", "rownames", "column_1"} or first.startswith("Unnamed"):
        return df.drop(first)
    return df


def _rscript(code: str, dest: Path) -> pl.DataFrame | None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    proc = subprocess.run([rscript, "--vanilla", "-e", code], check=False, capture_output=True, text=True)
    if proc.returncode != 0 or not dest.exists():
        return None
    return _drop_rownames(pl.read_csv(dest, null_values="NA", infer_schema_length=None))


def _fetch_via_package() -> pl.DataFrame | None:
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "strep_tb.csv"
        code = (
            "if (!requireNamespace('medicaldata', quietly=TRUE)) quit(status=2)\n"
            "data(strep_tb, package='medicaldata')\n"
            f"write.csv(strep_tb, file='{dest.as_posix()}', row.names=FALSE)\n"
        )
        return _rscript(code, dest)


def _fetch_via_url() -> pl.DataFrame | None:
    try:
        return _drop_rownames(pl.read_csv(RDATASETS_CSV, null_values="NA", infer_schema_length=None))
    except (OSError, pl.exceptions.PolarsError):
        return None


def _fetch_via_rda() -> pl.DataFrame | None:
    """The package's own .rda from GitHub, read by R."""
    with tempfile.TemporaryDirectory() as tmp:
        rda = Path(tmp) / "strep_tb.rda"
        try:
            urllib.request.urlretrieve(GITHUB_RDA, rda)
        except OSError:
            return None
        dest = Path(tmp) / "strep_tb.csv"
        code = f"load('{rda.as_posix()}')\nwrite.csv(strep_tb, file='{dest.as_posix()}', row.names=FALSE)\n"
        return _rscript(code, dest)


@snapshot_cache(project.snapshot / "strep_tb.parquet")
def load_snapshot() -> pl.DataFrame:
    """R `medicaldata::strep_tb`, else Rdatasets CSV, else the package .rda."""
    for fetch in (_fetch_via_package, _fetch_via_url, _fetch_via_rda):
        df = fetch()
        if df is not None:
            break
    else:
        raise RuntimeError("could not fetch strep_tb (needs R or network access to Rdatasets / GitHub)")
    needed = {"arm", "gender", "baseline_condition", "baseline_cavitation", "rad_num", "improved"}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"strep_tb snapshot missing columns: {sorted(missing)}")
    return df


@cache(project.cache / "build")
def build() -> dict[str, pl.DataFrame]:
    raw = load_snapshot()
    target = raw.select(
        pl.col("arm").cast(pl.String).cast(ARM_ENUM),
        pl.col("gender").cast(pl.String).alias("sex"),
        pl.col("baseline_condition").cast(pl.String).str.slice(2).cast(CONDITION_ENUM).alias("condition"),
        pl.col("baseline_temp").cast(pl.String).str.slice(2).cast(TEMP_ENUM).alias("temp_f"),
        pl.col("baseline_esr").cast(pl.String).str.slice(2).cast(ESR_ENUM).alias("esr"),
        (pl.col("baseline_cavitation").cast(pl.String) == "yes").alias("cavitation"),
        (pl.col("rad_num") == 1).alias("death"),
        pl.col("improved").cast(pl.Boolean),
    ).with_columns(
        (pl.col("condition") == "Poor").alias("poor"),
        pl.col("death").cast(pl.Int8).alias("death01"),
        pl.col("improved").cast(pl.Int8).alias("improved01"),
    )
    return {"raw": raw, "target": target}


if __name__ == "__main__":
    build()

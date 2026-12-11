from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Fetch survival::pbc (Mayo PBC trial) and cache the complete-case frame for the lasso Cox."""


import shutil
import subprocess
import tempfile
from pathlib import Path

import polars as pl
from support import ProjectPath, cache, snapshot_cache

project = ProjectPath(__file__)

RDATASETS_PBC = "https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbc.csv"

def _drop_rownames(df: pl.DataFrame) -> pl.DataFrame:
    first = df.columns[0]
    if first in {"", "rownames", "column_1"} or first.startswith("Unnamed"):
        return df.drop(first)
    return df


def _fetch_via_r() -> pl.DataFrame | None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "pbc.csv"
        code = (
            "if (!requireNamespace('survival', quietly=TRUE)) quit(status=2)\n"
            "data(pbc, package='survival')\n"
            f"write.csv(pbc, file='{dest.as_posix()}', row.names=FALSE)\n"
        )
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", code],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not dest.exists():
            return None
        return _drop_rownames(pl.read_csv(dest, null_values="NA"))


def _fetch_via_url() -> pl.DataFrame:
    return _drop_rownames(pl.read_csv(RDATASETS_PBC, null_values="NA"))


LABS = ["bili", "chol", "albumin", "copper", "alk.phos", "ast", "trig", "platelet", "protime"]
# Skewed labs go in on the log scale.
LOG_LABS = ["bili", "chol", "copper", "alk.phos", "ast", "trig", "protime"]


def _prepare(df: pl.DataFrame) -> pl.DataFrame:
    needed = {"id", "time", "status", "trt", "age", "sex", "ascites", "hepato", "spiders", "edema", "stage", *LABS}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"pbc snapshot missing columns: {sorted(missing)}")
    return df


@snapshot_cache(project.snapshot / "pbc.parquet")
def load_snapshot() -> pl.DataFrame:
    """R `survival::pbc`, else the public Rdatasets CSV. Not committed."""
    df = _fetch_via_r()
    if df is None:
        df = _fetch_via_url()
    return _prepare(df)


@cache(project.cache / "build")
def build() -> dict[str, pl.DataFrame]:
    raw = load_snapshot()
    trial = raw.filter(pl.col("trt").is_not_null())
    frame = trial.select(
        pl.col("time").cast(pl.Float64) / 365.25,
        # Death is the event; transplant is censored (as in Tibshirani 1997).
        (pl.col("status") == 2).alias("death"),
        pl.when(pl.col("trt") == 1).then(pl.lit("D-penicillamine")).otherwise(pl.lit("placebo")).alias("trt"),
        pl.col("age").cast(pl.Float64),
        pl.col("sex").cast(pl.String),
        (pl.col("ascites") == 1).alias("ascites"),
        (pl.col("hepato") == 1).alias("hepato"),
        (pl.col("spiders") == 1).alias("spiders"),
        pl.col("edema").cast(pl.Float64),
        pl.col("stage").cast(pl.Float64),
        *[pl.col(c).cast(pl.Float64).log().alias(f"log_{c.replace('.', '_')}") for c in LOG_LABS],
        pl.col("albumin").cast(pl.Float64),
        pl.col("platelet").cast(pl.Float64),
    )
    return {"trial": frame, "complete": frame.drop_nulls()}


if __name__ == "__main__":
    build()

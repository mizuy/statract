from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Fetch survival::cgd (gamma interferon trial, 13 centers, recurrent infections) and cache it."""


import shutil
import subprocess
import tempfile
from pathlib import Path

import polars as pl
from support import ProjectPath, cache, snapshot_cache

project = ProjectPath(__file__)

RDATASETS_CGD = "https://vincentarelbundock.github.io/Rdatasets/csv/survival/cgd.csv"

TREAT_ENUM = pl.Enum(["placebo", "rIFN-g"])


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
        dest = Path(tmp) / "cgd.csv"
        code = (
            "if (!requireNamespace('survival', quietly=TRUE)) quit(status=2)\n"
            "data(cgd, package='survival')\n"
            f"write.csv(cgd, file='{dest.as_posix()}', row.names=FALSE)\n"
        )
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", code],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not dest.exists():
            return None
        return _drop_rownames(pl.read_csv(dest))


def _fetch_via_url() -> pl.DataFrame:
    return _drop_rownames(pl.read_csv(RDATASETS_CGD))


def _prepare(df: pl.DataFrame) -> pl.DataFrame:
    needed = {"id", "center", "treat", "sex", "age", "inherit", "steroids", "propylac", "hos.cat",
              "tstart", "tstop", "status", "enum"}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"cgd snapshot missing columns: {sorted(missing)}")
    return df.select(
        pl.col("id").cast(pl.Int64),
        pl.col("center").cast(pl.String),
        pl.col("hos.cat").cast(pl.String).alias("region"),
        pl.col("treat").cast(pl.String).cast(TREAT_ENUM),
        pl.col("sex").cast(pl.String),
        pl.col("age").cast(pl.Float64),
        pl.col("inherit").cast(pl.String),
        (pl.col("steroids") == 1).alias("steroids"),
        (pl.col("propylac") == 1).alias("propylac"),
        pl.col("tstart").cast(pl.Float64),
        pl.col("tstop").cast(pl.Float64),
        (pl.col("status") == 1).alias("event"),
        pl.col("enum").cast(pl.Int64),
    )


@snapshot_cache(project.snapshot / "cgd.parquet")
def load_snapshot() -> pl.DataFrame:
    """R `survival::cgd` (counting-process form), else the public Rdatasets CSV. Not committed."""
    df = _fetch_via_r()
    if df is None:
        df = _fetch_via_url()
    return _prepare(df)


@cache(project.cache / "build")
def build() -> dict[str, pl.DataFrame]:
    episodes = load_snapshot()
    # One row per patient: the first episode (time to first serious infection).
    first = episodes.filter(pl.col("enum") == 1).drop("tstart", "enum").rename({"tstop": "time"})
    return {"episodes": episodes, "first": first}


if __name__ == "__main__":
    build()

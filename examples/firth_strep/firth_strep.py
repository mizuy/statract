from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Separation in a small RCT: maximum likelihood vs Firth logistic regression (MRC streptomycin trial)."""


import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import polars as pl
from support import ProjectPath, load_parquet_dir

from statract import (
    agg_category,
    fit_firth,
    fit_glm,
    plot_forest,
    write_tableone_artifacts,
)
from statract.report.artifacts import write_csv_companion

project = ProjectPath(__file__)
CACHE = project.cache
ANALYSIS_OUT = project.out

DEATH = "death01 ~ arm + poor"
IMPROVED = "improved01 ~ arm + condition"
LABELS = {
    "armStreptomycin": "Streptomycin (vs control)",
    "poorTRUE": "Poor condition (vs good or fair)",
    "conditionFair": "Fair condition (vs good)",
    "conditionPoor": "Poor condition (vs good)",
}
TABLEONE_PARAMS = {
    "Sex": ("sex", agg_category),
    "General condition": ("condition", agg_category),
    "Temperature (F)": ("temp_f", agg_category),
    "ESR (mm/h)": ("esr", agg_category),
    "Cavitation": ("cavitation", agg_category),
    "Death by 6 months": ("death", agg_category),
    "Improved on X-ray": ("improved", agg_category),
}


def _clear_out(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "figures").mkdir()
    return out


def _write_csv(out: Path, stem: str, frame: pl.DataFrame) -> None:
    path = out / f"{stem}.csv"
    frame.write_csv(path)
    write_csv_companion(path, csv_link_prefix=out.name)


def _compare(ml: pl.DataFrame, firth_profile: pl.DataFrame, firth_wald: pl.DataFrame) -> pl.DataFrame:
    """Log-odds scale: ML estimate and SE next to Firth's, with Wald and profile 95% limits."""
    a = ml.select("term", pl.col("estimate").alias("ml_estimate"), pl.col("std_error").alias("ml_se"),
                  pl.col("p_value").alias("ml_wald_p"))
    b = firth_wald.select("term", pl.col("estimate").alias("firth_estimate"), pl.col("std_error").alias("firth_se"),
                          pl.col("conf_low").alias("firth_wald_low"), pl.col("conf_high").alias("firth_wald_high"))
    c = firth_profile.select("term", pl.col("conf_low").alias("firth_profile_low"),
                             pl.col("conf_high").alias("firth_profile_high"),
                             pl.col("p_value").alias("firth_lr_p"))
    return a.join(b, on="term").join(c, on="term")


def _labeled(table: pl.DataFrame) -> pl.DataFrame:
    return table.with_columns(pl.col("term").replace(LABELS))


def main() -> None:
    out = _clear_out(ANALYSIS_OUT)
    cohort = load_parquet_dir(CACHE / "build")["target"]
    (out / "n.md").write_text(f"n = {cohort.height} patients; no rows dropped.\n", encoding="utf-8")

    write_tableone_artifacts(
        out, "table1", df=cohort, params=TABLEONE_PARAMS, hue="arm", add_all=True, add_pvalue=False
    )
    crosstab = (
        cohort.group_by("arm", "condition")
        .agg(n=pl.len(), deaths=pl.col("death").sum(), improved=pl.col("improved").sum())
        .sort("arm", "condition")
    )
    _write_csv(out, "crosstab", crosstab)

    # Maximum likelihood: the poor-condition coefficient runs off to infinity
    # (no deaths outside the poor group), and its Wald SE with it.
    ml = fit_glm(cohort, DEATH, family="binomial").tidy()
    firth = fit_firth(cohort, DEATH)
    firth_profile = firth.tidy()
    firth_wald = firth.tidy(method="wald")
    _write_csv(out, "death_compare", _compare(ml, firth_profile, firth_wald))
    or_table = firth.tidy(exponentiate=True).filter(pl.col("term") != "(Intercept)")
    _write_csv(out, "death_firth_or", or_table)
    _write_csv(out, "death_firth_glance", firth.glance())
    plot_forest(
        _labeled(or_table),
        out / "figures" / "death_forest.png",
        title="Firth logistic, death by 6 months (OR, profile 95% CI)",
        xlabel="Odds ratio",
        ratio=True,
        layout="table",
    )

    improved = fit_firth(cohort, IMPROVED)
    ml_improved = fit_glm(cohort, IMPROVED, family="binomial").tidy()
    _write_csv(out, "improved_compare", _compare(ml_improved, improved.tidy(), improved.tidy(method="wald")))
    improved_or = improved.tidy(exponentiate=True).filter(pl.col("term") != "(Intercept)")
    _write_csv(out, "improved_firth_or", improved_or)
    plot_forest(
        _labeled(improved_or),
        out / "figures" / "improved_forest.png",
        title="Firth logistic, improved on X-ray (OR, profile 95% CI)",
        xlabel="Odds ratio",
        ratio=True,
        layout="table",
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Lasso Cox for survival in primary biliary cholangitis (Mayo PBC trial): path, CV, and selection stability."""


import io
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from support import ProjectPath, flowchart, load_parquet_dir

from statract import (
    agg_category,
    agg_mean_sd,
    agg_median_iqr,
    cox_ph,
    cv_penalized,
    write_tableone_artifacts,
)
from statract.report.artifacts import mermaid_flowchart, write_csv_companion

project = ProjectPath(__file__)
CACHE = project.cache
ANALYSIS_OUT = project.out

PREDICTORS = [
    "trt", "age", "sex", "ascites", "hepato", "spiders", "edema", "stage",
    "log_bili", "log_chol", "albumin", "log_copper", "log_alk_phos", "log_ast", "log_trig", "platelet", "log_protime",
]
FORMULA = "Surv(time, death) ~ " + " + ".join(PREDICTORS)
SEED = 20261211
REPEATS = 50
TABLEONE_PARAMS = {
    "Age (years)": ("age", agg_mean_sd),
    "Sex": ("sex", agg_category),
    "Ascites": ("ascites", agg_category),
    "Hepatomegaly": ("hepato", agg_category),
    "Spiders": ("spiders", agg_category),
    "Edema (0, 0.5, 1)": ("edema", agg_category),
    "Histologic stage": ("stage", agg_category),
    "log bilirubin": ("log_bili", agg_mean_sd),
    "Albumin (g/dL)": ("albumin", agg_mean_sd),
    "log copper": ("log_copper", agg_mean_sd),
    "log prothrombin time": ("log_protime", agg_mean_sd),
    "Platelets": ("platelet", agg_median_iqr),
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


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out = _clear_out(ANALYSIS_OUT)
    data = load_parquet_dir(CACHE / "build")
    trial: pl.DataFrame = data["trial"]
    cohort: pl.DataFrame = data["complete"]

    buf = io.StringIO()
    flowchart(
        trial,
        {"-Missing cholesterol, copper, triglycerides or platelets": pl.any_horizontal(
            pl.col(c).is_null() for c in PREDICTORS)},
        out=buf,
    )
    (out / "mermaid_flowchart.md").write_text(
        mermaid_flowchart(buf.getvalue(), final_label="Analysis set"), encoding="utf-8"
    )
    write_tableone_artifacts(
        out, "table1", df=cohort, params=TABLEONE_PARAMS, hue="trt", add_all=True, add_pvalue=False
    )

    # One 10-fold CV with fixed folds; the path is the full-data path.
    cv = cv_penalized(cohort, FORMULA, family="cox", n_folds=10, seed=SEED)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    cv.fit.plot(ax=left)
    left.axvline(np.log(cv.lambda_min), linestyle="--", color="gray", linewidth=0.8)
    left.axvline(np.log(cv.lambda_1se), linestyle="--", color="gray", linewidth=0.8)
    left.set_title("Lasso Cox coefficient path")
    cv.plot(ax=right)
    right.set_title("10-fold CV partial-likelihood deviance")
    fig.tight_layout()
    _save(fig, out / "figures" / "path_cv.png")
    _write_csv(out, "cv_table", cv.table())

    coef = pl.DataFrame(
        {
            "term": cv.fit.coef_names,
            "lambda_min": cv.coef("min"),
            "lambda_1se": cv.coef("1se"),
        }
    ).with_columns(
        hr_min=pl.col("lambda_min").exp(),
        hr_1se=pl.col("lambda_1se").exp(),
    )
    full = cox_ph(cohort, FORMULA).tidy(exponentiate=True).select(
        "term", pl.col("estimate").alias("hr_full_cox"), pl.col("p_value").alias("p_full_cox")
    )
    coef = coef.join(full, on="term", how="left")
    _write_csv(out, "coefficients", coef)
    (out / "lambda.md").write_text(
        f"lambda.min = {cv.lambda_min:.4g} ({int(cv.nzero[cv.index_min])} terms), "
        f"lambda.1se = {cv.lambda_1se:.4g} ({int(cv.nzero[cv.index_1se])} terms)\n",
        encoding="utf-8",
    )

    # The same procedure on bootstrap samples of the patients: how often is each term kept?
    rng = np.random.default_rng(SEED)
    kept_min = np.zeros(len(cv.fit.coef_names))
    kept_1se = np.zeros(len(cv.fit.coef_names))
    for r in range(REPEATS):
        sample = cohort[rng.integers(0, cohort.height, cohort.height).tolist()]
        again = cv_penalized(sample, FORMULA, family="cox", n_folds=10, seed=SEED + 1 + r)
        kept_min += again.coef("min") != 0
        kept_1se += again.coef("1se") != 0
    stability = pl.DataFrame(
        {"term": cv.fit.coef_names, "share_min": kept_min / REPEATS, "share_1se": kept_1se / REPEATS}
    ).sort("share_1se", "share_min", descending=True)
    _write_csv(out, "stability", stability)
    fig, ax = plt.subplots(figsize=(6, 5))
    y = np.arange(stability.height)[::-1]
    ax.barh(y + 0.2, stability["share_min"], height=0.4, label="lambda.min", color="#868686")
    ax.barh(y - 0.2, stability["share_1se"], height=0.4, label="lambda.1se", color="#0073C2")
    ax.set_yticks(y, stability["term"].to_list())
    ax.set_xlabel(f"Share of {REPEATS} bootstrap samples that keep the term")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "figures" / "stability.png")


if __name__ == "__main__":
    main()

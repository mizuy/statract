from __future__ import annotations

import sys
from pathlib import Path as _ExamplesPath

_EXAMPLES = _ExamplesPath(__file__).resolve().parents[1]
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

"""Cox models with random effects (frailty): centers and recurrent infections in the CGD trial."""


import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from scipy import stats
from support import ProjectPath, load_parquet_dir

from statract import (
    agg_category,
    agg_mean_sd,
    cox_mixed,
    cox_ph,
    plot_forest,
    plot_survival,
    write_tableone_artifacts,
)
from statract.report.artifacts import write_csv_companion

project = ProjectPath(__file__)
CACHE = project.cache
ANALYSIS_OUT = project.out

X = "treat + age + inherit + steroids"
LABELS = {
    "treatrIFN-g": "rIFN-g (vs placebo)",
    "age": "Age (per year)",
    "inheritautosomal": "Autosomal (vs X-linked)",
    "steroidsTRUE": "Steroids at entry",
}
TABLEONE_PARAMS = {
    "Age (years)": ("age", agg_mean_sd),
    "Sex": ("sex", agg_category),
    "Inheritance": ("inherit", agg_category),
    "Steroids at entry": ("steroids", agg_category),
    "Prophylactic antibiotics": ("propylac", agg_category),
    "Region": ("region", agg_category),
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


def _row(model: str, fit, term: str = "treatrIFN-g") -> dict[str, object]:
    t = fit.tidy(exponentiate=True).filter(pl.col("term") == term).row(0, named=True)
    return {
        "model": model,
        "hr": t["estimate"],
        "conf_low": t["conf_low"],
        "conf_high": t["conf_high"],
        "se_log_hr": t["std_error"],
        "p_value": t["p_value"],
    }


def _frailty_lr(mixed, cox) -> dict[str, float]:
    """LR test of a frailty variance of 0: integrated vs Cox partial likelihood.

    The null value is on the boundary, so the p value is half that of chi-square(1).
    """
    stat = max(2.0 * (mixed.log_likelihood - cox.log_likelihood), 0.0)
    return {"lr_statistic": stat, "p_value": 0.5 * float(stats.chi2.sf(stat, 1))}


def main() -> None:
    out = _clear_out(ANALYSIS_OUT)
    data = load_parquet_dir(CACHE / "build")
    first: pl.DataFrame = data["first"]
    episodes: pl.DataFrame = data["episodes"]
    (out / "n.md").write_text(
        f"{first.height} patients in {first['center'].n_unique()} centers; "
        f"{int(first['event'].sum())} first infections; "
        f"{episodes.height} at-risk intervals with {int(episodes['event'].sum())} infections in all. "
        "No rows dropped.\n",
        encoding="utf-8",
    )
    write_tableone_artifacts(
        out, "table1", df=first, params=TABLEONE_PARAMS, hue="treat", add_all=True, add_pvalue=False
    )
    _write_csv(
        out,
        "centers",
        first.group_by("center").agg(n=pl.len(), first_infections=pl.col("event").sum()).sort("n", descending=True),
    )

    ax = plot_survival(first, time="time", status="event", hue="treat", time_step=100)
    ax.set_xlabel("Days from randomization")
    ax.set_ylabel("Free of serious infection")
    ax.figure.savefig(out / "figures" / "km_first.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)

    # A. First infection, patients nested in 13 centers.
    cox_first = cox_ph(first, f"Surv(time, event) ~ {X}")
    center = cox_mixed(first, f"Surv(time, event) ~ {X} + (1 | center)")
    _write_csv(out, "first_variance", center.variance_table())
    _write_csv(
        out,
        "first_compare",
        pl.DataFrame([_row("Cox", cox_first), _row("Cox + (1 | center)", center)]),
    )
    _write_csv(out, "first_frailty_test", pl.DataFrame([_frailty_lr(center, cox_first)]))

    # B. Recurrent infections (counting process), several rows per patient.
    ag = cox_ph(episodes, f"Surv(tstart, tstop, event) ~ {X}")
    ag_robust = cox_ph(episodes, f"Surv(tstart, tstop, event) ~ {X} + cluster(id)")
    patient = cox_mixed(episodes, f"Surv(tstart, tstop, event) ~ {X} + (1 | id)")
    both = cox_mixed(episodes, f"Surv(tstart, tstop, event) ~ {X} + (1 | center) + (1 | id)")
    _write_csv(
        out,
        "recurrent_compare",
        pl.DataFrame(
            [
                _row("Andersen-Gill, model-based SE", ag),
                _row("Andersen-Gill + cluster(id)", ag_robust),
                _row("Cox + (1 | id)", patient),
                _row("Cox + (1 | center) + (1 | id)", both),
            ]
        ),
    )
    _write_csv(
        out,
        "recurrent_variance",
        pl.concat(
            [
                patient.variance_table().select(pl.lit("Cox + (1 | id)").alias("model"), "group", "variance", "std_dev"),
                both.variance_table().select(
                    pl.lit("Cox + (1 | center) + (1 | id)").alias("model"), "group", "variance", "std_dev"
                ),
            ]
        ),
    )
    _write_csv(out, "recurrent_frailty_test", pl.DataFrame([_frailty_lr(patient, ag)]))
    tidy = patient.tidy(exponentiate=True)
    _write_csv(out, "recurrent_tidy", tidy)
    plot_forest(
        tidy.with_columns(pl.col("term").replace(LABELS)),
        out / "figures" / "recurrent_forest.png",
        title="Recurrent infections, Cox with patient frailty (HR)",
        xlabel="Hazard ratio",
        ratio=True,
        layout="table",
    )


if __name__ == "__main__":
    main()

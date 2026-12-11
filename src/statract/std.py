"""Standard outputs from a TOML spec: Table One, Kaplan–Meier, regression, propensity scores, histograms.

``python -m statract.std std.toml`` reads the spec, the data under
``$STUDYDATA/$KAGE_STUDY/``, and writes into ``$KAGE_OUT`` (``kage run`` sets all three).

The spec holds no code, only data paths, column names and a few options. This is what lets
kagegate run a changed spec without a new approval: the code that makes the outputs is this
module, and it only writes aggregates. A figure always comes with a CSV of the counts behind
it (``<name>.csv`` next to ``<name>.webp``), so the gate can check the figure through its
table.

```toml
version = 1

[tableone.baseline]                       # -> baseline.csv, baseline.md
data = "cache/build/patients.parquet"     # relative to STUDYDATA/<study>/
by = "arm"                                # optional group column
rows = ["age", "sex", { column = "stage", agg = "category_np", label = "Stage" }]
add_all = false
add_pvalue = false
add_smd = false

[km.os]                                   # -> os.webp, os.csv (n, events, number at risk)
data = "cache/build/patients.parquet"
time = "os_years"
event = "os_event"                        # bool or 0/1
by = "arm"                                # optional
cdf = false                               # cumulative incidence instead of survival
xmax = 5.0                                # optional
time_step = 1.0                           # optional
xlabel = "Years"
ylabel = "Overall survival"
# cause = 1                               # competing risks: event holds cause codes (0 = censored)

[model.cox_os]                            # -> cox_os.csv (HR, CI, p, n, events), cox_os.webp (forest)
type = "cox"                              # "cox", "logistic" or "fine_gray"
data = "cache/build/patients.parquet"
time = "os_years"                         # cox
event = "os_event"                        # cox
# outcome = "complication"                # logistic: bool or 0/1
predictors = ["age", "sex", "arm"]
forest = true                             # default true
xlabel = "Hazard ratio"
# splines = ["age"]                       # restricted cubic spline for these numeric predictors
# knots = 4                               # 3 to 7; each spline also writes cox_os_age.csv and .webp

[model.relapse]                           # -> relapse.csv, relapse.webp (subdistribution HR)
type = "fine_gray"                        # competing risks: event holds cause codes (0 = censored)
data = "cache/build/patients.parquet"
time = "years"
event = "status"
cause = 1                                 # default 1
predictors = ["age", "arm"]

[ps.psm]                                  # -> psm.csv (SMD before and after), psm.webp (Love plot),
data = "cache/build/patients.parquet"     #    psm_n.csv (n and effective n per arm)
treatment = "arm"                         # bool or 0/1, or a column with `treated`
treated = "B"                             # optional: this value is the treated arm
covariates = ["age", "sex", "stage"]
method = "match"                          # "match" (1:1 nearest, logit caliper) or "iptw"
caliper = 0.2                             # match: SDs of the logit of the score (default 0.2)
# estimand = "ATE"                        # iptw: "ATE" (default), "ATT" or "ATO"; match is ATT
time = "os_years"                         # optional outcome -> psm_effect.csv:
event = "os_event"                        #   time + event: Cox HR; outcome (bool or 0/1): OR

[hist.age]                                # -> age.webp, age.csv (counts per bin)
data = "cache/build/patients.parquet"
column = "age"
by = "arm"                                # optional
bins = 20                                 # 2 to 50; edges are rounded, from the 1st to 99th percentile;
                                          # sparse end bins are folded in (the ends hold the tails)
```

Refused before anything is written: identifier-like columns, more than ``MAX_GROUPS``
groups or levels of a categorical predictor, a group or level (or the whole data) with
fewer than ``k`` rows (``$KAGE_K``, default 10). A spline needs ``20 * k`` rows, so the
curve, drawn from the 5th to the 95th percentile, has at least ``k`` rows beyond each end.
Propensity outputs need ``k`` rows in each arm before and after matching. They write no
per-row values (scores, weights, or pairs).
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import polars as pl

DEFAULT_K = 10
MAX_GROUPS = 12
KINDS = ("tableone", "km", "model", "ps", "hist")
MODEL_TYPES = ("cox", "logistic", "fine_gray")
ESTIMANDS = ("ATE", "ATT", "ATO")
SPLINE_ROWS = 20  # a spline needs SPLINE_ROWS * k rows: k beyond each end of the 5th-95th curve
CURVE_POINTS = 50
MAX_BINS = 50
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
DATA_SUFFIXES = (".parquet", ".csv")
# Same idea as kagegate's check: column names that look like identifiers.
ID_COLUMN = re.compile(
    r"(^|[_\s.-])(id|uid|pid|mrn|patient_?id|patientid|hid|(?:patient|full|first|last|given|family|kana|kanji)_?name|氏名|患者名|患者id|カルテ|生年月日|dob|birth)"
    r"($|[_\s.-])",
    re.IGNORECASE,
)
AGGS = (
    "mean_sd", "median_range", "median_iqr", "range", "median", "category", "category_n",
    "category_np", "category_p", "category_pnn", "ratio_np", "ratio", "ratio_n", "ratio_pnn",
    "count", "nunique",
)
_TABLEONE_KEYS = {"data", "by", "rows", "add_all", "add_pvalue", "add_smd"}
_ROW_KEYS = {"column", "agg", "label"}
_KM_KEYS = {"data", "time", "event", "by", "cdf", "cause", "xmax", "time_step", "xlabel", "ylabel"}
_MODEL_KEYS = {"type", "data", "time", "event", "cause", "outcome", "predictors", "forest", "xlabel",
               "splines", "knots"}
_PS_KEYS = {"data", "treatment", "treated", "covariates", "method", "estimand", "caliper",
            "outcome", "time", "event", "xlabel"}
_HIST_KEYS = {"data", "column", "by", "bins", "xlabel"}


class SpecError(ValueError):
    """The spec is malformed, or an output would not be safe to write."""


@dataclass(frozen=True)
class Output:
    kind: str
    name: str
    options: dict[str, Any]


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise SpecError(f"{where} must be a non-empty string")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise SpecError(f"{where} must be true or false")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise SpecError(f"{where} must be a positive number")
    return float(value)


def _column(value: Any, where: str) -> str:
    name = _str(value, where)
    if ID_COLUMN.search(name):
        raise SpecError(f"{where}: {name!r} looks like an identifier")
    return name


def _data_path(value: Any, where: str) -> str:
    p = Path(_str(value, where))
    if p.is_absolute() or ".." in p.parts or p.suffix.lower() not in DATA_SUFFIXES:
        raise SpecError(f"{where}: a relative .parquet or .csv path without '..'")
    return p.as_posix()


def parse_spec(data: dict) -> list[Output]:
    """Validate the spec. Values are never read here, only names and options."""
    unknown = set(data) - {"version", *KINDS}
    if unknown:
        raise SpecError(f"unknown top-level keys: {sorted(unknown)}")
    if data.get("version") != 1:
        raise SpecError("version = 1 is required")
    outputs: list[Output] = []
    seen: set[str] = set()
    for kind in KINDS:
        tables = data.get(kind, {})
        if not isinstance(tables, dict):
            raise SpecError(f"[{kind}.<name>] tables expected")
        for name, t in tables.items():
            where = f"{kind}.{name}"
            if not NAME.match(name):
                raise SpecError(f"{where}: names use letters, digits, '_' and '-'")
            if name in seen:
                raise SpecError(f"{where}: name used twice (outputs share one folder)")
            seen.add(name)
            if not isinstance(t, dict):
                raise SpecError(f"{where} must be a table")
            parse = {"tableone": _tableone, "km": _km, "model": _model, "ps": _ps, "hist": _hist}[kind]
            outputs.append(Output(kind, name, parse(t, where)))
    if not outputs:
        raise SpecError("the spec defines no outputs")
    return outputs


def _tableone(t: dict, where: str) -> dict[str, Any]:
    unknown = set(t) - _TABLEONE_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    raw_rows = t.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise SpecError(f"{where}.rows must be a non-empty list")
    rows: list[tuple[str, str, str | None]] = []
    for i, r in enumerate(raw_rows):
        w = f"{where}.rows[{i}]"
        if isinstance(r, str):
            rows.append((_column(r, w), r, None))
            continue
        if not isinstance(r, dict) or set(r) - _ROW_KEYS or "column" not in r:
            raise SpecError(f"{w}: a column name or {{ column, agg, label }}")
        col = _column(r["column"], f"{w}.column")
        agg = r.get("agg")
        if agg is not None and agg not in AGGS:
            raise SpecError(f"{w}.agg: one of {', '.join(AGGS)}")
        rows.append((col, _str(r.get("label", col), f"{w}.label"), agg))
    labels = [label for _, label, _ in rows]
    if len(set(labels)) != len(labels):
        raise SpecError(f"{where}.rows: labels must be unique")
    return {
        "data": _data_path(t.get("data"), f"{where}.data"),
        "by": _column(t["by"], f"{where}.by") if "by" in t else None,
        "rows": rows,
        **{k: _bool(t.get(k, False), f"{where}.{k}") for k in ("add_all", "add_pvalue", "add_smd")},
    }


def _km(t: dict, where: str) -> dict[str, Any]:
    unknown = set(t) - _KM_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    cause = t.get("cause")
    if cause is not None:
        cause = _cause(cause, f"{where}.cause")
    cdf = cause is not None or _bool(t.get("cdf", False), f"{where}.cdf")
    return {
        "data": _data_path(t.get("data"), f"{where}.data"),
        "time": _column(t.get("time"), f"{where}.time"),
        "event": _column(t.get("event"), f"{where}.event"),
        "by": _column(t["by"], f"{where}.by") if "by" in t else None,
        "cdf": cdf,
        "cause": cause,
        "xmax": _number(t["xmax"], f"{where}.xmax") if "xmax" in t else None,
        "time_step": _number(t["time_step"], f"{where}.time_step") if "time_step" in t else None,
        "xlabel": _str(t.get("xlabel", "Time"), f"{where}.xlabel"),
        "ylabel": _str(t.get("ylabel", "Cumulative incidence" if cdf else "Survival"),
                       f"{where}.ylabel"),
    }


def _cause(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SpecError(f"{where} must be a cause code (1, 2, ...)")
    return value


def _columns(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise SpecError(f"{where} must be a non-empty list")
    names = [_column(v, where) for v in value]
    if len(set(names)) != len(names):
        raise SpecError(f"{where}: listed twice")
    return names


_XLABELS = {"cox": "Hazard ratio", "logistic": "Odds ratio", "fine_gray": "Subdistribution hazard ratio"}


def _model(t: dict, where: str) -> dict[str, Any]:
    unknown = set(t) - _MODEL_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    kind = t.get("type")
    if kind not in MODEL_TYPES:
        raise SpecError(f"{where}.type must be one of {', '.join(MODEL_TYPES)}")
    opt: dict[str, Any] = {
        "type": kind,
        "data": _data_path(t.get("data"), f"{where}.data"),
        "predictors": _columns(t.get("predictors"), f"{where}.predictors"),
        "forest": _bool(t.get("forest", True), f"{where}.forest"),
        "xlabel": _str(t.get("xlabel", _XLABELS[kind]), f"{where}.xlabel"),
    }
    if kind in ("cox", "fine_gray"):
        if "outcome" in t:
            raise SpecError(f"{where}: {kind} takes time and event, not outcome")
        opt["time"] = _column(t.get("time"), f"{where}.time")
        opt["event"] = _column(t.get("event"), f"{where}.event")
    else:
        if "time" in t or "event" in t:
            raise SpecError(f"{where}: logistic takes outcome, not time and event")
        opt["outcome"] = _column(t.get("outcome"), f"{where}.outcome")
    if kind == "fine_gray":
        opt["cause"] = _cause(t.get("cause", 1), f"{where}.cause")
    elif "cause" in t:
        raise SpecError(f"{where}: cause is for type = 'fine_gray'")
    splines = t.get("splines", [])
    opt["splines"] = _columns(splines, f"{where}.splines") if splines else []
    missing = [c for c in opt["splines"] if c not in opt["predictors"]]
    if missing:
        raise SpecError(f"{where}.splines: not in predictors: {', '.join(missing)}")
    if opt["splines"] and kind == "fine_gray":
        raise SpecError(f"{where}.splines: not available for fine_gray")
    knots = t.get("knots", 4)
    if isinstance(knots, bool) or not isinstance(knots, int) or not 3 <= knots <= 7:
        raise SpecError(f"{where}.knots must be an integer from 3 to 7")
    if "knots" in t and not opt["splines"]:
        raise SpecError(f"{where}.knots needs splines")
    opt["knots"] = knots
    return opt


def _ps(t: dict, where: str) -> dict[str, Any]:
    unknown = set(t) - _PS_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    method = t.get("method", "match")
    if method not in ("match", "iptw"):
        raise SpecError(f"{where}.method must be 'match' or 'iptw'")
    estimand = t.get("estimand", "ATT" if method == "match" else "ATE")
    if estimand not in ESTIMANDS or (method == "match" and estimand != "ATT"):
        raise SpecError(f"{where}.estimand: 'ATE', 'ATT' or 'ATO' for iptw; matching estimates 'ATT'")
    if "caliper" in t and method != "match":
        raise SpecError(f"{where}.caliper is for method = 'match'")
    treated = t.get("treated")
    if treated is not None and (isinstance(treated, bool) or not isinstance(treated, (str, int))):
        raise SpecError(f"{where}.treated must be a string or an integer")
    opt: dict[str, Any] = {
        "data": _data_path(t.get("data"), f"{where}.data"),
        "treatment": _column(t.get("treatment"), f"{where}.treatment"),
        "treated": treated,
        "covariates": _columns(t.get("covariates"), f"{where}.covariates"),
        "method": method,
        "estimand": estimand,
        "caliper": _number(t.get("caliper", 0.2), f"{where}.caliper"),
        "outcome": None,
        "time": None,
        "event": None,
    }
    if opt["treatment"] in opt["covariates"]:
        raise SpecError(f"{where}.covariates: the treatment is not a covariate")
    if "outcome" in t and ("time" in t or "event" in t):
        raise SpecError(f"{where}: an outcome, or time and event, not both")
    if "outcome" in t:
        opt["outcome"] = _column(t["outcome"], f"{where}.outcome")
    elif "time" in t or "event" in t:
        opt["time"] = _column(t.get("time"), f"{where}.time")
        opt["event"] = _column(t.get("event"), f"{where}.event")
    opt["xlabel"] = _str(t.get("xlabel", "Absolute standardized mean difference"), f"{where}.xlabel")
    return opt


def _hist(t: dict, where: str) -> dict[str, Any]:
    unknown = set(t) - _HIST_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    bins = t.get("bins", 20)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= MAX_BINS:
        raise SpecError(f"{where}.bins must be an integer from 2 to {MAX_BINS}")
    column = _column(t.get("column"), f"{where}.column")
    return {
        "data": _data_path(t.get("data"), f"{where}.data"),
        "column": column,
        "by": _column(t["by"], f"{where}.by") if "by" in t else None,
        "bins": bins,
        "xlabel": _str(t.get("xlabel", column), f"{where}.xlabel"),
    }


def load_spec(path: str | Path) -> list[Output]:
    with Path(path).open("rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise SpecError(f"{path}: {e}") from e
    return parse_spec(data)


# --- running -----------------------------------------------------------------


def _read(base: Path, rel: str, columns: list[str]) -> pl.DataFrame:
    path = base / rel
    if not path.is_file():
        raise SpecError(f"data file {rel} not found")
    lf = pl.scan_parquet(path) if path.suffix.lower() == ".parquet" else pl.scan_csv(path)
    names = lf.collect_schema().names()
    missing = [c for c in columns if c not in names]
    if missing:
        raise SpecError(f"{rel}: no column(s) {', '.join(missing)}")
    return lf.select(columns).collect()


def _check_groups(df: pl.DataFrame, by: str | None, k: int, where: str) -> pl.DataFrame:
    """Drop rows with a null group; refuse small or too many groups. No values in messages."""
    if by is not None:
        df = df.filter(pl.col(by).is_not_null())
        sizes = df.group_by(by).len()["len"]
        if sizes.len() > MAX_GROUPS:
            raise SpecError(f"{where}: {by!r} has more than {MAX_GROUPS} groups")
        if sizes.len() and int(sizes.min()) < k:
            raise SpecError(f"{where}: a group of {by!r} has fewer than {k} rows")
    if df.height < k:
        raise SpecError(f"{where}: fewer than {k} rows")
    return df


def write_tableone(o: Output, base: Path, out: Path, k: int) -> list[Path]:
    from .report.markdown import github_markdown_table_from_polars
    from .tableone.table import tableone_raw

    opt = o.options
    cols = list(dict.fromkeys([c for c, _, _ in opt["rows"]] + ([opt["by"]] if opt["by"] else [])))
    df = _check_groups(_read(base, opt["data"], cols), opt["by"], k, f"tableone.{o.name}")
    params = {label: (col, agg) for col, label, agg in opt["rows"]}
    table = tableone_raw(df, params, hue=opt["by"], add_all=opt["add_all"],
                         add_pvalue=opt["add_pvalue"], add_smd=opt["add_smd"])
    csv_path, md_path = out / f"{o.name}.csv", out / f"{o.name}.md"
    table.write_csv(csv_path)
    md_path.write_text(github_markdown_table_from_polars(table, max_rows=None), encoding="utf-8")
    return [csv_path, md_path]


def _as_bool(df: pl.DataFrame, column: str, where: str) -> pl.Expr:
    dtype = df.schema[column]
    if dtype == pl.Boolean:
        return pl.col(column)
    if dtype.is_integer() and set(df[column].drop_nulls().unique().to_list()) <= {0, 1}:
        return pl.col(column).cast(pl.Boolean)
    raise SpecError(f"{where} must be bool or 0/1")


def _check_levels(df: pl.DataFrame, columns: list[str], k: int, where: str) -> None:
    """Categorical predictors: at most MAX_GROUPS levels, each with at least k rows."""
    for c in columns:
        dtype = df.schema[c]
        if dtype.is_numeric() and dtype != pl.Boolean:
            continue
        sizes = df.group_by(c).len()["len"]
        if sizes.len() > MAX_GROUPS:
            raise SpecError(f"{where}: {c!r} has more than {MAX_GROUPS} levels")
        if int(sizes.min()) < k:
            raise SpecError(f"{where}: a level of {c!r} has fewer than {k} rows")


def _save(fig: Any, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, format="webp", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 80})
    plt.close(fig)


def km_ticks(time_max: float, xmax: float | None, time_step: float | None):
    """(axis end, step, ticks) shared by the figure and its table of numbers at risk."""
    import numpy as np

    from .viz.km import default_at_risk_xticks

    axis_max = time_max if xmax is None else xmax
    if time_step is None:
        default = default_at_risk_xticks(axis_max)
        time_step = float(default[1] - default[0]) if len(default) > 1 else max(axis_max, 1.0)
    ticks = np.arange(0.0, axis_max + time_step * 0.01, time_step)
    return axis_max, time_step, ticks


def write_km(o: Output, base: Path, out: Path, k: int) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")

    from .viz.km import plot_survival

    opt = o.options
    time, event, by = opt["time"], opt["event"], opt["by"]
    cols = [time, event] + ([by] if by else [])
    df = _read(base, opt["data"], cols).filter(pl.col(time).is_not_null() & pl.col(event).is_not_null())
    where = f"km.{o.name}"
    dtype = df.schema[event]
    cause = opt["cause"]
    if cause is not None:
        if not dtype.is_integer():
            raise SpecError(f"{where}.event must hold integer cause codes with cause =")
        is_event = pl.col(event) == cause
    else:
        df = df.with_columns(_as_bool(df, event, f"{where}.event"))
        is_event = pl.col(event)
    if not df.schema[time].is_numeric():
        raise SpecError(f"{where}.time must be numeric (for example years)")
    df = _check_groups(df, by, k, where)

    axis_max, step, ticks = km_ticks(float(df[time].max()), opt["xmax"], opt["time_step"])
    groups = (df.group_by(by, maintain_order=True).len().sort(by)[by].to_list() if by else [None])
    rows: list[dict[str, Any]] = []
    for g in groups:
        part = df if g is None else df.filter(pl.col(by) == g)
        n, events = part.height, int(part.select(is_event.sum()).item())
        t = part[time]
        for x in ticks:
            rows.append({"group": "All" if g is None else str(g), "n": n, "events": events,
                         "time": float(x), "n_at_risk": int((t >= x).sum())})
    csv_path, fig_path = out / f"{o.name}.csv", out / f"{o.name}.webp"
    pl.DataFrame(rows).write_csv(csv_path)

    ax = plot_survival(df, time=time, status=event, hue=by, cdf=opt["cdf"], cause=cause,
                       xmax=axis_max, time_step=step)
    ax.set_xlabel(opt["xlabel"])
    ax.set_ylabel(opt["ylabel"])
    _save(ax.figure, fig_path)
    return [fig_path, csv_path]


def _quote(name: str) -> str:
    return "`" + name.replace("\\", "\\\\").replace("`", "\\`") + "`"


def _forest(table: pl.DataFrame, path: Path, xlabel: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    from .viz.forest import plot_forest

    _save(plot_forest(table, ratio=True, xlabel=xlabel), path)
    return path


def write_model(o: Output, base: Path, out: Path, k: int) -> list[Path]:
    opt = o.options
    where = f"model.{o.name}"
    preds, kind = opt["predictors"], opt["type"]
    ys = [opt["time"], opt["event"]] if kind in ("cox", "fine_gray") else [opt["outcome"]]
    cols = list(dict.fromkeys(ys + preds))
    df = _read(base, opt["data"], cols).drop_nulls(cols)
    yname = ys[-1]
    if kind == "fine_gray":
        if not df.schema[yname].is_integer():
            raise SpecError(f"{where}.event must hold integer cause codes (0 = censored)")
        events = int((df[yname] == opt["cause"]).sum())
    else:
        df = df.with_columns(_as_bool(df, yname, f"{where}.{'event' if kind == 'cox' else 'outcome'}"))
        events = int(df[yname].sum())
    if df.height < k:
        raise SpecError(f"{where}: fewer than {k} rows")
    _check_levels(df, preds, k, where)
    splines = opt["splines"]
    for c in splines:
        if not df.schema[c].is_numeric() or df.schema[c] == pl.Boolean:
            raise SpecError(f"{where}.splines: {c!r} must be numeric")
    if splines and df.height < SPLINE_ROWS * k:
        raise SpecError(f"{where}: a spline needs at least {SPLINE_ROWS * k} rows")
    terms = {c: f"rcs({_quote(c)}, {opt['knots']})" for c in splines}
    rhs = " + ".join(terms.get(c, _quote(c)) for c in preds)
    if kind == "cox":
        from .surv.cox import cox_ph

        fit = cox_ph(df, f"Surv({_quote(opt['time'])}, {_quote(yname)}) ~ {rhs}")
    elif kind == "logistic":
        from .models.fit import fit_glm

        fit = fit_glm(df, f"{_quote(yname)} ~ {rhs}", family="binomial")
    else:
        from .surv.competing import fine_gray_regression

        fit = fine_gray_regression(df, f"Surv({_quote(opt['time'])}, {_quote(yname)}) ~ {rhs}",
                                   cause=opt["cause"])
    terms = _spline_labels(fit, splines)
    tidy = fit.tidy(exponentiate=True).filter(pl.col("term") != "(Intercept)")
    for term in terms.values():
        tidy = tidy.filter(~pl.col("term").str.starts_with(term))
    tidy = (tidy.select("term", "estimate", "conf_low", "conf_high", "p_value")
            .with_columns(n=pl.lit(df.height), events=pl.lit(events)))
    csv_path = out / f"{o.name}.csv"
    tidy.write_csv(csv_path)
    written = [csv_path]
    if opt["forest"] and tidy.height:
        written.insert(0, _forest(tidy.drop("n", "events"), out / f"{o.name}.webp", opt["xlabel"]))
    for c, term in terms.items():
        written += _write_spline(fit, df, c, term, out / f"{o.name}_{c}", opt["xlabel"], events)
    return written


def _spline_labels(fit: Any, columns: list[str]) -> dict[str, str]:
    """Column -> the spline term's label in the fit (the formula parser drops simple backticks)."""
    from .models.formula import Basis, _columns_in

    computed = fit.design.computed or {}
    return {c: next(label for label, expr in computed.items()
                    if isinstance(expr, Basis) and _columns_in(expr) == [c]) for c in columns}


def _write_spline(fit: Any, df: pl.DataFrame, column: str, term: str, stem: Path, ylabel: str,
                  events: int) -> list[Path]:
    """Ratio against the median, from the 5th to the 95th percentile, with the Wald tests."""
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np

    from .models.effects import spline_effect, spline_test
    from .viz.effect import plot_spline_effect

    lo, mid, hi = (float(df[column].quantile(q)) for q in (0.05, 0.5, 0.95))
    grid = np.linspace(lo, hi, CURVE_POINTS)
    curve = spline_effect(fit, df, column, at=grid, reference=mid, exponentiate=True)
    tests = {r["part"]: r["p_value"] for r in spline_test(fit, term).iter_rows(named=True)}
    table = (curve.select(pl.col(column).alias("x"), "estimate", "conf_low", "conf_high")
             .with_columns(reference=pl.lit(mid), p_overall=pl.lit(tests["overall"]),
                           p_nonlinear=pl.lit(tests.get("nonlinear")), n=pl.lit(df.height),
                           events=pl.lit(events)))
    csv_path, fig_path = stem.with_suffix(".csv"), stem.with_suffix(".webp")
    table.write_csv(csv_path)
    ax = plot_spline_effect(curve, column, ratio=True, ylabel=f"{ylabel} (vs {mid:.4g})")
    _save(ax.figure, fig_path)
    return [fig_path, csv_path]


def _treated(df: pl.DataFrame, opt: dict[str, Any], where: str) -> pl.DataFrame:
    """Replace the treatment column with 0/1 (1 = treated)."""
    col, value = opt["treatment"], opt["treated"]
    if value is None:
        return df.with_columns(_as_bool(df, col, f"{where}.treatment").cast(pl.Int8))
    levels = df[col].unique().to_list()
    if len(levels) != 2 or value not in levels:
        raise SpecError(f"{where}.treatment must have two values, one of them `treated`")
    return df.with_columns((pl.col(col) == value).cast(pl.Int8))


def write_ps(o: Output, base: Path, out: Path, k: int) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np

    from .viz.balance import plot_love

    opt = o.options
    where = f"ps.{o.name}"
    trt, covs = opt["treatment"], opt["covariates"]
    ys = [c for c in (opt["outcome"], opt["time"], opt["event"]) if c is not None]
    cols = list(dict.fromkeys([trt] + covs + ys))
    df = _treated(_read(base, opt["data"], cols).drop_nulls(cols), opt, where)
    for y in ys[-1:]:
        df = df.with_columns(_as_bool(df, y, f"{where}.{'outcome' if opt['outcome'] else 'event'}"))
    _check_groups(df, trt, k, where)
    _check_levels(df, covs, k, where)
    formula = f"{_quote(trt)} ~ " + " + ".join(_quote(c) for c in covs)
    treat = df[trt].to_numpy() == 1
    if opt["method"] == "iptw":
        from .models.weighting import propensity_weights

        pw = propensity_weights(df, formula, estimand=opt["estimand"])
        bal = pw.balance(distance=False).select("term", "diff_unadjusted", "diff_adjusted")
        w = pw.weights
        cluster = None
    else:
        from .models.matching import match_sample

        m = match_sample(df, trt, covs, link="linear.logit", caliper=opt["caliper"])
        bal = (m.balance().filter(pl.col("term") != "distance")
               .select("term", pl.col("smd_all").alias("diff_unadjusted"),
                       pl.col("smd_matched").alias("diff_adjusted")))
        w = m.weights
        cluster = m.subclass
    if not np.all(np.isfinite(w)):
        raise SpecError(f"{where}: some rows got no weight")
    keep = w > 0
    sizes = []
    for label, arm in (("control", ~treat), ("treated", treat)):
        part = w[arm & keep]
        ess = float(part.sum() ** 2 / (part**2).sum()) if part.size else 0.0
        sizes.append({"group": label, "n": int(arm.sum()), "n_after": int(part.size), "ess": ess})
    if min(r["n_after"] for r in sizes) < k:
        raise SpecError(f"{where}: an arm has fewer than {k} rows after {opt['method']}")
    csv_path, fig_path, n_path = out / f"{o.name}.csv", out / f"{o.name}.webp", out / f"{o.name}_n.csv"
    bal.rename({"diff_unadjusted": "smd_before", "diff_adjusted": "smd_after"}).write_csv(csv_path)
    pl.DataFrame(sizes).write_csv(n_path)
    _save(plot_love(bal, xlabel=opt["xlabel"]), fig_path)
    written = [fig_path, csv_path, n_path]
    if ys:
        written.append(_ps_effect(df, opt, w, cluster, keep, out / f"{o.name}_effect.csv"))
    return written


def _ps_effect(df: pl.DataFrame, opt: dict[str, Any], w, cluster, keep, path: Path) -> Path:
    """Treatment effect in the weighted (or matched) sample, with a robust SE.

    Cox: weighted Cox, robust variance clustered on the matched pair (or the row).
    Binary outcome: weighted logistic regression, the same sandwich.
    """
    import numpy as np

    trt = opt["treatment"]
    sub = df.with_columns(pl.Series("_w", w), pl.Series("_c", np.arange(df.height) if cluster is None
                                                       else np.asarray(cluster)))
    sub = sub.filter(pl.Series(keep))
    if opt["outcome"] is None:
        from .surv.cox import cox_ph

        y = opt["event"]
        fit = cox_ph(sub, opt["time"], y, [trt], weights="_w", cluster="_c")
        measure = "hazard_ratio"
    else:
        from .models.covariance import cluster_covariance
        from .models.fit import fit_glm

        y = opt["outcome"]
        fit = fit_glm(sub, y, [trt], family="binomial", weights="_w")
        fit = replace(fit, covariance=cluster_covariance(fit, sub["_c"].to_numpy(), data=sub))
        measure = "odds_ratio"
    row = fit.tidy(exponentiate=True).filter(pl.col("term") == trt)
    events = sub.group_by(trt).agg(pl.len().alias("n"), pl.col(y).sum().alias("events")).sort(trt)
    out = row.select(pl.lit(measure).alias("measure"), pl.lit(opt["estimand"]).alias("estimand"),
                     "estimate", "conf_low", "conf_high", "p_value").with_columns(
        n_control=pl.lit(int(events["n"][0])), events_control=pl.lit(int(events["events"][0])),
        n_treated=pl.lit(int(events["n"][1])), events_treated=pl.lit(int(events["events"][1])))
    out.write_csv(path)
    return path


def hist_edges(lo: float, hi: float, bins: int):
    """Edges on round numbers that cover [lo, hi] with about ``bins`` bins."""
    import math

    import numpy as np

    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / bins
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    stop = math.ceil(hi / step) * step
    return np.arange(start, stop + step * 0.5, step)


def write_hist(o: Output, base: Path, out: Path, k: int) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    opt = o.options
    col, by = opt["column"], opt["by"]
    where = f"hist.{o.name}"
    df = _read(base, opt["data"], [col] + ([by] if by else [])).filter(pl.col(col).is_not_null())
    if not df.schema[col].is_numeric():
        raise SpecError(f"{where}.column must be numeric")
    df = _check_groups(df, by, k, where)
    # Edges from the 1st-99th percentiles, rounded, so no single value sets an edge.
    lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
    edges = hist_edges(float(lo), float(hi), opt["bins"])
    groups = (df.group_by(by, maintain_order=True).len().sort(by)[by].to_list() if by else [None])
    values = {g: (df if g is None else df.filter(pl.col(by) == g))[col].to_numpy().astype(float)
              for g in groups}

    def counts_for(e):
        return {g: np.histogram(np.clip(v, e[0], e[-1]), bins=e)[0] for g, v in values.items()}

    # Fold sparse end bins (1 to k-1 in any group) into their neighbours, so the tails do
    # not hold the figure. The end bins then hold everything beyond them.
    while len(edges) > 3:
        c = counts_for(edges)
        if any(0 < x[0] < k for x in c.values()):
            edges = edges[1:]
        elif any(0 < x[-1] < k for x in c.values()):
            edges = edges[:-1]
        else:
            break
    by_group = counts_for(edges)
    rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in groups:
        counts = by_group[g]
        label = "All" if g is None else str(g)
        rows += [{"group": label, "bin_left": float(a), "bin_right": float(b), "n": int(c)}
                 for a, b, c in zip(edges[:-1], edges[1:], counts)]
        ax.stairs(counts, edges, label=None if g is None else label, fill=len(groups) == 1, alpha=0.8)
    ax.set_xlabel(opt["xlabel"])
    ax.set_ylabel("Count")
    if by:
        ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    csv_path, fig_path = out / f"{o.name}.csv", out / f"{o.name}.webp"
    pl.DataFrame(rows).write_csv(csv_path)
    _save(fig, fig_path)
    return [fig_path, csv_path]


WRITERS = {"tableone": write_tableone, "km": write_km, "model": write_model, "ps": write_ps,
           "hist": write_hist}


def run(spec: str | Path, *, studydata: Path, study: str, out: Path, k: int = DEFAULT_K,
        only: list[str] | None = None) -> tuple[list[Path], list[str]]:
    """Write every output. Returns (written files, errors). An error skips that output only."""
    outputs = load_spec(spec)
    if only:
        unknown = set(only) - {o.name for o in outputs}
        if unknown:
            raise SpecError(f"unknown outputs: {sorted(unknown)}")
        outputs = [o for o in outputs if o.name in only]
    base = studydata / study
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    errors: list[str] = []
    for o in outputs:
        try:
            written += WRITERS[o.kind](o, base, out, k)
        except SpecError as e:
            errors.append(str(e))
    return written, errors


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m statract.std", description=__doc__.split("\n\n")[0])
    p.add_argument("spec", help="std.toml")
    p.add_argument("--out", default=os.environ.get("KAGE_OUT"), help="output folder (default $KAGE_OUT)")
    p.add_argument("--only", nargs="*", help="output names to write (default: all)")
    args = p.parse_args(argv)
    studydata, study = os.environ.get("STUDYDATA"), os.environ.get("KAGE_STUDY")
    if not args.out or not studydata or not study:
        print("statract.std: needs --out (or KAGE_OUT), STUDYDATA and KAGE_STUDY; run it via kage run",
              file=sys.stderr)
        return 2
    try:
        k = int(os.environ.get("KAGE_K", DEFAULT_K))
        written, errors = run(args.spec, studydata=Path(studydata), study=study, out=Path(args.out),
                              k=k, only=args.only)
    except SpecError as e:
        print(f"statract.std: {e}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    for e in errors:
        print(f"statract.std: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

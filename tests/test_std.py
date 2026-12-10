"""statract.std: spec validation, refusals, and the files it writes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from statract import std


def _data(tmp_path: Path, n: int = 120) -> Path:
    rng = np.random.default_rng(0)
    base = tmp_path / "sd" / "s1" / "cache"
    base.mkdir(parents=True)
    pl.DataFrame({
        "age": rng.normal(60, 10, n),
        "sex": rng.choice(["M", "F"], n),
        "arm": rng.choice(["A", "B"], n),
        "t": rng.exponential(3, n),
        "ev": rng.integers(0, 2, n),
        "hid": np.arange(n),
    }).write_parquet(base / "p.parquet")
    return tmp_path / "sd"


def _spec(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "std.toml"
    p.write_text("version = 1\n" + text, encoding="utf-8")
    return p


TABLE = """
[tableone.baseline]
data = "cache/p.parquet"
by = "arm"
rows = ["age", { column = "sex", agg = "category_np", label = "Sex" }]
"""
KM = """
[km.os]
data = "cache/p.parquet"
time = "t"
event = "ev"
by = "arm"
xmax = 6
time_step = 2
"""


def test_writes_table_and_figure_with_its_counts(tmp_path):
    sd = _data(tmp_path)
    out = tmp_path / "out"
    written, errors = std.run(_spec(tmp_path, TABLE + KM), studydata=sd, study="s1", out=out)
    assert errors == []
    assert sorted(p.name for p in written) == ["baseline.csv", "baseline.md", "os.csv", "os.webp"]
    counts = pl.read_csv(out / "os.csv")
    assert counts.columns == ["group", "n", "events", "time", "n_at_risk"]
    assert counts["time"].unique().sort().to_list() == [0.0, 2.0, 4.0, 6.0]
    first = counts.filter(pl.col("time") == 0)
    assert first["n"].to_list() == first["n_at_risk"].to_list()
    assert first["n"].sum() == 120


@pytest.mark.parametrize("text, message", [
    ('[km.x]\ndata = "cache/p.parquet"\ntime = "t"\nevent = "ev"\nby = "hid"\n', "identifier"),
    ('[tableone.x]\ndata = "../p.parquet"\nrows = ["age"]\n', "without '..'"),
    ('[tableone.x]\ndata = "cache/p.parquet"\nrows = [{ column = "age", agg = "eval" }]\n', "agg"),
    ('[tableone.x]\ndata = "cache/p.parquet"\nrows = ["age"]\nrun = "rm"\n', "unknown keys"),
    ('[plot.x]\n', "unknown top-level"),
])
def test_spec_refused(tmp_path, text, message):
    with pytest.raises(std.SpecError, match=message):
        std.load_spec(_spec(tmp_path, text))


def test_small_or_many_groups_write_nothing(tmp_path):
    sd = _data(tmp_path, n=15)
    out = tmp_path / "out"
    many = '[km.many]\ndata = "cache/p.parquet"\ntime = "t"\nevent = "ev"\nby = "age"\n'
    written, errors = std.run(_spec(tmp_path, TABLE + many), studydata=sd, study="s1", out=out)
    assert written == []
    assert any("fewer than 10 rows" in e for e in errors)
    assert any("more than 12 groups" in e for e in errors)


def test_main_needs_kage_env(tmp_path, monkeypatch, capsys):
    for var in ("KAGE_OUT", "STUDYDATA", "KAGE_STUDY"):
        monkeypatch.delenv(var, raising=False)
    assert std.main([str(_spec(tmp_path, TABLE))]) == 2
    assert "kage run" in capsys.readouterr().err


MORE = """
[model.cox]
type = "cox"
data = "cache/p.parquet"
time = "t"
event = "ev"
predictors = ["age", "sex", "arm"]

[model.lr]
type = "logistic"
data = "cache/p.parquet"
outcome = "ev"
predictors = ["age", "sex"]
forest = false

[hist.age]
data = "cache/p.parquet"
column = "age"
by = "arm"
bins = 10

[km.ci]
data = "cache/p.parquet"
time = "t"
event = "ev"
cause = 1
"""


def test_model_hist_and_cumulative_incidence(tmp_path):
    sd = _data(tmp_path, n=300)
    out = tmp_path / "out"
    written, errors = std.run(_spec(tmp_path, MORE), studydata=sd, study="s1", out=out)
    assert errors == []
    assert sorted(p.name for p in written) == [
        "age.csv", "age.webp", "ci.csv", "ci.webp", "cox.csv", "cox.webp", "lr.csv"]
    cox = pl.read_csv(out / "cox.csv")
    assert cox["term"].to_list() == ["age", "sexM", "armB"]
    assert set(cox.columns) >= {"estimate", "conf_low", "conf_high", "p_value", "n", "events"}
    assert "(Intercept)" not in pl.read_csv(out / "lr.csv")["term"].to_list()
    hist = pl.read_csv(out / "age.csv")
    # sparse end bins are folded in; edges are round numbers
    ends = hist.group_by("group").agg(first=pl.col("n").first(), last=pl.col("n").last())
    assert ends["first"].min() >= 10 and ends["last"].min() >= 10
    assert all(float(x) % 1 == 0 for x in hist["bin_left"])


def test_model_refuses_small_levels(tmp_path):
    sd = _data(tmp_path, n=120)
    df = pl.read_parquet(sd / "s1" / "cache" / "p.parquet")
    df.with_columns(rare=pl.when(pl.int_range(pl.len()) < 3).then(pl.lit("x")).otherwise(pl.lit("y"))) \
      .write_parquet(sd / "s1" / "cache" / "p.parquet")
    spec = ('[model.m]\ntype = "cox"\ndata = "cache/p.parquet"\ntime = "t"\nevent = "ev"\n'
            'predictors = ["age", "rare"]\n')
    written, errors = std.run(_spec(tmp_path, spec), studydata=sd, study="s1", out=tmp_path / "o")
    assert written == [] and "a level of 'rare' has fewer than 10 rows" in errors[0]


@pytest.mark.parametrize("text, message", [
    ('[model.x]\ntype = "ols"\ndata = "cache/p.parquet"\npredictors = ["age"]\n', "type"),
    ('[model.x]\ntype = "cox"\ndata = "cache/p.parquet"\noutcome = "ev"\npredictors = ["age"]\n', "not outcome"),
    ('[hist.x]\ndata = "cache/p.parquet"\ncolumn = "age"\nbins = 500\n', "bins"),
    ('[km.x]\ndata = "cache/p.parquet"\ntime = "t"\nevent = "ev"\ncause = 0\n', "cause"),
])
def test_more_specs_refused(tmp_path, text, message):
    with pytest.raises(std.SpecError, match=message):
        std.load_spec(_spec(tmp_path, text))

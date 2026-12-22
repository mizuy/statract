"""median_follow_up() against ``quantile(survfit(Surv(time, status == 0) ~ by))``.

Fixture: ``fixtures/follow_up.json`` from ``scripts/follow_up.R``. Cases cover
one and several groups, ties, cause codes 0/1/2 (fg_a), groups with no
censoring or only censoring, an upper limit or a median that R gives as NA,
and data with distinct times. ``observed`` is ``median(time)``. Where no time
has both an event and a censoring, the median also equals
``prodlim(Hist(time, status) ~ 1, reverse = TRUE)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from statract import median_follow_up

HERE = Path(__file__).resolve().parent
FIXTURE = json.loads((HERE / "fixtures" / "follow_up.json").read_text())
CASES = sorted(FIXTURE["cases"])


def _values(raw: object) -> np.ndarray:
    items = raw if isinstance(raw, list) else [raw]
    return np.array([np.nan if v is None else v for v in items], dtype=float)


def _data(case: dict) -> pl.DataFrame:
    name = case["data"]
    if name in ("late_events", "untied"):
        return pl.DataFrame(FIXTURE[name]).select(pl.col("time").cast(pl.Float64), pl.col("status").cast(pl.Int64))
    df = pl.read_csv(HERE / "data" / f"{name}.csv")
    return df.with_columns(pl.col(c).cast(pl.String) for c in ("arm", "stage") if c in df.columns)


@pytest.mark.parametrize("method", ["reverse_km", "observed"])
@pytest.mark.parametrize("name", CASES)
def test_median_follow_up_matches_r(name: str, method: str) -> None:
    case = FIXTURE["cases"][name]
    got = median_follow_up(_data(case), "time", "status", case["by"], method=method)
    if case["by"]:
        got = pl.DataFrame({"group": case["group"]}).join(got, on="group", how="left", maintain_order="left")
    np.testing.assert_array_equal(got["n"].to_numpy(), np.atleast_1d(case["n"]))
    np.testing.assert_array_equal(got["n_censored"].to_numpy(), np.atleast_1d(case["n_censored"]))
    assert got["method"].to_list() == [method] * got.height
    if method == "observed":
        np.testing.assert_allclose(got["median"].to_numpy(), _values(case["observed"]), rtol=1e-12)
        assert got["conf_low"].is_nan().all() and got["conf_high"].is_nan().all()
        return
    for column, key in (("median", "median"), ("conf_low", "conf_low"), ("conf_high", "conf_high")):
        np.testing.assert_allclose(got[column].to_numpy(), _values(case[key]), rtol=1e-12, err_msg=column)


def _prodlim_pairs() -> list[tuple[str, int]]:
    """(case, group index) where prodlim gave a median and no time has both an event and a censoring."""
    pairs = []
    for name in CASES:
        case = FIXTURE["cases"][name]
        if "prodlim_median" not in case:
            continue
        prodlim = _values(case["prodlim_median"])
        ties = np.atleast_1d(case["event_censoring_tie"])
        pairs += [(name, i) for i in range(prodlim.shape[0]) if not ties[i] and not np.isnan(prodlim[i])]
    return pairs


@pytest.mark.parametrize(("name", "index"), _prodlim_pairs())
def test_reverse_km_equals_prodlim_without_event_censoring_ties(name: str, index: int) -> None:
    case = FIXTURE["cases"][name]
    got = median_follow_up(_data(case), "time", "status", case["by"])
    if case["by"]:
        got = got.filter(pl.col("group") == case["group"][index])
        index = 0
    assert got["median"][index] == pytest.approx(_values(case["prodlim_median"])[index], rel=1e-12)


def test_bad_method_and_event() -> None:
    df = pl.DataFrame({"time": [1.0, 2.0], "status": [1, 0], "label": ["death", "censored"]})
    with pytest.raises(ValueError, match="method"):
        median_follow_up(df, "time", "status", method="median")
    with pytest.raises(ValueError, match="event"):
        median_follow_up(df, "time", "label")

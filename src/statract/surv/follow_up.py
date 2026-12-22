"""Median follow-up time.

The default is the reverse Kaplan–Meier method (Schemper and Smith 1996): the
Kaplan–Meier curve with the roles swapped, so that censoring is the "event"
and an event (death, or any cause code other than 0) censors the follow-up.
The median follow-up is the first time this curve is at or below 0.5, with the
flat-stretch midpoint rule and the Brookmeyer–Crowley limits of
:meth:`SurvivalCurve.quantile` (``quantile.survfit``). It estimates how long
subjects would have been followed had no one had the event.

``method="observed"`` is the plain median of every subject's observation time,
events included. It is shorter than the reverse Kaplan–Meier median when
events cut follow-up short, and has no confidence limits here.

Reference:
    Schemper M, Smith TL. A note on quantifying follow-up in studies of
    failure time. Control Clin Trials 1996;17:343-346.

The numbers are checked against R (``quantile(survfit(Surv(time, status == 0)
~ 1))`` run as a black box); no R code is used here.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..models.design import ColumnRef
from .curve import _survival_columns, survival_curve

_METHODS = ("reverse_km", "observed")


def median_follow_up(
    data: pl.DataFrame,
    time: ColumnRef,
    event: ColumnRef,
    by: ColumnRef | None = None,
    *,
    method: str = "reverse_km",
    level: float = 0.95,
) -> pl.DataFrame:
    """Median follow-up, overall or within each group of ``by``.

    ``event`` is 1/0 or bool, or a cause code with 0 meaning censored (as for
    ``kind="aalen_johansen"``); any nonzero value is an event. Rows with a
    missing time, event, or group are dropped.

    One row per group (``group`` only with ``by``): ``n``, ``n_censored``,
    ``median``, ``conf_low``, ``conf_high``, and ``method``. With
    ``method="reverse_km"`` the median and a limit are NaN when the curve
    never falls to 0.5, as in R. With ``method="observed"`` both limits are
    NaN.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    times, events, _, groups, codes, _ = _survival_columns(data, time, event, by, None)
    if events.dtype.kind not in "biuf":
        raise ValueError("event must be numeric or bool (0 = censored)")
    censored = np.asarray(events == 0, dtype=np.int64)
    rows = []
    for index, group in enumerate(groups):
        sel = codes == index
        t = times[sel]
        row: dict[str, object] = {} if group is None else {"group": group}
        row["n"] = int(t.shape[0])
        row["n_censored"] = int(censored[sel].sum())
        if method == "observed":
            row |= {"median": float(np.median(t)), "conf_low": float("nan"), "conf_high": float("nan")}
        else:
            frame = pl.DataFrame({"time": t, "censored": censored[sel]})
            q = survival_curve(frame, "time", "censored", level=level).quantile(0.5)
            row |= {"median": q["quantile"][0], "conf_low": q["conf_low"][0], "conf_high": q["conf_high"][0]}
        row["method"] = method
        rows.append(row)
    return pl.DataFrame(rows)

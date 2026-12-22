# follow_up

Median follow-up time. The default is the reverse Kaplan–Meier method (Schemper and Smith 1996). Censoring is treated as the event, and an event (death, or any nonzero cause code) censors the follow-up. The median is the time the curve falls to 0.5, with the Brookmeyer–Crowley interval, as `quantile(survfit(Surv(time, status == 0) ~ 1))` in R. For numerical agreement with R, see [vs R](../../models/vs-r.md).

`method="observed"` is the plain median of all observation times, events included. It is shorter when events end follow-up early, and has no interval.

At a time with both an event and a censoring, `survfit` keeps the event in the risk set (the same as swapping the status). `prodlim(..., reverse = TRUE)` takes it out first, so its median can differ when such ties exist.

```python
from statract import median_follow_up

median_follow_up(df, "time", "status")                     # overall
median_follow_up(df, "time", "status", by="arm")           # one row per group
median_follow_up(df, "time", "status", method="observed")  # median of observation times
```

::: statract.surv.follow_up

# Oracle for median_follow_up().
# Rscript tests/r_oracle/scripts/follow_up.R  (writes tests/r_oracle/fixtures/follow_up.json)
#
# Reverse Kaplan-Meier median follow-up: quantile(survfit(Surv(time, status == 0)
# ~ by), 0.5) run as a black box, with its Brookmeyer-Crowley limits. The data
# are rmst_a/b/c, edge_km and fg_a (cause codes 0/1/2; any nonzero is an event).
# "late_events" has events after the last censoring, so the curve never falls
# to 0.5 and R gives NA. "untied" has distinct times. "observed" is median(time).
#
# prodlim(Hist(time, status) ~ 1, reverse = TRUE) is stored too (prodlim_median),
# when prodlim is installed. At a time with both an event and a censoring it
# takes the event out of the risk set first, so it can differ from survfit
# there; with no such time the two medians are equal.
suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

out_path <- file.path("tests", "r_oracle", "fixtures", "follow_up.json")
data_dir <- file.path("tests", "r_oracle", "data")
has_prodlim <- requireNamespace("prodlim", quietly = TRUE)

late_events <- data.frame(
  time = c(1, 2, 3, 4, 5, 6, 7, 8),
  status = c(0, 1, 0, 0, 1, 1, 1, 1),
  arm = "a"
)
untied <- data.frame(
  time = (((1:60) * 7919) %% 997) / 50,
  status = as.integer((1:60) %% 3 != 0)
)

one <- function(name, data_name, by) {
  d <- switch(data_name,
    late_events = late_events,
    untied = untied,
    read.csv(file.path(data_dir, paste0(data_name, ".csv")))
  )
  if (!is.null(by)) d$g <- as.character(d[[by]]) else d$g <- "all"
  d$cens <- as.integer(d$status == 0)
  if (is.null(by)) {
    fit <- survfit(Surv(time, cens) ~ 1, data = d)
    groups <- "all"
  } else {
    fit <- survfit(Surv(time, cens) ~ g, data = d)
    groups <- sub("^g=", "", names(fit$strata))
  }
  q <- quantile(fit, 0.5)
  observed <- sapply(groups, function(g) median(d$time[d$g == g]))
  n_censored <- sapply(groups, function(g) sum(d$cens[d$g == g]))
  prodlim_median <- NULL
  if (has_prodlim) {
    prodlim_median <- sapply(groups, function(g) {
      sub_d <- d[d$g == g, ]
      sub_d$s <- as.integer(sub_d$status != 0)
      # prodlim refuses a group with no event or no censoring.
      if (all(sub_d$s == 1) || all(sub_d$s == 0)) return(NA_real_)
      pl <- prodlim::prodlim(prodlim::Hist(time, s) ~ 1, data = sub_d, reverse = TRUE)
      quantile(pl, 0.5)$quantile
    })
  }
  tied <- sapply(groups, function(g) {
    sub_d <- d[d$g == g, ]
    length(intersect(sub_d$time[sub_d$status != 0], sub_d$time[sub_d$status == 0])) > 0
  })
  list(
    data = data_name, by = by, group = if (is.null(by)) NULL else groups,
    n = as.integer(table(factor(d$g, levels = groups))),
    n_censored = as.integer(n_censored),
    median = as.vector(q$quantile), conf_low = as.vector(q$lower), conf_high = as.vector(q$upper),
    observed = unname(observed),
    prodlim_median = if (is.null(prodlim_median)) NULL else unname(prodlim_median),
    event_censoring_tie = unname(tied)
  )
}

cases <- list(
  rmst_a = one("rmst_a", "rmst_a", NULL),
  rmst_a_by = one("rmst_a_by", "rmst_a", "arm"),
  rmst_b_by = one("rmst_b_by", "rmst_b", "arm"),
  rmst_c = one("rmst_c", "rmst_c", NULL),
  edge_km_by = one("edge_km_by", "edge_km", "arm"),
  fg_a = one("fg_a", "fg_a", NULL),
  fg_a_by = one("fg_a_by", "fg_a", "stage"),
  late_events = one("late_events", "late_events", NULL),
  untied = one("untied", "untied", NULL)
)

out <- list(
  generated = list(r = R.version.string, survival = as.character(packageVersion("survival")),
                   prodlim = if (has_prodlim) as.character(packageVersion("prodlim")) else NULL),
  cases = cases,
  late_events = late_events[, c("time", "status")],
  untied = untied
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, na = "null", null = "null", pretty = TRUE), out_path)
cat("wrote", out_path, "\n")

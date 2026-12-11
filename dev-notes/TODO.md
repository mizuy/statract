# TODO

Improvement ideas not yet done. From the 2026-12-11 list (numbers match that list). Items 1–3
were done in PR #85; items 11–12 in the follow-up PR.

## Waiting on mizuy

- 1 (rest): run the published benchmark on the Mac (`uv run python bench/run_all.py`) and refresh the tables in `docs/models/benchmarks.md`. Cloud runs are not published.

## Validation

- 4: R oracle for `statract.calib` multi-state models against `msm`.
- 5: MatchIt oracle remainder. Mahalanobis pair order depends on LAPACK, so exact match is hard; compare balance and effect instead of pairs.

## Speed (still slower than R in the 2026-12-11 cloud bench)

- `cumulative_incidence` (ms scale), log-rank at 1000 rows, OLS at 1000 rows. Fix order: algorithm, then numba, Rust last.

## New features

- 6: GEE (`statsmodels` is BSD; can be read).
- 7: Sample size and power (two proportions, two means, log-rank, Schoenfeld).
- 8: Missing-data pattern table (and plot) for Table 1 work.
- 9: Agreement: Cohen's/weighted kappa and Bland–Altman. Learn ch17 parked these; add the chapter section only if mizuy asks.
- 10: Meta-analysis (fixed / random effects, DerSimonian–Laird and REML, forest plot).

## Lower priority (reference implementation is GPL; design note from papers first)

- ICC, time-dependent ROC, NRI/IDI.

## API cleanup

- See `dev-notes/api-consistency.md` (items 1, 2, 5, 8 first).

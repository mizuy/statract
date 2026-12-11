# API consistency audit (2026-12-11)

Inspection only. No code was changed for this audit. Checked on main 9f0ff02 by calling each
fitter on a small synthetic data set and reading the signatures. `statract.calib` was not
checked (needs JAX).

Legend: ✓ present, — missing.

## 1. Result objects: tidy / glance / predict

| Result (fitter) | tidy | glance | predict() without data | predict default `kind` |
|---|---|---|---|---|
| `Fit` (`fit_ols`, `fit_glm`) | ✓ | ✓ | ✓ | `response` |
| `FirthFit` (`fit_firth`) | ✓ | ✓ | ✓ | `response` |
| `RiskRatioFit` (`fit_risk_ratio`) | ✓ | ✓ | ✓ | `response` |
| `MixedFit` (`fit_mixed`) | ✓ | — | ✓ | `response` |
| `GamFit` (`gam`) | ✓ (no CI) | ✓ | ✓ | `response` |
| `GammFit` (`gamm`) | ✓ | ✓ | — (data required) | `link` |
| `OrdinalFit` (`ordinal_regression`) | ✓ | ✓ | ✓ | `probs` |
| `MultinomialFit` (`multinomial_regression`) | ✓ | ✓ | ✓ | `probs` |
| `CoxFit` (`cox_ph`) | ✓ | — | ✓ | `linear_predictor` |
| `CoxMixedFit` (`cox_mixed`) | ✓ | ✓ | ✓ | `linear_predictor` |
| `AftFit` (`accelerated_failure`) | ✓ | — | — (no method) | — |
| `CoxPsplineFit` (`cox_pspline`) | — | — | — | — |
| `CompetingRisksFit` (`fine_gray_regression`) | ✓ | ✓ | — (data required, returns a DataFrame) | — |
| `PenalizedPath` (`penalized_regression`) | ✓ (long, per lambda) | — | ✓ | `link` |
| `PenalizedCV` (`cv_penalized`) | ✓ (`lambda`, `term`, `estimate` only) | — | ✓ | `link` |
| `WeightedGLM` | ✓ | — | — | — |
| `StandardizedGLM` | ✓ (own columns) | — | — | — |
| `ConditionalTree` | — | — | ✓ | — |

## 2. Findings

Ordered by how likely they are to trip a user.

| # | Area | Finding | Suggestion |
|---|---|---|---|
| 1 | Defaults | `gamm` defaults to `family="binomial"`. Every other fitter defaults to `"gaussian"`. | Default to `"gaussian"` (breaking; no shim per project rule). |
| 2 | glance | No `glance()` on `MixedFit`, `CoxFit`, `AftFit`, `CoxPsplineFit`, `PenalizedPath/CV`. `MixedFit` and `CoxFit` are the most used. | Add `glance()` with `n_obs`, `log_likelihood`, `aic`, `bic` (+ `n_events` for Cox, `n_groups` for mixed). |
| 3 | tidy columns | `GamFit.tidy()` has no `conf_low/conf_high` and no `level`/`exponentiate`. `PenalizedCV.tidy()` has no SE (expected), but its column set differs from the standard one. | Add CI to `GamFit.tidy`; document the penalized layout as intentional. |
| 4 | tidy defaults | `RiskRatioFit.tidy(exponentiate=True)` by default; all others `False`. | Pick one rule. Either keep `False` everywhere or document the exception. |
| 5 | predict | Default `kind` differs: `response` (Fit, Firth, Mixed, GAM), `link` (GAMM, penalized), `linear_predictor` (Cox). `GammFit.predict` and `CompetingRisksFit.predict` require `data`; the latter returns a DataFrame. `AftFit` has no `predict`. | Default to `response` where defined; make `data=None` mean training data everywhere; add `AftFit.predict`. |
| 6 | Entry point names | `fit_*` (ols, glm, firth, mixed, risk_ratio), `*_regression` (ordinal, multinomial, penalized, fine_gray), and bare names (`cox_ph`, `cox_mixed`, `gam`, `gamm`, `accelerated_failure`, `conditional_tree`). | Leave as is unless a rename round is planned; then pick one scheme. |
| 7 | Formula argument | `fit_*`, `cox_ph`, `accelerated_failure` take the formula in `outcome`/`time` (2nd arg). `cox_mixed`, `ordinal_regression`, `multinomial_regression`, `penalized_regression`, `cv_penalized` take `formula=`. `gam`, `gamm`, `cox_pspline`, `fine_gray_regression`, `conditional_tree` take no formula string. | Accept a formula string as the 2nd argument everywhere. |
| 8 | Attribute names | Null log-likelihood is `log_likelihood_null` (Firth, CoxMixed, CoxPspline) but `null_log_likelihood` (CompetingRisks, also its glance column). | Use `log_likelihood_null`. |
| 9 | Attribute names | `std_errors` exists on `FirthFit`, `MultinomialFit` only. `n_events` on `CoxMixedFit` only, not `CoxFit`. `aic`/`bic` attributes on `Fit`, ordinal, multinomial only. | Add the missing ones to `CoxFit` and `MixedFit`. |
| 10 | glance columns | Model df is `edf` (GAM, ordinal, multinomial), `df` (Firth, CompetingRisks, GAM again), `df_penalized` (CoxMixed). `Fit.glance()` has `sigma`, `r_squared` also for binomial GLM. | One name per meaning; drop OLS-only columns for non-Gaussian families. |
| 11 | Type hints | `weights: str` in `gam` vs `ColumnRef` elsewhere; `predictors: list[...]` vs `Sequence[...]`. | Cosmetic; align with `ColumnRef` / `Sequence`. |

## 3. Already consistent

- First argument is always `data: pl.DataFrame`.
- The core `tidy()` columns (`term`, `estimate`, `std_error`, `statistic`, `p_value`, `conf_low`, `conf_high`) are shared by all main regression fits.
- `tidy(level=, exponentiate=)` keywords are shared, except `GamFit` and the penalized objects.

## Next step

If mizuy wants fixes, do them in one breaking PR (no shims): items 1, 2, 5, 8 first.

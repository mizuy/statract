#!/usr/bin/env python3
"""Copy curated example ``*_out/`` artifacts into ``docs/examples/assets/``.

Source of truth is the example analysis output. Docs Pages embeds must use the
exact files produced by ``examples/<stem>/<stem>.py`` (via ``task analysis`` /
``task all``). This script only copies; it never regenerates plots.

Usage (repo root)::

    uv run python tools/sync_example_assets.py
    uv run python tools/sync_example_assets.py --stem surv_colon aft_rotterdam
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ASSETS = ROOT / "docs" / "examples" / "assets"

# Relative paths under ``examples/<stem>/<stem>_out/`` → same relative path under assets.
CURATED: dict[str, list[str]] = {
    "surv_colon": [
        "table1_gt.md",
        "figures/km_rx.png",
        "figures/cox_forest.png",
        "figures/cox_schoenfeld.png",
        "figures/cox_loglog.png",
        "figures/cox_dfbeta.png",
        "figures/cox_martingale.png",
        "figures/cox_deviance.png",
        "table1.csv",
        "km_at_3y.csv",
        "cox_tidy.csv",
        "ph_test.csv",
        "mermaid_flowchart.md",
        "text_flowchart.md",
        "logrank.md",
        "ph_test.md",
        "figures/std_surv_rx.png",
        "std_surv_at.csv",
        "std_rmst_5y.csv",
    ],
    "aft_rotterdam": [
        "table1.csv",
        "table1_gt.md",
        "figures/km_hormon.png",
        "figures/cox_forest.png",
        "figures/cox_schoenfeld.png",
        "figures/cox_loglog.png",
        "figures/cox_dfbeta.png",
        "figures/cox_martingale.png",
        "figures/cox_deviance.png",
        "km_at.csv",
        "cox_tidy.csv",
        "ph_test.csv",
        "aft_weibull_tidy.csv",
        "n.md",
        "logrank.md",
        "ph_test.md",
        "figures/cox_calibrate_5y.png",
        "cox_validate.csv",
        "cox_calibrate_5y.csv",
        "cox_validate.md",
    ],
    "cif_pbc": [
        "table1.csv",
        "table1_gt.md",
        "figures/cif_death.png",
        "figures/finegray_forest.png",
        "cif_death_at.csv",
        "km_naive_at.csv",
        "finegray_tidy.csv",
        "figures/cuminc.png",
        "gray_test.csv",
        "cuminc_at.csv",
        "crr_tidy.csv",
        "crr_vs_finegray.csv",
        "mermaid_flowchart.md",
        "text_flowchart.md",
    ],
    "htest_licorice": [
        "table1.csv",
        "table1_gt.md",
        "figures/incidence.png",
        "figures/risk_difference_forest.png",
        "incidence.csv",
        "sore_throat_tests.csv",
        "pain_tests.csv",
        "paired_tests.csv",
        "mermaid_flowchart.md",
        "text_flowchart.md",
    ],
    "logit_indo": [
        "table1.csv",
        "table1_gt.md",
        "figures/glmm_fixed_forest.png",
        "figures/glmm_site_blups.png",
        "figures/glm_adjusted_forest.png",
        "glm_unadjusted.csv",
        "glm_adjusted.csv",
        "glmm_tidy.csv",
        "glmm_random_effects.csv",
        "glmm_mor.csv",
        "n.md",
        "glmm.md",
    ],
    "glmm_epil": [
        "table1.csv",
        "table1_gt.md",
        "figures/trt_rate_ratio_forest.png",
        "figures/nb_glmm_forest.png",
        "figures/nb_glmm_subject_blups.png",
        "model_comparison.csv",
        "trt_rate_ratios.csv",
        "nb_glmm_tidy.csv",
        "nb_glmm_random_effects.csv",
        "nb_glmm_mrr.csv",
        "nb_ar1_variance.csv",
        "zinb_zero_part.csv",
        "n.md",
        "glmm.md",
    ],
    "psm_rhc": [
        "table1_unmatched.csv",
        "table1_unmatched_gt.md",
        "table1_matched.csv",
        "table1_matched_gt.md",
        "figures/love_plot.png",
        "figures/glm_matched_forest.png",
        "balance.csv",
        "glm_matched.csv",
        "glm_unmatched.csv",
        "n.md",
    ],
    "iptw_nhefs": [
        "table1.csv",
        "table1_gt.md",
        "figures/cem_love.png",
        "figures/ols_iptw_forest.png",
        "iptw_weight_summary.csv",
        "ols_unadjusted.csv",
        "ols_iptw_hc3.csv",
        "mi_vs_cc.csv",
        "mi_pooled.csv",
        "mermaid_flowchart.md",
        "text_flowchart.md",
    ],
    "cox_retinopathy": [
        "table1_gt.md",
        "figures/km_trt.png",
        "figures/cox_forest.png",
        "figures/cox_schoenfeld.png",
        "figures/cox_loglog.png",
        "figures/cox_dfbeta.png",
        "figures/cox_martingale.png",
        "figures/cox_deviance.png",
        "table1.csv",
        "km_at.csv",
        "cox_tidy.csv",
        "cox_se_compare.csv",
        "ph_test.csv",
        "n.md",
        "logrank.md",
        "ph_test.md",
    ],
    "pred_support": [
        "table1.csv",
        "table1_gt.md",
        "ctree.txt",
        "figures/ctree.png",
        "ctree_tests.csv",
        "model_compare_val.csv",
        "figures/glm_full_forest.png",
        "figures/fig_calibration.png",
        "figures/fig_calibration_apparent.png",
        "figures/fig_dca.png",
        "glm_full_train.csv",
        "table_brier.csv",
        "table_calibration.csv",
        "table_calibration_apparent.csv",
        "table_dca.csv",
        "binary_perf_val.csv",
        "threshold_tradeoff_val.csv",
        "mermaid_flowchart.md",
        "text_flowchart.md",
        "n.md",
        "split.md",
        "figures/fig_roc.png",
        "roc_auc_val.csv",
        "roc_test_val.csv",
        "validate_logistic_train.csv",
        "calibrate_logistic_train.csv",
        "calibrate_logistic.md",
        "figures/fig_calibrate_boot.png",
    ],
    "lmm_pbcseq": [
        "table1.csv",
        "table1_gt.md",
        "figures/gam_day.png",
        "lmm_fixed.csv",
        "ols_cluster.csv",
        "gam_tidy.csv",
        "figures/gamm_day.png",
        "gamm_tidy.csv",
        "gamm_compare.csv",
        "n.md",
        "visit_n.md",
    ],
    "theory_sim": [
        "figures/ch01_flow.png",
        "figures/ch02_matrix.png",
        "figures/ch02_rate_prob.png",
        "figures/ch02_states.png",
        "figures/ch03_cohort_trace.png",
        "figures/ch03_individuals_mcerror.png",
        "figures/ch03_microsim_vs_cohort.png",
        "figures/ch04_hidden.png",
        "figures/ch04_posterior_negative.png",
        "figures/ch04_true_vs_observed.png",
        "figures/ch05_data.png",
        "figures/ch06_likelihood.png",
        "figures/ch06_sample_size.png",
        "figures/ch07_fit_path.png",
        "figures/ch07_landscape.png",
        "figures/ch07_local_minima.png",
        "figures/ch07_numdiff.png",
        "figures/ch08_curvature.png",
        "figures/ch08_uncertainty.png",
        "figures/ch09_identifiability.png",
        "figures/ch09_why.png",
        "figures/ch10_forward.png",
        "figures/ch11_graph.png",
        "figures/ch12_bayes.png",
        "figures/ch12_mh_vs_hmc.png",
        "figures/ch12_ppc.png",
        "figures/ch13_targets.png",
        "figures/ch13_timelines.png",
        "figures/ch14_neldermead.png",
        "figures/ch14_noise_staircase.png",
        "figures/ch15_surrogate.png",
        "figures/ch16_abc.png",
        "figures/ch16_tolerance.png",
        "figures/ch17_design.png",
        "figures/ch18_validation.png",
        "figures/ch19_dsa_psa.png",
        "figures/math_dists.png",
        "figures/math_fisher.png",
        "figures/math_fisher_obs_exp.png",
    ],
    "theory_bleeding": [
        "n.md",
        "ch0_table1_gt.md",
        "ch0_table1.csv",
        "ch0_rates.csv",
        "ch0_summary.csv",
        "figures/ch0_distribution.png",
        "selected.md",
        "table1_gt.md",
        "table1.csv",
        "univariable.csv",
        "multivariable.csv",
        "clip_models.csv",
        "clip_truth.csv",
        "stratified_rates.csv",
        "clip_share.csv",
        "figures/forest_univariable.png",
        "figures/forest_multivariable.png",
        "figures/logistic_curve.png",
        "figures/confounding_by_indication.png",
        "potential_outcomes.md",
        "potential_outcomes.csv",
        "ch2_effects.csv",
        "ch2_by_group.csv",
        "figures/ch2_effects.png",
        "ch3_collider.csv",
        "ch3_collider_share.csv",
        "figures/ch3_collider.png",
        "figures/ch2_exchangeability.png",
        "ch3_methods.csv",
        "ch3_strata.csv",
        "figures/ch3_methods.png",
        "ch4_ps_model.csv",
        "ch4_balance.csv",
        "ch4_matched_summary.csv",
        "ch4_matched_effects.csv",
        "ch4_table1_before_gt.md",
        "ch4_table1_after_gt.md",
        "figures/ch4_ps_overlap.png",
        "figures/ch4_love_plot.png",
        "ch5_weight_summary.csv",
        "ch5_balance.csv",
        "ch5_estimates.csv",
        "ch5_variance.csv",
        "figures/ch5_weights.png",
        "figures/ch5_love_plot.png",
        "figures/ch5_estimates.png",
        "ch6_unmeasured.csv",
        "ch6_evalue.csv",
        "ch6_positivity.csv",
        "figures/ch6_unmeasured.png",
        "figures/ch6_evalue.png",
        "ch7_model.csv",
        "ch7_patients.csv",
        "ch7_hypertension.csv",
        "figures/ch7_predicted.png",
        "ch8_apparent.csv",
        "ch8_learning.csv",
        "ch8_bootstrap.csv",
        "figures/ch8_learning.png",
        "ch8_cv_summary.csv",
        "ch8_cv_estimates.csv",
        "ch8_information.csv",
        "ch8_bias_variance.csv",
        "figures/ch8_bias_variance.png",
        "figures/ch8_cv_scheme.png",
        "figures/ch8_cv.png",
        "ch9_metrics.csv",
        "ch9_thresholds.csv",
        "ch9_calibration.csv",
        "ch9_dca.csv",
        "figures/ch9_roc.png",
        "figures/ch9_calibration.png",
        "figures/ch9_dca.png",
        "ch10_single.csv",
        "ch10_coefficients.csv",
        "ch10_repeats_summary.csv",
        "figures/ch10_path.png",
        "figures/ch10_cv.png",
        "figures/ch10_repeats.png",
        "ch11_compare.csv",
        "figures/ch11_tree.png",
        "ch11_network.csv",
        "figures/ch11_network.png",
        "ch12_truth.csv",
        "ch12_replicates.csv",
        "figures/ch12_replicates.png",
        "figures/ch12_generative.png",
        "ch12_check.csv",
        "figures/ch12_check.png",
        "ch12_spline_test.csv",
        "ch12_models.csv",
        "figures/ch12_spline.png",
        "ch13_rate.csv",
        "figures/ch13_rate.png",
        "figures/ch13_profile.png",
        "ch13_tests.csv",
        "ch13_newton.csv",
        "ch13_separation.csv",
        "ch13_bayes_rate.csv",
        "figures/ch13_bayes_rate.png",
        "ch13_bayes_ate.csv",
        "figures/ch13_bayes_ate.png",
        "ch13_prior_predictive.csv",
        "figures/ch13_prior_predictive.png",
        "ch14_rates.csv",
        "ch14_error.csv",
        "figures/ch14_shrinkage.png",
        "ch14_models.csv",
        "ch14_effects.csv",
        "ch14_ranks.csv",
        "figures/ch14_caterpillar.png",
        "ch14_bayes.csv",
        "figures/ch14_bayes.png",
        "ch15_summary.csv",
        "ch15_rates.csv",
        "ch15_piecewise.csv",
        "ch15_models.csv",
        "ch15_fit.csv",
        "ch15_cox.csv",
        "ch15_ph_test.csv",
        "ch15_cif.csv",
        "ch15_competing.csv",
        "figures/ch15_km.png",
        "figures/ch15_hazard.png",
        "figures/ch15_risk_set.png",
        "figures/ch15_cif.png",
        "ch16_table.csv",
        "ch16_bands.csv",
        "ch16_roc_points.csv",
        "ch16_compare.csv",
        "ch16_pitfalls.csv",
        "figures/ch16_prevalence.png",
        "figures/ch16_roc.png",
        "figures/ch16_designs.png",
    ],
    "cea_sicksicker": [
        "figures/trace_soc.png",
        "figures/ce_frontier.png",
        "figures/tornado.png",
        "figures/ce_plane.png",
        "figures/ceac.png",
        "figures/evpi.png",
        "params.csv",
        "icer.csv",
        "dsa.csv",
        "ceac.csv",
        "evpi.csv",
        "psa_mean_icer.csv",
        "cohort_n.md",
        "model_notes.md",
    ],
}


def sync_stem(stem: str, *, missing_ok: bool = False) -> list[Path]:
    if stem not in CURATED:
        raise KeyError(f"unknown stem {stem!r}; known: {sorted(CURATED)}")
    src_root = EXAMPLES / stem / f"{stem}_out"
    dst_root = ASSETS / stem
    if not src_root.is_dir():
        msg = f"missing analysis output: {src_root} (run examples/{stem} task all first)"
        if missing_ok:
            print(f"skip {stem}: {msg}", file=sys.stderr)
            return []
        raise FileNotFoundError(msg)

    copied: list[Path] = []
    for rel in CURATED[stem]:
        src = src_root / rel
        if not src.is_file():
            # Figures may live under figures/; also allow flat names already in assets.
            alt = src_root / Path(rel).name
            if alt.is_file():
                src = alt
            else:
                print(f"warn: missing {src}", file=sys.stderr)
                continue
        dst = dst_root / Path(rel).name if rel.startswith("figures/") else dst_root / Path(rel).name
        # Keep forest/KM/diagnostic PNGs flat under assets/<stem>/ (existing convention).
        dst = dst_root / Path(rel).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
        print(f"copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stem",
        nargs="*",
        default=None,
        help="Example stems to sync (default: all curated stems with an *_out/ dir)",
    )
    parser.add_argument(
        "--missing-ok",
        action="store_true",
        help="Skip stems whose *_out/ is absent instead of failing",
    )
    args = parser.parse_args(argv)
    stems = args.stem or list(CURATED)
    n = 0
    for stem in stems:
        n += len(sync_stem(stem, missing_ok=args.missing_ok or args.stem is None))
    print(f"synced {n} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

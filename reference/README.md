# Plotting inputs and result tables

Run `python reproduce.py` from the [repository root](../) to redraw Figures 2–10. The script copies these files into a temporary directory that mirrors the paths expected by the plotting code. It uses stored results without solving the saddle-point equations again or retraining the models. Figure 1 is a static illustration.

This directory omits raw training datasets, network weights, per-run logs, and full checkpoints. Some NPZ files contain only the arrays or slices needed for plotting. Dates, experiment IDs, and earlier figure numbers in the configuration files identify the original scan batches.

## How the figures use these inputs

### Figures 2 and 7 — Interpolation and training repeats

The [plot configuration](../studies/code/E2_zero_temperature/config/manuscript_r1_m1_style.json) records the interpolation in `linear_fill` and the excluded repeats in `exclude_runs`. Both apply at α = 0.3 and Δ = 0.6.

At margin 1.0, the zero-temperature solver failed to meet the residual threshold. For display, the script linearly interpolates the order parameters between margins 0.9 and 1.1 and recomputes the observables. The audit excludes this point from the count of verified solutions.

For Figure 7, the script excludes one weakly aligned training repeat from each of the following three groups.

| Input dimension | Margin | Excluded repeat ID |
| ---: | ---: | ---: |
| 200 | 0.5 | 9 |
| 200 | 1.0 | 0 |
| 500 | 1.5 | 7 |

The [summary table](fig/gaussian_theory_experiment_comparison/data/summary/summary.csv) retains the original statistics. The [per-repeat metrics](fig/gaussian_theory_experiment_comparison/data/runs/) include all ten repeats for both dimensions at these parameters. The plotting script recomputes the affected statistics and records the values before and after exclusion in `margin_audit.json`.

### Figure 5 — Branch selection

At each grid point, the phase diagram shows the clean accuracy of the lowest-energy replica-symmetric solution among the branches that the solver found and that passed the convergence checks. When the solver resolves only the zero-alignment branch, the plot shows that solution. The input tables retain branch labels, convergence flags, and residuals.

### Figure 6 — Stability boundaries

The curves show the first recorded de Almeida–Thouless (AT) crossing at finite and zero temperature. The source tables distinguish scans with no crossing in the search interval, scans that stopped before convergence, and unresolved brackets. The plotting code never substitutes the upper scan limit for a crossing.

### Figures 8–10 — Image experiments

These figures use class centroid measurements, a cross-entropy baseline, and image perturbation summaries. When comparing how FGSM and Gaussian noise rank different margins, restrict the comparison to models with similar clean accuracy.

## Additional tables

- [Supervised learning baselines](studies/data/processed/E4_supervised_baseline/2026-11-18_main/comparison_table.csv) and [representation geometry](studies/data/processed/E4_supervised_baseline/2026-11-18_main/geometry_comparison_table.csv)
- [Loss smoothing and temperature scans](studies/data/processed/E5_smoothing_hinge/) and [anisotropic covariance scans](studies/data/processed/E8_anisotropic/)
- [Historical theory tables](data/theory_results/) for earlier plotting scripts

To run `plot-fig-alpha-lambda.py`, copy `alpha_lambda_phase_dF3_d08.csv` from the historical theory tables to `data/theory_results/` under the repository root.

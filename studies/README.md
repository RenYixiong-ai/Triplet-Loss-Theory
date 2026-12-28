# Extended studies

The eight modules below cover numerical methods, theoretical predictions, and experimental comparisons. Each module keeps its parameters in `config/` and its programs in `scripts/`. The [shared solvers](code/common/) support multiple studies.

To redraw the existing figures, run `python reproduce.py` from the [repository root](../). The script selects the relevant scan batches and configurations for Figures 2–10. To run new calculations, check the grid size and required inputs first. Some analyses need the full output of an earlier experiment.

## Modules

| Module | Research question | Main scripts |
| --- | --- | --- |
| [E1](code/E1_quadrature_convergence/) | How do quadrature resolution and branch selection affect the AT stability boundary? | `e1_trace_at_line.py`, `e1_zt_trace_at_line.py`, `e1_plot_at_overlay.py` |
| [E2](code/E2_zero_temperature/) | How do finite-temperature corrections vary with the margin? | `e2_zeroT_scan.py`, `e2_finite_beta.py`, `e2_manuscript.py` |
| [E3](code/E3_phase_diagram/) | Which branches are stable, and which can training reach from different initializations? | `e3_phase_continuation.py`, `e3_reachability.py` |
| [E4](code/E4_supervised_baseline/) | How do supervised classifiers compare with triplet learning in accuracy and robustness? | `e4_supervised_rs.py`, `e4_run_experiment.py` |
| [E5](code/E5_smoothing_hinge/) | How closely does the smoothed loss follow the exact hinge loss? | `e5_tau_scan.py`, `e5_saturation_check.py` |
| [E6](code/E6_multiclass_geometry/) | How does class centroid geometry change with the number and selection of classes? | `e6_subset_experiment.py`, `e6_figure8.py` |
| [E7](code/E7_ce_pgd_baseline/) | How does robustness vary among models with comparable clean accuracy? | `e7_ce_encoder.py`, `e7_clean_matched.py` |
| [E8](code/E8_anisotropic/) | How does the covariance spectrum affect the solution for anisotropic inputs? | `e8_run_scan.py`, `e8_shrinkage_diag.py` |

## Inputs and outputs

- The theory scripts use each module's configuration and the shared solvers. Finite- and zero-temperature scans record residuals, branch information, and solver status separately.
- The [experiment modules](../fig/) train the Gaussian and image models. Perturbation sweeps require the corresponding trained models. The Gaussian model scales perturbations with input dimension. Image experiments express the perturbation budget in pixel units.
- Most modules write results to `studies/data/processed/<module>/<batch>/` and plots to `studies/figure/`. Use a fresh batch name for a new calculation to keep its inputs and settings identifiable.

## Inspect the available options

Run these commands from the repository root to see the supported arguments without launching a scan.

```bash
python studies/code/E1_quadrature_convergence/scripts/e1_plot_at_overlay.py --help
python studies/code/E3_phase_diagram/scripts/e3_reachability.py --help
python studies/code/E5_smoothing_hinge/scripts/e5_tau_scan.py --help
```

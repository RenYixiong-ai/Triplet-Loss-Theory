# Triplet Loss Theory

How does the triplet loss margin affect the geometry of learned representations, classification accuracy, and robustness to perturbations? This repository combines replica-symmetric (RS) theory for a Gaussian mixture model with neural network experiments on MNIST, FashionMNIST, and CIFAR-10.

## Reproduce the figures

Run these commands from the repository root to redraw Figures 2–10 from the bundled results. Once the dependencies are installed, plotting works offline on a CPU. You need neither the original datasets nor trained model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas matplotlib
python reproduce.py
```

The script writes PDF and PNG files to `build/figures/`. To redraw only the phase diagram and the de Almeida–Thouless (AT) stability boundaries, run `python reproduce.py --figures 5 6`. Use `--output` to choose a different directory. Repeating a command replaces files with the same names.

The plotting scripts run in a temporary directory using the inputs in [reference/](reference/). Local training runs do not affect the plots. When you request Figure 2 or 7, the script also writes `margin_audit.json`. The [input notes](reference/README.md) explain the interpolated point and the training repeats excluded from selected statistics.

| Figure | Result (PDF) | Plotting code |
| --- | --- | --- |
| 1 | [Triplet geometry](paper/figure/diagram.pdf) | Static illustration |
| 2 | [Margin, accuracy, and representation geometry](paper/figure/theory.pdf) | [E2](studies/code/E2_zero_temperature/scripts/e2_manuscript.py) |
| 3 | [RS predictions under Gaussian noise](paper/figure/gaussian_robustness.pdf) | [RS perturbations](fig/rs_robustness_alpha_0p3/scripts/make_robustness_figure.py) |
| 4 | [RS predictions under the fast gradient sign method (FGSM)](paper/figure/fgsm_robustness.pdf) | [RS perturbations](fig/rs_robustness_alpha_0p3/scripts/make_robustness_figure.py) |
| 5 | [Zero-temperature phase diagram](paper/figure/phase_diagram.pdf) | [E3](studies/code/E3_phase_diagram/scripts/e3_make_figure_phase_combined.py) |
| 6 | [AT stability boundaries at finite and zero temperature](paper/figure/at_stability.pdf) | [E1](studies/code/E1_quadrature_convergence/scripts/e1_plot_at_overlay.py) |
| 7 | [Theory and training results for the Gaussian model](paper/figure/gaussian_comparison.pdf) | [E2](studies/code/E2_zero_temperature/scripts/e2_manuscript.py) |
| 8 | [Image classification and class centroid geometry](paper/figure/MNIST_FashionMNIST.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_figure8.py) |
| 9 | [Image model performance under FGSM](paper/figure/image_fgsm_response.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_replot_image_fgsm_df3.py) |
| 10 | [Image model performance under Gaussian noise](paper/figure/image_gaussian_response.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_replot_image_gaussian_df3.py) |

## Run experiments

Install the full Python environment with `python -m pip install -r requirements.txt`. For GPU training, choose PyTorch and TorchVision builds compatible with your hardware. The `.wl` scripts require a Wolfram Language environment.

The figure and code checks used Python 3.10, NumPy 2.0.1, SciPy 1.15.3, pandas 2.3.1, Matplotlib 3.10.5, PyTorch 2.8.0, and TorchVision 0.23.0.

### Train an image encoder

By default, `main.py` schedules **441 runs** across three datasets, 49 margins, and three repeat IDs. The first command previews the grid. The second trains one model for one epoch on MNIST.

```bash
python main.py --dry-run
python main.py --dataset MNIST --margin 1 --repeat 0 --epochs 1 --jobs 1
```

The training script downloads data as needed and saves results and weights under `runs/`. The repeat ID contributes to the output directory name.

### Scan the RS equations

The Monte Carlo solver accepts explicit regularization strengths and a random seed. The first command previews six parameter combinations. Remove `--dry-run` to run the scan and write results to `data_M/`. The second command lists options for the separate scan over sample ratio and regularization strength.

```bash
python theory/mpirun_M.py --margin 0.5 1.0 --delta 0.6 --lambda-w 0.01 0.05 0.1 --repeats 1 --seed 42 --jobs 2 --dry-run
python theory/scan_alpha_lambda.py --help
```

### Run the MNIST and FashionMNIST study

The [image study](fig/mnist_fashionmnist_robustness_geometry/scripts/run_experiment.py) trains a triplet encoder, fits a linear classifier on the clean embeddings, and keeps that classifier fixed during perturbation tests.

Place the uncompressed IDX files under `fig/mnist_fashionmnist_robustness_geometry/data/datasets/MNIST/raw/` or the corresponding `FashionMNIST/raw/` directory. A small CPU run checks the MNIST data layout and device setup.

```bash
python fig/mnist_fashionmnist_robustness_geometry/scripts/run_experiment.py --mode pilot --dataset MNIST --device cpu
```

## Repository guide

- [fig/](fig/) contains RS scans, Gaussian and image experiments, and perturbation sweeps. Each task has its own configuration and scripts.
- [studies/](studies/) contains eight studies covering quadrature convergence, zero-temperature solutions, phase diagrams, baselines, and anisotropy. The [study index](studies/README.md) lists the entry points and data dependencies.
- [limit_zero/](limit_zero/) and [theory_reinforcement/](theory_reinforcement/) contain earlier zero-temperature, approximate message passing (AMP), finite-temperature, and stability calculations, along with Wolfram Language checks.
- [theory/extensions/](theory/extensions/) contains perturbation analyses and restricted one-step replica symmetry breaking (1RSB) and random first-order transition (RFOT) diagnostics. These scans explore a restricted parameter space and do not perform a full global 1RSB optimization.
- [code/](code/) and the top-level notebooks contain earlier experiments. The legacy `plot-fig-*.py` scripts and notebooks use older figure numbers and require the corresponding historical data. The table above gives the current numbering.

## Run the checks

With the full dependencies installed, you can run each test script independently. The image attack tests use the local `MNIST_r0.npz` checkpoint when available. Otherwise, they initialize the same architecture with a fixed seed. The final geometry check requires the raw MNIST files described above.

```bash
python fig/gaussian_theory_experiment_comparison/tests/test_gradient.py
python fig/continuous_attack_robustness_geometry/tests/run_tests.py
python fig/continuous_attack_robustness_geometry/tests/test_attacks.py
python studies/code/E6_multiclass_geometry/tests/test_subset_geometry.py
# Requires the raw MNIST files
python fig/mnist_fashionmnist_robustness_geometry/tests/test_geometry.py
```

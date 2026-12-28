# Triplet Loss Theory

用副本对称（RS）理论和神经网络实验研究三元组损失的间隔参数如何影响表示几何、分类准确率和抗扰动能力。这里提供高斯混合模型的理论计算，以及 MNIST、FashionMNIST 和 CIFAR-10 的训练与分析代码。

## 重绘主要结果

在仓库根目录运行以下命令。只重绘图 2–10 时，无需训练权重、下载数据集或使用 GPU。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas matplotlib
python reproduce.py
```

输出位于 `build/figures/`，包含 PDF、PNG 和间隔扫描的处理记录 `margin_audit.json`。只需要相图和 AT 稳定性图时，可运行 `python reproduce.py --figures 5 6`。用 `--output` 指定输出目录。重复执行会替换同名输出。

复现脚本从 [reference](reference/) 读取精简的绘图输入，在临时目录中运行原绘图程序。更改本地训练结果不会影响这条命令。数据范围和筛选规则见 [输入说明](reference/README.md)。

| 图 | 结果 | 生成程序 |
| --- | --- | --- |
| 1 | [三元组示意图](paper/figure/diagram.pdf) | 静态示意图 |
| 2 | [间隔、准确率和表示几何](paper/figure/theory.pdf) | [E2](studies/code/E2_zero_temperature/scripts/e2_manuscript.py) |
| 3 | [高斯噪声响应](paper/figure/gaussian_robustness.pdf) | [RS 扰动](fig/rs_robustness_alpha_0p3/scripts/make_robustness_figure.py) |
| 4 | [FGSM 响应](paper/figure/fgsm_robustness.pdf) | [RS 扰动](fig/rs_robustness_alpha_0p3/scripts/make_robustness_figure.py) |
| 5 | [零温相图](paper/figure/phase_diagram.pdf) | [E3](studies/code/E3_phase_diagram/scripts/e3_make_figure_phase_combined.py) |
| 6 | [有限温度和零温的 AT 稳定性边界](paper/figure/at_stability.pdf) | [E1](studies/code/E1_quadrature_convergence/scripts/e1_plot_at_overlay.py) |
| 7 | [高斯模型的理论与训练对照](paper/figure/gaussian_comparison.pdf) | [E2](studies/code/E2_zero_temperature/scripts/e2_manuscript.py) |
| 8 | [图像分类和类中心几何](paper/figure/MNIST_FashionMNIST.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_figure8.py) |
| 9 | [图像模型的 FGSM 扫描](paper/figure/image_fgsm_response.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_replot_image_fgsm_df3.py) |
| 10 | [图像模型的高斯噪声扫描](paper/figure/image_gaussian_response.pdf) | [E6](studies/code/E6_multiclass_geometry/scripts/e6_replot_image_gaussian_df3.py) |

## 训练与扫描

完整环境使用 `python -m pip install -r requirements.txt`。本次在 Python 3.10、NumPy 2.0.1、SciPy 1.15.3、pandas 2.3.1、Matplotlib 3.10.5、PyTorch 2.8.0 和 TorchVision 0.23.0 上检查。GPU 训练时请安装与设备匹配的 PyTorch 和 TorchVision。运行 `.wl` 文件另需 Wolfram 环境。

原有的训练入口 `main.py` 默认包含 3 个数据集、49 个间隔和 3 个重复编号，共 441 组任务。重复编号参与结果路径的计算。下列命令先查看规模，再单独试跑一个任务。训练命令会按需下载数据，并在 `runs/` 下保存结果和权重。

```bash
python main.py --dry-run
python main.py --dataset MNIST --margin 1 --repeat 0 --epochs 1 --jobs 1
```

早期 Monte Carlo 程序可直接指定正则化参数和随机种子。下例只列出任务数，去掉 `--dry-run` 后才会计算，输出在 `data_M/`。

```bash
python theory/mpirun_M.py --margin 0.5 1.0 --delta 0.6 --lambda-w 0.01 0.05 0.1 --repeats 1 --seed 42 --jobs 2 --dry-run
python theory/scan_alpha_lambda.py --help
```

[图像实验](fig/mnist_fashionmnist_robustness_geometry/scripts/run_experiment.py)使用独立的编码器和冻结读出流程。将解压的 IDX 文件放入 `fig/mnist_fashionmnist_robustness_geometry/data/datasets/{MNIST,FashionMNIST}/raw/`。先运行小规模实验可检查数据格式和设备。

```bash
python fig/mnist_fashionmnist_robustness_geometry/scripts/run_experiment.py --mode pilot --dataset MNIST --device cpu
```

## 代码导航

- [fig](fig/) 按计算任务组织 RS 扫描、高斯实验、图像训练和连续扰动实验。每个任务有独立的配置和脚本。
- [studies](studies/) 收录求积收敛、零温极限、相图、对照实验和各向异性扩展。详见[模块索引](studies/README.md)。
- [limit_zero](limit_zero/) 和 [theory_reinforcement](theory_reinforcement/) 包含早期零温、AMP、有限温度及稳定性计算，以及 Wolfram 公式检查。
- [theory/extensions](theory/extensions/) 包含扰动分析和受限 1RSB/RFOT 诊断。受限扫描不能代替完整的 1RSB 全局优化。
- [code](code/) 与根目录的 notebook 保留早期探索和作图入口。旧版 `plot-fig-*.py` 和 notebook 沿用原图号，需要相应的历史运行数据。当前图号以本页表格为准。

## 快速检查

以下脚本可以在安装完整依赖后单独运行。图像扰动测试优先读取本地的 `MNIST_r0.npz`，没有权重时使用固定种子初始化的同构模型。图像数据读取和完整几何检查还需要上述 MNIST 文件。

```bash
python fig/gaussian_theory_experiment_comparison/tests/test_gradient.py
python fig/continuous_attack_robustness_geometry/tests/run_tests.py
python fig/continuous_attack_robustness_geometry/tests/test_attacks.py
python studies/code/E6_multiclass_geometry/tests/test_subset_geometry.py
# 需提供 MNIST 原始数据
python fig/mnist_fashionmnist_robustness_geometry/tests/test_geometry.py
```

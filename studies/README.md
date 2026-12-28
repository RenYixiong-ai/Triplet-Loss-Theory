# 扩展研究索引

各模块的参数位于 `config/`，程序位于 `scripts/`，共享求解器在 [common](code/common/)。执行实验前先查看脚本参数和默认网格。批量求解与训练可能耗时较长，部分分析脚本依赖前一阶段生成的完整结果。

| 模块 | 研究内容 | 主要入口 |
| --- | --- | --- |
| [E1](code/E1_quadrature_convergence/) | 求积收敛、分支复核和 AT 稳定性 | `e1_trace_at_line.py`、`e1_zt_trace_at_line.py`、`e1_plot_at_overlay.py` |
| [E2](code/E2_zero_temperature/) | 零温、有限温度及间隔扫描 | `e2_zeroT_scan.py`、`e2_finite_beta.py`、`e2_manuscript.py` |
| [E3](code/E3_phase_diagram/) | 相图、分支稳定性和初始化可达性 | `e3_phase_continuation.py`、`e3_reachability.py` |
| [E4](code/E4_supervised_baseline/) | 监督分类器及鲁棒性对照 | `e4_supervised_rs.py`、`e4_run_experiment.py` |
| [E5](code/E5_smoothing_hinge/) | 平滑损失与精确铰链损失 | `e5_tau_scan.py`、`e5_saturation_check.py` |
| [E6](code/E6_multiclass_geometry/) | 多类几何、类中心和子集实验 | `e6_subset_experiment.py`、`e6_figure8.py` |
| [E7](code/E7_ce_pgd_baseline/) | 交叉熵基线和相近干净准确率下的比较 | `e7_ce_encoder.py`、`e7_clean_matched.py` |
| [E8](code/E8_anisotropic/) | 各向异性协方差和谱扫描 | `e8_run_scan.py`、`e8_shrinkage_diag.py` |

## 数据流

1. 理论计算从各模块的配置和共享求解器开始。有限温度与零温求解分别保留残差、分支信息和扫描状态。
2. 高斯和图像训练由仓库根目录 [fig](../fig/) 下的实验模块完成。连续扰动分析需要相应的已训练模型。高斯模型的扰动按输入维数缩放，图像模型的预算以像素为单位。
3. 扩展实验通常把结果写到 `studies/data/processed/<模块>/<批次>/`，图件写到 `studies/figure/`。重新计算时使用新的批次名，便于区分输入和运行条件。
4. 若只查看现有图表，请从仓库根目录运行 `python reproduce.py`。它自动选择对应批次及配置，并把图号统一为图 2–10。

## 示例

在仓库根目录执行以下命令可检查可用选项，不会启动全量扫描。

```bash
python studies/code/E1_quadrature_convergence/scripts/e1_plot_at_overlay.py --help
python studies/code/E3_phase_diagram/scripts/e3_reachability.py --help
python studies/code/E5_smoothing_hinge/scripts/e5_tau_scan.py --help
```

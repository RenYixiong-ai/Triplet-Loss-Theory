# 绘图输入和结果表

这里的子目录复用程序预期的相对路径。运行 `python reproduce.py` 时，脚本把这些文件放入隔离的临时工作目录。原始训练集、网络权重、逐次日志和完整计算检查点均未打包。部分 NPZ 只保留重绘所需的数组或切片，不能作为完整训练检查点使用。

## 读图时需要区分的处理

- 图 2 和图 7 的[配置](../studies/code/E2_zero_temperature/config/manuscript_r1_m1_style.json)列明了 `linear_fill` 和 `exclude_runs`。在 α = 0.3、Δ = 0.6、间隔为 1.0 的零温点，原求解未通过残差阈值。绘图时使用相邻 0.9 与 1.1 两点做线性插值。该点不计入已验证的解。
- 图 7 在 α = 0.3、Δ = 0.6 时，对三处训练统计各排除了一个弱对齐重复。按（维数、间隔、重复编号）列出为（200，0.5，9）、（200，1.0，0）、（500，1.5，7）。[汇总表](fig/gaussian_theory_experiment_comparison/data/summary/summary.csv)保留原统计，[重复指标](fig/gaussian_theory_experiment_comparison/data/runs/)保留这两个维数的全部十次重复。重绘时重新计算相应统计，处理前后的值写入 `margin_audit.json`。
- 图 5 在各网格点按数值找到并通过收敛检查的 RS 分支比较能量。只找到零对齐解时显示该解。输入表保留分支、收敛状态和残差。
- 图 6 采用有限温度和零温的首次 AT 穿越记录。未穿越、未收敛及未决区间按源表状态区分，扫描上界不作为穿越点。
- 图 8–10 读取类中心测量、交叉熵基线及图像扰动汇总。比较 FGSM 和高斯噪声的排序时，应限定在干净准确率相近的间隔区间。

## 表格和其他输入

- [监督学习比较](studies/data/processed/E4_supervised_baseline/2026-11-18_main/comparison_table.csv)和[几何量比较](studies/data/processed/E4_supervised_baseline/2026-11-18_main/geometry_comparison_table.csv)
- [平滑与温度扫描](studies/data/processed/E5_smoothing_hinge/)和[各向异性扫描](studies/data/processed/E8_anisotropic/)
- [历史理论表](data/theory_results/)供早期脚本使用。运行 `plot-fig-alpha-lambda.py` 时，其输入路径为仓库根目录下的 `data/theory_results/alpha_lambda_phase_dF3_d08.csv`，可从这里复制同名表。

图 1 为静态示意图。图 2–10 的重绘不重新求解鞍点，也不重新训练模型。配置中的日期、实验编号和旧图号用于对应原始扫描批次。

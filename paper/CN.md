# TODO
1. 寻找相关领域国内老师的文章（潜在审稿人的文章）
2. 重新绘制Triplet Loss的图片
3. Replica method部分中 **引入序参量$M,q,Q$与其对偶序参量$\hat M, \hat q,\hat Q$** 逻辑能不能通顺。
4. Replica method部分更多的物理解释。
   

# Introduction

> 通过描述现在面临的困难，提出解决方案——Metric Learning（ML），然后介绍ML核心思想。介绍现有ML方法的理论分析，接下来说明副本方法已经广泛的用于分析神经网络。通过副本方法，得出ML通过距离(margin)分离类间距离背后的机制机理。
> 将国内做相关内容老师的文章全部引用

深度学习在视觉、语音与生成建模等任务中取得了广泛成功，而近年来对比学习（Contrastive Learning）因其能够直接塑造特征空间的几何结构而受到特别关注。其中，三元组损失（Triplet Loss）通过约束锚点、正样本和负样本之间的相对距离，使同类样本更加紧致、异类样本更加分离，已成为度量学习（Metric Learning）中最具代表性的目标函数之一。尽管这一方法在面部识别、检索与重识别等任务中显示出卓越性能，但其内部工作机制仍缺乏从理论角度的系统理解，这使得模型的行为在不同数据结构、噪声尺度或超参数设置下仍显得“经验驱动”而非“理论指导”。

尽管物理学已经发展出一系列用于研究高维复杂系统的理论工具，例如能量景观分析、平均场理论、玻尔兹曼机推理以及深度网络的统计力学描述，但这些方法主要集中于监督学习中交叉熵损失的泛化性能分析，或无监督学习结构中的能量模型行为。相比之下，对于对比学习，尤其是像 Triplet Loss 这类直接操作样本间距离的目标函数，其微观机制仍缺乏系统性研究。迄今为止，大量工作关注其经验性能或优化技巧，却鲜有从高维统计物理角度刻画其能量景观、序参量结构以及类内/类间距离动态的尝试。这使得我们虽然知道对比学习有效，却缺乏能够解释“为何有效”的理论框架，特别是在 margin 调节、噪声尺度、数据可分性变化等条件下，其内部机制如何驱动特征空间发生阶段性变化，仍是开放问题。

本文基于副本方法（Replica Method）构建了三元损失的统计物理描述，旨在揭示其在高维嵌入空间中的学习机制。我们将 Triplet Loss 写入有效哈密顿量并推导自由能的自洽方程，得到能够描述类间对齐、类内涨落与权重统计行为的序参量结构。理论分析显示，三元损失在训练过程中会自然诱导出类内距离的先增后减、类间距离的持续分离以及随数据可分性变化而出现的能量景观相变。当数据分布从可分到不可分过渡时，模型的统计结构会经历副本对称性的失稳，反映为对比学习内部从简单能量盆向多极复杂景观的演化。为了将理论推导与实际行为相衔接，我们进一步在高斯混合数据与 MNIST 上验证了这些机制，观察到类内紧致化、类间分离及可分性主导的阶段性变化均与理论预言高度一致。通过上述分析与验证，本文建立了一个系统框架，从微观机制层面解释了三元组损失如何塑造特征空间，从而为对比学习的理论建模和后续算法改进提供了基础。

# Triplet Loss

Triplet Loss提出了一种基于相对距离的度量学习思想，与传统的分类任务形成鲜明对比。在典型的分类中，模型多以交叉熵为目标，直接最小化预测分布与真实标签之间的差异，关注输出层的分类准确率；而Triplet Loss直接在特征空间中优化样本间的几何关系，力求同类样本更近、异类样本更远，从根源上塑造可度量、可检索的嵌入表示。

具体而言，Triplet Loss以“锚点”（anchor）($x_a$)、“正样本”（positive）($x_p$) 与“负样本”（negative）($x_n$) 组成三元组，要求在嵌入空间中 ($x_a$) 更接近 ($x_p$) 而远离 ($x_n$)，见图一。为便于理论分析与正则化，我们将损失写作
$$\mathcal{L} = \sum_{\{x_a, x_p, x_n\}}\operatorname{ReLU}\big( d\left(f(x_a), f(x_p)\right) - d\left(f(x_a), f(x_n)\right) + d_f \big) + \frac{\lambda}{2}\lVert w\rVert^2$$

其中$f(\cdot)$ 是特征提取/嵌入网络；$d(\cdot,\cdot)$ 为距离度量（常用欧氏距离或余弦相似度）；$d_f$ 是间隔（margin），用于确保“正样本比负样本更近且至少相差 $d_f$”；$\operatorname{ReLU}(z)=\max(0,z)$ 实现铰链式惩罚，只有当约束被违反时才产生损失；$w$ 表示网络参数；$\frac{\lambda}{2}\lVert w\rVert^2$ 为 (L_2) 正则项，用以控制模型复杂度、抑制过拟合；$\lambda>0$ 为正则强度超参数。当$\operatorname{ReLU}$项为零时，表示三元约束已满足，无需进一步惩罚。

这种三元相对距离的优化方式，使监督信号不仅作用于类别决策边界，更直接塑形隐藏层的几何结构：促进类内紧凑与类间分离同时成立，提高跨域与长尾场景的判别稳健性，并在检索、重识别、人脸识别等依赖嵌入质量的任务中展现出更好的泛化与可迁移性。

![](./TL.png)
```图一：Triplet Loss示意图。```


# Replica method

> 合成数据集的构建方法
> 选择合适网络
> 副本方法
> 结果

为便于对Triplet Loss进行理论分析，我们首先构造一个可控的合成数据集。该数据集采用双类别高斯混合模型，其中每个样本的标签 ($y\in\{+1,-1\}$)，对应两类数据分布。给定标签 ($y$) 后，输入数据点 ($x$) 服从如下条件高斯分布$ x \sim \mathcal{N}\left(\frac{m y}{N}, \frac{\Delta^2}{N}\right)$, 其中，参数 ($m$) 控制两类数据在均值上的分离程度，即类间可分性；($\Delta$) 表示噪声或数据散度，决定类内波动的大小；($N$) 为特征维度的归一化尺度，用于在高维极限下保持能量量级一致。该高斯混合数据集结构简单但可解析，既能体现类别间的可分性，又便于在后续的Replica平均框架下对Triplet Loss的统计性质与能量景观进行解析研究。

在理论分析中，为了清晰地刻画参数 ($w$) 与输入数据分布之间的关系，从而揭示Triplet Loss在高维极限下对特征分离与泛化性能的影响机制，采用简洁的前馈模型——感知机（Perceptron）。感知机是一种线性分类器，其基本形式为
$$f(x) = \mathrm{tanh}(w \cdot x),$$
其中 ($x \in \mathbb{R}^N$) 表示输入特征向量，($w \in \mathbb{R}^N$) 为可学习的权重参数，($\mathrm{tanh}(\cdot)$) 为激活函数，用于输出类别标签 $y$。

考虑输入的数据维度$N$，训练的数据集大小为$P$，定义$\alpha = \lim_{N\to \infty,P\to \infty} \frac{P}{N}$。模型的配分函数为：
$$
Z(\beta, x, \lambda, d_F) = \int dw \exp^{-\beta \mathcal{L}}
$$

其中$\beta$是温度。通过replica方法，可以得到模型自由能 $-\beta f = \langle \ln Z\rangle = \lim_{n\to 0, N\to \infty}\frac{\ln \langle Z^n\rangle}{nN}$，
$\langle\cdot\rangle$表示对于数据的求和，$n$是副本参量。可以得到：
$$
\mathbf{E}_{x_1, x_2, y_1, y_2} Z^n = \sum_{y_1, y_2}\int dx_1 dx_2 \int \prod_a^n d w_a \exp^{-\beta \mathcal{L}}
$$

通过引入序参量$M,q,Q$与其对偶序参量$\hat M, \hat q,\hat Q$，可以得到：

$$
-\beta f = \mathrm{Extr}_{M,q,Q,\hat{M},\hat{q},\hat{Q}} 
\left[ \hat{M}M + \hat{q}q - \frac{\hat{Q}Q}{2} + 
\Psi_S(\hat{Q}, \hat{q}, \hat{M}) + 
\Psi_E(Q, q, M)\right], 
$$

其中熵项$\Psi_S(\hat{Q}, \hat{q}, \hat{M})$为：

$$
\Psi_S(\hat{Q}, \hat{q}, \hat{M}) 
= \frac{1}{2} \ln \frac{2\pi}{2\hat{q}+2\beta_\mathrm{w}-\hat{Q}} + 
\frac{M^2 - \hat{Q}}{2(2\hat{q}+2\beta_\mathrm{w}-\hat{Q})},
$$

能量项$\Psi_E(Q, q, M)$为：
$$
\Psi_E(Q, q, M)
= \alpha \, \mathbb{E}_{\mathbf{v}} \int D\mathbf{u} 
\, e^{-\beta \mathcal{H}(y_1, y_2, \mathbf{v}_1, \mathbf{v}_2, \mathbf{u}_1, \mathbf{u}_2)},
$$

有$\mathbf{y} = (y_1, y_2), \mathbf{v} = (v_1, v_2), \mathbf{u} = (u_1, u_2)$，$D\mathbf{v}$是高斯测度。其中有效哈密顿量在Triplet Loss下写为：
$$
\mathcal{H} = \sum_{\{x_a, x_p, x_n\}}\operatorname{ReLU}\big( d\left(f(x_1), f(x_2)\right) - d\left(f(x_1), f(x_3)\right) + d_f \big).
$$


在副本对称的假设下，各个序参量的自洽方程可写为：

$$
\hat{q} = \frac{\alpha \beta \Delta^2}{2} 
\, \mathbb{E}_{\mathbf{y}, \mathbf{v}}
\Big[ \langle\langle  \mathcal{H}_{11} + \mathcal{H}_{22} + \mathcal{H}_{33} - \beta(\mathcal{H}_1^2 + \mathcal{H}_2^2+ \mathcal{H}_3^2)  \rangle\rangle \Big],
$$

$$
\hat{Q} = - \alpha \beta^2 \Delta^2 \,
\mathbb{E}_{\mathbf{y}, \mathbf{v}}
\Big[ \langle \langle\mathcal{H}_1 \rangle\rangle^2 + \langle \langle\mathcal{H}_2 \rangle\rangle ^2 + \langle \langle\mathcal{H}_3 \rangle\rangle ^2\Big],
$$

$$
\hat{M} = \alpha \beta m \,
\mathbb{E}_{\mathbf{y}, \mathbf{v}}
\Big[ y_1 \langle \langle\mathcal{H}_1 +\mathcal{H}_3\rangle\rangle + y_2 \langle \langle\mathcal{H}_2 \rangle\rangle \Big],
$$

$$
q = (2\hat{q} - \hat{Q} + \beta \lambda_w)^{-1}
    + \frac{\hat{M}^2 - \hat{Q}}{(2\hat{q} - \hat{Q} + \beta \lambda_w)^2},
$$

$$
Q = \frac{\hat{M}^2 - \hat{Q}}{(2\hat{q} - \hat{Q} + \beta \lambda_w)^2},
\quad
M = \frac{\hat{M}}{(2\hat{q} - \hat{Q} + \beta \lambda_w)}.
$$

其中，符号  
$$
\langle\langle \bullet \rangle \rangle 
= \frac{\int D\mathbf{u} \, e^{-\beta \mathcal{H}} \bullet}
       {\int D\mathbf{u} \, e^{-\beta \mathcal{H}}}
$$
表示在给定哈密顿量 \(\mathcal{H}\) 下的热平均；$\mathcal{H}_i=\frac{\partial H}{\partial x_i}$, $\mathcal{H}_{ii}=\frac{\partial^2 H}{\partial x_i\partial x_i}$。同时可以计算泛化误差:

$$
\varepsilon_g^{\mathcal{C}} 
= \big\langle \Theta[-y \, z(\mathbf{x}, \mathbf{w})] \big\rangle_{\mathbf{w}, P(\mathbf{x}, y)}
= \frac{1}{2} \left[ 1 - \operatorname{erf}\!\left( \frac{M m}{\Delta \sqrt{2 q}} \right) \right],
$$

其中，$\langle \cdot \rangle$ 表示对测试数据分布以及根据玻尔兹曼分布得到的最优权重配置的平均；$$\Theta(\cdot)$ 为阶跃函数，$\operatorname{erf}(\cdot)$ 为误差函数。因此，模型的泛化精度可写为$1 - \varepsilon_g^{\mathcal{C}}$.

# Experment



为验证理论分析中的关键预言，我们首先在合成数据集上进行系统实验，并将结果与副本方法所得理论预测进行比对。随后，我们将方法推广至真实图像任务（MNIST），以检验三元损失在实际网络训练中的几何行为是否延续理论所揭示的结构。

## Phase Transition in Replica Order Parameters

我们首先考察副本方法中序参量的行为随数据分布噪声（即高斯标准差 $\sigma$）的变化情况。通过数值求解自由能极值下的自洽方程组，我们发现在数据可分辨区域（小 $\sigma$），序参量 $M$（类间对齐度）稳定收敛至非零常数，表示模型可以在高维嵌入空间中明确区分两类样本。而当 $\sigma$ 增大进入不可分辨区域，$M$ 不再收敛至固定值，而是呈现区间内的振荡行为，伴随 $q, Q$ 的发散趋势，表明系统进入由噪声主导的高度不确定状态。这种从单一极值点到多解振荡结构的转变，对应副本方法中的对称态向对称破缺态的过渡（replica symmetry breaking），表征了模型能量景观由单一稳定盆地转向复杂多极谷结构的相变过程。这一现象揭示出：三元损失在高维系统中仍表现出清晰的统计物理相结构，其可分性依赖于输入分布的类间间隔与类内噪声之比。

## Comparison Between Theory and Synthetic Gaussian Experiments

为了检验副本方法所预言的几何行为是否可以在实际训练中复现，我们在前述高斯混合生成的数据上训练单层感知机网络，并绘制 margin 参数 $d_F$ 与标准差 $\sigma$ 所构成的二维相图。通过与理论计算所得到的类间距离（inter-class distance）与类内距离（intra-class distance）所形成的“分类能力区域”进行比对，可以清晰地观察到：只有在 $\sigma$ 较小（可分区）且 $d_F$ 大于某一临界值的区域，模型才具有良好的判别能力，并呈现稳定的低泛化误差区间。这种规律不仅与自由能极值结构一致，也说明三元损失能否成功分类的主导因素是类间距离对 margin 的响应结构，而非类内收缩本身。特别地，在理论和实验相图的边界区域中，我们观察到相似的相变行为，即判别能力随 $d_F$ 突然提升的拐点，进一步验证了副本方法对于模型可分结构的预判能力。

## Extension to MNIST and Empirical Geometry Analysis

最后，我们将分析拓展至真实数据集 MNIST，采用与合成实验相同的单层感知机结构进行训练。实验表明：当 $d_F$ 保持在合适范围（如 1.5–2.5）时，模型的测试准确率稳定维持在 98% 左右。通过统计嵌入空间的类间与类内距离演化过程，我们发现类间距离随着训练逐步增大，与理论相图中 margin 增大引发类别分离加剧的行为一致。同时，类内距离则呈现出**“先上升后下降”的非单调过程**，这与副本理论中的能量项响应结构高度吻合。在训练初期，当 $d_F$ 较小，损失主要来源于 $d_+ - d_-$ 的相对大小，类内样本易于被推离锚点，导致类内距离上升；而在 $d_F$ 较大时，损失函数的主导项变为 $d_- - d_F$，模型开始收缩类内特征以更有效地满足 margin 约束，从而带来类内距离的下降。这一类内压缩过程也带来了对输入扰动更强的鲁棒性，表现为测试集泛化能力的进一步提升。该实验结果不仅印证了理论分析中的微观机制，也展示出三元损失在实际任务中所遵循的学习路径确实可被系统刻画和预言。







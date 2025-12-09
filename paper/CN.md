# TODO
1. 寻找相关领域国内老师的文章（潜在审稿人的文章）
2. 重新绘制Triplet Loss的图片
3. Replica method部分中 **引入序参量$M,q,Q$与其对偶序参量$\hat M, \hat q,\hat Q$** 逻辑能不能通顺。
4. Replica method部分更多的物理解释。
   

# Introduction

> 通过描述现在面临的困难，提出解决方案——Metric Learning（ML），然后介绍ML核心思想。介绍现有ML方法的理论分析，接下来说明副本方法已经广泛的用于分析神经网络。通过副本方法，得出ML通过距离(margin)分离类间距离背后的机制机理。
> 将国内做相关内容老师的文章全部引用

深度学习在视觉、语音与生成建模等任务中取得了广泛成功，而近年来对比学习（Contrastive Learning）因其能够直接塑造特征空间的几何结构而受到特别关注。其中，三元组损失（Triplet Loss）通过约束锚点、正样本和负样本之间的相对距离，使同类样本更加紧致、异类样本更加分离，已成为度量学习（Metric Learning）中最具代表性的目标函数之一。尽管这一方法在面部识别、检索与重识别等任务中显示出卓越性能，但其内部工作机制仍缺乏从理论角度的系统理解，这使得模型的行为在不同数据结构、噪声尺度或超参数设置下仍显得“经验驱动”而非“理论指导”。

统计物理学方法已在神经网络理论中发挥重要作用，从早期感知机与Hopfield模型的容量分析，到近年来对深度网络损失景观、优化动力学和泛化行为的建模，均取得了丰富成果。然而，现有理论主要集中在基于交叉熵或二元损失函数的监督学习中，尤其在感知机模型中，副本方法与平均场理论已成功刻画了其泛化误差与相变行为。相比之下，对于对比学习，尤其是 Triplet Loss 这类基于样本间相对距离的三元损失函数，其微观机制尚未受到充分关注。

本文基于副本方法深入研究对比学习中的三元损失函数，揭示其在高维嵌入空间中的学习机制。我们将 Triplet Loss 写为有效哈密顿量并推导自由能的自洽方程，得到类间、类内与超参数的关联性。理论分析显示，三元损失在训练过程中会自然诱导出类内距离的先增后减、类间距离的持续分离。为了将理论推导与实际行为相衔接，我们进一步在MNIST 上验证了这些机制，观察到类内紧致化、类间分离均与理论高度一致。通过上述分析与验证，本文建立了一个系统框架，从微观机制层面解释了三元组损失如何塑造特征空间，从而为对比学习的理论建模和后续算法改进提供了基础。

# Triplet Loss

Triplet Loss 直接在特征空间中优化样本间的几何关系，与传统分类任务中的目标函数形成鲜明对比。在常规分类中，模型通过最小化预测分布与真实标签之间的差异，以提升输出层的判别准确率；而 Triplet Loss 则引导模型构建一个嵌入空间，使同类样本之间的距离更小、异类样本之间的距离更大，从而在表示层面实现更强的可判别性与可检索性，并赋予特征明确的几何结构。这种基于三元相对距离的优化方式，使监督信号不仅作用于输出端的分类决策，更直接调控隐藏层的嵌入结构，有效实现类内紧致、类间分离的目标。

Triplet Loss以“锚点”（anchor）($x_a$)、“正样本”（positive）($x_p$) 与“负样本”（negative）($x_n$) 组成三元组，要求在嵌入空间中 ($x_a$) 更接近 ($x_p$) 而远离 ($x_n$)，见图一。为便于理论分析与正则化，我们将Triplet Loss写为
$$\mathcal{L} = \sum_{\{x_a, x_p, x_n\}}\operatorname{ReLU}\big( d_+ - d_- + d_f \big) + \frac{\lambda}{2}\lVert w\rVert^2$$

其中$d_+=d\left(f(x_a), f(x_p)\right)$，$d_-=d\left(f(x_a), f(x_n)\right)$,$f(\cdot)$ 是特征提取/嵌入网络；$d(\cdot,\cdot)$ 为距离度量（常用欧氏距离或余弦相似度）；$d_f$ 是间隔（margin），用于确保“正样本比负样本更近且至少相差 $d_f$”；$\operatorname{ReLU}(z)=\max(0,z)$ 实现铰链式惩罚，只有当约束被违反时才产生损失；$w$ 表示网络参数；$\frac{\lambda}{2}\lVert w\rVert^2$ 为 (L_2) 正则项，用以控制模型复杂度、抑制过拟合；$\lambda>0$ 为正则强度超参数。当$\operatorname{ReLU}$项为零时，表示三元约束已满足，无需进一步惩罚。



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



我们在 MNIST 数据集上验证理论分析的有效性，该数据集包含 60,000 张训练图像和 10,000 张测试图像，每张图像为 (28 \times 28) 的灰度手写数字图像。实验采用一个两层全连接神经网络作为特征编码器：输入图像首先展平为 784 维向量，经线性变换映射至 256 维隐藏表示后接 ReLU 激活，再通过第二层线性映射至 64 维嵌入空间，并施加 (\ell_2) 归一化以提升距离度量稳定性。训练采用 Triplet Loss 构造三元组 ((x_a, x_p, x_n))，优化器为 Adam，初始学习率设为 (1 \times 10^{-3})，批大小为 256。每轮训练中动态采样正负样本对，增强训练多样性，共训练 50 个 epoch，并在测试集上评估最终嵌入的判别能力与几何结构。


最后，我们将分析拓展至真实数据集 MNIST，采用与合成实验相同的单层感知机结构进行训练。实验表明：当 $d_F$ 保持在合适范围（如 1.5–2.5）时，模型的测试准确率稳定维持在 98% 左右。通过统计嵌入空间的类间与类内距离演化过程，我们发现类间距离随着训练逐步增大，与理论相图中 margin 增大引发类别分离加剧的行为一致。同时，类内距离则呈现出**“先上升后下降”的非单调过程**，这与副本理论中的能量项响应结构高度吻合。在训练初期，当 $d_F$ 较小，损失主要来源于 $d_+ - d_-$ 的相对大小，类内样本易于被推离锚点，导致类内距离上升；而在 $d_F$ 较大时，损失函数的主导项变为 $d_- - d_F$，模型开始收缩类内特征以更有效地满足 margin 约束，从而带来类内距离的下降。这一类内压缩过程也带来了对输入扰动更强的鲁棒性，表现为测试集泛化能力的进一步提升。该实验结果不仅印证了理论分析中的微观机制，也展示出三元损失在实际任务中所遵循的学习路径确实可被系统刻画和预言。



# Caption
* 示意图


模型在测试集中正确率与$d_F\in (0.0, 4.5)$中关系不大\[见Fig3\]，该现象与理论模型在可分辨情况下一致\[见Fig2(b)\]；为了测试模型的分割的边界是否明晰，我们对模型采用Fast Gradient Sign Method（FGSM）攻击，攻击后的正确率随着$d_F$增加而增强，$d_F$可以有效的调控分类边界。通过统计嵌入空间的类间与类内距离演化过程，类内距离则呈现出**“先上升后下降”的非单调过程**，这与理论在近似可分情况$\Delta\approx 0.5$\[见Fig2(d)\]吻合。在训练初期，当 $d_F$ 较小，损失主要来源于 $d_+ - d_-$ 的相对大小，类内样本易于被推离锚点，导致类内距离上升；而在 $d_F$ 较大时，损失函数的主导项变为 $d_- - d_F$，模型开始收缩类内特征以更有效地满足 margin 约束，从而带来类内距离的下降。这一类内压缩过程也带来了对输入扰动更强的鲁棒性，表现为测试集泛化能力的进一步提升。该实验结果不仅印证了理论分析中的微观机制，也展示出三元损失在实际任务中的有效性。


首先观察测试集上的分类准确率随 margin 超参数 (d_F \in (0.0, 4.5)) 的变化趋势，发现其整体变化较小，呈现出一定程度的稳定性。这一现象与理论模型在可分辨区域（即类间距离较大、噪声较小）所预言的性能平台区一致，对应于 Fig.~2(b) 中相图所示的高精度区域（参见 Fig.~3）。为了进一步评估模型在不同 (d_F) 设置下的判别边界清晰程度，我们引入 Fast Gradient Sign Method（FGSM）对抗攻击，对输入样本施加微小扰动以测试模型鲁棒性。实验结果显示，攻击后的准确率随着 (d_F) 的增加而显著提升，表明更大的 margin 促使模型形成更加清晰、具有稳定性的分类边界。这进一步验证了 (d_F) 在调控几何边界与鲁棒性方面的核心作用。

此外，我们统计了训练过程中嵌入空间中类间距离与类内距离的演化轨迹，发现类内距离 (D_+) 呈现出典型的非单调变化趋势：先上升后下降。该现象与理论分析中在近似可分条件 (\Delta \approx 0.5) 下预测的结果一致（参见 Fig.~2(d)）。具体而言，在训练初期，当 (d_F) 较小时，Triplet Loss 的主导项为 (d_+ - d_-)，模型倾向于推动正样本远离锚点，以满足相对距离约束，导致类内特征分布发散。而当 (d_F) 增大时，损失函数的主导项转变为 (d_- - d_F)，模型需通过压缩类内距离来确保 margin 约束得以满足，从而导致 (D_+) 在后期逐步下降。这一由 (d_F) 超参主导的几何演化路径揭示了 Triplet Loss 在高维特征空间中如何引导嵌入结构的动态调节：在保持较高准确率的同时实现更优的判别边界结构与鲁棒性增强。这些实验结果不仅印证了理论推导中的微观机制，也展示出 Triplet Loss 在实际任务中构造可判别且鲁棒嵌入的有效性。


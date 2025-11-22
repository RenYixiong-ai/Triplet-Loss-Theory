# TODO
1. 寻找相关领域国内老师的文章（潜在审稿人的文章）
2. 重新绘制Triplet Loss的图片
3. Replica method部分中 **引入序参量$M,q,Q$与其对偶序参量$\hat M, \hat q,\hat Q$** 逻辑能不能通顺。
4. Replica method部分更多的物理解释。
   

# Introduction

> 通过描述现在面临的困难，提出解决方案——Metric Learning（ML），然后介绍ML核心思想。介绍现有ML方法的理论分析，接下来说明副本方法已经广泛的用于分析神经网络。通过副本方法，得出ML通过距离(margin)分离类间距离背后的机制机理。
> 将国内做相关内容老师的文章全部引用

深度学习已经得到广泛应用，在生成任务、预测任务、分类任务上以已经得到广泛的应用，并且获得显著成就。然而部分数据虽然属于不同的类别但是相互之间十分相似，为了处理样本相似的问题，提出了Metric Learning（ML）方法。ML通过调控不同类别在隐藏层上的流形，使得相同类别聚类到相近区域，不同类别聚类到不同区域。ML在人脸识别上取得优秀的表现，但是这个方法缺少一些理论理解，目前在两元损失上已经有一些分析结果，本文通过副本方法，针对更为普适的三元损失函数进行分析。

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

> 首先介绍合成数据集的实验。
> 1. 合成数据集的生成方式
> 2. 网络结构是什么（输入维度，输出维度）
> 3. 优化器是什么？超参数如何设置？
> 4. 其它补充
> 然后对比实验结果与理论结果的分析，正确率与方差、dF的相图，距离与dF的图。
> 接下来网络在MNIST数据集上的表现能力，并通过PCA表现降维之后的图片。


合成数据生成两类，分别为均值分别为1和-1，拥有相同的方差sigma，数据的维度是$n=10$，具体代码为```np.random.multivariate_normal(mu1, sigma, size=n)```，训练集中两类样本分别为$30000$个，测试集中每类样本分别为$500$个。网络为单层感知机，$z=\tanh(W X)$，输入维度为$n=10$，输出维度为$1$。

在$sigma=4$的情况下，得到正确率随$dF$变化的图像，
![](./accuracy_vs_dF_sigma_fixed.png)

通过副本方法得到泛化误差随$dF$变化的曲线：
![](./triplet_loss_plot.png)

以及$sigma，dF$关于正确率的相图
![](./grid_search_results.png)

在MNIST数据集合上进行实验（这里应该有一个表格），得到如下的结果：

![](./MNIST.png)
![](./MNIST_D_inter.png)
![](./MNIST_D_intra.png)







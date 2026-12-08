# 原参数 Evidence 方法记录

方法名称：基于 Dirichlet 证据的可靠性门控残差融合。

本记录描述项目实际实现，不把它等同于标准 Dempster–Shafer 融合、完整贝叶斯后验融合或已经校准的不确定性估计器。几何分支输出普通分类 logits；只有辅助分支构造 Dirichlet 参数。

## 1. 输入和几何基线

四个类别按 Face、Hand、Leg、Trunk 排列。单根纤维使用25个三维坐标点，以及20条近邻纤维。几何网络是 Neighbor3D/TractCloud-style 骨干：目标纤维与每条近邻逐点拼接为6维，经共享 Linear6→64/ReLU，沿近邻维 max pooling，再由 PointNet 编码器得到1024维特征，分类头输出4维原始 logits，记为 z_g。

先单独训练几何网络；辅助阶段冻结全部参数，并保持 eval 模式，固定 BatchNorm running mean/variance 和关闭几何分类头 dropout。梯度不更新几何分支。

辅助输入包括两端点的6维坐标 x_ep，以及两端点 BOLD 序列 X_bold∈R^(2×T)。当前 CHCP 数据 T=288。输入来自既有验证H5，不在模型内额外引入ROI编号或标签特征。

## 2. 辅助特征编码

端点坐标编码：Linear6→64、BatchNorm、ReLU、Linear64→128、BatchNorm、ReLU，得到 h_ep∈R^128。

两端点 BOLD 使用同一个1D-CNN（共享权重）分别编码。每个端点的编码器为：

1. Conv1d1→64，kernel7/stride2/padding3，BatchNorm/ReLU，MaxPool2/stride2；
2. Conv1d64→128，kernel5/stride2/padding2，BatchNorm/ReLU，MaxPool2/stride2；
3. Conv1d128→256，kernel3/stride2/padding1，BatchNorm/ReLU，AdaptiveAvgPool1d(1)。

对两个256维端点特征逐元素取最大值，得到 h_fMRI∈R^256。这个 fMRI 编码/聚合在 eval 模式下对端点信号交换具有对称性；6维端点坐标MLP本身没有相同的交换不变性，因此不能声称整个网络严格端点顺序不变。

拼接 h=[h_ep;h_fMRI]∈R^384。证据头为：

Linear384→256 → BatchNorm → GELU → Dropout0.3 → Linear256→64 → GELU → Linear64→4。

## 3. 证据和 Dirichlet 参数

对证据头的输出 a_c 使用 Softplus：

e_c = softplus(a_c) ≥ 0；α_c = e_c + 1；S = Σ_c α_c。

辅助 Dirichlet 分布为 Dir(α)，其均值类别概率 q_c=α_c/S。这里 q 只是辅助分支的概率表示，不是最终融合概率。

## 4. 可靠性门控和有界修正

先计算辅助对数概率并去掉四类均值：

ℓ_c = log(α_c) − log(S)；t_c = ℓ_c − (1/4)Σ_j ℓ_j。

总证据量 E=Σ_c e_c。

实现中有一个可训练标量 θ=log_prior_strength，初始值0。令 κ=clip(exp(θ),0.1,100)，初始 κ=1。

可靠性门控 r=E/(E+4κ)。κ越大，同样证据量下门控越小。它只参与这个门控，不替代 α=e+1 中固定的加1，也没有把几何分支转换为 Dirichlet 分布。

原参数修正幅度 M=2：

Δz_c = r M tanh(t_c/M)。

最终 logits 为 z_final,c=z_g,c+Δz_c，最终类别概率 p=softmax(z_final)，预测类别 argmax_c z_final,c。

每类修正满足 |Δz_c|≤2r≤2。这限制了辅助影响，但不能保证只纠正基线错误；正确的基线预测也可能被改变。类别间相对 logit 差值的变化最多可接近4。

## 5. 损失函数

主分类损失为最终融合预测上的类别加权交叉熵，训练集类别权重 w_c=N/(4N_c)。PyTorch weighted-mean CE 对一个batch计算 Σ_i w_yi[-log p_yi]/Σ_i w_yi。

辅助证据损失：

L_evid = mean_batch[ψ(S) − ψ(α_y) + 0.01 Σ_(c≠y) e_c]。

ψ 为 digamma 函数。前半部分是 Dirichlet 下真实类别的期望负对数概率；后半部分惩罚非真实类别的证据。辅助项按样本直接平均，没有再乘主CE使用的类别权重。

总损失：L = L_weighted_CE(z_final,y) + 0.1 L_evid。

因此总损失中错误类别证据惩罚的实际乘数为0.1×0.01=0.001。当前实现没有额外的 Dirichlet-to-uniform KL 项、Dempster正交合成规则或置信度后处理校准。

## 6. 初始化和原参数

证据头最后一个 Linear64→4 的权重、偏置均初始化为0。因此初始四类证据均为softplus(0)=ln2，四类辅助概率均为1/4。去均值后 t=0，所以初始修正严格为0，初始融合预测等于几何预测。

注意：初始证据不是0，门控r也不是0（κ=1时约0.409）；修正为0来自四类均匀证据的中心化。

| 参数 | 原始设置 |
|---|---:|
| 类别数 | 4 |
| 端点坐标特征 | 128维 |
| fMRI特征 | 256维 |
| 证据头 | 384→256→64→4 |
| 证据头 Dropout | 0.3 |
| 辅助证据损失权重 | 0.1 |
| 错误类别证据惩罚系数（辅助项内部） | 0.01 |
| 修正幅度 M | 2.0 |
| 门控强度 κ 初值/范围 | 1.0/[0.1,100]，可学习 |
| α 中固定的先验加项 | 每类+1 |
| 证据头末层初始化 | 权重0、偏置0 |

## 7. 与 DirectSum 的区别

DirectSum：辅助头直接产生4维 logits，z_final=z_g+z_aux。

Evidence：辅助头先产生非负证据，再用证据相对分布决定修正方向、证据总量和可学习κ调节修正强度，并使用tanh限制修正幅度。z_final=z_g+rM tanh(center(log(α/S))/M)。

这是一种证据控制的残差修正，不是将两个 Dirichlet 后验直接融合。r 是学习出的门控量，不应在未校准验证前解释为真实正确率。

## 8. 方法参数与训练协议分开记录

此前已完成并报告 Accuracy88.65±0.87%的200人五折结果使用：AdamW，LR1e-4，矩阵参数WD0.001、偏置/一维参数WD0，batch512，Cosine（几何最大30/辅助最大20），辅助梯度裁剪5。每折外层160/40；内部128/32选择轮数，之后以全部160人重新训练，外层40人评估。原参数Evidence各折辅助重训轮数为1/3/2/5/1，几何为5/4/9/4/5。

当前论文benchmark保留上述 Evidence 结构及0.1/2核心参数，但改为与论文匹配的 Adam、WD0、固定完整30+20、不早停，且没有前述辅助梯度裁剪。因此两轮结果不能混为同一训练协议。

## 9. 实现位置

- 模型定义：`code/novel_fusion_batch2_models.py`，`FrozenNeiDirichletEvidence`，包含证据计算、融合和辅助损失。
- 冻结逻辑：`code/novel_fusion_models.py`，`FrozenNeighborFusionBase`。
- 缓存等价训练路径：`code/auxiliary_training.py`，`EvidenceCached.forward_cached`，输出原始融合logits给交叉熵；模型原始forward输出log_softmax，两种输出对应同样的分类概率。
- 已完成五折训练协议：`code/regularization.py`。
- 当前论文benchmark接口：`../paper_benchmark_20261115/code/benchmark_models.py` 与 `paper_benchmark.py`。

以上 code/ 路径相对于本记录所在的 evidence_tuning_20261112 目录。

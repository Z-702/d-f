# dMRI 置信度 + fMRI Gate Fusion + Evidence

这一组模块对应 HO × HCP 等面积 AF 实验。可以在仓库根目录直接使用 `from af.model import Neighbor3DLogits, build_evidence, AccuracyGate, fit_bold_support, predict_bold_support`。

1. [evidence.py](evidence.py) 中的 `Neighbor3DLogits(4, k=20)` 接收 `[batch, 3, 25]` 的纤维和 `[batch, 20, 3, 25]` 的近邻。先用训练受试者拟合主干，再将它传给 `build_evidence(backbone)`。有序双端 CNN 接收 `[batch, 2, 36]` 的 BOLD，顺序为额叶端和后颞端，每端先 Story 18 帧，再 Math 18 帧。调用 `evidence.forward_cached(geometry_logits, xyz, bold)` 产生候选四类 logits，`xyz` 为两端拼成的 6 维坐标。原实验训练 Evidence 时，在加权交叉熵上加 `0.1 * evidence.auxiliary_loss(labels)`。
2. [accuracy_gate.py](accuracy_gate.py) 含温度校准、双端及单端 BOLD 支持模型、17 维门控特征和 16 隐单元 MLP。用基础训练集的波形、双端索引和四类标签拟合 `fit_bold_support(waves, pairs, labels)`。在 Gate 拟合、阈值选择和留出集分别调用 `predict_bold_support(models, pairs)`，生成这三路支持概率。
3. `AccuracyGate.fit(geometry_fit, evidence_fit, labels_fit, geometry_tune, evidence_tune, labels_tune, support_fit=..., support_tune=...)` 接收两个独立受试者划分的 NumPy 数组。第一组拟合几何温度和 Gate，第二组选净纠正数最大的阈值。`gate.predict(geometry_test, evidence_test, support=...)` 返回四类概率、是否接受改判及效用分数。Zero-BOLD 控制用零波形训练和运行 Evidence，并在拟合与预测 Gate 时都省略 BOLD 支持。

标签编码为 `0` 两端未命中、`1` 仅 Broca、`2` 仅后颞、`3` 双端命中。原五折每折使用 128 人拟合几何、Evidence 和 BOLD 支持分类器，24 人拟合温度和 Gate，8 人选择阈值，40 人留出测试。模型的几何温度用于门控特征。

- [原始训练调用和 Real/Zero-BOLD 对照](../experiments/chcp_af_ho200_accuracy_gate_20261203/code/run_ho_gate.py)
- [原始 HCP 等面积训练入口](../experiments/chcp_af_ho_hcp_surface_20261205/run_hcp_area.py)
- [原始 Gate 实现](../experiments/chcp_af_dk200_accuracy_gate_20261130/code/run_accuracy_gate.py)

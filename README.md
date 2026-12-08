# dMRI + fMRI 白质纤维分类

| 目录 | 实验代码 | 汇总结果 |
| --- | --- | --- |
| [af/](af/README.md) | 弓状束，Broca 与后颞端点，FreeSurfer、HO、LanA、HCP 图谱及 BOLD 融合 | [AF 指标](af/results/metrics.csv) · [配对 Accuracy 增益](af/results/paired_accuracy.csv) |
| [cc/](cc/README.md) | 胼胝体，CC4 Hand/Foot、CC5 和 M1/S1 四分类 | [CC 指标](cc/results/metrics.csv) |
| [cst/](cst/README.md) | 皮质脊髓束，原版 Evidence、正则化与当前 Motor BOLD Gate | [CST 指标](cst/results/metrics.csv) |

**dMRI 置信度 + fMRI Gate Fusion + Evidence** 从 [af/model/](af/model/README.md) 开始。这里可以直接导入 AF 模型，原始训练代码也可按实验追溯。

每类实验的历史脚本保留各自的运算参数和服务器运行目录。部署时按所选实验配置输入路径、注册工具及先前处理产物。当前模型模块只依赖 Python、NumPy、SciPy、scikit-learn 和 PyTorch，导入时无需研究服务器数据。

结果 CSV 仅包含完成实验的五折聚合指标，均值和折间标准差均用 0–1 小数保存。不同图谱定义的标签应各自对照基线。本仓库包含代码、少量配置及汇总结果。个体影像、纤维数据、VTK/VTP、模型权重、逐样本预测和凭据留在研究环境。

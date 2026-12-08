# AF 弓状束

- [模型](model/README.md) 包含几何主干、双端 Story/Math Evidence、温度校准和 Accuracy Gate。
- [HO × HCP S1200 等面积训练入口](experiments/chcp_af_ho_hcp_surface_20261205/run_hcp_area.py) 以及[表面配准后的 BOLD 先导](experiments/chcp_af_ho_hcp_surface_20261205/compare_atlases.py)。
- [HO × LanA 训练](experiments/chcp_af_ho_lana20_both_accuracy_gate_20261204/code/run_both.py)及[阈值敏感性](experiments/chcp_af_ho_lana_thresholds_20261205/code/run_grid.py)。
- [独立的 Broca vs. non-Broca 实验](experiments/chcp_af_broca_volume200_20261126/code/train_volume200.py)。
- [HCP MSMSulc 共享配准代码](shared/chcp_slf_hcp_msmsulc_20261126/code/hcp_pairs.py)。共享代码保留其历史目录名，AF 和 CC 都使用它。12 月 2 日的近似映射脚本保留供追溯，正式 AF 方案使用 MSMSulc 球面配准。

[汇总结果](results/metrics.csv)中的 HO × HCP 和 HO × LanA 分别从四类预测拆出 Broca 和 pSTG 二分类指标。后者是本文采用的 Wernicke 相关解剖范围。配对表中的 `0.01` 表示 1 个百分点。HCP 实验五折 Accuracy 为 dMRI **90.46%**、Zero-BOLD Gate **90.66%**、Real-BOLD Gate **91.31%**。

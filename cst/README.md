# CST 皮质脊髓束

- [当前 CST Motor BOLD + Evidence + Accuracy Gate 入口](experiments/chcp_cst200_latest_evidence_20261205/code/run_cst.py)及[运行说明](experiments/chcp_cst200_latest_evidence_20261205/README.md)。
- [原版 Evidence 方法](experiments/evidence_tuning_20261112/evidence_original_method_notes_20261118.md)与[嵌套五折正则化](experiments/evidence_tuning_20261112/code/regularization.py)。
- [ISBI 基准入口](experiments/paper_benchmark_20261115/code/paper_benchmark.py)。作者参考模型来自 [Hotel-Y/DF-NET_ISBI](https://github.com/Hotel-Y/DF-NET_ISBI) 提交 `dfcfdc593ac06febfb613c3eb9265c760782b734`。复现实验时需提供授权的参考模块和本地 DCNN/DeepWMA 实现。

[汇总指标](results/metrics.csv)记录完成的 CST 嵌套五折结果，包含 dMRI、DirectSum、原版和调参后的 Evidence。

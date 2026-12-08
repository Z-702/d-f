# CST200 最新版 Evidence / Accuracy Gate

用户于 2026-12-05 明确选择既有 CST face/hand/leg/trunk 四分类数据和最新版 Evidence。独立服务器运行目录为 `/data01/zixi/ISBI/result/chcp_cst200_latest_evidence_20261205/`，入口 `code/run_cst.py`。保留全部历史输入、模型和结果。

复用原 CST200 已验证 H5 及无损共享缓存，25 点几何、20 同受试者近邻、双端 Motor AP 288 帧。不是 HO 新标签，也不是共享 AF/CST 替换六人后的队列。与原 CST 五折保持相同外折：每折 40 人最终评估，160 人内固定拆成 128 训练、24 拟合温度和门控、8 选接受阈值；200 人各留出一次。

最新版模型来自 12 月 HO/Accuracy Gate 实跑代码：共享 CNN 有序拼接双端特征，Dirichlet Evidence cap2、辅助损失0.1；20轮新几何、30轮冻结几何的零 BOLD 和真实 BOLD 两臂、20轮16隐藏单元 Accuracy Gate。AdamW 1e-4，矩阵权重衰减0.001，向量0，cosine，batch512，clip5。Gate AdamW0.002/WD0.01，按24人训练，8人最大净纠正选择非负阈值，可回退到不改判。

迁移：CST 四类是类别编码，不能沿用 AF 两端命中 bit 的含义；Gate 使用联合、起端、末端的四分类 BOLD 支持分数及新旧类别 onehot，共15个输入。三路支持头均为仅128训练人拟合的 C1 logistic，按信号索引和标签聚合精确重复行并保留频数权重。端点顺序沿用原 CST 数据，不赋予其 AF 的额/颞含义。没有对分类器精度作提高保证。

全部行参加每轮正式训练，不抽样、不依据外折选轮次。对比 dMRI、原始零/真实 Evidence、零/真实 Gate。`comparison_summary.json` 只汇总已完成配对折；完成须有 `ALL_5_FOLDS_COMPLETE.json`、五份校验通过的预测和固定全轮次记录。与旧160人训练的 Adam30+20 结果分开解释。

运行约束：nohup、单运行锁和共享项目锁；物理GPU1/2，所有任务总计最多两卡，每卡最多本控制器一个worker，每次启动前重新检查显存至少5120MiB及已有同用户GPU任务；PyTorch allocator2048MiB；FD8192；CPU准备0GPU。显存不足自动等待，不改用GPU0/3。完整输入字节SHA审计后才调度。每个worker在实际GPU上用真实512行执行前向/反向预检，检查冻结参数和BN，和最新版工厂完全一致；不通过不进入正式训练。

`source_manifest.json` 记录代码及上游来源指纹；`cpu_preflight.json`、`integration_test.json` 为可丢弃测试；正式断点只写入独立 `fold_N`。`launch.json`、`status.json`、`nohup.log` 与 `fold_N.log` 用于进度核查。不要重复启动控制器。

# H1 16 风况：1500-update 全量主实验

## 训练单位

`1 epoch = 1 optimizer update = 1 个随机 transition 的完整 250,000 点训练。`

因此每个 run 固定完成 1500 次更新。此处“全量”指使用全部 16 条风况、完整 250,000 点空间离散和完整 1500 次更新，不是每个 epoch 扫描全部 1990 个训练 transition。

## 任务矩阵

- 模型：DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、SDF-GNS。
- 随机种子：17、29、43。
- 数据：10 条 train、2 条 validation、4 条 test 风况，轨迹级隔离。
- 共 12 个 run；每个模型使用相同 split、全点归一化器、点库和 transition 抽样 seed。

## 检查点和评价

- 固定 1500 epoch，不早停：`min_epochs=1500`、`patience=1501`。
- 每 100 epoch 在固定 8 个 validation transitions 上计算 one-step MSE，并对两条 validation 风况进行 25 步自回归 rollout；不在 epoch 1 验证。
- 每次训练 update 记录实际抽到的 `trajectory_id`、`time_index` 和样本索引，以便将训练 MSE 按风况和相位复核。
- 最佳 checkpoint 以 validation 25-step relative L2 选择。
- 最终在四条隔离测试风况完成每条 199 步 rollout，同时记录 persistence baseline。

该矩阵在 200-update 欠拟合矩阵释放 GPU 后自动启动，避免全点 HDF5 I/O 相互争用。

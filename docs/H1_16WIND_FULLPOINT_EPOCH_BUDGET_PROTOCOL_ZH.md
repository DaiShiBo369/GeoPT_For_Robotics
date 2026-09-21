# H1 16 风况全点数四模型对比：epoch 预算协议

## 固定实验合同

- 数据：16 条 H1 walking 轨迹，每条 200 帧、199 个转移、250,000 个固定 Eulerian 点。
- 划分：10 条 train、2 条 validation、4 条 test；按完整风况轨迹隔离。
- 数据准入：官方 HDF5 合同复验与逐转移审计均通过，`3184 / 3184` 转移被接受，每条连续段长度均为 199。
- 采样：`finite_volume_containing_cell_value_v1`。数据来自 OpenFOAM 有限体积单元场的有界分片常数映射，而非历史上会产生异常外推的 VTK `sample()`。
- 每次更新使用全 250,000 点；不创建数据副本。每个 epoch 固定 12 次随机 one-step 更新。
- 模型：DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、SDF-GNS。
- 种子：17、29、43。除 GeoPT 初始化外，输入、划分、归一化器、随机 transition 序列、优化器和更新数相同。

## 预算与早停

每个预算的“最多 epoch”不同，但使用同一严格停止规则：只根据 validation 风况上的 100 步自回归 relative L2 选取 checkpoint。测试集从不参与停止或选择。

| 最大 epoch | 最小训练 epoch | patience | 平滑窗口 | 验证间隔 |
|---:|---:|---:|---:|---:|
| 200 | 150 | 50 | 3 次验证 | 10 epoch |
| 500 | 375 | 125 | 5 次验证 | 20 epoch |
| 1000 | 750 | 250 | 5 次验证 | 25 epoch |
| 1500 | 1125 | 375 | 7 次验证 | 25 epoch |

“有效改进”定义为平滑 validation rollout relative L2 至少相对当前最佳值下降 `0.25%`。因此 early stop 不会在训练早期触发，且更长预算必须实际训练到其预算的至少 75%。

## 调度与可复现性

矩阵共有 `4 models x 4 budgets x 3 seeds = 48` 次训练。调度器以 8 个 GPU worker 从同一队列领取任务，先排 200 epoch 的各模型/种子组合，随后接续更长预算。所有 run manifest 记录 clean manifest、准入报告 SHA256、共享归一化器 SHA256、模型初始化和早停参数。

全点 GPU smoke 的峰值显存：DynamicTransolver 约 27.3 GiB；MGN-kNN 约 67.0 GiB；SDF-GNS 约 67.0 GiB。因此每张 A800 只运行一个训练进程。

该数据集的模型标签是 `legacy_mesh_reuse_dynamic_baseline`，可支撑有界采样基线的模型对比；不应被表述为高保真 SST 或 strict-V2 CFD 结果。

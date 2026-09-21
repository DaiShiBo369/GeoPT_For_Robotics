# H1 动态 CFD：MGN-kNN 与 SDF-GNS Pilot 报告

![MGN-kNN 与 SDF-GNS pilot 汇总](figures/h1_mgn_sdf_pilot_summary.png)

> 图中结果均为单轨迹过拟合诊断，不是公平架构 benchmark，也不代表未见轨迹泛化能力。

## 1. 实验定位

本实验是单条 H1 动态 CFD 轨迹上的过拟合与自回归可行性 pilot，不是跨轨迹、跨步态或跨机器人泛化实验。

- 数据：`h1_t005_t1000_cellcenter_30000.h5`
- 原始序列：200 帧，199 个相邻帧转移
- Pilot 点数：4,096 个固定欧拉点
- 状态：`[Ux, Uy, Uz, p_kinematic]`
- 输入：上一帧真实状态、11 维静态/几何特征、8 维动态边界特征
- 训练：20 epochs，seed 17，全部 199 个转移参与训练
- 初始化：MGN-kNN 与 SDF-GNS 均为随机初始化，没有下载或加载预训练权重
- 更新形式：预测状态增量，`state_next = state_previous + delta`

MGN-kNN 只在输入编码器中使用动态边界特征；SDF-GNS 还会在每个 message-passing processor 中重复注入动态边界特征。当前两者均只使用一帧历史。

## 2. 训练目标与评估口径

Pilot 使用归一化状态上的 masked MSE 训练。审计发现该版本训练时把权重简化成流体掩码，没有使用 HDF5 中的区域 `loss_weight`。因此本轮结果仅用于可运行性诊断，不能作为与 DynamicTransolver 的最终公平比较。

后评估已经统一使用 HDF5 `loss_weight`，报告：

- teacher-forced 单步 MSE 与相对 L2；
- Persistence 单步相对 L2；
- 纯自回归 1/10/25/50/100/199 步相对 L2；
- 单帧前向耗时与增量峰值显存。

## 3. 结果

| 指标 | MGN-kNN | SDF-GNS |
|---|---:|---:|
| epoch 1 训练 MSE | 0.033838 | 0.033953 |
| epoch 20 训练 MSE | 0.025708 | 0.025680 |
| 总训练时间 | 3.44 h | 3.50 h |
| 单步相对 L2 均值 | 0.15565 | 0.15601 |
| Persistence 单步相对 L2 | 0.17405 | 0.17405 |
| rollout 10 步 | 0.54262 | 0.55288 |
| rollout 25 步 | 0.75311 | 0.75482 |
| rollout 50 步 | 0.95270 | 0.91262 |
| rollout 100 步 | 1.15516 | 1.00798 |
| rollout 199 步 | 2.72263 | 1.48361 |
| rollout 相对 L2 均值 | 1.28497 | 1.06279 |
| 单帧推理均值 | 7.81 ms | 7.98 ms |
| 评估增量峰值显存 | 211.0 MiB | 211.0 MiB |

MGN-kNN 和 SDF-GNS 的单步误差分别比 Persistence 低约 10.6% 和 10.4%，但收益较小。两者的 rollout 都发生严重误差累积；SDF-GNS 在 50 步以后明显比 MGN-kNN 稳定，但 199 步最终相对 L2 仍达到 1.48，不能视为有效长时预测。

## 4. 与 DynamicTransolver 的关系

当前结果不能直接用于模型排名：

- DynamicTransolver 使用 30,000 点和 1,000 epochs；图模型只有 4,096 点和 20 epochs；
- DynamicTransolver 使用 GeoPT 预训练初始化，图模型随机初始化；
- 当前图模型 pilot 的训练权重与 DynamicTransolver 不一致；
- 两者都只使用一条轨迹，测试的是记忆/拟合能力，不是泛化能力。

因此，DynamicTransolver 的单步相对 L2 `0.0426` 只能说明其在该单轨迹设置下拟合得更充分，不能说明其在 NN-CFD 中达到较高精度，也不能证明其架构优于图模型。

## 5. 公平对比训练计划

下一轮主比较应统一：

1. 使用同一时间块划分：0–139 训练、140–144 缓冲、145–169 验证、170–174 缓冲、175–198 测试。
2. 所有模型使用相同固定点集、状态归一化和 HDF5 `loss_weight`。
3. 所有模型使用相同优化目标：`weighted_masked_mse`。相对 L2作为统一报告指标；可另设所有模型都使用的 MSE + relative-L2 混合损失消融。
4. 主表统一报告单步相对 L2、Persistence 改善比例、10/25/50/100/199 步 rollout、推理耗时和显存。
5. 先用 4,096 点、最多 200 epochs、相同早停规则完成 seed 17/29/43；再对胜出模型做 8,192 点分辨率复核。
6. GeoPT 初始化与随机初始化应分别成表，不能把预训练 DynamicTransolver 与随机初始化图模型视为纯架构对比。

按当前速度，直接让两个图模型运行 8,192 点 × 1,000 epochs 预计需要数天到两周，且科学信息增益有限。固定数据、更新预算、验证早停和三随机种子比机械对齐 1,000 epochs 更合理。

## 6. 产物

- MGN 训练历史：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_graph_mgn_4096_20e_v1/history.csv`
- MGN 统一指标：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_graph_mgn_4096_20e_v1/unified_metrics.json`
- SDF-GNS 训练历史：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_graph_sdf_4096_20e_v1/history.csv`
- SDF-GNS 统一指标：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_graph_sdf_4096_20e_v1/unified_metrics.json`

# H1 动态 16 风况：正式比较实验计划

状态：准备阶段，尚未启动训练

工作区：`/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production`

分支：`experiment/h1-16wind-production`

数据根目录：`/essfs10/houyujie/data/robot_urdf_subset/postprocess_hyj/dynamic_CFD_H1_16wind_20260803`

## 目标

在固定 H1 walking 运动下，比较四个动态风场代理模型对**未见风况**的单步预测和自回归长时预测能力：

1. DynamicTransolver，GeoPT 公开权重初始化；
2. DynamicTransolver，完全随机初始化；
3. MGN-kNN；
4. SDF-GNS。

所有模型接收相同的当前/下一帧几何特征、上一帧流场以及来流条件，预测下一帧 `[Ux, Uy, Uz, p_kinematic]`。除 GeoPT backbone 初始化外，不向任一模型提供额外信息。

## 数据准入

当前目录名虽为 16wind，实际已形成并通过 HDF5 训练准入的只有 5 条轨迹：

| trajectory | 风速 | 偏航角 | 初始临时 split |
|---|---:|---:|---|
| `h1_u4_yaw_p20` | 4 m/s | +20° | train |
| `h1_u8_yaw_m20` | 8 m/s | -20° | train |
| `h1_u8_yaw_p20` | 8 m/s | +20° | train |
| `h1_u8_yaw_p0` | 8 m/s | 0° | validation |
| `h1_u7_yaw_m10` | 7 m/s | -10° | test |

每条均为 200 帧、199 个转移、250,000 固定 Eulerian 点和 4 个场通道。每条的 topology、remap、GCL、continuity、Courant、force、moment、finite-value 与 provenance 门禁均已通过。

当前临时 split 为 3/1/1，严格按 trajectory 划分。该批次用于启动管线、比较模型收敛和获得首轮未见风况结果；它不是最终 16 风况泛化结论。

当 16 条 HDF5 都完成后，正式 split 固定为 10 train / 2 validation / 4 test。测试风况在训练、归一化统计、早停和超参数选择中完全隔离。

历史 200 帧 30k 数据来自旧 `dynamic_openfoam_h1_walking`，其元数据标记为 `diagnostic_only=true`、`training_data_eligible=false`。它不进入本计划的主训练、验证或测试集；只用于后述的历史复现实验和单独标注的 mixed-lineage 消融。

## 输入与监督合同

每一个点在 `t -> t+1` 的输入为：

```text
query_xyz             [N, 3]
static_fx(t+1)        [N, 11]
previous_state(t)     [N, 4]
boundary_feat(t,t+1)  [N, 8]
target_state(t+1)     [N, 4]
```

`static_fx` 包含归一化位置、下一帧 SDF、最近表面法向和风速/风向；`boundary_feat` 包含 SDF 变化、移动壁面速度、流体掩码变化及归一化时间步。损失只在 `valid_mask ∩ fluid_mask` 上计算，使用导出文件中的空间权重。

## 点数与训练预算

| 层级 | 点数 | 目的 | 模型 |
|---|---:|---|---|
| 主比较 | 70,000 | 四模型公平比较 | 全部四个模型 |
| 分辨率消融 | 120,000 | 检查点数收益 | 四模型，显存门禁后执行 |
| 容量实验 | 250,000 | 验证 DynamicTransolver 高分辨率可行性 | 仅 DynamicTransolver，不与图模型直接比较 |
| 历史复现 | 30,000 | 重做旧 200 epoch 协议 | GeoPT 与 scratch，诊断用途 |

70k 相比此前 4096 点公平试验增加约 17 倍空间点数，并与新数据导出的嵌套点库一致。120k/250k 都从同一固定点库确定性抽样，不产生新的 CFD 信息。

主比较采用最多 3,000 epoch；每 epoch 随机采样固定数量的 one-step transitions，而不是在 70k 点上机械扫描所有 597 个训练转移。训练总更新数、每 epoch 的样本数和实际墙钟时间都会记录，以防“epoch”在不同实验间含义不同。

## 保守早停协议

早停按验证轨迹的自回归 rollout relative L2 选择 checkpoint，不能查看测试轨迹。

| 参数 | 主比较设置 |
|---|---:|
| 最大 epoch | 3,000 |
| 最小 epoch | 1,500 |
| 验证频率 | 每 25 epoch |
| 平滑 | 最近 5 次验证 rollout 的算术平均 |
| 有效改进 | 平滑指标相对当前最佳值至少下降 0.25% |
| patience | 500 epoch |

这不是“更快停止”，而是更难触发停止：模型必须完成至少 1,500 epoch，且需要长达 500 epoch 的稳定无改进才终止。原始验证曲线、平滑曲线、最佳 checkpoint epoch 和停止原因都会保存。

## 原 200 epoch 实验的重做

会并行保留一个明确命名为 `legacy_30k_200epoch_reproduction` 的复现实验：

- 使用历史 30k、200 帧诊断数据；
- GeoPT 初始化和 scratch 使用相同 seed、优化器、数据顺序；
- 固定完整跑满 200 epoch，不允许早停提前结束；
- 同时记录 teacher-forced 单步误差、199 步 rollout、persistence、单帧延迟和峰值显存；
- 结果只回答“旧诊断协议在完整 200 epoch 下的表现”，不作为新风况泛化结果。

## 执行矩阵

第一阶段启动 70k、当前 5 条可用新轨迹：

| model | 初始化 | seeds | 最大 epoch |
|---|---|---|---:|
| DynamicTransolver | GeoPT | 17, 29, 43 | 3000 |
| DynamicTransolver | scratch | 17, 29, 43 | 3000 |
| MGN-kNN | scratch | 17, 29, 43 | 3000 |
| SDF-GNS | scratch | 17, 29, 43 | 3000 |

每个 seed 对应相同的 trajectory split、70k subset、训练 transition 抽样序列、优化器预算和早停规则。GeoPT/scratch 成对运行。图模型若不能通过 70k 显存或数值 smoke，不得暗中退回 4k；应明确记录失败，再以可运行的共同点数重新定义独立公平比较。

第二阶段在第一阶段全部完成并通过检查后运行 120k；250k DynamicTransolver 只作为高分辨率容量补充，不作为四模型排名依据。

## 指标与验收

训练中每个 epoch 保存：训练加权 MSE、验证 one-step MSE、验证 rollout relative L2、epoch 秒数、累计秒数、学习率和峰值显存。

每个测试 checkpoint 输出：

1. teacher-forced one-step 的加权 MSE、relative L2 与逐通道 RMSE；
2. autoregressive rollout 的 horizon `1/5/10/25/50/100/199` relative L2；
3. 全周期平均、P95、最终步 relative L2；
4. persistence baseline；
5. 单帧推理均值/P95 延迟、峰值显存、参数量；
6. 每个测试风况的真值、预测、误差图及误差随时间曲线。

通过条件：manifest 无 trajectory 泄漏；训练归一化统计只从 train 轨迹计算；所有模型和 checkpoint 输出有限；数据、checkpoint 与逐 epoch 历史可由 SHA256/manifest 追溯；任何失败的模型不从汇总中静默删除。

## 复用实现

新工作区将复用并扩展以下现有组件：

- `data_provider/dynamic_cfd.py`：HDF5 schema、trajectory manifest、嵌套点采样、训练集归一化；
- `scripts/train_dynamic_cfd_v0.py`：DynamicTransolver 训练、GeoPT backbone 加载、rollout 与 persistence；
- `dynamic_cfd/graph_baselines.py`：MGN-kNN 与 SDF-GNS；
- `dynamic_cfd/training.py`：加权损失、one-step 训练和自回归 rollout。

正式启动前必须完成：5 条 trajectory manifest、HDF5 schema smoke、70k 四模型前向/反向显存 smoke，以及早停行为的单元测试。


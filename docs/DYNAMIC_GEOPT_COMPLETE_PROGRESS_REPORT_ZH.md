# GeoPT 动态 CFD：从网络改造到当前阶段的完整工作报告

> 更新时间：2026-08-05  
> 研究对象：奔跑/行走机器人外流场的瞬态变边界 CFD 代理模型  
> 当前阶段：DynamicTransolver V0 已实现并完成真实 CFD 序列过拟合诊断；动态泛化与公开基准测试尚待开展

## 1. 工作概览

在完成 GeoPT 静态风场验证后，研究重点由“固定机器人几何、改变来流条件的稳态预测”转向：

> 给定当前流场、当前与下一时刻的机器人边界状态，预测下一时刻的三维流场。

围绕这一目标，目前已完成以下工作：

1. 将静态 GeoPT/Transolver 改造成显式的单步动态状态转移模型 DynamicTransolver V0。
2. 保留 GeoPT 预训练骨干及其 14 维静态输入接口，新增上一帧流场和移动边界特征编码器。
3. 定义动态 CFD 数据契约、固定欧拉点集、掩码、归一化、checkpoint 迁移和 rollout 评估流程。
4. 审计同事生成的 H1 动态 OpenFOAM 资产，确认其可用于方法诊断，但当前仍属于 legacy diagnostic 数据，而非最终高保真训练集。
5. 完成单转移、200 帧序列、GeoPT 与随机初始化对比，以及 30,000 点、1,000 epochs 的强化过拟合实验。
6. 定位并修复动态网格上 `pv.sample()` 插值产生异常值的问题，改为基于包含单元的 cell-centered 场读取。
7. 系统调研长时滚动误差控制方法，并制定从单步监督到多步课程学习、TBPTT 和稳定性正则化的实验路线。
8. 调研 EAGLE、RealPDEBench 等公开动态 CFD 基准，形成可与已有论文直接比较的 benchmark 策略。

当前最重要的结论是：**GeoPT 预训练确实为动态任务提供了更好的初始化，能够同时改善单步拟合和长时 rollout；但单步过拟合继续提升并不能自动解决自回归误差累积，后续研究中心应转向多步训练、状态完备性和公开基准泛化。**

## 2. 从静态 GeoPT 到动态问题

### 2.1 静态任务

原静态 GeoPT 学习的是一次性映射：

```text
机器人几何 + 来流条件 -> 稳态空间流场
```

每个空间查询点具有 14 维输入：

```text
query_xyz                  3  查询点坐标
normalized_xyz             3  归一化空间坐标
sdf_or_marker              1  几何距离或区域标记
nearest_normal_xyz         3  最近机器人表面法向
inflow_direction_xyz       3  来流方向
normalized_speed           1  归一化来流速度
------------------------------------------------
合计                       14
```

这一输入描述几何和工况，但不包含上一时刻流场，因此原模型本身不是时间推进器。

### 2.2 动态任务

动态机器人 CFD 同时包含两种演化：

- 流体状态随时间变化；
- 机器人作为流场边界，其位置、法向和壁面速度也随时间变化。

因此 V0 将任务改写为：

```text
Y_t + G_t + G_(t+1) + B_(t->t+1) -> Y_(t+1)
```

其中：

- `Y_t`：当前时刻空间流场；
- `G_t/G_(t+1)`：当前和下一时刻几何；
- `B_(t->t+1)`：边界移动特征；
- `Y_(t+1)`：下一时刻流场。

目前实验状态通道为：

```text
Y_t.shape = [B, N, 4]
channels  = [Ux, Uy, Uz, p_kinematic]
```

正式 SST 数据契约计划扩展为 6 通道：

```text
[Ux, Uy, Uz, p_kinematic, k, omega]
```

其中 `k` 是湍动能，`omega` 是比耗散率。当前缺少这两个湍流状态量，意味着 `[U,p]` 对下一时刻演化可能是部分观测状态。

## 3. DynamicTransolver V0 架构

### 3.1 总体结构

```mermaid
flowchart LR
    A[查询点与下一帧几何\nquery_xyz + static_fx\nB x N x 14] --> D[GeoPT 静态输入干线\n14 -> 512]
    B[上一帧流场 Y_t\nB x N x C] --> E[state_proj\nC -> 512]
    C[移动边界特征\nboundary_feat\nB x N x 8] --> F[boundary_proj\n8 -> 512]
    D --> G[逐点相加 + GELU\n512 -> 256]
    E --> G
    F --> G
    G --> H[8 层 Transolver\n动态构造 Physics-Attention tokens]
    H --> I[LayerNorm + Linear\n预测 Delta Y]
    I --> J[Y_hat_(t+1) = Y_t + Delta Y]
```

对应前向接口为：

```python
prediction = model(
    query_xyz,       # [B, N, 3]
    static_fx,       # [B, N, 11]
    previous_state,  # [B, N, C]
    boundary_feat,   # [B, N, 8]
)
```

### 3.2 为什么保留 14 维静态输入

GeoPT checkpoint 的首层是 `Linear(14, 512)`。直接改变这 14 维会破坏已经学习到的空间几何表征，降低预训练权重可复用性。因此 V0 采用三路投影后融合：

```text
static_stem(query_xyz + static_fx)  -> 512
state_proj(previous_state)          -> 512
boundary_proj(boundary_feat)        -> 512
                         三者逐点相加
                                  -> GELU -> 256 -> Transolver
```

这并不意味着 Transolver 不能接收更多信息，而是把新增信息放在独立适配器中，使原有静态骨干保持结构兼容。

### 3.3 动态边界特征

当前 `boundary_feat` 为 8 维：

```text
sdf_current                1  当前帧到机器人表面的有符号距离
sdf_next - sdf_current     1  边界接近或远离查询点的程度
wall_velocity_xyz          3  最近机器人表面的壁面速度
current_fluid_mask         1  当前帧该点是否属于流体区
next_fluid_mask            1  下一帧该点是否属于流体区
normalized_dt              1  归一化时间步长
----------------------------------------------------------
合计                       8
```

`static_fx` 使用下一帧几何：

```text
normalized_xyz             3
sdf_next                   1
nearest_normal_next        3
inflow_direction_xyz       3
normalized_speed           1
----------------------------------------------------------
合计                      11
```

因此，在 `t -> t+1` 预测中，模型确实同时输入：当前空间流场、下一时刻机器人几何以及两帧之间的边界运动。

### 3.4 残差预测与初始化

模型预测状态增量：

```text
Y_hat_(t+1) = Y_t + Delta Y
```

新增的状态适配器、边界适配器和动态输出头采用零初始化。加载 GeoPT 后，模型初始行为严格等价于：

```text
Y_hat_(t+1) = Y_t
```

即 persistence baseline（持续性基线）。这使动态微调从稳定、可解释的初始状态开始。

### 3.5 token 设计的当前边界

V0 没有加入跨时间持久化的 summary token。Transolver 原有 slice/physics token 会在每层、每次 forward 中由当前点集重新构造，它们负责当前帧的空间信息聚合，但不保存上一帧记忆。

当前的时间信息通过 `previous_state` 和 `boundary_feat` 显式注入。后续可按证据逐步研究：

- V1：关节/link motion tokens，用于更紧凑地表达机器人运动学；
- V2：跨帧 persistent latent tokens，用于携带历史流场摘要；
- 只有在多步基线证明单帧状态不足时，再引入更复杂的时序记忆结构。

## 4. GeoPT 权重迁移与软件实现

使用的 GeoPT 预训练权重：

```text
SHA256: c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2
源 checkpoint 张量数: 169
成功加载张量数:      165
加载参数元素数:       3,862,848
动态模型总参数量:     3,870,532
```

排除原静态任务最后 4 个输出头张量：

```text
blocks.7.ln_3.weight
blocks.7.ln_3.bias
blocks.7.mlp2.weight
blocks.7.mlp2.bias
```

已实现的主要模块包括：

- 动态 Transolver 模型与残差输出头；
- HDF5 动态轨迹格式及校验；
- 固定欧拉点集与嵌套点数子集；
- 训练集独占归一化统计；
- fluid/common/newly-exposed/solid 掩码；
- GeoPT 与 from-scratch 公平初始化对比；
- 单步 teacher-forcing 训练；
- 自回归 rollout 评估；
- 每 epoch loss、耗时、checkpoint、显存和推理时间记录；
- 逐通道、逐时间步和异常转移诊断。

初版验证覆盖模型、数据、checkpoint 加载和端到端前反向传播。真实 checkpoint 在 4,096 点、6 通道配置下完成 forward/backward，零初始化时 persistence 最大绝对误差为 0。

## 5. 动态 CFD 数据资产审计

### 5.1 已有 H1 数据

同事生成的数据位于：

```text
/essfs10/houyujie/data/robot_urdf_subset/postprocess_hyj/dynamic_openfoam_h1_walking
```

交接文档：

```text
/essfs10/daishibo/workspaces/geopt-for-robotics/docs/HANDOFF_20260803.md
```

主要内容：

- 1 秒 H1 合成行走/跑步周期；
- root-fixed treadmill 场景；
- 19 个主动关节、24 个 watertight links；
- legacy 全链条包含 200 个唯一端点状态、199 个连续状态转移；
- 每个位姿重新生成 whole-pose Alpha-Wrap 和单区域网格；
- 使用保守场映射、FK 壁面速度、GCL 和 PIMPLE 进行顺序推进。

这 200 帧是连续动态 CFD，不是 200 个彼此独立的稳态 CFD。但该批数据被原作者明确标为 `diagnostic_only=true`：网格较粗，legacy 时间推进和拓扑/物理连续性没有在全序列达到 strict-V2 标准。因此它适合验证网络、数据和 rollout 管线，不适合作为最终论文中的高保真泛化标签。

### 5.2 strict-V2 与算力情况

严格流程目前只对第一个短区间 `0.005 -> 0.006 s` 完成验收；较长的 `0.006 -> 0.010 s` 因力矩连续性未通过。说明高保真动态数据的关键困难仍是移动网格、场映射和连续性，而不仅是流体求解器残差。

legacy 顺序 CFD 记录时间约为：

| 阶段 | 记录耗时 |
|---|---:|
| 场映射 | 20.62 h |
| GCL | 0.54 h |
| PIMPLE 求解 | 2.91 h |
| 顺序 CFD 合计 | 26.22 h |

PETSc4FOAM 的 GPU 求解器候选已通过场一致性检查：CPU 中位数 38.79 s，CUDA 中位数 27.70 s，求解器部分约 1.40 倍加速。但场映射是主要瓶颈，因此不能把 1.40 倍直接解释为完整动态 CFD 管线加速比。

## 6. 数据导出问题与修复

### 6.1 原问题

早期数据导出使用 PyVista 的 `pv.sample()` 将动态 OpenFOAM 网格上的场插值到固定查询点。动态边界附近存在：

- 查询点跨越 fluid/solid 区域；
- 每帧网格拓扑和单元分布变化；
- cell field 被转换为 point field 后再插值；
- 边界附近缺少稳定的有效邻域。

这些因素会产生非物理的大速度或压力值。最明显的异常出现在 `570 -> 575 ms` 转移，但这并不能直接证明同事的原始 OpenFOAM 场损坏；异常主要由我们的重采样路径引入。

### 6.2 修复方法

修复后不再使用 `pv.sample()`：

1. 对固定欧拉查询点定位其所在 OpenFOAM cell；
2. 直接读取该 cell 的 cell-centered `U` 和 `p`；
3. 对流体有效性、速度上界和有限值进行门控；
4. 所有点数配置使用同一固定点库的嵌套子集。

修复后，8192 点、300 epochs 的同配置 GeoPT 结果变化为：

| 数据版本 | 单步相对 L2 | rollout 均值 | rollout 最终步 |
|---|---:|---:|---:|
| 原 `pv.sample()` 导出 | 0.1869 | 0.5837 | 0.7421 |
| cell-centered 修复后 | 0.0730 | 0.4837 | 0.6160 |
| 相对改善 | 60.9% | 17.1% | 17.0% |

这说明数据提取质量会显著影响模型误差，尤其影响单步拟合；但修复采样后 rollout 仍明显高于单步误差，说明长时不稳定并不只是一个坏帧造成的。

## 7. 实验一：真实单转移过拟合

首先选择真实 H1 转移 `0.045 -> 0.050 s`，使用 8,192 个点验证完整训练和推理链路。

| 指标 | 结果 |
|---|---:|
| 监督点数 | 7,747 |
| persistence 归一化 MSE | 0.0630439 |
| 最终归一化 MSE | 0.0001294 |
| loss 降低倍数 | 487.2 倍 |
| 加权相对 L2 | 0.9714% |
| 参数更新数 | 799 |
| 训练时间 | 41.38 s |
| 平均训练 step | 48.74 ms |
| 平均单帧推理 | 5.622 ms |
| 推理吞吐 | 177.86 FPS |
| 训练峰值 allocated 显存 | 970.37 MiB |
| 推理增量峰值显存 | 56.22 MiB |

物理量 RMSE：

| 通道 | RMSE |
|---|---:|
| `Ux` | 0.004018 m/s |
| `Uy` | 0.001192 m/s |
| `Uz` | 0.001020 m/s |
| `p_kinematic` | 0.005400 m²/s² |

该实验只证明模型和数据管线可以记住一个真实转移，不代表跨时间、跨动作或跨机器人泛化。

## 8. 实验二：完整 200 帧序列对比

第二阶段使用 200 帧、199 个连续转移，比较相同架构、数据、超参数和随机种子下的：

- GeoPT 预训练初始化；
- 完全随机初始化。

8,192 点、300 epochs 的初始对比结果：

| 初始化 | 单步相对 L2 | rollout 均值 | rollout 最终步 | 单帧推理 |
|---|---:|---:|---:|---:|
| GeoPT pretrained | 0.1869 | 0.5837 | 0.7421 | 5.378 ms |
| From scratch | 0.2067 | 1.2504 | 1.8089 | 5.240 ms |

GeoPT 相比随机初始化：

- 单步误差降低约 9.6%；
- rollout 平均误差降低约 53.3%；
- 推理成本基本相同。

这表明静态 GeoPT 预训练骨干不仅加快局部拟合，还学到了对动态 rollout 有帮助的空间物理表征。不过两种模型均未达到严格过拟合门槛，该结果仍属于诊断实验。

## 9. 实验三：30,000 点、1,000 epochs 强化过拟合

在修复 cell-centered 数据后，使用完整 200 帧开展更高点数、更长训练实验：

```text
点数:               30,000 / frame
时间帧:             200
转移数:             199
训练 epochs:        1,000
总参数更新:         199,000
初始化:             GeoPT pretrained
随机种子:           17
学习率:             5e-4 -> 5e-5
```

### 9.1 单步结果

| 指标 | 结果 |
|---|---:|
| 最佳 epoch | 993 |
| 最佳 teacher loss | 0.0026324 |
| 单步相对 L2 均值 | 0.04256 |
| 单步相对 L2 p95 | 0.04597 |
| 单步相对 L2 最大值 | 0.04771 |
| epoch 1 单步均值 | 0.17486 |
| 相对 epoch 1 改善 | 75.66% |
| 总训练时间 | 13,661.8 s（约 3 h 47 min 42 s） |

### 9.2 严格自回归 rollout

rollout 从首帧出发，每一步都把模型预测重新作为下一步输入，共滚动 199 步：

| 指标 | DynamicTransolver | Persistence baseline |
|---|---:|---:|
| rollout 相对 L2 均值 | 0.36721 | 1.20452 |
| rollout p95 | 0.46780 | - |
| rollout 最终步 | 0.47119 | 1.05717 |
| rollout 最大值 | 0.47854 | 1.32455 |

相对修复后的 8,192 点、300 epochs 模型：

- 单步均值降低 41.74%；
- rollout 均值降低 24.08%；
- rollout 最终步降低 23.51%。

### 9.3 速度与显存

| 指标 | 结果 |
|---|---:|
| 模型单帧平均推理 | 16.637 ms |
| 单帧中位数 | 16.640 ms |
| 单帧 p95 | 16.663 ms |
| 模型吞吐 | 60.11 FPS |
| 199 步完整 rollout | 3.430 s |
| rollout 吞吐 | 58.02 FPS |
| 推理增量峰值显存 | 210.22 MiB |
| 训练峰值 allocated 显存 | 3,952.54 MiB |
| 训练峰值 reserved 显存 | 4,206 MiB |

### 9.4 严格门槛判定

预注册单步门槛：

```text
mean <= 0.01
p95  <= 0.02
max  <= 0.05
persistence loss reduction >= 100x
```

实际仅 `max <= 0.05` 通过，loss reduction 为 19.64 倍。预注册 rollout 门槛为：

```text
mean  <= 0.05
p95   <= 0.10
final <= 0.10
```

三项均未通过。因此实验状态为 `threshold_not_reached`，按协议没有启动后续 rollout finetune 阶段。

## 10. 为什么单帧拟合较好，但 rollout 仍不稳定

单步 teacher forcing 训练时，模型每次看到的 `Y_t` 都是真值；rollout 推理时，从第二步开始输入包含模型自己的误差。这形成分布偏移：

```text
训练:   true Y_t -> model -> Y_hat_(t+1)
推理:   Y_hat_t -> model -> Y_hat_(t+1) -> ...
```

当前误差来源至少包括：

1. **暴露偏差**：训练没有充分见过带预测误差的输入状态。
2. **训练目标不匹配**：单步 loss 不直接优化 50、100 或 199 步后的误差。
3. **瞬态放大**：单步映射的局部 Jacobian 可能在某些方向放大小扰动。
4. **部分观测**：当前 `[U,p]` 不包含 SST 的 `k,omega`，不同隐含湍流状态可能对应相近的可见状态。
5. **变边界困难区域**：新增 21,808 个点增加了近壁面、新暴露流体和尾流区域的比例。

点数增加本身不会必然导致不稳定。旧 30k 实验在共同的 8192 点子集上反而优于 8192 模型，说明更多点改善了已见区域；整体 rollout 恶化主要来自新增的高难度点及旧插值异常。修复数据并增加训练后，30k 模型的单步和 rollout 都得到提升。

## 11. 长时动态 PDE 方法调研

围绕上述问题，已完成长时 PDE surrogate 文献调研，形成三类方法路线。

### 11.1 输入扰动与恢复训练

- **Learning to Simulate Complex Physics with Graph Networks (GNS)**：向训练状态加入噪声，使模型学习从偏离真值轨迹的状态恢复。
- **Message Passing Neural PDE Solvers (MP-PDE)**：使用 temporal bundling 和 pushforward trick，让训练输入逐渐接近推理时的模型状态。
- **DCCL**：在教师状态和模型预测状态之间连续插值，并随训练推进逐渐增加预测状态比例。

这类方法与现有 DynamicTransolver 最兼容，优先级最高。

### 11.2 多步展开与课程学习

- 从单步 horizon 逐步增加为 `1 -> 4 -> 8 -> 16`；
- 比较 NOG（不通过 rollout 反传）、WIG（完整展开梯度）和 TBPTT（截断时间反向传播）；
- 使用多步加权 loss，使训练目标与最终 rollout 指标一致。

TBPTT 的含义是：模型连续展开多个时间步，但只在有限窗口内保留反向传播计算图。它比完整序列反传节省显存，同时仍能让梯度看到多步误差。

### 11.3 动力系统稳定性约束

“Controlling Transient Amplification”指出，即使特征值看起来稳定，非正规 Jacobian 仍可能短时放大扰动。后续可监测或约束：

- 局部状态转移 Jacobian 的放大率；
- latent dynamics 的 normality/commutativity；
- 长时间段中的误差增长率。

该方向适合作为多步训练基线之后的增强项，不应先于基本 rollout curriculum。

### 11.4 推荐实验顺序

| 阶段 | 方法 | 目的 |
|---|---|---|
| E0 | 干净 cell-centered 单步基线 | 建立可信下限 |
| E1 | 状态噪声 | 学习局部误差恢复 |
| E2 | Pushforward / stop-gradient | 缩小训练-推理输入差异 |
| E3 | DCCL | 连续增加预测状态占比 |
| E4 | Horizon `1->4->8->16` | 直接优化长时误差 |
| E5 | NOG vs WIG vs TBPTT | 比较精度、显存和训练时间 |
| E6 | 加入 `k,omega` | 检验状态完备性 |
| E7 | Jacobian 稳定性诊断/正则 | 控制瞬态放大 |

## 12. 公开 benchmark 调研

仅在自有 H1 数据上报告误差，无法证明方法相对已有动态 CFD 模型具有优势。因此已形成三级证据链。

### 12.1 EAGLE：主要移动边界公开基准

EAGLE 是二维 UAV 动态网格瞬态 CFD 数据集：

| 项目 | 规模 |
|---|---:|
| 轨迹数 | 1,184 |
| 每轨迹帧数 | 990 |
| 总帧数 | 1,172,160 |
| 地面几何数 | 592 |
| 划分 | 948 / 118 / 118 |
| 平均节点数 | 3,388 |
| 主要场 | `Vx, Vy, PS, PG` |

公开长时 NRMSE 参考值：

| 模型 | +1 | +10 | +25 | +50 | +250 |
|---|---:|---:|---:|---:|---:|
| MGN | 0.0741 | 0.1416 | 0.2235 | 0.3351 | 0.6286 |
| PIORF | 0.0757 | 0.1419 | 0.2279 | 0.3470 | 0.7050 |
| FLARE | 0.0696 | 0.1318 | 0.2110 | 0.3285 | 0.6257 |

建议先以 `<0.634` 作为复现基本目标，以 `<0.6257` 作为有竞争力目标。EAGLE 能验证移动边界和长时 rollout，但它是二维刚体 UAV，不能替代三维多关节机器人验证。

### 12.2 RealPDEBench：跨真实与数值 CFD

RealPDEBench 提供真实实验与数值 CFD 的配对任务，并包含 Transolver、DPOT 等公开基线：

- Controlled Cylinder：强迫振动圆柱，96 条真实与 96 条数值轨迹；
- FSI：流固耦合，51 条真实与 51 条数值轨迹；
- 支持 numerical-only、real-only、numerical pretrain -> real finetune。

它适合回答“预训练是否改善真实动态 CFD 预测”和“DynamicTransolver 是否优于原 Transolver”等问题。但数据位于固定欧拉网格，未显式提供 SDF 和壁面速度，不能单独证明当前动态边界特征设计的优势。

### 12.3 自有 H1/G1：最终场景验证

最终论文证据应分为：

```text
EAGLE            公开移动边界基准，可与已有论文直接比较
RealPDEBench     真实/数值迁移及原 Transolver 基线
H1/G1            三维、多 link、多关节、移动壁面机器人场景
```

这种组合既提供可比较的公开分数，也保留机器人动态 CFD 的原创性。

## 13. 当前能够支持的结论

### 13.1 已有证据支持

1. 原 GeoPT 静态骨干可以在不破坏 14 维预训练输入的前提下改造成动态单步状态转移器。
2. GeoPT 初始化在同一 200 帧诊断数据上优于随机初始化，尤其显著降低 rollout 误差。
3. 动态 CFD 数据的抽样方式会显著影响模型误差，移动边界附近必须避免不受控的 point interpolation。
4. 30k 点、1000 epochs 能继续降低单步和 rollout 误差，且达到约 60 FPS 的模型推理速度。
5. 仅增加点数和单步 epochs 不足以达到严格长时 rollout 门槛。

### 13.2 当前不能声称

1. 不能声称已完成动态姿态泛化：目前训练和评估使用同一条 200 帧轨迹。
2. 不能声称已达到高保真动态 CFD 精度：当前 legacy 标签为 diagnostic-only。
3. 不能声称优于公开 SOTA：EAGLE/RealPDEBench 尚未实际训练和跑分。
4. 不能把模型相对 OpenFOAM 的加速比作为正式结论：还需统一硬件、预处理和完整端到端计时。
5. 不能仅凭单步误差说明长时预测稳定。

## 14. 下一阶段计划

### 14.1 近期：解决 rollout 稳定性

1. 在 cell-centered 数据上固定 E0 基线。
2. 依次加入状态噪声、pushforward 和 DCCL。
3. 使用 `1 -> 4 -> 8 -> 16` horizon curriculum。
4. 在同一显存预算下比较 NOG、WIG 和 TBPTT。
5. 同时报告 +1、+10、+25、+50、+100、最终步误差与误差增长曲线。

### 14.2 中期：提高数据与状态质量

1. 获取多条动作、cadence scale（步频缩放）和 amplitude scale（动作幅度缩放）轨迹。
2. 使用 strict-V2 动态 CFD，保证拓扑、守恒量、力和力矩连续性。
3. 将 `k,omega` 纳入状态，验证当前系统是否受部分观测限制。
4. 按完整轨迹划分 train/validation/test，禁止相邻帧泄漏。

### 14.3 公开比较

1. 先复现 EAGLE 官方基线和指标脚本。
2. 在同一划分、同一 rollout horizon 下运行 DynamicTransolver。
3. 在 RealPDEBench 上比较 Transolver、GeoPT 初始化和 DynamicTransolver。
4. 最终回到 H1/G1，报告三维多关节场景中的精度、稳定性、显存和端到端速度。

## 15. 工作区、分支与主要产物

### 15.1 代码工作区

| 工作区 | 分支 | 内容 |
|---|---|---|
| `/essfs10/daishibo/workspaces/geopt-dynamic-cfd` | `experiment/dynamic-cfd-transolver-v0` | DynamicTransolver V0、200 帧管线、采样修复 |
| `/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e` | `experiment/dynamic-cfd-30k-1000e` | 30k 点、1000 epochs 实验 |
| `/essfs10/daishibo/workspaces/geopt-dynamic-cfd-long-horizon-research` | `research/long-horizon-pde-surrogates` | 长时训练、EAGLE 和 benchmark 调研 |

`experiment/dynamic-cfd-transolver-v0` 已推送至：

```text
https://github.com/DaiShiBo369/GeoPT_For_Robotics
```

### 15.2 主要结果

```text
/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_legacy_overfit_v0/
/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_legacy_200frame_overfit_v1/
/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_cellcenter_30k_1000e_v1/
```

### 15.3 主要文档

```text
docs/dynamic_transolver_visualization.html
docs/V0_IMPLEMENTATION_STATUS_ZH.md
docs/H1_G1_DYNAMIC_CFD_COLLABORATION_PLAN_ZH.md
docs/LONG_HORIZON_PDE_SURROGATE_RESEARCH_ZH.md
docs/EAGLE_DATASET_RESEARCH_ZH.md
docs/PUBLIC_BENCHMARK_STRATEGY_ZH.md
```

## 16. 组会汇报建议

本阶段可凝练为四项贡献：

1. **架构贡献**：完成从静态 GeoPT 到显式变边界动态状态转移器的最小兼容改造，并成功迁移 165/169 个预训练张量。
2. **实验贡献**：在真实 H1 连续 CFD 上完成单转移和 200 帧过拟合诊断；GeoPT 相比随机初始化将初始 8192 点 rollout 均值误差降低约 53.3%。
3. **工程贡献**：定位动态网格插值异常并改为 cell-centered 读取；修复后单步误差降低约 60.9%。
4. **研究推进**：30k/1000 epochs 将单步均值降至 0.0426、199 步 rollout 均值降至 0.3672，同时明确下一瓶颈是多步稳定性而非继续堆叠单步 epochs；已建立 EAGLE、RealPDEBench、自有 H1/G1 的三级评价路线。

最审慎且有信息量的阶段性表述是：

> 我们已经证明 GeoPT 的空间预训练表征可以迁移到真实变边界瞬态 CFD，并明显优于随机初始化；同时，实验揭示了动态网格数据提取和长时误差累积是两个独立问题。下一阶段将以多步课程学习和公开 benchmark 为中心，验证该优势能否从轨迹内过拟合扩展到跨轨迹、跨动作和公开数据集泛化。


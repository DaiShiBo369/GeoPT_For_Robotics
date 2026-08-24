# GeoPT 用于奔跑机器人动态 CFD：文献审计与模型路线

> 版本：2026-08-01  
> 范围：只讨论神经网络模型、问题定义、训练与验证，不讨论动态 CFD 数据生成管线。  
> 证据口径：优先引用论文原文、出版社页面、PMLR、OpenReview、NeurIPS Proceedings、JMLR 和 arXiv 作者稿。

## 1. 执行结论

1. **GeoPT 的主体实验是稳态或时间聚合场，不是长时间动态风场滚动。** 原文在问题定义中明确写明聚焦 steady-state simulation。它的“dynamics-lifted”预训练是在静态几何上构造合成粒子速度和几何轨迹，并不等价于求解真实瞬态 Navier-Stokes。
2. **GeoPT 并非完全没有瞬态证据。** 附录 F 使用未做时间聚合的 DTCHull，让模型从当前观测预测下一瞬态场。相对 L2 从 from-scratch 的 0.06189 降至 GeoPT 的 0.05402，误差相对降低约 12.7%。但论文没有证明三维运动边界、湍流长滚动或机器人关节运动。
3. **Transolver 可以学习时间相关算子，但本身不是带稳定性保证的时间积分器。** 原论文在固定二维周期域上以过去 10 步预测未来 10 步；在 WaterDrop 中则把 Transolver 与 GNN 并联，预测不断变化的粒子系统。这证明其表示能力可以用于瞬态问题，但不能直接推出它能解决“3D 湍流 + 长时滚动 + 关节驱动运动边界”。
4. **一个 summary token 不足以描述运动边界。** 它可以编码步态、关节角和全局相位，但机器人不同肢体具有方向和速度都不同的局部壁面运动。满足移动壁面无滑移条件需要逐表面点的法向、部件身份和壁面速度，而不是只靠一个全局向量。
5. **推荐路线是 GeoPT 空间初始化 + 多个持续 latent tokens + 局部壁面运动 token + 下一帧查询解码。** 这与 Universal Physics Transformers（UPT）的 latent rollout 最接近，也保留 Transolver/GeoPT 对不规则点集和复杂几何的优势。
6. **研究定位不应是“首次用神经网络预测动态 CFD”。** 更可信的潜在贡献是：把大规模几何预训练迁移到三维、多关节、已知运动边界的机器人瞬态湍流；系统比较预训练、局部运动条件和 latent rollout 对数据效率、长时稳定性及跨步态泛化的作用。
7. **已有论文已直接把 Transolver 当作动态 FSI baseline。** AAAI 2026 的 HGATSolver 表明，加入历史帧、动态坐标和结构状态后，vanilla Transolver 确实能做动态预测；但显式区分流体、固体和界面的异质图模型仍更准确。这进一步支持“保留 Transolver、专门建模运动界面”的路线。

## 2. 先把问题分清楚

| 问题 | 输入与输出 | 边界是否变化 | 代表工作 | 与本项目关系 |
|---|---|---:|---|---|
| 稳态场映射 | 几何/工况 -> 单个收敛场 | 不随时间变化 | GeoPT 主实验、GINO、DrivAerML | 已完成的静态验证 |
| 固定域瞬态 | 当前/历史场 -> 未来场 | 固定 | FNO、Transolver NS、Poseidon、DPOT | 能验证时间模块，但缺少运动机器人 |
| 已知运动边界 | 当前场 + 规定的边界运动 -> 下一场 | 已知且随时间变化 | 运动圆柱 ConvLSTM、moving-IB PINN、swimmer surrogate | **本项目的准确类别** |
| 流固耦合 FSI | 流体力与结构运动互相决定 | 未知、双向耦合 | Gao & Jaiman、aquatic swimmer | 只有机器人运动由流体反作用决定时才属于此类 |
| 自由边界 | 边界演化本身是待求解状态 | 未知 | Free Boundary Neural Operator | 邻近理论，不是当前主问题 |

如果奔跑轨迹、关节角和每个刚体部件的位姿已经由运动学或控制器给定，那么这是 **prescribed moving-boundary CFD**，不是完整 FSI。这个区分会显著简化模型：网络只需要学习流场对已知边界运动的响应，不需要同时求解机器人动力学。

## 3. GeoPT 原论文到底预测了什么

### 3.1 主体：稳态或时间聚合场

[GeoPT 原文](https://arxiv.org/html/2602.20399v2)第 3 节明确限定为稳态模拟。汽车和飞机任务是几何/来流条件到压力、速度场；DTCHull 主表使用时间聚合后的场；Car-Crash 使用时间最大应力等聚合标签。

GeoPT 预训练中的“动态”是几何自监督：

- 从超过 10,000 个 ShapeNet 几何生成 1,346,300 个样本；
- 在静态几何周围为点随机采样速度；
- 追踪这些点在边界约束下的短几何轨迹；
- 预测沿轨迹的几何特征。

它为骨干网络提供“几何与驱动条件耦合”的初始化，但没有在预训练阶段求解真实 CFD，也没有学习真实时间步进算子。

### 3.2 附录：有一个瞬态一步预测实验

原文附录 F 的 [time-dependent extension](https://arxiv.org/html/2602.20399v2#S14.SS1) 使用瞬态 DTCHull，任务描述为“基于当前观测模拟下一瞬态场”。结果为：

| 初始化 | Transient DTCHull relative L2 |
|---|---:|
| From scratch | 0.06189 |
| GeoPT | **0.05402** |

这项证据支持以下较窄结论：**GeoPT 初始化可能提高一步瞬态场学习的精度。** 它没有给出机器人运动边界、长时间自回归、误差随滚动步数增长、壁面边界误差或湍流统计。

### 3.3 对本项目最有价值的迁移点

GeoPT 的空间骨干已经学到几何附近和流动方向相关的聚合方式。原文限制部分还明确提出：无法用现有逐点 dynamics field 完整表达的下游条件，可扩展输入通道，并用零初始化训练新增参数。这为下面的设计提供了合理依据：

- 保留 GeoPT/Transolver 的空间层权重；
- 对新增的时间、关节和壁面运动通道采用零初始化 adapter；
- 单独训练新的瞬态状态传播器和输出头；
- 用 from-scratch 同架构做严格配对。

## 4. Transolver 真能做动态演化吗

### 4.1 已经证明的能力

[Transolver（ICML 2024）](https://proceedings.mlr.press/v235/wu24r.html)并不只处理稳态 PDE：

- Navier-Stokes benchmark 在固定的 `64 x 64` 周期网格上，以过去 10 步速度预测未来 10 步，训练/测试轨迹数为 1000/200；
- Appendix E.4 的 WaterDrop 从过去 6 步预测未来 994 步、共 2,000 个粒子；
- 对 WaterDrop，作者没有单独使用 Transolver，而是把 Transolver 层与 GNN message passing 并联，MSE 从 0.0182 降至 0.0069。

因此答案不是“Transolver 不能模拟时间”，而是：**它能够作为时间相关映射的空间算子，但时间状态、滚动方式与动态拓扑仍需额外设计。**

### 4.2 尚未证明的能力

Transolver 原论文没有同时证明：

- 三维高 Reynolds 数湍流或 URANS 的长时间自回归；
- 每步机器人几何和壁面速度都变化；
- ALE 重网格之间的场传递；
- 无散度、动量守恒和移动壁面无滑移在长滚动中保持；
- 未见步态、频率、机器人尺度和关节组合的泛化。

### 4.3 Transolver 的 slice token 不是时间记忆

Transolver 每层把大量网格点动态聚合为少量 physics-aware slice tokens，在这些 token 上做注意力，再投影回点。这些 token 可以被理解为**当前输入场的空间摘要**，但它们：

- 每次 forward 都从当前输入重新计算；
- 不会自动从 `t` 持续到 `t+1`；
- 没有定义时间步长或半群结构；
- 不保证多次自回归后的稳定性。

所以可以复用其“点 -> slice -> 点”的空间结构，但必须显式加入时间传播机制。

### 4.4 新证据：Transolver 已被用于动态 FSI 基线

[HGATSolver（AAAI 2026）](https://ojs.aaai.org/index.php/AAAI/article/view/37129)在动态阀叶和弹性血管 FSI benchmark 中，把 Transolver 作为基线。论文报告的平均相对 L2 为：

| 数据集 | Transolver 流体 / 固体 | HGATSolver 流体 / 固体 |
|---|---:|---:|
| FI-Valve | 2.978% / 0.318% | **2.649% / 0.250%** |
| SI-Vessel | 4.807% / 0.679% | **4.569% / 0.652%** |

这项结果提供了比原始 Transolver 更直接的动态界面证据，同时也显示 vanilla Transolver 的不足：把所有点交给同一种注意力，没有显式表达流体、固体和界面的物理异质性。HGATSolver 使用不同节点/边类型、跨域注意力和 physics-conditioned gate 稳定显式时间推进。

对已知机器人运动，不必照搬完整 FSI 的固体求解分支，但应借用其思想：把 fluid、robot surface、body link 和 fluid-surface relation 明确区分。

## 5. 对 summary-token 想法的判断

### 5.1 有价值的部分

一个或少量全局 token 很适合编码：

- 关节角 `q_t`、角速度 `qdot_t`、可选角加速度；
- 跑步相位、步频、根节点速度与朝向；
- 来流、时间步长 `Delta t`、雷诺数；
- H1/G1 或形体尺度等全局条件。

它可以通过 cross-attention、FiLM 或条件 LayerNorm 调制所有空间 token。

### 5.2 不足的部分

移动壁面条件是局部的：

`u(s, t) = v_wall(s, t)`，其中 `s` 是机器人表面位置。

同一时刻左臂、右臂、小腿和躯干的速度可能完全不同。把全部关节运动压成一个 summary token，会丢失“哪个表面点以什么方向运动”的对应关系。尤其在近壁层、肢体间狭缝和尾迹脱落区域，这种局部信息正是决定下一帧的关键条件。

**建议保留全局 token，但必须同时加入局部 surface-motion tokens 和 link tokens。** 每个表面点或表面 patch 至少包含：

`[position_t, position_t+1, normal_t, wall_velocity_t, body_part_id, signed_distance/query_relation]`

每个机器人刚体 link 再使用一个结构化 token，包含：

`[SE(3) pose_t, SE(3) pose_t+1, linear_velocity, angular_velocity, joint_state, link_id]`

link tokens 按机器人骨架拓扑连接或加入 parent-link embedding。这样既保留关节级运动结构，又能通过 link-to-surface 映射把运动落实到局部壁面，而不是让模型自行猜测哪个关节控制哪个表面。

### 5.3 更合适的 latent 设计

不要只用一个 token 承担整个三维流场的时间记忆。建议使用 `K=128~1024` 个持续 latent tokens；实际值通过显存和消融确定。一个 token 负责全局步态条件，多个 latent tokens 负责不同空间流动状态和尺度。

UPT 的思路最接近这一设计：任意网格先编码到固定数量 latent tokens，在 latent 空间推进，再于任意空间/时间查询点解码。它在 10,000 条 OpenFOAM 瞬态管流轨迹上验证了 latent rollout，但障碍物在单条轨迹内仍是固定的，因此机器人运动边界仍是新的难点。

## 6. 推荐模型：Dynamic-GeoPT

### 6.1 状态定义

最小一步算子应写成：

```text
F_theta(Y_t, G_t, G_t+1, V_wall,t, C_t, Delta_t) -> Y_t+1
```

其中：

- `Y_t`：当前流体状态；
- `G_t, G_t+1`：当前和下一帧几何或其 SDF/occupancy；
- `V_wall,t`：逐表面点/patch 的移动壁面速度；
- `C_t`：来流、步态和关节等全局条件；
- `Delta_t`：预测步长。

若动态 CFD 使用 `kOmegaSST` 的 URANS，`Y_t` 不能只包含 `[Ux, Uy, Uz, p]`。为使状态接近 Markov 完备，至少应考虑：

```text
Y_t = [Ux, Uy, Uz, p, k, omega]
```

可再按求解器输出加入 `nut`、网格速度或 ALE 通量。忽略湍流闭合状态时，网络可能在训练分布内统计拟合，但严格来说并没有得到决定下一步所需的完整状态。

### 6.2 模型数据流

```text
当前体场 Y_t ----------------------> GeoPT/Transolver 空间编码器 ----┐
当前/下一几何 G_t, G_t+1 ----------> 几何与查询编码器 --------------┤
局部表面位置/法向/V_wall ----------> surface-motion tokens ----------┤
关节 q,qdot + 步态 + 来流 + dt ----> global gait token --------------┤
                                                                     v
                                                    persistent latent token bank
                                                    + temporal propagator
                                                                     |
                                                                     v
下一帧查询点 x_t+1 ---------------> cross-attention decoder -> Delta Y_t+1
                                                                     |
                                                        约束/投影 corrector
                                                                     |
                                                                     v
                                                                  Y_t+1
```

### 6.3 关键模块

1. **GeoPT 初始化的空间编码器**：复用已验证的 8-layer Transolver 权重，保持其不规则点集和复杂几何能力。
2. **surface-motion encoder**：对当前/下一表面、法向、壁面速度和部件 ID 编码。可先表面 patch pooling，再与流体 slice tokens cross-attention。
3. **kinematic link encoder**：每个刚体 link 一个 token，以骨架图表达父子关节关系，并与对应表面 patch cross-attention。
4. **global gait token**：编码关节运动和步态相位，作为全局条件，而不是替代局部表面信息。
5. **persistent latent bank**：跨时间保存压缩流体状态；可用 Transformer、GRU gated update 或 Neural ODE 更新。
6. **query decoder**：在下一帧流体点查询场，天然兼容不同点集。
7. **residual prediction**：预测经过坐标传递后的 `Delta Y`，通常比从零重建下一帧更容易。
8. **physics corrector**：至少约束散度和移动壁面 slip；条件允许时用一次粗网格压力投影或 CFD corrector，比只加软 penalty 更可靠。

### 6.4 固定 Eulerian 网格与 ALE 重网格

这是模型设计必须知道、但不要求重新设计数据 pipeline 的接口差异：

- **固定 Eulerian 背景点集 + SDF/mask**：`Y_t(x_i)` 与 `Y_t+1(x_i)` 天然对齐，最适合首个模型和 FNO/ConvLSTM 基线。
- **每帧 ALE/dynamic mesh**：点索引没有物理对应关系，不能把上一场按数组下标直接拼接。必须先用网格速度进行 warp/插值，或用 encoder-decoder/cross-attention 从 `x_t` 查询到 `x_t+1`。

对多姿态机器人，推荐让主模型不依赖相同点索引，即使首版实验使用固定背景采样。

## 7. GNN、RNN/LSTM、神经算子分别能做什么

| 路线 | 能否预测动态 CFD | 优点 | 主要限制 | 在本项目中的角色 |
|---|---|---|---|---|
| GNN / MeshGraphNet | 能，已有长滚动和动态网格先例 | 原生处理非结构网格、局部邻接和变化拓扑 | 大型 3D 网格消息传播昂贵，远程依赖慢 | 强基线；也可作为局部近壁分支 |
| RNN / GRU / LSTM | 能，已有振荡圆柱/ROM/ConvLSTM 先例 | 时间状态明确、实现直接 | 原始百万点场不可直接循环；CNN-LSTM 依赖规则网格 | 用在 latent tokens 上，而不是原始点场上 |
| FNO / ConvLSTM | 能，固定网格瞬态流体已有大量结果 | 高吞吐、成熟、长程卷积/频域算子 | 变化几何和非结构点集不自然 | 固定 Eulerian grid 的重要基线 |
| Transolver | 能学习时间映射 | 不规则点集、全局空间交互、已有 GeoPT 权重 | 没有原生持续状态或滚动稳定保证 | 推荐空间骨干 |
| UPT | 能，专门设计 latent rollout | 网格到固定 latent、任意查询解码、长滚动高效 | 公开动态 benchmark 主要是固定障碍 | 推荐时间架构模板和强基线 |
| PINN | 能表示运动边界 | 直接加入 PDE/边界约束、少标签场景有吸引力 | 三维高 Re 瞬态训练代价和优化难度大 | 辅助约束/重建基线，不建议作为主高速 surrogate |
| Hybrid CFD + NN | 能，长时稳定性通常最好 | 显式守恒/投影，分布外更稳 | 加速比低于纯网络，需保留求解器 | 后期可靠性路线 |

结论：**GNN/RNN/LSTM 都能预测，但“采用某个名字”并不能自动解决运动边界。** 决定成败的是状态是否完整、场如何跨网格对齐、局部壁面速度是否显式输入，以及训练是否覆盖自回归分布。

## 8. 训练策略：不能只做 teacher forcing

### 8.1 推荐损失

```text
L = L_field
  + lambda_div  * L_divergence
  + lambda_wall * L_moving_wall_slip
  + lambda_roll * L_multistep_rollout
  + lambda_force * L_force_moment
```

其中 `L_field` 应按通道归一化，并同时报告近壁、尾流和全域误差。压力需要固定 gauge 或使用 pressure difference，避免任意常数偏移污染指标。

### 8.2 防止滚动崩溃

- 先训练一步 teacher forcing，随后加入 4/8/16 步 unroll；
- 对输入场加与模型误差同尺度的噪声，借鉴 GNS；
- 使用 pushforward trick 或 scheduled sampling，让模型见到自身预测造成的分布偏移；
- 采样不同 `Delta t` 或 lead time，借鉴 Poseidon 的时间条件与半群训练；
- 对高频小尺度采用 refinement/denoising，参考 PDE-Refiner；
- 最终评估必须从真实初始帧连续滚动，不能每步重新喂真值。

### 8.3 训练切分

不能随机打散相邻帧再做 train/test。否则同一条跑步序列的几乎相同姿态和尾迹会同时出现在训练与测试中，误差会严重乐观。

建议按完整序列或完整 gait cycle 划分：

- train：若干完整步态、速度和机器人；
- validation：完整未见序列，用于 checkpoint；
- test-ID：未见时间区间但相同步态族；
- test-motion-OOD：未见步频/速度/动作幅度；
- test-robot-OOD：未见机器人或形体比例。

## 9. 必须比较的基线与消融

### 9.1 基线

1. Persistence：`Y_hat_t+1 = Y_t`。相邻 CFD 帧很接近时，这是必须打败的基线。
2. Static per-frame GeoPT：只看下一帧几何和全局工况，不看上一场。
3. GeoPT-Transolver one-step：上一场 + 下一几何 + 局部壁面运动，无持续 latent。
4. 与 3 完全同架构的 from-scratch。
5. MeshGraphNet 或 GNS 风格动态 GNN。
6. UPT latent rollout。
7. 固定 Eulerian 网格下的 FNO/ConvLSTM。
8. 可选：粗 CFD + 神经 corrector。

### 9.2 消融

| 消融问题 | 对照 |
|---|---|
| GeoPT 预训练是否有用 | GeoPT vs 完全相同架构 from-scratch，多随机种子 |
| summary token 是否有用 | 无全局 token vs 单 global gait token |
| 局部壁面运动是否必要 | 仅全局关节 token vs 加 surface-motion tokens |
| 一个 token 是否足够 | 1 vs 32/128/512 persistent latent tokens |
| 是否需要时间记忆 | 单步 Markov vs latent GRU/Transformer |
| 上一帧场是否必要 | static per-frame vs `Y_t -> Y_t+1` |
| residual 是否更稳 | 直接预测 `Y_t+1` vs 预测 `Delta Y` |
| rollout 训练是否必要 | teacher forcing vs noisy/pushforward/multi-step |
| 物理修正是否必要 | 纯网络 vs divergence/wall loss vs projection corrector |

## 10. 如何判断动态风场预测有效

只报告最终 field loss 不足以支持动态 CFD 有效。至少需要：

### 单步精度

- `[Ux, Uy, Uz, |U|, p, k, omega]` 的逐通道 relative L2、MAE、RMSE；
- 近壁层、肢体间隙、近尾流和远尾流分区指标；
- 2D/3D error map 使用真值与预测统一色标。

### 长滚动稳定性

- 误差随 1/10/50/完整 gait-cycle 步数的曲线；
- 非有限值、能量爆炸或场退化发生时间；
- 速度散度 `||div u||`；
- 移动壁面 slip `||u - v_wall||`；
- 压力漂移和质量流量误差。

### 工程物理量

- 总阻力、侧向力、升力与力矩的时间序列；
- 每个肢体的受力分解；
- 涡脱落/尾迹主频、功率谱和相位误差；
- 一个跑步周期内做功或气动力冲量；
- 均值、RMS 和关键峰值，而非只有逐点平均误差。

### 效率与公平性

- 同一硬件、同一输出分辨率下的推理时间和显存；
- 与动态 CFD 的实际 wall-clock 比较；
- GeoPT 与 scratch 使用相同数据、优化器、epoch 预算和随机种子；
- 同时比较达到共同验证阈值所需 epoch/秒数和最终测试误差。

## 11. 建议的三阶段研究路线

### Stage A：最小有效动态基线

- 固定 Eulerian 查询点或可靠跨网格插值；
- 输入完整 `Y_t`、`G_t/G_t+1` 和逐表面 `V_wall`；
- GeoPT-Transolver 一步 residual prediction；
- GeoPT vs scratch；
- persistence 和 static per-frame GeoPT 基线；
- 先证明一步误差与 10 步滚动均优于基线。

这一步不需要 summary memory token。Navier-Stokes 在完整状态和已知边界条件下具有 Markov 性，先检验“当前状态是否足以预测下一状态”更干净。

### Stage B：latent 动态传播

- 加入多个 persistent latent tokens；
- global gait token 调制 latent update；
- 4/8/16 步 unroll、噪声和 pushforward 训练；
- 与 UPT、MeshGraphNet 对比；
- 评估完整跑步周期及未见步频。

### Stage C：物理稳定与泛化

- 加压力投影/粗 CFD corrector；
- 近壁、力和频谱损失；
- 跨 H1/G1、跨步态与跨来流联合泛化；
- 研究是否能在有限新 CFD 帧下快速微调。

## 12. 可以写成论文的研究问题

- **RQ1：** 几何动态预训练能否提高三维运动边界瞬态 CFD 的数据效率和收敛速度？
- **RQ2：** 全局关节 token 与局部 surface-motion tokens 各自贡献什么？
- **RQ3：** Transolver slice states 加持续 latent propagation，能否在不规则网格上实现稳定长滚动？
- **RQ4：** 预训练优势在一步精度之外，是否延伸到壁面条件、气动力时间序列和尾迹频谱？
- **RQ5：** 模型能否泛化到未见步态速度、相位组合和机器人形体？

一个较稳妥的暂定标题是：

> **Dynamic GeoPT: Geometry-Pretrained Neural Operators for Transient Flow Prediction around Articulated Moving Bodies**

在完成系统检索和实验前，不建议在标题或摘要中声称“first”。

## 13. 权威文献路线图

下面每条均给出原文入口和本项目解读。`直接`表示论文真的包含瞬态或运动边界实验；`间接`表示只提供可迁移架构或稳定性方法。

### A. GeoPT、Transolver 与 latent operator

1. **Wu et al., GeoPT: Scaling Physics Simulation via Lifted Geometric Pre-Training, 2026.**  
   原文：[arXiv HTML](https://arxiv.org/html/2602.20399v2) / [PDF](https://arxiv.org/pdf/2602.20399) / [代码](https://github.com/Physics-Scaling/GeoPT)。  
   解读：主实验聚焦稳态，但附录有当前场到下一场的瞬态 DTCHull 结果；这是动态 GeoPT 最直接的起点，而不是零证据起步。证据等级：**直接，但范围窄**。

2. **Wu et al., Transolver: A Fast Transformer Solver for PDEs on General Geometries, ICML 2024.**  
   原文：[PMLR](https://proceedings.mlr.press/v235/wu24r.html) / [arXiv HTML](https://arxiv.org/html/2402.02366)。  
   解读：固定域 NS 采用过去 10 步到未来 10 步；变化粒子系统则使用 GNN + Transolver。支持把 Transolver作为空间骨干，但不支持直接把它当成完整运动边界时间积分器。证据等级：**直接，边界固定；变化几何为混合模型**。

3. **Alkin et al., Universal Physics Transformers: A Framework for Efficiently Scaling Neural Operators, NeurIPS 2024.**  
   原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2cd36d327f33d47b372d4711edd08de0-Abstract-Conference.html) / [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/2cd36d327f33d47b372d4711edd08de0-Paper-Conference.pdf)。  
   解读：把 29k-59k 自适应网格点压缩到固定 latent tokens，在 latent 空间滚动并任意查询解码；10k 条 OpenFOAM 瞬态轨迹使其成为最接近本项目的架构基线。单条轨迹内障碍物仍固定。证据等级：**直接瞬态，间接运动边界**。

4. **Hao et al., GNOT: A General Neural Operator Transformer for Operator Learning, ICML 2023.**  
   原文：[PMLR](https://proceedings.mlr.press/v202/hao23c.html)。  
   解读：面向不规则网格和多个输入函数，geometry gate 适合融合几何、边界和物理条件；GeoPT 原文也证明其预训练思想可迁移到 GNOT。证据等级：**间接架构**。

5. **Cheng et al., Reference Neural Operators: Learning the Smooth Dependence of Solutions of PDEs on Geometric Deformations, ICML 2024.**  
   原文：[PMLR](https://proceedings.mlr.press/v235/cheng24c.html)。  
   解读：用参考解预测几何变形后的解，强调解对几何扰动的连续依赖。可作为“相邻机器人姿态增量预测”的理论和基线连接，但它不等价于真实时间演化。证据等级：**间接几何变化**。

### B. GNN 与动态网格

6. **Pfaff et al., Learning Mesh-Based Simulation with Graph Networks, ICLR 2021.**  
   原文：[arXiv](https://arxiv.org/abs/2010.03409) / [OpenReview](https://openreview.net/forum?id=roNqYL0_XP)。  
   解读：MeshGraphNet 在网格节点和边上学习一步更新并自回归，覆盖流体和变形网格；适合处理变化拓扑，是必须认真比较的动态网格基线。其 CylinderFlow 障碍本身固定，不能单独证明机器人运动边界。证据等级：**直接动态，部分变化网格**。

7. **Sanchez-Gonzalez et al., Learning to Simulate Complex Physics with Graph Networks, ICML 2020.**  
   原文：[PMLR](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)。  
   解读：Graph Network-based Simulator 从单步监督滚动数千步；对输入状态加噪声是缓解 rollout distribution shift 的关键经验。适合借用训练策略和 Lagrangian 基线。证据等级：**直接动态粒子**。

8. **Brandstetter et al., Message Passing Neural PDE Solvers, ICLR 2022.**  
   原文：[arXiv](https://arxiv.org/abs/2202.03376) / [OpenReview](https://openreview.net/forum?id=vSix3HPYKSU)。  
   解读：提出 temporal bundling 和 pushforward trick，提高自回归稳定性并支持不规则离散。对本项目的价值主要是训练协议，而不只是换成 GNN。证据等级：**直接动态**。

9. **Gao & Jaiman, Predicting Fluid-Structure Interaction with Graph Neural Networks, Physics of Fluids 36, 013622, 2024.**  
   原文：[期刊 DOI](https://doi.org/10.1063/5.0182801) / [作者稿](https://arxiv.org/abs/2210.04193)。  
   解读：以 ALE、POD 网格运动和 hypergraph fluid state 处理弹性安装圆柱与柔性板，并展示长滚动。这是“GNN 能否处理运动边界”的强直接证据，但规模和几何复杂度远低于三维奔跑机器人。证据等级：**直接运动边界/FSI**。

10. **Toshev et al., LagrangeBench: A Lagrangian Fluid Mechanics Benchmarking Suite, NeurIPS 2023 Datasets and Benchmarks.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ccac3b120c7dc86d45f56830732b62be-Abstract-Datasets_and_Benchmarks.html)。  
    解读：系统比较 GNS、SE(3)-equivariant GNN 等粒子流体滚动，并强调物理指标。适合借鉴动态评估，但其 SPH/Lagrangian 表示与 OpenFOAM Eulerian 场不同。证据等级：**直接动态粒子**。

### C. FNO、时空 foundation model 与规则网格路线

11. **Li et al., Fourier Neural Operator for Parametric Partial Differential Equations, ICLR 2021.**  
    原文：[arXiv](https://arxiv.org/abs/2010.08895) / [OpenReview](https://openreview.net/forum?id=c8P9NQVtmnO)。  
    解读：经典 NS 瞬态算子基线，适用于固定规则网格；若机器人以固定 Eulerian 背景网格和 SDF 表示，FNO 很值得比较，否则对每帧变化的非结构网格不自然。证据等级：**直接固定域动态**。

12. **Kovachki et al., Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs, JMLR 2023.**  
    原文：[JMLR](https://www.jmlr.org/papers/v24/21-1524.html)。  
    解读：神经算子的一般理论与系统实验来源，可用于严谨表述“学习解算子”而不是把网络称为数值求解器。证据等级：**理论/综述基础**。

13. **Li et al., Fourier Neural Operator with Learned Deformations for PDEs on General Geometries, JMLR 2023.**  
    原文：[JMLR](https://jmlr.org/papers/v24/23-0064.html)。  
    解读：Geo-FNO 把不规则几何学习映射到统一 latent grid；适合静态不同几何，动态变化域需要每帧一致映射和时间传播。证据等级：**间接几何**。

14. **Li et al., Geometry-Informed Neural Operator for Large-Scale 3D PDEs, NeurIPS 2023.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/70518ea42831f02afc3a2828993935ad-Abstract-Conference.html)。  
    解读：GINO 用 SDF、GNO 和 FNO 组合处理变化的三维车辆几何，是强静态几何基线；需要加时间模块才适合本任务。证据等级：**间接，静态 3D**。

15. **Hao et al., DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE Pre-Training, ICML 2024.**  
    原文：[PMLR](https://proceedings.mlr.press/v235/hao24d.html)。  
    解读：在超过 100k PDE 轨迹上做自回归去噪预训练，说明大规模瞬态预训练与噪声建模能改善下游。主要面向规则网格、多 PDE，不直接解决复杂运动表面。证据等级：**直接动态，间接几何**。

16. **Herde et al., Poseidon: Efficient Foundation Models for PDEs, NeurIPS 2024.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/84e1b1ec17bb11c57234e96433022a9a-Abstract-Conference.html)。  
    解读：使用 time-conditioned normalization 和 PDE 半群性质构造任意时间对训练；适合借鉴 `Delta t` 条件与多 lead-time 训练。仍主要建立在固定规则域流体上。证据等级：**直接动态**。

17. **McCabe et al., Multiple Physics Pretraining for Spatiotemporal Surrogate Models, NeurIPS 2024.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d7cb9db5ade2db7814fbd01ee59f4c7b-Abstract-Conference.html)。  
    解读：跨多个时空系统做任务无关自回归预训练，支持“动态预训练也能迁移”的大方向；不能替代 GeoPT 对复杂三维几何的特长。证据等级：**直接动态预训练**。

18. **Lippe et al., PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers, NeurIPS 2023.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html)。  
    解读：以迭代去噪/refinement 恢复容易被 MSE 忽略的小尺度，提高长滚动；对机器人尾迹高频结构很有参考价值。证据等级：**直接动态稳定性**。

19. **Li et al., Scalable Transformer for PDE Surrogate Modeling (FactFormer), NeurIPS 2023.**  
    原文：[Proceedings](https://papers.nips.cc/paper_files/paper/2023/hash/590daf74f99ee85df3d8c007df9c8187-Abstract-Conference.html)。  
    解读：在二维 Kolmogorov flow 和三维烟流上验证高效时空注意力，说明 Transformer 能预测三维动态场；规则网格和无复杂运动边界限制了直接可比性。证据等级：**直接动态**。

20. **Li et al., Learning Chaotic Dynamics in Dissipative Systems, NeurIPS 2022.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6ad68277e27b42c60ac228c9859fc1a2-Abstract-Conference.html)。  
    解读：Markov neural operator 同时关注短期预测和长期统计，对湍流任务应从“逐帧像不像”提升到“长期统计是否正确”。证据等级：**直接动态/混沌**。

21. **Jiang et al., Training Neural Operators to Preserve Invariant Measures of Chaotic Attractors, NeurIPS 2023.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/57d7e7e1593ad1ab6818c258fa5654ce-Abstract-Conference.html)。  
    解读：一步 MSE 很好不代表长期吸引子或统计正确；支持加入频谱、RMS 和 invariant-statistics 评估。证据等级：**直接动态稳定性**。

### D. RNN/LSTM 与运动边界直接先例

22. **Han et al., Hybrid Deep Neural Network Based Prediction Method for Unsteady Flows with Moving Boundary, Acta Mechanica Sinica 37, 1557-1566, 2021.**  
    原文：[期刊 DOI](https://doi.org/10.1007/s10409-021-01129-4)。  
    解读：结合 CNN、ConvLSTM 和 decoder，从历史流场及边界位置预测强迫振荡圆柱未来流场。它直接回答了“LSTM 能不能做运动边界 CFD”：能，但证据主要是二维、规则表示和单一运动体。证据等级：**直接运动边界**。

23. **Vlachas et al., Data-Driven Forecasting of High-Dimensional Chaotic Systems with Long Short-Term Memory Networks, Proceedings of the Royal Society A, 2018.**  
    原文：[期刊 DOI](https://doi.org/10.1098/rspa.2017.0844)。  
    解读：LSTM 可以在降维表示上预测高维混沌动力学；它更支持“latent-state RNN”，而不是在数百万 CFD 点上直接使用 LSTM。证据等级：**直接动态 ROM**。

24. **Srinivasan et al., Predictions of Turbulent Shear Flows Using Deep Neural Networks, Physical Review Fluids 4, 054603, 2019.**  
    原文：[期刊 DOI](https://doi.org/10.1103/PhysRevFluids.4.054603)。  
    解读：用 POD 系数与 recurrent model 预测湍流低维动力学，是 RNN/ROM 路线的代表。适合作为低维基线，但难以保留机器人附近细粒度三维局部结构。证据等级：**直接动态 ROM**。

### E. 运动边界、流固耦合与混合求解

25. **Nava et al., Fast Aquatic Swimmer Optimization with Differentiable Projective Dynamics and Neural Network Hydrodynamic Models, ICML 2022.**  
    原文：[PMLR](https://proceedings.mlr.press/v162/nava22a.html)。  
    解读：二维可变形游动体；U-Net 每步预测流场，再用 immersed boundary method 计算耦合力。其输入/目标设计直接说明局部边界速度和当前流场应进入下一步预测。证据等级：**直接运动边界/FSI**。

26. **Sundar et al., Physics-Informed Neural Networks Modeling for Systems with Moving Immersed Boundaries: Application to an Unsteady Flow Past a Plunging Foil, Journal of Fluids and Structures 125, 104066, 2024.**  
    原文：[期刊 DOI](https://doi.org/10.1016/j.jfluidstructs.2024.104066) / [作者稿](https://arxiv.org/abs/2306.13395)。  
    解读：在固定 Eulerian 坐标处理已知移动浸入边界，并从速度/边界信息恢复压力。证明 moving-boundary physics constraints 可显式写入，但不是面向大规模高速长滚动的直接替代。证据等级：**直接运动边界**。

27. **Mani et al., SurfsUP: Learning Fluid Simulation for Novel Surfaces, ICCV 2023.**  
    原文：[CVF Open Access](https://openaccess.thecvf.com/content/ICCV2023/html/Mani_SurfsUP_Learning_Fluid_Simulation_for_Novel_Surfaces_ICCV_2023_paper.html)。  
    解读：以 SDF 表示新表面并结合粒子图模拟器，关注流体与未见表面的长滚动。它支持 SDF + local surface encoding，但属于图形学/SPH 设置。证据等级：**直接动态表面，物理设置不同**。

28. **Um et al., Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers, NeurIPS 2020.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper/2020/hash/43e4e6a6f341e00671e123714de019a8-Abstract.html)。  
    解读：训练时让网络修正结果真正进入迭代求解器，从而减少长滚动累积误差。对最终工程可靠版本，粗 CFD/压力投影 + neural corrector 可能比纯黑盒更稳。证据等级：**直接混合动态求解**。

29. **Kochkov et al., Machine Learning-Accelerated Computational Fluid Dynamics, PNAS 2021.**  
    原文：[PNAS/PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8166023/)。  
    解读：学习数值求解器中的闭合/离散组件，实现长时间稳定流体模拟与显著加速。它支持“不要把所有物理都交给黑盒”的备选路线。证据等级：**直接混合 CFD**。

30. **Li et al., NeuralFluid: Neural Fluidic System Design and Control with Differentiable Simulation, NeurIPS 2024.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9a379c1b05793d1c42dc832269834515-Abstract-Conference.html)。  
    解读：包含 dynamic solid boundaries 的可微 Navier-Stokes 控制/设计框架。它更像可微数值求解器，不是 GeoPT 式监督 surrogate，但可作为运动边界物理实现参考。证据等级：**直接运动边界，方法类别不同**。

31. **Free Boundary Neural Operator, Nature Machine Intelligence, 2026.**  
    原文：[Nature](https://www.nature.com/articles/s42256-026-01233-9)。  
    解读：把演化未知域通过拓扑共轭/微分同胚映射到固定参考域。对动态域理论有价值，但给定机器人运动不是自由边界问题，不能直接套用其问题声明。证据等级：**邻近理论**。

### F. 基准与高层综述

32. **Takamoto et al., PDEBench: An Extensive Benchmark for Scientific Machine Learning, NeurIPS 2022 Datasets and Benchmarks.**  
    原文：[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0a9747136d411fb83f0cf81820d44afb-Abstract-Datasets_and_Benchmarks.html)。  
    解读：提供 FNO、U-Net、PINN 等统一基准和 rollout 口径；可借鉴评估与复现规范，不包含机器人运动边界。证据等级：**基准**。

33. **Brunton, Noack & Koumoutsakos, Machine Learning for Fluid Mechanics, Annual Review of Fluid Mechanics, 2020.**  
    原文：[Annual Reviews](https://www.annualreviews.org/content/journals/10.1146/annurev-fluid-010719-060214)。  
    解读：从降阶模型、流场识别到控制的权威综述，适合论文 related work 的历史框架。证据等级：**综述**。

34. **Vinuesa & Brunton, Enhancing Computational Fluid Dynamics with Machine Learning, Nature Computational Science, 2022.**  
    原文：[Nature](https://www.nature.com/articles/s43588-022-00264-7)。  
    解读：系统讨论纯数据 surrogate、闭合建模和混合 CFD 的适用边界。可用于解释为何高保真、长时间和分布外稳定性通常需要物理结构或 solver coupling。证据等级：**综述/观点**。

### G. 补充：运动边界与 FSI 的直接同行评审证据

35. **Zhang et al., HGATSolver: A Heterogeneous Graph Attention Solver for Fluid-Structure Interaction, AAAI 2026.**  
    原文：[AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37129) / [PDF](https://ojs.aaai.org/index.php/AAAI/article/download/37129/41091)。  
    解读：输入历史帧、动态坐标和物性，以流体/固体/界面异质节点与跨域边推进动态 FSI；vanilla Transolver 是其正式基线。它是目前“Transolver 能否做动态界面”的最直接证据，也支持为机器人增加 link/surface 类型与 gated update。证据等级：**直接动态 FSI/Transolver baseline**。

36. **Gupta & Jaiman, A Hybrid Partitioned Deep Learning Methodology for Moving Interface and Fluid-Structure Interaction, Computers & Fluids 233, 105239, 2022.**  
    原文：[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0045793021003479) / [DOI](https://doi.org/10.1016/j.compfluid.2021.105239)。  
    解读：用 POD-LSTM 推进 ALE 移动点云，用 convolutional recurrent autoencoder 推进固定 Eulerian probes，并在界面交换力。它直接展示了“运动界面表示”和“Eulerian 流场表示”可以分模块递推。证据等级：**直接运动边界/FSI**。

37. **Han et al., Deep Neural Network Based Reduced-Order Model for Fluid-Structure Interaction System, Physics of Fluids, 2022.**  
    原文：[期刊 DOI](https://doi.org/10.1063/5.0096432)。  
    解读：卷积编码器、LSTM 和解码器共同预测下一时刻流场，并将结构位移/速度注入 latent state。支持把 RNN 放在压缩状态上，而不是直接放在全部 CFD 点上。证据等级：**直接运动边界/FSI**。

38. **Bublik et al., Neural-Network-Based Fluid-Structure Interaction Applied to Vortex-Induced Vibration, Journal of Computational and Applied Mathematics, 2023.**  
    原文：[期刊 DOI](https://doi.org/10.1016/j.cam.2023.115170)。  
    解读：在随物体变形的非笛卡尔网格上逐步预测流场，并与弹簧-质量-阻尼结构推进耦合。证明 moving mesh CNN 可行，但仍局限于二维层流单圆柱。证据等级：**直接运动网格/FSI**。

39. **Liu et al., A Novel Method for Predicting FSI with Large Deformation Based on Masked Deep Neural Network, Physics of Fluids, 2024.**  
    原文：[期刊 DOI](https://doi.org/10.1063/5.0183290)。  
    解读：在规则流场网格上用随结构变形的 mask 表示大变形柔性边界，再与结构求解器自回归耦合。动态 SDF/mask 路线与固定背景网格机器人表示直接相关。证据等级：**直接大变形 FSI**。

40. **Xiao et al., Fourier Neural Operator Based FSI for Predicting Vesicle Dynamics, Physica D, 2024.**  
    原文：[期刊 DOI](https://doi.org/10.1016/j.physd.2024.134145)。  
    解读：FNO 替代规则网格流体求解器，并与有限差分固体和 immersed-boundary coupling 交替时间推进；插值明显优于运动参数外推。它是固定 Eulerian grid 下的重要 FNO-FSI 基线。证据等级：**直接运动边界/FSI**。

41. **Zhang, Chan & Tai, A Meshless Solver for Blood Flow Simulations in Elastic Vessels Using a PINN, SIAM Journal on Scientific Computing, 2024.**  
    原文：[期刊 DOI](https://doi.org/10.1137/23M1622696)。  
    解读：以 ALE 形式在连续坐标上联合约束 Navier-Stokes 和线弹性。适合引用 meshless physics constraint，但通常每个问题需重新优化，不是本项目追求的快速通用 surrogate。证据等级：**直接运动边界 PINN**。

42. **Bublik et al., Convolution Neural Network for Fluid Flow Simulations in Cascade with Oscillating Blades, Journal of Computational and Applied Mathematics, 2025.**  
    原文：[期刊 DOI](https://doi.org/10.1016/j.cam.2024.116478)。  
    解读：局部 U-Net 按时间层预测振荡叶栅流场，并与结构方程耦合。其限制很有警示意义：运动网格速度超出训练范围时性能下降，说明机器人实验必须专门做关节速度 OOD 测试。证据等级：**直接规定运动边界**。

43. **Zou et al., Overset Grid-Oriented Physics-Informed Graph Framework, Chinese Journal of Aeronautics, 2026.**  
    原文：[期刊 DOI](https://doi.org/10.1016/j.cja.2026.104220)。  
    解读：以 overset 子网格构图，在时间离散损失中加入 Navier-Stokes 物理，处理平移圆柱和俯仰翼型。它与多个机器人 link 的局部子网格/patch 表示相近，但仍是二维刚体运动。证据等级：**直接规定运动边界**。

44. **Zhu et al., A Strongly Coupled Fluid-Structure Interaction Network for Predictive Modelling of Vortex-Induced Vibrations, Journal of Fluid Mechanics 1039, A12, 2026.**  
    原文：[Cambridge Core](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/strongly-coupled-fluidstructure-interaction-network-for-predictive-modelling-of-vortexinduced-vibrations/97ECF78AE6BA27D94D5E27B24EDFFD3C) / [DOI](https://doi.org/10.1017/jfm.2026.11766)。  
    解读：以 physics-constrained autoencoder 学流场 nonlinear normal modes，流体与结构模块每步递归并相互校正，包含高 Reynolds 数案例。仍是单圆柱，但显示强耦合 latent update 能恢复小尺度结构。证据等级：**直接动态 FSI**。

## 14. 最终判断

### 对“Transolver 真的能做到吗”的回答

**能作为候选基座，但目前证据不足以直接宣称能完成本任务。** 它已经能学习固定域时间算子，也能与 GNN 结合处理变化粒子几何；它的 slice attention 适合压缩机器人周围的大型不规则点集。然而，时间记忆、局部移动边界、跨网格对齐、湍流闭合状态和长滚动稳定性都不是原始 Transolver 自动提供的。

### 对“summary token 是否是正确方向”的回答

**方向对了一半。** 全局 summary/gait token 应保留，但只能承担全局条件。真正决定运动边界流体响应的是逐表面位置、法向和壁面速度，因此需要 `global token + local surface-motion tokens + multiple persistent latent tokens`，而不是把所有信息压入单 token。

### 最推荐的论文连接方式

```text
GeoPT/Transolver      -> 复杂三维几何预训练与不规则点空间算子
UPT                   -> 固定 latent 空间中的高效时间滚动
MeshGraphNet/GNS      -> 动态局部相互作用、变化网格与 rollout 噪声训练
Poseidon/MP-PDE       -> 时间条件、半群采样、pushforward 与多步稳定性
Moving-boundary papers -> 局部壁面位置/速度条件和物理边界验证
Solver-in-the-Loop    -> 长时稳定的物理 corrector 备选方案
```

由此形成的研究不是简单地“给 Transolver 加一个 token”，而是：**研究几何预训练空间算子如何与运动边界条件和 latent 时间传播结合，构成可在未见机器人步态上稳定滚动的三维瞬态 CFD surrogate。**

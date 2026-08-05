# EAGLE 动态 CFD 数据集调研

## 结论

EAGLE 是当前与机器人动态风场任务最接近的公开 CFD 基准之一。它研究移动无人机与复杂地面之间的二维非稳态湍流，要求模型根据当前动态网格、边界类型和流场，自回归预测未来速度与压力。它适合用来验证 DynamicTransolver 的多步训练、长时程稳定性和动态边界表示，但不适合直接替代三维关节机器人 CFD 数据。

最重要的判断如下：

1. EAGLE 所称约 110 万个 mesh samples，是 `1,184 条轨迹 x 990 帧 = 1,172,160 帧`，不是 110 万种独立几何。
2. 数据有约 592 种地面几何，每种几何产生左右两个飞行方向。无人机轨迹在不同场景间受控为同一类轨迹，主要变化来自地面几何和飞行方向。
3. 每帧平均约 3,388 个二维网格节点，远小于当前 H1 实验的 30,000 个三维查询点；但 EAGLE 的轨迹数量和几何多样性远大于当前单轨迹 H1 数据。
4. 官方模型不是单步 teacher forcing。公开训练代码在训练时自回归展开 6 步，验证展开 25 步，官方评估报告 1、50、250 步误差。这与我们的长 rollout 问题直接相关。
5. EAGLE 只公开 `[Vx,Vy,PS,PG]`，没有公开 RSM 的湍流闭合状态。它本身也是“只观测部分求解器状态”的代理建模任务。
6. 最合理的用途是先把 DynamicTransolver 移植到 EAGLE，和 MeshGraphNet、EAGLE Mesh Transformer 做公开基准对比；不建议将二维 EAGLE 场直接混入三维机器人训练集。

权威来源包括 [ICLR 2023 论文](https://openreview.net/forum?id=mfIX4QpsARJ)、[官方项目页](https://eagle-dataset.github.io/)、[官方代码](https://github.com/eagle-dataset/EagleMeshTransformer) 和 [LIRIS 数据页](https://datasets.liris.cnrs.fr/eagle-version1)。

## 数据卡

| 项目 | EAGLE |
|---|---|
| 任务 | 二维非稳态湍流的自回归未来预测 |
| CFD 场景 | 两旋翼二维 UAV 在不规则地面上方飞行 |
| CFD 软件 | ANSYS Fluent |
| 数值模型 | 非稳态 RANS，Reynolds Stress Model（RSM） |
| 空间域 | `5 m x 2.5 m` 二维区域 |
| 时间采样 | 30 fps，990 帧，33 s |
| 几何 | Step 197、Triangular 199、Spline 196，共 592 种 |
| 轨迹 | 每种几何左右两个方向，共 1,184 条 |
| 划分 | train 948、validation 118、test 118 |
| 原始网格 | 每帧约 162,760 个控制点，原始数据约 3.9 TB |
| 发布网格 | 每帧平均 3,388 个节点，动态三角网格 |
| 发布规模 | 1,172,160 帧；论文统计解压数据约 270 GB |
| 当前压缩下载 | Step 27 GB、Triangular 29 GB、Spline 33 GB，共约 89 GB；预计算 cluster 2.7 GB |
| 发布许可 | 数据页标记为 Creative Commons，但没有给出具体 CC 子类型；使用前应向维护者确认署名和再发布条件 |
| 代码许可 | MIT |

论文中的 270 GB 与下载服务器当前显示的约 89 GB 不冲突：前者是数据集存储统计，后者是三个压缩包的下载体积。下载页同时提供 SHA-256，可做完整性校验。

## 物理与数值设置

场景外部边界除顶部出口外均采用壁面条件。无人机的两个旋翼在二维模型中被表示为两个方形区域，其底边施加与旋翼转速成比例的入口速度，其他边为壁面。地面采用三类程序化轮廓：阶梯、三角折线和样条曲线。

无人机轨迹来自二维动力学模型的 MPC 控制，可平移和绕垂直于平面的轴旋转。不同场景采用受控的共同飞行模式，地面轮廓决定下洗气流、地面效应和涡结构的差异。因此 EAGLE 同时包含：

- 移动流动源；
- 随时间变化的无人机边界；
- 随时间更新的计算网格；
- 不同场景的静态地面几何；
- 长时间自回归预测。

这比固定边界上的普通时变 PDE 更接近 H1 跑步任务。但它仍不是关节机器人问题：无人机是一个刚体运动源，EAGLE 没有 19 个关节和 24 个 link 独立运动所产生的拓扑邻近变化。

论文称 Fluent 使用 RSM 的五个湍流方程，并认为它比二方程 `k-epsilon`、`k-omega` 更适合该场景。这里应理解为作者的求解配置和建模选择，不能据此推导 EAGLE 是 DNS 或具有普适的高保真精度。它仍是 RANS 标签。

## 文件与张量

每条 simulation 目录包含：

```text
sim.npz
triangles.npy
```

`sim.npz` 的公开字段为：

| 字段 | 语义 | 单条轨迹的逻辑形状 |
|---|---|---|
| `pointcloud` / `mesh_pos` | 动态节点二维坐标 | `[T,N,2]` |
| `VX`, `VY` | 二维速度 | 各 `[T,N]`，组合为 `[T,N,2]` |
| `PS`, `PG` | 动压、静压 | 各 `[T,N]`，组合为 `[T,N,2]` |
| `mask` / `node_type` | 节点边界类型 | `[T,N]` |
| `triangles.npy` | 每帧三角形顶点索引 | `[T,F,3]` |

节点类型沿用 MeshGraphNet 编码，包括 normal、input、output、wall 和 disabled。不同 simulation 的节点数和边数不同，官方 `collate` 用 ghost nodes/edges 补齐 batch；同一 simulation 在代码中表示为规则的 `[T,N,*]` 张量。

需要注意，公开代码的 `pressure` 是两个通道 `[PS,PG]`，不是一个标量压力；这与我们当前 `[Ux,Uy,Uz,p]` 的 4 通道恰好同维，但物理含义不同，不能直接复用输出头。

## 官方预测协议

官方 Mesh Transformer 的一步算子可写为：

\[
\hat q_{t+1}=q_t+\Delta q_\theta(x_t,E_t,\text{node\_type}_t,q_t).
\]

其中 `q=[Vx,Vy,PS,PG]`。模型先在原网格上做图编码，再把节点聚成 coarse tokens，在 coarse graph 上做全局 self-attention，最后把特征取回原节点并预测场增量。入口、壁面和禁用节点在每一步之后被真值边界状态强制覆盖。

公开代码的关键设置是：

- 训练 1,000 epochs；
- batch size 2；
- Adam，学习率 `1e-4`；
- 训练窗口 6 帧，而论文附录曾写 8 帧，代码明确注明实际为 6 帧；
- 验证窗口 25 帧；
- 状态增量自回归；
- 速度损失权重 1，压力损失权重 0.1；
- 默认 latent width 512、4 个 attention blocks、4 heads；
- 训练窗口从 990 帧轨迹中随机裁剪。

官方仓库给出的已发布 checkpoint 结果为：

| rollout horizon | 官方 N-RMSE |
|---:|---:|
| 1 | 0.0811 |
| 50 | 0.352 |
| 250 | 0.634 |

这个 N-RMSE 按速度和压力的训练集标准差分别归一化后相加，和我们当前使用的联合 relative L2 不是同一指标。因此不能把 `0.634` 与 H1 rollout mean `0.367` 直接比较，也不能把 EAGLE 的 `0.0811` 当成 8.11% 的普通相对 L2。

## 与 H1 DynamicTransolver 的对照

| 维度 | EAGLE | 当前 H1 动态实验 |
|---|---|---|
| 空间 | 2D 动态三角网格 | 3D 固定查询点 |
| 每帧点数 | 平均 3,388 | 30,000 |
| 状态 | `[Vx,Vy,PS,PG]` | `[Ux,Uy,Uz,p]`，正式计划可加 `k,omega` |
| 几何表达 | 动态坐标、边、node type | 下一帧 SDF、最近法向、移动壁速、boundary features |
| 运动对象 | 二维刚体 UAV/旋翼入口 | 19 关节、24 link 的关节机器人 |
| 轨迹数 | 1,184 | 当前严格过拟合资产 1 条 |
| 每轨迹帧数 | 990 | 200 |
| 训练时间展开 | 6 步自回归 | 当前基线主要为单步，待加入 TBPTT/DCCL |
| 测试 horizon | 1、50、250，论文还展示 400 | 当前完整 199 步 rollout |
| 标签模型 | Fluent URANS/RSM | OpenFOAM 瞬态 CFD，当前字段与精度按现有资产 |

EAGLE 每帧点数只有 H1 30k 的约 11.3%，但训练轨迹数是当前单轨迹实验的 1,184 倍。对动态代理模型而言，后者通常更重要：一个高分辨率轨迹可以证明模型有拟合能力，却不能训练对新运动、几何和流态的泛化。

## 可以迁移的设计

### 1. 状态增量预测

EAGLE 采用 `q_next = q_prev + delta_q`，与 DynamicTransolver V0 当前规则一致。这支持继续把 Transolver 作为时间步算子，而不是一次性输出完整轨迹。

### 2. 多步自回归训练

EAGLE 的公开结果说明，动态 CFD 模型从训练阶段就应看到自己的预测状态。对当前 H1，最直接的对齐实验是：

- teacher forcing 单步基线；
- 6 步 stop-gradient rollout；
- 6 步 TBPTT；
- 再按 `1 -> 4 -> 8 -> 16` 增长 horizon。

这里的 6 步不是必须照搬，而是一个有公开基准支持的起点。

### 3. 每步重施边界条件

EAGLE 在每个 rollout step 将 inlet、wall 和 disabled nodes 的状态替换为真值边界值。H1 也应在每一步之后按 `fluid_mask`、移动壁速和下一帧几何重新施加边界，而不能让网络自由更新固体内部和壁面点。

### 4. 局部编码与全局 token

EAGLE 通过局部 GNN 编码、cluster pooling、coarse global attention、retrieve 解决长距离相互作用。Transolver 的 physical slice tokens 在功能上与 coarse mesh tokens 相近。这为我们的方向提供了直接的结构类比：不需要把 summary token 作为唯一动态机制，已有 slice tokens 本身就能承载全局流场交互；时间信息应通过上一帧场、边界运动和多步训练进入。

## 不能直接迁移的部分

1. **二维到三维**：EAGLE 权重的位置编码、邻接关系和速度通道都与 H1 不兼容。
2. **刚体到关节体**：EAGLE 没有 link identity、关节速度、相互靠近的肢体表面和遮挡拓扑变化。
3. **网格到点集**：EAGLE 显式使用每帧 triangles；当前 DynamicTransolver 不依赖 CFD 网格边。若做公平 EAGLE benchmark，需要为 Transolver 构造点特征，但不应偷偷使用未来场信息。
4. **双压力通道**：EAGLE 的 `PS,PG` 不能映射为 H1 的 `p,k` 或 `p,omega`。
5. **部分物理状态**：EAGLE 求解器使用 RSM，却没有把完整湍流闭合变量提供给网络。它的成功不能证明四通道 H1 状态严格满足 Markov 性，只说明网络可在部分状态下得到有用近似。
6. **边界真值依赖**：官方 rollout 使用未来每帧的节点类型和真值边界值。这是已知外生边界条件，不是纯自由演化。我们报告结果时也必须明确未来机器人运动是否预先给定。

## 推荐实验路线

### A. 最小可行 EAGLE pilot

先下载一种几何包，例如 Step 27 GB，不立即下载全部数据。实现：

1. 校验官方 SHA-256。
2. 使用官方 split 中属于 Step 的轨迹，保持 geometry-level 隔离。
3. 先用 16 条训练、4 条验证、4 条测试做数据加载和显存 smoke test。
4. 输入 `mesh_pos + node_type + q_t`，输出 `delta_q`。
5. 比较单步、6 步 NOG 和 6 步 TBPTT。
6. 同时报告官方 N-RMSE 与我们统一的分通道 relative L2。

这个 pilot 能回答 DynamicTransolver 是否具备公开动态网格 CFD 的基本竞争力，但不能复现论文完整精度。

### B. 正式公开基准

下载三类几何和 cluster 数据，严格使用官方 `948/118/118` split。至少比较：

- persistence；
- MeshGraphNet；
- 官方 EAGLE Mesh Transformer；
- DynamicTransolver from scratch；
- DynamicTransolver + GeoPT initialization；
- DynamicTransolver + 多步课程。

评价 horizon 至少包含 `1, 6, 25, 50, 250`，并记录误差随 lead time 的完整曲线、单帧推理时间、峰值显存和发散率。GeoPT 是三维静态预训练，若在二维 EAGLE 上使用，需要明确哪些层可兼容；很可能只能比较 Transolver 架构，不能公平加载原三维权重。

### C. 对机器人数据协议的反向要求

EAGLE 说明高价值动态 CFD 数据集应按“多轨迹、多几何/运动条件、长时间序列”组织，而不仅是增加单帧点数。H1/G1 正式数据至少应做到：

- 多 cadence、amplitude、初始相位和风况；
- 轨迹级 train/validation/test 隔离；
- 每一步保存未来几何和移动壁面条件；
- 统一时间间隔并记录物理时间；
- 保存 `k,omega` 或明确论证省略闭合状态的后果；
- 保存质量守恒、边界条件和 CFD 收敛诊断。

## 风险与待确认项

1. LIRIS 页面只写“Creative common”，没有注明 CC BY、CC BY-NC 或其他具体版本。正式下载、再分发或发布衍生数据前，应向数据维护者确认许可证全文。
2. 官方 dataloader 注明归一化统计可能与最终发布版本不完全一致，因为项目期间删除过部分 simulation。复现实验应分别报告“官方硬编码统计”和“仅由训练集重算统计”。
3. 论文与当前代码存在训练窗口 8 步和 6 步的差异；应以公开代码的 6 步作为可复现基线，并在论文中披露差异。
4. EAGLE 是 URANS/RSM 合成标签，不是实验测量或 DNS。它验证的是代理模型对该数值模型的拟合与 rollout，不是现实世界气动真值。
5. 官方评估会在边界节点注入真值状态，复现时必须保留该规则；否则误差与论文不可比。

## 最终建议

建议采用 EAGLE，但定位为两个用途：

1. **公开方法基准**：证明 DynamicTransolver 能处理动态网格、移动边界和 250 步自回归，并与已发表架构直接对比。
2. **训练协议来源**：把 6 步自回归训练、每步边界重施加、轨迹级划分和 lead-time 曲线迁移到 H1/G1。

不建议把 EAGLE 作为 H1 的直接预训练语料主线。二维到三维、刚体到关节体、显式图到固定点集的域差异太大；更有说服力的论文路线是“同一 DynamicTransolver 方法分别在 EAGLE 公共基准和 H1/G1 新数据上验证”，而不是把两者混合训练后难以解释收益来源。

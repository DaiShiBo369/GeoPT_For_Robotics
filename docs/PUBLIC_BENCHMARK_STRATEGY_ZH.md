# DynamicTransolver 公开 Benchmark 与论文比较策略

## 目标

论文需要回答的不是“我们的 H1 误差是否小”，而是：

> 在相同公开数据、相同划分、相同输入信息和相同评价代码下，DynamicTransolver 是否比已有瞬态 CFD surrogate 更准确、更稳定或更高效？

仅将机器人实验的 relative L2 与其他论文的 N-RMSE、RMSE 或 MAE 横向比较不成立。可以发表的优势必须来自同一 benchmark 上的 head-to-head evaluation（正面对比）。

推荐建立三层证据：

1. **EAGLE 主榜**：动态网格、移动流动源、复杂湍流、250 步自回归。
2. **RealPDEBench Controlled Cylinder + FSI**：真实实验与 CFD 配对、运动边界、官方 Transolver baseline 和公开 leaderboard。
3. **H1/G1 机器人实验**：三维关节变边界，证明方法能扩展到公开 benchmark 尚未覆盖的复杂场景。

SURF-Dynamic 可作为较低成本的边界条件泛化补充，但不应替代前两项。

## 候选 Benchmark 评级

| Benchmark | 瞬态 | 边界在轨迹内变化 | CFD | 公开划分/代码 | 已有强基线 | 与机器人任务相关性 | 建议 |
|---|---:|---:|---:|---:|---:|---:|---|
| EAGLE | 是 | 是，UAV/动态网格 | Fluent URANS/RSM | 是 | MGN、EAGLE Transformer、M4GN、Latent-FM、FLARE | 高 | 主 benchmark |
| RealPDE Controlled Cylinder | 是 | 是，强迫振动圆柱 | CFD + PIV | 是 | 10 个模型，含 Transolver、DPOT | 高 | 第二主 benchmark |
| RealPDE FSI | 是 | 是，涡激振动 | CFD + PIV | 是 | 10 个模型，含 Transolver、DPOT | 高 | 第二主 benchmark |
| NeurIPS 2025 rigid-body FSI | 是 | 是，显式运动控制信号 | Aquarium/IBM | 部分公开 | U-Net、FNO、WNO、ViT | 很高 | 机制补充 |
| SURF-Dynamic | 是 | 入口速度随时间变化，固体不动 | Fluent | 是 | MGN、EAGLE | 中 | 泛化补充 |
| CylinderFlow/Airfoil | 是 | 固定固体边界 | CFD | 是 | 大量 GNN 方法 | 中低 | 架构 sanity check |
| PDEBench/FD-Bench | 是 | 多为固定/周期边界 | 数值 PDE | 是 | 大量 operator | 低 | 长时稳定补充 |
| FlowBench/DrivAer/AirfRANS | 多为稳态 | 样本间几何变化 | CFD | 是 | 大量静态模型 | 低 | 不支持动态主张 |

## 主 benchmark：EAGLE

### 为什么最匹配

EAGLE 是 ICLR 2023 发布的二维非稳态湍流 benchmark。UAV 在复杂地面上方运动，计算网格随时间更新，模型根据当前网格和流场递归预测未来 `[Vx,Vy,PS,PG]`。数据包含 1,184 条轨迹、每条 990 帧，官方划分为 948/118/118。

它同时覆盖：

- moving source（移动流动源）；
- moving boundary（移动边界）；
- dynamic mesh（动态网格）；
- turbulent transient flow（瞬态湍流）；
- unseen geometry（未见地面几何）；
- 250-step rollout（长时滚动预测）。

这是目前最适合支撑“瞬态变边界 CFD surrogate”主张的成熟公开数据集。详细数据卡见 [EAGLE_DATASET_RESEARCH_ZH.md](EAGLE_DATASET_RESEARCH_ZH.md)。

### 已发表成绩

不同论文存在指标实现和训练协议差异，必须分组展示，不能混成一个排行榜。

#### 组 A：公开 FLARE 协议下的 combined NRMSE

| 方法 | +1 | +10 | +25 | +50 | +250 |
|---|---:|---:|---:|---:|---:|
| MeshGraphNet | 0.0741 | 0.1416 | 0.2235 | 0.3351 | 0.6286 |
| PIORF | 0.0757 | 0.1419 | 0.2279 | 0.3470 | 0.7050 |
| FLARE | **0.0696** | **0.1318** | **0.2110** | **0.3285** | **0.6257** |

FLARE 使用 15 层 MGN、1,000 epochs、训练 horizon 6、压力损失权重 0.1。该表为当前最清晰的公开长时目标。

对我们的建议门槛：

- 最低可报告目标：在三个随机种子上显著低于原 EAGLE checkpoint 的 `+250 = 0.634`。
- 有竞争力目标：低于 FLARE 的 `+250 = 0.6257`，且 `+1` 不明显变差。
- 强结果目标：`+250 < 0.59`，即相对 FLARE 至少约 5% 改善，同时获得更低的 lead-time AUC。

这些只是实验目标，不应在结果产生前写成结论。

#### 组 B：Latent Flow Matching 的逐场 NRMSE

| 方法 | +1 u/p | +50 u/p | +250 u/p |
|---|---|---|---|
| EAGLE Transformer | 0.0537 / 0.4590 | 0.3494 / 1.4432 | 0.6826 / 2.4130 |
| Latent-AR | 0.0766 / 0.0756 | 0.4216 / 0.4157 | 0.6678 / 0.5926 |
| Latent-FM, ensemble=1 | 0.0724 / 0.0720 | 0.4030 / 0.4115 | 0.6625 / 0.6077 |
| Latent-FM, ensemble=8 | 0.0765 / 0.0755 | 0.3925 / 0.3929 | 0.6360 / 0.5795 |

该论文显示原 EAGLE loss 将压力权重设为 0.1，导致速度较强、压力较弱。我们的论文必须分通道报告，不能只优化 combined score 后掩盖压力误差。

#### 组 C：M4GN 的 raw full-rollout RMSE

| 方法 | RMSE-all | 训练显存 | 单步推理 |
|---|---:|---:|---:|
| MGN | 4.13 ± 0.05 | 10,525 MB | 35.8 ms |
| EAGLE | 4.24 ± 0.06 | 7,254 MB | 35.2 ms |
| M4GN | **3.95 ± 0.05** | **5,308 MB** | **28.4 ms** |

该表使用 raw RMSE-all，不等于前两组 NRMSE。它适合构建 accuracy-efficiency Pareto 图，但必须复现相同预处理后才能加入我们的结果。

### EAGLE 公平输入合同

建议把 EAGLE 转换为 DynamicTransolver 的统一接口：

```text
query_xyz_t       [B,N,3]     # [x,y,0]
previous_state    [B,N,4]     # [Vx,Vy,PS,PG]
boundary_feat     [B,N,Cb]    # node type、节点位移/速度、边界运动
geometry_t1       [B,N,Cg]    # 下一步可知的网格/边界条件
prediction        [B,N,4]     # q_t + predicted_delta
```

公平性要求：

1. 只能使用官方 baseline 在预测时可获得的当前/未来边界信息。
2. 不得使用未来内部流场、未来压力或由真值流场计算的特征。
3. 官方方法每一步会重施 inlet、wall 和 disabled node 的真值边界状态，我们也必须执行同一规则。
4. 保持官方 geometry-level split、归一化统计和测试帧起点。
5. 同时实现官方 NRMSE 和逐通道 NRMSE，输出逐 lead-time 曲线。

### EAGLE 必须比较的模型

| 模型 | 目的 |
|---|---|
| Persistence | 判断流场变化是否足够大 |
| 官方 MeshGraphNet | 局部 message passing 基线 |
| 官方 EAGLE Transformer | 原始任务专用基线 |
| FLARE-MGN | 2026 长时基线 |
| 原始 Transolver from scratch | 检验普通 Transolver 是否已经足够 |
| DynamicTransolver from scratch | 隔离动态结构改动收益 |
| DynamicTransolver + GeoPT | 检验静态预训练的迁移收益 |

最后三项必须使用同一参数预算或同时报告参数量。GeoPT 初始化不能与较小的 from-scratch 模型比较后声称预训练有效。

## 第二主 benchmark：RealPDEBench

### 为什么论文价值很高

RealPDEBench 是 ICLR 2026 Oral，提供真实 PIV 与配对 CFD、官方代码、公开 checkpoint、统一指标和可提交 leaderboard。它已经包含原始 Transolver baseline，因此特别适合证明“我们对 Transolver 的动态修改优于静态基座”。

优先选择：

#### Controlled Cylinder

- 强迫振动圆柱，频率 0.5–1.4 Hz；
- Reynolds 数 1,781–9,843；
- 96 条真实轨迹和 96 条配对 CFD；
- 每条 3,990 帧，`dt=2.5e-3 s`；
- 真实场 `[u,v]`，CFD 场 `[u,v,p]`；
- OOD 测试按 Reynolds 数和控制频率隔离；
- 总数据约 176 GB，其中真实 25 GB、数值 151 GB。

#### FSI

- 双圆柱涡激振动，两向流固耦合；
- Reynolds 数 3,272–9,068，变化质量比；
- 51 条真实轨迹和 51 条配对 CFD；
- 每条 2,173 帧，`dt=2e-3 s`；
- 真实/数值分辨率均为 `128x128`；
- 总数据约 102 GB。

### RealPDE 三种必须遵循的训练范式

1. numerical-only：仅用 CFD 训练，在真实 test 上评估。
2. real-only：仅用实验数据训练。
3. numerical pretrain + real finetune：CFD 预训练后微调真实数据。

我们的 GeoPT 叙事最适合第三项：

```text
GeoPT static pretraining
    -> DynamicTransolver on numerical transient CFD
    -> real PIV finetuning
```

这可把论文贡献从“只拟合 CFD 标签”提高到“对真实流场数据也有迁移收益”。但 GeoPT 与 RealPDE 的二维/三维域差异必须通过 from-scratch 和普通 Transolver 对照量化。

### RealPDE 评价表

严格使用官方九项指标：

- RMSE、MAE、relative L2、R2；
- frequency RMSE；
- kinetic energy error；
- frequency error；
- MVPE；
- finetune update ratio。

还应使用官方 2-round、3-round autoregressive evaluation，并额外给出更长 rollout 的完整曲线。官方论文指出普通 Transolver 短期有竞争力，但比 U-Net/DPOT 更快退化；这恰好是 DynamicTransolver 应解决的问题。

成功标准不应只设为“超过原始 Transolver”。更有说服力的标准是：

1. 在 relative L2 和 fRMSE 上进入全部十个 baseline 的前两名；
2. 在 3-round rollout 上保持前两名；
3. 在 OOD control frequency / Reynolds number 上优于 U-Net、DPOT-S；
4. 用更少真实 finetune updates 达到相同误差；
5. 向官方 leaderboard 提交结果。

### RealPDE 的限制

公开 Arrow 数据保存固定 Eulerian grid 上的场，运动边界并没有像 H1 一样以 SDF、法向和 link velocity 独立存储。控制频率和 Reynolds 数主要编码在轨迹标识和参数划分中。因此：

- 使用官方输入时，它能证明运动边界流场预测能力，但不能单独证明显式机器人运动编码有效。
- 若额外从运动规律生成 cylinder mask/velocity，必须为所有 baseline 提供同样信息并重新训练，单独标为 boundary-conditioned protocol。
- 官方 leaderboard 的主结果应保留原输入合同；显式边界条件版本作为补充消融。

## 机制 benchmark：rigid-body FSI control dataset

NeurIPS 2025 ML4PS workshop 的 rigid-body FSI benchmark 将边界点速度序列显式表示为控制信号，目标由初始 `[u,v,p]` 和运动序列预测未来 `[u,v,p]`。它包含 periodic oscillation 和 random movement 两类运动。

这与我们的架构形式高度一致：

```text
previous flow + moving-boundary control sequence -> future flow
```

公开 baseline 的最佳最终帧 MAE 来自 U-Net/WNO direct concatenation，例如：

| 数据 | 方法 | u MAE | v MAE | p MAE |
|---|---|---:|---:|---:|
| Periodic | U-Net concat | 0.030 | 0.028 | 2.19 |
| Random | U-Net concat | 0.105 | 0.090 | 17.8 |

但它目前只是 6 页 workshop 论文，数据只公开了子集，评估主要是从初始状态与整段 control 直接预测最终状态，不是成熟的长 rollout 排行榜。因此适合作为“summary/control token 是否有效”的机制实验，不宜承担主 SOTA 结论。

## 补充 benchmark：SURF

SURF 是 LoG/PMLR 2024 的二维 Fluent transient benchmark，包含七个数据族，每个至少 1,200 条、300 步轨迹。最相关的是：

- SURF-Dynamic：两个小入口的速度按随机振幅/频率随时间变化；
- SURF-Topology：障碍物和弯管拓扑变化；
- SURF-Full：合并动态边界、拓扑和参数范围；
- SURF-Mesh：测试分辨率迁移。

它不能证明移动固体边界，因为固体在单条轨迹中不动；但可以回答 DynamicTransolver 是否泛化到未见边界条件、拓扑、参数范围和网格分辨率。建议只在 EAGLE/RealPDE 完成后加入。

## 论文中如何展示优势

### 表 1：公开 moving-boundary 主结果

在 EAGLE 上报告：

| Model | Params | +1 | +10 | +25 | +50 | +250 | AUC-250 | ms/step | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

每个数字为三个种子 `mean ± std`。AUC-250 是逐 lead-time NRMSE 的平均，防止只挑某个有利 horizon。

### 表 2：场变量和物理误差

分别报告：

- velocity NRMSE；
- pressure NRMSE；
- divergence / mass conservation proxy；
- wall boundary violation；
- 最大速度和压力异常率；
- 250 步有限值 rollout 比例。

### 表 3：RealPDE sim-to-real

对 Controlled Cylinder 和 FSI 分别报告：

- numerical-only -> real test；
- real-only；
- numerical pretrain -> real finetune；
- seen、in-distribution、OOD 三种参数区间；
- 1/2/3-round rollout；
- 达到相同验证误差所需 update 数。

### 图 1：accuracy-efficiency Pareto

横轴单步推理时间或 GPU-hours，纵轴 `+250 NRMSE`。将 DynamicTransolver、EAGLE、MGN、M4GN、FLARE 和 Latent-FM 标在同图，但只有采用同一计时环境的方法使用实心点；论文引用的异机结果使用空心点并明确不可直接比较。

### 图 2：误差随时间演化

展示 `t=1...250` 的：

- mean NRMSE；
- 25%–75% trajectory 区间；
- 最差 10% trajectory；
- velocity / pressure 分通道曲线。

### 图 3：moving-boundary error maps

选择相同测试轨迹和 horizon，展示 Ground Truth、baseline、ours 和 absolute error。色标必须统一，近壁区和尾流区单独放大。

### 图 4：数据效率与收敛速度

用官方训练集的 10%、25%、50%、100% 比较：

- DynamicTransolver from scratch；
- DynamicTransolver + GeoPT；
- 原始 Transolver。

报告达到共同验证误差阈值所需 epoch、GPU-hours 和 update 数。这是 GeoPT 预训练价值最直接的证据。

## 可写入论文的结论等级

| 实验结果 | 可以声称 | 不能声称 |
|---|---|---|
| 只在 H1 单轨迹过拟合 | 模型具备拟合动态机器人 CFD 的能力 | 泛化、SOTA、优于现有方法 |
| EAGLE 超过原始 Transolver | 动态扩展优于静态 Transolver | 超过所有公开方法 |
| EAGLE 在统一协议超过 FLARE/M4GN | 在 EAGLE moving-boundary benchmark 达到新 SOTA | 对所有三维 CFD 都更好 |
| RealPDE CFD/real finetune 均领先 | 对真实测量具有更强 sim-to-real 迁移 | 对任意机器人现实风场准确 |
| H1/G1 多运动 OOD 也领先 | 可扩展到三维关节变边界 | 已验证真实机器人实验 |
| 再有风洞/PIV 机器人数据 | 对真实机器人风场有实验支持 | 完整工程认证 |

最理想的论文主张是：

> DynamicTransolver improves long-horizon prediction on public moving-boundary CFD benchmarks, transfers more efficiently from simulation to measured flows, and extends to 3D articulated humanoid aerodynamics.

中文：

> DynamicTransolver 在公开运动边界 CFD 基准上提高了长时程预测精度和稳定性，在数值模拟到真实测量的迁移中具有更高数据效率，并可扩展到三维关节人形机器人气动场景。

只有完成 EAGLE、RealPDE 和 H1/G1 三层实验后，才适合使用这句话。

## 公平性与防止伪提升

1. 使用官方 split，不重新挑选测试轨迹。
2. 归一化统计只由训练集计算。
3. 所有模型获得相同边界条件和历史帧。
4. 不能根据 test 调 horizon、loss 权重或 early stopping。
5. 至少三个随机种子，按同一轨迹做 paired comparison。
6. 同时报告参数量、训练预算、显存和推理时间。
7. 同时报告短期和长期，不能只选择最有利的 `+1` 或 `+250`。
8. 所有公开论文数字注明“引用”或“本地复现”；主结论优先使用本地统一复现。
9. 若修改数据采样、边界覆盖或压力权重，必须作为新 protocol，不与官方数值直接排序。
10. 发布 adapter、配置、seed、checkpoint hash 和逐轨迹预测。

## 推荐执行顺序

### Phase 0：协议冻结

- 固定 EAGLE、RealPDE 的 commit 和数据 SHA-256。
- 实现官方 metrics 的单元测试。
- 用官方 checkpoint 重现论文/README 数值，误差允许范围预先设定。
- 写 experiment manifest，保存数据、代码、配置和权重 hash。

### Phase 1：EAGLE 主榜

- 先下载一个几何包完成 loader 和 6-step training smoke test。
- 再使用完整 948/118/118 split。
- 运行 Transolver、DynamicTransolver scratch、GeoPT 三种子。
- 生成 +1/+10/+25/+50/+250 和 AUC。
- 若结果有竞争力，再复现 FLARE 或 M4GN。

### Phase 2：RealPDE

- 先做 Controlled Cylinder numerical-only 与官方 Transolver checkpoint 对齐。
- 再下载 real subset，运行 real-only 和 finetune。
- 接入 FSI，重点评估 OOD Reynolds number / mass ratio。
- 向官方 leaderboard 提交。

### Phase 3：机器人主实验

- 多 H1/G1 运动轨迹和风况，轨迹级划分。
- 与公开 benchmark 使用相同的 lead-time AUC、物理误差和效率指标。
- 展示从二维刚体 benchmark 到三维关节体的统一模型与输入合同。

## 资源判断

当前 `/essfs10` 可用空间约 944 GB，但使用率已达 96%。EAGLE 解压约 270 GB，RealPDE Controlled Cylinder + FSI 约 278 GB；两者加训练缓存和 checkpoint 后可能超过 600 GB。

建议：

- EAGLE 按几何包分阶段下载和解压；
- RealPDE 先下载 numerical 或 real 单一子集；
- 不同时保留原压缩包、解压副本和重复预处理缓存；
- 所有大文件写入 `/essfs10/daishibo/data/`，Git 只保存 manifest、配置和指标。

## 最终建议

最值得投入的路线不是寻找一个更容易超过的旧 benchmark，而是建立难以质疑的三段证据：

1. **EAGLE**：证明公开动态网格、移动边界、250 步 rollout 的精度和稳定性。
2. **RealPDE Controlled Cylinder/FSI**：证明相对官方 Transolver 和十个 baseline 的优势，并验证 sim-to-real。
3. **H1/G1**：证明同一框架能处理公开 benchmark 没有覆盖的三维多关节移动边界。

如果计算预算只允许一个公开 benchmark，选择 EAGLE；如果目标是提高论文影响力并且能承担额外数据与训练成本，EAGLE 与 RealPDE 两者都做。

## 主要来源

- [EAGLE, ICLR 2023](https://openreview.net/forum?id=mfIX4QpsARJ)
- [EAGLE official code](https://github.com/eagle-dataset/EagleMeshTransformer)
- [FLARE, ICML 2026](https://openreview.net/pdf?id=JLNYVGaR6I)
- [M4GN, TMLR 2025](https://openreview.net/forum?id=R3vDbqWa1v)
- [Generative Latent Neural PDE Solver using Flow Matching](https://arxiv.org/abs/2503.22600)
- [RealPDEBench, ICLR 2026 Oral](https://openreview.net/forum?id=y3oHMcoItR)
- [RealPDEBench official code](https://github.com/AI4Science-WestlakeU/RealPDEBench)
- [SURF, PMLR 2024](https://proceedings.mlr.press/v231/kunzli24a.html)
- [Rigid-body FSI benchmark, NeurIPS 2025 ML4PS](https://ml4physicalsciences.github.io/2025/files/NeurIPS_ML4PS_2025_111.pdf)


# DynamicTransolver 长时程流场预测：文献调研与技术路线

> 公开动态 CFD 基准的专项分析见 [EAGLE 动态 CFD 数据集调研](EAGLE_DATASET_RESEARCH_ZH.md)。
> 论文级公开对比与跑分策略见 [DynamicTransolver 公开 Benchmark 与论文比较策略](PUBLIC_BENCHMARK_STRATEGY_ZH.md)。

## 结论摘要

当前任务可写成带时变边界条件的自回归算子：

\[
\hat q_{t+1}=F_\theta(\hat q_t, g_{t+1}, m_{t\to t+1}, c),
\]

其中 `q=[Ux,Uy,Uz,p]`，`g` 表示机器人几何，`m` 表示移动壁面与关节运动，`c` 表示来流等全局条件。Transolver 可以作为空间算子 `F` 的骨干，但单步精度并不保证长时程稳定。现有文献把失败原因分成三层：

1. **暴露偏差**：训练输入是真值，推理输入是模型预测。
2. **目标错配**：单步损失没有优化多步轨迹。
3. **结构性放大**：局部 Jacobian 的非正规性和跨步不对易可放大微小误差。

对本项目的优先顺序是：

1. 保持 DynamicTransolver 骨干，建立干净 cell-centered 数据基线。
2. 加入 GNS/MP-PDE 风格的输入扰动或 pushforward warm-up。
3. 加入 DCCL 和逐步增长的 rollout horizon。
4. 使用 TBPTT 比较有梯度与 stop-gradient unroll。
5. 最后尝试 latent Jacobian normality/commutativity 正则。
6. GNS 或 MP-PDE 作为图网络对照，而不是立即替换主骨干。

## 引用核验

| 用户给出的题目 | 正确来源与状态 | 核验结果 |
|---|---|---|
| Learning to Simulate Complex Physics with Graph Networks | [ICML 2020, PMLR](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)，arXiv `2002.09405` | 用户给出的 `2601.05848` 实际是 Goal Force，与 GNS 无关 |
| Message Passing Neural PDE Solvers | [arXiv 2202.03376](https://arxiv.org/abs/2202.03376)，ICLR 2022 | 匹配 |
| DCCL | [NeurIPS 2025 ML4PS workshop paper](https://ml4physicalsciences.github.io/2025/files/NeurIPS_ML4PS_2025_158.pdf) | 匹配；6 页 workshop 论文 |
| NOCL | [OpenReview 2yWis3aAvj](https://openreview.net/forum?id=2yWis3aAvj) | 匹配；ICLR 2026 withdrawn submission，不是正式录用论文 |
| Learning with Imperfect Models | [arXiv 2504.01766](https://arxiv.org/abs/2504.01766) | 用户给出的 `2508.13911` 实际是 PhysGM |
| Controlling Transient Amplification | [arXiv 2605.08856](https://arxiv.org/abs/2605.08856) | 匹配；2026 年预印本 |
| Differentiability in Unrolled Training... | [arXiv 2402.12971](https://arxiv.org/abs/2402.12971) | 用户给出的句子是摘要首句，论文题目略有不同 |
| Real-Time Long Horizon Air Quality Forecasting... | [arXiv 2511.22169](https://arxiv.org/abs/2511.22169)，CVPR 2026 | 匹配 |

## 逐篇分析

### 1. Graph Network-based Simulator（GNS）

GNS 将粒子表示为图节点，以邻域边表示局部相互作用，通过 encoder–processor–decoder 和多轮 message passing 预测粒子加速度，再进行时间积分。论文训练时只做单步监督，却能 rollout 数千步；作者指出影响长期表现的关键因素是 message-passing 步数，以及在训练输入中注入随机游走噪声，使模型学习从偏离真实轨迹的状态恢复。

对本项目的意义：

- 支持“单步算子 + 自回归”能够学习复杂动力学。
- 最容易迁移的不是粒子 GNN 本身，而是**输入状态扰动训练**。
- 我们是 Eulerian 固定查询点场，机器人边界在移动，不应直接照搬粒子积分器。
- GNS 是有价值的图网络 baseline，但构图 30,000 点并多轮 message passing 的代价较高。

建议迁移：在归一化后的 `q_t` 上注入与实际 rollout 误差谱相匹配的噪声，并保持 `q_{t+1}` 为真值。噪声应按通道标定，且不能污染固体/无效点。

### 2. Message Passing Neural PDE Solvers（MP-PDE）

MP-PDE 用图消息传递实现通用神经 PDE 时间步进器，并讨论其与有限差分、有限体积和 WENO 的表示关系。与长期稳定最相关的两个设计是：

- **Temporal bundling**：一次预测多个未来时间步，减少自回归调用次数。
- **Pushforward trick**：先用模型无梯度地前推若干步，再对后续步骤计算损失。训练输入因此更接近推理分布，但不需要保存完整长链梯度。

对本项目的意义：

- Pushforward 可直接作用于 Transolver，不依赖 GNN。
- Temporal bundling 可把输出从 `[N,4]` 改为 `[N,K,4]`，但移动边界要求同时提供未来 `K` 步的几何/壁速条件。
- MP-PDE 的局部图传播适合作为 Transolver 的对照，尤其可检验全局 slice attention 是否过度平滑近壁变化。

首个可执行版本应采用 `w=1,2,4` 的 stop-gradient pushforward，而不是立即实现 temporal bundling。

### 3. DCCL：离散—连续课程学习

DCCL 针对 scheduled sampling 在真值与预测之间硬切换造成的连续状态分布跳变。设课程强度 `e(s)` 从 0 线性增加到 1：

\[
x_{\mathrm{in}} = e(s)\,\mathrm{detach}(\hat x)+(1-e(s))x.
\]

论文仍保留随机门：以 `e(s)` 的概率启用混合，否则使用真值。其期望预测权重为 `e(s)^2`。在 64×64 的二维涡量数据上，使用 10 帧历史、训练时 unroll 20 步、500 epochs。相对离散课程，FNO 的完整轨迹 MSE 从 `1.26e-3` 降至 `6.08e-4`，外推段从 `2.23e-3` 降至 `1.22e-3`。

对本项目的意义：

- 是最适合当前 DynamicTransolver 的低风险 drop-in 方法。
- 使用 `detach`，显存接近 teacher forcing，不等同于完整 TBPTT。
- 混合场可能破坏不可压缩性或边界条件；混合后必须重新应用 fluid mask、壁面条件与必要的投影。
- 论文只验证了固定网格二维涡量、UNet/FNO；不能直接声称对三维移动边界有效。

建议采用分段课程：前 20% epochs 纯真值，之后将 `e` 增至 1；同时把 unroll horizon 从 1 增至 4、8、16。

### 4. NOCL：Neural Operator-based Curriculum Learning

NOCL 面向 PINN 的优化失败、谱偏置和参数课程设计。它使用 NTK 指标生成 PDE 参数难度课程，并训练 neural operator 在不同参数阶段之间传递解，用筛选后的 operator 输出初始化 PINN。

对本项目的直接相关性较低：

- 我们是监督式瞬态 surrogate，不是按 PDE 残差训练的 PINN。
- NOCL 的“课程”是 PDE 参数难度，不是自回归输入分布或 rollout horizon。
- 该投稿已撤回，应视为想法来源，不能作为核心方法的权威证据。

可保留的启发是：未来若按 Reynolds 数、运动幅度、cadence 或姿态速度组织数据，可让 operator checkpoint 在课程阶段间传递，而不是每阶段重新训练。

### 5. Learning with Imperfect Models

该文在线性动力系统中比较单步模型、自回归 rollout、直接多步模型，以及“单步模型 + 多步损失”。理论结论不是“多步永远更好”：

- 模型类正确且系统充分观测时，单步模型具有更低的渐近误差。
- 部分可观测或模型类错设时，直接多步预测可降低不可约偏差。
- 单步模型用多步损失训练，是参数量不变的折中方案，在错设场景中可接近直接多步模型。

对本项目很重要，因为当前状态只有 `[Ux,Uy,Uz,p]`，没有显式 `k,omega`、完整压力—速度耦合状态或历史隐变量；从动力系统角度可能是部分可观测的。因此多步损失的收益不仅来自 exposure bias，也可能来自补偿状态错设。

但论文理论针对静态线性预测器，不能直接证明非线性三维 CFD 的结论。我们应实验比较：

- 单步模型 + 单步损失；
- 同一模型 + 4/8/16 步损失；
- 直接输出未来 `K` 帧。

### 6. Controlling Transient Amplification

该文指出，即使每一步的特征值看似稳定，非正规、跨时间不对易的 Jacobian 仍可产生中期瞬态放大：

\[
e_{t+1}\approx J_t e_t,\qquad e_T\approx J_{T-1}\cdots J_0 e_0.
\]

方法在 latent advance map 上加入两个正则：

\[
L_{comm}=E_v\|J_{t+1}J_tv-J_tJ_{t+1}v\|^2,
\]

\[
L_{norm}=E_v\|J_t^TJ_tv-J_tJ_t^Tv\|^2.
\]

用 JVP/VJP 和 Hutchinson probe 估计，不显式构造 Jacobian；推理成本为零。论文报告近似策略带来约 20–30% 训练开销，并在 KdV、二维正压涡度、SST 和 FourCastNet/ERA5 上改善长 rollout。

对本项目的意义：

- 直接解释“30,000 点单步更准但 rollout 更差”的可能结构机制。
- 应作用于 Transolver 的 32 个 physical slice tokens 或 summary latent，而不是 30,000×4 原始状态 Jacobian。
- 这是 2026 年新预印本，尚需复现，优先级低于 DCCL/TBPTT。
- 正则要求定义连续两步可比较的 latent map；当前时变几何条件必须作为外生条件固定后再求状态 Jacobian。

### 7. Differentiability in Unrolled Training

该文系统比较：

- ONE：单步训练；
- NOG：前向多步 unroll，但跨时间停止梯度；
- WIG：完整可微多步 unroll。

核心发现：前向 unroll 本身缓解训练—推理分布偏移；完整长期梯度进一步提高精度。跨多种 PDE、图网络和卷积网络，WIG 总体最好，NOG 通常接近且工程成本较低。论文汇总中，NOG 平均改善约 33%，WIG 相对单步平均改善约 92%；但长 unroll 对学习率和课程非常敏感，必须逐步增加 horizon。

对本项目的意义：

- OpenFOAM 不需要可微，因为当前是纯预测 surrogate；DynamicTransolver 本身可微即可做 WIG/TBPTT。
- NOG 与 DCCL/pushforward 是低显存基线。
- WIG 应采用 4→8→16 的课程，并监测梯度范数，而不是直接 unroll 199 步。
- 论文还显示 correction 模式可能优于纯预测；未来可探索“低成本粗 CFD + 网络校正”，但这不是当前主线的必要条件。

### 8. FAKER-Air：GRPO 与 curriculum rollout

FAKER-Air 使用 Aurora 类骨干，先用多步 temporal accumulation loss 做监督微调，再用 GRPO 和 AQI 分级奖励优化业务指标。GRPO 阶段把 rollout horizon 从 1 步逐步扩展到 4 步，以降低长时程策略优化的方差；论文报告相对 SFT 基线将 false alarm rate 降低 47.3%。

对本项目的直接相关性有限：

- AQI 分类奖励解决非对称业务代价，不是 Navier–Stokes 误差或守恒。
- GRPO 需要定义可比较的轨迹奖励和多样本采样，成本高于监督式多步训练。
- 有价值的部分是“先 SFT，再逐步增加 rollout horizon”的两阶段协议。

只有当我们明确了非可微目标，例如阻力、质量守恒、速度有界、尾流结构或长期稳定奖励后，才值得评估 GRPO；当前不应优先使用强化学习。

## 对 DynamicTransolver 的推荐实现

### 阶段 A：可信单步基线

- 使用 cell-centered 或有界保守采样。
- 预测残差 `Delta q=q_{t+1}-q_t`，输出后重新施加 fluid mask。
- 报告 persistence、单步误差、199 步 rollout 和物理有界性。
- 保持 GeoPT pretrained 与 from-scratch 配对。

### 阶段 B：暴露偏差基线

在同一模型、数据和更新预算下比较：

1. Teacher forcing。
2. GNS-style state noise。
3. MP-PDE pushforward，warm-up `w={1,2,4}`。
4. DCL hard switch。
5. DCCL continuous blend。

这一阶段建议 stop-gradient，先确定输入分布适配是否足够。

### 阶段 C：多步梯度

- rollout horizon 课程：`1 → 4 → 8 → 16`。
- 对照 NOG、完整 WIG 和 TBPTT。
- 每一步都有监督损失，使用 horizon 权重，避免只优化最终帧。
- 记录 wall time、峰值显存、梯度范数、每个 lead time 的误差。

### 阶段 D：结构稳定性

- 在 physical slice latent 上记录随机 JVP amplification。
- 先只做诊断，不加正则。
- 若 rollout 仍存在明显瞬态峰值，再加入 normality 和 commutator penalty。
- 正则每 5–10 个 minibatch 计算一次，控制训练开销。

## 最小实验矩阵

| 实验 | 输入策略 | 梯度跨度 | 目的 |
|---|---|---:|---|
| E0 | teacher forcing | 1 | 当前基线 |
| E1 | state noise | 1 | GNS 式恢复能力 |
| E2 | pushforward | 1，前置无梯度 | MP-PDE 式分布适配 |
| E3 | DCCL | stop-gradient | 连续课程 |
| E4 | self-rollout | 4/8/16 | NOG 基线 |
| E5 | TBPTT | 4/8/16 | 多步梯度 |
| E6 | E5 + latent regularizer | 4/8/16 | 控制瞬态放大 |
| E7 | MP-PDE/GNS | 与 E5 相同 | 架构对照 |

主要评价量必须包含：单步 L2、每个 lead time 的 rollout L2、最终帧、最大瞬态放大、速度/压力分通道误差、质量守恒代理量、推理延迟和显存。模型选择只使用验证轨迹，测试动作和测试机器人不得参与课程设计。

## 最终判断

Transolver 本身能够表示动态时间步算子，但“加入上一帧流场和运动 token”只解决输入表达，不自动解决长期稳定。现有证据最一致地支持三件事：训练时让模型看到自己的误差、逐步增加 unroll horizon、直接约束多步轨迹。Jacobian 正则提供了很有吸引力的后续机制解释，但应建立在干净数据与课程 unroll 基线之上。

因此，当前最合理的论文主线不是“发明一个可含时的 Transolver”，而是：

> 将 GeoPT/Transolver 扩展为带移动边界条件的瞬态算子，并系统研究预训练、连续课程、多步梯度与结构稳定性对机器人动态 CFD 长时程预测的作用。

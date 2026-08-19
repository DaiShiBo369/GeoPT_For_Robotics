# AGENTS.md — GeoPT for Robotics / Dynamic Transolver

> 写给在此工作区工作的 Agent：先读懂本文件，再动代码、跑实验或写报告。
> 项目工作语言为中文；报告、协议、图表标签一律用中文，代码注释可中英混合。

## 项目身份（一句话）

GeoPT For Robotics：把 GeoPT 的几何预训练权重迁移到机器人跑步产生的动态 CFD
（瞬态流动 + 运动边界），核心方法是把 Transolver 扩展为一步状态转移算子
**Dynamic Transolver**，用自回归方式推进长序列。最终目标是发一篇顶会，并在至少
一项任务上达到 SOTA。

## 研究背景与叙事

- GeoPT 论文的核心卖点是：在大量几何数据上做动力学提升的几何预训练，再到复杂
  高保真物理仿真上微调；原始下游主要是车辆等稳态流体仿真数据。
- 导师提出的扩展：跳出原论文的车辆流体数据，改用**机器人跑步数据**。这给流体
  仿真同时加了两道难题：
  1. 从稳态流动变成瞬态变化流动；
  2. 流体仿真边界本身随时间运动。
- 机器人动态 CFD 没有公开数据集。数据生产方式是：找 URDF → 手动调关节得到运动
  序列 → 逐帧 Alpha-Wrap 得到机器人表面 → OpenFOAM 做 CFD。数据生产由**同事**
  负责，不是本 Agent 的职责范围。
- **我的职责是网络设计和实验设计**。Agent 在这条主线之外的工作（尤其是数据生产、
  CFD 门禁）只能引用，不能擅自改动或替同事验收。

## 两条实验逻辑（论文的两条主线）

1. **GeoPT 权重可复用性**：证明 GeoPT 预训练权重可以直接复用到机器人动态 CFD
   上。导师认为机器人场景比原论文的车辆场景更有吸引力，这是场景贡献。
2. **Transolver 的动态化**：证明 Transolver 在架构上稍作扩展即可迁移到瞬态、
   运动边界问题，通过自回归输出长序列。这是方法贡献，所以扩展后的架构命名为
   Dynamic Transolver。

结论边界必须写清楚，当前可支持的结论是「固定 H1 walking 运动下、对未见风况的
泛化」；不能把 teacher-forced 单步训练结果冒充长期自回归结论，也不能把已经查看
过的 Benchmark-A 继续称为严格盲测（最终盲测是封存的 Blind-Test-B）。

## Dynamic Transolver V0 架构

保持 GeoPT/Transolver 空间骨干不变（14→512→256 输入投影 + 8 个 Transolver
block），新增两条逐点通道注入和一个增量输出头：

```text
query_xyz(3) + static_fx(11) -> 原 GeoPT 入口投影 -------┐
previous_state(C)            -> 新增 state_proj  ---------┤
boundary_feat(8)             -> 新增 boundary_proj  ------┤
                                                          v
                                                      GELU
                                                          |
                                               8 x Transolver block
                                                          |
                                                增量输出头 256 -> C
                                                          |
                                   Y_hat(t+1) = Y_t + predicted_delta
```

- 输入合同：`query_xyz [B,N,3]`、`static_fx [B,N,11]`、`previous_state [B,N,C]`
  （层流 C=4，SST 正式数据 C=6）、`boundary_feat [B,N,8]`。
- 新增的 state/boundary 投影和输出头全部**零初始化**，因此初始化时刻模型严格等于
  persistence（直接复制上一帧状态），这是重要的基线对齐设计。
- 实现文件：[models/DynamicTransolver.py](models/DynamicTransolver.py)。
- GeoPT 权重必须用 `load_geopt_backbone` 严格移植（校验 key 集合与 SHA256）；
  缩小架构只能用 truncated loader，并且报告里必须写成「截断派生的 GeoPT 初始化」，
  不能叫严格 GeoPT 移植。

## 数据与实验口径

- 同事产出的数据根：`/essfs10/houyujie/data/robot_urdf_subset/postprocess_hyj/dynamic_CFD_H1_16wind_20260803`。
- 每条 H1 风况轨迹为 200 帧、199 个 transitions、250,000 个固定 Eulerian 点、
  4 个场通道 `[Ux, Uy, Uz, p_kinematic]`；点库带严格嵌套的 30k/70k/120k/250k 子集。
- 16 风况按 trajectory-level 划分为 10 train / 2 validation / 4 test；归一化统计、
  损失尺度和早停**只能**使用 train 轨迹。
- 2–8 m/s 风况的 MSE 尺度相差约 20 倍，正式训练用 train-only 固定逆尺度的
  wind-balanced loss（`L_balanced`），同时记录 raw/persistence 口径。
- 训练单位是 optimizer update，不是 epoch：无放回分层 25-step 窗口，80 个窗口、
  1990 条 transitions 恰好首轮全覆盖；Stage A 预算 3000 updates。
- 验证 horizon 为 25/50/100/199 step；checkpoint 主排序指标是两条验证风况的
  199-step mean relative L2；进入 test 的硬门槛是优于 persistence。
- 四个对比模型：DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、
  SDF-GNS；正式矩阵用 seeds 17/29/43。
- **persistence 的用户口径**：把第一帧状态当作之后每一步的输出，不做任何模型
  推理。注意它与「每步复制上一帧」是两种口径，历史产物里两者都存在，引用时必须
  写清是哪一种。

## 当前状态（截至 2026-08-18）

- Stage A（3000 updates，250k 点，12 个 run）已完成，报告：
  [H1_16WIND_STAGE_A_3000U_RESULTS_20260818_ZH.md](docs/H1_16WIND_STAGE_A_3000U_RESULTS_20260818_ZH.md)。
  最优 best validation 199-step relative L2：scratch `0.8260±0.0037`、GeoPT
  `0.8396`、MGN-kNN `0.8684±0.0537`、SDF-GNS `0.9739±0.0894`。
- 12000-update ablation（raw/balanced × GeoPT/scratch，单 seed 17）后台运行中，
  输出目录 `/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_stage_a_12000_ablation_seed17_v1`。
  **只能只读监控，不能 kill 或改队列**。
- Stage B（AR4 短程自回归微调）、Benchmark-A test rollout、Blind-Test-B 均未启动。
- 统计陷阱：GeoPT 组三种子因确定性初始化 + `dropout=0` + 共享 schedule，逐 update
  完全一致，统计上只有 1 个独立重复；聚合按单点报告，不能写 n=3 的均值±标准差。

## 工作约定（Agent 必须遵守）

- 报告写法参考 [H1_16WIND_RESULTS_REVIEW_20260816_ZH.md](docs/H1_16WIND_RESULTS_REVIEW_20260816_ZH.md)：
  结论先行、只写已落盘结果、明确区分「已完成 / 运行中 / 计划中」。
- 图表用中文标签和 Noto Sans CJK 字体，PNG 与 PDF 成对输出，并登记 manifest。
  用户偏好：**固定线性坐标**、**折线图**；对数坐标和表格图只在用户明确要求时使用。
- 可视化只复用已落盘 CSV/JSON，**不要重跑 checkpoint 或 CFD**。例如 pilot 的
  `stage_a_test_evaluation.json` 已包含模型与 persistence 的逐步 MSE。
- 实验产物在 `/essfs10/daishibo/data/geopt_dynamic_cfd_runs/` 和同事的
  `/essfs10/houyujie/...` 下；本工作区只放代码、协议、报告和图表，不要把大产物
  提交进 git。
- 后台实验监控需要宿主机命令（tmux/ps/nvidia-smi），执行前需提权；只读命令优先。
- 不删除失败的实验或历史图表，用状态标记文件（如 `RUN_SUPERSEDED.md`）记录原因。
- 命名坑：`dynamic_geopt` / `dynamic_scratch` 是**初始化标签**，不是模型名；
  launch 脚本必须映射为 `--model dynamic_transolver` 加对应
  `--initialization geopt_pretrained / from_scratch`。历史上曾因直接当 model 名
  传入导致队列无限失败。
- 显存参考：DynamicTransolver 约 26.7 GiB，MGN-kNN/SDF-GNS 约 65.4 GiB（250k 点）。
- Python 环境：训练与渲染用
  `/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python`；代码合同测试用
  `/Node10_nvme/iat2/miniconda3/envs/py311/bin/python`。

## 关键路径速查

- 模型：[models/DynamicTransolver.py](models/DynamicTransolver.py)、
  [models/Transolver.py](models/Transolver.py)
- 训练：[scripts/train_dynamic_cfd_v0_stage_a.py](scripts/train_dynamic_cfd_v0_stage_a.py)
- 数据合同：[data_provider/dynamic_cfd.py](data_provider/dynamic_cfd.py)
- 图基线：[dynamic_cfd/graph_baselines.py](dynamic_cfd/graph_baselines.py)
- 协议：
  [H1_G1_DYNAMIC_CFD_COLLABORATION_PLAN_ZH.md](docs/H1_G1_DYNAMIC_CFD_COLLABORATION_PLAN_ZH.md)、
  [H1_16WIND_FORMAL_EXPERIMENT_PLAN_ZH.md](docs/H1_16WIND_FORMAL_EXPERIMENT_PLAN_ZH.md)、
  [H1_16WIND_FULL_TRAINING_MULTISTAGE_PROTOCOL_ZH.md](docs/H1_16WIND_FULL_TRAINING_MULTISTAGE_PROTOCOL_ZH.md)
- 最新结果与图：[docs/H1_16WIND_STAGE_A_3000U_RESULTS_20260818_ZH.md](docs/H1_16WIND_STAGE_A_3000U_RESULTS_20260818_ZH.md)、
  [docs/figures/h1_16wind_stage_a_3000update_20260818/](docs/figures/h1_16wind_stage_a_3000update_20260818/)
- Git：分支 `experiment/h1-16wind-production`；fork 远端 `daishibo`（GeoPT_For_Robotics），
  upstream 远端 `origin`（IPC-GeoPT）。

## 论文目标与下一步

达到 SOTA 的路径：先在 H1 16-wind benchmark 上跑过四个模型的完整比较并跨过
persistence 门槛，再用 Stage B AR4 微调压制长期自回归漂移，最后在封存的
Blind-Test-B 上执行一次性、不可回看的泛化评估。

当前优先级：等 12000-update ablation 完成并对比 raw vs balanced 与 GeoPT vs
scratch；随后启动 Stage B；Benchmark-A test rollout 通过后再准备 Blind-Test-B。

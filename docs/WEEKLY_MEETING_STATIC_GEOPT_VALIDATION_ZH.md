# GeoPT for Robotics：静态 H1 风场验证周报

**日期：** 2026-07-22  
**协作主题：** 固定机器人几何下的风况泛化  
**CFD：** OpenFOAM v2412，`simpleFoam` + `kOmegaSST`  
**代理模型：** 8-layer Transolver（GeoPT 预训练 / 随机初始化）  
**状态：** GeoPT 预训练实验与随机初始化对照均已完成

## 1. 本周结论摘要

本周的新增结果是：

1. 修正 H1 正面迎风方向并重新计算全部 16 个稳态 CFD 工况；
2. 建立 10/2/4 的训练、验证、测试划分，测试风速和偏航角在训练中均未出现；
3. 将 GeoPT 预训练 Transolver 迁移到机器人四通道体流场 `[Ux, Uy, Uz, p]`；
4. 在四个未见风况上得到约 17%--20% 的速度相对 L2；
5. 生成 OpenFOAM、GeoPT、二维误差图和三维误差图；
6. 完成同架构随机初始化实验，定量分离预训练权重和网络结构的作用；
7. 完成 H1 跑步周期剩余 4 个姿态 CFD，当前 H1 为 10/10 姿态完成。

当前结果支持的结论是：**GeoPT 微调模型可以在固定 H1 几何上预测未见风速和偏航角的主要速度场，并显著缩短推理时间；相对于同架构随机初始化，预训练使测试四通道综合误差降低 7.05%。** 该收益主要来自验证误差和压力误差，速度指标并非全面领先。

## 2. 上周基础与本周新增

| 阶段 | 工作 | 状态 | 在本周汇报中的定位 |
|---|---|---|---|
| 上周 | 使用 Alpha Wrap 得到闭合 H1 外表面 | 已完成 | 几何前置条件 |
| 上周 | 生成约 503 万单元且 `Mesh OK` 的体网格 | 已完成 | CFD 网格基础 |
| 本周 | 修正迎风方向并重算 16 个 CFD 工况 | 已完成 | 主要成果 |
| 本周 | 导出固定姿态风况数据集 | 已完成 | 主要成果 |
| 本周 | GeoPT 预训练初始化微调与隔离测试 | 已完成 | 主要成果 |
| 本周 | 二维、三维 error map | 已完成 | 主要成果 |
| 本周 | 同架构 Transolver 随机初始化对照 | 已完成 | 主要成果 |
| 本周 | H1 十姿态历史标准 CFD | 10/10 已完成 | 跨姿态研究的数据基础 |

## 3. 研究问题

本阶段只回答固定几何上的风况泛化问题：

> 在 H1 姿态和网格不变时，GeoPT 预训练骨干经过少量 CFD 风况微调后，能否预测未见风速与偏航角下的三维速度和压力？

本阶段不验证跨姿态、跨机器人或瞬态尾流泛化。

## 4. CFD 参考数据

### 4.1 几何和网格

| 指标 | 数值 |
|---|---:|
| Alpha Wrap 参数 | alpha 1 mm，offset 0.25 mm |
| 主体三角面 | 2,801,628 |
| 主体表面积 | 2.0941 m² |
| 主体高度 | 约 1.905 m |
| OpenFOAM 单元数 | 5,027,231 |
| 网格检查 | `Mesh OK` |

原始 Alpha Wrap 结果包含一个机器人主体和两个毫米级闭合碎片。两个碎片合计面积占比约 `6.886e-6`，生产计算只保留最大闭合主体。

### 4.2 正确风向

H1 身体前向定义为 `+X`，偏航角表示风的来源方向，因此 OpenFOAM 速度为：

```text
U = (-speed*cos(yaw), -speed*sin(yaw), 0)
```

零偏航时速度为 `(-speed, 0, 0)`，流体从机器人正面向背面运动。尾流采样区沿实际速度方向布置。

### 4.3 风况和收敛

- 开发风况：速度 `{2, 4, 6, 8}` m/s，偏航角 `{-20, 0, 20}` 度；
- 测试风况：`(3,-10)`、`(3,+10)`、`(7,-10)`、`(7,+10)`；
- 16/16 工况通过连续性误差、残差稳定性和最近 100 步力波动联合判据；
- 每个工况导出 120,000 个体场点和 120,000 个表面点。

这些结果在本文中称为**稳态 RANS 参考标签**，不称为实验真值或高保真真值。

## 5. GeoPT 迁移实验

### 5.1 模型与数据

- 骨干：8-layer Transolver；
- 输入：三维坐标、几何特征、来流方向和归一化速度，共 11 维；
- 输出：`[Ux, Uy, Uz, p_Pa]`；
- GeoPT checkpoint：加载 165/169 个兼容张量；
- 四通道任务输出层重新初始化；
- 训练集：10 个 CFD 工况；
- 验证集：2 个 CFD 工况；
- 测试集：4 个完全隔离工况；
- 归一化统计只使用训练集。

### 5.2 训练结果

| 配置 | 数值 |
|---|---:|
| 最大 epochs | 400 |
| 早停耐心 | 60 |
| 实际完成 | 363 epochs |
| 最佳 checkpoint | 第 303 epoch |
| 最佳验证相对 L2 | 0.259717 |
| seed | 17 |

## 6. 隔离测试结果

| 测试工况 | 速度相对 L2 | 速度模 MAE | 压力 RMSE | 推理时间 | OpenFOAM 时间 | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 3 m/s，-10° | 0.199341 | 0.392125 m/s | 0.655539 Pa | 0.335 s | 1305 s | 3895x |
| 3 m/s，+10° | 0.177551 | 0.306256 m/s | 0.666127 Pa | 0.269 s | 1575 s | 5851x |
| 7 m/s，-10° | 0.173526 | 0.453666 m/s | 3.175154 Pa | 0.270 s | 1323 s | 4908x |
| 7 m/s，+10° | 0.174245 | 0.426908 m/s | 3.178610 Pa | 0.270 s | 1238 s | 4589x |

四通道测试平均相对 L2 为 `0.260869`。速度场相对 L2 为 17.35%--19.93%；高速工况的压力绝对误差明显高于低速工况。

当前加速比只比较记录到的 OpenFOAM 求解时间与神经网络前向时间，不包含 CFD 网格生成，也不代表端到端部署吞吐量。

## 7. 可视化与误差位置

### 7.1 速度场对比：7 m/s，+10°

![OpenFOAM and GeoPT speed](../../../data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/figures/volume/pretrained/seed_17/u7_yaw_p10_speed.png)

### 7.2 压力场对比：7 m/s，+10°

![OpenFOAM and GeoPT pressure](../../../data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/figures/volume/pretrained/seed_17/u7_yaw_p10_pressure.png)

### 7.3 二维误差图：7 m/s，-10°

左图为速度向量误差 `||U_GeoPT-U_CFD||2`，右图为有符号压力误差 `p_GeoPT-p_CFD`。

![2D error map](../../../data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/figures/volume/pretrained/seed_17/u7_yaw_m10_error_map.png)

### 7.4 三维误差图：7 m/s，-10°

灰色点表示 H1 表面。较大误差主要分布在近壁、四肢附近分离区和尾流区域。

![3D error map](../../../data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/figures/volume/pretrained/seed_17/u7_yaw_m10_error_map_3d.png)

## 8. GeoPT 预训练与 From-Scratch 对照

为隔离预训练权重的作用，对照实验固定：

- 完全相同的 Transolver 架构；
- 完全相同的 10/2/4 数据划分；
- `seed=17`；
- 400 epochs 上限和 60 epochs 早停；
- 相同优化器、学习率、采样点和评估代码；
- 唯一变量为是否加载 GeoPT checkpoint。

| 初始化 | 最佳 epoch | 验证相对 L2 | 测试平均相对 L2 | 速度相对 L2均值 | 结论 |
|---|---:|---:|---:|---:|---|
| GeoPT 预训练 | 303 | 0.259717 | 0.260869 | 0.181166 | 已完成 |
| 随机初始化 | 384 | 0.285250 | 0.280656 | 0.182902 | 已完成 |

相对于随机初始化，GeoPT 预训练使验证相对 L2 降低 8.95%，测试四通道综合相对 L2 降低 7.05%，平均速度相对 L2 降低 0.95%，平均压力 RMSE 降低 7.23%。两者推理时间相同，均约为 0.286 秒。

| 初始化 | 平均速度模 MAE | 平均压力 RMSE | 平均推理时间 |
|---|---:|---:|---:|
| GeoPT 预训练 | 0.394739 m/s | 1.918858 Pa | 0.285904 s |
| 随机初始化 | 0.307526 m/s | 2.068425 Pa | 0.285654 s |

当前单 seed 结果说明预训练存在有限的综合收益，尚不足以证明它在所有速度指标上稳定优于从头训练。

### 8.1 收敛速度

训练过程完整保存了每个 epoch 的训练 MSE 和验证相对 L2。下表使用相同验证集，统计验证误差首次不高于固定阈值时的 epoch：

| 验证相对 L2 阈值 | GeoPT 预训练 | 随机初始化 | 预训练减少的 epoch |
|---:|---:|---:|---:|
| 0.50 | 55 | 102 | 47 |
| 0.40 | 120 | 202 | 82 |
| 0.35 | 157 | 247 | 90 |
| 0.30 | 204 | 303 | 99 |

GeoPT 原论文报告最高约 2 倍的收敛加速。采用相同的 epoch-to-target 口径，以 scratch 的最佳验证误差 `0.285250` 为共同目标，预训练在第 220 epoch 首次达到，scratch 在第 384 epoch 达到，对应 **1.75 倍收敛速度**，或所需 epoch 减少 42.71%。在共同的前 363 epochs 内，验证相对 L2 的逐 epoch 均值为 `0.392920`（预训练）和 `0.454166`（scratch）。这说明预训练的优势不仅体现在最终 loss，也体现在整个优化过程中的更快下降。

![GeoPT pretrained and from-scratch convergence](../../../data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/figures/convergence/seed_17/volume_loss_convergence.png)

图中浅色线为逐 epoch 原始值，深色线为 10-epoch 移动平均；最佳 checkpoint 仍按原始验证 loss 选择。当前结论基于单个 `seed=17`，因此可描述为本次实验中的收敛加速，尚不能声称具有统计显著性。

## 9. 当前解释与限制

### 可以支持的结论

1. 正确风向的静态 H1 CFD、数据导出、训练和绘图链路已经完整运行；
2. GeoPT 微调模型能恢复未见风况下的主要速度分布；
3. 误差具有明确空间结构，主要集中在近壁、分离和尾流区域；
4. 神经网络前向时间比逐工况 OpenFOAM 求解短三个数量级以上。

### 尚不能支持的结论

1. 单 seed 的 7.05% 综合改善不能代表统计显著性；
2. 预训练并未在速度模长 MAE 上优于 scratch；
3. 固定姿态结果不能代表跨姿态或跨机器人泛化；


## 11. 产物位置

- 正确风向运行目录：`/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2`
- GeoPT 指标：`metrics/volume/pretrained/seed_17.json`
- GeoPT checkpoint：`models/volume/pretrained/seed_17/best.pt`
- 图表：`figures/volume/pretrained/seed_17`
- Scratch branch：`experiment/transolver-scratch`
- Scratch 启动脚本：`scripts/run_transolver_scratch.sh`
- Scratch 指标：`metrics/volume/scratch/seed_17.json`
- Scratch 图表：`figures/volume/scratch/seed_17`
- 逐 epoch loss：`metrics/convergence/seed_17/volume_epoch_losses.csv`
- 收敛速度摘要：`metrics/convergence/seed_17/volume_convergence_summary.json`
- 收敛图：`figures/convergence/seed_17/volume_loss_convergence.png`（同时提供 PDF）
- H1 十姿态审计：`/essfs10/daishibo/data/humanoid_pose_cfd_runs/20260722_historical_standard_audit_v1/HISTORICAL_STANDARD_REPORT.md`

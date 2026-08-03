# Dynamic GeoPT for Robotics：V0 架构与 H1/G1 动态 CFD 协作计划

> 版本：V3
> 日期：2026-08-03
> 状态：V0 模型、数据与训练代码已通过合成验收；真实动态 CFD 生产与正式实验尚未完成

## 1. 先理解 V0 在做什么

静态 GeoPT 学习：

```text
机器人几何 + 来流条件 -> 同一工况下的稳态流场
```

Dynamic Transolver V0 学习 one-step state-transition operator（一步状态转移算子）：

```text
t 时刻流场 + t→t+1 的机器人边界运动 -> t+1 时刻流场
```

写成状态方程：

```text
F_theta(Y_t, G_t, G_t+1, V_wall, delta_t) -> Y_t+1
```

- `Y_t`：当前完整空间流场；
- `G_t/G_t+1`：当前和下一帧机器人几何；
- `V_wall`：机器人运动产生的壁面速度；
- `delta_t`：两帧间隔。

机器人动作由外部轨迹给定，流体力不反向改变动作。这是 prescribed
moving-boundary CFD（预设运动边界 CFD），不是 two-way FSI（双向流固耦合）。

## 2. 流场是什么形状，如何进入模型

OpenFOAM 每帧会重新网格化，单元数量和顺序不同。导出器必须把每帧插值到同一个
Eulerian point bank（欧拉固定空间点库），不能把两个 OpenFOAM 数组的相同下标
误当成相同空间位置。

完整轨迹保存在磁盘上：

```text
state_raw [T,N,C]
```

- `T`：时间帧数；
- `N`：固定空间点数；
- `C=4`：层流试产 `[Ux,Uy,Uz,p]`；
- `C=6`：正式 SST `[Ux,Uy,Uz,p_kinematic,k,omega]`。

模型一次只推进一步，所以一次调用没有时间维 `T`：

```python
next_state = model(
    query_xyz,       # [B,N,3]  固定查询点坐标
    static_fx,       # [B,N,11] 下一帧几何与来流
    previous_state,  # [B,N,C]  上一帧空间流场
    boundary_feat,   # [B,N,8]  t→t+1 局部边界运动
)
```

`B` 是 batch（批次）中的状态转移数量。训练器反复调用同一个一步算子，形成
autoregressive rollout（自回归滚动预测）：

```text
Y_t -> Y_t+1 -> Y_t+2 -> ...
```

### 2.1 十一维静态特征

```text
normalized_xyz(3)          归一化空间坐标
sdf_next(1)                下一帧有符号距离场
nearest_normal_next(3)     下一帧最近机器人表面外法向
inflow_direction(3)        来流单位方向
normalized_speed(1)        归一化来流速度
```

为保持 GeoPT checkpoint 的原始输入合同，`normalized_speed=|U_inf|/(8 m/s)`。

约定 `SDF>0` 为机器人外部流体，`SDF<0` 为机器人内部，法向指向流体。

### 2.2 八维运动边界特征

```text
sdf_current(1)             当前帧有符号距离
sdf_next-sdf_current(1)    局部边界变化
wall_velocity(3)           最近壁面的世界坐标速度
fluid_mask_current(1)      当前帧是否为流体
fluid_mask_next(1)         下一帧是否为流体
normalized_dt(1)           无量纲时间间隔
```

## 3. V0 对 Transolver 改了什么

V0 概念上接收 `14+C+8` 个逐点通道，但保留 GeoPT checkpoint（权重快照）的
14 维入口：

```text
query_xyz(3) + static_fx(11) -> 原 GeoPT Linear(14,512) --┐
previous_state(C)             -> 新 state_proj(C,512) ----┤
boundary_feat(8)              -> 新 boundary_proj(8,512) -┤
                                                          v
                                                        GELU
                                                          |
                                                      512 -> 256
                                                          |
                                              8 × Transolver block
                                                          |
                                             新增量输出头 256 -> C
                                                          |
                                      Y_hat(t+1)=Y_t+predicted_delta
```

这是 pointwise channel injection（逐空间点通道注入），不是增加 token（令牌）。
保持不变的是 14→512→256 输入投影和八层 spatial backbone（空间骨干）；动态投影
和增量输出头是新增模块。新增模块零初始化，因此初始模型严格等于 persistence
baseline（持久性基线，即直接复制上一帧）。

每个 Transolver block 将 `[B,N,256]` 软聚合为 slice tokens（物理切片令牌）：

```text
[B,N,256] -> [B,8,32,32] -> self-attention（自注意力） -> [B,N,256]
```

8 表示注意力头，32 表示每个头的物理切片数，最后 32 是每个切片维度。这些 slice
token 每层、每次 forward 都重新生成，不跨帧保存；现有 `placeholder` 只是共享偏置，
也不是 summary token（汇总令牌）。

V0 暂不加入 summary token，因为完整流场分布在 N 个空间点上，单个令牌容易压掉
近壁梯度、尾流和涡结构。V0 先验证完整 `Y_t` 是否足以构成 Markov state（马尔可夫
状态）。若运动条件不足，再做 V1 link/motion tokens（连杆/运动令牌）；若跨帧记忆
不足，再做 V2 persistent latent tokens（持久隐状态令牌）。

## 4. CFD 数据生产

本轮只改变步态，固定：

```text
U_inf = (1.3009608,0,0) m/s
nu    = 1.5e-5 m2/s
rho   = 1.225 kg/m3
参考系 = root-fixed treadmill（根节点固定跑步机参考系）
地面   = 无地面自由来流
```

cadence scale（步频倍率）`c` 改变动作快慢，周期 `P=P0/c`；amplitude scale
（幅度倍率）`a` 按 `q_new=q_ref+a(q_nominal-q_ref)` 缩放关节幅度。相位平移不能
冒充独立轨迹。

### 4.1 三条层流试产

| 轨迹 | 机器人 | 步频 | 幅度 | 用途 |
|---|---|---:|---:|---|
| `pilot_h1_nominal` | H1 | 1.00 | 1.00 | 0.1 s 数据链诊断 |
| `pilot_h1_fast` | H1 | 1.20 | 1.15 | 0.1 s 数据链诊断 |
| `pilot_g1_nominal` | G1 | 1.00 | 1.00 | 0.1 s 数据链诊断 |

三条 pilot 永久标记 `diagnostic_only=true`、`training_eligible=false`。

### 4.2 十二条正式 SST 轨迹

H1/G1 每台机器人 6 条，完整轨迹级划分为 4/1/1：

| 划分 | 每台机器人 `(cadence_scale, amplitude_scale)` |
|---|---|
| 训练 | `(0.85,0.90)`、`(0.85,1.10)`、`(1.00,0.90)`、`(1.00,1.10)` |
| 验证 | `(1.10,1.00)` |
| 测试 | `(1.20,1.15)` |

总划分为 8 train / 2 validation / 2 test。同一轨迹的帧和窗口不得跨集合。
每条正式轨迹从已收敛静止 SST 场开始，先执行占周期 10% 的 quintic ramp（五次
平滑渐启动），ramp 不进入训练，随后完整保留一个步态周期。

### 4.3 CFD 门禁

- 每姿态使用真实 whole-body Alpha-Wrap（全身 Alpha-Wrap）和单流体区域网格；
- 至少 10 层近壁层，增长率≤1.2，`y+ p95≤2`、最大值≤5；
- 静止初始化不少于 `3L_ref/U_inf`，最后一个对流时间阻力漂移<1%；
- 内部时间步 0.1 ms，并以 0.05 ms 做 H1/G1 nominal/fast 敏感性检查；
- 2 ms 姿态间隔必须与顺序 1 ms 同目标结果比较：速度相对 L2≤2%、压力 RMSE
  ≤`0.02U_inf²`、力和力矩误差≤5%，否则 12 条轨迹全部回退到 1 ms；
- 4--5 ms 禁止用于正式数据；
- topology（拓扑）、remap（重映射）、GCL（几何守恒律）、连续性、Courant、
  力/力矩、有限值和 provenance hash（来源哈希）任一失败，区间不得继续传播。

只有 12/12 全部通过后，manifest 才能标记 `training_eligible=true`。

## 5. HDF5 导出合同

每台机器人建立一套 250,000 点固定分层点库，覆盖运动扫掠区、近壁区、尾流区和
远场，并保存严格嵌套的 `30k/70k/120k/250k` 子集。

```text
points_world_m       [N,3]
query_xyz_normalized [N,3]
times                [T]
state_raw            [T,N,6]
valid_mask           [T,N]
fluid_mask           [T,N]
sdf                  [T,N]
nearest_normal       [T,N,3]
wall_velocity        [T-1,N,3]
boundary_feat        [T-1,N,8]
static_fx            [T,N,11]
loss_weight          [N]
link_transform       [T,J,4,4]
link_velocity        [T-1,J,6]
```

`state_raw`、`points_world_m` 和 link 运动保留物理单位；`sdf` 使用归一化几何
坐标尺度，`wall_velocity` 使用世界坐标分量并除以 `U_inf`，`static_fx` 与
`boundary_feat` 是可直接输入模型的无量纲特征。模型状态执行 `U/U_inf`、`(p-p_farfield)/U_inf²`、
`log(max(k/U_inf²,1e-12))` 和 `log(max(omega*L_ref/U_inf,1e-12))`，其中共享
`L_ref=1.0 m`；均值和标准差只能由 8 条训练轨迹计算。

共同流体点学习状态增量；新暴露流体点将上一状态置零并预测绝对标准化状态；下一
帧进入固体的点不计算体场 loss（损失）。

## 6. 已实现的软件与验收边界

当前工作区已实现：

- V0 四输入模型、严格 165/169 GeoPT backbone 加载和模型工厂注册；
- HDF5 schema/语义、真实文件 SHA256、轨迹泄漏和训练资格检查；
- 仅训练轨迹归一化、嵌套点集、一步 Dataset 和 mask 规则；
- teacher forcing（教师强制）一步训练、逐 epoch JSON/CSV；
- 按验证 rollout 选择 checkpoint、完整测试周期 rollout、persistence baseline、
  分通道和逐时间步误差；
- production contract validator（生产合同校验器），强制 12 条轨迹、8/2/2、每台
  机器人 4/1/1、CFD gate、250k 固定点库和哈希；
- 合成 HDF5 的 `Dataset -> forward -> backward -> checkpoint -> rollout` 测试。

尚未实现或尚无结果：

- OpenFOAM 不同网格到固定点库的正式 exporter（导出器）；
- 三条新 pilot 和十二条正式 SST CFD；
- 真实 CFD 上的 100 步/完整周期结果、收敛图和三维 error map（误差图）；
- V1/V2 token 架构。

因此当前只能表述为“V0 软件接口与预训练迁移已验证”，不能表述为“动态 CFD 预测
精度已验证”。正式结论仅限固定来流下、H1/G1 已知机器人族内未见步态参数泛化；
不支持未见风速、风向、新机器人、跨机器人或双向 FSI 结论。

# Dynamic Transolver：奔跑机器人瞬态 CFD 基座修改设计

> 日期：2026-08-02  
> 状态：设计稿，尚未实施  
> 目标：在完整保留 GeoPT 空间预训练价值的前提下，把 Transolver 从稳态场映射扩展为已知机器人运动边界下的瞬态 CFD 状态推进器。

## 1. 设计结论

修改分为三个可以独立验收的版本：

1. **V0：动态状态输入。** 保留原 Physics-Attention，在 14 维 GeoPT 输入投影旁增加上一帧流场和局部运动边界投影，预测下一帧状态增量。
2. **V1：运动 token 条件化。** 在 Physics-Attention 的 slice 空间加入 global gait token、机器人 link tokens 和可选 surface patch tokens。
3. **V2：持续时间状态。** 加入多个 persistent latent tokens，在连续 rollout 中显式传递压缩流场状态。

不直接从 V2 开始。V0 必须先回答最核心问题：

> 当模型得到完整当前流场、下一帧几何和局部壁面速度后，GeoPT 初始化是否比同架构随机初始化学得更快、更准？

如果 V0 已能稳定完成长滚动，则 persistent latent 不是必需组件；如果 V0/V1 出现明显记忆不足或反复编码瓶颈，再进入 V2。

## 2. 问题定义

机器人运动轨迹由外部给定，气动力不反向改变机器人动作。因此本项目属于：

```text
prescribed moving-boundary transient CFD
```

而不是完整双向 FSI。目标状态转移写为：

```text
F_theta(Y_t, G_t, G_t+1, V_wall,t, C_t, Delta_t) -> Y_t+1
```

其中：

- `Y_t`：当前流体状态；
- `G_t/G_t+1`：当前和下一帧机器人几何；
- `V_wall,t`：局部移动壁面速度；
- `C_t`：来流、步态、机器人 link 运动等条件；
- `Delta_t`：状态推进时间间隔。

若 CFD 使用 `kOmegaSST` URANS，推荐状态为：

```text
Y_t = [Ux, Uy, Uz, centered_p, log_k, log_omega]
```

只使用 `[U,p]` 不是完整的 URANS Markov 状态，因为 `k` 和 `omega` 也参与下一步湍流闭合计算。对 `k/omega` 使用对数空间，可保证还原后的正值性。

## 3. 当前 Transolver 实现

当前 [Transolver.py](/essfs10/daishibo/code/GeoPT/models/Transolver.py:95) 的数据流为：

```text
query_xyz(3) + fx(11)
        |
        v
preprocess: 14 -> 512 -> 256
        |
placeholder: 所有点共享的 256 维可学习偏置
        |
8 x Transolver blocks
        |
第八层 ln_3 + mlp2
        |
任务输出
```

`placeholder` 不是 summary token：它对所有 batch、所有空间点都相同，不读取关节状态，也不跨帧变化。

每个 [Physics-Attention](/essfs10/daishibo/code/GeoPT/layers/Physics_Attention.py:32) block 执行：

```text
point features [B,N,256]
        |
        v
point-to-slice
        |
slice tokens [B,H=8,G=32,D=32]
        |
slice self-attention
        |
deslice
        |
point features [B,N,256]
```

slice tokens 每次 forward、每个 block 都重新计算。当前 `return_feature=True` 返回的是 self-attention 前的 slice token，并不是已经定义好身份和更新规则的跨帧时间状态。

## 4. 当前静态输入合同

静态体场 `fx` 为 11 维：

```text
[
  normalized_xyz(3),
  scaled_unsigned_surface_distance(1),
  nearest_surface_normal(3),
  inflow_direction(3),
  speed / 8(1),
]
```

模型还会单独传入 `query_xyz(3)`，因此 `preprocess` 的真实入口是：

```text
query_xyz(3) + fx(11) = 14 dimensions
```

坐标出现两次是 GeoPT 官方 checkpoint 已经学习的输入合同，不在动态改造中顺手去重。

静态实验没有把 OpenFOAM 流场作为输入。CFD 真值只作为标签：

```text
input : [query_xyz, geometry descriptors, freestream]
target: [Ux, Uy, Uz, p_Pa]
```

动态实验的本质变化，是第一次把 `Y_t` 从监督标签的一部分变成输入状态。

## 5. GeoPT checkpoint 合同

官方 `GeoPT_8layers.pt`：

| 项目 | 数值 |
|---|---:|
| SHA256 | `c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2` |
| 张量数 | 169 |
| 参数元素数 | 3,865,673 |
| `preprocess` 首层 | `(512, 14)` |
| 原预训练输出头 | `(9, 256)` |

当前静态微调排除以下四个任务头张量：

```text
blocks.7.ln_3.weight
blocks.7.ln_3.bias
blocks.7.mlp2.weight
blocks.7.mlp2.bias
```

其余 165 个张量、3,862,848 个参数元素可以原样加载，占 checkpoint 参数元素的 99.9269%。

动态模型应保留以下 key 和 shape：

```text
placeholder
preprocess.*
blocks.0.* ... blocks.7.*
```

八个 block 均输出 256 维隐藏态，即 `last_layer=False`；动态任务使用新的：

```text
output_norm
output_proj
```

原 9 通道预训练头禁止加载。

## 6. 14 维能否增加

14 维不是 Transolver 的限制，只是现有 checkpoint 的入口形状。可以把首层直接扩为：

```text
Linear(14 + D_dynamic, 512)
```

并迁移权重：

```python
new_weight[:, :14] = geopt_weight
new_weight[:, 14:] = 0
new_bias = geopt_bias
```

这样初始函数不变，新列随后能够学习。但该方案改变了 checkpoint key 的 shape，需要定制权重移植，且不利于独立消融状态与边界信息。

### 6.1 推荐：分块扩展输入投影

保留原 `(512,14)` 权重，增加独立投影，并在第一个 GELU 前相加：

```python
base14 = torch.cat([query_xyz, static_fx], dim=-1)

z = base_linear(base14)                 # 原 GeoPT: 14 -> 512
z = z + state_proj(previous_state)      # 新增: 6 -> 512
z = z + boundary_proj(boundary_feat)    # 新增: Db -> 512

h = post_linear(gelu(z))                # 原 GeoPT: 512 -> 256
h = h + placeholder
```

数学上等价于扩展首层矩阵：

```text
[W_base, W_state, W_boundary] [base14, state, boundary]
```

但它有以下优势：

- 165 个 GeoPT backbone 张量保持原 key、原 shape；
- `state_proj` 与 `boundary_proj` 可以零初始化；
- 可独立做“无上一场”和“无运动边界”消融；
- 动态信息与几何信息在第一个非线性激活前交互；
- checkpoint 加载和审计更清楚。

## 7. 新 channels 与新 tokens 的区别

| 信息 | 表示 | 注入位置 |
|---|---|---|
| 上一帧 `U,p,k,omega` | 每点 channels | 输入投影 `state_proj` |
| 当前/下一 SDF、mask、壁面速度 | 每点 channels | 输入投影 `boundary_proj` |
| 全局步态、根节点运动、`dt` | global token | slice-space cross-attention |
| 每个刚体 link 的运动 | link tokens | slice-space cross-attention |
| 表面 patch 的局部运动 | surface tokens，可选 | slice-space cross-attention |
| 跨时间压缩流场状态 | persistent latent tokens | temporal cross-attention/update |

上一帧流场不是一个 summary token。它是分布在整个空间上的状态，必须保持逐点结构或编码成多个 latent slots。

## 8. 建议张量接口

```python
def forward(
    query_xyz,       # [B,N,3]
    static_fx,       # [B,N,11]
    previous_state,  # [B,N,6]
    boundary_feat,   # [B,N,Db]
    motion_tokens,   # [B,J,Dm] or None
    latent_state,    # [B,L,256] or None
    motion_mask=None,
):
    ...
    return prediction, next_latent
```

### 8.1 `static_fx`

继续描述下一帧查询几何：

```text
[
  normalized_xyz(3),
  sdf_next(1),
  normal_next(3),
  inflow_direction(3),
  normalized_speed(1),
]
```

这里的 `sdf_next` 在首版中可保持现有兼容字段；新动态 adapter 中应使用真正定义清楚的 current/next signed distance 或 occupancy。

### 8.2 `previous_state`

```text
[
  Ux_t, Uy_t, Uz_t,
  centered_p_t,
  log_k_t,
  log_omega_t,
]
```

压力必须固定 gauge，例如减去每帧远场参考压力或训练域均值。

### 8.3 `boundary_feat`

最小建议：

```text
[
  sdf_current,
  sdf_next - sdf_current,
  nearest_wall_velocity_x,
  nearest_wall_velocity_y,
  nearest_wall_velocity_z,
  fluid_mask_current,
  fluid_mask_next,
  delta_t,
]
```

若使用 ALE/dynamic mesh，还需加入：

```text
mesh_velocity(3)
```

并在进入模型前把 `Y_t` transport/interpolate 到 `query_xyz_t+1`。不能把不同网格中相同数组下标错误地视为同一个物理位置。

### 8.4 `motion_tokens`

每个机器人刚体 link 一个 token。数值特征建议为：

```text
[
  link_center_next(3),
  rotation_6d_next(6),
  linear_velocity(3),
  angular_velocity(3),
]
```

再加入学习得到的：

```text
semantic_link_embedding
parent_link_embedding
robot_family_embedding
```

使用每个 link 的世界坐标 `SE(3)` 状态，比直接输入 H1/G1 不同长度和顺序的关节数组更适合跨机器人泛化。

global gait token 可包含：

```text
[
  sin(gait_phase), cos(gait_phase),
  root_linear_velocity(3),
  root_angular_velocity(3),
  delta_t,
  Reynolds_or_scale,
]
```

## 9. V0：最小动态状态推进器

V0 不增加任何持续 token，只扩展点级状态和输出：

```text
base14 -------------------> base projection -----┐
previous_state -----------> state projection ----┤
boundary features --------> boundary projection -┤
                                                v
                                             GELU
                                                |
                                                v
                                      8 legacy Transolver blocks
                                                |
                                                v
                                      6-channel residual head
                                                |
                                                v
                        transported Y_t + delta -> Y_t+1
```

推荐模型类放在新文件：

```text
models/DynamicTransolver.py
```

不要修改静态 `Model` 的默认行为。

### 9.1 residual update

固定 Eulerian 查询点下：

```python
common_fluid = fluid_mask_current & fluid_mask_next
newly_exposed = (~fluid_mask_current) & fluid_mask_next

base = previous_state * common_fluid
prediction = base + predicted_delta
```

因此：

- 对共同流体点，模型学习时间增量；
- 对新暴露流体点，`base=0`，模型等价于预测绝对状态；
- 下一帧固体内部点不参与体场 loss。

`output_proj` 可以零或极小初始化。零初始化使模型从 persistence 开始，但第一个 optimizer step 主要更新输出头，随后梯度才传入 backbone；测试必须确认这不是永久死路径。

### 9.2 V0 的意义

V0 已经是动态模型，因为同一个一步算子会被自回归重复调用：

```text
Y_t -> Y_t+1 -> Y_t+2 -> ...
```

时间演化不要求骨干内部必须先有 RNN。对完整 Markov 状态，一步状态转移本身就是有效动态建模基线。

## 10. V1：运动 tokens 注入 Physics-Attention

### 10.1 为什么不把 token 追加到点云

错误做法：

```text
[30,000 flow points, 1 summary token, 20 link tokens]
```

原因：

- token 会被当成普通空间点参与 point-to-slice；
- 一个 token 在数万点平均中的影响接近 `1/N`；
- token 会被 deslice 成普通点输出；
- 直接向 slice self-attention 追加 token 会改变 softmax 分母，即使新 token 为零，也不能保持原 GeoPT 前向等价。

### 10.2 正确注入位置

将 irregular Physics-Attention 拆成逻辑上的三个阶段：

```text
slice_points -> attend_slices -> deslice_points
```

在原 slice self-attention 后、deslice 前加入独立 gated cross-attention：

```text
point features
      |
      v
slice weights + slice tokens
      |
      v
legacy slice self-attention -> base_slice
                                      |
motion tokens -> gated cross-attention|
                                      v
conditioned_slice = base_slice + alpha * motion_delta
      |
      v
deslice
```

建议按 head 计算 context attention：

```text
Q: slice tokens   [B,H,G,D]
K: motion tokens  [B,H,J,D]
V: motion tokens  [B,H,J,D]
```

输出仍为：

```text
[B,H,G,D]
```

`alpha=0` 初始化。这样没有 context 或训练初始时，原 slice self-attention 与 deslice 路径保持不变。

首版只在第 3 和第 6 个 block 注入 motion context，避免八层全部增加新模块。

## 11. V2：persistent latent tokens

V2 引入显式跨帧状态：

```text
latent_previous + current_slice_observation + motion_tokens
                         |
                         v
                  temporal update
                         |
                         v
                    latent_next
```

推荐从 `L=32` 个、每个 256 维的 latent slots 开始，而不是单个 summary token。

### 11.1 显式状态接口

必须写成：

```python
prediction, latent_next = model(..., latent_state=latent_previous)
```

禁止把 latent 存为模型内部可变成员。否则会导致：

- 不同 CFD 序列之间状态泄漏；
- DDP rank 状态不一致；
- validation/test 继承训练序列状态；
- checkpoint 恢复和截断 BPTT 语义不清楚。

### 11.2 两种 latent 方案

| 方案 | 优点 | 风险 |
|---|---|---|
| 使用 Transolver 原 32 个 slice identities | 改动小、与现有物理状态概念一致 | slice assignment 随输入变化，时间身份未被保证 |
| 独立 learned latent slots | 身份固定，更接近 UPT/Perceiver | 新增 encoder/decoder，模型改动和参数更多 |

V2 应把两者作为消融，而不是预先假设原 slice token 一定能够稳定充当时间记忆。

### 11.3 建议更新

```text
base_slice = legacy_self_attention(slice_token)

motion_delta = cross_attention(base_slice, motion_tokens)
memory_delta = cross_attention(base_slice, latent_previous)

conditioned_slice = base_slice
                  + alpha_motion * motion_delta
                  + alpha_memory * memory_delta

latent_next = gated_temporal_update(
    latent_previous,
    base_slice,
    motion_tokens,
)
```

`alpha_motion` 与 `alpha_memory` 均零初始化。

## 12. 体场和表面场如何组织

GeoPT 原车辆输入会把体点和表面点放在同一空间点集中。动态模型也推荐使用：

```text
N = N_volume + N_surface
```

表面点承担：

- 真实局部壁面位置与法向；
- `V_wall`；
- surface pressure/traction 辅助监督；
- 把运动边界直接传给全局 slice states。

体点承担主要输出：

```text
[U,p,k,omega]
```

可使用 `token_type` 或 mask 区分 volume/surface，但不要让 padding 点参与 slice normalization。当前 Physics-Attention 没有 point padding mask；首版应固定每个样本的体点/表面点数量，或同步实现 masked slice sum 和 masked slice norm。

## 13. 归一化合同

保留 GeoPT base 14 维现有尺度，避免改变预训练输入分布。

新增 normalizers：

```text
state_normalizer
boundary_normalizer
motion_normalizer
target_delta_normalizer
```

所有统计必须只由训练序列计算。验证和测试轨迹、测试姿态、测试风况不得进入统计。

注意当前静态加载器虽然计算 `x` 统计，但明确没有对输入 `x` 应用统计归一化。动态通道不能照搬这一行为；速度、压力、`k/omega`、SDF 和 link 角速度的量级差异很大，必须独立标准化。

## 14. 权重加载实现

动态 checkpoint loader 必须验证：

1. 源 checkpoint SHA256；
2. 预期 165 个 key 的集合完全一致；
3. 每个 tensor shape 完全一致；
4. 加载后每个 backbone tensor 与源 tensor `torch.equal`；
5. missing keys 必须恰好属于新增动态模块；
6. unexpected keys 必须恰好是原任务头四个 tensor；
7. 原 9 通道输出头绝不加载。

不能只检查“加载数量等于 165”，因为错误 key 被另一个同 shape tensor 替换时，数量仍可能相同。

建议保存 manifest：

```json
{
  "source_checkpoint": ".../GeoPT_8layers.pt",
  "source_sha256": "c0b1...d1c2",
  "loaded_key_count": 165,
  "loaded_parameter_elements": 3862848,
  "excluded_keys": ["blocks.7.ln_3.*", "blocks.7.mlp2.*"],
  "new_modules": ["state_proj", "boundary_proj", "output_proj"]
}
```

## 15. 代码修改边界

建议在新的 branch/worktree 中实现，不修改当前脏工作树 `/essfs10/daishibo/code/GeoPT`。

### V0 新增

```text
models/DynamicTransolver.py
dynamic_cfd/model_inputs.py
dynamic_cfd/normalizers.py
tests/test_dynamic_transolver.py
```

### V1 修改/新增

```text
layers/Physics_Attention.py
  - optional motion_context
  - gated context cross-attention
  - context mask

models/DynamicTransolver.py
  - motion encoder
  - selected context layers
```

### V2 新增

```text
layers/TemporalSliceState.py
models/DynamicTransolver.py
  - explicit latent_state input/output
```

原 `models/Transolver.py::Model.forward(x, fx)` 默认行为必须保持不变，以便继续复现静态结果。

## 16. 单元测试

### 16.1 checkpoint 与兼容性

- 165 个 backbone tensors 精确加载；
- 错误 SHA、缺 key、多 key、错误 shape 均拒绝；
- 零 adapter 下动态 backbone 隐藏态与 legacy backbone 逐元素一致；
- 原静态 `Model.forward` 在重构前后输出一致。

### 16.2 张量和几何性质

- `N/J/L` 不同尺寸的 shape 测试；
- H1/G1 link 数不同的 `motion_mask` 测试；
- 点集同步置换后输出同步置换；
- point padding 不影响 slice norm；
- ALE transport 后坐标和值严格对齐。

### 16.3 动态状态

- `latent_state=None` 正确初始化；
- 新序列开始时 latent reset；
- 两条序列不能互相污染；
- teacher forcing 与 autoregressive 使用同一 forward 合同；
- target CFD 场不进入输入；
- 多步 rollout 无 NaN/Inf。

### 16.4 退化物理情形

- `Delta_t=0`；
- 静止壁面；
- 恒定均匀流；
- 空 motion tokens；
- 新暴露/新遮挡流体点；
- `k/omega` 还原后保持正值。

### 16.5 梯度

- 零初始化 `state_proj/boundary_proj` 后能够开始学习；
- `alpha=0` 时 gate 首步有梯度；
- gate 更新后 cross-attention 参数获得梯度；
- 输出头零初始化不会造成永久 backbone 死路径。

## 17. 实验矩阵

| 模型 | 上一场 | 局部运动边界 | link tokens | persistent latent | GeoPT |
|---|---:|---:|---:|---:|---:|
| Persistence | 是 | 否 | 否 | 否 | 否 |
| Quasi-steady GeoPT | 否 | 下一几何 | 否 | 否 | 是 |
| Dynamic V0 scratch | 是 | 是 | 否 | 否 | 否 |
| Dynamic V0 GeoPT | 是 | 是 | 否 | 否 | 是 |
| Dynamic V1 GeoPT | 是 | 是 | 是 | 否 | 是 |
| Dynamic V2 GeoPT | 是 | 是 | 是 | 是 | 是 |

每个 GeoPT 模型必须有同架构、同超参数、同随机种子的 scratch 配对。

### 17.1 核心消融

```text
previous_state on/off
boundary velocity on/off
global gait token on/off
link tokens on/off
1 vs 32 vs 128 latent tokens
direct output vs residual output
teacher forcing vs multi-step rollout training
GeoPT vs scratch
```

## 18. 阶段验收门槛

### V0 通过条件

- one-step 测试误差优于 persistence；
- 10/50 步 rollout 优于 quasi-steady GeoPT；
- GeoPT 至少在收敛速度或最终误差之一稳定优于 scratch；
- moving-wall slip、散度和力时间序列没有明显失真；
- 结果在完整未见轨迹上评估，不随机拆相邻帧。

V0 未通过时，不增加 persistent latent；应先检查状态完整性、场对齐、边界速度和训练泄漏。

### V1 通过条件

- 近壁、肢体间隙和尾流误差相对 V0 下降；
- 未见关节速度或步频上的 OOD 结果改善；
- link-token 收益不能只来自参数量，应增加参数量匹配的无运动 context 对照。

### V2 通过条件

- 长滚动误差增长率、稳定时间或计算成本显著优于 V1；
- latent reset 和序列边界测试全部通过；
- 多 latent 必须优于单 summary token，才能支持其必要性。

## 19. 明确不做的事情

首版不同时引入以下内容：

- 完整双向 FSI；
- Neural ODE、diffusion refiner 和压力投影全部叠加；
- 每层八个 block 都增加 motion/temporal 模块；
- 根据测试集选择 token 数和 rollout horizon；
- 改变 GeoPT 原 14 维 base schema；
- 把不同网格帧按数组下标直接配对；
- 只报告 one-step MSE 而不做真实 autoregressive rollout。

## 20. 推荐实施顺序

```text
1. 新建独立 dynamic worktree/branch
2. 实现严格的 165-tensor checkpoint loader
3. 实现 V0 分块输入投影和 residual head
4. 完成 V0 单元测试与小数据 overfit
5. 运行 persistence / quasi-steady / scratch / GeoPT V0
6. 只有 V0 通过后实现 V1 motion cross-attention
7. 评估完整轨迹和运动 OOD
8. 只有 V1 长滚动仍不足时实现 V2 persistent latent
```

第一项正式实现不应是“给点序列追加一个 summary token”，而应是：

> 保持 GeoPT 14 维空间入口，使用零初始化的分块投影加入完整当前流场与局部运动边界，并通过新的 residual head 学习一步瞬态状态推进。


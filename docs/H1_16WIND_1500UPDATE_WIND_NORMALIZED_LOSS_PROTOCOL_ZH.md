# H1 16 风况：风况尺度归一化 loss 的 1500-update 对齐实验

## 1. 实验问题

现有训练状态先使用固定 `U_ref=8 m/s` 无量纲化，再使用 train-only channel mean/std 做 z-score；训练目标随后直接计算归一化状态上的全点数加权 MSE。该处理统一了速度、压力等通道的尺度，但没有统一不同来流速度下的 transition 难度。

现有 1500-update 训练历史中，各风况 persistence MSE 的典型尺度约为：

| 来流速度 | persistence MSE 量级 |
|---:|---:|
| 2 m/s | 0.0064 |
| 4 m/s | 0.023 |
| 6 m/s | 0.060 |
| 8 m/s | 0.129 |

因此高速样本的原始 MSE 可比低速样本高约 20 倍，并在期望梯度中占据更大权重。本实验只改变不同训练风况的 loss 尺度，检验风况平衡是否改善低速风况拟合、验证泛化和长时间 rollout 稳定性。

## 2. 唯一训练改动：固定风况尺度归一化

### 2.1 Train-only 尺度

对每条训练风况 `c` 的全部 199 条 accepted transitions，使用冻结的 250k 点库和现有 normalizer 计算 persistence MSE：

```text
P(c,t) = MSE(previous_state(c,t), target_state(c,t+1))
```

以该风况全部 transitions 的中位数作为固定尺度：

```text
s_c = median_t P(c,t)
```

尺度只能由 10 条 train trajectories 计算；validation/test 风况禁止参与。中位数相对均值对个别运动相位和异常 transition 更稳健。

### 2.2 风况权重

本对齐实验使用完全尺度平衡，即 `beta=1.0`：

```text
a_c = (1 / s_c) ^ beta
w_c = a_c / mean_train_winds(a_c)
```

归一化 `mean(w_c)=1`，避免整体 loss 和梯度尺度因重加权而系统改变。训练目标为：

```text
L_raw      = weighted_masked_mse(prediction, target)
L_balanced = w_c * L_raw
```

optimizer 只对 `L_balanced` 反向传播。`w_c` 是按 trajectory 固定的常数并执行 `detach`，不能使用当前模型误差动态更新。

按现有训练历史估算，完成 `mean(w_c)=1` 后的权重大致为：

| 风况 | 示意权重范围 |
|---|---:|
| 2 m/s | 2.50–2.57 |
| 4 m/s | 0.69–0.74 |
| 6 m/s | 0.27–0.28 |
| 8 m/s | 0.12–0.13 |

这些数字只用于解释公式，不能直接作为正式输入；正式权重必须遍历全部 train transitions 后重新生成并冻结。由于每条训练风况均有 199 条 transitions，按十风况算术平均归一化等价于按全部训练样本的期望权重归一化。

### 2.3 为什么不逐 transition 除以 persistence

不采用 `L_raw / P(c,t)`。个别近稳态 transition 的 persistence MSE 可能很小，逐样本除法会产生大权重和高方差梯度。固定风况中位尺度只校正风速层级，不放大单帧噪声。

### 2.4 冻结产物与日志

训练前生成并冻结 `train_wind_loss_scales.json`，至少包含：

- clean manifest 与 normalizer 的路径和 SHA256；
- 10 条 train trajectory IDs；
- 每条风况的 transition 数、`s_c`、`a_c`、`w_c`；
- `beta=1.0`、权重均值和生成时间；
- 明确记录 validation/test 未参与统计。

每个 epoch 继续记录原字段，并新增：

- `train_loss_raw`；
- `train_loss_balanced`；
- `train_persistence_loss`；
- `train_loss_over_persistence`；
- `train_wind_loss_scale` 与 `train_wind_loss_weight`。

## 3. 与原 1500-update 实验严格对齐的部分

除 loss scaling 外，以下项目全部冻结为原实验配置：

| 项目 | 对齐设置 |
|---|---|
| 数据 | clean 16-wind manifest，10 train / 2 validation / 4 test |
| 空间点 | 完整 250,000 点，`subset_seed=20260803` |
| normalizer | 原 train-only `u_ref=8` normalizer，不重新拟合 |
| 模型 | DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、SDF-GNS |
| seeds | 17、29、43 |
| 预算 | 1500 epochs；每 epoch 1 条 transition、1 次 optimizer update |
| sampler | 保留原有确定性有放回采样；同 seed/epoch 与原实验抽到相同 transition |
| optimizer | AdamW，`lr=1e-4`、`weight_decay=1e-5` |
| 梯度裁剪 | `max_grad_norm=1.0` |
| validation | 每 100 updates，固定 8 个 one-step probes + 25-step rollout |
| checkpoint | 原 smoothed 25-step validation rollout relative L2 |
| 最终测试 | 4 条隔离 test 风况的完整 199-step rollout + persistence |

继续使用原采样器是有意为之：本实验只回答 loss 尺度归一化是否有效，不同时引入覆盖率变化。

## 4. 任务矩阵与输出

- 四模型 × 三 seeds，共 12 个 runs。
- 计划输出目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1`。
- 原始对照目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1`。
- 当前状态：协议待审阅，尚未实现或启动。

## 5. 评价与判定

必须同时报告 raw 与 balanced train loss，不能用 balanced loss 的数值直接和原始 MSE 比较。主要比较项为：

1. 10 条训练风况各自的 raw MSE、`MSE/persistence` 和早晚期变化。
2. 低速风况是否不再明显欠拟合，同时高速风况是否没有显著退化。
3. 25-step validation、199-step test rollout 及 persistence 的逐 horizon 曲线。
4. 四模型三 seeds 的均值、标准差、末步误差和超过 persistence 的首次 step。
5. 每 update 墙钟时间与峰值显存，确认 loss weighting 本身没有异常开销。

成功不能只定义为 balanced train loss 下降。至少要求 DynamicTransolver 的 199-step test 平均 relative L2 相对原实验改善，并推迟或消除超过 persistence 的交叉点。

当前四条 test 风况的原实验结果已经被查看，因此本实验在这些风况上的结果属于固定 benchmark 对比，不再构成严格盲测。该单因素消融仍可用于和原实验做配对比较，但不得据此单独声称最终未知风况泛化。

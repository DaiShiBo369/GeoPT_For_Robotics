# H1 16 风况：充分利用数据的多阶段训练与泛化测试方案

## 1. 目标

该方案不再是单因素消融，而是面向最终可用动态代理模型的综合训练协议。它同时处理四个已确认问题：

1. 当前有放回采样在 1500 updates 后每个 seed 只覆盖约 52%–54% 的 1990 条训练 transitions。
2. 2–8 m/s 风况的 MSE 尺度相差约 20 倍，高速样本主导梯度。
3. 单步 teacher forcing 能改善约前 25–50 步，但不能抑制长期自回归漂移。
4. 仅用 25-step validation 选择 checkpoint，无法保证 199-step test 泛化。

最终目标是在不使用 test 调参的前提下，充分覆盖训练数据，并在四条隔离 test 风况上完成一次性 199-step rollout 泛化测试。

## 2. 数据、模型与隔离原则

- 沿用 clean 16-wind manifest、完整 250,000 点和 train-only normalizer。
- 10 条 train、2 条 validation、4 条 test 保持 trajectory-level 隔离。
- 当前四条 test 风况 `u3/u7, yaw=±10°` 已在原实验中查看，后续只能作为固定 Benchmark-A，不能继续称为严格盲测。
- 最终泛化需要新增并封存 Blind-Test-B；建议为 `u5, yaw=±10°` 两条插值风况和 `u9, yaw=±10°` 两条速度外推风况。其 CFD、审计、manifest 和 SHA256 必须在训练实现前冻结，训练与 validation 期间不可查看。
- 正式矩阵仍为四模型 × seeds 17/29/43；在此之前先用 GeoPT/scratch seed 17 做管线 pilot。
- 所有模型共享相同 transition/window 顺序和 loss scale 文件。

## 3. Stage 0：冻结训练辅助产物

### 3.1 无放回窗口清单

每条训练轨迹有 199 条 transitions，按时间顺序划分为：

- 7 个长度为 25 的窗口；
- 1 个长度为 24 的尾窗口。

十条训练风况合计 80 个窗口、1990 条 transitions。每个 data pass 内：

1. 每条风况维护尚未使用的窗口池；
2. 每轮从十条风况各随机取一个未使用窗口；
3. 随机打乱这十个窗口的风况顺序；
4. 窗口内部保持时间顺序；
5. 80 个窗口全部使用后才开始下一 pass，并使用新的确定性随机排列。

这是一种分层、无放回、随机窗口采样；既保证完整覆盖，也避免固定风况轮转周期。

### 3.2 风况 loss scales

完全复用 `H1_16WIND_1500UPDATE_WIND_NORMALIZED_LOSS_PROTOCOL_ZH.md` 定义的 train-only 固定尺度和 `beta=1.0` 权重。

### 3.3 固定 train probe

每条训练风况预先冻结输入帧 `t=49,149`，共 20 条 full-point transitions。记录到 `train_probe_manifest.json`，不得按模型误差重新选择。

## 4. Stage A：充分覆盖的 teacher-forced 训练

### 4.1 更新定义

- 每个窗口包含连续 24/25 个 teacher-forced one-step updates。
- 每一步输入 ground-truth previous state，执行一次 optimizer update。
- 日志同时记录 `data_pass`、`window_id`、`window_step` 和全局 `optimizer_update`。
- “macro epoch”只用于组织窗口，不作为预算比较单位；所有结果按 optimizer updates 和 transition exposures 报告。

### 4.2 预算

- 总计 3000 optimizer updates。
- 前 1990 updates 完整覆盖全部训练 transitions 一次。
- 后 1010 updates 来自第二个随机 data pass，仍按无放回顺序推进。
- 该预算和已计划的 3000-update 实验具有相同 transition forwards 与 optimizer updates，但数据覆盖更完整。

### 4.3 目标与优化器

- 使用风况平衡后的 `L_balanced` 反向传播。
- 同时记录 `L_raw`、persistence、raw/persistence 和分风况统计。
- 初始 optimizer 设置沿用 `lr=1e-4`、AdamW、`weight_decay=1e-5`、`max_grad_norm=1.0`。
- 若 pilot 出现梯度裁剪长期饱和，只能在 pilot 报告中预注册调整，不能在正式 seeds 间分别调参。

## 5. Stage B：短程自回归稳定性微调

### 5.1 训练形式

从 Stage A 选定 checkpoint 开始，使用 4-step contiguous autoregressive segments：

1. 第一步输入 ground-truth previous state；
2. 后三步输入模型自己的上一时刻预测；
3. 每步计算 wind-balanced one-step MSE；
4. 预测状态在步间 `detach`，采用 truncated rollout training，避免保存跨 4 步的完整 250k 点反向图；
5. 每一步立即对 `loss/4` 执行 backward 并释放该步计算图，四步梯度累计后完成一次 optimizer update。

该阶段让模型学习从自身偏离真值的状态恢复，但显存规模接近单步训练；它不是完整 4-step BPTT。

### 5.2 预算与学习率

- 500 autoregressive optimizer updates；每次消耗 4 条连续 transitions，共 2000 transition forwards。
- 初始建议 `lr=2e-5`，其余 AdamW 和梯度裁剪设置不变。
- segments 继续按 train-only 分层无放回窗口生成。
- 若 AR4 pilot 不能推迟 validation 上超过 persistence 的交叉点，则不直接扩大到 AR8。

## 6. 训练与验证监控

### 6.1 Fixed train probe

在 update 0 及每 100 个 Stage A updates 上，对固定 20 条 train probes 执行无梯度 one-step 评估；Stage B 每 50 updates 评估。记录 raw MSE、balanced MSE、MSE/persistence 和 per-wind 指标。

### 6.2 Validation horizons

- 25-step：每 100 个 Stage A updates、每 50 个 Stage B updates。
- 50/100-step：每 250 个 Stage A updates、每 100 个 Stage B updates。
- 完整 199-step：每 500 个 Stage A updates、每 100 个 Stage B updates及阶段结束。
- 每个 horizon 都同时计算 persistence，记录模型首次差于 persistence 的 step。

checkpoint 只允许依据 validation 选择。主排序指标为两条 validation 风况的 199-step mean relative L2；若相同，以 100-step 指标和首次超过 persistence 的 step 依次决胜。25-step 指标不再单独决定 checkpoint。

## 7. Pilot、正式矩阵与停止门槛

### 7.1 Pilot

- 模型：DynamicTransolver+GeoPT、DynamicTransolver scratch。
- seed：17。
- 目的：验证无放回窗口、loss weights、train probe、AR4 显存和长 validation 管线。
- pilot 不能进入正式统计。

### 7.2 正式矩阵

pilot 通过后运行四模型 × 三 seeds。所有模型必须使用同一 Stage A/Stage B 数据顺序与评价频率。

### 7.3 进入 test 的硬门槛

正式 checkpoint 至少满足：

1. validation 199-step mean relative L2 优于 persistence；
2. 三 seeds 中至少两个满足上述条件；
3. 无 NaN/Inf、无异常梯度裁剪和数据覆盖缺口；
4. 所有训练、validation 报告和 checkpoint 哈希已冻结。

未通过门槛的模型仍可报告失败结果，但不得因查看 test 后继续调参。

## 8. 最终 test 泛化

- 先在现有四条 Benchmark-A 风况上运行完整 199-step 纯自回归，用于和旧实验配对比较。
- 再对 Blind-Test-B 的四条封存风况运行一次完整 199-step 纯自回归，作为最终未知风况泛化结论。
- 同时运行 persistence。
- 输出每步 MSE/relative L2、全周期均值、末步误差、分通道误差和首次超过 persistence 的 step。
- 聚合四模型 × 三 seeds 的均值与标准差，并绘制四条 test 风况的逐步曲线。
- Blind-Test-B 执行一次后封存；任何后续改动必须成为新版本实验，且不能继续把 Blind-Test-B 称为未见测试集。

## 9. 计划输出与状态

- 计划输出目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_full_training_multistage_v1`。
- 必备机器可读产物：window manifest、loss scales、train probe manifest、coverage report、training histories、multi-horizon validation、final evaluations 和 aggregate CSV。
- 当前状态：方案设计完成，尚未实现或启动。

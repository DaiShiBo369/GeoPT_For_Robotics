# H1 16 风况 Stage A（3000 updates，250k 点）结果整理

> 生成日期：2026-08-18。本报告只整理已落盘结果；Stage B 微调、199-step test rollout 与 12000-update ablation 尚未完成，未作为结论写入。

## 结论先行

- 12 个 run（四模型 × seeds 17/29/43）全部完成 Stage A 的 3000 次 optimizer updates；前 1990 条训练 transitions 的无放回首轮覆盖全部完成（`first_pass_coverage_complete=True`，1990 条唯一样本）。
- 以 best validation 199-step relative L2 排序：DynamicTransolver scratch 平均最优 `0.8260 ± 0.0037`（单 seed 最优 seed 43 = `0.8208`）；DynamicTransolver+GeoPT 为 `0.8396`；MGN-kNN 为 `0.8684 ± 0.0537`；SDF-GNS 为 `0.9739 ± 0.0894`。
- 25-step 指标上 GeoPT 最优（`0.4610`），其次 MGN-kNN（`0.4768 ± 0.0008`）与 SDF-GNS（`0.4826 ± 0.0065`），scratch 为 `0.4877 ± 0.0048`。
- 正式进入 test 的硬门槛（199-step mean relative L2 优于 persistence 且至少两种子满足）：四模型均通过；唯一例外是 SDF-GNS seed 29，其 best checkpoint 的 199-step L2 = `1.0834`（未优于 persistence）。
- Stage A 是 teacher-forced 充分覆盖训练；199-step 长期自回归漂移仍然很大（best 约 0.82–1.08），这正是 Stage B 短程 AR4 微调要处理的问题，不能把 Stage A 单阶段结果当作最终泛化结论。
- 口径提醒：DynamicTransolver+GeoPT 三个 seed 的训练轨迹逐 update 完全一致（确定性预训练初始化 + `dropout=0` + 三种子共享同一固定 window schedule），因此该组在统计上只有 1 个独立重复，聚合按单点报告，不按 n=3 解释。

## 实验口径

| 项 | 口径 |
|---|---|
| 数据 | H1 16 条风况轨迹，每条 200 帧，固定 250,000 个 Eulerian 点；10 train / 2 validation / 4 test trajectory-level 隔离 |
| 训练单位 | 无放回分层窗口；每个 24/25 长度窗口内逐 transition 做一次 teacher-forced one-step optimizer update |
| 预算 | 总计 3000 optimizer updates；前 1990 updates 完整覆盖全部 1990 条训练 transitions，后 1010 updates 为第二个 data pass |
| 采样 | 每条风况维护未使用窗口池，每轮从 10 条风况各取一个窗口后打乱风况顺序；schedule seed 固定为 20260816，四模型三种子共享完全相同的顺序 |
| 训练目标 | wind-balanced `L_balanced` 反向传播（复用 1500-update wind-normalized-loss 的固定逆尺度权重，beta=1.0）；同时记录 raw/persistence 指标 |
| 优化器 | AdamW，`lr=1e-4`，`weight_decay=1e-5`，`max_grad_norm=1.0` |
| 验证 | 25 步每 100 updates；50/100 步每 250 updates；完整 199 步每 500 updates 及阶段末；checkpoint 以 199-step mean relative L2 为主排序指标 |
| train probe | 每条训练风况冻结输入帧 `t=49,149`，共 20 条 full-point transitions；update 0 起每 100 updates 评估一次 |
| 状态 | 12 个 run 均为 `stage_a_completed`；阶段 A 全部 worker 于 2026-08-17 20:38Z 完成，retry 批次于 23:01Z 完成 |

## 聚合结果

| 模型 | n | best 199-step L2 | best 25-step L2 | final probe balanced MSE | final probe MSE/persistence | 每 run 墙钟（h） | 峰值显存（GiB） |
|---|---:|---:|---:|---:|---:|---:|---:|
| DynamicTransolver+GeoPT | 1* | 0.8396 | 0.4610 | 0.01078 | 0.864 | 2.9 | 26.7 |
| DynamicTransolver scratch | 3 | 0.8260 ± 0.0037 | 0.4877 ± 0.0048 | 0.01198 ± 0.00044 | 0.962 ± 0.037 | 2.8 | 26.7 |
| MGN-kNN | 3 | 0.8684 ± 0.0537 | 0.4768 ± 0.0008 | 0.01103 ± 0.00009 | 0.886 ± 0.007 | 2.3 | 65.4 |
| SDF-GNS | 3 | 0.9739 ± 0.0894 | 0.4826 ± 0.0065 | 0.01096 ± 0.00019 | 0.880 ± 0.016 | 2.3 | 65.4 |

\* GeoPT 三种子轨迹一致，统计上按 1 个独立重复。

- 199-step 上 scratch 相对 GeoPT 低 `1.6%`；MGN-kNN 相对 scratch 高 `5.1%`；SDF-GNS 相对 scratch 高 `17.9%`。
- one-step teacher-forced 口径（final probe）四模型均优于 persistence（ratio 0.86–0.99），其中 GeoPT 的 balanced MSE `0.01078` 最优。

## 三随机种子结果

| 模型 | seed | updates | best update | best 199-step L2 | final probe MSE/persistence | status |
|---|---|---:|---:|---:|---:|---|
| DynamicTransolver+GeoPT | 17 | 3000 | 3000 | 0.839613 | 0.8643 | stage_a_completed |
| DynamicTransolver+GeoPT | 29 | 3000 | 3000 | 0.839613 | 0.8643 | stage_a_completed |
| DynamicTransolver+GeoPT | 43 | 3000 | 3000 | 0.839613 | 0.8643 | stage_a_completed |
| DynamicTransolver scratch | 17 | 3000 | 500 | 0.828633 | 0.9870 | stage_a_completed |
| DynamicTransolver scratch | 29 | 3000 | 3000 | 0.828644 | 0.9090 | stage_a_completed |
| DynamicTransolver scratch | 43 | 3000 | 2500 | 0.820796 | 0.9900 | stage_a_completed |
| MGN-kNN | 17 | 3000 | 2500 | 0.830169 | 0.8814 | stage_a_completed |
| MGN-kNN | 29 | 3000 | 3000 | 0.944367 | 0.8794 | stage_a_completed |
| MGN-kNN | 43 | 3000 | 2500 | 0.830780 | 0.8958 | stage_a_completed |
| SDF-GNS | 17 | 3000 | 1000 | 0.974076 | 0.8604 | stage_a_completed |
| SDF-GNS | 29 | 3000 | 500 | 1.083377 | 0.8991 | stage_a_completed |
| SDF-GNS | 43 | 3000 | 2500 | 0.864340 | 0.8804 | stage_a_completed |

## 训练/验证曲线

下图为四模型 × 三种子的训练与验证曲线。浅色细线为单个 seed，深色粗线为三种子中位数（GeoPT 组三条线重合）；199 步面板中的实心圆为各 run 的 best checkpoint。

![Stage A 3000-update 训练与验证曲线](figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_loss_curves_zh.png)

![聚合 best validation relative L2](figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_aggregate_validation_zh.png)

![分 seed best 199 步验证 L2](figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_per_seed_validation_199_zh.png)

每张图均有同名 PDF 矢量版本；生成口径记录在 `docs/figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_manifest.json`。

## 逐风况训练 loss 溯源

每次 update 只消耗一条 transition，不同来流速度的 MSE 尺度相差约 20 倍；balanced 权重把 2–8 m/s 的梯度尺度拉近。下图按 10 条训练风况分面，曲线为三种子逐 update balanced loss 的 100-update 分箱中位数。

![Stage A 3000-update 十风况训练 loss](figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_train_loss_by_wind_zh.png)

公平性：四模型三种子共享完全相同的 window schedule（`stage_a_window_manifest.json`，schedule seed 20260816），相同 update 的 `trajectory_id`、`time_index`、`sample_index` 完全一致。

## 固定 train probe 最终评估

![固定 20-probe 最终 one-step 评估](figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_final_probe_zh.png)

四模型在全部 10 条训练风况上的最终 one-step probe 均优于 persistence；高速风况（8 m/s）的 raw MSE 仍显著高于低速风况，但 balanced MSE 尺度被拉平。

## 资源与耗时

- 单 run 墙钟约 2.3–2.9 小时（8,100–10,500 秒）；四模型同时并行时总计约 3 小时完成 12 个 run。
- 峰值显存：DynamicTransolver 约 26.7 GiB；MGN-kNN / SDF-GNS 约 65.4 GiB（约 2.4 倍）。

## 与既有矩阵的衔接和其它实验

| 实验 | 状态 | 与本报告的关系 |
|---|---|---|
| 500 / 1500-update 全点数矩阵 | 已完成（2026-08-16 报告） | 25-step best L2 约 0.50 / 0.46；Stage A 3000-update 的 25-step best 为 0.461，预算增加主要改善数据覆盖与长程指标，而非单步指标 |
| `h1_16wind_stage_a_12000_ablation_seed17_v1` | 运行中 | 修复模型名映射 bug 后于 2026-08-18 10:45 UTC 以单 seed（17）、raw/balanced × GeoPT/scratch 共 4 任务重启；截至 11:18 UTC 约 700/12000 updates，无失败 |
| Stage B AR4 微调 | 未启动 | 下一阶段，从 Stage A checkpoint 继续 500 次短程自回归微调 |
| Benchmark-A 199-step test rollout / Blind-Test-B | 未启动 | 正式泛化结论需等 test rollout |

## 下一步

1. 等待 12000-update ablation（seed 17）完成，对比 raw vs balanced 损失口径和 GeoPT vs scratch 初始化在充分训练下的行为。
2. 依据本报告 12 个 Stage A best checkpoint 选择进入 Stage B 的候选，启动 AR4 微调。
3. Stage B 完成后在四条 Benchmark-A 风况执行完整 199-step rollout，输出正式 test 泛化结论。

## 机器可读产物

- `docs/figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_per_seed_metrics.csv`：12 个 run 逐 seed 指标。
- `docs/figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_aggregate_metrics.csv`：模型聚合指标。
- `docs/figures/h1_16wind_stage_a_3000update_20260818/stage_a_3000update_manifest.json`：输入目录、模型/seed 与作图口径。
- 源数据：`data/geopt_dynamic_cfd_runs/h1_16wind_full_training_multistage_v1/runs/{dynamic_geopt,dynamic_scratch,mgn_knn,sdf_gns}/seed_{17,29,43}/`。

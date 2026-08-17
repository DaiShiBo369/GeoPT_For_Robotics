# H1 16 风况 GeoPT 动态 CFD 结果整理

> 生成日期：2026-08-16。该报告只整理已落盘结果；没有把未运行的最终 test rollout 写成结论。

## 结论先行

- 当前可用的正式 16 风况结果是两个全点数训练矩阵：`1500-update` 和 `500-update`，每个矩阵为四模型 × 三 seeds，共 12 个训练 run。
- 两个矩阵都已生成 best checkpoint 和训练期 validation 指标；所有 `summary.json` 当前状态均为 `training_completed_pending_final_evaluation`。
- 因训练脚本显式使用 `--skip-final-evaluation`，四条隔离 test 风况的完整 199-step rollout 尚未落盘；因此下面的主指标是 validation split 的 25-step rollout relative L2。
- 在 1500-update 验证指标上，DynamicTransolver+GeoPT 最好：`0.4599 ± 0.0018`；同架构 scratch 为 `0.4727 ± 0.0095`。
- 在 500-update 验证指标上，DynamicTransolver+GeoPT 为 `0.4980 ± 0.0093`，scratch 为 `0.5037 ± 0.0098`；差距小于 1500-update。
- MGN-kNN 与 SDF-GNS 在本次 250k 全点数验证指标上均落后于两个 DynamicTransolver。

## 实验口径

| 项 | 口径 |
|---|---|
| 数据 | H1 16 条风况轨迹，每条 200 帧，固定 250,000 个 Eulerian 点 |
| 划分 | 10 train / 2 validation / 4 test，trajectory-level 隔离 |
| 训练单位 | 1 epoch = 1 optimizer update = 1 个随机 transition 的完整 250k 点输入 |
| 验证 | 训练中按固定 validation transitions 计算 one-step MSE，并执行 25-step validation rollout |
| checkpoint | 以 smoothed validation rollout relative L2 选择 best checkpoint |
| 当前缺口 | 4 条 test 风况的最终 199-step rollout 尚未执行或尚未落盘 |

## 聚合结果

| Budget | 模型 | n | best validation rollout L2 | best epoch | final eval |
|---|---|---:|---:|---:|---:|
| 1500-update | DynTransolver+GeoPT | 3 | 0.4599 ± 0.0018 | 1500.0 ± 0.0 | 0/3 |
| 1500-update | DynTransolver Scratch | 3 | 0.4727 ± 0.0095 | 1466.7 ± 57.7 | 0/3 |
| 1500-update | MGN-kNN | 3 | 0.5191 ± 0.0047 | 333.3 ± 57.7 | 0/3 |
| 1500-update | SDF-GNS | 3 | 0.5151 ± 0.0030 | 600.0 ± 435.9 | 0/3 |
| 500-update | DynTransolver+GeoPT | 3 | 0.4980 ± 0.0093 | 333.3 ± 246.6 | 0/3 |
| 500-update | DynTransolver Scratch | 3 | 0.5037 ± 0.0098 | 300.0 ± 180.3 | 0/3 |
| 500-update | MGN-kNN | 3 | 0.5151 ± 0.0033 | 350.0 ± 50.0 | 0/3 |
| 500-update | SDF-GNS | 3 | 0.5165 ± 0.0118 | 350.0 ± 86.6 | 0/3 |

- `1500-update`：GeoPT 相对 scratch 的 validation rollout L2 低 `2.70%`。
- `500-update`：GeoPT 相对 scratch 的 validation rollout L2 低 `1.13%`。

## 三随机种子结果

| Budget | 模型 | seed | epochs | best epoch | best validation rollout L2 | status |
|---|---|---:|---:|---:|---:|---|
| 1500-update | DynTransolver+GeoPT | 17 | 1500 | 1500 | 0.461780 | training_completed_pending_final_evaluation |
| 1500-update | DynTransolver+GeoPT | 29 | 1500 | 1500 | 0.458216 | training_completed_pending_final_evaluation |
| 1500-update | DynTransolver+GeoPT | 43 | 1500 | 1500 | 0.459676 | training_completed_pending_final_evaluation |
| 1500-update | DynTransolver Scratch | 17 | 1500 | 1400 | 0.483318 | training_completed_pending_final_evaluation |
| 1500-update | DynTransolver Scratch | 29 | 1500 | 1500 | 0.465083 | training_completed_pending_final_evaluation |
| 1500-update | DynTransolver Scratch | 43 | 1500 | 1500 | 0.469596 | training_completed_pending_final_evaluation |
| 1500-update | MGN-kNN | 17 | 1500 | 400 | 0.514602 | training_completed_pending_final_evaluation |
| 1500-update | MGN-kNN | 29 | 1500 | 300 | 0.518690 | training_completed_pending_final_evaluation |
| 1500-update | MGN-kNN | 43 | 1500 | 300 | 0.524036 | training_completed_pending_final_evaluation |
| 1500-update | SDF-GNS | 17 | 1500 | 400 | 0.513142 | training_completed_pending_final_evaluation |
| 1500-update | SDF-GNS | 29 | 1500 | 1100 | 0.518599 | training_completed_pending_final_evaluation |
| 1500-update | SDF-GNS | 43 | 1500 | 300 | 0.513532 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver+GeoPT | 17 | 500 | 500 | 0.504352 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver+GeoPT | 29 | 500 | 50 | 0.502399 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver+GeoPT | 43 | 500 | 450 | 0.487328 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver Scratch | 17 | 500 | 350 | 0.496554 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver Scratch | 29 | 500 | 100 | 0.514884 | training_completed_pending_final_evaluation |
| 500-update | DynTransolver Scratch | 43 | 500 | 450 | 0.499661 | training_completed_pending_final_evaluation |
| 500-update | MGN-kNN | 17 | 500 | 400 | 0.511389 | training_completed_pending_final_evaluation |
| 500-update | MGN-kNN | 29 | 500 | 300 | 0.516559 | training_completed_pending_final_evaluation |
| 500-update | MGN-kNN | 43 | 500 | 350 | 0.517428 | training_completed_pending_final_evaluation |
| 500-update | SDF-GNS | 17 | 500 | 450 | 0.504504 | training_completed_pending_final_evaluation |
| 500-update | SDF-GNS | 29 | 500 | 300 | 0.528136 | training_completed_pending_final_evaluation |
| 500-update | SDF-GNS | 43 | 500 | 300 | 0.516726 | training_completed_pending_final_evaluation |

## 单风场格式训练/验证曲线

以下图片重新采用原单风场报告的双面板结构：左侧同时展示每次优化更新的训练 loss，右侧展示真实 validation 节点上的 25-step rollout relative L2。淡色细线为三个随机种子，粗线为三种子均值，阴影为 ±1 标准差，圆点为各 seed 的最佳 checkpoint。图片完全由训练历史生成，不含 PPT 资产。

![500-update 训练与验证曲线](figures/h1_16wind_single_wind_style_20260816/500_update_loss_curves_zh.png)

![1500-update 训练与验证曲线](figures/h1_16wind_single_wind_style_20260816/1500_update_loss_curves_zh.png)

![500/1500-update 合并训练与验证曲线](figures/h1_16wind_single_wind_style_20260816/combined_loss_curves_zh.png)

每个 PNG 都有同名 PDF 矢量版本；生成口径记录在 `docs/figures/h1_16wind_single_wind_style_20260816/manifest.json`。

## 十条训练风况逐 epoch 溯源

原始训练曲线的大幅波动不是精确零值或绘图错误。500-update 的 6,000 条记录和 1500-update 的 18,000 条记录中均无 `train_loss=0`；波动主要来自每个 epoch 只随机抽取一条 transition，而不同来流速度的 MSE 尺度差异很大。按全部模型和 seeds 汇总，中位训练 MSE 大致从 2 m/s 风况的 `0.0055–0.0064` 增至 8 m/s 风况的 `0.114–0.132`，相差约 20 倍。

下面按 10 条训练风况分面。每个散点是一条实际参与该 epoch 优化的 transition；横轴为训练 epoch，纵轴为该 transition 的全点数加权 MSE，散点颜色为输入帧索引 `t`，监督目标对应 `t+1`。粗线为各模型跨三个 seeds 的分箱中位数。

![500-update 十风况逐 epoch 训练 MSE](figures/h1_16wind_train_loss_by_wind_20260816/500_update_train_loss_by_wind_zh.png)

![1500-update 十风况逐 epoch 训练 MSE](figures/h1_16wind_train_loss_by_wind_20260816/1500_update_train_loss_by_wind_zh.png)

公平性复核：同一 budget、seed 和 epoch 下，四种模型的 `trajectory_id`、`time_index`、`sample_index` 完全一致；500 和 1500 两组分别检查 1,500 和 4,500 个 seed-epoch 组合，采样不匹配均为 0。

逐点溯源与统计产物：

- `docs/figures/h1_16wind_train_loss_by_wind_20260816/train_loss_epoch_trace.csv`：24,000 条逐 epoch、模型、seed 记录。
- `docs/figures/h1_16wind_train_loss_by_wind_20260816/train_loss_by_wind_summary.csv`：80 个 budget × 模型 × 风况聚合记录。
- `docs/figures/h1_16wind_train_loss_by_wind_20260816/manifest.json`：输入目录、风况列表与作图口径。

## 辅助汇总图

![Aggregate validation rollout L2](figures/h1_16wind_results_20260816/aggregate_validation_rollout_l2.png)

![Per-seed validation rollout L2](figures/h1_16wind_results_20260816/per_seed_validation_rollout_l2.png)

![1500 validation curve](figures/h1_16wind_results_20260816/1500_update_validation_curve.png)

![500 validation curve](figures/h1_16wind_results_20260816/500_update_validation_curve.png)

![Best epoch by seed](figures/h1_16wind_results_20260816/best_epoch_by_seed.png)

## 其它实验盘点

有其它实验，但它们和当前正式 16 风况全点数矩阵不是同一结论口径。下面按可用性列出：

| 实验目录 | 类型 | 状态标记 | 可否进入正式 16 风况结论 | 说明 |
|---|---|---|---|---|
| `h1_16wind_fullpoint_1500update_full_v1` | formal-training | `ALL_WORKERS_FINISHED` | 是 | 正式 16 风况、250k 点、1500 updates、四模型三 seed；训练完成，最终 test 待补跑。 |
| `h1_16wind_fullpoint_500update_full_v1` | formal-training | `ALL_WORKERS_FINISHED` | 是 | 正式 16 风况、250k 点、500 updates、四模型三 seed；训练完成，最终 test 待补跑。 |
| `h1_16wind_fullpoint_200update_underfit_v2` | partial | `RELEASE_GPU_FOR_1500` | 否 | 200-update 欠拟合支线；为释放 GPU 给 1500 主实验而中止/降级，不能作完整矩阵结论。 |
| `h1_16wind_fullpoint_200update_underfit_v1` | superseded | `RESTARTED_BEFORE_EPOCH_1.md` | 否 | 200-update 初始尝试，epoch 1 前重启；不使用。 |
| `h1_16wind_fullpoint_epoch_budget_v1` | audit | `RUN_SUPERSEDED.md` | 否 | 全点数数据准入、clean manifest、normalizer 和早期预算矩阵；训练协议已被 1500/500 矩阵替代。 |
| `h1_16wind_restart_v1` | audit | `artifacts_only` | 否 | 16 风况 transition 质量复审和污染排除审计；不是训练结果。 |
| `h1_16wind_partial_5traj_v1` | invalid | `INVALID_DATA_DO_NOT_USE.md` | 否 | 早期 5 风况实验，被污染审计标记为无效；不进入结论。 |
| `h1_frame_scaling_30k_200e_delivery_20260814` | diagnostic-complete | `artifacts_only` | 否 | 30k 点、200 epoch、训练帧数消融交付包；有 test 指标，但属于旧诊断口径，不是 16 风况正式实验。 |
| `h1_fair_comparison_30k_delayed_es_v1` | diagnostic-complete | `COMPLETE, MONITOR_COMPLETE` | 否 | 30k 点公平对比，延迟早停；有报告，但不是 16 风况全点数正式矩阵。 |
| `h1_cellcenter_30k_1000e_v1` | diagnostic-complete | `PIPELINE_COMPLETE` | 否 | 30k cell-center、1000 epoch 诊断实验；用于早期动态代理验证。 |
| `h1_autotune_8192_v1` | diagnostic-complete | `PIPELINE_COMPLETE` | 否 | 8192 点自动调参；支撑配置选择，不是最终 16 风况结论。 |
| `h1_graph_mgn_4096_20e_v1 / h1_graph_sdf_4096_20e_v1` | pilot | `see individual dirs` | 否 | 4096 点图模型 smoke/pilot；只证明图基线可运行。 |
| `h1_legacy_200frame_overfit_v1 / h1_legacy_overfit_v0` | diagnostic | `see individual dirs` | 否 | 旧 H1 200 帧 overfit 诊断；不代表跨风况泛化。 |
| `eagle_step_pretrain_v1` | external-smoke | `SMOKE_PASSED` | 否 | RealPDE/Eagle 预训练 smoke；非 H1 机器人风况实验。 |

另有静态/稳态机器人风况实验位于 `data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2`。它是 H1 固定几何 OpenFOAM/GeoPT 对比管线，有独立 `REPORT_ZH.md` 和 `metrics/summary.json`，但不是本报告的动态 16-wind autoregressive CFD 矩阵。

## 已准备但未启动的实验

### 全点数 3000-update 矩阵

- 协议：`docs/H1_16WIND_3000UPDATE_FULL_PROTOCOL_ZH.md`
- 启动脚本：`scripts/run_h1_16wind_fullpoint_3000update_full.sh`
- 计划输出：`h1_16wind_fullpoint_3000update_full_v1`
- 规模：四模型 × 三随机种子，共 12 个 run；完整 250,000 点；固定 3000 次优化更新；每 100 updates 做一次 validation。

### Transolver/MGN 等参数量消融

- 协议：`docs/H1_16WIND_TRANSOLVER_MGN_PARAM_MATCH_PROTOCOL_ZH.md`
- 启动脚本：`scripts/run_h1_16wind_transolver_mgn_param_match_1500update.sh`
- 参数核验：MGN-kNN 为 255,268；等参数 DynamicTransolver 为 255,284，相差 16（0.00627%）；全尺寸 DynamicTransolver 为 3,870,532，约为 MGN 的 15.16 倍。
- 实验只新增等参数 DynamicTransolver 的三个 scratch seeds，并复用现有 1500-update MGN 和全尺寸 DynamicTransolver scratch 作为对照。
- 缩小架构不能加载现有 8 层、256 hidden 的 GeoPT checkpoint，因此该消融不设置缩小版 GeoPT 初始化组。
- 等参数不等于等计算量；最终比较需同时报告验证误差、每 update 墙钟时间和峰值显存。

### 风况尺度归一化 loss 的 1500-update 对齐实验

- 协议：`docs/H1_16WIND_1500UPDATE_WIND_NORMALIZED_LOSS_PROTOCOL_ZH.md`
- 唯一训练改动：使用 train-only、per-wind persistence MSE 中位数构造固定逆尺度权重，并归一化到十风况平均权重为 1。
- 原 sampler、四模型、三 seeds、1500 updates、optimizer、validation 和 test 口径全部不变。
- 目的：隔离检验 2–8 m/s 风况约 20 倍 loss 尺度差是否导致高速样本主导梯度。
- 当前状态：协议待审阅，尚未实现或启动。

### 充分训练的多阶段综合方案

- 协议：`docs/H1_16WIND_FULL_TRAINING_MULTISTAGE_PROTOCOL_ZH.md`
- Stage A：分层无放回的连续 25-step teacher-forced windows，3000 optimizer updates，前 1990 updates 完整覆盖全部训练 transitions。
- Stage B：500 次 detached AR4 微调，共 2000 个 autoregressive transition forwards。
- 监控：固定 20-transition train probe，以及 25/50/100/199-step validation。
- 测试：现有四条 test 作为已暴露 Benchmark-A；最终泛化另需封存 Blind-Test-B。
- 当前状态：方案设计完成，尚未实现或启动。

## 测试集长时间自回归 rollout

2026-08-16 已启动 deferred test rollout 队列，后台会话为 `h1_16wind_test_rollouts_20260816`：

- 评估对象：500-update 和 1500-update 两个矩阵的全部 24 个 best checkpoints。
- 测试集：4 条训练期间完全隔离的 test 风况，每条执行完整 199-step 纯自回归 rollout。
- 输出：每个 run 的 `final_evaluation.json`，包含每条轨迹的逐步 MSE、逐步 relative L2、全周期均值、末步误差和分通道误差。
- 对照：同时执行 persistence 的完整 199-step rollout。
- 执行模式：`full_cycle_rollout_only`；未重复执行 teacher-forced one-step test 扫描。
- 调度目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_deferred_test_rollouts_20260816`。
- 自动汇总：watcher 会在 24 个 run 全部成功后生成 `docs/h1_16wind_test_long_rollout_20260816/TEST_LONG_ROLLOUT_REPORT_ZH.md`、逐步误差 CSV 和 500/1500-update 测试曲线；若存在失败任务则拒绝聚合。

当前测试队列仍在运行，尚未把未完成的 test 指标写入本报告结论。

## 下一步

1. 继续监控正在运行的 24-run 测试集长 rollout 队列，失败任务不得静默进入聚合结果。
2. rollout 全部完成后生成逐步误差曲线和四条 test 风况的模型/seed 聚合表，再把 validation proxy 结论升级为正式 test 泛化结论。
3. 启动前再次确认 GPU 与 I/O 资源，然后分别启动 3000-update 矩阵和等参数量消融；两者当前都只是准备完成，未计入结果表。

## 机器可读产物

- `docs/h1_16wind_results_20260816/h1_16wind_per_seed_validation_metrics.csv`
- `docs/h1_16wind_results_20260816/h1_16wind_aggregate_validation_metrics.csv`
- `docs/figures/h1_16wind_train_loss_by_wind_20260816/train_loss_epoch_trace.csv`
- `docs/figures/h1_16wind_train_loss_by_wind_20260816/train_loss_by_wind_summary.csv`

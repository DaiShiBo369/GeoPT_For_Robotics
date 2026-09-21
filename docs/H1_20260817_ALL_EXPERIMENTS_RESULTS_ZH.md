# H1 动态 CFD 三组消融实验汇总报告（2026-08-17）

> 本报告汇总 2026-08-16 至 2026-08-17 完成的三组新实验，并与其各自的原始对照做配对比较。所有 run 均由后台编排自动完成，训练、deferred test rollout 和逐 step 指标均有 CSV 与日志可查。

## 1. 执行状态

| 实验 | runs | 状态 | 训练完成 | 199-step 评估 |
|---|---:|---|---|---|
| 16 风况 wind-normalized loss，1500 updates | 4 模型 × 3 seeds = 12 | 12/12 完成 | 2026-08-16T20:58Z | 15/15 完成 |
| 16 风况等参数 DynamicTransolver（255,284 参数） | 3 seeds | 3/3 完成 | 2026-08-16T18:25Z | 3/3 完成 |
| 30k 早期 H1 等参数 scratch / 截断 GeoPT | 2 arms × 3 seeds = 6 | 6/6 完成 | 2026-08-16T21:44Z | 训练脚本内联评估 |
| 原 1500-update 对照矩阵 | 12 | 复用已冻结结果 | — | 12/12 |
| 原 30k delayed-early-stop 对照矩阵 | 12 | 复用已冻结结果 | — | 训练脚本内联评估 |

## 2. 实验一：16 风况风况归一化 loss

唯一改动是训练 loss 乘冻结风况权重 `w_c`，`L_balanced = w_c * L_raw`；数据、normalizer、模型、sampler、optimizer 和 1500-update 预算与原实验一致。冻结权重为 u2≈2.51–2.63、u4≈0.70–0.72、u6≈0.27、u8≈0.12–0.13，均值 1。

### 2.1 测试集 199 步 rollout（三 seeds 均值 ± 标准差）

| 模型 | 原 first-25 | 归一化 first-25 | 原 199 步 | 归一化 199 步 | 原第199步 | 归一化第199步 | persistence |
|---|---:|---:|---:|---:|---:|---:|---:|
| DynamicTransolver+GeoPT | 0.4086 ± 0.0019 | 0.4281 ± 0.0092 | 0.7889 ± 0.0374 | 0.8342 ± 0.0359 | 1.0996 ± 0.0755 | 1.1860 ± 0.1173 | 0.5991 |
| DynamicTransolver scratch | 0.4221 ± 0.0159 | 0.4431 ± 0.0193 | 0.7992 ± 0.1140 | **0.7516 ± 0.0159** | 1.0385 ± 0.1756 | **0.9563 ± 0.0525** | 0.5991 |
| MGN-kNN | 0.4784 ± 0.0089 | 0.4659 ± 0.0037 | 0.9642 ± 0.0541 | **0.8679 ± 0.0372** | 1.3245 ± 0.1075 | **1.1229 ± 0.0986** | 0.5991 |
| SDF-GNS | 0.4845 ± 0.0168 | 0.4731 ± 0.0082 | 1.3802 ± 0.4618 | **0.9666 ± 0.1102** | 2.2063 ± 0.8517 | **1.2763 ± 0.1984** | 0.5991 |

first-25 区间在所有模型上轻微变差；199 步平均和第 199 步在 scratch、MGN、SDF 上明显改善，但 GeoPT 臂没有改善。

### 2.2 训练 loss 与开销

| 模型 | 早期 raw | 晚期 raw | 晚期 balanced | 晚期 raw/persistence | s/update | 总时间(s) | 峰值显存(MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DynamicTransolver+GeoPT | 0.0562 | 0.0535 | 0.0147 | 0.861 | 5.55 | 8330 | 27,350 |
| DynamicTransolver scratch | 0.0566 | 0.0552 | 0.0155 | 0.910 | 5.59 | 8384 | 27,350 |
| MGN-kNN | 0.0573 | 0.0545 | 0.0161 | 0.944 | 5.05 | 7582 | 66,994 |
| SDF-GNS | 0.0571 | 0.0546 | 0.0161 | 0.943 | 5.10 | 7643 | 67,008 |

loss weighting 本身没有引入异常墙钟或显存开销。逐风况诊断显示低速风况的 `raw/persistence` 明显低于高速风况（例如 GeoPT 在 u2 约 0.76–0.77，u8 约 0.97–0.98），说明低速风况在 balanced loss 下不再处于高相对欠拟合状态。

### 2.3 正式判定

按协议第 5 节，成功不能只定义为 balanced train loss 下降，至少要求 DynamicTransolver 的 199-step 平均 relative L2 改善。结果：

- **DynamicTransolver+GeoPT 未达标**：0.7889 → 0.8342，且首次差于 persistence 的 step 更早（min 30 → 17）。
- **DynamicTransolver scratch 改善**：0.7992 → 0.7516，最终步 1.0385 → 0.9563。
- **MGN 与 SDF 明显改善**：分别 0.9642 → 0.8679、1.3802 → 0.9666。

因此该单因素消融不能宣称整体成功：它明显帮助了 scratch 和图模型，但损害了当前主力的 GeoPT 初始化臂。后续若继续，应把 GeoPT 臂的 beta、per-speed 分组或 loss 下限做成 v2，而不覆盖本版本。

完整表格、CSV 和逐 horizon 图见 [风况归一化 loss 子报告](h1_16wind_normloss_results_20260817/H1_16WIND_WIND_NORMALIZED_LOSS_RESULTS_ZH.md)。

## 3. 实验二：16 风况等参数 DynamicTransolver

| 模型 | 参数 | best 25-step 验证 L2 | 199 步 rollout L2 | 第199步 L2 | 总训练时间(s) | 峰值显存(MiB) |
|---|---:|---:|---:|---:|---:|---:|
| MGN-kNN | 255,268 | 0.5191 | 0.9642 ± 0.0662 | 1.3245 | 9,175 | 未逐 run 记录* |
| 等参数 DynamicTransolver scratch | 255,284 | 0.4733 | **0.7553 ± 0.0478** | **0.9699** | 6,942 | 7,071 |
| 全尺寸 DynamicTransolver scratch | 3,870,532 | 0.4727 | 0.7992 ± 0.1396 | 1.0385 | 10,006 | 未逐 run 记录* |
| 全尺寸 DynamicTransolver+GeoPT | 3,870,532 | 0.4599 | 0.7889 ± 0.0458 | 1.0996 | 9,761 | 未逐 run 记录* |

*原 1500-update 训练脚本未记录 torch 峰值显存；本次新实验记录值供参考。归一化 loss 矩阵中的 MGN/SDF 同配置记录为约 67 GB，全尺寸 DynamicTransolver 约 27 GB。

### 判定

在同一 1500-update 口径下，等参数 DynamicTransolver scratch 的 199 步平均 L2（0.7553）优于 MGN-kNN（0.9642）、全尺寸 scratch（0.7992）和全尺寸 GeoPT（0.7889），且训练墙钟更短、显存占用约 7 GB。说明该任务的 16 风况测试表现主要不是被 Transolver 参数量拖累，等参数 Transolver 架构相对 MGN 的差距不是由参数规模造成的。

完整图见 [param_match_comparison.png](figures/h1_16wind_normloss_results_20260817/param_match_comparison.png)。

## 4. 实验三：30k 早期 H1 等参数 scratch / 截断 GeoPT

关键聚合（三 seeds）：

| 模型 | 参数 | best 验证 L2 | 单步测试 L2 | rollout 平均 L2 | 第24步 L2 |
|---|---:|---:|---:|---:|---:|
| 等参数 DynamicTransolver scratch | 255,284 | 0.1293 ± 0.0001 | 0.1697 ± 0.0012 | 0.3619 ± 0.0065 | 0.5555 ± 0.0150 |
| 等参数 DynamicTransolver + 截断 GeoPT init | 255,284 | 0.1297 ± 0.0001 | 0.1729 ± 0.0010 | 0.3745 ± 0.0042 | 0.5778 ± 0.0097 |
| 全尺寸 DynamicTransolver scratch | 3,870,532 | 0.1293 ± 0.0002 | 0.1687 ± 0.0006 | 0.3529 ± 0.0078 | 0.5449 ± 0.0198 |
| 全尺寸 DynamicTransolver+GeoPT | 3,870,532 | 0.1290 ± 0.0001 | 0.1785 ± 0.0047 | 0.3991 ± 0.0256 | 0.6175 ± 0.0504 |
| MGN-kNN | 255,268 | 0.1204 ± 0.0001 | 0.1546 ± 0.0006 | 0.3169 ± 0.0059 | 0.4843 ± 0.0146 |
| SDF-GNS | 257,572 | 0.1202 ± 0.0002 | 0.1539 ± 0.0001 | 0.3168 ± 0.0071 | 0.4872 ± 0.0176 |

### 判定

等参数 scratch 已接近全尺寸 scratch（rollout 平均 0.3619 vs 0.3529），并明显优于全尺寸 GeoPT（0.3991）。截断 GeoPT 衍生初始化（0.3745）略差于同架构 scratch，说明在该单轨迹诊断数据上，前缀截断的预训练初始化没有带来额外收益；它必须作为 derived init 报告，不能视作严格 GeoPT 迁移。

完整报告与收敛曲线见 [H1_30K_EQUALPARAM_REPORT_ZH.md](../../../data/geopt_dynamic_cfd_runs/h1_fair_comparison_30k_equalparam_200e_v1/report/H1_30K_EQUALPARAM_REPORT_ZH.md)。

## 5. 产物索引

- 归一化 loss CSV：`docs/h1_16wind_normloss_results_20260817/test_rollout_summary.csv`、`train_overhead_summary.csv`、`train_loss_by_wind.csv`
- 归一化 loss 图：`docs/figures/h1_16wind_normloss_results_20260817/normloss_test_rollout_curves.png`、`normloss_summary_bars.png`、`normloss_train_loss_by_wind.png`、`param_match_comparison.png`
- 冻结风况权重：`data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1/train_wind_loss_scales.json`
- 30k 等参数图：`data/geopt_dynamic_cfd_runs/h1_fair_comparison_30k_equalparam_200e_v1/report/convergence_30k_equalparam.png`
- 后台编排日志：`data/geopt_dynamic_cfd_runs/h1_16wind_background_supervisor_20260816/status.log`


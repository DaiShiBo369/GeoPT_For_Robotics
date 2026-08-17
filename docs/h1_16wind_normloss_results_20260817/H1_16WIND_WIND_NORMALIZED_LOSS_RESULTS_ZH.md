# H1 16 风况：风况归一化 loss 1500-update 消融结果

> 唯一改动：训练 loss 乘冻结的风况尺度权重 w_c；数据、模型、采样器、优化器和预算与原 1500-update 实验一致。

## 测试集 199 步 rollout 聚合

| 实验 | 模型 | first-25 L2 | 199 步平均 L2 | 第199步 L2 | persistence | 首次差于 persistence |
|---|---|---:|---:|---:|---:|---:|
| 原实验 | DynamicTransolver+GeoPT | 0.40862 ± 0.00191 | 0.78894 ± 0.03738 | 1.09955 ± 0.07546 | 0.59913 | 30 (min) |
| 原实验 | DynamicTransolver Scratch | 0.42209 ± 0.01587 | 0.79918 ± 0.11398 | 1.03849 ± 0.17557 | 0.59913 | 16 (min) |
| 原实验 | MGN-kNN | 0.47835 ± 0.00886 | 0.96420 ± 0.05407 | 1.32451 ± 0.10745 | 0.59913 | 3 (min) |
| 原实验 | SDF-GNS | 0.48452 ± 0.01678 | 1.38019 ± 0.46180 | 2.20633 ± 0.85170 | 0.59913 | 5 (min) |
| 归一化 | DynamicTransolver+GeoPT | 0.42810 ± 0.00916 | 0.83420 ± 0.03590 | 1.18598 ± 0.11726 | 0.59913 | 17 (min) |
| 归一化 | DynamicTransolver Scratch | 0.44310 ± 0.01929 | 0.75162 ± 0.01588 | 0.95628 ± 0.05255 | 0.59913 | 12 (min) |
| 归一化 | MGN-kNN | 0.46590 ± 0.00375 | 0.86789 ± 0.03722 | 1.12295 ± 0.09861 | 0.59913 | 11 (min) |
| 归一化 | SDF-GNS | 0.47309 ± 0.00822 | 0.96663 ± 0.11023 | 1.27629 ± 0.19845 | 0.59913 | 9 (min) |

## 训练 loss 与开销（三 seeds）

| 模型 | 早期 raw | 晚期 raw | 晚期 balanced | 晚期 raw/persistence | s/update | 总时间(s) | 峰值显存(MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DynamicTransolver+GeoPT | 0.05624 | 0.05354 | 0.01468 | 0.8612 | 5.55 | 8330.1 | 27350 |
| DynamicTransolver Scratch | 0.05656 | 0.05521 | 0.01553 | 0.9095 | 5.59 | 8383.8 | 27350 |
| MGN-kNN | 0.05727 | 0.05454 | 0.01614 | 0.9443 | 5.05 | 7582.3 | 66994 |
| SDF-GNS | 0.05712 | 0.05462 | 0.01611 | 0.9428 | 5.10 | 7642.6 | 67008 |

## 图表

![训练 loss 与验证曲线](../figures/h1_16wind_normloss_results_20260817/1500_update_wind_normalized_loss_curves_zh.png)
![测试 rollout 曲线](../figures/h1_16wind_normloss_results_20260817/normloss_test_rollout_curves.png)
![聚合误差条形图](../figures/h1_16wind_normloss_results_20260817/normloss_summary_bars.png)
![逐风况训练 loss](../figures/h1_16wind_normloss_results_20260817/normloss_train_loss_by_wind.png)
![等参数模型对比](../figures/h1_16wind_normloss_results_20260817/param_match_comparison.png)

## 判定

按协议第 5 节的成功标准，本消融不能宣称整体成功：

- DynamicTransolver+GeoPT 的 199 步平均 relative L2 没有改善（0.7889 → 0.8342），且首次差于 persistence 的 step 更早（min 30 → 17）。
- DynamicTransolver scratch 改善（0.7992 → 0.7516），最终步 1.0385 → 0.9563。
- MGN-kNN 改善（0.9642 → 0.8679），SDF-GNS 大幅改善（1.3802 → 0.9666）。
- first-25 区间在所有模型上轻微变差；loss weighting 没有引入异常墙钟或显存开销。

结论：完全风况平衡（beta=1.0）明显帮助 scratch 与图模型，但损害了 GeoPT 初始化臂。若继续探索，需要为 GeoPT 建立独立 v2（例如调整 beta、按速度分组或引入权重上限），不应覆盖本版本结果。

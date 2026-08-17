# H1 16 风况：Transolver 与 MGN 等参数量消融协议

## 目的

现有全尺寸 DynamicTransolver 和 MGN-kNN 同时改变了架构与模型大小，不能把性能差异单独归因于架构。本实验缩小 DynamicTransolver，并在同一 1500-update 口径下完成三个比较：

1. 等参数 DynamicTransolver vs MGN-kNN：观察参数规模相同时的架构差异。
2. 全尺寸 vs 等参数 DynamicTransolver：观察同一架构内部的模型大小效应。
3. 全尺寸 DynamicTransolver vs MGN-kNN：保留原始工程配置的总体差异。

## 参数匹配

| 模型 | 配置 | 可训练参数 |
|---|---|---:|
| MGN-kNN | hidden=96, processors=3, k=16 | 255,268 |
| 等参数 DynamicTransolver | hidden=64, layers=8, heads=4, slices=18, mlp_ratio=2 | 255,284 |
| 全尺寸 DynamicTransolver | hidden=256, layers=8, heads=8, slices=32, mlp_ratio=2 | 3,870,532 |

等参数 DynamicTransolver 比 MGN-kNN 多 16 个参数，相对差为 0.00627%，低于启动前检查阈值 0.1%。该配置保留全尺寸 Transolver 的 8 层深度，主要缩小隐藏宽度和 slice 数。参数统计由 `scripts/check_h1_transolver_mgn_param_match.py` 在运行前重新实例化模型并核验。

## 训练口径

- 新增的等参数 DynamicTransolver 使用随机初始化。当前 GeoPT checkpoint 是 8 层、256 hidden 的严格同形权重，不能加载到缩小架构。
- 三个随机种子为 17、29、43。
- 使用完整 250,000 点、相同 10/2/4 trajectory split、train-only normalizer 和 `subset_seed=20260803`。
- 固定 1500 updates；每 100 updates 做固定 8 个 one-step validation probes 和 25-step validation rollout。
- 学习率、权重衰减、梯度裁剪与现有 1500-update 正式矩阵一致。
- MGN-kNN 和全尺寸 DynamicTransolver scratch 直接复用 `h1_16wind_fullpoint_1500update_full_v1` 的已完成结果，避免重复训练。

## 输出与解释边界

- 运行脚本：`scripts/run_h1_16wind_transolver_mgn_param_match_1500update.sh`
- 新输出目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_transolver_mgn_param_match_1500update_v1`
- 参考目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1`

当前状态：参数核验与启动脚本已准备，实验尚未启动。

## 执行顺序与隔离要求

该实验首先使用原 1500-update 的未归一化 loss、原有放回 sampler 和原 25-step validation 口径，只改变 DynamicTransolver 参数量。不得把风况 loss 归一化、无放回采样或 autoregressive fine-tuning 混入本版本，否则无法把结果归因于 model size。

完成三个 matched-size seeds 后，统一复用原实验的 MGN-kNN 与 full-size DynamicTransolver scratch 结果，并补齐：

1. train raw MSE 与 MSE/persistence；
2. 25-step validation；
3. 四条 test 风况的 199-step rollout；
4. persistence 对照、首次交叉 step；
5. 参数量、每 update 墙钟时间和峰值显存。

若后续需要研究“等参数量 + normalized loss”，必须建立独立 `v2` 实验，不覆盖本 model-size-only 结果。

等参数量不等于等计算量。Transolver 的 attention/slicing 和 MGN 的 kNN message passing 有不同的 FLOPs、显存和数据移动开销，因此报告必须同时给出参数量、验证误差、每 update 墙钟时间和峰值显存，不能只用参数量概括效率。

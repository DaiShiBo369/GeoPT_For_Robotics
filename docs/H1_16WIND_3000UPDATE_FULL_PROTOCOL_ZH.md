# H1 16 风况：3000-update 全点数实验协议

## 目的

在 500 和 1500 updates 的正式矩阵之后，把训练预算延长到 3000 updates，检验 DynamicTransolver 的验证误差是否继续下降，以及 GeoPT 初始化收益是否随训练时间保留。

## 固定口径

- `1 epoch = 1 optimizer update = 1 条随机 transition 的完整 250,000 点输入`。
- 模型为 DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、SDF-GNS。
- 随机种子为 17、29、43，共 12 个 run。
- 沿用已准入的 10/2/4 trajectory split、clean manifest、train-only normalizer、`subset_seed=20260803` 和完整 250,000 点。
- 固定完成 3000 updates，不早停：`min_epochs=3000`、`patience=3001`。
- 每 100 updates 计算固定 8 个 validation transitions 的 one-step MSE，并对两条 validation 风况执行 25 步自回归 rollout。
- 学习率、权重衰减、梯度裁剪和 500/1500-update 矩阵保持一致。

## 输出与启动

- 运行脚本：`scripts/run_h1_16wind_fullpoint_3000update_full.sh`
- 输出目录：`/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_3000update_full_v1`
- 训练阶段使用 `--skip-final-evaluation`；训练结束后应限并发补跑四条隔离 test 风况的完整 199-step rollout。

该实验不是传统意义上每个 epoch 扫描全部 1990 个训练 transitions；“3000 epoch”在本管线中严格表示 3000 次全点数优化更新。

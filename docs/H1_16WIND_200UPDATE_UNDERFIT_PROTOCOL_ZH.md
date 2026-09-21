# H1 16 风况：全点数 200-update 欠拟合对比

本实验的定义不是“200 个数据遍历”，而是严格的 `200 epoch = 200 optimizer updates`。

- 每次 update：随机抽取一个 `t -> t+1` transition，并使用全部 250,000 个空间点。
- 每个模型：固定 200 epoch，`steps_per_epoch=1`，无提前停止。
- 模型与种子：DynamicTransolver+GeoPT、DynamicTransolver scratch、MGN-kNN、SDF-GNS；seed 17/29/43。
- 验证：epoch 1/50/100/150/200，在两条 validation 风况上做 25 步自回归 rollout；仅用于 checkpoint 选择。
- 测试：最佳 checkpoint 在四条隔离 test 风况上完成 199 步自回归 rollout。

这是一项刻意的低更新数实验。它回答“在仅 200 次全点梯度更新时，GeoPT 初始化和不同模型归纳偏置如何影响学习效率”，不能与按完整 transition sweep 定义 epoch 的过拟合实验直接比较。

# H1 16 风况：500-update 匹配预算实验

该实验与 1500-update 主实验唯一的训练预算差异为更新次数：

- `1 epoch = 1 optimizer update = 1 条随机 transition 的完整 250,000 点输入`。
- 固定完成 500 updates，不早停。
- 四模型、三随机 seed、10/2/4 trajectory split、冻结 train-only normalizer 完全相同。
- 每 50 updates 使用固定 8 个 validation transitions 计算 one-step MSE，并执行 25 步 validation rollout。
- 最终 199 步测试采用训练后限并发的独立评估器。

该矩阵等待 1500-update 训练完成后自动启动，避免同时读取全点 HDF5。

# Dynamic Transolver V0 实现状态

> 更新日期：2026-08-03
> 结论：V0 模型、HDF5 数据层、一步训练和 rollout 代码已通过合成数据验证；真实动态 CFD 数据和正式实验尚未完成

## 工作区与设计入口

```text
工作区：/essfs10/daishibo/workspaces/geopt-dynamic-cfd
分支：experiment/dynamic-cfd-transolver-v0
基线：8a8943f822d25f596e9ef47b80089b4732872942
```

自包含的架构与数据生产说明：

```text
docs/H1_G1_DYNAMIC_CFD_COLLABORATION_PLAN_ZH.md
```

机器可读的数据合同：

```text
configs/h1_g1_dynamic_v0.yaml
```

## 已实现：V0 模型代码骨架

V0 是 one-step state-transition operator（一步状态转移算子）。它接收已对齐到同一
Eulerian point bank（欧拉固定空间点库）的上一帧流场，以及当前帧到下一帧的几何
和运动边界信息：

```python
prediction = model(
    query_xyz,       # [B,N,3]
    static_fx,       # [B,N,11]
    previous_state,  # [B,N,C]
    boundary_feat,   # [B,N,8]
)
```

当前实现包含：

- 保留 GeoPT 的 `query_xyz(3)+static_fx(11)` 共 14 维静态输入合同；
- 保留 `14 -> 512 -> 256` 输入投影和八层 Transolver spatial backbone
  （空间骨干）；
- 新增 `state_proj: C -> 512` 和 `boundary_proj: 8 -> 512`；
- 三路 512 维 preactivation（激活前特征）相加后进入 GELU；
- 八个 Transolver block 均保持 256 维隐藏状态，不再让最后一层承担旧任务输出；
- 新增 `LayerNorm + Linear(256,C)` 状态增量输出头；
- 当前前向规则为 `prediction=previous_state+predicted_delta`；
- 动态投影和输出头零初始化，初始模型严格等于 persistence baseline
  （持久性基线，即复制上一帧）。

`C` 由 `state_dim` 配置。层流试产计划使用 4 通道 `[Ux,Uy,Uz,p]`，正式 SST
计划使用 6 通道 `[Ux,Uy,Uz,p,k,omega]`。模型构造器目前强制：

```text
geotype = unstructured
space_dim = 3
fun_dim = 11
state_dim > 0
boundary_dim > 0
```

模型已注册到 `models/model_factory.py`，名称为 `DynamicTransolver`。上述实现目前
存在于工作树中，尚未形成正式训练结果。

## 已实现：GeoPT checkpoint 加载与代码验证

真实 `GeoPT_8layers.pt` 的已记录加载结果为：

```text
SHA256：                   c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2
源 checkpoint 张量：      169
加载空间骨干张量：         165
加载参数元素：             3,862,848
```

明确排除原静态任务输出头：

```text
blocks.7.ln_3.weight
blocks.7.ln_3.bias
blocks.7.mlp2.weight
blocks.7.mlp2.bias
```

加载器检查 SHA256、源/目标完整 key 集、张量 shape（形状）、加载后的逐张量相等性
以及新增动态模块的 missing-key（未加载参数）集合。

模型测试覆盖：

- 零初始化时严格等于上一帧；
- 零动态适配器时保持原 GeoPT stem（输入干线）特征；
- 对空间点排列保持 permutation equivariance（排列等变性）；
- 输出头激活后状态和边界路径能够收到梯度；
- checkpoint 精确移植和错误 SHA256 拒绝；
- 四组输入的 shape 校验；
- 静态输入合同和动态维度校验；
- 模型工厂注册。

## 已实现：动态 HDF5 数据层与训练入口

`data_provider/dynamic_cfd.py` 已实现：

- 完整轨迹级 split（数据划分）与 production eligibility（正式训练资格）门禁；
- HDF5 的 14 个必需数组、shape、有限值、SDF/mask/法向/壁速语义和 SST
  `k/omega>0` 校验；
- manifest 真实文件 SHA256 核对和重复轨迹泄漏拒绝；
- 只从训练轨迹计算 `U/p/log(k)/log(omega)` 归一化统计；
- 固定 point bank（点库）的确定性嵌套子集；
- 一步 Dataset 以及共同流体、新暴露流体和下一帧固体点的 mask 规则。

`dynamic_cfd/training.py` 与 `scripts/train_dynamic_cfd_v0.py` 已实现：

- 加权 mask MSE（均方误差）和一步 teacher forcing（教师强制）训练；
- GeoPT 预训练初始化与 from-scratch（从头训练）入口；
- 每个 epoch 的训练/验证误差、墙钟时间和累计时间 CSV；
- 最佳 checkpoint、固定步数验证 rollout 和完整测试轨迹 rollout；
- persistence baseline（持久性基线）、逐状态通道误差和逐时间步误差；
- 合成 HDF5 的端到端 forward/backward/checkpoint/rollout 测试。

`dynamic_cfd/production.py` 与 `scripts/validate_dynamic_cfd_dataset.py` 在正式训练前
强制检查 12/12 条 SST 轨迹、8/2/2 划分、每台机器人 4/1/1、CFD 门禁、文件哈希、
250k 固定点库和共享归一化尺度。正式训练入口会调用同一门禁，不能绕过。

代码级验证入口为：

```bash
cd /essfs10/daishibo/workspaces/geopt-dynamic-cfd

/Node10_nvme/iat2/miniconda3/envs/py311/bin/python \
  -m unittest discover -v

/Node10_nvme/iat2/miniconda3/envs/py311/bin/python \
  scripts/validate_dynamic_cfd_dataset.py --manifest /path/to/manifest.json

CUDA_VISIBLE_DEVICES=0 \
/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python \
  scripts/smoke_dynamic_transolver_v0.py \
  --checkpoint /essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt \
  --device cuda
```

本轮最终 CPU 集成审计位于：

```text
/essfs10/daishibo/data/geopt_dynamic_cfd_runs/20260803_v0_integrated_cpu_validation_v5
```

结果为 26 项测试通过；真实 GeoPT 权重在 4096 点、6 通道输入上完成前向和反向，
精确加载 165/169 个张量，初始 persistence 最大绝对误差为 0。A800 设备可见性已
确认，但本轮模型 CUDA smoke 因执行授权未完成，不能标记为已通过。

## 尚未实现：不能提前宣称完成的部分

以下部分仍是计划，不是当前代码或数据成果：

- OpenFOAM 帧到固定空间点库的正式 exporter（导出器）；
- 真实 CFD 上的 100 步及完整周期误差、收敛曲线和三维误差图；
- motion/link token（运动/连杆令牌）、cross-attention（交叉注意力）和 persistent
  latent（持久隐状态）；
- 通过全部门禁的 3 条层流试产和 12 条正式 SST 动态 CFD 轨迹。

已有 legacy 1 秒 H1 链是 `diagnostic_only=true`，Strict-V2 也只有短区间通过。
二者均未达到 `training_eligible=true`，不得用于动态泛化精度结论。

## 下一阶段固定验收顺序

1. 生成 3 条层流试产轨迹，打通 `CFD -> HDF5 -> Dataset -> forward -> backward
   -> rollout`，完成单 batch 过拟合。
2. 通过网格、近壁层、初始化、时间步和 1 ms/2 ms 姿态间隔门禁后，生成 H1/G1
   各 6 条正式 SST 轨迹。
3. 只有 12/12 轨迹、哈希链和完整轨迹无泄漏检查全部通过，才启动正式训练。
4. 在固定的 8/2/2 轨迹划分上比较 persistence、GeoPT 初始化和 from-scratch
   （从头训练），并报告一步、100 步和完整周期结果。

本阶段只能描述为“动态模型接口和预训练骨干迁移已验证”，不能描述为“动态 CFD
预测已验证”。

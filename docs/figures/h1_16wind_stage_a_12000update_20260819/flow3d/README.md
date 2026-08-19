# 12000-update 3D 流场可视化

来源：`h1_16wind_stage_a_12000_ablation_seed17_v1` 中 balanced 口径的两个
DynamicTransolver checkpoint（GeoPT 与 scratch，seed 17）。

每张图包含：

* 上排：OpenFOAM truth、DynamicTransolver+GeoPT、DynamicTransolver scratch 的
  3D 速度幅值 `|U|` 散点云；
* 下排：两个模型相对 truth 的逐点绝对速度误差。

绘制条件：

* rollout 第 30 步（从每帧真值初始状态开始自回归 30 帧）；
* 250,000 点网格中按 active fluid 节点均匀抽取 40,000 点绘制；
* 3D 视角 `elev=18°, azim=-65°`；
* 四条训练来流速度：2 / 4 / 6 / 8 m/s。

生成脚本：

`/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/scripts/render_h1_12000_flow3d.py`

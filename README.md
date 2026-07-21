# GeoPT for Robotics

该工作区使用 Unitree H1 的闭合表面、OpenFOAM 稳态 RANS 和 GeoPT 预训练骨干，验证固定机器人几何上对未见风速与偏航角的流场泛化。

## 实验定义

- 几何输入：`watertight_alpha_wrap_a1mm_o0p25mm.obj`
- 生产表面：从输入可复现地提取最大闭合部件；两个 1–2 mm 碎片仅保留在诊断报告中
- CFD：OpenFOAM 2412、`simpleFoam`、`kOmegaSST`、共享约 503 万单元网格
- 数据：10 个训练、2 个验证、4 个完全留出的测试风况
- 模型：体场 `[Ux, Uy, Uz, p]` 与表面场 `[p, tau_x, tau_y, tau_z]`
- 对照：GeoPT 预训练初始化和同架构随机初始化，各运行三个种子

GeoPT 官方公开的 `GeoPT_8layers.pt` 是预训练骨干，不是可以直接生成机器人风场的零样本模型。本实验会重新训练四维输出头，并微调整个骨干。

## 环境

```bash
cd /essfs10/daishibo/workspaces/geopt-for-robotics
conda env create -f environment.yml
conda activate geopt-robotics
```

OpenFOAM 命令由配置中的 `/essfs10/daishibo/tools/openfoam2412-conda` 独立加载，不要在 GeoPT Python 环境中手工 source OpenFOAM。

当前机器上也提供了经过完整依赖验证的入口 `./scripts/geopt-robotics`，它使用兼容的现有 Python 环境；无需等待新 Conda 环境即可运行。

## 运行

```bash
geopt-robotics diagnose-geometry
geopt-robotics prepare-cases
geopt-robotics run-cfd --case-id u2_yaw_m20
geopt-robotics run-cfd-matrix --workers 4
geopt-robotics export-dataset --case-id u2_yaw_m20
geopt-robotics train
geopt-robotics evaluate
geopt-robotics plot-comparison --task volume --case-id u3_yaw_m10
geopt-robotics plot-comparison --task surface --case-id u3_yaw_m10
geopt-robotics report
```

未安装 console script 时，将上述 `geopt-robotics` 替换为 `./scripts/geopt-robotics`。

所有新产物写入 `/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2`。H1 机体前向定义为 `+x`，偏航角表示风的来源方向，因此零偏航的 OpenFOAM 来流速度是 `(-U, 0, 0)`。CFD case 通过联合收敛标准后才允许导出；成功重建最终场后默认清理分区目录。

## 静态稳态高保真流程

高保真配置为 `configs/h1_a1mm_16wind_steady_hifi.yaml`，默认无地面，并预留移动地面接口。零偏航来流沿 `-x`，尾流细化区也沿 `-x`。

```bash
export GEOPT_ROBOTICS_CONFIG="$PWD/configs/h1_a1mm_16wind_steady_hifi.yaml"
scripts/geopt-robotics diagnose-geometry
scripts/geopt-robotics build-mesh --level coarse --prepare-only
scripts/geopt-robotics build-mesh --level medium --prepare-only
scripts/geopt-robotics build-mesh --level fine --prepare-only
```

去掉 `--prepare-only` 才会实际运行 `snappyHexMesh`。构建并通过 medium 网格后，`run-pilot` 执行 `3 m/s, 0°` 方向验收。粗、中、细网格的代表工况指标写入 `grid_study/{coarse,medium,fine}.json` 后运行 `grid-study`；只有网格研究通过，`prepare-cases` 才会生成 16 个生产算例。

```bash
scripts/geopt-robotics run-pilot
scripts/geopt-robotics grid-study
scripts/geopt-robotics prepare-cases
scripts/geopt-robotics run-cfd-matrix --workers 1
scripts/geopt-robotics quality-report
```

## 验证

```bash
pytest -q
```

最终报告位于运行目录的 `REPORT_ZH.md`，机器可读汇总位于 `metrics/summary.json`。

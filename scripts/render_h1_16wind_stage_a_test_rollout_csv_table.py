#!/usr/bin/env python3
"""Render the per-step model-vs-persistence CSV as readable table images."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
OUTPUT = ROOT / "docs/figures/h1_16wind_stage_a_3000update_20260818"
CSV_PATH = OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_per_step.csv"
MAX_STEPS = 30
MODELS = {
    "dynamic_geopt": "DynamicTransolver+GeoPT",
    "dynamic_scratch": "DynamicTransolver scratch",
    "mgn_knn": "MGN-kNN",
    "sdf_gns": "SDF-GNS",
}
FONT_CANDIDATES = (
    ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)


def configure_font() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("NotoSansCJKsc-Regular.otf was not found")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})


def render_model_table(model: str, label: str, rows_by_wind: dict[str, dict[int, tuple[float, float]]]) -> None:
    winds = ["h1_u3_yaw_m10", "h1_u3_yaw_p10", "h1_u7_yaw_m10", "h1_u7_yaw_p10"]
    columns = ["rollout step"]
    for wind in winds:
        columns.extend([f"{wind}\n模型", f"{wind}\npersistence"])
    cell_text = []
    row_colors = []
    for step in range(1, MAX_STEPS + 1):
        row = [str(step)]
        for wind in winds:
            model_value, persistence_value = rows_by_wind[wind][step]
            row.extend([f"{model_value:.4f}", f"{persistence_value:.4f}"])
        cell_text.append(row)
        row_colors.append("#F4F6F8" if step % 2 else "#FFFFFF")

    figure, axis = plt.subplots(figsize=(15.5, 11.0))
    axis.axis("off")
    table = axis.table(
        cellText=cell_text,
        colLabels=columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.0)
    table.scale(1.0, 1.25)
    for (row_index, column_index), cell in table.get_celld().items():
        if row_index == 0:
            cell.set_facecolor("#DDE3EA")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor(row_colors[row_index - 1])
        cell.set_edgecolor("#C7CDD4")
        cell.set_linewidth(0.6)
    axis.set_title(
        f"{label}（seed 17）test rollout 前 {MAX_STEPS} 帧：模型 vs persistence 逐步 MSE\n"
        "weighted masked MSE，归一化状态空间",
        fontsize=14, fontweight="bold", pad=18,
    )
    figure.savefig(OUTPUT / f"stage_a_3000update_test_rollout_first30_csv_table_{model}_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / f"stage_a_3000update_test_rollout_first30_csv_table_{model}_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    configure_font()
    rows = list(csv.DictReader(CSV_PATH.open(newline="", encoding="utf-8")))
    data: dict[str, dict[str, dict[int, tuple[float, float]]]] = {
        model: {} for model in MODELS
    }
    for row in rows:
        step = int(row["rollout_step"])
        if step > MAX_STEPS:
            continue
        data[row["model"]].setdefault(row["trajectory_id"], {})[step] = (
            float(row["model_per_step_mse"]),
            float(row["persistence_per_step_mse"]),
        )
    for model, label in MODELS.items():
        render_model_table(model, label, data[model])

    manifest_path = OUTPUT / "stage_a_3000update_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        figures = payload.setdefault("figures", [])
        for model in MODELS:
            name = f"stage_a_3000update_test_rollout_first30_csv_table_{model}_zh.png"
            if name not in figures:
                figures.append(name)
        figures.sort()
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("csv table images written for", ", ".join(MODELS))


if __name__ == "__main__":
    main()

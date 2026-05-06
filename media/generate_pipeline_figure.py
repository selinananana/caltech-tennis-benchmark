"""
Generates media/pipeline.png — the Caltech Tennis Benchmark evaluation pipeline figure.

Run from the repo root:
    python media/generate_pipeline_figure.py
"""

import matplotlib.colors as mc
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

OUT_PATH = Path(__file__).parent / "pipeline.png"


def hex_to_light(hex_color: str, alpha: float = 0.12):
    r, g, b = mc.to_rgb(hex_color)
    return (1 - alpha * (1 - r), 1 - alpha * (1 - g), 1 - alpha * (1 - b), 1.0)


# --- Layout constants -------------------------------------------------------
FIG_W = 7.5
FIG_H = 10.5
BOX_W = 5.6
BOX_H = 1.15
GAP   = 0.52
LEFT  = (FIG_W - BOX_W) / 2
TOP_MARGIN = 0.55

STAGES = [
    {
        "title": "Dataset",
        "body": "Multi-view tennis court recordings\ncaptured from overlapping camera angles",
        "color": "#4472C4",
    },
    {
        "title": "Timestamp Extraction  &  Camera Calibration",
        "body": "Per-frame timestamps and camera extrinsics (R, T)\nvia court-corner PnP calibration",
        "color": "#70AD47",
    },
    {
        "title": "Model Inference",
        "body": "Monocular 3D human pose estimation\non 500-frame overlapping chunks per video",
        "color": "#ED7D31",
    },
    {
        "title": "Chunk Fusion",
        "body": "Merge overlapping chunks into a single\nworld-coordinate trajectory per video",
        "color": "#7030A0",
    },
    {
        "title": "Multi-View Alignment",
        "body": "Procrustes alignment across overlapping\ncamera views to a shared world frame",
        "color": "#C00000",
    },
    {
        "title": "Metrics  &  Analysis",
        "body": "Cross-view 3D pose consistency metrics\nand cross-model comparative evaluation",
        "color": "#00897B",
    },
]

N = len(STAGES)

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")

ax.text(
    FIG_W / 2,
    FIG_H - TOP_MARGIN / 2,
    "Caltech Tennis Benchmark — Evaluation Pipeline",
    ha="center", va="center",
    fontsize=13, fontweight="bold", color="#1a1a1a",
)

box_tops = [FIG_H - TOP_MARGIN - i * (BOX_H + GAP) for i in range(N)]

ARROW_KW = dict(
    arrowstyle="->,head_width=0.25,head_length=0.15",
    color="#666666",
    lw=1.4,
)

for i, stage in enumerate(STAGES):
    y_top = box_tops[i]
    y_bot = y_top - BOX_H
    y_mid = (y_top + y_bot) / 2
    x_mid = LEFT + BOX_W / 2
    color = stage["color"]

    rect = FancyBboxPatch(
        (LEFT, y_bot), BOX_W, BOX_H,
        boxstyle="round,pad=0.04",
        linewidth=2,
        edgecolor=color,
        facecolor=hex_to_light(color),
        zorder=2,
    )
    ax.add_patch(rect)

    badge_x = LEFT + 0.30
    badge_y = y_mid
    circle = plt.Circle((badge_x, badge_y), 0.17, color=color, zorder=3)
    ax.add_patch(circle)
    ax.text(
        badge_x, badge_y, str(i + 1),
        ha="center", va="center",
        fontsize=9, fontweight="bold", color="white", zorder=4,
    )

    text_x = badge_x + 0.17 + 0.22
    ax.text(
        text_x, y_mid + 0.20,
        stage["title"],
        ha="left", va="center",
        fontsize=10.5, fontweight="bold", color="#1a1a1a", zorder=3,
    )
    ax.text(
        text_x, y_mid - 0.22,
        stage["body"],
        ha="left", va="center",
        fontsize=9.0, color="#444444", linespacing=1.4, zorder=3,
    )

    if i < N - 1:
        ax.annotate(
            "",
            xy=(x_mid, box_tops[i + 1]),
            xytext=(x_mid, y_bot),
            arrowprops=ARROW_KW,
            zorder=1,
        )

fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT_PATH}")

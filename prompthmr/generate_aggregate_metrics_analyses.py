"""
Generate aggregate metrics analyses across all fused video pairs in an output directory.

Reads error_analysis_dict.json (two-camera fusion output) from each video pair sub-folder
and produces:
  (1) Per-video-set metrics table
  (2) Per-frame metrics table
  (3) Joint error correlation matrix (pooled across all videos)
  (4) Pose error by court position heatmap (pooled)
  (5) Pose distribution heatmap (pooled)

Usage:
    cd /path/to/caltech-tennis-benchmark/prompthmr
    python generate_aggregate_metrics_analyses.py \\
        --output_base_dir temp_frames/march_1/mini_two_camera_fusion

    # Skip loading world4d_fused.pkl (faster, skips court heatmaps):
    python generate_aggregate_metrics_analyses.py \\
        --output_base_dir temp_frames/march_1/mini_two_camera_fusion \\
        --skip_pkl
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import pickle
import joblib
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from scipy.stats import binned_statistic_2d

from utils.plots_and_pdf_analysis import (
    analyze_joint_error_correlations,
    draw_tennis_court_lines,
    COURT_LENGTH,
    COURT_WIDTH,
    FIGURE_SIZE,
)

COURT_BORDER = 4.0
PELVIS_IDX = 8  # pelvis joint index in joints_world (25-joint format)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_video_pairs(output_base_dir: Path):
    """
    Walk output_base_dir for error_analysis_dict.json files.

    Expected layout:
        output_base_dir / {video_folder} / {cam1}__{cam2} / error_analysis_dict.json

    Returns list of (video_folder_name, cam_pair_name, json_path, pkl_path).
    pkl_path is the expected world4d_fused.pkl path (may not exist).
    """
    results = []
    for json_path in sorted(output_base_dir.rglob("error_analysis_dict.json")):
        # Skip anything inside aggregate_analysis/
        if "aggregate_analysis" in str(json_path):
            continue
        cam_pair_dir = json_path.parent
        video_folder_dir = cam_pair_dir.parent
        if video_folder_dir == output_base_dir:
            # Flat layout: output_base_dir/{video_folder}/error_analysis_dict.json
            results.append((
                cam_pair_dir.name,
                cam_pair_dir.name,
                json_path,
                cam_pair_dir / "world4d_fused.pkl",
            ))
        else:
            # Nested layout: output_base_dir/{video_folder}/{cam1}__{cam2}/error_analysis_dict.json
            results.append((
                video_folder_dir.name,
                cam_pair_dir.name,
                json_path,
                cam_pair_dir / "world4d_fused.pkl",
            ))
    return results


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------

def load_error_dict(json_path: Path):
    try:
        with open(json_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [WARN] Failed to load {json_path}: {e}")
        return None


def extract_per_video_metrics(error_dict: dict) -> dict:
    """
    Extract scalar summary metrics (Task 1).
    Returns dict: trans_l2, pose_l2, mpjpe, pa_mpjpe, foot_skating, stability,
                  pose_flickering, foot_vel_consistency, foot_ht_consistency.
    """
    out = {}
    summary = error_dict.get("summary_camera_vs_fused", {})
    for key in ("trans_l2", "pose_l2", "mpjpe", "pa_mpjpe"):
        val = summary.get(key)
        out[key] = float(val) if val is not None and not _is_nan(val) else None

    try:
        out["foot_skating"] = float(error_dict["physics_foot_skating"]["fused"]["skating_mean"])
    except (KeyError, TypeError, ValueError):
        out["foot_skating"] = None

    try:
        out["stability"] = float(error_dict["physics_stability"]["fused"]["stability_mean"])
    except (KeyError, TypeError, ValueError):
        out["stability"] = None

    try:
        frag = error_dict.get("fragmentation", {})
        sw1 = frag.get("naive_switch_cam1", 0) or 0
        sw2 = frag.get("naive_switch_cam2", 0) or 0
        out["pose_flickering"] = float(sw1 + sw2)
    except (KeyError, TypeError, ValueError):
        out["pose_flickering"] = None

    try:
        cvc = error_dict.get("cross_view_consistency", {})
        fvc = cvc.get("foot_velocity_consistency")
        out["foot_vel_consistency"] = float(fvc) if fvc is not None and not _is_nan(fvc) else None
    except (KeyError, TypeError, ValueError):
        out["foot_vel_consistency"] = None

    try:
        cvc = error_dict.get("cross_view_consistency", {})
        fhc = cvc.get("foot_height_consistency")
        out["foot_ht_consistency"] = float(fhc) if fhc is not None and not _is_nan(fhc) else None
    except (KeyError, TypeError, ValueError):
        out["foot_ht_consistency"] = None

    return out


def extract_per_frame_arrays(error_dict: dict) -> dict:
    """
    Extract per-frame metric lists (Task 2).
    Returns dict: each key maps to a flat list of valid floats.
    """
    out = {k: [] for k in ("trans_l2", "pose_l2", "mpjpe", "pa_mpjpe", "foot_skating", "stability")}

    try:
        mfpe = error_dict["camera_vs_fused_errors"]["mean_fused_pose_error"]
        for key in ("trans_l2", "pose_l2", "mpjpe", "pa_mpjpe"):
            for v in mfpe.get(key, []):
                if v is not None and not _is_nan(v):
                    out[key].append(float(v))
    except (KeyError, TypeError):
        pass

    for physics_key, out_key in [
        ("physics_foot_skating", "foot_skating"),
        ("physics_stability", "stability"),
    ]:
        sub_key = "skating_per_frame" if physics_key == "physics_foot_skating" else "stability_per_frame"
        try:
            spf = np.array(error_dict[physics_key]["fused"][sub_key], dtype=float)
            # shape (T, max_people); zeros = no person
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spf[spf == 0.0] = np.nan
                per_frame = np.nanmean(spf, axis=1)
            for v in per_frame:
                if not np.isnan(v):
                    out[out_key].append(float(v))
        except (KeyError, TypeError, ValueError):
            pass

    return out


def extract_per_joint_errors(error_dict: dict) -> list:
    """
    Extract per-joint error arrays for joint correlation (Task 3).
    Returns list of np.ndarray, each shape (N_people, 25).
    Compatible with analyze_joint_error_correlations().
    """
    results = []
    try:
        for frame_entry in error_dict["errors_fused"]["per_joint_l2_procrustes"]:
            if not frame_entry:
                continue
            arr = np.array(frame_entry, dtype=float)
            if arr.ndim == 1 and arr.shape[0] == 25:
                arr = arr[np.newaxis, :]
            if arr.ndim == 2 and arr.shape[1] == 25 and arr.size > 0:
                results.append(arr)
    except (KeyError, TypeError, ValueError):
        pass
    return results


def extract_court_data(world4d_fused: dict, error_dict: dict):
    """
    Extract court positions and per-frame errors for Tasks 4 and 5.

    Returns:
        dist_x, dist_y  — all (x, y) positions for Task 5
        err_x, err_y, err_vals — positions + pose_l2_procrustes error for Task 4
    """
    # Build frame_idx -> error lookup
    frame_to_error = {}
    try:
        ef = error_dict["errors_fused"]
        has_match = ef.get("has_match", [])
        err_list = ef.get("pose_l2_procrustes_mean", [])
        for i, fidx in enumerate(ef["frame_idx"]):
            if i < len(has_match) and has_match[i] and i < len(err_list):
                v = err_list[i]
                if v is not None and not _is_nan(v):
                    frame_to_error[fidx] = float(v)
    except (KeyError, TypeError):
        pass

    dist_x, dist_y = [], []
    err_x, err_y, err_vals = [], [], []

    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]
        positions = _get_xy_positions(frame)
        if not positions:
            continue

        for x, y in positions:
            dist_x.append(x)
            dist_y.append(y)

        if frame_idx in frame_to_error:
            e = frame_to_error[frame_idx]
            for x, y in positions:
                err_x.append(x)
                err_y.append(y)
                err_vals.append(e)

    return (
        np.array(dist_x, dtype=float), np.array(dist_y, dtype=float),
        np.array(err_x, dtype=float), np.array(err_y, dtype=float),
        np.array(err_vals, dtype=float),
    )


def _get_xy_positions(frame: dict) -> list:
    """Extract list of (x, y) tuples for all people in a world4d frame."""
    if "trans_world" in frame and frame["trans_world"] is not None:
        trans = frame["trans_world"]
        if hasattr(trans, "numpy"):
            trans = trans.numpy()
        trans = np.asarray(trans, dtype=float)
        if trans.ndim == 1:
            trans = trans[np.newaxis, :]
        return [(trans[i, 0], trans[i, 1]) for i in range(trans.shape[0])]

    if "joints_world" in frame and len(frame.get("joints_world", [])) > 0:
        joints = frame["joints_world"]
        if hasattr(joints, "numpy"):
            joints = joints.numpy()
        joints = np.asarray(joints, dtype=float)
        if joints.ndim == 2:
            return [(joints[PELVIS_IDX, 0], joints[PELVIS_IDX, 1])]
        if joints.ndim == 3:
            return [(joints[i, PELVIS_IDX, 0], joints[i, PELVIS_IDX, 1]) for i in range(joints.shape[0])]

    return []


def _is_nan(v):
    try:
        return float(v) != float(v)  # NaN != NaN
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(values: list) -> dict:
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return {"mean": None, "median": None, "std": None, "p90": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "p90": float(np.percentile(arr, 90)),
        "n": int(arr.size),
    }


# ---------------------------------------------------------------------------
# Metric column definitions
# ---------------------------------------------------------------------------

METRIC_COLS = [
    ("trans_l2",     "Trans L2 (m)"),
    ("pose_l2",      "Pose L2 (m)"),
    ("mpjpe",        "MPJPE (m)"),
    ("pa_mpjpe",     "PA-MPJPE (m)"),
    ("foot_skating", "Foot Skating"),
    ("stability",    "Stability (m)"),
]

# Extra columns shown only in the per-video table (no per-frame equivalent).
PER_VIDEO_ONLY_COLS = [
    ("pose_flickering",      "Pose Flicker\n(# switches)"),
    ("foot_vel_consistency", "Foot Vel.\nConsist. (m/s)"),
    ("foot_ht_consistency",  "Foot Ht.\nConsist. (m)"),
]


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{float(v):.4f}"


def _folder_stats(rows: list, cols=None) -> dict:
    """Return mean and std per metric key."""
    if cols is None:
        cols = METRIC_COLS
    out = {}
    for key, _ in cols:
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = {"mean": float(np.mean(vals)) if vals else None,
                    "std":  float(np.std(vals))  if len(vals) > 1 else None}
    return out


def _folder_avg(rows: list, cols=None) -> dict:
    stats = _folder_stats(rows, cols)
    return {k: v["mean"] for k, v in stats.items()}


def _fmt_mean_std(stats_dict: dict, key: str) -> str:
    s = stats_dict.get(key, {})
    mean, std = s.get("mean"), s.get("std")
    if mean is None:
        return "N/A"
    if std is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


# ---------------------------------------------------------------------------
# Figure 1: per-video-set table (Task 1)
# ---------------------------------------------------------------------------

def create_per_video_table_figure(per_video_rows: list):
    all_cols = METRIC_COLS + PER_VIDEO_ONLY_COLS
    col_headers = ["Video Folder", "Camera Pair"] + [lbl for _, lbl in all_cols]

    groups = defaultdict(list)
    for row in per_video_rows:
        groups[row["video_folder"]].append(row)

    cell_text, row_colors = [], []
    PAIR_BG  = "#ffffff"
    AVG_BG   = "#d0e8ff"
    GRAND_BG = "#ffd700"

    for folder in sorted(groups.keys()):
        rows = groups[folder]
        for r in rows:
            cell_text.append(
                [folder, r["cam_pair"]] + [_fmt(r.get(k)) for k, _ in all_cols]
            )
            row_colors.append([PAIR_BG] * len(col_headers))

        fstats = _folder_stats(rows, all_cols)
        cell_text.append(
            [f"  ↳ avg ({len(rows)} pairs)", ""] + [_fmt_mean_std(fstats, k) for k, _ in all_cols]
        )
        row_colors.append([AVG_BG] * len(col_headers))

    grand_stats = _folder_stats(per_video_rows, all_cols)
    cell_text.append(
        [f"OVERALL AVG ({len(per_video_rows)} pairs)", ""] + [_fmt_mean_std(grand_stats, k) for k, _ in all_cols]
    )
    row_colors.append([GRAND_BG] * len(col_headers))

    n_rows = len(cell_text)
    n_cols = len(col_headers)
    fig_h = max(5, n_rows * 0.55 + 2.5)
    fig_w = max(22, n_cols * 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_headers,
        cellLoc="center",
        loc="center",
        cellColours=row_colors,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.5)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c5f9e")
            cell.set_text_props(color="white", weight="bold")
        elif col == 0:
            cell.set_text_props(weight="bold")

    ax.set_title(
        f"Per-Video-Set Metrics  |  {len(groups)} video folders, {len(per_video_rows)} camera pairs",
        fontsize=13, weight="bold", pad=12,
    )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: per-frame table (Task 2)
# ---------------------------------------------------------------------------

def create_per_frame_table_figure(per_frame_stats: dict, n_videos: int):
    col_headers = ["Metric", "Mean", "Median", "Std Dev", "90th Pct", "N Frames"]
    cell_text = []
    for key, lbl in METRIC_COLS:
        s = per_frame_stats.get(key, {})
        cell_text.append([
            lbl,
            _fmt(s.get("mean")),
            _fmt(s.get("median")),
            _fmt(s.get("std")),
            _fmt(s.get("p90")),
            f"{s.get('n', 0):,}",
        ])

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_headers,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.0)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2c5f9e")
            cell.set_text_props(color="white", weight="bold")
        elif col == 0:
            cell.set_text_props(weight="bold")

    ax.set_title(
        f"Per-Frame Average Metrics  |  pooled across {n_videos} video pairs",
        fontsize=13, weight="bold", pad=12,
    )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: joint correlation matrix (Task 3)
# ---------------------------------------------------------------------------

def plot_aggregate_joint_correlation(all_pj_error_arrays: list, n_videos: int):
    if not all_pj_error_arrays:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No per-joint error data available", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    result = analyze_joint_error_correlations(
        all_pj_error_arrays,
        title_prefix=f"Aggregate ({n_videos} videos) — ",
    )
    # Returns (figures_list, corr_matrix, joint_names) or ([], None, None)
    figures_list = result[0]
    if not figures_list:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "Not enough data for correlation matrix", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    # First figure in the list is the correlation heatmap
    _, heatmap_fig = figures_list[0]
    return heatmap_fig


# ---------------------------------------------------------------------------
# Figure 4: pose error by court position (Task 4)
# ---------------------------------------------------------------------------

def plot_aggregate_pose_error_heatmap(x, y, errors, title: str, bins: int = 30):
    if len(x) == 0:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No court position + error data available", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    errors = np.asarray(errors, dtype=float)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_facecolor("#2d5016")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, _, _, _ = binned_statistic_2d(
            x, y, errors,
            statistic="mean",
            bins=bins,
            range=[
                [-COURT_BORDER, COURT_LENGTH + COURT_BORDER],
                [-COURT_BORDER, COURT_WIDTH + COURT_BORDER],
            ],
        )
        count, _, _, _ = binned_statistic_2d(
            x, y, errors,
            statistic="count",
            bins=bins,
            range=[
                [-COURT_BORDER, COURT_LENGTH + COURT_BORDER],
                [-COURT_BORDER, COURT_WIDTH + COURT_BORDER],
            ],
        )
    stat[count < 5] = np.nan

    extent = [-COURT_BORDER, COURT_LENGTH + COURT_BORDER,
              -COURT_BORDER, COURT_WIDTH + COURT_BORDER]
    im = ax.imshow(
        stat.T, extent=extent, origin="lower",
        cmap="coolwarm", aspect="auto", alpha=0.85,
        vmin=0.01,
        vmax=0.25,
    )
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Mean Pose L2 Error (m)", fontsize=11)

    draw_tennis_court_lines(ax, line_color="white", line_width=2, alpha=0.9)
    ax.add_patch(Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                            fill=False, edgecolor="white", linewidth=3, alpha=1.0, zorder=5))

    ax.set_xlim(-COURT_BORDER, COURT_LENGTH + COURT_BORDER)
    ax.set_ylim(-COURT_BORDER, COURT_WIDTH + COURT_BORDER)
    ax.set_xlabel("Court Length — world coord [0] (m)", fontsize=12)
    ax.set_ylabel("Court Width — world coord [1] (m)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(np.arange(-COURT_BORDER, COURT_LENGTH + COURT_BORDER + 1, 2))
    ax.set_yticks(np.arange(-COURT_BORDER, COURT_WIDTH + COURT_BORDER + 1, 2))

    print(f"    {len(x)} positions | error [{errors.min():.4f}, {errors.max():.4f}] m | mean {errors.mean():.4f} m")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: pose distribution (Task 5)
# ---------------------------------------------------------------------------

def plot_aggregate_pose_distribution(x, y, title: str, bins: int = 50):
    if len(x) == 0:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No court position data available", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_facecolor("#2d5016")

    heatmap, _, _ = np.histogram2d(
        x, y,
        bins=bins,
        range=[
            [-COURT_BORDER, COURT_LENGTH + COURT_BORDER],
            [-COURT_BORDER, COURT_WIDTH + COURT_BORDER],
        ],
    )
    extent = [-COURT_BORDER, COURT_LENGTH + COURT_BORDER,
              -COURT_BORDER, COURT_WIDTH + COURT_BORDER]
    im = ax.imshow(heatmap.T, extent=extent, origin="lower",
                   cmap="hot", aspect="auto", alpha=0.8)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Frame Count", fontsize=11)

    draw_tennis_court_lines(ax, line_color="white", line_width=2, alpha=0.9)
    ax.add_patch(Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                            fill=False, edgecolor="white", linewidth=3, alpha=1.0, zorder=5))

    ax.set_xlim(-COURT_BORDER, COURT_LENGTH + COURT_BORDER)
    ax.set_ylim(-COURT_BORDER, COURT_WIDTH + COURT_BORDER)
    ax.set_xlabel("Court Length — world coord [0] (m)", fontsize=12)
    ax.set_ylabel("Court Width — world coord [1] (m)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(np.arange(-COURT_BORDER, COURT_LENGTH + COURT_BORDER + 1, 2))
    ax.set_yticks(np.arange(-COURT_BORDER, COURT_WIDTH + COURT_BORDER + 1, 2))

    print(f"    {len(x)} total positions")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Extraction helpers for new figures
# ---------------------------------------------------------------------------

def extract_shape_consistency(error_dict: dict):
    """
    Returns (beta_vals, vertex_vals) — one float per PID — or ([], []).
    beta_vals: list of shape_beta_consistency[pid] floats
    vertex_vals: list of shape_vertex_consistency[pid]['mean_l2_world'] floats
    """
    beta_vals, vertex_vals = [], []
    try:
        sbc = error_dict.get("shape_beta_consistency", {})
        svc = error_dict.get("shape_vertex_consistency", {})
        for pid in sbc:
            bv = sbc[pid]
            if bv is not None and not _is_nan(bv):
                beta_vals.append(float(bv))
        for pid in svc:
            v = svc[pid]
            if isinstance(v, dict):
                mlw = v.get("mean_l2_world")
            else:
                mlw = None
            if mlw is not None and not _is_nan(mlw):
                vertex_vals.append(float(mlw))
    except (KeyError, TypeError, AttributeError):
        pass
    return beta_vals, vertex_vals


def extract_physics_pair(error_dict: dict):
    """
    Returns (stab_mean, skate_mean) scalars or (None, None).
    Uses fused physics metrics.
    """
    stab, skate = None, None
    try:
        stab = float(error_dict["physics_stability"]["fused"]["stability_mean"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        skate = float(error_dict["physics_foot_skating"]["fused"]["skating_mean"])
    except (KeyError, TypeError, ValueError):
        pass
    return stab, skate


def extract_depth_normalized_trans(error_dict: dict):
    """
    Returns list of trans_l2 / avg_depth_m values where both are valid floats > 0.
    """
    normed = []
    try:
        mfpe = error_dict["camera_vs_fused_errors"]["mean_fused_pose_error"]
        trans_list = mfpe.get("trans_l2", [])
        depth_list = mfpe.get("avg_depth_m", [])
        for t, d in zip(trans_list, depth_list):
            if (t is not None and not _is_nan(t) and
                    d is not None and not _is_nan(d) and float(d) > 0):
                normed.append(float(t) / float(d))
    except (KeyError, TypeError):
        pass
    return normed


# ---------------------------------------------------------------------------
# Figure 6: shape consistency scatter (per PID, pooled across video pairs)
# ---------------------------------------------------------------------------

def create_shape_consistency_figure(all_beta: list, all_vertex: list, n_videos: int):
    """Scatter: x = beta consistency, y = vertex consistency (mean_l2_world)."""
    fig, ax = plt.subplots(figsize=(7, 6))

    if not all_beta or not all_vertex:
        ax.text(0.5, 0.5, "No shape consistency data available",
                ha="center", va="center", fontsize=13)
        ax.axis("off")
        ax.set_title("Shape Consistency (per PID)", fontsize=13, weight="bold")
        plt.tight_layout()
        return fig

    n = min(len(all_beta), len(all_vertex))
    betas = np.array(all_beta[:n])
    verts = np.array(all_vertex[:n])

    ax.scatter(betas, verts, alpha=0.5, s=30, color="#2c5f9e", edgecolors="none")

    # mean ± std cross-hair
    ax.axvline(float(np.mean(betas)), color="#e05c1a", linestyle="--", linewidth=1.2,
               label=f"mean β={np.mean(betas):.4f}")
    ax.axhline(float(np.mean(verts)), color="#1a8e1a", linestyle="--", linewidth=1.2,
               label=f"mean v={np.mean(verts):.4f}")

    ax.set_xlabel("Shape Beta Consistency (L2)", fontsize=12)
    ax.set_ylabel("Shape Vertex Consistency — mean L2 world (m)", fontsize=12)
    ax.set_title(
        f"Shape Consistency per PID  |  {n} PIDs across {n_videos} video pairs",
        fontsize=12, weight="bold",
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 7: stability vs skating scatter (one point per video pair)
# ---------------------------------------------------------------------------

def create_stability_skating_figure(pair_labels: list, stab_vals: list,
                                    skate_vals: list, n_videos: int):
    """Scatter: x = stability_mean, y = skating_mean, one point per video pair."""
    fig, ax = plt.subplots(figsize=(8, 6))

    valid = [(lbl, s, sk) for lbl, s, sk in zip(pair_labels, stab_vals, skate_vals)
             if s is not None and sk is not None]

    if not valid:
        ax.text(0.5, 0.5, "No stability / foot-skating data available",
                ha="center", va="center", fontsize=13)
        ax.axis("off")
        ax.set_title("Stability vs Foot Skating", fontsize=13, weight="bold")
        plt.tight_layout()
        return fig

    lbls, ss, sks = zip(*valid)
    ss  = np.array(ss,  dtype=float)
    sks = np.array(sks, dtype=float)

    ax.scatter(ss, sks, s=60, color="#2c5f9e", edgecolors="black", linewidths=0.5, zorder=3)
    for lbl, sx, sky in zip(lbls, ss, sks):
        ax.annotate(lbl, (sx, sky), fontsize=6, alpha=0.6,
                    xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel("Stability Mean (m)", fontsize=12)
    ax.set_ylabel("Foot Skating Mean (m)", fontsize=12)
    ax.set_title(
        f"Stability vs Foot Skating  |  {len(valid)} video pairs",
        fontsize=12, weight="bold",
    )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 8: depth-normalized translation error histogram
# ---------------------------------------------------------------------------

def create_depth_normalized_hist_figure(all_normed: list, n_videos: int):
    """Histogram of trans_l2 / avg_depth_m across all frames and video pairs."""
    fig, ax = plt.subplots(figsize=(8, 5))

    if not all_normed:
        ax.text(0.5, 0.5, "No avg_depth_m data available\n(re-run fusion to populate this field)",
                ha="center", va="center", fontsize=12)
        ax.axis("off")
        ax.set_title("Depth-Normalized Translation Error", fontsize=13, weight="bold")
        plt.tight_layout()
        return fig

    arr = np.array(all_normed, dtype=float)
    p99 = np.percentile(arr, 99)
    arr_clip = arr[arr <= p99]

    ax.hist(arr_clip, bins=60, color="#2c5f9e", edgecolor="white", linewidth=0.3, alpha=0.85)
    ax.axvline(float(np.mean(arr)), color="#e05c1a", linestyle="--", linewidth=1.5,
               label=f"mean={np.mean(arr):.4f}")
    ax.axvline(float(np.median(arr)), color="#1a8e1a", linestyle=":", linewidth=1.5,
               label=f"median={np.median(arr):.4f}")

    ax.set_xlabel("Trans L2 / Avg Camera Depth (dimensionless)", fontsize=12)
    ax.set_ylabel("Frame Count", fontsize=12)
    ax.set_title(
        f"Depth-Normalized Translation Error  |  {len(arr):,} frames, {n_videos} video pairs",
        fontsize=12, weight="bold",
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# PDF merge helper
# ---------------------------------------------------------------------------

def _merge_pdfs(output_path: Path, input_paths: list):
    """Merge individual PDF files into a single multi-page PDF. Requires pypdf or PyPDF2."""
    try:
        try:
            from pypdf import PdfWriter, PdfReader
        except ImportError:
            from PyPDF2 import PdfWriter, PdfReader

        writer = PdfWriter()
        for p in input_paths:
            if Path(p).exists():
                reader = PdfReader(str(p))
                for page in reader.pages:
                    writer.add_page(page)
        with open(output_path, "wb") as f:
            writer.write(f)
        return True
    except ImportError:
        return False
    except Exception as e:
        print(f"  [WARN] PDF merge failed: {e}")
        return False


# ---------------------------------------------------------------------------
# JSON serializer
# ---------------------------------------------------------------------------

def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _save_json(path: Path, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Aggregate error_analysis_dict.json files across all video pairs."
    )
    parser.add_argument("--output_base_dir", required=True,
                        help="Root directory containing processed video pair folders.")
    parser.add_argument("--output_dir", default=None,
                        help="Where to write outputs (default: output_base_dir/aggregate_analysis).")
    parser.add_argument("--bins", type=int, default=30,
                        help="Bins for court heatmaps (default: 30).")
    parser.add_argument("--skip_pkl", action="store_true",
                        help="Skip loading world4d_fused.pkl (faster; skips Tasks 4 and 5).")
    args = parser.parse_args()

    output_base_dir = Path(args.output_base_dir)
    output_dir = Path(args.output_dir) if args.output_dir else output_base_dir / "aggregate_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AGGREGATE METRICS ANALYSIS")
    print("=" * 70)
    print(f"  Input:    {output_base_dir}")
    print(f"  Output:   {output_dir}")
    print(f"  Skip pkl: {args.skip_pkl}")
    print()

    # Step 1: discover
    pairs = discover_video_pairs(output_base_dir)
    print(f"Found {len(pairs)} video pair(s) with error_analysis_dict.json.\n")
    if not pairs:
        print("Nothing to aggregate. Exiting.")
        return

    # Step 2: accumulate data
    per_video_rows = []
    pooled_frame   = {k: [] for k, _ in METRIC_COLS}
    all_pj_errors  = []       # list of (N_people, 25) arrays
    dist_x, dist_y = [], []   # Task 5: all positions
    err_x, err_y, err_vals = [], [], []  # Task 4
    # New figures
    all_beta_vals, all_vertex_vals = [], []   # Fig 6: shape consistency
    pair_labels_phys, stab_vals, skate_vals = [], [], []  # Fig 7: stability vs skating
    all_normed_trans = []  # Fig 8: depth-normalized trans

    n_loaded = 0
    for video_folder, cam_pair, json_path, pkl_path in pairs:
        print(f"  [{n_loaded+1}/{len(pairs)}] {video_folder} / {cam_pair}")

        edict = load_error_dict(json_path)
        if edict is None:
            continue
        n_loaded += 1

        # Task 1
        vm = extract_per_video_metrics(edict)
        per_video_rows.append({"video_folder": video_folder, "cam_pair": cam_pair, **vm})

        # Task 2
        for key, vals in extract_per_frame_arrays(edict).items():
            pooled_frame[key].extend(vals)

        # Task 3
        all_pj_errors.extend(extract_per_joint_errors(edict))

        # Fig 6: shape consistency
        bv, vv = extract_shape_consistency(edict)
        all_beta_vals.extend(bv)
        all_vertex_vals.extend(vv)

        # Fig 7: stability vs skating
        stab, skate = extract_physics_pair(edict)
        pair_labels_phys.append(f"{video_folder[:12]}\n{cam_pair[:12]}")
        stab_vals.append(stab)
        skate_vals.append(skate)

        # Fig 8: depth-normalized trans
        all_normed_trans.extend(extract_depth_normalized_trans(edict))

        # Tasks 4 + 5
        if not args.skip_pkl:
            if pkl_path.exists():
                try:
                    w4d = joblib.load(str(pkl_path))
                    dx, dy, ex, ey, ev = extract_court_data(w4d, edict)
                    dist_x.extend(dx); dist_y.extend(dy)
                    err_x.extend(ex); err_y.extend(ey); err_vals.extend(ev)
                    del w4d
                except Exception as e:
                    print(f"    [WARN] Failed to load {pkl_path}: {e}")
            else:
                print(f"    [WARN] world4d_fused.pkl not found — skipping court data.")

    print(f"\nLoaded {n_loaded}/{len(pairs)} pairs successfully.")

    # Step 3: compute per-frame stats
    per_frame_stats = {k: compute_stats(v) for k, v in pooled_frame.items()}

    # Step 4: generate figures
    print("\n" + "=" * 70)
    print("Generating figures...")

    print("  [1/8] Per-video-set metrics table")
    fig1 = create_per_video_table_figure(per_video_rows)

    print("  [2/8] Per-frame metrics table")
    fig2 = create_per_frame_table_figure(per_frame_stats, n_loaded)

    print("  [3/8] Joint error correlation matrix")
    fig3 = plot_aggregate_joint_correlation(all_pj_errors, n_loaded)

    if not args.skip_pkl and len(err_x) > 0:
        print("  [4/8] Pose error by court position")
        fig4 = plot_aggregate_pose_error_heatmap(
            err_x, err_y, err_vals,
            title=f"Aggregate Pose Error by Court Position ({n_loaded} video pairs)",
            bins=args.bins,
        )
    else:
        print("  [4/8] Skipping pose error heatmap (no data or --skip_pkl)")
        fig4 = None

    if not args.skip_pkl and len(dist_x) > 0:
        print("  [5/5] Pose distribution on court")
        fig5 = plot_aggregate_pose_distribution(
            dist_x, dist_y,
            title=f"Aggregate Pose Distribution ({n_loaded} video pairs)",
            bins=args.bins,
        )
    else:
        print("  [5/5] Skipping pose distribution (no data or --skip_pkl)")
        fig5 = None

    print("  [6/8] Shape consistency scatter")
    fig6 = create_shape_consistency_figure(all_beta_vals, all_vertex_vals, n_loaded)

    print("  [7/8] Stability vs foot skating scatter")
    fig7 = create_stability_skating_figure(pair_labels_phys, stab_vals, skate_vals, n_loaded)

    print("  [8/8] Depth-normalized translation error histogram")
    fig8 = create_depth_normalized_hist_figure(all_normed_trans, n_loaded)

    # Step 5: save individual PDFs
    print("\n" + "=" * 70)
    print("Saving outputs...")

    individual_pdfs = []

    def _save_fig(fig, filename):
        path = output_dir / filename
        fig.savefig(str(path), format="pdf")
        plt.close(fig)
        individual_pdfs.append(path)
        print(f"  Saved: {filename}")

    _save_fig(fig1, "per_video_metrics.pdf")
    _save_fig(fig2, "per_frame_metrics.pdf")
    _save_fig(fig3, "joint_correlation_matrix.pdf")
    if fig4 is not None:
        _save_fig(fig4, "pose_error_by_court_position.pdf")
    if fig5 is not None:
        _save_fig(fig5, "pose_distribution.pdf")
    _save_fig(fig6, "shape_consistency_scatter.pdf")
    _save_fig(fig7, "stability_skating_scatter.pdf")
    _save_fig(fig8, "depth_normalized_trans_hist.pdf")

    # Save combined report
    report_path = output_dir / "aggregate_metrics_report.pdf"
    ok = _merge_pdfs(report_path, individual_pdfs)
    if ok:
        print(f"  Saved: aggregate_metrics_report.pdf (combined {len(individual_pdfs)} pages)")
    else:
        print("  [INFO] pypdf/PyPDF2 not installed — combined PDF not generated.")
        print("         Install with: pip install pypdf")

    # Save JSON
    _save_json(output_dir / "per_video_metrics.json", {
        "metadata": {"n_video_pairs": n_loaded},
        "rows": per_video_rows,
    })
    print("  Saved: per_video_metrics.json")

    _save_json(output_dir / "per_frame_metrics.json", {
        "metadata": {"n_video_pairs": n_loaded},
        "stats": per_frame_stats,
    })
    print("  Saved: per_frame_metrics.json")

    # Terminal summary
    print("\n" + "=" * 70)
    print(" SUMMARY (per-frame, pooled)")
    print("=" * 70)
    print(f"  Video pairs analyzed: {n_loaded}")
    print(f"  {'Metric':<20} {'Mean':>10} {'Median':>10} {'Std':>10} {'90th Pct':>10} {'N':>8}")
    print(f"  {'─'*20}─{'─'*10}─{'─'*10}─{'─'*10}─{'─'*10}─{'─'*8}")
    for key, lbl in METRIC_COLS:
        s = per_frame_stats[key]
        print(f"  {lbl:<20} {_fmt(s['mean']):>10} {_fmt(s['median']):>10} "
              f"{_fmt(s['std']):>10} {_fmt(s['p90']):>10} {s['n']:>8,}")
    print("=" * 70)
    print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()

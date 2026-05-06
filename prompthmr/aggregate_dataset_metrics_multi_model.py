"""
Cross-model error analysis: compare multi-view consistency metrics across
different pose estimation models (e.g. PromptHMR, GVHMR, WHAM) on the same
shared video pairs.

Usage:
    python aggregate_dataset_metrics_multi_model.py \\
        --model_configs prompthmr:temp_frames/march_17/phmr_mini_two_camera_fusion \\
                        gvhmr:../gvhmr_eval/temp_frames/march_17/gvhmr_mini_two_camera_fusion \\
        --output_folder multi_model_analysis/march_17

Produces:
  - multi_model_aggregate.json      raw per-frame error arrays and correlation values
  - per_video_comparison.pdf        table comparing mean metrics per video pair per model
  - cross_model_correlation.pdf     Pearson r heatmaps (per metric) + difficulty-agreement score
  - per_frame_error_traces.pdf      overlaid time-series of per-frame errors per shared video pair
"""
import argparse
import gzip
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr

FIGURE_SIZE = (16, 9)
METRICS = ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
METRIC_LABELS = {
    'pose_l2':   'Pose L2 (centered)',
    'trans_l2':  'Translation L2',
    'mpjpe':     'MPJPE (world)',
    'pa_mpjpe':  'PA-MPJPE',
}
CROSS_VIEW_METRICS = ['foot_velocity_consistency', 'foot_height_consistency', 'stability_consistency']
CROSS_VIEW_METRIC_LABELS = {
    'foot_velocity_consistency': 'Foot Vel. Consistency',
    'foot_height_consistency':   'Foot Height Consistency (m)',
    'stability_consistency':     'Stability Consistency (m)',
}

MODEL_COLORS = {
    'prompthmr': '#9ebfe2',
    'wham':      '#d38d78',
    'gvhmr':     '#ff7f0e',
    'tram':      '#e0bd72',
    'genmo':     '#b4c4ad',
}
_MODEL_COLOR_FALLBACK = '#4a4036'
fig_font_size = 26
label_font=18


def _model_color(model_name: str) -> str:
    return MODEL_COLORS.get(model_name.lower(), _MODEL_COLOR_FALLBACK)


def canon_pair(pair):
    return tuple(sorted(pair))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_model_data(model_name: str, folder: Path) -> dict:
    result = {}
    result_paths = {}

    candidates = sorted(folder.rglob("error_analysis_dict.json")) + \
                 sorted(folder.rglob("error_analysis_dict.json.gz"))

    for json_path in candidates:
        if "aggregate_analysis" in str(json_path):
            continue

        try:
            if str(json_path).endswith('.gz'):
                with gzip.open(json_path, 'rt') as f:
                    data = json.load(f)
            else:
                with open(json_path) as f:
                    data = json.load(f)

            meta = data.get("metadata", {})
            cam1 = meta.get("cam1_name")
            cam2 = meta.get("cam2_name")
            if not (cam1 and cam2):
                continue

            key = canon_pair((cam1, cam2))
            mfpe_keys = list(
                data.get("camera_vs_fused_errors", {})
                    .get("mean_fused_pose_error", {})
                    .keys()
            )

            print(f"[{model_name}] candidate: {json_path}")
            print(f"  key: {key}")
            print(f"  mean_fused_pose_error keys: {mfpe_keys}")

            if key in result:
                print(f"[{model_name}] WARNING duplicate canonical pair:")
                print(f"  keeping:  {result_paths[key]}")
                print(f"  skipping: {json_path}")
                continue

            result[key] = data
            result_paths[key] = str(json_path)

        except Exception as e:
            print(f"[{model_name}] Warning: could not load {json_path}: {e}")

    print(f"[{model_name}] Found {len(result)} video pair(s) in {folder}")
    return result


def extract_per_frame_errors(data: dict) -> dict[str, list]:
    cvf = data.get('camera_vs_fused_errors', {})
    mfpe = cvf.get('mean_fused_pose_error', {})
    frame_indices = cvf.get('frame_indices', cvf.get('frame_idx', []))

    out = {}
    for m in METRICS:
        vals = mfpe.get(m, cvf.get(m, []))
        out[m] = [
            v if (v is not None and not (isinstance(v, float) and np.isnan(v))) else None
            for v in vals
        ]

    depth_vals = mfpe.get('avg_depth_m', cvf.get('avg_depth_m', []))
    if not depth_vals and 'camera_vs_fused_errors' in data:
        depth_vals = (
            data['camera_vs_fused_errors']
            .get('mean_fused_pose_error', {})
            .get('avg_depth_m', [])
        )

    out['avg_depth_m'] = [
        v if (v is not None and not (isinstance(v, float) and np.isnan(v))) else None
        for v in depth_vals
    ]
    out['_frame_indices'] = [int(x) for x in frame_indices]

    if out['_frame_indices'] and not out['avg_depth_m']:
        print("[debug] frame_indices found but avg_depth_m empty")
        print("  cvf keys:", list(cvf.keys()))
        print("  mfpe keys:", list(mfpe.keys()))

    return out


def inner_join_frames(models_frame_data: dict) -> dict:
    if not models_frame_data:
        return {}

    model_idx_maps = {}
    for model, fd in models_frame_data.items():
        fidx = fd.get('_frame_indices', [])
        model_idx_maps[model] = {fi: pos for pos, fi in enumerate(fidx)}

    common = set(model_idx_maps[list(model_idx_maps.keys())[0]].keys())
    for m in model_idx_maps.values():
        common &= set(m.keys())
    common = sorted(common)

    if not common:
        return {}

    aligned = {}
    for model, fd in models_frame_data.items():
        idx_map = model_idx_maps[model]
        aligned[model] = {'_frame_indices': common}
        frame_count = len(fd.get('_frame_indices', []))

        for metric in METRICS + ['avg_depth_m']:
            vals = fd.get(metric, [])
            if len(vals) == frame_count:
                aligned[model][metric] = [vals[idx_map[fi]] for fi in common]
            else:
                aligned[model][metric] = [None] * len(common)

    return aligned


# ---------------------------------------------------------------------------
# Per-video summary metrics
# ---------------------------------------------------------------------------

def extract_per_video_summary(data: dict) -> dict:
    s = data.get('summary_camera_vs_fused', {})
    return {m: s.get(m) for m in METRICS}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def create_per_video_comparison_figure(
        shared_pairs: list,
        model_names: list,
        per_video_summaries: dict,
        cam_pair_labels: dict) -> plt.Figure:
    all_metrics = METRICS + CROSS_VIEW_METRICS
    all_labels  = [METRIC_LABELS[m] for m in METRICS] + [CROSS_VIEW_METRIC_LABELS[m] for m in CROSS_VIEW_METRICS]
    col_labels = ['Video Pair', 'Model'] + all_labels

    def safe_fmt(v):
        return f"{v:.4f}" if v is not None and not np.isnan(float(v if v else float('nan'))) else "N/A"

    PAIR_BG    = "#ffffff"
    ALT_BG     = "#f0f4fa"
    GRAND_BG   = "#ffd700"
    HEADER_BG  = "#2c5f9e"

    rows = []
    row_colors = []

    for pair_idx, pair in enumerate(shared_pairs):
        pair_label = cam_pair_labels.get(pair, str(pair)[:40])
        bg = PAIR_BG if pair_idx % 2 == 0 else ALT_BG
        for m_idx, model in enumerate(model_names):
            summ = per_video_summaries.get((pair, model), {})
            row = [
                pair_label if m_idx == 0 else "",
                model,
            ] + [safe_fmt(summ.get(m)) for m in all_metrics]
            rows.append(row)
            row_colors.append([bg] * len(col_labels))

    for model in model_names:
        avg_row = [f"Grand Avg ({len(shared_pairs)} pairs)" if model == model_names[0] else "", model]
        for m in all_metrics:
            vals = [
                per_video_summaries[(p, model)][m]
                for p in shared_pairs
                if (p, model) in per_video_summaries
                and per_video_summaries[(p, model)].get(m) is not None
                and not np.isnan(float(per_video_summaries[(p, model)][m]))
            ]
            if not vals:
                avg_row.append("N/A")
            elif len(vals) == 1:
                avg_row.append(safe_fmt(vals[0]))
            else:
                avg_row.append(f"{np.mean(vals):.4f} ± {np.std(vals):.4f}")
        rows.append(avg_row)
        row_colors.append([GRAND_BG] * len(col_labels))

    n_cols = len(col_labels)
    fig_w = max(14, n_cols * 2.2)
    fig_h = max(4, (len(rows) + 1) * 0.55 + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc='center',
        loc='center',
        cellColours=row_colors,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor(HEADER_BG)
            cell.set_text_props(color='white', weight='bold')
        elif col <= 1:
            cell.set_text_props(weight='bold')

    ax.set_title(
        f"Per-Video Metrics Comparison  ({len(shared_pairs)} shared pair(s), "
        f"{len(model_names)} model(s))",
        fontsize=fig_font_size, weight='bold', pad=20)
    plt.tight_layout()
    return fig


def create_cross_model_correlation_figures(
        model_names: list,
        pooled_corr_pairwise: dict,
        pooled_corr_pairwise_b: dict,
        difficulty_agreement: dict) -> list:
    metric_dict = {
        'pose_l2': 'Pose Error',
        'trans_l2': 'Translation Error',
        'mpjpe': 'MPJPE',
        'pa_mpjpe': 'PA-MPJPE',
    }
    figs = []
    n = len(model_names)

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(max(6, n + 2), max(5, n + 1)))
        corr_matrix = np.full((n, n), np.nan)
        n_frames_matrix = np.zeros((n, n), dtype=int)
        for i, m1 in enumerate(model_names):
            for j, m2 in enumerate(model_names):
                if i == j:
                    corr_matrix[i, j] = 1.0
                    continue
                key = (m1, m2) if i < j else (m2, m1)
                arr_a = pooled_corr_pairwise.get(key, {}).get(metric, [])
                arr_b = pooled_corr_pairwise_b.get(key, {}).get(metric, [])
                if len(arr_a) >= 2 and len(arr_a) == len(arr_b):
                    r, _ = pearsonr(arr_a, arr_b)
                    corr_matrix[i, j] = r
                    n_frames_matrix[i, j] = len(arr_a)

        im = ax.imshow(corr_matrix, vmin=-1, vmax=1, cmap='RdYlGn')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=11)
        ax.set_yticklabels(model_names, fontsize=11)
        for i in range(n):
            for j in range(n):
                v = corr_matrix[i, j]
                label = "N/A" if np.isnan(v) else f"{round(v * 100):d}%"
                ax.text(j, i, label, ha='center', va='center', fontsize=16, weight='bold')
        plt.colorbar(im, ax=ax, label='Pearson r')
        ax.set_title(f"{metric_dict[metric]}", fontsize=fig_font_size, weight='bold', pad=15)
        plt.tight_layout()
        figs.append(fig)

    if difficulty_agreement:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.axis('off')
        pairs_list = sorted(difficulty_agreement.keys())
        col_labels = ['Video Pair'] + model_names + ['Agreement (all models, top 30%)']
        rows = []
        for pair in pairs_list:
            da = difficulty_agreement[pair]
            row = [cam_pair_short(pair)]
            for model in model_names:
                pct = da.get(model, float('nan'))
                row.append(f"{pct:.1f}%" if not np.isnan(pct) else "N/A")
            agree = da.get('all_models_agreement', float('nan'))
            row.append(f"{agree:.1f}%" if not np.isnan(agree) else "N/A")
            rows.append(row)

        table = ax.table(cellText=rows, colLabels=col_labels, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.0)
        for (row, col), cell in table.get_celld().items():
            if row == 0 or col == 0:
                cell.set_text_props(weight='bold')
        ax.set_title(
            "Difficulty Agreement: % of top-30%-hardest frames shared across models\n"
            "(per video pair, using pose_l2 as the difficulty metric)",
            fontsize=fig_font_size, weight='bold', pad=20)
        plt.tight_layout()
        figs.append(fig)

    return figs


def create_per_frame_trace_figures(
        shared_pairs: list,
        model_names: list,
        aligned_per_pair: dict,
        cam_pair_labels: dict,
        metric: str = 'pose_l2',
        highlight_pair=None,
        mean_center: bool = True) -> list:
    figs = []
    ordered_pairs = list(shared_pairs)
    if highlight_pair is not None and highlight_pair in ordered_pairs:
        ordered_pairs.remove(highlight_pair)
        ordered_pairs.insert(0, highlight_pair)

    pairs_per_page = 4
    for page_start in range(0, len(ordered_pairs), pairs_per_page):
        page_pairs = ordered_pairs[page_start:page_start + pairs_per_page]
        n_sub = len(page_pairs)
        fig, axes = plt.subplots(n_sub, 1, figsize=(16, 4 * n_sub), squeeze=False)

        for sub_idx, pair in enumerate(page_pairs):
            ax = axes[sub_idx, 0]
            aligned = aligned_per_pair.get(pair, {})
            label = cam_pair_labels.get(pair, str(pair)[:60])

            has_data = False
            for model in model_names:
                mdata = aligned.get(model, {})
                frame_ids = mdata.get('_frame_indices', [])
                vals = mdata.get(metric, [])
                if vals and frame_ids and len(vals) == len(frame_ids):
                    valid_mask = [not (v is None or np.isnan(v)) for v in vals]
                    frame_ids_clean = [f for f, ok in zip(frame_ids, valid_mask) if ok]
                    vals_clean = np.array([v for v, ok in zip(vals, valid_mask) if ok], dtype=float)
                    if len(vals_clean) == 0:
                        continue
                    if mean_center:
                        vals_clean = vals_clean - np.mean(vals_clean)
                    color = _model_color(model)
                    ax.scatter(frame_ids_clean, vals_clean, color=color, s=2, alpha=0.25, linewidths=0)
                    w = min(50, max(1, len(vals_clean) // 100))
                    smoothed = np.convolve(vals_clean, np.ones(w) / w, mode='same')
                    ax.plot(frame_ids_clean, smoothed, color=color, label=model, linewidth=1.5, alpha=0.9)
                    has_data = True

            if not has_data:
                ax.text(0.5, 0.5, 'No aligned data', transform=ax.transAxes, ha='center', va='center')

            ax.set_title(f"{label}", fontsize=fig_font_size)
            ax.set_xlabel("Frame Index")
            suffix = " (mean-centered)" if mean_center else " (raw)"
            ax.set_ylabel(f"{METRIC_LABELS.get(metric, metric)}{suffix}")
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)

        tag = "mean-centered" if mean_center else "Raw"
        fig.suptitle(
            f"Per-Frame {METRIC_LABELS.get(metric, metric)} Time Series ({tag})  "
            f"(page {page_start // pairs_per_page + 1})",
            fontsize=14, weight='bold')
        plt.tight_layout()
        figs.append(fig)

    return figs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_most_overlapping_pair(aligned_per_pair: dict, model_names: list):
    best_pair, best_n = None, 0
    for pair, aligned in aligned_per_pair.items():
        n = len(aligned.get(model_names[0], {}).get('_frame_indices', []))
        if n > best_n:
            best_n, best_pair = n, pair
    return best_pair


def cam_pair_short(pair: tuple) -> str:
    c1, c2 = pair
    p1 = '_'.join(c1.split('_')[-4:]) if '_' in c1 else c1
    p2 = '_'.join(c2.split('_')[-4:]) if '_' in c2 else c2
    return f"{p1} ↔ {p2}"


def create_cross_model_scatter_figure(
        model_names: list,
        shared_pairs: list,
        per_video_summaries: dict,
        pooled_errors: dict = None,
        aligned_per_pair: dict = None,
        target_pair: tuple = None,
        cam_pair_labels: dict = None) -> plt.Figure:
    """
    Scatter of median trans_l2 vs median pose_l2.
    Error bars = IQR (25th–75th percentile). Zeros and negatives filtered out.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for model in model_names:
        if target_pair and aligned_per_pair:
            mdata = aligned_per_pair.get(target_pair, {}).get(model, {})
            trans_vals = [v for v in mdata.get('trans_l2', []) if v is not None and not np.isnan(v) and v > 0]
            pose_vals  = [v for v in mdata.get('pose_l2',  []) if v is not None and not np.isnan(v) and v > 0]
        elif pooled_errors:
            trans_vals = [v for v in pooled_errors.get((model, 'trans_l2'), []) if v is not None and not np.isnan(v) and v > 0]
            pose_vals  = [v for v in pooled_errors.get((model, 'pose_l2'),  []) if v is not None and not np.isnan(v) and v > 0]
        else:
            continue

        if not trans_vals or not pose_vals:
            continue

        x    = float(np.median(trans_vals))
        y    = float(np.median(pose_vals))
        x_25 = float(np.percentile(trans_vals, 25))
        x_75 = float(np.percentile(trans_vals, 75))
        y_25 = float(np.percentile(pose_vals, 25))
        y_75 = float(np.percentile(pose_vals, 75))

        color = _model_color(model)
        ax.errorbar(x, y,
                    xerr=[[x - x_25], [x_75 - x]],
                    yerr=[[y - y_25], [y_75 - y]],
                    fmt='o', color=color, capsize=6, markersize=10,
                    linewidth=2, label=model)
        ax.annotate(model, (x, y), textcoords='offset points', xytext=(8, 4),
                    fontsize=11, color=color, weight='bold')

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Translation Error (m)", fontsize=label_font)
    ax.set_ylabel("Pose Error (m)", fontsize=label_font)
    ax.set_title("Translation vs Pose Error", fontsize=fig_font_size, weight='bold')
    ax.legend(fontsize=label_font-2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Bar plots: stability, skating, shape
# ---------------------------------------------------------------------------

def create_stability_bar_plot(model_names: list, physics_stats: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    means, errs, colors, labels = [], [], [], []
    for model in model_names:
        vals = [stats[0] for key, stats in physics_stats.items()
                if key[0] == model and stats is not None and not np.isnan(stats[0])]
        if vals:
            means.append(np.mean(vals))
            errs.append(np.std(vals))
            colors.append(_model_color(model))
            labels.append(model)
    x_pos = np.arange(len(labels))
    ax.bar(x_pos, means, yerr=errs, color=colors, capsize=6, alpha=0.85, edgecolor='black', zorder=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=label_font, rotation=15)
    ax.set_ylabel("Stability Mean (m) — lower is better", fontsize=label_font+2)
    ax.set_title("Stability ↓", fontsize=fig_font_size, weight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    return fig


def create_skating_bar_plot(model_names: list, physics_stats: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    means, errs, colors, labels = [], [], [], []
    for model in model_names:
        vals = [stats[2] for key, stats in physics_stats.items()
                if key[0] == model and stats is not None and not np.isnan(stats[2])]
        if vals:
            means.append(np.mean(vals))
            errs.append(np.std(vals))
            colors.append(_model_color(model))
            labels.append(model)
    x_pos = np.arange(len(labels))
    ax.bar(x_pos, means, yerr=errs, color=colors, capsize=6, alpha=0.85, edgecolor='black', zorder=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=label_font, rotation=15)
    ax.set_ylabel("Foot Skating Mean — lower is better", fontsize=label_font+2)
    ax.set_title("Foot Skating ↓", fontsize=fig_font_size, weight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    return fig


def create_shape_beta_bar_plot(model_names: list, shape_stats: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    means, errs, colors, labels = [], [], [], []
    for model in model_names:
        b_vals = [stats[0] for key, stats in shape_stats.items()
                  if key[0] == model and stats is not None and not np.isnan(stats[0])]
        if b_vals:
            means.append(np.mean(b_vals))
            errs.append(np.std(b_vals))
            colors.append(_model_color(model))
            labels.append(model)
    x_pos = np.arange(len(labels))
    ax.bar(x_pos, means, yerr=errs, color=colors, capsize=6, alpha=0.85, edgecolor='black', zorder=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=label_font, rotation=15)
    ax.set_ylabel("Beta L2 Consistency", fontsize=label_font+2)
    ax.set_title("Shape ↓", fontsize=fig_font_size, weight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    return fig


def create_vertex_consistency_bar_plot(model_names: list, shape_stats: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    means, errs, colors, labels = [], [], [], []
    for model in model_names:
        v_vals = [stats[2] for key, stats in shape_stats.items()
                  if key[0] == model and stats is not None and not np.isnan(stats[2])]
        if v_vals:
            means.append(np.mean(v_vals))
            errs.append(np.std(v_vals))
            colors.append(_model_color(model))
            labels.append(model)
    x_pos = np.arange(len(labels))
    ax.bar(x_pos, means, yerr=errs, color=colors, capsize=6, alpha=0.85, edgecolor='black', zorder=3)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=label_font, rotation=15)
    ax.set_ylabel("Vertex Consistency (m)", fontsize=label_font+2)
    ax.set_title("Shape ↓", fontsize=fig_font_size, weight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Helpers: extract per-video shape and physics metrics
# ---------------------------------------------------------------------------

def extract_shape_consistency(data: dict):
    """Returns (beta_mean, beta_std, vertex_mean, vertex_std) or None."""
    beta_vals = []
    for pid, v in data.get('shape_beta_consistency', {}).items():
        try:
            beta_vals.append(float(v))
        except (TypeError, ValueError):
            pass

    vertex_vals = []
    for pid, v in data.get('shape_vertex_consistency', {}).items():
        if isinstance(v, dict):
            try:
                vertex_vals.append(float(v.get('mean_l2_world', v.get('mean_l2_model', float('nan')))))
            except (TypeError, ValueError):
                pass
        else:
            try:
                vertex_vals.append(float(v))
            except (TypeError, ValueError):
                pass

    beta_arr = np.array(beta_vals, dtype=float)
    vert_arr = np.array([v for v in vertex_vals if not np.isnan(v)], dtype=float)

    bm = float(np.mean(beta_arr)) if beta_arr.size > 0 else float('nan')
    bs = float(np.std(beta_arr))  if beta_arr.size > 0 else 0.0
    vm = float(np.mean(vert_arr)) if vert_arr.size > 0 else float('nan')
    vs = float(np.std(vert_arr))  if vert_arr.size > 0 else 0.0

    if np.isnan(bm) and np.isnan(vm):
        return None
    return (bm, bs, vm, vs)


def extract_physics_metrics(data: dict):
    """Returns (stab_mean, stab_std, skate_mean, skate_std) or None."""
    fused_sk = data.get('physics_foot_skating', {}).get('fused', {})
    fused_st = data.get('physics_stability', {}).get('fused', {})

    skate_mean = fused_sk.get('skating_mean')
    try:
        sk_pf = np.array(fused_sk.get('skating_per_frame', []), dtype=float)
        sk_pf = sk_pf[~np.isnan(sk_pf)]
        skate_std = float(np.std(sk_pf)) if sk_pf.size > 1 else 0.0
    except Exception:
        skate_std = 0.0

    stab_mean = fused_st.get('stability_mean')
    try:
        st_pf = np.array(fused_st.get('stability_per_frame', []), dtype=float)
        if st_pf.ndim > 1:
            st_pf = st_pf.flatten()
        st_pf = st_pf[~np.isnan(st_pf)]
        stab_std = float(np.std(st_pf)) if st_pf.size > 1 else 0.0
    except Exception:
        stab_std = 0.0

    sm = float(stab_mean)  if stab_mean  is not None else float('nan')
    km = float(skate_mean) if skate_mean is not None else float('nan')

    if np.isnan(sm) and np.isnan(km):
        return None
    return (sm, stab_std, km, skate_std)


# ---------------------------------------------------------------------------
# Depth-normalised translation error scatter
# ---------------------------------------------------------------------------

def create_depth_normalized_trans_scatter(
        model_names: list,
        shared_pairs: list,
        aligned_per_pair: dict) -> plt.Figure:
    """
    Scatter: x = median(trans_l2 / depth²), y = median(pose_l2).
    Error bars = IQR. Falls back to raw trans_l2 when depth is unavailable.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    any_depth = False

    for model in model_names:
        print("model:", model)
        normed_trans_vals = []
        pose_vals = []

        for pair in shared_pairs:
            mdata = aligned_per_pair.get(pair, {}).get(model, {})
            trans_arr = mdata.get('trans_l2', [])
            depth_arr = mdata.get('avg_depth_m', [])
            pose_arr  = mdata.get('pose_l2', [])

            print(f"\n[{model}] {pair}")
            print("  lens:", len(trans_arr), len(depth_arr), len(pose_arr))

            if not trans_arr or not pose_arr:
                print("  skipped: no trans or no pose")
                continue
            if not depth_arr:
                print("  skipped: no depth array")
                continue
            if len(depth_arr) != len(trans_arr):
                print("  skipped: depth/trans length mismatch")
                continue

            n_valid = 0
            for t, d, p in zip(trans_arr, depth_arr, pose_arr):
                if (t is not None and d is not None and p is not None
                        and not np.isnan(t) and not np.isnan(d) and not np.isnan(p)
                        and d != 0):
                    n_valid += 1
                    normed_trans_vals.append(t / (d ** 2))
                    pose_vals.append(p)
            print("  valid triplets:", n_valid)

        normed_arr = np.array(normed_trans_vals, dtype=float)
        pose_arr_np = np.array(pose_vals, dtype=float)

        if normed_arr.size < 2 or pose_arr_np.size < 2:
            # Fall back to raw trans_l2
            raw_trans = []
            for pair in shared_pairs:
                raw_trans.extend(
                    v for v in aligned_per_pair.get(pair, {}).get(model, {}).get('trans_l2', [])
                    if v is not None and not np.isnan(v) and v > 0
                )
            if not raw_trans:
                continue
            x    = float(np.median(raw_trans))
            x_25 = float(np.percentile(raw_trans, 25))
            x_75 = float(np.percentile(raw_trans, 75))

            if pose_arr_np.size > 0:
                y    = float(np.median(pose_arr_np))
                y_25 = float(np.percentile(pose_arr_np, 25))
                y_75 = float(np.percentile(pose_arr_np, 75))
            else:
                y = y_25 = y_75 = 0.0

            color = _model_color(model)
            ax.errorbar(x, y,
                        xerr=[[x - x_25], [x_75 - x]],
                        yerr=[[y - y_25], [y_75 - y]],
                        fmt='s', color=color, capsize=6, markersize=10,
                        linewidth=2, label=f"{model} (raw trans)", linestyle='--')
            continue

        x    = float(np.median(normed_arr))
        y    = float(np.median(pose_arr_np))
        x_25 = float(np.percentile(normed_arr, 25))
        x_75 = float(np.percentile(normed_arr, 75))
        y_25 = float(np.percentile(pose_arr_np, 25))
        y_75 = float(np.percentile(pose_arr_np, 75))

        color = _model_color(model)
        ax.errorbar(x, y,
                    xerr=[[x - x_25], [x_75 - x]],
                    yerr=[[y - y_25], [y_75 - y]],
                    fmt='o', color=color, capsize=6, markersize=10,
                    linewidth=2, label=model)
        ax.annotate(model, (x, y), textcoords='offset points', xytext=(8, 4),
                    fontsize=11, color=color, weight='bold')
        any_depth = True

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    xlabel = "Translation Error (m) / Depth² (m²)" if any_depth else "Translation L2 — median ± IQR (m)"
    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel("Pose Error (m)", fontsize=24)
    ax.set_title("Depth-Normalized Translation Error vs Pose Error", fontsize=24, weight='bold')
    ax.legend(fontsize=18)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Shape consistency scatter
# ---------------------------------------------------------------------------

def create_shape_consistency_scatter(
        model_names: list,
        shape_stats: dict) -> plt.Figure:
    """
    Scatter: x = beta consistency, y = vertex consistency.
    One point per (model, video_pair). Error bars = ±std across PIDs.
    shape_stats[(model, pair)] = (beta_mean, beta_std, vertex_mean, vertex_std) or None
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    for model in model_names:
        xs, xerrs, ys, yerrs = [], [], [], []
        for key, vals in shape_stats.items():
            if key[0] != model or vals is None:
                continue
            bm, bs, vm, vs = vals
            xs.append(bm); xerrs.append(bs)
            ys.append(vm); yerrs.append(vs)

        if not xs:
            continue
        color = _model_color(model)
        ax.errorbar(xs, ys, xerr=xerrs, yerr=yerrs,
                    fmt='o', color=color, alpha=0.7, capsize=4,
                    markersize=8, linewidth=1.5, label=model)

    ax.set_xlabel("Beta (Shape) Consistency — mean L2 across PIDs (lower = more consistent)", fontsize=11)
    ax.set_ylabel("Vertex Consistency — mean L2 world (m)", fontsize=11)
    ax.set_title(
        "Shape (Beta) vs Vertex Consistency\n"
        "(one point per video pair; error bars = ±std across PIDs)",
        fontsize=fig_font_size, weight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stability vs foot skating scatter
# ---------------------------------------------------------------------------

def create_skating_stability_scatter(model_names: list, physics_stats: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 6))

    for model in model_names:
        xs, ys = [], []
        xerr_lower, xerr_upper = [], []
        yerr_lower, yerr_upper = [], []

        for key, vals in physics_stats.items():
            if key[0] != model or vals is None:
                continue
            sm, ss, km, ks = vals
            xs.append(sm)
            ys.append(km)
            xerr_lower.append(min(ss, sm))
            xerr_upper.append(ss)
            yerr_lower.append(min(ks, km))
            yerr_upper.append(ks)

        if not xs:
            continue
        color = _model_color(model)
        ax.errorbar(xs, ys,
                    xerr=[xerr_lower, xerr_upper],
                    yerr=[yerr_lower, yerr_upper],
                    fmt='o', color=color, alpha=0.7, capsize=4,
                    markersize=8, linewidth=1.5, label=model)

    ax.set_xlabel("Stability Mean (m) — lower = more stable", fontsize=11)
    ax.set_ylabel("Foot Skating Mean — lower = less skating", fontsize=11)
    ax.set_title("Stability vs Foot Skating", fontsize=fig_font_size, weight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def _extract_physics_per_frame(data: dict) -> dict:
    """Returns {'stability': np.ndarray, 'foot_skating': np.ndarray}, length T."""
    out = {}
    for key, sub_key in [('physics_stability',    'stability_per_frame'),
                          ('physics_foot_skating', 'skating_per_frame')]:
        metric = 'stability' if key == 'physics_stability' else 'foot_skating'
        try:
            arr = np.array(data[key]['fused'][sub_key], dtype=float)
            if arr.ndim > 1:
                arr[arr == 0.0] = np.nan
                arr = np.nanmean(arr, axis=1)
            out[metric] = arr
        except (KeyError, TypeError, ValueError):
            out[metric] = np.array([])
    return out


def create_physics_correlation_heatmaps(
        model_names: list,
        shared_pairs: list,
        all_model_data: dict) -> list:
    """Per-frame Pearson r heatmaps for stability and foot skating."""
    n = len(model_names)
    pooled = {
        'stability':    {(m1, m2): ([], []) for i, m1 in enumerate(model_names)
                         for j, m2 in enumerate(model_names) if i < j},
        'foot_skating': {(m1, m2): ([], []) for i, m1 in enumerate(model_names)
                         for j, m2 in enumerate(model_names) if i < j},
    }

    for pair in shared_pairs:
        phys = {m: _extract_physics_per_frame(all_model_data[m].get(pair, {}))
                for m in model_names}
        for i, m1 in enumerate(model_names):
            for j, m2 in enumerate(model_names):
                if i >= j:
                    continue
                key = (m1, m2)
                for metric in ('stability', 'foot_skating'):
                    a1 = phys[m1][metric]
                    a2 = phys[m2][metric]
                    if a1.size == 0 or a2.size == 0:
                        continue
                    T = min(len(a1), len(a2))
                    for k in range(T):
                        v1, v2 = a1[k], a2[k]
                        if not np.isnan(v1) and not np.isnan(v2):
                            pooled[metric][key][0].append(v1)
                            pooled[metric][key][1].append(v2)

    figs = []
    titles = {'stability': 'Stability', 'foot_skating': 'Foot Skating'}
    for metric, title in titles.items():
        fig, ax = plt.subplots(figsize=(max(6, n + 2), max(5, n + 1)))
        corr_matrix = np.full((n, n), np.nan)
        for i, m1 in enumerate(model_names):
            corr_matrix[i, i] = 1.0
            for j, m2 in enumerate(model_names):
                if i >= j:
                    continue
                a_vals, b_vals = pooled[metric].get((m1, m2), ([], []))
                if len(a_vals) >= 2:
                    r, _ = pearsonr(np.array(a_vals), np.array(b_vals))
                    corr_matrix[i, j] = r
                    corr_matrix[j, i] = r

        im = ax.imshow(corr_matrix, vmin=-1, vmax=1, cmap='RdYlGn')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=11)
        ax.set_yticklabels(model_names, fontsize=11)
        for i in range(n):
            for j in range(n):
                v = corr_matrix[i, j]
                label = 'N/A' if np.isnan(v) else f"{round(v * 100):d}%"
                ax.text(j, i, label, ha='center', va='center', fontsize=9, weight='bold')
        plt.colorbar(im, ax=ax, label='Pearson r')
        ax.set_title(title, fontsize=fig_font_size, weight='bold', pad=15)
        plt.tight_layout()
        figs.append(fig)

    return figs


def compute_difficulty_agreement(
        shared_pairs: list,
        model_names: list,
        aligned_per_pair: dict,
        top_pct: float = 0.30,
        metric: str = 'pose_l2') -> dict:
    result = {}
    for pair in shared_pairs:
        aligned = aligned_per_pair.get(pair, {})
        hard_sets = {}
        for model in model_names:
            mdata = aligned.get(model, {})
            vals = mdata.get(metric, [])
            frames = mdata.get('_frame_indices', [])
            if not vals or len(vals) != len(frames):
                continue
            arr = np.array([v for v in vals if v is not None], dtype=float)
            if arr.size == 0:
                continue
            threshold = np.quantile(arr, 1 - top_pct)
            hard_sets[model] = set(f for f, v in zip(frames, vals) if v is not None and v >= threshold)

        if len(hard_sets) < 2:
            continue

        all_hard   = set.intersection(*hard_sets.values())
        union_hard = set.union(*hard_sets.values())
        da = {model: 100.0 * len(hs & all_hard) / len(hs) if hs else float('nan')
              for model, hs in hard_sets.items()}
        da['all_models_agreement'] = 100.0 * len(all_hard) / len(union_hard) if union_hard else float('nan')
        result[pair] = da
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_model_configs(configs: list) -> list:
    result = []
    for cfg in configs:
        parts = cfg.split(':', 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid --model_configs entry '{cfg}'. Expected 'name:path'.")
        name, path = parts
        result.append((name.strip(), Path(path.strip())))
    return result


def aggregate_multi_model(model_configs: list, output_folder: str):
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    model_names = [name for name, _ in model_configs]

    # --- Step 1: Load all per-model data ---
    all_model_data = {}
    for name, folder in model_configs:
        all_model_data[name] = load_model_data(name, folder)

    # --- Step 2: Find shared video pairs ---
    pair_sets = [set(d.keys()) for d in all_model_data.values()]
    shared_pairs = sorted(set.intersection(*pair_sets))

    print(f"\nShared video pairs across all {len(model_names)} model(s): {len(shared_pairs)}")
    if not shared_pairs:
        print("No shared video pairs found. Check that camera names match across model folders.")
        return

    for pair in shared_pairs:
        print(f"  {cam_pair_short(pair)}")

    cam_pair_labels = {pair: cam_pair_short(pair) for pair in shared_pairs}

    # --- Step 3: Extract per-frame errors and align by frame index ---
    aligned_per_pair = {}
    for pair in shared_pairs:
        print(f"\n[PAIR] {pair}")
        models_frame_data = {}
        for model in model_names:
            data = all_model_data[model].get(pair, {})
            mfpe_keys = list(
                data.get("camera_vs_fused_errors", {})
                    .get("mean_fused_pose_error", {})
                    .keys()
            )
            print(f"  {model}: mfpe keys = {mfpe_keys}")
            models_frame_data[model] = extract_per_frame_errors(data)

        aligned = inner_join_frames(models_frame_data)
        aligned_per_pair[pair] = aligned
        n_frames = len(aligned.get(model_names[0], {}).get('_frame_indices', []))
        print(f"  Pair {cam_pair_short(pair)}: {n_frames} aligned frame(s)")

    # --- Step 4: Pooled per-model error arrays ---
    pooled_errors = defaultdict(list)
    for pair in shared_pairs:
        aligned = aligned_per_pair.get(pair, {})
        for model in model_names:
            mdata = aligned.get(model, {})
            for metric in METRICS + ['avg_depth_m']:
                pooled_errors[(model, metric)].extend(
                    v for v in mdata.get(metric, []) if v is not None
                )

    pooled_corr_pairwise   = defaultdict(lambda: defaultdict(list))
    pooled_corr_pairwise_b = defaultdict(lambda: defaultdict(list))

    for pair in shared_pairs:
        aligned = aligned_per_pair.get(pair, {})
        ref_frames = aligned.get(model_names[0], {}).get('_frame_indices', [])
        if not ref_frames:
            continue
        n = len(ref_frames)
        for metric in METRICS:
            model_vals = {m: aligned.get(m, {}).get(metric, []) for m in model_names}
            for i, m1 in enumerate(model_names):
                for j, m2 in enumerate(model_names):
                    if i >= j:
                        continue
                    v1_list = model_vals[m1]
                    v2_list = model_vals[m2]
                    for k in range(n):
                        v1 = v1_list[k] if k < len(v1_list) else None
                        v2 = v2_list[k] if k < len(v2_list) else None
                        if v1 is not None and v2 is not None:
                            pooled_corr_pairwise[(m1, m2)][metric].append(v1)
                            pooled_corr_pairwise_b[(m1, m2)][metric].append(v2)

    # --- Step 5: Per-video summaries ---
    per_video_summaries = {}
    for pair in shared_pairs:
        aligned = aligned_per_pair.get(pair, {})
        for model in model_names:
            mdata = aligned.get(model, {})
            summary = {}
            for m in METRICS:
                valid_vals = [v for v in mdata.get(m, []) if v is not None and not np.isnan(v)]
                summary[m] = float(np.mean(valid_vals)) if valid_vals else None
            raw_data = all_model_data[model].get(pair, {})
            cvc = raw_data.get('cross_view_consistency', {})
            for cm in CROSS_VIEW_METRICS:
                v = cvc.get(cm)
                summary[cm] = float(v) if v is not None and not np.isnan(float(v)) else None
            per_video_summaries[(pair, model)] = summary

    # --- Step 5b: Shape and physics stats ---
    shape_stats   = {}
    physics_stats = {}
    for model in model_names:
        for pair in shared_pairs:
            data = all_model_data[model].get(pair, {})
            shape_stats[(model, pair)]   = extract_shape_consistency(data)
            physics_stats[(model, pair)] = extract_physics_metrics(data)

    # --- Step 6: Difficulty agreement ---
    difficulty_agreement = compute_difficulty_agreement(shared_pairs, model_names, aligned_per_pair)

    # --- Step 7: Save JSON ---
    json_out = {
        'models': model_names,
        'shared_pairs': [list(p) for p in shared_pairs],
        'per_video_mean_metrics': {
            f"{p[0]}__{p[1]}": {
                model: per_video_summaries.get((p, model), {})
                for model in model_names
            }
            for p in shared_pairs
        },
        'pooled_frame_counts': {
            model: len(pooled_errors.get((model, 'pose_l2'), []))
            for model in model_names
        },
        'pearson_correlations': {},
        'difficulty_agreement': {
            f"{p[0]}__{p[1]}": difficulty_agreement.get(p, {})
            for p in shared_pairs
        },
    }

    for metric in METRICS:
        json_out['pearson_correlations'][metric] = {}
        for i, m1 in enumerate(model_names):
            for j, m2 in enumerate(model_names):
                if i >= j:
                    continue
                arr1 = pooled_corr_pairwise.get((m1, m2), {}).get(metric, [])
                arr2 = pooled_corr_pairwise_b.get((m1, m2), {}).get(metric, [])
                if len(arr1) >= 2 and len(arr1) == len(arr2):
                    r, p = pearsonr(arr1, arr2)
                    json_out['pearson_correlations'][metric][f"{m1}_vs_{m2}"] = {
                        'r': float(r), 'p': float(p), 'n_frames': len(arr1)
                    }

    json_path = output_path / "multi_model_aggregate.json"
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=2)
    print(f"\nAggregate JSON saved to: {json_path}")

    # --- Step 8: Generate PDFs ---
    best_pair = find_most_overlapping_pair(aligned_per_pair, model_names)
    if best_pair:
        print(f"Most-overlapping pair: {cam_pair_short(best_pair)} "
              f"({len(aligned_per_pair[best_pair].get(model_names[0], {}).get('_frame_indices', []))} frames)")

    pdf_a = output_path / "per_video_comparison.pdf"
    with PdfPages(pdf_a) as pdf:
        fig = create_per_video_comparison_figure(shared_pairs, model_names, per_video_summaries, cam_pair_labels)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Per-video comparison saved to: {pdf_a}")

    pdf_b = output_path / "cross_model_correlation.pdf"
    with PdfPages(pdf_b) as pdf:
        for fig in create_cross_model_correlation_figures(
                model_names, dict(pooled_corr_pairwise), dict(pooled_corr_pairwise_b), difficulty_agreement):
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
        for fig in create_physics_correlation_heatmaps(model_names, shared_pairs, all_model_data):
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Cross-model correlation saved to: {pdf_b}")

    pdf_c = output_path / "per_frame_error_traces.pdf"
    with PdfPages(pdf_c) as pdf:
        for fig in create_per_frame_trace_figures(
                shared_pairs, model_names, aligned_per_pair, cam_pair_labels,
                highlight_pair=best_pair, mean_center=True):
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
        for fig in create_per_frame_trace_figures(
                shared_pairs, model_names, aligned_per_pair, cam_pair_labels,
                highlight_pair=best_pair, mean_center=False):
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Per-frame error traces (centered + raw) saved to: {pdf_c}")

    pdf_d = output_path / "cross_model_scatter.pdf"
    with PdfPages(pdf_d) as pdf:
        fig = create_cross_model_scatter_figure(
            model_names, shared_pairs, per_video_summaries, pooled_errors=dict(pooled_errors))
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
        for pair in shared_pairs:
            fig = create_cross_model_scatter_figure(
                model_names, shared_pairs, per_video_summaries,
                aligned_per_pair=aligned_per_pair, target_pair=pair, cam_pair_labels=cam_pair_labels)
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Cross-model scatter (Macro + Per-Video) saved to: {pdf_d}")

    pdf_e = output_path / "depth_normalized_trans_scatter.pdf"
    with PdfPages(pdf_e) as pdf:
        fig = create_depth_normalized_trans_scatter(model_names, shared_pairs, aligned_per_pair)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Depth-normalised trans scatter saved to: {pdf_e}")

    pdf_f = output_path / "shape_consistency_scatter.pdf"
    with PdfPages(pdf_f) as pdf:
        fig = create_shape_consistency_scatter(model_names, shape_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Shape consistency scatter saved to: {pdf_f}")

    pdf_g = output_path / "skating_stability_scatter.pdf"
    with PdfPages(pdf_g) as pdf:
        fig = create_skating_stability_scatter(model_names, physics_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Skating/stability scatter saved to: {pdf_g}")

    pdf_h = output_path / "stability_barplot.pdf"
    with PdfPages(pdf_h) as pdf:
        fig = create_stability_bar_plot(model_names, physics_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Stability bar plot saved to: {pdf_h}")

    pdf_i = output_path / "skating_barplot.pdf"
    with PdfPages(pdf_i) as pdf:
        fig = create_skating_bar_plot(model_names, physics_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Foot skating bar plot saved to: {pdf_i}")

    pdf_j1 = output_path / "shape_beta_barplot.pdf"
    with PdfPages(pdf_j1) as pdf:
        fig = create_shape_beta_bar_plot(model_names, shape_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Shape beta bar plot saved to: {pdf_j1}")

    pdf_j2 = output_path / "vertex_consistency_barplot.pdf"
    with PdfPages(pdf_j2) as pdf:
        fig = create_vertex_consistency_bar_plot(model_names, shape_stats)
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    print(f"Vertex consistency bar plot saved to: {pdf_j2}")

    # --- Print summary ---
    print(f"\n{'='*80}")
    print(f" MULTI-MODEL CROSS ANALYSIS SUMMARY")
    print(f"{'='*80}")
    print(f" Models: {', '.join(model_names)}")
    print(f" Shared video pairs: {len(shared_pairs)}")
    print(f"{'-'*80}")
    print(f" {'Video Pair':<42}", end='')
    for model in model_names:
        print(f" {model:>16}", end='')
    print()
    print(f" {'-'*42}", end='')
    for _ in model_names:
        print(f" {'-'*16}", end='')
    print()
    for pair in shared_pairs:
        label = cam_pair_short(pair)[:40]
        print(f" {label:<42}", end='')
        for model in model_names:
            v = per_video_summaries.get((pair, model), {}).get('pose_l2')
            s = f"{v:.4f}m" if v is not None else "N/A"
            print(f" {s:>16}", end='')
        print()
    print(f"{'='*80}")
    print(" (metric shown: pose_l2)")

    print(f"\n Pearson r (pose_l2 across all shared frames):")
    for key, val in json_out['pearson_correlations'].get('pose_l2', {}).items():
        print(f"   {key}: r={val['r']:.4f}  (n={val['n_frames']} frames)")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Cross-model error analysis across shared video pairs.")
    parser.add_argument(
        '--model_configs', nargs='+', required=True,
        metavar='NAME:PATH',
        help="One or more 'name:folder_path' pairs, e.g. prompthmr:temp_frames/march_17")
    parser.add_argument(
        '--output_folder', type=str, required=True,
        help="Directory where output files will be written.")
    args = parser.parse_args()

    model_configs = parse_model_configs(args.model_configs)
    aggregate_multi_model(model_configs, args.output_folder)

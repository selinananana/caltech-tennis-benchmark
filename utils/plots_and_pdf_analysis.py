import numpy as np
import os
import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer
from utils.world4d_utils import (
    compute_camera_person_angles,
    compute_depth_from_world4d,
    extract_matched_joints_by_pid_single,
    procrustes_align_two_poses
)

# =========================================================
# CONSTANTS
# =========================================================

# Standard 16:9 figure size for presentations/screens
FIGURE_WIDTH = 16
FIGURE_HEIGHT = 9
FIGURE_SIZE = (FIGURE_WIDTH, FIGURE_HEIGHT)

JOINT_NAMES = [
    'nose', 'neck', 'right_shoulder', 'right_elbow', 'right_wrist', 'left_shoulder',
    'left_elbow', 'left_wrist', 'pelvis', 'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle', 'right_eye', 'left_eye', 'right_ear',
    'left_ear', 'left_big_toe', 'left_pinky', 'left_heel', 'right_big_toe', 'right_pinky',
    "right_heel"
]

# =========================================================
# PLOTTING FUNCTIONS (RETURN FIGURES)
# =========================================================

def create_text_figure(title, body):
    """Creates a figure containing text."""
    fig = plt.figure(figsize=FIGURE_SIZE)
    plt.axis('off')
    plt.text(0.5, 0.65, title, ha='center', va='bottom', fontsize=28, weight='bold')
    plt.text(0.5, 0.45, body, ha='center', va='top', fontsize=16, wrap=True)
    return fig

def plot_pose_l2_vs_time(times, pose_l2, has_match, title, ylabel='Mean Per-Joint L2 (m)'):
    """Returns figure for pose L2 vs time plot."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    valid = has_match & ~np.isnan(pose_l2)
    print(f"[{title}] has_match={np.sum(has_match)}/{len(has_match)}, "
          f"non-nan={np.sum(~np.isnan(pose_l2))}, valid={np.sum(valid)}")

    rel_time = (times - np.min(times)) / 1000.0 if np.any(valid) else times

    ax.scatter(rel_time[valid], pose_l2[valid], s=2, alpha=0.5, color='green')
    if np.any(valid):
        mu = np.nanmean(pose_l2[valid])
        ax.axhline(mu, color='red', linestyle='--', label=f'Mean: {mu:.3f}m')
        ax.legend(fontsize=12)
        print(f"[{title}] Mean: {mu:.4f} m")
    else:
        print(f"[{title}] No valid data to compute mean.")

    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_l2_errors_combined(times, error_list, has_match, title):
    """
    Plots multiple L2 error metrics on a single axis.
    
    Args:
        times: Array of timestamps
        error_list: List of tuples [(error_array, label, color), ...]
        has_match: Boolean mask of valid frames
        title: Title of the plot
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    
    valid_global = has_match # Base mask
    rel_time = (times - np.min(times)) / 1000.0 if np.any(valid_global) else times

    for err_data, label, color in error_list:
        # Filter for current metric valid points
        valid = valid_global & ~np.isnan(err_data)
        
        if not np.any(valid):
            continue
            
        # Plot Scatter
        ax.scatter(rel_time[valid], err_data[valid], s=4, alpha=0.4, color=color, label=label)
        
        # Plot Mean Line
        mu = np.nanmean(err_data[valid])
        ax.axhline(mu, color=color, linestyle='--', linewidth=1.5, 
                   label=f'Mean {label}: {mu:.3f}m')
        
        print(f"[{label}] Mean: {mu:.4f} m")

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_ylabel('Error (meters)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Legend handling: place inside with semi-transparency
    ax.legend(fontsize=9, loc='upper right', framealpha=0.8, ncol=2)
    
    plt.tight_layout()
    return fig

def plot_calibration_comparison_summary(err_before, err_after, metric='pose_l2_procrustes_mean', 
                                       title="Calibration Improvement Summary"):
    """
    Overlays Before and After errors on a single plot to visualize improvement.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    
    # 1. Process Before Data
    valid_b = err_before['has_match'] & ~np.isnan(err_before[metric])
    times_b = (err_before['timestamp'] - np.min(err_before['timestamp'])) / 1000.0
    mu_b = np.nanmean(err_before[metric][valid_b])
    
    # 2. Process After Data
    valid_a = err_after['has_match'] & ~np.isnan(err_after[metric])
    times_a = (err_after['timestamp'] - np.min(err_after['timestamp'])) / 1000.0
    mu_a = np.nanmean(err_after[metric][valid_a])

    # Plot Scatter points for both
    ax.scatter(times_b[valid_b], err_before[metric][valid_b], s=4, alpha=0.2, color='red', label='Before Alignment')
    ax.scatter(times_a[valid_a], err_after[metric][valid_a], s=4, alpha=0.4, color='green', label='After Alignment')

    # Plot thick Mean lines
    ax.axhline(mu_b, color='darkred', linestyle='--', linewidth=2.5, label=f'Mean Before: {mu_b:.3f}m')
    ax.axhline(mu_a, color='darkgreen', linestyle='-', linewidth=2.5, label=f'Mean After: {mu_a:.3f}m')

    # Annotate improvement
    improvement = (mu_b - mu_a) / mu_b * 100
    ax.text(0.02, 0.95, f"Improvement: {improvement:.1f}%", transform=ax.transAxes, 
            fontsize=14, fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))

    ax.set_title(title, fontsize=16)
    ax.set_ylabel(f'{metric} (meters)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    return fig


def plot_pose_l2_vs_time_with_drift(
    times_calib, pose_l2_calib, has_match_calib, drift_flags_calib,
    times_uncalib, pose_l2_uncalib, has_match_uncalib, drift_flags_uncalib,
    title="L2 Error vs Time (Color-coded by Pose Drift)"
):
    """
    Plot L2 error vs time with color coding based on pose drift status.

    Shows both calibrated and uncalibrated data, with different colors
    for drifting vs non-drifting poses.

    Args:
        times_calib: Timestamps for calibrated data
        pose_l2_calib: L2 errors for calibrated data
        has_match_calib: Boolean mask for valid calibrated matches
        drift_flags_calib: List/array of drift flags (1=drifting) for calibrated
        times_uncalib: Timestamps for uncalibrated data
        pose_l2_uncalib: L2 errors for uncalibrated data
        has_match_uncalib: Boolean mask for valid uncalibrated matches
        drift_flags_uncalib: List/array of drift flags for uncalibrated
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Convert drift flags to numpy arrays
    drift_calib = np.array(drift_flags_calib) if drift_flags_calib is not None else np.zeros(len(times_calib))
    drift_uncalib = np.array(drift_flags_uncalib) if drift_flags_uncalib is not None else np.zeros(len(times_uncalib))

    # Valid masks
    valid_calib = has_match_calib & ~np.isnan(pose_l2_calib)
    valid_uncalib = has_match_uncalib & ~np.isnan(pose_l2_uncalib)

    # Relative times
    all_times = np.concatenate([times_calib[valid_calib], times_uncalib[valid_uncalib]]) if np.any(valid_calib) or np.any(valid_uncalib) else times_calib
    min_time = np.min(all_times) if len(all_times) > 0 else 0
    rel_time_calib = (times_calib - min_time) / 1000.0
    rel_time_uncalib = (times_uncalib - min_time) / 1000.0

    # Colors: calibrated = blue tones, uncalibrated = grey tones
    # Drifting = lighter, non-drifting = darker
    color_calib_drift = '#87CEEB'      # Light blue (sky blue)
    color_calib_no_drift = '#00008B'   # Dark blue
    color_uncalib_drift = '#D3D3D3'    # Light grey
    color_uncalib_no_drift = '#404040' # Dark grey

    # Plot uncalibrated first (behind)
    if np.any(valid_uncalib):
        # Non-drifting uncalibrated
        mask_uncalib_no_drift = valid_uncalib & (drift_uncalib == 0)
        if np.any(mask_uncalib_no_drift):
            ax.scatter(rel_time_uncalib[mask_uncalib_no_drift], pose_l2_uncalib[mask_uncalib_no_drift],
                      s=3, alpha=0.4, color=color_uncalib_no_drift, label='Pre-calib (no drift)', zorder=1)

        # Drifting uncalibrated
        mask_uncalib_drift = valid_uncalib & (drift_uncalib == 1)
        if np.any(mask_uncalib_drift):
            ax.scatter(rel_time_uncalib[mask_uncalib_drift], pose_l2_uncalib[mask_uncalib_drift],
                      s=3, alpha=0.4, color=color_uncalib_drift, label='Pre-calib (drifting)', zorder=2)

    # Plot calibrated (on top)
    if np.any(valid_calib):
        # Non-drifting calibrated
        mask_calib_no_drift = valid_calib & (drift_calib == 0)
        if np.any(mask_calib_no_drift):
            ax.scatter(rel_time_calib[mask_calib_no_drift], pose_l2_calib[mask_calib_no_drift],
                      s=3, alpha=0.6, color=color_calib_no_drift, label='Post-calib (no drift)', zorder=3)

        # Drifting calibrated
        mask_calib_drift = valid_calib & (drift_calib == 1)
        if np.any(mask_calib_drift):
            ax.scatter(rel_time_calib[mask_calib_drift], pose_l2_calib[mask_calib_drift],
                      s=3, alpha=0.6, color=color_calib_drift, label='Post-calib (drifting)', zorder=4)

    # Add mean lines
    if np.any(valid_calib):
        mu_calib = np.nanmean(pose_l2_calib[valid_calib])
        ax.axhline(mu_calib, color=color_calib_no_drift, linestyle='--', linewidth=1.5,
                  label=f'Post-calib mean: {mu_calib:.3f}m')

    if np.any(valid_uncalib):
        mu_uncalib = np.nanmean(pose_l2_uncalib[valid_uncalib])
        ax.axhline(mu_uncalib, color=color_uncalib_no_drift, linestyle=':', linewidth=1.5,
                  label=f'Pre-calib mean: {mu_uncalib:.3f}m')

    # Print drift statistics
    n_drift_calib = np.sum(drift_calib[valid_calib] == 1) if np.any(valid_calib) else 0
    n_total_calib = np.sum(valid_calib)
    n_drift_uncalib = np.sum(drift_uncalib[valid_uncalib] == 1) if np.any(valid_uncalib) else 0
    n_total_uncalib = np.sum(valid_uncalib)

    print(f"[{title}] Calibrated: {n_drift_calib}/{n_total_calib} drifting "
          f"({100*n_drift_calib/n_total_calib:.1f}%)" if n_total_calib > 0 else f"[{title}] No calibrated data")
    print(f"[{title}] Uncalibrated: {n_drift_uncalib}/{n_total_uncalib} drifting "
          f"({100*n_drift_uncalib/n_total_uncalib:.1f}%)" if n_total_uncalib > 0 else "")

    ax.set_title(title, fontsize=14)
    ax.set_ylabel('Mean Per-Joint L2 (m)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.legend(loc='upper right', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig


def plot_per_joint_histograms_overlaid(pj_std, pj_proc, title, use_log=False):
    """Returns figure for per-joint histograms.

    pj_std and pj_proc are lists where each entry is either:
    - None (no data)
    - An array of shape (num_matched_pids, 25) for frames with matches
    - An empty array for frames with no matches
    """
    # Flatten: collect all (25,) error arrays from all frames/PIDs
    valid_std = []
    valid_proc = []
    for s, p in zip(pj_std, pj_proc):
        if s is None or p is None:
            continue
        if isinstance(s, np.ndarray) and isinstance(p, np.ndarray):
            if s.size == 0 or p.size == 0:
                continue
            # Handle both (25,) and (N, 25) shapes
            if s.ndim == 1 and s.shape[0] == 25:
                valid_std.append(s)
                valid_proc.append(p)
            elif s.ndim == 2 and s.shape[1] == 25:
                # Multiple PIDs - add each row separately
                for i in range(s.shape[0]):
                    valid_std.append(s[i])
                    valid_proc.append(p[i])

    if not valid_std or not valid_proc:
        print(f"[{title}] No valid joint data found.")
        return None

    std_arr = np.stack(valid_std)
    proc_arr = np.stack(valid_proc)
    
    if use_log:
        eps = 1e-6
        std_arr = np.log10(std_arr + eps)
        proc_arr = np.log10(proc_arr + eps)
        title = title + " (Log Scale)"
    
    joint_means = np.mean(proc_arr, axis=0)
    sorted_idx = np.argsort(joint_means)
    best_4_idx = sorted_idx[:4]
    worst_4_idx = sorted_idx[-4:][::-1]
    
    stats_text = f"Analysis ({'Log ' if use_log else ''}Procrustes L2):\n\n"
    stats_text += "Best 4 Joints:\n"
    for idx in best_4_idx:
        jname = JOINT_NAMES[idx] if idx < len(JOINT_NAMES) else f"J{idx}"
        val = joint_means[idx]
        if use_log:
            stats_text += f"  {jname}: {val:.2f}\n"
        else:
            stats_text += f"  {jname}: {val:.3f}m\n"
        
    stats_text += "\nWorst 4 Joints:\n"
    for idx in worst_4_idx:
        jname = JOINT_NAMES[idx] if idx < len(JOINT_NAMES) else f"J{idx}"
        val = joint_means[idx]
        if use_log:
            stats_text += f"  {jname}: {val:.2f}\n"
        else:
            stats_text += f"  {jname}: {val:.3f}m\n"

    print(f"[{title}] Standard Mean: {np.mean(std_arr):.4f} | Procrustes Mean: {np.mean(proc_arr):.4f}")
    
    num_joints = std_arr.shape[1]
    cols = 6
    rows = int(np.ceil((num_joints + 1) / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=FIGURE_SIZE)
    axes = axes.flatten()
    
    gmax = max(np.percentile(std_arr, 99), np.percentile(proc_arr, 99))
    gmin = min(np.percentile(std_arr, 1), np.percentile(proc_arr, 1))
    bins = np.linspace(gmin, gmax, 21)
    
    for j in range(num_joints):
        ax = axes[j]
        d_std, d_proc = std_arr[:, j], proc_arr[:, j]
        ax.hist(d_std, bins=bins, color='steelblue', alpha=0.6, label='Original')
        ax.hist(d_proc, bins=bins, color='firebrick', alpha=0.6, label='Proc-aligned')
        ax.axvline(d_std.mean(), color='blue', linestyle='--', linewidth=1)
        ax.axvline(d_proc.mean(), color='red', linestyle='--', linewidth=1)
        
        jname = JOINT_NAMES[j] if j < len(JOINT_NAMES) else f'J{j}'
        if use_log:
            ax.set_title(f'{jname}\n{d_std.mean():.2f}|{d_proc.mean():.2f}', fontsize=7)
        else:
            ax.set_title(f'{jname}\n{d_std.mean():.3f}|{d_proc.mean():.3f}', fontsize=7)
        ax.tick_params(axis='both', labelsize=5)
        if j == 0: 
            ax.legend(fontsize=5)
        
    for j in range(num_joints, len(axes)):
        ax = axes[j]
        ax.axis('off')
        if j == num_joints:
            ax.text(0.05, 0.95, stats_text, fontsize=8, verticalalignment='top', 
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='whitesmoke', alpha=0.8),
                    transform=ax.transAxes)

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

def visualize_frame_comparison_grid_court(w1, w2, frames,
                                          cam1_name="Camera 1", cam2_name="Camera 2",
                                          title='Court View: Camera 1 (cyan) vs Camera 2 (orange)',
                                          max_frames=3,
                                          ):
    """Returns figure for court view grid."""
    viz = FastTennisVisualizer()
    frames = frames[:max_frames]
    num_frames = len(frames)
    
    if num_frames == 0:
        print("[Grid Viz Court] No frames to visualize")
        return None
    
    fig = plt.figure(figsize=FIGURE_SIZE)
    print(f"[Grid Viz Court] Generating grid for frames: {frames}")
    
    valid_frame_count = 0
    for i, f in enumerate(frames):
        if f not in w1 or f not in w2:
            continue
        m = extract_matched_joints_by_pid_single(w1[f], w2[f])
        if not m:
            continue

        valid_frame_count += 1
        j1, j2, t1, t2 = m
        cam1 = w1[f].get('camera', np.eye(4))
        cam2 = w2[f].get('camera', np.eye(4))
        
        ax1 = fig.add_subplot(2, num_frames, i + 1, projection='3d')
        _draw_court_and_skeletons(ax1, viz, j1, j2, cam1[:3,:3], cam1[:3,3], cam2[:3,:3], cam2[:3,3],
                                   t1, t2, cam1_name, cam2_name)
        ax1.set_title(f'Frame {f}\nNo Alignment', fontsize=10)
        
        pj1, pj2, pt1, pt2 = procrustes_align_two_poses(j1, j2, t1, t2)
        ax2 = fig.add_subplot(2, num_frames, num_frames + i + 1, projection='3d')
        _draw_court_and_skeletons(ax2, viz, pj1, pj2, cam1[:3,:3], cam1[:3,3], cam2[:3,:3], cam2[:3,3],
                                   pt1, t2, cam1_name, cam2_name)
        ax2.set_title(f'Procrustes Aligned', fontsize=10)

    if valid_frame_count == 0:
        plt.close(fig)
        print("[Grid Viz Court] No valid frames with matches")
        return None
    
    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def visualize_frame_comparison_grid_zoomed(
        w1, w2, frames,
        cam1_name="Camera 1",
        cam2_name="Camera 2",
        title='Zoomed View: Camera 1 (cyan) vs Camera 2 (orange)',
        max_frames=3,
    ):
    """Returns figure for zoomed skeleton view grid."""
    viz = FastTennisVisualizer()
    frames = frames[:max_frames]
    num_frames = len(frames)
    
    if num_frames == 0:
        print("[Grid Viz Zoomed] No frames to visualize")
        return None
    
    fig = plt.figure(figsize=FIGURE_SIZE)
    print(f"[Grid Viz Zoomed] Generating grid for frames: {frames}")
    
    valid_frame_count = 0
    for i, f in enumerate(frames):
        if f not in w1 or f not in w2:
            continue
        m = extract_matched_joints_by_pid_single(w1[f], w2[f])
        if not m:
            continue

        valid_frame_count += 1
        j1, j2, t1, t2 = m

        mu1, mu2 = j1.mean(0), j2.mean(0)
        ax1 = fig.add_subplot(2, num_frames, i + 1, projection='3d')
        _draw_skeletons_zoomed(ax1, viz, j1 - mu1, j2 - mu2)
        ax1.set_title(f'Frame {f}\nCentered (No Rotation)', fontsize=10)
        
        pj1, pj2, pt1, pt2 = procrustes_align_two_poses(j1, j2, t1, t2)
        ax2 = fig.add_subplot(2, num_frames, num_frames + i + 1, projection='3d')
        _draw_skeletons_zoomed(ax2, viz, pj1 - pj1.mean(0), pj2 - pj2.mean(0))
        ax2.set_title(f'Procrustes Aligned', fontsize=10)

    if valid_frame_count == 0:
        plt.close(fig)
        print("[Grid Viz Zoomed] No valid frames with matches")
        return None
    
    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def _draw_court_and_skeletons(ax, viz, j1, j2, R1, T1, R2, T2, trans1=None, trans2=None,
                               cam1_name="Cam1", cam2_name="Cam2"):
    """Draw court and skeletons with camera pose info text box.

    Args:
        R1, R2: Camera-to-world rotation matrices (from world4d['camera'][:3,:3])
        T1, T2: Camera centers in world coordinates (from world4d['camera'][:3,3])
    """
    ax.computed_zorder = False
    gf, cs, wl = viz._get_court_collections()
    ax.add_collection3d(gf)
    ax.add_collection3d(cs)
    ax.add_collection3d(wl)
    viz._draw_skeletons_batch(ax, [j1], viz.colors_cam1, 'o', '-')
    viz._draw_skeletons_batch(ax, [j2], viz.colors_cam2, 's', '--')
    # R1, T1 are now c2w (camera-to-world), so pass is_c2w=True
    viz._add_camera_fast(ax, R1, T1, ['darkred','darkgreen','darkblue'], 'black', 'o', 1.0, is_c2w=True)
    viz._add_camera_fast(ax, R2, T2, ['salmon','lightgreen','lightblue'], 'gray', '^', 1.0, is_c2w=True)
    viz._set_view_limits(ax, [])

    if trans1 is not None and trans2 is not None:
        # T1 and T2 are now camera centers directly (c2w convention)
        T1_arr = np.asarray(T1).reshape(3)
        T2_arr = np.asarray(T2).reshape(3)
        C1 = T1_arr  # Camera center in world coords
        C2 = T2_arr  # Camera center in world coords

        info_text = (
            f"{cam1_name[:8]}:\n"
            f" Cam:({C1[0]:.1f},{C1[1]:.1f},{C1[2]:.1f})\n"
            f" Root:({trans1[0]:.1f},{trans1[1]:.1f},{trans1[2]:.1f})\n"
            f"{cam2_name[:8]}:\n"
            f" Cam:({C2[0]:.1f},{C2[1]:.1f},{C2[2]:.1f})\n"
            f" Root:({trans2[0]:.1f},{trans2[1]:.1f},{trans2[2]:.1f})"
        )

        ax.text2D(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=5,
                  verticalalignment='top', family='monospace',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

def _draw_skeletons_zoomed(ax, viz, j1, j2):
    ax.computed_zorder = False
    viz._draw_skeletons_batch(ax, [j1], viz.colors_cam1, 'o', '-')
    viz._draw_skeletons_batch(ax, [j2], viz.colors_cam2, 's', '--')
    all_j = np.vstack([j1, j2])
    c = np.mean(all_j, axis=0)
    ext = np.max(np.abs(all_j - c)) + 0.2
    ax.set_xlim(c[0]-ext, c[0]+ext)
    ax.set_ylim(c[1]-ext, c[1]+ext)
    ax.set_zlim(c[2]-ext, c[2]+ext)
    ax.view_init(elev=20, azim=-60)

def plot_chunk_optimization_grid(data_list, title_suffix="", max_per_page=12):
    """
    Returns list of figures for chunk optimization grid.

    Splits into multiple pages if there are more than max_per_page chunks.

    Args:
        data_list: List of chunk optimization data
        title_suffix: Suffix for the title
        max_per_page: Maximum number of chunks per page (default 12)

    Returns:
        List of (title, figure) tuples
    """
    if not data_list:
        print("No valid chunks to plot in grid.")
        return []

    n = len(data_list)
    num_pages = math.ceil(n / max_per_page)
    figures = []

    for page in range(num_pages):
        start_idx = page * max_per_page
        end_idx = min((page + 1) * max_per_page, n)
        page_data = data_list[start_idx:end_idx]

        page_n = len(page_data)
        cols = 4
        rows = math.ceil(page_n / cols)

        fig, axes = plt.subplots(rows, cols, figsize=FIGURE_SIZE)
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        axes = axes.flatten()

        for i, item in enumerate(page_data):
            ax = axes[i]
            offsets = item['offsets']
            stats_list = item['stats']
            best_offset = item['best_offset']
            start_frame = item['start_frame']

            means = np.array([s['mean'] for s in stats_list])
            stds = np.array([s['std'] for s in stats_list])
            medians = np.array([s['median'] for s in stats_list])

            valid = ~np.isinf(means)
            if not np.any(valid):
                ax.text(0.5, 0.5, "No Valid Data", ha='center', va='center')
                ax.set_title(f'Chunk {start_frame}', fontsize=8)
                continue

            off_v = offsets[valid]
            m_v = means[valid]
            s_v = stds[valid]
            med_v = medians[valid]

            ax.fill_between(off_v, m_v-s_v, m_v+s_v, color='blue', alpha=0.15)
            ax.plot(off_v, m_v, 'bo-', label='Mean', markersize=2, linewidth=1)
            ax.plot(off_v, med_v, 'gs-', label='Median', markersize=2, linewidth=1)
            ax.axvline(best_offset, color='red', linestyle='--', linewidth=1.5,
                       label=f'Best:{best_offset:.0f}ms')

            ax.set_title(f'Chunk {start_frame}', fontsize=8)
            ax.set_xlabel('Offset (ms)', fontsize=7)
            ax.set_ylabel('Error (m)', fontsize=7)
            ax.tick_params(axis='both', labelsize=6)

            if i == 0:
                ax.legend(fontsize=5, loc='upper right')
            ax.grid(True, alpha=0.3)

        for j in range(len(page_data), len(axes)):
            axes[j].axis('off')

        page_str = f" (Page {page + 1}/{num_pages})" if num_pages > 1 else ""
        fig.suptitle(f"Chunk Optimization{title_suffix}{page_str}", fontsize=12, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        title = f"Chunk Optimization{title_suffix}{page_str}"
        figures.append((title, fig))

    return figures

def plot_optimal_offsets_vs_chunk(chunk_start_frames, best_offsets, title_suffix="", step_size=None):
    """Returns figure for optimal offsets vs chunk."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    
    valid_indices = [i for i, x in enumerate(best_offsets) if x is not None]
    
    if not valid_indices:
        print("No valid chunks found to plot Optimal Offsets.")
        plt.close(fig)
        return None

    x = np.array([chunk_start_frames[i] for i in valid_indices])
    y = np.array([best_offsets[i] for i in valid_indices])
    
    ax.plot(x, y, marker='o', linestyle='-', color='purple', linewidth=2, markersize=6)
    
    mean_val = np.mean(y)
    std_val = np.std(y)
    ax.axhline(mean_val, color='red', linestyle='--', linewidth=2, label=f"Mean: {mean_val:.1f}ms")
    ax.fill_between([x.min(), x.max()], mean_val - std_val, mean_val + std_val, 
                    color='red', alpha=0.1, label=f"±1 Std: {std_val:.1f}ms")
    
    if step_size is not None:
        ax.plot([], [], ' ', label=f"Step: {step_size:.1f}ms")
    
    ax.set_title(f"Optimal Time Offset per Chunk{title_suffix}", fontsize=14)
    ax.set_xlabel("Chunk Start Frame Index", fontsize=12)
    ax.set_ylabel("Optimal Time Offset (ms)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    print(f"[Optimal Offsets{title_suffix}] Mean: {mean_val:.2f}ms, Std: {std_val:.2f}ms")
    return fig

def plot_stacked_errors(times, trans_l2, pose_l2, has_match, title):
    """Returns figure for stacked errors plot."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGURE_SIZE, sharex=True)
    mask = has_match & ~np.isnan(trans_l2) & ~np.isnan(pose_l2)
    
    if np.any(mask):
        x = (times[mask] - np.min(times)) / 1000.0
        
        mean_trans = trans_l2[mask].mean()
        mean_pose = pose_l2[mask].mean()
        print(f"[{title}] Mean Translation Error: {mean_trans:.4f}m | Mean Pose Error: {mean_pose:.4f}m")
        
        ax1.scatter(x, trans_l2[mask], s=3, alpha=0.6, color='blue')
        ax1.axhline(mean_trans, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_trans:.3f}m')
        ax1.legend(fontsize=10)
        
        ax2.scatter(x, pose_l2[mask], s=3, alpha=0.6, color='green')
        ax2.axhline(mean_pose, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_pose:.3f}m')
        ax2.legend(fontsize=10)
    else:
        print(f"[{title}] No valid data to plot.")
    
    ax1.set_ylabel('Translation Error (m)', fontsize=11)
    ax1.set_title('Root Translation Error', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_ylabel('Pose Error (m)', fontsize=11)
    ax2.set_title('Procrustes-Aligned Pose Error', fontsize=12)
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

def plot_error_comparison(t1, y1, t2, y2, title, ylabel):
    """Returns figure for error comparison plot."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    mask1 = ~np.isnan(y1)
    mean1_val = np.nan
    if np.any(mask1):
        x1 = (t1[mask1] - np.min(t1)) / 1000.0
        mean1_val = y1[mask1].mean()
        ax.scatter(x1, y1[mask1], s=3, alpha=0.4, color='gray', label=f'Before (Mean: {mean1_val:.3f}m)')
        ax.axhline(mean1_val, color='gray', linestyle='--', linewidth=1.5)

    mask2 = ~np.isnan(y2)
    mean2_val = np.nan
    if np.any(mask2):
        x2 = (t2[mask2] - np.min(t2)) / 1000.0
        mean2_val = y2[mask2].mean()
        ax.scatter(x2, y2[mask2], s=3, alpha=0.6, color='blue', label=f'After (Mean: {mean2_val:.3f}m)')
        ax.axhline(mean2_val, color='blue', linestyle='--', linewidth=1.5)

    if not np.isnan(mean1_val) and not np.isnan(mean2_val):
        improvement = (mean1_val - mean2_val) / mean1_val * 100
        print(f"[{title}] Before: {mean1_val:.4f}m | After: {mean2_val:.4f}m | Improvement: {improvement:.1f}%")
    else:
        print(f"[{title}] Before: {mean1_val:.4f}m | After: {mean2_val:.4f}m")

    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_error_comparison_per_pid(err_before, err_after, error_key, title, ylabel):
    """
    Plot before vs after error comparison with separate series per PID.

    Args:
        err_before: Error dict from compute_all_frame_errors (before alignment)
        err_after: Error dict from compute_all_frame_errors (after alignment)
        error_key: Key for per-PID error arrays ('trans_l2' or 'pose_l2_procrustes')
        title: Plot title
        ylabel: Y-axis label

    Returns:
        fig: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    def extract_per_pid_series(err_dict):
        """Extract {pid: {'times': array, 'errors': array}} from error dict."""
        pid_data = {}
        for i in range(len(err_dict['frame_idx'])):
            if not err_dict['has_match'][i]:
                continue
            t = err_dict['timestamp'][i]
            pids = err_dict['pids'][i]
            errors = err_dict[error_key][i]
            for j, pid in enumerate(pids):
                if pid not in pid_data:
                    pid_data[pid] = {'times': [], 'errors': []}
                pid_data[pid]['times'].append(t)
                pid_data[pid]['errors'].append(errors[j])
        for pid in pid_data:
            pid_data[pid]['times'] = np.array(pid_data[pid]['times'])
            pid_data[pid]['errors'] = np.array(pid_data[pid]['errors'])
        return pid_data

    before_data = extract_per_pid_series(err_before)
    after_data = extract_per_pid_series(err_after)
    all_pids = sorted(set(before_data.keys()) | set(after_data.keys()))

    if not all_pids:
        ax.text(0.5, 0.5, "No valid PID data", ha='center', va='center')
        return fig

    # Compute global t_min for consistent time axis
    all_times = []
    for d in list(before_data.values()) + list(after_data.values()):
        all_times.append(d['times'])
    t_min = np.min(np.concatenate(all_times))

    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for idx, pid in enumerate(all_pids):
        color = colors[idx % len(colors)]

        # Before (faded)
        if pid in before_data:
            d = before_data[pid]
            x = (d['times'] - t_min) / 1000.0
            mean_val = np.mean(d['errors'])
            ax.scatter(x, d['errors'], s=3, alpha=0.25, color=color)
            ax.axhline(mean_val, color=color, linestyle=':', linewidth=1.5,
                       label=f'PID {pid} Before ({mean_val:.3f}m)')

        # After (bold)
        if pid in after_data:
            d = after_data[pid]
            x = (d['times'] - t_min) / 1000.0
            mean_val = np.mean(d['errors'])
            color_shifted = np.clip(np.array(plt.matplotlib.colors.to_rgba(color)[:3]) + 0.05, 0, 1)
            ax.scatter(x, d['errors'], s=5, alpha=0.6, color=color_shifted)
            ax.axhline(mean_val, color=color, linestyle='--', linewidth=2,
                       label=f'PID {pid} After ({mean_val:.3f}m)')

    # Print per-PID stats
    for pid in all_pids:
        before_mean = np.mean(before_data[pid]['errors']) if pid in before_data else np.nan
        after_mean = np.mean(after_data[pid]['errors']) if pid in after_data else np.nan
        if not np.isnan(before_mean) and not np.isnan(after_mean):
            improvement = (before_mean - after_mean) / before_mean * 100
            print(f"[{title}] PID {pid}: Before={before_mean:.4f}m | After={after_mean:.4f}m | Improvement={improvement:.1f}%")
        else:
            print(f"[{title}] PID {pid}: Before={before_mean:.4f}m | After={after_mean:.4f}m")

    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

def create_metrics_table_figure(
    summary_pairwise,
    summary_camera_vs_fused,
    summary_cam1_vs_fused,
    summary_cam2_vs_fused,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    skating_values=None,
    stability_values=None,
    consistency_values=None,
    n_frames=None,
):
    """
    Summary metrics table: Fused Pose, Camera 1, Camera 2, + Pairwise Consistency row.
    Columns: Translation L2, Pose L2, MPJPE, PA-MPJPE, [Foot Skating], [Stability],
             [Stab. Consist.], [Foot Vel. Consist.], [Foot Ht. Consist.].
    """
    import textwrap
    def wrap_text(text, width=16):
        if not text:
            return ""
        return textwrap.fill(text, width=width, break_long_words=True, break_on_hyphens=True)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.axis('off')

    metrics = [
        ('trans_l2', 'Translation L2'),
        ('pose_l2', 'Pose L2 (centered)'),
        ('mpjpe', 'MPJPE (world)'),
        ('pa_mpjpe', 'PA-MPJPE'),
    ]

    has_skating = skating_values is not None
    has_stability = stability_values is not None
    has_consistency = consistency_values is not None
    if has_skating:
        metrics.append(('foot_skating', 'Foot Skating'))
        metrics.append(('foot_skating_pct', '% Skating\nFrames'))
    if has_stability:
        metrics.append(('stability', 'Stability\n(Fused=|c1−c2|)'))
    if has_consistency:
        metrics.append(('stab_consistency', 'Stab.\nConsist. (m)'))
        metrics.append(('foot_vel_consistency', 'Foot Vel.\nConsist. (m/s)'))
        metrics.append(('foot_ht_consistency', 'Foot Ht.\nConsist. (m)'))

    col_labels = ['Source'] + [m_label for _, m_label in metrics]

    def build_row(label, data_dict, skating_val=None, skating_pct_val=None,
                  stability_val=None, stab_con=None, fvel_con=None, fht_con=None):
        row = [label]
        for m_key, _ in metrics:
            if m_key == 'foot_skating':
                val = skating_val if skating_val is not None else float('nan')
                row.append(f"{val:.4f}" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'foot_skating_pct':
                val = skating_pct_val if skating_pct_val is not None else float('nan')
                row.append(f"{val:.1f}%" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'stability':
                val = stability_val if stability_val is not None else float('nan')
                row.append(f"{val:.4f}m" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'stab_consistency':
                val = stab_con if stab_con is not None else float('nan')
                row.append(f"{val:.4f}m" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'foot_vel_consistency':
                val = fvel_con if fvel_con is not None else float('nan')
                row.append(f"{val:.4f}" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'foot_ht_consistency':
                val = fht_con if fht_con is not None else float('nan')
                row.append(f"{val:.4f}m" if not (val is None or np.isnan(val)) else "N/A")
            else:
                val = data_dict.get(m_key, float('nan')) if data_dict else float('nan')
                row.append(f"{val:.4f}m" if not np.isnan(val) else "N/A")
        return row

    sk = skating_values or {}
    st = stability_values or {}
    co = consistency_values or {}

    cell_text = [
        build_row('Fused Pose', summary_camera_vs_fused,
                  sk.get('fused'), sk.get('fused_pct'), st.get('fused')),
        build_row(wrap_text(f'{cam1_name}'), summary_cam1_vs_fused,
                  sk.get('cam1'), sk.get('cam1_pct'), st.get('cam1')),
        build_row(wrap_text(f'{cam2_name}'), summary_cam2_vs_fused,
                  sk.get('cam2'), sk.get('cam2_pct'), st.get('cam2')),
    ]
    if has_consistency:
        cell_text.append(build_row(
            f'{wrap_text(cam1_name)} vs\n{wrap_text(cam2_name)}',
            {},
            stab_con=co.get('stability_consistency'),
            fvel_con=co.get('foot_velocity_consistency'),
            fht_con=co.get('foot_height_consistency'),
        ))

    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    n_cols = len(col_labels)
    font_size = max(7, min(12, 14 - max(0, n_cols - 6)))
    table.set_fontsize(font_size)
    table.scale(1, 3.0)

    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')

    ax.set_title("Summary Metrics Table", fontsize=24, weight='bold', pad=20)
    if n_frames is not None:
        ax.text(0.5, 0.97, f"N = {n_frames} frames used to calculate error metrics",
                transform=ax.transAxes, ha='center', va='top', fontsize=12, color='#444444')
    plt.tight_layout()

    return fig


def create_metrics_table_figure_multi(
    summary_pairwise,
    summary_camera_vs_fused,
    per_camera_vs_fused,
    cam_names,
    skating_values=None,
    stability_values=None,
    consistency_values=None,
):
    """
    Summary metrics table for N cameras.

    Args:
        summary_pairwise: dict with keys like 'trans_l2', 'pose_l2', etc.
        summary_camera_vs_fused: dict with same keys (mean across all cameras)
        per_camera_vs_fused: dict mapping cam_name -> {metric_key: value}
        cam_names: list of camera name strings
        skating_values: dict with 'pairwise', 'fused', and per-cam keys (cam_name -> val)
        stability_values: dict with same structure as skating_values
        consistency_values: dict with 'stability_consistency', 'foot_velocity_consistency',
                            'foot_height_consistency' (pairwise cross-view agreement means)
    """
    import textwrap
    def wrap_text(text, width=14):
        if not text:
            return ""
        return textwrap.fill(text, width=width, break_long_words=True, break_on_hyphens=True)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.axis('off')

    metrics = [
        ('trans_l2', 'Translation L2'),
        ('pose_l2', 'Pose L2 (centered)'),
        ('mpjpe', 'MPJPE (world)'),
        ('pa_mpjpe', 'PA-MPJPE')
    ]

    has_skating = skating_values is not None
    has_stability = stability_values is not None
    has_consistency = consistency_values is not None
    if has_skating:
        metrics.append(('foot_skating', 'Foot Skating'))
    if has_stability:
        metrics.append(('stability', 'Stability'))
    if has_consistency:
        metrics.append(('stab_consistency', 'Stab.\nConsist. (m)'))
        metrics.append(('foot_vel_consistency', 'Foot Vel.\nConsist. (m/s)'))
        metrics.append(('foot_ht_consistency', 'Foot Ht.\nConsist. (m)'))

    col_labels = ['Comparison Type'] + [m_label for _, m_label in metrics]

    def build_row(label, data_dict, skating_val=None, stability_val=None,
                  stab_con=None, fvel_con=None, fht_con=None):
        row = [label]
        for m_key, _ in metrics:
            if m_key == 'foot_skating':
                val = skating_val if skating_val is not None else float('nan')
                row.append(f"{val:.4f}" if not np.isnan(val) else "N/A")
            elif m_key == 'stability':
                val = stability_val if stability_val is not None else float('nan')
                row.append(f"{val:.4f}m" if not np.isnan(val) else "N/A")
            elif m_key == 'stab_consistency':
                val = stab_con if stab_con is not None else float('nan')
                row.append(f"{val:.4f}m" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'foot_vel_consistency':
                val = fvel_con if fvel_con is not None else float('nan')
                row.append(f"{val:.4f}" if not (val is None or np.isnan(val)) else "N/A")
            elif m_key == 'foot_ht_consistency':
                val = fht_con if fht_con is not None else float('nan')
                row.append(f"{val:.4f}m" if not (val is None or np.isnan(val)) else "N/A")
            else:
                val = data_dict.get(m_key, float('nan'))
                row.append(f"{val:.4f}m" if not np.isnan(val) else "N/A")
        return row

    sk = skating_values or {}
    st = stability_values or {}
    co = consistency_values or {}

    cell_text = [
        build_row('Pairwise Mean', summary_pairwise,
                  sk.get('pairwise'), st.get('pairwise'),
                  stab_con=co.get('stability_consistency'),
                  fvel_con=co.get('foot_velocity_consistency'),
                  fht_con=co.get('foot_height_consistency')),
        build_row('All-Cam vs Fused', summary_camera_vs_fused,
                  sk.get('fused'), st.get('fused')),
    ]

    # Add one row per camera
    for cam_name in cam_names:
        cam_data = per_camera_vs_fused.get(cam_name, {})
        cell_text.append(
            build_row(wrap_text(f'{cam_name} vs Fused'), cam_data,
                      sk.get(cam_name), st.get(cam_name))
        )

    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')

    n_rows = len(cell_text) + 1  # +1 for header
    n_cols = len(col_labels)
    font_size = max(7, min(14, 14 - max(n_rows - 4, n_cols - 6)))
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    row_height = max(2.5, 3.5 - 0.1 * (n_rows - 4))
    table.scale(1, row_height)

    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')

    ax.set_title("Summary Metrics Table", fontsize=24, weight='bold', pad=20)
    plt.tight_layout()

    return fig


def plot_angle_vs_error_scatter_multi(angle_data, err_fused, error_key='trans_l2_mean',
                                       title="Camera Angle vs Error"):
    """
    Scatter plot of mean camera-person angle vs error for multi-camera data.

    Args:
        angle_data: dict from compute_camera_person_angles_multi with
                    'frame_indices' and 'mean_angle_per_frame'
        err_fused: error dict from compute_fused_errors_multi
        error_key: key in err_fused to plot (e.g. 'trans_l2_mean', 'pose_l2_procrustes_mean')
        title: plot title
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if not angle_data or 'mean_angle_per_frame' not in angle_data:
        ax.set_title(f'{title}\n(No angle data)', fontsize=14)
        plt.tight_layout()
        return fig

    angle_frames = np.array(angle_data['frame_indices'])
    angles = np.array(angle_data['mean_angle_per_frame'])
    frame_to_angle = dict(zip(angle_frames, angles))

    err_frames = err_fused['frame_idx']
    errors = err_fused[error_key]
    has_match = err_fused['has_match']

    plot_angles, plot_errors = [], []
    for i, fidx in enumerate(err_frames):
        if has_match[i] and fidx in frame_to_angle:
            err_val = errors[i]
            if isinstance(err_val, np.ndarray):
                if err_val.size == 0 or np.all(np.isnan(err_val)):
                    continue
                val = np.nanmean(err_val)
            else:
                if np.isnan(err_val):
                    continue
                val = err_val
            plot_angles.append(frame_to_angle[fidx])
            plot_errors.append(val)

    plot_angles = np.array(plot_angles)
    plot_errors = np.array(plot_errors)

    if len(plot_angles) > 0:
        ax.scatter(plot_angles, plot_errors, s=5, alpha=0.3, color='blue')
        x, y = plot_angles.flatten(), plot_errors.flatten()
        if len(x) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend (slope={z[0]:.4f})')
            corr = np.corrcoef(x, y)[0, 1]
            ax.set_title(f'{title}\n(r={corr:.3f}, n={len(x)})', fontsize=14)
            ax.legend(fontsize=10)
        else:
            ax.set_title(f'{title}\n(Not enough points for trend)', fontsize=14)
    else:
        ax.set_title(f'{title}\n(No valid data)', fontsize=14)

    ax.set_xlabel('Mean Camera Angle (degrees)', fontsize=12)
    ylabel = 'Translation L2 (m)' if 'trans' in error_key else 'Joint L2 (m)'
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_camera_person_angles(world4d_fused, title="Angle Between Cameras via Person"):
    """
    Plot the angle between camera-to-person lines over frames.

    Args:
        world4d_fused: Fused world4d dictionary
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    frame_indices, angles = compute_camera_person_angles(world4d_fused)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if len(frame_indices) > 0:
        ax.plot(frame_indices, angles, 'b-', linewidth=1, alpha=0.7)
        mean_angle = np.mean(angles)
        ax.axhline(mean_angle, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_angle:.1f}°')
        ax.legend(fontsize=11)
        print(f"[{title}] Mean angle: {mean_angle:.1f}°, Min: {np.min(angles):.1f}°, Max: {np.max(angles):.1f}°")
    else:
        print(f"[{title}] No valid frames to compute angles")

    ax.set_xlabel('Frame Index', fontsize=12)
    ax.set_ylabel('Angle (degrees)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sternum-angle additive model: fitting and plotting
# ---------------------------------------------------------------------------

def fit_additive_angle_model(theta_A, theta_B, errors_sq, n_bins=18):
    """Fit disagreement² = f(θ_A) + f(θ_B) via non-negative least squares.

    Bins both camera sternum angles into n_bins equal-width bins spanning
    [0°, 180°], builds a design matrix X (N × n_bins) where each row has 1s at
    the two angle bins, and solves X·f ≈ errors_sq with f ≥ 0.

    Args:
        theta_A, theta_B: (N,) sternum angles in degrees for each camera.
        errors_sq:        (N,) squared disagreement values (e.g. trans_l2²).
        n_bins:           Number of 10°-wide bins (default 18 → 0–180°).

    Returns:
        f_theta:          (n_bins,) NNLS solution for each bin.
        theta_bin_centers:(n_bins,) bin centre angles in degrees.
    """
    from scipy.optimize import nnls

    bin_edges = np.linspace(0, 180, n_bins + 1)
    theta_bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    bin_A = np.clip(np.digitize(theta_A, bin_edges[1:-1]), 0, n_bins - 1)
    bin_B = np.clip(np.digitize(theta_B, bin_edges[1:-1]), 0, n_bins - 1)

    X = np.zeros((len(errors_sq), n_bins))
    for i in range(len(errors_sq)):
        X[i, bin_A[i]] += 1.0
        X[i, bin_B[i]] += 1.0

    f_theta, _ = nnls(X, errors_sq)
    return f_theta, theta_bin_centers


def plot_f_theta(f_theta, theta_bin_centers, theta_A, theta_B, errors_sq,
                 title, ylabel):
    """Bar chart of raw per-bin means with NNLS f(θ) curve overlaid.

    For each angle bin the bar height is the mean of all errors_sq values
    where either theta_A or theta_B falls in that bin. The NNLS-fitted f(θ)
    is shown as a connected marker series. Sample counts are annotated above
    each bar.

    Args:
        f_theta:            (n_bins,) NNLS fit from fit_additive_angle_model.
        theta_bin_centers:  (n_bins,) bin centres in degrees.
        theta_A, theta_B:   (N,) per-frame sternum angles for each camera.
        errors_sq:          (N,) squared disagreement values.
        title:              Figure title.
        ylabel:             Y-axis label (e.g. 'Translation L2² (m²)').

    Returns:
        fig: Matplotlib Figure.
    """
    n_bins = len(theta_bin_centers)
    bin_edges = np.linspace(0, 180, n_bins + 1)
    bin_width = theta_bin_centers[1] - theta_bin_centers[0]

    raw_means = np.full(n_bins, np.nan)
    raw_counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = ((theta_A >= lo) & (theta_A < hi)) | ((theta_B >= lo) & (theta_B < hi))
        vals = errors_sq[mask]
        if len(vals) > 0:
            raw_means[b] = np.nanmean(vals)
            raw_counts[b] = len(vals)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Bars: raw bin means
    bar_h = np.where(np.isnan(raw_means), 0.0, raw_means)
    ax.bar(theta_bin_centers, bar_h, width=bin_width * 0.85,
           alpha=0.5, color='steelblue', label='Raw bin mean (d²)')

    # NNLS curve
    ax.plot(theta_bin_centers, f_theta, 'o-', color='crimson',
            linewidth=2, markersize=5, label='NNLS f(θ)')

    # Sample-count annotations
    ymax = max(np.nanmax(bar_h) if np.any(~np.isnan(raw_means)) else 1.0,
               np.max(f_theta) if len(f_theta) > 0 else 1.0)
    for b in range(n_bins):
        if raw_counts[b] > 0:
            ax.text(theta_bin_centers[b], bar_h[b] + ymax * 0.01,
                    str(raw_counts[b]), ha='center', va='bottom',
                    fontsize=7, color='gray')

    ax.set_xlabel('Sternum angle θ (degrees)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(-5, 185)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_angle_vs_error_scatter(world4d_fused, err_fused, error_key='trans_l2',
                                 title="Camera Angle vs Translation Error"):
    """
    Create scatter plot of camera-person angle vs error metric.

    Args:
        world4d_fused: Fused world4d dictionary
        err_fused: Error dictionary from compute_fused_errors
        error_key: Which error to plot ('trans_l2' or 'pose_l2_procrustes')
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    # Get angles
    angle_frame_indices, angles = compute_camera_person_angles(world4d_fused)

    # Create mapping from frame index to angle
    frame_to_angle = dict(zip(angle_frame_indices, angles))

    # Get errors aligned with angles
    err_frame_indices = err_fused['frame_idx']
    errors = err_fused[error_key]
    has_match = err_fused['has_match']

    # Filter to valid frames that have both angle and error
    plot_angles = []
    plot_errors = []

    for i, frame_idx in enumerate(err_frame_indices):
        if has_match[i] and frame_idx in frame_to_angle:
            # Check for NaN in the error array
            err_val = errors[i]
            
            # Handle case where err_val is an array (multiple people or shape (1,))
            if isinstance(err_val, np.ndarray):
                if err_val.size == 0 or np.all(np.isnan(err_val)):
                    continue
                # Take the mean error of all people in the frame to get a scalar
                val = np.nanmean(err_val)
            else:
                if np.isnan(err_val):
                    continue
                val = err_val

            plot_angles.append(frame_to_angle[frame_idx])
            plot_errors.append(val)

    plot_angles = np.array(plot_angles)
    plot_errors = np.array(plot_errors)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if len(plot_angles) > 0:
        ax.scatter(plot_angles, plot_errors, s=5, alpha=0.3, color='blue')

        # Add trend line
        # FIX: Ensure inputs are 1D floats
        x = plot_angles.flatten()
        y = plot_errors.flatten()
        
        if len(x) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend (slope={z[0]:.4f})')

            # Compute correlation
            corr = np.corrcoef(x, y)[0, 1]
            ax.set_title(f'{title}\n(r={corr:.3f}, n={len(x)})', fontsize=14)
            ax.legend(fontsize=10)

            print(f"[{title}] Correlation: r={corr:.3f}, n={len(x)}")
        else:
             ax.set_title(f'{title}\n(Not enough points for trend)', fontsize=14)
    else:
        ax.set_title(f'{title}\n(No valid data)', fontsize=14)
        print(f"[{title}] No valid data for scatter plot")

    ax.set_xlabel('Camera Angle (degrees)', fontsize=12)
    ylabel = 'Translation L2 Error (m)' if error_key == 'trans_l2' else 'Joint L2 Error (m)'
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

# =========================================================
# JOINT ERROR CORRELATION
# =========================================================

def analyze_joint_error_correlations(pj_errors, title_prefix="", exclude_joints=None):
    """
    Analyze correlations between joint errors across frames.
    Returns list of (title, fig) tuples.

    pj_errors is a list where each entry is either:
    - None (no data for that frame)
    - An array of shape (num_matched_pids, 25) for frames with matches
    - An empty array (0,) for frames with no matches
    """
    # Flatten: collect all (25,) error arrays from all frames/PIDs
    valid_errors = []
    for e in pj_errors:
        if e is None:
            continue
        if isinstance(e, np.ndarray):
            if e.size == 0:
                continue
            # Handle both (25,) and (N, 25) shapes
            if e.ndim == 1 and e.shape[0] == 25:
                valid_errors.append(e)
            elif e.ndim == 2 and e.shape[1] == 25:
                # Multiple PIDs - add each row separately
                for row in e:
                    valid_errors.append(row)

    if len(valid_errors) < 10:
        print(f"[Joint Correlation] Not enough valid frames ({len(valid_errors)})")
        return [], None, None

    error_matrix = np.stack(valid_errors)

    # Determine which joint indices to keep (exclude SMPL-unsupported joints if needed)
    all_indices = list(range(error_matrix.shape[1]))
    if exclude_joints:
        excluded_indices = {JOINT_NAMES.index(jname) for jname in exclude_joints
                            if jname in JOINT_NAMES}
        keep_indices = [i for i in all_indices if i not in excluded_indices]
    else:
        keep_indices = all_indices

    error_matrix = error_matrix[:, keep_indices]
    num_joints = error_matrix.shape[1]
    joint_names_used = [JOINT_NAMES[i] if i < len(JOINT_NAMES) else f'J{i}' for i in keep_indices]

    corr_matrix = np.corrcoef(error_matrix.T)

    # Reorder joints for display, skipping any that were excluded
    JOINT_DISPLAY_ORDER = [15, 16, 17, 18, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 10, 13, 11, 22, 23, 24, 14, 19, 20, 21]
    orig_to_new = {orig: new for new, orig in enumerate(keep_indices)}
    order = [orig_to_new[i] for i in JOINT_DISPLAY_ORDER if i in orig_to_new]
    corr_matrix_ordered = corr_matrix[np.ix_(order, order)]
    joint_names_ordered = [joint_names_used[i] for i in order]

    figures = []

    # --- Plot 1: Correlation Heatmap ---
    n = len(order)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    im = ax.imshow(corr_matrix_ordered, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Pearson Correlation', fontsize=11)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(joint_names_ordered, rotation=90, fontsize=7)
    ax.set_yticklabels(joint_names_ordered, fontsize=7)
    ax.set_title(f'{title_prefix}Joint Error Correlation Matrix', fontsize=14)
    ax.set_xlabel('Joint', fontsize=12)
    ax.set_ylabel('Joint', fontsize=12)
    plt.tight_layout()
    figures.append((f'{title_prefix}Joint Correlation Heatmap', fig))
    
    # --- Plot 2: Top Correlated Pairs ---
    pairs = []
    for i in range(num_joints):
        for j in range(i+1, num_joints):
            pairs.append((i, j, corr_matrix[i, j]))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)
    top_n = 15
    top_pairs = pairs_sorted[:top_n]
    
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    pair_labels = [f"{joint_names_used[p[0]][:10]} - {joint_names_used[p[1]][:10]}" for p in top_pairs]
    correlations = [p[2] for p in top_pairs]
    colors = ['firebrick' if c > 0 else 'steelblue' for c in correlations]
    
    y_pos = np.arange(len(top_pairs))
    ax.barh(y_pos, correlations, color=colors, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pair_labels, fontsize=9)
    ax.set_xlabel('Correlation Coefficient', fontsize=12)
    ax.set_title(f'{title_prefix}Top {top_n} Correlated Joint Pairs', fontsize=14)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlim(-1, 1)
    ax.grid(True, alpha=0.3, axis='x')
    
    for i, (idx, corr) in enumerate(zip(y_pos, correlations)):
        ax.text(corr + 0.02 if corr > 0 else corr - 0.02, idx, f'{corr:.2f}', 
                va='center', ha='left' if corr > 0 else 'right', fontsize=8)
    plt.tight_layout()
    figures.append((f'{title_prefix}Top Correlated Pairs', fig))
    
    # # --- Plot 3: Scatter plots for top 4 pairs ---
    # fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)
    # axes = axes.flatten()
    
    # for idx, (i, j, corr) in enumerate(top_pairs[:4]):
    #     ax = axes[idx]
    #     x = error_matrix[:, i]
    #     y = error_matrix[:, j]
    #     ax.scatter(x, y, s=3, alpha=0.3, color='blue')
    #     z = np.polyfit(x, y, 1)
    #     p = np.poly1d(z)
    #     x_line = np.linspace(x.min(), x.max(), 100)
    #     ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'r={corr:.2f}')
    #     ax.set_xlabel(f'{JOINT_NAMES[i]} Error (m)', fontsize=10)
    #     ax.set_ylabel(f'{JOINT_NAMES[j]} Error (m)', fontsize=10)
    #     ax.set_title(f'{JOINT_NAMES[i]} vs {JOINT_NAMES[j]}', fontsize=11)
    #     ax.legend(fontsize=9)
    #     ax.grid(True, alpha=0.3)
    
    # fig.suptitle(f'{title_prefix}Joint Error Scatter Plots', fontsize=12, y=0.98)
    # plt.tight_layout(rect=[0, 0, 1, 0.96])
    # figures.append((f'{title_prefix}Joint Correlation Scatter', fig))
    
    # --- Plot 4: Conditional Error Analysis ---
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE)
    axes = axes.flatten()
    
    mean_errors = np.mean(error_matrix, axis=0)
    worst_joint_indices = np.argsort(mean_errors)[-6:][::-1]
    
    for idx, joint_idx in enumerate(worst_joint_indices):
        ax = axes[idx]
        joint_errors = error_matrix[:, joint_idx]
        threshold = np.percentile(joint_errors, 75)
        high_error_mask = joint_errors >= threshold
        low_error_mask = joint_errors < np.percentile(joint_errors, 25)
        other_joints = [j for j in range(num_joints) if j != joint_idx]
        
        high_error_other_means = np.mean(error_matrix[high_error_mask][:, other_joints], axis=0)
        low_error_other_means = np.mean(error_matrix[low_error_mask][:, other_joints], axis=0)
        
        x = np.arange(len(other_joints))
        width = 0.35
        ax.bar(x - width/2, low_error_other_means, width, label='Low error frames', color='green', alpha=0.7)
        ax.bar(x + width/2, high_error_other_means, width, label='High error frames', color='red', alpha=0.7)
        ax.set_xticks(x[::4])
        ax.set_xticklabels([joint_names_used[other_joints[i]] for i in range(0, len(other_joints), 4)],
                          rotation=45, fontsize=6)
        ax.set_ylabel('Mean Error (m)', fontsize=8)
        ax.set_title(f'When {joint_names_used[joint_idx]} has high error', fontsize=9)
        if idx == 0:
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(f'{title_prefix}Conditional Joint Error Analysis', fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    figures.append((f'{title_prefix}Conditional Analysis', fig))
    
    # Print summary
    print(f"\n[Joint Correlation Analysis]")
    print(f"  Frames analyzed: {len(valid_errors)}")
    print(f"  Mean correlation (abs): {np.mean(np.abs(corr_matrix[np.triu_indices(num_joints, k=1)])):.3f}")
    print(f"  Top 5 most correlated pairs:")
    for i, j, corr in top_pairs[:5]:
        print(f"    {joint_names_used[i]} <-> {joint_names_used[j]}: r={corr:.3f}")

    return figures, corr_matrix, joint_names_used

# =========================================================
# PDF GENERATION (VECTOR GRAPHICS)
# =========================================================

def generate_summary_pdf_vector(pdf_path, figures_list):
    """
    Generate PDF with true vector graphics by saving figures directly.
    
    Args:
        pdf_path: Output PDF path
        figures_list: List of (title, fig) tuples where fig is a matplotlib Figure object
    """
    print(f"\nGenerating vector PDF at {pdf_path}...")
    try:
        with PdfPages(pdf_path) as pdf:
            for title, fig in figures_list:
                if fig is None:
                    print(f"  Warning: Figure '{title}' is None, skipping")
                    continue

                try:
                    # Ensure uniform page size across all PDF pages
                    fig.set_size_inches(FIGURE_SIZE)
                    pdf.savefig(fig)
                    plt.close(fig)
                    print(f"  Added: {title}")
                except Exception as e:
                    print(f"  Failed to add '{title}' to PDF: {e}")
                    plt.close(fig)
        print("PDF generation complete.")
    except Exception as e:
        print(f"Could not initialize PDF generation: {e}")

def save_figure_optionally(fig, output_path, save_png=False):
    """Optionally save figure to PNG for inspection."""
    if save_png and output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Saved PNG: {output_path}")

def plot_depth_vs_frame(world4d_1, world4d_2, cam1_name="Camera 1", cam2_name="Camera 2", title="Depth from Camera vs Frame"):
    """
    Plot the depth (distance) of the pose from each camera vs frame number.

    Args:
        world4d_1: First world4d dictionary
        world4d_2: Second world4d dictionary
        cam1_name: Label for camera 1
        cam2_name: Label for camera 2
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    frames1, depths1 = compute_depth_from_world4d(world4d_1)
    frames2, depths2 = compute_depth_from_world4d(world4d_2)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if frames1 and depths1:
        ax.plot(frames1, depths1, 'o-', markersize=2, alpha=0.7, color='darkred', label=f'{cam1_name}')
        mean1 = np.mean(depths1)
        ax.axhline(mean1, color='darkred', linestyle='--', linewidth=1, alpha=0.7, label=f'{cam1_name} mean: {mean1:.2f}m')

    if frames2 and depths2:
        ax.plot(frames2, depths2, 's-', markersize=2, alpha=0.7, color='darkblue', label=f'{cam2_name}')
        mean2 = np.mean(depths2)
        ax.axhline(mean2, color='darkblue', linestyle='--', linewidth=1, alpha=0.7, label=f'{cam2_name} mean: {mean2:.2f}m')

    ax.set_xlabel('Frame Index', fontsize=12)
    ax.set_ylabel('Distance from Camera (m)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if frames1:
        print(f"[{title}] {cam1_name}: mean={np.mean(depths1):.2f}m, min={np.min(depths1):.2f}m, max={np.max(depths1):.2f}m")
    if frames2:
        print(f"[{title}] {cam2_name}: mean={np.mean(depths2):.2f}m, min={np.min(depths2):.2f}m, max={np.max(depths2):.2f}m")

    return fig


# =========================================================
# TENNIS COURT CONSTANTS
# =========================================================

# Standard tennis court dimensions (meters)
COURT_LENGTH = 23.77
COURT_WIDTH = 10.97
DOUBLES_SIDELINE = 10.97
SINGLES_SIDELINE = 8.23
SERVICE_LINE_FROM_NET = 6.40
BASELINE_TO_NET = 11.885
NET_Y = COURT_WIDTH / 2  # 5.485


def draw_tennis_court_lines(ax, line_color='white', line_width=1.5, alpha=0.9):
    """
    Draw tennis court lines on a 2D axes.

    Args:
        ax: Matplotlib axes object
        line_color: Color of court lines
        line_width: Width of court lines
        alpha: Transparency of lines
    """
    # Court outline (doubles court)
    ax.plot([0, COURT_LENGTH], [0, 0], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([0, COURT_LENGTH], [COURT_WIDTH, COURT_WIDTH], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([0, 0], [0, COURT_WIDTH], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([COURT_LENGTH, COURT_LENGTH], [0, COURT_WIDTH], color=line_color, linewidth=line_width, alpha=alpha)

    # Singles sidelines
    singles_y_low = (COURT_WIDTH - SINGLES_SIDELINE) / 2  # ~1.37
    singles_y_high = (COURT_WIDTH + SINGLES_SIDELINE) / 2  # ~9.60
    ax.plot([0, COURT_LENGTH], [singles_y_low, singles_y_low], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([0, COURT_LENGTH], [singles_y_high, singles_y_high], color=line_color, linewidth=line_width, alpha=alpha)

    # Net line (center of court)
    net_x = COURT_LENGTH / 2  # ~11.885
    ax.plot([net_x, net_x], [0, COURT_WIDTH], color=line_color, linewidth=line_width * 1.5, alpha=alpha)

    # Service lines
    service_x_left = net_x - SERVICE_LINE_FROM_NET  # ~5.485
    service_x_right = net_x + SERVICE_LINE_FROM_NET  # ~18.285
    ax.plot([service_x_left, service_x_left], [singles_y_low, singles_y_high], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([service_x_right, service_x_right], [singles_y_low, singles_y_high], color=line_color, linewidth=line_width, alpha=alpha)

    # Center service lines
    ax.plot([service_x_left, net_x], [NET_Y, NET_Y], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([net_x, service_x_right], [NET_Y, NET_Y], color=line_color, linewidth=line_width, alpha=alpha)

    # Center marks on baselines
    center_mark_length = 0.1
    ax.plot([0, center_mark_length], [NET_Y, NET_Y], color=line_color, linewidth=line_width, alpha=alpha)
    ax.plot([COURT_LENGTH - center_mark_length, COURT_LENGTH], [NET_Y, NET_Y], color=line_color, linewidth=line_width, alpha=alpha)


def draw_camera_markers(ax, cam1_pos, cam2_pos, cam1_name="cam1", cam2_name="cam2",
                        cam1_zaxis=None, cam2_zaxis=None):
    """
    Draw camera position markers as circles with direction arrows on a tennis court plot.

    Args:
        ax: Matplotlib axes object
        cam1_pos: (x, y) position of camera 1 in court coordinates, or None
        cam2_pos: (x, y) position of camera 2 in court coordinates, or None
        cam1_name: Label for camera 1
        cam2_name: Label for camera 2
        cam1_zaxis: (dx, dy) z-axis direction for camera 1, or None
        cam2_zaxis: (dx, dy) z-axis direction for camera 2, or None
    """
    from matplotlib.patches import Circle

    def draw_marker(pos, label, zaxis, color):
        if pos is None:
            return
        x, y = pos
        # Draw circle marker
        circle = Circle((x, y), radius=0.5, facecolor=color, edgecolor='black',
                        linewidth=2, zorder=10, alpha=0.8)
        ax.add_patch(circle)
        # Add text label
        ax.text(x, y, label, ha='center', va='center',
                fontsize=7, fontweight='bold', color='black', zorder=11)
        # Draw z-axis direction arrow
        if zaxis is not None:
            dx, dy = zaxis
            norm = np.sqrt(dx**2 + dy**2)
            if norm > 1e-6:
                dx, dy = dx / norm * 2.0, dy / norm * 2.0  # 2m arrow length
                ax.annotate('', xy=(x + dx, y + dy), xytext=(x, y),
                           arrowprops=dict(arrowstyle='->', color=color,
                                         lw=2.5, mutation_scale=15),
                           zorder=12)

    draw_marker(cam1_pos, cam1_name, cam1_zaxis, 'cyan')
    draw_marker(cam2_pos, cam2_name, cam2_zaxis, 'orange')


def extract_camera_positions_from_world4d(world4d_fused):
    """
    Extract camera positions and z-axis directions from world4d_fused data.

    Returns:
        (cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis):
            Each pos is (x, y) tuple or None if not available.
            Each zaxis is (dx, dy) tuple (2D projection of optical axis) or None.
    """
    # Find first frame with camera data
    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]
        cam1 = frame.get('camera_1')
        cam2 = frame.get('camera_2')

        cam1_pos, cam2_pos = None, None
        cam1_zaxis, cam2_zaxis = None, None

        if cam1 is not None and isinstance(cam1, np.ndarray):
            # T_c2w is the camera center in world coordinates
            # world coord [0] = court length = plot X, world coord [1] = court width = plot Y
            cam1_pos = (cam1[0, 3], cam1[1, 3])  # (world[0], world[1]) → (plot X, plot Y)
            # Z-axis direction in world = R_c2w @ [0,0,1] = third column of R_c2w
            z_world = cam1[:3, 2]
            cam1_zaxis = (z_world[0], z_world[1])  # world[0]→plot X, world[1]→plot Y

        if cam2 is not None and isinstance(cam2, np.ndarray):
            cam2_pos = (cam2[0, 3], cam2[1, 3])  # (world[0], world[1]) → (plot X, plot Y)
            z_world = cam2[:3, 2]
            cam2_zaxis = (z_world[0], z_world[1])  # world[0]→plot X, world[1]→plot Y

        if cam1_pos is not None or cam2_pos is not None:
            return cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis

    return None, None, None, None


def plot_pose_distribution_heatmap(world4d_fused, title="Pose Distribution on Court", bins=50,
                                   cam1_name=None, cam2_name=None):
    """
    Create a heatmap showing where players are located on the tennis court.

    Args:
        world4d_fused: Fused world4d dictionary with trans_world data
        title: Plot title
        bins: Number of bins for the heatmap
        cam1_name: Optional label for camera 1 marker (if provided, draws camera markers)
        cam2_name: Optional label for camera 2 marker

    Returns:
        fig: Matplotlib figure
    """
    # Collect all trans_world (x, y) positions
    # Prefer trans_world (PID root translation); fall back to pelvis joint if absent.
    # Court layout: plot X-axis = world coord [0] (court length ~23.77m),
    #               plot Y-axis = world coord [1] (court width ~10.97m).
    x_positions = []
    y_positions = []

    PELVIS_IDX = 8  # index of pelvis joint in joints_world

    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]

        # Try trans_world first (PID root translation), then pelvis joint fallback
        if 'trans_world' in frame and frame['trans_world'] is not None:
            trans = frame['trans_world']
            if hasattr(trans, 'numpy'):
                trans = trans.numpy()
            trans = np.asarray(trans, dtype=float)
            if trans.ndim == 1:
                trans = trans[np.newaxis, :]  # (1, 3)
            for i in range(trans.shape[0]):
                x_positions.append(trans[i, 0])  # world coord [0] = court length
                y_positions.append(trans[i, 1])  # world coord [1] = court width
        elif 'joints_world' in frame and len(frame['joints_world']) > 0:
            joints = frame['joints_world']
            if hasattr(joints, 'numpy'):
                joints = joints.numpy()
            joints = np.asarray(joints, dtype=float)
            if joints.ndim == 2:
                x_positions.append(joints[PELVIS_IDX, 0])
                y_positions.append(joints[PELVIS_IDX, 1])
            elif joints.ndim == 3:
                for i in range(joints.shape[0]):
                    x_positions.append(joints[i, PELVIS_IDX, 0])
                    y_positions.append(joints[i, PELVIS_IDX, 1])

    if not x_positions:
        print(f"[{title}] No valid positions found")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid position data", ha='center', va='center')
        return fig

    x_positions = np.array(x_positions)
    y_positions = np.array(y_positions)

    # Create figure with standard size
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Set court background color (dark green/blue for contrast)
    ax.set_facecolor('#2d5016')

    # Extend range beyond court boundaries to capture players outside the lines
    COURT_BORDER = 2.0
    # Create 2D histogram / heatmap
    heatmap, xedges, yedges = np.histogram2d(
        x_positions, y_positions,
        bins=bins,
        range=[[-COURT_BORDER, COURT_LENGTH + COURT_BORDER],
               [-COURT_BORDER, COURT_WIDTH + COURT_BORDER]]
    )

    # Plot heatmap with hot colormap
    extent = [-COURT_BORDER, COURT_LENGTH + COURT_BORDER,
              -COURT_BORDER, COURT_WIDTH + COURT_BORDER]
    im = ax.imshow(
        heatmap.T,
        extent=extent,
        origin='lower',
        cmap='hot',
        aspect='auto',
        alpha=0.8
    )

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Frame Count', fontsize=11)

    # Draw tennis court lines on top
    draw_tennis_court_lines(ax, line_color='white', line_width=2, alpha=0.9)

    # Draw a clear court boundary rectangle so the border area is visible
    from matplotlib.patches import Rectangle
    court_rect = Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                           fill=False, edgecolor='white', linewidth=3,
                           alpha=1.0, zorder=5)
    ax.add_patch(court_rect)

    # Draw camera markers if names provided
    if cam1_name is not None or cam2_name is not None:
        cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis = extract_camera_positions_from_world4d(world4d_fused)
        draw_camera_markers(ax, cam1_pos, cam2_pos,
                           cam1_name=cam1_name or "cam1",
                           cam2_name=cam2_name or "cam2",
                           cam1_zaxis=cam1_zaxis, cam2_zaxis=cam2_zaxis)

    # Set axis limits and labels (with 2m border for cameras outside court)
    COURT_BORDER = 2.0
    ax.set_xlim(-COURT_BORDER, COURT_LENGTH + COURT_BORDER)
    ax.set_ylim(-COURT_BORDER, COURT_WIDTH + COURT_BORDER)
    # X-axis = world coord [0] = court long axis; Y-axis = world coord [1] = court cross axis
    ax.set_xlabel('Court Length — world coord [0] (m)', fontsize=12)
    ax.set_ylabel('Court Width — world coord [1] (m)', fontsize=12)
    ax.set_title(title, fontsize=14)

    # Ticks cover full displayed range including border
    ax.set_xticks(np.arange(-COURT_BORDER, COURT_LENGTH + COURT_BORDER + 1, 2))
    ax.set_yticks(np.arange(-COURT_BORDER, COURT_WIDTH + COURT_BORDER + 1, 2))

    plt.tight_layout()

    # Print statistics
    print(f"[{title}] Total positions: {len(x_positions)}")
    print(f"  X (world[0], court length) range: [{x_positions.min():.2f}, {x_positions.max():.2f}]m")
    print(f"  Y (world[1], court width)  range: [{y_positions.min():.2f}, {y_positions.max():.2f}]m")
    print(f"  Histogram range: x=[-{COURT_BORDER}, {COURT_LENGTH+COURT_BORDER}], "
          f"y=[-{COURT_BORDER}, {COURT_WIDTH+COURT_BORDER}]")
    out_of_range_x = np.sum((x_positions < -COURT_BORDER) | (x_positions > COURT_LENGTH + COURT_BORDER))
    out_of_range_y = np.sum((y_positions < -COURT_BORDER) | (y_positions > COURT_WIDTH + COURT_BORDER))
    if out_of_range_x > 0 or out_of_range_y > 0:
        print(f"  WARNING: {out_of_range_x} x-positions and {out_of_range_y} y-positions are outside histogram range (clipped)")

    return fig


def plot_pose_error_heatmap(world4d_fused, err_fused, title="Pose Error by Court Position", bins=30,
                           cam1_name=None, cam2_name=None, world4ds=None,
                           cam_names=None, hfov_deg=62.0):
    """
    Create a heatmap showing pose L2 error by court position.

    Args:
        world4d_fused: Fused world4d dictionary with trans_world data
        err_fused: Error dictionary from compute_fused_errors with pose_l2_procrustes_mean
        title: Plot title
        bins: Number of bins for the heatmap
        cam1_name: Optional label for camera 1 marker (if provided, draws camera markers)
        cam2_name: Optional label for camera 2 marker
        world4ds: Optional list of world4d dicts (for drawing camera FoV boundaries)
        cam_names: Optional list of camera name strings
        hfov_deg: Horizontal FOV in degrees (default 62)

    Returns:
        fig: Matplotlib figure
    """
    # Build mapping from frame_idx to error
    frame_to_error = {}
    for i, frame_idx in enumerate(err_fused['frame_idx']):
        if err_fused['has_match'][i]:
            err_val = err_fused['pose_l2_procrustes_mean'][i]
            if not np.isnan(err_val):
                frame_to_error[frame_idx] = err_val

    # Collect positions and their corresponding errors.
    # Prefer trans_world (PID root translation); fall back to pelvis joint if absent.
    # Court layout: plot X-axis = world coord [0] (court length ~23.77m),
    #               plot Y-axis = world coord [1] (court width ~10.97m).
    x_positions = []
    y_positions = []
    errors = []

    PELVIS_IDX = 8  # index of pelvis joint in joints_world

    for frame_idx in sorted(world4d_fused.keys()):
        if frame_idx not in frame_to_error:
            continue

        frame = world4d_fused[frame_idx]
        error = frame_to_error[frame_idx]

        # Only include persons observed by >=2 cameras (error is only meaningful for those)
        camera_data = frame.get('camera_data', [])

        def _has_multi_cam(person_idx):
            if not camera_data or person_idx >= len(camera_data):
                return True  # no camera_data info, don't filter
            return len(camera_data[person_idx]) >= 2

        if 'trans_world' in frame and frame['trans_world'] is not None:
            trans = frame['trans_world']
            if hasattr(trans, 'numpy'):
                trans = trans.numpy()
            trans = np.asarray(trans, dtype=float)
            if trans.ndim == 1:
                trans = trans[np.newaxis, :]
            for i in range(trans.shape[0]):
                if not _has_multi_cam(i):
                    continue
                x_positions.append(trans[i, 0])  # world coord [0] = court length
                y_positions.append(trans[i, 1])  # world coord [1] = court width
                errors.append(error)
        elif 'joints_world' in frame and len(frame['joints_world']) > 0:
            joints = frame['joints_world']
            if hasattr(joints, 'numpy'):
                joints = joints.numpy()
            joints = np.asarray(joints, dtype=float)
            if joints.ndim == 2:
                if _has_multi_cam(0):
                    x_positions.append(joints[PELVIS_IDX, 0])
                    y_positions.append(joints[PELVIS_IDX, 1])
                    errors.append(error)
            elif joints.ndim == 3:
                for i in range(joints.shape[0]):
                    if not _has_multi_cam(i):
                        continue
                    x_positions.append(joints[i, PELVIS_IDX, 0])
                    y_positions.append(joints[i, PELVIS_IDX, 1])
                    errors.append(error)

    if not x_positions:
        print(f"[{title}] No valid positions with errors found")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid position/error data", ha='center', va='center')
        return fig

    x_positions = np.array(x_positions)
    y_positions = np.array(y_positions)
    errors = np.array(errors)

    # Create figure with standard size
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Set court background color
    ax.set_facecolor('#2d5016')

    # Extend range beyond court boundaries to capture players outside the lines
    COURT_BORDER = 4.0
    # Create 2D binned statistic (mean error per bin)
    from scipy.stats import binned_statistic_2d
    stat, x_edges, y_edges, binnumber = binned_statistic_2d(
        x_positions, y_positions, errors,
        statistic='mean',
        bins=bins,
        range=[[-COURT_BORDER, COURT_LENGTH + COURT_BORDER],
               [-COURT_BORDER, COURT_WIDTH + COURT_BORDER]]
    )

    # Plot heatmap with coolwarm colormap (blue=low error, red=high error)
    extent = [-COURT_BORDER, COURT_LENGTH + COURT_BORDER,
              -COURT_BORDER, COURT_WIDTH + COURT_BORDER]
    im = ax.imshow(
        stat.T,
        extent=extent,
        origin='lower',
        cmap='coolwarm',
        aspect='auto',
        alpha=0.85,
        vmin=0.01,
        vmax=0.25
    )

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Mean Pose L2 Error (m)', fontsize=11)

    # Draw tennis court lines on top
    draw_tennis_court_lines(ax, line_color='white', line_width=2, alpha=0.9)

    # Draw a clear court boundary rectangle so the border area is visible
    from matplotlib.patches import Rectangle
    court_rect = Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                           fill=False, edgecolor='white', linewidth=3,
                           alpha=1.0, zorder=5)
    ax.add_patch(court_rect)

    # Draw camera FoV boundaries if world4ds provided
    if world4ds is not None:
        fov_cam_names = cam_names or [f'Cam {i}' for i in range(len(world4ds))]
        for cam_idx, w4d in enumerate(world4ds):
            if w4d is None or len(w4d) == 0:
                continue
            first_key = next(iter(w4d))
            cam_matrix = w4d[first_key].get('camera', np.eye(4))
            cam_pos_3d = cam_matrix[:3, 3]
            R_c2w = cam_matrix[:3, :3]
            color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]
            _draw_camera_fov_on_court(ax, cam_pos_3d, R_c2w, color,
                                       fov_cam_names[cam_idx], hfov_deg=hfov_deg)
    elif cam1_name is not None or cam2_name is not None:
        # Legacy 2-camera markers
        cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis = extract_camera_positions_from_world4d(world4d_fused)
        draw_camera_markers(ax, cam1_pos, cam2_pos,
                           cam1_name=cam1_name or "cam1",
                           cam2_name=cam2_name or "cam2",
                           cam1_zaxis=cam1_zaxis, cam2_zaxis=cam2_zaxis)

    # Set axis limits and labels (with 4m border for cameras outside court)
    COURT_BORDER = 4.0
    ax.set_xlim(-COURT_BORDER, COURT_LENGTH + COURT_BORDER)
    ax.set_ylim(-COURT_BORDER, COURT_WIDTH + COURT_BORDER)
    # X-axis = world coord [0] = court long axis; Y-axis = world coord [1] = court cross axis
    ax.set_xlabel('Court Length — world coord [0] (m)', fontsize=12)
    ax.set_ylabel('Court Width — world coord [1] (m)', fontsize=12)
    ax.set_title(title, fontsize=14)

    # Ticks cover full displayed range including border
    ax.set_xticks(np.arange(-COURT_BORDER, COURT_LENGTH + COURT_BORDER + 1, 2))
    ax.set_yticks(np.arange(-COURT_BORDER, COURT_WIDTH + COURT_BORDER + 1, 2))

    plt.tight_layout()

    # Print statistics
    print(f"[{title}] Total positions with errors: {len(x_positions)}")
    print(f"  Mean error: {np.mean(errors):.4f}m")
    print(f"  Error range: [{np.min(errors):.4f}, {np.max(errors):.4f}]m")
    print(f"  X (world[0], court length) range: [{np.min(x_positions):.2f}, {np.max(x_positions):.2f}]m")
    print(f"  Y (world[1], court width)  range: [{np.min(y_positions):.2f}, {np.max(y_positions):.2f}]m")
    print(f"  Histogram range: x=[-{COURT_BORDER}, {COURT_LENGTH+COURT_BORDER}], "
          f"y=[-{COURT_BORDER}, {COURT_WIDTH+COURT_BORDER}]")
    x_arr, y_arr = np.array(x_positions), np.array(y_positions)
    out_of_range_x = np.sum((x_arr < -COURT_BORDER) | (x_arr > COURT_LENGTH + COURT_BORDER))
    out_of_range_y = np.sum((y_arr < -COURT_BORDER) | (y_arr > COURT_WIDTH + COURT_BORDER))
    if out_of_range_x > 0 or out_of_range_y > 0:
        print(f"  WARNING: {out_of_range_x} x-positions and {out_of_range_y} y-positions are outside histogram range (clipped)")

    return fig


def extract_frame_from_video(video_path, frame_idx, video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset"):
    """
    Extract a single frame from a video file.

    Args:
        video_path: Relative video path (e.g., "folder_name/video_name")
        frame_idx: Frame index to extract
        video_base_path: Base path where videos are stored

    Returns:
        frame: np.array of shape (H, W, 3) in BGR format, or None if failed
    """
    import cv2
    import glob as _glob

    # Find the actual video file with extension.
    # First try the direct path (handles both absolute and relative video_path).
    video_name = os.path.basename(video_path)
    full_video_path = None
    for ext in ['.MOV', '.mov', '.mp4', '.MP4']:
        candidate = os.path.join(video_base_path, video_path + ext)
        if os.path.exists(candidate):
            full_video_path = candidate
            break

    # Fallback: search by video basename under any subdirectory of video_base_path.
    # This handles cases where og_video_path was stored with a wrong session folder
    # (e.g. the model's results folder instead of the dataset's session folder).
    if full_video_path is None:
        for ext in ['.MOV', '.mov', '.mp4', '.MP4']:
            matches = _glob.glob(os.path.join(video_base_path, '*', video_name + ext))
            if matches:
                full_video_path = matches[0]
                break

    if full_video_path is None:
        print(f"  Warning: Could not find video file for {video_path}")
        return None

    cap = cv2.VideoCapture(full_video_path)
    if not cap.isOpened():
        print(f"  Warning: Could not open video {full_video_path}")
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"  Warning: Could not read frame {frame_idx} from {full_video_path}")
        return None

    return frame


def generate_raw_rgb_grid_pages(w4d1, w4d2,
                                video_base_path_1, video_base_path_2,
                                n_frames=100, frames_per_page=10,
                                cam1_name="Camera 1", cam2_name="Camera 2"):
    """Return a list of figures, each a 2×frames_per_page grid of raw RGB frames.

    Row 0 = cam1 (from w4d1), row 1 = cam2 (from w4d2). No pose overlay.
    Picks the first n_frames consecutive shared frame keys where both views
    have og_rgb_frame and og_video_path set.
    """
    import cv2

    valid_keys = []
    for k in sorted(set(w4d1.keys()) & set(w4d2.keys())):
        f1, f2 = w4d1[k], w4d2[k]
        if (f1.get('og_rgb_frame') is not None and f1.get('og_video_path') is not None and
                f2.get('og_rgb_frame') is not None and f2.get('og_video_path') is not None):
            valid_keys.append(k)
        if len(valid_keys) >= n_frames:
            break

    if not valid_keys:
        print("[raw RGB grid] no frames with valid video paths found")
        return []

    figures = []
    for page_start in range(0, len(valid_keys), frames_per_page):
        page_keys = valid_keys[page_start: page_start + frames_per_page]
        n_cols = len(page_keys)
        fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2.5, 6))
        if n_cols == 1:
            axes = axes.reshape(2, 1)
        fig.suptitle(
            f"Raw RGB — Before Calibration  (frames {page_keys[0]}–{page_keys[-1]})",
            fontsize=10,
        )

        for col, k in enumerate(page_keys):
            for row, (wd, vbp) in enumerate(
                [(w4d1, video_base_path_1), (w4d2, video_base_path_2)]
            ):
                ax = axes[row, col]
                ax.axis('off')
                fd = wd[k]
                bgr = extract_frame_from_video(fd['og_video_path'], fd['og_rgb_frame'], vbp)
                if bgr is not None:
                    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                else:
                    ax.set_facecolor('black')
                if col == 0:
                    ax.set_ylabel(cam1_name if row == 0 else cam2_name, fontsize=7)
                if row == 0:
                    ax.set_title(str(k), fontsize=6)

        plt.tight_layout()
        figures.append(fig)

    return figures


def _find_nearest_rgb_frame(world4d_fused, target_frame, camera_num, max_search_frames=30):
    """
    Find the nearest frame with valid og_rgb_frame for a given camera.

    Args:
        world4d_fused: Fused world4d dictionary
        target_frame: Target frame index
        camera_num: 1 or 2 for camera_1 or camera_2
        max_search_frames: Maximum number of frames to search in each direction

    Returns:
        (nearest_frame_idx, og_rgb_frame, og_video_path, time_diff_ms) or (None, None, None, None)
    """
    og_key = f'og_rgb_frame_{camera_num}'
    path_key = f'og_video_path_{camera_num}'

    # Get target timestamp for computing time difference
    target_timestamp = world4d_fused.get(target_frame, {}).get('global_timestamp')

    # Search outward from target frame
    sorted_keys = sorted(world4d_fused.keys())
    if target_frame not in sorted_keys:
        return None, None, None, None

    target_idx = sorted_keys.index(target_frame)

    for offset in range(1, max_search_frames + 1):
        before_result = None
        after_result = None

        if target_idx - offset >= 0:
            check_frame = sorted_keys[target_idx - offset]
            frame_data = world4d_fused[check_frame]
            if frame_data.get(og_key) is not None and frame_data.get(path_key) is not None:
                td = None
                if target_timestamp and frame_data.get('global_timestamp'):
                    td = target_timestamp - frame_data['global_timestamp']
                before_result = (check_frame, frame_data[og_key], frame_data[path_key], td)

        if target_idx + offset < len(sorted_keys):
            check_frame = sorted_keys[target_idx + offset]
            frame_data = world4d_fused[check_frame]
            if frame_data.get(og_key) is not None and frame_data.get(path_key) is not None:
                td = None
                if target_timestamp and frame_data.get('global_timestamp'):
                    td = target_timestamp - frame_data['global_timestamp']
                after_result = (check_frame, frame_data[og_key], frame_data[path_key], td)

        candidates = [c for c in [before_result, after_result] if c is not None]
        if not candidates:
            continue

        def _abs_td(c):
            return abs(c[3]) if c[3] is not None else float('inf')

        return min(candidates, key=_abs_td)

    return None, None, None, None


def _project_joints_to_2d(joints_3d, R_c2w, T_c2w, K):
    """
    Project 3D joints to 2D pixel coordinates.

    Args:
        joints_3d: np.array of shape (N, J, 3) or (J, 3)
        R_c2w: camera-to-world rotation (3, 3)
        T_c2w: camera center in world coords (3,)
        K: intrinsic matrix (3, 3)

    Returns:
        points_2d: list of (u, v) tuples for valid projections (in front of camera)
    """
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ T_c2w

    if joints_3d.ndim == 2:
        joints_3d = joints_3d[np.newaxis, :, :]

    points_2d = []
    for person_joints in joints_3d:
        for joint in person_joints:
            P_cam = R_w2c @ joint + t_w2c
            if P_cam[2] <= 0:
                continue
            uvw = K @ P_cam
            u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]
            points_2d.append((u, v))
    return points_2d


def _crop_image_around_points(image, points_2d, padding_fraction=0.3, min_size=200):
    """
    Crop an image around a set of 2D points with padding.

    Args:
        image: np.array (H, W, 3)
        points_2d: list of (u, v) tuples
        padding_fraction: fraction of bbox size to add as padding
        min_size: minimum crop size in pixels

    Returns:
        cropped_image: np.array
    """
    if not points_2d:
        return image

    H, W = image.shape[:2]
    us = [p[0] for p in points_2d]
    vs = [p[1] for p in points_2d]

    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)

    width = u_max - u_min
    height = v_max - v_min

    pad_w = max(width * padding_fraction, min_size / 2)
    pad_h = max(height * padding_fraction, min_size / 2)

    x1 = max(0, int(u_min - pad_w))
    y1 = max(0, int(v_min - pad_h))
    x2 = min(W, int(u_max + pad_w))
    y2 = min(H, int(v_max + pad_h))

    # Ensure minimum size
    if x2 - x1 < min_size:
        center_x = (x1 + x2) // 2
        x1 = max(0, center_x - min_size // 2)
        x2 = min(W, center_x + min_size // 2)
    if y2 - y1 < min_size:
        center_y = (y1 + y2) // 2
        y1 = max(0, center_y - min_size // 2)
        y2 = min(H, center_y + min_size // 2)

    # Guard: return original if crop is degenerate (all points outside image bounds)
    if x2 <= x1 or y2 <= y1:
        return image

    return image[y1:y2, x1:x2]


def _apply_camera_border(ax, color_rgb, linewidth=4):
    """Apply a colored border to a subplot axis to indicate which camera took the frame."""
    for spine in ax.spines.values():
        spine.set_edgecolor(np.array(color_rgb) / 255.0)
        spine.set_linewidth(linewidth)
        spine.set_visible(True)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_raw_camera_depth_jitter(w1, w2, cam1_name="Cam 1", cam2_name="Cam 2", title="Raw Depth Jitter (Camera to Pelvis)"):
    """
    Visualizes high-frequency depth oscillation caused by monocular scale-depth ambiguity.
    Plots the absolute distance from the camera center to the pelvis joint.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for w, name, color in [(w1, cam1_name, 'blue'), (w2, cam2_name, 'red')]:
        times = []
        depths = []
        
        for k in sorted(w.keys()):
            frame = w[k]
            if 'joints_world' in frame and len(frame['joints_world']) > 0 and 'camera' in frame:
                # Get first person's pelvis (joint index 8 in your JOINT_NAMES)
                pelvis = frame['joints_world'][0][8].numpy() if hasattr(frame['joints_world'][0], 'numpy') else frame['joints_world'][0][8]
                
                # Get camera center (T_c2w)
                camera_center = frame['camera'][:3, 3]
                
                # Euclidean distance from lens to pelvis
                distance = np.linalg.norm(pelvis - camera_center)
                
                times.append(frame['global_timestamp'])
                depths.append(distance)
                
        if times:
            # Plot the raw jittery line with low opacity
            ax.plot(times, depths, label=f"{name} (Raw)", color=color, alpha=0.4, linewidth=1.5)
            
            # Plot a rolling average (smoothed) line over it to show the "true" trajectory
            window = min(15, len(depths)) # ~0.25 seconds at 60fps
            if window > 0:
                smoothed = np.convolve(depths, np.ones(window)/window, mode='valid')
                smooth_times = times[(window-1)//2 : -(window-1)//2]
                # Handle edge case where lengths might mismatch by 1 due to integer division
                if len(smooth_times) > len(smoothed):
                    smooth_times = smooth_times[:len(smoothed)]
                elif len(smoothed) > len(smooth_times):
                    smoothed = smoothed[:len(smooth_times)]
                    
                ax.plot(smooth_times, smoothed, label=f"{name} (Smoothed)", color=color, linewidth=2.5)

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("Global Timestamp (ms)", fontsize=12)
    ax.set_ylabel("Absolute Distance from Camera (meters)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    return fig


def visualize_frame_comparison_grid_rgb(
    world4d_fused,
    frames,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    title="RGB View: Projected Poses",
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    output_dir=None,
    alpha=0.4,
    zoom_in=False,
    expand_with_neighbors=False,
    neighbor_radius=2,
):
    """
    Create a 2x3 grid visualization of RGB frames with projected poses.

    When expand_with_neighbors=True, returns a list of figures (one per selected
    frame), each showing a 2x5 grid with the selected frame and neighbor_radius
    neighboring frames on each side. Each neighboring column uses that frame's
    own joints_world, showing how the pose evolves over time.

    Layout matches the court view grid pages:
    - Row 1: Camera 1 views for 3 frames
    - Row 2: Camera 2 views for 3 frames

    For each frame index, extracts the RGB image from the original video
    (if available) and projects the 3D joints onto it. If the exact frame
    is not available (due to temporal interpolation), finds the nearest
    available RGB frame and indicates the time difference.

    Args:
        world4d_fused: Fused world4d dictionary containing camera and joint data
        frames: List of frame indices to visualize (max 3)
        cam1_name: Label for camera 1
        cam2_name: Label for camera 2
        title: Overall figure title
        video_base_path: Base path where original videos are stored
        output_dir: Optional output directory. If provided, saves individual images
                   to a 'joints_on_rgb' subfolder
        alpha: Transparency of the skeleton overlay (0.0 = transparent, 1.0 = opaque)
        zoom_in: If True, crop RGB images around the projected pose instead of
                 showing the full frame

    Returns:
        fig: Matplotlib figure, or None if no valid frames
    """
    import cv2

    viz = FastTennisVisualizer()
    frames = frames[:3]  # Limit to 3 frames for grid
    num_frames = len(frames)

    if num_frames == 0:
        print("[Grid Viz RGB] No frames to visualize")
        return None

    # Create output directory for individual images if specified
    save_dir = None
    if output_dir is not None:
        save_dir = os.path.join(output_dir, "joints_on_rgb")
        os.makedirs(save_dir, exist_ok=True)

    # Define colors for legend
    # For camera 1 view: cyan = this camera's pose, orange = other camera's pose
    # For camera 2 view: orange = this camera's pose, cyan = other camera's pose
    COLOR_CAM1 = (0, 255, 255)  # Cyan (RGB)
    COLOR_CAM2 = (255, 165, 0)  # Orange (RGB)

    def _build_images_for_frame_list(frame_list):
        """Build cam1_images and cam2_images lists for a given list of frame indices."""
        c1_imgs, c2_imgs = [], []
        for f in frame_list:
            cam1_img_data = None
            cam2_img_data = None

            if f not in world4d_fused:
                c1_imgs.append(None)
                c2_imgs.append(None)
                continue

            frame_data = world4d_fused[f]

            og_rgb_frame_1 = frame_data.get('og_rgb_frame_1')
            og_rgb_frame_2 = frame_data.get('og_rgb_frame_2')
            og_video_path_1 = frame_data.get('og_video_path_1')
            og_video_path_2 = frame_data.get('og_video_path_2')

            time_diff_1 = None
            time_diff_2 = None
            is_nearest_1 = False
            is_nearest_2 = False

            if og_rgb_frame_1 is None or og_video_path_1 is None:
                nearest_frame, og_rgb_frame_1, og_video_path_1, time_diff_1 = _find_nearest_rgb_frame(
                    world4d_fused, f, 1
                )
                if og_rgb_frame_1 is not None:
                    is_nearest_1 = True

            if og_rgb_frame_2 is None or og_video_path_2 is None:
                nearest_frame, og_rgb_frame_2, og_video_path_2, time_diff_2 = _find_nearest_rgb_frame(
                    world4d_fused, f, 2
                )
                if og_rgb_frame_2 is not None:
                    is_nearest_2 = True

            if 'joints_world' not in frame_data or len(frame_data['joints_world']) == 0:
                c1_imgs.append(None)
                c2_imgs.append(None)
                continue

            cam1_joints = None
            cam2_joints = None
            if 'camera_1_data' in frame_data and frame_data['camera_1_data']:
                cam1_joints = np.stack([d['joints_world'] for d in frame_data['camera_1_data']])
            if 'camera_2_data' in frame_data and frame_data['camera_2_data']:
                cam2_joints = np.stack([d['joints_world'] for d in frame_data['camera_2_data']])

            if og_rgb_frame_1 is not None and og_video_path_1 is not None:
                rgb_frame_1 = extract_frame_from_video(og_video_path_1, og_rgb_frame_1, video_base_path)
                if rgb_frame_1 is not None:
                    cam1 = frame_data.get('camera_1', np.eye(4))
                    R_c2w_1 = cam1[:3, :3]
                    T_c2w_1 = cam1[:3, 3]
                    K_1 = frame_data.get('K_calib_1')
                    if K_1 is not None and cam1_joints is not None:
                        all_joints = cam1_joints
                        joint_colors = [COLOR_CAM1] * len(all_joints)
                        rgb_frame_1_rgb = cv2.cvtColor(rgb_frame_1, cv2.COLOR_BGR2RGB)
                        annotated = viz.project_pose_into_rgb(
                            rgb_frame_1_rgb, all_joints,
                            R_c2w_1, T_c2w_1, K_1,
                            joint_colors=joint_colors,
                            joint_labels=[None] * len(all_joints),
                            alpha=alpha
                        )
                        if zoom_in:
                            pts_2d = _project_joints_to_2d(all_joints, R_c2w_1, T_c2w_1, K_1)
                            annotated = _crop_image_around_points(annotated, pts_2d)
                        cam1_img_data = {
                            'image': annotated,
                            'frame_idx': f,
                            'og_frame': og_rgb_frame_1,
                            'is_nearest': is_nearest_1,
                            'time_diff_ms': time_diff_1
                        }

            if og_rgb_frame_2 is not None and og_video_path_2 is not None:
                rgb_frame_2 = extract_frame_from_video(og_video_path_2, og_rgb_frame_2, video_base_path)
                if rgb_frame_2 is not None:
                    cam2 = frame_data.get('camera_2', np.eye(4))
                    R_c2w_2 = cam2[:3, :3]
                    T_c2w_2 = cam2[:3, 3]
                    K_2 = frame_data.get('K_calib_2')
                    if K_2 is not None and cam2_joints is not None:
                        all_joints = cam2_joints
                        joint_colors = [COLOR_CAM2] * len(all_joints)
                        rgb_frame_2_rgb = cv2.cvtColor(rgb_frame_2, cv2.COLOR_BGR2RGB)
                        annotated = viz.project_pose_into_rgb(
                            rgb_frame_2_rgb, all_joints,
                            R_c2w_2, T_c2w_2, K_2,
                            joint_colors=joint_colors,
                            joint_labels=[None] * len(all_joints),
                            alpha=alpha
                        )
                        if zoom_in:
                            pts_2d = _project_joints_to_2d(all_joints, R_c2w_2, T_c2w_2, K_2)
                            annotated = _crop_image_around_points(annotated, pts_2d)
                        cam2_img_data = {
                            'image': annotated,
                            'frame_idx': f,
                            'og_frame': og_rgb_frame_2,
                            'is_nearest': is_nearest_2,
                            'time_diff_ms': time_diff_2
                        }

            c1_imgs.append(cam1_img_data)
            c2_imgs.append(cam2_img_data)
        return c1_imgs, c2_imgs

    def _make_grid_figure(cam1_images, cam2_images, frame_list, fig_title,
                          center_col=None):
        """Render a 2×N grid figure; highlight center_col with a thick border."""
        n_cols = len(frame_list)
        fig, axes = plt.subplots(2, n_cols, figsize=(FIGURE_SIZE[0] * n_cols / 3, FIGURE_SIZE[1]))
        if n_cols == 1:
            axes = axes.reshape(2, 1)

        def format_title(img_data, cam_name, default_frame):
            if img_data is None:
                return f"Frame {default_frame}\n{cam_name}"
            base = f"Frame {img_data['frame_idx']}\n{cam_name} (RGB #{img_data['og_frame']})"
            if img_data.get('is_nearest') and img_data.get('time_diff_ms') is not None:
                td = img_data['time_diff_ms']
                sign = '+' if td >= 0 else ''
                base += f"\n[Nearest: {sign}{td:.0f}ms]"
            return base

        for col_idx, img_data in enumerate(cam1_images):
            ax = axes[0, col_idx]
            if img_data is not None:
                ax.imshow(img_data['image'])
                ax.set_title(format_title(img_data, cam1_name,
                             frame_list[col_idx] if col_idx < len(frame_list) else ''),
                             fontsize=9)
            else:
                ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
                if col_idx < len(frame_list):
                    ax.set_title(f"Frame {frame_list[col_idx]}\n{cam1_name}", fontsize=10)
            lw = 3.0 if (center_col is not None and col_idx == center_col) else 1.0
            _apply_camera_border(ax, COLOR_CAM1, linewidth=lw)

        for col_idx, img_data in enumerate(cam2_images):
            ax = axes[1, col_idx]
            if img_data is not None:
                ax.imshow(img_data['image'])
                ax.set_title(format_title(img_data, cam2_name,
                             frame_list[col_idx] if col_idx < len(frame_list) else ''),
                             fontsize=9)
            else:
                ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
                if col_idx < len(frame_list):
                    ax.set_title(f"Frame {frame_list[col_idx]}\n{cam2_name}", fontsize=10)
            lw = 3.0 if (center_col is not None and col_idx == center_col) else 1.0
            _apply_camera_border(ax, COLOR_CAM2, linewidth=lw)

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=np.array(COLOR_CAM1)/255, edgecolor='black', label=f'{cam1_name} pose (cyan)'),
            Patch(facecolor=np.array(COLOR_CAM2)/255, edgecolor='black', label=f'{cam2_name} pose (orange)')
        ]
        fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10,
                   bbox_to_anchor=(0.5, 0.01), frameon=True)
        fig.suptitle(fig_title, fontsize=12, y=0.98)
        plt.tight_layout(rect=[0, 0.05, 1, 0.95])
        return fig

    # ---- Neighbor-expanded mode: one page per selected frame ----
    if expand_with_neighbors:
        sorted_keys = sorted(world4d_fused.keys())
        key_to_idx = {k: i for i, k in enumerate(sorted_keys)}
        result_figs = []
        for page_num, f in enumerate(frames):
            if f not in key_to_idx:
                continue
            center_idx = key_to_idx[f]
            n_cols = 2 * neighbor_radius + 1
            window_indices = [max(0, min(len(sorted_keys) - 1, center_idx + offset))
                              for offset in range(-neighbor_radius, neighbor_radius + 1)]
            window_keys = [sorted_keys[i] for i in window_indices]
            center_col = neighbor_radius  # center of the window

            c1_imgs, c2_imgs = _build_images_for_frame_list(window_keys)
            has_any = any(img is not None for img in c1_imgs + c2_imgs)
            if not has_any:
                continue

            page_title = f"{title} — Frame {f} ({page_num + 1}/{len(frames)})"
            fig = _make_grid_figure(c1_imgs, c2_imgs, window_keys, page_title,
                                    center_col=center_col)
            result_figs.append(fig)

        zoom_str = " (zoomed)" if zoom_in else ""
        print(f"[Grid Viz RGB] Created {len(result_figs)} neighbor-expanded pages{zoom_str}")
        return result_figs

    # ---- Standard mode: single 2×3 grid ----
    # Organize images by camera and frame for 2x3 grid layout
    # Row 1: Camera 1 images, Row 2: Camera 2 images
    cam1_images = []  # List of dict or None
    cam2_images = []  # List of dict or None

    for f in frames:
        cam1_img_data = None
        cam2_img_data = None

        if f not in world4d_fused:
            cam1_images.append(None)
            cam2_images.append(None)
            continue

        frame_data = world4d_fused[f]

        # Check if we have original RGB frame info
        og_rgb_frame_1 = frame_data.get('og_rgb_frame_1')
        og_rgb_frame_2 = frame_data.get('og_rgb_frame_2')
        og_video_path_1 = frame_data.get('og_video_path_1')
        og_video_path_2 = frame_data.get('og_video_path_2')

        # If exact frame not available, find nearest
        time_diff_1 = None
        time_diff_2 = None
        is_nearest_1 = False
        is_nearest_2 = False

        if og_rgb_frame_1 is None or og_video_path_1 is None:
            nearest_frame, og_rgb_frame_1, og_video_path_1, time_diff_1 = _find_nearest_rgb_frame(
                world4d_fused, f, 1
            )
            if og_rgb_frame_1 is not None:
                is_nearest_1 = True

        if og_rgb_frame_2 is None or og_video_path_2 is None:
            nearest_frame, og_rgb_frame_2, og_video_path_2, time_diff_2 = _find_nearest_rgb_frame(
                world4d_fused, f, 2
            )
            if og_rgb_frame_2 is not None:
                is_nearest_2 = True

        # Get joints and camera data
        if 'joints_world' not in frame_data or len(frame_data['joints_world']) == 0:
            cam1_images.append(None)
            cam2_images.append(None)
            continue

        # Collect joints from both cameras (if available)
        cam1_joints = None
        cam2_joints = None
        if 'camera_1_data' in frame_data and frame_data['camera_1_data']:
            cam1_joints = np.stack([d['joints_world'] for d in frame_data['camera_1_data']])
        if 'camera_2_data' in frame_data and frame_data['camera_2_data']:
            cam2_joints = np.stack([d['joints_world'] for d in frame_data['camera_2_data']])

        # Process Camera 1
        if og_rgb_frame_1 is not None and og_video_path_1 is not None:
            rgb_frame_1 = extract_frame_from_video(og_video_path_1, og_rgb_frame_1, video_base_path)
            if rgb_frame_1 is not None:
                cam1 = frame_data.get('camera_1', np.eye(4))
                R_c2w_1 = cam1[:3, :3]
                T_c2w_1 = cam1[:3, 3]
                K_1 = frame_data['K_calib_1']

                if K_1 is not None:
                    # For camera 1 view: only show this camera's own detections.
                    # Projecting cam2's estimates onto cam1's image produces an
                    # apparent "duplicate" because both cameras see the same player
                    # from nearly the same angle and GENMO's poses are very similar.
                    # Cross-camera error is quantified in the numeric metrics instead.
                    joint_sets = []
                    joint_colors = []
                    joint_labels = []

                    if cam1_joints is not None:
                        joint_sets.append(cam1_joints)
                        joint_colors.extend([COLOR_CAM1] * len(cam1_joints))
                        joint_labels.extend([None] * len(cam1_joints))

                    if joint_sets:
                        all_joints = np.concatenate(joint_sets, axis=0)
                        rgb_frame_1_rgb = cv2.cvtColor(rgb_frame_1, cv2.COLOR_BGR2RGB)
                        annotated = viz.project_pose_into_rgb(
                            rgb_frame_1_rgb, all_joints,
                            R_c2w_1, T_c2w_1, K_1,
                            joint_colors=joint_colors,
                            joint_labels=joint_labels,
                            alpha=alpha
                        )
                        if zoom_in:
                            pts_2d = _project_joints_to_2d(all_joints, R_c2w_1, T_c2w_1, K_1)
                            annotated = _crop_image_around_points(annotated, pts_2d)
                        cam1_img_data = {
                            'image': annotated,
                            'frame_idx': f,
                            'og_frame': og_rgb_frame_1,
                            'is_nearest': is_nearest_1,
                            'time_diff_ms': time_diff_1
                        }

                        # Save individual image if output_dir provided
                        if save_dir is not None:
                            img_path = os.path.join(save_dir, f"frame{f}_cam1.png")
                            try:
                                plt.imsave(img_path, np.ascontiguousarray(annotated))
                            except Exception as _e:
                                print(f"[Grid Viz RGB] Warning: could not save {img_path}: {_e}")

        # Process Camera 2
        if og_rgb_frame_2 is not None and og_video_path_2 is not None:
            rgb_frame_2 = extract_frame_from_video(og_video_path_2, og_rgb_frame_2, video_base_path)
            if rgb_frame_2 is not None:
                cam2 = frame_data.get('camera_2', np.eye(4))
                R_c2w_2 = cam2[:3, :3]
                T_c2w_2 = cam2[:3, 3]
                K_2 = frame_data.get('K_calib_2', frame_data.get('K_calib_2'))

                if K_2 is not None:
                    # For camera 2 view: only show this camera's own detections
                    # (same reasoning as camera 1 above).
                    joint_sets = []
                    joint_colors = []
                    joint_labels = []

                    if cam2_joints is not None:
                        joint_sets.append(cam2_joints)
                        joint_colors.extend([COLOR_CAM2] * len(cam2_joints))
                        joint_labels.extend([None] * len(cam2_joints))

                    if joint_sets:
                        all_joints = np.concatenate(joint_sets, axis=0)
                        rgb_frame_2_rgb = cv2.cvtColor(rgb_frame_2, cv2.COLOR_BGR2RGB)
                        annotated = viz.project_pose_into_rgb(
                            rgb_frame_2_rgb, all_joints,
                            R_c2w_2, T_c2w_2, K_2,
                            joint_colors=joint_colors,
                            joint_labels=joint_labels,
                            alpha=alpha
                        )
                        if zoom_in:
                            pts_2d = _project_joints_to_2d(all_joints, R_c2w_2, T_c2w_2, K_2)
                            annotated = _crop_image_around_points(annotated, pts_2d)
                        cam2_img_data = {
                            'image': annotated,
                            'frame_idx': f,
                            'og_frame': og_rgb_frame_2,
                            'is_nearest': is_nearest_2,
                            'time_diff_ms': time_diff_2
                        }

                        # Save individual image if output_dir provided
                        if save_dir is not None:
                            img_path = os.path.join(save_dir, f"frame{f}_cam2.png")
                            try:
                                plt.imsave(img_path, np.ascontiguousarray(annotated))
                            except Exception as _e:
                                print(f"[Grid Viz RGB] Warning: could not save {img_path}: {_e}")

        cam1_images.append(cam1_img_data)
        cam2_images.append(cam2_img_data)

    # Check if we have any valid images
    has_any_valid = any(img is not None for img in cam1_images + cam2_images)
    if not has_any_valid:
        print("[Grid Viz RGB] No valid RGB frames found")
        return None

    # Create 2x3 grid (same layout as court view pages)
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE)

    def format_title(img_data, cam_name, default_frame):
        """Format title with nearest-frame indicator if applicable."""
        if img_data is None:
            return f"Frame {default_frame}\n{cam_name}"

        base = f"Frame {img_data['frame_idx']}\n{cam_name} (RGB #{img_data['og_frame']})"
        if img_data.get('is_nearest') and img_data.get('time_diff_ms') is not None:
            time_diff = img_data['time_diff_ms']
            sign = '+' if time_diff >= 0 else ''
            base += f"\n[Nearest: {sign}{time_diff:.0f}ms]"
        return base

    # Row 1: Camera 1 views (cyan border)
    for col_idx, img_data in enumerate(cam1_images):
        ax = axes[0, col_idx]
        if img_data is not None:
            ax.imshow(img_data['image'])
            ax.set_title(format_title(img_data, cam1_name, frames[col_idx] if col_idx < len(frames) else ''),
                         fontsize=9)
        else:
            ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
            if col_idx < len(frames):
                ax.set_title(f"Frame {frames[col_idx]}\n{cam1_name}", fontsize=10)
        _apply_camera_border(ax, COLOR_CAM1)

    # Row 2: Camera 2 views (orange border)
    for col_idx, img_data in enumerate(cam2_images):
        ax = axes[1, col_idx]
        if img_data is not None:
            ax.imshow(img_data['image'])
            ax.set_title(format_title(img_data, cam2_name, frames[col_idx] if col_idx < len(frames) else ''),
                         fontsize=9)
        else:
            ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
            if col_idx < len(frames):
                ax.set_title(f"Frame {frames[col_idx]}\n{cam2_name}", fontsize=10)
        _apply_camera_border(ax, COLOR_CAM2)

    # Hide any remaining unused axes (if fewer than 3 frames)
    for col_idx in range(len(frames), 3):
        axes[0, col_idx].axis('off')
        axes[1, col_idx].axis('off')

    # Add legend at the bottom of the figure
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=np.array(COLOR_CAM1)/255, edgecolor='black', label=f'{cam1_name} pose (cyan)'),
        Patch(facecolor=np.array(COLOR_CAM2)/255, edgecolor='black', label=f'{cam2_name} pose (orange)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.01), frameon=True)

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    valid_count = sum(1 for img in cam1_images + cam2_images if img is not None)
    zoom_str = " (zoomed)" if zoom_in else ""
    print(f"[Grid Viz RGB] Created 2x3 grid with {valid_count} valid images{zoom_str}")
    if save_dir is not None:
        print(f"[Grid Viz RGB] Saved individual images to: {save_dir}")
    return fig


def visualize_frame_fused_pose_comparison_grid_rgb(
    world4d_fused,
    frames,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    title="RGB View: Fused Pose",
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    output_dir=None,
    alpha=0.4,
    zoom_in=False,
):
    """
    Create a 2x3 grid visualization of RGB frames with only the fused pose projected.

    Layout:
    - Row 1: Camera 1 views for up to 3 frames (fused pose in green)
    - Row 2: Camera 2 views for up to 3 frames (fused pose in green)

    Unlike visualize_frame_comparison_grid_rgb which shows per-camera poses
    (cyan/orange), this shows only the MLE-fused pose in green.

    Args:
        world4d_fused: Fused world4d dictionary containing camera and joint data
        frames: List of frame indices to visualize (max 3)
        cam1_name: Label for camera 1
        cam2_name: Label for camera 2
        title: Overall figure title
        video_base_path: Base path where original videos are stored
        output_dir: Optional output directory. If provided, saves individual images
                   to a 'fused_pose_on_rgb' subfolder
        alpha: Transparency of the skeleton overlay (0.0 = transparent, 1.0 = opaque)
        zoom_in: If True, crop RGB images around the projected pose instead of
                 showing the full frame

    Returns:
        fig: Matplotlib figure, or None if no valid frames
    """
    import cv2

    viz = FastTennisVisualizer()
    frames = frames[:3]
    num_frames = len(frames)

    if num_frames == 0:
        print("[Grid Viz Fused RGB] No frames to visualize")
        return None

    save_dir = None
    if output_dir is not None:
        save_dir = os.path.join(output_dir, "fused_pose_on_rgb")
        os.makedirs(save_dir, exist_ok=True)

    COLOR_FUSED = (0, 255, 0)  # Green for fused pose

    cam1_images = []
    cam2_images = []

    for f in frames:
        cam1_img_data = None
        cam2_img_data = None

        if f not in world4d_fused:
            cam1_images.append(None)
            cam2_images.append(None)
            continue

        frame_data = world4d_fused[f]

        # Get fused joints
        if 'joints_world' not in frame_data or len(frame_data['joints_world']) == 0:
            cam1_images.append(None)
            cam2_images.append(None)
            continue

        fused_joints = frame_data['joints_world']
        if hasattr(fused_joints, 'numpy'):
            fused_joints = fused_joints.numpy()
        if fused_joints.ndim == 2:
            fused_joints = fused_joints[np.newaxis, :, :]

        # Filter joints by pid_source so each camera only shows its own detections
        pid_source = frame_data.get('pid_source', None)
        if pid_source is not None and len(pid_source) == len(fused_joints):
            cam1_mask = [i for i, s in enumerate(pid_source) if s in ('cam1', 'both')]
            cam2_mask = [i for i, s in enumerate(pid_source) if s in ('cam2', 'both')]
            fused_joints_cam1 = fused_joints[cam1_mask] if cam1_mask else fused_joints[:0]
            fused_joints_cam2 = fused_joints[cam2_mask] if cam2_mask else fused_joints[:0]
        else:
            fused_joints_cam1 = fused_joints
            fused_joints_cam2 = fused_joints

        # Find RGB frame info (with nearest-frame fallback)
        og_rgb_frame_1 = frame_data.get('og_rgb_frame_1')
        og_rgb_frame_2 = frame_data.get('og_rgb_frame_2')
        og_video_path_1 = frame_data.get('og_video_path_1')
        og_video_path_2 = frame_data.get('og_video_path_2')

        time_diff_1, time_diff_2 = None, None
        is_nearest_1, is_nearest_2 = False, False

        if og_rgb_frame_1 is None or og_video_path_1 is None:
            _, og_rgb_frame_1, og_video_path_1, time_diff_1 = _find_nearest_rgb_frame(
                world4d_fused, f, 1
            )
            if og_rgb_frame_1 is not None:
                is_nearest_1 = True

        if og_rgb_frame_2 is None or og_video_path_2 is None:
            _, og_rgb_frame_2, og_video_path_2, time_diff_2 = _find_nearest_rgb_frame(
                world4d_fused, f, 2
            )
            if og_rgb_frame_2 is not None:
                is_nearest_2 = True

        joint_colors_cam1 = [COLOR_FUSED] * len(fused_joints_cam1)
        joint_labels_cam1 = [None] * len(fused_joints_cam1)
        joint_colors_cam2 = [COLOR_FUSED] * len(fused_joints_cam2)
        joint_labels_cam2 = [None] * len(fused_joints_cam2)

        # Process Camera 1 — only project joints detected by cam1 (or both cameras)
        if og_rgb_frame_1 is not None and og_video_path_1 is not None:
            rgb_frame_1 = extract_frame_from_video(og_video_path_1, og_rgb_frame_1, video_base_path)
            if rgb_frame_1 is not None:
                cam1 = frame_data.get('camera_1', np.eye(4))
                R_c2w_1 = cam1[:3, :3]
                T_c2w_1 = cam1[:3, 3]
                K_1 = frame_data['K_calib_1']

                if K_1 is not None and len(fused_joints_cam1) > 0:
                    rgb_frame_1_rgb = cv2.cvtColor(rgb_frame_1, cv2.COLOR_BGR2RGB)
                    annotated = viz.project_pose_into_rgb(
                        rgb_frame_1_rgb, fused_joints_cam1,
                        R_c2w_1, T_c2w_1, K_1,
                        joint_colors=joint_colors_cam1,
                        joint_labels=joint_labels_cam1,
                        alpha=alpha
                    )
                    if zoom_in:
                        pts_2d = _project_joints_to_2d(fused_joints_cam1, R_c2w_1, T_c2w_1, K_1)
                        annotated = _crop_image_around_points(annotated, pts_2d)
                    cam1_img_data = {
                        'image': annotated,
                        'frame_idx': f,
                        'og_frame': og_rgb_frame_1,
                        'is_nearest': is_nearest_1,
                        'time_diff_ms': time_diff_1
                    }
                    if save_dir is not None:
                        img_path = os.path.join(save_dir, f"frame{f}_cam1.png")
                        try:
                            plt.imsave(img_path, np.ascontiguousarray(annotated))
                        except Exception as _e:
                            print(f"[Grid Viz Fused RGB] Warning: could not save {img_path}: {_e}")

        # Process Camera 2 — only project joints detected by cam2 (or both cameras)
        if og_rgb_frame_2 is not None and og_video_path_2 is not None:
            rgb_frame_2 = extract_frame_from_video(og_video_path_2, og_rgb_frame_2, video_base_path)
            if rgb_frame_2 is not None:
                cam2 = frame_data.get('camera_2', np.eye(4))
                R_c2w_2 = cam2[:3, :3]
                T_c2w_2 = cam2[:3, 3]
                K_2 = frame_data.get('K_calib_2')

                if K_2 is not None and len(fused_joints_cam2) > 0:
                    rgb_frame_2_rgb = cv2.cvtColor(rgb_frame_2, cv2.COLOR_BGR2RGB)
                    annotated = viz.project_pose_into_rgb(
                        rgb_frame_2_rgb, fused_joints_cam2,
                        R_c2w_2, T_c2w_2, K_2,
                        joint_colors=joint_colors_cam2,
                        joint_labels=joint_labels_cam2,
                        alpha=alpha
                    )
                    if zoom_in:
                        pts_2d = _project_joints_to_2d(fused_joints_cam2, R_c2w_2, T_c2w_2, K_2)
                        annotated = _crop_image_around_points(annotated, pts_2d)
                    cam2_img_data = {
                        'image': annotated,
                        'frame_idx': f,
                        'og_frame': og_rgb_frame_2,
                        'is_nearest': is_nearest_2,
                        'time_diff_ms': time_diff_2
                    }
                    if save_dir is not None:
                        img_path = os.path.join(save_dir, f"frame{f}_cam2.png")
                        try:
                            plt.imsave(img_path, np.ascontiguousarray(annotated))
                        except Exception as _e:
                            print(f"[Grid Viz Fused RGB] Warning: could not save {img_path}: {_e}")

        cam1_images.append(cam1_img_data)
        cam2_images.append(cam2_img_data)

    # Check if we have any valid images
    has_any_valid = any(img is not None for img in cam1_images + cam2_images)
    if not has_any_valid:
        print("[Grid Viz Fused RGB] No valid RGB frames found")
        return None

    # Create 2x3 grid
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE)

    def format_title(img_data, cam_name, default_frame):
        if img_data is None:
            return f"Frame {default_frame}\n{cam_name}"
        base = f"Frame {img_data['frame_idx']}\n{cam_name} (RGB #{img_data['og_frame']})"
        if img_data.get('is_nearest') and img_data.get('time_diff_ms') is not None:
            time_diff = img_data['time_diff_ms']
            sign = '+' if time_diff >= 0 else ''
            base += f"\n[Nearest: {sign}{time_diff:.0f}ms]"
        return base

    # Row 1: Camera 1 views (cyan border)
    for col_idx, img_data in enumerate(cam1_images):
        ax = axes[0, col_idx]
        if img_data is not None:
            ax.imshow(img_data['image'])
            ax.set_title(format_title(img_data, cam1_name, frames[col_idx] if col_idx < len(frames) else ''),
                         fontsize=9)
        else:
            ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
            if col_idx < len(frames):
                ax.set_title(f"Frame {frames[col_idx]}\n{cam1_name}", fontsize=10)
        _apply_camera_border(ax, (0, 255, 255))  # Cyan for cam1

    # Row 2: Camera 2 views (orange border)
    for col_idx, img_data in enumerate(cam2_images):
        ax = axes[1, col_idx]
        if img_data is not None:
            ax.imshow(img_data['image'])
            ax.set_title(format_title(img_data, cam2_name, frames[col_idx] if col_idx < len(frames) else ''),
                         fontsize=9)
        else:
            ax.text(0.5, 0.5, "No RGB available", ha='center', va='center', fontsize=10)
            if col_idx < len(frames):
                ax.set_title(f"Frame {frames[col_idx]}\n{cam2_name}", fontsize=10)
        _apply_camera_border(ax, (255, 165, 0))  # Orange for cam2

    for col_idx in range(len(frames), 3):
        axes[0, col_idx].axis('off')
        axes[1, col_idx].axis('off')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=np.array(COLOR_FUSED)/255, edgecolor='black', label='Fused pose (green)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=1, fontsize=10,
               bbox_to_anchor=(0.5, 0.01), frameon=True)

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    valid_count = sum(1 for img in cam1_images + cam2_images if img is not None)
    zoom_str = " (zoomed)" if zoom_in else ""
    print(f"[Grid Viz Fused RGB] Created 2x3 grid with {valid_count} valid images{zoom_str}")
    if save_dir is not None:
        print(f"[Grid Viz Fused RGB] Saved individual images to: {save_dir}")
    return fig


def plot_pose_drift_speed(drift_stats_1, drift_stats_2, fused_stats,
                          cam1_name="Camera 1", cam2_name="Camera 2",
                          title="Pose Translation Speed vs Frame",
                          plot_size=2):
   
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    threshold = drift_stats_1.get('max_velocity_threshold', 6.7056)
    
    source_colors = ['#1f77b4', '#d62728', '#2ca02c'] 
    
    has_data = False
    stats_list = [
        (drift_stats_1, cam1_name, source_colors[0]), 
        (drift_stats_2, cam2_name, source_colors[1]),
        (fused_stats, "Fused Pose", source_colors[2])
    ]

    for drift_stats, source_label, color in stats_list:
        pid_velocities = drift_stats.get('pid_velocities', {})
        if not pid_velocities:
            continue

        for idx, (pid, vel_data) in enumerate(sorted(pid_velocities.items())):
            if not vel_data:
                continue
            frames = [v[0] for v in vel_data]
            speeds = [v[1] for v in vel_data]
            
            # Plot using the source-specific color
            # Marker is consistent ('o') across all to keep the focus on color
            ax.scatter(frames, speeds, s=plot_size, alpha=0.4, color=color, 
                       marker='o', label=f'{source_label} (PID {pid})')
            has_data = True

    if not has_data:
        ax.text(0.5, 0.5, "No velocity data", ha='center', va='center', transform=ax.transAxes)
    else:
        ax.axhline(threshold, color='black', linestyle='--', linewidth=2,
                   label=f'Drift threshold ({threshold:.1f} m/s)')
        
        ax.set_ylabel('Translation Speed (m/s)', fontsize=11)
        ax.set_xlabel('Frame Index', fontsize=11)
        ax.set_title(title, fontsize=14)
        
        # Move legend outside to accommodate multiple PIDs
        ax.legend(fontsize=8, loc='upper right', frameon=True, framealpha=0.7, ncol=1)
        ax.grid(True, alpha=0.2)

    # plt.tight_layout(rect=[0, 0, 0.82, 0.96]) 
    return fig


def plot_per_pid_l2_errors(err_dict, title="Per-PID Pose L2 Error"):
    """
    Plot L2 errors for each matched PID separately.

    Args:
        err_dict: Error dictionary from compute_all_frame_errors with:
            - 'frame_idx': array of frame indices
            - 'timestamp': array of timestamps
            - 'pids': list of lists, pids[i] = PIDs matched in frame i
            - 'pose_l2_procrustes': list of arrays, each shape (num_matched,)
            - 'has_match': boolean array

    Returns:
        fig: Matplotlib figure, or None if no valid data
    """
    frame_indices = err_dict['frame_idx']
    timestamps = err_dict['timestamp']
    pids_per_frame = err_dict.get('pids', [])
    pose_errors = err_dict.get('pose_l2_procrustes', [])
    has_match = err_dict['has_match']

    if not pids_per_frame:
        print(f"[{title}] No PID data available")
        return None

    # Collect all unique PIDs and their error traces
    pid_traces = {}  # pid -> list of (timestamp, error)

    for i, frame_idx in enumerate(frame_indices):
        if not has_match[i]:
            continue
        if i >= len(pids_per_frame) or i >= len(pose_errors):
            continue

        frame_pids = pids_per_frame[i]
        frame_errors = pose_errors[i]

        if len(frame_pids) == 0 or len(frame_errors) == 0:
            continue

        timestamp = timestamps[i]

        for j, pid in enumerate(frame_pids):
            if j >= len(frame_errors):
                continue
            error = frame_errors[j]
            if np.isnan(error):
                continue

            if pid not in pid_traces:
                pid_traces[pid] = []
            pid_traces[pid].append((timestamp, error))

    if not pid_traces:
        print(f"[{title}] No valid PID traces found")
        return None

    # Sort PIDs by number of observations (most common first)
    sorted_pids = sorted(pid_traces.keys(), key=lambda p: len(pid_traces[p]), reverse=True)

    # Create figure
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Color palette
    colors = plt.cm.tab10.colors

    for idx, pid in enumerate(sorted_pids):
        trace = pid_traces[pid]
        if len(trace) < 10:  # Skip PIDs with very few observations
            continue

        times = np.array([t[0] for t in trace])
        errors = np.array([t[1] for t in trace])

        # Normalize time to start at 0
        rel_time = (times - np.min(timestamps)) / 1000.0

        color = colors[idx % len(colors)]
        mean_err = np.mean(errors)
        ax.scatter(rel_time, errors, s=3, alpha=0.4, color=color,
                   label=f'PID {pid} (n={len(trace)}, mean={mean_err:.3f}m)')

    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Procrustes Pose L2 Error (m)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=9, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    print(f"[{title}] Found {len(sorted_pids)} unique PIDs")
    for pid in sorted_pids[:5]:
        errors = [t[1] for t in pid_traces[pid]]
        print(f"  PID {pid}: n={len(errors)}, mean={np.mean(errors):.4f}m")

    return fig


# ============================================================================
# Multi-camera (N-camera) plotting functions
# ============================================================================

# Color palette for up to 6 cameras
MULTI_CAM_COLORS = ['#00CED1', '#FF8C00', '#32CD32', '#FF00FF', '#FFD700', '#FF69B4']
MULTI_CAM_NAMES = ['cyan', 'orange', 'lime', 'magenta', 'gold', 'pink']
FUSED_COLOR = '#8A2BE2'  # purple


def plot_error_dict_timeseries(error_dict, metric_key, title, ylabel=None, cam_names=None, ax=None):
    # If no axis is provided, create a new figure
    if ax is None:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    else:
        fig = ax.get_figure()

    timestamps = error_dict['timestamps']
    mean_vals = error_dict['mean_fused_pose_error'][metric_key]

    # Convert timestamps (ms) to relative seconds
    t0 = np.nanmin(timestamps) if len(timestamps) > 0 else 0.0
    rel_time = (timestamps - t0) / 1000.0

    # Plot mean (thick black line)
    valid = ~np.isnan(mean_vals)
    ax.plot(rel_time[valid], mean_vals[valid], color='black', linewidth=2,
            label='Mean (all cameras)', alpha=0.9, zorder=10)

    # Plot per-camera lines
    cam_keys = [k for k in error_dict.keys()
                if k.endswith('_fused_pose') and k != 'mean_fused_pose_error']

    for idx, cam_key in enumerate(sorted(cam_keys)):
        cam_vals = error_dict[cam_key][metric_key]
        cam_valid = ~np.isnan(cam_vals)
        cam_label = cam_key.replace('_fused_pose', '')
        color = MULTI_CAM_COLORS[idx % len(MULTI_CAM_COLORS)]
        ax.plot(rel_time[cam_valid], cam_vals[cam_valid], color=color,
                linewidth=1, alpha=0.7, label=cam_label)

    # Standard formatting
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel(ylabel or metric_key, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.6)
    ax.grid(True, alpha=0.3)

    return fig


def plot_l2_with_error_bands(times, mean_errors, std_errors, title, ylabel,
                              pair_errors=None, pair_labels=None, cam_names=None,
                              baseline_mean=None):
    """
    Plot mean L2 error with ±1 std shaded band, optionally overlaying per-pair traces.

    Args:
        times: Array of timestamps
        mean_errors: Array of mean errors per frame
        std_errors: Array of std errors per frame
        title: Plot title
        ylabel: Y-axis label
        pair_errors: Optional dict (i,j) -> array of per-frame errors
        pair_labels: Optional list of (i,j) pair tuples
        cam_names: Optional list of camera names for legend
        baseline_mean: Optional float, mean L2 before temporal alignment (shown as dashed line)

    Returns:
        fig: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    valid = ~np.isnan(mean_errors)
    if not np.any(valid):
        ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=14)
        return fig

    rel_time = (times - np.min(times)) / 1000.0

    # Plot individual pair traces if provided
    if pair_errors is not None and pair_labels is not None:
        for idx, (i, j) in enumerate(pair_labels):
            pair_vals = pair_errors.get((i, j))
            if pair_vals is None:
                continue
            pair_valid = ~np.isnan(pair_vals)
            if not np.any(pair_valid):
                continue
            color = MULTI_CAM_COLORS[idx % len(MULTI_CAM_COLORS)]
            label_i = cam_names[i] if cam_names else f'Cam {i}'
            label_j = cam_names[j] if cam_names else f'Cam {j}'
            ax.scatter(rel_time[pair_valid], pair_vals[pair_valid], s=1, alpha=0.9,
                       color=color, label=f'{label_i} vs {label_j}')

    # Plot mean line
    ax.plot(rel_time[valid], mean_errors[valid], color='black', linewidth=1.5,
            alpha=0.5, label=f'Mean: {np.nanmean(mean_errors[valid]):.3f}m', zorder=5)

    # Plot ±1 std band
    upper = mean_errors + std_errors
    lower = np.maximum(mean_errors - std_errors, 0)
    ax.fill_between(rel_time, lower, upper, alpha=0.2, color='blue',
                    label='±1 std', zorder=3)

    # Baseline reference line
    if baseline_mean is not None:
        ax.axhline(baseline_mean, color='red', linestyle='--', linewidth=1.5,
                   alpha=0.7, label=f'Before alignment: {baseline_mean:.3f}m', zorder=6)

    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    print(f"[{title}] Mean: {np.nanmean(mean_errors[valid]):.4f}m, "
          f"Mean Std: {np.nanmean(std_errors[valid]):.4f}m")

    return fig


def plot_per_pair_l2(times, pair_errors_dict, pair_labels, title, ylabel, cam_names=None,
                     baseline_per_pair=None):
    """
    Grid of subplots, one per camera pair, each showing L2 vs time.

    Args:
        times: Array of timestamps
        pair_errors_dict: Dict (i,j) -> array of per-frame errors
        pair_labels: List of (i,j) pair tuples
        title: Overall title
        ylabel: Y-axis label
        cam_names: Optional list of camera names
        baseline_per_pair: Optional dict (i,j) -> float, mean baseline L2 per pair

    Returns:
        fig: Matplotlib figure (or None if no valid pairs)
    """
    # Filter pairs with at least some valid data
    valid_pairs = []
    for pair in pair_labels:
        vals = pair_errors_dict.get(pair)
        if vals is not None and np.any(~np.isnan(vals)):
            valid_pairs.append(pair)

    if not valid_pairs:
        return None

    n_pairs = len(valid_pairs)
    cols = min(3, n_pairs)
    rows = math.ceil(n_pairs / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT * rows / 2))
    if n_pairs == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    rel_time = (times - np.min(times)) / 1000.0

    for idx, (i, j) in enumerate(valid_pairs):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]
        vals = pair_errors_dict[(i, j)]
        valid = ~np.isnan(vals)

        color = MULTI_CAM_COLORS[idx % len(MULTI_CAM_COLORS)]
        label_i = cam_names[i] if cam_names else f'Cam {i}'
        label_j = cam_names[j] if cam_names else f'Cam {j}'

        ax.scatter(rel_time[valid], vals[valid], s=2, alpha=0.5, color=color)
        if np.any(valid):
            mu = np.nanmean(vals[valid])
            ax.axhline(mu, color='red', linestyle='--', linewidth=1,
                       label=f'After: {mu:.3f}m')
        # Baseline line if available
        if baseline_per_pair is not None:
            bl_val = baseline_per_pair.get((i, j))
            if bl_val is not None:
                ax.axhline(bl_val, color='gray', linestyle=':', linewidth=1.5,
                           alpha=0.7, label=f'Before: {bl_val:.3f}m')
        ax.set_title(f'{label_i} vs {label_j}', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlabel('Time (s)', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n_pairs, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.02, wrap=True)
    plt.tight_layout()
    return fig


def visualize_frame_comparison_grid_court_multi(world4ds, frames, cam_names=None,
                                                 title='Court View: Multi-Camera Comparison'):
    """
    Court view grid showing ALL cameras and ALL PIDs together in each cell.
    Each column is a frame; single row with all cameras overlayed.

    Args:
        world4ds: List of N world4d dicts
        frames: List of frame indices to visualize
        cam_names: List of camera name strings
        title: Overall title

    Returns:
        fig: Matplotlib figure or None
    """
    viz = FastTennisVisualizer()
    frames = frames[:3]
    num_frames = len(frames)
    N = len(world4ds)

    if num_frames == 0 or N == 0:
        return None

    if cam_names is None:
        cam_names = [f'Camera {i}' for i in range(N)]

    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    valid_count = 0
    for col, f in enumerate(frames):
        ax = fig.add_subplot(1, num_frames, col + 1, projection='3d')
        ax.computed_zorder = False
        gf, cs, wl = viz._get_court_collections()
        ax.add_collection3d(gf)
        ax.add_collection3d(cs)
        ax.add_collection3d(wl)

        for cam_idx in range(N):
            w4d = world4ds[cam_idx]
            if f not in w4d:
                continue
            frame = w4d[f]
            if 'joints_world' not in frame:
                continue
            joints = frame['joints_world'].numpy() if hasattr(frame['joints_world'], 'numpy') else np.array(frame['joints_world'])
            cam_matrix = frame.get('camera', np.eye(4))

            if len(joints) == 0:
                continue

            valid_count += 1
            cam_color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]

            # Draw all skeletons from this camera
            for person_j in joints:
                viz._draw_skeletons_batch(ax, [person_j], [cam_color], 'o', '-')

            # Draw camera
            R_c2w = cam_matrix[:3, :3]
            T_c2w = cam_matrix[:3, 3]
            viz._add_camera_fast(ax, R_c2w, T_c2w, [cam_color, cam_color, cam_color],
                                 'black', 'o', 1.0, is_c2w=True)

        viz._set_view_limits(ax, [])
        ax.set_title(f'Frame {f}', fontsize=10)

    if valid_count == 0:
        plt.close(fig)
        return None

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def visualize_frame_comparison_grid_zoomed_multi(world4ds, frames, cam_names=None,
                                                   title='Zoomed View: Multi-Camera Comparison'):
    """
    Zoomed skeleton view: only overlays skeletons for the same PID across cameras.
    Each column is a frame, rows are matched PIDs.

    Args:
        world4ds: List of N world4d dicts
        frames: List of frame indices to visualize
        cam_names: List of camera name strings
        title: Overall title

    Returns:
        fig: Matplotlib figure or None
    """
    viz = FastTennisVisualizer()
    frames = frames[:3]
    num_frames = len(frames)
    N = len(world4ds)

    if num_frames == 0 or N == 0:
        return None

    if cam_names is None:
        cam_names = [f'Camera {i}' for i in range(N)]

    # Collect all PIDs that appear in multiple cameras for any of the selected frames
    pid_data = {}  # pid -> {frame_idx: [(cam_idx, joints), ...]}
    for cam_idx in range(N):
        w4d = world4ds[cam_idx]
        for f in frames:
            if f not in w4d:
                continue
            frame = w4d[f]
            if 'joints_world' not in frame:
                continue
            joints = frame['joints_world'].numpy() if hasattr(frame['joints_world'], 'numpy') else np.array(frame['joints_world'])
            track_ids = frame.get('track_id', [])
            if hasattr(track_ids, 'numpy'):
                track_ids = track_ids.numpy().astype(int)
            elif hasattr(track_ids, '__len__'):
                track_ids = np.array(track_ids).astype(int) if len(track_ids) > 0 else []

            if len(joints) == 0:
                continue

            for p_idx in range(len(joints)):
                pid = int(track_ids[p_idx]) if p_idx < len(track_ids) else p_idx
                if pid not in pid_data:
                    pid_data[pid] = {}
                if f not in pid_data[pid]:
                    pid_data[pid][f] = []
                pid_data[pid][f].append((cam_idx, joints[p_idx]))

    # Filter to PIDs seen by multiple cameras in at least one frame
    multi_cam_pids = []
    for pid, frame_dict in pid_data.items():
        for f, obs_list in frame_dict.items():
            cam_indices = set(ci for ci, _ in obs_list)
            if len(cam_indices) >= 2:
                multi_cam_pids.append(pid)
                break

    if not multi_cam_pids:
        # Fallback: show all PIDs
        multi_cam_pids = sorted(pid_data.keys())[:4]

    multi_cam_pids = sorted(multi_cam_pids)[:4]  # Limit to 4 PIDs max
    n_pids = len(multi_cam_pids)

    if n_pids == 0:
        return None

    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT * max(1, n_pids / 2)))

    valid_count = 0
    markers = ['o', 's', '^', 'D', 'v', 'p']

    for row, pid in enumerate(multi_cam_pids):
        for col, f in enumerate(frames):
            ax = fig.add_subplot(n_pids, num_frames, row * num_frames + col + 1, projection='3d')
            ax.computed_zorder = False

            all_j = []
            obs_list = pid_data[pid].get(f, [])
            for cam_idx, person_j in obs_list:
                color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]
                marker = markers[cam_idx % len(markers)]
                centered = person_j - person_j.mean(axis=0)
                viz._draw_skeletons_batch(ax, [centered], [color], marker, '-')
                all_j.append(centered)
                valid_count += 1

            if all_j:
                all_j_arr = np.vstack(all_j)
                c = np.mean(all_j_arr, axis=0)
                ext = np.max(np.abs(all_j_arr - c)) + 0.2
                ax.set_xlim(c[0] - ext, c[0] + ext)
                ax.set_ylim(c[1] - ext, c[1] + ext)
                ax.set_zlim(c[2] - ext, c[2] + ext)
                ax.view_init(elev=20, azim=-60)

            if col == 0:
                ax.set_ylabel(f'PID {pid}', fontsize=9)
            ax.set_title(f'Frame {f}', fontsize=8)

    if valid_count == 0:
        plt.close(fig)
        return None

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_depth_vs_frame_multi(world4ds, cam_names=None, title="Depth from Camera vs Frame"):
    """
    Plot distance of pose from each camera vs frame index (N cameras).

    Args:
        world4ds: List of N world4d dicts
        cam_names: List of camera name strings
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if cam_names is None:
        cam_names = [f'Camera {i}' for i in range(len(world4ds))]

    line_colors = ['darkred', 'darkblue', 'darkgreen', 'darkorange', 'purple', 'brown']

    for cam_idx, w4d in enumerate(world4ds):
        frames, depths = compute_depth_from_world4d(w4d)
        if not frames or not depths:
            continue

        color = line_colors[cam_idx % len(line_colors)]
        markers = ['o', 's', '^', 'D', 'v', 'p']
        marker = markers[cam_idx % len(markers)]

        ax.plot(frames, depths, f'{marker}-', markersize=2, alpha=0.7, color=color,
                label=f'{cam_names[cam_idx]}')
        mean_d = np.mean(depths)
        ax.axhline(mean_d, color=color, linestyle='--', linewidth=1, alpha=0.5,
                   label=f'{cam_names[cam_idx]} mean: {mean_d:.2f}m')

        print(f"[{title}] {cam_names[cam_idx]}: mean={mean_d:.2f}m, "
              f"min={np.min(depths):.2f}m, max={np.max(depths):.2f}m")

    ax.set_xlabel('Frame Index', fontsize=12)
    ax.set_ylabel('Distance from Camera (m)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_per_person_pose_distribution(world4d_fused, title="Per-Person Pose Distribution on Court",
                                       bins=30, max_persons=6):
    """
    Grid of court heatmaps, one per unique PID in the fused data.

    Args:
        world4d_fused: Fused world4d dict with track_id and trans_world
        title: Overall title
        bins: Number of bins for each heatmap
        max_persons: Max number of persons to plot (top by frame count)

    Returns:
        fig: Matplotlib figure or None
    """
    from matplotlib.patches import Rectangle

    # Collect per-person positions
    pid_positions = {}  # pid -> {'x': [], 'y': []}
    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]
        trans = frame.get('trans_world')
        if trans is None or len(trans) == 0:
            continue

        if hasattr(trans, 'numpy'):
            trans = trans.numpy()

        tids = frame.get('track_id', [])
        if hasattr(tids, 'numpy'):
            tids = tids.numpy().astype(int)
        elif hasattr(tids, '__len__'):
            tids = np.array(tids).astype(int) if len(tids) > 0 else []

        if trans.ndim == 1:
            trans = trans.reshape(1, -1)

        for p_idx in range(trans.shape[0]):
            pid = int(tids[p_idx]) if p_idx < len(tids) else p_idx
            if pid not in pid_positions:
                pid_positions[pid] = {'x': [], 'y': []}
            pid_positions[pid]['x'].append(trans[p_idx, 0])
            pid_positions[pid]['y'].append(trans[p_idx, 1])

    if not pid_positions:
        return None

    # Sort by number of observations, take top max_persons
    sorted_pids = sorted(pid_positions.keys(), key=lambda p: len(pid_positions[p]['x']), reverse=True)
    sorted_pids = sorted_pids[:max_persons]
    n_pids = len(sorted_pids)

    cols = min(3, n_pids)
    rows = math.ceil(n_pids / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT * rows / 2))
    if n_pids == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    pid_colors = plt.cm.tab10.colors

    for idx, pid in enumerate(sorted_pids):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]
        ax.set_facecolor('#2d5016')

        x = np.array(pid_positions[pid]['x'])
        y = np.array(pid_positions[pid]['y'])

        heatmap, xedges, yedges = np.histogram2d(
            x, y, bins=bins,
            range=[[0, COURT_LENGTH], [0, COURT_WIDTH]]
        )

        extent = [0, COURT_LENGTH, 0, COURT_WIDTH]
        im = ax.imshow(
            heatmap.T, extent=extent, origin='lower',
            cmap='hot', aspect='auto', alpha=0.8
        )

        draw_tennis_court_lines(ax, line_color='white', line_width=1, alpha=0.7)
        court_rect = Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                               fill=False, edgecolor='white', linewidth=2, zorder=5)
        ax.add_patch(court_rect)

        ax.set_xlim(0, COURT_LENGTH)
        ax.set_ylim(0, COURT_WIDTH)
        ax.set_title(f'PID {pid} (n={len(x)})', fontsize=10,
                     color=pid_colors[idx % len(pid_colors)])
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for idx in range(n_pids, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.0)
    plt.tight_layout()
    return fig


def plot_pose_drift_speed_multi(drift_stats_list, cam_names=None,
                                 title="Pose Drift Speed Analysis"):
    """
    Combined drift speed plot for N cameras.

    Args:
        drift_stats_list: List of drift_stats dicts (one per camera)
        cam_names: List of camera name strings
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if cam_names is None:
        cam_names = [f'Camera {i}' for i in range(len(drift_stats_list))]

    plot_size = max(4, 20 // max(1, len(drift_stats_list)))

    for cam_idx, drift_stats in enumerate(drift_stats_list):
        if drift_stats is None:
            continue

        color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]
        cam_label = cam_names[cam_idx]
        pid_velocities = drift_stats.get('pid_velocities', {})

        first_pid = True
        for pid, vel_data in sorted(pid_velocities.items()):
            frames = [v[0] for v in vel_data]
            speeds = [v[1] for v in vel_data]
            label = f'{cam_label} (PID {pid})' if first_pid else f'_PID {pid}'
            ax.scatter(frames, speeds, s=plot_size, alpha=0.5, color=color,
                       marker='o', label=label)
            first_pid = False

        drift_ratio = drift_stats.get('drift_ratio', 0)
        print(f"[{title}] {cam_label}: drift_ratio={drift_ratio:.2%}, "
              f"total_poses={drift_stats.get('total_poses', 0)}")

    threshold = drift_stats_list[0].get('max_velocity_threshold', 6.7056) if drift_stats_list else 6.7056
    ax.axhline(threshold, color='black', linestyle='--', linewidth=2,
               label=f'Drift threshold: {threshold:.2f} m/s')

    ax.set_xlabel('Frame Index', fontsize=12)
    ax.set_ylabel('Translation Speed (m/s)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_camera_person_angles_multi(angle_data, cam_names=None,
                                     title="Camera-Person Angles (Multi-Camera)"):
    """
    Plot pairwise camera-person angles.

    Args:
        angle_data: Dict from compute_camera_person_angles_multi
        cam_names: List of camera name strings
        title: Plot title

    Returns:
        fig: Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE)

    # Left: mean angle per frame
    ax = axes[0]
    frame_indices = angle_data['frame_indices']
    mean_angles = angle_data['mean_angle_per_frame']
    valid = ~np.isnan(mean_angles)

    if np.any(valid):
        ax.plot(frame_indices[valid], mean_angles[valid], 'b-', alpha=0.5, linewidth=0.5)
        mu = np.nanmean(mean_angles[valid])
        ax.axhline(mu, color='red', linestyle='--', label=f'Mean: {mu:.1f}°')
        ax.legend(fontsize=10)

    ax.set_xlabel('Frame Index', fontsize=12)
    ax.set_ylabel('Angle (degrees)', fontsize=12)
    ax.set_title('Mean Pairwise Camera Angle per Frame', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Right: histogram of per-pair angles
    ax2 = axes[1]
    angles_per_pair = angle_data.get('angles_per_pair', {})

    for idx, (pair_key, angles) in enumerate(sorted(angles_per_pair.items())):
        if not angles:
            continue
        color = MULTI_CAM_COLORS[idx % len(MULTI_CAM_COLORS)]
        i, j = pair_key
        label_i = cam_names[i] if cam_names else f'Cam {i}'
        label_j = cam_names[j] if cam_names else f'Cam {j}'
        ax2.hist(angles, bins=30, alpha=0.4, color=color,
                 label=f'{label_i}-{label_j} (mean={np.mean(angles):.1f}°)')

    ax2.set_xlabel('Angle (degrees)', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Per-Pair Angle Distribution', fontsize=11)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig


def _compute_fov_ground_lines(cam_pos_3d, R_c2w, hfov_deg=62.0, max_dist=30.0):
    """
    Compute the FoV boundary lines projected onto the ground plane (Z=0).

    Args:
        cam_pos_3d: (3,) camera center in world coords
        R_c2w: (3,3) camera-to-world rotation
        hfov_deg: Horizontal field of view in degrees
        max_dist: Maximum distance to project FoV lines (meters)

    Returns:
        left_point: (x, y) ground intersection of left FoV edge
        right_point: (x, y) ground intersection of right FoV edge
        Or (None, None) if camera is on the ground plane
    """
    half_angle = np.radians(hfov_deg / 2.0)

    # FoV edge directions in camera coords: [-tan(half), 0, 1] and [tan(half), 0, 1]
    left_cam = np.array([-np.tan(half_angle), 0, 1.0])
    right_cam = np.array([np.tan(half_angle), 0, 1.0])

    # Transform to world coords
    left_world = R_c2w @ left_cam
    right_world = R_c2w @ right_cam

    results = []
    for d_world in [left_world, right_world]:
        if abs(d_world[2]) < 1e-6:
            # Ray is parallel to ground — extend to max_dist
            d_norm = d_world[:2] / (np.linalg.norm(d_world[:2]) + 1e-8)
            pt = cam_pos_3d[:2] + d_norm * max_dist
            results.append(pt)
        else:
            t = -cam_pos_3d[2] / d_world[2]
            if t < 0:
                # Ray goes away from ground — use max_dist along XY projection
                d_norm = d_world[:2] / (np.linalg.norm(d_world[:2]) + 1e-8)
                pt = cam_pos_3d[:2] + d_norm * max_dist
                results.append(pt)
            else:
                pt = cam_pos_3d[:2] + t * d_world[:2]
                # Clamp distance
                dist = np.linalg.norm(pt - cam_pos_3d[:2])
                if dist > max_dist:
                    d_norm = (pt - cam_pos_3d[:2]) / dist
                    pt = cam_pos_3d[:2] + d_norm * max_dist
                results.append(pt)

    return results[0], results[1]


def _draw_camera_fov_on_court(ax, cam_pos_3d, R_c2w, color, label, hfov_deg=62.0,
                               max_dist=30.0):
    """
    Draw a camera's position, z-axis arrow, and FoV boundaries on a 2D court plot.

    Args:
        ax: Matplotlib axes
        cam_pos_3d: (3,) camera position in world coords
        R_c2w: (3,3) camera-to-world rotation
        color: Color for this camera
        label: Camera label string
        hfov_deg: Horizontal FOV in degrees
        max_dist: Max distance for FoV projection lines
    """
    from matplotlib.patches import Circle

    # world[0] = court length (plot X), world[1] = court width (plot Y) — matches heatmap convention
    cx, cy = cam_pos_3d[0], cam_pos_3d[1]

    # Camera marker
    circle = Circle((cx, cy), radius=0.4, facecolor=color, edgecolor='black',
                    linewidth=2, zorder=10, alpha=0.8)
    ax.add_patch(circle)
    ax.text(cx, cy, label[:6], ha='center', va='center',
            fontsize=6, fontweight='bold', color='black', zorder=11, clip_on=True)

    # Z-axis direction arrow (optical axis projected onto ground plane)
    z_world = R_c2w[:, 2]
    z_xy = np.array([z_world[0], z_world[1]])  # X=court length, Y=court width
    z_norm = np.linalg.norm(z_xy)
    if z_norm > 1e-6:
        z_unit = z_xy / z_norm
        arrow_len = 2.5
        ax.annotate('', xy=(cx + z_unit[0] * arrow_len, cy + z_unit[1] * arrow_len),
                    xytext=(cx, cy),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2.5, mutation_scale=15),
                    zorder=12, annotation_clip=True)

    # FoV boundary lines: _compute_fov_ground_lines returns [world_x, world_y] points
    left_pt, right_pt = _compute_fov_ground_lines(cam_pos_3d, R_c2w, hfov_deg, max_dist)
    if left_pt is not None:
        ax.plot([cx, left_pt[0]], [cy, left_pt[1]], '--', color=color,
                linewidth=1.0, alpha=0.5, zorder=5)
    if right_pt is not None:
        ax.plot([cx, right_pt[0]], [cy, right_pt[1]], '--', color=color,
                linewidth=1.0, alpha=0.5, zorder=5)


def plot_camera_overlap_graph(clusters, overlap_info, cam_names=None,
                               world4ds=None, title="Camera Spatial Overlap Graph",
                               hfov_deg=62.0):
    """
    Court overhead view showing camera positions, z-axis arrows, FoV boundaries,
    and spatial overlap edges.

    Args:
        clusters: List of lists of camera indices
        overlap_info: Dict with 'edges' and 'num_matched_pids'
        cam_names: List of camera name strings
        world4ds: Optional list of world4d dicts (for extracting camera positions)
        title: Plot title
        hfov_deg: Horizontal FOV in degrees (default 62)

    Returns:
        fig: Matplotlib figure
    """
    N_total = max(max(c) for c in clusters) + 1 if clusters else 0

    if cam_names is None:
        cam_names = [f'Camera {i}' for i in range(N_total)]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Draw court background
    border = 4.0
    ax.set_facecolor('#2d5016')
    ax.set_xlim(-border, COURT_LENGTH + border)
    ax.set_ylim(-border, COURT_WIDTH + border)
    ax.set_aspect('equal')

    # Court surface
    from matplotlib.patches import Rectangle
    court_rect = Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH,
                            facecolor='#3a7028', edgecolor='white', linewidth=2, zorder=1)
    ax.add_patch(court_rect)

    # Court lines
    draw_tennis_court_lines(ax, line_color='white', line_width=1.5, alpha=0.9)

    # Extract camera positions and draw
    cluster_colors = ['#AEC6CF', '#FFD1DC', '#B5EAD7', '#FDFD96', '#C3B1E1', '#FFB347']
    cam_positions_3d = {}
    cam_rotations = {}

    if world4ds is not None:
        for cam_idx in range(N_total):
            if cam_idx >= len(world4ds) or world4ds[cam_idx] is None:
                continue
            w4d = world4ds[cam_idx]
            if not w4d:
                continue
            first_key = next(iter(w4d))
            cam_matrix = w4d[first_key].get('camera', np.eye(4))
            cam_positions_3d[cam_idx] = cam_matrix[:3, 3]
            cam_rotations[cam_idx] = cam_matrix[:3, :3]

    # Draw overlap edges between cameras
    for (i, j) in overlap_info.get('edges', []):
        if i in cam_positions_3d and j in cam_positions_3d:
            ci = cam_positions_3d[i]
            cj = cam_positions_3d[j]
            n_pids = overlap_info.get('num_matched_pids', {}).get((i, j), 0)
            ax.plot([ci[0], cj[0]], [ci[1], cj[1]], '-', color='yellow',
                    linewidth=max(1, n_pids * 1.5), alpha=0.4, zorder=4)
            mid_x, mid_y = (ci[0] + cj[0]) / 2, (ci[1] + cj[1]) / 2
            ax.text(mid_x, mid_y, f'{n_pids} PIDs', ha='center', va='center',
                    fontsize=7, color='yellow', fontweight='bold', zorder=13,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))

    # Draw each camera with FoV
    for cam_idx in range(N_total):
        if cam_idx not in cam_positions_3d:
            continue

        # Find cluster for color
        cluster_idx = 0
        for cl_idx, cluster in enumerate(clusters):
            if cam_idx in cluster:
                cluster_idx = cl_idx
                break
        color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]

        _draw_camera_fov_on_court(ax, cam_positions_3d[cam_idx], cam_rotations[cam_idx],
                                   color, cam_names[cam_idx], hfov_deg=hfov_deg)

    # Legend text
    legend_text = f"Clusters: {len(clusters)}\n"
    for cl_idx, cluster in enumerate(clusters):
        names = [cam_names[i][:10] for i in cluster]
        legend_text += f"  C{cl_idx}: {', '.join(names)}\n"
    for (i, j), n_pids in overlap_info.get('num_matched_pids', {}).items():
        legend_text += f"  {cam_names[i][:8]}<->{cam_names[j][:8]}: {n_pids} PIDs\n"

    ax.text(0.02, 0.98, legend_text.strip(), transform=ax.transAxes, fontsize=8,
            family='monospace', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), zorder=15)

    ax.set_title(title, fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    return fig


def plot_foot_skating_vs_time(metric_dict, title="Foot Skating Error"):
    """Plot foot skating error per frame over time."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    timestamps = metric_dict['timestamp']
    skating_per_frame = metric_dict['skating_per_frame']
    if skating_per_frame.ndim < 2:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=14)
        return fig

    for person_idx in range(skating_per_frame.shape[1]):
        person_skating = skating_per_frame[:, person_idx]
        valid = ~np.isnan(person_skating)
        rel_time = (timestamps - np.min(timestamps)) / 1000.0 if np.any(valid) else timestamps
        ax.scatter(rel_time[valid], person_skating[valid], s=2, alpha=0.5,
                   color=MULTI_CAM_COLORS[person_idx % len(MULTI_CAM_COLORS)],
                   label=f'Person {person_idx}' if np.any(valid) else None)

    if np.any(valid):
        mu = np.nanmean(skating_per_frame[valid])
        ax.axhline(mu, color='red', linestyle='--', label=f'Mean: {mu:.4f}')
        ax.legend(fontsize=12)

    ax.set_title(title, fontsize=14)
    ax.set_ylabel('Skating Score (m/s)^2', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_foot_skating_comparison(metrics_list, labels, title="Unified Foot Skating Analysis"):
    """
    Plot all foot skating sources on a single coordinate system.
    
    Args:
        metrics_list: [skating_w1, skating_w2, skating_fused]
        labels: ["Cam 1", "Cam 2", "Fused"]
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # 1. Map specific colors to sources for high contrast
    # Cam 1: Blue-ish, Cam 2: Red-ish, Fused: Solid Green
    source_colors = ['#1f77b4', '#d62728', '#2ca02c']
    
    # 2. Use markers to distinguish PIDs if there are multiple people
    markers = ['o', 's', '^', 'D', 'v', 'p']

    for s_idx, (metric_dict, label) in enumerate(zip(metrics_list, labels)):
        timestamps = metric_dict['timestamp']
        skating_per_frame = metric_dict['skating_per_frame']

        if skating_per_frame.ndim < 2:
            continue

        # Determine relative time
        valid_mask = ~np.isnan(skating_per_frame)
        rel_time = (timestamps - np.min(timestamps)) / 1000.0 if np.any(valid_mask) else timestamps

        color = source_colors[s_idx % len(source_colors)]

        for person_idx in range(skating_per_frame.shape[1]):
            person_skating = skating_per_frame[:, person_idx]
            valid_p = ~np.isnan(person_skating)
            marker = markers[person_idx % len(markers)]
            
            # Scatter with source color and person marker
            ax.scatter(rel_time[valid_p], person_skating[valid_p], 
                       s=6, alpha=0.8, color=color, marker=marker,
                       label=f'{label} (PID {person_idx})')
        
        # 3. Add source-specific mean lines
        if np.any(valid_mask):
            mu = np.nanmean(skating_per_frame)
            ax.axhline(mu, color=color, linestyle='--', linewidth=1.5, alpha=0.8,
                       label=f'{label} Mean: {mu:.4f}')

    ax.set_title(title, fontsize=14)
    ax.set_ylabel('Skating Score $(m/s)^2$', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.2)
    
    # Move legend inside with transparency to handle the density of points
    ax.legend(fontsize=8, loc='upper right', framealpha=0.7, ncol=2)

    plt.tight_layout()
    return fig


def plot_stability_vs_time(metric_dict, title="Stability Error"):
    """Plot stability error per frame over time."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    timestamps = metric_dict['timestamp']
    values = metric_dict['stability_per_frame']

    if len(timestamps) == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontsize=14)
        return fig

    valid = ~np.isnan(values)
    rel_time = (timestamps - np.min(timestamps)) / 1000.0 if np.any(valid) else timestamps

    time = len(valid)
    ax.scatter(rel_time.reshape(time,-1)[valid], values.reshape(time,1)[valid], s=2, alpha=0.5, color='darkorange')
    if np.any(valid):
        mu = np.nanmean(values[valid])
        ax.axhline(mu, color='red', linestyle='--', label=f'Mean: {mu:.4f}m')
        ax.legend(fontsize=12)

    ax.set_title(title, fontsize=14)
    ax.set_ylabel('Stability Error (m)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_stability_unified(metrics_list, labels, title="Unified Stability Analysis"):
    """
    Plot all stability sources on a single coordinate system.
    
    Args:
        metrics_list: [stability_w1, stability_w2, stability_fused]
        labels: ["Cam 1", "Cam 2", "Fused"]
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Consistent color mapping: Blue (Cam 1), Red (Cam 2), Green (Fused)
    source_colors = ['#1f77b4', '#d62728', '#2ca02c']
    markers = ['o', 's', '^', 'D', 'v', 'p']

    for s_idx, (metric_dict, label) in enumerate(zip(metrics_list, labels)):
        timestamps = metric_dict['timestamp']
        values = metric_dict['stability_per_frame']
        
        if len(timestamps) == 0:
            continue

        # Handle potential shape differences (T, P) vs (T,)
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        valid_mask = ~np.isnan(values)
        # Normalize relative time across all sources
        rel_time = (timestamps - np.min(timestamps)) / 1000.0 if np.any(valid_mask) else timestamps
        
        color = source_colors[s_idx % len(source_colors)]

        # Plot each person (PID) for this source
        for person_idx in range(values.shape[1]):
            person_vals = values[:, person_idx]
            valid_p = ~np.isnan(person_vals)
            marker = markers[person_idx % len(markers)]
            
            # Using alpha=0.3 to help see overlapping points
            ax.plot(rel_time[valid_p], person_vals[valid_p], 
                       color=color,
                       label=f'{label} (PID {person_idx})')
        
        # Add source-specific mean line
        if np.any(valid_mask):
            mu = np.nanmean(values)
            ax.axhline(mu, color=color, linestyle='--', linewidth=1.5, alpha=0.8,
                       label=f'{label} Mean: {mu:.4f}m')

    ax.set_title(title, fontsize=14)
    ax.set_ylabel('Stability Error (m)', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.grid(True, alpha=0.2)
    
    # Legend handling for high density
    ax.legend(fontsize=8, loc='upper right', framealpha=0.7, ncol=2)

    plt.tight_layout()
    return fig


# =========================================================
# FOOTWORK ANALYSIS VISUALIZATION (TWO-CAMERA + FUSED)
# =========================================================

FOOT_JOINT_INDICES = [19, 20, 21, 22, 23, 24]
FOOT_JOINT_NAMES = [
    'L Big Toe', 'L Pinky', 'L Heel',
    'R Big Toe', 'R Pinky', 'R Heel',
]

SKELETON_PAIRS = [
    (1, 0), (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (10, 11),
    (8, 12), (12, 13), (13, 14),
    (0, 15), (0, 16), (15, 17), (16, 18),
    (11, 22), (11, 23), (11, 24),
    (14, 19), (14, 20), (14, 21),
]

PERSON_COLORS_FOOT = ['cyan', 'orange', 'magenta', 'lime', 'gold', 'deepskyblue']


def _get_foot_contact_info(joints, contact_threshold, global_min_z=None):
    """Get foot joint positions, contact mask, and adjusted z-heights."""
    foot_joints = joints[FOOT_JOINT_INDICES]
    foot_z = foot_joints[:, 2].copy()
    if global_min_z is not None:
        foot_z = foot_z - global_min_z
    contact_mask = foot_z < contact_threshold
    return foot_joints, contact_mask, foot_z


def _get_joints_from_world4d(world4d, frame_idx, person_idx=0):
    """Extract joints for a person from a world4d frame, returns (25,3) or None."""
    if frame_idx not in world4d:
        return None
    frame = world4d[frame_idx]
    joints_all = frame.get('joints_world', [])
    if person_idx >= len(joints_all):
        return None
    j = joints_all[person_idx]
    if hasattr(j, 'numpy'):
        j = j.numpy()
    j = np.asarray(j, dtype=float)
    if j.shape != (25, 3):
        return None
    return j


def _draw_foot_zoom_panel(ax, joints, contact_mask, foot_z, com_xyz, label,
                          contact_threshold):
    """Draw zoomed foot contact view on a 2D axis."""
    from matplotlib.lines import Line2D
    from scipy.spatial import ConvexHull

    com_xy = com_xyz[:2]
    com_z = com_xyz[2] if len(com_xyz) > 2 else 0.0

    foot_joints = joints[FOOT_JOINT_INDICES]

    for fi in range(6):
        fc = 'red' if contact_mask[fi] else 'blue'
        ax.scatter(foot_joints[fi, 0], foot_joints[fi, 1],
                   c=fc, s=50, marker='o', edgecolors='black',
                   linewidth=0.5, zorder=10)
        txt = f"{FOOT_JOINT_NAMES[fi]}\nz={foot_z[fi]:.3f}m"
        ax.annotate(txt, (foot_joints[fi, 0], foot_joints[fi, 1]),
                    textcoords="offset points", xytext=(6, 6),
                    fontsize=6, ha='left',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.scatter(com_xy[0], com_xy[1], c='black', s=150, marker='x', zorder=15, linewidth=2)

    # Show COM (pelvis) x, y, z translation coordinates
    ax.text(0.03, 0.03,
            f'x={com_xyz[0]:.2f}  y={com_xyz[1]:.2f}  z={com_z:.2f} m',
            transform=ax.transAxes, fontsize=7, va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.85))

    contact_xy = foot_joints[contact_mask, :2]
    if len(contact_xy) >= 3:
        try:
            hull = ConvexHull(contact_xy)
            hull_verts = contact_xy[hull.vertices]
            hull_closed = np.vstack([hull_verts, hull_verts[0:1]])
            ax.plot(hull_closed[:, 0], hull_closed[:, 1], 'r-', linewidth=2, alpha=0.6, zorder=5)
            ax.fill(hull_closed[:, 0], hull_closed[:, 1], alpha=0.15, color='red', zorder=4)
        except Exception:
            pass

    n_contact = int(np.sum(contact_mask))
    ax.set_title(f'{label} | {n_contact}/6 contacts', fontsize=9)
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(com_xy[0] - 1.2, com_xy[0] + 1.2)
    ax.set_ylim(com_xy[1] - 1.2, com_xy[1] + 1.2)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Contact'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='No contact'),
        Line2D([0], [0], marker='x', color='black', markersize=8, linewidth=0, label='COM'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=6)


def _draw_z_height_panel(ax, world4d, current_frame, person_idx, global_min_z, label):
    """Draw foot joint Z-height history up to current frame."""
    sorted_keys = sorted([k for k in world4d.keys() if k <= current_frame])
    frames = []
    l_z = {19: [], 20: [], 21: []}
    r_z = {22: [], 23: [], 24: []}

    for f in sorted_keys:
        j = _get_joints_from_world4d(world4d, f, person_idx)
        if j is None:
            continue
        frames.append(f)
        for idx in [19, 20, 21]:
            l_z[idx].append(j[idx, 2] - global_min_z)
        for idx in [22, 23, 24]:
            r_z[idx].append(j[idx, 2] - global_min_z)

    for idx in [19, 20, 21]:
        ax.plot(frames, l_z[idx], color='green', alpha=0.3, label='Left Foot' if idx == 19 else "")
    for idx in [22, 23, 24]:
        ax.plot(frames, r_z[idx], color='purple', alpha=0.3, label='Right Foot' if idx == 22 else "")

    ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.5)
    ax.axvline(x=current_frame, color='gray', linestyle=':', alpha=0.5)

    ax.set_title(f'{label} Z-Height', fontsize=9)
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Height (m)', fontsize=8)
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper left', fontsize=6)


def _draw_stability_panel(ax, stability_dict, current_frame, label):
    """Draw stability metric history up to current frame, with per-PID lines."""
    frame_array = stability_dict['frame_idx']
    valid_idx = frame_array <= current_frame
    frames_hist = frame_array[valid_idx]

    pid_colors = ['darkorange', 'steelblue', 'green', 'purple', 'brown', 'pink']
    n_pids = stability_dict['stability_per_frame'].shape[1]

    for pid in range(n_pids):
        stab_hist = stability_dict['stability_per_frame'][valid_idx, pid]
        color = pid_colors[pid % len(pid_colors)]
        ax.plot(frames_hist, stab_hist, color=color, alpha=0.7, linewidth=1.2,
                label=f'PID {pid}')
        if len(stab_hist) > 0 and not np.all(np.isnan(stab_hist)):
            last_valid = stab_hist[~np.isnan(stab_hist)]
            if len(last_valid) > 0:
                ax.scatter([frames_hist[~np.isnan(stab_hist)][-1]], [last_valid[-1]],
                           color=color, s=40, marker='*', zorder=5)

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.6)
    ax.set_title(f'{label} Stability', fontsize=9)
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Dist to Hull (m)', fontsize=8)
    ax.grid(True, alpha=0.3)
    if n_pids > 1:
        ax.legend(fontsize=6, loc='upper right')


def _draw_skating_panel(ax, skating_dict, current_frame, label):
    """Draw foot skating metric history up to current frame, with per-PID lines."""
    frame_array = skating_dict['frame_idx']
    valid_idx = frame_array <= current_frame
    frames_hist = frame_array[valid_idx]

    pid_colors = ['steelblue', 'darkorange', 'green', 'purple', 'brown', 'pink']
    n_pids = skating_dict['skating_per_frame'].shape[1]

    for pid in range(n_pids):
        skate_hist = skating_dict['skating_per_frame'][valid_idx, pid]
        color = pid_colors[pid % len(pid_colors)]
        ax.plot(frames_hist, skate_hist, color=color, alpha=0.7, linewidth=1.2,
                label=f'PID {pid}')
        if len(skate_hist) > 0 and not np.all(np.isnan(skate_hist)):
            last_valid = skate_hist[~np.isnan(skate_hist)]
            if len(last_valid) > 0:
                ax.scatter([frames_hist[~np.isnan(skate_hist)][-1]], [last_valid[-1]],
                           color=color, s=40, marker='*', zorder=5)

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.6)
    ax.set_title(f'{label} Foot Skating', fontsize=9)
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Skating Score', fontsize=8)
    ax.grid(True, alpha=0.3)
    if n_pids > 1:
        ax.legend(fontsize=6, loc='upper right')


def visualize_footwork_analysis(
    final_w1, final_w2, world4d_fused,
    frame_indices,
    stability_w1, stability_w2, stability_fused,
    skating_w1, skating_w2, skating_fused,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    contact_threshold=0.05,
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    output_dir=None,
    fps=30,
    title="Footwork Analysis",
):
    import cv2
    import subprocess
    import numpy as np
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    def _apply_border(ax, color, width=4):
        color = np.asarray(color)
        if color.max() > 1.0:
            color = color / 255.0
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(width)
        ax.set_xticks([])
        ax.set_yticks([])

    viz = FastTennisVisualizer()

    global_min_z_w1 = stability_w1.get('global_min_z', 0.0)
    global_min_z_w2 = stability_w2.get('global_min_z', 0.0)
    global_min_z_fused = stability_fused.get('global_min_z', 0.0)

    frames_dir = None
    if output_dir is not None:
        frames_dir = os.path.join(output_dir, "footwork_frames")
        os.makedirs(frames_dir, exist_ok=True)

    last_rgb_1, last_cam1_c2w, last_K1 = None, None, None
    last_rgb_2, last_cam2_c2w, last_K2 = None, None, None
    last_og_rgb_1_frame_num, last_og_rgb_1_ts = None, None
    last_og_rgb_2_frame_num, last_og_rgb_2_ts = None, None

    sample_indices = sorted(set([0, len(frame_indices)//2, len(frame_indices)-1]))
    pdf_figures = []

    for render_idx, frame_idx in enumerate(frame_indices):
        if render_idx % 50 == 0:
            print(f"  Footwork frame {render_idx}/{len(frame_indices)}...")

        frame_fused = world4d_fused.get(frame_idx, {})

        # --- Sync RGB and Calibration ---
        og_rgb_1 = frame_fused.get('og_rgb_frame_1')
        og_path_1 = frame_fused.get('og_video_path_1')
        if og_rgb_1 is not None and og_path_1 is not None:
            rgb1 = extract_frame_from_video(og_path_1, og_rgb_1, video_base_path)
            if rgb1 is not None:
                last_rgb_1, last_cam1_c2w, last_K1 = rgb1, frame_fused.get('camera_1'), frame_fused.get('K_calib_1')
                last_og_rgb_1_frame_num = og_rgb_1
                last_og_rgb_1_ts = frame_fused.get('global_timestamp', 0)

        og_rgb_2 = frame_fused.get('og_rgb_frame_2')
        og_path_2 = frame_fused.get('og_video_path_2')
        if og_rgb_2 is not None and og_path_2 is not None:
            rgb2 = extract_frame_from_video(og_path_2, og_rgb_2, video_base_path)
            if rgb2 is not None:
                last_rgb_2, last_cam2_c2w, last_K2 = rgb2, frame_fused.get('camera_2'), frame_fused.get('K_calib_2')
                last_og_rgb_2_frame_num = og_rgb_2
                last_og_rgb_2_ts = frame_fused.get('global_timestamp', 0)

        joints_w1 = _get_joints_from_world4d(final_w1, frame_idx, 0)
        joints_w2 = _get_joints_from_world4d(final_w2, frame_idx, 0)
        joints_fused = _get_joints_from_world4d(world4d_fused, frame_idx, 0)

        if joints_fused is None: continue

        # Define suptitle_text (Fixes the NameError)
        timestamp = frame_fused.get('global_timestamp', 0) / 1000.0
        suptitle_text = f'{title} | Frame {frame_idx} | t={timestamp:.2f}s'

        COLOR_CYAN_BGR = (255.0, 255.0, 0.0) 
        COLOR_ORANGE_BGR = (0.0, 165.0, 255.0)
        COLOR_GREEN_BGR = (0.0, 255.0, 0.0)
        all_colors_bgr = [COLOR_CYAN_BGR, COLOR_ORANGE_BGR, COLOR_GREEN_BGR]

        fig_a = plt.figure(figsize=(18, 12))
        gs_a = GridSpec(2, 3, figure=fig_a, hspace=0.3, wspace=0.3)

        # Build RGB titles with video frame number and ms offset if not exact
        current_ts = frame_fused.get('global_timestamp', 0)
        if last_og_rgb_1_frame_num is not None:
            if last_og_rgb_1_ts == current_ts:
                cam1_title = f'{cam1_name} | Vid frame #{last_og_rgb_1_frame_num}'
            else:
                diff_ms = current_ts - last_og_rgb_1_ts
                cam1_title = f'{cam1_name} | Vid frame #{last_og_rgb_1_frame_num} ({diff_ms:+.0f}ms)'
        else:
            cam1_title = f'{cam1_name} | (no RGB)'
        if last_og_rgb_2_frame_num is not None:
            if last_og_rgb_2_ts == current_ts:
                cam2_title = f'{cam2_name} | Vid frame #{last_og_rgb_2_frame_num}'
            else:
                diff_ms = current_ts - last_og_rgb_2_ts
                cam2_title = f'{cam2_name} | Vid frame #{last_og_rgb_2_frame_num} ({diff_ms:+.0f}ms)'
        else:
            cam2_title = f'{cam2_name} | (no RGB)'

        # Row 0, Col 0: Cam 1
        ax_rgb1 = fig_a.add_subplot(gs_a[0, 0])
        if last_rgb_1 is not None and last_K1 is not None:
            all_joints = [j for j in [joints_w1, joints_w2, joints_fused] if j is not None]
            R1, T1 = last_cam1_c2w[:3, :3], last_cam1_c2w[:3, 3]
            rgb1_v = viz.project_pose_into_rgb(last_rgb_1.copy(), np.stack(all_joints), R1, T1, last_K1, joint_colors=all_colors_bgr, alpha=0.5)
            pts_2d = _project_joints_to_2d(np.stack(all_joints), R1, T1, last_K1)
            ax_rgb1.imshow(_crop_image_around_points(cv2.cvtColor(rgb1_v, cv2.COLOR_BGR2RGB), pts_2d))
        _apply_border(ax_rgb1, [0, 255, 255]); ax_rgb1.set_title(cam1_title, fontsize=8, weight='bold')

        # Row 0, Col 1: Cam 2
        ax_rgb2 = fig_a.add_subplot(gs_a[0, 1])
        if last_rgb_2 is not None and last_K2 is not None:
            all_joints = [j for j in [joints_w1, joints_w2, joints_fused] if j is not None]
            R2, T2 = last_cam2_c2w[:3, :3], last_cam2_c2w[:3, 3]
            rgb2_v = viz.project_pose_into_rgb(last_rgb_2.copy(), np.stack(all_joints), R2, T2, last_K2, joint_colors=all_colors_bgr, alpha=0.5)
            pts_2d = _project_joints_to_2d(np.stack(all_joints), R2, T2, last_K2)
            ax_rgb2.imshow(_crop_image_around_points(cv2.cvtColor(rgb2_v, cv2.COLOR_BGR2RGB), pts_2d))
        _apply_border(ax_rgb2, [255, 165, 0]); ax_rgb2.set_title(cam2_title, fontsize=8, weight='bold')

        # Row 0, Col 2: Centered 3D Court View
        ax_court = fig_a.add_subplot(gs_a[0, 2], projection='3d')
        gf, cs, wl = viz._get_court_collections()

        gf.set_alpha(0.1)  # Very transparent
        cs.set_alpha(0.1)  # Very transparent
        wl.set_alpha(0.8)  # Keep lines mostly opaque for context
        ax_court.add_collection3d(gf)
        ax_court.add_collection3d(cs)
        ax_court.add_collection3d(wl)

        for j_data, col in [(joints_w1, 'cyan'), (joints_w2, 'orange'), (joints_fused, 'green')]:
            if j_data is None: continue

            # keypoints
            ax_court.scatter(j_data[:, 0], j_data[:, 1], j_data[:, 2], 
                             c=col, s=25, depthshade=False, zorder=100)
            
            # lines
            lines = [[j_data[i], j_data[j]] for i, j in SKELETON_PAIRS 
                     if i < len(j_data) and j < len(j_data)]
            ax_court.add_collection3d(Line3DCollection(lines, colors=col, linewidth=2, zorder=90))
        
        # Center 3D view on player (fused pelvis)
        cx, cy, cz = joints_fused[8]
        ax_court.set_xlim(cx - 1.5, cx + 1.5)
        ax_court.set_ylim(cy - 1.5, cy + 1.5)
        ax_court.set_zlim(cz - 1.5, cz + 1.5)

        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='cyan', lw=2, marker='o', markersize=5, label=f'Pose: {cam1_name}'),
            Line2D([0], [0], color='orange', lw=2, marker='o', markersize=5, label=f'Pose: {cam2_name}'),
            Line2D([0], [0], color='green', lw=2, marker='o', markersize=5, label='Pose: Fused (MLE)')
        ]
        ax_court.legend(handles=legend_elements, loc='upper left', fontsize=8, framealpha=0.8)

        ax_court.set_axis_off() # Optional: remove the gray box for cleaner PDF
        ax_court.view_init(elev=20, azim=-60)
        ax_court.set_title('3D Alignment', fontsize=10, weight='bold')

        # Row 1: Foot contact zoom
        sources = [
            (joints_w1, global_min_z_w1, cam1_name),
            (joints_w2, global_min_z_w2, cam2_name),
            (joints_fused, global_min_z_fused, 'Fused'),
        ]
        for col, (joints, gmin_z, label) in enumerate(sources):
            ax_foot = fig_a.add_subplot(gs_a[1, col])
            if joints is not None:
                foot_j, c_mask, f_z = _get_foot_contact_info(joints, contact_threshold, gmin_z)
                com_xyz = joints[8, :3]
                _draw_foot_zoom_panel(ax_foot, joints, c_mask, f_z, com_xyz, label, contact_threshold)
            else:
                ax_foot.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                             transform=ax_foot.transAxes, fontsize=10)
                ax_foot.set_title(f'{label} Foot Contact', fontsize=9)

        fig_a.suptitle(f'{suptitle_text} (RGB & Contact)', fontsize=13, fontweight='bold')

        # ===== PAGE B: Metric histories (3 rows x 3 cols) =====
        fig_b = plt.figure(figsize=(18, 14))
        gs_b = GridSpec(3, 3, figure=fig_b, hspace=0.35, wspace=0.3)

        # Row 0: Z-height history
        w4d_sources = [
            (final_w1, global_min_z_w1, cam1_name),
            (final_w2, global_min_z_w2, cam2_name),
            (world4d_fused, global_min_z_fused, 'Fused'),
        ]
        for col, (w4d, gmin_z, label) in enumerate(w4d_sources):
            ax_zh = fig_b.add_subplot(gs_b[0, col])
            _draw_z_height_panel(ax_zh, w4d, frame_idx, 0, gmin_z, label)

        # Row 1: Stability history
        stab_sources = [
            (stability_w1, cam1_name),
            (stability_w2, cam2_name),
            (stability_fused, 'Fused'),
        ]
        for col, (stab, label) in enumerate(stab_sources):
            ax_st = fig_b.add_subplot(gs_b[1, col])
            _draw_stability_panel(ax_st, stab, frame_idx, label)

        # Row 2: Skating history
        skate_sources = [
            (skating_w1, cam1_name),
            (skating_w2, cam2_name),
            (skating_fused, 'Fused'),
        ]
        for col, (skate, label) in enumerate(skate_sources):
            ax_sk = fig_b.add_subplot(gs_b[2, col])
            _draw_skating_panel(ax_sk, skate, frame_idx, label)

        fig_b.suptitle(f'{suptitle_text} (Metrics)', fontsize=13, fontweight='bold')

        # Save PNGs (stitch both pages vertically for video frames)
        if frames_dir is not None:
            import io
            from PIL import Image

            buf_a = io.BytesIO()
            fig_a.savefig(buf_a, format='png', dpi=100)
            buf_a.seek(0)
            img_a = Image.open(buf_a)

            buf_b = io.BytesIO()
            fig_b.savefig(buf_b, format='png', dpi=100)
            buf_b.seek(0)
            img_b = Image.open(buf_b)

            # Stack vertically for video frame
            total_w = max(img_a.width, img_b.width)
            total_h = img_a.height + img_b.height
            combined = Image.new('RGB', (total_w, total_h), (255, 255, 255))
            combined.paste(img_a, (0, 0))
            combined.paste(img_b, (0, img_a.height))

            png_path = os.path.join(frames_dir, f"frame_{render_idx:06d}.png")
            combined.save(png_path)
            buf_a.close()
            buf_b.close()

        # Keep sample frames for PDF (both pages)
        if render_idx in sample_indices:
            pdf_figures.append((f"Footwork RGB & Contact - Frame {frame_idx}", fig_a))
            pdf_figures.append((f"Footwork Metrics - Frame {frame_idx}", fig_b))
        else:
            plt.close(fig_a)
            plt.close(fig_b)

    # --- Generate video from saved PNGs ---
    if frames_dir is not None and output_dir is not None:
        video_path = os.path.join(output_dir, "footwork_analysis.mp4")
        print(f"  Encoding footwork video: {video_path}")
        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"    FFmpeg error: {result.stderr[:500]}")
        else:
            print(f"    Saved: {video_path}")

    return pdf_figures


# =========================================================
# MULTI-CAMERA JOINT CORRELATION GRID
# =========================================================

def plot_joint_correlation_grid(corr_matrices_by_pair, avg_corr_matrix, pair_labels, joint_names=None):
    """
    Visualize all N-choose-2 pairwise joint correlation matrices in a grid,
    plus the average matrix, top-15 pairs from average, and conditional analysis.

    Args:
        corr_matrices_by_pair: dict mapping pair_label_str -> (25, 25) correlation matrix
        avg_corr_matrix: (25, 25) average correlation matrix across all pairs
        pair_labels: list of pair label strings (same keys as corr_matrices_by_pair)
        joint_names: list of joint name strings (defaults to JOINT_NAMES)

    Returns:
        list of (title, fig) tuples for PDF inclusion
    """
    if joint_names is None:
        joint_names = JOINT_NAMES
    num_joints = avg_corr_matrix.shape[0] if avg_corr_matrix is not None else 25

    figures = []

    # --- Page 1: Grid of N-choose-2 heatmaps ---
    n_pairs = len(pair_labels)
    if n_pairs > 0 and corr_matrices_by_pair:
        ncols = min(3, n_pairs)
        nrows = int(np.ceil(n_pairs / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 5 + 1))
        if n_pairs == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes.reshape(1, -1)

        for idx, pair_label in enumerate(pair_labels):
            r, c = divmod(idx, ncols)
            ax = axes[r, c]
            corr = corr_matrices_by_pair.get(pair_label)
            if corr is not None:
                im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
                plt.colorbar(im, ax=ax, shrink=0.8)
                jl = [joint_names[i] if i < len(joint_names) else f'J{i}' for i in range(num_joints)]
                ax.set_xticks(range(num_joints))
                ax.set_yticks(range(num_joints))
                ax.set_xticklabels(jl, rotation=90, fontsize=5)
                ax.set_yticklabels(jl, fontsize=5)
            ax.set_title(f'{pair_label}', fontsize=9)

        # Hide empty subplots
        for idx in range(n_pairs, nrows * ncols):
            r, c = divmod(idx, ncols)
            axes[r, c].axis('off')

        fig.suptitle('Joint Error Correlation Matrices (Per Camera Pair)', fontsize=13, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        figures.append(('Joint Correlation Grid (All Pairs)', fig))

    # --- Page 2: Average correlation heatmap ---
    if avg_corr_matrix is not None:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        im = ax.imshow(avg_corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Pearson Correlation', fontsize=11)
        jl = [joint_names[i] if i < len(joint_names) else f'J{i}' for i in range(num_joints)]
        ax.set_xticks(range(num_joints))
        ax.set_yticks(range(num_joints))
        ax.set_xticklabels(jl, rotation=90, fontsize=7)
        ax.set_yticklabels(jl, fontsize=7)
        ax.set_title('Average Joint Error Correlation Matrix (Across All Camera Pairs)', fontsize=13)
        ax.set_xlabel('Joint', fontsize=12)
        ax.set_ylabel('Joint', fontsize=12)
        plt.tight_layout()
        figures.append(('Average Joint Correlation Heatmap', fig))

        # --- Page 3: Top-15 correlated pairs from average ---
        pairs = []
        for i in range(num_joints):
            for j in range(i + 1, num_joints):
                pairs.append((i, j, avg_corr_matrix[i, j]))
        pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)
        top_n = 15
        top_pairs = pairs_sorted[:top_n]

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        pair_lbl = [f"{joint_names[p[0]][:10]} - {joint_names[p[1]][:10]}" for p in top_pairs]
        correlations = [p[2] for p in top_pairs]
        colors = ['firebrick' if c > 0 else 'steelblue' for c in correlations]
        y_pos = np.arange(len(top_pairs))
        ax.barh(y_pos, correlations, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(pair_lbl, fontsize=9)
        ax.set_xlabel('Correlation Coefficient', fontsize=12)
        ax.set_title(f'Top {top_n} Correlated Joint Pairs (Average Across All Camera Pairs)', fontsize=13)
        ax.axvline(0, color='black', linewidth=0.5)
        ax.set_xlim(-1, 1)
        ax.grid(True, alpha=0.3, axis='x')
        for i, (idx, corr) in enumerate(zip(y_pos, correlations)):
            ax.text(corr + 0.02 if corr > 0 else corr - 0.02, idx, f'{corr:.2f}',
                    va='center', ha='left' if corr > 0 else 'right', fontsize=8)
        plt.tight_layout()
        figures.append(('Top Correlated Pairs (Average)', fig))

        # --- Page 4: Conditional joint error analysis on average ---
        # Build a synthetic error matrix from the correlation matrix diagonal for mean errors
        # Use a small dummy matrix proportional to correlations to replicate the conditional logic
        mean_errors_proxy = np.diag(avg_corr_matrix) if avg_corr_matrix is not None else np.zeros(num_joints)
        worst_joint_indices = np.argsort(np.abs(mean_errors_proxy))[-6:][::-1]

        fig, axes_cond = plt.subplots(2, 3, figsize=FIGURE_SIZE)
        axes_cond = axes_cond.flatten()
        for idx_ax, joint_idx in enumerate(worst_joint_indices):
            ax = axes_cond[idx_ax]
            other_joints = [j for j in range(num_joints) if j != joint_idx]
            # high vs low correlation with this joint across other joints
            high_corr = avg_corr_matrix[joint_idx, other_joints]
            x = np.arange(len(other_joints))
            width = 0.6
            colors_cond = ['firebrick' if c > 0 else 'steelblue' for c in high_corr]
            ax.bar(x, high_corr, width, color=colors_cond, alpha=0.7)
            ax.set_xticks(x[::4])
            ax.set_xticklabels([joint_names[other_joints[i]] if other_joints[i] < len(joint_names)
                                 else f'J{other_joints[i]}' for i in range(0, len(other_joints), 4)],
                               rotation=45, fontsize=6)
            ax.set_ylabel('Avg Correlation', fontsize=8)
            j_name = joint_names[joint_idx] if joint_idx < len(joint_names) else f'J{joint_idx}'
            ax.set_title(f'Avg correlation with {j_name}', fontsize=9)
            ax.axhline(0, color='black', linewidth=0.5)
            ax.grid(True, alpha=0.3, axis='y')
        fig.suptitle('Conditional Joint Correlation Analysis (Average Across All Pairs)',
                     fontsize=12, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        figures.append(('Conditional Joint Analysis (Average)', fig))

    return figures


# =========================================================
# MULTI-CAMERA FOOTWORK ANALYSIS VISUALIZATION
# =========================================================

def visualize_footwork_analysis_multi(
    final_world4ds,
    world4d_fused,
    frame_indices,
    stability_metrics_list,
    skating_metrics_list,
    cam_names,
    contact_threshold=0.05,
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    output_dir=None,
    fps=30,
    title="Footwork Analysis",
):
    """
    Multi-camera generalization of visualize_footwork_analysis.

    Args:
        final_world4ds: list of N world4d dicts (one per camera, may contain None)
        world4d_fused: fused world4d dict
        frame_indices: list/array of frame indices to visualize
        stability_metrics_list: list of N+1 stability metric dicts
            [cam_0, cam_1, ..., cam_N-1, fused]
        skating_metrics_list: list of N+1 skating metric dicts
            [cam_0, cam_1, ..., cam_N-1, fused]
        cam_names: list of N camera name strings
        ...

    Returns:
        list of (title, fig) tuples for PDF inclusion
    """
    import cv2
    import subprocess
    import numpy as np
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from matplotlib.lines import Line2D

    N = len(cam_names)
    n_cols = N + 1  # N cameras + 1 fused

    # Per-source colors: cycle through a palette; fused always green
    cam_colors_mpl = ['cyan', 'orange', 'magenta', 'gold', 'deepskyblue', 'salmon']
    cam_colors_bgr = [
        (255, 255, 0),    # cyan
        (0, 165, 255),    # orange
        (255, 0, 255),    # magenta
        (0, 215, 255),    # gold
        (255, 191, 0),    # deepskyblue
        (114, 128, 250),  # salmon
    ]
    border_colors_rgb = [
        [0, 255, 255],   # cyan
        [255, 165, 0],   # orange
        [255, 0, 255],   # magenta
        [255, 215, 0],   # gold
        [0, 191, 255],   # deepskyblue
        [250, 128, 114], # salmon
    ]

    def _apply_border(ax, color, width=4):
        color = np.asarray(color)
        if color.max() > 1.0:
            color = color / 255.0
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(width)
        ax.set_xticks([])
        ax.set_yticks([])

    viz = FastTennisVisualizer()

    # Extract global_min_z from each stability dict
    global_min_zs = []
    for sm in stability_metrics_list:
        global_min_zs.append(sm.get('global_min_z', 0.0) if sm is not None else 0.0)
    # fused is last
    global_min_z_fused = global_min_zs[-1] if len(global_min_zs) > N else 0.0

    frames_dir = None
    if output_dir is not None:
        frames_dir = os.path.join(output_dir, "footwork_frames_multi")
        os.makedirs(frames_dir, exist_ok=True)

    # Build per-camera timestamp index for robust frame lookup
    # Maps ci -> sorted array of (timestamp, key) pairs
    cam_ts_index = []
    for ci, w4d in enumerate(final_world4ds):
        if w4d is None or len(w4d) == 0:
            cam_ts_index.append((np.array([]), []))
            continue
        ts_list, key_list = [], []
        for k, v in w4d.items():
            ts = v.get('global_timestamp')
            if ts is not None:
                ts_list.append(ts)
                key_list.append(k)
        order = np.argsort(ts_list)
        cam_ts_index.append((np.array(ts_list)[order], [key_list[i] for i in order]))

    def _find_nearest_key(ci, target_ts, max_diff_ms=500):
        """Find key in final_world4ds[ci] whose timestamp is closest to target_ts."""
        ts_arr, key_arr = cam_ts_index[ci]
        if len(ts_arr) == 0:
            return None
        idx = np.searchsorted(ts_arr, target_ts)
        idx = min(idx, len(ts_arr) - 1)
        if idx > 0 and abs(ts_arr[idx - 1] - target_ts) < abs(ts_arr[idx] - target_ts):
            idx = idx - 1
        if abs(ts_arr[idx] - target_ts) > max_diff_ms:
            return None
        return key_arr[idx]

    # Cached RGB frames per camera (last valid)
    last_rgbs = [None] * N
    last_cam_c2ws = [None] * N
    last_Ks = [None] * N
    last_frame_nums = [None] * N
    last_frame_tss = [None] * N

    sample_indices = sorted(set([0, len(frame_indices) // 2, len(frame_indices) - 1]))
    pdf_figures = []

    for render_idx, frame_idx in enumerate(frame_indices):
        if render_idx % 50 == 0:
            print(f"  Footwork (multi) frame {render_idx}/{len(frame_indices)}...")

        frame_fused = world4d_fused.get(frame_idx, {})
        current_ts = frame_fused.get('global_timestamp', 0)

        # --- Sync RGB from each camera using timestamp-based nearest-frame lookup ---
        for ci, (w4d, cam_name) in enumerate(zip(final_world4ds, cam_names)):
            if w4d is None or len(w4d) == 0:
                continue
            # Prefer exact key match, fall back to nearest-timestamp lookup
            if frame_idx in w4d:
                nearest_key = frame_idx
            else:
                nearest_key = _find_nearest_key(ci, current_ts, max_diff_ms=500)
            if nearest_key is None:
                continue
            frame_ci = w4d[nearest_key]
            og_frame = frame_ci.get('og_rgb_frame')
            og_path = frame_ci.get('og_video_path')
            if og_frame is not None and og_path is not None:
                rgb = extract_frame_from_video(og_path, og_frame, video_base_path)
                if rgb is not None:
                    last_rgbs[ci] = rgb
                    last_cam_c2ws[ci] = frame_ci.get('camera')
                    last_Ks[ci] = frame_ci.get('K_calib')
                    last_frame_nums[ci] = og_frame
                    last_frame_tss[ci] = frame_ci.get('global_timestamp', 0)

        # Get joints for each source (use nearest-key lookup for per-cam poses too)
        joints_per_cam = []
        for ci, w4d in enumerate(final_world4ds):
            if w4d is None or len(w4d) == 0:
                joints_per_cam.append(None)
                continue
            if frame_idx in w4d:
                joints_per_cam.append(_get_joints_from_world4d(w4d, frame_idx, 0))
            else:
                nearest_key = _find_nearest_key(ci, current_ts, max_diff_ms=500)
                if nearest_key is not None:
                    joints_per_cam.append(_get_joints_from_world4d(w4d, nearest_key, 0))
                else:
                    joints_per_cam.append(None)
        joints_fused = _get_joints_from_world4d(world4d_fused, frame_idx, 0)

        if joints_fused is None:
            continue

        timestamp = current_ts / 1000.0
        suptitle_text = f'{title} | Frame {frame_idx} | t={timestamp:.2f}s'

        # ===== PAGE A: RGB panels + 3D court + foot contact =====
        fig_width = max(18, n_cols * 4.5)
        fig_a = plt.figure(figsize=(fig_width, 12))
        gs_a = GridSpec(2, n_cols, figure=fig_a, hspace=0.3, wspace=0.3)

        # All joints for overlay
        all_joints_list = [j for j in joints_per_cam if j is not None]
        if joints_fused is not None:
            all_joints_list.append(joints_fused)
        all_colors_for_overlay = [cam_colors_bgr[ci % len(cam_colors_bgr)]
                                   for ci in range(len([j for j in joints_per_cam if j is not None]))]
        all_colors_for_overlay.append((0, 255, 0))  # green for fused

        # Row 0, Cols 0..N-1: one RGB panel per camera; hide if no pose detected
        for ci, cam_name in enumerate(cam_names):
            ax_rgb = fig_a.add_subplot(gs_a[0, ci])

            # If no pose data for this camera at this frame, hide the panel
            if joints_per_cam[ci] is None:
                ax_rgb.axis('off')
                ax_rgb.set_title(f'{cam_name} | (no pose)', fontsize=8, color='gray')
                continue

            cam_title_str = cam_name
            if last_frame_nums[ci] is not None:
                diff_ms = current_ts - last_frame_tss[ci]
                if diff_ms == 0:
                    cam_title_str = f'{cam_name} | #{last_frame_nums[ci]}'
                else:
                    cam_title_str = f'{cam_name} | #{last_frame_nums[ci]} ({diff_ms:+.0f}ms)'
            else:
                cam_title_str = f'{cam_name} | (no RGB)'

            if last_rgbs[ci] is not None and last_Ks[ci] is not None and last_cam_c2ws[ci] is not None:
                R_ci, T_ci = last_cam_c2ws[ci][:3, :3], last_cam_c2ws[ci][:3, 3]
                if len(all_joints_list) > 0:
                    rgb_v = viz.project_pose_into_rgb(
                        last_rgbs[ci].copy(), np.stack(all_joints_list),
                        R_ci, T_ci, last_Ks[ci],
                        joint_colors=all_colors_for_overlay, alpha=0.5
                    )
                    pts_2d = _project_joints_to_2d(np.stack(all_joints_list), R_ci, T_ci, last_Ks[ci])
                    ax_rgb.imshow(_crop_image_around_points(cv2.cvtColor(rgb_v, cv2.COLOR_BGR2RGB), pts_2d))
            border_col = border_colors_rgb[ci % len(border_colors_rgb)]
            _apply_border(ax_rgb, border_col)
            ax_rgb.set_title(cam_title_str, fontsize=8, weight='bold')

        # Row 0, Last col: 3D court view
        ax_court = fig_a.add_subplot(gs_a[0, N], projection='3d')
        gf, cs, wl = viz._get_court_collections()
        gf.set_alpha(0.1); cs.set_alpha(0.1); wl.set_alpha(0.8)
        ax_court.add_collection3d(gf)
        ax_court.add_collection3d(cs)
        ax_court.add_collection3d(wl)

        legend_elements = []
        for ci, (j_data, col) in enumerate(zip(joints_per_cam, cam_colors_mpl)):
            if j_data is None:
                continue
            ax_court.scatter(j_data[:, 0], j_data[:, 1], j_data[:, 2],
                             c=col, s=25, depthshade=False, zorder=100)
            lines = [[j_data[i], j_data[j]] for i, j in SKELETON_PAIRS
                     if i < len(j_data) and j < len(j_data)]
            ax_court.add_collection3d(Line3DCollection(lines, colors=col, linewidth=2, zorder=90))
            legend_elements.append(
                Line2D([0], [0], color=col, lw=2, marker='o', markersize=5, label=f'Pose: {cam_names[ci]}')
            )
        ax_court.scatter(joints_fused[:, 0], joints_fused[:, 1], joints_fused[:, 2],
                         c='green', s=25, depthshade=False, zorder=100)
        lines_fused = [[joints_fused[i], joints_fused[j]] for i, j in SKELETON_PAIRS
                       if i < len(joints_fused) and j < len(joints_fused)]
        ax_court.add_collection3d(Line3DCollection(lines_fused, colors='green', linewidth=2, zorder=90))
        legend_elements.append(
            Line2D([0], [0], color='green', lw=2, marker='o', markersize=5, label='Pose: Fused (MLE)')
        )

        cx, cy, cz = joints_fused[8]
        ax_court.set_xlim(cx - 1.5, cx + 1.5)
        ax_court.set_ylim(cy - 1.5, cy + 1.5)
        ax_court.set_zlim(cz - 1.5, cz + 1.5)
        ax_court.legend(handles=legend_elements, loc='upper left', fontsize=7, framealpha=0.8)
        ax_court.set_axis_off()
        ax_court.view_init(elev=20, azim=-60)
        ax_court.set_title('3D Alignment', fontsize=10, weight='bold')

        # Row 1: Foot contact panels for each camera + fused; hide if no pose
        foot_sources = [(joints_per_cam[ci], global_min_zs[ci], cam_names[ci]) for ci in range(N)]
        foot_sources.append((joints_fused, global_min_z_fused, 'Fused'))
        for col_idx, (joints, gmin_z, label) in enumerate(foot_sources):
            ax_foot = fig_a.add_subplot(gs_a[1, col_idx])
            if joints is not None:
                foot_j, c_mask, f_z = _get_foot_contact_info(joints, contact_threshold, gmin_z)
                com_xyz = joints[8, :3]
                _draw_foot_zoom_panel(ax_foot, joints, c_mask, f_z, com_xyz, label, contact_threshold)
            elif col_idx < N:
                # Camera column with no pose — hide
                ax_foot.axis('off')
            else:
                ax_foot.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                             transform=ax_foot.transAxes, fontsize=10)
                ax_foot.set_title(f'{label} Foot Contact', fontsize=9)

        fig_a.suptitle(f'{suptitle_text} (RGB & Contact)', fontsize=13, fontweight='bold')

        # ===== PAGE B: Metric histories (3 rows x n_cols cols) =====
        fig_b = plt.figure(figsize=(fig_width, 14))
        gs_b = GridSpec(3, n_cols, figure=fig_b, hspace=0.35, wspace=0.3)

        # Row 0: Z-height
        w4d_sources_b = [(final_world4ds[ci], global_min_zs[ci], cam_names[ci]) for ci in range(N)]
        w4d_sources_b.append((world4d_fused, global_min_z_fused, 'Fused'))
        for col_idx, (w4d, gmin_z, label) in enumerate(w4d_sources_b):
            ax_zh = fig_b.add_subplot(gs_b[0, col_idx])
            if w4d is not None:
                _draw_z_height_panel(ax_zh, w4d, frame_idx, 0, gmin_z, label)
            else:
                ax_zh.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                           transform=ax_zh.transAxes, fontsize=10)
                ax_zh.set_title(f'{label} Z-Height', fontsize=9)

        # Row 1: Stability
        for col_idx, (sm, label) in enumerate(
            [(stability_metrics_list[ci], cam_names[ci]) for ci in range(N)] +
            [(stability_metrics_list[N], 'Fused')]
        ):
            ax_st = fig_b.add_subplot(gs_b[1, col_idx])
            if sm is not None:
                _draw_stability_panel(ax_st, sm, frame_idx, label)
            else:
                ax_st.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                           transform=ax_st.transAxes, fontsize=10)
                ax_st.set_title(f'{label} Stability', fontsize=9)

        # Row 2: Skating
        for col_idx, (sk, label) in enumerate(
            [(skating_metrics_list[ci], cam_names[ci]) for ci in range(N)] +
            [(skating_metrics_list[N], 'Fused')]
        ):
            ax_sk = fig_b.add_subplot(gs_b[2, col_idx])
            if sk is not None:
                _draw_skating_panel(ax_sk, sk, frame_idx, label)
            else:
                ax_sk.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                           transform=ax_sk.transAxes, fontsize=10)
                ax_sk.set_title(f'{label} Skating', fontsize=9)

        fig_b.suptitle(f'{suptitle_text} (Metrics)', fontsize=13, fontweight='bold')

        # Save PNGs for video
        if frames_dir is not None:
            import io
            from PIL import Image
            buf_a = io.BytesIO()
            fig_a.savefig(buf_a, format='png', dpi=100)
            buf_a.seek(0)
            img_a = Image.open(buf_a)
            buf_b = io.BytesIO()
            fig_b.savefig(buf_b, format='png', dpi=100)
            buf_b.seek(0)
            img_b = Image.open(buf_b)
            total_w = max(img_a.width, img_b.width)
            total_h = img_a.height + img_b.height
            combined = Image.new('RGB', (total_w, total_h), (255, 255, 255))
            combined.paste(img_a, (0, 0))
            combined.paste(img_b, (0, img_a.height))
            png_path = os.path.join(frames_dir, f"frame_{render_idx:06d}.png")
            combined.save(png_path)
            buf_a.close()
            buf_b.close()

        if render_idx in sample_indices:
            pdf_figures.append((f"Footwork RGB & Contact (Multi) - Frame {frame_idx}", fig_a))
            pdf_figures.append((f"Footwork Metrics (Multi) - Frame {frame_idx}", fig_b))
        else:
            plt.close(fig_a)
            plt.close(fig_b)

    # Generate video
    if frames_dir is not None and output_dir is not None:
        video_path = os.path.join(output_dir, "footwork_analysis_multi.mp4")
        print(f"  Encoding multi-camera footwork video: {video_path}")
        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path
        ], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"    FFmpeg error: {result.stderr[:500]}")
        else:
            print(f"    Saved: {video_path}")

    return pdf_figures


def plot_timestamp_alignment_grid(
    world4ds,
    cam_names,
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    n_frames=15,
    title="Timestamp Alignment Verification",
):
    """
    Visualize temporal calibration by placing thumbnail frames on a shared timestamp x-axis.

    Each camera gets its own row. Thumbnails are centered at their calibrated global_timestamp.
    Visually confirms whether frames from different cameras that share the same timestamp
    look temporally coherent.

    Args:
        world4ds: List of world4d dicts (one per camera, already temporally aligned)
        cam_names: List of camera name strings
        video_base_path: Base path to original video files
        n_frames: Number of thumbnails to show per camera row
        title: Figure title

    Returns:
        matplotlib Figure, or None if no frames could be loaded
    """
    import cv2
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    N = len(world4ds)
    if N == 0:
        return None

    # Collect (timestamp, og_video_path, og_rgb_frame) per camera
    cam_samples = []
    global_min_ts = None
    for w4d in world4ds:
        entries = []
        keys = sorted(w4d.keys())
        if len(keys) == 0:
            cam_samples.append(entries)
            continue
        # Only sample from frames that have actual original RGB data (not interpolated frames)
        valid_keys = [k for k in keys
                      if w4d[k].get('og_video_path') is not None
                      and w4d[k].get('og_rgb_frame') is not None]
        if len(valid_keys) == 0:
            cam_samples.append(entries)
            continue
        sample_count = min(n_frames, len(valid_keys))
        indices = np.linspace(0, len(valid_keys) - 1, sample_count, dtype=int)
        seen = set()
        for idx in indices:
            if idx in seen:
                continue
            seen.add(idx)
            fk = valid_keys[idx]
            fd = w4d[fk]
            ts = fd.get('global_timestamp')
            vp = fd.get('og_video_path')
            rf = fd.get('og_rgb_frame')
            if ts is not None:
                entries.append((ts, vp, rf))
                if global_min_ts is None or ts < global_min_ts:
                    global_min_ts = ts
        cam_samples.append(entries)

    if global_min_ts is None:
        return None

    THUMB_H = 120  # thumbnail height in pixels

    fig, axes = plt.subplots(N, 1, figsize=(18, 3 * N), sharex=True)
    if N == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=14, y=1.01)

    any_loaded = False
    for row_idx, (ax, cam_name, entries) in enumerate(zip(axes, cam_names, cam_samples)):
        ax.set_ylabel(cam_name, fontsize=9, rotation=0, labelpad=80, va='center')
        ax.set_yticks([])
        ax.set_ylim(0, 1)
        ax.spines['left'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)

        for (ts, vp, rf) in entries:
            x_sec = (ts - global_min_ts) / 1000.0  # ms -> seconds
            frame_bgr = extract_frame_from_video(vp, rf, video_base_path)
            if frame_bgr is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Downsample to THUMB_H height
            h, w = frame_rgb.shape[:2]
            new_w = max(1, int(w * THUMB_H / h))
            thumb = cv2.resize(frame_rgb, (new_w, THUMB_H), interpolation=cv2.INTER_AREA)

            im = OffsetImage(thumb, zoom=1.0)
            ab = AnnotationBbox(
                im, (x_sec, 0.5),
                xycoords=('data', 'axes fraction'),
                frameon=True,
                box_alignment=(0.5, 0.5),
                pad=0.1,
                bboxprops=dict(edgecolor='gray', linewidth=0.5),
            )
            ax.add_artist(ab)
            # Timestamp label below image
            ax.annotate(
                f"{x_sec:.1f}s",
                (x_sec, 0.5),
                xycoords=('data', 'axes fraction'),
                xytext=(0, -THUMB_H / 2 - 8),
                textcoords='offset points',
                ha='center', va='top', fontsize=7, color='#444444'
            )
            any_loaded = True

    if not any_loaded:
        plt.close(fig)
        return None

    axes[-1].set_xlabel("Time after calibration start (s)", fontsize=10)
    fig.tight_layout()
    return fig


def create_calibration_verification_video(
    world4ds,
    cam_names,
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    output_path="calibration_verification.mp4",
    n_frames=100,
    fps=10,
):
    """
    Create a short side-by-side video showing all cameras synchronized by calibrated timestamp.

    Each camera's frame "holds" (is displayed) until a newer frame exists for that camera,
    giving an intuitive visual check of temporal calibration quality.

    Args:
        world4ds: List of world4d dicts (one per camera, already temporally aligned)
        cam_names: List of camera name strings
        video_base_path: Base path to original video files
        output_path: Output .mp4 path
        n_frames: Number of frames in the output video
        fps: Output video frame rate

    Returns:
        output_path if successful, None otherwise
    """
    import cv2
    import subprocess
    import bisect

    N = len(world4ds)
    if N == 0:
        return None

    # Build sorted timestamp lookup per camera: list of (ts, og_video_path, og_rgb_frame)
    cam_ts_lists = []
    for w4d in world4ds:
        entries = []
        for fd in w4d.values():
            ts = fd.get('global_timestamp')
            vp = fd.get('og_video_path')
            rf = fd.get('og_rgb_frame')
            if ts is not None and vp is not None and rf is not None:
                entries.append((ts, vp, rf))
        entries.sort(key=lambda x: x[0])
        cam_ts_lists.append(entries)

    # Find common overlapping timestamp range
    first_ts = [e[0][0] for e in cam_ts_lists if e]
    last_ts  = [e[-1][0] for e in cam_ts_lists if e]
    if not first_ts or not last_ts:
        print("  [calibration video] No valid timestamps found, skipping.")
        return None

    t_start = max(first_ts)
    t_end   = min(last_ts)
    if t_start >= t_end:
        print("  [calibration video] No overlapping timestamp range, skipping.")
        return None

    target_timestamps = np.linspace(t_start, t_end, n_frames)

    # Determine output frame size by loading one sample frame
    TARGET_H = 480
    sample_frame = None
    for entries in cam_ts_lists:
        if entries:
            ts0, vp0, rf0 = entries[0]
            f = extract_frame_from_video(vp0, rf0, video_base_path)
            if f is not None:
                sample_frame = f
                break

    if sample_frame is None:
        print("  [calibration video] Could not load any sample frame, skipping.")
        return None

    sh, sw = sample_frame.shape[:2]
    col_w = max(1, int(sw * TARGET_H / sh))
    total_w = col_w * N
    total_h = TARGET_H + 30  # extra height for timestamp bar

    # Write to a temp raw video, then re-encode with ffmpeg
    tmp_path = output_path.replace('.mp4', '_raw.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (total_w, total_h))

    # Track current frame index per camera (for hold behavior)
    current_idx = [0] * N

    for t in target_timestamps:
        columns = []
        for ci, entries in enumerate(cam_ts_lists):
            if not entries:
                col = np.full((TARGET_H, col_w, 3), 80, dtype=np.uint8)
                columns.append(col)
                continue

            # Binary search: find latest entry with ts <= t
            ts_only = [e[0] for e in entries]
            pos = bisect.bisect_right(ts_only, t) - 1
            if pos >= 0:
                current_idx[ci] = pos
            idx = max(0, current_idx[ci])

            _, vp, rf = entries[idx]
            frame_bgr = extract_frame_from_video(vp, rf, video_base_path)
            if frame_bgr is None:
                col = np.full((TARGET_H, col_w, 3), 80, dtype=np.uint8)
            else:
                col = cv2.resize(frame_bgr, (col_w, TARGET_H), interpolation=cv2.INTER_AREA)

            # Camera name overlay
            cv2.putText(col, cam_names[ci], (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            columns.append(col)

        composite = np.hstack(columns)

        # Timestamp bar at bottom
        ts_bar = np.zeros((30, total_w, 3), dtype=np.uint8)
        elapsed_s = (t - t_start) / 1000.0
        total_s = (t_end - t_start) / 1000.0
        ts_label = f"t = {elapsed_s:.2f}s / {total_s:.2f}s"
        cv2.putText(ts_bar, ts_label, (total_w // 2 - 120, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        frame_out = np.vstack([composite, ts_bar])

        writer.write(frame_out)

    writer.release()

    # Re-encode with ffmpeg for broad compatibility
    result = subprocess.run([
        'ffmpeg', '-y', '-i', tmp_path,
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '23', output_path
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  [calibration video] FFmpeg error: {result.stderr[:500]}")
        return None

    # Remove temp file
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    print(f"  [calibration video] Saved: {output_path}")
    return output_path


# ============================================================
# POSE FRAGMENTATION VISUALIZATIONS
# ============================================================

def _extract_frame_skeletons(frame):
    """
    Extract per-PID joint arrays and translations from a world4d frame dict.

    Returns:
        pid_to_joints: dict {pid: np.ndarray (25,3)}
        pid_to_trans:  dict {pid: np.ndarray (3,)}
    """
    pid_to_joints = {}
    pid_to_trans = {}

    track_ids = frame.get('track_id', [])
    joints_world = frame.get('joints_world')
    trans_world = frame.get('trans_world')

    if len(track_ids) == 0 or joints_world is None:
        return pid_to_joints, pid_to_trans

    if hasattr(track_ids, 'numpy'):
        track_ids = track_ids.numpy().astype(int)
    else:
        track_ids = np.array(track_ids, dtype=int)

    if hasattr(joints_world, 'numpy'):
        joints_world = joints_world.numpy()
    if trans_world is not None and hasattr(trans_world, 'numpy'):
        trans_world = trans_world.numpy()

    for i, pid in enumerate(track_ids):
        pid = int(pid)
        pid_to_joints[pid] = joints_world[i]
        if trans_world is not None and trans_world.ndim > 1:
            pid_to_trans[pid] = trans_world[i, :3]
        elif trans_world is not None:
            pid_to_trans[pid] = trans_world[:3]

    return pid_to_joints, pid_to_trans


def _draw_switch_frame(ax, viz, frame, highlighted_pid, highlight_color):
    """
    Draw a world4d frame on a 3D court axis.

    The skeleton for highlighted_pid is drawn in highlight_color; all other
    skeletons are drawn in a dim gray.
    """
    ax.computed_zorder = False
    gf, cs, wl = viz._get_court_collections()
    ax.add_collection3d(gf)
    ax.add_collection3d(cs)
    ax.add_collection3d(wl)

    pid_to_joints, _ = _extract_frame_skeletons(frame)

    dim_color = ['#555555', '#666666', '#777777']
    hi_color = [highlight_color, highlight_color, highlight_color]

    other_joints = [j for pid, j in pid_to_joints.items() if pid != highlighted_pid]
    hi_joints = [j for pid, j in pid_to_joints.items() if pid == highlighted_pid]

    if other_joints:
        viz._draw_skeletons_batch(ax, other_joints, dim_color, '.', '-')
    if hi_joints:
        viz._draw_skeletons_batch(ax, hi_joints, hi_color, 'o', '-')

    viz._set_view_limits(ax, [])
    ax.view_init(elev=60, azim=-75)


def plot_naive_switch_frames(world4d, switch_events, max_events=10,
                             title="Naive Switch Events"):
    """
    Visualise up to max_events naive PID switch events as a 2-column grid.

    For each event row:
      - Left subplot : frame_t  (pid_before highlighted in red)
      - Right subplot: frame_{t+1} (pid_after highlighted in orange)

    Args:
        world4d: Dictionary mapping frame_idx to frame data.
        switch_events: List of event dicts from compute_naive_switch_count.
        max_events: Maximum number of events to visualise. Default 10.
        title: Figure suptitle.

    Returns:
        matplotlib Figure, or None if no events.
    """
    if not switch_events:
        return None

    events = switch_events[:max_events]
    n_rows = len(events)
    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    viz = FastTennisVisualizer()

    # Leave room for suptitle at top and row labels
    top_margin = 0.90
    bottom_margin = 0.02
    row_h = (top_margin - bottom_margin) / n_rows

    for row_i, ev in enumerate(events):
        frame_t = ev['frame_idx_before']
        frame_t1 = ev['frame_idx_after']
        pid_b = ev['pid_before']
        pid_a = ev['pid_after']
        dist = ev['distance']

        row_top = top_margin - row_i * row_h
        row_bot = row_top - row_h * 0.82   # leave 18% for row label + gap
        col_w = 0.43
        pad = 0.04

        ax_left = fig.add_axes([pad, row_bot, col_w, row_top - row_bot],
                                projection='3d')
        if frame_t in world4d:
            _draw_switch_frame(ax_left, viz, world4d[frame_t], pid_b, '#ff4444')
        ax_left.set_title(f"Frame {frame_t} · PID {pid_b} ends", fontsize=7, pad=2)

        ax_right = fig.add_axes([pad + col_w + 0.06, row_bot, col_w, row_top - row_bot],
                                  projection='3d')
        if frame_t1 in world4d:
            _draw_switch_frame(ax_right, viz, world4d[frame_t1], pid_a, '#ff8800')
        ax_right.set_title(
            f"Frame {frame_t1} · PID {pid_a} starts (dist={dist:.2f}m)",
            fontsize=7, pad=2)

        # Row label between the two subplots
        label_y = row_top - row_h * 0.84
        fig.text(0.5, label_y,
                 f"Switch {row_i + 1}: PID {pid_b} → {pid_a}, dist={dist:.3f}m",
                 ha='center', va='top', fontsize=7, color='darkred')

    fig.suptitle(title, fontsize=12, y=0.97)
    return fig


def plot_cvtss_switch_frames(world4d_list, confirmed_events, cam_names=None,
                             max_events=5, title="CVTSS Confirmed Switch Events"):
    """
    Visualise up to max_events CVTSS-confirmed fragmentation events.

    For each event, a 3-column row shows:
      Col 0: Camera A at end_frame   — ending PID (red)
      Col 1: Camera A at start_frame — starting PID (orange)
      Col 2: Camera B at midpoint    — confirming PID (green)

    Args:
        world4d_list: List of world4d dicts (one per camera).
        confirmed_events: List of confirmed event dicts from compute_cvtss.
        cam_names: Optional list of camera name strings.
        max_events: Maximum events to visualise. Default 5.
        title: Figure suptitle.

    Returns:
        matplotlib Figure, or None if no events.
    """
    if not confirmed_events:
        return None

    n_cams = len(world4d_list)
    if cam_names is None:
        cam_names = [f"Cam{i}" for i in range(n_cams)]

    events = confirmed_events[:max_events]
    n_rows = len(events)
    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    viz = FastTennisVisualizer()

    top_margin = 0.90
    bottom_margin = 0.02
    row_h = (top_margin - bottom_margin) / n_rows

    for row_i, ev in enumerate(events):
        cam_a = ev['camera_a_idx']
        cam_b = ev['camera_b_idx']
        pid_end = ev['pid_end']
        pid_start = ev['pid_start']
        pid_conf_b = ev['confirming_pid_b']
        end_frame = ev['end_frame']
        start_frame = ev['start_frame']
        mid_frame = (end_frame + start_frame) // 2

        w4d_a = world4d_list[cam_a] if cam_a < n_cams else None
        w4d_b = world4d_list[cam_b] if cam_b < n_cams else None

        row_top = top_margin - row_i * row_h
        row_bot = row_top - row_h * 0.82
        col_w = 0.27
        gaps = [0.02, 0.345, 0.67]   # left edges of the 3 columns

        # Col 0: Camera A — ending PID
        ax0 = fig.add_axes([gaps[0], row_bot, col_w, row_top - row_bot], projection='3d')
        if w4d_a is not None:
            frame_data = w4d_a.get(end_frame)
            if frame_data is not None:
                _draw_switch_frame(ax0, viz, frame_data, pid_end, '#ff4444')
        ax0.set_title(f"{cam_names[cam_a]} · Fr {end_frame}\nPID {pid_end} ends",
                      fontsize=7, pad=2)

        # Col 1: Camera A — starting PID
        ax1 = fig.add_axes([gaps[1], row_bot, col_w, row_top - row_bot], projection='3d')
        if w4d_a is not None:
            frame_data = w4d_a.get(start_frame)
            if frame_data is not None:
                _draw_switch_frame(ax1, viz, frame_data, pid_start, '#ff8800')
        ax1.set_title(f"{cam_names[cam_a]} · Fr {start_frame}\nPID {pid_start} starts",
                      fontsize=7, pad=2)

        # Col 2: Camera B — confirming PID at mid-point
        ax2 = fig.add_axes([gaps[2], row_bot, col_w, row_top - row_bot], projection='3d')
        if w4d_b is not None:
            b_keys = sorted(w4d_b.keys())
            if b_keys:
                nearest_key = min(b_keys, key=lambda k: abs(k - mid_frame))
                frame_data = w4d_b.get(nearest_key)
                if frame_data is not None:
                    _draw_switch_frame(ax2, viz, frame_data, pid_conf_b, '#44cc44')
        ax2.set_title(f"{cam_names[cam_b]} · Fr ~{mid_frame}\nPID {pid_conf_b} continuous",
                      fontsize=7, pad=2)

        # Row label
        label_y = row_top - row_h * 0.84
        fig.text(0.5, label_y,
                 f"Event {row_i + 1}: {cam_names[cam_a]} PID {pid_end}→{pid_start}; "
                 f"confirmed by {cam_names[cam_b]} PID {pid_conf_b}",
                 ha='center', va='top', fontsize=7, color='darkgreen')

    fig.suptitle(title, fontsize=12, y=0.97)
    return fig


def create_switching_metrics_table_figure(naive_switch_results_per_cam, cvtss_dict,
                                          cam_names=None):
    """
    Summary table of pose fragmentation metrics.

    Columns: Camera | Naive Switch Count | CVTSS | # Candidates | # Confirmed
    One row per camera plus a totals row.

    Args:
        naive_switch_results_per_cam: List of dicts (one per camera), each with 'count'.
        cvtss_dict: Return value of compute_cvtss.
        cam_names: Optional list of camera name strings.

    Returns:
        matplotlib Figure.
    """
    n_cams = len(naive_switch_results_per_cam)
    if cam_names is None:
        cam_names = [f"Cam{i}" for i in range(n_cams)]

    cvtss_val = cvtss_dict.get('cvtss', float('nan'))
    num_candidates = cvtss_dict.get('num_candidates', 0)
    num_confirmed = cvtss_dict.get('num_confirmed', 0)

    total_naive = sum(r.get('count', 0) for r in naive_switch_results_per_cam)

    col_labels = ['Camera', 'Naive Switch Count', 'CVTSS', '# Candidates', '# Confirmed']

    cell_text = []
    for i, r in enumerate(naive_switch_results_per_cam):
        cvtss_str = f"{cvtss_val:.3f}" if not (isinstance(cvtss_val, float) and
                                                 np.isnan(cvtss_val)) else "N/A"
        cell_text.append([
            cam_names[i],
            str(r.get('count', 0)),
            cvtss_str,
            str(num_candidates),
            str(num_confirmed),
        ])

    # Totals row
    cvtss_str = f"{cvtss_val:.3f}" if not (isinstance(cvtss_val, float) and
                                             np.isnan(cvtss_val)) else "N/A"
    cell_text.append(['All Cameras', str(total_naive), cvtss_str,
                      str(num_candidates), str(num_confirmed)])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.axis('off')

    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 3.0)

    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')
        # Highlight the totals row
        if row == len(cell_text):
            cell.set_facecolor('#e8e8e8')

    ax.set_title("Pose Fragmentation Metrics", fontsize=24, weight='bold', pad=20)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Worst-frame analysis helpers
# ---------------------------------------------------------------------------

def gonzalez_sample_frames(sorted_frame_indices, features, m):
    """
    Greedy Gonzalez (1985) max-spread sampling for selecting m diverse frames.

    Starts with the first element of sorted_frame_indices (expected to be the
    worst-error frame), then greedily picks the frame whose minimum distance to
    any already-selected frame is largest.

    Args:
        sorted_frame_indices: list of frame keys, sorted by error descending
        features: (N, D) numpy array of feature vectors (e.g. flattened joints)
        m: number of frames to select

    Returns:
        List of m frame keys
    """
    N = len(sorted_frame_indices)
    m = min(m, N)
    if N == 0:
        return []

    features = np.array(features, dtype=float)
    selected_pos = [0]
    min_dists = np.full(N, np.inf)

    for _ in range(m - 1):
        last = selected_pos[-1]
        dists = np.linalg.norm(features - features[last], axis=1)
        min_dists = np.minimum(min_dists, dists)
        for s in selected_pos:
            min_dists[s] = -np.inf
        selected_pos.append(int(np.argmax(min_dists)))

    return [sorted_frame_indices[i] for i in selected_pos]


def visualize_worst_frames_rgb_strip(
    world4d_fused,
    frames,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    alpha=0.7,
    title="RGB Cross-Projection Strip",
    zoom_in=False,
    save_dir=None,
):
    """
    4-row × N-col RGB grid for a sequence of frames.

    Row 1: cam1 frame + cam1 pose (cyan — own camera)
    Row 2: cam2 frame + cam2 pose (orange — own camera)
    Row 3: cam1 frame + cam2 pose cross-projected (magenta)
    Row 4: cam2 frame + cam1 pose cross-projected (magenta)

    When zoom_in=True, each panel is cropped around its projected joints.

    Returns a matplotlib Figure, or None if no data is available.
    """
    import cv2

    COLOR_OWN1  = (0, 255, 255)   # cyan
    COLOR_OWN2  = (255, 165, 0)   # orange
    COLOR_OTHER = (255, 0, 255)   # magenta
    PELVIS_IDX  = 8

    viz = FastTennisVisualizer()

    panels = []  # list of (A, B, C, D, frame_label)

    for f in frames:
        if f not in world4d_fused:
            panels.append((None, None, None, None, f"F{f}"))
            continue

        fd = world4d_fused[f]
        cam1_joints = cam2_joints = None
        cam1_roots  = cam2_roots  = None
        if fd.get('camera_1_data'):
            cam1_joints = np.stack([d['joints_world'] for d in fd['camera_1_data']])
            cam1_roots  = np.stack([
                d.get('trans_world', d['joints_world'][PELVIS_IDX])
                for d in fd['camera_1_data']
            ])
        if fd.get('camera_2_data'):
            cam2_joints = np.stack([d['joints_world'] for d in fd['camera_2_data']])
            cam2_roots  = np.stack([
                d.get('trans_world', d['joints_world'][PELVIS_IDX])
                for d in fd['camera_2_data']
            ])

        cam1 = fd.get('camera_1', np.eye(4))
        cam2 = fd.get('camera_2', np.eye(4))
        R1, T1 = cam1[:3, :3], cam1[:3, 3]
        R2, T2 = cam2[:3, :3], cam2[:3, 3]
        K1 = fd.get('K_calib_1')
        K2 = fd.get('K_calib_2')

        og_rgb_1 = fd.get('og_rgb_frame_1')
        og_vid_1 = fd.get('og_video_path_1')
        og_rgb_2 = fd.get('og_rgb_frame_2')
        og_vid_2 = fd.get('og_video_path_2')

        dt1_ms = None
        dt2_ms = None
        if og_rgb_1 is None or og_vid_1 is None:
            _, og_rgb_1, og_vid_1, dt1_ms = _find_nearest_rgb_frame(world4d_fused, f, 1)
        if og_rgb_2 is None or og_vid_2 is None:
            _, og_rgb_2, og_vid_2, dt2_ms = _find_nearest_rgb_frame(world4d_fused, f, 2)

        def _load(og_rgb, og_vid):
            if og_rgb is None or og_vid is None:
                return None
            raw = extract_frame_from_video(og_vid, og_rgb, video_base_path)
            if raw is None:
                return None
            return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        raw1 = _load(og_rgb_1, og_vid_1)
        raw2 = _load(og_rgb_2, og_vid_2)

        def _annotate(img, joints, R, T, K, color):
            if img is None or joints is None or K is None:
                return img
            colors = [color] * len(joints)
            return viz.project_pose_into_rgb(img, joints, R, T, K,
                                             joint_colors=colors,
                                             joint_labels=[None] * len(joints),
                                             alpha=alpha)

        A = _annotate(raw1.copy() if raw1 is not None else None, cam1_joints, R1, T1, K1, COLOR_OWN1)
        B = _annotate(raw2.copy() if raw2 is not None else None, cam2_joints, R2, T2, K2, COLOR_OWN2)
        C = _annotate(raw1.copy() if raw1 is not None else None, cam2_joints, R1, T1, K1, COLOR_OTHER)
        D = _annotate(raw2.copy() if raw2 is not None else None, cam1_joints, R2, T2, K2, COLOR_OTHER)

        if zoom_in:
            # For cross-rows (C, D): shift to home-camera translation so the crop
            # lands on the actual person position in each frame.
            cam2_joints_c1 = cam2_joints  # cam2 pose shifted to cam1's root
            cam1_joints_c2 = cam1_joints  # cam1 pose shifted to cam2's root
            if (cam1_joints is not None and cam2_joints is not None
                    and cam1_roots is not None and cam2_roots is not None):
                cam2_joints_c1 = cam2_joints.copy()
                cam1_joints_c2 = cam1_joints.copy()
                for k in range(min(len(cam1_joints), len(cam2_joints))):
                    cam2_joints_c1[k] = cam2_joints[k] + (cam1_roots[k] - cam2_roots[k])
                    cam1_joints_c2[k] = cam1_joints[k] + (cam2_roots[k] - cam1_roots[k])

            # Re-annotate C and D with translation-shifted joints
            C = _annotate(raw1.copy() if raw1 is not None else None,
                          cam2_joints_c1, R1, T1, K1, COLOR_OTHER)
            D = _annotate(raw2.copy() if raw2 is not None else None,
                          cam1_joints_c2, R2, T2, K2, COLOR_OTHER)

            def _crop(img, joints, R, T, K):
                if img is None or joints is None or K is None:
                    return img
                pts = _project_joints_to_2d(joints, R, T, K)
                return _crop_image_around_points(img, pts)
            A = _crop(A, cam1_joints,    R1, T1, K1)
            B = _crop(B, cam2_joints,    R2, T2, K2)
            C = _crop(C, cam2_joints_c1, R1, T1, K1)
            D = _crop(D, cam1_joints_c2, R2, T2, K2)

        dt1_str = f" Δt={dt1_ms:.0f}ms" if dt1_ms is not None else ""
        dt2_str = f" Δt={dt2_ms:.0f}ms" if dt2_ms is not None else ""
        panels.append((A, B, C, D, f"F{f}", dt1_str, dt2_str))

    if not panels:
        return None

    row_labels = [
        f"{cam1_name[:10]} own",
        f"{cam2_name[:10]} own",
        f"{cam1_name[:10]} + cross",
        f"{cam2_name[:10]} + cross",
    ]

    if save_dir is not None:
        import os as _os_strip
        _os_strip.makedirs(save_dir, exist_ok=True)
        for col_idx, panel_data in enumerate(panels):
            A_c, B_c, C_c, D_c = panel_data[:4]
            flabel_c = panel_data[4] if len(panel_data) > 4 else f"F{col_idx}"
            col_fig, col_axes = plt.subplots(4, 1, figsize=(3, 10))
            for r_ax, panel, rlabel in zip(col_axes, [A_c, B_c, C_c, D_c], row_labels):
                if panel is not None:
                    r_ax.imshow(panel)
                else:
                    r_ax.set_facecolor('#222222')
                    r_ax.text(0.5, 0.5, "N/A", ha='center', va='center',
                              transform=r_ax.transAxes, fontsize=7, color='gray')
                r_ax.axis('off')
                r_ax.set_ylabel(rlabel, fontsize=6)
            col_fig.suptitle(flabel_c, fontsize=8)
            col_fig.tight_layout()
            try:
                col_fig.savefig(_os_strip.path.join(save_dir, f"col_{col_idx:03d}.png"),
                                dpi=150, bbox_inches='tight')
            except Exception as _e:
                print(f"    [save col PNG] col_{col_idx:03d}: {_e}")
            plt.close(col_fig)

    n = len(panels)
    fig, axes = plt.subplots(4, n, figsize=(max(n * 2.5, 10), 10))
    if n == 1:
        axes = axes.reshape(4, 1)

    for col, panel_data in enumerate(panels):
        A, B, C, D, flabel = panel_data[:5]
        dt1_str = panel_data[5] if len(panel_data) > 5 else ""
        dt2_str = panel_data[6] if len(panel_data) > 6 else ""
        for row, (panel, rlabel) in enumerate(zip([A, B, C, D], row_labels)):
            ax = axes[row, col]
            if panel is not None:
                ax.imshow(panel)
            else:
                ax.set_facecolor('#222222')
                ax.text(0.5, 0.5, "N/A", ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='gray')
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(rlabel, fontsize=7)
            if row == 0:
                ax.set_title(f"{flabel}{dt1_str}", fontsize=7)
            elif row == 1:
                if dt2_str:
                    ax.set_title(dt2_str, fontsize=6, color='gray')

    fig.suptitle(title, fontsize=11, y=1.01)
    plt.tight_layout()
    return fig


def plot_error_histogram_worst_frames(
    err_dict,
    metric='pose_l2_procrustes_mean',
    top_percentile=10,
    title="PA-MPJPE Error Distribution",
):
    """
    Histogram of per-frame PA-MPJPE errors with the top-percentile threshold marked.

    Args:
        err_dict: error dict from compute_all_frame_errors
        metric: which error key to plot
        top_percentile: threshold percentile (e.g. 10 → top 10% shaded red)
        title: figure title

    Returns:
        matplotlib Figure
    """
    valid_mask = err_dict['has_match'] & ~np.isnan(err_dict[metric])
    errors = err_dict[metric][valid_mask]

    if len(errors) == 0:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid frames", ha='center', va='center')
        return fig

    threshold = np.percentile(errors, 100 - top_percentile)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    n, bins, patches = ax.hist(errors, bins=60, color='steelblue', edgecolor='white', alpha=0.85)

    # shade the bad region
    for patch, left in zip(patches, bins[:-1]):
        if left >= threshold:
            patch.set_facecolor('#d62728')

    ax.axvline(threshold, color='#d62728', linewidth=2, linestyle='--',
               label=f'Top {top_percentile}% threshold ({threshold:.3f} m)')
    ax.set_xlabel('PA-MPJPE (m)', fontsize=13)
    ax.set_ylabel('Frame count', fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    return fig


def visualize_bad_frame_cross_projection(
    world4d_fused,
    frame_idx,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    alpha=0.7,
):
    """
    2×2 cross-projection panel for a single bad frame.

    Layout:
      A (top-left):  cam1 RGB  +  cam1 joints  (cyan)
      B (top-right): cam2 RGB  +  cam2 joints  (orange)
      C (bot-left):  cam1 RGB  +  cam2 joints reprojected through cam1 K/R/T  (magenta)
      D (bot-right): cam2 RGB  +  cam1 joints reprojected through cam2 K/R/T  (magenta)

    In panels A/B the skeleton belongs to the camera whose frame is shown.
    In panels C/D the skeleton comes from the *other* camera — any mismatch
    between the skeleton and the person in the image reveals the cross-view
    inconsistency.

    Args:
        world4d_fused: fused world4d dict
        frame_idx: frame key to visualise
        cam1_name/cam2_name: display labels
        video_base_path: root path for video files
        alpha: skeleton overlay opacity

    Returns:
        matplotlib Figure, or None if data is unavailable
    """
    import cv2

    if frame_idx not in world4d_fused:
        return None

    frame_data = world4d_fused[frame_idx]

    # --- collect per-camera joints (world coords) ---
    cam1_joints, cam2_joints = None, None
    if frame_data.get('camera_1_data'):
        cam1_joints = np.stack([d['joints_world'] for d in frame_data['camera_1_data']])
    if frame_data.get('camera_2_data'):
        cam2_joints = np.stack([d['joints_world'] for d in frame_data['camera_2_data']])

    if cam1_joints is None and cam2_joints is None:
        return None

    # --- camera extrinsics / intrinsics ---
    cam1 = frame_data.get('camera_1', np.eye(4))
    cam2 = frame_data.get('camera_2', np.eye(4))
    R1, T1 = cam1[:3, :3], cam1[:3, 3]
    R2, T2 = cam2[:3, :3], cam2[:3, 3]
    K1 = frame_data.get('K_calib_1')
    K2 = frame_data.get('K_calib_2')

    # --- RGB frames ---
    og_rgb_1 = frame_data.get('og_rgb_frame_1')
    og_vid_1 = frame_data.get('og_video_path_1')
    og_rgb_2 = frame_data.get('og_rgb_frame_2')
    og_vid_2 = frame_data.get('og_video_path_2')

    if og_rgb_1 is None or og_vid_1 is None:
        _, og_rgb_1, og_vid_1, _ = _find_nearest_rgb_frame(world4d_fused, frame_idx, 1)
    if og_rgb_2 is None or og_vid_2 is None:
        _, og_rgb_2, og_vid_2, _ = _find_nearest_rgb_frame(world4d_fused, frame_idx, 2)

    def _get_raw(og_rgb, og_vid):
        if og_rgb is None or og_vid is None:
            return None
        raw = extract_frame_from_video(og_vid, og_rgb, video_base_path)
        if raw is None:
            return None
        return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    raw1 = _get_raw(og_rgb_1, og_vid_1)
    raw2 = _get_raw(og_rgb_2, og_vid_2)

    if raw1 is None and raw2 is None:
        return None

    viz = FastTennisVisualizer()

    COLOR_OWN   = (0, 255, 255)    # cyan  — own-camera pose
    COLOR_OTHER = (255, 0, 255)    # magenta — cross-projected pose

    def _annotate(img, joints, R, T, K, color):
        if img is None or joints is None or K is None:
            return img
        colors = [color] * len(joints)
        return viz.project_pose_into_rgb(img, joints, R, T, K,
                                         joint_colors=colors,
                                         joint_labels=[None] * len(joints),
                                         alpha=alpha)

    # panels
    panel_A = _annotate(raw1.copy() if raw1 is not None else None,
                        cam1_joints, R1, T1, K1, COLOR_OWN)
    panel_B = _annotate(raw2.copy() if raw2 is not None else None,
                        cam2_joints, R2, T2, K2, COLOR_OWN)
    panel_C = _annotate(raw1.copy() if raw1 is not None else None,
                        cam2_joints, R1, T1, K1, COLOR_OTHER)   # cam2 pose → cam1 frame
    panel_D = _annotate(raw2.copy() if raw2 is not None else None,
                        cam1_joints, R2, T2, K2, COLOR_OTHER)   # cam1 pose → cam2 frame

    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)

    panel_info = [
        (axes[0, 0], panel_A, f"A — {cam1_name} frame + {cam1_name} pose (cyan)"),
        (axes[0, 1], panel_B, f"B — {cam2_name} frame + {cam2_name} pose (cyan)"),
        (axes[1, 0], panel_C, f"C — {cam1_name} frame + {cam2_name} pose cross-projected (magenta)"),
        (axes[1, 1], panel_D, f"D — {cam2_name} frame + {cam1_name} pose cross-projected (magenta)"),
    ]

    for ax, panel, label in panel_info:
        if panel is not None:
            ax.imshow(panel)
        else:
            ax.text(0.5, 0.5, "No RGB available", ha='center', va='center',
                    transform=ax.transAxes, fontsize=11)
        ax.set_title(label, fontsize=10)
        ax.axis('off')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=np.array(COLOR_OWN) / 255,   edgecolor='black',
              label='Own-camera pose (cyan)'),
        Patch(facecolor=np.array(COLOR_OTHER) / 255, edgecolor='black',
              label='Cross-projected pose (magenta)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 0.01), frameon=True)
    fig.suptitle(f"Cross-Projection Comparison — Frame {frame_idx}", fontsize=12, y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    return fig


def visualize_worst_frames_rgb_strip_cam2centered(
    world4d_fused,
    frames,
    cam1_name="Camera 1",
    cam2_name="Camera 2",
    video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
    alpha=0.7,
    title="RGB Cross-Projection Strip (Cam2-Centered)",
    zoom_in=True,
    save_dir=None,
):
    """
    Variant of visualize_worst_frames_rgb_strip where row 4 (cam2 frame + cam1
    cross-projected) translates cam1's skeleton to be root-aligned at cam2's
    translation.  This isolates *shape* differences from translation errors.

    Row 1: cam1 frame + cam1 pose (cyan — own camera)
    Row 2: cam2 frame + cam2 pose (orange — own camera)
    Row 3: cam1 frame + cam2 pose cross-projected (magenta)
    Row 4: cam2 frame + cam1 pose, root-centered at cam2 translation (magenta)

    Returns a matplotlib Figure, or None if no data is available.
    """
    import cv2

    COLOR_OWN1  = (0, 255, 255)   # cyan
    COLOR_OWN2  = (255, 165, 0)   # orange
    COLOR_OTHER = (255, 0, 255)   # magenta
    PELVIS_IDX  = 8               # index of pelvis in JOINT_NAMES

    viz = FastTennisVisualizer()
    panels = []

    for f in frames:
        if f not in world4d_fused:
            panels.append((None, None, None, None, f"F{f}", "", ""))
            continue

        fd = world4d_fused[f]
        cam1_joints = cam2_joints = None
        cam1_roots  = cam2_roots  = None

        if fd.get('camera_1_data'):
            cam1_joints = np.stack([d['joints_world'] for d in fd['camera_1_data']])
            cam1_roots  = cam1_joints[:, PELVIS_IDX, :]
        if fd.get('camera_2_data'):
            cam2_joints = np.stack([d['joints_world'] for d in fd['camera_2_data']])
            cam2_roots  = cam2_joints[:, PELVIS_IDX, :]

        cam1 = fd.get('camera_1', np.eye(4))
        cam2 = fd.get('camera_2', np.eye(4))
        R1, T1 = cam1[:3, :3], cam1[:3, 3]
        R2, T2 = cam2[:3, :3], cam2[:3, 3]
        K1 = fd.get('K_calib_1')
        K2 = fd.get('K_calib_2')

        og_rgb_1 = fd.get('og_rgb_frame_1')
        og_vid_1 = fd.get('og_video_path_1')
        og_rgb_2 = fd.get('og_rgb_frame_2')
        og_vid_2 = fd.get('og_video_path_2')

        dt1_ms = dt2_ms = None
        if og_rgb_1 is None or og_vid_1 is None:
            _, og_rgb_1, og_vid_1, dt1_ms = _find_nearest_rgb_frame(world4d_fused, f, 1)
        if og_rgb_2 is None or og_vid_2 is None:
            _, og_rgb_2, og_vid_2, dt2_ms = _find_nearest_rgb_frame(world4d_fused, f, 2)

        def _load(og_rgb, og_vid):
            if og_rgb is None or og_vid is None:
                return None
            raw = extract_frame_from_video(og_vid, og_rgb, video_base_path)
            return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB) if raw is not None else None

        raw1 = _load(og_rgb_1, og_vid_1)
        raw2 = _load(og_rgb_2, og_vid_2)

        def _annotate(img, joints, R, T, K, color):
            if img is None or joints is None or K is None:
                return img
            return viz.project_pose_into_rgb(
                img, joints, R, T, K,
                joint_colors=[color] * len(joints),
                joint_labels=[None] * len(joints),
                alpha=alpha,
            )

        # Translate cam1 skeleton(s) to be root-aligned at cam2's position
        cam1_joints_c2 = None
        if cam1_joints is not None and cam2_joints is not None:
            cam1_joints_c2 = cam1_joints.copy()
            n_match = min(len(cam1_joints), len(cam2_joints))
            for k in range(n_match):
                root_offset = cam2_roots[k] - cam1_roots[k]
                cam1_joints_c2[k] = cam1_joints[k] + root_offset
        elif cam1_joints is not None:
            cam1_joints_c2 = cam1_joints

        # Translate cam2 skeleton(s) to be root-aligned at cam1's position
        cam2_joints_c1 = None
        if cam1_joints is not None and cam2_joints is not None:
            cam2_joints_c1 = cam2_joints.copy()
            n_match = min(len(cam1_joints), len(cam2_joints))
            for k in range(n_match):
                root_offset = cam1_roots[k] - cam2_roots[k]
                cam2_joints_c1[k] = cam2_joints[k] + root_offset
        elif cam2_joints is not None:
            cam2_joints_c1 = cam2_joints

        A = _annotate(raw1.copy() if raw1 is not None else None, cam1_joints,    R1, T1, K1, COLOR_OWN1)
        B = _annotate(raw2.copy() if raw2 is not None else None, cam2_joints,    R2, T2, K2, COLOR_OWN2)
        C = _annotate(raw1.copy() if raw1 is not None else None, cam2_joints_c1, R1, T1, K1, COLOR_OTHER)
        D = _annotate(raw2.copy() if raw2 is not None else None, cam1_joints_c2, R2, T2, K2, COLOR_OTHER)

        if zoom_in:
            def _crop(img, joints, R, T, K):
                if img is None or joints is None or K is None:
                    return img
                pts = _project_joints_to_2d(joints, R, T, K)
                return _crop_image_around_points(img, pts)
            A = _crop(A, cam1_joints,    R1, T1, K1)
            B = _crop(B, cam2_joints,    R2, T2, K2)
            C = _crop(C, cam2_joints_c1, R1, T1, K1)
            D = _crop(D, cam1_joints_c2, R2, T2, K2)

        dt1_str = f" Δt={dt1_ms:.0f}ms" if dt1_ms is not None else ""
        dt2_str = f" Δt={dt2_ms:.0f}ms" if dt2_ms is not None else ""
        panels.append((A, B, C, D, f"F{f}", dt1_str, dt2_str))

    if not panels:
        return None

    row_labels = [
        f"{cam1_name[:10]} own",
        f"{cam2_name[:10]} own",
        f"{cam1_name[:10]} + cam2 (centered)",
        f"{cam2_name[:10]} + cam1 (centered)",
    ]

    if save_dir is not None:
        import os as _os_strip
        _os_strip.makedirs(save_dir, exist_ok=True)
        for col_idx, panel_data in enumerate(panels):
            A_c, B_c, C_c, D_c = panel_data[:4]
            flabel_c = panel_data[4] if len(panel_data) > 4 else f"F{col_idx}"
            col_fig, col_axes = plt.subplots(4, 1, figsize=(3, 10))
            for r_ax, panel, rlabel in zip(col_axes, [A_c, B_c, C_c, D_c], row_labels):
                if panel is not None:
                    r_ax.imshow(panel)
                else:
                    r_ax.set_facecolor('#222222')
                    r_ax.text(0.5, 0.5, "N/A", ha='center', va='center',
                              transform=r_ax.transAxes, fontsize=7, color='gray')
                r_ax.axis('off')
                r_ax.set_ylabel(rlabel, fontsize=6)
            col_fig.suptitle(flabel_c, fontsize=8)
            col_fig.tight_layout()
            try:
                col_fig.savefig(_os_strip.path.join(save_dir, f"col_{col_idx:03d}.png"),
                                dpi=150, bbox_inches='tight')
            except Exception as _e:
                print(f"    [save col PNG] col_{col_idx:03d}: {_e}")
            plt.close(col_fig)

    n = len(panels)
    fig, axes = plt.subplots(4, n, figsize=(max(n * 2.5, 10), 10))
    if n == 1:
        axes = axes.reshape(4, 1)

    for col, panel_data in enumerate(panels):
        A, B, C, D, flabel = panel_data[:5]
        dt1_str = panel_data[5] if len(panel_data) > 5 else ""
        dt2_str = panel_data[6] if len(panel_data) > 6 else ""
        for row, (panel, rlabel) in enumerate(zip([A, B, C, D], row_labels)):
            ax = axes[row, col]
            if panel is not None:
                ax.imshow(panel)
            else:
                ax.set_facecolor('#222222')
                ax.text(0.5, 0.5, "N/A", ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='gray')
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(rlabel, fontsize=7)
            if row == 0:
                ax.set_title(f"{flabel}{dt1_str}", fontsize=7)
            elif row == 1 and dt2_str:
                ax.set_title(dt2_str, fontsize=6, color='gray')

    fig.suptitle(title, fontsize=11, y=1.01)
    plt.tight_layout()
    return fig


def plot_error_histogram_deciles(
    err_dict,
    metric='pose_l2_procrustes_mean',
    n_deciles=10,
    title="PA-MPJPE Distribution by Decile",
):
    """
    Histogram of per-frame PA-MPJPE errors with each decile color-coded.
    Uses RdYlGn_r: green for the best (lowest-error) decile, red for the worst.
    Vertical dashed lines mark decile boundaries.

    Returns matplotlib Figure.
    """
    valid_mask = err_dict['has_match'] & ~np.isnan(err_dict[metric])
    errors = err_dict[metric][valid_mask]

    if len(errors) == 0:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid frames", ha='center', va='center')
        return fig

    decile_bounds = np.percentile(errors, np.linspace(0, 100, n_deciles + 1))
    _DECILE_PALETTE = [
        '#9ebfe2', '#d38d78', '#cbd0af', '#61642b', '#d97066',
        '#e0bd72', '#b4c4ad', '#cdc77f', '#936a2f', '#481f1f',
    ]
    decile_colors = [_DECILE_PALETTE[i % len(_DECILE_PALETTE)] for i in range(n_deciles)]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    n_counts, bins, patches = ax.hist(errors, bins=60, edgecolor='white', alpha=0.9)

    for patch, left in zip(patches, bins[:-1]):
        d_idx = int(np.searchsorted(decile_bounds[1:], left, side='left'))
        d_idx = min(d_idx, n_deciles - 1)
        patch.set_facecolor(decile_colors[d_idx])

    for bound in decile_bounds[1:-1]:
        ax.axvline(bound, color='white', linewidth=0.8, linestyle='--', alpha=0.6)

    ax.set_xlabel('PA-MPJPE (m)', fontsize=16)
    ax.set_ylabel('Frame count', fontsize=16)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis='both', labelsize=13)
    plt.tight_layout()
    return fig


def _get_consecutive_frames_util(world4d, center_frame, n=10, step=1):
    """Return up to n frame keys from world4d centred on center_frame, with stride step."""
    sorted_keys = sorted(world4d.keys())
    if center_frame not in sorted_keys:
        return [center_frame]
    ci = sorted_keys.index(center_frame)
    half = (n * step) // 2
    start = max(0, ci - half)
    end = min(len(sorted_keys), start + n * step)
    start = max(0, end - n * step)
    return sorted_keys[start:end:step]


def generate_decile_frames_pdf(
    world4d_fused,
    final_w1,
    final_w2,
    err_fused,
    cam1_name,
    cam2_name,
    output_dir,
    video_base_path,
    output_folder_name,
    n_deciles=10,
    n_per_decile=5,
    seq_len=10,
    n_subsample=10,
):
    """
    Generates a PDF and per-image PNGs organised by error decile.

    The error distribution is split into n_deciles equal-width percentile bins
    (D1 = best, D10 = worst).  From each decile, n_per_decile representative
    frames are chosen via Gonzalez greedy max-spread sampling (worst-first seed).

    For each selected frame, five visualisation pages are produced:
      A  RGB strip (full frame)
      B  RGB strip cropped around joints
      C  RGB strip cropped, cam2-centered cross-projection (highlights shape errors)
      D  3D zoomed skeleton comparison
      E  3D court view

    Individual PNGs are saved under:
      {output_dir}/decile_frames/decile_{i+1:02d}_{lo_pct:.0f}_{hi_pct:.0f}pct/
        sample_{j+1:02d}_frame_{f:06d}_{tag}.png

    A combined PDF is saved to:
      {output_dir}/{output_folder_name}_decile_frames.pdf
    """
    import os as _os

    metric = 'pose_l2_procrustes_mean'
    valid_mask = err_fused['has_match'] & ~np.isnan(err_fused[metric])
    valid_indices = err_fused['frame_idx'][valid_mask]
    valid_errors  = err_fused[metric][valid_mask]

    if len(valid_indices) == 0:
        print("[Decile Frames PDF] No valid frames, skipping.")
        return

    decile_bounds = np.percentile(valid_errors, np.linspace(0, 100, n_deciles + 1))
    decile_bounds[-1] += 1e-9  # include the maximum value

    figures = []

    fig_hist = plot_error_histogram_deciles(
        err_fused, metric=metric, n_deciles=n_deciles,
        title=f"PA-MPJPE Distribution — {n_deciles} Deciles (green=best, red=worst)",
    )
    figures.append(("Error Distribution (Deciles)", fig_hist))

    base_frames_dir = _os.path.join(output_dir, "decile_frames")
    _os.makedirs(base_frames_dir, exist_ok=True)

    hist_png_path = _os.path.join(base_frames_dir, "histogram.png")
    try:
        fig_hist.savefig(hist_png_path, dpi=150, bbox_inches='tight')
        print(f"  Histogram PNG: {hist_png_path}")
    except Exception as _e:
        print(f"  [histogram PNG] {_e}")

    for d_idx in range(n_deciles):
        lo  = decile_bounds[d_idx]
        hi  = decile_bounds[d_idx + 1]
        lo_pct = d_idx * (100.0 / n_deciles)
        hi_pct = (d_idx + 1) * (100.0 / n_deciles)

        decile_mask = (valid_errors >= lo) & (valid_errors < hi)
        d_indices = valid_indices[decile_mask].tolist()
        d_errors  = valid_errors[decile_mask].tolist()

        if not d_indices:
            print(f"  [Decile {d_idx+1}] No frames in [{lo:.4f}, {hi:.4f}], skipping.")
            continue

        # Feature extraction for Gonzalez diversity sampling
        feat_list, idx_list, err_list = [], [], []
        for f, e in zip(d_indices, d_errors):
            fd = world4d_fused.get(f, {})
            c1d = fd.get('camera_1_data') or fd.get('camera_2_data')
            if c1d:
                jw = np.array(c1d[0]['joints_world'])
                feat_list.append(jw.flatten())
                idx_list.append(f)
                err_list.append(e)

        if not feat_list:
            feat_list = [[e] for e in d_errors]
            idx_list  = d_indices
            err_list  = d_errors

        features     = np.array(feat_list)
        sort_order   = np.argsort(err_list)[::-1]   # worst-first seed for Gonzalez
        sorted_idx   = [idx_list[i] for i in sort_order]
        sorted_feats = features[sort_order]

        n_select       = min(n_per_decile, len(sorted_idx))
        selected       = gonzalez_sample_frames(sorted_idx, sorted_feats, n_select)
        frame_to_error = dict(zip(idx_list, err_list))

        decile_dir = _os.path.join(
            base_frames_dir,
            f"decile_{d_idx+1:02d}_{lo_pct:.0f}_{hi_pct:.0f}pct",
        )
        _os.makedirs(decile_dir, exist_ok=True)

        print(f"  [Decile {d_idx+1}/{n_deciles} | {lo_pct:.0f}–{hi_pct:.0f}%] "
              f"{len(selected)} frames selected from {len(d_indices)} candidates")

        for j, f in enumerate(selected):
            err_val   = frame_to_error.get(f, float('nan'))
            seq_label = f"Frame {f} | PA-MPJPE = {err_val:.4f} m"
            prefix    = f"D{d_idx+1} Sample {j+1}/{n_select} [{lo_pct:.0f}–{hi_pct:.0f}%]"
            base_name = f"sample_{j+1:02d}_frame_{f:06d}"

            seq_fused = _get_consecutive_frames_util(world4d_fused, f, seq_len, step=n_subsample)
            seq_w1    = _get_consecutive_frames_util(final_w1,       f, seq_len, step=n_subsample)
            seq_w2    = _get_consecutive_frames_util(final_w2,       f, seq_len, step=n_subsample)

            def _save_append(fig, tag, page_name):
                """Save fig as grid.png inside a per-tag folder; append to PDF list."""
                if fig is None:
                    return
                col_dir = _os.path.join(decile_dir, f"{base_name}_{tag}")
                _os.makedirs(col_dir, exist_ok=True)
                try:
                    fig.savefig(_os.path.join(col_dir, "grid.png"),
                                dpi=150, bbox_inches='tight')
                except Exception as _e:
                    print(f"    [save grid PNG] {tag}: {_e}")
                figures.append((page_name, fig))

            col_dir_a = _os.path.join(decile_dir, f"{base_name}_rgb_strip")
            fig_a = visualize_worst_frames_rgb_strip(
                world4d_fused, seq_fused,
                cam1_name=cam1_name, cam2_name=cam2_name,
                video_base_path=video_base_path,
                title=f"{prefix} — RGB Strip | {seq_label}",
                save_dir=col_dir_a,
            )
            _save_append(fig_a, "rgb_strip", f"{prefix} RGB Strip")

            col_dir_b = _os.path.join(decile_dir, f"{base_name}_rgb_cropped")
            fig_b = visualize_worst_frames_rgb_strip(
                world4d_fused, seq_fused,
                cam1_name=cam1_name, cam2_name=cam2_name,
                video_base_path=video_base_path,
                title=f"{prefix} — RGB Strip Cropped | {seq_label}",
                zoom_in=True,
                save_dir=col_dir_b,
            )
            _save_append(fig_b, "rgb_cropped", f"{prefix} RGB Strip Cropped")

            col_dir_c = _os.path.join(decile_dir, f"{base_name}_rgb_cropped_cam2centered")
            fig_c = visualize_worst_frames_rgb_strip_cam2centered(
                world4d_fused, seq_fused,
                cam1_name=cam1_name, cam2_name=cam2_name,
                video_base_path=video_base_path,
                title=f"{prefix} — RGB Strip Cropped Cam2-Centered | {seq_label}",
                zoom_in=True,
                save_dir=col_dir_c,
            )
            _save_append(fig_c, "rgb_cropped_cam2centered", f"{prefix} RGB Strip Cropped Cam2-Centered")

            fig_d = visualize_frame_comparison_grid_zoomed(
                final_w1, final_w2, seq_w1,
                cam1_name=cam1_name, cam2_name=cam2_name,
                title=f"{prefix} — 3D Zoomed | {seq_label}",
                max_frames=seq_len,
            )
            _save_append(fig_d, "3d_zoomed", f"{prefix} 3D Zoomed")

            fig_e = visualize_frame_comparison_grid_court(
                final_w1, final_w2, seq_w1,
                cam1_name=cam1_name, cam2_name=cam2_name,
                title=f"{prefix} — 3D Court | {seq_label}",
                max_frames=seq_len,
            )
            _save_append(fig_e, "3d_court", f"{prefix} 3D Court")

    pdf_path = _os.path.join(output_dir, f"{output_folder_name}_decile_frames.pdf")
    generate_summary_pdf_vector(pdf_path, figures)
    print(f"  Decile-frames PDF: {pdf_path}")
    print(f"  Individual PNGs:   {base_frames_dir}/")

    for _, fig in figures:
        try:
            plt.close(fig)
        except Exception:
            pass


def plot_integer_frame_offset_sweep(shifts, errors, n_valid, best_shift, best_shift_ms, fps=30.0):
    """
    Plot the result of sweep_integer_frame_offsets.

    Two-panel figure:
      Top:    mean PA-MPJPE vs. integer frame shift N, best shift marked in red.
      Bottom: number of valid matched frames vs. N.

    Args:
        shifts:        np.ndarray of tested shift values (frames).
        errors:        np.ndarray of mean PA-MPJPE per shift.
        n_valid:       np.ndarray of matched-frame counts per shift.
        best_shift:    int, the optimal frame shift.
        best_shift_ms: float, best_shift in ms.
        fps:           frames per second (for axis labelling).

    Returns:
        matplotlib Figure.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    valid = ~np.isnan(errors)
    ax1.plot(shifts[valid], errors[valid], 'b-o', markersize=5, linewidth=1.5, label='Mean PA-MPJPE')
    ax1.axvline(best_shift, color='red', linestyle='--', linewidth=1.5,
                label=f'Best: N={best_shift} frames ({best_shift_ms:.0f} ms @ {fps:.1f} fps)')
    ax1.set_ylabel('Mean PA-MPJPE (m)')
    ax1.set_title(
        f'Frame-Shift Sweep Diagnostic\n'
        f'Best shift: {best_shift} frames ≈ {best_shift_ms:.0f} ms  |  '
        f'Suggested: --start_offset {best_shift_ms - 200:.0f} --end_offset {best_shift_ms + 200:.0f}'
    )
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    bar_width = max(1, int(shifts[1] - shifts[0]) * 0.7) if len(shifts) > 1 else 1
    ax2.bar(shifts, n_valid, width=bar_width,
            color='steelblue', alpha=0.7)
    ax2.set_xlabel('Frame shift N  (cam2 key = cam1 key + N)')
    ax2.set_ylabel('# valid matched frames')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

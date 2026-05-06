"""
Mocap-specific plotting functions — adapted from prompthmr/utils/plots_and_pdf_analysis.py.

Replaces tennis court lines with a uniform grid (1.524m spacing, X: 0–6.08m, Y: 0–7.6m).
"""
import math
import os
import numpy as np
import matplotlib.pyplot as plt

from mocap_stuff.mocap_grid_visualizer import MocapGridVisualizer, GRID_X_MAX, GRID_Y_MAX, GRID_SPACING

from utils.world4d_utils import (
    extract_matched_joints_by_pid_single,
    procrustes_align_two_poses,
)

# =========================================================
# CONSTANTS
# =========================================================
FIGURE_WIDTH = 16
FIGURE_HEIGHT = 9
FIGURE_SIZE = (FIGURE_WIDTH, FIGURE_HEIGHT)

MULTI_CAM_COLORS = ["#B8DFE0", "#F5DFC5", "#B4E2B4", "#E1BCE1", "#F2E28A", "#D18CAE"]


# =========================================================
# 2D grid line drawing (replaces draw_tennis_court_lines)
# =========================================================

def draw_mocap_grid_lines(ax, line_color='white', line_width=1.5, alpha=0.9):
    """
    Draw mocap grid lines on a 2D axes.

    Lines at every GRID_SPACING along X and Y on the 6.08 x 7.6 m grid.
    """
    # Vertical lines (constant X)
    x = 0.0
    while x <= GRID_X_MAX + 1e-6:
        ax.plot([x, x], [0, GRID_Y_MAX], color=line_color, linewidth=line_width, alpha=alpha)
        x += GRID_SPACING

    # Horizontal lines (constant Y)
    y = 0.0
    while y <= GRID_Y_MAX + 1e-6:
        ax.plot([0, GRID_X_MAX], [y, y], color=line_color, linewidth=line_width, alpha=alpha)
        y += GRID_SPACING


# =========================================================
# 3D grid view comparison (replaces visualize_frame_comparison_grid_court)
# =========================================================

def _draw_grid_and_skeletons(ax, viz, j1, j2, R1, T1, R2, T2,
                             trans1=None, trans2=None,
                             cam1_name="Cam1", cam2_name="Cam2"):
    """Draw mocap grid and skeletons with camera pose info text box."""
    ax.computed_zorder = False
    gf, gs, wl = viz._get_grid_collections()
    ax.add_collection3d(gf)
    ax.add_collection3d(gs)
    ax.add_collection3d(wl)
    viz._draw_skeletons_batch(ax, [j1], viz.colors_cam1, 'o', '-')
    viz._draw_skeletons_batch(ax, [j2], viz.colors_cam2, 's', '--')
    viz._add_camera_fast(ax, R1, T1, ['darkred', 'darkgreen', 'darkblue'], 'black', 'o', 1.0, is_c2w=True)
    viz._add_camera_fast(ax, R2, T2, ['salmon', 'lightgreen', 'lightblue'], 'gray', '^', 1.0, is_c2w=True)
    viz._set_view_limits(ax, [])

    if trans1 is not None and trans2 is not None:
        T1_arr = np.asarray(T1).reshape(3)
        T2_arr = np.asarray(T2).reshape(3)
        C1 = T1_arr
        C2 = T2_arr

        info_text = (
            f"{cam1_name[:8]}:\n"
            f" Cam:({C1[0]:.1f},{C1[1]:.1f},{C1[2]:.1f})\n"
            f" Root:({trans1[0]:.1f},{trans1[1]:.1f},{trans1[2]:.1f})\n"
            f"{cam2_name[:8]}:\n"
            f" Cam:({C2[0]:.1f},{C2[1]:.1f},{C2[2]:.1f})\n"
            f" Root:({trans2[0]:.1f},{trans2[1]:.1f},{trans2[2]:.1f})"
        )
        ax.text2D(0.02, 0.98, info_text, transform=ax.transAxes,
                  fontsize=5, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='black', alpha=0.5),
                  color='white')


def visualize_frame_comparison_grid_mocap(w1, w2, frames,
                                          cam1_name="Camera 1", cam2_name="Camera 2",
                                          title='Grid View: Camera 1 (cyan) vs Camera 2 (orange)'):
    """Returns figure for grid view comparison (two cameras)."""
    viz = MocapGridVisualizer()
    frames = frames[:3]
    num_frames = len(frames)

    if num_frames == 0:
        print("[Grid Viz Mocap] No frames to visualize")
        return None

    fig = plt.figure(figsize=FIGURE_SIZE)
    print(f"[Grid Viz Mocap] Generating grid for frames: {frames}")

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
        _draw_grid_and_skeletons(ax1, viz, j1, j2, cam1[:3, :3], cam1[:3, 3], cam2[:3, :3], cam2[:3, 3],
                                  t1, t2, cam1_name, cam2_name)
        ax1.set_title(f'Frame {f}\nNo Alignment', fontsize=10)

        pj1, pj2, pt1, pt2 = procrustes_align_two_poses(j1, j2, t1, t2)
        ax2 = fig.add_subplot(2, num_frames, num_frames + i + 1, projection='3d')
        _draw_grid_and_skeletons(ax2, viz, pj1, pj2, cam1[:3, :3], cam1[:3, 3], cam2[:3, :3], cam2[:3, 3],
                                  pt1, t2, cam1_name, cam2_name)
        ax2.set_title(f'Procrustes Aligned', fontsize=10)

    if valid_frame_count == 0:
        plt.close(fig)
        print("[Grid Viz Mocap] No valid frames with matches")
        return None

    fig.suptitle(title, fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def visualize_frame_comparison_grid_mocap_multi(world4ds, frames, cam_names=None,
                                                 title='Grid View: Multi-Camera Comparison'):
    """
    Grid view showing ALL cameras overlayed in each cell.
    Each column is a frame; single row.
    """
    viz = MocapGridVisualizer()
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
        gf, gs, wl = viz._get_grid_collections()
        ax.add_collection3d(gf)
        ax.add_collection3d(gs)
        ax.add_collection3d(wl)

        for cam_idx in range(N):
            w4d = world4ds[cam_idx]
            if f not in w4d:
                continue
            frame = w4d[f]
            joints = frame['joints_world'].numpy() if hasattr(frame['joints_world'], 'numpy') else np.array(frame['joints_world'])
            cam_matrix = frame.get('camera', np.eye(4))

            if len(joints) == 0:
                continue

            valid_count += 1
            cam_color = MULTI_CAM_COLORS[cam_idx % len(MULTI_CAM_COLORS)]

            for person_j in joints:
                viz._draw_skeletons_batch(ax, [person_j], [cam_color], 'o', '-')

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


# =========================================================
# Heatmaps (replace court-specific versions)
# =========================================================

def plot_pose_distribution_heatmap_mocap(world4d_fused, title="Pose Distribution on Grid", bins=50,
                                         cam1_name=None, cam2_name=None):
    """
    Create a heatmap showing where players are located on the mocap grid.
    """
    from utils.plots_and_pdf_analysis import (
        extract_camera_positions_from_world4d,
        draw_camera_markers,
    )

    x_positions = []
    y_positions = []

    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]
        if 'trans_world' not in frame or len(frame['trans_world']) == 0:
            continue

        trans = frame['trans_world']
        if hasattr(trans, 'numpy'):
            trans = trans.numpy()

        if trans.ndim == 1:
            x_positions.append(trans[0])
            y_positions.append(trans[1])
        else:
            for i in range(trans.shape[0]):
                x_positions.append(trans[i, 0])
                y_positions.append(trans[i, 1])

    if not x_positions:
        print(f"[{title}] No valid positions found")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid position data", ha='center', va='center')
        return fig

    x_positions = np.array(x_positions)
    y_positions = np.array(y_positions)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_facecolor("#d7d9d6")

    heatmap, xedges, yedges = np.histogram2d(
        x_positions, y_positions,
        bins=bins,
        range=[[0, GRID_X_MAX], [0, GRID_Y_MAX]]
    )

    extent = [0, GRID_X_MAX, 0, GRID_Y_MAX]
    im = ax.imshow(
        heatmap.T,
        extent=extent,
        origin='lower',
        cmap='hot',
        aspect='equal',
        alpha=0.8
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Frame Count', fontsize=11)

    draw_mocap_grid_lines(ax, line_color='white', line_width=2, alpha=0.9)

    from matplotlib.patches import Rectangle
    grid_rect = Rectangle((0, 0), GRID_X_MAX, GRID_Y_MAX,
                           fill=False, edgecolor='white', linewidth=3,
                           alpha=1.0, zorder=5)
    ax.add_patch(grid_rect)

    if cam1_name is not None or cam2_name is not None:
        cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis = extract_camera_positions_from_world4d(world4d_fused)
        draw_camera_markers(ax, cam1_pos, cam2_pos,
                            cam1_name=cam1_name or "cam1",
                            cam2_name=cam2_name or "cam2",
                            cam1_zaxis=cam1_zaxis, cam2_zaxis=cam2_zaxis)

    GRID_BORDER = 2.0
    ax.set_xlim(-GRID_BORDER, GRID_X_MAX + GRID_BORDER)
    ax.set_ylim(-GRID_BORDER, GRID_Y_MAX + GRID_BORDER)
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_aspect('equal')

    ax.set_xticks(np.arange(0, GRID_X_MAX + 0.1, GRID_SPACING))
    ax.set_yticks(np.arange(0, GRID_Y_MAX + 0.1, GRID_SPACING))

    plt.tight_layout()

    print(f"[{title}] Total positions: {len(x_positions)}")
    print(f"  X range: [{x_positions.min():.2f}, {x_positions.max():.2f}]m")
    print(f"  Y range: [{y_positions.min():.2f}, {y_positions.max():.2f}]m")

    return fig


def plot_pose_error_heatmap_mocap(world4d_fused, err_fused, title="Pose Error by Grid Position", bins=30,
                                   cam1_name=None, cam2_name=None, world4ds=None,
                                   cam_names=None, hfov_deg=62.0):
    """
    Create a heatmap showing pose L2 error by grid position.
    """
    from utils.plots_and_pdf_analysis import (
        extract_camera_positions_from_world4d,
        draw_camera_markers,
        _draw_camera_fov_on_court,
    )

    frame_to_error = {}
    for i, frame_idx in enumerate(err_fused['frame_idx']):
        if err_fused['has_match'][i]:
            err_val = err_fused['pose_l2_procrustes_mean'][i]
            if not np.isnan(err_val):
                frame_to_error[frame_idx] = err_val

    x_positions = []
    y_positions = []
    errors = []

    for frame_idx in sorted(world4d_fused.keys()):
        if frame_idx not in frame_to_error:
            continue

        frame = world4d_fused[frame_idx]
        if 'trans_world' not in frame or len(frame['trans_world']) == 0:
            continue

        trans = frame['trans_world']
        if hasattr(trans, 'numpy'):
            trans = trans.numpy()

        error = frame_to_error[frame_idx]

        if trans.ndim == 1:
            x_positions.append(trans[0])
            y_positions.append(trans[1])
            errors.append(error)
        else:
            for i in range(trans.shape[0]):
                x_positions.append(trans[i, 0])
                y_positions.append(trans[i, 1])
                errors.append(error)

    if not x_positions:
        print(f"[{title}] No valid positions with errors found")
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.text(0.5, 0.5, "No valid position/error data", ha='center', va='center')
        return fig

    x_positions = np.array(x_positions)
    y_positions = np.array(y_positions)
    errors = np.array(errors)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.set_facecolor("#dededd")

    from scipy.stats import binned_statistic_2d
    stat, x_edges, y_edges, binnumber = binned_statistic_2d(
        x_positions, y_positions, errors,
        statistic='mean',
        bins=bins,
        range=[[0, GRID_X_MAX], [0, GRID_Y_MAX]]
    )

    extent = [0, GRID_X_MAX, 0, GRID_Y_MAX]
    im = ax.imshow(
        stat.T,
        extent=extent,
        origin='lower',
        cmap='coolwarm',
        aspect='auto',
        alpha=0.85,
        vmin=np.nanpercentile(errors, 5),
        vmax=np.nanpercentile(errors, 95)
    )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Mean Pose L2 Error (m)', fontsize=11)

    draw_mocap_grid_lines(ax, line_color='white', line_width=2, alpha=0.9)

    from matplotlib.patches import Rectangle
    grid_rect = Rectangle((0, 0), GRID_X_MAX, GRID_Y_MAX,
                           fill=False, edgecolor='white', linewidth=3,
                           alpha=1.0, zorder=5)
    ax.add_patch(grid_rect)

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
        cam1_pos, cam2_pos, cam1_zaxis, cam2_zaxis = extract_camera_positions_from_world4d(world4d_fused)
        draw_camera_markers(ax, cam1_pos, cam2_pos,
                            cam1_name=cam1_name or "cam1",
                            cam2_name=cam2_name or "cam2",
                            cam1_zaxis=cam1_zaxis, cam2_zaxis=cam2_zaxis)

    GRID_BORDER = 4.0
    ax.set_xlim(-GRID_BORDER, GRID_X_MAX + GRID_BORDER)
    ax.set_ylim(-GRID_BORDER, GRID_Y_MAX + GRID_BORDER)
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title(title, fontsize=14)

    ax.set_xticks(np.arange(0, GRID_X_MAX + 0.1, GRID_SPACING))
    ax.set_yticks(np.arange(0, GRID_Y_MAX + 0.1, GRID_SPACING))

    plt.tight_layout()

    print(f"[{title}] Total positions with errors: {len(x_positions)}")
    print(f"  Mean error: {np.mean(errors):.4f}m")
    print(f"  Error range: [{np.min(errors):.4f}, {np.max(errors):.4f}]m")

    return fig


def visualize_frame_comparison_grid_rgb_multi(world4d_fused, frames, cam_names=None,
                                               title="RGB View: Per-Camera Projected Poses",
                                               video_base_path="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
                                               alpha=0.5):
    """
    Create N-row × T-column grid of RGB frames with projected poses.

    Row i = camera i's view. Column j = frame j.
    Each cell shows: that camera's pose estimate (camera color) + fused pose (green).

    Args:
        world4d_fused: Fused world4d dict with camera_data per person
        frames: List of frame indices to visualize
        cam_names: List of camera name strings
        title: Figure title
        video_base_path: Base path for video files
        alpha: Skeleton overlay alpha

    Returns:
        matplotlib Figure or None
    """
    import cv2
    from utils.plots_and_pdf_analysis import extract_frame_from_video

    viz = MocapGridVisualizer()

    if not frames:
        return None

    # Filter to frames that exist in fused data
    frames = [f for f in frames if f in world4d_fused]
    if not frames:
        return None

    T = len(frames)

    # Discover all camera indices from the data
    all_cam_indices = set()
    for f in frames:
        for person_cam_data in world4d_fused[f].get('camera_data', []):
            for cam_obs in person_cam_data:
                all_cam_indices.add(cam_obs['camera_idx'])
    all_cam_indices = sorted(all_cam_indices)
    N = len(all_cam_indices)

    if N == 0:
        return None

    if cam_names is None:
        cam_names_map = {ci: f'Camera {ci}' for ci in all_cam_indices}
    else:
        cam_names_map = {ci: cam_names[ci] if ci < len(cam_names) else f'Camera {ci}'
                         for ci in all_cam_indices}

    COLOR_FUSED = '#00CC00'  # green for fused pose

    fig, axes = plt.subplots(N, T, figsize=(5 * T, 4 * N))
    if N == 1 and T == 1:
        axes = np.array([[axes]])
    elif N == 1:
        axes = axes.reshape(1, -1)
    elif T == 1:
        axes = axes.reshape(-1, 1)

    any_valid = False

    for col_idx, frame_idx in enumerate(frames):
        fused_frame = world4d_fused[frame_idx]
        camera_data = fused_frame.get('camera_data', [])

        # Get fused joints
        fused_joints = fused_frame['joints_world']
        if hasattr(fused_joints, 'numpy'):
            fused_joints = fused_joints.numpy()

        # Organize per-camera observations
        cam_observations = {ci: [] for ci in all_cam_indices}
        for person_idx, person_cam_data in enumerate(camera_data):
            for cam_obs in person_cam_data:
                ci = cam_obs['camera_idx']
                cam_observations[ci].append({
                    'joints_world': cam_obs['joints_world'],
                    'camera': cam_obs.get('camera', np.eye(4)),
                    'K': cam_obs.get('K'),
                    'og_rgb_frame': cam_obs.get('og_rgb_frame'),
                    'og_video_path': cam_obs.get('og_video_path'),
                    'person_idx': person_idx,
                })

        for row_idx, ci in enumerate(all_cam_indices):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            obs_list = cam_observations[ci]
            if not obs_list:
                ax.set_facecolor('#333333')
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        color='white', transform=ax.transAxes)
                if col_idx == 0:
                    ax.set_ylabel(cam_names_map[ci], fontsize=10, fontweight='bold')
                if row_idx == 0:
                    ax.set_title(f'Frame {frame_idx}', fontsize=10)
                continue

            # Use first observation for camera params and RGB
            obs0 = obs_list[0]
            K = obs0.get('K')
            og_rgb = obs0.get('og_rgb_frame')
            og_path = obs0.get('og_video_path')
            cam_matrix = obs0['camera']

            # Try to load RGB frame
            rgb_image = None
            if og_rgb is not None and og_path is not None and K is not None:
                raw = extract_frame_from_video(og_path, og_rgb, video_base_path)
                if raw is not None:
                    rgb_image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

            if rgb_image is None:
                ax.set_facecolor('#333333')
                ax.text(0.5, 0.5, 'No RGB', ha='center', va='center',
                        color='white', transform=ax.transAxes)
                if col_idx == 0:
                    ax.set_ylabel(cam_names_map[ci], fontsize=10, fontweight='bold')
                if row_idx == 0:
                    ax.set_title(f'Frame {frame_idx}', fontsize=10)
                continue

            # Project camera's own pose estimate (camera color)
            cam_color = MULTI_CAM_COLORS[ci % len(MULTI_CAM_COLORS)]
            cam_joints_list = []
            for obs in obs_list:
                j = obs['joints_world']
                if hasattr(j, 'numpy'):
                    j = j.numpy()
                cam_joints_list.append(j)

            if cam_joints_list:
                cam_joints_stacked = np.stack(cam_joints_list)
                cam_joint_colors = [cam_color] * len(cam_joints_list)
                rgb_image = viz.project_pose_into_rgb(
                    rgb_image, cam_joints_stacked,
                    cam_matrix[:3, :3], cam_matrix[:3, 3], K,
                    joint_colors=cam_joint_colors, alpha=alpha,
                )

            # Project fused pose (green)
            fused_joints_for_proj = []
            for obs in obs_list:
                p_idx = obs['person_idx']
                if p_idx < len(fused_joints):
                    fused_joints_for_proj.append(fused_joints[p_idx])

            if fused_joints_for_proj:
                fused_stacked = np.stack(fused_joints_for_proj)
                fused_colors = [COLOR_FUSED] * len(fused_joints_for_proj)
                rgb_image = viz.project_pose_into_rgb(
                    rgb_image, fused_stacked,
                    cam_matrix[:3, :3], cam_matrix[:3, 3], K,
                    joint_colors=fused_colors, alpha=alpha,
                )

            ax.imshow(rgb_image)
            any_valid = True

            # Border color matching camera
            for spine in ax.spines.values():
                spine.set_edgecolor(cam_color)
                spine.set_linewidth(3)

            if col_idx == 0:
                ax.set_ylabel(cam_names_map[ci], fontsize=10, fontweight='bold')
            if row_idx == 0:
                ax.set_title(f'Frame {frame_idx}', fontsize=10)

    if not any_valid:
        plt.close(fig)
        return None

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def plot_error_dict_timeseries(error_dict, metric_key, title, ylabel=None, cam_names=None):
    """
    Plot a timeseries of a metric from the error_dict structure.

    Plots the mean_fused_pose_error line (thick) + per-camera lines (thin).

    Args:
        error_dict: Dict from compute_camera_vs_fused_error_dict
        metric_key: One of 'pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe'
        title: Plot title
        ylabel: Y-axis label (defaults to metric_key)
        cam_names: Optional list of camera names for legend

    Returns:
        matplotlib Figure
    """
    timestamps = error_dict['timestamps']
    mean_vals = error_dict['mean_fused_pose_error'][metric_key]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Plot mean (thick black line)
    valid = ~np.isnan(mean_vals)
    ax.plot(timestamps[valid], mean_vals[valid], color='black', linewidth=2,
            label='Mean (all cameras)', alpha=0.9, zorder=10)

    # Plot per-camera lines
    cam_keys = [k for k in error_dict.keys()
                if k.endswith('_fused_pose') and k != 'mean_fused_pose_error']

    for idx, cam_key in enumerate(sorted(cam_keys)):
        cam_vals = error_dict[cam_key][metric_key]
        cam_valid = ~np.isnan(cam_vals)
        cam_label = cam_key.replace('_fused_pose', '')
        color = MULTI_CAM_COLORS[idx % len(MULTI_CAM_COLORS)]
        ax.plot(timestamps[cam_valid], cam_vals[cam_valid], color=color,
                linewidth=1, alpha=0.7, label=cam_label)

    ax.set_xlabel('Timestamp', fontsize=12)
    ax.set_ylabel(ylabel or metric_key, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_per_person_pose_distribution_mocap(world4d_fused, title="Per-Person Pose Distribution on Grid",
                                             bins=30, max_persons=6):
    """
    Grid of heatmaps, one per unique PID in the fused data.
    """
    from matplotlib.patches import Rectangle

    pid_positions = {}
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
            range=[[0, GRID_X_MAX], [0, GRID_Y_MAX]]
        )

        extent = [0, GRID_X_MAX, 0, GRID_Y_MAX]
        im = ax.imshow(
            heatmap.T, extent=extent, origin='lower',
            cmap='hot', aspect='auto', alpha=0.8
        )

        draw_mocap_grid_lines(ax, line_color='white', line_width=1, alpha=0.7)
        grid_rect = Rectangle((0, 0), GRID_X_MAX, GRID_Y_MAX,
                               fill=False, edgecolor='white', linewidth=2, zorder=5)
        ax.add_patch(grid_rect)

        ax.set_xlim(0, GRID_X_MAX)
        ax.set_ylim(0, GRID_Y_MAX)
        ax.set_title(f'PID {pid} (n={len(x)})', fontsize=10,
                     color=pid_colors[idx % len(pid_colors)])
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)

    for idx in range(n_pids, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.0)
    plt.tight_layout()
    return fig


# =========================================================
# FOOTWORK ANALYSIS – multi-camera (mocap grid)
# =========================================================

SKELETON_PAIRS = [
    (1, 0), (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (10, 11),
    (8, 12), (12, 13), (13, 14),
    (0, 15), (0, 16), (15, 17), (16, 18),
    (11, 22), (11, 23), (11, 24),
    (14, 19), (14, 20), (14, 21),
]

FOOT_JOINT_INDICES = [19, 20, 21, 22, 23, 24]
FOOT_JOINT_NAMES = [
    'L Big Toe', 'L Pinky', 'L Heel',
    'R Big Toe', 'R Pinky', 'R Heel',
]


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


def _get_foot_contact_info(joints, contact_threshold, global_min_z=None):
    """Get foot joint positions, contact mask, and adjusted z-heights."""
    foot_joints = joints[FOOT_JOINT_INDICES]
    foot_z = foot_joints[:, 2].copy()
    if global_min_z is not None:
        foot_z = foot_z - global_min_z
    contact_mask = foot_z < contact_threshold
    return foot_joints, contact_mask, foot_z


def _draw_foot_zoom_panel(ax, joints, contact_mask, foot_z, com_xy, label,
                          contact_threshold):
    """Draw zoomed foot contact view on a 2D axis."""
    from matplotlib.lines import Line2D
    from scipy.spatial import ConvexHull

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


def _draw_stability_panel(ax, stability_dict, current_frame, person_idx, label):
    """Draw stability metric history up to current frame."""
    frame_array = stability_dict['frame_idx']
    valid_idx = frame_array <= current_frame
    frames_hist = frame_array[valid_idx]

    if person_idx < stability_dict['stability_per_frame'].shape[1]:
        stab_hist = stability_dict['stability_per_frame'][valid_idx, person_idx]
    else:
        stab_hist = np.full(len(frames_hist), np.nan)

    ax.plot(frames_hist, stab_hist, color='darkorange', alpha=0.7, linewidth=1.2)
    if len(stab_hist) > 0 and not np.all(np.isnan(stab_hist)):
        ax.scatter([current_frame], [stab_hist[-1]], color='red', s=40, marker='*', zorder=5)

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.6)
    ax.set_title(f'{label} Stability', fontsize=9)
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Dist to Hull (m)', fontsize=8)
    ax.grid(True, alpha=0.3)


def _draw_skating_panel(ax, skating_dict, current_frame, person_idx, label):
    """Draw foot skating metric history up to current frame."""
    frame_array = skating_dict['frame_idx']
    valid_idx = frame_array <= current_frame
    frames_hist = frame_array[valid_idx]

    if person_idx < skating_dict['skating_per_frame'].shape[1]:
        skate_hist = skating_dict['skating_per_frame'][valid_idx, person_idx]
    else:
        skate_hist = np.full(len(frames_hist), np.nan)

    ax.plot(frames_hist, skate_hist, color='steelblue', alpha=0.7, linewidth=1.2)
    if len(skate_hist) > 0 and not np.all(np.isnan(skate_hist)):
        ax.scatter([current_frame], [skate_hist[-1]], color='red', s=40, marker='*', zorder=5)

    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.6)
    ax.set_title(f'{label} Foot Skating', fontsize=9)
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Skating Score', fontsize=8)
    ax.grid(True, alpha=0.3)


def visualize_footwork_analysis_mocap_multi(
    final_world4ds, world4d_fused,
    frame_indices,
    stability_per_cam, skating_per_cam,
    stability_fused, skating_fused,
    cam_names,
    contact_threshold=0.05,
    output_dir=None,
    fps=60,
    title="Footwork Analysis",
):
    """
    Multi-camera footwork analysis visualization for mocap grid.

    Generates per-frame visualizations with:
      Page A: Row 0 = 3D grid view (centered on person) + N camera labels
              Row 1 = Foot contact panels for each camera + fused
      Page B: Row 0 = Z-height history (one column per camera + fused)
              Row 1 = Stability history
              Row 2 = Skating history

    Args:
        final_world4ds: list of N world4d dicts (one per camera)
        world4d_fused: fused world4d dict
        frame_indices: list of frame indices to render
        stability_per_cam: list of N stability dicts (or None per camera)
        skating_per_cam: list of N skating dicts (or None per camera)
        stability_fused: stability dict for fused world4d
        skating_fused: skating dict for fused world4d
        cam_names: list of N camera name strings
        contact_threshold: z-height threshold for foot contact
        output_dir: if provided, saves PNGs for video generation
        fps: video framerate
        title: suptitle prefix

    Returns:
        list of (title, fig) tuples for PDF inclusion
    """
    import subprocess
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from matplotlib.lines import Line2D

    N = len(final_world4ds)
    n_cols = N + 1  # N cameras + fused
    viz = MocapGridVisualizer()

    # Compute global min z per source
    global_min_z = []
    for i in range(N):
        if stability_per_cam[i] is not None:
            global_min_z.append(stability_per_cam[i].get('global_min_z', 0.0))
        else:
            global_min_z.append(0.0)
    global_min_z_fused = stability_fused.get('global_min_z', 0.0)

    frames_dir = None
    if output_dir is not None:
        frames_dir = os.path.join(output_dir, "footwork_frames")
        os.makedirs(frames_dir, exist_ok=True)

    sample_indices = sorted(set([0, len(frame_indices) // 2, len(frame_indices) - 1]))
    pdf_figures = []

    cam_colors = MULTI_CAM_COLORS[:N]
    fused_color = '#00CC00'  # green

    for render_idx, frame_idx in enumerate(frame_indices):
        if render_idx % 50 == 0:
            print(f"  Footwork frame {render_idx}/{len(frame_indices)}...")

        frame_fused = world4d_fused.get(frame_idx, {})

        # Get joints for each camera and fused
        joints_per_cam = []
        for i in range(N):
            joints_per_cam.append(_get_joints_from_world4d(final_world4ds[i], frame_idx, 0))

        joints_fused = _get_joints_from_world4d(world4d_fused, frame_idx, 0)
        if joints_fused is None:
            continue

        timestamp = frame_fused.get('global_timestamp', 0) / 1000.0
        suptitle_text = f'{title} | Frame {frame_idx} | t={timestamp:.2f}s'

        # ===== PAGE A: 3D grid + foot contact =====
        fig_a = plt.figure(figsize=(6 * n_cols, 12))
        gs_a = GridSpec(2, n_cols, figure=fig_a, hspace=0.3, wspace=0.3)

        # Row 0, Col 0: 3D Grid view (centered on person)
        ax_court = fig_a.add_subplot(gs_a[0, 0], projection='3d')
        gf, wl = viz._create_ground_frame_data(), viz._create_white_lines_data()
        gf.set_alpha(0.1)
        wl.set_alpha(0.8)
        ax_court.add_collection3d(gf)
        ax_court.add_collection3d(wl)

        all_j_data = []
        for i, (j_cam, col) in enumerate(zip(joints_per_cam, cam_colors)):
            if j_cam is None:
                continue
            all_j_data.append((j_cam, col, cam_names[i]))

        all_j_data.append((joints_fused, fused_color, 'Fused'))

        for j_data, col, label in all_j_data:
            ax_court.scatter(j_data[:, 0], j_data[:, 1], j_data[:, 2],
                             c=col, s=25, depthshade=False, zorder=100)
            lines = [[j_data[i], j_data[j]] for i, j in SKELETON_PAIRS
                     if i < len(j_data) and j < len(j_data)]
            ax_court.add_collection3d(Line3DCollection(lines, colors=col, linewidth=2, zorder=90))

        cx, cy, cz = joints_fused[8]
        ax_court.set_xlim(cx - 1.5, cx + 1.5)
        ax_court.set_ylim(cy - 1.5, cy + 1.5)
        ax_court.set_zlim(cz - 1.5, cz + 1.5)

        legend_elements = [
            Line2D([0], [0], color=col, lw=2, marker='o', markersize=5, label=f'{name}')
            for col, name in zip(cam_colors, cam_names)
        ] + [Line2D([0], [0], color=fused_color, lw=2, marker='o', markersize=5, label='Fused')]
        ax_court.legend(handles=legend_elements, loc='upper left', fontsize=7, framealpha=0.8)
        ax_court.set_axis_off()
        ax_court.view_init(elev=20, azim=-60)
        ax_court.set_title('3D Alignment', fontsize=10, weight='bold')

        # Row 0, remaining cols: placeholder labels for cameras
        for col_idx in range(1, n_cols):
            ax_label = fig_a.add_subplot(gs_a[0, col_idx])
            if col_idx <= N:
                cam_i = col_idx - 1
                label = cam_names[cam_i]
                n_frames = len(final_world4ds[cam_i]) if final_world4ds[cam_i] else 0
                ax_label.text(0.5, 0.5, f'{label}\n{n_frames} frames',
                              ha='center', va='center', fontsize=12, weight='bold',
                              transform=ax_label.transAxes)
            ax_label.set_xticks([])
            ax_label.set_yticks([])

        # Row 1: Foot contact panels (N cameras + fused)
        sources = [(joints_per_cam[i], global_min_z[i], cam_names[i]) for i in range(N)]
        sources.append((joints_fused, global_min_z_fused, 'Fused'))

        for col_idx, (joints, gmin_z, label) in enumerate(sources):
            ax_foot = fig_a.add_subplot(gs_a[1, col_idx])
            if joints is not None:
                foot_j, c_mask, f_z = _get_foot_contact_info(joints, contact_threshold, gmin_z)
                com_xy = joints[8, :2]
                _draw_foot_zoom_panel(ax_foot, joints, c_mask, f_z, com_xy, label, contact_threshold)
            else:
                ax_foot.text(0.5, 0.5, f'{label}\nNo data', ha='center', va='center',
                             transform=ax_foot.transAxes, fontsize=10)
                ax_foot.set_title(f'{label} Foot Contact', fontsize=9)

        fig_a.suptitle(f'{suptitle_text} (3D & Contact)', fontsize=13, fontweight='bold')

        # ===== PAGE B: Metric histories (3 rows x n_cols) =====
        fig_b = plt.figure(figsize=(6 * n_cols, 14))
        gs_b = GridSpec(3, n_cols, figure=fig_b, hspace=0.35, wspace=0.3)

        # Row 0: Z-height history
        w4d_sources = [(final_world4ds[i], global_min_z[i], cam_names[i]) for i in range(N)]
        w4d_sources.append((world4d_fused, global_min_z_fused, 'Fused'))

        for col_idx, (w4d, gmin_z, label) in enumerate(w4d_sources):
            ax_zh = fig_b.add_subplot(gs_b[0, col_idx])
            if w4d is not None and len(w4d) > 0:
                _draw_z_height_panel(ax_zh, w4d, frame_idx, 0, gmin_z, label)
            else:
                ax_zh.set_title(f'{label} Z-Height (no data)', fontsize=9)

        # Row 1: Stability history
        stab_sources = [(stability_per_cam[i], cam_names[i]) for i in range(N)]
        stab_sources.append((stability_fused, 'Fused'))

        for col_idx, (stab, label) in enumerate(stab_sources):
            ax_st = fig_b.add_subplot(gs_b[1, col_idx])
            if stab is not None:
                _draw_stability_panel(ax_st, stab, frame_idx, 0, label)
            else:
                ax_st.set_title(f'{label} Stability (no data)', fontsize=9)

        # Row 2: Skating history
        skate_sources = [(skating_per_cam[i], cam_names[i]) for i in range(N)]
        skate_sources.append((skating_fused, 'Fused'))

        for col_idx, (skate, label) in enumerate(skate_sources):
            ax_sk = fig_b.add_subplot(gs_b[2, col_idx])
            if skate is not None:
                _draw_skating_panel(ax_sk, skate, frame_idx, 0, label)
            else:
                ax_sk.set_title(f'{label} Skating (no data)', fontsize=9)

        fig_b.suptitle(f'{suptitle_text} (Metrics)', fontsize=13, fontweight='bold')

        # Save PNGs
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

        # Keep sample frames for PDF
        if render_idx in sample_indices:
            pdf_figures.append((f"Footwork 3D & Contact - Frame {frame_idx}", fig_a))
            pdf_figures.append((f"Footwork Metrics - Frame {frame_idx}", fig_b))
        else:
            plt.close(fig_a)
            plt.close(fig_b)

    # Generate video from saved PNGs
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
            print(f"    FFmpeg error: {result.stderr[:200]}")
        else:
            print(f"    Saved: {video_path}")

    return pdf_figures

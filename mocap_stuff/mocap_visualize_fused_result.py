"""
Visualize a world4d_fused.pkl result on the mocap grid.

Usage (single-camera world4d):
    python mocap_visualize_fused_result.py \
        --world4d_path /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_28_000_court1_X_4_16_50_31_440/world_fuse.pkl \
        --output_dir ../prompthmr/temp_frames/feb_16/mocap_results_vis/02_13_2026_16_46_28_000_court1_X_4_16_50_31_440 \
        --max_num_frames 500

Usage (multi-camera fused world4d):
    python mocap_visualize_fused_result.py \
        --world4d_path .../world4d_fused.pkl \
        --output_dir .../fused_vis \
        --fused_pose \
        --max_num_frames 500
"""

import argparse
import joblib
import numpy as np
import os
import subprocess
from tqdm import tqdm

from mocap_stuff.mocap_grid_visualizer import MocapGridVisualizer


def extract_joints_from_frame(frame):
    """Extract joints from a frame as a list of numpy arrays."""
    if 'joints_world' not in frame:
        return []

    joints_tensor = frame['joints_world']

    if hasattr(joints_tensor, 'numpy'):
        joints_tensor = joints_tensor.numpy()

    if joints_tensor.ndim == 3:
        return [joints_tensor[i] for i in range(joints_tensor.shape[0])]
    elif joints_tensor.ndim == 2:
        return [joints_tensor]
    else:
        return []


def extract_pids_from_frame(frame):
    """Extract PIDs from a frame as a list."""
    if 'track_id' not in frame:
        return None

    track_ids = frame['track_id']

    if hasattr(track_ids, 'numpy'):
        track_ids = track_ids.numpy()

    return track_ids.tolist() if hasattr(track_ids, 'tolist') else list(track_ids)


def extract_camera_from_frame(frame):
    """Extract camera R and T from frame (camera-to-world)."""
    if 'camera' not in frame:
        return None, None

    cam = frame['camera']
    if hasattr(cam, 'numpy'):
        cam = cam.numpy()

    R = cam[:3, :3]
    T = cam[:3, 3]

    return R, T


def extract_cameras_from_fused_frame(frame):
    """Extract per-camera R, T, labels, and per-camera joints from a fused frame's camera_data.

    Returns:
        rotations: list of R matrices (3x3) per unique camera
        translations: list of T vectors (3,) per unique camera
        camera_labels: list of str labels per unique camera
        camera_joints: list of list-of-joints per unique camera
    """
    camera_data = frame.get('camera_data', [])
    if not camera_data:
        return [], [], [], []

    # Collect per camera_idx
    cam_info = {}  # camera_idx -> {'R': ..., 'T': ..., 'joints': [...]}
    for person_cam_data in camera_data:
        for cam_obs in person_cam_data:
            ci = cam_obs['camera_idx']
            if ci not in cam_info:
                cam_mat = cam_obs.get('camera', np.eye(4))
                if hasattr(cam_mat, 'numpy'):
                    cam_mat = cam_mat.numpy()
                cam_info[ci] = {
                    'R': cam_mat[:3, :3],
                    'T': cam_mat[:3, 3],
                    'joints': [],
                }
            joints = cam_obs['joints_world']
            if hasattr(joints, 'numpy'):
                joints = joints.numpy()
            cam_info[ci]['joints'].append(joints)

    # Sort by camera index for consistent ordering
    sorted_indices = sorted(cam_info.keys())
    rotations = [cam_info[ci]['R'] for ci in sorted_indices]
    translations = [cam_info[ci]['T'] for ci in sorted_indices]
    camera_labels = [f'Cam {ci}' for ci in sorted_indices]
    camera_joints = [cam_info[ci]['joints'] for ci in sorted_indices]

    return rotations, translations, camera_labels, camera_joints


def crop_world4d(world4d, max_num_frames):
    """Crop world4d to only include the first max_num_frames frames."""
    if max_num_frames is None or max_num_frames <= 0:
        return world4d

    frame_indices = sorted(world4d.keys())[:max_num_frames]
    return {idx: world4d[idx] for idx in frame_indices}


def visualize_world4d(world4d_path, output_dir, max_num_frames=None, fps=30,
                      generate_video=True, figsize=(10, 8), dpi=100,
                      fused_pose=False):
    """
    Visualize a world4d_fused.pkl file on the mocap grid.

    Args:
        world4d_path: Path to world4d_fused.pkl file
        output_dir: Directory to save output frames and video
        max_num_frames: Maximum number of frames to render (None for all)
        fps: Frames per second for output video
        generate_video: Whether to generate video from frames
        figsize: Figure size tuple
        dpi: DPI for output images
        fused_pose: If True, parse as multi-camera fused world4d (with camera_data)
    """
    world4d = joblib.load(world4d_path)
    print(f"  Loaded {len(world4d)} frames")

    world4d = crop_world4d(world4d, max_num_frames)

    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    viz = MocapGridVisualizer()

    frame_indices = sorted(world4d.keys())

    print(f"Rendering {len(frame_indices)} frames...")

    for render_idx, frame_idx in enumerate(tqdm(frame_indices, desc="Rendering")):
        frame = world4d[frame_idx]

        joints_list = extract_joints_from_frame(frame)
        pids = extract_pids_from_frame(frame)

        title = f"Frame {frame_idx}"
        if 'global_timestamp' in frame:
            ts = frame['global_timestamp']
            global_sec = ts / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title += f" | {hours:02d}:{minutes:02d}:{seconds:06.3f}"

        if fused_pose:
            rotations, translations, camera_labels, camera_joints = \
                extract_cameras_from_fused_frame(frame)

            viz.visualize_n_cameras_with_global_pose(
                list_of_camera_joints=camera_joints,
                list_of_person_joints_fused=joints_list,
                frame_idx=render_idx,
                rotations=rotations,
                translations=translations,
                camera_labels=camera_labels,
                title=title,
                output_dir=frames_dir,
                figsize=figsize,
                dpi=dpi,
                is_c2w=True,
            )
        else:
            R, T = extract_camera_from_frame(frame)

            viz.visualize_camera_with_keypoints(
                list_of_person_joints=joints_list,
                frame_idx=render_idx,
                R=R, T=T,
                title=title,
                output_dir=frames_dir,
                figsize=figsize,
                dpi=dpi,
                is_c2w=True,
                pids=pids,
            )

    print(f"Frames saved to: {frames_dir}")

    if generate_video and len(frame_indices) > 0:
        video_path = os.path.join(output_dir, "world4d_visualization.mp4")
        print(f"Generating video: {video_path}")

        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr}")
        else:
            print(f"Video saved to: {video_path}")

    return frames_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize world4d_fused.pkl on the mocap grid"
    )
    parser.add_argument(
        "--world4d_path",
        type=str,
        required=True,
        help="Path to world4d_fused.pkl file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="mocap_visualization",
        help="Output directory for frames and video",
    )
    parser.add_argument(
        "--max_num_frames",
        type=int,
        default=None,
        help="Maximum number of frames to render (default: all)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for output video",
    )
    parser.add_argument(
        "--fused_pose",
        action="store_true",
        help="Parse as multi-camera fused world4d (with camera_data). "
             "Shows all camera frustums and per-camera poses alongside the fused pose.",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="Skip video generation",
    )
    parser.add_argument(
        "--figsize_width",
        type=float,
        default=10,
        help="Figure width in inches",
    )
    parser.add_argument(
        "--figsize_height",
        type=float,
        default=8,
        help="Figure height in inches",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="DPI for output images",
    )

    args = parser.parse_args()

    visualize_world4d(
        world4d_path=args.world4d_path,
        output_dir=args.output_dir,
        max_num_frames=args.max_num_frames,
        fps=args.fps,
        generate_video=not args.no_video,
        figsize=(args.figsize_width, args.figsize_height),
        dpi=args.dpi,
        fused_pose=args.fused_pose,
    )

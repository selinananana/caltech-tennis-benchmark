"""
Simple visualization script for world4d_fused.pkl files.

Usage:
    python visualization_scripts/visualize_world4d.py \
        --world4d_path /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/world_fuse.pkl \
        --output_dir temp_frames/feb_28/vis_test2 \
        --max_num_frames 250

    python visualization_scripts/visualize_world4d.py \
        --world4d_path temp_frames/jan_19/multicam_fusion/09_18_2025_16_15_court5/09_18_2025_17_25_43_000_court5_NE_01_17_27_11_168__09_18_2025_17_25_35_000_court5_NW_01_17_26_16_546/w1_aligned.pkl \
        --output_dir temp_frames/jan_28/world4d_visualzation/09_18_2025_16_15_court5/09_18_2025_17_25_43_000_court5_NE_01_17_27_11_168_fused \
        --max_num_frames 500
"""

import argparse
import joblib
import numpy as np
import os
import subprocess
from tqdm import tqdm
import sys
import pdb

from utils.world4d_utils import pid_smoothing, fill_empty_frames
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer


def extract_joints_from_frame(frame):
    """Extract joints from a frame as a list of numpy arrays."""
    if 'joints_world' not in frame:
        return []

    joints_tensor = frame['joints_world']

    # Handle both torch tensors and numpy arrays
    if hasattr(joints_tensor, 'numpy'):
        joints_tensor = joints_tensor.numpy()

    # joints_tensor has shape (num_people, num_joints, 3)
    if joints_tensor.ndim == 3:
        return [joints_tensor[i] for i in range(joints_tensor.shape[0])]
    elif joints_tensor.ndim == 2:
        # Single person case
        return [joints_tensor]
    else:
        return []


def extract_pids_from_frame(frame):
    """Extract PIDs from a frame as a list."""
    if 'track_id' not in frame:
        return None

    track_ids = frame['track_id']

    # Handle both torch tensors and numpy arrays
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

    R = cam[:3, :3]  # Camera-to-world rotation
    T = cam[:3, 3]   # Camera center in world coordinates

    return R, T


def crop_world4d(world4d, max_num_frames):
    """
    Crop world4d to only include the first max_num_frames frames.

    Args:
        world4d: World4d dictionary
        max_num_frames: Maximum number of frames to keep

    Returns:
        Cropped world4d dictionary
    """
    if max_num_frames is None or max_num_frames <= 0:
        return world4d

    frame_indices = sorted(world4d.keys())[:max_num_frames]
    return {idx: world4d[idx] for idx in frame_indices}


def visualize_world4d(world4d_path, output_dir, max_num_frames=None, fps=30,
                      generate_video=True, figsize=(10, 8), dpi=100,
                      frame_subsample=1):
    """
    Visualize a world4d_fused.pkl file on a tennis court.

    Args:
        world4d_path: Path to world4d_fused.pkl file
        output_dir: Directory to save output frames and video
        max_num_frames: Maximum number of frames to render (None for all)
        fps: Frames per second for output video
        generate_video: Whether to generate video from frames
        figsize: Figure size tuple
        dpi: DPI for output images
    """
    # Load data
    world4d = joblib.load(world4d_path)
    # pdb.set_trace()
    print(f"  Loaded {len(world4d)} frames")

    # Crop to max_num_frames if specified
    world4d = crop_world4d(world4d, max_num_frames)

    # Fill empty frames (stride-2 gaps) for smooth visualization
    world4d = fill_empty_frames(world4d)

    # Create output directory
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # Initialize visualizer
    viz = FastTennisVisualizer()

    # Get sorted frame indices
    frame_indices = sorted(world4d.keys())
    if frame_subsample > 1:
        frame_indices = frame_indices[::frame_subsample]

    print(f"Rendering {len(frame_indices)} frames...")

    # Render each frame
    for render_idx, frame_idx in enumerate(tqdm(frame_indices, desc="Rendering")):
        frame = world4d[frame_idx]

        # Extract joints and PIDs
        joints_list = extract_joints_from_frame(frame)
        pids = extract_pids_from_frame(frame)

        # Extract camera parameters
        R, T = extract_camera_from_frame(frame)

        # Build title with timestamp if available
        title = f"Frame {frame_idx}"
        if 'global_timestamp' in frame:
            ts = frame['global_timestamp']
            global_sec = ts / 1000.0
            hours = int(global_sec // 3600)
            minutes = int((global_sec % 3600) // 60)
            seconds = global_sec % 60
            title += f" | {hours:02d}:{minutes:02d}:{seconds:06.3f}"


        # Visualize
        viz.visualize_camera_with_keypoints(
            list_of_person_joints=joints_list,
            frame_idx=render_idx,  # Use sequential index for ffmpeg
            R=R, T=T,
            title=title,
            output_dir=frames_dir,
            figsize=figsize,
            dpi=dpi,
            is_c2w=True,  # Camera parameters are camera-to-world
            pids=pids  # Pass PIDs for consistent labeling/coloring
        )

    print(f"Frames saved to: {frames_dir}")

    # Generate video
    if generate_video and len(frame_indices) > 0:
        video_path = os.path.join(output_dir, "world4d_visualization.mp4")
        print(f"Generating video: {video_path}")

        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(fps / max(frame_subsample, 1)),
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
        description="Visualize world4d_fused.pkl on a tennis court"
    )
    parser.add_argument(
        "--world4d_path",
        type=str,
        required=True,
        help="Path to world4d_fused.pkl file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="world4d_visualization",
        help="Output directory for frames and video"
    )
    parser.add_argument(
        "--max_num_frames",
        type=int,
        default=None,
        help="Maximum number of frames to render (default: all)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for output video"
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="Skip video generation"
    )
    parser.add_argument(
        "--figsize_width",
        type=float,
        default=10,
        help="Figure width in inches"
    )
    parser.add_argument(
        "--figsize_height",
        type=float,
        default=8,
        help="Figure height in inches"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="DPI for output images"
    )
    parser.add_argument(
        "--frame_subsample",
        type=int,
        default=1,
        help="Render every Nth frame (default: 1 = all frames)"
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
        frame_subsample=args.frame_subsample,
    )

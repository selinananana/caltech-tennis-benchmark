"""
Zoomed-in pose visualization for world4d_fused.pkl files.

Shows each person's skeleton centered and laid out horizontally, without court
boundaries. Axis scale is fixed across all frames (computed in a first pass over
the data) so poses don't appear to jump in size.

Usage:
    python visualization_scripts/visualize_world4d_zoomed.py \
        --world4d_path /path/to/world4d_fused.pkl \
        --output_dir output_zoomed/ \
        --max_num_frames 500
"""

import argparse
import joblib
import numpy as np
import os
import subprocess
import sys
from pathlib import Path
from tqdm import tqdm

prompthmr_dir = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, prompthmr_dir)

from utils.world4d_utils import pid_smoothing, fill_empty_frames
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer


def extract_joints_from_frame(frame):
    joints_tensor = frame.get('joints_world')
    if joints_tensor is None:
        return []
    if hasattr(joints_tensor, 'numpy'):
        joints_tensor = joints_tensor.numpy()
    if joints_tensor.ndim == 3:
        return [joints_tensor[i] for i in range(joints_tensor.shape[0])]
    elif joints_tensor.ndim == 2:
        return [joints_tensor]
    return []


def extract_pids_from_frame(frame):
    track_ids = frame.get('track_id')
    if track_ids is None:
        return None
    if hasattr(track_ids, 'numpy'):
        track_ids = track_ids.numpy()
    return track_ids.tolist() if hasattr(track_ids, 'tolist') else list(track_ids)


def crop_world4d(world4d, max_num_frames):
    if max_num_frames is None or max_num_frames <= 0:
        return world4d
    frame_indices = sorted(world4d.keys())[:max_num_frames]
    return {idx: world4d[idx] for idx in frame_indices}


def compute_axis_half_range(world4d, padding=0.3):
    """First pass: find the maximum joint deviation from centroid across all frames."""
    max_extent = 0.0
    for frame in world4d.values():
        joints_list = extract_joints_from_frame(frame)
        for joints in joints_list:
            if joints.size == 0:
                continue
            centroid = joints.mean(axis=0)
            extent = np.linalg.norm(joints - centroid, axis=1).max()
            max_extent = max(max_extent, float(extent))
    return max(max_extent + padding, 0.8)  # at least 0.8m


def visualize_world4d_zoomed(world4d_path, output_dir, max_num_frames=None, fps=30,
                              generate_video=True, dpi=100, person_spacing=1.0,
                              frame_subsample=1):
    """
    Visualize zoomed-in poses from a world4d_fused.pkl file.

    Args:
        world4d_path: Path to world4d_fused.pkl file
        output_dir: Directory to save output frames and video
        max_num_frames: Maximum number of frames to render (None for all)
        fps: Frames per second for output video
        generate_video: Whether to generate video from frames
        dpi: DPI for output images
        person_spacing: Horizontal spacing between persons (meters)
    """
    world4d = joblib.load(world4d_path)
    print(f"  Loaded {len(world4d)} frames")

    world4d = crop_world4d(world4d, max_num_frames)
    world4d = fill_empty_frames(world4d)

    frames_dir = os.path.join(output_dir, "frames_zoomed")
    os.makedirs(frames_dir, exist_ok=True)

    print("Computing axis scale from all frames...")
    axis_half_range = compute_axis_half_range(world4d)
    print(f"  axis_half_range = {axis_half_range:.3f} m")

    viz = FastTennisVisualizer()
    frame_indices = sorted(world4d.keys())
    if frame_subsample > 1:
        frame_indices = frame_indices[::frame_subsample]

    print(f"Rendering {len(frame_indices)} zoomed frames...")
    for render_idx, frame_idx in enumerate(tqdm(frame_indices, desc="Zoomed")):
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

        viz.visualize_pose_zoomed(
            list_of_person_joints=joints_list,
            frame_idx=render_idx,
            pids=pids,
            title=title,
            output_dir=frames_dir,
            dpi=dpi,
            axis_half_range=axis_half_range,
            person_spacing=person_spacing,
        )

    print(f"Zoomed frames saved to: {frames_dir}")

    if generate_video and len(frame_indices) > 0:
        video_path = os.path.join(output_dir, "world4d_zoomed.mp4")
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
        description="Zoomed pose visualization from world4d_fused.pkl"
    )
    parser.add_argument("--world4d_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output_world4d_zoomed")
    parser.add_argument("--max_num_frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--person_spacing", type=float, default=1.0,
                        help="Horizontal spacing between persons in meters")
    parser.add_argument("--no_video", action="store_true",
                        help="Skip video generation, save frames only")
    parser.add_argument("--frame_subsample", type=int, default=1,
                        help="Render every Nth frame (default: 1 = all frames)")
    args = parser.parse_args()

    print(f"Visualizing zoomed poses from: {args.world4d_path}")
    visualize_world4d_zoomed(
        world4d_path=args.world4d_path,
        output_dir=args.output_dir,
        max_num_frames=args.max_num_frames,
        fps=args.fps,
        generate_video=not args.no_video,
        dpi=args.dpi,
        person_spacing=args.person_spacing,
        frame_subsample=args.frame_subsample,
    )
    print("Done.")

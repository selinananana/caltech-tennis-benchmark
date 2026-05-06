"""
Project fused world4d poses onto an RGB video and save as .mp4

Usage:
    python visualize_joints_projected_on_rgb.py \
        --world4d_path /path/to/fused_world4d.pkl \
        --video_path /path/to/video.mp4 \
        --output_path /path/to/output.mp4 \
        --max_num_frames 500 \
        --frame_subsample 1 \
        --camera_idx 1

    python visualization_scripts/visualize_joints_projected_on_rgb.py \
        --world4d_path /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/09_18_2025_16_15_court5/09_18_2025_16_32_04_000_court5_N_01_16_34_02_273/world_fuse.pkl \
        --video_path /Volumes/ilona_seagate/tennis_dataset/full_dataset/09_18_2025_16_15_court5/09_18_2025_16_32_04_000_court5_N_01_16_34_02_273.MOV  \
        --output_path temp_frames/feb_17/rgb_projection/09_18_2025_16_15_court5/09_18_2025_16_32_04_000_court5_N_01_16_34_02_273.mp4 \
        --max_num_frames 1000 \
        --frame_subsample 1 \
        --camera_idx 1
"""

import argparse
import numpy as np
import cv2
import os
import joblib
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer



def get_camera_and_intrinsics(frame_data, camera_idx):
    """Extract camera c2w matrix and intrinsics K from a frame dict.

    Handles both single-camera world4d (keys: 'camera', 'K') and
    multi-camera fused world4d (keys: 'camera_1'/'camera_2', 'K_1'/'K_2').

    Args:
        frame_data: dict for one frame from world4d
        camera_idx: which camera to use (1 or 2) for multi-camera fused data

    Returns:
        R_c2w (3x3), T_c2w (3,), K (3x3), K_calib (3x3 or None) or (None, None, None, None)
    """
    # Try single-camera keys first
    if 'K' in frame_data and frame_data['K'] is not None:
        camera = frame_data['camera']
        K = np.array(frame_data['K'], dtype=float)
        K_calib = np.array(frame_data['K_calib'], dtype=float) if 'K_calib' in frame_data and frame_data['K_calib'] is not None else None
        R_c2w = camera[:3, :3]
        T_c2w = camera[:3, 3]
        return R_c2w, T_c2w, K, K_calib

    # Multi-camera fused keys
    k_key = f'K_{camera_idx}'
    cam_key = f'camera_{camera_idx}'
    if k_key in frame_data and frame_data[k_key] is not None:
        K = np.array(frame_data[k_key], dtype=float)
        camera = frame_data[cam_key]
        R_c2w = camera[:3, :3]
        T_c2w = camera[:3, 3]
        # Multi-camera doesn't have K_calib split yet
        k_calib_key = f'K_calib_{camera_idx}'
        K_calib = np.array(frame_data[k_calib_key], dtype=float) if k_calib_key in frame_data and frame_data[k_calib_key] is not None else None
        return R_c2w, T_c2w, K, K_calib

    return None, None, None, None


def get_og_rgb_frame(frame_data, camera_idx):
    """Get the original RGB frame index for the given camera."""
    # Single-camera
    if 'og_rgb_frame' in frame_data and frame_data['og_rgb_frame'] is not None:
        return frame_data['og_rgb_frame']
    # Multi-camera
    key = f'og_rgb_frame_{camera_idx}'
    if key in frame_data and frame_data[key] is not None:
        return frame_data[key]
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Project fused world4d poses onto RGB video')
    parser.add_argument('--world4d_path', type=str, required=True,
                        help='Path to fused world4d .pkl file')
    parser.add_argument('--video_path', type=str, required=True,
                        help='Path to input RGB video')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Path to output .mp4 (default: <video>_poses.mp4)')
    parser.add_argument('--max_num_frames', type=int, default=None,
                        help='Maximum number of frames to process')
    parser.add_argument('--frame_subsample', type=int, default=1,
                        help='Process every Nth frame (default: 1 = all frames)')
    parser.add_argument('--camera_idx', type=int, default=1,
                        help='Camera index for multi-camera fused data (1 or 2, default: 1)')
    parser.add_argument('--alpha', type=float, default=0.6,
                        help='Skeleton overlay transparency (0-1, default: 0.6)')
    parser.add_argument('--point_size', type=int, default=6,
                        help='Joint marker size in pixels (default: 6)')
    parser.add_argument('--line_width', type=int, default=2,
                        help='Skeleton line width in pixels (default: 2)')
    parser.add_argument('--fps', type=float, default=None,
                        help='Output video FPS (default: match input video)')
    args = parser.parse_args()

    # Default output path
    if args.output_path is None:
        base, ext = os.path.splitext(args.video_path)
        args.output_path = f"{base}_poses.mp4"

    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)

    # Load data
    print(f"Loading world4d from {args.world4d_path}")
    world4d = joblib.load(args.world4d_path)
    print(f"  {len(world4d)} frames in world4d")

    # Open video
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    input_fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_fps = args.fps if args.fps is not None else input_fps
    print(f"Input video: {W}x{H}, {total_video_frames} frames, {input_fps:.2f} fps")

    # Build mapping: video_frame_idx -> world4d_frame_idx
    # Sort world4d keys and build the og_rgb_frame lookup
    sorted_w4d_keys = sorted(world4d.keys())
    video_frame_to_w4d = {}
    for w4d_idx in sorted_w4d_keys:
        og_frame = get_og_rgb_frame(world4d[w4d_idx], args.camera_idx)
        if og_frame is not None:
            video_frame_to_w4d[int(og_frame)] = w4d_idx

    if video_frame_to_w4d:
        print(f"  Mapped {len(video_frame_to_w4d)} world4d frames to video frames "
              f"(range: {min(video_frame_to_w4d.keys())}-{max(video_frame_to_w4d.keys())})")
    else:
        # Fallback: assume world4d keys are video frame indices directly
        print("  No og_rgb_frame mapping found; using world4d keys as video frame indices")
        for w4d_idx in sorted_w4d_keys:
            video_frame_to_w4d[int(w4d_idx)] = w4d_idx

    # Determine which video frames to process
    video_frames_with_data = sorted(video_frame_to_w4d.keys())
    if not video_frames_with_data:
        print("No frames to process.")
        return

    # Apply subsampling
    if args.frame_subsample > 1:
        video_frames_with_data = video_frames_with_data[::args.frame_subsample]

    # Apply max_num_frames
    if args.max_num_frames is not None:
        video_frames_with_data = video_frames_with_data[:args.max_num_frames]

    print(f"Processing {len(video_frames_with_data)} frames "
          f"(subsample={args.frame_subsample}, max={args.max_num_frames})")

    # Verify we can get camera intrinsics from the first available frame
    first_w4d_idx = video_frame_to_w4d[video_frames_with_data[0]]
    R_c2w, T_c2w, K, K_calib = get_camera_and_intrinsics(world4d[first_w4d_idx], args.camera_idx)
    if K is None:
        raise RuntimeError(
            f"No camera intrinsics found in world4d (tried 'K' and 'K_{args.camera_idx}')")
    print(f"  Camera intrinsics K (for pose projection):\n{K}")
    if K_calib is not None:
        print(f"  Camera intrinsics K_calib (for court projection):\n{K_calib}")

    # Per-PID color palette (BGR for OpenCV)
    pid_colors_bgr = [
        (255, 255, 0),    # cyan
        (0, 165, 255),    # orange
        (255, 0, 255),    # magenta
        (0, 255, 0),      # lime
        (203, 192, 255),  # pink
        (0, 255, 255),    # yellow
        (0, 0, 255),      # red
        (255, 0, 0),      # blue
        (0, 128, 0),      # green
        (128, 0, 128),    # purple
        (42, 42, 165),    # brown
        (128, 128, 128),  # gray
    ]

    # Initialize visualizer
    viz = FastTennisVisualizer()

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.output_path, fourcc, output_fps, (W, H))

    frames_written = 0
    for proc_idx, vf_idx in enumerate(video_frames_with_data):
        if proc_idx % 50 == 0:
            print(f"  Frame {proc_idx}/{len(video_frames_with_data)} "
                  f"(video frame {vf_idx})")

        # Seek to the correct video frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, vf_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            print(f"  Warning: could not read video frame {vf_idx}, skipping")
            continue

        # Convert BGR -> RGB for the visualizer
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Get world4d data for this frame
        w4d_idx = video_frame_to_w4d[vf_idx]
        frame_data = world4d[w4d_idx]

        # Get camera params (may vary per frame in theory)
        R_c2w, T_c2w, K, K_calib = get_camera_and_intrinsics(frame_data, args.camera_idx)
        if K is None:
            # No camera data for this frame, write raw frame
            writer.write(frame_bgr)
            frames_written += 1
            continue

        # Get joints and track IDs
        joints_world = frame_data.get('joints_world', None)
        track_ids = frame_data.get('track_id', None)

        if joints_world is None or (hasattr(joints_world, '__len__') and len(joints_world) == 0):
            # No people in this frame
            writer.write(frame_bgr)
            frames_written += 1
            continue

        # Convert to numpy
        if hasattr(joints_world, 'numpy'):
            joints_np = joints_world.numpy().astype(float)
        else:
            joints_np = np.array(joints_world, dtype=float)

        if joints_np.ndim == 2:
            joints_np = joints_np[np.newaxis, :, :]

        # Get PIDs for colors and labels
        if track_ids is not None:
            if hasattr(track_ids, 'numpy'):
                pids = track_ids.numpy().astype(int)
            else:
                pids = np.array(track_ids, dtype=int)
            joint_colors = [pid_colors_bgr[int(pid) % len(pid_colors_bgr)] for pid in pids]
            joint_labels = [f"PID {int(pid)}" for pid in pids]
        else:
            joint_colors = [pid_colors_bgr[i % len(pid_colors_bgr)]
                            for i in range(len(joints_np))]
            joint_labels = [f"Person {i}" for i in range(len(joints_np))]

        # Project poses onto RGB
        annotated_rgb = viz.project_pose_into_rgb(
            rgb_image=frame_rgb,
            joints=joints_np, # N, 25 , 3
            R_c2w=R_c2w,
            T_c2w=T_c2w,
            K=K_calib,
            joint_colors=joint_colors,
            joint_labels=joint_labels,
            draw_skeleton=True,
            point_size=args.point_size,
            line_width=args.line_width,
            alpha=args.alpha,
        )

        # Convert RGB -> BGR for video writer
        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        writer.write(annotated_bgr)
        frames_written += 1

    writer.release()
    cap.release()

    print(f"\nDone! Wrote {frames_written} frames to {args.output_path}")
    print(f"  Output: {W}x{H} @ {output_fps:.2f} fps")


if __name__ == '__main__':
    main()

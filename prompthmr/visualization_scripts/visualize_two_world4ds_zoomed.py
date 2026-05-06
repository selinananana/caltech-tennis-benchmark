"""
Zoomed-in pose visualization for two aligned world4d / results pkl files.

Loads poses from two cameras (transforming each into the shared tennis-court
world frame), merges the per-person joints for every frame, and renders each
person as a centred, side-by-side zoomed skeleton — no court background.

Axis scale is fixed across all frames (computed in a first pass) so poses
don't jump in size between frames.

Usage:
    python visualization_scripts/visualize_two_world4ds_zoomed.py \
      --results_path_1 results/10_16_2025_16_51_court2/cam1/results_fused_crop.pkl \
      --results_path_2 results/10_16_2025_16_51_court2/cam2/results_fused_crop.pkl \
      --camera_pose_recovery_path_1 ../camera_pose_recovery/calibration_results/cam1/frame_first/frame_first_court_annotations_calibration.json \
      --camera_pose_recovery_path_2 ../camera_pose_recovery/calibration_results/cam2/frame_first/frame_first_court_annotations_calibration.json \
      --output_dir temp_frames/zoomed_two_cams \
      --fps 60

    gvhmr:
    python visualization_scripts/visualize_two_world4ds_zoomed.py \
      --results_path_1 /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935/world4d_fused.pkl \
      --results_path_2 /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905/world4d_fused.pkl \
      --camera_pose_recovery_path_1 /mnt/datasets/calibration_results/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935/frame_first/frame_first_court_annotations_calibration.json \
      --camera_pose_recovery_path_2 /mnt/datasets/calibration_results/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905/frame_first/frame_first_court_annotations_calibration.json \
      --output_dir /mnt/datasets/temp_frames/zoomed_two_cams \
      --fps 60

"""

import argparse
import json
import os
import subprocess

import joblib
import numpy as np
import torch
from tqdm import tqdm

from prompthmr.data_config import SMPLX_PATH
from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer

from visualize_in_aligned_world_camera import (
    compute_world1_to_world2_transform,
    create_world4d,
    load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform,
)


def _is_world4d(data):
    keys = list(data.keys())
    return len(keys) > 0 and isinstance(keys[0], (int, np.integer))


def _extract_rwc_twc(data):
    if _is_world4d(data):
        cam_c2w = np.array(data[sorted(data.keys())[0]]['camera'])
        R_c2w = cam_c2w[:3, :3]
        T_c2w = cam_c2w[:3, 3]
        return R_c2w.T, -R_c2w.T @ T_c2w
    return data['camera_world']['Rwc'][0], data['camera_world']['Twc'][0]


def _get_track_ids(data):
    if _is_world4d(data):
        ids = set()
        for frame_data in data.values():
            for tid in frame_data.get('track_id', []):
                ids.add(int(tid))
        return sorted(ids)
    return sorted([int(pid) - 1 for pid in data["people"].keys()])


def compute_axis_half_range(all_joints_per_frame, padding=0.3):
    """First pass over all frames to fix axis scale."""
    max_extent = 0.0
    for joints_list in all_joints_per_frame:
        for joints in joints_list:
            if joints is None or joints.size == 0:
                continue
            centroid = joints.mean(axis=0)
            extent = np.linalg.norm(joints - centroid, axis=1).max()
            max_extent = max(max_extent, float(extent))
    return max(max_extent + padding, 0.8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_path_1", type=str, required=False,
                        default="results/forward_run/forwards2/results.pkl")
    parser.add_argument("--results_path_2", type=str, required=False,
                        default="results/forward_run/forwards1/results.pkl")
    parser.add_argument("--camera_pose_recovery_path_1", type=str, required=False,
                        default="../camera_pose_recovery/calibration_results/forwards_2/forwards_2_court_annotations_calibration.json")
    parser.add_argument("--camera_pose_recovery_path_2", type=str, required=False,
                        default="../camera_pose_recovery/calibration_results/forwards_1/forwards_1_court_annotations_calibration.json")
    parser.add_argument("--video_title", type=str, default="")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max_num_frames", type=int, default=None,
                        help="Cap the number of frames to render (applied after --start/--end)")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--output_dir", type=str, default="temp_frames")
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--person_spacing", type=float, default=1.0,
                        help="Horizontal spacing between persons in meters")
    parser.add_argument("--no_video", action="store_true",
                        help="Skip video generation, save frames only")
    args = parser.parse_args()

    results_1 = joblib.load(args.results_path_1)
    results_2 = joblib.load(args.results_path_2)

    R_phmr_1, T_phmr_1 = _extract_rwc_twc(results_1)
    R_phmr_2, T_phmr_2 = _extract_rwc_twc(results_2)

    calib_1 = json.load(open(args.camera_pose_recovery_path_1))
    calib_2 = json.load(open(args.camera_pose_recovery_path_2))
    R_calib_c2w_1 = np.array(calib_1['R_c2w'])
    T_calib_c2w_1 = np.array(calib_1['t_c2w'])
    R_calib_c2w_2 = np.array(calib_2['R_c2w'])
    T_calib_c2w_2 = np.array(calib_2['t_c2w'])

    world1_to_world2_1 = compute_world1_to_world2_transform(
        R_phmr_1, T_phmr_1, R_calib_c2w_1, T_calib_c2w_1, debug=True)
    world1_to_world2_2 = compute_world1_to_world2_transform(
        R_phmr_2, T_phmr_2, R_calib_c2w_2, T_calib_c2w_2, debug=True)

    world4d_og_1 = results_1 if _is_world4d(results_1) else create_world4d(results_1, first_person=True)
    world4d_og_2 = results_2 if _is_world4d(results_2) else create_world4d(results_2, first_person=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smplx = SMPLX_Layer(SMPLX_PATH).to(device)

    total_frames = min(len(world4d_og_1), len(world4d_og_2))
    START_FRAME = 0 if args.start is None else max(0, args.start)
    END_FRAME = total_frames if args.end is None else min(total_frames, args.end)
    if args.max_num_frames is not None:
        END_FRAME = min(END_FRAME, START_FRAME + args.max_num_frames)

    if not (0 <= START_FRAME < END_FRAME <= total_frames):
        raise ValueError(f"Invalid start/end: start={START_FRAME}, end={END_FRAME}, total={total_frames}")

    print(f"Total available frames: {total_frames}")

    all_track_ids_1 = _get_track_ids(results_1)
    all_track_ids_2 = _get_track_ids(results_2)

    print("Loading joints for both cameras...")
    all_joints_1 = []
    all_joints_2 = []
    for i in tqdm(range(START_FRAME, END_FRAME), desc="Loading joints"):
        body_joints_dict_1 = load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(
            world4d_og_1, smplx, i, world1_to_world2_1)
        all_joints_1.append([body_joints_dict_1.get(tid, np.array([]).reshape(0, 3))
                              for tid in all_track_ids_1])

        body_joints_dict_2 = load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(
            world4d_og_2, smplx, i, world1_to_world2_2)
        all_joints_2.append([body_joints_dict_2.get(tid, np.array([]).reshape(0, 3))
                              for tid in all_track_ids_2])

    # Build combined joints and PIDs: cam1 people first, then cam2 people
    # PIDs are offset so cam2 PIDs don't collide with cam1 PIDs
    pid_offset = max(all_track_ids_1, default=-1) + 1
    combined_pids = list(all_track_ids_1) + [tid + pid_offset for tid in all_track_ids_2]
    combined_joints_per_frame = [j1 + j2 for j1, j2 in zip(all_joints_1, all_joints_2)]

    print("Computing axis scale from all frames...")
    axis_half_range = compute_axis_half_range(combined_joints_per_frame)
    print(f"  axis_half_range = {axis_half_range:.3f} m")

    parent_folder = (os.path.basename(os.path.dirname(args.results_path_1))
                     or os.path.splitext(os.path.basename(args.results_path_1))[0])
    video_basename = (args.video_title or parent_folder) + "_zoomed_two_cams"

    OUTPUT_DIR = args.output_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    visualizer = FastTennisVisualizer()

    print(f"Rendering {END_FRAME - START_FRAME} zoomed frames...")
    for i in tqdm(range(START_FRAME, END_FRAME), desc="Rendering"):
        frame_rel = i - START_FRAME
        visualizer.visualize_pose_zoomed(
            list_of_person_joints=combined_joints_per_frame[frame_rel],
            frame_idx=frame_rel,
            pids=combined_pids,
            title=f"{video_basename}\nFrame {i}",
            output_dir=OUTPUT_DIR,
            dpi=args.dpi,
            axis_half_range=axis_half_range,
            person_spacing=args.person_spacing,
        )

    print(f"Frames saved to: {OUTPUT_DIR}")

    if not args.no_video:
        video_path = os.path.join(OUTPUT_DIR, f"{video_basename}.mp4")
        print(f"Generating video: {video_path}")
        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(OUTPUT_DIR, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr}")
        else:
            print(f"Video saved to: {video_path}")

    print("Done.")

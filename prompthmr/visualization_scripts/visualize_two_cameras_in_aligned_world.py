import argparse
import joblib
import numpy as np
import torch
import os
import glob
import json
from tqdm import tqdm
import pdb

from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompthmr.data_config import SMPLX_PATH
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer

"""

Loads camera pose from camera_pose_recovery
and visualizes PromptHMR in the aligned world camera frame

python visualization_scripts/visualize_two_cameras_in_aligned_world.py \
  --results_path_1 results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/results_fused_crop.pkl \
  --results_path_2 results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/results_fused_crop.pkl \
  --camera_pose_recovery_path_1 ../camera_pose_recovery/calibration_results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/frame_first/frame_first_court_annotations_calibration.json \
  --camera_pose_recovery_path_2 ../camera_pose_recovery/calibration_results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/frame_first/frame_first_court_annotations_calibration.json \
  --video_title "fusion_test" \
  --fps 60 \
  --output_dir temp_frames/dec_9/fastvistest2cams

"""

from visualize_in_aligned_world_camera import (
    compute_world1_to_world2_transform,
    create_world4d,
    load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform,
)

def create_video_from_frames(start_frame, end_frame, fps=30, output_dir="frames",
                             video_filename="skeleton_animation.mp4"):
    video_path = os.path.join(output_dir, video_filename)
    print(f"Creating video: {video_path}")

    frames_to_read = []
    for f in sorted(glob.glob(os.path.join(output_dir, "frame_*.png"))):
        frame_num = int(os.path.basename(f).removeprefix("frame_").removesuffix(".png"))
        if start_frame <= frame_num <= end_frame:
            frames_to_read.append(f)

    import imageio.v3 as iio
    with iio.imopen(video_path, "w", plugin="ffmpeg",
                    fps=fps, codec="libx264", pixelformat="yuv420p", quality=10) as writer:
        for f in tqdm(frames_to_read, desc="Writing video", unit="frame"):
            writer.write_frame(iio.imread(f))
            os.remove(f)
    try:
        os.rmdir(output_dir)
    except OSError:
        pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_path_1", 
                        type=str, 
                        default="results/forward_run/forwards2/results.pkl", 
                        required=False,
                        help="Path to results.pkl")
    parser.add_argument("--results_path_2", 
                        type=str, 
                        default="results/forward_run/forwards1/results.pkl", 
                        required=False,
                        help="Path to results.pkl")
    parser.add_argument("--camera_pose_recovery_path_1", 
                        type=str, 
                        default="../camera_pose_recovery/calibration_results/forwards_2/forwards_2_court_annotations_calibration.json", 
                        required=False,
                        help="Path to camera pose recovery calibration file")
    parser.add_argument("--camera_pose_recovery_path_2", 
                        type=str, 
                        default="../camera_pose_recovery/calibration_results/forwards_1/forwards_1_court_annotations_calibration.json", 
                        required=False,
                        help="Path to camera pose recovery calibration file")
    parser.add_argument(f"--video_title", type=str, default="", help="Title of the saved .mp4 file")
    parser.add_argument("--start", type=int, default=None, help="Optional start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="Optional end frame (exclusive)")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps")
    parser.add_argument("--scale_video", type=bool, default=True, help="Scale video to true distance")
    parser.add_argument("--output_dir", type=str, default="temp_frames", help="Temp frames output directory")
    args = parser.parse_args()

    results_pkl_1 = args.results_path_1
    results_pkl_2 = args.results_path_2

    results_1 = joblib.load(results_pkl_1)
    results_2 = joblib.load(results_pkl_2)

    def _is_world4d(data):
        """True if data is a frame-indexed world4d dict (world4d_fused.pkl format)."""
        keys = list(data.keys())
        return len(keys) > 0 and isinstance(keys[0], (int, np.integer))

    def _extract_rwc_twc(data):
        """Extract first-frame Rwc, Twc regardless of pkl format.

        Raw chunk results store camera_world['Rwc'/'Twc'] directly.
        world4d_fused stores per-frame 'camera' as a c2w 4x4 matrix; invert to get wc.
        """
        if _is_world4d(data):
            cam_c2w = np.array(data[sorted(data.keys())[0]]['camera'])  # 4x4 c2w
            R_c2w = cam_c2w[:3, :3]
            T_c2w = cam_c2w[:3, 3]
            return R_c2w.T, -R_c2w.T @ T_c2w
        return data['camera_world']['Rwc'][0], data['camera_world']['Twc'][0]

    def _get_track_ids(data):
        """Return sorted list of 0-indexed track IDs from either pkl format."""
        if _is_world4d(data):
            ids = set()
            for frame_data in data.values():
                for tid in frame_data.get('track_id', []):
                    ids.add(int(tid))
            return sorted(ids)
        return sorted([int(pid) - 1 for pid in data["people"].keys()])

    ########################## world to world transformation ##########################

    # in world to cam format
    # Rwc: Rotation matrix from world to camera coordiantes
    # T: Translation vector from world to camera coordinates
    # so x_cam = R_cam * x_world + T_cam
    R_phmr_1, T_phmr_1 = _extract_rwc_twc(results_1)
    R_phmr_2, T_phmr_2 = _extract_rwc_twc(results_2)

    camera_pose_recovery_results_1 = json.load(open(args.camera_pose_recovery_path_1))
    camera_pose_recovery_results_2 = json.load(open(args.camera_pose_recovery_path_2))
    # R_c2w: Rotation matrix from camera to world coordinates
    # t_c2w: Camera center in world coordinates
    R_calib_c2w_1 = np.array(camera_pose_recovery_results_1['R_c2w'])
    T_calib_c2w_1 = np.array(camera_pose_recovery_results_1['t_c2w'])
    R_calib_c2w_2 = np.array(camera_pose_recovery_results_2['R_c2w'])
    T_calib_c2w_2 = np.array(camera_pose_recovery_results_2['t_c2w'])

    world1_to_world2_1 = compute_world1_to_world2_transform(R_phmr_1, T_phmr_1, R_calib_c2w_1, T_calib_c2w_1, debug=True)
    world1_to_world2_2 = compute_world1_to_world2_transform(R_phmr_2, T_phmr_2, R_calib_c2w_2, T_calib_c2w_2, debug=True)

    ########################## load joints ##########################

    # use parent folder name as base for output video filename
    parent_folder = os.path.basename(os.path.dirname(results_pkl_1)) or os.path.splitext(os.path.basename(results_pkl_1))[0]

    if args.video_title:
        video_basename = args.video_title
    else:
        video_basename = parent_folder
    video_basename += "_aligned_world_camera_1_2"

    # Load data and setup model — skip create_world4d if already in world4d format
    world4d_og_1 = results_1 if _is_world4d(results_1) else create_world4d(results_1, first_person=True)
    world4d_og_2 = results_2 if _is_world4d(results_2) else create_world4d(results_2, first_person=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smplx = SMPLX_Layer(SMPLX_PATH).to(device)

    total_frames = min(len(world4d_og_1), len(world4d_og_2))
    # compute start/end from CLI or from world4d
    START_FRAME = 0 if args.start is None else max(0, args.start)
    END_FRAME = total_frames if args.end is None else min(total_frames, args.end)

    if not (0 <= START_FRAME < END_FRAME <= total_frames):
        raise ValueError(f"Invalid start/end frames: start={START_FRAME}, end={END_FRAME}, total_frames={total_frames}")

    print(f"Total available frames: {total_frames}")
    OUTPUT_DIR = args.output_dir 

    # load body joints 1
    all_track_ids_1 = _get_track_ids(results_1)
    all_processed_joints_1 = []
    for i in range(START_FRAME, END_FRAME):
        try:
            body_joints_dict = load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(world4d_og_1, smplx, i, world1_to_world2_1)
            ordered_joints = [body_joints_dict.get(tid, np.array([]).reshape(0, 3)) for tid in all_track_ids_1]
            all_processed_joints_1.append(ordered_joints)
        except Exception as e:
            print("failed for frame i=", i, " error:", e)
            pdb.set_trace()

    # load body joints 2
    all_track_ids_2 = _get_track_ids(results_2)
    all_processed_joints_2 = []
    for i in range(START_FRAME, END_FRAME):
        try:
            body_joints_dict = load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(world4d_og_2, smplx, i, world1_to_world2_2)
            ordered_joints = [body_joints_dict.get(tid, np.array([]).reshape(0, 3)) for tid in all_track_ids_2]
            all_processed_joints_2.append(ordered_joints)
        except Exception as e:
            print("failed for frame i=", i, " error:", e)
            pdb.set_trace()

    
    og_translations = np.concatenate([world4d_og_1[i]['trans'] for i in range(START_FRAME, END_FRAME)], axis=0) # T, 3

    og_trans_h = np.concatenate([og_translations, np.ones((og_translations.shape[0], 1))], axis=1)
    transformed_translations = world1_to_world2_1 @ og_trans_h.T
    transformed_translations = transformed_translations.T[:, :3]
    
    ########################## visualize in aligned world camera frame ##########################

    visualizer = FastTennisVisualizer()

    for i in range(START_FRAME, END_FRAME):
        R1 = R_calib_c2w_1
        T1 = T_calib_c2w_1
        R2 = R_calib_c2w_2
        T2 = T_calib_c2w_2
        
        # visualize_two_cameras_on_tennis_court_and_keypoints(
        #     all_processed_joints_1[i - START_FRAME],
        #     all_processed_joints_2[i - START_FRAME],
        #     i,
        #     R1=R1, T1=T1, camera1_label="Camera 1",
        #     R2=R2, T2=T2, camera2_label="Camera 2",
        #     title=f"Dual Camera 3D Reconstruction",
        #     output_dir=OUTPUT_DIR
        # )

        keypoints_cam1 = all_processed_joints_1[i - START_FRAME]
        keypoints_cam2 = all_processed_joints_2[i - START_FRAME]
        frame_number = i

        # For each frame, call the fast method
        file_path = visualizer.visualize_two_cameras_fast(
            list_of_person_joints_1=keypoints_cam1,
            list_of_person_joints_2=keypoints_cam2,
            frame_idx=frame_number,
            R1=R1, T1=T1, camera1_label="Camera 1",
            R2=R2, T2=T2, camera2_label="Camera 2",
            output_dir=args.output_dir,
            dpi=100  # Use lower DPI for speed
        )
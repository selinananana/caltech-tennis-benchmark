import argparse
import joblib
import numpy as np
import torch
import os
from tqdm import tqdm
import json
import pdb

from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix

from prompthmr.data_config import SMPLX_PATH
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer

"""

Loads camera pose from camera_pose_recovery
and visualizes PromptHMR in the aligned world camera frame

python visualization_scripts/visualize_in_aligned_world_camera.py \
    --results_path results/09_18_2025_16_15_court5/09_18_2025_17_20_07_000_court5_SE_02_17_22_15_793/results_2750_3249.pkl \
    --camera_pose_recovery_path ../camera_pose_recovery/calibration_results/09_18_2025_16_15_court5/09_18_2025_17_20_07_000_court5_SE_02_17_22_15_793/frame_first/frame_first_court_annotations_calibration.json \
    --output_path tmp_videos/world_aligned \
    --video_title "09_18_2025_17_20_07_000_court5_SE_02_17_22_15_793" \
    --fps 60 \
    --output_dir temp_frames

python visualization_scripts/visualize_in_aligned_world_camera.py \
--results_path results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/results_0_499.pkl \
--camera_pose_recovery_path ../camera_pose_recovery/calibration_results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/frame_first/frame_first_court_annotations_calibration.json \
--video_title "jan_5/test_0_499" \
--fps 60 \
--output_dir temp_frames

############################################# video 1: #############################################
python visualization_scripts/visualize_in_aligned_world_camera.py \
--results_path results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/results_0_499.pkl \
--camera_pose_recovery_path ../camera_pose_recovery/calibration_results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/frame_first/frame_first_court_annotations_calibration.json \
--video_title "test_0_499_10_16_2025_16_48_47_000_court5_E_1_17_24_36_021" \
--fps 60 \
--output_dir temp_frames/jan_5/test_0_499_10_16_2025_16_48_47_000_court5_E_1_17_24_36_021

camera:  [[ 0.99636304  0.00573688 -0.08501611 -0.00259753]
 [ 0.00905066 -0.99921203  0.03864424  1.19938076]
 [-0.08472744 -0.03927315 -0.99562979 -0.10308051]
 [ 0.          0.          0.          1.        ]]

 R2:  [[ 0.46217716  0.88628622 -0.02981614]
 [-0.02381145 -0.02120745 -0.9994915 ]
 [-0.88646787  0.46265211  0.01130216]]

 T2:  [-4.50188829  2.00249693 12.46302966]

############################################# video 2: #############################################
python visualization_scripts/visualize_in_aligned_world_camera.py \
--results_path results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/results_0_499.pkl \
--camera_pose_recovery_path ../camera_pose_recovery/calibration_results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/frame_first/frame_first_court_annotations_calibration.json \
--video_title "test_0_499_10_16_2025_16_48_33_000_court5_E_1_17_38_10_583" \
--fps 60 \
--output_dir temp_frames/jan_5/test_0_499_10_16_2025_16_48_33_000_court5_E_1_17_38_10_583

camera:  [[ 9.99875903e-01 -1.34541318e-02 -8.19262583e-03  6.45333726e-04]
 [-1.32616982e-02 -9.99644995e-01  2.31084134e-02  1.51213980e+00]
 [-8.50062072e-03 -2.29968987e-02 -9.99699354e-01 -6.81534484e-02]
 [ 0.00000000e+00  0.00000000e+00  0.00000000e+00  1.00000000e+00]]

 R2:  [[-0.52853373  0.84890315 -0.00394308]
 [-0.01303314 -0.01275867 -0.99983366]
 [-0.84881225 -0.52839442  0.01780727]]

 T2:  [-3.60022364  2.10417722 19.49299946]
"""

def compute_world1_to_world2_transform(R1_w2c, T1_w2c, R2_c2w, T2_c2w, debug=False):
    """
    Compute the transform from world1 (PromptHMR world) to world2 (tennis court world).

    The two worlds share the same camera, so we can compose:
    world1 -> camera -> world2

    Args:
        R1_w2c: World1-to-camera rotation (3x3) from PromptHMR
        T1_w2c: World1-to-camera translation (3,) from PromptHMR.
                Note: In PromptHMR, Twc is the camera center in world1, not the w2c translation.
        R2_c2w: Camera-to-world2 rotation (3x3) from calibration
        T2_c2w: Camera center in world2 (3,) from calibration

    Returns:
        world1_to_world2: 4x4 homogeneous transform
    """
    # PromptHMR convention: Rwc is world-to-camera rotation, Twc is camera CENTER in world1
    # So camera center in world1 is T1_w2c directly
    C1 = T1_w2c  # camera center in world1

    # Build world1_to_camera transform
    # For a point P_w1 in world1: P_cam = R1_w2c @ P_w1 + t1_w2c
    # where t1_w2c = -R1_w2c @ C1
    t1_w2c = -R1_w2c @ C1
    world1_to_camera = np.eye(4)
    world1_to_camera[:3, :3] = R1_w2c
    world1_to_camera[:3, 3] = t1_w2c

    # Build camera_to_world2 transform
    # R2_c2w is camera-to-world2 rotation, T2_c2w is camera center in world2
    camera_to_world2 = np.eye(4)
    camera_to_world2[:3, :3] = R2_c2w
    camera_to_world2[:3, 3] = T2_c2w

    # Compose: world1 -> camera -> world2
    world1_to_world2 = camera_to_world2 @ world1_to_camera

    if debug:
        C2 = T2_c2w  # camera center in world2
        print("C1 (camera center in world1): ", C1)
        print("C2 (camera center in world2): ", C2)

        # Verify: transform C1 to world2, should equal C2
        C1_h = np.append(C1, 1.0)
        C1_in_W2 = (world1_to_world2 @ C1_h)[:3]
        print("C1_in_W2: ", C1_in_W2)
        print(f"Camera center error: {np.linalg.norm(C1_in_W2 - C2)}")

    return world1_to_world2

def create_world4d(results=None, total=None, step=1, first_person=False):

    if total is None:
        total = len(results["camera"]["pred_cam_R"])
    else:
        total = min(total, len(results["camera"]["pred_cam_R"]))

    world4d = {}
    for i in range(0, total, step):
        pose = []
        shape = []
        transl = []
        track_id = []
        
        pid_list = results["people"].keys() if not first_person else [next(iter(results["people"]))]
        # pdb.set_trace()

        # People
        for pid in pid_list:
            people = results["people"][pid]
            frames = people["frames"]
            in_frame = np.where(frames == i)[0]

            if len(in_frame) == 1:

                pose_i = people["smplx_world"]["pose"][in_frame]
                shape_i = people["smplx_world"]["shape"][in_frame]
                transl_i = people["smplx_world"]["trans"][in_frame]
                # pose_i = people["smplx_pose"][in_frame]
                # shape_i = people["smplx_shape"][in_frame]
                # transl_i = people["smplx_transl"][in_frame]
                track_id_i = people["track_id"]

                pose.append(pose_i)
                shape.append(shape_i)
                transl.append(transl_i)
                track_id.append(track_id_i)

        # Camera
        camera_w = results["camera_world"]
        Rwc = camera_w["Rwc"][i]
        Twc = camera_w["Twc"][i]
        camera = np.eye(4)
        camera[:3, :3] = Rwc
        camera[:3, 3] = Twc

        if len(track_id) > 0:
            world4d[i] = {
                "pose": torch.tensor(np.concatenate(pose))
                .float()
                .reshape(len(track_id), -1, 3),
                "shape": torch.tensor(np.concatenate(shape)).float(),
                "trans": torch.tensor(np.concatenate(transl)).float(),
                "track_id": torch.tensor(np.array(track_id)) - 1,
                "camera": camera,
            }
        else:
            world4d[i] = {"track_id": np.array([]), "camera": camera}

    return world4d

def load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(
    world4d, smplx, frame_idx, world1_to_world2, device=None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    w = world4d[frame_idx]
    if "track_id" not in w or len(w["track_id"]) == 0:
        return {}
    
    joints_dict = {}
    og_translations = []
    transformed_translations = []
    for idx, track_id in enumerate(w['track_id']):
        
        rotmat = axis_angle_to_matrix(w["pose"][idx:idx+1].reshape(-1, 55, 3))
        
        with torch.no_grad():
            joints = (
                smplx(
                    global_orient=rotmat[:, :1].to(device),
                    body_pose=rotmat[:, 1:22].to(device),
                    betas=w["shape"][idx:idx+1].to(device),
                    transl=w["trans"][idx:idx+1].to(device),
                )
                .body_joints[0]
                .cpu()
                .numpy()
            )

        translation = w["trans"][idx:idx+1].to(device).cpu().numpy() # 1, 3
        trans_h = np.concatenate([translation, np.ones((translation.shape[0], 1))], axis=1)
        trans_world2 = (world1_to_world2 @ trans_h.T).T[:, :3]
        og_translations.append(translation)
        transformed_translations.append(trans_world2)
         
        # Apply transformation
        joints_h = np.concatenate([joints, np.ones((joints.shape[0], 1))], axis=1)
        joints_world2 = (world1_to_world2 @ joints_h.T).T[:, :3]

        joints_dict[track_id.item()] = joints_world2
    
    return joints_dict



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_path", 
                        type=str, 
                        default="results/forward_run/forwards2/results.pkl", 
                        required=False,
                        help="Path to results.pkl")
    parser.add_argument("--camera_pose_recovery_path", 
                        type=str, 
                        default="../camera_pose_recovery/calibration_results/forwards_2/forwards_2_court_annotations_calibration.json", 
                        required=False,
                        help="Path to camera pose recovery calibration file")
    parser.add_argument(f"--video_title", type=str, default="", help="Title of the saved .mp4 file")
    parser.add_argument("--start", type=int, default=None, help="Optional start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="Optional end frame (exclusive)")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps")
    parser.add_argument("--output_dir", type=str, default="temp_frames", help="Temp frames output directory")
    args = parser.parse_args()

    results = joblib.load(args.results_path)

    results_pkl = args.results_path

    ########################## world to world transformation ##########################

    # in world to cam format
    # Rwc: Rotation matrix from world to camera coordiantes 
    # T: Translation vector from world to camera coordinates
    # so x_cam = R_cam * x_world + T_cam
    R_phmr = results['camera_world']['Rwc'][0]
    T_phmr = results['camera_world']['Twc'][0]

    camera_pose_recovery_results = json.load(open(args.camera_pose_recovery_path))
    # R_c2w: Rotation matrix from camera to world coordinates
    # t_c2w: Camera center in world coordinates
    R_calib_c2w = np.array(camera_pose_recovery_results['R_c2w'])
    T_calib_c2w = np.array(camera_pose_recovery_results['t_c2w'])

    world1_to_world2 = compute_world1_to_world2_transform(R_phmr, T_phmr, R_calib_c2w, T_calib_c2w, debug=True)

    ########################## load joints ##########################

    # use parent folder name as base for output video filename
    parent_folder = os.path.basename(os.path.dirname(results_pkl)) or os.patcalibh.splitext(os.path.basename(results_pkl))[0]
    
    if args.video_title:
        video_basename = args.video_title
    else:
        video_basename = parent_folder
    video_basename += "_aligned_world_camera"

    # Load data and setup model
    results = joblib.load(results_pkl)
    world4d_og = create_world4d(results, first_person=False)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smplx = SMPLX_Layer(SMPLX_PATH).to(device)

    total_frames = len(world4d_og)
    # compute start/end from CLI or from world4d
    START_FRAME = 0 if args.start is None else max(0, args.start)
    END_FRAME = total_frames if args.end is None else min(total_frames, args.end)

    if not (0 <= START_FRAME < END_FRAME <= total_frames):
        raise ValueError(f"Invalid start/end frames: start={START_FRAME}, end={END_FRAME}, total_frames={total_frames}")

    print(f"Total available frames: {total_frames}")
    OUTPUT_DIR = args.output_dir 

    all_track_ids = sorted([int(pid) - 1 for pid in results["people"].keys()])
    all_processed_joints = []

    # for i in range(START_FRAME, END_FRAME):
    pbar = tqdm(range(START_FRAME, END_FRAME), 
                desc="Processing frames",
                unit="frame")
    for i in pbar:

        try:
            body_joints_dict = load_body_joints_per_frame_for_all_people_as_dict_with_world2world_transform(world4d_og, smplx, i, world1_to_world2)
            ordered_joints = [body_joints_dict.get(tid, np.array([]).reshape(0, 3)) for tid in all_track_ids]
            all_processed_joints.append(ordered_joints)
        except Exception as e:
            print("failed for frame i=", i, " error:", e)
            pdb.set_trace()
            # print detection status for each person (safe bounds check)
            for person_id in results["people"]:
                detected_arr = results["people"][person_id].get('detected', None)

    visualizer = FastTennisVisualizer()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("ouptut dir: ", OUTPUT_DIR)

    # Get camera parameters for this frame (optional - can pass None if not wanted)
    # These are now correctly camera-to-world
    R2 = np.array(camera_pose_recovery_results['R_c2w'])
    T2 = np.array(camera_pose_recovery_results['t_c2w'])

    print("camera: ", world4d_og[i]['camera'])
    print("\n R2: ", R2)
    print("\n T2: ", T2)
    
    for i in range(START_FRAME, END_FRAME):
        visualizer.visualize_camera_with_keypoints(
            list_of_person_joints=all_processed_joints[i - START_FRAME],
            frame_idx=i,
            R=R2, 
            T=T2,
            output_dir=OUTPUT_DIR,
            dpi=100
        )
        # visualize_camera_on_tennis_court_and_keypoints(
        #     all_processed_joints[i - START_FRAME], 
        #     i,
        #     R=R2,  # Pass camera params, or None to skip camera viz
        #     T=T2,
        #     title=f"3D Skeletons on Tennis Court",
        #     output_dir=OUTPUT_DIR
        # )
    
    # # Create the video
    # if END_FRAME > START_FRAME:
    #     create_video_from_frames(
    #         START_FRAME,
    #         END_FRAME - 1,
    #         fps=args.fps,
    #         output_dir=OUTPUT_DIR,
    #         video_filename=f"{video_basename}.mp4"
    #     )

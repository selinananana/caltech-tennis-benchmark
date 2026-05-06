import torch
import numpy as np
import pickle
import json
import smplx
import re
import os
from datetime import datetime

from config import CALIB_ROOT, MODEL_FOLDER

# --- ROTATION UTILS ---
def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    quaternions = torch.cat(
        [torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1
    )
    return quaternions

def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))

def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))


# --- TIME UTILS ---
def get_global_start_time_ms(video_name):
    """
    extract global start time in milliseconds from video title
    """
    parts = video_name.split('_')
    start_hour = int(parts[3])
    start_minute = int(parts[4]) 

    if "overhead" in video_name:
        start_second = 0
        start_millisecond = 0
    else:
        start_second = int(parts[5])
        start_millisecond = int(parts[6])
    
    global_start_ms = (
        start_hour * 3600 * 1000 +      # hours to ms
        start_minute * 60 * 1000 +       # minutes to ms
        start_second * 1000 +            # seconds to ms
        start_millisecond                # already in ms
    )
    return global_start_ms


# --- DATA PREPARATION ---
def prepare_results(file_path, timestamp_path, calib_path, start_frame_idx=0):
    print(f"Loading HMR results from: {file_path}")
    data = torch.load(file_path, map_location="cpu", weights_only=False)

    cp = data["smpl_params_incam"]
    num_frames = cp["body_pose"].shape[0]

    print(f"Loading timestamps from: {timestamp_path}")
    # Load the global timestamp array
    full_timestamps_ms = np.load(timestamp_path, allow_pickle=True).astype(np.float64)

    # FIXED: Slice timestamps based on the chunk's global start frame index
    end_idx = start_frame_idx + num_frames
    if end_idx <= len(full_timestamps_ms):
        chunk_timestamps_ms = full_timestamps_ms[start_frame_idx:end_idx]
    else:
        print(f"Warning: Chunk exceeds timestamp length. Slicing from {start_frame_idx}")
        chunk_timestamps_ms = full_timestamps_ms[start_frame_idx:]
        # Pad if necessary
        pad_len = num_frames - len(chunk_timestamps_ms)
        last_ts = chunk_timestamps_ms[-1] if len(chunk_timestamps_ms) > 0 else 0
        padding = np.linspace(last_ts + 16.6, last_ts + pad_len * 16.6, pad_len)
        chunk_timestamps_ms = np.concatenate([chunk_timestamps_ms, padding])

    # Get Global Start Time from Video Name
    video_name = os.path.basename(timestamp_path).replace("_timestamps.npy", "")
    global_start_ms = get_global_start_time_ms(video_name)

    # Build full 165-dim pose
    combined  = torch.cat([cp["global_orient"], cp["body_pose"]], dim=1)
    pad       = torch.zeros((num_frames, 165 - combined.shape[1]))
    full_pose = torch.cat([combined, pad], dim=1)

    with open(calib_path, "r") as f:
        calib = json.load(f)

    results = {
        "R_c2w":            torch.tensor(calib["R_c2w"], dtype=torch.float32),
        "C":                torch.tensor(calib["C"],     dtype=torch.float32),
        "timestamps_ms":    chunk_timestamps_ms,
        "global_start_ms":  global_start_ms,
        "people": {
            0: {
                "track_id": 1,
                "frames":   np.arange(num_frames),
                "smplx_incam": {
                    "pose":  full_pose.numpy(),
                    "shape": cp["betas"].numpy(),
                    "trans": cp["transl"].numpy(),
                }
            }
        }
    }
    return results


# --- MAIN PROCESSING METHOD ---
def create_world4d_w_joints(results, smplx_model, device="cpu"):
    world4d    = {}
    total      = len(results["people"][0]["smplx_incam"]["pose"])
    all_ts_ms  = results["timestamps_ms"]
    global_start_time_base = results["global_start_ms"]

    R_c2w = results["R_c2w"].to(device)
    C     = results["C"].to(device)

    joint_mapper = [
        56, 12, 17, 19, 21, 16, 18, 20, # 0-7: Nose, Neck, Arms
        0,  2,  5,  8,  1,  4,  7,      # 8-14: Pelvis, Legs (8=R_Ankle, 7=L_Ankle)
        57, 58, 57, 58,                 # 15-18: R_Eye, L_Eye, R_Ear(tied to R_Eye), L_Ear(tied to L_Eye)
        7,  7,  7,  8,  8,  8           # 19-24: L_Foot(tied to L_Ankle 7), R_Foot(tied to R_Ankle 8)
    ]

    for i in range(total):
        people_obj = results["people"][0]
        p          = people_obj["smplx_incam"]
        
        # current_ts_ms is the relative offset (in ms) from the start of the npy file
        current_ts_ms = float(all_ts_ms[i])

        pose_i   = torch.tensor(p["pose"][i:i+1],  dtype=torch.float32).to(device)
        shape_i  = torch.tensor(p["shape"][i:i+1], dtype=torch.float32).to(device)
        transl_i = torch.tensor(p["trans"][i:i+1], dtype=torch.float32).to(device)
        pose_aa  = pose_i.view(1, 55, 3)

        with torch.no_grad():
            output = smplx_model(
                global_orient=pose_aa[:, 0:1, :],
                body_pose=pose_aa[:, 1:22, :],
                betas=shape_i,
                transl=transl_i,
            )
            joints_cam = output.joints[0][joint_mapper]
            trans_cam  = transl_i[0]

            joints_world = (R_c2w @ joints_cam.T).T + C
            trans_world  = (R_c2w @ trans_cam) + C

        world4d[i] = {
            "pose":               pose_aa.cpu(),
            "shape":              shape_i.cpu(),
            "trans":              trans_world.cpu().unsqueeze(0),
            "track_id":           torch.tensor([people_obj["track_id"]]),
            "camera":             np.eye(4),
            "joints":             joints_world.cpu(),
            "joints_world":       joints_world.cpu(),
            "trans_world":        trans_world.cpu().unsqueeze(0),
            # Units in ms. Global = Base Milliseconds from title + current ms from npy
            "global_timestamp":   global_start_time_base + current_ts_ms,
            "relative_timestamp": current_ts_ms,
            "global_time_start":  global_start_time_base,
            "og_rgb_frame": i
        }

        if i % 1000 == 0:
            print(f"  Processed frame {i}/{total}")

    return world4d


if __name__ == "__main__":
    # Example usage for a chunk starting at frame 500
    input_file      = "./hmr4d_results.pt"
    timestamp_file  = "./10_16_2025_17_38_57_000_court5_E_1_17_39_31_320_timestamps.npy"
    calib_file      = os.path.join(CALIB_ROOT, "...", "calib.json")
    start_frame_idx = 500 # Should be passed dynamically per chunk

    model_folder    = MODEL_FOLDER
    device          = "cuda" if torch.cuda.is_available() else "cpu"

    smplx_layer = smplx.create(model_path=model_folder, model_type="smplx", gender="neutral").to(device)

    formatted_data = prepare_results(input_file, timestamp_file, calib_file, start_frame_idx=start_frame_idx)
    final_dict     = create_world4d_w_joints(formatted_data, smplx_layer, device=device)

    with open("./chunk_results.pkl", "wb") as f:
        pickle.dump(final_dict, f)

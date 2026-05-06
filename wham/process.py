import torch
import numpy as np
import joblib
import smplx
import os

# --- TIME UTILS ---
# hello
def get_global_start_time_ms(video_name):
    """
    extract global start time in milliseconds from video title
    """
    parts = video_name.split('_')
    # Parts 3,4,5,6 correspond to HH, mm, ss, SSS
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

def process_transformed_wham_to_world4d_multiperson(pkl_path, timestamp_npy_path, smpl_model, device, num_people=2, start_frame_idx=0):
    data = joblib.load(pkl_path)
    
    # Select top N most active tracks
    top_track_ids = sorted(data.keys(), key=lambda k: len(data[k]['frame_ids']), reverse=True)[:num_people]
    
    print(f"Loading timestamps from: {timestamp_npy_path}")
    full_timestamps_ms = np.load(timestamp_npy_path, allow_pickle=True).astype(np.float64)
    
    # 1. Get Global Start Time from Video Name (as per GVHMR fix)
    video_name = os.path.basename(timestamp_npy_path).replace("_timestamps.npy", "")
    global_start_time_base = get_global_start_time_ms(video_name)

    # 2. Slice timestamps based on the chunk's start_frame_idx
    # We need to know how many frames are in this WHAM result to slice correctly
    # WHAM typically processes the whole chunk, so we find the max frame index present
    max_frame_in_pkl = 0
    for tid in top_track_ids:
        if len(data[tid]['frame_ids']) > 0:
            max_frame_in_pkl = max(max_frame_in_pkl, max(data[tid]['frame_ids']))
    
    num_frames = max_frame_in_pkl + 1 
    end_idx = start_frame_idx + num_frames
    
    if end_idx <= len(full_timestamps_ms):
        chunk_timestamps_ms = full_timestamps_ms[start_frame_idx:end_idx]
    else:
        chunk_timestamps_ms = full_timestamps_ms[start_frame_idx:]
        pad_len = num_frames - len(chunk_timestamps_ms)
        last_ts = chunk_timestamps_ms[-1] if len(chunk_timestamps_ms) > 0 else 0
        padding = np.linspace(last_ts + 16.6, last_ts + pad_len * 16.6, pad_len)
        chunk_timestamps_ms = np.concatenate([chunk_timestamps_ms, padding])

    j_regressor = smpl_model.J_regressor.to(device) 
    world4d = {}

    for i in range(num_frames):
        # current_ts_ms is the relative offset (in ms) from the start of the npy file
        current_ts_ms = float(chunk_timestamps_ms[i])
        
        frame_poses, frame_shapes, frame_trans, frame_joints, frame_pids = [], [], [], [], []
        
        for tid in top_track_ids:
            track = data[tid]
            if i in track['frame_ids']:
                idx_in_track = list(track['frame_ids']).index(i)
                verts_i = torch.tensor(track['world_verts'][idx_in_track], dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    joints_24 = torch.matmul(j_regressor, verts_i).cpu()
                
                # Joint Mapping
                j_out = torch.zeros((25, 3))
                j_out[0] = joints_24[15]; j_out[1] = joints_24[12]; j_out[15:19] = joints_24[15] 
                j_out[5] = joints_24[16]; j_out[6] = joints_24[18]; j_out[7] = joints_24[20] 
                j_out[2] = joints_24[17]; j_out[3] = joints_24[19]; j_out[4] = joints_24[21] 
                j_out[8] = joints_24[0]; j_out[12] = joints_24[1]; j_out[13] = joints_24[4]; j_out[14] = joints_24[7] 
                j_out[9] = joints_24[2]; j_out[10] = joints_24[5]; j_out[11] = joints_24[8] 
                j_out[19] = joints_24[10]; j_out[22] = joints_24[11]
                j_out[[20, 21]] = joints_24[7]; j_out[[23, 24]] = joints_24[8] 

                frame_poses.append(torch.tensor(track['pose'][idx_in_track]))
                frame_shapes.append(torch.tensor(track['betas'][idx_in_track]))
                frame_trans.append(torch.tensor(track['world_trans'][idx_in_track]))
                frame_joints.append(j_out)
                frame_pids.append(tid)

        if frame_pids:
            world4d[i] = {
                "pose": torch.stack(frame_poses), 
                "shape": torch.stack(frame_shapes),
                "trans": torch.stack(frame_trans), 
                "trans_world": torch.stack(frame_trans),
                "joints": torch.stack(frame_joints), 
                "joints_world": torch.stack(frame_joints),
                "track_id": torch.tensor(frame_pids), 
                "camera": np.eye(4),
                # UNITS IN MS: Global base + indexed offset
                "global_timestamp":   global_start_time_base + current_ts_ms, 
                "relative_timestamp": current_ts_ms,
                "global_time_start":  global_start_time_base,
                "og_rgb_frame": i + start_frame_idx
            }
    return world4d

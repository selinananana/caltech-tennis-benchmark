import argparse
import joblib
import numpy as np
import torch
import sys
import os
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import matplotlib.pyplot as plt
import pdb

from utils.video_creation_utils import create_video_from_frames
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer
from utils.joint_extraction import make_joints_list

"""

python visualization_scripts/visualize_two_processed_world4ds.py

python visualization_scripts/visualize_two_processed_world4ds.py \
--world4d_path_1 results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/world_fuse_test.pkl \
--world4d_path_2 results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/world_fuse_test.pkl \
--video_title "fusion_test" \
--output_dir temp_frames/jan_6/fusion_test \
--fps 60

python visualization_scripts/visualize_two_processed_world4ds.py \
--world4d_path_1 results_fall_2025/09_18_2025_16_15_court5/09_18_2025_16_50_18_000_court5_SE_01_16_53_14_360/world_fuse.pkl \
--world4d_path_2 results_fall_2025/09_18_2025_16_15_court5/09_18_2025_16_50_21_000_court5_WSW_01_16_53_11_928/world_fuse.pkl \
--video_title "09_18_2025_16_50_18_000_court5_SE_01_16_53_14_360__09_18_2025_16_50_21_000_court5_WSW_01_16_53_11_928" \
--output_dir temp_frames/multicam_fusion/09_18_2025_16_15_court5 \
--fps 60 \
--make_plots

"""

def interpolate_pose_axis_angle(pose_before, pose_after, t):
    """
    Interpolate between two poses in axis-angle format using SLERP.
    
    Args:
        pose_before: (55, 3) axis-angle rotations
        pose_after: (55, 3) axis-angle rotations
        t: interpolation factor in [0, 1], where 0 = pose_before, 1 = pose_after
    
    Returns:
        Interpolated pose (55, 3)
    """
    pose_interp = np.zeros_like(pose_before)
    
    for j in range(pose_before.shape[0]):
        # Convert axis-angle to rotation objects
        r_before = R.from_rotvec(pose_before[j])
        r_after = R.from_rotvec(pose_after[j])
        
        # Create SLERP interpolator
        times = [0, 1]
        rotations = R.concatenate([r_before, r_after])
        slerp = Slerp(times, rotations)
        
        # Interpolate
        r_interp = slerp(t)
        pose_interp[j] = r_interp.as_rotvec()
    
    return pose_interp


def interpolate_frame_data(frame_before, frame_after, t, target_timestamp, global_time_start):
    """
    Interpolate all fields between two frames.
    
    Args:
        frame_before: world4d frame dict at earlier time
        frame_after: world4d frame dict at later time
        t: interpolation factor in [0, 1]
        target_timestamp: the global timestamp for the interpolated frame
        global_time_start: the global start time of this video
    
    Returns:
        Interpolated frame dict
    """
    # Check if both frames have people
    has_people_before = len(frame_before.get('track_id', [])) > 0
    has_people_after = len(frame_after.get('track_id', [])) > 0
    
    if not has_people_before and not has_people_after:
        # No people in either frame
        return {
            "track_id": np.array([]),
            "camera": frame_before.get('camera', np.eye(4)),
            "global_timestamp": target_timestamp,
            "global_time_start": global_time_start,
            "relative_timestamp": target_timestamp - global_time_start,
        }
    
    if not has_people_before:
        # Only after has people - use after's data
        return _copy_frame_with_timestamp(frame_after, target_timestamp, global_time_start)
    
    if not has_people_after:
        # Only before has people - use before's data
        return _copy_frame_with_timestamp(frame_before, target_timestamp, global_time_start)
    
    # Both have people - need to match PIDs and interpolate
    pids_before = set(frame_before['track_id'].numpy().astype(int))
    pids_after = set(frame_after['track_id'].numpy().astype(int))
    common_pids = pids_before & pids_after
    
    if len(common_pids) == 0:
        # No common people - use nearest frame
        if t < 0.5:
            return _copy_frame_with_timestamp(frame_before, target_timestamp, global_time_start)
        else:
            return _copy_frame_with_timestamp(frame_after, target_timestamp, global_time_start)
    
    # Interpolate for common PIDs
    interp_frame = {
        "camera": frame_before.get('camera', np.eye(4)),
        "global_timestamp": target_timestamp,
        "global_time_start": global_time_start,
        "relative_timestamp": target_timestamp - global_time_start,
        "phmrworld_to_tennisworld": frame_before.get('phmrworld_to_tennisworld'),
    }
    
    # Build index maps
    track_ids_before = frame_before['track_id'].numpy().astype(int)
    track_ids_after = frame_after['track_id'].numpy().astype(int)
    
    idx_before = {pid: i for i, pid in enumerate(track_ids_before)}
    idx_after = {pid: i for i, pid in enumerate(track_ids_after)}
    
    # Interpolate each common PID
    poses = []
    shapes = []
    trans = []
    joints = []
    joints_world = []
    trans_world = []
    track_ids = []
    
    for pid in sorted(common_pids):
        i_before = idx_before[pid]
        i_after = idx_after[pid]
        
        # Pose: SLERP interpolation
        pose_before = frame_before['pose'][i_before].numpy()  # (55, 3)
        pose_after = frame_after['pose'][i_after].numpy()
        pose_interp = interpolate_pose_axis_angle(pose_before, pose_after, t)
        poses.append(pose_interp)
        
        # Shape: linear interpolation (though shape usually doesn't change much)
        shape_before = frame_before['shape'][i_before].numpy()
        shape_after = frame_after['shape'][i_after].numpy()
        shape_interp = (1 - t) * shape_before + t * shape_after
        shapes.append(shape_interp)
        
        # Trans: linear interpolation
        trans_before = frame_before['trans'][i_before].numpy()
        trans_after = frame_after['trans'][i_after].numpy()
        trans_interp = (1 - t) * trans_before + t * trans_after
        trans.append(trans_interp)
        
        # Joints: linear interpolation
        joints_before = frame_before['joints'][i_before].numpy()
        joints_after = frame_after['joints'][i_after].numpy()
        joints_interp = (1 - t) * joints_before + t * joints_after
        joints.append(joints_interp)
        
        # Joints world: linear interpolation
        joints_world_before = frame_before['joints_world'][i_before].numpy()
        joints_world_after = frame_after['joints_world'][i_after].numpy()
        joints_world_interp = (1 - t) * joints_world_before + t * joints_world_after
        joints_world.append(joints_world_interp)
        
        # Trans world: linear interpolation
        trans_world_before = frame_before['trans_world'][i_before].numpy()
        trans_world_after = frame_after['trans_world'][i_after].numpy()
        trans_world_interp = (1 - t) * trans_world_before + t * trans_world_after
        trans_world.append(trans_world_interp)
        
        track_ids.append(pid)
    
    # Stack into tensors
    interp_frame['pose'] = torch.tensor(np.stack(poses)).float()
    interp_frame['shape'] = torch.tensor(np.stack(shapes)).float()
    interp_frame['trans'] = torch.tensor(np.stack(trans)).float()
    interp_frame['joints'] = torch.tensor(np.stack(joints)).float()
    interp_frame['joints_world'] = torch.tensor(np.stack(joints_world)).float()
    interp_frame['trans_world'] = torch.tensor(np.stack(trans_world)).float()
    interp_frame['track_id'] = torch.tensor(track_ids)
    
    return interp_frame


def _copy_frame_with_timestamp(frame, target_timestamp, global_time_start):
    """Copy a frame and update its timestamp."""
    import copy
    new_frame = copy.deepcopy(frame)
    new_frame['global_timestamp'] = target_timestamp
    new_frame['global_time_start'] = global_time_start
    new_frame['relative_timestamp'] = target_timestamp - global_time_start
    return new_frame


def find_neighboring_frames(world4d, times_array, target_time):
    """
    Find the frames before and after a target time.
    
    Returns:
        (frame_before, frame_after, t) where t is interpolation factor
        Returns (None, None, None) if target_time is outside range
    """
    if target_time < times_array[0] or target_time > times_array[-1]:
        return None, None, None
    
    # Find insertion point
    idx_after = np.searchsorted(times_array, target_time)
    
    if idx_after == 0:
        # target_time equals first time
        return world4d[0], world4d[0], 0.0
    
    if idx_after >= len(times_array):
        # target_time equals or exceeds last time
        return world4d[len(times_array) - 1], world4d[len(times_array) - 1], 0.0
    
    idx_before = idx_after - 1
    
    time_before = times_array[idx_before]
    time_after = times_array[idx_after]
    
    # Compute interpolation factor
    if time_after == time_before:
        t = 0.0
    else:
        t = (target_time - time_before) / (time_after - time_before)
    
    return world4d[idx_before], world4d[idx_after], t


def combine_world4ds(world4d_1, world4d_2, debug=False):
    """
    Combine two world4d dictionaries by aligning timestamps and interpolating missing frames.
    
    Args:
        world4d_1: First world4d dict (keyed by frame index)
        world4d_2: Second world4d dict (keyed by frame index)
        debug: Print debug info
    
    Returns:
        world4d1_aligned: world4d_1 with interpolated frames for missing timestamps
        world4d2_aligned: world4d_2 with interpolated frames for missing timestamps
        fused_world4d: Empty dict placeholder for later fusion of pose estimates
    """
    # 1. Extract timestamps
    indices_1 = sorted(world4d_1.keys())
    indices_2 = sorted(world4d_2.keys())
    
    times_1 = np.array([world4d_1[i]['global_timestamp'] for i in indices_1])
    times_2 = np.array([world4d_2[i]['global_timestamp'] for i in indices_2])
    
    if debug:
        print(f"World4d 1: {len(times_1)} frames, time range [{times_1[0]}, {times_1[-1]}]")
        print(f"World4d 2: {len(times_2)} frames, time range [{times_2[0]}, {times_2[-1]}]")
    
    # 2. Find overlapping time range
    start_time = max(times_1[0], times_2[0])
    end_time = min(times_1[-1], times_2[-1])
    
    if start_time >= end_time:
        print("Warning: No overlapping time range between the two world4ds!")
        return {}, {}, {}
    
    if debug:
        print(f"Overlapping time range: [{start_time}, {end_time}]")
    
    # 3. Crop to overlapping range
    mask_1 = (times_1 >= start_time) & (times_1 <= end_time)
    mask_2 = (times_2 >= start_time) & (times_2 <= end_time)
    
    indices_1_cropped = [idx for idx, m in zip(indices_1, mask_1) if m]
    indices_2_cropped = [idx for idx, m in zip(indices_2, mask_2) if m]
    
    times_1_cropped = times_1[mask_1]
    times_2_cropped = times_2[mask_2]
    
    # 4. Create union of all timestamps
    fused_times = np.union1d(times_1_cropped, times_2_cropped)
    
    if debug:
        print(f"Fused timeline: {len(fused_times)} frames")
        print(f"  - {len(times_1_cropped)} original frames from world4d_1")
        print(f"  - {len(times_2_cropped)} original frames from world4d_2")
        print(f"  - {len(fused_times) - len(times_1_cropped)} frames to interpolate in world4d_1")
        print(f"  - {len(fused_times) - len(times_2_cropped)} frames to interpolate in world4d_2")
    
    # 5. Build aligned world4ds with interpolation
    global_time_start_1 = world4d_1[indices_1[0]]['global_time_start']
    global_time_start_2 = world4d_2[indices_2[0]]['global_time_start']
    
    # Create index lookup for original frames
    time_to_idx_1 = {times_1[i]: indices_1[i] for i in range(len(indices_1))}
    time_to_idx_2 = {times_2[i]: indices_2[i] for i in range(len(indices_2))}
    
    world4d1_aligned = {}
    world4d2_aligned = {}
    
    for new_idx, target_time in enumerate(tqdm(fused_times, desc="Aligning frames")):
        
        # Handle world4d_1
        if target_time in time_to_idx_1:
            orig_idx = time_to_idx_1[target_time]
            world4d1_aligned[new_idx] = _copy_frame_with_timestamp(
                world4d_1[orig_idx], target_time, global_time_start_1
            )
            world4d1_aligned[new_idx]["interpolated"] = False
        else:
            frame_before, frame_after, t = find_neighboring_frames(
                {i: world4d_1[idx] for i, idx in enumerate(indices_1_cropped)},
                times_1_cropped,
                target_time
            )
            if frame_before is not None:
                world4d1_aligned[new_idx] = interpolate_frame_data(
                    frame_before, frame_after, t, target_time, global_time_start_1
                )
            else:
                world4d1_aligned[new_idx] = {
                    "track_id": np.array([]),
                    "global_timestamp": target_time,
                }
            world4d1_aligned[new_idx]["interpolated"] = True
        
        # Handle world4d_2
        if target_time in time_to_idx_2:
            orig_idx = time_to_idx_2[target_time]
            world4d2_aligned[new_idx] = _copy_frame_with_timestamp(
                world4d_2[orig_idx], target_time, global_time_start_2
            )
            world4d2_aligned[new_idx]["interpolated"] = False
        else:
            frame_before, frame_after, t = find_neighboring_frames(
                {i: world4d_2[idx] for i, idx in enumerate(indices_2_cropped)},
                times_2_cropped,
                target_time
            )
            if frame_before is not None:
                world4d2_aligned[new_idx] = interpolate_frame_data(
                    frame_before, frame_after, t, target_time, global_time_start_2
                )
            else:
                world4d2_aligned[new_idx] = {
                    "track_id": np.array([]),
                    "global_timestamp": target_time,
                }
            world4d2_aligned[new_idx]["interpolated"] = True
    
    if len(world4d1_aligned) > 0 and len(world4d2_aligned) > 0:
        last_idx = max(world4d1_aligned.keys())
        del world4d1_aligned[last_idx]
        del world4d2_aligned[last_idx]

        del world4d1_aligned[0]
        del world4d2_aligned[0]
        
        if debug:
            print(f"Removed first and last frames to avoid boundary issues")

    # Placeholder for fused world4d - to be populated later
    fused_world4d = {}
    
    return world4d1_aligned, world4d2_aligned, fused_world4d


def get_subset_ranges(total_frames, num_subsets=3, frames_per_subset=2000):
    """
    Compute frame ranges for subsets (beginning, middle, end, etc.)
    
    Args:
        total_frames: Total number of frames in the aligned video
        num_subsets: Number of subsets to create (default 3: start, middle, end)
        frames_per_subset: Number of frames per subset (default 2000)
    
    Returns:
        List of tuples: [(start_frame, end_frame, subset_name), ...]
    """
    subsets = []
    
    if total_frames <= frames_per_subset:
        # Video is shorter than one subset - just use the whole thing
        subsets.append((1, total_frames, "full"))
        return subsets
    
    if num_subsets == 1:
        # Just take the middle
        mid = total_frames // 2
        start = max(1, mid - frames_per_subset // 2)
        end = min(total_frames, start + frames_per_subset)
        subsets.append((start, end, "middle"))
        return subsets
    
    # Calculate evenly spaced subset positions
    # For 3 subsets: start, middle, end
    # For N subsets: evenly distributed
    
    if num_subsets == 3:
        # Special case for 3: explicitly do start, middle, end
        # Start subset
        start_begin = 1
        start_end = min(frames_per_subset + 1, total_frames)
        subsets.append((start_begin, start_end, "start"))
        
        # Middle subset
        mid_center = total_frames // 2
        mid_begin = max(1, mid_center - frames_per_subset // 2)
        mid_end = min(total_frames, mid_begin + frames_per_subset)
        subsets.append((mid_begin, mid_end, "middle"))
        
        # End subset
        end_end = total_frames
        end_begin = max(1, end_end - frames_per_subset)
        subsets.append((end_begin, end_end, "end"))
    else:
        # General case: evenly distributed subsets
        available_range = total_frames - frames_per_subset
        step = available_range / (num_subsets - 1) if num_subsets > 1 else 0
        
        for i in range(num_subsets):
            start = int(1 + i * step)
            end = min(start + frames_per_subset, total_frames)
            subsets.append((start, end, f"subset_{i+1}"))
    
    return subsets


def render_subset(world4d1_fused, world4d2_fused, start_frame, end_frame, 
                  output_dir, video_title, fps=60, make_video=True, create_pdf=True):
    """
    Render frames for a subset of the video.
    
    Args:
        world4d1_fused: Aligned world4d for camera 1
        world4d2_fused: Aligned world4d for camera 2
        start_frame: Start frame index (inclusive)
        end_frame: End frame index (exclusive)
        output_dir: Output directory for frames and video
        video_title: Title for the output video
        fps: Frames per second for output video
        make_video: Whether to create video from frames
        create_pdf: Whether to create PDF contact sheet
    
    Returns:
        True if successful, False otherwise
    """
    print(f"\nRendering subset: frames {start_frame} to {end_frame}")
    print(f"  Output dir: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Make joints lists for this range
    all_processed_joints_1 = make_joints_list(world4d1_fused, start_frame, end_frame)
    all_processed_joints_2 = make_joints_list(world4d2_fused, start_frame, end_frame)
    
    visualizer = FastTennisVisualizer()
    
    # Render frames
    for i in tqdm(range(start_frame, end_frame), desc=f"Rendering {video_title}"):
        # Handle missing frames gracefully
        if i not in world4d1_fused or i not in world4d2_fused:
            continue
            
        R1 = world4d1_fused[i]['camera'][:3, :3]
        T1 = world4d1_fused[i]['camera'][:3, 3]
        R2 = world4d2_fused[i]['camera'][:3, :3]
        T2 = world4d2_fused[i]['camera'][:3, 3]
        
        # Extract timestamps
        global_ts = world4d1_fused[i].get('global_timestamp')
        rel_ts_1 = world4d1_fused[i].get('relative_timestamp')
        rel_ts_2 = world4d2_fused[i].get('relative_timestamp')
        interp_1 = world4d1_fused[i].get('interpolated', False)
        interp_2 = world4d2_fused[i].get('interpolated', False)
        
        visualizer.visualize_two_cameras_fast(
            list_of_person_joints_1=all_processed_joints_1[i - start_frame],
            list_of_person_joints_2=all_processed_joints_2[i - start_frame],
            frame_idx=i,
            R1=R1, T1=T1, camera1_label="Camera 1",
            R2=R2, T2=T2, camera2_label="Camera 2",
            output_dir=output_dir,
            dpi=100,
            global_timestamp=global_ts,
            relative_timestamp_1=rel_ts_1,
            relative_timestamp_2=rel_ts_2,
            interpolated_1=interp_1,
            interpolated_2=interp_2,
        )
    
    # Create video and PDF
    if make_video:
        create_video_from_frames(
            start_frame,
            end_frame - 1,
            delete_og_images=True,
            create_pdf=create_pdf,
            fps=fps,
            output_dir=output_dir,
            video_filename=f"{video_title}.mp4"
        )
    
    return True


# def plot_translation_l2_vs_time(world4d1_fused, world4d2_fused, output_dir, use_timestamps=False):
#     """
#     Plot L2 distance between translations from both cameras over time.
    
#     For each frame, computes the L2 distance between matching PIDs' trans_world.
#     If multiple PIDs exist, matches by PID number.
    
#     Args:
#         world4d1_fused: Aligned world4d for camera 1
#         world4d2_fused: Aligned world4d for camera 2
#         output_dir: Directory to save the plot
#         use_timestamps: If True, x-axis is time in ms; if False, x-axis is frame index
#     """
#     frames = []
#     x_values = []  # Either frame indices or timestamps
#     l2_distances_per_pid = {}  # {pid: [(x_value, l2_dist), ...]}
    
#     common_frames = sorted(set(world4d1_fused.keys()) & set(world4d2_fused.keys()))
    
#     for frame_idx in common_frames:
#         frame1 = world4d1_fused[frame_idx]
#         frame2 = world4d2_fused[frame_idx]
        
#         # Skip frames without people in either camera
#         if len(frame1.get('track_id', [])) == 0 or len(frame2.get('track_id', [])) == 0:
#             continue
        
#         # Skip frames without trans_world
#         if 'trans_world' not in frame1 or 'trans_world' not in frame2:
#             continue
        
#         # Get PIDs from both frames
#         pids1 = frame1['track_id'].numpy().astype(int)
#         pids2 = frame2['track_id'].numpy().astype(int)
        
#         # Find common PIDs (match by PID number)
#         common_pids = set(pids1) & set(pids2)
        
#         if len(common_pids) == 0:
#             continue
        
#         # Build index maps
#         idx1 = {pid: i for i, pid in enumerate(pids1)}
#         idx2 = {pid: i for i, pid in enumerate(pids2)}
        
#         # Get x-axis value
#         if use_timestamps:
#             x_val = frame1.get('global_timestamp', frame_idx)
#         else:
#             x_val = frame_idx
        
#         # Compute L2 distance for each common PID
#         for pid in common_pids:
#             trans1 = frame1['trans_world'][idx1[pid]].numpy()
#             trans2 = frame2['trans_world'][idx2[pid]].numpy()
#             l2_dist = np.linalg.norm(trans1 - trans2)
            
#             if pid not in l2_distances_per_pid:
#                 l2_distances_per_pid[pid] = []
#             l2_distances_per_pid[pid].append((x_val, l2_dist))
    
#     if len(l2_distances_per_pid) == 0:
#         print("No common frames with matching PIDs found for translation L2 plot")
#         return None, None
    
#     # Create plot
#     fig, ax = plt.subplots(figsize=(14, 6))
    
#     # Plot each PID with a different color
#     colors = plt.cm.tab10.colors
#     all_x = []
#     all_y = []
    
#     for i, (pid, data) in enumerate(sorted(l2_distances_per_pid.items())):
#         x_vals = [d[0] for d in data]
#         y_vals = [d[1] for d in data]
#         all_x.extend(x_vals)
#         all_y.extend(y_vals)
        
#         color = colors[i % len(colors)]
#         ax.plot(x_vals, y_vals, '-', linewidth=0.5, alpha=0.7, color=color, label=f'PID {pid}')
    
#     # Set axis labels
#     if use_timestamps:
#         ax.set_xlabel('Time (ms)')
#     else:
#         ax.set_xlabel('Frame Index')
#     ax.set_ylabel('Translation L2 Distance (m)')
#     ax.set_title('Translation L2 Distance')
#     ax.grid(True, alpha=0.3)
    
#     # Add statistics
#     if len(all_y) > 0:
#         mean_dist = np.mean(all_y)
#         std_dist = np.std(all_y)
#         median_dist = np.median(all_y)
#         ax.axhline(y=mean_dist, color='r', linestyle='--', linewidth=2, 
#                    label=f'Mean: {mean_dist:.3f}m')
#         ax.axhline(y=median_dist, color='purple', linestyle='-.', linewidth=2,
#                    label=f'Median: {median_dist:.3f}m')
#         ax.axhline(y=mean_dist + std_dist, color='orange', linestyle=':', linewidth=1.5)
#         ax.axhline(y=mean_dist - std_dist, color='orange', linestyle=':', linewidth=1.5,
#                    label=f'±1 Std: {std_dist:.3f}m')
    
#     ax.legend(loc='upper right')
    
#     # Save plot
#     plot_path = os.path.join(output_dir, 'translation_l2_vs_time.png')
#     plt.savefig(plot_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved translation L2 plot to {plot_path}")
#     print(f"  Mean: {mean_dist:.4f}m, Median: {median_dist:.4f}m, Std: {std_dist:.4f}m")
    
#     return all_x, all_y


# def plot_joints_l2_vs_time(world4d1_fused, world4d2_fused, output_dir, use_timestamps=False):
#     """
#     Plot L2 distance between zero-normalized joints from both cameras over time.
    
#     For each frame, normalizes joints by subtracting trans_world (root translation),
#     then computes the mean L2 distance between matching PIDs' normalized joints.
    
#     Args:
#         world4d1_fused: Aligned world4d for camera 1
#         world4d2_fused: Aligned world4d for camera 2
#         output_dir: Directory to save the plot
#         use_timestamps: If True, x-axis is time in ms; if False, x-axis is frame index
#     """
#     l2_distances_per_pid = {}  # {pid: [(x_value, mean_l2_dist), ...]}
    
#     common_frames = sorted(set(world4d1_fused.keys()) & set(world4d2_fused.keys()))
    
#     for frame_idx in common_frames:
#         frame1 = world4d1_fused[frame_idx]
#         frame2 = world4d2_fused[frame_idx]
        
#         # Skip frames without people in either camera
#         if len(frame1.get('track_id', [])) == 0 or len(frame2.get('track_id', [])) == 0:
#             continue
        
#         # Skip frames without required keys
#         if 'joints_world' not in frame1 or 'joints_world' not in frame2:
#             continue
#         if 'trans_world' not in frame1 or 'trans_world' not in frame2:
#             continue
        
#         # Get PIDs from both frames
#         pids1 = frame1['track_id'].numpy().astype(int)
#         pids2 = frame2['track_id'].numpy().astype(int)
        
#         # Find common PIDs (match by PID number)
#         common_pids = set(pids1) & set(pids2)
        
#         if len(common_pids) == 0:
#             continue
        
#         # Build index maps
#         idx1 = {pid: i for i, pid in enumerate(pids1)}
#         idx2 = {pid: i for i, pid in enumerate(pids2)}
        
#         # Get x-axis value
#         if use_timestamps:
#             x_val = frame1.get('global_timestamp', frame_idx)
#         else:
#             x_val = frame_idx
        
#         # Compute normalized joint L2 distance for each common PID
#         for pid in common_pids:
#             # Get joints and translations
#             joints1 = frame1['joints_world'][idx1[pid]].numpy()  # (25, 3)
#             joints2 = frame2['joints_world'][idx2[pid]].numpy()  # (25, 3)
#             trans1 = frame1['trans_world'][idx1[pid]].numpy()    # (3,)
#             trans2 = frame2['trans_world'][idx2[pid]].numpy()    # (3,)
            
#             # Zero-normalize joints by subtracting root translation
#             joints1_normalized = joints1 - trans1  # (25, 3)
#             joints2_normalized = joints2 - trans2  # (25, 3)
            
#             # Compute L2 distance for each joint, then take mean
#             joint_dists = np.linalg.norm(joints1_normalized - joints2_normalized, axis=1)  # (25,)
#             mean_l2_dist = np.mean(joint_dists)
            
#             if pid not in l2_distances_per_pid:
#                 l2_distances_per_pid[pid] = []
#             l2_distances_per_pid[pid].append((x_val, mean_l2_dist))
    
#     if len(l2_distances_per_pid) == 0:
#         print("No common frames with matching PIDs found for joints L2 plot")
#         return None, None
    
#     # Create plot
#     fig, ax = plt.subplots(figsize=(14, 6))
    
#     # Plot each PID with a different color
#     colors = plt.cm.tab10.colors
#     all_x = []
#     all_y = []
    
#     for i, (pid, data) in enumerate(sorted(l2_distances_per_pid.items())):
#         x_vals = [d[0] for d in data]
#         y_vals = [d[1] for d in data]
#         all_x.extend(x_vals)
#         all_y.extend(y_vals)
        
#         color = colors[i % len(colors)]
#         ax.plot(x_vals, y_vals, '-', linewidth=0.5, alpha=0.7, color=color, label=f'PID {pid}')
    
#     # Set axis labels
#     if use_timestamps:
#         ax.set_xlabel('Time (ms)')
#     else:
#         ax.set_xlabel('Frame Index')
#     ax.set_ylabel('Mean Normalized Joint L2 Distance (m)')
#     ax.set_title('Pose Agreement over time (no translation)')
#     ax.grid(True, alpha=0.3)
    
#     # Add statistics
#     if len(all_y) > 0:
#         mean_dist = np.mean(all_y)
#         std_dist = np.std(all_y)
#         median_dist = np.median(all_y)
#         ax.axhline(y=mean_dist, color='r', linestyle='--', linewidth=2,
#                    label=f'Mean: {mean_dist:.3f}m')
#         ax.axhline(y=median_dist, color='purple', linestyle='-.', linewidth=2,
#                    label=f'Median: {median_dist:.3f}m')
#         ax.axhline(y=mean_dist + std_dist, color='orange', linestyle=':', linewidth=1.5)
#         ax.axhline(y=mean_dist - std_dist, color='orange', linestyle=':', linewidth=1.5,
#                    label=f'±1 Std: {std_dist:.3f}m')
    
#     ax.legend(loc='upper right')
    
#     # Save plot
#     plot_path = os.path.join(output_dir, 'normalized_joints_l2_vs_time.png')
#     plt.savefig(plot_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved normalized joints L2 plot to {plot_path}")
#     print(f"  Mean: {mean_dist:.4f}m, Median: {median_dist:.4f}m, Std: {std_dist:.4f}m")
    
#     return all_x, all_y

def plot_translation_l2_vs_time(world4d1_fused, world4d2_fused, output_dir, title="translation_l2_vs_time", use_timestamps=False):
    """
    Plot L2 distance between translations from both cameras over time.
    
    For each frame, computes the L2 distance between people in both cameras.
    If only one person in each camera, compares them directly (ignoring PID).
    If multiple people, matches by PID number.
    Frames with no matching people are plotted as 0.
    """
    x_values = []
    l2_distances = []
    has_match = []  # Track which frames have valid matches
    
    common_frames = sorted(set(world4d1_fused.keys()) & set(world4d2_fused.keys()))
    
    frames_with_data = 0
    frames_no_match = 0
    
    for frame_idx in common_frames:
        frame1 = world4d1_fused[frame_idx]
        frame2 = world4d2_fused[frame_idx]
        
        # Get x-axis value
        if use_timestamps:
            x_val = frame1.get('global_timestamp', frame_idx)
        else:
            x_val = frame_idx
        
        x_values.append(x_val)
        
        # Check if frames have people and required data
        has_people1 = len(frame1.get('track_id', [])) > 0
        has_people2 = len(frame2.get('track_id', [])) > 0
        has_trans1 = 'trans_world' in frame1
        has_trans2 = 'trans_world' in frame2
        
        if not (has_people1 and has_people2 and has_trans1 and has_trans2):
            l2_distances.append(0)
            has_match.append(False)
            frames_no_match += 1
            continue
        
        # Get PIDs from both frames
        pids1 = frame1['track_id'].numpy().astype(int)
        pids2 = frame2['track_id'].numpy().astype(int)
        
        # If only one person in each camera, compare them directly
        if len(pids1) == 1 and len(pids2) == 1:
            trans1 = frame1['trans_world'][0].numpy()
            trans2 = frame2['trans_world'][0].numpy()
            l2_dist = np.linalg.norm(trans1 - trans2)
            
            l2_distances.append(l2_dist)
            has_match.append(True)
            frames_with_data += 1
            continue
        
        # Multiple people: try to match by PID
        common_pids = set(pids1) & set(pids2)
        
        if len(common_pids) == 0:
            l2_distances.append(0)
            has_match.append(False)
            frames_no_match += 1
            continue
        
        # Build index maps
        idx1 = {pid: i for i, pid in enumerate(pids1)}
        idx2 = {pid: i for i, pid in enumerate(pids2)}
        
        # Compute mean L2 distance across all common PIDs
        distances = []
        for pid in common_pids:
            trans1 = frame1['trans_world'][idx1[pid]].numpy()
            trans2 = frame2['trans_world'][idx2[pid]].numpy()
            distances.append(np.linalg.norm(trans1 - trans2))
        
        l2_distances.append(np.mean(distances))
        has_match.append(True)
        frames_with_data += 1
    
    print(f"Translation L2 plot stats:")
    print(f"  Total frames: {len(common_frames)}")
    print(f"  Frames with data: {frames_with_data}")
    print(f"  Frames without match (plotted as 0): {frames_no_match}")
    
    # Convert to numpy arrays
    x_values = np.array(x_values)
    l2_distances = np.array(l2_distances)
    has_match = np.array(has_match)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot frames with no match as gray
    ax.scatter(x_values[~has_match], l2_distances[~has_match], 
               s=1, alpha=0.3, color='gray', label='No match (0)')
    
    # Plot frames with match as blue
    ax.scatter(x_values[has_match], l2_distances[has_match], 
               s=1, alpha=0.5, color='blue', label='Has match')
    
    # Set axis labels
    if use_timestamps:
        ax.set_xlabel('Time (ms)')
    else:
        ax.set_xlabel('Frame Index')
    ax.set_ylabel('Translation L2 Distance (m)')
    ax.set_title(f'Translation L2 Distance ({frames_with_data}/{len(common_frames)} frames with data)')
    ax.grid(True, alpha=0.3)
    
    # Add statistics (only for frames with data)
    if frames_with_data > 0:
        valid_distances = l2_distances[has_match]
        mean_dist = np.mean(valid_distances)
        std_dist = np.std(valid_distances)
        median_dist = np.median(valid_distances)
        ax.axhline(y=mean_dist, color='r', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_dist:.3f}m')
        ax.axhline(y=median_dist, color='purple', linestyle='-.', linewidth=2,
                   label=f'Median: {median_dist:.3f}m')
        ax.axhline(y=mean_dist + std_dist, color='orange', linestyle=':', linewidth=1.5)
        ax.axhline(y=mean_dist - std_dist, color='orange', linestyle=':', linewidth=1.5,
                   label=f'±1 Std: {std_dist:.3f}m')
        
        print(f"  Mean: {mean_dist:.4f}m, Median: {median_dist:.4f}m, Std: {std_dist:.4f}m")
    
    ax.legend(loc='upper right')
    
    # Save plot
    plot_path = os.path.join(output_dir, f'{title}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved translation L2 plot to {plot_path}")
    
    return x_values, l2_distances, has_match


def plot_joints_l2_vs_time(world4d1_fused, world4d2_fused, output_dir, title="normalized_joints_l2_vs_time", use_timestamps=False):
    """
    Plot L2 distance between zero-normalized joints from both cameras over time.
    
    For each frame, normalizes joints by subtracting trans_world (root translation),
    then computes the mean L2 distance between people in both cameras.
    If only one person in each camera, compares them directly (ignoring PID).
    If multiple people, matches by PID number.
    Frames with no matching people are plotted as 0.
    """
    x_values = []
    l2_distances = []
    has_match = []  # Track which frames have valid matches
    
    common_frames = sorted(set(world4d1_fused.keys()) & set(world4d2_fused.keys()))
    
    frames_with_data = 0
    frames_no_match = 0
    
    for frame_idx in common_frames:
        frame1 = world4d1_fused[frame_idx]
        frame2 = world4d2_fused[frame_idx]
        
        # Get x-axis value
        if use_timestamps:
            x_val = frame1.get('global_timestamp', frame_idx)
        else:
            x_val = frame_idx
        
        x_values.append(x_val)
        
        # Check if frames have people and required data
        has_people1 = len(frame1.get('track_id', [])) > 0
        has_people2 = len(frame2.get('track_id', [])) > 0
        has_joints1 = 'joints_world' in frame1
        has_joints2 = 'joints_world' in frame2
        has_trans1 = 'trans_world' in frame1
        has_trans2 = 'trans_world' in frame2
        
        if not (has_people1 and has_people2 and has_joints1 and has_joints2 and has_trans1 and has_trans2):
            l2_distances.append(0)
            has_match.append(False)
            frames_no_match += 1
            continue
        
        # Get PIDs from both frames
        pids1 = frame1['track_id'].numpy().astype(int)
        pids2 = frame2['track_id'].numpy().astype(int)
        
        # If only one person in each camera, compare them directly
        if len(pids1) == 1 and len(pids2) == 1:
            joints1 = frame1['joints_world'][0].numpy()
            joints2 = frame2['joints_world'][0].numpy()
            trans1 = frame1['trans_world'][0].numpy()
            trans2 = frame2['trans_world'][0].numpy()
            
            # Zero-normalize joints
            joints1_normalized = joints1 - trans1
            joints2_normalized = joints2 - trans2
            
            # Compute mean L2 across all joints
            joint_dists = np.linalg.norm(joints1_normalized - joints2_normalized, axis=1)
            mean_l2_dist = np.mean(joint_dists)
            
            l2_distances.append(mean_l2_dist)
            has_match.append(True)
            frames_with_data += 1
            continue
        
        # Multiple people: try to match by PID
        common_pids = set(pids1) & set(pids2)
        
        if len(common_pids) == 0:
            l2_distances.append(0)
            has_match.append(False)
            frames_no_match += 1
            continue
        
        # Build index maps
        idx1 = {pid: i for i, pid in enumerate(pids1)}
        idx2 = {pid: i for i, pid in enumerate(pids2)}
        
        # Compute mean normalized joint L2 distance across all common PIDs
        all_joint_dists = []
        for pid in common_pids:
            joints1 = frame1['joints_world'][idx1[pid]].numpy()
            joints2 = frame2['joints_world'][idx2[pid]].numpy()
            trans1 = frame1['trans_world'][idx1[pid]].numpy()
            trans2 = frame2['trans_world'][idx2[pid]].numpy()
            
            joints1_normalized = joints1 - trans1
            joints2_normalized = joints2 - trans2
            
            joint_dists = np.linalg.norm(joints1_normalized - joints2_normalized, axis=1)
            all_joint_dists.append(np.mean(joint_dists))
        
        l2_distances.append(np.mean(all_joint_dists))
        has_match.append(True)
        frames_with_data += 1
    
    print(f"Normalized joints L2 plot stats:")
    print(f"  Total frames: {len(common_frames)}")
    print(f"  Frames with data: {frames_with_data}")
    print(f"  Frames without match (plotted as 0): {frames_no_match}")
    
    # Convert to numpy arrays
    x_values = np.array(x_values)
    l2_distances = np.array(l2_distances)
    has_match = np.array(has_match)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot frames with no match as gray
    ax.scatter(x_values[~has_match], l2_distances[~has_match], 
               s=1, alpha=0.3, color='gray', label='No match (0)')
    
    # Plot frames with match as green
    ax.scatter(x_values[has_match], l2_distances[has_match], 
               s=1, alpha=0.5, color='green', label='Has match')
    
    # Set axis labels
    if use_timestamps:
        ax.set_xlabel('Time (ms)')
    else:
        ax.set_xlabel('Frame Index')
    ax.set_ylabel('Mean Normalized Joint L2 Distance (m)')
    ax.set_title(f'Pose Agreement (no translation) ({frames_with_data}/{len(common_frames)} frames with data)')
    ax.grid(True, alpha=0.3)
    
    # Add statistics (only for frames with data)
    if frames_with_data > 0:
        valid_distances = l2_distances[has_match]
        mean_dist = np.mean(valid_distances)
        std_dist = np.std(valid_distances)
        median_dist = np.median(valid_distances)
        ax.axhline(y=mean_dist, color='r', linestyle='--', linewidth=2,
                   label=f'Mean: {mean_dist:.3f}m')
        ax.axhline(y=median_dist, color='purple', linestyle='-.', linewidth=2,
                   label=f'Median: {median_dist:.3f}m')
        ax.axhline(y=mean_dist + std_dist, color='orange', linestyle=':', linewidth=1.5)
        ax.axhline(y=mean_dist - std_dist, color='orange', linestyle=':', linewidth=1.5,
                   label=f'±1 Std: {std_dist:.3f}m')
        
        print(f"  Mean: {mean_dist:.4f}m, Median: {median_dist:.4f}m, Std: {std_dist:.4f}m")
    
    ax.legend(loc='upper right')
    
    # Save plot
    plot_path = os.path.join(output_dir, f'{title}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved normalized joints L2 plot to {plot_path}")
    
    return x_values, l2_distances, has_match

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--world4d_path_1", 
                        type=str, 
                        default="results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/world_fuse.pkl", 
                        required=False,
                        help="Path to results.pkl")
    parser.add_argument("--world4d_path_2", 
                        type=str,
                        default="results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/world_fuse.pkl", 
                        required=False,
                        help="Path to results.pkl")
    
    parser.add_argument("--output_dir", type=str, default="temp_frames/jan_7/test_fusion", help="Temp frames output directory")
    parser.add_argument("--video_title", type=str, default="test_fusion", help="Title of the saved .mp4 file")
    
    parser.add_argument("--start", type=int, default=None, help="Optional start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="Optional end frame (exclusive)")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps")
    
    parser.add_argument("--make_video", action='store_true', default=False, help="Whether to create video after generating frames")
    
    # Subset analysis options
    parser.add_argument("--full_video", action='store_true', default=False, help="Process the full video (warning: slow for long videos)")
    parser.add_argument("--num_subsets", type=int, default=3, help="Number of subsets to analyze (default: 3 = start, middle, end)")
    parser.add_argument("--frames_per_subset", type=int, default=2000, help="Number of frames per subset (default: 2000)")
    parser.add_argument("--use_subsets", action='store_true', default=False, help="Generate analysis plots")
    
    # Plot options
    parser.add_argument("--make_plots", action='store_true', default=False, help="Generate analysis plots")
    parser.add_argument("--use_timestamps", action='store_true', default=False, help="Use timestamps (ms) for x-axis instead of frame index")

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )

    args = parser.parse_args()

    # Load world4d files
    print(f"Loading world4d files...")
    world4d1 = joblib.load(args.world4d_path_1)
    world4d2 = joblib.load(args.world4d_path_2)
    
    # Check for cached aligned world4ds
    cropped_world4d1_path = os.path.join(args.output_dir, "cropped_world4d1.pkl")
    cropped_world4d2_path = os.path.join(args.output_dir, "cropped_world4d2.pkl")

    if not args.force:
        if os.path.exists(cropped_world4d1_path) and os.path.exists(cropped_world4d2_path):
            print(f"Loading cached aligned world4ds...")
            world4d1_fused = joblib.load(cropped_world4d1_path)
            world4d2_fused = joblib.load(cropped_world4d2_path)
        else:
            print(f"Aligning world4ds by timestamp...")
            world4d1_fused, world4d2_fused, _ = combine_world4ds(world4d1, world4d2, debug=True)
            os.makedirs(args.output_dir, exist_ok=True)
            print(f"Saving aligned world4ds...")
            joblib.dump(world4d1_fused, cropped_world4d1_path)
            joblib.dump(world4d2_fused, cropped_world4d2_path)
    else:
        world4d1_fused, world4d2_fused, _ = combine_world4ds(world4d1, world4d2, debug=True)
    
    total_frames = len(world4d1_fused)
    print(f"\nTotal aligned frames: {total_frames}")
    print(f"Duration: {total_frames / args.fps:.1f} seconds at {args.fps} fps")
    
    # Generate analysis plots
    if args.make_plots:
        print("\n" + "="*60)
        print("Generating analysis plots...")
        print("="*60)
        plot_translation_l2_vs_time(world4d1_fused, world4d2_fused, args.output_dir, 
                                     use_timestamps=args.use_timestamps)
        plot_joints_l2_vs_time(world4d1_fused, world4d2_fused, args.output_dir,
                               use_timestamps=args.use_timestamps)
    
    print(world4d1[0]['relative_timestamp'], world4d2[0]['relative_timestamp'])
    
    # Process full video if requested
    if args.full_video:
        print("\n" + "="*60)
        print("Processing FULL video")
        print("="*60)
        
        start_frame = 1 if args.start is None else max(1, args.start)
        end_frame = total_frames if args.end is None else min(total_frames, args.end)
        
        render_subset(
            world4d1_fused, world4d2_fused,
            start_frame, end_frame,
            output_dir=args.output_dir,
            video_title=f"{args.video_title}_full",
            fps=args.fps,
            make_video=args.make_video,
            create_pdf=True
        )
    
    # Process subsets
    if args.use_subsets:
        print("\n" + "="*60)
        print(f"Processing {args.num_subsets} subsets ({args.frames_per_subset} frames each)")
        print("="*60)
        
        subsets = get_subset_ranges(total_frames, args.num_subsets, args.frames_per_subset)
        
        for start_frame, end_frame, subset_name in subsets:
            subset_output_dir = os.path.join(args.output_dir, f"subset_{subset_name}")
            subset_video_title = f"{args.video_title}_{subset_name}"
            
            print(f"\n--- Subset: {subset_name} (frames {start_frame}-{end_frame}) ---")
            
            render_subset(
                world4d1_fused, world4d2_fused,
                start_frame, end_frame,
                output_dir=subset_output_dir,
                video_title=subset_video_title,
                fps=args.fps,
                make_video=args.make_video,
                create_pdf=True
            )
    
    print("\n" + "="*60)
    print("Processing complete!")
    print("="*60)
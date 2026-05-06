import argparse
import joblib
import os
from tqdm import tqdm
import pdb

from utils.video_creation_utils import create_video_from_frames
from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer

"""

############################################# video 1: #############################################
python visualization_scripts/visualize_processed_world4d.py \
--world4d_path results/10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021/world_fuse_full.pkl \
--video_title "10_16_2025_16_48_47_000_court5_E_1_17_24_36_021_results_fused_test" \
--output_dir temp_frames/jan_6/test_world_fuse_full_10_16_2025_16_48_47_000_court5_E_1_17_24_36_021 \
--fps 60

############################################# video 2: #############################################
python visualization_scripts/visualize_processed_world4d.py \
--world4d_path results/10_16_2025_16_51_court2/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583/world_fuse_test.pkl \
--video_title "10_16_2025_16_48_33_000_court5_E_1_17_38_10_583_results_fused_test" \
--output_dir temp_frames/jan_6/test_with_pid_remap_10_16_2025_16_48_33_000_court5_E_1_17_38_10_583 \
--fps 60

############################################# video N: #############################################
python visualization_scripts/visualize_processed_world4d.py \
--world4d_path results/09_11_2025_16_30_court6/09_11_2025_16_50_38_000_court6_NW_1_16_53_51_501/world_fuse.pkl \
--video_title "10_16_2025_16_48_33_000_court5_E_1_17_38_10_583_results_fused_test" \
--output_dir temp_frames/jan_7/test_09_11_2025_16_50_38_000_court6_NW_1_16_53_51_501 \
--fps 60

"""

def make_joints_list(world4d, start_frame, end_frame):
    pbar = tqdm(range(start_frame, end_frame), 
                desc="Processing frames",
                unit="frame")
    all_processed_joints = []
    for i in pbar:
        # Handle missing frames or frames without people
        if i not in world4d:
            all_processed_joints.append([])
            continue
            
        frame_data = world4d[i]
        
        # Check if frame has joints_world
        if 'joints_world' not in frame_data:
            all_processed_joints.append([])
            continue
        
        joints_i = frame_data['joints_world']  # N, 25, 3 tensor
        
        # Convert to list of arrays (one per person)
        if hasattr(joints_i, 'shape') and len(joints_i.shape) > 0 and joints_i.shape[0] > 0:
            # Split along N dimension into list of (25, 3) arrays
            joints_list = [joints_i[j].numpy() for j in range(joints_i.shape[0])]
        else:
            joints_list = []
        
        all_processed_joints.append(joints_list)

    return all_processed_joints

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--world4d_path", 
                        type=str, 
                        default="results/forward_run/forwards2/results.pkl", 
                        required=False,
                        help="Path to results.pkl")
    parser.add_argument(f"--video_title", type=str, default="", help="Title of the saved .mp4 file")
    parser.add_argument("--start", type=int, default=None, help="Optional start frame (inclusive)")
    parser.add_argument("--end", type=int, default=None, help="Optional end frame (exclusive)")
    parser.add_argument("--fps", type=int, default=60, help="Output video fps")
    parser.add_argument("--output_dir", type=str, default="temp_frames", help="Temp frames output directory")
    parser.add_argument("--make_video", action='store_true', default=False, help="Whether to create video after generating frames")
    args = parser.parse_args()

    world4d = joblib.load(args.world4d_path)
    total_frames = len(world4d)

    # compute start/end from CLI or from world4d
    start_frame = 0 if args.start is None else max(0, args.start)
    end_frame = total_frames if args.end is None else min(total_frames, args.end)

    all_processed_joints = make_joints_list(world4d, start_frame, end_frame)

    visualizer = FastTennisVisualizer()
    os.makedirs(args.output_dir, exist_ok=True)

    for i in range(start_frame, end_frame):
        visualizer.visualize_camera_with_keypoints(
            list_of_person_joints=all_processed_joints[i - start_frame],
            frame_idx=i,
            R=world4d[i]['camera'][:3, :3],
            T=world4d[i]['camera'][:3, 3],
            output_dir=args.output_dir ,
            dpi=100
        )
    
    # Create the video
    if args.make_video:
        create_video_from_frames(
            start_frame,
            end_frame - 1,
            fps=args.fps,
            output_dir=args.output_dir,
            video_filename=f"{args.video_title}.mp4"
        )

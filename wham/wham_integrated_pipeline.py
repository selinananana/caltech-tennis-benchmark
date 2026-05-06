import os
import subprocess
import argparse
import json
import joblib
import numpy as np
import torch
import time
from pathlib import Path

# --- STRICT ADHERENCE: IMPORTING DIRECTLY FROM YOUR SCRIPTS ---
try:
    # Exact logic from your provided trans_pure.py
    from trans_pure import transform_points
    # Exact logic from your provided process.py
    from process import process_transformed_wham_to_world4d_multiperson, smplx
except ImportError:
    print("Error: Ensure trans_pure.py and process.py are in the directory.")

def get_video_info(video_path):
    """Retrieves total frames and rounds FPS to the nearest 10."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", 
           "-show_entries", "stream=nb_frames,avg_frame_rate", 
           "-of", "csv=p=0", video_path]
    try:
        output = subprocess.check_output(cmd).decode().strip().split(',')
        val1, val2 = output[0], output[1]
        if '/' in val1:
            fps_raw, total_frames = eval(val1), int(val2)
        else:
            fps_raw, total_frames = eval(val2), int(val1)
        fps = int(round(fps_raw / 10.0)) * 10
    except:
        count_cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                     "-show_entries", "stream=nb_read_packets,avg_frame_rate", 
                     "-of", "csv=p=0", video_path]
        output = subprocess.check_output(count_cmd).decode().strip().split(',')
        fps_raw = eval(output[0]) if '/' in output[0] else eval(output[1])
        total_frames = int(output[1]) if '/' in output[0] else int(output[0])
        fps = int(round(fps_raw / 10.0)) * 10
    return total_frames, fps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--folder_name", required=True)
    parser.add_argument("--num_people", type=int, default=2)
    parser.add_argument("--wham_path", default="/home/xxr/WHAM/demo.py")
    parser.add_argument("--smpl_dir", default="/home/xxr/caltech-tennis-benchmark/GVHMR_4/inputs/checkpoints/body_models")
    args = parser.parse_args()

    # Path Setup
    video_path = Path(args.video).resolve()
    video_name = video_path.stem
    results_root = Path(f"/home/xxr/l2/caltech-tennis-benchmark/wham/results/{video_name}")
    results_root.mkdir(parents=True, exist_ok=True)
    
    # Metadata Resolution
    calib_json = Path(f"/home/xxr/calibration_results/{args.folder_name}/{video_name}/frame_first/frame_first_court_annotations_calibration.json")
    ts_npy = Path(f"/home/xxr/timestamps/{args.folder_name}/{video_name}_timestamps.npy")
    
    total_frames, fps = get_video_info(str(video_path))
    chunk_size, overlap = 500, 250
    step = chunk_size - overlap #
    num_chunks = int(np.ceil((total_frames - overlap) / step))

    # --- SAFETY CHECK: PRINT CHUNKING SCHEME ---
    print("\n" + "="*60)
    print(f"VIDEO: {video_name} | TOTAL FRAMES: {total_frames} | FPS: {fps}")
    print(f"Scheme: {chunk_size} frames, {overlap} overlap -> Step: {step}")
    print("-" * 60)
    for i in range(num_chunks):
        s_frame = i * step
        e_frame = min(s_frame + chunk_size, total_frames)
        s_idx = i * step # start_idx for timestamp slicing
        print(f"chunk{i:03d}: Frames {s_frame:05d}-{e_frame-1:05d} | Timestamp Start Idx: {s_idx}")
    print("="*60 + "\nStarting in 5 seconds...")
    time.sleep(5)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    smpl_model = smplx.create(model_path=args.smpl_dir, model_type='smpl', gender='neutral').to(device)

    # Resolve Camera Parameters STRICTLY from JSON
    with open(calib_json) as f:
        c_data = json.load(f)
    R_c2w, t_c2w = np.array(c_data["R_c2w"]), np.array(c_data["t_c2w"])
    cam_mat = np.array(c_data["Rt_c2w"] + [[0, 0, 0, 1]])

    for i in range(num_chunks):
        start_frame = i * step
        start_idx = i * step # Match GVHMR start_idx logic
        end_frame = min(start_frame + chunk_size, total_frames)
        chunk_name = f"chunk{i:03d}"
        chunk_dir = results_root / chunk_name
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_video = chunk_dir / f"{chunk_name}.mp4"

        print(f"\n--- Processing {chunk_name} (Global Index: {start_frame}) ---")

        # 1. Split Video Chunk
        if not chunk_video.exists():
            subprocess.run(["ffmpeg", "-y", "-ss", str(start_frame/fps), "-i", str(video_path), 
                            "-v", str((end_frame-start_frame)), "-c:v", "libx264", 
                            "-crf", "18", "-preset", "veryfast", str(chunk_video)], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        # 2. WHAM Inference
        wham_root = Path(args.wham_path).parent
        subprocess.run(["python", args.wham_path, "--video", str(chunk_video), 
                        "--estimate_local_only", "--output_pth", str(chunk_dir), "--save_pkl"], 
                       cwd=str(wham_root))

        wham_pkl = chunk_dir / chunk_name / "wham_output.pkl"
        world_coords_pkl = chunk_dir / "wham_output_world_coords.pkl"
        
        if wham_pkl.exists():
            # 3. Rigid Transformation
            data = joblib.load(wham_pkl)
            transformed_data = {}
            sorted_ids = sorted(data.keys(), key=lambda k: len(data[k]['frame_ids']), reverse=True)
            top_ids = sorted_ids[:args.num_people]

            for t_id in top_ids:
                track_data = data[t_id]
                if 'pose' not in track_data: continue #
                world_trans = transform_points(track_data['trans'], R_c2w, t_c2w)
                v_local_full = track_data['verts'] + track_data['trans'][:, np.newaxis, :]
                world_verts = transform_points(v_local_full.reshape(-1, 3), R_c2w, t_c2w).reshape(v_local_full.shape)
                transformed_data[t_id] = {
                    'frame_ids': track_data['frame_ids'], 'world_trans': world_trans, 
                    'world_verts': world_verts, 'pose': track_data['pose'], 'betas': track_data['betas']
                }
            joblib.dump(transformed_data, world_coords_pkl)

            # 4. Joint Regression with synced start_idx
            current_world4d = process_transformed_wham_to_world4d_multiperson(
                world_coords_pkl, ts_npy, smpl_model, device, start_frame_idx=start_idx
            )

            # 5. Save Final Chunk PKL
            chunk_save_path = results_root / f"{chunk_name}.pkl"
            # Keys must be li + start_frame to match original video indices
            adjusted_world4d = { (li + start_frame): {**fd, "camera": cam_mat} for li, fd in current_world4d.items() }
            joblib.dump(adjusted_world4d, chunk_save_path)
            print(f"  Result saved: {chunk_save_path}")

if __name__ == "__main__":
    main()

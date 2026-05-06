"""
CLI entry point for the tennis court Viser visualisation.

Example usage (run from the prompthmr/ directory):

    # Fused pkl only (joint clouds for per-camera, SMPL-X mesh for fused)
    python court_visualization/run_court_viser.py \\
        --world4d_fused_path temp_frames/march_5/prompthmr_calib_video/world4d_fused.pkl \\
        --center_rgb_frame 50 \\
        --snippet_size 100

    # With per-camera SMPL-X meshes and RGB thumbnails in frustums
    python court_visualization/run_court_viser.py \\
        --world4d_fused_path  temp_frames/march_5/prompthmr_calib_video/world4d_fused.pkl \\
        --world4d_cam_paths   results/cam1_folder/cam1_file/world_fuse.pkl \\
                              results/cam2_folder/cam2_file/world_fuse.pkl \\
        --video_paths         /path/to/cam1_video.MOV /path/to/cam2_video.MOV \\
        --center_rgb_frame 50 \\
        --snippet_size 100

    python court_visualization/run_court_viser.py \
        --world4d_fused_path  temp_frames/march_17/phmr_mini_two_camera_fusion/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world4d_fused.pkl \
        --world4d_cam_paths   /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998/world_fuse.pkl \
                              /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world_fuse.pkl \
        --video_paths         /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998.MOV  /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV \
        --center_rgb_frame 25491 \
        --snippet_size 100

    python court_visualization/run_court_viser.py \
        --world4d_fused_path  /mnt/datasets/temp_frames/apr_18/gvhmr/01_28_2026_19_00_ath/world4d_fused.pkl \
        --world4d_cam_paths   /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935/world4d_fused.pkl \
                              /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905/world4d_fused.pkl \
        --video_paths         /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935.MOV  /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905.MOV \
        --center_rgb_frame 30800 \
        --snippet_size 200 \
        --frame_subsample 4

    ######### LUIS VIDEO #########
    python court_visualization/run_court_viser.py \
        --world4d_fused_path /mnt/datasets/temp_frames/apr_18/gvhmr/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935__01_28_2026_19_49_52_000_court1_X_4_20_17_00_905/world4d_fused.pkl \
        --world4d_cam_paths   /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935/world4d_fused.pkl \
                              /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905/world4d_fused.pkl \
        --video_paths         /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_29_000_court1_X_2_20_17_09_935.MOV  \
                              /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_52_000_court1_X_4_20_17_00_905.MOV \
        --center_rgb_frame 41800 \
        --snippet_size 900 \
        --frame_subsample 4 \
        --port 8082

    ######### ILONA VIDEO #########
    python court_visualization/run_court_viser.py \
        --world4d_fused_path /mnt/datasets/temp_frames/apr_18/prompthmr/01_28_2026_19_00_ath/01_28_2026_19_49_34_000_court1_X_1_20_17_12_816__01_28_2026_19_49_56_000_court1_X_3_20_17_04_878/world4d_fused.pkl \
        --world4d_cam_paths   /mnt/datasets/calten_evals/prompthmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_34_000_court1_X_1_20_17_12_816/world_fuse.pkl \
                              /mnt/datasets/calten_evals/prompthmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_56_000_court1_X_3_20_17_04_878/world_fuse.pkl \
        --video_paths         /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_34_000_court1_X_1_20_17_12_816.MOV  \
                              /mnt/datasets/tennis_dataset/full_dataset/01_28_2026_19_00_ath/01_28_2026_19_49_56_000_court1_X_3_20_17_04_878.MOV \
        --center_rgb_frame 13253 \
        --snippet_size 900 \
        --frame_subsample 4 \
        --port 8082


    ######## FIG 1 VIDEO ########
    python court_visualization/run_court_viser.py \
        --world4d_fused_path /mnt/datasets/temp_frames/apr_27/prompthmr/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world4d_fused.pkl \
        --world4d_cam_paths   /mnt/datasets/calten_evals/prompthmr_results/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998/world_fuse.pkl \
                              /mnt/datasets/calten_evals/prompthmr_results/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world_fuse.pkl \
        --video_paths         /mnt/datasets/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998.MOV  \
                              /mnt/datasets/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV \
        --center_rgb_frame 24920 \
        --snippet_size 900 \
        --frame_subsample 4 \
        --port 8082

    python court_visualization/run_court_viser.py \
        --world4d_fused_path /mnt/datasets/temp_frames/apr_27/prompthmr/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world4d_fused.pkl \
        --world4d_cam_paths   /mnt/datasets/calten_evals/prompthmr_results/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998/world_fuse.pkl \
                              /mnt/datasets/calten_evals/prompthmr_results/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world_fuse.pkl \
        --video_paths         /mnt/datasets/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998.MOV  \
                              /mnt/datasets/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV \
        --center_rgb_frame 50000 \
        --snippet_size 900 \
        --frame_subsample 4 \
        --port 8082
    
    
"""


MODEL_COLORS = {
    '0-10': '#9ebfe2',  # green
    '10-20':'#d38d78',  # blue
    '20-30': '#cbd0af',  # green
    '30-40': '#61642b',  # blue
    '40-50':     '#d97066',  # orange
    '50-60':      "#e0bd72",  # red
    '60-70':     '#b4c4ad',  # purple
    '70-80':      "#cdc77f",  # red
    '80-90':     '#936a2f',  # purple
    '90-100': '#481f1f' # brown
}

import sys
import os
from typing import Optional
import tyro
import joblib
import torch


def main(
    world4d_fused_path: str,
    center_rgb_frame: int = 0,
    snippet_size: int = 100,
    world4d_cam_paths: Optional[list[str]] = None,
    video_paths: Optional[list[str]] = None,
    video_base_dir: Optional[str] = None,
    img_max_size: int = 640,
    port: int = 8080,
    shift_floor_down: bool = False,
    model_type: str = "smplx",
    frame_subsample: int = 1,
    show_fused: bool = False,
):
    """
    Launch an interactive Viser visualisation of a world4d_fused.pkl file.

    Parameters
    ----------
    world4d_fused_path:
        Path to the world4d_fused.pkl produced by the two-camera or multi-align
        temporal calibration script.
    center_rgb_frame:
        Original RGB frame index from camera 1 around which to centre the snippet.
        The snippet key whose og_rgb_frame_1 is closest to this value is used.
        Falls back to the middle of the file if no og_rgb_frame_1 values are found.
    snippet_size:
        How many consecutive frames to load (default 100).
    world4d_cam_paths:
        Optional list of per-camera world_fuse.pkl paths (one per camera, in the
        same order as camera_1, camera_2, … in the fused pkl).  Required to show
        per-camera meshes; if omitted only the fused mesh is shown.
    video_paths:
        Explicit list of video file paths for RGB thumbnails in camera frustums,
        one per camera in camera order (e.g. cam1.MOV cam2.MOV).  Takes priority
        over og_video_path + video_base_dir resolution.
    video_base_dir:
        Fallback base directory prepended to og_video_path_N stored in the pkl
        when resolving video files.  Ignored when video_paths is provided.
    img_max_size:
        Longest edge in pixels for RGB thumbnails shown in frustums (default 320).
    port:
        TCP port for the Viser web server (default 8080).
    shift_floor_down:
        If True, shift all meshes so the global minimum vertex Z across the
        snippet lands exactly on Z=0 (the court floor).  Useful when estimated
        poses float above or sink below the court surface.
    model_type:
        Body model to use: "smplx" (default, 55-joint) or "smpl" (24-joint,
        e.g. for WHAM outputs).
    frame_subsample:
        Only visualize every Nth frame from the snippet (default 1 = all frames).
        E.g. 2 shows every other frame, 5 shows every 5th frame.
    show_fused:
        If True, pre-compute and render the fused SMPL-X mesh (purple). Off by
        default — pass --show_fused to enable.
    """

    # Make sure the repo root is importable
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parent    = os.path.abspath(os.path.join(repo_root, ".."))
    for p in (repo_root, parent):
        if p not in sys.path:
            sys.path.insert(0, p)

    print(f"Loading {world4d_fused_path} …")
    world4d_fused = joblib.load(world4d_fused_path)
    print(f"  {len(world4d_fused)} total frames in file.")

    all_keys = sorted(world4d_fused.keys())

    # Find the sorted-key index whose og_rgb_frame_1 is closest to center_rgb_frame
    center_frame = len(all_keys) // 2  # fallback
    best_dist = float("inf")
    for i, fk in enumerate(all_keys):
        rgb_idx = world4d_fused[fk].get("og_rgb_frame_1")
        if rgb_idx is not None:
            dist = abs(int(rgb_idx) - center_rgb_frame)
            if dist < best_dist:
                best_dist = dist
                center_frame = i
    if best_dist == float("inf"):
        print(f"No og_rgb_frame_1 found in any frame – centering at middle ({center_frame}).")
    else:
        print(f"  center_rgb_frame={center_rgb_frame} → snippet key index {center_frame} "
              f"(og_rgb_frame_1={world4d_fused[all_keys[center_frame]].get('og_rgb_frame_1')}).")

    # Load optional per-camera world4d pkls
    world4d_cam_list = None
    if world4d_cam_paths:
        world4d_cam_list = []
        for p in world4d_cam_paths:
            print(f"Loading per-camera pkl: {p} …")
            world4d_cam_list.append(joblib.load(p))

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    from court_visualization.tennis_court_viser import TennisCourtViserVisualizer

    vis = TennisCourtViserVisualizer(
        world4d_fused=world4d_fused,
        center_frame=center_frame,
        snippet_size=snippet_size,
        world4d_cam_list=world4d_cam_list,
        model_type=model_type,
        device=device,
        port=port,
        video_paths=video_paths,
        video_base_dir=video_base_dir,
        img_max_size=img_max_size,
        shift_floor_down=shift_floor_down,
        frame_subsample=frame_subsample,
        show_fused=show_fused,
    )
    vis.run()


if __name__ == "__main__":
    tyro.cli(main)

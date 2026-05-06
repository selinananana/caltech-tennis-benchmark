"""
CLI entry point for the tennis court Viser visualisation using post-calibration
aligned pkl files (w1_aligned.pkl, w2_aligned.pkl, …) produced by the two-camera
or multi-align temporal calibration scripts.

Unlike run_court_viser.py (which expects a world4d_fused.pkl), this script takes
the per-camera aligned files directly.  It builds a synthetic merged timeline
from them and visualises per-camera meshes in their respective camera colours.
There is no fused (purple) mesh since no fusion has been run at this stage.

Example usage (run from the prompthmr/ directory):

    python court_visualization/run_court_viser_post_calib.py \
        --aligned_paths \
            temp_frames/march_17/phmr_mini_two_camera_fusion/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/w1_aligned.pkl \
            temp_frames/march_17/phmr_mini_two_camera_fusion/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/w2_aligned.pkl \
        --video_paths \
            /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998.MOV \
            /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV \
        --center_rgb_frame 25491 \
        --snippet_size 500

    python court_visualization/run_court_viser_post_calib.py \
        --world4d_fused_path  temp_frames/march_17/phmr_mini_two_camera_fusion/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998__01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world4d_fused.pkl \
        --world4d_cam_paths   /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998/world_fuse.pkl \
                              /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610/world_fuse.pkl \
        --video_paths         /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_2_E_01_18_20_30_998.MOV  /Volumes/ilona_seagate/tennis_dataset/full_dataset/01_23_2026_17_00_court2/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV \
        --center_rgb_frame 25491 \
        --snippet_size 500
"""

import sys
import os
from typing import Optional
import tyro
import joblib
import torch
import numpy as np


def _build_ts_lookup(world4d: dict) -> dict:
    """Return {global_timestamp: frame_key} for a world4d dict."""
    lut = {}
    for fk, fd in world4d.items():
        ts = fd.get("global_timestamp")
        if ts is not None:
            lut[float(ts)] = fk
    return lut


def build_merged_world4d(aligned_dicts: list[dict]) -> dict:
    """
    Build a synthetic world4d_fused-like dict from N per-camera aligned dicts.

    Uses camera 1 (aligned_dicts[0]) as the primary timeline.
    For each frame key in camera 1 the corresponding frames from cameras 2..N
    are located by nearest-timestamp matching and their camera matrix,
    RGB-frame index, K_calib, and video-path fields are injected with the
    camera-indexed suffix expected by TennisCourtViserVisualizer.
    """
    w1 = aligned_dicts[0]

    # Build sorted timestamp arrays once per extra camera (not per frame)
    extra_cams = []  # list of (world4d_dict, sorted_ts_arr, ts→fk_dict)
    for wd in aligned_dicts[1:]:
        lut = _build_ts_lookup(wd)
        ts_arr = np.array(sorted(lut.keys()), dtype=np.float64)
        extra_cams.append((wd, ts_arr, lut))

    TOL_S = 0.200  # 200 ms in seconds

    merged = {}
    for fk in sorted(w1.keys()):
        frame1 = w1[fk]
        merged_frame = dict(frame1)  # copy all of camera 1's fields

        # Rename camera-1 fields to the multi-camera convention
        merged_frame["camera_1"]        = frame1.get("camera", np.eye(4))
        merged_frame["og_rgb_frame_1"]  = frame1.get("og_rgb_frame")
        merged_frame["og_video_path_1"] = frame1.get("og_video_path")
        if "K_calib" in frame1:
            merged_frame["K_calib_1"]   = frame1["K_calib"]

        # Inject fields from cameras 2..N
        target_ts = frame1.get("global_timestamp")
        if target_ts is not None:
            target_ts = float(target_ts)
            for c_idx, (wd, ts_arr, lut) in enumerate(extra_cams, start=2):
                if len(ts_arr) == 0:
                    continue
                idx = int(np.searchsorted(ts_arr, target_ts))
                # check both neighbours
                best_fk = None
                best_dist = np.inf
                for j in (idx - 1, idx):
                    if 0 <= j < len(ts_arr) and abs(ts_arr[j] - target_ts) < best_dist:
                        best_dist = abs(ts_arr[j] - target_ts)
                        best_fk = lut[ts_arr[j]]
                if best_dist <= TOL_S:
                    fc = wd[best_fk]
                    merged_frame[f"camera_{c_idx}"]        = fc.get("camera", np.eye(4))
                    merged_frame[f"og_rgb_frame_{c_idx}"]  = fc.get("og_rgb_frame")
                    merged_frame[f"og_video_path_{c_idx}"] = fc.get("og_video_path")
                    if "K_calib" in fc:
                        merged_frame[f"K_calib_{c_idx}"]   = fc["K_calib"]

        merged[fk] = merged_frame

    return merged


def main(
    aligned_paths: list[str],
    center_rgb_frame: int = 0,
    snippet_size: int = 100,
    video_paths: Optional[list[str]] = None,
    video_base_dir: Optional[str] = None,
    img_max_size: int = 640,
    port: int = 8080,
    shift_floor_down: bool = False,
    model_type: str = "smplx",
    frame_subsample: int = 1,
):
    """
    Launch an interactive Viser visualisation from post-calibration aligned pkl files.

    Parameters
    ----------
    aligned_paths:
        List of per-camera aligned pkl paths (w1_aligned.pkl, w2_aligned.pkl, …)
        in camera order.  Camera 1 is used as the primary timeline.
    center_rgb_frame:
        Original RGB frame index from camera 1 around which to centre the snippet.
        The snippet key whose og_rgb_frame is closest to this value is used.
    snippet_size:
        How many consecutive frames to load (default 100).
    video_paths:
        Explicit list of video file paths for RGB thumbnails in camera frustums,
        one per camera in the same order as aligned_paths.  Takes priority over
        og_video_path stored in the aligned pkls.
    video_base_dir:
        Fallback base directory prepended to og_video_path when resolving video
        files.  Ignored when video_paths is provided.
    img_max_size:
        Longest edge in pixels for RGB thumbnails shown in frustums (default 640).
    port:
        TCP port for the Viser web server (default 8080).
    shift_floor_down:
        If True, shift all meshes so the global minimum vertex Z across the
        snippet lands exactly on Z=0 (the court floor).
    model_type:
        Body model to use: "smplx" (default) or "smpl".
    frame_subsample:
        Only visualize every Nth frame from the snippet (default 1 = all frames).
    """

    # Make sure the repo root is importable
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parent    = os.path.abspath(os.path.join(repo_root, ".."))
    for p in (repo_root, parent):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Load camera 1 to find snippet range, then load remaining cameras
    print(f"Loading camera 1 aligned pkl: {aligned_paths[0]} …")
    w1 = joblib.load(aligned_paths[0])
    print(f"  {len(w1)} frames.")

    # Find the snippet center and key range using only w1 (no full merge yet)
    all_keys = sorted(w1.keys())
    center_frame = len(all_keys) // 2  # fallback
    best_dist = float("inf")
    for i, fk in enumerate(all_keys):
        rgb_idx = w1[fk].get("og_rgb_frame")
        if rgb_idx is not None:
            dist = abs(int(rgb_idx) - center_rgb_frame)
            if dist < best_dist:
                best_dist = dist
                center_frame = i
    if best_dist == float("inf"):
        print(f"No og_rgb_frame found in camera 1 – centering at middle ({center_frame}).")
    else:
        print(f"  center_rgb_frame={center_rgb_frame} → snippet key index {center_frame} "
              f"(og_rgb_frame={w1[all_keys[center_frame]].get('og_rgb_frame')}).")

    # Compute snippet key slice
    half  = snippet_size // 2
    start = max(0, center_frame - half)
    end   = min(len(all_keys), start + snippet_size)
    if end - start < snippet_size:
        start = max(0, end - snippet_size)
    snippet_keys = all_keys[start:end]

    # Load remaining cameras
    aligned_dicts = [w1]
    for i, p in enumerate(aligned_paths[1:], start=2):
        print(f"Loading camera {i} aligned pkl: {p} …")
        wd = joblib.load(p)
        print(f"  {len(wd)} frames.")
        aligned_dicts.append(wd)

    # Build merged world4d only for the snippet frames
    print(f"Building merged timeline for {len(snippet_keys)} snippet frames…")
    snippet_w1 = {fk: w1[fk] for fk in snippet_keys}
    world4d_merged = build_merged_world4d([snippet_w1] + aligned_dicts[1:])
    print(f"  {len(world4d_merged)} merged frames.")

    # Recompute center_frame relative to the (now smaller) merged dict
    all_keys    = sorted(world4d_merged.keys())
    center_frame = len(all_keys) // 2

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
        world4d_fused=world4d_merged,
        center_frame=center_frame,
        snippet_size=snippet_size,
        world4d_cam_list=aligned_dicts,
        model_type=model_type,
        device=device,
        port=port,
        video_paths=video_paths,
        video_base_dir=video_base_dir,
        img_max_size=img_max_size,
        shift_floor_down=shift_floor_down,
        frame_subsample=frame_subsample,
    )
    vis.run()


if __name__ == "__main__":
    tyro.cli(main)

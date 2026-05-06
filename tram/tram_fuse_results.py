#!/usr/bin/env python3
"""
tram_fuse_results.py

python tram_fuse_results.py \
    --folder_name 01_28_2026_16_30_ath \
    --video_name 01_28_2026_14_45_29_000_court1_X_1_15_24_31_473 \
    --smpl_dir /Users/ilonademler/Documents/research/human_motion/PromptHMR/data/body_models \
    --force

Process TRAM results (camera.npy + hps/hps_track_*.npy) into PromptHMR-compatible world4d format.

Pipeline per video:
  1. Load camera.npy -> world_cam_R (T,3,3), world_cam_T (T,3)  [SLAM cam-to-world]
  2. Load all hps/hps_track_*.npy -> per-track pred_rotmat, pred_shape, pred_trans
  3. Transform camera-space pred_trans -> court space:
       trans_court = R_c2w @ (world_cam_R[t] @ pred_trans_cam + world_cam_T[t]) + t_c2w
  4. Run SMPL forward pass with court-space global_orient + transl -> vertices (N,6890,3)
  5. Apply SMPL J_regressor -> 24 body joints in court space
  6. Remap SMPL 24 joints -> 25-joint PromptHMR convention
  7. Attach timestamps and build world4d dict (keyed by global frame index)
  8. Save as world4d_fused.pkl

For a static camera:  world_cam_R[t] = I,  world_cam_T[t] = 0  for all t,
so the SLAM world space equals camera space and the only active transform is R_c2w/t_c2w.

TRAM output format expected:
  <video_dir>/
      camera.npy          -> dict with world_cam_R, world_cam_T, img_focal, img_center
      hps/
          hps_track_0.npy -> dict with pred_rotmat (T,24,3,3), pred_shape (T,10),
                                       pred_trans (T,1,3), frame (T,), img_focal, img_center
          hps_track_1.npy
          ...

Paths (overridable via CLI):
  TRAM results:  --tram_results_root  (default: /Volumes/ilona_seagate/tennis_dataset/tram_results/results)
  Timestamps:    --dataset_root       (default: /Volumes/ilona_seagate/tennis_dataset/full_dataset)
  Calibration:   --calib_root         (default: <repo>/camera_pose_recovery/calibration_results)
  Output:        world4d_fused.pkl in <tram_results_root>/<folder_name>/<video_name>/
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_REPO_ROOT    = Path(__file__).resolve().parents[1]
_TRAM_ROOT    = Path("/Volumes/ilona_seagate/tennis_dataset/tram_results/results")
_DATASET_ROOT = Path("/Volumes/ilona_seagate/tennis_dataset/full_dataset")
_CALIB_ROOT   = _REPO_ROOT / "camera_pose_recovery" / "calibration_results"
_CALIB_FILE   = "frame_first_court_annotations_calibration.json"
_TOP_N_TRACKS = 2

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def transform_points(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply rigid transform: R (3×3), t (3,) to points (N,3)."""
    return (R @ points.T).T + t


def rotmat_to_aa(rotmat: torch.Tensor) -> torch.Tensor:
    """
    Rotation matrix (..., 3, 3) -> axis-angle (..., 3).
    Tries pytorch3d first, then falls back to scipy.
    """
    try:
        from pytorch3d.transforms import matrix_to_axis_angle
        return matrix_to_axis_angle(rotmat)
    except ImportError:
        pass
    from scipy.spatial.transform import Rotation
    shape  = rotmat.shape[:-2]
    R_np   = rotmat.cpu().numpy().reshape(-1, 3, 3)
    aa_np  = Rotation.from_matrix(R_np).as_rotvec()
    return torch.tensor(aa_np, dtype=rotmat.dtype, device=rotmat.device).reshape(*shape, 3)


# ---------------------------------------------------------------------------
# SMPL 24 -> PromptHMR 25-joint remapping  (identical to wham_fuse_results.py)
# ---------------------------------------------------------------------------

def smpl24_to_phmr25(joints_24: torch.Tensor) -> torch.Tensor:
    """
    Map SMPL 24-joint output to PromptHMR 25-joint convention.
    joints_24: (24, 3) -> returns (25, 3)
    """
    j = torch.zeros((25, 3), dtype=joints_24.dtype)
    # Face / head
    j[0]  = joints_24[15]   # Nose  <- Head
    j[1]  = joints_24[12]   # Neck
    j[15] = joints_24[15]   # R-Eye <- Head
    j[16] = joints_24[15]   # L-Eye <- Head
    j[17] = joints_24[15]   # R-Ear <- Head
    j[18] = joints_24[15]   # L-Ear <- Head
    # Upper body
    j[2]  = joints_24[17]   # R-Shoulder
    j[3]  = joints_24[19]   # R-Elbow
    j[4]  = joints_24[21]   # R-Wrist
    j[5]  = joints_24[16]   # L-Shoulder
    j[6]  = joints_24[18]   # L-Elbow
    j[7]  = joints_24[20]   # L-Wrist
    # Lower body
    j[8]  = joints_24[0]    # Pelvis
    j[9]  = joints_24[2]    # R-Hip
    j[10] = joints_24[5]    # R-Knee
    j[11] = joints_24[8]    # R-Ankle
    j[12] = joints_24[1]    # L-Hip
    j[13] = joints_24[4]    # L-Knee
    j[14] = joints_24[7]    # L-Ankle
    # Feet (approximate)
    j[19] = joints_24[10]   # L-BigToe
    j[20] = joints_24[7]    # L-Pinky  (approx via L-Ankle)
    j[21] = joints_24[7]    # L-Heel   (approx via L-Ankle)
    j[22] = joints_24[11]   # R-BigToe
    j[23] = joints_24[8]    # R-Pinky  (approx via R-Ankle)
    j[24] = joints_24[8]    # R-Heel   (approx via R-Ankle)
    return j


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_video(
    tram_dir:       Path,
    timestamps_sec: np.ndarray,
    R_c2w:          np.ndarray,
    t_c2w:          np.ndarray,
    j_regressor:    torch.Tensor,
    smpl_model,
    device:         str,
    K_calib:        np.ndarray = None,
    og_video_path:  str = None,
    top_n:          int = _TOP_N_TRACKS,
) -> dict:
    """
    Build a world4d dict from TRAM's camera.npy + hps/hps_track_*.npy.

    Returns:
        world4d dict keyed by global frame index (= frame value in HPS file).
    """
    # ── Load camera trajectory ────────────────────────────────────────────
    camera_path = tram_dir / "camera.npy"
    if not camera_path.exists():
        raise FileNotFoundError(f"camera.npy not found in {tram_dir}")

    cam_data = np.load(camera_path, allow_pickle=True).item()
    world_cam_R_all = torch.tensor(
        np.array(cam_data["world_cam_R"], dtype=np.float32))   # (T_cam, 3, 3)
    world_cam_T_all = torch.tensor(
        np.array(cam_data["world_cam_T"], dtype=np.float32))   # (T_cam, 3)
    T_cam = world_cam_R_all.shape[0]

    # Detect static camera (identity rotation, zero translation)
    is_static = (
        torch.allclose(world_cam_R_all,
                       torch.eye(3).unsqueeze(0).expand(T_cam, -1, -1),
                       atol=1e-4)
        and torch.allclose(world_cam_T_all, torch.zeros(T_cam, 3), atol=1e-4)
    )
    if is_static:
        print("      camera.npy: static camera detected (identity/zero)")
    else:
        print(f"      camera.npy: moving camera, {T_cam} frames")

    # ── Load HPS tracks ───────────────────────────────────────────────────
    hps_dir = tram_dir / "hps"
    if not hps_dir.exists():
        raise FileNotFoundError(f"hps/ directory not found in {tram_dir}")

    hps_files = sorted(hps_dir.glob("hps_track_*.npy"))
    if not hps_files:
        raise FileNotFoundError(f"No hps_track_*.npy found in {hps_dir}")

    # Keep top-N tracks by track length
    tracks = []
    for hps_f in hps_files:
        hps = np.load(hps_f, allow_pickle=True).item()
        frame_arr = hps["frame"]
        n_frames = len(frame_arr) if hasattr(frame_arr, "__len__") else 1
        tracks.append((n_frames, hps_f, hps))
    tracks.sort(key=lambda x: x[0], reverse=True)
    tracks = tracks[:top_n]
    print(f"      tracks ({len(tracks)}): {[t[1].name for t in tracks]}")

    # ── Per-frame collection ──────────────────────────────────────────────
    frame_to_people = defaultdict(list)

    for _, hps_f, hps in tracks:
        # Parse track id from filename hps_track_N.npy
        track_id = int(hps_f.stem.split("_")[-1])

        frame_ids   = np.array(hps["frame"],        dtype=int).flatten()      # (T,)
        pred_rotmat = np.array(hps["pred_rotmat"],   dtype=np.float32)         # (T, 24, 3, 3)
        pred_shape  = np.array(hps["pred_shape"],    dtype=np.float32)         # (T, 10)
        pred_trans  = np.array(hps["pred_trans"],    dtype=np.float32)         # (T, 1, 3) or (T, 3)
        pred_trans  = pred_trans.reshape(len(frame_ids), 3)                    # (T, 3)

        for t, frame_idx in enumerate(frame_ids):
            frame_idx = int(frame_idx)

            # SLAM cam-to-world for this frame (clamp to valid range)
            f_safe = min(frame_idx, T_cam - 1)
            R_slam = world_cam_R_all[f_safe].numpy()   # (3, 3)
            T_slam = world_cam_T_all[f_safe].numpy()   # (3,)

            # Camera -> SLAM world -> tennis-court world
            trans_cam_t  = pred_trans[t]                              # (3,)
            trans_slam   = R_slam @ trans_cam_t + T_slam              # (3,)
            trans_court  = R_c2w  @ trans_slam  + t_c2w               # (3,)

            # Global orientation in court space:
            #   R_court = R_c2w @ R_slam @ R_global_cam
            rot_global_cam   = pred_rotmat[t, 0]                      # (3, 3)
            rot_global_court = R_c2w @ R_slam @ rot_global_cam        # (3, 3)

            frame_to_people[frame_idx].append({
                "track_id":         track_id,
                "rotmat":           pred_rotmat[t],          # (24, 3, 3) camera-space
                "rot_global_court": rot_global_court,        # (3, 3) court-space
                "shape":            pred_shape[t],           # (10,)
                "trans_cam":        trans_cam_t,             # (3,) camera
                "trans_court":      trans_court,             # (3,) court
            })

    # ── Build world4d frame by frame ─────────────────────────────────────
    start_time = float(timestamps_sec[0]) if len(timestamps_sec) > 0 else 0.0
    world4d    = {}

    for frame_idx in tqdm(sorted(frame_to_people.keys()),
                          desc="  Building world4d", leave=False):
        if frame_idx >= len(timestamps_sec):
            continue

        people = sorted(frame_to_people[frame_idx], key=lambda p: p["track_id"])
        if not people:
            continue
        N = len(people)

        track_ids        = np.array([p["track_id"]          for p in people])
        rot_global_court = np.stack([p["rot_global_court"]  for p in people])  # (N, 3, 3)
        rotmat           = np.stack([p["rotmat"]            for p in people])  # (N, 24, 3, 3)
        shape            = np.stack([p["shape"]             for p in people])  # (N, 10)
        trans_cam        = np.stack([p["trans_cam"]         for p in people])  # (N, 3)
        trans_court      = np.stack([p["trans_court"]       for p in people])  # (N, 3)

        # ── SMPL forward pass in court space ─────────────────────────────
        # global_orient = rot_global_court,  body_pose = rotmat[:, 1:],
        # transl        = trans_court
        rot_global_t = torch.tensor(rot_global_court, dtype=torch.float32,
                                    device=device)                              # (N, 3, 3)
        body_pose_t  = torch.tensor(rotmat[:, 1:],    dtype=torch.float32,
                                    device=device)                              # (N, 23, 3, 3)
        shape_t      = torch.tensor(shape,            dtype=torch.float32,
                                    device=device)                              # (N, 10)
        trans_t      = torch.tensor(trans_court,      dtype=torch.float32,
                                    device=device)                              # (N, 3)

        with torch.no_grad():
            smpl_out     = smpl_model(
                global_orient = rot_global_t.reshape(N, 1, 3, 3),
                body_pose     = body_pose_t,
                betas         = shape_t,
                transl        = trans_t,
            )
            verts_court  = smpl_out.vertices.cpu()                             # (N, 6890, 3)

        # ── J_regressor -> 24 joints ──────────────────────────────────────
        verts_dev = verts_court.to(device)
        with torch.no_grad():
            joints_24 = torch.matmul(j_regressor,
                                     verts_dev.permute(0, 2, 1)
                                     ).permute(0, 2, 1).cpu()                  # (N, 24, 3)

        # ── Remap to 25-joint convention ──────────────────────────────────
        joints_25 = torch.stack([smpl24_to_phmr25(joints_24[i])
                                 for i in range(N)])                           # (N, 25, 3)

        # ── Axis-angle pose for storage ───────────────────────────────────
        # Camera-space pose: convert all 24 joints' rotmats to axis-angle
        rotmat_flat  = torch.tensor(rotmat.reshape(N * 24, 3, 3),
                                    dtype=torch.float32)
        pose_aa_cam  = rotmat_to_aa(rotmat_flat).reshape(N, 24, 3)             # (N, 24, 3)

        # Court-space pose: same as camera-space but global orient replaced
        pose_aa_court         = pose_aa_cam.clone()
        rot_global_aa         = rotmat_to_aa(
            torch.tensor(rot_global_court, dtype=torch.float32)
        )                                                                       # (N, 3)
        pose_aa_court[:, 0]   = rot_global_aa

        current_ts = float(timestamps_sec[frame_idx])

        world4d[frame_idx] = {
            # ── pose ───────────────────────────────────────────────────────
            "pose":               pose_aa_cam,                                  # (N, 24, 3) cam
            "pose_world":         pose_aa_court,                                # (N, 24, 3) court
            # ── shape ──────────────────────────────────────────────────────
            "shape":              torch.tensor(shape,       dtype=torch.float32),  # (N, 10)
            # ── translation  (both set to court, matching wham_fuse_results) ─
            "trans":              torch.tensor(trans_court, dtype=torch.float32),  # (N, 3)
            "trans_world":        torch.tensor(trans_court, dtype=torch.float32),  # (N, 3)
            # ── joints (both set to court) ─────────────────────────────────
            "joints":             joints_25,                                    # (N, 25, 3)
            "joints_world":       joints_25,                                    # (N, 25, 3)
            # ── identifiers ────────────────────────────────────────────────
            "track_id":           torch.tensor(track_ids),                     # (N,)
            # ── camera (placeholder; patched after return) ─────────────────
            "camera":             np.eye(4),
            "K_calib":            K_calib,
            "K":                  K_calib,
            # ── timestamps ─────────────────────────────────────────────────
            "global_timestamp":   current_ts,
            "relative_timestamp": current_ts - start_time,
            "global_time_start":  start_time,
            # ── metadata ───────────────────────────────────────────────────
            "og_rgb_frame":       frame_idx,
            "og_video_path":      og_video_path,
        }

    return world4d


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert TRAM results (camera.npy + hps/) into world4d format."
    )
    parser.add_argument("--folder_name",       required=True,
                        help="Session folder, e.g. 10_16_2025_16_00_court5")
    parser.add_argument("--video_name",        required=True,
                        help="Video name, e.g. 10_16_2025_16_00_court5_overhead")
    parser.add_argument("--tram_results_root", type=Path, default=_TRAM_ROOT,
                        help="Root of TRAM results dirs (default: %(default)s)")
    parser.add_argument("--dataset_root",      type=Path, default=_DATASET_ROOT,
                        help="Root of full dataset (for timestamps)")
    parser.add_argument("--calib_root",        type=Path, default=_CALIB_ROOT,
                        help="Root of calibration results")
    parser.add_argument("--smpl_dir",          type=Path, required=True,
                        help="Path to SMPL body model directory "
                             "(must contain smpl/SMPL_NEUTRAL.pkl or similar)")
    parser.add_argument("--top_n_tracks",      type=int,  default=_TOP_N_TRACKS,
                        help="Keep top-N longest tracks (default: %(default)s)")
    parser.add_argument("--device",            default=None,
                        help="cuda or cpu (default: auto-detect)")
    parser.add_argument("--force",             action="store_true",
                        help="Recompute even if output already exists")
    parser.add_argument("--out_filename",      default="world4d_fused.pkl",
                        help="Output filename (default: %(default)s)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Paths ──────────────────────────────────────────────────────────────
    video_dir = args.tram_results_root / args.folder_name / args.video_name
    if not video_dir.is_dir():
        sys.exit(f"TRAM results dir not found: {video_dir}")

    ts_path = (args.dataset_root / args.folder_name
               / f"{args.video_name}_timestamps.npy")
    if not ts_path.exists():
        sys.exit(f"Timestamps not found: {ts_path}")

    calib_path = (args.calib_root / args.folder_name / args.video_name
                  / "frame_first" / _CALIB_FILE)
    if not calib_path.exists():
        sys.exit(f"Calibration JSON not found: {calib_path}")

    out_path = video_dir / args.out_filename
    if out_path.exists() and not args.force:
        print(f"Already exists: {out_path}. Use --force to recompute.")
        return

    # ── Timestamps ─────────────────────────────────────────────────────────
    ts_ms  = np.load(ts_path, allow_pickle=True).astype(np.float64)
    ts_sec = ts_ms / 1000.0
    print(f"Loaded {len(ts_sec)} timestamps from {ts_path.name}")

    # ── Calibration ────────────────────────────────────────────────────────
    with open(calib_path) as f:
        calib = json.load(f)
    R_c2w   = np.array(calib["R_c2w"],   dtype=np.float64)   # (3, 3)
    t_c2w   = np.array(calib["t_c2w"],   dtype=np.float64)   # (3,)
    K_calib = np.array(calib["K"],       dtype=np.float64)   # (3, 3)
    cam_mat = np.array(calib["Rt_c2w"] + [[0, 0, 0, 1]], dtype=np.float64)  # (4, 4)
    og_video_path = f"{args.folder_name}/{args.video_name}"
    print(f"Calibration loaded: {calib_path.name}")

    # ── SMPL model ─────────────────────────────────────────────────────────
    try:
        import smplx
    except ImportError:
        sys.exit("smplx not installed. Run: pip install smplx")

    print(f"Loading SMPL from {args.smpl_dir} ...")
    smpl_model  = smplx.create(str(args.smpl_dir), model_type="smpl",
                                gender="neutral").to(device)
    j_regressor = smpl_model.J_regressor.to(device)   # (24, 6890)

    # ── Process ────────────────────────────────────────────────────────────
    print(f"\nProcessing {og_video_path} ...")
    try:
        world4d = process_video(
            tram_dir       = video_dir,
            timestamps_sec = ts_sec,
            R_c2w          = R_c2w,
            t_c2w          = t_c2w,
            j_regressor    = j_regressor,
            smpl_model     = smpl_model,
            device         = device,
            K_calib        = K_calib,
            og_video_path  = og_video_path,
            top_n          = args.top_n_tracks,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(f"Failed to process: {e}")

    # Patch in the real camera matrix for every frame
    for fd in world4d.values():
        fd["camera"] = cam_mat

    # ── Save ───────────────────────────────────────────────────────────────
    joblib.dump(world4d, out_path)
    print(f"\nSaved {len(world4d)} frames -> {out_path}")


if __name__ == "__main__":
    main()

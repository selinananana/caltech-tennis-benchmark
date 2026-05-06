#!/usr/bin/env python3
"""
wham_fuse_results.py

python wham_fuse_results.py \
    --folder_name 01_28_2026_16_30_ath \
    --video_name 01_28_2026_14_45_29_000_court1_X_1_15_24_31_473\
    --smpl_dir /Users/ilonademler/Documents/research/human_motion/PromptHMR/data/body_models \
    --force

python wham_fuse_results.py \
    --folder_name 10_16_2025_16_00_court5 \
    --video_name 10_16_2025_16_48_33_000_court5_E_1_17_38_10_583\
    --smpl_dir /Users/ilonademler/Documents/research/human_motion/PromptHMR/data/body_models \
    --force

Process and fuse WHAM results_{start}_{end}.pkl files into PromptHMR-compatible world4d format.

Pipeline per chunk:
  1. Load WHAM subject-indexed results (pose, trans, betas, frame_ids)
     Note: verts are NOT stored in pkl (stripped by cleanup_wham_results.sh to save disk).
  2. Recompute verts on-the-fly via SMPL forward pass (pose + betas), discarded after use.
  3. Apply SMPL J_regressor to posed verts -> 24 camera-space joints (no trans).
  4. Add depth-corrected trans, transform joints to court space via R_c2w / t_c2w.
  5. Remap SMPL 24 joints -> 25-joint PromptHMR convention.
  6. Attach timestamps and build world4d dict (keyed by global frame index)
Then fuse all chunk world4d dicts into a single world4d_fused.pkl.

Usage (on HPC or local):
  python wham_fuse_results.py \\
      --folder_name 10_16_2025_16_00_court5 \\
      --video_name  10_16_2025_16_00_court5_overhead \\
      --smpl_dir    /path/to/body_models

Paths (overridable via CLI):
  WHAM results:  --wham_results_root  (default: /Volumes/ilona_seagate/tennis_dataset/wham_results/results)
  Timestamps:    --dataset_root       (default: /Volumes/ilona_seagate/tennis_dataset/full_dataset)
  Calibration:   --calib_root         (default: <repo>/camera_pose_recovery/calibration_results)
  Output:        world4d_fused.pkl in <wham_results_root>/<folder_name>/<video_name>/
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm import tqdm

import pdb

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_REPO_ROOT    = Path(__file__).resolve().parents[1]
_WHAM_ROOT    = Path("/Volumes/ilona_seagate/tennis_dataset/wham_results/results")
_DATASET_ROOT = Path("/Volumes/ilona_seagate/tennis_dataset/full_dataset")
_CALIB_ROOT   = _REPO_ROOT / "camera_pose_recovery" / "calibration_results"
_CALIB_FILE   = "frame_first_court_annotations_calibration.json"
_TOP_N_TRACKS = 2

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def transform_points(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply rigid transform: R (3×3), t (3,) -> (N,3)."""
    return (R @ points.T).T + t


# ---------------------------------------------------------------------------
# SMPL 24 -> PromptHMR 25-joint remapping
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
    j[20] = joints_24[7]    # L-Pinky  (Approx via L-Ankle)
    j[21] = joints_24[7]    # L-Heel   (Approx via L-Ankle)
    j[22] = joints_24[11]   # R-BigToe
    j[23] = joints_24[8]    # R-Pinky  (Approx via R-Ankle)
    j[24] = joints_24[8]    # R-Heel   (Approx via R-Ankle)
    return j


# ---------------------------------------------------------------------------
# Per-chunk processing
# ---------------------------------------------------------------------------

def depth_correct_trans(local_trans: np.ndarray,
                        K_wham: np.ndarray,
                        K_calib: np.ndarray) -> np.ndarray:
    """
    Correct WHAM's depth estimate using the focal-length-ratio method.

    WHAM assumes focal length = sqrt(W^2 + H^2), which may differ from the
    true calibration focal length.  This mirrors fuse_results.py lines 481-492:

      1. Project root to 2D using WHAM's K (K_wham).
      2. Scale Z by  f_x_calib / f_x_wham.
      3. Ray-cast back to 3D using the true calibration K (K_calib).
    """
    uvw = K_wham @ local_trans
    u, v = uvw[0] / uvw[2], uvw[1] / uvw[2]

    z_new = local_trans[2] * (K_calib[0, 0] / K_wham[0, 0])
    x_new = (u - K_calib[0, 2]) * z_new / K_calib[0, 0]
    y_new = (v - K_calib[1, 2]) * z_new / K_calib[1, 1]
    return np.array([x_new, y_new, z_new], dtype=np.float64)


def process_chunk(wham_pkl: Path,
                  start_frame: int,
                  timestamps_sec: np.ndarray,
                  R_c2w: np.ndarray,
                  t_c2w: np.ndarray,
                  smpl_model,
                  device: str,
                  K_calib: np.ndarray = None,
                  K_wham: np.ndarray = None,
                  og_video_path: str = None,
                  top_n: int = _TOP_N_TRACKS) -> dict:
    """
    Build a world4d dict for one WHAM chunk PKL.

    WHAM PKL format: results[track_id] = {
        'pose':        (T, 72)     # axis-angle, camera coords
        'trans':       (T, 3)      # translation, camera coords
        'pose_world':  (T, 72)     # axis-angle, WHAM world coords (not court)
        'trans_world': (T, 3)      # translation, WHAM world coords (not court)
        'betas':       (T, 10)
        'frame_ids':   (T,)        # 0-based local frame indices within chunk
        # Note: 'verts' key has been stripped to save disk space.
    }

    Returns:
        world4d dict keyed by global frame index (= local_frame + start_frame)
    """
    # pdb.set_trace()
    data = joblib.load(wham_pkl)
    

    # Keep top-N tracks by track length
    top_ids = sorted(data.keys(),
                     key=lambda k: len(data[k]["frame_ids"]),
                     reverse=True)[:top_n]
    print(f"      tracks: {top_ids}")

    # Build fast lookup: local_frame_id -> array index, per track
    track_lookup = {}
    for tid in top_ids:
        fids = list(int(f) for f in data[tid]["frame_ids"])
        track_lookup[tid] = {fid: idx for idx, fid in enumerate(fids)}

    max_local = max(
        int(max(data[tid]["frame_ids"])) for tid in top_ids
        if len(data[tid]["frame_ids"]) > 0
    )
    num_frames_chunk = max_local + 1

    start_time = float(timestamps_sec[0]) if len(timestamps_sec) > 0 else 0.0
    world4d = {}

    for local_i in range(num_frames_chunk):
        global_i = local_i + start_frame
        if global_i >= len(timestamps_sec):
            break
        current_ts = float(timestamps_sec[global_i])

        frame_poses, frame_poses_w, frame_shapes = [], [], []
        frame_trans_w, frame_joints, frame_pids  = [], [], []

        for tid in top_ids:
            lut = track_lookup[tid]
            if local_i not in lut:
                continue
            idx   = lut[local_i]
            track = data[tid]

            # Camera-space arrays
            local_trans = np.array(track["trans"][idx], dtype=np.float64)    # (3,)
            pose_cam    = track["pose"][idx]                                   # (72,)
            pose_w      = track["pose_world"][idx]                             # (72,) WHAM world
            betas       = track["betas"][idx]                                  # (10,)

            # Depth correction: WHAM assumed f_wham = sqrt(W^2+H^2) when computing trans.
            # Correct depth by scaling Z and ray-casting with K_calib.
            if K_wham is not None and K_calib is not None:
                trans_corrected = depth_correct_trans(local_trans, K_wham, K_calib)
            else:
                trans_corrected = local_trans

            t_world = transform_points(trans_corrected[np.newaxis], R_c2w, t_c2w)[0]  # (3,)

            # Recompute verts on-the-fly via SMPL forward pass (verts not stored in pkl).
            # Apply J_regressor to posed verts to get joints in local camera space (no trans).
            # Since J_reg rows sum to 1: J_reg @ (verts + trans) = J_reg @ verts + trans,
            # so we add trans_corrected after regression and before the world transform.
            pose_t  = torch.tensor(pose_cam, dtype=torch.float32, device=device).unsqueeze(0)
            betas_t = torch.tensor(betas,    dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                smpl_out = smpl_model(
                    global_orient=pose_t[:, :3],
                    body_pose=pose_t[:, 3:],
                    betas=betas_t,
                )                                                              # verts: (1, 6890, 3)
                joints_local = torch.matmul(
                    smpl_model.J_regressor, smpl_out.vertices[0]
                ).cpu().numpy()                                                # (24, 3), no trans

            joints_cam  = joints_local + trans_corrected[np.newaxis, :]       # (24, 3) cam + trans
            joints_24   = torch.tensor(
                transform_points(joints_cam, R_c2w, t_c2w), dtype=torch.float32
            )                                                                  # (24, 3) court
            joints_25 = smpl24_to_phmr25(joints_24)                           # (25, 3)

            frame_poses.append(torch.tensor(pose_cam, dtype=torch.float32))   # (72,)
            frame_poses_w.append(torch.tensor(pose_w,  dtype=torch.float32))  # (72,)
            frame_shapes.append(torch.tensor(betas,    dtype=torch.float32))  # (10,)
            frame_trans_w.append(torch.tensor(t_world, dtype=torch.float32))  # (3,)
            frame_joints.append(joints_25)                                     # (25, 3)
            frame_pids.append(tid)

        if not frame_pids:
            continue

        world4d[global_i] = {
            "pose":               torch.stack(frame_poses),    # (N, 72) cam
            "pose_world":         torch.stack(frame_poses_w),  # (N, 72) WHAM world
            "shape":              torch.stack(frame_shapes),   # (N, 10)
            "trans":              torch.stack(frame_trans_w),  # (N, 3)  court
            "trans_world":        torch.stack(frame_trans_w),  # (N, 3)  court
            "joints":             torch.stack(frame_joints),   # (N, 25, 3) court
            "joints_world":       torch.stack(frame_joints),   # (N, 25, 3) court
            "track_id":           torch.tensor(frame_pids),    # (N,)
            "camera":             np.eye(4),                   # placeholder; patched after
            "K_calib":            K_calib,                     # (3, 3) court calibration intrinsics
            "K":                  K_calib,                     # alias (matches fuse_results.py)
            "global_timestamp":   current_ts,
            "relative_timestamp": current_ts - start_time,
            "global_time_start":  start_time,
            "og_rgb_frame":       global_i,
            "og_video_path":      og_video_path,
            "chunk_start":        start_frame,
        }

    return world4d


# ---------------------------------------------------------------------------
# Chunk fusion (adapted from wham_postprocess.py)
# ---------------------------------------------------------------------------

def _get_max_pid(w: dict) -> int:
    m = -1
    for fd in w.values():
        if len(fd.get("track_id", [])) > 0:
            m = max(m, int(fd["track_id"].max()))
    return m


def _get_all_pids(w: dict) -> set:
    pids = set()
    for fd in w.values():
        if len(fd.get("track_id", [])) > 0:
            pids.update(fd["track_id"].numpy().astype(int).tolist())
    return pids


def _get_pid_ordering(full: dict, curr: dict,
                      threshold: float = 2.0, min_overlap: int = 5) -> dict:
    overlap_frames = sorted(set(full.keys()) & set(curr.keys()))
    if len(overlap_frames) < min_overlap:
        return {}

    def collect(w, frames):
        obs = {}
        for f in frames:
            fd = w[f]
            if len(fd.get("track_id", [])) == 0:
                continue
            for i, tid in enumerate(fd["track_id"].numpy().astype(int)):
                obs.setdefault(tid, {})[f] = fd["trans_world"][i].numpy()
        return obs

    full_obs = collect(full, overlap_frames)
    curr_obs = collect(curr, overlap_frames)

    candidates = []
    for cp, cf in curr_obs.items():
        for fp, ff in full_obs.items():
            common = set(cf) & set(ff)
            if len(common) < min_overlap:
                continue
            d = np.mean([np.linalg.norm(cf[f] - ff[f]) for f in common])
            candidates.append((cp, fp, d))

    candidates.sort(key=lambda x: x[2])
    mapping, used = {}, set()
    for cp, fp, d in candidates:
        if d > threshold or cp in mapping or fp in used:
            continue
        mapping[cp] = fp
        used.add(fp)
    return mapping


_TENSOR_KEYS = ["pose", "pose_world", "shape", "trans", "trans_world",
                "joints", "joints_world"]


def _reorder(frame_data: dict, remapped_pids: np.ndarray) -> dict:
    nd = copy.deepcopy(frame_data)
    so = np.argsort(remapped_pids)
    for k in _TENSOR_KEYS:
        if k in nd and isinstance(nd[k], torch.Tensor):
            nd[k] = nd[k][so]
    nd["track_id"] = torch.tensor(remapped_pids[so])
    return nd


def _append(full: dict, curr: dict, indices: list, new_pids: list) -> None:
    for k in _TENSOR_KEYS:
        if k in full and k in curr:
            full[k] = torch.cat([full[k], curr[k][indices]], dim=0)
    full["track_id"] = torch.cat([full["track_id"], torch.tensor(new_pids)])
    so = np.argsort(full["track_id"].numpy())
    for k in _TENSOR_KEYS:
        if k in full and isinstance(full[k], torch.Tensor):
            full[k] = full[k][so]
    full["track_id"] = full["track_id"][so]


def fuse_worlds(world4d_full: dict, curr: dict) -> dict:
    pid_mapping = _get_pid_ordering(world4d_full, curr)
    next_pid    = _get_max_pid(world4d_full) + 1

    for cpid in _get_all_pids(curr):
        if cpid not in pid_mapping:
            pid_mapping[cpid] = next_pid
            next_pid += 1

    overlap = set(world4d_full.keys()) & set(curr.keys())

    for frame_idx, curr_data in curr.items():
        if len(curr_data.get("track_id", [])) == 0:
            if frame_idx not in world4d_full:
                world4d_full[frame_idx] = copy.deepcopy(curr_data)
            continue

        curr_pids = curr_data["track_id"].numpy().astype(int)
        remapped  = np.array([pid_mapping[p] for p in curr_pids])

        if frame_idx in overlap and frame_idx in world4d_full:
            full_data = world4d_full[frame_idx]
            if len(full_data.get("track_id", [])) == 0:
                world4d_full[frame_idx] = _reorder(curr_data, remapped)
            else:
                existing = set(full_data["track_id"].numpy().astype(int))
                new_idx  = [i for i, p in enumerate(remapped) if p not in existing]
                if new_idx:
                    _append(full_data, curr_data, new_idx,
                            [remapped[i] for i in new_idx])
        else:
            world4d_full[frame_idx] = _reorder(curr_data, remapped)

    return world4d_full


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fuse WHAM results_{start}_{end}.pkl files into world4d format."
    )
    parser.add_argument("--folder_name", required=True,
                        help="Session folder, e.g. 10_16_2025_16_00_court5")
    parser.add_argument("--video_name", required=True,
                        help="Video name, e.g. 10_16_2025_16_00_court5_overhead")
    parser.add_argument("--wham_results_root", type=Path, default=_WHAM_ROOT,
                        help="Root of WHAM results dirs (default: %(default)s)")
    parser.add_argument("--dataset_root", type=Path, default=_DATASET_ROOT,
                        help="Root of full dataset (for timestamps)")
    parser.add_argument("--calib_root", type=Path, default=_CALIB_ROOT,
                        help="Root of calibration results")
    parser.add_argument("--smpl_dir", type=Path, default=None, required=True,
                        help="Path to SMPL body model directory "
                             "(must contain smpl/SMPL_NEUTRAL.pkl or similar)")
    parser.add_argument("--top_n_tracks", type=int, default=_TOP_N_TRACKS,
                        help="Keep top-N longest tracks per chunk (default: %(default)s)")
    parser.add_argument("--device", default=None,
                        help="cuda or cpu (default: auto-detect)")
    parser.add_argument("--force", action="store_true",
                        help="Recompute even if world_fuse.pkl already exists")
    parser.add_argument("--incremental", action="store_true",
                        help="Resume from existing world_fuse.pkl if present, "
                             "processing only new chunks")
    parser.add_argument("--out_filename", default="world_fuse.pkl",
                        help="Output filename (default: %(default)s)")
    parser.add_argument("--max_num_pkl", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Paths ──────────────────────────────────────────────────────────────
    video_dir = args.wham_results_root / args.folder_name / args.video_name
    if not video_dir.is_dir():
        sys.exit(f"WHAM results dir not found: {video_dir}")

    ts_path = args.dataset_root / args.folder_name / f"{args.video_name}_timestamps.npy"
    if not ts_path.exists():
        sys.exit(f"Timestamps not found: {ts_path}")

    calib_path = (args.calib_root / args.folder_name / args.video_name
                  / "frame_first" / _CALIB_FILE)
    if not calib_path.exists():
        sys.exit(f"Calibration JSON not found: {calib_path}")

    out_path = video_dir / args.out_filename
    existing_world4d = None
    start_chunk_idx = 0
    if out_path.exists() and not args.force:
        if not args.incremental:
            print(f"Already exists: {out_path}. Use --force to recompute.")
            return
        existing_world4d = joblib.load(out_path)
        max_fused_key = max(existing_world4d.keys()) if existing_world4d else -1
        print(f"Incremental mode: loaded existing fused pkl "
              f"(max frame={max_fused_key})")

    # ── Timestamps ─────────────────────────────────────────────────────────
    ts_ms  = np.load(ts_path, allow_pickle=True).astype(np.float64)
    ts_sec = ts_ms / 1000.0
    print(f"Loaded {len(ts_sec)} timestamps from {ts_path.name}")

    # ── Calibration ────────────────────────────────────────────────────────
    with open(calib_path) as f:
        calib = json.load(f)
    R_c2w   = np.array(calib["R_c2w"], dtype=np.float64)    # (3, 3)
    t_c2w   = np.array(calib["t_c2w"], dtype=np.float64)    # (3,)
    K_calib = np.array(calib["K"],     dtype=np.float64)    # (3, 3)
    cam_mat = np.array(calib["Rt_c2w"] + [[0, 0, 0, 1]], dtype=np.float64)  # (4, 4)
    og_video_path = f"{args.folder_name}/{args.video_name}"

    # Build WHAM's assumed intrinsics: f = sqrt(W^2 + H^2), principal point = (W/2, H/2)
    # (matches lib/data/_dataset.py:61 and lib/utils/imutils.py:122 in the WHAM source)
    img_shape = calib.get("image_shape", {})
    vid_h = img_shape.get("height", None)
    vid_w = img_shape.get("width",  None)
    if vid_h is not None and vid_w is not None:
        f_wham = (vid_w ** 2 + vid_h ** 2) ** 0.5
        K_wham = np.array([[f_wham, 0,      vid_w / 2],
                           [0,      f_wham, vid_h / 2],
                           [0,      0,      1         ]], dtype=np.float64)
        print(f"WHAM assumed focal length: {f_wham:.1f}  (video {vid_w}x{vid_h})")
        print(f"Calibration focal length:  {K_calib[0,0]:.1f}")
        print(f"Depth scale factor:        {K_calib[0,0]/f_wham:.4f}")
    else:
        K_wham = None
        print("Warning: image_shape not in calib JSON; skipping depth correction.")

    print(f"Calibration loaded: {calib_path.name}")

    # ── SMPL model ─────────────────────────────────────────────────────────
    try:
        import smplx
    except ImportError:
        sys.exit("smplx not installed. Run: pip install smplx")

    print(f"Loading SMPL from {args.smpl_dir} ...")
    smpl_model = smplx.create(str(args.smpl_dir), model_type="smpl",
                               gender="neutral").to(device)
    smpl_model.eval()

    # ── Discover chunk PKLs ────────────────────────────────────────────────
    
    pattern = re.compile(r"^results_(\d+)_(\d+)\.pkl$")
    chunks  = []
    for f in video_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            chunks.append((int(m.group(1)), int(m.group(2)), f))
    chunks.sort(key=lambda x: x[0])
    
    if args.max_num_pkl:
        chunks = chunks[:args.max_num_pkl]

    if not chunks:
        sys.exit(f"No results_*_*.pkl files found in {video_dir}")

    # In incremental mode, skip chunks already fully covered by the existing fused pkl.
    # Re-process the last overlapping chunk for PID continuity.
    if existing_world4d is not None:
        max_fused_key = max(existing_world4d.keys()) if existing_world4d else -1
        max_results_end = chunks[-1][1] if chunks else 0
        if max_results_end - 1 <= max_fused_key:
            print(f"Already up to date (max fused frame={max_fused_key}, "
                  f"max results end={max_results_end}). Skipping.")
            return
        overlap_idx = 0
        for i, (start, end, _) in enumerate(chunks):
            if start <= max_fused_key:
                overlap_idx = i
        chunks = chunks[overlap_idx:]
        print(f"Incremental update: processing {len(chunks)} new/overlapping chunk(s) "
              f"(starting from chunk index {overlap_idx}).")

    print(f"Found {len(chunks)} chunk PKL(s).\n")

    # ── Process each chunk ─────────────────────────────────────────────────
    world4d_chunks = []
    for start, end, pkl_path in tqdm(chunks, desc="Chunks"):
        print(f"  [{start:6d}, {end:6d}]  {pkl_path.name}")
        try:
            chunk_w4d = process_chunk(
                wham_pkl       = pkl_path,
                start_frame    = start,
                timestamps_sec = ts_sec,
                R_c2w          = R_c2w,
                t_c2w          = t_c2w,
                smpl_model     = smpl_model,
                device         = device,
                K_calib        = K_calib,
                K_wham         = K_wham,
                og_video_path  = og_video_path,
                top_n          = args.top_n_tracks,
            )
        except (ValueError, EOFError, Exception) as e:
            print(f"      WARNING: skipping {pkl_path.name} (corrupt/truncated): {e}")
            continue
        # Patch in the real camera matrix for every frame
        for fd in chunk_w4d.values():
            fd["camera"] = cam_mat

        world4d_chunks.append(chunk_w4d)
        print(f"      -> {len(chunk_w4d)} frames with detections")

    if not world4d_chunks:
        sys.exit("No valid chunks could be loaded (all corrupt or empty).")

    # ── Fuse ───────────────────────────────────────────────────────────────
    print(f"\nFusing {len(world4d_chunks)} chunk(s)...")
    if existing_world4d is not None:
        world4d_fused = existing_world4d
        for chunk in tqdm(world4d_chunks, desc="Fusing"):
            world4d_fused = fuse_worlds(world4d_fused, chunk)
    else:
        world4d_fused = copy.deepcopy(world4d_chunks[0])
        for chunk in tqdm(world4d_chunks[1:], desc="Fusing"):
            world4d_fused = fuse_worlds(world4d_fused, chunk)

    # ── Save ───────────────────────────────────────────────────────────────
    joblib.dump(world4d_fused, out_path)
    print(f"\nSaved {len(world4d_fused)} frames -> {out_path}")


if __name__ == "__main__":
    main()

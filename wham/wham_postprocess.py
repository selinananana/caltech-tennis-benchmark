"""
wham_postprocess.py

Full WHAM post-processing pipeline for each video folder under wham_pipeline/:

  For each chunk:
    1. trans_pure  : wham_output.pkl  + calib JSON  -> wham_output_world_coords.pkl
    2. process     : wham_output_world_coords.pkl + timestamps.npy -> world4d.pkl
  Then:
    3. fuse_chunks : all chunk world4d.pkl files -> world4d_fused.pkl (saved in video folder)

Calib JSONs  : /home/xxr/calibration_results/<folder_name>/<video_name>/frame_first/frame_first_court_annotations_calibration.json
Timestamps   : /home/xxr/timestamps/<folder_name>/<video_name>_timestamps.npy
SMPL models  : set via --smpl_dir (default: /home/xxr/caltech-tennis-benchmark/GVHMR_4/inputs/checkpoints/body_models/)

Each video folder must have a config file  <video_dir>/wham_config.json  with:
    {
        "folder_name": "10_16_2025_16_51_court2",
        "video_name":  "10_16_2025_16_48_47_000_court5_E_1_17_24_36_021"
    }
This tells the script where to find the calib JSON and timestamps.
Alternatively pass --folder_name / --video_name on the CLI when processing a single video.

Usage
-----
# Process all videos (each must have wham_config.json)
python wham_postprocess.py

# Process a single video, specifying metadata on the CLI
python wham_postprocess.py \\
    --name court5_E_30s_test \\
    --folder_name 10_16_2025_16_51_court2 \\
    --video_name  10_16_2025_16_48_47_000_court5_E_1_17_24_36_021

# Force recompute even if outputs already exist
python wham_postprocess.py --name court5_E_30s_test --folder_name ... --video_name ... --force
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

_BASE          = Path("/home/xxr/l2/caltech-tennis-benchmark")
_WHAM_ROOT     = _BASE / "wham/outputs/wham_pipeline"
_CALIB_ROOT    = Path("/home/xxr/calibration_results")
_TS_ROOT       = Path("/home/xxr/timestamps")
_SMPL_DIR      = Path("/home/xxr/caltech-tennis-benchmark/GVHMR_4/inputs/checkpoints/body_models")
_CALIB_FILE    = "frame_first_court_annotations_calibration.json"


# ---------------------------------------------------------------------------
# Step 1 — trans_pure: transform wham_output.pkl to world coords
# (inlined from trans_pure.py, but reads R_c2w / t_c2w from calib JSON)
# ---------------------------------------------------------------------------

def transform_points(points: np.ndarray, R_c2w: np.ndarray, t_c2w: np.ndarray) -> np.ndarray:
    return (R_c2w @ points.T).T + t_c2w


def run_trans_pure(wham_pkl: Path, calib_json: Path, out_pkl: Path):
    """Transform wham_output.pkl to world coordinates using calibration JSON."""
    print(f"    [trans_pure] {wham_pkl.name} -> {out_pkl.name}")

    with open(calib_json) as f:
        calib = json.load(f)

    R_c2w = np.array(calib["R_c2w"], dtype=np.float64)
    t_c2w = np.array(calib["t_c2w"], dtype=np.float64)

    data = joblib.load(wham_pkl)
    transformed = {}

    for track_id, track_data in tqdm(data.items(), desc="      tracks", leave=False):
        local_trans = track_data["trans"]          # (N, 3)
        local_verts = track_data["verts"]          # (N, 6890, 3)

        world_trans = transform_points(local_trans, R_c2w, t_c2w)

        v_local_full = local_verts + local_trans[:, np.newaxis, :]
        N, V, C = v_local_full.shape
        world_verts = transform_points(
            v_local_full.reshape(-1, 3), R_c2w, t_c2w
        ).reshape(N, V, C)

        transformed[track_id] = {
            "frame_ids":   track_data["frame_ids"],
            "world_trans": world_trans,
            "world_verts": world_verts,
            "local_trans": local_trans,
            "local_verts": local_verts,
            # carry pose / betas through for process step
            "pose":        track_data.get("pose"),
            "betas":       track_data.get("betas"),
        }

    joblib.dump(transformed, out_pkl)
    print(f"    [trans_pure] saved -> {out_pkl}")


# ---------------------------------------------------------------------------
# Step 2 — process: world_coords.pkl + timestamps -> world4d.pkl
# (inlined from process.py)
# ---------------------------------------------------------------------------

def run_process(world_coords_pkl: Path, timestamps_npy: Path,
                smpl_model, device: str,
                out_pkl: Path,
                chunk_frame_offset: int = 0):
    """
    Convert world_coords pkl to world4d format.

    chunk_frame_offset: absolute frame index of the first frame of this chunk
                        (used so that frame_ids in the chunk match the global
                         timestamp array correctly).
    """
    print(f"    [process] {world_coords_pkl.name} -> {out_pkl.name}")

    data = joblib.load(world_coords_pkl)

    # Top-2 longest tracks
    top_track_ids = sorted(
        data.keys(), key=lambda k: len(data[k]["frame_ids"]), reverse=True
    )[:2]
    print(f"      keeping tracks: {top_track_ids}")

    timestamps_ms  = np.load(timestamps_npy, allow_pickle=True)
    timestamps_sec = timestamps_ms.astype(np.float64) / 1000.0
    start_time     = float(timestamps_sec[0])

    j_regressor = smpl_model.J_regressor.to(device)

    # Frame ids in each chunk are LOCAL (0-based within the chunk).
    # We map them to GLOBAL frame indices via chunk_frame_offset.
    world4d    = {}
    num_frames = len(timestamps_sec)

    # Build fast lookup: local_frame_id -> index in track arrays
    track_lookup = {}
    for tid in top_track_ids:
        fids = list(data[tid]["frame_ids"])
        track_lookup[tid] = {fid: idx for idx, fid in enumerate(fids)}

    print(f"      regressing {num_frames} frames on {device}...")
    for i in range(num_frames):
        global_i   = i + chunk_frame_offset
        current_ts = float(timestamps_sec[i])

        frame_poses, frame_shapes, frame_trans, frame_joints, frame_pids = [], [], [], [], []

        for tid in top_track_ids:
            lut = track_lookup[tid]
            # chunk frame ids are local (0..chunk_len), so use local i
            if i not in lut:
                continue
            idx = lut[i]
            track = data[tid]

            verts_i    = torch.tensor(track["world_verts"][idx], dtype=torch.float32).to(device)
            with torch.no_grad():
                joints_24 = torch.matmul(j_regressor, verts_i).cpu()

            j_out = torch.zeros((25, 3))
            j_out[0]       = joints_24[15];  j_out[1]       = joints_24[12]
            j_out[15:19]   = joints_24[15]
            j_out[5]       = joints_24[16];  j_out[6]       = joints_24[18];  j_out[7]  = joints_24[20]
            j_out[2]       = joints_24[17];  j_out[3]       = joints_24[19];  j_out[4]  = joints_24[21]
            j_out[8]       = joints_24[0];   j_out[12]      = joints_24[1]
            j_out[13]      = joints_24[4];   j_out[14]      = joints_24[7]
            j_out[9]       = joints_24[2];   j_out[10]      = joints_24[5];   j_out[11] = joints_24[8]
            j_out[19]      = joints_24[10];  j_out[22]      = joints_24[11]
            j_out[[20,21]] = joints_24[7];   j_out[[23,24]] = joints_24[8]

            n_frames_track = len(track["frame_ids"])
            pose_val = (track["pose"]  if track.get("pose")  is not None
                        else np.zeros((n_frames_track, 72)))[idx]
            beta_val = (track["betas"] if track.get("betas") is not None
                        else np.zeros((n_frames_track, 10)))[idx]

            frame_poses.append(torch.tensor(pose_val, dtype=torch.float32))
            frame_shapes.append(torch.tensor(beta_val, dtype=torch.float32))
            frame_trans.append(torch.tensor(track["world_trans"][idx], dtype=torch.float32))
            frame_joints.append(j_out)
            frame_pids.append(tid)

        if frame_pids:
            world4d[global_i] = {
                "pose":              torch.stack(frame_poses),
                "shape":             torch.stack(frame_shapes),
                "trans":             torch.stack(frame_trans),
                "trans_world":       torch.stack(frame_trans),
                "joints":            torch.stack(frame_joints),
                "joints_world":      torch.stack(frame_joints),
                "track_id":          torch.tensor(frame_pids),
                "camera":            np.eye(4),
                "global_timestamp":  current_ts,
                "relative_timestamp": current_ts - start_time,
                "global_time_start": start_time,
            }

    joblib.dump(world4d, out_pkl)
    print(f"    [process] {len(world4d)} frames saved -> {out_pkl}")
    return world4d


# ---------------------------------------------------------------------------
# Step 3 — fuse: merge per-chunk world4d dicts (inlined from fuse_chunks.py)
# ---------------------------------------------------------------------------

def fuse_worlds(world_4d_full, curr_world4d, debug=False):
    pid_mapping = _get_pid_ordering(world_4d_full, curr_world4d, debug=debug)
    next_pid    = _get_max_pid(world_4d_full) + 1

    for cpid in _get_all_pids(curr_world4d):
        if cpid not in pid_mapping:
            pid_mapping[cpid] = next_pid
            next_pid += 1

    overlap = set(world_4d_full.keys()) & set(curr_world4d.keys())

    for frame_idx, curr_data in curr_world4d.items():
        if len(curr_data.get("track_id", [])) == 0:
            if frame_idx not in world_4d_full:
                world_4d_full[frame_idx] = copy.deepcopy(curr_data)
            continue

        curr_pids_f  = curr_data["track_id"].numpy().astype(int)
        remapped     = np.array([pid_mapping[p] for p in curr_pids_f])

        if frame_idx in overlap and frame_idx in world_4d_full:
            full_data = world_4d_full[frame_idx]
            if len(full_data.get("track_id", [])) == 0:
                world_4d_full[frame_idx] = _reorder(curr_data, remapped)
            else:
                existing = set(full_data["track_id"].numpy().astype(int))
                new_idx  = [i for i, p in enumerate(remapped) if p not in existing]
                if new_idx:
                    _append(full_data, curr_data, new_idx, [remapped[i] for i in new_idx])
        else:
            world_4d_full[frame_idx] = _reorder(curr_data, remapped)

    return world_4d_full


def _reorder(frame_data, remapped_pids):
    nd = copy.deepcopy(frame_data)
    so = np.argsort(remapped_pids)
    for k in ["pose","shape","trans","joints","joints_world","trans_world"]:
        if k in nd and isinstance(nd[k], torch.Tensor):
            nd[k] = nd[k][so]
    nd["track_id"] = torch.tensor(remapped_pids[so])
    return nd


def _append(full, curr, indices, new_pids):
    for k in ["pose","shape","trans","joints","joints_world","trans_world"]:
        if k in full and k in curr:
            full[k] = torch.cat([full[k], curr[k][indices]], dim=0)
    full["track_id"] = torch.cat([full["track_id"], torch.tensor(new_pids)])
    so = np.argsort(full["track_id"].numpy())
    for k in ["pose","shape","trans","joints","joints_world","trans_world"]:
        if k in full and isinstance(full[k], torch.Tensor):
            full[k] = full[k][so]
    full["track_id"] = full["track_id"][so]


def _get_max_pid(w):
    m = -1
    for f in w.values():
        if len(f.get("track_id",[])) > 0:
            m = max(m, int(f["track_id"].max()))
    return m


def _get_all_pids(w):
    pids = set()
    for f in w.values():
        if len(f.get("track_id",[])) > 0:
            pids.update(f["track_id"].numpy().astype(int).tolist())
    return pids


def _get_pid_ordering(full, curr, threshold=2.0, min_overlap=5, debug=False):
    overlap_frames = sorted(set(full.keys()) & set(curr.keys()))
    if len(overlap_frames) < min_overlap:
        return {}

    def collect(w, frames):
        obs = {}
        for f in frames:
            fd = w[f]
            if len(fd.get("track_id",[])) == 0:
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


# ---------------------------------------------------------------------------
# Helpers: resolve calib JSON and timestamps from video metadata
# ---------------------------------------------------------------------------

def find_calib_json(folder_name: str, video_name: str) -> Path:
    p = _CALIB_ROOT / folder_name / video_name / "frame_first" / _CALIB_FILE
    if not p.exists():
        raise FileNotFoundError(f"Calibration JSON not found: {p}")
    return p


def find_timestamps_npy(folder_name: str, video_name: str) -> Path:
    p = _TS_ROOT / folder_name / f"{video_name}_timestamps.npy"
    if not p.exists():
        raise FileNotFoundError(f"Timestamps not found: {p}")
    return p


def load_video_config(video_dir: Path) -> dict:
    """Load wham_config.json from video dir, or raise a helpful error."""
    cfg_path = video_dir / "wham_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"No wham_config.json in {video_dir}.\n"
            f"Create one with:\n"
            f'  {{"folder_name": "<e.g. 10_16_2025_16_51_court2>",\n'
            f'   "video_name":  "<e.g. 10_16_2025_16_48_47_000_court5_E_1_17_24_36_021>"}}\n'
            f"Or pass --folder_name / --video_name on the CLI."
        )
    with open(cfg_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Per-chunk frame offset
# Timestamps are for the full video; each chunk covers a slice of frames.
# We read frame_ids from the first track to know which global frames this
# chunk covers, then use the minimum as the offset into the timestamp array.
# ---------------------------------------------------------------------------

def chunk_frame_offset(world_coords_pkl: Path) -> int:
    data = joblib.load(world_coords_pkl)
    all_ids = []
    for v in data.values():
        all_ids.extend(list(v["frame_ids"]))
    return int(min(all_ids)) if all_ids else 0


# ---------------------------------------------------------------------------
# Main per-video processing
# ---------------------------------------------------------------------------

def process_video(video_dir: Path, folder_name: str, video_name: str,
                  smpl_model, device: str, force: bool):

    chunks_dir = video_dir / "chunks"
    if not chunks_dir.is_dir():
        print(f"  No chunks/ dir in {video_dir}, skipping.")
        return

    calib_json   = find_calib_json(folder_name, video_name)
    ts_npy       = find_timestamps_npy(folder_name, video_name)
    out_fused    = video_dir / "world4d_fused.pkl"

    print(f"\n  calib  : {calib_json}")
    print(f"  timestamps: {ts_npy}")

    if out_fused.exists() and not force:
        print(f"  Already fused -> {out_fused}. Use --force to recompute.")
        return

    # Discover chunks sorted by index
    chunk_entries = []
    for outer in sorted(chunks_dir.iterdir()):
        if not outer.is_dir() or not outer.name.endswith("_wham"):
            continue
        try:
            idx = int(outer.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        wham_pkl = outer / f"chunk_{idx:04d}" / "wham_output.pkl"
        if not wham_pkl.exists():
            print(f"  Warning: {wham_pkl} not found, skipping chunk {idx}.")
            continue
        chunk_entries.append((idx, wham_pkl))

    chunk_entries.sort(key=lambda x: x[0])

    if not chunk_entries:
        print("  No valid chunks found.")
        return

    print(f"  Processing {len(chunk_entries)} chunk(s)...")

    # ── Process each chunk ────────────────────────────────────────────────
    world4d_chunks = []
    for idx, wham_pkl in chunk_entries:
        print(f"\n  --- chunk {idx:04d} ---")
        world_coords_pkl = wham_pkl.parent / "wham_output_world_coords.pkl"
        world4d_pkl      = wham_pkl.parent / "world4d.pkl"

        # Step 1: trans_pure
        if not world_coords_pkl.exists() or force:
            run_trans_pure(wham_pkl, calib_json, world_coords_pkl)
        else:
            print(f"    [trans_pure] cached: {world_coords_pkl.name}")

        # Step 2: process — determine frame offset for this chunk
        offset = chunk_frame_offset(world_coords_pkl)
        print(f"    chunk frame offset: {offset}")

        if not world4d_pkl.exists() or force:
            run_process(world_coords_pkl, ts_npy, smpl_model, device,
                        world4d_pkl, chunk_frame_offset=offset)
        else:
            print(f"    [process] cached: {world4d_pkl.name}")

        world4d_chunks.append(joblib.load(world4d_pkl))

    # ── Step 3: fuse ─────────────────────────────────────────────────────
    print(f"\n  Fusing {len(world4d_chunks)} chunk(s)...")
    world4d_full = copy.deepcopy(world4d_chunks[0])
    for chunk in world4d_chunks[1:]:
        world4d_full = fuse_worlds(world4d_full, chunk)

    joblib.dump(world4d_full, out_fused)
    print(f"  Saved -> {out_fused}  ({len(world4d_full)} frames)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="WHAM post-processing: trans_pure + process per chunk, then fuse."
    )
    parser.add_argument("--wham_root", type=Path, default=_WHAM_ROOT)
    parser.add_argument("--name",        default=None,
                        help="Process only this video folder name.")
    parser.add_argument("--folder_name", default=None,
                        help="Session folder name for calib/timestamps lookup "
                             "(overrides wham_config.json).")
    parser.add_argument("--video_name",  default=None,
                        help="Video name for calib/timestamps lookup "
                             "(overrides wham_config.json).")
    parser.add_argument("--smpl_dir",  type=Path, default=_SMPL_DIR,
                        help="Path to SMPL body model folder.")
    parser.add_argument("--device",    default=None,
                        help="cuda or cpu (default: auto-detect).")
    parser.add_argument("--force",     action="store_true",
                        help="Recompute even if cached outputs exist.")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load SMPL model once
    try:
        import smplx
    except ImportError:
        sys.exit("smplx not installed. Run: pip install smplx")

    print(f"Loading SMPL model from {args.smpl_dir}...")
    smpl_model = smplx.create(
        model_path=str(args.smpl_dir), model_type="smpl", gender="neutral"
    ).to(device)

    root = args.wham_root
    if not root.is_dir():
        raise FileNotFoundError(f"WHAM root not found: {root}")

    video_dirs = sorted(
        d for d in root.iterdir()
        if d.is_dir() and (args.name is None or d.name == args.name)
    )

    if not video_dirs:
        print(f"No video folders found under {root}"
              + (f" matching '{args.name}'" if args.name else ""))
        return

    for video_dir in video_dirs:
        print(f"\n{'='*60}\nVideo: {video_dir.name}")

        # Resolve folder_name / video_name
        if args.folder_name and args.video_name:
            folder_name = args.folder_name
            video_name  = args.video_name
        else:
            try:
                cfg = load_video_config(video_dir)
                folder_name = cfg["folder_name"]
                video_name  = cfg["video_name"]
            except FileNotFoundError as e:
                print(f"  {e}")
                continue

        print(f"  folder_name : {folder_name}")
        print(f"  video_name  : {video_name}")

        try:
            process_video(video_dir, folder_name, video_name,
                          smpl_model, device, args.force)
        except FileNotFoundError as e:
            print(f"  Skipping: {e}")
        except Exception as e:
            print(f"  ERROR: {e}")
            raise


if __name__ == "__main__":
    main()

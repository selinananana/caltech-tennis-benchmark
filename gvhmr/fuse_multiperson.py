"""
GVHMR Multiperson Fusion Script

Structure of each person.pkl:
  { frame_idx (int): { "pose": ..., "shape": ..., ... }, ... }

Per-person shapes (single person, single frame):
  pose:         [1, 55, 3]
  shape:        [1, 10]
  trans:        [1, 3]
  trans_world:  [1, 3]
  track_id:     [1]
  joints:       [25, 3]   <- no batch dim, must be stacked not concatenated
  joints_world: [25, 3]   <- no batch dim, must be stacked not concatenated
  camera:       (4, 4)

After fusion (N persons):
  pose:         [N, 55, 3]
  shape:        [N, 10]
  trans:        [N, 3]
  trans_world:  [N, 3]
  track_id:     [N]       <- reassigned to 0..N-1
  joints:       [N, 25, 3]
  joints_world: [N, 25, 3]
  camera:       (4, 4)    <- from person 0

Usage:
  # Fuse all chunkXXX folders in a results directory
  python gvhmr_fusion.py results/court5_E_30s_test

  # Keep chunk folders after fusion (default: delete them)
  python gvhmr_fusion.py results/court5_E_30s_test --keep-chunks

  # Patch track_ids in already-fused chunk .pkl files (when chunk folders are gone)
  python gvhmr_fusion.py results/court5_E_30s_test --patch-only
  python gvhmr_fusion.py results/court5_E_30s_test/chunk000.pkl --patch-only
"""

import os
import re
import shutil
import pickle
import argparse
import sys
import numpy as np
import torch


# Keys concatenated along dim 0 (each person already has a batch dim)
# e.g. [1, 55, 3] x N -> [N, 55, 3]
CONCAT_KEYS = ["pose", "shape", "trans", "trans_world", "track_id"]

# Keys stacked along a NEW dim 0 (each person has no batch dim)
# e.g. [25, 3] x N -> [N, 25, 3]
STACK_KEYS = ["joints", "joints_world"]

# Taken only from person 0
FIRST_ONLY_KEYS = ["camera"]


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(data, path):
    with open(path, "wb") as f:
        pickle.dump(data, f)


def stack_values(values):
    if isinstance(values[0], torch.Tensor):
        return torch.stack(values, dim=0)
    else:
        return np.stack(values, axis=0)


def cat_values(values):
    if isinstance(values[0], torch.Tensor):
        return torch.cat(values, dim=0)
    else:
        return np.concatenate(values, axis=0)


def make_track_ids(n, sample):
    """Build unique 0-indexed track_ids [0, 1, ..., n-1], matching sample type."""
    if isinstance(sample, torch.Tensor):
        return torch.cat([torch.tensor([i]) for i in range(n)])
    else:
        return np.concatenate([np.array([i]) for i in range(n)])


def fuse_frame(frame_dicts):
    """
    Fuse a list of per-person frame dicts into a single frame dict.

    Timestamp strategy:
      - global_time_start : earliest across persons (scalar)
      - global_timestamp  : taken from person 0 (all persons share the same frame ts)
      - relative_timestamp: global_timestamp - global_time_start (scalar, recomputed)
    """
    global_time_start  = min(d["global_time_start"] for d in frame_dicts)
    global_timestamp   = frame_dicts[0]["global_timestamp"]
    relative_timestamp = global_timestamp - global_time_start

    fused = {}

    # Scalar / first-person-only fields
    fused["camera"]             = frame_dicts[0]["camera"]
    fused["global_time_start"]  = global_time_start
    fused["global_timestamp"]   = global_timestamp
    fused["relative_timestamp"] = relative_timestamp

    # Concatenated fields (have a batch dim)
    for key in CONCAT_KEYS:
        if key in frame_dicts[0]:
            if key == "track_id":
                fused[key] = make_track_ids(len(frame_dicts), frame_dicts[0][key])
            else:
                fused[key] = cat_values([d[key] for d in frame_dicts])

    # Stacked fields (no batch dim, stack to create one)
    for key in STACK_KEYS:
        if key in frame_dicts[0]:
            fused[key] = stack_values([d[key] for d in frame_dicts])

    # Pass through any unexpected keys from person 0
    handled = set(CONCAT_KEYS) | set(STACK_KEYS) | set(FIRST_ONLY_KEYS) | {
        "global_time_start", "global_timestamp", "relative_timestamp"
    }
    for key in frame_dicts[0]:
        if key not in handled:
            fused[key] = frame_dicts[0][key]

    return fused


def fuse_persons(person_data_list):
    """
    person_data_list: list of dicts  { frame_idx: frame_dict }
    Returns a single fused dict with the same frame_idx keys.
    """
    all_frames = sorted(set().union(*[d.keys() for d in person_data_list]))
    return {
        frame_idx: fuse_frame([d[frame_idx] for d in person_data_list if frame_idx in d])
        for frame_idx in all_frames
    }


def fuse_chunk(chunk_dir, output_pkl):
    pattern = re.compile(r"^person(\d+)\.pkl$")
    entries = sorted(
        [(int(m.group(1)), os.path.join(chunk_dir, f))
         for f in os.listdir(chunk_dir)
         if (m := pattern.match(f))],
        key=lambda x: x[0]
    )

    if not entries:
        print(f"  [SKIP] No person*.pkl files found in {chunk_dir}")
        return False

    print(f"  Loading {len(entries)} person(s) from {chunk_dir}")
    person_data_list = [load_pkl(path) for _, path in entries]

    fused = fuse_persons(person_data_list)
    save_pkl(fused, output_pkl)

    sample = next(iter(fused.values()))
    print(f"  Saved -> {output_pkl}  ({len(fused)} frames)")
    print(f"    track_id: {sample['track_id']}")
    print(f"    pose:         {sample['pose'].shape}")
    print(f"    joints:       {sample['joints'].shape}")
    print(f"    joints_world: {sample['joints_world'].shape}")
    return True


def process_results_dir(results_dir, delete_chunks=True):
    chunk_pattern = re.compile(r"^chunk\d+$")
    chunks = sorted(
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d)) and chunk_pattern.match(d)
    )

    if not chunks:
        print(f"No chunk folders found in {results_dir}")
        return

    for chunk_name in chunks:
        chunk_dir = os.path.join(results_dir, chunk_name)
        output_pkl = os.path.join(results_dir, f"{chunk_name}.pkl")
        print(f"Processing {chunk_name} ...")
        success = fuse_chunk(chunk_dir, output_pkl)
        if success and delete_chunks:
            shutil.rmtree(chunk_dir)
            print(f"  Deleted folder {chunk_dir}")


# ---------------------------------------------------------------------------
# Patch mode: fix track_ids in already-fused pkls (when chunk folders are gone)
# ---------------------------------------------------------------------------

def patch_track_ids(path):
    data = load_pkl(path)
    for frame in data.values():
        if "pose" not in frame:
            continue
        n_people = frame["pose"].shape[0]
        frame["track_id"] = make_track_ids(n_people, frame.get("track_id", torch.tensor([0])))
    save_pkl(data, path)
    sample_id = next(iter(data.values()))["track_id"]
    print(f"  Patched {path}  -> track_ids: {sample_id}")


def patch_results_dir(target):
    if target.endswith(".pkl"):
        patch_track_ids(target)
    elif os.path.isdir(target):
        chunk_pattern = re.compile(r"^chunk\d+\.pkl$")
        pkls = sorted(f for f in os.listdir(target) if chunk_pattern.match(f))
        if not pkls:
            print(f"No chunkXXX.pkl files found in {target}")
            return
        for fname in pkls:
            patch_track_ids(os.path.join(target, fname))
    else:
        print(f"Not a .pkl file or directory: {target}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fuse per-person GVHMR .pkl files into a single chunk .pkl."
    )
    parser.add_argument(
        "target",
        help="Results directory containing chunkXXX folders (fusion mode), "
             "or a directory / single .pkl file (patch mode)."
    )
    parser.add_argument(
        "--keep-chunks",
        action="store_true",
        help="Do not delete chunk folders after fusion (default: delete them)."
    )
    parser.add_argument(
        "--patch-only",
        action="store_true",
        help="Skip fusion; only patch track_ids in existing chunkXXX.pkl files."
    )
    args = parser.parse_args()

    if args.patch_only:
        patch_results_dir(args.target)
    else:
        if not os.path.isdir(args.target):
            raise FileNotFoundError(f"Directory not found: {args.target}")
        process_results_dir(args.target, delete_chunks=not args.keep_chunks)

    print("Done.")


if __name__ == "__main__":
    main()

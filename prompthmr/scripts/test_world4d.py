"""
Test script to validate a world4d pickle file has expected keys and shapes.

Usage:
    python test_world4d.py --world4d_path /path/to/world4d.pkl
"""

import argparse
import pickle
import sys
import numpy as np
import torch
import joblib
import pdb

# Keys required in ALL frames (with or without people)
REQUIRED_KEYS_ALL = {
    "track_id",
    "camera",
    "K",
    "K_calib",
    "relative_timestamp",
    "global_timestamp",
    "global_time_start",
    "og_rgb_frame",
    "og_video_path",
}

# Keys required only in frames that have people (len(track_id) > 0)
REQUIRED_KEYS_WITH_PEOPLE = {
    "pose",
    "pose_world",
    "shape",
    "trans",
    "joints",
    "joints_world",
    "trans_world",
    "phmrworld_to_tennisworld",
}


def get_shape(val):
    if isinstance(val, (torch.Tensor, np.ndarray)):
        return tuple(val.shape)
    return None


def check_frame(frame_idx, frame, errors):
    """Check a single frame dict. Appends error strings to `errors`."""

    def err(msg):
        errors.append(f"  Frame {frame_idx}: {msg}")

    # --- Keys present in all frames ---
    for key in REQUIRED_KEYS_ALL:
        if key not in frame:
            err(f"missing key '{key}'")

    # Determine N (number of people)
    if "track_id" not in frame:
        return  # already flagged above

    track_id = frame["track_id"]
    if isinstance(track_id, torch.Tensor):
        N = track_id.shape[0]
    elif isinstance(track_id, np.ndarray):
        N = track_id.shape[0]
    else:
        err(f"track_id has unexpected type {type(track_id)}")
        N = 0

    # --- Shape checks for keys in all frames ---
    shape_checks_all = {
        "camera": (4, 4),
        "K": (3, 3),
        "K_calib": (3, 3),
        "track_id": (N,),
    }
    for key, expected in shape_checks_all.items():
        if key not in frame:
            continue
        actual = get_shape(frame[key])
        if actual is not None and actual != expected:
            err(f"'{key}' shape {actual} != expected {expected}")

    # --- Scalar/None checks ---
    for key in ("relative_timestamp", "global_timestamp", "global_time_start"):
        if key not in frame:
            continue
        val = frame[key]
        if val is not None and not isinstance(val, (int, float, np.floating, np.integer)):
            err(f"'{key}' expected scalar or None, got {type(val)}")

    if "og_rgb_frame" in frame and not isinstance(frame["og_rgb_frame"], (int, np.integer)):
        err(f"'og_rgb_frame' expected int, got {type(frame['og_rgb_frame'])}")

    if "og_video_path" in frame and not isinstance(frame["og_video_path"], str):
        err(f"'og_video_path' expected str, got {type(frame['og_video_path'])}")

    # --- Keys + shapes only required when people are present ---
    if N > 0:
        for key in REQUIRED_KEYS_WITH_PEOPLE:
            if key not in frame:
                err(f"frame has {N} people but missing key '{key}'")

        shape_checks_people = {
            "pose":                   (N, 55, 3),
            "pose_world":             (N, 55, 3),
            "shape":                  (N, 10),
            "trans":                  (N, 3),
            "joints":                 (N, 25, 3),
            "joints_world":           (N, 25, 3),
            "trans_world":            (N, 3),
            "phmrworld_to_tennisworld": (4, 4),
        }
        for key, expected in shape_checks_people.items():
            if key not in frame:
                continue
            actual = get_shape(frame[key])
            if actual is not None and actual != expected:
                err(f"'{key}' shape {actual} != expected {expected} (N={N})")


def test_world4d(world4d_path: str) -> bool:
    print(f"Loading {world4d_path} ...")
    world4d = joblib.load(world4d_path)
    pdb.set_trace()

    if not isinstance(world4d, dict):
        print(f"FAIL: world4d is not a dict (got {type(world4d)})")
        return False

    frame_indices = sorted(world4d.keys())
    n_frames = len(frame_indices)
    print(f"Found {n_frames} frames  (indices {frame_indices[0]} – {frame_indices[-1]})")

    n_with_people = sum(1 for fi in frame_indices if _has_people(world4d[fi]))
    n_empty = n_frames - n_with_people
    print(f"  {n_with_people} frames with people, {n_empty} empty frames")

    errors = []
    for fi in frame_indices:
        check_frame(fi, world4d[fi], errors)

    if errors:
        print(f"\nFAIL — {len(errors)} error(s) found:")
        for e in errors:
            print(e)
        return False
    else:
        print("\nPASS — all frames have expected keys and shapes.")
        return True


def _has_people(frame):
    track_id = frame.get("track_id")
    if track_id is None:
        return False
    if isinstance(track_id, (torch.Tensor, np.ndarray)):
        return track_id.shape[0] > 0
    return len(track_id) > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a world4d pickle file.")
    parser.add_argument("--world4d_path", required=True, help="Path to world4d .pkl file")
    args = parser.parse_args()

    ok = test_world4d(args.world4d_path)
    sys.exit(0 if ok else 1)

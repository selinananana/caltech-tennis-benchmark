import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, Delaunay
import pdb
import argparse
import joblib
import numpy as np
import sys
import os
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import pdb
import torch
import subprocess

"""
world4d_utils.py

Utility functions for working with world4d dictionaries:
- PID smoothing to fix flickering track IDs within a single video
- Spatial matching for cross-camera person correspondence
"""

# Default maximum distance for matching people across cameras
MAX_TRANSLATION_DISTANCE_FOR_MATCH = 2.0


def add_paths_to_world4d_dict(world4d, video_base_path, world4d_path=None, K_calib=None,
                              timestamps_path=None, global_time_start=None):
    """
    Add 'og_video_path', 'og_rgb_frame', and optionally 'K_calib' to each
    frame in world4d.  When timestamps_path is provided, also overwrites
    'relative_timestamp' and 'global_timestamp' in every frame.

    Args:
        world4d: Dictionary mapping frame_idx to frame data
        video_base_path: Base path where original videos are stored
            (e.g. /Volumes/.../full_dataset)
        world4d_path: Optional path to the world4d pkl file. When provided,
            the session name is extracted from it and the video file is
            located by searching under video_base_path.
        K_calib: Optional (3, 3) numpy array with calibrated camera intrinsics.
            When provided, stored in every frame so that spatial_fusion_mle
            can copy it into the fused dict as 'K_calib_1' / 'K_calib_2'.
        timestamps_path: Optional path to a .npy file of shape (N,) where
            timestamps[frame_idx] gives the relative timestamp (in ms) for
            that frame.  When provided, 'relative_timestamp' and
            'global_timestamp' are overwritten for every frame.
        global_time_start: Global wallclock time (ms) at the start of the
            video.  Used as the offset so that
            global_timestamp = relative_timestamp + global_time_start.
            If None, falls back to the value already stored in each frame
            under 'global_time_start', and then to 0.
    Returns:
        world4d: Updated world4d with paths (and K_calib) in each frame
    """
    import glob as _glob

    og_video_path = None

    # If video_base_path is already a direct path to a video file, use it immediately.
    _known_exts = ['.MOV', '.mov', '.mp4', '.MP4']
    for _ext in _known_exts:
        if video_base_path.endswith(_ext):
            og_video_path = video_base_path[:-len(_ext)]
            print(f"  [add_paths] Using direct video path: {og_video_path}{_ext}")
            break

    if og_video_path is None and world4d_path is not None:
        # Extract session name from e.g. .../SESSION_NAME/world_fuse.pkl
        session_name = os.path.basename(os.path.dirname(world4d_path))
        for ext in ['.MOV', '.mov', '.mp4', '.MP4']:
            matches = _glob.glob(os.path.join(video_base_path, '*', session_name + ext))
            if matches:
                # Store path without extension (expected by extract_frame_from_video)
                og_video_path = matches[0][:-len(ext)]
                print(f"  [add_paths] Found video: {og_video_path}{ext}")
                break
        if og_video_path is None:
            print(f"  [add_paths] Warning: could not find video for session '{session_name}' "
                  f"under {video_base_path}. RGB frames will not be available.")

    if og_video_path is None:
        og_video_path = video_base_path  # fallback (will not match any video file)

    # Load timestamps array once if a path was supplied
    timestamps = None
    if timestamps_path is not None:
        timestamps = np.load(timestamps_path)
        print(f"  [add_paths] Loaded timestamps from {timestamps_path} "
              f"(shape={timestamps.shape})")

    for frame_idx, frame_data in world4d.items():
        frame_data['og_video_path'] = og_video_path
        frame_data["og_rgb_frame"] = frame_idx
        if K_calib is not None:
            frame_data['K_calib'] = K_calib
        if timestamps is not None and frame_idx < len(timestamps):
            relative_ts = float(timestamps[frame_idx])
            gts = (global_time_start if global_time_start is not None
                   else frame_data.get('global_time_start', 0))
            frame_data['relative_timestamp'] = relative_ts
            frame_data['global_timestamp'] = relative_ts + gts

    return world4d

def compute_depth_from_world4d(world4d):
    """
    Compute the depth (distance) of the human pose from the camera for each frame.

    Args:
        world4d: Dictionary mapping frame_idx to frame data with 'trans_world' and 'camera'

    Returns:
        frame_indices: List of frame indices
        depths: List of depths (distance from camera center to translation)
    """
    frame_indices = []
    depths = []

    for frame_idx in sorted(world4d.keys()):
        frame = world4d[frame_idx]

        if 'trans_world' not in frame or len(frame['trans_world']) == 0:
            continue

        # Get translation (root position)
        trans = frame['trans_world'][0].numpy() if hasattr(frame['trans_world'][0], 'numpy') else frame['trans_world'][0]

        # Get camera center
        cam = frame.get('camera', np.eye(4))
        camera_center = cam[:3, 3]

        # Compute distance
        dist = np.linalg.norm(trans - camera_center)

        frame_indices.append(frame_idx)
        depths.append(dist)

    return frame_indices, depths

def pid_smoothing(world4d, max_jump_distance=2.0, verbose=False):
    """
    Smooth PIDs in a world4d dictionary to prevent flickering.

    When a person's trans_world position changes abruptly (>max_jump_distance),
    this indicates a likely PID swap. This function reassigns PIDs to maintain
    temporal consistency based on spatial proximity.

    Args:
        world4d: Dictionary mapping frame_idx -> frame_data
                 Each frame_data contains 'track_id', 'trans_world', etc.
        max_jump_distance: Maximum allowed position change (meters) before
                          considering it a PID swap (default: 2.0m)
        verbose: Print debug information

    Returns:
        world4d_smoothed: New world4d with consistent PIDs
    """
    # import pdb; pdb.set_trace()

    # 569 --> 570 is a problem
    if not world4d:
        return world4d

    # Get sorted frame indices
    frame_indices = sorted(world4d.keys())

    # Build trajectory for each original PID
    # trajectories[pid] = [(frame_idx, person_idx, trans_world), ...]
    pid_observations = {}

    for frame_idx in frame_indices:
        frame_data = world4d[frame_idx]
        if len(frame_data.get('track_id', [])) == 0:
            continue

        track_ids = frame_data['track_id'].numpy().astype(int)
        trans_world = frame_data['trans_world'].numpy()

        for person_idx, pid in enumerate(track_ids):
            if pid not in pid_observations:
                pid_observations[pid] = []
            pid_observations[pid].append({
                'frame_idx': frame_idx,
                'person_idx': person_idx,
                'trans': trans_world[person_idx].copy()
            })

    if not pid_observations:
        return world4d

    # Detect and fix PID swaps by building consistent trajectories
    # Use greedy nearest-neighbor tracking

    # Initialize consistent trajectories
    # consistent_trajectories[new_pid] = list of (frame_idx, original_pid, person_idx)
    consistent_trajectories = {}
    next_consistent_pid = 0

    # Track last known position for each consistent PID
    # last_positions[consistent_pid] = (frame_idx, trans)
    last_positions = {}

    for frame_idx in frame_indices:
        frame_data = world4d[frame_idx]
        if len(frame_data.get('track_id', [])) == 0:
            continue

        track_ids = frame_data['track_id'].numpy().astype(int)
        trans_world = frame_data['trans_world'].numpy()
        n_people = len(track_ids)

        if not last_positions:
            # First frame with people - initialize trajectories
            for person_idx in range(n_people):
                consistent_trajectories[next_consistent_pid] = [{
                    'frame_idx': frame_idx,
                    'original_pid': track_ids[person_idx],
                    'person_idx': person_idx
                }]
                last_positions[next_consistent_pid] = (frame_idx, trans_world[person_idx].copy())
                next_consistent_pid += 1
        else:
            # Match current people to existing trajectories by spatial proximity
            # Build cost matrix: rows = existing trajectories, cols = current people
            existing_pids = list(last_positions.keys())
            n_existing = len(existing_pids)

            # Cost matrix: distance between last known position and current position
            # Use large value instead of inf to avoid infeasible matrix errors
            LARGE_COST = 1e9
            cost_matrix = np.full((n_existing, n_people), LARGE_COST)
            max_allowed_matrix = np.zeros((n_existing, n_people))

            for i, cpid in enumerate(existing_pids):
                last_frame, last_trans = last_positions[cpid]
                for j in range(n_people):
                    dist = np.linalg.norm(trans_world[j] - last_trans)
                    cost_matrix[i, j] = dist
                    # Account for time gap - allow more distance if more frames passed
                    frame_gap = frame_idx - last_frame
                    max_allowed_matrix[i, j] = max_jump_distance * max(1, frame_gap / 30.0)

            # Track which current people are matched
            matched_current = set()

            # Use Hungarian algorithm for optimal assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            # Debug: inspect around frame 1140-1141
            if 500 <= frame_idx <= 501:
                print(f"\n=== DEBUG frame_idx={frame_idx} ===")
                print(f"Original track_ids in this frame: {track_ids}")
                print(f"trans_world positions: {trans_world}")
                print(f"Existing trajectories (consistent PIDs): {existing_pids}")
                print(f"Last positions:")
                for cpid in existing_pids:
                    last_frame, last_trans = last_positions[cpid]
                    print(f"  Trajectory {cpid}: last seen frame {last_frame}, pos {last_trans}")
                print(f"Cost matrix:\n{cost_matrix}")
                print(f"Max allowed matrix:\n{max_allowed_matrix}")
                print(f"Hungarian assignment: row_ind={row_ind}, col_ind={col_ind}")
                import pdb; pdb.set_trace()

            for i, j in zip(row_ind, col_ind):
                # Only accept match if within allowed distance
                if cost_matrix[i, j] <= max_allowed_matrix[i, j]:
                    # Valid match - extend trajectory
                    cpid = existing_pids[i]
                    consistent_trajectories[cpid].append({
                        'frame_idx': frame_idx,
                        'original_pid': track_ids[j],
                        'person_idx': j
                    })
                    last_positions[cpid] = (frame_idx, trans_world[j].copy())
                    matched_current.add(j)

            # Create new trajectories for unmatched people
            for j in range(n_people):
                if j not in matched_current:
                    consistent_trajectories[next_consistent_pid] = [{
                        'frame_idx': frame_idx,
                        'original_pid': track_ids[j],
                        'person_idx': j
                    }]
                    last_positions[next_consistent_pid] = (frame_idx, trans_world[j].copy())
                    next_consistent_pid += 1

    if verbose:
        print(f"PID smoothing: {len(pid_observations)} original PIDs -> {len(consistent_trajectories)} consistent trajectories")
        for cpid, traj in consistent_trajectories.items():
            original_pids = set(obs['original_pid'] for obs in traj)
            print(f"  Trajectory {cpid}: {len(traj)} frames, original PIDs: {original_pids}")

    # Build mapping: (frame_idx, person_idx) -> new_pid
    pid_mapping = {}
    for new_pid, trajectory in consistent_trajectories.items():
        for obs in trajectory:
            pid_mapping[(obs['frame_idx'], obs['person_idx'])] = new_pid

    # Create smoothed world4d with remapped PIDs
    world4d_smoothed = {}

    for frame_idx in frame_indices:
        frame_data = world4d[frame_idx]

        if len(frame_data.get('track_id', [])) == 0:
            # No people in this frame - copy as-is
            world4d_smoothed[frame_idx] = frame_data.copy()
            continue

        # Deep copy the frame data
        new_frame = {}
        for key, value in frame_data.items():
            if isinstance(value, torch.Tensor):
                new_frame[key] = value.clone()
            elif isinstance(value, np.ndarray):
                new_frame[key] = value.copy()
            else:
                new_frame[key] = value

        # Remap track IDs
        n_people = len(frame_data['track_id'])
        new_track_ids = []
        for person_idx in range(n_people):
            new_pid = pid_mapping.get((frame_idx, person_idx), person_idx)
            new_track_ids.append(new_pid)

        new_frame['track_id'] = torch.tensor(new_track_ids)

        # Sort by new track_id to maintain consistent ordering
        sort_order = np.argsort(new_track_ids)
        for key in ['pose', 'shape', 'trans', 'joints', 'joints_world', 'trans_world']:
            if key in new_frame and isinstance(new_frame[key], torch.Tensor):
                new_frame[key] = new_frame[key][sort_order]
        new_frame['track_id'] = new_frame['track_id'][sort_order]

        world4d_smoothed[frame_idx] = new_frame

    # import pdb; pdb.set_trace()

    return world4d_smoothed


def match_pid_ids(world4d_1, world4d_2, max_distance=2.0, num_sample_frames=20,
                  stable_max_gap_frames=30, sample_full_video=False, verbose=False):
    """
    Match PID IDs between two world4d dictionaries from different cameras.

    This function finds corresponding people across two camera views by comparing
    their trans_world positions at temporally close frames. It then updates
    world4d_2's track_ids to match world4d_1's PIDs for the same people.

    PID smoothing is applied within each camera before cross-camera voting, so
    that tracking resets (where the same person gets a new PID mid-video) don't
    spread votes across multiple PID pairs.

    Args:
        world4d_1: First world4d dictionary (reference - PIDs unchanged)
        world4d_2: Second world4d dictionary (PIDs will be remapped)
        max_distance: Maximum distance (meters) to consider two people as the same
        num_sample_frames: Number of frames to sample for matching
        verbose: Print debug information

    Returns:
        world4d_1: Unchanged
        world4d_2: With updated track_ids matching world4d_1's PIDs
    """
    if not world4d_1 or not world4d_2:
        return world4d_1, world4d_2

    def _get_trans(frame_data):
        t = frame_data.get('trans_world')
        if t is None:
            return None
        return t.numpy() if hasattr(t, 'numpy') else np.array(t)

    def _get_pids(frame_data):
        tids = frame_data.get('track_id', [])
        if hasattr(tids, 'numpy'):
            return tids.numpy().astype(int)
        return np.array(tids).astype(int)

    def _build_stable_pid_mapping(world4d, max_track_dist=1.5, max_gap_frames=30):
        """
        Build stable cross-frame PID tracks within a single camera by linking
        detections via spatial proximity. Returns {frame_idx: {orig_pid: stable_pid}}.

        This handles tracking resets: when a person gets a new PID mid-video, their
        detection is spatially close to the previous detection and gets linked to
        the same stable_pid, so votes accumulate on a single (stable1, stable2) pair.
        """
        # active_tracks: {stable_pid: {'last_frame': int, 'last_pos': np.ndarray}}
        active_tracks = {}
        next_stable = 0
        pid_mapping = {}  # {frame_idx: {orig_pid: stable_pid}}

        for frame_idx in sorted(world4d.keys()):
            frame_data = world4d[frame_idx]
            orig_pids = _get_pids(frame_data)
            if len(orig_pids) == 0:
                pid_mapping[frame_idx] = {}
                continue
            trans = _get_trans(frame_data)
            if trans is None or len(trans) == 0:
                pid_mapping[frame_idx] = {int(p): int(p) for p in orig_pids}
                continue

            frame_map = {}
            used_stable = set()

            # Build cost matrix between detections and active tracks
            active_items = [
                (spid, info) for spid, info in active_tracks.items()
                if frame_idx - info['last_frame'] <= max_gap_frames
                and spid not in used_stable
            ]

            for det_i, orig_pid in enumerate(orig_pids):
                pos = trans[det_i] if det_i < len(trans) else None
                if pos is None:
                    frame_map[int(orig_pid)] = next_stable
                    next_stable += 1
                    continue

                best_spid, best_dist = None, max_track_dist
                for spid, info in active_items:
                    if spid in used_stable:
                        continue
                    d = np.linalg.norm(pos - info['last_pos'])
                    if d < best_dist:
                        best_dist = d
                        best_spid = spid

                if best_spid is not None:
                    frame_map[int(orig_pid)] = best_spid
                    used_stable.add(best_spid)
                    active_tracks[best_spid] = {'last_frame': frame_idx, 'last_pos': pos}
                else:
                    frame_map[int(orig_pid)] = next_stable
                    active_tracks[next_stable] = {'last_frame': frame_idx, 'last_pos': pos}
                    next_stable += 1

            pid_mapping[frame_idx] = frame_map

        return pid_mapping

    # Step 1: Find temporally close frame pairs
    # Use global_timestamp if available, otherwise use frame indices
    def get_timestamp(frame_data, frame_idx):
        if 'global_timestamp' in frame_data and frame_data['global_timestamp'] is not None:
            return frame_data['global_timestamp']
        return frame_idx

    # Get frames with people from both world4ds
    frames_1 = [(idx, get_timestamp(world4d_1[idx], idx))
                for idx in sorted(world4d_1.keys())
                if len(world4d_1[idx].get('track_id', [])) > 0]
    frames_2 = [(idx, get_timestamp(world4d_2[idx], idx))
                for idx in sorted(world4d_2.keys())
                if len(world4d_2[idx].get('track_id', [])) > 0]

    if not frames_1 or not frames_2:
        if verbose:
            print("match_pid_ids: No frames with people found")
        return world4d_1, world4d_2

    # Build stable PID mappings within each camera before cross-camera voting
    stable_map_1 = _build_stable_pid_mapping(world4d_1, max_gap_frames=stable_max_gap_frames)
    stable_map_2 = _build_stable_pid_mapping(world4d_2, max_gap_frames=stable_max_gap_frames)

    if sample_full_video:
        middle_frames_1 = frames_1
    else:
        # Sample from middle 60% of the video to avoid edge frames where tracking
        # is unreliable and people may be entering/leaving the frame
        n1 = len(frames_1)
        skip_start = int(n1 * 0.20)
        skip_end = int(n1 * 0.80)
        middle_frames_1 = frames_1[skip_start:skip_end] if skip_end > skip_start else frames_1

    sample_indices_1 = np.linspace(
        0, len(middle_frames_1) - 1,
        min(num_sample_frames, len(middle_frames_1)),
        dtype=int
    )
    sampled_frames_1 = [middle_frames_1[i] for i in sample_indices_1]

    # For each sampled frame in world4d_1, find the temporally closest frame in world4d_2
    frame_pairs = []
    timestamps_2 = np.array([t for _, t in frames_2])

    for idx_1, ts_1 in sampled_frames_1:
        closest_idx = np.argmin(np.abs(timestamps_2 - ts_1))
        idx_2, ts_2 = frames_2[closest_idx]
        frame_pairs.append((idx_1, idx_2, abs(ts_1 - ts_2)))

    if verbose:
        print(f"match_pid_ids: Found {len(frame_pairs)} frame pairs for matching")

    # Step 2: For each frame pair, compute PID matches based on trans_world.
    # Votes are accumulated on (stable_pid_1, stable_pid_2) pairs so that
    # tracking resets within a camera don't split votes across PID pairs.
    stable_match_votes = {}
    stable_match_distances = {}

    for idx_1, idx_2, time_diff in frame_pairs:
        frame1 = world4d_1[idx_1]
        frame2 = world4d_2[idx_2]

        orig_pids_1 = _get_pids(frame1)
        orig_pids_2 = _get_pids(frame2)
        trans_1 = _get_trans(frame1)
        trans_2 = _get_trans(frame2)

        if trans_1 is None or trans_2 is None:
            continue
        n1, n2 = len(orig_pids_1), len(orig_pids_2)
        if n1 == 0 or n2 == 0:
            continue

        # Map original PIDs → stable PIDs
        smap1 = stable_map_1.get(idx_1, {})
        smap2 = stable_map_2.get(idx_2, {})
        stable_pids_1 = np.array([smap1.get(int(p), int(p)) for p in orig_pids_1])
        stable_pids_2 = np.array([smap2.get(int(p), int(p)) for p in orig_pids_2])

        # Build cost matrix
        cost_matrix = np.zeros((n1, n2))
        for i in range(n1):
            for j in range(n2):
                cost_matrix[i, j] = np.linalg.norm(trans_1[i] - trans_2[j])

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        for i, j in zip(row_ind, col_ind):
            dist = cost_matrix[i, j]
            if dist <= max_distance:
                spid1, spid2 = int(stable_pids_1[i]), int(stable_pids_2[j])
                key = (spid1, spid2)
                stable_match_votes[key] = stable_match_votes.get(key, 0) + 1
                stable_match_distances.setdefault(key, []).append(dist)

    if verbose:
        print(f"match_pid_ids: Vote counts (stable PIDs): {stable_match_votes}")

    # Step 3: Determine final stable-PID mapping (stable_pid_2 → stable_pid_1)
    # Require at least 1 vote (PID smoothing already consolidates unstable tracks,
    # so a single spatial match is trustworthy).
    stable2_to_stable1 = {}
    used_stable1s = set()

    for (spid1, spid2), votes in sorted(stable_match_votes.items(), key=lambda x: -x[1]):
        if spid2 in stable2_to_stable1 or spid1 in used_stable1s:
            continue
        if votes >= 1:
            stable2_to_stable1[spid2] = spid1
            used_stable1s.add(spid1)
            if verbose:
                avg_dist = np.mean(stable_match_distances[(spid1, spid2)])
                print(f"  Matched: w4d2 stable {spid2} -> w4d1 stable {spid1} "
                      f"(votes={votes}, avg_dist={avg_dist:.3f}m)")

    if not stable2_to_stable1:
        if verbose:
            print("match_pid_ids: No reliable PID matches found")
        return None, None

    # Build a direct orig_pid_2 → orig_pid_1 mapping by going through stable IDs.
    # For each frame in w4d2, map orig_pid → stable_pid_2 → stable_pid_1 →
    # the most common orig_pid_1 that has that stable_pid_1.

    # First: build stable_pid_1 → most_common_orig_pid_1
    stable1_to_orig1 = {}
    stable1_orig1_votes = {}  # {stable_pid_1: {orig_pid_1: count}}
    for frame_idx, frame_data in world4d_1.items():
        orig_pids = _get_pids(frame_data)
        smap = stable_map_1.get(frame_idx, {})
        for op in orig_pids:
            op = int(op)
            sp = smap.get(op, op)
            stable1_orig1_votes.setdefault(sp, {})
            stable1_orig1_votes[sp][op] = stable1_orig1_votes[sp].get(op, 0) + 1
    for sp, counts in stable1_orig1_votes.items():
        stable1_to_orig1[sp] = max(counts, key=counts.get)

    # Now: stable_pid_2 → stable_pid_1 → canonical orig_pid_1
    stable2_to_orig1 = {
        sp2: stable1_to_orig1.get(sp1, sp1)
        for sp2, sp1 in stable2_to_stable1.items()
    }

    if verbose:
        print(f"match_pid_ids: stable2→orig1 mapping: {stable2_to_orig1}")

    # Step 4: Apply PID mapping to world4d_2 using stable-PID-aware remapping.
    # Unmatched stable PIDs (people only seen in w4d2) get fresh IDs that are
    # consistent across frames (same stable_pid_2 → same new PID).
    all_pids_1 = set()
    for frame_data in world4d_1.values():
        orig_pids = _get_pids(frame_data)
        all_pids_1.update(orig_pids.tolist())

    next_new_pid = max(all_pids_1) + 1 if all_pids_1 else 0
    unmatched_stable2_to_new = {}  # stable_pid_2 → new_pid (for unmatched people)

    # Create remapped world4d_2
    world4d_2_remapped = {}

    for frame_idx, frame_data in world4d_2.items():
        orig_pids = _get_pids(frame_data)
        if len(orig_pids) == 0:
            world4d_2_remapped[frame_idx] = frame_data
            continue

        # Deep copy frame data
        new_frame = {}
        for key, value in frame_data.items():
            if isinstance(value, torch.Tensor):
                new_frame[key] = value.clone()
            elif isinstance(value, np.ndarray):
                new_frame[key] = value.copy()
            else:
                new_frame[key] = value

        smap2 = stable_map_2.get(frame_idx, {})
        new_pids = []
        for pid in orig_pids:
            pid = int(pid)
            sp2 = smap2.get(pid, pid)
            mapped = stable2_to_orig1.get(sp2, None)
            if mapped is not None:
                new_pids.append(mapped)
            else:
                # Unmatched: assign a new stable PID, consistent across frames
                if sp2 not in unmatched_stable2_to_new:
                    unmatched_stable2_to_new[sp2] = next_new_pid
                    if verbose:
                        print(f"  Unmatched: w4d2 stable {sp2} -> new PID {next_new_pid}")
                    next_new_pid += 1
                new_pids.append(unmatched_stable2_to_new[sp2])

        new_frame['track_id'] = torch.tensor(new_pids)

        # Sort by new track_id to maintain consistent ordering
        sort_order = np.argsort(new_pids)
        for key in ['pose', 'shape', 'trans', 'joints', 'joints_world', 'trans_world']:
            if key in new_frame and isinstance(new_frame[key], torch.Tensor):
                new_frame[key] = new_frame[key][sort_order]
        new_frame['track_id'] = new_frame['track_id'][sort_order]

        world4d_2_remapped[frame_idx] = new_frame

    if verbose:
        n_matched = len(stable2_to_orig1)
        n_unmatched = len(unmatched_stable2_to_new)
        print(f"match_pid_ids: {n_matched} matched stable tracks, "
              f"{n_unmatched} unmatched (given new PIDs)")

    return world4d_1, world4d_2_remapped


def extract_matched_joints_spatial(frame1, frame2, max_distance=MAX_TRANSLATION_DISTANCE_FOR_MATCH):
    """
    Extract matched joints from two frames using spatial proximity matching.

    Unlike PID-based matching, this matches people based on their trans_world
    positions using the Hungarian algorithm for optimal assignment.

    Args:
        frame1: First frame data dict with 'track_id', 'joints_world', 'trans_world'
        frame2: Second frame data dict
        max_distance: Maximum allowed distance (meters) for a valid match

    Returns:
        List of matches, where each match is a dict:
        {
            'joints1': (25, 3) numpy array of joints from frame1
            'joints2': (25, 3) numpy array of joints from frame2
            'trans1': (3,) numpy array of translation from frame1
            'trans2': (3,) numpy array of translation from frame2
            'pid1': track_id from frame1
            'pid2': track_id from frame2
            'idx1': person index in frame1
            'idx2': person index in frame2
            'distance': L2 distance between trans_world positions
        }
        Returns empty list if no valid matches found.
    """
    has_p1 = len(frame1.get('track_id', [])) > 0
    has_p2 = len(frame2.get('track_id', [])) > 0

    if not (has_p1 and has_p2 and 'joints_world' in frame1 and 'joints_world' in frame2):
        return []

    # Get positions and track IDs
    trans1 = frame1['trans_world'].numpy() if isinstance(frame1['trans_world'], torch.Tensor) else frame1['trans_world']
    trans2 = frame2['trans_world'].numpy() if isinstance(frame2['trans_world'], torch.Tensor) else frame2['trans_world']
    joints1 = frame1['joints_world'].numpy() if isinstance(frame1['joints_world'], torch.Tensor) else frame1['joints_world']
    joints2 = frame2['joints_world'].numpy() if isinstance(frame2['joints_world'], torch.Tensor) else frame2['joints_world']
    pids1 = frame1['track_id'].numpy().astype(int) if isinstance(frame1['track_id'], torch.Tensor) else frame1['track_id'].astype(int)
    pids2 = frame2['track_id'].numpy().astype(int) if isinstance(frame2['track_id'], torch.Tensor) else frame2['track_id'].astype(int)

    n1, n2 = len(pids1), len(pids2)

    # Build cost matrix based on trans_world distance
    cost_matrix = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            cost_matrix[i, j] = np.linalg.norm(trans1[i] - trans2[j])

    # Use Hungarian algorithm for optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Collect valid matches
    matches = []
    for i, j in zip(row_ind, col_ind):
        dist = cost_matrix[i, j]
        if dist <= max_distance:
            matches.append({
                'joints1': joints1[i],
                'joints2': joints2[j],
                'trans1': trans1[i],
                'trans2': trans2[j],
                'pid1': pids1[i],
                'pid2': pids2[j],
                'idx1': i,
                'idx2': j,
                'distance': dist
            })

    return matches


def extract_matched_joints_spatial_single(frame1, frame2, max_distance=MAX_TRANSLATION_DISTANCE_FOR_MATCH):
    """
    Extract matched joints for a single (best) match - backward compatible version.

    Returns the same format as the original extract_matched_joints for compatibility.

    Args:
        frame1: First frame data dict
        frame2: Second frame data dict
        max_distance: Maximum allowed distance for a valid match

    Returns:
        Tuple (j1, j2, t1, t2) for the best match, or None if no valid match.
    """
    matches = extract_matched_joints_spatial(frame1, frame2, max_distance)

    if not matches:
        return None

    # Return the best (closest) match
    best_match = min(matches, key=lambda m: m['distance'])
    return best_match['joints1'], best_match['joints2'], best_match['trans1'], best_match['trans2']


def extract_matched_joints_by_pid(frame1, frame2):
    """
    Extract matched joints from two frames using PID-based matching.

    Assumes match_pid_ids has already been called to align PIDs across cameras.
    Matches people that have the same PID in both frames.

    Args:
        frame1: First frame data dict with 'track_id', 'joints_world', 'trans_world'
        frame2: Second frame data dict

    Returns:
        List of matches, where each match is a dict:
        {
            'joints1': (25, 3) numpy array of joints from frame1
            'joints2': (25, 3) numpy array of joints from frame2
            'trans1': (3,) numpy array of translation from frame1
            'trans2': (3,) numpy array of translation from frame2
            'pid': the matched PID
            'idx1': person index in frame1
            'idx2': person index in frame2
        }
        Returns empty list if no common PIDs found.
    """
    has_p1 = len(frame1.get('track_id', [])) > 0
    has_p2 = len(frame2.get('track_id', [])) > 0

    if not (has_p1 and has_p2 and 'joints_world' in frame1 and 'joints_world' in frame2):
        return []

    # Get positions and track IDs
    trans1 = frame1['trans_world'].numpy() if isinstance(frame1['trans_world'], torch.Tensor) else np.array(frame1['trans_world'])
    trans2 = frame2['trans_world'].numpy() if isinstance(frame2['trans_world'], torch.Tensor) else np.array(frame2['trans_world'])
    joints1 = frame1['joints_world'].numpy() if isinstance(frame1['joints_world'], torch.Tensor) else np.array(frame1['joints_world'])
    joints2 = frame2['joints_world'].numpy() if isinstance(frame2['joints_world'], torch.Tensor) else np.array(frame2['joints_world'])
    pids1 = frame1['track_id'].numpy().astype(int) if isinstance(frame1['track_id'], torch.Tensor) else np.array(frame1['track_id']).astype(int)
    pids2 = frame2['track_id'].numpy().astype(int) if isinstance(frame2['track_id'], torch.Tensor) else np.array(frame2['track_id']).astype(int)

    # Find common PIDs
    common_pids = sorted(set(pids1) & set(pids2))

    if not common_pids:
        return []

    # Collect matches for common PIDs
    matches = []
    for pid in common_pids:
        idx1 = list(pids1).index(pid)
        idx2 = list(pids2).index(pid)
        matches.append({
            'joints1': joints1[idx1],
            'joints2': joints2[idx2],
            'trans1': trans1[idx1],
            'trans2': trans2[idx2],
            'pid': pid,
            'idx1': idx1,
            'idx2': idx2
        })

    return matches


def extract_matched_joints_by_pid_single(frame1, frame2):
    """
    Extract matched joints for a single (first) PID match - backward compatible version.

    Assumes match_pid_ids has already been called to align PIDs across cameras.
    Returns the same format as extract_matched_joints_spatial_single for compatibility.

    Args:
        frame1: First frame data dict
        frame2: Second frame data dict

    Returns:
        Tuple (j1, j2, t1, t2) for the first match, or None if no valid match.
    """
    matches = extract_matched_joints_by_pid(frame1, frame2)

    if not matches:
        return None

    # Return the first match (they should all be valid since PIDs are aligned)
    first_match = matches[0]
    return first_match['joints1'], first_match['joints2'], first_match['trans1'], first_match['trans2']


def get_all_pids(world4d):
    """Get all unique PIDs in a world4d dictionary."""
    pids = set()
    for frame_data in world4d.values():
        if len(frame_data.get('track_id', [])) > 0:
            track_ids = frame_data['track_id']
            if isinstance(track_ids, torch.Tensor):
                track_ids = track_ids.numpy()
            pids.update(track_ids.astype(int).tolist())
    return pids


def get_max_pid(world4d):
    """Get the maximum PID in a world4d dictionary."""
    pids = get_all_pids(world4d)
    return max(pids) if pids else -1

# =========================================================
# UTILITY FUNCTIONS
# =========================================================

import copy
from scipy.spatial.transform import Rotation, Slerp

def linear_interpolation(tensor1, tensor2, alpha):
    interpolation = (1-alpha)*tensor1 + alpha*tensor2
    if not isinstance(interpolation, torch.Tensor):
        interpolation = torch.tensor(interpolation, dtype=torch.float32)
    return interpolation

def slerp_interpolation(pose_1, pose_2, alpha):
    angle1 = np.linalg.norm(pose_1)
    angle2 = np.linalg.norm(pose_2)

    if angle1 < 1e-8 and angle2 < 1e-8:
        # Both are identity rotations
        return np.zeros(3)
    elif angle1 < 1e-8:
        # First is identity, scale second
        return pose_2 * alpha
    elif angle2 < 1e-8:
        # Second is identity, scale first
        return pose_1 * (1 - alpha)
    else:
        # Both are valid rotations - use SLERP
        rot1 = Rotation.from_rotvec(pose_1)
        rot2 = Rotation.from_rotvec(pose_2)

        # Create Slerp interpolator
        key_rots = Rotation.concatenate([rot1, rot2])
        key_times = [0, 1]
        slerp = Slerp(key_times, key_rots)

        # Interpolate and convert back to axis-angle
        rot_interp = slerp(alpha)

        return rot_interp.as_rotvec()


def interpolate_smplx_params(frame1, frame2, t, pid):
    """
    Interpolate SMPL-X parameters (pose, shape, trans) between two frames for a specific PID.

    Uses SLERP for pose rotations (axis-angle -> quaternion -> SLERP -> axis-angle)
    and linear interpolation for shape and translation.

    Args:
        frame1: First frame data dict
        frame2: Second frame data dict
        t: Interpolation factor in [0, 1], where 0 = frame1, 1 = frame2
        pid: Person ID to interpolate

    Returns:
        dict with interpolated 'pose', 'shape', 'trans' tensors for the single person,
        or None if the PID is not found in both frames
    """

    if pid not in frame1['track_id'] or pid not in frame2['track_id']:
        return None

    # get pid index
    idx1 = list(frame1['track_id']).index(pid)
    idx2 = list(frame2['track_id']).index(pid)

    result = {}

    # interpolate pose w/ slerp
    if 'pose' in frame1 and 'pose' in frame2:
        p1 = frame1['pose'][idx1]
        p2 = frame2['pose'][idx2]
        pose1 = (p1.numpy() if hasattr(p1, 'numpy') else np.asarray(p1)).reshape(-1, 3)
        pose2 = (p2.numpy() if hasattr(p2, 'numpy') else np.asarray(p2)).reshape(-1, 3)
        n_joints = pose1.shape[0]

        pose_interp = np.zeros_like(pose1)
        for j in range(n_joints):
            pose_interp[j] = slerp_interpolation(pose1[j], pose2[j], t)
        result["pose"] = torch.tensor(pose_interp).reshape(n_joints, 3)

    # shape, trans, joints are all linearly interpolated
    if 'shape' in frame1 and 'shape' in frame2:
        result["shape"] = linear_interpolation(frame1['shape'][idx1], frame2['shape'][idx2], t)
    if 'trans' in frame1 and 'trans' in frame2:
        result["trans"] = linear_interpolation(frame1['trans'][idx1], frame2['trans'][idx2], t)
    if 'joints_world' in frame1 and 'joints_world' in frame2:
        result["joints_world"] = linear_interpolation(frame1['joints_world'][idx1], frame2['joints_world'][idx2], t)
    if 'trans_world' in frame1 and 'trans_world' in frame2:
        result["trans_world"] = linear_interpolation(frame1['trans_world'][idx1], frame2['trans_world'][idx2], t)

    return result


def _interpolate_frame(frame_before, frame_after, t_before, t_after, target_time, global_time_start):
    """
    Create an interpolated frame between two existing frames.

    Interpolates SMPL-X parameters for PIDs that exist in BOTH frames.
    For PIDs that only exist in one frame, uses nearest-neighbor (from the closer frame).

    Args:
        frame_before: Frame data dict at time t_before
        frame_after: Frame data dict at time t_after
        t_before: Timestamp of frame_before
        t_after: Timestamp of frame_after
        target_time: Target timestamp to interpolate to
        global_time_start: Global time start for computing relative time

    Returns:
        Interpolated frame data dict
    """
    # Compute interpolation factor
    if t_after == t_before:
        alpha = 0.0
    else:
        alpha = (target_time - t_before) / (t_after - t_before)

    # Start with a copy of the closer frame as base
    base_frame = frame_before if alpha < 0.5 else frame_after
    new_frame = copy.deepcopy(base_frame)
    new_frame['global_timestamp'] = target_time
    new_frame['time'] = (target_time - global_time_start) / 1000.0
    new_frame['og_rgb_frame'] = None  # Interpolated frame has no original RGB
    new_frame['is_interpolated'] = True

    # Get PIDs from both frames
    pids_before = frame_before['track_id'].numpy().astype(int) if hasattr(frame_before['track_id'], 'numpy') else np.array(frame_before['track_id']).astype(int)
    pids_after = frame_after['track_id'].numpy().astype(int) if hasattr(frame_after['track_id'], 'numpy') else np.array(frame_after['track_id']).astype(int)

    # PIDs that exist in both frames can be interpolated
    common_pids = set(pids_before) & set(pids_after)
    all_pids = set(pids_before) | set(pids_after)

    if not all_pids:
        return new_frame

    # Build interpolated data for each PID
    new_track_ids = []
    new_pose = []
    new_shape = []
    new_trans = []
    new_joints_world = []
    new_trans_world = []

    for pid in sorted(all_pids):
        if pid in common_pids:
            # Interpolate between frames
            interp_data = interpolate_smplx_params(frame_before, frame_after, alpha, pid)
            if interp_data is not None:
                new_track_ids.append(pid)
                if 'pose' in interp_data:
                    new_pose.append(interp_data['pose'])
                if 'shape' in interp_data:
                    new_shape.append(interp_data['shape'])
                if 'trans' in interp_data:
                    new_trans.append(interp_data['trans'])
                if 'joints_world' in interp_data:
                    new_joints_world.append(interp_data['joints_world'])
                if 'trans_world' in interp_data:
                    new_trans_world.append(interp_data['trans_world'])
        
        else:
            # PID only in one frame - use nearest neighbor
            if pid in pids_before:
                src_frame = frame_before
                idx = list(pids_before).index(pid)
            else:
                src_frame = frame_after
                idx = list(pids_after).index(pid)

            new_track_ids.append(pid)
            if 'pose' in src_frame:
                pose_tensor = src_frame['pose'][idx].clone() if hasattr(src_frame['pose'], 'clone') else torch.tensor(src_frame['pose'][idx])
                # Flatten to match interpolated poses shape (165,)
                new_pose.append(pose_tensor.reshape(-1, 3))
            if 'shape' in src_frame:
                shape_tensor = src_frame['shape'][idx].clone() if hasattr(src_frame['shape'], 'clone') else torch.tensor(src_frame['shape'][idx])
                new_shape.append(shape_tensor.flatten())
            if 'trans' in src_frame:
                trans_tensor = src_frame['trans'][idx].clone() if hasattr(src_frame['trans'], 'clone') else torch.tensor(src_frame['trans'][idx])
                new_trans.append(trans_tensor.flatten())
            if 'joints_world' in src_frame:
                new_joints_world.append(src_frame['joints_world'][idx].clone() if hasattr(src_frame['joints_world'], 'clone') else torch.tensor(src_frame['joints_world'][idx]))
            if 'trans_world' in src_frame:
                new_trans_world.append(src_frame['trans_world'][idx].clone() if hasattr(src_frame['trans_world'], 'clone') else torch.tensor(src_frame['trans_world'][idx]))

    # Update frame with interpolated data
    if new_track_ids:
        new_frame['track_id'] = torch.tensor(new_track_ids)
        if new_pose:
            new_frame['pose'] = torch.stack(new_pose)
        if new_shape:
            new_frame['shape'] = torch.stack(new_shape)
        if new_trans:
            new_frame['trans'] = torch.stack(new_trans)
        if new_joints_world:
            new_frame['joints_world'] = torch.stack(new_joints_world)
        if new_trans_world:
            new_frame['trans_world'] = torch.stack(new_trans_world)

    return new_frame


def _copy_frame_with_timestamp(frame_data, new_timestamp, global_time_start, is_interpolated=False):
    new_frame = copy.deepcopy(frame_data)
    new_frame['global_timestamp'] = new_timestamp
    new_frame['time'] = (new_timestamp - global_time_start) / 1000.0
    # If this frame is temporally interpolated (not original), clear og_rgb_frame
    # so we know not to extract RGB from the original video for this frame
    if is_interpolated:
        new_frame['og_rgb_frame'] = None
    return new_frame

def combine_world4ds_with_time_offset(world4d_1, world4d_2, time_offset=0):
    """
    Combine two world4d dictionaries with a time offset, creating a unified timeline.

    For timestamps that don't have an exact match, this function can either:
    - interpolate_poses=True: Properly interpolate SMPL-X parameters (using SLERP for rotations)
    - interpolate_poses=False: Use nearest-neighbor (legacy behavior)

    Args:
        world4d_1: First world4d dictionary
        world4d_2: Second world4d dictionary
        time_offset: Time offset to apply to world4d_2 timestamps (in ms)
        interpolate_poses: If True, interpolate SMPL-X params between bracketing frames.
                          If False, use nearest-neighbor selection.

    Returns:
        world4d1_aligned: Aligned version of world4d_1
        world4d2_aligned: Aligned version of world4d_2
        master_timeline: Array of timestamps in the unified timeline
    """
    indices_1 = sorted(world4d_1.keys())
    indices_2 = sorted(world4d_2.keys())

    if not indices_1 or not indices_2:
        return {}, {}, np.array([])

    times_1 = np.array([world4d_1[i]['global_timestamp'] for i in indices_1])
    times_2 = np.array([world4d_2[i]['global_timestamp'] for i in indices_2])

    global_time_start_1 = world4d_1[indices_1[0]]['global_time_start']
    global_time_start_2 = world4d_2[indices_2[0]]['global_time_start']

    def _normalize_times(times, global_time_start):
        times = times.astype(np.float64, copy=False)
        if times.size > 1:
            median_dt = np.median(np.diff(times))
            if 0 < median_dt < 1.0:
                times = times * 1000.0
        if global_time_start is not None and times[-1] < global_time_start:
            times = times + global_time_start
        return times

    times_1 = _normalize_times(times_1, global_time_start_1)
    times_2 = _normalize_times(times_2, global_time_start_2)


    times_2_shifted = times_2 + time_offset

    # Use the FULL union of both cameras' timestamps so the output covers every
    # timestamp from either video (not just the temporal overlap).
    master_timeline = np.union1d(times_1, times_2_shifted)

    time_to_idx_1 = {times_1[i]: indices_1[i] for i in range(len(indices_1))}
    time_to_idx_2 = {times_2_shifted[i]: indices_2[i] for i in range(len(indices_2))}

    world4d1_aligned = {}
    world4d2_aligned = {}

    def _make_empty_frame(target_time, global_time_start, reference_frame=None):
        """Create an empty (no-people) frame for timestamps outside a camera's range."""
        cam = reference_frame.get('camera', np.eye(4)) if reference_frame else np.eye(4)
        return {
            'track_id': np.array([]),
            'camera': cam,
            'global_timestamp': target_time,
            'global_time_start': global_time_start,
            'time': (target_time - global_time_start) / 1000.0 if global_time_start else 0.0,
            'relative_timestamp': None,
            'og_rgb_frame': None,
            'og_video_path': None,
        }

    for new_idx, target_time in enumerate(master_timeline):
        # --- Camera 1 ---
        if target_time in time_to_idx_1:
            world4d1_aligned[new_idx] = _copy_frame_with_timestamp(
                world4d_1[time_to_idx_1[target_time]], target_time, global_time_start_1,
                is_interpolated=False
            )
        elif target_time < times_1[0] or target_time > times_1[-1]:
            # Target time is outside camera 1's range — emit empty frame
            ref = world4d_1[indices_1[0]] if target_time < times_1[0] else world4d_1[indices_1[-1]]
            world4d1_aligned[new_idx] = _make_empty_frame(target_time, global_time_start_1, ref)
        else:
            # Interpolate between bracketing frames
            idx_after = np.searchsorted(times_1, target_time)
            idx_after = np.clip(idx_after, 1, len(times_1) - 1)
            idx_before = idx_after - 1
            frame_before = world4d_1[indices_1[idx_before]]
            frame_after = world4d_1[indices_1[idx_after]]
            t_before = times_1[idx_before]
            t_after = times_1[idx_after]
            world4d1_aligned[new_idx] = _interpolate_frame(
                frame_before, frame_after, t_before, t_after,
                target_time, global_time_start_1
            )

        # --- Camera 2 ---
        if target_time in time_to_idx_2:
            world4d2_aligned[new_idx] = _copy_frame_with_timestamp(
                world4d_2[time_to_idx_2[target_time]], target_time, global_time_start_2,
                is_interpolated=False
            )
        elif target_time < times_2_shifted[0] or target_time > times_2_shifted[-1]:
            # Target time is outside camera 2's range — emit empty frame
            ref = world4d_2[indices_2[0]] if target_time < times_2_shifted[0] else world4d_2[indices_2[-1]]
            world4d2_aligned[new_idx] = _make_empty_frame(target_time, global_time_start_2, ref)
        else:
            # Interpolate between bracketing frames
            idx_after = np.searchsorted(times_2_shifted, target_time)
            idx_after = np.clip(idx_after, 1, len(times_2_shifted) - 1)
            idx_before = idx_after - 1
            frame_before = world4d_2[indices_2[idx_before]]
            frame_after = world4d_2[indices_2[idx_after]]
            t_before = times_2_shifted[idx_before]
            t_after = times_2_shifted[idx_after]
            world4d2_aligned[new_idx] = _interpolate_frame(
                frame_before, frame_after, t_before, t_after,
                target_time, global_time_start_2
            )

    return world4d1_aligned, world4d2_aligned, master_timeline


def identify_pose_drift(world4d, max_velocity_m_per_s=6.7056, verbose=False):
    """
    Identify poses that are "drifting" based on unrealistic frame-to-frame velocity.

    A pose is considered drifting if its translation changes faster than
    max_velocity_m_per_s between consecutive frames. This helps identify
    tracking failures or model artifacts.

    Args:
        world4d: Dictionary mapping frame_idx to frame data with 'trans_world',
                 'track_id', and 'global_timestamp'
        max_velocity_m_per_s: Maximum realistic velocity in meters/second.
                             Default is 6.7056 m/s (~15 mph, very fast sprint)
        verbose: Print debug information

    Returns:
        world4d: Modified in-place with 'pose_drift' key added to each frame.
                 pose_drift is a list of length N (number of people) with
                 1 = drifting, 0 = not drifting
        drift_stats: Dictionary with drift statistics
    """
    if not world4d:
        return world4d, {'total_frames': 0, 'drift_frames': 0, 'drift_ratio': 0.0}

    # Get sorted frame indices
    frame_indices = sorted(world4d.keys())

    # Build per-PID trajectories: pid -> [(frame_idx, trans, timestamp), ...]
    pid_trajectories = {}
    for frame_idx in frame_indices:
        frame = world4d[frame_idx]
        track_ids = frame.get('track_id', [])
        if len(track_ids) == 0:
            continue

        trans_world = frame.get('trans_world', [])
        timestamp = frame.get('global_timestamp')

        if timestamp is None:
            continue

        # Handle tensor vs numpy
        if hasattr(track_ids, 'numpy'):
            track_ids = track_ids.numpy()
        if hasattr(trans_world, 'numpy'):
            trans_world = trans_world.numpy()

        for i, pid in enumerate(track_ids):
            pid = int(pid)
            if pid not in pid_trajectories:
                pid_trajectories[pid] = []

            trans = trans_world[i] if trans_world.ndim > 1 else trans_world
            pid_trajectories[pid].append((frame_idx, trans.copy(), timestamp))

    # Compute velocities and identify drift frames for each PID
    drift_frames_per_pid = {}  # pid -> set of frame indices that are drifting
    pid_velocities = {}  # pid -> list of (frame_idx, velocity)
    for pid, trajectory in pid_trajectories.items():
        drift_frames_per_pid[pid] = set()
        pid_velocities[pid] = []

        if len(trajectory) < 2:
            continue

        # Sort by frame index
        trajectory.sort(key=lambda x: x[0])

        for i in range(1, len(trajectory)):
            prev_frame_idx, prev_trans, prev_ts = trajectory[i - 1]
            curr_frame_idx, curr_trans, curr_ts = trajectory[i]

            # Compute time delta in seconds
            time_delta_s = (curr_ts - prev_ts) / 1000.0  # ms to seconds

            if time_delta_s <= 0:
                continue

            # Compute distance traveled
            distance = np.linalg.norm(curr_trans - prev_trans)

            # Compute velocity
            velocity = distance / time_delta_s
            pid_velocities[pid].append((curr_frame_idx, velocity))

            if velocity > max_velocity_m_per_s:
                # Mark current frame as drifting for this PID
                drift_frames_per_pid[pid].add(curr_frame_idx)
                if verbose:
                    print(f"  PID {pid} drifting at frame {curr_frame_idx}: "
                          f"velocity={velocity:.2f} m/s (>{max_velocity_m_per_s:.2f})")

    # Now add pose_drift to each frame
    total_poses = 0
    drift_poses = 0

    for frame_idx in frame_indices:
        frame = world4d[frame_idx]
        track_ids = frame.get('track_id', [])

        if len(track_ids) == 0:
            frame['pose_drift'] = []
            continue

        if hasattr(track_ids, 'numpy'):
            track_ids = track_ids.numpy()

        pose_drift = []
        for pid in track_ids:
            pid = int(pid)
            is_drifting = 1 if frame_idx in drift_frames_per_pid.get(pid, set()) else 0
            pose_drift.append(is_drifting)
            total_poses += 1
            drift_poses += is_drifting

        frame['pose_drift'] = pose_drift

    drift_ratio = drift_poses / total_poses if total_poses > 0 else 0.0
    drift_stats = {
        'total_poses': total_poses,
        'drift_poses': drift_poses,
        'drift_ratio': drift_ratio,
        'num_pids_with_drift': sum(1 for pid, frames in drift_frames_per_pid.items() if len(frames) > 0),
        'pid_velocities': pid_velocities,
        'max_velocity_threshold': max_velocity_m_per_s,
    }

    if verbose:
        print(f"[Pose Drift] {drift_poses}/{total_poses} poses drifting ({drift_ratio*100:.1f}%)")
        print(f"  PIDs with drift: {drift_stats['num_pids_with_drift']}")

    return world4d, drift_stats


def get_drift_segments(world4d, min_segment_length=10):
    """
    Find contiguous segments where pose drift occurs.

    Args:
        world4d: world4d dictionary with 'pose_drift' populated
        min_segment_length: Minimum number of frames for a segment

    Returns:
        segments: List of (start_frame, end_frame) tuples where drift occurs
    """
    frame_indices = sorted(world4d.keys())
    segments = []
    current_segment_start = None

    for frame_idx in frame_indices:
        frame = world4d[frame_idx]
        pose_drift = frame.get('pose_drift', [])

        # Check if any pose is drifting in this frame
        has_drift = any(d == 1 for d in pose_drift) if pose_drift else False

        if has_drift:
            if current_segment_start is None:
                current_segment_start = frame_idx
        else:
            if current_segment_start is not None:
                segment_length = frame_idx - current_segment_start
                if segment_length >= min_segment_length:
                    segments.append((current_segment_start, frame_idx - 1))
                current_segment_start = None

    # Handle segment that extends to end
    if current_segment_start is not None:
        end_frame = frame_indices[-1]
        segment_length = end_frame - current_segment_start + 1
        if segment_length >= min_segment_length:
            segments.append((current_segment_start, end_frame))

    return segments


def extract_matched_joints(frame1, frame2, max_trans_distance=MAX_TRANSLATION_DISTANCE_FOR_MATCH):
    """Extract matched joints from two frames."""
    has_p1 = len(frame1.get('track_id', [])) > 0
    has_p2 = len(frame2.get('track_id', [])) > 0
    if not (has_p1 and has_p2 and 'joints_world' in frame1 and 'joints_world' in frame2):
        return None
    
    pids1 = frame1['track_id'].numpy().astype(int)
    pids2 = frame2['track_id'].numpy().astype(int)
    
    if len(pids1) == 1 and len(pids2) == 1:
        j1 = frame1['joints_world'][0].numpy()
        j2 = frame2['joints_world'][0].numpy()
        t1 = frame1['trans_world'][0].numpy()
        t2 = frame2['trans_world'][0].numpy()
        
        if np.linalg.norm(t1 - t2) > max_trans_distance:
            return None
        
        return j1, j2, t1, t2
        
    common = set(pids1) & set(pids2)
    if not common: 
        return None
    
    pid = sorted(common)[0]
    idx1 = list(pids1).index(pid)
    idx2 = list(pids2).index(pid)
    
    j1 = frame1['joints_world'][idx1].numpy()
    j2 = frame2['joints_world'][idx2].numpy()
    t1 = frame1['trans_world'][idx1].numpy()
    t2 = frame2['trans_world'][idx2].numpy()
    
    if np.linalg.norm(t1 - t2) > max_trans_distance:
        return None
    
    return j1, j2, t1, t2

def procrustes_align_two_poses(joints1, joints2, trans1, trans2):
    mu1 = np.mean(joints1, axis=0)
    mu2 = np.mean(joints2, axis=0)
    j1c = joints1 - mu1
    j2c = joints2 - mu2

    H = j1c.T @ j2c
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
        
    if np.linalg.norm((j1c @ R) - j2c) > np.linalg.norm(j1c - j2c):
        R = np.eye(3)

    s = 1.0
    pa_joints1 = (j1c @ R) * s + mu2
    pa_trans1 = ((trans1 - mu1) @ R) * s + mu2
    
    return pa_joints1, joints2, pa_trans1, trans2

def compute_frame_errors(joints1, joints2, trans1=None, trans2=None, pose1=None, pose2=None):
    """
    Compute frame alignment errors.
    Safely handles flattened tensors, diverse architectures, and masks NaNs for SVD.
    """
    import numpy as np

    if hasattr(joints1, 'cpu'): joints1 = joints1.detach().cpu().numpy()
    if hasattr(joints2, 'cpu'): joints2 = joints2.detach().cpu().numpy()
    
    joints1 = np.asarray(joints1).reshape(-1, 3)
    joints2 = np.asarray(joints2).reshape(-1, 3)

    trans_l2 = np.nan
    if trans1 is not None and trans2 is not None:
        if hasattr(trans1, 'cpu'): trans1 = trans1.detach().cpu().numpy()
        if hasattr(trans2, 'cpu'): trans2 = trans2.detach().cpu().numpy()
        t1, t2 = np.asarray(trans1).flatten(), np.asarray(trans2).flatten()
        if not (np.isnan(t1).any() or np.isnan(t2).any()):
            trans_l2 = float(np.linalg.norm(t1 - t2))

    # If the ENTIRE array is NaN (ghost padding), skip gracefully
    if np.isnan(joints1).all() or np.isnan(joints2).all():
        return {
            'trans_l2': np.nan, 'pose_l2': np.nan, 'pose_l2_procrustes': np.nan,
            'pa_mpjpe': np.nan, 'mpjpe': np.nan,
            'per_joint_l2': None, 'per_joint_l2_procrustes': None
        }

    # 1. MPJPE (Raw Distance)
    diff = joints1 - joints2
    per_joint_l2 = np.linalg.norm(diff, axis=1)
    mpjpe = float(np.nanmean(per_joint_l2))

    # Identify mutually valid joints to prevent SVD crashes
    valid = ~np.isnan(joints1).any(axis=1) & ~np.isnan(joints2).any(axis=1)

    # 2. Centered Pose L2
    if valid.sum() > 0:
        j1_c = joints1 - np.nanmean(joints1, axis=0)
        j2_c = joints2 - np.nanmean(joints2, axis=0)
        pose_l2 = float(np.nanmean(np.linalg.norm(j1_c - j2_c, axis=1)))
    else:
        pose_l2 = np.nan

    # 3. Procrustes Alignment (Only on valid joints)
    if valid.sum() >= 3:
        j1_v, j2_v = joints1[valid], joints2[valid]
        mu1, mu2 = j1_v.mean(0), j2_v.mean(0)
        j1_c_v, j2_c_v = j1_v - mu1, j2_v - mu2
        
        H = j1_c_v.T @ j2_c_v
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T
            
        j1_aligned = (joints1 - mu1) @ R.T + mu2
        diff_pa = j1_aligned - joints2
        per_joint_l2_procrustes = np.linalg.norm(diff_pa, axis=1)
        pa_mpjpe = float(np.nanmean(per_joint_l2_procrustes[valid]))
    else:
        per_joint_l2_procrustes = np.full_like(per_joint_l2, np.nan)
        pa_mpjpe = np.nan

    return {
        'trans_l2': trans_l2,
        'pose_l2': pose_l2,
        'pose_l2_procrustes': pa_mpjpe,
        'pa_mpjpe': pa_mpjpe,
        'mpjpe': mpjpe,
        'per_joint_l2': per_joint_l2,
        'per_joint_l2_procrustes': per_joint_l2_procrustes
    }

def compute_all_frame_errors(world4d1, world4d2):
    """
    Compute frame-by-frame errors between two world4d dictionaries.

    Matches people by PID (assumes match_pid_ids has already been called to align PIDs).
    Returns errors for ALL matched PIDs per frame.

    Returns:
        res: Dictionary with keys:
            - 'frame_idx': (N,) array of frame indices
            - 'timestamp': (N,) array of timestamps
            - 'pids': list of lists, pids[i] = PIDs matched in frame i
            - 'trans_l2': list of arrays, trans_l2[i] = (num_matched,) errors for frame i
            - 'pose_l2': list of arrays, pose_l2[i] = (num_matched,) errors for frame i
            - 'pose_l2_procrustes': list of arrays
            - 'per_joint_l2': list of arrays, per_joint_l2[i] = (num_matched, 25) errors
            - 'per_joint_l2_procrustes': list of arrays
            - 'has_match': (N,) boolean array, True if any matches in that frame
            - 'num_matches': (N,) array of number of matched PIDs per frame
    """
    shared_frames = sorted(set(world4d1.keys()) & set(world4d2.keys()))
    
    # store errors as a dictionary
    res = {
        'frame_idx': [],
        'timestamp': [],
        'pids': [],
        'trans_l2': [],
        'pose_l2': [],
        'pose_l2_procrustes': [],
        'mpjpe': [],
        'per_joint_l2': [],
        'per_joint_l2_procrustes': [],
        'has_match': [],
        'num_matches': [],
    }

    empty_keys = ['trans_l2', 'pose_l2', 'pose_l2_procrustes', 'mpjpe', 'per_joint_l2', 'per_joint_l2_procrustes']

    for f in shared_frames:

        frame1 = world4d1[f]
        frame2 = world4d2[f]

        res['frame_idx'].append(f)
        res['timestamp'].append(frame1.get('global_timestamp', f))

        # Check if both frames have people
        has_p1 = len(frame1.get('track_id', [])) > 0
        has_p2 = len(frame2.get('track_id', [])) > 0

        # if only world4d[frame_idx] frame has people don't calculate errors:
        if not (has_p1 and has_p2):
            res['pids'].append([])
            for k in empty_keys:
                res[k].append(np.array([]))
            res['has_match'].append(False)
            res['num_matches'].append(0)
            continue

        # Find common PIDs (people visible in both cameras)
        # Convert track_id tensors to Python ints for reliable set comparison
        pids1_raw = frame1['track_id']
        pids2_raw = frame2['track_id']
        pids1 = pids1_raw.numpy().astype(int) if hasattr(pids1_raw, 'numpy') else np.array(pids1_raw).astype(int)
        pids2 = pids2_raw.numpy().astype(int) if hasattr(pids2_raw, 'numpy') else np.array(pids2_raw).astype(int)
        common_pids = sorted(set(pids1.tolist()) & set(pids2.tolist()))

        if not common_pids:
            # Fallback: spatial matching when PID matching fails (e.g. GVHMR frequent re-ID)
            spatial_matches = extract_matched_joints_spatial(frame1, frame2)
            if not spatial_matches:
                res['pids'].append([])
                for k in empty_keys:
                    res[k].append(np.array([]))
                res['has_match'].append(False)
                res['num_matches'].append(0)
                continue
            # Use frame1's actual PIDs for the matched people (avoids str/int sort errors)
            frame_pids_sp = [int(pids1[match['idx1']]) for match in spatial_matches]
            frame_trans_l2_sp, frame_pose_l2_sp, frame_pose_l2_proc_sp = [], [], []
            frame_mpjpe_sp, frame_per_joint_l2_sp, frame_per_joint_l2_proc_sp = [], [], []
            for match in spatial_matches:
                err = compute_frame_errors(match['joints1'], match['joints2'],
                                           match['trans1'], match['trans2'])
                frame_trans_l2_sp.append(err['trans_l2'])
                frame_pose_l2_sp.append(err['pose_l2'])
                frame_pose_l2_proc_sp.append(err['pose_l2_procrustes'])
                frame_mpjpe_sp.append(err['mpjpe'])
                frame_per_joint_l2_sp.append(err['per_joint_l2'])
                frame_per_joint_l2_proc_sp.append(err['per_joint_l2_procrustes'])
            res['pids'].append(frame_pids_sp)
            res['trans_l2'].append(np.array(frame_trans_l2_sp))
            res['pose_l2'].append(np.array(frame_pose_l2_sp))
            res['pose_l2_procrustes'].append(np.array(frame_pose_l2_proc_sp))
            res['mpjpe'].append(np.array(frame_mpjpe_sp))
            res['per_joint_l2'].append(np.array(frame_per_joint_l2_sp))
            res['per_joint_l2_procrustes'].append(np.array(frame_per_joint_l2_proc_sp))
            res['has_match'].append(True)
            res['num_matches'].append(len(spatial_matches))
            continue

        # Get joints and translations
        joints1 = frame1['joints_world'].numpy() if hasattr(frame1['joints_world'], 'numpy') else np.array(frame1['joints_world'])
        joints2 = frame2['joints_world'].numpy() if hasattr(frame2['joints_world'], 'numpy') else np.array(frame2['joints_world'])
        trans1 = frame1['trans_world'].numpy() if hasattr(frame1['trans_world'], 'numpy') else np.array(frame1['trans_world'])
        trans2 = frame2['trans_world'].numpy() if hasattr(frame2['trans_world'], 'numpy') else np.array(frame2['trans_world'])

        # Compute errors for each matched PID
        frame_pids = []
        frame_trans_l2 = []
        frame_pose_l2 = []
        frame_pose_l2_proc = []
        frame_mpjpe = []
        frame_per_joint_l2 = []
        frame_per_joint_l2_proc = []

        for pid in common_pids:
            idx1 = list(pids1).index(pid)
            idx2 = list(pids2).index(pid)

            j1 = joints1[idx1]
            j2 = joints2[idx2]
            t1 = trans1[idx1]
            t2 = trans2[idx2]

            # Compute errors for this PID
            err = compute_frame_errors(j1, j2, t1, t2)

            frame_pids.append(pid)
            frame_trans_l2.append(err['trans_l2'])
            frame_pose_l2.append(err['pose_l2'])
            frame_pose_l2_proc.append(err['pose_l2_procrustes'])
            frame_mpjpe.append(err['mpjpe'])
            frame_per_joint_l2.append(err['per_joint_l2'])
            frame_per_joint_l2_proc.append(err['per_joint_l2_procrustes'])

        res['pids'].append(frame_pids)
        res['trans_l2'].append(np.array(frame_trans_l2))
        res['pose_l2'].append(np.array(frame_pose_l2))
        res['pose_l2_procrustes'].append(np.array(frame_pose_l2_proc))
        res['mpjpe'].append(np.array(frame_mpjpe))
        res['per_joint_l2'].append(np.array(frame_per_joint_l2))
        res['per_joint_l2_procrustes'].append(np.array(frame_per_joint_l2_proc))
        res['has_match'].append(True)
        res['num_matches'].append(len(common_pids))

    # Convert to numpy arrays where appropriate
    res['frame_idx'] = np.array(res['frame_idx'])
    res['timestamp'] = np.array(res['timestamp'])
    res['has_match'] = np.array(res['has_match'])
    res['num_matches'] = np.array(res['num_matches'])

    # Add aggregated mean values for backward compatibility with plotting functions
    # These are flat arrays with one value per frame (mean across all matched PIDs)
    n_frames = len(res['trans_l2'])

    def _mean_or_nan(arr_list, idx):
        return np.mean(arr_list[idx]) if len(arr_list[idx]) > 0 else np.nan

    res['trans_l2_mean'] = np.array([_mean_or_nan(res['trans_l2'], i) for i in range(n_frames)])
    res['pose_l2_mean'] = np.array([_mean_or_nan(res['pose_l2'], i) for i in range(n_frames)])
    res['pose_l2_procrustes_mean'] = np.array([_mean_or_nan(res['pose_l2_procrustes'], i) for i in range(n_frames)])
    res['mpjpe_mean'] = np.array([_mean_or_nan(res['mpjpe'], i) for i in range(n_frames)])

    return res

def spatial_fusion(world4d_1, world4d_2):
    """
    Fuse two temporally-aligned world4d dictionaries by averaging poses.

    Matches people by PID (assumes match_pid_ids has already been called to align PIDs).
    Fuses all people that have matching PIDs in both cameras.

    Args:
        world4d_1: First world4d dictionary (temporally aligned)
        world4d_2: Second world4d dictionary (temporally aligned)

    Returns:
        world4d_fused: Fused world4d dictionary with averaged poses for all matched people
    """

    world4d_fused = {}
    common_keys = sorted(set(world4d_1.keys()) & set(world4d_2.keys()))

    for frame_idx in common_keys:
        frame1 = world4d_1[frame_idx]
        frame2 = world4d_2[frame_idx]

        # Check if both frames have people
        has_p1 = len(frame1.get('track_id', [])) > 0
        has_p2 = len(frame2.get('track_id', [])) > 0

        if not (has_p1 and has_p2 and 'joints_world' in frame1 and 'joints_world' in frame2):
            continue

        # Get PIDs from both frames
        pids1 = frame1['track_id'].numpy().astype(int) if hasattr(frame1['track_id'], 'numpy') else np.array(frame1['track_id']).astype(int)
        pids2 = frame2['track_id'].numpy().astype(int) if hasattr(frame2['track_id'], 'numpy') else np.array(frame2['track_id']).astype(int)

        # Find common PIDs
        common_pids = sorted(set(pids1) & set(pids2))

        if not common_pids:
            continue

        # Get data arrays
        joints1 = frame1['joints_world'].numpy() if hasattr(frame1['joints_world'], 'numpy') else np.array(frame1['joints_world'])
        joints2 = frame2['joints_world'].numpy() if hasattr(frame2['joints_world'], 'numpy') else np.array(frame2['joints_world'])
        trans1 = frame1['trans_world'].numpy() if hasattr(frame1['trans_world'], 'numpy') else np.array(frame1['trans_world'])
        trans2 = frame2['trans_world'].numpy() if hasattr(frame2['trans_world'], 'numpy') else np.array(frame2['trans_world'])

        # Process each matched PID
        all_joints_fused = []
        all_trans_fused = []
        all_track_ids = []

        for pid in common_pids:
            idx1 = list(pids1).index(pid)
            idx2 = list(pids2).index(pid)

            j1 = joints1[idx1]  # (25, 3)
            j2 = joints2[idx2]  # (25, 3)
            t1 = trans1[idx1]   # (3,)
            t2 = trans2[idx2]   # (3,)

            # Average the joints and translation
            j_avg = (j1 + j2) / 2.0
            t_avg = (t1 + t2) / 2.0

            all_joints_fused.append(j_avg)
            all_trans_fused.append(t_avg)
            all_track_ids.append(pid)

        # Build fused frame with all matched people
        # Copy metadata from frame1
        fused_frame = {
            'camera': frame1.get('camera', np.eye(4)),
            'relative_timestamp': frame1.get('relative_timestamp'),
            'global_timestamp': frame1.get('global_timestamp'),
            'global_time_start': frame1.get('global_time_start'),
            'phmrworld_to_tennisworld': frame1.get('phmrworld_to_tennisworld'),
        }

        # Stack all people into tensors with shape (N, ...)
        fused_frame['joints_world'] = torch.from_numpy(
            np.stack(all_joints_fused, axis=0)
        ).float()  # (N, 25, 3)
        fused_frame['trans_world'] = torch.from_numpy(
            np.stack(all_trans_fused, axis=0)
        ).float()  # (N, 3)
        fused_frame['track_id'] = torch.tensor(all_track_ids)  # (N,)

        # Store camera matrices
        fused_frame['camera_1'] = frame1.get('camera', np.eye(4))
        fused_frame['camera_2'] = frame2.get('camera', np.eye(4))

        # Store camera intrinsics for RGB projection
        fused_frame['K_1'] = frame1.get('K')
        fused_frame['K_2'] = frame2.get('K')

        # Store original RGB frame info (None if frame was temporally interpolated)
        fused_frame['og_rgb_frame_1'] = frame1.get('og_rgb_frame')
        fused_frame['og_rgb_frame_2'] = frame2.get('og_rgb_frame')
        fused_frame['og_video_path_1'] = frame1.get('og_video_path')
        fused_frame['og_video_path_2'] = frame2.get('og_video_path')

        world4d_fused[frame_idx] = fused_frame

    return world4d_fused


def compute_mle_fusion(p1, p2, sigma1_inv, sigma2_inv):
    """
    Compute MLE estimate of true position given two noisy observations.

    p_hat = (Σ₁⁻¹ + Σ₂⁻¹)⁻¹ @ (Σ₁⁻¹ @ p1 + Σ₂⁻¹ @ p2)

    Args:
        p1: First observation (3,) numpy array
        p2: Second observation (3,) numpy array
        sigma1_inv: Inverse covariance of first observation (3, 3)
        sigma2_inv: Inverse covariance of second observation (3, 3)

    Returns:
        p_hat: MLE estimate (3,) numpy array
    """
    precision_sum = sigma1_inv + sigma2_inv
    weighted_sum = sigma1_inv @ p1 + sigma2_inv @ p2
    p_hat = np.linalg.solve(precision_sum, weighted_sum)
    return p_hat


def compute_depth_from_camera(point_world, camera_center, r_c2w):
    """
    Compute the depth (distance along camera's optical axis) of a point.

    Args:
        point_world: Point in world coordinates (3,)
        camera_center: Camera center in world coordinates (3,)
        r_c2w: Camera-to-world rotation matrix (3, 3)

    Returns:
        depth: Distance along camera's z-axis (optical axis)
    """
    # Vector from camera to point in world coordinates
    vec_world = point_world - camera_center
    # Camera z-axis in world coordinates (third column of R_c2w)
    z_axis_world = r_c2w[:, 2]
    # Depth is the projection onto the camera's z-axis
    depth = np.dot(vec_world, z_axis_world)
    return max(depth, 0.1)  # Clamp to minimum depth to avoid numerical issues


def build_depth_covariance_world(r_c2w, depth_uncertainty=1.0, xy_uncertainty=0.1):
    """
    Build covariance matrix in world coordinates for a camera's depth uncertainty.

    The camera has high uncertainty along its depth (z) axis and low uncertainty
    in the image plane (x, y). This covariance is rotated to world coordinates.

    Σ_world = R_c2w @ Σ_cam @ R_c2w.T

    Args:
        r_c2w: Camera-to-world rotation matrix (3, 3)
        depth_uncertainty: Variance along camera's depth axis (meters²)
        xy_uncertainty: Variance in image plane (meters²)

    Returns:
        sigma_world: Covariance matrix in world coordinates (3, 3)
    """
    # Covariance in camera coordinates: low uncertainty in x,y, high in z (depth)
    sigma_cam = np.diag([xy_uncertainty, xy_uncertainty, depth_uncertainty])
    # Transform to world coordinates
    sigma_world = r_c2w @ sigma_cam @ r_c2w.T
    return sigma_world


def build_depth_covariance_world_distance_dependent(
    r_c2w, point_world, camera_center,
    sigma_0=0.1, alpha=0.05, xy_uncertainty=0.01
):
    """
    Build covariance matrix with distance-dependent depth uncertainty.

    σ_depth(d) = σ_0 + α·d

    where d is the depth (distance along optical axis) from camera to point.

    Args:
        r_c2w: Camera-to-world rotation matrix (3, 3)
        point_world: Point in world coordinates (3,)
        camera_center: Camera center in world coordinates (3,)
        sigma_0: Base depth uncertainty (meters²) at zero distance
        alpha: Scaling factor for distance-dependent uncertainty (meters² per meter)
        xy_uncertainty: Variance in image plane (meters²)

    Returns:
        sigma_world: Covariance matrix in world coordinates (3, 3)
    """
    # Compute depth from camera
    depth = compute_depth_from_camera(point_world, camera_center, r_c2w)

    # Distance-dependent depth uncertainty: σ_depth = σ_0 + α·d
    depth_uncertainty = sigma_0 + alpha * depth

    # Build and return covariance in world coordinates
    return build_depth_covariance_world(r_c2w, depth_uncertainty, xy_uncertainty)


def spatial_fusion_mle(
    world4d_1, world4d_2,
    sigma_0=0.1, alpha=0.05, xy_uncertainty=0.01,
    use_distance_dependent=True
):
    """
    Fuse two temporally-aligned world4d dictionaries via MLE.

    Uses precision-weighted averaging to combine pose estimates, accounting for
    anisotropic uncertainty along each camera's depth axis. Optionally uses
    distance-dependent depth uncertainty: σ_depth(d) = σ_0 + α·d

    Matches people by PID (assumes match_pid_ids has already been called to align PIDs).

    Args:
        world4d_1: First world4d dictionary (temporally aligned)
        world4d_2: Second world4d dictionary (temporally aligned)
        sigma_0: Base depth uncertainty (meters²) at zero distance (default: 0.1)
        alpha: Scaling factor for distance-dependent uncertainty (default: 0.05)
        xy_uncertainty: Variance in camera image plane in meters² (default: 0.01)
        use_distance_dependent: If True, use distance-dependent uncertainty.
                                If False, use constant depth_uncertainty=sigma_0.

    Returns:
        world4d_fused: Fused world4d dictionary with MLE-optimal poses.
                       Each frame contains N people (all matched people from both views).
                       Also contains 'camera_1_data' and 'camera_2_data' lists with
                       the original poses from each camera view for each matched person.
    """
    world4d_fused = {}
    # Use union of keys so ALL frames from both cameras appear in output.
    # After combine_world4ds_with_time_offset both aligned dicts already share
    # the same key set (0..N-1), so union == intersection here, but this is
    # future-proof and makes intent clear.
    all_keys = sorted(set(world4d_1.keys()) | set(world4d_2.keys()))

    if not all_keys:
        return world4d_fused

    # Get camera parameters (assuming static cameras, use first frame with camera data)
    first_key = all_keys[0]
    ref_frame_1 = world4d_1.get(first_key, world4d_2.get(first_key, {}))
    ref_frame_2 = world4d_2.get(first_key, world4d_1.get(first_key, {}))
    cam1 = ref_frame_1.get('camera', np.eye(4))
    cam2 = ref_frame_2.get('camera', np.eye(4))
    r_c2w_1 = cam1[:3, :3]
    r_c2w_2 = cam2[:3, :3]
    c1 = cam1[:3, 3]  # Camera 1 center
    c2 = cam2[:3, 3]  # Camera 2 center

    # For constant uncertainty mode, precompute covariances
    if not use_distance_dependent:
        sigma1_world = build_depth_covariance_world(r_c2w_1, sigma_0, xy_uncertainty)
        sigma2_world = build_depth_covariance_world(r_c2w_2, sigma_0, xy_uncertainty)
        sigma1_inv_const = np.linalg.inv(sigma1_world)
        sigma2_inv_const = np.linalg.inv(sigma2_world)

    for frame_idx in all_keys:
        frame1 = world4d_1.get(frame_idx)
        frame2 = world4d_2.get(frame_idx)

        # Build base frame metadata from whichever camera has this frame
        ref_frame = frame1 if frame1 is not None else frame2

        # Check if each frame has people with world joints
        has_p1 = (frame1 is not None and
                  len(frame1.get('track_id', [])) > 0 and
                  'joints_world' in frame1)
        has_p2 = (frame2 is not None and
                  len(frame2.get('track_id', [])) > 0 and
                  'joints_world' in frame2)

        # --- Case: neither camera has people → emit empty frame with metadata ---
        if not has_p1 and not has_p2:
            world4d_fused[frame_idx] = {
                'track_id': torch.tensor([], dtype=torch.long),
                'pid_source': [],   # 'cam1', 'cam2', or 'both' for each PID
                'camera': ref_frame.get('camera', np.eye(4)),
                'camera_1': frame1.get('camera', np.eye(4)) if frame1 else np.eye(4),
                'camera_2': frame2.get('camera', np.eye(4)) if frame2 else np.eye(4),
                'K_calib_1': frame1.get('K_calib') if frame1 else None,
                'K_calib_2': frame2.get('K_calib') if frame2 else None,
                'relative_timestamp': ref_frame.get('relative_timestamp'),
                'global_timestamp': ref_frame.get('global_timestamp'),
                'global_time_start': ref_frame.get('global_time_start'),
                'phmrworld_to_tennisworld': ref_frame.get('phmrworld_to_tennisworld'),
                'og_rgb_frame_1': frame1.get('og_rgb_frame') if frame1 else None,
                'og_rgb_frame_2': frame2.get('og_rgb_frame') if frame2 else None,
                'og_video_path_1': frame1.get('og_video_path') if frame1 else None,
                'og_video_path_2': frame2.get('og_video_path') if frame2 else None,
                'camera_1_data': [],
                'camera_2_data': [],
            }
            continue

        # --- Case: only one camera has people → passthrough without fusion ---
        if has_p1 != has_p2:
            source_frame = frame1 if has_p1 else frame2
            src_pids = source_frame['track_id']
            src_pids_arr = src_pids.numpy().astype(int) if hasattr(src_pids, 'numpy') else np.array(src_pids).astype(int)
            # After match_pid_ids, PIDs are already globally consistent across
            # cameras (same player → same PID).  No offset is needed.
            mapped_pids = src_pids_arr
            source_label = 'cam1' if has_p1 else 'cam2'
            fused_frame = {
                'joints_world': source_frame['joints_world'],
                'trans_world': source_frame['trans_world'],
                'track_id': torch.tensor(mapped_pids, dtype=torch.long),
                'pid_source': [source_label] * len(mapped_pids),
                'camera': ref_frame.get('camera', np.eye(4)),
                'camera_1': frame1.get('camera', np.eye(4)) if frame1 else np.eye(4),
                'camera_2': frame2.get('camera', np.eye(4)) if frame2 else np.eye(4),
                'K_calib_1': frame1.get('K_calib') if frame1 else None,
                'K_calib_2': frame2.get('K_calib') if frame2 else None,
                'relative_timestamp': ref_frame.get('relative_timestamp'),
                'global_timestamp': ref_frame.get('global_timestamp'),
                'global_time_start': ref_frame.get('global_time_start'),
                'phmrworld_to_tennisworld': ref_frame.get('phmrworld_to_tennisworld'),
                'og_rgb_frame_1': frame1.get('og_rgb_frame') if frame1 else None,
                'og_rgb_frame_2': frame2.get('og_rgb_frame') if frame2 else None,
                'og_video_path_1': frame1.get('og_video_path') if frame1 else None,
                'og_video_path_2': frame2.get('og_video_path') if frame2 else None,
            }
            # Copy SMPL-X params if present
            for key in ('pose', 'shape', 'trans', 'pose_world'):
                if key in source_frame:
                    fused_frame[key] = source_frame[key]
            # Camera data lists: only the populated camera contributes.
            # Use mapped_pids so the pid field reflects the fused-space PID.
            cam1_data = [{'joints_world': source_frame['joints_world'].numpy()[i] if hasattr(source_frame['joints_world'], 'numpy') else source_frame['joints_world'][i],
                          'trans_world': source_frame['trans_world'].numpy()[i] if hasattr(source_frame['trans_world'], 'numpy') else source_frame['trans_world'][i],
                          'pid': int(mapped_pids[i]), 'idx': i} for i in range(len(mapped_pids))]
            if has_p1:
                fused_frame['camera_1_data'] = cam1_data
                fused_frame['camera_2_data'] = []
            else:
                fused_frame['camera_1_data'] = []
                fused_frame['camera_2_data'] = cam1_data
            world4d_fused[frame_idx] = fused_frame
            continue

        # --- Case: both cameras have people → attempt MLE fusion ---
        # Get PIDs from both frames
        pids1 = frame1['track_id'].numpy().astype(int) if hasattr(frame1['track_id'], 'numpy') else np.array(frame1['track_id']).astype(int)
        pids2 = frame2['track_id'].numpy().astype(int) if hasattr(frame2['track_id'], 'numpy') else np.array(frame2['track_id']).astype(int)

        # Find common PIDs (will be fused); unmatched PIDs are passed through
        common_pids = sorted(set(pids1) & set(pids2))
        only_in_1 = sorted(set(pids1) - set(pids2))
        only_in_2 = sorted(set(pids2) - set(pids1))

        # If truly no overlap at all, merge people from both cameras without fusion
        if not common_pids:
            joints1_arr = frame1['joints_world'].numpy() if hasattr(frame1['joints_world'], 'numpy') else np.array(frame1['joints_world'])
            trans1_arr = frame1['trans_world'].numpy() if hasattr(frame1['trans_world'], 'numpy') else np.array(frame1['trans_world'])
            joints2_arr = frame2['joints_world'].numpy() if hasattr(frame2['joints_world'], 'numpy') else np.array(frame2['joints_world'])
            trans2_arr = frame2['trans_world'].numpy() if hasattr(frame2['trans_world'], 'numpy') else np.array(frame2['trans_world'])

            all_joints = np.concatenate([joints1_arr, joints2_arr], axis=0)
            all_trans = np.concatenate([trans1_arr, trans2_arr], axis=0)
            # After match_pid_ids, PIDs are globally consistent: same player → same
            # PID in both cameras, different players → different PIDs.  No offset
            # is needed; just concatenate directly.
            all_pids = list(pids1) + list(pids2)
            all_pid_sources = ['cam1'] * len(pids1) + ['cam2'] * len(pids2)

            fused_frame = {
                'joints_world': torch.from_numpy(all_joints).float(),
                'trans_world': torch.from_numpy(all_trans).float(),
                'track_id': torch.tensor(all_pids, dtype=torch.long),
                'pid_source': all_pid_sources,
                'camera': frame1.get('camera', np.eye(4)),
                'camera_1': frame1.get('camera', np.eye(4)),
                'camera_2': frame2.get('camera', np.eye(4)),
                'K_calib_1': frame1.get('K_calib'),
                'K_calib_2': frame2.get('K_calib'),
                'relative_timestamp': frame1.get('relative_timestamp'),
                'global_timestamp': frame1.get('global_timestamp'),
                'global_time_start': frame1.get('global_time_start'),
                'phmrworld_to_tennisworld': frame1.get('phmrworld_to_tennisworld'),
                'og_rgb_frame_1': frame1.get('og_rgb_frame'),
                'og_rgb_frame_2': frame2.get('og_rgb_frame'),
                'og_video_path_1': frame1.get('og_video_path'),
                'og_video_path_2': frame2.get('og_video_path'),
                # No matched pairs → no cross-camera error to compute
                'camera_1_data': [],
                'camera_2_data': [],
            }
            world4d_fused[frame_idx] = fused_frame
            continue

        # Get data arrays
        joints1 = frame1['joints_world'].numpy() if hasattr(frame1['joints_world'], 'numpy') else np.array(frame1['joints_world'])
        joints2 = frame2['joints_world'].numpy() if hasattr(frame2['joints_world'], 'numpy') else np.array(frame2['joints_world'])
        trans1 = frame1['trans_world'].numpy() if hasattr(frame1['trans_world'], 'numpy') else np.array(frame1['trans_world'])
        trans2 = frame2['trans_world'].numpy() if hasattr(frame2['trans_world'], 'numpy') else np.array(frame2['trans_world'])

        # Check if SMPL-X params exist
        has_smplx_1 = 'pose' in frame1 and 'shape' in frame1 and 'trans' in frame1
        has_smplx_2 = 'pose' in frame2 and 'shape' in frame2 and 'trans' in frame2
        fuse_smplx = has_smplx_1 and has_smplx_2

        # Process each matched PID
        all_joints_fused = []
        all_trans_fused = []
        all_track_ids = []
        all_pid_sources_fused = []
        all_camera_1_data = []
        all_camera_2_data = []
        all_pose_fused = []
        all_shape_fused = []
        all_smplx_trans_fused = []

        for pid in common_pids:
            idx1 = list(pids1).index(pid)
            idx2 = list(pids2).index(pid)

            j1 = joints1[idx1]  # (25, 3)
            j2 = joints2[idx2]  # (25, 3)
            t1 = trans1[idx1]   # (3,)
            t2 = trans2[idx2]   # (3,)

            # MLE fusion for joints: apply to each joint independently
            j_avg = np.zeros_like(j1)
            for joint_idx in range(j1.shape[0]):
                p1 = j1[joint_idx]
                p2 = j2[joint_idx]

                if use_distance_dependent:
                    sigma1_world = build_depth_covariance_world_distance_dependent(
                        r_c2w_1, p1, c1, sigma_0, alpha, xy_uncertainty
                    )
                    sigma2_world = build_depth_covariance_world_distance_dependent(
                        r_c2w_2, p2, c2, sigma_0, alpha, xy_uncertainty
                    )
                    sigma1_inv = np.linalg.inv(sigma1_world)
                    sigma2_inv = np.linalg.inv(sigma2_world)
                else:
                    sigma1_inv = sigma1_inv_const
                    sigma2_inv = sigma2_inv_const

                j_avg[joint_idx] = compute_mle_fusion(p1, p2, sigma1_inv, sigma2_inv)

            # MLE fusion for translation
            if use_distance_dependent:
                sigma1_world = build_depth_covariance_world_distance_dependent(
                    r_c2w_1, t1, c1, sigma_0, alpha, xy_uncertainty
                )
                sigma2_world = build_depth_covariance_world_distance_dependent(
                    r_c2w_2, t2, c2, sigma_0, alpha, xy_uncertainty
                )
                sigma1_inv = np.linalg.inv(sigma1_world)
                sigma2_inv = np.linalg.inv(sigma2_world)
            else:
                sigma1_inv = sigma1_inv_const
                sigma2_inv = sigma2_inv_const

            t_avg = compute_mle_fusion(t1, t2, sigma1_inv, sigma2_inv)

            all_joints_fused.append(j_avg)
            all_trans_fused.append(t_avg)
            all_track_ids.append(pid)
            all_pid_sources_fused.append('both')

            # Fuse SMPL-X parameters if available
            if fuse_smplx:
                # Get SMPL-X params for this person
                pose1 = frame1['pose'][idx1].numpy() if hasattr(frame1['pose'], 'numpy') else np.array(frame1['pose'][idx1])
                pose2 = frame2['pose'][idx2].numpy() if hasattr(frame2['pose'], 'numpy') else np.array(frame2['pose'][idx2])
                shape1 = frame1['shape'][idx1].numpy() if hasattr(frame1['shape'], 'numpy') else np.array(frame1['shape'][idx1])
                shape2 = frame2['shape'][idx2].numpy() if hasattr(frame2['shape'], 'numpy') else np.array(frame2['shape'][idx2])
                smplx_trans1 = frame1['trans'][idx1].numpy() if hasattr(frame1['trans'], 'numpy') else np.array(frame1['trans'][idx1])
                smplx_trans2 = frame2['trans'][idx2].numpy() if hasattr(frame2['trans'], 'numpy') else np.array(frame2['trans'][idx2])

                # Compute MLE weight based on depth uncertainty at the person's translation
                # Use the precision (inverse variance) as weights
                if use_distance_dependent:
                    sigma1_trans = build_depth_covariance_world_distance_dependent(
                        r_c2w_1, t1, c1, sigma_0, alpha, xy_uncertainty
                    )
                    sigma2_trans = build_depth_covariance_world_distance_dependent(
                        r_c2w_2, t2, c2, sigma_0, alpha, xy_uncertainty
                    )
                else:
                    sigma1_trans = build_depth_covariance_world(r_c2w_1, sigma_0, xy_uncertainty)
                    sigma2_trans = build_depth_covariance_world(r_c2w_2, sigma_0, xy_uncertainty)

                # Compute scalar weights from trace of precision matrices
                # Higher precision (lower uncertainty) = higher weight
                prec1 = 1.0 / np.trace(sigma1_trans)
                prec2 = 1.0 / np.trace(sigma2_trans)
                w1 = prec1 / (prec1 + prec2)
                w2 = prec2 / (prec1 + prec2)

                # Fuse pose using weighted SLERP
                pose1 = pose1.reshape(-1, 3)
                pose2 = pose2.reshape(-1, 3)
                n_joints = pose1.shape[0]
                pose_fused = np.zeros_like(pose1)

                for j in range(n_joints):
                    angle1 = np.linalg.norm(pose1[j])
                    angle2 = np.linalg.norm(pose2[j])

                    if angle1 < 1e-8 and angle2 < 1e-8:
                        pose_fused[j] = np.zeros(3)
                    elif angle1 < 1e-8:
                        pose_fused[j] = pose2[j] * w2
                    elif angle2 < 1e-8:
                        pose_fused[j] = pose1[j] * w1
                    else:
                        # Use weighted SLERP: t=w2 means weight w2 towards pose2
                        rot1 = Rotation.from_rotvec(pose1[j])
                        rot2 = Rotation.from_rotvec(pose2[j])
                        key_rots = Rotation.concatenate([rot1, rot2])
                        slerp = Slerp([0, 1], key_rots)
                        rot_fused = slerp(w2)  # w2=0 -> rot1, w2=1 -> rot2
                        pose_fused[j] = rot_fused.as_rotvec()

                all_pose_fused.append(pose_fused.flatten())

                # Fuse shape using weighted average
                shape_fused = w1 * shape1.flatten() + w2 * shape2.flatten()
                all_shape_fused.append(shape_fused)

                # Fuse SMPL-X translation using weighted average
                smplx_trans_fused = w1 * smplx_trans1.flatten() + w2 * smplx_trans2.flatten()
                all_smplx_trans_fused.append(smplx_trans_fused)

            # Store original data for each matched person
            all_camera_1_data.append({
                'joints_world': j1,
                'trans_world': t1,
                'pid': pid,
                'idx': idx1,
            })
            all_camera_2_data.append({
                'joints_world': j2,
                'trans_world': t2,
                'pid': pid,
                'idx': idx2,
            })

        # Passthrough unmatched PIDs from camera 1 (no cross-camera error for these)
        for pid in only_in_1:
            i1 = list(pids1).index(pid)
            all_joints_fused.append(joints1[i1])
            all_trans_fused.append(trans1[i1])
            all_track_ids.append(pid)
            all_pid_sources_fused.append('cam1')
            # Do NOT add to camera_data — no matched counterpart in camera 2

        # Passthrough unmatched PIDs from camera 2.
        # After match_pid_ids, camera-2 PIDs are already globally consistent:
        # matched players have cam1's PID value, unmatched players have fresh
        # IDs above max(cam1_pids). No further offset is needed.
        for pid in only_in_2:
            i2 = list(pids2).index(pid)
            all_joints_fused.append(joints2[i2])
            all_trans_fused.append(trans2[i2])
            all_track_ids.append(pid)
            all_pid_sources_fused.append('cam2')
            # Do NOT add to camera_data — no matched counterpart in camera 1

        # Build fused frame with all matched + unmatched people
        fused_frame = {
            'camera': frame1.get('camera', np.eye(4)),
            'relative_timestamp': frame1.get('relative_timestamp'),
            'global_timestamp': frame1.get('global_timestamp'),
            'global_time_start': frame1.get('global_time_start'),
            'phmrworld_to_tennisworld': frame1.get('phmrworld_to_tennisworld'),
        }

        # Stack all people into tensors with shape (N, ...)
        fused_frame['joints_world'] = torch.from_numpy(
            np.stack(all_joints_fused, axis=0)
        ).float()  # (N, 25, 3)
        fused_frame['trans_world'] = torch.from_numpy(
            np.stack(all_trans_fused, axis=0)
        ).float()  # (N, 3)
        fused_frame['track_id'] = torch.tensor(all_track_ids)  # (N,)
        fused_frame['pid_source'] = all_pid_sources_fused  # list of 'cam1'/'cam2'/'both' per person

        # Add fused SMPL-X parameters if available (only for MLE-fused people)
        if fuse_smplx and all_pose_fused:
            fused_frame['pose'] = torch.from_numpy(
                np.stack(all_pose_fused, axis=0)
            ).to(frame1['pose'].dtype)  # (N_fused, 55*3) or (N_fused, 165)
            fused_frame['shape'] = torch.from_numpy(
                np.stack(all_shape_fused, axis=0)
            ).to(frame1['shape'].dtype)  # (N_fused, 10) or similar
            fused_frame['trans'] = torch.from_numpy(
                np.stack(all_smplx_trans_fused, axis=0)
            ).to(frame1['trans'].dtype)  # (N_fused, 3)

        # Store original poses from both cameras (as lists, one per person)
        fused_frame['camera_1_data'] = all_camera_1_data
        fused_frame['camera_2_data'] = all_camera_2_data

        # Also store camera matrices for convenience
        fused_frame['camera_1'] = frame1.get('camera', np.eye(4))
        fused_frame['camera_2'] = frame2.get('camera', np.eye(4))

        # Store camera intrinsics for RGB projection
        fused_frame['K_calib_1'] = frame1.get('K_calib')
        fused_frame['K_calib_2'] = frame2.get('K_calib')

        # Store original RGB frame info (None if frame was temporally interpolated)
        fused_frame['og_rgb_frame_1'] = frame1.get('og_rgb_frame')
        fused_frame['og_rgb_frame_2'] = frame2.get('og_rgb_frame')
        fused_frame['og_video_path_1'] = frame1.get('og_video_path')
        fused_frame['og_video_path_2'] = frame2.get('og_video_path')

        world4d_fused[frame_idx] = fused_frame

    return world4d_fused


def fill_empty_frames(world4d):
    """
    Fill frames that have no people by propagating the nearest populated frame.

    Stride-2 processed videos (30fps model output on 60fps video) create
    alternating populated/empty frames.  This causes flickering in visualizations.
    For each empty frame the nearest non-empty frame (preferring the previous
    one, falling back to the next one) supplies the pose data, while metadata
    (timestamps, camera, etc.) is kept from the original empty frame.

    This function is intended for VISUALIZATION only.  It should NOT be used
    before computing foot-skating or other velocity-based metrics, since the
    filled positions would artificially flatten velocities.

    Args:
        world4d: World4d dictionary (modified in place).

    Returns:
        world4d: Same dictionary with empty frames filled.
    """
    keys = sorted(world4d.keys())
    if not keys:
        return world4d

    POSE_KEYS = ('joints_world', 'trans_world', 'track_id', 'pose', 'shape', 'trans',
                 'camera_1_data', 'camera_2_data')

    def _has_people(frame):
        tids = frame.get('track_id', [])
        if hasattr(tids, '__len__'):
            return len(tids) > 0
        return False

    # Build list of populated frame keys for fast nearest-neighbor lookup
    populated = [k for k in keys if _has_people(world4d[k])]
    if not populated:
        return world4d

    populated_set = set(populated)

    for k in keys:
        if k in populated_set:
            continue  # Already has people — skip
        frame = world4d[k]

        # Find nearest populated key (prefer previous, then next)
        prev_populated = [p for p in populated if p < k]
        next_populated = [p for p in populated if p > k]

        if prev_populated:
            src_key = prev_populated[-1]
        elif next_populated:
            src_key = next_populated[0]
        else:
            continue  # No populated frames at all

        src = world4d[src_key]

        # Copy pose data from source, keep metadata from this frame
        for pk in POSE_KEYS:
            if pk in src:
                frame[pk] = src[pk]

    return world4d


def extract_time_range_subset(world4d, t_start, t_end, time_margin=1000.0):
    """
    Extract a subset of world4d containing only frames within a time range.

    Args:
        world4d: Full world4d dictionary
        t_start: Start timestamp (ms)
        t_end: End timestamp (ms)
        time_margin: Extra margin to include on each side (ms) to handle offsets

    Returns:
        subset: New world4d dict with only frames in [t_start - margin, t_end + margin]
    """
    subset = {}
    for idx, frame in world4d.items():
        t = frame.get('global_timestamp', 0)
        if (t_start - time_margin) <= t <= (t_end + time_margin):
            subset[idx] = frame  # Reference, not copy - the deepcopy happens in combine_world4ds_with_time_offset
    return subset


def _convert_world4d_to_numpy(world4d):
    """Convert all torch.Tensor values to numpy to reduce pickle overhead for multiprocessing."""
    result = {}
    for frame_idx, frame_data in world4d.items():
        new_frame = {}
        for k, v in frame_data.items():
            new_frame[k] = v.numpy() if isinstance(v, torch.Tensor) else v
        result[frame_idx] = new_frame
    return result


def _test_single_offset(w4d1_subset, w4d2_subset, off, t_start, t_end):
    """Evaluate alignment error for one temporal offset. Module-level for multiprocessing pickling."""
    w1_aligned, w2_aligned, _ = combine_world4ds_with_time_offset(w4d1_subset, w4d2_subset, off)
    errs = []
    for k, frame in w1_aligned.items():
        t = frame['global_timestamp']
        if t_start <= t <= t_end and k in w2_aligned:
            # Prefer PID-based matching (more reliable with multiple people in scene);
            # fall back to nearest-spatial match if PIDs aren't aligned.
            m = extract_matched_joints_by_pid_single(frame, w2_aligned[k])
            if m is None:
                m = extract_matched_joints_spatial_single(frame, w2_aligned[k])
            if m:
                errs.append(compute_frame_errors(*m)['pose_l2_procrustes'])
    del w1_aligned, w2_aligned
    if errs:
        arr = np.array(errs)
        return {'mean': float(np.mean(arr)), 'median': float(np.median(arr)), 'std': float(np.std(arr))}
    return {'mean': np.inf, 'median': np.inf, 'std': np.inf}


def optimize_chunk_offset(w4d1, w4d2, chunk_start, chunk_end, offsets, valid_keys_in_chunk, n_jobs=1):
    """
    Find optimal offset for a chunk by testing all offsets.

    Memory-optimized: extracts only the relevant time range before testing offsets.
    Set n_jobs > 1 (or -1 for all CPUs) to test offsets in parallel via ProcessPoolExecutor.
    """
    if not valid_keys_in_chunk:
        return None, []

    t_start = w4d1[valid_keys_in_chunk[0]]['global_timestamp']
    t_end = w4d1[valid_keys_in_chunk[-1]]['global_timestamp'] + 1.0

    # Calculate margin needed based on max offset magnitude
    max_offset_magnitude = max(abs(offsets[0]), abs(offsets[-1])) if len(offsets) > 0 else 500.0
    time_margin = max_offset_magnitude + 100.0  # Extra buffer

    # Extract only the relevant time range (MAJOR MEMORY OPTIMIZATION)
    w4d1_subset = extract_time_range_subset(w4d1, t_start, t_end, time_margin)
    w4d2_subset = extract_time_range_subset(w4d2, t_start, t_end, time_margin)

    if n_jobs != 1:
        from concurrent.futures import ProcessPoolExecutor
        import os as _os
        n_workers = n_jobs if n_jobs > 0 else _os.cpu_count()
        # Convert tensors to numpy before pickling to reduce serialization overhead
        w4d1_subset = _convert_world4d_to_numpy(w4d1_subset)
        w4d2_subset = _convert_world4d_to_numpy(w4d2_subset)
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            stats_list = list(executor.map(
                _test_single_offset,
                [w4d1_subset] * len(offsets),
                [w4d2_subset] * len(offsets),
                offsets,
                [t_start] * len(offsets),
                [t_end] * len(offsets),
            ))
    else:
        stats_list = [
            _test_single_offset(w4d1_subset, w4d2_subset, off, t_start, t_end)
            for off in offsets
        ]

    means = [s['mean'] for s in stats_list]
    best_idx = np.argmin(means)
    best_offset = offsets[best_idx]

    return best_offset, stats_list


def get_best_worst_frames(err_dict, n_best=3, n_worst=3, metric='pose_l2_procrustes_mean', 
                          non_neighboring=True, frame_window=100):
    """
    Get the frame indices with the best (lowest) and worst (highest) errors.

    Args:
        err_dict: Error dictionary from compute_all_frame_errors
        n_best: Number of best frames to return
        n_worst: Number of worst frames to return
        metric: Which error metric to use
        non_neighboring: If True, ensures selected frames are at least 
                         frame_window apart from each other.
        frame_window: Number of frames to skip around a selected index.

    Returns:
        best_frames: List of frame indices with lowest error
        worst_frames: List of frame indices with highest error
    """
    frame_indices = err_dict['frame_idx']
    errors = err_dict[metric]
    has_match = err_dict['has_match']

    # Filter to valid frames only
    valid_mask = has_match & ~np.isnan(errors)
    valid_indices = frame_indices[valid_mask]
    valid_errors = errors[valid_mask]

    if len(valid_indices) == 0:
        return [], []

    def select_top_n(indices, err_values, n, select_lowest=True):
        """Greedy selection of frames with window-based exclusion."""
        # Sort indices based on error values
        sort_idx = np.argsort(err_values)
        if not select_lowest:
            sort_idx = sort_idx[::-1]
            
        selected_frames = []
        # Use a set of indices to keep track of available/forbidden frames
        remaining_indices = list(sort_idx)
        
        while len(selected_frames) < n and len(remaining_indices) > 0:
            best_idx_in_remaining = remaining_indices.pop(0)
            actual_frame = indices[best_idx_in_remaining]
            selected_frames.append(int(actual_frame))
            
            if non_neighboring:
                # Remove all indices that fall within the frame window
                remaining_indices = [
                    i for i in remaining_indices 
                    if abs(indices[i] - actual_frame) > frame_window
                ]
        return selected_frames

    if non_neighboring:
        best_frames = select_top_n(valid_indices, valid_errors, n_best, select_lowest=True)
        worst_frames = select_top_n(valid_indices, valid_errors, n_worst, select_lowest=False)
    else:
        # Standard behavior: just take the global top/bottom N
        sorted_order = np.argsort(valid_errors)
        best_frames = valid_indices[sorted_order[:n_best]].tolist()
        worst_frames = valid_indices[sorted_order[-n_worst:][::-1]].tolist()

    return best_frames, worst_frames

def compute_camera_person_angles(world4d_fused):
    """
    Compute the angle between the two camera-to-person lines for each frame.

    For each frame, computes the angle between:
    - Line 1: camera_1_translation -> fused_pose_translation
    - Line 2: camera_2_translation -> fused_pose_translation

    Args:
        world4d_fused: Fused world4d dictionary with 'camera_1' and 'camera_2' keys

    Returns:
        frame_indices: np.array of frame indices
        angles: np.array of angles in degrees
    """
    frame_indices = []
    angles = []

    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]

        # Check if camera data is present
        if 'camera_1' not in frame or 'camera_2' not in frame:
            continue

        # Get fused pose translation
        if 'trans_world' not in frame or len(frame['trans_world']) == 0:
            continue

        trans_fused = frame['trans_world'][0].numpy() if hasattr(frame['trans_world'][0], 'numpy') else frame['trans_world'][0]

        # Get camera centers
        # FIX: frame['camera_1'] is already the 4x4 numpy array, not a dict
        cam1 = frame['camera_1']
        cam2 = frame['camera_2']
        
        c1 = cam1[:3, 3]  # Camera 1 center in world coords
        c2 = cam2[:3, 3]  # Camera 2 center in world coords

        # Compute vectors from cameras to fused pose
        v1 = trans_fused - c1
        v2 = trans_fused - c2

        # Normalize vectors
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)

        if v1_norm < 1e-6 or v2_norm < 1e-6:
            continue

        v1 = v1 / v1_norm
        v2 = v2 / v2_norm

        # Compute angle between vectors (in degrees)
        cos_angle = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)

        frame_indices.append(frame_idx)
        angles.append(angle_deg)

    return np.array(frame_indices), np.array(angles)


# ---------------------------------------------------------------------------
# Sternum-angle additive model helpers
# ---------------------------------------------------------------------------

def _compute_sternum_normal_geometric(joints_world: np.ndarray) -> np.ndarray:
    """Sternum forward normal from torso joints (25-joint COCO format).

    Uses shoulder/hip positions to define four clockwise-path vectors around
    the torso and averages their pairwise cross-products.

    Joints used: sl=5 (L shoulder), sr=2 (R shoulder), hl=12 (L hip), hr=9 (R hip).
    Returns a (3,) unit vector or zeros if any joint is NaN.
    """
    sl, sr = joints_world[5], joints_world[2]
    hl, hr = joints_world[12], joints_world[9]
    if np.any(np.isnan(np.stack([sl, sr, hl, hr]))):
        return np.zeros(3)
    vl = sl - hl   # left side, upward
    vs = sr - sl   # top, rightward
    vr = hr - sr   # right side, downward
    vh = hr - hl   # bottom, rightward
    normals = []
    for a, b in [(vl, vs), (vs, vr), (vr, vh)]:
        n = np.cross(a, b)
        nn = np.linalg.norm(n)
        if nn > 1e-8:
            normals.append(n / nn)
    if not normals:
        return np.zeros(3)
    avg = np.mean(normals, axis=0)
    norm = np.linalg.norm(avg)
    # The clockwise torso path yields a backward normal; negate to get the
    # forward (sternum-outward) direction so θ=0° means camera faces the chest.
    return -(avg / norm) if norm > 1e-8 else np.zeros(3)


def _compute_sternum_normal_smplx(pose_aa: np.ndarray) -> np.ndarray:
    """Body forward direction from SMPL-X global orientation (axis-angle, shape (3,)).

    SMPL-X canonical forward is approximately -Z in body frame.
    Returns (3,) unit vector, or zeros on failure.
    """
    try:
        from scipy.spatial.transform import Rotation
        R = Rotation.from_rotvec(pose_aa.astype(float)).as_matrix()
        return R @ np.array([0.0, 0.0, -1.0])
    except Exception:
        return np.zeros(3)


def _sternum_angle_deg(normal: np.ndarray, person_pos: np.ndarray,
                       camera_center: np.ndarray) -> float:
    """Angle in degrees between sternum normal and person-to-camera direction."""
    cam_dir = camera_center - person_pos
    n1 = np.linalg.norm(normal)
    n2 = np.linalg.norm(cam_dir)
    if n1 < 1e-8 or n2 < 1e-8:
        return np.nan
    cos_a = np.clip(np.dot(normal / n1, cam_dir / n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def compute_per_camera_sternum_angles(world4d_fused, err_fused, method='geometric'):
    """Per-camera sternum angles for each matched frame.

    For each frame where err_fused['has_match'] is True, computes the angle
    between the person's estimated forward (sternum) direction and the
    line-of-sight from that person to each camera.

    Args:
        world4d_fused: Fused world4d dict (output of fuse_and_align_two_world4ds).
        err_fused:     Error dict from compute_fused_errors, provides has_match mask.
        method:        'geometric' — sternum from joints_world (shoulders/hips);
                       'smplx'    — sternum from pose axis-angle global orientation.

    Returns:
        frame_idx: (N,) array of frame indices
        theta_A:   (N,) angles in degrees for camera 1 (NaN when unavailable)
        theta_B:   (N,) angles in degrees for camera 2 (NaN when unavailable)
    """
    match_frame_set = set(
        int(err_fused['frame_idx'][i])
        for i in range(len(err_fused['frame_idx']))
        if err_fused['has_match'][i]
    )

    frame_indices, theta_A_list, theta_B_list = [], [], []

    for frame_idx in sorted(world4d_fused.keys()):
        if frame_idx not in match_frame_set:
            continue
        frame = world4d_fused[frame_idx]

        if ('camera_1' not in frame or 'camera_2' not in frame
                or 'trans_world' not in frame
                or len(frame.get('trans_world', [])) == 0
                or not frame.get('camera_1_data')
                or not frame.get('camera_2_data')):
            continue

        c1 = frame['camera_1'][:3, 3]
        c2 = frame['camera_2'][:3, 3]
        t = frame['trans_world'][0]
        person_pos = t.numpy() if hasattr(t, 'numpy') else np.array(t)

        if method == 'geometric':
            def _joints_np(entry):
                j = entry['joints_world']
                return j.numpy() if hasattr(j, 'numpy') else np.array(j)

            n1 = _compute_sternum_normal_geometric(_joints_np(frame['camera_1_data'][0]))
            n2 = _compute_sternum_normal_geometric(_joints_np(frame['camera_2_data'][0]))
            candidates = [n for n in (n1, n2) if np.linalg.norm(n) > 1e-8]
            if not candidates:
                frame_indices.append(frame_idx)
                theta_A_list.append(np.nan)
                theta_B_list.append(np.nan)
                continue
            avg = np.mean(candidates, axis=0)
            norm = np.linalg.norm(avg)
            sternum_normal = avg / norm if norm > 1e-8 else np.zeros(3)

        elif method == 'smplx':
            if 'pose' not in frame:
                frame_indices.append(frame_idx)
                theta_A_list.append(np.nan)
                theta_B_list.append(np.nan)
                continue
            pose = frame['pose']
            pose_np = pose.numpy() if hasattr(pose, 'numpy') else np.array(pose)
            # pose_np shape: (N_people, 165) or (N_people, 55, 3)
            if pose_np.ndim == 2:
                global_orient_aa = pose_np[0, :3]
            else:
                global_orient_aa = pose_np[0, 0, :]
            sternum_normal = _compute_sternum_normal_smplx(global_orient_aa)

        else:
            raise ValueError(f"Unknown method: {method!r}. Use 'geometric' or 'smplx'.")

        frame_indices.append(frame_idx)
        theta_A_list.append(_sternum_angle_deg(sternum_normal, person_pos, c1))
        theta_B_list.append(_sternum_angle_deg(sternum_normal, person_pos, c2))

    return np.array(frame_indices), np.array(theta_A_list), np.array(theta_B_list)


def compute_fused_errors(world4d_fused):
    """
    Compute per-frame errors between camera 1 and camera 2 poses stored in the fused world4d.

    Args:
        world4d_fused: Fused world4d dictionary with 'camera_1_data' and 'camera_2_data' keys

    Returns:
        err_dict: Dictionary with frame_idx, trans_l2, pose_l2_procrustes, etc.
    """
    res = {
        'frame_idx': [],
        'timestamp': [],
        'trans_l2': [],
        'pose_l2': [],
        'pose_l2_procrustes': [],
        'mpjpe': [],
        'per_joint_l2_procrustes': [],
        'has_match': []
    }

    empty_entry = {
        'frame_idx': None, 'trans_l2': np.array([]), 'pose_l2': np.array([]),
        'pose_l2_procrustes': np.array([]), 'mpjpe': np.array([]),
        'per_joint_l2_procrustes': np.array([]), 'has_match': False
    }

    for frame_idx in sorted(world4d_fused.keys()):
        frame = world4d_fused[frame_idx]
        timestamp = frame.get('global_timestamp', frame_idx)

        # 1. Check for the correct data keys (camera_X_data, not camera_X)
        if 'camera_1_data' not in frame or 'camera_2_data' not in frame:
            res['frame_idx'].append(frame_idx)
            res['timestamp'].append(timestamp)
            for k in ['trans_l2', 'pose_l2', 'pose_l2_procrustes', 'mpjpe', 'per_joint_l2_procrustes']:
                res[k].append(np.array([]))
            res['has_match'].append(False)
            continue

        c1_data_list = frame['camera_1_data']
        c2_data_list = frame['camera_2_data']

        if not c1_data_list or not c2_data_list:
            res['frame_idx'].append(frame_idx)
            res['timestamp'].append(timestamp)
            for k in ['trans_l2', 'pose_l2', 'pose_l2_procrustes', 'mpjpe', 'per_joint_l2_procrustes']:
                res[k].append(np.array([]))
            res['has_match'].append(False)
            continue

        frame_trans_l2 = []
        frame_pose_l2 = []
        frame_pose_l2_proc = []
        frame_mpjpe = []
        frame_pj_l2 = []

        # 2. Iterate over matched people (spatial_fusion guarantees alignment by index)
        for i in range(len(c1_data_list)):
            d1 = c1_data_list[i]
            d2 = c2_data_list[i]

            j1 = d1['joints_world']
            j2 = d2['joints_world']
            t1 = d1['trans_world']
            t2 = d2['trans_world']

            err = compute_frame_errors(j1, j2, t1, t2)

            frame_trans_l2.append(err['trans_l2'])
            frame_pose_l2.append(err['pose_l2'])
            frame_pose_l2_proc.append(err['pose_l2_procrustes'])
            frame_mpjpe.append(err['mpjpe'])
            frame_pj_l2.append(err['per_joint_l2_procrustes'])

        res['frame_idx'].append(frame_idx)
        res['timestamp'].append(timestamp)
        res['trans_l2'].append(np.array(frame_trans_l2))
        res['pose_l2'].append(np.array(frame_pose_l2))
        res['pose_l2_procrustes'].append(np.array(frame_pose_l2_proc))
        res['mpjpe'].append(np.array(frame_mpjpe))
        res['per_joint_l2_procrustes'].append(np.array(frame_pj_l2))
        res['has_match'].append(True)

    # Convert to numpy arrays
    res['frame_idx'] = np.array(res['frame_idx'])
    res['timestamp'] = np.array(res['timestamp'])
    res['has_match'] = np.array(res['has_match'], dtype=bool)

    # 3. Add aggregated mean keys (required by downstream plotting code)
    n_frames = len(res['frame_idx'])

    def _mean_or_nan(arr_list, idx):
        return np.mean(arr_list[idx]) if len(arr_list[idx]) > 0 else np.nan

    res['trans_l2_mean'] = np.array([_mean_or_nan(res['trans_l2'], i) for i in range(n_frames)])
    res['pose_l2_mean'] = np.array([_mean_or_nan(res['pose_l2'], i) for i in range(n_frames)])
    res['pose_l2_procrustes_mean'] = np.array([_mean_or_nan(res['pose_l2_procrustes'], i) for i in range(n_frames)])
    res['mpjpe_mean'] = np.array([_mean_or_nan(res['mpjpe'], i) for i in range(n_frames)])

    return res


def compute_camera_vs_fused_error_dict_two_cam(world4d_fused, cam_names=None):
    """
    Compute errors between each camera's pose estimate and the MLE fused pose (2-camera version).

    For each frame and matched person, compares camera_1_data and camera_2_data observations
    to the fused joints_world/trans_world. Returns the same error_dict structure as
    compute_camera_vs_fused_error_dict.

    Args:
        world4d_fused: Fused world4d dict with camera_1_data/camera_2_data and fused joints_world
        cam_names: List of 2 camera name strings. If None, uses 'camera_1', 'camera_2'.

    Returns:
        error_dict with structure:
            'frame_indices': array(T,)
            'timestamps': array(T,)
            'mean_fused_pose_error': {metric: array(T,) for metric in [pose_l2, trans_l2, mpjpe, pa_mpjpe]}
            '{cam_name}_fused_pose': {metric: array(T,) for metric in [...]}  (one per camera)
    """
    if cam_names is None:
        cam_names = ['camera_1', 'camera_2']

    sorted_keys = sorted(world4d_fused.keys())
    T = len(sorted_keys)

    METRIC_KEYS = ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']

    per_cam_errors = {
        0: {m: np.full(T, np.nan) for m in METRIC_KEYS},
        1: {m: np.full(T, np.nan) for m in METRIC_KEYS},
    }
    mean_errors = {m: np.full(T, np.nan) for m in METRIC_KEYS}
    frame_indices = np.zeros(T, dtype=int)
    timestamps = np.zeros(T, dtype=float)

    for t_idx, frame_idx in enumerate(sorted_keys):
        frame = world4d_fused[frame_idx]
        frame_indices[t_idx] = frame_idx
        timestamps[t_idx] = frame.get('global_timestamp', frame_idx)

        fused_joints = frame.get('joints_world')
        fused_trans = frame.get('trans_world')
        if fused_joints is None or fused_trans is None:
            continue
        if hasattr(fused_joints, 'numpy'):
            fused_joints = fused_joints.numpy()
        if hasattr(fused_trans, 'numpy'):
            fused_trans = fused_trans.numpy()

        # Process each camera's data
        cam_frame_errors = {0: {m: [] for m in METRIC_KEYS}, 1: {m: [] for m in METRIC_KEYS}}

        for cam_ci, cam_key in enumerate(['camera_1_data', 'camera_2_data']):
            cam_data_list = frame.get(cam_key, [])
            if not cam_data_list:
                continue

            for person_idx, person_data in enumerate(cam_data_list):
                if person_idx >= len(fused_joints):
                    continue

                cam_j = person_data['joints_world']
                cam_t = person_data['trans_world']
                if hasattr(cam_j, 'numpy'):
                    cam_j = cam_j.numpy()
                if hasattr(cam_t, 'numpy'):
                    cam_t = cam_t.numpy()

                fused_j = fused_joints[person_idx]
                fused_t = fused_trans[person_idx]

                err = compute_frame_errors(cam_j, fused_j, cam_t, fused_t)
                cam_frame_errors[cam_ci]['trans_l2'].append(err['trans_l2'])
                cam_frame_errors[cam_ci]['pose_l2'].append(err['pose_l2'])
                cam_frame_errors[cam_ci]['mpjpe'].append(err['mpjpe'])
                cam_frame_errors[cam_ci]['pa_mpjpe'].append(err['pa_mpjpe'])

        # Compute per-camera means for this frame
        all_cam_means = {m: [] for m in METRIC_KEYS}
        for cam_ci in [0, 1]:
            for m in METRIC_KEYS:
                vals = cam_frame_errors[cam_ci][m]
                if vals:
                    mean_val = float(np.mean(vals))
                    per_cam_errors[cam_ci][m][t_idx] = mean_val
                    all_cam_means[m].append(mean_val)

        # Only report mean when both cameras contributed (skip single-view frames)
        for m in METRIC_KEYS:
            contributing = sum(1 for ci in [0, 1] if len(cam_frame_errors[ci][m]) > 0)
            if contributing >= 2 and all_cam_means[m]:
                mean_errors[m][t_idx] = float(np.mean(all_cam_means[m]))

    # Build result dict
    error_dict = {
        'frame_indices': frame_indices,
        'timestamps': timestamps,
        'mean_fused_pose_error': mean_errors,
    }
    for cam_ci, cam_name in enumerate(cam_names):
        error_dict[f'{cam_name}_fused_pose'] = per_cam_errors[cam_ci]

    return error_dict


# ============================================================================
# Multi-camera (N-camera) utility functions
# ============================================================================

def build_spatial_overlap_graph(world4ds, max_distance=2.0, num_sample_frames=20):
    """
    Determine spatial overlap between cameras and find connected components.

    Tests all pairs of cameras for PID matching. Builds an adjacency graph and
    returns connected components (clusters) plus pairwise overlap statistics.

    Args:
        world4ds: List of N world4d dictionaries
        max_distance: Max distance for PID matching (meters)
        num_sample_frames: Frames to sample for matching

    Returns:
        clusters: List of lists of camera indices, e.g., [[0,1,2], [3,4]]
        overlap_info: Dict with pairwise overlap statistics:
            'edges': list of (i, j) pairs with spatial overlap
            'num_matched_pids': dict (i,j) -> int
            'pid_mappings': dict (i,j) -> dict mapping from j's PIDs to i's PIDs
    """
    import copy
    from collections import deque

    N = len(world4ds)
    adjacency = {i: set() for i in range(N)}
    overlap_info = {
        'edges': [],
        'num_matched_pids': {},
        'pid_mappings': {},
    }

    # Test all pairs
    for i in range(N):
        for j in range(i + 1, N):
            # Try matching PIDs between cameras i and j
            # Use copies to avoid modifying originals
            w1_test = copy.deepcopy(world4ds[i])
            w2_test = copy.deepcopy(world4ds[j])
            result = match_pid_ids(w1_test, w2_test, max_distance=max_distance,
                                   num_sample_frames=num_sample_frames, verbose=False)
            if result[0] is not None and result[1] is not None:
                # Match found — extract the PID mapping by comparing original vs remapped
                adjacency[i].add(j)
                adjacency[j].add(i)
                overlap_info['edges'].append((i, j))

                # Count matched PIDs by comparing track_ids before/after
                orig_pids_j = set()
                for frame_data in world4ds[j].values():
                    tids = frame_data.get('track_id', [])
                    if len(tids) > 0:
                        if hasattr(tids, 'numpy'):
                            tids = tids.numpy()
                        orig_pids_j.update(np.array(tids).astype(int).tolist())

                remapped_pids_j = set()
                for frame_data in result[1].values():
                    tids = frame_data.get('track_id', [])
                    if len(tids) > 0:
                        if hasattr(tids, 'numpy'):
                            tids = tids.numpy()
                        remapped_pids_j.update(np.array(tids).astype(int).tolist())

                # PIDs that changed = matched PIDs
                pids_i = set()
                for frame_data in world4ds[i].values():
                    tids = frame_data.get('track_id', [])
                    if len(tids) > 0:
                        if hasattr(tids, 'numpy'):
                            tids = tids.numpy()
                        pids_i.update(np.array(tids).astype(int).tolist())

                num_matched = len(pids_i & remapped_pids_j)
                overlap_info['num_matched_pids'][(i, j)] = num_matched

    # Find connected components using BFS
    visited = set()
    clusters = []
    for node in range(N):
        if node in visited:
            continue
        cluster = []
        queue = deque([node])
        while queue:
            curr = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)
            cluster.append(curr)
            for neighbor in adjacency[curr]:
                if neighbor not in visited:
                    queue.append(neighbor)
        clusters.append(sorted(cluster))

    return clusters, overlap_info


def select_reference_camera(world4ds, cluster_indices):
    """
    Select reference camera within a cluster based on max temporal overlap with others.

    Args:
        world4ds: List of all world4d dictionaries
        cluster_indices: List of camera indices in this cluster

    Returns:
        ref_idx: Index (in world4ds) of the best reference camera
    """
    if len(cluster_indices) == 1:
        return cluster_indices[0]

    best_idx = cluster_indices[0]
    best_overlap = -1

    for i in cluster_indices:
        times_i = sorted([v['global_timestamp'] for v in world4ds[i].values()
                         if 'global_timestamp' in v])
        if not times_i:
            continue

        total_overlap = 0
        for j in cluster_indices:
            if i == j:
                continue
            times_j = sorted([v['global_timestamp'] for v in world4ds[j].values()
                             if 'global_timestamp' in v])
            if not times_j:
                continue

            # Compute overlap duration
            start_common = max(min(times_i), min(times_j))
            end_common = min(max(times_i), max(times_j))
            if end_common > start_common:
                # Count frames in i that fall in the overlap range
                overlap_frames = sum(1 for t in times_i if start_common <= t <= end_common)
                total_overlap += overlap_frames

        if total_overlap > best_overlap:
            best_overlap = total_overlap
            best_idx = i

    return best_idx


def crop_world4ds_to_pairwise_overlap(world4ds):
    """
    Crop each world4d to keep only frames with at least one temporal overlap with another camera.

    A frame is kept if its global_timestamp falls within the overlapping time range
    of at least one other world4d.

    Args:
        world4ds: List of N world4d dictionaries

    Returns:
        List of N cropped world4d dictionaries
    """
    N = len(world4ds)
    if N < 2:
        return world4ds

    # Compute time ranges for each camera
    time_ranges = []
    for w4d in world4ds:
        times = [v['global_timestamp'] for v in w4d.values() if 'global_timestamp' in v]
        if times:
            time_ranges.append((min(times), max(times)))
        else:
            time_ranges.append((float('inf'), float('-inf')))

    # For each camera, compute the union of pairwise overlap windows
    keep_ranges = []  # list of (min, max) ranges per camera
    for i in range(N):
        ranges_for_i = []
        for j in range(N):
            if i == j:
                continue
            start_common = max(time_ranges[i][0], time_ranges[j][0])
            end_common = min(time_ranges[i][1], time_ranges[j][1])
            if end_common > start_common:
                ranges_for_i.append((start_common, end_common))
        keep_ranges.append(ranges_for_i)

    # Crop each world4d
    cropped = []
    for i, w4d in enumerate(world4ds):
        if not keep_ranges[i]:
            # No overlap with any other camera — keep all frames
            cropped.append(w4d)
            continue

        # A frame is kept if it falls in ANY overlap range
        new_w4d = {}
        for frame_idx, frame_data in w4d.items():
            t = frame_data.get('global_timestamp')
            if t is None:
                new_w4d[frame_idx] = frame_data
                continue
            for r_start, r_end in keep_ranges[i]:
                if r_start <= t <= r_end:
                    new_w4d[frame_idx] = frame_data
                    break

        cropped.append(new_w4d)
        print(f"  Camera {i}: {len(w4d)} -> {len(new_w4d)} frames after pairwise overlap crop")

    return cropped


def match_pid_ids_multi(world4ds, ref_idx, cluster_indices, max_distance=2.0, num_sample_frames=20, verbose=True):
    """
    Match PIDs across all cameras in a cluster against the reference camera.

    Args:
        world4ds: List of all world4d dictionaries (modified in-place for cluster cameras)
        ref_idx: Index of reference camera
        cluster_indices: List of camera indices in this cluster
        max_distance: Max distance for PID matching
        num_sample_frames: Frames to sample for matching
        verbose: Print debug info

    Returns:
        world4ds: Updated list with remapped PIDs for non-reference cameras in cluster
    """
    for i in cluster_indices:
        if i == ref_idx:
            continue
        if verbose:
            print(f"  Matching PIDs: camera {i} -> reference camera {ref_idx}")
        w_ref, w_i = match_pid_ids(world4ds[ref_idx], world4ds[i],
                                    max_distance=max_distance,
                                    num_sample_frames=num_sample_frames,
                                    verbose=verbose)
        if w_ref is None or w_i is None:
            if verbose:
                print(f"  WARNING: No PID matches found for camera {i} vs reference {ref_idx}")
            continue
        # Update in-place — only camera i changes (reference stays the same)
        world4ds[i] = w_i

    return world4ds


def remap_pids_globally(clusters, world4ds):
    """
    Ensure no PID collisions between clusters by offsetting PIDs.

    Each cluster gets a PID offset so that PIDs are globally unique.
    Cluster 0 keeps original PIDs, cluster 1 gets offset by 1000, etc.

    Args:
        clusters: List of lists of camera indices
        world4ds: List of world4d dicts (already PID-matched within each cluster)

    Returns:
        world4ds: Updated with globally unique PIDs
    """
    if len(clusters) <= 1:
        return world4ds  # No remapping needed

    PID_OFFSET_PER_CLUSTER = 1000

    for cluster_idx, cluster in enumerate(clusters):
        if cluster_idx == 0:
            continue  # First cluster keeps original PIDs

        offset = cluster_idx * PID_OFFSET_PER_CLUSTER

        for cam_idx in cluster:
            w4d = world4ds[cam_idx]
            for frame_idx, frame_data in w4d.items():
                tids = frame_data.get('track_id', [])
                if len(tids) == 0:
                    continue
                if isinstance(tids, torch.Tensor):
                    frame_data['track_id'] = tids + offset
                elif isinstance(tids, np.ndarray):
                    frame_data['track_id'] = tids + offset
                else:
                    frame_data['track_id'] = [t + offset for t in tids]

    return world4ds


def compute_mle_fusion_multi(observations, precisions):
    """
    Compute MLE estimate of true position given N noisy observations.

    p_hat = (Σᵢ Σᵢ⁻¹)⁻¹ @ (Σᵢ Σᵢ⁻¹ @ pᵢ)

    Args:
        observations: List of N observations, each (3,) numpy array
        precisions: List of N inverse covariance matrices, each (3, 3)

    Returns:
        p_hat: MLE estimate (3,) numpy array
    """
    precision_sum = sum(precisions)
    weighted_sum = sum(P @ p for P, p in zip(precisions, observations))
    p_hat = np.linalg.solve(precision_sum, weighted_sum)
    return p_hat


def spatial_fusion_mle_multi(world4ds, clusters, sigma_0=0.1, alpha=0.05,
                             xy_uncertainty=0.01, use_distance_dependent=True):
    """
    Fuse N temporally-aligned world4d dicts using MLE with depth-dependent uncertainty.

    Processes each spatial cluster independently, then merges results.
    Single-camera observations pass through with num_cameras=1.

    Args:
        world4ds: List of N world4d dicts (temporally aligned, PIDs globally remapped)
        clusters: List of lists of camera indices
        sigma_0: Base depth uncertainty
        alpha: Distance-dependent scaling
        xy_uncertainty: Image plane variance
        use_distance_dependent: Use distance-dependent model

    Returns:
        world4d_fused: Unified fused world4d dict
    """
    from scipy.spatial.transform import Rotation, Slerp

    world4d_fused = {}

    # Collect all frame indices across all cameras
    all_frame_indices = set()
    for w4d in world4ds:
        all_frame_indices.update(w4d.keys())

    # Extract camera parameters (static) for each camera
    camera_params = []
    for cam_idx, w4d in enumerate(world4ds):
        if not w4d:
            camera_params.append(None)
            continue
        first_key = next(iter(w4d))
        cam_matrix = w4d[first_key].get('camera', np.eye(4))
        r_c2w = cam_matrix[:3, :3]
        c_pos = cam_matrix[:3, 3]
        camera_params.append({'r_c2w': r_c2w, 'c_pos': c_pos, 'camera': cam_matrix})

    # Build cluster lookup: camera_idx -> cluster_idx
    cam_to_cluster = {}
    for cl_idx, cluster in enumerate(clusters):
        for cam_idx in cluster:
            cam_to_cluster[cam_idx] = cl_idx

    for frame_idx in sorted(all_frame_indices):
        # Gather all observations for this frame across all cameras
        # Group by PID within each cluster
        # Structure: cluster_id -> pid -> list of (cam_idx, joints, trans, frame_data)
        cluster_observations = {}

        for cam_idx, w4d in enumerate(world4ds):
            if frame_idx not in w4d:
                continue
            frame = w4d[frame_idx]
            tids = frame.get('track_id', [])
            if len(tids) == 0:
                continue

            pids = tids.numpy().astype(int) if hasattr(tids, 'numpy') else np.array(tids).astype(int)
            joints = frame['joints_world'].numpy() if hasattr(frame['joints_world'], 'numpy') else np.array(frame['joints_world'])
            trans = frame['trans_world'].numpy() if hasattr(frame['trans_world'], 'numpy') else np.array(frame['trans_world'])

            cl_idx = cam_to_cluster[cam_idx]
            if cl_idx not in cluster_observations:
                cluster_observations[cl_idx] = {}

            for person_i, pid in enumerate(pids):
                pid = int(pid)
                if pid not in cluster_observations[cl_idx]:
                    cluster_observations[cl_idx][pid] = []
                cluster_observations[cl_idx][pid].append({
                    'cam_idx': cam_idx,
                    'joints': joints[person_i],  # (25, 3)
                    'trans': trans[person_i],     # (3,)
                    'frame': frame,
                    'person_idx': person_i,
                })

        if not cluster_observations:
            continue

        # Fuse observations per PID
        all_joints_fused = []
        all_trans_fused = []
        all_track_ids = []
        all_num_cameras = []
        all_camera_data = []
        all_cluster_ids = []

        # Get metadata from the first available camera's frame
        meta_frame = None
        for cam_idx, w4d in enumerate(world4ds):
            if frame_idx in w4d:
                meta_frame = w4d[frame_idx]
                break

        for cl_idx in sorted(cluster_observations.keys()):
            pid_obs = cluster_observations[cl_idx]

            for pid in sorted(pid_obs.keys()):
                obs_list = pid_obs[pid]
                n_obs = len(obs_list)

                if n_obs == 1:
                    # Single camera — pass through
                    obs = obs_list[0]
                    all_joints_fused.append(obs['joints'])
                    all_trans_fused.append(obs['trans'])
                    all_track_ids.append(pid)
                    all_num_cameras.append(1)
                    all_cluster_ids.append(cl_idx)
                    all_camera_data.append([{
                        'joints_world': obs['joints'],
                        'trans_world': obs['trans'],
                        'camera': camera_params[obs['cam_idx']]['camera'] if camera_params[obs['cam_idx']] else np.eye(4),
                        'K': obs['frame'].get('K'),
                        'og_rgb_frame': obs['frame'].get('og_rgb_frame'),
                        'og_video_path': obs['frame'].get('og_video_path'),
                        'camera_idx': obs['cam_idx'],
                    }])
                else:
                    # Multiple cameras — MLE fusion
                    # Fuse joints
                    fused_joints = np.zeros((25, 3))
                    for joint_idx in range(25):
                        observations_j = []
                        precisions_j = []
                        for obs in obs_list:
                            cam_p = camera_params[obs['cam_idx']]
                            if cam_p is None:
                                continue
                            p = obs['joints'][joint_idx]
                            if use_distance_dependent:
                                sigma = build_depth_covariance_world_distance_dependent(
                                    cam_p['r_c2w'], p, cam_p['c_pos'],
                                    sigma_0, alpha, xy_uncertainty
                                )
                            else:
                                sigma = build_depth_covariance_world(
                                    cam_p['r_c2w'], sigma_0, xy_uncertainty
                                )
                            sigma_inv = np.linalg.inv(sigma)
                            observations_j.append(p)
                            precisions_j.append(sigma_inv)

                        if len(observations_j) >= 2:
                            fused_joints[joint_idx] = compute_mle_fusion_multi(
                                observations_j, precisions_j
                            )
                        elif len(observations_j) == 1:
                            fused_joints[joint_idx] = observations_j[0]

                    # Fuse translation
                    obs_trans = []
                    prec_trans = []
                    for obs in obs_list:
                        cam_p = camera_params[obs['cam_idx']]
                        if cam_p is None:
                            continue
                        t = obs['trans']
                        if use_distance_dependent:
                            sigma = build_depth_covariance_world_distance_dependent(
                                cam_p['r_c2w'], t, cam_p['c_pos'],
                                sigma_0, alpha, xy_uncertainty
                            )
                        else:
                            sigma = build_depth_covariance_world(
                                cam_p['r_c2w'], sigma_0, xy_uncertainty
                            )
                        sigma_inv = np.linalg.inv(sigma)
                        obs_trans.append(t)
                        prec_trans.append(sigma_inv)

                    if len(obs_trans) >= 2:
                        fused_trans = compute_mle_fusion_multi(obs_trans, prec_trans)
                    elif len(obs_trans) == 1:
                        fused_trans = obs_trans[0]
                    else:
                        fused_trans = np.zeros(3)

                    all_joints_fused.append(fused_joints)
                    all_trans_fused.append(fused_trans)
                    all_track_ids.append(pid)
                    all_num_cameras.append(n_obs)
                    all_cluster_ids.append(cl_idx)

                    # Store per-camera data
                    cam_data_list = []
                    for obs in obs_list:
                        cam_data_list.append({
                            'joints_world': obs['joints'],
                            'trans_world': obs['trans'],
                            'camera': camera_params[obs['cam_idx']]['camera'] if camera_params[obs['cam_idx']] else np.eye(4),
                            'K': obs['frame'].get('K'),
                            'og_rgb_frame': obs['frame'].get('og_rgb_frame'),
                            'og_video_path': obs['frame'].get('og_video_path'),
                            'camera_idx': obs['cam_idx'],
                        })
                    all_camera_data.append(cam_data_list)

        if not all_joints_fused:
            continue

        # Build fused frame
        fused_frame = {
            'joints_world': torch.from_numpy(np.stack(all_joints_fused, axis=0)).float(),
            'trans_world': torch.from_numpy(np.stack(all_trans_fused, axis=0)).float(),
            'track_id': torch.tensor(all_track_ids),
            'num_cameras': torch.tensor(all_num_cameras),
            'cluster_id': torch.tensor(all_cluster_ids),
            'camera_data': all_camera_data,
        }

        # Copy metadata from first available frame
        if meta_frame is not None:
            for key in ['relative_timestamp', 'global_timestamp', 'global_time_start',
                        'phmrworld_to_tennisworld']:
                if key in meta_frame:
                    fused_frame[key] = meta_frame[key]

        world4d_fused[frame_idx] = fused_frame

    return world4d_fused


def compute_all_pairwise_frame_errors(world4ds):
    """
    Compute L2 errors for all camera pairs across all frames.

    For each frame, finds all pairs of cameras (i,j) with shared PIDs
    and computes pairwise L2 errors. Reports mean and std across pairs.

    Args:
        world4ds: List of N world4d dicts (temporally aligned, PIDs matched)

    Returns:
        Dict with keys:
            frame_idx, timestamp: arrays
            pair_labels: list of (i,j) tuples for pairs with data
            trans_l2_per_pair: dict (i,j) -> list of per-frame error arrays
            pose_l2_procrustes_per_pair: dict (i,j) -> list of per-frame error arrays
            trans_l2_mean, trans_l2_std: per-frame mean/std across pairs
            pose_l2_procrustes_mean, pose_l2_procrustes_std: per-frame mean/std
            has_match: boolean array
    """
    N = len(world4ds)

    # Identify all pairs with potential overlap
    pair_labels = []
    for i in range(N):
        for j in range(i + 1, N):
            pair_labels.append((i, j))

    # Collect all frame indices
    all_frames = set()
    for w4d in world4ds:
        all_frames.update(w4d.keys())
    all_frames = sorted(all_frames)

    res = {
        'frame_idx': [],
        'timestamp': [],
        'pair_labels': pair_labels,
        'trans_l2_per_pair': {p: [] for p in pair_labels},
        'pose_l2_procrustes_per_pair': {p: [] for p in pair_labels},
        'mpjpe_per_pair': {p: [] for p in pair_labels},
        'trans_l2_mean': [],
        'trans_l2_std': [],
        'pose_l2_procrustes_mean': [],
        'pose_l2_procrustes_std': [],
        'mpjpe_mean': [],
        'mpjpe_std': [],
        'has_match': [],
    }

    for frame_idx in all_frames:
        frame_trans_errors = []
        frame_pose_errors = []
        frame_mpjpe_errors = []

        timestamp = None

        for i, j in pair_labels:
            if frame_idx not in world4ds[i] or frame_idx not in world4ds[j]:
                res['trans_l2_per_pair'][(i, j)].append(np.nan)
                res['pose_l2_procrustes_per_pair'][(i, j)].append(np.nan)
                res['mpjpe_per_pair'][(i, j)].append(np.nan)
                continue

            frame_i = world4ds[i][frame_idx]
            frame_j = world4ds[j][frame_idx]

            if timestamp is None:
                timestamp = frame_i.get('global_timestamp', frame_idx)

            # Find shared PIDs
            pids_i = frame_i['track_id'].numpy().astype(int) if hasattr(frame_i['track_id'], 'numpy') else np.array(frame_i.get('track_id', [])).astype(int)
            pids_j = frame_j['track_id'].numpy().astype(int) if hasattr(frame_j['track_id'], 'numpy') else np.array(frame_j.get('track_id', [])).astype(int)

            if len(pids_i) == 0 or len(pids_j) == 0:
                res['trans_l2_per_pair'][(i, j)].append(np.nan)
                res['pose_l2_procrustes_per_pair'][(i, j)].append(np.nan)
                res['mpjpe_per_pair'][(i, j)].append(np.nan)
                continue

            common_pids = set(pids_i.tolist()) & set(pids_j.tolist())
            if not common_pids:
                res['trans_l2_per_pair'][(i, j)].append(np.nan)
                res['pose_l2_procrustes_per_pair'][(i, j)].append(np.nan)
                res['mpjpe_per_pair'][(i, j)].append(np.nan)
                continue

            joints_i = frame_i['joints_world'].numpy() if hasattr(frame_i['joints_world'], 'numpy') else np.array(frame_i['joints_world'])
            joints_j = frame_j['joints_world'].numpy() if hasattr(frame_j['joints_world'], 'numpy') else np.array(frame_j['joints_world'])
            trans_i = frame_i['trans_world'].numpy() if hasattr(frame_i['trans_world'], 'numpy') else np.array(frame_i['trans_world'])
            trans_j = frame_j['trans_world'].numpy() if hasattr(frame_j['trans_world'], 'numpy') else np.array(frame_j['trans_world'])

            pair_trans = []
            pair_pose = []
            pair_mpjpe = []
            for pid in common_pids:
                idx_i = np.where(pids_i == pid)[0]
                idx_j = np.where(pids_j == pid)[0]
                if len(idx_i) == 0 or len(idx_j) == 0:
                    continue
                idx_i, idx_j = idx_i[0], idx_j[0]

                err = compute_frame_errors(joints_i[idx_i], joints_j[idx_j],
                                           trans_i[idx_i], trans_j[idx_j])
                pair_trans.append(err['trans_l2'])
                pair_pose.append(err['pose_l2_procrustes'])
                pair_mpjpe.append(err['mpjpe'])

            if pair_trans:
                mean_trans = np.mean(pair_trans)
                mean_pose = np.mean(pair_pose)
                mean_mpjpe = np.mean(pair_mpjpe)
                res['trans_l2_per_pair'][(i, j)].append(mean_trans)
                res['pose_l2_procrustes_per_pair'][(i, j)].append(mean_pose)
                res['mpjpe_per_pair'][(i, j)].append(mean_mpjpe)
                frame_trans_errors.append(mean_trans)
                frame_pose_errors.append(mean_pose)
                frame_mpjpe_errors.append(mean_mpjpe)
            else:
                res['trans_l2_per_pair'][(i, j)].append(np.nan)
                res['pose_l2_procrustes_per_pair'][(i, j)].append(np.nan)
                res['mpjpe_per_pair'][(i, j)].append(np.nan)

        if timestamp is None:
            timestamp = frame_idx

        res['frame_idx'].append(frame_idx)
        res['timestamp'].append(timestamp)

        if frame_trans_errors:
            res['trans_l2_mean'].append(np.mean(frame_trans_errors))
            res['trans_l2_std'].append(np.std(frame_trans_errors) if len(frame_trans_errors) > 1 else 0.0)
            res['pose_l2_procrustes_mean'].append(np.mean(frame_pose_errors))
            res['pose_l2_procrustes_std'].append(np.std(frame_pose_errors) if len(frame_pose_errors) > 1 else 0.0)
            res['mpjpe_mean'].append(np.mean(frame_mpjpe_errors))
            res['mpjpe_std'].append(np.std(frame_mpjpe_errors) if len(frame_mpjpe_errors) > 1 else 0.0)
            res['has_match'].append(True)
        else:
            res['trans_l2_mean'].append(np.nan)
            res['trans_l2_std'].append(np.nan)
            res['pose_l2_procrustes_mean'].append(np.nan)
            res['pose_l2_procrustes_std'].append(np.nan)
            res['mpjpe_mean'].append(np.nan)
            res['mpjpe_std'].append(np.nan)
            res['has_match'].append(False)

    # Convert to numpy arrays
    res['frame_idx'] = np.array(res['frame_idx'])
    res['timestamp'] = np.array(res['timestamp'])
    res['trans_l2_mean'] = np.array(res['trans_l2_mean'])
    res['trans_l2_std'] = np.array(res['trans_l2_std'])
    res['pose_l2_procrustes_mean'] = np.array(res['pose_l2_procrustes_mean'])
    res['pose_l2_procrustes_std'] = np.array(res['pose_l2_procrustes_std'])
    res['mpjpe_mean'] = np.array(res['mpjpe_mean'])
    res['mpjpe_std'] = np.array(res['mpjpe_std'])
    res['has_match'] = np.array(res['has_match'])

    # Convert per-pair lists to arrays
    for pair in pair_labels:
        res['trans_l2_per_pair'][pair] = np.array(res['trans_l2_per_pair'][pair])
        res['pose_l2_procrustes_per_pair'][pair] = np.array(res['pose_l2_procrustes_per_pair'][pair])
        res['mpjpe_per_pair'][pair] = np.array(res['mpjpe_per_pair'][pair])

    return res


def compute_fused_errors_multi(world4d_fused):
    """
    Compute pairwise errors from camera_data stored in fused world4d.

    For each frame and person with >=2 camera observations, computes all
    pairwise L2 errors between camera observations.

    Args:
        world4d_fused: Fused world4d dict with camera_data per person

    Returns:
        Dict with same structure as compute_all_pairwise_frame_errors
    """
    res = {
        'frame_idx': [],
        'timestamp': [],
        'trans_l2_mean': [],
        'trans_l2_std': [],
        'pose_l2_procrustes_mean': [],
        'pose_l2_procrustes_std': [],
        'mpjpe_mean': [],
        'mpjpe_std': [],
        'has_match': [],
        'per_joint_l2_procrustes': [],
    }

    for frame_idx in sorted(world4d_fused.keys()):
        fused_frame = world4d_fused[frame_idx]
        camera_data = fused_frame.get('camera_data', [])
        timestamp = fused_frame.get('global_timestamp', frame_idx)

        frame_trans_errors = []
        frame_pose_errors = []
        frame_mpjpe_errors = []
        frame_pj_errors = []

        for person_cam_data in camera_data:
            if len(person_cam_data) < 2:
                continue

            # Compute all pairwise errors for this person
            for ci in range(len(person_cam_data)):
                for cj in range(ci + 1, len(person_cam_data)):
                    d1 = person_cam_data[ci]
                    d2 = person_cam_data[cj]
                    j1 = d1['joints_world']
                    j2 = d2['joints_world']
                    t1 = d1['trans_world']
                    t2 = d2['trans_world']

                    err = compute_frame_errors(j1, j2, t1, t2)
                    frame_trans_errors.append(err['trans_l2'])
                    frame_pose_errors.append(err['pose_l2_procrustes'])
                    frame_mpjpe_errors.append(err['mpjpe'])
                    frame_pj_errors.append(err['per_joint_l2_procrustes'])

        res['frame_idx'].append(frame_idx)
        res['timestamp'].append(timestamp)

        if frame_trans_errors:
            res['trans_l2_mean'].append(np.mean(frame_trans_errors))
            res['trans_l2_std'].append(np.std(frame_trans_errors) if len(frame_trans_errors) > 1 else 0.0)
            res['pose_l2_procrustes_mean'].append(np.mean(frame_pose_errors))
            res['pose_l2_procrustes_std'].append(np.std(frame_pose_errors) if len(frame_pose_errors) > 1 else 0.0)
            res['mpjpe_mean'].append(np.mean(frame_mpjpe_errors))
            res['mpjpe_std'].append(np.std(frame_mpjpe_errors) if len(frame_mpjpe_errors) > 1 else 0.0)
            res['per_joint_l2_procrustes'].append(np.array(frame_pj_errors))
            res['has_match'].append(True)
        else:
            res['trans_l2_mean'].append(np.nan)
            res['trans_l2_std'].append(np.nan)
            res['pose_l2_procrustes_mean'].append(np.nan)
            res['pose_l2_procrustes_std'].append(np.nan)
            res['mpjpe_mean'].append(np.nan)
            res['mpjpe_std'].append(np.nan)
            res['per_joint_l2_procrustes'].append(np.array([]))
            res['has_match'].append(False)

    # Convert to numpy
    res['frame_idx'] = np.array(res['frame_idx'])
    res['timestamp'] = np.array(res['timestamp'])
    res['trans_l2_mean'] = np.array(res['trans_l2_mean'])
    res['trans_l2_std'] = np.array(res['trans_l2_std'])
    res['pose_l2_procrustes_mean'] = np.array(res['pose_l2_procrustes_mean'])
    res['pose_l2_procrustes_std'] = np.array(res['pose_l2_procrustes_std'])
    res['mpjpe_mean'] = np.array(res['mpjpe_mean'])
    res['mpjpe_std'] = np.array(res['mpjpe_std'])
    res['has_match'] = np.array(res['has_match'])

    return res


def compute_camera_vs_fused_error_dict(world4d_fused, cam_names=None):
    """
    Compute errors between each camera's pose estimate and the MLE fused pose.

    For each frame and person, compares each camera observation's joints/trans
    to the fused joints/trans. Returns a structured error dictionary.

    Args:
        world4d_fused: Fused world4d dict with camera_data and fused joints_world/trans_world
        cam_names: List of camera name strings. If None, uses 'camera_0', 'camera_1', etc.

    Returns:
        error_dict with structure:
            'frame_indices': array(T,)
            'timestamps': array(T,)
            'mean_fused_pose_error': {metric: array(T,) for metric in [pose_l2, trans_l2, mpjpe, pa_mpjpe]}
            '{cam_name}_fused_pose': {metric: array(T,) for metric in [...]}  (one per camera)
    """
    sorted_keys = sorted(world4d_fused.keys())
    T = len(sorted_keys)

    # Discover all camera indices present
    all_cam_indices = set()
    for frame_idx in sorted_keys:
        for person_cam_data in world4d_fused[frame_idx].get('camera_data', []):
            for cam_obs in person_cam_data:
                all_cam_indices.add(cam_obs['camera_idx'])
    all_cam_indices = sorted(all_cam_indices)

    if cam_names is None:
        cam_names_map = {ci: f'camera_{ci}' for ci in all_cam_indices}
    else:
        cam_names_map = {ci: cam_names[ci] if ci < len(cam_names) else f'camera_{ci}'
                         for ci in all_cam_indices}

    METRIC_KEYS = ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']

    # Initialize per-camera error arrays
    per_cam_errors = {}
    for ci in all_cam_indices:
        per_cam_errors[ci] = {m: np.full(T, np.nan) for m in METRIC_KEYS}

    mean_errors = {m: np.full(T, np.nan) for m in METRIC_KEYS}
    frame_indices = np.zeros(T, dtype=int)
    timestamps = np.zeros(T, dtype=float)

    for t_idx, frame_idx in enumerate(sorted_keys):
        fused_frame = world4d_fused[frame_idx]
        frame_indices[t_idx] = frame_idx
        timestamps[t_idx] = fused_frame.get('global_timestamp', frame_idx)

        fused_joints = fused_frame['joints_world']
        fused_trans = fused_frame['trans_world']
        if hasattr(fused_joints, 'numpy'):
            fused_joints = fused_joints.numpy()
        if hasattr(fused_trans, 'numpy'):
            fused_trans = fused_trans.numpy()

        camera_data = fused_frame.get('camera_data', [])

        # Accumulate errors per camera for this frame
        cam_frame_errors = {ci: {m: [] for m in METRIC_KEYS} for ci in all_cam_indices}

        for person_idx, person_cam_data in enumerate(camera_data):
            if person_idx >= len(fused_joints):
                continue
            fused_j = fused_joints[person_idx]
            fused_t = fused_trans[person_idx]

            for cam_obs in person_cam_data:
                ci = cam_obs['camera_idx']
                cam_j = cam_obs['joints_world']
                cam_t = cam_obs['trans_world']
                if hasattr(cam_j, 'numpy'):
                    cam_j = cam_j.numpy()
                if hasattr(cam_t, 'numpy'):
                    cam_t = cam_t.numpy()

                err = compute_frame_errors(cam_j, fused_j, cam_t, fused_t)
                cam_frame_errors[ci]['trans_l2'].append(err['trans_l2'])
                cam_frame_errors[ci]['pose_l2'].append(err['pose_l2'])
                cam_frame_errors[ci]['mpjpe'].append(err['mpjpe'])
                cam_frame_errors[ci]['pa_mpjpe'].append(err['pa_mpjpe'])

        # Compute per-camera means for this frame
        all_cam_means = {m: [] for m in METRIC_KEYS}
        for ci in all_cam_indices:
            for m in METRIC_KEYS:
                vals = cam_frame_errors[ci][m]
                if vals:
                    mean_val = float(np.mean(vals))
                    per_cam_errors[ci][m][t_idx] = mean_val
                    all_cam_means[m].append(mean_val)

        # Compute mean across all cameras
        for m in METRIC_KEYS:
            if all_cam_means[m]:
                mean_errors[m][t_idx] = float(np.mean(all_cam_means[m]))

    # Build result dict
    error_dict = {
        'frame_indices': frame_indices,
        'timestamps': timestamps,
        'mean_fused_pose_error': mean_errors,
    }
    for ci in all_cam_indices:
        key = f'{cam_names_map[ci]}_fused_pose'
        error_dict[key] = per_cam_errors[ci]

    return error_dict


def compute_camera_person_angles_multi(world4d_fused):
    """
    Compute pairwise angles between camera-to-person lines for all camera pairs.

    Args:
        world4d_fused: Fused world4d dict with camera_data per person

    Returns:
        Dict with:
            frame_indices: array of frame indices
            angles_per_pair: dict (cam_i, cam_j) -> list of angle arrays
            mean_angle_per_frame: array of mean angles per frame
    """
    res = {
        'frame_indices': [],
        'angles_per_pair': {},
        'mean_angle_per_frame': [],
    }

    for frame_idx in sorted(world4d_fused.keys()):
        fused_frame = world4d_fused[frame_idx]
        camera_data = fused_frame.get('camera_data', [])
        fused_joints = fused_frame['joints_world']
        if hasattr(fused_joints, 'numpy'):
            fused_joints = fused_joints.numpy()

        frame_angles = []

        for person_i, person_cam_data in enumerate(camera_data):
            if len(person_cam_data) < 2:
                continue

            person_pos = fused_joints[person_i].mean(axis=0)  # (3,) centroid

            for ci in range(len(person_cam_data)):
                for cj in range(ci + 1, len(person_cam_data)):
                    cam_i_idx = person_cam_data[ci]['camera_idx']
                    cam_j_idx = person_cam_data[cj]['camera_idx']

                    c1 = person_cam_data[ci]['camera'][:3, 3]
                    c2 = person_cam_data[cj]['camera'][:3, 3]

                    v1 = person_pos - c1
                    v2 = person_pos - c2
                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)

                    if norm1 < 1e-6 or norm2 < 1e-6:
                        continue

                    cos_angle = np.clip(np.dot(v1 / norm1, v2 / norm2), -1.0, 1.0)
                    angle_deg = np.degrees(np.arccos(cos_angle))
                    frame_angles.append(angle_deg)

                    pair_key = (min(cam_i_idx, cam_j_idx), max(cam_i_idx, cam_j_idx))
                    if pair_key not in res['angles_per_pair']:
                        res['angles_per_pair'][pair_key] = []
                    res['angles_per_pair'][pair_key].append(angle_deg)

        res['frame_indices'].append(frame_idx)
        res['mean_angle_per_frame'].append(np.mean(frame_angles) if frame_angles else np.nan)

    res['frame_indices'] = np.array(res['frame_indices'])
    res['mean_angle_per_frame'] = np.array(res['mean_angle_per_frame'])

    return res


# =========================================================
# FOOT SKATING AND STABILITY METRICS
# =========================================================

FOOT_JOINT_INDICES = [19, 20, 21, 22, 23, 24]  # left/right big toe, pinky, heel


def compute_foot_skating_metric(world4d, fps=60, k=10.0):
    """
    Compute foot skating error for a world4d dictionary.

    Skating score per joint per frame:
        weight = 1 / (1 + exp(k * z))     [high near ground, low when airborne]
        skating = weight * (vx^2 + vy^2)   [weighted transverse velocity squared]

    Tracks individuals by PID (not array index) and uses actual inter-frame
    timestamps to compute velocity.  This avoids spurious spikes when PIDs
    change between consecutive frames (e.g. after spatial_fusion_mle merges
    two cameras with different PID sets) and when frames are unevenly spaced
    due to stride-based processing.
    """
    import numpy as np

    if not world4d:
        return {'frame_idx': np.array([]), 'timestamp': np.array([]), 'skating_per_frame': np.array([]), 'skating_mean': np.nan}

    sorted_keys = sorted(world4d.keys())
    T = len(sorted_keys)

    # --- 1. Collect per-PID sequences of (frame_key, timestamp, joints[25,3]) ---
    pid_data = {}  # pid -> list of (frame_key, timestamp_s, joints_np)
    for frame in sorted_keys:
        fd = world4d[frame]
        ts_raw = fd.get('global_timestamp', None)
        if ts_raw is None:
            continue
        # Normalise timestamp to seconds
        ts_s = float(ts_raw) / 1000.0 if float(ts_raw) > 1e6 else float(ts_raw)

        tids = fd.get('track_id', [])
        joints = fd.get('joints_world', None)
        if joints is None or len(tids) == 0:
            continue

        if hasattr(joints, 'cpu'):
            j_np = joints.detach().cpu().numpy()
        else:
            j_np = np.asarray(joints)

        if j_np.ndim == 2:
            j_np = j_np[np.newaxis]

        tids_np = tids.numpy().astype(int) if hasattr(tids, 'numpy') else np.array(tids).astype(int)

        for i, pid in enumerate(tids_np):
            if i >= j_np.shape[0]:
                continue
            pid_data.setdefault(int(pid), []).append((frame, ts_s, j_np[i]))  # (25, 3)

    all_pids = sorted(pid_data.keys())
    if not all_pids:
        return {
            'frame_idx': np.array(sorted_keys),
            'timestamp': np.array([world4d[f].get('global_timestamp', float(f)) for f in sorted_keys]).reshape(T, 1),
            'skating_per_frame': np.full((T, 0), np.nan),
            'skating_mean': np.nan,
            'skating_pct': np.nan,
        }

    # --- 2. For each PID compute per-frame skating scores ---
    # Output: frame_key -> {pid: mean_skating_over_foot_joints}
    frame_pid_skating = {fk: {} for fk in sorted_keys}

    for pid in all_pids:
        entries = sorted(pid_data[pid], key=lambda x: x[0])  # sort by frame key
        if len(entries) < 2:
            continue

        for ei in range(1, len(entries)):
            fk_prev, ts_prev, j_prev = entries[ei - 1]
            fk_curr, ts_curr, j_curr = entries[ei]

            dt = ts_curr - ts_prev
            if dt <= 0:
                continue

            scores = []
            for fi, joint_idx in enumerate(FOOT_JOINT_INDICES):
                z = j_curr[joint_idx, 2]
                if np.isnan(z):
                    continue
                with np.errstate(over='ignore'):
                    weight = 1.0 / (1.0 + np.exp(k * z))
                vx = (j_curr[joint_idx, 0] - j_prev[joint_idx, 0]) / dt
                vy = (j_curr[joint_idx, 1] - j_prev[joint_idx, 1]) / dt
                scores.append(weight * (vx ** 2 + vy ** 2))

            if scores:
                frame_pid_skating[fk_curr][pid] = float(np.mean(scores))

    # --- 3. Assemble (T, max_people) output array ---
    P = len(all_pids)
    pid_to_col = {pid: col for col, pid in enumerate(all_pids)}
    mean_foot_skating = np.full((T, P), np.nan)

    for ti, fk in enumerate(sorted_keys):
        for pid, score in frame_pid_skating[fk].items():
            col = pid_to_col.get(pid)
            if col is not None:
                mean_foot_skating[ti, col] = score

    with np.errstate(invalid='ignore'):
        skating_mean = float(np.nanmean(mean_foot_skating))

    T, P = mean_foot_skating.shape

    # % of frames where any person's mean foot skating score exceeds threshold
    SKATING_THRESHOLD = 0.5  # weighted velocity^2 in m^2/s^2
    valid_frames = ~np.all(np.isnan(mean_foot_skating), axis=1)
    frame_has_skating = np.any(mean_foot_skating > SKATING_THRESHOLD, axis=1)
    n_valid = int(np.sum(valid_frames))
    skating_pct = float(np.sum(frame_has_skating[valid_frames]) / n_valid * 100) if n_valid > 0 else float('nan')

    foot_skating_metrics = {
        'frame_idx': np.array(sorted_keys),
        'timestamp': np.array([world4d[frame].get('global_timestamp', float(frame)) for frame in sorted_keys]).reshape(T, 1),
        'skating_per_frame': mean_foot_skating,  # (T, P)
        'skating_mean': skating_mean,
        'skating_pct': skating_pct,  # % of frames with skating score > 0.5
    }
    return foot_skating_metrics


# def compute_foot_skating_metric(world4d, fps=60, k=10.0):
#     """
#     Compute foot skating error for a world4d dictionary.

#     Skating score per joint per frame:
#         weight = 1 / (1 + exp(k * z))     [high near ground, low when airborne]
#         skating = weight * (vx^2 + vy^2)   [weighted transverse velocity squared]

#     """

#     sorted_keys = sorted(world4d.keys())
#     # T, P, 25, 3
#     world_joints = np.array([world4d[frame].get('joints_world', np.full((0, 25, 3), None)) for frame in sorted_keys])
#     # (T, P, 6, 3)
#     foot_joints = world_joints[:, :, FOOT_JOINT_INDICES, :]  

#     foot_skating = np.full(foot_joints.shape[0:3], np.nan)  # (T, P, 6)

#     for person_idx in range(world_joints.shape[1]):
#         for joint_i, joint_idx in enumerate(FOOT_JOINT_INDICES):
#             z = foot_joints[:, person_idx, joint_i, 2]  # (T,)
#             weight = 1.0 / (1.0 + np.exp(k * z))

#             vx = np.diff(foot_joints[:, person_idx, joint_i, 0], axis=0) * fps
#             vy = np.diff(foot_joints[:, person_idx, joint_i, 1], axis=0) * fps

#             skating_score = weight[1:] * (vx ** 2 + vy ** 2)
#             foot_skating[1:, person_idx, joint_i] = skating_score

    
#     mean_foot_skating = np.mean(foot_skating, axis=2)

#     T, P = mean_foot_skating.shape[0:2]

#     foot_skating_metrics = {
#         'frame_idx': np.array(sorted_keys),
#         'timestamp': np.array([world4d[frame].get('global_timestamp', float(frame)) for frame in sorted_keys]).reshape(T,1),
#         'skating_per_frame': mean_foot_skating,  # (T, P)
#         'skating_mean': float(np.nanmean(mean_foot_skating)),
#     }

#     return foot_skating_metrics


import numpy as np
import torch
from scipy.spatial import ConvexHull

FOOT_JOINT_INDICES = [19, 20, 21, 22, 23, 24]
LEFT_FOOT_JOINT_INDICES = [19, 20, 21]   # left_big_toe, left_pinky, left_heel
RIGHT_FOOT_JOINT_INDICES = [22, 23, 24]  # right_big_toe, right_pinky, right_heel
PELVIS_JOINT_INDEX = 8

def _point_to_convex_hull_distance(P, C):
    """
    Computes the shortest distance from a 2D point P to a convex hull defined by points C.
    
    Args:
        P: (2,) numpy array, Center of Mass XY
        C: (K, 2) numpy array, Contact points XY
    Returns:
        float: 0.0 if P is inside the hull, otherwise the minimum distance to the hull edges.
    """
    if len(C) < 3:
        return np.nan
        
    try:
        hull = ConvexHull(C)
    except Exception:
        # Fallback for degenerate/collinear points
        return np.nan 
        
    # 1. Check if P is inside the convex hull
    # Hull equations: dot(normal, x) + offset <= 0 for all points inside
    eqs = hull.equations 
    distances_signed = np.dot(eqs[:, :-1], P) + eqs[:, -1]
    
    # If all signed distances are <= 0 (with minor float tolerance), it's inside
    if np.all(distances_signed <= 1e-6):
        return 0.0 
        
    # 2. P is outside. Find the minimum distance to any line segment forming the hull.
    vertices = hull.vertices
    min_dist = float('inf')
    
    for i in range(len(vertices)):
        v1 = C[vertices[i]]
        v2 = C[vertices[(i + 1) % len(vertices)]]
        
        # Project P onto line segment v1-v2
        edge = v2 - v1
        length_sq = np.sum(edge**2)
        
        if length_sq == 0:
            dist = np.linalg.norm(P - v1)
        else:
            # t is the parameterized projection bounded between [0, 1] for the segment
            t = max(0.0, min(1.0, np.dot(P - v1, edge) / length_sq))
            projection = v1 + t * edge
            dist = np.linalg.norm(P - projection)
            
        min_dist = min(min_dist, dist)
        
    return float(min_dist)

def compute_stability_metric(world4d, contact_threshold=0.05):
    """
    Computes stability error for a world4d dictionary.

    Stability error = min_Q ||P - Q||_2 where:
        P = center of mass (pelvis) projected to XY plane
        Q = convex hull of ground contact foot joints in XY

    Returns 0 if COM projection is inside the support polygon.
    Returns NaN if fewer than 3 contact points (degenerate hull).
    """
    sorted_keys = sorted(world4d.keys())
    
    # 1. Compute robust global floor (Median of per-frame minimums)
    frame_min_zs = []
    for frame in sorted_keys:
        joints = world4d[frame].get('joints_world', [])
        if len(joints) > 0:
            if isinstance(joints, torch.Tensor): joints = joints.numpy()
            j_np = np.asarray(joints, dtype=float)
            if j_np.ndim == 3 and j_np.shape[1:] == (25, 3):
                frame_min_zs.append(np.min(j_np[:, FOOT_JOINT_INDICES, 2]))
                
    global_min_z = np.median(frame_min_zs) if frame_min_zs else 0.0

    # Find the maximum number of people in any frame to pre-allocate output arrays cleanly
    max_people = max([len(world4d[f].get('joints_world', [])) for f in sorted_keys], default=0)
    T = len(sorted_keys)
    
    stability = np.full((T, max_people), np.nan)
    foot_contact_mask = np.full((T, max_people, 6), False)
    
    # 2. Compute stability metrics per frame, per person
    for t_idx, frame in enumerate(sorted_keys):
        joints = world4d[frame].get('joints_world', [])
        
        if len(joints) == 0:
            continue
            
        if isinstance(joints, torch.Tensor):
            joints = joints.numpy()
        joints = np.asarray(joints, dtype=float)
        
        if joints.shape[1:] != (25, 3):
            continue
            
        for p_idx in range(len(joints)):
            # Normalize foot Z heights against the robust floor
            foot_joints = joints[p_idx, FOOT_JOINT_INDICES, :].copy()
            foot_z = foot_joints[:, 2] - global_min_z
            
            # Determine contact
            contact_mask = foot_z < contact_threshold
            foot_contact_mask[t_idx, p_idx] = contact_mask
            
            # Extract true COM from the 3D pelvis
            com_xy = joints[p_idx, PELVIS_JOINT_INDEX, :2]
            
            # Extract XY coordinates of joints currently touching the ground
            contact_points_xy = foot_joints[contact_mask, :2]
            
            # Compute distance to support polygon
            stability[t_idx, p_idx] = _point_to_convex_hull_distance(com_xy, contact_points_xy)

    stability_dict = {
        'frame_idx': np.array(sorted_keys),
        'timestamp': np.array([world4d[frame].get('global_timestamp', float(frame)) for frame in sorted_keys]),
        'stability_per_frame': stability,       # (T, max_P)
        'stability_mean': float(np.nanmean(stability)), 
        'foot_contact': foot_contact_mask,      # (T, max_P, 6)
        'global_min_z': global_min_z
    }

    return stability_dict


def compute_cross_view_consistency_metrics(world4d1, world4d2):
    """
    Cross-view foot kinematics and stability consistency between two temporally aligned
    world4d dicts (PIDs must already be matched via match_pid_ids).

    Per matched PID per frame computes:
      stability_consistency  — |stab1 − stab2|  (m), where stab = COM-to-support-polygon dist
      foot_velocity_consistency — mean ||v1 − v2||_2 over foot joints (m/s)
      foot_height_consistency   — mean |z1 − z2| over foot joints (m)
    All three are also broken out into left / right foot.

    Lower values → the two views agree more.

    Returns a dict with per-frame arrays (_per_frame suffix) and scalar nanmeans (_mean suffix).
    """
    CONTACT_THRESHOLD = 0.05
    LFJ = LEFT_FOOT_JOINT_INDICES
    RFJ = RIGHT_FOOT_JOINT_INDICES
    AFJ = LFJ + RFJ

    def _to_np(x):
        if x is None:
            return None
        return np.asarray(x.numpy() if hasattr(x, 'numpy') else x, dtype=float)

    _empty = np.array([], dtype=float)
    _nan = float('nan')

    shared_frames = sorted(set(world4d1.keys()) & set(world4d2.keys()))
    print(f"[cross_view_consistency] w4d1 keys={len(world4d1)}, w4d2 keys={len(world4d2)}, "
          f"shared={len(shared_frames)}")
    if not shared_frames:
        print("  → EARLY EXIT: no shared frame indices — final_w1/w2 keys don't overlap")
        return {
            'frame_idx': _empty, 'timestamp': _empty, 'has_match': np.array([], dtype=bool),
            'stability_consistency_per_frame': _empty,
            'foot_velocity_consistency_per_frame': _empty,
            'foot_velocity_left_per_frame': _empty,
            'foot_velocity_right_per_frame': _empty,
            'foot_height_consistency_per_frame': _empty,
            'foot_height_left_per_frame': _empty,
            'foot_height_right_per_frame': _empty,
            'stability_consistency_mean': _nan,
            'foot_velocity_consistency_mean': _nan,
            'foot_velocity_left_mean': _nan,
            'foot_velocity_right_mean': _nan,
            'foot_height_consistency_mean': _nan,
            'foot_height_left_mean': _nan,
            'foot_height_right_mean': _nan,
        }

    # Compute per-camera floor levels independently so a Z-offset between cameras
    # doesn't pull the shared threshold out of range for either view.
    def _floor_z(w4d):
        mins = []
        for fk in sorted(w4d.keys()):
            j = _to_np(w4d[fk].get('joints_world'))
            if j is not None and j.ndim == 3 and j.shape[1] == 25:
                mins.append(float(np.min(j[:, AFJ, 2])))
        return float(np.median(mins)) if mins else 0.0

    global_min_z1 = _floor_z(world4d1)
    global_min_z2 = _floor_z(world4d2)
    print(f"  floor_z: cam1={global_min_z1:.4f}m  cam2={global_min_z2:.4f}m")

    # Diagnostic: sample first shared frame to check PID matching
    _sample_fk = shared_frames[0]
    _td1 = world4d1[_sample_fk].get('track_id', [])
    _td2 = world4d2[_sample_fk].get('track_id', [])
    _pids1_s = list(np.asarray(_td1.numpy() if hasattr(_td1, 'numpy') else _td1, dtype=int).tolist())
    _pids2_s = list(np.asarray(_td2.numpy() if hasattr(_td2, 'numpy') else _td2, dtype=int).tolist())
    print(f"  sample frame {_sample_fk}: cam1 pids={_pids1_s}  cam2 pids={_pids2_s}  "
          f"common={sorted(set(_pids1_s) & set(_pids2_s))}")

    def _stab(j_person, min_z):
        fz = j_person[AFJ, 2] - min_z
        contact_xy = j_person[AFJ][fz < CONTACT_THRESHOLD, :2]
        return _point_to_convex_hull_distance(j_person[PELVIS_JOINT_INDEX, :2], contact_xy)

    frame_idxs, timestamps, has_matches = [], [], []
    stab_pf, fvel_pf, fvel_l_pf, fvel_r_pf = [], [], [], []
    fht_pf, fht_l_pf, fht_r_pf = [], [], []

    prev1, prev2 = {}, {}  # pid -> (ts_s, joints_np (25,3))

    def _append_nan():
        has_matches.append(False)
        for lst in (stab_pf, fvel_pf, fvel_l_pf, fvel_r_pf, fht_pf, fht_l_pf, fht_r_pf):
            lst.append(_nan)

    for fk in shared_frames:
        fd1, fd2 = world4d1[fk], world4d2[fk]
        ts = fd1.get('global_timestamp', fk)
        ts_s = float(ts) / 1000.0 if float(ts) > 1e6 else float(ts)

        frame_idxs.append(fk)
        timestamps.append(ts)

        tids1 = fd1.get('track_id', [])
        tids2 = fd2.get('track_id', [])
        if not (len(tids1) > 0 and len(tids2) > 0):
            _append_nan()
            continue

        jw1 = _to_np(fd1.get('joints_world'))
        jw2 = _to_np(fd2.get('joints_world'))
        if jw1 is None or jw2 is None:
            _append_nan()
            continue

        pids1 = np.asarray(tids1.numpy() if hasattr(tids1, 'numpy') else tids1, dtype=int)
        pids2 = np.asarray(tids2.numpy() if hasattr(tids2, 'numpy') else tids2, dtype=int)
        common_pids = sorted(set(pids1.tolist()) & set(pids2.tolist()))

        # Build matched (j1, j2, track_key) pairs. track_key is an int PID when
        # PID matching works, or a tuple pelvis-position key for the spatial fallback.
        matched_pairs = []
        use_spatial = not common_pids
        if not use_spatial:
            for pid in common_pids:
                i1 = list(pids1).index(pid)
                i2 = list(pids2).index(pid)
                if i1 < len(jw1) and i2 < len(jw2):
                    matched_pairs.append((jw1[i1], jw2[i2], int(pid)))
        else:
            spatial_matches = extract_matched_joints_spatial(fd1, fd2)
            for m in spatial_matches:
                if m['idx1'] < len(jw1) and m['idx2'] < len(jw2):
                    j1_sp = jw1[m['idx1']]
                    j2_sp = jw2[m['idx2']]
                    # Use pelvis-position tuple as a stable cross-frame key
                    key = tuple(np.round(j1_sp[PELVIS_JOINT_INDEX], 2))
                    matched_pairs.append((j1_sp, j2_sp, key))

        if not matched_pairs:
            _append_nan()
            continue

        stab_diffs, vel_diffs, vel_l_diffs, vel_r_diffs = [], [], [], []
        ht_diffs, ht_l_diffs, ht_r_diffs = [], [], []

        for j1, j2, track_key in matched_pairs:
            # Stability consistency
            s1, s2 = _stab(j1, global_min_z1), _stab(j2, global_min_z2)
            if not (np.isnan(s1) or np.isnan(s2)):
                stab_diffs.append(abs(s1 - s2))

            # Foot height consistency (each camera relative to its own floor)
            h1l = j1[LFJ, 2] - global_min_z1
            h2l = j2[LFJ, 2] - global_min_z2
            h1r = j1[RFJ, 2] - global_min_z1
            h2r = j2[RFJ, 2] - global_min_z2
            hl = float(np.mean(np.abs(h1l - h2l)))
            hr = float(np.mean(np.abs(h1r - h2r)))
            ht_l_diffs.append(hl)
            ht_r_diffs.append(hr)
            ht_diffs.append((hl + hr) / 2)

            # Foot velocity consistency.
            # For spatial fallback: find closest previous entry by pelvis position.
            if use_spatial:
                pelvis = j1[PELVIS_JOINT_INDEX]
                best1, best2, best_dist = None, None, 1.5
                for k, (ts_k, j_k) in prev1.items():
                    d = np.linalg.norm(pelvis - j_k[PELVIS_JOINT_INDEX])
                    if d < best_dist:
                        best_dist = d
                        best1 = k
                pelvis2 = j2[PELVIS_JOINT_INDEX]
                best_dist2 = 1.5
                for k, (ts_k, j_k) in prev2.items():
                    d = np.linalg.norm(pelvis2 - j_k[PELVIS_JOINT_INDEX])
                    if d < best_dist2:
                        best_dist2 = d
                        best2 = k
                prev_key1, prev_key2 = best1, best2
            else:
                prev_key1 = prev_key2 = track_key

            if prev_key1 is not None and prev_key1 in prev1 and \
               prev_key2 is not None and prev_key2 in prev2:
                ts1_p, j1_p = prev1[prev_key1]
                ts2_p, j2_p = prev2[prev_key2]
                dt1 = ts_s - ts1_p
                dt2 = ts_s - ts2_p
                if dt1 > 0 and dt2 > 0:
                    vl1 = (j1[LFJ] - j1_p[LFJ]) / dt1  # (3, 3)
                    vl2 = (j2[LFJ] - j2_p[LFJ]) / dt2
                    vr1 = (j1[RFJ] - j1_p[RFJ]) / dt1
                    vr2 = (j2[RFJ] - j2_p[RFJ]) / dt2
                    vl = float(np.mean(np.linalg.norm(vl1 - vl2, axis=1)))
                    vr = float(np.mean(np.linalg.norm(vr1 - vr2, axis=1)))
                    vel_l_diffs.append(vl)
                    vel_r_diffs.append(vr)
                    vel_diffs.append((vl + vr) / 2)
            prev1[track_key] = (ts_s, j1)
            prev2[track_key] = (ts_s, j2)

        has_matches.append(bool(matched_pairs))
        stab_pf.append(float(np.nanmean(stab_diffs)) if stab_diffs else _nan)
        fvel_pf.append(float(np.nanmean(vel_diffs)) if vel_diffs else _nan)
        fvel_l_pf.append(float(np.nanmean(vel_l_diffs)) if vel_l_diffs else _nan)
        fvel_r_pf.append(float(np.nanmean(vel_r_diffs)) if vel_r_diffs else _nan)
        fht_pf.append(float(np.nanmean(ht_diffs)) if ht_diffs else _nan)
        fht_l_pf.append(float(np.nanmean(ht_l_diffs)) if ht_l_diffs else _nan)
        fht_r_pf.append(float(np.nanmean(ht_r_diffs)) if ht_r_diffs else _nan)

    def _arr(lst):
        return np.array(lst, dtype=float)

    result = {
        'frame_idx': np.array(frame_idxs),
        'timestamp': np.array(timestamps),
        'has_match': np.array(has_matches),
        'stability_consistency_per_frame': _arr(stab_pf),
        'foot_velocity_consistency_per_frame': _arr(fvel_pf),
        'foot_velocity_left_per_frame': _arr(fvel_l_pf),
        'foot_velocity_right_per_frame': _arr(fvel_r_pf),
        'foot_height_consistency_per_frame': _arr(fht_pf),
        'foot_height_left_per_frame': _arr(fht_l_pf),
        'foot_height_right_per_frame': _arr(fht_r_pf),
    }
    result['stability_consistency_mean'] = float(np.nanmean(result['stability_consistency_per_frame']))
    result['foot_velocity_consistency_mean'] = float(np.nanmean(result['foot_velocity_consistency_per_frame']))
    result['foot_velocity_left_mean'] = float(np.nanmean(result['foot_velocity_left_per_frame']))
    result['foot_velocity_right_mean'] = float(np.nanmean(result['foot_velocity_right_per_frame']))
    result['foot_height_consistency_mean'] = float(np.nanmean(result['foot_height_consistency_per_frame']))
    result['foot_height_left_mean'] = float(np.nanmean(result['foot_height_left_per_frame']))
    result['foot_height_right_mean'] = float(np.nanmean(result['foot_height_right_per_frame']))
    return result


# ============================================================
# POSE FRAGMENTATION METRICS
# ============================================================

def compute_naive_switch_count(world4d, spatial_threshold=0.2):
    """
    Detect naive PID switch events in a single-camera world4d.

    A naive switch is a pair (pid_i at frame_t, pid_j at frame_{t+1}) where
    pid_i != pid_j but their trans_world positions are within spatial_threshold
    metres of each other. This indicates a likely re-identification failure.

    Args:
        world4d: Dictionary mapping frame_idx to frame data.
        spatial_threshold: Maximum distance (m) between consecutive positions
            of different PIDs to count as a switch event. Default 0.2 m.

    Returns:
        dict with keys:
            'count': total number of switch events detected
            'events': list of dicts, each with keys:
                'frame_idx_before', 'frame_idx_after',
                'pid_before', 'pid_after',
                'distance', 'timestamp_before', 'timestamp_after'
    """
    if not world4d:
        return {'count': 0, 'events': []}

    sorted_keys = sorted(world4d.keys())
    events = []

    for ki in range(len(sorted_keys) - 1):
        frame_t = sorted_keys[ki]
        frame_t1 = sorted_keys[ki + 1]

        frame_before = world4d[frame_t]
        frame_after = world4d[frame_t1]

        track_ids_before = frame_before.get('track_id', [])
        track_ids_after = frame_after.get('track_id', [])

        if len(track_ids_before) == 0 or len(track_ids_after) == 0:
            continue

        trans_before = frame_before.get('trans_world')
        trans_after = frame_after.get('trans_world')

        if trans_before is None or trans_after is None:
            continue

        # Handle torch tensors
        if hasattr(track_ids_before, 'numpy'):
            track_ids_before = track_ids_before.numpy().astype(int)
        else:
            track_ids_before = np.array(track_ids_before, dtype=int)

        if hasattr(track_ids_after, 'numpy'):
            track_ids_after = track_ids_after.numpy().astype(int)
        else:
            track_ids_after = np.array(track_ids_after, dtype=int)

        if hasattr(trans_before, 'numpy'):
            trans_before = trans_before.numpy()
        if hasattr(trans_after, 'numpy'):
            trans_after = trans_after.numpy()

        ts_before = frame_before.get('global_timestamp', float(frame_t))
        ts_after = frame_after.get('global_timestamp', float(frame_t1))

        # Build pid->trans lookup
        pid_to_trans_before = {int(pid): trans_before[i] for i, pid in enumerate(track_ids_before)}
        pid_to_trans_after = {int(pid): trans_after[i] for i, pid in enumerate(track_ids_after)}

        for pid_b, t_b in pid_to_trans_before.items():
            for pid_a, t_a in pid_to_trans_after.items():
                if pid_b == pid_a:
                    continue
                dist = float(np.linalg.norm(t_b[:3] - t_a[:3]))
                if dist < spatial_threshold:
                    events.append({
                        'frame_idx_before': frame_t,
                        'frame_idx_after': frame_t1,
                        'pid_before': pid_b,
                        'pid_after': pid_a,
                        'distance': dist,
                        'timestamp_before': ts_before,
                        'timestamp_after': ts_after,
                    })

    return {'count': len(events), 'events': events}


def detect_trajectory_endpoints(world4d):
    """
    For each PID in a world4d, extract trajectory summary information.

    Args:
        world4d: Dictionary mapping frame_idx to frame data.

    Returns:
        dict mapping pid -> {
            'start_frame': int,
            'end_frame': int,
            'start_trans': np.ndarray (3,),
            'end_trans': np.ndarray (3,),
            'active_frames': sorted list[int],
            'start_timestamp': float,
            'end_timestamp': float,
        }
    """
    if not world4d:
        return {}

    frame_indices = sorted(world4d.keys())

    # Accumulate per-PID observations
    pid_obs = {}  # pid -> list of (frame_idx, trans, timestamp)
    for frame_idx in frame_indices:
        frame = world4d[frame_idx]
        track_ids = frame.get('track_id', [])
        if len(track_ids) == 0:
            continue

        trans_world = frame.get('trans_world')
        if trans_world is None:
            continue

        timestamp = frame.get('global_timestamp', float(frame_idx))

        if hasattr(track_ids, 'numpy'):
            track_ids = track_ids.numpy().astype(int)
        else:
            track_ids = np.array(track_ids, dtype=int)

        if hasattr(trans_world, 'numpy'):
            trans_world = trans_world.numpy()

        for i, pid in enumerate(track_ids):
            pid = int(pid)
            if pid not in pid_obs:
                pid_obs[pid] = []
            trans = trans_world[i].copy() if trans_world.ndim > 1 else trans_world.copy()
            pid_obs[pid].append((frame_idx, trans, timestamp))

    # Build summary
    endpoints = {}
    for pid, obs in pid_obs.items():
        obs_sorted = sorted(obs, key=lambda x: x[0])
        active_frames = [o[0] for o in obs_sorted]
        endpoints[pid] = {
            'start_frame': active_frames[0],
            'end_frame': active_frames[-1],
            'start_trans': obs_sorted[0][1],
            'end_trans': obs_sorted[-1][1],
            'active_frames': active_frames,
            'start_timestamp': obs_sorted[0][2],
            'end_timestamp': obs_sorted[-1][2],
        }
    return endpoints


def detect_candidate_switches(world4d, max_gap_frames=30, spatial_threshold=1.0):
    """
    Find candidate PID switch events within a single camera's world4d.

    A candidate switch is a pair (pid_i, pid_j) where pid_i's trajectory ends
    before pid_j's begins, the gap is within max_gap_frames sorted-key positions,
    and their spatial positions at the handoff are within spatial_threshold metres.

    Args:
        world4d: Dictionary mapping frame_idx to frame data.
        max_gap_frames: Maximum number of sorted-key steps between end of pid_i
            and start of pid_j. Default 30.
        spatial_threshold: Maximum Euclidean distance (m) between end_trans of
            pid_i and start_trans of pid_j. Default 1.0 m.

    Returns:
        list of dicts, each with keys:
            'pid_end', 'pid_start', 'end_frame', 'start_frame',
            'gap_frames', 'handoff_distance',
            'end_trans', 'start_trans',
            'end_timestamp', 'start_timestamp'
    """
    if not world4d:
        return []

    endpoints = detect_trajectory_endpoints(world4d)
    if not endpoints:
        return []

    sorted_keys = sorted(world4d.keys())
    key_to_pos = {k: i for i, k in enumerate(sorted_keys)}

    candidates = []
    pid_list = list(endpoints.keys())

    for pi, pid_i in enumerate(pid_list):
        ep_i = endpoints[pid_i]
        pos_end_i = key_to_pos.get(ep_i['end_frame'])
        if pos_end_i is None:
            continue

        for pid_j in pid_list:
            if pid_i == pid_j:
                continue
            ep_j = endpoints[pid_j]
            pos_start_j = key_to_pos.get(ep_j['start_frame'])
            if pos_start_j is None:
                continue

            gap = pos_start_j - pos_end_i
            if gap <= 0 or gap > max_gap_frames:
                continue

            dist = float(np.linalg.norm(ep_i['end_trans'][:3] - ep_j['start_trans'][:3]))
            if dist < spatial_threshold:
                candidates.append({
                    'pid_end': pid_i,
                    'pid_start': pid_j,
                    'end_frame': ep_i['end_frame'],
                    'start_frame': ep_j['start_frame'],
                    'gap_frames': gap,
                    'handoff_distance': dist,
                    'end_trans': ep_i['end_trans'].copy(),
                    'start_trans': ep_j['start_trans'].copy(),
                    'end_timestamp': ep_i['end_timestamp'],
                    'start_timestamp': ep_j['start_timestamp'],
                })

    candidates.sort(key=lambda x: x['end_frame'])
    return candidates


def compute_cvtss(world4d_list, max_gap_frames=30, spatial_threshold=1.0, confirmation_radius=1.0):
    """
    Compute the Cross-View Trajectory Stitching Score (CVTSS).

    For each camera A, detect candidate switch events (PID fragmentation).
    Then for each candidate, check if any other camera B has a single continuous
    trajectory that spans both segments — confirming it as a true fragmentation.

    Args:
        world4d_list: List of world4d dicts (one per camera).
        max_gap_frames: Max gap (in sorted-key steps) for candidate detection.
        spatial_threshold: Max handoff distance (m) for candidate detection.
        confirmation_radius: Max mean distance (m) for cross-view confirmation.

    Returns:
        dict with keys:
            'cvtss': float (NaN if no candidates)
            'num_candidates': int
            'num_confirmed': int
            'confirmed_events': list of dicts with keys:
                'camera_a_idx', 'camera_b_idx', 'pid_end', 'pid_start',
                'confirming_pid_b', 'end_frame', 'start_frame', 'handoff_distance'
            'candidate_events_per_cam': list of candidate lists (one per camera)
    """
    if not world4d_list:
        return {
            'cvtss': float('nan'), 'num_candidates': 0, 'num_confirmed': 0,
            'confirmed_events': [], 'candidate_events_per_cam': [],
        }

    n_cams = len(world4d_list)
    candidate_events_per_cam = []

    for cam_a_idx in range(n_cams):
        w4d_a = world4d_list[cam_a_idx]
        if w4d_a is None or len(w4d_a) == 0:
            candidate_events_per_cam.append([])
        else:
            candidates = detect_candidate_switches(w4d_a, max_gap_frames, spatial_threshold)
            candidate_events_per_cam.append(candidates)

    # Pre-compute trajectory endpoints for all cameras
    endpoints_per_cam = []
    for w4d in world4d_list:
        if w4d is None or len(w4d) == 0:
            endpoints_per_cam.append({})
        else:
            endpoints_per_cam.append(detect_trajectory_endpoints(w4d))

    total_candidates = sum(len(c) for c in candidate_events_per_cam)
    confirmed_events = []

    for cam_a_idx in range(n_cams):
        candidates_a = candidate_events_per_cam[cam_a_idx]
        w4d_a = world4d_list[cam_a_idx]
        if not candidates_a or w4d_a is None:
            continue

        for cand in candidates_a:
            pid_end = cand['pid_end']
            pid_start = cand['pid_start']

            # Get active frames of both segments from camera A
            endpoints_a = endpoints_per_cam[cam_a_idx]
            active_end = endpoints_a[pid_end]['active_frames'] if pid_end in endpoints_a else []
            active_start = endpoints_a[pid_start]['active_frames'] if pid_start in endpoints_a else []

            if not active_end or not active_start:
                continue

            # Query all other cameras
            confirmed = False
            for cam_b_idx in range(n_cams):
                if cam_b_idx == cam_a_idx or confirmed:
                    break
                w4d_b = world4d_list[cam_b_idx]
                endpoints_b = endpoints_per_cam[cam_b_idx]
                if not endpoints_b or w4d_b is None:
                    continue

                # For each B-PID, check if it's close to both segments from A
                pid_b_list = list(endpoints_b.keys())
                cost_matrix = np.full((len(pid_b_list), 2), np.inf)

                for bi, pid_b in enumerate(pid_b_list):
                    ep_b = endpoints_b[pid_b]
                    b_active = ep_b['active_frames']

                    # --- Check proximity to pid_end segment (active_end frames) ---
                    dists_end = _sample_cross_view_distances(
                        w4d_a, w4d_b, active_end, pid_end, pid_b)
                    if len(dists_end) > 0:
                        cost_matrix[bi, 0] = float(np.mean(dists_end))

                    # --- Check proximity to pid_start segment (active_start frames) ---
                    dists_start = _sample_cross_view_distances(
                        w4d_a, w4d_b, active_start, pid_start, pid_b)
                    if len(dists_start) > 0:
                        cost_matrix[bi, 1] = float(np.mean(dists_start))

                # A confirming B-PID must be close to BOTH segments
                within_radius = (cost_matrix[:, 0] < confirmation_radius) & \
                                (cost_matrix[:, 1] < confirmation_radius)
                valid_indices = np.where(within_radius)[0]

                if len(valid_indices) > 0:
                    # Pick the best-matching B PID (minimise sum of both mean distances)
                    best_bi = valid_indices[np.argmin(cost_matrix[valid_indices, 0] +
                                                      cost_matrix[valid_indices, 1])]
                    confirming_pid_b = pid_b_list[best_bi]
                    confirmed_events.append({
                        'camera_a_idx': cam_a_idx,
                        'camera_b_idx': cam_b_idx,
                        'pid_end': pid_end,
                        'pid_start': pid_start,
                        'confirming_pid_b': confirming_pid_b,
                        'end_frame': cand['end_frame'],
                        'start_frame': cand['start_frame'],
                        'handoff_distance': cand['handoff_distance'],
                    })
                    confirmed = True

    num_confirmed = len(confirmed_events)
    cvtss = num_confirmed / total_candidates if total_candidates > 0 else float('nan')

    return {
        'cvtss': cvtss,
        'num_candidates': total_candidates,
        'num_confirmed': num_confirmed,
        'confirmed_events': confirmed_events,
        'candidate_events_per_cam': candidate_events_per_cam,
    }


def _sample_cross_view_distances(w4d_a, w4d_b, frames_a, pid_a, pid_b, timestamp_tol_ms=200.0):
    """
    Helper for compute_cvtss.
    For each frame in frames_a (belonging to pid_a in camera A), find the nearest
    timestamp in camera B and return the distance to pid_b's position there.
    """
    sorted_keys_b = sorted(w4d_b.keys())
    if not sorted_keys_b:
        return []

    b_timestamps = np.array([
        w4d_b[k].get('global_timestamp', float(k)) for k in sorted_keys_b
    ])

    dists = []
    for frame_idx_a in frames_a:
        frame_a = w4d_a.get(frame_idx_a)
        if frame_a is None:
            continue

        ts_a = frame_a.get('global_timestamp', float(frame_idx_a))

        # Find the nearest-timestamp frame in B
        nearest_bi = int(np.argmin(np.abs(b_timestamps - ts_a)))
        if abs(b_timestamps[nearest_bi] - ts_a) > timestamp_tol_ms:
            continue

        frame_b = w4d_b[sorted_keys_b[nearest_bi]]
        track_ids_b = frame_b.get('track_id', [])
        trans_b = frame_b.get('trans_world')

        if len(track_ids_b) == 0 or trans_b is None:
            continue

        if hasattr(track_ids_b, 'numpy'):
            track_ids_b = track_ids_b.numpy().astype(int)
        else:
            track_ids_b = np.array(track_ids_b, dtype=int)
        if hasattr(trans_b, 'numpy'):
            trans_b = trans_b.numpy()

        # Find pid_b in this frame of camera B
        matches = np.where(track_ids_b == pid_b)[0]
        if len(matches) == 0:
            continue

        # Get pid_a position from camera A at this frame
        track_ids_a = frame_a.get('track_id', [])
        trans_a = frame_a.get('trans_world')
        if len(track_ids_a) == 0 or trans_a is None:
            continue
        if hasattr(track_ids_a, 'numpy'):
            track_ids_a = track_ids_a.numpy().astype(int)
        else:
            track_ids_a = np.array(track_ids_a, dtype=int)
        if hasattr(trans_a, 'numpy'):
            trans_a = trans_a.numpy()

        matches_a = np.where(track_ids_a == pid_a)[0]
        if len(matches_a) == 0:
            continue

        pos_a = trans_a[matches_a[0], :3]
        pos_b = trans_b[matches[0], :3]
        dists.append(float(np.linalg.norm(pos_a - pos_b)))

    return dists


def apply_cvtss_stitching(world4d, confirmed_events_for_this_cam):
    """
    Stitch fragmented PID trajectories confirmed by CVTSS cross-view analysis.

    For each confirmed (pid_end, pid_start) pair, all observations with pid_start
    are relabelled to pid_end, effectively merging the two trajectory segments.
    Transitive chains are resolved (if A→B and B→C are both confirmed, all
    become A).

    Args:
        world4d: Dictionary mapping frame_idx to frame data.
        confirmed_events_for_this_cam: List of confirmed switch event dicts
            (as returned by compute_cvtss['confirmed_events'], filtered for
            this camera).

    Returns:
        world4d with track_ids updated in-place (as numpy int arrays).
    """
    if not confirmed_events_for_this_cam or not world4d:
        return world4d

    # Build a mapping from pid_start -> pid_end
    remap = {}
    for ev in confirmed_events_for_this_cam:
        remap[ev['pid_start']] = ev['pid_end']

    # Resolve transitive chains: follow the chain until the root
    def resolve(pid, visited=None):
        if visited is None:
            visited = set()
        if pid in visited:
            return pid  # cycle guard
        visited.add(pid)
        if pid in remap:
            return resolve(remap[pid], visited)
        return pid

    # Build final flat remap
    all_pids_to_remap = set(remap.keys())
    flat_remap = {pid: resolve(pid) for pid in all_pids_to_remap}

    num_stitched = 0
    for frame_idx in world4d:
        frame = world4d[frame_idx]
        track_ids = frame.get('track_id', [])
        if len(track_ids) == 0:
            continue

        if hasattr(track_ids, 'numpy'):
            track_ids_np = track_ids.numpy().astype(int)
        else:
            track_ids_np = np.array(track_ids, dtype=int)

        changed = False
        new_ids = track_ids_np.copy()
        for i, pid in enumerate(track_ids_np):
            if pid in flat_remap:
                new_ids[i] = flat_remap[pid]
                changed = True
                num_stitched += 1

        if changed:
            frame['track_id'] = new_ids

    if num_stitched > 0:
        print(f"  [CVTSS Stitching] Relabelled {num_stitched} PID observations "
              f"across {len(flat_remap)} trajectories.")

    return world4d


def sweep_integer_frame_offsets(w4d1, w4d2, min_shift=-60, max_shift=60,
                                 step=10, n_frames_subsample=2000, fps=30.0):
    """
    Sweep integer frame offsets N and compute mean PA-MPJPE at each shift.

    For each N, pairs w4d1[k] with w4d2[k + N] on overlapping keys, then
    measures Procrustes-aligned pose error (pose_l2_procrustes) over all
    matched PIDs.  Assumes PIDs have already been aligned via match_pid_ids.

    Args:
        w4d1: Reference world4d dict.
        w4d2: Second world4d dict with PIDs aligned to w4d1.
        min_shift, max_shift: Inclusive range of integer frame shifts to test.
        step: Stride between tested shifts (default 10 frames).
        n_frames_subsample: Max frames to evaluate per shift (random subsample).
        fps: Frames-per-second used to convert the best shift to milliseconds.

    Returns:
        shifts:        np.ndarray of tested N values.
        errors:        np.ndarray of mean PA-MPJPE per shift (NaN where no valid pairs).
        n_valid:       np.ndarray of number of valid matched frames per shift.
        best_shift:    int, the N with minimum mean error.
        best_shift_ms: float, best_shift expressed in milliseconds (= N / fps * 1000).
    """
    keys1 = sorted(w4d1.keys())
    keys2_set = set(w4d2.keys())
    shifts = np.arange(min_shift, max_shift + step, step, dtype=int)
    errors = np.full(len(shifts), np.nan, dtype=float)
    n_valid = np.zeros(len(shifts), dtype=int)

    rng = np.random.default_rng(42)

    for i, N in enumerate(shifts):
        N = int(N)
        common_keys = [k for k in keys1 if (k + N) in keys2_set]
        if len(common_keys) < 5:
            continue

        if len(common_keys) > n_frames_subsample:
            idx = rng.choice(len(common_keys), n_frames_subsample, replace=False)
            sample_keys = [common_keys[j] for j in sorted(idx)]
        else:
            sample_keys = common_keys

        pa_errors = []
        for k in sample_keys:
            f1 = w4d1[k]
            f2 = w4d2[k + N]
            for m in extract_matched_joints_by_pid(f1, f2):
                e = compute_frame_errors(m['joints1'], m['joints2'], m['trans1'], m['trans2'])
                val = e.get('pose_l2_procrustes', np.nan)
                # val = e.get('mpjpe', np.nan) 
                if val is not None and not np.isnan(float(val)):
                    pa_errors.append(float(val))

        if pa_errors:
            errors[i] = float(np.mean(pa_errors))
            n_valid[i] = len(pa_errors)

    valid = ~np.isnan(errors)
    if valid.any():
        best_shift = int(shifts[int(np.argmin(np.where(valid, errors, np.inf)))])
    else:
        best_shift = 0
    best_shift_ms = best_shift / fps * 1000.0

    return shifts, errors, n_valid, best_shift, best_shift_ms

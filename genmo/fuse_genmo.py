import argparse
import copy
import os
import pickle
import re
from pathlib import Path

import numpy as np
import torch
try:
    import joblib
except ImportError:
    joblib = None

try:
    from config import GENMO_RESULTS_ROOT
except ImportError:
    from .config import GENMO_RESULTS_ROOT


def _safe_load(path):
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, "rb") as f:
        return pickle.load(f)


def _safe_dump(obj, path):
    if joblib is not None:
        joblib.dump(obj, path)
        return
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _people_sort_tensor_keys():
    return [
        "pose",
        "pose_world",
        "shape",
        "trans",
        "trans_world",
        "joints",
        "joints_world",
    ]


def _num_people(frame_data):
    track_ids = frame_data.get("track_id")
    if track_ids is None:
        return 0
    return int(track_ids.shape[0]) if hasattr(track_ids, "shape") else len(track_ids)


def _collect_pid_observations(world4d, frames):
    observations = {}
    for frame_idx in frames:
        frame_data = world4d[frame_idx]
        if _num_people(frame_data) == 0:
            continue

        track_ids = frame_data["track_id"].detach().cpu().numpy().astype(int)
        translations = frame_data["trans_world"].detach().cpu().numpy()

        for idx, track_id in enumerate(track_ids):
            observations.setdefault(track_id, {})[frame_idx] = translations[idx]
    return observations


def _get_max_pid(world4d):
    max_pid = -1
    for frame_data in world4d.values():
        if _num_people(frame_data) > 0:
            max_pid = max(max_pid, int(frame_data["track_id"].max().item()))
    return max_pid


def _get_all_pids(world4d):
    pids = set()
    for frame_data in world4d.values():
        if _num_people(frame_data) > 0:
            pids.update(frame_data["track_id"].detach().cpu().numpy().astype(int).tolist())
    return pids


def get_pid_ordering(world4d_full, curr_world4d, threshold=2.0, min_overlap=5):
    overlapping_frames = sorted(set(world4d_full.keys()) & set(curr_world4d.keys()))
    if len(overlapping_frames) < min_overlap:
        return {}

    full_obs = _collect_pid_observations(world4d_full, overlapping_frames)
    curr_obs = _collect_pid_observations(curr_world4d, overlapping_frames)

    candidates = []
    for curr_pid, curr_frames in curr_obs.items():
        for full_pid, full_frames in full_obs.items():
            common_frames = set(curr_frames.keys()) & set(full_frames.keys())
            if len(common_frames) < min_overlap:
                continue

            distances = [
                np.linalg.norm(curr_frames[frame_idx] - full_frames[frame_idx])
                for frame_idx in common_frames
            ]
            candidates.append((curr_pid, full_pid, float(np.mean(distances))))

    candidates.sort(key=lambda item: item[2])

    mapping = {}
    used_full = set()
    for curr_pid, full_pid, distance in candidates:
        if distance > threshold or curr_pid in mapping or full_pid in used_full:
            continue
        mapping[curr_pid] = full_pid
        used_full.add(full_pid)

    return mapping


def _reorder_frame_data(frame_data, remapped_pids):
    reordered = copy.deepcopy(frame_data)
    sort_order = np.argsort(remapped_pids)
    sorted_pids = remapped_pids[sort_order]

    for key in _people_sort_tensor_keys():
        if key in reordered and isinstance(reordered[key], torch.Tensor):
            reordered[key] = reordered[key][sort_order]

    reordered["track_id"] = torch.tensor(sorted_pids, dtype=torch.long)
    return reordered


def _sort_frame_by_pid(frame_data):
    if _num_people(frame_data) == 0:
        return

    sort_order = torch.argsort(frame_data["track_id"])
    for key in _people_sort_tensor_keys():
        if key in frame_data and isinstance(frame_data[key], torch.Tensor):
            frame_data[key] = frame_data[key][sort_order]
    frame_data["track_id"] = frame_data["track_id"][sort_order]


def _append_people(full_frame, curr_frame, indices, new_pids):
    for key in _people_sort_tensor_keys():
        if key in full_frame and key in curr_frame:
            full_frame[key] = torch.cat([full_frame[key], curr_frame[key][indices]], dim=0)

    full_frame["track_id"] = torch.cat(
        [full_frame["track_id"], torch.tensor(new_pids, dtype=torch.long)]
    )
    _sort_frame_by_pid(full_frame)


def fuse_worlds(world4d_full, curr_world4d):
    pid_mapping = get_pid_ordering(world4d_full, curr_world4d)
    next_pid = _get_max_pid(world4d_full) + 1

    for curr_pid in _get_all_pids(curr_world4d):
        if curr_pid not in pid_mapping:
            pid_mapping[curr_pid] = next_pid
            next_pid += 1

    overlap_frames = set(world4d_full.keys()) & set(curr_world4d.keys())

    for frame_idx, curr_data in curr_world4d.items():
        if _num_people(curr_data) == 0:
            if frame_idx not in world4d_full:
                world4d_full[frame_idx] = copy.deepcopy(curr_data)
            continue

        curr_pids = curr_data["track_id"].detach().cpu().numpy().astype(int)
        remapped_pids = np.array([pid_mapping[pid] for pid in curr_pids], dtype=int)

        if frame_idx in overlap_frames and frame_idx in world4d_full:
            full_data = world4d_full[frame_idx]
            if _num_people(full_data) == 0:
                world4d_full[frame_idx] = _reorder_frame_data(curr_data, remapped_pids)
            else:
                existing_pids = set(full_data["track_id"].detach().cpu().numpy().astype(int).tolist())
                new_indices = [idx for idx, pid in enumerate(remapped_pids) if pid not in existing_pids]
                if new_indices:
                    _append_people(full_data, curr_data, new_indices, [remapped_pids[idx] for idx in new_indices])
        else:
            world4d_full[frame_idx] = _reorder_frame_data(curr_data, remapped_pids)

    return world4d_full


def _build_intrinsics(focal, center):
    cx, cy = float(center[0]), float(center[1])
    f = float(focal)
    return np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _select_row(value, idx):
    arr = _to_numpy(value)
    if arr is None:
        return None

    arr = np.asarray(arr)
    if arr.ndim == 0:
        return arr
    if arr.ndim == 1:
        return arr
    if idx >= arr.shape[0]:
        idx = arr.shape[0] - 1
    return arr[idx]


def rotmat_to_aa(rotmat):
    rotmat = torch.as_tensor(rotmat, dtype=torch.float32)
    try:
        from pytorch3d.transforms import matrix_to_axis_angle

        return matrix_to_axis_angle(rotmat)
    except ImportError:
        pass

    from scipy.spatial.transform import Rotation

    shape = rotmat.shape[:-2]
    rot_np = rotmat.detach().cpu().numpy().reshape(-1, 3, 3)
    aa_np = Rotation.from_matrix(rot_np).as_rotvec()
    return torch.tensor(aa_np, dtype=rotmat.dtype, device=rotmat.device).reshape(*shape, 3)


def _pose55_from_cam(person, in_idx):
    smplx_cam = person.get("smplx_cam", {})

    pose_row = _select_row(smplx_cam.get("pose"), in_idx)
    if pose_row is not None:
        pose_row = np.asarray(pose_row, dtype=np.float32).reshape(-1)
        if pose_row.size >= 55 * 3:
            return pose_row[: 55 * 3].reshape(55, 3)
        if pose_row.size >= 25 * 3:
            pose25 = pose_row[: 25 * 3].reshape(25, 3)
            pose55 = np.zeros((55, 3), dtype=np.float32)
            pose55[:25] = pose25
            return pose55

    rotmat_row = _select_row(smplx_cam.get("rotmat"), in_idx)
    if rotmat_row is not None:
        rotmat_row = np.asarray(rotmat_row, dtype=np.float32)
        if rotmat_row.ndim == 3 and rotmat_row.shape[0] >= 55:
            aa = rotmat_to_aa(torch.from_numpy(rotmat_row[:55])).cpu().numpy()
            return aa.astype(np.float32)

    return None


def _pose55_from_world(person, in_idx):
    smplx_world = person.get("smplx_world", {})
    pose_row = _select_row(smplx_world.get("pose"), in_idx)
    if pose_row is None:
        return None
    pose_row = np.asarray(pose_row, dtype=np.float32).reshape(-1)
    if pose_row.size < 55 * 3:
        pose55 = np.zeros((55 * 3,), dtype=np.float32)
        pose55[: pose_row.size] = pose_row
        pose_row = pose55
    return pose_row[: 55 * 3].reshape(55, 3)


def _camera_pose_for_frame(results, local_idx):
    camera_world = results.get("camera_world", {})
    rwc = _to_numpy(camera_world.get("Rwc"))
    twc = _to_numpy(camera_world.get("Twc"))
    rcw = _to_numpy(camera_world.get("Rcw"))
    tcw = _to_numpy(camera_world.get("Tcw"))

    if rcw is not None and tcw is not None and len(rcw) > 0:
        i = min(local_idx, len(rcw) - 1)
        r = np.asarray(rcw[i], dtype=np.float32)
        t = np.asarray(tcw[i], dtype=np.float32).reshape(3)
    elif rwc is not None and twc is not None and len(rwc) > 0:
        i = min(local_idx, len(rwc) - 1)
        r_wc = np.asarray(rwc[i], dtype=np.float32)
        t_wc = np.asarray(twc[i], dtype=np.float32).reshape(3)
        r = r_wc.T
        t = -(r @ t_wc)
    else:
        r = np.eye(3, dtype=np.float32)
        t = np.zeros((3,), dtype=np.float32)

    camera = np.eye(4, dtype=np.float32)
    camera[:3, :3] = r
    camera[:3, 3] = t
    return camera


def _chunk_length(results):
    start = int(results.get("start_frame", 0))
    end = int(results.get("end_frame", start - 1))
    if end >= start:
        return end - start + 1

    camera_world = results.get("camera_world", {})
    for key in ["Rwc", "Twc", "Rcw", "Tcw"]:
        arr = _to_numpy(camera_world.get(key))
        if arr is not None and np.asarray(arr).ndim >= 1:
            return int(len(arr))

    camera = results.get("camera", {})
    arr = _to_numpy(camera.get("pred_cam_R"))
    if arr is not None and np.asarray(arr).ndim >= 1:
        return int(len(arr))

    return 0


def results_to_world4d(results):
    start_frame = int(results.get("start_frame", 0))
    chunk_len = _chunk_length(results)

    camera = results.get("camera", {})
    focal = float(np.asarray(camera.get("img_focal", 1.0)).reshape(()))
    center = np.asarray(camera.get("img_center", [0.0, 0.0]), dtype=np.float32).reshape(-1)
    if center.size < 2:
        center = np.array([center[0] if center.size else 0.0, 0.0], dtype=np.float32)
    intrinsics = _build_intrinsics(focal, center[:2])

    people = results.get("people", {})

    person_index = []
    for pid_key, person in people.items():
        frames = np.asarray(person.get("frames", []), dtype=np.int64).reshape(-1)
        frame_to_idx = {int(f): idx for idx, f in enumerate(frames)}
        try:
            track_id = int(person.get("track_id", pid_key))
        except Exception:
            track_id = int(pid_key)
        person_index.append((track_id, person, frame_to_idx))

    world4d = {}

    for local_idx in range(chunk_len):
        global_idx = start_frame + local_idx

        pose_list = []
        pose_world_list = []
        shape_list = []
        trans_list = []
        trans_world_list = []
        track_ids = []

        for track_id, person, frame_to_idx in person_index:
            if local_idx not in frame_to_idx:
                continue
            in_idx = frame_to_idx[local_idx]

            pose55_world = _pose55_from_world(person, in_idx)
            pose55_cam = _pose55_from_cam(person, in_idx)
            if pose55_world is None and pose55_cam is None:
                continue
            if pose55_world is None:
                pose55_world = pose55_cam.copy()
            if pose55_cam is None:
                pose55_cam = pose55_world.copy()

            smplx_world = person.get("smplx_world", {})
            smplx_cam = person.get("smplx_cam", {})

            shape_row = _select_row(smplx_world.get("shape"), in_idx)
            if shape_row is None:
                shape_row = _select_row(smplx_cam.get("shape"), in_idx)
            if shape_row is None:
                shape_row = _select_row(person.get("smplx_betas"), in_idx)
            if shape_row is None:
                shape_row = np.zeros((10,), dtype=np.float32)
            shape_row = np.asarray(shape_row, dtype=np.float32).reshape(-1)
            if shape_row.size < 10:
                padded = np.zeros((10,), dtype=np.float32)
                padded[: shape_row.size] = shape_row
                shape_row = padded
            shape_row = shape_row[:10]

            trans_world_row = _select_row(smplx_world.get("trans"), in_idx)
            trans_cam_row = _select_row(smplx_cam.get("trans"), in_idx)
            if trans_cam_row is None:
                trans_cam_row = _select_row(person.get("smplx_transl"), in_idx)

            if trans_world_row is None and trans_cam_row is not None:
                trans_world_row = trans_cam_row
            if trans_cam_row is None and trans_world_row is not None:
                trans_cam_row = trans_world_row

            if trans_world_row is None:
                trans_world_row = np.zeros((3,), dtype=np.float32)
            if trans_cam_row is None:
                trans_cam_row = np.zeros((3,), dtype=np.float32)

            trans_world_row = np.asarray(trans_world_row, dtype=np.float32).reshape(-1)[:3]
            trans_cam_row = np.asarray(trans_cam_row, dtype=np.float32).reshape(-1)[:3]

            pose_list.append(pose55_cam.astype(np.float32))
            pose_world_list.append(pose55_world.astype(np.float32))
            shape_list.append(shape_row.astype(np.float32))
            trans_list.append(trans_cam_row.astype(np.float32))
            trans_world_list.append(trans_world_row.astype(np.float32))
            track_ids.append(int(track_id))

        frame_entry = {
            "track_id": torch.empty((0,), dtype=torch.long),
            "camera": _camera_pose_for_frame(results, local_idx),
            "K": intrinsics.copy(),
            "K_calib": intrinsics.copy(),
            "og_rgb_frame": int(global_idx),
            "chunk_start": int(start_frame),
        }

        if track_ids:
            order = np.argsort(track_ids)
            frame_entry.update(
                {
                    "pose": torch.tensor(np.stack(pose_list, axis=0)[order], dtype=torch.float32),
                    "pose_world": torch.tensor(np.stack(pose_world_list, axis=0)[order], dtype=torch.float32),
                    "shape": torch.tensor(np.stack(shape_list, axis=0)[order], dtype=torch.float32),
                    "trans": torch.tensor(np.stack(trans_list, axis=0)[order], dtype=torch.float32),
                    "trans_world": torch.tensor(np.stack(trans_world_list, axis=0)[order], dtype=torch.float32),
                    "track_id": torch.tensor(np.asarray(track_ids, dtype=np.int64)[order], dtype=torch.long),
                }
            )

        world4d[int(global_idx)] = frame_entry

    return world4d


def _parse_results_files(results_dir):
    pattern = re.compile(r"results_(\d+)_(\d+)\.pkl$")
    items = []
    for entry in os.listdir(results_dir):
        match = pattern.match(entry)
        if not match:
            continue
        items.append((int(match.group(1)), int(match.group(2)), os.path.join(results_dir, entry)))

    items.sort(key=lambda x: x[0])
    return items


def _parse_legacy_world_chunks(results_dir):
    pattern = re.compile(r"chunk_?(\d+)\.pkl$")
    items = []
    for entry in os.listdir(results_dir):
        match = pattern.match(entry)
        if not match:
            continue
        items.append((int(match.group(1)), os.path.join(results_dir, entry)))

    items.sort(key=lambda x: x[0])
    return items


def fuse_all_chunks(results_dir, output_path):
    legacy_chunks = _parse_legacy_world_chunks(results_dir)
    result_chunks = _parse_results_files(results_dir)

    if not legacy_chunks and not result_chunks:
        raise FileNotFoundError(
            f"No chunk files found in {results_dir}. Expected either chunk*.pkl or results_START_END.pkl"
        )

    world4d_full = None

    if legacy_chunks:
        print(f"Found {len(legacy_chunks)} legacy chunk world4d files.")
        for idx, (_, chunk_path) in enumerate(legacy_chunks):
            curr_world = _safe_load(chunk_path)
            if idx == 0:
                world4d_full = copy.deepcopy(curr_world)
            else:
                world4d_full = fuse_worlds(world4d_full, curr_world)
    else:
        print(f"Found {len(result_chunks)} PromptHMR-format result chunks.")
        for idx, (start, end, chunk_path) in enumerate(result_chunks):
            results = _safe_load(chunk_path)
            curr_world = results_to_world4d(results)
            print(f"  Converting and fusing: {os.path.basename(chunk_path)} ({start}-{end})")

            if idx == 0:
                world4d_full = copy.deepcopy(curr_world)
            else:
                world4d_full = fuse_worlds(world4d_full, curr_world)

    _safe_dump(world4d_full, output_path)
    print(f"\nFinal fused frame count: {len(world4d_full)}")
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_positional", nargs="?")
    parser.add_argument("--video", default=None)
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--output", default="world4d_fused.pkl")
    args = parser.parse_args()

    video_name = args.video or args.video_positional

    if args.results_dir:
        results_dir = os.path.abspath(os.path.expanduser(args.results_dir))
    else:
        if not video_name:
            parser.error("Provide --video <video_name> (or positional video name) when --results_dir is not set.")
        results_dir = os.path.join(str(GENMO_RESULTS_ROOT), video_name)

    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    output_path = args.output
    if not os.path.isabs(output_path):
        output_path = os.path.join(results_dir, output_path)

    fuse_all_chunks(results_dir, output_path)


if __name__ == "__main__":
    main()

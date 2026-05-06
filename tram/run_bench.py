import argparse
import contextlib
import copy
import glob
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import torch

try:
    from config import TRAM_RESULTS_ROOT, TRAM_ROOT, VIDEO_STORAGE
except ImportError:
    from .config import TRAM_RESULTS_ROOT, TRAM_ROOT, VIDEO_STORAGE


DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 250
PROMPTHMR_CONTACT_JOINT_IDS = [7, 10, 8, 11, 20, 21]
IDENTITY_4X4 = np.eye(4, dtype=np.float32)


if str(TRAM_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAM_ROOT))
deva_root = str(TRAM_ROOT / "thirdparty" / "Tracking-Anything-with-DEVA")
if deva_root not in sys.path:
    sys.path.insert(0, deva_root)


def _load_smpl_class():
    smpl_path = TRAM_ROOT / "lib" / "models" / "smpl.py"
    spec = importlib.util.spec_from_file_location("tram_smpl_module", smpl_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SMPL


SMPL = _load_smpl_class()


@contextlib.contextmanager
def pushd(path):
    prev_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)


def load_smpl_model(device):
    with pushd(str(TRAM_ROOT)):
        return SMPL().to(device).eval()


def get_module_device(module):
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(module.buffers(), None)
    if buffer is not None:
        return buffer.device
    return torch.device("cpu")


def build_tram_env():
    env = os.environ.copy()
    repo_root = str(TRAM_ROOT)
    deva_root = str(TRAM_ROOT / "thirdparty" / "Tracking-Anything-with-DEVA")
    current_pythonpath = env.get("PYTHONPATH")
    extra_paths = [repo_root, deva_root]
    if current_pythonpath:
        extra_paths.append(current_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    return env


def find_dynamic_path(root_dir, search_pattern):
    matches = sorted(glob.glob(os.path.join(str(root_dir), "**", search_pattern), recursive=True))
    return matches[0] if matches else None


def get_video_info(video_path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,avg_frame_rate",
        "-of",
        "csv=p=0",
        video_path,
    ]
    output = subprocess.check_output(cmd).decode().strip().split(",")
    fps_val = output[0]
    fps = eval(fps_val) if "/" in fps_val else float(fps_val)
    try:
        total_frames = int(output[1])
    except Exception:
        count_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            video_path,
        ]
        total_frames = int(subprocess.check_output(count_cmd).decode().strip())
    return total_frames, fps


def resolve_source(video_name, raw_path=None):
    if raw_path:
        candidate = Path(raw_path).expanduser().resolve()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Raw video path does not exist: {candidate}")

    for ext in (".mp4", ".MOV", ".mov"):
        match = find_dynamic_path(VIDEO_STORAGE, f"{video_name}{ext}")
        if match:
            return match
    return None


def create_chunk_video(input_path, chunk_dir, chunk_name, start_frame, end_frame, fps):
    os.makedirs(chunk_dir, exist_ok=True)
    output_file = os.path.join(chunk_dir, f"{chunk_name}.mp4")
    if os.path.isfile(output_file):
        return output_file

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(start_frame / fps),
                "-i",
                input_path,
                "-t",
                str((end_frame - start_frame) / fps),
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                output_file,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg failed while creating {output_file} from {input_path}\n{exc.stderr}"
        ) from exc

    return output_file


def _clear_video_outputs(video_results_dir):
    if not os.path.isdir(video_results_dir):
        return

    for entry in os.listdir(video_results_dir):
        path = os.path.join(video_results_dir, entry)
        if os.path.isdir(path) and entry.startswith("chunk_"):
            shutil.rmtree(path)
            continue
        if entry.startswith("chunk_") and entry.endswith(".pkl"):
            os.remove(path)
            continue
        if entry.startswith("results_") and entry.endswith(".pkl"):
            os.remove(path)


def _run_checked(cmd, cwd, env, stage):
    cmd_str = shlex.join([str(part) for part in cmd])
    start = time.time()
    print(f"[run_bench] START {stage}: {cmd_str}", file=sys.stderr, flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    elapsed = time.time() - start
    if result.returncode != 0:
        raise RuntimeError(
            f"{stage} failed with exit code {result.returncode} after {elapsed:.1f}s "
            f"in {cwd}: {cmd_str}"
        )
    print(f"[run_bench] DONE  {stage}: {elapsed:.1f}s", file=sys.stderr, flush=True)


def get_global_start_time_ms(video_name):
    parts = video_name.split("_")
    start_hour, start_minute = int(parts[3]), int(parts[4])
    start_second = 0 if "overhead" in video_name else int(parts[5])
    start_millisecond = 0 if "overhead" in video_name else int(parts[6])
    return (
        start_hour * 3600 * 1000
        + start_minute * 60 * 1000
        + start_second * 1000
        + start_millisecond
    )


def build_intrinsics_matrix(camera_data):
    focal = camera_data.get("img_focal")
    center = camera_data.get("img_center")

    if focal is None:
        fx = fy = 1.0
    elif np.isscalar(focal):
        fx = fy = float(focal)
    else:
        focal_arr = np.asarray(focal, dtype=np.float32).reshape(-1)
        fx = float(focal_arr[0])
        fy = float(focal_arr[1] if len(focal_arr) > 1 else focal_arr[0])

    if center is None:
        cx = cy = 0.0
    else:
        center_arr = np.asarray(center, dtype=np.float32).reshape(-1)
        cx = float(center_arr[0])
        cy = float(center_arr[1] if len(center_arr) > 1 else 0.0)

    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def build_camera_matrix(rotation, translation):
    camera = np.eye(4, dtype=np.float32)
    camera[:3, :3] = np.asarray(rotation, dtype=np.float32)
    camera[:3, 3] = np.asarray(translation, dtype=np.float32).reshape(3)
    return camera


def rotmat_to_aa(rotmat):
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


def pad_pose_to_55(pose_24):
    n_people = pose_24.shape[0]
    padded = torch.zeros((n_people, 55, 3), dtype=pose_24.dtype, device=pose_24.device)
    padded[:, : pose_24.shape[1]] = pose_24
    return padded


def pad_rotmat_to_55(rotmat_24):
    n_frames = rotmat_24.shape[0]
    padded = np.tile(np.eye(3, dtype=np.float32), (n_frames, 55, 1, 1))
    padded[:, : rotmat_24.shape[1]] = rotmat_24
    return padded


def nearest_fill(values, valid_mask):
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        raise ValueError("Cannot fill values without any valid entries")
    all_idx = np.arange(len(valid_mask))
    nearest_positions = np.abs(all_idx[:, None] - valid_idx[None, :]).argmin(axis=1)
    nearest_idx = valid_idx[nearest_positions]
    return values[nearest_idx]


def transform_smpl_root(root_orient, transl, R, t, smpl_t_pose_pelvis):
    pelvis = smpl_t_pose_pelvis[None, :, None]
    transl = transl.unsqueeze(-1).float()
    t = t.unsqueeze(-1).float()
    transl = R @ (pelvis + transl) + t - pelvis
    root_orient = R @ root_orient
    return root_orient, transl.squeeze(-1)


def build_camera_world_dict(camera_data, chunk_frame_count, world_translations):
    pred_cam_R = np.asarray(camera_data["pred_cam_R"], dtype=np.float32)[:chunk_frame_count]
    pred_cam_T = np.asarray(camera_data["pred_cam_T"], dtype=np.float32)[:chunk_frame_count]
    Rwc = np.asarray(camera_data["world_cam_R"], dtype=np.float32)[:chunk_frame_count]
    Twc = np.asarray(camera_data["world_cam_T"], dtype=np.float32)[:chunk_frame_count]
    Rcw = np.transpose(Rwc, (0, 2, 1))
    Tcw = -(Rcw @ Twc[..., None])[..., 0]

    focal = float(np.asarray(camera_data["img_focal"]).reshape(()))
    img_center = np.asarray(camera_data["img_center"], dtype=np.float32).reshape(2)

    location_groups = [Tcw]
    if world_translations:
        location_groups.extend(world_translations)
    locations = np.concatenate(location_groups, axis=0)
    if len(locations) == 0:
        viz_scale = 1.0
        viz_center = [0.0, 0.0, 0.0]
    else:
        x_vals = locations[:, 0]
        z_vals = locations[:, 2]
        viz_scale = float(max(x_vals.max() - x_vals.min(), z_vals.max() - z_vals.min(), 1.0))
        viz_center = [float((x_vals.max() + x_vals.min()) / 2.0), 0.0, float((z_vals.max() + z_vals.min()) / 2.0)]

    return {
        "pred_cam_R": Rwc,
        "pred_cam_T": Twc,
        "Rwc": Rwc,
        "Twc": Twc,
        "Rcw": Rcw,
        "Tcw": Tcw,
        "img_focal": focal,
        "img_center": img_center,
        "viz_scale": viz_scale,
        "viz_center": viz_center,
    }


def build_spec_calib(camera_data):
    focal = float(np.asarray(camera_data.get("spec_focal", camera_data["img_focal"])).reshape(()))
    spec_entry = {"pitch": 0.0, "roll": 0.0, "focal_length": focal}
    spec_calib = {idx: dict(spec_entry) for idx in range(32)}
    spec_calib["first_frame"] = dict(spec_entry)
    spec_calib["avg_focal_length"] = focal
    spec_calib["min_focal_length"] = focal
    spec_calib["max_focal_length"] = focal
    spec_calib["std_focal_length"] = 0.0
    spec_calib["median_focal_length"] = focal
    return spec_calib


def build_chunk_results(
    chunk_dir,
    frame_offset,
    chunk_frame_count,
    video_name,
    num_people,
    smpl_model,
):
    camera_path = os.path.join(chunk_dir, "camera.npy")
    tracks_path = os.path.join(chunk_dir, "tracks.npy")
    hps_dir = os.path.join(chunk_dir, "hps")

    if not os.path.isfile(camera_path):
        raise FileNotFoundError(f"Missing camera.npy in {chunk_dir}")
    if not os.path.isfile(tracks_path):
        raise FileNotFoundError(f"Missing tracks.npy in {chunk_dir}")

    camera_data = np.load(camera_path, allow_pickle=True).item()
    tracks_data = np.load(tracks_path, allow_pickle=True).item()

    pred_cam_R = np.asarray(camera_data["pred_cam_R"], dtype=np.float32)[:chunk_frame_count]
    pred_cam_T = np.asarray(camera_data["pred_cam_T"], dtype=np.float32)[:chunk_frame_count]
    world_cam_R = np.asarray(camera_data["world_cam_R"], dtype=np.float32)[:chunk_frame_count]
    world_cam_T = np.asarray(camera_data["world_cam_T"], dtype=np.float32)[:chunk_frame_count]
    focal = float(np.asarray(camera_data["img_focal"]).reshape(()))
    img_center = np.asarray(camera_data["img_center"], dtype=np.float32).reshape(2)

    ranked_track_ids = sorted(
        tracks_data.keys(),
        key=lambda track_id: len(tracks_data[track_id]),
        reverse=True,
    )[:num_people]

    people = {}
    world_translations = []
    device = get_module_device(smpl_model)

    for hps_rank, track_id in enumerate(ranked_track_ids):
        hps_path = os.path.join(hps_dir, f"hps_track_{hps_rank}.npy")
        if not os.path.isfile(hps_path):
            continue

        hps_data = np.load(hps_path, allow_pickle=True).item()
        track_entries = [
            entry
            for entry in tracks_data[track_id]
            if 0 <= int(entry["frame"]) < chunk_frame_count
        ]
        if not track_entries:
            continue

        frames = np.asarray([int(entry["frame"]) for entry in track_entries], dtype=np.int64)
        seq_len = len(frames)
        track_by_frame = {int(entry["frame"]): entry for entry in track_entries}

        hps_frames = np.asarray(hps_data["frame"], dtype=np.int64).reshape(-1)
        if hps_frames.size == 0:
            continue
        hps_by_frame = {int(frame): idx for idx, frame in enumerate(hps_frames)}

        rotmat_cam_24_raw = np.asarray(hps_data["pred_rotmat"], dtype=np.float32)
        shape_raw = np.asarray(hps_data["pred_shape"], dtype=np.float32).reshape(len(hps_frames), -1)[:, :10]
        trans_cam_raw = np.asarray(hps_data["pred_trans"], dtype=np.float32).reshape(len(hps_frames), 3)

        rotmat_cam_24 = np.tile(np.eye(3, dtype=np.float32), (seq_len, 24, 1, 1))
        shape = np.zeros((seq_len, 10), dtype=np.float32)
        trans_cam = np.zeros((seq_len, 3), dtype=np.float32)
        valid_hps = np.zeros(seq_len, dtype=bool)

        for seq_idx, frame_idx in enumerate(frames):
            if int(frame_idx) not in hps_by_frame:
                continue
            hps_idx = hps_by_frame[int(frame_idx)]
            rotmat_cam_24[seq_idx] = rotmat_cam_24_raw[hps_idx]
            shape[seq_idx] = shape_raw[hps_idx]
            trans_cam[seq_idx] = trans_cam_raw[hps_idx]
            valid_hps[seq_idx] = True

        if not valid_hps.any():
            continue

        rotmat_cam_24 = nearest_fill(rotmat_cam_24, valid_hps).astype(np.float32)
        shape = nearest_fill(shape, valid_hps).astype(np.float32)
        trans_cam = nearest_fill(trans_cam, valid_hps).astype(np.float32)

        mean_shape = shape[valid_hps].mean(axis=0, keepdims=True).astype(np.float32)
        shape_world = np.repeat(mean_shape, seq_len, axis=0)

        rotmat_cam_55 = pad_rotmat_to_55(rotmat_cam_24)
        pose_cam_aa_55 = (
            rotmat_to_aa(torch.from_numpy(rotmat_cam_55))
            .cpu()
            .numpy()
            .reshape(seq_len, 55 * 3)
            .astype(np.float32)
        )
        pose_cam_25 = np.concatenate(
            [pose_cam_aa_55[:, :24 * 3], np.zeros((seq_len, 3), dtype=np.float32)],
            axis=1,
        )

        cam_r = torch.tensor(world_cam_R[frames], dtype=torch.float32, device=device)
        cam_t = torch.tensor(world_cam_T[frames], dtype=torch.float32, device=device)
        root_orient_cam = torch.tensor(rotmat_cam_24[:, 0], dtype=torch.float32, device=device)
        trans_cam_t = torch.tensor(trans_cam, dtype=torch.float32, device=device)
        mean_shape_t = torch.tensor(mean_shape, dtype=torch.float32, device=device)

        with torch.no_grad():
            smpl_t_pose_pelvis = smpl_model(
                global_orient=torch.zeros((1, 3), dtype=torch.float32, device=device),
                body_pose=torch.zeros((1, 69), dtype=torch.float32, device=device),
                betas=mean_shape_t,
                default_smpl=True,
            ).joints[0, 0]

        root_orient_world, trans_world_t = transform_smpl_root(
            root_orient_cam,
            trans_cam_t,
            cam_r,
            cam_t,
            smpl_t_pose_pelvis,
        )
        rotmat_world_55 = rotmat_cam_55.copy()
        rotmat_world_55[:, 0] = root_orient_world.detach().cpu().numpy().astype(np.float32)
        trans_world = trans_world_t.detach().cpu().numpy().astype(np.float32)
        pose_world_aa_55 = (
            rotmat_to_aa(torch.from_numpy(rotmat_world_55))
            .cpu()
            .numpy()
            .reshape(seq_len, 55 * 3)
            .astype(np.float32)
        )

        bboxes = np.zeros((seq_len, 4), dtype=np.float32)
        detected = np.zeros(seq_len, dtype=bool)
        for seq_idx, frame_idx in enumerate(frames):
            track_entry = track_by_frame[int(frame_idx)]
            det_box = np.asarray(track_entry["det_box"], dtype=np.float32).reshape(-1, 5)
            if det_box.size:
                bboxes[seq_idx] = det_box[0, :4]
            detected[seq_idx] = bool(track_entry["det"])

        world_translations.append(trans_world)

        people[int(track_id)] = {
            "track_id": int(track_id),
            "bbox_format": "x1y1x2y2",
            "frames": frames,
            "bboxes": bboxes,
            "detected": detected,
            "smplx_pose": rotmat_cam_24[:, :22].astype(np.float32),
            "smplx_transl": trans_cam.astype(np.float32),
            "smplx_betas": shape.astype(np.float32),
            "smplx_cam": {
                "rotmat": rotmat_cam_55.astype(np.float32),
                "pose": pose_cam_25.astype(np.float32),
                "shape": shape.astype(np.float32),
                "trans": trans_cam.astype(np.float32),
                "contact": np.zeros((len(frames), 6), dtype=bool),
                "static_conf_logits": np.zeros((len(frames), 6), dtype=np.float32),
            },
            "smplx_world": {
                "pose": pose_world_aa_55.astype(np.float32),
                "shape": shape_world.astype(np.float32),
                "trans": trans_world.astype(np.float32),
            },
        }

    return {
        "camera": {
            "pred_cam_R": pred_cam_R,
            "pred_cam_T": pred_cam_T,
            "img_focal": focal,
            "img_center": img_center,
        },
        "people": people,
        "timings": {},
        "has_tracks": bool(tracks_data),
        "has_hps_cam": bool(people),
        "has_hps_world": bool(people),
        "has_slam": True,
        "has_hands": False,
        "has_2d_kpts": False,
        "has_post_opt": False,
        "spec_calib": build_spec_calib(camera_data),
        "contact_joint_ids": PROMPTHMR_CONTACT_JOINT_IDS,
        "camera_world": build_camera_world_dict(camera_data, chunk_frame_count, world_translations),
        "start_frame": frame_offset,
        "end_frame": frame_offset + chunk_frame_count - 1,
    }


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


def _empty_track_ids():
    return torch.empty((0,), dtype=torch.long)


def _num_people(frame_data):
    track_ids = frame_data.get("track_id")
    if track_ids is None:
        return 0
    return int(track_ids.shape[0]) if hasattr(track_ids, "shape") else len(track_ids)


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


def _append_people(full_frame, curr_frame, indices, new_pids):
    for key in _people_sort_tensor_keys():
        if key in full_frame and key in curr_frame:
            full_frame[key] = torch.cat([full_frame[key], curr_frame[key][indices]], dim=0)

    full_frame["track_id"] = torch.cat(
        [full_frame["track_id"], torch.tensor(new_pids, dtype=torch.long)]
    )
    _sort_frame_by_pid(full_frame)


def _sort_frame_by_pid(frame_data):
    if _num_people(frame_data) == 0:
        return

    sort_order = torch.argsort(frame_data["track_id"])
    for key in _people_sort_tensor_keys():
        if key in frame_data and isinstance(frame_data[key], torch.Tensor):
            frame_data[key] = frame_data[key][sort_order]
    frame_data["track_id"] = frame_data["track_id"][sort_order]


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


def run_tram_chunk(chunk_dir, chunk_video, num_people):
    tram_env = build_tram_env()
    video_basename = os.path.basename(chunk_video).replace(".mp4", "")
    tram_temp_results = os.path.join(TRAM_ROOT, "results", video_basename)

    if os.path.isdir(tram_temp_results):
        shutil.rmtree(tram_temp_results)

    _run_checked(
        [
            sys.executable,
            str(Path(__file__).with_name("estimate_camera_safe.py")),
            "--video",
            chunk_video,
            "--static_camera",
        ],
        cwd=str(TRAM_ROOT),
        env=tram_env,
        stage="estimate_camera_safe",
    )
    _run_checked(
        [
            sys.executable,
            "scripts/estimate_humans.py",
            "--video",
            chunk_video,
            "--max_humans",
            str(num_people),
        ],
        cwd=str(TRAM_ROOT),
        env=tram_env,
        stage="estimate_humans",
    )

    if not os.path.isdir(tram_temp_results):
        raise RuntimeError(f"TRAM temporary output not found: {tram_temp_results}")

    for item in os.listdir(tram_temp_results):
        src = os.path.join(tram_temp_results, item)
        dst = os.path.join(chunk_dir, item)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    shutil.rmtree(tram_temp_results)


def build_chunk_world4d(
    chunk_dir,
    timestamp_path,
    frame_offset,
    chunk_frame_count,
    video_name,
    og_video_path,
    num_people,
    smpl_model,
):
    camera_path = os.path.join(chunk_dir, "camera.npy")
    hps_dir = os.path.join(chunk_dir, "hps")

    if not os.path.isfile(camera_path):
        raise FileNotFoundError(f"Missing camera.npy in {chunk_dir}")
    if not os.path.isdir(hps_dir):
        raise FileNotFoundError(f"Missing hps/ directory in {chunk_dir}")

    camera_data = np.load(camera_path, allow_pickle=True).item()
    world_cam_R_all = torch.tensor(np.array(camera_data["world_cam_R"], dtype=np.float32))
    world_cam_T_all = torch.tensor(np.array(camera_data["world_cam_T"], dtype=np.float32))
    intrinsics = build_intrinsics_matrix(camera_data)
    t_cam = world_cam_R_all.shape[0]

    hps_files = sorted(glob.glob(os.path.join(hps_dir, "hps_track_*.npy")))
    if not hps_files:
        raise FileNotFoundError(f"No hps_track_*.npy files found in {hps_dir}")

    tracks = []
    for hps_path in hps_files:
        hps_data = np.load(hps_path, allow_pickle=True).item()
        tracks.append((len(hps_data["frame"]), hps_path, hps_data))
    tracks.sort(key=lambda item: item[0], reverse=True)
    tracks = tracks[:num_people]

    detections_by_frame = {}
    for _, hps_path, hps_data in tracks:
        track_id = int(Path(hps_path).stem.split("_")[-1])
        frame_ids = np.array(hps_data["frame"], dtype=int).reshape(-1)
        pred_rotmat = torch.tensor(np.array(hps_data["pred_rotmat"], dtype=np.float32))
        pred_shape = torch.tensor(np.array(hps_data["pred_shape"], dtype=np.float32))
        pred_trans = torch.tensor(np.array(hps_data["pred_trans"], dtype=np.float32)).reshape(len(frame_ids), 3)

        for idx, local_frame_idx in enumerate(frame_ids):
            if local_frame_idx < 0 or local_frame_idx >= chunk_frame_count:
                continue

            frame_key = int(local_frame_idx)
            safe_idx = min(frame_key, t_cam - 1)
            slam_rotation = world_cam_R_all[safe_idx]
            slam_translation = world_cam_T_all[safe_idx]
            rotmat_cam = pred_rotmat[idx]
            rotmat_world = rotmat_cam.clone()
            rotmat_world[0] = slam_rotation @ rotmat_cam[0]
            trans_world = slam_rotation @ pred_trans[idx] + slam_translation

            detections_by_frame.setdefault(frame_key, []).append(
                {
                    "track_id": track_id,
                    "rotmat_cam": rotmat_cam,
                    "rotmat_world": rotmat_world,
                    "shape": pred_shape[idx],
                    "trans_world": trans_world,
                }
            )

    global_start_ms = get_global_start_time_ms(video_name)
    full_timestamps_ms = np.load(timestamp_path, allow_pickle=True).astype(np.float64)
    identity_torch = torch.eye(4, dtype=torch.float32)
    world4d = {}

    for local_idx in range(chunk_frame_count):
        global_idx = frame_offset + local_idx
        if global_idx >= len(full_timestamps_ms):
            break

        safe_idx = min(local_idx, t_cam - 1)
        camera_matrix = build_camera_matrix(
            world_cam_R_all[safe_idx].cpu().numpy(),
            world_cam_T_all[safe_idx].cpu().numpy(),
        )
        current_ts_ms = float(full_timestamps_ms[global_idx])

        entry = {
            "track_id": _empty_track_ids(),
            "camera": camera_matrix,
            "K": intrinsics.copy(),
            "K_calib": intrinsics.copy(),
            "relative_timestamp": current_ts_ms,
            "global_timestamp": global_start_ms + current_ts_ms,
            "global_time_start": global_start_ms,
            "og_rgb_frame": global_idx,
            "og_video_path": og_video_path,
        }

        frame_people = sorted(detections_by_frame.get(local_idx, []), key=lambda item: item["track_id"])
        if frame_people:
            rotmat_cam = torch.stack([item["rotmat_cam"] for item in frame_people], dim=0)
            rotmat_world = torch.stack([item["rotmat_world"] for item in frame_people], dim=0)
            shape = torch.stack([item["shape"] for item in frame_people], dim=0)
            trans_world = torch.stack([item["trans_world"] for item in frame_people], dim=0)
            track_ids = torch.tensor([item["track_id"] for item in frame_people], dtype=torch.long)

            with torch.no_grad():
                smpl_output = smpl_model(
                    global_orient=rotmat_world[:, [0]],
                    body_pose=rotmat_world[:, 1:],
                    betas=shape,
                    transl=trans_world,
                    pose2rot=False,
                )
                joints_world = smpl_output.joints[:, :25].cpu()

            pose_cam = rotmat_to_aa(rotmat_cam.reshape(-1, 3, 3)).reshape(len(frame_people), 24, 3)
            pose_world = rotmat_to_aa(rotmat_world.reshape(-1, 3, 3)).reshape(len(frame_people), 24, 3)

            entry.update(
                {
                    "pose": pad_pose_to_55(pose_cam).cpu(),
                    "pose_world": pad_pose_to_55(pose_world).cpu(),
                    "shape": shape.cpu(),
                    "trans": trans_world.cpu(),
                    "trans_world": trans_world.cpu(),
                    "joints": joints_world,
                    "joints_world": joints_world,
                    "track_id": track_ids,
                    "phmrworld_to_tennisworld": identity_torch.clone(),
                }
            )

        world4d[global_idx] = entry

    return world4d


def run_integrated_pipeline(
    video_name,
    num_people,
    raw_path=None,
    output_root=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
    force=False,
    continue_on_chunk_error=False,
):
    source = resolve_source(video_name, raw_path=raw_path)
    if not source:
        raise FileNotFoundError(f"Could not find source video for {video_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smpl_model = load_smpl_model(device)

    video_results_dir = output_root or os.path.join(TRAM_RESULTS_ROOT, video_name)
    os.makedirs(video_results_dir, exist_ok=True)

    if force:
        print(f"Clearing existing outputs in {video_results_dir}")
        _clear_video_outputs(video_results_dir)

    total_frames, fps = get_video_info(source)
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError(f"Invalid chunking config: chunk_size={chunk_size}, overlap={overlap}")

    num_chunks = int(np.ceil((total_frames - overlap) / step)) if total_frames > overlap else 1
    print(f"\nProcessing Video: {video_name} ({num_chunks} total chunks expected)")
    failed_chunks = []
    for chunk_idx in range(num_chunks):
        chunk_id = f"chunk_{chunk_idx:03d}"

        start_frame = chunk_idx * step
        frame_offset = start_frame
        chunk_frame_count = min(start_frame + chunk_size, total_frames) - start_frame
        end_frame = frame_offset + chunk_frame_count - 1
        chunk_results_path = os.path.join(video_results_dir, f"results_{frame_offset}_{end_frame}.pkl")
        if os.path.exists(chunk_results_path):
            print(f">>> Skipping {chunk_id}: {os.path.basename(chunk_results_path)} already exists.")
            continue

        chunk_dir = os.path.join(video_results_dir, chunk_id)
        chunk_name = f"{video_name}_{chunk_id}"

        if os.path.isdir(chunk_dir):
            shutil.rmtree(chunk_dir)

        chunk_video_path = create_chunk_video(
            source,
            chunk_dir,
            chunk_name,
            start_frame,
            min(start_frame + chunk_size, total_frames),
            fps,
        )

        try:
            print(f"\n>>> Running TRAM for {chunk_id} | Global Offset: {frame_offset}")
            run_tram_chunk(chunk_dir, chunk_video_path, num_people)

            print(f"    >>> Building chunk results {chunk_results_path}")
            chunk_results = build_chunk_results(
                chunk_dir=chunk_dir,
                frame_offset=frame_offset,
                chunk_frame_count=chunk_frame_count,
                video_name=video_name,
                num_people=num_people,
                smpl_model=smpl_model,
            )
            joblib.dump(chunk_results, chunk_results_path)
            shutil.rmtree(chunk_dir)
        except Exception as exc:
            failure = {
                "chunk_id": chunk_id,
                "frame_offset": int(frame_offset),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "chunk_dir": chunk_dir,
                "chunk_video": chunk_video_path,
                "tram_temp_dir": os.path.join(TRAM_ROOT, "results", chunk_name),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            failed_chunks.append(failure)
            print(
                f"[run_bench] ERROR {video_name} {chunk_id}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            if continue_on_chunk_error:
                print(
                    f"[run_bench] Continuing after failed chunk {chunk_id}. "
                    f"Partial artifacts kept for debugging.",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            raise

    if failed_chunks:
        failures_path = os.path.join(video_results_dir, "chunk_failures.json")
        with open(failures_path, "w", encoding="utf-8") as f:
            json.dump(failed_chunks, f, indent=2)
        print(
            f"[run_bench] {len(failed_chunks)} chunk(s) failed for {video_name}. "
            f"Details: {failures_path}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--people", type=int, default=1)
    parser.add_argument("--raw_path", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--continue_on_chunk_error",
        action="store_true",
        help="Continue to later chunks if one chunk fails; write chunk_failures.json.",
    )
    args = parser.parse_args()

    run_integrated_pipeline(
        args.video,
        args.people,
        raw_path=args.raw_path,
        output_root=args.output_root,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        force=args.force,
        continue_on_chunk_error=args.continue_on_chunk_error,
    )

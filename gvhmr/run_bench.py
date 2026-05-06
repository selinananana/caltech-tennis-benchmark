import argparse
import glob
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from config import GVHMR_RESULTS_ROOT, GVHMR_ROOT, GVHMR_VITPOSE_CKPT, MODEL_FOLDER, VIDEO_STORAGE
from prompthmr_export import build_camera_dict, build_chunk_results, build_person_dict

try:
    import joblib
except ImportError:
    class _JoblibCompat:
        @staticmethod
        def dump(obj, path):
            with open(path, "wb") as f:
                pickle.dump(obj, f)

    joblib = _JoblibCompat()


DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 250

if str(GVHMR_ROOT) not in sys.path:
    sys.path.insert(0, str(GVHMR_ROOT))


def build_gvhmr_env():
    env = os.environ.copy()
    repo_root = str(GVHMR_ROOT)
    current_pythonpath = env.get("PYTHONPATH")
    if current_pythonpath:
        env["PYTHONPATH"] = repo_root + os.pathsep + current_pythonpath
    else:
        env["PYTHONPATH"] = repo_root

    vitpose_ckpt = str(GVHMR_VITPOSE_CKPT).strip() if GVHMR_VITPOSE_CKPT else ""
    if not vitpose_ckpt:
        fallback_candidates = [
            Path(GVHMR_ROOT) / "inputs" / "checkpoints" / "vitpose" / "vitpose-h-multi-coco.pth",
            Path(GVHMR_ROOT) / "inputs" / "vitpose" / "vitpose-h-multi-coco.pth",
        ]
        for candidate in fallback_candidates:
            if candidate.exists():
                vitpose_ckpt = str(candidate)
                break

    if vitpose_ckpt:
        env["GVHMR_VITPOSE_CKPT"] = vitpose_ckpt

    return env


def _contains_smplx_assets(path: Path) -> bool:
    return (path / "smplx" / "SMPLX_NEUTRAL.npz").exists()


def _resolve_model_folder() -> Path:
    base = Path(MODEL_FOLDER)
    candidates = [base, base / "body_models"]

    for candidate in candidates:
        if _contains_smplx_assets(candidate):
            return candidate

    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        "Could not find SMPLX model assets. "
        f"Checked: {checked}. "
        "Set GVHMR_MODEL_FOLDER to the directory that contains smplx/SMPLX_NEUTRAL.npz."
    )


def ensure_body_model_path():
    target = Path(GVHMR_ROOT) / "inputs" / "checkpoints" / "body_models"
    source = _resolve_model_folder()

    if target.is_symlink() and not target.exists():
        target.unlink()

    if target.exists():
        if _contains_smplx_assets(target):
            return
        if target.is_symlink():
            target.unlink()
        else:
            raise FileNotFoundError(
                "GVHMR body model target exists but does not contain SMPLX files: "
                f"{target}. Expected smplx/SMPLX_NEUTRAL.npz."
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=True)
    print(f"Linked body models: {target} -> {source}")


def get_video_info(video_path):
    """Retrieves total frames and FPS using a robust ffprobe query."""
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
    try:
        fps = eval(output[0])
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
        fps = eval(output[0])
    return total_frames, fps


def chunk_video_overlapping(input_path, output_root, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_OVERLAP):
    total_frames, fps = get_video_info(input_path)
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError(f"Invalid chunking config: chunk_size={chunk_size}, overlap={overlap}")

    num_chunks = int(np.ceil((total_frames - overlap) / step))
    for i in range(num_chunks):
        start_frame = i * step
        end_frame = min(start_frame + chunk_size, total_frames)
        chunk_name = f"chunk{i:03d}"
        chunk_dir = os.path.join(output_root, chunk_name)
        os.makedirs(chunk_dir, exist_ok=True)
        output_file = os.path.join(chunk_dir, f"{chunk_name}.mp4")
        if os.path.isfile(output_file):
            continue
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
                    "-map",
                    "0:v:0",
                    "-an",
                    "-c:v",
                    "mpeg4",
                    "-q:v",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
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
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                "-pix_fmt",
                "yuv420p",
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


def resolve_source(video_name, raw_path=None):
    if raw_path:
        return raw_path

    for ext in [".mp4", ".MOV", ".mov"]:
        candidate = os.path.join(VIDEO_STORAGE, f"{video_name}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def _find_hmr_results(person_out):
    pt_list = glob.glob(os.path.join(person_out, "**", "hmr4d_results.pt"), recursive=True)
    return pt_list[0] if pt_list else None


def _load_pred(pt_path):
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def _chunk_index_from_name(chunk_name):
    if not chunk_name.startswith("chunk"):
        raise ValueError(f"Unexpected chunk directory name: {chunk_name}")
    return int(chunk_name[5:])


def _get_detected_track_count(log_path):
    if not os.path.isfile(log_path):
        return None
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    match = re.search(r"How many people in the video\?\s*(\d+)", log_text)
    if match:
        return int(match.group(1))
    return None


def _tail_log(log_path, n_lines=40):
    if not os.path.isfile(log_path):
        return "<log file missing>"

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if len(lines) <= n_lines:
        return "".join(lines).rstrip()

    return "".join(lines[-n_lines:]).rstrip()


def _build_default_camera(num_frames):
    """Build a minimal camera dict with identity rotation and zero translation.

    Used when a chunk has no detected people so that fuse_results.py can still
    create world4d entries (with empty track_ids) for the missing frames.
    img_focal=0.0 acts as a sentinel so fuse_results.py knows to skip this
    chunk when computing K_phmr.
    """
    pred_cam_R = np.tile(np.eye(3, dtype=np.float32)[None], (num_frames, 1, 1))
    pred_cam_T = np.zeros((num_frames, 3), dtype=np.float32)
    Rwc = pred_cam_R
    Twc = pred_cam_T
    Rcw = np.swapaxes(Rwc, 1, 2)
    Tcw = -np.einsum("tij,tj->ti", Rcw, Twc)
    camera = {
        "pred_cam_R": pred_cam_R,
        "pred_cam_T": pred_cam_T,
        "img_focal": 0.0,
        "img_center": [0.0, 0.0],
    }
    camera_world = {
        "pred_cam_R": Rwc,
        "pred_cam_T": Twc,
        "Rwc": Rwc,
        "Twc": Twc,
        "Rcw": Rcw,
        "Tcw": Tcw,
        "img_focal": 0.0,
        "img_center": [0.0, 0.0],
        "viz_scale": 1.0,
        "viz_center": [0.0, 0.0, 0.0],
    }
    return camera, camera_world


def _result_pattern():
    return re.compile(r"^results_(\d+)_(\d+)\.pkl$")


def _existing_result_chunk_indices(video_results_dir, step):
    pattern = _result_pattern()
    indices = {}
    for entry in os.listdir(video_results_dir):
        match = pattern.match(entry)
        if not match:
            continue
        start_frame = int(match.group(1))
        if start_frame % step != 0:
            continue
        chunk_idx = start_frame // step
        indices[chunk_idx] = os.path.join(video_results_dir, entry)
    return indices


def _find_resume_chunk_idx(video_results_dir, num_chunks, step):
    existing = _existing_result_chunk_indices(video_results_dir, step)
    for chunk_idx in range(num_chunks):
        if chunk_idx not in existing:
            return chunk_idx
    return num_chunks


def _clear_video_outputs(video_results_dir):
    for entry in os.listdir(video_results_dir):
        path = os.path.join(video_results_dir, entry)
        if os.path.isdir(path) and entry.startswith("chunk"):
            shutil.rmtree(path)
            continue
        if entry.startswith("results_") and entry.endswith(".pkl"):
            os.remove(path)


def run_integrated_pipeline(
    video_name,
    session_id,
    num_people,
    raw_path=None,
    output_root=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
    force=False,
):
    del session_id

    video_results_dir = output_root or os.path.join(GVHMR_RESULTS_ROOT, video_name)
    os.makedirs(video_results_dir, exist_ok=True)

    source = resolve_source(video_name, raw_path=raw_path)
    if not source:
        raise FileNotFoundError(f"Could not find source video for {video_name}")

    ensure_body_model_path()
    total_frames, fps = get_video_info(source)
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError(f"Invalid chunking config: chunk_size={chunk_size}, overlap={overlap}")
    num_chunks = int(np.ceil((total_frames - overlap) / step))

    if force:
        print(f"Clearing existing outputs in {video_results_dir}")
        _clear_video_outputs(video_results_dir)

    gvhmr_env = build_gvhmr_env()
    resume_chunk_idx = 0 if force else _find_resume_chunk_idx(video_results_dir, num_chunks, step)

    if resume_chunk_idx >= num_chunks:
        print("All chunk results already exist.")
        return

    print(f"Starting from chunk{resume_chunk_idx:03d}")

    for chunk_idx in range(resume_chunk_idx, num_chunks):
        chunk_name = f"chunk{chunk_idx:03d}"
        chunk_dir = os.path.join(video_results_dir, chunk_name)
        start_frame = chunk_idx * step
        end_frame = min(start_frame + chunk_size, total_frames) - 1
        results_pkl = os.path.join(video_results_dir, f"results_{start_frame}_{end_frame}.pkl")

        if os.path.isfile(results_pkl):
            print(f"\n--- Skipping {chunk_name}; PromptHMR-format results already exist ---")
            if os.path.isdir(chunk_dir):
                shutil.rmtree(chunk_dir)
            continue

        print(f"\n--- Processing {chunk_name} ({start_frame}:{end_frame}) ---")
        if os.path.isdir(chunk_dir):
            shutil.rmtree(chunk_dir)
        chunk_video = create_chunk_video(
            source,
            chunk_dir,
            chunk_name,
            start_frame,
            end_frame + 1,
            fps,
        )
        person_results = {}
        camera = None
        camera_world = None
        has_slam = False
        detected_tracks = None
        expected_num_frames = end_frame - start_frame + 1

        for person_id in range(num_people):
            if detected_tracks is not None and person_id >= detected_tracks:
                print(
                    f"  Stopping person sweep for {chunk_name}: tracker found only "
                    f"{detected_tracks} person track(s)"
                )
                break

            person_out = os.path.join(chunk_dir, f"person{person_id}")
            log_path = os.path.join(chunk_dir, f"person{person_id}.log")
            cmd = [
                sys.executable,
                os.path.join(GVHMR_ROOT, "tools/demo/demo.py"),
                "--video",
                chunk_video,
                "--output_root",
                person_out,
                "--static_cam",
                "--person",
                str(person_id),
            ]

            pt_found = None
            with open(log_path, "w", encoding="utf-8") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=GVHMR_ROOT,
                    env=gvhmr_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

                while proc.poll() is None:
                    pt_found = _find_hmr_results(person_out)
                    if pt_found:
                        break
                    time.sleep(2)

                if pt_found:
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        print(
                            f"  person{person_id}: result file exists, terminating lingering process"
                        )
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                else:
                    proc.wait()
                    pt_found = _find_hmr_results(person_out)

            if detected_tracks is None:
                detected_tracks = _get_detected_track_count(log_path)

            if not pt_found:
                print(f"  person{person_id}: no hmr4d_results.pt found")
                print(f"    log: {log_path}")
                tail = _tail_log(log_path)
                if tail:
                    print("    --- log tail ---")
                    print(tail)
                    print("    --- end log tail ---")
                continue

            pred = _load_pred(pt_found)
            preprocess_dir = os.path.join(os.path.dirname(pt_found), "preprocess")
            person_results[person_id] = build_person_dict(
                pred,
                preprocess_dir,
                person_id,
                start_frame,
                expected_num_frames=expected_num_frames,
            )

            if camera is None:
                camera, camera_world, has_slam = build_camera_dict(
                    pred,
                    preprocess_dir,
                    expected_num_frames,
                )

        if not person_results:
            if detected_tracks == 0:
                print(f"  No tracked people found for {chunk_name}; saving empty results.")
            else:
                print(f"  No person results found for {chunk_name}; saving empty results.")

            default_camera, default_camera_world = _build_default_camera(expected_num_frames)
            results = build_chunk_results(
                person_results={},
                camera=default_camera,
                camera_world=default_camera_world,
                start_frame=start_frame,
                end_frame=end_frame,
                has_slam=False,
            )
            joblib.dump(results, results_pkl)
            print(f"  Saved empty {results_pkl}")
            shutil.rmtree(chunk_dir)
            continue

        results = build_chunk_results(
            person_results=person_results,
            camera=camera,
            camera_world=camera_world,
            start_frame=start_frame,
            end_frame=end_frame,
            has_slam=has_slam,
        )
        joblib.dump(results, results_pkl)
        print(f"  Saved {results_pkl}")
        shutil.rmtree(chunk_dir)

    # Final pass: remove any surviving chunk directories
    for entry in os.listdir(video_results_dir):
        entry_path = os.path.join(video_results_dir, entry)
        if entry.startswith("chunk") and os.path.isdir(entry_path):
            shutil.rmtree(entry_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--people", type=int, default=1)
    parser.add_argument("--raw_path", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_integrated_pipeline(
        args.video,
        args.session,
        args.people,
        raw_path=args.raw_path,
        output_root=args.output_root,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        force=args.force,
    )

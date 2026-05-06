import argparse
import glob
import json
import os
import pickle
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
try:
    import joblib
except ImportError:
    joblib = None

try:
    from config import GENMO_HMR2_CKPT, GENMO_RESULTS_ROOT, GENMO_ROOT, VIDEO_STORAGE
except ImportError:
    from .config import GENMO_HMR2_CKPT, GENMO_RESULTS_ROOT, GENMO_ROOT, VIDEO_STORAGE


DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 250
PROMPTHMR_CONTACT_JOINT_IDS = [7, 10, 8, 11, 20, 21]
# Joint mapping: SMPL-X (supermotion) joint index → 25-joint PromptHMR target index
# Source: process.py smplx_to_target. Unmapped target slots (19,20,22,23) stay zero.
SMPLX_TO_25 = {
    55: 0,   # Nose
    12: 1,   # Neck
    17: 2,   # R_Shoulder
    19: 3,   # R_Elbow
    21: 4,   # R_Wrist
    16: 5,   # L_Shoulder
    18: 6,   # L_Elbow
    20: 7,   # L_Wrist
     0: 8,   # Pelvis
     2: 9,   # R_Hip
     5: 10,  # R_Knee
     8: 11,  # R_Ankle
     1: 12,  # L_Hip
     4: 13,  # L_Knee
     7: 14,  # L_Ankle
    58: 15,  # R_Eye
    59: 16,  # L_Eye
    60: 17,  # R_Ear
    61: 18,  # L_Ear
    10: 21,  # L_Foot (L_Heel)
    11: 24,  # R_Foot (R_Heel)
}


def _map_smplx_to_25(joints: np.ndarray) -> np.ndarray:
    """Map SMPL-X joint array (T, J, 3) or (J, 3) to (T, 25, 3) or (25, 3)."""
    single = joints.ndim == 2
    if single:
        joints = joints[None]
    T, J, _ = joints.shape
    out = np.zeros((T, 25, 3), dtype=np.float32)
    for src, tgt in SMPLX_TO_25.items():
        if src < J:
            out[:, tgt] = joints[:, src]
    return out[0] if single else out

REQUIRED_BODY_MODEL_FILES = [
    "coco_aug_dict.pth",
    "smpl_coco17_J_regressor.pt",
    "smpl_neutral_J_regressor.pt",
    "smplx2smpl_sparse.pt",
    "smplx_verts437.pt",
]
REQUIRED_SMPLX_MODEL_FILES = [
    "SMPLX_NEUTRAL.npz",
]


def build_genmo_env(gpu=None):
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH")
    extra_paths = [str(GENMO_ROOT)]
    if current_pythonpath:
        extra_paths.append(current_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    # Avoid slow/error-prone matplotlib cache writes to unwritable $HOME locations.
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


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


def find_dynamic_path(root_dir, search_pattern):
    matches = sorted(glob.glob(os.path.join(str(root_dir), "**", search_pattern), recursive=True))
    return matches[0] if matches else None


def _parse_ffprobe_csv(video_path, entries):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        f"stream={entries}",
        "-of",
        "csv=p=0",
        video_path,
    ]
    return subprocess.check_output(cmd).decode().strip().split(",")


def get_video_info(video_path):
    output = _parse_ffprobe_csv(video_path, "avg_frame_rate,nb_frames")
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


def get_video_size(video_path):
    width, height = _parse_ffprobe_csv(video_path, "width,height")
    return int(width), int(height)


def resolve_source(video_name, raw_path=None, session_id=None):
    if raw_path:
        candidate = Path(raw_path).expanduser().resolve()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Raw video path does not exist: {candidate}")

    if session_id:
        for ext in (".mp4", ".MOV", ".mov", ".MP4"):
            candidate = Path(VIDEO_STORAGE) / session_id / f"{video_name}{ext}"
            if candidate.is_file():
                return str(candidate)

    for ext in (".mp4", ".MOV", ".mov", ".MP4"):
        match = find_dynamic_path(VIDEO_STORAGE, f"{video_name}{ext}")
        if match:
            return match

    return None


def _default_hmr2_dir():
    return GENMO_ROOT / "inputs" / "checkpoints" / "hmr2"


def _available_hmr2_ckpts():
    hmr2_dir = _default_hmr2_dir()
    if not hmr2_dir.is_dir():
        return []
    return sorted([p.resolve() for p in hmr2_dir.glob("*.ckpt") if p.is_file()])


def resolve_hmr2_ckpt(hmr2_ckpt=None):
    candidates = []

    if hmr2_ckpt:
        candidates.append(Path(hmr2_ckpt).expanduser())

    if GENMO_HMR2_CKPT:
        candidates.append(Path(GENMO_HMR2_CKPT).expanduser())

    default_exact = _default_hmr2_dir() / "epoch=10-step=25000.ckpt"
    candidates.append(default_exact)
    candidates.extend(sorted(_default_hmr2_dir().glob("epoch=10-step=25000*.ckpt")))

    deduped = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)

    for candidate in deduped:
        if candidate.is_file():
            return str(candidate.resolve()), [str(c) for c in deduped]

    return None, [str(c) for c in deduped]


def _genmo_body_model_dir():
    return GENMO_ROOT / "gem" / "utils" / "body_model"


def _genmo_smplx_model_dir():
    return GENMO_ROOT / "inputs" / "checkpoints" / "body_models" / "smplx"


def _body_model_source_candidates():
    repo_root = Path(__file__).resolve().parents[1]
    return [
        repo_root / "prompthmr" / "pipeline" / "gvhmr" / "hmr4d" / "utils" / "body_model",
    ]


def _smplx_model_source_candidates():
    repo_root = Path(__file__).resolve().parents[1]

    candidates = []

    for env_key in ("GENMO_SMPLX_NEUTRAL_PATH", "SMPLX_NEUTRAL_PATH"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val).expanduser())

    for env_key in ("GENMO_SMPLX_MODEL_DIR", "SMPLX_MODEL_DIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val).expanduser() / "SMPLX_NEUTRAL.npz")

    candidates.extend(
        [
            GENMO_ROOT.parent / "PromptHMR" / "data" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
            GENMO_ROOT.parent / "GVHMR" / "inputs" / "checkpoints" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
            GENMO_ROOT.parent
            / "new_gvhmr"
            / "GVHMR"
            / "inputs"
            / "checkpoints"
            / "body_models"
            / "smplx"
            / "SMPLX_NEUTRAL.npz",
            repo_root / "prompthmr" / "data" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
        ]
    )

    deduped = []
    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _ensure_genmo_body_model_assets():
    body_model_dir = _genmo_body_model_dir()
    body_model_dir.mkdir(parents=True, exist_ok=True)

    missing = [name for name in REQUIRED_BODY_MODEL_FILES if not (body_model_dir / name).is_file()]
    if not missing:
        return

    source_dir = None
    for candidate in _body_model_source_candidates():
        if candidate.is_dir():
            source_dir = candidate
            break

    if source_dir is None:
        missing_text = "\n".join([str(body_model_dir / name) for name in missing])
        searched_text = "\n".join([str(p) for p in _body_model_source_candidates()])
        raise FileNotFoundError(
            "GENMO body-model assets are missing and no source directory was found.\n"
            f"Missing files:\n{missing_text}\n\n"
            f"Searched source directories:\n{searched_text}"
        )

    copied = []
    still_missing = []
    for name in missing:
        src = source_dir / name
        dst = body_model_dir / name
        if src.is_file():
            shutil.copy2(src, dst)
            copied.append((src, dst))
        else:
            still_missing.append(name)

    if copied:
        print(
            "[run_bench] Populated missing GENMO body-model assets:",
            file=sys.stderr,
            flush=True,
        )
        for src, dst in copied:
            print(f"  {src} -> {dst}", file=sys.stderr, flush=True)

    if still_missing:
        missing_text = "\n".join([str(body_model_dir / name) for name in still_missing])
        source_text = str(source_dir)
        raise FileNotFoundError(
            "GENMO body-model assets are still missing after attempted auto-copy.\n"
            f"Missing files:\n{missing_text}\n\n"
            f"Copy source used:\n{source_text}"
        )


def _ensure_genmo_smplx_assets():
    smplx_dir = _genmo_smplx_model_dir()
    smplx_dir.mkdir(parents=True, exist_ok=True)

    missing = [name for name in REQUIRED_SMPLX_MODEL_FILES if not (smplx_dir / name).is_file()]
    if not missing:
        return

    copied = []
    for name in missing:
        dst = smplx_dir / name
        src = None
        for candidate in _smplx_model_source_candidates():
            if candidate.is_file():
                src = candidate
                break
        if src is None:
            continue
        shutil.copy2(src, dst)
        copied.append((src, dst))

    if copied:
        print(
            "[run_bench] Populated missing GENMO SMPL-X model assets:",
            file=sys.stderr,
            flush=True,
        )
        for src, dst in copied:
            print(f"  {src} -> {dst}", file=sys.stderr, flush=True)

    still_missing = [name for name in REQUIRED_SMPLX_MODEL_FILES if not (smplx_dir / name).is_file()]
    if still_missing:
        missing_text = "\n".join([str(smplx_dir / name) for name in still_missing])
        searched_text = "\n".join([str(p) for p in _smplx_model_source_candidates()])
        raise FileNotFoundError(
            "GENMO SMPL-X assets are missing.\n"
            f"Missing files:\n{missing_text}\n\n"
            f"Searched candidates:\n{searched_text}\n\n"
            "Set GENMO_SMPLX_NEUTRAL_PATH or SMPLX_NEUTRAL_PATH to a valid SMPLX_NEUTRAL.npz."
        )


def create_chunk_video(input_path, chunk_dir, chunk_name, start_frame, end_frame, fps, target_fps=None):
    os.makedirs(chunk_dir, exist_ok=True)
    output_file = os.path.join(chunk_dir, f"{chunk_name}.mp4")
    if os.path.isfile(output_file):
        return output_file

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_frame / fps),
        "-i", input_path,
        "-t", str((end_frame - start_frame) / fps),
    ]
    # Downsample to target_fps when source fps is higher (reduces ViTPose/HMR2 frame count)
    if target_fps is not None and target_fps < fps:
        cmd += ["-vf", f"fps={target_fps}"]
    cmd += ["-c:v", "mpeg4", "-q:v", "2", output_file]

    try:
        subprocess.run(
            cmd,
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
        if entry.startswith("results_") and entry.endswith(".pkl"):
            os.remove(path)
            continue
        if entry.startswith("chunk") and entry.endswith(".pkl"):
            os.remove(path)


def _script_supports_option(script_path, option_name):
    if not script_path.is_file():
        return False
    try:
        text = script_path.read_text(encoding="utf-8")
    except Exception:
        return False
    return option_name in text


def _pick_demo_variant(ckpt_path, demo_variant="auto"):
    if demo_variant in {"smpl", "hpe"}:
        return demo_variant
    if not ckpt_path:
        return "auto"
    name = Path(ckpt_path).name.lower()
    if "gem_smpl" in name or "smpl" in name:
        return "smpl"
    if "hpe" in name:
        return "hpe"
    return "auto"


def _run_genmo_chunk(
    chunk_dir,
    chunk_video,
    chunk_name,
    num_people,
    ckpt_path=None,
    hmr2_ckpt=None,
    demo_variant="auto",
    gpu=None,
):
    genmo_env = build_genmo_env(gpu=gpu)

    script_hpe = GENMO_ROOT / "scripts" / "demo" / "demo_smpl_hpe.py"
    script_mix = GENMO_ROOT / "scripts" / "demo" / "demo_smpl.py"
    preferred = _pick_demo_variant(ckpt_path, demo_variant=demo_variant)

    def run_demo_smpl():
        if not script_mix.is_file():
            raise FileNotFoundError(f"Missing demo script: {script_mix}")
        cmd = [sys.executable, str(script_mix), "--input_list", chunk_video]
        if _script_supports_option(script_mix, "--output_root"):
            cmd.extend(["--output_root", chunk_dir])
        if ckpt_path:
            cmd.extend(["--ckpt_path", ckpt_path])
        if hmr2_ckpt and _script_supports_option(script_mix, "--hmr2_ckpt"):
            cmd.extend(["--hmr2_ckpt", hmr2_ckpt])
        if _script_supports_option(script_mix, "--static_cam"):
            cmd.append("--static_cam")
        if _script_supports_option(script_mix, "--no_render"):
            cmd.append("--no_render")
        _run_checked(cmd, cwd=str(GENMO_ROOT), env=genmo_env, stage="demo_smpl")

    def run_demo_hpe():
        if not script_hpe.is_file():
            raise FileNotFoundError(f"Missing demo script: {script_hpe}")
        cmd = [sys.executable, str(script_hpe), "--video", chunk_video]
        if _script_supports_option(script_hpe, "--output_root"):
            cmd.extend(["--output_root", chunk_dir])
        if ckpt_path:
            cmd.extend(["--ckpt_path", ckpt_path])
        if hmr2_ckpt and _script_supports_option(script_hpe, "--hmr2_ckpt"):
            cmd.extend(["--hmr2_ckpt", hmr2_ckpt])
        if _script_supports_option(script_hpe, "--static_cam"):
            cmd.append("--static_cam")
        if _script_supports_option(script_hpe, "--no_render"):
            cmd.append("--no_render")
        if _script_supports_option(script_hpe, "--num_people"):
            cmd.extend(["--num_people", str(num_people)])
        _run_checked(cmd, cwd=str(GENMO_ROOT), env=genmo_env, stage="demo_smpl_hpe")

    errors = []
    if preferred == "smpl":
        order = [run_demo_smpl]
    elif preferred == "hpe":
        order = [run_demo_hpe]
    else:
        # Auto: favor demo_smpl first.
        order = [run_demo_smpl, run_demo_hpe]

    print(
        f"[run_bench] Demo selection: preferred={preferred}, order={[fn.__name__ for fn in order]}",
        file=sys.stderr,
        flush=True,
    )

    for runner in order:
        try:
            runner()
            return
        except Exception as exc:
            errors.append(f"{runner.__name__}: {exc}")

    raise RuntimeError("All GENMO demo entrypoints failed:\n" + "\n".join(errors))

    raise FileNotFoundError(
        f"Could not find demo script under {GENMO_ROOT}/scripts/demo/ "
        "(expected demo_smpl_hpe.py or demo_smpl.py)."
    )


# ---------------------------------------------------------------------------
# In-process model loading (avoids ~72s subprocess startup per chunk)
# ---------------------------------------------------------------------------

def _ensure_genmo_in_path():
    """Add GENMO_ROOT and scripts/demo to sys.path for in-process imports."""
    for p in [str(GENMO_ROOT), str(GENMO_ROOT / "scripts" / "demo")]:
        if p not in sys.path:
            sys.path.insert(0, p)


class GENMOModels:
    """Pre-loaded GENMO inference models, shared across all chunks."""
    __slots__ = ("gem", "vitpose", "hmr2", "yolo")

    def __init__(self, gem, vitpose, hmr2, yolo):
        self.gem = gem
        self.vitpose = vitpose
        self.hmr2 = hmr2
        self.yolo = yolo


def _load_genmo_models(ckpt_path, hmr2_ckpt):
    """Load GEM, ViTPose, HMR2, and YOLO once before the chunk loop.

    Returns a GENMOModels instance. CWD is restored after loading.
    """
    _ensure_genmo_in_path()

    # CocoPoseExtractor resolves its checkpoint relative to CWD.
    orig_dir = os.getcwd()
    os.chdir(str(GENMO_ROOT))
    try:
        from demo_utils import CocoPoseExtractor, load_model  # noqa: PLC0415
        from gem.utils.hmr2_extractor import HMR2FeatureExtractor  # noqa: PLC0415
        from ultralytics import YOLO  # noqa: PLC0415

        print("[run_bench] Loading YOLO …", flush=True)
        yolo_model = YOLO("yolov8x.pt")

        print("[run_bench] Loading ViTPose-H …", flush=True)
        vitpose_extractor = CocoPoseExtractor(device="cuda")

        print("[run_bench] Loading HMR2 …", flush=True)
        hmr2_extractor = HMR2FeatureExtractor(hmr2_ckpt, device="cuda")

        print("[run_bench] Loading GEM …", flush=True)
        gem_model = load_model(ckpt_path)

        print("[run_bench] All models loaded.", flush=True)
        return GENMOModels(gem=gem_model, vitpose=vitpose_extractor,
                           hmr2=hmr2_extractor, yolo=yolo_model)
    finally:
        os.chdir(orig_dir)


def _run_genmo_chunk_inprocess(chunk_video, chunk_dir, num_people, models):
    """Run GENMO HPE inference on one chunk in-process.

    Mirrors demo_smpl_hpe.py::main() but skips model loading entirely.
    """
    _ensure_genmo_in_path()

    orig_dir = os.getcwd()
    os.chdir(str(GENMO_ROOT))
    try:
        import cv2 as _cv2  # noqa: PLC0415
        import pickle as _pickle  # noqa: PLC0415

        from demo_utils import get_camera_static, run_inference  # noqa: PLC0415
        from gem.utils.video_io_utils import get_video_lwh, read_video_np  # noqa: PLC0415
        from gem.utils.net_utils import get_valid_mask  # noqa: PLC0415

        _L_total, W, H = get_video_lwh(chunk_video)
        preprocess_dir = os.path.join(chunk_dir, "preprocess")
        os.makedirs(preprocess_dir, exist_ok=True)

        # --- YOLO multi-person tracking (reset ByteTrack state per chunk) ---
        if hasattr(models.yolo, "predictor") and models.yolo.predictor is not None:
            models.yolo.predictor = None  # force fresh tracker for new clip

        cache_path = os.path.join(preprocess_dir, "multi_person_tracks.pkl")
        if os.path.exists(cache_path):
            print(f"[run_bench] Loading cached tracks from {cache_path}", flush=True)
            with open(cache_path, "rb") as f:
                tracks_dict = _pickle.load(f)
        else:
            cap = _cv2.VideoCapture(chunk_video)
            raw_tracks: dict = {}
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                results = models.yolo.track(
                    frame, classes=[0], persist=True,
                    tracker="bytetrack.yaml", verbose=False,
                )
                if results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.int().cpu().tolist()
                    for box, tid in zip(boxes, track_ids):
                        x1, y1, x2, y2 = box
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        scale = max(x2 - x1, y2 - y1)
                        if tid not in raw_tracks:
                            raw_tracks[tid] = {"frames": [], "bboxes": []}
                        raw_tracks[tid]["frames"].append(frame_idx)
                        raw_tracks[tid]["bboxes"].append([cx, cy, scale])
                frame_idx += 1
            cap.release()

            min_frames = 15
            tracks_dict = {
                tid: {
                    "frame_indices": np.array(d["frames"], dtype=int),
                    "bbx_xys": np.array(d["bboxes"], dtype=np.float32),
                }
                for tid, d in raw_tracks.items()
                if len(d["frames"]) >= min_frames
            }
            print(f"[run_bench] Kept {len(tracks_dict)} valid tracks (≥{min_frames} frames).", flush=True)
            with open(cache_path, "wb") as f:
                _pickle.dump(tracks_dict, f)

        sorted_tids = sorted(
            tracks_dict.keys(),
            key=lambda k: len(tracks_dict[k]["frame_indices"]),
            reverse=True,
        )
        top_ids = sorted_tids[:num_people]
        print(f"[run_bench] Processing top {len(top_ids)} of {len(sorted_tids)} tracks.", flush=True)

        full_frames = read_video_np(chunk_video)  # (L, H, W, 3) RGB uint8

        for pid in top_ids:
            pkl_path = os.path.join(chunk_dir, f"world_results_id_{pid}.pkl")
            if os.path.exists(pkl_path):
                print(f"  [SKIP] id {pid} already done", flush=True)
                continue

            p_data = tracks_dict[pid]
            frame_indices = p_data["frame_indices"]
            bbx_xys_np = p_data["bbx_xys"]
            L_id = len(frame_indices)
            p_frames = full_frames[frame_indices]

            # ViTPose
            print(f"  -> ViTPose id={pid} ({L_id} frames)", flush=True)
            p_kp2d = models.vitpose.extract(
                p_frames, torch.from_numpy(bbx_xys_np), batch_size=32
            )

            # HMR2 (needs a temp video file; model weights already loaded)
            pid_prep_dir = os.path.join(preprocess_dir, f"track_{pid}")
            os.makedirs(pid_prep_dir, exist_ok=True)
            hmr2_cache = os.path.join(pid_prep_dir, "vit_features.pt")

            if os.path.exists(hmr2_cache):
                f_imgseq = torch.load(hmr2_cache, map_location="cpu")
            else:
                temp_vid = os.path.join(pid_prep_dir, "temp_vid.mp4")
                if not os.path.exists(temp_vid):
                    fh, fw = p_frames.shape[1], p_frames.shape[2]
                    fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
                    vw = _cv2.VideoWriter(temp_vid, fourcc, 30.0, (fw, fh))
                    for frm in p_frames:
                        vw.write(_cv2.cvtColor(frm, _cv2.COLOR_RGB2BGR))
                    vw.release()

                print(f"  -> HMR2 id={pid}", flush=True)
                f_imgseq = models.hmr2.extract_video_features(
                    temp_vid, torch.from_numpy(bbx_xys_np), batch_size=16
                )
                torch.save(f_imgseq, hmr2_cache)
                if os.path.exists(temp_vid):
                    os.remove(temp_vid)

            has_img_mask = torch.ones(f_imgseq.shape[0], dtype=torch.bool)

            # GEM diffusion inference
            R_w2c, cam_angvel, cam_tvel, K_fullimg = get_camera_static(L_id, W, H)
            data = {
                "kp2d":        p_kp2d,
                "bbx_xys":     torch.from_numpy(bbx_xys_np).float(),
                "K_fullimg":   K_fullimg,
                "cam_angvel":  cam_angvel,
                "cam_tvel":    cam_tvel,
                "R_w2c":       R_w2c,
                "f_imgseq":    f_imgseq,
                "has_text":    torch.tensor([False]),
                "mask": {
                    "has_img_mask":   has_img_mask,
                    "has_2d_mask":    get_valid_mask(L_id, L_id),
                    "has_cam_mask":   get_valid_mask(L_id, 0),
                    "has_audio_mask": get_valid_mask(L_id, 0),
                    "has_music_mask": get_valid_mask(L_id, 0),
                },
                "length": torch.tensor(L_id),
                "meta":   [{"mode": "default"}],
            }
            print(f"  -> GEM id={pid}", flush=True)
            pred = run_inference(models.gem, data, static_cam=True)
            pred["frame_indices"] = frame_indices

            bp_incam = pred["body_params_incam"]
            with open(pkl_path, "wb") as f:
                _pickle.dump({
                    "track_id":     pid,
                    "frame_indices": frame_indices,
                    "body_params":  {k: v.cpu().numpy() for k, v in bp_incam.items()},
                }, f)
            print(f"  [OK] id={pid} → {os.path.basename(pkl_path)}", flush=True)
    finally:
        os.chdir(orig_dir)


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


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _resize_first_dim(arr, n):
    if arr.shape[0] == n:
        return arr
    if arr.shape[0] > n:
        return arr[:n]
    if arr.shape[0] == 0:
        return np.zeros((n, *arr.shape[1:]), dtype=arr.dtype)
    pad = np.repeat(arr[-1:], n - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _ensure_2d(arr, n, dim, default_value=0.0):
    if arr is None:
        return np.full((n, dim), default_value, dtype=np.float32)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((n, dim), float(arr), dtype=np.float32)

    if arr.ndim == 1:
        if arr.size == dim:
            arr = arr.reshape(1, dim)
        elif arr.size % dim == 0:
            arr = arr.reshape(-1, dim)
        else:
            padded = np.zeros((dim,), dtype=np.float32)
            padded[: min(dim, arr.size)] = arr[:dim]
            arr = padded.reshape(1, dim)
    else:
        arr = arr.reshape(arr.shape[0], -1)

    arr = _resize_first_dim(arr, n)
    if arr.shape[1] < dim:
        pad = np.zeros((arr.shape[0], dim - arr.shape[1]), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    return arr[:, :dim].astype(np.float32)


def _normalize_body_pose(body_pose, n):
    if body_pose is None:
        return np.zeros((n, 0), dtype=np.float32)

    arr = np.asarray(body_pose, dtype=np.float32)
    if arr.ndim == 0:
        return np.zeros((n, 0), dtype=np.float32)

    if arr.ndim == 1:
        if arr.size % 3 == 0:
            arr = arr.reshape(1, -1)
        else:
            return np.zeros((n, 0), dtype=np.float32)
    elif arr.ndim == 2:
        pass
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        arr = arr.reshape(arr.shape[0], -1)
    else:
        arr = arr.reshape(arr.shape[0], -1)

    arr = _resize_first_dim(arr, n)
    return arr.astype(np.float32)


def axis_angle_to_rotmat(axis_angle):
    axis_angle = torch.as_tensor(axis_angle, dtype=torch.float32)
    try:
        from pytorch3d.transforms import axis_angle_to_matrix

        return axis_angle_to_matrix(axis_angle)
    except ImportError:
        pass

    from scipy.spatial.transform import Rotation

    shape = axis_angle.shape[:-1]
    aa_np = axis_angle.detach().cpu().numpy().reshape(-1, 3)
    rot_np = Rotation.from_rotvec(aa_np).as_matrix().astype(np.float32)
    rot = torch.from_numpy(rot_np).reshape(*shape, 3, 3)
    return rot


def _compose_aa55(global_orient, body_pose):
    n = global_orient.shape[0]
    body_pose = _normalize_body_pose(body_pose, n)

    aa55 = np.zeros((n, 55, 3), dtype=np.float32)
    aa55[:, 0] = global_orient[:, :3]

    n_body_joints = min(body_pose.shape[1] // 3, 54)
    if n_body_joints > 0:
        aa55[:, 1 : 1 + n_body_joints] = body_pose[:, : n_body_joints * 3].reshape(n, n_body_joints, 3)

    return aa55


def _build_spec_calib(focal):
    spec_entry = {"pitch": 0.0, "roll": 0.0, "focal_length": float(focal)}
    spec_calib = {idx: dict(spec_entry) for idx in range(32)}
    spec_calib["first_frame"] = dict(spec_entry)
    spec_calib["avg_focal_length"] = float(focal)
    spec_calib["min_focal_length"] = float(focal)
    spec_calib["max_focal_length"] = float(focal)
    spec_calib["std_focal_length"] = 0.0
    spec_calib["median_focal_length"] = float(focal)
    return spec_calib


def _discover_chunk_output_dirs(chunk_dir, chunk_name):
    candidates = {
        Path(chunk_dir),
        Path(chunk_dir) / chunk_name,
        Path(chunk_dir) / f"{chunk_name}_mix",
        GENMO_ROOT / "outputs" / chunk_name,
        GENMO_ROOT / "outputs" / f"{chunk_name}_mix",
    }

    for path in Path(chunk_dir).glob("*"):
        if path.is_dir() and chunk_name in path.name:
            candidates.add(path)

    return sorted([p for p in candidates if p.exists() and p.is_dir()])


def _load_bbox_by_frame(output_dirs, chunk_frame_count):
    bbox_paths = []
    for out_dir in output_dirs:
        bbox_paths.extend(sorted(out_dir.glob("**/bbx.pt")))

    for bbox_path in bbox_paths:
        try:
            bbx_xys = _to_numpy(torch.load(bbox_path, map_location="cpu")).astype(np.float32)
            if bbx_xys.ndim != 2 or bbx_xys.shape[1] < 3:
                continue

            bbx_xys = bbx_xys[:chunk_frame_count]
            bbox_by_frame = {}
            for idx, row in enumerate(bbx_xys):
                cx, cy, size = float(row[0]), float(row[1]), float(row[2])
                half = size / 2.0
                bbox_by_frame[idx] = np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)
            return bbox_by_frame
        except Exception:
            continue

    return {}


def _extract_intrinsics_from_kfullimg(smpl_data, default_focal, default_center):
    k_fullimg = smpl_data.get("K_fullimg") if isinstance(smpl_data, dict) else None
    k_fullimg = _to_numpy(k_fullimg)
    if k_fullimg is None:
        return float(default_focal), np.array(default_center, dtype=np.float32)

    k_fullimg = np.asarray(k_fullimg, dtype=np.float32)
    if k_fullimg.ndim == 2:
        k0 = k_fullimg
    elif k_fullimg.ndim == 3:
        if k_fullimg.shape[0] == 0:
            return float(default_focal), np.array(default_center, dtype=np.float32)
        k0 = k_fullimg[0]
    else:
        return float(default_focal), np.array(default_center, dtype=np.float32)

    fx = float(k0[0, 0])
    fy = float(k0[1, 1])
    cx = float(k0[0, 2])
    cy = float(k0[1, 2])
    focal = float((fx + fy) / 2.0)
    center = np.array([cx, cy], dtype=np.float32)
    return focal, center


def _build_identity_camera(chunk_frame_count, focal, center):
    pred_cam_r = np.tile(np.eye(3, dtype=np.float32), (chunk_frame_count, 1, 1))
    pred_cam_t = np.zeros((chunk_frame_count, 3), dtype=np.float32)
    return {
        "pred_cam_R": pred_cam_r,
        "pred_cam_T": pred_cam_t,
        "img_focal": float(focal),
        "img_center": np.asarray(center, dtype=np.float32).reshape(2),
    }

def _build_camera_from_R_t(R_c2w, t_c2w, chunk_frame_count, focal, center):
    """
    Build the camera dict from a fixed R_c2w (3,3) and t_c2w (3,) read from the pkl.
    The camera is static (same pose every frame), as assumed by demo_smpl_hpe.py.
    pred_cam_R here means R_c2w (camera→world rotation), stored broadcast across frames.
    """
    R = np.tile(R_c2w[None].astype(np.float32), (chunk_frame_count, 1, 1))  # (N, 3, 3)
    T = np.tile(t_c2w[None].astype(np.float32), (chunk_frame_count, 1))     # (N, 3)
    return {
        "pred_cam_R": R,
        "pred_cam_T": T,
        "img_focal":  float(focal),
        "img_center": np.asarray(center, dtype=np.float32).reshape(2),
    }


def _build_camera_world(camera, world_translations, r_is_c2w=False):
    """
    r_is_c2w=True  → pred_cam_R is already R_c2w (camera→world); pred_cam_T is t_c2w (camera origin in world).
    r_is_c2w=False → legacy: pred_cam_R is R_wc, pred_cam_T is t_wc.
    """
    if r_is_c2w:
        rwc = np.asarray(camera["pred_cam_R"], dtype=np.float32)  # (N, 3, 3) c2w rotation
        twc = np.asarray(camera["pred_cam_T"], dtype=np.float32)  # (N, 3)    camera origin
        rcw = np.transpose(rwc, (0, 2, 1))
        tcw = -(rcw @ twc[..., None])[..., 0]
    else:
        rwc = np.asarray(camera["pred_cam_R"], dtype=np.float32)
        twc = np.asarray(camera["pred_cam_T"], dtype=np.float32)
        rcw = np.transpose(rwc, (0, 2, 1))
        tcw = -(rcw @ twc[..., None])[..., 0]

    location_groups = [twc]
    if world_translations:
        location_groups.extend(world_translations)
    locations = np.concatenate(location_groups, axis=0) if location_groups else np.zeros((0, 3), dtype=np.float32)

    if len(locations) == 0:
        viz_scale, viz_center = 1.0, [0.0, 0.0, 0.0]
    else:
        x_vals, z_vals = locations[:, 0], locations[:, 2]
        viz_scale = float(max(x_vals.max() - x_vals.min(), z_vals.max() - z_vals.min(), 1.0))
        viz_center = [float((x_vals.max() + x_vals.min()) / 2.0), 0.0, float((z_vals.max() + z_vals.min()) / 2.0)]

    return {
        "pred_cam_R": rwc, "pred_cam_T": twc,
        "Rwc": rwc, "Twc": twc,
        "Rcw": rcw, "Tcw": tcw,
        "img_focal": float(camera["img_focal"]),
        "img_center": np.asarray(camera["img_center"], dtype=np.float32).reshape(2),
        "viz_scale": viz_scale, "viz_center": viz_center,
    }


def _build_people_from_world_results(raw_pkls, chunk_frame_count, bbox_by_frame, frame_stride=1):
    people = {}
    world_translations = []
    # Collect per-pkl camera data; all persons share the same camera for a given chunk.
    camera_R_c2w = None  # (3, 3) — first valid R_c2w found across all pkl files
    camera_t_c2w = None  # (3,)

    for default_pid, pkl_path in enumerate(sorted(raw_pkls)):
        raw = _safe_load(pkl_path)
        # frame_indices are in chunk-video frame space (at target_fps if downsampled).
        # Multiply by frame_stride to map back to source-fps frame space.
        frame_indices = np.asarray(raw.get("frame_indices", []), dtype=np.int64).reshape(-1)
        if frame_stride > 1:
            frame_indices = frame_indices * frame_stride
        body_params = raw.get("body_params", {})

        if frame_indices.size == 0:
            continue

        # --- camera: read from pkl (saved by demo_smpl_hpe.py) ---
        if camera_R_c2w is None:
            r = raw.get("R_c2w")
            t = raw.get("t_c2w")
            if r is not None and t is not None:
                camera_R_c2w = np.asarray(r, dtype=np.float32).reshape(3, 3)
                camera_t_c2w = np.asarray(t, dtype=np.float32).reshape(3)

        # --- joints_world: apply SMPLX_TO_25 mapping ---
        joints_world_raw = raw.get("joints_world")
        joints_world_arr = None
        if joints_world_raw is not None:
            jw = np.asarray(joints_world_raw, dtype=np.float32)
            if jw.ndim == 3:  # (T, J, 3)
                joints_world_arr = _map_smplx_to_25(jw)  # (T, 25, 3)

        global_orient = _ensure_2d(_to_numpy(body_params.get("global_orient")), len(frame_indices), 3)
        body_pose = _normalize_body_pose(_to_numpy(body_params.get("body_pose")), len(frame_indices))
        betas = _ensure_2d(_to_numpy(body_params.get("betas")), len(frame_indices), 10)
        transl = _ensure_2d(_to_numpy(body_params.get("transl")), len(frame_indices), 3)

        frame_mask = (frame_indices >= 0) & (frame_indices < chunk_frame_count)
        if not frame_mask.any():
            continue

        frame_indices = frame_indices[frame_mask]
        global_orient = global_orient[frame_mask]
        body_pose = body_pose[frame_mask]
        betas = betas[frame_mask]
        transl = transl[frame_mask]
        if joints_world_arr is not None:
            joints_world_arr = joints_world_arr[frame_mask]

        order = np.argsort(frame_indices)
        frame_indices = frame_indices[order]
        global_orient = global_orient[order]
        body_pose = body_pose[order]
        betas = betas[order]
        transl = transl[order]
        if joints_world_arr is not None:
            joints_world_arr = joints_world_arr[order]

        pid_text = Path(pkl_path).stem.split("_id_")[-1]
        try:
            pid = int(pid_text)
        except ValueError:
            pid = int(default_pid)

        aa55_world = _compose_aa55(global_orient, body_pose)
        aa55_cam = aa55_world.copy()
        rotmat55 = axis_angle_to_rotmat(torch.from_numpy(aa55_cam)).cpu().numpy().astype(np.float32)
        pose_cam_25 = np.concatenate(
            [aa55_cam[:, :24].reshape(len(frame_indices), 24 * 3), np.zeros((len(frame_indices), 3), dtype=np.float32)],
            axis=1,
        )

        bboxes = np.zeros((len(frame_indices), 4), dtype=np.float32)
        detected = np.ones(len(frame_indices), dtype=bool)
        for idx, frame_idx in enumerate(frame_indices):
            bbox = bbox_by_frame.get(int(frame_idx))
            if bbox is not None:
                bboxes[idx] = bbox

        world_translations.append(transl.astype(np.float32))

        people[int(pid)] = {
            "track_id": int(pid),
            "bbox_format": "x1y1x2y2",
            "frames": frame_indices.astype(np.int64),
            "bboxes": bboxes,
            "detected": detected,
            "joints_world": joints_world_arr,   # (T, 25, 3) or None
            "smplx_pose": rotmat55[:, :22].astype(np.float32),
            "smplx_transl": transl.astype(np.float32),
            "smplx_betas": betas.astype(np.float32),
            "smplx_cam": {
                "rotmat": rotmat55.astype(np.float32),
                "pose": pose_cam_25.astype(np.float32),
                "shape": betas.astype(np.float32),
                "trans": transl.astype(np.float32),
                "contact": np.zeros((len(frame_indices), 6), dtype=bool),
                "static_conf_logits": np.zeros((len(frame_indices), 6), dtype=np.float32),
            },
            "smplx_world": {
                "pose": aa55_world.reshape(len(frame_indices), 55 * 3).astype(np.float32),
                "shape": betas.astype(np.float32),
                "trans": transl.astype(np.float32),
            },
        }

    return people, world_translations, camera_R_c2w, camera_t_c2w


def _build_people_from_smpl_params(smpl_data, chunk_frame_count, bbox_by_frame):
    bp_cam = smpl_data.get("body_params_incam", {})
    bp_world = smpl_data.get("body_params_global", bp_cam)

    transl_cam_raw = _to_numpy(bp_cam.get("transl"))
    transl_world_raw = _to_numpy(bp_world.get("transl"))

    n_candidates = [chunk_frame_count]
    if transl_cam_raw is not None:
        n_candidates.append(np.asarray(transl_cam_raw).reshape(-1, 3).shape[0])
    if transl_world_raw is not None:
        n_candidates.append(np.asarray(transl_world_raw).reshape(-1, 3).shape[0])

    n = int(min(n_candidates))
    if n <= 0:
        return {}, []

    global_orient_cam = _ensure_2d(_to_numpy(bp_cam.get("global_orient")), n, 3)
    body_pose_cam = _normalize_body_pose(_to_numpy(bp_cam.get("body_pose")), n)
    betas_cam = _ensure_2d(_to_numpy(bp_cam.get("betas")), n, 10)
    transl_cam = _ensure_2d(transl_cam_raw, n, 3)

    global_orient_world = _ensure_2d(_to_numpy(bp_world.get("global_orient")), n, 3)
    body_pose_world = _normalize_body_pose(_to_numpy(bp_world.get("body_pose")), n)
    betas_world = _ensure_2d(_to_numpy(bp_world.get("betas")), n, 10)
    transl_world = _ensure_2d(transl_world_raw, n, 3)

    aa55_cam = _compose_aa55(global_orient_cam, body_pose_cam)
    aa55_world = _compose_aa55(global_orient_world, body_pose_world)

    rotmat55_cam = axis_angle_to_rotmat(torch.from_numpy(aa55_cam)).cpu().numpy().astype(np.float32)
    pose_cam_25 = np.concatenate(
        [aa55_cam[:, :24].reshape(n, 24 * 3), np.zeros((n, 3), dtype=np.float32)],
        axis=1,
    )

    frames = np.arange(n, dtype=np.int64)
    bboxes = np.zeros((n, 4), dtype=np.float32)
    detected = np.ones(n, dtype=bool)

    for idx in range(n):
        bbox = bbox_by_frame.get(int(idx))
        if bbox is not None:
            bboxes[idx] = bbox

    people = {
        0: {
            "track_id": 0,
            "bbox_format": "x1y1x2y2",
            "frames": frames,
            "bboxes": bboxes,
            "detected": detected,
            "smplx_pose": rotmat55_cam[:, :22].astype(np.float32),
            "smplx_transl": transl_cam.astype(np.float32),
            "smplx_betas": betas_world.astype(np.float32),
            "smplx_cam": {
                "rotmat": rotmat55_cam.astype(np.float32),
                "pose": pose_cam_25.astype(np.float32),
                "shape": betas_cam.astype(np.float32),
                "trans": transl_cam.astype(np.float32),
                "contact": np.zeros((n, 6), dtype=bool),
                "static_conf_logits": np.zeros((n, 6), dtype=np.float32),
            },
            "smplx_world": {
                "pose": aa55_world.reshape(n, 55 * 3).astype(np.float32),
                "shape": betas_world.astype(np.float32),
                "trans": transl_world.astype(np.float32),
            },
        }
    }

    return people, [transl_world.astype(np.float32)]


def _collect_output_artifacts(chunk_dir, chunk_name):
    output_dirs = _discover_chunk_output_dirs(chunk_dir, chunk_name)

    world_results = []
    smpl_params = []
    for out_dir in output_dirs:
        world_results.extend(sorted(out_dir.glob("**/world_results_id_*.pkl")))
        smpl_params.extend(sorted(out_dir.glob("**/smpl_params.pt")))

    return {
        "output_dirs": output_dirs,
        "world_results": sorted(set(world_results)),
        "smpl_params": sorted(set(smpl_params)),
    }


def build_chunk_results(chunk_dir, chunk_video_path, frame_offset, chunk_frame_count, frame_stride=1):
    chunk_name = Path(chunk_video_path).stem
    artifacts = _collect_output_artifacts(chunk_dir, chunk_name)

    output_dirs = artifacts["output_dirs"]
    raw_pkls = [str(p) for p in artifacts["world_results"]]
    smpl_paths = [str(p) for p in artifacts["smpl_params"]]

    bbox_by_frame = _load_bbox_by_frame(output_dirs, chunk_frame_count)

    width, height = get_video_size(chunk_video_path)
    default_focal = float(max(width, height))
    default_center = [float(width) / 2.0, float(height) / 2.0]

    if raw_pkls:
        people, world_translations, R_c2w, t_c2w = _build_people_from_world_results(
            raw_pkls, chunk_frame_count, bbox_by_frame, frame_stride=frame_stride,
        )
        focal = default_focal
        center = np.asarray(default_center, dtype=np.float32)

        if R_c2w is not None and t_c2w is not None:
            camera = _build_camera_from_R_t(R_c2w, t_c2w, chunk_frame_count, focal, center)
            r_is_c2w = True
        else:
            camera = _build_identity_camera(chunk_frame_count, focal, center)
            r_is_c2w = False
    elif smpl_paths:
        smpl_data = torch.load(smpl_paths[0], map_location="cpu")
        focal, center = _extract_intrinsics_from_kfullimg(
            smpl_data,
            default_focal=default_focal,
            default_center=default_center,
        )
        people, world_translations = _build_people_from_smpl_params(
            smpl_data,
            chunk_frame_count,
            bbox_by_frame,
        )
        camera = _build_identity_camera(chunk_frame_count, focal, center)
        r_is_c2w = False
    else:
        searched = "\n".join([str(p) for p in output_dirs])
        raise FileNotFoundError(
            "Could not find GENMO chunk outputs. Expected either world_results_id_*.pkl "
            f"or smpl_params.pt under:\n{searched}"
        )

    return {
        "camera": camera,
        "people": people,
        "timings": {},
        "has_tracks": bool(people),
        "has_hps_cam": bool(people),
        "has_hps_world": bool(people),
        "has_slam": True,
        "has_hands": False,
        "has_2d_kpts": False,
        "has_post_opt": False,
        "spec_calib": _build_spec_calib(camera["img_focal"]),
        "contact_joint_ids": PROMPTHMR_CONTACT_JOINT_IDS,
        "camera_world": _build_camera_world(camera, world_translations, r_is_c2w=r_is_c2w),
        "start_frame": int(frame_offset),
        "end_frame": int(frame_offset + chunk_frame_count - 1),
    }

def build_world4d_from_chunk(chunk_results, fps=None, video_path=None, camera_idx=0):
    """Convert chunk results to PromptHMR world4d_fused format, keyed by global frame index."""
    people       = chunk_results["people"]
    camera_world = chunk_results["camera_world"]
    frame_offset = chunk_results["start_frame"]

    focal = float(camera_world["img_focal"])
    cx, cy = camera_world["img_center"]
    K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    # chunk-local frame index → [(pid, array_index), ...]
    frame_to_people: dict = {}
    for pid, person in people.items():
        for i, fi in enumerate(person["frames"]):
            frame_to_people.setdefault(int(fi), []).append((pid, i))

    world4d = {}
    for chunk_fi in sorted(frame_to_people.keys()):
        global_fi = frame_offset + chunk_fi
        relative_ts = float(global_fi) / fps if fps else float(global_fi)

        # 4×4 camera-to-world for this frame (static camera → same every frame)
        Rwc = camera_world["Rwc"][chunk_fi].astype(np.float32)  # (3,3)
        Twc = camera_world["Twc"][chunk_fi].astype(np.float32)  # (3,)
        cam_4x4 = np.eye(4, dtype=np.float32)
        cam_4x4[:3, :3] = Rwc
        cam_4x4[:3, 3]  = Twc

        joints_list, trans_list, track_ids, camera_data = [], [], [], []

        for pid, i in frame_to_people[chunk_fi]:
            person = people[pid]
            track_ids.append(int(pid))

            # joints_world: already in 25-joint format (mapped in _build_people_from_world_results)
            jw = person.get("joints_world")
            joints_25 = jw[i].astype(np.float32) if jw is not None else np.zeros((25, 3), np.float32)
            joints_list.append(joints_25)

            # trans_world: pelvis (joint index 8, mapped from SMPL-X joint 0) in world frame.
            # smplx_world["trans"] is the incam translation — do NOT use it here.
            trans = joints_25[8].copy()   # (3,) pelvis world position
            trans_list.append(trans)

            camera_data.append([{
                "joints_world":  joints_25,
                "trans_world":   trans,
                "camera":        cam_4x4,
                "K":             K,
                "og_rgb_frame":  int(global_fi),
                "og_video_path": video_path,
                "camera_idx":    camera_idx,
            }])

        N = len(track_ids)
        world4d[global_fi] = {
            "joints_world":             torch.from_numpy(np.stack(joints_list)),   # (N, 25, 3)
            "trans_world":              torch.from_numpy(np.stack(trans_list)),    # (N, 3)
            "track_id":                 torch.tensor(track_ids, dtype=torch.long),
            "num_cameras":              torch.ones(N, dtype=torch.long),
            "cluster_id":               torch.zeros(N, dtype=torch.long),
            "camera_data":              camera_data,
            "relative_timestamp":       relative_ts,
            "global_timestamp":         relative_ts,
            "global_time_start":        0.0,
            "phmrworld_to_tennisworld": np.eye(4, dtype=np.float32),
        }

    return world4d



def _prune_genmo_outputs(chunk_name):
    outputs_root = GENMO_ROOT / "outputs"
    if not outputs_root.is_dir():
        return

    for candidate in [outputs_root / chunk_name, outputs_root / f"{chunk_name}_mix"]:
        if candidate.is_dir():
            shutil.rmtree(candidate)


def run_integrated_pipeline(
    video_name,
    session_id=None,
    num_people=1,
    raw_path=None,
    output_root=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    overlap=DEFAULT_OVERLAP,
    ckpt_path=None,
    hmr2_ckpt=None,
    demo_variant="auto",
    force=False,
    keep_chunk_artifacts=False,
    continue_on_chunk_error=False,
    gpu=None,
    target_fps=None,
    max_frames=None,
):
    source = resolve_source(video_name, raw_path=raw_path, session_id=session_id)
    if not source:
        raise FileNotFoundError(f"Could not find source video for {video_name}")

    _ensure_genmo_body_model_assets()
    _ensure_genmo_smplx_assets()

    video_results_dir = output_root or os.path.join(str(GENMO_RESULTS_ROOT), video_name)
    os.makedirs(video_results_dir, exist_ok=True)

    if force:
        print(f"Clearing existing outputs in {video_results_dir}")
        _clear_video_outputs(video_results_dir)

    total_frames, fps = get_video_info(source)
    resolved_hmr2_ckpt, hmr2_candidates = resolve_hmr2_ckpt(hmr2_ckpt)
    if resolved_hmr2_ckpt is None:
        available = _available_hmr2_ckpts()
        available_text = "\n".join([str(p) for p in available]) if available else "(none found)"
        searched_text = "\n".join(hmr2_candidates)
        raise FileNotFoundError(
            "HMR2 checkpoint not found. "
            "Pass --hmr2_ckpt <path> or set GENMO_HMR2_CKPT in genmo/config.env.\n"
            f"Searched candidates:\n{searched_text}\n\n"
            f"Available ckpts in {_default_hmr2_dir()}:\n{available_text}"
        )

    # Frame stride: how many source frames correspond to one target frame.
    # When target_fps < source fps, we downsample the chunk video via ffmpeg.
    frame_stride = 1
    if target_fps is not None and target_fps < fps:
        frame_stride = max(1, round(fps / target_fps))
        print(f"[run_bench] target_fps={target_fps} (source={fps:.1f}fps) → frame_stride={frame_stride}")

    # Apply max_frames limit (in source frame space).
    if max_frames is not None and max_frames < total_frames:
        print(f"[run_bench] Limiting to first {max_frames} frames (of {total_frames})")
        total_frames = max_frames

    step = chunk_size - overlap
    if step <= 0:
        raise ValueError(f"Invalid chunking config: chunk_size={chunk_size}, overlap={overlap}")

    num_chunks = int(np.ceil((total_frames - overlap) / step)) if total_frames > overlap else 1
    print(f"\nProcessing Video: {video_name} ({num_chunks} total chunks expected)")

    # Load models once before the chunk loop to avoid ~72s reload per chunk.
    preferred = _pick_demo_variant(ckpt_path, demo_variant=demo_variant)
    genmo_models = None
    if preferred == "hpe":
        print("[run_bench] Pre-loading GENMO models for in-process inference …", flush=True)
        genmo_models = _load_genmo_models(ckpt_path or "", resolved_hmr2_ckpt)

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
            target_fps=target_fps,
        )

        try:
            print(f"\n>>> Running GENMO for {chunk_id} | Global Offset: {frame_offset}")
            if genmo_models is not None:
                _run_genmo_chunk_inprocess(
                    chunk_video=chunk_video_path,
                    chunk_dir=chunk_dir,
                    num_people=num_people,
                    models=genmo_models,
                )
            else:
                _run_genmo_chunk(
                    chunk_dir=chunk_dir,
                    chunk_video=chunk_video_path,
                    chunk_name=chunk_name,
                    num_people=num_people,
                    ckpt_path=ckpt_path,
                    hmr2_ckpt=resolved_hmr2_ckpt,
                    demo_variant=demo_variant,
                    gpu=gpu,
                )

            print(f"    >>> Building chunk results {chunk_results_path}")
            chunk_results = build_chunk_results(
                chunk_dir=chunk_dir,
                chunk_video_path=chunk_video_path,
                frame_offset=frame_offset,
                chunk_frame_count=chunk_frame_count,
                frame_stride=frame_stride,
            )
            _safe_dump(chunk_results, chunk_results_path)


            _prune_genmo_outputs(chunk_name)
            if not keep_chunk_artifacts and os.path.isdir(chunk_dir):
                shutil.rmtree(chunk_dir)

        except Exception as exc:
            failure = {
                "chunk_id": chunk_id,
                "frame_offset": int(frame_offset),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "chunk_dir": chunk_dir,
                "chunk_video": chunk_video_path,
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
                    "Partial artifacts kept for debugging.",
                    file=sys.stderr,
                    flush=True,
                )
                # Write an empty stub pkl so fuse_results.py never sees gaps.
                try:
                    try:
                        _w, _h = get_video_size(chunk_video_path)
                    except Exception:
                        _w, _h = 1920, 1080
                    _focal = float(max(_w, _h))
                    _center = np.asarray([float(_w) / 2.0, float(_h) / 2.0], dtype=np.float32)
                    _cam = _build_identity_camera(chunk_frame_count, _focal, _center)
                    _cam_world = _build_camera_world(_cam, [], r_is_c2w=False)
                    _stub = {
                        "camera": _cam,
                        "people": {},
                        "timings": {},
                        "has_tracks": False,
                        "has_hps_cam": False,
                        "has_hps_world": False,
                        "has_slam": False,
                        "has_hands": False,
                        "has_2d_kpts": False,
                        "has_post_opt": False,
                        "spec_calib": _build_spec_calib(_focal),
                        "contact_joint_ids": PROMPTHMR_CONTACT_JOINT_IDS,
                        "camera_world": _cam_world,
                        "start_frame": int(frame_offset),
                        "end_frame": int(end_frame),
                        "chunk_failed": True,
                        "chunk_error": repr(exc),
                    }
                    _safe_dump(_stub, chunk_results_path)
                    print(
                        f"[run_bench] Wrote empty stub pkl for failed chunk: {chunk_results_path}",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception as stub_exc:
                    print(
                        f"[run_bench] WARNING: could not write stub pkl for {chunk_id}: {stub_exc}",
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
    parser.add_argument("--session", default=None)
    parser.add_argument("--people", type=int, default=1)
    parser.add_argument("--raw_path", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--ckpt_path", default=None)
    parser.add_argument("--hmr2_ckpt", default=None)
    parser.add_argument(
        "--demo_variant",
        choices=["auto", "smpl", "hpe"],
        default="auto",
        help="Which GENMO demo script to run. auto infers from checkpoint name.",
    )
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to use (sets CUDA_VISIBLE_DEVICES for GENMO subprocesses).")
    parser.add_argument(
        "--target_fps", type=float, default=None,
        help="Downsample chunk videos to this fps before processing (e.g. 30 for 60fps source). "
             "Reduces ViTPose/HMR2 frame count and chunk count proportionally.",
    )
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="Stop after processing this many source frames (e.g. 26500 to match PromptHMR coverage).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep_chunk_artifacts", action="store_true")
    parser.add_argument(
        "--continue_on_chunk_error",
        action="store_true",
        help="Continue to later chunks if one chunk fails; write chunk_failures.json.",
    )
    args = parser.parse_args()

    run_integrated_pipeline(
        video_name=args.video,
        session_id=args.session,
        num_people=args.people,
        raw_path=args.raw_path,
        output_root=args.output_root,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        ckpt_path=args.ckpt_path,
        hmr2_ckpt=args.hmr2_ckpt,
        demo_variant=args.demo_variant,
        force=args.force,
        keep_chunk_artifacts=args.keep_chunk_artifacts,
        continue_on_chunk_error=args.continue_on_chunk_error,
        gpu=args.gpu,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
    )


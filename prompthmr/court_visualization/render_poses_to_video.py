"""
Render SMPL-X pose overlays onto RGB video frames for each camera.

Produces per-camera output folders containing JPEG frames (and optionally an
mp4 video).  All projection is done in pure NumPy/OpenCV using the painter's
algorithm — no extra rendering dependencies required.

Example usage (run from the prompthmr/ directory):

    # Fused pkl only – render fused mesh onto each camera view
    python court_visualization/render_poses_to_video.py \\
        --world4d_fused_path temp_frames/march_5/prompthmr_calib_video/world4d_fused.pkl \\
        --output_dir         render_output/march_5 \\
        --center_frame 50 \\
        --snippet_size 100

    # With per-camera SMPL-X meshes and explicit video paths
    python court_visualization/render_poses_to_video.py \\
        --world4d_fused_path  temp_frames/march_5/prompthmr_calib_video/world4d_fused.pkl \\
        --world4d_cam_paths   results/cam1_folder/cam1_file/world_fuse.pkl \\
                              results/cam2_folder/cam2_file/world_fuse.pkl \\
        --video_paths         /path/to/cam1_video.MOV /path/to/cam2_video.MOV \\
        --output_dir          render_output/march_5 \\
        --center_frame 50 \\
        --snippet_size 100 \\
        --save_video

    WHAM:

    python court_visualization/render_poses_to_video.py \
        --world4d_fused_path temp_frames/march_5/wham_calibration_test/10_16_2025_16_00_court5/world4d_fused.pkl \
        --world4d_cam_paths temp_frames/march_5/wham_calibration_test/10_16_2025_16_00_court5/w1_aligned.pkl \
        temp_frames/march_5/wham_calibration_test/10_16_2025_16_00_court5/w2_aligned.pkl \
        --video_paths /Volumes/ilona_seagate/tennis_dataset/full_dataset/10_16_2025_16_00_court5/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021.MOV \
        /Volumes/ilona_seagate/tennis_dataset/full_dataset/10_16_2025_16_00_court5/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583.MOV \
        --center_frame 11100 \
        --snippet_size 100 \
        --output_dir temp_frames/march_11/vis_proj_test \
        --model_type smpl

    PromptHMR:

    python court_visualization/render_poses_to_video.py \
        --world4d_fused_path temp_frames/march_5/prompthmr_calib_video/world4d_fused.pkl \
        --world4d_cam_paths temp_frames/march_5/prompthmr_calib_video/w1_aligned.pkl \
        temp_frames/march_5/prompthmr_calib_video/w2_aligned.pkl \
        --video_paths /Volumes/ilona_seagate/tennis_dataset/full_dataset/10_16_2025_16_00_court5/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021.MOV \
        /Volumes/ilona_seagate/tennis_dataset/full_dataset/10_16_2025_16_00_court5/10_16_2025_16_48_33_000_court5_E_1_17_38_10_583.MOV \
        --center_frame 11100 \
        --snippet_size 100 \
        --output_dir temp_frames/march_11/vis_proj_test \
        --model_type smplx
"""

import sys
import os
from collections import defaultdict
from typing import Optional

import cv2
import numpy as np
import torch
import joblib
import tyro
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers: project + rasterise
# ---------------------------------------------------------------------------

def project_verts_to_image(
    verts_world: np.ndarray,
    c2w: np.ndarray,
    K_calib: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project world-space vertices into pixel coordinates.

    Parameters
    ----------
    verts_world : (V, 3) float32  –  vertices in court/world coordinates
    c2w         : (4, 4) float64  –  camera-to-world matrix
    K_calib     : (3, 3) float64  –  camera intrinsic matrix

    Returns
    -------
    pts_2d : (V, 2) float32  –  pixel coordinates (x, y)
    depth  : (V,)  float32  –  depth along camera Z axis
    """
    c2w     = np.asarray(c2w,     dtype=np.float64)
    K_calib = np.asarray(K_calib, dtype=np.float64)
    verts   = np.asarray(verts_world, dtype=np.float64)

    R_c2w = c2w[:3, :3]
    t_c2w = c2w[:3, 3]
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w

    X_cam  = (R_w2c @ verts.T).T + t_w2c         # (V, 3)
    depth  = X_cam[:, 2].astype(np.float32)

    X_h    = (K_calib @ X_cam.T).T               # (V, 3)
    # avoid division by zero
    z      = np.where(np.abs(X_h[:, 2]) > 1e-8, X_h[:, 2], 1e-8)
    pts_2d = (X_h[:, :2] / z[:, None]).astype(np.float32)
    return pts_2d, depth


def render_mesh_overlay(
    bg_img: np.ndarray,
    verts_2d: np.ndarray,
    depth: np.ndarray,
    faces: np.ndarray,
    color_rgb: tuple,
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Render a mesh as a semi-transparent coloured overlay on *bg_img* (BGR).

    Uses the painter's algorithm: back-facing and behind-camera triangles are
    discarded, the rest are sorted back-to-front and painted with cv2.fillPoly,
    then alpha-blended onto the background.

    Parameters
    ----------
    bg_img   : (H, W, 3) uint8 BGR
    verts_2d : (V, 2) float32  pixel coords
    depth    : (V,)  float32
    faces    : (F, 3) int32
    color_rgb: 3-tuple of uint8  (R, G, B)
    alpha    : overlay opacity  (0 = transparent, 1 = opaque)

    Returns
    -------
    (H, W, 3) uint8 BGR
    """
    overlay   = bg_img.copy()
    color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))

    d0 = depth[faces[:, 0]]
    d1 = depth[faces[:, 1]]
    d2 = depth[faces[:, 2]]
    mean_depth = (d0 + d1 + d2) / 3.0

    # discard triangles that are behind the camera
    front = (d0 > 0) & (d1 > 0) & (d2 > 0)

    # back-face cull via 2-D cross product
    # (image y-axis points down, so a CCW face in world → CW in image)
    v0 = verts_2d[faces[:, 0]]
    v1 = verts_2d[faces[:, 1]]
    v2 = verts_2d[faces[:, 2]]
    ex = v1 - v0
    ey = v2 - v0
    cross_z = ex[:, 0] * ey[:, 1] - ex[:, 1] * ey[:, 0]
    facing = cross_z < 0   # CW in image == front-facing

    visible        = front & facing
    visible_faces  = faces[visible]
    visible_depth  = mean_depth[visible]

    if len(visible_faces) == 0:
        return bg_img.copy()

    # painter's algorithm: sort back-to-front
    order    = np.argsort(-visible_depth)
    pts_int  = verts_2d.astype(np.int32)

    for fi in order:
        tri = pts_int[visible_faces[fi]]   # (3, 2)
        cv2.fillPoly(overlay, [tri], color_bgr)

    return cv2.addWeighted(overlay, alpha, bg_img, 1.0 - alpha, 0)


# ---------------------------------------------------------------------------
# Video I/O helpers (same semantics as tennis_court_viser.py)
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = ('.MOV', '.mp4', '.mov', '.MP4', '.avi')

CAM_COLORS = [
    (0,   210, 210),   # teal-cyan   cam1
    (255, 140,   0),   # orange      cam2
    (50,  205,  50),   # lime        cam3
    (220,   0, 220),   # magenta     cam4
    (220, 180,   0),   # gold        cam5
    (255, 100, 150),   # pink        cam6
]
FUSED_COLOR = (180, 100, 255)   # purple


def _resolve_video_path(og_path: str, base_dir: str | None) -> str | None:
    if not og_path:
        return None
    candidates = []
    if base_dir:
        for ext in VIDEO_EXTENSIONS:
            candidates.append(os.path.join(base_dir, og_path + ext))
        candidates.append(os.path.join(base_dir, og_path))
    for ext in VIDEO_EXTENSIONS:
        candidates.append(og_path + ext)
    candidates.append(og_path)
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _extract_video_frames_fullres(
    video_path: str,
    frame_indices: set,
) -> dict:
    """
    Extract specific frames at full resolution.
    Returns {frame_idx: (H, W, 3) uint8 BGR array}.
    """
    frames = {}
    if not os.path.isfile(video_path):
        return frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return frames
    for idx in sorted(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        frames[idx] = frame   # BGR, full resolution
    cap.release()
    return frames


def _detect_num_cameras(frame: dict) -> int:
    return sum(1 for k in frame if k.startswith("camera_") and k[len("camera_"):].isdigit())


def _get_cam_field(frame: dict, field: str, cam_idx: int):
    """
    Read a per-camera field from a frame dict.
    Tries '{field}_{cam_idx}' first (multi-cam fused pkl),
    then '{field}' (single-cam pkl).
    """
    v = frame.get(f"{field}_{cam_idx}")
    if v is None:
        v = frame.get(field)
    return v


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    world4d_fused_path: str,
    output_dir: str,
    center_frame: int = 0,
    snippet_size: int = 100,
    world4d_cam_paths: Optional[list[str]] = None,
    video_paths: Optional[list[str]] = None,
    video_base_dir: Optional[str] = None,
    model_type: str = "smplx",
    alpha: float = 0.6,
    save_video: bool = False,
):
    """
    Render SMPL-X pose overlays onto RGB frames from each camera.

    Parameters
    ----------
    world4d_fused_path:
        Path to the world4d_fused.pkl produced by the two-camera or multi-align
        temporal calibration script.
    output_dir:
        Directory where rendered frames (and optional videos) will be saved.
        Per-camera sub-folders are created automatically.
    center_frame:
        0-based index into the sorted list of frame keys.  The snippet will be
        centred ±(snippet_size//2) around this index.
    snippet_size:
        How many consecutive frames to render (default 100).
    world4d_cam_paths:
        Optional list of per-camera world_fuse.pkl paths (one per camera, in
        camera order).  When supplied, per-camera SMPL-X meshes are rendered in
        camera-specific colours on top of the fused-mesh overlay.
    video_paths:
        Explicit list of video file paths for RGB frames, one per camera in
        camera order.  Takes priority over og_video_path + video_base_dir.
    video_base_dir:
        Fallback base directory prepended to og_video_path_N stored in the pkl
        when resolving video files.  Ignored when video_paths is provided.
    model_type:
        Body model: "smplx" (default, 55-joint) or "smpl" (24-joint).
    alpha:
        Mesh overlay opacity (0 = transparent, 1 = opaque).  Default 0.6.
    save_video:
        If True, compile per-camera JPEG frames into mp4 videos at 30 fps —
        one with pose overlays (cam_N.mp4) and one RGB-only (cam_N_rgb.mp4).
    """
    # ---- path setup ---------------------------------------------------------
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parent    = os.path.abspath(os.path.join(repo_root, ".."))
    for p in (repo_root, parent):
        if p not in sys.path:
            sys.path.insert(0, p)

    # ---- imports that need sys.path -----------------------------------------
    from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
    from prompthmr.data_config import SMPL_PATH, SMPLX_PATH
    from court_visualization.tennis_court_viser import (
        _compute_smplx_verts_court,
        _build_ts_lookup,
        _nearest_frame,
    )

    # ---- device -------------------------------------------------------------
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # ---- body model ---------------------------------------------------------
    if model_type == "smpl":
        from prompt_hmr.smpl_family import SMPL as Body_Layer
        body_model = Body_Layer(SMPL_PATH).to(device)
    else:
        from prompt_hmr.smpl_family import SMPLX as Body_Layer
        body_model = Body_Layer(SMPLX_PATH).to(device)

    faces = body_model.faces   # (F, 3) int32 / uint32 numpy array
    if not isinstance(faces, np.ndarray):
        faces = np.array(faces)
    faces = faces.astype(np.int32)

    # ---- load fused pkl -----------------------------------------------------
    print(f"Loading {world4d_fused_path} …")
    world4d_fused = joblib.load(world4d_fused_path)
    print(f"  {len(world4d_fused)} total frames in file.")

    all_keys = sorted(world4d_fused.keys())
    if not (0 <= center_frame < len(all_keys)):
        center_frame = len(all_keys) // 2
        print(f"center_frame out of range – using {center_frame} (middle).")

    half  = snippet_size // 2
    start = max(0, center_frame - half)
    end   = min(len(all_keys), start + snippet_size)
    if end - start < snippet_size:
        start = max(0, end - snippet_size)
    snippet_keys = all_keys[start:end]
    print(f"Snippet: frames {snippet_keys[0]} … {snippet_keys[-1]} ({len(snippet_keys)} frames)")

    # ---- detect number of cameras -------------------------------------------
    num_cameras = 0
    for fk in snippet_keys:
        nc = _detect_num_cameras(world4d_fused[fk])
        if nc > 0:
            num_cameras = nc
            break
    num_cameras = max(num_cameras, 1)
    print(f"Detected {num_cameras} camera(s).")

    # ---- load optional per-camera world4d pkls ------------------------------
    world4d_cam_list = None
    cam_ts_lookups: list[dict] = []
    if world4d_cam_paths:
        world4d_cam_list = []
        for p in world4d_cam_paths:
            print(f"Loading per-camera pkl: {p} …")
            wd = joblib.load(p)
            world4d_cam_list.append(wd)
            cam_ts_lookups.append(_build_ts_lookup(wd))

    # ---- pre-compute fused mesh vertices ------------------------------------
    print("Pre-computing fused mesh vertices…")
    for fk in tqdm(snippet_keys):
        frame = world4d_fused[fk]
        frame["_smplx_verts_fused"] = _compute_smplx_verts_court(
            frame, body_model, device, axis_angle_to_matrix
        )

    # ---- pre-compute per-camera mesh vertices (optional) --------------------
    if world4d_cam_list:
        print(f"Pre-computing per-camera mesh vertices ({len(world4d_cam_list)} cameras)…")
        for cam_idx, (cam_wd, ts_lut) in enumerate(zip(world4d_cam_list, cam_ts_lookups)):
            key = f"_smplx_verts_cam{cam_idx + 1}"
            for fk in tqdm(snippet_keys, desc=f"  cam {cam_idx + 1}"):
                frame = world4d_fused[fk]
                target_ts = frame.get("global_timestamp")
                cam_verts = None
                if target_ts is not None:
                    cam_fk = _nearest_frame(ts_lut, float(target_ts))
                    if cam_fk is not None:
                        cam_verts = _compute_smplx_verts_court(
                            cam_wd[cam_fk], body_model, device, axis_angle_to_matrix
                        )
                frame[key] = cam_verts

    # ---- resolve video paths ------------------------------------------------
    cam_resolved: dict[int, str | None] = {}
    if video_paths:
        for c_idx, vp in enumerate(video_paths):
            c = c_idx + 1
            cam_resolved[c] = vp if os.path.isfile(vp) else None
            if cam_resolved[c] is None:
                print(f"  Warning: video_paths[{c_idx}] not found: {vp}")
    else:
        og_path_seen: dict[str, str | None] = {}
        for fk in snippet_keys:
            frame = world4d_fused[fk]
            for c in range(1, num_cameras + 1):
                if c in cam_resolved:
                    continue
                og_path = _get_cam_field(frame, "og_video_path", c)
                if og_path and og_path not in og_path_seen:
                    og_path_seen[og_path] = _resolve_video_path(og_path, video_base_dir)
                if og_path:
                    cam_resolved[c] = og_path_seen.get(og_path)

    for c, rp in cam_resolved.items():
        if rp:
            print(f"  Camera {c}: {rp}")
        else:
            print(f"  Camera {c}: no video found – frames will be black.")

    # ---- extract full-resolution RGB frames ---------------------------------
    print("Extracting full-resolution RGB frames…")
    needed: dict[str, set] = defaultdict(set)
    for fk in snippet_keys:
        frame = world4d_fused[fk]
        for c in range(1, num_cameras + 1):
            resolved = cam_resolved.get(c)
            frame_idx = _get_cam_field(frame, "og_rgb_frame", c)
            if resolved and frame_idx is not None:
                needed[resolved].add(int(frame_idx))

    rgb_cache: dict[tuple, np.ndarray] = {}
    for resolved_path, indices in needed.items():
        print(f"  {os.path.basename(resolved_path)}: {len(indices)} frames")
        frames_dict = _extract_video_frames_fullres(resolved_path, indices)
        for fi, img in frames_dict.items():
            rgb_cache[(resolved_path, fi)] = img
        print(f"    extracted {len(frames_dict)}/{len(indices)} frames")

    # ---- prepare output directories -----------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    for c in range(1, num_cameras + 1):
        os.makedirs(os.path.join(output_dir, f"cam_{c}"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, f"cam_{c}", "rgb"), exist_ok=True)

    # ---- rendering loop -----------------------------------------------------
    print("Rendering…")
    # track frame dimensions per camera for VideoWriter
    cam_img_size: dict[int, tuple[int, int]] = {}   # cam → (W, H)
    # collect output frame paths for video compilation
    cam_frame_paths: dict[int, list[str]] = defaultdict(list)
    cam_rgb_paths:   dict[int, list[str]] = defaultdict(list)

    for fk in tqdm(snippet_keys):
        frame = world4d_fused[fk]
        fused_verts = frame.get("_smplx_verts_fused")   # (N, V, 3) or None

        for c in range(1, num_cameras + 1):
            resolved   = cam_resolved.get(c)
            frame_idx  = _get_cam_field(frame, "og_rgb_frame", c)
            c2w_raw    = _get_cam_field(frame, "camera", c)
            K_raw      = _get_cam_field(frame, "K_calib", c)

            # ---- background image -------------------------------------------
            if resolved and frame_idx is not None:
                bg = rgb_cache.get((resolved, int(frame_idx)))
            else:
                bg = None

            if bg is None:
                # fall back to a black canvas of a fixed size (or previous size)
                if c in cam_img_size:
                    W, H = cam_img_size[c]
                else:
                    W, H = 1280, 720
                bg = np.zeros((H, W, 3), dtype=np.uint8)
            else:
                H, W = bg.shape[:2]
                cam_img_size[c] = (W, H)

            # ---- save original RGB frame ------------------------------------
            rgb_path = os.path.join(output_dir, f"cam_{c}", "rgb", f"frame_{fk:06d}.jpg")
            cv2.imwrite(rgb_path, bg)
            cam_rgb_paths[c].append(rgb_path)

            rendered = bg.copy()

            # ---- overlay fused mesh -----------------------------------------
            if fused_verts is not None and c2w_raw is not None and K_raw is not None:
                c2w = np.asarray(c2w_raw, dtype=np.float64)
                K   = np.asarray(K_raw,   dtype=np.float64)
                N   = fused_verts.shape[0]
                for n in range(N):
                    pts_2d, depth = project_verts_to_image(fused_verts[n], c2w, K)
                    rendered = render_mesh_overlay(
                        rendered, pts_2d, depth, faces, FUSED_COLOR, alpha
                    )

            # ---- overlay per-camera mesh (if available) ---------------------
            if world4d_cam_list:
                cam_verts_key = f"_smplx_verts_cam{c}"
                per_cam_verts = frame.get(cam_verts_key)
                if per_cam_verts is not None and c2w_raw is not None and K_raw is not None:
                    c2w = np.asarray(c2w_raw, dtype=np.float64)
                    K   = np.asarray(K_raw,   dtype=np.float64)
                    color = CAM_COLORS[(c - 1) % len(CAM_COLORS)]
                    N = per_cam_verts.shape[0]
                    for n in range(N):
                        pts_2d, depth = project_verts_to_image(per_cam_verts[n], c2w, K)
                        rendered = render_mesh_overlay(
                            rendered, pts_2d, depth, faces, color, alpha * 0.8
                        )

            # ---- save overlay frame -----------------------------------------
            out_path = os.path.join(output_dir, f"cam_{c}", f"frame_{fk:06d}.jpg")
            cv2.imwrite(out_path, rendered)
            cam_frame_paths[c].append(out_path)

    # ---- compile videos (optional) ------------------------------------------
    if save_video:
        print("Compiling videos…")
        for c in range(1, num_cameras + 1):
            W, H = cam_img_size.get(c, (1280, 720))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            # overlay video
            paths = cam_frame_paths[c]
            if paths:
                vid_path = os.path.join(output_dir, f"cam_{c}", f"cam_{c}.mp4")
                writer = cv2.VideoWriter(vid_path, fourcc, 30.0, (W, H))
                for fp in paths:
                    img = cv2.imread(fp)
                    if img is not None:
                        writer.write(img)
                writer.release()
                print(f"  Saved {vid_path}")

            # rgb video
            rgb_paths = cam_rgb_paths[c]
            if rgb_paths:
                rgb_vid_path = os.path.join(output_dir, f"cam_{c}", f"cam_{c}_rgb.mp4")
                writer = cv2.VideoWriter(rgb_vid_path, fourcc, 30.0, (W, H))
                for fp in rgb_paths:
                    img = cv2.imread(fp)
                    if img is not None:
                        writer.write(img)
                writer.release()
                print(f"  Saved {rgb_vid_path}")

    print(f"Done. Output written to {output_dir}/")


if __name__ == "__main__":
    tyro.cli(main)

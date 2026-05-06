"""
TennisCourtViserVisualizer: interactive Viser visualization of world4d_fused.pkl files
produced by the two-camera or multi-align alignment pipelines.

Shows:
  - Tennis court surface and white line markings (Z-up, court coordinates)
  - Per-camera joint point clouds in distinct colors
  - Per-camera SMPL-X meshes (if per-camera world4d pkl files are supplied)
  - Fused SMPL-X meshes in purple
  - Camera frustums with live RGB thumbnails from the source video
  - Interactive GUI: play/pause, FPS, timestep slider, per-camera visibility toggles
"""

import os
import time
import numpy as np
import torch
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from collections import defaultdict


# ---------------------------------------------------------------------------
# Tennis court geometry constants  (matches FastTennisVisualizer)
# ---------------------------------------------------------------------------

COURT_POINTS = {
    'A': (0.00,  0.00, 0.0),  'B': (0.00,  1.37, 0.0),
    'C': (0.00,  9.60, 0.0),  'D': (0.00, 10.87, 0.0),
    'E': (5.48,  1.37, 0.0),  'F': (5.48,  5.485, 0.0),
    'G': (5.48,  9.60, 0.0),
    'H': (11.88,  1.37, 0.0), 'I': (11.88,  5.485, 0.0),
    'J': (11.88,  9.60, 0.0),
    'K': (18.28,  1.37, 0.0), 'L': (18.28,  5.485, 0.0),
    'M': (18.28,  9.60, 0.0),
    'N': (23.77,  0.00, 0.0), 'O': (23.77,  1.37, 0.0),
    'P': (23.77,  9.60, 0.0), 'Q': (23.77, 10.87, 0.0),
}

WHITE_LINE_PAIRS = [
    ('B', 'O'), ('A', 'N'), ('C', 'P'), ('D', 'Q'),
    ('E', 'G'), ('H', 'J'), ('K', 'M'), ('L', 'F'),
]
PERIMETER_SEQUENCE = ['A', 'D', 'Q', 'N', 'A']

# ---------------------------------------------------------------------------
# Color palette (up to 6 cameras)
# ---------------------------------------------------------------------------

# Per-camera base colors (frustums + darkest mesh shade per camera)
CAM_COLORS = [
    "#00D2D2",  # teal-cyan  cam1
    "#FF8C00",  # orange     cam2
    "#32CD32",  # lime       cam3
    "#DC00DC",  # magenta    cam4
    "#DCB400",  # gold       cam5
    "#FF6496",  # pink       cam6
]

FUSED_COLOR = "#B464FF"  # purple

# Per-camera, per-person hex colors: PERSON_COLORS_BY_CAM[cam_idx][person_idx]
# Each row is 3 shades of that camera's hue (dark → light).
# Cycles with modulo when more than 3 people are visible.
PERSON_COLORS_BY_CAM = [
    ["#00D2D2", "#66E8E8", "#B3F4F4"],  # cam1 teal shades
    ["#FF8C00", "#FFB347", "#FFD9A0"],  # cam2 orange shades
    ["#32CD32", "#7FE67F", "#BEF0BE"],  # cam3 lime shades
    ["#DC00DC", "#EE66EE", "#F5B3F5"],  # cam4 magenta shades
    ["#DCB400", "#EDD15A", "#F5E8A0"],  # cam5 gold shades
    ["#FF6496", "#FFB0C8", "#FFD8E4"],  # cam6 pink shades
]

# Joint-cloud person colors (darkest shade of each camera's hue, cycling by person index)
PERSON_COLORS_JOINTS = [row[0] for row in PERSON_COLORS_BY_CAM]


def _hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

VIDEO_EXTENSIONS = ('.MOV', '.mp4', '.mov', '.MP4', '.avi')

# PromptHMR / WHAM 25-joint OpenPose convention
# Joint 0 = Nose, Joint 8 = Pelvis/MidHip
PHMR_PELVIS_IDX = 8

# Poses whose pelvis/root is more than this many metres above Z=0 are hidden
MAX_POSE_HEIGHT_M = 10.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_wxyz(R_mat: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix → viser wxyz quaternion."""
    q = R.from_matrix(R_mat).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _detect_num_cameras(frame: dict) -> int:
    return sum(1 for k in frame if k.startswith("camera_") and k[len("camera_"):].isdigit())



def _compute_smplx_verts_court(
    frame: dict,
    model,
    device: torch.device,
    axis_angle_to_matrix,
) -> np.ndarray | None:
    """
    Run SMPL or SMPL-X forward pass and return vertices in tennis court coordinates.

    The body_pose slice is inferred from pose shape:
      - 55 joints → SMPL-X (body_pose joints 1:22)
      - 24 joints → SMPL   (body_pose joints 1:24)

    Anchors the mesh pelvis at joints_world[:, 0, :] — the depth-scale-corrected
    pelvis position in court space (see fuse_results.py ray-casting correction).

    Orientation: uses pose_world (global_orient already in court frame) if present,
    otherwise rotates global_orient via phmrworld_to_tennisworld.

    Returns (N, V, 3) float32 numpy array or None if data missing.
    """
    if "pose" not in frame or len(frame.get("track_id", [])) == 0:
        return None

    # ---- pelvis anchor: depth-corrected court position ----------------------
    joints_world = frame.get("joints_world")
    trans_world  = frame.get("trans_world")

    if joints_world is not None:
        jw = joints_world
        if isinstance(jw, torch.Tensor):
            jw = jw.numpy()
        else:
            jw = np.array(jw)
        # PromptHMR/WHAM 25-joint OpenPose convention: joint 8 = Pelvis/MidHip
        # (joint 0 = Nose — do NOT use that as the pelvis anchor)
        pelvis_target = jw[:, PHMR_PELVIS_IDX, :]   # (N, 3) – pelvis in court coords
    elif trans_world is not None:
        tw = trans_world
        if isinstance(tw, torch.Tensor):
            tw = tw.numpy()
        else:
            tw = np.array(tw)
        pelvis_target = tw             # (N, 3) – fallback
    else:
        return None

    # ---- pose: prefer pose_world (court-frame orient) -----------------------
    # pose_world is stored by fuse_results.py in per-camera world4d dicts and
    # has global_orient already rotated to the tennis court coordinate frame.
    pose_key = "pose_world" if "pose_world" in frame else "pose"
    pose_t = frame[pose_key]
    if not isinstance(pose_t, torch.Tensor):
        pose_t = torch.tensor(pose_t, dtype=torch.float32)

    shape_t = frame["shape"]
    if not isinstance(shape_t, torch.Tensor):
        shape_t = torch.tensor(shape_t, dtype=torch.float32)

    N_shape = shape_t.shape[0]

    # Infer N_pose and num_joints from pose tensor using known joint counts.
    # This handles data where pose and shape tensors have inconsistent N values.
    pose_flat = pose_t.reshape(-1)
    num_joints, N_pose = None, None
    for jc in (55, 24, 22):
        if pose_flat.numel() % (jc * 3) == 0:
            n = pose_flat.numel() // (jc * 3)
            if n > 0:
                num_joints, N_pose = jc, n
                break
    if num_joints is None:
        return None

    N = min(N_pose, N_shape)
    pose_t        = pose_flat.reshape(N_pose, num_joints * 3)[:N]
    shape_t       = shape_t[:N]
    pelvis_target = pelvis_target[:N]

    # Height filter on trimmed data
    valid = pelvis_target[:, 2] <= MAX_POSE_HEIGHT_M
    if not valid.any():
        return None
    if not valid.all():
        valid_idx     = torch.from_numpy(valid) if not isinstance(valid, torch.Tensor) else valid
        pose_t        = pose_t[valid_idx]
        shape_t       = shape_t[valid_idx]
        pelvis_target = pelvis_target[valid]

    N = shape_t.shape[0]

    # ---- detect body_pose slice from pose shape (24 → SMPL, 55 → SMPL-X) ---
    rotmat = axis_angle_to_matrix(pose_t.reshape(N, num_joints, 3))  # (N, J, 3, 3)
    global_orient = rotmat[:, :1]   # (N, 1, 3, 3)
    body_pose = rotmat[:, 1:24] if num_joints == 24 else rotmat[:, 1:22]

    if pose_key == "pose":
        # phmr-world pose — rotate global_orient to court frame
        p2t = frame.get("phmrworld_to_tennisworld")
        if p2t is not None:
            p2t_np = np.array(p2t, dtype=np.float64)
            R_p2t  = torch.tensor(p2t_np[:3, :3], dtype=torch.float32, device=device)
            global_orient = (R_p2t @ global_orient.squeeze(1).to(device)).unsqueeze(1)
        else:
            global_orient = global_orient.to(device)
    else:
        global_orient = global_orient.to(device)

    # ---- forward pass with transl=0 so we can anchor manually --------------
    with torch.no_grad():
        out = model(
            global_orient=global_orient,
            body_pose=body_pose.to(device),
            betas=shape_t.to(device),
            transl=torch.zeros(N, 3, device=device),
        )
    verts        = out.vertices.cpu().numpy()          # (N, V, 3)
    pelvis_model = out.joints[:, 0, :].cpu().numpy()   # (N, 3) pelvis at transl=0

    # Shift each person's mesh so its pelvis lands on pelvis_target
    for n in range(N):
        verts[n] += pelvis_target[n] - pelvis_model[n]

    return verts.astype(np.float32)


def _build_ts_lookup(world4d: dict) -> dict:
    """Build {global_timestamp: frame_key} lookup for a world4d dict."""
    lut = {}
    for fk, fd in world4d.items():
        ts = fd.get("global_timestamp")
        if ts is not None:
            lut[float(ts)] = fk
    return lut


def _nearest_frame(ts_lookup: dict, target_ts: float, tol_ms: float = 200.0):
    """Return the frame key in ts_lookup nearest to target_ts, or None if too far."""
    if not ts_lookup:
        return None
    nearest_ts = min(ts_lookup, key=lambda t: abs(t - target_ts))
    if abs(nearest_ts - target_ts) <= tol_ms:
        return ts_lookup[nearest_ts]
    return None


def _extract_video_frames(
    video_path: str,
    frame_indices: set,
    max_size: int = 320,
) -> dict:
    """
    Extract specific frame indices from a video file.
    Returns {frame_idx: (H, W, 3) uint8 RGB array}.
    """
    import cv2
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
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        scale = max_size / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        frame_rgb = cv2.resize(frame_rgb, (nw, nh))
        frames[idx] = frame_rgb
    cap.release()
    return frames


def _resolve_video_path(og_path: str, base_dir: str | None) -> str | None:
    """Try to find the video file given a partial path and optional base dir."""
    if not og_path:
        return None
    candidates = []
    if base_dir:
        # Try with known extensions
        for ext in VIDEO_EXTENSIONS:
            candidates.append(os.path.join(base_dir, og_path + ext))
        candidates.append(os.path.join(base_dir, og_path))
    # Try as-is
    for ext in VIDEO_EXTENSIONS:
        candidates.append(og_path + ext)
    candidates.append(og_path)
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TennisCourtViserVisualizer:
    """
    Visualize a world4d_fused.pkl snippet with Viser.

    Parameters
    ----------
    world4d_fused : dict
        Loaded world4d_fused.pkl  (frame_idx → frame_dict).
    center_frame : int
        0-based index into sorted(world4d_fused.keys()), snippet centred here.
    snippet_size : int
        Number of consecutive frames to show (default 100).
    world4d_cam_list : list[dict] | None
        Optional list of per-camera world4d dicts (world_fuse.pkl for each camera).
        Needed to render per-camera SMPL-X meshes (the fused pkl only stores
        per-camera joint clouds, not full SMPL-X params per camera).
    smplx_model :
        Pre-constructed SMPLX_Layer.  Loaded automatically if None.
    device : str | torch.device | None
    port : int
        Viser server port.
    video_paths : list[str] | None
        Explicit list of video file paths, one per camera (in camera order).
        Takes priority over og_video_path + video_base_dir resolution.
    video_base_dir : str | None
        Fallback: base directory prepended to og_video_path_N when resolving
        video files. Ignored if video_paths is provided.
    img_max_size : int
        Longest edge in pixels for RGB thumbnails (default 320).
    """

    def __init__(
        self,
        world4d_fused: dict,
        center_frame: int = 0,
        snippet_size: int = 100,
        world4d_cam_list: list | None = None,
        model_type: str = "smplx",
        device=None,
        port: int = 8080,
        video_paths: list | None = None,
        video_base_dir: str | None = None,
        img_max_size: int = 640,
        shift_floor_down: bool = False,
        frame_subsample: int = 1,
        show_fused: bool = True,
    ):
        import viser
        import viser.transforms as vtf
        from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix

        self._viser = viser
        self._vtf = vtf
        self._aa2mat = axis_angle_to_matrix

        # ---- device ---------------------------------------------------------
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = device

        # ---- body model (SMPL or SMPL-X) ------------------------------------
        from prompthmr.data_config import SMPL_PATH, SMPLX_PATH
        if model_type == "smpl":
            from prompt_hmr.smpl_family import SMPL as Body_Layer
            body_model = Body_Layer(SMPL_PATH).to(device)
        else:
            from prompt_hmr.smpl_family import SMPLX as Body_Layer
            body_model = Body_Layer(SMPLX_PATH).to(device)
        self.body_model = body_model

        # ---- snippet --------------------------------------------------------
        all_keys = sorted(world4d_fused.keys())
        half = snippet_size // 2
        start = max(0, center_frame - half)
        end   = min(len(all_keys), start + snippet_size)
        if end - start < snippet_size:
            start = max(0, end - snippet_size)
        self.snippet_keys = all_keys[start:end:max(1, frame_subsample)]
        self.num_frames = len(self.snippet_keys)
        self.world4d = world4d_fused

        # ---- detect cameras -------------------------------------------------
        self.num_cameras = 0
        for fk in self.snippet_keys:
            nc = _detect_num_cameras(world4d_fused[fk])
            if nc > 0:
                self.num_cameras = nc
                break
        self.num_cameras = max(self.num_cameras, 1)

        # ---- per-camera world4d lookup tables (timestamp → frame key) -------
        self.cam_ts_lookup: list[dict] = []
        if world4d_cam_list:
            for cam_wd in world4d_cam_list:
                self.cam_ts_lookup.append(_build_ts_lookup(cam_wd))
        self.world4d_cam_list = world4d_cam_list or []

        # ---- precompute mesh vertices: fused --------------------------------
        self.show_fused = show_fused
        if show_fused:
            print("Pre-computing fused mesh vertices…")
            for fk in tqdm(self.snippet_keys):
                frame = world4d_fused[fk]
                frame["_smplx_verts_fused"] = _compute_smplx_verts_court(
                    frame, body_model, device, axis_angle_to_matrix
                )

        # ---- precompute mesh vertices: per-camera ---------------------------
        if self.world4d_cam_list:
            print(f"Pre-computing per-camera mesh vertices ({len(self.world4d_cam_list)} cameras)…")
            for cam_idx, (cam_wd, ts_lut) in enumerate(
                zip(self.world4d_cam_list, self.cam_ts_lookup)
            ):
                key = f"_smplx_verts_cam{cam_idx + 1}"
                for fk in tqdm(self.snippet_keys, desc=f"  cam {cam_idx + 1}"):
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

        # ---- optional: shift all meshes so minimum Z lands on the floor -----
        if shift_floor_down:
            all_vert_keys = ["_smplx_verts_fused"] + [
                f"_smplx_verts_cam{c + 1}" for c in range(len(self.world4d_cam_list))
            ]
            min_z = np.inf
            for fk in self.snippet_keys:
                frame = world4d_fused[fk]
                for vk in all_vert_keys:
                    verts = frame.get(vk)
                    if verts is not None:
                        min_z = min(min_z, float(verts[:, :, 2].min()))
            if min_z < np.inf:
                print(f"shift_floor_down: shifting all meshes by Z -= {min_z:.4f} m")
                for fk in self.snippet_keys:
                    frame = world4d_fused[fk]
                    for vk in all_vert_keys:
                        verts = frame.get(vk)
                        if verts is not None:
                            frame[vk] = verts - np.array([0.0, 0.0, min_z], dtype=np.float32)

        # ---- build per-camera resolved video path map -----------------------
        # video_paths (explicit) takes priority; fall back to og_video_path + base_dir
        # cam_resolved[c] = absolute path to camera c's video file (1-indexed), or None
        cam_resolved: dict[int, str | None] = {}
        if video_paths:
            for c_idx, vp in enumerate(video_paths):
                c = c_idx + 1
                cam_resolved[c] = vp if os.path.isfile(vp) else None
                if cam_resolved[c] is None:
                    print(f"  Warning: video_paths[{c_idx}] not found: {vp}")
        else:
            # Try to resolve from og_video_path stored in the fused pkl
            og_path_seen: dict[str, str | None] = {}
            for fk in self.snippet_keys:
                frame = world4d_fused[fk]
                for c in range(1, self.num_cameras + 1):
                    if c in cam_resolved:
                        continue
                    og_path = frame.get(f"og_video_path_{c}")
                    if og_path and og_path not in og_path_seen:
                        og_path_seen[og_path] = _resolve_video_path(og_path, video_base_dir)
                    if og_path:
                        cam_resolved[c] = og_path_seen.get(og_path)

        for c, rp in cam_resolved.items():
            if rp:
                print(f"  Camera {c}: {rp}")
            else:
                print(f"  Camera {c}: no video found (frustums will render without RGB image)")

        # ---- extract RGB thumbnails from videos -----------------------------
        print("Extracting RGB frames for camera frustums…")
        needed: dict[str, set] = defaultdict(set)  # resolved_path → {frame_idx}

        for fk in self.snippet_keys:
            frame = world4d_fused[fk]
            for c in range(1, self.num_cameras + 1):
                resolved = cam_resolved.get(c)
                frame_idx = frame.get(f"og_rgb_frame_{c}")
                if resolved and frame_idx is not None:
                    needed[resolved].add(int(frame_idx))

        self._rgb_cache: dict[tuple, np.ndarray] = {}
        for resolved_path, indices in needed.items():
            print(f"  {os.path.basename(resolved_path)}: {len(indices)} frames")
            frames_dict = _extract_video_frames(resolved_path, indices, img_max_size)
            for fi, img in frames_dict.items():
                self._rgb_cache[(resolved_path, fi)] = img
            print(f"    extracted {len(frames_dict)}/{len(indices)} frames")

        self._cam_resolved = cam_resolved

        # ---- create viser server --------------------------------------------
        self.server = viser.ViserServer(port=port)
        self.server.scene.world_axes.visible = False
        self.server.scene.set_up_direction("+z")

        # ---- build scene ----------------------------------------------------
        self._add_tennis_court()
        self._setup_gui()
        self._build_frames()

        # hide all but first frame
        for i, node in enumerate(self.frame_nodes):
            node.visible = (i == 0)

        # ---- initial camera: 2 m from scene centroid --------------------
        centroid = self._compute_scene_centroid()

        @self.server.on_client_connect
        def _(client):
            d = 2.0
            # 45° elevation, looking in from -Y
            offset = np.array([0.0, -d * 0.707, d * 0.707], dtype=float)
            client.camera.position = centroid + offset
            client.camera.look_at  = centroid
            client.camera.up       = np.array([0.0, 0.0, 1.0])

    # ------------------------------------------------------------------
    # Court geometry
    # ------------------------------------------------------------------

    def _add_tennis_court(self):
        """Add static tennis court surface and white line markings."""
        # Court surface (green quad at Z=0)
        verts = np.array([
            [0.00,  0.00, 0.0],
            [23.77,  0.00, 0.0],
            [23.77, 10.87, 0.0],
            [0.00, 10.87, 0.0],
        ], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        self.server.scene.add_mesh_simple(
            "/court/surface", vertices=verts, faces=faces,
            color=(39, 125, 61), opacity=0.7, flat_shading=True,
        )

        # White court lines at Z=0.01
        LINE_Z = 0.01
        starts, ends = [], []

        for p1n, p2n in WHITE_LINE_PAIRS:
            p1 = list(COURT_POINTS[p1n]); p1[2] = LINE_Z
            p2 = list(COURT_POINTS[p2n]); p2[2] = LINE_Z
            starts.append(p1); ends.append(p2)

        for i in range(len(PERIMETER_SEQUENCE) - 1):
            p1 = list(COURT_POINTS[PERIMETER_SEQUENCE[i]]);     p1[2] = LINE_Z
            p2 = list(COURT_POINTS[PERIMETER_SEQUENCE[i + 1]]); p2[2] = LINE_Z
            starts.append(p1); ends.append(p2)

        pts = np.stack([
            np.array(starts, dtype=np.float32),
            np.array(ends,   dtype=np.float32),
        ], axis=1)  # (L, 2, 3)
        white = np.full((pts.shape[0], 2, 3), 255, dtype=np.uint8)

        self.server.scene.add_line_segments(
            "/court/lines", points=pts, colors=white, line_width=3.0,
        )

    # ------------------------------------------------------------------
    # GUI
    # ------------------------------------------------------------------

    def _setup_gui(self):
        server = self.server
        num_frames = self.num_frames

        self.gui_timestep = server.gui.add_slider(
            "Timestep", min=0, max=num_frames - 1, step=1,
            initial_value=0, disabled=True,
        )
        self.gui_next    = server.gui.add_button("Next Frame", disabled=True)
        self.gui_prev    = server.gui.add_button("Prev Frame", disabled=True)
        self.gui_playing = server.gui.add_checkbox("Playing", True)
        self.gui_fps     = server.gui.add_slider("FPS", min=1, max=60, step=0.1, initial_value=15.0)
        self.gui_fps_opts = server.gui.add_button_group("FPS options", ("10", "15", "20", "30"))

        # Per-camera visibility toggles
        self.gui_cam_visible: list = []
        for c in range(1, self.num_cameras + 1):
            cb = server.gui.add_checkbox(f"Cam {c}", True)
            self.gui_cam_visible.append(cb)

        self.gui_fused_visible  = server.gui.add_checkbox("Fused mesh (purple)", True) if self.show_fused else None
        self.gui_joints_visible = server.gui.add_checkbox("Joints (white dots)", True)

        # Callbacks
        @self.gui_next.on_click
        def _(_): self.gui_timestep.value = (self.gui_timestep.value + 1) % num_frames

        @self.gui_prev.on_click
        def _(_): self.gui_timestep.value = (self.gui_timestep.value - 1) % num_frames

        @self.gui_playing.on_update
        def _(_):
            d = self.gui_playing.value
            self.gui_timestep.disabled = d
            self.gui_next.disabled = d
            self.gui_prev.disabled = d

        @self.gui_fps_opts.on_click
        def _(_): self.gui_fps.value = float(self.gui_fps_opts.value)

        prev_ts = [0]

        @self.gui_timestep.on_update
        def _(_):
            cur  = self.gui_timestep.value
            prev = prev_ts[0]
            with server.atomic():
                self.frame_nodes[cur].visible  = True
                self.frame_nodes[prev].visible = False
            prev_ts[0] = cur
            server.flush()

        # Per-camera visibility
        for c_idx, cb in enumerate(self.gui_cam_visible):
            @cb.on_update
            def _(_, ci=c_idx):
                vis = self.gui_cam_visible[ci].value
                for node in self._cam_group_nodes[ci]:
                    node.visible = vis

        if self.gui_fused_visible is not None:
            @self.gui_fused_visible.on_update
            def _(_):
                vis = self.gui_fused_visible.value
                for node in self._fused_group_nodes:
                    node.visible = vis

        @self.gui_joints_visible.on_update
        def _(_):
            vis = self.gui_joints_visible.value
            for node in self._joints_group_nodes:
                node.visible = vis

    # ------------------------------------------------------------------
    # Frame nodes
    # ------------------------------------------------------------------

    def _get_rgb_for_cam(self, frame: dict, c: int) -> np.ndarray | None:
        resolved  = self._cam_resolved.get(c)
        frame_idx = frame.get(f"og_rgb_frame_{c}")
        if resolved is None or frame_idx is None:
            return None
        return self._rgb_cache.get((resolved, int(frame_idx)))

    def _build_frames(self):
        server = self.server
        vtf    = self._vtf

        server.scene.add_frame(
            "/frames",
            wxyz=vtf.SO3.exp(np.zeros(3)).wxyz,
            position=(0, 0, 0),
            show_axes=False,
        )

        self.frame_nodes: list = []
        self._cam_group_nodes: list[list] = [[] for _ in range(self.num_cameras)]
        self._fused_group_nodes: list = []
        self._joints_group_nodes: list = []

        has_cam_smplx = bool(self.world4d_cam_list)

        # last valid RGB per camera (1-indexed) for hold-last-frame fallback
        last_rgb: dict[int, np.ndarray] = {}

        print(f"Building {self.num_frames} frame nodes…")
        for i, fk in enumerate(tqdm(self.snippet_keys)):
            frame = self.world4d[fk]

            fn = server.scene.add_frame(f"/frames/t{i}", show_axes=False)
            self.frame_nodes.append(fn)

            # ---- per-camera frustums + joints + optional SMPL-X meshes -----
            for c in range(1, self.num_cameras + 1):
                color = CAM_COLORS[c - 1]
                cam_node = server.scene.add_frame(f"/frames/t{i}/cam_{c}", show_axes=False)
                self._cam_group_nodes[c - 1].append(cam_node)

                # Camera frustum with optional RGB image
                cam_mat = np.array(frame.get(f"camera_{c}", frame.get("camera", np.eye(4))))
                rgb_img = self._get_rgb_for_cam(frame, c)
                # Hold the previous frame's RGB if none available for this frame
                if rgb_img is None:
                    rgb_img = last_rgb.get(c)
                else:
                    last_rgb[c] = rgb_img
                quat_wxyz = _to_wxyz(cam_mat[:3, :3])

                # Compute aspect from K_calib if available, else default
                K = frame.get(f"K_calib_{c}")
                if K is not None and rgb_img is not None:
                    aspect = rgb_img.shape[1] / rgb_img.shape[0]
                    # Vertical FOV from focal length (K[1,1]) and image height
                    fy = float(np.array(K)[1, 1])
                    H  = rgb_img.shape[0]  # after downscale
                    # Original H is img_max_size (longest edge), so fy is relative to original
                    # Use a simple approximation
                    fov = float(2 * np.arctan(0.5 / (fy / max(
                        frame.get("_orig_h_1", 1080) if c == 1 else frame.get("_orig_h_2", 1080),
                        1
                    ))))
                    if fov <= 0 or fov > np.pi:
                        fov = 0.96
                else:
                    aspect = 1.78
                    fov    = 0.96

                server.scene.add_camera_frustum(
                    f"/frames/t{i}/cam_{c}/frustum",
                    fov=fov, aspect=aspect, scale=1.5, line_width=2.0,
                    color=_hex_to_rgb(color), wxyz=quat_wxyz, position=cam_mat[:3, 3],
                    image=rgb_img,
                )

                # Per-camera SMPL-X meshes (only if per-camera pkls were loaded)
                if has_cam_smplx and c <= len(self.world4d_cam_list):
                    verts_cam = frame.get(f"_smplx_verts_cam{c}")
                    if verts_cam is not None:
                        cam_shades = PERSON_COLORS_BY_CAM[(c - 1) % len(PERSON_COLORS_BY_CAM)]
                        for p_idx in range(verts_cam.shape[0]):
                            p_color = cam_shades[p_idx % len(cam_shades)]
                            server.scene.add_mesh_simple(
                                f"/frames/t{i}/cam_{c}/pid_{p_idx}/mesh",
                                vertices=verts_cam[p_idx],
                                faces=self.body_model.faces,
                                color=_hex_to_rgb(p_color),
                                opacity=0.5,
                                flat_shading=False,
                            )

            # ---- fused SMPL-X meshes ----------------------------------------
            if self.show_fused:
                fused_node = server.scene.add_frame(f"/frames/t{i}/fused", show_axes=False)
                self._fused_group_nodes.append(fused_node)

                verts_fused = frame.get("_smplx_verts_fused")
                if verts_fused is not None:
                    for p_idx in range(verts_fused.shape[0]):
                        server.scene.add_mesh_simple(
                            f"/frames/t{i}/fused/pid_{p_idx}/mesh",
                            vertices=verts_fused[p_idx],
                            faces=self.body_model.faces,
                            color=_hex_to_rgb(FUSED_COLOR),
                            opacity=0.85,
                            flat_shading=False,
                        )

            # ---- joints_world point cloud (ground truth, same as PDF plots) -
            joints_node = server.scene.add_frame(f"/frames/t{i}/joints", show_axes=False)
            self._joints_group_nodes.append(joints_node)

            jw = frame.get("joints_world")
            jw_np = None
            if jw is not None:
                jw_np = jw.numpy() if isinstance(jw, torch.Tensor) else np.array(jw)
                # jw_np: (N, 25, 3) — filter people > MAX_POSE_HEIGHT_M above ground
                pelvis_z = jw_np[:, PHMR_PELVIS_IDX, 2]
                jw_np = jw_np[pelvis_z <= MAX_POSE_HEIGHT_M]
                if jw_np.shape[0] == 0:
                    jw_np = None
            if jw_np is not None:
                all_pts = jw_np.reshape(-1, 3)
                n_joints = jw_np.shape[1]
                person_color_rows = []
                for p in range(jw_np.shape[0]):
                    hex_c = PERSON_COLORS_JOINTS[p % len(PERSON_COLORS_JOINTS)]
                    r, g, b = _hex_to_rgb(hex_c)
                    person_color_rows.append(
                        np.full((n_joints, 3), [r, g, b], dtype=np.uint8)
                    )
                colors = np.concatenate(person_color_rows, axis=0)
                server.scene.add_point_cloud(
                    f"/frames/t{i}/joints/cloud",
                    points=all_pts.astype(np.float32),
                    colors=colors,
                    point_size=0.04,
                )

    # ------------------------------------------------------------------
    # Scene centroid helper
    # ------------------------------------------------------------------

    def _compute_scene_centroid(self) -> np.ndarray:
        """Return mean joint position across the first frames that have valid poses."""
        for fk in self.snippet_keys[:20]:
            frame = self.world4d[fk]
            jw = frame.get("joints_world")
            if jw is None:
                continue
            jw_np = jw.numpy() if isinstance(jw, torch.Tensor) else np.array(jw)
            pelvis_z = jw_np[:, PHMR_PELVIS_IDX, 2]
            jw_np = jw_np[pelvis_z <= MAX_POSE_HEIGHT_M]
            if jw_np.shape[0] > 0:
                return jw_np.reshape(-1, 3).mean(axis=0).astype(float)
        # fallback: centre of court at standing height
        return np.array([23.77 / 2.0, 10.87 / 2.0, 1.0])

    # ------------------------------------------------------------------
    # Playback loop
    # ------------------------------------------------------------------

    def run(self):
        url = f"http://localhost:{self.server.get_port()}"
        print(f"\nViser running at: {url}")
        print("Open the URL in your browser to interact.")
        while True:
            if self.gui_playing.value:
                self.gui_timestep.value = (self.gui_timestep.value + 1) % self.num_frames
            time.sleep(1.0 / self.gui_fps.value)

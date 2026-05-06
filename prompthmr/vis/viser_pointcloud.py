import os.path as osp
import cv2
import copy
import time
import torch
from tqdm import tqdm
import numpy as np
import viser
import viser.extras
import viser.transforms as vtf
from scipy.spatial.transform import Rotation as R

subsample_vertices = False
POINT_SIZE = 0.003  # tweak 2–6 px


def build_face_subsample(
    faces: np.ndarray,
    step: int | None = None,
    keep_ratio: float | None = None,
    target_faces: int | None = None,
    seed: int = 0,
):
    """
    Return (faces_reindexed, used_vertex_idx) where faces_reindexed is a
    reindexed subset of faces and used_vertex_idx are the original vertex
    indices we keep. Exactly one of (step, keep_ratio, target_faces) should be set.
    """
    F = len(faces)
    if step is not None:
        sel = np.arange(0, F, step)
    else:
        rng = np.random.default_rng(seed)
        if keep_ratio is not None:
            k = max(1, int(F * keep_ratio))
            sel = rng.choice(F, size=k, replace=False)
        elif target_faces is not None:
            k = min(F, target_faces)
            sel = rng.choice(F, size=k, replace=False)
        else:
            raise ValueError("Specify one of step, keep_ratio, target_faces")

    faces_sub = faces[sel]

    # Figure out which original vertices are used by the selected faces
    used_vertex_idx = np.unique(faces_sub.reshape(-1))

    # Old->new compact index map
    old2new = -np.ones(used_vertex_idx.max() + 1, dtype=np.int32)
    old2new[used_vertex_idx] = np.arange(len(used_vertex_idx), dtype=np.int32)

    # Reindex faces into the compact vertex set
    faces_reindexed = old2new[faces_sub]
    return faces_reindexed.astype(np.int32), used_vertex_idx.astype(np.int32)


def slice_verts_for_vis(verts, keep_idx):
    v = np.asarray(verts)
    if v.ndim == 3 and v.shape[0] == 1:
        v = v[0]
    return v[keep_idx]


def verts_to_pointcloud(verts, keep_step=2):
    v = np.asarray(verts)
    if v.ndim == 3 and v.shape[0] == 1:
        v = v[0]
    sel = np.arange(0, v.shape[0], keep_step)
    return v[sel]


def has_pose(frame: dict) -> bool:
    # consider both “no pose field” and your explicit sentinel timestamp:[]
    if frame is None:
        return False
    if frame.get("timestamp", None) == []:
        return False
    if "pose" not in frame:
        return False
    # if present, make sure it's non-empty
    return len(frame.get("trans", [])) > 0


def viser_vis_world4d_dual(
    images1,  # Images for world1 (optional)
    images2,  # Images for world2 (optional)
    world4d_1,
    world4d_2,
    faces,
    init_fps=25,
    block=False,
    floor=None,
    img_maxsize=320,
    world1_color=None,  # Optional: tuple or fn(track_id)->(r,g,b)
    world2_color=None,  # Optional: tuple or fn(track_id)->(r,g,b)
    world1_name="World1",
    world2_name="World2",
    subsample_rate=50,  # used only if subsample_vertices=True
):
    """
    Dual-world viewer that mirrors og_viser_dual timing/behavior but renders either:
      - subsampled meshes (when `subsample_vertices=True`), or
      - point clouds (default) for speed.

    Critical fixes:
      * Vertices are normalized to CPU NumPy (V,3) before subsampling/PC conversion.
      * Frame count uses max(len(w1), len(w2)) to match og_viser_dual indexing/timing.
    """

    # ---- helpers ------------------------------------------------------------
    def _to_np_verts(verts):
        """Return vertices as (V,3) float32 NumPy on CPU."""
        import numpy as _np
        import torch as _torch

        if isinstance(verts, _torch.Tensor):
            v = verts.detach().cpu().numpy()
        else:
            v = _np.asarray(verts)
        if v.ndim == 3 and v.shape[0] == 1:
            v = v[0]
        return v.astype(_np.float32, copy=False)

    def _get_world_color(tid, which, custom=None):
        # which: 1 for world1, 2 for world2
        if custom is not None:
            return custom(tid) if callable(custom) else custom
        if which == 1:
            return ((tid * 50) % 255, 100, 255 - (tid * 30) % 255)
        else:
            return (255 - (tid * 30) % 255, (tid * 50) % 255, 100)

    # ---- server / GUI -------------------------------------------------------
    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    # Subsample (only used if subsample_vertices=True)
    faces_small, keep_idx = build_face_subsample(
        faces, step=max(1, subsample_rate)
    )

    # Match og_viser_dual: use maximum of lengths for the timeline
    num_frames = max(len(world4d_1), len(world4d_2))
    print(
        f"Using {num_frames} frames (world1: {len(world4d_1)}, world2: {len(world4d_2)})"
    )

    # GUI controls
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=max(0, num_frames - 1),
        step=1,
        initial_value=0,
        disabled=True,
    )
    gui_next_frame = server.gui.add_button("Next Frame", disabled=True)
    gui_prev_frame = server.gui.add_button("Prev Frame", disabled=True)
    gui_playing = server.gui.add_checkbox("Playing", True)
    gui_framerate = server.gui.add_slider(
        "FPS", min=1, max=60, step=0.1, initial_value=init_fps
    )
    gui_framerate_options = server.gui.add_button_group(
        "FPS options", ("10", "20", "30", "60")
    )

    gui_show_world1 = server.gui.add_checkbox(f"Show {world1_name}", True)
    gui_show_world2 = server.gui.add_checkbox(f"Show {world2_name}", True)
    gui_show_cameras = server.gui.add_checkbox("Show Cameras", True)

    gui_separation = server.gui.add_slider(
        "Separation", min=0.0, max=10.0, step=0.1, initial_value=3.0
    )

    @gui_next_frame.on_click
    def _(_evt) -> None:
        if num_frames > 0:
            gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_evt) -> None:
        if num_frames > 0:
            gui_timestep.value = (gui_timestep.value - 1) % num_frames

    @gui_playing.on_update
    def _(_evt) -> None:
        disabled = gui_playing.value
        gui_timestep.disabled = disabled
        gui_next_frame.disabled = disabled
        gui_prev_frame.disabled = disabled

    @gui_framerate_options.on_click
    def _(_evt) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    # ---- scene graph --------------------------------------------------------
    server.scene.add_frame(
        "/frames",
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )

    frame_nodes_world1: list[viser.FrameHandle] = []
    frame_nodes_world2: list[viser.FrameHandle] = []
    camera_nodes: list[viser.CameraFrustumHandle] = []

    # Create per-frame anchors (world1 at -sep/2, world2 at +sep/2)
    for i in range(num_frames):
        f1 = server.scene.add_frame(
            f"/frames/t{i}/world1",
            position=(-gui_separation.value / 2, 0, 0),
            show_axes=False,
        )
        f2 = server.scene.add_frame(
            f"/frames/t{i}/world2",
            position=(+gui_separation.value / 2, 0, 0),
            show_axes=False,
        )
        frame_nodes_world1.append(f1)
        frame_nodes_world2.append(f2)

    # Geometry population
    for i in tqdm(range(num_frames), desc="Loading frames"):
        # ---------- World 1 ----------
        if (
            i < len(world4d_1)
            and "track_id" in world4d_1[i]
            and has_pose(world4d_1[i])
        ):
            track_ids = world4d_1[i]["track_id"]
            if len(track_ids) > 0 and "vertices" in world4d_1[i]:
                verts_list = copy.deepcopy(world4d_1[i]["vertices"])
                if subsample_vertices:
                    for tid, verts in zip(track_ids, verts_list):
                        v = _to_np_verts(verts)
                        v_small = slice_verts_for_vis(v, keep_idx)
                        server.scene.add_mesh_simple(
                            name=f"/frames/t{i}/world1/human_{tid}",
                            vertices=v_small,
                            faces=faces_small,
                            flat_shading=False,
                            wireframe=False,
                            color=_get_world_color(tid, 1, world1_color),
                        )
                else:
                    for tid, verts in zip(track_ids, verts_list):
                        v = _to_np_verts(verts)
                        pc = verts_to_pointcloud(v, keep_step=2)
                        server.scene.add_point_cloud(
                            f"/frames/t{i}/world1/human_pc_{tid}",
                            points=pc,
                            point_size=POINT_SIZE,
                            colors=np.full(
                                (pc.shape[0], 3),
                                _get_world_color(tid, 1, world1_color),
                                dtype=np.uint8,
                            ),
                        )

        # ---------- World 2 ----------
        if (
            i < len(world4d_2)
            and "track_id" in world4d_2[i]
            and has_pose(world4d_2[i])
        ):
            track_ids = world4d_2[i]["track_id"]
            if len(track_ids) > 0 and "vertices" in world4d_2[i]:
                verts_list = copy.deepcopy(world4d_2[i]["vertices"])
                if subsample_vertices:
                    for tid, verts in zip(track_ids, verts_list):
                        v = _to_np_verts(verts)
                        v_small = slice_verts_for_vis(v, keep_idx)
                        server.scene.add_mesh_simple(
                            name=f"/frames/t{i}/world2/human_{tid}",
                            vertices=v_small,
                            faces=faces_small,
                            flat_shading=False,
                            wireframe=False,
                            color=_get_world_color(tid, 2, world2_color),
                        )
                else:
                    for tid, verts in zip(track_ids, verts_list):
                        v = _to_np_verts(verts)
                        pc = verts_to_pointcloud(v, keep_step=2)
                        server.scene.add_point_cloud(
                            f"/frames/t{i}/world2/human_pc_{tid}",
                            points=pc,
                            point_size=POINT_SIZE,
                            colors=np.full(
                                (pc.shape[0], 3),
                                _get_world_color(tid, 2, world2_color),
                                dtype=np.uint8,
                            ),
                        )

        # ---------- Camera frustums (offset at root to match world ±sep/2) ----------
        if (
            images1 is not None
            and i < len(images1)
            and i < len(world4d_1)
            and "camera" in world4d_1[i]
        ):
            image1 = images1[i]
            if image1 is not None and max(image1.shape) > img_maxsize:
                scale = img_maxsize / max(image1.shape)
                image1 = cv2.resize(
                    image1,
                    None,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            cam1 = world4d_1[i]["camera"]
            quat1 = R.from_matrix(cam1[:3, :3]).as_quat()
            quat1 = np.concatenate([quat1[3:], quat1[:3]])  # -> wxyz
            trans1 = cam1[:3, 3].copy()
            trans1[0] -= gui_separation.value / 2

            aspect1 = (
                1.7 if image1 is None else image1.shape[1] / image1.shape[0]
            )
            cam_node1 = server.scene.add_camera_frustum(
                f"/frames/t{i}/frustum_world1",
                fov=0.96,
                aspect=aspect1,
                line_width=1.5,
                color=(100, 150, 255),
                scale=0.4,
                wxyz=quat1,
                position=trans1,
                image=image1,
            )
            camera_nodes.append(cam_node1)

        if (
            images2 is not None
            and i < len(images2)
            and i < len(world4d_2)
            and "camera" in world4d_2[i]
        ):
            image2 = images2[i]
            if image2 is not None and max(image2.shape) > img_maxsize:
                scale = img_maxsize / max(image2.shape)
                image2 = cv2.resize(
                    image2,
                    None,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            cam2 = world4d_2[i]["camera"]
            quat2 = R.from_matrix(cam2[:3, :3]).as_quat()
            quat2 = np.concatenate([quat2[3:], quat2[:3]])
            trans2 = cam2[:3, 3].copy()
            trans2[0] += gui_separation.value / 2

            aspect2 = (
                1.7 if image2 is None else image2.shape[1] / image2.shape[0]
            )
            cam_node2 = server.scene.add_camera_frustum(
                f"/frames/t{i}/frustum_world2",
                fov=0.96,
                aspect=aspect2,
                line_width=1.5,
                color=(255, 150, 100),
                scale=0.4,
                wxyz=quat2,
                position=trans2,
                image=image2,
            )
            camera_nodes.append(cam_node2)

        # optional small axes for reference
        server.scene.add_frame(
            f"/frames/t{i}/axes", axes_length=0.3, axes_radius=0.02
        )

    # Floor (optional)
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            "/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )

    # Initial visibility (show only current frame)
    for i, (f1, f2) in enumerate(zip(frame_nodes_world1, frame_nodes_world2)):
        visible_now = i == gui_timestep.value
        f1.visible = visible_now and gui_show_world1.value
        f2.visible = visible_now and gui_show_world2.value

    for cam_node in camera_nodes:
        if f"/frames/t{gui_timestep.value}/" in cam_node.name:
            cam_node.visible = gui_show_cameras.value
        else:
            cam_node.visible = False

    # Live updates
    prev_timestep = gui_timestep.value

    @gui_timestep.on_update
    def _(_evt) -> None:
        nonlocal prev_timestep
        curr = gui_timestep.value
        if 0 <= curr < len(frame_nodes_world1):
            with server.atomic():
                frame_nodes_world1[curr].visible = gui_show_world1.value
                frame_nodes_world2[curr].visible = gui_show_world2.value
                if 0 <= prev_timestep < len(frame_nodes_world1):
                    frame_nodes_world1[prev_timestep].visible = False
                    frame_nodes_world2[prev_timestep].visible = False

                # camera visibility for current frame only
                for cam in camera_nodes:
                    if f"/frames/t{curr}/" in cam.name:
                        cam.visible = gui_show_cameras.value
                    elif f"/frames/t{prev_timestep}/" in cam.name:
                        cam.visible = False
            prev_timestep = curr
            server.flush()

    @gui_show_world1.on_update
    def _(_evt) -> None:
        curr = gui_timestep.value
        if 0 <= curr < len(frame_nodes_world1):
            frame_nodes_world1[curr].visible = gui_show_world1.value

    @gui_show_world2.on_update
    def _(_evt) -> None:
        curr = gui_timestep.value
        if 0 <= curr < len(frame_nodes_world2):
            frame_nodes_world2[curr].visible = gui_show_world2.value

    @gui_show_cameras.on_update
    def _(_evt) -> None:
        curr = gui_timestep.value
        with server.atomic():
            for cam in camera_nodes:
                if f"/frames/t{curr}/" in cam.name:
                    cam.visible = gui_show_cameras.value
                else:
                    cam.visible = False
        server.flush()

    @gui_separation.on_update
    def _(_evt) -> None:
        # move per-frame anchors symmetrically around origin
        sep = gui_separation.value
        for i in range(num_frames):
            frame_nodes_world1[i].position = (-sep / 2, 0, 0)
            frame_nodes_world2[i].position = (+sep / 2, 0, 0)

    # Optional playback loop
    if block:
        while True:
            if gui_playing.value and num_frames > 0:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames
            time.sleep(1.0 / max(1e-6, gui_framerate.value))

    gui = [
        gui_playing,
        gui_timestep,
        gui_framerate,
        gui_show_world1,
        gui_show_world2,
        gui_show_cameras,
        gui_separation,
        num_frames,
    ]
    return server, gui

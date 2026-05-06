##############################
#          viser.py          #
##############################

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

"""

viser.py file for visualization

"""


def get_color(idx):
    colors_path = osp.join(osp.dirname(__file__), "colors_hsfm.txt")
    colors = np.loadtxt(colors_path).astype(int)
    return colors[idx % len(colors)]


def add_camera_frustm(image, server, quat, trans):
    gui_line_width = server.gui.add_slider(
        "Frustum Line Width", initial_value=2.0, step=0.01, min=0.0, max=20.0
    )

    gui_frustum_scale = server.gui.add_slider(
        "Frustum Scale", initial_value=0.3, step=0.001, min=0.01, max=20.0
    )

    @gui_line_width.on_update
    def _(_) -> None:
        for cam in camera_frustums:
            cam.line_width = gui_line_width.value

    @gui_frustum_scale.on_update
    def _(_) -> None:
        for cam in camera_frustums:
            cam.scale = gui_frustum_scale.value

    # dummy instrinsics
    fov = 0.96
    aspect = 1.7 if image is None else image.shape[1] / image.shape[0]

    camera_frustums = []
    camera_frustm = server.scene.add_camera_frustum(
        f"/image",
        fov=fov,
        aspect=aspect,
        scale=gui_frustum_scale.value,
        line_width=gui_line_width.value,
        color=(255, 127, 14),
        wxyz=quat,
        position=trans,
        image=image,
    )
    camera_frustums.append(camera_frustm)


def viser_vis_world4d(
    images,
    world4d,
    faces,
    init_fps=25,
    block=False,
    floor=None,
    img_maxsize=320,
    mesh_color=None,
):
    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    num_frames = len(world4d)
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=num_frames - 1,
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

    # Frame step buttons.
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_frames

    # Disable frame controls when we're playing.
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set the framerate when we click one of the options.
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    prev_timestep = gui_timestep.value

    # Toggle frame visibility when the timestep slider changes.
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        current_timestep = gui_timestep.value
        with server.atomic():
            # Toggle visibility.
            frame_nodes[current_timestep].visible = True
            frame_nodes[prev_timestep].visible = False
        prev_timestep = current_timestep
        server.flush()  # Optional!

    # Load in frames.
    server.scene.add_frame(
        "/frames",
        # wxyz=vtf.SO3.exp(np.array([np.pi / 2.0, 0.0, 0.0])).wxyz,
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )
    frame_nodes: list[viser.FrameHandle] = []
    mesh_nodes: list[viser.MeshHandle] = []

    for i in tqdm(range(num_frames)):
        # Add base frame.
        frame_nodes.append(
            server.scene.add_frame(f"/frames/t{i}", show_axes=False)
        )

        # Place meshes in the frame
        track_id = world4d[i]["track_id"]
        if len(track_id) > 0:
            vertices = world4d[i]["vertices"]
            vertices = copy.deepcopy(vertices)
            for tid, verts in zip(track_id, vertices):
                mesh_nodes.append(
                    server.scene.add_mesh_simple(
                        name=f"/frames/t{i}/human_{tid}",
                        vertices=verts,
                        faces=faces,
                        flat_shading=False,
                        wireframe=False,
                        color=mesh_color if mesh_color is not None else get_color(tid),
                    )
                )

        # Place the frustum.
        image = images[i]
        camera = world4d[i]["camera"]
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        quat = np.concatenate([quat[3:], quat[:3]])
        trans = camera[:3, 3]

        if max(image.shape) > img_maxsize:
            scale = img_maxsize / max(image.shape)
            image = cv2.resize(
                image,
                None,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        fov = 0.96
        aspect = 1.7 if image is None else image.shape[1] / image.shape[0]
        server.scene.add_camera_frustum(
            f"/frames/t{i}/frustum",
            fov=fov,
            aspect=aspect,
            line_width=1.5,
            color=(255, 127, 14),
            scale=0.4,
            wxyz=quat,
            position=trans,
            image=image,
        )

        # Add some axes.
        # add_camera_frustm(image, server, quat, trans, f"/frames/t{i}/frustum")
        server.scene.add_frame(
            f"/frames/t{i}/frustum/axes",
            axes_length=0.3,
            axes_radius=0.02,
        )

    # Add floor
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            f"/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )

    # Hide all but the current frame.
    for i, frame_node in enumerate(frame_nodes):
        frame_node.visible = i == gui_timestep.value

    # Playback update loop.
    prev_timestep = gui_timestep.value
    if block:
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)

    gui = [gui_playing, gui_timestep, gui_framerate, num_frames]

    return server, gui


def viser_vis_world4d_dual(
    images1,  # Images for world1
    images2,  # Images for world2
    world4d_1,
    world4d_2,
    faces,
    init_fps=25,
    block=False,
    floor=None,
    img_maxsize=320,
    world1_color=None,  # Optional: specify colors for world1
    world2_color=None,  # Optional: specify colors for world2
    world1_name="World1",
    world2_name="World2",
    subsample_rate=50,
):
    """
    Visualize two world4d dictionaries side by side.

    Args:
        images1: List of images for world1 (can be None)
        images2: List of images for world2 (can be None)
        world4d_1: First world4d dictionary
        world4d_2: Second world4d dictionary
        faces: Face indices for the mesh
        init_fps: Initial FPS for playback
        block: Whether to block execution
        floor: Optional floor mesh (vertices, faces)
        img_maxsize: Maximum image size for display
        world1_color: Optional color scheme for world1 (tuple or function)
        world2_color: Optional color scheme for world2 (tuple or function)
        world1_name: Display name for world1
        world2_name: Display name for world2
    """
    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    faces_small, keep_idx = build_face_subsample(
        faces,
        step=max(
            1, subsample_rate
        ),  # e.g., subsample_rate=4 keeps ~25% of faces
    )

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    # Use minimum number of frames across both worlds
    num_frames = min(len(world4d_1), len(world4d_2))
    print(
        f"Using {num_frames} frames (world1: {len(world4d_1)}, world2: {len(world4d_2)})"
    )

    # GUI Controls
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=num_frames - 1,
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

    # Visibility controls for each world
    gui_show_world1 = server.gui.add_checkbox(f"Show {world1_name}", True)
    gui_show_world2 = server.gui.add_checkbox(f"Show {world2_name}", True)
    gui_show_cameras = server.gui.add_checkbox("Show Cameras", True)

    # Optional: Offset slider to separate the two worlds spatially
    gui_separation = server.gui.add_slider(
        "Separation", min=0.0, max=10.0, step=0.1, initial_value=3.0
    )

    # Frame step buttons
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_frames

    # Disable frame controls when playing
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set framerate from options
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    prev_timestep = gui_timestep.value

    # Toggle frame visibility when timestep changes
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        current_timestep = gui_timestep.value
        with server.atomic():
            # Toggle visibility for both worlds
            frame_nodes_world1[current_timestep].visible = gui_show_world1.value
            frame_nodes_world2[current_timestep].visible = gui_show_world2.value
            frame_nodes_world1[prev_timestep].visible = False
            frame_nodes_world2[prev_timestep].visible = False

            # Update camera visibility
            for cam_node in camera_nodes:
                # Check if this camera belongs to the current or previous timestep
                if f"/frames/t{current_timestep}/" in cam_node.name:
                    cam_node.visible = gui_show_cameras.value
                elif f"/frames/t{prev_timestep}/" in cam_node.name:
                    cam_node.visible = False

        prev_timestep = current_timestep
        server.flush()

    # Update visibility for worlds
    @gui_show_world1.on_update
    def _(_) -> None:
        current_timestep = gui_timestep.value
        frame_nodes_world1[current_timestep].visible = gui_show_world1.value

    @gui_show_world2.on_update
    def _(_) -> None:
        current_timestep = gui_timestep.value
        frame_nodes_world2[current_timestep].visible = gui_show_world2.value

    @gui_show_cameras.on_update
    def _(_) -> None:
        current_timestep = gui_timestep.value
        # Update camera visibility for current frame only
        with server.atomic():
            for cam_node in camera_nodes:
                if f"/frames/t{current_timestep}/" in cam_node.name:
                    cam_node.visible = gui_show_cameras.value
                else:
                    cam_node.visible = False
        server.flush()

    # Update separation
    @gui_separation.on_update
    def _(_) -> None:
        # Update positions of both world frames symmetrically
        for i in range(num_frames):
            frame_nodes_world1[i].position = (-gui_separation.value / 2, 0, 0)
            frame_nodes_world2[i].position = (gui_separation.value / 2, 0, 0)

    # Create base frames
    server.scene.add_frame(
        "/frames",
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )

    frame_nodes_world1: list[viser.FrameHandle] = []
    frame_nodes_world2: list[viser.FrameHandle] = []
    mesh_nodes_world1: list[viser.MeshHandle] = []
    mesh_nodes_world2: list[viser.MeshHandle] = []
    camera_nodes: list[viser.CameraFrustumHandle] = []

    # Helper function to get color
    def get_world_color(tid, world_idx, custom_color=None):
        if custom_color is not None:
            if callable(custom_color):
                return custom_color(tid)
            else:
                return custom_color
        else:
            # Default: different base colors for each world
            if world_idx == 1:
                # Blue-ish tones for world1
                return ((tid * 50) % 255, 100, 255 - (tid * 30) % 255)
            else:
                # Red-ish tones for world2
                return (255 - (tid * 30) % 255, (tid * 50) % 255, 100)

    # Load frames for both worlds
    for i in tqdm(range(num_frames), desc="Loading frames"):
        # Add base frames for both worlds
        frame1 = server.scene.add_frame(
            f"/frames/t{i}/world1",
            position=(-gui_separation.value / 2, 0, 0),
            show_axes=False,
        )
        frame_nodes_world1.append(frame1)

        frame2 = server.scene.add_frame(
            f"/frames/t{i}/world2",
            position=(gui_separation.value / 2, 0, 0),
            show_axes=False,
        )
        frame_nodes_world2.append(frame2)

        # Add meshes for world1 - check if keys exist
        if "track_id" in world4d_1[i] and has_pose(world4d_1[i]):
            track_id_1 = world4d_1[i]["track_id"]
            if len(track_id_1) > 0 and "vertices" in world4d_1[i]:
                if subsample_vertices:
                    vertices_1 = copy.deepcopy(world4d_1[i]["vertices"])
                    for tid, verts in zip(track_id_1, vertices_1):
                        verts_small = slice_verts_for_vis(verts, keep_idx)
                        mesh_nodes_world1.append(
                            server.scene.add_mesh_simple(
                                name=f"/frames/t{i}/world1/human_{tid}",
                                vertices=verts_small,
                                faces=faces_small,  # <-- smaller, reindexed faces
                                flat_shading=False,
                                wireframe=False,
                                color=get_world_color(tid, 1, world1_color),
                            )
                        )

                else:
                    vertices_1 = copy.deepcopy(world4d_1[i]["vertices"])
                    for tid, verts in zip(track_id_1, vertices_1):
                        # mesh_nodes_world1.append(
                        #     server.scene.add_mesh_simple(
                        #         name=f"/frames/t{i}/world1/human_{tid}",
                        #         vertices=verts,
                        #         faces=faces,
                        #         flat_shading=False,
                        #         wireframe=False,
                        #         color=get_world_color(tid, 1, world1_color),
                        #     )
                        # )
                        pc = verts_to_pointcloud(
                            verts, keep_step=2
                        )  # ~1/2 of vertices
                        server.scene.add_point_cloud(
                            f"/frames/t{i}/world1/human_pc_{tid}",
                            points=pc,
                            point_size=POINT_SIZE,
                            colors=np.full(
                                (pc.shape[0], 3),
                                get_world_color(tid, 1, world1_color),
                                dtype=np.uint8,
                            ),
                        )

        # Add meshes for world2 - check if keys exist
        if "track_id" in world4d_2[i] and has_pose(world4d_2[i]):
            track_id_2 = world4d_2[i]["track_id"]
            if len(track_id_2) > 0 and "vertices" in world4d_2[i]:
                vertices_2 = copy.deepcopy(world4d_2[i]["vertices"])

                if subsample_vertices:
                    for tid, verts in zip(track_id_2, vertices_2):
                        verts_small = slice_verts_for_vis(verts, keep_idx)
                        mesh_nodes_world2.append(  # <-- world2 list
                            server.scene.add_mesh_simple(
                                name=f"/frames/t{i}/world2/human_{tid}",  # <-- world2 path
                                vertices=verts_small,
                                faces=faces_small,
                                flat_shading=False,
                                wireframe=False,
                                color=get_world_color(
                                    tid, 2, world2_color
                                ),  # <-- world2 color
                            )
                        )
                else:
                    for tid, verts in zip(track_id_2, vertices_2):
                        pc = verts_to_pointcloud(verts, keep_step=2)
                        server.scene.add_point_cloud(
                            f"/frames/t{i}/world2/human_pc_{tid}",  # <-- world2 path
                            points=pc,
                            point_size=POINT_SIZE,
                            colors=np.full(
                                (pc.shape[0], 3),
                                get_world_color(
                                    tid, 2, world2_color
                                ),  # <-- world2 color
                                dtype=np.uint8,
                            ),
                        )

        # Add camera frustum for world1
        if (
            images1 is not None
            and i < len(images1)
            and "camera" in world4d_1[i]
        ):
            image1 = images1[i]
            camera1 = world4d_1[i]["camera"]
            quat1 = R.from_matrix(camera1[:3, :3]).as_quat()
            quat1 = np.concatenate([quat1[3:], quat1[:3]])
            trans1 = camera1[:3, 3]

            # Resize image if needed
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

            fov = 0.96
            aspect = (
                1.7 if image1 is None else image1.shape[1] / image1.shape[0]
            )

            # Offset the camera position based on world separation
            offset_trans1 = trans1.copy()
            offset_trans1[0] -= gui_separation.value / 2

            cam_node1 = server.scene.add_camera_frustum(
                f"/frames/t{i}/frustum_world1",
                fov=fov,
                aspect=aspect,
                line_width=1.5,
                color=(100, 150, 255),  # Blue-ish for world1
                scale=0.4,
                wxyz=quat1,
                position=offset_trans1,
                image=image1,
            )
            camera_nodes.append(cam_node1)

        # Add camera frustum for world2
        if (
            images2 is not None
            and i < len(images2)
            and "camera" in world4d_2[i]
        ):
            image2 = images2[i]
            camera2 = world4d_2[i]["camera"]
            quat2 = R.from_matrix(camera2[:3, :3]).as_quat()
            quat2 = np.concatenate([quat2[3:], quat2[:3]])
            trans2 = camera2[:3, 3]

            # Resize image if needed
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

            fov = 0.96
            aspect = (
                1.7 if image2 is None else image2.shape[1] / image2.shape[0]
            )

            # Offset the camera position based on world separation
            offset_trans2 = trans2.copy()
            offset_trans2[0] += gui_separation.value / 2

            cam_node2 = server.scene.add_camera_frustum(
                f"/frames/t{i}/frustum_world2",
                fov=fov,
                aspect=aspect,
                line_width=1.5,
                color=(255, 150, 100),  # Orange-ish for world2
                scale=0.4,
                wxyz=quat2,
                position=offset_trans2,
                image=image2,
            )
            camera_nodes.append(cam_node2)

    # Add floor
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            f"/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )

    # Hide all but the current frame
    for i, (frame1, frame2) in enumerate(
        zip(frame_nodes_world1, frame_nodes_world2)
    ):
        frame1.visible = (i == gui_timestep.value) and gui_show_world1.value
        frame2.visible = (i == gui_timestep.value) and gui_show_world2.value

    # Also hide all cameras except current frame
    for cam_node in camera_nodes:
        if f"/frames/t{gui_timestep.value}/" in cam_node.name:
            cam_node.visible = gui_show_cameras.value
        else:
            cam_node.visible = False

    # Playback update loop
    prev_timestep = gui_timestep.value
    if block:
        while True:
            # Update timestep if playing
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)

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


import numpy as np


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


POINT_SIZE = 0.003  # tweak 2–6 px


def og_viser_dual(
    images1,
    images2,
    world4d1,
    world4d2,
    faces,
    smplx,
    init_fps=25,
    img_maxsize=320,
    separation=5.0,
    title="",
):
    """Visualize two world4d sequences side by side"""

    server = viser.ViserServer(port=8082)
    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    # # TODO(ilona) - align the two meshes here
    # R_align, t_align, world4d1, world4d2 = align_world4d_data(
    #     world4d1, world4d2, smplx, times1, times2, title=title
    # )

    # Determine number of frames
    num_frames = max(len(world4d1), len(world4d2))
    # num_frames = 500
    # print("\n here")
    print("world 1 trans: ", world4d1[1]["trans"])
    print("world 2 trans: ", world4d2[1]["trans"])

    # GUI elements
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=num_frames - 1,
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

    # Frame step buttons
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_frames

    # Disable frame controls when playing
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set framerate from options
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    prev_timestep = gui_timestep.value

    # Toggle frame visibility
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        current_timestep = gui_timestep.value
        with server.atomic():
            if current_timestep < len(frame_nodes):
                frame_nodes[current_timestep].visible = True
            if prev_timestep < len(frame_nodes):
                frame_nodes[prev_timestep].visible = False
        prev_timestep = current_timestep
        server.flush()

    # Create frames
    server.scene.add_frame(
        "/frames",
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )

    frame_nodes = []
    mesh_nodes = []
    # print(
    #     "world 1 pose: ", axis_angle_to_matrix(world4d1[0]["pose"][0:1])[:, 0]
    # )
    # print(
    #     "world 2 pose: ", axis_angle_to_matrix(world4d2[0]["pose"][0:1])[:, 0]
    # )

    print("Loading frames into viser...")
    for i in tqdm(range(num_frames)):
        # Add base frame
        frame_nodes.append(
            server.scene.add_frame(f"/frames/t{i}", show_axes=False)
        )

        # world3d['pose']: [1, 55, 3] body pose parameters phi and theta combined
        # world3d['shape']: shape parameters beta
        # world4d['trans']: translation tau in camera space
        # world3d['camera']: camera extrinsics (4x4 matrix)

        # Process video 1
        if i < len(world4d1):
            world3d1 = world4d1[i]
            track_id1 = world3d1.get("track_id", [])

            if len(track_id1) > 0 and "vertices" in world3d1:
                vertices1 = world3d1["vertices"]
                for tid, verts in zip(track_id1, vertices1):
                    if isinstance(verts, np.ndarray):
                        pass
                    else:
                        verts = verts.cpu().numpy()
                    mesh_nodes.append(
                        server.scene.add_mesh_simple(
                            name=f"/frames/t{i}/v1_human_{tid}",
                            vertices=verts,
                            faces=faces,
                            flat_shading=False,
                            wireframe=False,
                            color=get_color(tid),
                        )
                    )

            # Add camera frustum for video 1
            if i < len(images1):
                image1 = images1[i]
                camera1 = world3d1.get("camera", np.eye(4))
                quat1 = R.from_matrix(camera1[:3, :3]).as_quat()
                quat1 = np.concatenate([quat1[3:], quat1[:3]])
                trans1 = camera1[:3, 3]

                if max(image1.shape) > img_maxsize:
                    scale = img_maxsize / max(image1.shape)
                    image1 = cv2.resize(
                        image1,
                        None,
                        None,
                        fx=scale,
                        fy=scale,
                        interpolation=cv2.INTER_AREA,
                    )

                fov = 0.96
                aspect = (
                    image1.shape[1] / image1.shape[0]
                    if image1 is not None
                    else 1.7
                )
                server.scene.add_camera_frustum(
                    f"/frames/t{i}/v1_frustum",
                    fov=fov,
                    aspect=aspect,
                    line_width=1.5,
                    color=(255, 127, 14),
                    scale=0.4,
                    wxyz=quat1,
                    position=trans1,
                    image=image1,
                )

        # Process video 2
        if i < len(world4d2):
            world3d2 = world4d2[i]
            track_id2 = world3d2.get("track_id", [])

            if len(track_id2) > 0 and "vertices" in world3d2:
                vertices2 = world3d2["vertices"]
                if isinstance(vertices2, np.ndarray):
                    pass
                else:
                    vertices2 = vertices2.cpu().numpy()
                for tid, verts in zip(track_id2, vertices2):
                    mesh_nodes.append(
                        server.scene.add_mesh_simple(
                            name=f"/frames/t{i}/v2_human_{tid}",
                            vertices=verts,
                            faces=faces,
                            flat_shading=False,
                            wireframe=False,
                            color=get_color(tid + 10),  # Offset color
                        )
                    )

            # Add camera frustum for video 2
            if i < len(images2):
                image2 = images2[i]
                camera2 = world3d2.get("camera", np.eye(4))
                quat2 = R.from_matrix(camera2[:3, :3]).as_quat()
                quat2 = np.concatenate([quat2[3:], quat2[:3]])
                trans2 = camera2[:3, 3]

                if max(image2.shape) > img_maxsize:
                    scale = img_maxsize / max(image2.shape)
                    image2 = cv2.resize(
                        image2,
                        None,
                        None,
                        fx=scale,
                        fy=scale,
                        interpolation=cv2.INTER_AREA,
                    )

                fov = 0.96
                aspect = (
                    image2.shape[1] / image2.shape[0]
                    if image2 is not None
                    else 1.7
                )
                server.scene.add_camera_frustum(
                    f"/frames/t{i}/v2_frustum",
                    fov=fov,
                    aspect=aspect,
                    line_width=1.5,
                    color=(14, 127, 255),  # Different color
                    scale=0.4,
                    wxyz=quat2,
                    position=trans2,
                    image=image2,
                )

        # Add axes for orientation reference (optional)
        server.scene.add_frame(
            f"/frames/t{i}/axes",
            axes_length=0.3,
            axes_radius=0.02,
            position=(0, 0, 0),
        )

    # Hide all but the current frame
    for i, frame_node in enumerate(frame_nodes):
        frame_node.visible = i == gui_timestep.value

    gui = [gui_playing, gui_timestep, gui_framerate, num_frames]
    return server, gui

def viser_vis_world4d_no_video(
    world4d,
    faces,
    init_fps=25,
    block=False,
    floor=None,
    img_maxsize=320,
    mesh_color=None,
):
    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    num_frames = len(world4d)
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=num_frames - 1,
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

    # Frame step buttons.
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_frames

    # Disable frame controls when we're playing.
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set the framerate when we click one of the options.
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    prev_timestep = gui_timestep.value

    # Toggle frame visibility when the timestep slider changes.
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        current_timestep = gui_timestep.value
        with server.atomic():
            # Toggle visibility.
            frame_nodes[current_timestep].visible = True
            frame_nodes[prev_timestep].visible = False
        prev_timestep = current_timestep
        server.flush()  # Optional!

    # Load in frames.
    server.scene.add_frame(
        "/frames",
        # wxyz=vtf.SO3.exp(np.array([np.pi / 2.0, 0.0, 0.0])).wxyz,
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )
    frame_nodes: list[viser.FrameHandle] = []
    mesh_nodes: list[viser.MeshHandle] = []

    for i in tqdm(range(num_frames)):
        # Add base frame.
        frame_nodes.append(
            server.scene.add_frame(f"/frames/t{i}", show_axes=False)
        )

        # Place meshes in the frame
        track_id = world4d[i]["track_id"]
        if len(track_id) > 0:
            vertices = world4d[i]["vertices"]
            vertices = copy.deepcopy(vertices)
            for tid, verts in zip(track_id, vertices):
                mesh_nodes.append(
                    server.scene.add_mesh_simple(
                        name=f"/frames/t{i}/human_{tid}",
                        vertices=verts,
                        faces=faces,
                        flat_shading=False,
                        wireframe=False,
                        color=mesh_color if mesh_color is not None else get_color(tid),
                    )
                )

        # Place the frustum.
        # image = images[i]
        camera = world4d[i]["camera"]
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        quat = np.concatenate([quat[3:], quat[:3]])
        trans = camera[:3, 3]

        # if max(image.shape) > img_maxsize:
        #     scale = img_maxsize / max(image.shape)
        #     image = cv2.resize(
        #         image,
        #         None,
        #         None,
        #         fx=scale,
        #         fy=scale,
        #         interpolation=cv2.INTER_AREA,
        #     )

        fov = 0.96
        server.scene.add_camera_frustum(
            f"/frames/t{i}/frustum",
            fov=fov,
            line_width=1.5,
            color=(255, 127, 14),
            aspect=1.7,
            scale=0.4,
            wxyz=quat,
            position=trans,
        )

        # Add some axes.
        # add_camera_frustm(image, server, quat, trans, f"/frames/t{i}/frustum")
        server.scene.add_frame(
            f"/frames/t{i}/frustum/axes",
            axes_length=0.3,
            axes_radius=0.02,
        )

    # Add floor
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            f"/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )

    # Hide all but the current frame.
    for i, frame_node in enumerate(frame_nodes):
        frame_node.visible = i == gui_timestep.value

    # Playback update loop.
    prev_timestep = gui_timestep.value
    if block:
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)

    gui = [gui_playing, gui_timestep, gui_framerate, num_frames]

    return server, gui
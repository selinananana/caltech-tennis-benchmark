import numpy as np
import cv2
import torch
import time
import tyro
import joblib
import pdb

from prompthmr.data_config import SMPLX_PATH

from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
from prompt_hmr.vis.traj import get_floor_mesh

"""

runs viser visualization of PromptHMR pose prediction

example usage:
python visualization_scripts/run_viser_on_phmr_result.py \
    --results-pkl-path results/video_name/results.pkl

"""


def create_world4d(results, total=None, step=1):
    """Create world4d dictionary from results.pkl structure."""
    if total is None:
        total = len(results["camera_world"]["Rwc"])
    else:
        total = min(total, len(results["camera_world"]["Rwc"]))

    world4d = {}
    for i in range(0, total, step):
        pose = []
        shape = []
        transl = []
        track_id = []

        # People
        for pid in results["people"]:
            people = results["people"][pid]
            frames = people["frames"]
            in_frame = np.where(frames == i)[0]

            if len(in_frame) == 1:
                smplx_w = people["smplx_world"]
                pose.append(smplx_w["pose"][in_frame])
                shape.append(smplx_w["shape"][in_frame])
                transl.append(smplx_w["trans"][in_frame])
                track_id.append(people["track_id"])

        # Camera
        camera_w = results["camera_world"]
        Rwc = camera_w["Rwc"][i]
        Twc = camera_w["Twc"][i]
        camera = np.eye(4)
        camera[:3, :3] = Rwc
        camera[:3, 3] = Twc

        if len(track_id) > 0:
            world4d[i] = {
                "pose": torch.tensor(np.concatenate(pose))
                .float()
                .reshape(len(track_id), -1, 3),
                "shape": torch.tensor(np.concatenate(shape)).float(),
                "trans": torch.tensor(np.concatenate(transl)).float(),
                "track_id": torch.tensor(np.array(track_id)) - 1,
                "camera": camera,
            }
        else:
            world4d[i] = {"track_id": np.array([]), "camera": camera}

    return world4d


def create_first_person_world4d(results, total, step=1):
    """Create world4d dictionary with only first person from results.pkl structure."""
    if total is None:
        total = len(results["camera_world"]["Rwc"])
    else:
        total = min(total, len(results["camera_world"]["Rwc"]))

    world4d = {}
    for i in range(0, total, step):
        pose = []
        shape = []
        transl = []
        track_id = []

        # People (only the first PID)
        first_pid = (
            next(iter(results["people"])) if results["people"] else None
        )

        if first_pid is not None:
            people = results["people"][first_pid]
            frames = people["frames"]
            in_frame = np.where(frames == i)[0]

            if len(in_frame) == 1:
                smplx_w = people["smplx_world"]
                pose.append(smplx_w["pose"][in_frame])
                shape.append(smplx_w["shape"][in_frame])
                transl.append(smplx_w["trans"][in_frame])
                track_id.append(people["track_id"])

        # Camera
        camera_w = results["camera_world"]
        Rwc = camera_w["Rwc"][i]
        Twc = camera_w["Twc"][i]
        camera = np.eye(4)
        camera[:3, :3] = Rwc
        camera[:3, 3] = Twc

        if len(track_id) > 0:
            world4d[i] = {
                "pose": torch.tensor(np.concatenate(pose))
                .float()
                .reshape(len(track_id), -1, 3),
                "shape": torch.tensor(np.concatenate(shape)).float(),
                "trans": torch.tensor(np.concatenate(transl)).float(),
                "track_id": torch.tensor(np.array(track_id)) - 1,
                "camera": camera,
            }
        else:
            world4d[i] = {"track_id": np.array([]), "camera": camera}

    return world4d


POSE_COLORS = {
    "green": (72, 199, 72),
    "purple": (168, 80, 220),
}


def main(
    results_pkl_path: str,
    video_path: str = "",
    run_viser=True,
    viser_total=500,
    viser_subsample=1,
    use_joints=False,
    pose_color: str = "",
):
    """
    Load results from results.pkl and visualize with viser.
    
    Args:
        results_pkl_path: Path to the results.pkl file
        input_video: Path to the input video file (optional, will try to infer from results folder if not provided)
        static_camera: Whether camera is static (unused but kept for compatibility)
        run_viser: Whether to run viser visualization
        viser_total: Total number of frames to visualize
        viser_subsample: Subsample rate for visualization
        first_person_only: Whether to show only the first person
    """

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))


    print("Loading results from:", results_pkl_path)
    results = joblib.load(results_pkl_path)
    
    # Create world4d
    num_frames = len(results["camera_world"]["Rwc"])
    print(f"num_frames: {num_frames}")

    if use_joints:
        from prompthmr.scripts.fuse_results import create_world4d_w_joints_no_camera_transform

        smplx = SMPLX_Layer(SMPLX_PATH).to(device)
        world4d = create_world4d_w_joints_no_camera_transform(results, smplx, device=device)

        pdb.set_trace()
    
    # if use_joints:
    #     pdb.set_trace()
    #     # Get joints
    #     from pose_utils import load_body_joints_per_frame_for_all_people
    #     smplx = SMPLX_Layer(SMPLX_PATH).to(device)
    #     all_joints = []
    #     for k in world4d:
    #         world3d = world4d[k]
    #         if len(world3d["track_id"]) == 0:  # no people
    #             continue
    #         joints_list = load_body_joints_per_frame_for_all_people(world4d, smplx, k, device=device)
    #         pdb.set_trace()
    #         world4d[k]["joints"] = joints_list

    #     floor = None
    
    else:

        world4d = create_first_person_world4d(
            results, total=min(viser_total, num_frames), step=viser_subsample
        )
        world4d = {i: world4d[k] for i, k in enumerate(world4d)}
        # Get vertices
        print("Computing vertices...")
        smplx = SMPLX_Layer(SMPLX_PATH).to(device)
        all_verts = []
        for k in world4d:
            world3d = world4d[k]
            if len(world3d["track_id"]) == 0:  # no people
                continue
            rotmat = axis_angle_to_matrix(world3d["pose"].reshape(-1, 55, 3))
            global_orient = rotmat[:, :1].to(device)
            body_pose = rotmat[:, 1:22].to(device)
            betas = world3d["shape"].to(device)
            transl = world3d["trans"].to(device)
            verts = (
                smplx(
                    global_orient=global_orient,
                    body_pose=body_pose,
                    betas=betas,
                    transl=transl,
                )
                .vertices.cpu()
                .numpy()
            )
            world3d["vertices"] = verts
            all_verts.append(torch.tensor(verts, dtype=torch.bfloat16))
        all_verts = torch.cat(all_verts)  # S, 10475, 3
        [gv, gf, gc] = get_floor_mesh(all_verts, scale=2)
        floor = [gv, gf]    

    # pdb.set_trace()

    mesh_color = POSE_COLORS.get(pose_color.lower()) if pose_color else None

    # Viser
    if run_viser:
        if use_joints:
            # Use joint visualization
            server, gui = viser_vis_world4d_no_video_joints(
                world4d=world4d,
                init_fps=30 / viser_subsample,
                floor=floor,
            )
        else:
            from prompthmr.vis.viser import viser_vis_world4d_no_video
            from prompthmr.vis.viser import viser_vis_world4d

            if video_path:
                start_frame = results.get("start_frame", 0)
                cap = cv2.VideoCapture(video_path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                images = []
                frames_to_read = min(viser_total, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - start_frame)
                for _ in range(frames_to_read):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
                # Subsample to match world4d
                images = images[::viser_subsample]
                # Truncate to whichever is smaller
                n = min(len(images), len(world4d))
                images = images[:n]
                world4d = {i: world4d[i] for i in range(n)}
                print(f"Loaded {len(images)} video frames from {video_path}")

                server, gui = viser_vis_world4d(
                    images,
                    world4d,
                    smplx.faces,
                    floor=floor,
                    init_fps=30 / viser_subsample,
                    mesh_color=mesh_color,
                )
            else:
                server, gui = viser_vis_world4d_no_video(
                    world4d,
                    smplx.faces,
                    floor=floor,
                    init_fps=30 / viser_subsample,
                    mesh_color=mesh_color,
                )

        url = f"https://localhost:{server.get_port()}"
        print(f"Please use this url to view the results: {url}")
        print(
            "For longer video, it will take a few seconds for the webpage to load."
        )

        gui_playing, gui_timestep, gui_framerate, num_frames = gui
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)
    
    
    # # Get vertices
    # print("Computing vertices...")
    # smplx = SMPLX_Layer(SMPLX_PATH).to(device)
    # all_verts = []
    # for k in world4d:

    #     world3d = world4d[k]
    #     if len(world3d["track_id"]) == 0:  # no people
    #         continue
    #     rotmat = axis_angle_to_matrix(world3d["pose"].reshape(-1, 55, 3))
    #     global_orient = rotmat[:, :1].to(device)
    #     body_pose = rotmat[:, 1:22].to(device)
    #     betas = world3d["shape"].to(device)
    #     transl = world3d["trans"].to(device)
    #     verts = (
    #         smplx(
    #             global_orient=global_orient,
    #             body_pose=body_pose,
    #             betas=betas,
    #             transl=transl,
    #         )
    #         .vertices.cpu()
    #         .numpy()
    #     )
    #     pdb.set_trace()

    #     world3d["vertices"] = verts
    #     all_verts.append(torch.tensor(verts, dtype=torch.bfloat16))

    # all_verts = torch.cat(all_verts)  # S, 10475, 3
    # [gv, gf, gc] = get_floor_mesh(all_verts, scale=2)

    # print("Starting viser visualization...")

    # # Viser
    # if run_viser:
    #     server, gui = viser_vis_world4d_no_video(
    #         world4d,
    #         smplx.faces,
    #         floor=[gv, gf],
    #         init_fps=30 / viser_subsample,
    #     )

    #     url = f"https://localhost:{server.get_port()}"
    #     print(f"Please use this url to view the results: {url}")
    #     print(
    #         "For longer video, it will take a few seconds for the webpage to load."
    #     )

    #     gui_playing, gui_timestep, gui_framerate, num_frames = gui
    #     while True:
    #         # Update the timestep if we're playing.
    #         if gui_playing.value:
    #             gui_timestep.value = (gui_timestep.value + 1) % num_frames

    #         time.sleep(1.0 / gui_framerate.value)

def viser_vis_world4d_no_video_joints(
        
    world4d,
    init_fps=25,
    block=False,
    floor=None,
):
    """Visualize world4d using joints as point clouds instead of meshes."""
    import viser
    import viser.transforms as vtf
    from scipy.spatial.transform import Rotation as R
    from tqdm import tqdm
    import copy
    from vis.viser import get_color
    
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
        server.flush()

    # Load in frames.
    server.scene.add_frame(
        "/frames",
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )
    frame_nodes: list[viser.FrameHandle] = []
    pointcloud_nodes: list[viser.PointCloudHandle] = []

    for i in tqdm(range(num_frames)):
        # Add base frame.
        frame_nodes.append(
            server.scene.add_frame(f"/frames/t{i}", show_axes=False)
        )

        # Place joint point clouds in the frame
        world3d = world4d[i]
        track_id = world3d.get("track_id", [])
        
        if len(track_id) > 0 and "joints" in world3d:
            joints_list = world3d["joints"]  # List of (25, 3) arrays
            for tid_idx, (tid, joints) in enumerate(zip(track_id, joints_list)):
                # joints is (25, 3) numpy array
                color = get_color(tid.item() if hasattr(tid, 'item') else int(tid))
                
                print(f"joints shape: {joints.shape}")
                print(f"color: {color}")
                print(f"points: {joints}")
                print(f"points shape: {joints.shape}")
                print(f"points dtype: {joints.dtype}")
                print(f"points min: {joints.min()}")
                print(f"points max: {joints.max()}")
                print(f"points mean: {joints.mean()}")
                print(f"points std: {joints.std()}")
                pointcloud_nodes.append(
                    server.scene.add_point_cloud(
                        f"/frames/t{i}/joints_{tid}",
                        points=joints,  # (25, 3) array
                        point_size=0.01,  # Larger points for joints
                        colors=np.full(
                            (joints.shape[0], 3),
                            color,
                            dtype=np.uint8,
                        ),
                    )
                )

        # Place the frustum.
        camera = world3d["camera"]
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        quat = np.concatenate([quat[3:], quat[:3]])
        trans = camera[:3, 3]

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


if __name__ == "__main__":
    tyro.cli(main)
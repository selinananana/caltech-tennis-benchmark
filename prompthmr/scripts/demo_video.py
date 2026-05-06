import os
import numpy as np
import torch
import time
import tyro

from prompthmr.data_config import SMPLX_PATH
from prompthmr.pipeline import Pipeline
from prompthmr.vis.viser import viser_vis_world4d

from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
from prompt_hmr.vis.traj import get_floor_mesh


"""

prompthmr video demo script, largely unchanged

CUDA_VISIBLE_DEVICES=2 python scripts/demo_video.py \
    --input_video /data/ilona/code/human_pose/PromptHMR/data/examples/ilona_inputs/cropped_court_recordings/caltech_players_1.mp4

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video /data/ilona/datasets/tennis_datasets/ilona_tennis_data/09_11/IMG_8226.MOV

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video data/examples/ilona_inputs/sept_11_ilonabrandon/brandon_crop_1.mov

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video /data/ilona/datasets/tennis_datasets/caltech_court_videos/all/09_11_16_30.mp4
"""

# first_person_only = True


def main(
    input_video="data/examples/boxing_short.mp4",
    static_camera=False,
    run_viser=True,
    viser_total=500,
    viser_subsample=1,
    first_person_only=False,
):
    print("ilona SMPLX_PATH: ", SMPLX_PATH)
    smplx = SMPLX_Layer(SMPLX_PATH).cuda()

    output_folder = "results/" + os.path.basename(input_video).split(".")[0]
    pipeline = Pipeline(static_cam=static_camera)
    results = pipeline.__call__(
        input_video, output_folder, save_only_essential=True
    )

    # Downsample for viser visualization
    images = pipeline.images[:viser_total][::viser_subsample]
    if first_person_only:
        print("\n first person only!! \n ")
        world4d = pipeline.create_first_person_world4d(
            step=viser_subsample, total=viser_total
        )
    else:
        print("\n not first person !! \n")
        world4d = pipeline.create_world4d(
            step=viser_subsample, total=viser_total
        )
    world4d = {i: world4d[k] for i, k in enumerate(world4d)}

    # Get vertices
    all_verts = []
    for k in world4d:
        world3d = world4d[k]
        if len(world3d["track_id"]) == 0:  # no people
            continue
        rotmat = axis_angle_to_matrix(world3d["pose"].reshape(-1, 55, 3))
        verts = (
            smplx(
                global_orient=rotmat[:, :1].cuda(),
                body_pose=rotmat[:, 1:22].cuda(),
                betas=world3d["shape"].cuda(),
                transl=world3d["trans"].cuda(),
            )
            .vertices.cpu()
            .numpy()
        )

        world3d["vertices"] = verts
        all_verts.append(torch.tensor(verts, dtype=torch.bfloat16))

    all_verts = torch.cat(all_verts)  # S, 10475, 3
    [gv, gf, gc] = get_floor_mesh(all_verts, scale=2)

    print("here")

    # Viser
    if run_viser:
        server, gui = viser_vis_world4d(
            images,
            world4d,
            smplx.faces,
            floor=[gv, gf],
            init_fps=30 / viser_subsample,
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


if __name__ == "__main__":
    tyro.cli(main)

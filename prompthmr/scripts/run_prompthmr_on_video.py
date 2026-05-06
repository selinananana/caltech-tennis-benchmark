import os
import torch
import tyro
from typing import Optional

from prompthmr.data_config import SMPLX_PATH
from prompthmr.data_config import EXAMPLE_VIDEOS
from prompthmr.pipeline import Pipeline
from utils.video_alignment_utils import estimate_num_frames

import pdb

from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer



"""
conda activate phmr_pt26


CUDA_VISIBLE_DEVICES=2 python scripts/demo_video.py \
    --input_video /data/ilona/code/human_pose/PromptHMR/data/examples/ilona_inputs/cropped_court_recordings/caltech_players_1.mp4

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video /data/ilona/datasets/tennis_datasets/ilona_tennis_data/09_11/IMG_8226.MOV

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video data/examples/ilona_inputs/sept_11_ilonabrandon/brandon_crop_1.mov

CUDA_VISIBLE_DEVICES=0 python scripts/demo_video.py \
    --input_video /data/ilona/datasets/tennis_datasets/caltech_court_videos/all/09_11_16_30.mp4

CUDA_VISIBLE_DEVICES=0 python scripts/run_prompthmr_on_video.py \
    --input_video ../data/test_video/08_26_2025_10_31_03_000_court3_E_1_10_31.MOV \
    --run_viser
"""

first_person = True


def main(
    input_video=EXAMPLE_VIDEOS["boxing_short"],
    output_dir="results",
    static_camera=True,
    run_viser=False,
    viser_total=3000,
    viser_subsample=1,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    chunk_size: int = 500,
):
    print("ilona SMPLX_PATH: ", SMPLX_PATH)
    smplx = SMPLX_Layer(SMPLX_PATH).cuda()

    # TODO-ilona add base name filepath
    session_name = input_video.split("/")[-2]
    output_folder = (
        f"{output_dir}/{session_name}/" + os.path.basename(input_video).split(".")[0]
    )
    pipeline = Pipeline(static_cam=static_camera)
    
    
    # parse video title
    num_frames = estimate_num_frames(input_video)
    print(f"Estimated number of frames in video: {num_frames}")
    
    
    if num_frames > chunk_size and end_frame is None:
       for i in range(0, num_frames, chunk_size//2):
        
        end_frame = min(i + chunk_size, num_frames)
        print(f"Processing frames {i} to {end_frame} of {num_frames}")
        
        print("0. device: ", next(pipeline.smplx.parameters()).device)
        try:
            results = pipeline.__call__(
                input_video,
                output_folder,
                save_only_essential=True,
                start_frame=i,
                end_frame=end_frame-1,
                save_joint_info=True,
            )
            pipeline.images = None
            pipeline.results = None
            torch.cuda.empty_cache()
        except ValueError as e:
            if "No persons detected" in str(e):
                print(f"Skipping frames {i}-{end_frame} (no persons).")
                continue
            else:
                raise e

    else:
        results = pipeline.__call__(
            input_video, output_folder, save_only_essential=True, start_frame=start_frame, end_frame=end_frame, save_joint_info=True
        )


if __name__ == "__main__":
    tyro.cli(main)

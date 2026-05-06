"""
This file contains definitions of useful data structures and the paths
for the datasets and data files necessary to run the code.
Things you need to change: *_ROOT that indicate the path to each dataset
"""

# =============================================================================
# BASE PATHS - CHANGE THESE FOR YOUR SETUP
# =============================================================================

# Base directory for PromptHMR data — loaded from prompthmr/config.env via config.py.
# To change, edit environments.yaml and run: python switch_env.py <env>
import os as _os
from prompthmr.config import PROMPTHMR_DATA_ROOT, PROMPTHMR_PRETRAIN_ROOT

# smpl_wrapper.py reads PROMPTHMR_DATA_ROOT from os.environ at import time.
if PROMPTHMR_DATA_ROOT:
    _os.environ.setdefault("PROMPTHMR_DATA_ROOT", PROMPTHMR_DATA_ROOT)

# Please change ROOT to the root directory of your datasets
ROOT = "./"
ANN_ROOT = f"{PROMPTHMR_DATA_ROOT}/annotations"

# =============================================================================
# MODEL PATHS
# =============================================================================

# Pretrained model directory
PRETRAIN_DIR = f"{PROMPTHMR_PRETRAIN_ROOT}/pretrain"

# Body model paths
SMPLX_PATH = f"{PROMPTHMR_DATA_ROOT}/body_models/smplx"
SMPL_PATH = f"{PROMPTHMR_DATA_ROOT}/body_models/smpl"
SMPLX2SMPL = f"{PROMPTHMR_DATA_ROOT}/body_models/smplx2smpl.pkl"

# Specific model files
SMPLX_NEUTRAL_MODEL = f"{SMPLX_PATH}/SMPLX_NEUTRAL.npz"
SMPLX_NEUTRAL_ARRAY_MODEL = f"{SMPLX_PATH}/SMPLX_neutral_array_f32_slim.npz"

# =============================================================================
# PRETRAINED MODEL CHECKPOINTS
# =============================================================================

CHECKPOINTS = {
    # Detection and tracking
    "yolo": f"{PRETRAIN_DIR}/yolo11x.pt",
    "sam": f"{PRETRAIN_DIR}/sam_vit_h_4b8939.pth",
    "sam2": f"{PRETRAIN_DIR}/sam2_ckpts",
    "vitpose": f"{PRETRAIN_DIR}/vitpose-h-coco_25.pth",
    
    # SLAM and camera
    "droid": f"{PRETRAIN_DIR}/droid.pth",
    "droidcalib": f"{PRETRAIN_DIR}/droidcalib.pth",
    "camcalib": f"{PRETRAIN_DIR}/camcalib_sa_biased_l2.ckpt",
    
    # PromptHMR models
    "phmr": f"{PRETRAIN_DIR}/phmr/checkpoint.ckpt",
    "phmr_vid_config": f"{PRETRAIN_DIR}/phmr_vid/prhmr_release_002.yaml",
    "phmr_vid_ckpt": f"{PRETRAIN_DIR}/phmr_vid/prhmr_release_002.ckpt",
}

# =============================================================================
# DATASET PATHS
# =============================================================================

# Path to converted annotations
DATASET_FILES = {
    "EMDB": f"{ANN_ROOT}/emdb_mc_labels.npz",
    "3DPW_TEST": f"{ANN_ROOT}/3dpw_test_mc_labels.npz",
    "HI4D_TEST": f"{ANN_ROOT}/hi4d_test_mc_labels.npz",
    "CHI3D_VAL": f"{ANN_ROOT}/chi3d_val_mc_labels.npz",
    "COCO_VAL": f"{ANN_ROOT}/coco_val.npz",
    "RICH_TEST": f"{ANN_ROOT}/rich_test_mc_labels.npz",
}

# Path to image folders
DATASET_FOLDERS = {
    "EMDB": f"{ROOT}/EMDB",
    "3DPW_TEST": f"{ROOT}/3DPW",
    "HI4D_TEST": f"{ROOT}/HI4D",
    "CHI3D_VAL": f"{ROOT}/CHI3D",
    "COCO_VAL": f"{ROOT}/COCO",
    "RICH_TEST": f"{ROOT}/RICH",
}

# =============================================================================
# EXAMPLE PATHS
# =============================================================================

EXAMPLES_DIR = f"{PROMPTHMR_DATA_ROOT}/examples"
EXAMPLE_VIDEOS = {
    "caltech_players_1": f"{EXAMPLES_DIR}/ilona_inputs/cropped_court_recordings/caltech_players_1.mp4",
    "boxing_short": f"{EXAMPLES_DIR}/boxing_short.mp4",
}
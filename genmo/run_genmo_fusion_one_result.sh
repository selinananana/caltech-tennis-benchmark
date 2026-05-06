#!/bin/bash
# Fuse chunked GENMO results_{start}_{end}.pkl files into a single world4d_fused.pkl
# using prompthmr/scripts/fuse_results.py.
#
# Usage:
#   bash run_genmo_fusion_one_result.sh [--force]
#
# Edit folder_id and video_id below before running.
# TIMESTAMPS_PATH is auto-constructed from TIMESTAMPS_DIR + folder_id + video_id.
# Override externally if needed:
#   TIMESTAMPS_PATH=/path/to/video_timestamps.npy bash run_genmo_fusion_one_result.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# Body model data root (used by SMPLX layer in fuse_results.py)
export PROMPTHMR_DATA_ROOT="${PROMPTHMR_DATA_ROOT:-/mnt/datasets/body_models}"
# Python path: caltech-tennis-benchmark/prompthmr must be first so data_config.py is found
export PYTHONPATH="$PROMPTHMR_DIR:${PYTHONPATH:-}"

folder_id="01_23_2026_17_00_court2"
video_id="01_23_2026_17_00_17_000_2_W_02_18_10_24_610"

GENMO_FUSION_RESULTS_DIR="$GENMO_RESULTS_ROOT"
PKL_FILENAME="world4d_fused.pkl"
FORCE_FLAG=""

# Construct timestamps path from folder/video IDs (can be overridden externally)
TIMESTAMPS_PATH="${TIMESTAMPS_PATH:-$TIMESTAMPS_DIR/$folder_id/${video_id}_timestamps.npy}"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE_FLAG="--force"; shift ;;
        *) shift ;;
    esac
done

REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

echo "timestamps path: $TIMESTAMPS_PATH"

python scripts/fuse_results.py \
    --folder_name "$folder_id" \
    --video_name  "$video_id" \
    --pkl_filename "$PKL_FILENAME" \
    --timestamps  "$TIMESTAMPS_PATH" \
    --phmr_results_folder_name "$GENMO_FUSION_RESULTS_DIR" \
    --video_base_path "$VIDEO_STORAGE" \
    --calib_root "$CALIB_ROOT" \
    --incremental \
    ${FORCE_FLAG:+"$FORCE_FLAG"}

# Fix og_video_path: fuse_results.py stores the results folder name, but videos live
# under a different folder in VIDEO_STORAGE. Patch the pkl to use the correct relative path.
python -c "
import joblib, glob, os, sys

pkl_path = '$OUTPUT_PKL'
video_id = '$video_id'
video_storage = '$VIDEO_STORAGE'

if not os.path.isfile(pkl_path):
    sys.exit(0)

found = None
for ext in ['.MOV', '.mov', '.mp4', '.MP4']:
    matches = glob.glob(os.path.join(video_storage, '*', video_id + ext))
    if matches:
        folder = os.path.basename(os.path.dirname(matches[0]))
        found = f'{folder}/{video_id}'
        break

if found:
    print(f'[og_video_path fix] Patching: {found}')
    world4d = joblib.load(pkl_path)
    for frame_data in world4d.values():
        if isinstance(frame_data, dict) and 'og_video_path' in frame_data:
            frame_data['og_video_path'] = found
    joblib.dump(world4d, pkl_path)
else:
    print(f'[og_video_path fix] Warning: video not found for {video_id} under {video_storage}')
"


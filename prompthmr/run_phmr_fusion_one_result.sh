#!/bin/bash
# Fuse chunked PromptHMR results_{start}_{end}.pkl files into a single world_fuse.pkl
# using prompthmr/scripts/fuse_results.py.
#
# Usage:
#   bash run_phmr_fusion_one_result.sh [--force] [--skip_calibration]
#
# Edit folder_id and video_id below before running.
# TIMESTAMPS_PATH is auto-constructed from TIMESTAMPS_DIR + folder_id + video_id.
# Override externally if needed:
#   TIMESTAMPS_PATH=/path/to/video_timestamps.npy bash run_phmr_fusion_one_result.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

folder_id="01_23_2026_17_00_court2"
video_id="01_23_2026_16_59_47_000_2_E_01_18_20_30_998"

PHMR_RESULTS_DIR="$PROMPTHMR_RESULTS_ROOT"
PKL_FILENAME="world_fuse.pkl"
FORCE_FLAG=""
SKIP_CALIB_FLAG=""

# Construct timestamps path from folder/video IDs (can be overridden externally)
TIMESTAMPS_PATH="${TIMESTAMPS_PATH:-$TIMESTAMPS_DIR/$folder_id/${video_id}_timestamps.npy}"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE_FLAG="--force"; shift ;;
        --skip_calibration) SKIP_CALIB_FLAG="--skip_calibration"; shift ;;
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
    --incremental \
    --phmr_results_folder_name "$PHMR_RESULTS_DIR" \
    --video_base_path "$VIDEO_STORAGE" \
    --calib_root "$CALIB_ROOT" \
    ${FORCE_FLAG:+"$FORCE_FLAG"} \
    ${SKIP_CALIB_FLAG:+"$SKIP_CALIB_FLAG"}

#!/bin/bash
# Fuse chunked GVHMR results_{start}_{end}.pkl files into a single world4d_fused.pkl
# using prompthmr/scripts/fuse_results.py.
#
# Usage:
#   bash run_gvhmr_fusion_one_result.sh [--force]
#
# Edit folder_id and video_id below before running.
# TIMESTAMPS_PATH is auto-constructed from TIMESTAMPS_DIR + folder_id + video_id.
# Override externally if needed:
#   TIMESTAMPS_PATH=/path/to/video_timestamps.npy bash run_gvhmr_fusion_one_result.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# /mnt/datasets/calten_evals/gvhmr_results/01_28_2026_19_00_ath/01_28_2026_19_49_34_000_court1_X_1_20_17_12_816
folder_id="01_28_2026_19_00_ath"
video_id="01_28_2026_19_49_34_000_court1_X_1_20_17_12_816"

# GVHMR_RESULTS_DIR="$GVHMR_RESULTS_ROOT"
GVHMR_RESULTS_DIR="/mnt/datasets/calten_evals/gvhmr_results"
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
    --phmr_results_folder_name "$GVHMR_RESULTS_DIR" \
    --video_base_path "$VIDEO_STORAGE" \
    --calib_root "$CALIB_ROOT" \
    --incremental \
    ${FORCE_FLAG:+"$FORCE_FLAG"}

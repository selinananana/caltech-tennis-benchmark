#!/bin/bash
# Fuse chunked WHAM results into a single world4d_fused.pkl.
#
# Usage:
#   bash run_wham_fusion_one_result.sh [--force]
#
# Edit folder_id and video_id below before running.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

folder_id="01_23_2026_17_00_court2"
video_id="01_23_2026_16_59_47_000_2_E_01_18_20_30_998"

FORCE_FLAG=""

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE_FLAG="--force"; shift ;;
        *) shift ;;
    esac
done

cd "$WHAM_DIR"

python "wham_fuse_results.py" \
    --folder_name       "$folder_id" \
    --video_name        "$video_id" \
    --wham_results_root "$WHAM_RESULTS_ROOT" \
    --smpl_dir          "$WHAM_SMPL_DIR" \
    --dataset_root      "$TIMESTAMPS_DIR" \
    --calib_root        "$CALIB_ROOT" \
    --incremental \
    ${FORCE_FLAG:+"$FORCE_FLAG"}

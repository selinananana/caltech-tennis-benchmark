#!/bin/bash
# Fuse one TRAM result into world4d_fused.pkl using PromptHMR's fuse_results.py.
#
# Usage:
#   bash run_tram_fusion_one_result.sh [--force] [--skip_calibration]
#
# Edit folder_id and video_id below before running.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

folder_id="02_26_2026_16_30_court1"
video_id="02_26_2026_17_45_02_000_1_E_04_18_27_05_613"

TRAM_RESULTS_DIR="$TRAM_RESULTS_ROOT"
PKL_FILENAME="world4d_fused.pkl"
FORCE_FLAG=""
SKIP_CALIB_FLAG=""

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE_FLAG="--force"; shift ;;
        --skip_calibration) SKIP_CALIB_FLAG="--skip_calibration"; shift ;;
        *) shift ;;
    esac
done

timestamps_path="$TIMESTAMPS_DIR/$folder_id/${video_id}_timestamps.npy"

REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"
python scripts/fuse_results.py \
    --folder_name "$folder_id" \
    --video_name  "$video_id" \
    --pkl_filename "$PKL_FILENAME" \
    --timestamps "$timestamps_path" \
    --incremental \
    --phmr_results_folder_name "$TRAM_RESULTS_DIR" \
    --video_base_path "$VIDEO_STORAGE" \
    --calib_root "$CALIB_ROOT" \
    ${FORCE_FLAG:+"$FORCE_FLAG"} \
    ${SKIP_CALIB_FLAG:+"$SKIP_CALIB_FLAG"}

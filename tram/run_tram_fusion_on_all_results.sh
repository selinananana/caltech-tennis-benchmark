#!/bin/bash
# Fuse all TRAM results into world4d_fused.pkl using PromptHMR's fuse_results.py.
#
# Iterates over every folder_name / video_name combination under TRAM_RESULTS_ROOT
# and calls prompthmr/scripts/fuse_results.py for each.
#
# Options:
#   --start_from N        Skip the first N-1 items and start from item N (default: 1)
#   --force               Overwrite existing world4d_fused.pkl files
#   --skip_calibration    Skip videos that are missing camera calibration

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
START_FROM=1
FORCE_FLAG=""
SKIP_CALIB_FLAG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --start_from)
            START_FROM="$2"
            shift 2
            ;;
        --force)
            FORCE_FLAG="--force"
            shift
            ;;
        --skip_calibration)
            SKIP_CALIB_FLAG="--skip_calibration"
            shift
            ;;
        *)
            shift
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Paths (from config.env)
# ---------------------------------------------------------------------------
TRAM_RESULTS_DIR="$TRAM_RESULTS_ROOT"
PKL_FILENAME="world4d_fused.pkl"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/fusion_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to: $LOG_FILE"

# ---------------------------------------------------------------------------
# Count total combinations
# ---------------------------------------------------------------------------
total=0
for folder_path in "$TRAM_RESULTS_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        for video_path in "$folder_path"/*/; do
            if [ -d "$video_path" ]; then
                ((total++))
            fi
        done
    fi
done

echo "Found $total folder/video combinations to process"
if [ "$START_FROM" -gt 1 ]; then
    echo "Starting from item $START_FROM (skipping first $((START_FROM - 1)) items)"
fi
[ -n "$FORCE_FLAG" ] && echo "Force mode: overwriting existing $PKL_FILENAME"
[ -n "$SKIP_CALIB_FLAG" ] && echo "Skip calibration mode: skipping uncalibrated videos"
echo "=========================================="

# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
processed=0
failed=0
skipped=0
current=0

REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

for folder_path in "$TRAM_RESULTS_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")

        for video_path in "$folder_path"/*/; do
            if [ -d "$video_path" ]; then
                ((current++))

                if [ "$current" -lt "$START_FROM" ]; then
                    ((skipped++))
                    continue
                fi

                video_name=$(basename "$video_path")
                timestamps_path="$TIMESTAMPS_DIR/$folder_name/${video_name}_timestamps.npy"

                echo ""
                echo "Processing [$current/$total]: $folder_name / $video_name"

                if [ ! -f "$timestamps_path" ]; then
                    echo "⚠ Timestamps not found, skipping: $timestamps_path"
                    ((failed++))
                    echo "------------------------------------------"
                    continue
                fi

                python scripts/fuse_results.py \
                    --folder_name "$folder_name" \
                    --video_name "$video_name" \
                    --pkl_filename "$PKL_FILENAME" \
                    --timestamps "$timestamps_path" \
                    --incremental \
                    --phmr_results_folder_name "$TRAM_RESULTS_DIR" \
                    --video_base_path "$VIDEO_STORAGE" \
                    --calib_root "$CALIB_ROOT" \
                    --log_file "$LOG_FILE" \
                    ${FORCE_FLAG:+"$FORCE_FLAG"} \
                    ${SKIP_CALIB_FLAG:+"$SKIP_CALIB_FLAG"}

                if [ $? -eq 0 ]; then
                    echo "✓ Success: $folder_name / $video_name"
                    ((processed++))
                else
                    echo "✗ Failed:  $folder_name / $video_name"
                    ((failed++))
                fi

                echo "------------------------------------------"
            fi
        done
    fi
done

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total:     $total"
echo "  Skipped:   $skipped"
echo "  Processed: $processed"
echo "  Failed:    $failed"

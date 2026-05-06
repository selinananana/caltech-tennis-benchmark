#!/bin/bash
# Automatic calibration: If camera_pose_recovery_path doesn't exist, it will:
#   - Extract the first frame from the video
#   - Launch recover_camera_pose.py which opens the court annotator
#   - Wait for you to annotate the court points
#   - Save the calibration results
#
# --skip_calibration flag: Use this in batch mode to skip uncalibrated videos
# --force flag: Overwrite existing output files
#
# Set SKIP_UNCALIBRATED=true to skip uncalibrated videos in batch mode
# --start_from N: Skip the first N-1 items and start processing from item N
# --split SPLIT: Only process folders in the given dataset split (e.g. mini, mid)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# Parse command line arguments
START_FROM=1
FORCE_FLAG=""
SPLIT=""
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
        --split)
            SPLIT="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

# Base paths (from config.env)
RESULTS_DIR="$PROMPTHMR_RESULTS_ROOT"
PKL_FILENAME="world_fuse.pkl"

REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

# Set up logging: tee all output (stdout + stderr) to a timestamped log file
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/fusion_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to: $LOG_FILE"

# Build allowed-folders set from split (empty = all folders allowed)
ALLOWED_FOLDERS_FILE=$(mktemp)
if [ -n "$SPLIT" ]; then
    echo "Split: $SPLIT"
    python -c "
import yaml, sys
with open('$DATASET_CONFIG', 'r') as f:
    config = yaml.safe_load(f)
folders = config.get('subsets', {}).get('$SPLIT', [])
if not folders:
    print(f'Warning: split \"$SPLIT\" not found in dataset_config.yaml', file=sys.stderr)
for folder in folders:
    print(folder)
" > "$ALLOWED_FOLDERS_FILE"
    echo "Allowed folders for split '$SPLIT':"
    cat "$ALLOWED_FOLDERS_FILE"
else
    echo "Split: all folders"
fi

# Counter for progress
total=0
processed=0
failed=0
current=0

# Count total combinations first
for folder_path in "$RESULTS_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")
        # Skip if not in allowed split
        if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
            continue
        fi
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
echo "=========================================="

# Process each folder_name
for folder_path in "$RESULTS_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")

        # Skip if not in allowed split
        if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
            continue
        fi

        # Process each video_name within the folder
        for video_path in "$folder_path"/*/; do
            if [ -d "$video_path" ]; then
                ((current++))

                # Skip items before START_FROM
                if [ "$current" -lt "$START_FROM" ]; then
                    continue
                fi

                video_name=$(basename "$video_path")

                # Construct timestamps path
                timestamps_path="$TIMESTAMPS_DIR/$folder_name/${video_name}_timestamps.npy"

                echo ""
                echo "Processing [$current/$total]: $folder_name / $video_name"
                echo "Timestamps: $timestamps_path"
                
                # Check if timestamps file exists
                if [ -f "$timestamps_path" ]; then
                    python scripts/fuse_results.py \
                        --folder_name "$folder_name" \
                        --video_name "$video_name" \
                        --pkl_filename "$PKL_FILENAME" \
                        --timestamps "$timestamps_path" \
                        --incremental \
                        --phmr_results_folder_name "$PROMPTHMR_RESULTS_ROOT" \
                        --video_base_path "$VIDEO_STORAGE" \
                        --calib_root "$CALIB_ROOT" \
                        ${FORCE_FLAG:+"$FORCE_FLAG"} \
                        --log_file "$LOG_FILE"
                        
                    if [ $? -eq 0 ]; then
                        echo "✓ Success: $folder_name / $video_name"
                        ((processed++))
                    else
                        echo "✗ Failed: $folder_name / $video_name"
                        ((failed++))
                    fi
                else
                    echo "⚠ Warning: Timestamps file not found, skipping: $timestamps_path"
                    ((failed++))
                fi
                
                echo "------------------------------------------"
            fi
        done
    fi
done

rm -f "$ALLOWED_FOLDERS_FILE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total:     $total"
echo "  Skipped:   $((START_FROM - 1))"
echo "  Processed: $processed"
echo "  Failed:    $failed"
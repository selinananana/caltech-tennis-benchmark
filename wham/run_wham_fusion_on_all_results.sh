#!/bin/bash
# Fuse all WHAM results_{start}_{end}.pkl files into world4d_fused.pkl.
#
# Iterates over every folder_name / video_name combination under WHAM_RESULTS_ROOT
# and calls wham_fuse_results.py for each.
#
# Options:
#   --start_from N   Skip the first N-1 items and start from item N (default: 1)
#   --force          Overwrite existing world4d_fused.pkl files
#   --max_num_pkl N  Limit number of chunk PKLs processed per video (for debugging)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
START_FROM=1
FORCE_FLAG=""
SPLIT=""
MAX_NUM_PKL=""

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
        --max_num_pkl)
            MAX_NUM_PKL="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Build allowed-folders set from split (empty = all folders allowed)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Count total combinations
# ---------------------------------------------------------------------------
total=0
for folder_path in "$WHAM_RESULTS_ROOT"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")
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
echo "SMPL dir: $WHAM_SMPL_DIR"
[ -n "$FORCE_FLAG" ] && echo "Force mode: overwriting existing world4d_fused.pkl"
echo "=========================================="

# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
processed=0
failed=0
skipped=0
current=0

cd "$WHAM_DIR"

for folder_path in "$WHAM_RESULTS_ROOT"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")

        if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
            continue
        fi

        for video_path in "$folder_path"/*/; do
            if [ -d "$video_path" ]; then
                ((current++))

                if [ "$current" -lt "$START_FROM" ]; then
                    ((skipped++))
                    continue
                fi

                video_name=$(basename "$video_path")

                echo ""
                echo "Processing [$current/$total]: $folder_name / $video_name"

                MAX_PKL_FLAG=""
                if [ -n "$MAX_NUM_PKL" ]; then
                    MAX_PKL_FLAG="--max_num_pkl $MAX_NUM_PKL"
                fi

                python "wham_fuse_results.py" \
                    --folder_name       "$folder_name" \
                    --video_name        "$video_name" \
                    --wham_results_root "$WHAM_RESULTS_ROOT" \
                    --smpl_dir          "$WHAM_SMPL_DIR" \
                    --dataset_root      "$TIMESTAMPS_DIR" \
                    --calib_root        "$CALIB_ROOT" \
                    --incremental \
                    ${FORCE_FLAG:+"$FORCE_FLAG"} \
                    $MAX_PKL_FLAG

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

rm -f "$ALLOWED_FOLDERS_FILE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total:     $total"
echo "  Skipped:   $skipped"
echo "  Processed: $processed"
echo "  Failed:    $failed"

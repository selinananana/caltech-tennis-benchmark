#!/bin/bash
# Fuse chunked GENMO results_{start}_{end}.pkl files into world4d_fused.pkl
# for all session/video folders under GENMO_RESULTS_ROOT.
#
# Options:
#   --force          Overwrite existing world4d_fused.pkl files
#   --start_from N   Skip the first N-1 items and start processing from item N
#   --split SPLIT    Only process folders in the given dataset split (e.g. mini, mid)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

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

GENMO_FUSION_RESULTS_DIR="$GENMO_RESULTS_ROOT"
PKL_FILENAME="world4d_fused.pkl"

REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

# Set up logging
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/genmo_fusion_$(date +%Y%m%d_%H%M%S).log"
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

total=0
processed=0
failed=0
current=0

# Count total combinations first
for folder_path in "$GENMO_FUSION_RESULTS_DIR"/*/; do
    [ -d "$folder_path" ] || continue
    folder_name=$(basename "$folder_path")
    if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
        continue
    fi
    for video_path in "$folder_path"/*/; do
        [ -d "$video_path" ] || continue
        # Only count dirs that contain at least one results_*.pkl
        if ls "$video_path"results_*.pkl &>/dev/null; then
            ((total++))
        fi
    done
done

echo "Found $total folder/video combinations to process"
if [ "$START_FROM" -gt 1 ]; then
    echo "Starting from item $START_FROM (skipping first $((START_FROM - 1)) items)"
fi
echo "=========================================="

for folder_path in "$GENMO_FUSION_RESULTS_DIR"/*/; do
    [ -d "$folder_path" ] || continue
    folder_name=$(basename "$folder_path")

    if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
        continue
    fi

    for video_path in "$folder_path"/*/; do
        [ -d "$video_path" ] || continue
        # Skip dirs with no chunked results
        ls "$video_path"results_*.pkl &>/dev/null || continue

        ((current++))
        if [ "$current" -lt "$START_FROM" ]; then
            continue
        fi

        video_name=$(basename "$video_path")
        timestamps_path="$TIMESTAMPS_DIR/$folder_name/${video_name}_timestamps.npy"

        echo ""
        echo "Processing [$current/$total]: $folder_name / $video_name"
        echo "Timestamps: $timestamps_path"

        if [ ! -f "$timestamps_path" ]; then
            echo "⚠ Warning: timestamps file not found, skipping: $timestamps_path"
            ((failed++))
            echo "------------------------------------------"
            continue
        fi

        output_pkl="$video_path/$PKL_FILENAME"

        python scripts/fuse_results.py \
            --folder_name "$folder_name" \
            --video_name  "$video_name" \
            --pkl_filename "$PKL_FILENAME" \
            --timestamps  "$timestamps_path" \
            --phmr_results_folder_name "$GENMO_FUSION_RESULTS_DIR" \
            --video_base_path "$VIDEO_STORAGE" \
            --calib_root "$CALIB_ROOT" \
            --incremental \
            --log_file "$LOG_FILE" \
            ${FORCE_FLAG:+"$FORCE_FLAG"}

        if [ $? -eq 0 ]; then
            echo "✓ Success: $folder_name / $video_name"
            ((processed++))
            # Fix og_video_path: fuse_results.py stores the results folder name, but videos live
            # under a different folder in VIDEO_STORAGE. Patch the pkl to use the correct path.
            python -c "
import joblib, glob, os, sys
pkl_path = '$output_pkl'
video_id = '$video_name'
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
    print(f'[og_video_path fix] {found}')
    world4d = joblib.load(pkl_path)
    for frame_data in world4d.values():
        if isinstance(frame_data, dict) and 'og_video_path' in frame_data:
            frame_data['og_video_path'] = found
    joblib.dump(world4d, pkl_path)
else:
    print(f'[og_video_path fix] Warning: video not found for {video_id}')
"
        else
            echo "✗ Failed: $folder_name / $video_name"
            ((failed++))
        fi

        echo "------------------------------------------"
    done
done

rm -f "$ALLOWED_FOLDERS_FILE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total:     $total"
echo "  Skipped:   $((START_FROM - 1))"
echo "  Processed: $processed"
echo "  Failed:    $failed"


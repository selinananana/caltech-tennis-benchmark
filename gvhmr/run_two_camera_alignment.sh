#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# Base paths (from config.env)
RESULTS_DIR="$GVHMR_RESULTS_ROOT"
OUTPUT_BASE_DIR="$TWO_CAM_ANALYSIS/gvhmr"
CALIBRATION_DIR="$CALIB_ROOT"
VIDEO_DIR="$VIDEO_STORAGE"
FIND_OVERLAPS_SCRIPT="$DATASET_SUMMARY_DIR/find_overlapping_results.py"

# ============================================================
# Video folders to process (comment out ones you don't want)
# ============================================================
VIDEO_FOLDERS=(
    "01_23_2026_17_00_court2"
    "01_28_2026_16_30_ath"
    "01_28_2026_19_00_ath"
    "09_18_2025_16_15_court5"
    "10_02_2025_08_00_court5"
    "10_16_2025_16_00_court5"
    "10_16_2025_16_51_court2"
    # "02_18_2026_16_30_court1"
    # "02_24_2026_16_30_court1"
    # "02_25_2026_16_30_court1"
    # "02_26_2026_16_30_court1"
    # "02_27_16_30_2026_court1"
    # "03_03_2026_16_30_court6"
    # "03_04_2026_16_30_court1"
    # "03_05_2026_16_30_court1"
    # "03_06_2026_16_30_court1"
    # "03_09_2026_17_00_court1"
    # "03_11_2026_16_30_court1"
)

# Default visualization parameters
START_OFFSET=-200
END_OFFSET=200
OFFSET_STEP=25
CHUNK_SIZE=1000
FORCE=false

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force)   FORCE=true;   shift ;;
        --start_offset) START_OFFSET="$2"; shift 2 ;;
        --end_offset)   END_OFFSET="$2";   shift 2 ;;
        --chunk_size)   CHUNK_SIZE="$2";   shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Change to prompthmr directory (visualization scripts live there)
REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

echo "=============================================="
echo "TWO-CAMERA ALIGNMENT (GVHMR)"
echo "=============================================="
echo ""
echo "Parameters:"
echo "  Start offset:      ${START_OFFSET}ms"
echo "  End offset:        ${END_OFFSET}ms"
echo "  Chunk size:        ${CHUNK_SIZE} frames"
echo "  Force:             ${FORCE}"
echo "  Output base:       ${OUTPUT_BASE_DIR}"
echo ""

# Counters
total_pairs=0
processed=0
failed=0
skipped=0

for FOLDER in "${VIDEO_FOLDERS[@]}"; do

    echo ""
    echo "=============================================="
    echo "Folder: $FOLDER"
    echo "=============================================="

    # Per-folder overlaps cache
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/${FOLDER}/temporal-overlaps.json"
    mkdir -p "$OUTPUT_BASE_DIR/${FOLDER}"

    if [ "$FORCE" = true ] || [ ! -f "$OVERLAPS_JSON" ]; then
        echo "Finding overlapping video pairs for $FOLDER..."
        python "$FIND_OVERLAPS_SCRIPT" \
            --results_dir "$RESULTS_DIR" \
            --output_base_dir "$OUTPUT_BASE_DIR/${FOLDER}" \
            --output_filename "temporal-overlaps.json" \
            --fused_filename world4d_fused.pkl \
            --folder "$FOLDER"

        if [ $? -ne 0 ]; then
            echo "  Error: Failed to find overlapping videos for $FOLDER"
            continue
        fi
    else
        echo "  Using cached overlaps: $OVERLAPS_JSON"
    fi

    if [ ! -f "$OVERLAPS_JSON" ]; then
        echo "  Error: Overlaps JSON not found at $OVERLAPS_JSON"
        continue
    fi

    # Extract pairs for this folder
    PAIRS_FILE=$(mktemp)
    python -c "
import json, sys
with open('$OVERLAPS_JSON', 'r') as f:
    data = json.load(f)
pairs = data.get('2-camera-temporal', [])
for pair in pairs:
    folder = pair['folder']
    if folder != '$FOLDER':
        continue
    video1 = pair['videos'][0]
    video2 = pair['videos'][1]
    pkl1 = pair['pkl_paths'][0]
    pkl2 = pair['pkl_paths'][1]
    overlap_ms = pair['overlap_ms']
    print(f'{folder}|{video1}|{video2}|{pkl1}|{pkl2}|{overlap_ms}')
" > "$PAIRS_FILE"

    while IFS='|' read -r folder_name video1 video2 pkl1 pkl2 overlap_ms <&3; do
        ((total_pairs++))

        overlap_sec=$((overlap_ms / 1000))
        output_dir="$OUTPUT_BASE_DIR/$folder_name/${video1}__${video2}"
        video_title="${video1}__${video2}"

        echo ""
        echo "  ----------------------------------------"
        echo "  Pair [$total_pairs]: Overlap ${overlap_sec}s"
        echo "    Video 1: $video1"
        echo "    Video 2: $video2"

        if [ "$FORCE" = false ] && [ -f "$output_dir/${video_title}.mp4" ]; then
            echo "    Skipping: output already exists"
            ((skipped++))
            continue
        fi

        echo "    Output: $output_dir"
        mkdir -p "$output_dir"

        # Copy calibration images
        for v in "$video1" "$video2"; do
            calib_img="$CALIBRATION_DIR/$folder_name/$v/frame_first/frame_first_camera_on_court.png"
            calib_viz="$CALIBRATION_DIR/$folder_name/$v/frame_first/frame_first_court_annotations_calibration_viz.jpg"
            [ -f "$calib_img" ] && cp "$calib_img" "$output_dir/${v}_calibration.png" || echo "    Warning: calib image missing for $v"
            [ -f "$calib_viz" ] && cp "$calib_viz" "$output_dir/${v}_calibration_viz.jpg" || echo "    Warning: calib viz missing for $v"
        done

        calib_json_1="$CALIBRATION_DIR/$folder_name/$video1/frame_first/frame_first_court_annotations_calibration.json"
        calib_json_2="$CALIBRATION_DIR/$folder_name/$video2/frame_first/frame_first_court_annotations_calibration.json"

        FORCE_ARG=""
        [ "$FORCE" = true ] && FORCE_ARG="--force"

        python visualization_scripts/visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py \
            --world4d_path_1 "$pkl1" \
            --world4d_path_2 "$pkl2" \
            --output_dir "$output_dir" \
            --start_offset "$START_OFFSET" \
            --end_offset "$END_OFFSET" \
            --offset_step "$OFFSET_STEP" \
            --chunk_size "$CHUNK_SIZE" \
            --calibrate_frame_subset "4" \
            --n_jobs -1 \
            --calib_json_path_1 "$calib_json_1" \
            --calib_json_path_2 "$calib_json_2" \
            --video_base_path "$VIDEO_DIR" \
            --video_base_path_1 "$VIDEO_DIR/$folder_name/${video1}" \
            --video_base_path_2 "$VIDEO_DIR/$folder_name/${video2}" \
            --timestamps_path_1 "$VIDEO_DIR/$folder_name/${video1}_timestamps.npy" \
            --timestamps_path_2 "$VIDEO_DIR/$folder_name/${video2}_timestamps.npy" \
            $FORCE_ARG \
            2>&1 | tee "$output_dir/output_log.txt"

        if [ $? -eq 0 ]; then
            echo "    Success"
            ((processed++))
        else
            echo "    Failed"
            ((failed++))
        fi
    done 3< "$PAIRS_FILE"

    rm -f "$PAIRS_FILE"
done

echo ""
echo "=========================================="
echo "Done. Processed: $processed  Failed: $failed  Skipped: $skipped  Total: $total_pairs"
echo "=========================================="

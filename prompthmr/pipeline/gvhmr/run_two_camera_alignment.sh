#!/bin/bash

# Base paths
RESULTS_DIR="/Volumes/ilona_seagate/tennis_dataset/gvhmr_results"
OUTPUT_BASE_DIR="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr/temp_frames/march_17/gvhmr_mini_two_camera_fusion"
CALIBRATION_DIR="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/calibration_results"
FIND_OVERLAPS_SCRIPT="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/dataset_summary/find_overlapping_results.py"
DATASET_CONFIG="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/dataset_config.yaml"
VIDEO_DIR="/Volumes/ilona_seagate/tennis_dataset/full_dataset"

# Default visualization parameters
START_OFFSET=-2000
END_OFFSET=2000
OFFSET_STEP=200
CHUNK_SIZE=1000
MAX_RENDER_FRAMES=1000
MAX_FUSED_FRAMES=1000
FORCE=false
SPLIT="mini"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)   SPLIT="$2";   shift 2 ;;
        --force)   FORCE=true;   shift ;;
        --start_offset) START_OFFSET="$2"; shift 2 ;;
        --end_offset)   END_OFFSET="$2";   shift 2 ;;
        --chunk_size)   CHUNK_SIZE="$2";   shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Change to prompthmr directory
cd /Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr

echo "=============================================="
echo "TWO-CAMERA ALIGNMENT - GVHMR"
echo "=============================================="
echo ""
echo "Parameters:"
echo "  Split:             ${SPLIT:-full}"
echo "  Start offset:      ${START_OFFSET}ms"
echo "  End offset:        ${END_OFFSET}ms"
echo "  Chunk size:        ${CHUNK_SIZE} frames"
echo "  Max render frames: ${MAX_RENDER_FRAMES}"
echo "  Max fused frames:  ${MAX_FUSED_FRAMES}"
echo "  Force:             ${FORCE}"
echo ""

# Path to the JSON file (split-specific to avoid cache collisions)
if [ -n "$SPLIT" ]; then
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps-${SPLIT}.json"
else
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps.json"
fi

# Step 1: Run the Python script to find overlapping videos (unless cached and not forcing)
FOLDER_ARG=""
if [ -n "$SPECIFIC_FOLDER" ]; then
    FOLDER_ARG="--folder $SPECIFIC_FOLDER"
fi

if [ "$FORCE" = true ] || [ ! -f "$OVERLAPS_JSON" ]; then
    echo "Finding overlapping video pairs..."
    if [ -n "$SPECIFIC_FOLDER" ]; then
        echo "Processing only folder: $SPECIFIC_FOLDER"
    fi

    OVERLAPS_FILENAME=$(basename "$OVERLAPS_JSON")
    SPLIT_ARG=""
    if [ -n "$SPLIT" ]; then
        SPLIT_ARG="--split $SPLIT --dataset_config $DATASET_CONFIG"
    fi
    python "$FIND_OVERLAPS_SCRIPT" \
        --results_dir "$RESULTS_DIR" \
        --output_base_dir "$OUTPUT_BASE_DIR" \
        --output_filename "$OVERLAPS_FILENAME" \
        --fused_filename "world4d_fused.pkl" \
        $FOLDER_ARG \
        $SPLIT_ARG

    if [ $? -ne 0 ]; then
        echo "Error: Failed to find overlapping videos"
        exit 1
    fi
else
    echo "Using cached overlaps from: $OVERLAPS_JSON"
    echo "  (Use --force to recalculate)"
fi

if [ ! -f "$OVERLAPS_JSON" ]; then
    echo "Error: Overlaps JSON not found at $OVERLAPS_JSON"
    exit 1
fi

echo ""
echo "=============================================="
echo "Processing video pairs..."
echo "=============================================="

# Counters
total_pairs=0
processed=0
failed=0
skipped=0

# Read the JSON and process each pair
# Use Python to extract pairs from JSON (more robust than jq)
# Write to temp file first to avoid pipe buffering issues with tqdm output
PAIRS_FILE=$(mktemp)
python -c "
import json, sys, yaml
from pathlib import Path

# Load split folder filter (if specified)
split = '$SPLIT'
allowed_folders = None
if split:
    config_path = '$DATASET_CONFIG'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    allowed_folders = set(config.get('subsets', {}).get(split, []))
    if not allowed_folders:
        print(f'Warning: split \"{split}\" not found in dataset_config.yaml', file=sys.stderr)

with open('$OVERLAPS_JSON', 'r') as f:
    data = json.load(f)

pairs = data.get('2-camera-temporal', [])
for pair in pairs:
    folder = pair['folder']
    if allowed_folders is not None and folder not in allowed_folders:
        continue
    video1 = pair['videos'][0]
    video2 = pair['videos'][1]
    pkl1 = pair['pkl_paths'][0]
    pkl2 = pair['pkl_paths'][1]
    overlap_ms = pair['overlap_ms']
    print(f'{folder}|{video1}|{video2}|{pkl1}|{pkl2}|{overlap_ms}')
" > "$PAIRS_FILE"

# Use file descriptor 3 to avoid stdin being consumed by commands inside the loop
while IFS='|' read -r folder_name video1 video2 pkl1 pkl2 overlap_ms <&3; do
    ((total_pairs++))

    overlap_sec=$((overlap_ms / 1000))

    echo ""
    echo "  ----------------------------------------"
    echo "  Pair [$total_pairs]: Overlap ${overlap_sec}s"
    echo "    Folder:  $folder_name"
    echo "    Video 1: $video1"
    echo "    Video 2: $video2"

    # Create output directory
    output_dir="$OUTPUT_BASE_DIR/$folder_name/${video1}__${video2}"
    video_title="${video1}__${video2}"

    # Check if output already exists (unless force is enabled)
    if [ "$FORCE" = false ] && [ -f "$output_dir/${video_title}.mp4" ]; then
        echo "    Skipping: Video already exists"
        ((skipped++))
        continue
    fi

    echo "    Output: $output_dir"

    # Create output directory
    mkdir -p "$output_dir"

    # Copy calibration images for both videos
    calib_img_1="$CALIBRATION_DIR/$folder_name/$video1/frame_first/frame_first_camera_on_court.png"
    calib_img_2="$CALIBRATION_DIR/$folder_name/$video2/frame_first/frame_first_camera_on_court.png"
    calib_viz_1="$CALIBRATION_DIR/$folder_name/$video1/frame_first/frame_first_court_annotations_calibration_viz.jpg"
    calib_viz_2="$CALIBRATION_DIR/$folder_name/$video2/frame_first/frame_first_court_annotations_calibration_viz.jpg"
    calib_json_1="$CALIBRATION_DIR/$folder_name/$video1/frame_first/frame_first_court_annotations_calibration.json"
    calib_json_2="$CALIBRATION_DIR/$folder_name/$video2/frame_first/frame_first_court_annotations_calibration.json"

    if [ -f "$calib_img_1" ]; then
        cp "$calib_img_1" "$output_dir/${video1}_calibration.png"
        echo "    Copied calibration image for $video1"
    else
        echo "    Warning: Calibration image not found for $video1"
    fi

    if [ -f "$calib_viz_1" ]; then
        cp "$calib_viz_1" "$output_dir/${video1}_calibration_viz.jpg"
        echo "    Copied calibration viz for $video1"
    else
        echo "    Warning: Calibration viz not found for $video1"
    fi

    if [ -f "$calib_img_2" ]; then
        cp "$calib_img_2" "$output_dir/${video2}_calibration.png"
        echo "    Copied calibration image for $video2"
    else
        echo "    Warning: Calibration image not found for $video2"
    fi

    if [ -f "$calib_viz_2" ]; then
        cp "$calib_viz_2" "$output_dir/${video2}_calibration_viz.jpg"
        echo "    Copied calibration viz for $video2"
    else
        echo "    Warning: Calibration viz not found for $video2"
    fi

    # Build force argument
    FORCE_ARG=""
    if [ "$FORCE" = true ]; then
        FORCE_ARG="--force"
    fi

    # Run the visualization script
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
        --video_base_path_1 "$VIDEO_DIR/$folder_name/${video1}" \
        --video_base_path_2 "$VIDEO_DIR/$folder_name/${video2}" \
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

# Clean up temp file
rm -f "$PAIRS_FILE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Overlaps JSON: $OVERLAPS_JSON"
echo "=========================================="

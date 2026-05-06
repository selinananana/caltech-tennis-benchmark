#!/bin/bash

# Base paths
RESULTS_DIR="/Volumes/ilona_seagate/tennis_dataset/gvhmr_results"
OUTPUT_BASE_DIR="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr/temp_frames/march_17/gvhmr_mini_multi_camera_fusion"
CALIBRATION_DIR="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/calibration_results"
FIND_OVERLAPS_SCRIPT="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/dataset_summary/find_overlapping_results.py"
DATASET_CONFIG="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/dataset_config.yaml"
VIDEO_DIR="/Volumes/ilona_seagate/tennis_dataset/full_dataset"

# Default parameters
START_OFFSET=-2000
END_OFFSET=2000
OFFSET_STEP=200
CHUNK_SIZE=1000
MAX_RENDER_FRAMES=1000
FORCE=false
SPLIT="mini"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)        SPLIT="$2";        shift 2 ;;
        --force)        FORCE=true;        shift ;;
        --start_offset) START_OFFSET="$2"; shift 2 ;;
        --end_offset)   END_OFFSET="$2";   shift 2 ;;
        --chunk_size)   CHUNK_SIZE="$2";   shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Change to prompthmr directory
cd /Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr

echo "=============================================="
echo "MULTI-CAMERA ALIGNMENT (3+ cameras) - GVHMR"
echo "=============================================="
echo ""
echo "Parameters:"
echo "  Split:             ${SPLIT:-full}"
echo "  Start offset:      ${START_OFFSET}ms"
echo "  End offset:        ${END_OFFSET}ms"
echo "  Chunk size:        ${CHUNK_SIZE} frames"
echo "  Max render frames: ${MAX_RENDER_FRAMES}"
echo "  Force:             ${FORCE}"
echo ""

# Path to the JSON file (split-specific to avoid cache collisions)
if [ -n "$SPLIT" ]; then
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps-${SPLIT}.json"
else
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps.json"
fi

# Step 1: Run find_overlapping_results.py (unless cached and not forcing)
FOLDER_ARG=""
if [ -n "$SPECIFIC_FOLDER" ]; then
    FOLDER_ARG="--folder $SPECIFIC_FOLDER"
fi

if [ "$FORCE" = true ] || [ ! -f "$OVERLAPS_JSON" ]; then
    echo "Finding overlapping video groups..."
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
echo "Processing multi-camera groups (3+ cameras)..."
echo "=============================================="

# Counters
total_groups=0
processed=0
failed=0
skipped=0

# Extract temporal combinations from the JSON, keeping only MAXIMAL groups per folder.
# A group is maximal if no larger group in the same folder contains all its videos as a subset.
# This avoids running the multi-camera script redundantly on 3-camera subsets when a
# 4-camera (or larger) group already covers all of those cameras.
# Output format per line: folder|overlap_ms|num_cams|video1,video2,...|pkl1,pkl2,...
COMBINATIONS_FILE=$(mktemp)
python -c "
import json, sys, yaml
from pathlib import Path

split = '$SPLIT'
allowed_folders = None
if split:
    config_path = '$DATASET_CONFIG'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    allowed_folders = set(config.get('subsets', {}).get(split, []))
    if not allowed_folders:
        print(f'Warning: split \\\"{split}\\\" not found in dataset_config.yaml', file=sys.stderr)

with open('$OVERLAPS_JSON', 'r') as f:
    data = json.load(f)

# Collect all candidate entries per folder across camera counts
from collections import defaultdict
folder_entries = defaultdict(list)

for camera_count in [3, 4]:
    key = f'{camera_count}-camera-temporal'
    for entry in data.get(key, []):
        folder = entry['folder']
        if allowed_folders is not None and folder not in allowed_folders:
            continue
        folder_entries[folder].append(entry)

# For each folder, keep only maximal groups (not strict subsets of any larger group)
for folder, entries in folder_entries.items():
    # Sort descending by number of cameras so larger groups come first
    entries_sorted = sorted(entries, key=lambda e: len(e['videos']), reverse=True)
    kept = []
    for entry in entries_sorted:
        video_set = set(entry['videos'])
        # Skip if this group is a strict subset of any already-kept (larger) group
        if any(video_set < set(k['videos']) for k in kept):
            continue
        kept.append(entry)
    for entry in kept:
        videos = entry['videos']
        pkls = entry['pkl_paths']
        overlap_ms = entry['overlap_ms']
        print(f'{folder}|{overlap_ms}|{len(videos)}|{\",\".join(videos)}|{\",\".join(pkls)}')
" > "$COMBINATIONS_FILE"

# Use file descriptor 3 to avoid stdin being consumed by commands inside the loop
while IFS='|' read -r folder_name overlap_ms num_cams videos_str pkls_str <&3; do
    ((total_groups++))

    overlap_sec=$((overlap_ms / 1000))

    # Split comma-separated videos and pkls into arrays
    IFS=',' read -ra videos <<< "$videos_str"
    IFS=',' read -ra pkls   <<< "$pkls_str"

    # Build video title: video1__video2__video3
    video_title="${videos[0]}"
    for (( i=1; i<${#videos[@]}; i++ )); do
        video_title="${video_title}__${videos[$i]}"
    done

    echo ""
    echo "  ----------------------------------------"
    echo "  Group [$total_groups]: ${num_cams}-camera, Overlap ${overlap_sec}s"
    echo "    Folder: $folder_name"
    for v in "${videos[@]}"; do
        echo "    Video:  $v"
    done

    output_dir="$OUTPUT_BASE_DIR/$folder_name/$video_title"

    # Check if output already exists (unless force is enabled)
    if [ "$FORCE" = false ] && [ -f "$output_dir/world4d_fused.pkl" ]; then
        echo "    Skipping: world4d_fused.pkl already exists"
        ((skipped++))
        continue
    fi

    echo "    Output: $output_dir"
    mkdir -p "$output_dir"

    # Copy calibration images for all cameras
    for video in "${videos[@]}"; do
        calib_img="$CALIBRATION_DIR/$folder_name/$video/frame_first/frame_first_camera_on_court.png"
        calib_viz="$CALIBRATION_DIR/$folder_name/$video/frame_first/frame_first_court_annotations_calibration_viz.jpg"

        if [ -f "$calib_img" ]; then
            cp "$calib_img" "$output_dir/${video}_calibration.png"
            echo "    Copied calibration image for $video"
        else
            echo "    Warning: Calibration image not found for $video"
        fi

        if [ -f "$calib_viz" ]; then
            cp "$calib_viz" "$output_dir/${video}_calibration_viz.jpg"
            echo "    Copied calibration viz for $video"
        else
            echo "    Warning: Calibration viz not found for $video"
        fi
    done

    # Build video base paths and calib json paths arrays
    video_base_paths=()
    calib_json_paths=()
    for video in "${videos[@]}"; do
        video_base_paths+=("$VIDEO_DIR/$folder_name/${video}")
        calib_json_paths+=("$CALIBRATION_DIR/$folder_name/${video}/frame_first/frame_first_court_annotations_calibration.json")
    done

    # Build force argument
    FORCE_ARG=""
    if [ "$FORCE" = true ]; then
        FORCE_ARG="--force"
    fi

    # Run the multi-camera alignment script
    python visualization_scripts/visualize_time_calibrated_processed_world4ds_multialign.py \
        --world4d_paths "${pkls[@]}" \
        --output_dir "$output_dir" \
        --start_offset "$START_OFFSET" \
        --end_offset "$END_OFFSET" \
        --offset_step "$OFFSET_STEP" \
        --chunk_size "$CHUNK_SIZE" \
        --calibrate_frame_subset 4 \
        --video_base_paths "${video_base_paths[@]}" \
        --calib_json_paths "${calib_json_paths[@]}" \
        $FORCE_ARG \
        2>&1 | tee "$output_dir/output_log.txt"

    python_exit=${PIPESTATUS[0]}
    if [ $python_exit -eq 0 ]; then
        echo "    Success"
        ((processed++))
    else
        echo "    Failed (exit code $python_exit)"
        ((failed++))
    fi
done 3< "$COMBINATIONS_FILE"

# Clean up temp file
rm -f "$COMBINATIONS_FILE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total groups: $total_groups"
echo "  Processed:    $processed"
echo "  Skipped:      $skipped"
echo "  Failed:       $failed"
echo "  Overlaps JSON: $OVERLAPS_JSON"
echo "=========================================="

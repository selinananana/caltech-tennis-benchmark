#!/bin/bash

# fuse results:

# Parse command line arguments
START_FROM=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --start_from)
            START_FROM="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

# Base paths
RESULTS_DIR="/Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/"
TIMESTAMPS_DIR="/Volumes/ilona_seagate/tennis_dataset/mocap_videos/"
PKL_FILENAME="world_fuse.pkl"

camera_pose_recovery_dir="../mocap_stuff"
phmr_results_folder_name="/Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/"

# Change to prompthmr directory
cd /Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr

# Counter for progress
total=0
processed=0
failed=0
current=0

# Count total combinations first
for folder_path in "$RESULTS_DIR"/*/; do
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
echo "=========================================="

# Process each folder_name
for folder_path in "$RESULTS_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")
        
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
                    python ../prompthmr/scripts/fuse_results.py \
                        --folder_name "$folder_name" \
                        --video_name "$video_name" \
                        --pkl_filename "$PKL_FILENAME" \
                        --timestamps "$timestamps_path" \
                        --camera_pose_recovery_dir "$camera_pose_recovery_dir" \
                        --phmr_results_folder_name "$phmr_results_folder_name" \
                        --video_base_path "$TIMESTAMPS_DIR" \
                        --calib_filename "frame_first_annotations_calibration.json" \
                        --world_bounds -2 6.08 -2 7.6 -1 5 \
                        --force
                        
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

echo ""
echo "=========================================="
echo "Processing complete!"
echo "  Total:     $total"
echo "  Skipped:   $((START_FROM - 1))"
echo "  Processed: $processed"
echo "  Failed:    $failed"
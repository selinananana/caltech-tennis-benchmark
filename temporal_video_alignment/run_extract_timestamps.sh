#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# Base path to videos (set via DATASET_DIR in config.env, from environments.yaml data_root)

# Parse command line arguments
FORCE=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --force)
            FORCE=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--force]"
            exit 1
            ;;
    esac
done

# Counter for progress
total=0
processed=0
failed=0
skipped=0

# Count total .MOV and overhead .mp4 files first
for folder_path in "$DATASET_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        for video_file in "$folder_path"/*.MOV; do
            if [ -f "$video_file" ]; then
                ((total++))
            fi
        done
        for video_file in "$folder_path"/*_overhead.mp4; do
            if [ -f "$video_file" ]; then
                ((total++))
            fi
        done
    fi
done

echo "Found $total video files to process (.MOV + overhead .mp4)"
if [ "$FORCE" = true ]; then
    echo "Force mode: ON (will overwrite existing timestamps)"
fi
echo "=========================================="

# Process each folder
for folder_path in "$DATASET_DIR"/*/; do
    if [ -d "$folder_path" ]; then
        folder_name=$(basename "$folder_path")
        
        # Process each .MOV file in the folder
        for video_file in "$folder_path"/*.MOV; do
            if [ -f "$video_file" ]; then
                # Extract video name (without path and extension)
                video_basename=$(basename "$video_file")
                video_name="${video_basename%.MOV}"
                
                # Construct expected output path (same folder as video)
                timestamps_path="$DATASET_DIR/$folder_name/${video_name}_timestamps.npy"
                
                echo ""
                echo "Processing [$((processed + skipped + failed + 1))/$total]: $folder_name / $video_name"
                
                # Check if timestamps already exist (skip unless --force)
                if [ -f "$timestamps_path" ] && [ "$FORCE" = false ]; then
                    echo "⏭ Skipping: Timestamps already exist at $timestamps_path"
                    ((skipped++))
                    continue
                fi
                
                # Build command with optional --force flag
                cmd=(python extract_timestamps.py
                    --folder_name "$folder_name"
                    --video_name "$video_name"
                    --base_path "$DATASET_DIR")
                
                if [ "$FORCE" = true ]; then
                    cmd+=("--force")
                fi
                
                # Run the extraction script
                "${cmd[@]}"
                
                if [ $? -eq 0 ]; then
                    echo "✓ Success: $folder_name / $video_name"
                    ((processed++))
                else
                    echo "✗ Failed: $folder_name / $video_name"
                    ((failed++))
                fi
                
                echo "------------------------------------------"
            fi
        done

        # Process each overhead .mp4 file in the folder
        for video_file in "$folder_path"/*_overhead.mp4; do
            if [ -f "$video_file" ]; then
                # Extract video name (without path and extension)
                video_basename=$(basename "$video_file")
                video_name="${video_basename%.mp4}"

                # Construct expected output path (same folder as video)
                timestamps_path="$DATASET_DIR/$folder_name/${video_name}_timestamps.npy"

                echo ""
                echo "Processing [$((processed + skipped + failed + 1))/$total]: $folder_name / $video_name (overhead)"

                # Always force overhead videos to regenerate timestamps
                cmd=(python extract_timestamps.py
                    --folder_name "$folder_name"
                    --video_name "$video_name"
                    --extension ".mp4"
                    --base_path "$DATASET_DIR"
                    --force)

                # Run the extraction script
                "${cmd[@]}"

                if [ $? -eq 0 ]; then
                    echo "✓ Success: $folder_name / $video_name"
                    ((processed++))
                else
                    echo "✗ Failed: $folder_name / $video_name"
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
echo "  Processed: $processed"
echo "  Skipped:   $skipped"
echo "  Failed:    $failed"
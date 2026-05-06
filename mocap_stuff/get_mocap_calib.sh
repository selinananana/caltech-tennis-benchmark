#!/usr/bin/env bash

set -euo pipefail

################## paths rn #####################
video_dir="/Volumes/ilona_seagate/tennis_dataset/mocap_videos"
results_dir="/Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/"
snapshots_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/mocap_stuff/snapshots"
calib_output_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/mocap_stuff/calibration_results"


# ################## extract key frames: #####################
# for folder_path in "$video_dir"/*/; do

#   echo "folder_path: $folder_path"
#   [ -d "$folder_path" ] || continue

#   folder_name=$(basename "$folder_path")
#   results_folder="$results_dir/$folder_name"

#   if [ -d "$results_folder" ]; then
#     echo "Processing folder: $folder_name"
#     echo "  videos from:   $folder_path"
#     echo "  results found: $results_folder"

#     # Pass the *directory* of videos; Python will extract for all videos in it
#     python ../camera_pose_recovery/extract_key_frames.py \
#       "$folder_path" \
#       --output-dir "$snapshots_dir"
#   else
#     echo "Skipping folder: $folder_name (no results folder: $results_folder)"
#   fi
# done

# ── Run camera calibration on each session / camera ────────────────────
for session_path in "$snapshots_dir"/*/; do
    [ -d "$session_path" ] || continue
    session=$(basename "$session_path")

    for cam_path in "$snapshots_dir/$session"/*/; do
        [ -d "$cam_path" ] || continue
        cam_id=$(basename "$cam_path")

        echo "Processing session: $session  camera: $cam_id"

        for frame in frame_first; do
            python camera_mocap_calibration.py \
                --image_path "$snapshots_dir/$session/$cam_id/${frame}.png" \
                --camera_model pinhole \
                --output_dir "$calib_output_dir/$session/$cam_id" \
                || { echo "Skipping $cam_id due to calibration error"; continue; }

            echo "-----------------------------------"
        done
    done
done

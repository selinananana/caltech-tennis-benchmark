#!/usr/bin/env bash

set -euo pipefail

results_dir="/Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results"
court_snapshots_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/court_snapshots"
calib_output_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/calibration_results"
video_dir="/Volumes/ilona_seagate/tennis_dataset/full_dataset"
DATASET_CONFIG="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/dataset_config.yaml"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Parse command-line arguments
SPLIT=""
FORCE=""
FIRST_TIMESTAMP="0.0"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)            SPLIT="$2";            shift 2 ;;
        --force)            FORCE="--force";        shift ;;
        --first_timestamp)  FIRST_TIMESTAMP="$2";  shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# # # robo paths:

# results_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/prompthmr/robo/robo_results"
# court_snapshots_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/court_snapshots_robo"
# calib_output_dir="/Users/ilonademler/Documents/research/human_motion/caltech-tennis-benchmark/camera_pose_recovery/calibration_results_robo"
# video_dir="/Volumes/ilona_seagate/tennis_dataset/robo_dataset"

# recording_day="09_18_2025_16_15_court5"
# video_id="09_18_2025_16_32_04_000_court5_N_01_16_34_02_273"
# frame="frame_first"
# camera_model="fisheye"

# python recover_camera_pose.py \
#     --image_path "$court_snapshots_dir/$recording_day/$video_id/${frame}.png" \
#     --camera_model "$camera_model" \
#     --phmr_results "$results_dir/$recording_day/$video_id/results_0_499.pkl" \
#     --output_dir "$calib_output_dir/$recording_day/$video_id" \
#     --video_path "$video_dir/$recording_day/${video_id}.MOV"


################## extract key frames: #####################

# Build allowed-folders list from split (empty file = all folders)
ALLOWED_FOLDERS_FILE=$(mktemp)
if [ -n "$SPLIT" ]; then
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
    echo "Extracting key frames for split '$SPLIT':"
    cat "$ALLOWED_FOLDERS_FILE"
else
    echo "Extracting key frames for all folders"
fi

for folder_path in "$video_dir"/*/; do

  echo "folder_path: $folder_path"
  [ -d "$folder_path" ] || continue

  folder_name=$(basename "$folder_path")

  # Skip if not in allowed split
  if [ -n "$SPLIT" ] && ! grep -qx "$folder_name" "$ALLOWED_FOLDERS_FILE"; then
    echo "Skipping folder: $folder_name (not in split '$SPLIT')"
    continue
  fi

  results_folder="$results_dir/$folder_name"

  if [ -d "$results_folder" ]; then
    echo "Processing folder: $folder_name"
    echo "  videos from:   $folder_path"
    echo "  results found: $results_folder"

    # Pass the *directory* of videos; Python will extract for all videos in it
    python extract_key_frames.py \
      "$folder_path" \
      --output-dir "$court_snapshots_dir" \
      --first-timestamp "$FIRST_TIMESTAMP"
  else
    echo "Skipping folder: $folder_name (no results folder: $results_folder)"
  fi
done

rm -f "$ALLOWED_FOLDERS_FILE"

# #############################################################

# for recording_day_path in "$court_snapshots_dir"/*/; do
#     [ -d "$recording_day_path" ] || continue
#     recording_day=$(basename "$recording_day_path")

#     # iterate over video_id directories under this recording day
#     for video_path in "$court_snapshots_dir/$recording_day"/*/; do
#         [ -d "$video_path" ] || continue

#         video_id=$(basename "$video_path")

#         echo "Processing video: $video_id"
#         echo "recording day: $recording_day"

#         # Use fisheye model for overhead cameras, pinhole otherwise
#         if [[ "$video_id" == *overhead* ]]; then
#             camera_model="fisheye"
#         else
#             camera_model="pinhole"
#         fi

#         for frame in frame_first; do
#             python recover_camera_pose.py \
#                 --image_path "$court_snapshots_dir/$recording_day/$video_id/${frame}.png" \
#                 --camera_model "$camera_model" \
#                 --video_path "$video_dir/$recording_day/${video_id}.MOV" \
#                 --phmr_results "$results_dir/$recording_day/$video_id/results_0_499.pkl" \
#                 --output_dir "$calib_output_dir/$recording_day/$video_id" \
#                 || { echo "Skipping $video_id due to calibration error"; continue; }

#             echo "-----------------------------------"
#         done
#     done
# done


################################ batch run (with optional --split filter): #####################################

cd "$SCRIPT_DIR"

SPLIT_ARG=""
if [ -n "$SPLIT" ]; then
    SPLIT_ARG="--split $SPLIT"
    echo "Running batch calibration for split: $SPLIT"
else
    echo "Running batch calibration for all folders"
fi

python run_camera_calibration.py \
    $SPLIT_ARG \
    $FORCE \
    --dataset_config "$DATASET_CONFIG" \
    --video_dir "$video_dir" \
    --results_dir "$results_dir" \
    --court_snapshots_dir "$court_snapshots_dir" \
    --calib_output_dir "$calib_output_dir"

###############################################################################################
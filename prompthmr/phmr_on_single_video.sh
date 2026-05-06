#!/usr/bin/env bash
#SBATCH --job-name=single-video-alignment-one
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=idemler@caltech.edu




source /central/groups/glab/idemler/miniconda3/etc/profile.d/conda.sh
conda activate phmr_pt2.6

module load ffmpeg/6.0-gcc-13.2.0-hs6bh5u

SESSION_FOLDER="/central/groups/glab/idemler/human_pose/caltech-tennis-benchmark/ilona_videos"
GPU_ID=0

# echo "thanksgiving video"
# CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "/central/groups/glab/idemler/human_pose/tmp_data/thanksgiving_test.MOV"

echo "\n \n Processing second alignment video 1 \n \n "
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "/resnick/home/idemler/human_pose/caltech-tennis-benchmark/ilona_videos/10_16_2025_17_38_57_000_court5_E_1_17_39_31_320.MOV"

echo "\n \n Processing second alignment video 2 \n \n "
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "/resnick/home/idemler/human_pose/caltech-tennis-benchmark/ilona_videos/10_16_2025_17_38_56_000_court5_E_1_17_40_13_881.MOV"

# for video_path in "$SESSION_FOLDER"/*.{mp4,MOV,mov}; do    # Changed SESSION_FOLDER_2 to SESSION_FOLDER
#     # Check if file exists (handles case where no files match pattern)
#     [ -e "$video_path" ] || continue

#     if [[ "$video_path" == *".DS_Store"* ]]; then
#         continue
#     fi

#     # Get just the filename
#     video_id=$(basename "$video_path")
    
#     echo "Running pipeline on $video_id"

#     # Run the processing script
#     CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "$video_path"
# done

# for results_path in "results/ilona_videos/$video_id"/*.pkl; do
#         # Check if file exists (handles case where no files match pattern)
        
#         echo "visualizing results on $results_path"
        
#         [ -e "$results_path" ] || continue

#         # Get just the filename
#         results_id=$(basename "$results_path")
        
#         echo "Post-processing results on $results_id"

#         # Run the post-processing script
#         python scripts/keypoint_visualization.py "$results_path" \
#             --output_dir "results/ilona_videos/visualizations" \

#     done

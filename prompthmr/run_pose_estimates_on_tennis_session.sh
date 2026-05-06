#!/usr/bin/env bash
#SBATCH --job-name=10_16_2025_16_51_58_000_court1_ENE_02_18_07_29_545
#SBATCH --account=perona
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/feb_7/%x_%j.out
#SBATCH --error=logs/feb_7/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=idemler@caltech.edu

set -euo pipefail

source /home/idemler/miniconda3/etc/profile.d/conda.sh
conda activate phmr_pt2.6

module load ffmpeg/6.0-gcc-13.2.0-hs6bh5u

# GPU_ID=0

# SESSION_FOLDER="/resnick/groups/perona/idemler/tennis_dataset/full_dataset"
# VIDEO_FOLDER="10_16_2025_16_51_court2/10_16_2025_16_48_47_000_court5_E_1_17_24_36_021.MOV"

# CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "$SESSION_FOLDER/$VIDEO_FOLDER"

SESSION_FOLDER="/resnick/groups/perona/idemler/tennis_dataset/full_dataset/01_28_2026_19_00_ath"
# CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/run_prompthmr_on_video.py --input_video "$SESSION_FOLDER/10_21_2025_08_53_51_000_court5_SE_10_09_01_34_846.MOV"
for video_path in "$SESSION_FOLDER"/*.{mp4,MOV,mov}; do    # Changed SESSION_FOLDER_2 to SESSION_FOLDER

    if [[ "$video_path" == *"overhead"* ]]; then
        continue
    fi
    echo "video_path: $video_path"
    # Check if file exists (handles case where no files match pattern)
    [ -e "$video_path" ] || continue

    if [[ "$video_path" == *".DS_Store"* ]]; then
        continue
    fi

    # Get just the filename
    video_id=$(basename "$video_path")
    
    echo "Running pipeline on $video_id"

    # Run the processing script
    python scripts/run_prompthmr_on_video.py \
        --input_video "$video_path" \
        --output_dir "/resnick/groups/perona/idemler/prompthmr_results/results"
done
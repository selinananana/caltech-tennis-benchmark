#!/usr/bin/env bash
#SBATCH --job-name=tram_tennis_session
#SBATCH --account=perona
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/apr_6/%x_%j.out
#SBATCH --error=logs/apr_6/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=idemler@caltech.edu

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

set +u
source "$TRAM_CONDA_SH"
conda activate "$TRAM_CONDA_ENV"
set -u
# module load "$TRAM_FFMPEG_MODULE"  # HPC only; ffmpeg expected in PATH locally

export PYTHONPATH="$TRAM_ROOT:$TRAM_ROOT/thirdparty/Tracking-Anything-with-DEVA${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
cd "$TRAM_ROOT"

SESSION_ID="10_02_2025_08_00_court5"
SESSION_FOLDER="$TRAM_SESSION_DATA_ROOT/${SESSION_ID}"
NUM_PEOPLE=6
FORCE_RESTART="${FORCE_RESTART:-0}"

mkdir -p logs/tram
mkdir -p "$TRAM_RESULTS_ROOT/$SESSION_ID"

# run on single video (comment out to run all videos in SESSION_FOLDER):
SINGLE_VIDEO_PATH="$SESSION_FOLDER/10_02_2025_08_31_53_000_court3_E_2_08_41_40_835.MOV"

if [[ -n "$SINGLE_VIDEO_PATH" ]]; then
    video_file=$(basename "$SINGLE_VIDEO_PATH")
    video_id="${video_file%.*}"
    video_output_dir="$TRAM_RESULTS_ROOT/$SESSION_ID/$video_id"
    mkdir -p "$video_output_dir"

    echo "Running TRAM on $video_id"

    python "$TRAM_DIR/run_bench.py" \
        --video "$video_id" \
        --people "$NUM_PEOPLE" \
        --raw_path "$SINGLE_VIDEO_PATH" \
        --output_root "$video_output_dir" \
        --continue_on_chunk_error \
        $([[ "$FORCE_RESTART" == "1" ]] && printf '%s' "--force")
else
    for video_path in "$SESSION_FOLDER"/*.{mp4,MOV,mov}; do
        [ -e "$video_path" ] || continue

        if [[ "$video_path" == *".DS_Store"* ]]; then
            continue
        fi

        video_file=$(basename "$video_path")
        video_id="${video_file%.*}"
        video_output_dir="$TRAM_RESULTS_ROOT/$SESSION_ID/$video_id"

        echo "Running TRAM on $video_id"

        if ! python "$TRAM_DIR/run_bench.py" \
            --video "$video_id" \
            --people "$NUM_PEOPLE" \
            --raw_path "$video_path" \
            --output_root "$video_output_dir" \
            --continue_on_chunk_error \
            $([[ "$FORCE_RESTART" == "1" ]] && printf '%s' "--force"); then
            echo "TRAM run failed for $video_id; continuing to next video." >&2
            continue
        fi
    done
fi

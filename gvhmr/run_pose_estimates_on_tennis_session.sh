#!/usr/bin/env bash
#SBATCH --job-name=gvhmr_tennis_session
#SBATCH --account=perona
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/apr_1/%x_%j.out
#SBATCH --error=logs/apr_1/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=idemler@caltech.edu

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

if [[ "${GVHMR_CONDA_SH:-}" == */conda.sh ]] && [[ -f "$GVHMR_CONDA_SH" ]]; then
    source "$GVHMR_CONDA_SH"
elif [[ -x "${GVHMR_CONDA_SH:-}" ]]; then
    eval "$("$GVHMR_CONDA_SH" shell.bash hook)"
else
    echo "ERROR: GVHMR_CONDA_SH is invalid: ${GVHMR_CONDA_SH:-<unset>}" >&2
    echo "Set it to conda.sh (preferred) or a conda executable path in environments.yaml." >&2
    exit 1
fi

conda activate "$GVHMR_CONDA_ENV"
# module load "$GVHMR_FFMPEG_MODULE"  # HPC only; ffmpeg expected in PATH locally
export PYTHONPATH="$GVHMR_ROOT${PYTHONPATH:+:$PYTHONPATH}"

SESSION_ID="01_23_2026_17_00_court2"
SESSION_FOLDER="$GVHMR_SESSION_DATA_ROOT/${SESSION_ID}"
NUM_PEOPLE=6
FORCE_RESTART="${FORCE_RESTART:-0}"

mkdir -p logs/gvhmr
mkdir -p "$GVHMR_RESULTS_ROOT/$SESSION_ID"

# run on single video:
VIDEO_PATH="$SESSION_FOLDER/01_23_2026_17_00_17_000_2_W_02_18_10_24_610.MOV"
VIDEO_FILE=$(basename "$VIDEO_PATH")
VIDEO_ID="${VIDEO_FILE%.*}"
VIDEO_OUTPUT_DIR="$GVHMR_RESULTS_ROOT/$SESSION_ID/$VIDEO_ID"
mkdir -p "$VIDEO_OUTPUT_DIR"

python "$GVHMR_DIR/run_bench.py" \
    --video "$VIDEO_ID" \
    --session "$SESSION_ID" \
    --people "$NUM_PEOPLE" \
    --raw_path "$VIDEO_PATH" \
    --output_root "$VIDEO_OUTPUT_DIR" \
    $([[ "$FORCE_RESTART" == "1" ]] && printf '%s' "--force")

# for video_path in "$SESSION_FOLDER"/*.{mp4,MOV,mov}; do
#     [ -e "$video_path" ] || continue

#     if [[ "$video_path" == *".DS_Store"* ]]; then
#         continue
#     fi

#     video_file=$(basename "$video_path")
#     video_id="${video_file%.*}"

#     echo "Running GVHMR on $video_id"

#     python "$GVHMR_DIR/run_bench.py" \
#         --video "$video_id" \
#         --session "$SESSION_ID" \
#         --people "$NUM_PEOPLE" \
#         --raw_path "$video_path" \
#         --output_root "$GVHMR_RESULTS_ROOT/$SESSION_ID/$video_id"
# done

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
CONFIG_PATH="$SCRIPT_DIR/config.env"

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    if [[ -f "$SLURM_SUBMIT_DIR/config.env" ]]; then
        CONFIG_PATH="$SLURM_SUBMIT_DIR/config.env"
    elif [[ -f "$SLURM_SUBMIT_DIR/gvhmr/config.env" ]]; then
        CONFIG_PATH="$SLURM_SUBMIT_DIR/gvhmr/config.env"
    fi
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Could not find config.env. Looked in '$SCRIPT_DIR' and SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}'." >&2
    exit 1
fi

set -a
source "$CONFIG_PATH"
set +a

echo "Using config: $CONFIG_PATH"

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
# module load "$GVHMR_FFMPEG_MODULE"
export PYTHONPATH="$GVHMR_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${SESSION_ID:-}" ]]; then
    if [[ $# -lt 1 ]]; then
        echo "Usage: bash run_pose_estimates_on_tennis_session_video_folder.sh <SESSION_ID> [NUM_PEOPLE]" >&2
        exit 1
    fi
    SESSION_ID="$1"
    shift
fi

NUM_PEOPLE="${1:-5}"
FORCE_RESTART="${FORCE_RESTART:-0}"

SESSION_FOLDER="$GVHMR_SESSION_DATA_ROOT/${SESSION_ID}"
if [[ ! -d "$SESSION_FOLDER" ]]; then
    echo "Session folder not found: $SESSION_FOLDER" >&2
    exit 1
fi

shopt -s nullglob
VIDEO_FILES=("$SESSION_FOLDER"/*.{mp4,MOV,mov})
shopt -u nullglob

mkdir -p logs/gvhmr
mkdir -p "$GVHMR_RESULTS_ROOT/$SESSION_ID"

for video_path in "${VIDEO_FILES[@]}"; do
    [[ "$video_path" == *".DS_Store"* ]] && continue

    video_file=$(basename "$video_path")
    video_id="${video_file%.*}"

    echo "Running GVHMR on $video_id"

    python "$GVHMR_DIR/run_bench.py" \
        --video "$video_id" \
        --session "$SESSION_ID" \
        --people "$NUM_PEOPLE" \
        --raw_path "$video_path" \
        --output_root "$GVHMR_RESULTS_ROOT/$SESSION_ID/$video_id" \
        $([[ "$FORCE_RESTART" == "1" ]] && printf '%s' "--force")
done

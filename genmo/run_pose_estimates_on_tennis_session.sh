#!/usr/bin/env bash
#SBATCH --job-name=genmo_tennis_session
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

resolve_genmo_dir() {
    local submit_dir="${SLURM_SUBMIT_DIR:-}"
    local script_dir=""
    local candidate=""

    if [[ -n "${GENMO_DIR:-}" && -d "${GENMO_DIR:-}" ]]; then
        candidate="$GENMO_DIR"
        if [[ -f "$candidate/config.env" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    fi

    if [[ -n "$submit_dir" ]]; then
        for candidate in "$submit_dir/genmo" "$submit_dir"; do
            if [[ -f "$candidate/config.env" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
    fi

    script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    if [[ -f "$script_dir/config.env" ]]; then
        printf '%s\n' "$script_dir"
        return 0
    fi

    echo "Could not locate the genmo directory containing config.env" >&2
    return 1
}

SCRIPT_DIR=$(resolve_genmo_dir)
set -a
source "$SCRIPT_DIR/config.env"
set +a

source "$GENMO_CONDA_SH"
conda activate "$GENMO_CONDA_ENV"

if [[ -n "${GENMO_FFMPEG_MODULE:-}" ]]; then
    module load "$GENMO_FFMPEG_MODULE"
fi

export PYTHONPATH="$GENMO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

SESSION_ID="${1:-${SESSION_ID:-}}"
VIDEO_PATH_ARG="${2:-${VIDEO_PATH:-}}"

if [[ -z "$SESSION_ID" || -z "$VIDEO_PATH_ARG" ]]; then
    echo "Usage: sbatch $0 <session_id> <video_path_or_filename>" >&2
    echo "Example: sbatch $0 10_16_2025_16_51_court2 10_16_2025_16_48_47_000_court5_E_1_17_24_36_021.MOV" >&2
    exit 1
fi

SESSION_FOLDER="$GENMO_SESSION_DATA_ROOT/${SESSION_ID}"
if [[ ! -d "$SESSION_FOLDER" ]]; then
    echo "Session folder does not exist: $SESSION_FOLDER" >&2
    exit 1
fi

if [[ "$VIDEO_PATH_ARG" = /* ]]; then
    VIDEO_PATH="$VIDEO_PATH_ARG"
else
    VIDEO_PATH="$SESSION_FOLDER/$VIDEO_PATH_ARG"
fi

if [[ ! -f "$VIDEO_PATH" ]]; then
    echo "Video file does not exist: $VIDEO_PATH" >&2
    exit 1
fi

NUM_PEOPLE="${NUM_PEOPLE:-6}"
FORCE_RESTART="${FORCE_RESTART:-0}"
CHUNK_SIZE="${CHUNK_SIZE:-500}"
OVERLAP="${OVERLAP:-250}"
DEMO_VARIANT="${DEMO_VARIANT:-smpl}"
CKPT_PATH="${GENMO_CKPT_PATH:-$GENMO_ROOT/inputs/pretrained/gem_smpl.ckpt}"
HMR2_CKPT="${GENMO_HMR2_CKPT:-}"
GPU_ID="${GPU_ID:-}"
TARGET_FPS="${TARGET_FPS:-60}"
MAX_FRAMES="${MAX_FRAMES:-}"

video_file=$(basename "$VIDEO_PATH")
video_id="${video_file%.*}"
video_output_dir="$GENMO_RESULTS_ROOT/$SESSION_ID/$video_id"

mkdir -p logs/genmo
mkdir -p "$GENMO_RESULTS_ROOT/$SESSION_ID"

cmd=(
    python "$SCRIPT_DIR/run_bench.py"
    --video "$video_id"
    --session "$SESSION_ID"
    --people "$NUM_PEOPLE"
    --raw_path "$VIDEO_PATH"
    --output_root "$video_output_dir"
    --chunk_size "$CHUNK_SIZE"
    --overlap "$OVERLAP"
    --demo_variant "$DEMO_VARIANT"
)

if [[ -n "$CKPT_PATH" ]]; then
    cmd+=(--ckpt_path "$CKPT_PATH")
fi
if [[ -n "$HMR2_CKPT" ]]; then
    cmd+=(--hmr2_ckpt "$HMR2_CKPT")
fi
if [[ "$FORCE_RESTART" == "1" ]]; then
    cmd+=(--force)
fi
if [[ -n "$GPU_ID" ]]; then
    cmd+=(--gpu "$GPU_ID")
fi
if [[ -n "$TARGET_FPS" ]]; then
    cmd+=(--target_fps "$TARGET_FPS")
fi
if [[ -n "$MAX_FRAMES" ]]; then
    cmd+=(--max_frames "$MAX_FRAMES")
fi

echo "Running GENMO on ${video_id}"
"${cmd[@]}"


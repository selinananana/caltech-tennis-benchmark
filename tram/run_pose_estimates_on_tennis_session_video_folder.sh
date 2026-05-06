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

resolve_tram_dir() {
    local submit_dir="${SLURM_SUBMIT_DIR:-}"
    local script_dir=""
    local candidate=""

    if [[ -n "${TRAM_DIR:-}" && -d "${TRAM_DIR:-}" ]]; then
        candidate="$TRAM_DIR"
        if [[ -f "$candidate/config.env" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    fi

    if [[ -n "$submit_dir" ]]; then
        for candidate in "$submit_dir/tram" "$submit_dir"; do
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

    echo "Could not locate the tram directory containing config.env" >&2
    return 1
}

SCRIPT_DIR=$(resolve_tram_dir)
set -a
source "$SCRIPT_DIR/config.env"
set +a

set +u
source "$TRAM_CONDA_SH"
conda activate "$TRAM_CONDA_ENV"
set -u

if [[ -n "${TRAM_FFMPEG_MODULE:-}" ]]; then
    module load "$TRAM_FFMPEG_MODULE"
fi

export PYTHONPATH="$TRAM_ROOT:$TRAM_ROOT/thirdparty/Tracking-Anything-with-DEVA${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
cd "$TRAM_ROOT"

SESSION_ID="${1:-${SESSION_ID:-}}"
if [[ -z "$SESSION_ID" ]]; then
    echo "Usage: sbatch $0 <session_id>" >&2
    exit 1
fi

SESSION_FOLDER="$TRAM_SESSION_DATA_ROOT/${SESSION_ID}"
NUM_PEOPLE="${NUM_PEOPLE:-6}"
FORCE_RESTART="${FORCE_RESTART:-0}"

if [[ ! -d "$SESSION_FOLDER" ]]; then
    echo "Session folder does not exist: $SESSION_FOLDER" >&2
    exit 1
fi

mkdir -p logs/tram
mkdir -p "$TRAM_RESULTS_ROOT/$SESSION_ID"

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

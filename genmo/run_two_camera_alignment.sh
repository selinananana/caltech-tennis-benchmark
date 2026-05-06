#!/bin/bash
# Two-camera alignment and evaluation for GENMO results.
# Mirrors prompthmr/run_two_camera_alignment.sh but points to GENMO_RESULTS_ROOT.
#
# Usage:
#   bash run_two_camera_alignment.sh [--split SPLIT] [--force]
#
# Environment overrides (all optional):
#   SPECIFIC_FOLDER  — process only this session folder
#   START_OFFSET     — temporal search start (ms), default -2000
#   END_OFFSET       — temporal search end (ms), default 2000
#   CHUNK_SIZE       — frames per evaluation chunk, default 1000
#   FORCE            — set to "true" to overwrite existing outputs

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set -a
source "$SCRIPT_DIR/config.env"
set +a

# The shared visualization scripts require the PromptHMR conda env.
# Use its Python interpreter directly to avoid conda activation issues in non-interactive shells.
_CONDA_SH="${PROMPTHMR_CONDA_SH:-/home/selina/miniconda3/etc/profile.d/conda.sh}"
CONDA_ROOT="$(dirname "$(dirname "$(dirname "$_CONDA_SH")")")"
PROMPTHMR_PYTHON="${CONDA_ROOT}/envs/${PROMPTHMR_CONDA_ENV:-phmr_pt2.6}/bin/python"
if [ ! -x "$PROMPTHMR_PYTHON" ]; then
    echo "ERROR: PromptHMR Python not found at $PROMPTHMR_PYTHON"
    exit 1
fi

# Body model data root and PYTHONPATH for fuse_results.py / vis scripts
export PROMPTHMR_DATA_ROOT="${PROMPTHMR_DATA_ROOT:-/mnt/datasets/body_models}"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$PROMPTHMR_DIR:$REPO_ROOT:${PYTHONPATH:-}"

# Ensure the conda env's python is on PATH so bare 'python' calls in this script work
export PATH="$(dirname "$PROMPTHMR_PYTHON"):$PATH"

# Paths
RESULTS_DIR="$GENMO_RESULTS_ROOT"
OUTPUT_BASE_DIR="${GENMO_CALIB_OUTPUT:-/mnt/datasets/calten_evals/model_calibs/genmo_calib}"
CALIBRATION_DIR="$CALIB_ROOT"
FIND_OVERLAPS_SCRIPT="$DATASET_SUMMARY_DIR/find_overlapping_results.py"

# Default parameters
START_OFFSET=${START_OFFSET:--2000}
END_OFFSET=${END_OFFSET:-2000}
OFFSET_STEP=200
CHUNK_SIZE=${CHUNK_SIZE:-1000}
MAX_RENDER_FRAMES=1000
MAX_FUSED_FRAMES=1000
FORCE=${FORCE:-false}
SPLIT="${SPLIT:-mini}"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split)        SPLIT="$2";        shift 2 ;;
        --force)        FORCE=true;        shift ;;
        --start_offset) START_OFFSET="$2"; shift 2 ;;
        --end_offset)   END_OFFSET="$2";   shift 2 ;;
        --chunk_size)   CHUNK_SIZE="$2";   shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Change to prompthmr directory (visualization scripts are there)
REPO_ROOT=$(dirname "$PROMPTHMR_DIR")
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROMPTHMR_DIR"

echo "=============================================="
echo "GENMO TWO-CAMERA ALIGNMENT"
echo "=============================================="
echo "  Results dir:  $RESULTS_DIR"
echo "  Output dir:   $OUTPUT_BASE_DIR"
echo "  Split:        ${SPLIT:-full}"
echo "  Offsets:      ${START_OFFSET}ms … ${END_OFFSET}ms (step ${OFFSET_STEP}ms)"
echo "  Chunk size:   ${CHUNK_SIZE} frames"
echo "  Force:        ${FORCE}"
echo ""

mkdir -p "$OUTPUT_BASE_DIR"

if [ -n "$SPLIT" ]; then
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps-${SPLIT}.json"
else
    OVERLAPS_JSON="$OUTPUT_BASE_DIR/temporal-overlaps.json"
fi

FOLDER_ARG=""
if [ -n "$SPECIFIC_FOLDER" ]; then
    FOLDER_ARG="--folder $SPECIFIC_FOLDER"
fi

if [ "$FORCE" = true ] || [ ! -f "$OVERLAPS_JSON" ]; then
    echo "Finding overlapping video pairs in $RESULTS_DIR …"
    OVERLAPS_FILENAME=$(basename "$OVERLAPS_JSON")
    SPLIT_ARG=""
    if [ -n "$SPLIT" ]; then
        SPLIT_ARG="--split $SPLIT --dataset_config $DATASET_CONFIG"
    fi
    python "$FIND_OVERLAPS_SCRIPT" \
        --results_dir "$RESULTS_DIR" \
        --output_base_dir "$OUTPUT_BASE_DIR" \
        --output_filename "$OVERLAPS_FILENAME" \
        --fused_filename world4d_fused.pkl \
        $FOLDER_ARG \
        $SPLIT_ARG
    if [ $? -ne 0 ]; then
        echo "Error: Failed to find overlapping videos"
        exit 1
    fi
else
    echo "Using cached overlaps: $OVERLAPS_JSON"
fi

if [ ! -f "$OVERLAPS_JSON" ]; then
    echo "Error: Overlaps JSON not found at $OVERLAPS_JSON"
    exit 1
fi

echo ""
echo "=============================================="
echo "Processing video pairs …"
echo "=============================================="

total_pairs=0; processed=0; failed=0; skipped=0

PAIRS_FILE=$(mktemp)
python -c "
import json, sys, yaml
from pathlib import Path

split = '$SPLIT'
allowed_folders = None
if split:
    config_path = '$DATASET_CONFIG'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    allowed_folders = set(config.get('subsets', {}).get(split, []))
    if not allowed_folders:
        print(f'Warning: split \"{split}\" not found in dataset_config.yaml', file=sys.stderr)

with open('$OVERLAPS_JSON', 'r') as f:
    data = json.load(f)

pairs = data.get('2-camera-temporal', [])
for pair in pairs:
    folder = pair['folder']
    if allowed_folders is not None and folder not in allowed_folders:
        continue
    video1 = pair['videos'][0]
    video2 = pair['videos'][1]
    pkl1 = pair['pkl_paths'][0]
    pkl2 = pair['pkl_paths'][1]
    overlap_ms = pair['overlap_ms']
    print(f'{folder}|{video1}|{video2}|{pkl1}|{pkl2}|{overlap_ms}')
" > "$PAIRS_FILE"

while IFS='|' read -r folder_name video1 video2 pkl1 pkl2 overlap_ms <&3; do
    ((total_pairs++))
    overlap_sec=$((overlap_ms / 1000))
    echo ""
    echo "  Pair [$total_pairs]: ${folder_name} (overlap ${overlap_sec}s)"
    echo "    Video 1: $video1"
    echo "    Video 2: $video2"

    output_dir="$OUTPUT_BASE_DIR/$folder_name/${video1}__${video2}"
    video_title="${video1}__${video2}"

    if [ "$FORCE" = false ] && [ -f "$output_dir/${video_title}.mp4" ]; then
        echo "    Skipping: already done"
        ((skipped++))
        continue
    fi

    mkdir -p "$output_dir"

    # Copy calibration images if available
    for vid in "$video1" "$video2"; do
        for ext in frame_first_camera_on_court.png frame_first_court_annotations_calibration_viz.jpg; do
            src="$CALIBRATION_DIR/$folder_name/$vid/frame_first/$ext"
            [ -f "$src" ] && cp "$src" "$output_dir/${vid}_${ext##*_}" 2>/dev/null
        done
    done

    calib_json_1="$CALIBRATION_DIR/$folder_name/$video1/frame_first/frame_first_court_annotations_calibration.json"
    calib_json_2="$CALIBRATION_DIR/$folder_name/$video2/frame_first/frame_first_court_annotations_calibration.json"

    FORCE_ARG=""
    [ "$FORCE" = true ] && FORCE_ARG="--force"

    "$PROMPTHMR_PYTHON" visualization_scripts/visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py \
        --world4d_path_1 "$pkl1" \
        --world4d_path_2 "$pkl2" \
        --output_dir "$output_dir" \
        --start_offset "$START_OFFSET" \
        --end_offset "$END_OFFSET" \
        --offset_step "$OFFSET_STEP" \
        --chunk_size "$CHUNK_SIZE" \
        --calibrate_frame_subset "4" \
        --n_jobs -1 \
        --calib_json_path_1 "$calib_json_1" \
        --calib_json_path_2 "$calib_json_2" \
        --video_base_path "$VIDEO_STORAGE" \
        --video_base_path_1 "$VIDEO_STORAGE" \
        --video_base_path_2 "$VIDEO_STORAGE" \
        $FORCE_ARG \
        2>&1 | tee "$output_dir/output_log.txt"

    if [ $? -eq 0 ]; then
        echo "    Success"
        ((processed++))
    else
        echo "    Failed"
        ((failed++))
    fi
done 3< "$PAIRS_FILE"

rm -f "$PAIRS_FILE"

echo ""
echo "=========================================="
echo "Done — processed $processed, skipped $skipped, failed $failed of $total_pairs total pairs"
echo "  Output: $OUTPUT_BASE_DIR"
echo "=========================================="

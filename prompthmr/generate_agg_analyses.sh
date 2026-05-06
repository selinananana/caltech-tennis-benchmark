#!/bin/bash
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

set -a
source "$SCRIPT_DIR/config.env"
source "$REPO_ROOT/wham/config.env"
source "$REPO_ROOT/gvhmr/config.env"
set +a

cd "$SCRIPT_DIR"

python aggregate_dataset_metrics_multi_model.py \
    --model_configs prompthmr:"$TWO_CAM_ANALYSIS/prompthmr" \
        gvhmr:"$TWO_CAM_ANALYSIS/gvhmr" \
        tram:"$TWO_CAM_ANALYSIS/tram" \
        wham:"$TWO_CAM_ANALYSIS/wham" \
        genmo:"$TWO_CAM_ANALYSIS/genmo" \
    --output_folder "$TWO_CAM_ANALYSIS/multi_model_analysis"

# # PHMR
# python generate_aggregate_metrics_analyses.py \
#     --output_base_dir "$TWO_CAM_ANALYSIS/prompthmr"

# # WHAM
# python generate_aggregate_metrics_analyses.py \
#     --output_base_dir "$TWO_CAM_ANALYSIS/wham"

# # GVHMR
# python generate_aggregate_metrics_analyses.py \
#     --output_base_dir "$TWO_CAM_ANALYSIS/gvhmr"

# # TRAM
# python generate_aggregate_metrics_analyses.py \
#     --output_base_dir "$TWO_CAM_ANALYSIS/tram"

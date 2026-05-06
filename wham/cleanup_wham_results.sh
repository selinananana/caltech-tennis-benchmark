#!/usr/bin/env bash

set -euo pipefail

DEFAULT_ROOT="/Volumes/ilona_seagate/tennis_dataset/wham_results"
ROOT="$DEFAULT_ROOT"
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [--dry-run] [ROOT]

Removes 'verts' keys from all results_*.pkl files under ROOT and deletes
all 'chunks' and '_tmp_chunks' directories under ROOT.

Defaults:
  ROOT=$DEFAULT_ROOT
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            ROOT="$1"
            shift
            ;;
    esac
done

if [[ ! -d "$ROOT" ]]; then
    echo "Root directory does not exist: $ROOT" >&2
    exit 1
fi

if ! python -c "import joblib" >/dev/null 2>&1; then
    if [[ -f /home/idemler/miniconda3/etc/profile.d/conda.sh ]]; then
        # Match the WHAM runtime environment when joblib is not in the current shell.
        source /home/idemler/miniconda3/etc/profile.d/conda.sh
        conda activate wham
    fi
fi

if ! python -c "import joblib" >/dev/null 2>&1; then
    echo "joblib is not available. Activate the WHAM conda environment and rerun." >&2
    exit 1
fi

export WHAM_RESULTS_ROOT="$ROOT"
export WHAM_RESULTS_DRY_RUN="$DRY_RUN"

python - <<'PY'
import os
import sys
from pathlib import Path

import joblib

root = Path(os.environ["WHAM_RESULTS_ROOT"])
dry_run = os.environ["WHAM_RESULTS_DRY_RUN"] == "1"

total_pickles = 0
modified_pickles = 0
removed_verts = 0
failed_pickles = []

for pkl_path in root.rglob("results_*.pkl"):
    total_pickles += 1
    try:
        data = joblib.load(pkl_path)
    except Exception as exc:
        failed_pickles.append((str(pkl_path), f"load failed: {exc}"))
        continue

    modified = False
    if isinstance(data, dict):
        for _, result in data.items():
            if isinstance(result, dict) and "verts" in result:
                removed_verts += 1
                modified = True
                if not dry_run:
                    del result["verts"]

    if modified:
        modified_pickles += 1
        print(f"{'would strip' if dry_run else 'stripped'} verts: {pkl_path}")
        if not dry_run:
            try:
                joblib.dump(data, pkl_path)
            except Exception as exc:
                failed_pickles.append((str(pkl_path), f"save failed: {exc}"))

print(f"scanned {total_pickles} pickle files")
print(f"{'would modify' if dry_run else 'modified'} {modified_pickles} pickle files")
print(f"{'would remove' if dry_run else 'removed'} {removed_verts} verts entries")

if failed_pickles:
    print(f"encountered {len(failed_pickles)} pickle errors", file=sys.stderr)
    for path, msg in failed_pickles[:20]:
        print(f"  {path}: {msg}", file=sys.stderr)
    sys.exit(1)
PY

if [[ "$DRY_RUN" -eq 1 ]]; then
    mapfile -t chunk_dirs < <(find "$ROOT" -type d \( -name chunks -o -name _tmp_chunks \))
    printf 'would remove %d directories\n' "${#chunk_dirs[@]}"
    printf '%s\n' "${chunk_dirs[@]}"
else
    mapfile -t chunk_dirs < <(find "$ROOT" -type d \( -name chunks -o -name _tmp_chunks \))
    printf 'removing %d directories\n' "${#chunk_dirs[@]}"
    if [[ "${#chunk_dirs[@]}" -gt 0 ]]; then
        printf '%s\n' "${chunk_dirs[@]}"
        find "$ROOT" -type d \( -name chunks -o -name _tmp_chunks \) -exec rm -rf {} +
    fi
fi


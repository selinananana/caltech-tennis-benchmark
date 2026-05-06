"""
post_calibration_analysis.py

Standalone post-calibration analysis script.  Loads pre-computed aligned
world4d files from --output_dir (produced by
visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py) and
generates the decile-frame visualization: a 10-section color-coded histogram
with 5 Gonzalez-sampled examples per decile, individual PNG exports, and a
combined PDF.

Usage example:
  cd prompthmr/
  python visualization_scripts/post_calibration_analysis.py \
      --output_dir /path/to/alignment/output \
      --video_base_path_1 /path/to/videos \
      --video_base_path_2 /path/to/videos \
      --calib_json_path_1 /path/to/calib1.json \
      --calib_json_path_2 /path/to/calib2.json \
      --timestamps_path_1 /path/to/cam1_timestamps.npy \
      --timestamps_path_2 /path/to/cam2_timestamps.npy
"""

import argparse
import glob
import json
import os
import sys

import joblib
import numpy as np

from utils.world4d_utils import (
    add_paths_to_world4d_dict,
    compute_fused_errors,
    identify_pose_drift,
)
from utils.plots_and_pdf_analysis import (
    generate_decile_frames_pdf,
    generate_summary_pdf_vector,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _refresh_video_paths(world4d, video_base_path, session_name):
    """Update og_video_path for the current machine."""
    if not video_base_path or not session_name:
        return
    new_path = None
    for ext in ['.MOV', '.mov', '.mp4', '.MP4']:
        matches = glob.glob(os.path.join(video_base_path, '*', session_name + ext))
        if matches:
            new_path = matches[0][:-len(ext)]
            print(f"  [refresh_paths] Found video: {new_path}{ext}")
            break
    if new_path is None:
        new_path = video_base_path  # fallback
    for frame_data in world4d.values():
        frame_data['og_video_path'] = new_path


def _inject_k_calib(world4d, calib_json_path):
    """
    Load K from calib JSON and inject into every frame.
    Also emits a warning if K centre does not match image_shape in the JSON
    (which would indicate the K was calibrated at a different resolution).
    Always overwrites any existing K_calib so the standalone script uses the
    most up-to-date calibration values.
    """
    if not calib_json_path or not os.path.exists(calib_json_path):
        print(f"  [K_calib] No calib JSON at {calib_json_path!r}, skipping K injection.")
        return None

    with open(calib_json_path) as f:
        meta = json.load(f)

    K = np.array(meta['K'], dtype=np.float64)

    # Sanity-check: K centre should match image_shape stored in the JSON.
    if 'image_shape' in meta:
        calib_w = meta['image_shape']['width']
        calib_h = meta['image_shape']['height']
        cx, cy = K[0, 2], K[1, 2]
        if abs(cx - calib_w / 2) > 5 or abs(cy - calib_h / 2) > 5:
            print(
                f"  [K_calib] WARNING: K centre ({cx:.1f}, {cy:.1f}) does not match "
                f"calib image_shape ({calib_w}×{calib_h}).  K may be at the wrong "
                f"resolution for RGB projection."
            )
        else:
            print(f"  [K_calib] K centre ({cx:.1f},{cy:.1f}) matches "
                  f"image_shape ({calib_w}×{calib_h}) — OK.")

    for frame_data in world4d.values():
        frame_data['K_calib'] = K

    print(f"  [K_calib] Injected K from {calib_json_path}")
    return K


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Post-calibration decile-frame analysis (standalone).",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory containing w1_aligned.pkl and w2_aligned.pkl.",
    )
    parser.add_argument("--video_base_path_1", type=str, default=None,
                        help="Base path for camera-1 video files.")
    parser.add_argument("--video_base_path_2", type=str, default=None,
                        help="Base path for camera-2 video files.")
    parser.add_argument("--calib_json_path_1", type=str, default=None,
                        help="Calibration JSON for camera 1.")
    parser.add_argument("--calib_json_path_2", type=str, default=None,
                        help="Calibration JSON for camera 2.")
    parser.add_argument("--timestamps_path_1", type=str, default=None,
                        help=".npy timestamps file for camera 1.")
    parser.add_argument("--timestamps_path_2", type=str, default=None,
                        help=".npy timestamps file for camera 2.")
    parser.add_argument("--cam1_name", type=str, default=None,
                        help="Display name for camera 1 (derived from error_analysis_dict.pkl if omitted).")
    parser.add_argument("--cam2_name", type=str, default=None,
                        help="Display name for camera 2.")
    parser.add_argument("--max_num_frames", type=int, default=None,
                        help="Crop both world4ds to this many frames (for quick testing).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run error computation even if outputs already exist.")
    parser.add_argument("--fps", type=int, default=60,
                        help="Frames per second (used for time-axis labels).")
    # Decile visualization parameters
    parser.add_argument("--n_deciles", type=int, default=10,
                        help="Number of error deciles to visualize.")
    parser.add_argument("--n_per_decile", type=int, default=5,
                        help="Frames sampled per decile via Gonzalez algorithm.")
    parser.add_argument("--seq_len", type=int, default=10,
                        help="Number of consecutive frames per selected pose.")
    parser.add_argument("--n_subsample", type=int, default=10,
                        help="Subsampling step within each sequence.")

    args = parser.parse_args()

    output_folder_name = os.path.basename(os.path.normpath(args.output_dir))

    # --- Derive camera names ---
    cam1_name = args.cam1_name
    cam2_name = args.cam2_name

    if cam1_name is None or cam2_name is None:
        ead_path = os.path.join(args.output_dir, "error_analysis_dict.pkl")
        if os.path.exists(ead_path):
            try:
                ead = joblib.load(ead_path)
                meta = ead.get("metadata", {})
                cam1_name = cam1_name or meta.get("cam1_name", "Camera1")
                cam2_name = cam2_name or meta.get("cam2_name", "Camera2")
                print(f"  [cam names] Loaded from error_analysis_dict.pkl: {cam1_name!r}, {cam2_name!r}")
            except Exception as e:
                print(f"  [cam names] Could not load error_analysis_dict.pkl: {e}")
        cam1_name = cam1_name or "Camera1"
        cam2_name = cam2_name or "Camera2"

    print(f"Camera 1: {cam1_name}")
    print(f"Camera 2: {cam2_name}")

    # --- Load aligned world4d files ---
    w1_path = os.path.join(args.output_dir, "w1_aligned.pkl")
    w2_path = os.path.join(args.output_dir, "w2_aligned.pkl")

    for p in (w1_path, w2_path):
        if not os.path.exists(p):
            sys.exit(f"[ERROR] Required file not found: {p}\n"
                     f"Run the main alignment script first to produce aligned pkl files.")

    print("\n[Loading Aligned World4Ds]...")
    final_w1 = joblib.load(w1_path)
    final_w2 = joblib.load(w2_path)
    print(f"  Loaded {len(final_w1)} frames from camera 1")
    print(f"  Loaded {len(final_w2)} frames from camera 2")

    # --- Inject K_calib from calib JSONs (always overwrite for freshness) ---
    print("\n[Injecting K_calib]...")
    _inject_k_calib(final_w1, args.calib_json_path_1)
    _inject_k_calib(final_w2, args.calib_json_path_2)

    # --- Refresh video paths for the current machine ---
    def _get_session_name(world4d):
        for fd in world4d.values():
            vp = fd.get('og_video_path')
            if vp:
                return os.path.basename(vp)
        return None

    _refresh_video_paths(final_w1, args.video_base_path_1, _get_session_name(final_w1))
    _refresh_video_paths(final_w2, args.video_base_path_2, _get_session_name(final_w2))

    # --- Inject timestamps if provided ---
    for world4d, ts_path in [(final_w1, args.timestamps_path_1),
                              (final_w2, args.timestamps_path_2)]:
        if ts_path and os.path.exists(ts_path):
            timestamps = np.load(ts_path)
            print(f"  [timestamps] Loaded {ts_path} (shape={timestamps.shape})")
            for frame_idx, frame_data in world4d.items():
                if frame_idx < len(timestamps):
                    rel_ts = float(timestamps[frame_idx])
                    gts = frame_data.get('global_time_start', 0)
                    frame_data['relative_timestamp'] = rel_ts
                    frame_data['global_timestamp'] = rel_ts + gts

    # --- Crop to max_num_frames ---
    if args.max_num_frames is not None:
        keys1 = sorted(final_w1.keys())
        keys2 = sorted(final_w2.keys())
        final_w1 = {k: final_w1[k] for k in keys1[:args.max_num_frames]}
        final_w2 = {k: final_w2[k] for k in keys2[:args.max_num_frames]}
        print(f"\n  Cropped to --max_num_frames={args.max_num_frames}: "
              f"{len(final_w1)} / {len(final_w2)} frames")

    # --- Load fused world4d (must already exist from the main alignment script) ---
    fused_path = os.path.join(args.output_dir, "world4d_fused.pkl")
    if not os.path.exists(fused_path):
        sys.exit(
            f"[ERROR] world4d_fused.pkl not found at {fused_path}\n"
            f"Run the main alignment script first to produce the fused pkl:\n"
            f"  visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py"
        )
    print(f"\n[Spatial Fusion] Loading {fused_path} ...")
    world4d_fused = joblib.load(fused_path)
    print(f"  Loaded {len(world4d_fused)} fused frames.")

    # --- Identify pose drift (updates final_w1/w2 in-place with drift flags) ---
    print("\n[Identifying Pose Drift]...")
    final_w1, drift_stats_1 = identify_pose_drift(final_w1, verbose=False)
    final_w2, drift_stats_2 = identify_pose_drift(final_w2, verbose=False)
    _, drift_stats_fused    = identify_pose_drift(world4d_fused, verbose=False)
    print(f"  Camera 1: {drift_stats_1['drift_poses']}/{drift_stats_1['total_poses']} poses drifting "
          f"({drift_stats_1['drift_ratio']*100:.1f}%)")
    print(f"  Camera 2: {drift_stats_2['drift_poses']}/{drift_stats_2['total_poses']} poses drifting "
          f"({drift_stats_2['drift_ratio']*100:.1f}%)")

    # --- Compute fused errors ---
    print("\n[Computing pose alignment errors from fused data]...")
    err_fused = compute_fused_errors(world4d_fused)

    valid_mask   = err_fused['has_match'] & ~np.isnan(err_fused['pose_l2_procrustes_mean'])
    n_valid      = int(np.sum(valid_mask))
    valid_errors = err_fused['pose_l2_procrustes_mean'][valid_mask]
    if n_valid > 0:
        print(f"  Valid matched frames: {n_valid}")
        print(f"  PA-MPJPE mean={np.mean(valid_errors):.4f}m  "
              f"median={np.median(valid_errors):.4f}m  "
              f"p90={np.percentile(valid_errors, 90):.4f}m")
    else:
        print("  WARNING: No valid matched frames found.")

    # --- Generate decile-frame PDF + individual PNGs ---
    print("\n[Generating Decile-Frame Visualization]...")
    video_base_path = args.video_base_path_1 or args.video_base_path_2 or ""
    generate_decile_frames_pdf(
        world4d_fused=world4d_fused,
        final_w1=final_w1,
        final_w2=final_w2,
        err_fused=err_fused,
        cam1_name=cam1_name,
        cam2_name=cam2_name,
        output_dir=args.output_dir,
        video_base_path=video_base_path,
        output_folder_name=output_folder_name,
        n_deciles=args.n_deciles,
        n_per_decile=args.n_per_decile,
        seq_len=args.seq_len,
        n_subsample=args.n_subsample,
    )

    print("\nDone.")
    print(f"  Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()

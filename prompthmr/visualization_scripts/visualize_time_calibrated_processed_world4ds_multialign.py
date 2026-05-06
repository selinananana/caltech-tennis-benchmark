import argparse
import json
import joblib
import numpy as np
import sys
import os
import gc
from tqdm import tqdm
import matplotlib.pyplot as plt
import subprocess

from camera_pose_recovery.viz_camera_on_court_fast import FastTennisVisualizer
from utils.world4d_utils import (
    match_pid_ids,
    extract_matched_joints_by_pid_single,
    combine_world4ds_with_time_offset,
    compute_frame_errors,
    compute_all_frame_errors,
    optimize_chunk_offset,
    get_best_worst_frames,
    identify_pose_drift,
    get_drift_segments,
    compute_foot_skating_metric,
    compute_stability_metric,
    compute_cross_view_consistency_metrics,
    # Multi-camera functions
    build_spatial_overlap_graph,
    select_reference_camera,
    crop_world4ds_to_pairwise_overlap,
    match_pid_ids_multi,
    remap_pids_globally,
    spatial_fusion_mle_multi,
    compute_all_pairwise_frame_errors,
    compute_fused_errors_multi,
    compute_camera_person_angles_multi,
    compute_camera_vs_fused_error_dict,
    # Fragmentation metrics
    compute_naive_switch_count,
    compute_cvtss,
    apply_cvtss_stitching,
)
from utils.plots_and_pdf_analysis import (
    plot_error_comparison,
    plot_stacked_errors,
    plot_optimal_offsets_vs_chunk,
    plot_chunk_optimization_grid,
    visualize_frame_comparison_grid_zoomed,
    visualize_frame_comparison_grid_court,
    visualize_frame_comparison_grid_rgb,
    plot_per_joint_histograms_overlaid,
    plot_pose_l2_vs_time,
    create_text_figure,
    analyze_joint_error_correlations,
    generate_summary_pdf_vector,
    plot_pose_distribution_heatmap,
    plot_pose_error_heatmap,
    plot_per_pid_l2_errors,
    plot_foot_skating_comparison,
    plot_stability_unified,
    create_metrics_table_figure_multi,
    plot_raw_camera_depth_jitter,
    plot_joint_correlation_grid,
    visualize_footwork_analysis_multi,
    # Multi-camera plotting functions
    plot_l2_with_error_bands,
    plot_per_pair_l2,
    visualize_frame_comparison_grid_court_multi,
    visualize_frame_comparison_grid_zoomed_multi,
    plot_depth_vs_frame_multi,
    plot_pose_drift_speed_multi,
    plot_camera_person_angles_multi,
    plot_camera_overlap_graph,
    plot_per_person_pose_distribution,
    plot_error_dict_timeseries,
    plot_timestamp_alignment_grid,
    create_calibration_verification_video,
    plot_naive_switch_frames,
    plot_cvtss_switch_frames,
    create_switching_metrics_table_figure,
)

"""
Multi-camera alignment and fusion script.

Generalizes the 2-camera pipeline to N cameras (2-6):
- Detects spatial clusters (groups of cameras that see the same people)
- Per-cluster: selects reference camera, runs pairwise temporal calibration
- N-way MLE spatial fusion
- Pairwise error reporting with mean ± std bands
- Merges all clusters into one unified world4d_fused

Usage:
    python visualization_scripts/visualize_time_calibrated_processed_world4ds_multialign.py \
        --world4d_paths path1.pkl path2.pkl path3.pkl \
        --output_dir output/multi_cam_fusion \
        --start_offset -250 --end_offset 250 --offset_step 100 \
        --chunk_size 1000
"""

MAX_TRANSLATION_DISTANCE_FOR_MATCH = 2.0

JOINT_NAMES = [
    'nose', 'neck', 'right_shoulder', 'right_elbow', 'right_wrist', 'left_shoulder',
    'left_elbow', 'left_wrist', 'pelvis', 'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle', 'right_eye', 'left_eye', 'right_ear',
    'left_ear', 'left_big_toe', 'left_pinky', 'left_heel', 'right_big_toe', 'right_pinky',
    "right_heel"
]


def stitch_camera_pair(w4d_ref, w4d_other, fine_best, chunk_starts, all_chunk_starts,
                       chunk_size, calibrate_frame_subset):
    """
    Stitch a single camera pair using per-chunk temporal offsets.

    Returns:
        final_w_ref: Reference camera's aligned frames
        final_w_other: Other camera's aligned frames
    """
    calibrated_offsets = {c_start: fine_best[i] for i, c_start in enumerate(chunk_starts)
                          if fine_best[i] is not None}
    valid_offsets = [v for v in calibrated_offsets.values()]
    median_offset = float(np.median(valid_offsets)) if valid_offsets else 0.0

    if calibrate_frame_subset is not None and len(chunk_starts) < len(all_chunk_starts):
        stitch_chunk_starts = all_chunk_starts
    else:
        stitch_chunk_starts = chunk_starts

    final_w_ref = {}
    final_w_other = {}
    global_idx = 0

    for c_start in stitch_chunk_starts:
        off = calibrated_offsets.get(c_start, median_offset)
        if off is None:
            continue

        c_end = c_start + chunk_size
        valid_keys = [k for k in range(c_start, c_end) if k in w4d_ref]
        if not valid_keys:
            continue

        t_start = w4d_ref[valid_keys[0]]['global_timestamp']
        t_end = w4d_ref[valid_keys[-1]]['global_timestamp'] + 1.0

        w_ref_aligned, w_other_aligned, _ = combine_world4ds_with_time_offset(
            w4d_ref, w4d_other, off
        )

        for k in sorted(w_ref_aligned.keys()):
            frame_ref = w_ref_aligned[k]
            t = frame_ref['global_timestamp']

            if t_start <= t <= t_end:
                final_w_ref[global_idx] = frame_ref
                if k in w_other_aligned:
                    final_w_other[global_idx] = w_other_aligned[k]
                global_idx += 1

    return final_w_ref, final_w_other


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-camera temporal calibration and spatial fusion (N cameras)"
    )
    parser.add_argument("--world4d_paths", type=str, nargs='+', required=True,
                        help="Paths to N world4d pkl files")
    parser.add_argument("--output_dir", type=str, default="temp_frames/multi_cam_calibration")
    parser.add_argument("--start_offset", type=float, default=-200)
    parser.add_argument("--end_offset", type=float, default=200)
    parser.add_argument("--offset_step", type=float, default=20)
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--max_num_frames", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_render_frames", type=int, default=None)
    parser.add_argument("--generate_videos", action="store_true")
    parser.add_argument("--num_best_snippets", type=int, default=2)
    parser.add_argument("--num_worst_snippets", type=int, default=2)
    parser.add_argument("--video_base_path", type=str,
                        default="/Volumes/ilona_seagate/tennis_dataset/full_dataset")
    parser.add_argument("--calibrate_frame_subset", type=int, default=4)
    parser.add_argument("--fused_subsample_rate", type=int, default=1,
                        help="Subsample rate for world4d_fused timestamps (default=1, no subsampling)")
    parser.add_argument("--smpl_model", type=str, default="smplx", choices=["smpl", "smplx"],
                        help="SMPL model type. When 'smpl', excludes head and extra feet joints "
                             "from joint correlation analysis.")
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Number of parallel workers for offset optimization. "
                             "Use -1 for all CPU cores (default=1, serial).")

    args = parser.parse_args()

    # Joints absent in SMPL (vs SMPLX): head landmarks + extra toe/heel joints
    SMPL_EXCLUDED_JOINTS = (
        ['nose', 'neck', 'right_eye', 'left_eye', 'right_ear', 'left_ear',
         'left_pinky', 'left_heel', 'right_pinky', 'right_heel']
        if args.smpl_model == 'smpl' else None
    )

    N = len(args.world4d_paths)
    print(f"\n{'='*60}")
    print(f"MULTI-CAMERA ALIGNMENT ({N} cameras)")
    print(f"{'='*60}")

    # Extract camera names from paths
    cam_names = [os.path.basename(os.path.dirname(p)) for p in args.world4d_paths]
    for i, (name, path) in enumerate(zip(cam_names, args.world4d_paths)):
        print(f"  Camera {i}: {name}")
        print(f"    Path: {path}")

    output_folder_name = os.path.basename(os.path.normpath(args.output_dir))

    # Check for existing results
    fused_path = os.path.join(args.output_dir, "world4d_fused.pkl")
    aligned_paths = [os.path.join(args.output_dir, f"w{i}_aligned.pkl") for i in range(N)]

    all_aligned_exist = all(os.path.exists(p) for p in aligned_paths)

    if all_aligned_exist and not args.force:
        print("\n[Loading existing aligned data]...")
        final_world4ds = [joblib.load(p) for p in aligned_paths]
        # Load cluster info
        cluster_info_path = os.path.join(args.output_dir, "cluster_info.pkl")
        if os.path.exists(cluster_info_path):
            cluster_info = joblib.load(cluster_info_path)
            clusters = cluster_info['clusters']
            overlap_info = cluster_info['overlap_info']
        else:
            clusters = [list(range(N))]
            overlap_info = {'edges': [], 'num_matched_pids': {}}
    else:
        # ===================================================================
        # PHASE 0: LOAD AND PREPROCESS
        # ===================================================================
        print("\n[Phase 0] Loading data...")
        world4ds = []
        for i, path in enumerate(args.world4d_paths):
            print(f"  Loading camera {i}: {cam_names[i]}...")
            w4d = joblib.load(path)
            print(f"    {len(w4d)} frames")
            world4ds.append(w4d)

        # Temporal cropping
        print("\n[Phase 0] Cropping to pairwise temporal overlap...")
        world4ds = crop_world4ds_to_pairwise_overlap(world4ds)

        # Optional max_num_frames crop
        if args.max_num_frames is not None:
            for i in range(N):
                keys = sorted(world4ds[i].keys())
                if len(keys) > args.max_num_frames:
                    keep = keys[:args.max_num_frames]
                    world4ds[i] = {k: world4ds[i][k] for k in keep}
                    print(f"  Camera {i}: cropped to {args.max_num_frames} frames")

        # ===================================================================
        # PHASE 0.5: DETECT SPATIAL CLUSTERS
        # ===================================================================
        print("\n[Phase 0.5] Detecting spatial clusters...")
        clusters, overlap_info = build_spatial_overlap_graph(
            world4ds, max_distance=MAX_TRANSLATION_DISTANCE_FOR_MATCH
        )
        print(f"  Found {len(clusters)} spatial cluster(s):")
        for cl_idx, cluster in enumerate(clusters):
            names = [cam_names[i] for i in cluster]
            print(f"    Cluster {cl_idx}: cameras {cluster} ({', '.join(names)})")

        for (i, j), n_pids in overlap_info.get('num_matched_pids', {}).items():
            print(f"    Edge ({cam_names[i]}, {cam_names[j]}): {n_pids} matched PIDs")

        # Save cluster info
        os.makedirs(args.output_dir, exist_ok=True)
        cluster_info_path = os.path.join(args.output_dir, "cluster_info.pkl")
        joblib.dump({'clusters': clusters, 'overlap_info': overlap_info}, cluster_info_path)

        # ===================================================================
        # PER-CLUSTER PROCESSING
        # ===================================================================
        # We'll process each cluster independently:
        # 1. Select reference camera
        # 2. Match PIDs
        # 3. Coarse + fine temporal optimization
        # 4. Stitch
        # Then merge all clusters.

        all_figures = []

        # Title page
        camera_list_str = "\n".join([f"  Camera {i}: {cam_names[i]}" for i in range(N)])
        fig = create_text_figure(
            f"Multi-Camera Alignment ({N} cameras)",
            f"Cameras:\n{camera_list_str}\n\n"
            f"Clusters: {len(clusters)}"
        )
        all_figures.append(("Title Page", fig))

        # Camera overlap graph
        fig_graph = plot_camera_overlap_graph(clusters, overlap_info, cam_names,
                                                world4ds=world4ds)
        if fig_graph:
            all_figures.append(("Camera Spatial Overlap Graph", fig_graph))

        # --- POSE FRAGMENTATION METRICS (raw outputs, before any PID smoothing) ---
        print("\n[Computing Pose Fragmentation Metrics (pre-smoothing)]...")
        naive_switch_results = []
        for i, w4d in enumerate(world4ds):
            if w4d is not None and len(w4d) > 0:
                result = compute_naive_switch_count(w4d, spatial_threshold=0.2)
                naive_switch_results.append(result)
                print(f"  {cam_names[i]}: {result['count']} naive switches")
            else:
                naive_switch_results.append({'count': 0, 'events': []})

        valid_w4ds_for_cvtss = [w4d for w4d in world4ds if w4d is not None]
        cvtss_dict_pre = compute_cvtss(
            valid_w4ds_for_cvtss, max_gap_frames=30, spatial_threshold=1.0, confirmation_radius=1.0
        )
        cvtss_val_pre = cvtss_dict_pre['cvtss']
        cvtss_str_pre = f"{cvtss_val_pre:.3f}" if not (isinstance(cvtss_val_pre, float) and
                                                         np.isnan(cvtss_val_pre)) else "N/A"
        print(f"  CVTSS: {cvtss_str_pre} ({cvtss_dict_pre['num_confirmed']}/{cvtss_dict_pre['num_candidates']} confirmed)")

        # Build an index mapping valid-world4d-position back to original cam index
        valid_cam_indices_pre = [i for i, w4d in enumerate(world4ds) if w4d is not None]
        for valid_pos, cam_idx in enumerate(valid_cam_indices_pre):
            confirmed_for_cam = [e for e in cvtss_dict_pre['confirmed_events']
                                  if e['camera_a_idx'] == valid_pos]
            if confirmed_for_cam:
                print(f"  Applying CVTSS stitching to {cam_names[cam_idx]} "
                      f"({len(confirmed_for_cam)} events)...")
                world4ds[cam_idx] = apply_cvtss_stitching(world4ds[cam_idx], confirmed_for_cam)

        # Store final aligned world4ds (indexed by camera)
        final_world4ds = [None] * N
        per_camera_offsets = {}  # cam_idx -> list of fine offsets
        baseline_errors_per_pair = {}  # (ref_idx, cam_idx) -> err_0 dict

        for cl_idx, cluster in enumerate(clusters):
            print(f"\n{'='*60}")
            print(f"PROCESSING CLUSTER {cl_idx}: cameras {cluster}")
            print(f"{'='*60}")

            if len(cluster) == 1:
                # Single camera — no calibration needed
                cam_idx = cluster[0]
                print(f"  Single camera ({cam_names[cam_idx]}), no calibration needed.")
                final_world4ds[cam_idx] = world4ds[cam_idx]
                continue

            # --- Select reference camera ---
            ref_idx = select_reference_camera(world4ds, cluster)
            print(f"  Reference camera: {ref_idx} ({cam_names[ref_idx]})")

            # --- Match PIDs within cluster ---
            print(f"\n  [PID Matching]...")
            world4ds = match_pid_ids_multi(world4ds, ref_idx, cluster,
                                            max_distance=MAX_TRANSLATION_DISTANCE_FOR_MATCH,
                                            verbose=True)

            # --- Baseline analysis (offset 0) per pair ---
            fig = create_text_figure(
                f"Cluster {cl_idx}: Before Temporal Calibration",
                f"Cameras: {[cam_names[i] for i in cluster]}\n"
                f"Reference: {cam_names[ref_idx]}\n"
                f"Offset = 0ms"
            )
            all_figures.append((f"Cluster {cl_idx} Baseline", fig))

            for cam_idx in cluster:
                if cam_idx == ref_idx:
                    continue

                print(f"\n  [Baseline] {cam_names[ref_idx]} vs {cam_names[cam_idx]}...")
                w_ref_0, w_other_0, _ = combine_world4ds_with_time_offset(
                    world4ds[ref_idx], world4ds[cam_idx], 0
                )
                err_0 = compute_all_frame_errors(w_ref_0, w_other_0)

                fig = plot_pose_l2_vs_time(
                    err_0['timestamp'], err_0['pose_l2_procrustes_mean'], err_0['has_match'],
                    f"Baseline Pose L2: {cam_names[ref_idx]} vs {cam_names[cam_idx]}"
                )
                all_figures.append((f"Baseline Pose L2 ({cam_names[cam_idx]})", fig))

                fig = plot_pose_l2_vs_time(
                    err_0['timestamp'], err_0['trans_l2_mean'], err_0['has_match'],
                    f"Baseline Trans L2: {cam_names[ref_idx]} vs {cam_names[cam_idx]}",
                    ylabel='Translation L2 (m)'
                )
                all_figures.append((f"Baseline Trans L2 ({cam_names[cam_idx]})", fig))

                # Store baseline errors for later comparison
                baseline_errors_per_pair[(ref_idx, cam_idx)] = {
                    'trans_l2_mean': err_0.get('trans_l2_mean'),
                    'pose_l2_procrustes_mean': err_0.get('pose_l2_procrustes_mean'),
                    'timestamp': err_0.get('timestamp'),
                    'has_match': err_0.get('has_match'),
                }

                del w_ref_0, w_other_0
                gc.collect()

            # --- Coarse + Fine Temporal Optimization (per pair in cluster) ---
            for cam_idx in cluster:
                if cam_idx == ref_idx:
                    continue

                w4d_ref = world4ds[ref_idx]
                w4d_other = world4ds[cam_idx]

                print(f"\n  [Coarse Optimization] {cam_names[ref_idx]} vs {cam_names[cam_idx]}...")
                coarse_offsets = np.arange(args.start_offset,
                                           args.end_offset + args.offset_step,
                                           args.offset_step)

                max_key = max(w4d_ref.keys()) if w4d_ref else 0
                all_chunk_starts = list(range(0, max_key, args.chunk_size))

                # Filter valid chunks
                if args.calibrate_frame_subset is not None:
                    valid_chunk_starts = []
                    for c_start in all_chunk_starts:
                        c_end = c_start + args.chunk_size
                        valid_keys = [k for k in range(c_start, c_end) if k in w4d_ref]
                        if valid_keys:
                            valid_chunk_starts.append(c_start)

                    if args.calibrate_frame_subset < len(valid_chunk_starts):
                        n_sub = args.calibrate_frame_subset
                        indices = np.linspace(0, len(valid_chunk_starts) - 1, n_sub, dtype=int)
                        chunk_starts = [valid_chunk_starts[i] for i in indices]
                    else:
                        chunk_starts = valid_chunk_starts
                else:
                    chunk_starts = all_chunk_starts

                # Coarse optimization
                coarse_best = []
                coarse_opt_data = []
                for c_start in tqdm(chunk_starts, desc=f"Coarse ({cam_names[cam_idx]})"):
                    c_end = c_start + args.chunk_size
                    valid_keys = [k for k in range(c_start, c_end) if k in w4d_ref]
                    if not valid_keys:
                        coarse_best.append(None)
                        continue
                    best_off, stats_list = optimize_chunk_offset(
                        w4d_ref, w4d_other, c_start, c_end, coarse_offsets, valid_keys,
                        n_jobs=args.n_jobs
                    )
                    coarse_best.append(best_off)
                    coarse_opt_data.append({
                        'start_frame': c_start, 'offsets': coarse_offsets,
                        'stats': stats_list, 'best_offset': best_off
                    })

                coarse_grid_figs = plot_chunk_optimization_grid(
                    coarse_opt_data, f" (Coarse, {cam_names[cam_idx]})"
                )
                all_figures.extend(coarse_grid_figs)

                fig = plot_optimal_offsets_vs_chunk(
                    chunk_starts, coarse_best,
                    f" (Coarse, {cam_names[cam_idx]})", step_size=args.offset_step
                )
                if fig:
                    all_figures.append((f"Coarse Offsets ({cam_names[cam_idx]})", fig))

                del coarse_opt_data
                gc.collect()

                # Fine optimization
                print(f"\n  [Fine Optimization] {cam_names[ref_idx]} vs {cam_names[cam_idx]}...")
                fine_range = args.offset_step
                fine_step = args.offset_step / 8

                fine_best = []
                fine_opt_data = []
                for i_chunk, c_start in enumerate(tqdm(chunk_starts, desc=f"Fine ({cam_names[cam_idx]})")):
                    c_end = c_start + args.chunk_size
                    valid_keys = [k for k in range(c_start, c_end) if k in w4d_ref]
                    if not valid_keys or coarse_best[i_chunk] is None:
                        fine_best.append(coarse_best[i_chunk] if i_chunk < len(coarse_best) else None)
                        continue
                    coarse_offset = coarse_best[i_chunk]
                    fine_offsets = np.arange(coarse_offset - fine_range,
                                            coarse_offset + fine_range + fine_step,
                                            fine_step)
                    best_off, stats_list = optimize_chunk_offset(
                        w4d_ref, w4d_other, c_start, c_end, fine_offsets, valid_keys,
                        n_jobs=args.n_jobs
                    )
                    fine_best.append(best_off)
                    fine_opt_data.append({
                        'start_frame': c_start, 'offsets': fine_offsets,
                        'stats': stats_list, 'best_offset': best_off
                    })

                fine_grid_figs = plot_chunk_optimization_grid(
                    fine_opt_data, f" (Fine, {cam_names[cam_idx]})"
                )
                all_figures.extend(fine_grid_figs)

                fig = plot_optimal_offsets_vs_chunk(
                    chunk_starts, fine_best,
                    f" (Fine, {cam_names[cam_idx]})", step_size=fine_step
                )
                if fig:
                    all_figures.append((f"Fine Offsets ({cam_names[cam_idx]})", fig))

                per_camera_offsets[cam_idx] = fine_best

                del fine_opt_data
                gc.collect()

                # Stitch this camera pair
                print(f"\n  [Stitching] {cam_names[ref_idx]} vs {cam_names[cam_idx]}...")
                final_ref, final_other = stitch_camera_pair(
                    w4d_ref, w4d_other, fine_best, chunk_starts, all_chunk_starts,
                    args.chunk_size, args.calibrate_frame_subset
                )
                print(f"    Reference: {len(final_ref)} frames")
                print(f"    Camera {cam_idx}: {len(final_other)} frames")

                # Store aligned data
                if final_world4ds[ref_idx] is None:
                    final_world4ds[ref_idx] = final_ref
                final_world4ds[cam_idx] = final_other

            # If reference was never set (shouldn't happen), set it now
            if final_world4ds[ref_idx] is None:
                final_world4ds[ref_idx] = world4ds[ref_idx]

        # Save calibration results
        calib_results = {'per_camera_offsets': per_camera_offsets}
        calib_path = os.path.join(args.output_dir, "calibration_results.pkl")
        joblib.dump(calib_results, calib_path)
        print(f"\n  Calibration results saved to: {calib_path}")

        # Global PID remapping
        print("\n[Global PID Remapping]...")
        final_world4ds = remap_pids_globally(clusters, final_world4ds)

        # Save aligned world4ds
        for i in range(N):
            if final_world4ds[i] is not None:
                joblib.dump(final_world4ds[i], aligned_paths[i])
                print(f"  Saved aligned camera {i}: {aligned_paths[i]}")

    # ===================================================================
    # POST-ALIGNMENT ANALYSIS
    # ===================================================================
    post_figures = []

    # Ensure all_figures exists
    if 'all_figures' not in dir():
        all_figures = []

    # --- Error Computation (pairwise with bands) ---
    print("\n[Computing Pairwise Errors]...")

    # Filter to cameras that have data
    valid_world4ds = [w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0]
    valid_cam_indices = [i for i, w4d in enumerate(final_world4ds) if w4d is not None and len(w4d) > 0]
    valid_cam_names = [cam_names[i] for i in valid_cam_indices]

    if len(valid_world4ds) >= 2:
        err_pairwise = compute_all_pairwise_frame_errors(valid_world4ds)

        # Compute baseline mean values from stored baseline errors
        baseline_trans_means = {}   # (i,j) -> float
        baseline_pose_means = {}    # (i,j) -> float
        if 'baseline_errors_per_pair' in dir():
            for (ref_i, cam_j), bl_err in baseline_errors_per_pair.items():
                # Map original camera indices to valid_cam_indices positions
                if ref_i in valid_cam_indices and cam_j in valid_cam_indices:
                    vi = valid_cam_indices.index(ref_i)
                    vj = valid_cam_indices.index(cam_j)
                    pair_key = (vi, vj)
                    valid_bl = bl_err['has_match'] & ~np.isnan(bl_err['trans_l2_mean'])
                    if np.any(valid_bl):
                        baseline_trans_means[pair_key] = float(np.nanmean(bl_err['trans_l2_mean'][valid_bl]))
                    valid_pl = bl_err['has_match'] & ~np.isnan(bl_err['pose_l2_procrustes_mean'])
                    if np.any(valid_pl):
                        baseline_pose_means[pair_key] = float(np.nanmean(bl_err['pose_l2_procrustes_mean'][valid_pl]))

        # Overall baseline means (averaged across pairs)
        bl_trans_overall = float(np.mean(list(baseline_trans_means.values()))) if baseline_trans_means else None
        bl_pose_overall = float(np.mean(list(baseline_pose_means.values()))) if baseline_pose_means else None

        # L2 with error bands
        fig = plot_l2_with_error_bands(
            err_pairwise['timestamp'], err_pairwise['trans_l2_mean'],
            err_pairwise['trans_l2_std'],
            "Translation L2 (mean ± std across pairs)", "Translation L2 (m)",
            pair_errors=err_pairwise['trans_l2_per_pair'],
            pair_labels=err_pairwise['pair_labels'],
            cam_names=valid_cam_names,
            baseline_mean=bl_trans_overall
        )
        post_figures.append(("Translation L2 with Bands", fig))

        fig = plot_l2_with_error_bands(
            err_pairwise['timestamp'], err_pairwise['pose_l2_procrustes_mean'],
            err_pairwise['pose_l2_procrustes_std'],
            "Pose L2 Procrustes (mean ± std across pairs)", "Pose L2 (m)",
            pair_errors=err_pairwise['pose_l2_procrustes_per_pair'],
            pair_labels=err_pairwise['pair_labels'],
            cam_names=valid_cam_names,
            baseline_mean=bl_pose_overall
        )
        post_figures.append(("Pose L2 with Bands", fig))

        # Per-pair L2 plots
        fig = plot_per_pair_l2(
            err_pairwise['timestamp'], err_pairwise['trans_l2_per_pair'],
            err_pairwise['pair_labels'],
            "Per-Pair Translation L2", "Translation L2 (m)",
            cam_names=valid_cam_names,
            baseline_per_pair=baseline_trans_means
        )
        if fig:
            post_figures.append(("Per-Pair Translation L2", fig))

        fig = plot_per_pair_l2(
            err_pairwise['timestamp'], err_pairwise['pose_l2_procrustes_per_pair'],
            err_pairwise['pair_labels'],
            "Per-Pair Pose L2 (Procrustes)", "Pose L2 (m)",
            cam_names=valid_cam_names,
            baseline_per_pair=baseline_pose_means
        )
        if fig:
            post_figures.append(("Per-Pair Pose L2", fig))

        # MPJPE with error bands
        fig = plot_l2_with_error_bands(
            err_pairwise['timestamp'], err_pairwise['mpjpe_mean'],
            err_pairwise['mpjpe_std'],
            "MPJPE (mean ± std across pairs)", "MPJPE (m)",
            pair_errors=err_pairwise['mpjpe_per_pair'],
            pair_labels=err_pairwise['pair_labels'],
            cam_names=valid_cam_names,
        )
        post_figures.append(("MPJPE with Bands", fig))

        fig = plot_per_pair_l2(
            err_pairwise['timestamp'], err_pairwise['mpjpe_per_pair'],
            err_pairwise['pair_labels'],
            "Per-Pair MPJPE", "MPJPE (m)",
            cam_names=valid_cam_names,
        )
        if fig:
            post_figures.append(("Per-Pair MPJPE", fig))

        # --- Joint Error Correlation Analysis (N-choose-2 pairs) ---
        print("\n[Analyzing Joint Error Correlations - Per Pair]...")
        corr_matrices_by_pair = {}
        pair_corr_labels = []
        all_corr_matrices = []
        joint_names_used = None

        for pair_key in err_pairwise.get('pair_labels', []):
            vi, vj = pair_key
            if vi < len(valid_world4ds) and vj < len(valid_world4ds):
                cn_i = valid_cam_names[vi]
                cn_j = valid_cam_names[vj]
                pair_label = f"{cn_i} vs {cn_j}"
                print(f"  Computing per-joint errors for {pair_label}...")
                pair_err = compute_all_frame_errors(valid_world4ds[vi], valid_world4ds[vj])
                _, corr_mat, joint_names_used = analyze_joint_error_correlations(
                    pair_err['per_joint_l2_procrustes'],
                    title_prefix=f"{pair_label}: ",
                    exclude_joints=SMPL_EXCLUDED_JOINTS,
                )
                if corr_mat is not None:
                    corr_matrices_by_pair[pair_label] = corr_mat
                    pair_corr_labels.append(pair_label)
                    all_corr_matrices.append(corr_mat)

        # Average correlation matrix
        avg_corr_matrix = None
        if all_corr_matrices:
            avg_corr_matrix = np.mean(np.stack(all_corr_matrices, axis=0), axis=0)

        # Visualize grid + average
        if corr_matrices_by_pair:
            corr_grid_figs = plot_joint_correlation_grid(
                corr_matrices_by_pair, avg_corr_matrix, pair_corr_labels, joint_names_used
            )
            post_figures.extend(corr_grid_figs)

    # --- Pose Drift Detection ---
    print("\n[Identifying Pose Drift]...")
    drift_stats_list = []
    for i in range(N):
        if final_world4ds[i] is None or len(final_world4ds[i]) == 0:
            drift_stats_list.append(None)
            continue
        final_world4ds[i], drift_stats = identify_pose_drift(final_world4ds[i], verbose=False)
        drift_stats_list.append(drift_stats)
        print(f"  Camera {i} ({cam_names[i]}): {drift_stats['drift_poses']}/{drift_stats['total_poses']} "
              f"poses drifting ({drift_stats['drift_ratio']*100:.1f}%)")

    fig = plot_pose_drift_speed_multi(drift_stats_list, cam_names=cam_names)
    if fig:
        post_figures.append(("Pose Drift Speed", fig))

    # --- Physics Metrics: Foot Skating + Stability ---
    print("\n[Computing Foot Skating Metric]...")
    skating_metrics_dict = {}
    for i, w4d in enumerate(final_world4ds):
        if w4d is not None and len(w4d) > 0:
            skating_metrics_dict[cam_names[i]] = compute_foot_skating_metric(w4d, fps=args.fps)
            print(f"  Camera {i} ({cam_names[i]}): skating_mean={skating_metrics_dict[cam_names[i]]['skating_mean']:.4f}")

    print("\n[Computing Stability Metric]...")
    stability_metrics_dict = {}
    for i, w4d in enumerate(final_world4ds):
        if w4d is not None and len(w4d) > 0:
            stability_metrics_dict[cam_names[i]] = compute_stability_metric(w4d)
            print(f"  Camera {i} ({cam_names[i]}): stability_mean={stability_metrics_dict[cam_names[i]]['stability_mean']:.4f}")

    # --- Depth vs Frame ---
    fig = plot_depth_vs_frame_multi(
        [w4d for w4d in final_world4ds if w4d is not None],
        cam_names=[cam_names[i] for i, w4d in enumerate(final_world4ds) if w4d is not None]
    )
    if fig:
        post_figures.append(("Depth vs Frame", fig))

    # --- Raw Depth Jitter (per overlapping pair, up to 3 pairs) ---
    print("\n[Generating Depth Jitter Plots]...")
    overlap_edges_for_jitter = list(overlap_info.get('num_matched_pids', {}).keys())[:3]
    for (ei, ej) in overlap_edges_for_jitter:
        if final_world4ds[ei] is not None and final_world4ds[ej] is not None:
            fig_jitter = plot_raw_camera_depth_jitter(
                final_world4ds[ei], final_world4ds[ej],
                cam1_name=cam_names[ei], cam2_name=cam_names[ej]
            )
            post_figures.append((f"Raw Depth Jitter ({cam_names[ei]} vs {cam_names[ej]})", fig_jitter))

    # --- Spatial Fusion MLE ---
    if os.path.exists(fused_path) and not args.force:
        print("\n[Spatial Fusion] Loading existing fused world4d...")
        world4d_fused = joblib.load(fused_path)
        print(f"  Loaded {len(world4d_fused)} frames from: {fused_path}")
    else:
        print("\n[Spatial Fusion MLE]...")
        world4d_fused = spatial_fusion_mle_multi(final_world4ds, clusters)
        print(f"  Fused {len(world4d_fused)} frames")

        joblib.dump(world4d_fused, fused_path)
        print(f"  Saved to: {fused_path}")

    # --- Fused Subsample Rate ---
    if args.fused_subsample_rate > 1:
        keys_sorted = sorted(world4d_fused.keys())
        keys_to_keep = keys_sorted[::args.fused_subsample_rate]
        world4d_fused = {k: world4d_fused[k] for k in keys_to_keep}
        print(f"  Subsampled world4d_fused to {len(world4d_fused)} frames (rate={args.fused_subsample_rate})")

    # --- Fused Physics Metrics ---
    print("\n[Computing Fused Foot Skating Metric]...")
    skating_fused = compute_foot_skating_metric(world4d_fused, fps=args.fps)
    skating_metrics_dict['fused'] = skating_fused
    print(f"  Fused: skating_mean={skating_fused['skating_mean']:.4f}")

    print("\n[Computing Fused Stability Metric]...")
    stability_fused = compute_stability_metric(world4d_fused)
    stability_metrics_dict['fused'] = stability_fused
    print(f"  Fused: stability_mean={stability_fused['stability_mean']:.4f}")

    # Physics metric plots (all cameras + fused)
    all_skating_list = [skating_metrics_dict[cn] for cn in cam_names if cn in skating_metrics_dict]
    all_skating_labels = [cn for cn in cam_names if cn in skating_metrics_dict]
    all_skating_list.append(skating_fused)
    all_skating_labels.append("Fused Pose")
    fig = plot_foot_skating_comparison(all_skating_list, all_skating_labels)
    post_figures.append(("Foot Skating", fig))

    all_stability_list = [stability_metrics_dict[cn] for cn in cam_names if cn in stability_metrics_dict]
    all_stability_labels = [cn for cn in cam_names if cn in stability_metrics_dict]
    all_stability_list.append(stability_fused)
    all_stability_labels.append("Fused Pose")
    fig = plot_stability_unified(all_stability_list, all_stability_labels)
    post_figures.append(("Unified Stability Analysis", fig))

    # --- CROSS-VIEW CONSISTENCY METRICS (averaged over all valid pairs) ---
    print("\n[Computing Cross-View Consistency Metrics]...")
    consistency_scalars = {
        'stability_consistency': [],
        'foot_velocity_consistency': [],
        'foot_velocity_left': [],
        'foot_velocity_right': [],
        'foot_height_consistency': [],
        'foot_height_left': [],
        'foot_height_right': [],
    }
    for vi in range(len(valid_world4ds)):
        for vj in range(vi + 1, len(valid_world4ds)):
            cm = compute_cross_view_consistency_metrics(valid_world4ds[vi], valid_world4ds[vj])
            cn_i, cn_j = valid_cam_names[vi], valid_cam_names[vj]
            print(f"  {cn_i} vs {cn_j}:")
            print(f"    Stability consistency:    {cm['stability_consistency_mean']:.4f}m")
            print(f"    Foot vel. consistency:    {cm['foot_velocity_consistency_mean']:.4f}m/s")
            print(f"    Foot height consistency:  {cm['foot_height_consistency_mean']:.4f}m")
            for k in consistency_scalars:
                consistency_scalars[k].append(cm[f'{k}_mean'])

    import math as _math
    def _pair_mean(vals):
        valid = [v for v in vals if v is not None and not _math.isnan(v)]
        return float(np.mean(valid)) if valid else float('nan')

    consistency_summary = {k: round(_pair_mean(v), 6) for k, v in consistency_scalars.items()}
    print(f"  Mean stability consistency:    {consistency_summary['stability_consistency']:.4f}m")
    print(f"  Mean foot vel. consistency:    {consistency_summary['foot_velocity_consistency']:.4f}m/s")
    print(f"  Mean foot height consistency:  {consistency_summary['foot_height_consistency']:.4f}m")

    # --- POSE FRAGMENTATION FIGURES ---
    print("\n[Generating Pose Fragmentation Figures]...")
    fig_switch_table = create_switching_metrics_table_figure(
        naive_switch_results, cvtss_dict_pre, cam_names=cam_names,
    )
    post_figures.append(("Pose Fragmentation Metrics Table", fig_switch_table))

    for i, (w4d, ns_result) in enumerate(zip(world4ds, naive_switch_results)):
        if w4d is not None and ns_result.get('count', 0) > 0:
            fig_n = plot_naive_switch_frames(
                w4d, ns_result['events'], max_events=10,
                title=f"Naive Switch Events: {cam_names[i]}",
            )
            if fig_n is not None:
                post_figures.append((f"Naive Switches {cam_names[i]}", fig_n))

    fig_cvtss = plot_cvtss_switch_frames(
        valid_w4ds_for_cvtss, cvtss_dict_pre['confirmed_events'],
        cam_names=[cam_names[i] for i in valid_cam_indices_pre],
        max_events=5,
        title="CVTSS Confirmed Switch Events",
    )
    if fig_cvtss is not None:
        post_figures.append(("CVTSS Confirmed Switches", fig_cvtss))

    # --- Fused Errors ---
    print("\n[Computing fused errors]...")
    err_fused = compute_fused_errors_multi(world4d_fused)

    valid_mask = err_fused['has_match'] & ~np.isnan(err_fused['pose_l2_procrustes_mean'])
    valid_indices = err_fused['frame_idx'][valid_mask]
    valid_errors = err_fused['pose_l2_procrustes_mean'][valid_mask]

    if len(valid_indices) > 0:
        sorted_order = np.argsort(valid_errors)
        best_pose_idx = valid_indices[sorted_order[0]]
        worst_pose_idx = valid_indices[sorted_order[-1]]
        print(f"  Best pose alignment at frame {best_pose_idx} "
              f"(error: {valid_errors[sorted_order[0]]:.4f}m)")
        print(f"  Worst pose alignment at frame {worst_pose_idx} "
              f"(error: {valid_errors[sorted_order[-1]]:.4f}m)")

        # Fused error plots
        fig = plot_l2_with_error_bands(
            err_fused['timestamp'][valid_mask],
            err_fused['trans_l2_mean'][valid_mask],
            err_fused['trans_l2_std'][valid_mask],
            "Fused: Translation L2 (pairwise mean ± std)", "Translation L2 (m)"
        )
        post_figures.append(("Fused Translation L2", fig))

        fig = plot_l2_with_error_bands(
            err_fused['timestamp'][valid_mask],
            err_fused['pose_l2_procrustes_mean'][valid_mask],
            err_fused['pose_l2_procrustes_std'][valid_mask],
            "Fused: Pose L2 Procrustes (pairwise mean ± std)", "Pose L2 (m)"
        )
        post_figures.append(("Fused Pose L2", fig))

        fig = plot_l2_with_error_bands(
            err_fused['timestamp'][valid_mask],
            err_fused['mpjpe_mean'][valid_mask],
            err_fused['mpjpe_std'][valid_mask],
            "Fused: MPJPE (pairwise mean ± std)", "MPJPE (m)"
        )
        post_figures.append(("Fused MPJPE", fig))

    # --- Camera-vs-Fused Error Dict ---
    print("\n[Computing camera-vs-fused errors]...")
    error_dict = compute_camera_vs_fused_error_dict(world4d_fused, cam_names=cam_names)

    # Compute per-frame average depth (distance from person to each camera center).
    # Extract camera centers once from the first valid frame of each aligned world4d.
    _cam_centers_multi = []
    for _w4d_i in final_world4ds:
        if _w4d_i is not None and len(_w4d_i) > 0:
            _fk = next(iter(_w4d_i))
            _cam_mat = np.asarray(_w4d_i[_fk].get('camera', np.eye(4)), dtype=float)
            _cam_centers_multi.append(_cam_mat[:3, 3])
    _cam_centers_multi = np.stack(_cam_centers_multi) if _cam_centers_multi else None

    _avg_depth_per_frame_multi = []
    for _fidx in sorted(world4d_fused.keys()):
        _frame = world4d_fused[_fidx]
        _tw = _frame.get('trans_world')
        if _tw is not None and _cam_centers_multi is not None:
            try:
                _tw_np = np.asarray(_tw.numpy() if hasattr(_tw, 'numpy') else _tw, dtype=float)
                if _tw_np.ndim == 1:
                    _tw_np = _tw_np[np.newaxis, :]
                if _tw_np.shape[0] > 0:
                    _depths = np.linalg.norm(
                        _tw_np[:, np.newaxis, :] - _cam_centers_multi[np.newaxis, :, :], axis=-1
                    )  # (N_people, N_cams)
                    _avg_depth_per_frame_multi.append(float(np.mean(_depths)))
                    continue
            except Exception:
                pass
        _avg_depth_per_frame_multi.append(None)

    error_dict['mean_fused_pose_error']['avg_depth_m'] = _avg_depth_per_frame_multi

    for metric_key, metric_label in [('trans_l2', 'Translation L2 (m)'),
                                      ('pose_l2', 'Pose L2 (m)'),
                                      ('mpjpe', 'MPJPE (m)'),
                                      ('pa_mpjpe', 'PA-MPJPE (m)')]:
        fig = plot_error_dict_timeseries(
            error_dict, metric_key,
            f"Camera vs Fused: {metric_label}",
            ylabel=metric_label, cam_names=cam_names
        )
        post_figures.append((f"Camera vs Fused {metric_key}", fig))

    # --- Fused Joint Error Correlation Analysis ---
    print("\n[Analyzing Joint Error Correlations - Fused]...")
    corr_figs_fused, fused_corr_matrix, fused_corr_joint_names = analyze_joint_error_correlations(
        err_fused['per_joint_l2_procrustes'],
        title_prefix="Fused: ",
        exclude_joints=SMPL_EXCLUDED_JOINTS,
    )
    post_figures.extend(corr_figs_fused)

    # --- Pose Error by Court Position ---
    print("\n[Pose Error by Court Position]...")
    fig = plot_pose_error_heatmap(
        world4d_fused, err_fused,
        title="Pose Error by Court Position (with Camera FoV)",
        world4ds=[w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0],
        cam_names=[cam_names[i] for i, w4d in enumerate(final_world4ds)
                   if w4d is not None and len(w4d) > 0]
    )
    if fig:
        post_figures.append(("Pose Error by Court Position", fig))

    # --- Court and Zoomed Visualizations ---
    print("\n[Generating multi-camera visualizations]...")
    valid_w4ds_for_viz = [w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0]
    valid_names_for_viz = [cam_names[i] for i, w4d in enumerate(final_world4ds)
                           if w4d is not None and len(w4d) > 0]

    if len(valid_indices) > 0:
        best_frames = valid_indices[sorted_order[:3]].tolist()
        worst_frames = valid_indices[sorted_order[-3:][::-1]].tolist()

        fig = visualize_frame_comparison_grid_court_multi(
            valid_w4ds_for_viz, best_frames, cam_names=valid_names_for_viz,
            title="Best Aligned Frames - Court View"
        )
        if fig:
            post_figures.append(("Best Frames Court View", fig))

        fig = visualize_frame_comparison_grid_court_multi(
            valid_w4ds_for_viz, worst_frames, cam_names=valid_names_for_viz,
            title="Worst Aligned Frames - Court View"
        )
        if fig:
            post_figures.append(("Worst Frames Court View", fig))

        fig = visualize_frame_comparison_grid_zoomed_multi(
            valid_w4ds_for_viz, best_frames, cam_names=valid_names_for_viz,
            title="Best Aligned Frames - Zoomed Skeleton View"
        )
        if fig:
            post_figures.append(("Best Frames Zoomed", fig))

        fig = visualize_frame_comparison_grid_zoomed_multi(
            valid_w4ds_for_viz, worst_frames, cam_names=valid_names_for_viz,
            title="Worst Aligned Frames - Zoomed Skeleton View"
        )
        if fig:
            post_figures.append(("Worst Frames Zoomed", fig))

    # --- Footwork Analysis (Multi-Camera) ---
    print("\n[Generating Footwork Visualization (Multi-Camera)]...")
    if len(valid_indices) > 0:
        # Build ordered lists: N cameras (valid only) + fused at end
        fw_world4ds = [final_world4ds[valid_cam_indices[vi]] for vi in range(len(valid_cam_names))]
        fw_stability = [stability_metrics_dict.get(cn) for cn in valid_cam_names] + [stability_fused]
        fw_skating = [skating_metrics_dict.get(cn) for cn in valid_cam_names] + [skating_fused]

        footwork_frames_best = best_frames[:1]
        footwork_figs_best = visualize_footwork_analysis_multi(
            fw_world4ds, world4d_fused, footwork_frames_best,
            stability_metrics_list=fw_stability,
            skating_metrics_list=fw_skating,
            cam_names=valid_cam_names,
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            fps=args.fps,
            title="Footwork Analysis: Best Aligned Pose"
        )
        post_figures.extend(footwork_figs_best)

        footwork_frames_worst = worst_frames[:1]
        footwork_figs_worst = visualize_footwork_analysis_multi(
            fw_world4ds, world4d_fused, footwork_frames_worst,
            stability_metrics_list=fw_stability,
            skating_metrics_list=fw_skating,
            cam_names=valid_cam_names,
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            fps=args.fps,
            title="Footwork Analysis: Worst Aligned Pose"
        )
        post_figures.extend(footwork_figs_worst)

    # --- Camera-Person Angles ---
    print("\n[Computing camera-person angles]...")
    angle_data = compute_camera_person_angles_multi(world4d_fused)
    fig = plot_camera_person_angles_multi(angle_data, cam_names=cam_names)
    if fig:
        post_figures.append(("Camera-Person Angles", fig))

    # --- Pose Distribution Heatmap (overall) ---
    fig = plot_pose_distribution_heatmap(world4d_fused, title="Fused Pose Distribution on Court")
    if fig:
        post_figures.append(("Pose Distribution Heatmap", fig))

    # --- Per-Person Pose Distribution Grid ---
    fig = plot_per_person_pose_distribution(world4d_fused,
                                            title="Per-Person Pose Distribution on Court")
    if fig:
        post_figures.append(("Per-Person Pose Distribution", fig))

    # --- Generate Videos (optional) ---
    if args.generate_videos:
        print("\n[Generating Videos]...")
        viz = FastTennisVisualizer()

        all_fused_keys = sorted(world4d_fused.keys())
        if args.max_render_frames is not None and args.max_render_frames < len(all_fused_keys):
            render_keys = all_fused_keys[:args.max_render_frames]
        else:
            render_keys = all_fused_keys

        frames_dir = os.path.join(args.output_dir, "frames_fused")
        os.makedirs(frames_dir, exist_ok=True)

        for render_idx, frame_idx in enumerate(tqdm(render_keys, desc="Rendering frames")):
            fused_frame = world4d_fused[frame_idx]

            # Collect joints per camera
            camera_joints = [[] for _ in range(N)]
            camera_data_list = fused_frame.get('camera_data', [])
            for person_cam_data in camera_data_list:
                for cam_obs in person_cam_data:
                    ci = cam_obs['camera_idx']
                    if ci < N:
                        camera_joints[ci].append(cam_obs['joints_world'])

            # Fused joints
            fused_joints = fused_frame['joints_world']
            if hasattr(fused_joints, 'numpy'):
                fused_joints = fused_joints.numpy()
            fused_joints_list = [fused_joints[p] for p in range(len(fused_joints))]

            # Camera rotations/translations
            rotations = []
            translations = []
            for ci in range(N):
                if final_world4ds[ci] is not None:
                    first_key = next(iter(final_world4ds[ci]))
                    cam_mat = final_world4ds[ci][first_key].get('camera', np.eye(4))
                    rotations.append(cam_mat[:3, :3])
                    translations.append(cam_mat[:3, 3])
                else:
                    rotations.append(None)
                    translations.append(None)

            global_ts = fused_frame.get('global_timestamp')

            viz.visualize_n_cameras_with_global_pose(
                camera_joints, fused_joints_list, render_idx,
                rotations=rotations, translations=translations,
                camera_labels=cam_names,
                title=f"Multi-Camera Fused Pose",
                output_dir=frames_dir,
                global_timestamp=global_ts,
            )

        # Generate video with ffmpeg
        video_path = os.path.join(args.output_dir, "fused_poses.mp4")
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-crf', '18', video_path
        ], check=False)
        print(f"  Video saved to: {video_path}")

    # --- Summary Statistics ---
    print("\n[Computing summary statistics]...")
    mean_trans_l2 = np.nanmean(err_fused['trans_l2_mean'])
    mean_pose_l2 = np.nanmean(err_fused['pose_l2_procrustes_mean'])

    # Per-joint errors
    valid_pj_errors = []
    for e in err_fused.get('per_joint_l2_procrustes', []):
        if isinstance(e, np.ndarray) and e.size > 0:
            if e.ndim == 1 and e.shape[0] == 25:
                valid_pj_errors.append(e)
            elif e.ndim == 2 and e.shape[1] == 25:
                for row in e:
                    valid_pj_errors.append(row)

    if valid_pj_errors:
        pj_error_matrix = np.stack(valid_pj_errors)
    else:
        pj_error_matrix = np.array([])

    # Num cameras distribution
    num_cameras_all = []
    for frame_data in world4d_fused.values():
        nc = frame_data.get('num_cameras')
        if nc is not None:
            if hasattr(nc, 'numpy'):
                nc = nc.numpy()
            num_cameras_all.extend(nc.tolist())

    # Build saved outputs
    saved_outputs = {
        'mean_pose_translation_l2_error': np.float32(mean_trans_l2),
        'mean_joint_l2_error': np.float32(mean_pose_l2),
        'num_cameras': len(args.world4d_paths),
        'num_clusters': len(clusters),
        'clusters': np.array(str(clusters)),
    }

    if len(num_cameras_all) > 0:
        saved_outputs['num_cameras_per_pose'] = np.array(num_cameras_all)

    # Add per-joint errors
    if len(pj_error_matrix) > 0:
        for joint_idx, joint_name in enumerate(JOINT_NAMES):
            if joint_idx < pj_error_matrix.shape[1]:
                saved_outputs[f'{joint_name}_l2_error'] = pj_error_matrix[:, joint_idx]

    output_stats_path = os.path.join(args.output_dir, "calibration_statistics.npz")
    np.savez(output_stats_path, **saved_outputs)
    print(f"  Saved statistics to: {output_stats_path}")

    # --- Generate error_metrics.json ---
    print("\n[Generating error_metrics.json]...")

    mean_mpjpe = np.nanmean(err_fused['mpjpe_mean'])

    def _to_list(arr):
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=float)
        return [None if np.isnan(v) else round(float(v), 6) for v in arr]

    # Camera info
    cameras_info = []
    for i in range(N):
        video_path = None
        if final_world4ds[i] is not None and len(final_world4ds[i]) > 0:
            first_key = next(iter(final_world4ds[i]))
            video_path = final_world4ds[i][first_key].get('og_video_path')
        cameras_info.append({
            'index': i,
            'name': cam_names[i],
            'video_path': str(video_path) if video_path else None,
        })

    # Pairwise errors
    pairwise_json = {}
    if 'err_pairwise' in dir() and err_pairwise is not None:
        for pair_key in err_pairwise.get('pair_labels', []):
            pk_str = str(pair_key)
            pairwise_json[pk_str] = {
                'trans_l2': _to_list(err_pairwise['trans_l2_per_pair'].get(pair_key)),
                'pose_l2': _to_list(err_pairwise['pose_l2_procrustes_per_pair'].get(pair_key)),
                'mpjpe': _to_list(err_pairwise['mpjpe_per_pair'].get(pair_key)),
            }

    # Camera-vs-fused errors
    error_dict_json = {
        'frame_indices': error_dict['frame_indices'].tolist(),
        'timestamps': _to_list(error_dict['timestamps']),
        'mean_fused_pose_error': {
            m: _to_list(error_dict['mean_fused_pose_error'][m])
            for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
        },
    }
    # Depth: stored as a plain list (may contain None), not a numpy array
    _depth_raw = error_dict['mean_fused_pose_error'].get('avg_depth_m')
    if _depth_raw is not None:
        error_dict_json['mean_fused_pose_error']['avg_depth_m'] = [
            None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 4)
            for v in _depth_raw
        ]
    for key in error_dict:
        if key.endswith('_fused_pose'):
            error_dict_json[key] = {
                m: _to_list(error_dict[key][m])
                for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
            }

    # Summary means
    mean_fused = error_dict['mean_fused_pose_error']
    _metrics_keys = ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
    summary_camera_vs_fused = {
        m: round(float(np.nanmean(mean_fused[m])), 6)
        for m in _metrics_keys
    }

    # Per-camera breakdown: cam_name -> {metric -> value}
    per_camera_vs_fused = {}
    for cn in cam_names:
        cam_key = f"{cn}_fused_pose"
        if cam_key in error_dict:
            per_camera_vs_fused[cn] = {
                m: round(float(np.nanmean(error_dict[cam_key][m])), 6)
                for m in _metrics_keys
            }

    summary_pairwise = {
        'trans_l2': round(float(mean_trans_l2), 6),
        'pose_l2': round(float(mean_pose_l2), 6),
        'mpjpe': round(float(mean_mpjpe), 6),
        'pa_mpjpe': round(float(mean_pose_l2), 6),
    }

    # Per-pair pairwise errors
    summary_pairwise_per_pair = {}
    if 'err_pairwise' in dir() and err_pairwise is not None:
        for pair_key in err_pairwise.get('pair_labels', []):
            vi, vj = pair_key
            if vi < len(valid_cam_names) and vj < len(valid_cam_names):
                pair_label = f"{valid_cam_names[vi]}_vs_{valid_cam_names[vj]}"
                summary_pairwise_per_pair[pair_label] = {
                    'trans_l2': round(float(np.nanmean(err_pairwise['trans_l2_per_pair'].get(pair_key, [np.nan]))), 6),
                    'pose_l2': round(float(np.nanmean(err_pairwise['pose_l2_procrustes_per_pair'].get(pair_key, [np.nan]))), 6),
                    'mpjpe': round(float(np.nanmean(err_pairwise['mpjpe_per_pair'].get(pair_key, [np.nan]))), 6),
                }

    error_metrics = {
        'cameras': cameras_info,
        'error_dict': error_dict_json,
        'pairwise_errors': pairwise_json,
        'summary': {
            'pairwise_mean': summary_pairwise,
            'pairwise_per_pair': summary_pairwise_per_pair,
            'camera_vs_fused_mean': summary_camera_vs_fused,
            'per_camera_vs_fused': per_camera_vs_fused,
            'cross_view_consistency': consistency_summary,
        },
    }

    json_path = os.path.join(args.output_dir, "error_metrics.json")
    with open(json_path, 'w') as f:
        json.dump(error_metrics, f, indent=2)
    print(f"  Saved: {json_path}")

    # --- Summary Metrics Table Figure ---
    print("\n[Adding Summary Metrics Table to PDF]...")
    valid_cam_names_for_table = [cn for cn in cam_names if cn in skating_metrics_dict]
    skating_table_values = {
        'pairwise': float(np.mean([skating_metrics_dict[cn]['skating_mean']
                                   for cn in valid_cam_names_for_table])) if valid_cam_names_for_table else float('nan'),
        'fused': skating_fused['skating_mean'],
    }
    skating_table_values.update({cn: skating_metrics_dict[cn]['skating_mean']
                                  for cn in valid_cam_names_for_table})

    stability_table_values = {
        'pairwise': float(np.mean([stability_metrics_dict[cn]['stability_mean']
                                    for cn in valid_cam_names_for_table])) if valid_cam_names_for_table else float('nan'),
        'fused': stability_fused['stability_mean'],
    }
    stability_table_values.update({cn: stability_metrics_dict[cn]['stability_mean']
                                    for cn in valid_cam_names_for_table})

    consistency_table_values = {
        'stability_consistency': consistency_summary['stability_consistency'],
        'foot_velocity_consistency': consistency_summary['foot_velocity_consistency'],
        'foot_height_consistency': consistency_summary['foot_height_consistency'],
    }

    fig_table = create_metrics_table_figure_multi(
        summary_pairwise,
        summary_camera_vs_fused,
        per_camera_vs_fused,
        valid_cam_names_for_table,
        skating_values=skating_table_values,
        stability_values=stability_table_values,
        consistency_values=consistency_table_values,
    )
    post_figures.append(("Summary Metrics Table", fig_table))

    # --- Terminal Summary Table ---
    print(f"\n  {'='*70}")
    print(f"  Summary Metrics Table")
    print(f"  {'='*70}")
    print(f"  {'Metric':<25} | {'Pairwise Mean':>15} | {'Cam-vs-Fused Mean':>18}")
    print(f"  {'-'*25}-+-{'-'*15}-+-{'-'*18}")
    for m_key, m_label in [('trans_l2', 'Translation L2'),
                            ('pose_l2', 'Pose L2 (centered)'),
                            ('mpjpe', 'MPJPE (world)'),
                            ('pa_mpjpe', 'PA-MPJPE')]:
        pw_val = summary_pairwise.get(m_key, float('nan'))
        cf_val = summary_camera_vs_fused.get(m_key, float('nan'))
        print(f"  {m_label:<25} | {pw_val:>14.4f}m | {cf_val:>17.4f}m")
    print(f"  {'='*70}")

    print(f"\n  Additional Info:")
    print(f"    N cameras: {N}")
    print(f"    N clusters: {len(clusters)}")
    if num_cameras_all:
        nc_arr = np.array(num_cameras_all)
        print(f"    Poses with 1 camera: {np.sum(nc_arr == 1)} ({np.mean(nc_arr == 1)*100:.1f}%)")
        for n_cam in range(2, N + 1):
            count = np.sum(nc_arr == n_cam)
            if count > 0:
                print(f"    Poses with {n_cam} cameras: {count} ({count/len(nc_arr)*100:.1f}%)")

    # --- Timestamp Alignment Verification ---
    print("\n[Generating Timestamp Alignment Verification]...")
    valid_w4ds_ts = [w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0]
    valid_names_ts = [cam_names[i] for i, w4d in enumerate(final_world4ds)
                      if w4d is not None and len(w4d) > 0]
    fig_ts = plot_timestamp_alignment_grid(
        valid_w4ds_ts,
        cam_names=valid_names_ts,
        video_base_path=args.video_base_path,
    )
    if fig_ts:
        post_figures.append(("Timestamp Alignment Verification", fig_ts))

    cal_video_path = os.path.join(args.output_dir, "calibration_verification.mp4")
    create_calibration_verification_video(
        valid_w4ds_ts,
        cam_names=valid_names_ts,
        video_base_path=args.video_base_path,
        output_path=cal_video_path,
    )

    # --- GENERATE FINAL PDF ---
    print("\n[Generating PDF Analysis]...")
    pdf_filename = f"{output_folder_name}.pdf"
    pdf_path = os.path.join(args.output_dir, pdf_filename)

    combined_figures = []
    if all_figures:
        combined_figures.extend(all_figures)
    if post_figures:
        combined_figures.extend(post_figures)

    if combined_figures:
        generate_summary_pdf_vector(pdf_path, combined_figures)
        print(f"  PDF saved to: {pdf_path}")

    print(f"\n{'='*60}")
    print("ALL PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Fused world4d: {os.path.basename(fused_path)}")
    print(f"  Statistics: {os.path.basename(output_stats_path)}")
    if combined_figures:
        print(f"  PDF: {pdf_filename}")

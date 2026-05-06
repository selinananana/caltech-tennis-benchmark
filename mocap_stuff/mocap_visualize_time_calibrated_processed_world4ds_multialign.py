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

from mocap_stuff.mocap_grid_visualizer import MocapGridVisualizer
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
)
from utils.plots_and_pdf_analysis import (
    plot_error_comparison,
    plot_stacked_errors,
    plot_optimal_offsets_vs_chunk,
    plot_chunk_optimization_grid,
    visualize_frame_comparison_grid_zoomed,
    visualize_frame_comparison_grid_rgb,
    plot_per_joint_histograms_overlaid,
    plot_pose_l2_vs_time,
    create_text_figure,
    analyze_joint_error_correlations,
    generate_summary_pdf_vector,
    plot_per_pid_l2_errors,
    plot_foot_skating_comparison,
    plot_stability_unified,
    create_metrics_table_figure_multi,
    plot_angle_vs_error_scatter_multi,
    # Multi-camera plotting functions
    plot_l2_with_error_bands,
    plot_per_pair_l2,
    visualize_frame_comparison_grid_zoomed_multi,
    plot_depth_vs_frame_multi,
    plot_pose_drift_speed_multi,
    plot_camera_person_angles_multi,
    plot_camera_overlap_graph,
)

from mocap_stuff.mocap_plots import (
    visualize_frame_comparison_grid_mocap,
    visualize_frame_comparison_grid_mocap_multi,
    visualize_frame_comparison_grid_rgb_multi,
    visualize_footwork_analysis_mocap_multi,
    plot_error_dict_timeseries,
    plot_pose_distribution_heatmap_mocap,
    plot_pose_error_heatmap_mocap,
    plot_per_person_pose_distribution_mocap,
    MULTI_CAM_COLORS,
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

python mocap_visualize_time_calibrated_processed_world4ds_multialign.py \
    --world4d_path_1 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_45_000_court1_X_8_16_50_36_513/world_fuse.pkl \
    --world4d_path_2 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_38_000_court1_X_2_16_50_42_008/world_fuse.pkl \
    --world4d_path_3 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_28_000_court1_X_4_16_50_31_440/world_fuse.pkl \
    --output_dir ../prompthmr/temp_frames/feb_16/mocap2/ \
    --start_offset -500 \
    --end_offset 500 \
    --offset_step 100 \
    --chunk_size 1000 \
    --num_optimization_chunks 4 \
    --start_frame 0 \
    --num_frames 1000 \
    --frame_subsample 5 \
    --generate_videos \
    --force

    python mocap_visualize_time_calibrated_processed_world4ds_multialign.py \
        --world4d_paths /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_45_000_court1_X_8_16_50_36_513/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_38_000_court1_X_2_16_50_42_008/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_28_000_court1_X_4_16_50_31_440/world_fuse.pkl \
        --output_dir ../prompthmr/temp_frames/feb_17/multi_cam_fusion_513_008_440 \
        --start_offset -250 --end_offset 250 --offset_step 100 \
        --chunk_size 1000

    python mocap_visualize_time_calibrated_processed_world4ds_multialign.py \
        --world4d_paths /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_37_31_000_court1_X_3_16_46_26_976/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_37_20_000_court1_X_1_16_46_36_203/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_36_53_000_court1_X_6_16_43_27_030/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_37_20_000_court1_X_1_16_46_36_203/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_37_43_000_court1_X_5_16_42_27_008/world_fuse.pkl /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_43_28_000_court1_X_7_16_46_44_748/world_fuse.pkl \
        --output_dir ../prompthmr/temp_frames/feb_17/multi_cam_fusion_976_203_030_008_440 \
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
    parser.add_argument("--calibrate_frame_subset", type=int, default=None)
    parser.add_argument("--start_frame", type=int, default=0,
                        help="Frame index to start video rendering from. Default: 0")
    parser.add_argument("--num_frames", type=int, default=500,
                        help="Number of frames to render for videos. Default: 500")
    parser.add_argument("--frame_subsample", type=int, default=1,
                        help="Render every Nth frame (1=all, 2=every other, etc). Default: 1")
    parser.add_argument("--num_grid_frames", type=int, default=3,
                        help="Number of frame columns in RGB grid visualizations. Default: 3")

    args = parser.parse_args()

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

                # Per-PID L2 error plot (baseline)
                fig = plot_per_pid_l2_errors(err_0,
                    title=f"Per-PID Pose L2 (Before): {cam_names[ref_idx]} vs {cam_names[cam_idx]}")
                if fig:
                    all_figures.append((f"Per-PID L2 Before ({cam_names[cam_idx]})", fig))

                # Joint error correlation analysis (baseline)
                if err_0.get('per_joint_l2_procrustes'):
                    corr_figs = analyze_joint_error_correlations(
                        err_0['per_joint_l2_procrustes'],
                        title_prefix=f"Before ({cam_names[cam_idx]}): "
                    )
                    all_figures.extend(corr_figs)

                # Per-joint histogram (baseline)
                if err_0.get('per_joint_l2') and err_0.get('per_joint_l2_procrustes'):
                    fig = plot_per_joint_histograms_overlaid(
                        err_0['per_joint_l2'], err_0['per_joint_l2_procrustes'],
                        f"Per-Joint Error (Before): {cam_names[cam_idx]}", use_log=True
                    )
                    if fig:
                        all_figures.append((f"Per-Joint Hist Before ({cam_names[cam_idx]})", fig))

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
                        w4d_ref, w4d_other, c_start, c_end, coarse_offsets, valid_keys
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
                        w4d_ref, w4d_other, c_start, c_end, fine_offsets, valid_keys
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

    # Find drift segments for each camera
    for i in range(N):
        if final_world4ds[i] is not None and len(final_world4ds[i]) > 0:
            drift_segments = get_drift_segments(final_world4ds[i], min_segment_length=10)
            if drift_segments:
                print(f"  Camera {i} ({cam_names[i]}) drift segments: "
                      f"{drift_segments[:3]}{'...' if len(drift_segments) > 3 else ''}")

    # --- Depth vs Frame ---
    fig = plot_depth_vs_frame_multi(
        [w4d for w4d in final_world4ds if w4d is not None],
        cam_names=[cam_names[i] for i, w4d in enumerate(final_world4ds) if w4d is not None]
    )
    if fig:
        post_figures.append(("Depth vs Frame", fig))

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

    # --- Fused Errors (pairwise) ---
    print("\n[Computing fused errors (pairwise)]...")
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
            "Fused PA-MPJPE (pairwise mean ± std)", "Pose L2 (m)"
        )
        post_figures.append(("Fused Pose L2", fig))

        # MPJPE pairwise plot
        fig = plot_l2_with_error_bands(
            err_fused['timestamp'][valid_mask],
            err_fused['mpjpe_mean'][valid_mask],
            err_fused['mpjpe_std'][valid_mask],
            "Fused: MPJPE (pairwise mean ± std)", "MPJPE (m)"
        )
        post_figures.append(("Fused MPJPE", fig))

        # Per-PID L2 error plot
        fig = plot_per_pid_l2_errors(err_fused, title="Per-PID Pose L2 Error (Fused)")
        if fig:
            post_figures.append(("Per-PID Pose L2 Error", fig))

        # Stacked errors plot (translation + pose)
        fig = plot_stacked_errors(
            err_fused['timestamp'][valid_mask],
            err_fused['trans_l2_mean'][valid_mask],
            err_fused['pose_l2_procrustes_mean'][valid_mask],
            err_fused['has_match'][valid_mask],
            "Fused Errors: Translation + Pose"
        )
        post_figures.append(("Stacked Fused Errors", fig))

    # --- Camera-vs-Fused Error Dict ---
    print("\n[Computing camera-vs-fused errors]...")
    error_dict = compute_camera_vs_fused_error_dict(world4d_fused, cam_names=cam_names)

    # Plot error dict timeseries for each metric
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

    # Joint error correlations
    if err_fused.get('per_joint_l2_procrustes'):
        print("\n[Analyzing Joint Error Correlations]...")
        corr_figs = analyze_joint_error_correlations(
            err_fused['per_joint_l2_procrustes'],
            title_prefix="Fused: "
        )
        post_figures.extend(corr_figs)

    # Per-joint histograms (procrustes errors)
    if err_fused.get('per_joint_l2_procrustes'):
        fig = plot_per_joint_histograms_overlaid(
            err_fused['per_joint_l2_procrustes'],
            err_fused['per_joint_l2_procrustes'],
            "Per-Joint Error Distribution (Procrustes)", use_log=True
        )
        if fig:
            post_figures.append(("Per-Joint Histograms", fig))

    # --- Pose Error by Grid Position ---
    print("\n[Pose Error by Grid Position]...")
    fig = plot_pose_error_heatmap_mocap(
        world4d_fused, err_fused,
        title="Pose Error by Grid Position (with Camera FoV)",
        world4ds=[w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0],
        cam_names=[cam_names[i] for i, w4d in enumerate(final_world4ds)
                   if w4d is not None and len(w4d) > 0]
    )
    if fig:
        post_figures.append(("Pose Error by Grid Position", fig))
        error_heatmap_path = os.path.join(args.output_dir, "pose_error_heatmap.png")
        fig.savefig(error_heatmap_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {error_heatmap_path}")

    # --- Grid and Zoomed Visualizations ---
    print("\n[Generating multi-camera visualizations]...")
    valid_w4ds_for_viz = [w4d for w4d in final_world4ds if w4d is not None and len(w4d) > 0]
    valid_names_for_viz = [cam_names[i] for i, w4d in enumerate(final_world4ds)
                           if w4d is not None and len(w4d) > 0]

    if len(valid_indices) > 0:
        n_grid = args.num_grid_frames
        best_frames = valid_indices[sorted_order[:n_grid]].tolist()
        worst_frames = valid_indices[sorted_order[-n_grid:][::-1]].tolist()

        fig = visualize_frame_comparison_grid_mocap_multi(
            valid_w4ds_for_viz, best_frames, cam_names=valid_names_for_viz,
            title="Best Aligned Frames - Grid View"
        )
        if fig:
            post_figures.append(("Best Frames Grid View", fig))

        fig = visualize_frame_comparison_grid_mocap_multi(
            valid_w4ds_for_viz, worst_frames, cam_names=valid_names_for_viz,
            title="Worst Aligned Frames - Grid View"
        )
        if fig:
            post_figures.append(("Worst Frames Grid View", fig))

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

        # --- Per-View RGB Projection Grids ---
        print("\n[Generating per-view RGB projection grids]...")
        fig = visualize_frame_comparison_grid_rgb_multi(
            world4d_fused, best_frames, cam_names=cam_names,
            title="Best Aligned Frames - RGB Projected Poses",
            video_base_path=args.video_base_path,
        )
        if fig:
            post_figures.append(("Best Frames RGB Multi", fig))

        fig = visualize_frame_comparison_grid_rgb_multi(
            world4d_fused, worst_frames, cam_names=cam_names,
            title="Worst Aligned Frames - RGB Projected Poses",
            video_base_path=args.video_base_path,
        )
        if fig:
            post_figures.append(("Worst Frames RGB Multi", fig))

    # --- Camera-Person Angles ---
    print("\n[Computing camera-person angles]...")
    angle_data = compute_camera_person_angles_multi(world4d_fused)
    fig_angles = plot_camera_person_angles_multi(angle_data, cam_names=cam_names)
    if fig_angles:
        post_figures.append(("Camera-Person Angles", fig_angles))
        angle_plot_path = os.path.join(args.output_dir, "camera_person_angles.png")
        fig_angles.savefig(angle_plot_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {angle_plot_path}")

    # --- Pose Distribution Heatmap (overall) ---
    fig = plot_pose_distribution_heatmap_mocap(world4d_fused, title="Fused Pose Distribution on Grid")
    if fig:
        post_figures.append(("Pose Distribution Heatmap", fig))
        heatmap_path = os.path.join(args.output_dir, "pose_distribution_heatmap.png")
        fig.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {heatmap_path}")

    # --- Per-Person Pose Distribution Grid ---
    fig = plot_per_person_pose_distribution_mocap(world4d_fused,
                                            title="Per-Person Pose Distribution on Grid")
    if fig:
        post_figures.append(("Per-Person Pose Distribution", fig))

    # --- Angle vs Error Scatter Plots ---
    print("\n[Generating angle vs error scatter plots]...")
    fig = plot_angle_vs_error_scatter_multi(
        angle_data, err_fused, error_key='trans_l2_mean',
        title="Camera Angle vs Translation L2 Error"
    )
    post_figures.append(("Angle vs Trans Error Scatter", fig))
    angle_trans_plot_path = os.path.join(args.output_dir, "camera_angle_vs_translation_error.png")
    fig.savefig(angle_trans_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig = plot_angle_vs_error_scatter_multi(
        angle_data, err_fused, error_key='pose_l2_procrustes_mean',
        title="Camera Angle vs Joint L2 Error"
    )
    post_figures.append(("Angle vs Joint Error Scatter", fig))
    angle_joint_plot_path = os.path.join(args.output_dir, "camera_angle_vs_joint_error.png")
    fig.savefig(angle_joint_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # --- FOOT SKATING METRIC ---
    print("\n[Computing Foot Skating Metric]...")
    skating_per_cam = []
    for i in range(N):
        if final_world4ds[i] is not None and len(final_world4ds[i]) > 0:
            sk = compute_foot_skating_metric(final_world4ds[i], fps=args.fps)
            skating_per_cam.append(sk)
            print(f"  Camera {i} ({cam_names[i]}) mean skating: {sk['skating_mean']:.4f}")
        else:
            skating_per_cam.append(None)

    skating_fused = compute_foot_skating_metric(world4d_fused, fps=args.fps)
    print(f"  Fused mean skating: {skating_fused['skating_mean']:.4f}")

    skating_metrics = [sk for sk in skating_per_cam if sk is not None] + [skating_fused]
    skating_labels = [cam_names[i] for i in range(N) if skating_per_cam[i] is not None] + ["Fused"]
    fig = plot_foot_skating_comparison(skating_metrics, skating_labels)
    post_figures.append(("Foot Skating", fig))

    # --- STABILITY METRIC ---
    print("\n[Computing Stability Metric]...")
    stability_per_cam = []
    for i in range(N):
        if final_world4ds[i] is not None and len(final_world4ds[i]) > 0:
            st = compute_stability_metric(final_world4ds[i])
            stability_per_cam.append(st)
            print(f"  Camera {i} ({cam_names[i]}) mean stability: {st['stability_mean']:.4f}m")
        else:
            stability_per_cam.append(None)

    stability_fused = compute_stability_metric(world4d_fused)
    print(f"  Fused mean stability: {stability_fused['stability_mean']:.4f}m")

    stability_metrics = [st for st in stability_per_cam if st is not None] + [stability_fused]
    stability_labels = [cam_names[i] for i in range(N) if stability_per_cam[i] is not None] + ["Fused"]
    fig = plot_stability_unified(stability_metrics, stability_labels)
    post_figures.append(("Unified Stability Analysis", fig))

    # --- FOOTWORK VISUALIZATION ---
    print("\n[Generating Footwork Visualization]...")
    if len(valid_indices) > 0:
        n_grid = args.num_grid_frames
        best_frames_fw = valid_indices[sorted_order[:n_grid]].tolist()
        worst_frames_fw = valid_indices[sorted_order[-n_grid:][::-1]].tolist()

        footwork_figures = visualize_footwork_analysis_mocap_multi(
            [w4d for w4d in final_world4ds if w4d is not None],
            world4d_fused,
            best_frames_fw,
            [st for st in stability_per_cam if st is not None],
            [sk for sk in skating_per_cam if sk is not None],
            stability_fused, skating_fused,
            [cam_names[i] for i in range(N) if final_world4ds[i] is not None],
            output_dir=args.output_dir,
            fps=args.fps,
            title="Footwork Analysis: Best Aligned Pose"
        )
        post_figures.extend(footwork_figures)

        footwork_figures = visualize_footwork_analysis_mocap_multi(
            [w4d for w4d in final_world4ds if w4d is not None],
            world4d_fused,
            worst_frames_fw,
            [st for st in stability_per_cam if st is not None],
            [sk for sk in skating_per_cam if sk is not None],
            stability_fused, skating_fused,
            [cam_names[i] for i in range(N) if final_world4ds[i] is not None],
            output_dir=args.output_dir,
            fps=args.fps,
            title="Footwork Analysis: Worst Aligned Pose"
        )
        post_figures.extend(footwork_figures)

    # --- Generate Videos (optional) ---
    if args.generate_videos:
        import cv2
        from utils.plots_and_pdf_analysis import extract_frame_from_video

        print("\n[Generating Videos]...")
        viz = MocapGridVisualizer()

        all_fused_keys = sorted(world4d_fused.keys())
        n_total = len(all_fused_keys)

        # Determine rendering range using new args
        start_idx = min(args.start_frame, n_total - 1)
        end_idx = min(start_idx + args.num_frames, n_total)
        if args.max_render_frames is not None:
            end_idx = min(start_idx + args.max_render_frames, end_idx)
        render_keys = all_fused_keys[start_idx:end_idx:args.frame_subsample]

        print(f"  Frame range: {start_idx} to {end_idx}, subsample: {args.frame_subsample}")
        print(f"  Total frames to render: {len(render_keys)}")

        # Pre-compute camera rotations/translations (static per camera)
        cam_rotations = []
        cam_translations = []
        for ci in range(N):
            if final_world4ds[ci] is not None:
                first_key = next(iter(final_world4ds[ci]))
                cam_mat = final_world4ds[ci][first_key].get('camera', np.eye(4))
                cam_rotations.append(cam_mat[:3, :3])
                cam_translations.append(cam_mat[:3, 3])
            else:
                cam_rotations.append(None)
                cam_translations.append(None)

        # --- Video 1: Mocap grid only ---
        print("\n  Generating video: fused_poses.mp4")
        frames_dir = os.path.join(args.output_dir, "frames_fused")
        os.makedirs(frames_dir, exist_ok=True)

        for render_idx, frame_idx in enumerate(tqdm(render_keys, desc="  Grid video")):
            fused_frame = world4d_fused[frame_idx]

            camera_joints = [[] for _ in range(N)]
            for person_cam_data in fused_frame.get('camera_data', []):
                for cam_obs in person_cam_data:
                    ci = cam_obs['camera_idx']
                    if ci < N:
                        camera_joints[ci].append(cam_obs['joints_world'])

            fused_joints = fused_frame['joints_world']
            if hasattr(fused_joints, 'numpy'):
                fused_joints = fused_joints.numpy()
            fused_joints_list = [fused_joints[p] for p in range(len(fused_joints))]

            viz.visualize_n_cameras_with_global_pose(
                camera_joints, fused_joints_list, render_idx,
                rotations=cam_rotations, translations=cam_translations,
                camera_labels=cam_names,
                title="Multi-Camera Fused Pose",
                output_dir=frames_dir,
                global_timestamp=fused_frame.get('global_timestamp'),
                global_frame_idx=frame_idx,
            )

        video_path = os.path.join(args.output_dir, "fused_poses.mp4")
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-crf', '18', video_path
        ], check=False)
        print(f"    Saved: {video_path}")

        # --- Video 2: Wide composite (3D grid + N RGB panels) ---
        print("\n  Generating video: composite_with_rgb.mp4")
        frames_dir_composite = os.path.join(args.output_dir, "frames_composite")
        os.makedirs(frames_dir_composite, exist_ok=True)

        COLOR_FUSED = '#00CC00'

        for render_idx, frame_idx in enumerate(tqdm(render_keys, desc="  Composite video")):
            fused_frame = world4d_fused[frame_idx]

            # Collect per-camera joints and build RGB images
            camera_joints = [[] for _ in range(N)]
            cam_obs_by_idx = {ci: [] for ci in range(N)}

            for person_idx, person_cam_data in enumerate(fused_frame.get('camera_data', [])):
                for cam_obs in person_cam_data:
                    ci = cam_obs['camera_idx']
                    if ci < N:
                        camera_joints[ci].append(cam_obs['joints_world'])
                        cam_obs_by_idx[ci].append({**cam_obs, 'person_idx': person_idx})

            fused_joints = fused_frame['joints_world']
            if hasattr(fused_joints, 'numpy'):
                fused_joints = fused_joints.numpy()
            fused_joints_list = [fused_joints[p] for p in range(len(fused_joints))]

            # Build annotated RGB for each camera
            rgb_images = []
            for ci in range(N):
                obs_list = cam_obs_by_idx[ci]
                rgb_img = None
                if obs_list:
                    obs0 = obs_list[0]
                    K = obs0.get('K')
                    og_rgb = obs0.get('og_rgb_frame')
                    og_path = obs0.get('og_video_path')
                    cam_matrix = obs0.get('camera', np.eye(4))

                    if og_rgb is not None and og_path is not None and K is not None:
                        raw = extract_frame_from_video(og_path, og_rgb, args.video_base_path)
                        if raw is not None:
                            rgb_img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

                            # Project camera's own joints
                            cam_j_list = [o['joints_world'] for o in obs_list]
                            if cam_j_list:
                                cam_color = MULTI_CAM_COLORS[ci % len(MULTI_CAM_COLORS)]
                                stacked = np.stack(cam_j_list)
                                rgb_img = viz.project_pose_into_rgb(
                                    rgb_img, stacked,
                                    cam_matrix[:3, :3], cam_matrix[:3, 3], K,
                                    joint_colors=[cam_color] * len(cam_j_list),
                                    alpha=0.5,
                                )

                            # Project fused joints
                            fused_for_proj = []
                            for o in obs_list:
                                p_idx = o['person_idx']
                                if p_idx < len(fused_joints):
                                    fused_for_proj.append(fused_joints[p_idx])
                            if fused_for_proj:
                                fused_stacked = np.stack(fused_for_proj)
                                rgb_img = viz.project_pose_into_rgb(
                                    rgb_img, fused_stacked,
                                    cam_matrix[:3, :3], cam_matrix[:3, 3], K,
                                    joint_colors=[COLOR_FUSED] * len(fused_for_proj),
                                    alpha=0.5,
                                )

                rgb_images.append(rgb_img)

            viz.visualize_n_cameras_composite_frame(
                camera_joints, fused_joints_list, render_idx,
                rotations=cam_rotations, translations=cam_translations,
                camera_labels=cam_names,
                rgb_images=rgb_images,
                title="Multi-Camera Fused Pose",
                output_dir=frames_dir_composite,
                global_timestamp=fused_frame.get('global_timestamp'),
                global_frame_idx=frame_idx,
            )

        video_path_composite = os.path.join(args.output_dir, "composite_with_rgb.mp4")
        subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir_composite, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-crf', '18', video_path_composite
        ], check=False)
        print(f"    Saved: {video_path_composite}")

    # --- Summary Statistics ---
    print("\n[Computing summary statistics]...")
    mean_trans_l2 = np.nanmean(err_fused['trans_l2_mean'])
    mean_pose_l2 = np.nanmean(err_fused['pose_l2_procrustes_mean'])
    mean_mpjpe = np.nanmean(err_fused['mpjpe_mean'])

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

    # Build saved outputs (npz)
    saved_outputs = {
        'mean_pose_translation_l2_error': np.float32(mean_trans_l2),
        'mean_joint_l2_error': np.float32(mean_pose_l2),
        'mean_mpjpe': np.float32(mean_mpjpe),
        'num_cameras': len(args.world4d_paths),
        'num_clusters': len(clusters),
        'clusters': np.array(str(clusters)),
    }

    if len(num_cameras_all) > 0:
        saved_outputs['num_cameras_per_pose'] = np.array(num_cameras_all)

    if angle_data and 'mean_angle_per_frame' in angle_data:
        angles_array = np.array(angle_data['mean_angle_per_frame'])
        saved_outputs['angle_between_cameras_and_person'] = angles_array

    if len(pj_error_matrix) > 0:
        for joint_idx, joint_name in enumerate(JOINT_NAMES):
            if joint_idx < pj_error_matrix.shape[1]:
                saved_outputs[f'{joint_name}_l2_error'] = pj_error_matrix[:, joint_idx]

    output_stats_path = os.path.join(args.output_dir, "calibration_statistics.npz")
    np.savez(output_stats_path, **saved_outputs)
    print(f"  Saved statistics to: {output_stats_path}")

    # --- error_metrics.json ---
    import json

    print("\n[Generating error_metrics.json]...")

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

    # Helper to convert numpy arrays to JSON-serializable lists
    def _to_list(arr):
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=float)
        return [None if np.isnan(v) else round(float(v), 6) for v in arr]

    # Pairwise errors (from err_pairwise if available)
    pairwise_json = {}
    if 'err_pairwise' in dir() and err_pairwise is not None:
        for pair_key in err_pairwise.get('pair_labels', []):
            pk_str = str(pair_key)
            pairwise_json[pk_str] = {
                'trans_l2': _to_list(err_pairwise['trans_l2_per_pair'].get(pair_key)),
                'pose_l2': _to_list(err_pairwise['pose_l2_procrustes_per_pair'].get(pair_key)),
            }

    # Camera-vs-fused errors (from error_dict)
    error_dict_json = {
        'frame_indices': error_dict['frame_indices'].tolist(),
        'timestamps': _to_list(error_dict['timestamps']),
        'mean_fused_pose_error': {
            m: _to_list(error_dict['mean_fused_pose_error'][m])
            for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
        },
    }
    for key in error_dict:
        if key.endswith('_fused_pose'):
            error_dict_json[key] = {
                m: _to_list(error_dict[key][m])
                for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
            }

    # Summary means
    mean_fused = error_dict['mean_fused_pose_error']
    summary_camera_vs_fused = {
        m: round(float(np.nanmean(mean_fused[m])), 6)
        for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
    }
    summary_pairwise = {
        'trans_l2': round(float(mean_trans_l2), 6),
        'pose_l2': round(float(mean_pose_l2), 6),  # this is pa_mpjpe from pairwise
        'mpjpe': round(float(mean_mpjpe), 6),
        'pa_mpjpe': round(float(mean_pose_l2), 6),
    }

    # Per-camera vs fused means
    per_camera_vs_fused_mean = {}
    for key in error_dict:
        if key.endswith('_fused_pose'):
            cam_label = key.replace('_fused_pose', '')
            per_camera_vs_fused_mean[cam_label] = {
                m: round(float(np.nanmean(error_dict[key][m])), 6)
                for m in ['pose_l2', 'trans_l2', 'mpjpe', 'pa_mpjpe']
            }

    error_metrics = {
        'cameras': cameras_info,
        'error_dict': error_dict_json,
        'pairwise_errors': pairwise_json,
        'summary': {
            'pairwise_mean': summary_pairwise,
            'camera_vs_fused_mean': summary_camera_vs_fused,
            'per_camera_vs_fused_mean': per_camera_vs_fused_mean,
        },
    }

    json_path = os.path.join(args.output_dir, "error_metrics.json")
    with open(json_path, 'w') as f:
        json.dump(error_metrics, f, indent=2)
    print(f"  Saved: {json_path}")

    # --- Print Summary Table ---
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
    if angle_data and 'mean_angle_per_frame' in angle_data:
        angles_array = np.array(angle_data['mean_angle_per_frame'])
        if len(angles_array) > 0:
            print(f"    Mean camera-person angle: {np.mean(angles_array):.1f}° (n={len(angles_array)})")
    if num_cameras_all:
        nc_arr = np.array(num_cameras_all)
        print(f"    Poses with 1 camera: {np.sum(nc_arr == 1)} ({np.mean(nc_arr == 1)*100:.1f}%)")
        for n_cam in range(2, N + 1):
            count = np.sum(nc_arr == n_cam)
            if count > 0:
                print(f"    Poses with {n_cam} cameras: {count} ({count/len(nc_arr)*100:.1f}%)")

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
    if args.generate_videos:
        print(f"  Videos:")
        print(f"    - fused_poses.mp4")
        print(f"    - composite_with_rgb.mp4")
    print(f"  Plots:")
    if 'angle_plot_path' in dir():
        print(f"    - {os.path.basename(angle_plot_path)}")
    if 'heatmap_path' in dir():
        print(f"    - {os.path.basename(heatmap_path)}")
    if 'error_heatmap_path' in dir():
        print(f"    - {os.path.basename(error_heatmap_path)}")
    print(f"  Statistics: {os.path.basename(output_stats_path)}")
    print(f"  Error metrics: error_metrics.json")
    print(f"  Fused world4d: {os.path.basename(fused_path)}")
    if combined_figures:
        print(f"  PDF: {pdf_filename}")

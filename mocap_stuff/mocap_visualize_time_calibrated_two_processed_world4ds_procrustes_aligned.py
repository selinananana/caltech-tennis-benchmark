import argparse
import joblib
import numpy as np
import sys
import os
import gc
from tqdm import tqdm
import matplotlib.pyplot as plt
import pdb
import subprocess

from mocap_stuff.mocap_grid_visualizer import MocapGridVisualizer
from utils.world4d_utils import (
    match_pid_ids,
    extract_matched_joints_by_pid_single,
    combine_world4ds_with_time_offset,
    compute_frame_errors,
    compute_all_frame_errors,
    spatial_fusion_mle,
    optimize_chunk_offset,
    get_best_worst_frames,
    compute_camera_person_angles,
    compute_fused_errors,
    identify_pose_drift,
    get_drift_segments,
)
from utils.plots_and_pdf_analysis import (
    plot_camera_person_angles,
    plot_angle_vs_error_scatter,
    plot_error_comparison,
    plot_error_comparison_per_pid,
    plot_stacked_errors,
    plot_optimal_offsets_vs_chunk,
    plot_chunk_optimization_grid,
    visualize_frame_comparison_grid_zoomed,
    visualize_frame_comparison_grid_rgb,
    visualize_frame_fused_pose_comparison_grid_rgb,
    plot_per_joint_histograms_overlaid,
    plot_pose_l2_vs_time,
    plot_pose_l2_vs_time_with_drift,
    create_text_figure,
    analyze_joint_error_correlations,
    generate_summary_pdf_vector,
    plot_depth_vs_frame,
    plot_per_pid_l2_errors,
    plot_pose_drift_speed,
)
from mocap_stuff.mocap_plots import (
    visualize_frame_comparison_grid_mocap,
    plot_pose_distribution_heatmap_mocap,
    plot_pose_error_heatmap_mocap,
)

"""

for testing:
python mocap_visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py \
    --world4d_path_1 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_45_000_court1_X_8_16_50_36_513/world_fuse.pkl \
    --world4d_path_2 /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/mocap_results/02_13_2026_17_00_mocap/02_13_2026_16_46_38_000_court1_X_2_16_50_42_008/world_fuse.pkl \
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

"""

JOINT_NAMES = [
    'nose', 'neck', 'right_shoulder', 'right_elbow', 'right_wrist', 'left_shoulder',
    'left_elbow', 'left_wrist', 'pelvis', 'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle', 'right_eye', 'left_eye', 'right_ear',
    'left_ear', 'left_big_toe', 'left_pinky', 'left_heel', 'right_big_toe', 'right_pinky',
    "right_heel"
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world4d_path_1", type=str, required=True)
    parser.add_argument("--world4d_path_2", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="temp_frames/time_calibration")
    parser.add_argument("--start_offset", type=float, default=-200)
    parser.add_argument("--end_offset", type=float, default=200)
    parser.add_argument("--offset_step", type=float, default=20)
    parser.add_argument("--chunk_size", type=int, default=1000) 
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--max_num_frames", type=int, default=None,
                        help="Maximum number of frames to process (crops world4d data). If None, process all frames.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument("--generate_videos", action="store_true",
                        help="Generate visualization videos. Disabled by default as it takes a long time.")
    parser.add_argument("--start_frame", type=int, default=0,
                        help="Frame index (into sorted fused keys) to start video rendering from. Default: 0")
    parser.add_argument("--num_frames", type=int, default=500,
                        help="Number of frames to render for videos. Default: 500")
    parser.add_argument("--frame_subsample", type=int, default=1,
                        help="Render every Nth frame (1=all, 2=every other, etc). Default: 1")
    parser.add_argument("--video_base_path", type=str,
                        default="/Volumes/ilona_seagate/tennis_dataset/mocap_videos",
                        help="Base path where original videos are stored (for RGB frame extraction).")
    parser.add_argument("--num_optimization_chunks", type=int, default=None,
                        help="Number of evenly-spaced chunk_size segments to run temporal "
                             "offset optimization on. Non-optimized chunks use the median "
                             "offset. If None, optimize all chunks.")
    parser.add_argument("--pid_match_distance", type=float, default=2.0,
                        help="Max translation distance (meters) to consider two detections "
                             "as the same person across cameras. Default: 2.0")

    args = parser.parse_args()

    output_folder_name = os.path.basename(os.path.normpath(args.output_dir))
    cam1_name = os.path.basename(os.path.dirname(args.world4d_path_1))
    cam2_name = os.path.basename(os.path.dirname(args.world4d_path_2))

    w1_aligned_path = os.path.join(args.output_dir, "w1_aligned.pkl")
    w2_aligned_path = os.path.join(args.output_dir, "w2_aligned.pkl")
    
    # load old analysis to avoid redundant calculations
    if os.path.exists(w1_aligned_path) and os.path.exists(w2_aligned_path) and not args.force:
        w1_aligned = joblib.load(w1_aligned_path)
        w2_aligned = joblib.load(w2_aligned_path)

    else:
        print(f"Loading data...")
        print(f"  Camera 1: {cam1_name}")
        print(f"  Camera 2: {cam2_name}")
        w4d1 = joblib.load(args.world4d_path_1)
        w4d2 = joblib.load(args.world4d_path_2)

        # --- make sure videos overlap temporally and crop ---
        print("\n[Preprocessing] Cropping to common time range...")
        times1 = [d['global_timestamp'] for d in w4d1.values()]
        times2 = [d['global_timestamp'] for d in w4d2.values()]
        
        if times1 and times2:
            start_common = max(min(times1), min(times2))
            end_common = min(max(times1), max(times2))
            
            print(f"  Common Time Range: {start_common:.2f} to {end_common:.2f}")
            
            # Check for valid overlap
            if start_common >= end_common:
                print(f"  ERROR: No valid time overlap (start >= end). Skipping.")
                os.makedirs(args.output_dir, exist_ok=True)
                report_path = os.path.join(args.output_dir, "calibration_aborted.txt")
                with open(report_path, 'w') as f:
                    f.write("Temporal Calibration Aborted\n")
                    f.write("="*50 + "\n\n")
                    f.write(f"Camera 1: {cam1_name}\n")
                    f.write(f"Camera 2: {cam2_name}\n\n")
                    f.write(f"Reason: No valid time overlap between videos.\n")
                    f.write(f"  Video 1 time range: {min(times1):.2f} to {max(times1):.2f}\n")
                    f.write(f"  Video 2 time range: {min(times2):.2f} to {max(times2):.2f}\n")
                print(f"Report saved to: {report_path}")
                sys.exit(0)
            
            w4d1 = {k: v for k, v in w4d1.items() if start_common <= v['global_timestamp'] <= end_common}
            w4d2 = {k: v for k, v in w4d2.items() if start_common <= v['global_timestamp'] <= end_common}
            
            print(f"  w4d1 reduced to {len(w4d1)} frames")
            print(f"  w4d2 reduced to {len(w4d2)} frames")
            
            if len(w4d1) == 0 or len(w4d2) == 0:
                print(f"  ERROR: No frames remaining after cropping. Skipping.")
                os.makedirs(args.output_dir, exist_ok=True)
                report_path = os.path.join(args.output_dir, "calibration_aborted.txt")
                with open(report_path, 'w') as f:
                    f.write("Temporal Calibration Aborted\n")
                    f.write("="*50 + "\n\n")
                    f.write(f"Camera 1: {cam1_name}\n")
                    f.write(f"Camera 2: {cam2_name}\n\n")
                    f.write(f"Reason: No frames remaining after cropping.\n")
                print(f"Report saved to: {report_path}")
                sys.exit(0)
        else:
            print("  Warning: One or both dictionaries are empty or have no timestamps.")
            print("Exiting.")
            sys.exit(1)

        # --- Crop to max_num_frames if specified (this is for debugging) ---
        if args.max_num_frames is not None:
            keys1 = sorted(w4d1.keys())
            keys2 = sorted(w4d2.keys())
            keep1 = keys1[:args.max_num_frames]
            keep2 = keys2[:args.max_num_frames]
            w4d1 = {k: w4d1[k] for k in keep1}
            w4d2 = {k: w4d2[k] for k in keep2}
            print(f"\n[Preprocessing] Cropping to --max_num_frames={args.max_num_frames}:")
            print(f"  w4d1: {len(keys1)} -> {len(w4d1)} frames")
            print(f"  w4d2: {len(keys2)} -> {len(w4d2)} frames")

        # --- Match PID IDs across cameras ---
        # This ensures the same person has the same PID in both world4d dicts
        # Returns (None, None) if no matching people found
        print("\n[Preprocessing] Matching PID IDs across cameras...")
        w4d1, w4d2 = match_pid_ids(w4d1, w4d2, max_distance=args.pid_match_distance, num_sample_frames=30, verbose=True)

        if w4d1 is None or w4d2 is None:
            print("\n" + "="*60)
            print("CALIBRATION ABORTED: No matching people found across cameras.")
            print("="*60)

            os.makedirs(args.output_dir, exist_ok=True)
            report_path = os.path.join(args.output_dir, "calibration_aborted.txt")
            with open(report_path, 'w') as f:
                f.write("Temporal Calibration Aborted\n")
                f.write("="*50 + "\n\n")
                f.write(f"Camera 1: {cam1_name}\n")
                f.write(f"Camera 2: {cam2_name}\n\n")
                f.write(f"Reason: No matching people found across cameras.\n")
                f.write(f"The people detected in each camera view do not appear to be the same.\n")
                f.write(f"Root distance threshold: {args.pid_match_distance}m\n")
            print(f"Report saved to: {report_path}")
            sys.exit(0)

        os.makedirs(args.output_dir, exist_ok=True)

        # Collect figures for PDF
        all_figures = []

        # --- Text Page 1 ---
        fig = create_text_figure(
            "Pose Alignment Results",
            f"Camera 1: {cam1_name}\n"
            f"Camera 2: {cam2_name}\n\n"
        )
        all_figures.append(("Title Page", fig))

        fig = create_text_figure(
            "Before Temporal Calibration",
            f"(Global Offset = 0ms)"
        )
        all_figures.append(("Title Page", fig))

        # --- PHASE 1: BEFORE (OFFSET 0) ---
        print("\n[Phase 1] Baseline (Offset 0)...")
        w1_0, w2_0, _ = combine_world4ds_with_time_offset(w4d1, w4d2, 0)
        err_0 = compute_all_frame_errors(w1_0, w2_0)

        # Joint correlation analysis - before
        print("\n[Analyzing Joint Error Correlations - Before Alignment]...")
        corr_figs_before = analyze_joint_error_correlations(
            err_0['per_joint_l2_procrustes'], 
            title_prefix="Before: "
        )
        all_figures.extend(corr_figs_before)
        
        fig = plot_pose_l2_vs_time(err_0['timestamp'], err_0['pose_l2_mean'], err_0['has_match'],
                                "Pose L2 Error (Before)")
        all_figures.append(("Pose L2 Error (centered)", fig))

        fig = plot_pose_l2_vs_time(err_0['timestamp'], err_0['pose_l2_procrustes_mean'], err_0['has_match'],
                                "Procrustes Pose L2 (Before)")
        all_figures.append(("Procrustes Pose L2 Error", fig))

        # Translation L2 error (Before)
        fig = plot_pose_l2_vs_time(err_0['timestamp'], err_0['trans_l2_mean'], err_0['has_match'],
                                "Translation L2 Error (Before)", ylabel='Translation L2 (m)')
        all_figures.append(("Translation L2 Error (Before)", fig))

        # Per-PID L2 error plot
        fig = plot_per_pid_l2_errors(err_0, title="Per-PID Pose L2 Error (Before)")
        if fig:
            all_figures.append(("Per-PID Pose L2 Error (Before)", fig))

        fig = plot_per_joint_histograms_overlaid(err_0['per_joint_l2'], err_0['per_joint_l2_procrustes'],
                                                "Per-Joint Error (Before)", use_log=True)
        if fig:
            all_figures.append(("Per-Joint Histograms (Log)", fig))

        # Depth vs frame plot
        fig = plot_depth_vs_frame(w1_0, w2_0, cam1_name=cam1_name, cam2_name=cam2_name,
                                  title="Depth from Camera vs Frame (Before)")
        all_figures.append(("Depth vs Frame (Before)", fig))

        # Get best and worst frames based on error
        best_frames_0, worst_frames_0 = get_best_worst_frames(err_0, n_best=3, n_worst=3)
        print(f"  Best frames (lowest error): {best_frames_0}")
        print(f"  Worst frames (highest error): {worst_frames_0}")

        # Best aligned poses - Court view
        if best_frames_0:
            fig = visualize_frame_comparison_grid_mocap(w1_0, w2_0, best_frames_0,
                                                        cam1_name=cam1_name, cam2_name=cam2_name)
            if fig:
                all_figures.append(("Best Aligned Poses, Grid View (Before)", fig))

        # Best aligned poses - Zoomed view
        if best_frames_0:
            fig = visualize_frame_comparison_grid_zoomed(w1_0, w2_0, best_frames_0,
                                                        cam1_name=cam1_name, cam2_name=cam2_name,
                                                        title="Best Aligned Poses, Zoomed View (Before Calibration)")
            if fig:
                all_figures.append(("Best Aligned Poses, Zoomed View (Before)", fig))

        # Worst aligned poses - Court view
        if worst_frames_0:
            fig = visualize_frame_comparison_grid_mocap(w1_0, w2_0, worst_frames_0,
                                                        cam1_name=cam1_name, cam2_name=cam2_name,
                                                        title="Worst Aligned Poses, Grid View (Before Calibration)")
            if fig:
                all_figures.append(("Worst Aligned Poses, Grid View (Before)", fig))

        # Worst aligned poses - Zoomed view
        if worst_frames_0:
            fig = visualize_frame_comparison_grid_zoomed(w1_0, w2_0, worst_frames_0,
                                                        cam1_name=cam1_name, cam2_name=cam2_name)
            if fig:
                all_figures.append(("Worst Aligned Poses, Zoomed View (Before)", fig))

        # Clear baseline aligned data to free memory (err_0 still needed for comparison plots later)
        del w1_0, w2_0
        gc.collect()

        # --- Text Page 2 ---
        fig = create_text_figure(
            "Coarse Temporal Optimization", 
            f"Finding optimal temporal offset for {args.chunk_size}-frame chunks.\n\n"
            f"Search range: {args.start_offset}ms to {args.end_offset}ms\n"
            f"Step size: {args.offset_step}ms\n\n"
            f"Optimization target: Procrustes-aligned pose L2 error"
        )
        all_figures.append(("Coarse Optimization", fig))

        # --- PHASE 2: COARSE OPTIMIZATION ---
        print("\n[Phase 2] Coarse Optimization...")
        coarse_offsets = np.arange(args.start_offset, args.end_offset + args.offset_step, args.offset_step)

        max_key = max(w4d1.keys()) if w4d1 else 0
        all_chunk_starts = list(range(0, max_key, args.chunk_size))

        # Filter to chunks with valid data if subset is requested
        if args.num_optimization_chunks is not None:
            valid_chunk_starts = []
            for c_start in all_chunk_starts:
                c_end = c_start + args.chunk_size
                valid_keys = [k for k in range(c_start, c_end) if k in w4d1]
                if valid_keys:
                    valid_chunk_starts.append(c_start)

            if args.num_optimization_chunks < len(valid_chunk_starts):
                # Select evenly-spaced subset from valid chunks
                n = args.num_optimization_chunks
                indices = np.linspace(0, len(valid_chunk_starts) - 1, n, dtype=int)
                chunk_starts = [valid_chunk_starts[i] for i in indices]
                print(f"  Subsampled {n} chunks from {len(valid_chunk_starts)} valid chunks "
                      f"(out of {len(all_chunk_starts)} total)")
            else:
                chunk_starts = valid_chunk_starts
                print(f"  Using all {len(valid_chunk_starts)} valid chunks "
                      f"(out of {len(all_chunk_starts)} total)")
        else:
            chunk_starts = all_chunk_starts

        print(f"  Chunks: {len(chunk_starts)} (frames: {chunk_starts[:5]}...)")
        print(f"  Testing {len(coarse_offsets)} offsets: {coarse_offsets[0]}ms to {coarse_offsets[-1]}ms")

        coarse_best = []
        coarse_opt_data = []
        
        for c_start in tqdm(chunk_starts, desc="Coarse optimization"):
            c_end = c_start + args.chunk_size
            valid_keys = [k for k in range(c_start, c_end) if k in w4d1]
            
            if not valid_keys:
                coarse_best.append(None)
                continue
            
            best_off, stats_list = optimize_chunk_offset(w4d1, w4d2, c_start, c_end, coarse_offsets, valid_keys)
            coarse_best.append(best_off)
            
            coarse_opt_data.append({
                'start_frame': c_start,
                'offsets': coarse_offsets,
                'stats': stats_list,
                'best_offset': best_off
            })

        coarse_grid_figs = plot_chunk_optimization_grid(coarse_opt_data, " (Coarse)")
        all_figures.extend(coarse_grid_figs)

        fig = plot_optimal_offsets_vs_chunk(chunk_starts, coarse_best, " (Coarse)", step_size=args.offset_step)
        if fig:
            all_figures.append(("Coarse Optimal Offsets", fig))

        # Clear coarse optimization data to free memory
        del coarse_opt_data
        gc.collect()

        # --- Text Page 3 ---
        fine_range = args.offset_step
        fine_step = args.offset_step / 8
        fig = create_text_figure(
            "Fine Temporal Optimization", 
            f"Refining optimal offset around coarse result.\n\n"
            f"Search range: best_coarse ± {fine_range}ms\n"
            f"Step size: {fine_step}ms\n\n"
            f"Optimization target: Procrustes-aligned pose L2 error"
        )
        all_figures.append(("Fine Optimization", fig))

        # --- PHASE 3: FINE OPTIMIZATION ---
        print("\n[Phase 3] Fine Optimization...")
        
        fine_best = []
        fine_opt_data = []
        
        for i, c_start in enumerate(tqdm(chunk_starts, desc="Fine optimization")):
            c_end = c_start + args.chunk_size
            valid_keys = [k for k in range(c_start, c_end) if k in w4d1]
            
            if not valid_keys or coarse_best[i] is None:
                fine_best.append(coarse_best[i] if i < len(coarse_best) else None)
                continue
            
            coarse_offset = coarse_best[i]
            fine_offsets = np.arange(coarse_offset - fine_range, 
                                    coarse_offset + fine_range + fine_step, 
                                    fine_step)
            
            best_off, stats_list = optimize_chunk_offset(w4d1, w4d2, c_start, c_end, fine_offsets, valid_keys)
            fine_best.append(best_off)
            
            fine_opt_data.append({
                'start_frame': c_start,
                'offsets': fine_offsets,
                'stats': stats_list,
                'best_offset': best_off
            })

        fine_grid_figs = plot_chunk_optimization_grid(fine_opt_data, " (Fine)")
        all_figures.extend(fine_grid_figs)

        fig = plot_optimal_offsets_vs_chunk(chunk_starts, fine_best, " (Fine)", step_size=fine_step)
        if fig:
            all_figures.append(("Fine Optimal Offsets", fig))

        # Clear fine optimization data to free memory
        del fine_opt_data
        gc.collect()

        # --- PHASE 4: STITCH FINAL RESULT ---
        print("\n[Phase 4] Stitching Final Result...")

        # Build offset mapping for all chunks
        # If subset was used, non-calibrated chunks get the median offset
        calibrated_offsets = {c_start: fine_best[i] for i, c_start in enumerate(chunk_starts)
                              if fine_best[i] is not None}
        valid_offsets = [v for v in calibrated_offsets.values()]
        median_offset = float(np.median(valid_offsets)) if valid_offsets else 0.0

        if args.num_optimization_chunks is not None and len(chunk_starts) < len(all_chunk_starts):
            print(f"  Using median offset ({median_offset:.1f}ms) for "
                  f"{len(all_chunk_starts) - len(chunk_starts)} non-calibrated chunks")
            stitch_chunk_starts = all_chunk_starts
        else:
            stitch_chunk_starts = chunk_starts

        final_times, final_tl2, final_pl2, final_match = [], [], [], []
        final_pj_l2, final_pj_proc = [], []
        final_w1, final_w2 = {}, {}
        global_idx = 0

        for c_start in stitch_chunk_starts:
            # Use calibrated offset if available, otherwise median
            off = calibrated_offsets.get(c_start, median_offset)

            if off is None:
                continue

            c_end = c_start + args.chunk_size
            valid_keys = [k for k in range(c_start, c_end) if k in w4d1]
            if not valid_keys: 
                continue
            
            t_start = w4d1[valid_keys[0]]['global_timestamp']
            t_end = w4d1[valid_keys[-1]]['global_timestamp'] + 1.0

            w1_aligned, w2_aligned, _ = combine_world4ds_with_time_offset(w4d1, w4d2, off)
            
            for k in sorted(w1_aligned.keys()):
                frame1 = w1_aligned[k]
                t = frame1['global_timestamp']
                
                if t_start <= t <= t_end:
                    final_w1[global_idx] = frame1
                    
                    if k in w2_aligned:
                        frame2 = w2_aligned[k]
                        final_w2[global_idx] = frame2

                        m = extract_matched_joints_by_pid_single(frame1, frame2)
                        final_times.append(t)
                        if m:
                            e = compute_frame_errors(*m)
                            final_tl2.append(e['trans_l2'])
                            final_pl2.append(e['pose_l2_procrustes'])
                            final_pj_l2.append(e['per_joint_l2'])
                            final_pj_proc.append(e['per_joint_l2_procrustes'])
                            final_match.append(True)
                        else:
                            final_tl2.append(np.nan)
                            final_pl2.append(np.nan)
                            final_pj_l2.append(None)
                            final_pj_proc.append(None)
                            final_match.append(False)
                    else:
                        final_times.append(t)
                        final_tl2.append(np.nan)
                        final_pl2.append(np.nan)
                        final_pj_l2.append(None)
                        final_pj_proc.append(None)
                        final_match.append(False)

                    global_idx += 1

        final_times = np.array(final_times)
        final_tl2 = np.array(final_tl2)
        final_pl2 = np.array(final_pl2)
        final_match = np.array(final_match)

        # --- Text Page 4 ---
        fig = create_text_figure(
            "Results After Temporal Calibration", 
            f"Pose agreement after coarse-to-fine temporal optimization.\n\n"
            f"Total frames processed: {len(final_times)}\n"
            f"Frames with valid matches: {np.sum(final_match)}"
        )
        all_figures.append(("Results Summary", fig))

        fig = plot_stacked_errors(final_times, final_tl2, final_pl2, final_match,
                                "Errors After Temporal Alignment")
        all_figures.append(("Stacked Errors (After)", fig))

        # Pose L2 error (After)
        fig = plot_pose_l2_vs_time(final_times, final_pl2, final_match,
                                "Pose L2 Error (After)")
        all_figures.append(("Pose L2 Error (After)", fig))

        # Translation L2 error (After)
        fig = plot_pose_l2_vs_time(final_times, final_tl2, final_match,
                                "Translation L2 Error (After)", ylabel='Translation L2 (m)')
        all_figures.append(("Translation L2 Error (After)", fig))

        # Joint correlation analysis - after
        print("\n[Analyzing Joint Error Correlations - After Alignment]...")
        corr_figs_after = analyze_joint_error_correlations(
            final_pj_proc, 
            title_prefix="After: "
        )
        all_figures.extend(corr_figs_after)
        
        fig = plot_per_joint_histograms_overlaid(final_pj_l2, final_pj_proc,
                                                "Per-Joint Error (After)", use_log=True)
        if fig:
            all_figures.append(("Per-Joint Histograms After (Log)", fig))
        
        # Compute per-PID errors for the "after" data
        err_after = compute_all_frame_errors(final_w1, final_w2)

        fig = plot_error_comparison_per_pid(err_0, err_after, 'trans_l2',
                                            "Translation Error: Before vs After", "Translation L2 (m)")
        all_figures.append(("Translation Error Comparison", fig))

        fig = plot_error_comparison_per_pid(err_0, err_after, 'pose_l2_procrustes',
                                            "Pose Error: Before vs After", "Procrustes Pose L2 (m)")
        all_figures.append(("Pose Error Comparison", fig))

        # Clear baseline error data - no longer needed
        del err_0, err_after
        gc.collect()

        # Depth vs frame plot (after alignment)
        if final_w1 and final_w2:
            fig = plot_depth_vs_frame(final_w1, final_w2, cam1_name=cam1_name, cam2_name=cam2_name,
                                      title="Depth from Camera vs Frame (After)")
            all_figures.append(("Depth vs Frame (After)", fig))

        # Get best and worst frames based on error (after alignment)
        if final_w1 and final_w2:
            # Build error dict for final aligned data
            err_final = compute_all_frame_errors(final_w1, final_w2)

            # Per-PID L2 error plot (after alignment)
            fig = plot_per_pid_l2_errors(err_final, title="Per-PID Pose L2 Error (After)")
            if fig:
                all_figures.append(("Per-PID Pose L2 Error (After)", fig))

            # Build drift flags arrays for the error plots
            # Need to match frame indices in err_final to drift flags in final_w1/final_w2
            def build_drift_flags_from_err(err_dict, w1, w2):
                """Build drift flags array matching error dict's frame indices."""
                drift_flags = []
                for frame_idx in err_dict['frame_idx']:
                    # Check if either camera has drift at this frame
                    has_drift = 0
                    if frame_idx in w1:
                        pose_drift_1 = w1[frame_idx].get('pose_drift', [])
                        if any(d == 1 for d in pose_drift_1):
                            has_drift = 1
                    if frame_idx in w2:
                        pose_drift_2 = w2[frame_idx].get('pose_drift', [])
                        if any(d == 1 for d in pose_drift_2):
                            has_drift = 1
                    drift_flags.append(has_drift)
                return np.array(drift_flags)

            drift_flags_final = build_drift_flags_from_err(err_final, final_w1, final_w2)

            # Drift-colored L2 error plot (only if we have pre-calibration data)
            if 'err_0' in dir() and 'w1_0' in dir() and 'w2_0' in dir():
                drift_flags_before = build_drift_flags_from_err(err_0, w1_0, w2_0)
                fig = plot_pose_l2_vs_time_with_drift(
                    times_calib=err_final['timestamp'],
                    pose_l2_calib=err_final['pose_l2_procrustes_mean'],
                    has_match_calib=err_final['has_match'],
                    drift_flags_calib=drift_flags_final,
                    times_uncalib=err_0['timestamp'],
                    pose_l2_uncalib=err_0['pose_l2_procrustes_mean'],
                    has_match_uncalib=err_0['has_match'],
                    drift_flags_uncalib=drift_flags_before,
                    title="Pose L2 Error vs Time (Color-coded by Drift)"
                )
                all_figures.append(("Pose L2 with Drift Colors", fig))

            best_frames_final, worst_frames_final = get_best_worst_frames(err_final, n_best=3, n_worst=3)
            print(f"  Best frames after alignment (lowest error): {best_frames_final}")
            print(f"  Worst frames after alignment (highest error): {worst_frames_final}")

            # Best aligned poses - Court view
            if best_frames_final:
                fig = visualize_frame_comparison_grid_mocap(final_w1, final_w2, best_frames_final,
                                                            cam1_name=cam1_name, cam2_name=cam2_name)
                if fig:
                    all_figures.append(("Best Aligned Poses, Grid View (After)", fig))

            # Best aligned poses - Zoomed view
            if best_frames_final:
                fig = visualize_frame_comparison_grid_zoomed(final_w1, final_w2, best_frames_final,
                                                            cam1_name=cam1_name, cam2_name=cam2_name,
                                                            title="Best Aligned Poses, Zoomed View (After Calibration)")
                if fig:
                    all_figures.append(("Best Aligned Poses, Zoomed View (After)", fig))

            # Worst aligned poses - Court view
            if worst_frames_final:
                fig = visualize_frame_comparison_grid_mocap(final_w1, final_w2, worst_frames_final,
                                                            cam1_name=cam1_name, cam2_name=cam2_name,
                                                            title="Worst Aligned Poses, Grid View (After Calibration)")
                if fig:
                    all_figures.append(("Worst Aligned Poses, Grid View (After)", fig))

            # Worst aligned poses - Zoomed view
            if worst_frames_final:
                fig = visualize_frame_comparison_grid_zoomed(final_w1, final_w2, worst_frames_final,
                                                            cam1_name=cam1_name, cam2_name=cam2_name)
                if fig:
                    all_figures.append(("Worst Aligned Poses, Zoomed View (After)", fig))

        # --- SAVE RESULTS ---
        print("\n[Saving Results]...")
        
        results = {
            'chunk_starts': chunk_starts,
            'all_chunk_starts': all_chunk_starts,
            'coarse_offsets': coarse_best,
            'fine_offsets': fine_best,
            'median_offset': median_offset,
            'num_optimization_chunks': args.num_optimization_chunks,
            'chunk_size': args.chunk_size,
            'coarse_search_params': {
                'start_offset': args.start_offset,
                'end_offset': args.end_offset,
                'offset_step': args.offset_step,
            },
            'fine_search_params': {
                'range': fine_range,
                'step': fine_step,
            },
            'cam1_name': cam1_name,
            'cam2_name': cam2_name,
        }
        
        results_path = os.path.join(args.output_dir, "calibration_results.pkl")
        joblib.dump(results, results_path)
        print(f"  Results saved to: {results_path}")

        # Save aligned world4d dictionaries
        joblib.dump(final_w1, w1_aligned_path)
        joblib.dump(final_w2, w2_aligned_path)
        print(f"  Aligned world4d 1 saved to: {w1_aligned_path}")
        print(f"  Aligned world4d 2 saved to: {w2_aligned_path}")

        # Note: PDF generation moved to end of script to include post-processing figures

        # Print summary
        print("\n" + "="*60)
        print("CALIBRATION COMPLETE")
        print("="*60)

        valid_coarse = [x for x in coarse_best if x is not None]
        valid_fine = [x for x in fine_best if x is not None]

        if valid_coarse:
            print(f"  Coarse offsets: mean={np.mean(valid_coarse):.1f}ms, std={np.std(valid_coarse):.1f}ms")
        if valid_fine:
            print(f"  Fine offsets: mean={np.mean(valid_fine):.1f}ms, std={np.std(valid_fine):.1f}ms")

        print(f"\n  Results: {args.output_dir}")

    # =========================================================
    # POST-CALIBRATION: FUSION AND VIDEO GENERATION
    # =========================================================
    # This section runs whether calibration was just performed or loading existing results

    print("\n" + "="*60)
    print("POST-PROCESSING: FUSION AND VIDEO GENERATION")
    print("="*60)

    # Collect post-processing figures for PDF
    post_figures = []

    # Load the aligned world4d files
    print("\n[Loading Aligned World4Ds]...")
    final_w1 = joblib.load(w1_aligned_path)
    final_w2 = joblib.load(w2_aligned_path)
    print(f"  Loaded {len(final_w1)} frames from camera 1")
    print(f"  Loaded {len(final_w2)} frames from camera 2")

    # --- CROP FRAMES FOR PROCESSING ---
    # Crop to max_num_frames if specified (for faster testing)
    if args.max_num_frames is not None:
        keys1 = sorted(final_w1.keys())
        keys2 = sorted(final_w2.keys())
        keep1 = keys1[:args.max_num_frames]
        keep2 = keys2[:args.max_num_frames]
        final_w1 = {k: final_w1[k] for k in keep1}
        final_w2 = {k: final_w2[k] for k in keep2}
        print(f"  Cropped to --max_num_frames={args.max_num_frames}:")
        print(f"    final_w1: {len(keys1)} -> {len(final_w1)} frames")
        print(f"    final_w2: {len(keys2)} -> {len(final_w2)} frames")

    # --- IDENTIFY POSE DRIFT ---
    print("\n[Identifying Pose Drift]...")
    final_w1, drift_stats_1 = identify_pose_drift(final_w1, verbose=False)
    final_w2, drift_stats_2 = identify_pose_drift(final_w2, verbose=False)
    print(f"  Camera 1: {drift_stats_1['drift_poses']}/{drift_stats_1['total_poses']} poses drifting "
          f"({drift_stats_1['drift_ratio']*100:.1f}%)")
    print(f"  Camera 2: {drift_stats_2['drift_poses']}/{drift_stats_2['total_poses']} poses drifting "
          f"({drift_stats_2['drift_ratio']*100:.1f}%)")

    # Find drift segments for potential video generation
    drift_segments_1 = get_drift_segments(final_w1, min_segment_length=10)
    drift_segments_2 = get_drift_segments(final_w2, min_segment_length=10)
    if drift_segments_1:
        print(f"  Camera 1 drift segments: {drift_segments_1[:3]}{'...' if len(drift_segments_1) > 3 else ''}")
    if drift_segments_2:
        print(f"  Camera 2 drift segments: {drift_segments_2[:3]}{'...' if len(drift_segments_2) > 3 else ''}")

    # Drift speed plot
    fig_drift_speed = plot_pose_drift_speed(
        drift_stats_1, drift_stats_2,
        cam1_name=cam1_name, cam2_name=cam2_name,
        title="Drift Detection: Pose Translation Speed vs Frame"
    )
    if fig_drift_speed:
        post_figures.append(("Pose Drift Speed", fig_drift_speed))

    # --- SPATIAL FUSION ---
    fused_path = os.path.join(args.output_dir, "world4d_fused.pkl")

    if os.path.exists(fused_path) and not args.force:
        print("\n[Spatial Fusion] Loading existing fused world4d...")
        world4d_fused = joblib.load(fused_path)
        # pdb.set_trace()
        print(f"  Loaded {len(world4d_fused)} frames from: {fused_path}")
    else:
        print("\n[Spatial Fusion]...")
        # Debug: check what's in final_w1 and final_w2 before fusion
        common_keys = sorted(set(final_w1.keys()) & set(final_w2.keys()))
        print(f"  DEBUG: common keys: {len(common_keys)}, w1 keys: {len(final_w1)}, w2 keys: {len(final_w2)}")
        if common_keys:
            # Check a few sample frames
            pids_w1_all, pids_w2_all = set(), set()
            frames_with_people_w1, frames_with_people_w2 = 0, 0
            frames_with_common_pids = 0
            for k in common_keys[:500]:  # sample first 500
                f1, f2 = final_w1[k], final_w2[k]
                tid1 = f1.get('track_id', [])
                tid2 = f2.get('track_id', [])
                has1 = len(tid1) > 0 and 'joints_world' in f1
                has2 = len(tid2) > 0 and 'joints_world' in f2
                if has1:
                    frames_with_people_w1 += 1
                    p1 = tid1.numpy().astype(int) if hasattr(tid1, 'numpy') else np.array(tid1).astype(int)
                    pids_w1_all.update(p1.tolist())
                if has2:
                    frames_with_people_w2 += 1
                    p2 = tid2.numpy().astype(int) if hasattr(tid2, 'numpy') else np.array(tid2).astype(int)
                    pids_w2_all.update(p2.tolist())
                if has1 and has2:
                    cp = set(p1.tolist()) & set(p2.tolist())
                    if cp:
                        frames_with_common_pids += 1
            print(f"  DEBUG (first 500 common keys):")
            print(f"    w1 frames with people: {frames_with_people_w1}, PIDs: {pids_w1_all}")
            print(f"    w2 frames with people: {frames_with_people_w2}, PIDs: {pids_w2_all}")
            print(f"    frames with common PIDs: {frames_with_common_pids}")
            # Also check first frame structure
            fk = common_keys[0]
            print(f"  DEBUG: frame {fk} keys in w1: {list(final_w1[fk].keys())}")
            print(f"  DEBUG: frame {fk} keys in w2: {list(final_w2[fk].keys())}")
        world4d_fused = spatial_fusion_mle(final_w1, final_w2)
        print(f"  Fused {len(world4d_fused)} frames")

        # Save fused world4d
        joblib.dump(world4d_fused, fused_path)
        print(f"  Fused world4d saved to: {fused_path}")

    # --- Compute errors from fused world4d (needed for statistics and best/worst frame selection) ---
    print("\n[Computing pose alignment errors from fused data]...")
    err_fused = compute_fused_errors(world4d_fused)

    # Find best and worst pose indices
    all_aligned_keys = sorted(final_w1.keys())
    valid_mask = err_fused['has_match'] & ~np.isnan(err_fused['pose_l2_procrustes_mean'])
    valid_indices = err_fused['frame_idx'][valid_mask]
    valid_errors = err_fused['pose_l2_procrustes_mean'][valid_mask]

    if len(valid_indices) > 0:
        sorted_order = np.argsort(valid_errors)
        best_pose_idx = valid_indices[sorted_order[0]]
        worst_pose_idx = valid_indices[sorted_order[-1]]
        print(f"  Best pose alignment at frame {best_pose_idx} (error: {valid_errors[sorted_order[0]]:.4f}m)")
        print(f"  Worst pose alignment at frame {worst_pose_idx} (error: {valid_errors[sorted_order[-1]]:.4f}m)")
    else:
        best_pose_idx = all_aligned_keys[0]
        worst_pose_idx = all_aligned_keys[-1]
        print("  Warning: No valid frames for error computation, using first/last frames")

    # --- GENERATE VIDEOS (optional) ---
    if args.generate_videos:
        import cv2
        from utils.plots_and_pdf_analysis import extract_frame_from_video

        print("\n[Generating Videos]...")
        viz = MocapGridVisualizer()

        all_fused_keys = sorted(world4d_fused.keys())
        n_total = len(all_fused_keys)

        # Determine rendering range
        start_idx = min(args.start_frame, n_total - 1)
        end_idx = min(start_idx + args.num_frames, n_total)
        render_keys = all_fused_keys[start_idx:end_idx:args.frame_subsample]

        print(f"  Frame range: indices {start_idx} to {end_idx} "
              f"(keys {all_fused_keys[start_idx]}-{all_fused_keys[min(end_idx-1, n_total-1)]})")
        print(f"  Subsample: every {args.frame_subsample} frame(s)")
        print(f"  Total frames to render: {len(render_keys)}")

        # --- Video 1: Grid view with cam1 + cam2 + fused poses ---
        print("\n  Generating video: grid_with_fused_poses.mp4")
        frames_dir_grid = os.path.join(args.output_dir, "frames_grid")
        os.makedirs(frames_dir_grid, exist_ok=True)

        out_idx = 0
        for frame_idx in tqdm(render_keys, desc="  Grid video"):
            if frame_idx not in world4d_fused:
                continue
            if frame_idx not in final_w1 or frame_idx not in final_w2:
                continue

            frame1 = final_w1[frame_idx]
            frame2 = final_w2[frame_idx]
            frame_fused = world4d_fused[frame_idx]

            joints1 = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                        for j in frame1.get('joints_world', [])]
            joints2 = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                        for j in frame2.get('joints_world', [])]
            joints_fused = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                            for j in frame_fused.get('joints_world', [])]

            cam1 = frame1.get('camera', np.eye(4))
            cam2 = frame2.get('camera', np.eye(4))

            viz.visualize_two_cameras_with_global_pose(
                joints1, joints2, joints_fused, out_idx,
                R1=cam1[:3, :3], T1=cam1[:3, 3], camera1_label=cam1_name,
                R2=cam2[:3, :3], T2=cam2[:3, 3], camera2_label=cam2_name,
                title="Fused Poses",
                output_dir=frames_dir_grid,
                global_timestamp=frame1.get('global_timestamp'),
                is_c2w=True,
                global_frame_idx=frame_idx,
            )
            out_idx += 1

        video_path_grid = os.path.join(args.output_dir, "grid_with_fused_poses.mp4")
        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir_grid, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path_grid
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"    FFmpeg error: {result.stderr}")
        else:
            print(f"    Saved: {video_path_grid}")

        # --- Video 2: Grid view + RGB with projected poses ---
        print("\n  Generating video: grid_with_rgb.mp4")
        frames_dir_rgb = os.path.join(args.output_dir, "frames_grid_rgb")
        os.makedirs(frames_dir_rgb, exist_ok=True)

        COLOR_CAM1 = 'cyan'
        COLOR_CAM2 = 'orange'
        COLOR_FUSED = 'purple'

        out_idx = 0
        for frame_idx in tqdm(render_keys, desc="  RGB video"):
            if frame_idx not in world4d_fused:
                continue
            if frame_idx not in final_w1 or frame_idx not in final_w2:
                continue

            frame1 = final_w1[frame_idx]
            frame2 = final_w2[frame_idx]
            frame_fused = world4d_fused[frame_idx]

            joints1 = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                        for j in frame1.get('joints_world', [])]
            joints2 = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                        for j in frame2.get('joints_world', [])]
            joints_fused = [j.numpy() if hasattr(j, 'numpy') else np.array(j)
                            for j in frame_fused.get('joints_world', [])]

            cam1_matrix = frame1.get('camera', np.eye(4))
            cam2_matrix = frame2.get('camera', np.eye(4))

            # Build joint array + colors for projection onto RGB
            all_proj_joints = joints1 + joints2 + joints_fused
            all_proj_colors = ([COLOR_CAM1] * len(joints1) +
                               [COLOR_CAM2] * len(joints2) +
                               [COLOR_FUSED] * len(joints_fused))

            # Get RGB frame 1 and project poses
            rgb_annotated_1 = None
            og_rgb_1 = frame_fused.get('og_rgb_frame_1')
            og_path_1 = frame_fused.get('og_video_path_1')
            K1 = frame_fused.get('K_1')
            cam1_c2w = frame_fused.get('camera_1', cam1_matrix)

            if og_rgb_1 is not None and og_path_1 is not None and K1 is not None:
                raw = extract_frame_from_video(og_path_1, og_rgb_1, args.video_base_path)
                if raw is not None:
                    rgb1 = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                    if all_proj_joints:
                        stacked = np.stack(all_proj_joints)
                        rgb_annotated_1 = viz.project_pose_into_rgb(
                            rgb1, stacked,
                            cam1_c2w[:3, :3], cam1_c2w[:3, 3], K1,
                            joint_colors=all_proj_colors,
                            alpha=0.5,
                        )
                    else:
                        rgb_annotated_1 = rgb1

            # Get RGB frame 2 and project poses
            rgb_annotated_2 = None
            og_rgb_2 = frame_fused.get('og_rgb_frame_2')
            og_path_2 = frame_fused.get('og_video_path_2')
            K2 = frame_fused.get('K_2')
            cam2_c2w = frame_fused.get('camera_2', cam2_matrix)

            if og_rgb_2 is not None and og_path_2 is not None and K2 is not None:
                raw = extract_frame_from_video(og_path_2, og_rgb_2, args.video_base_path)
                if raw is not None:
                    rgb2 = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                    if all_proj_joints:
                        stacked = np.stack(all_proj_joints)
                        rgb_annotated_2 = viz.project_pose_into_rgb(
                            rgb2, stacked,
                            cam2_c2w[:3, :3], cam2_c2w[:3, 3], K2,
                            joint_colors=all_proj_colors,
                            alpha=0.5,
                        )
                    else:
                        rgb_annotated_2 = rgb2

            viz.visualize_composite_frame(
                joints1, joints2, joints_fused, out_idx,
                R1=cam1_matrix[:3, :3], T1=cam1_matrix[:3, 3], camera1_label=cam1_name,
                R2=cam2_matrix[:3, :3], T2=cam2_matrix[:3, 3], camera2_label=cam2_name,
                rgb_annotated_1=rgb_annotated_1,
                rgb_annotated_2=rgb_annotated_2,
                title="Fused Poses with RGB",
                output_dir=frames_dir_rgb,
                global_timestamp=frame1.get('global_timestamp'),
                is_c2w=True,
                global_frame_idx=frame_idx,
            )
            out_idx += 1

        video_path_rgb = os.path.join(args.output_dir, "grid_with_rgb.mp4")
        result = subprocess.run([
            'ffmpeg', '-y', '-framerate', str(args.fps),
            '-i', os.path.join(frames_dir_rgb, 'frame_%06d.png'),
            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            video_path_rgb
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"    FFmpeg error: {result.stderr}")
        else:
            print(f"    Saved: {video_path_rgb}")
    else:
        print("\n[Skipping video generation (use --generate_videos to enable)]")

    # --- RGB Grid Visualizations (best/worst aligned poses projected onto RGB) ---
    print("\n[Generating RGB grid visualizations]...")

    # Get best and worst frames for RGB visualization
    if len(valid_indices) > 0:
        # Best aligned frames (lowest error)
        best_rgb_frames = valid_indices[sorted_order[:3]].tolist()
        # Worst aligned frames (highest error)
        worst_rgb_frames = valid_indices[sorted_order[-3:][::-1]].tolist()

        # Generate RGB grids
        fig_rgb_best = visualize_frame_comparison_grid_rgb(
            world4d_fused, best_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Best Aligned Poses - RGB View (Projected Joints)",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4,
        )
        if fig_rgb_best:
            post_figures.append(("Best Aligned Poses RGB", fig_rgb_best))

        fig_rgb_worst = visualize_frame_comparison_grid_rgb(
            world4d_fused, worst_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Worst Aligned Poses - RGB View (Projected Joints)",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4
        )
        if fig_rgb_worst:
            post_figures.append(("Worst Aligned Poses RGB", fig_rgb_worst))

        # Zoomed RGB grids (cropped around pose)
        fig_rgb_best_zoom = visualize_frame_comparison_grid_rgb(
            world4d_fused, best_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Best Aligned Poses - RGB Zoomed (Projected Joints)",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4,
            zoom_in=True
        )
        if fig_rgb_best_zoom:
            post_figures.append(("Best Aligned Poses RGB Zoomed", fig_rgb_best_zoom))

        fig_rgb_worst_zoom = visualize_frame_comparison_grid_rgb(
            world4d_fused, worst_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Worst Aligned Poses - RGB Zoomed (Projected Joints)",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4,
            zoom_in=True
        )
        if fig_rgb_worst_zoom:
            post_figures.append(("Worst Aligned Poses RGB Zoomed", fig_rgb_worst_zoom))

        # Fused pose only on RGB
        fig_fused_best = visualize_frame_fused_pose_comparison_grid_rgb(
            world4d_fused, best_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Best Aligned Fused Pose - RGB View",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4
        )
        if fig_fused_best:
            post_figures.append(("Best Aligned Fused Pose RGB", fig_fused_best))

        fig_fused_worst = visualize_frame_fused_pose_comparison_grid_rgb(
            world4d_fused, worst_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Worst Aligned Fused Pose - RGB View",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4
        )
        if fig_fused_worst:
            post_figures.append(("Worst Aligned Fused Pose RGB", fig_fused_worst))

        # Fused pose zoomed on RGB
        fig_fused_best_zoom = visualize_frame_fused_pose_comparison_grid_rgb(
            world4d_fused, best_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Best Aligned Fused Pose - RGB Zoomed",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4,
            zoom_in=True
        )
        if fig_fused_best_zoom:
            post_figures.append(("Best Aligned Fused Pose RGB Zoomed", fig_fused_best_zoom))

        fig_fused_worst_zoom = visualize_frame_fused_pose_comparison_grid_rgb(
            world4d_fused, worst_rgb_frames,
            cam1_name=cam1_name, cam2_name=cam2_name,
            title="Worst Aligned Fused Pose - RGB Zoomed",
            video_base_path=args.video_base_path,
            output_dir=args.output_dir,
            alpha=0.4,
            zoom_in=True
        )
        if fig_fused_worst_zoom:
            post_figures.append(("Worst Aligned Fused Pose RGB Zoomed", fig_fused_worst_zoom))

    # --- Plot camera-person angles ---
    print("\n[Generating plots]...")
    fig_angles = plot_camera_person_angles(world4d_fused, title="Angle Between Cameras via Fused Pose")
    angle_plot_path = os.path.join(args.output_dir, "camera_person_angles.png")
    fig_angles.savefig(angle_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig_angles)
    print(f"  Saved: {angle_plot_path}")

    # --- Scatter plot: Camera angle vs translation error ---
    fig_angle_trans = plot_angle_vs_error_scatter(
        world4d_fused, err_fused,
        error_key='trans_l2',
        title="Camera Angle vs Translation L2 Error"
    )
    angle_trans_plot_path = os.path.join(args.output_dir, "camera_angle_vs_translation_error.png")
    fig_angle_trans.savefig(angle_trans_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig_angle_trans)
    print(f"  Saved: {angle_trans_plot_path}")

    # --- Scatter plot: Camera angle vs joint error ---
    fig_angle_joint = plot_angle_vs_error_scatter(
        world4d_fused, err_fused,
        error_key='pose_l2_procrustes',
        title="Camera Angle vs Joint L2 Error"
    )
    angle_joint_plot_path = os.path.join(args.output_dir, "camera_angle_vs_joint_error.png")
    fig_angle_joint.savefig(angle_joint_plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig_angle_joint)
    print(f"  Saved: {angle_joint_plot_path}")

    # --- Pose distribution heatmap ---
    fig_heatmap = plot_pose_distribution_heatmap_mocap(
        world4d_fused, title="Pose Distribution on Grid",
        cam1_name=cam1_name, cam2_name=cam2_name
    )
    heatmap_path = os.path.join(args.output_dir, "pose_distribution_heatmap.png")
    fig_heatmap.savefig(heatmap_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {heatmap_path}")

    # Add to post-processing figures for PDF
    post_figures.append(("Pose Distribution Heatmap", fig_heatmap))

    # --- Pose error heatmap (color-coded by L2 error) ---
    fig_error_heatmap = plot_pose_error_heatmap_mocap(
        world4d_fused, err_fused, title="Pose Error by Grid Position",
        cam1_name=cam1_name, cam2_name=cam2_name
    )
    error_heatmap_path = os.path.join(args.output_dir, "pose_error_heatmap.png")
    fig_error_heatmap.savefig(error_heatmap_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {error_heatmap_path}")
    post_figures.append(("Pose Error Heatmap", fig_error_heatmap))

    # --- Compute and save summary statistics ---
    print("\n[Computing summary statistics]...")

    # Get camera-person angles
    _, angles_array = compute_camera_person_angles(world4d_fused)

    # Compute mean errors
    mean_trans_l2 = np.nanmean(err_fused['trans_l2_mean'])
    mean_pose_l2 = np.nanmean(err_fused['pose_l2_procrustes_mean'])

    # Compute per-joint errors (stacking valid frames)
    # Flatten: collect all (25,) error arrays from all frames/PIDs
    valid_pj_errors = []
    for e in err_fused['per_joint_l2_procrustes']:
        if e is None:
            continue
        if isinstance(e, np.ndarray):
            if e.size == 0:
                continue
            if e.ndim == 1 and e.shape[0] == 25:
                valid_pj_errors.append(e)
            elif e.ndim == 2 and e.shape[1] == 25:
                for row in e:
                    valid_pj_errors.append(row)
    if valid_pj_errors:
        pj_error_matrix = np.stack(valid_pj_errors)
        mean_pj_errors = np.mean(pj_error_matrix, axis=0)
    else:
        mean_pj_errors = np.array([])

    # Load calibration results to get optimal timeshift
    results_path = os.path.join(args.output_dir, "calibration_results.pkl")
    if os.path.exists(results_path):
        calib_results = joblib.load(results_path)
        fine_offsets = calib_results.get('fine_offsets', [])
        valid_offsets = [o for o in fine_offsets if o is not None]
        optimal_timeshift = np.array(valid_offsets) if valid_offsets else np.array([])
    else:
        optimal_timeshift = np.array([])

    # Build saved outputs dictionary
    saved_outputs = {
        'mean_pose_translation_l2_error_after_temporal_alignment': np.float32(mean_trans_l2),
        'mean_joint_l2_error_after_temporal_alignment': np.float32(mean_pose_l2),
        'angle_between_cameras_and_person': angles_array,
        'optimal_timeshift': optimal_timeshift,
    }

    # Add per-joint L2 errors
    for joint_idx, joint_name in enumerate(JOINT_NAMES):
        if joint_idx < len(mean_pj_errors):
            saved_outputs[f'{joint_name}_l2_error'] = pj_error_matrix[:, joint_idx] if len(valid_pj_errors) > 0 else np.array([])

    # Save to file
    output_stats_path = os.path.join(args.output_dir, "calibration_statistics.npz")
    np.savez(output_stats_path, **saved_outputs)
    print(f"  Saved statistics to: {output_stats_path}")

    # Print summary
    print(f"\n  Summary Statistics:")
    print(f"    Mean translation L2 error: {mean_trans_l2:.4f}m")
    print(f"    Mean joint L2 error: {mean_pose_l2:.4f}m")
    print(f"    Mean camera-person angle: {np.mean(angles_array):.1f}° (n={len(angles_array)})")
    if len(optimal_timeshift) > 0:
        print(f"    Optimal timeshift: mean={np.mean(optimal_timeshift):.1f}ms, std={np.std(optimal_timeshift):.1f}ms")

    print("\n" + "="*60)
    print("ALL PROCESSING COMPLETE")
    print("="*60)
    print(f"  Output directory: {args.output_dir}")
    if args.generate_videos:
        print(f"  Videos:")
        print(f"    - grid_with_fused_poses.mp4")
        print(f"    - grid_with_rgb.mp4")
    print(f"  Plots:")
    print(f"    - {os.path.basename(angle_plot_path)}")
    print(f"    - {os.path.basename(angle_trans_plot_path)}")
    print(f"    - {os.path.basename(angle_joint_plot_path)}")
    print(f"    - {os.path.basename(heatmap_path)}")
    print(f"    - {os.path.basename(error_heatmap_path)}")
    print(f"  Statistics: {os.path.basename(output_stats_path)}")
    print(f"  Fused world4d: {os.path.basename(fused_path)}")

    # --- GENERATE FINAL PDF (combining calibration and post-processing figures) ---
    print("\n[Generating PDF Analysis]...")
    pdf_filename = f"{output_folder_name}.pdf"
    pdf_path = os.path.join(args.output_dir, pdf_filename)

    # Combine all figures (calibration + post-processing)
    combined_figures = []
    if 'all_figures' in dir() and all_figures:
        combined_figures.extend(all_figures)
    if post_figures:
        combined_figures.extend(post_figures)

    if combined_figures:
        generate_summary_pdf_vector(pdf_path, combined_figures)
        print(f"  PDF saved to: {pdf_path}")
    else:
        print("  Warning: No figures to include in PDF")
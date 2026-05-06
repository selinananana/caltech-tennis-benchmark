import os
import json
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


"""

python aggregate_dataset_metrics.py \
    --output_folder temp_frames/march_1/mini_two_camera_fusion

"""

def create_aggregate_metrics_table_figure(dataset_summary):
    """
    Creates a figure containing the Dataset Aggregate Summary Metrics Table.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')  # Hide the axes

    # Define the columns (Metrics)
    metrics = [
        ('trans_l2', 'Translation L2'),
        ('pose_l2', 'Pose L2 (centered)'),
        ('mpjpe', 'MPJPE (world)'),
        ('pa_mpjpe', 'PA-MPJPE')
    ]

    col_labels = ['Comparison Type'] + [m_label for _, m_label in metrics]

    def safe_fmt(val):
        return f"{val:.4f}m" if val is not None and not np.isnan(val) else "N/A"

    def build_row(label, data_dict):
        row = [label]
        for m_key, _ in metrics:
            val = data_dict.get(m_key, {}).get('mean')
            row.append(safe_fmt(val))
        return row

    # Build the rows (Comparison Types)
    cell_text = [
        build_row('Pairwise Mean', dataset_summary['pairwise_metrics']),
        build_row('All-Cam vs Fused Mean', dataset_summary['all_cameras_vs_fused_metrics']),
        build_row('Single-Cam vs Fused Mean', dataset_summary['single_camera_vs_fused_metrics'])
    ]

    # Create the table
    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')

    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 2.5)  # Scale columns and rows for readability

    # Bold the headers (first row and first column)
    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')

    # Add metadata to the title
    meta = dataset_summary['metadata']
    frag = dataset_summary.get('fragmentation_metrics', {})
    total_naive = frag.get('total_naive_switches', 0)
    total_cands = frag.get('total_candidates', 0)

    title_text = (f"Dataset Aggregate Metrics\n"
                  f"video folders analyzed: {meta['total_sequences_analyzed']} | "
                  f"Total Matched Frames: {meta['total_valid_matched_frames']:,}\n"
                  f"Total Naive Switches: {total_naive} | "
                  f"Total Candidate Pairs: {total_cands}")

    ax.set_title(title_text, fontsize=20, weight='bold', pad=20)
    plt.tight_layout()

    return fig


def create_fragmentation_table_figure(dataset_summary):
    """
    Creates a figure containing the Pose Flickering / Fragmentation Statistics Table.
    Only populated from two-camera files (multi-cam format does not save fragmentation data).
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')

    frag = dataset_summary.get('fragmentation_metrics', {})

    total_naive   = frag.get('total_naive_switches', 0)
    total_cands   = frag.get('total_candidates', 0)
    total_conf    = frag.get('total_confirmed', 0)
    agg_cvtss     = frag.get('aggregate_cvtss', float('nan'))
    two_cam_count = dataset_summary['metadata']['total_two_cam_files']
    avg_per_vid   = frag.get('avg_naive_switches_per_video', float('nan'))
    avg_per_frame = frag.get('avg_naive_switches_per_frame', float('nan'))

    def fmt_cvtss(v):
        return f"{v:.4f}" if v is not None and not np.isnan(v) else "N/A"

    def fmt_float(v):
        return f"{v:.4f}" if v is not None and not np.isnan(v) else "N/A"

    col_labels = ['Metric', 'Value']
    cell_text = [
        ['Total Naive Switches (all cams)',  str(total_naive)],
        ['Total Candidate Pairs',            str(total_cands)],
        ['Total Confirmed Switches (CVTSS)', str(total_conf)],
        ['Aggregate CVTSS',                  fmt_cvtss(agg_cvtss)],
        ['Avg Naive Switches / Video',       fmt_float(avg_per_vid)],
        ['Avg Naive Switches / Frame',       fmt_float(avg_per_frame)],
        ['Two-cam files contributing',       str(two_cam_count)],
    ]

    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 2.2)

    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')

    ax.set_title("Pose Flickering / Fragmentation Statistics\n"
                 "(sourced from two-camera error_analysis_dict.json files)",
                 fontsize=18, weight='bold', pad=20)
    plt.tight_layout()

    return fig


def create_shape_consistency_table_figure(dataset_summary):
    """
    Creates a figure containing the SMPLX Shape Consistency Table.
    Only populated from two-camera files that have shape_vertex_consistency data.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')

    shape = dataset_summary.get('shape_metrics', {})

    def safe_fmt(val, unit=''):
        return f"{val:.4f}{unit}" if val is not None and not np.isnan(val) else "N/A"

    mesh_mean = shape.get('mean_l2_world', {}).get('mean')
    mesh_median = shape.get('mean_l2_world', {}).get('median')
    mesh_90 = shape.get('mean_l2_world', {}).get('90th_percentile')
    ht_mean = shape.get('height_diff_m', {}).get('mean')
    ht_median = shape.get('height_diff_m', {}).get('median')
    ht_90 = shape.get('height_diff_m', {}).get('90th_percentile')
    n_persons = shape.get('num_persons', 0)

    col_labels = ['Metric', 'Mean', 'Median', '90th Pct']
    cell_text = [
        ['Mesh Vertex Error (world, m)',
         safe_fmt(mesh_mean, 'm'), safe_fmt(mesh_median, 'm'), safe_fmt(mesh_90, 'm')],
        ['Estimated Height Diff (m, ×1.75 scale)',
         safe_fmt(ht_mean, 'm'), safe_fmt(ht_median, 'm'), safe_fmt(ht_90, 'm')],
    ]

    table = ax.table(cellText=cell_text,
                     colLabels=col_labels,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 2.5)

    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == 0:
            cell.set_text_props(weight='bold')

    ax.set_title(f"SMPLX Shape Consistency (T-pose mesh, {n_persons} person-instances)\n"
                 "(sourced from shape_vertex_consistency in two-camera files)",
                 fontsize=18, weight='bold', pad=20)
    plt.tight_layout()

    return fig


def aggregate_dataset_metrics(output_folder):
    """
    Finds all error_metrics.json (multi-camera) and error_analysis_dict.json
    (two-camera) files in the dataset folder, aggregates the raw per-frame
    errors, and computes true global means.
    """
    root_path = Path(output_folder)

    # Multi-camera format: error_metrics.json / error_metric.json
    multi_cam_files = list(root_path.rglob("error_metric*.json"))
    # Two-camera format: error_analysis_dict.json
    two_cam_files = [
        p for p in root_path.rglob("error_analysis_dict.json")
        if "aggregate_analysis" not in str(p)
    ]

    metric_files = multi_cam_files + two_cam_files

    if not metric_files:
        print(f"No error_metrics.json or error_analysis_dict.json files found in {output_folder}")
        return

    print(f"Found {len(metric_files)} metric file(s) "
          f"({len(multi_cam_files)} multi-cam, {len(two_cam_files)} two-cam). Aggregating dataset...")

    # Global arrays to hold every valid frame's error across the entire dataset
    global_pairwise = {
        'trans_l2': [],
        'pose_l2': [],
        'mpjpe': []
    }

    global_all_cam_fused = {
        'trans_l2': [],
        'pose_l2': [],
        'mpjpe': [],
        'pa_mpjpe': []
    }

    global_single_cam_fused = {
        'trans_l2': [],
        'pose_l2': [],
        'mpjpe': [],
        'pa_mpjpe': []
    }

    # Fragmentation / pose-flickering accumulators (two-cam files only)
    global_fragmentation = {
        'total_naive_switches': 0,
        'total_candidates': 0,
        'total_confirmed': 0,
    }

    # Shape consistency accumulators (two-cam files only)
    global_shape = {
        'mean_l2_world': [],    # average mesh vertex error in world space (m), per person-instance
        'height_diff_m': [],    # estimated height discrepancy in meters (abs(s1-s2) * 1.75)
    }
    global_switch_counts = []           # naive switches per two-cam file
    global_frame_counts_for_switches = []  # frame count per two-cam file

    total_valid_frames = 0

    def _extend_valid(target_list, values):
        """Append non-null values from a list into target_list."""
        if values is not None:
            target_list.extend(x for x in values if x is not None)

    for file_path in metric_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            is_two_cam = file_path.name == 'error_analysis_dict.json'

            if is_two_cam:
                # --- Two-camera format: error_analysis_dict.json ---

                # 1. Pairwise: per-frame errors from errors_after_alignment
                ea = data.get('errors_after_alignment', {})
                pairwise_map = {
                    'trans_l2': ea.get('trans_l2_mean'),
                    'pose_l2':  ea.get('pose_l2_mean'),
                    'mpjpe':    ea.get('mpjpe_mean'),
                    # pose_l2_procrustes_mean is the Procrustes-aligned (PA) metric
                    'pa_mpjpe': ea.get('pose_l2_procrustes_mean'),
                }
                for key in global_pairwise.keys():
                    vals = pairwise_map.get(key)
                    if vals is not None:
                        valid = [x for x in vals if x is not None]
                        global_pairwise[key].extend(valid)
                        if key == 'pose_l2':
                            total_valid_frames += len(valid)

                # 2. All-camera mean vs fused
                cvf = data.get('camera_vs_fused_errors', {})
                fused_errors = cvf.get('mean_fused_pose_error', {})
                for key in global_all_cam_fused.keys():
                    _extend_valid(global_all_cam_fused[key], fused_errors.get(key))

                # 3. Individual camera vs fused
                cam_fused_keys = [k for k in cvf.keys()
                                  if k.endswith('_fused_pose') and k != 'mean_fused_pose_error']
                for cam_key in cam_fused_keys:
                    single_cam_errors = cvf[cam_key]
                    for key in global_single_cam_fused.keys():
                        _extend_valid(global_single_cam_fused[key], single_cam_errors.get(key))

                # 4. Fragmentation / pose flickering
                frag = data.get('fragmentation', {})
                naive_this_file = (
                    frag.get('naive_switch_cam1', 0) + frag.get('naive_switch_cam2', 0)
                )
                global_fragmentation['total_naive_switches'] += naive_this_file
                global_fragmentation['total_candidates'] += frag.get('num_candidates', 0)
                global_fragmentation['total_confirmed']  += frag.get('num_confirmed', 0)

                # Per-video / per-frame switch rates (from new-format files with fragmentation key)
                if frag:
                    global_switch_counts.append(naive_this_file)
                    # Frame count: prefer errors_fused, fall back to errors_after_alignment
                    frame_idx_list = (
                        data.get('errors_fused', {}).get('frame_idx') or
                        data.get('errors_after_alignment', {}).get('frame_idx') or
                        []
                    )
                    global_frame_counts_for_switches.append(len(frame_idx_list))

                # 5. SMPLX shape consistency
                svc = data.get('shape_vertex_consistency', {})
                for pid_data in svc.values():
                    mean_l2_w = pid_data.get('mean_l2_world')
                    s1 = pid_data.get('scale_cam1')
                    s2 = pid_data.get('scale_cam2')
                    if mean_l2_w is not None:
                        global_shape['mean_l2_world'].append(mean_l2_w)
                    if s1 is not None and s2 is not None:
                        global_shape['height_diff_m'].append(abs(s1 - s2) * 1.75)

            else:
                # --- Multi-camera format: error_metrics.json ---

                # 1. Pairwise
                pw_errors = data.get('pairwise_errors', {}).get('(0,1)', {})
                for key in global_pairwise.keys():
                    vals = pw_errors.get(key)
                    if vals is not None:
                        valid = [x for x in vals if x is not None]
                        global_pairwise[key].extend(valid)
                        if key == 'pose_l2':
                            total_valid_frames += len(valid)

                # 2. All-camera mean vs fused
                err_dict = data.get('error_dict', {})
                fused_errors = err_dict.get('mean_fused_pose_error', {})
                for key in global_all_cam_fused.keys():
                    _extend_valid(global_all_cam_fused[key], fused_errors.get(key))

                # 3. Individual camera vs fused
                cam_fused_keys = [k for k in err_dict.keys()
                                  if k.endswith('_fused_pose') and k != 'mean_fused_pose_error']
                for cam_key in cam_fused_keys:
                    single_cam_errors = err_dict[cam_key]
                    for key in global_single_cam_fused.keys():
                        _extend_valid(global_single_cam_fused[key], single_cam_errors.get(key))

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # --- Compute Final Statistics ---
    def compute_stats(data_dict):
        stats = {}
        for k, v in data_dict.items():
            if len(v) > 0:
                stats[k] = {
                    'mean': float(np.mean(v)),
                    'median': float(np.median(v)),
                    'std': float(np.std(v)),
                    '90th_percentile': float(np.percentile(v, 90))
                }
            else:
                stats[k] = {'mean': None, 'median': None, 'std': None, '90th_percentile': None}
        return stats

    total_cands = global_fragmentation['total_candidates']
    total_conf  = global_fragmentation['total_confirmed']
    agg_cvtss   = total_conf / total_cands if total_cands > 0 else float('nan')

    total_switch_frames = sum(global_frame_counts_for_switches)
    avg_switches_per_video = (
        float(np.mean(global_switch_counts)) if global_switch_counts else float('nan')
    )
    avg_switches_per_frame = (
        sum(global_switch_counts) / total_switch_frames
        if total_switch_frames > 0 else float('nan')
    )

    # Shape consistency stats: store mean/median/std/90th as well as person count
    shape_stats = compute_stats(global_shape)
    shape_stats['num_persons'] = len(global_shape['mean_l2_world'])

    dataset_summary = {
        'metadata': {
            'total_sequences_analyzed': len(metric_files),
            'total_multi_cam_files': len(multi_cam_files),
            'total_two_cam_files': len(two_cam_files),
            'total_valid_matched_frames': total_valid_frames
        },
        'pairwise_metrics': compute_stats(global_pairwise),
        'all_cameras_vs_fused_metrics': compute_stats(global_all_cam_fused),
        'single_camera_vs_fused_metrics': compute_stats(global_single_cam_fused),
        'fragmentation_metrics': {
            'total_naive_switches': global_fragmentation['total_naive_switches'],
            'total_candidates': total_cands,
            'total_confirmed': total_conf,
            'aggregate_cvtss': agg_cvtss,
            'avg_naive_switches_per_video': avg_switches_per_video,
            'avg_naive_switches_per_frame': avg_switches_per_frame,
        },
        'shape_metrics': shape_stats,
    }

    # Save aggregated results (JSON)
    output_json_path = root_path / "dataset_aggregate_metrics.json"
    with open(output_json_path, 'w') as f:
        json.dump(dataset_summary, f, indent=2)

    # --- Print Summary Table to Terminal ---
    print(f"\n{'='*80}")
    print(f" DATASET AGGREGATE METRICS")
    print(f"{'='*80}")
    print(f" Video Folders Analyzed: {len(metric_files)}")
    print(f" Total Matched Frames: {total_valid_frames:,}")
    print(f"{'-'*80}")

    print(f" {'Comparison Type':<25} | {'Translation L2':>15} | {'Pose L2':>15} | {'MPJPE':>15}")
    print(f" {'-'*25}-+-{'-'*15}-+-{'-'*15}-+-{'-'*15}")

    def safe_fmt_print(val):
        return f"{val:.4f}m" if val is not None else "N/A"

    # Pairwise Row
    pw = dataset_summary['pairwise_metrics']
    print(f" {'Pairwise Mean':<25} | {safe_fmt_print(pw['trans_l2']['mean']):>15} | {safe_fmt_print(pw['pose_l2']['mean']):>15} | {safe_fmt_print(pw['mpjpe']['mean']):>15}")

    # All-Cam vs Fused Row
    acf = dataset_summary['all_cameras_vs_fused_metrics']
    print(f" {'All-Cam vs Fused Mean':<25} | {safe_fmt_print(acf['trans_l2']['mean']):>15} | {safe_fmt_print(acf['pose_l2']['mean']):>15} | {safe_fmt_print(acf['mpjpe']['mean']):>15}")

    # Single-Cam vs Fused Row
    scf = dataset_summary['single_camera_vs_fused_metrics']
    print(f" {'Single-Cam vs Fused Mean':<25} | {safe_fmt_print(scf['trans_l2']['mean']):>15} | {safe_fmt_print(scf['pose_l2']['mean']):>15} | {safe_fmt_print(scf['mpjpe']['mean']):>15}")

    print(f"{'='*80}")

    # --- Print Fragmentation / Pose Flickering ---
    frag_out = dataset_summary['fragmentation_metrics']

    def fmt_nan(v, fmt='.4f'):
        return format(v, fmt) if v is not None and not np.isnan(v) else "N/A"

    print(f"\n POSE FLICKERING / FRAGMENTATION  (two-cam files: {len(two_cam_files)})")
    print(f"{'-'*80}")
    print(f" {'Total Naive Switches':<35} {frag_out['total_naive_switches']:>10}")
    print(f" {'Total Candidate Pairs':<35} {frag_out['total_candidates']:>10}")
    print(f" {'Total Confirmed Switches':<35} {frag_out['total_confirmed']:>10}")
    print(f" {'Aggregate CVTSS':<35} {fmt_nan(frag_out['aggregate_cvtss']):>10}")
    print(f" {'Avg Naive Switches / Video':<35} {fmt_nan(frag_out['avg_naive_switches_per_video'], '.2f'):>10}")
    print(f" {'Avg Naive Switches / Frame':<35} {fmt_nan(frag_out['avg_naive_switches_per_frame'], '.6f'):>10}")
    print(f"{'='*80}")

    # --- Print SMPLX Shape Consistency ---
    sh = dataset_summary['shape_metrics']
    print(f"\n SMPLX SHAPE CONSISTENCY  ({sh['num_persons']} person-instances)")
    print(f"{'-'*80}")
    print(f" {'Metric':<35} {'Mean':>12} {'Median':>12} {'90th Pct':>12}")
    print(f" {'-'*35}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")

    def sfmt(d, unit='m'):
        v = d.get('mean') if d else None
        med = d.get('median') if d else None
        p90 = d.get('90th_percentile') if d else None
        f = lambda x: f"{x:.4f}{unit}" if x is not None else "N/A"
        return f(v), f(med), f(p90)

    m, med, p90 = sfmt(sh.get('mean_l2_world', {}))
    print(f" {'Mesh Vertex Error (world)':<35} {m:>12} {med:>12} {p90:>12}")
    m, med, p90 = sfmt(sh.get('height_diff_m', {}))
    print(f" {'Height Discrepancy (×1.75 scale)':<35} {m:>12} {med:>12} {p90:>12}")
    print(f"{'='*80}")

    print(f"Aggregated metrics saved to: {output_json_path}")

    # --- Generate and Save PDF (three pages: metrics + fragmentation + shape) ---
    pdf_path = root_path / "summary_metrics.pdf"
    with PdfPages(pdf_path) as pdf:
        fig_table = create_aggregate_metrics_table_figure(dataset_summary)
        pdf.savefig(fig_table, bbox_inches='tight')
        plt.close(fig_table)

        fig_frag = create_fragmentation_table_figure(dataset_summary)
        pdf.savefig(fig_frag, bbox_inches='tight')
        plt.close(fig_frag)

        fig_shape = create_shape_consistency_table_figure(dataset_summary)
        pdf.savefig(fig_shape, bbox_inches='tight')
        plt.close(fig_shape)

    print(f"PDF summary table saved to: {pdf_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate error_metrics.json files across a dataset.")
    parser.add_argument("--output_folder", type=str, required=True,
                        help="Root directory containing the processed video folders.")
    args = parser.parse_args()

    aggregate_dataset_metrics(args.output_folder)

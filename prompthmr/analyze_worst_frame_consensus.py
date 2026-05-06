"""
Worst-frame consensus analysis across multiple pose estimation models.

For a given video pair, each model produces an error_analysis_dict.json with
per-frame error metrics.  This script asks: do models agree on which frames are
hardest?

Algorithm (per metric):
  1. Collect per-frame metric values for every model.
  2. Restrict to the set of frames where ALL models have a non-null value
     (common frames).
  3. For each model: flag the worst `threshold` fraction of common frames as
     "bad" (e.g. top-10 % by error).
  4. Compute the N×N Jaccard similarity matrix: J(i,j) = |A_i ∩ A_j| / |A_i ∪ A_j|.
  5. Visualise with a hierarchical-clustering heatmap (dendrogram on both axes).
  6. Compute a per-frame consensus score: number of models that flag the frame.

Usage — explicit JSON paths:
    python analyze_worst_frame_consensus.py \\
        --model_jsons \\
            prompthmr:/path/to/prompthmr/error_analysis_dict.json \\
            tram:/path/to/tram/error_analysis_dict.json \\
            gvhmr:/path/to/gvhmr/error_analysis_dict.json \\
            wham:/path/to/wham/error_analysis_dict.json \\
            genmo:/path/to/genmo/error_analysis_dict.json \\
        --output_dir /path/to/output \\
        --session 01_23_2026_17_00_court2

Usage — directory scan (files named {model}_error_analysis_dict.json):
    python analyze_worst_frame_consensus.py \\
        --data_dir /path/to/jsons/ \\
        --output_dir /path/to/output

Outputs (in output_dir):
  - jaccard_heatmaps.pdf       one page per metric: clustered heatmap + dendrogram
  - consensus_score.pdf        per-frame consensus bar / density plots per metric
  - worst_frame_consensus.json raw Jaccard matrices + per-frame consensus arrays
"""
import argparse
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
METRICS = [
    'trans_l2_mean',
    'pose_l2_mean',
    'pose_l2_procrustes_mean',
    'mpjpe_mean',
]
METRIC_LABELS = {
    'trans_l2_mean':             'Translation L2',
    'pose_l2_mean':              'Pose L2',
    'pose_l2_procrustes_mean':   'Pose L2 (Procrustes)',
    'mpjpe_mean':                'MPJPE',
}

MODEL_COLORS = {
    'prompthmr': '#9ebfe2',
    'wham':      '#d38d78',
    'gvhmr':     '#ff7f0e',
    'tram':      '#e0bd72',
    'genmo':     '#b4c4ad',
}
_COLOR_FALLBACK = '#4a4036'


def _model_color(name: str) -> str:
    return MODEL_COLORS.get(name.lower(), _COLOR_FALLBACK)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_per_frame_data(json_path: Path) -> dict:
    """Return {metric: np.array of shape (N,), frame_idx: np.array (N,)}."""
    with open(json_path) as f:
        data = json.load(f)

    ea = data.get('errors_fused', {})
    frame_idx = np.array(ea.get('frame_idx', []), dtype=np.int64)

    out = {'frame_idx': frame_idx}
    for m in METRICS:
        raw = ea.get(m, [])
        arr = np.array([v if v is not None else np.nan for v in raw], dtype=np.float64)
        out[m] = arr
    return out


def collect_model_data(model_jsons: dict[str, Path]) -> dict:
    """
    Load all models and return:
      {
        'frame_idx': np.array,      # union of all frame indices as int64
        'models': {model_name: {metric: np.array (len=N, nan where missing)}}
      }
    Aligns every model to a common frame-index axis.
    """
    per_model_raw = {}
    all_fidx_sets = []
    for name, path in model_jsons.items():
        raw = load_per_frame_data(path)
        per_model_raw[name] = raw
        valid_mask = ~np.isnan(raw[METRICS[0]])
        all_fidx_sets.append(set(raw['frame_idx'][valid_mask].tolist()))

    # common frames: present and non-null in every model (use first metric as proxy)
    common_fidx = all_fidx_sets[0]
    for s in all_fidx_sets[1:]:
        common_fidx = common_fidx & s
    common_fidx = np.array(sorted(common_fidx), dtype=np.int64)

    models_aligned = {}
    for name, raw in per_model_raw.items():
        # build lookup: frame_idx -> position in raw arrays
        idx_to_pos = {int(fi): pos for pos, fi in enumerate(raw['frame_idx'])}
        positions = np.array([idx_to_pos[fi] for fi in common_fidx], dtype=np.int64)
        models_aligned[name] = {
            m: raw[m][positions] for m in METRICS
        }

    return {
        'frame_idx': common_fidx,
        'models': models_aligned,
    }


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def worst_frames(values: np.ndarray, threshold: float) -> np.ndarray:
    """Return boolean mask of frames in the top `threshold` fraction by error."""
    cutoff = np.nanpercentile(values, (1.0 - threshold) * 100)
    return values >= cutoff


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard similarity between two boolean arrays."""
    inter = np.sum(a & b)
    union = np.sum(a | b)
    return float(inter) / float(union) if union > 0 else 1.0


def compute_jaccard_matrix(model_names: list[str], bad_masks: dict[str, np.ndarray]) -> np.ndarray:
    n = len(model_names)
    mat = np.zeros((n, n))
    for i, mi in enumerate(model_names):
        for j, mj in enumerate(model_names):
            mat[i, j] = jaccard(bad_masks[mi], bad_masks[mj])
    return mat


def compute_consensus(model_names: list[str], bad_masks: dict[str, np.ndarray]) -> np.ndarray:
    """Per-frame count of how many models flag it as bad."""
    stacked = np.stack([bad_masks[n].astype(np.int32) for n in model_names], axis=0)
    return stacked.sum(axis=0)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

JACCARD_CMAP = LinearSegmentedColormap.from_list(
    'jaccard', ['#ffffff', '#2166ac'], N=256
)


def _cluster_order(mat: np.ndarray) -> list[int]:
    """Return leaf order from hierarchical clustering of a similarity matrix."""
    n = mat.shape[0]
    if n <= 2:
        return list(range(n))
    dist = 1.0 - mat
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='average')
    return list(leaves_list(Z))


def _draw_dendrogram_axes(ax, mat: np.ndarray, model_names: list[str], order: list[int]):
    """Draw a simple dendrogram on ax (top of heatmap)."""
    n = len(model_names)
    if n <= 2:
        ax.axis('off')
        return
    dist = 1.0 - mat
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method='average')
    dendrogram(
        Z,
        ax=ax,
        labels=[model_names[i] for i in range(n)],
        leaf_rotation=45,
        color_threshold=0,
        above_threshold_color='#555555',
        no_labels=True,
        link_color_func=lambda k: '#555555',
    )
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_jaccard_page(pdf: PdfPages, metric: str, model_names: list[str],
                      jac_mat: np.ndarray, threshold: float):
    """One PDF page: dendrogram (top) + annotated heatmap (bottom)."""
    n = len(model_names)
    order = _cluster_order(jac_mat)
    jac_ordered = jac_mat[np.ix_(order, order)]
    names_ordered = [model_names[i] for i in order]

    fig = plt.figure(figsize=(8, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 4], hspace=0.02)
    ax_dend = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])

    _draw_dendrogram_axes(ax_dend, jac_mat, model_names, order)

    im = ax_heat.imshow(jac_ordered, cmap=JACCARD_CMAP, vmin=0, vmax=1, aspect='auto')
    ax_heat.set_xticks(range(n))
    ax_heat.set_xticklabels(names_ordered, rotation=45, ha='right', fontsize=11)
    ax_heat.set_yticks(range(n))
    ax_heat.set_yticklabels(names_ordered, fontsize=11)
    for i in range(n):
        for j in range(n):
            v = jac_ordered[i, j]
            ax_heat.text(j, i, f'{v:.2f}', ha='center', va='center',
                         fontsize=10, color='black' if v < 0.6 else 'white')

    plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label='Jaccard similarity')
    label = METRIC_LABELS.get(metric, metric)
    fig.suptitle(
        f'Jaccard similarity of worst-{int(threshold*100)}% frames\n{label}',
        fontsize=13, y=0.99
    )
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def plot_consensus_page(pdf: PdfPages, metric: str, model_names: list[str],
                        consensus: np.ndarray, frame_idx: np.ndarray,
                        threshold: float, bad_masks: dict[str, np.ndarray]):
    """Two-panel page: consensus score histogram + per-frame strip."""
    n_models = len(model_names)
    label = METRIC_LABELS.get(metric, metric)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8),
                             gridspec_kw={'height_ratios': [2, 1]})

    # top: histogram of consensus scores (0 … n_models)
    ax = axes[0]
    bins = np.arange(-0.5, n_models + 1.5, 1.0)
    counts, _ = np.histogram(consensus, bins=bins)
    bar_colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, n_models + 1))
    ax.bar(range(n_models + 1), counts, color=bar_colors, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Number of models flagging frame as bad', fontsize=11)
    ax.set_ylabel('Number of frames', fontsize=11)
    ax.set_xticks(range(n_models + 1))
    ax.set_xticklabels([str(k) for k in range(n_models + 1)])
    ax.set_title(f'{label} — consensus score distribution\n(threshold: worst {int(threshold*100)}%)', fontsize=12)
    for x, c in enumerate(counts):
        if c > 0:
            ax.text(x, c + max(counts) * 0.01, str(c), ha='center', va='bottom', fontsize=9)

    # bottom: per-frame consensus timeline (downsampled if long)
    ax2 = axes[1]
    T = len(frame_idx)
    if T > 0:
        stride = max(1, T // 4000)
        t = frame_idx[::stride]
        c = consensus[::stride]
        ax2.fill_between(t, c, step='mid', alpha=0.7, color='#c0392b')
        ax2.set_xlim(frame_idx[0], frame_idx[-1])
    else:
        ax2.text(0.5, 0.5, 'No common frames', ha='center', va='center',
                 transform=ax2.transAxes, fontsize=12, color='gray')
    ax2.set_xlabel('Frame index', fontsize=11)
    ax2.set_ylabel('Consensus\nscore', fontsize=11)
    ax2.set_ylim(0, n_models + 0.2)
    ax2.set_yticks(range(n_models + 1))

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def plot_per_metric_error_traces(pdf: PdfPages, metric: str, model_names: list[str],
                                  frame_idx: np.ndarray,
                                  model_data: dict[str, dict[str, np.ndarray]],
                                  bad_masks: dict[str, np.ndarray],
                                  threshold: float):
    """Overlaid time-series of per-frame errors with worst-frame bands."""
    label = METRIC_LABELS.get(metric, metric)
    fig, ax = plt.subplots(figsize=(14, 5))
    T = len(frame_idx)
    if T == 0:
        ax.text(0.5, 0.5, 'No common frames across all models',
                ha='center', va='center', transform=ax.transAxes, fontsize=12, color='gray')
        ax.set_title(f'{label} — per-frame error traces (no common frames)', fontsize=12)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        return

    stride = max(1, T // 4000)
    t = frame_idx[::stride]

    for name in model_names:
        vals = model_data[name][metric][::stride]
        color = _model_color(name)
        ax.plot(t, vals, color=color, linewidth=0.8, alpha=0.85, label=name)

    # shade frames where ALL models agree it's bad
    all_bad = np.ones(T, dtype=bool)
    for name in model_names:
        all_bad &= bad_masks[name]
    for start, end in _contiguous_runs(all_bad):
        ax.axvspan(frame_idx[start], frame_idx[min(end, T - 1)],
                   alpha=0.15, color='red', linewidth=0)

    ax.set_xlabel('Frame index', fontsize=11)
    ax.set_ylabel(label, fontsize=11)
    ax.set_title(
        f'{label} — per-frame error traces\n(red bands: frames flagged bad by ALL models)',
        fontsize=12
    )
    ax.legend(fontsize=10, ncol=min(len(model_names), 5))
    ax.set_xlim(frame_idx[0], frame_idx[-1])
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def _contiguous_runs(mask: np.ndarray):
    """Yield (start, end) index pairs for contiguous True runs in mask."""
    in_run = False
    start = 0
    for i, v in enumerate(mask):
        if v and not in_run:
            start = i
            in_run = True
        elif not v and in_run:
            yield start, i
            in_run = False
    if in_run:
        yield start, len(mask)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_model_jsons(args) -> dict[str, Path]:
    model_jsons = {}
    if args.model_jsons:
        for item in args.model_jsons:
            if ':' not in item:
                print(f'ERROR: --model_jsons entries must be "model_name:path", got: {item}')
                sys.exit(1)
            name, path_str = item.split(':', 1)
            p = Path(path_str)
            if not p.exists():
                print(f'ERROR: JSON not found: {p}')
                sys.exit(1)
            model_jsons[name.strip()] = p
    elif args.data_dir:
        data_dir = Path(args.data_dir)
        for p in sorted(data_dir.glob('*_error_analysis_dict.json')):
            name = p.name.replace('_error_analysis_dict.json', '')
            model_jsons[name] = p
        if not model_jsons:
            # also try plain error_analysis_dict.json inside model-named subdirs
            for subdir in sorted(data_dir.iterdir()):
                if subdir.is_dir():
                    candidate = subdir / 'error_analysis_dict.json'
                    if candidate.exists():
                        model_jsons[subdir.name] = candidate
    if not model_jsons:
        print('ERROR: no model JSON files found. Use --model_jsons or --data_dir.')
        sys.exit(1)
    return model_jsons


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        '--model_jsons', nargs='+', metavar='MODEL:PATH',
        help='Explicit JSON files: "model_name:/path/to/error_analysis_dict.json"'
    )
    src.add_argument(
        '--data_dir', metavar='DIR',
        help='Directory containing {model}_error_analysis_dict.json files '
             '(or model-named subdirectories each with error_analysis_dict.json)'
    )
    parser.add_argument('--output_dir', required=True, metavar='DIR',
                        help='Directory for output PDFs and JSON')
    parser.add_argument('--threshold', type=float, default=0.10,
                        help='Fraction of worst frames to flag per model (default: 0.10 = 10%%)')
    parser.add_argument('--session', default='', metavar='NAME',
                        help='Session label used in plot titles')
    args = parser.parse_args()

    model_jsons = build_model_jsons(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    threshold = args.threshold

    print(f'Models: {list(model_jsons.keys())}')
    print(f'Loading and aligning frames ...')
    data = collect_model_data(model_jsons)
    frame_idx = data['frame_idx']
    model_data = data['models']
    model_names = sorted(model_data.keys())
    N = len(frame_idx)
    n_bad = max(1, int(np.round(N * threshold)))
    print(f'Common frames: {N:,}  |  worst-{int(threshold*100)}% = {n_bad:,} frames per model')
    if N == 0:
        print('WARNING: No common frames found across all models. '
              'Check that error_analysis_dict.json files are from the same session '
              'and that temporal alignment produced overlapping valid frames.')
        print('Per-model valid frame counts:')
        for name, path in model_jsons.items():
            with open(path) as f:
                d = json.load(f)
            ef = d.get('errors_fused', {})
            fi = np.array(ef.get('frame_idx', []), dtype=np.int64)
            v0 = np.array([x if x is not None else np.nan
                           for x in ef.get('trans_l2_mean', [])], dtype=np.float64)
            nv = int((~np.isnan(v0)).sum())
            print(f'  {name}: {nv}/{len(fi)} valid frames, range {fi[0] if len(fi)>0 else "N/A"}..{fi[-1] if len(fi)>0 else "N/A"}')
        print('Proceeding with empty-frame plots (PDFs will note absence of common frames).')

    results = {
        'session': args.session,
        'threshold': threshold,
        'n_common_frames': N,
        'n_bad_frames_per_model': n_bad,
        'model_names': model_names,
        'frame_idx': frame_idx.tolist(),
        'metrics': {},
    }

    jac_pdf_path = out_dir / 'jaccard_heatmaps.pdf'
    cons_pdf_path = out_dir / 'consensus_score.pdf'
    traces_pdf_path = out_dir / 'error_traces.pdf'

    with (PdfPages(jac_pdf_path) as pdf_jac,
          PdfPages(cons_pdf_path) as pdf_cons,
          PdfPages(traces_pdf_path) as pdf_traces):

        for metric in METRICS:
            print(f'\n[{METRIC_LABELS[metric]}]')

            # extract per-model values restricted to common frames
            values = {name: model_data[name][metric] for name in model_names}

            # sanity: no nans expected since we restricted to non-null common frames
            for name, v in values.items():
                n_nan = int(np.isnan(v).sum())
                if n_nan:
                    print(f'  WARNING: {name} has {n_nan} NaN values in common frames for {metric}')

            bad_masks = {
                name: worst_frames(values[name], threshold) for name in model_names
            }
            n_flagged = {name: int(bad_masks[name].sum()) for name in model_names}
            print(f'  Flagged (bad): { {n: v for n, v in n_flagged.items()} }')

            jac_mat = compute_jaccard_matrix(model_names, bad_masks)
            consensus = compute_consensus(model_names, bad_masks)

            # print Jaccard matrix
            print(f'  Jaccard matrix:')
            header = '          ' + '  '.join(f'{n:>10}' for n in model_names)
            print(f'  {header}')
            for i, mi in enumerate(model_names):
                row = '  '.join(f'{jac_mat[i, j]:10.3f}' for j in range(len(model_names)))
                print(f'  {mi:>10}  {row}')

            n_universal = int((consensus == len(model_names)).sum())
            print(f'  Frames flagged by ALL {len(model_names)} models: {n_universal:,}')

            # store in results
            results['metrics'][metric] = {
                'jaccard_matrix': jac_mat.tolist(),
                'consensus_score': consensus.tolist(),
                'n_flagged_per_model': n_flagged,
                'n_universally_bad': n_universal,
                'universally_bad_frame_indices': frame_idx[consensus == len(model_names)].tolist(),
            }

            # plots
            plot_jaccard_page(pdf_jac, metric, model_names, jac_mat, threshold)
            plot_consensus_page(pdf_cons, metric, model_names, consensus,
                                frame_idx, threshold, bad_masks)
            plot_per_metric_error_traces(pdf_traces, metric, model_names,
                                          frame_idx, model_data, bad_masks, threshold)

    out_json = out_dir / 'worst_frame_consensus.json'
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)

    print(f'\nOutputs:')
    print(f'  {jac_pdf_path}')
    print(f'  {cons_pdf_path}')
    print(f'  {traces_pdf_path}')
    print(f'  {out_json}')


if __name__ == '__main__':
    main()

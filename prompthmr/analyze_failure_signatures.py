"""
Frame-property analysis: WHY do models fail on the same frames?

Loads scene features from a world4d_fused.pkl and correlates them with model
failure patterns from worst_frame_consensus.json.

World4d scene features:
  motion_mag      - mean inter-frame centroid velocity (m/frame)
  acceleration    - change in velocity (2nd derivative of position, m/frame^2)
  n_people        - number of tracked persons
  mean_depth      - mean Y-coordinate of persons (depth into court, m)
  mean_height     - mean Z-coordinate (height above court, m)
  camera_dist     - Euclidean distance from camera to mean person position (m)
  pose_spread     - std of joint positions relative to centroid (articulation, m)

Detection features (from per-model error_analysis_dict.json):
  detection_rate  - fraction of models with a cross-view match (occlusion proxy)
  err_vol_M       - per-model: |Δerror| frame-to-frame (instability proxy)

Image features (optional, requires --video_path):
  frame_blur      - Laplacian variance of grayscale frame (sharpness proxy)
  motion_blur     - mean |pixel_diff| between consecutive frames (motion blur)

Analysis:
  1. Spearman r: each feature × D(f) consensus score
  2. Per-model Spearman r: feature × y_i(f) binary failure label
  3. Logistic regression per model → standardised coefficients (failure signature)
  4. Feature distributions: D=0 (easy) vs D=n_models (universally hard)
  5. Frame gallery: worst/best/model-specific frame samples with per-model annotations

Usage:
    python analyze_failure_signatures.py \\
        --data_dir       /path/to/Error_analysis_0123_sample \\
        --consensus_json /path/to/worst_frame_consensus.json \\
        --world4d_pkl    /path/to/genmo_world4d_fused.pkl \\
        --output_dir     /path/to/output \\
        --metric         trans_l2_mean \\
        --video_path     /path/to/E_01.MOV          # optional, enables image features
        --calib_json     /path/to/calibration.json  # optional, enables pose projection
"""
import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
METRICS = ['trans_l2_mean', 'pose_l2_mean', 'pose_l2_procrustes_mean', 'mpjpe_mean']
METRIC_LABELS = {
    'trans_l2_mean':           'Translation L2',
    'pose_l2_mean':            'Pose L2',
    'pose_l2_procrustes_mean': 'Pose L2 (Procrustes)',
    'mpjpe_mean':              'MPJPE',
}
MODEL_COLORS = {
    'prompthmr': '#9ebfe2', 'wham': '#d38d78',
    'gvhmr': '#ff7f0e',    'tram': '#e0bd72',
    'genmo': '#b4c4ad',
}
_COLOR_FALLBACK = '#4a4036'

SKELETON_PAIRS = [   # SMPL-24 body joint pairs for overlay
    (0,1),(0,2),(1,4),(2,5),(4,7),(5,8),(7,10),(8,11),
    (0,3),(3,6),(6,9),(9,12),(12,15),(12,13),(12,14),
    (13,16),(14,17),(16,18),(17,19),(18,20),(19,21),
]


# ---------------------------------------------------------------------------
# World4d feature extraction
# ---------------------------------------------------------------------------

def extract_world4d_features(world4d_path: Path, frame_ids: np.ndarray) -> dict:
    """
    Returns dict with one array per feature, aligned to frame_ids.
    All arrays have shape (N,).
    """
    print(f"Loading world4d from {world4d_path} ...")
    try:
        import joblib
        w4d = joblib.load(world4d_path)
    except Exception as e:
        print(f"  WARNING: Could not load world4d ({e}). Scene features will be NaN.")
        nan = np.full(len(frame_ids), np.nan)
        return {k: nan.copy() for k in
                ['motion_mag', 'acceleration', 'n_people',
                 'mean_depth', 'mean_height', 'camera_dist', 'pose_spread']}

    print(f"  Loaded {len(w4d):,} frames.")

    def _to_np(x):
        if x is None:
            return None
        if hasattr(x, 'cpu'):
            return x.cpu().numpy()
        return np.asarray(x, dtype=np.float32)

    fmin = int(frame_ids[0]) - 2   # need 2 back for acceleration
    fmax = int(frame_ids[-1])

    trans_by_frame  = {}
    joints_by_frame = {}
    for fid in range(fmin, fmax + 1):
        v = w4d.get(fid)
        if v is None:
            continue
        tw = _to_np(v.get('trans_world'))
        if tw is not None and tw.ndim == 2 and tw.shape[0] > 0:
            trans_by_frame[fid] = tw            # (N_people, 3)
        jw = _to_np(v.get('joints_world'))
        if jw is not None and jw.ndim == 3 and jw.shape[0] > 0:
            joints_by_frame[fid] = jw           # (N_people, J, 3)

    n = len(frame_ids)
    motion_mag   = np.zeros(n,  dtype=np.float32)
    acceleration = np.zeros(n,  dtype=np.float32)
    n_people     = np.zeros(n,  dtype=np.float32)
    mean_depth   = np.full(n,   np.nan, dtype=np.float32)
    mean_height  = np.full(n,   np.nan, dtype=np.float32)
    camera_dist  = np.full(n,   np.nan, dtype=np.float32)
    pose_spread  = np.full(n,   np.nan, dtype=np.float32)

    prev_vel = {}   # fid → centroid velocity vector for acceleration

    for i, fid in enumerate(frame_ids):
        fid = int(fid)
        tw_cur = trans_by_frame.get(fid)
        if tw_cur is None:
            continue

        c_cur = tw_cur.mean(axis=0)       # (3,) centroid
        n_people[i]   = tw_cur.shape[0]
        mean_depth[i] = float(c_cur[1])  # Y = depth
        mean_height[i]= float(c_cur[2])  # Z = height
        camera_dist[i]= float(np.linalg.norm(c_cur))

        tw_prev = trans_by_frame.get(fid - 1)
        if tw_prev is not None:
            c_prev = tw_prev.mean(axis=0)
            vel = c_cur - c_prev
            motion_mag[i] = float(np.linalg.norm(vel))
            # acceleration = change in velocity
            tw_prev2 = trans_by_frame.get(fid - 2)
            if tw_prev2 is not None:
                c_prev2 = tw_prev2.mean(axis=0)
                vel_prev = c_prev - c_prev2
                acceleration[i] = float(np.linalg.norm(vel - vel_prev))

        jw_cur = joints_by_frame.get(fid)
        if jw_cur is not None:
            # pose_spread: std of joints relative to per-person centroid
            j_centered = jw_cur - jw_cur.mean(axis=1, keepdims=True)  # (P, J, 3)
            pose_spread[i] = float(np.std(j_centered))

    print(f"  Extracted world4d features for {n} frames.")
    return {
        'motion_mag':   motion_mag,
        'acceleration': acceleration,
        'n_people':     n_people,
        'mean_depth':   mean_depth,
        'mean_height':  mean_height,
        'camera_dist':  camera_dist,
        'pose_spread':  pose_spread,
    }


# ---------------------------------------------------------------------------
# Image-based feature extraction (optional)
# ---------------------------------------------------------------------------

def extract_image_features(video_path: Path, frame_ids: np.ndarray,
                            batch_size: int = 50) -> dict:
    """
    Extract per-frame image features using OpenCV.

    frame_blur   - Laplacian variance (higher = sharper / less motion-blurred)
    motion_blur  - mean absolute pixel difference to previous frame
    """
    try:
        import cv2
    except ImportError:
        print("  WARNING: cv2 not available. Image features will be NaN.")
        nan = np.full(len(frame_ids), np.nan)
        return {'frame_blur': nan.copy(), 'motion_blur': nan.copy()}

    print(f"Extracting image features from {video_path.name} ...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  WARNING: Cannot open video {video_path}. Image features will be NaN.")
        nan = np.full(len(frame_ids), np.nan)
        return {'frame_blur': nan.copy(), 'motion_blur': nan.copy()}

    n = len(frame_ids)
    frame_blur  = np.full(n, np.nan, dtype=np.float32)
    motion_blur = np.full(n, np.nan, dtype=np.float32)

    # Sort unique frames needed (plus prev frame for motion_blur)
    sorted_ids = np.sort(np.unique(frame_ids))
    needed_ids = set(sorted_ids.tolist()) | set((sorted_ids - 1).tolist())

    fid_to_gray = {}
    prev_fid = -9999

    for fid in sorted(needed_ids):
        if fid < 0:
            continue
        # Seek only if not consecutive
        if fid != prev_fid + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            prev_fid = fid
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fid_to_gray[fid] = gray.astype(np.float32)
        prev_fid = fid

    cap.release()

    fidx_to_pos = {int(fid): i for i, fid in enumerate(frame_ids)}
    for fid, gray in fid_to_gray.items():
        pos = fidx_to_pos.get(fid)
        if pos is None:
            continue
        # Laplacian variance (sharpness)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        frame_blur[pos] = float(np.var(lap))
        # Motion blur: pixel diff to previous frame
        prev_gray = fid_to_gray.get(fid - 1)
        if prev_gray is not None:
            motion_blur[pos] = float(np.mean(np.abs(gray - prev_gray)))

    print(f"  Image features done ({np.isfinite(frame_blur).sum()} valid frames).")
    return {'frame_blur': frame_blur, 'motion_blur': motion_blur}


# ---------------------------------------------------------------------------
# Per-model JSON feature extraction
# ---------------------------------------------------------------------------

def extract_json_features(model_jsons: dict, frame_ids: np.ndarray) -> dict:
    """
    Returns:
      model_feats[name]['has_match']      - (N,) float, 1 if cross-view match
      model_feats[name]['err_volatility'] - (N,) float, |Δtrans_l2_mean|
      scene_feats['detection_rate']       - (N,) float, mean has_match across models
    """
    fidx_arr = frame_ids.astype(np.int64)
    model_feats = {}
    all_has_match = []

    for name, path in model_jsons.items():
        with open(path) as f:
            d = json.load(f)
        ef = d.get('errors_fused', {})
        raw_idx = np.array(ef.get('frame_idx', []), dtype=np.int64)
        raw_hm  = ef.get('has_match', [])
        raw_err = np.array([v if v is not None else np.nan
                            for v in ef.get('trans_l2_mean', [])], dtype=np.float64)

        idx_to_hm  = {int(fi): int(hm) if hm is not None else 0
                      for fi, hm in zip(raw_idx, raw_hm)}
        idx_to_err = {int(fi): float(e) for fi, e in zip(raw_idx, raw_err)}

        has_match = np.array([idx_to_hm.get(int(fi), 0) for fi in fidx_arr],
                             dtype=np.float32)
        err_cur   = np.array([idx_to_err.get(int(fi), np.nan) for fi in fidx_arr])
        err_prev  = np.array([idx_to_err.get(int(fi) - 1, np.nan) for fi in fidx_arr])
        err_vol   = np.abs(err_cur - err_prev)

        model_feats[name] = {'has_match': has_match, 'err_volatility': err_vol}
        all_has_match.append(has_match)

    detection_rate = np.stack(all_has_match, axis=0).mean(axis=0) if all_has_match \
                     else np.full(len(frame_ids), np.nan)
    return model_feats, detection_rate


# ---------------------------------------------------------------------------
# Correlation & regression
# ---------------------------------------------------------------------------

def spearman_r(x: np.ndarray, y: np.ndarray):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 10:
        return np.nan, np.nan
    return stats.spearmanr(x[valid], y[valid])


def logistic_regression_coeffs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Standardised logistic regression; returns coeff vector."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        valid = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
        X_, y_ = X[valid], y[valid].astype(int)
        if y_.sum() < 5 or (len(y_) - y_.sum()) < 5:
            return np.full(X.shape[1], np.nan)
        Xs = StandardScaler().fit_transform(X_)
        lr = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced')
        lr.fit(Xs, y_)
        return lr.coef_[0]
    except Exception as e:
        print(f"    LogReg failed: {e}")
        return np.full(X.shape[1], np.nan)


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def build_model_jsons(args) -> dict:
    model_jsons = {}
    if args.model_jsons:
        for item in args.model_jsons:
            if ':' not in item:
                print(f'ERROR: --model_jsons entries must be "name:path", got: {item}')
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
            model_jsons[p.name.replace('_error_analysis_dict.json', '')] = p
    if not model_jsons:
        print('ERROR: no JSON files found. Use --model_jsons or --data_dir.')
        sys.exit(1)
    return model_jsons


def load_model_errors(model_jsons: dict, frame_ids: np.ndarray, metric: str) -> dict:
    """Load per-model error values for the given metric and frame_ids."""
    fidx_set = set(frame_ids.tolist())
    errors = {}
    for name, path in model_jsons.items():
        with open(path) as f:
            d = json.load(f)
        ef = d.get('errors_fused', {})
        raw_idx = np.array(ef.get('frame_idx', []), dtype=np.int64)
        raw_err = np.array([v if v is not None else np.nan
                            for v in ef.get(metric, [])], dtype=np.float64)
        idx_to_err = {int(fi): float(e) for fi, e in zip(raw_idx, raw_err)
                      if int(fi) in fidx_set}
        errors[name] = np.array([idx_to_err.get(int(fi), np.nan) for fi in frame_ids])
    return errors


def load_bad_masks(model_jsons: dict, frame_ids: np.ndarray,
                   threshold: float, metric: str) -> dict:
    """Binary failure labels per model using the specified metric."""
    model_errors = load_model_errors(model_jsons, frame_ids, metric)
    bad_masks = {}
    for name, errs in model_errors.items():
        cutoff = np.nanpercentile(errs, (1.0 - threshold) * 100)
        bad_masks[name] = (errs >= cutoff)
    return bad_masks


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _model_color(name):
    return MODEL_COLORS.get(name.lower(), _COLOR_FALLBACK)


def plot_feature_distributions(pdf, feature_name, feature_vals, consensus, model_names):
    n_models = len(model_names)
    easy_mask = (consensus == 0) & np.isfinite(feature_vals)
    hard_mask = (consensus == n_models) & np.isfinite(feature_vals)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax_hist, ax_box = axes

    n_easy, n_hard = easy_mask.sum(), hard_mask.sum()
    for vals, label, color, n in [
        (feature_vals[easy_mask], f'Easy (D=0, n={n_easy})', '#2ca02c', n_easy),
        (feature_vals[hard_mask], f'Hard (D={n_models}, n={n_hard})', '#d62728', n_hard),
    ]:
        if n > 0:
            ax_hist.hist(vals, bins=40, alpha=0.6, label=label, color=color,
                         density=True, edgecolor='none')
    ax_hist.set_xlabel(feature_name, fontsize=11)
    ax_hist.set_ylabel('Density', fontsize=11)
    ax_hist.set_title(f'{feature_name}: easy vs universally hard frames', fontsize=12)
    ax_hist.legend(fontsize=9)

    grouped, labels_box = [], []
    for d in range(n_models + 1):
        mask = (consensus == d) & np.isfinite(feature_vals)
        if mask.sum() >= 3:
            grouped.append(feature_vals[mask])
            labels_box.append(f'D={d}\n(n={mask.sum()})')
    if grouped:
        bp = ax_box.boxplot(grouped, patch_artist=True)
        cmap = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(grouped)))
        for patch, color in zip(bp['boxes'], cmap):
            patch.set_facecolor(color)
        ax_box.set_xticklabels(labels_box, fontsize=9)
        ax_box.set_xlabel('Consensus score D(f)', fontsize=11)
        ax_box.set_ylabel(feature_name, fontsize=11)
        ax_box.set_title(f'{feature_name} vs. consensus score', fontsize=12)

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def plot_correlation_heatmap(pdf, feature_names, model_names, corr_matrix,
                              consensus_corrs, title):
    n_feat = len(feature_names)
    all_cols = list(model_names) + ['D(f)']
    all_corrs = np.hstack([corr_matrix, consensus_corrs[:, None]])

    fig, ax = plt.subplots(figsize=(max(8, len(all_cols) * 1.3), max(4, n_feat * 0.7 + 2)))
    im = ax.imshow(all_corrs, cmap='RdBu', vmin=-0.5, vmax=0.5, aspect='auto')
    plt.colorbar(im, ax=ax, label='Spearman r', fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(all_cols)))
    ax.set_xticklabels(all_cols, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(feature_names, fontsize=10)
    for i in range(n_feat):
        for j in range(len(all_cols)):
            v = all_corrs[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8,
                        color='black' if abs(v) < 0.35 else 'white')
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def plot_logistic_signatures(pdf, feature_names, model_names, coeff_matrix):
    n_models = len(model_names)
    n_feat = len(feature_names)
    fig, axes = plt.subplots(1, n_models, figsize=(3.5 * n_models, 4), sharey=False)
    if n_models == 1:
        axes = [axes]
    for ax, name, coeffs in zip(axes, model_names, coeff_matrix):
        valid = np.isfinite(coeffs)
        colors = ['#d62728' if c > 0 else '#2ca02c' for c in coeffs]
        ax.barh(np.arange(n_feat)[valid], coeffs[valid],
                color=[colors[i] for i, v in enumerate(valid) if v],
                edgecolor='black', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_yticks(range(n_feat))
        ax.set_yticklabels(feature_names if ax == axes[0] else [''] * n_feat, fontsize=8)
        ax.set_title(name, fontsize=11, color=_model_color(name))
        ax.set_xlabel('Std. coeff.', fontsize=9)
    fig.suptitle('Logistic regression failure signatures\n(+red: increases failure risk)', fontsize=12)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def plot_scatter_feature_vs_error(pdf, feature_name, feature_vals, model_names,
                                   model_errors, n_downsample=3000):
    n_models = len(model_names)
    ncols = min(n_models, 3)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    for ax, name in zip(axes, model_names):
        y = model_errors[name]
        valid = np.isfinite(feature_vals) & np.isfinite(y)
        x_, y_ = feature_vals[valid], y[valid]
        if len(x_) > n_downsample:
            idx = np.random.choice(len(x_), n_downsample, replace=False)
            x_, y_ = x_[idx], y_[idx]
        r, p = spearman_r(x_, y_)
        ax.scatter(x_, y_, alpha=0.3, s=2, color=_model_color(name))
        ax.set_xlabel(feature_name, fontsize=9)
        ax.set_ylabel('Error', fontsize=9)
        ax.set_title(f'{name}  (r={r:.2f}, p={p:.3g})', fontsize=10)
    for ax in axes[n_models:]:
        ax.set_visible(False)
    fig.suptitle(f'{feature_name} vs. per-model error', fontsize=12)
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Frame gallery
# ---------------------------------------------------------------------------

def _load_calib(calib_json: Path):
    """Return (K, R_w2c, t_w2c, dist_coeffs) as numpy arrays, or None."""
    if calib_json is None or not calib_json.exists():
        return None
    with open(calib_json) as f:
        c = json.load(f)
    K = np.array(c['K'], dtype=np.float64)
    R = np.array(c['R_w2c'], dtype=np.float64)
    t = np.array(c['t_w2c'], dtype=np.float64).reshape(3, 1)
    dist = np.array(c.get('dist_coeffs', [0, 0, 0, 0, 0]), dtype=np.float64)
    return K, R, t, dist


def _project_joints(joints_world: np.ndarray, K, R, t, dist) -> np.ndarray:
    """Project (J, 3) world joints onto image plane → (J, 2) pixel coords."""
    import cv2
    J = joints_world.shape[0]
    pts = joints_world.reshape(-1, 1, 3).astype(np.float64)
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(pts, rvec, t, K, dist)
    return proj.reshape(J, 2)


def _extract_frame(video_path: Path, frame_idx: int):
    """Return (H, W, 3) RGB numpy array for frame_idx, or None."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def build_frame_gallery(pdf, frame_ids, consensus, model_names, model_errors,
                         metric, video_path, world4d_path, calib_json,
                         n_per_category=6, session_label=''):
    """
    Creates PDF pages showing:
      - Universally hard frames (D = n_models)
      - Easy frames (D = 0)
      - For each model: frames where ONLY that model fails (D=1, y_i=1)

    Each frame cell shows:
      - The raw video frame (if video_path provided)
      - Per-model error values as a colour-coded table
      - Projected world4d joints (if world4d and calib available)
    """
    import cv2 as cv2_lib

    n_models = len(model_names)

    # Load calibration
    calib = _load_calib(calib_json) if calib_json else None

    # Load world4d for joint projection
    w4d = None
    if world4d_path and calib:
        try:
            import joblib
            w4d = joblib.load(world4d_path)
            print("  Loaded world4d for joint projection.")
        except Exception as e:
            print(f"  WARNING: Could not load world4d for gallery ({e}).")

    # Define categories
    categories = [('Universally hard (D=5)', consensus == n_models, '#d62728')]
    categories += [(f'Only {nm} fails', ((consensus == 1) & (model_errors[nm] >= np.nanpercentile(model_errors[nm], 90))), _model_color(nm))
                   for nm in model_names]
    categories += [('Easy for all (D=0)', consensus == 0, '#2ca02c')]

    for cat_label, mask, header_color in categories:
        candidate_indices = np.where(mask)[0]
        if len(candidate_indices) == 0:
            continue

        # Sample evenly across the time range
        if len(candidate_indices) > n_per_category:
            step = max(1, len(candidate_indices) // n_per_category)
            sel = candidate_indices[::step][:n_per_category]
        else:
            sel = candidate_indices

        ncols = min(len(sel), 3)
        nrows = (len(sel) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(6 * ncols, 5 * nrows + 1))
        if nrows * ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes[np.newaxis, :]
        elif ncols == 1:
            axes = axes[:, np.newaxis]

        fig.suptitle(f'{cat_label}\n{METRIC_LABELS.get(metric, metric)}  {session_label}',
                     fontsize=13, color=header_color, fontweight='bold')

        for plot_idx, sel_i in enumerate(sel):
            row, col = divmod(plot_idx, ncols)
            ax = axes[row, col]
            fid = int(frame_ids[sel_i])

            # Try to get the video frame
            img = None
            if video_path and video_path.exists():
                img = _extract_frame(video_path, fid)

            if img is not None:
                ax.imshow(img)
                ax.set_aspect('equal')

                # Overlay world4d joints if available
                if w4d is not None and calib is not None:
                    K, R, t_cam, dist = calib
                    frame_data = w4d.get(fid)
                    if frame_data is not None:
                        def _to_np(x):
                            if x is None: return None
                            if hasattr(x, 'cpu'): return x.cpu().numpy()
                            return np.asarray(x)
                        jw = _to_np(frame_data.get('joints_world'))
                        if jw is not None and jw.ndim == 3:
                            for person_joints in jw:  # (J, 3)
                                try:
                                    pts2d = _project_joints(person_joints, K, R, t_cam, dist)
                                    h, w_img = img.shape[:2]
                                    valid_pts = ((pts2d[:, 0] > 0) & (pts2d[:, 0] < w_img) &
                                                 (pts2d[:, 1] > 0) & (pts2d[:, 1] < h))
                                    for j0, j1 in SKELETON_PAIRS:
                                        if j0 < len(pts2d) and j1 < len(pts2d):
                                            if valid_pts[j0] and valid_pts[j1]:
                                                ax.plot([pts2d[j0, 0], pts2d[j1, 0]],
                                                         [pts2d[j0, 1], pts2d[j1, 1]],
                                                         'cyan', linewidth=1.0, alpha=0.7)
                                    valid_xy = pts2d[valid_pts]
                                    ax.scatter(valid_xy[:, 0], valid_xy[:, 1],
                                               c='yellow', s=8, zorder=5, alpha=0.8)
                                except Exception:
                                    pass
            else:
                ax.set_facecolor('#222222')
                ax.text(0.5, 0.5, f'frame {fid}\n(no video)',
                        ha='center', va='center', color='white',
                        transform=ax.transAxes, fontsize=10)

            ax.set_xticks([])
            ax.set_yticks([])

            # Per-model error annotation
            lines = [f'frame {fid}  D={int(consensus[sel_i])}']
            for nm in model_names:
                err = model_errors[nm][sel_i]
                flag = '✗' if (model_errors[nm][sel_i] >= np.nanpercentile(model_errors[nm], 90)) else '✓'
                lines.append(f'{nm[:7]:7s}: {err:.3f} {flag}' if np.isfinite(err) else f'{nm[:7]:7s}: N/A')
            ax.set_title('\n'.join(lines), fontsize=7, family='monospace',
                         loc='left', pad=2)

        # Hide unused axes
        for plot_idx in range(len(sel), nrows * ncols):
            row, col = divmod(plot_idx, ncols)
            axes[row, col].set_visible(False)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    print("  Frame gallery done.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--model_jsons', nargs='+', metavar='MODEL:PATH')
    src.add_argument('--data_dir', metavar='DIR',
                     help='Dir with {model}_error_analysis_dict.json files')
    parser.add_argument('--consensus_json', required=True,
                        help='worst_frame_consensus.json from analyze_worst_frame_consensus.py')
    parser.add_argument('--world4d_pkl', required=True,
                        help='world4d_fused.pkl used as scene descriptor')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--metric', default='trans_l2_mean', choices=METRICS)
    parser.add_argument('--threshold', type=float, default=0.10)
    parser.add_argument('--session', default='')
    # Optional extras
    parser.add_argument('--video_path', default=None,
                        help='Path to .MOV/.mp4 for image features + gallery frames')
    parser.add_argument('--calib_json', default=None,
                        help='Camera calibration JSON for joint projection in gallery')
    parser.add_argument('--gallery_n', type=int, default=6,
                        help='Frames per category in gallery (default 6)')
    args = parser.parse_args()

    model_jsons = build_model_jsons(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(args.video_path) if args.video_path else None
    calib_json = Path(args.calib_json) if args.calib_json else None

    # ── Load consensus ────────────────────────────────────────────────────
    print(f"Loading consensus from {args.consensus_json} ...")
    with open(args.consensus_json) as f:
        cons_data = json.load(f)

    model_names = sorted(cons_data.get('model_names', []))
    metric = args.metric
    mdata = cons_data['metrics'].get(metric, {})
    if not mdata:
        print(f"ERROR: metric '{metric}' not in consensus JSON. "
              f"Available: {list(cons_data['metrics'].keys())}")
        sys.exit(1)

    consensus = np.array(mdata['consensus_score'], dtype=np.int32)
    frame_ids = np.array(cons_data.get('frame_idx',
                          mdata.get('universally_bad_frame_indices', [])), dtype=np.int64)

    # Reconstruct frame_ids / consensus if not stored at top level
    if len(frame_ids) == 0 or len(frame_ids) != len(consensus):
        print("Reconstructing frame_idx from model JSONs ...")
        all_valid = []
        for nm, pth in model_jsons.items():
            with open(pth) as f:
                d = json.load(f)
            ef = d.get('errors_fused', {})
            fi = np.array(ef.get('frame_idx', []), dtype=np.int64)
            v  = np.array([x if x is not None else np.nan
                           for x in ef.get(metric, [])], dtype=np.float64)
            all_valid.append(set(fi[~np.isnan(v)].tolist()))
        common = all_valid[0]
        for s in all_valid[1:]:
            common &= s
        frame_ids = np.array(sorted(common), dtype=np.int64)

        sys.path.insert(0, str(Path(__file__).parent))
        from analyze_worst_frame_consensus import collect_model_data, worst_frames, compute_consensus
        data = collect_model_data(model_jsons)
        frames, model_data = data['frame_idx'], data['models']
        values   = {nm: model_data[nm][metric] for nm in sorted(model_data.keys())}
        bad_masks_tmp = {nm: worst_frames(values[nm], args.threshold) for nm in sorted(model_data.keys())}
        consensus  = compute_consensus(sorted(model_data.keys()), bad_masks_tmp)
        frame_ids  = frames
        model_names = sorted(model_data.keys())

    N = len(frame_ids)
    n_models = len(model_names)
    print(f"Common frames: {N:,}  |  metric: {metric}  |  models: {model_names}")

    # ── Extract features ──────────────────────────────────────────────────
    scene_feats = extract_world4d_features(Path(args.world4d_pkl), frame_ids)
    json_model_feats, detection_rate = extract_json_features(model_jsons, frame_ids)

    img_feats = {}
    if video_path:
        img_feats = extract_image_features(video_path, frame_ids)
    else:
        print("No --video_path provided; skipping image features.")

    # ── Build feature matrix ──────────────────────────────────────────────
    scene_feat_names = ['motion_mag', 'acceleration', 'n_people',
                        'mean_depth', 'mean_height', 'camera_dist', 'pose_spread',
                        'detection_rate']
    if img_feats:
        scene_feat_names += ['frame_blur', 'motion_blur']
    vol_feat_names = [f'err_vol_{nm}' for nm in model_names]
    all_feat_names = scene_feat_names + vol_feat_names

    feat_arrays = ([scene_feats[fn] for fn in
                    ['motion_mag', 'acceleration', 'n_people',
                     'mean_depth', 'mean_height', 'camera_dist', 'pose_spread']]
                   + [detection_rate]
                   + ([img_feats['frame_blur'], img_feats['motion_blur']] if img_feats else [])
                   + [json_model_feats[nm]['err_volatility'] for nm in model_names])
    feat_matrix = np.stack(feat_arrays, axis=1).astype(np.float32)  # (N, n_feat)

    # ── Load per-model errors (correct metric) ────────────────────────────
    print("Loading per-model errors ...")
    model_errors = load_model_errors(model_jsons, frame_ids, metric)
    bad_masks    = load_bad_masks(model_jsons, frame_ids, args.threshold, metric)

    # ── Correlations ──────────────────────────────────────────────────────
    print("Computing Spearman correlations ...")
    n_feat = len(all_feat_names)
    consensus_corrs = np.array(
        [spearman_r(feat_matrix[:, fi], consensus.astype(float))[0]
         for fi in range(n_feat)])
    model_corr_matrix = np.zeros((n_feat, n_models))
    for fi in range(n_feat):
        for mi, nm in enumerate(model_names):
            y_i = bad_masks[nm].astype(float)
            model_corr_matrix[fi, mi] = spearman_r(feat_matrix[:, fi], y_i)[0]

    # ── Logistic regression ───────────────────────────────────────────────
    print("Fitting logistic regressions ...")
    coeff_matrix = np.zeros((n_models, n_feat))
    for mi, nm in enumerate(model_names):
        coeff_matrix[mi] = logistic_regression_coeffs(feat_matrix, bad_masks[nm].astype(float))

    # ── Print summary ─────────────────────────────────────────────────────
    label = METRIC_LABELS.get(metric, metric)
    print(f"\n{'='*65}")
    print(f"Feature correlations with D(f) consensus  [{label}]")
    print(f"{'='*65}")
    for fn, r in zip(all_feat_names, consensus_corrs):
        if np.isfinite(r):
            print(f"  {fn:25s}  r={r:+.3f}")

    # ── PDF output ────────────────────────────────────────────────────────
    session_str = f"[{args.session}]" if args.session else ''
    pdf_path = out_dir / f'failure_signatures_{metric}.pdf'

    with PdfPages(pdf_path) as pdf:
        # Correlation heatmap
        plot_correlation_heatmap(
            pdf, all_feat_names, model_names,
            model_corr_matrix, consensus_corrs,
            f'Spearman r: frame features × model failures\n{label}  {session_str}'
        )
        # Logistic signatures
        plot_logistic_signatures(pdf, all_feat_names, model_names, coeff_matrix)

        # Feature distributions (scene features only, not volatility)
        for fn in scene_feat_names:
            fi = all_feat_names.index(fn)
            fv = feat_matrix[:, fi]
            if np.isfinite(fv).sum() < 10:
                continue
            plot_feature_distributions(pdf, fn, fv, consensus, model_names)

        # Scatter: scene feature vs. per-model error
        for fn in ['motion_mag', 'camera_dist', 'mean_depth', 'pose_spread',
                   'detection_rate'] + (['frame_blur'] if img_feats else []):
            if fn not in all_feat_names:
                continue
            fi = all_feat_names.index(fn)
            fv = feat_matrix[:, fi]
            if np.isfinite(fv).sum() < 10:
                continue
            plot_scatter_feature_vs_error(pdf, fn, fv, model_names, model_errors)

        # Frame gallery
        build_frame_gallery(
            pdf, frame_ids, consensus, model_names, model_errors, metric,
            video_path, Path(args.world4d_pkl), calib_json,
            n_per_category=args.gallery_n, session_label=session_str
        )

    # ── Save JSON ─────────────────────────────────────────────────────────
    out_json = out_dir / f'failure_signatures_{metric}.json'
    result = {
        'session':               args.session,
        'metric':                metric,
        'n_frames':              N,
        'feature_names':         all_feat_names,
        'model_names':           model_names,
        'consensus_correlations': {fn: float(r)
                                   for fn, r in zip(all_feat_names, consensus_corrs)},
        'per_model_correlations': {
            nm: {fn: float(model_corr_matrix[fi, mi])
                 for fi, fn in enumerate(all_feat_names)}
            for mi, nm in enumerate(model_names)
        },
        'logistic_coefficients': {
            nm: {fn: float(coeff_matrix[mi, fi])
                 for fi, fn in enumerate(all_feat_names)}
            for mi, nm in enumerate(model_names)
        },
    }
    with open(out_json, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nOutputs:")
    print(f"  {pdf_path}")
    print(f"  {out_json}")


if __name__ == '__main__':
    main()

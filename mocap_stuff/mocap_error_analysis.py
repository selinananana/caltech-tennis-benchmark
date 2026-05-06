"""
Mocap Error Analysis: Compare fused pose estimates against mocap ground truth.

Usage:
    python mocap_error_analysis.py \
        --fused_world4d ../prompthmr/temp_frames/feb_16/multi_cam_fusion/world4d_fused.pkl \
        --mocap_world4d /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_2_world4d.pkl \
        --fps 120
"""

import os
import sys
import argparse
import numpy as np
import torch
import joblib
import tempfile
import subprocess
from tqdm import tqdm
import pdb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.world4d_utils import (
    combine_world4ds_with_time_offset,
    compute_frame_errors,
    procrustes_align_two_poses,
    extract_time_range_subset,
)
from utils.plots_and_pdf_analysis import (
    generate_summary_pdf_vector,
    create_text_figure,
    FIGURE_SIZE,
)
# from prompthmr.pipeline.gvhmr.hmr4d.utils.eval.eval_utils import (
#     batch_compute_similarity_transform_torch,
#     align_pcl,
# )
from eval_utils import align_pcl
from mocap_stuff.mocap_grid_visualizer import MocapGridVisualizer
from mocap_stuff.load_mocap_data import JOINT_NAMES, PELVIS_IDX

# Indices
FOOT_JOINT_IDXS = [11, 14, 19, 21, 22, 24]  # ankles, big_toes, heels
LEFT_HIP_IDX = JOINT_NAMES.index('left_hip')
RIGHT_HIP_IDX = JOINT_NAMES.index('right_hip')

def ms_to_time_str(ms_since_midnight):
    """Converts milliseconds since midnight to HH:MM:SS.mmm string."""
    if ms_since_midnight is None or np.isnan(ms_since_midnight):
        return "Unknown"
    
    ms = int(ms_since_midnight)
    hours = ms // (3600 * 1000)
    minutes = (ms % (3600 * 1000)) // (60 * 1000)
    seconds = (ms % (60 * 1000)) // 1000
    milliseconds = ms % 1000
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

def _to_numpy(x):
    """Convert tensor or array to numpy."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _draw_skeleton_nan_safe(ax, joints, valid_mask, skeleton_pairs, color, marker, linestyle):
    """Draw a skeleton on a 3D axis, skipping NaN/invalid joints.

    Args:
        joints: (25, 3) array (may contain NaN)
        valid_mask: (25,) bool array
        skeleton_pairs: list of (i, j) index pairs for bones
        color: matplotlib color
        marker: scatter marker style
        linestyle: line style for bones
    """
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if not valid_mask.any():
        return

    # Scatter valid joints only
    v_joints = joints[valid_mask]
    ax.scatter(v_joints[:, 0], v_joints[:, 1], v_joints[:, 2],
               c=color, s=3, marker=marker, depthshade=False, zorder=20)

    # Draw bones only where both endpoints are valid
    lines = []
    for (i, j) in skeleton_pairs:
        if i < 25 and j < 25 and valid_mask[i] and valid_mask[j]:
            lines.append([joints[i], joints[j]])

    if lines:
        lc = Line3DCollection(lines, colors=color, linewidths=1.2,
                              linestyles=linestyle, zorder=19)
        ax.add_collection(lc)


class HumanPoseError:
    """Modular error metrics for comparing predicted vs ground-truth human poses.

    Both inputs are world4d dicts. The class handles:
    - Temporal alignment by timestamp (with offset search)
    - NaN/missing joint filtering
    - Per-frame and aggregate metric computation
    - Plot generation and PDF/MP4 output
    """

    def __init__(self, pred_world4d, gt_world4d, fps=120, pid=0):
        """
        Args:
            pred_world4d: Fused pose estimate world4d dict
            gt_world4d: Mocap ground truth world4d dict
            fps: Frame rate (used for acceleration/jitter scaling)
            pid: Person ID to evaluate (default 0)
        """
        self.pred_w4d = pred_world4d
        self.gt_w4d = gt_world4d
        self.fps = fps
        self.pid = pid

        # Will be populated after alignment
        self.pred_aligned = None
        self.gt_aligned = None
        self.best_offset = 0.0
        self.offset_curves = {}  # populated by find_optimal_offset

        # Will be populated after _build_tensors()
        self.pred_joints = None   # (F, 25, 3)
        self.gt_joints = None     # (F, 25, 3)
        self.pred_trans = None    # (F, 3)
        self.gt_trans = None      # (F, 3)
        self.valid_joint_mask = None  # (F, 25) bool
        self.timestamps = None    # (F,)
        self.frame_indices = None # (F,)
        self.n_frames = 0

        # Metric results
        self.metrics = {}

    # ------------------------------------------------------------------
    # Temporal alignment
    # ------------------------------------------------------------------

    def align_by_timestamp(self, time_offset=0.0):
        """Align pred and GT world4ds using a fixed time offset."""
        self.best_offset = time_offset
        self.pred_aligned, self.gt_aligned, _ = combine_world4ds_with_time_offset(
            self.pred_w4d, self.gt_w4d, time_offset
        )
        print(f"  Aligned: {len(self.pred_aligned)} pred frames, {len(self.gt_aligned)} GT frames")

    def find_optimal_offset(self, start_offset=-5000, end_offset=5000, offset_step=100,
                            chunk_size=1000, num_chunks=3):
        """Search for the best temporal offset by minimizing Procrustes error.

        Does coarse search then fine refinement.
        """
        print(f"\n[Temporal Alignment] Searching offsets {start_offset}..{end_offset} ms, step={offset_step} ms")

        coarse_offsets = np.arange(start_offset, end_offset + offset_step, offset_step)

        # Use a subset of frames for efficiency
        pred_keys = sorted(self.pred_w4d.keys())
        if not pred_keys:
            print("  No pred frames to align!")
            return

        max_key = max(pred_keys)
        all_chunk_starts = list(range(0, max_key, chunk_size))

        if num_chunks is not None and num_chunks < len(all_chunk_starts):
            indices = np.linspace(0, len(all_chunk_starts) - 1, num_chunks, dtype=int)
            chunk_starts = [all_chunk_starts[i] for i in indices]
        else:
            chunk_starts = all_chunk_starts

        print(f"  Testing {len(coarse_offsets)} offsets over {len(chunk_starts)} chunks...")

        # Coarse search
        coarse_best = []
        coarse_curves = []  # list of (offsets, means) per chunk
        for c_start in tqdm(chunk_starts, desc="Coarse offset search"):
            c_end = c_start + chunk_size
            valid_keys = [k for k in range(c_start, c_end) if k in self.pred_w4d]
            if not valid_keys:
                coarse_best.append(None)
                continue

            best_off, stats = self._optimize_chunk(c_start, c_end, coarse_offsets, valid_keys)
            coarse_best.append(best_off)
            coarse_curves.append((coarse_offsets.copy(), [s['mean'] for s in stats], c_start))

        # Median of valid coarse offsets
        valid_offsets = [o for o in coarse_best if o is not None]
        if not valid_offsets:
            print("  No valid offsets found, using 0")
            self.align_by_timestamp(0.0)
            return

        coarse_median = np.median(valid_offsets)
        print(f"  Coarse median offset: {coarse_median:.1f} ms")

        # Fine search around coarse median
        fine_range = offset_step
        fine_step = max(offset_step / 10.0, 1.0)
        fine_offsets = np.arange(coarse_median - fine_range, coarse_median + fine_range + fine_step, fine_step)

        fine_best = []
        fine_curves = []
        for c_start in tqdm(chunk_starts, desc="Fine offset search"):
            c_end = c_start + chunk_size
            valid_keys = [k for k in range(c_start, c_end) if k in self.pred_w4d]
            if not valid_keys:
                fine_best.append(None)
                continue
            best_off, stats = self._optimize_chunk(c_start, c_end, fine_offsets, valid_keys)
            fine_best.append(best_off)
            fine_curves.append((fine_offsets.copy(), [s['mean'] for s in stats], c_start))

        valid_fine = [o for o in fine_best if o is not None]
        self.best_offset = np.median(valid_fine) if valid_fine else coarse_median
        print(f"  Final offset: {self.best_offset:.1f} ms")

        # Store curves for plotting
        self.offset_curves = {
            'coarse': coarse_curves,
            'fine': fine_curves,
            'best_offset': self.best_offset,
        }

        self.align_by_timestamp(self.best_offset)

    def _optimize_chunk(self, chunk_start, chunk_end, offsets, valid_keys):
        """Find optimal offset for a single chunk."""
        if not valid_keys:
            return None, []

        t_start = self.pred_w4d[valid_keys[0]].get('global_timestamp', 0)
        t_end = self.pred_w4d[valid_keys[-1]].get('global_timestamp', 0) + 1.0

        max_offset_mag = max(abs(offsets[0]), abs(offsets[-1])) if len(offsets) > 0 else 500.0
        margin = max_offset_mag + 100.0

        w1_sub = extract_time_range_subset(self.pred_w4d, t_start, t_end, margin)
        w2_sub = extract_time_range_subset(self.gt_w4d, t_start, t_end, margin)

        stats_list = []
        for off in offsets:
            w1_aligned, w2_aligned, _ = combine_world4ds_with_time_offset(w1_sub, w2_sub, off)
            errs = []
            for k, frame in w1_aligned.items():
                t = frame.get('global_timestamp', 0)
                if t_start <= t <= t_end and k in w2_aligned:
                    result = self._frame_error_for_alignment(frame, w2_aligned[k])
                    if result is not None:
                        errs.append(result)

            if errs:
                stats_list.append({'mean': np.mean(errs)})
            else:
                stats_list.append({'mean': np.inf})
            del w1_aligned, w2_aligned

        means = [s['mean'] for s in stats_list]
        best_idx = np.argmin(means)
        return offsets[best_idx], stats_list

    def _frame_error_for_alignment(self, frame1, frame2):
        """Compute quick Procrustes error between two frames for offset search."""
        j1 = self._extract_joints_for_pid(frame1)
        j2 = self._extract_joints_for_pid(frame2)
        if j1 is None or j2 is None:
            return None

        # Find shared valid joints
        valid = ~(np.isnan(j1).any(axis=1) | np.isnan(j2).any(axis=1))
        if valid.sum() < 3:
            return None

        j1v, j2v = j1[valid], j2[valid]
        t1 = np.mean(j1v, axis=0)
        t2 = np.mean(j2v, axis=0)
        pa_j1, pa_j2, _, _ = procrustes_align_two_poses(j1v, j2v, t1, t2)
        return np.mean(np.linalg.norm(pa_j1 - pa_j2, axis=1))

    def _extract_joints_for_pid(self, frame):
        """Extract (25, 3) joints for target PID from a frame."""
        track_ids = frame.get('track_id', [])
        if len(track_ids) == 0:
            return None

        pids = _to_numpy(track_ids).astype(int) if hasattr(track_ids, '__len__') else np.array(track_ids).astype(int)
        if self.pid not in pids:
            return None

        idx = list(pids).index(self.pid)
        jw = frame.get('joints_world')
        if jw is None:
            # Fallback to 'joints' key (mocap or fused-mocap format)
            jw = frame.get('joints')
        if jw is None:
            return None

        joints = _to_numpy(jw)
        if joints.ndim == 3:
            return joints[idx]  # (25, 3)
        return None

    # ------------------------------------------------------------------
    # Build tensors from aligned world4ds
    # ------------------------------------------------------------------

    def build_tensors(self):
        """Extract matched (F, 25, 3) tensors from aligned world4ds."""
        if self.pred_aligned is None or self.gt_aligned is None:
            raise RuntimeError("Call align_by_timestamp() or find_optimal_offset() first.")

        shared = sorted(set(self.pred_aligned.keys()) & set(self.gt_aligned.keys()))
        print(f"  Shared frame indices: {len(shared)}")

        # Diagnostic: check what PIDs exist in each aligned dict
        pred_pids_seen = set()
        gt_pids_seen = set()
        for fidx in list(shared)[:100]:  # sample first 100
            pred_tids = self.pred_aligned[fidx].get('track_id', [])
            gt_tids = self.gt_aligned[fidx].get('track_id', [])
            pred_pids_seen.update(_to_numpy(pred_tids).astype(int).tolist() if hasattr(pred_tids, '__len__') and len(pred_tids) > 0 else [])
            gt_pids_seen.update(_to_numpy(gt_tids).astype(int).tolist() if hasattr(gt_tids, '__len__') and len(gt_tids) > 0 else [])
        print(f"  PIDs in pred (sample): {sorted(pred_pids_seen)}")
        print(f"  PIDs in GT (sample):   {sorted(gt_pids_seen)}")
        print(f"  Looking for PID: {self.pid}")

        pred_list, gt_list, trans_pred_list, trans_gt_list = [], [], [], []
        timestamps, frame_indices = [], []
        n_pred_fail, n_gt_fail = 0, 0

        for fidx in shared:
            j_pred = self._extract_joints_for_pid(self.pred_aligned[fidx])
            j_gt = self._extract_joints_for_pid(self.gt_aligned[fidx])

            if j_pred is None or j_gt is None:
                if j_pred is None:
                    n_pred_fail += 1
                if j_gt is None:
                    n_gt_fail += 1
                continue

            # Extract translations
            t_pred = self._extract_trans_for_pid(self.pred_aligned[fidx])
            t_gt = self._extract_trans_for_pid(self.gt_aligned[fidx])

            pred_list.append(j_pred)
            gt_list.append(j_gt)
            trans_pred_list.append(t_pred)
            trans_gt_list.append(t_gt)
            timestamps.append(self.pred_aligned[fidx].get('global_timestamp', fidx))
            frame_indices.append(fidx)

        if not pred_list:
            print(f"  WARNING: No matched frames found!")
            print(f"    pred extraction failed: {n_pred_fail}/{len(shared)} frames")
            print(f"    GT extraction failed:   {n_gt_fail}/{len(shared)} frames")
            self.n_frames = 0
            return

        self.pred_joints = np.stack(pred_list)    # (F, 25, 3)
        self.gt_joints = np.stack(gt_list)        # (F, 25, 3)
        self.pred_trans = np.stack(trans_pred_list)  # (F, 3)
        self.gt_trans = np.stack(trans_gt_list)    # (F, 3)
        self.timestamps = np.array(timestamps)
        self.frame_indices = np.array(frame_indices)
        self.n_frames = len(pred_list)

        # Valid joint mask: non-NaN in BOTH pred and GT
        pred_valid = ~np.isnan(self.pred_joints).any(axis=2)  # (F, 25)
        gt_valid = ~np.isnan(self.gt_joints).any(axis=2)
        self.valid_joint_mask = pred_valid & gt_valid

        n_valid_per_frame = self.valid_joint_mask.sum(axis=1)
        print(f"  Built tensors: {self.n_frames} frames, "
              f"avg {n_valid_per_frame.mean():.1f} valid joints/frame")

    def _extract_trans_for_pid(self, frame):
        """Extract (3,) translation for target PID."""
        track_ids = frame.get('track_id', [])
        if len(track_ids) == 0:
            return np.full(3, np.nan)

        pids = _to_numpy(track_ids).astype(int) if hasattr(track_ids, '__len__') else np.array(track_ids).astype(int)
        if self.pid not in pids:
            return np.full(3, np.nan)

        idx = list(pids).index(self.pid)
        tw = frame.get('trans_world')
        if tw is None:
            tw = frame.get('trans')
        if tw is None:
            # Fallback: use pelvis joint
            jw = frame.get('joints_world', frame.get('joints'))
            if jw is not None:
                j = _to_numpy(jw)
                if j.ndim == 3:
                    return j[idx, PELVIS_IDX]
            return np.full(3, np.nan)

        t = _to_numpy(tw)
        if t.ndim == 2:
            return t[idx]
        return t

    # ------------------------------------------------------------------
    # Metric computations
    # ------------------------------------------------------------------

    def compute_mpjpe(self):
        """Pelvis-aligned Mean Per Joint Position Error (mm).

        Centers both pred and GT by their pelvis before computing L2.
        Returns (F,) array.
        """
        result = np.full(self.n_frames, np.nan)
        for i in range(self.n_frames):
            valid = self.valid_joint_mask[i]
            if valid.sum() < 1:
                continue

            pred = self.pred_joints[i, valid].copy()
            gt = self.gt_joints[i, valid].copy()

            # Pelvis-align: subtract mean (approximates pelvis centering)
            pred -= pred.mean(axis=0)
            gt -= gt.mean(axis=0)

            result[i] = np.mean(np.linalg.norm(pred - gt, axis=1)) * 1000.0  # mm
        self.metrics['mpjpe'] = result
        return result

    def compute_pa_mpjpe(self):
        """Procrustes-Aligned MPJPE (mm).

        Per-frame Procrustes alignment (rotation + translation, no scale).
        Returns (F,) array.
        """
        result = np.full(self.n_frames, np.nan)
        for i in range(self.n_frames):
            valid = self.valid_joint_mask[i]
            if valid.sum() < 3:
                continue

            pred = self.pred_joints[i, valid].copy()
            gt = self.gt_joints[i, valid].copy()
            t_pred = pred.mean(axis=0)
            t_gt = gt.mean(axis=0)

            pa_pred, pa_gt, _, _ = procrustes_align_two_poses(pred, gt, t_pred, t_gt)
            result[i] = np.mean(np.linalg.norm(pa_pred - pa_gt, axis=1)) * 1000.0
        self.metrics['pa_mpjpe'] = result
        return result

    def compute_per_joint_l2(self):
        """Per-joint L2 error (mm). Returns (F, 25) array, NaN for missing."""
        result = np.full((self.n_frames, 25), np.nan)
        for i in range(self.n_frames):
            valid = self.valid_joint_mask[i]
            if not valid.any():
                continue
            diff = self.pred_joints[i, valid] - self.gt_joints[i, valid]
            result[i, valid] = np.linalg.norm(diff, axis=1) * 1000.0
        self.metrics['per_joint_l2'] = result
        return result

    def compute_accel(self):
        """Acceleration error (mm/s²).

        Measures difference in second-order finite differences between pred and GT.
        Returns (F-2,) array.
        """
        if self.n_frames < 3:
            self.metrics['accel'] = np.array([])
            return self.metrics['accel']

        dt = 1.0 / self.fps
        result = []
        result_frames = []

        for i in range(1, self.n_frames - 1):
            # Valid joints across triplet
            valid = (self.valid_joint_mask[i - 1] &
                     self.valid_joint_mask[i] &
                     self.valid_joint_mask[i + 1])
            if valid.sum() < 1:
                result.append(np.nan)
                result_frames.append(i)
                continue

            accel_pred = (self.pred_joints[i - 1, valid] -
                          2 * self.pred_joints[i, valid] +
                          self.pred_joints[i + 1, valid]) / (dt ** 2)
            accel_gt = (self.gt_joints[i - 1, valid] -
                        2 * self.gt_joints[i, valid] +
                        self.gt_joints[i + 1, valid]) / (dt ** 2)

            err = np.mean(np.linalg.norm(accel_pred - accel_gt, axis=1)) * 1000.0
            result.append(err)
            result_frames.append(i)

        self.metrics['accel'] = np.array(result)
        self.metrics['accel_frames'] = np.array(result_frames)
        return self.metrics['accel']

    def compute_w_mpjpe_100(self, chunk_length=100):
        """World-coordinate MPJPE over 100-frame segments (mm).

        Aligns pred to GT using first 2 frames of each chunk, then computes MPJPE.
        Returns (F,) array.
        """
        result = np.full(self.n_frames, np.nan)

        for start in range(0, self.n_frames, chunk_length):
            end = min(self.n_frames, start + chunk_length)

            # Get chunk data, filter to globally valid joints
            chunk_valid = self.valid_joint_mask[start:end]  # (C, 25)
            # Use joints valid across ALL frames in chunk
            all_valid = chunk_valid.all(axis=0)  # (25,)
            if all_valid.sum() < 3:
                continue

            pred_chunk = torch.tensor(self.pred_joints[start:end, :, :][:, all_valid, :], dtype=torch.float32)
            gt_chunk = torch.tensor(self.gt_joints[start:end, :, :][:, all_valid, :], dtype=torch.float32)

            # first_align: align using first 2 frames
            if pred_chunk.shape[0] < 2:
                continue
            s, R, t = align_pcl(
                gt_chunk[:2].reshape(1, -1, 3),
                pred_chunk[:2].reshape(1, -1, 3),
                fixed_scale=True,
            )
            aligned = torch.einsum("tij,tnj->tni", R, pred_chunk) + t[:, None]

            # Per-frame MPJPE
            per_frame = torch.sqrt(((gt_chunk - aligned) ** 2).sum(dim=-1)).mean(dim=-1).numpy() * 1000.0
            result[start:end] = per_frame[:end - start]

        self.metrics['w_mpjpe_100'] = result
        return result

    def compute_wa_mpjpe_100(self, chunk_length=100):
        """World-coordinate Procrustes-Aligned MPJPE over 100-frame segments (mm).

        Global Procrustes alignment across the entire chunk.
        Returns (F,) array.
        """
        result = np.full(self.n_frames, np.nan)

        for start in range(0, self.n_frames, chunk_length):
            end = min(self.n_frames, start + chunk_length)

            chunk_valid = self.valid_joint_mask[start:end]
            all_valid = chunk_valid.all(axis=0)
            if all_valid.sum() < 3:
                continue

            pred_chunk = torch.tensor(self.pred_joints[start:end, :, :][:, all_valid, :], dtype=torch.float32)
            gt_chunk = torch.tensor(self.gt_joints[start:end, :, :][:, all_valid, :], dtype=torch.float32)

            # Global alignment across all frames in chunk
            s, R, t = align_pcl(
                gt_chunk.reshape(1, -1, 3),
                pred_chunk.reshape(1, -1, 3),
                fixed_scale=True,
            )
            aligned = torch.einsum("tij,tnj->tni", R, pred_chunk) + t[:, None]

            per_frame = torch.sqrt(((gt_chunk - aligned) ** 2).sum(dim=-1)).mean(dim=-1).numpy() * 1000.0
            result[start:end] = per_frame[:end - start]

        self.metrics['wa_mpjpe_100'] = result
        return result

    def compute_rte(self):
        """Root Translation Error (%).

        Normalized by GT trajectory displacement.
        Returns scalar percentage.
        """
        # Filter to frames where both translations are valid
        valid = ~(np.isnan(self.pred_trans).any(axis=1) | np.isnan(self.gt_trans).any(axis=1))
        if valid.sum() < 2:
            self.metrics['rte'] = np.nan
            return np.nan

        pred_t = torch.tensor(self.pred_trans[valid], dtype=torch.float32)
        gt_t = torch.tensor(self.gt_trans[valid], dtype=torch.float32)

        # Global alignment
        _, R, t = align_pcl(gt_t[None, :], pred_t[None, :], fixed_scale=True)
        pred_aligned = (torch.einsum("tij,tnj->tni", R, pred_t[None, :]) + t[None, :])[0]

        # Total displacement of GT
        disp = torch.norm(gt_t[1:] - gt_t[:-1], 2, dim=-1).sum()
        if disp < 1e-6:
            self.metrics['rte'] = np.nan
            return np.nan

        # Per-frame RTE
        rte_per_frame = torch.norm(gt_t - pred_aligned, 2, dim=-1)
        rte_pct = (rte_per_frame / disp).numpy() * 100.0

        self.metrics['rte'] = rte_pct
        self.metrics['rte_frames'] = np.where(valid)[0]
        return rte_pct

    def compute_jitter(self):
        """Jitter (jerk) of predicted poses.

        Measures rate of change of acceleration (third-order finite difference).
        Returns (F-3,) array.
        """
        if self.n_frames < 4:
            self.metrics['jitter'] = np.array([])
            return self.metrics['jitter']

        result = []
        result_frames = []

        dt = 1.0 / self.fps

        for i in range(1, self.n_frames - 2):
            valid = (self.valid_joint_mask[i - 1] &
                     self.valid_joint_mask[i] &
                     self.valid_joint_mask[i + 1] &
                     self.valid_joint_mask[i + 2])
            if valid.sum() < 1:
                result.append(np.nan)
                result_frames.append(i)
                continue

            # Jerk = third finite difference
            jerk = (self.pred_joints[i + 2, valid] -
                    3 * self.pred_joints[i + 1, valid] +
                    3 * self.pred_joints[i, valid] -
                    self.pred_joints[i - 1, valid]) * (self.fps ** 3)
            jitter_val = np.mean(np.linalg.norm(jerk, axis=1)) / 10.0  # same scale as eval_utils
            result.append(jitter_val)
            result_frames.append(i)

        self.metrics['jitter'] = np.array(result)
        self.metrics['jitter_frames'] = np.array(result_frames)
        return self.metrics['jitter']

    def compute_foot_sliding(self, contact_height_thr=0.05, contact_vel_thr=0.01):
        """Joint-based foot sliding error (mm).

        Contact is detected when GT foot z < contact_height_thr AND
        GT foot displacement < contact_vel_thr per frame.
        Sliding error = pred foot displacement during contact frames.

        Returns (N_contact,) array.
        """
        if self.n_frames < 2:
            self.metrics['foot_sliding'] = np.array([])
            return self.metrics['foot_sliding']

        gt_feet = self.gt_joints[:, FOOT_JOINT_IDXS, :]     # (F, 6, 3)
        pred_feet = self.pred_joints[:, FOOT_JOINT_IDXS, :]  # (F, 6, 3)

        # Check validity
        gt_valid = ~np.isnan(gt_feet).any(axis=2)   # (F, 6)
        pred_valid = ~np.isnan(pred_feet).any(axis=2)

        sliding_errors = []

        for f_idx in range(6):  # for each foot joint
            for i in range(self.n_frames - 1):
                if not (gt_valid[i, f_idx] and gt_valid[i + 1, f_idx] and
                        pred_valid[i, f_idx] and pred_valid[i + 1, f_idx]):
                    continue

                # Contact detection: GT foot close to ground AND slow
                gt_z = gt_feet[i, f_idx, 2]
                gt_disp = np.linalg.norm(gt_feet[i + 1, f_idx] - gt_feet[i, f_idx])

                if gt_z < contact_height_thr and gt_disp < contact_vel_thr:
                    pred_disp = np.linalg.norm(pred_feet[i + 1, f_idx] - pred_feet[i, f_idx])
                    sliding_errors.append(pred_disp * 1000.0)  # mm

        self.metrics['foot_sliding'] = np.array(sliding_errors)
        return self.metrics['foot_sliding']

    def compute_all_metrics(self):
        """Compute all metrics. Returns dict of results."""
        print("\n[Computing Metrics]")
        print(f"  MPJPE...")
        self.compute_mpjpe()
        print(f"    Mean: {np.nanmean(self.metrics['mpjpe']):.2f} mm")

        print(f"  PA-MPJPE...")
        self.compute_pa_mpjpe()
        print(f"    Mean: {np.nanmean(self.metrics['pa_mpjpe']):.2f} mm")

        print(f"  Per-joint L2...")
        self.compute_per_joint_l2()

        print(f"  Accel...")
        self.compute_accel()
        accel = self.metrics['accel']
        if len(accel) > 0:
            print(f"    Mean: {np.nanmean(accel):.2f} mm/s²")

        print(f"  W-MPJPE (100-frame)...")
        self.compute_w_mpjpe_100()
        print(f"    Mean: {np.nanmean(self.metrics['w_mpjpe_100']):.2f} mm")

        print(f"  WA-MPJPE (100-frame)...")
        self.compute_wa_mpjpe_100()
        print(f"    Mean: {np.nanmean(self.metrics['wa_mpjpe_100']):.2f} mm")

        print(f"  RTE...")
        self.compute_rte()
        rte = self.metrics.get('rte', np.nan)
        if isinstance(rte, np.ndarray):
            print(f"    Mean: {np.nanmean(rte):.4f} %")

        print(f"  Jitter...")
        self.compute_jitter()
        jitter = self.metrics['jitter']
        if len(jitter) > 0:
            print(f"    Mean: {np.nanmean(jitter):.2f}")

        print(f"  Foot Sliding...")
        self.compute_foot_sliding()
        fs = self.metrics['foot_sliding']
        if len(fs) > 0:
            print(f"    Mean: {np.nanmean(fs):.2f} mm ({len(fs)} contact frames)")

        return self.metrics

    # ------------------------------------------------------------------
    # Plot generation
    # ------------------------------------------------------------------

    def plot_offset_curves(self):
        """Plot the offset optimization error curves (coarse and fine)."""
        if not self.offset_curves:
            return []

        figures = []
        cmap = plt.cm.tab10

        for stage_key, stage_label in [('coarse', 'Coarse'), ('fine', 'Fine')]:
            curves = self.offset_curves.get(stage_key, [])
            if not curves:
                continue

            fig, ax = plt.subplots(figsize=FIGURE_SIZE)
            for ci, (offsets, means, chunk_start) in enumerate(curves):
                means_arr = np.array(means)
                finite = np.isfinite(means_arr)
                if finite.any():
                    ax.plot(offsets[finite], means_arr[finite], '-o', markersize=2,
                            color=cmap(ci % 10), label=f'Chunk {chunk_start}', alpha=0.8)

            best = self.offset_curves.get('best_offset', None)
            if best is not None:
                ax.axvline(best, color='red', linestyle='--', linewidth=2, label=f'Best: {best:.1f} ms')

            ax.set_title(f'{stage_label} Offset Search: Procrustes Error vs Offset', fontsize=14)
            ax.set_xlabel('Time Offset (ms)', fontsize=12)
            ax.set_ylabel('Mean Procrustes Error (m)', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            figures.append((f"{stage_label} Offset Curve", fig))

        return figures

    def generate_plots(self):
        """Generate all error analysis plots. Returns list of (title, fig) tuples."""
        figures = []

        # 0. Offset optimization curves (always available after find_optimal_offset)
        figures.extend(self.plot_offset_curves())

        # 1. Summary text page
        fig = self._make_summary_text()
        figures.append(("Summary", fig))

        # 2. Time series plots
        rel_time = (self.timestamps - self.timestamps[0]) / 1000.0 if self.n_frames > 0 else np.array([])

        for key, label, unit in [
            ('pa_mpjpe', 'PA-MPJPE', 'mm'),
            ('mpjpe', 'MPJPE (Pelvis-Aligned)', 'mm'),
            ('w_mpjpe_100', 'W-MPJPE (100-frame)', 'mm'),
            ('wa_mpjpe_100', 'WA-MPJPE (100-frame)', 'mm'),
        ]:
            if key in self.metrics:
                fig = self._plot_metric_vs_time(rel_time, self.metrics[key], f'{label} vs Time', f'{label} ({unit})')
                figures.append((label, fig))

        # Accel
        if 'accel' in self.metrics and len(self.metrics['accel']) > 0:
            accel_time = rel_time[self.metrics['accel_frames']] if 'accel_frames' in self.metrics else rel_time[1:-1]
            fig = self._plot_metric_vs_time(accel_time, self.metrics['accel'],
                                            'Acceleration Error vs Time', 'Accel Error (mm/s²)')
            figures.append(("Accel Error", fig))

        # RTE
        if 'rte' in self.metrics and isinstance(self.metrics['rte'], np.ndarray):
            rte_frames = self.metrics.get('rte_frames', np.arange(len(self.metrics['rte'])))
            rte_time = rel_time[rte_frames] if len(rte_frames) <= len(rel_time) else np.arange(len(self.metrics['rte']))
            fig = self._plot_metric_vs_time(rte_time, self.metrics['rte'],
                                            'Root Translation Error vs Time', 'RTE (%)')
            figures.append(("RTE", fig))

        # Jitter
        if 'jitter' in self.metrics and len(self.metrics['jitter']) > 0:
            jitter_time = rel_time[self.metrics['jitter_frames']] if 'jitter_frames' in self.metrics else rel_time[1:-2]
            fig = self._plot_metric_vs_time(jitter_time, self.metrics['jitter'],
                                            'Jitter vs Time', 'Jitter')
            figures.append(("Jitter", fig))

        # Per-joint L2 bar chart
        if 'per_joint_l2' in self.metrics:
            fig = self._plot_per_joint_bar()
            figures.append(("Per-Joint L2 Bar", fig))

            fig = self._plot_per_joint_time_series(rel_time)
            figures.append(("Per-Joint L2 vs Time", fig))

        # Foot sliding histogram
        if 'foot_sliding' in self.metrics and len(self.metrics['foot_sliding']) > 0:
            fig = self._plot_foot_sliding_hist()
            figures.append(("Foot Sliding", fig))

        return figures

    def _make_summary_text(self):
        """Create summary statistics text page."""
        lines = [f"Temporal offset: {self.best_offset:.1f} ms",
                 f"Matched frames: {self.n_frames}",
                 f"FPS: {self.fps}",
                 f"Evaluated PID: {self.pid}",
                 ""]

        for key, label, unit in [
            ('pa_mpjpe', 'PA-MPJPE', 'mm'),
            ('mpjpe', 'MPJPE', 'mm'),
            ('w_mpjpe_100', 'W-MPJPE (100)', 'mm'),
            ('wa_mpjpe_100', 'WA-MPJPE (100)', 'mm'),
            ('accel', 'Accel Error', 'mm/s²'),
            ('jitter', 'Jitter', ''),
        ]:
            vals = self.metrics.get(key, np.array([]))
            if isinstance(vals, np.ndarray) and len(vals) > 0:
                v = vals[~np.isnan(vals)]
                if len(v) > 0:
                    lines.append(f"{label}: {np.mean(v):.2f} ± {np.std(v):.2f} {unit} "
                                 f"(median: {np.median(v):.2f}, N={len(v)})")

        rte = self.metrics.get('rte', None)
        if isinstance(rte, np.ndarray) and len(rte) > 0:
            v = rte[~np.isnan(rte)]
            if len(v) > 0:
                lines.append(f"RTE: {np.mean(v):.4f} ± {np.std(v):.4f} %")

        fs = self.metrics.get('foot_sliding', np.array([]))
        if len(fs) > 0:
            lines.append(f"Foot Sliding: {np.mean(fs):.2f} ± {np.std(fs):.2f} mm "
                         f"({len(fs)} contact frames)")

        # Per-joint summary
        pj = self.metrics.get('per_joint_l2', None)
        if pj is not None:
            lines.append("")
            lines.append("Per-Joint Mean L2 (mm):")
            for j in range(25):
                col = pj[:, j]
                v = col[~np.isnan(col)]
                if len(v) > 0:
                    lines.append(f"  {JOINT_NAMES[j]:20s}: {np.mean(v):7.2f} ± {np.std(v):.2f}")

        body = "\n".join(lines)
        return create_text_figure("Mocap Error Analysis Summary", body)

    def _plot_metric_vs_time(self, times, values, title, ylabel):
        """Scatter plot of metric vs time with mean line."""
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        valid = ~np.isnan(values)

        if valid.any() and len(times) == len(values):
            ax.scatter(times[valid], values[valid], s=2, alpha=0.5, color='steelblue')
            mu = np.nanmean(values[valid])
            ax.axhline(mu, color='red', linestyle='--', label=f'Mean: {mu:.2f}')
            ax.legend(fontsize=12)

        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def _plot_per_joint_bar(self):
        """Bar chart of mean per-joint L2 error."""
        pj = self.metrics['per_joint_l2']  # (F, 25)
        means = np.nanmean(pj, axis=0)
        stds = np.nanstd(pj, axis=0)

        # Only show joints with data
        valid_joints = ~np.isnan(means)
        joint_idxs = np.where(valid_joints)[0]
        names = [JOINT_NAMES[j] for j in joint_idxs]

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        x = np.arange(len(names))
        ax.bar(x, means[joint_idxs], yerr=stds[joint_idxs], color='skyblue',
               edgecolor='steelblue', capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Mean L2 Error (mm)', fontsize=12)
        ax.set_title('Per-Joint L2 Error', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return fig

    def _plot_per_joint_time_series(self, rel_time):
        """Time series of per-joint L2 with one line per joint."""
        pj = self.metrics['per_joint_l2']  # (F, 25)

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        cmap = plt.cm.tab20
        plotted = 0
        for j in range(25):
            col = pj[:, j]
            valid = ~np.isnan(col)
            if valid.sum() < 2:
                continue
            ax.plot(rel_time[valid], col[valid], linewidth=0.8, alpha=0.7,
                    color=cmap(plotted % 20), label=JOINT_NAMES[j])
            plotted += 1

        ax.set_title('Per-Joint L2 Error vs Time', fontsize=14)
        ax.set_ylabel('L2 Error (mm)', fontsize=12)
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.grid(True, alpha=0.3)
        if plotted <= 15:
            ax.legend(fontsize=8, ncol=3, loc='upper right')
        plt.tight_layout()
        return fig

    def _plot_foot_sliding_hist(self):
        """Histogram of foot sliding errors."""
        fs = self.metrics['foot_sliding']
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        ax.hist(fs, bins=50, color='orange', edgecolor='darkorange', alpha=0.7)
        ax.axvline(np.mean(fs), color='red', linestyle='--', label=f'Mean: {np.mean(fs):.2f} mm')
        ax.axvline(np.median(fs), color='green', linestyle='--', label=f'Median: {np.median(fs):.2f} mm')
        ax.set_title(f'Foot Sliding Error Distribution ({len(fs)} contact frames)', fontsize=14)
        ax.set_xlabel('Sliding Distance (mm)', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # 3D Skeleton overlay visualization
    # ------------------------------------------------------------------

    def generate_skeleton_overlays(self, n_grid_frames=12):
        """Generate 3D skeleton overlay figures for PDF (grid of best/worst/sampled frames).

        Returns list of (title, fig) tuples.
        """
        if self.n_frames == 0:
            return []

        figures = []
        viz = MocapGridVisualizer()

        # Get best and worst frames by PA-MPJPE
        pa = self.metrics.get('pa_mpjpe', np.full(self.n_frames, np.nan))
        valid_mask = ~np.isnan(pa)
        if not valid_mask.any():
            return figures

        valid_indices = np.where(valid_mask)[0]
        sorted_by_err = valid_indices[np.argsort(pa[valid_indices])]

        n_best = min(4, len(sorted_by_err))
        n_worst = min(4, len(sorted_by_err))
        n_sample = min(n_grid_frames - n_best - n_worst, len(sorted_by_err))

        best_frames = sorted_by_err[:n_best].tolist()
        worst_frames = sorted_by_err[-n_worst:][::-1].tolist()

        # Evenly sample remaining
        if n_sample > 0 and len(sorted_by_err) > n_best + n_worst:
            middle = sorted_by_err[n_best:-n_worst] if n_worst > 0 else sorted_by_err[n_best:]
            sample_idxs = np.linspace(0, len(middle) - 1, n_sample, dtype=int)
            sample_frames = [middle[i] for i in sample_idxs]
        else:
            sample_frames = []

        all_display_frames = best_frames + sample_frames + worst_frames

        # Render grid pages (4 frames per page)
        frames_per_page = 4
        for page_start in range(0, len(all_display_frames), frames_per_page):
            page_frames = all_display_frames[page_start:page_start + frames_per_page]
            fig = self._render_skeleton_grid(viz, page_frames)
            page_num = page_start // frames_per_page + 1
            figures.append((f"Skeleton Overlay Page {page_num}", fig))

        return figures

    def _render_skeleton_grid(self, viz, frame_list):
        """Render a 2x2 grid of skeleton overlays."""
        n = len(frame_list)
        cols = 2
        rows = (n + cols - 1) // cols

        fig = plt.figure(figsize=FIGURE_SIZE)

        for idx, fi in enumerate(frame_list):
            ax = fig.add_subplot(rows, cols, idx + 1, projection='3d')
            ax.computed_zorder = False

            # Add grid
            ground_frame, grid_surface, white_lines = viz._get_grid_collections()
            ax.add_collection3d(ground_frame)
            ax.add_collection3d(grid_surface)
            ax.add_collection3d(white_lines)

            # Draw mocap GT (cyan) and fused pred (purple), filtering NaN
            gt_j = self.gt_joints[fi]
            pred_j = self.pred_joints[fi]
            gt_valid = ~np.isnan(gt_j).any(axis=1)
            pred_valid = ~np.isnan(pred_j).any(axis=1)

            _draw_skeleton_nan_safe(ax, gt_j, gt_valid, viz.skeleton_pairs, 'cyan', 'o', '-')
            _draw_skeleton_nan_safe(ax, pred_j, pred_valid, viz.skeleton_pairs, 'purple', 's', '--')

            # Set view limits on valid joints only
            all_valid_pts = []
            if gt_valid.any():
                all_valid_pts.append(gt_j[gt_valid])
            if pred_valid.any():
                all_valid_pts.append(pred_j[pred_valid])
            viz._set_view_limits_zoomed(ax, all_valid_pts, [], zoom_factor=2.0)

            pa_err = self.metrics.get('pa_mpjpe', np.full(self.n_frames, np.nan))
            err_str = f"{pa_err[fi]:.1f}mm" if not np.isnan(pa_err[fi]) else "N/A"
            ax.set_title(f"Frame {self.frame_indices[fi]} | PA-MPJPE: {err_str}", fontsize=10)

        fig.suptitle("Mocap (cyan) vs Fused (purple)", fontsize=14)
        plt.tight_layout()
        return fig

    def render_mp4(self, output_dir, filename="mocap_vs_fused.mp4", dpi=100, max_frames=None):
        """Render all frames as an MP4 video of mocap vs fused skeleton overlay."""
        if self.n_frames == 0:
            print("  No frames to render.")
            return None

        viz = MocapGridVisualizer()
        tmp_dir = tempfile.mkdtemp(prefix="mocap_overlay_")
        print(f"\n[Rendering MP4] {self.n_frames} frames to {tmp_dir}")

        n = min(self.n_frames, max_frames) if max_frames else self.n_frames

        for i in tqdm(range(n), desc="Rendering frames"):
            gt_j = self.gt_joints[i]
            pred_j = self.pred_joints[i]
            gt_valid = ~np.isnan(gt_j).any(axis=1)
            pred_valid = ~np.isnan(pred_j).any(axis=1)

            pa_err = self.metrics.get('pa_mpjpe', np.full(self.n_frames, np.nan))
            err_str = f"PA-MPJPE: {pa_err[i]:.1f}mm" if not np.isnan(pa_err[i]) else ""

            fig = plt.figure(figsize=(12, 8), dpi=dpi)
            ax = fig.add_subplot(111, projection='3d')
            ax.computed_zorder = False

            ground_frame, grid_surface, white_lines = viz._get_grid_collections()
            ax.add_collection3d(ground_frame)
            ax.add_collection3d(grid_surface)
            ax.add_collection3d(white_lines)

            _draw_skeleton_nan_safe(ax, gt_j, gt_valid, viz.skeleton_pairs, 'cyan', 'o', '-')
            _draw_skeleton_nan_safe(ax, pred_j, pred_valid, viz.skeleton_pairs, 'purple', 's', '--')

            all_pts = []
            if gt_valid.any():
                all_pts.append(gt_j[gt_valid])
            if pred_valid.any():
                all_pts.append(pred_j[pred_valid])
            viz._set_view_limits_zoomed(ax, all_pts, [], zoom_factor=2.0)

            title_str = f"Mocap vs Fused | Frame {self.frame_indices[i]} {err_str}"
            ax.set_title(title_str, fontsize=12)

            file_path = os.path.join(tmp_dir, f"frame_{i:06d}.png")
            plt.savefig(file_path, dpi=dpi)
            plt.close(fig)

        # Stitch with ffmpeg
        mp4_path = os.path.join(output_dir, filename)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(min(self.fps, 30)),  # cap at 30fps for video
            "-i", os.path.join(tmp_dir, "frame_%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            mp4_path,
        ]
        print(f"  Stitching MP4: {mp4_path}")
        try:
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
            print(f"  MP4 saved: {mp4_path}")
        except subprocess.CalledProcessError as e:
            print(f"  ffmpeg failed: {e.stderr.decode()[:500]}")
            mp4_path = None
        except FileNotFoundError:
            print("  ffmpeg not found, skipping MP4 generation")
            mp4_path = None

        # Cleanup tmp frames
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        return mp4_path

    # ------------------------------------------------------------------
    # Debug visualization (PID-agnostic, works even with 0 matched frames)
    # ------------------------------------------------------------------

    def render_debug_mp4(self, output_dir, filename="debug_mocap_vs_fused.mp4",
                         dpi=80, max_frames=500, subsample=1):
        """Render debug MP4 showing ALL people from both world4ds, regardless of PID.

        Uses the aligned dicts (pred_aligned, gt_aligned) if available,
        otherwise falls back to raw world4ds with no offset.
        """
        pred = self.pred_aligned if self.pred_aligned else self.pred_w4d
        gt = self.gt_aligned if self.gt_aligned else self.gt_w4d

        shared = sorted(set(pred.keys()) & set(gt.keys()))
        if not shared:
            print("  No shared frame indices for debug video.")
            return None

        shared = shared[::subsample]
        if max_frames and len(shared) > max_frames:
            indices = np.linspace(0, len(shared) - 1, max_frames, dtype=int)
            shared = [shared[i] for i in indices]

        viz = MocapGridVisualizer()
        tmp_dir = tempfile.mkdtemp(prefix="debug_overlay_")
        print(f"\n[Debug MP4] Rendering {len(shared)} frames to {tmp_dir}")

        for frame_num, fidx in enumerate(tqdm(shared, desc="Debug rendering")):
            pred_frame = pred[fidx]
            gt_frame = gt[fidx]

            fig = plt.figure(figsize=(14, 7), dpi=dpi)

            # --- Left: top-down court view (XY) ---
            ax_top = fig.add_subplot(1, 2, 1)
            ax_top.set_aspect('equal')
            ax_top.set_xlim(-2, 26)
            ax_top.set_ylim(-2, 13)
            ax_top.set_title("Top-Down (XY)", fontsize=10)
            ax_top.grid(True, alpha=0.3)

            # Draw all pred people (purple)
            pred_jw = _to_numpy(pred_frame.get('joints_world', np.array([])))
            if pred_jw.ndim == 3:
                for p in range(pred_jw.shape[0]):
                    valid = ~np.isnan(pred_jw[p]).any(axis=1)
                    if valid.any():
                        ax_top.scatter(pred_jw[p, valid, 0], pred_jw[p, valid, 1],
                                       s=8, color='purple', alpha=0.7, zorder=10)
                        # pelvis label
                        if not np.isnan(pred_jw[p, PELVIS_IDX]).any():
                            pid_label = ""
                            tids = pred_frame.get('track_id', [])
                            if hasattr(tids, '__len__') and p < len(tids):
                                pid_label = f"P{int(_to_numpy(tids)[p])}"
                            ax_top.annotate(pid_label, pred_jw[p, PELVIS_IDX, :2],
                                            fontsize=7, color='purple')

            # Draw all GT people (cyan)
            gt_jw = _to_numpy(gt_frame.get('joints_world', np.array([])))
            if gt_jw.ndim == 3:
                for p in range(gt_jw.shape[0]):
                    valid = ~np.isnan(gt_jw[p]).any(axis=1)
                    if valid.any():
                        ax_top.scatter(gt_jw[p, valid, 0], gt_jw[p, valid, 1],
                                       s=8, color='cyan', alpha=0.7, zorder=10)
                        if not np.isnan(gt_jw[p, PELVIS_IDX]).any():
                            pid_label = ""
                            tids = gt_frame.get('track_id', [])
                            if hasattr(tids, '__len__') and p < len(tids):
                                pid_label = f"M{int(_to_numpy(tids)[p])}"
                            ax_top.annotate(pid_label, gt_jw[p, PELVIS_IDX, :2],
                                            fontsize=7, color='teal')

            # --- Right: 3D view ---
            ax_3d = fig.add_subplot(1, 2, 2, projection='3d')
            ax_3d.computed_zorder = False

            ground_frame_coll, grid_surface, white_lines = viz._get_grid_collections()
            ax_3d.add_collection3d(ground_frame_coll)
            ax_3d.add_collection3d(grid_surface)
            ax_3d.add_collection3d(white_lines)

            all_pts = []
            if pred_jw.ndim == 3:
                for p in range(pred_jw.shape[0]):
                    valid = ~np.isnan(pred_jw[p]).any(axis=1)
                    _draw_skeleton_nan_safe(ax_3d, pred_jw[p], valid,
                                            viz.skeleton_pairs, 'purple', 's', '--')
                    if valid.any():
                        all_pts.append(pred_jw[p, valid])

            if gt_jw.ndim == 3:
                for p in range(gt_jw.shape[0]):
                    valid = ~np.isnan(gt_jw[p]).any(axis=1)
                    _draw_skeleton_nan_safe(ax_3d, gt_jw[p], valid,
                                            viz.skeleton_pairs, 'cyan', 'o', '-')
                    if valid.any():
                        all_pts.append(gt_jw[p, valid])

            if all_pts:
                viz._set_view_limits_zoomed(ax_3d, all_pts, [], zoom_factor=2.0)
            ax_3d.set_title("3D View", fontsize=10)

            # Suptitle with timestamp info
            pred_ts = pred_frame.get('global_timestamp', 0)
            gt_ts = gt_frame.get('global_timestamp', 0)
            fig.suptitle(
                f"Frame {fidx} | Pred: {ms_to_time_str(pred_ts)} | GT: {ms_to_time_str(gt_ts)} | "
                f"Offset: {self.best_offset:.0f}ms\n"
                f"Purple=Fused, Cyan=Mocap",
                fontsize=11
            )
            plt.tight_layout()

            file_path = os.path.join(tmp_dir, f"frame_{frame_num:06d}.png")
            plt.savefig(file_path, dpi=dpi)
            plt.close(fig)

        # Stitch with ffmpeg
        mp4_path = os.path.join(output_dir, filename)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", "30",
            "-i", os.path.join(tmp_dir, "frame_%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            mp4_path,
        ]
        print(f"  Stitching MP4: {mp4_path}")
        try:
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
            print(f"  Debug MP4 saved: {mp4_path}")
        except subprocess.CalledProcessError as e:
            print(f"  ffmpeg failed: {e.stderr.decode()[:500]}")
            mp4_path = None
        except FileNotFoundError:
            print("  ffmpeg not found, skipping MP4 generation")
            mp4_path = None

        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return mp4_path

    # ------------------------------------------------------------------
    # PDF output
    # ------------------------------------------------------------------

    def save_pdf(self, output_dir, filename="mocap_error_analysis.pdf"):
        """Generate and save the full error analysis PDF."""
        figures = self.generate_plots()
        skeleton_figs = self.generate_skeleton_overlays()
        all_figures = figures + skeleton_figs

        pdf_path = os.path.join(output_dir, filename)
        generate_summary_pdf_vector(pdf_path, all_figures)
        return pdf_path


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare fused pose estimates against mocap ground truth."
    )
    parser.add_argument("--fused_world4d", type=str, required=True,
                        help="Path to world4d_fused.pkl")
    parser.add_argument("--mocap_world4d", type=str, required=True,
                        help="Path to mocap_world4d.pkl")
    parser.add_argument("--fps", type=int, default=120,
                        help="Frame rate for acceleration/jitter scaling")
    parser.add_argument("--pid", type=int, default=0,
                        help="Person ID to evaluate")
    parser.add_argument("--start_offset", type=float, default=-500,
                        help="Start of offset search range (ms)")
    parser.add_argument("--end_offset", type=float, default=500,
                        help="End of offset search range (ms)")
    parser.add_argument("--offset_step", type=float, default=100,
                        help="Offset search step size (ms)")
    parser.add_argument("--num_opt_chunks", type=int, default=3,
                        help="Number of chunks to use for temporal offset optimization (default: 3)")
    parser.add_argument("--time_offset", type=float, default=None,
                        help="Skip offset search, use this fixed offset (ms)")
    parser.add_argument("--save_metrics", action="store_true",
                        help="Also save metrics dict as pkl")
    parser.add_argument("--render_mp4", action="store_true",
                        help="Render MP4 video of skeleton overlay")
    parser.add_argument("--max_mp4_frames", type=int, default=None,
                        help="Max frames for MP4 rendering")
    parser.add_argument("--debug_video", action="store_true",
                        help="Render debug MP4 showing all poses (PID-agnostic), useful for diagnosing alignment")
    parser.add_argument("--debug_max_frames", type=int, default=500,
                        help="Max frames for debug video (default: 500)")
    args = parser.parse_args()

    # Load data
    print(f"Loading fused: {args.fused_world4d}")
    pred_w4d = joblib.load(args.fused_world4d)
    print(f"  {len(pred_w4d)} frames")

    print(f"Loading mocap: {args.mocap_world4d}")
    gt_w4d = joblib.load(args.mocap_world4d)
    print(f"  {len(gt_w4d)} frames")

    # Output directory = same as fused pkl
    output_dir = os.path.dirname(args.fused_world4d)

    # =========================================================================
    # NEW: RAW DATA TIME BOUNDARY PRINTS (BEFORE ANY PROCESSING)
    # =========================================================================
    print("\n[Raw Data Time Boundaries]")
    
    # Extract all valid timestamps directly from the raw dictionaries
    raw_times_pred = [v['global_timestamp'] for v in pred_w4d.values() if v.get('global_timestamp') is not None]
    raw_times_gt = [v['global_timestamp'] for v in gt_w4d.values() if v.get('global_timestamp') is not None]
    
    if raw_times_pred:
        print(f"  Fused Poses : {min(raw_times_pred):.1f} to {max(raw_times_pred):.1f}")
        print(f"        Clock : {ms_to_time_str(min(raw_times_pred))} to {ms_to_time_str(max(raw_times_pred))}")
    else:
        print("  Fused Poses : No valid timestamps found!")
        
    if raw_times_gt:
        print(f"  Mocap Poses : {min(raw_times_gt):.1f} to {max(raw_times_gt):.1f}")
        print(f"        Clock : {ms_to_time_str(min(raw_times_gt))} to {ms_to_time_str(max(raw_times_gt))}")
    else:
        print("  Mocap Poses : No valid timestamps found!")


    # ====================== preprocessing ===================
    print("\n[Preprocessing] Cropping to common time range...")
    
    # Safely extract timestamps (ignoring frames without them)
    times_pred = [v['global_timestamp'] for v in pred_w4d.values() if 'global_timestamp' in v]
    times_gt = [v['global_timestamp'] for v in gt_w4d.values() if 'global_timestamp' in v]

    if times_pred and times_gt:
        start_common = max(min(times_pred), min(times_gt))
        end_common = min(max(times_pred), max(times_gt))
        
        print(f"  Common Time Range: {start_common:.2f} to {end_common:.2f}")
        
        if start_common >= end_common:
            print(f"  ERROR: No valid time overlap (start >= end). Exiting.")
            sys.exit(0)
            
        # Add a buffer so that the sliding offset search doesn't run out of frames at the edges
        buffer_ms = max(abs(args.start_offset), abs(args.end_offset)) + (args.offset_step * 2)
        
        pred_w4d = {k: v for k, v in pred_w4d.items() 
                    if 'global_timestamp' in v and 
                    (start_common - buffer_ms) <= v['global_timestamp'] <= (end_common + buffer_ms)}
                    
        gt_w4d = {k: v for k, v in gt_w4d.items() 
                  if 'global_timestamp' in v and 
                  (start_common - buffer_ms) <= v['global_timestamp'] <= (end_common + buffer_ms)}
                  
        print(f"  Fused reduced to {len(pred_w4d)} frames (with {buffer_ms}ms buffer)")
        print(f"  Mocap reduced to {len(gt_w4d)} frames (with {buffer_ms}ms buffer)")
        
        if len(pred_w4d) == 0 or len(gt_w4d) == 0:
            print(f"  ERROR: No frames remaining after cropping. Exiting.")
            sys.exit(0)
    else:
        print("  Warning: One or both dictionaries are missing 'global_timestamp'. Cannot crop temporally.")
    # =========================================================================

    pdb.set_trace()
    # Create analyzer
    analyzer = HumanPoseError(pred_w4d, gt_w4d, fps=args.fps, pid=args.pid)

    # Note: I fixed a typo here ('global_timestamps' -> 'global_timestamp') 
    # so it doesn't throw a KeyError if frame 1000 exists!
    if 1000 in pred_w4d and 1000 in gt_w4d:
        print("fused pose time: ", pred_w4d[1000].get('global_timestamp'))
        print("mocap time: ", gt_w4d[1000].get('global_timestamp'))

    # Temporal alignment
    if args.time_offset is not None:
        print(f"\nUsing fixed time offset: {args.time_offset} ms")
        analyzer.align_by_timestamp(args.time_offset)
    else:
        analyzer.find_optimal_offset(
            start_offset=args.start_offset,
            end_offset=args.end_offset,
            offset_step=args.offset_step,
            num_chunks=args.num_opt_chunks,
        )
    # pdb.set_trace()

    # Debug video (runs before build_tensors so it works even with 0 matched frames)
    if args.debug_video:
        analyzer.render_debug_mp4(output_dir, max_frames=args.debug_max_frames)

    # Save offset curves PDF even if no matched frames
    if analyzer.offset_curves:
        offset_figs = analyzer.plot_offset_curves()
        if offset_figs:
            offset_pdf = os.path.join(output_dir, "offset_curves.pdf")
            generate_summary_pdf_vector(offset_pdf, offset_figs)
            print(f"\nOffset curves PDF saved: {offset_pdf}")

    # Build tensors
    analyzer.build_tensors()
    if analyzer.n_frames == 0:
        print("No matched frames after alignment. Exiting.")
        return

    # Compute metrics
    analyzer.compute_all_metrics()

    # Save PDF
    pdf_path = analyzer.save_pdf(output_dir)
    print(f"\nPDF saved: {pdf_path}")

    # Optional: save metrics pkl
    if args.save_metrics:
        metrics_path = os.path.join(output_dir, "mocap_error_analysis_metrics.pkl")
        joblib.dump(analyzer.metrics, metrics_path)
        print(f"Metrics saved: {metrics_path}")

    # Optional: render MP4
    if args.render_mp4:
        analyzer.render_mp4(output_dir, max_frames=args.max_mp4_frames)


if __name__ == "__main__":
    main()

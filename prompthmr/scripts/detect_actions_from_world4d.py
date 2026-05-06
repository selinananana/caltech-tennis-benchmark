"""
Detect tennis actions (forehand, backhand, serve, etc.) by comparing each frame's
joint configuration to manually-selected reference poses using PA-MPJPE.

Usage:
    python prompthmr/scripts/detect_actions_from_world4d.py \
        --world4d_path /path/to/w1_aligned.pkl \
        --reference_frames 1500,forehand 2300,backhand \
        --pid 0 \
        --output_dir /path/to/output

    --reference_frames: space-separated list of frame_idx,label pairs.
                        Each label names the action at that frame.
    --pid: person ID (track_id) to analyze. Use --list_pids to inspect available PIDs.

Output:
    <output_dir>/pa_mpjpe_vs_reference.png  -- time-series plot
    <output_dir>/pa_mpjpe_results.csv       -- per-frame PA-MPJPE for each reference label

Script written at prompthmr/scripts/detect_actions_from_world4d.py.

Usage:


# First, inspect available PIDs in a world4d file:
python prompthmr/scripts/detect_actions_from_world4d.py \
    --world4d_path /path/to/w1_aligned.pkl \
    --output_dir /tmp/action_detection \
    --list_pids

# Then run action detection with reference frames:
python prompthmr/scripts/detect_actions_from_world4d.py \
    --world4d_path /path/to/w1_aligned.pkl \
    --reference_frames 1500,forehand 2300,backhand 3100,serve \
    --pid 0 \
    --output_dir /path/to/output \
    --detection_threshold 0.08   # optional: meters
Outputs:

pa_mpjpe_vs_reference.png — time-series of PA-MPJPE vs each reference label, with dashed vertical lines at reference frames
pa_mpjpe_results.csv — per-frame values for downstream analysis
One thing to keep in mind: since compute_frame_errors does Procrustes alignment (removes global rotation), forehand and backhand may be hard to distinguish if they're mirror poses. If you find they look the same in the plot, the pose_l2 metric (centered but not rotated) from the same function would be more discriminative — easy to add as an extra column to the CSV if needed.
    
    
    """

import argparse
import os
import sys
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from utils.world4d_utils import compute_frame_errors


def parse_args():
    parser = argparse.ArgumentParser(description="Action detection via PA-MPJPE vs reference poses")
    parser.add_argument("--world4d_path", required=True, help="Path to w1_aligned.pkl or w2_aligned.pkl")
    parser.add_argument(
        "--reference_frames",
        nargs="+",
        metavar="FRAME_IDX,LABEL",
        help="Reference frames as frame_idx,label pairs, e.g. 1500,forehand 2300,backhand",
    )
    parser.add_argument("--pid", type=int, default=0, help="Person ID (track_id) to analyze")
    parser.add_argument("--output_dir", required=True, help="Directory to save outputs")
    parser.add_argument(
        "--list_pids",
        action="store_true",
        help="Print available PIDs across all frames and exit",
    )
    parser.add_argument(
        "--detection_threshold",
        type=float,
        default=None,
        help="Optional PA-MPJPE threshold (meters) below which a frame is marked as a detection",
    )
    return parser.parse_args()


def get_joints_for_pid(frame, pid):
    """Return (25, 3) joints_world array for the given pid, or None if not present."""
    if "joints_world" not in frame:
        return None
    track_ids = frame["track_id"]
    if hasattr(track_ids, "cpu"):
        track_ids = track_ids.detach().cpu().numpy()
    track_ids = np.asarray(track_ids)
    mask = track_ids == pid
    if not mask.any():
        return None
    joints = frame["joints_world"]
    if hasattr(joints, "cpu"):
        joints = joints.detach().cpu().numpy()
    joints = np.asarray(joints)
    return joints[mask][0]  # (N_joints, 3)


def main():
    args = parse_args()

    print(f"Loading world4d from: {args.world4d_path}")
    world4d = joblib.load(args.world4d_path)

    sorted_frames = sorted(world4d.keys())

    # --list_pids: print all PIDs seen across frames and exit
    if args.list_pids:
        pid_set = set()
        for frame_idx in sorted_frames:
            frame = world4d[frame_idx]
            tids = frame.get("track_id", [])
            if hasattr(tids, "cpu"):
                tids = tids.detach().cpu().numpy()
            pid_set.update(np.asarray(tids).tolist())
        print(f"Available PIDs: {sorted(pid_set)}")
        return

    if not args.reference_frames:
        print("Error: --reference_frames is required (unless using --list_pids).")
        sys.exit(1)

    # Parse reference frames
    reference_specs = []
    for spec in args.reference_frames:
        parts = spec.split(",", 1)
        if len(parts) != 2:
            print(f"Error: could not parse reference frame spec '{spec}'. Expected format: frame_idx,label")
            sys.exit(1)
        frame_idx, label = int(parts[0]), parts[1]
        reference_specs.append((frame_idx, label))

    # Extract reference joints
    reference_joints = {}
    for frame_idx, label in reference_specs:
        if frame_idx not in world4d:
            print(f"Error: frame index {frame_idx} not found in world4d.")
            sys.exit(1)
        joints = get_joints_for_pid(world4d[frame_idx], args.pid)
        if joints is None:
            print(f"Error: PID {args.pid} not found at reference frame {frame_idx} (label='{label}').")
            print("Use --list_pids to see available PIDs.")
            sys.exit(1)
        reference_joints[label] = joints
        print(f"Reference '{label}' extracted from frame {frame_idx}, joints shape: {joints.shape}")

    # Iterate over all frames and compute PA-MPJPE vs each reference
    labels = list(reference_joints.keys())
    pa_mpjpe_series = {label: [] for label in labels}
    timestamps = []
    frame_indices = []

    for frame_idx in sorted_frames:
        frame = world4d[frame_idx]
        joints = get_joints_for_pid(frame, args.pid)
        if joints is None:
            continue

        ts = frame.get("relative_timestamp", float(frame_idx))
        timestamps.append(ts)
        frame_indices.append(frame_idx)

        for label in labels:
            errors = compute_frame_errors(joints, reference_joints[label])
            pa_mpjpe_series[label].append(errors["pa_mpjpe"])

    if not timestamps:
        print(f"No frames found for PID {args.pid}. Use --list_pids to check available PIDs.")
        sys.exit(1)

    timestamps = np.array(timestamps, dtype=float)
    # Convert ms -> seconds for readability if values look like milliseconds
    time_label = "Relative timestamp (ms)"
    time_axis = timestamps

    os.makedirs(args.output_dir, exist_ok=True)

    # Save CSV
    csv_path = os.path.join(args.output_dir, "pa_mpjpe_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "timestamp_ms"] + labels)
        for i, (fidx, ts) in enumerate(zip(frame_indices, time_axis)):
            row = [fidx, ts] + [pa_mpjpe_series[label][i] for label in labels]
            writer.writerow(row)
    print(f"CSV saved to: {csv_path}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    for label, color in zip(labels, colors):
        values = np.array(pa_mpjpe_series[label], dtype=float)
        ax.plot(time_axis, values, label=label, color=color, linewidth=1.2)

        if args.detection_threshold is not None:
            detected = values < args.detection_threshold
            ax.fill_between(
                time_axis,
                0,
                args.detection_threshold,
                where=detected,
                alpha=0.15,
                color=color,
                label=f"{label} detections",
            )

    # Mark reference frame positions
    for frame_idx, label in reference_specs:
        ref_ts = world4d[frame_idx].get("relative_timestamp", float(frame_idx))
        ax.axvline(ref_ts, linestyle="--", alpha=0.5, label=f"ref: {label} (frame {frame_idx})")

    if args.detection_threshold is not None:
        ax.axhline(args.detection_threshold, color="black", linestyle=":", linewidth=1, label=f"threshold={args.detection_threshold}")

    ax.set_xlabel(time_label)
    ax.set_ylabel("PA-MPJPE (m)")
    ax.set_title(f"PA-MPJPE vs Reference Poses — PID {args.pid}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(args.output_dir, "pa_mpjpe_vs_reference.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved to: {plot_path}")

    # Summary stats
    print("\nSummary (PA-MPJPE stats per reference label):")
    for label in labels:
        values = np.array(pa_mpjpe_series[label], dtype=float)
        valid = values[~np.isnan(values)]
        if len(valid) == 0:
            print(f"  {label}: all NaN")
            continue
        print(f"  {label}: min={valid.min():.4f}  mean={valid.mean():.4f}  median={np.median(valid):.4f}  frames_below_0.1={int((valid<0.1).sum())}/{len(valid)}")


if __name__ == "__main__":
    main()

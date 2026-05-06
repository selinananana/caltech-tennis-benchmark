import csv
import os
import argparse
import torch
import joblib
from datetime import datetime
import pdb

"""
python load_mocap_data.py \
    --mocap_csv /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_1.csv

python load_mocap_data.py \
    --mocap_csv /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_1.csv \
    --manual_start_time '2026-02-13 16:43:56.000'
python load_mocap_data.py \
    --mocap_csv /Volumes/ilona_seagate/tennis_dataset/mocap_data/OptiTrack-Data-Logger_02_13_2026/ilona_lower_body_2.csv \
    --manual_start_time '2026-02-13 16:47:45.000'
"""

# Standard SMPLX 25 Joint format
JOINT_NAMES = [
    'nose', 'neck', 'right_shoulder', 'right_elbow', 'right_wrist', 'left_shoulder',
    'left_elbow', 'left_wrist', 'pelvis', 'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle', 'right_eye', 'left_eye', 'right_ear',
    'left_ear', 'left_big_toe', 'left_pinky', 'left_heel', 'right_big_toe', 'right_pinky',
    'right_heel'
]

# Joint indices for convenience
PELVIS_IDX = JOINT_NAMES.index('pelvis')        # 8
LEFT_HIP_IDX = JOINT_NAMES.index('left_hip')    # 12
RIGHT_HIP_IDX = JOINT_NAMES.index('right_hip')  # 9

# Y-up (OptiTrack) to Z-up (court convention): (x, y, z) -> (x, -z, y)
R_YUP_TO_ZUP = torch.tensor([
    [-1.,  0.,  0.],
    [0.,  0., 1.],
    [0.,  1.,  0.],
])

# Map SMPLX joint names to OptiTrack mocap object names
MOCAP_TO_SMPLX = {
    'left_hip': 'ilona lower body:LThigh',
    'right_hip': 'ilona lower body:RThigh',
    'left_knee': 'ilona lower body:LShin',
    'right_knee': 'ilona lower body:RShin',
    'left_ankle': 'ilona lower body:LFoot',
    'right_ankle': 'ilona lower body:RFoot',
    'left_big_toe': 'ilona lower body:LToeIn',
    'right_big_toe': 'ilona lower body:RToeIn',
    'left_heel': 'ilona lower body:LHeel',
    'right_heel': 'ilona lower body:RHeel',
}

def parse_manual_start_time(time_str):
    """Parse 'YYYY-MM-DD HH:MM:SS[.mmm]' to ms since midnight."""
    for fmt in ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"]:
        try:
            dt = datetime.strptime(time_str.strip(), fmt)
            ms_since_midnight = (
                dt.hour * 3600 * 1000 +
                dt.minute * 60 * 1000 +
                dt.second * 1000 +
                int(dt.microsecond / 1000)
            )
            print(f"  Using manual start time: {time_str} -> {ms_since_midnight:.0f} ms since midnight")
            return float(ms_since_midnight)
        except ValueError:
            continue
    raise ValueError(f"Could not parse manual start time '{time_str}'. Use format 'YYYY-MM-DD HH:MM:SS[.mmm]'")


def parse_capture_start_time(time_str, filepath=None, metadata=None):
    """Parse OptiTrack capture start time to match SMPLX milliseconds since midnight.

    If the date is 1970 (uncalibrated clock), falls back to OS file metadata
    to estimate the start time. Ultimately returns ms since midnight to match
    the get_global_start_time_ms() function in the fusion script.
    """
    formats = [
        "%d %b %Y %H:%M:%S %z",       # '18 Jan 1970 01:35:10 -0800'
        "%d %b %Y %H:%M:%S.%f %z",    # '18 Jan 1970 01:35:10.123 -0800'
        "%Y.%m.%d %H.%M.%S.%f",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H.%M.%S.%f",
        "%m/%d/%Y %I:%M:%S.%f %p",
        "%Y.%m.%d %H:%M:%S.%f",
    ]

    parsed_dt = None

    # 1. Try parsing the internal OptiTrack timestamp
    for fmt in formats:
        try:
            parsed_dt = datetime.strptime(time_str.strip(), fmt)
            break
        except ValueError:
            continue

    # 2. Check if we need to fallback to OS file modification time
    if not parsed_dt or parsed_dt.year <= 1980:
        print(f"  Warning: Internal timestamp '{time_str}' is invalid/1970.")
        print("  Falling back to OS file modification time...")

        if filepath and os.path.exists(filepath):
            try:
                # os.path.getmtime gets the time the file finished writing (end of capture)
                file_end_time_sec = os.path.getmtime(filepath)

                # Estimate capture duration
                duration_sec = 0.0
                if metadata:
                    try:
                        total_frames = float(metadata.get('Total Frames in Take', 0))
                        fps = float(metadata.get('Capture Frame Rate', 120.0))
                        if fps > 0:
                            duration_sec = total_frames / fps
                    except ValueError:
                        pass

                # Start time = File End Time - Duration
                estimated_start_time = file_end_time_sec - duration_sec
                parsed_dt = datetime.fromtimestamp(estimated_start_time)

                dt_str = parsed_dt.strftime('%Y-%m-%d %H:%M:%S')
                print(f"  -> Extracted accurate start time from file metadata: {dt_str}")

            except Exception as e:
                print(f"  Error reading OS metadata: {e}")
                parsed_dt = None

    # 3. Convert to "Milliseconds Since Midnight" to match SMPLX fusion script
    if parsed_dt:
        ms_since_midnight = (
            parsed_dt.hour * 3600 * 1000 +
            parsed_dt.minute * 60 * 1000 +
            parsed_dt.second * 1000 +
            int(parsed_dt.microsecond / 1000)
        )
        return float(ms_since_midnight)

    print("  Warning: Could not determine accurate time. Defaulting to 0.0")
    return 0.0


def load_mocap_to_world4d(filepath, manual_start_time=None):
    """Load OptiTrack CSV and convert to world4d format.

    Args:
        filepath: Path to OptiTrack CSV file.
        manual_start_time: Optional override for capture start time,
            format 'YYYY-MM-DD HH:MM:SS[.mmm]'. Bypasses CSV/file metadata parsing.
    """
    world4d = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)

        # Row 0: Metadata
        metadata_row = next(reader)
        metadata = {
            metadata_row[i]: metadata_row[i + 1]
            for i in range(0, len(metadata_row), 2)
            if i + 1 < len(metadata_row)
        }

        # Determine global start time
        if manual_start_time:
            global_time_start_ms = parse_manual_start_time(manual_start_time)
        else:
            global_time_start_str = metadata.get('Capture Start Time', '')
            global_time_start_ms = parse_capture_start_time(global_time_start_str, filepath, metadata)

        next(reader)  # Row 1: Blank

        _types = next(reader)       # Row 2: Bone / Marker
        names = next(reader)        # Row 3: Object Names
        _ids = next(reader)         # Row 4: IDs
        data_types = next(reader)   # Row 5: Rotation / Position
        axes = next(reader)         # Row 6: X, Y, Z, W

        # Reverse lookup: OptiTrack name -> SMPLX name
        reverse_mocap_map = {v: k for k, v in MOCAP_TO_SMPLX.items()}

        # Find column indices for X, Y, Z position of each mapped joint
        joint_cols = {}
        for col_idx, obj_name in enumerate(names):
            if obj_name in reverse_mocap_map and data_types[col_idx] == 'Position':
                smplx_name = reverse_mocap_map[obj_name]
                if smplx_name not in joint_cols:
                    joint_cols[smplx_name] = {}
                joint_cols[smplx_name][axes[col_idx]] = col_idx

        # Row 7+: Data rows
        for row in reader:
            if not row or not row[0].strip():
                continue

            frame_index = int(row[0])
            rel_timestamp = float(row[1])  # seconds

            # (1, 25, 3) with NaN for missing upper body joints
            joints_tensor = torch.full((1, 25, 3), float('nan'))

            for smplx_name, axes_cols in joint_cols.items():
                smplx_idx = JOINT_NAMES.index(smplx_name)
                try:
                    x = float(row[axes_cols['X']])
                    y = float(row[axes_cols['Y']])
                    z = float(row[axes_cols['Z']])
                    joints_tensor[0, smplx_idx] = torch.tensor([x, y, z])
                except (ValueError, KeyError):
                    pass  # Keep as NaN if tracking lost

            # Compute virtual pelvis as midpoint of left_hip and right_hip
            left_hip = joints_tensor[0, LEFT_HIP_IDX]
            right_hip = joints_tensor[0, RIGHT_HIP_IDX]
            if not (torch.isnan(left_hip).any() or torch.isnan(right_hip).any()):
                joints_tensor[0, PELVIS_IDX] = (left_hip + right_hip) / 2.0

            # trans_world = pelvis position
            pelvis = joints_tensor[0, PELVIS_IDX]
            if not torch.isnan(pelvis).any():
                trans_world = pelvis.unsqueeze(0)  # (1, 3)
            else:
                trans_world = torch.full((1, 3), float('nan'))

            # Convert from Y-up (OptiTrack) to Z-up (court convention)
            joints_tensor[0] = (R_YUP_TO_ZUP @ joints_tensor[0].T).T  # (25, 3)
            trans_world = (R_YUP_TO_ZUP @ trans_world.T).T  # (1, 3)

            global_transl = torch.Tensor([[1.528,3.048,0]])
            joints_tensor[0] = joints_tensor[0] + global_transl
            trans_world = trans_world - global_transl

            global_timestamp = global_time_start_ms + rel_timestamp * 1000.0

            world4d[frame_index] = {
                "joints_world": joints_tensor,          # (1, 25, 3)
                "trans_world": trans_world,              # (1, 3)
                "track_id": [0],
                "relative_timestamp": rel_timestamp,     # seconds
                "global_timestamp": global_timestamp,    # ms since midnight
                "global_time_start": global_time_start_ms,
            }

    return world4d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load OptiTrack mocap CSV and convert to world4d format."
    )
    parser.add_argument(
        "--mocap_csv",
        type=str,
        required=True,
        help="Path to OptiTrack CSV file.",
    )
    parser.add_argument(
        "--output_pkl",
        type=str,
        default=None,
        help="Output path for world4d pkl. Default: <csv_basename>_world4d.pkl in same dir.",
    )
    parser.add_argument(
        "--manual_start_time",
        type=str,
        default=None,
        help="Manual capture start time override, format 'YYYY-MM-DD HH:MM:SS[.mmm]'. "
             "Use when the .tak file has an incorrect internal timestamp.",
    )
    args = parser.parse_args()

    if args.output_pkl is None:
        csv_dir = os.path.dirname(args.mocap_csv)
        csv_basename = os.path.splitext(os.path.basename(args.mocap_csv))[0]
        output_path = os.path.join(csv_dir, f"{csv_basename}_world4d.pkl")
    else:
        output_path = args.output_pkl

    world4d = load_mocap_to_world4d(args.mocap_csv, manual_start_time=args.manual_start_time)
    print(f"Loaded {len(world4d)} frames from {args.mocap_csv}")

    # Quick sanity check
    first_frame = world4d[min(world4d.keys())]
    print(f"  joints_world shape: {first_frame['joints_world'].shape}")
    print(f"  trans_world shape: {first_frame['trans_world'].shape}")
    print(f"  pelvis (joint 8): {first_frame['joints_world'][0, PELVIS_IDX]}")
    print(f"  global_timestamp: {first_frame['global_timestamp']:.1f} ms")

    # Count valid joints in first frame
    valid = ~torch.isnan(first_frame['joints_world'][0]).any(dim=1)
    valid_names = [JOINT_NAMES[i] for i in range(25) if valid[i]]
    print(f"  Valid joints ({valid.sum().item()}): {valid_names}")

    joblib.dump(world4d, output_path)
    print(f"\nSaved to {output_path}")

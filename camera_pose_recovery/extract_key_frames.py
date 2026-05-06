import argparse
import json
import subprocess
from pathlib import Path
from typing import Iterable

"""
extract_key_frames.py
"""

def get_duration_seconds(video_path: Path) -> float:
    """Read video duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    dur = fmt.get("duration")
    if dur is None:
        raise RuntimeError(f"Could not read duration for {video_path}")
    try:
        return float(dur)
    except (TypeError, ValueError):
        raise RuntimeError(f"Invalid duration in metadata for {video_path}: {dur}")


def extract_frame_ffmpeg_ts(video_path: Path, timestamp: float, out_path: Path):
    """Use ffmpeg fast seek to grab a frame near a timestamp."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vsync",
        "0",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def save_frames(video_path: Path, output_dir: Path, prefix: str = "frame", first_timestamp: float = 0.0):
    duration = get_duration_seconds(video_path)
    timestamps = {
        "first": min(first_timestamp, duration),
        "mid": max(duration * 0.5, 0.0),
        "last": max(duration - 0.1, 0.0),  # tiny epsilon before end
    }

    for name, ts in timestamps.items():
        out_path = output_dir / f"{prefix}_{name}.png"
        extract_frame_ffmpeg_ts(video_path, ts, out_path)
        print(f"Saved {name} frame to {out_path}")


def iter_videos(root: Path) -> Iterable[Path]:
    exts = {".mp4", ".mov"}
    for child in sorted(root.iterdir()):
        if child.is_file() and child.suffix.lower() in exts:
            yield child


def main():
    parser = argparse.ArgumentParser(
        description="Extract first, middle, and last frames from all videos in a folder."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Folder containing video files (e.g., root_folder/video1.mp4)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("camera_pose_recovery/court_snapshots"),
        help=(
            "Root directory to write PNGs; video subfolders are mirrored below here "
            "(default: camera_pose_recovery/court_snapshots)"
        ),
    )
    parser.add_argument(
        "--first-timestamp",
        type=float,
        default=0.0,
        help="Seconds into the video to extract the 'first' frame (default: 0.0)",
    )
    args = parser.parse_args()

    if not args.root.is_dir():
        raise SystemExit(f"Input root is not a directory: {args.root}")

    videos = list(iter_videos(args.root))
    if not videos:
        raise SystemExit(f"No .mp4/.mov files found in {args.root}")

    for vid in videos:
        rel_parent = vid.parent.name
        vid_stem = vid.stem
        out_dir = args.output_dir / rel_parent / vid_stem
        prefix = "frame"
        print(f"Processing {vid} -> {out_dir}")
        save_frames(vid, out_dir, prefix=prefix, first_timestamp=args.first_timestamp)


if __name__ == "__main__":
    main()

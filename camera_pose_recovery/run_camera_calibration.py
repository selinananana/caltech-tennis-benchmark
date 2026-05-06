#!/usr/bin/env python3
import argparse
import subprocess
import sys
import yaml
from pathlib import Path

"""
Single-video mode:
    python run_camera_calibration.py \
      --video /path/to/video.MOV \
      --recover_script /path/to/camera_pose_recovery/recover_camera_pose.py \
      --out_dir /path/to/camera_pose_recovery/calibration_results/<folder>/<video_name> \
      --phmr_results /path/to/results_<start>_<end>.pkl

Batch/split mode (processes all videos in the given split):
    python run_camera_calibration.py \
      --split mini \
      --dataset_config /path/to/dataset_config.yaml \
      --video_dir /Volumes/ilona_seagate/tennis_dataset/full_dataset \
      --results_dir /Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results \
      --court_snapshots_dir /path/to/camera_pose_recovery/court_snapshots \
      --calib_output_dir /path/to/camera_pose_recovery/calibration_results
"""

HERE = Path(__file__).parent.resolve()


def extract_key_frame(video_path: Path, output_path: Path, timestamp: float = 0.0) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-y",
        "-ss", f"{timestamp:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vsync", "0",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"Extracted frame -> {output_path}")
    return output_path


def run_single(video_path: Path, out_dir: Path, recover_script: Path,
               camera_model: str, phmr_results: Path | None,
               timestamp: float, frame_out: Path | None):
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not recover_script.exists():
        raise FileNotFoundError(recover_script)

    frame_path = frame_out or (out_dir / "frame_first.png")
    extract_key_frame(video_path, frame_path, timestamp)

    cmd = [
        "python", str(recover_script),
        "--image_path", str(frame_path),
        "--camera_model", camera_model,
        "--output_dir", str(out_dir),
    ]
    if phmr_results:
        cmd += ["--phmr_results", str(phmr_results)]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=False)


def run_batch(split: str, dataset_config: Path, video_dir: Path, results_dir: Path,
              court_snapshots_dir: Path, calib_output_dir: Path,
              recover_script: Path, timestamp: float, force: bool):
    with open(dataset_config) as f:
        config = yaml.safe_load(f)

    allowed_folders = config.get("subsets", {}).get(split, [])
    if not allowed_folders:
        print(f"Warning: split '{split}' not found in {dataset_config}", file=sys.stderr)
        sys.exit(1)

    print(f"Split '{split}': {len(allowed_folders)} folder(s)")

    processed = failed = skipped = 0

    for folder_name in allowed_folders:
        snapshots_folder = court_snapshots_dir / folder_name
        if not snapshots_folder.is_dir():
            print(f"  Skipping {folder_name}: no court_snapshots directory at {snapshots_folder}")
            continue

        for video_snapshot_dir in sorted(snapshots_folder.iterdir()):
            if not video_snapshot_dir.is_dir():
                continue

            video_id = video_snapshot_dir.name
            # Use the court_snapshots frame directly as --image_path so that
            # re-running extract_key_frames.py with a new timestamp is sufficient
            # to get a fresh frame without needing --force here.
            frame_out = video_snapshot_dir / "frame_first.png"

            # out_dir is the root passed to recover_camera_pose.py --output_dir;
            # that script appends the image stem ("frame_first") internally, so the
            # actual output lands at out_dir/frame_first/
            out_dir = calib_output_dir / folder_name / video_id

            # Skip if already calibrated and not forcing
            calib_json = out_dir / "frame_first" / "frame_first_court_annotations_calibration.json"
            if not force and calib_json.exists():
                print(f"  Skipping {folder_name}/{video_id}: already calibrated")
                skipped += 1
                continue

            if not frame_out.exists():
                print(f"  Warning: court_snapshots frame not found at {frame_out}, skipping")
                print(f"    Run extract_key_frames.py first.")
                failed += 1
                continue

            # Find video file (.MOV or .mp4)
            video_path = None
            for ext in (".MOV", ".mp4", ".mov", ".MP4"):
                candidate = video_dir / folder_name / f"{video_id}{ext}"
                if candidate.exists():
                    video_path = candidate
                    break

            if video_path is None:
                print(f"  Warning: video file not found for {folder_name}/{video_id}, skipping")
                failed += 1
                continue

            # Find first phmr results pkl
            phmr_results = None
            results_video_dir = results_dir / folder_name / video_id
            if results_video_dir.is_dir():
                pkls = sorted(results_video_dir.glob("results_*.pkl"))
                if pkls:
                    phmr_results = pkls[0]

            # Use fisheye for overhead cameras, pinhole otherwise
            camera_model = "fisheye" if "overhead" in video_id else "pinhole"

            print(f"\n  Processing: {folder_name}/{video_id}")
            print(f"    Frame:        {frame_out}")
            print(f"    Video:        {video_path}")
            print(f"    Camera model: {camera_model}")
            print(f"    PHMR results: {phmr_results or 'none'}")
            print(f"    Output:       {out_dir}")

            try:
                cmd = [
                    "python", str(recover_script),
                    "--image_path", str(frame_out),
                    "--camera_model", camera_model,
                    "--output_dir", str(out_dir),
                    "--video_path", str(video_path),
                ]
                if phmr_results:
                    cmd += ["--phmr_results", str(phmr_results)]

                print("  Running:", " ".join(cmd))
                subprocess.run(cmd, check=False)
                processed += 1
            except Exception as e:
                print(f"  Failed: {e}")
                failed += 1

    print(f"\n{'='*40}")
    print(f"Batch complete for split '{split}'")
    print(f"  Processed: {processed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Failed:    {failed}")


def main():
    p = argparse.ArgumentParser()

    # Single-video args
    p.add_argument("--video", default=None, help="Path to input .MOV/.MP4 video (single-video mode)")
    p.add_argument("--timestamp", type=float, default=0.0, help="Seconds into video (default: 0.0)")
    p.add_argument("--frame_out", default=None, help="Output frame path (default: <out_dir>/frame_first.png)")
    p.add_argument("--out_dir", default="calibration_results/tmp/", help="Output dir for calibration results")
    p.add_argument("--camera_model", default="pinhole", help="Camera model to use (pinhole or fisheye)")
    p.add_argument("--phmr_results", default=None, help="Path to phmr results pkl")

    # Shared
    p.add_argument("--recover_script", default=str(HERE / "recover_camera_pose.py"),
                   help="Path to recover_camera_pose.py")
    p.add_argument("--force", action="store_true", help="Overwrite existing calibration results")

    # Batch/split args
    p.add_argument("--split", default=None, help="Dataset split to process (e.g. mini, mid)")
    p.add_argument("--dataset_config",
                   default=str(HERE.parent / "dataset_config.yaml"),
                   help="Path to dataset_config.yaml")
    p.add_argument("--video_dir",
                   default="/Volumes/ilona_seagate/tennis_dataset/full_dataset",
                   help="Base directory containing video folders (batch mode)")
    p.add_argument("--results_dir",
                   default="/Volumes/ilona_seagate/tennis_dataset/prompthmr_results/results",
                   help="Base directory containing phmr results folders (batch mode)")
    p.add_argument("--court_snapshots_dir",
                   default=str(HERE / "court_snapshots"),
                   help="Base directory containing extracted court snapshots (batch mode)")
    p.add_argument("--calib_output_dir",
                   default=str(HERE / "calibration_results"),
                   help="Base directory for calibration output (batch mode)")

    args = p.parse_args()

    recover_script = Path(args.recover_script).expanduser().resolve()

    if args.split:
        run_batch(
            split=args.split,
            dataset_config=Path(args.dataset_config).expanduser().resolve(),
            video_dir=Path(args.video_dir).expanduser().resolve(),
            results_dir=Path(args.results_dir).expanduser().resolve(),
            court_snapshots_dir=Path(args.court_snapshots_dir).expanduser().resolve(),
            calib_output_dir=Path(args.calib_output_dir).expanduser().resolve(),
            recover_script=recover_script,
            timestamp=args.timestamp,
            force=args.force,
        )
    else:
        if not args.video:
            p.error("--video is required in single-video mode (or use --split for batch mode)")
        run_single(
            video_path=Path(args.video).expanduser().resolve(),
            out_dir=Path(args.out_dir).expanduser().resolve(),
            recover_script=recover_script,
            camera_model=args.camera_model,
            phmr_results=Path(args.phmr_results).expanduser().resolve() if args.phmr_results else None,
            timestamp=args.timestamp,
            frame_out=Path(args.frame_out).expanduser().resolve() if args.frame_out else None,
        )


if __name__ == "__main__":
    main()

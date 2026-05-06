import argparse
import os
import csv
from tqdm import tqdm
import cv2
import imageio.v3 as iio

def parse_crop_arg(vals):
    # Accept either 4 ints (px) or 4 floats (relative 0..1)
    vals = [float(v) for v in vals]
    if all(v <= 1.0 for v in vals):
        return ("rel", vals)  # relative
    return ("abs", [int(v) for v in vals])

def main():
    p = argparse.ArgumentParser(description="Save frames and timestamps from a video (no cropping).")
    p.add_argument("--input_video", help="Path to input video")
    p.add_argument("--start_frame", type=int, default=0, help="Start frame (inclusive)")
    p.add_argument("--end_frame", type=int, required=True, help="End frame (exclusive)")
    p.add_argument("--out_dir", type=str, default="frames", help="Output dir for frames & timestamps")
    p.add_argument("--make_video", action="store_true", help="Also write frames into an mp4")
    p.add_argument("--video_name", type=str, default="clip.mp4", help="Output video filename (if --make_video)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cap = cv2.VideoCapture(args.input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start = max(0, args.start_frame)
    end = min(total_frames, args.end_frame)
    if start >= end:
        raise ValueError("Invalid start/end frame range")

    # seek to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    csv_path = os.path.join(args.out_dir, "timestamps.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame_idx", "timestamp_sec", "filename"])

    pbar = tqdm(range(start, end), desc="Saving frames", unit="frame")
    for frame_idx in pbar:
        ret, frame = cap.read()
        if not ret:
            break

        # Save full-resolution frame (no cropping)
        filename = f"frame_{frame_idx:06d}.png"
        out_path = os.path.join(args.out_dir, filename)
        cv2.imwrite(out_path, frame)  # BGR -> saved as-is

        timestamp = frame_idx / fps
        csv_writer.writerow([frame_idx, f"{timestamp:.6f}", filename])

    csv_file.close()
    cap.release()

    # If requested, create a video from the saved frames
    if args.make_video:
        imgs = sorted([os.path.join(args.out_dir, f) for f in os.listdir(args.out_dir) if f.startswith("frame_") and f.endswith(".png")])
        if not imgs:
            print("No frames found to build video.")
            return
        writer_path = os.path.join(args.out_dir, args.video_name)
        frames = [iio.imread(p) for p in imgs]  # imageio returns RGB
        iio.imwrite(writer_path, frames, fps=fps, codec="libx264", pixelformat="yuv420p", quality=10)
        print(f"Wrote video: {writer_path}")

    print(f"Saved frames and timestamps to: {args.out_dir} (csv: {csv_path})")

if __name__ == "__main__":
    main()
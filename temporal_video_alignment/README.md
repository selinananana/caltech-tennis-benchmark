# Temporal Video Alignment

Extracts precise per-frame timestamps from `.MOV` video files and saves them as `.npy` files alongside each video. These timestamps are used for cross-view temporal alignment during multi-view fusion.

## Usage

```bash
bash temporal_video_alignment/run_extract_timestamps.sh
```

Or for a single video:

```bash
python temporal_video_alignment/extract_timestamps.py \
    --folder_name <session_folder> \
    --video_name <video_name>
```

For overhead `.mp4` videos:

```bash
python temporal_video_alignment/extract_timestamps.py \
    --folder_name <session_folder> \
    --video_name <video_name> \
    --extension .mp4
```

Writes `<video_name>_timestamps.npy` alongside each video file in the dataset directory (configured via `timestamp_root` in `environments.yaml`).

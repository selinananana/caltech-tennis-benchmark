# WHAM

This folder contains scripts for running WHAM inference and fusing outputs into the `world4d` format.

## Setup

Install the [WHAM repo](https://github.com/yohanshin/WHAM) and set `wham.root` and `wham.smpl_dir` in `environments.yaml`.

## 1) Run inference

```bash
bash wham/run_pose_estimates_on_tennis_session.sh
```

Processes videos in 500-frame chunks with 250-frame overlap and saves per-chunk `.pkl` outputs to `wham.results`.

## 2) Fuse chunks

```bash
bash wham/run_wham_fusion_on_all_results.sh
# or single video:
python wham/wham_fuse_results.py \
  --folder_name <session_folder> \
  --video_name <video_name>
```

Writes `world4d_fused.pkl` to the corresponding video results directory.

## 3) Multi-view alignment

```bash
bash wham/run_two_camera_alignment.sh
```

## 4) Visualize

```bash
# 3D court visualization:
python prompthmr/visualization_scripts/visualize_world4d.py \
  --world4d_path <path/to/world4d_fused.pkl> \
  --output_dir <output_dir> \
  --max_num_frames 500

# Joint overlay on video:
python debug/skeleton_overlay_vis.py \
  --world4d_pkl <path/to/world4d_fused.pkl> \
  --video_path <path/to/video.MOV> \
  --output_dir <output_dir>
```

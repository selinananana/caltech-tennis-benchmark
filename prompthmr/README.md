# PromptHMR

This folder contains inference scripts, fusion logic, multi-view alignment, and visualization for the PromptHMR model.

## Setup

Install the [PromptHMR repo](https://github.com/yufu-wang/PromptHMR) and set `prompthmr.results`, `prompthmr.data_root`, and `prompthmr.pretrain_root` in `environments.yaml`.

## 1) Run inference

```bash
bash prompthmr/run_pose_estimates_on_tennis_session.sh
```

Processes videos in 500-frame chunks with 250-frame overlap, saving per-chunk `.pkl` outputs to `prompthmr.results`.

## 2) Fuse chunks

```bash
python fuse.py --model prompthmr --session <session_folder> --video <video_name>
```

Writes `world4d_fused.pkl` to the corresponding video results directory.

**Batch fusion:**

```bash
bash prompthmr/run_fusion_on_all_results.sh
```

## 3) Multi-view alignment

Align overlapping camera views using Procrustes to estimate a shared world coordinate frame and temporal offset:

```bash
# Pairwise (2 cameras)
python prompthmr/visualization_scripts/visualize_time_calibrated_two_processed_world4ds_procrustes_aligned.py

# Multi-camera (3+ cameras)
python prompthmr/visualization_scripts/visualize_time_calibrated_processed_world4ds_multialign.py
```

## 4) Compute metrics

```bash
bash prompthmr/generate_agg_analyses.sh
```

Or run the individual scripts:

```bash
python prompthmr/generate_aggregate_metrics_analyses.py
python prompthmr/aggregate_dataset_metrics_multi_model.py
```

## 5) Visualize

```bash
# 3D court visualization:
python prompthmr/visualization_scripts/visualize_world4d.py \
  --world4d_path <path/to/world4d_fused.pkl> \
  --output_dir <output_dir> \
  --max_num_frames 500
```

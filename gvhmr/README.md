# GVHMR

This folder contains scripts for running GVHMR inference and fusing outputs into the `world4d` format.

## Setup

Install the [GVHMR repo](https://github.com/zju3dv/GVHMR) and set `gvhmr.root` and `gvhmr.results` in `environments.yaml`.

## 1) Run inference

```bash
python gvhmr/run_bench.py --video <video_name> --session <session_folder>
```

Processes videos in 500-frame chunks with 250-frame overlap, saving per-chunk `.pkl` outputs.

## 2) Fuse chunks

```bash
python fuse.py --model gvhmr --session <session_folder> --video <video_name>
```

Writes `world4d_fused.pkl` to the corresponding video results directory.

**Batch fusion:**

```bash
bash gvhmr/run_gvhmr_fusion_on_all_results.sh
```

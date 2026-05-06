# TRAM

This folder contains scripts for running TRAM inference and fusing outputs into the `world4d` format.

## Setup

Install the [TRAM repo](https://github.com/yufu-wang/tram) and set `tram.root` and `tram.results` in `environments.yaml`.

## 1) Run inference

```bash
python tram/run_bench.py --video <video_name> --session <session_folder>
```

Processes videos in 500-frame chunks with 250-frame overlap, saving per-chunk `.pkl` outputs.

## 2) Fuse chunks

```bash
python fuse.py --model tram --session <session_folder> --video <video_name>
```

Writes `world4d_fused.pkl` to the corresponding video results directory.

**Batch fusion:**

```bash
bash tram/run_tram_fusion_on_all_results.sh
```

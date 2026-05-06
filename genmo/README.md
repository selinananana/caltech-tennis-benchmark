# GENMO

This folder adapts GENMO evaluation to the benchmark style: config-based paths, chunked outputs, and no ground-truth camera input required for inference.

## Setup

Install the [GENMO repo](https://github.com/GENMO-Official/GENMO) and set `genmo.root` and `genmo.hmr2_ckpt` in `environments.yaml`.

## 1) Run inference

```bash
python genmo/run_bench.py --video <video_name> --session <session_folder>
```

Optional overrides:
- `--raw_path <abs/path/to/video.mp4>`
- `--output_root <abs/path/to/results_dir>`
- `--chunk_size 500 --overlap 250`
- `--ckpt_path <abs/path/to/checkpoint.ckpt>`

## 2) Fuse chunks

```bash
python fuse.py --model genmo --session <session_folder> --video <video_name>
```

Writes `world4d_fused.pkl` to the corresponding video results directory.

**Batch fusion:**

```bash
bash genmo/run_genmo_fusion_on_all_results.sh
```

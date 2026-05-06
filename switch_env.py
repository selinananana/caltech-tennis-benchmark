#!/usr/bin/env python3
"""
Regenerate all model config.env files from environments.yaml.

Usage:
    python switch_env.py            # use 'active:' key in environments.yaml
    python switch_env.py gpu        # switch to 'gpu' and update environments.yaml
    python switch_env.py hpc
    python switch_env.py mac

Generated files:
    gvhmr/config.env
    tram/config.env
    genmo/config.env
    prompthmr/config.env
    wham/config.env
"""

import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required: pip install pyyaml")

REPO_ROOT = Path(__file__).resolve().parent
ENV_FILE = REPO_ROOT / "environments.yaml"


def load_yaml():
    with open(ENV_FILE) as f:
        return yaml.safe_load(f)


def set_active_in_file(env_name: str):
    """Update the 'active:' line in environments.yaml in-place."""
    text = ENV_FILE.read_text()
    text = re.sub(r"^active:\s*\S+", f"active: {env_name}", text, flags=re.MULTILINE)
    ENV_FILE.write_text(text)


def fmt(value) -> str:
    """Return a shell-safe quoted string for config.env."""
    return f'"{value}"'


def warn_fill_in(key: str, value: str):
    if str(value) == "FILL_IN":
        print(f"  WARNING: {key} is not set (FILL_IN) — update environments.yaml")


def build_gvhmr_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    gvhmr = cfg["gvhmr"]
    pairs = [
        ("GVHMR_DIR",                   f"{repo}/gvhmr"),
        ("GVHMR_ROOT",                  gvhmr["root"]),
        ("TIMESTAMP_ROOT",              cfg.get("timestamp_root", "")),
        ("CALIB_ROOT",                  cfg["calib_root"]),
        ("VIDEO_STORAGE",               cfg["video_storage"]),
        (None, None),
        ("GVHMR_RESULTS_ROOT",          gvhmr["results"]),
        ("GVHMR_CALIB_OUTPUT",          gvhmr.get("calib_output", f"{gvhmr['results']}/../model_calibs/gvhmr_calib")),
        ("TWO_CAM_ANALYSIS",            cfg.get("two_cam_analysis", "FILL_IN")),
        ("GVHMR_MODEL_FOLDER",          gvhmr.get("body_models", f"{gvhmr['root']}/inputs/checkpoints/body_models")),
        ("GVHMR_VITPOSE_CKPT",        gvhmr.get("vitpose_ckpt", "")),
        ("GVHMR_DOCUMENTED_RESULTS_ROOT", f"{gvhmr['results']}/documented_results"),
        ("GVHMR_TRANSFER_STAGING",      f"{gvhmr['results']}/transfer_staging"),
        ("GVHMR_TARGET_FILE",           "world4d_fused.pkl"),
        (None, None),
        ("GVHMR_SESSION_DATA_ROOT",     cfg["data_root"]),
        ("GVHMR_CONDA_SH",              cfg["conda_sh"]),
        ("GVHMR_CONDA_ENV",             "gvhmr"),
        ("GVHMR_FFMPEG_MODULE",         cfg["ffmpeg_module"]),
        (None, None),
        ("PROMPTHMR_DIR",               f"{repo}/prompthmr"),
        ("DATASET_SUMMARY_DIR",         f"{repo}/dataset_summary"),
        ("DATASET_CONFIG",              f"{repo}/dataset_config.yaml"),
        ("TIMESTAMPS_DIR",              cfg["data_root"]),
        ("PROMPTHMR_DATA_ROOT",         cfg["prompthmr"].get("data_root", "")),
        ("PROMPTHMR_PRETRAIN_ROOT",     cfg["prompthmr"].get("pretrain_root", cfg["prompthmr"].get("data_root", ""))),
    ]
    return pairs


def build_tram_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    tram = cfg["tram"]
    pairs = [
        ("TRAM_DIR",             f"{repo}/tram"),
        ("TRAM_ROOT",            tram["root"]),
        ("TIMESTAMP_ROOT",       cfg.get("timestamp_root", "")),
        ("CALIB_ROOT",           cfg["calib_root"]),
        ("VIDEO_STORAGE",        cfg["video_storage"]),
        (None, None),
        ("TRAM_RESULTS_ROOT",    tram["results"]),
        ("TWO_CAM_ANALYSIS",     cfg.get("two_cam_analysis", "FILL_IN")),
        (None, None),
        ("TRAM_SESSION_DATA_ROOT", cfg["data_root"]),
        ("TRAM_CONDA_SH",        cfg["conda_sh"]),
        ("TRAM_CONDA_ENV",       "tram"),
        ("TRAM_FFMPEG_MODULE",   cfg["ffmpeg_module"]),
        ("PROMPTHMR_DATA_ROOT",  cfg["prompthmr"].get("data_root", "")),
        ("PROMPTHMR_PRETRAIN_ROOT", cfg["prompthmr"].get("pretrain_root", cfg["prompthmr"].get("data_root", ""))),
        (None, None),
        ("PROMPTHMR_DIR",        f"{repo}/prompthmr"),
        ("DATASET_SUMMARY_DIR",  f"{repo}/dataset_summary"),
        ("TIMESTAMPS_DIR",       cfg["data_root"]),
        ("DATASET_CONFIG",       f"{repo}/dataset_config.yaml"),
    ]
    return pairs


def build_genmo_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    genmo = cfg["genmo"]
    pairs = [
        ("GENMO_DIR",             f"{repo}/genmo"),
        ("GENMO_ROOT",            genmo["root"]),
        ("TIMESTAMP_ROOT",        cfg.get("timestamp_root", "")),
        ("VIDEO_STORAGE",         cfg["video_storage"]),
        (None, None),
        ("GENMO_RESULTS_ROOT",    genmo["results"]),
        ("GENMO_SESSION_DATA_ROOT", cfg["data_root"]),
        (None, None),
        ("GENMO_CONDA_SH",        cfg["conda_sh"]),
        ("GENMO_CONDA_ENV",       "genmo"),
        ("GENMO_FFMPEG_MODULE",   cfg["ffmpeg_module"]),
        ("GENMO_HMR2_CKPT",       genmo.get("hmr2_ckpt", "")),
        (None, None),
        ("PROMPTHMR_DIR",         f"{repo}/prompthmr"),
        ("CALIB_ROOT",            cfg["calib_root"]),
        ("TIMESTAMPS_DIR",        cfg["data_root"]),
        ("DATASET_SUMMARY_DIR",   f"{repo}/dataset_summary"),
        ("DATASET_CONFIG",        f"{repo}/dataset_config.yaml"),
        ("PROMPTHMR_DATA_ROOT",   cfg["prompthmr"].get("data_root", "")),
        ("PROMPTHMR_PRETRAIN_ROOT", cfg["prompthmr"].get("pretrain_root", cfg["prompthmr"].get("data_root", ""))),
        ("GENMO_CALIB_OUTPUT",    genmo.get("calib_output", f"{genmo['results']}/../model_calibs/genmo_calib")),
        ("PROMPTHMR_CONDA_SH",    cfg["prompthmr"].get("conda_sh", cfg["conda_sh"])),
        ("PROMPTHMR_CONDA_ENV",   cfg["prompthmr"].get("conda_env", "phmr_pt2.6")),
    ]
    return pairs


def build_prompthmr_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    phmr = cfg["prompthmr"]
    pairs = [
        ("PROMPTHMR_DIR",              f"{repo}/prompthmr"),
        ("TIMESTAMP_ROOT",             cfg.get("timestamp_root", "")),
        ("CALIB_ROOT",                 cfg["calib_root"]),
        ("VIDEO_STORAGE",              cfg["video_storage"]),
        (None, None),
        ("PROMPTHMR_RESULTS_ROOT",     phmr["results"]),
        ("PROMPTHMR_CALIB_OUTPUT",     phmr["calib_output"]),
        ("TWO_CAM_ANALYSIS",           cfg.get("two_cam_analysis", "FILL_IN")),
        (None, None),
        ("PROMPTHMR_CONDA_SH",         cfg["conda_sh"]),
        ("PROMPTHMR_CONDA_ENV",        phmr["conda_env"]),
        ("PROMPTHMR_FFMPEG_MODULE",    cfg["ffmpeg_module"]),
        (None, None),
        ("DATASET_SUMMARY_DIR",        f"{repo}/dataset_summary"),
        ("DATASET_CONFIG",             f"{repo}/dataset_config.yaml"),
        ("TIMESTAMPS_DIR",             cfg["data_root"]),
        ("PROMPTHMR_DATA_ROOT",        phmr.get("data_root", "")),
        ("PROMPTHMR_PRETRAIN_ROOT",    phmr.get("pretrain_root", phmr.get("data_root", ""))),
    ]
    return pairs


def build_temporal_video_alignment_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    pairs = [
        ("TEMPORAL_VIDEO_ALIGNMENT_DIR", f"{repo}/temporal_video_alignment"),
        ("DATASET_DIR",                  cfg["data_root"]),
    ]
    return pairs


def build_dataset_summary_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    ds = cfg.get("dataset_summary", {})
    pairs = [
        ("SOURCE_DIR",          ds.get("source_dir", cfg["data_root"])),
        ("RESULTS_DIR",         ds.get("results_dir", "")),
        ("FUSION_DIR",          ds.get("fusion_dir", "")),
        ("CALIB_ROOT",          cfg["calib_root"]),
        (None, None),
        ("GVHMR_RESULTS_ROOT",      cfg["gvhmr"]["results"]),
        ("TRAM_RESULTS_ROOT",       cfg["tram"]["results"]),
        ("GENMO_RESULTS_ROOT",      cfg["genmo"]["results"]),
        ("PROMPTHMR_RESULTS_ROOT",  cfg["prompthmr"]["results"]),
        ("WHAM_RESULTS_ROOT",       cfg["wham"]["results"]),
        (None, None),
        ("DATASET_CONFIG",      f"{repo}/dataset_config.yaml"),
    ]
    return pairs


def build_wham_env(cfg: dict) -> list[tuple[str | None, str | None]]:
    repo = cfg["repo_root"]
    wham = cfg["wham"]
    pairs = [
        ("WHAM_DIR",              f"{repo}/wham"),
        ("WHAM_ROOT",             wham["root"]),
        ("TIMESTAMP_ROOT",        cfg.get("timestamp_root", "")),
        ("CALIB_ROOT",            cfg["calib_root"]),
        ("VIDEO_STORAGE",         cfg["video_storage"]),
        (None, None),
        ("WHAM_RESULTS_ROOT",     wham["results"]),
        ("WHAM_CALIB_OUTPUT",     wham["calib_output"]),
        ("WHAM_SMPL_DIR",         wham["smpl_dir"]),
        ("TWO_CAM_ANALYSIS",      cfg.get("two_cam_analysis", "FILL_IN")),
        (None, None),
        ("WHAM_CONDA_SH",         cfg["conda_sh"]),
        ("WHAM_CONDA_ENV",        wham["conda_env"]),
        ("WHAM_FFMPEG_MODULE",    cfg["ffmpeg_module"]),
        (None, None),
        ("PROMPTHMR_DIR",         f"{repo}/prompthmr"),
        ("DATASET_SUMMARY_DIR",   f"{repo}/dataset_summary"),
        ("DATASET_CONFIG",        f"{repo}/dataset_config.yaml"),
        ("TIMESTAMPS_DIR",        cfg["data_root"]),
        ("PROMPTHMR_DATA_ROOT",   cfg["prompthmr"].get("data_root", "")),
        ("PROMPTHMR_PRETRAIN_ROOT", cfg["prompthmr"].get("pretrain_root", cfg["prompthmr"].get("data_root", ""))),
    ]
    return pairs


def write_config_env(path: Path, header_comment: str, pairs: list, env_name: str):
    lines = [
        f"# {header_comment}",
        "# Bash scripts can source this file directly.",
        "# Python scripts load the same keys through config.py.",
        f"# Generated by switch_env.py for environment: {env_name}",
        "",
    ]
    for key, value in pairs:
        if key is None:
            lines.append("")
        else:
            lines.append(f"{key}={fmt(value)}")
    lines.append("")
    path.write_text("\n".join(lines))


def check_fill_ins(pairs: list, model: str):
    for key, value in pairs:
        if key is not None:
            warn_fill_in(f"{model}/{key}", str(value))


def main():
    data = load_yaml()
    environments = data.get("environments", {})

    # Determine target environment
    if len(sys.argv) > 1:
        env_name = sys.argv[1]
        if env_name not in environments:
            available = ", ".join(environments.keys())
            sys.exit(f"Unknown environment '{env_name}'. Available: {available}")
        set_active_in_file(env_name)
        print(f"Switched active environment to: {env_name}")
    else:
        env_name = data.get("active")
        if not env_name:
            sys.exit("No 'active' key found in environments.yaml. Pass an env name as argument.")
        if env_name not in environments:
            available = ", ".join(environments.keys())
            sys.exit(f"Active environment '{env_name}' not found. Available: {available}")
        print(f"Using active environment: {env_name}")

    cfg = environments[env_name]
    print()

    # Generate gvhmr/config.env
    gvhmr_pairs = build_gvhmr_env(cfg)
    check_fill_ins(gvhmr_pairs, "gvhmr")
    write_config_env(
        REPO_ROOT / "gvhmr" / "config.env",
        "Shared GVHMR paths and runtime settings.",
        gvhmr_pairs,
        env_name,
    )
    print("  Wrote gvhmr/config.env")

    # Generate tram/config.env
    tram_pairs = build_tram_env(cfg)
    check_fill_ins(tram_pairs, "tram")
    write_config_env(
        REPO_ROOT / "tram" / "config.env",
        "Shared TRAM paths and runtime settings.",
        tram_pairs,
        env_name,
    )
    print("  Wrote tram/config.env")

    # Generate genmo/config.env
    genmo_pairs = build_genmo_env(cfg)
    check_fill_ins(genmo_pairs, "genmo")
    write_config_env(
        REPO_ROOT / "genmo" / "config.env",
        "Shared GENMO paths and runtime settings.",
        genmo_pairs,
        env_name,
    )
    print("  Wrote genmo/config.env")

    # Generate prompthmr/config.env
    phmr_pairs = build_prompthmr_env(cfg)
    check_fill_ins(phmr_pairs, "prompthmr")
    write_config_env(
        REPO_ROOT / "prompthmr" / "config.env",
        "Shared PromptHMR paths and runtime settings.",
        phmr_pairs,
        env_name,
    )
    print("  Wrote prompthmr/config.env")

    # Generate wham/config.env
    wham_pairs = build_wham_env(cfg)
    check_fill_ins(wham_pairs, "wham")
    write_config_env(
        REPO_ROOT / "wham" / "config.env",
        "Shared WHAM paths and runtime settings.",
        wham_pairs,
        env_name,
    )
    print("  Wrote wham/config.env")

    # Generate temporal_video_alignment/config.env
    tva_pairs = build_temporal_video_alignment_env(cfg)
    check_fill_ins(tva_pairs, "temporal_video_alignment")
    write_config_env(
        REPO_ROOT / "temporal_video_alignment" / "config.env",
        "Temporal video alignment paths.",
        tva_pairs,
        env_name,
    )
    print("  Wrote temporal_video_alignment/config.env")

    # Generate dataset_summary/config.env
    ds_pairs = build_dataset_summary_env(cfg)
    check_fill_ins(ds_pairs, "dataset_summary")
    write_config_env(
        REPO_ROOT / "dataset_summary" / "config.env",
        "Dataset summary paths and runtime settings.",
        ds_pairs,
        env_name,
    )
    print("  Wrote dataset_summary/config.env")

    print()
    print("Done. Run your scripts as usual — they will pick up the new paths.")


if __name__ == "__main__":
    main()

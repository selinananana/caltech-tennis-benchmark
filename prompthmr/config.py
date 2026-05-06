import os
from pathlib import Path


CONFIG_PATH = Path(__file__).with_name("config.env")


def _parse_value(raw_value):
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return os.path.expanduser(os.path.expandvars(value))


def _load_env_file(path):
    data = {}
    if not path.is_file():
        return data

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):]
        if "=" not in stripped:
            continue

        key, raw_value = stripped.split("=", 1)
        data[key.strip()] = _parse_value(raw_value)

    return data


_FILE_CONFIG = _load_env_file(CONFIG_PATH)


def get_config(name, default=None):
    return os.environ.get(name, _FILE_CONFIG.get(name, default))


PROMPTHMR_DIR = Path(get_config("PROMPTHMR_DIR", Path(__file__).resolve().parent)).resolve()
TIMESTAMP_ROOT = get_config("TIMESTAMP_ROOT", "")
CALIB_ROOT = get_config("CALIB_ROOT", "")
VIDEO_STORAGE = get_config("VIDEO_STORAGE", "")

PROMPTHMR_RESULTS_ROOT = get_config("PROMPTHMR_RESULTS_ROOT", "")
PROMPTHMR_CALIB_OUTPUT = get_config("PROMPTHMR_CALIB_OUTPUT", "")

PROMPTHMR_CONDA_SH = get_config("PROMPTHMR_CONDA_SH", "")
PROMPTHMR_CONDA_ENV = get_config("PROMPTHMR_CONDA_ENV", "phmr_pt2.6")
PROMPTHMR_FFMPEG_MODULE = get_config("PROMPTHMR_FFMPEG_MODULE", "")

DATASET_SUMMARY_DIR = get_config("DATASET_SUMMARY_DIR", "")
DATASET_CONFIG = get_config("DATASET_CONFIG", "")
TIMESTAMPS_DIR = get_config("TIMESTAMPS_DIR", "")
PROMPTHMR_DATA_ROOT = get_config("PROMPTHMR_DATA_ROOT", "")
PROMPTHMR_PRETRAIN_ROOT = get_config("PROMPTHMR_PRETRAIN_ROOT", PROMPTHMR_DATA_ROOT)

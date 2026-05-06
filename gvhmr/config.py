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


GVHMR_DIR = Path(get_config("GVHMR_DIR", Path(__file__).resolve().parent)).resolve()
GVHMR_ROOT = Path(get_config("GVHMR_ROOT", GVHMR_DIR.parent / "GVHMR")).resolve()
TIMESTAMP_ROOT = Path(get_config("TIMESTAMP_ROOT", GVHMR_DIR.parent / "timestamps")).resolve()
CALIB_ROOT = Path(get_config("CALIB_ROOT", GVHMR_DIR.parent / "calibration_results")).resolve()
VIDEO_STORAGE = Path(get_config("VIDEO_STORAGE", GVHMR_DIR.parent / "videos")).resolve()

GVHMR_RESULTS_ROOT = Path(
    get_config("GVHMR_RESULTS_ROOT", GVHMR_DIR / "results")
).resolve()
GVHMR_DOCUMENTED_RESULTS_ROOT = Path(
    get_config("GVHMR_DOCUMENTED_RESULTS_ROOT", GVHMR_DIR / "documented_results")
).resolve()
GVHMR_TRANSFER_STAGING = Path(
    get_config("GVHMR_TRANSFER_STAGING", GVHMR_DIR / "transfer_staging")
).resolve()
GVHMR_TARGET_FILE = get_config("GVHMR_TARGET_FILE", "world4d_fused.pkl")

GVHMR_SESSION_DATA_ROOT = Path(
    get_config("GVHMR_SESSION_DATA_ROOT", VIDEO_STORAGE)
).resolve()
GVHMR_CONDA_SH = get_config("GVHMR_CONDA_SH", "")
GVHMR_CONDA_ENV = get_config("GVHMR_CONDA_ENV", "gvhmr")
GVHMR_FFMPEG_MODULE = get_config("GVHMR_FFMPEG_MODULE", "")
GVHMR_VITPOSE_CKPT = get_config("GVHMR_VITPOSE_CKPT", "")

MODEL_FOLDER = Path(
    get_config("GVHMR_MODEL_FOLDER", GVHMR_ROOT / "inputs" / "checkpoints" / "body_models")
).resolve()

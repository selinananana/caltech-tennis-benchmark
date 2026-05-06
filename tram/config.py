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


TRAM_DIR = Path(get_config("TRAM_DIR", Path(__file__).resolve().parent)).resolve()
TRAM_ROOT = Path(get_config("TRAM_ROOT", TRAM_DIR.parent / "tram_repo")).resolve()
TIMESTAMP_ROOT = Path(get_config("TIMESTAMP_ROOT", TRAM_DIR.parent / "timestamps")).resolve()
CALIB_ROOT = Path(
    get_config(
        "CALIB_ROOT",
        TRAM_DIR.parent / "camera_pose_recovery" / "calibration_results",
    )
).resolve()
VIDEO_STORAGE = Path(get_config("VIDEO_STORAGE", TRAM_DIR.parent / "videos")).resolve()

TRAM_RESULTS_ROOT = Path(
    get_config("TRAM_RESULTS_ROOT", TRAM_DIR / "results")
).resolve()
TRAM_SESSION_DATA_ROOT = Path(
    get_config("TRAM_SESSION_DATA_ROOT", VIDEO_STORAGE)
).resolve()
TRAM_CONDA_SH = get_config("TRAM_CONDA_SH", "")
TRAM_CONDA_ENV = get_config("TRAM_CONDA_ENV", "tram")
TRAM_FFMPEG_MODULE = get_config("TRAM_FFMPEG_MODULE", "")

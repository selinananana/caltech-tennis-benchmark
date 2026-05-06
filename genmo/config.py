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


GENMO_DIR = Path(get_config("GENMO_DIR", Path(__file__).resolve().parent)).resolve()
GENMO_ROOT = Path(get_config("GENMO_ROOT", GENMO_DIR.parent / "GENMO")).resolve()
TIMESTAMP_ROOT = Path(get_config("TIMESTAMP_ROOT", GENMO_DIR.parent / "timestamps")).resolve()
VIDEO_STORAGE = Path(get_config("VIDEO_STORAGE", GENMO_DIR.parent / "videos")).resolve()

GENMO_RESULTS_ROOT = Path(
    get_config("GENMO_RESULTS_ROOT", GENMO_DIR / "results")
).resolve()
GENMO_SESSION_DATA_ROOT = Path(
    get_config("GENMO_SESSION_DATA_ROOT", VIDEO_STORAGE)
).resolve()

GENMO_CONDA_SH = get_config("GENMO_CONDA_SH", "")
GENMO_CONDA_ENV = get_config("GENMO_CONDA_ENV", "genmo")
GENMO_FFMPEG_MODULE = get_config("GENMO_FFMPEG_MODULE", "")
GENMO_HMR2_CKPT = get_config("GENMO_HMR2_CKPT", "")

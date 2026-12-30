"""Reads the confidential settings (data paths, study-area coordinates) from .env.

The .env file is not committed; copy .env.example to .env and fill it in. Relative paths are
resolved against the folder that contains this file.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
ENV_FILE = REPO_ROOT / ".env"


def _read_env(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: copy .env.example to .env and fill it in.")
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


_ENV = _read_env(ENV_FILE)


def _get(key):
    if not _ENV.get(key):
        raise KeyError(f"{key} is missing or empty in {ENV_FILE}")
    return _ENV[key]


def _path(key):
    path = Path(_get(key))
    return path if path.is_absolute() else REPO_ROOT / path


def _bounds(area, max_lon_inclusive):
    keys = ("min_lat", "max_lat", "min_lon", "max_lon")
    bounds = {k: float(_get(f"AREA_{area}_{k.upper()}")) for k in keys}
    return dict(bounds, max_lon_inclusive=max_lon_inclusive)


COVERAGE_CSV = _path("COVERAGE_CSV")   # coverage bins
TOPOLOGY_CSV = _path("TOPOLOGY_CSV")   # existing base stations
CORINE_PATHS = {area: _path(f"CORINE_AREA_{area}") for area in ("A", "B")}
DEM_PATH = _path("DEM_PATH")
OUTPUT_DIR = _path("OUTPUT_DIR")

PROJ_CRS = _get("PROJ_CRS")   # projected CRS (metres) of the study region
# Area A excludes its eastern edge, Area B includes it.
AREA_BOUNDS = {"A": _bounds("A", False), "B": _bounds("B", True)}

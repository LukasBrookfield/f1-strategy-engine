import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from f1_strategy_engine.constants import CONFIG_PATH, PointInTimeMode


@dataclass(frozen=True)
class FuelConfig:
    kg_per_lap: float
    s_per_kg: float


@dataclass(frozen=True)
class Config:
    train_seasons: tuple[int, ...]
    holdout_season: int
    raw_dir: Path
    cache_dir: Path
    results_dir: Path
    pit_mode: PointInTimeMode
    fuel: FuelConfig


CONFIG_ENV_VAR = "F1SE_CONFIG"


def find_config_path(start: Path | None = None) -> Path:
    """The config file: $F1SE_CONFIG if set, else the nearest CONFIG_PATH upwards.

    Searching from the working directory up to the filesystem root means `f1se`
    works from any folder inside the repo (notebooks/, src/, ...), not just its root.
    """
    if override := os.environ.get(CONFIG_ENV_VAR):
        return Path(override)

    start = Path.cwd() if start is None else start
    for directory in (start, *start.parents):
        candidate = directory / CONFIG_PATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No {CONFIG_PATH} in {start} or any parent; run from inside the repo "
        f"or set {CONFIG_ENV_VAR}."
    )


def _resolve(path: str, root: Path) -> Path:
    """Relative paths in the config are relative to the repo root, not the cwd."""
    return Path(path) if Path(path).is_absolute() else root / path


@lru_cache(maxsize=1)
def get_config() -> Config:
    config_path = find_config_path()
    with open(config_path) as file:
        yaml_config = yaml.safe_load(file)

    # configs/base.yaml -> the repo root is two levels up
    root = config_path.resolve().parent.parent
    train_seasons = tuple(yaml_config["train_seasons"])
    holdout_season = yaml_config["holdout_season"]
    raw_dir = _resolve(yaml_config["raw_dir"], root)
    cache_dir = _resolve(yaml_config["cache_dir"], root)
    results_dir = _resolve(yaml_config["results_dir"], root)
    pit_mode = PointInTimeMode(yaml_config["pit_mode"])
    fuel = FuelConfig(**yaml_config["fuel"])
    return Config(
        train_seasons,
        holdout_season,
        raw_dir,
        cache_dir,
        results_dir,
        pit_mode,
        fuel,
    )

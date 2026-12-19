"""Configuration loading and path normalization."""

from pathlib import Path
import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    config["_root"] = path.parent.parent
    return config


def rooted(config: dict, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else config["_root"] / candidate

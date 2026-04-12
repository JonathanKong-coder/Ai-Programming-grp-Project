from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _ensure_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping/object in the YAML config.")
    return value


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load project config from a YAML file."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config = _ensure_mapping(config, "Top-level config")
    for key in ["paths", "data_sources", "schema", "model"]:
        if key not in config:
            raise ValueError(f"Missing required config section: {key}")
    _ensure_mapping(config["paths"], "Config section 'paths'")
    _ensure_mapping(config["schema"], "Config section 'schema'")
    _ensure_mapping(config["model"], "Config section 'model'")
    if not isinstance(config["data_sources"], list):
        raise ValueError("Config section 'data_sources' must be a list.")

    return config


def resolve_path(project_root: Path, path_value: str) -> Path:
    """Resolve configured path values relative to project root."""
    return (project_root / path_value).resolve()


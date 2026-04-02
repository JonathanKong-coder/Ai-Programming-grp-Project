from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load project config from a YAML file."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(project_root: Path, path_value: str) -> Path:
    """Resolve configured path values relative to project root."""
    return (project_root / path_value).resolve()


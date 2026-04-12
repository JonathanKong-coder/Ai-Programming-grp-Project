from __future__ import annotations

import sys
from pathlib import Path
import importlib

import pytest

# Ensure src/ is importable when the file is checked directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

load_config = importlib.import_module("hk_housing.config").load_config


def test_load_config_rejects_missing_sections(tmp_path: Path) -> None:
    config_path = tmp_path / "bad_config.yaml"
    config_path.write_text("paths: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required config section"):
        load_config(config_path)


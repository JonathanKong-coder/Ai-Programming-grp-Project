from __future__ import annotations

import argparse
import json
from pathlib import Path

from hk_housing.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HK housing price prediction training pipeline"
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_pipeline(
        config_path=Path(args.config),
        project_root=Path(args.project_root),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()


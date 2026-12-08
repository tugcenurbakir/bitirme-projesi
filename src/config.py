"""Central configuration loader and path helper for the Emotion Capstone project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.json"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load the project JSON configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(relative_or_abs: str) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)

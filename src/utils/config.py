from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML config and attach a stable project root.

    Relative paths inside the config are resolved against the directory
    containing the config file (typically <repo>/configs), so the effective
    root becomes config_dir.parent.
    """
    p = Path(path).expanduser().resolve()
    with open(p, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    cfg["__config_path"] = str(p)
    cfg["__config_dir"] = str(p.parent)
    cfg["__project_root"] = str(p.parent.parent)
    return cfg


def deep_get(d: Dict[str, Any], keys: str, default=None):
    cur: Any = d
    for k in keys.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

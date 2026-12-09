from pathlib import Path

import pytest

from src.utils.config import load_config


@pytest.fixture
def legacy_dataset_config():
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "configs/paper.yaml")
    for key in ("load_csv", "meteo_csv"):
        relative = cfg["data"][key]
        path = root / relative
        if not path.exists():
            pytest.skip(f"Historical Gate 1/2 input is outside the public archive: {relative}")
        cfg["data"][key] = str(path)
    return cfg

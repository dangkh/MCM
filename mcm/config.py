"""Dataset configuration (configs/<dataset>.yaml on top of configs/default.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(dataset: str) -> Dict[str, Any]:
    path = ROOT / "configs" / f"{dataset}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in (ROOT / "configs").glob("*.yaml") if p.stem != "default")
        raise FileNotFoundError(f"no config for dataset {dataset!r}; available: {known}")
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    for key, value in yaml.safe_load(path.read_text(encoding="utf-8")).items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    cfg["dataset"] = dataset
    return cfg

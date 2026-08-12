"""
Utility functions for person-wise k-fold evaluation of hybrid Transformer models
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path) -> SimpleNamespace:
    """
    Load a YAML config.

    Supports both plain config files and saved run configs with the structure:
        {"config": ..., "run_info": ...}
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if isinstance(data, dict) and "config" in data:
        data = data["config"]

    cfg = dict_to_namespace(data)
    normalize_legacy_config(cfg)
    return cfg


def normalize_legacy_config(cfg: SimpleNamespace) -> None:
    """
    Keep this intentionally small.

    Some of the user's older configs do not contain model.feature_type because
    mu was the implicit default. We make that default explicit here.
    """
    if not hasattr(cfg.model, "feature_type") or cfg.model.feature_type is None:
        cfg.model.feature_type = "mu"


def dict_to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [dict_to_namespace(v) for v in value]
    return value


def namespace_to_dict(value: Any) -> Any:
    if isinstance(value, SimpleNamespace):
        return {k: namespace_to_dict(v) for k, v in vars(value).items()}
    if isinstance(value, list):
        return [namespace_to_dict(v) for v in value]
    if isinstance(value, tuple):
        return [namespace_to_dict(v) for v in value]
    return value


def project_path(path_value: str) -> str:
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str(PROJECT_ROOT / path)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def get_encoder_state(cfg: SimpleNamespace) -> str:
    state = cfg.experiment.encoder_state
    if state not in {"frozen", "part_unfr", "partially_unfrozen"}:
        raise ValueError(
            f"Unsupported encoder_state={state!r}. "
            "Expected 'frozen', 'part_unfr', or 'partially_unfrozen'."
        )
    return state


def is_part_unfrozen(cfg: SimpleNamespace) -> bool:
    return get_encoder_state(cfg) in {"part_unfr", "partially_unfrozen"}


def make_kfold_output_root(cfg: SimpleNamespace, out_dir: str | None) -> Path:
    base_out = Path(out_dir) if out_dir is not None else Path(cfg.logging.out_dir)
    run_name = f"model{cfg.logging.model_number}_{get_encoder_state(cfg)}"
    return base_out / "kfold" / run_name


def ensure_xai_defaults(cfg: SimpleNamespace) -> None:
    """
    The existing training loop expects cfg.xai to exist before saving configs.
    """
    if getattr(cfg, "xai", None) is not None:
        return

    cfg.xai = SimpleNamespace(
        video_id=None,
        split="test",
        out_root="data/output/xai",
        save_frames=True,
        save_video=True,
        save_json=True,
        topk=5,
        ig_steps=50,
    )

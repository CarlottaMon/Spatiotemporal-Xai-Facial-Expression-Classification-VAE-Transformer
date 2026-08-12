#!/usr/bin/env python3
"""
Repeat selected Transformer training configurations with different random seeds.

For each base configuration and each seed, the script:
- creates a temporary copy of the configuration,
- replaces training.seed,
- selects the training module based on experiment.encoder_state,
- starts the corresponding training run.

Supports model_number strings such as:
- 13
- 13a
- 13c
- 13_longE
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


DEFAULT_SEEDS = [11, 22, 33, 42, 44, 55, 66, 77, 88, 99, 111]


def load_yaml(path: Path) -> dict:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: Path) -> None:
    """Save a configuration dictionary as YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def get_encoder_state(cfg: dict) -> str:
    """Return and validate the configured VAE encoder state."""
    experiment = cfg.get("experiment", {})
    state = experiment.get("encoder_state", None)

    if state is None:
        raise ValueError("Config has no experiment.encoder_state")

    return str(state).strip()


def get_train_module(encoder_state: str) -> str:
    """Return the training module matching the configured encoder state."""
    if encoder_state == "frozen":
        return "src.hybrid.train.train_frozen"

    if encoder_state in {"part_unfr", "partially_unfrozen"}:
        return "src.hybrid.train.train_part_unfrozen"

    raise ValueError(f"Unknown encoder_state: {encoder_state}")


def sanitize_name(text: str) -> str:
    """Convert a string into a filename-safe model identifier."""
    text = str(text).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9_\-]", "_", text)
    return text


def get_model_tag(cfg: dict, fallback_stem: str) -> str:
    """Build a model identifier for generated repeat-run configurations."""
    logging_cfg = cfg.get("logging", {})
    model_number = logging_cfg.get("model_number", None)
    encoder_state = get_encoder_state(cfg)

    if model_number is not None:
        model_number = sanitize_name(str(model_number))
        return f"model{model_number}_{encoder_state}"

    return f"{sanitize_name(fallback_stem)}_{encoder_state}"


def make_repeat_config(base_cfg: dict, seed: int) -> dict:
    """Create a copy of a base configuration with the specified training seed."""
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    cfg.setdefault("training", {})
    cfg["training"]["seed"] = int(seed)

    if "logging" in cfg and "model_number" in cfg["logging"]:
        cfg["logging"]["model_number"] = str(cfg["logging"]["model_number"]).strip()

    return cfg


def run_command(cmd: list[str], dry_run: bool = False, cwd: Path | None = None) -> int:
    """Run a training command and return its process exit code."""
    print("\n>>>", " ".join(cmd))

    if dry_run:
        return 0

    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode


def main() -> None:
    """Create the repeat configurations and execute the requested training runs."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project_root",
        type=str,
        default="/home/monath/ma-carlotta-monath",
    )

    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        required=True,
        help="Base config YAML files to repeat",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Same seed list for all selected models",
    )

    parser.add_argument(
        "--tmp_dir",
        type=str,
        default="tmp_configs",
    )

    parser.add_argument(
        "--python_bin",
        type=str,
        default=sys.executable,
    )

    parser.add_argument(
        "--stop_on_error",
        action="store_true",
    )

    parser.add_argument(
        "--dry_run",
        action="store_true",
    )

    parser.add_argument(
        "--clean_tmp_dir",
        action="store_true",
    )

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    tmp_dir = Path(args.tmp_dir).resolve()

    if args.clean_tmp_dir and tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_jobs: list[tuple[Path, int, Path, str]] = []

    for config_str in args.configs:
        base_config_path = Path(config_str).resolve()
        base_cfg = load_yaml(base_config_path)

        encoder_state = get_encoder_state(base_cfg)
        _ = get_train_module(encoder_state)

        model_tag = get_model_tag(base_cfg, base_config_path.stem)

        for seed in args.seeds:
            repeat_cfg = make_repeat_config(base_cfg, seed)

            out_name = f"{model_tag}_seed{seed}.yaml"
            out_path = tmp_dir / model_tag / out_name
            save_yaml(repeat_cfg, out_path)

            all_jobs.append((out_path, seed, base_config_path, model_tag))

    print("\n=== PLANNED RUNS ===")
    for cfg_path, seed, base_path, model_tag in all_jobs:
        print(f"model={model_tag} | base={base_path.name} | seed={seed} | temp={cfg_path}")

    results: list[tuple[str, int, str]] = []

    for cfg_path, seed, base_path, model_tag in all_jobs:
        cfg = load_yaml(cfg_path)
        encoder_state = get_encoder_state(cfg)
        train_module = get_train_module(encoder_state)

        cmd = [
            args.python_bin,
            "-m",
            train_module,
            f"--config={cfg_path}",
        ]

        return_code = run_command(cmd, dry_run=args.dry_run, cwd=project_root)

        if return_code != 0:
            print(f"\nFAILED: model={model_tag}, base={base_path.name}, seed={seed}, config={cfg_path}")
            results.append((model_tag, seed, "FAILED"))

            if args.stop_on_error:
                raise SystemExit(return_code)
        else:
            results.append((model_tag, seed, "OK"))

    print("\n=== DONE ===")

    ok = [(m, s) for m, s, r in results if r == "OK"]
    failed = [(m, s) for m, s, r in results if r == "FAILED"]

    print(f"\nTotal: {len(results)} | OK: {len(ok)} | FAILED: {len(failed)}")

    if ok:
        print("\nSuccessfully trained:")
        for model_tag, seed in ok:
            print(f"  OK      {model_tag}  seed={seed}")

    if failed:
        print("\nFailed:")
        for model_tag, seed in failed:
            print(f"  FAILED  {model_tag}  seed={seed}")


if __name__ == "__main__":
    main()
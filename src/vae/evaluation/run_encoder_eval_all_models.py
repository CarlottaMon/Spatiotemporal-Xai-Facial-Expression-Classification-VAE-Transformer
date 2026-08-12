#!/usr/bin/env python3

import argparse
import copy
import re
import subprocess
import sys
from pathlib import Path

import yaml


"""Wrapper script to run encoder evaluation for multiple VAE models.

Important:
- This wrapper does not invent temporal defaults.
- If fps/t_start/t_end are passed via CLI, they are written explicitly.
- If they are not passed, the original model config values are preserved.
- If frames_per_video is set but no usable temporal window exists, the script fails
  instead of silently using an implicit default.
"""


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def find_run_dir(vae_root: Path, model_id: str) -> Path | None:
    candidates = sorted(vae_root.glob(f"{model_id}_vae_betatc_*"))
    if not candidates:
        return None
    return candidates[-1]


def find_config(config_root: Path, run_dir: Path, model_id: str) -> Path | None:
    for ext in ("yaml", "yml"):
        exact = config_root / f"{run_dir.name}.{ext}"
        if exact.exists():
            return exact

    for ext in ("yaml", "yml"):
        candidates = sorted(config_root.glob(f"{model_id}_vae_betatc_*.{ext}"))
        if candidates:
            return candidates[-1]

    return None


def find_checkpoint(run_dir: Path) -> Path | None:
    preferred = [
        run_dir / "vae_best.pt",
        run_dir / "best.pt",
        run_dir / "last.pt",
    ]

    for p in preferred:
        if p.exists():
            return p

    candidates = sorted(run_dir.glob("*.pt"))
    if not candidates:
        return None

    def key(path: Path):
        m = re.search(r"epoch[_-]?(\d+)", path.name)
        if m:
            return (1, int(m.group(1)), path.name)
        return (0, 0, path.name)

    return sorted(candidates, key=key)[-1]


def normalize_config(raw_cfg: dict) -> dict:
    if "config" in raw_cfg and isinstance(raw_cfg["config"], dict):
        return raw_cfg["config"]
    return raw_cfg


def remove_obsolete_keys(cfg: dict) -> dict:
    reconstruction = cfg.get("evaluation", {}).get("reconstruction", {})
    reconstruction.pop("split_name", None)
    return cfg


def _set_if_not_none(target: dict, key: str, value):
    if value is not None:
        target[key] = value


def prepare_eval_config(
    original_cfg: dict,
    model_id: str,
    run_dir: Path,
    ckpt_path: Path,
    frames_root: Path,
    out_root: Path,
    frames_per_video: int | None,
    fps: int | None,
    t_start: float | None,
    t_end: float | None,
    encoder_batch_size: int,
    encoder_num_workers: int,
    encoder_sample_pairs: int,
    encoder_seed: int,
) -> dict:
    cfg = copy.deepcopy(original_cfg)
    cfg = normalize_config(cfg)
    cfg = remove_obsolete_keys(cfg)

    cfg.setdefault("data", {})
    cfg.setdefault("training", {})
    cfg.setdefault("evaluation", {})
    cfg["evaluation"].setdefault("encoder", {})
    cfg["evaluation"].setdefault("reconstruction", {})
    cfg["evaluation"].setdefault("linear_probe", {})
    cfg.setdefault("logging", {})

    # Root paths and checkpoint
    cfg["data"]["frames_root"] = str(frames_root)
    cfg["evaluation"]["out_dir"] = str(out_root)
    cfg["evaluation"]["encoder"]["ckpt_path"] = str(ckpt_path)
    cfg["evaluation"]["reconstruction"]["ckpt_path"] = str(ckpt_path)
    cfg["evaluation"]["linear_probe"]["ckpt_path"] = str(ckpt_path)

    # Explicit optional data overrides.
    # If these are not passed, the original config values stay unchanged.
    _set_if_not_none(cfg["data"], "frames_per_video", frames_per_video)
    _set_if_not_none(cfg["data"], "fps", fps)
    _set_if_not_none(cfg["data"], "t_start", t_start)
    _set_if_not_none(cfg["data"], "t_end", t_end)

    # Safety check: no hidden temporal defaults.
    uses_even_sampling = cfg["data"].get("frames_per_video") is not None
    uses_single_second = cfg["data"].get("select_frame_at_sec") is not None
    has_window = cfg["data"].get("t_start") is not None and cfg["data"].get("t_end") is not None

    if uses_even_sampling and not uses_single_second and not has_window:
        raise ValueError(
            f"Model {model_id}: frames_per_video is set, but no temporal window is defined. "
            "Pass --fps, --t_start and --t_end explicitly, or keep frames_per_video unset."
        )

    # Encoder evaluation settings: explicit, no hidden sample-pair/seed defaults.
    enc = cfg["evaluation"]["encoder"]
    enc["split"] = "train"
    enc["batch_size"] = encoder_batch_size
    enc["num_workers"] = encoder_num_workers
    enc["max_images"] = None
    enc["sample_pairs"] = encoder_sample_pairs
    enc["seed"] = encoder_seed
    enc["debug"] = False
    enc["temporal_aligned"] = False

    # Reconstruction defaults only for config completeness; actual reconstruction runs
    # can still override split via CLI.
    rec = cfg["evaluation"]["reconstruction"]
    rec["split"] = rec.get("split", "test")
    rec["batch_size"] = rec.get("batch_size", encoder_batch_size)
    rec["num_workers"] = rec.get("num_workers", encoder_num_workers)
    rec["n_batches"] = rec.get("n_batches", None)
    rec["save_examples"] = rec.get("save_examples", 0)

    cfg["logging"]["out_dir"] = str(out_root)
    cfg["logging"]["model_number"] = str(model_id)
    cfg["logging"]["run_name"] = f"vae_encoder_eval_{model_id}"
    cfg["logging"]["notes"] = (
        f"explicit_encoder_eval_from_{run_dir.name}; "
        f"frames_per_video={cfg['data'].get('frames_per_video')}; "
        f"fps={cfg['data'].get('fps')}; "
        f"t_start={cfg['data'].get('t_start')}; "
        f"t_end={cfg['data'].get('t_end')}; "
        f"sample_pairs={encoder_sample_pairs}; "
        f"encoder_seed={encoder_seed}"
    )

    return cfg


def run_eval(config_path: Path, temporal_aligned: bool, python_bin: str, dry_run: bool) -> int:
    cmd = [
        python_bin,
        "src/vae/evaluation/vae_eval_encoder.py",
        "--config",
        str(config_path),
        "--config.evaluation.encoder.temporal_aligned",
        "true" if temporal_aligned else "false",
    ]

    print("\n>>>", " ".join(cmd))

    if dry_run:
        return 0

    return subprocess.run(cmd).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_root", type=str, required=True)
    parser.add_argument("--config_root", type=str, required=True)
    parser.add_argument("--frames_root", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--models", type=str, nargs="+", required=True)

    # Optional data overrides. If omitted, original config values are preserved.
    parser.add_argument("--frames_per_video", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--t_start", type=float, default=None)
    parser.add_argument("--t_end", type=float, default=None)

    # Required encoder evaluation settings: no hidden defaults.
    parser.add_argument("--encoder_batch_size", type=int, required=True)
    parser.add_argument("--encoder_num_workers", type=int, required=True)
    parser.add_argument("--encoder_sample_pairs", type=int, required=True)
    parser.add_argument("--encoder_seed", type=int, required=True)

    parser.add_argument("--python_bin", type=str, default=sys.executable)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    args = parser.parse_args()

    vae_root = Path(args.vae_root)
    config_root = Path(args.config_root)
    frames_root = Path(args.frames_root)
    out_root = Path(args.out_root)

    out_root.mkdir(parents=True, exist_ok=True)

    for model_id in args.models:
        run_dir = find_run_dir(vae_root, model_id)

        if run_dir is None:
            print(f"[SKIP] Kein Run gefunden für Modell {model_id}")
            continue

        cfg_path = find_config(config_root, run_dir, model_id)

        if cfg_path is None:
            print(f"[SKIP] Keine Config gefunden für Modell {model_id} in {config_root}")
            continue

        ckpt_path = find_checkpoint(run_dir)

        if ckpt_path is None:
            print(f"[SKIP] Kein Checkpoint gefunden in {run_dir}")
            continue

        print("")
        print("=" * 80)
        print(f"MODEL {model_id}")
        print(f"RUN_DIR: {run_dir}")
        print(f"CONFIG:  {cfg_path}")
        print(f"CKPT:    {ckpt_path}")
        print("=" * 80)

        try:
            original_cfg = load_yaml(cfg_path)
            eval_cfg = prepare_eval_config(
                original_cfg=original_cfg,
                model_id=model_id,
                run_dir=run_dir,
                ckpt_path=ckpt_path,
                frames_root=frames_root,
                out_root=out_root,
                frames_per_video=args.frames_per_video,
                fps=args.fps,
                t_start=args.t_start,
                t_end=args.t_end,
                encoder_batch_size=args.encoder_batch_size,
                encoder_num_workers=args.encoder_num_workers,
                encoder_sample_pairs=args.encoder_sample_pairs,
                encoder_seed=args.encoder_seed,
            )
        except Exception as e:
            print(f"[ERROR] Could not prepare config for model {model_id}: {repr(e)}")
            if args.stop_on_error:
                raise
            continue

        model_out_dir = out_root / model_id
        model_out_dir.mkdir(parents=True, exist_ok=True)

        eval_config_path = model_out_dir / "eval_config.yaml"
        save_yaml(eval_cfg, eval_config_path)

        for temporal_aligned in [False, True]:
            status = run_eval(
                config_path=eval_config_path,
                temporal_aligned=temporal_aligned,
                python_bin=args.python_bin,
                dry_run=args.dry_run,
            )

            if status != 0:
                print(f"[ERROR] Failed model={model_id}, temporal_aligned={temporal_aligned}")
                if args.stop_on_error:
                    raise SystemExit(status)


if __name__ == "__main__":
    main()

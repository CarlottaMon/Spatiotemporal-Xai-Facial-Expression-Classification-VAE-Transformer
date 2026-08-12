#!/usr/bin/env python3

"""
Validate saved hybrid model runs and their configuration-checkpoint consistency.

For each run directory, the script:
- locates the saved configuration and model checkpoint,
- loads the checkpoint state dictionary,
- identifies the final classifier weight matrix,
- checks whether its output dimension matches config.model.num_classes,
- checks whether its input dimension matches config.model.d_model,
- reports runs with missing files, loading errors, or dimension mismatches.

Only problematic runs are printed. An optional JSON report can be written with
--out_json.
"""

import os
import json
import argparse
from glob import glob

import torch
import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
    return ckpt


def get_nested(d, keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def resolve_cfg_root(cfg_raw):
    if "config" in cfg_raw and isinstance(cfg_raw["config"], dict):
        return cfg_raw["config"]
    return cfg_raw


def find_config(run_dir):
    cfgs = sorted(glob(os.path.join(run_dir, "*_config.yaml")))
    if cfgs:
        return cfgs[0]
    return None


def find_best_model(run_dir, cfg_raw):
    run_info_path = get_nested(cfg_raw, ["run_info", "best_model_path"], None)
    if isinstance(run_info_path, str) and os.path.exists(run_info_path):
        return run_info_path

    cands = sorted(glob(os.path.join(run_dir, "*_best_model.pt")))
    if cands:
        return cands[0]

    cands = sorted(glob(os.path.join(run_dir, "*.pt")))
    if cands:
        return cands[0]

    return None


def find_last_linear_weight(state_dict, prefix_candidates):
    matches = []

    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        if v.ndim != 2:
            continue
        if any(p in k for p in prefix_candidates) and k.endswith(".weight"):
            matches.append((k, tuple(v.shape)))

    if not matches:
        return None, None

    def sort_key(item):
        key = item[0]
        nums = []
        for part in key.replace(".", " ").split():
            if part.isdigit():
                nums.append(int(part))
        return (len(nums), nums, key)

    matches = sorted(matches, key=sort_key)
    return matches[-1]


def print_problem_block(row):
    print("=" * 100)
    print(f"RUN:   {row['run_name']}")
    print(f"CFG:   {row.get('config_path')}")
    print(f"CKPT:  {row.get('checkpoint_path')}")
    print(f"VAE:   {row.get('vae_checkpoint_path')}")
    print(f"cfg.model.num_classes: {row.get('cfg_num_classes')}")
    print(f"cfg.model.d_model:     {row.get('cfg_d_model')}")
    print(f"cfg.model.pooling:     {row.get('cfg_pooling')}")
    print(f"head weight: {row.get('head_weight_key')} -> {row.get('head_weight_shape')}")
    print(f"STATUS: {row['status']}")
    print(f"ISSUES: {row['issues']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    run_dirs = sorted([p for p in glob(os.path.join(args.root, "*")) if os.path.isdir(p)])

    results = []

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)

        row = {
            "run_dir": run_dir,
            "run_name": run_name,
            "status": "OK",
            "issues": [],
        }

        cfg_path = find_config(run_dir)
        row["config_path"] = cfg_path

        if cfg_path is None:
            row["status"] = "FAIL"
            row["issues"].append("NO_CONFIG")
            results.append(row)
            continue

        try:
            cfg_raw = load_yaml(cfg_path)
            cfg = resolve_cfg_root(cfg_raw)
        except Exception as e:
            row["status"] = "FAIL"
            row["issues"].append(f"CONFIG_LOAD_ERROR: {repr(e)}")
            results.append(row)
            continue

        ckpt_path = find_best_model(run_dir, cfg_raw)
        row["checkpoint_path"] = ckpt_path

        if ckpt_path is None:
            row["status"] = "FAIL"
            row["issues"].append("NO_CHECKPOINT")
            results.append(row)
            continue

        vae_ckpt_path = get_nested(cfg, ["vae", "checkpoint_path"], None)
        row["vae_checkpoint_path"] = vae_ckpt_path

        cfg_num_classes = get_nested(cfg, ["model", "num_classes"], None)
        cfg_d_model = get_nested(cfg, ["model", "d_model"], None)
        cfg_pooling = get_nested(cfg, ["model", "pooling"], None)

        row["cfg_num_classes"] = cfg_num_classes
        row["cfg_d_model"] = cfg_d_model
        row["cfg_pooling"] = cfg_pooling

        try:
            state_dict = load_state_dict(ckpt_path)
        except Exception as e:
            row["status"] = "FAIL"
            row["issues"].append(f"CKPT_LOAD_ERROR: {repr(e)}")
            results.append(row)
            continue

        head_weight_key, head_weight_shape = find_last_linear_weight(
            state_dict,
            prefix_candidates=[
                "transformer_model.classifier.head",
                "classifier.head",
                "transformer_model.classifier.pool.attn",
                "classifier.pool.attn",
                "transformer_model.classifier",
                "classifier",
            ],
        )

        row["head_weight_key"] = head_weight_key
        row["head_weight_shape"] = head_weight_shape

        if head_weight_shape is not None:
            ckpt_out_dim = head_weight_shape[0]
            ckpt_in_dim = head_weight_shape[1]
            row["ckpt_num_classes_from_head"] = ckpt_out_dim
            row["ckpt_classifier_in_dim"] = ckpt_in_dim

            if cfg_num_classes is not None and int(cfg_num_classes) != int(ckpt_out_dim):
                row["status"] = "FAIL"
                row["issues"].append("NUM_CLASSES_MISMATCH")

            if cfg_d_model is not None and int(cfg_d_model) != int(ckpt_in_dim):
                row["status"] = "FAIL"
                row["issues"].append("D_MODEL_MISMATCH")

        results.append(row)

    problem_rows = [r for r in results if r["issues"]]

    print("\n" + "#" * 100)
    print("PROBLEMS ONLY")
    print("#" * 100)

    if not problem_rows:
        print("No problems found.")
    else:
        for row in problem_rows:
            print_problem_block(row)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(problem_rows, f, indent=2, ensure_ascii=False)
        print(f"\nSaved report to: {args.out_json}")


if __name__ == "__main__":
    main()
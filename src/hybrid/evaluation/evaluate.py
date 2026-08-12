"""
Run evaluation for trained Transformer and VAE-Transformer models

Workflow:
- Load a saved experiment configuration and its best model checkpoint
- Build either:
  - a Transformer using precomputed frame features
  - a hybrid VAE-Transformer operating on frame sequences
- Restore compatible VAE and classifier architectures from the checkpoint
- Support legacy classifier-head and class-count variants when loading
  historical checkpoints
- Evaluate the model on the test split
- Compute loss, accuracy, Macro-F1, confusion matrix, and confidence measures
- Save metrics, per-video predictions, and error-analysis outputs as JSON
- Run either a single configuration or all configurations below a given root
- Optionally skip models for which evaluation outputs already exist

The numerical evaluation itself is implemented in evaluate_core.py
"""

import json
from pathlib import Path
import argparse
import yaml


import torch
import torch.nn as nn
from types import SimpleNamespace
import traceback


from src.hybrid.data.precomputed.feature_sequence_dataloader import make_loaders
from src.hybrid.data.frames.frame_sequence_dataloader import make_frame_loaders
from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier
from src.hybrid.model.vae_transformer import VAETransformerModel
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE as ModifiedBetaTCVAE
from extern.models.pytorch_vae.models.betatc_vae import BetaTCVAE as OriginalBetaTCVAE
"""
Evaluate hybrid model (VAE + Transformer)
calculate:
- Loss
- Accuracy
- F1
- Confusion Matrix
"""


from src.hybrid.evaluation.evaluate_core import (
    set_seed,
    run_evaluation,
    save_results_in_json,
    print_summary,
)




def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_namespace(x) for x in d]
    return d

def get_cfg_base(cfg):
    return cfg["config"]



def get_checkpoint_path(cfg, config_path):
    checkpoint_path = Path(cfg["run_info"]["best_model_path"])


    if checkpoint_path.exists():
        return checkpoint_path


    config_dir = Path(config_path).parent
    candidates = sorted(config_dir.glob("*_best_model.pt"))


    if len(candidates) == 1:
        return candidates[0]


    if len(candidates) > 1:
        raise ValueError(f"Multiple best model files found in {config_dir}: {candidates}")


    raise FileNotFoundError(
        f"No checkpoint found. "
        f"run_info.best_model_path does not exist: {checkpoint_path} "
        f"and no *_best_model.pt found in {config_dir}"
    )



def get_out_dir(checkpoint_path):
    return Path(checkpoint_path).parent / "evaluation"



def load_vae_from_checkpoint(cfg_base, device):
    checkpoint_path = cfg_base["vae"]["checkpoint_path"]
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    def build_vae(vae_cls):
        return vae_cls(
            img_size=cfg_base["vae"]["img_size"],
            latent_dim=cfg_base["vae"]["latent_dim"],
            in_channels=cfg_base["vae"]["in_channels"],
            hidden_dims=cfg_base["vae"]["hidden_dims"],
            beta=cfg_base["vae"]["beta"],
        ).to(device)

    candidates = [
        ("modified", ModifiedBetaTCVAE),
        ("original", OriginalBetaTCVAE),
    ]

    successful = []

    for name, vae_cls in candidates:
        vae_model = build_vae(vae_cls)

        try:
            vae_model.load_state_dict(state_dict, strict=True)
            successful.append((name, vae_model))
        except RuntimeError as e:
            print(f"VAE load with {name} class failed: {e}")

    if len(successful) == 0:
        raise RuntimeError(
            f"Could not load VAE checkpoint with modified or original BetaTCVAE: {checkpoint_path}"
        )

    if len(successful) > 1:
        print(
            "WARNING: VAE checkpoint can be loaded with both modified and original BetaTCVAE"
            "Using modified BetaTCVAE by default. Architectures may be state-dict compatible"
        )
        for name, vae_model in successful:
            if name == "modified":
                vae_model.eval()
                return vae_model

    name, vae_model = successful[0]
    print(f"Loaded VAE checkpoint with {name} BetaTCVAE: {checkpoint_path}")
    vae_model.eval()
    return vae_model



def _detect_head_type_from_state_dict(state_dict, prefix="transformer_model.classifier.head"):
    """
    Inspect checkpoint keys to detect which head architecture was used.
    Returns "linear_legacy", "linear", "mlp", or None if unknown.

    Legacy linear head (old temporal_transformer_classifier.py):
        Sequential(Linear(d,d), ReLU, Dropout, Linear(d,d), Dropout, Linear(d,nc))
        -> weights at indices 0, 3, 5  OR  Linear at 1 and 4 (depends on version)
    Current TemporalClassificationHead linear head:
        Sequential(Dropout, Linear(d,nc))
        -> weight at index 1  (head.1.weight)  <- wait, error says head.2
        Actually current builds: Sequential(Dropout(0), LayerNorm?, Linear)
    We detect by which index keys are present.
    """
    head_keys = [k for k in state_dict.keys() if k.startswith(prefix)]
    indices = set()
    for k in head_keys:
        parts = k.replace(prefix + ".", "").split(".")
        if parts[0].isdigit():
            indices.add(int(parts[0]))
    return indices


def _build_legacy_head(d_model, num_classes, dropout, indices):
    """
    Reconstruct the old head architecture by matching the indices found in the checkpoint.
    """
    
    if {0, 1, 4}.issubset(indices):
        return nn.Sequential(
            nn.LayerNorm(d_model),       # index 0 — weight [256], bias [256]
            nn.Linear(d_model, d_model), # index 1 — weight [256,256]
            nn.ReLU(),                   # index 2 — keine weights
            nn.Dropout(dropout),         # index 3 — keine weights
            nn.Linear(d_model, num_classes),  # index 4 — weight [2,256]
        )
    if indices == {1, 4}:
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
    return None


def load_model(cfg_base, checkpoint_path, device):
    encoder_state = cfg_base["experiment"]["encoder_state"]
    model_cfg = cfg_base["model"]


    pooling_type = model_cfg.get("pooling", "attention")
    head_layers = model_cfg.get("head_layers", "linear")
    feature_type = model_cfg.get("feature_type", "mu")


    ckpt = torch.load(checkpoint_path, map_location=device)


    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt


    def build_model(num_classes_override):
        if encoder_state == "frozen":
            model = TemporalTransformerClassifier(
                input_dim=model_cfg["input_dim"],
                d_model=model_cfg["d_model"],
                nhead=model_cfg["nhead"],
                num_layers=model_cfg["num_layers"],
                dim_feedforward=model_cfg["dim_feedforward"],
                dropout=model_cfg["dropout"],
                max_len=model_cfg["max_len"],
                qkv_bias=model_cfg["qkv_bias"],
                num_classes=num_classes_override,
                pooling=pooling_type,
                head_layers=head_layers,
            ).to(device)


        elif encoder_state in ["partially_unfrozen", "part_unfr"]:
            vae_model = load_vae_from_checkpoint(cfg_base, device)


            transformer_model = TemporalTransformerClassifier(
                input_dim=model_cfg["input_dim"],
                d_model=model_cfg["d_model"],
                nhead=model_cfg["nhead"],
                num_layers=model_cfg["num_layers"],
                dim_feedforward=model_cfg["dim_feedforward"],
                dropout=model_cfg["dropout"],
                max_len=model_cfg["max_len"],
                qkv_bias=model_cfg["qkv_bias"],
                num_classes=num_classes_override,
                pooling=pooling_type,
                head_layers=head_layers,
            ).to(device)


            model = VAETransformerModel(
                vae_model=vae_model,
                transformer_model=transformer_model,
                feature_type=feature_type,
            ).to(device)


        else:
            raise ValueError(f"Unknown encoder_state: {encoder_state}")


        return model


    def build_model_with_legacy_head(num_classes_override, legacy_head):
        """Build model and patch the classifier head with the legacy architecture."""
        model = build_model(num_classes_override)
        if encoder_state == "frozen":
            model.classifier.head = legacy_head.to(device)
        elif encoder_state in ["partially_unfrozen", "part_unfr"]:
            model.transformer_model.classifier.head = legacy_head.to(device)
        return model


    cfg_num_classes = model_cfg["num_classes"]
    tried = []


    for num_classes_try in [cfg_num_classes, 1 if cfg_num_classes == 2 else 2]:
        if num_classes_try in tried:
            continue
        tried.append(num_classes_try)


        model = build_model(num_classes_try)


        try:
            model.load_state_dict(state_dict)
            model.eval()
            cfg_base["model"]["num_classes"] = num_classes_try
            print(f"Loaded checkpoint with num_classes={num_classes_try}")
            return model
        except RuntimeError as e:
            msg = str(e)


            is_size_mismatch = (
                "size mismatch for transformer_model.classifier.head" in msg
                or "size mismatch for classifier.head" in msg
            )

            is_arch_mismatch = (
                "Missing key(s)" in msg and "classifier.head" in msg
            )


            if is_size_mismatch:
                print(f"Loading failed with num_classes={num_classes_try}, trying fallback...")
                continue

            if is_arch_mismatch:
                # detect legacy head architecture from checkpoint keys and patch model
                prefix = (
                    "transformer_model.classifier.head"
                    if encoder_state in ["partially_unfrozen", "part_unfr"]
                    else "classifier.head"
                )
                indices = _detect_head_type_from_state_dict(state_dict, prefix=prefix)
                print(f"Architecture mismatch detected (head indices in ckpt: {indices}), trying legacy head fallback...")
                legacy_head = _build_legacy_head(
                    d_model=model_cfg["d_model"],
                    num_classes=num_classes_try,
                    dropout=model_cfg["dropout"],
                    indices=indices,
                )
                if legacy_head is not None:
                    try:
                        model = build_model_with_legacy_head(num_classes_try, legacy_head)
                        model.load_state_dict(state_dict)
                        model.eval()
                        cfg_base["model"]["num_classes"] = num_classes_try
                        print(f"Loaded checkpoint with legacy head (num_classes={num_classes_try})")
                        return model
                    except RuntimeError as e2:
                        print(f"Legacy head fallback also failed: {e2}")
                else:
                    print(f"Unknown legacy head indices {indices}, cannot build fallback.")
                continue


            raise


    raise RuntimeError(
        f"Could not load checkpoint with either num_classes={cfg_num_classes} "
        f"or fallback num_classes={1 if cfg_num_classes == 2 else 2}"
    )



def build_metadata(cfg, cfg_base, config_path, checkpoint_path):
    experiment_cfg = cfg_base.get("experiment", {})
    model_cfg = cfg_base.get("model", {})
    vae_cfg = cfg_base.get("vae", {})
    data_cfg = cfg_base.get("data", {})
    run_info = cfg.get("run_info", {})


    return {
        "vae_base": vae_cfg.get("model_name", None),
        "encoder_state": experiment_cfg.get("encoder_state"),
        "unfrozen_layers": experiment_cfg.get("unfrozen_layers", None),
        "feature_type": model_cfg.get("feature_type", "mu"),
        "frames_per_video": data_cfg.get("frames_per_video", None),
        "mu_root": data_cfg.get("mu_root", None),
        "pooling": model_cfg.get("pooling", None),
        "head_layers": model_cfg.get("head_layers", None),
        "best_epoch": run_info.get("best_epoch", None),
        "stopped_epoch": run_info.get("stopped_epoch", None),
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "transformer_num_layers": model_cfg.get("num_layers", None),
        "transformer_nhead": model_cfg.get("nhead", None),
    }



def main(cfg, config_path):
    try:
        cfg_base = get_cfg_base(cfg)
        cfg_obj = dict_to_namespace(cfg_base)


        model_name = Path(config_path).parent.name


        print(f"\n=== START evaluating: {model_name} ===")
        print(f"Config: {config_path}")


        set_seed(cfg_base["training"]["seed"])


        checkpoint_path = get_checkpoint_path(cfg, config_path)
        out_dir = get_out_dir(checkpoint_path)


        device = torch.device(
            cfg_base["training"]["device"] if torch.cuda.is_available() else "cpu"
        )


        encoder_state = cfg_base["experiment"]["encoder_state"]


        if encoder_state == "frozen":
            _, _, test_loader = make_loaders(
                mu_root=cfg_base["data"]["mu_root"],
                batch_size=cfg_base["data"]["batch_size"],
                num_workers=cfg_base["data"]["num_workers"],
            )
        elif encoder_state in ["partially_unfrozen", "part_unfr"]:
            _, _, test_loader = make_frame_loaders(cfg_obj)
        else:
            raise ValueError(f"Unknown encoder_state: {encoder_state}")


        model = load_model(cfg_base, checkpoint_path, device)


        num_classes = cfg_base["model"]["num_classes"]
        if num_classes == 1:
            criterion = nn.BCEWithLogitsLoss()
        elif num_classes == 2:
            criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported num_classes: {num_classes}")


        results = run_evaluation(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            encoder_state=encoder_state,
            num_classes=num_classes,
        )


        metadata = build_metadata(cfg, cfg_base, config_path, checkpoint_path)


        print_summary(results, split_name="test", metadata=metadata)
        save_results_in_json(results, out_dir, split_name="test", metadata=metadata)


        print(f"=== SUCCESS evaluated: {model_name} ===\n")
        return {"status": "ok", "model_name": model_name, "config_path": str(config_path)}


    except Exception as e:
        model_name = Path(config_path).parent.name


        print(f"\n=== FAILED evaluating: {model_name} ===")
        print(f"Config: {config_path}")
        print(f"Error: {e}")
        print("====================================\n")


        return {
            "status": "fail",
            "model_name": model_name,
            "config_path": str(config_path),
            "error_type": type(e).__name__,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def run_batch(root, out_json=None, skip_existing=True):
    root_path = Path(root)
    configs = sorted(root_path.rglob("*_config.yaml"))


    if not configs:
        print(f"No *_config.yaml files found in: {root}")
        return


    print(f"Found {len(configs)} configs\n")


    results = []
    fails = []
    skipped = 0


    for i, config_path in enumerate(configs, 1):
        model_name = config_path.parent.name


        # skip if already evaluated
        if skip_existing:
            eval_file = config_path.parent / "evaluation" / "test_metrics.json"
            if eval_file.exists():
                print(f"[{i}/{len(configs)}] SKIP (already evaluated): {model_name}")
                skipped += 1
                continue


        print(f"[{i}/{len(configs)}] {model_name}", flush=True)


        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)


        result = main(cfg, str(config_path))
        results.append(result)
        if result["status"] == "fail":
            fails.append(result)


    print(f"\n{'='*80}")
    print(f"Total    : {len(configs)}")
    print(f"Skipped  : {skipped}")
    print(f"Ran      : {len(results)}")
    print(f"OK       : {len(results) - len(fails)}")
    print(f"FAILED   : {len(fails)}")


    if fails:
        print(f"\n{'='*80}")
        print("FAIL SUMMARY")
        print(f"{'='*80}\n")
        for f in fails:
            print(f"  {f['model_name']}")
            print(f"    Error : {f['error_type']}: {f['error'][:200]}")
            print()


    if out_json:
        report = {
            "total": len(results),
            "ok_count": len(results) - len(fails),
            "fail_count": len(fails),
            "fails": [
                {
                    "model_name": f["model_name"],
                    "config_path": f["config_path"],
                    "error_type": f["error_type"],
                    "error": f["error"],
                    "traceback": f["traceback"],
                }
                for f in fails
            ],
        }
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2, ensure_ascii=False)
        print(f"Fail report saved: {out_json}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Single config file")
    parser.add_argument("--root", type=str, default=None, help="Root dir with multiple runs")
    parser.add_argument("--out_json", type=str, default=None, help="Save fail report as JSON")
    parser.add_argument("--force", action="store_true", help="Re-evaluate even if results already exist")
    args = parser.parse_args()


    if args.config and args.root:
        raise ValueError("Use either --config or --root, not both.")


    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        main(cfg, args.config)


    elif args.root:
        run_batch(args.root, out_json=args.out_json, skip_existing=not args.force)


    else:
        raise ValueError("Provide either --config or --root.")

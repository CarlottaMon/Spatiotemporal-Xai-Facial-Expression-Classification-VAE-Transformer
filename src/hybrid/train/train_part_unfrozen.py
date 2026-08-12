"""
Train the hybrid VAE-Transformer model with a partially unfrozen VAE encoder.

The pretrained VAE is loaded from a checkpoint and initially frozen. Selected
encoder layers are then unfrozen according to the configuration and optimized
jointly with the temporal Transformer using separate learning rates.
"""

import torch

from src.hybrid.data.frames.frame_sequence_dataloader import make_frame_loaders
from src.hybrid.configs.config import parse_args
from src.hybrid.model.vae_transformer import VAETransformerModel
from src.hybrid.train.baseline_train import train_model, set_seed
from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE


def freeze_module(module):
    """Freeze all parameters of a PyTorch module."""
    for p in module.parameters():
        p.requires_grad = False


# VAE encoder structure relevant for partial unfreezing:
# encoder: convolutional blocks
# encoder output is flattened
# then: fc -> deterministic feature representation
# then: fc_mu -> latent mean vector mu
#       fc_var -> latent log-variance vector log_var
# then: reparameterization to sample z
# then: decoder
def get_unfreeze_mode(cfg):
    """Read and validate the configured VAE unfreezing strategy."""
    if cfg.experiment is None:
        raise ValueError("cfg.experiment is None")

    mode = cfg.experiment.unfrozen_layers

    if mode is None:
        raise ValueError("cfg.experiment.unfrozen_layers is None")

    mode = mode.strip()

    valid_modes = {
        "conv block 3, 4 + fc + fc_mu",
        "conv block 4 + fc + fc_mu",
        "fc + fc_mu",
        "conv block 3, 4 + fc",
        "conv block 4 + fc",
        "fc",
    }

    if mode not in valid_modes:
        raise ValueError(
            f"Unknown unfrozen_layers setting: {mode}. "
            f"Expected one of: {sorted(valid_modes)}"
        )

    return mode


def should_unfreeze_param(param_name, mode):
    """Return whether a VAE parameter belongs to the selected unfreezing strategy."""
    if mode == "conv block 3, 4 + fc + fc_mu":
        return (
            "encoder.3" in param_name
            or "encoder.4" in param_name
            or param_name.startswith("fc.")
            or param_name.startswith("fc_mu.")
        )

    if mode == "conv block 4 + fc + fc_mu":
        return (
            "encoder.4" in param_name
            or param_name.startswith("fc.")
            or param_name.startswith("fc_mu.")
        )

    if mode == "fc + fc_mu":
        return (
            param_name.startswith("fc.")
            or param_name.startswith("fc_mu.")
        )

    if mode == "conv block 3, 4 + fc":
        return (
            "encoder.3" in param_name
            or "encoder.4" in param_name
            or param_name.startswith("fc.")
        )

    if mode == "conv block 4 + fc":
        return (
            "encoder.4" in param_name
            or param_name.startswith("fc.")
        )

    if mode == "fc":
        return param_name.startswith("fc.")

    return False


def unfreeze_last_vae_layers(vae_model, cfg):
    """
    Freeze the complete VAE and unfreeze only the layers selected in the config.

    Supported strategies include combinations of the last convolutional blocks,
    the fully connected encoder layer, and the latent mean layer fc_mu.
    """
    freeze_module(vae_model)

    mode = get_unfreeze_mode(cfg)

    for name, p in vae_model.named_parameters():
        if should_unfreeze_param(name, mode):
            p.requires_grad = True

    unfrozen = [n for n, p in vae_model.named_parameters() if p.requires_grad]
    print(f"[Unfreeze] Mode='{mode}' → {len(unfrozen)} parameters unfrozen:")
    for n in unfrozen:
        print(f"  {n}")

    if len(unfrozen) == 0:
        raise RuntimeError("No parameters unfrozen.")


def load_vae_from_checkpoint(cfg, device):
    """Build the VAE and load its pretrained checkpoint."""
    vae_model = BetaTCVAE(
        img_size=cfg.vae.img_size,
        latent_dim=cfg.vae.latent_dim,
        in_channels=cfg.vae.in_channels,
        hidden_dims=cfg.vae.hidden_dims,
        beta=cfg.vae.beta,
    ).to(device)

    checkpoint = torch.load(cfg.vae.checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        vae_model.load_state_dict(checkpoint["model_state_dict"])
    else:
        vae_model.load_state_dict(checkpoint)

    return vae_model


def main(cfg):
    """Build and train the partially unfrozen hybrid VAE-Transformer model."""
    set_seed(cfg.training.seed)

    device = torch.device(
        cfg.training.device if torch.cuda.is_available() else "cpu"
    )

    train_loader, val_loader, test_loader = make_frame_loaders(cfg)

    vae_model = load_vae_from_checkpoint(cfg, device)
    unfreeze_last_vae_layers(vae_model, cfg)

    transformer_model = TemporalTransformerClassifier(
        input_dim=cfg.model.input_dim,
        d_model=cfg.model.d_model,
        nhead=cfg.model.nhead,
        num_layers=cfg.model.num_layers,
        dim_feedforward=cfg.model.dim_feedforward,
        dropout=cfg.model.dropout,
        max_len=cfg.model.max_len,
        qkv_bias=cfg.model.qkv_bias,
        num_classes=cfg.model.num_classes,
        pooling=cfg.model.pooling,
        head_layers=cfg.model.head_layers,
    ).to(device)

    print("=== MODEL SETUP ===")
    print(f"feature_type: {cfg.model.feature_type}")
    print(f"unfrozen_layers: {cfg.experiment.unfrozen_layers}")
    print("===================")

    model = VAETransformerModel(
        vae_model=vae_model,
        transformer_model=transformer_model,
        feature_type=cfg.model.feature_type,
    ).to(device)

    encoder_params = [p for p in model.vae_model.parameters() if p.requires_grad]
    transformer_params = list(model.transformer_model.parameters())

    optimizer_param_groups = [
        {
            "params": transformer_params,
            "lr": cfg.training.lr_transformer,
        },
        {
            "params": encoder_params,
            "lr": cfg.training.lr_encoder,
        },
    ]

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer_param_groups=optimizer_param_groups,
        device=device,
        cfg=cfg,
    )


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
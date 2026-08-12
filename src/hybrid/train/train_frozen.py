"""
Train the temporal Transformer with precomputed features from a frozen VAE encoder.

The VAE features are loaded from disk and remain fixed during training.
Only the temporal Transformer and its classification head are optimized.
"""

import torch

from src.hybrid.data.precomputed.feature_sequence_dataloader import make_loaders
from src.hybrid.configs.config import parse_args
from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier
from src.hybrid.train.baseline_train import train_model, set_seed


def main(cfg):
    """Build and train the Transformer using precomputed frozen VAE features."""
    set_seed(cfg.training.seed)

    device = torch.device(
        cfg.training.device if torch.cuda.is_available() else "cpu"
    )

    train_loader, val_loader, test_loader = make_loaders(
        mu_root=cfg.data.mu_root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
    )

    model = TemporalTransformerClassifier(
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

    optimizer_param_groups = [
        {
            "params": model.parameters(),
            "lr": cfg.training.lr,
        }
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
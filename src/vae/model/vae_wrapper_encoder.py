import os
import torch
import torch.nn as nn
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE


class VAEEncoderWrapper(nn.Module):

    def __init__(self, vae):
        super().__init__()
        self.encoder = vae.encoder
        self.fc = vae.fc
        self.fc_mu = vae.fc_mu

    def encode(self, x):
        features = self.encoder(x)       # [B, C, H, W]
        features = torch.flatten(features, start_dim=1)
        features = self.fc(features)
        mu = self.fc_mu(features)        # [B, latent_dim]
        return mu

    def forward(self, x):
        return self.encode(x)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            return ckpt["state_dict"]
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"]
    return ckpt


def load_frozen_vae_encoder(ckpt_path: str, device: torch.device, cfg):
    """Load trained BetaTCVAE checkpoint and return a frozen encoder wrapper"""

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = _extract_state_dict(ckpt)

    vae_cfg = _section(cfg, "vae")
    
    vae = BetaTCVAE(
        in_channels=_get(vae_cfg, "in_channels"),
        latent_dim=_get(vae_cfg, "latent_dim"),
        hidden_dims=_get(vae_cfg, "hidden_dims"),
        anneal_steps=1,
        alpha=_get(vae_cfg, "alpha", 1.0),
        beta=_get(vae_cfg, "beta"),
        gamma=_get(vae_cfg, "gamma", 1.0),
    ).to(device)

    vae.load_state_dict(state, strict=True)
    vae.eval()

    encoder = VAEEncoderWrapper(vae).to(device)
    encoder.eval()

    for p in encoder.parameters():
        p.requires_grad_(False)

    return encoder, _get(vae_cfg, "latent_dim")

def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _section(cfg, *names):
    for name in names:
        if isinstance(cfg, dict) and name in cfg:
            return cfg[name]
        if not isinstance(cfg, dict) and hasattr(cfg, name):
            return getattr(cfg, name)
    raise KeyError(f"None of these config sections found: {names}")
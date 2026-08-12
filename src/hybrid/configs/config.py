from dataclasses import dataclass
from jsonargparse import ArgumentParser
from typing import Literal


"""
Define config-yaml to make it readable for transformer / hybrid training
"""


@dataclass
class DataConfig:
    mu_root: str | None = None
    frames_root: str | None = None
    batch_size: int = 16
    num_workers: int = 4
    img_size: int | None = None
    frames_per_video: int | None = None
    fps: int | None = None
    t_start: float | None = None
    t_end: float | None = None


@dataclass
class VAEConfig:
    checkpoint_path: str | None = None
    img_size: int | None = None
    latent_dim: int | None = None
    in_channels: int | None = None
    hidden_dims: list[int] | None = None
    alpha: float | None = None
    beta: float | None = None
    gamma: float | None = None
    model_name: str | None = None


@dataclass
class ModelConfig:
    input_dim: int
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    num_classes: int
    max_len: int | None = None
    qkv_bias: bool = False
    pooling: Literal["mean", "attention"] = "attention"
    head_layers: Literal["linear", "mlp"] = "linear"
    feature_type: Literal["mu", "fc"] = "mu"


@dataclass
class TrainingConfig:
    weight_decay: float
    seed: int
    epochs: int
    lr: float | None = None
    lr_transformer: float | None = None
    lr_encoder: float | None = None
    device: str = "cuda"


@dataclass
class SchedulerConfig:
    mode: str
    factor: float
    patience: int
    min_lr: float


@dataclass
class EarlyStoppingConfig:
    patience: int
    threshold: float
    mode: str = "max"


@dataclass
class LoggingConfig:
    model_number: str
    out_dir: str = ""


@dataclass
class ExperimentConfig:
    name: str = ""
    encoder_state: str = ""
    unfrozen_layers: Literal[
        "conv block 3, 4 + fc + fc_mu",
        "conv block 4 + fc + fc_mu",
        "fc + fc_mu",
        "conv block 3, 4 + fc",
        "conv block 4 + fc",
        "fc",
    ] | None = None
    transformer_layers: int | None = None
    notes: str = ""


@dataclass
class XAIConfig:
    video_id: str | None = None
    split: Literal["train", "val", "test"] = "test"
    out_root: str = "data/output/xai"
    save_frames: bool = True
    save_video: bool = True
    save_json: bool = True
    topk: int = 5
    ig_steps: int = 50


@dataclass
class Config:
    data: DataConfig
    vae: VAEConfig
    model: ModelConfig
    training: TrainingConfig
    scheduler: SchedulerConfig
    early_stopping: EarlyStoppingConfig
    logging: LoggingConfig
    experiment: ExperimentConfig | None = None
    xai: XAIConfig | None = None


# reads command lines and YAML configs and convert them into python objects
def parse_args():
    parser = ArgumentParser()
    parser.add_class_arguments(Config, "config")
    args = parser.parse_args()
    return args.config

from dataclasses import dataclass
from jsonargparse import ArgumentParser
from typing import Literal



@dataclass
class DataConfig:
    frames_root: str
    label_filter: list[str]
    batch_size: int
    num_workers: int
    img_size: int
    limit_frames: bool
    fps: int
    t_start: float | None
    t_end: float | None
    stride: int
    select_frame_at_sec: float | None
    frames_per_video: int | None


@dataclass
class ModelConfig:
    architecture: Literal["betatc_vae"]
    in_channels: int
    latent_dim: int
    hidden_dims: list[int]
    alpha: float
    beta: float
    gamma: float


@dataclass
class TrainingConfig:
    device: str
    seed: int
    lr: float
    epochs: int
    anneal_epochs: int
    resume: bool
    resume_from: Literal["last", "best"]
    observed_stop_epoch: int | None


@dataclass
class TripletConfig:
    use_triplet: bool
    mode: Literal["none", "single_frame", "temporal_aligned"]
    pairing: Literal["same_person", "different_person"]
    weight: float
    margin: float
    with_grad_for_pos_neg: bool
    frames_per_video: int | None


@dataclass
class EarlyStoppingConfig:
    patience: int
    threshold: float
    mode: Literal["min", "max"]


@dataclass
class LoggingConfig:
    out_dir: str
    model_number: str
    run_name: str
    notes: str


@dataclass
class ReconstructionEvalConfig:
    ckpt_path: str | None = None
    split: Literal["train", "val", "test"] = "test"
    split_name: str | None = None
    batch_size: int = 64
    num_workers: int = 4
    n_batches: int | None = None
    save_examples: int = 0
    
@dataclass
class EncoderEvalConfig:
    ckpt_path: str | None
    split: Literal["train", "val", "test"]
    batch_size: int
    num_workers: int
    max_images: int | None
    sample_pairs: int
    seed: int
    debug: bool
    temporal_aligned: bool


@dataclass
class LinearProbeEvalConfig:
    ckpt_path: str | None
    batch_size: int
    num_workers: int
    epochs: int
    lr: float
    patience: int
    l2_norm: bool
    train_level: Literal["frame", "video"]
    seed: int
    log_every: int

    frames_per_video: int | None = None
    fps: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    select_frame_at_sec: float | None = None

@dataclass
class EvaluationConfig:
    out_dir: str
    reconstruction: ReconstructionEvalConfig
    encoder: EncoderEvalConfig
    linear_probe: LinearProbeEvalConfig


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    triplet: TripletConfig
    early_stopping: EarlyStoppingConfig
    logging: LoggingConfig
    evaluation: EvaluationConfig

    def as_dict(self):
        return {
            "data": vars(self.data),
            "model": vars(self.model),
            "training": vars(self.training),
            "triplet": vars(self.triplet),
            "early_stopping": vars(self.early_stopping),
            "logging": vars(self.logging),
            "evaluation": {
                "out_dir": self.evaluation.out_dir,
                "reconstruction": vars(self.evaluation.reconstruction),
                "encoder": vars(self.evaluation.encoder),
                "linear_probe": vars(self.evaluation.linear_probe),
            },
        }


def parse_args():
    parser = ArgumentParser(description="VAE config parser")
    parser.add_class_arguments(Config, "config")
    args = parser.parse_args()
    return parser.instantiate_classes(args).config
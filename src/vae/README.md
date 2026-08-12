# Variational Autoencoder

This directory contains the training, data handling, preprocessing, and
evaluation code for the Beta-TCVAE models used as frame-level feature encoders.

The VAE is trained on cropped facial frames and provides the spatial feature
representation used by the later hybrid VAE-Transformer models.

The active modified Beta-TCVAE implementation used by the training and
evaluation pipelines is located in:

    extern/models/modified_extern/betatc_vae_modified.py


## Directory structure

    src/vae/
    ├── README.md
    │   Overview of the VAE training and evaluation pipeline
    │
    ├── configs/
    │   ├── vae_config.py
    │   │   Defines the configuration structure for VAE training and evaluation
    │   ├── example_config.yaml
    │   │   Example configuration
    │   └── *.yaml
    │       Configurations of the trained VAE variants
    │
    ├── data/
    │   ├── no_triplet/
    │   │   Frame dataset and data loader for standard VAE training
    │   │
    │   └── triplet/
    │       Dataset logic for triplet-based VAE variants
    │
    ├── train/
    │   └── vae_train.py
    │       Main Beta-TCVAE training pipeline
    │
    ├── evaluation/
    │   ├── vae_eval_reconstruction.py
    │   │   Evaluates reconstruction quality and VAE loss components
    │   │
    │   ├── vae_eval_encoder.py
    │   │   Evaluates the structure of the learned latent representations
    │   │
    │   ├── vae_eval_encoder_linear_probe.py
    │   │   Trains a linear classifier on frozen VAE latent representations
    │   │
    │   ├── run_encoder_eval_all_models.py
    │   │   Runs encoder evaluation across multiple trained VAE models
    │   │
    │   └── vae_eval_excel_all.py
    │       Aggregates VAE evaluation results into one Excel workbook
    │
    ├── model/
    │   └── vae_wrapper_encoder.py
    │       Provides a frozen encoder wrapper for downstream feature extraction
    │
    ├── preprocess/
    │   ├── vae_extract_frames_frontal.py
    │   ├── vae_frame_cropping.py
    │   ├── vae_split_dataset.py
    │   └── vae_count_max_pairs.py
    │       Utilities for frame extraction, preprocessing, splitting, and
    │       dataset inspection
    │
    └── archiv/
        Older VAE scripts retained for reference


## Beta-TCVAE training

The main training entry point is:

    src/vae/train/vae_train.py

The implemented Beta-TCVAE loss contains:

- reconstruction loss
- mutual information weighted by alpha
- total correlation weighted by beta
- dimension-wise KL divergence weighted by gamma

Training configuration is defined through:

    src/vae/configs/vae_config.py

and the corresponding YAML configuration files.


## Training variants

The training pipeline supports standard VAE training and experimental
triplet-based variants.

### Standard VAE

With triplet training disabled, individual facial frames are used for
unsupervised Beta-TCVAE training.

The corresponding frame dataset is located in:

    data/no_triplet/


### Triplet variants

Triplet-based configurations add a latent-space triplet loss to the VAE loss.

The configuration controls:

- whether triplet training is enabled
- the triplet sampling mode
- person pairing
- triplet-loss weight
- triplet margin
- temporal frame selection

Triplet dataset implementations are located in:

    data/triplet/


## Checkpointing and reproducibility

The VAE training pipeline stores the model and optimizer state together with
training metadata.

Checkpoint information includes:

- model parameters
- optimizer state
- current epoch and global step
- training hyperparameters
- random-number-generator states
- early-stopping state

This allows interrupted training runs to be resumed from stored checkpoints.


## VAE evaluation

The VAE models are evaluated from several complementary perspectives.


### Reconstruction evaluation

    evaluation/vae_eval_reconstruction.py

The reconstruction evaluation reports measures including:

- mean squared reconstruction error
- reconstruction loss
- KL-related loss components
- total correlation
- mutual information
- total VAE loss

Reconstruction examples can additionally be exported for visual inspection.


### Encoder evaluation

    evaluation/vae_eval_encoder.py

The encoder evaluation analyzes the latent mean representations produced by
the trained VAE.

The evaluation includes measures such as:

- cosine similarity for selected frame pairs
- cosine gap between comparison groups
- retrieval performance using Recall@k
- latent-space dispersion
- temporal smoothness where applicable


### Linear-probe evaluation

    evaluation/vae_eval_encoder_linear_probe.py

The linear probe evaluates whether pain and disgust information can be decoded
from the frozen VAE latent mean representations.

The probe can be trained using:

- individual frame embeddings
- mean-pooled video embeddings

Evaluation is reported at video level, with additional frame-level metrics when
the probe is trained on individual frames.


### Evaluation aggregation

    evaluation/vae_eval_excel_all.py

collects the available reconstruction, encoder, and linear-probe results and
writes them into one combined Excel workbook.

For repeated encoder evaluation across several VAE models:

    evaluation/run_encoder_eval_all_models.py


## Use in the hybrid model

The VAE provides frame-level representations for the temporal Transformer.

Two downstream strategies are used:

- **Frozen encoder**
  VAE features are precomputed and stored before Transformer training

- **Partially unfrozen encoder**
  The VAE encoder remains part of the hybrid model and selected encoder layers
  are optimized jointly with the Transformer

The frozen encoder interface used for feature precomputation is implemented in:

    model/vae_wrapper_encoder.py


## Archived scripts

The directory

    src/vae/archiv/

contains older VAE scripts retained for reference and is not part of the
current primary training and evaluation workflow.
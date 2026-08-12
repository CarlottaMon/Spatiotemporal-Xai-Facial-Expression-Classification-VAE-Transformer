# Hybrid VAE-Transformer Classification

This directory contains the complete training and evaluation pipeline for the
video-level pain-versus-disgust classifier.

The hybrid architecture combines:

1. a VAE-based frame encoder
2. a temporal Transformer
3. a video-level classification head

Two main training strategies are supported:

- frozen VAE features
- partially unfrozen VAE encoder


## Directory structure

    src/hybrid/
    ├── README.md
    │   Overview of the hybrid classification pipeline
    │
    ├── configs/
    │   ├── config.py
    │   │   Defines the hybrid experiment configuration
    │   └── base_vae_model_*/
    │       Experiment configurations grouped by base VAE model
    │
    ├── model/
    │   └── vae_transformer.py
    │       Combines the VAE frame encoder and temporal Transformer
    │
    ├── data/
    │   ├── precomputed/
    │   │   Dataset and loaders for precomputed VAE feature sequences
    │   │
    │   └── frames/
    │       Dataset and loaders for direct frame-sequence input
    │
    ├── preprocess/
    │   └── precompute_vae_features.py
    │       Computes and stores VAE feature sequences for frozen training
    │
    ├── train/
    │   ├── baseline_train.py
    │   │   Shared training loop and training utilities
    │   │
    │   ├── train_frozen.py
    │   │   Trains the Transformer on precomputed frozen VAE features
    │   │
    │   ├── train_part_unfrozen.py
    │   │   Jointly trains the Transformer and selected VAE encoder layers
    │   │
    │   └── heldout_and_multi_seed/
    │       Additional runners for repeated-seed and AU-held-out experiments
    │
    ├── cross_validation/
    │   ├── run_personwise_kfold.py
    │   │   Main person-wise stratified k-fold evaluation
    │   │
    │   ├── kfold_data.py
    │   │   Dataset collection and person-wise fold construction
    │   │
    │   ├── kfold_vae.py
    │   │   Trains fold-specific VAE models when required
    │   │
    │   ├── kfold_utils.py
    │   │   Shared k-fold utilities
    │   │
    │   └── summarize_kfold_excel.py
    │       Aggregates completed k-fold runs into Excel
    │
    ├── evaluation/
    │   ├── evaluate.py
    │   │   Loads trained models and runs test-set evaluation
    │   │
    │   ├── evaluate_core.py
    │   │   Shared metric calculation and result export
    │   │
    │   ├── collect_eval_results.py
    │   │   Collects results from completed model runs
    │   │
    │   └── inspect_dataset_sizes.py
    │       Summarizes the datasets used by VAE and Transformer experiments
    │
    ├── statistics/
    │   └── rmANOVA_model_and_factor.py
    │       Performs repeated-measures model and factor comparisons
    │
    └── archiv/
        Older helper scripts retained for reference


## Hybrid model

The model wrapper is implemented in:

    model/vae_transformer.py

For an input video with shape:

    [B, T, C, H, W]

the model:

1. processes each frame with the VAE encoder
2. extracts one feature vector per frame
3. restores the temporal sequence with shape `[B, T, D]`
4. passes the sequence and optional validity mask to the Transformer
5. returns video-level classification logits

Supported VAE feature representations are:

- `mu` – latent mean vector
- `fc` – deterministic feature representation before the latent projection


## Frozen VAE training

The frozen training pipeline uses precomputed VAE features.

Feature sequences are generated with:

    preprocess/precompute_vae_features.py

Each saved `.pt` file represents one video and contains a feature sequence
with shape:

    [T, D]

where `T` is the number of selected sequence positions and `D` is the feature
dimension.

Training is then performed through:

    train/train_frozen.py

In this setting:

- the VAE representation remains fixed
- only the temporal Transformer and classification head are optimized
- the Transformer directly receives the stored feature sequences


## Partially unfrozen VAE training

The partially unfrozen pipeline operates directly on video frames.

Training is performed through:

    train/train_part_unfrozen.py

The pretrained VAE is loaded from a checkpoint and initially frozen.

Selected encoder components are then unfrozen according to the configuration.
Supported strategies include combinations of:

- the final convolutional encoder blocks
- the fully connected encoder layer
- the latent mean layer `fc_mu`

The unfrozen VAE parameters and the Transformer are optimized jointly using
separate learning rates.

The frame-based input pipeline is located in:

    data/frames/


## Frame selection

Frame-based datasets select a fixed number of positions from the configured
temporal window.

The common frame-indexing utilities are used to select the nearest available
source frame for each requested temporal position.

If multiple requested positions map to the same original source frame, these
repeated positions remain part of the model input sequence.

Repeated source frames are therefore different from padding.


## Shared training logic

Common training functionality is implemented in:

    train/baseline_train.py

This includes:

- reproducibility setup
- run naming
- configuration export
- training and validation loops
- dataset-size reporting
- TensorBoard logging
- checkpoint selection
- early stopping
- final test evaluation

The frozen and partially unfrozen training scripts both use this shared
training pipeline.


## Person-wise k-fold evaluation

The main cross-validation runner is:

    cross_validation/run_personwise_kfold.py

The evaluation uses person-wise stratified folds so that subjects do not occur
in both training and test data within a fold.

For each outer fold:

1. the test subjects are held out
2. the remaining subjects are split person-wise into training and validation
3. the model is trained using the training split
4. validation performance is used for model selection
5. the selected model is evaluated on the held-out test fold

Fold information, evaluation metrics, predictions, and model paths are stored
for later aggregation.


### Fold-specific VAE training

The k-fold runner can optionally train a separate VAE for each fold through:

    cross_validation/kfold_vae.py

The fold-specific VAE uses:

- fold training samples for optimization
- fold validation samples for checkpoint selection and early stopping
- no fold test samples during VAE training

This prevents information from the held-out test subjects from entering the
VAE training stage.

For frozen hybrid models, features can subsequently be precomputed from the
fold-specific VAE before Transformer training.


### K-fold result aggregation

Completed k-fold experiments can be summarized with:

    cross_validation/summarize_kfold_excel.py

The summary includes fold-level and aggregate classification metrics together
with prediction and dataset information.


## Additional training runners

The directory

    train/heldout_and_multi_seed/

contains additional experiment runners.


### Multiple seeds

    train_multiple_seeds.py

repeats selected model configurations with different random seeds while using
the training implementation corresponding to the configured encoder state.


### AU-held-out split

    train_au_heldout.py

creates a dedicated person-wise split in which subjects with available AU
timeline annotations are held out from training.

This runner is intended for experiments requiring a separate AU-annotated test
set.


## Evaluation

The main evaluation runner is:

    evaluation/evaluate.py

It can evaluate:

- a single saved model configuration
- multiple model runs below a directory

Depending on the encoder state, it reconstructs either:

- a Transformer operating on precomputed features
- a complete VAE-Transformer model operating on frame sequences

The evaluation reports:

- loss
- accuracy
- Macro-F1
- confusion matrix
- prediction confidence
- per-video predictions
- error-analysis information

Shared numerical evaluation logic is implemented in:

    evaluation/evaluate_core.py


### Historical checkpoint compatibility

The evaluation runner contains compatibility handling for historical
checkpoints, including differences in:

- classifier output dimensionality
- classifier-head architecture
- Beta-TCVAE checkpoint implementation

This allows previously trained experiment checkpoints to be evaluated without
changing the stored models.


## Result collection

    evaluation/collect_eval_results.py

collects existing model evaluation outputs together with architecture and
training metadata and writes a ranked Excel summary.

    evaluation/inspect_dataset_sizes.py

summarizes the number of videos, frames, and sequence positions represented in
the VAE and Transformer experiment setups.


## Statistical model comparison

Model and factor comparisons are implemented in:

    statistics/rmANOVA_model_and_factor.py

The script:

- collects completed model runs
- resolves duplicate model-seed combinations
- compares predefined model variants
- analyzes test Macro-F1 and best validation Macro-F1
- treats random seeds as repeated-measures subjects
- retains complete seeds for each comparison
- performs repeated-measures ANOVA
- performs Holm-corrected pairwise tests where applicable
- exports the combined results to Excel


## Relation to the Transformer module

The temporal architecture itself is implemented separately in:

    src/transformer/

The hybrid module is responsible for:

- preparing VAE-based frame representations
- connecting the VAE and Transformer
- training the complete classification pipeline
- person-wise cross-validation
- model evaluation and statistical comparison


## Relation to XAI

Explanation and XAI evaluation code is located separately in:

    src/XAI/

The XAI pipeline loads trained hybrid models and evaluates their spatial and
temporal explanations without changing the underlying classification
architecture.
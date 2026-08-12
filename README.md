````markdown
# MA Carlotta Monath

Source code for the Master's thesis:

**Explaining When and Where Pain and Disgust Are Visible:  
Spatio-Temporal Evidence in Video-Based Facial Expression Classification Using a CNN–Transformer Architecture**

The project implements a modular VAE–Transformer framework for video-based
pain–disgust classification. A Beta-TCVAE is used for frame-level feature
encoding, while a temporal Transformer models relations across the resulting
feature sequence. Spatial explanations are generated using Grad-CAM and
temporal explanations using Integrated Gradients (IG).


## Project structure

The main source code is located in:

```text
src/
````

Important components:

```text
src/vae/          VAE training, preprocessing, and evaluation
src/transformer/  Temporal Transformer architecture and model components
src/hybrid/       Hybrid VAE–Transformer training, cross-validation, and evaluation
src/XAI/          Grad-CAM, Integrated Gradients, and XAI evaluation
src/utils/        Shared utility functions
```

More detailed documentation is available in:

```text
src/vae/README.md
src/hybrid/README.md
src/XAI/README.md
```

## Public repository

This repository contains the source code developed for the thesis and is based
on the cleaned training and evaluation pipeline.

Large datasets, trained model checkpoints, generated evaluation outputs, and
external third-party components used during development are not included in
this public repository.

Some parts of the VAE implementation depend on modified external Beta-TCVAE
components and additional utilities that were available in the original
development environment. References to these components are retained in the
source code and documentation where relevant.

## Training and evaluation pipeline

The published pipeline uses unique real frames without replacement for temporal
input sequences. If fewer frames are available than the configured maximum, the
shorter sequence is kept and padding is added only when variable-length
sequences are combined into a batch.

The boolean sequence mask distinguishes real frames from added padding:

```text
True  = real frame
False = padded position
```

For partially unfrozen models, only real frames are processed by the VAE. The
same validity mask is forwarded through the Transformer, pooling, and XAI
evaluation so that padded positions do not influence the result.

Experiment-specific architecture, data, and training parameters are stored in
the corresponding YAML configuration files.

The available options of individual entry points can be inspected with:

```bash
python -m <module> --help
```

## Model architecture

The classification framework combines a frame-level Beta-TCVAE encoder with a
temporal Transformer.

The VAE produces latent representations for individual video frames. These
representations form the input sequence for the temporal Transformer, which
models relations across frames before video-level classification.

The repository contains configurations for multiple VAE and Transformer model
variants that were evaluated during the thesis.

## Final model used for XAI

The model selected for the final thesis XAI analysis is:

```text
model43_part_unfr
```

The final XAI evaluation reported in the thesis uses **Fold 00 with seed 3**.

Model checkpoints and prediction outputs are not included in this public
repository.

## Explainable AI

Spatial and temporal explanations are implemented under:

```text
src/XAI/
```

The main explanation methods are:

* **Grad-CAM** for spatial relevance within individual video frames
* **Integrated Gradients (IG)** for temporal relevance across frame-level latent representations

The XAI evaluation includes both:

* **faithfulness evaluation** using perturbation-based analyses
* **plausibility evaluation** using facial Action Unit information

The clean temporal pipeline selects each available source frame at most once.
If fewer real frames are available than the configured maximum, the sequence
remains shorter and is padded only when batching requires it.

The validity mask is propagated through the VAE–Transformer pipeline so that
padded positions do not influence feature extraction, temporal modeling,
pooling, or XAI evaluation.

Further details are documented in:

```text
src/XAI/README.md
```

## Data

The dataset used for the thesis is not included in this public repository.

The project was developed using video data and frame-level facial Action Unit
annotations from the research environment in which the thesis was conducted.
Dataset-specific paths in configuration files may therefore need to be adapted
before running the code on another system.

## Configuration

The YAML configuration files define experiment-specific settings including:

* VAE architecture and checkpoints
* Transformer architecture
* training parameters
* data paths
* cross-validation settings
* XAI configuration

Some configuration files contain workstation-specific absolute paths from the
original development environment. These paths are not required for understanding
the implementation and need to be replaced with appropriate local paths when
running the code elsewhere.

## Notes

This public repository focuses on the source code developed for the Master's
thesis. External dependencies, research datasets, trained checkpoints, and
generated experiment outputs are intentionally not included.

Further implementation details are documented in the README files inside
`src/vae/`, `src/hybrid/`, and `src/XAI/`.

```
```

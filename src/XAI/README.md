# Explainable AI

This directory contains the Explainable AI (XAI) implementation and evaluation
pipeline used to analyze the video classification model.

Two explanation methods are used:

- **Integrated Gradients (IG)** for temporal explanation at the level of
  Transformer input embeddings
- **Grad-CAM** for spatial explanation at the level of image regions

The evaluation focuses on two main criteria:

1. **Faithfulness** – whether features identified as relevant actually influence
   the model prediction
2. **Plausibility** – whether the explanations are consistent with
   domain-specific facial Action Unit (AU) expectations

In addition, the pipeline provides descriptive temporal summaries and
qualitative visualizations of the explanations.


## Directory structure

The main files and directories have the following responsibilities:

    src/XAI/
    ├── README.md
    │   Overview of the complete XAI implementation and evaluation pipeline.
    │
    ├── integrated_gradients/
    │   └── integrated_gradients.py
    │       Implements Integrated Gradients for the Transformer input
    │       embeddings and derives frame-level attribution scores.
    │
    ├── grad_CAM/
    │   └── grad_CAM.py
    │       Implements Grad-CAM for the spatial CNN/VAE representation.
    │
    ├── xai_pipeline.py
    │   Combines IG and Grad-CAM for qualitative explanation of one video.
    │
    ├── overlay.py
    │   Creates Grad-CAM overlays and adds IG scores, frame information,
    │   and visual annotations.
    │
    ├── make_video.py
    │   Creates MP4 videos from exported explanation frames.
    │
    ├── evaluation/
    │   ├── xai_common.py
    │   │   Shared utilities for loading XAI samples, preparing inputs,
    │   │   handling metadata, frame timestamps, outputs, and result indices.
    │   │
    │   ├── run_temporal_summary_IG_Grad_CAM.py
    │   │   Creates descriptive temporal summaries for IG and Grad-CAM
    │   │   for one video.
    │   │
    │   ├── run_qualitative_examples.py
    │   │   Generates qualitative IG and Grad-CAM examples and
    │   │   visualizations for one video.
    │   │
    │   ├── summarize_faithfulness_and_temporal_results.py
    │   │   Aggregates faithfulness results and descriptive temporal
    │   │   summaries across evaluated videos.
    │   │
    │   ├── Faithfulness/
    │   │   ├── faithfulness_core.py
    │   │   │   Coordinates temporal IG and spatial Grad-CAM faithfulness.
    │   │   │
    │   │   ├── perturbation_eval.py
    │   │   │   Implements embedding perturbation, spatial occlusion,
    │   │   │   random baselines, and perturbation metrics.
    │   │   │
    │   │   ├── run_faithfulness.py
    │   │   │   Runs faithfulness evaluation for one video.
    │   │   │
    │   │   └── run_faithfulness_and_temporal_summaries.py
    │   │       Runs faithfulness evaluation and descriptive temporal
    │   │       summaries across multiple videos.
    │   │
    │   ├── Plausibility/
    │   │   ├── run_plausibility.py
    │   │   │   Batch runner for AU-based spatial and temporal plausibility.
    │   │   │
    │   │   ├── grad_CAM_ROI_AU_comparison.py
    │   │   │   Evaluates spatial Grad-CAM plausibility using predefined
    │   │   │   AU-related facial regions of interest.
    │   │   │
    │   │   ├── grad_CAM_summarize_excel.py
    │   │   │   Aggregates spatial Grad-CAM plausibility results.
    │   │   │
    │   │   ├── run_ig_au_intensity_eval.py
    │   │   │   Evaluates temporal IG plausibility using AU intensity
    │   │   │   patterns.
    │   │   │
    │   │   ├── summarize_ig_au_eval_excel.py
    │   │   │   Aggregates temporal IG-AU plausibility results.
    │   │   │
    │   │   ├── evaluation_AU_annotation_excels.py
    │   │   │   Analyzes the available AU annotations.
    │   │   │
    │   │   ├── participants_au_ttest.py
    │   │   │   Performs participant-level statistical comparisons of
    │   │   │   AU activity between pain and disgust.
    │   │   │
    │   │   └── visualize_roi_boxes.py
    │   │       Visualizes the predefined facial ROIs used for the
    │   │       spatial plausibility analysis.
    │   │
    └── archiv/
        Legacy XAI scripts retained for reference but not part of the
        current evaluation pipeline.


## Explanation methods

### Integrated Gradients

Integrated Gradients is used to explain the temporal contribution of the
Transformer input sequence.

The attribution is computed with respect to the frame-level latent embeddings
that are passed to the Transformer. A zero embedding is used as the baseline.

IG therefore does **not** attribute individual image pixels in this pipeline.
Instead, it estimates how the embedding corresponding to each sequence position
contributes to the explained class.

Attributions are first summed across the embedding dimensions to obtain one
signed contribution per frame position. Positive scores support the explained
target class, whereas negative scores oppose it.

For analyses based on positive relevance, negative net contributions are
removed and the remaining scores are normalized across the valid sequence
positions.


### Grad-CAM

Grad-CAM is used to obtain spatial explanations for the video frames.

For every valid sequence position, Grad-CAM produces a spatial heatmap
indicating which image regions contribute to the explained target class.

Grad-CAM is therefore used primarily as a **spatial explanation method**.
When Grad-CAM activation is summarized across frames, this is treated as a
temporal summary of spatial evidence rather than as a separate temporal
attribution method.


## Explanation target

Unless explicitly specified otherwise, XAI analyses explain the class predicted
by the model.

For the binary classifier:

    0 = pain
    1 = disgust / ekel

The explanation target can be overridden by runners that expose a
`--target_class` argument.


## Qualitative visualization

The qualitative pipeline combines IG and Grad-CAM to provide an interpretable
visual representation of one model prediction.

The main components are:

    xai_pipeline.py
    overlay.py
    make_video.py
    evaluation/run_qualitative_examples.py

The pipeline computes:

1. the model prediction
2. IG attribution over the complete Transformer input sequence
3. frame-level IG relevance scores
4. the most relevant IG frame positions
5. Grad-CAM maps for the video frames

The visualization utilities can then overlay the Grad-CAM maps on the
corresponding frames and display the associated IG scores and temporal
information.

These outputs are intended for qualitative inspection and illustration.
They are separate from the quantitative faithfulness and plausibility
evaluations.


## XAI evaluation

The quantitative evaluation is organized around **faithfulness** and
**plausibility**.

Descriptive temporal summaries complement these analyses but are not treated
as an additional quantitative evaluation criterion.


## Faithfulness

Faithfulness evaluates whether features identified as relevant by an
explanation method actually influence the model prediction.

The implementation uses perturbation-based comparisons between
explanation-guided perturbations and random perturbations.


### Integrated Gradients temporal faithfulness

Temporal faithfulness is evaluated at the Transformer-input embedding level.

Frame positions are ranked according to their IG relevance. Highly relevant
frame embeddings are progressively replaced with zero embeddings and the
resulting changes in the explained target-class score and probability are
measured.

The same procedure is repeated using randomly selected valid sequence
positions.

The comparison therefore tests whether perturbing IG-selected positions has a
stronger effect on the prediction than perturbing the same number of randomly
selected positions.

The image frames themselves are not removed in this analysis. The perturbation
is performed on the latent embeddings supplied to the Transformer.


### Grad-CAM spatial faithfulness

Spatial faithfulness evaluates whether highly relevant Grad-CAM regions have a
stronger influence on the model prediction than random image regions.

Frames are selected based on their mean Grad-CAM activation. Within the
selected frames, highly relevant Grad-CAM pixels are masked.

The resulting prediction change is compared with repeated random occlusions
using the same selected frames and the same number of masked pixels.

This provides a perturbation-based comparison between Grad-CAM-selected and
random spatial regions.


### Faithfulness implementation

The main files are:

    evaluation/Faithfulness/perturbation_eval.py

which implements the perturbation mechanisms and metrics, and

    evaluation/Faithfulness/faithfulness_core.py

which coordinates the complete IG and Grad-CAM faithfulness evaluation.

For one video, the evaluation is run through:

    evaluation/Faithfulness/run_faithfulness.py

For multiple videos, the combined batch runner is:

    evaluation/Faithfulness/run_faithfulness_and_temporal_summaries.py


## Plausibility

Plausibility evaluates whether the generated explanations are consistent with
domain-specific expectations derived from facial Action Units.

The plausibility analyses require AU annotations and are therefore limited to
videos for which corresponding annotations are available.


### Grad-CAM spatial plausibility

Spatial plausibility compares Grad-CAM relevance with predefined facial regions
associated with pain- and disgust-relevant AUs.

The analysis uses fixed regions of interest (ROIs) on the aligned face crop.

For each ROI, the fraction of the total Grad-CAM relevance located within the
region is computed. Because facial ROIs differ in size, this relevance fraction
is normalized by the relative size of the ROI.

A normalized value above 1 therefore indicates that the ROI contains more
Grad-CAM relevance than expected from its image area alone.

Pain-specific and disgust-specific ROI scores are compared to obtain a
class-specific relevance contrast.

The region associated with AU9/AU10 is shared between pain and disgust and is
reported separately rather than contributing to the class-specific contrast.

The ROIs are broad spatial references and should not be interpreted as
pixel-level AU segmentation masks.

The corresponding implementation is located in:

    evaluation/Plausibility/grad_CAM_ROI_AU_comparison.py


### Integrated Gradients temporal plausibility

Temporal plausibility compares frame-level IG relevance with the temporal
development of class-relevant AU intensities.

The analysis evaluates whether stronger activity of pain- or disgust-relevant
AUs tends to coincide with stronger IG relevance across the sequence.

The corresponding implementation is located in:

    evaluation/Plausibility/run_ig_au_intensity_eval.py


### Plausibility runner

Both AU-based plausibility analyses can be executed across the annotated videos
through:

    evaluation/Plausibility/run_plausibility.py


## Descriptive temporal summaries

The temporal summaries provide an exploratory description of **when**
explanation relevance occurs within a video.

They are separate from the faithfulness and plausibility evaluations.


### IG temporal summary

The IG summary contains frame-level relevance scores and identifies the
highest-ranking temporal positions.

This makes it possible to inspect where the strongest positive IG relevance is
located within the selected video window.


### Grad-CAM temporal summary

Grad-CAM itself produces spatial heatmaps.

For descriptive temporal analysis, each heatmap is reduced to frame-level
summary measures such as its mean activation.

These values describe how the amount of spatial Grad-CAM evidence changes
across the sequence.

The resulting curve should therefore be interpreted as a **temporal summary of
spatial Grad-CAM evidence**, not as a temporal attribution method equivalent to
IG.


### Temporal-summary runner

For one video, both summaries are generated through:

    evaluation/run_temporal_summary_IG_Grad_CAM.py

The temporal summaries can also be generated as part of the multi-video
faithfulness workflow.


## Combined multi-video evaluation

The runner

    evaluation/Faithfulness/run_faithfulness_and_temporal_summaries.py

processes multiple videos and combines:

1. temporal IG faithfulness
2. spatial Grad-CAM faithfulness
3. descriptive IG temporal summaries
4. descriptive Grad-CAM temporal summaries

The resulting faithfulness and temporal outputs can be aggregated through:

    evaluation/summarize_faithfulness_and_temporal_results.py

AU-based plausibility is executed separately because it requires the
AU-annotated subset of the data:

    evaluation/Plausibility/run_plausibility.py


## Padding handling

The clean temporal pipeline selects each available source frame at most once.

If fewer real frames are available than the configured maximum sequence length,
the dataset returns the shorter real sequence. Zero-padding is added only when
variable-length sequences are combined into a batch.

The boolean sequence mask has the following meaning:

```text
True  = real frame
False = padded position
```

For partially unfrozen models, only positions marked as real frames are passed
through the VAE. The same mask is forwarded to the Transformer and pooling
layers.

XAI evaluation also respects this mask, so padded positions are excluded from
temporal relevance, faithfulness, and spatial ROI evaluation.


## Archived scripts

The directory

    src/XAI/archiv/

contains older scripts retained for reference.

These files are not part of the current XAI evaluation workflow and should not
be used as the primary entry points for reproducing the reported analyses.
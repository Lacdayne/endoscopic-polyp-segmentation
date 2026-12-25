# Endoscopic Polyp Segmentation

An end-to-end computer vision research project for **segmentation of polyps in both endoscopic images and videos**. It combines U²-Net image segmentation, pseudo-label generation for video, an UNet-ConvLSTM temporal model, quantitative experiments, and two local Flask web applications.

**Research scope:** 10 image training runs · 532 recorded epoch rows · 7 documented tuning iterations · 13 original checkpoints · image and video inference

## Overview

The image branch learns binary polyp masks from annotated endoscopy images. The video branch uses the trained image model to generate pseudo-labels for consecutive frames, then trains an UNet-ConvLSTM to predict the central frame mask. The original video web application also supports an independent frame-wise U²-Net path.

```mermaid
flowchart LR
    A[Image-mask pairs] --> B[Preprocessing and augmentation]
    B --> C[U2-Net training]
    C --> D[Image evaluation and inference]
    D --> E[Image web application]
    F[Endoscopy video] --> G[OpenCV frame extraction]
    C --> H[U2-Net pseudo-labels]
    G --> H
    G --> I[Five-frame sequences]
    H --> I
    I --> J[UNet-ConvLSTM training]
    J --> K[Temporal video inference]
    C --> L[Frame-wise video inference]
    F --> L
    L --> M[Video overlay application]
    K --> M
```

The original research workflow is preserved below. Temporal inference is a distinct research path; the original web server was frame-wise. The added portable launcher supports either mode with an existing checkpoint.

![Original workflow from the project report](assets/report_originals/figure_01_01_01.png)

## Technical contributions

- Image/mask preparation, RGB and grayscale exploratory analysis, classical augmentation and a synthetic augmentation comparison using pretrained Polyp-DDPM.
- U²-Net training and evaluation, multiple loss and hyperparameter configurations, early stopping, checkpoint selection and segmentation post-processing.
- Video frame extraction, U²-Net pseudo-label generation, five-frame sequence datasets, UNet-ConvLSTM training, mixed precision, gradient accumulation and cosine learning-rate scheduling.
- Region/contour analysis, mask overlays, highlight-video generation, and separate image/video Flask interfaces.
- Original experiment logs, figures and model provenance retained for inspection. Portable inference and installation utilities were added after training; historical research code and metrics are unchanged.

## Experimental results

### Image segmentation

The original report's selected V4 per-image validation analysis (Figure 18) reports:

| Dice | IoU | Precision | Recall |
| ---: | ---: | ---: | ---: |
| 0.827 | 0.731 | 0.898 | 0.802 |

![Original V4 validation results](assets/report_originals/figure_18_01_01.png)

All ten original training CSVs are included under [`image_segmentation/results/`](image_segmentation/results/). The run named `batch8_lr1e-4_ep100_main` reached a **peak logged Dice of 0.8807 at epoch 96**, also its minimum logged validation loss epoch. This logged metric and the report's per-image V4 result are different evaluation summaries; they must not be treated as interchangeable test-set scores.

![Original V1–V7 validation comparison](assets/report_originals/figure_15_01_01.png)

The [complete experiment history](docs/experiment_history.md) includes the CSV-derived results for every run, the original V1–V7 configuration tables, baseline and augmentation plots, and per-image metric analyses.

### Video segmentation

The temporal model uses U-Net spatial features and a ConvLSTM bottleneck, with a five-frame input window and a center-frame output. The original report includes training/validation loss-gap and learning-rate analyses. The uploaded video training artifacts use teacher-generated pseudo-labels, so no independent expert-annotated video accuracy or clinical validation is claimed.

![Original video training loss-gap analysis](assets/report_originals/figure_22_01_01.png)

The portable video CLI now runs both **frame-wise U²-Net** and **UNet-ConvLSTM temporal** inference using the existing trained weights. Both modes produced decodable MP4 output on original sample video frames in CPU smoke tests. The separate image CLI produced a binary mask on an original sample image. See [validation evidence](docs/validation.md) for exact scope; these are not new accuracy benchmarks.

## Applications and quick start

Both original frontends and backends are included. Portable local Flask launchers preserve the original research scripts while avoiding hard-coded image paths and unsafe upload filenames.

1. Install compatible dependencies for the required branch: [installation guide](docs/installation.md).
2. Place the trained weights using the [checkpoint registry and setup instructions](weights/README.md).
3. Run the image app from the repository root:

   ```bash
   python image_segmentation/serve.py
   ```

   Open `http://127.0.0.1:5001`.

4. Run the frame-wise video app:

   ```bash
   python video_segmentation/src/serve.py
   ```

   Open `http://127.0.0.1:5000`.

For separate image, frame-wise video and temporal video CLI inference, see the [verified commands](docs/installation.md). The Flask integration itself was not exercised in the packaging environment because Flask was unavailable. Browser video playback also depends on the available MP4 encoder.

## Repository guide

| Path | Contents |
|---|---|
| [`image_segmentation/`](image_segmentation/) | U²-Net variants, training, evaluation, original image web application and all ten original experiment logs |
| [`video_segmentation/`](video_segmentation/) | Frame extraction, pseudo-labels, temporal data loader/model/training, video inference, region analysis, original frontend and backend |
| [`experiments/`](experiments/) | Original report tuning configurations and machine-readable CSV summaries |
| [`assets/report_originals/`](assets/report_originals/) | Original research plots and workflow evidence |
| [`docs/`](docs/) | Data setup, method, experiment history, provenance, technical audit and validation |
| [`weights/`](weights/) | All 13 original weights inventoried with SHA-256 and installation paths |
| [`tools/`](tools/) | Non-destructive checkpoint preparation and static integrity checks |

Large datasets, source videos, bulk masks and weight binaries are not tracked in Git. Full data setup and original dataset sources are documented in [dataset.md](docs/dataset.md). Medical-image demonstration assets and the full academic report are retained separately for redistribution review.

## Limitations

This is a research prototype, not a clinically validated medical device. Historical sigmoid/loss and preprocessing inconsistencies, dataset split provenance, and the lack of independent frame-level video ground truth are documented in the [technical audit](docs/technical_audit.md). The historical training code has not been changed or rerun.

## Contribution and attribution

I carried out the project's technical work, including preprocessing, model implementation/adaptation, training, experiments, evaluation and application development. The original academic course report has three group authors; its attribution is retained separately. U²-Net, ConvLSTM, datasets and pretrained Polyp-DDPM are credited in [third-party notices](THIRD_PARTY_NOTICES.md). Original upstream licenses are preserved in their respective source directories.

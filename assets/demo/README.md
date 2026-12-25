# Application demos and qualitative results

These previews document the original research project. They are not fabricated illustrations, newly trained models, or evidence of a hosted web service. Original source files and research results are unchanged.

## Image application

![Image segmentation web application](image_application.jpg)

Original report Figure 26: uploaded image and its predicted overlay.

## Video application

![Video segmentation web application](video_application.jpg)

Original report Figure 25: completed video-overlay application. The historical web server uses frame-wise U²-Net; the temporal UNet-ConvLSTM pipeline is separate.

![Paired animated video preview](video_overlay_preview.gif)

An existing original sample video and saved overlay, paired in frame order. The original clips each have 85 frames at 30 fps. The preview samples every sixth frame (15 displayed frames at 5 fps) and does not run the model again. Redaction regions are obscured identically on both sides. The original saved overlay is shown as-is outside those regions; it is not asserted to be an independent temporal benchmark.

## Qualitative results

The following are original V4 examples from Figure 16. Panels left to right: input image, ground-truth mask, predicted mask, ground-truth overlay, predicted overlay.

### Strong prediction — Dice 0.923, IoU 0.857

![Original V4 strong prediction](v4_strong_case.jpg)

### Difficult prediction — Dice 0.157, IoU 0.085

![Original V4 difficult prediction](v4_difficult_case.jpg)

The difficult case predicts only a small portion of the annotated target. These illustrative cases do not establish aggregate performance. See [experiment history](../../docs/experiment_history.md) for the original validation summaries.

## Provenance and display processing

| Preview | Original source |
| --- | --- |
| image_application.jpg | Report Figure 26 |
| video_application.jpg | Report Figure 25 |
| v4_strong_case.jpg | Report Figure 16, case 4 |
| v4_difficult_case.jpg | Report Figure 16, case 2 |
| video_overlay_preview.gif | Original sample test234567891.mp4 and saved overlay_test234567891.mp4 |

Display copies were resized and encoded for GitHub. Rectangular regions containing displayed metadata/filenames were obscured, and the GIF uses selected frames of the original clips. Original masks, reported metrics, model weights and stored research outputs were not edited. The masks shown in the display copies have not been recomputed. The [checksums](provenance.csv) identify the exact source and preview files. Raw clinical files and the full report remain outside Git. See [third-party notices](../../THIRD_PARTY_NOTICES.md) for attribution and rights.

To run inference yourself, see [installation](../../docs/installation.md). Existing checkpoint binaries are required and are not yet publicly downloadable.

# Datasets and local layout

The original report describes Kvasir-SEG (image and mask pairs) and Hyper Kvasir (video-level labels). The report's nominal dataset counts are not proof of the exact training subsets. Actual split lists and complete datasets were not supplied in the supplied archives.

Original source references:
- Kvasir-SEG: https://www.kaggle.com/datasets/kuece16/kvarsir-seg/data
- Hyper Kvasir: https://www.kaggle.com/datasets/kelkalot/the-hyper-kvasir-dataset/data

Verify dataset terms and use the original local folders. Do not upload patient media or bulk datasets.

```text
image_segmentation/
  [local Kvasir-SEG root]/
    train/images/
    train/masks/
    val/images/
    val/masks/
video_segmentation/
  data/
    train/videos/
    train/frames/<video_id>/
    train/masks/<video_id>/
    val/videos/
    val/frames/<video_id>/
    val/masks/<video_id>/
    test/videos/
    test/frames/<video_id>/
    test/masks/<video_id>/
```

The historical image script refers to Kaggle paths and pairs filenames. The video sequence loader sorts frames/masks and uses the central frame's target. Preserve the original split and verify video-level separation, file identity and temporal augmentation before any future retraining.

Video pseudo-masks are teacher-model outputs, not independently expert-annotated labels. The dataset and all generated frame/mask collections remain local.

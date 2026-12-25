# Research and experiment history

The original academic report, CT255-NVTM.docx, documents literature review, data acquisition, data analysis, model construction, classical and synthetic augmentation, V1–V7 tuning, validation analysis, video training, and image/video application testing. Its results are retained as historical reported results. This package adds provenance and verification; it does not rerun training.

## Image training logs (all original CSVs)

All 10 original logs were read and CRC-checked from result1.zip, result2.zip and result3.zip: **532 epoch rows**. The following summary is calculated directly from the original CSV columns. Peak Dice is not automatically the score at the saved checkpoint.

| Experiment | Logged rows | Peak logged Dice | Peak epoch | Min validation loss | Min-loss epoch |
|---|---:|---:|---:|---:|---:|
| `batch12_lr1e-4_ep50_th0.55` | 50 | 0.8585 | 50 | 1.3399 | 42 |
| `batch8_lr1.5e-4_ep50` | 50 | 0.8164 | 45 | 0.7283 | 47 |
| `batch8_lr1e-4_ep100` | 63 | 0.8696 | 54 | 1.3406 | 54 |
| `batch8_lr1e-4_ep100_main` | 100 | 0.8807 | 96 | 1.3369 | 96 |
| `batch8_lr1e-4_ep20` | 20 | 0.7214 | 18 | 0.7412 | 16 |
| `batch8_lr1e-4_ep50` | 50 | 0.8181 | 47 | 0.7281 | 47 |
| `batch8_lr1e_4_ep50_lossBCE_Dice` | 50 | 0.8604 | 50 | 1.3444 | 49 |
| `batch8_lr1e_4_ep50_lossBCE_Dice_ElasticTransform` | 50 | 0.8515 | 47 | 1.3470 | 47 |
| `batch8_lr1e_4_ep50_min20` | 50 | 0.8411 | 45 | 1.3502 | 45 |
| `batch8_lr2e-4_ep50` | 49 | 0.8028 | 40 | 0.7287 | 40 |

[Machine-readable summary](../experiments/experiment_summary.csv) · [Original results](../image_segmentation/results/)

## V1–V7

The report's seven before/after parameter tables are preserved in [report_v1_v7_configurations.csv](../experiments/report_v1_v7_configurations.csv) (143 parameter rows). The directory names of experiments provide hints, not proof of all settings. The saved historical training script is the final configuration, not necessarily every run's exact version.

V4 mean per-image validation metrics, report section 4.4.2/Figure 18: Dice 0.827, IoU 0.731, Precision 0.898, Recall 0.802. The report also discusses Dice 0.947 and IoU 0.912 in its related-work comparison; those claims are retained as report context rather than attributed to a particular recovered log or independent test split without additional linkage.

## Classical vs synthetic augmentation

Report Table 8 records:

| Method | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Classical augmentation | 0.2686 | 0.1684 | 0.1693 | 0.9867 |
| Pretrained Polyp-DDPM synthetic augmentation | 0.2754 | 0.1742 | 0.1746 | 0.9815 |

These figures describe the reported augmentation comparison, not the final image model. The original augmentation investigation is retained. The standalone notebooks mentioned in the report are not present among the six archive members; no historical notebooks were fabricated. The separate review bundle preserves report images and code screenshots where appropriate.

## Video research

Original source includes frame extraction, teacher mask generation, sequence dataset, UNet-ConvLSTM, training and visualization. The current historical source sets sequence length 5, base channels 32, batch size 4, AdamW LR 1e-4, 40 planned epochs, gradient accumulation 2 and cosine schedule. The report discusses a 30-epoch loss-gap plot; exact raw video training CSVs were not included in the supplied archives, so the original plots and reported findings are retained without inventing epoch logs. Three temporal checkpoints are present (epochs 16, 20 and 24).

## Original figures

| Report figure | Evidence |
|---|---|
| 1 | [Hình 1: Workflow tổng thể của hệ thống](../assets/report_originals/figure_01_01_01.png) |
| 2 | [Hình 2: Sơ dồ Histogram RBG và Grayscale (line plot)](../assets/report_originals/figure_02_01_01.png) |
| 3 | [Hình 3: Sơ đồ Histogram RBG và Grayscale (bar chat và desnsity plot)](../assets/report_originals/figure_03_01_01.png) |
| 3 | [Hình 3: Sơ đồ Histogram RBG và Grayscale (bar chat và desnsity plot)](../assets/report_originals/figure_03_02_01.png) |
| 4 | [Hình 4: Sơ đồ Stacked RGB Histogram](../assets/report_originals/figure_04_01_01.png) |
| 5 | [Hình 5: Sơ đồ Loss Curve](../assets/report_originals/figure_05_01_01.png) |
| 6 | [Hình 6: Ma trận Confusion trên tập Validation](../assets/report_originals/figure_06_01_01.png) |
| 9 | [Hình 9: Sơ đồ Loss Curve](../assets/report_originals/figure_09_01_01.png) |
| 10 | [Hình 10: Ma trận Confusion](../assets/report_originals/figure_10_01_01.png) |
| 12 | [Hình 12: Biểu đồ so sánh các metric trước và sau tăng cường dữ liệu](../assets/report_originals/figure_12_01_01.png) |
| 14 | [Hình 14: Sơ đồ Comparison of Data](../assets/report_originals/figure_14_01_01.png) |
| 15 | [Hình 15: Sơ đồ so sánh các lần tinh chỉnh trên tập validation](../assets/report_originals/figure_15_01_01.png) |
| 17 | [Hình 17: Sơ đồ phân bố các chỉ số](../assets/report_originals/figure_17_01_01.png) |
| 18 | [Hình 18: Sơ đồ giá trị trung bình trên tập validation](../assets/report_originals/figure_18_01_01.png) |
| 19 | [Hình 19: Biểu đồ IoU-Dice](../assets/report_originals/figure_19_01_01.png) |
| 20 | [Hình 20: Histogram of Dice Scores on Validation Set](../assets/report_originals/figure_20_01_01.png) |
| 21 | [Hình 21: Biểu đồ Tán xạ SSIM so với IoU](../assets/report_originals/figure_21_01_01.png) |
| 22 | [Hình 22: Biểu đồ Loss Gap](../assets/report_originals/figure_22_01_01.png) |
| 23 | [Hình 23: Sơ đồ Learning Rate Schedule](../assets/report_originals/figure_23_01_01.png) |
| 24 | [Hình 24: Giao diện ban đầu](../assets/report_originals/figure_24_01_01.png) |

The [figure manifest](report_original_figure_manifest.csv) records provenance, original embedded-image hashes, and which medical/example figures are retained in the private review package. Selected historical V4 and application previews with display-only metadata redactions are available in the [demo gallery](../assets/demo/README.md). Raw source videos and the full report remain outside Git.

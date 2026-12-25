# Project publication status

- Source audit: six original archives inventoried; selected source, logs, plots and 13 checkpoints verified.
- Repository: both image and video pipelines, original model variants, frontend/backend and research scripts are published on main.
- Research evidence: 10 CSVs, 532 logged epoch rows, V1–V7 configuration tables and original figures are included.
- Integrity: initial publication matched all 143 packaged Git blob hashes.
- Demonstrations: original image and video application screenshots, a paired animated video preview and two original V4 qualitative cases are in [the demo gallery](../assets/demo/README.md). Only display copies were resized/redacted.
- Validation: original-input CLI smoke tests passed for the image, frame-wise video and temporal video checkpoints. Flask end-to-end, full dataset evaluation and independent temporal accuracy comparison have not been run in the packaging environment.
- Data: the full datasets and raw clinical media remain local.
- Weights: 13 original SHA-256 hashes and expected paths are documented; no weight binaries have been published. Release preparation is supported by the existing local utility.
- Research preservation: the demo/documentation update does not change Python source, training configuration, original result files or checkpoint registry. No new training or numerical benchmark was performed.

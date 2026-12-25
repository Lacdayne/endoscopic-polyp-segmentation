# Technical audit and limitations

All original research source and experimental artifact bytes are preserved. New entry points are separate; no scientific training objective, model architecture, checkpoint or historical metric was changed.

| Finding | Evidence and disposition |
|---|---|
| Historical temporal inference copied existing masks | `video_segmentation/src/inference.py` defines `predict_sequence` but the processing loop reads masks from the test directory. New `predict_temporal.py` and `predict_video.py` call UNet-ConvLSTM directly and emit center-frame predictions. |
| Distinct video model paths | Original `video_segmentation/src/server.py` uses U²-Net per frame. Temporal research is a separate model. New `src/serve.py` exposes an explicit mode; not a claim about the old application. |
| Sigmoid/loss inconsistency | `image_segmentation/model/u2net.py`, `U2Net_train.py`, `video_segmentation/src/unet_convlstm.py` and `losses.py` combine probability outputs with operations intended for logits. Correcting training requires a separate experiment; no historical results were altered. |
| Training/inference differences | Original inference scripts differ in resize, scaling, threshold and frame index. Portable entry points use explicit options and center-frame output. No independent accuracy comparison was performed. |
| Pairing and augmentation | Historical image/video code pairs sorted lists; sequence augmentation seed resets may not synchronize all randomness. Dataset split manifests and complete data remain local, so leakage and mask alignment could not be independently audited. |
| Metrics | Logged Dice and per-image report averages are not interchangeable. AUC from thresholded masks is limited. The final supplied training script chooses best weights by validation loss. |
| Checkpoint compatibility | All 13 original weight files passed full-byte SHA-256 verification; three key weights also passed strict model loading and real-input inference. Other ten were not forward-tested. |
| Web runtime | Original web sources and both frontends are retained. Added launchers remove hard-coded image paths, use generated upload names, safe file serving and debug=False. They were syntax checked only because Flask is unavailable. |
| Video codec | Real video inference output decoded correctly using MP4V fallback after AVC1 encoder failure. Browser playback is environment dependent; audio is not copied. |
| Video evaluation | U²-Net pseudo-labels are not independent expert masks; original reported video plots do not establish clinical accuracy. Negative validation/train loss gap alone does not prove generalization. |
| Data and media | Full datasets are intentionally local; original qualitative assets and course report require redistribution review. No new quantitative clinical benchmark is asserted. |

This project is a research prototype and must not be represented as a certified diagnostic tool or production-ready medical system.

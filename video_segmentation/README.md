# Video segmentation

The original video pipeline includes extraction, U²-Net pseudo-labeling, sequence dataset construction, UNet-ConvLSTM, training, mask/region analysis and highlight-video utilities. The original web application performs frame-wise U²-Net inference. The separate portable `src/predict_video.py` and `src/serve.py` support explicit frame-wise or temporal inference. Both original web assets and the original scripts are preserved; historical pseudo-label evaluation is not independent clinical validation.

See [setup](../docs/installation.md), [architecture](../docs/architecture.md) and [technical audit](../docs/technical_audit.md).

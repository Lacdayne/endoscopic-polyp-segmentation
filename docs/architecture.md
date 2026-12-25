# Architecture and model paths

## Image segmentation

The original image branch retains the U²-Net architecture and model variants (`model/`), training and testing (`U2Net_train.py`, `U2Net_test.py`), comparison script, original Flask server, and frontend. U²-Net supplies nested multi-scale features and fused/side outputs. The final supplied training script selects the fused output for its loss; the architecture's side outputs do not by themselves prove that every experiment used multi-output deep supervision.

## Video segmentation

OpenCV extracts frames in each video split. The separately stored U²-Net model predicts per-frame pseudo-masks. `SequenceSegDataset` forms ordered windows, pairing each window with its center-frame mask. `UNetConvLSTM` uses U-Net spatial encoding, ConvLSTM at the bottleneck and center-frame skip connections to decode a binary mask. A five-frame window has a center target; the original recurrent state is unidirectional, so the decoded center state does not necessarily use future-frame information.

The original Flask video server applies U²-Net independently per frame. The temporal research model is not the same implementation. New `src/predict_video.py` and `src/serve.py` explicitly select either frame-wise or temporal inference with the original trained checkpoints. Temporal output omits the first and last two frames, and generated video has no audio. No new model architecture, training run or benchmark was added.

## Historical and portable runtime paths

Original source and research outputs are preserved byte-for-byte. `predict_image.py`, `predict_temporal.py`, `predict_video.py` and the two `serve.py` launchers are added, separately labeled runtime utilities. They use strict checkpoint loading and explicit preprocessing/thresholds. Their outputs are not replacements for historical reported results.

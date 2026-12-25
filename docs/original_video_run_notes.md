# Original VS Code guide — summary

The original Vietnamese guide uses a Python venv, OpenCV, Pillow, tqdm, Albumentations (it specifically mentions 1.4.3) and a PyTorch CUDA 12.1 wheel installation. The report separately lists a historical CUDA 11.8 environment; the exact working environment must be verified locally.

The original guide clones upstream `xuebinqin/U-2-Net` into `U2NET` and places the teacher checkpoint at `U2NET/saved_models/u2net/u2net_epoch50_320px.pth`. This repository already preserves the recovered dependency sources, so do not clone over them.

The guide's CLI order is: place a test video in `data/test/videos/`, extract frames, generate masks, run inference and render overlay video. The historical inference script has the copied-mask issue documented in the technical audit; use the separate temporal entry point for new model predictions.

The original guide contains a Google Drive checkpoint link whose access and redistribution status have not been verified; no unverified download URL is advertised here.

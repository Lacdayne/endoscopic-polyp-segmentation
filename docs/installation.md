# Installation, training and inference

The original report lists Python 3.10.12, PyTorch 2.1.0/CUDA 11.8 and OpenCV 4.8; the original video guide also mentions Albumentations 1.4.3 and CUDA 12.1. The exact historic environment cannot be reconstructed without the original lockfile. The requirements are source-derived, not a verified pinned environment.

The repository can be cloned publicly. The model registry contains hashes and expected paths, not downloadable binaries; local inference requires access to the original checkpoints. To view outputs without installing dependencies or weights, see the [demo gallery](../assets/demo/README.md).

In a compatible Python virtual environment with matching PyTorch/torchvision:

```bash
python -m pip install -r image_segmentation/requirements.txt
python -m pip install -r video_segmentation/requirements.txt
python tools/prepare_release_assets.py --archives PATH_TO_ORIGINAL_ZIPS --mode install --key-only
python tools/check_integrity.py
```

## Portable inference (new, no retraining)

Run from repository root. Replace sample paths with your local input paths.

```bash
python image_segmentation/predict_image.py --checkpoint image_segmentation/results/batch8_lr1e-4_ep100_main/best_model_batch8_lr1e-4_ep100_main.pth --image PATH_TO_IMAGE --output image_segmentation/output/mask.png
python video_segmentation/src/predict_video.py --mode framewise --checkpoint video_segmentation/U2NET/saved_models/u2net/u2net_epoch50_320px.pth --input PATH_TO_VIDEO --output video_segmentation/output/framewise.mp4
python video_segmentation/src/predict_video.py --mode temporal --checkpoint video_segmentation/src/checkpoints/best_epoch_24.pth --input PATH_TO_VIDEO --output video_segmentation/output/temporal.mp4
```

The three CLI commands' model paths and 320px workflows were tested with original sample inputs and checkpoints. The smoke tests used short frame limits, not full-video benchmarks. The temporal mode emits N-4 center frames, no audio. Outputs are written to new paths. MP4 `avc1` is attempted first, then `mp4v`; playback depends on the environment. Image/temporal defaults use raw 0–255 scaling to mirror the supplied historical training tensors, while the teacher uses 0–1; exact accuracy under these choices is not independently validated.

## Original web interfaces with portable local launchers

```bash
python image_segmentation/serve.py
python video_segmentation/src/serve.py
```

Image: `http://127.0.0.1:5001`. Video: `http://127.0.0.1:5000`. To select temporal video:

```bash
python video_segmentation/src/serve.py --mode temporal --checkpoint video_segmentation/src/checkpoints/best_epoch_24.pth
```

Do not expose the local research application to public networks. Flask was unavailable in the packaging environment; the new launchers were syntax checked, not tested end to end.

## Historical research commands (reference; not executed)

The image training/evaluation scripts preserve original Kaggle/Colab absolute paths. Configure these on a separate copy to point to the original local data. Importing the historical image training script may start training; do not import it for a smoke test.

From `video_segmentation/`, the original data extraction and mask generation scripts accept `--split train`, `val` or `test`:

```bash
python -m src.extract_frames --split test
python -m src.generate_masks_u2net --split test
```

Historical training: `python -m src.train` (not executed during this work). Do not use historical `src/inference.py` to establish new predicted masks: its loop copies existing masks, as documented in the technical audit. The added temporal CLI actually calls the model.

# Original model checkpoints

All 13 distinct original checkpoint files (nine image experiment weights, three temporal checkpoints and one video U²-Net teacher) were read completely from the original archives and SHA-256 verified. Their total size is 2,046,760,989 bytes. See [model_registry.csv](model_registry.csv) and [SHA256SUMS.txt](SHA256SUMS.txt). No weight bytes were modified. **Availability: no checkpoint binaries have been published in GitHub Releases.** The registry records the original files and checksums; visitors without local weights can inspect the [application demos](../assets/demo/README.md).

Three key checkpoint files passed original-input inference smoke tests:
- `best_model_batch8_lr1e-4_ep100_main.pth` (image).
- `u2net_epoch50_320px.pth` (video frame-wise/teacher).
- `best_epoch_24.pth` (temporal UNet-ConvLSTM).

## Install directly from existing local archives

From repository root, use the folder that contains the original six ZIP files:

```bash
python tools/prepare_release_assets.py --archives PATH_TO_ORIGINAL_ZIPS --mode install
```

Use `--key-only` if you need only the three main inference weights. Alternatively:

```bash
python tools/prepare_release_assets.py --local-image "E:/U-2-Net" --local-video "E:/Polyp-seg" --mode install
```

The utility verifies every hash and refuses to overwrite a different destination file. It never reads model objects or trains.

## Prepare assets for GitHub Releases

```bash
python tools/prepare_release_assets.py --archives PATH_TO_ORIGINAL_ZIPS --mode release
```

This creates `release_assets/`, excluded from ordinary Git. If the project owner has rights to redistribute these trained weights, attach the files to a GitHub Release. After publishing, add actual asset URLs and statuses to the registry. No URLs have been fabricated. After downloading release assets to a local folder, install using `--release-dir PATH_TO_DOWNLOADED_ASSETS --mode install`.

Do not commit the binary weights to ordinary Git. Verify local or downloaded weights with `python tools/check_integrity.py --weights` after all 13 are installed.

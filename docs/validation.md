# Verification results

The packaging pass read all six original ZIPs and checked every selected source, experiment artifact and checkpoint by full-byte CRC/SHA-256. All ten original image CSVs and 532 epoch rows were retained. All 13 weight files were read in full; the three principal weights were used for real-input CPU smoke tests.

| Actual test | Result | Scope |
|---|---|---|
| U²-Net image CLI at 320px | PASS | Existing `ep100_main` checkpoint; original 256×256 sample; binary mask dimensions matched input |
| Frame-wise video CLI at 320px | PASS | Existing `u2net_epoch50_320px` checkpoint; 3 original input video frames, 3 decodable output frames |
| Temporal video CLI at 320px | PASS | Existing `best_epoch_24` checkpoint; 5 original input video frames, 1 decodable center-frame output |
| Original artifact CRC/hash verification | PASS | All selected archive source and result files, all 13 checkpoint binaries |
| Python syntax and original hashes | See final static check record | `tools/check_integrity.py` |
| Flask end-to-end | BLOCKED | Flask and Albumentations unavailable in packaging environment |
| Full dataset accuracy or independent video ground truth | NOT RUN | Datasets retained locally; no retraining requested |
| GitHub Release downloads or clean-clone runtime | NOT RUN | Repository is public; checkpoint binaries are not published |

The smoke tests used original checkpoint bytes, `weights_only=True` and `strict=True`. Generated MP4 output used MP4V because AVC1 failed in this environment. Frame counts were checked by decoding the output files. No training, fine-tuning or evaluation of accuracy was performed. Individual test outputs are recorded in `test_results.json`. The private clinical sample inputs and newly produced smoke-test videos are not in the public Git payload. Selected historical demonstration previews are provided separately in [the demo gallery](../assets/demo/README.md); they are not results of these smoke tests.

## Final packaging checks

Original hash checks: 111; Python syntax checks: 45
PASS: static integrity only, not full runtime validation.

All 13 release assets were extracted to a separate local directory and SHA-256 verified using the supplied utility. All local links in new recruiter-facing documentation resolved. Original upstream README assets are retained as attribution, not a guarantee of its historical links.

## Published source verification

The original 143-file publication was checked against the packaged source manifest using Git blob hashes: every path and blob matched. The demo documentation update adds previews without modifying training or inference source, original experiment artifacts, or checkpoint metadata. The original applications are shown in historical screenshots; the portable Flask launchers have not been retested end to end.

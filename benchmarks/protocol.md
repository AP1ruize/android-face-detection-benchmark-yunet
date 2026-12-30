# Evaluation protocol

## Reproduce the matrix

Use Python 3.11 or newer. For the recorded Windows x64 CPU environment, use CPython 3.13.3 and `python -m pip install -r requirements-benchmark.lock`. The lock pins direct and transitive runtime versions. It does not pin platform-specific wheel hashes. For other compatible environments, install `requirements.txt`. Then follow the [desktop guide](../docs/desktop.md) for FP32 and FP16, then follow the [dataset guide](../datasets/README.md) for WIDER validation and Open Images calibration. Use the official 2023mar checkpoint. Never use the earlier noise-calibrated smoke model for this comparison.

```sh
python tools/run_matrix.py --runs runs/repro --workers 6 --dry-run
python tools/run_matrix.py --runs runs/repro --workers 6
python tools/plot_public.py --runs runs/repro --output runs/repro/public-comparison.svg
```

Run from the repository root. To resume an interrupted experiment, rerun the identical command at the same Git revision. Keep the prediction JSONL, `.meta.json` and `.checkpoint.json` together. The evaluator checks the model, input data, settings, runtime, evaluation source files and committed prediction prefix before appending. A new commit, even a documentation change, changes the recorded revision.

Use a fresh `--runs` directory for changed inputs or environments and for runs predating these records. Preserve the original files for comparison. If a check fails, investigate the mismatch before restarting. Do not copy checkpoint files between runs.

 Keep per-image predictions and model files local. The runner checks the WIDER image archive, computes AP, and writes public-tables.md only after all 32 configurations pass summary checks.

## Models and images

Each original image is resized directly to a square with side 320, 384, 480 or 640 using bilinear interpolation. This changes non-square aspect ratios. No multi-scale fusion, test-time flips, crops or retraining are used. Boxes are mapped back to the original pixels. All configurations use NMS at 0.30.

| Key | Runtime | Weights and input |
| --- | --- | --- |
| cv | OpenCV FaceDetectorYN | Original FP32 checkpoint, size set through OpenCV |
| fp32 | ONNX Runtime CPU | Dynamic FP32 graph, opset 13 |
| fp16 | ONNX Runtime CPU | Converted FP16 graph with FP32 external I/O |
| int8 | ONNX Runtime CPU | Static per-channel QDQ, signed weights and unsigned activations |

A single INT8 model calibrated at 320 on 200 held-out Open Images samples is reused across resolutions. Larger resolutions therefore assess transfer of the same calibration. These names describe the graphs. They do not guarantee execution of every operator at that precision. The CPU experiment used Python 3.13, NumPy 2.6.0, SciPy 1.17.1, OpenCV 4.14.0, ONNX 1.24.0, ONNX Runtime 1.32.0 and onnxconverter-common 1.16.0. Each job used six workers with single-threaded detector sessions. Concurrent throughput is excluded from the accuracy tables.

## WIDER FACE

The local Python scorer reads the official Easy, Medium and Hard validation indices from the evaluation archive. It requires one prediction record per image including misses. Inputs are filtered at confidence 0.02 before scoring. It normalizes scores across each complete run, uses the best inclusive-coordinate IoU match at 0.5, excludes detections matched to ignored faces and treats repeat detections on a counted face as false positives. Interpolated AP uses 1,000 normalized score thresholds. The difficulty sets overlap. Never add their face counts.

The results are local validation measurements. No official leaderboard submission or MATLAB equivalence certification was performed. Differences in preprocessing, input resolution, score cutoff or suppression may change results relative to other published numbers.

## Open Images

A fixed confidence threshold of 0.90 is used on the same 1,300 images for each run. Each prediction is matched in descending confidence order to the highest-IoU remaining reference box at IoU ≥ 0.5 using continuous xywh coordinates. Precision, recall and F1 pool box counts across all images. Negative image false-alarm rate counts an image once if it has any detection. A group of individually boxed faces is a positive group. Group-of regions are excluded during selection.

This is a custom stratified benchmark with 845 reference boxes. Its precision depends on the sampling mix. No threshold tuning was performed on these images. The high fixed threshold and single-size resize limit recall. WIDER AP integrates scores, so its numerical value cannot be compared directly with Open Images recall.

For a separate one-image device check, see [Android Release measurements](android-release.md).

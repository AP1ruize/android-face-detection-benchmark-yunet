# YuNet Android Benchmark

A CPU benchmark for pretrained YuNet face detection. Compare inference precision, RGB preprocessing and tensor reuse on Android.

The benchmark measures processing from decoded RGB to detection boxes. Model loading and image decoding are separate from steady-state latency. It does not identify people.

## Data policy

Keep model files, calibration images, device logs and raw measurements local. Use only inputs you have permission to process. Synthetic inputs can exercise the pipeline but cannot establish detection quality.

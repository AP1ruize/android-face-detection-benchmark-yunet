# YuNet Android Benchmark

A CPU benchmark for pretrained YuNet face detection. Compare inference precision, RGB preprocessing and tensor reuse on Android.

The benchmark measures processing from decoded BGR to detection boxes. Model loading and image decoding are separate from steady-state latency. It does not identify people.

## Public dataset results

On 3,226 WIDER FACE validation images, changing ORT FP32 input from 320 to 640 raised Hard AP from 33.16% to 60.06%. At 640, static INT8 reached 59.69%. Across the four sizes, the largest INT8 Hard AP drop relative to FP32 was 0.37 percentage points.

On a separate Open Images V7 sample, the 640 FP32 detector matched 307 of 845 reference boxes and triggered on 5 of 800 verified negatives. At a fixed 0.90 threshold it missed 83 of 100 small single faces. The results describe this sampling scheme and operating point.

![Desktop detection metrics across four resolutions and four model configurations](benchmarks/public-comparison.svg)

[All results](benchmarks/public-tables.md) · [Evaluation protocol](benchmarks/protocol.md) · [Data and license notes](datasets/README.md) · [Android Release check](benchmarks/android-release.md)

The quality sweep ran on desktop CPU. The separate Android Release check used one real image at 320. It measured latency and missed the labeled face. No device accuracy or speed ranking across all 16 configurations is inferred.

## First run

Use a Python 3.11+ virtual environment. From the repository root, run these commands to benchmark one generated image without a camera or dataset.

```sh
python -m pip install -r requirements.txt
python tools/download_model.py models/yunet.onnx
python tools/prepare_model.py dynamic models/yunet.onnx models/yunet-dynamic.onnx
python python/benchmark.py --runtime ort --model models/yunet-dynamic.onnx
python -m unittest discover -s python
python -m unittest discover -s tools
python -m unittest discover -s tests
```

The original 2023mar graph declares 640 × 640 input. Use the dynamic graph for the 320 × 320 ONNX Runtime benchmark.

## Explore the benchmark

- [Desktop inference and quantization](docs/desktop.md) covers FP16 conversion, INT8 calibration and labeled evaluation.
- [Android setup](docs/android.md) covers Java, C++ and ARM NEON, direct tensor buffers and the model-free control.
- [Device results and reproduction steps](benchmarks/android-smoke.md) compare seven configurations on one phone. The six ONNX Runtime configurations produced identical input tensor bytes for the built-in pattern.

To install the native debug APK after building it, select your test device explicitly. The runner uses Android debug access to transfer the model into the benchmark app and retrieve results.

```sh
adb -s SERIAL install -r android/app/build/outputs/apk/debug/app-debug.apk
python tools/run_benchmark.py --serial SERIAL --mode native --model models/yunet-dynamic.onnx --output runs/native.json
python tools/verify_tensor.py runs/native.json
```

## Data policy

Keep model files, calibration images, device logs and raw measurements local. Use only inputs you have permission to process. Synthetic inputs can exercise the pipeline but cannot establish detection quality.

## Attribution

Original code is licensed under [Apache-2.0](LICENSE). YuNet is a pretrained third-party model. See [model provenance and notices](THIRD_PARTY_NOTICES.md).

# YuNet Android Benchmark

A CPU benchmark for pretrained YuNet face detection. Compare inference precision, RGB preprocessing and tensor reuse on Android.

The benchmark measures processing from decoded BGR to detection boxes. Model loading and image decoding are separate from steady-state latency. It does not identify people.

## First run

Use a Python virtual environment. From the repository root, run these commands to benchmark one generated image without a camera or dataset.

```sh
python -m pip install -r requirements.txt
python tools/download_model.py models/yunet.onnx
python tools/prepare_model.py dynamic models/yunet.onnx models/yunet-dynamic.onnx
python python/benchmark.py --runtime ort --model models/yunet-dynamic.onnx
python -m unittest discover -s python
python -m unittest discover -s tools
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

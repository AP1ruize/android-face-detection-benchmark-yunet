# YuNet Android Benchmark

How much time does an Android face detector spend preparing pixels for inference? On one ARM64 phone and one image, **mean preprocessing time fell from 4.416 ms to 0.763 ms** when Java packing was replaced with a C++ ARM NEON implementation via JNI. Both paths fed identical bytes to ONNX Runtime (ORT).

This project benchmarks pretrained YuNet on CPU. It locates faces without identifying people.

[Android results](benchmarks/android-release.md) · [Build guide](docs/android.md) · [Desktop accuracy tables](benchmarks/public-tables.md) · [Data and licenses](datasets/README.md)

## Android Release measurement

One Sony XQ-DQ72 (SM8550, Android 14) ran a non-debuggable ARM64 Release build signed with a local debug key. Each mode used the dynamic FP32 model at 320 × 320 with one CPU thread per library. The input was one 683 × 1024 Open Images image selected before inference. All three modes missed its labeled face at score 0.90 and NMS 0.30.

| Mode | Mean preprocessing | Mean total | Median total | P95 total |
| --- | ---: | ---: | ---: | ---: |
| Java packing + ORT | 4.416 ms | 16.915 ms | 14.899 ms | 22.585 ms |
| Native packing + ORT | 0.763 ms | 9.914 ms | 10.171 ms | 10.660 ms |
| OpenCV FaceDetectorYN | 0.732 ms | 9.186 ms | 8.799 ms | 10.544 ms |

Each row combines two fresh processes, each with 10 warmups and 50 timed iterations. Total latency excludes file reads, image decoding, model loading and serialization. OpenCV includes internal preprocessing and suppression in its detector call.

### Where the time goes

- **Java** reads resized BGR pixels into a byte array and writes each channel into a planar float buffer.
- **Native** uses [NEON instructions](android/app/src/main/cpp/pack.cpp) to unpack eight pixels at a time into the same layout.
- **Both paths** reuse [input and output tensors](android/app/src/main/java/org/yunet/benchmark/YuNetDetector.java) across iterations. The app times preprocessing, inference and box decoding separately.

Input tensor hashes matched across all four ORT runs. Inference time also varied, so the full latency difference cannot be attributed to NEON. This single-image check leaves successful detection and general speed rankings open. [See the Release protocol](benchmarks/android-release.md).

## First run on desktop

Use a Python 3.11+ virtual environment. From the repository root, run these commands to benchmark one generated image without a camera or dataset.

```sh
python -m pip install -r requirements-dev.txt
python tools/download_model.py models/yunet.onnx
python tools/prepare_model.py dynamic models/yunet.onnx models/yunet-dynamic.onnx
python python/benchmark.py --runtime ort --model models/yunet-dynamic.onnx
python -m pytest -q python tools tests
```

For runtime dependencies alone, use `requirements.txt`. To reproduce the recorded Windows CPU environment, see the [pinned versions and evaluation protocol](benchmarks/protocol.md). On repeat runs, reuse verified model files or choose fresh output paths.

The original 2023mar graph declares 640 × 640 input. Use the dynamic graph for the 320 × 320 ONNX Runtime benchmark.

## Android setup

Install the prerequisites in the [Android guide](docs/android.md), including the NDK and CMake for JNI. From the repository root, build the native debug APK before installing it. Select your test device explicitly. The runner uses Android debug access to transfer the model into the benchmark app and retrieve results.

```powershell
Push-Location android
.\gradlew.bat :app:assembleDebug -PwithNative=true
Pop-Location
adb -s SERIAL install -r android/app/build/outputs/apk/debug/app-debug.apk
python tools/run_benchmark.py --serial SERIAL --mode native --model models/yunet-dynamic.onnx --output runs/native.json
python tools/verify_tensor.py runs/native.json
```

The [synthetic Android smoke benchmark](benchmarks/android-smoke.md) compares seven configurations on the same phone using a debug build. Its six ONNX Runtime configurations produced identical input tensor bytes for the built-in pattern. The pattern tests input consistency only.

## Desktop public dataset results

The desktop CPU sweep evaluates 16 configurations on each of two datasets (32 runs total). On 3,226 WIDER FACE validation images, changing ORT FP32 input from 320 to 640 raised Hard AP from 33.16% to 60.06%. At 640, static INT8 reached 59.69%. Across the four sizes, the largest INT8 Hard AP drop relative to FP32 was 0.37 percentage points.

On a separate Open Images V7 sample, the 640 FP32 detector matched 307 of 845 reference boxes and triggered on 5 of 800 verified negatives. At a fixed 0.90 threshold it missed 83 of 100 small single faces. The results describe this sampling scheme and operating point.

![Desktop detection metrics across four resolutions and four model configurations](benchmarks/public-comparison.svg)

[All results](benchmarks/public-tables.md) · [Evaluation protocol](benchmarks/protocol.md) · [Data and license notes](datasets/README.md) · [Desktop inference and quantization](docs/desktop.md)

## Data policy

Review the [publication safeguards](docs/publication.md) before sharing results. Keep model files, calibration images, device logs and raw measurements local. Use only inputs you have permission to process. Synthetic inputs can exercise the pipeline but cannot establish detection quality.

## Attribution

Original code is licensed under [Apache-2.0](LICENSE). YuNet is a pretrained third-party model. See [model provenance and notices](THIRD_PARTY_NOTICES.md).

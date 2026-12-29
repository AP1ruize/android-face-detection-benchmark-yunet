# Android CPU benchmark

Use JDK 17, Android SDK platform 34 and Build Tools 34.0.0. The Gradle 8.9 wrapper downloads the Android Gradle plugin 8.7.2, OpenCV 4.12.0 and ONNX Runtime Android 1.23.2. The debug APK targets ARM64 devices running Android 9 or later. Set `ANDROID_HOME` or set `sdk.dir` in the ignored `android/local.properties`.

From the repository root, prepare the spatially dynamic YuNet 2023mar model using the Python environment in [the desktop guide](desktop.md).

```powershell
python tools/download_model.py models/yunet.onnx
python tools/prepare_model.py dynamic models/yunet.onnx models/yunet-dynamic.onnx
cd android
.\gradlew.bat :app:assembleDebug
```

For JNI modes, also install NDK 27.2.12479018 and CMake 3.22.1 in the Android SDK, then build with `-PwithNative=true`. For custom locations, pass `-PndkPath=PATH` and set `cmake.dir` in `local.properties`.

```powershell
.\gradlew.bat :app:assembleDebug -PwithNative=true
```

Both builds produce `android/app/build/outputs/apk/debug/app-debug.apk` relative to the repository root. The APK contains no images or weights. The benchmark reads a model named `yunet.onnx` from the app's private files directory. Use the prepared dynamic model there. ONNX Runtime requires a float32 NCHW input and the twelve float32 YuNet output heads. The app runs on CPU with one OpenCV thread and one intra-op and inter-op ONNX Runtime thread.

## Modes and inputs

| Mode | Work measured |
| --- | --- |
| `java` | OpenCV linear resize, Java BGR packing, ONNX Runtime, Java decoding and NMS |
| `native` | Same path with JNI packing |
| `java2x` | OpenCV area resize followed by Java packing |
| `native2x` | Fused native 2× area downsampling and BGR packing |
| `cv` | OpenCV linear resize and FaceDetectorYN |
| `control` | Runtime libraries and input only, with no model or inference |

All detectors use 320 × 320 input, score threshold 0.9 and NMS threshold 0.3. The ONNX Runtime modes reuse direct input and output buffers. Pixels are planar BGR float32 in the original 0–255 range. Boxes are `[x, y, width, height, score]` in original-image coordinates. OpenCV and the Java decoder can differ in NMS and rounding.

The default input is a generated 640 × 640 BGR pattern with channels `x`, `y` and `x XOR y` modulo 256. For a real image, place a PNG or JPEG up to 16 megapixels and 32 MiB in the private files directory. The 2× modes require a 640 × 640 source. Compare paired modes on the same image, model and device. Synthetic images can exercise the timing path but cannot measure detection accuracy.

## Results

The activity `org.yunet.benchmark/.MainActivity` accepts string extras `mode`, `model` and `input` and integer extras `warmup` and `rounds`. Defaults are `java`, `yunet.onnx`, `synthetic`, 5 warmups and 20 measured rounds. File arguments are names within the private files directory. The app writes `result.json` there after each run. Check `status` for `complete` or `error`.

`load_ns` measures detector construction with the runtime libraries already initialized. Each sample's `total_ns` covers preprocessing, inference and postprocessing. It excludes image decoding, model loading, warmup and report serialization. For `cv`, `inference_ns` covers the full FaceDetectorYN call, including internal preprocessing and NMS. Compare end-to-end totals across runtimes. Use warmup before interpreting native timings because the JNI library loads on first use.

Memory snapshots report process PSS in KiB, Java heap usage and native heap allocation in bytes. The app samples after input loading, after detector construction and after the measured loop with the detector still live. These are point-in-time readings. The control reports the same snapshots with zero measured rounds and an empty samples array. Use a fresh process for each mode to limit carryover from previous runs.

ONNX Runtime modes report `input_tensor_sha256` for the final measured input. The app hashes the contiguous little-endian float32 NCHW bytes after the last memory snapshot. Compare against the same decoded BGR image on desktop using OpenCV linear interpolation for `java` and `native`, or area interpolation for `java2x` and `native2x`.

```python
import hashlib
import cv2
import numpy as np

resized = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype="<f4")
print(hashlib.sha256(tensor.tobytes()).hexdigest())
```

A matching digest establishes byte-for-byte input agreement for that image. Compare detector outputs separately.

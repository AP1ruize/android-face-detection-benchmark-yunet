# Local Release check on an Open Images input

## Scope

The first ordinary single-face evaluation image in the seed-42 manifest was selected by ordering before inference. The decoded input was 683 × 1024. All three modes produced zero boxes at score 0.90 and NMS 0.30, so this is a **miss** against the annotation. The run exercises a real image but does not measure performance on a typical gallery or establish decoder parity on successful detections.

The Sony XQ-DQ72 (SM8550, Android 14) ran a non-debuggable ARM64 Release build signed with a local debug key. OpenCV 4.12.0 and ONNX Runtime 1.23.2 used one CPU thread each. All modes used the dynamic FP32 model and stretched the decoded BGR image to 320 × 320. The two ORT paths produced the same tensor digest in all four runs.

## Measured time in milliseconds

| Mode | Mean preprocessing | Mean total | Median total | P95 total |
| --- | ---: | ---: | ---: | ---: |
| Java packing + ORT | 4.416 | 16.915 | 14.899 | 22.585 |
| Native packing + ORT | 0.763 | 9.914 | 10.171 | 10.660 |
| OpenCV FaceDetectorYN | 0.732 | 9.186 | 8.799 | 10.544 |

Each row pools two fresh processes with 10 warmups and 50 measured iterations per process. Order was Java, native, OpenCV, control, OpenCV, native, Java. The control loads the libraries and input with no inference. Total time runs from decoded pixels through box output, excluding file reads, JPEG decoding, model loading and serialization. OpenCV counts its internal preprocessing and suppression inside the detector call. P95 uses linear interpolation. Battery samples were 37.7–37.8 °C and thermal status was 0 at both ends of each run. These point samples cannot rule out throttling.

The mean preprocessing difference between Java and native was 3.653 ms. Their mean total difference was 7.001 ms. Inference timing also varied, so attributing the full difference to SIMD would overstate the result. The [earlier synthetic debug experiment](android-smoke.md) used different inputs and build settings.

## Reproduction

Use the [Android build prerequisites](../docs/android.md) and [dataset instructions](../datasets/README.md). Copy the first ordinary evaluation JPEG to the ignored directory `data/smoke/input.jpg` and the dynamic FP32 model to `data/smoke/yunet.onnx`. Those must be the directory's only files. The benchmark runner checks asset hashes and a per-run identifier.

From the repository root in PowerShell, with one authorized test device, use a fresh output path per invocation.

```powershell
$assets = (Resolve-Path data/smoke).Path
$serial = (adb get-serialno).Trim()
Push-Location android
.\gradlew.bat :app:assembleRelease -PwithNative=true "-PsmokeAssetDir=$assets"
Pop-Location
adb -s $serial install android/app/build/localtest/outputs/apk/release/local-only-do-not-distribute.apk
python tools/run_release.py --serial $serial --asset-dir data/smoke --mode native --warmup 10 --rounds 50 --thermal --output runs/release-native1.json
```

Repeat for the other modes with distinct output names. After testing, remove only the dedicated package with `adb -s $serial uninstall org.yunet.benchmark.localtest`. The opt-in APK is named `local-only-do-not-distribute.apk` because it contains a third-party image and model. Keep it local. Ordinary builds omit both assets.

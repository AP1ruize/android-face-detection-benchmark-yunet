# Android smoke benchmark

One Sony XQ-DQ72 (SM8550, Android 14), arm64 debug APK with native code, OpenCV 4.12.0 and ONNX Runtime 1.23.2. Both libraries were configured for single-threaded CPU execution. Each row used a fresh app process, the same synthetic 640 × 640 BGR pattern, five warmups and 30 timed iterations at 320 × 320. Rows follow execution order, with a separate no-model control between OpenCV and FP16.

| Mode | Model | Mean preprocessing (ms) | Mean total (ms) | P50 (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| java | ORT FP32 | 26.02 | 34.62 | 34.52 | 37.28 |
| native | ORT FP32 | 1.15 | 10.43 | 8.28 | 17.62 |
| java2x | ORT FP32 | 24.83 | 32.87 | 33.00 | 33.45 |
| native2x | ORT FP32 | 1.77 | 11.25 | 8.96 | 17.85 |
| cv | OpenCV FP32 | 0.39 | 9.47 | 9.54 | 11.60 |
| native | ORT FP16 | 1.30 | 9.66 | 6.76 | 15.73 |
| native | ORT QDQ INT8 | 1.12 | 9.80 | 9.77 | 10.76 |

Totals cover the decoded image through box decoding. The OpenCV call includes internal preprocessing and NMS. Compare total time across runtimes. Per-row percentiles use NumPy linear interpolation over total_ns / 1e6. The control takes three memory snapshots with no inference. These snapshots cannot establish a peak memory bound.

## What changed

The Java baseline reads interleaved bytes and calls FloatBuffer.put for each channel of each pixel. The native path writes directly into reusable planar storage with ARM NEON. The 2× pair also compares a separate area resize with fused downsampling and packing. Native packing reduced the measured preprocessing time in both pairs. The fused path was slower than native packing with OpenCV resize in this run. Neither the debug build nor one short, fixed-order trial establishes a general speedup or a best precision.

All six ORT runs matched desktop OpenCV tensor bytes, with SHA-256 `10d1b537ad8ebbfb56a0954f0654d25345e50003c30d7b0099ecf2e64403a5e4`. No mode returned a box on this pattern. This checks wiring, timing and input parity only. Detection quality, real-image output parity, sustained thermal behavior and release performance remain unmeasured.

## Reproduce

Follow the [desktop](../docs/desktop.md) and [Android](../docs/android.md) guides. Use the upstream model for cv and the converted dynamic model for ORT. This run used Python 3.13, NumPy 2.6.0, desktop OpenCV 4.14.0, ONNX 1.24.0, ONNX Runtime 1.32.0 and onnxconverter-common 1.16.0.

For the INT8 smoke check only, create four noise frames in a new directory. Use representative licensed inputs for any quality study.

```python
from pathlib import Path
import cv2
import numpy as np

out = Path("data/smoke-calibration")
out.mkdir(parents=True)
rng = np.random.default_rng(42)
for i in range(4):
    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(out / f"{i}.png"), frame)
```

Use that directory for static quantization. From the repository root, with the native debug APK installed and one authorized test device connected, run the following in PowerShell. Set a fresh output directory for each run.

```powershell
$serial = (adb get-serialno).Trim()
$dir = "runs/smoke"
function Invoke-YuNetRun($mode, $model, $tag) {
    $flags = @("--serial",$serial,"--mode",$mode,"--thermal","--warmup","5","--rounds","30","--output","$dir/$tag.json")
    if ($model) { $flags += @("--model","models/$model.onnx") }
    python tools/run_benchmark.py @flags
    if ($LASTEXITCODE) { throw "Run failed for $tag" }
}
foreach ($mode in "java","native","java2x","native2x") { Invoke-YuNetRun $mode yunet-dynamic $mode }
Invoke-YuNetRun cv yunet cv
Invoke-YuNetRun control $null control
Invoke-YuNetRun native yunet-fp16 half
Invoke-YuNetRun native yunet-qdq-int8 int8
python tools/verify_tensor.py "$dir/java.json" "$dir/native.json" "$dir/java2x.json" "$dir/native2x.json" "$dir/half.json" "$dir/int8.json"
```

The runner stops only the benchmark app before each run, checks uploaded bytes and refuses to overwrite host reports. Thermal sampling records battery temperature and Android thermal status before and after each run when available. Raw reports can contain detections and should stay local.

# Desktop benchmark

The model is OpenCV Zoo's YuNet 2023mar face detector, not a model trained or fine-tuned by this project. The download script pins the OpenCV-maintained repository revision and checks the upstream Git LFS SHA-256. Source and license: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

Create a Python environment and install `requirements-dev.txt` for the benchmark and tests. Choose fresh output paths for conversion and quantization. Reuse existing verified models by skipping the corresponding preparation steps.

```powershell
python tools/download_model.py models/yunet.onnx
python -m pytest -q python tools tests
python tools/prepare_model.py dynamic models/yunet.onnx models/yunet-dynamic.onnx
python tools/prepare_model.py fp16 models/yunet-dynamic.onnx models/yunet-fp16.onnx
python tools/quantize_static.py models/yunet-dynamic.onnx models/yunet-qdq-int8.onnx --calibration-dir PATH_TO_IMAGES --width 320 --height 320
```

The calibration directory is user-supplied, local, and must contain representative images the user is entitled to use. It is never downloaded by these scripts. Do not commit image data, derived artifacts or model weights. Calibration uses BGR pixel values in the 0–255 range resized to the requested dimensions. Model variants must be tested independently: CPU ONNX Runtime may not support every converted operator; FP16 on CPU need not improve performance. The dynamic model has symbolic spatial dimensions; QDQ is calibration-based static quantization with per-channel weights. None involves training.

`python/inference.py` supplies `OpenCVDetector` and `ORTDetector`, each accepting `model`, `size=(width, height)`, `score`, and `nms`, and exposing `detect(image)`. Input is an OpenCV BGR image. Images are stretched to the input size; each detection is `[x, y, width, height, score]` in original-image coordinates. Defaults are 320 × 320, score 0.9, NMS 0.3. Choose dimensions divisible by 32 and compatible with the model input. ORT decoding expects the official 2023mar named output heads. The two runtime implementations should be compared on identical input and settings, but numerical equivalence is not guaranteed.

`python/metrics.py` contains IoU and confidence-order greedy one-to-one matching. Aggregate true positives, false positives and false negatives over labeled images before calculating precision and recall. Unlabeled images are unsuitable for estimating accuracy; synthetic tests establish functional behavior only. Report runtime/provider, model and data identities, settings, hardware, warm-up and measured iterations, preprocessing and timing boundaries with every result. Do not present desktop measurements as Android performance or use them as proof of general real-world accuracy.

Benchmark on the synthetic black image (a functional smoke test, not an accuracy dataset):

```powershell
python python/benchmark.py --model models/yunet.onnx --runtime opencv
python python/benchmark.py --model models/yunet-dynamic.onnx --runtime ort
```

For real evaluation, pass `--images PATH` and optionally `--annotations labels.json`. The annotation JSON maps each image filename to an array of ground-truth boxes in original-image `[x, y, width, height]` pixels; include empty arrays for images without faces. All image filenames must be represented. Timings cover resize, inference, decode and NMS, excluding image loading. Warmup and measured rounds cycle through the images. Predictions and personal image paths are not emitted.

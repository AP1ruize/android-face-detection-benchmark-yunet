"""Run a desktop YuNet benchmark on user-provided images or a synthetic image."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from benchmark_defaults import INPUT_SIZE, IOU_THRESHOLD, NMS_THRESHOLD, SCORE_THRESHOLD
from inference import OpenCVDetector, ORTDetector
from metrics import match

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--runtime", choices=["opencv", "ort"], required=True)
    p.add_argument("--images", type=Path, help="directory of PNG/JPEG/BMP images")
    p.add_argument("--annotations", type=Path, help="JSON mapping image filenames to xywh box arrays")
    p.add_argument("--width", type=int, default=INPUT_SIZE)
    p.add_argument("--height", type=int, default=INPUT_SIZE)
    p.add_argument("--score", type=float, default=SCORE_THRESHOLD)
    p.add_argument("--nms", type=float, default=NMS_THRESHOLD)
    p.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    args = p.parse_args()
    if min(args.width, args.height) <= 0 or args.width % 32 or args.height % 32:
        p.error("width and height must be positive multiples of 32")
    if args.warmup < 0 or args.rounds < 1 or not all(0 <= v <= 1 for v in (args.score, args.nms, args.iou)):
        p.error("invalid warmup, rounds, or threshold")
    if args.annotations and not args.images:
        p.error("annotations require --images")
    if args.images:
        paths = sorted(x for x in args.images.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if not paths:
            p.error("no supported images found")
        images = []
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read image: {path}")
            images.append((path.name, image))
    else:
        images = [("synthetic-black", np.zeros((args.height, args.width, 3), dtype=np.uint8))]
    labels = json.loads(args.annotations.read_text(encoding="utf-8")) if args.annotations else None
    if labels is not None and set(labels) != {name for name, _ in images}:
        p.error("annotation keys must exactly match image filenames")
    detector = (OpenCVDetector if args.runtime == "opencv" else ORTDetector)(args.model, (args.width, args.height), args.score, args.nms)
    for i in range(args.warmup):
        detector.detect(images[i % len(images)][1])
    times = []
    for i in range(args.rounds):
        image = images[i % len(images)][1]
        start = time.perf_counter_ns()
        detector.detect(image)
        times.append((time.perf_counter_ns() - start) / 1e6)
    counts = [0, 0, 0]
    if labels is not None:
        for name, image in images:
            boxes = detector.detect(image)
            counts = [a+b for a, b in zip(counts, match(boxes, labels[name], args.iou))]
    result = {"runtime": args.runtime, "provider": "CPU", "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "platform": platform.platform(), "python": platform.python_version(), "opencv": cv2.__version__,
              "input": "user-images" if args.images else "synthetic-black", "image_count": len(images),
              "size": [args.width, args.height], "score_threshold": args.score, "nms_threshold": args.nms,
              "warmup": args.warmup, "rounds": args.rounds, "timing_scope": "resize, inference, decode and NMS; excludes image loading",
              "latency_ms": {"mean": float(np.mean(times)), "p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))}}
    if args.runtime == "ort":
        import onnxruntime
        result["onnxruntime"] = onnxruntime.__version__
    if labels is not None:
        tp, fp, fn = counts
        result["accuracy"] = {"iou_threshold": args.iou, "tp": tp, "fp": fp, "fn": fn,
                              "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None}
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()

if __name__ == "__main__":
    main()

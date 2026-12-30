"""Calibrate a YuNet model using local images and generate per-channel INT8 QDQ."""
import argparse
import os
import tempfile
from calibration_inputs import images, validate
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

class Images(CalibrationDataReader):
    def __init__(self, paths, name, size):
        self.paths = iter(paths)
        self.name, self.size = name, size
        self.count = 0
    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            if self.count == 0:
                raise ValueError("No supported calibration images found")
            return None
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read calibration image: {path}")
        self.count += 1
        tensor = cv2.resize(image, self.size).transpose(2, 0, 1)[None].astype(np.float32)
        return {self.name: tensor}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--calibration-manifest", type=Path, help="Open Images fingerprint manifest for strict validation")
    parser.add_argument("--selected", type=Path, default=Path(__file__).resolve().parents[1] / "data/oi/selected.json")
    parser.add_argument("--source-images", type=Path, default=Path(__file__).resolve().parents[1] / "data/oi/images")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    if args.width <= 0 or args.height <= 0 or args.width % 32 or args.height % 32:
        parser.error("dimensions must be positive multiples of 32")
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    root = Path(__file__).resolve().parents[1]
    default_calibration = root / "data/oi/calibration"
    manifest = args.calibration_manifest
    if args.calibration_dir.resolve() == default_calibration.resolve() and manifest is None:
        manifest = root / "data/oi/calibration-fingerprints.json"
    paths = (validate(args.calibration_dir, args.selected, args.source_images, manifest)
             if manifest else images(args.calibration_dir))
    if not paths:
        parser.error("No supported calibration images found")
    session = ort.InferenceSession(str(args.input), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    for axis, requested in ((2, args.height), (3, args.width)):
        if isinstance(shape[axis], int) and shape[axis] != requested:
            parser.error(f"model shape {shape} differs from calibration dimensions")
    reader = Images(paths, session.get_inputs()[0].name, (args.width, args.height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        candidate = Path(temp) / args.output.name
        quantize_static(str(args.input), str(candidate), reader, quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
        # Link atomically and exclusively, so an existing output is never replaced.
        os.link(candidate, args.output)
    print(f"Saved {args.output}; calibration images: {reader.count}")

if __name__ == "__main__":
    main()

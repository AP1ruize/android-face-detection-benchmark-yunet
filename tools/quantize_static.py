"""Calibrate a YuNet model using local images and generate per-channel INT8 QDQ."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

class Images(CalibrationDataReader):
    def __init__(self, directory, name, size):
        self.paths = iter(sorted(p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}))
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
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    if args.width <= 0 or args.height <= 0 or args.width % 32 or args.height % 32:
        parser.error("dimensions must be positive multiples of 32")
    session = ort.InferenceSession(str(args.input), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    for axis, requested in ((2, args.height), (3, args.width)):
        if isinstance(shape[axis], int) and shape[axis] != requested:
            parser.error(f"model shape {shape} differs from calibration dimensions")
    reader = Images(args.calibration_dir, session.get_inputs()[0].name, (args.width, args.height))
    quantize_static(str(args.input), str(args.output), reader, quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    print(f"Saved {args.output}; calibration images: {reader.count}")

if __name__ == "__main__":
    main()

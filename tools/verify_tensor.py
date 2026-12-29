"""Compare Android input tensor hashes with a desktop OpenCV reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

MODES = {"java", "native", "java2x", "native2x"}


def synthetic_image():
    y, x = np.indices((640, 640), dtype=np.uint16)
    return np.stack((x % 256, y % 256, (x ^ y) % 256), axis=2).astype(np.uint8)


def tensor_hash(image, mode):
    if mode not in MODES:
        raise ValueError(f"unsupported mode: {mode}")
    if mode.endswith("2x") and image.shape[:2] != (640, 640):
        raise ValueError("2x modes require a 640x640 image")
    interpolation = cv2.INTER_AREA if mode.endswith("2x") else cv2.INTER_LINEAR
    resized = cv2.resize(image, (320, 320), interpolation=interpolation)
    planar = np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.dtype("<f4"))
    return hashlib.sha256(planar.tobytes()).hexdigest()


def verify(result, image, synthetic):
    if result.get("status") != "complete":
        raise ValueError("result status must be complete")
    mode = result.get("mode")
    if mode not in MODES:
        raise ValueError(f"unsupported mode: {mode}")
    height, width = image.shape[:2]
    if type(result.get("width")) is not int or type(result.get("height")) is not int:
        raise ValueError("result dimensions must be integers")
    if (result["width"], result["height"]) != (width, height):
        raise ValueError(f"result dimensions differ from image ({width}x{height})")
    if result.get("input") != ("synthetic" if synthetic else "input.png"):
        raise ValueError("result input metadata does not match selected input")
    actual = result.get("input_tensor_sha256")
    if not isinstance(actual, str) or len(actual) != 64 or any(c not in "0123456789abcdef" for c in actual):
        raise ValueError("missing or invalid input_tensor_sha256")
    expected = tensor_hash(image, mode)
    return actual == expected, expected, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Android result JSON files")
    parser.add_argument("--input", type=Path, help="original PNG; omit for built-in synthetic image")
    args = parser.parse_args()
    if args.input:
        if args.input.suffix.lower() != ".png":
            parser.error("--input must be a PNG")
        image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
        if image is None:
            parser.error("cannot decode input PNG")
    else:
        image = synthetic_image()
    success = True
    for path in args.results:
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                raise ValueError("expected a JSON object")
            matched, expected, actual = verify(result, image, args.input is None)
            print(f"{path}: {'PASS' if matched else 'FAIL'} mode={result['mode']} expected={expected} actual={actual}")
            success &= matched
        except (OSError, ValueError, TypeError) as error:
            print(f"{path}: ERROR {error}", file=sys.stderr)
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

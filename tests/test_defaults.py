"""Check shared benchmark settings without running an Android build or a model."""
import inspect
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import benchmark_defaults as defaults
from inference import OpenCVDetector, ORTDetector, decode
from metrics import match


class DefaultsTest(unittest.TestCase):
    def test_android_decoder_matches_desktop(self):
        decoder = ROOT / "android/app/src/main/java/org/yunet/benchmark/YuNetDecoder.java"
        source = decoder.read_text(encoding="utf-8")
        for key in ("SIZE", "SCORE_THRESHOLD", "NMS_THRESHOLD"):
            with self.subTest(key=key):
                value = re.search(rf"static final (?:int|float) {key} = ([\d.]+)f?;", source)
                self.assertIsNotNone(value)
                expected = defaults.INPUT_SIZE if key == "SIZE" else getattr(defaults, key)
                self.assertEqual(float(value[1]), expected)
        strides = re.search(r"static final int\[\] STRIDES = \{([^}]+)\};", source)
        self.assertIsNotNone(strides)
        self.assertEqual(tuple(map(int, strides[1].split(","))), defaults.STRIDES)

    def test_desktop_defaults_and_public_protocol(self):
        for detector in (OpenCVDetector, ORTDetector):
            parameters = inspect.signature(detector).parameters
            self.assertEqual(parameters["size"].default, (defaults.INPUT_SIZE,) * 2)
            self.assertEqual(parameters["score"].default, defaults.SCORE_THRESHOLD)
            self.assertEqual(parameters["nms"].default, defaults.NMS_THRESHOLD)
        parameters = inspect.signature(decode).parameters
        self.assertEqual(parameters["score_threshold"].default, defaults.SCORE_THRESHOLD)
        self.assertEqual(parameters["nms_threshold"].default, defaults.NMS_THRESHOLD)
        self.assertEqual(inspect.signature(match).parameters["threshold"].default, defaults.IOU_THRESHOLD)
        self.assertEqual(defaults.MATRIX_SIZES, (320, 384, 480, 640))
        self.assertEqual(defaults.WIDER_SCORE_THRESHOLD, 0.02)
        self.assertEqual(defaults.IOU_THRESHOLD, 0.5)


if __name__ == "__main__":
    unittest.main()

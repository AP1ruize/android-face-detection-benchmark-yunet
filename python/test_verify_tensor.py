"""Synthetic tests for the Android tensor-hash verifier."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("verify_tensor", Path(__file__).resolve().parents[1] / "tools" / "verify_tensor.py")
verify_tensor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_tensor)


class TensorVerificationTest(unittest.TestCase):
    def test_synthetic_and_metadata(self):
        image = verify_tensor.synthetic_image()
        self.assertEqual(image.shape, (640, 640, 3))
        self.assertEqual(image[1, 2].tolist(), [2, 1, 3])
        expected = verify_tensor.tensor_hash(image, "java2x")
        result = {"status": "complete", "mode": "native2x", "width": 640, "height": 640,
                  "input": "synthetic", "input_tensor_sha256": expected}
        self.assertTrue(verify_tensor.verify(result, image, True)[0])
        result["input_tensor_sha256"] = "0" * 64
        self.assertFalse(verify_tensor.verify(result, image, True)[0])
        result["width"] = 320
        with self.assertRaises(ValueError):
            verify_tensor.verify(result, image, True)


if __name__ == "__main__":
    unittest.main()

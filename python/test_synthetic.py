"""Synthetic geometry and decoder checks; no real images or model required."""
import unittest
import numpy as np
from metrics import iou, match
from inference import decode

class GeometryTest(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 10, 10]), 1 / 3)
        self.assertEqual(iou([0, 0, 0, 0], [0, 0, 0, 0]), 0)

    def test_matching(self):
        self.assertEqual(match([[0, 0, 10, 10], [0, 0, 10, 10]], [[0, 0, 10, 10]]), (1, 1, 0))
        self.assertEqual(match([], [[0, 0, 1, 1]]), (0, 0, 1))

    def test_matching_sorts_confidence(self):
        predictions = [[3, 0, 10, 10, 0.2], [0, 0, 10, 10, 0.9]]
        ground_truth = [[0, 0, 10, 10], [6, 0, 10, 10]]
        self.assertEqual(match(predictions, ground_truth), (2, 0, 0))
    def test_decoder_and_nms(self):
        outputs = {}
        for stride in (8, 16, 32):
            n = (32 // stride) ** 2
            outputs[f"cls_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
            outputs[f"obj_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
            outputs[f"bbox_{stride}"] = np.zeros((1, n, 4), dtype=np.float32)
        outputs["cls_8"][0, 0, 0] = 1
        outputs["obj_8"][0, 0, 0] = 1
        self.assertEqual(len(decode(outputs, 32, 32)), 1)
        self.assertEqual(decode(outputs, 32, 32)[0][:4], [-4, -4, 8, 8])

if __name__ == "__main__":
    unittest.main()

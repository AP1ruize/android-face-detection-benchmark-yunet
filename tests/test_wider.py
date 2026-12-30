"""Synthetic WIDER protocol checks, independent of the downloaded dataset."""
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat

from datasets.wider import evaluate, load_annotations, read_predictions


def image(boxes, keep):
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(keep, dtype=bool).reshape(-1, 3)


def detections(rows):
    return np.array(rows, dtype=float).reshape(-1, 5)


class WiderTest(unittest.TestCase):
    def setUp(self):
        self.face = [0, 0, 9, 9]
        self.annotations = {"a": image([self.face], [[1, 1, 1]])}

    def test_inclusive_iou_at_half(self):
        # 5 x 10 inclusive pixels inside a 10 x 10 ground truth.
        prediction = detections([[0, 0, 4, 9, .9]])
        self.assertEqual(evaluate(self.annotations, {"a": prediction})["ap"]["easy"], 1)

    def test_difficulty_masks_and_duplicate(self):
        other = [20, 0, 9, 9]
        self.annotations["a"] = image([self.face, other], [[1, 1, 1], [0, 1, 1]])
        prediction = detections([other + [.9], other + [.8], self.face + [.7]])
        report = evaluate(self.annotations, {"a": prediction})
        self.assertEqual(report["faces"], {"easy": 1, "medium": 2, "hard": 2})
        self.assertEqual(report["ap"]["easy"], 1)
        self.assertAlmostEqual(report["ap"]["medium"], .5 + 1 / 3)
        self.assertAlmostEqual(report["ap"]["hard"], .5 + 1 / 3)

    def test_best_overlap_wins_even_if_excluded(self):
        other = [1, 0, 9, 9]
        self.annotations["a"] = image([self.face, other], [[1, 1, 1], [0, 1, 1]])
        prediction = detections([other + [.9]])
        report = evaluate(self.annotations, {"a": prediction})
        self.assertEqual(report["ap"]["easy"], 0)
        self.assertEqual(report["ap"]["hard"], .5)

    def test_global_score_bins_and_interpolated_precision(self):
        self.annotations["b"] = self.annotations["a"]
        predictions = {
            "a": detections([self.face + [.9], [40, 0, 9, 9, 1]]),
            "b": detections([self.face + [.8999], [50, 0, 9, 9, 0]]),
        }
        # Precision initially falls to 1/2 at half recall then rises to 2/3.
        self.assertAlmostEqual(evaluate(self.annotations, predictions)["ap"]["easy"], 2 / 3)
        predictions["a"][0, 4] = .9999
        predictions["a"][1, 4] = .9998
        predictions["b"][0, 4] = 1
        # Both hits share the first threshold with the false positive.
        self.assertAlmostEqual(evaluate(self.annotations, predictions)["ap"]["easy"], 2 / 3)
        predictions["a"][1, 4] = .998
        self.assertEqual(evaluate(self.annotations, predictions)["ap"]["easy"], 1)

    def test_empty_detections_and_missing_image(self):
        self.assertEqual(evaluate(self.annotations, {"a": detections([])})["ap"]["hard"], 0)
        with self.assertRaisesRegex(ValueError, "1 missing"):
            evaluate(self.annotations, {})
        with self.assertRaisesRegex(ValueError, "1 unexpected"):
            evaluate(self.annotations, {"a": detections([]), "b": detections([])})

    def test_equal_scores_and_empty_ground_truth(self):
        self.annotations["b"] = image([], [])
        predictions = {
            "a": detections([self.face + [.5], self.face + [.5]]),
            "b": detections([[40, 0, 9, 9, .5]]),
        }
        self.assertEqual(evaluate(self.annotations, predictions)["ap"]["easy"], .5)

    def test_jsonl(self):
        row = json.dumps({"id": "a", "width": 50, "height": 40, "boxes": []})
        with patch("pathlib.Path.open", return_value=io.StringIO(row)):
            self.assertEqual(read_predictions("unused")["a"].shape, (0, 5))
        with patch("pathlib.Path.open", return_value=io.StringIO(row + "\n" + row)):
            with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
                read_predictions("unused")
        invalid = json.dumps({"id": "a", "width": 50, "height": 40, "boxes": [[0, 0, 9, 9, None]]})
        with patch("pathlib.Path.open", return_value=io.StringIO(invalid)):
            with self.assertRaisesRegex(ValueError, "Invalid xywh"):
                read_predictions("unused")

    def test_nested_mat_cells_and_one_based_indices(self):
        def cell(value):
            result = np.empty((1, 1), dtype=object)
            result[0, 0] = value
            return result

        archive = io.BytesIO()
        with ZipFile(archive, "w") as files:
            def write(name, values):
                content = io.BytesIO()
                savemat(content, values)
                files.writestr(f"eval_tools/ground_truth/wider_{name}_val.mat", content.getvalue())

            write("face", {
                "event_list": cell("0--Parade"),
                "file_list": cell(cell("sample")),
                "face_bbx_list": cell(cell(np.array([self.face, self.face]))),
            })
            for name, indices in (("easy", []), ("medium", [2]), ("hard", [1, 2])):
                write(name, {"gt_list": cell(cell(np.array(indices)))})
        ground_truth, keep = load_annotations(archive)["0--Parade/sample.jpg"]
        np.testing.assert_array_equal(ground_truth, [self.face, self.face])
        np.testing.assert_array_equal(keep, [[0, 0, 1], [0, 1, 1]])


if __name__ == "__main__":
    unittest.main()

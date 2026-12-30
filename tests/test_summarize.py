"""Exercise public tables with synthetic aggregate results, without model inference."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools import summarize_public as summary


class PublicTablesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runs = Path(directory.name)
        self.output = self.runs / "public-tables.md"
        self.wider = {
            "images": 3226, "faces": dict(summary.WIDER_FACES),
            "ap": {"easy": .75, "medium": .65, "hard": .33},
            "model": "private/model.onnx",
        }
        self.oi = {
            "expected": 1300, "processed": 1300, "iou_threshold": .5,
            "groups": {
                "ordinary": self.group(250, 200, 50, 2, 2),
                "groups": self.group(150, 300, 200, 0, 0),
                "small": self.group(100, 50, 50, 0, 0),
                "animal": self.group(200, 0, 0, 5, 3),
                "buildings": self.group(27, 0, 0, 0, 0),
                "vehicles": self.group(63, 0, 0, 0, 0),
                "nature": self.group(150, 0, 0, 0, 0),
                "other": self.group(200, 0, 0, 0, 0),
                "other_verified": self.group(160, 0, 0, 3, 1),
            },
        }

    @staticmethod
    def group(images, tp, fn, fp, alarms):
        return {"images": images, "tp": tp, "fn": fn, "fp": fp, "images_with_fp": alarms,
                "inference_seconds": 42.0, "precision": 0, "recall": 0}

    def write(self, config="cv-320"):
        (self.runs / f"wider-{config}.ap.json").write_text(json.dumps(self.wider))
        (self.runs / f"oi-{config}.summary.json").write_text(json.dumps(self.oi))

    def run_cli(self, *extra):
        with redirect_stdout(io.StringIO()):
            summary.main(["--runs", str(self.runs), "--output", str(self.output), *extra])
        return self.output.read_text(encoding="utf-8")

    def test_aggregation_and_partial_coverage(self):
        self.write()
        report = self.run_cli()
        self.assertIn("Incomplete matrix (30 missing)", report)
        self.assertIn("wider-int8-640", report)
        self.assertIn("oi-int8-640", report)
        self.assertIn("| cv-320 | 75.00% | 65.00% | 33.00% |", report)
        self.assertIn("| cv-320 | 550 | 10 | 300 | 98.21% | 64.71% | 78.01% |", report)
        self.assertIn("| cv-320 | groups | 150 | 300 | 500 | 60.00% |", report)
        self.assertIn("| cv-320 | animal | 3 | 200 | 1.50% |", report)
        self.assertIn("| cv-320 | All negatives | 4 | 800 | 0.50% |", report)
        self.assertNotIn("private/model", report)
        self.assertNotIn("inference_seconds", report)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli("--require-complete")
        self.assertEqual(self.output.read_text(encoding="utf-8"), report)

    def test_full_matrix_and_zero_detections(self):
        for group in self.oi["groups"].values():
            group["fn"] += group["tp"]
            group["tp"] = group["fp"] = group["images_with_fp"] = 0
        for model in summary.MODELS:
            for size in summary.SIZES:
                self.write(f"{model}-{size}")
        report = self.run_cli("--require-complete")
        self.assertNotIn("Incomplete", report)
        self.assertIn("| int8-640 | 0 | 0 | 850 | — | 0.00% | 0.00% |", report)
        self.assertEqual(report.count("All negatives"), 16)

    def test_invalid_counts_rejected(self):
        self.wider["images"] = 3225
        self.write()
        with self.assertRaisesRegex(ValueError, "3,226"):
            summary.collect(self.runs)
        self.wider["images"] = 3226
        self.oi["processed"] = 1299
        self.write()
        with self.assertRaisesRegex(ValueError, "1,300"):
            summary.collect(self.runs)
        self.oi["processed"] = 1300
        self.oi["groups"]["other"]["images_with_fp"] = 1
        self.write()
        with self.assertRaisesRegex(ValueError, "false alarm"):
            summary.collect(self.runs)

    def test_inconsistent_face_denominators_rejected(self):
        self.write()
        self.oi["groups"]["groups"]["fn"] += 1
        self.write("fp32-320")
        with self.assertRaisesRegex(ValueError, "totals differ"):
            summary.collect(self.runs)


if __name__ == "__main__":
    unittest.main()

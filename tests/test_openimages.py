"""Offline tests for the Open Images V7 manifest builder."""
import csv
import tempfile
import unittest
from pathlib import Path

from datasets.openimages import build_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        self.write("v7classes.csv", [
            ("LabelName", "DisplayName"), ("face", "Human face"),
            ("dog", "Dog"), ("bus", "Bus"), ("sign", "Traffic sign"),
        ])
        self.labels = [("ImageID", "Source", "LabelName", "Confidence")]
        self.boxes = [("ImageID", "LabelName", "Confidence", "XMin", "XMax",
                       "YMin", "YMax", "IsGroupOf", "IsDepiction")]

    def write(self, name, rows):
        with (self.data / name).open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)

    def label(self, image_id, value, tag="face", source="verification"):
        self.labels.append((image_id, source, tag, value))

    def box(self, image_id, x1=0.5, group=0, depiction=0):
        self.boxes.append((image_id, "face", 1, 0.1, x1, 0.2, 0.3, group, depiction))

    def manifest(self):
        self.write("labels.csv", self.labels)
        self.write("boxes.csv", self.boxes)
        return build_manifest(self.data)

    def test_rejects_ambiguous_or_partial_annotations(self):
        for image_id in ("group", "depiction", "bad", "duplicate", "conflict", "missing"):
            self.label(image_id, 1)
            if image_id != "missing":
                self.box(image_id)
        self.box("group", 0.8, group=1)
        self.box("depiction", 0.8, depiction=1)
        self.box("bad", 1.2)
        self.box("duplicate")
        self.label("conflict", 0)
        self.label("negative_with_box", 0)
        self.box("negative_with_box")
        self.box("no_label")
        self.label("machine", 0, source="machine")
        self.label("no_face_label", 1, "dog")
        self.label("verified", 0)
        manifest = self.manifest()
        self.assertEqual([row["id"] for row in manifest["rows"]], ["verified"])
        self.assertEqual(manifest["rows"][0]["boxes"], [])
        self.assertEqual(manifest["shortages"]["eval"]["unfilled_verified_negatives"], 799)
        self.assertEqual(manifest["shortages"]["eval"]["unfilled_positives"], 500)

    def test_group_priority_and_xywh(self):
        for image_id in ("ordinary", "groups", "small"):
            self.label(image_id, 1)
        self.box("ordinary")
        self.box("groups")
        self.box("groups", 0.2)
        self.box("small", 0.2)
        self.label("mixed", 0)
        for tag in ("dog", "bus", "sign"):
            self.label("mixed", 1, tag)
        rows = {row["id"]: row for row in self.manifest()["rows"]}
        self.assertEqual(rows["mixed"]["group"], "buildings")
        self.assertEqual(rows["small"]["group"], "small")
        self.assertEqual(rows["groups"]["group"], "groups")
        self.assertEqual(rows["ordinary"]["boxes"], [[0.1, 0.2, 0.4, 0.1]])

    def test_deterministic_disjoint_splits_and_verified_fallback(self):
        for i in range(320):
            self.label(f"single{i}", 1)
            self.box(f"single{i}")
        for i in range(205):
            self.label(f"group{i}", 1)
            self.box(f"group{i}")
            self.box(f"group{i}", 0.2)
        for i in range(130):
            self.label(f"small{i}", 1)
            self.box(f"small{i}", 0.2)
        for i in range(1000):
            self.label(f"negative{i}", 0)
        manifest = self.manifest()
        self.labels[1:] = reversed(self.labels[1:])
        self.boxes[1:] = reversed(self.boxes[1:])
        self.assertEqual(manifest, self.manifest())
        self.assertNotEqual(manifest["rows"], build_manifest(self.data, seed=43)["rows"])
        rows = manifest["rows"]
        self.assertEqual(len(rows), 1500)
        self.assertEqual(sum(row["split"] == "calibration" for row in rows), 200)
        evaluation = [row for row in rows if row["split"] == "eval"]
        self.assertEqual(sum(bool(row["boxes"]) for row in evaluation), 500)
        self.assertEqual(manifest["counts"]["eval"]["other_verified"], 600)
        self.assertEqual(len(manifest["reserves"]), 155)
        ids = [row["id"] for row in rows + manifest["reserves"]]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()

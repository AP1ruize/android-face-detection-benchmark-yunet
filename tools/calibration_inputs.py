"""Validate exact calibration inputs and their separation from evaluation data."""
import hashlib
import json
from pathlib import Path

EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def images(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def fingerprint(rows, source_dir):
    result = []
    seen = set()
    for row in rows:
        image_id, split = row["id"], row["split"]
        if (not isinstance(image_id, str) or not image_id or
                any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in image_id) or
                image_id in seen or split not in ("calibration", "eval")):
            raise ValueError(f"Invalid or duplicate selection: {image_id!r}")
        seen.add(image_id)
        result.append({"id": image_id, "split": split, "sha256": digest(source_dir / (image_id + ".jpg"))})
    calibration = {row["sha256"] for row in result if row["split"] == "calibration"}
    evaluation = {row["sha256"] for row in result if row["split"] == "eval"}
    if not calibration or not evaluation or calibration & evaluation:
        raise ValueError("Calibration and evaluation must be nonempty and disjoint by digest")
    return result


def validate(directory, selected, source_dir, fingerprints):
    rows = json.loads(Path(selected).read_text(encoding="utf-8"))
    expected = json.loads(Path(fingerprints).read_text(encoding="utf-8"))
    actual = fingerprint(rows, Path(source_dir))
    if actual != expected:
        raise ValueError("Selected IDs, splits or source image hashes changed since download")
    paths = images(Path(directory))
    wanted = {row["id"] + ".jpg": row["sha256"] for row in actual if row["split"] == "calibration"}
    if {p.name for p in paths} != set(wanted):
        raise ValueError("Calibration directory images do not exactly match selected calibration IDs")
    for path in paths:
        if digest(path) != wanted[path.name]:
            raise ValueError(f"Calibration image hash mismatch: {path}")
    return paths

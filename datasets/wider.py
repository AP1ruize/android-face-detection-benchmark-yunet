"""WIDER FACE validation AP for JSONL detections in original-image xywh coordinates.

Implements the evaluation protocol in eval_tools.zip (Shuo Yang, 2015).
Run from the repository root: python datasets/wider.py runs/model.jsonl
"""
import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from benchmark_defaults import IOU_THRESHOLD


DIFFICULTIES = ("easy", "medium", "hard")
THRESHOLDS = 1 - np.arange(1, 1001) / 1000


def load_annotations(archive):
    """Read the official nested event/image cells without extracting any files."""
    from scipy.io import loadmat

    with ZipFile(archive) as files:
        def read_split(name):
            path = f"eval_tools/ground_truth/wider_{name}_val.mat"
            return loadmat(BytesIO(files.read(path)))

        base = read_split("face")
        splits = [read_split(name) for name in DIFFICULTIES]

    annotations = {}
    for event_index, event in enumerate(base["event_list"].ravel()):
        names = base["file_list"].ravel()[event_index].ravel()
        boxes = base["face_bbx_list"].ravel()[event_index].ravel()
        indices = [split["gt_list"].ravel()[event_index].ravel() for split in splits]
        for image_index, name in enumerate(names):
            image_id = f"{event.item()}/{name.item()}.jpg"
            if image_id in annotations:
                raise ValueError(f"Duplicate annotation: {image_id}")
            ground_truth = np.asarray(boxes[image_index], dtype=float).reshape(-1, 4)
            keep = np.zeros((len(ground_truth), len(DIFFICULTIES)), dtype=bool)
            for column, split in enumerate(indices):
                # MATLAB stores one-based indices into the full list of faces.
                selected = split[image_index].ravel().astype(int) - 1
                if np.any((selected < 0) | (selected >= len(ground_truth))):
                    raise ValueError(f"Invalid face index: {image_id}")
                keep[selected, column] = True
            annotations[image_id] = ground_truth, keep
    return annotations


def read_predictions(path):
    predictions = {}
    with Path(path).open(encoding="utf-8") as rows:
        for number, line in enumerate(rows, 1):
            row = json.loads(line)
            image_id = row["id"]
            if image_id in predictions:
                raise ValueError(f"Duplicate prediction: {image_id}")
            if any(type(row[key]) is not int or row[key] <= 0 for key in ("width", "height")):
                raise ValueError(f"Invalid image dimensions on line {number}")
            boxes = np.asarray(row["boxes"], dtype=float)
            if boxes.shape == (0,):
                boxes = boxes.reshape(0, 5)
            if (boxes.ndim != 2 or boxes.shape[1] != 5 or not np.isfinite(boxes).all()
                    or np.any(boxes[:, 2:4] <= 0)):
                raise ValueError(f"Invalid xywh and score on line {number}")
            predictions[image_id] = boxes
    return predictions


def match_faces(detections, ground_truth, keep):
    """Return per-difficulty proposal and TP flags for score-sorted detections."""
    proposals = np.ones((len(detections), len(DIFFICULTIES)), dtype=bool)
    hits = np.zeros_like(proposals)
    # WIDER treats both endpoints of [x, x+w] and [y, y+h] as inclusive.
    gt_start = ground_truth[:, :2]
    gt_end = gt_start + ground_truth[:, 2:4]
    gt_area = np.prod(gt_end - gt_start + 1, axis=1)
    matched = np.zeros(len(ground_truth), dtype=bool)
    for index, box in enumerate(detections):
        start = box[:2]
        end = start + box[2:4]
        extent = np.minimum(gt_end, end) - np.maximum(gt_start, start) + 1
        intersection = np.prod(np.maximum(extent, 0), axis=1)
        union = gt_area + np.prod(end - start + 1) - intersection
        overlap = intersection / union
        best = overlap.argmax()
        if overlap[best] >= IOU_THRESHOLD:
            # The best overlap wins even when that face is excluded or already matched.
            proposals[index] = keep[best]
            if not matched[best]:
                hits[index] = keep[best]
                matched[best] = True
    return proposals, hits


def evaluate(annotations, predictions):
    """Compute interpolated AP fractions over the complete WIDER validation set."""
    missing = annotations.keys() - predictions.keys()
    extra = predictions.keys() - annotations.keys()
    if missing or extra:
        raise ValueError(f"Image IDs differ: {len(missing)} missing, {len(extra)} unexpected")

    faces = np.zeros(len(DIFFICULTIES), dtype=int)
    proposals = np.zeros((len(THRESHOLDS), len(DIFFICULTIES)), dtype=int)
    hits = np.zeros_like(proposals)
    scores = np.concatenate([boxes[:, 4] for boxes in predictions.values()])
    low = scores.min() if scores.size else 0
    high = scores.max() if scores.size else 0
    for image_id, (ground_truth, keep) in annotations.items():
        faces += keep.sum(axis=0)
        boxes = predictions[image_id]
        if not len(ground_truth) or not len(boxes):
            continue
        boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")]
        valid, matched = match_faces(boxes, ground_truth, keep)
        # A constant score has no min-max range. Keep the entire tie in one bin.
        normalized = (boxes[:, 4] - low) / (high - low) if high != low else np.ones(len(boxes))
        # Each detection starts contributing at its first inclusive threshold.
        bins = np.searchsorted(-THRESHOLDS, -normalized)
        np.add.at(proposals, bins, valid)
        np.add.at(hits, bins, matched)

    if np.any(faces == 0):
        raise ValueError("Empty ground-truth difficulty split")
    proposals = proposals.cumsum(axis=0)
    hits = hits.cumsum(axis=0)
    precision = hits / np.maximum(proposals, 1)
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    recall_steps = np.diff(hits, axis=0, prepend=0) / faces
    ap = (recall_steps * envelope).sum(axis=0)
    return {
        "images": len(annotations),
        "detections": int(scores.size),
        "faces": dict(zip(DIFFICULTIES, faces.tolist())),
        "ap": dict(zip(DIFFICULTIES, ap.tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL with id, width, height and boxes")
    parser.add_argument("--data-dir", type=Path, default=Path("data/wider"),
                        help="directory containing eval_tools.zip")
    args = parser.parse_args()
    annotations = load_annotations(args.data_dir / "eval_tools.zip")
    predictions = read_predictions(args.predictions)
    print(json.dumps(evaluate(annotations, predictions), allow_nan=False))


if __name__ == "__main__":
    main()

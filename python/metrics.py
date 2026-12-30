"""Geometry and deterministic one-to-one matching for xywh boxes."""
if __package__:
    from .benchmark_defaults import IOU_THRESHOLD
else:
    from benchmark_defaults import IOU_THRESHOLD


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = max(0, a[2]) * max(0, a[3]) + max(0, b[2]) * max(0, b[3]) - intersection
    return intersection / union if union else 0.0

def match(predictions, ground_truth, threshold=IOU_THRESHOLD):
    """Match xywh predictions by descending score; unscored boxes retain input order."""
    unmatched = set(range(len(ground_truth)))
    tp = 0
    for box in sorted(predictions, key=lambda item: item[4] if len(item) > 4 else 0.0, reverse=True):
        if not unmatched:
            break
        best = max(sorted(unmatched), key=lambda i: iou(box, ground_truth[i]))
        if iou(box, ground_truth[best]) >= threshold:
            unmatched.remove(best)
            tp += 1
    return tp, len(predictions) - tp, len(unmatched)

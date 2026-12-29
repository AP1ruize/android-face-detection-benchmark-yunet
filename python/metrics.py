"""Geometry and deterministic one-to-one matching for xywh boxes."""
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = max(0, a[2]) * max(0, a[3]) + max(0, b[2]) * max(0, b[3]) - intersection
    return intersection / union if union else 0.0

def match(predictions, ground_truth, threshold=0.5):
    """Greedily match predictions in confidence order to unmatched ground truths."""
    unmatched = set(range(len(ground_truth)))
    tp = 0
    for box in predictions:
        if not unmatched:
            break
        best = max(sorted(unmatched), key=lambda i: iou(box, ground_truth[i]))
        if iou(box, ground_truth[best]) >= threshold:
            unmatched.remove(best)
            tp += 1
    return tp, len(predictions) - tp, len(unmatched)
